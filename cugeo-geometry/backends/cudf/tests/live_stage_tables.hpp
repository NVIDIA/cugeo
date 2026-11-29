// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "live_stage_context.hpp"

#include <cuda_runtime_api.h>

namespace {


class TableImport final {
 public:
  TableImport(Context const& context, std::uint64_t rows)
      : context_(context), rows_(rows) {
    row_domain_version_ = next_identity();
    row_domain_owner_ = next_identity();
  }

  // A NULL row's payload is `under_null`.
  template <typename T>
  void fixed(std::uint32_t id, char const* name, sb::Type type,
             std::vector<std::optional<T>> const& values, T under_null = T{}) {
    auto& storage = storage_.emplace_back();
    storage.values.resize(values.size() * sizeof(T));
    storage.validity.resize(values.size());
    bool all_valid = true;
    for (std::size_t row = 0; row < values.size(); ++row) {
      T const value = values[row].value_or(under_null);
      std::memcpy(storage.values.data() + row * sizeof(T), &value, sizeof(T));
      storage.validity[row] = values[row].has_value() ? 1 : 0;
      all_valid = all_valid && values[row].has_value();
    }
    auto column = base(id, name, type);
    column.values = storage.values.empty() ? nullptr : storage.values.data();
    column.values_bytes = storage.values.size();
    set_validity(column, storage, all_valid);
    columns_.push_back(column);
  }

  // `payloads` stored as given, including those of NULL rows (`valid` false).
  template <typename T>
  void fixed_payloads(std::uint32_t id, char const* name, sb::Type type,
                      std::vector<T> const& payloads, std::vector<bool> const& valid) {
    CHECK(payloads.size() == valid.size(), "fixed payloads and validity");
    auto& storage = storage_.emplace_back();
    storage.values.resize(payloads.size() * sizeof(T));
    storage.validity.resize(payloads.size());
    bool all_valid = true;
    for (std::size_t row = 0; row < payloads.size(); ++row) {
      std::memcpy(storage.values.data() + row * sizeof(T), &payloads[row], sizeof(T));
      storage.validity[row] = valid[row] ? 1 : 0;
      all_valid = all_valid && valid[row];
    }
    auto column = base(id, name, type);
    column.values = storage.values.empty() ? nullptr : storage.values.data();
    column.values_bytes = storage.values.size();
    set_validity(column, storage, all_valid);
    columns_.push_back(column);
  }

  void text(std::uint32_t id, char const* name, sb::Type type,
            std::vector<char const*> const& values) {
    auto& storage = storage_.emplace_back();
    storage.offsets.push_back(0);
    storage.validity.resize(values.size());
    bool all_valid = true;
    for (std::size_t row = 0; row < values.size(); ++row) {
      if (values[row] != nullptr) {
        auto const* begin = reinterpret_cast<std::uint8_t const*>(values[row]);
        storage.chars.insert(storage.chars.end(), begin, begin + std::strlen(values[row]));
      }
      storage.offsets.push_back(static_cast<std::int32_t>(storage.chars.size()));
      storage.validity[row] = values[row] != nullptr ? 1 : 0;
      all_valid = all_valid && values[row] != nullptr;
    }
    auto column = base(id, name, type);
    column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
    if (int64_text_mode()) {
      // Imported as a slice of a larger column: the offsets start past
      // leading bytes no row owns, which are not UTF-8.
      static constexpr std::array<std::uint8_t, 3> kSliced{0xff, 0xfe, 0x80};
      storage.chars.insert(storage.chars.begin(), kSliced.begin(), kSliced.end());
      for (auto const offset : storage.offsets) {
        storage.wide_offsets.push_back(std::int64_t{offset} + std::int64_t{kSliced.size()});
      }
      column.text_offset_width = sizeof(std::int64_t);
      column.text_offsets = storage.wide_offsets.data();
      column.text_offsets_bytes = storage.wide_offsets.size() * sizeof(std::int64_t);
    } else {
      column.text_offset_width = sizeof(std::int32_t);
      column.text_offsets = storage.offsets.data();
      column.text_offsets_bytes = storage.offsets.size() * sizeof(std::int32_t);
    }
    column.text_chars = storage.chars.empty() ? nullptr : storage.chars.data();
    column.text_chars_bytes = storage.chars.size();
    set_validity(column, storage, all_valid);
    columns_.push_back(column);
  }

  // Binary with Int64 `offsets` into `chars` as given, which may start past
  // bytes no row owns, as a sliced view's do; `validity` holds a byte per row.
  void sliced_binary(std::uint32_t id, char const* name, sb::Type type,
                     std::vector<std::uint8_t> chars, std::vector<std::int64_t> offsets,
                     std::vector<std::uint8_t> validity) {
    auto& storage = storage_.emplace_back();
    storage.chars = std::move(chars);
    storage.wide_offsets = std::move(offsets);
    storage.validity = std::move(validity);
    auto column = base(id, name, type);
    column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
    column.text_offset_width = sizeof(std::int64_t);
    column.text_offsets = storage.wide_offsets.data();
    column.text_offsets_bytes = storage.wide_offsets.size() * sizeof(std::int64_t);
    column.text_chars = storage.chars.data();
    column.text_chars_bytes = storage.chars.size();
    set_validity(column, storage, false);
    columns_.push_back(column);
  }

  // A decoded WKB sidecar fulfilling the Binary source field `id`, owned by
  // `geometry_owner` (a prepared geometry object's identity binds that
  // object), else by a fresh identity. The type declares the sidecar's SRID;
  // `declared_srid` can test an independent type fact at preflight.
  void geometry(std::uint32_t id, char const* name, bool nullable, Decoded decoded,
                std::int32_t sidecar_srid = 0,
                std::optional<cugeo_geometry_cudf_identity> geometry_owner = std::nullopt,
                std::optional<std::int32_t> declared_srid = std::nullopt,
                cugeo_geometry_cudf_decode_rejections const* rejections = nullptr,
                bool unconstrained_srid = false) {
    auto owner_desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
    owner_desc.state = decoded.geometry;
    owner_desc.release = decoded.native_bridge
        ? +[](void* value) { cugeo_geometry_cudf_spatial_geometry_release(value); }
        : release_geometry_owner;
    cugeo_geometry_cudf_external_owner* owner{};
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_external_owner_create(&owner_desc, &owner, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "owner create");
    owners_.push_back(owner);
    auto sidecar = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_geometry_sidecar_desc);
    sidecar.field_id = id;
    sidecar.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    sidecar.nullable = nullable ? 1 : 0;
    sidecar.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
    sidecar.field_name = bytes(name);
    sidecar.type_digest = *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
        decoded.info.family_mask, 1u, true, nullable, declared_srid.value_or(sidecar_srid),
        unconstrained_srid);
    sidecar.family_mask = decoded.info.family_mask;
    sidecar.axes = CUGEO_GEOMETRY_CUDF_AXES_XY;
    sidecar.srid = sidecar_srid;

    sidecar.row_count = rows_;
    sidecar.provider_object = decoded.geometry;

    sidecar.provider_object_kind = CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY;
    sidecar.provider_object_version = 1;
    sidecar.provider_identity =
        cugeo::geometry::cudf::test::spatial_provider_digest();
    sidecar.qualification_identity =
        cugeo::geometry::cudf::test::spatial_qualification_digest();
    sidecar.geometry_version = decoded.version;
    sidecar.geometry_owner = geometry_owner.value_or(next_identity());
    sidecar.row_domain_version = row_domain_version_;
    sidecar.row_domain_owner = row_domain_owner_;
    sidecar.storage_owner = owner;
    sidecar.cuda = &access_;
    if (rejections != nullptr && rejections->rejected != nullptr) {
      sidecar.rejected = rejections->rejected;
      sidecar.rejected_bytes = rejections->rejected_bytes;
      sidecar.rejection_status = rejections->status;
      sidecar.rejection_encoding = rejections->encoding;
      sidecar.rejection_message = bytes(rejections->message);
    }
    sidecars_.push_back(sidecar);
  }

  cugeo_geometry_cudf_provider_geometry_sidecar_desc& geometry_descriptor(std::size_t ordinal) {
    return sidecars_.at(ordinal);
  }

  // Import the ordinary columns as CUDA-resident copies (as a device reader
  // would hand them over) instead of host buffers.
  void device_columns() { device_columns_ = true; }

  void declare_wkb(std::uint32_t field, std::uint32_t families) {
    auto declaration = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_wkb_declaration_desc);
    declaration.field_id = field;
    declaration.declared_family_mask = families;
    declarations_.push_back(declaration);
  }

  struct Imported final {
    cugeo_geometry_cudf_status status{};
    std::string message;
    cugeo_geometry_cudf_table* table{};
  };

  cugeo_geometry_cudf_table* import(char const* input_id, char const* row_domain) {
    auto imported = try_import(input_id, row_domain);
    CHECK(imported.status == CUGEO_GEOMETRY_CUDF_SUCCESS && imported.table != nullptr, "table import %d %s",
          imported.status, imported.message.c_str());
    return imported.table;
  }

  Imported try_import(char const* input_id, char const* row_domain) {
    access_ = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
    access_.device_ordinal = context_.info.device_ordinal;
    access_.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
    access_.cuda_context = context_.info.cuda_context;
    access_.context_identity = context_.info.context_identity;
    if (device_columns_) move_columns_to_device();
    auto table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
    table.input_id = bytes(input_id);
    table.row_domain_name = bytes(row_domain);
    table.row_count = rows_;
    table.column_count = columns_.size();
    table.columns = columns_.data();
    table.table_version = next_identity();
    table.table_owner = next_identity();
    table.row_domain_version = row_domain_version_;
    table.row_domain_owner = row_domain_owner_;
    cugeo_geometry_cudf_table* output{};
    auto diag = diagnostic();
    cugeo_geometry_cudf_status status{};
    if (sidecars_.empty() && declarations_.empty()) {
      status = cugeo_geometry_cudf_table_import(context_.value, &table, &output, &diag);
    } else {
      auto spatial = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_spatial_table_desc);
      spatial.table = &table;
      spatial.geometry_count = sidecars_.size();
      spatial.geometries = sidecars_.empty() ? nullptr : sidecars_.data();
      spatial.wkb_declaration_count = declarations_.size();
      spatial.wkb_declarations = declarations_.empty() ? nullptr : declarations_.data();
      status = cugeo_geometry_cudf_table_import_provider_spatial(context_.value, &spatial, &output, &diag);
    }
    for (auto* owner : owners_) cugeo_geometry_cudf_external_owner_release(owner);
    owners_.clear();
    application_resource::after_call("table import");
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) application_resource::sample("table import");
    return {status, diag.message, status == CUGEO_GEOMETRY_CUDF_SUCCESS ? output : nullptr};
  }

 private:
  struct Storage final {
    std::vector<std::uint8_t> values;
    std::vector<std::int32_t> offsets;
    std::vector<std::int64_t> wide_offsets;
    std::vector<std::uint8_t> chars;
    std::vector<std::uint8_t> validity;
  };

  cugeo_geometry_cudf_column_desc base(std::uint32_t id, char const* name, sb::Type const& type) const {
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
    column.field_id = id;
    column.logical_type = type.logical;
    column.decimal_precision = type.precision;
    column.decimal_scale = type.scale;
    column.time_unit = type.unit;
    column.timestamp_adjusted_to_utc = type.adjusted;
    column.type_digest = sb::type_digest(type);
    column.nullable = type.nullable ? 1 : 0;
    column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
    column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    column.field_name = bytes(name);
    column.row_count = rows_;
    column.column_version = next_identity();
    column.column_owner = next_identity();
    return column;
  }

  static void release_device_columns(void* state) {
    delete static_cast<std::vector<std::unique_ptr<DeviceBytes>>*>(state);
  }

  void move_columns_to_device() {
    auto buffers = std::make_unique<std::vector<std::unique_ptr<DeviceBytes>>>();
    auto const copy = [&](void const* source, std::uint64_t size) -> void const* {
      if (source == nullptr || size == 0) return source;
      buffers->push_back(std::make_unique<DeviceBytes>(context_.cuda(), source, size));
      return buffers->back()->get<void>();
    };
    for (auto& column : columns_) {
      column.values = copy(column.values, column.values_bytes);
      column.text_offsets = copy(column.text_offsets, column.text_offsets_bytes);
      column.text_chars =
          static_cast<std::uint8_t const*>(copy(column.text_chars, column.text_chars_bytes));
      column.validity.data = copy(column.validity.data, column.validity.byte_length);
    }
    auto owner_desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
    owner_desc.state = buffers.get();
    owner_desc.release = release_device_columns;
    cugeo_geometry_cudf_external_owner* owner{};
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_external_owner_create(&owner_desc, &owner, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "owner create");
    buffers.release();
    owners_.push_back(owner);
    for (auto& column : columns_) {
      column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      column.storage_owner = owner;
      column.cuda = &access_;
    }
  }

  static void set_validity(cugeo_geometry_cudf_column_desc& column, Storage const& storage, bool all_valid) {
    column.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
    if (all_valid) {
      column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    } else {
      column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW;
      column.validity.data = storage.validity.data();
      column.validity.byte_length = storage.validity.size();
    }
  }

  Context const& context_;
  std::uint64_t rows_{};
  cugeo_geometry_cudf_identity row_domain_version_{};
  cugeo_geometry_cudf_identity row_domain_owner_{};
  std::deque<Storage> storage_;
  std::vector<cugeo_geometry_cudf_column_desc> columns_;
  std::vector<cugeo_geometry_cudf_provider_geometry_sidecar_desc> sidecars_;
  std::vector<cugeo_geometry_cudf_provider_wkb_declaration_desc> declarations_;
  std::vector<cugeo_geometry_cudf_external_owner*> owners_;
  cugeo_geometry_cudf_cuda_access access_{};
  bool device_columns_{};
};

template <typename T, std::size_t N>
std::vector<std::optional<T>> slice(std::optional<T> const (&values)[N], std::size_t begin,
                                    std::size_t end) {
  return {values + begin, values + end};
}
template <std::size_t N>
std::vector<char const*> slice(char const* const (&values)[N], std::size_t begin,
                               std::size_t end) {
  return {values + begin, values + end};
}

// How import_trip decodes the pickups: the decode layout `kind` (CUGEO_GEOMETRY_CUDA_POINT,
// CUGEO_GEOMETRY_CUDA_REGION or CUGEO_GEOMETRY_CUDA_ANY) under the families a file schema declares
// (`declared_families`, 0: none).
struct PickupDecode final {
  std::uint32_t kind{CUGEO_GEOMETRY_CUDA_POINT};
  std::uint32_t declared_families{};
};

// Trip rows [begin, end) with every column (fields 1-14; 2 and 3 as decoded
// sidecars: the dropoffs in the Point layout, the pickups as `pickup`
// decodes them).
[[maybe_unused]] cugeo_geometry_cudf_table* import_trip(Context const& context, std::size_t begin, std::size_t end,
                         bool pickup_nullable = true,
                         std::vector<std::optional<std::int64_t>> const* far = nullptr,
                         PickupDecode pickup = {}) {
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(trip::kId, "id", sb::int64(false), slice(oracle::kTripId, begin, end));
  table.fixed<std::int64_t>(trip::kFare, "fare", sb::decimal(15, 2, true),
                            slice(oracle::kTripFareCents, begin, end));
  table.fixed<double>(trip::kTip, "tip", sb::float64(true), slice(oracle::kTripTip, begin, end));
  table.fixed<std::int64_t>(trip::kPickupTs, "pickup_ts", sb::timestamp_ms(true),
                            slice(oracle::kTripEventMs, begin, end));
  table.fixed<std::int64_t>(trip::kDropoffTs, "dropoff_ts", sb::timestamp_us(true),
                            slice(oracle::kTripDropoffUs, begin, end));
  table.text(trip::kVendor, "vendor", sb::text(true), slice(oracle::kTripVendor, begin, end));
  table.fixed<std::int32_t>(trip::kPassengers, "passengers", sb::int32(true),
                            slice(oracle::kTripPassengers, begin, end));
  table.fixed<std::int64_t>(trip::kPickupTsUs, "pickup_ts_us", sb::timestamp_us(true),
                            slice(oracle::kTripPickupUs, begin, end));
  table.fixed<std::int64_t>(trip::kRideMs, "ride_ms", sb::duration_ms(true),
                            slice(oracle::kTripRideMs, begin, end));
  table.fixed<std::int64_t>(trip::kFarTsUs, "far_ts", sb::timestamp_us(true),
                            far == nullptr ? slice(oracle::kTripFarUs, begin, end)
                                           : std::vector<std::optional<std::int64_t>>(
                                                 far->begin() + begin, far->begin() + end));
  table.fixed<std::int64_t>(trip::kBig, "big", sb::int64(true),
                            slice(oracle::kTripBig, begin, end));
  table.fixed<std::int64_t>(trip::kRkey, "rkey", sb::int64(true),
                            slice(oracle::kTripRkey, begin, end));
  table.geometry(trip::kPickupWkb, "pickup_wkb", pickup_nullable,
                 decode_wkb(context, slice(oracle::kTripPickupWkb, begin, end), pickup.kind, 0,
                            nullptr, pickup.declared_families));
  table.geometry(trip::kDropoffWkb, "dropoff_wkb", true,
                 decode_wkb(context, slice(oracle::kTripDropoffWkb, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(sb::kTrip, sb::kTripRows);
}

[[maybe_unused]] cugeo_geometry_cudf_table* import_zone(Context const& context) {
  TableImport table(context, oracle::kZoneRows);
  std::vector<std::optional<std::int64_t>> ids(std::begin(oracle::kZoneId),
                                               std::end(oracle::kZoneId));
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
  table.text(zone::kName, "name", sb::text(false),
             slice(oracle::kZoneName, 0, oracle::kZoneRows));
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", false,
                 decode_wkb(context, slice(oracle::kZoneBoundaryWkb, 0, oracle::kZoneRows),
                            CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(sb::kZone, sb::kZoneRows);
}

// A one-row `zone` named `name` whose boundary is the oracle's
// LINESTRING (0 0, 10 10), or with `multi` the MULTILINESTRING of that one
// line (decoded as CUGEO_GEOMETRY_CUDA_ANY: observed family LineString or MultiLineString).
[[maybe_unused]] cugeo_geometry_cudf_table* import_line_zone(Context const& context, char const* name,
                                               bool multi) {
  std::string wkb = multi ? "010500000001000000010200000002000000" : "010200000002000000";
  for (double value : {0.0, 0.0, 10.0, 10.0}) {
    std::uint8_t raw[8];
    std::memcpy(raw, &value, sizeof(raw));
    for (auto byte : raw) {
      constexpr char digits[] = "0123456789abcdef";
      wkb += digits[byte >> 4u];
      wkb += digits[byte & 0x0fu];
    }
  }
  TableImport table(context, 1);
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), {std::int64_t{9}});
  table.text(zone::kName, "name", sb::text(false), {name});
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", false,
                 decode_wkb(context, {wkb.c_str()}, CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(sb::kZone, sb::kZoneRows);
}


struct HostColumn final {
  std::uint32_t logical{};
  std::int32_t precision{};
  std::int32_t scale{};
  std::uint32_t unit{};
  bool nullable{};
  std::uint32_t layout{};
  std::uint32_t geometry_type{};
  std::vector<std::uint8_t> values;
  std::vector<std::int64_t> offsets;
  std::vector<std::uint8_t> chars;
  std::vector<std::uint8_t> validity;

  [[nodiscard]] bool valid(std::size_t row) const {
    return !nullable || validity.at(row) != 0;
  }
  template <typename T>
  [[nodiscard]] T fixed(std::size_t row) const {
    CHECK((row + 1) * sizeof(T) <= values.size(), "fixed cell extent");
    T value{};
    std::memcpy(&value, values.data() + row * sizeof(T), sizeof(T));
    return value;
  }
  [[nodiscard]] std::int64_t integer(std::size_t row) const {
    switch (logical) {
      case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
      case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return fixed<std::int32_t>(row);
      case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
      case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
        return fixed<std::int64_t>(row);
      default: CHECK(false, "integer cell of logical type %u", logical);
    }
    return 0;
  }
  [[nodiscard]] std::string text(std::size_t row) const {
    return {reinterpret_cast<char const*>(chars.data()) + offsets.at(row),
            static_cast<std::size_t>(offsets.at(row + 1) - offsets.at(row))};
  }
};

struct HostResult final {
  std::uint64_t rows{};
  std::vector<std::string> names;
  std::vector<HostColumn> columns;
};

// The unbound Arrow device export of `result` holds, in each BOOLEAN child,
// the packed bits and validity of the host copy.
void compare_boolean_device_export(cugeo_geometry_cudf_result* result, HostResult const& host) {
  auto const boolean = [](HostColumn const& column) {
    return column.logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
  };
  if (std::none_of(host.columns.begin(), host.columns.end(), boolean)) return;
  ArrowSchema schema{};
  ArrowDeviceArray device{};
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_result_export_arrow_device(result, nullptr, nullptr, &schema, &device, &diag);
  application_resource::after_call("device export");
  CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS, "BOOLEAN device export %d %s", status, diag.message);
  CHECK(cudaEventSynchronize(*static_cast<cudaEvent_t const*>(device.sync_event)) ==
            cudaSuccess,
        "export event");
  auto const& root = device.array;
  CHECK(static_cast<std::size_t>(root.n_children) == host.columns.size(), "export children");
  auto const bits = [](ArrowArray const& child, int buffer) {
    std::vector<std::uint8_t> out((child.offset + child.length + 7) / 8);
    if (!out.empty() && child.buffers[buffer] != nullptr) {
      CHECK(cudaMemcpy(out.data(), child.buffers[buffer], out.size(), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            "export copy");
    }
    return out;
  };
  for (std::size_t index = 0; index < host.columns.size(); ++index) {
    auto const& column = host.columns[index];
    if (!boolean(column)) continue;
    auto const& child = *root.children[index];
    CHECK(std::string_view{schema.children[index]->format} == "b", "BOOLEAN format %s",
          schema.children[index]->format);
    CHECK(static_cast<std::uint64_t>(child.length) == host.rows, "BOOLEAN export length");
    auto const values = bits(child, 1);
    auto const validity = bits(child, 0);
    std::int64_t nulls = 0;
    for (std::uint64_t row = 0; row < host.rows; ++row) nulls += column.valid(row) ? 0 : 1;
    CHECK(child.null_count == nulls,
          "BOOLEAN column %zu null_count %lld, host nulls %lld", index,
          static_cast<long long>(child.null_count), static_cast<long long>(nulls));
    for (std::uint64_t row = 0; row < host.rows; ++row) {
      auto const at = static_cast<std::uint64_t>(child.offset) + row;
      auto const bit = [&](std::vector<std::uint8_t> const& map) {
        return ((map[at / 8] >> (at % 8)) & 1u) != 0;
      };
      bool const valid = child.buffers[0] == nullptr || bit(validity);
      CHECK(valid == column.valid(row), "BOOLEAN column %zu row %llu validity", index,
            static_cast<unsigned long long>(row));
      CHECK(!valid || bit(values) == (column.fixed<std::uint8_t>(row) != 0),
            "BOOLEAN column %zu row %llu value", index, static_cast<unsigned long long>(row));
    }
    ++application_resource::application()->boolean_exports;
    g_checks += 3;
  }
  schema.release(&schema);
  root.release(&device.array);
}

HostResult to_host(cugeo_geometry_cudf_result* result) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_result_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_get_info(result, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "result info");
  std::vector<cugeo_geometry_cudf_host_column_layout> layouts(info.column_count,
                                                CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_column_layout));
  auto layout = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_table_layout);
  layout.column_count = info.column_count;
  layout.columns = layouts.data();
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_get_host_layout(result, &layout, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "host layout %s", diag.message);
  HostResult host;
  host.rows = layout.row_count;
  ArrowSchema schema{};
  CHECK(cugeo_geometry_cudf_result_export_arrow_schema(result, nullptr, &schema, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "result schema %s", diag.message);
  CHECK(static_cast<std::uint64_t>(schema.n_children) == info.column_count, "schema arity");
  for (std::int64_t i = 0; i < schema.n_children; ++i) {
    auto const* name = schema.children[i]->name;
    host.names.emplace_back(name == nullptr ? "" : name);
  }
  schema.release(&schema);
  host.columns.resize(info.column_count);
  std::vector<cugeo_geometry_cudf_mutable_host_column_desc> outputs(
      info.column_count, CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_column_desc));
  for (std::size_t i = 0; i < layouts.size(); ++i) {
    auto const& required = layouts[i];
    auto& column = host.columns[i];
    column.logical = required.logical_type;
    column.precision = required.decimal_precision;
    column.scale = required.decimal_scale;
    column.unit = required.time_unit;
    column.nullable = required.nullable != 0;
    column.layout = required.layout;
    column.geometry_type = required.geometry_type;
    column.values.resize(required.values_bytes);
    column.offsets.resize(required.text_offsets_bytes / sizeof(std::int64_t));
    column.chars.resize(required.text_chars_bytes);
    column.validity.resize(required.validity_bytes);
    auto& output = outputs[i];
    output.field_id = required.field_id;
    output.logical_type = required.logical_type;
    output.decimal_precision = required.decimal_precision;
    output.decimal_scale = required.decimal_scale;
    output.time_unit = required.time_unit;
    output.timestamp_adjusted_to_utc = required.timestamp_adjusted_to_utc;
    output.type_digest = required.type_digest;
    output.nullable = required.nullable;
    output.layout = required.layout;
    output.geometry_type = required.geometry_type;
    output.field_name = required.field_name;
    output.row_count = required.row_count;
    output.values = column.values.empty() ? nullptr : column.values.data();
    output.values_bytes = column.values.size();
    output.text_offsets = column.offsets.empty() ? nullptr : column.offsets.data();
    output.text_offsets_bytes = required.text_offsets_bytes;
    output.text_chars = column.chars.empty() ? nullptr : column.chars.data();
    output.text_chars_bytes = column.chars.size();
    output.validity = column.validity.empty() ? nullptr : column.validity.data();
    output.validity_bytes = column.validity.size();
  }
  auto table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_table_desc);
  table.shape = layout.shape;
  table.row_count = layout.row_count;
  table.column_count = outputs.size();
  table.columns = outputs.data();
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_to_host(result, &table, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "to host %s",
        diag.message);
  application_resource::sample("to_host");
  if (application_resource::application() != nullptr) {
    compare_boolean_device_export(result, host);
  }
  return host;
}

}
