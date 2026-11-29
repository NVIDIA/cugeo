// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "partition_cache.hpp"

#include "geometry_storage_spans.hpp"

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "handles.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "prepared_point_region_count_consumer.hpp"
#include "runtime_bridge.hpp"
#include "spatial_status.hpp"
#include "spill_store.hpp"
#include "table_records.hpp"
#include "table_validation.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>

#include <rmm/device_buffer.hpp>

#include <chrono>
#include <exception>
#include <memory_resource>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::uint64_t kSpanAlignment = 256;

// One device span's bytes in the spill store.
struct Span final {
  std::uint64_t offset{};
  std::uint64_t bytes{};
};

struct StoredColumn final {
  ColumnPreflight column;
  std::string field_name;
  Span values, offsets, chars, validity;
};

struct StoredGeometry final {
  GeometryPreflight geometry;
  std::string field_name;
  cugeo_geometry_cuda_geometry_desc storage{};
  cugeo_geometry_cuda_family_mask family_mask{};
  cugeo_geometry_cuda_axes_mask axes_mask{};
  Span spans[kGeometryStorageSpans];  // each_geometry_span order
  // The table's copy of its rejection mask, with its message.
  Span rejected;
  std::string rejection_message;
};

struct StoredPartition final {
  std::string input_id;
  std::string row_domain_name;
  std::uint64_t row_count{};
  std::uint64_t first{};
  cugeo_geometry_cudf_identity table_version{}, table_owner{}, row_domain_version{}, row_domain_owner{};
  std::vector<StoredColumn> columns;
  std::vector<StoredGeometry> geometries;
};

std::string text_of(TablePreflight const& table, TableTextIndex index) {
  auto const* data = reinterpret_cast<char const*>(table.text.data()) + index.offset;
  return {data, index.size};
}

cugeo_geometry_cudf_bytes bytes_of(std::string const& text) {
  return {reinterpret_cast<std::uint8_t const*>(text.data()), text.size()};
}

std::uint64_t align_span(std::uint64_t bytes) {
  return (bytes + kSpanAlignment - 1) / kSpanAlignment * kSpanAlignment;
}

double elapsed_ms(std::chrono::steady_clock::time_point started) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
      .count();
}

// A rebuilt partition's device storage; the external owner frees it.
struct RestoredStorage final {
  std::vector<rmm::device_buffer> buffers;
};

void release_restored(void* state) { delete static_cast<RestoredStorage*>(state); }

struct OwnerReference final {
  cugeo_geometry_cudf_external_owner* value{};
  ~OwnerReference() {
    if (value != nullptr) release_external_owner(value);
  }
};

void release_geometry(void* state) { cugeo_geometry_cuda_geometry_release(static_cast<cugeo_geometry_cuda_geometry*>(state)); }

// Device storage for `spans` in one allocation appended to `storage`, read
// back from `store`: each span's address (null for an empty span).
std::vector<void*> place(SpillStore& store, std::vector<Span const*> const& spans,
                         RestoredStorage& storage, ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref resource) {
  std::uint64_t total{};
  for (auto const* span : spans) total += align_span(span->bytes);
  std::vector<void*> pointers(spans.size(), nullptr);
  if (total == 0) return pointers;
  auto& buffer = storage.buffers.emplace_back(total, stream, resource);
  std::vector<SpillStore::Segment> segments;
  std::uint64_t offset{};
  for (std::size_t i = 0; i < spans.size(); ++i) {
    if (spans[i]->bytes == 0) continue;
    pointers[i] = static_cast<std::byte*>(buffer.data()) + offset;
    segments.push_back({spans[i]->offset, spans[i]->bytes, pointers[i]});
    offset += align_span(spans[i]->bytes);
  }
  store.read(segments, stream);
  return pointers;
}

// Reads a stored geometry's spans into the storage CugeoGeometryCuda allocated for
// it (cugeo_geometry_cuda_geometry_fill_device).
struct GeometryFill final {
  SpillStore* store{};
  StoredGeometry const* stored{};
  ::cuda::stream_ref stream;
  std::exception_ptr failure;
};

int fill_geometry(void* state, cugeo_geometry_cuda_cuda_geometry_desc const* storage) {
  auto& fill = *static_cast<GeometryFill*>(state);
  try {
    auto target = storage->geometry;
    std::vector<SpillStore::Segment> segments;
    each_geometry_span(target, [&](std::size_t span, void const*& pointer, std::uint64_t bytes) {
      auto const& stored = fill.stored->spans[span];
      if (stored.bytes != bytes) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partition geometry span extent");
      }
      if (bytes != 0) segments.push_back({stored.offset, bytes, const_cast<void*>(pointer)});
    });
    fill.store->read(segments, fill.stream);
    return 0;
  } catch (...) {
    fill.failure = std::current_exception();
    return 1;
  }
}

// A provider-owned geometry equal to the stored one, its storage read back
// straight into CugeoGeometryCuda's own allocation (revalidated there), as a decode
// owns its output: the table adapter admits it as it admitted the original
// and the owned budget counts its bytes once. StatusError
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED when that budget refuses it.
cugeo_geometry_cuda_geometry* restore_geometry(SpillStore& store, StoredGeometry const& stored,
                                 NativeContextState& native, ::cuda::stream_ref stream) {
  auto shape = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
  shape.geometry = stored.storage;
  each_geometry_span(shape.geometry,
                     [](std::size_t, void const*& pointer, std::uint64_t) { pointer = nullptr; });
  shape.family_mask = stored.family_mask;
  shape.axes_mask = stored.axes_mask;
  shape.cuda_context = native.cuda_context();
  shape.producer_stream = reinterpret_cast<CUstream>(stream.get());
  shape.device_ordinal = native.device_ordinal();
  GeometryFill fill{&store, &stored, stream, {}};
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* geometry{};
  auto const status = cugeo_geometry_cuda_geometry_fill_device(native.spatial_context(), &shape, fill_geometry,
                                                 &fill, &geometry, &stats, &diagnostic);
  if (fill.failure) std::rethrow_exception(fill.failure);
  require_spatial_status(status, "restore partition geometry");
  return geometry;
}

cugeo_geometry_cudf_cuda_access ready_access(CudaClaimPreflight const& claim) {
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = claim.device_ordinal;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  access.cuda_context = claim.cuda_context;
  access.context_identity = claim.context_identity;
  return access;
}

}

struct PartitionCache::State final {
  explicit State(RetainedLeases leases) noexcept : retained_leases(leases) {}
  cugeo_geometry_cudf_context* context{};
  RetainedLeases retained_leases;
  SpillStore store;
  std::vector<StoredPartition> partitions;
  std::uint64_t restores{};
  double store_ms{};
  double restore_ms{};

  Span append(std::uintptr_t address, std::uint64_t bytes, ::cuda::stream_ref stream) {
    if (bytes == 0) return {};
    return {store.append(reinterpret_cast<void const*>(address), bytes, stream), bytes};
  }
};

PartitionCache::PartitionCache(cugeo_geometry_cudf_context* context, RetainedLeases retained_leases)
    : state_(std::make_unique<State>(retained_leases)) {
  if (context == nullptr || context->native_state() == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partition cache context");
  }
  state_->context = context;
}

PartitionCache::~PartitionCache() = default;

bool PartitionCache::store(cugeo_geometry_cudf_table* table, std::uint64_t first, ::cuda::stream_ref stream) {
  auto const started = std::chrono::steady_clock::now();
  auto const& metadata = table->metadata();
  for (auto const& column : metadata.columns) {
    if (column.residency != CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA || !column.has_cuda_claim) return false;
  }
  for (auto const& geometry : metadata.geometries) {
    if (geometry.provider_object_kind != CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY ||
        geometry.provider_object_handle == 0) {
      return false;
    }
  }
  StoredPartition partition;
  partition.input_id = text_of(metadata, metadata.input_id);
  partition.row_domain_name = text_of(metadata, metadata.row_domain_name);
  partition.row_count = metadata.row_count;
  partition.first = first;
  partition.table_version = metadata.table_version;
  partition.table_owner = metadata.table_owner;
  partition.row_domain_version = metadata.row_domain_version;
  partition.row_domain_owner = metadata.row_domain_owner;
  auto& state = *state_;
  for (auto const& column : metadata.columns) {
    StoredColumn stored{column, text_of(metadata, column.field_name), {}, {}, {}, {}};
    stored.values = state.append(column.values_address, column.values_bytes, stream);
    stored.offsets = state.append(column.text_offsets_address, column.text_offsets_bytes, stream);
    stored.chars = state.append(column.text_chars_address, column.text_chars_bytes, stream);
    stored.validity =
        state.append(column.validity.data_address, column.validity.byte_length, stream);
    partition.columns.push_back(std::move(stored));
  }
  auto const* native_table = static_cast<NativeTableState const*>(table->native_state());
  for (std::size_t ordinal = 0; ordinal < metadata.geometries.size(); ++ordinal) {
    auto const& geometry = metadata.geometries[ordinal];
    StoredGeometry stored{geometry, text_of(metadata, geometry.field_name), {}, {}, {}, {}, {}, {}};
    if (auto const* rejections = native_table->geometry_rejections(ordinal)) {
      stored.rejected = state.append(reinterpret_cast<std::uintptr_t>(rejections->rows.head()),
                                     static_cast<std::uint64_t>(rejections->rows.size()), stream);
      stored.rejection_message = rejections->message;
    }
    auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    auto owner = sdk_device_lease(state.retained_leases);
    owner.acquire(
        [&](cugeo_geometry_cuda_device_lease** lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
          return cugeo_geometry_cuda_geometry_borrow_storage_device(
              reinterpret_cast<cugeo_geometry_cuda_geometry*>(geometry.provider_object_handle),
              reinterpret_cast<CUstream>(stream.get()), &view, lease, diagnostic);
        },
        "borrow partition geometry storage");
    each_geometry_span(view.geometry, [&](std::size_t index, void const*& pointer,
                                          std::uint64_t bytes) {
      stored.spans[index] =
          state.append(reinterpret_cast<std::uintptr_t>(pointer), bytes, stream);
      pointer = nullptr;
    });
    owner.release("release partition geometry storage");
    stored.storage = view.geometry;
    stored.family_mask = view.family_mask;
    stored.axes_mask = view.axes_mask;
    partition.geometries.push_back(std::move(stored));
  }
  state.partitions.push_back(std::move(partition));
  state.store_ms += elapsed_ms(started);
  return true;
}

cugeo_geometry_cudf_table* PartitionCache::restore(std::size_t index, ::cuda::stream_ref stream) {
  auto& state = *state_;
  if (index >= state.partitions.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partition cache index");
  }
  auto const started = std::chrono::steady_clock::now();
  auto const& partition = state.partitions[index];
  auto& native = *static_cast<NativeContextState*>(state.context->native_state());
  auto const resource = native.input_resource();

  // One allocation for the ordinary columns and the geometries' rejection
  // masks, each span at an aligned offset in it.
  auto storage = std::make_unique<RestoredStorage>();
  std::vector<Span const*> column_spans;
  for (auto const& column : partition.columns) {
    column_spans.insert(column_spans.end(),
                        {&column.values, &column.offsets, &column.chars, &column.validity});
  }
  for (auto const& geometry : partition.geometries) column_spans.push_back(&geometry.rejected);
  auto const column_pointers = place(state.store, column_spans, *storage, stream, resource);
  auto const rejection_pointers = 4 * partition.columns.size();

  auto owner_desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
  owner_desc.state = storage.get();
  owner_desc.release = release_restored;
  OwnerReference owner{create_external_owner(owner_desc, std::pmr::get_default_resource())};
  (void)storage.release();

  std::vector<cugeo_geometry_cudf_cuda_access> access;
  access.reserve(partition.columns.size() + partition.geometries.size());
  std::vector<cugeo_geometry_cudf_column_desc> columns;
  columns.reserve(partition.columns.size());
  for (std::size_t c = 0; c < partition.columns.size(); ++c) {
    auto const& stored = partition.columns[c];
    auto const& source = stored.column;
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
    column.field_id = source.field_id;
    column.logical_type = source.logical_type;
    column.decimal_precision = source.decimal_precision;
    column.decimal_scale = source.decimal_scale;
    column.time_unit = source.time_unit;
    column.timestamp_adjusted_to_utc = source.timestamp_adjusted_to_utc;
    column.type_digest = source.type_digest;
    column.nullable = source.nullable ? 1u : 0u;
    column.residency = source.residency;
    column.layout = source.layout;
    column.field_name = bytes_of(stored.field_name);
    column.row_count = source.row_count;
    column.values = column_pointers[4 * c];
    column.values_bytes = source.values_bytes;
    column.text_offset_width = source.text_offset_width;
    column.text_offsets = column_pointers[4 * c + 1];
    column.text_offsets_bytes = source.text_offsets_bytes;
    column.text_chars = static_cast<std::uint8_t const*>(column_pointers[4 * c + 2]);
    column.text_chars_bytes = source.text_chars_bytes;
    column.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
    column.validity.encoding = source.validity.encoding;
    column.validity.data = column_pointers[4 * c + 3];
    column.validity.byte_length = source.validity.byte_length;
    column.validity.bit_offset = source.validity.bit_offset;
    column.column_version = source.column_version;
    column.column_owner = source.column_owner;
    column.storage_owner = owner.value;
    access.push_back(ready_access(source.cuda));
    column.cuda = &access.back();
    columns.push_back(column);
  }
  auto table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
  table.input_id = bytes_of(partition.input_id);
  table.row_domain_name = bytes_of(partition.row_domain_name);
  table.row_count = partition.row_count;
  table.column_count = columns.size();
  table.columns = columns.empty() ? nullptr : columns.data();
  table.table_version = partition.table_version;
  table.table_owner = partition.table_owner;
  table.row_domain_version = partition.row_domain_version;
  table.row_domain_owner = partition.row_domain_owner;

  cugeo_geometry_cudf_table* output{};
  auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  cugeo_geometry_cudf_status status{};
  std::vector<cugeo_geometry_cudf_provider_wkb_declaration_desc> declarations;
  for (auto const& stored : partition.columns) {
    if (stored.column.wkb_declared_family_mask == 0) continue;
    auto declaration = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_wkb_declaration_desc);
    declaration.field_id = stored.column.field_id;
    declaration.declared_family_mask = stored.column.wkb_declared_family_mask;
    declarations.push_back(declaration);
  }
  if (partition.geometries.empty() && declarations.empty()) {
    status = runtime_table_import(state.context, &table, &output, &diagnostic);
  } else {
    std::vector<OwnerReference> geometry_owners(partition.geometries.size());
    std::vector<cugeo_geometry_cudf_provider_geometry_sidecar_desc> sidecars;
    sidecars.reserve(partition.geometries.size());
    for (std::size_t g = 0; g < partition.geometries.size(); ++g) {
      auto const& stored = partition.geometries[g];
      auto* geometry = restore_geometry(state.store, stored, native, stream);
      auto geometry_owner = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
      geometry_owner.state = geometry;
      geometry_owner.release = release_geometry;
      try {
        geometry_owners[g].value =
            create_external_owner(geometry_owner, std::pmr::get_default_resource());
      } catch (...) {
        cugeo_geometry_cuda_geometry_release(geometry);
        throw;
      }
      auto const& source = stored.geometry;
      auto sidecar = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_geometry_sidecar_desc);
      sidecar.field_id = source.field_id;
      sidecar.logical_type = source.logical_type;
      sidecar.nullable = source.nullable ? 1u : 0u;
      sidecar.layout = source.layout;
      sidecar.field_name = bytes_of(stored.field_name);
      sidecar.type_digest = source.type_digest;
      sidecar.family_mask = source.family_mask;
      sidecar.axes = source.axes;
      sidecar.srid = source.srid;
      sidecar.row_count = source.row_count;
      sidecar.provider_object = geometry;
      sidecar.provider_object_kind = source.provider_object_kind;
      sidecar.provider_object_version = source.provider_object_version;
      sidecar.provider_identity = source.provider_identity;
      sidecar.qualification_identity = source.qualification_identity;
      sidecar.geometry_version = source.geometry_version;
      sidecar.geometry_owner = source.geometry_owner;
      sidecar.row_domain_version = source.row_domain_version;
      sidecar.row_domain_owner = source.row_domain_owner;
      sidecar.storage_owner = geometry_owners[g].value;
      if (stored.rejected.bytes != 0) {
        sidecar.rejected = static_cast<std::uint8_t const*>(column_pointers[rejection_pointers + g]);
        sidecar.rejected_bytes = stored.rejected.bytes;
        sidecar.rejection_status = source.rejection_status;
        sidecar.rejection_encoding = source.rejection_encoding;
        sidecar.rejection_message = bytes_of(stored.rejection_message);
      }
      access.push_back(ready_access(source.cuda));
      sidecar.cuda = &access.back();
      sidecars.push_back(sidecar);
    }
    auto provider = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_spatial_table_desc);
    provider.table = &table;
    provider.geometry_count = sidecars.size();
    provider.geometries = sidecars.empty() ? nullptr : sidecars.data();
    provider.wkb_declaration_count = declarations.size();
    provider.wkb_declarations = declarations.empty() ? nullptr : declarations.data();
    status = runtime_table_import_provider_spatial(state.context, &provider, &output, &diagnostic);
  }
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    diagnostic.message[sizeof(diagnostic.message) - 1] = '\0';
    throw StatusError(status, diagnostic.message[0] == '\0' ? "import restored partition"
                                                            : diagnostic.message);
  }
  ++state.restores;
  state.restore_ms += elapsed_ms(started);
  return output;
}

std::size_t PartitionCache::partitions() const noexcept { return state_->partitions.size(); }

std::uint64_t PartitionCache::first_row(std::size_t index) const {
  return state_->partitions.at(index).first;
}

std::uint64_t PartitionCache::bytes() const noexcept { return state_->store.bytes(); }
std::uint64_t PartitionCache::host_bytes() const noexcept { return state_->store.host_bytes(); }
std::uint64_t PartitionCache::restores() const noexcept { return state_->restores; }
double PartitionCache::store_ms() const noexcept { return state_->store_ms; }
double PartitionCache::restore_ms() const noexcept { return state_->restore_ms; }

}
