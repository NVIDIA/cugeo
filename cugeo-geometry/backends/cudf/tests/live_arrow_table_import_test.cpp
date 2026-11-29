// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Coordinate and CRS expectations come from stored reference captures;
// Arrow and GeoArrow layouts use independent format models.
#include "arrow_import_test_support.hpp"
#include "context_core.hpp"
#include "identity.hpp"
#include "native_context_state.hpp"
#include "native_ops.hpp"
#include "native_table_admission.hpp"
#include "native_table_state.hpp"
#include "api_boundary.hpp"
#include "support/failing_resource.hpp"
#include "table_records.hpp"
#include "stage_program_builder.hpp"
#include "support/failing_pop_context.hpp"

#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <memory_resource>
#include <span>
#include <optional>
#include <utility>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace {
std::atomic<std::uint64_t> native_state_destructions{};
std::atomic<cugeo_geometry_cudf_table_native_state_destroy_fn> native_state_destroy{};

void observe_native_state_destruction(void* state) noexcept {
  ++native_state_destructions;
  native_state_destroy.load()(state);
}
}

extern "C" cugeo_geometry_cudf_table* real_copy_table(
    cugeo_geometry_cudf_context*, cugeo::geometry::cudf::detail::TablePreflight const&, std::pmr::memory_resource*,
    void*, cugeo_geometry_cudf_table_native_state_destroy_fn)
    __asm__("__real_" CUGEO_GEOMETRY_CUDF_COPY_TABLE_SYMBOL);
extern "C" cugeo_geometry_cudf_table* observed_copy_table(
    cugeo_geometry_cudf_context*, cugeo::geometry::cudf::detail::TablePreflight const&, std::pmr::memory_resource*,
    void*, cugeo_geometry_cudf_table_native_state_destroy_fn)
    __asm__("__wrap_" CUGEO_GEOMETRY_CUDF_COPY_TABLE_SYMBOL);

extern "C" cugeo_geometry_cudf_table* observed_copy_table(
    cugeo_geometry_cudf_context* context, cugeo::geometry::cudf::detail::TablePreflight const& preflight,
    std::pmr::memory_resource* resource, void* state,
    cugeo_geometry_cudf_table_native_state_destroy_fn destroy) {
  // copy_native_table supplies one destruction callback for this fixture's native states.
  if (state != nullptr && destroy != nullptr) {
    native_state_destroy.store(destroy);
    destroy = observe_native_state_destruction;
  }
  return real_copy_table(context, preflight, resource, state, destroy);
}

namespace {

// Arrow `ARROW:extension:*` metadata in the C data interface encoding.
std::string extension_metadata(std::string_view name, std::string_view const* value) {
  std::string out;
  auto put = [&](std::string_view part) {
    auto const size = static_cast<std::int32_t>(part.size());
    out.append(reinterpret_cast<char const*>(&size), sizeof(size));
    out.append(part);
  };
  std::int32_t const pairs = value == nullptr ? 1 : 2;
  out.append(reinterpret_cast<char const*>(&pairs), sizeof(pairs));
  put("ARROW:extension:name");
  put(name);
  if (value != nullptr) {
    put("ARROW:extension:metadata");
    put(*value);
  }
  return out;
}

// One field of a one-batch struct record: its format, name, metadata,
// buffers (host bytes, uploaded for a CUDA batch), length and offset.
struct Field final {
  std::string format;
  std::string name;
  std::string metadata;
  bool nullable = true;
  std::vector<std::vector<std::uint8_t>> buffers;  // empty vector: null buffer
  std::int64_t length = 0;
  std::int64_t offset = 0;
  std::int64_t null_count = 0;
};

template <typename T>
std::vector<std::uint8_t> raw(std::vector<T> const& values) {
  std::vector<std::uint8_t> out(values.size() * sizeof(T));
  if (!out.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

// The schema, batch and device record of fields, all of one length; its
// buffers live on the device for `cuda`. Owns every pointer it hands out.
class Record final {
 public:
  Record(std::vector<Field> fields, bool cuda) : fields_{std::move(fields)}, cuda_{cuda} {
    auto const count = static_cast<std::int64_t>(fields_.size());
    child_schemas_.resize(fields_.size());
    child_arrays_.resize(fields_.size());
    for (std::size_t i = 0; i < fields_.size(); ++i) {
      auto& field = fields_[i];
      auto& schema = child_schemas_[i];
      schema = ArrowSchema{};
      schema.format = field.format.c_str();
      schema.name = field.name.c_str();
      schema.metadata = field.metadata.empty() ? nullptr : field.metadata.data();
      schema.flags = field.nullable ? ARROW_FLAG_NULLABLE : 0;
      schema.release = release_schema;
      schema_pointers_.push_back(&schema);
      auto& pointers = buffer_pointers_.emplace_back();
      for (auto const& buffer : field.buffers) pointers.push_back(place(buffer));
      auto& array = child_arrays_[i];
      array = ArrowArray{};
      array.length = field.length;
      array.null_count = field.null_count;
      array.offset = field.offset;
      array.n_buffers = static_cast<std::int64_t>(pointers.size());
      array.buffers = pointers.data();
      array.release = release_array;
      array_pointers_.push_back(&array);
    }
    schema_ = ArrowSchema{};
    schema_.format = "+s";
    schema_.name = "";
    schema_.n_children = count;
    schema_.children = schema_pointers_.data();
    schema_.release = release_schema;
    root_buffers_[0] = nullptr;
    device_ = ArrowDeviceArray{};
    auto& root = device_.array;
    root.length = fields_.empty() ? 0 : fields_[0].length - fields_[0].offset;
    root.n_buffers = 1;
    root.buffers = root_buffers_;
    root.n_children = count;
    root.children = array_pointers_.data();
    root.release = release_array;
    device_.device_id = cuda ? 0 : -1;
    device_.device_type = cuda ? ARROW_DEVICE_CUDA : ARROW_DEVICE_CPU;
    // The batch is registered ready (no sync event): a pageable upload may
    // still be in flight on the legacy stream when cudaMemcpy returns.
    if (cuda) expect(cudaDeviceSynchronize() == cudaSuccess, "uploads complete");
  }
  Record(Record const&) = delete;
  Record& operator=(Record const&) = delete;
  ~Record() {
    for (auto* pointer : device_buffers_) cudaFree(pointer);
  }

  ArrowSchema const* schema() const { return &schema_; }
  ArrowDeviceArray const* batch() const { return &device_; }
  // Replaces buffer `index` of field `field`; the caller owns `pointer`.
  void set_buffer(std::size_t field, std::size_t index, void const* pointer) {
    buffer_pointers_[field][index] = pointer;
  }
  bool cuda() const { return cuda_; }
  // Sets the batch's row count, for a field whose length counts its rows
  // from its offset.
  void set_rows(std::int64_t rows) { device_.array.length = rows; }

 private:
  void const* place(std::vector<std::uint8_t> const& buffer) {
    if (buffer.empty()) return nullptr;
    if (!cuda_) return buffer.data();
    void* device = nullptr;
    expect(cudaMalloc(&device, buffer.size()) == cudaSuccess, "device buffer");
    expect(cudaMemcpy(device, buffer.data(), buffer.size(), cudaMemcpyHostToDevice) == cudaSuccess,
           "upload buffer");
    device_buffers_.push_back(device);
    return device;
  }

  std::vector<Field> fields_;
  bool cuda_;
  std::vector<ArrowSchema> child_schemas_;
  std::vector<ArrowSchema*> schema_pointers_;
  std::vector<ArrowArray> child_arrays_;
  std::vector<ArrowArray*> array_pointers_;
  std::deque<std::vector<void const*>> buffer_pointers_;
  std::vector<void*> device_buffers_;
  ArrowSchema schema_{};
  void const* root_buffers_[1]{};
  ArrowDeviceArray device_{};
};

// A device copy of `bytes` starting `misalignment` bytes past its allocation.
class MisalignedCopy final {
 public:
  MisalignedCopy(std::vector<std::uint8_t> const& bytes, std::size_t misalignment) {
    expect(cudaMalloc(&allocation_, bytes.size() + misalignment) == cudaSuccess, "device buffer");
    start_ = static_cast<std::uint8_t*>(allocation_) + misalignment;
    expect(cudaMemcpy(start_, bytes.data(), bytes.size(), cudaMemcpyHostToDevice) == cudaSuccess,
           "upload buffer");
    expect(cudaDeviceSynchronize() == cudaSuccess, "upload complete");
  }
  MisalignedCopy(MisalignedCopy const&) = delete;
  MisalignedCopy& operator=(MisalignedCopy const&) = delete;
  ~MisalignedCopy() { cudaFree(allocation_); }
  void const* data() const { return start_; }

 private:
  void* allocation_ = nullptr;
  std::uint8_t* start_ = nullptr;
};

struct Declaration final {
  std::string column;
  cugeo_geometry_cudf_arrow_geometry_encoding encoding;
};

// Registers the batches of `records` (of one schema, the first's); the
// caller's owner reference is dropped on return.
cugeo_geometry_cudf_status import(cugeo_geometry_cudf_context* context, std::vector<Record const*> const& records,
                    Owner& owner, std::vector<Declaration> const& declared, bool copy,
                    cugeo_geometry_cudf_table** table, cugeo_geometry_cudf_diagnostic* diag) {
  std::vector<cugeo_geometry_cudf_arrow_geometry_declaration> geometries;
  for (auto const& item : declared) {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_geometry_declaration);
    value.column_name = bytes(item.column);
    value.encoding = item.encoding;
    geometries.push_back(value);
  }
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = 0;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  std::vector<cugeo_geometry_cudf_cuda_access> accesses(records.size(), access);
  std::vector<ArrowDeviceArray> batches;
  for (auto const* record : records) batches.push_back(*record->batch());
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_table_import_desc);
  descriptor.flags = copy ? CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY : 0;
  descriptor.schema = records.front()->schema();
  descriptor.batch_count = batches.size();
  descriptor.batches = batches.data();
  descriptor.batch_access = accesses.data();
  descriptor.geometry_count = geometries.size();
  descriptor.geometries = geometries.empty() ? nullptr : geometries.data();
  descriptor.storage_owner = owner.value;
  descriptor.input_id = bytes("arrow");
  descriptor.row_domain_name = bytes("arrow-rows");
  *diag = diagnostic();
  auto const status = cugeo_geometry_cudf_table_import_arrow(context, &descriptor, table, diag);
  owner.drop();
  return status;
}

cugeo_geometry_cudf_status import(cugeo_geometry_cudf_context* context, Record const& record, Owner& owner,
                    std::vector<Declaration> const& declared, bool copy, cugeo_geometry_cudf_table** table,
                    cugeo_geometry_cudf_diagnostic* diag) {
  return import(context, std::vector<Record const*>{&record}, owner, declared, copy, table,
                diag);
}

cugeo_geometry_cudf_table* import_ok(cugeo_geometry_cudf_context* context, Record const& record,
                       std::vector<Declaration> const& declared, std::string const& label,
                       bool copy = false) {
  Owner owner;
  cugeo_geometry_cudf_table* table = nullptr;
  auto diag = diagnostic();
  require(import(context, record, owner, declared, copy, &table, &diag), diag, label);
  return table;
}

// The status and diagnostic message of a registration expected to fail.
std::pair<cugeo_geometry_cudf_status, std::string> import_refusal(cugeo_geometry_cudf_context* context, Record const& record,
                                                    std::vector<Declaration> const& declared) {
  Owner owner;
  cugeo_geometry_cudf_table* table = nullptr;
  auto diag = diagnostic();
  auto const status = import(context, record, owner, declared, false, &table, &diag);
  if (table != nullptr) cugeo_geometry_cudf_table_release(table);
  expect(owner.releases() == 1, "a refused registration runs the owner's release once");
  return {status, diag.message};
}

cugeo_geometry_cudf_status import_status(cugeo_geometry_cudf_context* context, Record const& record,
                           std::vector<Declaration> const& declared) {
  return import_refusal(context, record, declared).first;
}

cugeo_geometry_cudf_parquet_column_info column_info(cugeo_geometry_cudf_table* table, std::uint64_t ordinal) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_column_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_source_column_info(table, ordinal, &info, &diag), diag, "column info");
  return info;
}

cugeo_geometry_cudf_table_cuda_column_view borrow(cugeo_geometry_cudf_table* table, std::uint64_t ordinal) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag, "borrow column");
  expect(view.cuda.producer_kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM && view.cuda.producer_handle != 0,
         "a borrowed column names the stream that ordered it");
  return view;
}

// ISO WKB Point(x y), with the EWKB SRID flag and srid when srid >= 0.
std::vector<std::uint8_t> point(double x, double y, std::int32_t srid = -1) {
  std::vector<std::uint8_t> out{1};
  std::uint32_t const type = srid >= 0 ? 0x20000001u : 1u;
  auto append = [&](void const* value, std::size_t size) {
    auto const* begin = static_cast<std::uint8_t const*>(value);
    out.insert(out.end(), begin, begin + size);
  };
  append(&type, sizeof(type));
  if (srid >= 0) append(&srid, sizeof(srid));
  append(&x, sizeof(x));
  append(&y, sizeof(y));
  return out;
}

// A binary column of rows (nullopt is NULL) with Int32 offsets.
Field binary_field(std::string name, std::vector<std::optional<std::vector<std::uint8_t>>> rows,
                   std::string metadata = {}) {
  std::vector<std::int32_t> offsets{0};
  std::vector<std::uint8_t> chars;
  std::vector<std::uint8_t> validity((rows.size() + 7) / 8, 0);
  std::int64_t nulls = 0;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    if (rows[row]) {
      validity[row / 8] |= static_cast<std::uint8_t>(1u << (row % 8));
      chars.insert(chars.end(), rows[row]->begin(), rows[row]->end());
    } else {
      ++nulls;
    }
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  if (chars.empty()) chars.push_back(0);
  return Field{"z", std::move(name), std::move(metadata), true,
               {nulls == 0 ? std::vector<std::uint8_t>{} : validity, raw(offsets), chars},
               static_cast<std::int64_t>(rows.size()), 0, nulls};
}

void crs_and_edges(cugeo_geometry_cudf_context* context) {
  std::string const projjson =
      R"({"type":"GeographicCRS","name":"WGS 84","id":{"authority":"EPSG","code":4326}})";
  struct Case final {
    char const* label;
    std::optional<std::string> metadata;
    cugeo_geometry_cudf_geometry_crs_state state;
    std::string json;
    std::int32_t srid{};
  };
  std::vector<Case> const cases{
      {"no extension metadata", std::nullopt, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL, ""},
      {"empty extension metadata", std::string{}, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL, ""},
      {"empty object", std::string{"{}"}, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL, ""},
      {"null crs", std::string{R"({"crs":null})"}, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL, ""},
      {"authority string", std::string{R"({"crs":"EPSG:4326","crs_type":"authority_code"})"},
       CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER, R"("EPSG:4326")"},
      {"PROJJSON object", std::string{R"({"crs":)"} + projjson + "}", CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT,
       projjson, 4326},
      {"contradictory crs_type", std::string{R"({"crs":)"} + projjson + R"(,"crs_type":"srid"})",
       CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, projjson, 4326},
      {"ESRI object", std::string{R"({"crs":{"id":{"authority":"esri","code":"102100"}}})"},
       CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, R"({"id":{"authority":"esri","code":"102100"}})", 102100},
      {"absent ESRI pair", std::string{R"({"crs":{"id":{"authority":"ESRI","code":3857}}})"},
       CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, R"({"id":{"authority":"ESRI","code":3857}})"},
      {"absent EPSG pair", std::string{R"({"crs":{"id":{"authority":"EPSG","code":900913}}})"},
       CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, R"({"id":{"authority":"EPSG","code":900913}})"},
      {"opaque object", std::string{R"({"crs":{"id":{"authority":"OGC","code":"CRS84"}}})"},
       CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OBJECT, R"({"id":{"authority":"OGC","code":"CRS84"}})"},
      {"planar edges", std::string{R"({"crs":"OGC:CRS84","edges":"planar"})"},
       CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER, R"("OGC:CRS84")"},
      {"PostGIS SRID", std::string{R"({"crs":"3857","crs_type":"srid"})"},
       CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER, R"("EPSG:3857")", 3857},
      {"SRID without crs_type", std::string{R"({"crs":"3857"})"}, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER,
       R"("3857")"},
      {"zero SRID", std::string{R"({"crs":"0","crs_type":"srid"})"}, CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER,
       R"("0")"},
  };
  for (auto const cuda : {false, true}) {
    for (auto const& item : cases) {
      std::string const owned = item.metadata.value_or("");
      std::string_view const value = owned;
      auto const label = std::string{item.label} + (cuda ? " (CUDA)" : " (host)");
      Record record{{binary_field("g", {point(1, 2), std::nullopt},
                                  extension_metadata("geoarrow.wkb",
                                                     item.metadata ? &value : nullptr))},
                    cuda};
      auto* table = import_ok(context, record, {}, label);
      auto const info = column_info(table, 0);
      auto const sql_geometry = item.state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL || item.srid > 0;
      expect(info.is_geometry == 1 &&
                 text(info.geometry_encoding) == (sql_geometry ? "GeometryWKB" : "WKB") &&
                 info.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
             label + ": a geoarrow.wkb field is a WKB geometry column, encoding " +
                 std::string{text(info.geometry_encoding)});
      expect(info.geometry_srid == item.srid,
             label + ": SRID " + std::to_string(info.geometry_srid));
      expect(info.geometry_crs_state == item.state, label + ": crs state " +
                                                        std::to_string(info.geometry_crs_state));
      expect(text(info.geometry_crs) == item.json,
             label + ": crs JSON " + std::string{text(info.geometry_crs)});
      expect(info.geometry_edges == CUGEO_GEOMETRY_CUDF_GEOMETRY_EDGES_PLANAR, label + ": planar edges");
      cugeo_geometry_cudf_table_release(table);
    }
  }
  Record declared{{binary_field("g", {point(1, 2)})}, false};
  auto* table = import_ok(context, declared, {{"g", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB}}, "declared WKB");
  auto const info = column_info(table, 0);
  expect(info.is_geometry == 1 && info.geometry_crs_state == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE &&
             info.geometry_crs.size == 0,
         "an unlabelled WKB declaration retains absent CRS");
  cugeo_geometry_cudf_table_release(table);
  for (auto const* edges : {"spherical", "vincenty"}) {
    std::string const value = std::string{R"({"edges":")"} + edges + R"("})";
    std::string_view const view = value;
    Record record{{binary_field("g", {point(1, 2)}, extension_metadata("geoarrow.wkb", &view))},
                  false};
    expect(import_status(context, record, {}) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
           std::string{edges} + " edges are a capability gap");
  }
}

void ewkb_srid_scan(cugeo_geometry_cudf_context* context) {
  std::string_view const metadata = R"({"crs":"EPSG:4326"})";
  auto const tagged = extension_metadata("geoarrow.wkb", &metadata);
  for (auto const cuda : {false, true}) {
    auto const suffix = std::string{cuda ? " (CUDA)" : " (host)"};
    // SRIDs 4326 and 0, a plain WKB row and a NULL row; the NULL row's
    // bytes carry SRID 3857, which no present row does.
    auto field = binary_field("g", {point(1, 2, 4326), point(1, 2, 0), point(1, 2),
                                    point(1, 2, 3857)},
                              tagged);
    field.buffers[0] = {0b0111};
    field.null_count = 1;
    Record agreeing{{field}, cuda};
    auto* table = import_ok(context, agreeing, {{"g", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB}},
                            "EWKB rows agreeing with the CRS" + suffix);
    cugeo_geometry_cudf_table_release(table);
    Record conflicting{{binary_field("g", {point(1, 2, 4326), point(1, 2, 3857)}, tagged)},
                       cuda};
    expect(import_status(context, conflicting, {{"g", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB}}) ==
               CUGEO_GEOMETRY_CUDF_SRID_MISMATCH,
           "a present EWKB row of another SRID is invalid data" + suffix);
    // A WKB declaration reads no SRID.
    Record wkb{{binary_field("g", {point(1, 2, 3857)}, tagged)}, cuda};
    cugeo_geometry_cudf_table_release(import_ok(context, wkb, {{"g", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB}},
                                  "WKB declaration" + suffix));
    // Two EWKB columns: each scanned on its own, the first conflicting one in
    // schema order named with its first conflicting row.
    struct Rows final {
      std::vector<std::optional<std::vector<std::uint8_t>>> rows;
      std::optional<std::pair<int, int>> conflict;  // row, SRID
    };
    Rows const agrees{{point(1, 2, 4326), point(3, 4, 0), point(5, 6, 4326)}, std::nullopt};
    Rows const late{{point(1, 2, 4326), point(3, 4, 3857), point(5, 6, 2263)},
                    std::pair{1, 3857}};
    Rows const early{{point(1, 2, 2263), point(3, 4, 4326), point(5, 6, 4326)},
                     std::pair{0, 2263}};
    std::vector<std::pair<Rows const*, Rows const*>> const pairs{
        {&late, &agrees}, {&agrees, &late}, {&agrees, &early}, {&late, &early}, {&early, &late}};
    for (auto const& [first, second] : pairs) {
      Record both{{binary_field("a", first->rows, tagged), binary_field("b", second->rows, tagged)},
                  cuda};
      auto const [status, message] =
          import_refusal(context, both, {{"a", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB},
                                         {"b", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_EWKB}});
      auto const named = first->conflict ? "a" : "b";
      auto const [row, srid] = first->conflict ? *first->conflict : *second->conflict;
      auto const expected = std::string{"Arrow column \""} + named + "\" row " +
                            std::to_string(row) + " has EWKB SRID " + std::to_string(srid);
      auto const label = std::string{"columns a and b, "} + expected + suffix;
      expect(status == CUGEO_GEOMETRY_CUDF_SRID_MISMATCH, label + ": SRID mismatch");
      expect(message.find(expected) != std::string::npos,
             label + ": the diagnostic names it, not \"" + message + "\"");
    }
  }
}

void time_units(cugeo_geometry_cudf_context* context) {
  // Nanoseconds to microseconds, rounded half to even.
  std::vector<std::int64_t> const nanos{1500, 2500, -1500, -2500, 999, -1, 0};
  std::vector<std::int64_t> const micros{2, 2, -2, -2, 1, 0, 0};
  std::vector<std::int64_t> const seconds{1, -2, 0, 3, 4, 5, 6};
  for (auto const cuda : {false, true}) {
    auto const suffix = std::string{cuda ? " (CUDA)" : " (host)"};
    Record record{{Field{"tsn:", "ns", {}, true, {{}, raw(nanos)}, 7, 0, 0},
                   Field{"tss:", "s", {}, true, {{}, raw(seconds)}, 7, 0, 0}},
                  cuda};
    auto* table = import_ok(context, record, {}, "time units" + suffix);
    auto const ns = borrow(table, 0);
    expect(ns.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP && ns.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
           "nanoseconds read as microseconds" + suffix);
    expect(download<std::int64_t>(ns.values, 7, producer_stream(ns)) == micros,
           "nanoseconds round half to even" + suffix);
    auto const s = borrow(table, 1);
    expect(s.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND, "seconds read as milliseconds" + suffix);
    std::vector<std::int64_t> millis;
    for (auto value : seconds) millis.push_back(value * 1000);
    expect(download<std::int64_t>(s.values, 7, producer_stream(s)) == millis,
           "seconds scaled by 1000" + suffix);
    cugeo_geometry_cudf_table_release(table);

    // An overflowing second is out of range unless its row is NULL.
    auto const big = std::numeric_limits<std::int64_t>::max() / 1000 + 1;
    Record overflow{{Field{"tss:", "s", {}, true, {{}, raw(std::vector<std::int64_t>{0, big})},
                           2, 0, 0}},
                    cuda};
    expect(import_status(context, overflow, {}) == CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE,
           "an overflowing second is out of range" + suffix);
    Record masked{{Field{"tss:", "s", {}, true,
                         {{0b01}, raw(std::vector<std::int64_t>{0, big})}, 2, 0, 1}},
                  cuda};
    cugeo_geometry_cudf_table_release(import_ok(context, masked, {}, "an overflowing NULL second" + suffix));
  }
}

void sliced_large_text(cugeo_geometry_cudf_context* context) {
  // Large UTF-8 rows "a", "bc", NULL, "def" at array offset 1 with validity
  // bit offset 1: the column is "bc", NULL, "def".
  std::vector<std::int64_t> const offsets{0, 1, 3, 3, 6};
  std::string const chars = "abcdef";
  std::vector<std::uint8_t> const validity{0b1011};
  for (auto const cuda : {false, true}) {
    auto const suffix = std::string{cuda ? " (CUDA)" : " (host)"};
    Record record{{Field{"U", "label", {}, true,
                         {validity, raw(offsets), std::vector<std::uint8_t>(chars.begin(),
                                                                            chars.end())},
                         4, 1, -1}},
                  cuda};
    auto* table = import_ok(context, record, {}, "sliced large text" + suffix);
    auto const view = borrow(table, 0);
    expect(view.row_count == 3 && view.offset_width == 4 && view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
           "large UTF-8 offsets narrowed to Int32" + suffix);
    auto const narrowed = download<std::int32_t>(view.offsets, 4, producer_stream(view));
    expect(narrowed == std::vector<std::int32_t>{0, 2, 2, 5},
           "sliced offsets rebased to zero" + suffix);
    auto const payload = download<char>(view.chars, 5, producer_stream(view));
    expect(std::string(payload.begin(), payload.end()) == "bcdef", "sliced text bytes" + suffix);
    expect(view.validity.data != nullptr && view.validity.bit_offset < 8, "a slice mask" + suffix);
    auto const mask = download<std::uint8_t>(view.validity.data, 2, producer_stream(view));
    auto const bits = (mask[0] | (mask[1] << 8)) >> view.validity.bit_offset;
    expect((bits & 0b111) == 0b101, "the slice's second row is NULL" + suffix);
    cugeo_geometry_cudf_table_release(table);
  }
}

// List views remain a classified capability gap before buffers are read.
void view_refusal(cugeo_geometry_cudf_context* context) {
  for (auto const* format : {"+vl", "+vL"}) {
    for (bool const cuda : {false, true}) {
      Record record{{Field{format, "lists", {}, true, {{}, {}, {}}, 1, 0, 0}}, cuda};
      auto const [status, message] = import_refusal(context, record, {});
      expect(status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "a list view is a capability gap");
      expect(message.find("\"lists\"") != std::string::npos, "list-view refusal names its column");
    }
  }
}

// Row limits are checked before any buffer is read: the batches name an
// 8-byte buffer for every row count.
void row_limits(cugeo_geometry_cudf_context* context) {
  std::vector<std::int64_t> const one{0};
  for (auto const rows : {std::int64_t{1'000'001},  // the context's maximum_rows + 1
                          std::int64_t{std::numeric_limits<std::int32_t>::max()} + 1}) {
    for (auto const cuda : {false, true}) {
      Record record{{Field{"l", "id", {}, false, {{}, raw(one)}, rows, 0, 0}}, cuda};
      expect(import_status(context, record, {}) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
             std::to_string(rows) + " rows exceed the per-table limit" +
                 (cuda ? " (CUDA)" : " (host)"));
    }
  }
}

// A text column's data buffer gets the residency checks of every other
// buffer, before any is read, and a missing one is refused.
void chars_buffers(cugeo_geometry_cudf_context* context) {
  std::vector<std::int32_t> const offsets{0, 1, 3, 6};
  std::string const text = "abbccc";
  std::vector<std::uint8_t> const chars(text.begin(), text.end());
  auto make = [&](bool cuda, std::vector<std::uint8_t> data) {
    return std::make_unique<Record>(
        std::vector<Field>{Field{"u", "label", {}, true, {{}, raw(offsets), std::move(data)}, 3,
                                 0, 0}},
        cuda);
  };
  {
    auto record = make(true, chars);
    cugeo_geometry_cudf_table_release(import_ok(context, *record, {}, "device text"));
  }
  void* managed = nullptr;
  expect(cudaMallocManaged(&managed, chars.size()) == cudaSuccess, "managed chars");
  std::memcpy(managed, chars.data(), chars.size());
  void* pinned = nullptr;
  expect(cudaMallocHost(&pinned, chars.size()) == cudaSuccess, "pinned chars");
  std::memcpy(pinned, chars.data(), chars.size());
  struct Case final {
    char const* label;
    void const* pointer;
    cugeo_geometry_cudf_status status;
  };
  for (auto const& item : {Case{"managed text bytes", managed, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE},
                           Case{"pinned host text bytes", pinned, CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH},
                           Case{"no text data buffer", nullptr, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH}}) {
    auto record = make(true, chars);
    record->set_buffer(0, 2, item.pointer);
    auto const status = import_status(context, *record, {});
    expect(status == item.status,
           std::string{item.label} + " (CUDA): status " + std::to_string(status));
  }
  expect(cudaFree(managed) == cudaSuccess && cudaFreeHost(pinned) == cudaSuccess, "free chars");
  auto host = make(false, {});
  expect(import_status(context, *host, {}) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
         "no text data buffer (host)");
  // Empty strings need no data buffer.
  for (auto const cuda : {false, true}) {
    Record empty{{Field{"u", "label", {}, true,
                        {{}, raw(std::vector<std::int32_t>{0, 0, 0}), {}}, 2, 0, 0}},
                 cuda};
    cugeo_geometry_cudf_table_release(import_ok(context, empty, {}, "empty strings without data"));
  }
}

// Little-endian two's-complement `value` (sign-extended low word plus
// `high` in word 1) in `width` bytes.
std::vector<std::uint8_t> wide(std::int64_t low, std::uint64_t high, int width) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(width), low < 0 ? 0xff : 0);
  std::memcpy(out.data(), &low, 8);
  std::memcpy(out.data() + 8, &high, 8);
  return out;
}

// The bytes under a NULL decimal slot are undefined: they are never range
// checked, and read as 0.
void decimal_null_slots(cugeo_geometry_cudf_context* context) {
  for (auto const width : {16, 32}) {
    auto const format = std::string{"d:18,3"} + (width == 32 ? ",256" : "");
    std::vector<std::uint8_t> values = wide(1500, 0, width);
    auto const beyond = wide(0, 1u << 4, width);  // 2**68: fits no Int64
    values.insert(values.end(), beyond.begin(), beyond.end());
    for (auto const cuda : {false, true}) {
      auto const label = format + (cuda ? " (CUDA)" : " (host)");
      Record nulled{{Field{format, "d", {}, true, {{0b01}, values}, 2, 0, 1}}, cuda};
      auto* table = import_ok(context, nulled, {}, "a NULL slot beyond Int64 " + label);
      auto const view = borrow(table, 0);
      expect(view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && view.decimal_scale == 3 &&
                 view.values_bytes == 2 * sizeof(std::int64_t),
             "DECIMAL64 " + label);
      expect(download<std::int64_t>(view.values, 2, producer_stream(view)) ==
                 std::vector<std::int64_t>{1500, 0},
             "a NULL slot reads as 0 " + label);
      cugeo_geometry_cudf_table_release(table);
      Record present{{Field{format, "d", {}, true, {{}, values}, 2, 0, 0}}, cuda};
      expect(import_status(context, present, {}) == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
             "a present value beyond Int64 is out of range " + label);
    }
  }
}

// Little-endian two's-complement `value` sign-extended to `width` bytes.
std::vector<std::uint8_t> extended(__int128_t value, int width) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(width), value < 0 ? 0xff : 0);
  std::memcpy(out.data(), &value, sizeof(value));
  return out;
}

// A decimal of precision 38 is DECIMAL128 at its scale: decimal128 is
// borrowed when aligned and copied when not; decimal256 is narrowed, a NULL
// slot reads as 0 and is never checked, and a present value outside 128 bits
// is out of range, naming its column.
void wide_decimals(cugeo_geometry_cudf_context* context) {
  __int128_t limit = 1;
  for (int digit = 0; digit < 38; ++digit) limit *= 10;
  limit -= 1;
  std::vector<__int128_t> const present{limit, -limit, __int128_t{1} << 68};
  auto column = [&](int width, std::vector<std::uint8_t> const& tail) {
    std::vector<std::uint8_t> values;
    for (auto const value : present) {
      auto const bytes = extended(value, width);
      values.insert(values.end(), bytes.begin(), bytes.end());
    }
    values.insert(values.end(), tail.begin(), tail.end());
    return values;
  };
  auto beyond = extended(0, 32);
  beyond[16] = 1;  // 2**128: fits no DECIMAL128
  for (auto const width : {16, 32}) {
    auto const format = std::string{"d:38,2"} + (width == 32 ? ",256" : "");
    auto const values = column(width, width == 32 ? beyond : extended(limit, 16));
    for (auto const cuda : {false, true}) {
      auto const label = format + (cuda ? " (CUDA)" : " (host)");
      Record nulled{{Field{format, "d", {}, true, {{0b0111}, values}, 4, 0, 1}}, cuda};
      auto* table = import_ok(context, nulled, {}, "a NULL slot " + label);
      auto const view = borrow(table, 0);
      expect(view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && view.decimal_precision == 38 &&
                 view.decimal_scale == 2 && view.values_bytes == 4 * sizeof(__int128_t),
             "DECIMAL128 " + label);
      auto read = download<__int128_t>(view.values, 4, producer_stream(view));
      if (width == 32) expect(read[3] == 0, "a NULL slot reads as 0 " + label);
      read.pop_back();
      expect(read == present, "values at the precision limits " + label);
      cugeo_geometry_cudf_table_release(table);
      if (width != 32) continue;
      Record whole{{Field{format, "d", {}, true, {{}, values}, 4, 0, 0}}, cuda};
      auto const [status, message] = import_refusal(context, whole, {});
      expect(status == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE &&
                 message.find("\"d\" row 3 does not fit DECIMAL128") != std::string::npos,
             "a present value beyond 128 bits is out of range " + label + ": " + message);
    }
  }
  auto const values = column(16, extended(0, 16));
  for (auto const misalignment : {std::size_t{0}, std::size_t{8}}) {
    MisalignedCopy const device{values, misalignment};
    Record record{{Field{"d:38,2", "d", {}, false, {{}, values}, 4, 0, 0}}, true};
    record.set_buffer(0, 1, device.data());
    auto* table = import_ok(context, record, {}, "decimal128 at offset " +
                                                     std::to_string(misalignment));
    auto const view = borrow(table, 0);
    expect((view.values == device.data()) == (misalignment == 0),
           "decimal128 is borrowed only when aligned");
    auto read = download<__int128_t>(view.values, 4, producer_stream(view));
    read.pop_back();
    expect(read == present, "decimal128 values at offset " + std::to_string(misalignment));
    cugeo_geometry_cudf_table_release(table);
  }
}

// Little-endian bytes of the 64-bit limbs `limbs`, lowest first.
std::vector<std::uint8_t> limb_bytes(std::vector<std::uint64_t> const& limbs) {
  std::vector<std::uint8_t> out(limbs.size() * 8);
  std::memcpy(out.data(), limbs.data(), out.size());
  return out;
}

// The 128-bit bounds of a narrowed decimal256: -2**127 and 2**127 - 1 import
// exactly, while 2**127, -2**127 - 1 and a value set in either high limb are
// out of range. A decimal32 or decimal64 declaring a precision above 18 is
// widened to DECIMAL128. A NULL slot reads as 0 and is never checked.
void wide_decimal_bounds(cugeo_geometry_cudf_context* context) {
  constexpr auto kOnes = ~std::uint64_t{0};
  constexpr auto kTop = std::uint64_t{1} << 63;
  auto const most = std::numeric_limits<__int128_t>::max();
  auto const least = std::numeric_limits<__int128_t>::min();
  auto const above = limb_bytes({0, kTop, 0, 0});            // 2**127
  auto const below = limb_bytes({kOnes, kTop - 1, kOnes, kOnes});  // -2**127 - 1
  auto const third = limb_bytes({1, 0, 1, 0});                // 2**128 + 1
  auto const fourth = limb_bytes({0, 0, 0, kTop});            // -2**255
  struct Case final {
    std::string format;
    std::vector<std::uint8_t> values;
    std::vector<__int128_t> expected;  // the last row is NULL
  };
  auto concat = [](std::vector<std::vector<std::uint8_t>> const& parts) {
    std::vector<std::uint8_t> out;
    for (auto const& part : parts) out.insert(out.end(), part.begin(), part.end());
    return out;
  };
  auto const i64 = std::numeric_limits<std::int64_t>::min();
  auto const i32 = std::numeric_limits<std::int32_t>::min();
  std::vector<Case> const cases{
      {"d:38,0,256", concat({extended(most, 32), extended(least, 32), above}), {most, least, 0}},
      {"d:20,2,64",
       raw(std::vector<std::int64_t>{i64, std::numeric_limits<std::int64_t>::max(), -1}),
       {i64, std::numeric_limits<std::int64_t>::max(), 0}},
      {"d:20,2,32", raw(std::vector<std::int32_t>{i32, std::numeric_limits<std::int32_t>::max(), -1}),
       {i32, std::numeric_limits<std::int32_t>::max(), 0}},
  };
  for (auto const cuda : {false, true}) {
    auto const suffix = std::string{cuda ? " (CUDA)" : " (host)"};
    for (auto const& item : cases) {
      auto const label = item.format + suffix;
      Record record{{Field{item.format, "d", {}, true, {{0b011}, item.values}, 3, 0, 1}}, cuda};
      auto* table = import_ok(context, record, {}, label);
      auto const view = borrow(table, 0);
      expect(view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
                 view.values_bytes == 3 * sizeof(__int128_t),
             "DECIMAL128 " + label);
      expect(download<__int128_t>(view.values, 3, producer_stream(view)) == item.expected,
             "values at the bounds " + label);
      cugeo_geometry_cudf_table_release(table);
    }
    for (auto const& [name, bytes] :
         std::vector<std::pair<char const*, std::vector<std::uint8_t>>>{
             {"2**127", above}, {"-2**127 - 1", below}, {"limb 2", third}, {"limb 3", fourth}}) {
      Record record{{Field{"d:38,0,256", "d", {}, true, {{}, bytes}, 1, 0, 0}}, cuda};
      expect(import_status(context, record, {}) == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
             std::string{name} + " is out of range" + suffix);
    }
  }
}

// A value out of DECIMAL64 is refused, naming its column, whichever column
// and batch holds it.
void range_failures_by_column_and_batch(cugeo_geometry_cudf_context* context) {
  auto const ok = wide(1500, 0, 16);
  auto const beyond = wide(0, 1u << 4, 16);  // 2**68: fits no Int64
  auto column = [](char const* name, std::vector<std::uint8_t> const& values) {
    return Field{"d:18,3", name, {}, true, {{}, values}, 1, 0, 0};
  };
  for (auto const cuda : {false, true}) {
    auto const suffix = std::string{cuda ? " (CUDA)" : " (host)"};
    for (auto const bad_column : {0, 1}) {
      Record record{{column("a", bad_column == 0 ? beyond : ok),
                     column("b", bad_column == 1 ? beyond : ok)},
                    cuda};
      Owner owner;
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      auto const status = import(context, record, owner, {}, false, &table, &diag);
      auto const label = std::string{"only column "} + (bad_column == 0 ? "a" : "b") +
                         " out of range" + suffix;
      auto const named = std::string{"\""} + (bad_column == 0 ? "a" : "b") + "\"";
      expect(status == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE && table == nullptr,
             label + ": status " + std::to_string(status));
      expect(std::string{diag.message}.find(named) != std::string::npos,
             label + ": names its column: " + diag.message);
      expect(owner.releases() == 1, label + ": the producer is released once");
    }
    for (auto const bad_batch : {0, 1}) {
      Record first{{column("d", bad_batch == 0 ? beyond : ok)}, cuda};
      Record last{{column("d", bad_batch == 1 ? beyond : ok)}, cuda};
      Owner owner;
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      auto const status = import(context, {&first, &last}, owner, {}, false, &table, &diag);
      auto const label = std::string{"the "} + (bad_batch == 0 ? "first" : "last") +
                         " batch out of range" + suffix;
      expect(status == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE && table == nullptr,
             label + ": status " + std::to_string(status));
      expect(owner.releases() == 1, label + ": the producer is released once");
    }
  }
}

// A producer whose buffers are virtual-memory mappings that its release
// unmaps, so any read of them after release faults.
struct UnmappingOwner final {
  struct Mapping final {
    CUdeviceptr address{};
    std::size_t bytes{};
    CUmemGenericAllocationHandle handle{};
  };
  static void release(void* state) {
    auto* self = static_cast<UnmappingOwner*>(state);
    for (auto const& mapping : self->mappings) {
      expect(cuMemUnmap(mapping.address, mapping.bytes) == CUDA_SUCCESS, "unmap");
      expect(cuMemRelease(mapping.handle) == CUDA_SUCCESS, "release the allocation");
      expect(cuMemAddressFree(mapping.address, mapping.bytes) == CUDA_SUCCESS, "free the range");
    }
    ++self->releases;
  }
  void* map(std::size_t requested) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    std::size_t granularity{};
    expect(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) ==
               CUDA_SUCCESS,
           "granularity");
    Mapping mapping;
    mapping.bytes = (requested + granularity - 1) / granularity * granularity;
    expect(cuMemCreate(&mapping.handle, mapping.bytes, &prop, 0) == CUDA_SUCCESS, "create");
    expect(cuMemAddressReserve(&mapping.address, mapping.bytes, 0, 0, 0) == CUDA_SUCCESS, "reserve");
    expect(cuMemMap(mapping.address, mapping.bytes, 0, mapping.handle, 0) == CUDA_SUCCESS, "map");
    CUmemAccessDesc access{};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    expect(cuMemSetAccess(mapping.address, mapping.bytes, &access, 1) == CUDA_SUCCESS, "access");
    expect(cuMemsetD8(mapping.address, 0, mapping.bytes) == CUDA_SUCCESS, "fill");
    mappings.push_back(mapping);
    return reinterpret_cast<void*>(mapping.address);
  }
  std::vector<Mapping> mappings;
  int releases{};
};

// A refusal raised after an earlier column's kernels were enqueued over a
// borrowed CUDA batch returns only once they finished: the producer unmaps
// its buffers at release, so a read still in flight faults.
void refusal_waits_for_borrowed_reads() {
  constexpr std::int64_t kRows = 8 << 20;
  Context context{1024 * kMiB, kRows};
  UnmappingOwner producer;
  // Column 0 is a 32-byte decimal resized on the device; column 1 counts a
  // NULL without a validity bitmap, refused after column 0's kernel is
  // enqueued.
  auto* decimals = producer.map(static_cast<std::size_t>(kRows) * 32);
  auto* integers = producer.map(static_cast<std::size_t>(kRows) * 8);
  Record record{{Field{"d:18,3,256", "d", {}, true, {{}, {0}}, kRows, 0, 0},
                 Field{"l", "n", {}, true, {{}, {0}}, kRows, 0, 1}},
                true};
  record.set_buffer(0, 1, decimals);
  record.set_buffer(1, 1, integers);
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
  descriptor.state = &producer;
  descriptor.release = UnmappingOwner::release;
  cugeo_geometry_cudf_external_owner* owner = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_external_owner_create(&descriptor, &owner, &diag), diag, "unmapping owner");
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = 0;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  auto import = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_table_import_desc);
  import.schema = record.schema();
  import.batch_count = 1;
  import.batches = record.batch();
  import.batch_access = &access;
  import.storage_owner = owner;
  import.input_id = bytes("arrow");
  import.row_domain_name = bytes("arrow-rows");
  cugeo_geometry_cudf_table* table = nullptr;
  diag = diagnostic();
  auto const status = cugeo_geometry_cudf_table_import_arrow(context.value, &import, &table, &diag);
  cugeo_geometry_cudf_external_owner_release(owner);
  expect(status == CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY && table == nullptr,
         "a later column's refusal: status " + std::to_string(status) + ": " + diag.message);
  expect(producer.releases == 1, "the refused producer is released once");
  expect(cudaDeviceSynchronize() == cudaSuccess, "no read of the released buffers faults");
}

// Text and binary rows of row_bytes each, as two host batches of one row with
// Arrow Int32 offsets, and as one host batch and one CUDA batch of both rows
// with Arrow Int32 offsets (when they address them) and with Arrow Int64
// offsets, the CUDA batch's starting 4 bytes past their allocation (Arrow
// does not require aligned buffers; a single CUDA batch is borrowed, host
// batches are assembled), register and read back through the borrowed column
// (cugeo_geometry_cudf_table_cuda_column_view, api.h), whose offsets are aligned to their
// width. A column of fewer bytes than
// `threshold` (libcudf's LIBCUDF_LARGE_STRINGS_THRESHOLD, which the caller
// sets, else INT32_MAX) holds Int32 offsets; one of more holds Int64 offsets
// and hands them out only to a consumer that accepts them, else
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED.
void text_offsets(cugeo_geometry_cudf_context* context, std::int64_t row_bytes,
                  std::int64_t threshold = std::numeric_limits<std::int32_t>::max()) {
  auto const wide = 2 * row_bytes >= threshold;
  auto const int32_addressable = 2 * row_bytes <= std::numeric_limits<std::int32_t>::max();
  auto payload = [&](std::size_t rows) {
    std::vector<std::uint8_t> data(static_cast<std::size_t>(row_bytes) * rows, 'a');
    if (rows == 2) std::fill(data.begin() + row_bytes, data.end(), 'b');
    return data;
  };
  for (auto const* format : {"u", "z"}) {
    auto const label = std::string{format};
    for (auto const& [batches, cuda, arrow64] :
         {std::tuple{2, false, false}, std::tuple{1, false, false}, std::tuple{1, false, true},
          std::tuple{1, true, false}, std::tuple{1, true, true}}) {
      if (!arrow64 && batches == 1 && !int32_addressable) continue;
      auto const suffix = " (" + label + ", " + std::to_string(batches) +
                          (cuda ? " CUDA batch with unaligned offsets" : " host batches") +
                          (arrow64 ? " with Int64 offsets" : " with Int32 offsets") + " of " +
                          std::to_string(row_bytes) + "-byte rows, threshold " +
                          std::to_string(threshold) + ")";
      std::vector<std::unique_ptr<Record>> records;
      std::optional<MisalignedCopy> misaligned;
      if (batches == 2) {
        for (char const fill : {'a', 'b'}) {
          auto data = payload(1);
          std::fill(data.begin(), data.end(), static_cast<std::uint8_t>(fill));
          records.push_back(std::make_unique<Record>(
              std::vector<Field>{Field{format, "value", {}, false,
                                       {{}, raw(std::vector<std::int32_t>{0, static_cast<std::int32_t>(row_bytes)}),
                                        std::move(data)},
                                       1, 0, 0}},
              false));
        }
      } else {
        auto const large = label == "u" ? "U" : "Z";
        auto const offsets =
            arrow64 ? raw(std::vector<std::int64_t>{0, row_bytes, 2 * row_bytes})
                    : raw(std::vector<std::int32_t>{0, static_cast<std::int32_t>(row_bytes),
                                                    static_cast<std::int32_t>(2 * row_bytes)});
        records.push_back(std::make_unique<Record>(
            std::vector<Field>{Field{arrow64 ? large : format, "value", {}, false,
                                     {{}, offsets, payload(2)}, 2, 0, 0}},
            cuda));
        if (cuda) {
          misaligned.emplace(offsets, 4);
          records.back()->set_buffer(0, 1, misaligned->data());
        }
      }
      std::vector<Record const*> pointers;
      for (auto const& record : records) pointers.push_back(record.get());
      Owner owner;
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      require(import(context, pointers, owner, {}, false, &table, &diag), diag,
              "register" + suffix);
      auto narrow = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      diag = diagnostic();
      expect(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &narrow, &diag) ==
                 (wide ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_SUCCESS),
             "an Int32-offset consumer is refused only at the threshold" + suffix);
      auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &view, &diag), diag, "borrow" + suffix);
      expect(view.row_count == 2 && view.offset_width == (wide ? 8u : 4u) &&
                 view.offsets_bytes == 3 * view.offset_width,
             "Int64 offsets only at the threshold" + suffix);
      expect(reinterpret_cast<std::uintptr_t>(view.offsets) % view.offset_width == 0,
             "the offsets are aligned to their width" + suffix);
      std::vector<std::int64_t> offsets;
      if (view.offset_width == 8) {
        offsets = download<std::int64_t>(view.offsets, 3, producer_stream(view));
      } else {
        for (auto const offset : download<std::int32_t>(view.offsets, 3, producer_stream(view)))
          offsets.push_back(offset);
      }
      expect(offsets == std::vector<std::int64_t>{0, row_bytes, 2 * row_bytes},
             "the offsets address both rows" + suffix);
      auto const* chars = static_cast<std::uint8_t const*>(static_cast<void const*>(view.chars));
      expect(download<std::uint8_t>(chars, 1, producer_stream(view)) ==
                 std::vector<std::uint8_t>{'a'},
             "the first byte" + suffix);
      expect(download<std::uint8_t>(chars + row_bytes - 1, 2, producer_stream(view)) ==
                 std::vector<std::uint8_t>{'a', 'b'},
             "each row keeps its bytes" + suffix);
      expect(download<std::uint8_t>(chars + 2 * row_bytes - 1, 1, producer_stream(view)) ==
                 std::vector<std::uint8_t>{'b'},
             "the last byte" + suffix);
      cugeo_geometry_cudf_table_release(table);
      expect(owner.releases() == 1, "the producer is released once" + suffix);
    }
  }
}

void host_text_slice_upload(cugeo_geometry_cudf_context* context) {
  // A host text column sliced to its last row, whose data buffer's bytes
  // before the slice lie in an unreadable page: only the slice's bytes are
  // read and uploaded.
  auto const page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  auto* mapped = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  expect(mapped != MAP_FAILED, "map the data buffer");
  auto* bytes = static_cast<std::uint8_t*>(mapped);
  std::memset(bytes + page, 'z', page);
  expect(mprotect(bytes, page, PROT_NONE) == 0, "protect the bytes before the slice");
  auto const head = static_cast<std::int32_t>(page);
  Record record{{Field{"u", "label", {}, false,
                       {{}, raw(std::vector<std::int32_t>{0, head, 2 * head}), {0}},
                       2, 1, 0}},
                false};
  record.set_buffer(0, 2, bytes);
  auto* table = import_ok(context, record, {}, "a host text tail slice");
  auto const view = borrow(table, 0);
  expect(view.row_count == 1, "the slice is one row");
  auto const offsets = download<std::int32_t>(view.offsets, 2, producer_stream(view));
  expect(offsets == std::vector<std::int32_t>{0, head}, "the slice's offsets start at zero");
  auto const payload = download<char>(view.chars, page, producer_stream(view));
  expect(std::all_of(payload.begin(), payload.end(), [](char c) { return c == 'z'; }),
         "the slice's bytes are the tail");
  cugeo_geometry_cudf_table_release(table);
  munmap(mapped, 2 * page);
}

// A MultiPolygon row: polygons of rings of (x, y) vertices.
using Ring = std::vector<std::array<double, 2>>;
using Polygon = std::vector<Ring>;
using MultiPolygon = std::vector<Polygon>;
using Rows = std::vector<std::optional<std::vector<std::uint8_t>>>;

// ISO WKB of a MultiPolygon (type 6), each polygon with its own header.
std::vector<std::uint8_t> multipolygon_wkb(MultiPolygon const& polygons) {
  std::vector<std::uint8_t> out;
  auto append = [&](auto value) {
    auto const* begin = reinterpret_cast<std::uint8_t const*>(&value);
    out.insert(out.end(), begin, begin + sizeof(value));
  };
  append(std::uint8_t{1});
  append(std::uint32_t{6});
  append(static_cast<std::uint32_t>(polygons.size()));
  for (auto const& polygon : polygons) {
    append(std::uint8_t{1});
    append(std::uint32_t{3});
    append(static_cast<std::uint32_t>(polygon.size()));
    for (auto const& ring : polygon) {
      append(static_cast<std::uint32_t>(ring.size()));
      for (auto const& [x, y] : ring) {
        append(x);
        append(y);
      }
    }
  }
  return out;
}

std::vector<std::uint8_t> linestring_wkb(Ring const& vertices) {
  std::vector<std::uint8_t> out{1, 2, 0, 0, 0};
  auto const count = raw(std::vector<std::uint32_t>{static_cast<std::uint32_t>(vertices.size())});
  auto const coordinates = raw(vertices);
  out.insert(out.end(), count.begin(), count.end());
  out.insert(out.end(), coordinates.begin(), coordinates.end());
  return out;
}

// One node of an Arrow array tree and its schema; link() points the schema
// and array at the node's fields and children.
struct Node final {
  std::string format;
  std::string name;
  std::string metadata;
  std::int64_t flags = 0;
  std::int64_t length = 0;
  std::int64_t offset = 0;
  std::int64_t null_count = 0;
  std::vector<void const*> buffers;
  std::vector<std::unique_ptr<Node>> children;
  ArrowSchema schema{};
  ArrowArray array{};
  std::vector<ArrowSchema*> schema_children;
  std::vector<ArrowArray*> array_children;

  Node* add(std::string child_format, std::string child_name) {
    children.push_back(std::make_unique<Node>());
    children.back()->format = std::move(child_format);
    children.back()->name = std::move(child_name);
    return children.back().get();
  }
  void link() {
    schema_children.clear();
    array_children.clear();
    for (auto& child : children) {
      child->link();
      schema_children.push_back(&child->schema);
      array_children.push_back(&child->array);
    }
    schema = ArrowSchema{};
    schema.format = format.c_str();
    schema.name = name.c_str();
    schema.metadata = metadata.empty() ? nullptr : metadata.data();
    schema.flags = flags;
    schema.n_children = static_cast<std::int64_t>(children.size());
    schema.children = schema_children.empty() ? nullptr : schema_children.data();
    schema.release = release_schema;
    array = ArrowArray{};
    array.length = length;
    array.offset = offset;
    array.null_count = null_count;
    array.n_buffers = static_cast<std::int64_t>(buffers.size());
    array.buffers = buffers.data();
    array.n_children = schema.n_children;
    array.children = array_children.empty() ? nullptr : array_children.data();
    array.release = release_array;
  }
};

// Host copies of buffers with PROT_NONE pages before a given byte or after
// their end: reading those bytes faults.
class GuardedPages final {
 public:
  GuardedPages() = default;
  GuardedPages(GuardedPages const&) = delete;
  GuardedPages& operator=(GuardedPages const&) = delete;
  ~GuardedPages() {
    for (auto const& [address, size] : mappings_) munmap(address, size);
  }
  // A copy of `bytes` whose bytes [0, used) are unreadable.
  void const* guard_before(std::vector<std::uint8_t> const& bytes, std::size_t used) {
    auto const page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    auto const guard = (used + page - 1) / page * page;
    auto const size = guard + (bytes.size() - used + page - 1) / page * page + page;
    auto* mapped = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    expect(mapped != MAP_FAILED, "map a guarded buffer");
    mappings_.emplace_back(mapped, size);
    auto* base = static_cast<std::uint8_t*>(mapped) + guard - used;
    std::memcpy(base + used, bytes.data() + used, bytes.size() - used);
    expect(mprotect(mapped, guard, PROT_NONE) == 0, "protect the bytes before the slice");
    return base;
  }
  // A copy of bytes [0, end) of `bytes` whose next page is unreadable.
  void const* guard_after(std::vector<std::uint8_t> const& bytes, std::size_t end) {
    auto const page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    auto const data = (end + page - 1) / page * page;
    auto* mapped = mmap(nullptr, data + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                        -1, 0);
    expect(mapped != MAP_FAILED, "map a guarded buffer");
    mappings_.emplace_back(mapped, data + page);
    auto* base = static_cast<std::uint8_t*>(mapped) + data - end;
    std::memcpy(base, bytes.data(), end);
    expect(mprotect(static_cast<std::uint8_t*>(mapped) + data, page, PROT_NONE) == 0,
           "protect the bytes after the slice");
    return base;
  }

 private:
  std::vector<std::pair<void*, std::size_t>> mappings_;
};

// What a source table keeps for a column instead of its values
// (cugeo_geometry_cudf_table_get_source_geometry).
struct Kept final {
  bool held{};
  cugeo_geometry_cudf_source_geometry_info source{};
  cugeo_geometry_cuda_geometry_info info{};
  cugeo_geometry_cuda_cuda_wkb_decode_report report{};
};

Kept kept_geometry(cugeo_geometry_cudf_table* table, std::uint64_t ordinal) {
  Kept out;
  out.source = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_source_geometry_info);
  out.info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  out.report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
  void* geometry = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_source_geometry(table, ordinal, &out.source, &geometry, &out.info,
                                          &out.report, &diag),
          diag, "source geometry");
  out.held = geometry != nullptr;
  if (geometry != nullptr) cugeo_geometry_cudf_spatial_geometry_release(geometry);
  return out;
}

// The rows of a binary column of `table`, read through a
// selection, which exports a column the table keeps decoded: nullopt is
// NULL.
Rows binary_rows(cugeo_geometry_cudf_table* table, std::uint64_t ordinal = 0) {
  cugeo_geometry_cudf_table* selected = nullptr;
  auto diag = diagnostic();
  auto const all = every_row(table);
  require(cugeo_geometry_cudf_table_select_source_columns(table, &ordinal, 1, &all, &selected, &diag), diag,
          "select the WKB column");
  struct Release final {
    cugeo_geometry_cudf_table* value;
    ~Release() { cugeo_geometry_cudf_table_release(value); }
  } release{selected};
  auto const view = borrow(selected, 0);
  expect(view.offset_width == 4, "the WKB column has Int32 offsets");
  auto const rows = view.row_count;
  auto const offsets = download<std::int32_t>(view.offsets, rows + 1, producer_stream(view));
  auto const chars = download<std::uint8_t>(
      view.chars, static_cast<std::uint64_t>(offsets.back()), producer_stream(view));
  std::vector<std::uint8_t> mask;
  if (view.validity.data != nullptr)
    mask = download<std::uint8_t>(view.validity.data, view.validity.byte_length,
                                  producer_stream(view));
  Rows out;
  for (std::uint64_t row = 0; row < rows; ++row) {
    auto const bit = view.validity.bit_offset + row;
    if (!mask.empty() && ((mask[bit / 8] >> (bit % 8)) & 1) == 0) {
      out.emplace_back(std::nullopt);
      continue;
    }
    out.emplace_back(
        std::vector<std::uint8_t>(chars.begin() + offsets[row], chars.begin() + offsets[row + 1]));
  }
  return out;
}

// A geoarrow.multipolygon column of 30 rows. Rows 12, 14 and 15 are EMPTY,
// the rows in `nulls` NULL (with EMPTY geometry), row 7 a MultiPolygon of two
// squares, row 9 a polygon with a hole, row 11 a polygon with a hole and a
// triangle, and every other row a square.
struct MultiPolygonColumn final {
  static constexpr std::int64_t kRows = 30;
  std::vector<MultiPolygon> geometries;
  std::vector<bool> null;
  std::vector<std::int64_t> polygon_offsets{0};
  std::vector<std::int64_t> ring_offsets{0};
  std::vector<std::int64_t> vertex_offsets{0};
  std::vector<double> xs;
  std::vector<double> ys;
  std::vector<std::uint8_t> validity;

  explicit MultiPolygonColumn(std::vector<std::int64_t> const& nulls)
      : null(kRows, false), validity((kRows + 7) / 8, 0) {
    auto square = [](double x, double y, double size) {
      return Ring{{x, y}, {x + size, y}, {x + size, y + size}, {x, y + size}, {x, y}};
    };
    for (auto const row : nulls) null[static_cast<std::size_t>(row)] = true;
    for (std::int64_t row = 0; row < kRows; ++row) {
      auto const at = static_cast<double>(row);
      if (null[static_cast<std::size_t>(row)] || row == 12 || row == 14 || row == 15) {
        geometries.emplace_back();
      } else if (row == 7) {
        geometries.push_back(MultiPolygon{{square(at, at, 1)}, {square(at + 2, at, 1)}});
      } else if (row == 9) {
        geometries.push_back(MultiPolygon{{square(at, at, 4), square(at + 1, at + 1, 1)}});
      } else if (row == 11) {
        geometries.push_back(MultiPolygon{{square(20, 20, 4), square(21, 21, 2)},
                                          {Ring{{30, 30}, {31, 30}, {30, 31}, {30, 30}}}});
      } else {
        geometries.push_back(MultiPolygon{{square(at, -at, 1 + at / 8)}});
      }
      if (!null[static_cast<std::size_t>(row)])
        validity[static_cast<std::size_t>(row / 8)] |= static_cast<std::uint8_t>(1u << (row % 8));
      for (auto const& polygon : geometries.back()) {
        for (auto const& ring : polygon) {
          for (auto const& [x, y] : ring) {
            xs.push_back(x);
            ys.push_back(y);
          }
          vertex_offsets.push_back(static_cast<std::int64_t>(xs.size()));
        }
        ring_offsets.push_back(static_cast<std::int64_t>(vertex_offsets.size() - 1));
      }
      polygon_offsets.push_back(static_cast<std::int64_t>(ring_offsets.size() - 1));
    }
  }
  std::int64_t vertices() const { return static_cast<std::int64_t>(xs.size()); }
  std::int64_t first_ring(std::int64_t row) const {
    return ring_offsets[static_cast<std::size_t>(polygon_offsets[static_cast<std::size_t>(row)])];
  }
  std::int64_t first_vertex(std::int64_t row) const {
    return vertex_offsets[static_cast<std::size_t>(first_ring(row))];
  }
  std::int64_t null_count(std::int64_t first, std::int64_t count) const {
    return std::count(null.begin() + first, null.begin() + first + count, true);
  }
  // The WKB of rows [first, first + count): a NULL row is nullopt when the
  // registration carries the validity bitmap and EMPTY when it does not.
  Rows rows(std::int64_t first, std::int64_t count, bool with_validity) const {
    Rows out;
    for (auto row = first; row < first + count; ++row) {
      if (with_validity && null[static_cast<std::size_t>(row)])
        out.emplace_back(std::nullopt);
      else
        out.emplace_back(multipolygon_wkb(geometries[static_cast<std::size_t>(row)]));
    }
    return out;
  }
};

std::vector<std::uint8_t> offsets_bytes(std::vector<std::int64_t> const& values, int width) {
  if (width == 8) return raw(values);
  std::vector<std::int32_t> narrow(values.begin(), values.end());
  return raw(narrow);
}

// Elements of a tree before the column's: the Arrow offsets of the vertices
// node and of each coordinate array, whose padding elements hold kPadding,
// and of the geometry array (a multiple of 8 rows, padding validity bits 0);
// and the elements no row addresses at the start of the polygon, ring and
// vertices arrays, whose offsets are 0 and coordinates kPadding.
struct Padding final {
  std::int64_t vertices = 0;
  std::int64_t values = 0;
  std::int64_t rows = 0;
  std::int64_t polygons = 0;
  std::int64_t rings = 0;
  std::int64_t points = 0;
};
constexpr double kPadding = -999.0;

// The buffers and Arrow trees of a MultiPolygonColumn in one coordinate
// layout: interleaved with Int32 offsets, or separated with Int64 offsets.
class MultiPolygonTrees final {
 public:
  // Validity, the offsets of each list level, interleaved values, x and y.
  std::vector<std::vector<std::uint8_t>> contents;

  MultiPolygonTrees(MultiPolygonColumn const& column, bool interleaved, Padding padding)
      : column_(column),
        interleaved_(interleaved),
        padding_(padding),
        width_(interleaved ? 4 : 8),
        list_(interleaved ? "+l" : "+L"),
        metadata_(extension_metadata("geoarrow.multipolygon", nullptr)) {
    auto const unused_vertices = padding.vertices + padding.points;
    std::vector<double> xy(static_cast<std::size_t>(2 * unused_vertices + padding.values),
                           kPadding);
    std::vector<double> xs(static_cast<std::size_t>(unused_vertices + padding.values), kPadding);
    auto ys = xs;
    for (std::size_t vertex = 0; vertex < column.xs.size(); ++vertex) {
      xy.insert(xy.end(), {column.xs[vertex], column.ys[vertex]});
      xs.push_back(column.xs[vertex]);
      ys.push_back(column.ys[vertex]);
    }
    // Offsets of `entries` leading elements (0) before `offsets` shifted by
    // the `unused` leading elements of the child array.
    auto padded = [&](std::vector<std::int64_t> offsets, std::int64_t entries,
                      std::int64_t unused) {
      for (auto& offset : offsets) offset += unused;
      offsets.insert(offsets.begin(), static_cast<std::size_t>(entries), 0);
      return offsets_bytes(offsets, width_);
    };
    auto validity = column.validity;
    validity.insert(validity.begin(), static_cast<std::size_t>(padding.rows / 8), 0);
    contents = {std::move(validity),
                padded(column.polygon_offsets, padding.rows, padding.polygons),
                padded(column.ring_offsets, padding.polygons, padding.rings),
                padded(column.vertex_offsets, padding.rings, padding.points),
                raw(xy),
                raw(xs),
                raw(ys)};
  }

  std::string label() const {
    std::string const layout{interleaved_ ? " (interleaved, Int32 offsets"
                                          : " (separated, Int64 offsets"};
    return layout + ", rows offset " + std::to_string(padding_.rows) + ", unused polygons " +
           std::to_string(padding_.polygons) + ", rings " + std::to_string(padding_.rings) +
           " and vertices " + std::to_string(padding_.points) + ", vertices offset " +
           std::to_string(padding_.vertices) + ", coordinates offset " +
           std::to_string(padding_.values) + ")";
  }

  // The first byte that rows from `first` on use in each buffer of contents.
  std::vector<std::size_t> used(std::int64_t first) const {
    auto const vertex = column_.first_vertex(first);
    auto const width = static_cast<std::size_t>(width_);
    auto const polygon = column_.polygon_offsets[static_cast<std::size_t>(first)];
    return {static_cast<std::size_t>((padding_.rows + first) / 8),
            static_cast<std::size_t>(padding_.rows + first) * width,
            static_cast<std::size_t>(padding_.polygons + polygon) * width,
            static_cast<std::size_t>(padding_.rings + column_.first_ring(first)) * width,
            static_cast<std::size_t>(padding_.values + 2 * (unused_vertices() + vertex)) * 8,
            static_cast<std::size_t>(padding_.values + unused_vertices() + vertex) * 8,
            static_cast<std::size_t>(padding_.values + unused_vertices() + vertex) * 8};
  }

  // The end of the bytes rows [first, first + count) use in each buffer of
  // contents, the terminal entry of each offsets window included.
  std::vector<std::size_t> used_end(std::int64_t first, std::int64_t count) const {
    auto const end = first + count;
    auto ends = used(end);
    ends[0] = static_cast<std::size_t>((padding_.rows + end + 7) / 8);
    for (std::size_t level = 1; level <= 3; ++level)
      ends[level] += static_cast<std::size_t>(width_);
    return ends;
  }

  // The tree of rows [first, first + count) over `buffers` (indexed as
  // contents): the geometry child's slice, or with `batch` the batch's
  // slice of the whole geometry child. `polygons` overrides the polygon
  // array's length.
  std::unique_ptr<Node> tree(std::vector<void const*> const& buffers, bool with_validity,
                             std::int64_t first, std::int64_t count, bool batch,
                             std::int64_t polygons = -1) const {
    auto root = std::make_unique<Node>();
    root->format = "+s";
    root->length = count;
    root->offset = batch ? first : 0;
    root->buffers = {nullptr};
    auto* field = root->add(list_, "geometry");
    field->metadata = metadata_;
    field->flags = ARROW_FLAG_NULLABLE;
    auto const field_first = batch ? 0 : first;
    field->offset = padding_.rows + field_first;
    field->length = batch ? MultiPolygonColumn::kRows : count;
    field->null_count = with_validity ? column_.null_count(field_first, field->length) : 0;
    field->buffers = {with_validity ? buffers[0] : nullptr, buffers[1]};
    auto* polygon_list = field->add(list_, "polygons");
    polygon_list->length =
        polygons >= 0 ? polygons : padding_.polygons + column_.polygon_offsets.back();
    polygon_list->buffers = {nullptr, buffers[2]};
    auto* rings = polygon_list->add(list_, "rings");
    rings->length = padding_.rings + column_.ring_offsets.back();
    rings->buffers = {nullptr, buffers[3]};
    auto* points = rings->add(interleaved_ ? "+w:2" : "+s", "vertices");
    points->length = padding_.points + column_.vertices();
    points->offset = padding_.vertices;
    points->buffers = {nullptr};
    if (interleaved_) {
      auto* values = points->add("g", "xy");
      values->length = 2 * (unused_vertices() + column_.vertices());
      values->offset = padding_.values;
      values->buffers = {nullptr, buffers[4]};
    } else {
      for (std::size_t axis = 0; axis < 2; ++axis) {
        auto* values = points->add("g", axis == 0 ? "x" : "y");
        values->length = unused_vertices() + column_.vertices();
        values->offset = padding_.values;
        values->buffers = {nullptr, buffers[5 + axis]};
      }
    }
    root->link();
    return root;
  }

 private:
  std::int64_t unused_vertices() const { return padding_.vertices + padding_.points; }

  MultiPolygonColumn const& column_;
  bool interleaved_;
  Padding padding_;
  int width_;
  std::string list_;
  std::string metadata_;
};

// Device copies of a MultiPolygonTrees' contents, indexed as contents, each
// starting `misalignment` bytes past its allocation.
class DeviceContents final {
 public:
  explicit DeviceContents(MultiPolygonTrees const& trees, std::size_t misalignment = 0) {
    for (auto const& buffer : trees.contents) {
      void* pointer = nullptr;
      expect(cudaMalloc(&pointer, buffer.size() + misalignment) == cudaSuccess, "device buffer");
      allocations_.push_back(pointer);
      auto* start = static_cast<std::uint8_t*>(pointer) + misalignment;
      buffers_.push_back(start);
      expect(cudaMemcpy(start, buffer.data(), buffer.size(), cudaMemcpyHostToDevice) ==
                 cudaSuccess,
             "upload buffer");
    }
    expect(cudaDeviceSynchronize() == cudaSuccess, "uploads complete");
  }
  DeviceContents(DeviceContents const&) = delete;
  DeviceContents& operator=(DeviceContents const&) = delete;
  ~DeviceContents() {
    for (auto* pointer : allocations_) cudaFree(pointer);
  }
  std::vector<void const*> buffers() const { return buffers_; }

 private:
  std::vector<void*> allocations_;
  std::vector<void const*> buffers_;
};

cugeo_geometry_cudf_status import_tree(cugeo_geometry_cudf_context* context, Node const& root, bool cuda, cugeo_geometry_cudf_table** table,
                         cugeo_geometry_cudf_diagnostic* diag) {
  ArrowDeviceArray batch{};
  batch.array = root.array;
  batch.device_id = cuda ? 0 : -1;
  batch.device_type = cuda ? ARROW_DEVICE_CUDA : ARROW_DEVICE_CPU;
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = 0;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_table_import_desc);
  descriptor.schema = &root.schema;
  descriptor.batch_count = 1;
  descriptor.batches = &batch;
  descriptor.batch_access = &access;
  Owner owner;
  descriptor.storage_owner = owner.value;
  descriptor.input_id = bytes("arrow");
  descriptor.row_domain_name = bytes("arrow-rows");
  *diag = diagnostic();
  auto const status = cugeo_geometry_cudf_table_import_arrow(context, &descriptor, table, diag);
  owner.drop();
  return status;
}

cugeo_geometry_cudf_table_cuda_column_view borrow_wide(cugeo_geometry_cudf_table* table, std::uint64_t ordinal) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag), diag, "borrow column");
  return view;
}

Rows borrowed_rows(cugeo_geometry_cudf_table_cuda_column_view const& view, std::size_t width);

// Rectangles with 65537 boundary vertices each: the ISO WKB payload is
// greater than INT32_MAX at 2112 rows. The input and each comparison have
// one coordinate allocation and one row of readback, respectively.
void geoarrow_offsets_past_int32(cugeo_geometry_cudf_context* context, std::int64_t rows) {
  constexpr std::int64_t side = 16384;
  constexpr std::int64_t vertices = 4 * side + 1;
  Ring ring;
  for (std::int64_t i = 0; i < side; ++i) ring.push_back({double(i), 0});
  for (std::int64_t i = 0; i < side; ++i) ring.push_back({double(side), double(i)});
  for (std::int64_t i = 0; i < side; ++i) ring.push_back({double(side - i), double(side)});
  for (std::int64_t i = 0; i < side; ++i) ring.push_back({0, double(side - i)});
  ring.push_back({0, 0});
  auto const multi = multipolygon_wkb({{ring}});
  std::vector<std::uint8_t> const expected(multi.begin() + 9, multi.end());
  std::vector<std::array<double, 2>> coordinates(static_cast<std::size_t>(rows * vertices));
  std::vector<std::int32_t> polygons(rows + 1), rings(rows + 1);
  for (std::int64_t i = 0; i <= rows; ++i) {
    polygons[i] = static_cast<std::int32_t>(i);
    rings[i] = static_cast<std::int32_t>(i * vertices);
    if (i < rows) std::copy(ring.begin(), ring.end(), coordinates.begin() + i * vertices);
  }
  auto const payload = static_cast<std::uint64_t>(rows) * expected.size();
  if (rows > 4) expect(payload > INT32_MAX, "the actual WKB payload needs Int64 offsets");
  for (bool const cuda : {false, true}) {
    Node root;
    root.format = "+s";
    root.length = rows;
    root.buffers = {nullptr};
    auto* field = root.add("+l", "geometry");
    std::string_view const crs = R"({"crs":"4326","crs_type":"srid"})";
    field->metadata = extension_metadata("geoarrow.polygon", &crs);
    field->length = rows;
    field->buffers = {nullptr, polygons.data()};
    auto* boundaries = field->add("+l", "rings");
    boundaries->length = rows;
    boundaries->buffers = {nullptr, rings.data()};
    auto* points = boundaries->add("+w:2", "vertices");
    points->length = rows * vertices;
    points->buffers = {nullptr};
    auto* xy = points->add("g", "xy");
    xy->length = rows * vertices * 2;
    xy->buffers = {nullptr, coordinates.data()};
    std::vector<void*> allocations;
    if (cuda) {
      auto upload = [&](void const* source, std::size_t bytes) -> void const* {
        void* target = nullptr;
        expect(cudaMalloc(&target, bytes) == cudaSuccess, "allocate GeoArrow input");
        allocations.push_back(target);
        constexpr std::size_t chunk = 16 * kMiB;
        for (std::size_t at = 0; at < bytes; at += chunk)
          expect(cudaMemcpy(static_cast<std::byte*>(target) + at,
                            static_cast<std::byte const*>(source) + at,
                            std::min(chunk, bytes - at), cudaMemcpyHostToDevice) == cudaSuccess,
                 "upload a GeoArrow input chunk");
        return target;
      };
      field->buffers[1] = upload(polygons.data(), polygons.size() * sizeof(polygons[0]));
      boundaries->buffers[1] = upload(rings.data(), rings.size() * sizeof(rings[0]));
      xy->buffers[1] = upload(coordinates.data(), coordinates.size() * sizeof(coordinates[0]));
      expect(cudaStreamSynchronize(nullptr) == cudaSuccess, "complete GeoArrow input uploads before READY");
    }
    root.link();
    cugeo_geometry_cudf_table* table = nullptr;
    auto diag = diagnostic();
    require(import_tree(context, root, cuda, &table, &diag), diag, "register native rectangles");
    expect(kept_geometry(table, 0).held, "large native geometry stays decoded");
    auto const all = every_row(table);
    std::uint64_t const ordinal = 0;
    cugeo_geometry_cudf_table* selected = nullptr;
    require(cugeo_geometry_cudf_table_select_source_columns(table, &ordinal, 1, &all, &selected, &diag), diag,
            "select every large geometry row");
    auto const view = borrow_wide(selected, 0);
    expect(view.row_count == static_cast<std::uint64_t>(rows), "every rectangle is selected");
    std::vector<std::int64_t> offsets;
    if (view.offset_width == 8) offsets = download<std::int64_t>(view.offsets, rows + 1, producer_stream(view));
    else {
      auto const narrow = download<std::int32_t>(view.offsets, rows + 1, producer_stream(view));
      offsets.assign(narrow.begin(), narrow.end());
    }
    expect(static_cast<std::uint64_t>(offsets.back()) == payload, "all WKB bytes are present");
    if (payload > INT32_MAX) expect(view.offset_width == 8, "large selection carries Int64 offsets");
    for (std::int64_t i = 0; i < rows; ++i) {
      expect(offsets[i + 1] - offsets[i] == static_cast<std::int64_t>(expected.size()), "rectangle WKB extent");
      auto const actual = download<std::uint8_t>(view.chars + offsets[i], expected.size(), producer_stream(view));
      expect(actual == expected, "the complete rectangle WKB equals the input model");
    }
    cugeo_geometry_cudf_table_release(selected);
    cugeo_geometry_cudf_table_release(table);
    field->metadata = extension_metadata("geoarrow.polygon", nullptr);
    root.link();
    require(import_tree(context, root, cuda, &table, &diag), diag,
            "register native rectangles without CRS for exact classes");
    cugeo_geometry_cudf_table* keys = nullptr;
    require(cugeo_geometry_cudf_table_factorize_geometry(table, &ordinal, 1, &keys, &diag), diag,
            "factorize native rectangles across the WKB offset boundary");
    cugeo_geometry_cudf_table_release(table);
    auto const key_view = borrow_wide(keys, 0);
    expect(key_view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32 &&
               key_view.row_count == static_cast<std::uint64_t>(rows),
           "large-column keys retain every non-NULL occurrence");
    auto const labels = borrowed_rows(key_view, sizeof(std::int32_t));
    expect(std::all_of(labels.begin(), labels.end(), [&](auto const& value) {
             return value && value == labels.front();
           }),
           "identical input rectangles have one exact WKB class after source release");
    cugeo_geometry_cudf_table_release(keys);
    for (auto* allocation : allocations) expect(cudaFree(allocation) == cudaSuccess, "release GeoArrow input");
  }
  std::cout << "native rectangle WKB payload: " << payload << " bytes\n";
}

// The WKB a registration of `root`, a planar XY native GeoArrow column, reads
// back; the table keeps the column decoded exactly when it has rows.
Rows read_tree(cugeo_geometry_cudf_context* context, Node const& root, bool cuda, std::string const& label) {
  cugeo_geometry_cudf_table* table = nullptr;
  auto diag = diagnostic();
  require(import_tree(context, root, cuda, &table, &diag), diag, label);
  expect(kept_geometry(table, 0).held == (root.length > 0),
         label + (root.length > 0 ? " is kept decoded" : " keeps its empty WKB"));
  auto const rows = binary_rows(table);
  cugeo_geometry_cudf_table_release(table);
  return rows;
}

cugeo_geometry_cudf_status import_tree_status(cugeo_geometry_cudf_context* context, Node const& root, bool cuda) {
  cugeo_geometry_cudf_table* table = nullptr;
  auto diag = diagnostic();
  auto const status = import_tree(context, root, cuda, &table, &diag);
  if (table != nullptr) cugeo_geometry_cudf_table_release(table);
  return status;
}

// Slices [first, first + count) of a MultiPolygonColumn with NULL rows
// `nulls`, registered as the geometry child's slice and as the batch's, in
// both coordinate layouts, with the vertices node or the coordinate arrays
// at a nonzero offset. For a host batch every buffer's bytes before the ones
// the slice uses, and in a second run the bytes after them, lie in an
// unreadable page: only the rows' bytes are read and uploaded, at each
// nesting level. A CUDA batch reads the same rows. Expected rows are the
// hand-built WKB of the slice's rows, NULL as nullopt.
void geoarrow_slices(cugeo_geometry_cudf_context* context, std::vector<std::int64_t> const& nulls,
                     std::vector<std::pair<std::int64_t, std::int64_t>> const& slices) {
  MultiPolygonColumn const column{nulls};
  constexpr auto kRows = MultiPolygonColumn::kRows;
  for (auto const interleaved : {true, false}) {
    for (auto const padding : {Padding{}, Padding{3, 0}, Padding{0, 5}}) {
      MultiPolygonTrees const trees{column, interleaved, padding};
      auto const suffix = trees.label();
      std::vector<void const*> host;
      for (auto const& buffer : trees.contents) host.push_back(buffer.data());
      expect(read_tree(context, *trees.tree(host, false, 0, kRows, false), false,
                       "the unsliced column" + suffix) == column.rows(0, kRows, false),
             "the unsliced column's WKB is its rows'" + suffix);

      DeviceContents const device{trees};
      auto const on_device = device.buffers();
      expect(read_tree(context, *trees.tree(on_device, false, 0, kRows, false), true,
                       "a CUDA column" + suffix) == column.rows(0, kRows, false),
             "a CUDA column's WKB is its rows'" + suffix);

      for (auto const& [first, count] : slices) {
        auto const expected = column.rows(first, count, true);
        auto const rows = " rows [" + std::to_string(first) + ", " +
                          std::to_string(first + count) + ")" + suffix;
        auto const used = trees.used(first);
        auto const used_end = trees.used_end(first, count);
        for (auto const after : {false, true}) {
          auto const label =
              rows + (after ? ", bytes after unreadable" : ", bytes before unreadable");
          GuardedPages pages;
          std::vector<void const*> guarded;
          for (std::size_t index = 0; index < trees.contents.size(); ++index) {
            guarded.push_back(after ? pages.guard_after(trees.contents[index], used_end[index])
                                    : pages.guard_before(trees.contents[index], used[index]));
          }
          for (auto const batch : {false, true}) {
            auto const kind = std::string{batch ? "a batch slice" : "a column slice"};
            expect(read_tree(context, *trees.tree(guarded, true, first, count, batch), false,
                             kind + label) == expected,
                   kind + " reads its rows' WKB" + label);
          }
        }
        for (auto const batch : {false, true}) {
          auto const kind = std::string{batch ? "a CUDA batch slice" : "a CUDA column slice"};
          expect(read_tree(context, *trees.tree(on_device, true, first, count, batch), true,
                           kind + rows) == expected,
                 kind + " reads its rows' WKB" + rows);
        }
      }
    }
  }
}

void geoarrow_slice_upload(cugeo_geometry_cudf_context* context) {
  // Slices start at validity bits 3 (after two NULL rows in the same byte), 0
  // and 1, at the second row (whose polygon and ring offsets start at 1), and
  // one holds EMPTY rows only, so its child windows are all empty. Two hold no
  // rows, inside the column and at its end: an empty relation.
  geoarrow_slices(context, {4, 8, 10},
                  {{11, 19}, {11, 5}, {16, 14}, {17, 13}, {1, 3}, {14, 2}, {24, 6}, {25, 1},
                   {13, 0}, {30, 0}});
  // NULL rows inside slices at validity bits 0, 1 and 3: the first row,
  // the last, consecutive ones, one alone, and NULL and EMPTY rows only.
  geoarrow_slices(context, {4, 8, 10, 13, 16, 17, 22, 29},
                  {{8, 22}, {9, 21}, {11, 19}, {17, 13}, {12, 4}, {16, 1}});
}

// The tree of a geoarrow.multipolygon column of no rows whose children are
// empty too, unsliced, every list's offsets at `offsets` (one zero).
std::unique_ptr<Node> empty_multipolygon_tree(void const* offsets) {
  auto root = std::make_unique<Node>();
  root->format = "+s";
  root->buffers = {nullptr};
  auto* field = root->add("+l", "geometry");
  field->metadata = extension_metadata("geoarrow.multipolygon", nullptr);
  field->flags = ARROW_FLAG_NULLABLE;
  field->buffers = {nullptr, offsets};
  auto* polygons = field->add("+l", "polygons");
  polygons->buffers = {nullptr, offsets};
  auto* rings = polygons->add("+l", "rings");
  rings->buffers = {nullptr, offsets};
  auto* vertices = rings->add("+w:2", "vertices");
  vertices->buffers = {nullptr};
  vertices->add("g", "xy")->buffers = {nullptr, nullptr};
  root->link();
  return root;
}

// The zero offset of an empty list, in host memory or uploaded to the device.
class ZeroOffsets final {
 public:
  explicit ZeroOffsets(bool cuda) : zero_(raw(std::vector<std::int32_t>{0})) {
    if (!cuda) return;
    expect(cudaMalloc(&device_, zero_.size()) == cudaSuccess, "device buffer");
    expect(cudaMemcpy(device_, zero_.data(), zero_.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaDeviceSynchronize() == cudaSuccess,
           "upload buffer");
  }
  ZeroOffsets(ZeroOffsets const&) = delete;
  ZeroOffsets& operator=(ZeroOffsets const&) = delete;
  ~ZeroOffsets() {
    if (device_ != nullptr) cudaFree(device_);
  }
  void const* get() const { return device_ != nullptr ? device_ : zero_.data(); }

 private:
  std::vector<std::uint8_t> zero_;
  void* device_{};
};

// A geoarrow.multipolygon column of no rows whose children are empty too,
// unsliced, in a host and a CUDA batch: an empty relation, registered as a
// table of no rows whose native geometry has physical Binary storage.
void geoarrow_empty_batch(cugeo_geometry_cudf_context* context) {
  for (auto const cuda : {false, true}) {
    auto const label = std::string{cuda ? "an empty CUDA batch" : "an empty host batch"};
    ZeroOffsets const offsets{cuda};
    auto const root = empty_multipolygon_tree(offsets.get());
    cugeo_geometry_cudf_table* table = nullptr;
    auto diag = diagnostic();
    require(import_tree(context, *root, cuda, &table, &diag), diag, label);
    auto const info = column_info(table, 0);
    expect(info.is_geometry == 1 && text(info.geometry_encoding) == "GeoArrow" &&
               info.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY,
           label + ": native geometry with Binary storage");
    auto const view = borrow(table, 0);
    expect(view.row_count == 0, label + ": no rows");
    expect(view.offsets != nullptr &&
               download<std::int32_t>(view.offsets, 1, producer_stream(view)) ==
                   std::vector<std::int32_t>{0},
           label + ": the offsets of no rows");
    expect(binary_rows(table).empty(), label + ": the empty relation");
    cugeo_geometry_cudf_table_release(table);
  }
}

// The tree of a geoarrow.point column of no rows at offset 1, interleaved
// (a fixed-size list of two coordinates) or separated (a struct of x and y),
// whose coordinate arrays hold no value: the column's window, at element 1,
// lies past the end of its children.
std::unique_ptr<Node> empty_point_tree(bool interleaved) {
  auto root = std::make_unique<Node>();
  root->format = "+s";
  root->buffers = {nullptr};
  auto* field = root->add(interleaved ? "+w:2" : "+s", "geometry");
  field->metadata = extension_metadata("geoarrow.point", nullptr);
  field->offset = 1;
  field->buffers = {nullptr};
  if (interleaved) {
    field->add("g", "xy")->buffers = {nullptr, nullptr};
  } else {
    field->add("g", "x")->buffers = {nullptr, nullptr};
    field->add("g", "y")->buffers = {nullptr, nullptr};
  }
  root->link();
  return root;
}

// A batch of no rows whose GeoArrow array differs from its valid schema
// below the column, in host and CUDA memory, is CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH as a
// batch with rows is. A host batch reads the windows its rows address, so
// a column window past its children's end is a mismatch there; a CUDA
// batch reads its children whole, so a child beyond the addressable extent
// is a mismatch there.
void geoarrow_empty_batch_refusals(cugeo_geometry_cudf_context* context) {
  struct Case final {
    char const* label;
    std::unique_ptr<Node> (*tree)(void const* offsets);
    void (*corrupt)(Node& root);
    bool host;
    bool cuda;
  };
  constexpr auto multipolygon = [](void const* offsets) {
    return empty_multipolygon_tree(offsets);
  };
  constexpr auto keep = [](Node&) {};
  std::vector<Case> const cases{
      {"a polygon list without its child array", multipolygon,
       [](Node& root) { root.children[0]->children[0]->array.n_children = 0; }, true, true},
      {"a null ring array", multipolygon,
       [](Node& root) { root.children[0]->children[0]->array_children[0] = nullptr; }, true, true},
      {"a ring list of one buffer", multipolygon,
       [](Node& root) { root.children[0]->children[0]->children[0]->array.n_buffers = 1; }, true,
       true},
      {"a coordinate array of negative length", multipolygon,
       [](Node& root) {
         root.children[0]->children[0]->children[0]->children[0]->children[0]->array.length = -1;
       },
       true, true},
      {"a vertex array without buffers", multipolygon,
       [](Node& root) {
         root.children[0]->children[0]->children[0]->children[0]->array.buffers = nullptr;
       },
       true, true},
      {"interleaved points at offset 1 over no coordinates",
       [](void const*) { return empty_point_tree(true); }, keep, true, false},
      {"separated points at offset 1 over no coordinates",
       [](void const*) { return empty_point_tree(false); }, keep, true, false},
      {"a coordinate array of INT64_MAX values", multipolygon,
       [](Node& root) {
         root.children[0]->children[0]->children[0]->children[0]->children[0]->array.length =
             std::numeric_limits<std::int64_t>::max();
       },
       false, true},
  };
  for (auto const cuda : {false, true}) {
    ZeroOffsets const offsets{cuda};
    for (auto const& item : cases) {
      if (!(cuda ? item.cuda : item.host)) continue;
      auto const label = std::string{item.label} + (cuda ? " (CUDA)" : " (host)");
      auto const root = item.tree(offsets.get());
      item.corrupt(*root);
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      auto const status = import_tree(context, *root, cuda, &table, &diag);
      if (table != nullptr) cugeo_geometry_cudf_table_release(table);
      expect(status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
             label + ": status " + std::to_string(status) + ", not a type mismatch");
    }
  }
}

void set_offset(std::vector<std::uint8_t>& offsets, int width, std::int64_t index,
                std::int64_t value) {
  if (width == 4) {
    auto const narrow = static_cast<std::int32_t>(value);
    std::memcpy(offsets.data() + index * 4, &narrow, 4);
  } else {
    std::memcpy(offsets.data() + index * 8, &value, 8);
  }
}

// The end offsets of a host text slice of rows 1 and 2, read on the host: a
// negative first offset and a decreasing pair are type mismatches. The data
// buffer follows an unreadable page, so reading before it faults.
void host_text_offsets_refusals(cugeo_geometry_cudf_context* context) {
  auto const page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
  auto* mapped =
      mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  expect(mapped != MAP_FAILED, "map the data buffer");
  auto* chars = static_cast<std::uint8_t*>(mapped) + page;
  std::memcpy(chars, "abcdef", 6);
  expect(mprotect(mapped, page, PROT_NONE) == 0, "protect the bytes before the data buffer");
  for (auto const& [offsets, what] :
       {std::pair{std::vector<std::int32_t>{0, -1, 3, 6}, "a negative first offset"},
        std::pair{std::vector<std::int32_t>{0, 3, 4, 2}, "decreasing end offsets"}}) {
    Record record{{Field{"u", "label", {}, true, {{}, raw(offsets), {0}}, 3, 1, 0}}, false};
    record.set_buffer(0, 2, chars);
    auto const status = import_status(context, record, {});
    expect(status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
           std::string{what} + " of a host text slice is a type mismatch: status " +
               std::to_string(status));
  }
  munmap(mapped, 2 * page);
}

// A nullable Int64 column of 72 rows at validity bit offset 3, with NULL
// rows in each of its three 32-bit mask words, described as 72 rows by both
// the batch and the child: registration checks its declared null count
// against the count of the bitmap it builds, refusing one less, and keeps
// every row's value and validity, with the mask bits past the rows clear
// whether or not the source sets the bits past its slice.
void validity_words(cugeo_geometry_cudf_context* context) {
  constexpr std::int64_t kRows = 72;
  constexpr std::int64_t kOffset = 3;
  // Covers the source bits of every 32-bit mask word the slice touches.
  constexpr std::int64_t kSourceBits = kOffset + (kRows + 31) / 32 * 32;
  std::vector<std::int64_t> const nulls{0, 2, 31, 32, 40, 63, 64, 70, 71};
  std::vector<std::int64_t> values;
  std::vector<std::uint8_t> validity((kSourceBits + 7) / 8, 0);
  for (std::int64_t slot = 0; slot < kOffset + kRows; ++slot) {
    values.push_back(slot * 10);
    if (slot >= kOffset && std::find(nulls.begin(), nulls.end(), slot - kOffset) == nulls.end())
      validity[static_cast<std::size_t>(slot / 8)] |= static_cast<std::uint8_t>(1u << (slot % 8));
  }
  auto tail_set = validity;
  for (auto slot = kOffset + kRows; slot < kSourceBits; ++slot)
    tail_set[static_cast<std::size_t>(slot / 8)] |= static_cast<std::uint8_t>(1u << (slot % 8));
  for (auto const cuda : {false, true}) {
    for (auto const* source : {&validity, &tail_set}) {
      auto const label = std::string{cuda ? " (CUDA" : " (host"} +
                         (source == &tail_set ? ", bits set past the slice)" : ")");
      Record record{{Field{"l", "n", {}, true, {*source, raw(values)}, kRows, kOffset,
                           static_cast<std::int64_t>(nulls.size())}},
                    cuda};
      record.set_rows(kRows);
      auto* table = import_ok(context, record, {}, "a nullable Int64 column" + label);
      auto const view = borrow(table, 0);
      expect(view.row_count == kRows, "every row is registered" + label);
      auto const read = download<std::int64_t>(view.values, kRows, producer_stream(view));
      expect(view.validity.data != nullptr, "the column keeps a mask" + label);
      auto const mask = download<std::uint8_t>(view.validity.data, view.validity.byte_length,
                                               producer_stream(view));
      std::int64_t null_count = 0;
      for (std::int64_t row = 0; row < kRows; ++row) {
        auto const bit = view.validity.bit_offset + static_cast<std::uint64_t>(row);
        auto const valid = ((mask[bit / 8] >> (bit % 8)) & 1) != 0;
        auto const null = std::find(nulls.begin(), nulls.end(), row) != nulls.end();
        expect(valid != null, "row " + std::to_string(row) + " validity" + label);
        if (null) ++null_count;
        if (!null)
          expect(read[static_cast<std::size_t>(row)] == (row + kOffset) * 10,
                 "row " + std::to_string(row) + " value" + label);
      }
      expect(null_count == static_cast<std::int64_t>(nulls.size()), "the null count" + label);
      // api.h cugeo_geometry_cudf_validity_desc: import owns the padding libcudf needs,
      // whose null counts take whole mask words.
      for (auto bit = view.validity.bit_offset + kRows; bit < view.validity.byte_length * 8; ++bit)
        expect(((mask[bit / 8] >> (bit % 8)) & 1) == 0,
               "mask bit " + std::to_string(bit) + " past the rows is clear" + label);
      cugeo_geometry_cudf_table_release(table);
      Record miscounted{{Field{"l", "n", {}, true, {*source, raw(values)}, kRows, kOffset,
                               static_cast<std::int64_t>(nulls.size()) - 1}},
                        cuda};
      miscounted.set_rows(kRows);
      expect(import_status(context, miscounted, {}) == CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY,
             "a declared null count the bitmap contradicts is invalid validity" + label);
    }
  }
}

// Malformed slices of host and CUDA batches: offsets addressing polygons
// past the polygon array, a negative or a decreasing pair of the slice's end
// offsets, and a list node with two children. A host batch reads the end
// offsets on the host, a CUDA batch on the device; both refuse the slice as a
// type mismatch before any row is read.
void geoarrow_slice_refusals(cugeo_geometry_cudf_context* context) {
  MultiPolygonColumn const column{{4, 8, 10}};
  constexpr std::int64_t kFirst = 11;
  constexpr std::int64_t kCount = 5;
  for (auto const interleaved : {true, false}) {
    MultiPolygonTrees const trees{column, interleaved, Padding{}};
    auto const width = interleaved ? 4 : 8;
    auto negative = trees.contents[1];
    set_offset(negative, width, kFirst, -1);
    auto decreasing = trees.contents[1];
    set_offset(decreasing, width, kFirst + kCount,
               column.polygon_offsets[static_cast<std::size_t>(kFirst)] - 1);
    MultiPolygonTrees negative_trees{column, interleaved, Padding{}};
    negative_trees.contents[1] = negative;
    MultiPolygonTrees decreasing_trees{column, interleaved, Padding{}};
    decreasing_trees.contents[1] = decreasing;
    for (auto const cuda : {false, true}) {
      auto const suffix = trees.label() + (cuda ? " (CUDA)" : " (host)");
      std::optional<DeviceContents> device;
      std::optional<DeviceContents> negative_device;
      std::optional<DeviceContents> decreasing_device;
      std::vector<void const*> buffers;
      std::vector<void const*> negative_buffers;
      std::vector<void const*> decreasing_buffers;
      if (cuda) {
        buffers = device.emplace(trees).buffers();
        negative_buffers = negative_device.emplace(negative_trees).buffers();
        decreasing_buffers = decreasing_device.emplace(decreasing_trees).buffers();
      } else {
        for (auto const& buffer : trees.contents) buffers.push_back(buffer.data());
        negative_buffers = buffers;
        negative_buffers[1] = negative_trees.contents[1].data();
        decreasing_buffers = buffers;
        decreasing_buffers[1] = decreasing_trees.contents[1].data();
      }
      auto const check = [&](Node const& root, cugeo_geometry_cudf_status expected, std::string const& what) {
        auto const status = import_tree_status(context, root, cuda);
        expect(status == expected, what + suffix + ": status " + std::to_string(status));
      };

      check(*trees.tree(buffers, true, kFirst, MultiPolygonColumn::kRows - kFirst, false,
                        column.polygon_offsets.back() - 1),
            CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "offsets past the child array are a type mismatch");

      check(*trees.tree(negative_buffers, true, kFirst, kCount, false), CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
            "a negative first offset is a type mismatch");

      for (auto const batch : {false, true})
        check(*trees.tree(decreasing_buffers, true, kFirst, kCount, batch), CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
              std::string{"decreasing end offsets of "} + (batch ? "a batch" : "a column") +
                  " slice are a type mismatch");

      auto two_children = trees.tree(buffers, true, kFirst, kCount, false);
      auto* extra = two_children->children[0]->add(interleaved ? "+l" : "+L", "extra");
      extra->buffers = {nullptr, buffers[2]};
      two_children->link();
      check(*two_children, CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
            "a geometry list with two children is a layout mismatch");
    }
  }
}

// Tail slices of a CUDA geoarrow.multipolygon column, as the geometry
// child's slice and as the batch's, in both coordinate layouts, each
// registered in a fresh context. Every buffer holds more than 256 KiB before
// the bytes the slice uses: the geometry array starts at row 2097160, the
// first 65537 polygons, rings and vertices are no row's, and the coordinate
// arrays start at value 32769. Registration copies only the validity, offsets and coordinate bytes
// the slice's rows use at each nesting level, so the context's device peak
// (peak_bytes of cugeo_geometry_cudf_context_get_device_memory, every byte the context
// allocated) stays below 256 KiB. Rows [11, 30) hold EMPTY rows and polygons
// with holes; rows [29, 30) one square; no row is NULL. The oracle is the WKB
// of the same rows registered unsliced from a host batch, which also equals
// their hand-built WKB.
void cuda_geoarrow_tail_slices() {
  constexpr std::uint64_t kBound = 256 * 1024;
  constexpr auto kUnused = static_cast<std::int64_t>(kBound / 4 + 1);
  constexpr Padding kBeyondBound{.vertices = 0,
                                 .values = static_cast<std::int64_t>(kBound / 8 + 1),
                                 .rows = static_cast<std::int64_t>(8 * (kBound + 1)),
                                 .polygons = kUnused,
                                 .rings = kUnused,
                                 .points = kUnused};
  MultiPolygonColumn const column{std::vector<std::int64_t>{}};
  constexpr auto kRows = MultiPolygonColumn::kRows;
  for (auto const interleaved : {true, false}) {
    MultiPolygonTrees const unpadded{column, interleaved, Padding{}};
    std::vector<void const*> host;
    for (auto const& buffer : unpadded.contents) host.push_back(buffer.data());
    Rows unsliced;
    {
      Context context;
      unsliced = read_tree(context.value, *unpadded.tree(host, true, 0, kRows, false), false,
                           "the unsliced host column" + unpadded.label());
    }
    expect(unsliced == column.rows(0, kRows, true),
           "the unsliced host column's WKB is its rows'" + unpadded.label());

    MultiPolygonTrees const trees{column, interleaved, kBeyondBound};
    DeviceContents const device{trees};
    auto const buffers = device.buffers();
    for (auto const& [first, count] : {std::pair<std::int64_t, std::int64_t>{11, 19}, {29, 1}}) {
      Rows const expected(unsliced.begin() + first, unsliced.begin() + first + count);
      for (auto const batch : {false, true}) {
        auto const label = std::string{batch ? "a CUDA batch" : "a CUDA column"} +
                           " tail slice of rows [" + std::to_string(first) + ", " +
                           std::to_string(first + count) + ")" + trees.label();
        Context context;
        expect(read_tree(context.value, *trees.tree(buffers, true, first, count, batch), true,
                         label) == expected,
               label + " reads the WKB of the same rows registered unsliced");
        auto memory = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
        auto diag = diagnostic();
        require(cugeo_geometry_cudf_context_get_device_memory(context.value, &memory, &diag), diag,
                label + ": device memory");
        expect(memory.peak_bytes < kBound,
               label + " copies only the bytes its rows use: device peak " +
                   std::to_string(memory.peak_bytes));
      }
    }
  }
}

// A CUDA geoarrow.multipolygon column whose every buffer starts 1 or 4 bytes
// past an allocation, so the Int32 offsets (interleaved layout) start off a
// 4-byte boundary at 1 and the Int64 offsets (separated layout) off an 8-byte
// boundary at both, at the geometry, polygon and ring levels. Leading unused
// polygons, rings and vertices put each level's window away from offset 0.
// Arrow recommends but does not require aligned buffers. The whole column and
// rows [11, 30) and [29, 30), as the geometry child's slice and as the
// batch's, read the hand-built WKB of their rows; no row is NULL.
void cuda_geoarrow_unaligned_offsets(cugeo_geometry_cudf_context* context) {
  MultiPolygonColumn const column{std::vector<std::int64_t>{}};
  constexpr auto kRows = MultiPolygonColumn::kRows;
  constexpr Padding kUnused{.vertices = 0,
                            .values = 0,
                            .rows = 8,
                            .polygons = 2,
                            .rings = 3,
                            .points = 5};
  for (auto const interleaved : {true, false}) {
    MultiPolygonTrees const trees{column, interleaved, kUnused};
    for (std::size_t const misalignment : {1, 4}) {
      DeviceContents const device{trees, misalignment};
      auto const buffers = device.buffers();
      auto const suffix = trees.label() + ", buffers " + std::to_string(misalignment) +
                          " bytes past their allocation";
      for (auto const& [first, count] :
           {std::pair<std::int64_t, std::int64_t>{0, kRows}, {11, 19}, {29, 1}}) {
        for (auto const batch : {false, true}) {
          auto const label = std::string{batch ? "a CUDA batch" : "a CUDA column"} +
                             " slice of rows [" + std::to_string(first) + ", " +
                             std::to_string(first + count) + ")" + suffix;
          expect(read_tree(context, *trees.tree(buffers, true, first, count, batch), true,
                           label) == column.rows(first, count, true),
                 label + " reads its rows' WKB");
        }
      }
    }
  }
}

// A geoarrow.point column of `points` (nullopt is NULL) with `dims`
// interleaved ordinates per vertex.
struct PointTree final {
  std::vector<std::uint8_t> validity;
  std::vector<double> values;
  Node root;

  PointTree(std::vector<std::optional<std::vector<double>>> const& points, std::size_t dims) {
    auto const rows = static_cast<std::int64_t>(points.size());
    validity.assign((points.size() + 7) / 8, 0);
    std::int64_t nulls = 0;
    for (std::size_t row = 0; row < points.size(); ++row) {
      if (points[row]) {
        validity[row / 8] |= static_cast<std::uint8_t>(1u << (row % 8));
        values.insert(values.end(), points[row]->begin(), points[row]->end());
      } else {
        ++nulls;
        values.insert(values.end(), dims, 0.0);
      }
    }
    root.format = "+s";
    root.length = rows;
    root.buffers = {nullptr};
    auto* field = root.add("+w:" + std::to_string(dims), "geometry");
    field->metadata = extension_metadata("geoarrow.point", nullptr);
    field->flags = ARROW_FLAG_NULLABLE;
    field->length = rows;
    field->null_count = nulls;
    field->buffers = {nulls == 0 ? nullptr : validity.data()};
    auto* coordinates = field->add("g", dims == 2 ? "xy" : "xyz");
    coordinates->length = rows * static_cast<std::int64_t>(dims);
    coordinates->buffers = {nullptr, values.data()};
    root.link();
  }
};

// ISO WKB of a Point of 2 or 3 ordinates (type 1 or 1001).
std::vector<std::uint8_t> point_wkb(std::vector<double> const& ordinates) {
  std::vector<std::uint8_t> out{1};
  std::uint32_t const type = ordinates.size() == 3 ? 1001u : 1u;
  auto const* word = reinterpret_cast<std::uint8_t const*>(&type);
  out.insert(out.end(), word, word + sizeof(type));
  for (auto const value : ordinates) {
    auto const* begin = reinterpret_cast<std::uint8_t const*>(&value);
    out.insert(out.end(), begin, begin + sizeof(value));
  }
  return out;
}

// Registers the host batches `roots` of one schema, the first's.
cugeo_geometry_cudf_table* import_trees(cugeo_geometry_cudf_context* context, std::vector<Node const*> const& roots,
                          std::string const& label) {
  std::vector<ArrowDeviceArray> batches;
  for (auto const* root : roots) {
    ArrowDeviceArray batch{};
    batch.array = root->array;
    batch.device_id = -1;
    batch.device_type = ARROW_DEVICE_CPU;
    batches.push_back(batch);
  }
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = 0;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  std::vector<cugeo_geometry_cudf_cuda_access> accesses(roots.size(), access);
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_table_import_desc);
  descriptor.schema = &roots.front()->schema;
  descriptor.batch_count = batches.size();
  descriptor.batches = batches.data();
  descriptor.batch_access = accesses.data();
  Owner owner;
  descriptor.storage_owner = owner.value;
  descriptor.input_id = bytes("arrow");
  descriptor.row_domain_name = bytes("arrow-rows");
  cugeo_geometry_cudf_table* table = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_import_arrow(context, &descriptor, &table, &diag), diag, label);
  owner.drop();
  return table;
}

std::uint64_t owned_device_bytes(cugeo_geometry_cudf_table* table) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag, "table info");
  return info.owned_device_bytes;
}

cugeo_geometry_cudf_status borrow_status(cugeo_geometry_cudf_table* table, std::uint64_t ordinal) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  auto diag = diagnostic();
  return cugeo_geometry_cudf_table_borrow_column_cuda(table, ordinal, &view, &diag);
}

// A planar XY native GeoArrow column of two batches is kept as the geometry
// a query decodes from its WKB (CUGEO_GEOMETRY_CUDA_ANY, planar XY, SRID 0), with one
// identity on every call and no input envelope bytes; the column itself
// refuses a borrow, and each selection exports the hand-built ISO WKB of its
// rows, a NULL row as NULL and an all-NaN row as POINT EMPTY. An XYZ column
// and a column of no rows keep their WKB.
void geoarrow_kept_decoded(cugeo_geometry_cudf_context* context) {
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  PointTree const first{{std::vector<double>{1, 2}, std::nullopt, std::vector<double>{3, 4}}, 2};
  PointTree const second{{std::vector<double>{nan, nan}, std::vector<double>{-5.5, 6}}, 2};
  auto* table = import_trees(context, {&first.root, &second.root}, "two batches of XY points");
  auto const kept = kept_geometry(table, 0);
  expect(kept.held && kept.source.has_decode_report == 1, "an XY point column keeps genuine decode provenance");
  expect(kept.source.kind == CUGEO_GEOMETRY_CUDA_ANY && kept.source.flags == CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY &&
             kept.source.srid == 0,
         "the kept geometry was decoded as a query decodes the column");
  expect(kept.info.kind == CUGEO_GEOMETRY_CUDA_POINT && kept.info.rows == 5 &&
             kept.info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY &&
             kept.info.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING &&
             kept.info.identity.srid == 0 && (kept.info.identity.hi | kept.info.identity.lo) != 0,
         "the kept geometry holds the column's rows as points");
  expect(kept.report.family_mask == kept.info.family_mask && kept.report.failed_rows == 0 &&
             kept.report.first_point_row == 0,
         "the kept report is the decode's");
  auto const again = kept_geometry(table, 0);
  expect(again.info.identity.hi == kept.info.identity.hi &&
             again.info.identity.lo == kept.info.identity.lo,
         "the kept geometry has one identity");
  expect(owned_device_bytes(table) == 0, "a kept geometry is not input envelope storage");
  expect(borrow_status(table, 0) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
         "a column kept decoded is read through a selection");
  auto const info = column_info(table, 0);
  expect(info.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY && info.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
             info.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XY,
         "a column kept decoded reports Binary");
  Rows const expected{point_wkb({1, 2}), std::nullopt, point_wkb({3, 4}), point_wkb({nan, nan}),
                      point_wkb({-5.5, 6})};
  expect(binary_rows(table) == expected, "a selection exports the rows' ISO WKB");
  expect(binary_rows(table) == expected, "every selection exports the same bytes");
  cugeo_geometry_cudf_table_release(table);

  PointTree const z{{std::vector<double>{1, 2, 3}, std::nullopt}, 3};
  table = import_trees(context, {&z.root}, "XYZ points");
  expect(!kept_geometry(table, 0).held, "an XYZ column keeps its WKB");
  expect(borrow_status(table, 0) == CUGEO_GEOMETRY_CUDF_SUCCESS, "an XYZ column borrows");
  expect(binary_rows(table) == Rows{point_wkb({1, 2, 3}), std::nullopt},
         "an XYZ column holds its rows' ISO WKB");
  cugeo_geometry_cudf_table_release(table);

  PointTree const none{{}, 2};
  table = import_trees(context, {&none.root}, "no XY points");
  expect(!kept_geometry(table, 0).held, "a column of no rows keeps its WKB");
  expect(binary_rows(table).empty(), "a column of no rows reads no rows");
  cugeo_geometry_cudf_table_release(table);
}

// CUDA text and binary columns ("u", "z" with Int32 offsets, "U", "Z" with
// Int64) whose offsets buffer starts 0, 1 or 4 bytes past its allocation:
// Arrow recommends but does not require aligned buffers. Rows "x", "a",
// NULL, "", "bcd", "ef" read whole, whose offsets start at zero, and from
// array offset 1, whose offsets are rebased, read the hand-built rows, through
// a borrowed view whose offsets are aligned to their width
// (cugeo_geometry_cudf_table_cuda_column_view, api.h), whether the one batch is borrowed,
// copied (CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY) or one of two batches; aligned Int32
// offsets read whole from a borrowed batch are borrowed in place, not copied.
// Decreasing offsets in such a buffer are a type mismatch.
void cuda_text_unaligned_offsets(cugeo_geometry_cudf_context* context) {
  std::vector<std::int64_t> const offsets{0, 1, 2, 2, 2, 5, 7};
  std::string const text = "xabcdef";
  std::vector<std::uint8_t> const chars(text.begin(), text.end());
  std::vector<std::uint8_t> const validity{0b111011};
  auto const row = [](std::string_view value) {
    return std::optional<std::vector<std::uint8_t>>{
        std::vector<std::uint8_t>(value.begin(), value.end())};
  };
  Rows const rows{row("x"), row("a"), std::nullopt, row(""), row("bcd"), row("ef")};
  for (auto const* format : {"u", "z", "U", "Z"}) {
    auto const width = std::string_view{format} == "u" || std::string_view{format} == "z" ? 4 : 8;
    for (std::size_t const misalignment : {0, 1, 4}) {
      MisalignedCopy const device{offsets_bytes(offsets, width), misalignment};
      for (std::int64_t const first : {0, 1}) {
        for (auto const mode : {"borrowed", "copied", "two batches"}) {
          auto const borrowed = std::string_view{mode} == "borrowed";
          auto const batches = std::string_view{mode} == "two batches" ? 2 : 1;
          auto const label = std::string{"\""} + format + "\" offsets " +
                             std::to_string(misalignment) +
                             " bytes past their allocation, rows [" + std::to_string(first) +
                             ", 6), " + mode;
          Record record{{Field{format, "value", {}, true,
                               {validity, offsets_bytes(offsets, width), chars}, 6, first, 1}},
                        true};
          record.set_buffer(0, 1, device.data());
          Owner owner;
          cugeo_geometry_cudf_table* table = nullptr;
          auto diag = diagnostic();
          require(import(context, std::vector<Record const*>(batches, &record), owner, {},
                         std::string_view{mode} == "copied", &table, &diag),
                  diag, "register " + label);
          auto const view = borrow(table, 0);
          expect(reinterpret_cast<std::uintptr_t>(view.offsets) % view.offset_width == 0,
                 label + ": the borrowed offsets are aligned to their width");
          if (borrowed && width == 4 && misalignment % 4 == 0 && first == 0)
            expect(static_cast<void const*>(view.offsets) == device.data(),
                   label + ": aligned Int32 offsets from zero are borrowed in place");
          Rows expected;
          for (int batch = 0; batch < batches; ++batch)
            expected.insert(expected.end(), rows.begin() + first, rows.end());
          expect(binary_rows(table) == expected, label + " reads its rows");
          cugeo_geometry_cudf_table_release(table);
          expect(owner.releases() == 1, label + ": the producer is released once");
        }
      }
    }
    auto const decreasing = offsets_bytes({0, 1, 3, 2}, width);
    for (std::size_t const misalignment : {1, 4}) {
      MisalignedCopy const device{decreasing, misalignment};
      Record record{{Field{format, "value", {}, false, {{}, decreasing, chars}, 3, 0, 0}}, true};
      record.set_buffer(0, 1, device.data());
      auto const status = import_status(context, record, {});
      expect(status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
             std::string{"decreasing \""} + format + "\" offsets " + std::to_string(misalignment) +
                 " bytes past their allocation are a type mismatch: status " +
                 std::to_string(status));
    }
  }
}

// A device allocator over cudaMallocAsync that counts every byte it lends.
struct CountingAllocator final {
  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t alignment,
                               std::uintptr_t stream, void** out) {
    if (alignment > 256) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    if (cudaMallocAsync(out, bytes, reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess)
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    static_cast<CountingAllocator*>(state)->lent += bytes;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void*, void* pointer, std::uint64_t, std::uint64_t,
                         std::uintptr_t stream) {
    cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream));
  }
  cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    return value;
  }
  std::atomic<std::uint64_t> lent{0};
};

// A copied CUDA batch and two CUDA batches of 500,000 "u" rows, assembled
// into owned columns, allocate the same device bytes whether their offsets
// start 0 or 1 byte past their allocation: assemble reads the unaligned
// offsets in place, without an aligned intermediate copy.
void cuda_text_unaligned_assembled_allocations() {
  constexpr std::int64_t kTextRows = 500'000;
  std::vector<std::int64_t> offsets(kTextRows + 1);
  for (std::int64_t row = 0; row <= kTextRows; ++row) offsets[row] = row;
  std::vector<std::uint8_t> const chars(kTextRows, 'a');
  auto const host = offsets_bytes(offsets, 4);
  for (auto const copy : {true, false}) {
    auto const batches = copy ? 1 : 2;
    auto const name = std::string{copy ? "a copied CUDA batch" : "two CUDA batches"};
    std::uint64_t lent[2]{};
    for (std::size_t const misalignment : {0, 1}) {
      auto const label = name + " with offsets " + std::to_string(misalignment) +
                         " bytes past their allocation";
      MisalignedCopy const device{host, misalignment};
      Record record{{Field{"u", "value", {}, false, {{}, host, chars}, kTextRows, 0, 0}}, true};
      record.set_buffer(0, 1, device.data());
      CountingAllocator allocator;
      auto const callbacks = allocator.callbacks();
      {
        Context context{64 * kMiB, 1'000'000, 16 * kMiB, &callbacks};
        Owner owner;
        cugeo_geometry_cudf_table* table = nullptr;
        auto diag = diagnostic();
        require(import(context.value, std::vector<Record const*>(batches, &record), owner, {},
                       copy, &table, &diag),
                diag, "register " + label);
        auto const view = borrow(table, 0);
        expect(view.offset_width == 4 &&
                   download<std::int32_t>(view.offsets, 2, producer_stream(view)) ==
                       std::vector<std::int32_t>{0, 1},
               label + ": the assembled offsets start 0, 1");
        cugeo_geometry_cudf_table_release(table);
      }
      expect(cudaDeviceSynchronize() == cudaSuccess, label + ": frees complete");
      lent[misalignment] = allocator.lent;
    }
    expect(lent[1] == lent[0], name + " with unaligned offsets allocate " +
                                   std::to_string(lent[1]) + " device bytes, as aligned ones do " +
                                   std::to_string(lent[0]));
  }
}

// A device allocator over cudaMallocAsync that refuses an allocation that
// would raise the bytes it has lent and not taken back above `cap`.
struct CappedAllocator final {
  static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t alignment,
                               std::uintptr_t stream, void** out) {
    auto& self = *static_cast<CappedAllocator*>(state);
    if (alignment > 256 || self.live + bytes > self.cap) {
      ++self.refusals;
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    }
    if (cudaMallocAsync(out, bytes, reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess)
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    auto const live = self.live.fetch_add(bytes) + bytes;
    auto peak = self.peak.load();
    while (peak < live && !self.peak.compare_exchange_weak(peak, live)) {}
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t bytes, std::uint64_t,
                         std::uintptr_t stream) {
    cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream));
    static_cast<CappedAllocator*>(state)->live -= bytes;
  }
  cugeo_geometry_cudf_allocator callbacks() {
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
    value.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
    value.user_data = this;
    value.allocate = allocate;
    value.deallocate = deallocate;
    return value;
  }
  std::atomic<std::uint64_t> live{0};
  std::atomic<std::uint64_t> peak{0};
  std::atomic<std::uint64_t> refusals{0};
  std::atomic<std::uint64_t> cap{std::numeric_limits<std::uint64_t>::max()};
};

// An application suballocator and an ordinary producer share one CUDA
// backing allocation. The source table authenticates each published span.
void mixed_source_allocation_evidence() {
  struct Slab final {
    static constexpr std::uint64_t size() { return 4 * kMiB; }
    void* data{};
    std::atomic<std::uint64_t> next{4096};
    std::atomic<std::uint64_t> live{};
    Slab() { expect(cudaMalloc(&data, size()) == cudaSuccess, "allocate shared slab"); }
    ~Slab() { expect(cudaFree(data) == cudaSuccess, "release shared slab"); }
    static cugeo_geometry_cudf_status allocate(void* state, std::uint64_t bytes, std::uint64_t alignment,
                                 std::uintptr_t, void** out) {
      auto& self = *static_cast<Slab*>(state);
      auto const offset = self.next.fetch_add((bytes + 255) & ~std::uint64_t{255});
      if (alignment > 256 || offset > size() - 4096 || bytes > size() - 4096 - offset)
        return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
      *out = static_cast<std::uint8_t*>(self.data) + offset;
      self.live += bytes;
      return CUGEO_GEOMETRY_CUDF_SUCCESS;
    }
    static void deallocate(void* state, void*, std::uint64_t bytes, std::uint64_t,
                           std::uintptr_t) {
      static_cast<Slab*>(state)->live -= bytes;
    }
  } slab;
  auto allocator = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
  allocator.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
  allocator.user_data = &slab;
  allocator.allocate = Slab::allocate;
  allocator.deallocate = Slab::deallocate;
  {
    Context context{64 * kMiB, 1'000'000, 16 * kMiB, &allocator};
    auto* native = static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
    auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native->execution_stream())};
    std::vector<std::int64_t> a, b;
    for (std::int64_t i = 0; i < 10; ++i) { a.push_back(i); b.push_back(i * 10); }
    rmm::device_buffer owned{a.size() * sizeof(a[0]), stream, native->input_resource()};
    auto* ordinary = static_cast<std::uint8_t*>(slab.data) + Slab::size() - 4096;
    expect(cudaMemcpyAsync(owned.data(), a.data(), owned.size(), cudaMemcpyHostToDevice,
                           stream.get()) == cudaSuccess, "upload context column");
    expect(cudaMemcpyAsync(ordinary, b.data(), b.size() * sizeof(b[0]), cudaMemcpyHostToDevice,
                           stream.get()) == cudaSuccess, "upload ordinary column");
    expect(cudaStreamSynchronize(stream.get()) == cudaSuccess, "retire producer uploads");
    Record record{{Field{"l", "a", {}, false, {{}, {}}, 10},
                   Field{"l", "b", {}, false, {{}, {}}, 10}}, true};
    record.set_buffer(0, 1, owned.data());
    record.set_buffer(1, 1, ordinary);
    for (auto const* pointer : {owned.data(), static_cast<void*>(ordinary)}) {
      cugeo::geometry::cudf::detail::NativePointerInfo physical{};
      expect(cugeo::geometry::cudf::detail::real_table_native_ops().pointer_info(
                 reinterpret_cast<CUdeviceptr>(pointer), &physical) == CUGEO_GEOMETRY_CUDF_SUCCESS,
             "inspect shared backing allocation");
      auto const recorded = native->device_memory().owned_allocation(
          reinterpret_cast<std::uintptr_t>(pointer), owned.size());
      std::cout << "mixed source pointer=" << pointer
                << " physical_base=" << reinterpret_cast<void*>(physical.allocation_base)
                << " physical_bytes=" << physical.allocation_bytes
                << " recorded_base=" << reinterpret_cast<void*>(recorded ? recorded->base : 0)
                << " recorded_bytes=" << (recorded ? recorded->bytes : 0)
                << " source_bytes=" << owned.size() << std::endl;
    }
    Owner owner;
    cugeo_geometry_cudf_table* source{};
    auto diag = diagnostic();
    require(import(context.value, record, owner, {}, false, &source, &diag), diag,
            "register mixed source spans");
    owner.drop();
    cugeo_geometry_cudf_external_owner* alias{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_create_alias_owner(source, &alias, &diag), diag, "retain mixed source");
    std::array<cugeo_geometry_cudf_table_cuda_column_view, 2> views{borrow(source, 0), borrow(source, 1)};
    std::array<cugeo_geometry_cudf_column_desc, 2> columns{};
    for (std::size_t i = 0; i < columns.size(); ++i) {
      auto const info = column_info(source, i);
      auto& column = columns[i];
      column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
      column.field_id = static_cast<std::uint32_t>(i + 1);
      column.logical_type = info.logical_type;
      column.type_digest = info.type_digest;
      column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
      column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      column.field_name = info.name;
      column.row_count = views[i].row_count;
      column.values = views[i].values;
      column.values_bytes = views[i].values_bytes;
      column.validity = views[i].validity;
      column.column_version = {100 + i, 200 + i};
      column.column_owner = {300, 301};
      column.storage_owner = alias;
      column.cuda = &views[i].cuda;
    }
    auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
    descriptor.input_id = bytes("mixed");
    descriptor.row_domain_name = bytes("rows");
    descriptor.row_count = a.size();
    descriptor.column_count = columns.size();
    descriptor.columns = columns.data();
    descriptor.table_version = {400, 401};
    descriptor.table_owner = {402, 403};
    descriptor.row_domain_version = {404, 405};
    descriptor.row_domain_owner = {406, 407};
    Owner first, second;
    columns[0].values = ordinary;
    columns[0].storage_owner = first.value;
    columns[1].storage_owner = second.value;
    cugeo_geometry_cudf_table* rejected = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
    diag = diagnostic();
    expect(cugeo_geometry_cudf_table_import(context.value, &descriptor, &rejected, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
           "distinct owners of one physical allocation are inconsistent");
    expect(rejected == nullptr, "inconsistent evidence publishes no table");
    columns[0].values = views[0].values;
    columns[0].storage_owner = alias;
    columns[1].storage_owner = alias;
    auto contradictory = cugeo::geometry::cudf::detail::real_table_native_ops();
    contradictory.pointer_info = [](CUdeviceptr pointer,
                                    cugeo::geometry::cudf::detail::NativePointerInfo* info) noexcept {
      auto const status = cugeo::geometry::cudf::detail::real_table_native_ops().pointer_info(pointer, info);
      if (status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
          pointer - info->allocation_base > info->allocation_bytes / 2) {
        info->allocation_base += 256;
        info->allocation_bytes -= 256;
      }
      return status;
    };
    auto const preflight = cugeo::geometry::cudf::detail::validate_table_preflight(
        descriptor, std::pmr::get_default_resource());
    cugeo_geometry_cudf_status contradiction_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
    try {
      auto admission = cugeo::geometry::cudf::detail::prepare_native_table(
          context.value->info(), *native, preflight, contradictory);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      contradiction_status = error.status();
    }
    expect(contradiction_status == CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
           "authenticated spans do not admit contradictory physical ranges");
    cugeo_geometry_cudf_table* imported{};
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_import(context.value, &descriptor, &imported, &diag), diag,
            "import authenticated mixed source spans");
    cugeo_geometry_cudf_external_owner_release(alias);
    cugeo_geometry_cudf_table_release(source);
    expect(owner.releases() == 0, "the consumer retains the source storage owner");
    for (std::size_t i = 0; i < columns.size(); ++i) {
      Rows expected;
      for (auto value : i == 0 ? a : b) expected.emplace_back(raw(std::vector<std::int64_t>{value}));
      expect(borrowed_rows(views[i], sizeof(std::int64_t)) == expected,
             "complete ordered Int64 rows survive source release");
    }
    cugeo_geometry_cudf_table_release(imported);
    expect(owner.releases() == 1, "last alias releases the producer once");
  }
  expect(slab.live == 0, "the context returns every suballocation");
}

// A copied CUDA batch of 500,000 one-byte text rows whose offsets width
// differs from the column's: Int32 offsets at a threshold the column's bytes
// reach, and Int64 offsets below it. Import allocates the column's offsets at
// its width and its bytes, and no offsets at the other width: it succeeds
// under a cap one byte short of also holding a converted copy of the offsets.
void text_width_conversion_allocations() {
  constexpr std::int64_t kTextRows = 500'000;
  std::vector<std::int64_t> offsets(kTextRows + 1);
  for (std::int64_t row = 0; row <= kTextRows; ++row) offsets[row] = row;
  std::vector<std::uint8_t> chars(kTextRows);
  for (std::int64_t row = 0; row < kTextRows; ++row)
    chars[row] = static_cast<std::uint8_t>('a' + row % 26);
  for (auto const source_width : {4, 8}) {
    auto const width = 12 - source_width;
    auto const label = "a copied CUDA batch of Int" + std::to_string(8 * source_width) +
                       " offsets becoming Int" + std::to_string(8 * width);
    if (width == 8)
      expect(::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", std::to_string(kTextRows).c_str(), 1) ==
                 0,
             "set the large-strings threshold");
    auto const host = offsets_bytes(offsets, source_width);
    MisalignedCopy const device{host, 0};
    Record record{{Field{source_width == 4 ? "u" : "U", "value", {}, false, {{}, host, chars},
                         kTextRows, 0, 0}},
                  true};
    record.set_buffer(0, 1, device.data());
    CappedAllocator allocator;
    auto const callbacks = allocator.callbacks();
    {
      Context context{64 * kMiB, 1'000'000, 16 * kMiB, &callbacks};
      auto const column = static_cast<std::uint64_t>(width * (kTextRows + 1) + kTextRows);
      auto const conversion = static_cast<std::uint64_t>(width * (kTextRows + 1));
      allocator.cap = allocator.live + column + conversion - 1;
      Owner owner;
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      require(import(context.value, record, owner, {}, true, &table, &diag), diag,
              "register " + label);
      auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
      view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_borrow_column_cuda(table, 0, &view, &diag), diag, "borrow " + label);
      expect(view.row_count == kTextRows && view.offset_width == static_cast<std::uint32_t>(width),
             label + ": Int" + std::to_string(8 * width) + " offsets");
      std::vector<std::int64_t> read;
      if (width == 8) {
        read = download<std::int64_t>(view.offsets, kTextRows + 1, producer_stream(view));
      } else {
        for (auto const offset :
             download<std::int32_t>(view.offsets, kTextRows + 1, producer_stream(view)))
          read.push_back(offset);
      }
      expect(read == offsets, label + ": the offsets address each row");
      expect(download<std::uint8_t>(view.chars, kTextRows, producer_stream(view)) == chars,
             label + ": the rows keep their bytes");
      cugeo_geometry_cudf_table_release(table);
    }
    if (width == 8)
      expect(::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD") == 0,
             "unset the large-strings threshold");
    expect(cudaDeviceSynchronize() == cudaSuccess, label + ": frees complete");
  }
}

void owner_lifetimes(cugeo_geometry_cudf_context* context) {
  std::vector<std::int64_t> const values{7, 8, 9};
  auto make = [&](bool cuda) {
    return std::make_unique<Record>(
        std::vector<Field>{Field{"l", "id", {}, false, {{}, raw(values)}, 3, 0, 0}}, cuda);
  };
  auto read = [&](cugeo_geometry_cudf_table* table, std::string const& label) {
    auto const view = borrow(table, 0);
    expect(download<std::int64_t>(view.values, 3, producer_stream(view)) == values, label);
  };
  {
    // A borrowed CUDA batch keeps the producer's storage until the last
    // table that reads it is released, selections included.
    auto record = make(true);
    Owner owner;
    cugeo_geometry_cudf_table* table = nullptr;
    auto diag = diagnostic();
    require(import(context, *record, owner, {}, false, &table, &diag), diag, "borrow");
    expect(owner.releases() == 0, "a borrowing table retains the owner");
    std::uint64_t const ordinal = 0;
    cugeo_geometry_cudf_table* selected = nullptr;
    diag = diagnostic();
    auto const all = every_row(table);
    require(cugeo_geometry_cudf_table_select_source_columns(table, &ordinal, 1, &all, &selected, &diag), diag,
            "select");
    cugeo_geometry_cudf_table_release(table);
    expect(owner.releases() == 0, "a selection retains the borrowed storage");
    read(selected, "a selection reads the borrowed values");
    cugeo_geometry_cudf_table_release(selected);
    expect(owner.releases() == 1, "the owner is released once with the last table");
  }
  for (auto const& [cuda, copy] : {std::pair{true, true}, std::pair{false, false}}) {
    auto const label = std::string{cuda ? "a copied CUDA batch" : "a host batch"};
    auto record = make(cuda);
    Owner owner;
    cugeo_geometry_cudf_table* table = nullptr;
    auto diag = diagnostic();
    require(import(context, *record, owner, {}, copy, &table, &diag), diag, label);
    expect(owner.releases() == 1, label + " releases the producer at registration");
    record.reset();
    read(table, label + " reads its own storage after the producer is gone");
    cugeo_geometry_cudf_table_release(table);
    expect(owner.releases() == 1, label + ": one release");
  }
}

// Fail the consuming table allocation, after the source state has been
// adopted. Other host allocations use the existing checked PMR resource.
class TableAllocationFailure final : public std::pmr::memory_resource {
 public:
  explicit TableAllocationFailure(bool typed_host) : typed_host_{typed_host} {}
  cugeo::geometry::cudf::test::FailingResource resource;
  bool armed{};

 private:
  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    if (armed && bytes == sizeof(cugeo_geometry_cudf_table) && alignment == alignof(cugeo_geometry_cudf_table)) {
      armed = false;
      resource.fail_next();
      try {
        return resource.allocate(bytes, alignment);
      } catch (std::bad_alloc const&) {
        if (typed_host_)
          throw cugeo::geometry::cudf::detail::HostAllocationFailed{"injected typed host exhaustion"};
        throw;
      }
    }
    return resource.allocate(bytes, alignment);
  }
  void do_deallocate(void* pointer, std::size_t bytes, std::size_t alignment) override {
    resource.deallocate(pointer, bytes, alignment);
  }
  bool do_is_equal(std::pmr::memory_resource const& other) const noexcept override {
    return this == &other;
  }
  bool const typed_host_;
};

void source_selection_allocation_failure(bool typed_host) {
  TableAllocationFailure memory{typed_host};
  auto const expected_status = typed_host ? CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED : CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  {
    auto* previous = std::pmr::set_default_resource(&memory);
    Context context;
    std::pmr::set_default_resource(previous);
    auto const context_allocations = memory.resource.outstanding();
    std::vector<std::int64_t> const values{9, 7, 9};
    Record record{{Field{"l", "id", {}, false, {{}, raw(values)}, 3, 0, 0},
                   binary_field("payload", {std::vector<std::uint8_t>{'x'}, std::nullopt,
                                             std::vector<std::uint8_t>{}})}, true};
    {
      Owner refused_owner;
      cugeo_geometry_cudf_table* refused = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
      auto diag = diagnostic();
      auto const destructions = native_state_destructions.load();
      memory.armed = true;
      auto const status = import(context.value, record, refused_owner, {}, false, &refused, &diag);
      expect(!memory.armed && memory.resource.refusals() != 0,
             "Arrow publication reaches the consuming allocation failure");
      expect(status == expected_status && diag.status == expected_status,
             "Arrow publication preserves the injected allocation failure kind");
      // copy_table consumes its native state on success and failure.
      expect(native_state_destructions.load() - destructions == 1,
             "failed Arrow publication destroys its native state exactly once");
      expect(refused == nullptr, "failed Arrow publication clears its output");
      expect(refused_owner.releases() == 1, "failed publication releases the producer once");
      expect(memory.resource.outstanding() == context_allocations,
             "failed publication returns its host allocations");
    }
    Owner owner;
    cugeo_geometry_cudf_table* table = nullptr;
    auto diag = diagnostic();
    require(import(context.value, record, owner, {}, false, &table, &diag), diag,
            "register selection failure input");
    auto const allocations = memory.resource.outstanding();
    // api.h: tables retain their context and storage until the last release.
    auto const context_refs = context.value->reference_count_for_test();
    auto const table_refs = table->reference_count_for_test();
    auto all = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
    all.row_count = values.size();
    std::uint64_t const ordinals[]{1, 0};
    cugeo_geometry_cudf_table* selected = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
    auto const refusals = memory.resource.refusals();
    auto const destructions = native_state_destructions.load();
    memory.armed = true;
    diag = diagnostic();
    auto const status = cugeo_geometry_cudf_table_select_source_columns(table, ordinals, 2, &all, &selected, &diag);
    expect(!memory.armed && memory.resource.refusals() > refusals,
           "source selection reaches the consuming allocation failure");
    expect(status == expected_status && diag.status == expected_status,
           "selection preserves the injected allocation failure kind");
    expect(native_state_destructions.load() - destructions == 1,
           "failed selection destroys its native state exactly once");
    expect(selected == nullptr, "failed selection clears its output");
    expect(memory.resource.outstanding() == allocations,
           "failed selection returns its host allocations");
    expect(context.value->reference_count_for_test() == context_refs &&
               table->reference_count_for_test() == table_refs,
           "failed selection balances context and source storage ownership");
    diag = diagnostic();
    require(cugeo_geometry_cudf_table_select_source_columns(table, ordinals, 2, &all, &selected, &diag), diag,
            "select after host exhaustion");
    cugeo_geometry_cudf_table_release(table);
    expect(owner.releases() == 0, "the successful selection retains producer storage");
    expect(text(column_info(selected, 0).name) == "payload" &&
               text(column_info(selected, 1).name) == "id",
           "selection preserves requested column order");
    auto const view = borrow(selected, 1);
    expect(download<std::int64_t>(view.values, 3, producer_stream(view)) == values,
           "selection preserves ordered duplicate input rows");
    expect(binary_rows(selected) ==
               Rows{std::vector<std::uint8_t>{'x'}, std::nullopt, std::vector<std::uint8_t>{}},
           "selection preserves binary payload, NULL and EMPTY");
    cugeo_geometry_cudf_table_release(selected);
    expect(owner.releases() == 1, "the producer is destroyed once after its last selection");
    expect(memory.resource.outstanding() == context_allocations,
           "released tables return their host allocations");
  }
  expect(memory.resource.outstanding() == 0, "selection failure leaves no host allocation");
  std::cout << "source selection allocation failure: " << (typed_host ? "typed host" : "untyped")
            << " status " << expected_status << ": cleanup and recovery passed\n";
}

void source_selection_allocation_failures() {
  source_selection_allocation_failure(true);
  source_selection_allocation_failure(false);
}

// A column of the ranged-selection records: its Arrow format, name and rows
// (nullopt is NULL; a fixed-width row is its value's little-endian bytes, a
// text or binary row its bytes).
struct ModelColumn final {
  std::string format;
  std::string name;
  Rows rows;
};

// The Arrow field of `column`: Int64 offsets for "U" and "Z", Int32 for "u"
// and "z", a validity bitmap only when a row is NULL, and fill bytes under a
// NULL fixed-width row.
Field model_field(ModelColumn const& column) {
  auto const rows = column.rows.size();
  std::vector<std::uint8_t> validity((rows + 7) / 8, 0);
  std::int64_t nulls = 0;
  for (std::size_t row = 0; row < rows; ++row) {
    if (column.rows[row])
      validity[row / 8] |= static_cast<std::uint8_t>(1u << (row % 8));
    else
      ++nulls;
  }
  std::vector<std::vector<std::uint8_t>> buffers{nulls == 0 ? std::vector<std::uint8_t>{}
                                                            : validity};
  if (column.format == "l" || column.format == "i") {
    std::size_t const width = column.format == "l" ? 8 : 4;
    std::vector<std::uint8_t> values;
    for (auto const& row : column.rows) {
      if (row)
        values.insert(values.end(), row->begin(), row->end());
      else
        values.insert(values.end(), width, 0xA5);
    }
    buffers.push_back(std::move(values));
  } else {
    std::vector<std::int64_t> offsets{0};
    std::vector<std::uint8_t> chars;
    for (auto const& row : column.rows) {
      if (row) chars.insert(chars.end(), row->begin(), row->end());
      offsets.push_back(static_cast<std::int64_t>(chars.size()));
    }
    if (column.format == "U" || column.format == "Z") {
      buffers.push_back(raw(offsets));
    } else {
      buffers.push_back(raw(std::vector<std::int32_t>(offsets.begin(), offsets.end())));
    }
    if (chars.empty()) chars.push_back(0);
    buffers.push_back(std::move(chars));
  }
  return Field{column.format, column.name, {},    true, std::move(buffers),
               static_cast<std::int64_t>(rows), 0, nulls};
}

// The rows of borrowed column `view`, whose values are `width` bytes, or 0
// for a text or binary column: nullopt is NULL.
Rows borrowed_rows(cugeo_geometry_cudf_table_cuda_column_view const& view, std::size_t width) {
  auto const rows = view.row_count;
  std::vector<std::uint8_t> mask;
  if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0)
    mask = download<std::uint8_t>(view.validity.data, view.validity.byte_length,
                                  producer_stream(view));
  std::vector<std::int64_t> offsets;
  std::vector<std::uint8_t> bytes;
  if (width == 0) {
    expect(view.offset_width == 4 || view.offset_width == 8, "a text or binary column has offsets");
    if (view.offset_width == 8) {
      offsets = download<std::int64_t>(view.offsets, rows + 1, producer_stream(view));
    } else {
      for (auto const offset :
           download<std::int32_t>(view.offsets, rows + 1, producer_stream(view)))
        offsets.push_back(offset);
    }
    bytes = download<std::uint8_t>(view.chars, static_cast<std::uint64_t>(offsets.back()),
                                   producer_stream(view));
  } else {
    expect(view.values_bytes == rows * width, "the values cover the rows");
    bytes = download<std::uint8_t>(view.values, rows * width, producer_stream(view));
  }
  Rows out;
  for (std::uint64_t row = 0; row < rows; ++row) {
    auto const bit = view.validity.bit_offset + row;
    if (!mask.empty() && ((mask[bit / 8] >> (bit % 8)) & 1) == 0) {
      out.emplace_back(std::nullopt);
      continue;
    }
    auto const begin = width == 0 ? offsets[row] : static_cast<std::int64_t>(row * width);
    auto const end = width == 0 ? offsets[row + 1] : begin + static_cast<std::int64_t>(width);
    out.emplace_back(std::vector<std::uint8_t>(bytes.begin() + begin, bytes.begin() + end));
  }
  return out;
}

// NULL descriptor bytes are arbitrary and must not be read.
Field view_field(std::string format, std::vector<std::optional<std::string>> const& rows) {
  std::vector<std::uint8_t> validity((rows.size() + 7) / 8);
  std::vector<std::uint8_t> records(rows.size() * 16, 0xff);
  std::array<std::vector<std::uint8_t>, 2> data{{{1, 2, 3}, {4, 5, 6, 7, 8}}};
  std::int64_t nulls{};
  for (std::size_t row = 0; row < rows.size(); ++row) {
    if (!rows[row]) { ++nulls; continue; }
    validity[row / 8] |= static_cast<std::uint8_t>(1u << (row % 8));
    auto* record = records.data() + row * 16;
    std::memset(record, 0, 16);
    auto const size = static_cast<std::int32_t>(rows[row]->size());
    std::memcpy(record, &size, 4);
    if (size <= 12) std::memcpy(record + 4, rows[row]->data(), size);
    else {
      auto const index = static_cast<std::int32_t>(row % 2);
      auto& buffer = data[index];
      auto const offset = static_cast<std::int32_t>(buffer.size());
      std::memcpy(record + 4, rows[row]->data(), 4);
      std::memcpy(record + 8, &index, 4);
      std::memcpy(record + 12, &offset, 4);
      buffer.insert(buffer.end(), rows[row]->begin(), rows[row]->end());
    }
  }
  auto sizes = raw(std::vector<std::int64_t>{static_cast<std::int64_t>(data[0].size()),
                                             static_cast<std::int64_t>(data[1].size())});
  return {std::move(format), "value", {}, true,
          {validity, records, data[0], data[1], sizes}, static_cast<std::int64_t>(rows.size()), 0, nulls};
}

void binary_views(cugeo_geometry_cudf_context* context) {
  for (auto const& values : std::vector<std::vector<std::optional<std::string>>>{
           {"prefix", "abcdefghijkl", "abcdefghijklm", std::nullopt, "", "café", "abcdefghijklm",
            "a different long value", std::string{"a\0b", 3}},
           {"prefix", std::string(65'537, 'x'), std::nullopt, "", "abcdefghijklm"},
           {std::nullopt, "", std::nullopt, ""},
           {std::nullopt, std::nullopt}}) {
    Rows expected;
    for (auto const& value : values) {
      if (value) expected.emplace_back(std::in_place, value->begin(), value->end());
      else expected.emplace_back(std::nullopt);
    }
    for (auto const* format : {"vu", "vz"}) {
      for (bool const cuda : {false, true}) {
        for (bool const host_sizes : {false, true}) {
          if (!cuda && host_sizes) continue;
          for (bool const copy : {false, true}) {
            for (auto const first : {std::size_t{0}, std::size_t{1}, values.size()}) {
              auto field = view_field(format, values);
              field.offset = static_cast<std::int64_t>(first);
              if (first > 0) std::memset(field.buffers[1].data(), 0xff, 16);
              Record record{{field}, cuda};
              if (host_sizes) record.set_buffer(0, field.buffers.size() - 1, field.buffers.back().data());
              auto* table = import_ok(context, record, {}, "binary/string view", copy);
              auto const actual = borrowed_rows(borrow_wide(table, 0), 0);
              expect(actual == Rows(expected.begin() + static_cast<std::ptrdiff_t>(first), expected.end()),
                     "view rows preserve complete payload, duplicates, NULL and empty values");
              cugeo_geometry_cudf_table_release(table);
            }
          }
          auto first = view_field(format, values);
          auto second = view_field(format, values);
          Record one{{first}, cuda}, two{{second}, cuda};
          if (host_sizes) {
            one.set_buffer(0, first.buffers.size() - 1, first.buffers.back().data());
            two.set_buffer(0, second.buffers.size() - 1, second.buffers.back().data());
          }
          Owner owner;
          cugeo_geometry_cudf_table* table = nullptr;
          auto diag = diagnostic();
          require(import(context, {&one, &two}, owner, {}, false, &table, &diag), diag, "two view batches");
          auto both = expected;
          both.insert(both.end(), expected.begin(), expected.end());
          expect(borrowed_rows(borrow_wide(table, 0), 0) == both, "concatenated view batches preserve every row");
          cugeo_geometry_cudf_table_release(table);
        }
      }
    }
  }

  int device{};
  cudaDeviceProp properties{};
  expect(cudaGetDevice(&device) == cudaSuccess &&
             cudaGetDeviceProperties(&properties, device) == cudaSuccess,
         "view copy device properties");
  auto const rows = static_cast<std::size_t>(properties.multiProcessorCount) *
                        properties.maxThreadsPerMultiProcessor + 3;
  std::vector<std::optional<std::string>> const pattern{
      "abcdefghijkl", "abcdefghijklm", std::nullopt, "", std::string{"a\0b", 3}};
  std::vector<std::optional<std::string>> values;
  Rows expected;
  for (std::size_t row = 0; row < rows; ++row) {
    auto const& value = pattern[row % pattern.size()];
    values.push_back(value);
    if (value) expected.emplace_back(std::in_place, value->begin(), value->end());
    else expected.emplace_back(std::nullopt);
  }
  Record record{{view_field("vz", values)}, true};
  auto* table = import_ok(context, record, {}, "view rows past device residency", true);
  expect(borrowed_rows(borrow_wide(table, 0), 0) == expected,
         "view grid-stride tail preserves every payload and NULL past device residency");
  cugeo_geometry_cudf_table_release(table);
}

void binary_view_invalid_spans(cugeo_geometry_cudf_context* context) {
  for (auto const* format : {"vu", "vz"}) {
    for (bool const cuda : {false, true}) {
      for (auto const& [word, value] : std::vector<std::pair<int, std::int32_t>>{
               {0, -1}, {8, -1}, {8, 2}, {12, -1}, {12, 4}, {12, INT32_MAX}, {0, 1000}}) {
        auto broken = view_field(format, {std::string{"a long binary value"}});
        std::memcpy(broken.buffers[1].data() + word, &value, 4);
        Record invalid{{broken}, cuda};
        expect(import_status(context, invalid, {}) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
               "malformed present view spans are invalid data, not a capability gap");
      }
    }
  }
}

// A shared 1 MB variadic source materializes 2.2 GB of present values;
// one NULL descriptor is arbitrary and the final value is empty. Compares
// every offset and every payload byte in bounded download chunks.
void view_offsets_past_int32(cugeo_geometry_cudf_context* context) {
  constexpr std::int32_t width = 1'000'000;
  constexpr std::int64_t values = 2200, rows = values + 2;
  constexpr auto payload = values * width;
  expect(payload > INT32_MAX, "the actual materialized view payload needs Int64 offsets");
  std::vector<std::uint8_t> records(rows * 16, 0), data(width, 'v');
  for (std::int64_t row = 0; row < values; ++row) {
    std::memcpy(records.data() + row * 16, &width, 4);
    std::memcpy(records.data() + row * 16 + 4, data.data(), 4);
  }
  std::memset(records.data() + values * 16, 0xff, 16);
  std::vector<std::uint8_t> validity((rows + 7) / 8, 0xff);
  validity[values / 8] &= static_cast<std::uint8_t>(~(1u << (values % 8)));
  for (auto const* format : {"vu", "vz"}) {
    for (bool const cuda : {false, true}) {
      Record record{{Field{format, "value", {}, true,
                       {validity, records, data, raw(std::vector<std::int64_t>{width})}, rows, 0, 1}}, cuda};
      auto* table = import_ok(context, record, {}, "views past Int32 payload");
      auto const view = borrow_wide(table, 0);
      expect(view.offset_width == 8 && view.chars_bytes == payload, "all view bytes materialize with Int64 offsets");
      auto const offsets = download<std::int64_t>(view.offsets, rows + 1, producer_stream(view));
      for (std::int64_t row = 0; row <= rows; ++row)
        expect(offsets[row] == std::min(row, values) * width, "every view row has its complete byte span");
      auto const mask = download<std::uint8_t>(view.validity.data, view.validity.byte_length, producer_stream(view));
      expect(((mask[values / 8] >> (values % 8)) & 1) == 0 &&
                 ((mask[(values + 1) / 8] >> ((values + 1) % 8)) & 1) != 0,
             "NULL and empty view rows stay distinct");
      constexpr std::int64_t chunk = 16 * kMiB;
      for (std::int64_t at = 0; at < payload; at += chunk) {
        auto const bytes = download<std::uint8_t>(view.chars + at,
                                                 std::min(chunk, payload - at), producer_stream(view));
        expect(std::all_of(bytes.begin(), bytes.end(), [](auto c) { return c == 'v'; }),
               "every materialized view payload byte equals its source");
      }
      cugeo_geometry_cudf_table_release(table);
    }
  }
  std::cout << "binary/string view payload: " << payload << " bytes per column, host and CUDA\n";
}

cugeo_geometry_cudf_table_info table_info(cugeo_geometry_cudf_table* table) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag, "table info");
  return info;
}

std::uint64_t used_device_bytes(cugeo_geometry_cudf_context* context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_context_get_device_memory(context, &info, &diag), diag, "device memory");
  return info.used_bytes;
}

#include "fixtures/native_geoarrow/coordinate-mirror.inc"

// api.h: COPY registration owns every published column; producer buffers may
// retire when it returns, including on failure. The mask's NULL ordinate and
// all coordinates outside this nested slice are deliberately unwritten.
void coordinate_borrow(cugeo_geometry_cudf_context* context) {
  auto const baseline = used_device_bytes(context);
  auto decode = [](std::string_view hex) {
    std::vector<std::uint8_t> result;
    auto digit = [](char ch) { return ch <= '9' ? ch - '0' : ch - 'a' + 10; };
    for (std::size_t i = 0; i < hex.size(); i += 2)
      result.push_back(static_cast<std::uint8_t>((digit(hex[i]) << 4) | digit(hex[i + 1])));
    return result;
  };
  std::uint16_t const mask = 0x0134;
  double const empty = std::numeric_limits<double>::quiet_NaN();
  for (auto const& model : mirror_points) {
    for (auto const displacement : {0u, 1u, 4u})
    for (auto const interleaved : {false, true})
    for (auto const invalid : {false, true}) {
      if (invalid && interleaved) continue;
      cudaStream_t stream{};
      cudaEvent_t ready{};
      expect(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
             "create the coordinate producer stream");
      expect(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess,
             "create the coordinate producer event");
      std::uint16_t* validity{};
      expect(cudaMalloc(reinterpret_cast<void**>(&validity), sizeof(mask)) == cudaSuccess, "allocate producer validity");
      expect(cudaMemcpyAsync(validity, &mask, sizeof(mask), cudaMemcpyHostToDevice, stream) ==
                 cudaSuccess, "produce the geometry validity");
      Node root;
      root.format = "+s";
      root.offset = 1;
      root.length = 4;
      root.buffers = {nullptr};
      auto* geometry = root.add(interleaved ? "+w:" + std::to_string(model.values.size()) : "+s", "geom");
      geometry->metadata = extension_metadata("geoarrow.point", nullptr);
      geometry->flags = ARROW_FLAG_NULLABLE;
      geometry->offset = 1;
      geometry->length = 7;
      geometry->null_count = -1;
      geometry->buffers = {validity};
      std::vector<void*> coordinates;
      auto const width = model.values.size();
      for (std::size_t child = 0; child < (interleaved ? 1 : width); ++child) {
        auto const count = interleaved ? 3 + 8 * width : 11;
        std::uint8_t* allocation{};
        expect(cudaMalloc(reinterpret_cast<void**>(&allocation), count * sizeof(double) + displacement) == cudaSuccess,
               "allocate producer coordinates");
        coordinates.push_back(allocation);
        auto* values = allocation + displacement;
        for (std::size_t axis = 0; axis < (interleaved ? width : 1); ++axis)
        for (auto row : {2u, 4u, 5u}) {
          auto const slot = interleaved ? 3 + row * width + axis : 3 + row;
          auto const* value = row == 4 ? &empty : &model.values[interleaved ? axis : child];
          expect(cudaMemcpyAsync(values + slot * sizeof(double), value, sizeof(double), cudaMemcpyHostToDevice,
                                 stream) == cudaSuccess, "produce only present coordinates");
        }
        auto* ordinate = geometry->add("g", interleaved ? model.axes : std::string(1, model.axes[child]));
        ordinate->offset = 3;
        ordinate->length = interleaved ? 8 * width : 8;
        ordinate->buffers = {invalid && child == 0 ? validity : nullptr, values};
        ordinate->null_count = invalid && child == 0 ? -1 : 0;
      }
      root.link();
      expect(cudaEventRecord(ready, stream) == cudaSuccess, "publish the producer event");
      ArrowDeviceArray batch{};
      batch.array = root.array;
      batch.device_type = ARROW_DEVICE_CUDA;
      batch.device_id = 0;
      batch.sync_event = &ready;
      auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
      access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT;
      access.producer_handle = reinterpret_cast<std::uintptr_t>(ready);
      auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_table_import_desc);
      descriptor.flags = CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY;
      descriptor.schema = &root.schema;
      descriptor.batch_count = 1;
      descriptor.batches = &batch;
      descriptor.batch_access = &access;
      descriptor.input_id = bytes("coordinates");
      descriptor.row_domain_name = bytes("coordinate-rows");
      Owner owner;
      descriptor.storage_owner = owner.value;
      cugeo_geometry_cudf_table* table{};
      auto diag = diagnostic();
      auto const status = cugeo_geometry_cudf_table_import_arrow(context, &descriptor, &table, &diag);
      if (invalid) {
        expect(status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH && table == nullptr,
               "a nested NULL ordinate refuses without publishing a table: status " +
                   std::to_string(status) + ": " + diag.message);
      } else {
        require(status, diag, "import the sliced coordinate window");
      }
      expect(cudaEventQuery(ready) == cudaSuccess, "registration observes producer completion");
      owner.drop();
      expect(owner.releases() == 1, "COPY registration releases its producer owner");
      for (auto* values : coordinates)
        expect(cudaFree(values) == cudaSuccess, "retire producer coordinates");
      expect(cudaFree(validity) == cudaSuccess, "retire producer validity");
      expect(cudaEventDestroy(ready) == cudaSuccess, "retire the producer event");
      expect(cudaStreamDestroy(stream) == cudaSuccess, "retire the producer stream");
      if (table != nullptr) {
        Rows const expected{decode(model.iso), std::nullopt, decode(model.empty), decode(model.iso)};
        expect(binary_rows(table) == expected,
               "owned output preserves pinned ordinates, NULL, typed EMPTY and duplicates");
        cugeo_geometry_cudf_table_release(table);
      }
      expect(used_device_bytes(context) == baseline,
             "success and failure retire all accounted import storage");
    }
  }
}

bool same(cugeo_geometry_cudf_identity a, cugeo_geometry_cudf_identity b) { return a.hi == b.hi && a.lo == b.lo; }

// api.h: cugeo_geometry_cudf_table_select_source_columns retains source storage; the
// cugeo_geometry_cudf_table_cuda_column_view pointers stay valid while its table is retained.
// cugeo_geometry_cudf_external_owner_create promises one callback after final release;
// cugeo_geometry_cudf_context_get_device_memory accounts live context allocations.
void source_selection_decimal128(cugeo_geometry_cudf_context* context) {
  __int128_t limit = 1;
  for (int digit = 0; digit < 38; ++digit) limit *= 10;
  --limit;
  std::vector<__int128_t> const values{limit, -limit, 42, 0, limit};
  Rows const expected{extended(limit, 16), extended(-limit, 16), std::nullopt,
                      extended(0, 16), extended(limit, 16)};
  std::vector<std::int64_t> const ids{9, 4, 7, 2, 9};
  for (auto const& [cuda, copy] :
       {std::pair{false, false}, std::pair{true, true}, std::pair{true, false}}) {
    auto const label = std::string{"Decimal128 selection"} +
                       (cuda ? (copy ? " CUDA copied" : " CUDA borrowed") : " host");
    auto const baseline = used_device_bytes(context);
    auto record = std::make_unique<Record>(
        std::vector<Field>{Field{"l", "id", {}, false, {{}, raw(ids)}, 5, 0, 0},
                           Field{"d:38,7", "price", {}, true,
                                 {{0b11011}, raw(values)}, 5, 0, 1}}, cuda);
    Owner owner;
    cugeo_geometry_cudf_table* table = nullptr;
    auto diag = diagnostic();
    require(import(context, *record, owner, {}, copy, &table, &diag), diag, label + ": import");
    auto const parent = borrow(table, 1);
    std::array<std::uint64_t, 2> const ordinals{1, 0};
    cugeo_geometry_cudf_table* selected = nullptr;
    diag = diagnostic();
    auto const all = every_row(table);
    require(cugeo_geometry_cudf_table_select_source_columns(table, ordinals.data(), ordinals.size(), &all,
                                               &selected, &diag), diag, label + ": select");
    auto const selected_view = borrow(selected, 0);
    expect(selected_view.values == parent.values &&
               selected_view.validity.data == parent.validity.data,
           label + ": selection retains source storage");
    cugeo_geometry_cudf_table_release(table);
    if (!cuda || copy) record.reset();
    auto const shape = table_info(selected);
    expect(shape.row_count == expected.size() && shape.column_count == ordinals.size(),
           label + ": selected shape");
    auto const info = column_info(selected, 0);
    expect(text(info.name) == "price" && info.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
               info.decimal_precision == 38 && info.decimal_scale == 7 && info.nullable == 1,
           label + ": selected type parameters");
    expect(selected_view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
               selected_view.decimal_precision == 38 && selected_view.decimal_scale == 7,
           label + ": borrowed type parameters");
    expect(borrowed_rows(borrow(selected, 0), sizeof(__int128_t)) == expected,
           label + ": complete ordered Decimal128 values and validity");
    Rows expected_ids;
    for (auto const id : ids) expected_ids.emplace_back(raw(std::vector<std::int64_t>{id}));
    expect(borrowed_rows(borrow(selected, 1), sizeof(std::int64_t)) == expected_ids,
           label + ": reordered ids");
    cugeo_geometry_cudf_table_release(selected);
    expect(owner.releases() == 1, label + ": final owner release");
    expect(used_device_bytes(context) == baseline, label + ": device bytes return to baseline");
  }
}

// The source rows cugeo_geometry_cudf_table_copy_source_rows_host reports for `table`;
// nullopt when the table has no row domain (CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH).
std::optional<std::vector<std::uint64_t>> source_rows(cugeo_geometry_cudf_table* table) {
  std::uint64_t count = 0;
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_table_copy_source_rows_host(table, nullptr, 0, &count, &diag);
  if (status == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH) return std::nullopt;
  expect(status == CUGEO_GEOMETRY_CUDF_SUCCESS || status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "source row count");
  std::vector<std::uint64_t> rows(count);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_copy_source_rows_host(table, rows.data(), count, &count, &diag), diag,
          "source rows");
  return rows;
}

std::vector<std::uint64_t> consecutive(std::uint64_t first, std::uint64_t count) {
  std::vector<std::uint64_t> out(count);
  for (std::uint64_t at = 0; at < count; ++at) out[at] = first + at;
  return out;
}

Rows slice(Rows const& rows, std::uint64_t first, std::uint64_t count) {
  return Rows(rows.begin() + static_cast<std::ptrdiff_t>(first),
              rows.begin() + static_cast<std::ptrdiff_t>(first + count));
}

cugeo_geometry_cudf_table* select_ok(cugeo_geometry_cudf_table* table, std::vector<std::uint64_t> const& ordinals,
                       cugeo_geometry_cudf_parquet_row_range const& rows, std::string const& label) {
  cugeo_geometry_cudf_table* selected = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_select_source_columns(table, ordinals.data(), ordinals.size(), &rows,
                                            &selected, &diag),
          diag, label);
  return selected;
}

cugeo_geometry_cudf_table* select_zero_rows(cugeo_geometry_cudf_table* table, std::vector<std::uint64_t> const& ordinals,
                              std::string const& label) {
  cugeo_geometry_cudf_table* selected = nullptr;
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_table_select_source_columns_zero_rows(table, ordinals.data(), ordinals.size(),
                                                      &selected, &diag),
          diag, label);
  return selected;
}

// Row ranges of registered tables (cugeo_geometry_cudf_table_select_source_columns, api.h)
// against the input rows sliced on the host: an Int64 column with NULL rows
// at a stride of 3, an Int32 column without NULL rows, an Int64 column of
// only NULL rows, a UTF-8 column and a declared WKB column with NULL and
// empty rows, registered from host batches, a borrowed CUDA batch and a
// copied one, with every text and WKB column published with Int32 offsets
// and, below LIBCUDF_LARGE_STRINGS_THRESHOLD, Int64 offsets. Each range of
// whole, empty, tail, nonzero-start and word-crossing rows holds exactly the
// input's rows, addresses the source's storage without a charge, and keeps or
// remaps the row domain as api.h states; the selections stay readable after
// the source table is released, and a borrowed producer is released once,
// with the last selection.
void ranged_selections(cugeo_geometry_cudf_context* context) {
  constexpr std::uint64_t kRows = 41;
  auto const bytes_of = [](auto value) {
    std::vector<std::uint8_t> out(sizeof(value));
    std::memcpy(out.data(), &value, sizeof(value));
    return out;
  };
  std::vector<ModelColumn> columns{{"l", "id", {}}, {"i", "count", {}}, {"l", "gone", {}},
                                   {"u", "name", {}}, {"Z", "geom", {}}};
  for (std::uint64_t row = 0; row < kRows; ++row) {
    auto const r = static_cast<std::int64_t>(row);
    columns[0].rows.push_back(row % 3 == 1 ? std::nullopt
                                           : Rows::value_type{bytes_of((r * r - 50) * 1'000'003)});
    columns[1].rows.push_back(bytes_of(static_cast<std::int32_t>(r * 7 - 100)));
    columns[2].rows.push_back(std::nullopt);
    auto const name = "row-" + std::to_string(row);
    columns[3].rows.push_back(row % 4 == 3   ? std::nullopt
                              : row % 5 == 0 ? Rows::value_type{std::vector<std::uint8_t>{}}
                                             : Rows::value_type{std::vector<std::uint8_t>(
                                                   name.begin(), name.end())});
    columns[4].rows.push_back(row % 6 == 4 ? std::nullopt
                                           : Rows::value_type{point(static_cast<double>(r),
                                                                    -0.5 * static_cast<double>(r))});
  }
  std::vector<Field> fields;
  for (auto const& column : columns) fields.push_back(model_field(column));
  std::vector<std::uint64_t> const ordinals{4, 0, 2, 3, 1};
  std::vector<std::size_t> const widths{8, 4, 8, 0, 0};
  std::vector<std::pair<std::uint64_t, std::uint64_t>> const ranges{
      {0, kRows}, {0, 0}, {kRows, 0}, {kRows - 6, 6}, {13, 22}, {31, 3}, {1, 1}};
  for (auto const wide : {false, true}) {
    if (wide)
      expect(::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", "8", 1) == 0,
             "set the large-strings threshold");
    for (auto const& [cuda, copy] :
         {std::pair{true, false}, std::pair{true, true}, std::pair{false, false}}) {
      auto const label = std::string{cuda ? copy ? "copied CUDA" : "borrowed CUDA" : "host"} +
                         (wide ? " batch, Int64 offsets" : " batch, Int32 offsets");
      Record record{fields, cuda};
      Owner owner;
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      require(import(context, record, owner, {{"geom", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB}}, copy, &table,
                     &diag),
              diag, "register " + label);
      auto const borrowed = cuda && !copy;
      expect(owner.releases() == (borrowed ? 0 : 1), label + ": the registration's owner");
      auto const parent = table_info(table);
      std::vector<cugeo_geometry_cudf_table_cuda_column_view> parent_views;
      for (std::uint64_t ordinal = 0; ordinal < columns.size(); ++ordinal)
        parent_views.push_back(borrow_wide(table, ordinal));
      auto const used = used_device_bytes(context);
      std::vector<cugeo_geometry_cudf_table*> selections;
      for (auto const& [first, count] : ranges)
        selections.push_back(select_ok(table, ordinals, row_range(first, count),
                                       label + ": select " + std::to_string(first) + "+" +
                                           std::to_string(count)));
      expect(used_device_bytes(context) == used,
             label + ": selections charge no device storage of their own");
      auto* nested = select_ok(selections[4], {0, 1}, row_range(5, 10), label + ": nested");
      cugeo_geometry_cudf_table_release(table);
      expect(owner.releases() == (borrowed ? 0 : 1),
             label + ": selections retain the source's storage");
      for (std::size_t at = 0; at < ranges.size(); ++at) {
        auto const [first, count] = ranges[at];
        auto* selected = selections[at];
        auto const case_label =
            label + ", rows " + std::to_string(first) + "+" + std::to_string(count);
        auto const info = table_info(selected);
        expect(info.row_count == count && info.column_count == ordinals.size(),
               case_label + ": the selection's rows and columns");
        expect(info.owned_device_bytes == 0, case_label + ": the source's storage is not copied");
        auto const whole = count == kRows;
        auto const kept = same(info.table_version, parent.table_version) &&
                          same(info.table_owner, parent.table_owner) &&
                          same(info.row_domain_version, parent.row_domain_version) &&
                          same(info.row_domain_owner, parent.row_domain_owner);
        auto const fresh = !same(info.table_version, parent.table_version) &&
                           !same(info.table_owner, parent.table_owner) &&
                           !same(info.row_domain_version, parent.row_domain_version) &&
                           !same(info.row_domain_owner, parent.row_domain_owner);
        expect(whole ? kept : fresh,
               case_label + (whole ? ": every row keeps the identities"
                                   : ": a range of fewer rows has fresh identities"));
        auto const domain = source_rows(selected);
        expect(whole ? !domain.has_value() : domain == consecutive(first, count),
               case_label + (whole ? ": every row keeps the source's row domain"
                                   : ": each row maps to its source table row"));
        for (std::size_t column = 0; column < ordinals.size(); ++column) {
          auto const ordinal = ordinals[column];
          auto const width = widths[ordinal];
          auto const view = borrow_wide(selected, column);
          auto const column_label = case_label + ", " + columns[ordinal].name;
          expect(borrowed_rows(view, width) == slice(columns[ordinal].rows, first, count),
                 column_label + ": the selected rows of the input");
          expect(view.validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID ||
                     (view.validity.data == nullptr && view.validity.byte_length == 0 &&
                      view.validity.bit_offset == 0),
                 column_label + ": an all-valid view carries no bitmap state");
          auto const& source = parent_views[ordinal];
          if (width == 0) {
            expect(view.offset_width == (wide ? 8u : 4u),
                   column_label + ": the source's offset width");
            expect(view.chars == source.chars, column_label + ": the source's chars");
          } else if (count != 0) {
            expect(view.values == static_cast<std::uint8_t const*>(source.values) + first * width,
                   column_label + ": the source's values from the first row");
          }
        }
      }
      auto const nested_info = table_info(nested);
      expect(nested_info.row_count == 10 &&
                 !same(nested_info.row_domain_version, table_info(selections[4]).row_domain_version),
             label + ": a range of a range has its own row domain");
      expect(source_rows(nested) == consecutive(18, 10),
             label + ": a range of a range maps to the first source's rows");
      expect(borrowed_rows(borrow_wide(nested, 0), 0) == slice(columns[4].rows, 18, 10) &&
                 borrowed_rows(borrow_wide(nested, 1), 8) == slice(columns[0].rows, 18, 10),
             label + ": a range of a range holds the first source's rows");
      cugeo_geometry_cudf_table_release(nested);
      for (auto* selected : selections) cugeo_geometry_cudf_table_release(selected);
      expect(owner.releases() == 1, label + ": the owner is released once, with the last table");
    }
    if (wide)
      expect(::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD") == 0,
             "unset the large-strings threshold");
    expect(cudaDeviceSynchronize() == cudaSuccess, "frees complete");
  }
}

// Row ranges outside a source table, overflowing ones included, and malformed
// range records fail by status (api.h) and publish no table.
void ranged_selection_refusals(cugeo_geometry_cudf_context* context) {
  std::vector<std::int64_t> const values{1, 2, 3, 4};
  Record record{{Field{"l", "id", {}, false, {{}, raw(values)}, 4, 0, 0}}, false};
  auto* table = import_ok(context, record, {}, "four rows");
  std::uint64_t const ordinal = 0;
  auto const status = [&](cugeo_geometry_cudf_parquet_row_range const* rows) {
    auto* selected = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{8});
    auto diag = diagnostic();
    auto const result =
        cugeo_geometry_cudf_table_select_source_columns(table, &ordinal, 1, rows, &selected, &diag);
    expect(selected == nullptr, "a refused selection publishes no table");
    return result;
  };
  auto const max = std::numeric_limits<std::uint64_t>::max();
  std::vector<std::pair<std::uint64_t, std::uint64_t>> const outside{
      {5, 0}, {1, 4}, {4, 1}, {max, 2}, {2, max}, {max, max}};
  for (auto const& [first, count] : outside) {
    auto const rows = row_range(first, count);
    expect(status(&rows) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
           "rows " + std::to_string(first) + "+" + std::to_string(count) +
               " outside the source table");
  }
  expect(status(nullptr) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "a null row range");
  auto rows = row_range(0, 4);
  rows.struct_size -= 1;
  expect(status(&rows) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "a row range of another size");
  rows = row_range(0, 4);
  rows.struct_size += 1;
  expect(status(&rows) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "a row range of another size");
  rows = row_range(0, 4);
  rows.reserved[3] = 1;
  expect(status(&rows) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "a row range with a reserved word set");
  cugeo_geometry_cudf_table_release(table);
}

// A planar XY native GeoArrow column kept decoded: a selection of a row range
// exports exactly those rows' ISO WKB (api.h), NULL rows
// included, against the input points' WKB sliced on the host.
void ranged_decoded_selections(cugeo_geometry_cudf_context* context) {
  constexpr std::uint64_t kRows = 37;
  std::vector<std::optional<std::vector<double>>> points;
  Rows expected;
  for (std::uint64_t row = 0; row < kRows; ++row) {
    if (row % 5 == 3) {
      points.emplace_back(std::nullopt);
      expected.emplace_back(std::nullopt);
      continue;
    }
    std::vector<double> const xy{0.5 * static_cast<double>(row), -static_cast<double>(row)};
    points.emplace_back(xy);
    expected.emplace_back(point_wkb(xy));
  }
  PointTree const tree{points, 2};
  auto* table = import_trees(context, {&tree.root}, "XY points");
  expect(kept_geometry(table, 0).held, "an XY point column is kept decoded");
  std::vector<std::pair<std::uint64_t, std::uint64_t>> const ranges{
      {0, kRows}, {0, 0}, {kRows, 0}, {kRows - 7, 7}, {9, 17}};
  for (auto const& [first, count] : ranges) {
    auto const label = "decoded points, rows " + std::to_string(first) + "+" +
                       std::to_string(count);
    auto* selected = select_ok(table, {0}, row_range(first, count), label);
    auto const view = borrow_wide(selected, 0);
    expect(view.offset_width == 4, label + ": ISO WKB with Int32 offsets");
    expect(borrowed_rows(view, 0) == slice(expected, first, count),
           label + ": the selected rows' WKB");
    cugeo_geometry_cudf_table_release(selected);
  }
  cugeo_geometry_cudf_table_release(table);
}

// The non-NULL Int64 columns of the `rows`-row result of program `b` over
// `table`, bound as input "arrow" to its Read `read` (a relation ID).
std::vector<std::vector<std::int64_t>> int64_result(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_table* table,
    cugeo::geometry::cudf::test::stage_builder::StageProgramBuilder& b, std::uint64_t read,
    std::size_t columns, std::uint64_t rows, std::string const& label) {
  auto build = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &build, &diag), diag, "build identity");
  b.set_backend_digest(build.complete_backend_digest);
  cugeo_geometry_cudf_program* program = nullptr;
  diag = diagnostic();
  require(cugeo_geometry_cudf_program_compile_records(context, &b.finish(), &program, &diag), diag,
          label + ": compile");
  auto program_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_program_get_info(program, &program_info, &diag), diag, label + ": program info");
  auto context_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
  diag = diagnostic();
  require(cugeo_geometry_cudf_context_get_info(context, &context_info, &diag), diag, label + ": context info");
  auto const info = table_info(table);
  auto input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
  input.read_id = read;
  input.input_id = bytes("arrow");
  input.table = table;
  input.table_version = info.table_version;
  input.table_owner = info.table_owner;
  std::array<std::uint64_t, 4> const ceilings{
      context_info.input_device_bytes, context_info.spatial_device_bytes,
      context_info.relational_device_bytes, context_info.export_device_bytes};
  std::array<cugeo_geometry_cudf_memory_envelope, 4> envelopes{};
  for (std::size_t i = 0; i < envelopes.size(); ++i) {
    envelopes[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_memory_envelope);
    envelopes[i].domain = static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + i);
    envelopes[i].bytes = ceilings[i];
  }
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
  desc.input_count = 1;
  desc.inputs = &input;
  desc.envelope_count = envelopes.size();
  desc.envelopes = envelopes.data();
  desc.expected_program_identity = program_info.program_identity;
  desc.result_version = {1, 2};
  desc.result_owner = {3, 4};
  desc.result_row_domain_version = {5, 6};
  desc.result_row_domain_owner = {7, 8};

  desc.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
  desc.result_contract.result_contract = program_info.result_contract_digest;
  desc.result_contract.physical_program_seal = program_info.physical_program_seal;
  cugeo_geometry_cudf_result* result = nullptr;
  diag = diagnostic();
  require(cugeo_geometry_cudf_execute(context, program, &desc, &result, &diag), diag, label + ": execute");
  std::vector<cugeo_geometry_cudf_host_column_layout> layouts(columns);
  for (auto& column : layouts) column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_column_layout);
  auto layout = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_table_layout);
  layout.column_count = layouts.size();
  layout.columns = layouts.data();
  diag = diagnostic();
  require(cugeo_geometry_cudf_result_get_host_layout(result, &layout, &diag), diag, label + ": host layout");
  expect(layout.row_count == rows, label + ": the result rows");
  std::vector<std::vector<std::int64_t>> cells(columns);
  std::vector<cugeo_geometry_cudf_mutable_host_column_desc> outputs(columns);
  for (std::size_t i = 0; i < columns; ++i) {
    auto const& required = layouts[i];
    expect(required.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && required.nullable == 0 &&
               required.values_bytes == rows * sizeof(std::int64_t),
           label + ": a non-NULL Int64 column");
    cells[i].resize(rows);
    auto& output = outputs[i];
    output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_column_desc);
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
    output.values = cells[i].empty() ? nullptr : cells[i].data();
    output.values_bytes = cells[i].size() * sizeof(std::int64_t);
  }
  auto host = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_table_desc);
  host.shape = layout.shape;
  host.row_count = layout.row_count;
  host.column_count = outputs.size();
  host.columns = outputs.data();
  diag = diagnostic();
  require(cugeo_geometry_cudf_result_to_host(result, &host, &diag), diag, label + ": to host");
  cugeo_geometry_cudf_result_release(result);
  cugeo_geometry_cudf_program_release(program);
  return cells;
}

// Over every row of `table`, whose first column n is a nullable Int64:
// count(*), count(n), and count(n) OVER () on each row, as PostgreSQL computes
// them.
struct Counts final {
  std::int64_t rows{};
  std::int64_t valid{};
  std::vector<std::int64_t> window_valid;
  bool operator==(Counts const&) const = default;
};

Counts aggregate_counts(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_table* table, std::uint64_t rows,
                        std::string const& label) {
  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  sb::StageProgramBuilder aggregates;
  auto const read = aggregates.read("arrow", "arrow-rows", {{1, "n", sb::int64(true)}});
  aggregates.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  aggregates.result(aggregates.aggregate(
      read, {},
      {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
       {sb::AggKind::COUNT_VALID, aggregates.field_in(read, 1), sb::int64(false)}},
      {{10, "rows", sb::int64(false)}, {11, "valid", sb::int64(false)}}));
  auto const counts = int64_result(context, table, aggregates, read, 2, 1, label + ": aggregates");

  sb::StageProgramBuilder windowed;
  auto const all = windowed.read("arrow", "arrow-rows", {{1, "n", sb::int64(true)}});
  windowed.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_WINDOW, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const counted = windowed.window(
      all, {}, {},
      {{CUGEO_GEOMETRY_CUDF_WINDOW_COUNT_VALID, {windowed.field_in(all, 1)}, {12, "c", sb::int64(false)}}});
  windowed.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  windowed.result(windowed.project(counted, {windowed.field_in(counted, 12)},
                                   {{13, "c", sb::int64(false)}}));
  auto window = int64_result(context, table, windowed, all, 1, rows, label + ": window");
  return {counts[0][0], counts[1][0], std::move(window[0])};
}

// Stage programs over row ranges of a registered nullable Int64 column (NULL
// at every fifth row from row 2 and at rows 32 through 39, values in every
// slot) count and window-count exactly the input's rows of each
// range: whole, empty, one NULL row, one valid row, only NULL rows, a
// word-crossing range and a tail, registered from a host batch and a CUDA
// one.
void ranged_selection_aggregates() {
  constexpr std::int64_t kRows = 70;
  Context context{64 * kMiB, 1'000'000, 16 * kMiB, nullptr, 64 * kMiB, 16 * kMiB};
  std::vector<std::int64_t> values;
  std::vector<bool> nulls;
  std::vector<std::uint8_t> validity((kRows + 7) / 8, 0);
  std::int64_t null_count = 0;
  for (std::int64_t row = 0; row < kRows; ++row) {
    values.push_back(row * 3 + 1);
    nulls.push_back(row % 5 == 2 || (row >= 32 && row < 40));
    if (nulls.back())
      ++null_count;
    else
      validity[static_cast<std::size_t>(row / 8)] |= static_cast<std::uint8_t>(1u << (row % 8));
  }
  auto const model = [&](std::int64_t first, std::int64_t count) {
    Counts out{count, 0, {}};
    for (auto row = first; row < first + count; ++row)
      if (!nulls[static_cast<std::size_t>(row)]) ++out.valid;
    out.window_valid.assign(static_cast<std::size_t>(count), out.valid);
    return out;
  };
  std::vector<std::pair<std::int64_t, std::int64_t>> const ranges{
      {0, kRows}, {7, 0}, {2, 1}, {3, 1}, {32, 8}, {30, 12}, {41, kRows - 41}};
  for (auto const cuda : {false, true}) {
    auto const label = std::string{cuda ? "CUDA" : "host"} + " batch";
    Record record{{Field{"l", "n", {}, true, {validity, raw(values)}, kRows, 0, null_count}},
                  cuda};
    record.set_rows(kRows);
    auto* table = import_ok(context.value, record, {}, "a nullable Int64 column, " + label);
    for (auto const& [first, count] : ranges) {
      auto const case_label =
          label + ", rows " + std::to_string(first) + "+" + std::to_string(count);
      auto* selected = select_ok(table, {0},
                                 row_range(static_cast<std::uint64_t>(first),
                                           static_cast<std::uint64_t>(count)),
                                 case_label);
      expect(aggregate_counts(context.value, selected, static_cast<std::uint64_t>(count),
                              case_label) == model(first, count),
             case_label + ": count(*), count(n) and count(n) OVER () of the input");
      cugeo_geometry_cudf_table_release(selected);
    }
    cugeo_geometry_cudf_table_release(table);
  }
}
// The borrowed column `ordinal` of a zero-row selection holds no rows: a
// text or binary column addresses one zero Int32 offset and no chars, a
// fixed-width column no values.
void expect_no_rows(cugeo_geometry_cudf_table* table, std::uint64_t ordinal, bool variable,
                    std::string const& label) {
  auto const view = borrow(table, ordinal);
  expect(view.row_count == 0 && view.values_bytes == 0 && view.chars_bytes == 0,
         label + " borrows no rows");
  if (!variable) return;
  expect(view.offset_width == 4 && view.offsets != nullptr &&
             view.offsets_bytes == sizeof(std::int32_t),
         label + " addresses one Int32 offset");
  expect(download<std::int32_t>(view.offsets, 1, producer_stream(view)) ==
             std::vector<std::int32_t>{0},
         label + "'s one offset is zero");
}

// cugeo_geometry_cudf_table_select_source_columns_zero_rows selects the columns the
// selection of the same ordinals does, with field IDs 1..count, the
// source's column facts and declared geometry, of zero rows under fresh
// table, row-domain and column identities, and refuses what that selection
// refuses with the same status: an ordinal out of range or repeated, an
// opaque column; both select a DECIMAL128 column. It retains nothing of a
// borrowed source: the producer's owner is released with the source while
// the selection lives on. A column kept decoded is selected as zero rows of
// Binary without its export: the selection's input envelope storage is one
// 4-byte offset per text, binary or decoded column whatever the source's
// rows, where the full selection's export grows with them.
void zero_row_selection(cugeo_geometry_cudf_context* context) {
  std::vector<std::int64_t> const ids{7, 8, -9, 7};
  std::vector<float> const floats{1, 2, 3, 1};
  std::vector<std::uint8_t> decimals;
  for (auto const value :
       {__int128_t{1} << 68, __int128_t{-5}, __int128_t{0}, __int128_t{1} << 68}) {
    auto const bytes = extended(value, 16);
    decimals.insert(decimals.end(), bytes.begin(), bytes.end());
  }
  Record record{{Field{"l", "id", {}, true, {{0b1101}, raw(ids)}, 4, 0, 1},
                 Field{"u", "name", {}, true, {{}, raw(std::vector<std::int32_t>{0, 1, 3, 3, 4}),
                                               {'a', 'b', 'c', 'a'}}, 4, 0, 0},
                 binary_field("g", {point(1, 2), std::nullopt, point(3, 4), point(1, 2)}),
                 Field{"f", "opaque", {}, false, {{}, raw(floats)}, 4, 0, 0},
                 Field{"d:38,2", "price", {}, false, {{}, decimals}, 4, 0, 0},
                 binary_field("payload", {std::vector<std::uint8_t>{'a'}, std::nullopt,
                                           std::vector<std::uint8_t>{},
                                           std::vector<std::uint8_t>{'a'}})},
                true};
  Owner owner;
  cugeo_geometry_cudf_table* table = nullptr;
  auto diag = diagnostic();
  require(import(context, record, owner, {{"g", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB}}, false, &table, &diag),
          diag, "borrowed CUDA columns");
  auto const parent = table_info(table);
  std::vector<std::uint64_t> const ordinals{2, 0, 1, 4};
  auto* first = select_zero_rows(table, ordinals, "a zero-row selection");
  auto* second = select_zero_rows(table, ordinals, "a second zero-row selection");
  auto const info = table_info(first);
  auto const again = table_info(second);
  expect(info.row_count == 0 && info.column_count == 4, "a zero-row selection of four columns");
  expect(info.owned_device_bytes == 2 * sizeof(std::int32_t),
         "a zero-row selection owns one offset per text or binary column");
  for (auto const& [mine, theirs] :
       {std::pair{info.table_version, parent.table_version},
        std::pair{info.table_owner, parent.table_owner},
        std::pair{info.row_domain_version, parent.row_domain_version},
        std::pair{info.row_domain_owner, parent.row_domain_owner}})
    expect((mine.hi | mine.lo) != 0 && !same(mine, theirs),
           "a zero-row selection has fresh nonzero identities");
  expect(!same(info.table_version, again.table_version) &&
             !same(info.row_domain_version, again.row_domain_version),
         "each zero-row selection has its own identities");
  for (std::uint64_t at = 0; at < ordinals.size(); ++at) {
    auto const label = "selected column " + std::to_string(at);
    auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_column_info);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_column_info(first, at, &column, &diag), diag, label);
    expect(column.field_id == at + 1, label + " has field ID " + std::to_string(at + 1));
    auto const mine = column_info(first, at);
    auto const theirs = column_info(table, ordinals[at]);
    expect(text(mine.name) == text(theirs.name) && mine.source_type == theirs.source_type &&
               mine.logical_type == theirs.logical_type && mine.nullable == theirs.nullable &&
               std::memcmp(&mine.type_digest, &theirs.type_digest, sizeof(mine.type_digest)) ==
                   0 &&
               mine.is_geometry == theirs.is_geometry &&
               text(mine.geometry_encoding) == text(theirs.geometry_encoding) &&
               mine.geometry_axes == theirs.geometry_axes,
           label + " has its source column's facts");
    expect_no_rows(first, at, ordinals[at] == 2 || ordinals[at] == 1, label);
  }
  expect(column_info(first, 3).logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
             column_info(first, 3).decimal_precision == 38 &&
             column_info(first, 3).decimal_scale == 2,
         "the DECIMAL128 column keeps its precision and scale");
  expect(column_info(first, 0).is_geometry == 1 &&
             text(column_info(first, 0).geometry_encoding) == "WKB",
         "the declared WKB column stays declared");
  cugeo_geometry_cudf_table_release(second);
  cugeo_geometry_cudf_table_release(first);

  std::array<std::uint64_t, 5> const represented{0, 1, 2, 4, 5};
  std::array<std::size_t, 5> const widths{8, 0, 0, 16, 0};
  std::array<Rows, 5> expected;
  for (auto const id : ids) expected[0].emplace_back(raw(std::vector<std::int64_t>{id}));
  expected[0][1] = std::nullopt;
  expected[1] = {std::vector<std::uint8_t>{'a'}, std::vector<std::uint8_t>{'b', 'c'},
                 std::vector<std::uint8_t>{}, std::vector<std::uint8_t>{'a'}};
  expected[2] = {point(1, 2), std::nullopt, point(3, 4), point(1, 2)};
  for (auto const value :
       {__int128_t{1} << 68, __int128_t{-5}, __int128_t{0}, __int128_t{1} << 68})
    expected[3].emplace_back(extended(value, 16));
  expected[4] = {std::vector<std::uint8_t>{'a'}, std::nullopt,
                 std::vector<std::uint8_t>{}, std::vector<std::uint8_t>{'a'}};
  std::array<cugeo_geometry_cudf_table_cuda_column_view, 5> storage;
  for (std::size_t at = 0; at < represented.size(); ++at)
    storage[at] = borrow(table, represented[at]);
  // api.h: borrowed view pointers stay valid while the caller retains the table.
  auto const check_parent = [&] {
    for (std::size_t at = 0; at < represented.size(); ++at) {
      auto const view = borrow(table, represented[at]);
      auto const& before = storage[at];
      expect(view.values == before.values && view.offsets == before.offsets &&
                 view.chars == before.chars && view.validity.data == before.validity.data,
             "a refused selection preserves parent storage");
      expect(borrowed_rows(view, widths[at]) == expected[at],
             "a refused selection preserves complete ordered parent values and validity");
    }
  };
  check_parent();
  // api.h: handle-producing calls clear a supplied output before validation.
  auto const check_refusal = [&](std::vector<std::uint64_t> const& columns,
                                 cugeo_geometry_cudf_status status, std::string const& label) {
    for (auto const zero : {false, true}) {
      auto* selected = table;
      auto diag = diagnostic();
      auto const every = every_row(table);
      auto const result = zero ? cugeo_geometry_cudf_table_select_source_columns_zero_rows(
                                     table, columns.data(), columns.size(), &selected, &diag)
                               : cugeo_geometry_cudf_table_select_source_columns(
                                     table, columns.data(), columns.size(), &every, &selected, &diag);
      auto const path = std::string{zero ? "zero-row selection: " : "full selection: "} + label;
      expect(result == status, path + ": status");
      expect(selected == nullptr, path + ": null output");
      check_parent();
    }
  };
  check_refusal({6}, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "an ordinal out of range");
  check_refusal({0, 1, 0}, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "a repeated ordinal");
  check_refusal({0, 3}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "an Arrow-unrepresented Float32 column");
  std::uint64_t const decimal = 4;
  cugeo_geometry_cudf_table* priced = nullptr;
  diag = diagnostic();
  auto const every = every_row(table);
  require(cugeo_geometry_cudf_table_select_source_columns(table, &decimal, 1, &every, &priced, &diag), diag,
          "the selection of a DECIMAL128 column");
  expect(borrow(priced, 0).values_bytes == ids.size() * sizeof(__int128_t),
         "the selection borrows the DECIMAL128 values");
  expect(borrowed_rows(borrow(priced, 0), 16) == expected[3],
         "the full selection keeps the input Decimal128 values");
  auto const price = column_info(priced, 0);
  expect(price.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && price.decimal_precision == 38 &&
             price.decimal_scale == 2,
         "the full selection keeps the Decimal128 precision and scale");
  cugeo_geometry_cudf_table_release(priced);

  auto* survivor = select_zero_rows(table, ordinals, "a zero-row selection outliving its source");
  owner.drop();
  cugeo_geometry_cudf_table_release(table);
  expect(owner.releases() == 1,
         "the producer is released with the source, not with the zero-row selection");
  auto const kept = table_info(survivor);
  expect(kept.row_count == 0 && kept.column_count == ordinals.size(),
         "the zero-row selection outlives its source");
  for (std::uint64_t at = 0; at < ordinals.size(); ++at) {
    auto const label = "selected column " + std::to_string(at) + " after the source";
    expect(column_info(survivor, at).name.size != 0, label + " has its name");
    expect_no_rows(survivor, at, ordinals[at] == 2 || ordinals[at] == 1, label);
  }
  cugeo_geometry_cudf_table_release(survivor);
  expect(owner.releases() == 1, "the producer is released once");

  for (std::size_t const points : {std::size_t{3}, std::size_t{100'000}}) {
    auto const label = std::to_string(points) + " decoded points";
    std::vector<std::optional<std::vector<double>>> rows;
    for (std::size_t row = 0; row < points; ++row)
      rows.emplace_back(std::vector<double>{static_cast<double>(row), 1});
    PointTree const tree{rows, 2};
    table = import_trees(context, {&tree.root}, label);
    expect(kept_geometry(table, 0).held, label + " are kept decoded");
    std::uint64_t const ordinal = 0;
    cugeo_geometry_cudf_table* exported = nullptr;
    auto diag = diagnostic();
    auto const every = every_row(table);
    require(cugeo_geometry_cudf_table_select_source_columns(table, &ordinal, 1, &every, &exported, &diag), diag,
            label);
    expect(owned_device_bytes(exported) >= points * 21,
           "the selection of " + label + " owns their export");
    cugeo_geometry_cudf_table_release(exported);
    auto* none = select_zero_rows(table, {0}, label);
    expect(owned_device_bytes(none) == sizeof(std::int32_t),
           "the zero-row selection of " + label + " owns one offset");
    auto const column = column_info(none, 0);
    expect(column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY && column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BINARY &&
               column.geometry_axes == CUGEO_GEOMETRY_CUDF_AXES_XY,
           "the zero-row selection of " + label + " is Binary");
    expect_no_rows(none, 0, true, "the zero-row selection of " + label);
    cugeo_geometry_cudf_table_release(none);
    expect(owned_device_bytes(table) == 0 && kept_geometry(table, 0).held,
           label + " stay kept, charging nothing");
    cugeo_geometry_cudf_table_release(table);
  }
}

// The zero-row selection waits on no stream. With the context's execution
// stream held, the selection of an Int64 column, of no column, and of a text
// and an Int64 column each returns while the stream is still held. The text
// column's one zero offset is ordered on that stream, which its borrowed view
// names as producer: a read queued there behind the hold reads 0 once the
// hold opens.
void zero_row_selection_stream_order(cugeo_geometry_cudf_context* context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_context_get_info(context, &info, &diag), diag, "context info");
  auto const stream = reinterpret_cast<cudaStream_t>(info.execution_stream);
  std::vector<std::int64_t> const ids{7, 8, 9};
  Record record{{Field{"l", "id", {}, false, {{}, raw(ids)}, 3, 0, 0},
                 Field{"u", "name", {}, true, {{}, raw(std::vector<std::int32_t>{0, 1, 3, 3}),
                                               {'a', 'b', 'c'}}, 3, 0, 0}},
                true};
  auto* table = import_ok(context, record, {}, "an Int64 and a text column");
  std::int32_t* offset = nullptr;
  expect(cudaMallocHost(reinterpret_cast<void**>(&offset), sizeof(std::int32_t)) == cudaSuccess,
         "pinned host memory for one offset");
  struct Case final {
    std::vector<std::uint64_t> ordinals;
    std::string label;
  };
  for (auto const& selection : {Case{{0}, "an Int64 column"}, Case{{}, "no column"},
                                Case{{1, 0}, "a text and an Int64 column"}}) {
    cugeo::geometry::cuda::test_support::StreamGate gate{stream};
    expect(gate.wait_entered(), "the execution stream reaches the hold");
    auto* selected = select_zero_rows(table, selection.ordinals, selection.label);
    expect(gate.held() && !gate.expired(),
           "the zero-row selection of " + selection.label +
               " returns while the execution stream is held");
    auto const text = selection.ordinals.size() == 2;
    if (text) {
      auto const view = borrow(selected, 0);
      expect(reinterpret_cast<cudaStream_t>(view.cuda.producer_handle) == stream,
             "the text column's view names the execution stream");
      *offset = -1;
      expect(cudaMemcpyAsync(offset, view.offsets, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                             stream) == cudaSuccess,
             "queue a read of the text column's offset behind the hold");
    }
    gate.open();
    expect(cudaStreamSynchronize(stream) == cudaSuccess, "the execution stream completes");
    if (text) expect(*offset == 0, "the read ordered after the selection reads its zero offset");
    cugeo_geometry_cudf_table_release(selected);
  }
  expect(cudaFreeHost(offset) == cudaSuccess, "free the pinned offset");
  cugeo_geometry_cudf_table_release(table);
}

// Complete input rows, including duplicate rows, NULL text/geometry, empty
// text and POINT EMPTY; model_field and borrowed_rows implement Arrow storage.
std::vector<ModelColumn> publication_columns() {
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  return {{"l", "id", {raw(std::vector<std::int64_t>{7}), raw(std::vector<std::int64_t>{8}),
                        raw(std::vector<std::int64_t>{7}), raw(std::vector<std::int64_t>{9})}},
          {"u", "name", {std::vector<std::uint8_t>{'a', 'b'}, std::nullopt,
                         std::vector<std::uint8_t>{'a', 'b'}, std::vector<std::uint8_t>{}}},
          {"z", "geom", {point(1, 2), std::nullopt, point(1, 2), point(nan, nan)}}};
}

void check_publication_rows(cugeo_geometry_cudf_table* table, std::vector<ModelColumn> const& columns,
                            std::vector<std::uint64_t> const& ordinals,
                            cugeo_geometry_cudf_parquet_row_range const& rows) {
  auto const info = table_info(table);
  expect(info.row_count == rows.row_count && info.column_count == ordinals.size(),
         "publication row and column counts");
  for (std::size_t at = 0; at < ordinals.size(); ++at) {
    auto const& column = columns[ordinals[at]];
    auto const view = borrow_wide(table, at);
    expect(text(view.name) == column.name, "publication column order");
    expect(borrowed_rows(view, column.format == "l" ? 8 : 0) ==
               slice(column.rows, rows.first_row, rows.row_count),
           "complete ordered publication rows with duplicate, NULL and EMPTY values");
  }
}

// api.h: failed selection publishes nothing, preserves parent values and
// charges, and a successful selection retains its source storage.
void selection_publication_failures() {
  auto const columns = publication_columns();
  std::vector<Field> fields;
  for (auto const& column : columns) fields.push_back(model_field(column));
  std::vector<std::uint64_t> const ordinals{2, 1, 0}, parent_ordinals{0, 1, 2};
  for (auto const pop : {failing_pop, mismatched_pop}) {
    FailingPopContext context{pop};
    auto const baseline = used_device_bytes(context.value);
    for (int mode = 0; mode < 3; ++mode) {
      Record record{fields, true};
      Owner owner;
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      require(import(context.value, record, owner, {{"geom", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB}},
                     false, &table, &diag), diag, "publication parent");
      auto every = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
      every.row_count = columns.front().rows.size();
      auto rows = every;
      if (mode == 1) {
        rows.first_row = 1;
        rows.row_count = 3;
      }
      if (mode == 2) rows.row_count = 0;
      auto const used = used_device_bytes(context.value);
      auto const label = std::string{mode == 2 ? "the zero-row selection"
                                     : mode == 1 ? "the ranged selection" : "the selection"};
      cugeo_geometry_cudf_table* selected = nullptr;
      auto select = [&] {
        diag = diagnostic();
        return mode == 2 ? cugeo_geometry_cudf_table_select_source_columns_zero_rows(
                               table, ordinals.data(), ordinals.size(), &selected, &diag)
                         : cugeo_geometry_cudf_table_select_source_columns(table, ordinals.data(),
                               ordinals.size(), &rows, &selected, &diag);
      };
      publication_failures(context, label, expect, [&] {
        auto const status = select();
        expect(diag.status == status, label + " diagnostic status");
        if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
          expect(status == (pop == mismatched_pop ? CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE),
                 label + " typed context finalization error");
          check_publication_rows(table, columns, parent_ordinals, every);
          expect(used_device_bytes(context.value) == used, label + " restores device accounting");
        }
        return Publication{status, selected != nullptr};
      }, [&] {
        check_publication_rows(selected, columns, ordinals, rows);
        cugeo_geometry_cudf_table_release(selected);
      });
      require(select(), diag, label + " retained selection");
      cugeo_geometry_cudf_table_release(table);
      expect(owner.releases() == (mode == 2 ? 1 : 0), label + " parent storage lifetime");
      check_publication_rows(selected, columns, ordinals, rows);
      cugeo_geometry_cudf_table_release(selected);
      expect(owner.releases() == 1, label + " releases the producer once");
      expect(used_device_bytes(context.value) == baseline, label + " returns all device storage");
    }
  }
}

// api.h: a registration retires its private output on failure, and publishes
// complete ordered rows from borrowed CUDA, copied CUDA and host batches.
void registration_publication_failures() {
  auto const columns = publication_columns();
  auto rows = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
  rows.row_count = columns.front().rows.size();
  std::vector<Field> fields;
  for (auto const& column : columns) fields.push_back(model_field(column));
  for (auto const pop : {failing_pop, mismatched_pop}) {
    FailingPopContext context{pop};
    auto const baseline = used_device_bytes(context.value);
    for (auto const& [cuda, copy] : {std::pair{true, false}, std::pair{true, true},
                                    std::pair{false, false}}) {
      auto record = std::make_unique<Record>(fields, cuda);
      std::deque<Owner> owners;
      cugeo_geometry_cudf_table* table = nullptr;
      publication_failures(context, cuda ? copy ? "the copied registration" : "the borrowed registration"
                                        : "the host registration", expect, [&] {
        auto diag = diagnostic();
        auto const status = import(context.value, *record, owners.emplace_back(),
                                  {{"geom", CUGEO_GEOMETRY_CUDF_ARROW_GEOMETRY_WKB}}, copy, &table, &diag);
        expect(diag.status == status, "registration diagnostic status");
        if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
          expect(status == (pop == mismatched_pop ? CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE),
                 "registration typed context finalization error");
          expect(used_device_bytes(context.value) == baseline, "registration restores device accounting");
        }
        return Publication{status, table != nullptr};
      }, [&] {
        if (!cuda || copy) record.reset();
        check_publication_rows(table, columns, {0, 1, 2}, rows);
        cugeo_geometry_cudf_table_release(table);
      });
      for (auto const& owner : owners)
        expect(owner.releases() == 1, "each registration releases its producer once");
      expect(used_device_bytes(context.value) == baseline, "registration returns all device storage");
    }
  }
}

void geometry_factorization(cugeo_geometry_cudf_context* context) {
  auto const baseline = used_device_bytes(context);
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::vector<std::optional<std::vector<double>>>> const cases{
      {std::nullopt, std::vector<double>{nan, nan}, std::vector<double>{0., 1.},
       std::vector<double>{-0., 1.}, std::vector<double>{2., 3.},
       std::vector<double>{0., 1.}, std::vector<double>{nan, nan}, std::nullopt},
      {std::nullopt, std::nullopt}, {}};
  for (auto const& values : cases) {
    PointTree tree{values, 2};
    auto* source = import_trees(context, {&tree.root}, "factorization source");
    auto diag = diagnostic();
    for (auto const& ordinals : {std::vector<std::uint64_t>{},
                               std::vector<std::uint64_t>{1},
                               std::vector<std::uint64_t>{0, 0}}) {
      auto* output = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
      auto const status = cugeo_geometry_cudf_table_factorize_geometry(
          source, ordinals.data(), ordinals.size(), &output, &diag);
      expect(status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && diag.status == status && output == nullptr,
             "invalid factorization columns publish nothing");
    }
    std::uint64_t const ordinal = 0;
    cugeo_geometry_cudf_table* keys{};
    require(cugeo_geometry_cudf_table_factorize_geometry(source, &ordinal, 1, &keys, &diag),
            diag, "exact geometry factorization");
    cugeo_geometry_cudf_table_release(source);
    auto const view = borrow_wide(keys, 0);
    expect(view.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32 && table_info(keys).row_count == values.size(),
           "factorization returns one scalar label per input occurrence");
    auto const actual = borrowed_rows(view, sizeof(std::int32_t));
    Rows expected;
    for (auto const& value : values)
      expected.push_back(value ? std::optional{point_wkb(*value)} : std::nullopt);
    for (std::size_t i = 0; i < values.size(); ++i) {
      expect(actual[i].has_value() == expected[i].has_value(), "factorization NULL state");
      for (std::size_t j = 0; j < values.size(); ++j)
        expect((actual[i] == actual[j]) == (expected[i] == expected[j]),
               "factorization classes equal independent input WKB classes");
    }
    cugeo_geometry_cudf_table_release(keys);
    expect(used_device_bytes(context) == baseline, "factorization final release restores device accounting");
  }
  for (auto const& values : cases) {
    std::array<std::vector<std::optional<std::vector<double>>>, 3> inputs{values, values, values};
    std::reverse(inputs[1].begin(), inputs[1].end());
    if (!values.empty()) std::rotate(inputs[2].begin(), inputs[2].begin() + 1, inputs[2].end());
    Node root;
    root.format = "+s";
    root.length = values.size();
    root.buffers = {nullptr};
    std::vector<std::unique_ptr<PointTree>> trees;
    for (std::size_t column = 0; column < inputs.size(); ++column) {
      trees.push_back(std::make_unique<PointTree>(inputs[column], 2));
      auto field = std::move(trees.back()->root.children.front());
      field->name = "geometry" + std::to_string(column);
      root.children.push_back(std::move(field));
    }
    root.link();
    auto* source = import_trees(context, {&root}, "multiple factorization columns");
    std::array<std::uint64_t, 3> const ordinals{2, 0, 1};
    cugeo_geometry_cudf_table* keys{};
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_table_factorize_geometry(source, ordinals.data(), ordinals.size(), &keys, &diag),
            diag, "independent selected geometry classes");
    cugeo_geometry_cudf_table_release(source);
    expect(table_info(keys).row_count == values.size() && table_info(keys).column_count == ordinals.size(),
           "factorization preserves every occurrence and selected column");
    for (std::size_t column = 0; column < ordinals.size(); ++column) {
      expect(text(column_info(keys, column).name) == "geometry" + std::to_string(ordinals[column]),
             "factorization preserves selected column order");
      auto const actual = borrowed_rows(borrow_wide(keys, column), sizeof(std::int32_t));
      Rows expected;
      for (auto const& value : inputs[ordinals[column]])
        expected.push_back(value ? std::optional{point_wkb(*value)} : std::nullopt);
      for (std::size_t i = 0; i < expected.size(); ++i) {
        expect(actual[i].has_value() == expected[i].has_value(), "each column preserves NULL validity");
        for (std::size_t j = 0; j < expected.size(); ++j)
          expect((actual[i] == actual[j]) == (expected[i] == expected[j]),
                 "each column's classes match independent WKB values");
      }
    }
    cugeo_geometry_cudf_table_release(keys);
    expect(used_device_bytes(context) == baseline, "multiple factorization columns release every owner");
  }
}

void factorization_budget_batches() {
  CappedAllocator allocator;
  auto callbacks = allocator.callbacks();
  Context context{64 * kMiB, 1'000'000, 16 * kMiB, &callbacks};
  auto const initial = allocator.live.load();
  constexpr std::size_t columns = 6;
  constexpr std::size_t rows = 2048;
  std::vector<std::unique_ptr<PointTree>> trees;
  std::vector<Rows> expected(columns);
  Node root;
  root.format = "+s";
  root.length = rows;
  root.buffers = {nullptr};
  for (std::size_t column = 0; column < columns; ++column) {
    std::vector<std::optional<std::vector<double>>> input;
    for (std::size_t row = 0; row < rows; ++row) {
      if (row % 7 == column) {
        input.push_back(std::nullopt);
        expected[column].push_back(std::nullopt);
      } else {
        input.emplace_back(std::vector<double>{static_cast<double>(row % 17 + column), 1.});
        expected[column].push_back(point_wkb(*input.back()));
      }
    }
    trees.push_back(std::make_unique<PointTree>(input, 2));
    auto field = std::move(trees.back()->root.children.front());
    field->name = "geometry" + std::to_string(column);
    root.children.push_back(std::move(field));
  }
  root.link();
  auto* source = import_trees(context.value, {&root}, "budgeted geometry classes");
  auto const baseline = allocator.live.load();
  auto const used = used_device_bytes(context.value);
  auto diag = diagnostic();
  auto const check = [&](std::vector<std::uint64_t> const& ordinals) {
    cugeo_geometry_cudf_table* keys{};
    require(cugeo_geometry_cudf_table_factorize_geometry(source, ordinals.data(), ordinals.size(), &keys, &diag),
            diag, "factorization fits its physical batch budget");
    for (std::size_t column = 0; column < ordinals.size(); ++column) {
      auto const actual = borrowed_rows(borrow_wide(keys, column), sizeof(std::int32_t));
      expect(actual.size() == expected[ordinals[column]].size(), "budgeted classes retain every row");
      std::map<std::string, std::string> labels, values;
      for (std::size_t row = 0; row < actual.size(); ++row) {
        auto const& value = expected[ordinals[column]][row];
        expect(actual[row].has_value() == value.has_value(), "budgeted classes retain NULL validity");
        if (!value) continue;
        std::string const wkb(value->begin(), value->end());
        std::string const code(actual[row]->begin(), actual[row]->end());
        auto const label = labels.emplace(wkb, code).first;
        auto const key = values.emplace(code, wkb).first;
        expect(label->second == code && key->second == wkb,
               "budgeted class equivalence matches independent input WKB");
      }
    }
    auto const retained = allocator.live.load() - baseline;
    cugeo_geometry_cudf_table_release(keys);
    expect(allocator.live == baseline && used_device_bytes(context.value) == used,
           "factorization releases its scratch and exports after the last reader");
    return retained;
  };
  allocator.peak = baseline;
  auto const retained = check({0});
  auto const single_peak = allocator.peak.load();
  std::vector<std::uint64_t> const ordinals{5, 0, 4, 1, 3, 2};
  allocator.peak = baseline;
  check(ordinals);
  auto const batch_peak = allocator.peak.load();
  std::cout << "factorization allocator bytes: source " << baseline << ", single peak " << single_peak
            << ", retained labels " << retained << ", batch peak " << batch_peak << '\n';
  for (auto const cap : {single_peak + columns * retained, batch_peak - 1}) {
    allocator.cap = cap;
    allocator.refusals = 0;
    check(ordinals);
    expect(allocator.refusals != 0, "the physical batch recovers from real allocator exhaustion");
    std::cout << "factorization allocator cap " << cap << ": " << allocator.refusals
              << " refusals recovered\n";
  }
  allocator.cap = baseline + retained;
  auto* output = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
  std::uint64_t const ordinal = 0;
  auto const status = cugeo_geometry_cudf_table_factorize_geometry(source, &ordinal, 1, &output, &diag);
  expect((status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED || status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED ||
          status == CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED) && diag.status == status && output == nullptr,
         "single-unit exhaustion has its ordinary resource refusal and publishes nothing");
  expect(allocator.live == baseline && used_device_bytes(context.value) == used,
         "failed factorization keeps the source and releases every temporary");
  allocator.cap = std::numeric_limits<std::uint64_t>::max();
  cugeo_geometry_cudf_table_release(source);
  expect(allocator.live == initial, "budgeted source and factorization owners all release");
}

void factorization_publication_failures() {
  for (auto const pop : {failing_pop, mismatched_pop}) {
    FailingPopContext context{pop};
    auto const baseline = used_device_bytes(context.value);
    PointTree tree{{std::vector<double>{1., 2.}, std::nullopt, std::vector<double>{1., 2.}}, 2};
    auto* source = import_trees(context.value, {&tree.root}, "factorization publication source");
    auto const used = used_device_bytes(context.value);
    cugeo_geometry_cudf_table* keys{};
    std::uint64_t const ordinal = 0;
    publication_failures(context, "factorization publication", expect, [&] {
      auto diag = diagnostic();
      auto const status = cugeo_geometry_cudf_table_factorize_geometry(source, &ordinal, 1, &keys, &diag);
      expect(diag.status == status, "factorization diagnostic retains its typed status");
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        expect(status == (pop == mismatched_pop ? CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE),
               "factorization retains the context failure class");
        expect(used_device_bytes(context.value) == used,
               "failed factorization publication releases all exports and labels");
      }
      return Publication{status, keys != nullptr};
    }, [&] {
      auto const actual = borrowed_rows(borrow_wide(keys, 0), sizeof(std::int32_t));
      expect(actual.size() == 3 && actual[0] && !actual[1] && actual[0] == actual[2],
             "successful publication preserves complete nullable equivalence classes");
      cugeo_geometry_cudf_table_release(keys);
    });
    cugeo_geometry_cudf_table_release(source);
    expect(used_device_bytes(context.value) == baseline, "factorization publication owners all release");
  }
}

// Known capability refusals precede later input decodes; an earlier decode's
// resource failure keeps its precedence over a later unsupported column.
void geometry_source_refusal_order() {
  using namespace cugeo::geometry::cudf::detail;
  for (auto const retained : {false, true}) {
    CappedAllocator allocator;
    auto callbacks = allocator.callbacks();
    cugeo::geometry::cudf::test::NativeContext context{{.pinned_host_bytes = kMiB,
                                              .device_allocator = &callbacks}};
    auto& native = *static_cast<NativeContextState*>(context.value->native_state());
    auto scope = native.primary_scope();
    auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
    auto diag = diagnostic();
    Rows first(4097, std::vector<std::uint8_t>{1, 5, 0, 0, 0, 0, 0, 0, 0});
    Rows const points(first.size(), point_wkb({2, 3}));
    if (retained) {
      Ring const ring{{0, 0}, {4, 0}, {4, 4}, {0, 0}};
      first = points;
      first[1] = multipolygon_wkb({{ring}});
      first[2] = linestring_wkb({{0, 0}, {3, 4}});
    }
    Record input{{binary_field("unsupported", first, extension_metadata("geoarrow.wkb", nullptr)),
                  binary_field("points", points, extension_metadata("geoarrow.wkb", nullptr))}, false};
    auto* backing = import_ok(context.value, input, {}, "ordered geometry source");
    auto* source = backing;
    if (retained) {
      auto const* state = static_cast<NativeTableState*>(backing->native_state());
      auto fields = state->fields();
      SourceTableStorage storage;
      std::int64_t payload{};
      for (auto const& row : first) payload += row->size();
      storage.geometries.push_back(retain_source_geometry(native, 0, fields[0].view,
          payload, 0, 0, CUGEO_GEOMETRY_CUDF_AXES_XY, stream));
      fields[0].decoded = true;
      fields[0].view = ::cudf::column_view{::cudf::data_type{::cudf::type_id::EMPTY},
          static_cast<::cudf::size_type>(first.size()), nullptr, nullptr,
          static_cast<::cudf::size_type>(first.size())};
      fields[0].text_offsets_allocation = {};
      fields[0].text_chars_allocation = {};
      fields[0].validity_allocation = {};
      // The encoded second column borrows the registration kept alive below.
      auto owner = adopt_source_table(native, static_cast<::cudf::size_type>(first.size()),
          *state->source_metadata(), std::move(fields), std::move(storage));
      source = copy_native_table(context.value, backing->metadata(), std::move(owner));
    }
    auto const baseline = allocator.live.load();
    auto check = [&](std::vector<std::uint64_t> const& ordinals, cugeo_geometry_cudf_status expected,
                     char const* label) {
      auto* output = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
      auto const status = cugeo_geometry_cudf_table_geometry_source(source, ordinals.data(), ordinals.size(),
                                                      &output, &diag);
      expect(status == expected && diag.status == status && output == nullptr,
             std::string{label} + ": expected " + std::to_string(expected) +
                 ", got " + std::to_string(status));
      expect(allocator.live == baseline, "ordered refusal releases temporary geometry");
    };
    allocator.peak = baseline;
    check({0}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "standalone unsupported geometry retains its refusal");
    auto const unsupported_peak = allocator.peak.load();
    std::uint64_t const point_ordinal = 1;
    cugeo_geometry_cudf_table* eager{};
    require(cugeo_geometry_cudf_table_geometry_source(source, &point_ordinal, 1, &eager, &diag), diag,
            "standalone supported second geometry");
    expect(binary_rows(eager) == points, "supported second column preserves every Point");
    cugeo_geometry_cudf_table_release(eager);
    allocator.cap = unsupported_peak;
    allocator.refusals = 0;
    auto* output = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
    auto const constrained = cugeo_geometry_cudf_table_geometry_source(source, &point_ordinal, 1, &output, &diag);
    expect((constrained == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED || constrained == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED) &&
               diag.status == constrained && output == nullptr && allocator.refusals != 0,
           "second geometry decode really exceeds the allocator cap");
    expect(allocator.live == baseline, "constrained second decode releases temporary geometry");
    check({0}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "unsupported first geometry fits the decode cap");
    check({0, 1}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
          "known unsupported first column precedes a later decode allocation failure");
    check({1, 0}, constrained, "earlier decode exhaustion precedes later unsupported geometry");
    allocator.cap = std::numeric_limits<std::uint64_t>::max();
    check({0, 1}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "uncapped unsupported-first geometry source");
    check({1, 0}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "uncapped later-unsupported geometry source");
    if (source != backing) cugeo_geometry_cudf_table_release(source);
    cugeo_geometry_cudf_table_release(backing);
  }
}

void fresh_geometry_source_order() {
  for (auto const line : {false, true}) {
    CappedAllocator allocator;
    auto callbacks = allocator.callbacks();
    cugeo::geometry::cudf::test::NativeContext context{{.pinned_host_bytes = kMiB,
                                              .device_allocator = &callbacks}};
    Ring const ring{{0, 0}, {4, 0}, {4, 4}, {0, 0}};
    auto const multi = multipolygon_wkb({{ring}});
    auto polygon = multi;
    polygon.erase(polygon.begin(), polygon.begin() + 9);
    Rows points(4097, point_wkb({2, 3}));
    Rows bad = points;
    auto const value = linestring_wkb({{0, 0}, {3, 4}});
    if (line) bad.assign(points.size(), value);
    else bad[2] = value;
    bad[1] = multi;
    bad[3] = std::nullopt;
    Rows allowed = bad;
    allowed[1] = multipolygon_wkb(MultiPolygon{});
    Rows control = bad;
    control[1] = polygon;
    Rows malformed = bad;
    malformed[0] = std::vector<std::uint8_t>{1, 1, 0, 0, 0};
    auto import_rows = [&](Rows const& first) {
      Record input{{binary_field("first", first, extension_metadata("geoarrow.wkb", nullptr)),
                    binary_field("second", points, extension_metadata("geoarrow.wkb", nullptr))}, false};
      return import_ok(context.value, input, {}, "fresh ordered geometry source");
    };
    auto* rejected = import_rows(bad);
    auto* admitted = import_rows(allowed);
    auto* constrained = import_rows(control);
    auto* invalid = import_rows(malformed);
    auto const baseline = allocator.live.load();
    auto check = [&](cugeo_geometry_cudf_table* source, std::vector<std::uint64_t> const& ordinals,
                     cugeo_geometry_cudf_status expected, char const* label) {
      auto diag = diagnostic();
      auto* output = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
      auto const status = cugeo_geometry_cudf_table_geometry_source(source, ordinals.data(), ordinals.size(),
                                                      &output, &diag);
      expect(status == expected && diag.status == status &&
                 (status == CUGEO_GEOMETRY_CUDF_SUCCESS ? output != nullptr : output == nullptr),
             std::string{label} + ": expected " + std::to_string(expected) +
                 ", got " + std::to_string(status));
      auto const cap = allocator.cap.load();
      allocator.cap = std::numeric_limits<std::uint64_t>::max();
      if (output != nullptr) {
        for (std::size_t i = 0; i < ordinals.size(); ++i) {
          expect(binary_rows(output, i) == (ordinals[i] == 1 ? points :
                     source == admitted ? allowed : control), "ordered source preserves complete rows");
          expect(kept_geometry(output, i).source.present_family_mask != 0,
                 "partial NULL counts retain present geometry families");
        }
        cugeo_geometry_cudf_table_release(output);
      }
      allocator.cap = cap;
      expect(allocator.live == baseline, "fresh ordered source releases temporary geometry");
    };
    allocator.peak = baseline;
    check(rejected, {0}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "raw mixture standalone refusal");
    auto const cap = allocator.peak.load();
    check(constrained, {0}, CUGEO_GEOMETRY_CUDF_SUCCESS, "same-storage admitted first column");
    allocator.cap = cap;
    check(constrained, {0}, CUGEO_GEOMETRY_CUDF_SUCCESS, "admitted first decode fits the cap");
    check(constrained, {1}, CUGEO_GEOMETRY_CUDF_SUCCESS, "supported second decode fits alone");
    allocator.refusals = 0;
    auto diag = diagnostic();
    std::array<std::uint64_t, 2> const both{0, 1};
    cugeo_geometry_cudf_table* output{};
    auto const resource = cugeo_geometry_cudf_table_geometry_source(constrained, both.data(), both.size(), &output, &diag);
    expect((resource == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED || resource == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED) &&
               diag.status == resource && output == nullptr && allocator.refusals != 0,
           "later supported decode really exceeds the cap with admitted first storage");
    expect(allocator.live == baseline, "later supported decode failure restores accounting");
    allocator.refusals = 0;
    check(rejected, {0, 1}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
          "raw mixed capability precedes later decode exhaustion");
    expect(allocator.refusals == 0, "earlier raw capability avoids later allocator refusal");
    check(rejected, {1, 0}, resource, "earlier decode exhaustion retains its order");
    allocator.cap = std::numeric_limits<std::uint64_t>::max();
    check(rejected, {0, 1}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "uncapped raw mixed refusal");
    check(rejected, {0, 99}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "raw capability precedes later invalid ordinal");
    check(rejected, {0, 0}, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "raw capability precedes later duplicate ordinal");
    check(rejected, {99, 0}, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "earlier invalid ordinal retains its order");
    check(invalid, {0, 99}, CUGEO_GEOMETRY_CUDF_INVALID_WKB, "malformed current column precedes later ordinal");
    check(invalid, {0, 0}, CUGEO_GEOMETRY_CUDF_INVALID_WKB, "malformed current column precedes later duplicate");
    check(admitted, {0, 99}, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "admitted raw mixture reaches invalid ordinal");
    check(admitted, {0, 0}, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "admitted raw mixture reaches duplicate ordinal");
    check(admitted, {0}, CUGEO_GEOMETRY_CUDF_SUCCESS, "last raw mixture uses final publication");
    check(admitted, {0, 1}, CUGEO_GEOMETRY_CUDF_SUCCESS, "early raw mixture preserves NULL count and values");
    check(admitted, {1, 0}, CUGEO_GEOMETRY_CUDF_SUCCESS, "last raw mixture follows ordinary geometry");
    Rows other = allowed;
    other[4] = std::nullopt;
    Record triple{{binary_field("a", allowed, extension_metadata("geoarrow.wkb", nullptr)),
                   binary_field("b", points, extension_metadata("geoarrow.wkb", nullptr)),
                   binary_field("c", other, extension_metadata("geoarrow.wkb", nullptr))}, false};
    auto* three = import_ok(context.value, triple, {}, "multiple measured geometry columns");
    std::array<std::uint64_t, 3> const reordered{2, 0, 1};
    require(cugeo_geometry_cudf_table_geometry_source(three, reordered.data(), reordered.size(), &output, &diag),
            diag, "two measured owners before the final ordinary column");
    cugeo_geometry_cudf_table_release(three);
    expect(binary_rows(output, 0) == other && binary_rows(output, 1) == allowed &&
               binary_rows(output, 2) == points, "multiple measured owners retain ordinal and NULL domains");
    cugeo_geometry_cudf_table* sealed{};
    require(cugeo_geometry_cudf_table_geometry_source(output, reordered.data(), reordered.size(), &sealed, &diag),
            diag, "already sealed source selection");
    cugeo_geometry_cudf_table_release(output);
    expect(binary_rows(sealed, 0) == points && binary_rows(sealed, 1) == other &&
               binary_rows(sealed, 2) == allowed, "sealed selections outlive their measured source");
    cugeo_geometry_cudf_table_release(sealed);
    expect(allocator.live == baseline, "multiple measured owners restore allocation accounting");
    cugeo_geometry_cudf_table_release(invalid);
    cugeo_geometry_cudf_table_release(constrained);
    cugeo_geometry_cudf_table_release(admitted);
    cugeo_geometry_cudf_table_release(rejected);
  }
}

void fresh_mixed_geometry_columns() {
  cugeo::geometry::cudf::test::NativeContext context{{.pinned_host_bytes = kMiB}};
  Ring const ring{{0, 0}, {4, 0}, {4, 4}, {0, 0}};
  auto const full = multipolygon_wkb({{ring}});
  auto const empty = multipolygon_wkb(MultiPolygon{{}});
  Rows first(4097, point_wkb({2, 3}));
  first[1] = empty;
  first[3] = std::nullopt;
  Rows second = first;
  second[4] = std::nullopt;
  Rows third = second;
  third[7] = std::nullopt;
  for (auto const columns : {2, 3}) {
    for (auto const refusing : {false, true}) {
      Rows last = third;
      last[5] = full;
      if (refusing) last[6] = linestring_wkb({{0, 0}, {3, 4}});
      Record input{{binary_field("renamed", first, extension_metadata("geoarrow.wkb", nullptr)),
                    binary_field("middle", second, extension_metadata("geoarrow.wkb", nullptr)),
                    binary_field("last", last, extension_metadata("geoarrow.wkb", nullptr))}, false};
      auto* source = import_ok(context.value, input, {}, "fresh mixed columns");
      std::vector<std::uint64_t> ordinals = columns == 2 ? std::vector<std::uint64_t>{2, 0}
                                                       : std::vector<std::uint64_t>{1, 2, 0};
      auto diag = diagnostic();
      cugeo_geometry_cudf_table* output{};
      auto const status = cugeo_geometry_cudf_table_geometry_source(source, ordinals.data(), ordinals.size(), &output, &diag);
      expect(status == (refusing ? CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE : CUGEO_GEOMETRY_CUDF_SUCCESS) && diag.status == status,
             "two and three fresh mixed columns retain capability classification");
      cugeo_geometry_cudf_table_release(source);
      if (refusing) {
        expect(output == nullptr, "mixed refusal publishes no partial output");
      } else {
        for (std::size_t i = 0; i < ordinals.size(); ++i) {
          auto const& rows = ordinals[i] == 0 ? first : ordinals[i] == 1 ? second : last;
          auto expected = rows;
          // ISO WKB omits the members of an EMPTY MultiPolygon.
          expected[1] = multipolygon_wkb(MultiPolygon{});
          expect(binary_rows(output, i) == expected,
                 "fresh mixed output preserves ordered ISO WKB rows after source release");
          auto const kept = kept_geometry(output, i);
          expect(kept.source.present_family_mask == (CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON),
                 "fresh partial NULL columns preserve their observed families");
          expect((kept.report.nonempty_multipolygon != 0) == (ordinals[i] == 2),
                 "retained decode report identifies nonempty MultiPolygon independently per column");
        }
        cugeo_geometry_cudf_table_release(output);
      }
    }
  }
}

// Ownership-boundary admission uses decoded storage, including for native
// sources that are usable outside the eager profile. Row expectations are
// the input's WKB, selected by an independent positional model.
void mixed_owner_admission() {
  using namespace cugeo::geometry::cudf::detail;
  {
    Context context;
    Record input{{binary_field("unsupported", {std::vector<std::uint8_t>{1, 5, 0, 0, 0, 0, 0, 0, 0}},
                               extension_metadata("geoarrow.wkb", nullptr))}, false};
    auto* source = import_ok(context.value, input, {}, "unsupported profile without a host lease budget");
    cugeo_geometry_cudf_table* rejected{};
    auto diag = diagnostic();
    std::uint64_t const ordinal = 0;
    expect(cugeo_geometry_cudf_table_geometry_source(source, &ordinal, 1, &rejected, &diag) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE &&
               rejected == nullptr, "profile rejection precedes row-state lease allocation");
    cugeo_geometry_cudf_table_release(source);
  }
  CappedAllocator allocator;
  auto callbacks = allocator.callbacks();
  cugeo::geometry::cudf::test::NativeContext context{{.pinned_host_bytes = kMiB,
                                            .device_allocator = &callbacks}};
  auto& native = *static_cast<NativeContextState*>(context.value->native_state());
  auto scope = native.primary_scope();
  auto const stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
  auto diag = diagnostic();
  Ring const ring{{0, 0}, {4, 0}, {4, 4}, {0, 0}};
  auto const nonempty = multipolygon_wkb({{ring}});
  auto const empty = multipolygon_wkb(MultiPolygon{});
  std::vector<std::uint8_t> line{1, 2, 0, 0, 0, 2, 0, 0, 0};
  auto const coordinates = raw(std::vector<double>{0, 0, 3, 4});
  line.insert(line.end(), coordinates.begin(), coordinates.end());
  for (auto const mode : {0, 1, 2, 3}) {
    for (auto const admitted : {true, false}) {
      auto const baseline = allocator.live.load();
      Rows const pattern{point_wkb({2, 3}), empty, line, std::nullopt,
                         admitted ? empty : nonempty};
      Rows rows;
      auto const size = (mode == 0 || mode == 3) && admitted ? 32769 : 37;
      for (int i = 0; i < size; ++i) rows.push_back(pattern[i % pattern.size()]);
      std::vector<Field> fields;
      std::array<std::uint64_t, 3> const ordinals{0, 1, 2};
      for (auto const* name : {"locations", "edges", "other"})
        fields.push_back(binary_field(name, rows, extension_metadata("geoarrow.wkb", nullptr)));
      Record input{std::move(fields), false};
      auto* source = import_ok(context.value, input, {}, "mixed source registration");
      auto* backing = mode == 3 ? source : nullptr;
      if (mode != 0) {
        auto const* state = static_cast<NativeTableState*>(source->native_state());
        auto metadata = *state->source_metadata();
        auto ordinary = state->fields();
        SourceTableStorage storage;
        std::int64_t payload{};
        for (auto const& row : rows) if (row) payload += row->size();
        std::vector<std::unique_ptr<::cudf::column>> placeholders;
        for (auto const ordinal : ordinals) {
          storage.geometries.push_back(retain_source_geometry(native, ordinal, ordinary[ordinal].view,
              payload, 0, 0, CUGEO_GEOMETRY_CUDF_AXES_XY, stream));
          if (mode == 3) {
            metadata.columns[ordinal].geometry_encoding = "multipolygon";
          } else {
            ordinary[ordinal].decoded = true;
            ordinary[ordinal].view = ::cudf::column_view{::cudf::data_type{::cudf::type_id::EMPTY}, size,
                                                       nullptr, nullptr, size};
            ordinary[ordinal].text_offsets_allocation = {};
            ordinary[ordinal].text_chars_allocation = {};
            ordinary[ordinal].validity_allocation = {};
          }
          placeholders.push_back(std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::EMPTY},
              size, rmm::device_buffer{}, rmm::device_buffer{}, size));
          // Caller declarations cannot establish a storage fact.
          metadata.columns[ordinal].geometry_family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING |
              CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
          metadata.columns[ordinal].geometry_axes = CUGEO_GEOMETRY_CUDF_AXES_XY;
        }
        auto owner = mode != 2
            ? adopt_source_table(native, size, std::move(metadata), std::move(ordinary), std::move(storage))
            : adopt_parquet_table(native, std::make_unique<::cudf::table>(std::move(placeholders)),
                                  std::move(metadata), std::move(ordinary), std::move(storage.geometries));
        auto* adopted = copy_native_table(context.value, source->metadata(), std::move(owner));
        if (mode != 3) cugeo_geometry_cudf_table_release(source);
        source = adopted;
      }
      if (mode == 3) {
        // api.h: a whole selection retains source storage without charging it again.
        auto const all = row_range(0, rows.size());
        std::array<std::uint64_t, 3> const reordered{2, 0, 1};
        cugeo_geometry_cudf_table* selected{};
        allocator.cap = allocator.live.load();
        auto const status = cugeo_geometry_cudf_table_select_source_columns(source, reordered.data(), reordered.size(),
                                                               &all, &selected, &diag);
        allocator.cap = std::numeric_limits<std::uint64_t>::max();
        require(status, diag, "whole source selection fits without another device allocation");
        cugeo_geometry_cudf_table_release(source);
        source = selected;
        expect(text(column_info(source, 0).name) == "other" &&
                   text(column_info(source, 1).name) == "locations" &&
                   text(column_info(source, 2).name) == "edges",
               "whole source selection preserves reordered source ordinals");
        for (auto const ordinal : ordinals)
          expect(binary_rows(source, ordinal) == rows, "whole source selection preserves mixed WKB and NULLs");
      }
      if (mode != 0) {
        Record map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
            .buffers = {{}, raw(std::vector<std::uint64_t>{0})}, .length = 1}}, true};
        auto device = *map.batch();
        device.array = *map.batch()->array.children[0];
        auto const identity = table_info(source);
        cugeo_geometry_cudf_table* direct{};
        auto const status = cugeo_geometry_cudf_table_gather_geometry(source, &identity, map.schema()->children[0],
                                                         &device, &direct, &diag);
        expect(status == (admitted ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) &&
                   (direct != nullptr) == admitted, "native gather checks storage before eager retention");
        if (direct != nullptr) {
          expect(binary_rows(direct) == Rows{pattern[0]}, "native gather before retention keeps the row");
          cugeo_geometry_cudf_table_release(direct);
        }
      }
      cugeo_geometry_cudf_table* eager{};
      auto const status = cugeo_geometry_cudf_table_geometry_source(source, ordinals.data(), ordinals.size(), &eager, &diag);
      expect(status == (admitted ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) &&
                 (eager != nullptr) == admitted, "owning boundary preserves mixed storage admission");
      if (!admitted) {
        if (mode != 0) {
          allocator.cap = allocator.live.load();
          auto const limited = cugeo_geometry_cudf_table_geometry_source(source, ordinals.data(), ordinals.size(),
                                                          &eager, &diag);
          allocator.cap = std::numeric_limits<std::uint64_t>::max();
          expect(limited == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && diag.status == limited && eager == nullptr,
                 "retained unsupported geometry is refused when device allocation is unavailable");
        }
        Record map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
            .buffers = {{}, raw(std::vector<std::uint64_t>{0})}, .length = 1}}, true};
        auto device = *map.batch();
        device.array = *map.batch()->array.children[0];
        auto const identity = table_info(source);
        expect(cugeo_geometry_cudf_table_gather_geometry(source, &identity, map.schema()->children[0], &device,
                   &eager, &diag) == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && eager == nullptr,
               "direct gather refuses an inadmissible source even when its selected row is valid");
        if (mode == 3) {
          auto const range = row_range(1, 4);
          cugeo_geometry_cudf_table* subset{};
          require(cugeo_geometry_cudf_table_select_source_columns(source, ordinals.data(), ordinals.size(), &range,
                                                     &subset, &diag), diag, "mixed non-eager source subset");
          cugeo_geometry_cudf_table* rejected{};
          expect(cugeo_geometry_cudf_table_geometry_source(subset, ordinals.data(), ordinals.size(), &rejected, &diag) ==
                     CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && rejected == nullptr,
                 "a subset containing a nonempty MultiPolygon keeps the mixed source refusal");
          cugeo_geometry_cudf_table_release(subset);
        }
        auto const range = row_range(0, 2);
        cugeo_geometry_cudf_table* subset{};
        require(cugeo_geometry_cudf_table_select_source_columns(source, ordinals.data(), ordinals.size(), &range,
                                                   &subset, &diag), diag, "valid non-eager source subset");
        require(cugeo_geometry_cudf_table_geometry_source(subset, ordinals.data(), ordinals.size(), &eager, &diag),
                diag, "a valid subset does not inherit the source's failing verdict");
        cugeo_geometry_cudf_table_release(subset);
      }
      cugeo_geometry_cudf_table_release(source);
      Rows expected = admitted ? rows : Rows{pattern[0], pattern[1]};
      for (auto const& positions : {std::vector<std::uint64_t>{1, 0, 1, UINT64_MAX},
                                    std::vector<std::uint64_t>{0}, std::vector<std::uint64_t>{}}) {
        Record map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
            .buffers = {{}, raw(positions)}, .length = static_cast<std::int64_t>(positions.size())}}, true};
        auto device = *map.batch();
        device.array = *map.batch()->array.children[0];
        auto const identity = table_info(eager);
        cugeo_geometry_cudf_table* gathered{};
        require(cugeo_geometry_cudf_table_gather_geometry(eager, &identity, map.schema()->children[0], &device,
                                            &gathered, &diag), diag, "transitive mixed gather");
        Rows selected;
        for (auto const position : positions)
          selected.push_back(position == UINT64_MAX ? std::nullopt : expected[position]);
        for (auto const ordinal : ordinals)
          expect(binary_rows(gathered, ordinal) == selected, "mixed gather preserves complete ordered WKB");
        cugeo_geometry_cudf_table_release(eager);
        eager = gathered;
        expected = std::move(selected);
      }
      cugeo_geometry_cudf_table_release(eager);
      if (backing != nullptr) cugeo_geometry_cudf_table_release(backing);
      expect(allocator.live == baseline, "mixed source selections release all device storage");
    }
  }
  scope.finish();
}

void retained_source_exports(bool mixed = false, bool lines = false) {
  Ring const ring{{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
  auto const multi = multipolygon_wkb({{ring}});
  std::vector<std::uint8_t> const polygon{multi.begin() + 9, multi.end()};
  Rows rows{polygon, multi, multipolygon_wkb(MultiPolygon{Polygon{}, Polygon{}}),
                  multipolygon_wkb(MultiPolygon{}), std::nullopt,
                  multipolygon_wkb(MultiPolygon{Polygon{}})};
  std::vector<std::uint64_t> positions{2, 1, 2, 0, 4, 3, 5};
  if (mixed) {
    std::vector<std::uint8_t> line{1, 2, 0, 0, 0};
    line.insert(line.end(), polygon.begin() + 9, polygon.end());
    rows[1] = point_wkb({2, 3});
    rows.push_back(lines ? line : multi);
    rows.push_back(lines ? std::vector<std::uint8_t>{1, 2, 0, 0, 0, 0, 0, 0, 0} : polygon);
    auto const nan = std::numeric_limits<double>::quiet_NaN();
    rows.push_back(point_wkb({nan, nan}));
    positions.insert(positions.end(), {6, 7, 6});
  }
  cugeo_geometry_cudf_table* retained{};
  cugeo_geometry_cudf_table* point_subset{};
  auto diag = diagnostic();
  {
    cugeo::geometry::cudf::test::NativeContext context{{.pinned_host_bytes = kMiB}};
    if (lines) {
      Record input{{binary_field("boundary", {rows[6], rows[2], multi},
                                   extension_metadata("geoarrow.wkb", nullptr))}, false};
      auto* encoded = import_ok(context.value, input, {}, "nonempty MultiPolygon mixture");
      cugeo_geometry_cudf_table* rejected{};
      std::uint64_t const ordinal = 0;
      auto const status = cugeo_geometry_cudf_table_geometry_source(encoded, &ordinal, 1, &rejected, &diag);
      expect(status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && diag.status == status && rejected == nullptr,
             "LineString mixtures reject an actual nonempty MultiPolygon row");
      cugeo_geometry_cudf_table_release(encoded);
    }
    Record input{{binary_field("boundary", rows, extension_metadata("geoarrow.wkb", nullptr))}, false};
    auto* encoded = import_ok(context.value, input, {}, "authored polygonal WKB");
    std::uint64_t const ordinal = 0;
    cugeo_geometry_cudf_table* native{};
    require(cugeo_geometry_cudf_table_geometry_source(encoded, &ordinal, 1, &native, &diag), diag, "retain native polygonal source");
    cugeo_geometry_cudf_table_release(encoded);
    auto const decoded = kept_geometry(native, 0);
    expect(decoded.held && decoded.source.has_decode_report == 1 &&
               decoded.report.failed_rows == 0, "input decode keeps genuine provenance");
    if (mixed && !lines) {
      cugeo_geometry_cudf_table* keys{};
      require(cugeo_geometry_cudf_table_factorize_geometry(native, &ordinal, 1, &keys, &diag),
              diag, "factorize Point and nonempty MultiPolygon mixture");
      auto const labels = borrowed_rows(borrow_wide(keys, 0), sizeof(std::int32_t));
      for (std::size_t i = 0; i < rows.size(); ++i) {
        expect(labels[i].has_value() == rows[i].has_value(), "mixed factorization keeps NULL validity");
        for (std::size_t j = 0; j < rows.size(); ++j)
          expect((labels[i] == labels[j]) == (rows[i] == rows[j]),
                 "mixed factorization classes equal independent input WKB classes");
      }
      cugeo_geometry_cudf_table_release(keys);
    }
    std::optional<Record> point_map;
    if (mixed) {
      expect(decoded.info.kind == CUGEO_GEOMETRY_CUDA_REGION, "mixed source uses Region storage");
      std::vector<std::uint64_t> const points{1, 8, 1, 4};
      point_map.emplace(std::vector<Field>{Field{.format = "L", .name = "position", .metadata = {},
          .nullable = false, .buffers = {{}, raw(points)}, .length = 4}}, true);
      auto device = *point_map->batch();
      device.array = *point_map->batch()->array.children[0];
      auto const identity = table_info(native);
      require(cugeo_geometry_cudf_table_gather_geometry(native, &identity, point_map->schema()->children[0],
                                          &device, &point_subset, &diag), diag, "retain Point-only occurrences");
      auto const kept = kept_geometry(point_subset, 0);
      expect(kept.info.kind == CUGEO_GEOMETRY_CUDA_REGION && kept.info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
                 column_info(point_subset, 0).geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
             "Point-only occurrences keep Region storage and authoritative Point declaration");
      expect(binary_rows(point_subset) == Rows({rows[1], rows[8], rows[1], rows[4]}),
             "Point consumer preserves repeated Point, EMPTY and NULL rows");
    }
    Record map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
                       .buffers = {{}, raw(positions)}, .length = static_cast<std::int64_t>(positions.size())}}, true};
    auto device = *map.batch();
    device.array = *map.batch()->array.children[0];
    auto const identity = table_info(native);
    require(cugeo_geometry_cudf_table_gather_geometry(native, &identity, map.schema()->children[0], &device,
                                        &retained, &diag), diag, "direct polygonal gather");
    cugeo_geometry_cudf_table_release(native);
    auto info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
    report.failed_rows = 11;
    report.first_point_row = 13;
    auto source = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_source_geometry_info);
    void* geometry{};
    require(cugeo_geometry_cudf_table_get_source_geometry(retained, 0, &source, &geometry, &info, &report, &diag),
            diag, "gathered source with optional decode report");
    expect(geometry != nullptr && source.has_decode_report == 0 && report.failed_rows == 11 &&
               report.first_point_row == 13, "direct gather retains geometry without fabricated provenance");
    cugeo_geometry_cudf_spatial_geometry_release(geometry);
  }
  if (point_subset != nullptr) {
    ArrowSchema schema{};
    ArrowArray array{};
    require(cugeo_geometry_cudf_table_export_geometry_arrow(point_subset, 0, &schema, &array, &diag),
            diag, "Point-only export after context release");
    cugeo_geometry_cudf_table_release(point_subset);
    expect(std::string_view{schema.format} == "+s" && array.n_children == 2 &&
               array.length == 4 && array.null_count == 1,
           "Region-backed Point export keeps native Point layout");
    auto const* valid = static_cast<std::uint8_t const*>(array.buffers[0]);
    auto const* x = static_cast<double const*>(array.children[0]->buffers[1]);
    auto const* y = static_cast<double const*>(array.children[1]->buffers[1]);
    expect(valid != nullptr && (valid[0] & 15) == 7 && x[0] == 2 && y[0] == 3 &&
               std::isnan(x[1]) && std::isnan(y[1]) && x[2] == 2 && y[2] == 3,
           "Point export outlives source owners with exact repeated coordinates and EMPTY state");
    array.release(&array);
    schema.release(&schema);
  }
  ArrowSchema schema{};
  require(cugeo_geometry_cudf_table_export_geometry_arrow(retained, 0, &schema, nullptr, &diag),
          diag, "source metadata after context release");
  expect(std::string_view{schema.format} == "Z" && std::string_view{schema.name} == "boundary",
         "mixed polygonal export selects member-preserving encoded layout");
  schema.release(&schema);
  ArrowArray array{};
  require(cugeo_geometry_cudf_table_export_geometry_arrow(retained, 0, &schema, &array, &diag),
          diag, "source host export after context release");
  ArrowSchema invalid{};
  ArrowArray invalid_array{};
  expect(cugeo_geometry_cudf_table_export_geometry_arrow(retained, 99, &invalid, &invalid_array, &diag) ==
             CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT && invalid.release == nullptr && invalid_array.release == nullptr,
         "invalid source export publishes no Arrow owner");
  cugeo_geometry_cudf_table_release(retained);
  auto const* offsets = static_cast<std::int64_t const*>(array.buffers[1]);
  auto const* data = static_cast<std::uint8_t const*>(array.buffers[2]);
  auto const* valid = static_cast<std::uint8_t const*>(array.buffers[0]);
  expect(array.length == static_cast<std::int64_t>(positions.size()), "source export retains occurrence count");
  for (std::size_t i = 0; i < positions.size(); ++i) {
    auto const& wanted = rows[positions[i]];
    bool const present = valid == nullptr || (valid[i / 8] & (1u << (i % 8))) != 0;
    expect(present == wanted.has_value(), "source export retains NULL independently of EMPTY");
    if (wanted) expect(std::vector<std::uint8_t>(data + offsets[i], data + offsets[i + 1]) == *wanted,
                       "source export preserves exact family, parts, rings and EMPTY members");
  }
  array.release(&array);
  schema.release(&schema);
}

// One publication of three geometry columns, through cugeo_geometry_cudf_table_geometry_source
// and cugeo_geometry_cudf_table_gather_geometry: each column keeps its own NULL count apart
// from its EMPTY rows, which decides its nullable flag, its present families
// and, for an all-NULL column, its declared family. arrow_import_waits_test
// counts the publication's waits.
void geometry_publication_nulls(cugeo_geometry_cudf_context* context) {
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> const mixed_xy{1.25, -2.5, 0, 0, nan, nan};
  std::vector<double> const present_xy{5, 6, nan, nan, 7, 8};
  std::uint8_t const mixed_validity{0b101}, no_rows{0};
  std::vector<std::int64_t> const row_offsets{0, 0, 0, 0}, ring_offsets{0};
  Node root;
  root.format = "+s";
  root.length = 3;
  root.buffers = {nullptr};
  auto const point = [&](char const* name, std::vector<double> const& xy, std::uint8_t const* validity,
                         std::int64_t nulls) {
    auto* field = root.add("+w:2", name);
    field->metadata = extension_metadata("geoarrow.point", nullptr);
    field->flags = validity == nullptr ? 0 : ARROW_FLAG_NULLABLE;
    field->length = 3;
    field->null_count = nulls;
    field->buffers = {validity};
    auto* coordinates = field->add("g", "xy");
    coordinates->length = 6;
    coordinates->buffers = {nullptr, xy.data()};
  };
  point("mixed", mixed_xy, &mixed_validity, 1);
  auto* nothing = root.add("+L", "nothing");
  nothing->metadata = extension_metadata("geoarrow.polygon", nullptr);
  nothing->flags = ARROW_FLAG_NULLABLE;
  nothing->length = 3;
  nothing->null_count = 3;
  nothing->buffers = {&no_rows, row_offsets.data()};
  auto* rings = nothing->add("+L", "rings");
  rings->buffers = {nullptr, ring_offsets.data()};
  auto* vertices = rings->add("+s", "vertices");
  vertices->buffers = {nullptr};
  vertices->add("g", "x")->buffers = {nullptr, nullptr};
  vertices->add("g", "y")->buffers = {nullptr, nullptr};
  point("present", present_xy, nullptr, 0);
  root.link();
  auto* source = import_trees(context, {&root}, "NULL, all-NULL and present geometry columns");

  struct Facts final {
    std::string name;
    std::uint32_t nullable;
    std::uint32_t family;
    std::uint32_t present;
    Rows rows;
  };
  auto const p = [](double x, double y) { return std::optional{point_wkb({x, y})}; };
  Facts const mixed{"mixed", 1, CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, {p(1.25, -2.5), std::nullopt, p(nan, nan)}};
  Facts const all_null{"nothing", 1, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 0, {std::nullopt, std::nullopt, std::nullopt}};
  Facts const present{"present", 0, CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, {p(5, 6), p(nan, nan), p(7, 8)}};
  auto const check = [&](cugeo_geometry_cudf_table* table, std::vector<Facts> const& wanted, std::string const& label) {
    auto const rows = wanted.front().rows.size();
    expect(table_info(table).row_count == rows && table_info(table).column_count == wanted.size(),
           label + " keeps its rows and columns");
    std::vector<std::uint64_t> ordinals;
    for (std::size_t i = 0; i < wanted.size(); ++i) {
      auto const info = column_info(table, i);
      auto const kept = kept_geometry(table, i);
      expect(text(info.name) == wanted[i].name && info.nullable == wanted[i].nullable &&
                 info.geometry_family_mask == wanted[i].family &&
                 kept.held && kept.source.present_family_mask == wanted[i].present,
             label + ": " + wanted[i].name + " keeps its own nullable flag and families");
      ordinals.push_back(i);
    }
    if (rows == 0) return;
    auto* selected = select_ok(table, ordinals, row_range(0, rows), label + " rows");
    for (std::size_t i = 0; i < wanted.size(); ++i)
      expect(borrowed_rows(borrow_wide(selected, i), 0) == wanted[i].rows,
             label + ": " + wanted[i].name + " keeps NULL apart from EMPTY");
    cugeo_geometry_cudf_table_release(selected);
  };
  auto diag = diagnostic();
  auto const select = [&](cugeo_geometry_cudf_table* table, std::vector<std::uint64_t> const& ordinals) {
    return [&, table, ordinals] {
      cugeo_geometry_cudf_table* output{};
      require(cugeo_geometry_cudf_table_geometry_source(table, ordinals.data(), ordinals.size(), &output, &diag),
              diag, "geometry source publication");
      return output;
    };
  };
  auto const gather = [&](cugeo_geometry_cudf_table* table, std::vector<std::uint64_t> const& positions) {
    return [&, table, positions] {
      Record const map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
                              .buffers = {{}, raw(positions.empty() ? std::vector<std::uint64_t>{0} : positions)},
                              .length = static_cast<std::int64_t>(positions.size())}}, true};
      auto device = *map.batch();
      device.array = *map.batch()->array.children[0];
      auto const identity = table_info(table);
      cugeo_geometry_cudf_table* output{};
      require(cugeo_geometry_cudf_table_gather_geometry(table, &identity, map.schema()->children[0], &device,
                                          &output, &diag), diag, "geometry gather publication");
      return output;
    };
  };

  auto* reordered = select(source, {2, 0, 1})();
  check(reordered, {present, mixed, all_null}, "reordered geometry source");
  auto* pair = select(reordered, {1, 2})();
  check(pair, {mixed, all_null}, "geometry source of a geometry source");
  cugeo_geometry_cudf_table_release(pair);
  cugeo_geometry_cudf_table_release(reordered);

  auto* gathered = gather(source, {1, 2, 0, 1})();
  check(gathered,
        {{"mixed", 1, CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, {std::nullopt, p(nan, nan), p(1.25, -2.5), std::nullopt}},
         {"nothing", 1, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 0, Rows(4)},
         {"present", 0, CUGEO_GEOMETRY_CUDF_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_FAMILY_POINT, {p(nan, nan), p(7, 8), p(5, 6), p(nan, nan)}}},
        "gathered geometry");
  cugeo_geometry_cudf_table_release(gathered);

  auto* empty = gather(source, {})();
  cugeo_geometry_cudf_table_release(source);
  std::vector<Facts> const none{{"mixed", 1, CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 0, {}},
                                {"nothing", 1, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, 0, {}},
                                {"present", 0, CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 0, {}}};
  check(empty, none, "zero-row gather");
  auto* empty_source = select(empty, {0, 1, 2})();
  check(empty_source, none, "zero-row geometry source");
  cugeo_geometry_cudf_table_release(empty_source);
  cugeo_geometry_cudf_table_release(empty);
}

void paired_geometry_result_admission() {
  namespace sb = cugeo::geometry::cudf::test::stage_builder;
  cugeo::geometry::cudf::test::NativeContext const execution{{.relational_device_bytes = 64 * kMiB,
                                                    .export_device_bytes = 16 * kMiB,
                                                    .pinned_host_bytes = kMiB}};
  auto* const context = execution.value;
  PointTree const left{{std::vector<double>{0, 0}}, 2};
  PointTree const right{{std::vector<double>{3, 4}}, 2};
  Record const positions{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
                                 .buffers = {{}, raw(std::vector<std::uint64_t>{0})}, .length = 1}}, true};
  auto device = *positions.batch();
  device.array = *positions.batch()->array.children[0];
  Owner owner;
  std::array<cugeo_geometry_cudf_geometry_occurrences, 2> maps{};
  std::array<cugeo_geometry_cudf_execution_input, 2> inputs{};
  std::array<cugeo_geometry_cudf_table_column_info, 2> columns{};
  auto diag = diagnostic();
  auto context_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
  require(cugeo_geometry_cudf_context_get_info(context, &context_info, &diag), diag, "paired context info");
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = context_info.device_ordinal;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  access.cuda_context = context_info.cuda_context;
  access.context_identity = context_info.context_identity;
  std::array const points{&left.root, &right.root};
  for (std::size_t side = 0; side < points.size(); ++side) {
    auto* imported = import_trees(context, {points[side]}, "paired Point source");
    std::uint64_t const ordinal = 0;
    cugeo_geometry_cudf_table* retained{};
    require(cugeo_geometry_cudf_table_geometry_source(imported, &ordinal, 1, &retained, &diag), diag,
            "retain paired Point source");
    cugeo_geometry_cudf_table_release(imported);
    auto const info = table_info(retained);
    auto& column = columns[side];
    column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_column_info);
    require(cugeo_geometry_cudf_table_get_column_info(retained, ordinal, &column, &diag), diag, "paired source field");
    auto kept = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_source_geometry_info);
    auto geometry_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
    auto report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
    void* geometry{};
    require(cugeo_geometry_cudf_table_get_source_geometry(retained, ordinal, &kept, &geometry, &geometry_info,
                                           &report, &diag), diag, "paired decoded geometry");
    expect(geometry != nullptr, "paired source exposes its decoded geometry");
    auto geometry_owner_desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
    geometry_owner_desc.state = geometry;
    geometry_owner_desc.release = [](void* value) { cugeo_geometry_cudf_spatial_geometry_release(value); };
    cugeo_geometry_cudf_external_owner* geometry_owner{};
    require(cugeo_geometry_cudf_external_owner_create(&geometry_owner_desc, &geometry_owner, &diag), diag,
            "paired geometry owner");
    auto table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
    table.input_id = bytes("arrow");
    table.row_domain_name = bytes("arrow-rows");
    table.row_count = info.row_count;
    table.table_version = info.table_version;
    table.table_owner = info.table_owner;
    table.row_domain_version = info.row_domain_version;
    table.row_domain_owner = info.row_domain_owner;
    auto sidecar = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_geometry_sidecar_desc);
    sidecar.field_id = column.field_id;
    sidecar.field_name = bytes("geometry");
    sidecar.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
    sidecar.nullable = column.nullable;
    sidecar.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
    sidecar.type_digest = sb::type_digest(sb::geometry(sb::kPointFamily, column.nullable != 0));
    sidecar.family_mask = sb::kPointFamily;
    sidecar.axes = CUGEO_GEOMETRY_CUDF_AXES_XY;
    sidecar.srid = kept.srid;
    sidecar.row_count = info.row_count;
    sidecar.provider_object = geometry;
    sidecar.provider_object_kind = CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY;
    sidecar.provider_object_version = 1;
    sidecar.provider_identity = cugeo::geometry::cudf::test::spatial_provider_digest();
    sidecar.qualification_identity = cugeo::geometry::cudf::test::spatial_qualification_digest();
    sidecar.geometry_version = {geometry_info.identity.hi, geometry_info.identity.lo};
    sidecar.geometry_owner = {92, side + 1};
    sidecar.row_domain_version = info.row_domain_version;
    sidecar.row_domain_owner = info.row_domain_owner;
    sidecar.storage_owner = geometry_owner;
    sidecar.cuda = &access;
    auto provider = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_spatial_table_desc);
    provider.table = &table;
    provider.geometry_count = 1;
    provider.geometries = &sidecar;
    auto& input = inputs[side];
    input = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execution_input);
    require(cugeo_geometry_cudf_table_import_provider_spatial(context, &provider, &input.table, &diag), diag,
            "bind the paired program's decoded input");
    cugeo_geometry_cudf_external_owner_release(geometry_owner);
    input.input_id = table.input_id;
    input.table_version = info.table_version;
    input.table_owner = info.table_owner;
    auto& map = maps[side];
    map = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_geometry_occurrences);
    map.source = retained;
    map.source_ordinal = ordinal;
    map.source_row_count = info.row_count;
    map.source_owner = info.table_owner;
    map.source_version = info.table_version;
    map.source_row_domain_owner = info.row_domain_owner;
    map.source_row_domain_version = info.row_domain_version;
    map.row_count = 1;
    map.row_domain_version = {91, 1};
    map.row_domain_owner = {91, 2};
    map.schema = positions.schema()->children[0];
    map.array = &device;
    map.storage_owner = owner.value;
  }

  auto build = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_build_identity_info);
  require(cugeo_geometry_cudf_get_build_identity((const uint8_t*)CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64, &build, &diag),
          diag, "paired program build identity");
  std::array const ceilings{context_info.input_device_bytes, context_info.spatial_device_bytes,
                            context_info.relational_device_bytes, context_info.export_device_bytes};
  std::array<cugeo_geometry_cudf_memory_envelope, 4> envelopes{};
  for (std::size_t i = 0; i < envelopes.size(); ++i) {
    envelopes[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_memory_envelope);
    envelopes[i].domain = static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDF_MEMORY_INPUT + i);
    envelopes[i].bytes = ceilings[i];
  }

  enum class ResultExpression { distance, wrapped_distance, float_intersects };
  for (auto const& [expression, expected, name] :
       {std::tuple{ResultExpression::distance, 5.0, "mapped Distance"},
        std::tuple{ResultExpression::wrapped_distance, 5.0, "Float64 expression around Distance"},
        std::tuple{ResultExpression::float_intersects, 2.0, "Float64 result from Intersects"}}) {
    std::string const label{name};
    sb::StageProgramBuilder b;
    b.set_backend_digest(build.complete_backend_digest);
    auto numbered = [&](std::size_t side, std::uint32_t field) {
      auto const& column = columns[side];
      auto const read = b.read("arrow", "arrow-rows",
                               {{field, "geometry", sb::binary(column.nullable != 0), column.field_id}});
      inputs[side].read_id = read;
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_WINDOW, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const rank_type = sb::int64(false);
      auto const windowed = b.window(read, {}, {},
                                     {{CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, {}, {field + 1, "rank", rank_type}}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const geometry = sb::geom_from_wkb(b, b.field_in(windowed, field), sb::kPointFamily);
      return b.project(windowed, {geometry, b.field_in(windowed, field + 1)},
                       {{field + 2, "geometry", b.occurrence_type(geometry)},
                        {field + 3, "rank", rank_type}});
    };
    auto const left_ranked = numbered(0, 10);
    auto const right_ranked = numbered(1, 20);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const equal = sb::compare(b, "core:equal", "int64",
                                   {b.field_in(left_ranked, 13), b.field_in(right_ranked, 23)});
    auto const joined = b.join(left_ranked, right_ranked, equal);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const lhs = b.field_in(joined, 12);
    auto const rhs = b.field_in(joined, 22);
    auto const floating = [&](double value) {
      return b.literal(sb::float64(false), true, sb::float_bits(value));
    };
    std::uint64_t value;
    if (expression == ResultExpression::float_intersects) {
      auto const intersects = sb::spatial_predicate(b, "spatial:intersects", lhs, rhs);
      auto const yes = floating(1.0);
      auto const no = floating(2.0);
      value = b.call("core:case_when", "searched_float64", {intersects, yes, no}, sb::float64(false));
    } else {
      auto const distance = sb::distance(b, lhs, rhs);
      value = expression == ResultExpression::distance
                  ? distance
                  : b.call("core:divide", "float64_nonzero_literal", {distance, floating(1.0)},
                           sb::float64(true));
    }
    b.result(b.project(joined, {value}, {{30, "value", b.occurrence_type(value)}}));
    cugeo_geometry_cudf_program* program{};
    require(cugeo_geometry_cudf_program_compile_records(context, &b.finish(), &program, &diag), diag,
            label + ": compile");
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_program_info);
    require(cugeo_geometry_cudf_program_get_info(program, &info, &diag), diag, label + ": program info");
    auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_execute_desc);
    desc.inputs = inputs.data();
    desc.input_count = inputs.size();
    desc.envelopes = envelopes.data();
    desc.envelope_count = envelopes.size();
    desc.expected_program_identity = info.program_identity;
    desc.result_version = {1, 2};
    desc.result_owner = {3, 4};
    desc.result_row_domain_version = {5, 6};
    desc.result_row_domain_owner = {7, 8};
    desc.result_contract.algorithm = CUGEO_GEOMETRY_CUDF_DIGEST_SHA256;
    desc.result_contract.result_contract = info.result_contract_digest;
    desc.result_contract.physical_program_seal = info.physical_program_seal;

    auto execute = [&](bool mapped, cugeo_geometry_cudf_status wanted) {
      for (std::size_t side = 0; side < inputs.size(); ++side)
        inputs[side].geometry_occurrences = mapped ? &maps[side] : nullptr;
      cugeo_geometry_cudf_result* result{};
      auto const status = cugeo_geometry_cudf_execute(context, program, &desc, &result, &diag);
      if (wanted != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        expect(status == wanted && diag.status == wanted && result == nullptr,
               label + ": reject the mapped result shape without publishing a result, status " +
                   std::to_string(status));
        return;
      }
      require(status, diag, label + ": execute");
      auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_column_layout);
      auto layout = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_table_layout);
      layout.columns = &column;
      layout.column_count = 1;
      require(cugeo_geometry_cudf_result_get_host_layout(result, &layout, &diag), diag, label + ": host layout");
      expect(layout.row_count == 1 && column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                 column.values_bytes == sizeof(double) && column.validity_bytes <= 1,
             label + ": one Float64 value");
      double actual{};
      std::uint8_t validity{};
      auto output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_column_desc);
      output.field_id = column.field_id;
      output.logical_type = column.logical_type;
      output.layout = column.layout;
      output.nullable = column.nullable;
      output.type_digest = column.type_digest;
      output.field_name = column.field_name;
      output.row_count = column.row_count;
      output.values = &actual;
      output.values_bytes = sizeof(actual);
      output.validity = column.validity_bytes == 0 ? nullptr : &validity;
      output.validity_bytes = column.validity_bytes;
      auto host = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_table_desc);
      host.shape = layout.shape;
      host.row_count = layout.row_count;
      host.columns = &output;
      host.column_count = 1;
      require(cugeo_geometry_cudf_result_to_host(result, &host, &diag), diag, label + ": to host");
      expect((column.validity_bytes == 0 || (validity & 1u) != 0) && actual == expected,
             label + ": expected non-NULL value");
      cugeo_geometry_cudf_result_release(result);
    };
    if (expression == ResultExpression::distance) {
      execute(true, CUGEO_GEOMETRY_CUDF_SUCCESS);
    } else {
      execute(false, CUGEO_GEOMETRY_CUDF_SUCCESS);
      execute(true, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
    }
    cugeo_geometry_cudf_program_release(program);
  }
  for (auto const& input : inputs) cugeo_geometry_cudf_table_release(input.table);
  for (auto const& map : maps) cugeo_geometry_cudf_table_release(map.source);
}

void geometry_occurrence_maps(cugeo_geometry_cudf_context* context) {
  retained_source_exports();
  retained_source_exports(true);
  retained_source_exports(true, true);
  geometry_publication_nulls(context);

  auto const nan = std::numeric_limits<double>::quiet_NaN();
  PointTree const tree{{std::vector<double>{1.25, -2.5}, std::nullopt,
                         std::vector<double>{nan, nan}}, 2};
  auto* source = import_trees(context, {&tree.root}, "geometry map source");
  auto expected = table_info(source);
  std::vector<std::uint64_t> const positions{2, 0, 2, UINT64_MAX, 1};
  Record const map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
                           .buffers = {{}, raw(positions)}, .length = 5}}, true};
  auto device = *map.batch();
  device.array = *map.batch()->array.children[0];
  auto const* schema = map.schema()->children[0];
  auto diag = diagnostic();
  auto refused = [&](cugeo_geometry_cudf_table* input, cugeo_geometry_cudf_table_info const& identity, ArrowDeviceArray const& rows,
                     cugeo_geometry_cudf_status wanted, std::optional<cugeo_geometry_cudf_status> validation_status = std::nullopt) {
    auto* output = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
    auto const status = cugeo_geometry_cudf_table_gather_geometry(input, &identity, schema, &rows, &output, &diag);
    expect(status == wanted && diag.status == wanted && output == nullptr, "invalid geometry map publishes nothing: status " +
           std::to_string(status) + " expected " + std::to_string(wanted) + ": " + diag.message);
    auto const checked = cugeo_geometry_cudf_table_validate_geometry_occurrences(input, &identity, 0, schema, &rows, &diag);
    auto const expected_status = validation_status.value_or(wanted);
    expect(checked == expected_status && diag.status == expected_status,
           "geometry occurrence validation status " + std::to_string(checked) +
               " expected " + std::to_string(expected_status) + ": " + diag.message);
  };
  for (auto changed : {0, 1, 2, 3, 4, 5}) {
    auto wrong = expected;
    if (changed == 0) ++wrong.table_owner.lo;
    if (changed == 1) ++wrong.table_version.lo;
    if (changed == 2) ++wrong.row_domain_owner.lo;
    if (changed == 3) ++wrong.row_domain_version.lo;
    if (changed == 4) ++wrong.row_count;
    if (changed == 5) ++wrong.column_count;
    refused(source, wrong, device, CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  auto wrong_header = expected;
  wrong_header.struct_size = 0;
  refused(source, wrong_header, device, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  wrong_header = expected;
  wrong_header.reserved[0] = 1;
  refused(source, wrong_header, device, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  auto malformed = device;
  malformed.array.null_count = 1;
  refused(source, expected, malformed, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  malformed = device;
  malformed.array.length = -1;
  refused(source, expected, malformed, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  malformed = device;
  malformed.array.offset = std::numeric_limits<std::int64_t>::max();
  refused(source, expected, malformed, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  Record const bad_map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
                               .buffers = {{}, raw(std::vector<std::uint64_t>{3})}, .length = 1}}, true};
  auto outside = *bad_map.batch();
  outside.array = *bad_map.batch()->array.children[0];
  refused(source, expected, outside, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  Record const host_map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
                                .buffers = {{}, raw(std::vector<std::uint64_t>{0})}, .length = 1}}, false};
  auto host = *host_map.batch();
  host.array = *host_map.batch()->array.children[0];
  refused(source, expected, host, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  auto wrong_device = device;
  ++wrong_device.device_id;
  refused(source, expected, wrong_device, CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH);

  for (auto const count : {37, 131, 65537}) {
    std::array<std::uint64_t, 4> const allowed{0, 1, 2, UINT64_MAX};
    std::vector<std::uint64_t> indices(count);
    for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = allowed[i % allowed.size()];
    for (auto const last : {UINT64_MAX, std::uint64_t{3}, std::uint64_t{1} << 32,
                            std::uint64_t{1} << 63, UINT64_MAX - 1}) {
      indices.back() = last;
      Record const selection{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
          .buffers = {{}, raw(indices)}, .length = count}}, true};
      auto rows = *selection.batch();
      rows.array = *selection.batch()->array.children[0];
      auto const status = cugeo_geometry_cudf_table_validate_geometry_occurrences(source, &expected, 0,
          selection.schema()->children[0], &rows, &diag);
      auto const wanted = std::find(allowed.begin(), allowed.end(), last) != allowed.end()
                              ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
      expect(status == wanted && diag.status == wanted,
             "native occurrence bounds match the explicit allowed position set");
    }
  }
  auto sliced = device;
  sliced.array.offset = 1;
  --sliced.array.length;
  require(cugeo_geometry_cudf_table_validate_geometry_occurrences(source, &expected, 0, schema, &sliced, &diag),
          diag, "validate sliced original positions");
  void const* misaligned_buffers[]{nullptr, static_cast<std::byte const*>(device.array.buffers[1]) + 1};
  auto misaligned = device;
  misaligned.array.buffers = misaligned_buffers;
  --misaligned.array.length;
  expect(cugeo_geometry_cudf_table_validate_geometry_occurrences(source, &expected, 0, schema, &misaligned, &diag) ==
             CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "a misaligned device map is refused before a device read");
  expect(cugeo_geometry_cudf_table_validate_geometry_occurrences(source, &expected, 1, schema, &device, &diag) ==
             CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "validation checks the physical source ordinal");

  PointTree srid{{std::vector<double>{1, 2}, std::nullopt, std::vector<double>{nan, nan}}, 2};
  std::string_view const srid_metadata = R"({"crs":"4326","crs_type":"srid"})";
  srid.root.children[0]->metadata = extension_metadata("geoarrow.point", &srid_metadata);
  srid.root.link();
  auto* labelled = import_trees(context, {&srid.root}, "SRID Point map source");
  auto const labelled_identity = table_info(labelled);
  cugeo_geometry_cudf_table* gathered{};
  require(cugeo_geometry_cudf_table_gather_geometry(labelled, &labelled_identity, schema,
                                     &device, &gathered, &diag), diag, "known CRS geometry gather");
  auto const labelled_info = column_info(gathered, 0);
  expect(labelled_info.geometry_srid == 4326 && text(labelled_info.geometry_crs) == R"("EPSG:4326")" &&
             labelled_info.geometry_crs_format == CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON,
         "direct gather retains the known authority declaration");
  cugeo_geometry_cudf_table_release(gathered);
  cugeo_geometry_cudf_table_release(labelled);

  std::vector<std::int64_t> const line_offsets{0, 2};
  std::vector<double> const ordinates{0, 1};
  Node line;
  line.format = "+s";
  line.length = 1;
  line.buffers = {nullptr};
  auto* string = line.add("+L", "geometry");
  string->metadata = extension_metadata("geoarrow.linestring", nullptr);
  string->length = 1;
  string->buffers = {nullptr, line_offsets.data()};
  auto* vertices = string->add("+s", "vertices");
  vertices->length = 2;
  vertices->buffers = {nullptr};
  for (auto const* name : {"x", "y"}) {
    auto* ordinate = vertices->add("g", name);
    ordinate->length = 2;
    ordinate->buffers = {nullptr, ordinates.data()};
  }
  line.link();
  auto* line_source = import_trees(context, {&line}, "LineString map source");
  Record const line_map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
      .buffers = {{}, raw(std::vector<std::uint64_t>{0, 0, UINT64_MAX})}, .length = 3}}, true};
  auto line_rows = *line_map.batch();
  line_rows.array = *line_map.batch()->array.children[0];
  auto const line_identity = table_info(line_source);
  require(cugeo_geometry_cudf_table_gather_geometry(line_source, &line_identity, schema, &line_rows, &gathered, &diag),
          diag, "LineString occurrence map");
  auto* line_selected = select_ok(gathered, {0}, row_range(0, 3), "read gathered LineStrings");
  std::vector<std::uint8_t> line_wkb{1, 2, 0, 0, 0, 2, 0, 0, 0};
  auto const line_xy = raw(std::vector<double>{0, 0, 1, 1});
  line_wkb.insert(line_wkb.end(), line_xy.begin(), line_xy.end());
  expect(borrowed_rows(borrow_wide(line_selected, 0), 0) == Rows{line_wkb, line_wkb, std::nullopt},
         "LineString gather preserves complete repeated rows and inserted NULL");
  auto const line_validation =
      cugeo_geometry_cudf_table_validate_geometry_occurrences(line_source, &line_identity, 0, schema, &line_rows, &diag);
  expect(line_validation == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE && diag.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
         "paired occurrence validation requires a Point or polygonal source");
  cugeo_geometry_cudf_table_release(line_selected);
  cugeo_geometry_cudf_table_release(gathered);
  cugeo_geometry_cudf_table_release(line_source);

  std::vector<std::int64_t> const payload{42};
  PointTree attributes{{std::vector<double>{1, 2}}, 2};
  auto* attribute = attributes.root.add("l", "payload");
  attribute->length = 1;
  attribute->buffers = {nullptr, payload.data()};
  attributes.root.link();
  auto* unqualified = import_trees(context, {&attributes.root}, "geometry and attribute map source");
  refused(unqualified, table_info(unqualified), device, CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  cugeo_geometry_cudf_table_release(unqualified);

  cugeo_geometry_cudf_table* output{};
  require(cugeo_geometry_cudf_table_gather_geometry(source, &expected, schema, &device, &output, &diag),
          diag, "gather repeated and NULL-filled geometry occurrences");
  for (auto const rows : {std::numeric_limits<std::int64_t>::max(),
                          std::int64_t{std::numeric_limits<std::int32_t>::max()} + 1}) {
    auto oversized = device;
    oversized.array.length = rows;
    refused(source, expected, oversized, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  }
  cugeo_geometry_cudf_table_release(source);
  auto const output_info = table_info(output);
  expect(output_info.row_count == positions.size(), "gather keeps every occurrence");
  auto const kept = kept_geometry(output, 0);
  expect(kept.held && kept.info.kind == CUGEO_GEOMETRY_CUDA_POINT && kept.info.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
             kept.info.axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY && kept.info.identity.srid == 0,
         "NULL-filled point facts retain point admission");
  auto* selected = select_ok(output, {0}, row_range(0, positions.size()), "read gathered geometry");
  Rows const wanted{point_wkb({nan, nan}), point_wkb({1.25, -2.5}), point_wkb({nan, nan}),
                    std::nullopt, std::nullopt};
  expect(borrowed_rows(borrow_wide(selected, 0), 0) == wanted,
         "gather retains geometry rows after source release");
  cugeo_geometry_cudf_table_release(selected);
  auto empty_map = device;
  empty_map.array.length = 0;
  auto empty_expected = table_info(output);
  cugeo_geometry_cudf_table* empty{};
  require(cugeo_geometry_cudf_table_gather_geometry(output, &empty_expected, schema, &empty_map, &empty, &diag),
          diag, "empty geometry map");
  cugeo_geometry_cudf_table_release(output);
  expect(table_info(empty).row_count == 0 && column_info(empty, 0).geometry_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
         "empty output preserves geometry facts");
  auto empty_identity = table_info(empty);
  cugeo_geometry_cudf_table* empty_again{};
  require(cugeo_geometry_cudf_table_gather_geometry(empty, &empty_identity, schema, &empty_map, &empty_again, &diag),
          diag, "repeat empty geometry map");
  require(cugeo_geometry_cudf_table_validate_geometry_occurrences(empty, &empty_identity, 0, schema, &empty_map, &diag),
          diag, "zero occurrence validation over an empty source");
  cugeo_geometry_cudf_table_release(empty);
  expect(table_info(empty_again).row_count == 0, "repeated empty output retains its type");
  cugeo_geometry_cudf_table_release(empty_again);

  std::vector<std::int64_t> const row_offsets{0, 0, 0}, ring_offsets{0};
  std::uint8_t const validity{1};
  Node root;
  root.format = "+s";
  root.length = 2;
  root.buffers = {nullptr};
  auto* polygon = root.add("+L", "geometry");
  polygon->metadata = extension_metadata("geoarrow.polygon", nullptr);
  polygon->length = 2;
  polygon->null_count = 1;
  polygon->buffers = {&validity, row_offsets.data()};
  auto* rings = polygon->add("+L", "rings");
  rings->buffers = {nullptr, ring_offsets.data()};
  auto* coordinates = rings->add("+s", "vertices");
  coordinates->buffers = {nullptr};
  coordinates->add("g", "x")->buffers = {nullptr, nullptr};
  coordinates->add("g", "y")->buffers = {nullptr, nullptr};
  root.link();
  source = import_trees(context, {&root}, "EMPTY and NULL polygons");
  expected = table_info(source);
  Record const null_map{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
                               .buffers = {{}, raw(std::vector<std::uint64_t>{1, 1})}, .length = 2}}, true};
  auto null_rows = *null_map.batch();
  null_rows.array = *null_map.batch()->array.children[0];
  require(cugeo_geometry_cudf_table_gather_geometry(source, &expected, schema, &null_rows, &output, &diag),
          diag, "NULL-only Polygon occurrence map");
  cugeo_geometry_cudf_table_release(source);
  selected = select_ok(output, {0}, row_range(0, 2), "read NULL-only polygons");
  expect(borrowed_rows(borrow_wide(selected, 0), 0) == Rows{std::nullopt, std::nullopt},
         "NULL-only Polygon output retains both occurrences without coordinates");
  cugeo_geometry_cudf_table_release(selected);
  cugeo_geometry_cudf_table_release(output);

  {
    cugeo::geometry::cudf::test::NativeContext limited{{.maximum_rows = 1, .pinned_host_bytes = kMiB}};
    PointTree singleton{{std::vector<double>{1, 2}}, 2};
    auto* limited_source = import_trees(limited.value, {&singleton.root}, "row-limited map source");
    Record const repeated{{Field{.format = "L", .name = "position", .metadata = {}, .nullable = false,
                                 .buffers = {{}, raw(std::vector<std::uint64_t>{0, 0})}, .length = 2}}, true};
    auto repeat = *repeated.batch();
    repeat.array = *repeated.batch()->array.children[0];
    refused(limited_source, table_info(limited_source), repeat, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
    cugeo_geometry_cudf_table_release(limited_source);
  }

  PointTree misplaced{{std::vector<double>{1, 2}, std::nullopt}, 2};
  Record const coordinate_record{{Field{.format = "g", .name = "xy", .metadata = {}, .nullable = false,
                                  .buffers = {{}, raw(misplaced.values)}, .length = 4}}, true};
  misplaced.root.children[0]->children[0]->buffers[1] =
      coordinate_record.batch()->array.children[0]->buffers[1];
  misplaced.root.link();
  cugeo_geometry_cudf_table* invalid{};
  auto const status = import_tree(context, misplaced.root, true, &invalid, &diag);
  expect(status == CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH && invalid == nullptr,
         "a CUDA geometry with a host validity mask publishes nothing");
}

// Runs `step` and prints its wall time, so that a sanitizer entry's time is
// attributed to its steps.
template <typename Step>
void timed(char const* name, Step&& step) {
  auto const start = std::chrono::steady_clock::now();
  step();
  std::cout << "[step " << name << "] "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
            << " s" << std::endl;
}

// A host geoarrow.point column of two rows with the coordinate arrays `axes`
// (x, y and, with three, z).
std::unique_ptr<Node> point_tree(std::span<std::vector<double> const> axes) {
  static constexpr char const* kNames[] = {"x", "y", "z"};
  auto root = std::make_unique<Node>();
  root->format = "+s";
  root->length = 2;
  root->buffers = {nullptr};
  auto* field = root->add("+s", "geometry");
  field->metadata = extension_metadata("geoarrow.point", nullptr);
  field->length = 2;
  field->buffers = {nullptr};
  for (std::size_t axis = 0; axis < axes.size(); ++axis) {
    auto* child = field->add("g", kNames[axis]);
    child->length = 2;
    child->buffers = {nullptr, axes[axis].data()};
  }
  root->link();
  return root;
}

// `call` on a thread bound to the context's input stream, which then
// unbinds it.
template <class Call>
cugeo_geometry_cudf_status bound(cugeo_geometry_cudf_context* context, Call&& call) {
  auto diag = diagnostic();
  require(cugeo_geometry_cudf_context_bind_input_stream(context, 1, &diag), diag, "bind the input stream");
  auto const status = call();
  require(cugeo_geometry_cudf_context_bind_input_stream(context, 0, &diag), diag, "unbind the input stream");
  return status;
}

// The owned device peak of the context's spatial child.
std::uint64_t spatial_peak(cugeo_geometry_cudf_context* context) {
  auto diag = diagnostic();
  cugeo_geometry_cuda_context* spatial = nullptr;
  require(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(context, &spatial, &diag), diag,
          "borrow the spatial child");
  auto info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
  auto spatial_diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  expect(cugeo_geometry_cuda_context_get_memory_info(spatial, &info, &spatial_diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
         "spatial child memory");
  return info.owned_device_peak_bytes;
}

// A thread bound to the input stream creates no spatial geometry: GeoArrow
// imports, XY and XYZ, and native GeoParquet reads, XY and XYZ, whole and
// of no rows (which normalizes and retains nothing), are
// CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH there before the spatial child owns
// any byte, and succeed unbound. `context` has created no geometry yet.
void bound_input_stream(cugeo_geometry_cudf_context* context, std::string const& fixtures) {
  std::vector<std::vector<double>> const axes{{1, 2}, {3, 4}, {5, 6}};
  std::vector<std::unique_ptr<Node>> imports;
  for (std::size_t dims : {2, 3})
    imports.push_back(point_tree(std::span{axes}.first(dims)));
  std::vector<cugeo_geometry_cudf_parquet_source*> sources;
  cugeo_geometry_cudf_bytes columns[]{bytes("geom")};
  auto projection = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_projection);
  projection.input_id = bytes("n");
  projection.row_domain_name = bytes("rows");
  projection.columns = columns;
  projection.column_count = 1;
  for (char const* name : {"point-XY.parquet", "point-XYZ.parquet"}) {
    auto const path = fixtures + "/" + name;
    auto source_desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_source_desc);
    source_desc.path = bytes(path);
    auto diag = diagnostic();
    sources.push_back(nullptr);
    require(cugeo_geometry_cudf_parquet_source_open(context, &source_desc, &sources.back(), &diag), diag, name);
  }
  auto const peak = spatial_peak(context);
  for (bool const unbound : {false, true}) {
    for (std::size_t at = 0; at < imports.size() + 2 * sources.size(); ++at) {
      auto const read = at >= imports.size() ? at - imports.size() : 0;
      auto const label =
          at < imports.size()
              ? std::string{at == 0 ? "XY" : "XYZ"} + " GeoArrow import"
              : std::string{read % 2 == 0 ? "XY" : "XYZ"} + " native GeoParquet read" + (read >= 2 ? " of no rows" : "");
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
      auto range_info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_range_read_info);
      auto call = [&] {
        if (at < imports.size()) return import_tree(context, *imports[at], false, &table, &diag);
        auto* source = sources[read % 2];
        return read < 2 ? cugeo_geometry_cudf_parquet_source_read(source, &projection, &table, &diag)
                        : cugeo_geometry_cudf_parquet_source_read_rows(source, &projection, &range, &table,
                                                                       &range_info, &diag);
      };
      if (unbound) {
        require(call(), diag, label);
        cugeo_geometry_cudf_table_release(table);
        continue;
      }
      auto const status = bound(context, call);
      expect(status == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH && table == nullptr,
             label + " on a bound thread: status " + std::to_string(status));
      expect(spatial_peak(context) == peak, label + " on a bound thread: no spatial geometry created");
    }
  }
  for (auto* source : sources) cugeo_geometry_cudf_parquet_source_release(source);
}

#define TIMED(...) timed(#__VA_ARGS__, [&] { __VA_ARGS__; })

}

int main(int argc, char** argv) {
  if (argc == 3 && std::string_view{argv[1]} == "bound_input_stream") {
    expect(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess, "CUDA runtime");
    Context context;
    bound_input_stream(context.value, argv[2]);
    std::cout << "live_arrow_table_import_test bound_input_stream: " << g_checks << " checks passed\n";
    return 0;
  }
  auto const only = argc == 2 ? std::string_view{argv[1]} : std::string_view{};
  auto const geometry_maps = only == "geometry_maps";
  auto const source_order = only == "geometry_source_order";
  auto const factorization = only == "geometry_factorization";
  auto const past_int32 = only == "offsets_past_int32";
  auto const geoarrow_past_int32 = only == "geoarrow_past_int32";
  auto const view_past_int32 = only == "views_past_int32";
  auto const view_values = only == "view_values";
  auto const coordinates = only == "coordinate_borrow";
  auto const decimals = only == "wide_decimals";
  auto const selection_failure = only == "selection_allocation_failure";
  auto const zero_rows = only == "zero_row_selection";
  auto const stream_order = only == "zero_row_selection_stream_order";
  auto const publication = only == "selection_publication_failures";
  auto const registration = only == "registration_publication_failures";
  // The default run in six parts, for the sanitizer entries: the column
  // imports in three (columns_0..2) and the selections in three
  // (selections_0..2).
  constexpr std::array<std::string_view, 6> kParts{"columns_0", "columns_1", "columns_2",
                                                    "selections_0", "selections_1", "selections_2"};
  auto const part = std::find(kParts.begin(), kParts.end(), only);
  auto const in_part = [&](std::string_view name) { return only.empty() || only == name; };
  if (argc != 1 && part == kParts.end() && !past_int32 && !decimals && !zero_rows && !stream_order && !publication &&
      !registration && !selection_failure && !geoarrow_past_int32 && !view_past_int32 &&
      !view_values && !coordinates && !geometry_maps && !factorization && !source_order) {
    std::cerr << "usage: live_arrow_table_import_test "
                 "[offsets_past_int32|geoarrow_past_int32|views_past_int32|view_values|wide_decimals|zero_row_selection|"
                 "zero_row_selection_stream_order|selection_publication_failures|"
                 "registration_publication_failures|selection_allocation_failure|coordinate_borrow|geometry_maps|geometry_source_order|geometry_factorization|"
                 "columns_0|columns_1|columns_2|selections_0|selections_1|selections_2]\n";
    return 2;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cerr << "live_arrow_table_import_test: no CUDA device\n";
    return 1;
  }
  expect(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess, "CUDA runtime");
  if (source_order) {
    fresh_geometry_source_order();
    fresh_mixed_geometry_columns();
    std::cout << "live_arrow_table_import geometry_source_order: " << g_checks << " checks passed\n";
    return 0;
  }
  if (factorization) {
    Context context;
    geometry_factorization(context.value);
    std::cout << "live_arrow_table_import geometry_factorization: " << g_checks << " checks passed\n";
    return 0;
  }
  if (coordinates) {
    Context context;
    coordinate_borrow(context.value);
    std::cout << "live_arrow_table_import_test coordinate_borrow: " << g_checks << " checks passed\n";
    return 0;
  }
  if (geometry_maps) {
    {
      Context context;
      geometry_factorization(context.value);
      factorization_budget_batches();
      factorization_publication_failures();
    }
    geometry_source_refusal_order();
    mixed_owner_admission();
    paired_geometry_result_admission();
    cugeo::geometry::cudf::test::NativeContext context{{.pinned_host_bytes = kMiB}};
    geometry_occurrence_maps(context.value);
    std::cout << "live_arrow_table_import geometry_maps: " << g_checks << " checks passed\n";
    return 0;
  }
  if (selection_failure) {
    source_selection_allocation_failures();
    std::cout << "live_arrow_table_import_test selection_allocation_failure: " << g_checks
              << " checks passed\n";
    return 0;
  }
  if (decimals) {
    Context context;
    wide_decimals(context.value);
    wide_decimal_bounds(context.value);
    std::cout << "live_arrow_table_import_test wide_decimals: " << g_checks << " checks passed\n";
    return 0;
  }
  if (zero_rows) {
    Context context;
    zero_row_selection(context.value);
    std::cout << "live_arrow_table_import_test zero_row_selection: " << g_checks
              << " checks passed\n";
    return 0;
  }
  if (stream_order) {
    Context context;
    zero_row_selection_stream_order(context.value);
    std::cout << "live_arrow_table_import_test zero_row_selection_stream_order: " << g_checks
              << " checks passed\n";
    return 0;
  }
  if (publication) {
    selection_publication_failures();
    std::cout << "live_arrow_table_import_test selection_publication_failures: " << g_checks
              << " checks passed\n";
    return 0;
  }
  if (registration) {
    registration_publication_failures();
    std::cout << "live_arrow_table_import_test registration_publication_failures: " << g_checks
              << " checks passed\n";
    return 0;
  }
  if (view_values) {
    Context context;
    binary_views(context.value);
    std::cout << "live_arrow_table_import_test view_values: " << g_checks << " checks passed\n";
    return 0;
  }
  if (view_past_int32) {
    Context context{8192 * kMiB};
    view_offsets_past_int32(context.value);
    std::cout << "live_arrow_table_import_test views_past_int32: " << g_checks << " checks passed\n";
    return 0;
  }
  if (geoarrow_past_int32) {
    Context context{8192 * kMiB, 1'000'000, 24576 * kMiB};
    geoarrow_offsets_past_int32(context.value, 2112);
    std::cout << "live_arrow_table_import_test geoarrow_past_int32: " << g_checks << " checks passed\n";
    return 0;
  }
  if (past_int32) {
    Context context{5000 * kMiB};
    text_offsets(context.value, 1'100'000'000);
    std::cout << "live_arrow_table_import_test offsets_past_int32: " << g_checks
              << " checks passed\n";
    return 0;
  }
  if (in_part("columns_0")) {
    Context context;
    TIMED(coordinate_borrow(context.value));
    TIMED(crs_and_edges(context.value));
    TIMED(ewkb_srid_scan(context.value));
    TIMED(time_units(context.value));
    TIMED(sliced_large_text(context.value));
    TIMED(host_text_slice_upload(context.value));
  }
  if (in_part("columns_1")) {
    Context context;
    TIMED(validity_words(context.value));
    TIMED(range_failures_by_column_and_batch(context.value));
    TIMED(row_limits(context.value));
    TIMED(view_refusal(context.value));
    TIMED(binary_views(context.value));
    TIMED(binary_view_invalid_spans(context.value));
    TIMED(chars_buffers(context.value));
    TIMED(decimal_null_slots(context.value));
    TIMED(wide_decimals(context.value));
    TIMED(wide_decimal_bounds(context.value));
    TIMED(owner_lifetimes(context.value));
  }
  if (in_part("columns_2")) {
    Context context;
    TIMED(geoarrow_slice_upload(context.value));
    TIMED(geoarrow_empty_batch(context.value));
    TIMED(geoarrow_empty_batch_refusals(context.value));
    TIMED(geoarrow_slice_refusals(context.value));
    TIMED(cuda_geoarrow_unaligned_offsets(context.value));
    TIMED(cuda_text_unaligned_offsets(context.value));
    TIMED(host_text_offsets_refusals(context.value));
  }
  if (in_part("selections_0")) {
    TIMED(mixed_source_allocation_evidence());
    Context context;
    TIMED(source_selection_decimal128(context.value));
    TIMED(ranged_selections(context.value));
    TIMED(ranged_selection_refusals(context.value));
    TIMED(ranged_decoded_selections(context.value));
    TIMED(ranged_selection_aggregates());
    TIMED(text_offsets(context.value, 3));
    for (auto const threshold : {7, 6, 5}) {
      expect(::setenv("LIBCUDF_LARGE_STRINGS_THRESHOLD", std::to_string(threshold).c_str(), 1) ==
                 0,
             "set the large-strings threshold");
      TIMED(text_offsets(context.value, 3, threshold));
      expect(::unsetenv("LIBCUDF_LARGE_STRINGS_THRESHOLD") == 0,
             "unset the large-strings threshold");
    }
    TIMED(geoarrow_kept_decoded(context.value));
  }
  if (in_part("selections_1")) {
    Context context{128 * kMiB, 1'000'000, 256 * kMiB};
    TIMED(geoarrow_offsets_past_int32(context.value, 4));
  }
  if (in_part("selections_2")) {
    TIMED(refusal_waits_for_borrowed_reads());
    TIMED(cuda_geoarrow_tail_slices());
    TIMED(cuda_text_unaligned_assembled_allocations());
    TIMED(text_width_conversion_allocations());
    TIMED(source_selection_allocation_failures());
  }
  std::cout << "live_arrow_table_import_test" << (only.empty() ? "" : " ") << only << ": " << g_checks
            << " checks passed\n";
  return 0;
}
