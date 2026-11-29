// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_arrow_export.hpp"
#include "process_identity.hpp"
#include "result_geoarrow.hpp"
#include "support/failing_resource.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory_resource>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
using namespace cugeo::geometry::cudf::detail;
using cugeo::geometry::cudf::test::FailingResource;

enum class Failure { none, stream_context, stream_context_exhausted, enter,
                     enter_exhausted, first_create, second_create, wait,
                     schema_convert, schema_convert_with_root, admit,
                     device_convert, device_convert_with_root, schema_release,
                     device_release, record, sync, destroy, reservation_release,
                     leave, event_sync, capturing, capture_query, widen };
enum class Malformed { none, device_id, reserved, event, root_length, root_null_count,
                       root_buffers, child_length, child_null_count, child_buffers,
                       validity, value_alias, offsets_alias, chars_alias };
enum class MalformedSchema { none, missing_root, root_format, root_flags,
                             child_format, child_name, child_flags };
struct State {
  Failure failure{Failure::none};
  Malformed malformed{Malformed::none};
  MalformedSchema malformed_schema{MalformedSchema::none};
  std::uint64_t retains{}, releases{}, schemas{}, schema_releases{};
  std::uint64_t devices{}, device_releases{}, admits{}, reservation_releases{};
  std::uint64_t stream_contexts{}, enters{}, leaves{}, creates{}, waits{};
  std::uint64_t records{}, syncs{}, destroys{}, quarantines{}, event_syncs{};
  std::uint64_t exchanges{}, capture_queries{}, relaxed_syncs{}, child_releases{};
  std::uint64_t widens{};
  // With Failure::leave, the context pop that fails: the nth, or every pop when 0.
  std::uint64_t failing_leave{};
  // Contexts pushed and not yet popped.
  std::int64_t pushed{};
  // The Decimal formats the fake libcudf schema conversion wrote.
  std::list<std::string> formats;
  // The calling thread's stream-capture mode as the fake exchange keeps it.
  CUstreamCaptureMode mode{CU_STREAM_CAPTURE_MODE_GLOBAL};
  std::uint64_t admitted_bytes{};
  bool context_quarantined{};
  bool foreign_context{};
  // Set once the test has destroyed the consumer stream 0x789.
  bool consumer_destroyed{};
  // The bound consumer stream, the stream the export waited on the
  // conversion, and whether the consumer stream was synchronized while the
  // result and the device storage were still held.
  CUstream consumer_stream{reinterpret_cast<CUstream>(0x789)};
  CUstream waited_stream{};
  bool consumer_synced_while_held{};
  CUevent sync_event{reinterpret_cast<CUevent>(0x9876)};
  std::int64_t logical_refs{1};
};
State* active{};

void retain(void* p) noexcept {
  auto* state = static_cast<State*>(p); ++state->retains; ++state->logical_refs;
}
void release_owner(void* p) noexcept {
  auto* state = static_cast<State*>(p); ++state->releases; --state->logical_refs;
}
bool is_quarantined(void*) noexcept { return active->context_quarantined; }
void quarantine(void*) noexcept { ++active->quarantines; active->context_quarantined = true; }
// A consumer stream is read with the result's context current, where
// CU_STREAM_LEGACY names that context's stream.
CUresult get_context(CUstream, CUcontext* out) noexcept {
  ++active->stream_contexts; assert(active->pushed > 0);
  if (active->failure == Failure::stream_context) return CUDA_ERROR_INVALID_VALUE;
  if (active->failure == Failure::stream_context_exhausted) return CUDA_ERROR_OUT_OF_MEMORY;
  *out = reinterpret_cast<CUcontext>(active->foreign_context ? 0xf00d : 0xcafe);
  return CUDA_SUCCESS;
}
CUresult enter(CUcontext c) noexcept {
  ++active->enters; assert(c == reinterpret_cast<CUcontext>(0xcafe));
  if (active->failure == Failure::enter) return CUDA_ERROR_INVALID_CONTEXT;
  if (active->failure == Failure::enter_exhausted) return CUDA_ERROR_OUT_OF_MEMORY;
  ++active->pushed;
  return CUDA_SUCCESS;
}
CUresult leave(CUcontext* out) noexcept {
  ++active->leaves; --active->pushed; *out = reinterpret_cast<CUcontext>(0xcafe);
  return active->failure == Failure::leave &&
             (active->failing_leave == 0 || active->leaves == active->failing_leave)
           ? CUDA_ERROR_INVALID_CONTEXT : CUDA_SUCCESS;
}
CUresult create(CUevent* out) noexcept {
  ++active->creates;
  if (active->failure == Failure::first_create && active->creates == 1)
    return CUDA_ERROR_OUT_OF_MEMORY;
  if (active->failure == Failure::second_create && active->creates == 2)
    return CUDA_ERROR_OUT_OF_MEMORY;
  *out = reinterpret_cast<CUevent>(0x1000 + active->creates); return CUDA_SUCCESS;
}
CUresult event_sync(CUevent event) noexcept {
  ++active->event_syncs; assert(event == active->sync_event);
  assert(active->mode == CU_STREAM_CAPTURE_MODE_RELAXED);
  return active->failure == Failure::event_sync ? CUDA_ERROR_LAUNCH_FAILED : CUDA_SUCCESS;
}
CUresult exchange(CUstreamCaptureMode* mode) noexcept {
  ++active->exchanges; std::swap(*mode, active->mode); return CUDA_SUCCESS;
}
CUresult is_capturing(CUstream stream, CUstreamCaptureStatus* status) noexcept {
  ++active->capture_queries; assert(stream == active->consumer_stream);
  assert(active->pushed > 0);
  if (active->failure == Failure::capture_query) return CUDA_ERROR_INVALID_VALUE;
  *status = active->failure == Failure::capturing ? CU_STREAM_CAPTURE_STATUS_ACTIVE
                                                  : CU_STREAM_CAPTURE_STATUS_NONE;
  return CUDA_SUCCESS;
}
CUresult wait(CUstream stream, CUevent event) noexcept {
  ++active->waits; assert(event == active->sync_event); active->waited_stream = stream;
  return active->failure == Failure::wait ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
CUresult record(CUevent, CUstream stream) noexcept {
  ++active->records;
  assert(!active->consumer_destroyed || stream != reinterpret_cast<CUstream>(0x789));
  return active->failure == Failure::record ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
CUresult sync(CUstream stream) noexcept {
  ++active->syncs;
  assert(!active->consumer_destroyed || stream != reinterpret_cast<CUstream>(0x789));
  if (active->mode == CU_STREAM_CAPTURE_MODE_RELAXED) ++active->relaxed_syncs;
  if (stream == active->consumer_stream && active->releases == 0 &&
      active->device_releases == 0)
    active->consumer_synced_while_held = true;
  return active->failure == Failure::sync ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}
CUresult destroy(CUevent) noexcept {
  ++active->destroys;
  return active->failure == Failure::destroy ? CUDA_ERROR_INVALID_HANDLE : CUDA_SUCCESS;
}

void raw_schema_release(ArrowSchema* root) {
  ++active->schema_releases;
  assert(root->flags == (active->malformed_schema == MalformedSchema::root_flags ? 8 : 0));
  for (std::int64_t i = 0; i < root->n_children; ++i) {
    assert(root->children[i]->metadata == nullptr);
    auto const original_flags = i == 0 && active->malformed_schema == MalformedSchema::child_flags ? 8 : 0;
    assert(root->children[i]->flags == original_flags);
    delete root->children[i];
  }
  delete[] root->children;
  root->release = nullptr;
}
// As nanoarrow: a child owns its buffer list, and the root releases each
// child still in it and frees every child slot.
void raw_child_release(ArrowArray* child) {
  ++active->child_releases;
  delete[] child->buffers;
  child->release = nullptr;
}
void raw_device_release(ArrowArray* root) {
  ++active->device_releases;
  for (std::int64_t i = 0; i < root->n_children; ++i) {
    if (root->children[i]->release != nullptr) root->children[i]->release(root->children[i]);
    delete root->children[i];
  }
  delete[] root->children;
  delete[] root->buffers;
  root->release = nullptr;
}
cugeo_geometry_cudf_status to_schema(::cudf::table_view const& table,
                       std::span<cugeo::geometry::cudf::detail::NativeArrowColumnSchema const> names,
                       NativeArrowSchemaRoot* out) noexcept {
  ++active->schemas; *out = {};
  if (active->failure == Failure::schema_convert) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  if (active->malformed_schema == MalformedSchema::missing_root) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  try {
    auto* root = new ArrowSchema{};
    root->format = "+s"; root->n_children = table.num_columns();
    root->release = raw_schema_release;
    if (root->n_children != 0) root->children = new ArrowSchema*[root->n_children];
    for (std::int64_t i = 0; i < root->n_children; ++i) {
      auto* child = new ArrowSchema{};
      auto id = table.column(static_cast<::cudf::size_type>(i)).type().id();
      child->format = id == ::cudf::type_id::BOOL8 ? "b" :
                      id == ::cudf::type_id::INT64 ? "l" :
                      id == ::cudf::type_id::FLOAT64 ? "g" :
                      id == ::cudf::type_id::STRING ? "U" :
                      id == ::cudf::type_id::STRUCT ? "+s" : "i";
      if (id == ::cudf::type_id::DECIMAL64 || id == ::cudf::type_id::DECIMAL128) {
        auto const type = table.column(static_cast<::cudf::size_type>(i)).type();
        child->format = active->formats
          .emplace_back("d:" + std::to_string(names[static_cast<std::size_t>(i)].decimal_precision) +
                        "," + std::to_string(-type.scale()) +
                        (id == ::cudf::type_id::DECIMAL64 ? ",64" : ""))
          .c_str();
      }
      assert(names[static_cast<std::size_t>(i)].name == "name");
      child->name = "name";
      child->release = [](ArrowSchema*) {};
      root->children[i] = child;
    }
    out->value = root;
    switch (active->malformed_schema) {
      case MalformedSchema::root_format: root->format = "+l"; break;
      case MalformedSchema::root_flags: root->flags = 8; break;
      case MalformedSchema::child_format: root->children[0]->format = "g"; break;
      case MalformedSchema::child_name: root->children[0]->name = "other"; break;
      case MalformedSchema::child_flags: root->children[0]->flags = 8; break;
      default: break;
    }
    return active->failure == Failure::schema_convert_with_root
             ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (...) { return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED; }
}
cugeo_geometry_cudf_status release_schema(NativeArrowSchemaRoot* root) noexcept {
  if (active->failure == Failure::schema_release) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  root->value->release(root->value); delete root->value; root->value = nullptr;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status release_device(NativeArrowDeviceRoot* root) noexcept {
  if (active->failure == Failure::device_release) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  root->value->array.release(&root->value->array);
  delete root->value; root->value = nullptr; return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status admit(void*, std::uint64_t bytes, void** out) noexcept {
  ++active->admits; active->admitted_bytes = bytes; *out = nullptr;
  if (active->failure == Failure::admit) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  *out = new int(7); return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status release_reservation(void* p) noexcept {
  ++active->reservation_releases;
  if (active->failure == Failure::reservation_release) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  delete static_cast<int*>(p); return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status to_device(void*, ::cudf::table_view const& table, ::cuda::stream_ref,
                       NativeArrowDeviceRoot* out) noexcept {
  ++active->devices; *out = {};
  assert(active->mode == CU_STREAM_CAPTURE_MODE_RELAXED);
  if (active->failure == Failure::device_convert) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  try {
    auto* device = new ArrowDeviceArray{};
    device->device_id = 2; device->device_type = ARROW_DEVICE_CUDA;
    device->sync_event = &active->sync_event;
    auto& root = device->array;
    root.length = table.num_rows(); root.n_buffers = 1; root.n_children = table.num_columns();
    root.buffers = new void const*[1]{nullptr}; root.release = raw_device_release;
    if (root.n_children != 0) root.children = new ArrowArray*[root.n_children];
    for (std::int64_t i = 0; i < root.n_children; ++i) {
      auto const column = table.column(static_cast<::cudf::size_type>(i));
      auto* child = new ArrowArray{};
      child->length = column.size(); child->null_count = column.null_count();
      auto const strings = column.type().id() == ::cudf::type_id::STRING;
      child->n_buffers = strings ? 3 : 2;
      auto* buffers = new void const*[strings ? 3 : 2];
      buffers[0] = column.null_mask();
      if (strings) {
        // libcudf's zero-row strings: an owned offsets buffer, no chars.
        buffers[1] = column.size() == 0 ? reinterpret_cast<void const*>(0x77)
                                        : column.child(0).head<void>();
        buffers[2] = column.size() == 0 ? nullptr : column.head<void>();
      } else {
        buffers[1] = column.type().id() == ::cudf::type_id::BOOL8 && column.size() != 0
          ? reinterpret_cast<void const*>(0xbeef) : column.head<void>();
      }
      child->buffers = buffers; child->release = raw_child_release;
      root.children[i] = child;
    }
    switch (active->malformed) {
      case Malformed::device_id: device->device_id = 3; break;
      case Malformed::reserved: device->reserved[1] = 1; break;
      case Malformed::event: device->sync_event = nullptr; break;
      case Malformed::root_length: ++root.length; break;
      case Malformed::root_null_count: root.null_count = 1; break;
      case Malformed::root_buffers: root.buffers[0] = reinterpret_cast<void*>(1); break;
      case Malformed::child_length: ++root.children[0]->length; break;
      case Malformed::child_null_count: ++root.children[0]->null_count; break;
      case Malformed::child_buffers: root.children[0]->n_buffers = 1; break;
      case Malformed::validity:
        const_cast<void const**>(root.children[0]->buffers)[0] =
          reinterpret_cast<void*>(0xdead); break;
      case Malformed::value_alias:
        const_cast<void const**>(root.children[0]->buffers)[1] =
          reinterpret_cast<void*>(0xdead); break;
      case Malformed::offsets_alias:
        // A zero-row column's offsets are owned: only their absence is wrong.
        const_cast<void const**>(root.children[0]->buffers)[1] =
          root.length == 0 ? nullptr : reinterpret_cast<void*>(0xdead); break;
      case Malformed::chars_alias:
        const_cast<void const**>(root.children[0]->buffers)[2] =
          reinterpret_cast<void*>(0xdead); break;
      case Malformed::none: break;
    }
    out->value = device;
    return active->failure == Failure::device_convert_with_root
             ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (...) { return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED; }
}

// The fake widened values of a column: its values address plus 0x100000.
void const* widened_values(void const* values) {
  return reinterpret_cast<void const*>(reinterpret_cast<std::uintptr_t>(values) + 0x100000);
}
cugeo_geometry_cudf_status widen(void* reservation, ::cudf::column_view const& column, ::cuda::stream_ref,
                   void const** out) noexcept {
  ++active->widens; *out = nullptr;
  assert(reservation != nullptr && active->mode == CU_STREAM_CAPTURE_MODE_RELAXED);
  assert(column.type().id() == ::cudf::type_id::DECIMAL64 && column.size() != 0);
  if (active->failure == Failure::widen) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  *out = widened_values(column.head<void>());
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

NativeArrowExportOps ops(bool bool_patch = true) {
  return {bool_patch, is_quarantined, get_context, wait, enter, leave, create,
          record, sync, destroy, admit, to_device, release_reservation,
          {to_schema, nullptr, release_schema, release_device}, quarantine,
          event_sync, exchange, is_capturing, widen};
}

struct Fixture {
  State state;
  std::array<std::uint8_t, 4> name{{'n','a','m','e'}};
  std::vector<::cudf::column_view> cudf_columns;
  ::cudf::table_view table;
  std::vector<ResultColumnRecord> records;
  std::vector<ArrowFieldMetadataSpec> fields;
  std::vector<cugeo_geometry_cudf_column_view> public_columns;
  cugeo_geometry_cudf_table_view public_table{CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view)};
  std::vector<GeoArrowBuffers> geoarrow;
  NativeArrowExportSource source;
  cugeo_geometry_cudf_cuda_consumer consumer{CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_consumer)};

  // A Decimal fixture has scale 1 and `precision`.
  Fixture(std::size_t count = 2, std::uint32_t type = CUGEO_GEOMETRY_CUDF_TYPE_INT32,
          std::uint64_t rows = 7, std::int32_t precision = 0)
      : table(cudf_columns, static_cast<::cudf::size_type>(rows)) {
    auto const strings = type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    auto const decimal = type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
    auto const id = type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ? ::cudf::type_id::BOOL8 :
                    type == CUGEO_GEOMETRY_CUDF_TYPE_INT64 ? ::cudf::type_id::INT64 :
                    type == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 ? ::cudf::type_id::FLOAT64 :
                    decimal && precision > 18 ? ::cudf::type_id::DECIMAL128 :
                    decimal ? ::cudf::type_id::DECIMAL64 :
                    strings ? ::cudf::type_id::STRING : ::cudf::type_id::INT32;
    auto const data_type = decimal ? ::cudf::data_type{id, -1} : ::cudf::data_type{id};
    for (std::size_t i = 0; i < count; ++i) {
      auto values = rows == 0 ? nullptr :
        reinterpret_cast<void const*>(0x1000 + i * 0x1000);
      auto mask = rows == 0 ? nullptr :
        reinterpret_cast<::cudf::bitmask_type const*>(0x4000 + i * 0x1000);
      if (strings) {
        ::cudf::column_view offsets{::cudf::data_type{::cudf::type_id::INT64},
                                  static_cast<::cudf::size_type>(rows + 1),
                                  reinterpret_cast<void const*>(0x8000 + i * 0x1000),
                                  nullptr, 0};
        cudf_columns.emplace_back(::cudf::data_type{id}, static_cast<::cudf::size_type>(rows),
                                  values, mask, rows == 0 ? 0 : 1, 0,
                                  std::vector<::cudf::column_view>{offsets});
        continue;
      }
      cudf_columns.emplace_back(data_type, static_cast<::cudf::size_type>(rows),
                                values, mask, rows == 0 ? 0 : 1, 0);
    }
    table = ::cudf::table_view(cudf_columns, static_cast<::cudf::size_type>(rows));
    for (std::size_t i = 0; i < count; ++i) {
      ResultColumnRecord r{}; r.field_id = 20 + i; r.logical_type = type;
      r.nullable = 1; r.layout = strings ? CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT : CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      r.row_count = rows;
      if (decimal) { r.decimal_precision = precision; r.decimal_scale = 1; }
      if (strings) {
        r.text_offsets = reinterpret_cast<std::uintptr_t>(cudf_columns[i].child(0).head<void>());
        r.text_offsets_bytes = (rows + 1) * sizeof(std::int64_t);
        r.text_chars = reinterpret_cast<std::uintptr_t>(cudf_columns[i].head<void>());
        r.text_chars_bytes = rows == 0 ? 0 : 21;
      } else {
        r.values = reinterpret_cast<std::uintptr_t>(cudf_columns[i].head<void>());
        auto const width = type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ? 1u :
                           type == CUGEO_GEOMETRY_CUDF_TYPE_INT32 ? 4u :
                           decimal && precision > 18 ? 16u : 8u;
        r.values_bytes = rows * width;
      }
      r.validity = reinterpret_cast<std::uintptr_t>(cudf_columns[i].null_mask());
      r.validity_encoding = rows == 0 ? CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID
                                      : CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
      r.validity_bytes = rows == 0 ? 0 : (rows + 7) / 8;
      r.column_owner = {30 + i, 40 + i}; r.column_version = {50 + i, 60 + i};
      records.push_back(r);
      fields.push_back({r.field_id, r.logical_type, r.nullable, name,
                        r.column_owner, r.column_version, r.layout,
                        r.decimal_precision, r.decimal_scale});
      auto c = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_view);
      c.field_id = r.field_id; c.logical_type = r.logical_type; c.nullable = r.nullable;
      c.layout = r.layout;
      c.field_name = cugeo_geometry_cudf_bytes{name.data(), name.size()}; c.row_count = rows;
      c.values = reinterpret_cast<void const*>(r.values);
      c.values_bytes = r.values_bytes;
      c.text_offsets = reinterpret_cast<std::int64_t const*>(r.text_offsets);
      c.text_offsets_bytes = r.text_offsets_bytes;
      c.text_chars = reinterpret_cast<std::uint8_t const*>(r.text_chars);
      c.text_chars_bytes = r.text_chars_bytes;
      c.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
      c.validity.encoding = r.validity_encoding;
      c.validity.data = reinterpret_cast<void const*>(r.validity);
      c.validity.byte_length = r.validity_bytes;
      c.column_owner = r.column_owner; c.column_version = r.column_version;
      public_columns.push_back(c);
    }
    public_table.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION; public_table.row_count = rows;
    public_table.column_count = count;
    public_table.columns = count == 0 ? nullptr : public_columns.data();
    source.common = {cugeo::geometry::cudf::detail::current_process_id(), 2,
                     reinterpret_cast<std::uintptr_t>(reinterpret_cast<CUcontext>(0xcafe)),
                     {71,72}, reinterpret_cast<CUstream>(0x123),
                     reinterpret_cast<CUevent>(0x456), &public_table, &state,
                     retain, release_owner, &state, &state,
                     std::pmr::get_default_resource()};
    source.selected = &table; source.row_count = rows;
    source.columns = records; source.fields = fields;
    consumer.device_ordinal = 2; consumer.cuda_context = source.common.cuda_context;
    consumer.consumer_stream = 0x789; consumer.context_identity = {71,72};
    active = &state;
  }

  // Makes column `index` an all-valid GeoArrow Point XY column: the libcudf
  // placeholder struct beside its separated coordinate buffers.
  void geoarrow_point(std::size_t index) {
    auto const rows = static_cast<::cudf::size_type>(source.row_count);
    cudf_columns[index] = ::cudf::column_view{::cudf::data_type{::cudf::type_id::STRUCT}, rows,
                                            nullptr, nullptr, 0};
    table = ::cudf::table_view(cudf_columns, rows);
    auto& r = records[index];
    r.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY; r.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW;
    r.geometry_type = 1; r.values = 0; r.values_bytes = 0;
    r.validity = 0; r.validity_encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID; r.validity_bytes = 0;
    auto& field = fields[index];
    field.logical_type = r.logical_type; field.layout = r.layout;
    field.geometry_type = r.geometry_type;
    auto& c = public_columns[index];
    c.logical_type = r.logical_type; c.layout = r.layout; c.geometry_type = r.geometry_type;
    c.values = nullptr; c.values_bytes = 0;
    c.validity.encoding = r.validity_encoding; c.validity.data = nullptr;
    c.validity.byte_length = 0;
    geoarrow.assign(records.size(), GeoArrowBuffers{});
    auto& buffers = geoarrow[index];
    buffers.geometry_type = r.geometry_type; buffers.rows = source.row_count;
    buffers.ordinates = 2; buffers.coordinates = source.row_count;
    buffers.ordinate_data[0] = reinterpret_cast<double const*>(0xa000);
    buffers.ordinate_data[1] = reinterpret_cast<double const*>(0xb000);
    source.columns = records; source.fields = fields; source.geoarrow = geoarrow;
  }
};

void success_orders() {
  for (bool array_first : {false, true}) {
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{};
    auto local = ops();
    auto const export_status = export_result_arrow_device_source(
      f.source, &f.consumer, &schema, &array, local);
    assert(export_status == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(f.state.retains == 1 && f.state.admits == 1 && f.state.admitted_bytes == 0);
    assert(schema.children[0]->flags == ARROW_FLAG_NULLABLE);
    assert(schema.children[0]->metadata != nullptr);
    assert(array.sync_event == &f.state.sync_event);
    // api.h: the array root holds the result; the schema root holds none.
    if (array_first) {
      array.array.release(&array.array);
      assert(f.state.releases == 1 && f.state.reservation_releases == 1);
      assert(std::strcmp(schema.format, "+s") == 0 && schema.n_children == 2);
      schema.release(&schema);
    } else {
      schema.release(&schema);
      assert(f.state.releases == 0 && f.state.device_releases == 0);
      array.array.release(&array.array);
    }
    assert(f.state.schema_releases == 1 && f.state.device_releases == 1);
    assert(f.state.reservation_releases == 1 && f.state.releases == 1);
    assert(f.state.quarantines == 0 && f.state.pushed == 0);
  }
}

void concurrent_release() {
  Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
  assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                            local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  std::thread a([&]{ schema.release(&schema); });
  std::thread b([&]{ array.array.release(&array.array); });
  a.join(); b.join();
  assert(f.state.schema_releases == 1 && f.state.device_releases == 1);
  assert(f.state.releases == 1);
}

void duplicate_callbacks_and_retained_owner() {
  {
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto duplicate = schema;
    schema.release(&schema); duplicate.release(&duplicate);
    assert(f.state.schema_releases == 1 && f.state.releases == 0);
    array.array.release(&array.array);
    assert(f.state.releases == 1);
  }
  {
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto duplicate = array;
    array.array.release(&array.array); duplicate.array.release(&duplicate.array);
    assert(f.state.device_releases == 1 && f.state.releases == 1);
    schema.release(&schema);
    assert(f.state.schema_releases == 1 && f.state.releases == 1);
  }
}

// The array root keeps the result the caller released; its release frees it
// while the schema root is still live.
void early_owner_release() {
  Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
  assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                            local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  release_owner(&f.state);
  assert(f.state.logical_refs == 1);
  array.array.release(&array.array);
  assert(f.state.logical_refs == 0);
  schema.release(&schema);
  assert(f.state.logical_refs == 0 && f.state.schema_releases == 1);
}

// A consumer that never releases the schema root, as libcudf's
// arrow_array_container: the array root, and the children moved out of it,
// alone free the export's device storage and the result, bound or unbound,
// and the schema stays readable.
void array_alone_releases_the_result() {
  for (bool bound : {false, true}) {
    for (bool moved_child : {false, true}) {
      Fixture f; FailingResource resource; f.source.common.object_resource = &resource;
      ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
      assert(export_result_arrow_device_source(f.source, bound ? &f.consumer : nullptr,
                                                &schema, &array, local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      release_owner(&f.state);
      ArrowArray moved{};
      if (moved_child) {
        moved = *array.array.children[1];
        array.array.children[1]->release = nullptr;
      }
      array.array.release(&array.array);
      if (moved_child) {
        assert(f.state.logical_refs == 1 && f.state.device_releases == 0);
        moved.release(&moved);
      }
      assert(f.state.device_releases == 1 && f.state.reservation_releases == 1);
      assert(f.state.logical_refs == 0);
      assert(f.state.schema_releases == 0 && f.state.quarantines == 0);
      assert(std::strcmp(schema.format, "+s") == 0 && schema.n_children == 2);
      assert(std::strcmp(schema.children[1]->format, "i") == 0 &&
             std::strcmp(schema.children[1]->name, "name") == 0);
      assert(schema.children[1]->metadata != nullptr && resource.outstanding() != 0);
      schema.release(&schema);
      assert(f.state.schema_releases == 1 && f.state.logical_refs == 0);
      assert(resource.outstanding() == 0);
    }
  }
}

// api.h cugeo_geometry_cudf_cuda_consumer: the Arrow export binds an explicit
// CU_STREAM_LEGACY like any other consumer stream.
void legacy_consumer_stream_binds() {
  Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
  f.consumer.consumer_stream = reinterpret_cast<std::uintptr_t>(CU_STREAM_LEGACY);
  f.state.consumer_stream = CU_STREAM_LEGACY;
  assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                            local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  // api.h bound export: the consumer stream waits on sync_event before the
  // export returns, and the array root's release synchronizes it before the
  // result and the device storage are released.
  assert(f.state.waited_stream == CU_STREAM_LEGACY);
  array.array.release(&array.array);
  assert(f.state.consumer_synced_while_held && f.state.releases == 1);
  schema.release(&schema);
  assert(f.state.schema_releases == 1 && f.state.quarantines == 0);
}

void validation_precedes_operations() {
  Fixture f; auto local = ops(); ArrowSchema schema{}; ArrowDeviceArray array{};
  auto check = [&](cugeo_geometry_cudf_status expected) {
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == expected);
    assert(schema.release == nullptr && array.array.release == nullptr);
    assert(f.state.retains == 0 && f.state.schemas == 0 && f.state.stream_contexts == 0 &&
           f.state.admits == 0 && f.state.enters == 0);
  };
  f.source.common.creator_pid += 1; check(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  f.source.common.creator_pid = current_process_id();
  f.consumer.struct_size -= 1; check(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  f.consumer.struct_size = sizeof(f.consumer); f.consumer.reserved[2] = 1;
  check(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  f.consumer.reserved[2] = 0; f.consumer.context_identity.lo += 1;
  check(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  f.consumer.context_identity.lo -= 1;
  // api.h cugeo_geometry_cudf_cuda_consumer: 0 and CU_STREAM_PER_THREAD are
  // CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT. The fake admits each stream, so a missing guard
  // fails the status assertion.
  auto const explicit_stream = f.consumer.consumer_stream;
  for (auto const stream : {CUstream{}, CU_STREAM_PER_THREAD}) {
    f.consumer.consumer_stream = reinterpret_cast<std::uintptr_t>(stream);
    f.state.consumer_stream = stream;
    check(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  f.consumer.consumer_stream = explicit_stream;
  f.state.consumer_stream = reinterpret_cast<CUstream>(explicit_stream);
  f.records[0].field_id += 1;
  check(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
}

void authentication_near_misses() {
  auto check = [](auto mutate) {
    Fixture f; mutate(f); ArrowSchema schema{}; ArrowDeviceArray array{};
    auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(f.state.retains == 0 && f.state.schemas == 0 &&
           f.state.stream_contexts == 0 && f.state.admits == 0);
  };
  check([](Fixture& f) { ++f.public_table.row_count; });
  check([](Fixture& f) { --f.public_table.column_count; });
  check([](Fixture& f) { f.public_table.columns = nullptr; });
  check([](Fixture& f) { ++f.records[0].row_count; });
  check([](Fixture& f) { f.records[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64; });
  check([](Fixture& f) { ++f.records[0].values; });
  check([](Fixture& f) { ++f.records[0].validity; });
  check([](Fixture& f) { ++f.public_columns[0].field_id; });
  check([](Fixture& f) { ++f.public_columns[0].column_owner.lo; });
  check([](Fixture& f) { ++f.fields[0].column_version.hi; });
  {
    Fixture f;
    ::cudf::column_view offset{::cudf::data_type{::cudf::type_id::INT32}, 7,
      reinterpret_cast<void const*>(0x0ffc),
      reinterpret_cast<::cudf::bitmask_type const*>(0x4000), 1, 1};
    std::vector<::cudf::column_view> columns{offset, f.cudf_columns[1]};
    ::cudf::table_view selected(columns, 7); f.source.selected = &selected;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(f.state.schemas == 0 && f.state.enters == 0);
  }
}

void bool_authority_and_zero_shapes() {
  assert(real_native_arrow_export_ops().bool_export_admitted ==
         (CUGEO_GEOMETRY_CUDF_ARROW_BOOL_PATCH_AUTHORIZED != 0 ||
          CUGEO_GEOMETRY_CUDF_STRICT_TEMPORARY_ROUTING == 0));
  Fixture boolean(1, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN); ArrowSchema schema{}; ArrowDeviceArray array{};
  auto denied = ops(false);
  assert(export_result_arrow_device_source(boolean.source, &boolean.consumer, &schema,
                                            &array, denied) == CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL);
  assert(boolean.state.retains == 0 && boolean.state.schemas == 0 &&
         boolean.state.stream_contexts == 0 && boolean.state.admits == 0);

  for (auto type : {CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64}) {
    Fixture typed(type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ? 2 : 1, type);
    auto allowed = ops(true);
    assert(export_result_arrow_device_source(typed.source, &typed.consumer, &schema,
                                              &array, allowed) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(typed.state.admitted_bytes ==
           (type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ? 132u : 0u));
    schema.release(&schema); array.array.release(&array.array);
  }

  Fixture empty_bool(1, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, 0);
  assert(export_result_arrow_device_source(empty_bool.source, &empty_bool.consumer,
                                            &schema, &array, denied) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(empty_bool.state.admitted_bytes == 0);
  schema.release(&schema); array.array.release(&array.array);

  Fixture zero(0, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 19); auto local = ops();
  assert(export_result_arrow_device_source(zero.source, &zero.consumer, &schema,
                                            &array, local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(schema.n_children == 0 && schema.children == nullptr);
  assert(array.array.n_children == 0 && array.array.children == nullptr);
  schema.release(&schema); array.array.release(&array.array);
}

// Decimal 1..18 exports as decimal64 over its storage unless the export
// forces decimal128, which widens each nonempty column into storage the
// export admits; 19..38 is decimal128 storage either way.
void decimal_widths() {
  for (std::int32_t precision : {1, 18, 19, 38}) {
    for (auto width : {CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128}) {
      for (std::uint64_t rows : {std::uint64_t{0}, std::uint64_t{7}}) {
        Fixture f(2, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, rows, precision);
        for (auto& field : f.fields) field.decimal_width = width;
        auto const widens = precision <= 18 && width == CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128 && rows != 0;
        auto const decimal64 = precision <= 18 && width == CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION;
        auto const format = "d:" + std::to_string(precision) + ",1" + (decimal64 ? ",64" : "");
        ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
        assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                                  local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
        assert(f.state.widens == (widens ? 2u : 0u));
        assert(f.state.admitted_bytes == (widens ? 2u * rows * 16u : 0u));
        for (std::size_t index = 0; index < 2; ++index) {
          assert(schema.children[index]->format == format);
          auto const* values = f.cudf_columns[index].head<void>();
          assert(array.array.children[index]->buffers[1] ==
                 (widens ? widened_values(values) : values));
          assert(array.array.children[index]->buffers[0] == f.cudf_columns[index].null_mask());
        }
        schema.release(&schema); array.array.release(&array.array);
        assert(f.state.reservation_releases == 1 && f.state.logical_refs == 1);

        auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
        assert(export_result_arrow_schema_source(f.source, &schema, local, &diagnostic) ==
               CUGEO_GEOMETRY_CUDF_SUCCESS);
        assert(schema.children[0]->format == format && f.state.admits == 1);
        schema.release(&schema);
      }
    }
  }
  {
    Fixture f(2, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 7, 18);
    for (auto& field : f.fields) field.decimal_width = CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128;
    f.state.failure = Failure::widen;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
    assert(schema.release == nullptr && array.array.release == nullptr);
    assert(f.state.widens == 1 && f.state.devices == 0 && f.state.syncs == 1);
    assert(f.state.reservation_releases == 1 && f.state.schema_releases == 1);
    assert(f.state.quarantines == 0 && f.state.logical_refs == 1);
  }
  {
    Fixture f(1, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 7, 18);
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    local.widen_decimal = nullptr;
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(f.state.retains == 0 && f.state.admits == 0);
  }
  {
    Fixture f(1, CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 7, 18);
    f.fields[0].decimal_width = CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128 + 1;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(f.state.retains == 0 && f.state.admits == 0 && f.state.widens == 0);
  }
}

void aliases_and_logical_nullability() {
  {
    Fixture f;
    std::vector<::cudf::column_view> aliases{f.cudf_columns[0], f.cudf_columns[0]};
    ::cudf::table_view selected(aliases, 7); f.source.selected = &selected;
    f.records[1].values = f.records[0].values;
    f.records[1].validity = f.records[0].validity;
    f.public_columns[1].values = f.public_columns[0].values;
    f.public_columns[1].validity.data = f.public_columns[0].validity.data;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(f.state.admitted_bytes == 0);
    assert(array.array.children[0]->buffers[1] ==
           array.array.children[1]->buffers[1]);
    schema.release(&schema); array.array.release(&array.array);
  }
  {
    Fixture f(2, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
    std::vector<::cudf::column_view> aliases{f.cudf_columns[0], f.cudf_columns[0]};
    ::cudf::table_view selected(aliases, 7); f.source.selected = &selected;
    f.records[1].values = f.records[0].values;
    f.records[1].validity = f.records[0].validity;
    f.public_columns[1].values = f.public_columns[0].values;
    f.public_columns[1].validity.data = f.public_columns[0].validity.data;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops(true);
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(f.state.admitted_bytes == 132);
    schema.release(&schema); array.array.release(&array.array);
  }
  {
    Fixture f(1);
    ::cudf::column_view all_valid{::cudf::data_type{::cudf::type_id::INT32}, 7,
      reinterpret_cast<void const*>(f.records[0].values), nullptr, 0, 0};
    std::vector<::cudf::column_view> columns{all_valid};
    ::cudf::table_view selected(columns, 7); f.source.selected = &selected;
    f.records[0].validity = 0; f.records[0].validity_bytes = 0;
    f.records[0].validity_encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    f.public_columns[0].validity.data = nullptr;
    f.public_columns[0].validity.byte_length = 0;
    f.public_columns[0].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(schema.children[0]->flags == ARROW_FLAG_NULLABLE);
    assert(array.array.children[0]->buffers[0] == nullptr);
    schema.release(&schema); array.array.release(&array.array);
  }
}

void unknown_null_count_requires_a_mask_and_rejects_below_minus_one() {
  {
    Fixture f(1, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN);
    auto const& record = f.records[0];
    ::cudf::column_view unknown{
      ::cudf::data_type{::cudf::type_id::BOOL8}, 7,
      reinterpret_cast<void const*>(record.values),
      reinterpret_cast<::cudf::bitmask_type const*>(record.validity), -1, 0};
    std::vector<::cudf::column_view> columns{unknown};
    ::cudf::table_view selected(columns, 7);
    f.source.selected = &selected;
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    auto local = ops();
    assert(export_result_arrow_device_source(
      f.source, &f.consumer, &schema, &array, local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(array.array.children[0]->null_count == -1);
    schema.release(&schema);
    array.array.release(&array.array);
  }
  for (auto const null_count : {std::int64_t{-2}, std::int64_t{-1}}) {
    Fixture f(1);
    auto const& record = f.records[0];
    auto const* mask = null_count == -1
      ? static_cast<::cudf::bitmask_type const*>(nullptr)
      : reinterpret_cast<::cudf::bitmask_type const*>(record.validity);
    ::cudf::column_view malformed{
      ::cudf::data_type{::cudf::type_id::INT32}, 7,
      reinterpret_cast<void const*>(record.values), mask,
      static_cast<::cudf::size_type>(null_count), 0};
    std::vector<::cudf::column_view> columns{malformed};
    ::cudf::table_view selected(columns, 7);
    f.source.selected = &selected;
    if (mask == nullptr) {
      f.records[0].validity = 0;
      f.records[0].validity_bytes = 0;
      f.records[0].validity_encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
      f.public_columns[0].validity.data = nullptr;
      f.public_columns[0].validity.byte_length = 0;
      f.public_columns[0].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    }
    ArrowSchema schema{};
    ArrowDeviceArray array{};
    auto local = ops();
    assert(export_result_arrow_device_source(
      f.source, &f.consumer, &schema, &array, local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(f.state.retains == 0 && f.state.schemas == 0 && f.state.devices == 0);
  }
}

void embedded_nul_precedes_operations() {
  Fixture f; std::array<std::uint8_t, 4> hostile{{'n', 0, 'm', 'e'}};
  f.fields[0].name = hostile;
  f.public_columns[0].field_name = cugeo_geometry_cudf_bytes{hostile.data(), hostile.size()};
  ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
  assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                            local) == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  assert(f.state.retains == 0 && f.state.schemas == 0 &&
         f.state.stream_contexts == 0 && f.state.admits == 0);
}

void malformed_device_roots_cleanup() {
  for (auto malformed : {Malformed::device_id, Malformed::reserved, Malformed::event,
                         Malformed::root_length, Malformed::root_null_count,
                         Malformed::root_buffers, Malformed::child_length,
                         Malformed::child_null_count, Malformed::child_buffers,
                         Malformed::validity, Malformed::value_alias}) {
    Fixture f; f.state.malformed = malformed; ArrowSchema schema{};
    ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(schema.release == nullptr && array.array.release == nullptr);
    assert(f.state.device_releases == 1 && f.state.schema_releases == 1 &&
           f.state.reservation_releases == 1 && f.state.releases == 1 &&
           f.state.quarantines == 0 && f.state.pushed == 0);
  }
}

void rollback_and_quarantine() {
  for (auto failure : {Failure::stream_context, Failure::stream_context_exhausted,
                       Failure::schema_convert, Failure::schema_convert_with_root,
                       Failure::admit, Failure::enter, Failure::enter_exhausted,
                       Failure::first_create,
                       Failure::second_create, Failure::device_convert,
                       Failure::device_convert_with_root}) {
    Fixture f; f.state.failure = failure; ArrowSchema schema{}; ArrowDeviceArray array{};
    auto local = ops(); auto status = export_result_arrow_device_source(
      f.source, &f.consumer, &schema, &array, local);
    assert(status != CUGEO_GEOMETRY_CUDF_SUCCESS && f.state.releases == 1);
    assert(f.state.quarantines == 0);
    if (failure == Failure::schema_convert_with_root) {
      assert(f.state.schema_releases == 1);
    }
    if (failure == Failure::second_create) assert(f.state.destroys == 1);
    // A driver call the device has no memory for is a resource limit
    // (api.h); another failure judging the consumer's stream or the
    // result's context is a mismatch.
    if (failure == Failure::first_create || failure == Failure::second_create ||
        failure == Failure::stream_context_exhausted ||
        failure == Failure::enter_exhausted) {
      assert(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
    }
    if (failure == Failure::stream_context || failure == Failure::enter) {
      assert(status == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
    }
  }
  // Without a consumer the result's context is first entered after
  // admission: exhaustion there is a resource limit, another failure a
  // mismatch, and either clears the outputs and rolls back without
  // quarantine.
  for (auto failure : {Failure::enter_exhausted, Failure::enter}) {
    Fixture f; f.state.failure = failure; ArrowSchema schema{}; ArrowDeviceArray array{};
    schema.release = [](ArrowSchema*) {};
    array.array.release = [](ArrowArray*) {};
    auto local = ops();
    auto const status =
      export_result_arrow_device_source(f.source, nullptr, &schema, &array, local);
    assert(status == (failure == Failure::enter_exhausted ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
                                                          : CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH));
    assert(schema.release == nullptr && array.array.release == nullptr);
    assert(f.state.enters == 1 && f.state.stream_contexts == 0 && f.state.creates == 0);
    assert(f.state.admits == 1 && f.state.reservation_releases == 1 &&
           f.state.devices == 0 && f.state.schema_releases == f.state.schemas);
    assert(f.state.releases == 1 && f.state.logical_refs == 1 &&
           f.state.quarantines == 0 && f.state.pushed == 0);
  }
  {
    Fixture f; f.state.foreign_context = true; ArrowSchema schema{};
    ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
    assert(f.state.releases == 1 && f.state.admits == 0 && f.state.quarantines == 0);
    assert(f.state.enters == 1 && f.state.leaves == 1);
  }
  {
    Fixture f; f.state.failure = Failure::wait; ArrowSchema schema{}; ArrowDeviceArray array{};
    auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(f.state.quarantines == 1 && f.state.releases == 0 && f.state.pushed == 0);
  }
  for (std::uint64_t failing_leave : {1, 2}) {
    // A failed pop after the consumer stream checks, or after the consumer
    // stream's wait, quarantines.
    Fixture f; f.state.failure = Failure::leave; f.state.failing_leave = failing_leave;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(f.state.waits == failing_leave - 1 && f.state.leaves == failing_leave &&
           f.state.quarantines == 1 && f.state.releases == 0);
  }
  for (auto failure : {Failure::record, Failure::sync, Failure::destroy,
                       Failure::device_release, Failure::reservation_release,
                       Failure::leave}) {
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    f.state.failure = failure;
    array.array.release(&array.array);
    assert(f.state.quarantines == 1 && f.state.releases == 0);
    auto const enters = f.state.enters;
    schema.release(&schema);
    assert(f.state.enters == enters && f.state.releases == 0);
  }
  {
    // A failed schema release leaks only the schema's host storage: the
    // context stays usable and the array root still frees the device
    // storage and the result.
    for (bool array_first : {false, true}) {
      Fixture f; FailingResource resource; f.source.common.object_resource = &resource;
      ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
      assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                                local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      if (array_first) array.array.release(&array.array);
      f.state.failure = Failure::schema_release;
      schema.release(&schema);
      f.state.failure = Failure::none;
      if (!array_first) array.array.release(&array.array);
      assert(schema.release == nullptr && f.state.quarantines == 0);
      assert(f.state.device_releases == 1 && f.state.reservation_releases == 1);
      assert(f.state.releases == 1 && resource.outstanding() != 0);
    }
  }
}

void pmr_failure_sweep() {
  bool reached_success = false;
  std::size_t refused_runs = 0;
  for (std::size_t allowed = 0; allowed < 64 && !reached_success; ++allowed) {
    Fixture f; FailingResource resource(allowed, FailingResource::Refuse::from_then_on); f.source.common.object_resource = &resource;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    auto const status = export_result_arrow_device_source(
      f.source, &f.consumer, &schema, &array, local);
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      schema.release(&schema); array.array.release(&array.array); reached_success = true;
      assert(resource.refusals() == 0);
    } else {
      assert(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && resource.refusals() != 0);
      ++refused_runs;
    }
    assert(resource.outstanding() == 0 && f.state.quarantines == 0);
    assert(f.state.logical_refs == 1 && f.state.schema_releases == f.state.schemas);
  }
  assert(reached_success && refused_runs != 0);
}

// Metadata capture allocates a GeoArrow column's child schemas from the
// object resource after the export retained the result: a refusal there, as
// anywhere else, releases the result, the converted schema root and every
// allocation, without quarantine.
void geoarrow_schema_allocation_failure_sweep() {
  bool refused_in_capture = false;
  bool reached_unrefused = false;
  for (std::size_t allowed = 0; allowed < 64 && !reached_unrefused; ++allowed) {
    Fixture f; f.geoarrow_point(0);
    FailingResource resource(allowed, FailingResource::Refuse::from_then_on);
    f.source.common.object_resource = &resource;
    ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    auto const status = export_result_arrow_device_source(
      f.source, &f.consumer, &schema, &array, local);
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      schema.release(&schema); array.array.release(&array.array);
    }
    if (resource.refusals() == 0) {
      reached_unrefused = true;
      assert(f.state.admits != 0);
    } else {
      assert(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
      refused_in_capture = refused_in_capture || (f.state.schemas != 0 && f.state.admits == 0);
    }
    assert(resource.outstanding() == 0 && f.state.quarantines == 0);
    assert(f.state.logical_refs == 1 && f.state.schema_releases == f.state.schemas);
  }
  assert(reached_unrefused && refused_in_capture);
}

void metadata_only_schema() {
  {
    Fixture f; f.state.context_quarantined = true; ArrowSchema schema{};
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(export_result_arrow_schema_source(f.source, &schema, ops(), &diagnostic) ==
           CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(schema.release == nullptr && f.state.schemas == 1 && f.state.schema_releases == 1 &&
           f.state.logical_refs == 1 && f.state.admits == 0 && f.state.devices == 0);
  }
  {
    Fixture f; ArrowSchema schema{}; auto local = ops();
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(export_result_arrow_schema_source(f.source, &schema, local, &diagnostic) ==
           CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(std::strcmp(schema.format, "+s") == 0 && schema.flags == 0);
    assert(schema.n_children == 2 && schema.children != nullptr);
    for (std::size_t index = 0; index < 2; ++index) {
      auto const& child = *schema.children[index];
      assert(std::strcmp(child.format, "i") == 0 && std::strcmp(child.name, "name") == 0);
      assert(child.flags == ARROW_FLAG_NULLABLE && child.metadata != nullptr);
      auto* blob = child.metadata;
      auto word = [&] {
        std::int32_t value{}; std::memcpy(&value, blob, sizeof(value)); blob += sizeof(value);
        return value;
      };
      auto text = [&] {
        auto const bytes = word(); assert(bytes > 0 && bytes < 128);
        std::string_view value(blob, bytes); blob += bytes; return value;
      };
      assert(word() == 5);
      for (auto const& [key, value] : std::array<std::pair<std::string_view, std::uint64_t>, 5>{{
        {"spatial-cudf.field-id", 20 + index},
        {"spatial-cudf.column-owner-hi", 30 + index},
        {"spatial-cudf.column-owner-lo", 40 + index},
        {"spatial-cudf.column-version-hi", 50 + index},
        {"spatial-cudf.column-version-lo", 60 + index}}}) {
        assert(text() == key);
        assert(text() == std::to_string(value));
      }
    }
    assert(f.state.admits == 0 && f.state.devices == 0 && f.state.creates == 0 &&
           f.state.enters == 0 && f.state.syncs == 0);
    release_owner(&f.state);
    assert(f.state.logical_refs == 1);
    std::thread released([&] { schema.release(&schema); });
    released.join();
    assert(schema.release == nullptr && f.state.logical_refs == 0 &&
           !f.state.context_quarantined);
  }
  {
    Fixture f; ++f.fields[0].column_version.hi; ArrowSchema schema{};
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(export_result_arrow_schema_source(f.source, &schema, ops(), &diagnostic) ==
           CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(schema.release == nullptr && f.state.schemas == 0 && f.state.logical_refs == 1);
  }
  for (auto malformed : {MalformedSchema::missing_root, MalformedSchema::root_format,
                         MalformedSchema::root_flags, MalformedSchema::child_format,
                         MalformedSchema::child_name, MalformedSchema::child_flags}) {
    Fixture f; f.state.malformed_schema = malformed; ArrowSchema schema{};
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(export_result_arrow_schema_source(f.source, &schema, ops(), &diagnostic) ==
           CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(schema.release == nullptr && f.state.logical_refs == 1 &&
           !f.state.context_quarantined && f.state.admits == 0 && f.state.devices == 0);
  }
  for (auto failure : {Failure::schema_convert, Failure::schema_convert_with_root}) {
    Fixture f; f.state.failure = failure; ArrowSchema schema{};
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(export_result_arrow_schema_source(f.source, &schema, ops(), &diagnostic) ==
           (failure == Failure::schema_convert ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE));
    assert(schema.release == nullptr && f.state.logical_refs == 1 &&
           !f.state.context_quarantined && f.state.admits == 0 && f.state.devices == 0);
  }
  for (std::size_t allowed : {0, 2}) {
    Fixture f; FailingResource resource(allowed, FailingResource::Refuse::from_then_on);
    f.source.common.object_resource = &resource; ArrowSchema schema{};
    auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(export_result_arrow_schema_source(f.source, &schema, ops(), &diagnostic) ==
           CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
    assert(schema.release == nullptr && resource.refusals() != 0 &&
           resource.outstanding() == 0 && f.state.logical_refs == 1);
  }
  {
    Fixture f; ArrowSchema schema{}; auto diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    assert(export_result_arrow_schema_source(f.source, &schema, ops(), &diagnostic) ==
           CUGEO_GEOMETRY_CUDF_SUCCESS);
    f.state.failure = Failure::schema_release;
    schema.release(&schema);
    assert(schema.release == nullptr && f.state.context_quarantined &&
           f.state.logical_refs == 2 && f.state.devices == 0);
  }
}

void output_overlap() {
  Fixture f; alignas(ArrowDeviceArray) std::array<std::byte, 512> storage{};
  auto* schema = reinterpret_cast<ArrowSchema*>(storage.data());
  auto* array = reinterpret_cast<ArrowDeviceArray*>(storage.data() + 8);
  schema->release = reinterpret_cast<void (*)(ArrowSchema*)>(1);
  array->array.release = reinterpret_cast<void (*)(ArrowArray*)>(1);
  auto local = ops();
  assert(export_result_arrow_device_source(f.source, &f.consumer, schema, array,
                                            local) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(f.state.retains == 0 && f.state.schemas == 0);
}

void fork_short_circuits() {
#if !defined(_WIN32)
  Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
  assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                            local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto const child = ::fork(); assert(child >= 0);
  if (child == 0) {
    schema.release(&schema); array.array.release(&array.array);
    _exit(schema.release == nullptr && array.array.release == nullptr ? 0 : 1);
  }
  int status{}; assert(::waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  assert(f.state.schema_releases == 0 && f.state.device_releases == 0);
  schema.release(&schema); array.array.release(&array.array);
  assert(f.state.releases == 1);
#endif
}

}

// The offsets branch of authentication and the offsets aliases of the
// device root, for a Text column of seven rows and of zero rows.
void offsets_columns() {
  for (std::uint64_t rows : {std::uint64_t{7}, std::uint64_t{0}}) {
    Fixture f(2, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, rows); ArrowSchema schema{}; ArrowDeviceArray array{};
    auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(array.array.children[0]->n_buffers == 3);
    array.array.release(&array.array); schema.release(&schema);
    assert(f.state.releases == 1 && f.state.quarantines == 0);
  }
  auto refused = [](auto mutate) {
    Fixture f(2, CUGEO_GEOMETRY_CUDF_TYPE_TEXT); mutate(f); ArrowSchema schema{};
    ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(f.state.retains == 0 && f.state.schemas == 0 && f.state.admits == 0);
  };
  refused([](Fixture& f) { f.records[0].text_offsets += 8; });
  refused([](Fixture& f) { ++f.records[0].text_chars; });
  refused([](Fixture& f) { f.records[0].text_offsets_bytes += 8; });
  refused([](Fixture& f) { f.records[0].text_chars_bytes = 0; });
  refused([](Fixture& f) { f.records[0].values = 0x1000; });
  refused([](Fixture& f) { f.records[0].values_bytes = 8; });
  refused([](Fixture& f) { f.records[0].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH; });
  refused([](Fixture& f) { f.public_columns[0].text_offsets_bytes += 8; });
  refused([](Fixture& f) { ++f.public_columns[0].text_chars; });
  refused([](Fixture& f) { f.public_columns[0].values = f.public_columns[0].text_chars; });
  {
    // A selected column whose offsets child is Int32 or starts at an offset.
    for (bool narrow : {true, false}) {
      Fixture f(2, CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
      auto const original = f.cudf_columns[0];
      ::cudf::column_view offsets{
        ::cudf::data_type{narrow ? ::cudf::type_id::INT32 : ::cudf::type_id::INT64}, 8,
        original.child(0).head<void>(), nullptr, 0, narrow ? 0 : 1};
      std::vector<::cudf::column_view> columns{
        ::cudf::column_view{original.type(), original.size(), original.head<void>(),
                          original.null_mask(), original.null_count(), 0,
                          std::vector<::cudf::column_view>{offsets}},
        f.cudf_columns[1]};
      ::cudf::table_view selected(columns, 7); f.source.selected = &selected;
      ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
      assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                                local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
      assert(f.state.schemas == 0 && f.state.enters == 0);
    }
  }
  for (auto malformed : {Malformed::offsets_alias, Malformed::chars_alias}) {
    for (std::uint64_t rows : {std::uint64_t{7}, std::uint64_t{0}}) {
      Fixture f(2, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, rows); f.state.malformed = malformed;
      ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
      assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                                local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
      assert(schema.release == nullptr && array.array.release == nullptr);
      assert(f.state.device_releases == 1 && f.state.reservation_releases == 1 &&
             f.state.releases == 1 && f.state.quarantines == 0);
    }
  }
}

void unbound_export_synchronizes_its_conversion_on_release() {
  for (bool array_first : {false, true}) {
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, nullptr, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    // No consumer stream: nothing waits, is queried or is created for it.
    assert(f.state.stream_contexts == 0 && f.state.waits == 0 && f.state.creates == 1);
    assert(f.state.capture_queries == 0);
    assert(array.sync_event == &f.state.sync_event && f.state.event_syncs == 0);
    if (array_first) { array.array.release(&array.array); schema.release(&schema); }
    else { schema.release(&schema); array.array.release(&array.array); }
    assert(f.state.event_syncs == 1 && f.state.syncs == 1 && f.state.relaxed_syncs == 1);
    assert(f.state.device_releases == 1 && f.state.reservation_releases == 1);
    assert(f.state.releases == 1 && f.state.quarantines == 0 && f.state.leaves == 2);
    // The export and each release ran relaxed and restored the thread's mode.
    assert(f.state.exchanges == 6 && f.state.mode == CU_STREAM_CAPTURE_MODE_GLOBAL);
  }
  {
    // Released on another thread than the export.
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, nullptr, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    std::thread a([&]{ array.array.release(&array.array); });
    a.join(); schema.release(&schema);
    assert(f.state.event_syncs == 1 && f.state.releases == 1);
  }
  {
    // A bound export synchronizes its consumer stream, not the event.
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(f.state.capture_queries == 1);
    array.array.release(&array.array); schema.release(&schema);
    assert(f.state.event_syncs == 0 && f.state.syncs == 2 && f.state.waits == 1);
    assert(f.state.relaxed_syncs == 2);
    assert(f.state.mode == CU_STREAM_CAPTURE_MODE_GLOBAL);
  }
  {
    // A failed event synchronization quarantines instead of freeing buffers
    // the conversion may still write.
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, nullptr, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    f.state.failure = Failure::event_sync;
    array.array.release(&array.array); schema.release(&schema);
    assert(f.state.quarantines == 1 && f.state.device_releases == 0);
    assert(f.state.releases == 0 && f.state.mode == CU_STREAM_CAPTURE_MODE_GLOBAL);
  }
  for (auto failure : {Failure::capturing, Failure::capture_query}) {
    // A capturing consumer stream is refused before admission, waiting or
    // any CUDA work, and the context stays usable.
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    f.state.failure = failure;
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    assert(schema.release == nullptr && array.array.release == nullptr);
    assert(f.state.admits == 0 && f.state.waits == 0 && f.state.enters == f.state.leaves);
    assert(f.state.quarantines == 0 && f.state.retains == f.state.releases);
  }
  for (int missing = 0; missing < 3; ++missing) {
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    if (missing == 0) local.event_synchronize = nullptr;
    if (missing == 1) local.exchange_capture_mode = nullptr;
    if (missing == 2) local.stream_is_capturing = nullptr;
    assert(export_result_arrow_device_source(f.source, nullptr, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(schema.release == nullptr && array.array.release == nullptr);
    assert(f.state.retains == 0);
  }
}

void moved_children_keep_the_device_storage() {
  for (bool child_first : {false, true}) {
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, nullptr, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    // Move the first child out, as the Arrow C data interface allows.
    ArrowArray moved = *array.array.children[0];
    array.array.children[0]->release = nullptr;
    auto const* values = moved.buffers[1];
    if (child_first) {
      // A second release of a copy is a no-op while the export is live.
      auto duplicate = moved;
      moved.release(&moved);
      duplicate.release(&duplicate);
      assert(f.state.child_releases == 0 && f.state.device_releases == 0);
    }
    array.array.release(&array.array); schema.release(&schema);
    if (!child_first) {
      // The root and schema are released; the moved child keeps the result,
      // the reservation and its buffers.
      assert(f.state.device_releases == 0 && f.state.reservation_releases == 0);
      assert(f.state.releases == 0 && f.state.event_syncs == 0);
      assert(moved.buffers[1] == values && moved.length == 7);
      moved.release(&moved);
    }
    assert(moved.release == nullptr && moved.private_data == nullptr);
    assert(f.state.child_releases == 2 && f.state.device_releases == 1);
    assert(f.state.reservation_releases == 1 && f.state.releases == 1);
    assert(f.state.event_syncs == 1 && f.state.quarantines == 0 && f.state.leaves == 2);
    assert(f.state.mode == CU_STREAM_CAPTURE_MODE_GLOBAL);
  }
  {
    // Released on another thread than the root.
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    ArrowArray moved = *array.array.children[1];
    array.array.children[1]->release = nullptr;
    std::thread a([&]{ array.array.release(&array.array); });
    std::thread b([&]{ moved.release(&moved); });
    a.join(); b.join(); schema.release(&schema);
    assert(f.state.child_releases == 2 && f.state.device_releases == 1);
    assert(f.state.releases == 1 && f.state.syncs == 2);
  }
  {
    // A bound root released before a moved child retires the consumer
    // stream; the child's release, after the consumer destroyed that
    // stream, synchronizes only the execution stream.
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto const records = f.state.records;
    auto const leaves = f.state.leaves;
    ArrowArray moved = *array.array.children[0];
    array.array.children[0]->release = nullptr;
    array.array.release(&array.array); schema.release(&schema);
    assert(f.state.records == records + 1 && f.state.syncs == 1);
    assert(f.state.destroys == 1 && f.state.leaves == leaves + 1);
    assert(f.state.device_releases == 0 && f.state.releases == 0);
    f.state.consumer_destroyed = true;
    moved.release(&moved);
    assert(f.state.records == records + 2 && f.state.syncs == 2);
    assert(f.state.child_releases == 2 && f.state.device_releases == 1);
    assert(f.state.reservation_releases == 1 && f.state.releases == 1);
    assert(f.state.event_syncs == 0 && f.state.quarantines == 0 &&
           f.state.leaves == leaves + 2);
    assert(f.state.relaxed_syncs == 2 && f.state.mode == CU_STREAM_CAPTURE_MODE_GLOBAL);
  }
  {
    // A failed consumer retirement at the root quarantines; the moved
    // child's release then frees nothing the consumer may still read.
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, &f.consumer, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto const leaves = f.state.leaves;
    ArrowArray moved = *array.array.children[1];
    array.array.children[1]->release = nullptr;
    f.state.failure = Failure::sync;
    array.array.release(&array.array); schema.release(&schema);
    assert(f.state.quarantines == 1 && f.state.leaves == leaves + 1);
    f.state.consumer_destroyed = true;
    moved.release(&moved);
    assert(f.state.device_releases == 0 && f.state.releases == 0);
    assert(f.state.syncs == 1 && f.state.leaves == leaves + 1);
  }
  {
    // A child the consumer wrapped in the root is released through its
    // wrapper.
    struct Wrapped { void (*release)(ArrowArray*); void* private_data; int* calls; };
    Fixture f; ArrowSchema schema{}; ArrowDeviceArray array{}; auto local = ops();
    assert(export_result_arrow_device_source(f.source, nullptr, &schema, &array,
                                              local) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    int calls = 0;
    auto* child = array.array.children[0];
    Wrapped wrapped{child->release, child->private_data, &calls};
    child->private_data = &wrapped;
    child->release = [](ArrowArray* slot) {
      auto* w = static_cast<Wrapped*>(slot->private_data);
      ++*w->calls;
      slot->release = w->release;
      slot->private_data = w->private_data;
      slot->release(slot);
    };
    array.array.release(&array.array); schema.release(&schema);
    assert(calls == 1 && f.state.device_releases == 1 && f.state.releases == 1);
    assert(f.state.child_releases == 2 && f.state.quarantines == 0);
  }
}

int main() {
  metadata_only_schema();
  moved_children_keep_the_device_storage();
  unbound_export_synchronizes_its_conversion_on_release();
  offsets_columns();
  success_orders(); concurrent_release(); duplicate_callbacks_and_retained_owner();
  early_owner_release(); array_alone_releases_the_result();
  legacy_consumer_stream_binds(); validation_precedes_operations();
  authentication_near_misses();
  bool_authority_and_zero_shapes(); decimal_widths(); embedded_nul_precedes_operations();
  aliases_and_logical_nullability();
  unknown_null_count_requires_a_mask_and_rejects_below_minus_one();
  malformed_device_roots_cleanup(); rollback_and_quarantine(); output_overlap();
  fork_short_circuits(); pmr_failure_sweep(); geoarrow_schema_allocation_failure_sweep();
}
