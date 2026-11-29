// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "process_identity.hpp"
#include "result_export.hpp"
#include "support/failing_resource.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
using namespace cugeo::geometry::cudf::detail;

enum class Failure {
  none,
  stream_get,
  stream_foreign,
  wait,
  enter,
  leave,
  create_once,
  record_once,
  sync_once,
  destroy_once,
  admit,
  allocate,
  normalize,
  copy_second,
  free,
  final_sync,
  release,
  // The wait after the copies: its event record or synchronize fails, or
  // that and the stream drain.
  copies_record,
  copies_sync,
  copies_undrained,
};

// A copy the fake stream has accepted but not run.
struct PendingCopy final {
  void* output{};
  std::vector<std::uint8_t> bytes;
};

struct Fake final {
  Failure failure{};
  // The error an injected driver-call failure returns.
  CUresult error{CUDA_ERROR_UNKNOWN};
  int refs{1};
  int enters{}, leaves{}, waits{}, creates{}, records{}, syncs{}, destroys{};
  int admits{}, allocations{}, frees{}, releases{}, normalizes{}, copies{};
  int quarantines{};
  bool quarantined{};
  bool create_failure_used{}, recorded_failure_used{}, sync_failure_used{},
       destroy_failure_used{};
  std::uint64_t admitted_bytes{};
  std::vector<std::uint8_t> temporary;
  cugeo_geometry_cudf_mutable_host_column_desc* mutate_columns{};
  void* expected_snapshotted_pointer{};
  bool observed_snapshotted_pointer{};
  // Copies run when the stream is waited for, not when enqueued.
  bool defer_copies{};
  // The temporary's free fails, independently of `failure`.
  bool free_fails{};
  std::vector<PendingCopy> pending;
  int drains{};
};

using cugeo::geometry::cudf::test::FailingResource;

Fake* active{};

cugeo_geometry_cudf_digest256 digest(std::uint8_t seed) {
  cugeo_geometry_cudf_digest256 value{};
  for (std::size_t index = 0; index < sizeof(value.bytes); ++index)
    value.bytes[index] = static_cast<std::uint8_t>(seed + index);
  return value;
}

bool is_quarantined(void* value) noexcept {
  return static_cast<Fake*>(value)->quarantined;
}
CUresult stream_get_context(CUstream, CUcontext* output) noexcept {
  if (active->failure == Failure::stream_get) return active->error;
  *output = reinterpret_cast<CUcontext>(
    active->failure == Failure::stream_foreign ? 0x11 : 0x10);
  return CUDA_SUCCESS;
}
CUresult wait(CUstream, CUevent) noexcept {
  ++active->waits;
  return active->failure == Failure::wait ? active->error : CUDA_SUCCESS;
}
CUresult enter(CUcontext context) noexcept {
  assert(context == reinterpret_cast<CUcontext>(0x10));
  ++active->enters;
  return active->failure == Failure::enter ? active->error : CUDA_SUCCESS;
}
CUresult leave(CUcontext* output) noexcept {
  ++active->leaves;
  if (active->failure == Failure::leave) return active->error;
  *output = reinterpret_cast<CUcontext>(0x10);
  return CUDA_SUCCESS;
}
CUresult create(CUevent* output) noexcept {
  ++active->creates;
  if (active->failure == Failure::create_once && !active->create_failure_used) {
    active->create_failure_used = true;
    return active->error;
  }
  *output = reinterpret_cast<CUevent>(0x40);
  return CUDA_SUCCESS;
}
void run_pending(Fake& fake) {
  for (auto const& copy : fake.pending) {
    std::memcpy(copy.output, copy.bytes.data(), copy.bytes.size());
  }
  fake.pending.clear();
}
bool copies_wait_fails() {
  return (active->failure == Failure::copies_record ||
          active->failure == Failure::copies_undrained) &&
         active->copies != 0;
}
CUresult record(CUevent, CUstream) noexcept {
  ++active->records;
  if (copies_wait_fails()) return active->error;
  if (active->failure == Failure::record_once &&
      !active->recorded_failure_used) {
    active->recorded_failure_used = true;
    return active->error;
  }
  return CUDA_SUCCESS;
}
CUresult sync_stream(CUstream) noexcept {
  ++active->syncs;
  if (active->failure == Failure::final_sync && active->syncs == 2) {
    return active->error;
  }
  if (active->failure == Failure::sync_once && !active->sync_failure_used) {
    active->sync_failure_used = true;
    return active->error;
  }
  return CUDA_SUCCESS;
}
CUresult sync_event(CUevent) noexcept {
  if (active->failure == Failure::copies_sync && active->copies != 0) {
    ++active->syncs;
    return active->error;
  }
  auto const status = sync_stream(nullptr);
  if (status == CUDA_SUCCESS) run_pending(*active);
  return status;
}
CUresult drain(CUstream) noexcept {
  ++active->drains;
  if (active->failure == Failure::copies_undrained) return active->error;
  run_pending(*active);
  return CUDA_SUCCESS;
}
CUresult destroy(CUevent) noexcept {
  ++active->destroys;
  if (active->failure == Failure::destroy_once &&
      !active->destroy_failure_used) {
    active->destroy_failure_used = true;
    return active->error;
  }
  return CUDA_SUCCESS;
}
void quarantine(void* value) noexcept {
  ++active->quarantines;
  static_cast<Fake*>(value)->quarantined = true;
}
void retain(void* value) noexcept { ++static_cast<Fake*>(value)->refs; }
void release_owner(void* value) noexcept { --static_cast<Fake*>(value)->refs; }

cugeo_geometry_cudf_status admit(void* value, std::uint64_t bytes, void** output) noexcept {
  auto* fake = static_cast<Fake*>(value);
  ++fake->admits;
  fake->admitted_bytes = bytes;
  if (fake->failure == Failure::admit) return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  *output = fake;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status allocate(void* value, std::uint64_t bytes, CUstream,
                      CUdeviceptr* output) noexcept {
  auto* fake = static_cast<Fake*>(value);
  ++fake->allocations;
  if (fake->failure == Failure::allocate) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  fake->temporary.assign(static_cast<std::size_t>(bytes), 0);
  *output = reinterpret_cast<CUdeviceptr>(fake->temporary.data());
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status free_temp(void*, CUdeviceptr, std::uint64_t, CUstream) noexcept {
  ++active->frees;
  return active->failure == Failure::free || active->free_fails
             ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE
             : CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status release_reservation(void*) noexcept {
  ++active->releases;
  return active->failure == Failure::release ? CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE : CUGEO_GEOMETRY_CUDF_SUCCESS;
}
std::uint64_t width(std::uint32_t type) {
  if (type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) return 1;
  if (type == CUGEO_GEOMETRY_CUDF_TYPE_INT32) return 4;
  return 8;
}
cugeo_geometry_cudf_status normalize(std::uint64_t bytes, std::uint64_t rows,
                       CUdeviceptr values, CUdeviceptr mask,
                       CUdeviceptr output_values, CUdeviceptr output_validity,
                       CUstream) noexcept {
  ++active->normalizes;
  if (active->failure == Failure::normalize) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  auto const* input = reinterpret_cast<std::uint8_t const*>(values);
  auto const* validity = reinterpret_cast<std::uint8_t const*>(mask);
  auto* output = reinterpret_cast<std::uint8_t*>(output_values);
  auto* bytes_valid = reinterpret_cast<std::uint8_t*>(output_validity);
  for (std::uint64_t row = 0; row < rows; ++row) {
    auto const valid = static_cast<std::uint8_t>(
      (validity[row / 8] >> (row % 8)) & 1);
    bytes_valid[row] = valid;
    if (valid) std::memcpy(output + row * bytes, input + row * bytes, bytes);
    else std::memset(output + row * bytes, 0, bytes);
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
CUresult copy(void* output, CUdeviceptr input, std::size_t bytes, CUstream) noexcept {
  ++active->copies;
  if (active->failure == Failure::copy_second && active->copies == 2) {
    return active->error;
  }
  if (active->defer_copies) {
    auto const* first = reinterpret_cast<std::uint8_t const*>(input);
    active->pending.push_back({output, {first, first + bytes}});
  } else {
    std::memcpy(output, reinterpret_cast<void const*>(input), bytes);
  }
  if (output == active->expected_snapshotted_pointer) {
    active->observed_snapshotted_pointer = true;
  }
  if (active->copies == 1 && active->mutate_columns != nullptr) {
    active->mutate_columns[1].values = reinterpret_cast<void*>(0x1);
    active->mutate_columns[1].values_bytes = 1;
  }
  return CUDA_SUCCESS;
}

constexpr ResultLeaseOps lease_ops{is_quarantined, stream_get_context, wait,
  enter, leave, create, record, sync_stream, destroy, quarantine};
constexpr HostExportOps host_ops{is_quarantined, enter, leave, admit, allocate,
  free_temp, release_reservation, normalize, create, record, sync_event,
  drain, destroy, copy, quarantine};

struct Data final {
  std::array<std::uint8_t, 3> boolean{1, 1, 1};
  std::array<std::int32_t, 3> i32{10, 20, 30};
  std::array<std::int64_t, 3> i64{100, 200, 300};
  std::array<double, 3> f64{1.5, 2.5, 3.5};
  std::uint8_t mask{0b101};
  std::array<std::array<std::uint8_t, 2>, 4> names{{{{'b', 0}}, {{'i', '3'}},
                                                    {{'i', '6'}}, {{'f', '8'}}}};
  std::array<cugeo_geometry_cudf_column_view, 4> columns{};
  cugeo_geometry_cudf_table_view view{CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view)};

  Data() {
    std::array<void const*, 4> pointers{boolean.data(), i32.data(), i64.data(), f64.data()};
    std::array<std::uint32_t, 4> types{CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_INT32,
                                      CUGEO_GEOMETRY_CUDF_TYPE_INT64, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64};
    for (std::size_t index = 0; index < columns.size(); ++index) {
      columns[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_view);
      columns[index].field_id = static_cast<std::uint32_t>(index + 1);
      columns[index].logical_type = types[index];
      columns[index].type_digest = digest(static_cast<std::uint8_t>(index + 1));
      columns[index].nullable = 1;
      columns[index].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      columns[index].field_name = {names[index].data(), 2};
      columns[index].row_count = 3;
      columns[index].values = pointers[index];
      columns[index].values_bytes = 3 * width(types[index]);
      columns[index].validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
      columns[index].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
      columns[index].validity.data = &mask;
      columns[index].validity.byte_length = 1;
      columns[index].column_version = {10 + index, 20 + index};
      columns[index].column_owner = {30 + index, 40 + index};
    }
    view.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    view.row_count = 3;
    view.column_count = columns.size();
    view.columns = columns.data();
  }
};

ResultExportSource source(Fake& fake, cugeo_geometry_cudf_table_view const& view) {
  return {current_process_id(), 2, 0x10, {7, 9},
          reinterpret_cast<CUstream>(0x20), reinterpret_cast<CUevent>(0x30),
          &view, &fake, retain, release_owner, &fake, &fake,
          std::pmr::get_default_resource()};
}

cugeo_geometry_cudf_cuda_consumer consumer() {
  auto result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_consumer);
  result.device_ordinal = 2;
  result.cuda_context = 0x10;
  result.consumer_stream = 0x50;
  result.context_identity = {7, 9};
  return result;
}

struct Host final {
  std::array<std::vector<std::uint8_t>, 4> values;
  std::array<std::vector<std::uint8_t>, 4> validity;
  std::array<cugeo_geometry_cudf_mutable_host_column_desc, 4> columns{};
  cugeo_geometry_cudf_mutable_host_table_desc table{CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_table_desc)};

  explicit Host(Data const& data, std::uint8_t fill = 0xcc) {
    for (std::size_t index = 0; index < columns.size(); ++index) {
      values[index].assign(static_cast<std::size_t>(data.columns[index].values_bytes), fill);
      validity[index].assign(3, fill);
      columns[index] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_column_desc);
      columns[index].field_id = data.columns[index].field_id;
      columns[index].logical_type = data.columns[index].logical_type;
      columns[index].decimal_precision =
          data.columns[index].decimal_precision;
      columns[index].decimal_scale = data.columns[index].decimal_scale;
      columns[index].time_unit = data.columns[index].time_unit;
      columns[index].timestamp_adjusted_to_utc =
          data.columns[index].timestamp_adjusted_to_utc;
      columns[index].type_digest = data.columns[index].type_digest;
      columns[index].nullable = 1;
      columns[index].layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
      columns[index].field_name = data.columns[index].field_name;
      columns[index].row_count = 3;
      columns[index].values = values[index].data();
      columns[index].values_bytes = values[index].size();
      columns[index].validity = validity[index].data();
      columns[index].validity_bytes = validity[index].size();
    }
    table.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
    table.row_count = 3;
    table.column_count = columns.size();
    table.columns = columns.data();
  }
};

void text_layout_discovery_and_bounded_fill() {
  std::array<std::int64_t, 4> offsets{0, 1, 3, 3};
  std::array<std::uint8_t, 3> chars{'a', 0xc3, 0xa9};
  std::array<std::uint8_t, 4> name{'n', 'a', 'm', 'e'};
  auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_view);
  column.field_id = 41;
  column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  column.type_digest = digest(41);
  column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  column.field_name = {name.data(), name.size()};
  column.row_count = 3;
  column.text_offsets = offsets.data();
  column.text_offsets_bytes = sizeof(offsets);
  column.text_chars = chars.data();
  column.text_chars_bytes = sizeof(chars);
  column.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
  column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
  column.column_version = {1, 2};
  column.column_owner = {3, 4};
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
  view.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  view.row_count = 3;
  view.column_count = 1;
  view.columns = &column;

  auto required = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_column_layout);
  auto layout = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_table_layout);
  layout.column_count = 1;
  layout.columns = &required;
  assert(get_result_host_layout_source(view, nullptr, &layout) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(layout.shape == CUGEO_GEOMETRY_CUDF_SHAPE_RELATION && layout.row_count == 3);
  assert(required.field_id == 41 && required.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
  assert(required.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT && required.values_bytes == 0);
  assert(required.text_offsets_bytes == sizeof(offsets));
  assert(required.text_chars_bytes == sizeof(chars) && required.validity_bytes == 0);

  std::array<std::int64_t, 4> host_offsets{};
  std::array<std::uint8_t, 3> host_chars{};
  auto output_column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_column_desc);
  output_column.field_id = required.field_id;
  output_column.logical_type = required.logical_type;
  output_column.decimal_precision = required.decimal_precision;
  output_column.decimal_scale = required.decimal_scale;
  output_column.time_unit = required.time_unit;
  output_column.timestamp_adjusted_to_utc =
      required.timestamp_adjusted_to_utc;
  output_column.type_digest = required.type_digest;
  output_column.layout = required.layout;
  output_column.field_name = required.field_name;
  output_column.row_count = required.row_count;
  output_column.text_offsets = host_offsets.data();
  output_column.text_offsets_bytes = sizeof(host_offsets);
  output_column.text_chars = host_chars.data();
  output_column.text_chars_bytes = sizeof(host_chars);
  auto output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_table_desc);
  output.shape = layout.shape;
  output.row_count = layout.row_count;
  output.column_count = 1;
  output.columns = &output_column;
  Fake fake;
  active = &fake;
  assert(export_result_to_host_source(source(fake, view), &output, host_ops) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(host_offsets == offsets && host_chars == chars && fake.copies == 2);
}

void duration_layout_preserves_exact_descriptor() {
  std::array<std::int64_t, 2> values{1234, -5678};
  std::array<std::uint8_t, 8> name{'d', 'u', 'r', 'a', 't', 'i', 'o', 'n'};
  auto column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_view);
  column.field_id = 42;
  column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DURATION;
  column.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
  column.timestamp_adjusted_to_utc =
      CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
  column.type_digest = digest(67);
  column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  column.field_name = {name.data(), name.size()};
  column.row_count = values.size();
  column.values = values.data();
  column.values_bytes = sizeof(values);
  column.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
  column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
  column.column_version = {5, 6};
  column.column_owner = {7, 8};
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
  view.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  view.row_count = values.size();
  view.column_count = 1;
  view.columns = &column;

  auto required = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_column_layout);
  auto layout = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_host_table_layout);
  layout.column_count = 1;
  layout.columns = &required;
  assert(get_result_host_layout_source(view, nullptr, &layout) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(required.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DURATION);
  assert(required.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND);
  assert(std::memcmp(required.type_digest.bytes, column.type_digest.bytes,
                     sizeof(column.type_digest.bytes)) == 0);
  assert(required.values_bytes == sizeof(values));

  std::array<std::int64_t, 2> copied{};
  auto output_column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_column_desc);
  output_column.field_id = required.field_id;
  output_column.logical_type = required.logical_type;
  output_column.decimal_precision = required.decimal_precision;
  output_column.decimal_scale = required.decimal_scale;
  output_column.time_unit = required.time_unit;
  output_column.timestamp_adjusted_to_utc =
      required.timestamp_adjusted_to_utc;
  output_column.type_digest = required.type_digest;
  output_column.layout = required.layout;
  output_column.field_name = required.field_name;
  output_column.row_count = required.row_count;
  output_column.values = copied.data();
  output_column.values_bytes = sizeof(copied);
  auto output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_table_desc);
  output.shape = layout.shape;
  output.row_count = layout.row_count;
  output.column_count = 1;
  output.columns = &output_column;
  Fake fake;
  active = &fake;
  assert(export_result_to_host_source(source(fake, view), &output, host_ops) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(copied == values);

  output_column.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
  assert(export_result_to_host_source(source(fake, view), &output, host_ops) ==
         CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
}

void lease_success_and_retry_phases() {
  Data data;
  for (auto failure : {Failure::none, Failure::create_once, Failure::record_once,
                       Failure::sync_once, Failure::destroy_once}) {
    Fake fake;
    fake.failure = failure;
    active = &fake;
    auto selected = source(fake, data.view);
    auto use = consumer();
    auto output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
    cugeo_geometry_cudf_result_lease* lease{};
    assert(borrow_result_cuda_source(selected, &use, &output, &lease,
                                     lease_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(lease != nullptr && output.columns == data.columns.data());
    assert(fake.refs == 2 && fake.waits == 1);
    auto status = release_result_lease(lease);
    if (failure != Failure::none) {
      assert(status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE && fake.refs == 2);
      assert(release_result_lease(lease) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    } else assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(fake.refs == 1 && fake.quarantines == 0);
    if (failure == Failure::sync_once) assert(fake.records == 1);
    if (failure == Failure::destroy_once) assert(fake.syncs == 1);
  }
}

void lease_validation_and_uncertain_wait() {
  Data data;
  Fake fake;
  active = &fake;
  auto selected = source(fake, data.view);
  auto use = consumer();
  auto output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
  cugeo_geometry_cudf_result_lease* lease{};
  use.reserved[0] = 1;
  assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
         CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  use = consumer(); use.device_ordinal = 3;
  assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
         CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH);
  use = consumer(); use.cuda_context = 0x11;
  assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
         CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  // api.h cugeo_geometry_cudf_cuda_consumer: every default stream is CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT.
  for (auto const stream : {CUstream{}, CU_STREAM_LEGACY, CU_STREAM_PER_THREAD}) {
    use = consumer(); use.consumer_stream = reinterpret_cast<std::uintptr_t>(stream);
    assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
           CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  }
  assert(fake.enters == 0);

  auto assert_lease_validation = [&](ResultExportSource candidate,
                                     cugeo_geometry_cudf_cuda_consumer candidate_consumer,
                                     cugeo_geometry_cudf_status expected) {
    Fake checked;
    active = &checked;
    candidate.owner = &checked;
    candidate.admission_state = &checked;
    candidate.native_context = &checked;
    auto unchanged = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
    unchanged.shape = 77;
    cugeo_geometry_cudf_result_lease* rejected = reinterpret_cast<cugeo_geometry_cudf_result_lease*>(0x1);
    assert(borrow_result_cuda_source(candidate, &candidate_consumer, &unchanged,
                                     &rejected, lease_ops) == expected);
    assert(rejected == nullptr && unchanged.shape == 77);
    assert(checked.refs == 1 && checked.enters == 0 && checked.waits == 0);
  };
  auto candidate = source(fake, data.view);
  auto valid_consumer = consumer();
  candidate.creator_pid += 1;
  assert_lease_validation(candidate, valid_consumer, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  candidate = source(fake, data.view);
  valid_consumer.struct_size -= 1;
  assert_lease_validation(candidate, valid_consumer, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  valid_consumer = consumer(); valid_consumer.struct_size += 1;
  assert_lease_validation(candidate, valid_consumer, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  valid_consumer = consumer(); valid_consumer.reserved0 = 1;
  assert_lease_validation(candidate, valid_consumer, CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  valid_consumer = consumer(); valid_consumer.context_identity.lo += 1;
  assert_lease_validation(candidate, valid_consumer, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  for (auto failure : {Failure::stream_get, Failure::stream_foreign}) {
    Fake checked;
    checked.failure = failure;
    active = &checked;
    candidate = source(checked, data.view);
    valid_consumer = consumer();
    auto unchanged = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
    cugeo_geometry_cudf_result_lease* rejected{};
    assert(borrow_result_cuda_source(candidate, &valid_consumer, &unchanged,
                                     &rejected, lease_ops) ==
           CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
    assert(rejected == nullptr && checked.refs == 1 && checked.enters == 0 &&
           checked.waits == 0);
  }

  active = &fake;
  use = consumer(); fake.failure = Failure::enter;
  assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
         CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  assert(fake.refs == 1);

  use = consumer(); fake.failure = Failure::wait;
  assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(lease == nullptr && fake.refs == 2 && fake.quarantines == 1);

  Fake bad_leave;
  bad_leave.failure = Failure::leave;
  active = &bad_leave;
  selected = source(bad_leave, data.view);
  assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(bad_leave.refs == 2 && bad_leave.quarantines == 1);

  Fake poisoned;
  poisoned.quarantined = true;
  active = &poisoned;
  selected = source(poisoned, data.view);
  assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(poisoned.enters == 0);
}

void multiple_leases_retain_independently() {
  Data data;
  Fake fake;
  active = &fake;
  auto selected = source(fake, data.view);
  auto use = consumer();
  auto first_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
  auto second_view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
  cugeo_geometry_cudf_result_lease* first{};
  cugeo_geometry_cudf_result_lease* second{};
  assert(borrow_result_cuda_source(selected, &use, &first_view, &first,
                                   lease_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(borrow_result_cuda_source(selected, &use, &second_view, &second,
                                   lease_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(fake.refs == 3 && first != second);
  // The caller's result reference may retire before either independent lease.
  release_owner(&fake);
  assert(fake.refs == 2);
  assert(release_result_lease(second) == CUGEO_GEOMETRY_CUDF_SUCCESS && fake.refs == 1);
  assert(release_result_lease(first) == CUGEO_GEOMETRY_CUDF_SUCCESS && fake.refs == 0);
}

// Data's rows as the host export writes them: rows 0 and 2 valid, row 1 NULL
// with a zero value.
void assert_exported_rows(Host const& host) {
  for (auto const& valid : host.validity) {
    assert((valid == std::vector<std::uint8_t>{1, 0, 1}));
  }
  assert(host.values[0][0] == 1 && host.values[0][1] == 0 &&
         host.values[0][2] == 1);
  std::int32_t i32[3]{};
  std::memcpy(i32, host.values[1].data(), sizeof(i32));
  assert(i32[0] == 10 && i32[1] == 0 && i32[2] == 30);
  std::int64_t i64[3]{};
  std::memcpy(i64, host.values[2].data(), sizeof(i64));
  assert(i64[0] == 100 && i64[1] == 0 && i64[2] == 300);
  double f64[3]{};
  std::memcpy(f64, host.values[3].data(), sizeof(f64));
  assert(f64[0] == 1.5 && f64[1] == 0.0 && f64[2] == 3.5);
}

void host_all_types_nulls_and_exact_allocation() {
  Data data;
  Host host(data);
  Fake fake;
  active = &fake;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(fake.refs == 1 && fake.admits == 1 && fake.allocations == 1 &&
         fake.frees == 1 && fake.releases == 1 && fake.normalizes == 4);
  assert(fake.admitted_bytes == 99);
  assert_exported_rows(host);
}

void host_validation_preserves_bytes() {
  Data data;
  Host host(data, 0x5a);
  auto original = host.values;
  Fake fake;
  active = &fake;
  host.table.shape = CUGEO_GEOMETRY_CUDF_SHAPE_VECTOR;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  assert(host.values == original && fake.enters == 0);
  host.table.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  host.columns[1].values = host.columns[0].values;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(host.values == original && fake.enters == 0);
  host.columns[1].values = host.values[1].data();
  host.columns[2].reserved[0] = 1;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  assert(host.values == original && fake.enters == 0);
  host.columns[2].reserved[0] = 0;
  host.columns[0].values = reinterpret_cast<void*>(
    std::numeric_limits<std::uintptr_t>::max() - 1);
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(host.values == original && fake.enters == 0);
  host.columns[0].values = &host.columns[1];
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(fake.enters == 0);
  host.columns[0].values = &host.table;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(fake.enters == 0);
}

void selected_host_columns_preserve_values_and_unselected_destinations() {
  Data data;
  Host host(data);
  auto const original = host.values;
  std::array<cugeo_geometry_cudf_mutable_host_column_desc, 2> selected{host.columns[3], host.columns[1]};
  host.table.column_count = selected.size();
  host.table.columns = selected.data();
  Fake fake;
  active = &fake;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  std::array<double, 3> expected_f64{1.5, 0, 3.5};
  std::array<std::int32_t, 3> expected_i32{10, 0, 30};
  assert(std::memcmp(host.values[3].data(), expected_f64.data(), sizeof(expected_f64)) == 0);
  assert(std::memcmp(host.values[1].data(), expected_i32.data(), sizeof(expected_i32)) == 0);
  assert(host.validity[3] == std::vector<std::uint8_t>({1, 0, 1}));
  assert(host.validity[1] == host.validity[3]);
  assert(host.values[0] == original[0] && host.values[2] == original[2]);
  host.table.column_count = 0;
  host.table.columns = nullptr;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(host.table.row_count == data.view.row_count);
}

void host_contract_validation_matrix() {
  auto run = [](auto mutate_source, auto mutate_target,
                cugeo_geometry_cudf_status expected) {
    Data data;
    Host host(data, 0x5d);
    auto original_values = host.values;
    auto original_validity = host.validity;
    mutate_source(data);
    mutate_target(host);
    Fake fake;
    active = &fake;
    assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                        host_ops) == expected);
    assert(host.values == original_values && host.validity == original_validity);
    assert(fake.refs == 1 && fake.enters == 0 && fake.admits == 0 &&
           fake.allocations == 0 && fake.normalizes == 0 && fake.copies == 0);
  };
  auto no_source = [](Data&) {};
  auto no_target = [](Host&) {};
  run(no_source, [](Host& value) { ++value.table.row_count; },
      CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  run(no_source, [](Host& value) { ++value.table.column_count; },
      CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  run(no_source, [](Host& value) { ++value.columns[1].row_count; },
      CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  run(no_source, [](Host& value) { --value.columns[2].values_bytes; },
      CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  run(no_source, [](Host& value) { --value.columns[0].validity_bytes; },
      CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  run(no_source, [](Host& value) { value.columns[1].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64; },
      CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  run(no_source, [](Host& value) { value.columns[1].nullable = 0; },
      CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  run(no_source, [](Host& value) { ++value.columns[1].field_id; },
      CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  run(no_source, [](Host& value) { value.columns[1].field_id = UINT32_MAX; },
      CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  run(no_source, [](Host& value) {
        value.columns[1].struct_size = 0;
        value.columns[1].field_id = UINT32_MAX;
      }, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  run(no_source, [](Host& value) {
        static std::array<std::uint8_t, 2> wrong{{'x', 'x'}};
        value.columns[1].field_name = {wrong.data(), wrong.size()};
      }, CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  run([](Data& value) { ++value.view.row_count; }, no_target,
      CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  run([](Data& value) { ++value.columns[1].row_count; }, no_target,
      CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  run([](Data& value) { --value.columns[1].values_bytes; }, no_target,
      CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  run([](Data& value) { value.columns[1].validity.byte_length = 0; }, no_target,
      CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY);
}

void zero_column_pointer_rules() {
  cugeo_geometry_cudf_table_view empty = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
  empty.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  empty.row_count = 4;
  cugeo_geometry_cudf_mutable_host_table_desc target =
    CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_table_desc);
  target.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  target.row_count = 4;
  cugeo_geometry_cudf_mutable_host_column_desc sentinel =
    CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_column_desc);
  Fake fake;
  active = &fake;
  target.columns = &sentinel;
  assert(export_result_to_host_source(source(fake, empty), &target, host_ops) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(fake.refs == 1 && fake.enters == 0);
  target.columns = nullptr;
  empty.columns = reinterpret_cast<cugeo_geometry_cudf_column_view const*>(0x1);
  assert(export_result_to_host_source(source(fake, empty), &target, host_ops) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.refs == 1 && fake.enters == 0);
}

void host_uses_immutable_destination_snapshot() {
  Data data;
  Host host(data, 0x12);
  Fake fake;
  fake.mutate_columns = host.columns.data();
  fake.expected_snapshotted_pointer = host.values[1].data();
  active = &fake;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(host.columns[1].values == reinterpret_cast<void*>(0x1));
  assert(host.columns[1].values_bytes == 1);
  assert(fake.observed_snapshotted_pointer);
}

void uncertain_host_paths_pop_once_before_quarantine() {
  Data data;
  for (auto failure : {Failure::normalize, Failure::record_once,
                       Failure::sync_once, Failure::free,
                       Failure::final_sync, Failure::destroy_once,
                       Failure::release, Failure::leave}) {
    Host host(data, 0x71);
    Fake fake;
    fake.failure = failure;
    active = &fake;
    assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                        host_ops) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(fake.enters == 1 && fake.leaves == 1);
    assert(fake.quarantines == 1 && fake.refs == 2);
  }
}

// A failed wait after the copies, with or without a failed temporary free
// before it, returns only once the stream has run them: no copy writes the
// caller's buffers after the return. When the drain fails too, the status is
// INTERNAL_FAILURE with the context quarantined.
void failed_copy_wait_returns_no_pending_copy() {
  Data data;
  for (bool free_fails : {false, true}) {
    for (auto failure : {Failure::copies_record, Failure::copies_sync,
                         Failure::copies_undrained}) {
      Host host(data, 0x71);
      Fake fake;
      fake.failure = failure;
      fake.free_fails = free_fails;
      fake.defer_copies = true;
      active = &fake;
      assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                          host_ops) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
      assert(fake.copies != 0 && fake.frees == 1);
      assert(fake.quarantines == 1 && fake.leaves == 1);
      if (failure == Failure::copies_undrained) {
        assert(fake.drains != 0 && !fake.pending.empty());
        continue;
      }
      auto const at_return = host.values;
      run_pending(fake);
      assert(host.values == at_return);
      assert(host.values[1] != std::vector<std::uint8_t>(12, 0x71));
      assert(fake.drains != 0);
    }
  }
}

void host_all_valid_and_prework_failures() {
  Data data;
  for (auto& column : data.columns) {
    column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
    column.validity.data = nullptr;
    column.validity.byte_length = 0;
  }
  Host host(data, 0x44);
  Fake fake;
  active = &fake;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(fake.admitted_bytes == 0 && fake.allocations == 0 &&
         fake.normalizes == 0);
  for (auto const& validity : host.validity) {
    assert((validity == std::vector<std::uint8_t>{1, 1, 1}));
  }

  for (auto failure : {Failure::admit, Failure::allocate}) {
    Host untouched(data, 0x33);
    auto before = untouched.values;
    Fake failed;
    failed.failure = failure;
    active = &failed;
    // Allocation failure needs one nullable bitmask temporary.
    if (failure == Failure::allocate) {
      data.columns[0].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
      data.columns[0].validity.data = &data.mask;
      data.columns[0].validity.byte_length = 1;
    }
    auto const status = export_result_to_host_source(source(failed, data.view),
                                                      &untouched.table, host_ops);
    assert(status == (failure == Failure::admit ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
                                                : CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED));
    assert(untouched.values == before && failed.refs == 1 &&
           failed.quarantines == 0);
  }
}

void host_failure_ordering_and_zero_columns() {
  Data data;
  Host prework(data, 0x55);
  auto prework_original = prework.values;
  auto prework_validity = prework.validity;
  Fake event_create;
  event_create.failure = Failure::create_once;
  active = &event_create;
  assert(export_result_to_host_source(source(event_create, data.view),
                                      &prework.table, host_ops) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(prework.values == prework_original &&
         prework.validity == prework_validity && event_create.refs == 1 &&
         event_create.creates == 1 && event_create.admits == 0 &&
         event_create.quarantines == 0);
  assert(export_result_to_host_source(source(event_create, data.view),
                                      &prework.table, host_ops) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(event_create.refs == 1 && event_create.creates == 2 &&
         event_create.quarantines == 0);

  Host host(data, 0x77);
  auto original = host.values;
  Fake fake;
  fake.failure = Failure::sync_once;
  active = &fake;
  assert(export_result_to_host_source(source(fake, data.view), &host.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(host.values == original && fake.refs == 2 && fake.quarantines == 1);

  Fake partial;
  partial.failure = Failure::copy_second;
  active = &partial;
  Host partly(data, 0x66);
  assert(export_result_to_host_source(source(partial, data.view), &partly.table,
                                      host_ops) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(partly.values[0] != std::vector<std::uint8_t>(3, 0x66));
  assert(partly.values[1] == std::vector<std::uint8_t>(12, 0x66));
  assert(partial.refs == 1 && partial.frees == 1 && partial.releases == 1);

  cugeo_geometry_cudf_table_view empty = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
  empty.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  empty.row_count = 9;
  cugeo_geometry_cudf_mutable_host_table_desc out =
    CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_mutable_host_table_desc);
  out.shape = CUGEO_GEOMETRY_CUDF_SHAPE_RELATION;
  out.row_count = 9;
  Fake zero;
  active = &zero;
  assert(export_result_to_host_source(source(zero, empty), &out, host_ops) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(zero.admits == 1 && zero.admitted_bytes == 0 &&
         zero.allocations == 0 && zero.releases == 1);
}

// A driver call that runs out of device memory (CUDA_ERROR_OUT_OF_MEMORY)
// fails the export or the lease release with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, a
// resource limit a later attempt may pass (api.h status taxonomy); any other
// driver error fails it with CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, or with
// CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH where the call judges the consumer's stream or the
// result's context. No failure quarantines the context, and the retry
// returns the full rows.
void driver_exhaustion_is_a_resource_limit() {
  Data data;
  for (auto const error : {CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_UNKNOWN}) {
    auto const expected = error == CUDA_ERROR_OUT_OF_MEMORY ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
                                                            : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    for (auto failure : {Failure::create_once, Failure::copy_second}) {
      Fake fake;
      fake.failure = failure;
      fake.error = error;
      active = &fake;
      Host failed(data, 0x66);
      assert(export_result_to_host_source(source(fake, data.view), &failed.table,
                                          host_ops) == expected);
      assert(fake.refs == 1 && fake.quarantines == 0);
      fake.failure = Failure::none;
      Host retried(data, 0x66);
      assert(export_result_to_host_source(source(fake, data.view), &retried.table,
                                          host_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      assert_exported_rows(retried);
      assert(fake.refs == 1 && fake.quarantines == 0);
    }
    for (auto failure : {Failure::create_once, Failure::record_once,
                         Failure::sync_once, Failure::destroy_once}) {
      Fake fake;
      fake.failure = failure;
      fake.error = error;
      active = &fake;
      auto use = consumer();
      auto output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
      cugeo_geometry_cudf_result_lease* lease{};
      assert(borrow_result_cuda_source(source(fake, data.view), &use, &output, &lease,
                                       lease_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      assert(release_result_lease(lease) == expected);
      assert(fake.refs == 2 && fake.quarantines == 0);
      assert(release_result_lease(lease) == CUGEO_GEOMETRY_CUDF_SUCCESS && fake.refs == 1);
    }
    auto const handle_class = error == CUDA_ERROR_OUT_OF_MEMORY ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
                                                                : CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
    for (auto failure : {Failure::stream_get, Failure::enter}) {
      Fake fake;
      fake.failure = failure;
      fake.error = error;
      active = &fake;
      auto use = consumer();
      auto output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
      cugeo_geometry_cudf_result_lease* lease{};
      assert(borrow_result_cuda_source(source(fake, data.view), &use, &output, &lease,
                                       lease_ops) == handle_class);
      assert(lease == nullptr && fake.refs == 1 && fake.quarantines == 0);
    }
    {
      Fake fake;
      fake.failure = Failure::enter;
      fake.error = error;
      active = &fake;
      Host failed(data, 0x67);
      assert(export_result_to_host_source(source(fake, data.view), &failed.table,
                                          host_ops) == handle_class);
      assert(fake.refs == 1 && fake.quarantines == 0);
      fake.failure = Failure::none;
      Host retried(data, 0x67);
      assert(export_result_to_host_source(source(fake, data.view), &retried.table,
                                          host_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      assert_exported_rows(retried);
    }
  }
}

void metadata_allocation_sweep() {
  Data data;
  auto const export_with = [&](std::size_t failure, bool expect_success) {
    Host host(data, 0x29);
    auto const before = host.values;
    Fake fake;
    active = &fake;
    FailingResource resource(failure);
    auto selected = source(fake, data.view);
    selected.object_resource = &resource;
    auto const status = export_result_to_host_source(selected, &host.table, host_ops);
    if (expect_success) {
      assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS && fake.refs == 1 && resource.outstanding() == 0 &&
             resource.refusals() == 0);
      return resource.requests();
    }
    assert(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && resource.refusals() == 1 && host.values == before &&
           fake.refs == 1 && fake.enters == 0 && resource.outstanding() == 0);
    return resource.requests();
  };
  auto const requests = export_with(FailingResource::never, true);
  assert(requests != 0);
  for (std::size_t failure = 0; failure < requests; ++failure) {
    assert(export_with(failure, false) == failure + 1);
  }
}

#if !defined(_WIN32)
void fork_release_is_cuda_free() {
  Data data;
  Fake fake;
  active = &fake;
  auto selected = source(fake, data.view);
  auto use = consumer();
  auto output = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_view);
  cugeo_geometry_cudf_result_lease* lease{};
  assert(borrow_result_cuda_source(selected, &use, &output, &lease, lease_ops) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto const child = ::fork();
  assert(child >= 0);
  if (child == 0) {
    active->failure = Failure::enter;
    _exit(release_result_lease(lease) == CUGEO_GEOMETRY_CUDF_SUCCESS ? 0 : 1);
  }
  int status{};
  assert(::waitpid(child, &status, 0) == child && WIFEXITED(status) &&
         WEXITSTATUS(status) == 0);
  assert(release_result_lease(lease) == CUGEO_GEOMETRY_CUDF_SUCCESS);
}
#endif

}

int main() {
  lease_success_and_retry_phases();
  lease_validation_and_uncertain_wait();
  multiple_leases_retain_independently();
  host_all_types_nulls_and_exact_allocation();
  text_layout_discovery_and_bounded_fill();
  duration_layout_preserves_exact_descriptor();
  host_validation_preserves_bytes();
  selected_host_columns_preserve_values_and_unselected_destinations();
  host_contract_validation_matrix();
  zero_column_pointer_rules();
  host_uses_immutable_destination_snapshot();
  uncertain_host_paths_pop_once_before_quarantine();
  failed_copy_wait_returns_no_pending_copy();
  host_all_valid_and_prework_failures();
  host_failure_ordering_and_zero_columns();
  driver_exhaustion_is_a_resource_limit();
  metadata_allocation_sweep();
#if !defined(_WIN32)
  fork_release_is_cuda_free();
#endif
}
