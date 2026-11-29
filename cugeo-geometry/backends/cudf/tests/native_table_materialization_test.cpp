// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "canonical_input_types.hpp"
#include "context_core.hpp"
#include "handles.hpp"
#include "native_context_state.hpp"
#include "native_table_admission.hpp"
#include "native_table_state.hpp"
#include "support/failing_resource.hpp"
#include "support/fake_driver.hpp"
#include "table_records.hpp"
#include "native_authority_data.hpp"

#include <rmm/mr/cuda_memory_resource.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory_resource>
#include <new>
#include <string_view>
#include <type_traits>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

using namespace cugeo::geometry::cudf::detail;

constexpr std::uintptr_t kPrimary = cugeo::geometry::cudf::test::fake::kPrimary;
constexpr std::uintptr_t kStream = cugeo::geometry::cudf::test::fake::kStream;
constexpr std::uintptr_t kSpatial = cugeo::geometry::cudf::test::fake::kSpatial;
constexpr CUdeviceptr kStatus = cugeo::geometry::cudf::test::fake::kValidation;

auto& context_fake = cugeo::geometry::cudf::test::fake::driver;
using cugeo::geometry::cudf::test::fake::ops;

cugeo_geometry_cudf_context_desc context_desc(std::uint64_t input_bytes = 1 << 20) {
  auto result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_desc);
  result.device_ordinal = 0;
  result.process_id = static_cast<std::uint64_t>(::getpid());
  result.maximum_rows = 1024;
  result.input_device_bytes = input_bytes;
  result.spatial_device_bytes = 64;
  result.composite_device_bytes = input_bytes + 80;
  result.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE;
  return result;
}

cugeo_geometry_cudf_context_info context_info() {
  auto result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
  result.device_ordinal = 0;
  result.process_id = static_cast<std::uint64_t>(::getpid());
  result.maximum_rows = 1024;
  result.cuda_context = kPrimary;
  result.execution_stream = kStream;
  result.context_identity = {7, 8};
  result.complete_backend_digest.bytes[0] = 1;
  return result;
}

std::map<CUdeviceptr, std::uint64_t> physical_ranges;
cugeo_geometry_cudf_status pointer_info(CUdeviceptr pointer, NativePointerInfo* out) noexcept {
  auto found = physical_ranges.find(pointer);
  if (found == physical_ranges.end()) return CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH;
  *out = {reinterpret_cast<CUcontext>(kPrimary), 0, CU_MEMORYTYPE_DEVICE,
          pointer, found->second};
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status unused_stream_context(CUstream, CUcontext*) noexcept {
  return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}
cugeo_geometry_cudf_status unused_event_create(CUevent*, unsigned) noexcept {
  return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}
cugeo_geometry_cudf_status unused_event_record(CUevent, CUstream) noexcept {
  return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}
cugeo_geometry_cudf_status unused_wait(CUstream, CUevent, unsigned) noexcept {
  return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}
cugeo_geometry_cudf_status unused_event_destroy(CUevent) noexcept { return CUGEO_GEOMETRY_CUDF_SUCCESS; }
struct GeometryFake {
  CugeoGeometryCudaGeometryObservation info{};
  int retains{};
  int releases{};
  int inspections{};
} geometry_fake;
void geometry_retain(void*) noexcept { ++geometry_fake.retains; }
void geometry_release(void*) noexcept {
  assert(!context_fake.stack.empty());
  ++geometry_fake.releases;
}
cugeo_geometry_cudf_status geometry_info(void* context, void*,
                           CugeoGeometryCudaGeometryObservation* output) noexcept {
  assert(context == reinterpret_cast<void*>(kSpatial));
  ++geometry_fake.inspections;
  *output = geometry_fake.info;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
TableNativeOps const admission_ops{pointer_info,
                                   unused_stream_context,
                                   unused_event_create,
                                   unused_event_record,
                                   unused_wait,
                                   unused_event_destroy};
CugeoGeometryCudaAdapterOps const spatial_ops{
    geometry_retain, geometry_release, geometry_info};

struct Owner {
  Owner() {
    auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
    desc.state = this;
    desc.release = [](void* state) { ++static_cast<Owner*>(state)->callbacks; };
    value = create_external_owner(desc, std::pmr::get_default_resource());
  }
  ~Owner() { if (value) release_external_owner(value); }
  cugeo_geometry_cudf_external_owner* value{};
  int callbacks{};
};

struct MaterializationFake {
  struct DeferredCopy {
    void* output{};
    void const* input{};
    std::vector<std::uint8_t> expected;
  };
  int operation{};
  int fail_at{-1};
  int live_buffers{};
  int destroys{};
  int allocates{};
  int copies{};
  int device_copies{};
  int memsets{};
  int clears{};
  int validations{};
  int reads{};
  int packs{};
  int synchronizes{};
  std::uint64_t capacity_extra{};
  bool fail_synchronize_always{};
  bool fail_first_synchronize{};
  bool defer_device_read{};
  bool first_synchronize_failed{};
  DeviceValidationStatus* deferred_status_output{};
  int deferred_status_writes{};
  bool defer_host_reads{};
  int deferred_reads_completed{};
  std::vector<DeferredCopy> deferred_copies;
  DeviceValidationStatus status{};
  std::vector<std::uint64_t> allocations;

  bool fail() {
    auto const current = operation++;
    return fail_at >= 0 && current == fail_at;
  }
} materialization_fake;

NativeContextState* allocation_context{};
std::uint64_t expected_owned_charge{};

cugeo_geometry_cudf_status allocate(std::uint64_t bytes, std::size_t alignment,
                      ::cuda::stream_ref stream,
                      rmm::device_async_resource_ref,
                      MaterializedBuffer* out) noexcept {
  assert(stream.get() == reinterpret_cast<cudaStream_t>(kStream));
  assert(!context_fake.stack.empty());
  ++materialization_fake.allocates;
  if (allocation_context != nullptr) {
    auto const telemetry = allocation_context->memory().telemetry();
    assert(telemetry.live_input_reservations == 1);
    assert(telemetry.categories[static_cast<std::size_t>(
               cugeo::geometry::cudf::memory_category::input_owned)].live ==
           expected_owned_charge);
  }
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  void* memory{};
  if (posix_memalign(&memory, std::max<std::size_t>(alignment, sizeof(void*)),
                     static_cast<std::size_t>(bytes)) != 0) {
    return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  }
  *out = {memory, memory, bytes, bytes + materialization_fake.capacity_extra};
  materialization_fake.allocations.push_back(bytes);
  ++materialization_fake.live_buffers;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
void destroy(MaterializedBuffer* buffer, ::cuda::stream_ref stream) noexcept {
  assert(stream.get() == reinterpret_cast<cudaStream_t>(kStream));
  assert(!context_fake.stack.empty());
  std::free(buffer->owner);
  *buffer = {};
  --materialization_fake.live_buffers;
  ++materialization_fake.destroys;
}
cugeo_geometry_cudf_status copy_h2d(void* out, void const* in, std::uint64_t bytes,
                      ::cuda::stream_ref) noexcept {
  assert(!context_fake.stack.empty());
  ++materialization_fake.copies;
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  if (materialization_fake.defer_host_reads) {
    auto const* begin = static_cast<std::uint8_t const*>(in);
    materialization_fake.deferred_copies.push_back(
        {out, in, std::vector<std::uint8_t>(begin, begin + bytes)});
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  std::memcpy(out, in, static_cast<std::size_t>(bytes));
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status copy_d2d(void* out, void const* in, std::uint64_t bytes,
                      ::cuda::stream_ref) noexcept {
  assert(!context_fake.stack.empty());
  ++materialization_fake.device_copies;
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  std::memcpy(out, in, static_cast<std::size_t>(bytes));
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status memset_d(void* out, int value, std::uint64_t bytes,
                      ::cuda::stream_ref) noexcept {
  assert(!context_fake.stack.empty());
  ++materialization_fake.memsets;
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  std::memset(out, value, static_cast<std::size_t>(bytes));
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status clear_status(CUdeviceptr address, std::size_t bytes,
                          ::cuda::stream_ref) noexcept {
  assert(address == kStatus && bytes == 16);
  assert(!context_fake.stack.empty());
  ++materialization_fake.clears;
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  materialization_fake.status = {};
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
bool request_valid(DeviceContentRequest const& request, std::uint64_t row,
                   bool* malformed) {
  if (request.validity_encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID) return true;
  auto const* validity = reinterpret_cast<std::uint8_t const*>(request.validity);
  if (request.validity_encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW) {
    if (validity[row] > 1) *malformed = true;
    return validity[row] != 0;
  }
  auto bit = request.validity_bit_offset + row;
  return (validity[bit / 8] & (1U << (bit % 8))) != 0;
}
bool request_utf8(std::uint8_t const* data, std::size_t size) {
  std::size_t index{};
  while (index < size) {
    auto const first = data[index++];
    if (first <= 0x7f) continue;
    std::uint32_t codepoint{};
    std::size_t continuation{};
    std::uint32_t minimum{};
    if (first >= 0xc2 && first <= 0xdf) {
      codepoint = first & 0x1f; continuation = 1; minimum = 0x80;
    } else if (first >= 0xe0 && first <= 0xef) {
      codepoint = first & 0x0f; continuation = 2; minimum = 0x800;
    } else if (first >= 0xf0 && first <= 0xf4) {
      codepoint = first & 0x07; continuation = 3; minimum = 0x10000;
    } else {
      return false;
    }
    if (continuation > size - index) return false;
    for (std::size_t count = 0; count < continuation; ++count) {
      auto const byte = data[index++];
      if ((byte & 0xc0) != 0x80) return false;
      codepoint = (codepoint << 6) | (byte & 0x3f);
    }
    if (codepoint < minimum || codepoint > 0x10ffff ||
        (codepoint >= 0xd800 && codepoint <= 0xdfff)) return false;
  }
  return true;
}
cugeo_geometry_cudf_status validate(DeviceContentRequest const& request, CUdeviceptr,
                      ::cuda::stream_ref) noexcept {
  assert(!context_fake.stack.empty());
  ++materialization_fake.validations;
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  auto const offset = [&](std::uint64_t index) -> std::int64_t {
    if (request.text_offset_width == sizeof(std::int64_t)) {
      return reinterpret_cast<std::int64_t const*>(request.text_offsets)[index];
    }
    return reinterpret_cast<std::int32_t const*>(request.text_offsets)[index];
  };
  if (request.row_count == 0 && request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT) {
    auto const initial = offset(0);
    if (initial < 0 ||
        static_cast<std::uint64_t>(initial) > request.text_chars_bytes) {
      materialization_fake.status.content_error =
          kDeviceContentInvalidTextOffsets;
    }
  }
  for (std::uint64_t row = 0; row < request.row_count; ++row) {
    bool malformed{};
    auto valid = request_valid(request, row, &malformed);
    if (malformed) materialization_fake.status.content_error = 2;
    if (!valid) ++materialization_fake.status.null_count;
    if (valid && request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN &&
        reinterpret_cast<std::uint8_t const*>(request.values)[row] > 1) {
      materialization_fake.status.content_error =
          std::max(materialization_fake.status.content_error, 1U);
    }
    if (request.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TEXT) {
      auto const start = offset(row);
      auto const end = offset(row + 1);
      if (start < 0 || end < start ||
          static_cast<std::uint64_t>(end) > request.text_chars_bytes) {
        materialization_fake.status.content_error = std::max(
            materialization_fake.status.content_error,
            static_cast<std::uint32_t>(kDeviceContentInvalidTextOffsets));
      } else if (!valid && start != end) {
        materialization_fake.status.content_error = std::max(
            materialization_fake.status.content_error,
            static_cast<std::uint32_t>(kDeviceContentInvalidTextNullRange));
      } else if (valid && start != end &&
                 !request_utf8(
                     reinterpret_cast<std::uint8_t const*>(request.text_chars) +
                         start,
                     static_cast<std::size_t>(end - start))) {
        materialization_fake.status.content_error = std::max(
            materialization_fake.status.content_error,
            static_cast<std::uint32_t>(kDeviceContentInvalidUtf8));
      }
    }
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status read_status(CUdeviceptr, DeviceValidationStatus* out,
                         ::cuda::stream_ref) noexcept {
  assert(!context_fake.stack.empty());
  ++materialization_fake.reads;
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  if (materialization_fake.defer_device_read) {
    materialization_fake.deferred_status_output = out;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
  *out = materialization_fake.status;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status pack(DeviceMaskPackRequest const& request,
                  ::cuda::stream_ref) noexcept {
  assert(!context_fake.stack.empty());
  ++materialization_fake.packs;
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  auto* out = reinterpret_cast<std::uint8_t*>(request.output);
  DeviceContentRequest source{};
  source.validity_encoding = request.validity_encoding;
  source.validity_bit_offset = request.validity_bit_offset;
  source.validity = request.validity;
  for (std::uint64_t row = 0; row < request.row_count; ++row) {
    bool malformed{};
    if (request_valid(source, row, &malformed)) out[row / 8] |= 1U << (row % 8);
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status synchronize(::cuda::stream_ref) noexcept {
  assert(!context_fake.stack.empty());
  ++materialization_fake.synchronizes;
  if (materialization_fake.fail_synchronize_always) {
    ++materialization_fake.operation;
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  if (materialization_fake.fail_first_synchronize &&
      !materialization_fake.first_synchronize_failed) {
    materialization_fake.first_synchronize_failed = true;
    ++materialization_fake.operation;
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  if (materialization_fake.fail()) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  if (materialization_fake.deferred_status_output != nullptr) {
    *materialization_fake.deferred_status_output = materialization_fake.status;
    materialization_fake.deferred_status_output = nullptr;
    ++materialization_fake.deferred_status_writes;
  }
  for (auto const& copy : materialization_fake.deferred_copies) {
    assert(std::memcmp(copy.input, copy.expected.data(), copy.expected.size()) ==
           0);
    std::memcpy(copy.output, copy.input, copy.expected.size());
    ++materialization_fake.deferred_reads_completed;
  }
  materialization_fake.deferred_copies.clear();
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
TableMaterializationOps const materialization_ops{
    allocate, destroy, copy_h2d, copy_d2d, memset_d, clear_status,
    validate, read_status, pack, synchronize};

ColumnPreflight host_column(std::uint32_t id, std::uint32_t type,
                            void const* values, std::uint64_t value_bytes,
                            std::uint64_t rows, std::uint32_t encoding,
                            void const* validity = nullptr,
                            std::uint64_t bit_offset = 0) {
  ColumnPreflight result{};
  result.field_id = id;
  result.logical_type = type;
  result.nullable = encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
  result.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
  result.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  result.row_count = rows;
  result.values_address = reinterpret_cast<std::uintptr_t>(values);
  result.values_bytes = value_bytes;
  result.validity.encoding = encoding;
  result.validity.data_address = reinterpret_cast<std::uintptr_t>(validity);
  result.validity.bit_offset = bit_offset;
  return result;
}

void make_device(ColumnPreflight& column, Owner& owner) {
  column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
  column.storage_owner_handle = reinterpret_cast<std::uintptr_t>(owner.value);
  column.has_cuda_claim = true;
  column.cuda = {0, CUGEO_GEOMETRY_CUDF_PRODUCER_READY, kPrimary, 0, {7, 8}, {}};
  physical_ranges[column.values_address] = column.values_bytes;
  if (column.text_offsets_address != 0) {
    physical_ranges[column.text_offsets_address] = column.text_offsets_bytes;
  }
  if (column.text_chars_address != 0) {
    physical_ranges[column.text_chars_address] = column.text_chars_bytes;
  }
  if (column.validity.data_address != 0) {
    physical_ranges[column.validity.data_address] = column.validity.required_bytes;
  }
}

std::unique_ptr<NativeTableAdmission> prepared(NativeContextState& context,
                                                TablePreflight const& table) {
  return prepare_native_table(context_info(), context, table, admission_ops);
}

cugeo_geometry_cudf_status capture_status(auto&& operation) {
  try { operation(); return CUGEO_GEOMETRY_CUDF_SUCCESS; }
  catch (StatusError const& error) { return error.status(); }
}

cugeo_geometry_cudf_bytes bytes(char const* text) {
  return {reinterpret_cast<std::uint8_t const*>(text), std::strlen(text)};
}

void leave_native_state(void*) noexcept {}

using cugeo::geometry::cudf::test::FailingResource;

}

int main() {
  static_assert(!std::is_move_constructible_v<NativeTableState>);
  static_assert(!std::is_copy_constructible_v<NativeTableState>);

  NativeContextState context;
  context.initialize(context_desc(), ops);

  std::array<std::uint8_t, 10> booleans{0, 1, 1, 0, 1, 0, 1, 1, 0, 1};
  std::array<std::int32_t, 10> ints{};
  std::array<std::int64_t, 10> longs{};
  std::array<double, 10> doubles{};
  std::array<std::uint8_t, 10> byte_validity{1, 0, 1, 1, 0, 1, 1, 1, 0, 1};
  // offset 7 crosses both source bytes and a 32-bit destination word boundary
  std::array<std::uint8_t, 3> bit_validity{0x80, 0x55, 0x01};

  TablePreflight rich(std::pmr::get_default_resource());
  rich.row_count = 10;
  rich.columns.push_back(host_column(1, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, booleans.data(),
                                     booleans.size(), 10,
                                     CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW,
                                     byte_validity.data()));
  rich.columns.push_back(host_column(2, CUGEO_GEOMETRY_CUDF_TYPE_INT32, ints.data(),
                                     sizeof(ints), 10,
                                     CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID));
  rich.columns.push_back(host_column(3, CUGEO_GEOMETRY_CUDF_TYPE_INT64, longs.data(),
                                     sizeof(longs), 10,
                                     CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
                                     bit_validity.data(), 7));
  rich.columns.push_back(host_column(4, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, doubles.data(),
                                     sizeof(doubles), 10,
                                     CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID));
  rich.columns[0].validity.required_bytes = 10;
  rich.columns[2].validity.required_bytes = 3;

  materialization_fake = {};
  allocation_context = &context;
  expected_owned_charge = sizeof(booleans) + sizeof(ints) + sizeof(longs) +
                          sizeof(doubles) + 128;
  {
    auto state = materialize_native_table(prepared(context, rich),
                                          materialization_ops);
    assert(state->fields().size() == 4);
    assert(state->table_view().num_columns() == 4);
    assert(state->table_view().num_rows() == 10);
    assert(state->fields()[0].null_count == 3);
    assert(state->fields()[2].null_count == 4);
    assert(state->evidence().owned_value_bytes ==
           sizeof(booleans) + sizeof(ints) + sizeof(longs) + sizeof(doubles));
    assert(state->evidence().owned_validity_bytes == 128);
    assert(state->evidence().charged_device_bytes ==
           state->evidence().owned_device_bytes);
    auto const* first_mask = reinterpret_cast<std::uint8_t const*>(
        state->fields()[0].view.null_mask());
    assert(first_mask[0] == 0xed && first_mask[1] == 0x02);
    assert(std::all_of(first_mask + 2, first_mask + 64,
                       [](std::uint8_t byte) { return byte == 0; }));
    auto const* third_mask = reinterpret_cast<std::uint8_t const*>(
        state->fields()[2].view.null_mask());
    assert(third_mask[0] == 0xab && third_mask[1] == 0x02);
    assert(std::all_of(third_mask + 2, third_mask + 64,
                       [](std::uint8_t byte) { return byte == 0; }));
    assert(context.memory().telemetry().live_input_reservations == 1);
  }
  assert(materialization_fake.live_buffers == 0);
  assert(context.memory().telemetry().live_input_reservations == 0);
  allocation_context = nullptr;

  // Canonical text is validated before copying and materializes as a real
  // libcudf STRING parent with chars data and an Int32 offsets child.
  std::array<std::int32_t, 4> text_offsets{0, 1, 3, 3};
  std::array<std::uint8_t, 3> text_chars{'a', 0xc3, 0xa9};
  TablePreflight text(std::pmr::get_default_resource());
  text.row_count = 3;
  auto text_column = host_column(5, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, nullptr, 0, 3,
                                 CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  text_column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  text_column.text_offset_width = sizeof(std::int32_t);
  text_column.text_offsets_address =
      reinterpret_cast<std::uintptr_t>(text_offsets.data());
  text_column.text_offsets_bytes = sizeof(text_offsets);
  text_column.text_chars_address =
      reinterpret_cast<std::uintptr_t>(text_chars.data());
  text_column.text_chars_bytes = sizeof(text_chars);
  text.columns.push_back(text_column);
  materialization_fake = {};
  {
    auto state = materialize_native_table(prepared(context, text),
                                          materialization_ops);
    auto const view = state->fields()[0].view;
    assert(view.type().id() == ::cudf::type_id::STRING);
    assert(view.num_children() == 1);
    assert(view.child(0).type().id() == ::cudf::type_id::INT32);
    assert(std::memcmp(view.child(0).head<std::int32_t>(), text_offsets.data(),
                       sizeof(text_offsets)) == 0);
    assert(std::memcmp(view.head<std::uint8_t>(), text_chars.data(),
                       sizeof(text_chars)) == 0);
  }
  assert(materialization_fake.live_buffers == 0);

  // Numeric UTF8 is reserved for trusted exact result publication. Imported
  // Numeric stays fail-closed until host and device canonical-decimal grammar
  // validation exists at this materialization boundary.
  TablePreflight numeric(std::pmr::get_default_resource());
  numeric.row_count = text.row_count;
  auto numeric_column = text.columns[0];
  numeric_column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC;
  numeric.columns.push_back(numeric_column);
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, numeric),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);

  text_offsets[2] = 0;
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, text), materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  text_offsets = {0, 1, 3, 3};
  text_chars = {'a', 0xc0, 0xaf};
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, text), materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  text_chars = {'a', 0xc3, 0xa9};

  // CUDA text is validated before a libcudf view is published. Sliced views
  // may use a nonzero first offset into the retained chars allocation.
  std::array<std::int32_t, 4> device_text_offsets{2, 3, 5, 5};
  std::array<std::uint8_t, 5> device_text_chars{'x', 'x', 'a', 0xc3, 0xa9};
  TablePreflight device_text(std::pmr::get_default_resource());
  device_text.row_count = 3;
  auto device_text_column = host_column(
      6, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, nullptr, 0, 3, CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  device_text_column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  device_text_column.text_offset_width = sizeof(std::int32_t);
  device_text_column.text_offsets_address =
      reinterpret_cast<std::uintptr_t>(device_text_offsets.data());
  device_text_column.text_offsets_bytes = sizeof(device_text_offsets);
  device_text_column.text_chars_address =
      reinterpret_cast<std::uintptr_t>(device_text_chars.data());
  device_text_column.text_chars_bytes = sizeof(device_text_chars);
  Owner device_text_owner;
  make_device(device_text_column, device_text_owner);
  device_text.columns.push_back(device_text_column);
  materialization_fake = {};
  {
    auto state = materialize_native_table(prepared(context, device_text),
                                          materialization_ops);
    assert(materialization_fake.validations == 1);
    assert(state->fields()[0].view.child(0).head<std::int32_t>() ==
           device_text_offsets.data());
    assert(state->fields()[0].view.head<std::uint8_t>() ==
           device_text_chars.data());
  }

  device_text_offsets[2] = 6;
  materialization_fake = {};
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, device_text),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  device_text_offsets = {2, 3, 5, 5};
  device_text_chars[3] = 0xc0;
  materialization_fake = {};
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, device_text),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  device_text_chars[3] = 0xc3;
  std::uint8_t device_text_validity = 0b101;
  device_text.columns[0].nullable = true;
  device_text.columns[0].validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
  device_text.columns[0].validity.data_address =
      reinterpret_cast<std::uintptr_t>(&device_text_validity);
  device_text.columns[0].validity.required_bytes = 1;
  physical_ranges[device_text.columns[0].validity.data_address] = 1;
  materialization_fake = {};
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, device_text),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY);

  // Int64 offsets (cugeo_geometry_cudf_column_desc.text_offset_width 8), from the host
  // and borrowed on the device, are validated alike and publish an INT64
  // offsets child.
  std::array<std::int64_t, 4> wide_offsets{0, 1, 3, 3};
  TablePreflight wide_text(std::pmr::get_default_resource());
  wide_text.row_count = 3;
  auto wide_text_column = text.columns[0];
  wide_text_column.text_offset_width = sizeof(std::int64_t);
  wide_text_column.text_offsets_address =
      reinterpret_cast<std::uintptr_t>(wide_offsets.data());
  wide_text_column.text_offsets_bytes = sizeof(wide_offsets);
  wide_text.columns.push_back(wide_text_column);
  materialization_fake = {};
  {
    auto state = materialize_native_table(prepared(context, wide_text),
                                          materialization_ops);
    auto const view = state->fields()[0].view;
    assert(view.child(0).type().id() == ::cudf::type_id::INT64);
    assert(view.child(0).size() == 4);
    assert(std::memcmp(view.child(0).head<std::int64_t>(), wide_offsets.data(),
                       sizeof(wide_offsets)) == 0);
    assert(std::memcmp(view.head<std::uint8_t>(), text_chars.data(),
                       sizeof(text_chars)) == 0);
  }
  assert(materialization_fake.live_buffers == 0);
  wide_offsets[2] = 4;
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, wide_text), materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);
  wide_offsets = {0, 1, 3, 3};
  text_chars = {'a', 0xc0, 0xaf};
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, wide_text), materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  text_chars = {'a', 0xc3, 0xa9};

  std::array<std::int64_t, 4> wide_device_offsets{2, 3, 5, 5};
  TablePreflight wide_device_text(std::pmr::get_default_resource());
  wide_device_text.row_count = 3;
  auto wide_device_column = host_column(
      8, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, nullptr, 0, 3, CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  wide_device_column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  wide_device_column.text_offset_width = sizeof(std::int64_t);
  wide_device_column.text_offsets_address =
      reinterpret_cast<std::uintptr_t>(wide_device_offsets.data());
  wide_device_column.text_offsets_bytes = sizeof(wide_device_offsets);
  wide_device_column.text_chars_address =
      reinterpret_cast<std::uintptr_t>(device_text_chars.data());
  wide_device_column.text_chars_bytes = sizeof(device_text_chars);
  Owner wide_device_owner;
  make_device(wide_device_column, wide_device_owner);
  wide_device_text.columns.push_back(wide_device_column);
  materialization_fake = {};
  {
    auto state = materialize_native_table(prepared(context, wide_device_text),
                                          materialization_ops);
    assert(materialization_fake.validations == 1);
    auto const view = state->fields()[0].view;
    assert(view.child(0).type().id() == ::cudf::type_id::INT64);
    assert(view.child(0).head<std::int64_t>() == wide_device_offsets.data());
  }
  wide_device_offsets[2] = 6;
  materialization_fake = {};
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, wide_device_text),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);

  // Binary with Int64 offsets that start past bytes no row owns, which are
  // not UTF-8, as a sliced view's do: the NULL first row's empty range sits
  // at the slice start and every row reads back its own bytes.
  std::array<std::uint8_t, 6> sliced_binary_chars{0xff, 0xfe, 0x80, 0x00, 0xff, 0x00};
  std::array<std::int64_t, 4> sliced_binary_offsets{3, 3, 4, 6};
  std::uint8_t sliced_binary_validity = 0b110;
  TablePreflight sliced_binary(std::pmr::get_default_resource());
  sliced_binary.row_count = 3;
  auto sliced_binary_column =
      host_column(9, CUGEO_GEOMETRY_CUDF_TYPE_BINARY, nullptr, 0, 3,
                  CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0, &sliced_binary_validity);
  sliced_binary_column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL;
  sliced_binary_column.validity.required_bytes = 1;
  sliced_binary_column.text_offset_width = sizeof(std::int64_t);
  sliced_binary_column.text_offsets_address =
      reinterpret_cast<std::uintptr_t>(sliced_binary_offsets.data());
  sliced_binary_column.text_offsets_bytes = sizeof(sliced_binary_offsets);
  sliced_binary_column.text_chars_address =
      reinterpret_cast<std::uintptr_t>(sliced_binary_chars.data());
  sliced_binary_column.text_chars_bytes = sizeof(sliced_binary_chars);
  sliced_binary.columns.push_back(sliced_binary_column);
  materialization_fake = {};
  {
    auto state = materialize_native_table(prepared(context, sliced_binary),
                                          materialization_ops);
    auto const view = state->fields()[0].view;
    assert(view.child(0).type().id() == ::cudf::type_id::INT64);
    auto const* offsets = view.child(0).head<std::int64_t>();
    auto const* chars = view.head<std::uint8_t>();
    std::array<std::vector<std::uint8_t>, 3> const rows{
        std::vector<std::uint8_t>{}, {0x00}, {0xff, 0x00}};
    for (std::size_t row = 0; row < rows.size(); ++row) {
      assert(std::vector<std::uint8_t>(chars + offsets[row],
                                       chars + offsets[row + 1]) == rows[row]);
    }
  }
  Owner sliced_binary_owner;
  make_device(sliced_binary.columns[0], sliced_binary_owner);
  materialization_fake = {};
  {
    auto state = materialize_native_table(prepared(context, sliced_binary),
                                          materialization_ops);
    assert(materialization_fake.validations == 1);
    auto const view = state->fields()[0].view;
    assert(view.child(0).head<std::int64_t>() == sliced_binary_offsets.data());
    assert(view.head<std::uint8_t>() == sliced_binary_chars.data());
  }

  // An empty CUDA text column still validates and publishes its required
  // one-element offsets child. A malformed empty slice base cannot reach
  // libcudf merely because there are no rows to launch over.
  std::int32_t empty_text_offset{};
  TablePreflight empty_device_text(std::pmr::get_default_resource());
  auto empty_device_text_column = host_column(
      7, CUGEO_GEOMETRY_CUDF_TYPE_TEXT, nullptr, 0, 0, CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  empty_device_text_column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT;
  empty_device_text_column.text_offset_width = sizeof(std::int32_t);
  empty_device_text_column.text_offsets_address =
      reinterpret_cast<std::uintptr_t>(&empty_text_offset);
  empty_device_text_column.text_offsets_bytes = sizeof(empty_text_offset);
  Owner empty_device_text_owner;
  make_device(empty_device_text_column, empty_device_text_owner);
  empty_device_text.columns.push_back(empty_device_text_column);
  materialization_fake = {};
  {
    auto state = materialize_native_table(
        prepared(context, empty_device_text), materialization_ops);
    assert(materialization_fake.validations == 1);
    assert(state->fields()[0].view.size() == 0);
    assert(state->fields()[0].view.child(0).head<std::int32_t>() ==
           &empty_text_offset);
  }
  empty_text_offset = 1;
  materialization_fake = {};
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, empty_device_text),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH);

  // Invalid Boolean values in null rows are ignored; valid-row values fail.
  booleans[1] = 255;
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, rich),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  booleans[1] = 1;
  booleans[2] = 2;
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, rich),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  booleans[2] = 1;
  byte_validity[5] = 255;
  booleans[2] = 2;
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, rich),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY);
  byte_validity[5] = 1;
  booleans[2] = 1;

  // A CUDA-resident column takes the validation and mask-pack seam, while its
  // value buffer remains zero copy and only the canonical mask is owned.
  Owner owner;
  TablePreflight device(std::pmr::get_default_resource());
  device.row_count = 10;
  device.columns.push_back(host_column(9, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, booleans.data(),
                                       booleans.size(), 10,
                                       CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
                                       bit_validity.data(), 7));
  device.columns[0].validity.required_bytes = 3;
  make_device(device.columns[0], owner);
  materialization_fake = {};
  allocation_context = &context;
  expected_owned_charge = 64;
  {
    auto state = materialize_native_table(
                                          prepared(context, device),
                                          materialization_ops);
    assert(state->evidence().owned_value_bytes == 0);
    assert(state->evidence().owned_validity_bytes == 64);
    assert(state->fields()[0].view.head<std::uint8_t>() == booleans.data());
    auto const* mask = reinterpret_cast<std::uint8_t const*>(
        state->fields()[0].view.null_mask());
    assert(mask[0] == 0xab && mask[1] == 0x02);
    assert(std::all_of(mask + 2, mask + 64,
                       [](std::uint8_t byte) { return byte == 0; }));
  }
  allocation_context = nullptr;
  assert(owner.callbacks == 0);

  // Explicit-row construction preserves rows for a table with no columns.
  TablePreflight empty(std::pmr::get_default_resource());
  empty.row_count = 23;
  materialization_fake = {};
  {
    auto state = materialize_native_table(
                                          prepared(context, empty),
                                          materialization_ops);
    assert(state->table_view().num_columns() == 0);
    assert(state->table_view().num_rows() == 23);
    assert(materialization_fake.operation == 0);
  }

  // Fixed-width CUDA data with ALL_VALID has no content to inspect or copy.
  TablePreflight all_valid_device(std::pmr::get_default_resource());
  all_valid_device.row_count = 10;
  all_valid_device.columns.push_back(host_column(
      10, CUGEO_GEOMETRY_CUDF_TYPE_INT32, ints.data(), sizeof(ints), 10,
      CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID));
  make_device(all_valid_device.columns[0], owner);
  materialization_fake = {};
  {
    auto state = materialize_native_table(
        prepared(context, all_valid_device),
        materialization_ops);
    assert(state->fields()[0].view.head<std::int32_t>() == ints.data());
    assert(materialization_fake.operation == 0);
    assert(materialization_fake.clears == 0);
    assert(materialization_fake.validations == 0);
    assert(materialization_fake.synchronizes == 0);
  }

  // A supplied empty CUDA validity still owns a deterministic 64-byte mask,
  // but it does not consume the shared validation word or launch validation.
  std::uint8_t empty_validity{};
  TablePreflight empty_device(std::pmr::get_default_resource());
  empty_device.row_count = 0;
  empty_device.columns.push_back(host_column(
      11, CUGEO_GEOMETRY_CUDF_TYPE_INT64, nullptr, 0, 0,
      CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW, &empty_validity));
  empty_device.columns[0].validity.required_bytes = 0;
  make_device(empty_device.columns[0], owner);
  materialization_fake = {};
  {
    auto state = materialize_native_table(
        prepared(context, empty_device),
        materialization_ops);
    assert(state->evidence().owned_validity_bytes == 64);
    assert(materialization_fake.clears == 0);
    assert(materialization_fake.validations == 0);
    assert(materialization_fake.packs == 1);
    auto const* mask = reinterpret_cast<std::uint8_t const*>(
        state->fields()[0].view.null_mask());
    assert(std::all_of(mask, mask + 64,
                       [](std::uint8_t byte) { return byte == 0; }));
  }

  // Admission owns the only immutable snapshot consumed by materialization.
  // Mutating or reordering the caller's transport copy after preparation cannot
  // redirect host reads or alter type/row/validity contracts.
  TablePreflight mutable_host(rich, std::pmr::get_default_resource());
  auto bound_host = prepared(context, mutable_host);
  std::reverse(mutable_host.columns.begin(), mutable_host.columns.end());
  mutable_host.row_count = 999;
  mutable_host.columns[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  mutable_host.columns[0].values_address = 1;
  mutable_host.columns[0].validity.data_address = 1;
  materialization_fake = {};
  auto bound_host_state = materialize_native_table(std::move(bound_host),
                                                   materialization_ops);
  assert(bound_host_state->table_view().num_rows() == 10);
  assert(bound_host_state->fields()[0].field_id == 1);
  bound_host_state.reset();

  TablePreflight mutable_cuda(device, std::pmr::get_default_resource());
  auto bound_cuda = prepared(context, mutable_cuda);
  mutable_cuda.columns[0].values_address = 1;
  mutable_cuda.columns[0].storage_owner_handle = 1;
  mutable_cuda.columns[0].cuda.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT;
  mutable_cuda.columns[0].cuda.producer_handle = 1;
  mutable_cuda.columns[0].cuda.context_identity = {999, 1000};
  materialization_fake = {};
  auto bound_cuda_state = materialize_native_table(std::move(bound_cuda),
                                                   materialization_ops);
  assert(bound_cuda_state->fields()[0].view.head<std::uint8_t>() ==
         booleans.data());
  bound_cuda_state.reset();

  // The physical context configuration is authoritative for row admission,
  // including a zero-owned CUDA ALL_VALID fast path.
  TablePreflight too_many(std::pmr::get_default_resource());
  too_many.row_count = 1025;
  materialization_fake = {};
  assert(capture_status([&] {
    (void)prepared(context, too_many);
  }) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  auto mismatched_info = context_info();
  mismatched_info.maximum_rows = 1;
  assert(capture_status([&] {
    (void)prepare_native_table(mismatched_info, context, empty, admission_ops);
  }) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  Owner ceiling_owner;
  std::vector<std::int32_t> ceiling_values(1025);
  TablePreflight cuda_too_many(std::pmr::get_default_resource());
  cuda_too_many.row_count = 1025;
  cuda_too_many.columns.push_back(host_column(
      99, CUGEO_GEOMETRY_CUDF_TYPE_INT32, ceiling_values.data(),
      ceiling_values.size() * sizeof(std::int32_t), 1025,
      CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID));
  make_device(cuda_too_many.columns[0], ceiling_owner);
  assert(capture_status([&] {
    (void)prepared(context, cuda_too_many);
  }) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  assert(materialization_fake.operation == 0);

  // Canonical mask sizes and tails at each byte/word/padding boundary.
  for (std::uint64_t rows : {0ULL, 1ULL, 31ULL, 32ULL, 33ULL, 63ULL, 64ULL,
                             65ULL}) {
    std::vector<std::int32_t> values(static_cast<std::size_t>(rows));
    std::vector<std::uint8_t> valid(std::max<std::size_t>(rows, 1), 1);
    TablePreflight boundary(std::pmr::get_default_resource());
    boundary.row_count = rows;
    boundary.columns.push_back(host_column(
        20, CUGEO_GEOMETRY_CUDF_TYPE_INT32, values.empty() ? nullptr : values.data(),
        rows * sizeof(std::int32_t), rows, CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW,
        valid.data()));
    boundary.columns[0].validity.required_bytes = rows;
    materialization_fake = {};
    auto state = materialize_native_table(
                                          prepared(context, boundary),
                                          materialization_ops);
    auto const expected_mask_bytes = 64ULL;
    assert(state->evidence().owned_validity_bytes == expected_mask_bytes);
    auto const* mask = reinterpret_cast<std::uint8_t const*>(
        state->fields()[0].view.null_mask());
    auto const used = static_cast<std::size_t>((rows + 7) / 8);
    for (std::uint64_t row = 0; row < rows; ++row) {
      assert((mask[row / 8] & (1U << (row % 8))) != 0);
    }
    assert(std::all_of(mask + used, mask + expected_mask_bytes,
                       [](std::uint8_t byte) { return byte == 0; }));
  }

#ifdef __linux__
  // Exact-span proof: the last declared validity byte touches a protected page.
  auto const page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  auto* guarded = static_cast<std::uint8_t*>(
      ::mmap(nullptr, page * 2, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  assert(guarded != MAP_FAILED);
  assert(::mprotect(guarded + page, page, PROT_NONE) == 0);
  guarded[page - 1] = 1;
  std::int32_t guarded_value = 3;
  TablePreflight guard_table(std::pmr::get_default_resource());
  guard_table.row_count = 1;
  guard_table.columns.push_back(host_column(
      21, CUGEO_GEOMETRY_CUDF_TYPE_INT32, &guarded_value, sizeof(guarded_value), 1,
      CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0, guarded + page - 1, 0));
  guard_table.columns[0].validity.required_bytes = 1;
  materialization_fake = {};
  (void)materialize_native_table(
                                 prepared(context, guard_table),
                                 materialization_ops);
  assert(::munmap(guarded, page * 2) == 0);
#endif

  // Sweep all injectable operation failures from the rich success path. Every
  // path frees buffers before releasing its combined reservation.
  materialization_fake = {};
  auto baseline = materialize_native_table(prepared(context, rich),
                                           materialization_ops);
  auto const operation_count = materialization_fake.operation;
  assert(operation_count > 5);
  baseline.reset();
  for (int failure = 0; failure < operation_count; ++failure) {
    materialization_fake = {};
    materialization_fake.fail_at = failure;
    assert(capture_status([&] {
      (void)materialize_native_table(prepared(context, rich),
                                     materialization_ops);
    }) != CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(materialization_fake.live_buffers == 0);
    assert(context.memory().telemetry().live_input_reservations == 0);
  }

  // Async H2D is deliberately deferred. A subsequent allocation failure must
  // run the dirty-work guard while NativeTableState still owns mask staging.
  materialization_fake = {};
  materialization_fake.defer_host_reads = true;
  materialization_fake.fail_at = 4;
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, rich),
                                   materialization_ops);
  }) != CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(materialization_fake.deferred_reads_completed == 2);
  assert(materialization_fake.deferred_copies.empty());
  assert(materialization_fake.live_buffers == 0);
  assert(context.memory().telemetry().live_input_reservations == 0);

  // A forward-port allocator that charges more than requested cannot publish
  // under the one atomic pre-allocation reservation.
  materialization_fake = {};
  materialization_fake.capacity_extra = 64;
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, rich),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(materialization_fake.destroys == 1);
  assert(materialization_fake.live_buffers == 0);
  assert(context.memory().telemetry().live_input_reservations == 0);

  // Sweep the CUDA-only validation/read/pack path as well.
  materialization_fake = {};
  auto device_baseline = materialize_native_table(
      prepared(context, device), materialization_ops);
  auto const device_operation_count = materialization_fake.operation;
  assert(device_operation_count >= 8);
  device_baseline.reset();
  for (int failure = 0; failure < device_operation_count; ++failure) {
    materialization_fake = {};
    materialization_fake.fail_at = failure;
    assert(capture_status([&] {
      (void)materialize_native_table(
                                     prepared(context, device),
                                     materialization_ops);
    }) != CUGEO_GEOMETRY_CUDF_SUCCESS);
    assert(materialization_fake.live_buffers == 0);
    assert(context.memory().telemetry().live_input_reservations == 0);
  }

  // The D2H validation destination lives in the admission-bound plan. If its
  // first blocking read fails, the lease-local guard retries retirement and
  // completes the deferred write before plan storage can unwind.
  materialization_fake = {};
  materialization_fake.defer_device_read = true;
  materialization_fake.fail_first_synchronize = true;
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(context, device),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(materialization_fake.deferred_status_writes == 1);
  assert(materialization_fake.deferred_status_output == nullptr);
  assert(!context.pending_work_quarantined());
  assert(context.memory().telemetry().live_input_reservations == 0);

  // Content errors take precedence over a later persistent-capacity failure.
  NativeContextState tiny;
  tiny.initialize(context_desc(1), ops);
  std::uint8_t invalid_boolean = 2;
  TablePreflight invalid(std::pmr::get_default_resource());
  invalid.row_count = 1;
  invalid.columns.push_back(host_column(30, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN,
                                        &invalid_boolean, 1, 1,
                                        CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID));
  materialization_fake = {};
  assert(capture_status([&] {
    (void)materialize_native_table(prepared(tiny, invalid),
                                   materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  tiny.retire();

  // Zero-column imports do not require the validation block or input budget.
  NativeContextState zero_budget;
  zero_budget.initialize(context_desc(0), ops);
  materialization_fake = {};
  auto zero_state = materialize_native_table(
                                             prepared(zero_budget, empty),
                                             materialization_ops);
  assert(zero_state->table_view().num_rows() == 23);
  assert(materialization_fake.operation == 0);
  zero_state.reset();
  zero_budget.retire();

  // Public F4 routing clears outputs and validates the retained context before
  // reading descriptor bytes. The hidden ops seam proves successful handle
  // publication without asking the machine for a live CUDA context.
  auto* public_context = allocate_object<cugeo_geometry_cudf_context>(
      std::pmr::get_default_resource(), context_info(), &context,
      leave_native_state);
  cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto* public_table = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
  auto const* hostile_descriptor =
      reinterpret_cast<cugeo_geometry_cudf_table_desc const*>(std::uintptr_t{1});
  assert(cugeo_geometry_cudf_table_import(nullptr, hostile_descriptor, &public_table,
                            &diagnostic) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(public_table == nullptr);

  // The same-image CugeoGeometryCuda bridge clears a hostile output before any
  // argument is inspected, and its release half is null-safe.
  void* bridge_geometry = reinterpret_cast<void*>(std::uintptr_t{1});
  std::array<std::uint8_t, 256> bridge_info{};
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo_geometry_cudf_context_decode_wkb_device(
             public_context, nullptr, 0, nullptr, &bridge_geometry, bridge_info.data(),
             &diagnostic) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(bridge_geometry == nullptr);
  bridge_geometry = reinterpret_cast<void*>(std::uintptr_t{1});
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo_geometry_cudf_context_decode_wkb_device(
             nullptr, hostile_descriptor, 0, nullptr, &bridge_geometry,
             bridge_info.data(), &diagnostic) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(bridge_geometry == nullptr);
  // The option word and its output record are checked before the context
  // or the descriptor is read.
  auto bridge_rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  auto const bridge_refusal = [&](cugeo_geometry_cudf_decode_options options,
                                  cugeo_geometry_cudf_decode_rejections* rejections) {
    bridge_geometry = reinterpret_cast<void*>(std::uintptr_t{1});
    diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const status = cugeo_geometry_cudf_context_decode_wkb_device(
        public_context, hostile_descriptor, options, rejections, &bridge_geometry,
        bridge_info.data(), &diagnostic);
    assert(bridge_geometry == nullptr);
    return status;
  };
  assert(bridge_refusal(CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED << 1, nullptr) ==
         CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  assert(bridge_refusal(CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, nullptr) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(bridge_refusal(0, &bridge_rejections) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  bridge_rejections.reserved[0] = 1;
  assert(bridge_refusal(CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, &bridge_rejections) ==
         CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  bridge_rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  bridge_rejections.reserved[3] = 1;
  assert(bridge_refusal(CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, &bridge_rejections) ==
         CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO);
  bridge_rejections = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_decode_rejections);
  bridge_rejections.struct_size += 8;
  assert(bridge_refusal(CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED, &bridge_rejections) ==
         CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  cugeo_geometry_cudf_spatial_geometry_release(nullptr);

  std::int32_t public_value = 42;
  Owner public_owner;
  auto public_column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
  public_column.field_id = 41;
  public_column.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT32;
  auto const public_type_value =
      cugeo::geometry::cudf::test::canonical_primitive_input(CUGEO_GEOMETRY_CUDF_TYPE_INT32, false);
  auto const* public_type_authority = &public_type_value;
  std::copy(public_type_authority->type_digest.begin(),
            public_type_authority->type_digest.end(),
            public_column.type_digest.bytes);
  public_column.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST;
  public_column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
  public_column.field_name = bytes("answer");
  public_column.row_count = 1;
  public_column.values = &public_value;
  public_column.values_bytes = sizeof(public_value);
  public_column.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
  public_column.validity.encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID;
  public_column.column_version = {90, 91};
  public_column.column_owner = {92, 93};
  public_column.storage_owner = public_owner.value;
  auto public_descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
  public_descriptor.input_id = bytes("input");
  public_descriptor.row_domain_name = bytes("rows");
  public_descriptor.row_count = 1;
  public_descriptor.column_count = 1;
  public_descriptor.columns = &public_column;
  public_descriptor.table_version = {80, 81};
  public_descriptor.table_owner = {82, 83};
  public_descriptor.row_domain_version = {84, 85};
  public_descriptor.row_domain_owner = {86, 87};

  materialization_fake = {};
  auto malformed = public_descriptor;
  --malformed.struct_size;
  public_table = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(cugeo_geometry_cudf_table_import(public_context, &malformed, &public_table,
                            &diagnostic) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  assert(public_table == nullptr && materialization_fake.operation == 0);

  public_table = nullptr;
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  materialization_fake = {};
  assert(runtime_table_import_with_ops_for_test(
             public_context, &public_descriptor, &public_table, &diagnostic,
             admission_ops, spatial_ops, materialization_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(public_table != nullptr && diagnostic.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto const& published = public_table->metadata();
  auto published_text = [&](TableTextIndex text) {
    return std::string_view{
        reinterpret_cast<char const*>(published.text.data() + text.offset),
        text.size};
  };
  assert(published.row_count == 1 && published.columns.size() == 1);
  assert(published_text(published.input_id) == "input");
  assert(published_text(published.row_domain_name) == "rows");
  assert(published.table_version.hi == 80 && published.table_version.lo == 81);
  assert(published.table_owner.hi == 82 && published.table_owner.lo == 83);
  assert(published.row_domain_version.hi == 84 &&
         published.row_domain_version.lo == 85);
  assert(published.row_domain_owner.hi == 86 &&
         published.row_domain_owner.lo == 87);
  assert(published.columns[0].field_id == 41);
  assert(published.columns[0].logical_type == CUGEO_GEOMETRY_CUDF_TYPE_INT32);
  assert(published_text(published.columns[0].field_name) == "answer");
  assert(published.columns[0].column_version.hi == 90 &&
         published.columns[0].column_version.lo == 91);
  assert(published.columns[0].column_owner.hi == 92 &&
         published.columns[0].column_owner.lo == 93);
  assert(public_table->native_state() != nullptr);
  // Caller, public table, and native admission retain independent references.
  assert(public_owner.value->reference_count_for_test() == 3);
  assert(public_context->reference_count_for_test() == 2);

  cugeo_geometry_cudf_table_retain(public_table);
  assert(public_table->reference_count_for_test() == 2);
  cugeo_geometry_cudf_table_release(public_table);
  auto child = ::fork();
  assert(child >= 0);
  if (child == 0) {
    cugeo_geometry_cudf_table_retain(public_table);
    cugeo_geometry_cudf_table_release(public_table);
    auto* child_output = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
    auto child_diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const child_import = cugeo_geometry_cudf_table_import(
        public_context, hostile_descriptor, &child_output, &child_diagnostic);
    if (child_import != CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH || child_output != nullptr ||
        child_diagnostic.status != CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) {
      std::_Exit(2);
    }
    std::_Exit(0);
  }
  int child_status{};
  assert(::waitpid(child, &child_status, 0) == child);
  assert(WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
  assert(public_table->reference_count_for_test() == 1);

  release_external_owner(public_owner.value);
  public_owner.value = nullptr;
  assert(public_owner.callbacks == 0);
  cugeo_geometry_cudf_table_release(public_table);
  assert(public_owner.callbacks == 1);
  assert(public_context->reference_count_for_test() == 1);

  // Provider-object spatial import uses the F2/F3/publication transaction.
  Owner geometry_owner;
  auto geometry_base = public_descriptor;
  geometry_base.column_count = 0;
  geometry_base.columns = nullptr;
  cugeo_geometry_cudf_cuda_access geometry_cuda = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  geometry_cuda.device_ordinal = 0;
  geometry_cuda.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  geometry_cuda.cuda_context = kPrimary;
  geometry_cuda.context_identity = {7, 8};

  geometry_fake = {};
  geometry_fake.info = {};
  geometry_fake.info.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  geometry_fake.info.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  geometry_fake.info.kind = CUGEO_GEOMETRY_CUDA_POINT;
  geometry_fake.info.rows = 1;
  geometry_fake.info.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
  geometry_fake.info.axes_mask = CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
  geometry_fake.info.allocation_evidence =
      CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN;
  geometry_fake.info.identity = {100, 101};
  geometry_fake.info.assurance_hi = 100;
  geometry_fake.info.assurance_lo = 101;
  geometry_fake.info.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  geometry_fake.info.srid = 4326;

  auto const type_authority_value =
      cugeo::geometry::cudf::test::canonical_geometry_input(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  auto const* type_authority = &type_authority_value;
  geometry_fake = {};
  geometry_fake.info = {};
  geometry_fake.info.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  geometry_fake.info.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  geometry_fake.info.kind = CUGEO_GEOMETRY_CUDA_POINT;
  geometry_fake.info.rows = 1;
  geometry_fake.info.family_mask = type_authority->family_mask;
  geometry_fake.info.axes_mask = CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
  geometry_fake.info.allocation_evidence =
      CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN;
  geometry_fake.info.identity = {110, 111};
  geometry_fake.info.assurance_hi = 110;
  geometry_fake.info.assurance_lo = 111;
  geometry_fake.info.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  geometry_fake.info.srid = type_authority->srid;

  cugeo_geometry_cudf_provider_geometry_sidecar_desc neutral_geometry =
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_geometry_sidecar_desc);
  neutral_geometry.field_id = 56;
  neutral_geometry.logical_type = type_authority->logical_type;
  neutral_geometry.nullable = type_authority->nullable;
  neutral_geometry.layout = type_authority->layout;
  neutral_geometry.field_name = bytes("shape");
  std::copy(type_authority->type_digest.begin(),
            type_authority->type_digest.end(), neutral_geometry.type_digest.bytes);
  neutral_geometry.family_mask = type_authority->family_mask;
  neutral_geometry.axes = type_authority->axes;
  neutral_geometry.srid = type_authority->srid;

  neutral_geometry.row_count = 1;
  neutral_geometry.provider_object = reinterpret_cast<void*>(0x1800);

  neutral_geometry.provider_object_kind = CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY;
  neutral_geometry.provider_object_version = 1;
  auto const& sdk = generated::cuda_sdk_identity();
  std::copy(sdk.component_digest.begin(), sdk.component_digest.end(),
            neutral_geometry.provider_identity.bytes);
  std::copy(sdk.qualification_digest.begin(), sdk.qualification_digest.end(),
            neutral_geometry.qualification_identity.bytes);
  neutral_geometry.geometry_version = {110, 111};
  neutral_geometry.geometry_owner = {112, 113};
  neutral_geometry.row_domain_version = geometry_base.row_domain_version;
  neutral_geometry.row_domain_owner = geometry_base.row_domain_owner;
  neutral_geometry.storage_owner = geometry_owner.value;
  neutral_geometry.cuda = &geometry_cuda;
  cugeo_geometry_cudf_provider_spatial_table_desc neutral_descriptor =
      CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_spatial_table_desc);
  neutral_descriptor.table = &geometry_base;
  neutral_descriptor.geometry_count = 1;
  neutral_descriptor.geometries = &neutral_geometry;

  materialization_fake = {};
  public_table = nullptr;
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(runtime_provider_spatial_table_import_with_ops_for_test(
             public_context, &neutral_descriptor, &public_table, &diagnostic,
             admission_ops, spatial_ops, materialization_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(public_table != nullptr);
  auto* spatial_state =
      static_cast<NativeTableState*>(public_table->native_state());
  auto verified = spatial_state->admission().verified_geometries();
  assert(verified.size() == 1);
  assert(verified[0].facts.normalized_family_mask ==
         type_authority->family_mask);
  assert(verified[0].borrowed_provider_token == 0x1800);
  assert(spatial_state->geometry_rejections(0) == nullptr);
  assert(materialization_fake.device_copies == 0);
  cugeo_geometry_cudf_table_release(public_table);
  assert(geometry_fake.retains == 1 && geometry_fake.releases == 1 &&
         geometry_fake.inspections == 1);

  // A decode's rejection mask is copied into the table, charged with its
  // input, and reported for its geometry with its marks: a WKB decode's
  // mark is the record's row status.
  std::array<std::uint8_t, 1> rejection_mask{CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED};
  physical_ranges[reinterpret_cast<CUdeviceptr>(rejection_mask.data())] =
      rejection_mask.size();
  auto rejected_geometry = neutral_geometry;
  rejected_geometry.rejected = rejection_mask.data();
  rejected_geometry.rejected_bytes = rejection_mask.size();
  rejected_geometry.rejection_status = CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH;
  rejected_geometry.rejection_encoding = CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS;
  rejected_geometry.rejection_message = bytes("invalid WKB row 0: ring not closed");
  neutral_descriptor.geometries = &rejected_geometry;
  geometry_fake.retains = geometry_fake.releases = geometry_fake.inspections = 0;
  materialization_fake = {};
  public_table = nullptr;
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(runtime_provider_spatial_table_import_with_ops_for_test(
             public_context, &neutral_descriptor, &public_table, &diagnostic,
             admission_ops, spatial_ops, materialization_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto const* rejected_state =
      static_cast<NativeTableState const*>(public_table->native_state());
  auto const* rejections = rejected_state->geometry_rejections(0);
  assert(rejections != nullptr && rejections->status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
         rejections->encoding == CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS &&
         rejections->message == "invalid WKB row 0: ring not closed");
  assert(rejections->rows.size() == 1 &&
         rejections->rows.type().id() == ::cudf::type_id::UINT8 &&
         rejections->rows.head() != rejection_mask.data() &&
         *static_cast<std::uint8_t const*>(rejections->rows.head()) ==
             CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED);
  assert(materialization_fake.device_copies == 1);
  assert(rejected_state->evidence().owned_validity_bytes == 1);
  cugeo_geometry_cudf_table_release(public_table);
  physical_ranges.erase(reinterpret_cast<CUdeviceptr>(rejection_mask.data()));
  neutral_descriptor.geometries = &neutral_geometry;

  Owner mixed_owner;
  auto mixed_column = public_column;
  mixed_column.storage_owner = mixed_owner.value;
  auto mixed_base = geometry_base;
  mixed_base.column_count = 1;
  mixed_base.columns = &mixed_column;
  neutral_descriptor.table = &mixed_base;
  geometry_fake.retains = geometry_fake.releases = geometry_fake.inspections = 0;
  materialization_fake = {};
  public_table = nullptr;
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(runtime_provider_spatial_table_import_with_ops_for_test(
             public_context, &neutral_descriptor, &public_table, &diagnostic,
             admission_ops, spatial_ops, materialization_ops) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(public_table != nullptr);
  assert(public_table->metadata().columns.size() == 1);
  assert(public_table->metadata().geometries.size() == 1);
  assert(mixed_owner.value->reference_count_for_test() == 3);
  assert(geometry_owner.value->reference_count_for_test() == 3);
  cugeo_geometry_cudf_table_release(public_table);
  assert(mixed_owner.value->reference_count_for_test() == 1);
  assert(geometry_owner.value->reference_count_for_test() == 1);
  assert(geometry_fake.retains == 1 && geometry_fake.releases == 1 &&
         geometry_fake.inspections == 1);
  neutral_descriptor.table = &geometry_base;

  auto hostile_neutral = neutral_geometry;
  hostile_neutral.type_digest.bytes[0] ^= 1;
  neutral_descriptor.geometries = &hostile_neutral;
  public_table = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  auto const hostile_status = runtime_provider_spatial_table_import_with_ops_for_test(
             public_context, &neutral_descriptor, &public_table, &diagnostic,
             admission_ops, spatial_ops, materialization_ops);
  std::fprintf(stderr, "hostile neutral geometry import: status %d, expected %d\n",
               static_cast<int>(hostile_status), static_cast<int>(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH));
  assert(hostile_status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  assert(public_table == reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1}));

  cugeo_geometry_cudf_context_release(public_context);

  // If public table allocation fails after F2/F3 complete, the unpublished
  // native state is destroyed exactly once, its reservation rolls back, and
  // the caller's output is never overwritten by the internal atomic seam.
  FailingResource failing_resource;
  auto* failing_context = allocate_object<cugeo_geometry_cudf_context>(
      &failing_resource, context_info(), &context, leave_native_state);
  Owner failure_owner;
  public_column.storage_owner = failure_owner.value;
  materialization_fake = {};
  failing_resource.fail_next();
  auto* unpublished = reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1});
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  assert(runtime_table_import_with_ops_for_test(
             failing_context, &public_descriptor, &unpublished, &diagnostic,
             admission_ops, spatial_ops, materialization_ops) ==
         CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
  assert(unpublished == reinterpret_cast<cugeo_geometry_cudf_table*>(std::uintptr_t{1}));
  assert(failure_owner.value->reference_count_for_test() == 1);
  assert(materialization_fake.live_buffers == 0);
  assert(context.memory().telemetry().live_input_reservations == 0);
  cugeo_geometry_cudf_context_release(failing_context);
  assert(failing_resource.outstanding() == 0);

  physical_ranges.clear();
  context.retire();
  assert(context_fake.validation_blocks == 0);

  // A primary restoration failure preserves the reservation and abandons the
  // entire physical context closure. It cannot fall through to buffer frees.
  reset_native_materialization_retirement_telemetry();
  NativeContextState push_failure_context;
  push_failure_context.initialize(context_desc(), ops);
  materialization_fake = {};
  auto push_failure = materialize_native_table(
      prepared(push_failure_context, rich), materialization_ops);
  context_fake.reject_push = true;
  push_failure.reset();
  context_fake.reject_push = false;
  auto retirement = native_materialization_retirement_telemetry();
  assert(retirement.quarantined_states == 1);
  assert(retirement.primary_context_errors == 1);
  assert(push_failure_context.pending_work_quarantined());
  assert(push_failure_context.memory().telemetry().live_input_reservations == 1);
  assert(materialization_fake.live_buffers != 0);
  push_failure_context.retire();

  // External-only ALL_VALID state has no owned buffers, but still performs a
  // release-time retirement. Repeated synchronization failure keeps its owner,
  // external accounting, stream, and primary context retained.
  NativeContextState repeated_failure_context;
  repeated_failure_context.initialize(context_desc(), ops);
  Owner repeated_owner;
  TablePreflight repeated_table(all_valid_device,
                                std::pmr::get_default_resource());
  repeated_table.columns[0].storage_owner_handle =
      reinterpret_cast<std::uintptr_t>(repeated_owner.value);
  physical_ranges[repeated_table.columns[0].values_address] =
      repeated_table.columns[0].values_bytes;
  materialization_fake = {};
  auto repeated_state = materialize_native_table(
      prepared(repeated_failure_context, repeated_table),
      materialization_ops);
  assert(materialization_fake.operation == 0);
  materialization_fake.fail_synchronize_always = true;
  repeated_state.reset();
  assert(repeated_failure_context.pending_work_quarantined());
  assert(repeated_failure_context.memory().telemetry().live_input_reservations ==
         1);
  assert(repeated_owner.value->reference_count_for_test() == 2);
  retirement = native_materialization_retirement_telemetry();
  assert(retirement.quarantined_states == 2);
  assert(retirement.stream_retirement_errors == 1);
  repeated_failure_context.retire();
  release_external_owner(repeated_owner.value);
  repeated_owner.value = nullptr;
  assert(repeated_owner.callbacks == 0);

  // A persistent failure while device validation owns the serialized status
  // poisons the context before the lease unlocks. Subsequent waiters acquire
  // the mutex and reject the quarantined context.
  NativeContextState validation_failure_context;
  validation_failure_context.initialize(context_desc(), ops);
  Owner validation_owner;
  TablePreflight validation_table(device, std::pmr::get_default_resource());
  validation_table.columns[0].storage_owner_handle =
      reinterpret_cast<std::uintptr_t>(validation_owner.value);
  physical_ranges[validation_table.columns[0].values_address] =
      validation_table.columns[0].values_bytes;
  physical_ranges[validation_table.columns[0].validity.data_address] =
      validation_table.columns[0].validity.required_bytes;
  materialization_fake = {};
  materialization_fake.fail_synchronize_always = true;
  assert(capture_status([&] {
    (void)materialize_native_table(
        prepared(validation_failure_context, validation_table),
        materialization_ops);
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(validation_failure_context.pending_work_quarantined());
  assert(capture_status([&] {
    (void)validation_failure_context.acquire_validation_status();
  }) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  validation_failure_context.retire();
  release_external_owner(validation_owner.value);
  validation_owner.value = nullptr;
  assert(validation_owner.callbacks == 0);

  retirement = native_materialization_retirement_telemetry();
  assert(retirement.quarantined_states == 3);
  assert(retirement.stream_retirement_errors == 2);
  // All deliberately closed contexts retain their validation blocks.
  assert(context_fake.validation_blocks == 3);
  return 0;
}
