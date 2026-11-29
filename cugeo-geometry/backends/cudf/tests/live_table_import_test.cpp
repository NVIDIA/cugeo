// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "context_core.hpp"
#include "native_context_state.hpp"
#include "pinned_host_fallback.hpp"
#include "pinned_staging_router.hpp"
#include "host_allocator_resource.hpp"
#include "native_table_state.hpp"
#include "partition_cache.hpp"
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/native_authority.h"
#include "geometry_literal_contract.hpp"
#include "logical_type_contract.hpp"
#include "support/native_test_context.hpp"
#include "support/sdk_identity.hpp"
#include "table_records.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda.h>
#include <cuda/stream_ref>
#include <cudf/utilities/pinned_memory.hpp>
#include <cuda_runtime_api.h>
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::NativeContextState;
using cugeo::geometry::cudf::detail::NativeTableState;

constexpr std::uint64_t kRows = 5;
constexpr std::uint64_t kMiB = 1024 * 1024;

void cuda_check(CUresult status) { assert(status == CUDA_SUCCESS); }

cugeo_geometry_cudf_diagnostic diagnostic() {
  return CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
}

cugeo_geometry_cudf_bytes bytes(std::string_view value) {
  return {reinterpret_cast<std::uint8_t const*>(value.data()), value.size()};
}

cugeo_geometry_cudf_identity identity(std::uint64_t value) { return {value, value + 1}; }

class CurrentContext final {
 public:
  explicit CurrentContext(CUcontext context) : expected_(context) {
    cuda_check(cuCtxPushCurrent(context));
  }
  CurrentContext(CurrentContext const&) = delete;
  CurrentContext& operator=(CurrentContext const&) = delete;
  ~CurrentContext() {
    CUcontext popped{};
    cuda_check(cuCtxPopCurrent(&popped));
    assert(popped == expected_);
  }

 private:
  CUcontext expected_{};
};

class DeviceBuffer final {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(CUcontext context, std::uint64_t bytes)
      : context_(context), bytes_(bytes) {
    if (bytes == 0) return;
    CurrentContext current(context_);
    cuda_check(cuMemAlloc(&pointer_, static_cast<std::size_t>(bytes)));
  }
  DeviceBuffer(DeviceBuffer const&) = delete;
  DeviceBuffer& operator=(DeviceBuffer const&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : context_(other.context_), pointer_(other.pointer_), bytes_(other.bytes_) {
    other.pointer_ = 0;
    other.bytes_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    assert(pointer_ == 0);
    context_ = other.context_;
    pointer_ = other.pointer_;
    bytes_ = other.bytes_;
    other.pointer_ = 0;
    other.bytes_ = 0;
    return *this;
  }
  ~DeviceBuffer() {
    if (pointer_ == 0) return;
    CurrentContext current(context_);
    cuda_check(cuMemFree(pointer_));
  }

  CUdeviceptr pointer() const noexcept { return pointer_; }
  std::uint64_t size() const noexcept { return bytes_; }

  void copy_from(void const* source, std::uint64_t size) const {
    assert(size <= bytes_);
    CurrentContext current(context_);
    cuda_check(cuMemcpyHtoD(pointer_, source, static_cast<std::size_t>(size)));
    // cuMemcpyHtoD may return after staging pageable host input while device
    // work is still pending. The fixture advertises READY after this helper,
    // so complete that work explicitly before another nonblocking stream can
    // touch the same allocation.
    cuda_check(cuCtxSynchronize());
  }

 private:
  CUcontext context_{};
  CUdeviceptr pointer_{};
  std::uint64_t bytes_{};
};

class Stream final {
 public:
  explicit Stream(CUcontext context) : context_(context) {
    CurrentContext current(context_);
    cuda_check(cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING));
  }
  Stream(Stream const&) = delete;
  Stream& operator=(Stream const&) = delete;
  ~Stream() {
    CurrentContext current(context_);
    cuda_check(cuStreamDestroy(stream_));
  }
  CUstream get() const noexcept { return stream_; }

 private:
  CUcontext context_{};
  CUstream stream_{};
};

struct Context final : cugeo::geometry::cudf::test::NativeContext {
  // A nonzero pinned_host_bytes is a process-envelope accounting budget,
  // which the CugeoGeometryCuda child also takes its device leases from; no other
  // context with another envelope may be live meanwhile.
  explicit Context(std::uint64_t input_bytes = 8 * kMiB,
                   std::uint64_t spatial_bytes = 512 * kMiB,
                   std::uint64_t pinned_host_bytes = 0)
      : NativeContext{{.maximum_rows = 1024,
                       .input_device_bytes = input_bytes,
                       .spatial_device_bytes = spatial_bytes,
                       .pinned_host_bytes = pinned_host_bytes}} {
    info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
    auto diag = diagnostic();
    assert(cugeo_geometry_cudf_context_get_info(value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }

  NativeContextState& native() const {
    return *static_cast<NativeContextState*>(value->native_state());
  }

  void expect_no_inputs() const {
    auto const memory = native().memory().telemetry();
    assert(memory.live_input_reservations == 0);
    assert(memory.categories[static_cast<std::size_t>(
               cugeo::geometry::cudf::memory_category::input_owned)].live == 0);
    assert(memory.categories[static_cast<std::size_t>(
               cugeo::geometry::cudf::memory_category::input_external)].live == 0);
  }

  cugeo_geometry_cudf_context_info info{};
};

struct OwnerState final {
  std::atomic<int> callbacks{};
};

void owner_release(void* state) {
  static_cast<OwnerState*>(state)->callbacks.fetch_add(1,
                                                       std::memory_order_relaxed);
}

cugeo_geometry_cudf_external_owner* make_owner(OwnerState& state,
                                 cugeo_geometry_cudf_external_release_fn callback = owner_release) {
  auto desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
  desc.state = &state;
  desc.release = callback;
  cugeo_geometry_cudf_external_owner* owner{};
  auto diag = diagnostic();
  assert(cugeo_geometry_cudf_external_owner_create(&desc, &owner, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  return owner;
}

std::size_t width(std::uint32_t type) {
  switch (type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return 1;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return 4;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return 8;
    default: assert(false); return 0;
  }
}

std::vector<std::uint8_t> values(std::uint32_t type,
                                 bool poison_null_payloads) {
  std::vector<std::uint8_t> result(kRows * width(type));
  for (std::size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<std::uint8_t>((index % 0x7e) + 1);
  }
  if (type == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN) {
    result = {1, 0, 1, 0, 1};
    if (poison_null_payloads) {
      result[1] = 0xfe;
      result[4] = 0xff;
    }
  }
  return result;
}

enum class Validity { all, bytes, bitmask };
enum class Residency { host, device };

struct ColumnCase final {
  explicit ColumnCase(Context const& selected, std::uint32_t selected_type,
                      Validity selected_validity, Residency selected_residency,
                      bool producer_stream = false,
                      std::uint64_t allocation_override = 0)
      : context(selected), type(selected_type), validity_kind(selected_validity),
        residency(selected_residency),
        host_values(values(type, validity_kind != Validity::all)),
        expected_values(host_values),
        host_validity(validity_kind == Validity::bytes
                          ? std::vector<std::uint8_t>{1, 0, 1, 1, 0}
                          : validity_kind == Validity::bitmask
                                ? std::vector<std::uint8_t>{0x68}
                                : std::vector<std::uint8_t>{}) {
    if (residency == Residency::device) {
      auto const value_allocation = allocation_override == 0
                                        ? host_values.size()
                                        : allocation_override;
      device_values = DeviceBuffer(
          reinterpret_cast<CUcontext>(context.info.cuda_context),
          value_allocation);
      if (value_allocation >= host_values.size()) {
        device_values.copy_from(host_values.data(), host_values.size());
      }
      if (!host_validity.empty()) {
        device_validity = DeviceBuffer(
            reinterpret_cast<CUcontext>(context.info.cuda_context),
            host_validity.size());
        device_validity.copy_from(host_validity.data(), host_validity.size());
      }
      owner = make_owner(owner_state);
    }
    if (producer_stream) {
      stream.emplace(reinterpret_cast<CUcontext>(context.info.cuda_context));
    }
    reset_descriptors();
  }

  ColumnCase(ColumnCase const&) = delete;
  ColumnCase& operator=(ColumnCase const&) = delete;
  ~ColumnCase() {
    if (owner != nullptr) cugeo_geometry_cudf_external_owner_release(owner);
  }

  void release_caller_owner() {
    if (owner == nullptr) return;
    cugeo_geometry_cudf_external_owner_release(owner);
    owner = nullptr;
  }

  void reset_descriptors() {
    validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
    validity.encoding = validity_kind == Validity::all
                            ? CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID
                            : validity_kind == Validity::bytes
                                  ? CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW
                                  : CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
    if (validity_kind != Validity::all) {
      validity.data = residency == Residency::host
                          ? static_cast<void const*>(host_validity.data())
                          : reinterpret_cast<void const*>(device_validity.pointer());
      validity.byte_length = host_validity.size();
      validity.bit_offset = validity_kind == Validity::bitmask ? 3 : 0;
    }

    access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
    access.device_ordinal = context.info.device_ordinal;
    access.producer_kind = stream ? CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM
                                  : CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
    access.cuda_context = context.info.cuda_context;
    access.producer_handle = stream
                                 ? reinterpret_cast<std::uintptr_t>(stream->get())
                                 : 0;
    access.context_identity = context.info.context_identity;
    if (stream) access.producer_identity = identity(900);

    column = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_desc);
    column.field_id = 1;
    column.logical_type = type;
    column.nullable = validity_kind == Validity::all ? 0 : 1;
    auto const type_digest = cugeo::geometry::cudf::detail::canonical_value_type_digest(
        type, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE,
        CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE, column.nullable);
    assert(type_digest.has_value());
    column.type_digest = *type_digest;
    column.residency = residency == Residency::host ? CUGEO_GEOMETRY_CUDF_RESIDENCY_HOST
                                                    : CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    column.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH;
    column.field_name = bytes("value");
    column.row_count = kRows;
    column.values = residency == Residency::host
                        ? static_cast<void const*>(host_values.data())
                        : reinterpret_cast<void const*>(device_values.pointer());
    column.values_bytes = host_values.size();
    column.validity = validity;
    column.column_version = identity(10);
    column.column_owner = identity(20);
    column.storage_owner = owner;
    column.cuda = residency == Residency::device ? &access : nullptr;

    table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
    table.input_id = bytes("input");
    table.row_domain_name = bytes("rows");
    table.row_count = kRows;
    table.column_count = 1;
    table.columns = &column;
    table.table_version = identity(30);
    table.table_owner = identity(40);
    table.row_domain_version = identity(50);
    table.row_domain_owner = identity(60);
  }

  cugeo_geometry_cudf_status import(cugeo_geometry_cudf_table** output) {
    auto diag = diagnostic();
    auto const status = cugeo_geometry_cudf_table_import(context.value, &table, output, &diag);
    assert(status == diag.status);
    return status;
  }

  Context const& context;
  std::uint32_t type{};
  Validity validity_kind{};
  Residency residency{};
  std::vector<std::uint8_t> host_values;
  std::vector<std::uint8_t> expected_values;
  std::vector<std::uint8_t> host_validity;
  DeviceBuffer device_values;
  DeviceBuffer device_validity;
  OwnerState owner_state;
  cugeo_geometry_cudf_external_owner* owner{};
  std::optional<Stream> stream;
  cugeo_geometry_cudf_validity_desc validity{};
  cugeo_geometry_cudf_cuda_access access{};
  cugeo_geometry_cudf_column_desc column{};
  cugeo_geometry_cudf_table_desc table{};
};

void inspect_import(cugeo_geometry_cudf_table* table, ColumnCase const& fixture) {
  auto* state = static_cast<NativeTableState*>(table->native_state());
  assert(state != nullptr && state->fields().size() == 1);
  auto const& field = state->fields()[0];
  assert(field.logical_type == fixture.type);
  assert(field.view.size() == static_cast<::cudf::size_type>(kRows));
  auto const expected_nulls = fixture.validity_kind == Validity::all
                                  ? std::uint64_t{0}
                                  : std::uint64_t{2};
  assert(field.null_count == expected_nulls);
  assert(field.view.null_count() ==
         static_cast<::cudf::size_type>(expected_nulls));
  std::vector<std::uint8_t> observed(fixture.expected_values.size());
  {
    CurrentContext current(
        reinterpret_cast<CUcontext>(fixture.context.info.cuda_context));
    cuda_check(cuMemcpyDtoH(
        observed.data(),
        reinterpret_cast<CUdeviceptr>(field.view.head<std::uint8_t>()),
        observed.size()));
    if (fixture.validity_kind != Validity::all) {
      std::uint8_t mask{};
      cuda_check(cuMemcpyDtoH(
          &mask, reinterpret_cast<CUdeviceptr>(field.view.null_mask()), 1));
      assert(mask == 0x0d);
    } else {
      assert(field.view.null_mask() == nullptr);
    }
  }
  if (observed != fixture.expected_values) {
    std::cerr << "imported values differ: type=" << fixture.type
              << " residency=" << static_cast<int>(fixture.residency)
              << " validity=" << static_cast<int>(fixture.validity_kind)
              << " observed=";
    for (auto value : observed) std::cerr << static_cast<unsigned>(value) << ',';
    std::cerr << " expected=";
    for (auto value : fixture.expected_values) {
      std::cerr << static_cast<unsigned>(value) << ',';
    }
    if (fixture.stream) {
      CurrentContext current(
          reinterpret_cast<CUcontext>(fixture.context.info.cuda_context));
      cuda_check(cuStreamSynchronize(fixture.stream->get()));
      std::vector<std::uint8_t> after(observed.size());
      cuda_check(cuMemcpyDtoH(
          after.data(),
          reinterpret_cast<CUdeviceptr>(field.view.head<std::uint8_t>()),
          after.size()));
      std::cerr << " after_producer_sync=";
      for (auto value : after) std::cerr << static_cast<unsigned>(value) << ',';
    }
    std::cerr << '\n';
    std::abort();
  }
  if (fixture.residency == Residency::device) {
    assert(reinterpret_cast<CUdeviceptr>(field.view.head<std::uint8_t>()) ==
           fixture.device_values.pointer());
  } else {
    assert(reinterpret_cast<void const*>(field.view.head<std::uint8_t>()) !=
           fixture.host_values.data());
  }
}

void fixed_type_validity_matrix(Context const& context) {
  for (auto type : {CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, CUGEO_GEOMETRY_CUDF_TYPE_INT32, CUGEO_GEOMETRY_CUDF_TYPE_INT64,
                    CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64}) {
    for (auto residency : {Residency::host, Residency::device}) {
      for (auto validity : {Validity::all, Validity::bytes,
                            Validity::bitmask}) {
        ColumnCase fixture(context, type, validity, residency);
        cugeo_geometry_cudf_table* table{};
        assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_SUCCESS && table != nullptr);
        if (residency == Residency::host) {
          std::fill(fixture.host_values.begin(), fixture.host_values.end(), 0);
          std::fill(fixture.host_validity.begin(), fixture.host_validity.end(), 0);
        }
        inspect_import(table, fixture);
        if (residency == Residency::device) {
          fixture.release_caller_owner();
          assert(fixture.owner_state.callbacks.load(
                     std::memory_order_relaxed) == 0);
        }
        cugeo_geometry_cudf_table_release(table);
        context.expect_no_inputs();
        if (residency == Residency::device) {
          assert(fixture.owner_state.callbacks.load(
                     std::memory_order_relaxed) == 1);
        }
      }
    }
  }
}

void producer_and_pointer_rejections(Context const& context) {
  {
    ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, Validity::all,
                       Residency::device, true);
    {
      CurrentContext current(reinterpret_cast<CUcontext>(context.info.cuda_context));
      cuda_check(cuMemsetD8Async(fixture.device_values.pointer(), 1,
                                 fixture.device_values.size(),
                                 fixture.stream->get()));
    }
    std::fill(fixture.host_values.begin(), fixture.host_values.end(), 1);
    std::fill(fixture.expected_values.begin(), fixture.expected_values.end(), 1);
    cugeo_geometry_cudf_table* table{};
    assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    inspect_import(table, fixture);
    fixture.release_caller_owner();
    assert(fixture.owner_state.callbacks.load(std::memory_order_relaxed) == 0);
    cugeo_geometry_cudf_table_release(table);
    assert(fixture.owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  }
  {
    ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_INT32, Validity::all,
                       Residency::device);
    CUevent event{};
    {
      CurrentContext current(reinterpret_cast<CUcontext>(context.info.cuda_context));
      cuda_check(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
    }
    fixture.access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT;
    fixture.access.producer_handle = reinterpret_cast<std::uintptr_t>(event);
    fixture.access.producer_identity = identity(901);
    cugeo_geometry_cudf_table* table = reinterpret_cast<cugeo_geometry_cudf_table*>(1);
    assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH && table == nullptr);
    fixture.release_caller_owner();
    assert(fixture.owner_state.callbacks.load(std::memory_order_relaxed) == 1);
    {
      CurrentContext current(reinterpret_cast<CUcontext>(context.info.cuda_context));
      cuda_check(cuEventDestroy(event));
    }
  }
  {
    ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_INT64, Validity::all,
                       Residency::device);
    ++fixture.access.device_ordinal;
    cugeo_geometry_cudf_table* table{};
    assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH && table == nullptr);
    fixture.release_caller_owner();
    assert(fixture.owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  }
  {
    ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_INT64, Validity::all,
                       Residency::device);
    ++fixture.access.cuda_context;
    cugeo_geometry_cudf_table* table{};
    assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH && table == nullptr);
    fixture.release_caller_owner();
    assert(fixture.owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  }
  {
    ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, Validity::all,
                       Residency::device, false, 1);
    cugeo_geometry_cudf_table* table{};
    assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH && table == nullptr);
    fixture.release_caller_owner();
    assert(fixture.owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  }
  {
    ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN, Validity::all,
                       Residency::device);
    std::array<std::uint8_t, kRows> malformed{1, 0, 2, 0, 1};
    fixture.device_values.copy_from(malformed.data(), malformed.size());
    cugeo_geometry_cudf_table* table{};
    assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH && table == nullptr);
    fixture.release_caller_owner();
    assert(fixture.owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  }
  {
    ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_INT32, Validity::bytes,
                       Residency::device);
    std::array<std::uint8_t, kRows> malformed{1, 0, 2, 1, 0};
    fixture.device_validity.copy_from(malformed.data(), malformed.size());
    cugeo_geometry_cudf_table* table{};
    assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY && table == nullptr);
    fixture.release_caller_owner();
    assert(fixture.owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  }
  context.expect_no_inputs();
}

void envelope_exhaustion_and_recovery() {
  Context context(128, 0);
  ColumnCase first(context, CUGEO_GEOMETRY_CUDF_TYPE_INT64, Validity::bytes, Residency::host);
  ColumnCase second(context, CUGEO_GEOMETRY_CUDF_TYPE_INT64, Validity::bytes, Residency::host);
  cugeo_geometry_cudf_table* first_table{};
  assert(first.import(&first_table) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  cugeo_geometry_cudf_table* rejected = reinterpret_cast<cugeo_geometry_cudf_table*>(1);
  assert(second.import(&rejected) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && rejected == nullptr);
  cugeo_geometry_cudf_table_release(first_table);
  context.expect_no_inputs();
  cugeo_geometry_cudf_table* recovered{};
  assert(second.import(&recovered) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  cugeo_geometry_cudf_table_release(recovered);
  context.expect_no_inputs();
}

void concurrent_import_release(Context const& context) {
  constexpr std::size_t count = 8;
  std::array<std::thread, count> threads;
  std::atomic<int> failures{};
  for (auto& thread : threads) {
    thread = std::thread([&] {
      ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_INT32, Validity::bytes,
                         Residency::host);
      cugeo_geometry_cudf_table* table{};
      if (fixture.import(&table) != CUGEO_GEOMETRY_CUDF_SUCCESS || table == nullptr) {
        failures.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      inspect_import(table, fixture);
      cugeo_geometry_cudf_table_release(table);
    });
  }
  for (auto& thread : threads) thread.join();
  assert(failures.load(std::memory_order_relaxed) == 0);
  context.expect_no_inputs();
}

struct GeometryOwnerState final {
  cugeo_geometry_cuda_geometry* geometry{};
  std::atomic<int> callbacks{};
};

void geometry_owner_release(void* opaque) {
  auto* state = static_cast<GeometryOwnerState*>(opaque);
  cugeo_geometry_cuda_geometry_release(state->geometry);
  state->callbacks.fetch_add(1, std::memory_order_relaxed);
}

cugeo_geometry_cudf_external_owner* geometry_owner(GeometryOwnerState& state) {
  auto owner_desc = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
  owner_desc.state = &state;
  owner_desc.release = geometry_owner_release;
  cugeo_geometry_cudf_external_owner* owner{};
  auto diag = diagnostic();
  assert(cugeo_geometry_cudf_external_owner_create(&owner_desc, &owner, &diag) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  return owner;
}

// `geometry` (`rows` rows of the canonical planar XY `family`, version
// {version, version + 1}, absent CRS) imported as a provider spatial table
// of one non-nullable geometry sidecar whose storage `owner` keeps.
// `rejected`, when not null, is a device mask of `rows` bytes the sidecar
// carries as a decode's rejections, with `rejection_status` and
// `rejection_message`; it stays live until the table is released.
cugeo_geometry_cudf_table* import_geometry(Context const& context, cugeo_geometry_cuda_geometry* geometry,
                             cugeo_geometry_cudf_external_owner* owner, std::uint32_t family,
                             std::uint64_t rows, std::uint64_t version,
                             std::uint8_t const* rejected = nullptr,
                             cugeo_geometry_cudf_status rejection_status = CUGEO_GEOMETRY_CUDF_SUCCESS,
                             std::string_view rejection_message = {}) {
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = context.info.device_ordinal;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  access.cuda_context = context.info.cuda_context;
  access.context_identity = context.info.context_identity;

  auto table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_desc);
  table.input_id = bytes("spatial");
  table.row_domain_name = bytes("spatial_rows");
  table.row_count = rows;
  table.table_version = identity(version + 10);
  table.table_owner = identity(version + 20);
  table.row_domain_version = identity(version + 30);
  table.row_domain_owner = identity(version + 40);

  auto const type =
      *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
          family, 1u, true, false, 0, false);
  auto sidecar = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_geometry_sidecar_desc);
  sidecar.field_id = 9;
  sidecar.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  sidecar.nullable = 0;
  sidecar.layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
  sidecar.field_name = bytes("geometry");
  sidecar.type_digest = type;
  sidecar.family_mask = family;
  sidecar.axes = CUGEO_GEOMETRY_CUDF_AXES_XY;
  sidecar.srid = 0;

  sidecar.row_count = rows;
  sidecar.provider_object = geometry;

  sidecar.provider_object_kind = CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY;
  sidecar.provider_object_version = 1;
  sidecar.provider_identity =
      cugeo::geometry::cudf::test::spatial_provider_digest();
  sidecar.qualification_identity =
      cugeo::geometry::cudf::test::spatial_qualification_digest();
  sidecar.geometry_version = {version, version + 1};
  sidecar.geometry_owner = identity(version + 50);
  sidecar.row_domain_version = table.row_domain_version;
  sidecar.row_domain_owner = table.row_domain_owner;
  sidecar.storage_owner = owner;
  sidecar.cuda = &access;
  if (rejected != nullptr) {
    sidecar.rejected = rejected;
    sidecar.rejected_bytes = rows;
    sidecar.rejection_status = rejection_status;
    sidecar.rejection_message = bytes(rejection_message);
  }

  auto spatial_table = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_provider_spatial_table_desc);
  spatial_table.table = &table;
  spatial_table.geometry_count = 1;
  spatial_table.geometries = &sidecar;
  cugeo_geometry_cudf_table* imported{};
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_table_import_provider_spatial(
      context.value, &spatial_table, &imported, &diag);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::cerr << diag.message << '\n';
  assert(status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(imported != nullptr);
  return imported;
}

cugeo_geometry_cuda_memory_info spatial_memory(cugeo_geometry_cuda_context* context) {
  cugeo_geometry_cuda_memory_info result = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_memory_info);
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  assert(cugeo_geometry_cuda_context_get_memory_info(context, &result, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  return result;
}

void geometry_sidecar(Context const& context) {
  cugeo_geometry_cuda_context* spatial{};
  auto diag = diagnostic();
  assert(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(context.value, &spatial, &diag) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  assert(spatial != nullptr);
  auto const baseline = spatial_memory(spatial).owned_device_bytes;

  std::array<double, 8> coordinates{1.0, 2.0, 0.0, 0.0,
                                    3.0, 4.0, 0.0, 0.0};
  std::array<std::uint8_t, 2> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
  std::array<std::uint8_t, 2> dimensions{CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY};
  cugeo_geometry_cuda_geometry_desc geometry_desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
  geometry_desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
  geometry_desc.rows = 2;
  geometry_desc.vertices = 2;
  geometry_desc.coordinate_stride_bytes = 32;
  geometry_desc.coordinates_bytes = sizeof(coordinates);
  geometry_desc.states_bytes = states.size();
  geometry_desc.dimensions_bytes = dimensions.size();
  geometry_desc.coordinates = coordinates.data();
  geometry_desc.states = states.data();
  geometry_desc.dimensions = dimensions.data();
  geometry_desc.identity.hi = 700;
  geometry_desc.identity.lo = 701;
  geometry_desc.identity.assurance_hi = 700;
  geometry_desc.identity.assurance_lo = 701;
  geometry_desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  geometry_desc.identity.srid = 0;
  cugeo_geometry_cuda_geometry* geometry{};
  cugeo_geometry_cuda_diagnostic spatial_diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  assert(cugeo_geometry_cuda_geometry_upload(spatial, &geometry_desc, &geometry,
                               &spatial_diag) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  assert(spatial_memory(spatial).owned_device_bytes > baseline);

  GeometryOwnerState owner_state{geometry};
  auto* owner = geometry_owner(owner_state);
  auto* imported =
      import_geometry(context, geometry, owner, CUGEO_GEOMETRY_CUDF_FAMILY_POINT, 2, 700);
  cugeo_geometry_cudf_external_owner_release(owner);
  assert(owner_state.callbacks.load(std::memory_order_relaxed) == 0);
  cugeo_geometry_cudf_table_release(imported);
  assert(owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  assert(spatial_memory(spatial).owned_device_bytes == baseline);
  context.expect_no_inputs();
}

cugeo_geometry_cuda_geometry_info geometry_info(cugeo_geometry_cuda_context* context,
                                  cugeo_geometry_cuda_geometry* geometry) {
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  assert(cugeo_geometry_cuda_geometry_get_info(context, geometry, &info, &diag) ==
         CUGEO_GEOMETRY_CUDA_SUCCESS);
  return info;
}

// Host copies of `geometry`'s spans in cugeo_geometry_cuda_geometry_desc order.
std::vector<std::vector<std::uint8_t>> geometry_spans(cugeo_geometry_cuda_geometry* geometry,
                                                      cudaStream_t stream) {
  cugeo_geometry_cuda_cuda_geometry_desc view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_desc);
  cugeo_geometry_cuda_device_lease* lease{};
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto const status = cugeo_geometry_cuda_geometry_borrow_storage_device(
      geometry, reinterpret_cast<CUstream>(stream), &view, &lease, &diag);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) std::cerr << diag.message << '\n';
  assert(status == CUGEO_GEOMETRY_CUDA_SUCCESS);
  auto const& g = view.geometry;
  std::array<std::pair<void const*, std::uint64_t>, 7> const spans{{
      {g.coordinates, g.coordinates_bytes},
      {g.states, g.states_bytes},
      {g.dimensions, g.dimensions_bytes},
      {g.families, g.families_bytes},
      {g.row_parts, g.row_parts_bytes},
      {g.part_rings, g.part_rings_bytes},
      {g.ring_coordinates, g.ring_coordinates_bytes},
  }};
  std::vector<std::vector<std::uint8_t>> out;
  for (auto const& [pointer, size] : spans) {
    auto& host = out.emplace_back(size);
    if (size != 0) {
      assert(cudaMemcpyAsync(host.data(), pointer, size, cudaMemcpyDeviceToHost,
                             stream) == cudaSuccess);
    }
  }
  assert(cudaStreamSynchronize(stream) == cudaSuccess);
  assert(cugeo_geometry_cuda_device_lease_release(lease, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  return out;
}

template <class T>
std::vector<std::uint8_t> span_bytes(std::vector<T> const& values) {
  std::vector<std::uint8_t> out(values.size() * sizeof(T));
  if (!out.empty()) std::memcpy(out.data(), values.data(), out.size());
  return out;
}

// MULTIPOLYGON(EMPTY, a), MULTIPOLYGON(b, EMPTY, c) and
// MULTIPOLYGON(EMPTY, EMPTY): the provider table admits the uploaded handle
// with its four ringless parts, and the partition cache's spill and restore
// give a new handle with the same spans, row states and empty_parts. Storage
// borrows take their lease from the host budget, so the context has one.
void ringless_partition_round_trip() {
  Context const context(8 * kMiB, 512 * kMiB, kMiB);
  cugeo_geometry_cuda_context* spatial{};
  auto diag = diagnostic();
  assert(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(context.value, &spatial, &diag) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  std::vector<double> coordinates;
  std::vector<std::uint64_t> ring_coordinates{0};
  auto const box = [&](double x) {
    std::array<std::pair<double, double>, 5> const ring{
        {{x, 0.0}, {x + 1, 0.0}, {x + 1, 1.0}, {x, 1.0}, {x, 0.0}}};
    for (auto const& [px, py] : ring) {
      coordinates.insert(coordinates.end(), {px, py, 0.0, 0.0});
    }
    ring_coordinates.push_back(coordinates.size() / 4);
  };
  box(0);
  box(2);
  box(4);
  std::vector<std::uint64_t> const part_rings{0, 0, 1, 2, 2, 3, 3, 3};
  std::vector<std::uint64_t> const row_parts{0, 2, 5, 7};
  std::vector<std::uint8_t> const states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                         CUGEO_GEOMETRY_CUDA_EMPTY};
  std::vector<std::uint8_t> const dimensions(3, CUGEO_GEOMETRY_CUDA_XY);
  std::vector<std::uint8_t> const families(3, 6);
  cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
  desc.kind = CUGEO_GEOMETRY_CUDA_REGION;
  desc.rows = 3;
  desc.parts = 7;
  desc.rings = 3;
  desc.vertices = 15;
  desc.coordinate_stride_bytes = 32;
  desc.coordinates = coordinates.data();
  desc.coordinates_bytes = coordinates.size() * sizeof(double);
  desc.states = states.data();
  desc.dimensions = dimensions.data();
  desc.families = families.data();
  desc.states_bytes = desc.dimensions_bytes = desc.families_bytes = 3;
  desc.row_parts = row_parts.data();
  desc.part_rings = part_rings.data();
  desc.ring_coordinates = ring_coordinates.data();
  desc.row_parts_bytes = row_parts.size() * 8;
  desc.part_rings_bytes = part_rings.size() * 8;
  desc.ring_coordinates_bytes = ring_coordinates.size() * 8;
  desc.identity.hi = desc.identity.assurance_hi = 800;
  desc.identity.lo = desc.identity.assurance_lo = 801;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  cugeo_geometry_cuda_geometry* geometry{};
  cugeo_geometry_cuda_diagnostic spatial_diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  assert(cugeo_geometry_cuda_geometry_upload(spatial, &desc, &geometry, &spatial_diag) ==
         CUGEO_GEOMETRY_CUDA_SUCCESS);
  assert(geometry_info(spatial, geometry).empty_parts == 4);

  GeometryOwnerState owner_state{geometry};
  auto* owner = geometry_owner(owner_state);
  auto* imported = import_geometry(context, geometry, owner,
                                   CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON, 3, 800);
  cugeo_geometry_cudf_external_owner_release(owner);
  assert(imported->metadata().geometries.size() == 1);
  auto* admitted = reinterpret_cast<cugeo_geometry_cuda_geometry*>(
      imported->metadata().geometries[0].provider_object_handle);
  auto const admitted_info = geometry_info(spatial, admitted);
  assert(admitted_info.empty_parts == 4);

  cudaStream_t stream{};
  assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
         cudaSuccess);
  auto const spans = geometry_spans(admitted, stream);
  assert(spans[1] == states && spans[4] == span_bytes(row_parts) &&
         spans[5] == span_bytes(part_rings));
  {
    cugeo::geometry::cudf::detail::PartitionCache cache(
        context.value,
        cugeo::geometry::cudf::detail::RetainedLeases{
            static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state())
                ->retained_leases()
                .quarantine()});
    assert(cache.store(imported, 0, ::cuda::stream_ref{stream}));
    auto* restored = cache.restore(0, ::cuda::stream_ref{stream});
    assert(restored->metadata().geometries.size() == 1);
    auto* copy = reinterpret_cast<cugeo_geometry_cuda_geometry*>(
        restored->metadata().geometries[0].provider_object_handle);
    assert(copy != nullptr && copy != admitted);
    auto const copy_info = geometry_info(spatial, copy);
    assert(copy_info.empty_parts == 4 && copy_info.rows == admitted_info.rows &&
           copy_info.parts == admitted_info.parts &&
           copy_info.rings == admitted_info.rings &&
           copy_info.vertices == admitted_info.vertices);
    assert(geometry_spans(copy, stream) == spans);
    cugeo_geometry_cudf_table_release(restored);
  }
  assert(cudaStreamDestroy(stream) == cudaSuccess);
  cugeo_geometry_cudf_table_release(imported);
  assert(owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  context.expect_no_inputs();
}

// The geometry rejections `table` holds for its geometry 0: the mask's
// bytes, the status and the message.
std::tuple<std::vector<std::uint8_t>, cugeo_geometry_cudf_status, std::string> rejections_of(
    cugeo_geometry_cudf_table* table, cudaStream_t stream) {
  auto const* state =
      static_cast<cugeo::geometry::cudf::detail::NativeTableState const*>(table->native_state());
  auto const* rejections = state->geometry_rejections(0);
  assert(rejections != nullptr);
  assert(rejections->rows.type().id() == ::cudf::type_id::UINT8);
  std::vector<std::uint8_t> marks(static_cast<std::size_t>(rejections->rows.size()));
  assert(cudaMemcpyAsync(marks.data(), rejections->rows.head(), marks.size(),
                         cudaMemcpyDeviceToHost, stream) == cudaSuccess);
  assert(cudaStreamSynchronize(stream) == cudaSuccess);
  return {marks, rejections->status, rejections->message};
}

// A Point geometry imported with a decode's rejection mask: the table holds
// the mask with its status and message, and the partition cache's store and
// restore give a table that holds the same.
void rejection_partition_round_trip() {
  Context const context(8 * kMiB, 512 * kMiB, kMiB);
  cugeo_geometry_cuda_context* spatial{};
  auto diag = diagnostic();
  assert(cugeo_geometry_cudf_context_borrow_cugeo_geometry_cuda(context.value, &spatial, &diag) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  std::array<double, 12> coordinates{1.0, 2.0, 0.0, 0.0, 3.0, 4.0,
                                     0.0, 0.0, 5.0, 6.0, 0.0, 0.0};
  std::array<std::uint8_t, 3> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                     CUGEO_GEOMETRY_CUDA_NONEMPTY};
  std::array<std::uint8_t, 3> dimensions{CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY, CUGEO_GEOMETRY_CUDA_XY};
  cugeo_geometry_cuda_geometry_desc desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
  desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
  desc.rows = 3;
  desc.vertices = 3;
  desc.coordinate_stride_bytes = 32;
  desc.coordinates_bytes = sizeof(coordinates);
  desc.states_bytes = states.size();
  desc.dimensions_bytes = dimensions.size();
  desc.coordinates = coordinates.data();
  desc.states = states.data();
  desc.dimensions = dimensions.data();
  desc.identity.hi = desc.identity.assurance_hi = 900;
  desc.identity.lo = desc.identity.assurance_lo = 901;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  cugeo_geometry_cuda_geometry* geometry{};
  cugeo_geometry_cuda_diagnostic spatial_diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  assert(cugeo_geometry_cuda_geometry_upload(spatial, &desc, &geometry, &spatial_diag) ==
         CUGEO_GEOMETRY_CUDA_SUCCESS);

  std::vector<std::uint8_t> const marks{0, 1, 0};
  std::string const message = "invalid WKB row 1: truncated record";
  std::uint8_t* mask{};
  assert(cudaMalloc(&mask, marks.size()) == cudaSuccess);
  assert(cudaMemcpy(mask, marks.data(), marks.size(), cudaMemcpyHostToDevice) ==
         cudaSuccess);
  GeometryOwnerState owner_state{geometry};
  auto* owner = geometry_owner(owner_state);
  auto* imported = import_geometry(context, geometry, owner, CUGEO_GEOMETRY_CUDF_FAMILY_POINT,
                                   3, 900, mask, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, message);
  cugeo_geometry_cudf_external_owner_release(owner);

  cudaStream_t stream{};
  assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) ==
         cudaSuccess);
  auto const expected = std::tuple{marks, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, message};
  assert(rejections_of(imported, stream) == expected);
  {
    cugeo::geometry::cudf::detail::PartitionCache cache(
        context.value,
        cugeo::geometry::cudf::detail::RetainedLeases{
            static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state())
                ->retained_leases()
                .quarantine()});
    assert(cache.store(imported, 0, ::cuda::stream_ref{stream}));
    auto* restored = cache.restore(0, ::cuda::stream_ref{stream});
    assert(rejections_of(restored, stream) == expected);
    cugeo_geometry_cudf_table_release(restored);
  }
  assert(cudaStreamDestroy(stream) == cudaSuccess);
  cugeo_geometry_cudf_table_release(imported);
  assert(owner_state.callbacks.load(std::memory_order_relaxed) == 1);
  assert(cudaFree(mask) == cudaSuccess);
  context.expect_no_inputs();
}

}

// include/cugeo/geometry/cudf/api.h, host_allocator: when a visible device reads
// pageable memory through the host's page tables, a call on a context raises
// libcudf's allocate-host-as-pinned threshold to 16 MiB again as it starts,
// over a lower value the application set after context creation. The device
// fact is injected.
int one_device() noexcept { return 1; }
bool reads_pageable_in_stream_order(int) noexcept { return true; }

void pinned_threshold_is_raised_at_call_start(Context const& context) {
  constexpr std::size_t kRaised = std::size_t{16} << 20;
  auto const original = ::cudf::get_allocate_host_as_pinned_threshold();
  cugeo::geometry::cudf::detail::raise_host_as_pinned_threshold(
      {one_device, reads_pageable_in_stream_order});
  ::cudf::set_allocate_host_as_pinned_threshold(8192);
  ColumnCase fixture(context, CUGEO_GEOMETRY_CUDF_TYPE_INT32, Validity::all, Residency::host);
  cugeo_geometry_cudf_table* table{};
  assert(fixture.import(&table) == CUGEO_GEOMETRY_CUDF_SUCCESS && table != nullptr);
  assert(::cudf::get_allocate_host_as_pinned_threshold() == kRaised);
  cugeo_geometry_cudf_table_release(table);
  context.expect_no_inputs();
  cugeo::geometry::cudf::detail::raise_host_as_pinned_threshold();
  ::cudf::set_allocate_host_as_pinned_threshold(original);
}

// A call that throws while its thread holds a deferred host block: unwinding
// the call's scope returns the block while the call's CUDA context is still
// current, and leaves the thread's CUDA context as the call found it
// (native_context_state.hpp NativePrimaryContextScope, pinned_staging_router.hpp).
struct UnwindHost final {
  CUcontext expected{};
  std::atomic<int> returned{0};
  std::atomic<int> returned_in_context{0};

  static cugeo_geometry_cudf_status allocate(void*, std::uint64_t bytes, std::uint64_t, std::uintptr_t,
                               void** out) {
    return cudaHostAlloc(out, std::max<std::uint64_t>(bytes, 1),
                         cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess
               ? CUGEO_GEOMETRY_CUDF_SUCCESS
               : CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  }
  static void deallocate(void* state, void* pointer, std::uint64_t, std::uint64_t,
                         std::uintptr_t) {
    auto& self = *static_cast<UnwindHost*>(state);
    CUcontext current{};
    if (cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == self.expected) {
      ++self.returned_in_context;
    }
    ++self.returned;
    static_cast<void>(cudaFreeHost(pointer));
  }
  static void release(void*) {}
};

void scope_unwind_returns_deferred_host_blocks(Context const& context) {
  auto& native = context.native();
  UnwindHost host;
  host.expected = native.cuda_context();
  auto callbacks = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
  callbacks.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_HOST;
  callbacks.user_data = &host;
  callbacks.allocate = UnwindHost::allocate;
  callbacks.deallocate = UnwindHost::deallocate;
  callbacks.release = UnwindHost::release;
  auto allocator = std::make_shared<cugeo::geometry::cudf::detail::HostAllocator>(callbacks);
  cudaStream_t stream{};
  assert(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  cugeo::geometry::cuda::test_support::StreamGate gate;
  CUcontext before{};
  CUcontext after{};
  bool threw = false;
  std::thread([&] {
    assert(cuCtxGetCurrent(&before) == CUDA_SUCCESS);
    std::thread opener;
    try {
      cugeo::geometry::cudf::detail::NativePrimaryContextScope scope(
          native.cuda_context(), native.device_ordinal(), native.operations(), nullptr,
          allocator.get());
      assert(gate.hold(stream) == cudaSuccess);
      auto pinned = ::cudf::get_pinned_memory_resource();
      ::cuda::stream_ref const ordered{stream};
      void* block = pinned.allocate(ordered, 4096, 256);
      pinned.deallocate(ordered, block, 4096, 256);
      assert(host.returned.load() == 0);
      auto const waits = cugeo::geometry::cudf::detail::host_staging_release_waits();
      opener = std::thread([&, waits] {
        while (cugeo::geometry::cudf::detail::host_staging_release_waits() == waits && !gate.expired()) {
          std::this_thread::yield();
        }
        gate.open();
      });
      throw std::runtime_error{"call failed"};
    } catch (std::runtime_error const&) {
      threw = true;
    }
    opener.join();
    assert(cuCtxGetCurrent(&after) == CUDA_SUCCESS);
  }).join();
  assert(threw && !gate.expired());
  assert(host.returned.load() == 1 && host.returned_in_context.load() == 1);
  assert(before == nullptr && after == nullptr);
  assert(cudaStreamDestroy(stream) == cudaSuccess);
}

int main() {
  cuda_check(cuInit(0));
  // Its process envelope is incompatible with any other live context's.
  ringless_partition_round_trip();
  rejection_partition_round_trip();
  Context context;
  fixed_type_validity_matrix(context);
  producer_and_pointer_rejections(context);
  concurrent_import_release(context);
  geometry_sidecar(context);
  envelope_exhaustion_and_recovery();
  pinned_threshold_is_raised_at_call_start(context);
  scope_unwind_returns_deferred_host_blocks(context);
  context.expect_no_inputs();
  std::cout << "Live table import matrix: fixed types/residencies/validity, "
               "producer ordering/rejection, pointer/context rejection, content "
               "validation, concurrency, envelope recovery, geometry lifetime, "
               "ringless parts and a rejection mask through admission and "
               "partition spill/restore: "
               "PASS\n";
}
