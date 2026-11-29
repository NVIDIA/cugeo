// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "checked_gather.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda.h>

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cudf::detail;

namespace {

void cuda_check(CUresult status) { assert(status == CUDA_SUCCESS); }

class PrimaryContext final {
 public:
  PrimaryContext() {
    cuda_check(cuInit(0));
    CUdevice device{};
    cuda_check(cuDeviceGet(&device, 0));
    cuda_check(cuDevicePrimaryCtxRetain(&context_, device));
    device_ = device;
  }
  PrimaryContext(PrimaryContext const&) = delete;
  PrimaryContext& operator=(PrimaryContext const&) = delete;
  ~PrimaryContext() { cuda_check(cuDevicePrimaryCtxRelease(device_)); }

  CUcontext get() const noexcept { return context_; }

 private:
  CUdevice device_{};
  CUcontext context_{};
};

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
  ::cuda::stream_ref ref() const noexcept {
    return ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_)};
  }

 private:
  CUcontext context_{};
  CUstream stream_{};
};

class DeviceBuffer final {
 public:
  DeviceBuffer(CUcontext context, std::size_t bytes)
      : context_(context), bytes_(bytes) {
    assert(bytes != 0);
    CurrentContext current(context_);
    cuda_check(cuMemAlloc(&pointer_, bytes));
  }
  DeviceBuffer(DeviceBuffer const&) = delete;
  DeviceBuffer& operator=(DeviceBuffer const&) = delete;
  ~DeviceBuffer() {
    CurrentContext current(context_);
    cuda_check(cuMemFree(pointer_));
  }

  template <class T, std::size_t Size>
  void copy_from(std::array<T, Size> const& input) const {
    static_assert(sizeof(input) == sizeof(T) * Size);
    assert(sizeof(input) <= bytes_);
    CurrentContext current(context_);
    cuda_check(cuMemcpyHtoD(pointer_, input.data(), sizeof(input)));
    cuda_check(cuCtxSynchronize());
  }

  CUdeviceptr pointer() const noexcept { return pointer_; }

 private:
  CUcontext context_{};
  CUdeviceptr pointer_{};
  std::size_t bytes_{};
};

struct LifetimeState final {
  CUcontext context{};
  int context_references{};
  int resource_references{};
  int context_depth{};
  CheckedGatherQuarantine* quarantined{};
};

cugeo_geometry_cudf_status retain_context(void* opaque) noexcept {
  auto& state = *static_cast<LifetimeState*>(opaque);
  ++state.context_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release_context(void* opaque) noexcept {
  auto& state = *static_cast<LifetimeState*>(opaque);
  if (state.context_depth != 0 || state.context_references != 1) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  --state.context_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status retain_resource(void* opaque) noexcept {
  auto& state = *static_cast<LifetimeState*>(opaque);
  ++state.resource_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release_resource(void* opaque) noexcept {
  auto& state = *static_cast<LifetimeState*>(opaque);
  if (state.context_depth != 1 || state.resource_references != 1) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  --state.resource_references;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status enter_primary(void* opaque) noexcept {
  auto& state = *static_cast<LifetimeState*>(opaque);
  if (state.context_depth != 0 ||
      cuCtxPushCurrent(state.context) != CUDA_SUCCESS) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  state.context_depth = 1;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status leave_primary(void* opaque) noexcept {
  auto& state = *static_cast<LifetimeState*>(opaque);
  if (state.context_depth != 1) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  CUcontext popped{};
  if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS || popped != state.context) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  state.context_depth = 0;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void quarantine(void* opaque, CheckedGatherQuarantine* closure) noexcept {
  auto& state = *static_cast<LifetimeState*>(opaque);
  assert(state.quarantined == nullptr);
  state.quarantined = closure;
}

CheckedGatherLifetimeOps lifetime(LifetimeState& state) {
  return {retain_context, release_context, retain_resource, release_resource,
          enter_primary, leave_primary, quarantine, &state, &state, &state};
}

CheckedGatherRequest request(DeviceBuffer const& map, std::uint64_t rows) {
  CheckedGatherRequest value{};
  value.source_rows = 4;
  value.map_rows = rows;
  value.result_rows = rows;
  value.map_value_bytes = rows * sizeof(std::uint64_t);
  value.map_values = static_cast<std::uintptr_t>(map.pointer());
  value.map_index_type = CUGEO_GEOMETRY_CUDF_INDEX_UNSIGNED64;
  value.source_side = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT;
  value.map_side = CUGEO_GEOMETRY_CUDF_INDEX_ROLE_RIGHT;
  value.source_domain = {0x1234, 0x5678};
  value.map_domain = value.source_domain;
  return value;
}

void expect_retired(LifetimeState const& state) {
  assert(state.context_references == 0);
  assert(state.resource_references == 0);
  assert(state.context_depth == 0);
  assert(state.quarantined == nullptr);
}

}

int main() {
  PrimaryContext primary;
  Stream stream(primary.get());
  rmm::mr::cuda_memory_resource resource;

  DeviceBuffer integers(primary.get(), 4 * sizeof(std::int64_t));
  DeviceBuffer measures(primary.get(), 4 * sizeof(double));
  DeviceBuffer integer_validity(primary.get(), sizeof(::cudf::bitmask_type));
  integers.copy_from(std::array<std::int64_t, 4>{10, 20, 30, 40});
  measures.copy_from(std::array<double, 4>{1.5, 2.5, 3.5, 4.5});
  integer_validity.copy_from(
      std::array<std::uint8_t, sizeof(::cudf::bitmask_type)>{0b1101, 0, 0, 0});
  std::vector<::cudf::column_view> columns{
      {::cudf::data_type{::cudf::type_id::INT64}, 4,
       reinterpret_cast<void const*>(integers.pointer()),
       reinterpret_cast<::cudf::bitmask_type const*>(integer_validity.pointer()),
       1},
      {::cudf::data_type{::cudf::type_id::FLOAT64}, 4,
       reinterpret_cast<void const*>(measures.pointer()), nullptr, 0}};
  ::cudf::table_view projected{columns};

  DeviceBuffer map(primary.get(), 4 * sizeof(std::uint64_t));
  map.copy_from(std::array<std::uint64_t, 4>{3, 1, 1, 0});
  LifetimeState state{primary.get()};
  {
    auto result = execute_checked_gather(
        request(map, 4), &projected, stream.ref(),
        rmm::device_async_resource_ref{resource}, real_native_relational_ops(),
        lifetime(state));
    assert(result && result.owner() != nullptr);
    assert(state.context_references == 1);
    assert(state.resource_references == 1);
    assert(state.context_depth == 0);

    auto const gathered = static_cast<::cudf::table*>(result.owner())->view();
    assert(gathered.num_rows() == 4 && gathered.num_columns() == 2);
    std::array<std::int64_t, 4> observed_integers{};
    std::array<double, 4> observed_measures{};
    std::array<std::uint8_t, 1> observed_validity{};
    assert(gathered.column(0).null_count() == 2);
    assert(gathered.column(1).null_count() == 0);
    {
      CurrentContext current(primary.get());
      cuda_check(cuMemcpyDtoHAsync(
          observed_integers.data(),
          reinterpret_cast<CUdeviceptr>(gathered.column(0).data<std::int64_t>()),
          sizeof(observed_integers), stream.get()));
      cuda_check(cuMemcpyDtoHAsync(
          observed_measures.data(),
          reinterpret_cast<CUdeviceptr>(gathered.column(1).data<double>()),
          sizeof(observed_measures), stream.get()));
      cuda_check(cuMemcpyDtoHAsync(
          observed_validity.data(),
          reinterpret_cast<CUdeviceptr>(gathered.column(0).null_mask()),
          sizeof(observed_validity), stream.get()));
      cuda_check(cuStreamSynchronize(stream.get()));
    }
    assert((observed_integers == std::array<std::int64_t, 4>{40, 20, 20, 10}));
    assert((observed_measures == std::array<double, 4>{4.5, 2.5, 2.5, 1.5}));
    assert((observed_validity[0] & 0x0f) == 0b1001);
  }
  expect_retired(state);

  DeviceBuffer invalid_map(primary.get(), 2 * sizeof(std::uint64_t));
  invalid_map.copy_from(std::array<std::uint64_t, 2>{0, 4});
  bool rejected{};
  try {
    auto result = execute_checked_gather(
        request(invalid_map, 2), &projected, stream.ref(),
        rmm::device_async_resource_ref{resource}, real_native_relational_ops(),
        lifetime(state));
    (void)result;
  } catch (StatusError const& error) {
    rejected = error.status() == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
  }
  assert(rejected);
  expect_retired(state);

  std::cout << "live checked gather passed: uint64 validation/narrowing, "
               "reordered duplicate nullable libcudf rows, invalid-index "
               "rejection, and retained context/resource retirement\n";
}
