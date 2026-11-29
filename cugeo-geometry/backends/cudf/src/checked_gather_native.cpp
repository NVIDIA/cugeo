// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "checked_gather.hpp"

#include "api_boundary.hpp"

#include "checked_gather_kernels.hpp"
#include "cuda_status.hpp"
#include "cudf_compat.hpp"
#include "validity_aware_views.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace cugeo::geometry::cudf::detail {
namespace {

static_assert(std::is_same_v<::cudf::size_type, std::int32_t>);

cugeo_geometry_cudf_status map_cuda(cudaError_t status) noexcept {
  return cuda_status(status);
}

cugeo_geometry_cudf_status projected_row_count(void const* projected,
                                 std::uint64_t* rows) noexcept {
  if (projected == nullptr || rows == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto const count = static_cast<::cudf::table_view const*>(projected)->num_rows();
  if (count < 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  *rows = static_cast<std::uint64_t>(count);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status allocate(std::uint64_t bytes, std::size_t alignment,
                      ::cuda::stream_ref stream,
                      rmm::device_async_resource_ref resource,
                      GatherDeviceBuffer* output) noexcept {
  if (output == nullptr || bytes == 0 || alignment == 0 ||
      bytes > std::numeric_limits<std::size_t>::max()) {
    return bytes > std::numeric_limits<std::size_t>::max()
               ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
               : CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  *output = {};
  try {
    auto* owner = new rmm::device_buffer{
        static_cast<std::size_t>(bytes), alignment, stream, resource};
    output->owner = owner;
    output->data = owner->data();
    output->size_bytes = owner->size();
    output->capacity_bytes = owner->capacity();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status destroy_buffer(GatherDeviceBuffer* buffer,
                            ::cuda::stream_ref) noexcept {
  if (buffer == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  try {
    delete static_cast<rmm::device_buffer*>(buffer->owner);
    *buffer = {};
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (...) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

cugeo_geometry_cudf_status clear_status(void* status, std::size_t bytes,
                          ::cuda::stream_ref stream) noexcept {
  if (status == nullptr || bytes != sizeof(std::uint32_t)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return map_cuda(cudaMemsetAsync(status, 0, bytes, stream.get()));
}

cugeo_geometry_cudf_status read_status(void const* status, std::uint32_t* output,
                         ::cuda::stream_ref stream) noexcept {
  if (status == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  return map_cuda(cudaMemcpyAsync(output, status, sizeof(*output),
                                  cudaMemcpyDeviceToHost, stream.get()));
}

cugeo_geometry_cudf_status synchronize_status(::cuda::stream_ref stream) noexcept {
  return map_cuda(cudaStreamSynchronize(stream.get()));
}

cugeo_geometry_cudf_status gather(void const* projected, void const* narrowed,
                    std::int32_t map_rows, GatherBoundsPolicy bounds,
                    GatherNegativeIndexPolicy negative,
                    ::cuda::stream_ref stream,
                    rmm::device_async_resource_ref resource,
                    void** output) noexcept {
  if (output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  *output = nullptr;
  if (projected == nullptr || map_rows < 0 ||
      (map_rows != 0 && narrowed == nullptr) ||
      bounds != GatherBoundsPolicy::dont_check ||
      negative != GatherNegativeIndexPolicy::not_allowed) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  try {
    auto const& projected_view =
        *static_cast<::cudf::table_view const*>(projected);
    auto safe_columns = operation_validity_aware_columns(projected_view);
    auto const safe_projected = ::cudf::table_view{safe_columns};
    ::cudf::column_view const map{
        ::cudf::data_type{::cudf::type_id::INT32},
        static_cast<::cudf::size_type>(map_rows), narrowed, nullptr, 0};
    auto result = cudf_compat::gather(
        safe_projected, map,
        ::cudf::out_of_bounds_policy::DONT_CHECK,
        ::cudf::negative_index_policy::NOT_ALLOWED, stream, resource, resource);
    *output = result.release();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status destroy_gathered(void* table) noexcept {
  if (table == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  try {
    delete static_cast<::cudf::table*>(table);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (...) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

NativeRelationalOps const kRealOps{
    projected_row_count,
    allocate,
    destroy_buffer,
    clear_status,
    launch_checked_gather_validation_kernel,
    read_status,
    synchronize_status,
    gather,
    destroy_gathered,
    true};

}

NativeRelationalOps const& real_native_relational_ops() noexcept {
  return kRealOps;
}

}
