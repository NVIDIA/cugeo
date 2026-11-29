// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "table_materialization_ops.hpp"

#include "api_boundary.hpp"

#include "cuda_status.hpp"
#include "table_validity_kernels.hpp"

#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <limits>
#include <new>

namespace cugeo::geometry::cudf::detail {
namespace {

cugeo_geometry_cudf_status map_cuda(cudaError_t status) noexcept {
  return cuda_status(status);
}

cugeo_geometry_cudf_status allocate_buffer(std::uint64_t bytes, std::size_t alignment,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref resource,
                             MaterializedBuffer* output) noexcept {
  if (output == nullptr || alignment == 0 ||
      bytes > std::numeric_limits<std::size_t>::max()) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  *output = {};
  try {
    auto* owner = new rmm::device_buffer{static_cast<std::size_t>(bytes),
                                         alignment, stream, resource};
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

void destroy_buffer(MaterializedBuffer* buffer, ::cuda::stream_ref) noexcept {
  if (buffer == nullptr) return;
  delete static_cast<rmm::device_buffer*>(buffer->owner);
  *buffer = {};
}

cugeo_geometry_cudf_status copy_host_to_device(void* output, void const* input,
                                 std::uint64_t bytes,
                                 ::cuda::stream_ref stream) noexcept {
  if (bytes == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  return map_cuda(cudaMemcpyAsync(output, input, static_cast<std::size_t>(bytes),
                                  cudaMemcpyHostToDevice, stream.get()));
}

cugeo_geometry_cudf_status copy_device_to_device(void* output, void const* input,
                                   std::uint64_t bytes,
                                   ::cuda::stream_ref stream) noexcept {
  if (bytes == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  return map_cuda(cudaMemcpyAsync(output, input, static_cast<std::size_t>(bytes),
                                  cudaMemcpyDeviceToDevice, stream.get()));
}

cugeo_geometry_cudf_status memset_device(void* output, int value, std::uint64_t bytes,
                           ::cuda::stream_ref stream) noexcept {
  if (bytes == 0) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  return map_cuda(cudaMemsetAsync(output, value, static_cast<std::size_t>(bytes),
                                  stream.get()));
}

cugeo_geometry_cudf_status clear_validation(CUdeviceptr address, std::size_t bytes,
                              ::cuda::stream_ref stream) noexcept {
  return memset_device(reinterpret_cast<void*>(address), 0, bytes, stream);
}

cugeo_geometry_cudf_status read_validation(CUdeviceptr address,
                             DeviceValidationStatus* output,
                             ::cuda::stream_ref stream) noexcept {
  if (output == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  return map_cuda(cudaMemcpyAsync(output, reinterpret_cast<void*>(address),
                                  sizeof(*output), cudaMemcpyDeviceToHost,
                                  stream.get()));
}

cugeo_geometry_cudf_status synchronize(::cuda::stream_ref stream) noexcept {
  return map_cuda(cudaStreamSynchronize(stream.get()));
}

TableMaterializationOps const kRealOps{
    allocate_buffer,
    destroy_buffer,
    copy_host_to_device,
    copy_device_to_device,
    memset_device,
    clear_validation,
    launch_table_content_validation_kernel,
    read_validation,
    launch_table_mask_pack_kernel,
    synchronize};

}

TableMaterializationOps const& real_table_materialization_ops() noexcept {
  return kRealOps;
}

}
