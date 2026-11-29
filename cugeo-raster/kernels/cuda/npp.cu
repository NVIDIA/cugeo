// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Restricted NPP comparison adapter. This is deliberately not a shipping
// backend yet: NPP does not express cugeo-raster's masks/status/fill contract.
#include <cuda_runtime.h>
#include <nppi_geometry_transforms.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace {

NppStatus stream_context(uintptr_t stream_value, NppStreamContext *context) {
  *context = {};
  context->hStream = reinterpret_cast<cudaStream_t>(stream_value);
  cudaError_t result = cudaGetDevice(&context->nCudaDeviceId);
  if (result != cudaSuccess) return NPP_CUDA_KERNEL_EXECUTION_ERROR;
  struct Attribute {
    int *output;
    cudaDeviceAttr attribute;
  } attributes[] = {
      {&context->nMultiProcessorCount, cudaDevAttrMultiProcessorCount},
      {&context->nMaxThreadsPerMultiProcessor,
       cudaDevAttrMaxThreadsPerMultiProcessor},
      {&context->nMaxThreadsPerBlock, cudaDevAttrMaxThreadsPerBlock},
      {&context->nCudaDevAttrComputeCapabilityMajor,
       cudaDevAttrComputeCapabilityMajor},
      {&context->nCudaDevAttrComputeCapabilityMinor,
       cudaDevAttrComputeCapabilityMinor},
  };
  for (const auto &attribute : attributes) {
    result = cudaDeviceGetAttribute(attribute.output, attribute.attribute,
                                    context->nCudaDeviceId);
    if (result != cudaSuccess) return NPP_CUDA_KERNEL_EXECUTION_ERROR;
  }
  int shared_memory = 0;
  result = cudaDeviceGetAttribute(&shared_memory, cudaDevAttrMaxSharedMemoryPerBlock,
                                  context->nCudaDeviceId);
  if (result != cudaSuccess) return NPP_CUDA_KERNEL_EXECUTION_ERROR;
  context->nSharedMemPerBlock = static_cast<size_t>(shared_memory);
  result = cudaStreamGetFlags(context->hStream, &context->nStreamFlags);
  return result == cudaSuccess ? NPP_SUCCESS : NPP_CUDA_KERNEL_EXECUTION_ERROR;
}

bool inverse_affine(const double destination_to_source[6],
                    double source_to_destination[2][3]) {
  const double determinant = destination_to_source[1] * destination_to_source[5] -
                             destination_to_source[2] * destination_to_source[4];
  if (!std::isfinite(determinant) || determinant == 0.0) return false;
  const double inverse = 1.0 / determinant;
  source_to_destination[0][0] = destination_to_source[5] * inverse;
  source_to_destination[0][1] = -destination_to_source[2] * inverse;
  source_to_destination[1][0] = -destination_to_source[4] * inverse;
  source_to_destination[1][1] = destination_to_source[1] * inverse;
  source_to_destination[0][2] =
      -(source_to_destination[0][0] * destination_to_source[0] +
        source_to_destination[0][1] * destination_to_source[3]);
  source_to_destination[1][2] =
      -(source_to_destination[1][0] * destination_to_source[0] +
        source_to_destination[1][1] * destination_to_source[3]);
  return true;
}

}  // namespace

/* This narrow adapter exists for C1 measurement only. It accepts packed UInt16
 * C1/C3/C4 arrays, no masks/nodata/status, and no destination tile offset. The
 * caller must prefill the destination and restrict comparisons to pixels whose
 * interpolation footprint is fully valid. A zero return is NPP_SUCCESS. */
extern "C" int cugeo_raster_npp_affine_u16_impl(
    const uint16_t *source, size_t source_width, size_t source_height,
    size_t source_row_stride, uint16_t *destination, size_t destination_width,
    size_t destination_height, size_t destination_row_stride, size_t bands,
    const double destination_to_source[6], uint32_t interpolation,
    uintptr_t stream_value) {
  if (source == nullptr || destination == nullptr ||
      destination_to_source == nullptr || source_width > INT_MAX ||
      source_height > INT_MAX || destination_width > INT_MAX ||
      destination_height > INT_MAX || source_row_stride > INT_MAX ||
      destination_row_stride > INT_MAX ||
      (bands != 1 && bands != 3 && bands != 4) ||
      (interpolation != 1 && interpolation != 2))
    return NPP_BAD_ARGUMENT_ERROR;

  NppStreamContext context;
  NppStatus status = stream_context(stream_value, &context);
  if (status != NPP_SUCCESS) return status;
  double coefficients[2][3];
  if (!inverse_affine(destination_to_source, coefficients))
    return NPP_AFFINE_QUAD_INCORRECT_WARNING;
  const NppiSize source_size = {static_cast<int>(source_width),
                                static_cast<int>(source_height)};
  const NppiRect source_roi = {0, 0, static_cast<int>(source_width),
                               static_cast<int>(source_height)};
  const NppiRect destination_roi = {0, 0, static_cast<int>(destination_width),
                                    static_cast<int>(destination_height)};
  const int mode = interpolation == 1 ? NPPI_INTER_NN : NPPI_INTER_LINEAR;
  if (bands == 1)
    return nppiWarpAffine_16u_C1R_Ctx(
        source, source_size, static_cast<int>(source_row_stride), source_roi,
        destination, static_cast<int>(destination_row_stride), destination_roi,
        coefficients, mode, context);
  if (bands == 3)
    return nppiWarpAffine_16u_C3R_Ctx(
        source, source_size, static_cast<int>(source_row_stride), source_roi,
        destination, static_cast<int>(destination_row_stride), destination_roi,
        coefficients, mode, context);
  return nppiWarpAffine_16u_C4R_Ctx(
      source, source_size, static_cast<int>(source_row_stride), source_roi,
      destination, static_cast<int>(destination_row_stride), destination_roi,
      coefficients, mode, context);
}
