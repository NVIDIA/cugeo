// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/proj/proj.h"
#include "launch_safety.cuh"

#include <cuda_runtime_api.h>
#include <cmath>
#include <cstdint>

// Private, versioned launch parameters. This is deliberately outside the
// public ABI: prepared plans lower one registry method profile into this
// immutable value before enqueue.
struct cugeo_proj_cuda_plan {
  uint32_t argument_layout_version;
  uint32_t method;
  uint32_t direction;
  uint32_t variant;
  double parameters[48];
};

#include "../generated/cuda_argument_layouts.cuh"

struct cugeo_proj_device_io {
  cugeo_proj_buffer x, y, out_x, out_y;
  cugeo_proj_bitmap input_validity, output_validity;
  cugeo_proj_status_buffer status;
  bool has_input_validity, has_output_validity;
};

__device__ __forceinline__ double cugeo_proj_load64(const cugeo_proj_buffer& b,
                                                  size_t i) {
  return *reinterpret_cast<const double*>(
      static_cast<const char*>(b.data) + b.offset_bytes + i * b.stride_bytes);
}

__device__ __forceinline__ void cugeo_proj_store64(const cugeo_proj_buffer& b,
                                                 size_t i, double value) {
  *reinterpret_cast<double*>(static_cast<char*>(b.data) + b.offset_bytes +
                            i * b.stride_bytes) = value;
}

__device__ __forceinline__ bool cugeo_proj_valid_at(const cugeo_proj_bitmap* b,
                                                  size_t i) {
  if (!b) return true;
  const size_t bit = b->bit_offset + i;
  return (b->data[bit / 8] >> (bit % 8)) & 1;
}

// A projection kernel's row status for a row outside an implementation
// bound (CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS). Never a public
// status: cugeo_proj_public_status reports it as CUGEO_PROJ_ROW_OUT_OF_DOMAIN
// once the plan's last stage or the route's projection step has written it.
inline constexpr uint8_t CUGEO_PROJ_ROW_OUTSIDE_LIMITS = 0x83;

__device__ __forceinline__ uint8_t cugeo_proj_public_status(uint8_t status) {
  return status == CUGEO_PROJ_ROW_OUTSIDE_LIMITS ? CUGEO_PROJ_ROW_OUT_OF_DOMAIN
                                                 : status;
}

// Whether PROJ's forward preparation (fwd_prepare) rejects a geographic input
// in degrees: a latitude more than 1e-12 radians beyond a pole, or a longitude
// beyond 10 radians, which PROJ reports as an invalid coordinate before any
// projection arithmetic.
__device__ __forceinline__ bool cugeo_proj_reference_rejects_geographic(
    double lon_degrees, double lat_degrees) {
  constexpr double kDegreesToRadians = 3.14159265358979323846 / 180.0;
  constexpr double kHalfPi = 3.14159265358979323846 / 2.0;
  const double lam = lon_degrees * kDegreesToRadians;
  const double phi = lat_degrees * kDegreesToRadians;
  return fabs(phi) - kHalfPi > 1e-12 || lam > 10.0 || lam < -10.0;
}

// The status of a forward geographic input that an implementation bound
// rejects: the reference's own rejection when PROJ's preparation rejects it
// too, else the implementation limit.
__device__ __forceinline__ uint8_t cugeo_proj_geographic_bound_status(
    double lon_degrees, double lat_degrees) {
  return cugeo_proj_reference_rejects_geographic(lon_degrees, lat_degrees)
             ? CUGEO_PROJ_ROW_OUT_OF_DOMAIN
             : CUGEO_PROJ_ROW_OUTSIDE_LIMITS;
}

// The cause of a row from a status that has a single cause: every status of
// an operation without a grid stage.
__device__ __forceinline__ uint8_t cugeo_proj_status_failure(uint8_t status) {
  switch (status) {
    case CUGEO_PROJ_ROW_INVALID_INPUT:
      return CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT;
    case CUGEO_PROJ_ROW_OUT_OF_DOMAIN:
      return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN;
    case CUGEO_PROJ_ROW_OUTSIDE_LIMITS:
      return CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS;
    case CUGEO_PROJ_ROW_NUMERICAL_FAILURE:
      return CUGEO_PROJ_ROW_FAILURE_NUMERICAL;
    default:
      return CUGEO_PROJ_ROW_FAILURE_NONE;
  }
}

__device__ __forceinline__ void cugeo_proj_status_at(
    const cugeo_proj_status_buffer& b, size_t i, uint8_t value) {
  b.data[b.offset_bytes + i * b.stride_bytes] = value;
}

static __global__ void cugeo_proj_validity_kernel(cugeo_proj_device_io io) {
  if (!io.has_output_validity) return;
  const size_t first = io.output_validity.bit_offset / 8;
  const size_t end_bit = io.output_validity.bit_offset + io.x.count;
  const size_t last = end_bit / 8 + (end_bit % 8 != 0);
  const size_t byte =
      first + static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (byte >= last) return;
  uint8_t selected = 0;
  uint8_t values = 0;
  #pragma unroll
  for (unsigned k = 0; k < 8; ++k) {
    const size_t bit = byte * 8 + k;
    if (bit < io.output_validity.bit_offset ||
        bit >= io.output_validity.bit_offset + io.x.count)
      continue;
    const size_t row = bit - io.output_validity.bit_offset;
    const uint8_t status =
        io.status.data[io.status.offset_bytes + row * io.status.stride_bytes];
    const uint8_t mask = uint8_t(1u << k);
    selected |= mask;
    if (status != CUGEO_PROJ_ROW_NULL_INPUT) values |= mask;
  }
  cugeo_proj_atomic_bitmap_update(io.output_validity, byte, selected, values);
}
