// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native fp64 EPSG:9602 WGS 84 geographic/geocentric conversion.
//
// The inverse consumes arithmetic calibrated during preparation against the
// selected host operation; enqueue retains only device execution work.

#include "cugeo/proj/geocentric.h"
#include "../common/abi_validation.cuh"
#include "../common/execution_release.hpp"
#include "../common/native_status.cuh"
#include "../common/runtime.cuh"
#include "../resources/device_memory.cuh"
#include "geocentric/rows.cuh"
#include "geocentric/validation.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>

struct cugeo_proj_geocentric_prepared_v1 {
  cugeo_proj_geocentric_plan_v1 plan;
  uintptr_t context;
  cugeo_proj_cuda_plan projection_plan;
  bool has_projection_plan;
  double polar_semi_minor_metres;
  double polar_height_offset_metres;
  GeocentricNormalization normalization;
  cugeo_proj_device_resource *resource;
};

struct cugeo_proj_geocentric_workspace_v1 {
  uintptr_t context;
  const cugeo_proj_geocentric_prepared_v1 *prepared;
  cugeo_proj_device_resource *resource;
  size_t maximum_rows;
  void *scratch;
  size_t scratch_bytes;
  cudaEvent_t event;
  std::atomic<bool> busy;
  bool captured;
  cudaStream_t stream;
};

// Kernel arguments own bitmap descriptors by value. The descriptor data
// pointers still refer to caller-owned device allocations whose lifetime is
// retained by the execution handle.
struct DeviceGeocentricIo {
  cugeo_proj_buffer x, y, z, out_x, out_y, out_z;
  cugeo_proj_bitmap input_validity, output_validity;
  cugeo_proj_status_buffer status;
  bool has_input_validity, has_output_validity;
};

namespace {

using cugeo_proj_abi::bitmap_ok;
using cugeo_proj_abi::buffer_ok;
using cugeo_proj_abi::status_ok;

constexpr unsigned kThreads = 256;
extern "C" cudaError_t cugeo_proj_launch_cylindrical(
    cugeo_proj_device_io io, const cugeo_proj_cuda_plan *plan,
    cudaStream_t stream);
extern "C" int cugeo_proj_cuda_enqueue(
    const cugeo_proj_transform_io *, const cugeo_proj_cuda_plan *, uintptr_t,
    uintptr_t, void *, int *, int, int, char *, size_t);
extern "C" int cugeo_proj_cuda_preload(const cugeo_proj_cuda_plan *, uintptr_t,
                                      const cugeo_proj_device_resource *,
                                      char *, size_t);

__host__ __device__ bool height_zero_profile(uint32_t profile) {
  return profile == CUGEO_PROJ_GEOCENTRIC_WGS84_HEIGHT_ZERO_EPSG_9602_V1 ||
         profile ==
             CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1 ||
         profile ==
             CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1;
}

__host__ __device__ bool projected_profile(uint32_t profile) {
  return profile ==
             CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1 ||
         profile ==
             CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1;
}

cugeo_proj_error_code set_error(cugeo_proj_error *error, cugeo_proj_error_code code,
                             const char *message) {
  if (error != nullptr && error->abi_size == sizeof(cugeo_proj_error)) {
    error->code = static_cast<uint32_t>(code);
    std::snprintf(error->message, sizeof(error->message), "%s", message);
  }
  return code;
}

void clear_error(cugeo_proj_error *error) {
  if (error != nullptr && error->abi_size == sizeof(cugeo_proj_error)) {
    error->code = CUGEO_PROJ_SUCCESS;
    error->message[0] = '\0';
  }
}

bool error_abi(const cugeo_proj_error *error) {
  return error == nullptr || error->abi_size == sizeof(cugeo_proj_error);
}

bool exact_plan(const cugeo_proj_geocentric_plan_v1 &plan) {
  const bool promotion = height_zero_profile(plan.profile);
  const uint32_t source =
      plan.profile ==
              CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1
          ? 3857
      : plan.profile == CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1
          ? 32631
      : promotion ? 4326
                  : (plan.direction == CUGEO_PROJ_GEOCENTRIC_FORWARD_V1 ? 4979
                                                                      : 4978);
  const uint32_t target =
      plan.direction == CUGEO_PROJ_GEOCENTRIC_FORWARD_V1 ? 4978 : 4979;
  return plan.argument_layout_version ==
             CUGEO_PROJ_GEOCENTRIC_ARGUMENT_LAYOUT_VERSION &&
         ((plan.profile == CUGEO_PROJ_GEOCENTRIC_WGS84_EPSG_9602_V1 &&
           plan.direction <= CUGEO_PROJ_GEOCENTRIC_INVERSE_V1 &&
           plan.dimensions == 3) ||
          (promotion && plan.direction == CUGEO_PROJ_GEOCENTRIC_FORWARD_V1 &&
           plan.dimensions == 2)) &&
         plan.source_epsg == source &&
         plan.target_epsg == target && plan.method_code == 9602 &&
         plan.always_xy == 1 && plan.semi_major_metres == 6378137.0 &&
         plan.eccentricity_squared == 0.0066943799901413165 &&
         plan.height_min_metres == -200000.0 &&
         plan.height_max_metres == 200000.0 &&
         plan.ecef_component_xy_max_metres == 6578137.0 &&
         plan.ecef_component_z_max_metres == 6556752.314245179 &&
         plan.ecef_radius_min_metres == 6156752.314245179 &&
         plan.ecef_radius_max_metres == 6578137.0;
}

__global__ void geocentric_validity_kernel(DeviceGeocentricIo io) {
  if (!io.has_output_validity) return;
  const size_t first = io.output_validity.bit_offset / 8;
  const size_t last =
      (io.output_validity.bit_offset + io.x.count + 7) / 8;
  const size_t byte = first + static_cast<size_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (byte >= last) return;
  uint8_t selected = 0;
  uint8_t values = 0;
#pragma unroll
  for (unsigned bit_in_byte = 0; bit_in_byte < 8; ++bit_in_byte) {
    const size_t bit = byte * 8 + bit_in_byte;
    if (bit < io.output_validity.bit_offset ||
        bit >= io.output_validity.bit_offset + io.x.count) {
      continue;
    }
    const size_t row = bit - io.output_validity.bit_offset;
    const bool valid =
        valid_at(io.has_input_validity ? &io.input_validity : nullptr, row);
    const uint8_t mask = static_cast<uint8_t>(1u << bit_in_byte);
    selected |= mask;
    if (valid) values |= mask;
  }
  cugeo_proj_atomic_bitmap_update(io.output_validity, byte, selected, values);
}

__global__ void __launch_bounds__(256)
    geocentric_transform_kernel(cugeo_proj_geocentric_plan_v1 plan,
                                DeviceGeocentricIo io,
                                double polar_semi_minor_metres,
                                double polar_height_offset_metres,
                                GeocentricNormalization normalization) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  const double quiet_nan = nan("");
  if (!valid_at(io.has_input_validity ? &io.input_validity : nullptr, row)) {
    store64(io.out_x, row, quiet_nan);
    store64(io.out_y, row, quiet_nan);
    store64(io.out_z, row, quiet_nan);
    status_at(io.status, row, CUGEO_PROJ_ROW_NULL_INPUT);
    return;
  }
  const double x = load64(io.x, row);
  const double y = load64(io.y, row);
  const bool promotion = height_zero_profile(plan.profile);
  const double z = promotion ? 0.0 : load64(io.z, row);
  if (!isfinite(x) || !isfinite(y) || (!promotion && !isfinite(z))) {
    store64(io.out_x, row, quiet_nan);
    store64(io.out_y, row, quiet_nan);
    store64(io.out_z, row, quiet_nan);
    status_at(io.status, row, CUGEO_PROJ_ROW_INVALID_INPUT);
    return;
  }

  uint8_t status = CUGEO_PROJ_ROW_OK;
  double output_x = quiet_nan;
  double output_y = quiet_nan;
  double output_z = quiet_nan;
  if (plan.direction == CUGEO_PROJ_GEOCENTRIC_FORWARD_V1) {
    if (x < -180.0 || x > 180.0 || y < -90.0 || y > 90.0 ||
        z < plan.height_min_metres || z > plan.height_max_metres) {
      status = CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
    } else if (!geographic_to_geocentric(plan, x, y, z, &output_x,
                                         &output_y, &output_z)) {
      status = CUGEO_PROJ_ROW_NUMERICAL_FAILURE;
    }
  } else {
    const double radius = hypot(hypot(x, y), z);
    if (fabs(x) > plan.ecef_component_xy_max_metres ||
        fabs(y) > plan.ecef_component_xy_max_metres ||
        fabs(z) > plan.ecef_component_z_max_metres ||
        radius < plan.ecef_radius_min_metres ||
        radius > plan.ecef_radius_max_metres) {
      status = CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
    } else if (!geocentric_to_geographic(plan, x, y, z, &output_x,
                                         &output_y, &output_z,
                                         polar_semi_minor_metres,
                                         polar_height_offset_metres,
                                         normalization)) {
      status = CUGEO_PROJ_ROW_NUMERICAL_FAILURE;
    } else if ((x != 0.0 || y != 0.0) &&
               (output_z < plan.height_min_metres ||
                output_z > plan.height_max_metres)) {
      output_x = output_y = output_z = quiet_nan;
      status = CUGEO_PROJ_ROW_OUT_OF_DOMAIN;
    }
  }
  store64(io.out_x, row, output_x);
  store64(io.out_y, row, output_y);
  store64(io.out_z, row, output_z);
  status_at(io.status, row, status);
}

__global__ void __launch_bounds__(256) projected_geocentric_transform_kernel(
    cugeo_proj_geocentric_plan_v1 plan, DeviceGeocentricIo io,
    const double *longitude_degrees, const double *latitude_degrees,
    const uint8_t *projection_status) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.x.count) return;
  const double quiet_nan = nan("");
  uint8_t status = projection_status[row];
  double output_x = quiet_nan;
  double output_y = quiet_nan;
  double output_z = quiet_nan;
  if (status == CUGEO_PROJ_ROW_OK) {
    const double longitude = longitude_degrees[row];
    const double latitude = latitude_degrees[row];
    if (!geographic_to_geocentric(plan, longitude, latitude, 0.0,
                                         &output_x, &output_y, &output_z)) {
      status = CUGEO_PROJ_ROW_NUMERICAL_FAILURE;
    }
  }
  store64(io.out_x, row, output_x);
  store64(io.out_y, row, output_y);
  store64(io.out_z, row, output_z);
  status_at(io.status, row, cugeo_proj_public_status(status));
}

cugeo_proj_buffer contiguous_buffer(void *data, size_t bytes, size_t count) {
  return cugeo_proj_buffer{sizeof(cugeo_proj_buffer), 0, data, bytes, 0,
                        sizeof(double), count};
}

cugeo_proj_status_buffer contiguous_status(void *data, size_t count) {
  return cugeo_proj_status_buffer{sizeof(cugeo_proj_status_buffer), 0,
                               static_cast<uint8_t *>(data), count, 0, 1,
                               count};
}

}  // namespace

extern "C" cugeo_proj_error_code cugeo_proj_geocentric_prepare_cuda_impl(
    const cugeo_proj_geocentric_plan_v1 *plan,
    const cugeo_proj_cuda_plan *projection_plan,
    double polar_semi_minor_metres, double polar_height_offset_metres,
    GeocentricNormalization normalization, uintptr_t context,
    cugeo_proj_device_resource *resource,
    cugeo_proj_geocentric_prepared_v1 **out, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (out == nullptr) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric prepared output is null");
  }
  *out = nullptr;
  if (plan == nullptr || context == 0) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric plan and explicit CUDA context are required");
  }
  if (!exact_plan(*plan)) {
    return set_error(error, CUGEO_PROJ_UNSUPPORTED,
                     "geocentric descriptor is not the registered immutable profile");
  }
  if (projected_profile(plan->profile) != (projection_plan != nullptr)) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric projection descriptor does not match the profile");
  }
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      reinterpret_cast<uintptr_t>(current) != context) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "current context does not match geocentric context");
  }
  char message[CUGEO_PROJ_ERROR_MESSAGE_CAPACITY]{};
  const int admitted =
      cugeo_proj_device_resource_admit(resource, context, message, sizeof(message));
  if (admitted != 0)
    return set_error(error, cugeo_proj_native_error_code(admitted), message);
  cudaFuncAttributes attributes{};
  cudaError_t preload = cudaFuncGetAttributes(
      &attributes, geocentric_validity_kernel);
  if (preload == cudaSuccess) {
    preload = projected_profile(plan->profile)
                  ? cudaFuncGetAttributes(
                        &attributes, projected_geocentric_transform_kernel)
                  : cudaFuncGetAttributes(&attributes,
                                          geocentric_transform_kernel);
  }
  if (preload != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(preload);
    return set_error(error, cugeo_proj_runtime_error_code(preload),
                     cudaGetErrorString(preload));
  }
  if (projection_plan != nullptr) {
    const int preloaded = cugeo_proj_cuda_preload(
        projection_plan, context, resource, message, sizeof(message));
    if (preloaded != 0)
      return set_error(error, cugeo_proj_native_error_code(preloaded), message);
  }
  const cugeo_proj_cuda_plan stored_projection =
      projection_plan != nullptr ? *projection_plan : cugeo_proj_cuda_plan{};
  auto *prepared = new (std::nothrow) cugeo_proj_geocentric_prepared_v1{
      *plan, context, stored_projection, projection_plan != nullptr,
      polar_semi_minor_metres, polar_height_offset_metres, normalization,
      resource};
  if (prepared == nullptr) {
    return set_error(error, CUGEO_PROJ_INTERNAL_ERROR,
                     "geocentric prepared allocation failed");
  }
  cugeo_proj_device_resource_retain(resource);
  *out = prepared;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_geocentric_prepared_release_v1_impl(
    cugeo_proj_geocentric_prepared_v1 *prepared) {
  if (prepared == nullptr) return;
  cugeo_proj_device_resource_drop(prepared->resource);
  delete prepared;
}

extern "C" cugeo_proj_error_code cugeo_proj_geocentric_prepared_copy_v1_impl(
    const cugeo_proj_geocentric_prepared_v1 *prepared,
    cugeo_proj_geocentric_plan_v1 *plan, uintptr_t *context,
    cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (prepared == nullptr || plan == nullptr || context == nullptr) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric prepared, plan output, and context output are required");
  }
  if (!exact_plan(prepared->plan) || prepared->context == 0 ||
      projected_profile(prepared->plan.profile) !=
          prepared->has_projection_plan) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric prepared state is invalid");
  }
  *plan = prepared->plan;
  *context = prepared->context;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code
cugeo_proj_geocentric_workspace_create_for_count_v1_impl(
    const cugeo_proj_geocentric_prepared_v1 *prepared, size_t maximum_rows,
    cugeo_proj_geocentric_workspace_v1 **out, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (prepared == nullptr || out == nullptr) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric prepared plan and workspace output are required");
  }
  *out = nullptr;
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      reinterpret_cast<uintptr_t>(current) != prepared->context) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "current context does not match geocentric context");
  }
  if (projected_profile(prepared->plan.profile) &&
      maximum_rows > SIZE_MAX / (2 * sizeof(double) + sizeof(uint8_t))) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric workspace row capacity overflows size_t");
  }
  const size_t scratch_bytes = projected_profile(prepared->plan.profile)
                                   ? maximum_rows *
                                         (2 * sizeof(double) + sizeof(uint8_t))
                                   : 0;
  cugeo_proj_device_resource *resource = prepared->resource;
  char message[CUGEO_PROJ_ERROR_MESSAGE_CAPACITY]{};
  int status = cugeo_proj_device_resource_admit(resource, prepared->context,
                                                message, sizeof(message));
  void *scratch = nullptr;
  if (status == 0)
    status = cugeo_proj_device_allocate(resource, scratch_bytes, &scratch,
                                        message, sizeof(message));
  if (status != 0)
    return set_error(error, cugeo_proj_native_error_code(status), message);
  cudaEvent_t event = nullptr;
  const cudaError_t event_status =
      cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
  if (event_status != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(event_status);
    cugeo_proj_device_deallocate(resource, scratch, scratch_bytes);
    return set_error(error, cugeo_proj_runtime_error_code(event_status),
                     cudaGetErrorString(event_status));
  }
  auto *workspace = new (std::nothrow) cugeo_proj_geocentric_workspace_v1{
      prepared->context, prepared, resource, maximum_rows, scratch,
      scratch_bytes, event, false, false, nullptr};
  if (workspace == nullptr) {
    cudaEventDestroy(event);
    cugeo_proj_device_deallocate(resource, scratch, scratch_bytes);
    return set_error(error, CUGEO_PROJ_INTERNAL_ERROR,
                     "geocentric workspace allocation failed");
  }
  cugeo_proj_device_resource_retain(resource);
  *out = workspace;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_geocentric_execution_wait_v1_impl(
    cugeo_proj_geocentric_execution_v1 *execution, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (execution == nullptr || !execution->busy.load()) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric execution is null or released");
  }
  if (execution->captured) {
    const CUresult synchronized =
        cuStreamSynchronize(reinterpret_cast<CUstream>(execution->stream));
    return synchronized == CUDA_SUCCESS
               ? CUGEO_PROJ_SUCCESS
               : set_error(error, cugeo_proj_driver_error_code(synchronized),
                           "geocentric fallback stream synchronization failed");
  }
  const cudaError_t result = cudaEventSynchronize(execution->event);
  if (result != cudaSuccess)
    cugeo_proj_cuda_consume_owned_runtime_error(result);
  return result == cudaSuccess ? CUGEO_PROJ_SUCCESS
                               : set_error(error,
                                           cugeo_proj_runtime_error_code(result),
                                           cudaGetErrorString(result));
}

extern "C" cugeo_proj_error_code cugeo_proj_geocentric_execution_query_v1_impl(
    cugeo_proj_geocentric_execution_v1 *execution, int *complete,
    cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (execution == nullptr || complete == nullptr || !execution->busy.load()) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric execution/complete is null or released");
  }
  if (execution->captured) {
    const CUresult result =
        cuStreamQuery(reinterpret_cast<CUstream>(execution->stream));
    if (result == CUDA_ERROR_NOT_READY) {
      *complete = 0;
      return CUGEO_PROJ_SUCCESS;
    }
    if (result != CUDA_SUCCESS) {
      return set_error(error, cugeo_proj_driver_error_code(result),
                       "geocentric fallback stream query failed");
    }
    *complete = 1;
    return CUGEO_PROJ_SUCCESS;
  }
  const cudaError_t result = cudaEventQuery(execution->event);
  if (result == cudaErrorNotReady) {
    *complete = 0;
    return CUGEO_PROJ_SUCCESS;
  }
  if (result != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(result);
    return set_error(error, cugeo_proj_runtime_error_code(result),
                     cudaGetErrorString(result));
  }
  *complete = 1;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_geocentric_execution_release_v1_impl(
    cugeo_proj_geocentric_execution_v1 *execution) {
  cugeo_proj_cuda_detail::release_execution(
      execution, [](cugeo_proj_geocentric_execution_v1 *value) {
        cugeo_proj_error ignored{sizeof(cugeo_proj_error), 0, {0}};
        return cugeo_proj_geocentric_execution_wait_v1_impl(value, &ignored);
      });
}

extern "C" void cugeo_proj_geocentric_workspace_release_v1_impl(
    cugeo_proj_geocentric_workspace_v1 *workspace) {
  if (workspace == nullptr) return;
  cugeo_proj_geocentric_execution_release_v1_impl(workspace);
  if (workspace->busy.load()) return;
  cudaEventDestroy(workspace->event);
  cugeo_proj_device_deallocate(workspace->resource, workspace->scratch,
                               workspace->scratch_bytes);
  cugeo_proj_device_resource_drop(workspace->resource);
  delete workspace;
}

extern "C" cugeo_proj_error_code cugeo_proj_geocentric_enqueue_v1_impl(
    const cugeo_proj_geocentric_prepared_v1 *prepared,
    cugeo_proj_geocentric_workspace_v1 *workspace,
    const cugeo_proj_geocentric_io_v1 *io, uintptr_t stream_value,
    cugeo_proj_geocentric_execution_v1 **execution, cugeo_proj_error *error) {
  if (!error_abi(error)) return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_error(error);
  if (prepared == nullptr || workspace == nullptr || io == nullptr ||
      execution == nullptr) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric enqueue argument is null");
  }
  *execution = nullptr;
  if (workspace->prepared != prepared ||
      workspace->context != prepared->context || !exact_plan(prepared->plan)) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric workspace/prepared plan mismatch");
  }
  if (io->abi_size != sizeof(*io) || io->reserved != 0) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "invalid geocentric IO ABI");
  }
  const size_t count = io->x.count;
  const bool promotion = height_zero_profile(prepared->plan.profile);
  if (count > workspace->maximum_rows || !buffer_ok(io->x, count) ||
      !buffer_ok(io->y, count) ||
      (promotion ? !unused_buffer_ok(io->z) : !buffer_ok(io->z, count)) ||
      !buffer_ok(io->out_x, count) || !buffer_ok(io->out_y, count) ||
      !buffer_ok(io->out_z, count) || !status_ok(io->status, count) ||
      !bitmap_ok(io->input_validity, count) ||
      !bitmap_ok(io->output_validity, count)) {
    return set_error(error, CUGEO_PROJ_BUFFER_ERROR,
                     "invalid geocentric IO count, extent, stride, bitmap, or capacity");
  }
  if (!cugeo_proj_bitmap_words_in_extent(io->output_validity, count)) {
    return set_error(error, CUGEO_PROJ_BUFFER_ERROR, CUGEO_PROJ_BITMAP_WORDS_MESSAGE);
  }
  if (!(promotion ? promotion_overlap_ok(*io, count)
                  : overlap_ok(*io, count))) {
    return set_error(error, CUGEO_PROJ_BUFFER_ERROR,
                     "geocentric IO overlaps except for exact all-field in-place");
  }
  if (!context_ok(*io, prepared->context, stream_value, count)) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric context, stream, or device pointer mismatch");
  }
  if (count != 0 && (count - 1) / kThreads + 1 >
                        static_cast<size_t>(INT_MAX)) {
    return set_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                     "geocentric row count exceeds CUDA grid coverage");
  }
  bool expected = false;
  const cudaError_t inherited = cugeo_proj_cuda_launch_ready();
  if (inherited != cudaSuccess) {
    return set_error(error, CUGEO_PROJ_CUDA_ERROR,
                     "pre-existing CUDA runtime error before geocentric enqueue");
  }
  if (!workspace->busy.compare_exchange_strong(expected, true)) {
    return set_error(error, CUGEO_PROJ_WORKSPACE_BUSY,
                     "geocentric workspace is busy");
  }
  bool possibly_submitted = false;
  auto fail = [&](cugeo_proj_error_code code, const char *message) {
    if (possibly_submitted) {
      workspace->captured = true;
      workspace->stream = reinterpret_cast<cudaStream_t>(stream_value);
      *execution = workspace;
    } else {
      workspace->busy.store(false);
    }
    return set_error(error, code, message);
  };

  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaError_t capture = cudaStreamIsCapturing(
      reinterpret_cast<cudaStream_t>(stream_value), &capture_status);
  if (capture != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(capture);
    return fail(cugeo_proj_runtime_error_code(capture),
                cudaGetErrorString(capture));
  }
  workspace->captured = capture_status != cudaStreamCaptureStatusNone;
  workspace->stream = reinterpret_cast<cudaStream_t>(stream_value);
  DeviceGeocentricIo device_io{};
  device_io.x = io->x;
  device_io.y = io->y;
  device_io.z = io->z;
  device_io.out_x = io->out_x;
  device_io.out_y = io->out_y;
  device_io.out_z = io->out_z;
  device_io.status = io->status;
  device_io.has_input_validity = io->input_validity != nullptr;
  device_io.has_output_validity = io->output_validity != nullptr;
  if (io->input_validity != nullptr)
    device_io.input_validity = *io->input_validity;
  if (io->output_validity != nullptr)
    device_io.output_validity = *io->output_validity;
  if (count != 0) {
    possibly_submitted = true;
    if (io->output_validity != nullptr) {
      const size_t first = io->output_validity->bit_offset / 8;
      const size_t last =
          (io->output_validity->bit_offset + count + 7) / 8;
      const size_t validity_blocks = (last - first - 1) / kThreads + 1;
      const cudaError_t inherited_validity = cugeo_proj_cuda_launch_ready();
      if (inherited_validity != cudaSuccess) {
        return fail(CUGEO_PROJ_CUDA_ERROR,
                    cudaGetErrorString(inherited_validity));
      }
      geocentric_validity_kernel<<<static_cast<unsigned>(validity_blocks),
                                    kThreads, 0, workspace->stream>>>(device_io);
      const cudaError_t launch = cugeo_proj_cuda_launch_result();
      if (launch != cudaSuccess) {
        return fail(cugeo_proj_runtime_error_code(launch),
                    cudaGetErrorString(launch));
      }
    }
    const size_t transform_blocks = (count - 1) / kThreads + 1;
    cudaError_t launch = cudaSuccess;
    if (projected_profile(prepared->plan.profile)) {
      const size_t ordinate_bytes = workspace->maximum_rows * sizeof(double);
      auto *longitude = static_cast<double *>(workspace->scratch);
      auto *latitude = reinterpret_cast<double *>(
          static_cast<uint8_t *>(workspace->scratch) + ordinate_bytes);
      auto *projection_status = static_cast<uint8_t *>(workspace->scratch) +
                                2 * ordinate_bytes;
      cugeo_proj_device_io projection_io{};
      projection_io.x = io->x;
      projection_io.y = io->y;
      projection_io.out_x = contiguous_buffer(longitude, ordinate_bytes, count);
      projection_io.out_y = contiguous_buffer(latitude, ordinate_bytes, count);
      projection_io.status = contiguous_status(projection_status, count);
      if (io->input_validity != nullptr) {
        projection_io.input_validity = *io->input_validity;
        projection_io.has_input_validity = true;
      }
      if (prepared->plan.profile ==
          CUGEO_PROJ_GEOCENTRIC_WEB_MERCATOR_HEIGHT_ZERO_EPSG_9602_V1) {
        launch = cugeo_proj_launch_cylindrical(
            projection_io, &prepared->projection_plan, workspace->stream);
      } else {
        cugeo_proj_transform_io projection_transform{
            sizeof(cugeo_proj_transform_io),
            0,
            projection_io.x,
            projection_io.y,
            projection_io.out_x,
            projection_io.out_y,
            io->input_validity,
            nullptr,
            projection_io.status,
            nullptr};
        int nested_captured = 0;
        char nested_message[CUGEO_PROJ_ERROR_MESSAGE_CAPACITY]{};
        const int result = cugeo_proj_cuda_enqueue(
            &projection_transform, &prepared->projection_plan,
            prepared->context,
            stream_value, nullptr, &nested_captured, 1, 0, nested_message,
            sizeof(nested_message));
        if (result != 0)
          return fail(cugeo_proj_native_cuda_error_code(result), nested_message);
        if ((nested_captured != 0) != workspace->captured)
          return fail(CUGEO_PROJ_CUDA_ERROR,
                      "capture state changed during UTM enqueue");
      }
      if (launch == cudaSuccess) {
        launch = cugeo_proj_cuda_launch_ready();
      }
      if (launch == cudaSuccess) {
        projected_geocentric_transform_kernel
            <<<static_cast<unsigned>(transform_blocks), kThreads, 0,
               workspace->stream>>>(prepared->plan, device_io, longitude,
                                     latitude, projection_status);
        launch = cugeo_proj_cuda_launch_result();
      }
    } else {
      launch = cugeo_proj_cuda_launch_ready();
      if (launch == cudaSuccess) {
      geocentric_transform_kernel<<<static_cast<unsigned>(transform_blocks),
                                    kThreads, 0, workspace->stream>>>(
          prepared->plan, device_io, prepared->polar_semi_minor_metres,
          prepared->polar_height_offset_metres, prepared->normalization);
      launch = cugeo_proj_cuda_launch_result();
      }
    }
    if (launch != cudaSuccess) {
      return fail(cugeo_proj_runtime_error_code(launch),
                  cudaGetErrorString(launch));
    }
  }
  if (!workspace->captured) {
    possibly_submitted = true;
    const cudaError_t recorded =
        cudaEventRecord(workspace->event, workspace->stream);
    if (recorded != cudaSuccess) {
      cugeo_proj_cuda_consume_owned_runtime_error(recorded);
      return fail(cugeo_proj_runtime_error_code(recorded),
                  cudaGetErrorString(recorded));
    }
  }
  *execution = workspace;
  return CUGEO_PROJ_SUCCESS;
}
