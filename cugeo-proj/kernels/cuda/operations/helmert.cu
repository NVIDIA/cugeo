// SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native fp64 geographic-domain Helmert coordinate-operation artifact.
//
// Geodetic/ECEF conversion and the first-order Helmert matrix follow the
// corresponding EPSG methods and conventions.
//
// Modified for explicit EPSG method identity, Position Vector and Coordinate
// Frame conventions, static and coordinate-epoch rate evaluation, forward and
// inverse operation direction, mandatory height, optional per-row epoch,
// strided buffers, validity, bounded row domains and statuses,
// exact in-place execution, and caller-owned streams. Licensed under
// Apache-2.0; integration must retain the repository THIRD_PARTY_NOTICES entry.
// No PROJ source was copied. PROJ is used only as the independent test oracle.

#include "cugeo/proj/helmert.h"
#include "../common/launch_safety.cuh"
#include "helmert/rows.cuh"
#include "helmert_plan.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>

struct cugeo_proj_helmert_prepared_v1 {
  cugeo_proj_helmert_plan_v1 plan;
  uintptr_t context;
};

struct cugeo_proj_helmert_workspace_v1 {
  const cugeo_proj_helmert_prepared_v1* prepared;
  cudaEvent_t event;
  std::atomic<bool> busy;
};

namespace {

using cugeo_proj_helmert::registered_plan_matches;
using cugeo_proj_helmert::valid_context;
using cugeo_proj_helmert::valid_io;
using cugeo_proj_helmert::valid_plan;

constexpr unsigned kThreads = 256;

__global__ void helmert_validity_kernel_v1(cugeo_proj_helmert_io_v1 io) {
  if (!io.has_output_validity) return;
  const size_t first = io.output_validity.bit_offset / 8;
  const size_t last =
      (io.output_validity.bit_offset + io.longitude.count + 7) / 8;
  const size_t byte = first + static_cast<size_t>(blockIdx.x) * blockDim.x +
                      threadIdx.x;
  if (byte >= last) return;
  uint8_t selected = 0;
  uint8_t values = 0;
  #pragma unroll
  for (unsigned k = 0; k < 8; ++k) {
    const size_t bit = byte * 8 + k;
    if (bit < io.output_validity.bit_offset ||
        bit >= io.output_validity.bit_offset + io.longitude.count) {
      continue;
    }
    const size_t row = bit - io.output_validity.bit_offset;
    const bool valid = !io.has_input_validity || valid_at(io.input_validity, row);
    const uint8_t mask = static_cast<uint8_t>(1u << k);
    selected |= mask;
    if (valid) values |= mask;
  }
  cugeo_proj_atomic_bitmap_update(io.output_validity, byte, selected, values);
}

template <bool FixedQ62>
__global__ void __launch_bounds__(256) helmert_transform_kernel_v1(
    cugeo_proj_helmert_plan_v1 plan, cugeo_proj_helmert_io_v1 io) {
  const size_t row =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= io.longitude.count) return;

  const double quiet_nan = nan("");
  if (io.has_input_validity && !valid_at(io.input_validity, row)) {
    store64(io.out_longitude, row, quiet_nan);
    store64(io.out_latitude, row, quiet_nan);
    store64(io.out_height, row, quiet_nan);
    if (plan.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1) {
      store64(io.out_epoch, row, quiet_nan);
    }
    status_at(io.status, row, CUGEO_PROJ_ROW_NULL_INPUT);
    return;
  }

  // Load the complete row before any output store so matching descriptors are
  // safe for exact in-place execution.
  const double in_lon = load64(io.longitude, row);
  const double in_lat = load64(io.latitude, row);
  const double in_height = load64(io.height, row);
  const double in_epoch =
      plan.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1
          ? load64(io.epoch, row)
          : plan.coordinate_epoch_year;
  if (!isfinite(in_lon) || !isfinite(in_lat) || !isfinite(in_height) ||
      (plan.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1 &&
       !isfinite(in_epoch))) {
    store64(io.out_longitude, row, quiet_nan);
    store64(io.out_latitude, row, quiet_nan);
    store64(io.out_height, row, quiet_nan);
    if (plan.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1) {
      store64(io.out_epoch, row, quiet_nan);
    }
    status_at(io.status, row, CUGEO_PROJ_ROW_INVALID_INPUT);
    return;
  }

  double out_lon, out_lat, out_height, out_epoch;
  const RowResult result =
      transform_row<FixedQ62>(plan, io, row, in_lon, in_lat, in_height,
                              &out_lon, &out_lat, &out_height, &out_epoch);
  if (result != RowResult::kOk) {
    out_lon = quiet_nan;
    out_lat = quiet_nan;
    out_height = quiet_nan;
    out_epoch = quiet_nan;
  }
  store64(io.out_longitude, row, out_lon);
  store64(io.out_latitude, row, out_lat);
  store64(io.out_height, row, out_height);
  if (plan.epoch_mode == CUGEO_PROJ_HELMERT_PER_ROW_EPOCH_V1) {
    store64(io.out_epoch, row, out_epoch);
  }
  status_at(io.status, row, static_cast<uint8_t>(result));
}

}  // namespace

template <bool FixedQ62>
cudaError_t launch_helmert(const cugeo_proj_helmert_plan_v1* plan,
                           const cugeo_proj_helmert_io_v1* io,
                           cudaStream_t stream) {
  if (plan == nullptr || io == nullptr || !valid_plan(*plan) ||
      !valid_io(*plan, *io)) {
    return cudaErrorInvalidValue;
  }
  if (!valid_context(*plan, *io, stream)) return cudaErrorInvalidResourceHandle;
  const cudaError_t inherited = cugeo_proj_cuda_launch_ready();
  if (inherited != cudaSuccess) return inherited;
  const size_t count = io->longitude.count;
  if (count == 0) return cudaSuccess;
  const size_t transform_blocks = (count - 1) / kThreads + 1;
  if (transform_blocks > static_cast<size_t>(INT_MAX)) {
    return cudaErrorInvalidConfiguration;
  }
  auto settle_possible_submission = [stream](cudaError_t failure) {
    CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
    const CUresult capture = cuStreamIsCapturing(
        reinterpret_cast<CUstream>(stream), &capture_status);
    if (capture == CUDA_SUCCESS &&
        capture_status == CU_STREAM_CAPTURE_STATUS_NONE) {
      if (cuStreamSynchronize(reinterpret_cast<CUstream>(stream)) !=
          CUDA_SUCCESS)
        return cudaErrorUnknown;
    }
    return failure;
  };
  if (io->has_output_validity) {
    const size_t first = io->output_validity.bit_offset / 8;
    const size_t last =
        (io->output_validity.bit_offset + count + 7) / 8;
    const size_t bytes = last - first;
    const size_t validity_blocks = (bytes - 1) / kThreads + 1;
    if (validity_blocks > static_cast<size_t>(INT_MAX)) {
      return cudaErrorInvalidConfiguration;
    }
    helmert_validity_kernel_v1<<<validity_blocks, kThreads, 0, stream>>>(*io);
    cudaError_t status = cugeo_proj_cuda_launch_result();
    if (status != cudaSuccess) return settle_possible_submission(status);
  }
  const cudaError_t inherited_transform = cugeo_proj_cuda_launch_ready();
  if (inherited_transform != cudaSuccess)
    return settle_possible_submission(inherited_transform);
  helmert_transform_kernel_v1<FixedQ62>
      <<<transform_blocks, kThreads, 0, stream>>>(*plan, *io);
  const cudaError_t status = cugeo_proj_cuda_launch_result();
  return status == cudaSuccess ? status : settle_possible_submission(status);
}

extern "C" cudaError_t cugeo_proj_launch_helmert_v1(
    const cugeo_proj_helmert_plan_v1* plan, const cugeo_proj_helmert_io_v1* io,
    cudaStream_t stream) {
  return launch_helmert<false>(plan, io, stream);
}

extern "C" cudaError_t cugeo_proj_launch_helmert_fixed_q62_v1(
    const cugeo_proj_helmert_plan_v1* plan, const cugeo_proj_helmert_io_v1* io,
    cudaStream_t stream) {
  return launch_helmert<true>(plan, io, stream);
}

namespace {

cugeo_proj_error_code preload_helmert(
    const cugeo_proj_helmert_plan_v1* plan, uintptr_t expected_context,
    cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error)) {
    return CUGEO_PROJ_INVALID_ARGUMENT;
  }
  clear_public_error(error);
  if (plan == nullptr || expected_context == 0 ||
      !registered_plan_matches(*plan)) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "registered Helmert plan and CUDA context are required");
  }
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      reinterpret_cast<uintptr_t>(current) != expected_context) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "current context does not match Helmert context");
  }
  cudaFuncAttributes attributes{};
  cudaError_t result =
      cudaFuncGetAttributes(&attributes, helmert_validity_kernel_v1);
  if (result == cudaSuccess) {
    result = cudaFuncGetAttributes(&attributes,
                                   helmert_transform_kernel_v1<false>);
  }
  if (result == cudaSuccess) {
    result = cudaFuncGetAttributes(&attributes,
                                   helmert_transform_kernel_v1<true>);
  }
  if (result != cudaSuccess)
    cugeo_proj_cuda_consume_owned_runtime_error(result);
  return result == cudaSuccess
             ? CUGEO_PROJ_SUCCESS
             : public_error(error, CUGEO_PROJ_CUDA_ERROR,
                            cudaGetErrorString(result));
}

cugeo_proj_error_code public_enqueue(const cugeo_proj_helmert_plan_v1* plan,
                                  const cugeo_proj_helmert_io_v1* io,
                                  uintptr_t expected_context,
                                  uintptr_t stream,
                                  bool fixed_q62,
                                  cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error)) {
    return CUGEO_PROJ_INVALID_ARGUMENT;
  }
  clear_public_error(error);
  if (plan == nullptr || io == nullptr || expected_context == 0) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "Helmert plan, IO, and CUDA context are required");
  }
  if (!registered_plan_matches(*plan)) {
    return public_error(error, CUGEO_PROJ_UNSUPPORTED,
                        "Helmert descriptor does not match a registered immutable profile");
  }
  CUcontext current = nullptr;
  CUresult driver_status = cuCtxGetCurrent(&current);
  if (driver_status != CUDA_SUCCESS || current == nullptr) {
    return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                        "no CUDA context is current");
  }
  if (reinterpret_cast<uintptr_t>(current) != expected_context) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "current CUDA context does not match Helmert context");
  }
  if (!valid_io(*plan, *io)) {
    return public_error(error, CUGEO_PROJ_BUFFER_ERROR,
                        "invalid Helmert IO ABI, buffer, bitmap, bitmap word padding, status, arity, or overlap");
  }
  if (!valid_context(*plan, *io, reinterpret_cast<cudaStream_t>(stream))) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "Helmert stream or device pointer context mismatch");
  }
  const cudaError_t inherited = cugeo_proj_cuda_launch_ready();
  if (inherited != cudaSuccess) {
    char detail[CUGEO_PROJ_ERROR_MESSAGE_CAPACITY]{};
    std::snprintf(detail, sizeof(detail),
                  "pre-existing CUDA runtime error before Helmert enqueue: %s",
                  cudaGetErrorString(inherited));
    return public_error(error, CUGEO_PROJ_CUDA_ERROR, detail);
  }
  const cudaError_t status =
      fixed_q62
          ? cugeo_proj_launch_helmert_fixed_q62_v1(
                plan, io, reinterpret_cast<cudaStream_t>(stream))
          : cugeo_proj_launch_helmert_v1(plan, io,
                                      reinterpret_cast<cudaStream_t>(stream));
  if (status == cudaSuccess) return CUGEO_PROJ_SUCCESS;
  if (status == cudaErrorInvalidValue ||
      status == cudaErrorInvalidConfiguration ||
      status == cudaErrorInvalidResourceHandle) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "invalid Helmert descriptor, buffer, overlap, stream, or context");
  }
  return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                      cudaGetErrorString(status));
}

cugeo_proj_error_code completion_query(cudaEvent_t event, int* complete,
                                    cugeo_proj_error* error) {
  if (event == nullptr || complete == nullptr)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "completion event and output are required");
  const cudaError_t result = cudaEventQuery(event);
  if (result == cudaErrorNotReady) {
    *complete = 0;
    return CUGEO_PROJ_SUCCESS;
  }
  if (result != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(result);
    return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                        cudaGetErrorString(result));
  }
  *complete = 1;
  return CUGEO_PROJ_SUCCESS;
}

cugeo_proj_error_code completion_wait(cudaEvent_t event, cugeo_proj_error* error) {
  if (event == nullptr)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "completion event is required");
  const cudaError_t result = cudaEventSynchronize(event);
  if (result != cudaSuccess)
    cugeo_proj_cuda_consume_owned_runtime_error(result);
  return result == cudaSuccess
             ? CUGEO_PROJ_SUCCESS
             : public_error(error, CUGEO_PROJ_CUDA_ERROR,
                            cudaGetErrorString(result));
}

cugeo_proj_error_code validate_execution_context(
    const cugeo_proj_helmert_workspace_v1* execution, cugeo_proj_error* error) {
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current == nullptr)
    return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                        "no CUDA context is current");
  if (reinterpret_cast<uintptr_t>(current) != execution->prepared->context)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "current context does not match Helmert execution");
  return CUGEO_PROJ_SUCCESS;
}

cugeo_proj_error_code execution_finish(cugeo_proj_helmert_workspace_v1* execution,
                                    bool wait, int* complete,
                                    cugeo_proj_error* error) {
  if (execution == nullptr || !execution->busy.load(std::memory_order_acquire))
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "active Helmert execution is required");
  const cugeo_proj_error_code context =
      validate_execution_context(execution, error);
  if (context != CUGEO_PROJ_SUCCESS) return context;
  if (wait) {
    const cugeo_proj_error_code result = completion_wait(execution->event, error);
    if (complete != nullptr) *complete = result == CUGEO_PROJ_SUCCESS ? 1 : 0;
    return result;
  }
  return completion_query(execution->event, complete, error);
}

}  // namespace

extern "C" cugeo_proj_error_code cugeo_proj_helmert_preload_v1_impl(
    const cugeo_proj_helmert_plan_v1* plan, uintptr_t expected_context,
    cugeo_proj_error* error) {
  return preload_helmert(plan, expected_context, error);
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_enqueue_v1_impl(
    const cugeo_proj_helmert_plan_v1* plan, const cugeo_proj_helmert_io_v1* io,
    uintptr_t cuda_context, uintptr_t stream, cugeo_proj_error* error) {
  return public_enqueue(plan, io, cuda_context, stream, false, error);
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_enqueue_fixed_q62_v1_impl(
    const cugeo_proj_helmert_plan_v1* plan, const cugeo_proj_helmert_io_v1* io,
    uintptr_t cuda_context, uintptr_t stream, cugeo_proj_error* error) {
  return public_enqueue(plan, io, cuda_context, stream, true, error);
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_enqueue_with_event_v1_impl(
    const cugeo_proj_helmert_plan_v1* plan, const cugeo_proj_helmert_io_v1* io,
    uintptr_t cuda_context, uintptr_t stream, uintptr_t completion_event,
    uint32_t fixed_q62, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  if (completion_event == 0 || fixed_q62 > 1) {
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "a caller-owned CUDA event and valid implementation selector are required");
  }
  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  if (cuStreamIsCapturing(reinterpret_cast<CUstream>(stream),
                          &capture_status) != CUDA_SUCCESS)
    return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                        "Helmert stream capture query failed before enqueue");
  const cugeo_proj_error_code result =
      public_enqueue(plan, io, cuda_context, stream, fixed_q62 != 0, error);
  if (result != CUGEO_PROJ_SUCCESS) return result;
  const cudaError_t record = cudaEventRecord(
      reinterpret_cast<cudaEvent_t>(completion_event),
      reinterpret_cast<cudaStream_t>(stream));
  if (record == cudaSuccess) return CUGEO_PROJ_SUCCESS;
  cugeo_proj_cuda_consume_owned_runtime_error(record);

  // Recording can fail after the launch has already borrowed caller storage.
  // Outside capture, synchronize the stream before returning the error so the
  // caller may safely release the borrowed resources despite lacking a usable
  // completion event.  During capture no device work has executed; ending an
  // invalidated capture remains the caller's responsibility.
  if (capture_status == CU_STREAM_CAPTURE_STATUS_NONE) {
    if (cuStreamSynchronize(reinterpret_cast<CUstream>(stream)) !=
        CUDA_SUCCESS)
      return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                          "Helmert completion event record and fallback stream synchronization failed");
  }
  return public_error(error, CUGEO_PROJ_CUDA_ERROR, cudaGetErrorString(record));
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_completion_query_v1_impl(
    uintptr_t completion_event, int* complete, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  return completion_query(reinterpret_cast<cudaEvent_t>(completion_event),
                          complete, error);
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_completion_wait_v1_impl(
    uintptr_t completion_event, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  return completion_wait(reinterpret_cast<cudaEvent_t>(completion_event), error);
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_prepare_cuda_v1_impl(
    const cugeo_proj_helmert_plan_v1* plan, uintptr_t cuda_context,
    cugeo_proj_helmert_prepared_v1** out, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  if (out == nullptr)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "prepared output is required");
  *out = nullptr;
  const cugeo_proj_error_code preload =
      preload_helmert(plan, cuda_context, error);
  if (preload != CUGEO_PROJ_SUCCESS) return preload;
  auto* prepared = new (std::nothrow) cugeo_proj_helmert_prepared_v1{*plan,
                                                                  cuda_context};
  if (prepared == nullptr)
    return public_error(error, CUGEO_PROJ_INTERNAL_ERROR,
                        "Helmert prepared allocation failed");
  *out = prepared;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" void cugeo_proj_helmert_prepared_release_v1_impl(
    cugeo_proj_helmert_prepared_v1* prepared) {
  delete prepared;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_workspace_create_v1_impl(
    const cugeo_proj_helmert_prepared_v1* prepared,
    cugeo_proj_helmert_workspace_v1** out, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  if (out == nullptr)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "workspace output is required");
  *out = nullptr;
  if (prepared == nullptr)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "prepared Helmert transform is required");
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
      reinterpret_cast<uintptr_t>(current) != prepared->context)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "current context does not match prepared Helmert transform");
  cudaEvent_t event = nullptr;
  const cudaError_t created =
      cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
  if (created != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(created);
    return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                        cudaGetErrorString(created));
  }
  auto* workspace = new (std::nothrow) cugeo_proj_helmert_workspace_v1{
      prepared, event, false};
  if (workspace == nullptr) {
    (void)cudaEventDestroy(event);
    return public_error(error, CUGEO_PROJ_INTERNAL_ERROR,
                        "Helmert workspace allocation failed");
  }
  *out = workspace;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_execution_release_v1_impl(
    cugeo_proj_helmert_workspace_v1* execution, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  if (execution == nullptr ||
      !execution->busy.load(std::memory_order_acquire))
    return CUGEO_PROJ_SUCCESS;
  const cugeo_proj_error_code result =
      execution_finish(execution, true, nullptr, error);
  if (result != CUGEO_PROJ_SUCCESS) return result;
  execution->busy.store(false, std::memory_order_release);
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_workspace_release_v1_impl(
    cugeo_proj_helmert_workspace_v1* workspace, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  if (workspace == nullptr) return CUGEO_PROJ_SUCCESS;
  const cugeo_proj_error_code release =
      cugeo_proj_helmert_execution_release_v1_impl(workspace, error);
  if (release != CUGEO_PROJ_SUCCESS) return release;
  const cugeo_proj_error_code context =
      validate_execution_context(workspace, error);
  if (context != CUGEO_PROJ_SUCCESS) return context;
  const cudaError_t destroyed = cudaEventDestroy(workspace->event);
  if (destroyed != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(destroyed);
    return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                        cudaGetErrorString(destroyed));
  }
  delete workspace;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_enqueue_prepared_v1_impl(
    const cugeo_proj_helmert_prepared_v1* prepared,
    cugeo_proj_helmert_workspace_v1* workspace,
    const cugeo_proj_helmert_io_v1* io, uintptr_t stream, uint32_t fixed_q62,
    cugeo_proj_helmert_workspace_v1** execution, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  if (execution == nullptr)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "execution output is required");
  *execution = nullptr;
  if (prepared == nullptr || workspace == nullptr ||
      workspace->prepared != prepared || fixed_q62 > 1)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "matching prepared transform, workspace, and valid implementation selector are required");
  bool expected = false;
  if (!workspace->busy.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel))
    return public_error(error, CUGEO_PROJ_WORKSPACE_BUSY,
                        "Helmert workspace is busy");
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaError_t capture = cudaStreamIsCapturing(
      reinterpret_cast<cudaStream_t>(stream), &capture_status);
  if (capture != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(capture);
    workspace->busy.store(false, std::memory_order_release);
    return public_error(error, CUGEO_PROJ_CUDA_ERROR,
                        cudaGetErrorString(capture));
  }
  if (capture_status != cudaStreamCaptureStatusNone) {
    workspace->busy.store(false, std::memory_order_release);
    return public_error(error, CUGEO_PROJ_CAPTURE_ERROR,
                        "prepared Helmert enqueue does not support stream capture");
  }
  const cugeo_proj_error_code result =
      cugeo_proj_helmert_enqueue_with_event_v1_impl(
          &prepared->plan, io, prepared->context, stream,
          reinterpret_cast<uintptr_t>(workspace->event), fixed_q62, error);
  if (result != CUGEO_PROJ_SUCCESS) {
    workspace->busy.store(false, std::memory_order_release);
    return result;
  }
  *execution = workspace;
  return CUGEO_PROJ_SUCCESS;
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_execution_query_v1_impl(
    cugeo_proj_helmert_workspace_v1* execution, int* complete,
    cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  if (complete == nullptr)
    return public_error(error, CUGEO_PROJ_INVALID_ARGUMENT,
                        "completion output is required");
  return execution_finish(execution, false, complete, error);
}

extern "C" cugeo_proj_error_code cugeo_proj_helmert_execution_wait_v1_impl(
    cugeo_proj_helmert_workspace_v1* execution, cugeo_proj_error* error) {
  if (error != nullptr && error->abi_size != sizeof(cugeo_proj_error))
    return CUGEO_PROJ_INVALID_ARGUMENT;
  clear_public_error(error);
  return execution_finish(execution, true, nullptr, error);
}
