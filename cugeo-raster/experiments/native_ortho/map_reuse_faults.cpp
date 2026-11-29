// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "inverse.h"
#include <cugeo/proj/resolution.h>
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unordered_set>

namespace {
thread_local int failure = 0;
thread_local bool sample_record = false;
thread_local unsigned allocation_passes = 0;
thread_local unsigned allocation_failures = 0;
thread_local std::unordered_set<cudaEvent_t> timing_events;
bool take(int stage) {
  if (failure != stage) return false;
  failure = 0;
  return true;
}
void *library(const char *variable) {
  const char *path = std::getenv(variable);
  void *handle = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : nullptr;
  if (!handle) std::abort();
  return handle;
}
template <class T> T symbol(void *handle, const char *name) {
  auto pointer = reinterpret_cast<T>(dlsym(handle, name));
  if (!pointer) std::abort();
  return pointer;
}
void *inverse() {
  static void *handle = library("CUGEO_TEST_INVERSE_LIBRARY");
  return handle;
}
void *runtime() {
  static void *handle = dlopen("libcudart.so", RTLD_NOW | RTLD_LOCAL);
  if (!handle) std::abort();
  return handle;
}
void *projector() {
  static void *handle = library("CUGEO_PROJ_LIBRARY");
  return handle;
}
void *helper() {
  static void *handle = library("CUGEO_TEST_HELPER_LIBRARY");
  return handle;
}
cugeo_proj_error_code projection_result(cugeo_proj_error_code code, cugeo_proj_error *error) {
  if (code == CUGEO_PROJ_SUCCESS && take(2)) {
    error->code = CUGEO_PROJ_CUDA_ERROR;
    std::strcpy(error->message, "injected projection submission failure");
    return CUGEO_PROJ_CUDA_ERROR;
  }
  return code;
}
}

// Stages: cells, projection, inverse, status, sampling, first/partial allocation,
// receipt copy, consumed-event cleanup, device axes/all indexes allocation,
// spatial nodes/parents/arrivals allocation, non-memory spatial failure,
// selection scratch allocation and non-memory selection failure.
extern "C" void cugeo_test_map_fail_next(int stage) {
  failure = stage;
  allocation_passes = (stage == 7 || stage == 11 || stage == 12 || stage == 15) ? 2 :
      stage == 10 ? 1 : stage == 13 ? 3 : stage == 14 ? 4 :
      (stage == 16 || stage == 17) ? 5 : 0;
  allocation_failures = stage == 11 ? 2 : 1;
}
extern "C" int cugeo_test_map_pending() { return failure || sample_record; }

extern "C" int cugeo_local_ortho_inverse_prepare(
    const cugeo_local_inverse_cell *cells, size_t count, unsigned flags, void *stream,
    cugeo_local_inverse_grid **out) {
  if (take(1)) { *out = nullptr; return cudaErrorUnknown; }
  return symbol<decltype(&cugeo_local_ortho_inverse_prepare)>(
      inverse(), "cugeo_local_ortho_inverse_prepare")(cells, count, flags, stream, out);
}
extern "C" int cugeo_local_ortho_inverse_release(cugeo_local_inverse_grid **grid) {
  return symbol<decltype(&cugeo_local_ortho_inverse_release)>(
      inverse(), "cugeo_local_ortho_inverse_release")(grid);
}
extern "C" int cugeo_local_ortho_inverse_prepare_device(
    const CugeoLocalGrid *grid, const CugeoLocalInverseAxis *axes, void *stream,
    cugeo_local_inverse_grid **out) {
  if (take(1)) { *out = nullptr; return cudaErrorUnknown; }
  return symbol<decltype(&cugeo_local_ortho_inverse_prepare_device)>(
      inverse(), "cugeo_local_ortho_inverse_prepare_device")(grid, axes, stream, out);
}
extern "C" int cugeo_local_ortho_inverse_info(const cugeo_local_inverse_grid *grid, size_t *bytes,
                                              unsigned *indexed, size_t *temporary,
                                              size_t *synchronizations) {
  return symbol<decltype(&cugeo_local_ortho_inverse_info)>(
      inverse(), "cugeo_local_ortho_inverse_info")(grid, bytes, indexed, temporary, synchronizations);
}
extern "C" int cugeo_local_ortho_inverse(const cugeo_local_inverse_grid *grid, double *x, double *y,
                                         unsigned char *status, size_t count,
                                         void *stream) {
  int code = symbol<decltype(&cugeo_local_ortho_inverse)>(
      inverse(), "cugeo_local_ortho_inverse")(grid, x, y, status, count, stream);
  return code == 0 && take(3) ? cudaErrorUnknown : code;
}
extern "C" int cugeo_local_ortho_status(const unsigned char *raw,
    unsigned char *map, size_t count, unsigned long long *counts, void *stream) {
  int code = symbol<decltype(&cugeo_local_ortho_status)>(
      helper(), "cugeo_local_ortho_status")(raw, map, count, counts, stream);
  return code == 0 && take(4) ? cudaErrorUnknown : code;
}
extern "C" void cugeo_local_ortho_range_push(const char *name) {
  if (std::strcmp(name, "GPU nearest sampling") == 0 && take(5)) sample_record = true;
  symbol<decltype(&cugeo_local_ortho_range_push)>(helper(), "cugeo_local_ortho_range_push")(name);
}
extern "C" void cugeo_local_ortho_range_pop() {
  symbol<decltype(&cugeo_local_ortho_range_pop)>(helper(), "cugeo_local_ortho_range_pop")();
}
extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  auto code = symbol<decltype(&cudaEventRecord)>(runtime(), "cudaEventRecord")(event, stream);
  if (code == cudaSuccess && sample_record) {
    sample_record = false;
    return cudaErrorUnknown;
  }
  return code;
}
extern "C" cudaError_t cudaMalloc(void **pointer, size_t bytes) {
  auto allocate = symbol<decltype(&cudaMalloc)>(runtime(), "cudaMalloc");
  if ((failure == 7 || (failure >= 10 && failure <= 17)) && allocation_passes != 0) {
    --allocation_passes;
  } else if (failure == 11) {
    if (--allocation_failures == 0) failure = 0;
    *pointer = nullptr;
    return allocate(pointer, SIZE_MAX / 2);
  } else if (take(15) || take(17)) {
    *pointer = nullptr;
    return cudaErrorUnknown;
  } else if (take(6) || take(7) || take(10) || take(12) || take(13) || take(14) || take(16)) {
    *pointer = nullptr;
    return allocate(pointer, SIZE_MAX / 2);
  }
  return allocate(pointer, bytes);
}
extern "C" cugeo_proj_error_code cugeo_proj_route_enqueue(
    const cugeo_proj_route_prepared *prepared, cugeo_proj_route_workspace *workspace,
    const cugeo_proj_transform_io_3d *io, uintptr_t stream,
    cugeo_proj_route_execution **execution, cugeo_proj_error *error) {
  auto code = symbol<decltype(&cugeo_proj_route_enqueue)>(projector(), "cugeo_proj_route_enqueue")(
      prepared, workspace, io, stream, execution, error);
  return projection_result(code, error);
}

extern "C" cugeo_proj_error_code cugeo_proj_enqueue(
    const cugeo_proj_prepared *prepared, cugeo_proj_workspace *workspace,
    const cugeo_proj_transform_io *io, uintptr_t stream,
    cugeo_proj_execution **execution, cugeo_proj_error *error) {
  auto code = symbol<decltype(&cugeo_proj_enqueue)>(projector(), "cugeo_proj_enqueue")(
      prepared, workspace, io, stream, execution, error);
  return projection_result(code, error);
}

extern "C" CUresult cuMemcpyDtoHAsync_v2(void *destination, CUdeviceptr source,
                                        size_t bytes, CUstream stream) {
  static void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!driver) std::abort();
  auto code = symbol<decltype(&cuMemcpyDtoHAsync_v2)>(driver, "cuMemcpyDtoHAsync_v2")(
      destination, source, bytes, stream);
  return code == CUDA_SUCCESS && take(8) ? CUDA_ERROR_UNKNOWN : code;
}
extern "C" cudaError_t cudaEventCreateWithFlags(cudaEvent_t *event, unsigned flags) {
  auto code = symbol<decltype(&cudaEventCreateWithFlags)>(runtime(), "cudaEventCreateWithFlags")(
      event, flags);
  if (code == cudaSuccess && flags == cudaEventDefault) timing_events.insert(*event);
  return code;
}
extern "C" cudaError_t cudaEventDestroy(cudaEvent_t event) {
  auto code = symbol<decltype(&cudaEventDestroy)>(runtime(), "cudaEventDestroy")(event);
  const bool timing = code == cudaSuccess && timing_events.erase(event) != 0;
  return timing && take(9) ? cudaErrorUnknown : code;
}
