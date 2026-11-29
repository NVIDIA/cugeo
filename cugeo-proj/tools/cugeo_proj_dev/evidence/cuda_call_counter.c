// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

enum {
  COUNTER_KERNEL_LAUNCH,
  COUNTER_MEMSET,
  COUNTER_MALLOC,
  COUNTER_FREE,
  COUNTER_STREAM_SYNCHRONIZE,
  COUNTER_EVENT_SYNCHRONIZE,
  COUNTER_STREAM_CREATE,
  COUNTER_COUNT
};

static _Atomic uint64_t counters[COUNTER_COUNT];

static int called_from_cugeo_proj(const void *address) {
  Dl_info info;
  if (!dladdr(address, &info) || info.dli_fname == NULL) return 0;
  const char *name = strrchr(info.dli_fname, '/');
  name = name ? name + 1 : info.dli_fname;
  return strncmp(name, "libcugeo_proj", 10) == 0;
}

#define COUNT(index)                                      \
  do {                                                    \
    if (called_from_cugeo_proj(__builtin_return_address(0))) \
      atomic_fetch_add(&counters[index], 1);              \
  } while (0)

static void *runtime(void) {
  static void *handle;
  if (handle == NULL) handle = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_NOLOAD);
  if (handle == NULL) handle = dlopen("libcudart.so.13", RTLD_LAZY);
  return handle;
}

#define NEXT(type, name) ((type)dlsym(runtime(), name))

void cuda_call_counter_read(uint64_t *out, size_t count) {
  for (size_t index = 0; index < count && index < COUNTER_COUNT; ++index)
    out[index] = atomic_load(&counters[index]);
}

void cuda_call_counter_reset(void) {
  for (size_t index = 0; index < COUNTER_COUNT; ++index)
    atomic_store(&counters[index], 0);
}

cudaError_t __cudaLaunchKernel(cudaKernel_t kernel, dim3 grid, dim3 block,
                               void **args, size_t shared,
                               cudaStream_t stream) {
  COUNT(COUNTER_KERNEL_LAUNCH);
  return NEXT(cudaError_t(*)(cudaKernel_t, dim3, dim3, void **, size_t,
                             cudaStream_t),
              "__cudaLaunchKernel")(kernel, grid, block, args, shared, stream);
}

cudaError_t cudaLaunchKernel(const void *function, dim3 grid, dim3 block,
                             void **args, size_t shared,
                             cudaStream_t stream) {
  COUNT(COUNTER_KERNEL_LAUNCH);
  return NEXT(cudaError_t(*)(const void *, dim3, dim3, void **, size_t,
                             cudaStream_t),
              "cudaLaunchKernel")(function, grid, block, args, shared, stream);
}

cudaError_t cudaMemsetAsync(void *pointer, int value, size_t bytes,
                            cudaStream_t stream) {
  COUNT(COUNTER_MEMSET);
  return NEXT(cudaError_t(*)(void *, int, size_t, cudaStream_t),
              "cudaMemsetAsync")(pointer, value, bytes, stream);
}

cudaError_t cudaMalloc(void **pointer, size_t bytes) {
  COUNT(COUNTER_MALLOC);
  return NEXT(cudaError_t(*)(void **, size_t), "cudaMalloc")(pointer, bytes);
}

cudaError_t cudaFree(void *pointer) {
  COUNT(COUNTER_FREE);
  return NEXT(cudaError_t(*)(void *), "cudaFree")(pointer);
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  COUNT(COUNTER_STREAM_SYNCHRONIZE);
  return NEXT(cudaError_t(*)(cudaStream_t), "cudaStreamSynchronize")(stream);
}

cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  COUNT(COUNTER_EVENT_SYNCHRONIZE);
  return NEXT(cudaError_t(*)(cudaEvent_t), "cudaEventSynchronize")(event);
}

cudaError_t cudaStreamCreateWithFlags(cudaStream_t *stream,
                                      unsigned int flags) {
  COUNT(COUNTER_STREAM_CREATE);
  return NEXT(cudaError_t(*)(cudaStream_t *, unsigned int),
              "cudaStreamCreateWithFlags")(stream, flags);
}
