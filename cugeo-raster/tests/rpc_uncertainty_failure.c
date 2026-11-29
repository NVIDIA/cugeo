// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include <string.h>

static atomic_int armed;
static atomic_int fired;

void rpc_uncertainty_fail_next_record(void) {
  atomic_store(&armed, 1);
  atomic_store(&fired, 0);
}
int rpc_uncertainty_record_failure_fired(void) { return atomic_load(&fired); }

cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  Dl_info info = {0};
  if (dladdr(__builtin_return_address(0), &info) && info.dli_fname &&
      strstr(info.dli_fname, "libcugeo_raster.so") && atomic_exchange(&armed, 0)) {
    atomic_store(&fired, 1);
    return cudaErrorInvalidValue;
  }
  typedef cudaError_t (*record_fn)(cudaEvent_t, cudaStream_t);
  record_fn actual = (record_fn)dlsym(RTLD_NEXT, "cudaEventRecord");
  if(!actual) {
#if CUDART_VERSION >= 13000
    void *runtime=dlopen("libcudart.so.13",RTLD_NOW|RTLD_NOLOAD);
#else
    void *runtime=dlopen("libcudart.so.12",RTLD_NOW|RTLD_NOLOAD);
#endif
    if(runtime) { actual=(record_fn)dlsym(runtime,"cudaEventRecord");dlclose(runtime); }
  }
  if(!actual) return cudaErrorSharedObjectSymbolNotFound;
  return actual(event, stream);
}
