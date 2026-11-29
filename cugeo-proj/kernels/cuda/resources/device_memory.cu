// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Device memory resources and every device allocation cugeo-proj makes.
// Constructors call these functions; enqueue never does.

#include "device_memory.cuh"

#include "../common/launch_safety.cuh"
#include "../common/native_status.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdio>
#include <new>

struct cugeo_proj_device_resource {
  std::atomic<uint64_t> references;
  uint64_t identity;
  void *owner;
  cugeo_proj_device_allocate_fn allocate;
  cugeo_proj_device_deallocate_fn deallocate;
  cugeo_proj_device_release_fn release;
  uintptr_t context;
  uintptr_t stream;
};

extern "C" size_t cugeo_proj_device_resource_control_bytes() {
  return sizeof(cugeo_proj_device_resource);
}

namespace {

std::atomic<uint64_t> next_identity{1};

int failure(char *message, size_t capacity, int status, const char *text) {
  if (message != nullptr && capacity != 0)
    std::snprintf(message, capacity, "%s", text);
  return status;
}

int fail_runtime(char *message, size_t capacity, const char *what,
                 size_t bytes, cudaError_t error) {
  if (message != nullptr && capacity != 0)
    std::snprintf(message, capacity, "%s of %zu bytes failed: %s", what, bytes,
                  cudaGetErrorString(error));
  return cugeo_proj_runtime_failure(error);
}

int fail_driver(char *message, size_t capacity, const char *what,
                CUresult error) {
  const char *name = nullptr;
  cuGetErrorName(error, &name);
  if (message != nullptr && capacity != 0)
    std::snprintf(message, capacity, "%s: %s", what,
                  name != nullptr ? name : "CUDA_ERROR");
  return cugeo_proj_driver_failure(error);
}

// Runs `call` with the resource's context current, restoring the caller's.
template <typename Call>
void with_context(const cugeo_proj_device_resource *resource, Call call) {
  const bool pushed =
      cuCtxPushCurrent(reinterpret_cast<CUcontext>(resource->context)) ==
      CUDA_SUCCESS;
  call();
  if (pushed) {
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
  }
}

int synchronize(const cugeo_proj_device_resource *resource, char *message,
                size_t capacity, const char *what, size_t bytes) {
  const cudaError_t result =
      resource == nullptr
          ? cudaStreamSynchronize(cudaStreamLegacy)
          : cudaStreamSynchronize(
                reinterpret_cast<cudaStream_t>(resource->stream));
  if (result == cudaSuccess) return CUGEO_PROJ_NATIVE_OK;
  cugeo_proj_cuda_consume_owned_runtime_error(result);
  return fail_runtime(message, capacity, what, bytes, result);
}

}  // namespace

extern "C" int cugeo_proj_device_resource_create_impl(
    const cugeo_proj_device_resource_options *options,
    cugeo_proj_device_resource **out, char *message, size_t capacity) {
  if (out == nullptr)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "device resource output is null");
  *out = nullptr;
  if (options == nullptr || options->abi_size != sizeof(*options) ||
      options->reserved != 0)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "device resource options are null or malformed");
  if (options->allocate == nullptr || options->deallocate == nullptr)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "device resource needs allocate and deallocate callbacks");
  if (options->cuda_context == 0)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "device resource needs an explicit CUDA context");
  const uintptr_t legacy = reinterpret_cast<uintptr_t>(CU_STREAM_LEGACY);
  const uintptr_t per_thread = reinterpret_cast<uintptr_t>(CU_STREAM_PER_THREAD);
  if (options->stream == 0 || options->stream == legacy ||
      options->stream == per_thread)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "device resource needs an explicit non-default stream");
  CUresult result = cuInit(0);
  if (result != CUDA_SUCCESS) {
    fail_driver(message, capacity, "cuInit", result);
    return CUGEO_PROJ_NATIVE_UNAVAILABLE;
  }
  CUcontext stream_context = nullptr;
  result = cuStreamGetCtx(reinterpret_cast<CUstream>(options->stream),
                          &stream_context);
  if (result != CUDA_SUCCESS)
    return fail_driver(message, capacity, "cuStreamGetCtx", result);
  if (reinterpret_cast<uintptr_t>(stream_context) != options->cuda_context)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "device resource stream belongs to a different CUDA context");
  auto *resource = new (std::nothrow) cugeo_proj_device_resource{};
  if (resource == nullptr)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_FAILED,
                   "device resource record allocation failed");
  resource->references.store(1, std::memory_order_relaxed);
  resource->identity = next_identity.fetch_add(1, std::memory_order_relaxed);
  resource->owner = options->owner;
  resource->allocate = options->allocate;
  resource->deallocate = options->deallocate;
  resource->release = options->release;
  resource->context = options->cuda_context;
  resource->stream = options->stream;
  *out = resource;
  return CUGEO_PROJ_NATIVE_OK;
}

extern "C" cugeo_proj_device_resource *cugeo_proj_device_resource_retain(
    cugeo_proj_device_resource *resource) {
  if (resource != nullptr)
    resource->references.fetch_add(1, std::memory_order_relaxed);
  return resource;
}

extern "C" void cugeo_proj_device_resource_drop(
    cugeo_proj_device_resource *resource) {
  if (resource == nullptr ||
      resource->references.fetch_sub(1, std::memory_order_acq_rel) != 1)
    return;
  if (resource->release != nullptr)
    with_context(resource, [&] { resource->release(resource->owner); });
  delete resource;
}

extern "C" int cugeo_proj_device_resource_admit(
    const cugeo_proj_device_resource *resource, uintptr_t context,
    char *message, size_t capacity) {
  if (resource == nullptr) return CUGEO_PROJ_NATIVE_OK;
  if (resource->context != context)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "device resource belongs to a different CUDA context");
  CUstreamCaptureStatus capture = CU_STREAM_CAPTURE_STATUS_NONE;
  const CUresult result =
      cuStreamIsCapturing(reinterpret_cast<CUstream>(resource->stream), &capture);
  if (result != CUDA_SUCCESS)
    return fail_driver(message, capacity, "cuStreamIsCapturing", result);
  if (capture != CU_STREAM_CAPTURE_STATUS_NONE)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_CAPTURE,
                   "device resource stream is capturing; constructors "
                   "synchronize it");
  return CUGEO_PROJ_NATIVE_OK;
}

extern "C" uint64_t cugeo_proj_device_resource_identity(
    const cugeo_proj_device_resource *resource) {
  return resource == nullptr ? 0 : resource->identity;
}

extern "C" uintptr_t cugeo_proj_device_resource_stream(
    const cugeo_proj_device_resource *resource) {
  return resource == nullptr ? 0 : resource->stream;
}

namespace {

// Memory from the resource's allocate callback, usable in order on its stream.
int allocate_ordered(const cugeo_proj_device_resource *resource, size_t bytes,
                     void **out, char *message, size_t capacity) {
  void *device = nullptr;
  const cugeo_proj_error_code code =
      resource->allocate(resource->owner, bytes, CUGEO_PROJ_DEVICE_ALIGNMENT,
                         resource->stream, &device);
  if (code == CUGEO_PROJ_OUT_OF_MEMORY) {
    if (message != nullptr && capacity != 0)
      std::snprintf(message, capacity,
                    "device resource is exhausted: allocation of %zu bytes",
                    bytes);
    return CUGEO_PROJ_NATIVE_OUT_OF_MEMORY;
  }
  if (code != CUGEO_PROJ_SUCCESS) {
    if (message != nullptr && capacity != 0)
      std::snprintf(message, capacity,
                    "device resource allocation of %zu bytes failed with "
                    "code %u",
                    bytes, static_cast<unsigned>(code));
    return CUGEO_PROJ_NATIVE_FAILED;
  }
  if (device == nullptr)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_FAILED,
                   "device resource allocation succeeded with a null pointer");
  if (reinterpret_cast<uintptr_t>(device) % CUGEO_PROJ_DEVICE_ALIGNMENT != 0) {
    cugeo_proj_device_deallocate(resource, device, bytes);
    return failure(message, capacity, CUGEO_PROJ_NATIVE_FAILED,
                   "device resource allocation is not aligned to "
                   "CUGEO_PROJ_DEVICE_ALIGNMENT");
  }
  *out = device;
  return CUGEO_PROJ_NATIVE_OK;
}

}  // namespace

extern "C" int cugeo_proj_device_allocate(
    const cugeo_proj_device_resource *resource, size_t bytes, void **out,
    char *message, size_t capacity) {
  if (out == nullptr)
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "device allocation output is null");
  *out = nullptr;
  if (bytes == 0) return CUGEO_PROJ_NATIVE_OK;
  if (resource == nullptr) {
    void *device = nullptr;
    const cudaError_t result = cudaMalloc(&device, bytes);
    if (result != cudaSuccess) {
      cugeo_proj_cuda_consume_owned_runtime_error(result);
      return fail_runtime(message, capacity, "device allocation", bytes,
                          result);
    }
    *out = device;
    return CUGEO_PROJ_NATIVE_OK;
  }
  void *device = nullptr;
  int status = allocate_ordered(resource, bytes, &device, message, capacity);
  if (status != CUGEO_PROJ_NATIVE_OK) return status;
  // Callers may use the memory on any stream, so the stream-ordered
  // allocation must be complete before it is returned.
  status = synchronize(resource, message, capacity, "resource allocation",
                       bytes);
  if (status != CUGEO_PROJ_NATIVE_OK) {
    cugeo_proj_device_deallocate(resource, device, bytes);
    return status;
  }
  *out = device;
  return CUGEO_PROJ_NATIVE_OK;
}

extern "C" void cugeo_proj_device_deallocate(
    const cugeo_proj_device_resource *resource, void *pointer, size_t bytes) {
  if (pointer == nullptr) return;
  if (resource == nullptr) {
    cugeo_proj_cuda_consume_owned_runtime_error(cudaFree(pointer));
    return;
  }
  with_context(resource, [&] {
    resource->deallocate(resource->owner, pointer, bytes,
                         CUGEO_PROJ_DEVICE_ALIGNMENT, resource->stream);
  });
}

extern "C" int cugeo_proj_device_upload(
    const cugeo_proj_device_resource *resource, const void *host, size_t bytes,
    void **out, char *message, size_t capacity) {
  if (out == nullptr || (bytes != 0 && host == nullptr))
    return failure(message, capacity, CUGEO_PROJ_NATIVE_INVALID,
                   "invalid resource upload arguments");
  *out = nullptr;
  if (bytes == 0) return CUGEO_PROJ_NATIVE_OK;
  void *device = nullptr;
  int status =
      resource == nullptr
          ? cugeo_proj_device_allocate(resource, bytes, &device, message,
                                       capacity)
          : allocate_ordered(resource, bytes, &device, message, capacity);
  if (status != CUGEO_PROJ_NATIVE_OK) return status;
  const cudaError_t result =
      resource == nullptr
          ? cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice)
          : cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice,
                            reinterpret_cast<cudaStream_t>(resource->stream));
  status = result == cudaSuccess
               ? (resource == nullptr ? CUGEO_PROJ_NATIVE_OK
                                      : synchronize(resource, message, capacity,
                                                    "resource upload", bytes))
               : (cugeo_proj_cuda_consume_owned_runtime_error(result),
                  fail_runtime(message, capacity, "resource upload", bytes,
                               result));
  if (status != CUGEO_PROJ_NATIVE_OK) {
    cugeo_proj_device_deallocate(resource, device, bytes);
    return status;
  }
  *out = device;
  return CUGEO_PROJ_NATIVE_OK;
}

extern "C" int cugeo_proj_device_zero(const cugeo_proj_device_resource *resource,
                                      void *device, size_t bytes,
                                      char *message, size_t capacity) {
  if (bytes == 0) return CUGEO_PROJ_NATIVE_OK;
  const cudaError_t result =
      resource == nullptr
          ? cudaMemset(device, 0, bytes)
          : cudaMemsetAsync(device, 0, bytes,
                            reinterpret_cast<cudaStream_t>(resource->stream));
  if (result != cudaSuccess) {
    cugeo_proj_cuda_consume_owned_runtime_error(result);
    return fail_runtime(message, capacity, "scratch zeroing", bytes, result);
  }
  return synchronize(resource, message, capacity, "scratch zeroing", bytes);
}
