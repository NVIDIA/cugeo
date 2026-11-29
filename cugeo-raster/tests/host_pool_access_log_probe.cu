// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Classifies how the CUDA driver grants a device read-write access to a
// pinned-host async memory pool, using only the CUDA runtime and driver APIs.
//
//   nvcc -std=c++17 tests/host_pool_access_log_probe.cu -lcuda -o probe
//   probe [device]
//
// The probe creates a pool located on the host, grants the device (default 0)
// read-write access with cudaMemPoolSetAccess, reads the access back, checks
// that an allocation from the pool is mapped at its host address, and collects
// the error-level entries the driver wrote to its error log during the grant.
// It prints one key=value fact per line, the log entries, and a verdict line.
// tools/test-gpu.sh runs it to choose the Compute Sanitizer API-error level of
// the pinned-host pool selections; it is also the driver defect's reproducer.
//
// Exit status:
//   0  clean: the grant succeeded, mapped the pool and logged no error, or the
//      device supports no host memory pools, so no pool is created or granted.
//   3  logged-grant: an integrated device whose grant returned cudaSuccess,
//      read back read-write and mapped the pool, while the driver wrote an
//      error-level log entry for it.
//   1  undecided: any other outcome, including a failed CUDA call, a grant
//      that did not take effect, or an error log entry on a discrete device.
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kClean = 0;
constexpr int kUndecided = 1;
constexpr int kLoggedGrant = 3;

[[noreturn]] void undecided(const char *operation, const char *detail) {
  std::printf("verdict=undecided\n");
  std::fprintf(stderr, "%s: %s\n", operation, detail);
  std::exit(kUndecided);
}

void cuda_ok(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) undecided(operation, cudaGetErrorName(status));
}

void driver_ok(CUresult status, const char *operation) {
  if (status != CUDA_SUCCESS) {
    const char *name = nullptr;
    cuGetErrorName(status, &name);
    undecided(operation, name != nullptr ? name : "unknown CUresult");
  }
}

int attribute(cudaDeviceAttr attribute, int device, const char *name) {
  int value = 0;
  cuda_ok(cudaDeviceGetAttribute(&value, attribute, device), name);
  std::printf("%s=%d\n", name, value);
  return value;
}

cudaMemAccessFlags device_access(cudaMemPool_t pool, int device) {
  cudaMemLocation location{};
  location.type = cudaMemLocationTypeDevice;
  location.id = device;
  cudaMemAccessFlags flags = cudaMemAccessFlagsProtNone;
  cuda_ok(cudaMemPoolGetAccess(&flags, pool, &location), "cudaMemPoolGetAccess");
  return flags;
}

struct GrantLog {
  int error_entries = 0;
};

void CUDA_CB record_log(void *data, CUlogLevel level, char *message,
                        size_t length) {
  auto *log = static_cast<GrantLog *>(data);
  if (level == CU_LOG_LEVEL_ERROR) ++log->error_entries;
  std::printf("log_%s=%.*s\n", level == CU_LOG_LEVEL_ERROR ? "error" : "warning",
              static_cast<int>(length), message);
}

}  // namespace

int main(int argc, char **argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  cuda_ok(cudaSetDevice(device), "cudaSetDevice");
  cuda_ok(cudaFree(nullptr), "cudaFree(context)");
  int driver_version = 0;
  int runtime_version = 0;
  cuda_ok(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
  cuda_ok(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");
  std::printf("driver_version=%d\nruntime_version=%d\ndevice=%d\n",
              driver_version, runtime_version, device);
  const int integrated = attribute(cudaDevAttrIntegrated, device, "integrated");
  const int host_pools = attribute(cudaDevAttrHostMemoryPoolsSupported, device,
                                   "host_memory_pools_supported");
  if (host_pools == 0) {
    std::printf("verdict=clean\n");
    return kClean;
  }

  cudaMemPoolProps properties{};
  properties.allocType = cudaMemAllocationTypePinned;
  properties.handleTypes = cudaMemHandleTypeNone;
  properties.location.type = cudaMemLocationTypeHost;
  properties.location.id = 0;
  cudaMemPool_t pool = nullptr;
  cuda_ok(cudaMemPoolCreate(&pool, &properties), "cudaMemPoolCreate(host)");
  std::printf("access_before=%d\n", static_cast<int>(device_access(pool, device)));

  GrantLog grant_log;
  CUlogsCallbackHandle callback = nullptr;
  driver_ok(cuLogsRegisterCallback(record_log, &grant_log, &callback),
            "cuLogsRegisterCallback");
  cudaMemAccessDesc access{};
  access.location.type = cudaMemLocationTypeDevice;
  access.location.id = device;
  access.flags = cudaMemAccessFlagsProtReadWrite;
  const cudaError_t grant = cudaMemPoolSetAccess(pool, &access, 1);
  driver_ok(cuLogsUnregisterCallback(callback), "cuLogsUnregisterCallback");
  std::printf("grant=%s\n", cudaGetErrorName(grant));
  cuda_ok(grant, "cudaMemPoolSetAccess(device, read-write)");
  cuda_ok(cudaGetLastError(), "cudaGetLastError");
  const cudaMemAccessFlags access_after = device_access(pool, device);
  std::printf("access_after=%d\n", static_cast<int>(access_after));

  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");
  void *pointer = nullptr;
  cuda_ok(cudaMallocFromPoolAsync(&pointer, 4096, pool, stream),
          "cudaMallocFromPoolAsync");
  cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  cudaPointerAttributes attributes{};
  cuda_ok(cudaPointerGetAttributes(&attributes, pointer),
          "cudaPointerGetAttributes");
  const bool mapped = attributes.devicePointer == pointer;
  std::printf("mapped=%d\n", mapped ? 1 : 0);
  cuda_ok(cudaFreeAsync(pointer, stream), "cudaFreeAsync");
  cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
  cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  cuda_ok(cudaMemPoolDestroy(pool), "cudaMemPoolDestroy");

  std::printf("log_error_entries=%d\n", grant_log.error_entries);

  if (access_after != cudaMemAccessFlagsProtReadWrite || !mapped) {
    undecided("device access grant", "the grant did not map the pool read-write");
  }
  if (grant_log.error_entries == 0) {
    std::printf("verdict=clean\n");
    return kClean;
  }
  if (integrated == 0) {
    undecided("device access grant", "a discrete device logged an error for the grant");
  }
  std::printf("verdict=logged-grant\n");
  return kLoggedGrant;
}
