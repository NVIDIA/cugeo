// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cufile.h>

#include "cufile_cleanup.hpp"

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {

struct DriverState {
  std::once_flag once;
  CUfileError_t status{CU_FILE_DRIVER_NOT_INITIALIZED, CUDA_SUCCESS};
  bool shared = false;
  pid_t process = ::getpid();
};

DriverState &driver_state() {
  // Intentionally process-lifetime: closing the process-global cuFile driver
  // while another library has an in-flight operation is unsafe.
  static DriverState *state = new DriverState();
  return *state;
}

std::mutex &operation_mutex() {
  static std::mutex *mutex = new std::mutex();
  return *mutex;
}

CUfileError_t ensure_driver_open() {
  DriverState &state = driver_state();
  std::call_once(state.once, [&state]() {
    state.shared = cuFileUseCount() > 0;
    state.status = cuFileDriverOpen();
    if (state.status.err == CU_FILE_DRIVER_ALREADY_OPEN) {
      state.shared = true;
      state.status = {CU_FILE_SUCCESS, CUDA_SUCCESS};
    }
    if (state.status.err == CU_FILE_SUCCESS && cuFileUseCount() > 1)
      state.shared = true;
  });
  return state.status;
}

struct ReadCounters {
  uint64_t total = 0;
  uint64_t bytes = 0;
  uint64_t nvfs = 0;
  uint64_t p2p = 0;
  uint64_t posix = 0;
  uint64_t errors = 0;
  uint64_t unaligned = 0;
  uint64_t dynamic_route = 0;
  uint64_t sparse = 0;
  uint64_t inline_regions = 0;
};

ReadCounters counters(const CUfilePerGpuStats_t &gpu) {
  return {gpu.n_total_reads,      gpu.read_bytes,       gpu.n_nvfs_reads,
          gpu.n_p2p_reads,        gpu.n_posix_reads,    gpu.n_reads_err,
          gpu.n_unaligned_reads,  gpu.n_dr_reads,       gpu.n_sparse_regions,
          gpu.n_inline_regions};
}

bool delta(uint64_t before, uint64_t after, uint64_t *result) {
  if (after < before) return false;
  *result = after - before;
  return true;
}

bool counter_delta(const ReadCounters &before, const ReadCounters &after,
                   ReadCounters *output) {
  return delta(before.total, after.total, &output->total) &&
         delta(before.bytes, after.bytes, &output->bytes) &&
         delta(before.nvfs, after.nvfs, &output->nvfs) &&
         delta(before.p2p, after.p2p, &output->p2p) &&
         delta(before.posix, after.posix, &output->posix) &&
         delta(before.errors, after.errors, &output->errors) &&
         delta(before.unaligned, after.unaligned, &output->unaligned) &&
         delta(before.dynamic_route, after.dynamic_route,
               &output->dynamic_route) &&
         delta(before.sparse, after.sparse, &output->sparse) &&
         delta(before.inline_regions, after.inline_regions,
               &output->inline_regions);
}

int uuid_index(const CUfileStatsLevel3_t &stats, const char uuid[16]) {
  int found = -1;
  for (uint32_t index = 0; index < stats.num_gpus; ++index) {
    if (std::memcmp(stats.per_gpu_stats[index].uuid, uuid, 16) != 0) continue;
    if (found >= 0) return -2;
    found = static_cast<int>(index);
  }
  return found;
}

bool exact_route_delta(const CUfileStatsLevel3_t &before,
                       const CUfileStatsLevel3_t &after,
                       const char target_uuid[16], uint64_t expected_bytes,
                       ReadCounters *target, uint64_t *global_ok,
                       uint64_t *global_error, uint64_t *global_bytes) {
  if (before.num_gpus == 0 || before.num_gpus > 16 ||
      after.num_gpus != before.num_gpus)
    return false;
  const int before_target = uuid_index(before, target_uuid);
  const int after_target = uuid_index(after, target_uuid);
  if (before_target < 0 || after_target < 0) return false;

  for (uint32_t index = 0; index < before.num_gpus; ++index) {
    const auto &before_gpu = before.per_gpu_stats[index];
    const int after_index = uuid_index(after, before_gpu.uuid);
    if (after_index < 0) return false;
    ReadCounters change;
    if (!counter_delta(counters(before_gpu),
                       counters(after.per_gpu_stats[after_index]), &change))
      return false;
    if (static_cast<int>(index) == before_target) {
      *target = change;
    } else if (change.total != 0 || change.bytes != 0 || change.nvfs != 0 ||
               change.p2p != 0 || change.posix != 0 || change.errors != 0 ||
               change.unaligned != 0 || change.dynamic_route != 0 ||
               change.sparse != 0 || change.inline_regions != 0) {
      return false;
    }
  }

  const auto &before_global = before.detailed.basic;
  const auto &after_global = after.detailed.basic;
  if (!delta(before_global.read_ops.ok, after_global.read_ops.ok, global_ok) ||
      !delta(before_global.read_ops.err, after_global.read_ops.err,
             global_error) ||
      !delta(before_global.read_bytes, after_global.read_bytes, global_bytes))
    return false;
  const uint64_t direct = target->nvfs + target->p2p;
  return *global_ok == 1 && *global_error == 0 &&
         *global_bytes == expected_bytes && target->total == 1 &&
         target->bytes == expected_bytes && direct == 1 &&
         target->nvfs <= 1 && target->p2p <= 1 && target->posix == 0 &&
         target->errors == 0 && target->unaligned == 0 &&
         target->dynamic_route == 0 && target->sparse == 0 &&
         target->inline_regions == 0;
}

const char *errno_message(int value, char *buffer, size_t capacity) {
#if defined(__GLIBC__) && defined(_GNU_SOURCE)
  return ::strerror_r(value, buffer, capacity);
#else
  return ::strerror_r(value, buffer, capacity) == 0 ? buffer
                                                     : "unknown errno";
#endif
}

}  // namespace

extern "C" {

struct CugeoRasterCuFileReceipt {
  uint32_t driver_major;
  uint32_t driver_minor;
  uint32_t driver_control_flags;
  uint32_t source_open_flags;
  uint32_t allow_compat_mode;
  uint32_t force_compat_mode;
  uint32_t prefer_io_uring;
  uint32_t buffer_registered;
  uint32_t driver_shared;
  int32_t destination_device;
  uint32_t context_switched;
  uint32_t reserved0;
  uint64_t destination_context;
  uint64_t source_device;
  uint64_t source_inode;
  uint64_t bytes_read;
  uint64_t route_total_reads_delta;
  uint64_t route_read_bytes_delta;
  uint64_t route_nvfs_reads_delta;
  uint64_t route_p2p_reads_delta;
  uint64_t route_posix_reads_delta;
  uint64_t route_error_reads_delta;
  uint64_t route_unaligned_reads_delta;
  uint64_t route_dynamic_reads_delta;
  uint64_t route_sparse_regions_delta;
  uint64_t route_inline_regions_delta;
  uint64_t global_read_ok_delta;
  uint64_t global_read_error_delta;
  uint64_t global_read_bytes_delta;
  uint8_t destination_gpu_uuid[16];
};

static_assert(sizeof(CugeoRasterCuFileReceipt) == 200,
              "Rust/C++ cuFile receipt layout changed");

int cugeo_raster_cufile_read_fd(int fd, void *destination, size_t bytes,
                            int64_t file_offset,
                            CugeoRasterCuFileReceipt *receipt, char *error,
                            size_t error_capacity) noexcept {
  if (receipt != nullptr) std::memset(receipt, 0, sizeof(*receipt));
  if (error != nullptr && error_capacity != 0) error[0] = '\0';
  bool submitted = false;
  auto fail = [&](int code, const char *message) {
    if (error != nullptr && error_capacity != 0) {
      if (submitted)
        std::snprintf(
            error, error_capacity,
            "%s; destination may be partially or completely modified; discard "
            "or reinitialize it",
            message);
      else
        std::snprintf(error, error_capacity, "%s", message);
    }
    return code;
  };
  if (fd < 0 || destination == nullptr || bytes == 0 || file_offset < 0 ||
      receipt == nullptr)
    return fail(2, "invalid direct-cuFile arguments");
  if (::getpid() != driver_state().process)
    return fail(1, "cugeo-raster cuFile driver state was initialized before fork");

  struct stat identity {};
  if (::fstat(fd, &identity) != 0)
    return fail(2, "fstat failed for retained O_DIRECT TIFF descriptor");
  const int open_flags = ::fcntl(fd, F_GETFL);
  if (open_flags < 0)
    return fail(2, "F_GETFL failed for retained O_DIRECT TIFF descriptor");
  if ((open_flags & O_DIRECT) == 0)
    return fail(1, "retained cuFile TIFF descriptor is not O_DIRECT");
  receipt->source_open_flags = static_cast<uint32_t>(open_flags);

  const CUfileError_t open_status = ensure_driver_open();
  if (open_status.err != CU_FILE_SUCCESS)
    return fail(2, CUFILE_ERRSTR(open_status.err));
  receipt->driver_shared = driver_state().shared ? 1U : 0U;

  std::lock_guard<std::mutex> operation_lock(operation_mutex());

  CUfileDrvProps_t properties {};
  CUfileError_t status = cuFileDriverGetProperties(&properties);
  if (status.err != CU_FILE_SUCCESS) return fail(2, CUFILE_ERRSTR(status.err));
  receipt->driver_major = properties.nvfs.major_version;
  receipt->driver_minor = properties.nvfs.minor_version;
  receipt->driver_control_flags = properties.nvfs.dcontrolflags;

  bool allow_compat = false;
  bool force_compat = false;
  bool prefer_io_uring = false;
  status = cuFileGetParameterBool(CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE,
                                  &allow_compat);
  if (status.err != CU_FILE_SUCCESS) return fail(2, CUFILE_ERRSTR(status.err));
  status = cuFileGetParameterBool(CUFILE_PARAM_FORCE_COMPAT_MODE, &force_compat);
  if (status.err != CU_FILE_SUCCESS) return fail(2, CUFILE_ERRSTR(status.err));
  status =
      cuFileGetParameterBool(CUFILE_PARAM_PREFER_IO_URING, &prefer_io_uring);
  if (status.err != CU_FILE_SUCCESS) return fail(2, CUFILE_ERRSTR(status.err));
  receipt->allow_compat_mode = allow_compat ? 1U : 0U;
  receipt->force_compat_mode = force_compat ? 1U : 0U;
  receipt->prefer_io_uring = prefer_io_uring ? 1U : 0U;
  if ((properties.nvfs.dcontrolflags &
       (1U << static_cast<unsigned>(CU_FILE_ALLOW_COMPAT_MODE))) != 0 ||
      allow_compat || force_compat || prefer_io_uring)
    return fail(1, "cuFile compatibility/POSIX routing is enabled");

  int stats_level = 0;
  status = cuFileGetStatsLevel(&stats_level);
  if (status.err != CU_FILE_SUCCESS) return fail(2, CUFILE_ERRSTR(status.err));
  if (stats_level != 3)
    return fail(1, "cuFile statistics level 3 must already be active");

  CUcontext destination_context = nullptr;
  unsigned int memory_type = 0;
  int destination_device = -1;
  const CUdeviceptr address = reinterpret_cast<CUdeviceptr>(destination);
  CUresult cuda_status = cuPointerGetAttribute(
      &destination_context, CU_POINTER_ATTRIBUTE_CONTEXT, address);
  if (cuda_status != CUDA_SUCCESS || destination_context == nullptr)
    return fail(2, "cannot resolve CUDA destination context");
  cuda_status = cuPointerGetAttribute(
      &memory_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, address);
  if (cuda_status != CUDA_SUCCESS || memory_type != CU_MEMORYTYPE_DEVICE)
    return fail(2, "cuFile destination is not CUDA device memory");
  cuda_status = cuPointerGetAttribute(
      &destination_device, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, address);
  if (cuda_status != CUDA_SUCCESS || destination_device < 0)
    return fail(2, "cannot resolve CUDA destination device");
  CUuuid destination_uuid {};
  if (cuDeviceGetUuid(&destination_uuid, destination_device) != CUDA_SUCCESS)
    return fail(2, "cannot resolve CUDA destination UUID");
  std::memcpy(receipt->destination_gpu_uuid, destination_uuid.bytes, 16);

  CUcontext previous_context = nullptr;
  if (cuCtxGetCurrent(&previous_context) != CUDA_SUCCESS)
    return fail(2, "cannot capture current CUDA context");
  const bool context_switched = previous_context != destination_context;
  if (context_switched && cuCtxSetCurrent(destination_context) != CUDA_SUCCESS)
    return fail(2, "cannot bind CUDA destination context");
  receipt->destination_context =
      static_cast<uint64_t>(reinterpret_cast<uintptr_t>(destination_context));
  receipt->destination_device = destination_device;
  receipt->context_switched = context_switched ? 1U : 0U;

  CUfileHandle_t handle = nullptr;
  bool handle_registered = false;
  bool buffer_registered = false;
  auto cleanup = [&]() {
    cugeo::raster::cufile_internal::cleanup_registered_resources(
        handle_registered, buffer_registered, context_switched,
        [&]() {
          cuFileHandleDeregister(handle);
          handle = nullptr;
          return true;
        },
        [&]() {
          return cuFileBufDeregister(destination).err == CU_FILE_SUCCESS;
        },
        [&]() { return cuCtxSetCurrent(previous_context) == CUDA_SUCCESS; });
  };

  CUdevice bound_device = -1;
  if (cuCtxGetDevice(&bound_device) != CUDA_SUCCESS ||
      bound_device != destination_device) {
    cleanup();
    return fail(2, "bound CUDA context does not own destination device");
  }

  status = cuFileBufRegister(destination, bytes, CU_FILE_RDMA_REGISTER);
  if (status.err != CU_FILE_SUCCESS) {
    cleanup();
    return fail(3, CUFILE_ERRSTR(status.err));
  }
  buffer_registered = true;
  receipt->buffer_registered = 1;

  CUfileDescr_t descriptor {};
  descriptor.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
  descriptor.handle.fd = fd;
  status = cuFileHandleRegister(&handle, &descriptor);
  if (status.err != CU_FILE_SUCCESS) {
    cleanup();
    return fail(3, CUFILE_ERRSTR(status.err));
  }
  handle_registered = true;

  CUfileStatsLevel3_t before {};
  status = cuFileGetStatsL3(&before);
  if (status.err != CU_FILE_SUCCESS) {
    cleanup();
    return fail(2, "cuFile level-3 statistics are not active");
  }

  errno = 0;
  submitted = true;
  const ssize_t transferred =
      cuFileRead(handle, destination, bytes, static_cast<off_t>(file_offset), 0);
  const int read_errno = errno;

  CUfileStatsLevel3_t after {};
  status = cuFileGetStatsL3(&after);
  if (status.err != CU_FILE_SUCCESS) {
    cleanup();
    return fail(4, "cannot obtain post-read cuFile route statistics");
  }

  int stats_level_after = 0;
  status = cuFileGetStatsLevel(&stats_level_after);
  if (status.err != CU_FILE_SUCCESS || stats_level_after != 3) {
    cleanup();
    return fail(4, "cuFile statistics level changed during read");
  }

  if (transferred == -1) {
    char text[256] = {};
    const char *message = errno_message(read_errno, text, sizeof(text));
    char detail[384] = {};
    std::snprintf(detail, sizeof(detail), "cuFileRead failed: errno=%d (%s)",
                  read_errno, message);
    cleanup();
    return fail(4, detail);
  }
  if (transferred < 0) {
    cleanup();
    return fail(4, CUFILE_ERRSTR(transferred));
  }
  if (static_cast<size_t>(transferred) != bytes) {
    cleanup();
    return fail(4, "cuFileRead returned a short read");
  }

  ReadCounters route;
  if (!exact_route_delta(before, after, destination_uuid.bytes, bytes, &route,
                         &receipt->global_read_ok_delta,
                         &receipt->global_read_error_delta,
                         &receipt->global_read_bytes_delta)) {
    cleanup();
    return fail(4, "cuFile route statistics do not uniquely prove one direct read");
  }
  receipt->route_total_reads_delta = route.total;
  receipt->route_read_bytes_delta = route.bytes;
  receipt->route_nvfs_reads_delta = route.nvfs;
  receipt->route_p2p_reads_delta = route.p2p;
  receipt->route_posix_reads_delta = route.posix;
  receipt->route_error_reads_delta = route.errors;
  receipt->route_unaligned_reads_delta = route.unaligned;
  receipt->route_dynamic_reads_delta = route.dynamic_route;
  receipt->route_sparse_regions_delta = route.sparse;
  receipt->route_inline_regions_delta = route.inline_regions;

  bool allow_after = false;
  bool force_after = false;
  bool io_uring_after = false;
  status = cuFileGetParameterBool(CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE,
                                  &allow_after);
  if (status.err == CU_FILE_SUCCESS)
    status = cuFileGetParameterBool(CUFILE_PARAM_FORCE_COMPAT_MODE, &force_after);
  if (status.err == CU_FILE_SUCCESS)
    status = cuFileGetParameterBool(CUFILE_PARAM_PREFER_IO_URING,
                                    &io_uring_after);
  if (status.err != CU_FILE_SUCCESS || allow_after || force_after ||
      io_uring_after) {
    cleanup();
    return fail(4, "cuFile routing configuration changed during read");
  }

  receipt->source_device = static_cast<uint64_t>(identity.st_dev);
  receipt->source_inode = static_cast<uint64_t>(identity.st_ino);
  receipt->bytes_read = static_cast<uint64_t>(transferred);
  cleanup();
  return 0;
}

}  // extern "C"
