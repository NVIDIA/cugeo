// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// The SDK's one reading of a device's free memory: the driver's figures for
// residency telemetry, and the allocatable figure that bounds work, which on
// an integrated GPU (CU_DEVICE_ATTRIBUTE_INTEGRATED: one DRAM pool shared with
// the host) also reads /proc/meminfo.
// Owns: every free-memory query of SDK product code (cuMemGetInfo), the
// integrated attribute (read once per device) and the residency of each
// device's latest reading.
// Does not own: the parse of /proc/meminfo and the integrated-device estimate
// (host_meminfo.hpp), or how a reading bounds work (Context::device_cap in
// providers/cuda_cpp_internal.hpp, allocation_room in query.cu).

#include <cuda.h>
#include <cstddef>
#include <cstdint>
#include "host_meminfo.hpp"

#include <optional>

namespace cugeo_geometry_cuda::runtime {

// The driver's figures of the current CUDA context's device (cuMemGetInfo),
// or without a current context of the CUDA runtime's current device through
// its primary context (cudaMemGetInfo).
struct DriverMemory {
    std::uint64_t driver_free=0,driver_total=0;
    // Device-wide residency telemetry: the driver's total less its free bytes.
    std::uint64_t residency() const noexcept { return driver_total-driver_free; }
};
// A reading that bounds work: the driver's figures and the allocatable bytes.
struct FreeMemory : DriverMemory {
    // The free bytes that size work: driver_free on a discrete device, and
    // integrated_free_bytes(driver_free, /proc/meminfo, page_locked) on an
    // integrated one.
    std::uint64_t allocatable=0;
    bool integrated=false;
};

// The sources read_free_memory combines.
struct FreeMemorySources {
    // The driver's free and total bytes of the device DriverMemory describes.
    CUresult (*mem_get_info)(std::size_t* free_bytes,std::size_t* total_bytes);
    // CU_DEVICE_ATTRIBUTE_INTEGRATED of that device.
    CUresult (*integrated)(int* value);
    // /proc/meminfo.
    std::optional<HostMeminfo> (*host_meminfo)();
};
// cuMemGetInfo, or cudaMemGetInfo without a current context, each reading
// kept as its device's latest for latest_residency; the attribute, read once
// per device for the process and then served from memory; read_host_meminfo.
[[nodiscard]] const FreeMemorySources& real_free_memory_sources() noexcept;

// The residency (DriverMemory::residency) of the process's latest reading of
// device ordinal `device` through the real sources, or 0 before the first or
// for an ordinal the driver does not count. Makes no CUDA call.
[[nodiscard]] std::uint64_t latest_residency(int device) noexcept;

// Stores in reading the driver's figures (DriverMemory), for telemetry: reads neither the attribute nor /proc/meminfo.
// Returns mem_get_info's failure, leaving reading unchanged.
[[nodiscard]] CUresult read_driver_memory(DriverMemory& reading,
                                          const FreeMemorySources& sources=real_free_memory_sources()) noexcept;
// Whether the device of sources.integrated is integrated: its page-locked
// host memory and device memory are one pool. A device whose attribute cannot
// be read is taken as discrete.
[[nodiscard]] bool integrated_device(const FreeMemorySources& sources=real_free_memory_sources()) noexcept;
// The reading that bounds work from driver figures of the device
// DriverMemory describes; /proc/meminfo is read only for an integrated one
// (integrated_device). page_locked: the caller's own page-locked host bytes,
// which free swap cannot take (integrated_allocatable_bytes).
[[nodiscard]] FreeMemory allocatable_memory(const DriverMemory& driver,std::uint64_t page_locked,
                                            const FreeMemorySources& sources=real_free_memory_sources()) noexcept;
// read_driver_memory, then allocatable_memory of it for a caller that holds
// no page-locked host bytes of its own.
[[nodiscard]] CUresult read_free_memory(FreeMemory& reading,
                                        const FreeMemorySources& sources=real_free_memory_sources()) noexcept;

}  // namespace cugeo_geometry_cuda::runtime
