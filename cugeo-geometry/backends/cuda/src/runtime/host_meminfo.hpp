// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Integrated GPUs share one DRAM pool with the host; device memory
// estimates must account for host availability.

#include <cstdint>
#include <optional>
#include <string_view>

namespace cugeo_geometry_cuda::runtime {

// Fields of /proc/meminfo, in bytes. SwapFree and Unevictable read 0 when the
// kernel does not report them; NvMapMemUsed, the device's allocations, exists
// only where the kernel has nvmap and is nothing elsewhere.
struct HostMeminfo final {
  std::uint64_t total{};
  std::uint64_t available{};
  std::uint64_t swap_free{};
  std::optional<std::uint64_t> nvmap_used{};
  // Unevictable: pages the kernel can neither reclaim nor swap, mlock(2)ed
  // pages (Mlocked) among them.
  std::uint64_t unevictable{};
};

// The fields of /proc/meminfo text; nothing unless it has MemTotal and
// MemAvailable, each a decimal kB value.
[[nodiscard]] std::optional<HostMeminfo> parse_host_meminfo(std::string_view text) noexcept;
[[nodiscard]] std::optional<HostMeminfo> read_host_meminfo() noexcept;

// The device bytes an integrated GPU can still allocate, after NVIDIA's CUDA
// for Tegra application note ("Estimating Total Allocatable Device Memory on
// an Integrated GPU Device"): MemAvailable, which counts the page cache and
// other memory the kernel reclaims, plus what of the host's swappable
// allocations free swap can take. The swappable allocations are the used
// bytes (MemTotal - MemAvailable) less NvMapMemUsed, less Unevictable, and
// less page_locked: page-locked host bytes the caller pinned itself, which
// are not Unevictable. Whether CUDA's page-locked host allocations count in
// NvMapMemUsed is not established; where they do, page_locked is excluded
// twice and the estimate is low by at most page_locked. Without NvMapMemUsed the device's allocations are unknown and
// sit among the used bytes, which swap cannot take, so the estimate is
// MemAvailable alone, which counts no page-locked byte. The driver's
// free-memory query on such a device does not count reclaimable page cache
// as free. At most MemTotal.
[[nodiscard]] std::uint64_t integrated_allocatable_bytes(HostMeminfo const& meminfo,
                                                         std::uint64_t page_locked) noexcept;
// The free bytes that size work on an integrated device whose driver reports
// driver_free: the larger of that and
// integrated_allocatable_bytes(*meminfo, page_locked), or driver_free without
// meminfo.
[[nodiscard]] std::uint64_t integrated_free_bytes(std::uint64_t driver_free,
                                                  std::optional<HostMeminfo> const& meminfo,
                                                  std::uint64_t page_locked) noexcept;

}  // namespace cugeo_geometry_cuda::runtime
