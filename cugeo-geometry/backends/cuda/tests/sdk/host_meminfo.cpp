// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: tests of the /proc/meminfo parse and the integrated-device estimate
// (src/runtime/host_meminfo.hpp). Does not own: the device's reading
// (device_free_memory_sources.cpp).

#include "host_meminfo.hpp"

#include <cassert>
#include <cstdint>
#include <optional>
#include <string>

namespace {

using cugeo_geometry_cuda::runtime::HostMeminfo;
using cugeo_geometry_cuda::runtime::integrated_allocatable_bytes;
using cugeo_geometry_cuda::runtime::integrated_free_bytes;
using cugeo_geometry_cuda::runtime::parse_host_meminfo;
using cugeo_geometry_cuda::runtime::read_host_meminfo;

constexpr std::uint64_t kKib = 1024;

// An integrated host (no swap, no nvmap) with 48 GB of page cache: MemFree,
// which cudaMemGetInfo follows, is far below MemAvailable.
constexpr char kIntegrated[] =
    "MemTotal:       128766588 kB\n"
    "MemFree:        23837904 kB\n"
    "MemAvailable:   124035120 kB\n"
    "Buffers:         1591448 kB\n"
    "Cached:         47231400 kB\n"
    "SwapTotal:             0 kB\n"
    "SwapFree:              0 kB\n"
    "KReclaimable:   52584388 kB\n"
    "HugePages_Total:       0\n"
    "Hugepagesize:       2048 kB\n";

void parses_the_fields_in_bytes() {
  auto const meminfo = parse_host_meminfo(kIntegrated);
  assert(meminfo);
  assert(meminfo->total == 128766588 * kKib);
  assert(meminfo->available == 124035120 * kKib);
  assert(meminfo->swap_free == 0 && !meminfo->nvmap_used && meminfo->unevictable == 0);
  // Without swap the estimate is MemAvailable, page cache included.
  assert(integrated_allocatable_bytes(*meminfo, 0) == 124035120 * kKib);
}

void requires_total_and_available() {
  assert(!parse_host_meminfo(""));
  assert(!parse_host_meminfo("MemTotal: 1024 kB\n"));
  assert(!parse_host_meminfo("MemAvailable: 1024 kB\n"));
  assert(parse_host_meminfo("MemAvailable: 1 kB\nMemTotal: 2 kB"));
}

void rejects_a_malformed_field() {
  assert(!parse_host_meminfo("MemTotal: 2048 kB\nMemAvailable: 1024\n"));
  assert(!parse_host_meminfo("MemTotal: 2048 kB\nMemAvailable: x kB\n"));
  assert(!parse_host_meminfo("MemTotal: 2048 kB\nMemAvailable: -1 kB\n"));
  assert(!parse_host_meminfo("MemTotal: 2048 kB\nMemAvailable: 1024 MB\n"));
  // Past 2^64 bytes once scaled from kB.
  assert(!parse_host_meminfo("MemTotal: 18014398509481984 kB\nMemAvailable: 1 kB\n"));
  // Fields it does not read may have any form.
  assert(parse_host_meminfo("MemTotal: 2 kB\nMemAvailable: 1 kB\nHugePages_Total: 0\nx\n"));
}

void swap_takes_the_host_allocations_it_can_hold() {
  // 100 used, 30 of them the device's (nvmap): 70 host bytes; 40 of free
  // swap takes 40 of them, 200 takes all 70.
  HostMeminfo meminfo{400, 300, 40, 30};
  assert(integrated_allocatable_bytes(meminfo, 0) == 340);
  meminfo.swap_free = 200;
  assert(integrated_allocatable_bytes(meminfo, 0) == 370);
  // Device allocations above the used figure leave no host bytes to swap.
  meminfo.nvmap_used = 150;
  assert(integrated_allocatable_bytes(meminfo, 0) == 300);
  auto const parsed = parse_host_meminfo(
      "MemTotal: 400 kB\nMemAvailable: 300 kB\nSwapFree: 200 kB\nNvMapMemUsed: 30 kB\n");
  assert(parsed && parsed->nvmap_used == 30 * kKib);
  assert(integrated_allocatable_bytes(*parsed, 0) == 370 * kKib);
}

void swap_takes_no_unswappable_bytes() {
  // Of the 70 host bytes, 20 are Unevictable and 15 the caller's own
  // page-locked bytes: free swap takes the other 35.
  HostMeminfo meminfo{400, 300, 200, 30, 20};
  assert(integrated_allocatable_bytes(meminfo, 0) == 350);
  assert(integrated_allocatable_bytes(meminfo, 15) == 335);
  // More unswappable bytes than host bytes leave none to swap.
  assert(integrated_allocatable_bytes(meminfo, 60) == 300);
  auto const parsed = parse_host_meminfo(
      "MemTotal: 400 kB\nMemAvailable: 300 kB\nSwapFree: 200 kB\nNvMapMemUsed: 30 kB\n"
      "Unevictable: 20 kB\nMlocked: 20 kB\n");
  assert(parsed && parsed->unevictable == 20 * kKib);
  assert(integrated_allocatable_bytes(*parsed, 15 * kKib) == 335 * kKib);
}

void swap_takes_nothing_without_the_device_allocations() {
  // 112 of the 120 used bytes may be the device's, which swap cannot take;
  // without NvMapMemUsed nothing bounds the host's share.
  HostMeminfo meminfo{128, 8, 64};
  assert(integrated_allocatable_bytes(meminfo, 0) == 8);
  // MemAvailable counts no unswappable byte, so none is taken from it.
  meminfo.unevictable = 20;
  assert(integrated_allocatable_bytes(meminfo, 15) == 8);
  auto const parsed =
      parse_host_meminfo("MemTotal: 128 kB\nMemAvailable: 8 kB\nSwapFree: 64 kB\n");
  assert(parsed && !parsed->nvmap_used);
  assert(integrated_allocatable_bytes(*parsed, 0) == 8 * kKib);
}

void the_device_reading_is_the_larger() {
  HostMeminfo const meminfo{400, 300};
  assert(integrated_free_bytes(50, meminfo, 0) == 300);
  assert(integrated_free_bytes(350, meminfo, 0) == 350);
  assert(integrated_free_bytes(0, meminfo, 0) == 300);
  assert(integrated_free_bytes(50, std::nullopt, 0) == 50);
}

void reads_this_host() {
#if defined(__linux__)
  auto const meminfo = read_host_meminfo();
  assert(meminfo && meminfo->total > 0 && meminfo->available <= meminfo->total);
#endif
}

}  // namespace

int main() {
  parses_the_fields_in_bytes();
  requires_total_and_available();
  rejects_a_malformed_field();
  swap_takes_the_host_allocations_it_can_hold();
  swap_takes_no_unswappable_bytes();
  swap_takes_nothing_without_the_device_allocations();
  the_device_reading_is_the_larger();
  reads_this_host();
  return 0;
}
