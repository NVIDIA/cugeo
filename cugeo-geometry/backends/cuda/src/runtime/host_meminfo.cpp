// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "host_meminfo.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <initializer_list>
#include <limits>

namespace cugeo_geometry_cuda::runtime {
namespace {

// The bytes of a "<spaces><decimal> kB" value, or nothing.
std::optional<std::uint64_t> kib_value(std::string_view value) noexcept {
  value.remove_prefix(std::min(value.find_first_not_of(' '), value.size()));
  std::uint64_t kib{};
  auto const [end, error] = std::from_chars(value.data(), value.data() + value.size(), kib);
  if (error != std::errc{} || std::string_view{end, static_cast<std::size_t>(value.data() + value.size() - end)} != " kB" ||
      kib > std::numeric_limits<std::uint64_t>::max() >> 10U) {
    return std::nullopt;
  }
  return kib << 10U;
}

}  // namespace

std::optional<HostMeminfo> parse_host_meminfo(std::string_view text) noexcept {
  HostMeminfo meminfo{};
  std::uint64_t nvmap_used{};
  bool total{};
  bool available{};
  bool nvmap{};
  while (!text.empty()) {
    auto const end = std::min(text.find('\n'), text.size());
    auto const line = text.substr(0, end);
    text.remove_prefix(std::min(end + 1, text.size()));
    auto const colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    auto const name = line.substr(0, colon);
    std::uint64_t* field = name == "MemTotal"       ? &meminfo.total
                           : name == "MemAvailable" ? &meminfo.available
                           : name == "SwapFree"     ? &meminfo.swap_free
                           : name == "NvMapMemUsed" ? &nvmap_used
                           : name == "Unevictable"  ? &meminfo.unevictable
                                                    : nullptr;
    if (field == nullptr) continue;
    auto const bytes = kib_value(line.substr(colon + 1));
    if (!bytes) return std::nullopt;
    *field = *bytes;
    total = total || field == &meminfo.total;
    available = available || field == &meminfo.available;
    nvmap = nvmap || field == &nvmap_used;
  }
  if (!total || !available) return std::nullopt;
  if (nvmap) meminfo.nvmap_used = nvmap_used;
  return meminfo;
}

std::optional<HostMeminfo> read_host_meminfo() noexcept {
  auto* file = std::fopen("/proc/meminfo", "r");
  if (file == nullptr) return std::nullopt;
  // /proc/meminfo is a few kB; one read of up to 16 kB takes all of it.
  char buffer[16384];
  auto const size = std::fread(buffer, 1, sizeof(buffer), file);
  std::fclose(file);
  return parse_host_meminfo(std::string_view{buffer, size});
}

std::uint64_t integrated_allocatable_bytes(HostMeminfo const& meminfo,
                                           std::uint64_t page_locked) noexcept {
  if (!meminfo.nvmap_used) return meminfo.available;
  auto host = meminfo.total > meminfo.available ? meminfo.total - meminfo.available : 0;
  for (auto const unswappable : {*meminfo.nvmap_used, meminfo.unevictable, page_locked}) {
    host = host > unswappable ? host - unswappable : 0;
  }
  // available + host <= total, so the sum cannot wrap.
  return meminfo.available + std::min(host, meminfo.swap_free);
}

std::uint64_t integrated_free_bytes(std::uint64_t driver_free,
                                    std::optional<HostMeminfo> const& meminfo,
                                    std::uint64_t page_locked) noexcept {
  return meminfo ? std::max(driver_free, integrated_allocatable_bytes(*meminfo, page_locked))
                 : driver_free;
}

}  // namespace cugeo_geometry_cuda::runtime
