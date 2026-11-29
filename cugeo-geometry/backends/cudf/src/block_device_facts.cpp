// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "block_device_facts.hpp"

#include <sys/stat.h>
#include <sys/sysmacros.h>

#include <algorithm>
#include <fstream>
#include <string>
#include <system_error>

namespace cugeo::geometry::cudf::detail {
namespace {

namespace fs = std::filesystem;

constexpr int kMaxStackDepth = 16;

std::optional<std::size_t> read_count(fs::path const& file) {
  std::ifstream in(file);
  unsigned long long value{};
  if (!(in >> value)) return std::nullopt;
  return static_cast<std::size_t>(value);
}

// The disk of a partition, else `device` itself.
fs::path whole_device(fs::path const& device) {
  std::error_code error;
  return fs::exists(device / "partition", error) ? device.parent_path() : device;
}

void add_leaves(fs::path const& device, int depth, BlockDeviceFacts& facts) {
  if (depth > kMaxStackDepth) return;
  std::error_code error;
  bool stacked = false;
  if (fs::exists(device / "slaves", error)) {
    for (fs::directory_iterator it(device / "slaves", error), end; !error && it != end;
         it.increment(error)) {
      stacked = true;
      std::error_code resolve;
      auto const slave = fs::canonical(it->path(), resolve);
      if (!resolve) add_leaves(whole_device(slave), depth + 1, facts);
    }
  }
  if (stacked) return;
  auto const max_request = read_count(device / "queue" / "max_sectors_kb");
  if (!max_request || *max_request == 0) return;
  facts.max_request_kib = facts.max_request_kib == 0
                              ? *max_request
                              : std::min(facts.max_request_kib, *max_request);
}

}

std::optional<BlockDeviceFacts> block_device_facts(fs::path const& sysfs, unsigned major,
                                                   unsigned minor) {
  std::error_code error;
  auto const device = fs::canonical(
      sysfs / "dev" / "block" / (std::to_string(major) + ':' + std::to_string(minor)), error);
  if (error) return std::nullopt;
  auto const top = whole_device(device);
  BlockDeviceFacts facts;
  facts.readahead_kib = read_count(top / "queue" / "read_ahead_kb").value_or(0);
  add_leaves(top, 0, facts);
  if (facts.readahead_kib == 0 && facts.max_request_kib == 0) return std::nullopt;
  return facts;
}

std::optional<BlockDeviceFacts> block_device_facts_of(char const* path) {
  struct stat status {};
  if (path == nullptr || ::stat(path, &status) != 0 || major(status.st_dev) == 0)
    return std::nullopt;
  return block_device_facts("/sys", major(status.st_dev), minor(status.st_dev));
}

}
