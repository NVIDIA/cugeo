// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The read-size facts of the block device a file is read from, as Linux sysfs
// reports them.
//
// A file's st_dev names the device its filesystem is on: a disk, a partition
// of one, or a stacked device (device-mapper, md) whose `slaves` are other
// block devices. The largest request belongs to the disks at the bottom of
// that stack (the leaves); readahead belongs to the device the filesystem
// reads through. A filesystem on no block device (tmpfs, NFS, overlay and
// FUSE, whose st_dev has major 0) has no facts.

#include <cstddef>
#include <filesystem>
#include <optional>

namespace cugeo::geometry::cudf::detail {

// A fact sysfs does not report is 0.
struct BlockDeviceFacts {
  // queue/max_sectors_kb: the largest request the block layer issues, the
  // least over the leaves that report it.
  std::size_t max_request_kib{};
  // queue/read_ahead_kb of the device the filesystem is on.
  std::size_t readahead_kib{};
};

// Facts of block device `major`:`minor` under the sysfs mount `sysfs`
// (normally "/sys"), or nullopt when sysfs has no such device or reports
// neither fact. Partitions resolve to their disk; stacked devices to the
// leaves under `slaves/`, at most 16 levels deep. A leaf that cannot be read,
// or a stack deeper than that, contributes nothing.
[[nodiscard]] std::optional<BlockDeviceFacts> block_device_facts(
    std::filesystem::path const& sysfs, unsigned major, unsigned minor);

// Facts of the block device holding `path` (stat, then /sys), or nullopt.
[[nodiscard]] std::optional<BlockDeviceFacts> block_device_facts_of(char const* path);

}
