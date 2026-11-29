// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// block_device_facts: the read-size facts of a block device, read from a
// sysfs tree built here in the layout Linux uses (dev/block/MAJ:MIN links to
// the device directory; partitions inside their disk; stacked devices with
// slaves/ links), so every case is fixed and needs no particular host disk.

#include "block_device_facts.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include <unistd.h>

namespace {

namespace fs = std::filesystem;
using cugeo::geometry::cudf::detail::block_device_facts;
using cugeo::geometry::cudf::detail::BlockDeviceFacts;

int failures = 0;

void write(fs::path const& file, std::string const& text) {
  fs::create_directories(file.parent_path());
  std::ofstream(file) << text << '\n';
}

// A disk as blk-mq reports it; `blk_mq` false leaves out nr_requests and mq/,
// as a queue outside blk-mq does.
void disk(fs::path const& directory, int max_kib, int readahead_kib, bool blk_mq = true) {
  write(directory / "queue" / "max_sectors_kb", std::to_string(max_kib));
  write(directory / "queue" / "read_ahead_kb", std::to_string(readahead_kib));
  write(directory / "queue" / "rotational", "0");
  if (!blk_mq) return;
  write(directory / "queue" / "nr_requests", "64");
  fs::create_directories(directory / "mq" / "0");
}

// A device-mapper device: readahead only, no request queue of its own.
void stacked(fs::path const& directory, int readahead_kib) {
  write(directory / "queue" / "read_ahead_kb", std::to_string(readahead_kib));
  fs::create_directories(directory / "slaves");
}

void link(fs::path const& from, fs::path const& to) {
  fs::create_directories(from.parent_path());
  fs::create_directory_symlink(to, from);
}

void expect(std::optional<BlockDeviceFacts> const& actual,
            std::optional<BlockDeviceFacts> const& expected, char const* what) {
  auto const same = actual.has_value() == expected.has_value() &&
                    (!actual || (actual->max_request_kib == expected->max_request_kib &&
                                 actual->readahead_kib == expected->readahead_kib));
  if (same) return;
  ++failures;
  auto const show = [](std::optional<BlockDeviceFacts> const& facts) {
    if (!facts) return std::string("none");
    return "max " + std::to_string(facts->max_request_kib) + " readahead " +
           std::to_string(facts->readahead_kib);
  };
  std::fprintf(stderr, "block_device_facts_test: %s: expected %s, got %s\n", what,
               show(expected).c_str(), show(actual).c_str());
}

}

int main() {
  auto const sys = fs::temp_directory_path() /
                   ("block_device_facts_test." + std::to_string(::getpid()));
  fs::remove_all(sys);
  auto const devices = sys / "devices";
  auto const block = sys / "dev" / "block";

  disk(devices / "pci" / "nvme0n1", 128, 128);
  write(devices / "pci" / "nvme0n1" / "nvme0n1p2" / "partition", "2");
  disk(devices / "ata" / "sda", 1280, 256);
  disk(devices / "ata" / "sdb", 512, 128);
  disk(devices / "ata" / "sdd", 1024, 512, false);
  link(block / "259:0", devices / "pci" / "nvme0n1");
  link(block / "259:2", devices / "pci" / "nvme0n1" / "nvme0n1p2");
  link(block / "8:0", devices / "ata" / "sda");

  auto const virt = devices / "virtual";
  stacked(virt / "dm-0", 4096);
  link(virt / "dm-0" / "slaves" / "nvme0n1p2", devices / "pci" / "nvme0n1" / "nvme0n1p2");
  stacked(virt / "dm-1", 2048);
  link(virt / "dm-1" / "slaves" / "dm-0", virt / "dm-0");
  stacked(virt / "md0", 512);
  link(virt / "md0" / "slaves" / "sda", devices / "ata" / "sda");
  link(virt / "md0" / "slaves" / "sdb", devices / "ata" / "sdb");
  stacked(virt / "loop", 128);
  link(virt / "loop" / "slaves" / "loop", virt / "loop");
  stacked(virt / "dm-9", 128);
  link(virt / "dm-9" / "slaves" / "broken", devices / "ata" / "missing");
  write(devices / "ata" / "sdc" / "queue" / "read_ahead_kb", "128");
  fs::create_directories(devices / "ata" / "sde" / "queue");
  stacked(virt / "dm-3", 256);
  link(virt / "dm-3" / "slaves" / "sdd", devices / "ata" / "sdd");
  link(block / "252:0", virt / "dm-0");
  link(block / "252:1", virt / "dm-1");
  link(block / "9:0", virt / "md0");
  link(block / "252:7", virt / "loop");
  link(block / "252:9", virt / "dm-9");
  link(block / "8:32", devices / "ata" / "sdc");
  link(block / "8:48", devices / "ata" / "sdd");
  link(block / "8:64", devices / "ata" / "sde");
  link(block / "252:3", virt / "dm-3");

  expect(block_device_facts(sys, 259, 0), BlockDeviceFacts{128, 128}, "a whole NVMe disk");
  expect(block_device_facts(sys, 259, 2), BlockDeviceFacts{128, 128},
         "a partition reads its disk's queue");
  expect(block_device_facts(sys, 8, 0), BlockDeviceFacts{1280, 256}, "a SATA disk");
  expect(block_device_facts(sys, 252, 0), BlockDeviceFacts{128, 4096},
         "device-mapper over a partition: the disk's request size, its own readahead");
  expect(block_device_facts(sys, 252, 1), BlockDeviceFacts{128, 2048},
         "device-mapper over device-mapper");
  expect(block_device_facts(sys, 9, 0), BlockDeviceFacts{512, 512},
         "a stripe takes the least request size");
  expect(block_device_facts(sys, 8, 48), BlockDeviceFacts{1024, 512},
         "a disk outside blk-mq (no nr_requests) keeps both facts");
  expect(block_device_facts(sys, 252, 3), BlockDeviceFacts{1024, 256},
         "device-mapper over a disk outside blk-mq");
  expect(block_device_facts(sys, 252, 7), BlockDeviceFacts{0, 128},
         "a stack that loops reports its readahead only");
  expect(block_device_facts(sys, 252, 9), BlockDeviceFacts{0, 128},
         "a stack with a missing slave reports its readahead only");
  expect(block_device_facts(sys, 8, 32), BlockDeviceFacts{0, 128},
         "a disk without a request size reports its readahead only");
  expect(block_device_facts(sys, 8, 64), std::nullopt, "a disk that reports neither fact");
  expect(block_device_facts(sys, 0, 42), std::nullopt, "a filesystem on no block device");
  expect(block_device_facts(sys / "absent", 259, 0), std::nullopt, "no sysfs");

  fs::remove_all(sys);
  return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
