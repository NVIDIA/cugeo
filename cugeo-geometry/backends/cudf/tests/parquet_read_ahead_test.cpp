// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ParquetReadAhead on the host, with no GPU: which KvikIO read modes it
// advises under (advises() and request() agree), that it holds no descriptor
// once it has advised a request, and that a dataset path replaced by a FIFO
// neither blocks the thread nor the source's destruction. Files are written
// under the system's temporary directory and removed at exit, also when a
// case fails.

#include "parquet_read_ahead.hpp"

#include <kvikio/compat_mode.hpp>
#include <kvikio/defaults.hpp>

#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using cugeo::geometry::cudf::detail::FileExtent;
using cugeo::geometry::cudf::detail::ParquetReadAhead;

fs::path directory;

[[noreturn]] void fail(char const* what) {
  std::fprintf(stderr, "parquet_read_ahead_test: %s\n", what);
  std::error_code ignored;
  fs::remove_all(directory, ignored);
  std::_Exit(EXIT_FAILURE);
}

void expect(bool condition, char const* what) {
  if (!condition) fail(what);
}

std::size_t open_descriptors() {
  std::size_t count = 0;
  for (auto const& entry : fs::directory_iterator("/proc/self/fd")) {
    static_cast<void>(entry);
    ++count;
  }
  return count;
}

std::string write_file(std::string const& name, std::size_t bytes) {
  auto const path = (directory / name).string();
  std::ofstream(path, std::ios::binary) << std::string(bytes, 'x');
  return path;
}

void modes() {
  ParquetReadAhead read_ahead({write_file("modes.bin", 1 << 20)});
  std::vector<FileExtent> const extent{{0, 0, 1 << 20}};

  kvikio::defaults::set_compat_mode(kvikio::CompatMode::ON);
  kvikio::defaults::set_auto_direct_io_read(true);
  expect(!ParquetReadAhead::advises(), "advises() is false under O_DIRECT reads");
  read_ahead.request(extent);
  expect(read_ahead.accepted() == 0,
         "KvikIO's O_DIRECT reads bypass the page cache, so nothing is advised");

  kvikio::defaults::set_auto_direct_io_read(false);
  kvikio::defaults::set_compat_mode(kvikio::CompatMode::OFF);
  expect(!ParquetReadAhead::advises(), "advises() is false under GPUDirect Storage");
  read_ahead.request(extent);
  expect(read_ahead.accepted() == 0,
         "GPUDirect Storage reads bypass the page cache, so nothing is advised");

  kvikio::defaults::set_compat_mode(kvikio::CompatMode::ON);
  expect(ParquetReadAhead::advises(), "advises() is true for buffered compatibility-mode reads");
  read_ahead.request(extent);
  expect(read_ahead.accepted() == 1, "buffered compatibility-mode reads are advised");
  read_ahead.wait_idle();
}

void descriptors() {
  constexpr std::size_t kFiles = 64;
  std::vector<std::string> paths;
  std::vector<FileExtent> extents;
  for (std::size_t file = 0; file < kFiles; ++file) {
    paths.push_back(write_file("file." + std::to_string(file), 4096));
    extents.push_back({file, 0, 4096});
  }
  ParquetReadAhead read_ahead(paths);
  auto const before = open_descriptors();
  read_ahead.request(extents);
  expect(read_ahead.accepted() == 1, "the request over many files is accepted");
  read_ahead.wait_idle();
  auto const after = open_descriptors();
  if (after != before)
    std::fprintf(stderr, "open descriptors: %zu before, %zu after advising %zu files\n",
                 before, after, kFiles);
  expect(after == before, "advising a request leaves no descriptor open");
}

void fifo() {
  auto const path = directory / "replaced.parquet";
  expect(::mkfifo(path.c_str(), 0600) == 0, "mkfifo");
  auto done = std::async(std::launch::async, [&] {
    ParquetReadAhead read_ahead({path.string(), write_file("after-fifo.bin", 4096)});
    read_ahead.request({{0, 0, 1 << 20}, {1, 0, 4096}});
    auto const accepted = read_ahead.accepted();
    read_ahead.wait_idle();
    return accepted;
  });
  // A blocked open of the FIFO would wait for a writer forever, holding the
  // destructor in join(); the case gives it ample time and then fails.
  if (done.wait_for(std::chrono::seconds(30)) != std::future_status::ready)
    fail("a FIFO in place of a dataset file blocked read-ahead and its destruction");
  expect(done.get() == 1, "the request naming the FIFO was accepted");
}

}

int main() {
  directory = fs::temp_directory_path() / ("parquet_read_ahead_test." + std::to_string(::getpid()));
  fs::remove_all(directory);
  fs::create_directories(directory);
  modes();
  descriptors();
  fifo();
  fs::remove_all(directory);
  return EXIT_SUCCESS;
}
