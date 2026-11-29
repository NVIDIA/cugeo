// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cudf::test::write_file, download and download_all
// (host_io.hpp): write_file writes exactly the bytes of a range and replaces
// a longer file; download returns the values on the device, of any element
// type, after the work queued on its stream, and nothing for a zero count;
// download_all returns each source's values in order; each aborts when it
// fails, download_all when any source fails. The checks that use CUDA run in
// a forked child.
#include "host_io.hpp"
#include "self_test.hpp"

#include <unistd.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::test {
namespace {

std::string read_back(std::filesystem::path const& path)
{
  std::ifstream in{path, std::ios::binary};
  return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

void writes_files()
{
  auto const directory = std::filesystem::temp_directory_path() /
                         ("cugeo_geometry_cudf_host_io_test." + std::to_string(::getpid()));
  std::filesystem::create_directories(directory);
  auto const path = directory / "bytes";
  write_file(path, std::string{"a longer first content"});
  write_file(path, std::vector<std::uint8_t>{0x00, 0xff, 0x41});
  expect(read_back(path) == std::string("\x00\xff\x41", 3),
         "write_file writes exactly the bytes and replaces a longer file");
  write_file(path, std::array<char, 0>{});
  expect(std::filesystem::file_size(path) == 0, "write_file writes an empty range");
  aborts([&] { write_file(directory / "missing" / "bytes", std::string{"x"}); },
         "a write that cannot open its path aborts");
  std::filesystem::remove_all(directory);
}

void downloads()
{
  std::array<std::int32_t, 4> const values{1, -2, 3, 1 << 30};
  void* device{};
  cudaStream_t stream{};
  expect(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream");
  expect(cudaMallocAsync(&device, sizeof(values), stream) == cudaSuccess, "allocate");
  expect(cudaMemcpyAsync(device, values.data(), sizeof(values), cudaMemcpyHostToDevice,
                         stream) == cudaSuccess,
         "upload");
  auto const typed = download<std::int32_t>(device, values.size(), stream);
  expect(typed == std::vector<std::int32_t>(values.begin(), values.end()),
         "download returns the values queued before it on its stream");
  auto const bytes = download(device, 2, stream);
  expect(bytes.size() == 2 && bytes[0] == 1 && bytes[1] == 0, "download of bytes");
  expect(download(device, 0, stream).empty(), "a zero-count download is empty");
  auto const [whole, none, tail] = download_all(
      stream, DeviceValues<std::int32_t>{device, values.size()},
      DeviceValues<std::uint8_t>{device, 0},
      DeviceValues<std::int32_t>{static_cast<std::int32_t const*>(device) + 2, 2});
  expect(whole == std::vector<std::int32_t>(values.begin(), values.end()) && none.empty() &&
             tail == std::vector<std::int32_t>{3, 1 << 30},
         "download_all returns each source's values in order");
  expect(cudaFreeAsync(device, stream) == cudaSuccess && cudaStreamSynchronize(stream) ==
                                                             cudaSuccess,
         "free");
  expect(cudaStreamDestroy(stream) == cudaSuccess, "stream destroy");
}

void refuses_download()
{
  void* device{};
  expect(cudaMalloc(&device, 16) == cudaSuccess, "allocate");
  static_cast<void>(download(device, std::size_t{1} << 30));
}

void refuses_download_all()
{
  void* device{};
  expect(cudaMalloc(&device, 16) == cudaSuccess, "allocate");
  static_cast<void>(download_all(nullptr, DeviceValues<std::uint8_t>{device, 16},
                                 DeviceValues<std::uint8_t>{device, std::size_t{1} << 30}));
}

}

void host_io_self_test()
{
  writes_files();
  passes_in_child(downloads, "download returns the device values");
  aborts(refuses_download, "a download past its allocation aborts");
  aborts(refuses_download_all, "download_all aborts when a later source fails");
}

}
