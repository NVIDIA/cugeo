// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <tuple>
#include <vector>

namespace cugeo::geometry::cudf::test {

// Writes the bytes of `data`, a contiguous range of one-byte values, to
// `path`, replacing any file there.
template <class Bytes>
void write_file(std::filesystem::path const& path, Bytes const& data) {
  static_assert(sizeof(*std::data(data)) == 1, "write_file takes a range of bytes");
  std::ofstream out{path, std::ios::binary | std::ios::trunc};
  out.write(reinterpret_cast<char const*>(std::data(data)),
            static_cast<std::streamsize>(std::size(data)));
  out.close();
  if (!out) {
    std::fprintf(stderr, "write %s failed\n", path.c_str());
    std::abort();
  }
}

// `count` values of T at `device`, one source of download_all.
template <class T>
struct DeviceValues {
  void const* device;
  std::size_t count;
};

// The values of each of `sources`, in order, copied on `stream` after the
// work already queued there, with one wait on `stream` for all of them. A
// null `stream` is the default stream.
template <class... T>
std::tuple<std::vector<T>...> download_all(cudaStream_t stream,
                                           DeviceValues<T> const&... sources) {
  std::tuple<std::vector<T>...> host{std::vector<T>(sources.count)...};
  auto status = cudaSuccess;
  std::apply(
      [&](auto&... out) {
        ((status = status == cudaSuccess && sources.count != 0
                       ? cudaMemcpyAsync(out.data(), sources.device, sources.count * sizeof(T),
                                         cudaMemcpyDeviceToHost, stream)
                       : status),
         ...);
      },
      host);
  if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "download of %zu bytes: %s\n", ((sources.count * sizeof(T)) + ... + 0),
                 cudaGetErrorString(status));
    std::abort();
  }
  return host;
}

// `count` values of T at `device`, copied on `stream` after the work already
// queued there; blocks on `stream`. A null `stream` is the default stream.
// The stream that produced the borrowed column `view`, the context's
// nonblocking stream: a download on it reads the column after that work,
// which the legacy default stream does not wait for.
inline cudaStream_t producer_stream(cugeo_geometry_cudf_table_cuda_column_view const& view) {
  return reinterpret_cast<cudaStream_t>(view.cuda.producer_handle);
}

template <class T = std::uint8_t>
std::vector<T> download(void const* device, std::size_t count, cudaStream_t stream = nullptr) {
  return std::get<0>(download_all(stream, DeviceValues<T>{device, count}));
}

}
