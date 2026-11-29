// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The device validity pack of table import (launch_table_mask_pack_kernel)
// and the validity unpack of host result export (launch_host_normalize with
// value_bytes 0), each against a bit-by-bit model of its inputs: zero rows,
// row counts around and off the 32-bit word, all-NULL, no-NULL and mixed
// validity, bitmask sources at a bit offset, exact-size sources, and sources
// whose bytes or bits outside the logical rows are set. Both launchers refuse
// a count past kCubLaunchItems without enqueueing work.

#include "cub_launch_limit.hpp"
#include "result_export_kernels.hpp"
#include "table_validity_kernels.hpp"

#include <cuda_runtime_api.h>

#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::DeviceMaskPackRequest;

void check(cudaError_t status) { assert(status == cudaSuccess); }

enum class Pattern { kAllNull, kNoNull, kMixed };

bool valid_at(Pattern pattern, std::uint64_t row)
{
  switch (pattern) {
    case Pattern::kAllNull: return false;
    case Pattern::kNoNull: return true;
    case Pattern::kMixed: return ((row * 2654435761u) >> 7) % 3 != 0;
  }
  return false;
}

// An LSB0 bitmask of exactly the bytes that hold bits [0, offset + rows),
// whose logical row r is bit offset + r; every other bit is set, so a read
// outside the logical rows shows, and memcheck reports a read past them.
std::vector<std::uint8_t> bitmask_source(Pattern pattern, std::uint64_t rows,
                                         std::uint64_t offset)
{
  std::vector<std::uint8_t> bits((offset + rows + 7) / 8, 0xff);
  for (std::uint64_t row = 0; row < rows; ++row) {
    auto const bit = offset + row;
    if (!valid_at(pattern, row)) {
      bits[bit / 8] = static_cast<std::uint8_t>(bits[bit / 8] & ~(1u << (bit % 8)));
    }
  }
  return bits;
}

// One byte per row, nonzero when valid, followed by `padding` nonzero bytes:
// with none, memcheck reports a read past the last row; with some, a read
// past it shows in the tail bits.
std::vector<std::uint8_t> byte_source(Pattern pattern, std::uint64_t rows, std::uint64_t padding)
{
  std::vector<std::uint8_t> bytes(rows + padding, 1);
  for (std::uint64_t row = 0; row < rows; ++row) {
    bytes[row] = valid_at(pattern, row) ? (row % 2 == 0 ? 1 : 0x80) : 0;
  }
  return bytes;
}

template <class T>
T* upload(std::vector<T> const& host, cudaStream_t stream)
{
  T* device{};
  check(cudaMalloc(reinterpret_cast<void**>(&device),
                   host.empty() ? 1 : host.size() * sizeof(T)));
  check(cudaMemcpyAsync(device, host.data(), host.size() * sizeof(T),
                        cudaMemcpyHostToDevice, stream));
  return device;
}

// Every logical word holds row r's validity in bit r % 32, the bits past the
// last row are clear, and rows less the set bits is the expected null count.
// `offset` is the bitmask's bit offset, or the byte source's padding.
void pack_matches_model(std::uint32_t encoding, Pattern pattern, std::uint64_t rows,
                        std::uint64_t offset, cudaStream_t stream)
{
  auto const source = encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW
                          ? byte_source(pattern, rows, offset)
                          : bitmask_source(pattern, rows, offset);
  auto* device_source = upload(source, stream);
  auto const words = (rows + 31) / 32;
  std::vector<std::uint32_t> output(words + 1, 0xa5a5a5a5u);
  auto* device_output = upload(output, stream);
  DeviceMaskPackRequest const request{encoding,
                                      0,
                                      rows,
                                      encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW ? 0 : offset,
                                      reinterpret_cast<std::uintptr_t>(device_source),
                                      reinterpret_cast<std::uintptr_t>(device_output)};
  assert(cugeo::geometry::cudf::detail::launch_table_mask_pack_kernel(request, stream) ==
         CUGEO_GEOMETRY_CUDF_SUCCESS);
  check(cudaMemcpyAsync(output.data(), device_output, output.size() * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  std::uint64_t nulls{};
  std::uint64_t set_bits{};
  for (std::uint64_t word = 0; word < words; ++word) {
    std::uint32_t expected{};
    for (std::uint64_t bit = 0; bit < 32 && word * 32 + bit < rows; ++bit) {
      if (valid_at(pattern, word * 32 + bit)) {
        expected |= 1u << bit;
      } else {
        ++nulls;
      }
    }
    if (output[word] != expected) {
      std::fprintf(stderr, "pack encoding %u rows %llu offset %llu word %llu: %08x != %08x\n",
                   encoding, static_cast<unsigned long long>(rows),
                   static_cast<unsigned long long>(offset),
                   static_cast<unsigned long long>(word), output[word], expected);
    }
    assert(output[word] == expected);
    set_bits += static_cast<std::uint64_t>(std::popcount(output[word]));
  }
  assert(rows - set_bits == nulls);
  if (pattern == Pattern::kAllNull) assert(nulls == rows);
  if (pattern == Pattern::kNoNull) assert(nulls == 0);
  // Zero rows enqueue nothing; any other count writes only its logical words.
  assert(output[words] == 0xa5a5a5a5u);
  check(cudaFree(device_source));
  check(cudaFree(device_output));
}

// Row r's byte is 1 when it is valid and 0 when it is NULL; nothing past the
// last row is written.
void unpack_matches_model(Pattern pattern, std::uint64_t rows, cudaStream_t stream)
{
  auto const source = bitmask_source(pattern, rows, 0);
  auto* device_source = upload(source, stream);
  std::vector<std::uint8_t> output(rows + 8, 0xa5);
  auto* device_output = upload(output, stream);
  assert(cugeo::geometry::cudf::detail::launch_host_normalize(
             0, rows, 0, reinterpret_cast<CUdeviceptr>(device_source), 0,
             reinterpret_cast<CUdeviceptr>(device_output),
             reinterpret_cast<CUstream>(stream)) == CUGEO_GEOMETRY_CUDF_SUCCESS);
  check(cudaMemcpyAsync(output.data(), device_output, output.size(), cudaMemcpyDeviceToHost,
                        stream));
  check(cudaStreamSynchronize(stream));
  std::uint64_t nulls{};
  for (std::uint64_t row = 0; row < rows; ++row) {
    auto const expected = valid_at(pattern, row) ? 1 : 0;
    if (expected == 0) ++nulls;
    assert(output[row] == expected);
  }
  if (pattern == Pattern::kAllNull) assert(nulls == rows);
  if (pattern == Pattern::kNoNull) assert(nulls == 0);
  for (auto row = rows; row < output.size(); ++row) assert(output[row] == 0xa5);
  check(cudaFree(device_source));
  check(cudaFree(device_output));
}

// A captured kernel: its grid and block, and its first two arguments, which
// for CUB's DeviceFor and DeviceTransform kernels are the item count (a
// 64-bit offset for a 64-bit count) and, for DeviceTransform, the items each
// thread takes.
struct CapturedKernel final {
  std::uint64_t grid;
  std::uint64_t block;
  std::uint64_t items;
  std::int32_t items_per_thread;
};

// The kernels a capture of `launch` on `stream` records; the work is never
// executed, so the launch needs no buffers.
template <class Launch>
std::vector<CapturedKernel> captured_kernels(cudaStream_t stream, Launch const& launch)
{
  check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  launch();
  cudaGraph_t graph{};
  check(cudaStreamEndCapture(stream, &graph));
  std::size_t count{};
  check(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> nodes(count);
  if (count != 0) check(cudaGraphGetNodes(graph, nodes.data(), &count));
  std::vector<CapturedKernel> kernels;
  for (auto const node : nodes) {
    cudaGraphNodeType type{};
    check(cudaGraphNodeGetType(node, &type));
    assert(type == cudaGraphNodeTypeKernel);
    cudaKernelNodeParams params{};
    check(cudaGraphKernelNodeGetParams(node, &params));
    assert(params.kernelParams != nullptr && params.gridDim.y == 1 && params.gridDim.z == 1);
    CapturedKernel kernel{params.gridDim.x, params.blockDim.x, 0, 0};
    std::memcpy(&kernel.items, params.kernelParams[0], sizeof(kernel.items));
    std::memcpy(&kernel.items_per_thread, params.kernelParams[1], sizeof(kernel.items_per_thread));
    kernels.push_back(kernel);
  }
  check(cudaGraphDestroy(graph));
  return kernels;
}

// The one kernel a successful launch of `items` records.
template <class Launch>
CapturedKernel launched(cudaStream_t stream, Launch const& launch, std::uint64_t items)
{
  auto const kernels = captured_kernels(stream, [&] { assert(launch(items) == CUGEO_GEOMETRY_CUDF_SUCCESS); });
  assert(kernels.size() == 1);
  return kernels.front();
}

// Past kCubLaunchItems words or rows both launchers return
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED and enqueue nothing. At the bound and at a count
// below it that fills no whole tile, each launches one kernel that is given
// every requested item and whose grid covers them: DeviceFor takes
// 256 x 2 items per block (CUB's for_each policy_selector), DeviceTransform
// the items per thread it passes its kernel.
void launch_counts_are_bounded(cudaStream_t stream)
{
  auto const pack_rows = [&](std::uint64_t rows) {
    return cugeo::geometry::cudf::detail::launch_table_mask_pack_kernel(
        DeviceMaskPackRequest{CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW, 0, rows, 0, 0, 0}, stream);
  };
  auto const unpack = [&](std::uint64_t rows) {
    return cugeo::geometry::cudf::detail::launch_host_normalize(0, rows, 0, 0, 0, 0,
                                                       reinterpret_cast<CUstream>(stream));
  };
  auto const refused = [&](auto const& launch, std::uint64_t items) {
    assert(captured_kernels(stream, [&] {
             assert(launch(items) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
           }).empty());
  };
  auto const bound = cugeo::geometry::cudf::detail::kCubLaunchItems;
  for (auto const rows : {bound * 32 + 1, std::uint64_t{1} << 45, (std::uint64_t{1} << 62) + 1}) {
    refused(pack_rows, rows);
  }
  for (auto const rows : {bound + 1, std::uint64_t{1} << 40, (std::uint64_t{1} << 62) + 1}) {
    refused(unpack, rows);
  }
  for (std::uint64_t const items : {bound, (std::uint64_t{3} << 28) + 5}) {
    auto const pack = launched(stream, pack_rows, items * 32 - 7);
    assert(pack.block == 256);
    assert(pack.items == items);
    assert(pack.grid == (items + 511) / 512);
    auto const validity = launched(stream, unpack, items);
    assert(validity.items == items);
    assert(validity.items_per_thread > 0);
    auto const tile = validity.block * static_cast<std::uint64_t>(validity.items_per_thread);
    assert(validity.grid == (items + tile - 1) / tile);
  }
}

}

int main()
{
  cudaStream_t stream{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (std::uint64_t const rows : {0, 1, 31, 32, 33, 37, 64, 1000, 4099}) {
    for (auto const pattern : {Pattern::kAllNull, Pattern::kNoNull, Pattern::kMixed}) {
      for (std::uint64_t const padding : {0, 32}) {
        pack_matches_model(CUGEO_GEOMETRY_CUDF_VALIDITY_BYTE_PER_ROW, pattern, rows, padding, stream);
      }
      for (std::uint64_t const offset : {0, 3, 13, 40}) {
        pack_matches_model(CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0, pattern, rows, offset, stream);
      }
      unpack_matches_model(pattern, rows, stream);
    }
  }
  launch_counts_are_bounded(stream);
  check(cudaStreamDestroy(stream));
  return 0;
}
