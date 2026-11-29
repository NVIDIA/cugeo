// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_transform_kernels.hpp"

#include "cuda_failure.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_row_flags.cuh"

#include <cuda_runtime_api.h>

#include <algorithm>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr int kBlock = 256;

// The last index i < n with values[i] <= x, for ascending values with
// values[0] <= x.
__device__ std::uint64_t last_at_most(std::uint64_t const* values, std::uint64_t n,
                                      std::uint64_t x) {
  std::uint64_t low = 0;
  std::uint64_t high = n;
  while (high - low > 1) {
    auto const mid = low + (high - low) / 2;
    if (values[mid] <= x) {
      low = mid;
    } else {
      high = mid;
    }
  }
  return low;
}

struct Shape final {
  std::uint64_t vertices;
  std::uint64_t rows;
  std::uint64_t parts;
  std::uint64_t rings;
  std::uint64_t const* row_parts;
  std::uint64_t const* part_rings;
  std::uint64_t const* ring_coordinates;
  cugeo_geometry_cuda_row_state const* states;
  bool point;
};

__device__ std::uint64_t row_of(Shape const& shape, std::uint64_t vertex) {
  if (shape.point) return vertex;
  // Empty rings, parts and rows share their successor's start offset; the
  // last index at or below the vertex is the one holding it.
  auto const ring = last_at_most(shape.ring_coordinates, shape.rings + 1, vertex);
  auto const part = last_at_most(shape.part_rings, shape.parts + 1, ring);
  return last_at_most(shape.row_parts, shape.rows + 1, part);
}

Shape shape_of(cugeo_geometry_cuda_geometry_desc const& storage) {
  return {storage.vertices,         storage.rows,      storage.parts,
          storage.rings,            storage.row_parts, storage.part_rings,
          storage.ring_coordinates, storage.states,    storage.kind == CUGEO_GEOMETRY_CUDA_POINT};
}

__global__ void __launch_bounds__(kBlock)
    demanded_vertex_bits_kernel(Shape const shape, std::uint8_t const* selected,
                                std::uint32_t* bits) {
  auto const word = static_cast<std::uint64_t>(blockIdx.x) * kBlock + threadIdx.x;
  auto const first = word * 32;
  if (first >= shape.vertices) return;
  std::uint32_t value = 0;
  for (std::uint32_t bit = 0; bit < 32 && first + bit < shape.vertices; ++bit) {
    auto const vertex = first + bit;
    if (shape.point && shape.states[vertex] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
    if (selected == nullptr || selected[row_of(shape, vertex)] != 0) value |= 1u << bit;
  }
  bits[word] = value;
}

// The bit of a byte value in a 32-bit union: 1 << value below 31, and bit 31
// for every value from 31, so an out-of-range value never aliases a lower one.
__device__ __forceinline__ std::uint32_t value_bit(std::uint8_t value) {
  return value < 31 ? 1u << value : 1u << 31;
}

__global__ void __launch_bounds__(kBlock)
    rows_with_values_kernel(Shape const shape, std::uint8_t const* value, std::uint32_t codes,
                            std::uint8_t* flags) {
  for (auto vertex = static_cast<std::uint64_t>(blockIdx.x) * kBlock + threadIdx.x;
       vertex < shape.vertices; vertex += static_cast<std::uint64_t>(gridDim.x) * kBlock) {
    if ((codes & value_bit(value[vertex])) != 0) {
      flag_row(flags, static_cast<::cudf::size_type>(row_of(shape, vertex)));
    }
  }
}

__global__ void __launch_bounds__(kBlock)
    vertex_value_bits_kernel(Shape const shape, std::uint8_t const* value,
                             std::uint8_t const* excluded, std::uint32_t* found) {
  std::uint32_t local = 0;
  for (auto vertex = static_cast<std::uint64_t>(blockIdx.x) * kBlock + threadIdx.x;
       vertex < shape.vertices; vertex += static_cast<std::uint64_t>(gridDim.x) * kBlock) {
    auto const bit = value_bit(value[vertex]);
    if ((local & bit) != 0) continue;
    if (excluded == nullptr || excluded[row_of(shape, vertex)] == 0) local |= bit;
  }
  if (local != 0) atomicOr(found, local);
}

__global__ void __launch_bounds__(kBlock)
    write_transformed_kernel(double* coordinates, double const* xy, std::uint8_t const* status,
                             std::size_t count) {
  auto const i = static_cast<std::size_t>(blockIdx.x) * kBlock + threadIdx.x;
  if (i >= count || status[i] != 0) return;
  coordinates[4 * i] = xy[2 * i];
  coordinates[4 * i + 1] = xy[2 * i + 1];
}

unsigned blocks_for(std::uint64_t items) {
  return static_cast<unsigned>((items + kBlock - 1) / kBlock);
}

}  // namespace

void demanded_vertex_bits(cugeo_geometry_cuda_geometry_desc const& storage, std::uint8_t const* selected,
                          std::uint32_t* bits, ::cuda::stream_ref stream) {
  auto const words = (storage.vertices + 31) / 32;
  if (words == 0) return;
  demanded_vertex_bits_kernel<<<blocks_for(words), kBlock, 0, stream.get()>>>(
      shape_of(storage), selected, bits);
  require_cuda(cudaGetLastError(), "ST_Transform demanded vertices kernel launch");
}

std::unique_ptr<::cudf::column> rows_with_values(cugeo_geometry_cuda_geometry_desc const& storage,
                                               std::uint8_t const* value, std::uint32_t codes,
                                               ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr) {
  auto const rows = static_cast<::cudf::size_type>(storage.rows);
  auto flags = cleared_row_flags(rows, stream, mr);
  if (storage.vertices != 0) {
    auto const blocks = static_cast<unsigned>(
        std::min<std::uint64_t>((storage.vertices + kBlock - 1) / kBlock, 1024));
    rows_with_values_kernel<<<blocks, kBlock, 0, stream.get()>>>(
        shape_of(storage), value, codes, static_cast<std::uint8_t*>(flags.data()));
    require_cuda(cudaGetLastError(), "ST_Transform failed rows kernel launch");
  }
  return row_flag_column(std::move(flags), rows);
}

void vertex_value_bits(cugeo_geometry_cuda_geometry_desc const& storage, std::uint8_t const* value,
                       std::uint8_t const* excluded, std::uint32_t* found,
                       ::cuda::stream_ref stream) {
  if (storage.vertices == 0) return;
  auto const blocks = std::min<unsigned>(blocks_for(storage.vertices), 1024u);
  vertex_value_bits_kernel<<<blocks, kBlock, 0, stream.get()>>>(shape_of(storage), value,
                                                                excluded, found);
  require_cuda(cudaGetLastError(), "ST_Transform vertex outcome kernel launch");
}

void write_transformed(double* coordinates, double const* xy, std::uint8_t const* status,
                       std::size_t count, ::cuda::stream_ref stream) {
  if (count == 0) return;
  write_transformed_kernel<<<blocks_for(count), kBlock, 0, stream.get()>>>(coordinates, xy,
                                                                          status, count);
  require_cuda(cudaGetLastError(), "ST_Transform coordinate write kernel launch");
}

}  // namespace cugeo::geometry::cudf::detail::stage
