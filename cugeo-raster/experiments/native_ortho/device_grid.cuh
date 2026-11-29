// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_LOCAL_DEVICE_GRID_CUH
#define CUGEO_LOCAL_DEVICE_GRID_CUH

#include "geolocation_numeric.cuh"
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>

namespace {

__device__ bool device_world_bounds(cugeo_local_inverse_cell& cell) {
  bool interior = true, moderate = true;
  for (int k = 0; k < 2; ++k) {
    interior = interior && cell.parameter_lo[k] == 0.0 && cell.parameter_hi[k] == 1.0;
    for (int i = 0; i < 4; ++i) {
      double v = fabs(cell.nodes[i][k]);
      moderate = moderate && v >= 0x1p-64 && v <= 0x1p64;
    }
  }
  if (interior && moderate) {
    // At (0,0),(1,0),(0,1),(1,1) the exact bilinear values are the nodes.
    // These exponent bounds exclude every expansion under/overflow decline.
    for (int k = 0; k < 2; ++k) {
      cell.world_lo[k] = cell.world_hi[k] = cell.nodes[0][k];
      for (int i = 1; i < 4; ++i) {
        cell.world_lo[k] = fmin(cell.world_lo[k], cell.nodes[i][k]);
        cell.world_hi[k] = fmax(cell.world_hi[k], cell.nodes[i][k]);
      }
    }
    return true;
  }
  BoundsCell bounds;
  for (int i = 0; i < 4; ++i)
    for (int k = 0; k < 2; ++k) bounds.nodes[i][k] = cell.nodes[i][k];
  for (int k = 0; k < 2; ++k) {
    bounds.parameters[k][0] = cell.parameter_lo[k];
    bounds.parameters[k][1] = cell.parameter_hi[k];
  }
  BoundsSlot slots[16];
  double world[2][2];
  if (geolocation_numeric::world_bounds(bounds, slots, world, 26) != geolocation_numeric::None)
    return false;
  for (int k = 0; k < 2; ++k) {
    cell.world_lo[k] = world[k][0];
    cell.world_hi[k] = world[k][1];
  }
  return true;
}

__global__ void build_device_cells(CugeoLocalGrid description,
    const CugeoLocalInverseAxis* axes, cugeo_local_inverse_cell* cells, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(blockDim.x) * gridDim.x) {
    cugeo_local_inverse_cell cell = {};
    const size_t width = description.width - 1;
    size_t x = i % width, y = i / width;
    const auto& u = axes[x];
    const auto& v = axes[width + y];
    for (int k = 0; k < 2; ++k) {
      cell.source_offset[k] = description.offset[k];
      cell.source_step[k] = description.step[k];
    }
    cell.index[0] = x; cell.index[1] = y;
    cell.source_extent[0] = description.source_width;
    cell.source_extent[1] = description.source_height;
    cell.center = description.center;
    bool empty = u.kind == 1 || v.kind == 1;
    bool unresolved = u.kind == 3 || v.kind == 3;
    if (!empty && !unresolved) {
      cell.parameter_lo[0] = u.lo; cell.parameter_hi[0] = u.hi;
      cell.parameter_lo[1] = v.lo; cell.parameter_hi[1] = v.hi;
    }
    bool hole = false, finite = true;
    if (!empty) {
      size_t p = y * description.width + x;
      size_t positions[4] = {p, p + 1, p + description.width, p + description.width + 1};
      for (int j = 0; j < 4; ++j) {
        cell.nodes[j][0] = description.longitude[positions[j]];
        cell.nodes[j][1] = description.latitude[positions[j]];
        hole = hole || (description.has_nodata && cell.nodes[j][0] == description.x_nodata);
        finite = finite && isfinite(cell.nodes[j][0]) && isfinite(cell.nodes[j][1]);
      }
    }
    cell.kind = empty ? 1 : hole ? 2 : (!finite || unresolved) ? 3 : 0;
    if (cell.kind != 0 || !device_world_bounds(cell)) {
      if (cell.kind == 0) cell.kind = 3;
      for (int k = 0; k < 2; ++k) { cell.world_lo[k] = -INFINITY; cell.world_hi[k] = INFINITY; }
    }
    cells[i] = cell;
  }
}

__device__ size_t preorder_node(size_t first_leaf, unsigned depth) {
  return 2 * first_leaf + depth - __popcll(first_leaf);
}

__global__ void device_tree_leaves(const cugeo_local_inverse_cell* cells, size_t count,
    CandidateNode* nodes, size_t leaves, unsigned height) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < leaves; i += size_t(blockDim.x) * gridDim.x) {
    size_t at = preorder_node(i, height);
    CandidateNode node = {};
    node.cell = i < count ? i : SIZE_MAX;
    node.end = at + 1;
    bool empty = i >= count || cells[i].kind == 1 || cells[i].kind == 2;
    for (int k = 0; k < 2; ++k) {
      node.lo[k] = empty ? INFINITY : cells[i].world_lo[k];
      node.hi[k] = empty ? -INFINITY : cells[i].world_hi[k];
    }
    nodes[at] = node;
  }
}

__global__ void device_tree_level(CandidateNode* nodes, unsigned height, unsigned depth) {
  size_t count = size_t(1) << depth;
  size_t span = size_t(1) << (height - depth);
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(blockDim.x) * gridDim.x) {
    size_t at = preorder_node(i * span, depth);
    const auto& left = nodes[at + 1];
    const auto& right = nodes[at + span];
    CandidateNode node = {};
    node.cell = SIZE_MAX; node.end = at + 2 * span - 1;
    for (int k = 0; k < 2; ++k) {
      node.lo[k] = fmin(left.lo[k], right.lo[k]);
      node.hi[k] = fmax(left.hi[k], right.hi[k]);
    }
    nodes[at] = node;
  }
}

unsigned grid_blocks(size_t count) {
  return unsigned(std::min(size_t(65535), count / 128 + size_t(count % 128 != 0)));
}

__global__ void spatial_tree_nodes(const cugeo_local_inverse_cell* cells,
    size_t width, size_t height, CandidateNode* nodes, size_t* parents,
    unsigned* arrivals, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(blockDim.x) * gridDim.x) {
    size_t parent;
    CandidateNode node = spatial_node(width, height, i, parent);
    bool leaf = node.end == i + 1;
    for (int k = 0; k < 2; ++k) {
      node.lo[k] = INFINITY;
      node.hi[k] = -INFINITY;
    }
    if (leaf) spatial_cell_bounds(node, cells[node.cell]);
    nodes[i] = node;
    parents[i] = parent;
    arrivals[i] = 0;
  }
}

__global__ void spatial_tree_bounds(CandidateNode* nodes, const size_t* parents,
    unsigned* arrivals, size_t count) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += size_t(blockDim.x) * gridDim.x) {
    if (nodes[i].end != i + 1) continue;
    size_t at = parents[i];
    while (at != SIZE_MAX) {
      // The second child acquires the first child's completed bounds and
      // publishes both subtrees before notifying their parent.
      cuda::atomic_ref<unsigned, cuda::thread_scope_device> ready(arrivals[at]);
      if (ready.fetch_add(1, cuda::memory_order_acq_rel) == 0) break;
      const auto& left = nodes[at + 1];
      const auto& right = nodes[nodes[at].cell];
      for (int k = 0; k < 2; ++k) {
        nodes[at].lo[k] = fmin(left.lo[k], right.lo[k]);
        nodes[at].hi[k] = fmax(left.hi[k], right.hi[k]);
      }
      at = parents[at];
    }
  }
}

}

extern "C" int cugeo_local_ortho_inverse_prepare_device(const CugeoLocalGrid* d,
    const CugeoLocalInverseAxis* axes, void* stream, cugeo_local_inverse_grid** out) {
  if (!out) return int(cudaErrorInvalidValue);
  *out = nullptr;
  if (!d || !axes || !stream || d->size != sizeof(*d) || d->device != 1 ||
      !d->longitude || !d->latitude || !d->source_width || !d->source_height ||
      d->epsg != 4326 || d->center > 1 || d->has_nodata > 1 ||
      d->width < 2 || d->height < 2 || d->width - 1 > SIZE_MAX / (d->height - 1) ||
      d->width - 1 > SIZE_MAX - (d->height - 1)) return int(cudaErrorInvalidValue);
  if (d->width > SIZE_MAX / d->height ||
      d->width * d->height > SIZE_MAX / sizeof(double) ||
      d->longitude_bytes < d->width * d->height * sizeof(double) ||
      d->latitude_bytes < d->width * d->height * sizeof(double)) return int(cudaErrorInvalidValue);
  for (int k = 0; k < 2; ++k)
    if (!std::isfinite(d->offset[k]) || !std::isfinite(d->step[k]) || d->step[k] == 0.0)
      return int(cudaErrorInvalidValue);
  size_t count = (d->width - 1) * (d->height - 1);
  if (count > SIZE_MAX / sizeof(cugeo_local_inverse_cell)) return int(cudaErrorInvalidValue);
  size_t axis_count = d->width - 1 + d->height - 1;
  if (axis_count > SIZE_MAX / sizeof(*axes)) return int(cudaErrorInvalidValue);
  for (size_t i = 0; i < axis_count; ++i)
    if ((axes[i].kind != 0 && axes[i].kind != 1 && axes[i].kind != 3) || axes[i].padding ||
        (axes[i].kind == 0 && (!std::isfinite(axes[i].lo) || !std::isfinite(axes[i].hi) ||
                               axes[i].lo > axes[i].hi))) return int(cudaErrorInvalidValue);
  auto* grid = new (std::nothrow) cugeo_local_inverse_grid;
  if (!grid) return int(cudaErrorMemoryAllocation);
  grid->stream = static_cast<cudaStream_t>(stream);
  CUcontext bound = nullptr;
  if (cuCtxGetCurrent(&grid->context) != CUDA_SUCCESS || !grid->context ||
      cuStreamGetCtx(static_cast<CUstream>(stream), &bound) != CUDA_SUCCESS || bound != grid->context) {
    delete grid; return int(cudaErrorInvalidResourceHandle);
  }
  CugeoLocalInverseAxis* device_axes = nullptr;
  size_t cell_bytes = count * sizeof(cugeo_local_inverse_cell);
  grid->temporary_device_bytes = axis_count * sizeof(*axes);
  cudaError_t code = cudaMalloc(&grid->cells, cell_bytes);
  if (code != cudaSuccess) cudaGetLastError();
  if (code == cudaSuccess) {
    code = cudaMalloc(&device_axes, axis_count * sizeof(*axes));
    if (code != cudaSuccess) cudaGetLastError();
  }
  if (code == cudaSuccess) code = cudaMemcpyAsync(device_axes, axes, axis_count * sizeof(*axes), cudaMemcpyHostToDevice, grid->stream);
  if (code == cudaSuccess) {
    build_device_cells<<<grid_blocks(count), 128, 0, grid->stream>>>(*d, device_axes, grid->cells, count);
    code = cudaGetLastError();
  }
  bool fits_spatial = count <= (SIZE_MAX / sizeof(CandidateNode) + 1) / 2;
  size_t spatial_count = fits_spatial ? 2 * count - 1 : 0;
  size_t spatial_bytes = spatial_count * sizeof(CandidateNode);
  size_t fallback_bytes = (count + 1) * sizeof(size_t);
  bool fits_index = spatial_bytes <= SIZE_MAX - fallback_bytes;
  size_t spatial_index_bytes = fits_index ? spatial_bytes + fallback_bytes : 0;
  size_t* parents = nullptr;
  unsigned* arrivals = nullptr;
  void* selection_storage = nullptr;
  size_t selection_bytes = 0;
  bool spatial = false;
  size_t scratch_per_node = sizeof(size_t) + sizeof(unsigned);
  bool try_spatial = code == cudaSuccess && fits_spatial && fits_index &&
      spatial_index_bytes <= SIZE_MAX - cell_bytes &&
      fallback_bytes <= SIZE_MAX - grid->temporary_device_bytes &&
      spatial_count <= (SIZE_MAX - grid->temporary_device_bytes - fallback_bytes) /
          (scratch_per_node + sizeof(CandidateNode));
  thrust::counting_iterator<size_t> ids(0);
  if (try_spatial) {
    code = cub::DeviceSelect::If(nullptr, selection_bytes, ids,
        static_cast<size_t*>(nullptr), static_cast<size_t*>(nullptr), count,
        UnboundedCell{grid->cells}, grid->stream);
    if (code == cudaSuccess)
      try_spatial = selection_bytes <= SIZE_MAX - grid->temporary_device_bytes -
          spatial_count * (scratch_per_node + sizeof(CandidateNode)) - fallback_bytes;
  }
  if (try_spatial && code == cudaSuccess) code = cudaMalloc(&grid->index_storage, spatial_index_bytes);
  if (try_spatial && code == cudaSuccess) code = cudaMalloc(&parents, spatial_count * sizeof(size_t));
  if (try_spatial && code == cudaSuccess) code = cudaMalloc(&arrivals, spatial_count * sizeof(unsigned));
  if (try_spatial && code == cudaSuccess) code = cudaMalloc(&selection_storage, selection_bytes);
  if (parents) grid->temporary_device_bytes += spatial_count * sizeof(size_t);
  if (arrivals) grid->temporary_device_bytes += spatial_count * sizeof(unsigned);
  if (selection_storage) grid->temporary_device_bytes += selection_bytes;
  if (try_spatial && code == cudaSuccess) {
    auto* nodes = static_cast<CandidateNode*>(grid->index_storage);
    auto* fallback = reinterpret_cast<size_t*>(static_cast<char*>(grid->index_storage) + spatial_bytes);
    auto* fallback_count = fallback + count;
    code = cub::DeviceSelect::If(selection_storage, selection_bytes, ids, fallback,
        fallback_count, count, UnboundedCell{grid->cells}, grid->stream);
    if (code == cudaSuccess) {
      spatial_tree_nodes<<<grid_blocks(spatial_count), 128, 0, grid->stream>>>(
          grid->cells, d->width - 1, d->height - 1, nodes, parents, arrivals, spatial_count);
      code = cudaGetLastError();
    }
    if (code == cudaSuccess) {
      spatial_tree_bounds<<<grid_blocks(spatial_count), 128, 0, grid->stream>>>(
          nodes, parents, arrivals, spatial_count);
      code = cudaGetLastError();
    }
    if (code == cudaSuccess) {
      grid->index = {nodes, fallback, spatial_count, 0, true, fallback_count};
      spatial = true;
    }
  }
  if (parents || arrivals || selection_storage) {
    if (cudaStreamSynchronize(grid->stream) != cudaSuccess) std::abort();
    ++grid->stream_synchronizations;
    if (parents && cudaFree(parents) != cudaSuccess) std::abort();
    if (arrivals && cudaFree(arrivals) != cudaSuccess) std::abort();
    if (selection_storage && cudaFree(selection_storage) != cudaSuccess) std::abort();
  }
  if (try_spatial && code == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    if (grid->index_storage) {
      grid->temporary_device_bytes += spatial_index_bytes;
      if (cudaFree(grid->index_storage) != cudaSuccess) std::abort();
    }
    grid->index_storage = nullptr;
    code = cudaSuccess;
  }
  size_t leaves = 1; unsigned height = 0;
  while (leaves < count && leaves <= SIZE_MAX / 2) { leaves *= 2; ++height; }
  bool indexed = leaves >= count && leaves <= (SIZE_MAX / sizeof(CandidateNode) + 1) / 2;
  size_t node_count = indexed ? 2 * leaves - 1 : 0;
  size_t tree_bytes = node_count * sizeof(CandidateNode);
  indexed = indexed && tree_bytes <= SIZE_MAX - cell_bytes;
  if (code == cudaSuccess && indexed && !spatial) {
    code = cudaMalloc(&grid->index_storage, tree_bytes);
    if (code != cudaSuccess) cudaGetLastError();
    if (code == cudaErrorMemoryAllocation) { indexed = false; code = cudaSuccess; }
  }
  if (code == cudaSuccess && indexed && !spatial) {
    auto* nodes = static_cast<CandidateNode*>(grid->index_storage);
    device_tree_leaves<<<grid_blocks(leaves), 128, 0, grid->stream>>>(grid->cells, count, nodes, leaves, height);
    code = cudaGetLastError();
    for (unsigned depth = height; depth-- > 0 && code == cudaSuccess;) {
      device_tree_level<<<grid_blocks(size_t(1) << depth), 128, 0, grid->stream>>>(nodes, height, depth);
      code = cudaGetLastError();
    }
    grid->index = {nodes, nullptr, node_count, 0};
  }
  // Borrowed coordinates and host axes are protected through partial submission.
  if (cudaStreamSynchronize(grid->stream) != cudaSuccess) std::abort();
  if (device_axes && cudaFree(device_axes) != cudaSuccess) std::abort();
  if (code != cudaSuccess) {
    if (grid->index_storage && cudaFree(grid->index_storage) != cudaSuccess) std::abort();
    if (grid->cells && cudaFree(grid->cells) != cudaSuccess) std::abort();
    delete grid; return int(code);
  }
  grid->cell_count = count;
  grid->indexed = spatial || indexed;
  grid->device_bytes = cell_bytes + (spatial ? spatial_index_bytes : indexed ? tree_bytes : 0);
  *out = grid;
  return int(cudaSuccess);
}

#endif
