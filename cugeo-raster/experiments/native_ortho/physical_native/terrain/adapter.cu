// SPDX-FileCopyrightText: Copyright 2013-2022 CS GROUP
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*
 * Numerical terrain kernels retain the attribution in physical/NOTICE.
 */
#include "adapter.h"
#include "resource_accounting.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cub/device/device_scan.cuh>
#include <cuda.h>
#include <cuda_runtime.h>
#include <memory>
#include <nvtx3/nvToolsExt.h>
#include <stdexcept>
#include <string>
#include <vector>
#undef NAN
#undef INFINITY
#include "../../physical/cuda/duvenhage.cu"
#include "../../physical/cuda/terrain_build.cu"

namespace {
struct Failure {
  int kind;
  std::string message;
};
void require(bool valid, const char *message) {
  if (!valid)
    throw Failure{1, message};
}
void driver(CUresult status) {
  if (status != CUDA_SUCCESS) {
    const char *message = nullptr;
    cuGetErrorString(status, &message);
    throw Failure{status == CUDA_ERROR_OUT_OF_MEMORY ? 3 : 4,
                  message ? message : "CUDA driver error"};
  }
}
void pointer_status(CUresult status) {
  require(status != CUDA_ERROR_INVALID_VALUE,
          "terrain output requires a device allocation pointer");
  driver(status);
}
void runtime(cudaError_t status) {
  if (status != cudaSuccess)
    throw Failure{status == cudaErrorMemoryAllocation ? 3 : 4,
                  cudaGetErrorString(status)};
}
struct Range {
  explicit Range(const char *name) { nvtxRangePushA(name); }
  ~Range() { nvtxRangePop(); }
};
template <class F> int boundary(char *error, size_t size, F function) noexcept {
  if (error && size)
    error[0] = 0;
  try {
    function();
    return 0;
  } catch (const Failure &e) {
    if (error && size)
      std::snprintf(error, size, "%s", e.message.c_str());
    return e.kind;
  } catch (const std::bad_alloc &) {
    if (error && size)
      std::snprintf(error, size,
                    "resource limit: native terrain host allocation");
    return 3;
  } catch (const std::exception &e) {
    if (error && size)
      std::snprintf(error, size, "%s", e.what());
    return 1;
  } catch (...) {
    return 4;
  }
}
size_t bytes(size_t count, size_t width) {
  require(width != 0, "zero terrain element size");
  if (count > SIZE_MAX / width) throw Failure{3, "terrain byte extent overflow"};
  return count * width;
}
void check_context(CUcontext context, CUstream stream) {
  require(context && reinterpret_cast<uintptr_t>(stream) > 2,
          "explicit context and non-default stream required");
  CUcontext current = nullptr, owner = nullptr;
  driver(cuCtxGetCurrent(&current));
  require(current == context,
          "terrain current context differs from declared context");
  driver(cuStreamGetCtx(stream, &owner));
  require(owner == context, "terrain stream belongs to another context");
}
struct ContextScope {
  bool pushed = false;
  explicit ContextScope(CUcontext context) {
    CUcontext current = nullptr;
    driver(cuCtxGetCurrent(&current));
    if (current != context) {
      driver(cuCtxPushCurrent(context));
      pushed = true;
    }
  }
  ~ContextScope() {
    if (pushed) {
      CUcontext context;
      if (cuCtxPopCurrent(&context) != CUDA_SUCCESS)
        std::abort();
    }
  }
};
using cugeo_terrain_resources::Budget;
using cugeo_terrain_resources::Charge;
struct Allocation { CUdeviceptr pointer; size_t bytes; Charge charge; };
struct BudgetHandle { CUcontext context; std::shared_ptr<Budget> budget; };
struct Storage {
  CUcontext context;
  CUstream stream;
  CUevent event = nullptr;
  bool recorded = false, completed = false;
  std::vector<Allocation> allocations;
  std::shared_ptr<Budget> budget;
  size_t device_bytes = 0, pinned_bytes = 0;
  std::vector<void *> pinned;
  Storage(CUcontext c, CUstream s, std::shared_ptr<Budget> b = {}) : context(c), stream(s), budget(std::move(b)) {
    driver(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING));
  }
  void mark() {
    driver(cuEventRecord(event, stream));
    recorded = true;
  }
  void wait() {
    ContextScope current(context);
    if (!completed) {
      if (recorded)
        driver(cuEventSynchronize(event));
      else
        driver(cuStreamSynchronize(stream));
      completed = true;
    }
  }
  ~Storage() {
    try {
      ContextScope current(context);
      wait();
      for (auto &pointer : allocations)
        driver(cuMemFree(pointer.pointer));
      for (auto pointer : pinned)
        driver(cuMemFreeHost(pointer));
      if (event)
        driver(cuEventDestroy(event));
    } catch (...) {
      std::abort();
    }
  }
  template <class T> T *allocate(size_t count) {
    size_t size = bytes(count, sizeof(T));
    require(size != 0, "empty terrain allocation");
    allocations.reserve(allocations.size() + 1);
    Charge charge(budget);
    if (!charge.resize(size)) throw Failure{3, "terrain persistent allocation admission exhausted"};
    CUdeviceptr pointer;
    driver(cuMemAlloc(&pointer, size));
    size_t extent = 0;
    CUdeviceptr base = 0;
    try {
      driver(cuMemGetAddressRange(&base, &extent, pointer));
      require(base == pointer, "terrain allocator returned an interior pointer");
      if (!charge.resize(extent)) throw Failure{3, "terrain allocation extent exceeds admission"};
    } catch (...) {
      if (cuMemFree(pointer) != CUDA_SUCCESS) std::abort();
      throw;
    }
    device_bytes += extent;
    allocations.push_back(Allocation{pointer, extent, std::move(charge)});
    return reinterpret_cast<T *>(pointer);
  }
  template <class T> T *upload(const T *source, size_t count) {
    require(source, "null terrain host input");
    size_t size = bytes(count, sizeof(T));
    pinned.reserve(pinned.size() + 1);
    void *host;
    driver(cuMemHostAlloc(&host, size, 0));
    pinned.push_back(host);
    pinned_bytes += size;
    std::memcpy(host, source, size);
    T *device = allocate<T>(count);
    driver(cuMemcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(device), host, size,
                             stream));
    return device;
  }
};
struct Atlas {
  Storage storage;
  double *heights = nullptr, *trees = nullptr, *metadata = nullptr;
  int tile_count = 0;
  std::vector<std::shared_ptr<Atlas>> parts;
  Atlas(CUcontext c, CUstream s, std::shared_ptr<Budget> b = {}) : storage(c, s, std::move(b)) {}
  ~Atlas() {
    try { storage.wait(); } catch (...) { std::abort(); }
  }
};
struct AtlasHandle {
  std::shared_ptr<Atlas> atlas;
};
struct Execution {
  std::shared_ptr<Atlas> atlas;
  Storage storage;
  Execution(std::shared_ptr<Atlas> a, CUstream stream)
      : atlas(a), storage(a->storage.context, stream) {}
};
unsigned blocks(size_t n, unsigned size = 256, unsigned cap = 65535) {
  return static_cast<unsigned>(std::min<size_t>(cap, (n + size - 1) / size));
}
struct TreePlan {
  std::vector<long long> rows;
  size_t size = 0;
};
TreePlan tree_plan(long long n) {
  TreePlan result;
  long long rows = n, cols = n;
  while (std::min(rows, cols) > 1) {
    if ((result.rows.size() / 3) % 2)
      rows = (rows + 1) / 2;
    else
      cols = (cols + 1) / 2;
    result.rows.insert(result.rows.end(), {rows, cols, 0});
  }
  require(result.rows.size() / 3 <= 30, "terrain exceeds thirty subdivisions");
  for (size_t level = result.rows.size() / 3; level-- > 0;) {
    result.rows[level * 3 + 2] = result.size;
    result.size += result.rows[level * 3] * result.rows[level * 3 + 1];
  }
  return result;
}
void write_tree(Storage &s, double *heights, double *tree, long long size,
                const TreePlan &plan) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(s.stream);
  auto &p = plan.rows;
  terrain_tree_base<<<blocks(p[0] * p[1]), 256, 0, stream>>>(heights, size,
                                                             size, tree + p[2]);
  runtime(cudaGetLastError());
  int levels = p.size() / 3;
  for (int level = 1; level < levels; ++level) {
    long long count = p[level * 3] * p[level * 3 + 1];
    if (count <= 256) {
      long long *device_plan = s.upload(p.data(), p.size());
      terrain_tree_tail<<<1, 256, 0, stream>>>(tree, device_plan, level,
                                               levels);
      runtime(cudaGetLastError());
      break;
    }
    terrain_tree_level<<<blocks(count), 256, 0, stream>>>(
        tree + p[(level - 1) * 3 + 2], p[(level - 1) * 3],
        p[(level - 1) * 3 + 1], level % 2, tree + p[level * 3 + 2]);
    runtime(cudaGetLastError());
  }
}
__global__ void assemble_rays(const double *rows, const double *table,
                              long long columns, long long count,
                              double *rays) {
  for (long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
       k < count; k += (long long)blockDim.x * gridDim.x) {
    const double *row = rows + (k / columns) * 12,
                 *t = table + (k % columns) * 8;
    double ux = row[3] * t[0] + row[4] * t[1] + row[5] * t[2];
    double uy = row[6] * t[0] + row[7] * t[1] + row[8] * t[2];
    double uz = row[9] * t[0] + row[10] * t[1] + row[11] * t[2];
    double vx = row[3] * t[3] + row[4] * t[4] + row[5] * t[5];
    double vy = row[6] * t[3] + row[7] * t[4] + row[8] * t[5];
    double vz = row[9] * t[3] + row[10] * t[4] + row[11] * t[5];
    double nu = t[6] / sqrt(ux * ux + uy * uy + uz * uz),
           nv = t[7] / sqrt(vx * vx + vy * vy + vz * vz);
    rays[k * 6] = row[0];
    rays[k * 6 + 1] = row[1];
    rays[k * 6 + 2] = row[2];
    rays[k * 6 + 3] = ux * nu + vx * nv;
    rays[k * 6 + 4] = uy * nu + vy * nv;
    rays[k * 6 + 5] = uz * nu + vz * nv;
  }
}
__global__ void initialize(int *active, int *pending, long long n) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (long long)blockDim.x * gridDim.x)
    active[i] = 1;
  if (!blockIdx.x && !threadIdx.x)
    *pending = 1;
}
__global__ void event_mask(long long n, const int *simple, long long *mask) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (long long)blockDim.x * gridDim.x)
    mask[i] = (i == 0 || simple[i] < 0 || simple[i] != simple[i - 1]);
}
__global__ void finish(long long n, long long offset, long long total,
                       const double *values, const int *errors,
                       const int *active, double *out,
                       unsigned long long *unresolved) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (long long)blockDim.x * gridDim.x) {
    bool failed = active[i] != 0 || errors[i] != 0;
    for (int plane = 0; plane < 3; ++plane)
      out[plane * total + offset + i] =
          failed ? double(NAN) : values[i * 3 + plane];
    if (failed)
      atomicAdd(unresolved, 1ULL);
  }
}
void output_pointer(uint64_t pointer, size_t size, CUcontext context) {
  require(pointer && pointer % 8 == 0,
          "terrain output pointer must be aligned and nonzero");
  CUcontext owner = nullptr;
  pointer_status(cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, pointer));
  require(owner == context, "terrain output belongs to another context");
  CUdeviceptr base;
  size_t extent;
  pointer_status(cuMemGetAddressRange(&base, &extent, pointer));
  require(pointer >= base && pointer - base <= extent &&
              size <= extent - (pointer - base),
          "terrain output allocation is too small");
}
} // namespace

static int build_terrain(std::shared_ptr<Budget> budget, uintptr_t context, uintptr_t stream,
                                   const CugeoTerrainTile *tiles, size_t count,
                                   void **output, char *error, size_t size) {
  if (output)
    *output = nullptr;
  return boundary(error, size, [&] {
    Range range("native physical terrain build");
    require(output && tiles && count && count <= INT32_MAX,
            "terrain requires a nonempty tile inventory");
    auto ctx = reinterpret_cast<CUcontext>(context);
    auto str = reinterpret_cast<CUstream>(stream);
    check_context(ctx, str);
    auto atlas = std::make_shared<Atlas>(ctx, str, std::move(budget));
    Storage scratch(ctx, str);
    auto &s = atlas->storage;
    std::vector<TreePlan> plans;
    std::vector<double> metadata(count * 64, 0.0);
    size_t height_size = 0, tree_size = 0;
    for (size_t i = 0; i < count; ++i) {
      auto &t = tiles[i];
      require(t.size == 1201 || t.size == 3601, "unsupported HGT extent");
      require(t.geoid_height >= 2 && t.geoid_width >= 2,
              "invalid geoid window");
      auto plan = tree_plan(t.size);
      double *m = metadata.data() + i * 64;
      double step = 1.0 / double(t.size - 1);
      m[0] = m[1] = t.size;
      m[2] = double(t.south) * RAD;
      m[3] = double(t.west) * RAD;
      m[4] = step * RAD;
      m[5] = step * RAD;
      m[8] = height_size;
      m[9] = tree_size;
      m[10] = plan.rows.size() / 3;
      m[11] = t.west;
      m[12] = t.south;
      for (size_t j = 0; j < plan.rows.size() / 3; ++j)
        m[13 + j] = plan.rows[(plan.rows.size() / 3 - 1 - j) * 3 + 2];
      size_t nodes = bytes(t.size, t.size);
      if (nodes > SIZE_MAX - height_size || plan.size > SIZE_MAX - tree_size)
        throw Failure{3, "terrain allocation extent overflow"};
      height_size += nodes;
      tree_size += plan.size;
      plans.push_back(std::move(plan));
    }
    require(height_size <= 9007199254740992ULL &&
                tree_size <= 9007199254740992ULL,
            "terrain packed offsets exceed exact metadata");
    atlas->heights = s.allocate<double>(height_size);
    atlas->trees = s.allocate<double>(tree_size);
    atlas->metadata = s.upload(metadata.data(), metadata.size());
    atlas->tile_count = count;
    auto cuda_stream = reinterpret_cast<cudaStream_t>(str);
    for (size_t i = 0; i < count; ++i) {
      auto &t = tiles[i];
      size_t n = t.size * t.size;
      double *raw = scratch.upload(t.raw, n),
             *geoid = scratch.upload(t.geoid, t.geoid_height * t.geoid_width);
      auto *rows =
          scratch.upload(reinterpret_cast<const long long *>(t.rows), t.size);
      auto *cols =
          scratch.upload(reinterpret_cast<const long long *>(t.cols), t.size);
      double *wr = scratch.upload(t.wr, t.size), *wc = scratch.upload(t.wc, t.size),
             *lifted = scratch.allocate<double>(n);
      terrain_lift<<<blocks(n), 256, 0, cuda_stream>>>(raw, geoid, rows, cols,
                                                       wr, wc, t.size, t.size,
                                                       t.geoid_width, lifted);
      runtime(cudaGetLastError());
      unsigned count_blocks = blocks(n, 256, 4096);
      Bounds *partial = scratch.allocate<Bounds>(count_blocks);
      double *packed = atlas->heights + size_t(metadata[i * 64 + 8]);
      terrain_pack_bounds<<<count_blocks, 256, 0, cuda_stream>>>(
          reinterpret_cast<const char *>(lifted + (t.size - 1) * t.size),
          t.size, t.size, -t.size * 8, 8, packed, partial);
      runtime(cudaGetLastError());
      terrain_bounds_metadata<<<1, 256, 0, cuda_stream>>>(
          partial, count_blocks, atlas->metadata + i * 64, 1);
      runtime(cudaGetLastError());
      write_tree(scratch, packed, atlas->trees + size_t(metadata[i * 64 + 9]), t.size,
                 plans[i]);
    }
    scratch.mark();
    scratch.wait();
    s.mark();
    *output = new AtlasHandle{std::move(atlas)};
  });
}
extern "C" int cugeo_terrain_build(uintptr_t context, uintptr_t stream,
    const CugeoTerrainTile *tiles, size_t count, void **output, char *error, size_t size) {
  return build_terrain({}, context, stream, tiles, count, output, error, size);
}
extern "C" int cugeo_terrain_budget_create(uintptr_t context, size_t capacity,
    void **output, char *error, size_t size) {
  if (output) *output = nullptr;
  return boundary(error, size, [&] {
    require(output && context, "terrain budget needs context and output");
    *output = new BudgetHandle{reinterpret_cast<CUcontext>(context), std::make_shared<Budget>(capacity)};
  });
}
extern "C" int cugeo_terrain_budget_close(void *owner, char *error, size_t size) {
  return boundary(error, size, [&] { delete static_cast<BudgetHandle *>(owner); });
}
extern "C" int cugeo_terrain_budget_info(void *owner, size_t *output, char *error, size_t size) {
  return boundary(error, size, [&] {
    require(owner && output, "null terrain budget info");
    static_cast<BudgetHandle *>(owner)->budget->info(output);
  });
}
extern "C" int cugeo_terrain_build_retained(void *owner, uintptr_t context, uintptr_t stream,
    const CugeoTerrainTile *tiles, size_t count, void **output, char *error, size_t size) {
  if (output) *output = nullptr;
  if (!owner || static_cast<BudgetHandle *>(owner)->context != reinterpret_cast<CUcontext>(context))
    return boundary(error, size, [&] { throw Failure{1, "terrain budget context mismatch"}; });
  return build_terrain(static_cast<BudgetHandle *>(owner)->budget, context, stream, tiles, count, output, error, size);
}
extern "C" int cugeo_terrain_atlas_bytes(void *owner, size_t *output, char *error, size_t size) {
  return boundary(error, size, [&] {
    require(owner && output, "null terrain atlas bytes");
    auto &s = static_cast<AtlasHandle *>(owner)->atlas->storage;
    output[0] = s.device_bytes; output[1] = s.pinned_bytes;
  });
}
extern "C" int cugeo_terrain_tile_leases(void *owner, size_t *output, char *error, size_t size) {
  if (output) *output = 0;
  return boundary(error, size, [&] {
    require(owner && output, "null terrain tile lease query");
    auto &tile = static_cast<AtlasHandle *>(owner)->atlas;
    require(tile->tile_count == 1 && tile->trees, "lease query requires immutable tile");
    *output = cugeo_terrain_resources::external_leases(tile);
  });
}
extern "C" int cugeo_terrain_assemble(uintptr_t context, uintptr_t stream,
    void *const *tiles, size_t count, void **output, char *error, size_t size) {
  if (output) *output = nullptr;
  return boundary(error, size, [&] {
    require(output && tiles && count && count <= INT32_MAX, "empty shared terrain atlas");
    auto ctx = reinterpret_cast<CUcontext>(context);
    auto str = reinterpret_cast<CUstream>(stream);
    check_context(ctx, str);
    auto atlas = std::make_shared<Atlas>(ctx, str);
    std::vector<TerrainTilePointers> pointers;
    atlas->metadata = atlas->storage.allocate<double>(bytes(count, 64));
    for (size_t i = 0; i < count; ++i) {
      require(tiles[i], "null immutable terrain tile");
      auto tile = static_cast<AtlasHandle *>(tiles[i])->atlas;
      require(tile->tile_count == 1 && tile->trees && tile->storage.context == ctx, "terrain tile context or extent mismatch");
      driver(cuStreamWaitEvent(str, tile->storage.event, 0));
      driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(atlas->metadata + i*64),
          reinterpret_cast<CUdeviceptr>(tile->metadata), 64*sizeof(double), str));
      pointers.push_back({tile->heights, tile->trees});
      atlas->parts.push_back(std::move(tile));
    }
    atlas->heights = reinterpret_cast<double *>(atlas->storage.upload(pointers.data(), pointers.size()));
    atlas->trees = nullptr;
    atlas->tile_count = count;
    atlas->storage.mark();
    *output = new AtlasHandle{std::move(atlas)};
  });
}
extern "C" int cugeo_terrain_compute(void *handle, uintptr_t stream,
                                     const double *rows, size_t row_count,
                                     const double *raw, size_t raw_count,
                                     const double *pixels, size_t columns,
                                     size_t max_samples, uint64_t output,
                                     uint64_t unresolved, void **execution,
                                     char *error, size_t error_size) {
  if (execution)
    *execution = nullptr;
  return boundary(error, error_size, [&] {
    Range range("native physical ray intersection");
    require(handle && execution && rows && raw && pixels && row_count &&
                columns && raw_count >= 2 && max_samples,
            "invalid terrain ray dimensions");
    auto atlas = static_cast<AtlasHandle *>(handle)->atlas;
    auto str = reinterpret_cast<CUstream>(stream);
    check_context(atlas->storage.context, str);
    size_t total = bytes(row_count, columns);
    require(total <= INT64_MAX / 24,
            "terrain ray extent exceeds signed indices");
    size_t out_bytes = bytes(total, 24);
    output_pointer(output, out_bytes, atlas->storage.context);
    output_pointer(unresolved, 8, atlas->storage.context);
    require(unresolved >= output + out_bytes || output >= unresolved + 8,
            "terrain outputs overlap");
    std::vector<double> table(bytes(columns, 8));
    for (size_t c = 0; c < columns; ++c) {
      require(std::isfinite(pixels[c]), "nonfinite sensor pixel");
      double first =
          std::max(0.0, std::min(double(raw_count - 2), std::floor(pixels[c])));
      size_t at = size_t(first);
      for (int j = 0; j < 6; ++j) {
        double v = raw[(at + j / 3) * 3 + j % 3];
        require(std::isfinite(v), "nonfinite raw direction");
        table[c * 8 + j] = v;
      }
      table[c * 8 + 6] = (first + 1) - pixels[c];
      table[c * 8 + 7] = pixels[c] - first;
    }
    for (size_t i = 0; i < row_count * 12; ++i)
      require(std::isfinite(rows[i]), "nonfinite row geometry");
    auto work = std::make_unique<Execution>(atlas, str);
    auto &s = work->storage;
    driver(cuStreamWaitEvent(str, atlas->storage.event, 0));
    auto cuda_stream = reinterpret_cast<cudaStream_t>(str);
    double *device_rows = s.upload(rows, bytes(row_count, 12)),
           *device_table = s.upload(table.data(), table.size());
    size_t chunk = std::max<size_t>(
        1, std::min<size_t>(65536, max_samples / 32) / columns);
    size_t capacity = bytes(std::min(row_count, chunk), columns);
    double *rays = s.allocate<double>(bytes(capacity, 6)),
           *values = s.allocate<double>(bytes(capacity, 3)),
           *traces = s.allocate<double>(bytes(capacity, 96));
    int *errors = s.allocate<int>(capacity),
        *seeds = s.allocate<int>(bytes(capacity, 12)),
        *counts = s.allocate<int>(capacity),
        *active = s.allocate<int>(capacity), *pending = s.allocate<int>(1),
        *simple = s.allocate<int>(capacity), *cache = s.allocate<int>(12),
        *initial = s.allocate<int>(12);
    long long *events = s.allocate<long long>(capacity),
              *event_count = s.allocate<long long>(1),
              *mask = s.allocate<long long>(capacity),
              *prefix = s.allocate<long long>(capacity);
    size_t scan_bytes = 0;
    if (capacity > 256)
      runtime(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, mask, prefix,
                                            capacity, cuda_stream));
    char *scan = scan_bytes ? s.allocate<char>(scan_bytes) : nullptr;
    driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(cache), 255, 48, str));
    driver(cuMemsetD8Async(unresolved, 0, 8, str));
    for (size_t start = 0; start < row_count; start += chunk) {
      size_t n = std::min(chunk, row_count - start) * columns;
      assemble_rays<<<blocks(n), 256, 0, cuda_stream>>>(
          device_rows + start * 12, device_table, columns, n, rays);
      runtime(cudaGetLastError());
      driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(errors), 0, n * 4,
                             str));
      driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(seeds), 255, n * 48,
                             str));
      driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(counts), 0, n * 4,
                             str));
      driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(simple), 255, n * 4,
                             str));
      initialize<<<blocks(n), 256, 0, cuda_stream>>>(active, pending, n);
      runtime(cudaGetLastError());
      driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(initial),
                               reinterpret_cast<CUdeviceptr>(cache), 48, str));
      for (int pass = 0; pass < 8; ++pass) {
        locate<<<blocks(n, 64), 64, 0, cuda_stream>>>(
            atlas->heights, atlas->trees, atlas->metadata, atlas->tile_count,
            rays, n, values, errors, seeds, traces, counts, active);
        runtime(cudaGetLastError());
        classify<<<blocks(n, 64), 64, 0, cuda_stream>>>(
            atlas->heights, atlas->trees, atlas->metadata, atlas->tile_count, n,
            traces, counts, simple, active, pending);
        runtime(cudaGetLastError());
        const long long *count = event_count;
        if (n <= 256) {
          terrain_pack_events<<<1, 256, 0, cuda_stream>>>(n, simple, events,
                                                          event_count);
          runtime(cudaGetLastError());
        } else {
          event_mask<<<blocks(n), 256, 0, cuda_stream>>>(n, simple, mask);
          runtime(cudaGetLastError());
          runtime(cub::DeviceScan::InclusiveSum(scan, scan_bytes, mask, prefix,
                                                n, cuda_stream));
          pack_events<<<blocks(n, 64), 64, 0, cuda_stream>>>(n, simple, prefix,
                                                             events);
          runtime(cudaGetLastError());
          count = prefix + n - 1;
        }
        replay<<<1, 1, 0, cuda_stream>>>(
            atlas->heights, atlas->trees, atlas->metadata, atlas->tile_count,
            count, events, simple, traces, counts, seeds, active, initial,
            cache, pending);
        runtime(cudaGetLastError());
      }
      finish<<<blocks(n), 256, 0, cuda_stream>>>(
          n, start * columns, total, values, errors, active,
          reinterpret_cast<double *>(output),
          reinterpret_cast<unsigned long long *>(unresolved));
      runtime(cudaGetLastError());
    }
    s.mark();
    *execution = work.release();
  });
}
extern "C" int cugeo_terrain_query(void *handle, int *ready, char *error,
                                   size_t size) {
  if (ready)
    *ready = 0;
  return boundary(error, size, [&] {
    require(handle && ready, "null terrain execution");
    auto &s = static_cast<Execution *>(handle)->storage;
    ContextScope current(s.context);
    CUresult status = cuEventQuery(s.event);
    if (status == CUDA_ERROR_NOT_READY)
      return;
    driver(status);
    s.completed = true;
    *ready = 1;
  });
}
extern "C" int cugeo_terrain_wait(void *handle, char *error, size_t size) {
  return boundary(error, size, [&] {
    require(handle, "null terrain execution");
    static_cast<Execution *>(handle)->storage.wait();
  });
}
extern "C" int cugeo_terrain_execution_close(void *handle, char *error,
                                             size_t size) {
  return boundary(error, size, [&] {
    require(handle, "null terrain execution");
    auto *work = static_cast<Execution *>(handle);
    work->storage.wait();
    delete work;
  });
}
extern "C" int cugeo_terrain_close(void *handle, char *error, size_t size) {
  return boundary(error, size, [&] {
    require(handle, "null terrain atlas");
    auto *atlas = static_cast<AtlasHandle *>(handle);
    atlas->atlas->storage.wait();
    delete atlas;
  });
}
