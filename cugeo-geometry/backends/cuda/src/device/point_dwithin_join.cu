// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the keyless Point x Point ST_DWithin join kernels (see
// point_dwithin_join.h). Does not own: admission, allocation or paging state.
#include "point_dwithin_join.h"

#include "../geometry/proximity.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

constexpr unsigned kThreads = 128;
constexpr unsigned kPartialThreads = 256;
constexpr uint64_t kInactive = UINT64_MAX;

unsigned blocks(uint64_t n) {
    const auto b = (n + kThreads - 1) / kThreads;
    return unsigned(b > 65535 ? 65535 : (b ? b : 1));
}

uint64_t align256(uint64_t value) { return (value + 255) / 256 * 256; }

// The cell coordinate of one finite coordinate, offset into [1, 2^32 - 2]
// (clamped monotonically, so neighbours stay neighbours: grid Points are
// within [-2^30 - 1, 2^30] by the cell size choice; a far probe Point clamps
// to a border cell with no grid Point within one cell of it).
__device__ __forceinline__ uint64_t cell_of(double value, double cell) {
    double u = floor(__ddiv_rn(value, cell));
    u = fmin(fmax(u + 2147483648.0, 1.0), 4294967294.0);
    return static_cast<uint64_t>(u);
}

__device__ __forceinline__ bool finite_point(double x, double y) {
    return isfinite(x) && isfinite(y);
}

// A grid candidate: nonempty, and finite unless every nonempty Point matches.
__device__ __forceinline__ bool candidate(uint8_t state, double x, double y, uint32_t mode) {
    if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY || mode == CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_NONE) return false;
    return mode == CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_ALL || finite_point(x, y);
}

__device__ __forceinline__ uint64_t lower_bound(const uint64_t* keys, uint64_t n, uint64_t key) {
    uint64_t lo = 0, hi = n;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (keys[mid] < key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint64_t upper_bound(const uint64_t* keys, uint64_t n, uint64_t key) {
    uint64_t lo = 0, hi = n;
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (keys[mid] <= key) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// A probe's candidates: up to three runs of the sorted grid (the 3x3 cell
// neighbourhood; each column of three cells is one key run), concatenated in
// column order. Candidate positions index that concatenation.
struct Ranges {
    uint64_t begin[3];
    uint64_t end[3];
    __device__ uint64_t total() const {
        return (end[0] - begin[0]) + (end[1] - begin[1]) + (end[2] - begin[2]);
    }
    // The grid position of candidate `q` (< total()).
    __device__ uint64_t at(uint64_t q) const {
        for (int r = 0; r < 3; ++r) {
            const auto length = end[r] - begin[r];
            if (q < length) return begin[r] + q;
            q -= length;
        }
        return begin[0];
    }
};

__device__ Ranges ranges_of(const cugeo_geometry_cuda_point_grid_view& grid, double x, double y) {
    Ranges r{};
    if (grid.mode == CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_ALL) {
        r.end[0] = grid.active;
        return r;
    }
    if (grid.mode != CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_CELLS || !grid.active) return r;
    const auto cx = cell_of(x, grid.cell);
    const auto cy = cell_of(y, grid.cell);
    for (int d = 0; d < 3; ++d) {
        const auto column = (cx + d - 1) << 32;
        r.begin[d] = lower_bound(grid.keys, grid.active, column | (cy - 1));
        r.end[d] = upper_bound(grid.keys, grid.active, column | (cy + 1));
        if (r.end[d] < r.begin[d]) r.end[d] = r.begin[d];
    }
    return r;
}

// The exact predicate: the Point/Point accumulator against the radius
// (cugeo_geometry_cuda_evaluate_dwithin_pairs' arithmetic).
__device__ __forceinline__ bool matches(const cugeo_geometry_cuda_point_grid_view& grid, uint64_t position,
                                        double x, double y) {
    if (grid.mode == CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_ALL) return true;
    double best = cugeo_geometry_cuda::proximity::initial_distance;
    cugeo_geometry_cuda::proximity::point_metric(best, grid.xy[2 * position], grid.xy[2 * position + 1], x, y);
    return grid.radius >= best;
}

__global__ void scan_window(cugeo_geometry_cuda_rt_points points, uint64_t first, uint64_t n, bool coordinates,
                            cugeo_geometry_cuda_point_grid_scan *out) {
    uint64_t span = 0, nonnull = 0, nonempty = 0, finite = 0;
    uint32_t srid_min=UINT32_MAX,srid_max=0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = first + i;
        const auto state = points.states[points.operand_rows.slot(row)];
        if (state == CUGEO_GEOMETRY_CUDA_NULL) continue;
        ++nonnull;
        const auto label=points.row_srid ? points.row_srid[points.operand_rows.slot(row)] : points.identity.srid;
        const auto key=uint32_t(label)^0x80000000u;
        srid_min=min(srid_min,key);srid_max=max(srid_max,key);
        if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        ++nonempty;
        if (!coordinates)
            continue;
        const double x = points.coordinates[4 * points.operand_rows.slot(row)], y = points.coordinates[4 * points.operand_rows.slot(row) + 1];
        if (!finite_point(x, y)) continue;
        ++finite;
        const double m = fmax(fabs(x), fabs(y));
        const auto bits = static_cast<uint64_t>(__double_as_longlong(m));
        span = bits > span ? bits : span;
    }
    if (span) atomicMax(reinterpret_cast<unsigned long long*>(&out->span_bits), span);
    if (nonnull) atomicAdd(reinterpret_cast<unsigned long long*>(&out->nonnull), nonnull);
    if (nonnull) { atomicMin(&out->srid_min_key,srid_min);atomicMax(&out->srid_max_key,srid_max); }
    if (nonempty) atomicAdd(reinterpret_cast<unsigned long long*>(&out->nonempty), nonempty);
    if (finite) atomicAdd(reinterpret_cast<unsigned long long*>(&out->finite), finite);
}

__global__ void grid_keys(cugeo_geometry_cuda_rt_points points, uint64_t first, uint64_t n, uint32_t mode,
                          double cell, uint64_t* keys, uint64_t* rows) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = first + i;
        const double x = points.coordinates[4 * points.operand_rows.slot(row)], y = points.coordinates[4 * points.operand_rows.slot(row) + 1];
        uint64_t key = kInactive;
        if (candidate(points.states[points.operand_rows.slot(row)], x, y, mode)) {
            key = mode == CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_ALL
                      ? 0
                      : (cell_of(x, cell) << 32) | cell_of(y, cell);
        }
        keys[i] = key;
        rows[i] = row;
    }
}

__global__ void grid_publish(cugeo_geometry_cuda_rt_points points, uint64_t active, const uint64_t* sorted_keys,
                             const uint64_t* sorted_rows, uint64_t* keys, uint64_t* rows,
                             double* xy) {
    for (uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < active;
         j += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = sorted_rows[j];
        keys[j] = sorted_keys[j];
        rows[j] = row;
        xy[2 * j] = points.coordinates[4 * points.operand_rows.slot(row)];
        xy[2 * j + 1] = points.coordinates[4 * points.operand_rows.slot(row) + 1];
    }
}

// Exact match count of each probe (the first from candidate `skip`), and one
// trailing zero so the in-place exclusive scan yields the tile total.
__global__ void probe_counts(cugeo_geometry_cuda_point_grid_view grid, cugeo_geometry_cuda_rt_points probe, uint64_t first,
                             uint64_t n, uint64_t skip, uint64_t* counts,
                             cugeo_geometry_cuda_point_dwithin_control* control) {
    uint64_t evaluated = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i <= n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t count = 0;
        if (i < n) {
            const auto row = first + i;
            const double x = probe.coordinates[4 * probe.operand_rows.slot(row)], y = probe.coordinates[4 * probe.operand_rows.slot(row) + 1];
            if (candidate(probe.states[probe.operand_rows.slot(row)], x, y, grid.mode)) {
                const auto r = ranges_of(grid, x, y);
                const auto total = r.total();
                if (grid.mode == CUGEO_GEOMETRY_CUDA_POINT_GRID_MODE_ALL) {
                    count = total > (i ? 0 : skip) ? total - (i ? 0 : skip) : 0;
                } else {
                    for (uint64_t q = i ? 0 : skip; q < total; ++q) {
                        count += matches(grid, r.at(q), x, y);
                        ++evaluated;
                    }
                }
            }
        }
        counts[i] = count;
    }
    if (evaluated)
        atomicAdd(reinterpret_cast<unsigned long long*>(&control->candidates), evaluated);
}

// The largest k with offsets[k] <= room: probes [0, k) fit.
__global__ void fit_prefix(const uint64_t* offsets, uint64_t n, uint64_t room,
                           cugeo_geometry_cuda_point_dwithin_control* control) {
    uint64_t lo = 0, hi = n;
    while (lo < hi) {
        const auto mid = lo + (hi - lo + 1) / 2;
        if (offsets[mid] <= room) lo = mid; else hi = mid - 1;
    }
    control->fit = lo;
    control->fit_pairs = offsets[lo];
}

__global__ void probe_emit(cugeo_geometry_cuda_point_grid_view grid, cugeo_geometry_cuda_rt_points probe, uint64_t first,
                           uint64_t n, uint64_t skip, const uint64_t* offsets,
                           uint64_t* grid_out, uint64_t* probe_out) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = first + i;
        const double x = probe.coordinates[4 * probe.operand_rows.slot(row)], y = probe.coordinates[4 * probe.operand_rows.slot(row) + 1];
        if (!candidate(probe.states[probe.operand_rows.slot(row)], x, y, grid.mode)) continue;
        const auto r = ranges_of(grid, x, y);
        const auto total = r.total();
        auto out = offsets[i];
        const auto end = offsets[i + 1];
        for (uint64_t q = i ? 0 : skip; q < total && out < end; ++q) {
            const auto position = r.at(q);
            if (!matches(grid, position, x, y)) continue;
            grid_out[out] = grid.rows[position];
            probe_out[out] = row;
            ++out;
        }
    }
}

// One block: the first `room` matches of probe `row` from candidate `skip`,
// in candidate order.
__global__ void __launch_bounds__(kPartialThreads)
probe_emit_partial(cugeo_geometry_cuda_point_grid_view grid, cugeo_geometry_cuda_rt_points probe, uint64_t row, uint64_t skip,
                   uint64_t room, uint64_t* grid_out, uint64_t* probe_out,
                   cugeo_geometry_cuda_point_dwithin_control* control) {
    using Scan = cub::BlockScan<uint32_t, kPartialThreads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ uint64_t next;
    const double x = probe.coordinates[4 * probe.operand_rows.slot(row)], y = probe.coordinates[4 * probe.operand_rows.slot(row) + 1];
    const bool active = candidate(probe.states[probe.operand_rows.slot(row)], x, y, grid.mode);
    const auto r = active ? ranges_of(grid, x, y) : Ranges{};
    const auto total = r.total();
    if (threadIdx.x == 0) next = total;
    uint64_t written = 0, evaluated = 0;
    for (uint64_t base = skip; base < total && written < room; base += kPartialThreads) {
        const auto q = base + threadIdx.x;
        uint32_t flag = 0;
        uint64_t position = 0;
        if (q < total) {
            position = r.at(q);
            flag = matches(grid, position, x, y);
            ++evaluated;
        }
        uint32_t rank = 0, block_total = 0;
        __syncthreads();  // `scan` reuse across iterations
        Scan(scan).ExclusiveSum(flag, rank, block_total);
        if (flag && written + rank < room) {
            grid_out[written + rank] = grid.rows[position];
            probe_out[written + rank] = row;
            if (written + rank + 1 == room) next = q + 1;
        }
        written += block_total;
    }
    __syncthreads();
    if (evaluated)
        atomicAdd(reinterpret_cast<unsigned long long*>(&control->candidates), evaluated);
    if (threadIdx.x == 0) {
        control->partial_pairs = written < room ? written : room;
        control->partial_next = next;
        control->partial_total = total;
    }
}

bool points_present(const cugeo_geometry_cuda_rt_points& points) {
    return !points.rows || (points.coordinates && points.states);
}

bool window(const cugeo_geometry_cuda_rt_points &points, uint64_t first, uint64_t n, bool coordinates = true) {
    return (!points.rows || (points.states && (!coordinates || points.coordinates))) &&
           first <= points.rows && n <= points.rows - first;
}

uint64_t scan_temp_bytes(uint64_t items) {
    size_t bytes = 0;
    if (cub::DeviceScan::ExclusiveSum(nullptr, bytes, static_cast<uint64_t*>(nullptr),
                                      static_cast<uint64_t*>(nullptr),
                                      static_cast<int64_t>(items)) != cudaSuccess)
        return UINT64_MAX;
    return bytes;
}

}  // namespace

extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_ready() {
    for (const void* kernel :
         {reinterpret_cast<const void*>(scan_window), reinterpret_cast<const void*>(grid_keys),
          reinterpret_cast<const void*>(grid_publish),
          reinterpret_cast<const void*>(probe_counts),
          reinterpret_cast<const void*>(fit_prefix), reinterpret_cast<const void*>(probe_emit),
          reinterpret_cast<const void*>(probe_emit_partial)}) {
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess) return int(status);
    }
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_grid_scan(const cugeo_geometry_cuda_rt_points *points, uint64_t first, uint64_t n,
                                         bool coordinates, cugeo_geometry_cuda_point_grid_scan *out, void *stream) {
    if (!points || !out || !window(*points, first, n, coordinates))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    auto status = cudaMemsetAsync(out, 0, sizeof(*out), s);
    if (!status) status=cudaMemsetAsync(&out->srid_min_key,0xff,sizeof(out->srid_min_key),s);
    if (status || !n) return status;
    scan_window<<<blocks(n), kThreads, 0, s>>>(*points, first, n, coordinates, out);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_grid_sort_bytes(uint64_t n, uint64_t* bytes) {
    if (!bytes || n > (UINT64_MAX >> 6)) return cudaErrorInvalidValue;
    size_t temp = 0;
    cub::DoubleBuffer<uint64_t> keys(nullptr, nullptr), rows(nullptr, nullptr);
    const auto status = cub::DeviceRadixSort::SortPairs(nullptr, temp, keys, rows,
                                                        static_cast<int64_t>(n));
    if (status != cudaSuccess) return int(status);
    *bytes = 4 * align256(8 * n) + align256(temp);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_grid_build(const cugeo_geometry_cuda_rt_points* points, uint64_t first, uint64_t n,
                                          uint32_t mode, double cell, uint64_t active,
                                          void* scratch, uint64_t scratch_bytes,
                                          uint64_t* keys, uint64_t* rows, double* xy,
                                          void* stream) {
    uint64_t needed = 0;
    if (!points || !window(*points, first, n) || active > n ||
        cugeo_geometry_cuda_cpp_point_grid_sort_bytes(n, &needed) || needed > scratch_bytes ||
        (active && (!keys || !rows || !xy)) || (n && !scratch))
        return cudaErrorInvalidValue;
    if (!n || !active) return 0;
    const auto s = static_cast<cudaStream_t>(stream);
    auto* base = static_cast<uint8_t*>(scratch);
    const auto words = align256(8 * n);
    auto* keys_in = reinterpret_cast<uint64_t*>(base);
    auto* keys_out = reinterpret_cast<uint64_t*>(base + words);
    auto* rows_in = reinterpret_cast<uint64_t*>(base + 2 * words);
    auto* rows_out = reinterpret_cast<uint64_t*>(base + 3 * words);
    void* temp = base + 4 * words;
    size_t temp_bytes = scratch_bytes - 4 * words;
    grid_keys<<<blocks(n), kThreads, 0, s>>>(*points, first, n, mode, cell, keys_in, rows_in);
    auto status = cudaGetLastError();
    if (status) return status;
    cub::DoubleBuffer<uint64_t> key_buffer(keys_in, keys_out), row_buffer(rows_in, rows_out);
    status = cub::DeviceRadixSort::SortPairs(temp, temp_bytes, key_buffer, row_buffer,
                                             static_cast<int64_t>(n), 0, 64, s);
    if (status) return status;
    grid_publish<<<blocks(active), kThreads, 0, s>>>(*points, active, key_buffer.Current(),
                                                     row_buffer.Current(), keys, rows, xy);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_scratch_bytes(uint64_t tile_rows, uint64_t* bytes) {
    if (!bytes || !tile_rows || tile_rows > (UINT64_MAX >> 5)) return cudaErrorInvalidValue;
    const auto temp = scan_temp_bytes(tile_rows + 1);
    if (temp == UINT64_MAX) return cudaErrorInvalidValue;
    *bytes = align256(8 * (tile_rows + 1)) + align256(temp);
    return 0;
}

extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_count(const cugeo_geometry_cuda_point_grid_view* grid,
                                             const cugeo_geometry_cuda_rt_points* probe, uint64_t first,
                                             uint64_t n, uint64_t skip, uint64_t room,
                                             void* scratch, uint64_t scratch_bytes,
                                             cugeo_geometry_cuda_point_dwithin_control* control,
                                             void* stream) {
    uint64_t needed = 0;
    if (!grid || !probe || !control || !n || !window(*probe, first, n) ||
        cugeo_geometry_cuda_cpp_point_dwithin_scratch_bytes(n, &needed) || needed > scratch_bytes)
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    auto* offsets = static_cast<uint64_t*>(scratch);
    void* temp = static_cast<uint8_t*>(scratch) + align256(8 * (n + 1));
    size_t temp_bytes = scratch_bytes - align256(8 * (n + 1));
    probe_counts<<<blocks(n + 1), kThreads, 0, s>>>(*grid, *probe, first, n, skip, offsets,
                                                     control);
    auto status = cudaGetLastError();
    if (status) return status;
    status = cub::DeviceScan::ExclusiveSum(temp, temp_bytes, offsets, offsets,
                                           static_cast<int64_t>(n + 1), s);
    if (status) return status;
    fit_prefix<<<1, 1, 0, s>>>(offsets, n, room, control);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_emit(const cugeo_geometry_cuda_point_grid_view* grid,
                                            const cugeo_geometry_cuda_rt_points* probe, uint64_t first,
                                            uint64_t n, uint64_t skip, const void* scratch,
                                            uint64_t* grid_out, uint64_t* probe_out,
                                            void* stream) {
    if (!grid || !probe || !scratch || !grid_out || !probe_out || !window(*probe, first, n))
        return cudaErrorInvalidValue;
    if (!n) return 0;
    const auto s = static_cast<cudaStream_t>(stream);
    probe_emit<<<blocks(n), kThreads, 0, s>>>(*grid, *probe, first, n, skip,
                                               static_cast<const uint64_t*>(scratch), grid_out,
                                               probe_out);
    return cudaGetLastError();
}

extern "C" int cugeo_geometry_cuda_cpp_point_dwithin_emit_partial(const cugeo_geometry_cuda_point_grid_view* grid,
                                                    const cugeo_geometry_cuda_rt_points* probe, uint64_t row,
                                                    uint64_t skip, uint64_t room,
                                                    uint64_t* grid_out, uint64_t* probe_out,
                                                    cugeo_geometry_cuda_point_dwithin_control* control,
                                                    void* stream) {
    if (!grid || !probe || !control || !room || !grid_out || !probe_out ||
        !window(*probe, row, 1))
        return cudaErrorInvalidValue;
    const auto s = static_cast<cudaStream_t>(stream);
    probe_emit_partial<<<1, kPartialThreads, 0, s>>>(*grid, *probe, row, skip, room, grid_out,
                                                     probe_out, control);
    return cudaGetLastError();
}
