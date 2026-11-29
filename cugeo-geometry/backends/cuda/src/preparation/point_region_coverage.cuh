// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../geometry/edge_block_size.h"
#include "../geometry/point_region.cuh"
#include "../geometry/point_region_coverage.cuh"
#include "../geometry/profile_bounds.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cstdint>

// Build of the prepared interior/exterior coverage grids
// (geometry/point_region_coverage.cuh).
//
//   1. shape: every polygonal row that is not imaged (Points take the
//      region rule there) gets about cells_per_vertex cells per vertex,
//      split to square-ish cells over its outward fp32 envelope.
//      The resolution is a continuous function of the row's size; a row
//      whose grid certifies no cell is simply not consulted later.
//   2. mark: every edge clears (to Unknown) each cell it passes within
//      kCoverageMargin of, by a conservative per-row slab clip in t space.
//      Rows with a vertex above the tame magnitude are ineligible.
//   3. classify: each maximal run of unmarked cells in a grid row is one
//      edge-free, connected set, so every Point in it has one location. One
//      sample per run is located by the same exact state machine as
//      geometry::step (with only the proven no-op Y/west/part skips).
//   4. finalize: rows that are ineligible or certify nothing publish an
//      empty grid.
namespace cugeo_geometry_cuda::preparation::point_region_coverage {
using geometry::Box;
using geometry::CoverageGrid;
using geometry::EdgeBounds;
using geometry::RegionView;

constexpr uint32_t kIneligible = 1;
constexpr uint32_t kCoverageCellsPerWordLocal = geometry::kCoverageCellsPerWord;
constexpr uint32_t kCertified = 2;
// Padding (cells) of every marked interval: the margin plus 2^-5 for the
// binary32 endpoint rounding (2^-8) and interval arithmetic.
constexpr float kMarkPad = float(geometry::kCoverageMargin) + 0x1p-5f;
// Largest vertex magnitude of an eligible row: every vertex then lies inside
// the row's finite binary32 envelope, so its t coordinates lie in [0, g] and
// mark_edge's error bounds hold.
constexpr double kTameMaximum = 0x1p100;

struct Shape {
    uint32_t gx, gy;
    float sx, sy;
};

__device__ __forceinline__ Shape shape(const RegionView& z, const Box* bounds,
                                       uint64_t row, double cells_per_vertex) {
    Shape s{0, 0, 0.f, 0.f};
    if (z.states[row] != 2 || (z.families[row] != 3 && z.families[row] != 6) ||
        z.imaged(row) || z.row_parts[row] == z.row_parts[row + 1])
        return s;
    const auto first = z.ring_coordinates[z.part_rings[z.row_parts[row]]];
    const auto last = z.ring_coordinates[z.part_rings[z.row_parts[row + 1]]];
    const Box b = bounds[row];
    const double w = double(b.xmax) - double(b.xmin);
    const double h = double(b.ymax) - double(b.ymin);
    if (!(w > 0.) || !(h > 0.)) return s;
    // gx * gy <= max(1, cells), so words_bound() covers every row.
    const double cells = double(last - first) * cells_per_vertex;
    const double side = double(geometry::kCoverageMaximumSide);
    const double gx =
        fmin(fmax(rint(sqrt(cells * w / h)), 1.), fmin(fmax(floor(cells), 1.), side));
    const double gy = fmin(fmax(floor(cells / gx), 1.), side);
    const float sx = float(gx / w), sy = float(gy / h);
    if (!(sx > 0.f) || !(sy > 0.f) || !isfinite(sx) || !isfinite(sy)) return s;
    return {uint32_t(gx), uint32_t(gy), sx, sy};
}

// Upper bound of the words of all rows: each row has at most
// max(1, vertices * cells_per_vertex) cells, i.e. fewer than that / 16 + 1
// words (plus one for the rounding of the product).
inline uint64_t words_bound(uint64_t vertices, uint64_t rows,
                            double cells_per_vertex) {
    if (!(cells_per_vertex > 0.)) return 0;
    return uint64_t(ceil(double(vertices) * cells_per_vertex /
                         geometry::kCoverageCellsPerWord)) +
           rows + 1;
}

// Grid rows classified by one warp, bottom-up, in one band: a whole grid of
// at most kWholeBandRows rows (one sampled bottom row), else bands of
// kBandRows so that large grids spread over many warps.
constexpr uint64_t kBandRows = 16;
constexpr uint64_t kWholeBandRows = 64;
__host__ __device__ inline uint64_t band_rows(uint64_t gy) {
    return gy <= kWholeBandRows ? kWholeBandRows : kBandRows;
}
// Consecutive vertices of one row marked by one warp.
constexpr uint64_t kMarkChunk = 1024;

// Per-row work: 32-bit cell words, classification bands and marking chunks.
struct Totals {
    uint64_t words, bands, chunks;
};
struct SumTotals {
    __device__ Totals operator()(const Totals& a, const Totals& b) const {
        return {a.words + b.words, a.bands + b.bands, a.chunks + b.chunks};
    }
};
struct ShapeTotals {
    RegionView z;
    const Box* bounds;
    double cells_per_vertex;
    __device__ Totals operator()(uint64_t row) const {
        if (row >= z.rows) return {0, 0, 0};
        const auto s = shape(z, bounds, row, cells_per_vertex);
        if (!s.gx) return {0, 0, 0};
        const auto cells = uint64_t(s.gx) * s.gy;
        const auto first = z.ring_coordinates[z.part_rings[z.row_parts[row]]];
        const auto last = z.ring_coordinates[z.part_rings[z.row_parts[row + 1]]];
        return {(cells + geometry::kCoverageCellsPerWord - 1) /
                    geometry::kCoverageCellsPerWord,
                (s.gy + band_rows(s.gy) - 1) / band_rows(s.gy),
                (last - first + kMarkChunk - 1) / kMarkChunk};
    }
};

// Exclusive sums over rows + 1 entries, so offsets[rows] holds the totals.
inline cudaError_t scan(void* scratch, size_t& bytes, ShapeTotals op,
                        uint64_t rows, Totals* offsets, cudaStream_t stream) {
    const thrust::counting_iterator<uint64_t> index(0);
    return cub::DeviceScan::ExclusiveScan(
        scratch, bytes, thrust::make_transform_iterator(index, op), offsets,
        SumTotals{}, Totals{0, 0, 0},
        static_cast<cuda::std::int64_t>(rows + 1), stream);
}

// Owning region row of global work item `item`: the last row whose
// exclusive offset (selected by `field`) is <= item.
template <class Field>
__device__ __forceinline__ uint64_t owning_row(const Totals* offsets,
                                               uint64_t rows, uint64_t item,
                                               Field field) {
    uint64_t low = 0, high = rows;
    while (high - low > 1) {
        const auto middle = low + (high - low) / 2;
        if (field(offsets[middle]) <= item) low = middle;
        else high = middle;
    }
    return low;
}

__global__ void place(RegionView z, const Box* bounds, double cells_per_vertex,
                      const Totals* offsets, CoverageGrid* grids,
                      uint32_t* flags) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         row < z.rows; row += uint64_t(gridDim.x) * blockDim.x) {
        const auto s = shape(z, bounds, row, cells_per_vertex);
        grids[row] = {s.sx, s.sy, uint32_t(offsets[row].words), uint16_t(s.gx),
                      uint16_t(s.gy)};
        flags[row] = 0;
    }
}

__device__ __forceinline__ bool tame(double v) { return fabs(v) <= kTameMaximum; }

// Calls f(word, clear) for every 32-bit word overlapping linear cell range
// [first, last], where `clear` selects the bits of those cells that are not
// set in `keep` (so Pending cells become `keep` once cleared).
template <class F>
__device__ __forceinline__ void cell_words(uint64_t first, uint64_t last,
                                           uint32_t keep, F f) {
    constexpr auto per = geometry::kCoverageCellsPerWord;
    for (auto cell = first; cell <= last;) {
        const auto word = cell / per;
        const auto end = min(last, word * per + per - 1);
        const auto low = uint32_t(cell % per), high = uint32_t(end % per);
        const uint32_t span =
            (high == per - 1 ? ~0u : (1u << (2 * (high + 1))) - 1u) &
            ~((1u << (2 * low)) - 1u);
        f(word, span & ~(keep * 0x55555555u));
        cell = end + 1;
    }
}

// Sets every cell of linear range [first, last] (Pending, or a code
// reachable by clearing bits) to `keep`. The atomic result is unused, so
// each word is one fire-and-forget reduction.
__device__ __forceinline__ void clear_cells(uint32_t* words, uint64_t first,
                                            uint64_t last, uint32_t keep) {
    cell_words(first, last, keep,
               [&](uint64_t word, uint32_t clear) { atomicAnd(words + word, ~clear); });
}

// The first two word updates of one edge are kept for warp aggregation;
// any further ones (long edges) are applied directly.
struct MarkSlots {
    uint32_t* words;
    uint64_t first_word = 0, second_word = 0;
    uint32_t first_clear = 0, second_clear = 0;
    uint32_t used = 0;
    __device__ void add(uint64_t w, uint32_t c) {
        if (used == 0) {
            first_word = w;
            first_clear = c;
            used = 1;
        } else if (used == 1) {
            second_word = w;
            second_clear = c;
            used = 2;
        } else {
            atomicAnd(words + w, ~c);
        }
    }
};

// Marks every cell of `grid` that the edge a->b passes within the margin of.
//
// t coordinates are the lookup's binary64 values (error < 2^-35 cells),
// rounded once to binary32: every endpoint moves by at most 2^-8 cells for
// t < 2^16. The per-row slab clip then runs in binary32; its x error against
// the true segment is below 2^-6 (1 + |dx/dy|) cells (endpoint moves shift x
// at a fixed y by |dx/dy| times their y error; the interpolation adds a few
// binary32 roundings of values below 2^16). Every interval is widened by
// that bound, clamped to the segment's padded x range, and then by the
// margin plus endpoint slack, so an unmarked cell keeps kCoverageMargin from
// the true edge.
__device__ __forceinline__ void mark_edge(const CoverageGrid& grid,
                                          const Box& envelope, MarkSlots& slots,
                                          double ax, double ay, double bx,
                                          double by) {
    const float fax = float(geometry::coverage_axis(ax, envelope.xmin, grid.sx));
    const float fay = float(geometry::coverage_axis(ay, envelope.ymin, grid.sy));
    const float fbx = float(geometry::coverage_axis(bx, envelope.xmin, grid.sx));
    const float fby = float(geometry::coverage_axis(by, envelope.ymin, grid.sy));
    const float xlo = fminf(fax, fbx), xhi = fmaxf(fax, fbx);
    const float ylo = fminf(fay, fby), yhi = fmaxf(fay, fby);
    const float pad = kMarkPad;
    const float gx = float(grid.gx), gy = float(grid.gy);
    if (!(xhi + pad >= 0.f) || !(xlo - pad < gx) || !(yhi + pad >= 0.f) ||
        !(ylo - pad < gy))
        return;
    const auto first_row = uint32_t(fmaxf(floorf(ylo - pad), 0.f));
    const auto last_row = uint32_t(fminf(floorf(yhi + pad), gy - 1.f));
    const float dy = fby - fay;
    const float slope = dy != 0.f ? (fbx - fax) / dy : 0.f;
    const float error = 0x1p-6f * (1.f + fabsf(slope));
    for (auto j = first_row; j <= last_row; ++j) {
        float lo = xlo, hi = xhi;
        if (dy != 0.f && first_row != last_row) {
            // The part of the edge inside this row's padded slab.
            const float s0 = fmaxf(ylo, float(j) - pad);
            const float s1 = fminf(yhi, float(j) + 1.f + pad);
            const float x0 = fax + (s0 - fay) * slope;
            const float x1 = fax + (s1 - fay) * slope;
            lo = fmaxf(xlo, fminf(x0, x1) - error);
            hi = fminf(xhi, fmaxf(x0, x1) + error);
            if (!(lo <= hi)) {
                lo = xlo;
                hi = xhi;
            }
        }
        const float left = floorf(lo - pad), right = floorf(hi + pad);
        if (right < 0.f || left > gx - 1.f) continue;
        const auto first = uint64_t(fmaxf(left, 0.f));
        const auto last = uint64_t(fminf(right, gx - 1.f));
        cell_words(uint64_t(grid.word) * geometry::kCoverageCellsPerWord +
                       uint64_t(j) * grid.gx + first,
                   uint64_t(grid.word) * geometry::kCoverageCellsPerWord +
                       uint64_t(j) * grid.gx + last,
                   geometry::kCoverageUnknown,
                   [&](uint64_t word, uint32_t clear) { slots.add(word, clear); });
    }
}

// One warp per chunk of kMarkChunk consecutive vertices of an eligible row;
// lanes take 32 consecutive edges of a ring at a time. Consecutive edges
// mostly clear the same few words, so each edge's first two word updates
// are merged across the warp (one reduction per distinct word). Loops are
// warp-uniform and collectives have all 32 lanes.
__global__ void mark(RegionView z, const Box* bounds,
                     const CoverageGrid* grids, uint32_t* words,
                     uint32_t* flags, const Totals* offsets) {
    namespace cg = cooperative_groups;
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const auto lane = warp.thread_rank();
    const auto warps = uint64_t(gridDim.x) * blockDim.x / 32;
    const auto chunks = offsets[z.rows].chunks;
    for (uint64_t chunk = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
         chunk < chunks; chunk += warps) {
        const auto row = owning_row(offsets, z.rows, chunk,
                                    [](const Totals& t) { return t.chunks; });
        const auto grid = grids[row];
        const Box envelope = bounds[row];
        const auto first_ring = z.part_rings[z.row_parts[row]];
        const auto last_ring = z.part_rings[z.row_parts[row + 1]];
        const auto begin = z.ring_coordinates[first_ring] +
                           (chunk - offsets[row].chunks) * kMarkChunk;
        const auto limit =
            min(z.ring_coordinates[last_ring], begin + kMarkChunk);
        // Ring holding vertex `begin`: the last ring starting at or before it.
        auto low = first_ring, high = last_ring;
        while (high - low > 1) {
            const auto middle = low + (high - low) / 2;
            if (z.ring_coordinates[middle] <= begin) low = middle;
            else high = middle;
        }
        bool ineligible = false;
        for (auto ring = low; ring < last_ring && z.ring_coordinates[ring] < limit;
             ++ring) {
            // Edges start at every vertex of the ring but its last.
            const auto stop = min(limit, z.ring_coordinates[ring + 1] - 1);
            for (auto first = max(begin, z.ring_coordinates[ring]); first < stop;
                 first += 32) {
                const auto e = first + lane;
                MarkSlots slots{words};
                if (e < stop) {
                    const double ax = geometry::xy(z, e, 0);
                    const double ay = geometry::xy(z, e, 1);
                    const double bx = geometry::xy(z, e + 1, 0);
                    const double by = geometry::xy(z, e + 1, 1);
                    // Closed rings: the start vertices cover every vertex.
                    ineligible |= !tame(ax) || !tame(ay);
                    mark_edge(grid, envelope, slots, ax, ay, bx, by);
                }
                const auto merge = [&](bool pending, uint64_t word,
                                       uint32_t mine) {
                    for (auto rest = warp.ballot(pending); rest;
                         rest = warp.ballot(pending)) {
                        const auto leader = __ffs(rest) - 1;
                        const auto target = warp.shfl(word, leader);
                        const bool same = pending && word == target;
                        const auto clear = cg::reduce(
                            warp, same ? mine : 0u, cg::bit_or<uint32_t>());
                        if (int(lane) == leader) atomicAnd(words + target, ~clear);
                        pending &= !same;
                    }
                };
                merge(slots.used > 0, slots.first_word, slots.first_clear);
                merge(slots.used > 1, slots.second_word, slots.second_clear);
            }
        }
        if (warp.any(ineligible) && !lane) atomicOr(flags + row, kIneligible);
    }
}

__device__ __forceinline__ bool box_reaches(const Box& b, const Box& p) {
    return geometry::present(b) && !(p.ymin > b.ymax || p.ymax < b.ymin) &&
           b.xmax >= p.xmin;
}
__device__ __forceinline__ bool range_reaches(const EdgeBounds& b,
                                              const Box& p) {
    return !(p.ymin > b.ymax || p.ymax < b.ymin) && b.xmax >= p.xmin;
}

using Warp = cooperative_groups::thread_block_tile<32>;

// Exact locations of up to 32 samples (one per lane with `sample` set) that
// share one Y, in `row`. This is the geometry::step state machine (the first
// terminal Boundary/Interior part in original order wins; a shell with zero
// winding or a hole with nonzero winding leaves the part) evaluated with the
// sole evaluator edge_step_xy, with only the no-op rejections of
// fragments/point_region_group.cuh: parts, 32-part superblocks, edge blocks
// and 1,024-edge superblocks whose outward box misses the samples' Y or lies
// wholly west of every sample. Every loop is warp-uniform and every
// collective has all 32 lanes.
__device__ int batch_locations(const Warp& warp, const RegionView& z,
                               uint64_t row, double px, double py, bool sample,
                               const Box* part_bounds,
                               const Box* part_superblocks,
                               const EdgeBounds* blocks,
                               const EdgeBounds* superblocks) {
    namespace cg = cooperative_groups;
    const auto lane = warp.thread_rank();
    const Box own = geometry::point_box(px, py);
    // Shared Y, westmost sample X: a no-op for this box is one for all.
    const Box near{cg::reduce(warp, sample ? own.xmin : INFINITY,
                              cg::less<float>()),
                   own.ymin, INFINITY, own.ymax};
    int location = geometry::Outside;
    bool live = sample;
    const auto part_end = z.row_parts[row + 1];
    auto part = z.row_parts[row];
    while (part < part_end && warp.any(live)) {
        auto group_end = part_end;
        if (part_superblocks) {
            const auto first = part / 32, superblock = first + lane;
            const bool inside = superblock * 32 < part_end;
            const auto mask = warp.ballot(
                inside && box_reaches(part_superblocks[superblock], near));
            if (!mask) {
                part = (first + 32) * 32;
                continue;
            }
            const auto offset = uint64_t(__ffs(mask) - 1);
            if (offset) {
                part = (first + offset) * 32;
                continue;
            }
            group_end = min(part_end, (first + 1) * 32);
        }
        const auto candidate = part + lane;
        bool reach = candidate < group_end &&
                     z.part_rings[candidate] != z.part_rings[candidate + 1];
        if (reach && part_bounds) reach = box_reaches(part_bounds[candidate], near);
        const auto mask = warp.ballot(reach);
        if (!mask) {
            part = group_end;
            continue;
        }
        part += uint64_t(__ffs(mask) - 1);
        const auto first_ring = z.part_rings[part];
        const auto last_ring = z.part_rings[part + 1];
        bool inside = live;
        for (auto ring = first_ring; ring < last_ring && warp.any(inside);
             ++ring) {
            const auto stop = z.ring_coordinates[ring + 1] - 1;
            auto position = z.ring_coordinates[ring];
            int64_t winding = 0;
            bool boundary = false;
            while (position < stop) {
                constexpr auto super = geometry::edge_superblock_size;
                constexpr auto block = geometry::edge_block_size;
                if (superblocks) {
                    const auto first = position / super, index = first + lane;
                    const bool inside_range = index * super < stop;
                    const auto hits = warp.ballot(
                        inside_range && range_reaches(superblocks[index], near));
                    if (!hits) {
                        position = min(stop, (first + 32) * super);
                        continue;
                    }
                    const auto offset = uint64_t(__ffs(hits) - 1);
                    if (offset) {
                        position = min(stop, (first + offset) * super);
                        continue;
                    }
                }
                const auto superblock_end = (position / super + 1) * super;
                if (blocks) {
                    const auto first = position / block, index = first + lane;
                    const bool inside_range =
                        index * block < stop && index * block < superblock_end;
                    const auto hits = warp.ballot(
                        inside_range && range_reaches(blocks[index], near));
                    if (!hits) {
                        position = min(stop, superblock_end);
                        continue;
                    }
                    const auto offset = uint64_t(__ffs(hits) - 1);
                    if (offset) {
                        position = min(stop, (first + offset) * block);
                        continue;
                    }
                }
                const auto end = min(stop, (position / block + 1) * block);
                const auto count = end - position;
                double ax = 0., ay = 0., bx = 0., by = 0.;
                if (lane < count) {
                    ax = geometry::xy(z, position + lane, 0);
                    ay = geometry::xy(z, position + lane, 1);
                    bx = geometry::xy(z, position + lane + 1, 0);
                    by = geometry::xy(z, position + lane + 1, 1);
                }
                for (auto rest = warp.ballot(inside); rest; rest &= rest - 1) {
                    const auto source = __ffs(rest) - 1;
                    const auto qx = warp.shfl(px, source);
                    int64_t turn = 0;
                    const bool on_edge =
                        lane < count &&
                        geometry::edge_step_xy(turn, ax, ay, bx, by, qx, py) ==
                            geometry::Boundary;
                    const auto sum = cg::reduce(warp, int(turn), cg::plus<int>());
                    const bool hit = warp.any(on_edge);
                    if (int(lane) == source) {
                        winding += sum;
                        boundary |= hit;
                    }
                }
                position = end;
            }
            if (inside && boundary) {
                location = geometry::Boundary;
                live = inside = false;
            }
            if (inside && (ring == first_ring ? winding == 0 : winding != 0))
                inside = false;
        }
        if (inside) {
            location = geometry::Interior;
            live = false;
        }
        ++part;
    }
    return location;
}

// One warp per band (band_rows) of grid rows of an eligible region row, its
// grid rows bottom-up. In each grid row every maximal run of Pending cells
// is one edge-free connected set. A run with a certified cell directly below
// it in the band (already final) shares that cell's location: the two closed
// cells form one edge-free rectangle. The others are located 32 at a time by
// one sample each (the center of the run's first cell, which must look that
// cell up). Cell words are read through a 32-word window held one word per
// lane; every loop is warp-uniform and every collective has all 32 lanes.
__global__ void classify(RegionView z, const Box* bounds,
                         const CoverageGrid* grids, uint32_t* words,
                         uint32_t* flags, const Totals* offsets,
                         const Box* part_bounds, const Box* part_superblocks,
                         const EdgeBounds* blocks,
                         const EdgeBounds* superblocks) {
    namespace cg = cooperative_groups;
    constexpr auto per = geometry::kCoverageCellsPerWord;
    const auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    const auto lane = warp.thread_rank();
    const auto warps = uint64_t(gridDim.x) * blockDim.x / 32;
    const auto bands = offsets[z.rows].bands;
    for (uint64_t band = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
         band < bands; band += warps) {
        const auto row = owning_row(offsets, z.rows, band,
                                    [](const Totals& t) { return t.bands; });
        const auto grid = grids[row];
        if (!grid.gx || (flags[row] & kIneligible)) continue;
        const Box envelope = bounds[row];
        auto* cells = words + uint64_t(grid.word);
        const auto zone_words = (uint64_t(grid.gx) * grid.gy + per - 1) / per;
        // Other warps update other bands' bits of shared words; relaxed
        // atomic loads read every word at the coherence point.
        struct Window {
            uint64_t first;
            uint32_t value;
        };
        const auto fetch = [&](Window& window, uint64_t word) {
            if (window.first == UINT64_MAX || word < window.first ||
                word >= window.first + 32) {
                window.first = word;
                window.value = 0;
                if (word + lane < zone_words) {
                    cuda::atomic_ref<uint32_t, cuda::thread_scope_device> slot(
                        cells[word + lane]);
                    window.value = slot.load(cuda::std::memory_order_relaxed);
                }
            }
            return warp.shfl(window.value, int(word - window.first));
        };
        const auto rows_per_band = band_rows(grid.gy);
        const auto first_row = (band - offsets[row].bands) * rows_per_band;
        const auto last_row = min(uint64_t(grid.gy), first_row + rows_per_band);
        bool certified = false;
        for (auto j = first_row; j < last_row; ++j) {
            const auto base = j * grid.gx;
            const double py = __dadd_rn(
                double(envelope.ymin), __ddiv_rn(double(j) + .5, double(grid.sy)));
            uint64_t run_begin = 0, run_end = 0;  // this lane's batch slot
            uint32_t batched = 0;
            const auto locate = [&] {
                const bool mine = lane < batched;
                double px = 0.;
                bool sample = false;
                if (mine) {
                    px = __dadd_rn(double(envelope.xmin),
                                   __ddiv_rn(double(run_begin) + .5, double(grid.sx)));
                    sample = geometry::coverage_cell(grid, envelope, px, py) ==
                             base + run_begin;
                }
                const auto location =
                    batch_locations(warp, z, row, px, py, sample, part_bounds,
                                    part_superblocks, blocks, superblocks);
                if (sample && location != geometry::Boundary) {
                    clear_cells(cells, base + run_begin, base + run_end - 1,
                                location == geometry::Interior
                                    ? geometry::kCoverageInterior
                                    : geometry::kCoverageOutside);
                    certified = true;
                }
                batched = 0;
            };
            // A run's location from below (0: none), or a sample.
            const auto finish = [&](uint64_t begin, uint64_t end, uint32_t below) {
                if (below) {
                    if (!lane) clear_cells(cells, base + begin, base + end - 1, below);
                    certified = true;
                    return;
                }
                if (lane == batched) {
                    run_begin = begin;
                    run_end = end;
                }
                if (++batched == 32) locate();
            };
            // Row j - 1 is final (warp.sync below); both windows restart.
            Window current{UINT64_MAX, 0}, lower{UINT64_MAX, 0};
            bool in_run = false;
            uint64_t start = 0;
            uint32_t below = 0;
            for (uint64_t i = 0; i < grid.gx;) {
                const auto cell = base + i;
                const auto offset = uint32_t(cell % per);
                const uint64_t rest = grid.gx - i;
                const auto available = uint32_t(rest < per - offset ? rest : per - offset);
                const uint32_t word = fetch(current, cell / per) >> (2 * offset);
                const uint32_t valid =
                    (available == 16 ? ~0u : (1u << (2 * available)) - 1u) &
                    0x55555555u;
                const uint32_t pending = word & (word >> 1) & valid;
                if (in_run) {
                    const uint32_t stops = ~pending & valid;
                    if (!below && j > first_row) {
                        // Certified cells directly below this part of the run.
                        const auto under = cell - grid.gx;
                        const auto shift = uint32_t(under % per);
                        uint32_t known_below = fetch(lower, under / per) >> (2 * shift);
                        if (shift && shift + available > per)
                            known_below |= fetch(lower, under / per + 1)
                                           << (2 * (per - shift));
                        const uint32_t segment =
                            stops ? ((1u << (__ffs(stops) - 1)) - 1u) & valid : valid;
                        const uint32_t known =
                            (known_below ^ (known_below >> 1)) & segment;
                        if (known)
                            below = (known_below >> uint32_t(__ffs(known) - 1)) & 3u;
                    }
                    if (!stops) {
                        i += available;
                        continue;
                    }
                    i += uint32_t(__ffs(stops) - 1) / 2;
                    finish(start, i, below);
                    in_run = false;
                } else {
                    if (!pending) {
                        i += available;
                        continue;
                    }
                    i += uint32_t(__ffs(pending) - 1) / 2;
                    start = i;
                    below = 0;
                    in_run = true;
                }
            }
            if (in_run) finish(start, grid.gx, below);
            if (batched) locate();
            // Row j is final (and visible to every lane) before row j + 1.
            warp.sync();
        }
        if (warp.any(certified) && !lane) atomicOr(flags + row, kCertified);
    }
}

__global__ void finalize(uint64_t rows, CoverageGrid* grids,
                         const uint32_t* flags, unsigned long long* published) {
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         row < rows; row += uint64_t(gridDim.x) * blockDim.x) {
        if (!grids[row].gx) continue;
        if ((flags[row] & kIneligible) || !(flags[row] & kCertified))
            grids[row] = {0.f, 0.f, 0, 0, 0};
        else
            atomicAdd(published, 1ull);
    }
}
}  // namespace cugeo_geometry_cuda::preparation::point_region_coverage
