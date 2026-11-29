// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: SnapRounder (region_union_noder.cuh): the sequence of the
// snap-rounding passes, each row's frame (its largest |ordinate| by an
// atomic maximum over the bits of nonnegative binary64 values), the curves
// rounded to their rows' units (written in units), the snapped curves: each curve's first
// vertex's pixel centre, then for each segment the centres of the hot
// pixels it passes through after the first (region_union_pixels.cu), in
// the order it meets them; and the ring points of a snapped run taken back
// from units.
// Does not own: the hot pixels and incidences (region_union_pixels.cu), the
// exact grid arithmetic (geometry/grid_predicates.cuh) or the noding of the
// snapped curves (FloatingNoder).
#include "region_union_noder.cuh"
#include "region_union_snap.cuh"

#include "cugeo/geometry/cuda/api.h"

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

namespace pg = geometry::grid;
using segments::thread_count;
using segments::thread_index;

__device__ uint64_t magnitude_bits(double value) {
    return uint64_t(__double_as_longlong(value)) & 0x7fffffffffffffffull;
}

__global__ void extent_kernel(Lines curves, unsigned long long* max_bits) {
    for (uint64_t v = thread_index(); v < curves.points; v += thread_count()) {
        const uint64_t row = curves.row_of(curves.line_of[v]);
        if (!curves.present(row)) continue;
        const uint64_t a = magnitude_bits(curves.xy[v].x), b = magnitude_bits(curves.xy[v].y);
        atomicMax(max_bits + row, static_cast<unsigned long long>(a > b ? a : b));
    }
}

__global__ void frame_kernel(const unsigned long long* max_bits, uint64_t rows, int32_t* unit) {
    for (uint64_t r = thread_index(); r < rows; r += thread_count())
        unit[r] = pg::frame_unit(max_bits[r]);
}

__global__ void round_kernel(Lines curves, const int32_t* unit, Point* out) {
    for (uint64_t v = thread_index(); v < curves.points; v += thread_count()) {
        const uint64_t row = curves.row_of(curves.line_of[v]);
        if (!curves.present(row)) continue;
        const int u = unit[row];
        const Point p = curves.xy[v];
        out[v] = u == pg::kNoFrame ? p
                                   : Point{double(pg::to_units(p.x, u)),
                                           double(pg::to_units(p.y, u))};
    }
}

struct Place {
    uint64_t line, begin, end;
    int unit;
};
__device__ Place place_of(const Lines& curves, const int32_t* unit, uint64_t v) {
    const uint64_t line = curves.line_of[v];
    return {line, curves.line_points[line], curves.line_points[line + 1],
            unit[curves.row_of(line)]};
}

// The snapped points each vertex writes: the curve's first point, then a
// segment's hot pixels after its first (a row without a frame copies its
// points). slots has points + 1 entries, the last 0.
__global__ void slots_kernel(Lines curves, const int32_t* unit, const uint64_t* per_vertex,
                             uint64_t* slots) {
    for (uint64_t v = thread_index(); v <= curves.points; v += thread_count()) {
        if (v == curves.points) {
            slots[v] = 0;
            continue;
        }
        if (!curves.present(curves.row_of(curves.line_of[v]))) {
            slots[v] = 0;
            continue;
        }
        const Place at = place_of(curves, unit, v);
        if (at.unit == pg::kNoFrame) {
            slots[v] = 1;
            continue;
        }
        const uint64_t met = per_vertex[v + 1] - per_vertex[v];
        slots[v] = (v == at.begin ? 1 : 0) + (v + 1 < at.end && met > 1 ? met - 1 : 0);
    }
}

// A pixel's centre in units (exact: below 2^53 in magnitude).
__device__ Point centre(int64_t px, int64_t py) {
    return {double(pg::pixel_centre(px)), double(pg::pixel_centre(py))};
}

__global__ void write_kernel(Lines curves, Lines rounded, const int32_t* unit,
                             const uint64_t* per_vertex, const Incidence* incidences,
                             const uint64_t* slots, Point* out) {
    for (uint64_t v = thread_index(); v < curves.points; v += thread_count()) {
        if (!curves.present(curves.row_of(curves.line_of[v]))) continue;
        const Place at = place_of(curves, unit, v);
        uint64_t to = slots[v];
        if (at.unit == pg::kNoFrame) {
            out[to] = curves.xy[v];
            continue;
        }
        if (v == at.begin) {
            const Point p = rounded.xy[v];
            out[to++] = centre(pg::pixel_of(int64_t(p.x)), pg::pixel_of(int64_t(p.y)));
        }
        if (v + 1 < at.end)
            for (uint64_t i = per_vertex[v] + 1; i < per_vertex[v + 1]; ++i)
                out[to++] = centre(incidences[i].x, incidences[i].y);
    }
}

__global__ void unscale_kernel(const Ring* rings, uint64_t ring_count, const uint64_t* offsets,
                               uint64_t points, const int32_t* unit, Point* xy) {
    for (uint64_t v = thread_index(); v < points; v += thread_count()) {
        const int u = unit[rings[last_at_most(offsets, ring_count, v)].row];
        if (u == pg::kNoFrame) continue;
        xy[v] = {std::ldexp(xy[v].x, u), std::ldexp(xy[v].y, u)};
    }
}

__global__ void line_points_kernel(Lines curves, const uint64_t* slots, uint64_t* line_points) {
    for (uint64_t c = thread_index(); c <= curves.lines; c += thread_count())
        line_points[c] = slots[curves.line_points[c]];
}

int launched(uint64_t* launches) {
    ++*launches;
    return int(cudaGetLastError());
}

// Fuse frame ownership with the per-row event radius, before any point cast.
__global__ void decimal_frames_kernel(Lines curves, const double* scale, double* owned,
                                      double* nearness) {
    for (uint64_t r = thread_index(); r < curves.rows; r += thread_count()) {
        if ((curves.states && curves.states[r] == CUGEO_GEOMETRY_CUDA_NULL) ||
            curves.row_point_begin(r) == curves.row_point_begin(r + 1)) {
            owned[r] = 1.0;
            nearness[r] = 0.0;
            continue;
        }
        const double s = scale[r];
        const bool valid = isfinite(s) && s >= 0.0;
        owned[r] = valid && s > 0.0 ? s : 1.0;
        nearness[r] = !valid ? NAN : s == 0.0 ? 0.0
            : geometry::planar::div(geometry::planar::div(1.0, s), 100.0);
    }
}

// Both views share row/curve association; incidence must use the unrounded one.
__global__ void decimal_points_kernel(Lines curves, const double* scale, Failures failures,
                                      Point* original, Point* rounded) {
    for (uint64_t v = thread_index(); v < curves.points; v += thread_count()) {
        const uint64_t row = curves.row_of(curves.line_of[v]);
        const Point p = curves.xy[v];
        const double s = scale[row];
        Point q = s == 0.0 ? p : Point{pg::decimal_position(p.x, s), pg::decimal_position(p.y, s)};
        // Incidence coordinates use scale multiplication even when vertex rounding divides by grid size.
        Point incidence = s == 0.0 ? p : Point{geometry::planar::mul(p.x, s), geometry::planar::mul(p.y, s)};
        if (s == 0.0 && (p.x != 0.0 || p.y != 0.0)) {
            fail(failures, row, kNumericRange);
            q = incidence = {0.0, 0.0};
        }
        if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(incidence.x) || !isfinite(incidence.y)) {
            fail(failures, row, kNumericRange);
            q = incidence = {0.0, 0.0};
        }
        original[v] = incidence;
        rounded[v] = {pg::decimal_round(q.x), pg::decimal_round(q.y)};
    }
}

}  // namespace

int decimal_frames(const Lines& curves, const double* scale, double* owned,
                   double* nearness, Workspace& ws, const Options& options) {
    if (!options.decimal_grid_blocks || options.decimal_grid_blocks > 65536) return int(cudaErrorInvalidValue);
    if (!curves.rows) return 0;
    decimal_frames_kernel<<<decimal_grid(curves.rows, options), kThreads, 0, ws.stream>>>(
        curves, scale, owned, nearness);
    return launched(&ws.launches);
}

int decimal_points(const Lines& curves, const double* scale, Failures failures,
                   Scope& keep, Lines& original, Lines& rounded, const Options& options) {
    Workspace& ws = keep.workspace();
    original = rounded = curves;
    original.xy = keep.get<Point>(curves.points);
    rounded.xy = keep.get<Point>(curves.points);
    if (!curves.points) return 0;
    decimal_points_kernel<<<decimal_grid(curves.points, options), kThreads, 0, ws.stream>>>(
        curves, scale, failures, const_cast<Point*>(original.xy), const_cast<Point*>(rounded.xy));
    return launched(&ws.launches);
}

int row_frames(const Lines& curves, int32_t* unit, Workspace& ws) {
    if (!curves.rows) return 0;
    Scope local(ws);
    auto* max_bits = local.get<unsigned long long>(curves.rows);
    if (auto e = cudaMemsetAsync(max_bits, 0, curves.rows * sizeof(*max_bits), ws.stream);
        e != cudaSuccess)
        return int(e);
    if (curves.points) {
        extent_kernel<<<grid(curves.points, kThreads), kThreads, 0, ws.stream>>>(curves,
                                                                                 max_bits);
        if (int s = launched(&ws.launches)) return s;
    }
    frame_kernel<<<grid(curves.rows, kThreads), kThreads, 0, ws.stream>>>(max_bits, curves.rows,
                                                                          unit);
    return launched(&ws.launches);
}

int round_points(const Lines& curves, const int32_t* unit, Point* xy, cudaStream_t stream,
                 uint64_t* launches) {
    if (!curves.points) return 0;
    round_kernel<<<grid(curves.points, kThreads), kThreads, 0, stream>>>(curves, unit, xy);
    return launched(launches);
}

int unscale_ring_points(const Ring* rings, uint64_t ring_count, const uint64_t* offsets,
                        uint64_t points, const int32_t* unit, Point* xy, cudaStream_t stream,
                        uint64_t* launches) {
    if (!points || !ring_count) return 0;
    unscale_kernel<<<grid(points, kThreads), kThreads, 0, stream>>>(rings, ring_count, offsets,
                                                                    points, unit, xy);
    return launched(launches);
}

int SnapRounder::snap(const Lines& curves, Scope& keep, Lines& out,
                      const int32_t*& unit_out) const {
    Workspace& ws = keep.workspace();
    const auto stream = ws.stream;
    Scope scratch(ws);
    auto* unit = keep.get<int32_t>(curves.rows);
    unit_out = unit;
    auto* rounded_xy = scratch.get<Point>(curves.points);
    if (!options_.snap_unit) {
        if (int s = row_frames(curves, unit, ws)) return s;
    } else if (curves.rows) {
        if (auto e = cudaMemcpyAsync(unit, options_.snap_unit, curves.rows * sizeof(int32_t),
                                     cudaMemcpyDeviceToDevice, stream);
            e != cudaSuccess)
            return int(e);
    }
    if (int s = round_points(curves, unit, rounded_xy, stream, &ws.launches)) return s;
    Lines rounded = curves;
    rounded.xy = rounded_xy;
    SegmentIndex index;
    if (int s = build_segment_index(rounded, scratch, index)) return s;
    if (!index.usable) return int(cudaErrorInvalidValue);  // over Options::max_points
    SnapPixel* pixels = nullptr;
    uint64_t pixel_count = 0;
    if (int s = hot_pixels(rounded, index, unit, chunk_pairs_, scratch, pixels, pixel_count))
        return s;
    auto* per_vertex = scratch.get<uint64_t>(curves.points + 1);
    Incidence* incidences = nullptr;
    uint64_t incidence_count = 0;
    if (int s = pixel_incidences(rounded, index, pixels, pixel_count, scratch, per_vertex,
                                 incidences, incidence_count))
        return s;
    auto* slots = scratch.get<uint64_t>(curves.points + 1);
    slots_kernel<<<grid(curves.points + 1, kThreads), kThreads, 0, stream>>>(curves, unit,
                                                                            per_vertex, slots);
    if (int s = launched(&ws.launches)) return s;
    uint64_t points = 0;
    if (int s = exclusive_sum(slots, curves.points + 1, ws, points)) return s;
    auto* xy = keep.get<Point>(points);
    auto* line_points = keep.get<uint64_t>(curves.lines + 1);
    auto* line_of = keep.get<uint64_t>(points);
    if (curves.points) {
        write_kernel<<<grid(curves.points, kThreads), kThreads, 0, stream>>>(
            curves, rounded, unit, per_vertex, incidences, slots, xy);
        if (int s = launched(&ws.launches)) return s;
    }
    line_points_kernel<<<grid(curves.lines + 1, kThreads), kThreads, 0, stream>>>(curves, slots,
                                                                                line_points);
    if (int s = launched(&ws.launches)) return s;
    if (int s = assign_lines(line_points, curves.lines, points, line_of, stream, &ws.launches))
        return s;
    out = {xy, line_points, curves.row_lines, line_of, curves.rows, curves.lines, points, curves.states};
    return 0;
}

}  // namespace cugeo_geometry_cuda::region_union::detail
