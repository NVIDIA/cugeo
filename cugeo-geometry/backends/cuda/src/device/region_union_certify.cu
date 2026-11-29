// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the conditions under which the region union may propagate depths
// along noded edges instead of casting a ray per edge, checked exactly:
// which rows qualify (every curve closed, so depth is a winding number,
// and every edge point zero or of magnitude in [2^-300, 2^300], so no
// exact predicate of the row leaves binary64's range), and which edges of
// those rows touch another edge anywhere but at an edge end both share
// ("bad" edges: a crossing the floating-point noding left, a vertex on
// another edge's interior, a partial overlap, or an identical copy that is
// not a whole one-segment edge on both sides). Around a good edge the noded
// arrangement is planar, so the depths on its sides are those of the faces
// at its ends. Also the floating noder's validation, on its own index
// (FloatingNoder::validate) or in certification's pass (certify with
// validated rows): two noded edges of a row meeting anywhere but at an edge
// end both share fail the row.
// Does not own: the propagation (region_union_propagate.cu) or the rays
// (region_union_depth.cu).
#include "region_union_noder.cuh"

#include "../geometry/region_region.cuh"

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

namespace planar = cugeo_geometry_cuda::geometry::planar;
namespace rr = cugeo_geometry_cuda::geometry::region_region;

__global__ void validation_rows_kernel(Lines curves, uint8_t* wanted, Failures failures) {
    const unsigned lane = threadIdx.x & 31;
    for (uint64_t row = segments::thread_index() >> 5; row < curves.rows;
         row += segments::thread_count() >> 5) {
        bool invalid = false;
        const bool present = !curves.states || curves.states[row];
        if (present) {
            const auto first = curves.line_points[curves.row_lines[row]];
            const auto last = curves.line_points[curves.row_lines[row + 1]];
            for (auto p = first + lane; p < last; p += 32)
                invalid |= !std::isfinite(curves.xy[p].x) || !std::isfinite(curves.xy[p].y);
        }
        invalid = __any_sync(0xffffffffu, invalid);
        if (!lane) {
            wanted[row] = present && !invalid;
            if (invalid) fail(failures, row, kNumericRange);
        }
    }
}

__device__ bool in_band(double value) {
    const double magnitude = fabs(value);
    return value == 0.0 || (magnitude >= 0x1p-300 && magnitude <= 0x1p300);
}

__global__ void open_curves_kernel(Lines curves, uint8_t* row_ok) {
    for (uint64_t c = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; c < curves.lines;
         c += uint64_t(gridDim.x) * blockDim.x) {
        if (curves.states && !curves.present(curves.row_of(c))) continue;
        const uint64_t begin = curves.line_points[c], end = curves.line_points[c + 1];
        if (end - begin < 2 || planar::same(curves.xy[begin], curves.xy[end - 1])) continue;
        row_ok[curves.row_of(c)] = 0;
    }
}

__global__ void band_kernel(Lines runs, uint8_t* row_ok) {
    for (uint64_t v = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < runs.points;
         v += uint64_t(gridDim.x) * blockDim.x) {
        const Point p = runs.xy[v];
        if (in_band(p.x) && in_band(p.y)) continue;
        row_ok[runs.row_of(runs.line_of[v])] = 0;
    }
}

// A segment of a run with whether its points are the run's ends.
struct Piece {
    Point a, b;
    uint64_t v, run;
    bool a_end, b_end;
};

__device__ Piece piece(const Lines& runs, uint64_t v) {
    Piece s;
    s.v = v;
    s.run = runs.line_of[v];
    s.a = runs.xy[v];
    s.b = runs.xy[v + 1];
    s.a_end = v == runs.line_points[s.run];
    s.b_end = v + 2 == runs.line_points[s.run + 1];
    return s;
}

__device__ int sign_of(double value) { return value > 0.0 ? 1 : (value < 0.0 ? -1 : 0); }

// Collinear segments j->p and j->q overlap beyond j: p and q lie on the
// same side of j (exact: the signs of the differences).
__device__ bool same_direction(Point j, Point p, Point q) {
    return sign_of(p.x - j.x) == sign_of(q.x - j.x) && sign_of(p.y - j.y) == sign_of(q.y - j.y);
}

// sign of orient(p, q, r); `ok` cleared when the exact path declines.
__device__ int orient(Point p, Point q, Point r, bool& ok) {
    const auto o = rr::orient(p.x, p.y, q.x, q.y, r.x, r.y);
    if (o.support != rr::OrientationSupport::supported) ok = false;
    return o.sign;
}

__device__ bool on_closed_box(Point p, Point a, Point b) {
    return p.x >= fmin(a.x, b.x) && p.x <= fmax(a.x, b.x) && p.y >= fmin(a.y, b.y) &&
           p.y <= fmax(a.y, b.y);
}

// Whether s and t touch anywhere but at an end point of their runs that both
// share (identical copies only as whole one-segment runs).
__device__ bool improper(const Piece& s, const Piece& t) {
    bool ok = true;
    if (s.run == t.run && (t.v == s.v + 1 || s.v == t.v + 1)) {
        const Piece& first = t.v == s.v + 1 ? s : t;
        const Piece& second = t.v == s.v + 1 ? t : s;
        const bool overlap = orient(first.a, first.b, second.b, ok) == 0 &&
                             same_direction(first.b, first.a, second.b);
        return overlap || !ok;
    }
    const bool aa = planar::same(s.a, t.a), ab = planar::same(s.a, t.b);
    const bool ba = planar::same(s.b, t.a), bb = planar::same(s.b, t.b);
    if ((aa && bb) || (ab && ba)) return !(s.a_end && s.b_end && t.a_end && t.b_end);
    if (aa || ab || ba || bb) {
        const Point joint = (aa || ab) ? s.a : s.b;
        const bool s_end = (aa || ab) ? s.a_end : s.b_end;
        const bool t_end = (aa || ba) ? t.a_end : t.b_end;
        const Point p = (aa || ab) ? s.b : s.a;
        const Point q = (aa || ba) ? t.b : t.a;
        const bool overlap = orient(joint, p, q, ok) == 0 && same_direction(joint, p, q);
        return !(s_end && t_end) || overlap || !ok;
    }
    const int o1 = orient(s.a, s.b, t.a, ok), o2 = orient(s.a, s.b, t.b, ok);
    const int o3 = orient(t.a, t.b, s.a, ok), o4 = orient(t.a, t.b, s.b, ok);
    if (!ok) return true;
    if (o1 * o2 < 0 && o3 * o4 < 0) return true;
    return (o1 == 0 && on_closed_box(t.a, s.a, s.b)) || (o2 == 0 && on_closed_box(t.b, s.a, s.b)) ||
           (o3 == 0 && on_closed_box(s.a, t.a, t.b)) || (o4 == 0 && on_closed_box(s.b, t.a, t.b));
}

// Segment-string ends, not primitive segment ends, define valid junctions.
__device__ bool invalid_noding(const Piece& s, const Piece& t) {
    const auto crossing = planar::intersect(s.a, s.b, t.a, t.b);
    for (int i = 0; i < crossing.count; ++i) {
        const auto p = crossing.at(i);
        if ((!planar::same(p, s.a) && !planar::same(p, s.b)) ||
            (!planar::same(p, t.a) && !planar::same(p, t.b))) return true;
    }
    if (s.run == t.run && (t.v == s.v + 1 || s.v == t.v + 1)) return false;
    const Point a[]{s.a, s.b}, b[]{t.a, t.b};
    const bool a_end[]{s.a_end, s.b_end}, b_end[]{t.a_end, t.b_end};
    for (unsigned i = 0; i < 2; ++i)
        for (unsigned j = 0; j < 2; ++j)
            if (!(a_end[i] && b_end[j]) && planar::same(a[i], b[j])) return true;
    return false;
}

__global__ void validate_kernel(Lines runs, SegmentIndex index, const uint2* pairs,
                                uint64_t count, Failures failures) {
    for (auto p = segments::thread_index(); p < count; p += segments::thread_count()) {
        const auto s = piece(runs, index.leaf_vertex[pairs[p].x]);
        const auto t = piece(runs, pairs[p].y);
        if (invalid_noding(s, t)) fail(failures, runs.row_of(s.run), kNodingMismatch);
    }
}

// With `validated`, the pairs are those of the validated rows: each is
// validated, and certified when its row is ok.
__global__ void certify_kernel(Lines runs, SegmentIndex index, const uint2* pairs,
                               uint64_t count, const uint8_t* row_ok, uint8_t* bad,
                               const uint8_t* validated, Failures failures) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < count;
         p += uint64_t(gridDim.x) * blockDim.x) {
        const Piece s = piece(runs, index.leaf_vertex[pairs[p].x]);
        const Piece t = piece(runs, pairs[p].y);
        const uint64_t row = runs.row_of(s.run);
        if (validated && invalid_noding(s, t)) fail(failures, row, kNodingMismatch);
        if ((validated && row_ok && !row_ok[row]) || !improper(s, t)) continue;
        bad[s.run] = 1;
        bad[t.run] = 1;
    }
}

__global__ void tally_kernel(const uint8_t* flags, uint64_t count, uint8_t value,
                             unsigned long long* total) {
    unsigned long long mine = 0;
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += uint64_t(gridDim.x) * blockDim.x)
        mine += flags[i] == value;
    if (mine) atomicAdd(total, mine);
}

}  // namespace

int guard_rows(const Lines& curves, const Lines& runs, uint8_t* row_ok, cudaStream_t stream,
               uint64_t* launches) {
    if (!runs.rows) return 0;
    auto status = cudaMemsetAsync(row_ok, 1, runs.rows, stream);
    if (status != cudaSuccess) return int(status);
    if (curves.lines) {
        open_curves_kernel<<<grid(curves.lines, kThreads), kThreads, 0, stream>>>(curves, row_ok);
        ++*launches;
    }
    if (runs.points) {
        band_kernel<<<grid(runs.points, kThreads), kThreads, 0, stream>>>(runs, row_ok);
        ++*launches;
    }
    return int(cudaGetLastError());
}

int count_equal(const uint8_t* flags, uint64_t count, uint8_t value, uint64_t* total,
                cudaStream_t stream, uint64_t* launches) {
    auto status = cudaMemsetAsync(total, 0, sizeof(uint64_t), stream);
    if (status != cudaSuccess) return int(status);
    if (!count) return 0;
    tally_kernel<<<grid(count, kThreads), kThreads, 0, stream>>>(
        flags, count, value, reinterpret_cast<unsigned long long*>(total));
    ++*launches;
    return int(cudaGetLastError());
}

namespace {

int certify_pairs(const Lines& runs, const SegmentIndex& index, const uint8_t* row_ok,
                  uint64_t chunk_pairs, uint8_t* bad, const uint8_t* validated,
                  Failures failures, Workspace& ws) {
    if (runs.lines) {
        auto status = cudaMemsetAsync(bad, 0, runs.lines, ws.stream);
        if (status != cudaSuccess) return int(status);
    }
    return for_each_pair_chunk(runs, index, validated ? validated : row_ok, chunk_pairs, ws,
                               [&](const uint2* pairs, uint64_t count) {
                                   certify_kernel<<<grid(count, kThreads), kThreads, 0,
                                                    ws.stream>>>(runs, index, pairs, count,
                                                                 row_ok, bad, validated,
                                                                 failures);
                                   ++ws.launches;
                                   return int(cudaGetLastError());
                               });
}

}  // namespace

int certify_runs(const Lines& runs, const SegmentIndex& index, const uint8_t* row_ok,
                 uint64_t chunk_pairs, uint8_t* bad, Workspace& ws) {
    return certify_pairs(runs, index, row_ok, chunk_pairs, bad, nullptr, {}, ws);
}

int FloatingNoder::certify(const NodedEdges& edges, const SegmentIndex& index,
                           const uint8_t* row_ok, const uint8_t* validated, Failures failures,
                           Certification& out, Workspace& ws) const {
    if (int s = certify_pairs(edges.runs, index, row_ok, chunk_pairs_, out.uncertified,
                              validated, failures, ws))
        return s;
    return count_equal(out.uncertified, edges.runs.lines, 1, out.count, ws.stream, &ws.launches);
}

int FloatingNoder::validation_rows(const Lines& curves, uint8_t* wanted, Failures failures,
                                   Workspace& ws) const {
    if (!curves.rows) return 0;
    validation_rows_kernel<<<grid(curves.rows, kThreads / 32), kThreads, 0, ws.stream>>>(
        curves, wanted, failures);
    ++ws.launches;
    return int(cudaGetLastError());
}

int FloatingNoder::validate(const Lines& curves, const NodedEdges& edges, Failures failures,
                            Scope& scope) const {
    if (!curves.rows) return 0;
    auto& ws = scope.workspace();
    auto* wanted = scope.get<uint8_t>(curves.rows);
    if (int s = validation_rows(curves, wanted, failures, ws)) return s;
    if (!edges.runs.lines) return 0;
    Lines runs = edges.runs;
    runs.states = wanted;
    SegmentIndex index;
    if (int s = build_segment_index(runs, scope, index)) return s;
    if (!index.usable) return int(cudaErrorInvalidValue);
    return for_each_pair_chunk(runs, index, wanted, chunk_pairs_, ws,
        [&](const uint2* pairs, uint64_t count) {
            validate_kernel<<<grid(count), kThreads, 0, ws.stream>>>(
                runs, index, pairs, count, failures);
            ++ws.launches;
            return int(cudaGetLastError());
        });
}

}  // namespace cugeo_geometry_cuda::region_union::detail
