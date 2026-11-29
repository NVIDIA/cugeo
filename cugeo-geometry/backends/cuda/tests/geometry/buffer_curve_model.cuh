// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the sequential model of the buffer curve passes, written from their
// contract (contracts/region-union.md, "Buffer curves"): a thread per part
// removes repeated points, derives each ring's facts (orientation from the
// exact signed area, erosion), chooses its curves, simplifies round by round,
// feeds every item's candidates (the per-item units of
// src/geometry/buffer_curve.cuh) through the vertex filter, closes, drops
// inverted and short curves and reverses. The parallel passes must give its
// curves bit for bit. Also the model's filter and ring orientation, which
// the filter and ring-fact tests read.
// Does not own: the per-item units it composes, or agreement with the
// reference (buffer_curves.cu, region_union.cu).

#include "buffer_fixture.hpp"
#include "exact_area.hpp"
#include "src/device/buffer_internal.cuh"
#include "src/providers/buffer_operand.hpp"

#include <cmath>
#include <vector>

namespace buffer_model {

namespace curve = cugeo_geometry_cuda::geometry::buffer_curve;
namespace planar = cugeo_geometry_cuda::geometry::planar;
namespace detail = cugeo_geometry_cuda::buffer::detail;
using planar::Point;

// The vertex filter and closure of one curve: the first candidate kept,
// then each candidate whose distance to the last kept one is not below m;
// close() appends the first kept point unless the last equals it.
struct Filter {
    double m;
    Point first{}, last{};
    uint64_t count = 0;
    __device__ bool add(Point p) {
        if (count != 0 && planar::distance(p, last) < m) return false;
        if (count == 0) first = p;
        last = p;
        ++count;
        return true;
    }
    __device__ bool close() {
        if (count == 0 || planar::same(last, first)) return false;
        last = first;
        ++count;
        return true;
    }
};

// A deduplicated ring's orientation (contracts/region-union.md, "Buffer
// curves"), on the host: below 4 points clockwise; kTurn
// (planar::counterclockwise decides) when an ordinate is not finite or its
// box's width times height overflows binary64; else the sign of its
// exact signed area (the ring closed from its last point to its first), an
// exactly flat ring clockwise.
enum Orientation : uint8_t { kClockwise, kCounterclockwise, kTurn };

template <class Points>
Orientation ring_orientation(const Points& d, uint64_t n) {
    if (n < 4) return kClockwise;
    double min_x = d[0].x, max_x = min_x, min_y = d[0].y, max_y = min_y;
    for (uint64_t i = 0; i < n; ++i) {
        if (!std::isfinite(d[i].x) || !std::isfinite(d[i].y)) return kTurn;
        min_x = std::fmin(min_x, d[i].x);
        max_x = std::fmax(max_x, d[i].x);
        min_y = std::fmin(min_y, d[i].y);
        max_y = std::fmax(max_y, d[i].y);
    }
    if (!std::isfinite((max_x - min_x) * (max_y - min_y))) return kTurn;
    exact_area::ExactSum twice;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t j = i + 1 < n ? i + 1 : 0;
        twice.add_product(d[i].x, d[j].y);
        twice.add_product(-d[j].x, d[i].y);
    }
    bool negative;
    const auto magnitude = twice.magnitude(&negative);
    for (const uint64_t limb : magnitude.limb)
        if (limb) return negative ? kClockwise : kCounterclockwise;
    return kClockwise;
}

struct Stored {
    const detail::Source* source;
    uint64_t begin;
    __device__ Point operator[](uint64_t i) const { return source->vertex(begin + i); }
};

struct Facts {
    uint64_t n;
    bool closed, ccw, eroded, line_eroded;
};

// Scratch per stored vertex: deduplicated points, two simplified sequences,
// the live positions and deletion marks of a simplification.
struct Scratch {
    Point* dedup;
    Point* simplified;
    uint64_t* live;
    uint8_t* marked;
};

struct Part {
    detail::Source source;
    curve::Arcs arcs;
    double distance;
    Scratch scratch;
    uint64_t* counts;         // per slot (2 per ring)
    const uint64_t* offsets;  // null: count only
    Point* out;
    const uint8_t* orientation;  // per ring, ring_orientation's

    // Writes the ring's points without consecutive repeats to
    // scratch.dedup from its first vertex; returns their count.
    __device__ uint64_t deduplicate(uint64_t ring) const {
        const uint64_t vb = source.vertex_begin(ring), ve = source.vertex_end(ring);
        Point* d = scratch.dedup + vb;
        uint64_t n = 0;
        for (uint64_t v = vb; v < ve; ++v) {
            const Point p = source.vertex(v);
            if (n == 0 || !planar::same(p, d[n - 1])) d[n++] = p;
        }
        return n;
    }

    __device__ Facts facts(uint64_t ring) const {
        const uint64_t vb = source.vertex_begin(ring), ve = source.vertex_end(ring);
        Point* d = scratch.dedup + vb;
        Facts f{};
        f.n = deduplicate(ring);
        cugeo_geometry_cuda::segments::Box box{NAN, NAN, NAN, NAN};
        for (uint64_t v = vb; v < ve; ++v) {
            const Point p = source.vertex(v);
            box = {fmin(box.min_x, p.x), fmin(box.min_y, p.y), fmax(box.max_x, p.x),
                   fmax(box.max_y, p.y)};
        }
        f.closed = f.n >= 1 && planar::same(d[0], d[f.n - 1]);
        f.ccw = f.n >= 4 && (orientation[ring] == kTurn ? planar::counterclockwise(d, f.n)
                                                        : orientation[ring] == kCounterclockwise);
        const uint64_t stored = ve - vb;
        f.eroded = stored <= 4 ? curve::eroded(Stored{&source, vb}, stored, arcs.r)
                               : curve::box_eroded(box, arcs.r);
        f.line_eroded = f.n <= 4 ? curve::eroded(d, f.n, arcs.r) : curve::box_eroded(box, arcs.r);
        return f;
    }

    // Rounds over x[0 .. n) until one deletes nothing: each tests the triples
    // of the round's live sequence from live rank 1 and deletes the middles
    // of the first, third, ... triple of every run of deletable ones. The
    // live points, consecutive equal ones collapsed, go to out.
    __device__ uint64_t simplify(const Point* x, uint64_t n, uint64_t at, int sense,
                                 Point* out) const {
        uint64_t* live = scratch.live + at;
        uint8_t* marked = scratch.marked + at;
        const double t = arcs.r / curve::kSimplifyDivisor;
        uint64_t m = n;
        for (uint64_t i = 0; i < n; ++i) live[i] = i;
        for (bool deleted = true; deleted;) {
            deleted = false;
            for (uint64_t i = 0; i < m; ++i) marked[i] = 0;
            for (uint64_t j = 1, run = 0; j + 2 < m; ++j) {
                const bool d = curve::deletable(x, live[j], live[j + 1], live[j + 2], t, sense);
                if (d && run % 2 == 0) marked[j + 1] = deleted = true;
                run = d ? run + 1 : 0;
            }
            uint64_t kept = 0;
            for (uint64_t i = 0; i < m; ++i)
                if (!marked[i]) live[kept++] = live[i];
            m = kept;
        }
        uint64_t count = 0;
        for (uint64_t i = 0; i < m; ++i)
            if (count == 0 || !planar::same(x[live[i]], out[count - 1])) out[count++] = x[live[i]];
        return count;
    }

    // One curve's points into its slot: the candidates of `pieces` items,
    // filtered and closed (a copy: the points as they are), dropped when
    // inverted (ring curves of a ring of n points) or below 2 points.
    template <class Pieces>
    __device__ void emit(uint64_t slot, uint64_t items, Pieces piece, uint8_t kind, uint64_t n,
                         const Point* ring, bool reverse) const {
        constexpr uint64_t kHeld = curve::kInvertedPointsPerVertex * curve::kInvertedRingPoints;
        Point held[kHeld];
        Filter filter{curve::kFilterFactor * arcs.r};
        Point* out = offsets && offsets[slot + 1] > offsets[slot] ? this->out + offsets[slot] : nullptr;
        const auto keep = [&](Point p, uint64_t at) {
            if (at < kHeld) held[at] = p;
            if (out) out[at] = p;
        };
        for (uint64_t i = 0; i < items; ++i) {
            const curve::Piece p = piece(i);
            for (uint64_t k = 0; k < curve::count(p); ++k) {
                const Point c = curve::candidate(p, arcs.r, k);
                if (kind == detail::kCopy)
                    keep(c, filter.count++);
                else if (filter.add(c))
                    keep(c, filter.count - 1);
            }
        }
        if (kind != detail::kCopy && filter.close()) keep(filter.first, filter.count - 1);
        uint64_t count = filter.count;
        if (kind == detail::kRing && curve::may_invert(n, arcs.r, count)) {
            curve::Inversion<const Point*> probe(ring, n, arcs.r);
            for (uint64_t k = 0; k < count; ++k) probe.push(held[k]);
            if (!probe.far) count = 0;
        }
        if (count < 2) count = 0;
        counts[slot] = count;
        if (out && reverse)
            for (uint64_t k = 0; k < count / 2; ++k) {
                const Point a = out[k];
                out[k] = out[count - 1 - k];
                out[count - 1 - k] = a;
            }
    }

    __device__ void circle(uint64_t slot, Point center, bool reverse) const {
        emit(slot, 1, [&](uint64_t) { return curve::circle(center, arcs); }, detail::kPoint, 0,
             nullptr, reverse);
    }

    __device__ void line(uint64_t slot, uint64_t ring, const Point* d, uint64_t n,
                         bool reverse) const {
        const uint64_t at = 2 * source.vertex_begin(ring);
        Point* a = scratch.simplified + at;
        const uint64_t p = simplify(d, n, at / 2, curve::kLeft, a);
        Point* b = a + p;
        const uint64_t q = simplify(d, n, at / 2, curve::kRight, b);
        emit(slot, p + q - 2,
             [&](uint64_t k) {
                 if (k + 2 < p) return curve::join(a[k], a[k + 1], a[k + 2], curve::kLeft, arcs);
                 if (k + 2 == p) return curve::line_end(a[p - 2], a[p - 1], arcs);
                 const uint64_t i = q - 2 - (k - (p - 1));
                 if (i >= 1) return curve::join(b[i + 1], b[i], b[i - 1], curve::kLeft, arcs);
                 return curve::line_end(b[1], b[0], arcs);
             },
             detail::kLine, 0, nullptr, reverse);
    }

    __device__ void ring_curve(uint64_t slot, uint64_t ring, const Point* d, uint64_t n, int side,
                               bool reverse, uint64_t half) const {
        Point* s = scratch.simplified + 2 * source.vertex_begin(ring) + half * n;
        const uint64_t m = simplify(d, n, source.vertex_begin(ring), side, s);
        emit(slot, m - 1,
             [&](uint64_t k) {
                 return curve::join(s[k == 0 ? m - 2 : k - 1], s[k], s[k + 1], side, arcs);
             },
             detail::kRing, n, d, reverse);
    }

    __device__ void copy(uint64_t slot, const Point* d, uint64_t n, bool reverse) const {
        emit(slot, n, [&](uint64_t k) { return curve::copy(d[k]); }, detail::kCopy, 0, nullptr,
             reverse);
    }

    __device__ void run(uint64_t part, uint64_t* part_row) const {
        const uint64_t row = source.row_of_part(part);
        part_row[part] = row;
        const uint64_t rb = source.ring_begin(part), re = source.ring_end(part);
        for (uint64_t r = rb; r < re; ++r) counts[2 * r] = counts[2 * r + 1] = 0;
        if (source.state(row) != CUGEO_GEOMETRY_CUDA_NONEMPTY) return;
        const uint8_t family = source.family(row);
        if (!source.s.region || family == 1 || family == 4) {
            for (uint64_t r = rb; r < re && distance > 0.0; ++r) {
                if (!source.s.region) {
                    circle(2 * r, source.vertex(r), false);
                    continue;
                }
                if (facts(r).n >= 1) circle(2 * r, scratch.dedup[source.vertex_begin(r)], false);
            }
            return;
        }
        if (family == 2 || family == 5) {
            for (uint64_t r = rb; r < re && distance > 0.0; ++r) {
                const Facts f = facts(r);
                const Point* d = scratch.dedup + source.vertex_begin(r);
                if (f.n == 1) {
                    circle(2 * r, d[0], false);
                } else if (f.closed && f.n >= 4) {
                    if (!(f.ccw && f.line_eroded)) ring_curve(2 * r, r, d, f.n, curve::kLeft, false, 0);
                    if (!(!f.ccw && f.line_eroded))
                        ring_curve(2 * r + 1, r, d, f.n, curve::kRight, true, 1);
                } else if (f.n >= 2) {
                    line(2 * r, r, d, f.n, false);
                }
            }
            return;
        }
        // Side and written direction of a ring curve or copy by
        // [hole][distance > 0][ccw]: {side, reversed}.
        struct Way {
            int side;
            bool reverse;
        };
        constexpr Way kWays[2][2][2] = {
            {{{curve::kRight, false}, {curve::kLeft, true}},    // shell, d < 0: CW, CCW
             {{curve::kLeft, false}, {curve::kRight, true}}},   // shell, d > 0
            {{{curve::kLeft, true}, {curve::kRight, false}},    // hole, d < 0
             {{curve::kRight, true}, {curve::kLeft, false}}}};  // hole, d > 0
        const Facts shell = facts(rb);
        if (distance < 0.0 && shell.eroded) return;
        if (distance <= 0.0 && shell.n < 3) return;
        for (uint64_t r = rb; r < re; ++r) {
            const bool hole = r != rb;
            const Facts f = hole ? facts(r) : shell;
            const Point* d = scratch.dedup + source.vertex_begin(r);
            if (hole && distance > 0.0 && f.eroded) continue;
            if (f.n == 0) continue;
            const bool ccw = f.n >= 4 && f.ccw;
            if (distance == 0.0) {
                if (f.n >= 4) copy(2 * r, d, f.n, hole ? !ccw : ccw);
            } else if (f.n == 1) {
                circle(2 * r, d[0], hole);
            } else if (f.n == 2) {
                line(2 * r, r, d, f.n, hole);
            } else {
                const Way way = kWays[hole][distance > 0.0][ccw];
                ring_curve(2 * r, r, d, f.n, way.side, way.reverse, 0);
            }
        }
    }
};

__global__ void states_kernel(detail::Source source, uint64_t rows, uint8_t* states) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rows;
         r += uint64_t(gridDim.x) * blockDim.x)
        states[r] = source.state(r);
}

__global__ void deduplicate_kernel(Part part, uint64_t rings, uint64_t* begin, uint64_t* n) {
    for (uint64_t r = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; r < rings;
         r += uint64_t(gridDim.x) * blockDim.x) {
        begin[r] = part.source.vertex_begin(r);
        n[r] = part.deduplicate(r);
    }
}

__global__ void model_kernel(Part part, uint64_t parts, uint64_t* part_row) {
    for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < parts;
         p += uint64_t(gridDim.x) * blockDim.x)
        part.run(p, part_row);
}

using Curve = std::vector<buffer_fixture::P>;

// Per row: its state and its non-empty curves in slot order.
struct Rows {
    std::vector<uint8_t> states;
    std::vector<std::vector<Curve>> curves;
};

inline Rows run(const cugeo_geometry_cuda_cpp_function_source& source, const cugeo_geometry_cuda::buffer::Params& params) {
    using buffer_fixture::checked;
    const auto operand = cugeo_geometry_cuda::buffer::buffer_operand(source);
    const uint64_t parts = operand.region ? operand.column.parts : operand.column.rows;
    const uint64_t rings = operand.region ? operand.column.rings : operand.column.rows;
    const uint64_t vertices = operand.region ? operand.column.vertices : operand.column.rows;
    const uint64_t slots = 2 * rings;
    buffer_fixture::DeviceArray<Point> dedup(vertices + 1), simplified(2 * vertices + 1);
    buffer_fixture::DeviceArray<uint64_t> live(vertices + 1), counts(slots + 1),
        offsets(slots + 1), part_row(parts + 1);
    buffer_fixture::DeviceArray<uint8_t> marked(vertices + 1), states(source.rows + 1);
    Part part{detail::Source{operand},
              curve::make_arcs(params.distance, params.quadrant_segments),
              params.distance,
              {dedup.data, simplified.data, live.data, marked.data},
              counts.data,
              nullptr,
              nullptr,
              nullptr};
    buffer_fixture::DeviceArray<uint64_t> ring_begin_of(rings + 1), ring_n(rings + 1);
    deduplicate_kernel<<<int(std::min<uint64_t>(rings / 64 + 1, 1 << 16)), 64>>>(
        part, rings, ring_begin_of.data, ring_n.data);
    checked(cudaDeviceSynchronize(), "model deduplication");
    const auto deduplicated = dedup.host(vertices);
    const auto at = ring_begin_of.host(rings);
    const auto n_of = ring_n.host(rings);
    std::vector<uint8_t> orientation(rings + 1, kClockwise);
    for (uint64_t r = 0; r < rings; ++r)
        orientation[r] = ring_orientation(deduplicated.data() + at[r], n_of[r]);
    buffer_fixture::DeviceArray<uint8_t> device_orientation(orientation);
    part.orientation = device_orientation.data;
    const int blocks = int(std::min<uint64_t>((parts + 63) / 64 + 1, 1 << 16));
    model_kernel<<<blocks, 64>>>(part, parts, part_row.data);
    checked(cudaDeviceSynchronize(), "model count");
    const auto count = counts.host(slots);
    std::vector<uint64_t> begin(slots + 1, 0);
    for (uint64_t s = 0; s < slots; ++s) begin[s + 1] = begin[s] + count[s];
    buffer_fixture::DeviceArray<uint64_t> device_begin(begin);
    buffer_fixture::DeviceArray<Point> points(begin[slots] + 1);
    part.offsets = device_begin.data;
    part.out = points.data;
    model_kernel<<<blocks, 64>>>(part, parts, part_row.data);
    checked(cudaDeviceSynchronize(), "model write");
    states_kernel<<<int(std::min<uint64_t>(source.rows / 256 + 1, 1 << 16)), 256>>>(
        detail::Source{operand}, source.rows, states.data);
    checked(cudaDeviceSynchronize(), "model states");
    const auto xy = points.host(begin[slots]);
    const auto rows_of = part_row.host(parts);
    std::vector<uint64_t> ring_begin(parts + 1);
    if (operand.region) {
        checked(cudaMemcpy(ring_begin.data(), operand.column.part_rings, 8 * (parts + 1),
                           cudaMemcpyDeviceToHost),
                "part rings");
    } else {
        for (uint64_t p = 0; p <= parts; ++p) ring_begin[p] = p;
    }
    Rows out;
    out.states = states.host(source.rows);
    out.curves.resize(source.rows);
    for (uint64_t p = 0; p < parts; ++p)
        for (uint64_t s = 2 * ring_begin[p]; s < 2 * ring_begin[p + 1]; ++s) {
            if (begin[s + 1] == begin[s] || rows_of[p] >= source.rows) continue;
            Curve c;
            for (uint64_t k = begin[s]; k < begin[s + 1]; ++k) c.push_back({xy[k].x, xy[k].y});
            out.curves[rows_of[p]].push_back(std::move(c));
        }
    return out;
}

}  // namespace buffer_model
