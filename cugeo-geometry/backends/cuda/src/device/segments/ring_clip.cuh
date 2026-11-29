// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the overlay's ring clip (contracts/geometry-overlay.md, "Clip
// box"): from a stored ring P (n stored points, segment i from point i to
// point i + 1 for i < n - 1, point n - 1 read as point 0) and a closed box
// C, one closed ring Q or none.
// - Inside C: min_x <= x <= max_x and min_y <= y <= max_y, exact binary64
//   (-0 == +0); a NaN ordinate is outside. The rest of the plane is eight
//   regions numbered counterclockwise from 0 below C (1 below right, 2
//   right, ..., 7 below left); an odd region touches C at a corner, that
//   region's corner. A point's image is itself inside C, else C's point
//   nearest it in its region (each ordinate clamped to C's sides, one
//   equal to a side taking that side's bits; a NaN ordinate taken as
//   above).
// - cut: the regions a segment passes, in order, decided exactly (ordinate
//   comparisons, and where it would cross an x and a y side line at once,
//   the exact orientation of their corner). It enters and leaves C at most
//   once each: through a corner exactly when it passes through it, else
//   on one side line, the other ordinate interpolated from the endpoint
//   nearer that line (one fused multiply-add; the endpoint's own ordinate
//   at the endpoint) and clamped to the side, a value equal to a side's
//   taking that side's bits. An entry equal (==) to the segment's end is
//   that stored point, bit for bit. The certificate
//   (region_overlay_clip.cuh) replays cut on the stored segments.
// - Q from q0 = image(point 0), in stored order: per segment its entry,
//   its exit, and its end point when that is inside C; before an entry,
//   and before the closing q0 when point 0 is outside, the corners of C
//   that the regions passed since the last exit (or since point 0) turn
//   around net, in the order turned; consecutive points equal under ==
//   left out (but an entry equal to the corner before it replaces that
//   corner) and the last point written with q0's bits. None when that
//   leaves fewer than three points, or when C has no interior (empty,
//   inverted, zero width or height, a NaN side). So Q keeps every stored
//   vertex inside C with its bits (but one equal to q0 that closes Q, or
//   reached from outside C at the exit before it or at q0, has that
//   point's, which differ at most in a zero's sign) and every stored
//   segment inside C as the same directed edge; its other vertices lie on
//   C's sides; each other edge is a piece of one stored segment or runs
//   along one side of C; and it winds about every point of C's interior
//   away from P as P does.
// - Non-finite ordinates: a segment whose cut evaluates an orientation or
//   a crossing (Cut::computed) with a non-finite endpoint has unspecified
//   crossings, which the certificate rejects; one that stays in one region
//   or moves around C with one band fixed needs neither. Corners are C's
//   sides exactly.
// - clip_ring clips one ring in one thread; clip_count and clip_write clip
//   a batch with a warp per piece of its segments, skipping chunks and
//   groups (ring facts) that lie beyond one side of C. All give the same
//   bits for any piece size and skip setting.
// Does not own: which rings are clipped to which box (the overlay's clip
// boxes and dispositions, region_overlay_clip.cuh) or the ring facts.

#include "ring_facts.cuh"
#include "workspace.h"

#ifdef __CUDACC__
#include "../../geometry/planar_numerics.cuh"
#endif

#include <stdint.h>

namespace cugeo_geometry_cuda::segments {

// Rings of at most kStreamPoints stored points are clipped one per thread
// (clip_ring), longer ones a warp per piece (clip_count, clip_write): about
// where the two take the same time on rings of one length straddling C.
constexpr uint64_t kStreamPoints = 64;

// Ring `ring` of column `column` clipped to boxes[box], its Q counted and
// placed at index `slot` of clip_count's points and clip_write's at.
struct ClipItem {
    uint64_t ring;
    uint64_t box;
    uint64_t slot;
    uint32_t column;
    uint32_t reserved;
};

// Items [0, count): item i's segments are [first[i], first[i + 1]) of the
// batch (first: count + 1 offsets, segments = first[count]); an item with
// none is not clipped. A piece of `piece` segments (0: chosen from the
// device and the batch) is a warp's; skip = false walks every segment.
struct ClipBatch {
    ColumnPair columns;
    const ClipItem* items;
    const uint64_t* first;
    uint64_t count;
    uint64_t segments;
    const Box* boxes;
    uint64_t piece = 0;
    bool skip = true;
};

// The state clip_count leaves for clip_write: per piece, the parts of the
// items that cross its ends.
struct ClipPieces {
    void* parts = nullptr;
    uint64_t pieces = 0, piece = 0;
};

// clip_count writes points[s], s = items[i].slot, the points of item i's Q
// (0 when none), for every item with segments; clip_write writes them at
// xy + 2 * at[s] (at[s + 1] - at[s] = points[s]), 16 bytes a point. Items
// have distinct slots.
// Device memory comes from the workspace; neither reads the host. Each
// returns a cudaError_t.
int clip_count(const ClipBatch& batch, uint64_t* points, ClipPieces& pieces, Workspace& workspace,
               uint64_t* launches);
int clip_write(const ClipBatch& batch, const ClipPieces& pieces, const uint64_t* at, double* xy,
               Workspace& workspace, uint64_t* launches);
void release(ClipPieces& pieces, Workspace& workspace);

#ifdef __CUDACC__
namespace clip {

namespace planar = cugeo_geometry_cuda::geometry::planar;
using planar::Point;

constexpr int kInside = 8;

// Whether C has an interior (false for a NaN side).
__device__ __forceinline__ bool open(const Box& c) { return c.min_x < c.max_x && c.min_y < c.max_y; }

// 0 below lo, 1 within [lo, hi], 2 above hi or NaN.
__device__ __forceinline__ int band(double v, double lo, double hi) {
    return v < lo ? 0 : (v <= hi ? 1 : 2);
}

// The region of x band bx and y band by (kInside for 1, 1).
__device__ __forceinline__ int region_of(int bx, int by) {
    return int((0x345286107ull >> (4 * (3 * by + bx))) & 15);
}

__device__ __forceinline__ int region(const Box& c, Point p) {
    return region_of(band(p.x, c.min_x, c.max_x), band(p.y, c.min_y, c.max_y));
}

__device__ __forceinline__ bool inside(const Box& c, Point p) { return region(c, p) == kInside; }

// The corner of odd region k (any integer congruent to it modulo 8).
__device__ __forceinline__ Point corner(const Box& c, int64_t k) {
    const int m = int(k & 7);
    return {m == 1 || m == 3 ? c.max_x : c.min_x, m == 3 || m == 5 ? c.max_y : c.min_y};
}

// v clamped to [lo, hi], a value equal to lo or hi taking its bits, NaN
// taken as above.
__device__ __forceinline__ double clamp(double v, double lo, double hi) {
    return v <= lo ? lo : (v < hi ? v : hi);
}

__device__ __forceinline__ Point image(const Box& c, Point p) {
    if (inside(c, p)) return p;
    return {clamp(p.x, c.min_x, c.max_x), clamp(p.y, c.min_y, c.max_y)};
}

// The signed number of regions from region `from` to region `to` around C
// (both outside), the shorter way: exact for neighbours and for regions
// beyond one side.
__device__ __forceinline__ int turn(int from, int to) { return ((to - from + 12) & 7) - 4; }

// The ordinate at `at` (between pa and pb on the crossing axis) of the
// line through (pa, ra) and (pb, rb), from the endpoint nearer `at`,
// clamped to [lo, hi], a value equal to lo or hi taking its bits (NaN stays
// NaN).
__device__ __forceinline__ double crossing(double pa, double ra, double pb, double rb, double at,
                                           double lo, double hi) {
    const bool from_a = fabs(__dsub_rn(at, pa)) <= fabs(__dsub_rn(at, pb));
    const double p = from_a ? pa : pb, r = from_a ? ra : rb;
    const double q = from_a ? pb : pa, s = from_a ? rb : ra;
    const double d = __dsub_rn(at, p);
    const double v = d == 0.0 ? r : __fma_rn(__ddiv_rn(d, __dsub_rn(q, p)), __dsub_rn(s, r), r);
    return v <= lo ? lo : (v >= hi ? hi : v);
}

// How an entry or exit point was found: exactly (a corner of C), or
// computed on a vertical (x fixed) or horizontal (y fixed) side line.
enum Line : uint8_t { kExact = 0, kVertical = 1, kHorizontal = 2 };

// A stored segment's walk through the regions (see the module comment).
// cut<false> leaves a computed entry's or exit's other ordinate at C's
// corner: only its side line and Line are set.
struct Cut {
    Point v, u;              // entry, exit
    int8_t before, after;    // region turns before the entry (all, without one) and after the exit
    int8_t exit_region;      // the region the exit leads into
    uint8_t v_line, u_line;  // Line of v and u
    bool enters, exits;
    bool computed;           // an orientation or a crossing was evaluated
};

template <bool kCrossings = true>
__device__ inline Cut cut(const Box& c, Point a, Point b) {
    Cut k{};
    int cx = band(a.x, c.min_x, c.max_x), cy = band(a.y, c.min_y, c.max_y);
    const int tx = band(b.x, c.min_x, c.max_x), ty = band(b.y, c.min_y, c.max_y);
    const int sx = tx > cx ? 1 : -1, sy = ty > cy ? 1 : -1;
    bool contact = false;
    while (cx != tx || cy != ty) {
        // The side lines the next x and y steps cross.
        const double x = sx > 0 ? (cx == 0 ? c.min_x : c.max_x) : (cx == 2 ? c.max_x : c.min_x);
        const double y = sy > 0 ? (cy == 0 ? c.min_y : c.max_y) : (cy == 2 ? c.max_y : c.min_y);
        bool step_x = cx != tx, step_y = cy != ty;
        if (step_x && step_y) {
            // x's line comes first along ab when the corner lies on the side
            // of ab that sx * sy names; both at once through the corner.
            const int o = planar::orientation_index(a, b, Point{x, y}) * sx * sy;
            k.computed = true;
            step_x = o >= 0;
            step_y = o <= 0;
        }
        const int from = region_of(cx, cy);
        if (step_x) cx += sx;
        if (step_y) cy += sy;
        const int to = region_of(cx, cy);
        Point at{x, y};
        uint8_t line = kExact;
        if (!(step_x && step_y) && (from == kInside || to == kInside)) {
            k.computed = true;
            if (step_x) {
                if constexpr (kCrossings) at.y = crossing(a.x, a.y, b.x, b.y, x, c.min_y, c.max_y);
                line = kVertical;
            } else {
                if constexpr (kCrossings) at.x = crossing(a.y, a.x, b.y, b.x, y, c.min_x, c.max_x);
                line = kHorizontal;
            }
        }
        // A corner step passes through the corner, which lies in C.
        if (from != kInside && (to == kInside || (step_x && step_y))) {
            k.enters = true;
            k.v = at;
            k.v_line = line;
            contact = true;
        }
        if (to != kInside && (from == kInside || (step_x && step_y))) {
            k.exits = true;
            k.u = at;
            k.u_line = line;
            k.exit_region = int8_t(to);
            contact = true;
        } else if (from != kInside && to != kInside) {
            if (contact) k.after = int8_t(k.after + turn(from, to));
            else k.before = int8_t(k.before + turn(from, to));
        }
    }
    if constexpr (kCrossings)
        if (k.enters && planar::same(k.v, b)) k.v = b;
    return k;
}

// Whether a segment in box b may need a cut that evaluates an orientation
// or a crossing: b meets C and C does not contain b (a box beyond one side
// of C, or in it, holds none).
__device__ __forceinline__ bool may_cut(const Box& c, const Box& b) {
    return b.min_x <= c.max_x && c.min_x <= b.max_x && b.min_y <= c.max_y && c.min_y <= b.max_y &&
           !(b.min_x >= c.min_x && b.max_x <= c.max_x && b.min_y >= c.min_y && b.max_y <= c.max_y);
}

// The stream's state at a stored point: inside C (the last point emitted
// equals it), or in a gap: u emitted last, in region r, the walk since
// turned d regions around C.
struct State {
    Point u;
    int64_t d;
    int8_t r;
    bool gap;
};

__device__ __forceinline__ State start(const Box& c, Point p0) {
    const int r = region(c, p0);
    return {image(c, p0), 0, int8_t(r == kInside ? 0 : r), r != kInside};
}

// The corners a gap in state s passes net before an entry at v from the
// region `turned` regions further, and v: put(p) for each in order, the
// ones equal to the point before left out, v in place of a last corner
// equal to it (so a stored v keeps its bits; the count is entry_count's
// either way). Returns how many it put.
template <class Put>
__device__ uint64_t entry(const Box& c, const State& s, int64_t turned, Point v, Put& put) {
    const int64_t to = s.r + s.d + turned, step = to > s.r ? 1 : -1;
    Point last = s.u;
    uint64_t n = 0;
    for (int64_t k = s.r + step + ((s.r + step) & 1 ? 0 : step); (to - k) * step > 0; k += 2 * step) {
        const Point p = corner(c, k);
        if ((to - k - 2 * step) * step <= 0 && planar::same(p, v)) break;
        if (!planar::same(p, last)) {
            put(p);
            ++n;
        }
        last = p;
    }
    if (!planar::same(v, last)) {
        put(v);
        ++n;
    }
    return n;
}

// entry's count without putting the points.
__device__ __forceinline__ uint64_t entry_count(const Box& c, const State& s, int64_t turned,
                                                Point v) {
    const int64_t to = s.r + s.d + turned;
    const int64_t lo = to < s.r ? to : s.r, hi = to < s.r ? s.r : to;
    const int64_t f = (lo + 1) | 1, l = (hi - 2) | 1;
    const uint64_t corners = l >= f ? uint64_t((l - f) / 2 + 1) : 0;
    if (!corners) return !planar::same(v, s.u);
    const int64_t first = to > s.r ? f : l, last = to > s.r ? l : f;
    return corners - planar::same(corner(c, first), s.u) + !planar::same(v, corner(c, last));
}

// The effect of consecutive stored segments on the stream, whatever state
// it starts in (the start's inside or not follows from its first point):
// with sets, the state after is `out`, else the start's with d +=
// turned; count points are emitted, besides, with enters, the corners and
// entry `v` of its first entry, which depend on the start's gap: the walk
// turns `turned` regions before it.
struct Span {
    State out;
    Point v;
    int64_t turned;
    uint64_t count;
    bool enters, sets;
};

__device__ __forceinline__ Span far_span(int64_t turned) {
    Span s{};
    s.turned = turned;
    return s;
}

// Segment ab's span, from its cut.
__device__ inline Span span_of(const Cut& k, Point a, Point b, bool a_in) {
    Span s{};
    s.sets = a_in || k.enters;
    s.enters = !a_in && k.enters;
    s.v = k.v;
    s.turned = k.before;
    if (!s.sets) return s;
    const Point before = a_in ? a : k.v;
    if (k.exits) {
        s.out = {k.u, int64_t(k.after), k.exit_region, true};
        s.count = !planar::same(k.u, before);
    } else {
        s.out = {b, 0, 0, false};
        s.count = !planar::same(b, before);
    }
    return s;
}

// The points span b emits after state s, and the state after it.
__device__ __forceinline__ uint64_t count_after(const Box& c, const State& s, const Span& b) {
    return b.count + (b.enters ? entry_count(c, s, b.turned, b.v) : 0);
}
__device__ __forceinline__ State after(const State& s, const Span& b) {
    if (b.sets) return b.out;
    State t = s;
    t.d += b.turned;
    return t;
}

// Span a then span b.
__device__ inline Span then(const Box& c, const Span& a, const Span& b) {
    if (!a.sets) {
        Span r = b;
        r.turned = a.turned + b.turned;
        return r;
    }
    Span r = a;
    r.count = a.count + count_after(c, a.out, b);
    r.out = after(a.out, b);
    return r;
}

// Emits segment ab's points after state s (cut k) and advances s.
template <class Put>
__device__ void emit(const Box& c, const Cut& k, Point a, Point b, State& s, Put& put) {
    Point last = a;
    if (s.gap) {
        if (!k.enters) {
            s.d += k.before;
            return;
        }
        entry(c, s, k.before, k.v, put);
        last = k.v;
    }
    if (k.exits) {
        if (!planar::same(k.u, last)) put(k.u);
        s = {k.u, int64_t(k.after), k.exit_region, true};
    } else {
        if (!planar::same(b, last)) put(b);
        s = {b, 0, 0, false};
    }
}

// Emits the closing of a ring whose point 0 lies outside C: the corners of
// its last gap and q0.
template <class Put>
__device__ __forceinline__ void close(const Box& c, const State& s, Point q0, Put& put) {
    if (s.gap) entry(c, s, 0, q0, put);
}

// Q's point count from the stream's: none below three.
__device__ __forceinline__ uint64_t kept(uint64_t stream) { return stream < 3 ? 0 : stream; }

}  // namespace clip

// Q of ring[0..n) clipped to c in one thread: its point count, its points
// put to emit(planar::Point) in order (a caller that writes them calls it
// only for a ring with points). ring[i] is stored point i.
template <class Ring, class Emit>
__device__ uint64_t clip_ring(const Ring& ring, uint64_t n, const Box& c, Emit& emit) {
    using clip::Point;
    if (n < 2 || !clip::open(c)) return 0;
    const Point p0 = ring[0];
    const clip::State first = clip::start(c, p0);
    // The stream with consecutive equal points left out; the last point is
    // held back and q0 written in its place.
    struct Held {
        Emit& emit;
        Point last;
        uint64_t count;
        __device__ void operator()(Point p) {
            if (count) emit(last);
            last = p;
            ++count;
        }
    } put{emit, first.u, 1};
    clip::State s = first;
    Point a = p0;
    int ra = clip::region(c, a);
    for (uint64_t i = 1; i < n; ++i) {
        const Point b = i + 1 == n ? p0 : ring[i];
        const int rb = clip::region(c, b);
        if (ra == clip::kInside && rb == clip::kInside) {
            if (!clip::planar::same(b, a)) put(b);
        } else if (ra != rb) {
            clip::emit(c, clip::cut(c, a, b), a, b, s, put);
        }
        a = b;
        ra = rb;
    }
    clip::close(c, s, first.u, put);
    const uint64_t count = clip::kept(put.count);
    if (count) emit(first.u);
    return count;
}

#endif

}  // namespace cugeo_geometry_cuda::segments
