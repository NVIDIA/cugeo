// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: clip_count, clip_write and release (ring_clip.cuh). The batch's
// segments, item after item, are cut into pieces of equal length, a warp
// each. A warp walks its part of each item in order: the item's groups of
// chunks a lane each, then the chunks of a group that is not far, then the
// segments of a chunk that is not far a lane each, their spans combined by
// a warp scan. A group or chunk is far when its box lies strictly beyond
// one side of C, it has no NaN, and so does the point after it: all its
// segments then stay in the three regions beyond that side, emit nothing
// and turn the stream by its end points' regions.
// clip_count: per piece, the points of each item that lies in it, else
// the spans of its first and last parts; then a thread per longer item
// runs its parts' spans in order for its points and each later part's
// starting state and point. clip_write walks the pieces again, each part
// from its state, a lane writing its segment's points at their place.
// Does not own: the clip (ring_clip.cuh) or the ring facts.

#include "ring_clip.cuh"

#include "primitives.cuh"

#include <cub/warp/warp_scan.cuh>

#include <algorithm>

namespace cugeo_geometry_cuda::segments {
namespace {

using clip::Cut;
using clip::Point;
using clip::Span;
using clip::State;

constexpr unsigned kFull = 0xffffffffu;
constexpr int kWarps = kThreads / 32;
// The shortest piece (unless the batch names one), and the pieces per
// resident warp a long batch is cut into.
constexpr uint64_t kMinPiece = 256;
constexpr uint64_t kPiecesPerWarp = 16;

// A piece's parts of the items that cross its ends: `head`, of the item
// that began in an earlier piece, starting in state `in` at point `at` of
// its item's points; `tail`, of the item that ends in a later piece.
struct Part {
    Span head, tail;
    State in;
    uint64_t at;
};

struct Item {
    RingView view;
    const RingFacts* facts;
    uint64_t begin, n, chunk0;
    Box c;
    // Point j of the ring as clipped: stored point n - 1 is read as point 0.
    __device__ Point point(uint64_t j) const {
        return view.point(begin + (j + 1 == n ? 0 : j));
    }
};

__device__ Item item_of(const ClipBatch& batch, uint64_t i) {
    const ClipItem it = batch.items[i];
    const RingView view = view_of(batch.columns.column[it.column]);
    const RingFacts* facts = &batch.columns.facts[it.column];
    const uint64_t begin = view.begin(it.ring);
    return {view, facts, begin, view.end(it.ring) - begin,
            facts->ring_chunks ? facts->ring_chunks[it.ring] : 0, batch.boxes[it.box]};
}

struct Then {
    Box c;
    __device__ Span operator()(const Span& a, const Span& b) const { return clip::then(c, a, b); }
};

// The spans of the lanes before this one, in lane order (Span{} in lane
// 0), and of all lanes.
__device__ Span scan(const Box& c, const Span& s, Span& all) {
    using Scan = cub::WarpScan<Span>;
    __shared__ typename Scan::TempStorage storage[kWarps];
    Span before;
    Scan(storage[threadIdx.x / 32]).ExclusiveScan(s, before, Then{c}, all);
    return (threadIdx.x & 31) == 0 ? Span{} : before;
}

// The turn of a unit of segments [s, e) beyond one side of C (its box with
// no NaN, and its end point e strictly beyond that side), else false.
__device__ bool far(const Item& it, const Box& box, bool nan, uint64_t s, uint64_t e,
                    int64_t& turned) {
    if (nan) return false;
    const Box& c = it.c;
    const Point b = it.point(e);
    if (!((box.max_x < c.min_x && b.x < c.min_x) || (box.min_x > c.max_x && b.x > c.max_x) ||
          (box.max_y < c.min_y && b.y < c.min_y) || (box.min_y > c.max_y && b.y > c.max_y)))
        return false;
    turned = clip::turn(clip::region(c, it.point(s)), clip::region(c, b));
    return true;
}

// Segments [lo, hi) of the item, a lane a segment, 32 at a time.
template <class Visit>
__device__ void blocks(const Item& it, uint64_t lo, uint64_t hi, Visit& visit) {
    const unsigned lane = threadIdx.x & 31;
    for (uint64_t j = lo; j < hi; j += 32) {
        const uint64_t k = j + lane;
        Span span{};
        Cut cut{};
        Point a{}, b{};
        if (k < hi) {
            a = it.point(k);
            b = it.point(k + 1);
            cut = clip::cut(it.c, a, b);
            span = clip::span_of(cut, a, b, clip::inside(it.c, a));
        }
        visit.block(it.c, span, cut, a, b, k < hi);
    }
}

// Segments [lo, hi) of the item by units of `unit` (its unit index of a
// segment, a unit's segments, box and NaN flag), a lane a unit, 32 at a
// time: the far units' turns, in order with the others' segments walked
// by near(lo, hi).
template <class Unit, class Near, class Visit>
__device__ void units(const Item& it, uint64_t lo, uint64_t hi, const Unit& unit, Near near,
                      Visit& visit) {
    const unsigned lane = threadIdx.x & 31;
    for (uint64_t u = unit.of(lo); lo < hi; u += 32) {
        const uint64_t mine = u + lane;
        const uint64_t s = max(lo, unit.begin(mine)), e = min(hi, unit.end(mine));
        int64_t turned = 0;
        const bool skipped = s < e && far(it, unit.box(mine), unit.nan(mine), s, e, turned);
        unsigned walked = __ballot_sync(kFull, s < e && !skipped);
        using Sum = cub::WarpScan<int64_t>;
        __shared__ typename Sum::TempStorage storage[kWarps];
        int64_t before = 0, total = 0;
        Sum(storage[threadIdx.x / 32]).InclusiveSum(skipped ? turned : 0, before, total);
        int64_t applied = 0;
        while (walked) {
            const int l = __ffs(walked) - 1;
            walked &= walked - 1;
            const int64_t upto = __shfl_sync(kFull, before, l);
            visit.turn(upto - applied);
            applied = upto;
            near(__shfl_sync(kFull, s, l), __shfl_sync(kFull, e, l));
        }
        visit.turn(total - applied);
        lo = min(hi, unit.end(u + 31));
    }
}

// The ring's chunks: chunk k holds segments [32 k, 32 k + 32).
struct Chunks {
    const Item& it;
    __device__ uint64_t of(uint64_t j) const { return j / kChunkPoints; }
    __device__ uint64_t begin(uint64_t k) const { return k * kChunkPoints; }
    __device__ uint64_t end(uint64_t k) const { return (k + 1) * kChunkPoints; }
    __device__ Box box(uint64_t k) const { return it.facts->chunk_box[it.chunk0 + k]; }
    __device__ bool nan(uint64_t k) const { return it.facts->chunk_nan[it.chunk0 + k]; }
};

// The column's groups of chunks over the ring: group g holds the ring's
// chunks [32 g - chunk0, 32 g + 32 - chunk0).
struct Groups {
    const Item& it;
    __device__ uint64_t of(uint64_t j) const { return (it.chunk0 + j / kChunkPoints) / kGroupChunks; }
    __device__ uint64_t begin(uint64_t g) const {
        const uint64_t first = g * kGroupChunks;
        return first > it.chunk0 ? (first - it.chunk0) * kChunkPoints : 0;
    }
    __device__ uint64_t end(uint64_t g) const {
        return ((g + 1) * kGroupChunks - it.chunk0) * kChunkPoints;
    }
    __device__ Box box(uint64_t g) const { return it.facts->group_box[g]; }
    __device__ bool nan(uint64_t g) const { return it.facts->group_nan[g]; }
};

// Segments [lo, hi) of the item, by groups and chunks when skip is set.
template <class Visit>
__device__ void walk(const Item& it, uint64_t lo, uint64_t hi, bool skip, Visit& visit) {
    if (!skip) return blocks(it, lo, hi, visit);
    const auto segments = [&](uint64_t s, uint64_t e) { blocks(it, s, e, visit); };
    const auto chunks = [&](uint64_t s, uint64_t e) { units(it, s, e, Chunks{it}, segments, visit); };
    units(it, lo, hi, Groups{it}, chunks, visit);
}

// clip_count's walk: the span of the part walked.
struct Summary {
    Span span{};
    __device__ void turn(int64_t turned) {
        if (span.sets) span.out.d += turned;
        else span.turned += turned;
    }
    __device__ void block(const Box& c, const Span& lane, const Cut&, Point, Point, bool) {
        Span all;
        scan(c, lane, all);
        span = clip::then(c, span, all);
    }
};

// Puts points at xy[2 * at], xy[2 * at + 2], ...; Q's last point, at
// `last`, with q0's bits, whichever piece's warp puts it.
struct Put {
    double* xy;
    uint64_t at, last;
    Point q0;
    __device__ void operator()(Point p) {
        if (at == last) p = q0;
        xy[2 * at] = p.x;
        xy[2 * at + 1] = p.y;
        ++at;
    }
};

// clip_write's walk: the stream's state and its next point's place.
struct Writer {
    State s;
    Put put;
    __device__ void turn(int64_t turned) { s.d += turned; }
    __device__ void block(const Box& c, const Span& lane, const Cut& k, Point a, Point b,
                          bool mine) {
        Span all;
        const Span before = scan(c, lane, all);
        State from = clip::after(s, before);
        Put mine_put = put;
        mine_put.at += clip::count_after(c, s, before);
        if (mine) clip::emit(c, k, a, b, from, mine_put);
        put.at += clip::count_after(c, s, all);
        s = clip::after(s, all);
    }
};

// Q's points from point 0's state and the span of all segments.
__device__ uint64_t total(const Box& c, const State& first, const Span& all) {
    const State last = clip::after(first, all);
    uint64_t n = 1 + clip::count_after(c, first, all);
    if (last.gap) n += clip::entry_count(c, last, 0, first.u);
    return clip::kept(n);
}

// The pieces' parts of the batch's items: piece p holds the batch's
// segments [p * piece, (p + 1) * piece). Calls part(i, lo, hi) for each
// item i with segments in the piece, [lo, hi) its segments there.
template <class Part>
__device__ void parts_of(const ClipBatch& batch, uint64_t p, uint64_t piece, Part part) {
    const uint64_t g0 = p * piece, g1 = min(g0 + piece, batch.segments);
    for (uint64_t i = last_at_most(batch.first, batch.count + 1, g0);;) {
        const uint64_t b = batch.first[i], e = batch.first[i + 1];
        part(i, max(g0, b) - b, min(g1, e) - b, b < g0, e > g1);
        if (e >= g1) break;
        i = last_at_most(batch.first, batch.count + 1, e);
    }
}

__global__ void count_kernel(ClipBatch batch, uint64_t piece, uint64_t pieces, Part* parts,
                             uint64_t* points) {
    const bool lead = (threadIdx.x & 31) == 0;
    for (uint64_t p = thread_index() / 32; p < pieces; p += thread_count() / 32) {
        parts_of(batch, p, piece, [&](uint64_t i, uint64_t lo, uint64_t hi, bool head, bool tail) {
            const Item it = item_of(batch, i);
            Summary sum;
            if (clip::open(it.c)) walk(it, lo, hi, batch.skip, sum);
            if (!lead) return;
            if (head) parts[p].head = sum.span;
            if (tail) parts[p].tail = sum.span;
            if (!head && !tail)
                points[batch.items[i].slot] =
                    clip::open(it.c) ? total(it.c, clip::start(it.c, it.point(0)), sum.span) : 0;
        });
    }
}

// Items over more than one piece: their parts' spans in order.
__global__ void combine_kernel(ClipBatch batch, uint64_t piece, Part* parts, uint64_t* points) {
    for (uint64_t i = thread_index(); i < batch.count; i += thread_count()) {
        const uint64_t b = batch.first[i], e = batch.first[i + 1];
        if (e == b || b / piece == (e - 1) / piece) continue;
        const Item it = item_of(batch, i);
        if (!clip::open(it.c)) {
            points[batch.items[i].slot] = 0;
            continue;
        }
        const State first = clip::start(it.c, it.point(0));
        State s = first;
        uint64_t n = 1;
        for (uint64_t p = b / piece; p <= (e - 1) / piece; ++p) {
            const Span& span = p == b / piece ? parts[p].tail : parts[p].head;
            if (p != b / piece) {
                parts[p].in = s;
                parts[p].at = n;
            }
            n += clip::count_after(it.c, s, span);
            s = clip::after(s, span);
        }
        if (s.gap) n += clip::entry_count(it.c, s, 0, first.u);
        points[batch.items[i].slot] = clip::kept(n);
    }
}

__global__ void write_kernel(ClipBatch batch, uint64_t piece, uint64_t pieces, const Part* parts,
                             const uint64_t* at, double* xy) {
    const bool lead = (threadIdx.x & 31) == 0;
    for (uint64_t p = thread_index() / 32; p < pieces; p += thread_count() / 32) {
        parts_of(batch, p, piece, [&](uint64_t i, uint64_t lo, uint64_t hi, bool head, bool tail) {
            const uint64_t slot = batch.items[i].slot, points = at[slot + 1] - at[slot];
            if (!points) return;
            const Item it = item_of(batch, i);
            const State first = clip::start(it.c, it.point(0));
            Writer w{head ? parts[p].in : first,
                     Put{xy + 2 * at[slot], head ? parts[p].at : 0, points - 1, first.u}};
            if (!head) {
                if (lead) w.put(first.u);
                else ++w.put.at;
            }
            walk(it, lo, hi, batch.skip, w);
            if (!tail && lead) clip::close(it.c, w.s, first.u, w.put);
        });
    }
}

}  // namespace

int clip_count(const ClipBatch& batch, uint64_t* points, ClipPieces& out, Workspace& ws,
               uint64_t* launches) {
    out = ClipPieces{};
    if (batch.segments == 0) return 0;
    uint64_t piece = batch.piece;
    if (piece == 0) {
        int device = 0, sms = 0, threads = 0;
        int status = int(cudaGetDevice(&device));
        if (status == 0)
            status = int(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        if (status == 0)
            status = int(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor,
                                                device));
        if (status) return status;
        const uint64_t target =
            std::max<uint64_t>(1, uint64_t(sms) * uint64_t(threads) / 32 * kPiecesPerWarp);
        piece = std::max(kMinPiece, (batch.segments + target - 1) / target);
    }
    out.piece = piece;
    out.pieces = (batch.segments + piece - 1) / piece;
    out.parts = ws.allocate(out.pieces * sizeof(Part));
    auto* parts = static_cast<Part*>(out.parts);
    count_kernel<<<grid(out.pieces, kWarps), kThreads, 0, ws.stream>>>(batch, piece, out.pieces,
                                                                        parts, points);
    ++*launches;
    int status = int(cudaGetLastError());
    if (status == 0 && out.pieces > 1) {
        combine_kernel<<<grid(batch.count), kThreads, 0, ws.stream>>>(batch, piece, parts, points);
        ++*launches;
        status = int(cudaGetLastError());
    }
    return status;
}

int clip_write(const ClipBatch& batch, const ClipPieces& pieces, const uint64_t* at, double* xy,
               Workspace& ws, uint64_t* launches) {
    if (pieces.pieces == 0) return 0;
    write_kernel<<<grid(pieces.pieces, kWarps), kThreads, 0, ws.stream>>>(
        batch, pieces.piece, pieces.pieces, static_cast<const Part*>(pieces.parts), at, xy);
    ++*launches;
    return int(cudaGetLastError());
}

void release(ClipPieces& pieces, Workspace& ws) {
    if (pieces.parts) ws.release(pieces.parts);
    pieces = ClipPieces{};
}

}  // namespace cugeo_geometry_cuda::segments
