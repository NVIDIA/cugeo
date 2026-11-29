// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// For filter distance m (Filter::minimum), an anchor at least 3m from its
// predecessor is kept for every entry state:
// a dropped predecessor is within m of the last kept point, so the triangle
// inequality leaves more than m to the anchor. For finite points and
// m in [2^-400, 2^400], rounding is far below this margin.
#include "buffer_internal.cuh"

#include "../fragments/persistent_lanes.cuh"

#include <algorithm>
#include <cmath>

namespace cugeo_geometry_cuda::buffer::detail {
namespace {

__device__ uint64_t item_count(const Slot& slot) {
    switch (slot.kind) {
        case kPoint: return 1;
        case kCopy: return slot.n;
        case kRing: return slot.first - 1;
        case kLine: return slot.first + slot.second - 2;
        default: return 0;
    }
}

// Item k of a slot, in its curve's order: a ring's joins at s_0 (after
// s_(n-2)), s_1, ..., s_(n-2); a line's left joins along its forward
// simplification a, the end at a_(p-1), the left joins back along its back
// simplification b (b_(k-2) down to b_1), the end at b_0; a point's
// circle; a copied ring's vertices.
__device__ curve::Piece item_piece(const Slot& slot, uint64_t k, const Point* deduplicated,
                                   const Point* simplified, const curve::Arcs& arcs) {
    switch (slot.kind) {
        case kPoint: return curve::circle(slot.center, arcs);
        case kCopy: return curve::copy(deduplicated[slot.in + k]);
        case kRing: {
            const Point* s = simplified + slot.out;
            const Point before = s[k == 0 ? slot.first - 2 : k - 1];
            return curve::join(before, s[k], s[k + 1], slot.side, arcs);
        }
        case kLine: {
            const Point* a = simplified + slot.out;  // forward side
            const Point* b = a + slot.n;             // back side
            const uint64_t p = slot.first, q = slot.second;
            if (k + 2 < p) return curve::join(a[k], a[k + 1], a[k + 2], curve::kLeft, arcs);
            if (k + 2 == p) return curve::line_end(a[p - 2], a[p - 1], arcs);
            const uint64_t j = k - (p - 1);
            if (j + 2 < q)
                return curve::join(b[q - 1 - j], b[q - 2 - j], b[q - 3 - j], curve::kLeft, arcs);
            return curve::line_end(b[1], b[0], arcs);
        }
        default: return {};
    }
}

__global__ void item_counts_kernel(const Slot* slots, uint64_t count, uint64_t* items) {
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s <= count;
         s += uint64_t(gridDim.x) * blockDim.x)
        items[s] = s == count ? 0 : item_count(slots[s]);
}

struct ItemPass {
    const Slot* slots;
    uint64_t slot_count;
    const uint64_t* item_begin;
    uint64_t items;
    const Point* deduplicated;
    const Point* simplified;
    curve::Arcs arcs;

    __device__ curve::Piece piece(uint64_t i) const {
        const uint64_t s = last_at_most(item_begin, slot_count, i);
        return item_piece(slots[s], i - item_begin[s], deduplicated, simplified, arcs);
    }
};

// Every item's candidate count (counts[items] = 0).
__global__ void plan_kernel(ItemPass pass, uint64_t* counts) {
    for (uint64_t i = segments::thread_index(); i <= pass.items; i += segments::thread_count())
        counts[i] = i == pass.items ? 0 : curve::count(pass.piece(i));
}

// A thread per candidate: its item by search over the placed counts, and
// the item's piece computed again (a pure function of the item: the bits
// plan counted).
__global__ void generate_kernel(ItemPass pass, const uint64_t* offsets, uint64_t candidates,
                                Point* points) {
    for (uint64_t e = segments::thread_index(); e < candidates; e += segments::thread_count()) {
        const uint64_t i = last_at_most(offsets, pass.items, e);
        points[e] = curve::candidate(pass.piece(i), pass.arcs.r, e - offsets[i]);
    }
}

__global__ void slot_begin_kernel(uint64_t slot_count, const uint64_t* item_begin,
                                  const uint64_t* offsets, uint64_t* slot_begin) {
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s <= slot_count;
         s += uint64_t(gridDim.x) * blockDim.x)
        slot_begin[s] = offsets[item_begin[s]];
}

__device__ bool finite(Point p) { return isfinite(p.x) && isfinite(p.y); }

struct Filter {
    const Slot* slots;
    uint64_t slot_count;
    Candidates c;
    double minimum;  // m, the vertex filter's distance
    bool anchors;    // minimum in [2^-400, 2^400]
    bool banded;     // minimum in [2^-500, 2^500]
    const Point* deduplicated;
    double offset;   // |distance|
    // With `banded` (m^2 normal, its rounding and the squared distances' far
    // below the margins): squared distances whose root rounds below
    // `minimum` (below near) or to at least it (from far on), and the
    // squared reach of a tile's possible entry states (else +inf).
    double near, far;
    double entry;
    // Tiles of 2^shift candidates, each walked from at most `entries` states
    // (valid(): a multiple of 32, at most the width).
    uint32_t shift, entries;
    __device__ uint64_t width() const { return uint64_t(1) << shift; }
};

// !(planar::distance(p, last) < minimum): the same rounded sum of squares, its
// root taken, when banded, only between near and far (sqrt rounds
// monotonically; near is m^2 (1 - 2^-40) and far m^2 (1 + 2^-40), whose
// roots round below and above m with margin). A NaN sum keeps p, as a NaN
// distance does.
__device__ bool apart(const Filter& f, Point p, Point last) {
    const double dx = planar::sub(p.x, last.x), dy = planar::sub(p.y, last.y);
    const double s = planar::add(planar::mul(dx, dx), planar::mul(dy, dy));
    if (f.banded) {
        if (s < f.near) return false;
        if (s >= f.far) return true;
    }
    return !(planar::root(s) < f.minimum);
}

// The filter over [from, to), which holds no anchor, from last kept
// candidate `kept`: the last kept candidate before `to`.
__device__ uint64_t walk(const Filter& f, uint64_t kept, uint64_t from, uint64_t to) {
    Point last = f.c.points[kept];
    for (uint64_t e = from; e < to; ++e) {
        const Point p = f.c.points[e];
        if (apart(f, p, last)) {
            last = p;
            kept = e;
        }
    }
    return kept;
}

__global__ void anchor_kernel(Filter f, uint8_t* anchor) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < f.c.count;
         e += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t s = last_at_most(f.c.slot_begin, f.slot_count, e);
        bool kept = f.slots[s].kind == kCopy || e == f.c.slot_begin[s];
        if (!kept && f.anchors) {
            const Point p = f.c.points[e], q = f.c.points[e - 1];
            kept = finite(p) && finite(q) &&
                   planar::distance(p, q) >= planar::mul(3.0, f.minimum);
        }
        anchor[e] = kept;
    }
}

// The last kept candidate before a tile, until resolve_kernel finds it.
constexpr uint64_t kUnresolved = ~uint64_t(0);

// A hop of resolve_kernel's chain (a dependent load of a tile's record and
// exit) in steps of a lone walk. Calibrated on sm_89: one 2^22-candidate run
// filtered at widths 256 to 4096 fits c + a W + b / W, whose minimum (W near
// 1100) gives 26.
constexpr uint64_t kHop = 26;

// The filter's cost model: the critical path of a run of `longest` tiles of
// `width` after its tile with an anchor, in steps of a lone walk, at cutoff
// r: r tiles walked by one thread (width steps each), the waves of the
// `beyond` entry walks of the tiles past r over `lanes` resident lanes
// (width * wave steps each), and longest - r hops of resolve_kernel's chain
// reading their exits. At r = longest (beyond 0) it is the run walked by one
// thread. choose minimizes it per call; filter_shape takes the width that
// minimizes it over long runs.
__device__ uint64_t run_cost(uint64_t r, uint64_t beyond, uint64_t longest, uint64_t lanes,
                             uint64_t wave, uint64_t width) {
    return width * r + width * wave * ((beyond + lanes - 1) / lanes) + kHop * (longest - r);
}

// A tile [a, b): `anchor`, 1 + the offset of its last anchor (its exit then
// depends on no entry state), else 0; `entries`, the entry states a - 1 down
// to a - entries that its walks may start from (1 with an anchor); `run`,
// with an anchor the number of tiles without one after it, else how many
// tiles after the last tile with one it lies; `entry`, its entry state (the
// last kept candidate before a) or kUnresolved.
struct Tile {
    uint32_t entries, anchor;
    uint64_t run, entry;
};

// The entry walks a call may run: work[j], the lanes that would walk the
// tiles lying (2^j, 2^(j+1)] tiles after their run's tile with an anchor
// (32 per warp of states); longest, the most tiles without an anchor after
// one with; cutoff, the run position beyond which tiles are walked from
// their entry states.
struct Budget {
    unsigned long long work[64], longest, cutoff;
};
constexpr uint64_t kBudgetTiles = (sizeof(Budget) + sizeof(Tile) - 1) / sizeof(Tile);

// A warp per tile. State j (the last kept candidate before a) is possible
// only when no anchor lies in (j, a) and every candidate there lies within m
// of p_j, so within 2m of p_{a-1}: entries counts the states down from a - 1
// that pass that test with `entry`'s margin (unbanded, every state after the
// last anchor), at most f.entries. A state the test misses is walked
// by resolve_kernel, so the count bounds work only. Zeroes the budget's
// sums.
__global__ void tile_kernel(Filter f, const uint8_t* anchor, uint64_t tiles, Tile* out,
                            Budget* budget) {
    if (segments::thread_index() < 64) budget->work[segments::thread_index()] = 0;
    if (segments::thread_index() == 64) budget->longest = 0;
    const unsigned lane = threadIdx.x % 32;
    for (uint64_t t = segments::thread_index() / 32; t < tiles;
         t += segments::thread_count() / 32) {
        const uint64_t a = t << f.shift, b = min(a + f.width(), f.c.count);
        uint32_t last = 0;
        for (uint64_t e = a + lane; e < b; e += 32)
            if (anchor[e]) last = uint32_t(e - a + 1);
        for (int o = 16; o > 0; o /= 2) last = max(last, __shfl_xor_sync(~0u, last, o));
        uint32_t entries = 1;
        if (!last) {
            const Point q = f.c.points[a - 1];
            for (uint64_t top = a - 1; entries < f.entries; top -= 32) {
                const uint64_t j = top - 1 - lane;
                bool inside = top > lane && !anchor[j + 1];
                if (inside && f.banded) {
                    const Point p = f.c.points[j];
                    const double dx = planar::sub(p.x, q.x), dy = planar::sub(p.y, q.y);
                    inside = planar::add(planar::mul(dx, dx), planar::mul(dy, dy)) < f.entry;
                }
                const unsigned outside = __ballot_sync(~0u, !inside);
                entries += outside ? __ffs(outside) - 1 : 32;
                if (outside) break;
            }
            entries = min(entries, f.entries);
        }
        if (lane == 0) out[t] = {entries, last, 0, kUnresolved};
    }
}

// A warp per tile with an anchor: the run of tiles without one after it,
// each tile's place in it and the work of walking it from its entries.
__global__ void run_kernel(Tile* tiles_of, uint64_t tiles, Budget* budget) {
    const unsigned lane = threadIdx.x % 32;
    for (uint64_t h = segments::thread_index() / 32; h < tiles;
         h += segments::thread_count() / 32) {
        if (!tiles_of[h].anchor) continue;
        uint64_t n = 0;
        for (uint64_t first = h + 1;; first += 32) {
            const uint64_t u = first + lane;
            const unsigned stops = __ballot_sync(~0u, u >= tiles || tiles_of[u].anchor);
            const unsigned inside = stops ? __ffs(stops) - 1 : 32;
            if (lane < inside) {
                const uint64_t d = u - h;
                tiles_of[u].run = d;
                if (d > 1)
                    atomicAdd(&budget->work[63 - __clzll(d - 1)],
                              (tiles_of[u].entries + 31ull) / 32 * 32);
            }
            n += inside;
            if (stops) break;
        }
        if (lane == 0) {
            tiles_of[h].run = n;
            atomicMax(&budget->longest, n);
        }
    }
}

// The cutoff: tiles at most R after their run's tile with an anchor are
// walked by one thread, and those beyond it from each entry state, for the
// R in {2^k} below `longest` of least run_cost (the greatest of equal cost),
// or `longest` (no entry walks) unless that cost is below the run walked by
// one thread. Called by a whole warp; every lane returns it.
__device__ uint64_t choose(const Budget* budget, uint64_t lanes, uint64_t wave, uint64_t width) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned long long longest = budget->longest;
    const unsigned long long low = budget->work[2 * lane], high = budget->work[2 * lane + 1];
    unsigned long long above = low + high;
    for (unsigned o = 1; o < 32; o *= 2) {
        const unsigned long long more = __shfl_down_sync(~0u, above, o);
        if (lane + o < 32) above += more;
    }
    unsigned long long best = ~0ull;
    int k = -1;
    const auto weigh = [&](int j, unsigned long long beyond) {
        const unsigned long long r = 1ull << j;
        if (r >= longest) return;
        const unsigned long long cost = run_cost(r, beyond, longest, lanes, wave, width);
        if (cost < best) {
            best = cost;
            k = j;
        }
    };
    weigh(2 * lane + 1, above - low);
    weigh(2 * lane, above);
    for (unsigned o = 16; o > 0; o /= 2) {
        const unsigned long long other = __shfl_xor_sync(~0u, best, o);
        const int j = __shfl_xor_sync(~0u, k, o);
        if (other < best || (other == best && j > k)) {
            best = other;
            k = j;
        }
    }
    return best < run_cost(longest, 0, longest, lanes, wave, width) ? 1ull << k : longest;
}

// Each block chooses the cutoff (block 0 records it in the budget), then a
// warp per tile and 32 entry states, the tiles of each 32 states
// together: lane k walks tile t from state a - 1 - k (from its last anchor
// in a tile with one) when t lies beyond the cutoff (or, with an anchor,
// its run reaches beyond it), and records the tile's exit state as
// exits[t * f.entries + k] = b - 1 - (the last kept candidate before b).
__global__ void entry_kernel(Filter f, const Tile* tiles_of, Budget* budget, uint64_t tiles,
                             uint64_t lanes, uint64_t wave, uint16_t* exits) {
    __shared__ uint64_t chosen;
    if (threadIdx.x < 32) {
        const uint64_t cutoff = choose(budget, lanes, wave, f.width());
        if (threadIdx.x == 0) chosen = cutoff;
        if (threadIdx.x == 0 && blockIdx.x == 0) budget->cutoff = cutoff;
    }
    __syncthreads();
    const unsigned lane = threadIdx.x % 32;
    const uint64_t cutoff = chosen;
    if (cutoff >= budget->longest) return;
    for (uint64_t w = segments::thread_index() / 32; w < tiles * (f.entries / 32);
         w += segments::thread_count() / 32) {
        const uint64_t t = w % tiles;
        const uint32_t k = uint32_t(w / tiles) * 32 + lane;
        const Tile tile = tiles_of[t];
        const uint32_t entries = tile.run > cutoff ? tile.entries : 0;
        if (k - lane >= entries) continue;
        const uint64_t a = t << f.shift, b = min(a + f.width(), f.c.count);
        const uint64_t from = tile.anchor ? a + tile.anchor - 1 : a - 1 - k;
        const uint64_t kept = walk(f, from, tile.anchor ? from + 1 : a, b);
        if (k < entries) exits[t * f.entries + k] = uint16_t(b - 1 - kept);
    }
}

// choose over `budget` alone, recorded in it (filter_cutoff).
__global__ void cutoff_kernel(Budget* budget, uint64_t lanes, uint64_t wave, uint64_t width) {
    const uint64_t cutoff = choose(budget, lanes, wave, width);
    if (threadIdx.x == 0) budget->cutoff = cutoff;
}

// The entry state of every tile of a run reaching beyond the cutoff, and of
// the tile with an anchor after it: a thread per tile with an anchor
// follows the tiles after it, reading a tile's exit when the tile lies
// beyond the cutoff and its entry state is one its walks cover, else
// walking it.
__global__ void resolve_kernel(Filter f, Tile* tiles_of, const Budget* budget,
                               const uint16_t* exits, uint64_t tiles) {
    const uint64_t cutoff = budget->cutoff;
    for (uint64_t t = segments::thread_index(); t < tiles; t += segments::thread_count()) {
        if (!tiles_of[t].anchor || tiles_of[t].run <= cutoff) continue;
        uint64_t kept = min((t + 1) << f.shift, f.c.count) - 1 - exits[t * f.entries];
        for (uint64_t u = t + 1; u < tiles; ++u) {
            tiles_of[u].entry = kept;
            const Tile tile = tiles_of[u];
            if (tile.anchor) break;
            const uint64_t a = u << f.shift, b = min(a + f.width(), f.c.count);
            const uint64_t k = a - 1 - kept;
            kept = tile.run > cutoff && k < tile.entries ? b - 1 - exits[u * f.entries + k]
                                                         : walk(f, kept, a, b);
        }
    }
}

// From each anchor and each resolved tile start to the next of either:
// kept[e] (scanned later) and, for the stretch that ends its slot, the
// slot's last kept candidate.
__global__ void filter_kernel(Filter f, const uint8_t* anchor, const Tile* tiles_of,
                              uint64_t* kept, uint64_t* slot_last) {
    const auto resolved = [&](uint64_t e) {
        return tiles_of != nullptr && (e & (f.width() - 1)) == 0 &&
               tiles_of[e >> f.shift].entry != kUnresolved;
    };
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e <= f.c.count;
         e += uint64_t(gridDim.x) * blockDim.x) {
        if (e == f.c.count) {
            kept[e] = 0;
            continue;
        }
        if (!anchor[e] && !resolved(e)) continue;
        const uint64_t s = last_at_most(f.c.slot_begin, f.slot_count, e);
        const uint64_t end = f.c.slot_begin[s + 1];
        uint64_t last_index = e, i = e + 1;
        if (anchor[e]) {
            kept[e] = 1;
        } else {
            last_index = tiles_of[e >> f.shift].entry;
            i = e;
        }
        Point last = f.c.points[last_index];
        for (; i < end && !anchor[i] && (i == e || !resolved(i)); ++i) {
            const Point p = f.c.points[i];
            const bool keep = apart(f, p, last);
            kept[i] = keep;
            if (keep) {
                last = p;
                last_index = i;
            }
        }
        if (i == end) slot_last[s] = last_index;
    }
}

// Whether a ring slot's curve is inverted: its kept candidates of [b, e),
// then the closing point when `closed`.
__device__ bool inverted(const Filter& f, const Slot& slot, const uint64_t* rank, uint64_t b,
                         uint64_t e, bool closed) {
    curve::Inversion<const Point*> probe(f.deduplicated + slot.in, slot.n, f.offset);
    for (uint64_t i = b; i < e && !probe.far; ++i)
        if (rank[i + 1] != rank[i]) probe.push(f.c.points[i]);
    if (closed) probe.push(f.c.points[b]);
    return !probe.far;
}

// Points of each curve: the kept candidates and the closing point (the
// first kept one, unless the last equals it; not for a copied ring), none
// for an inverted ring curve or below 2.
__global__ void curve_counts_kernel(Filter f, const uint64_t* rank, const uint64_t* slot_last,
                                    uint64_t* counts) {
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s <= f.slot_count;
         s += uint64_t(gridDim.x) * blockDim.x) {
        if (s == f.slot_count) {
            counts[s] = 0;
            continue;
        }
        const Slot& slot = f.slots[s];
        const uint64_t b = f.c.slot_begin[s], e = f.c.slot_begin[s + 1];
        uint64_t count = 0;
        if (e > b) {
            count = rank[e] - rank[b];
            const bool closed =
                slot.kind != kCopy && !planar::same(f.c.points[b], f.c.points[slot_last[s]]);
            count += closed;
            if (slot.kind == kRing && curve::may_invert(slot.n, f.offset, count) &&
                inverted(f, slot, rank, b, e, closed))
                count = 0;
        }
        counts[s] = count < 2 ? 0 : count;
    }
}

__global__ void place_kernel(Filter f, const uint64_t* rank, const uint64_t* offsets,
                             double* xy) {
    for (uint64_t e = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < f.c.count;
         e += uint64_t(gridDim.x) * blockDim.x) {
        if (rank[e + 1] == rank[e]) continue;
        const uint64_t s = last_at_most(f.c.slot_begin, f.slot_count, e);
        const uint64_t count = offsets[s + 1] - offsets[s];
        if (!count) continue;
        const uint64_t k = rank[e] - rank[f.c.slot_begin[s]];
        const uint64_t at = offsets[s] + (f.slots[s].reverse ? count - 1 - k : k);
        const Point p = f.c.points[e];
        xy[2 * at] = p.x;
        xy[2 * at + 1] = p.y;
    }
}

__global__ void close_kernel(Filter f, const uint64_t* rank, const uint64_t* offsets,
                             double* xy) {
    for (uint64_t s = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; s < f.slot_count;
         s += uint64_t(gridDim.x) * blockDim.x) {
        const uint64_t b = f.c.slot_begin[s], count = offsets[s + 1] - offsets[s];
        if (!count || count == rank[f.c.slot_begin[s + 1]] - rank[b]) continue;
        const uint64_t at = offsets[s] + (f.slots[s].reverse ? 0 : count - 1);
        const Point p = f.c.points[b];
        xy[2 * at] = p.x;
        xy[2 * at + 1] = p.y;
    }
}

}  // namespace

int write_candidates(const Params& params, const Slot* slots, uint64_t slot_count,
                     const Point* deduplicated, const Point* simplified, Candidates& out,
                     Scope& scope) {
    Workspace& workspace = scope.workspace();
    const cudaStream_t stream = workspace.stream;
    out = {};
    out.slot_begin = scope.get<uint64_t>(slot_count + 1);
    Scope items(workspace);
    auto* item_begin = items.get<uint64_t>(slot_count + 1);
    item_counts_kernel<<<grid(slot_count + 1), kThreads, 0, stream>>>(slots, slot_count,
                                                                       item_begin);
    ++workspace.launches;
    uint64_t item_total = 0;
    int status = int(cudaGetLastError());
    if (status == 0) status = exclusive_sum(item_begin, slot_count + 1, workspace, item_total);
    if (status != 0) return status;
    const auto arcs = curve::make_arcs(params.distance, params.quadrant_segments);
    const ItemPass pass{slots, slot_count, item_begin, item_total, deduplicated, simplified, arcs};
    auto* offsets = items.get<uint64_t>(item_total + 1);
    plan_kernel<<<grid(item_total + 1), kThreads, 0, stream>>>(pass, offsets);
    ++workspace.launches;
    if ((status = int(cudaGetLastError())) != 0 ||
        (status = exclusive_sum(offsets, item_total + 1, workspace, out.count)) != 0)
        return status;
    out.points = scope.get<Point>(out.count);
    generate_kernel<<<grid(out.count), kThreads, 0, stream>>>(pass, offsets, out.count,
                                                              out.points);
    slot_begin_kernel<<<grid(slot_count + 1), kThreads, 0, stream>>>(slot_count, item_begin,
                                                                     offsets, out.slot_begin);
    workspace.launches += 2;
    return int(cudaGetLastError());
}

namespace {

int filter_curves(const Params& params, const Slot* slots, uint64_t slot_count,
                  const Candidates& candidates, const Point* deduplicated, uint64_t* curve_points,
                  double** xy, uint64_t* points, FilterShape shape, const FilterDevice& device,
                  Workspace& workspace) {
    const cudaStream_t stream = workspace.stream;
    const double offset = std::fabs(params.distance);
    const double minimum = planar::mul(offset, curve::kFilterFactor);
    const bool anchors = minimum >= 0x1p-400 && minimum <= 0x1p400;
    const bool banded = minimum >= 0x1p-500 && minimum <= 0x1p500;
    const double square = minimum * minimum;
    const Filter f{slots,
                   slot_count,
                   candidates,
                   minimum,
                   anchors,
                   banded,
                   deduplicated,
                   offset,
                   square * (1 - 0x1p-40),
                   square * (1 + 0x1p-40),
                   banded ? 4 * square * (1 + 0x1p-20) : INFINITY,
                   uint32_t(__builtin_ctz(shape.width)),
                   shape.entries};
    const uint64_t tiles = (candidates.count + shape.width - 1) / shape.width;
    const uint64_t lanes = device.lanes, wave = device.wave;
    int status = 0;
    // Every tile has an entry state, so a cutoff costs at least width
    // (1 + wave) (run_cost) and entry walks can pay only for a run of more
    // than 1 + wave tiles, which needs more than 2 + wave tiles.
    const bool walks = tiles > 2 + wave;
    Scope scope(workspace);
    auto* anchor = scope.get<uint8_t>(candidates.count);
    Tile* tiles_of = walks ? scope.get<Tile>(tiles + kBudgetTiles) : nullptr;
    auto* budget = walks ? reinterpret_cast<Budget*>(tiles_of + tiles) : nullptr;
    // The tiles' exits (2 bytes per tile and entry state, at most 2 per
    // candidate with entries at most the width) take rank's bytes, which
    // filter_kernel writes after resolve_kernel's last read.
    auto* rank = scope.get<uint64_t>(
        walks ? std::max(candidates.count + 1, (tiles * shape.entries * sizeof(uint16_t) + 7) / 8)
              : candidates.count + 1);
    auto* exits = reinterpret_cast<uint16_t*>(rank);
    auto* slot_last = scope.get<uint64_t>(slot_count);
    if (candidates.count) {
        anchor_kernel<<<grid(candidates.count), kThreads, 0, stream>>>(f, anchor);
        ++workspace.launches;
    }
    if (walks) {
        tile_kernel<<<grid(32 * tiles), kThreads, 0, stream>>>(f, anchor, tiles, tiles_of,
                                                               budget);
        run_kernel<<<grid(32 * tiles), kThreads, 0, stream>>>(tiles_of, tiles, budget);
        entry_kernel<<<grid(std::min(uint64_t(shape.entries) * tiles, lanes)), kThreads, 0,
                       stream>>>(f, tiles_of, budget, tiles, lanes, wave, exits);
        resolve_kernel<<<grid(tiles), kThreads, 0, stream>>>(f, tiles_of, budget, exits, tiles);
        workspace.launches += 4;
    }
    filter_kernel<<<grid(candidates.count + 1), kThreads, 0, stream>>>(f, anchor, tiles_of, rank,
                                                                       slot_last);
    ++workspace.launches;
    if ((status = int(cudaGetLastError())) != 0 ||
        (status = exclusive_sum(rank, candidates.count + 1, workspace)) != 0)
        return status;
    curve_counts_kernel<<<grid(slot_count + 1), kThreads, 0, stream>>>(f, rank, slot_last,
                                                                       curve_points);
    ++workspace.launches;
    if ((status = int(cudaGetLastError())) != 0 ||
        (status = exclusive_sum(curve_points, slot_count + 1, workspace, *points)) != 0)
        return status;
    *xy = static_cast<double*>(workspace.allocate(2 * sizeof(double) * (*points ? *points : 1)));
    if (candidates.count) {
        place_kernel<<<grid(candidates.count), kThreads, 0, stream>>>(f, rank, curve_points, *xy);
        ++workspace.launches;
    }
    if (slot_count) {
        close_kernel<<<grid(slot_count), kThreads, 0, stream>>>(f, rank, curve_points, *xy);
        ++workspace.launches;
    }
    return int(cudaGetLastError());
}

}  // namespace

bool valid(FilterShape shape) {
    return shape.width >= 32 && shape.width <= 32768 && (shape.width & (shape.width - 1)) == 0 &&
           shape.entries >= 32 && shape.entries % 32 == 0 && shape.entries <= shape.width;
}

int filter_device(FilterDevice& out) {
    int device = 0, ratio = 0, status = 0;
    uint64_t lanes = UINT64_MAX;
    if ((status = int(cudaGetDevice(&device))) != 0 ||
        (status = int(cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio,
                                             device))) != 0 ||
        (status = cugeo_geometry_cuda::fragments::fold_resident_lanes(entry_kernel, kThreads, &lanes)) != 0)
        return status;
    out.lanes = std::max<uint64_t>(1, lanes);
    // The FP64 throughput ratio estimates the cost of resident entry walks
    // relative to a lone walk limited by memory latency.
    out.wave = uint64_t(std::max(1, ratio / 16));
    out.shape = filter_shape(out.lanes, out.wave);
    return valid(out.shape) ? 0 : int(cudaErrorInvalidValue);
}

FilterShape filter_shape(uint64_t lanes, uint64_t wave) {
    // run_cost of a long run of N candidates (N / W tiles, entries = W) at a
    // small cutoff: N W wave / lanes for the waves of entry walks and kHop N
    // / W for the hops; it is least at W = sqrt(kHop lanes / wave), N
    // cancelling, taken to the nearest power of two in [32, 32768]. The r
    // tiles walked alone and filter_kernel's stretch from a resolved tile
    // start, W steps each, do not grow with N; choose weighs them per call.
    // Entries = W, the most valid() allows: a tile entered further back is
    // walked alone on the critical path.
    const double balance = double(kHop) * double(std::max<uint64_t>(1, lanes)) /
                           double(std::max<uint64_t>(1, wave));
    const int shift = std::clamp(int(std::lround(0.5 * std::log2(balance))), 5, 15);
    return {1u << shift, 1u << shift};
}

int filter_cutoff(const uint64_t* work, uint64_t longest, const FilterDevice& device,
                  Workspace& workspace, uint64_t& cutoff) {
    Budget host{};
    std::copy(work, work + 64, host.work);
    host.longest = longest;
    Scope scope(workspace);
    auto* budget = reinterpret_cast<Budget*>(scope.get<Tile>(kBudgetTiles));
    int status = 0;
    if ((status = int(cudaMemcpyAsync(budget, &host, sizeof host, cudaMemcpyHostToDevice,
                                      workspace.stream))) != 0)
        return status;
    cutoff_kernel<<<1, 32, 0, workspace.stream>>>(budget, std::max<uint64_t>(1, device.lanes),
                                                 device.wave, device.shape.width);
    ++workspace.launches;
    if ((status = int(cudaGetLastError())) != 0) return status;
    workspace.download(&cutoff, &budget->cutoff, sizeof cutoff);
    return 0;
}

int write_curves(const Params& params, const Slot* slots, uint64_t slot_count,
                 const Candidates& candidates, const Point* deduplicated,
                 uint64_t* curve_points, double** xy, uint64_t* points, Workspace& workspace) {
    // At most 3 tiles of the narrowest shape take no entry walks whatever
    // the device, so the device is queried only beyond them.
    FilterDevice device{1, 1, {32, 32}};
    if (candidates.count > 3 * 32)
        if (const int status = filter_device(device)) return status;
    return filter_curves(params, slots, slot_count, candidates, deduplicated, curve_points, xy,
                         points, device.shape, device, workspace);
}

int write_curves(const Params& params, const Slot* slots, uint64_t slot_count,
                 const Candidates& candidates, const Point* deduplicated,
                 uint64_t* curve_points, double** xy, uint64_t* points, FilterShape shape,
                 Workspace& workspace) {
    if (!valid(shape)) return int(cudaErrorInvalidValue);
    FilterDevice device{};
    if (const int status = filter_device(device)) return status;
    return filter_curves(params, slots, slot_count, candidates, deduplicated, curve_points, xy,
                         points, shape, device, workspace);
}

}  // namespace cugeo_geometry_cuda::buffer::detail
