// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the overlay rows' rings as weighted engine curves: which operand
// rings of an output row become its curves (those with points that the
// row's clip box does not drop), whether each is kept whole with
// repeated points removed (segments::copy_distinct) or clipped (a short
// ring in one thread by segments::clip_ring, the longer ones in one batch
// by segments::clip_count and clip_write), its depth delta from
// planar::counterclockwise of the stored ring (the ring facts), and the curves'
// points laid out curve by curve.
// Does not own: the clip box or ring facts (region_overlay_rows.cu),
// the clipper and facts passes (segments/), or the engine.
#include "region_overlay.h"

#include "region_overlay_clip.cuh"
#include "segments/primitives.cuh"
#include "segments/readback.h"
#include "segments/ring_clip.cuh"

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/iterator>

#include <algorithm>
#include <optional>

namespace cugeo_geometry_cuda::overlay {
namespace {

using segments::grid;
using segments::kThreads;
using segments::last_at_most;
using segments::thread_count;
using segments::thread_index;
namespace planar = cugeo_geometry_cuda::geometry::planar;

enum CurveKind : uint8_t { kNone = 0, kWhole = 1, kClipped = 2, kStreamed = 3 };

constexpr unsigned kFull = 0xffffffffu;
constexpr int kWarps = kThreads / 32;
// A curve_rings entry: the ring's index in its operand column, this bit set
// for the right operand's.
constexpr uint64_t kRightRing = uint64_t(1) << 63;

// One engine curve: ring `ring` of operand column `column` (0 left, 1
// right) in output row `row`.
struct CurveRing {
    uint64_t row, ring, points;
    uint32_t column;
    bool shell;
};

__device__ CurveRing curve_ring(const Operands& op, const uint64_t* row_curves,
                                const uint64_t* curve_rings, uint64_t curve) {
    const uint64_t row = last_at_most(row_curves, op.rows + 1, curve);
    const bool left = !(curve_rings[curve] & kRightRing);
    const uint64_t ring = curve_rings[curve] & ~kRightRing;
    const GeometryColumn& z = left ? op.left : op.right;
    const uint64_t* rows = left ? op.left_rows : op.right_rows;
    const uint64_t source_row = rows ? rows[row] : row;
    const uint64_t first_part = z.row_parts[z.operand_rows.offset(source_row, false)];
    const uint64_t part = first_part + last_at_most(z.part_rings + first_part,
                                                    z.row_parts[z.operand_rows.offset(source_row, true)] - first_part + 1,
                                                    ring);
    return {row, ring, z.ring_coordinates[ring + 1] - z.ring_coordinates[ring], left ? 0u : 1u,
            z.part_rings[part] == ring};
}

// The ring's depth change across its edges, from the stored ring: +1 for a
// clockwise shell or a counterclockwise hole (interior on the right).
__device__ int8_t weight_of(const CurveRing& r, const segments::RingFacts& f) {
    const bool ccw = f.ccw[r.ring];
    const bool oriented = r.shell ? !ccw : ccw;
    const int8_t weight = r.column == 0 ? kLeftWeight : kRightWeight;
    return int8_t(oriented ? weight : -weight);
}

struct Facts {
    segments::RingFacts f[2];
};

// A curve's stored ring points, for the one-thread clipper.
struct StoredRing {
    const double* coordinates;
    uint64_t begin;
    __device__ planar::Point operator[](uint64_t i) const {
        return {coordinates[4 * (begin + i)], coordinates[4 * (begin + i) + 1]};
    }
};
__device__ StoredRing stored_ring(const Operands& op, const CurveRing& r) {
    const GeometryColumn& z = r.column == 0 ? op.left : op.right;
    return {z.coordinates, z.ring_coordinates[r.ring]};
}

struct NoEmit {
    __device__ void operator()(planar::Point) const {}
};

// A row's chunks after its first: its row_rings[i + 1] - row_rings[i]
// rings in chunks of per_chunk from its first ring.
struct ExtraChunks {
    const uint64_t* row_rings;
    uint64_t rows, per_chunk;
    __device__ uint64_t operator()(uint64_t i) const {
        const uint64_t rings = i < rows ? row_rings[i + 1] - row_rings[i] : 0;
        return rings > per_chunk ? (rings - 1) / per_chunk : 0;
    }
};

// The curves of the output rows with rings: row i's rings (row_rings[i +
// 1] - row_rings[i] of them: its left operand row's rings, then its
// right's, in stored order) that have stored points and that its clip box,
// when there are clip boxes, does not drop (clip::disjoint). A warp per
// chunk, a ring a lane: warp w < rows takes row w's first chunk, warp
// rows + e the extra chunk e
// (row_extra: ExtraChunks scanned, rows + 1). Chunk p of row i has slot
// row_extra[i] + i + p of counts (warps + 1 slots), in which Count writes
// its curves (0 in the slots no chunk has); otherwise, with counts scanned,
// each chunk writes its curves' curve_rings entries from its slot's count
// on, and row_curves[i] is row i's first slot's (rows + 1).
template <bool Count>
__global__ void select_kernel(Operands op, Facts facts, const clip::Box* clips,
                              const uint64_t* row_rings, const uint64_t* row_extra,
                              uint64_t per_chunk, uint64_t warps, uint64_t* counts,
                              uint64_t* curve_rings, uint64_t* row_curves) {
    const unsigned lane = threadIdx.x & 31;
    if (thread_index() == 0) {
        if (Count) counts[warps] = 0;
        else row_curves[op.rows] = counts[op.rows + row_extra[op.rows]];
    }
    for (uint64_t w = thread_index() >> 5; w < warps; w += thread_count() >> 5) {
        uint64_t row = w, chunk = 0;
        if (w >= op.rows) {
            const uint64_t extra = w - op.rows;
            if (extra >= row_extra[op.rows]) {
                if (Count && lane == 0) counts[w] = 0;
                continue;
            }
            row = last_at_most(row_extra, op.rows + 1, extra);
            chunk = extra - row_extra[row] + 1;
        }
        const uint64_t begin = row_rings[row] + chunk * per_chunk;
        const uint64_t end = min(begin + per_chunk, row_rings[row + 1]);
        uint64_t* slot = counts + row_extra[row] + row + chunk;
        uint64_t at = Count ? 0 : *slot;
        if (!Count && chunk == 0 && lane == 0) row_curves[row] = at;
        uint64_t column_begin = row_rings[row];
        for (uint32_t column = 0; column < 2 && begin < end; ++column) {
            const GeometryColumn& z = column ? op.right : op.left;
            const uint64_t* rows = column ? op.right_rows : op.left_rows;
            const uint64_t source = rows ? rows[row] : row;
            const uint64_t first = z.part_rings[z.row_parts[z.operand_rows.offset(source, false)]];
            const uint64_t column_end =
                column ? row_rings[row + 1]
                       : column_begin +
                             z.part_rings[z.row_parts[z.operand_rows.offset(source, true)]] - first;
            const uint64_t stop = min(column_end, end);
            for (uint64_t base = max(begin, column_begin); base < stop; base += 32) {
                const uint64_t ring = first + (base - column_begin) + lane;
                const bool keep =
                    base + lane < stop &&
                    z.ring_coordinates[ring + 1] != z.ring_coordinates[ring] &&
                    !(clips != nullptr && clip::disjoint(clips[row], facts.f[column].box[ring]));
                const unsigned kept = __ballot_sync(kFull, keep);
                if (!Count && keep)
                    curve_rings[at + __popc(kept & ((1u << lane) - 1))] =
                        ring | (column ? kRightRing : 0);
                at += __popc(kept);
            }
            column_begin = column_end;
        }
        if (Count && lane == 0) *slot = at;
    }
}

// Each curve's kind, weight and points; a ring the batch clips has its
// segments in curve_points until clip_count writes its points.
__global__ void classify_kernel(Operands op, Facts facts, const clip::Box* clips,
                                const uint64_t* row_curves, const uint64_t* curve_rings,
                                uint64_t curves, uint64_t stream_points, uint8_t* kind,
                                uint64_t* curve_points, int8_t* weights) {
    for (uint64_t c = thread_index(); c < curves; c += thread_count()) {
        if (c == 0) curve_points[curves] = 0;
        const CurveRing r = curve_ring(op, row_curves, curve_rings, c);
        const segments::RingFacts& f = facts.f[r.column];
        uint8_t k = kWhole;
        if (clips != nullptr && !clip::covers(clips[r.row], f.box[r.ring]))
            k = r.points <= stream_points ? kStreamed : kClipped;
        uint64_t points = 0;
        if (k == kWhole) {
            points = f.distinct[r.ring];
            if (points < 2) {
                points = 0;
                k = kNone;
            }
        } else if (k == kStreamed) {
            NoEmit none;
            points = segments::clip_ring(stored_ring(op, r), r.points, clips[r.row], none);
        }
        kind[c] = k;
        curve_points[c] = k == kClipped ? r.points - 1 : points;
        weights[c] = points || k == kClipped ? weight_of(r, f) : int8_t(0);
    }
}

// The batch's size: its items (the clipped curves) and their segments.
struct BatchSize {
    uint64_t items, segments;
};
struct ClippedSize {
    const uint8_t* kind;
    const uint64_t* curve_points;
    __device__ BatchSize operator()(uint64_t c) const {
        return kind[c] == kClipped ? BatchSize{1, curve_points[c]} : BatchSize{0, 0};
    }
};
struct AddSizes {
    __device__ BatchSize operator()(const BatchSize& a, const BatchSize& b) const {
        return {a.items + b.items, a.segments + b.segments};
    }
};
struct IsClipped {
    const uint8_t* kind;
    __device__ bool operator()(uint64_t c) const { return kind[c] == kClipped; }
};

// From first[i], the curve of batch item i: items[i], that item's segments
// in first[i] and first[count] = 0 (scanned to the items' offsets after).
__global__ void items_kernel(Operands op, const uint64_t* row_curves, const uint64_t* curve_rings,
                             const uint64_t* curve_points, uint64_t count, uint64_t* first,
                             segments::ClipItem* items) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        if (i == 0) first[count] = 0;
        const uint64_t c = first[i];
        const CurveRing r = curve_ring(op, row_curves, curve_rings, c);
        items[i] = {r.ring, r.row, c, r.column, 0};
        first[i] = curve_points[c];
    }
}

// The whole curves' copies, one item per curve (kNoRing for the others),
// and the weight 0 of a clipped curve without points.
__global__ void whole_items_kernel(Operands op, const uint64_t* row_curves,
                                   const uint64_t* curve_rings, uint64_t curves,
                                   const uint8_t* kind, const uint64_t* curve_points,
                                   segments::CopyItem* items, int8_t* weights) {
    for (uint64_t c = thread_index(); c < curves; c += thread_count()) {
        if (kind[c] == kClipped && curve_points[c + 1] == curve_points[c]) weights[c] = 0;
        if (kind[c] != kWhole) {
            items[c] = {segments::kNoRing, 0, 0, 0};
            continue;
        }
        const CurveRing r = curve_ring(op, row_curves, curve_rings, c);
        items[c] = {r.ring, curve_points[c], r.column, 0};
    }
}

// A ring clipped in one thread, written at its curve's place.
__global__ void streamed_kernel(Operands op, const clip::Box* clips, const uint64_t* row_curves,
                                const uint64_t* curve_rings, uint64_t curves,
                                const uint8_t* kind, const uint64_t* curve_points, double* xy) {
    for (uint64_t c = thread_index(); c < curves; c += thread_count()) {
        if (kind[c] != kStreamed || curve_points[c + 1] == curve_points[c]) continue;
        const CurveRing r = curve_ring(op, row_curves, curve_rings, c);
        double* out = xy + 2 * curve_points[c];
        auto emit = [&](planar::Point p) {
            out[0] = p.x;
            out[1] = p.y;
            out += 2;
        };
        segments::clip_ring(stored_ring(op, r), r.points, clips[r.row], emit);
    }
}

}  // namespace

// Host reads (none without rings): the curve total (to allocate the
// curves), then the curves' point total (to allocate their points), and
// before it, when a referenced ring is longer than stream_points
// (OperandFacts::longest), the count and segments of the rings the batch
// clips (to allocate its items and cut them into pieces). The batch's
// items are the clipped curves alone, each with its curve as its slot, so
// its points land in curve_points and at its curve's place.
int build_curves(const Operands& op, const OperandFacts& facts, const double* clip_doubles,
                 const uint64_t* row_rings, uint64_t rings, Curves& out,
                 region_union::Workspace& ws, uint64_t* launches, uint64_t stream_points,
                 segments::Readback* shared) {
    out = Curves{};
    auto get = [&](uint64_t bytes) { return ws.allocate(bytes ? bytes : 1); };
    auto launched = [&] {
        ++*launches;
        return int(cudaGetLastError());
    };
    const Facts f{{facts.columns.facts[0], facts.columns.facts[1]}};
    const auto* clips = reinterpret_cast<const clip::Box*>(clip_doubles);
    // A row's rings are cut into chunks of per_chunk: the larger of a warp
    // and the rings over the warps the device holds at once, so a row of
    // many rings spreads over the device. Chunk p of every row starts at
    // the same ring of the row, so rows that select one operand row read
    // its rings together.
    uint64_t per_chunk = 0, extra = 0;
    int status = 0;
    if (rings) {
        int device = 0, sms = 0, threads = 0;
        status = int(cudaGetDevice(&device));
        if (status == 0)
            status = int(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        if (status == 0)
            status = int(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor,
                                                device));
        if (status) return status;
        const uint64_t resident = std::max<uint64_t>(1, uint64_t(sms) * uint64_t(threads) / 32);
        per_chunk = std::max<uint64_t>(32, (rings + resident - 1) / resident);
        // The extra chunks number at most rings / per_chunk.
        extra = rings / per_chunk;
    }
    const uint64_t warps = op.rows + extra, slots = warps + 1;
    out.row_curves = static_cast<uint64_t*>(get((op.rows + 1) * sizeof(uint64_t)));
    uint64_t* row_extra = nullptr;
    uint64_t* counts = nullptr;
    if (rings) {
        row_extra = static_cast<uint64_t*>(get((op.rows + 1) * sizeof(uint64_t)));
        counts = static_cast<uint64_t*>(get(slots * sizeof(uint64_t)));
        const cuda::transform_iterator chunks(cuda::counting_iterator<uint64_t>(0),
                                                ExtraChunks{row_rings, op.rows, per_chunk});
        status = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceScan::ExclusiveSum(temp, bytes, chunks, row_extra,
                                                 int64_t(op.rows + 1), ws.stream);
        });
        if (status == 0) {
            select_kernel<true><<<grid(warps, kWarps), kThreads, 0, ws.stream>>>(
                op, f, clips, row_rings, row_extra, per_chunk, warps, counts, nullptr, nullptr);
            status = launched();
        }
        if (status == 0) status = segments::exclusive_sum(counts, slots, ws, out.curves);
    }
    auto release_select = [&] {
        if (counts) ws.release(counts);
        if (row_extra) ws.release(row_extra);
    };
    const uint64_t curves = out.curves;
    if (status == 0 && curves == 0)
        status = int(cudaMemsetAsync(out.row_curves, 0, (op.rows + 1) * sizeof(uint64_t),
                                     ws.stream));
    if (status) {
        release_select();
        return status;
    }
    out.curve_points = static_cast<uint64_t*>(get((curves + 1) * sizeof(uint64_t)));
    out.weights = static_cast<int8_t*>(get(curves));
    if (curves == 0) {
        release_select();
        out.xy = static_cast<double*>(get(0));
        return int(cudaMemsetAsync(out.curve_points, 0, sizeof(uint64_t), ws.stream));
    }
    auto* curve_rings = static_cast<uint64_t*>(get(curves * sizeof(uint64_t)));
    select_kernel<false><<<grid(warps, kWarps), kThreads, 0, ws.stream>>>(
        op, f, clips, row_rings, row_extra, per_chunk, warps, counts, curve_rings,
        out.row_curves);
    status = launched();
    release_select();
    const uint64_t* row_curves = out.row_curves;
    auto* kind = static_cast<uint8_t*>(get(curves));
    if (status == 0) {
        classify_kernel<<<grid(curves), kThreads, 0, ws.stream>>>(
            op, f, clips, row_curves, curve_rings, curves, stream_points, kind, out.curve_points,
            out.weights);
        status = launched();
    }
    // No referenced ring is longer than stream_points: the batch clips none
    // and its size is not read.
    segments::ClipBatch batch{facts.columns, nullptr, nullptr, 0, 0, clips};
    segments::ClipPieces pieces;
    uint64_t* first = nullptr;
    segments::ClipItem* items = nullptr;
    if (status == 0 && clips != nullptr && facts.longest > stream_points) {
        std::optional<segments::Readback> own;
        segments::Readback& read = shared ? *shared : own.emplace(ws);
        static_assert(sizeof(BatchSize) == 2 * sizeof(uint64_t));
        const cuda::transform_iterator sizes(cuda::counting_iterator<uint64_t>(0),
                                               ClippedSize{kind, out.curve_points});
        status = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceReduce::Reduce(temp, bytes, sizes,
                                             reinterpret_cast<BatchSize*>(read.word(0)),
                                             int64_t(curves), AddSizes{}, BatchSize{0, 0},
                                             ws.stream);
        });
        if (status == 0) {
            read.fetch();
            batch.count = read[0];
            batch.segments = read[1];
        }
        if (status == 0 && batch.count) {
            first = static_cast<uint64_t*>(get((batch.count + 1) * sizeof(uint64_t)));
            items = static_cast<segments::ClipItem*>(get(batch.count * sizeof(segments::ClipItem)));
            batch.items = items;
            batch.first = first;
            status = segments::select_if(cuda::counting_iterator<uint64_t>(0), curves,
                                         IsClipped{kind}, first, read.word(0), ws);
            if (status == 0) {
                items_kernel<<<grid(batch.count), kThreads, 0, ws.stream>>>(
                    op, row_curves, curve_rings, out.curve_points, batch.count, first, items);
                status = launched();
            }
            if (status == 0) status = segments::exclusive_sum(first, batch.count + 1, ws);
            if (status == 0)
                status = segments::clip_count(batch, out.curve_points, pieces, ws, launches);
        }
    }
    if (status == 0) status = segments::exclusive_sum(out.curve_points, curves + 1, ws, out.points);
    if (status == 0 && out.points > UINT64_MAX / 16) status = int(cudaErrorMemoryAllocation);
    if (status == 0) out.xy = static_cast<double*>(get(out.points * 16));
    // The whole rings, by a copy item per curve (the others copy nothing).
    if (status == 0) {
        auto* copy_items = static_cast<segments::CopyItem*>(get(curves * sizeof(segments::CopyItem)));
        whole_items_kernel<<<grid(curves), kThreads, 0, ws.stream>>>(
            op, row_curves, curve_rings, curves, kind, out.curve_points, copy_items, out.weights);
        status = launched();
        if (status == 0)
            status = segments::copy_distinct(facts.columns, copy_items, curves, out.xy, ws,
                                             launches);
        ws.release(copy_items);
    }
    if (status == 0 && clips != nullptr) {
        streamed_kernel<<<grid(curves), kThreads, 0, ws.stream>>>(
            op, clips, row_curves, curve_rings, curves, kind, out.curve_points, out.xy);
        status = launched();
    }
    if (status == 0)
        status = segments::clip_write(batch, pieces, out.curve_points, out.xy, ws, launches);
    segments::release(pieces, ws);
    if (items) {
        ws.release(items);
        ws.release(first);
    }
    ws.release(kind);
    ws.release(curve_rings);
    return status;
}

}  // namespace cugeo_geometry_cuda::overlay
