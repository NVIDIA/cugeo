// SPDX-FileCopyrightText: Copyright (c) 1999, Frank Warmerdam
// SPDX-FileCopyrightText: Copyright (c) 2008-2014, Even Rouault <even dot rouault at spatialys.com>
// SPDX-FileCopyrightText: Copyright (c) 2008-2014, Even Rouault <even dot rouault at spatialys dot com>
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// The ring area and the ring containment probe are adapted from GDAL's
// OGRSimpleCurve::get_LinearArea (ogrlinestring.cpp) and
// OGRGeometryFactory::organizePolygons (ogrgeometryfactory.cpp); see
// cugeo-geometry/NOTICE.

#include "filegdb_polygons.h"
#include "region_union_index.cuh"
#include "../geometry/region_region.cuh"
#include "cugeo/geometry/cuda/api.h"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_transform.cuh>

namespace cugeo_geometry_cuda::filegdb {
namespace {
namespace ru = region_union::detail;
namespace rr = geometry::region_region;
using segments::thread_index;
using segments::thread_count;
using segments::grid;
using segments::kThreads;
constexpr uint64_t none = UINT64_MAX;

__global__ void metadata(Output in, const Counts* scanned, uint64_t rows, uint64_t n,
                          uint64_t* row, double* area, uint64_t* key, uint64_t* id,
                          uint64_t* parent, uint8_t* top, uint64_t* ring_work,
                          uint64_t* row_work, uint64_t* exhausted) {
    if (thread_index() == 0) *exhausted = 0;
    for (uint64_t r = thread_index(); r < n; r += thread_count()) {
        uint64_t lo = 0, hi = rows;
        while (hi - lo > 1) {
            const uint64_t mid = lo + (hi - lo) / 2;
            if (scanned[mid].rings <= r) lo = mid; else hi = mid;
        }
        row[r] = lo; id[r] = r; parent[r] = none; top[r] = 0; ring_work[r] = 0; row_work[r] = 0;
        const uint64_t begin = in.ring_coordinates[r], end = in.ring_coordinates[r + 1];
        double sum = 0;
        if (end > begin + 1) {
            const double* xy = in.coordinates;
            sum = __dmul_rn(xy[4 * begin], __dsub_rn(xy[4 * (begin + 1) + 1], xy[4 * (end - 1) + 1]));
            for (uint64_t v = begin + 1; v + 1 < end; ++v)
                sum = __dadd_rn(sum, __dmul_rn(xy[4 * v], __dsub_rn(xy[4 * (v + 1) + 1], xy[4 * (v - 1) + 1])));
            sum = __dadd_rn(sum, __dmul_rn(xy[4 * (end - 1)], __dsub_rn(xy[4 * begin + 1], xy[4 * (end - 2) + 1])));
        }
        area[r] = __dmul_rn(0.5, fabs(sum));
        key[r] = ~uint64_t(__double_as_longlong(area[r]));
    }
}

__global__ void diagonals(const segments::Box* boxes, uint64_t begin, uint64_t count,
                           ru::Point* xy, uint64_t* points, uint64_t* line_of,
                           uint32_t* starts, const uint64_t* source_rows, uint64_t* rows) {
    for (uint64_t i = thread_index(); i <= count; i += thread_count()) {
        points[i] = 2 * i;
        // The first local ring of a source row owns that row's candidate lines;
        // the other slots are empty, keeping row ids bounded by this chunk.
        rows[i] = i == 0 ? 0 : segments::last_at_most(source_rows + begin, count,
                                                     source_rows[begin + i - 1]) + 1;
        if (i == count) continue;
        const auto b = boxes[begin + i];
        xy[2 * i] = {b.min_x, b.min_y}; xy[2 * i + 1] = {b.max_x, b.max_y};
        line_of[2 * i] = line_of[2 * i + 1] = i;
        starts[i] = uint32_t(2 * i);
    }
}

// Adds the outer edges each probe tests to spent and stops once it exceeds
// limit; the answer is then unused.
__device__ bool contained(const geometry::RegionView& view, uint64_t inner, uint64_t outer,
                          uint64_t& spent, uint64_t limit) {
    const uint64_t begin = view.ring_coordinates[inner], end = view.ring_coordinates[inner + 1];
    const uint64_t edges = view.ring_coordinates[outer + 1] - view.ring_coordinates[outer] - 1;
    rr::OrientationSupport support{};
    double previous_x = 0, previous_y = 0;
    for (uint64_t v = begin; v < end; ++v) {
        const double x = geometry::xy(view, v, 0), y = geometry::xy(view, v, 1);
        if (v != begin && x == previous_x && y == previous_y) continue;
        previous_x = x; previous_y = y;
        const auto location = rr::classify_ring<false, true>(view, outer, x, y, support);
        spent += edges;
        if (location != rr::PointLocation::boundary) return location == rr::PointLocation::interior;
        if (spent > limit) return false;
    }
    if (end - begin > 2) {
        previous_x = geometry::xy(view, begin, 0); previous_y = geometry::xy(view, begin, 1);
        for (uint64_t v = begin + 1; v < end; ++v) {
            const double x = geometry::xy(view, v, 0), y = geometry::xy(view, v, 1);
            if (x == previous_x && y == previous_y) continue;
            const double mx = __dmul_rn(__dadd_rn(x, previous_x), 0.5);
            const double my = __dmul_rn(__dadd_rn(y, previous_y), 0.5);
            previous_x = x; previous_y = y;
            const auto location = rr::classify_ring<false, true>(view, outer, mx, my, support);
            spent += edges;
            if (location != rr::PointLocation::boundary) return location == rr::PointLocation::interior;
            if (spent > limit) return false;
        }
    }
    return false;
}

// Each index box the traversal tests, internal or leaf, costs one, so a
// ring's work bounds its traversal. ring_work carries each ring's spent work
// from chunk to chunk and every charge is checked against limits.ring, so a
// ring stops within one probe of that bound. row_work, at the row's first
// ring, receives each ring's work every kPublishedWork charges and at the end
// of each chunk; a ring's unpublished work stays below kPublishedWork plus one
// containment test, so a row stops within that much per ring past
// limits.row. A ring stops once its row, its own work or another row is over
// a bound: the outcome is then exhaustion whatever the order, so it is the
// same in every schedule.
constexpr uint64_t kPublishedWork = uint64_t{1} << 16;
__global__ void refine(geometry::RegionView view, const segments::Box* boxes,
                        const uint64_t* rows, const double* area, uint64_t n,
                        uint64_t candidate_begin, ru::SegmentIndex index, uint64_t* parent,
                        const Counts* scanned, uint64_t* ring_work, uint64_t* row_work, RefineLimits limits,
                        uint64_t* exhausted) {
    for (uint64_t r = thread_index(); r < n; r += thread_count()) {
        const auto source_row = rows[r];
        if (source_row < rows[candidate_begin] ||
            source_row > rows[candidate_begin + index.rows - 1]) continue;
        uint64_t lo = 0, hi = index.rows;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (rows[candidate_begin + mid] < source_row) lo = mid + 1;
            else hi = mid;
        }
        if (lo == index.rows || rows[candidate_begin + lo] != source_row) continue;
        const auto b = boxes[r];
        const auto relative = ru::relative_box(index.row_origin[lo], b.min_x, b.min_y, b.max_x, b.max_y);
        uint64_t best = parent[r], spent = ring_work[r], published = spent;
        bool over = false;
        const auto publish = [&] {
            auto* row_total = reinterpret_cast<unsigned long long*>(row_work + scanned[source_row].rings);
            const auto total = atomicAdd(row_total, (unsigned long long)(spent - published)) +
                               (spent - published);
            published = spent;
            if (total > limits.row) { over = true; *exhausted = 1; }
            else if (*static_cast<volatile uint64_t*>(exhausted)) over = true;
        };
        ru::for_each_segment(index, lo,
            [&](const ru::Box& node) {
                if (over) return false;
                if (++spent > limits.ring) { over = true; *exhausted = 1; return false; }
                if (spent - published >= kPublishedWork) publish();
                return !over && node.min_x <= relative.min_x && node.min_y <= relative.min_y &&
                       node.max_x >= relative.max_x && node.max_y >= relative.max_y;
            }, [&](uint32_t, uint32_t vertex) {
                const uint64_t other = candidate_begin + vertex / 2;
                if (other == r) return;
                const auto tested = [&] {
                    if (rows[other] != rows[r] || area[other] < area[r]) return false;
                    if (best != none && (area[other] > area[best] || (area[other] == area[best] && other > best)))
                        return false;
                    const auto a = boxes[other];
                    return !(a.min_x > b.min_x || a.min_y > b.min_y || a.max_x < b.max_x || a.max_y < b.max_y);
                };
                const bool inside = tested() && contained(view, r, other, spent, limits.ring);
                if (spent > limits.ring) { over = true; *exhausted = 1; return; }
                if (inside) best = other;
                if (spent - published >= kPublishedWork) publish();
            });
        if (!over && spent != published) publish();
        ring_work[r] = spent;
        parent[r] = best;
    }
}

struct RowKey {
    const uint64_t* rows;
    __device__ uint64_t operator()(uint64_t ring) const { return rows[ring]; }
};
struct OwnerKey {
    const uint64_t* owners;
    __device__ uint64_t operator()(uint64_t ring) const { return owners[ring]; }
};

__global__ void ownership(const Counts* scanned, uint64_t rows, const uint64_t* order,
                           const uint64_t* parent, uint8_t* top, uint64_t* owner,
                           uint64_t* key, uint64_t* id) {
    for (uint64_t row = thread_index(); row < rows; row += thread_count()) {
        const auto begin = scanned[row].rings, end = scanned[row + 1].rings;
        for (uint64_t at = begin; at < end; ++at) {
            const uint64_t r = order[at], p = parent[r];
            top[r] = at == begin || p == none || !top[p];
            owner[r] = top[r] ? r : p;
            key[r] = top[r] ? 0 : 1;
            id[r] = r;
        }
    }
}

__global__ void lengths(Output input, const uint64_t* order, const uint8_t* top, uint64_t n,
                         const uint64_t* exhausted, uint64_t* points, uint64_t* parts) {
    for (uint64_t r = thread_index(); r <= n; r += thread_count()) {
        if (r == n) { points[r] = parts[r] = 0; parts[n + 1] = *exhausted; continue; }
        const uint64_t source = order[r];
        points[r] = input.ring_coordinates[source + 1] - input.ring_coordinates[source];
        parts[r] = top[source];
    }
}

__global__ void layout(Column c, const Counts* scanned, Output input, Output output,
                        const uint64_t* order, const uint8_t* top, const uint64_t* parts,
                        uint64_t n) {
    for (uint64_t r = thread_index(); r <= n; r += thread_count()) {
        if (r == n) { output.part_rings[parts[n]] = n; continue; }
        if (top[order[r]]) output.part_rings[parts[r]] = r;
    }
    for (uint64_t row = thread_index(); row <= c.rows; row += thread_count()) {
        const auto p = parts[scanned[row].rings];
        output.row_parts[row] = p;
        if (row == c.rows) continue;
        output.states[row] = input.states[row]; output.dimensions[row] = input.dimensions[row];
        output.families[row] = c.family == 6 || parts[scanned[row + 1].rings] - p > 1 ? 6 : 3;
    }
}

__global__ void coordinates(Output input, Output output, const uint64_t* order,
                             uint64_t rings, uint64_t vertices) {
    for (uint64_t v = thread_index(); v < vertices; v += thread_count()) {
        const uint64_t r = segments::last_at_most(output.ring_coordinates, rings, v);
        const uint64_t source = input.ring_coordinates[order[r]] + v - output.ring_coordinates[r];
        for (unsigned axis = 0; axis < 4; ++axis)
            output.coordinates[4 * v + axis] = input.coordinates[4 * source + axis];
    }
}

int sort(uint64_t* keys, uint64_t* next_keys, uint64_t* ids, uint64_t* next_ids,
         uint64_t n, segments::Workspace& ws) {
    return segments::cub_call(ws, [&](void* tmp, size_t& bytes) {
        return cub::DeviceRadixSort::SortPairs(tmp, bytes, keys, next_keys, ids, next_ids,
                                              int64_t(n), 0, 64, ws.stream);
    });
}
}

int assemble_polygons(const Column& c, const Counts* scanned, Output in, Counts total,
                      Output out, segments::Workspace& workspace, uint64_t& parts,
                      RefineLimits limits, bool& exhausted, uint64_t index_rings) {
    if ((c.family != 3 && c.family != 6) || !index_rings || total.overflow ||
        total.rings > scan_count_limit || total.vertices > UINT64_MAX / 32) return cudaErrorInvalidValue;
    region_union::ScopeWorkspace ws(workspace);
    region_union::Scope scope(ws);
    const uint64_t n = total.rings;
    auto* rows = scope.get<uint64_t>(n);
    auto* area = scope.get<double>(n);
    // parent[n] holds the refinement outcome: nonzero once a bound is exceeded.
    auto* parent = scope.get<uint64_t>(n + 1);
    auto* owner = scope.get<uint64_t>(n);
    auto* top = scope.get<uint8_t>(n);
    auto* keys = scope.get<uint64_t>(n);
    auto* next_keys = scope.get<uint64_t>(n);
    auto* ids = scope.get<uint64_t>(n);
    auto* next_ids = scope.get<uint64_t>(n);
    // Refinement keeps its work in owner and next_keys, unused until the sorts.
    auto* ring_work = owner;
    auto* row_work = next_keys;
    auto* exhausted_word = parent + n;
    metadata<<<grid(n), kThreads, 0, ws.stream>>>(in, scanned, c.rows, n, rows, area, keys, ids, parent, top,
                                                  ring_work, row_work, exhausted_word);
    if (int s = cudaGetLastError()) return s;
    ++ws.launches;
    segments::RingFacts facts;
    const segments::RingColumn column{in.coordinates, in.ring_coordinates, n, 4};
    if (int s = segments::ring_chunks(column, nullptr, facts, ws, &ws.launches)) return s;
    ws.download(&facts.chunks, facts.ring_chunks + n, sizeof(uint64_t));
    if (int s = segments::ring_chunk_facts(column, segments::empty_box(), facts, ws,
                                          &ws.launches, segments::Extent::kBoxes)) return s;
    geometry::RegionView view;
    view.coordinates = in.coordinates; view.ring_coordinates = in.ring_coordinates;
    const uint64_t chunk = std::min(index_rings, (uint64_t{1} << 31) - 1);
    for (uint64_t begin = 0; begin < n;) {
        const uint64_t count = std::min(chunk, n - begin);
        region_union::Scope index_scope(ws);
        auto* xy = index_scope.get<ru::Point>(2 * count);
        auto* points = index_scope.get<uint64_t>(count + 1);
        auto* line_of = index_scope.get<uint64_t>(2 * count);
        auto* starts = index_scope.get<uint32_t>(count);
        auto* row_lines = index_scope.get<uint64_t>(count + 1);
        diagonals<<<grid(count + 1), kThreads, 0, ws.stream>>>(facts.box, begin, count, xy, points,
                                                             line_of, starts, rows, row_lines);
        if (int s = cudaGetLastError()) return s;
        ++ws.launches;
        ru::SegmentIndex index;
        const ru::Lines lines{xy, points, row_lines, line_of, count, count, 2 * count};
        if (int s = ru::build_segment_index(lines, starts, uint32_t(count), index_scope, index)) return s;
        if (!index.usable) return cudaErrorInvalidValue;
        refine<<<grid(n), kThreads, 0, ws.stream>>>(view, facts.box, rows, area, n, begin, index, parent,
                                                    scanned, ring_work, row_work, limits, exhausted_word);
        if (int s = cudaGetLastError()) return s;
        ++ws.launches;
        begin += count;
    }
    if (n) {
        if (int s = sort(keys, next_keys, ids, next_ids, n, ws)) return s;
        if (int s = cub::DeviceTransform::Transform(next_ids, keys, int64_t(n), RowKey{rows}, cuda::stream_ref{ws.stream})) return s;
        ++ws.primitive_calls;
        if (int s = sort(keys, next_keys, next_ids, ids, n, ws)) return s;
    }
    ownership<<<grid(c.rows), kThreads, 0, ws.stream>>>(scanned, c.rows, ids, parent, top, owner, keys, next_ids);
    if (int s = cudaGetLastError()) return s;
    ++ws.launches;
    if (n) {
        if (int s = sort(keys, next_keys, next_ids, ids, n, ws)) return s;
        if (int s = cub::DeviceTransform::Transform(ids, keys, int64_t(n), OwnerKey{owner}, cuda::stream_ref{ws.stream})) return s;
        ++ws.primitive_calls;
        if (int s = sort(keys, next_keys, ids, next_ids, n, ws)) return s;
    }
    // [part offsets n+1 | refinement outcome]: one download reads both.
    auto* part_offsets = scope.get<uint64_t>(n + 2);
    lengths<<<grid(n + 1), kThreads, 0, ws.stream>>>(in, next_ids, top, n, exhausted_word, out.ring_coordinates,
                                                     part_offsets);
    if (int s = cudaGetLastError()) return s;
    ++ws.launches;
    if (int s = segments::exclusive_sum(out.ring_coordinates, n + 1, ws)) return s;
    if (int s = segments::exclusive_sum(part_offsets, n + 1, ws)) return s;
    uint64_t tail[2];
    ws.download(tail, part_offsets + n, sizeof(tail));
    parts = tail[0];
    exhausted = tail[1] != 0;
    if (exhausted) return 0;
    layout<<<grid(std::max(n, c.rows) + 1), kThreads, 0, ws.stream>>>(c, scanned, in, out, next_ids, top, part_offsets, n);
    if (int s = cudaGetLastError()) return s;
    ++ws.launches;
    coordinates<<<grid(total.vertices), kThreads, 0, ws.stream>>>(in, out, next_ids, n, total.vertices);
    if (int s = cudaGetLastError()) return s;
    ++ws.launches;
    return 0;
}
}
