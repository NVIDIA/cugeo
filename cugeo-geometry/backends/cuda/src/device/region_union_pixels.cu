// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the hot pixels of the snap-rounding noder (region_union_snap.cuh):
// the pixel of every vertex and of every proper crossing of two segments of
// a row (candidate pairs from the row's segment tree, exact crossings in
// integer units), sorted and made unique; and every segment's incidences,
// the hot pixels it passes through (each pixel's box against the tree, an
// exact half-open test per candidate), sorted along the segment.
// Does not own: the frames, the rounding or the snapped curves
// (region_union_snap.cu), or the exact grid arithmetic
// (geometry/grid_predicates.cuh).
#include "region_union_snap.cuh"
#include "region_union_noder.cuh"

#include <cub/device/device_merge_sort.cuh>
#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>

namespace cugeo_geometry_cuda::region_union::detail {
namespace {

namespace pg = geometry::grid;
using segments::thread_count;
using segments::thread_index;

// A rounded point (integers below 2^53, exact in binary64).
__device__ pg::IPoint units_of(const Point& p) { return {int64_t(p.x), int64_t(p.y)}; }

__global__ void vertex_pixels_kernel(Lines rounded, const int32_t* unit, SnapPixel* out) {
    for (uint64_t v = thread_index(); v < rounded.points; v += thread_count()) {
        const uint64_t row = rounded.row_of(rounded.line_of[v]);
        const int u = unit[row];
        if (!rounded.present(row) || u == pg::kNoFrame) {
            out[v] = {kNone64, 0, 0};
            continue;
        }
        const auto p = units_of(rounded.xy[v]);
        out[v] = {row, pg::pixel_of(p.x), pg::pixel_of(p.y)};
    }
}

// Proper crossings of the candidate pairs: counted into *cursor, or written
// at out[*cursor++] when out is not null (the order is restored by the sort).
__global__ void crossings_kernel(Lines rounded, SegmentIndex index, const int32_t* unit,
                                 const uint2* pairs, uint64_t count,
                                 unsigned long long* cursor, SnapPixel* out) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) {
        const uint64_t a = index.leaf_vertex[pairs[i].x], b = pairs[i].y;
        const uint64_t row = rounded.row_of(rounded.line_of[a]);
        if (unit[row] == pg::kNoFrame) continue;
        int64_t px = 0, py = 0;
        if (!pg::crossing_pixel(units_of(rounded.xy[a]), units_of(rounded.xy[a + 1]),
                                  units_of(rounded.xy[b]), units_of(rounded.xy[b + 1]), &px,
                                  &py))
            continue;
        const auto at = atomicAdd(cursor, 1ull);
        if (out) out[at] = {row, px, py};
    }
}

struct PixelLess {
    __device__ bool operator()(const SnapPixel& a, const SnapPixel& b) const {
        if (a.row != b.row) return a.row < b.row;
        if (a.x != b.x) return a.x < b.x;
        return a.y < b.y;
    }
};

// The closed box of a pixel in units, relative to its row's origin and
// rounded outward (a superset of the half-open pixel, as the tree's boxes
// are of segments).
__device__ Box pixel_box(const SegmentIndex& index, const SnapPixel& p) {
    const auto lo = [&](int64_t k) { return double(pg::pixel_centre(k) - pg::kHalfPixel); };
    const auto hi = [&](int64_t k) { return double(pg::pixel_centre(k) + pg::kHalfPixel); };
    return relative_box(index.row_origin[p.row], lo(p.x), lo(p.y), hi(p.x), hi(p.y));
}

// Per hot pixel, the segments of its row meeting it: counted into
// counts[h], or written from offsets[h] with each segment's count in
// per_vertex.
__global__ void incidences_kernel(Lines rounded, SegmentIndex index, const SnapPixel* pixels, uint64_t pixel_count,
                                  uint64_t* counts, const uint64_t* offsets,
                                  unsigned long long* per_vertex, Incidence* out) {
    for (uint64_t h = thread_index(); h < pixel_count; h += thread_count()) {
        const SnapPixel pixel = pixels[h];
        uint64_t n = 0;
        if (pixel.row != kNone64) {
            const Box box = pixel_box(index, pixel);
            const uint64_t base = out ? offsets[h] : 0;
            for_each_segment(
                index, pixel.row, [&](const Box& b) { return box_meets(box, b); },
                [&](uint32_t, uint32_t vertex) {
                    const auto p0 = units_of(rounded.xy[vertex]);
                    const auto p1 = units_of(rounded.xy[vertex + 1]);
                    if (!pg::segment_meets_pixel(p0, p1, pixel.x, pixel.y)) return;
                    if (out) {
                        out[base + n] = {vertex, pixel.x, pixel.y, p1.x >= p0.x ? 1 : -1,
                                         p1.y >= p0.y ? 1 : -1};
                        atomicAdd(per_vertex + vertex, 1ull);
                    }
                    ++n;
                });
        }
        if (!out) counts[h] = n;
    }
}

// Along a segment, the pixels it meets form a staircase monotone in both
// axes, so (sx * x, sy * y) orders them as the segment meets them.
struct IncidenceLess {
    __device__ bool operator()(const Incidence& a, const Incidence& b) const {
        if (a.vertex != b.vertex) return a.vertex < b.vertex;
        if (a.x != b.x) return a.sx * a.x < a.sx * b.x;
        return a.sy * a.y < a.sy * b.y;
    }
};

}  // namespace

int hot_pixels(const Lines& rounded, const SegmentIndex& index, const int32_t* unit,
               uint64_t chunk_pairs, Scope& scope, SnapPixel*& pixels, uint64_t& count) {
    Workspace& ws = scope.workspace();
    Scope local(ws);
    auto* cursor = local.get<unsigned long long>(1);
    const auto walk = [&](SnapPixel* out) {
        return for_each_pair_chunk(rounded, index, nullptr, chunk_pairs, ws,
                                   [&](const uint2* pairs, uint64_t n) {
                                       crossings_kernel<<<grid(n, kThreads), kThreads, 0,
                                                          ws.stream>>>(rounded, index, unit,
                                                                       pairs, n, cursor, out);
                                       ++ws.launches;
                                       return int(cudaGetLastError());
                                   });
    };
    if (auto e = cudaMemsetAsync(cursor, 0, sizeof(*cursor), ws.stream); e != cudaSuccess)
        return int(e);
    if (int s = walk(nullptr)) return s;
    unsigned long long crossings = 0;
    ws.download(&crossings, cursor, sizeof(crossings));
    const uint64_t all = rounded.points + crossings;
    auto* found = local.get<SnapPixel>(all);
    if (rounded.points) {
        vertex_pixels_kernel<<<grid(rounded.points, kThreads), kThreads, 0, ws.stream>>>(
            rounded, unit, found);
        ++ws.launches;
        if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    }
    if (crossings) {
        // Written after the vertices' pixels; the cursor restarts there.
        if (auto e = cudaMemsetAsync(cursor, 0, sizeof(*cursor), ws.stream); e != cudaSuccess)
            return int(e);
        if (int s = walk(found + rounded.points)) return s;
    }
    if (all > 1) {
        if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
                return cub::DeviceMergeSort::SortKeys(temp, bytes, found, int64_t(all),
                                                      PixelLess{}, ws.stream);
            }))
            return s;
    }
    pixels = scope.get<SnapPixel>(all);
    auto* unique = local.get<uint64_t>(1);
    return segments::select_unique(found, all, pixels, unique, ws, count);
}

int pixel_incidences(const Lines& rounded, const SegmentIndex& index, const SnapPixel* pixels, uint64_t pixel_count, Scope& scope,
                     uint64_t* per_vertex, Incidence*& incidences, uint64_t& count) {
    Workspace& ws = scope.workspace();
    if (auto e = cudaMemsetAsync(per_vertex, 0, (rounded.points + 1) * sizeof(uint64_t),
                                 ws.stream);
        e != cudaSuccess)
        return int(e);
    count = 0;
    Scope local(ws);
    auto* offsets = local.get<uint64_t>(pixel_count + 1);
    if (pixel_count) {
        incidences_kernel<<<grid(pixel_count, kThreads), kThreads, 0, ws.stream>>>(
            rounded, index, pixels, pixel_count, offsets, nullptr, nullptr, nullptr);
        ++ws.launches;
        if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
    }
    if (auto e = cudaMemsetAsync(offsets + pixel_count, 0, sizeof(uint64_t), ws.stream);
        e != cudaSuccess)
        return int(e);
    if (int s = exclusive_sum(offsets, pixel_count + 1, ws, count)) return s;
    incidences = scope.get<Incidence>(count);
    if (count) {
        incidences_kernel<<<grid(pixel_count, kThreads), kThreads, 0, ws.stream>>>(
            rounded, index, pixels, pixel_count, nullptr, offsets,
            reinterpret_cast<unsigned long long*>(per_vertex), incidences);
        ++ws.launches;
        if (auto e = cudaGetLastError(); e != cudaSuccess) return int(e);
        if (count > 1) {
            if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
                    return cub::DeviceMergeSort::SortKeys(temp, bytes, incidences,
                                                          int64_t(count), IncidenceLess{},
                                                          ws.stream);
                }))
                return s;
        }
    }
    return exclusive_sum(per_vertex, rounded.points + 1, ws);
}

namespace {
namespace planar = geometry::planar;

// The decimal noder's nodes for segments a and b of one row (first-vertex
// indices) in world coordinates, passed to `emit` in no particular order.
// The contact is interior when a common point of the closed segments
// (planar::intersect) is not an endpoint, by value, of both. With an
// interior contact, every finite common point is a node on both segments
// and every non-finite one fails the row with kNumericRange instead; without
// one, every endpoint of either segment strictly near the other's interior
// (near_segment_interior at `tolerance`) is a node on the other. Each node
// keeps its point's bits. At most 4 nodes; the nodes and the failure depend
// on the four points and `tolerance` alone, so a counting and a writing
// call emit alike.
template <class Emit>
__device__ void decimal_pair(Lines world, uint64_t a, uint64_t b, double tolerance,
                             Failures failures, Emit emit) {
    const Point a0 = world.xy[a], a1 = world.xy[a + 1], b0 = world.xy[b], b1 = world.xy[b + 1];
    const planar::Intersection common = planar::intersect(a0, a1, b0, b1);
    auto end_of = [](Point p, Point s0, Point s1) {
        return planar::same(p, s0) || planar::same(p, s1);
    };
    auto finite = [](Point p) { return isfinite(p.x) && isfinite(p.y); };
    bool interior = false;
    for (int k = 0; k < common.count; ++k) {
        const Point p = common.at(k);
        interior = interior || !end_of(p, a0, a1) || !end_of(p, b0, b1);
    }
    if (interior) {
        for (int k = 0; k < common.count; ++k) {
            const Point p = common.at(k);
            if (finite(p)) {
                emit(node_on(a, a0, a1, p));
                emit(node_on(b, b0, b1, p));
            } else {
                fail(failures, world.row_of(world.line_of[a]), kNumericRange);
            }
        }
        return;
    }
    auto near_node = [&](uint64_t s, Point s0, Point s1, Point e) {
        if (near_segment_interior(e, s0, s1, tolerance)) emit(node_on(s, s0, s1, e));
    };
    near_node(a, a0, a1, b0);
    near_node(a, a0, a1, b1);
    near_node(b, b0, b1, a0);
    near_node(b, b0, b1, a1);
}

// Original-world candidates include the reference's near-vertex radius.
// The same traversal counts then writes; no candidate list has a fixed cap.
template <bool Write>
__global__ void decimal_events_kernel(Lines world, SegmentIndex index, const double* nearness,
                                      Failures failures, uint64_t* offsets, Node* nodes) {
    for (uint64_t v = thread_index(); v <= world.points; v += thread_count()) {
        uint64_t n = 0;
        if (v < world.points && world.segment(v)) {
            const uint64_t row = world.row_of(world.line_of[v]);
            const double tol = nearness[row];
            const Point a = world.xy[v], b = world.xy[v + 1];
            const Box box = relative_box(index.row_origin[row],
                __dsub_rd(fmin(a.x, b.x), tol), __dsub_rd(fmin(a.y, b.y), tol),
                __dadd_ru(fmax(a.x, b.x), tol), __dadd_ru(fmax(a.y, b.y), tol));
            for_each_segment(index, row, [&](const Box& other) { return box_meets(box, other); },
                [&](uint32_t, uint32_t other) {
                    if (other <= v) return;
                    decimal_pair(world, v, other, tol, failures, [&](Node node) {
                        if (Write) nodes[offsets[v] + n] = node;
                        ++n;
                    });
                });
        }
        if (!Write) offsets[v] = n;
    }
}

__device__ SnapPixel decimal_key(Point p, uint64_t row) {
    return {row, int64_t(p.x), int64_t(p.y)};
}
__device__ Point event_units(Node node, double scale) {
    return {pg::decimal_units(node.x, scale), pg::decimal_units(node.y, scale)};
}
__device__ uint64_t pixel_position(const SnapPixel* pixels, uint64_t count, SnapPixel key) {
    return uint64_t(thrust::lower_bound(thrust::seq, pixels, pixels + count, key, PixelLess{}) - pixels);
}

// Vertex and event keys share one exact row/grid sort and unique authority.
__global__ void decimal_keys_kernel(Lines world, const Node* events, uint64_t event_count,
                                    const double* scale, SnapPixel* keys) {
    for (uint64_t i = thread_index(); i < world.points + event_count; i += thread_count()) {
        const uint64_t v = i < world.points ? i : events[i - world.points].vertex;
        const uint64_t row = world.row_of(world.line_of[v]);
        const Point p = i < world.points
            ? Point{pg::decimal_units(world.xy[i].x, scale[row]), pg::decimal_units(world.xy[i].y, scale[row])}
            : event_units(events[i - world.points], scale[row]);
        keys[i] = decimal_key(p, row);
    }
}

__global__ void decimal_activate_kernel(const SnapPixel* sorted, uint64_t all,
                                        const SnapPixel* pixels, uint64_t count,
                                        Lines rounded, const Node* events, uint64_t event_count,
                                        const double* scale, uint32_t* active) {
    for (uint64_t i = thread_index(); i < all + event_count; i += thread_count()) {
        SnapPixel key;
        if (i < all) {
            if (!i || !(sorted[i] == sorted[i - 1])) continue;
            key = sorted[i];
        } else {
            const Node node = events[i - all];
            const uint64_t row = rounded.row_of(rounded.line_of[node.vertex]);
            key = decimal_key(event_units(node, scale[row]), row);
        }
        atomicExch(active + pixel_position(pixels, count, key), 1u);
    }
}

// All incidences are retained until activation completes, including vertices
// whose pixel another segment activates later in the same stream.
template <bool Write>
__global__ void decimal_incidence_kernel(Lines original, Lines rounded, SegmentIndex index,
                                         const SnapPixel* pixels, uint64_t count, uint32_t* active,
                                         const uint64_t* source, uint64_t* offsets,
                                         uint64_t* cursor, Incidence* incidences) {
    for (uint64_t h = thread_index(); h <= count; h += thread_count()) {
        uint64_t n = 0;
        if (h < count) {
            const SnapPixel key = pixels[h];
            const double x = double(key.x), y = double(key.y);
            const Box box = relative_box(index.row_origin[key.row], x - .5, y - .5, x + .5, y + .5);
            for_each_segment(index, key.row, [&](const Box& other) { return box_meets(box, other); },
                [&](uint32_t, uint32_t vertex) {
                    const uint64_t v = source ? source[vertex / 2] : vertex;
                    const Point a = original.xy[v], b = original.xy[v + 1];
                    const Point ra = rounded.xy[v], rb = rounded.xy[v + 1];
                    if (planar::same(ra, rb) || !pg::decimal_segment_meets_pixel(a, b, x, y)) return;
                    if (!Write && !(key == decimal_key(ra, key.row)) &&
                                  !(key == decimal_key(rb, key.row))) atomicExch(active + h, 1u);
                    if (Write) incidences[offsets[h] + cursor[h] + n] =
                        {v, key.x, key.y, b.x >= a.x ? 1 : -1, b.y >= a.y ? 1 : -1};
                    ++n;
                });
        }
        if (Write) cursor[h] += n;
        else offsets[h] += n;
    }
}

__device__ Node decimal_node(Lines rounded, uint64_t v, Point p) {
    if (!rounded.segment(v)) --v;
    return node_on(v, rounded.xy[v], rounded.xy[v + 1], p);
}

// Node compaction joins incidence activation with final vertex propagation;
// source vertices keep their rounded signed-zero bits.
template <bool Write>
__global__ void decimal_nodes_kernel(Lines rounded, const SnapPixel* pixels, uint64_t pixel_count,
                                     const uint32_t* active, const Incidence* incidences,
                                     uint64_t incidence_count,
                                     uint64_t* offsets, Node* nodes) {
    const uint64_t all = incidence_count + rounded.points;
    for (uint64_t i = thread_index(); i <= all; i += thread_count()) {
        bool emit = false;
        uint64_t v = 0;
        Point p{};
        if (i < incidence_count) {
            const Incidence hit = incidences[i];
            v = hit.vertex;
            const uint64_t row = rounded.row_of(rounded.line_of[v]);
            const SnapPixel key{row, hit.x, hit.y};
            emit = active[pixel_position(pixels, pixel_count, key)] != 0;
            p = {double(hit.x), double(hit.y)};
            if (key == decimal_key(rounded.xy[v], row)) p = rounded.xy[v];
            else if (key == decimal_key(rounded.xy[v + 1], row)) p = rounded.xy[v + 1];
        } else if (i < incidence_count + rounded.points) {
            v = i - incidence_count;
            const uint64_t curve = rounded.line_of[v], row = rounded.row_of(curve);
            p = rounded.xy[v];
            emit = rounded.line_points[curve + 1] - rounded.line_points[curve] > 1 &&
                   active[pixel_position(pixels, pixel_count, decimal_key(p, row))] != 0;
        }
        if (Write) {
            if (emit) nodes[offsets[i]] = decimal_node(rounded, v, p);
        } else offsets[i] = emit;
    }
}

// NodeList order supplies the original coordinates, including the required
// intersection/near nodes, before precision rounding or incidence queries.
__global__ void decimal_original_nodes_kernel(Lines world, SegmentIndex index, Node* nodes) {
    for (uint64_t i = thread_index(); i < index.segments; i += thread_count()) {
        const uint64_t v = index.leaf_vertex[i];
        nodes[i] = node_on(v, world.xy[v], world.xy[v + 1], world.xy[v]);
    }
}
__global__ void decimal_coordinate_offsets_kernel(Lines world, const Node* nodes, uint64_t count,
                                                   uint64_t* offsets) {
    for (uint64_t c = thread_index(); c <= world.lines; c += thread_count())
        offsets[c] = segments::first_at_least(0, count, world.line_points[c],
                                             [&](uint64_t i) { return nodes[i].vertex; });
}
__global__ void decimal_coordinates_kernel(const Node* nodes, uint64_t count, Point* xy) {
    for (uint64_t i = thread_index(); i < count; i += thread_count()) xy[i] = {nodes[i].x, nodes[i].y};
}

int decimal_coordinates(const Lines& world, const SegmentIndex& index, const Node* events,
                         uint64_t event_count, Scope& keep, Lines& original, const Options& options) {
    Workspace& ws = keep.workspace();
    Scope scratch(ws);
    const uint64_t extra = index.segments + 2 * world.lines;
    if (event_count > UINT64_MAX / sizeof(Node) - extra) return int(cudaErrorMemoryAllocation);
    const uint64_t all = event_count + extra;
    auto* nodes = scratch.get<Node>(all);
    if (event_count) {
        if (auto s = cudaMemcpyAsync(nodes, events, event_count * sizeof(Node), cudaMemcpyDeviceToDevice,
                                     ws.stream); s != cudaSuccess) return int(s);
    }
    if (index.segments) {
        decimal_original_nodes_kernel<<<decimal_grid(index.segments, options), kThreads, 0, ws.stream>>>(
            world, index, nodes + event_count);
        ++ws.launches;
        if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    }
    if (int s = write_endpoints(world, nodes + event_count + index.segments, ws.stream, &ws.launches)) return s;
    if (int s = sort_nodes(nodes, all, ws)) return s;
    auto* unique = scratch.get<Node>(all);
    auto* selected = scratch.get<uint64_t>(1);
    uint64_t count = 0;
    if (int s = segments::select_unique(nodes, all, unique, selected, ws, count)) return s;
    auto* offsets = keep.get<uint64_t>(world.lines + 1);
    decimal_coordinate_offsets_kernel<<<decimal_grid(world.lines + 1, options), kThreads, 0, ws.stream>>>(
        world, unique, count, offsets);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    ws.download(&count, offsets + world.lines, sizeof(count));
    auto* xy = keep.get<Point>(count);
    auto* owners = keep.get<uint64_t>(count);
    if (count) {
        decimal_coordinates_kernel<<<decimal_grid(count, options), kThreads, 0, ws.stream>>>(unique, count, xy);
        ++ws.launches;
        if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    }
    if (int s = assign_lines(offsets, world.lines, count, owners, ws.stream, &ws.launches)) return s;
    original = {xy, offsets, world.row_lines, owners, world.rows, world.lines, count, world.states};
    return 0;
}

// Segment projection uses the same L2 index as the direct view. Local 32-bit
// leaves map back to 64-bit source vertices, preserving all rows and curves.
__global__ void decimal_segment_flags_kernel(Lines original, uint64_t* flags) {
    for (uint64_t v = thread_index(); v <= original.points; v += thread_count())
        flags[v] = v < original.points && original.segment(v);
}
__global__ void decimal_projection_kernel(Lines original, const uint64_t* offsets,
                                          uint64_t first, uint64_t count, Point* xy,
                                          uint64_t* lines, uint64_t* rows, uint64_t* owners,
                                          uint32_t* selected, uint64_t* source) {
    for (uint64_t v = thread_index(); v < original.points; v += thread_count()) {
        const uint64_t position = offsets[v];
        if (offsets[v + 1] == position || position < first || position - first >= count) continue;
        const uint64_t at = position - first;
        xy[2 * at] = original.xy[v];
        xy[2 * at + 1] = original.xy[v + 1];
        owners[2 * at] = owners[2 * at + 1] = at;
        selected[at] = uint32_t(2 * at);
        source[at] = v;
    }
    for (uint64_t i = thread_index(); i <= count; i += thread_count()) lines[i] = 2 * i;
    for (uint64_t r = thread_index(); r <= original.rows; r += thread_count()) {
        const uint64_t position = offsets[original.row_point_begin(r)];
        rows[r] = position <= first ? 0 : position - first < count ? position - first : count;
    }
}

template <bool Write>
int decimal_incidence_walk(const Lines& original, const Lines& rounded,
                           const SnapPixel* pixels, uint64_t count, uint32_t* active,
                           uint64_t* offsets, uint64_t* cursor, Incidence* incidences,
                           Scope& keep, const Options& options) {
    Workspace& ws = keep.workspace();
    auto launch = [&](const SegmentIndex& index, const uint64_t* source) {
        decimal_incidence_kernel<Write><<<decimal_grid(count + 1, options), kThreads, 0, ws.stream>>>(
            original, rounded, index, pixels, count, active, source, offsets, cursor, incidences);
        ++ws.launches;
        return int(cudaGetLastError());
    };
    if (options.decimal_index_segments > kIndexPoints / 2) return int(cudaErrorInvalidValue);
    if (original.points <= kIndexPoints && !options.decimal_index_segments) {
        SegmentIndex index;
        if (int s = build_segment_index(original, keep, index)) return s;
        if (!index.usable) return int(cudaErrorInvalidValue);
        return launch(index, nullptr);
    }
    const uint64_t tile = options.decimal_index_segments
        ? options.decimal_index_segments : kIndexPoints / 2;
    Scope scratch(ws);
    auto* positions = scratch.get<uint64_t>(original.points + 1);
    decimal_segment_flags_kernel<<<decimal_grid(original.points + 1, options), kThreads, 0, ws.stream>>>(
        original, positions);
    ++ws.launches;
    if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
    uint64_t segments = 0;
    if (int s = exclusive_sum(positions, original.points + 1, ws, segments)) return s;
    for (uint64_t first = 0; first < segments;) {
        Scope part(ws);
        const uint64_t n = std::min(tile, segments - first);
        auto* xy = part.get<Point>(2 * n);
        auto* lines = part.get<uint64_t>(n + 1);
        auto* rows = part.get<uint64_t>(original.rows + 1);
        auto* owners = part.get<uint64_t>(2 * n);
        auto* selected = part.get<uint32_t>(n);
        auto* source = part.get<uint64_t>(n);
        decimal_projection_kernel<<<decimal_grid(original.points + n + original.rows + 1, options), kThreads, 0, ws.stream>>>(
            original, positions, first, n, xy, lines, rows, owners, selected, source);
        ++ws.launches;
        if (auto s = cudaGetLastError(); s != cudaSuccess) return int(s);
        Lines projection{xy, lines, rows, owners, original.rows, n, 2 * n, original.states};
        SegmentIndex index;
        if (int s = build_segment_index(projection, selected, uint32_t(n), part, index)) return s;
        if (!index.usable) return int(cudaErrorInvalidValue);
        if (int s = launch(index, source)) return s;
        first += n;
    }
    return 0;
}
}  // namespace

int decimal_snap(const Lines& world, const double* scale, const double* nearness, Failures failures,
                 Scope& keep, Lines& rounded, Node*& nodes, uint64_t& count, const Options& options) {
    Workspace& ws = keep.workspace();
    Scope scratch(ws);
    auto launched = [&] { ++ws.launches; return int(cudaGetLastError()); };
    Node* events = nullptr;
    Lines augmented{}, original{};
    uint64_t event_count = 0;
    {
        Scope candidates(ws);
        SegmentIndex index;
        if (int s = build_segment_index(world, candidates, index)) return s;
        if (!index.usable) return int(cudaErrorInvalidValue);
        auto* offsets = candidates.get<uint64_t>(world.points + 1);
        decimal_events_kernel<false><<<decimal_grid(world.points + 1, options), kThreads, 0, ws.stream>>>(
            world, index, nearness, failures, offsets, nullptr);
        if (int s = launched()) return s;
        if (int s = exclusive_sum(offsets, world.points + 1, ws, event_count)) return s;
        events = scratch.get<Node>(event_count);
        if (event_count) {
            decimal_events_kernel<true><<<decimal_grid(world.points + 1, options), kThreads, 0, ws.stream>>>(
                world, index, nearness, failures, offsets, events);
            if (int s = launched()) return s;
        }
        if (int s = decimal_coordinates(world, index, events, event_count, keep, augmented, options)) return s;
    }
    if (int s = decimal_points(augmented, scale, failures, keep, original, rounded, options)) return s;
    if (event_count > UINT64_MAX - world.points) return int(cudaErrorMemoryAllocation);
    const uint64_t all = world.points + event_count;
    auto* keys = scratch.get<SnapPixel>(all);
    if (all) {
        decimal_keys_kernel<<<decimal_grid(all, options), kThreads, 0, ws.stream>>>(
            world, events, event_count, scale, keys);
        if (int s = launched()) return s;
    }
    if (all > 1) {
        if (int s = segments::cub_call(ws, [&](void* temp, size_t& bytes) {
            return cub::DeviceMergeSort::SortKeys(temp, bytes, keys, int64_t(all), PixelLess{}, ws.stream);
        })) return s;
    }
    auto* pixels = scratch.get<SnapPixel>(all);
    auto* selected = scratch.get<uint64_t>(1);
    uint64_t pixel_count = 0;
    if (int s = segments::select_unique(keys, all, pixels, selected, ws, pixel_count)) return s;
    auto* active = scratch.get<uint32_t>(pixel_count);
    if (pixel_count) {
        if (auto s = cudaMemsetAsync(active, 0, pixel_count * sizeof(uint32_t), ws.stream);
            s != cudaSuccess) return int(s);
        decimal_activate_kernel<<<decimal_grid(all + event_count, options), kThreads, 0, ws.stream>>>(
            keys, all, pixels, pixel_count, world, events, event_count, scale, active);
        if (int s = launched()) return s;
    }
    auto* offsets = scratch.get<uint64_t>(pixel_count + 1);
    if (auto s = cudaMemsetAsync(offsets, 0, (pixel_count + 1) * sizeof(uint64_t), ws.stream);
        s != cudaSuccess) return int(s);
    {
        Scope query(ws);
        if (int s = decimal_incidence_walk<false>(original, rounded, pixels, pixel_count, active,
                                                   offsets, nullptr, nullptr, query, options)) return s;
    }
    uint64_t incidence_count = 0;
    if (int s = exclusive_sum(offsets, pixel_count + 1, ws, incidence_count)) return s;
    auto* incidences = scratch.get<Incidence>(incidence_count);
    if (incidence_count) {
        Scope query(ws);
        auto* cursor = query.get<uint64_t>(pixel_count + 1);
        if (auto s = cudaMemsetAsync(cursor, 0, (pixel_count + 1) * sizeof(uint64_t), ws.stream);
            s != cudaSuccess) return int(s);
        if (int s = decimal_incidence_walk<true>(original, rounded, pixels, pixel_count, active,
                                                  offsets, cursor, incidences, query, options)) return s;
    }
    if (incidence_count > UINT64_MAX - rounded.points - 1) return int(cudaErrorMemoryAllocation);
    const uint64_t candidates = incidence_count + rounded.points;
    auto* node_offsets = scratch.get<uint64_t>(candidates + 1);
    decimal_nodes_kernel<false><<<decimal_grid(candidates + 1, options), kThreads, 0, ws.stream>>>(
        rounded, pixels, pixel_count, active, incidences, incidence_count, node_offsets, nullptr);
    if (int s = launched()) return s;
    if (int s = exclusive_sum(node_offsets, candidates + 1, ws, count)) return s;
    if (count > UINT64_MAX / sizeof(Node) - 2 * rounded.lines) return int(cudaErrorMemoryAllocation);
    nodes = keep.get<Node>(count + 2 * rounded.lines);
    if (count) {
        decimal_nodes_kernel<true><<<decimal_grid(candidates + 1, options), kThreads, 0, ws.stream>>>(
            rounded, pixels, pixel_count, active, incidences, incidence_count, node_offsets, nodes);
        return launched();
    }
    return 0;
}

}  // namespace cugeo_geometry_cuda::region_union::detail
