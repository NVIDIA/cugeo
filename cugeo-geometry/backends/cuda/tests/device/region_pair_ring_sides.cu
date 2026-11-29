// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the ring sides of the prepared Region pair cursor's topology
// (cugeo_geometry_cuda_cpp_region_pair_topology) against a frozen sequential reference,
// byte for byte: one pass over each ring for its least vertex by y, then x,
// then index, and the turn there between the nearest distinct neighbours.
// The rings sit across the topology's 4096-vertex chunks: 4096, 4097, 8192
// and 8193 vertices starting on a chunk boundary and off one, with the
// least vertex first, next to last and late, both ways round; a lower ring
// inside a long ring's last chunk; a long hole; and a ring touching itself
// at its least vertex, the two visits on either side of a chunk boundary,
// whose turns there differ.
// Columns prepared by cugeo_geometry_cuda_rt_prepare_zones carry the most edges of any one areal
// ring: Polygons with many short holes, and a long LineString beside a short
// Polygon, report a short bound, so the topology's long-ring pass does not
// run (cugeo_geometry_cuda_cpp_region_pair_long_ring_chunks is 0); at the threshold a
// longest ring of kChunk - 1 edges skips the pass and one of kChunk or
// kChunk + 1 edges takes it. Their sides still match the reference.
// Does not own: containment answers (tests/sdk/region_pair_cursor_relate*.cpp).
//
//   cugeo_geometry_cuda_region_pair_ring_sides

#include "src/runtime/runtime.h"
#include "src/device/geometry_gather.h"
#include "src/device/region_pair_cursor.h"
#include "src/geometry/region_relate_rays.cuh"
#include "cugeo/geometry/cuda/api.h"
#include "tests/preparation/sanitizer_budget.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ring_sides_test {

namespace rays = cugeo_geometry_cuda::geometry::region_relate_rays;
using Point = std::pair<double, double>;
using Ring = std::vector<Point>;
constexpr uint64_t kChunk = 4096;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " +
                                                        cudaGetErrorString(status));
}

struct Column {
    std::vector<double> coordinates;  // x, y, z, m per vertex
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    std::vector<uint8_t> holes, areal, families;  // holes and areal per ring
    uint64_t vertices() const { return ring_coordinates.back(); }
    // One row of one part: a Polygon's shell and holes, or a LineString.
    void add(const std::vector<Ring>& rings, uint8_t family = 3) {
        for (size_t r = 0; r < rings.size(); ++r) {
            for (const auto& [x, y] : rings[r]) coordinates.insert(coordinates.end(), {x, y, 0, 0});
            ring_coordinates.push_back(vertices() + rings[r].size());
            holes.push_back(r > 0);
            areal.push_back(family != 2);
        }
        part_rings.push_back(ring_coordinates.size() - 1);
        row_parts.push_back(part_rings.size() - 1);
        families.push_back(family);
    }
};

// A ring of n vertices (n - 1 distinct), clockwise unless
// `counterclockwise`, whose one least vertex (ox, oy) is its vertex `at`:
// from it along a zigzag top x = 1 .. n - 2 and back under the top.
Ring fan(uint64_t n, uint64_t at, bool counterclockwise, double ox = 0, double oy = 0) {
    Ring distinct{{ox, oy}};
    for (uint64_t j = 1; j + 1 < n; ++j)
        distinct.emplace_back(ox + double(j), oy + (j + 2 == n ? 1 : 1 + double(j % 2)));
    if (counterclockwise) std::reverse(distinct.begin() + 1, distinct.end());
    std::rotate(distinct.begin(), distinct.end() - at, distinct.end());
    distinct.push_back(distinct.front());
    return distinct;
}

// Two lobes meeting at (0, 0), right then left, from the right lobe's far
// end: (0, 0) is visit `lobe` and `2 * lobe + 1`, with a left and a right
// turn there.
Ring pinched(uint64_t lobe) {
    Ring ring;
    for (uint64_t x = lobe; x >= 1; --x) ring.emplace_back(double(x), 2 + double(x % 2));
    ring.emplace_back(0, 0);
    for (uint64_t x = 1; x <= lobe; ++x) ring.emplace_back(-double(x), 2 + double(x % 2));
    ring.emplace_back(0, 0);
    ring.push_back(ring.front());
    return ring;
}

// Pads the column with a row so that the next ring starts at `remainder`
// modulo the chunk.
void pad_to(Column& column, uint64_t remainder) {
    auto gap = (remainder + kChunk - column.vertices() % kChunk) % kChunk;
    if (gap == 0) return;
    if (gap < 5) gap += kChunk;
    column.add({fan(gap, 0, false, -1e4, -1e4)});
}

// The sequential reference of one ring's side byte.
uint8_t reference(const Column& c, uint64_t ring, bool valid) {
    if (!c.areal[ring]) return 0xee;
    const auto begin = c.ring_coordinates[ring], end = c.ring_coordinates[ring + 1];
    const bool hole = c.holes[ring];
    const uint8_t unchecked = hole && !valid ? rays::kUncheckedHole : 0;
    auto x = [&](uint64_t v) { return c.coordinates[4 * v]; };
    auto y = [&](uint64_t v) { return c.coordinates[4 * v + 1]; };
    const uint64_t n = end - begin;
    if (n < 3) return rays::kInteriorLeft | unchecked;
    uint64_t low = begin;
    for (uint64_t v = begin + 1; v < end; ++v)
        if (y(v) < y(low) || (y(v) == y(low) && x(v) < x(low))) low = v;
    auto distinct = [&](uint64_t v) { return x(v) != x(low) || y(v) != y(low); };
    uint64_t previous = low, next = low;
    for (uint64_t step = 0; step < n; ++step) {
        previous = previous == begin ? end - 1 : previous - 1;
        if (distinct(previous)) break;
    }
    for (uint64_t step = 0; step < n; ++step) {
        next = next + 1 == end ? begin : next + 1;
        if (distinct(next)) break;
    }
    // Integer coordinates below 2^20: the products are exact.
    const double turn = (x(low) - x(previous)) * (y(next) - y(low)) -
                        (y(low) - y(previous)) * (x(next) - x(low));
    if (turn == 0) return rays::kInteriorLeft | unchecked;
    return ((turn > 0) != hole ? rays::kInteriorLeft : rays::kInteriorRight) | unchecked;
}

template <class T>
T* upload(const std::vector<T>& host, std::vector<void*>& owned) {
    void* device = nullptr;
    check(cudaMalloc(&device, std::max<size_t>(1, host.size() * sizeof(T))), "cudaMalloc");
    owned.push_back(device);
    check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
          "upload");
    return static_cast<T*>(device);
}

template <class T>
T* scratch(uint64_t count, std::vector<void*>& owned) {
    return upload(std::vector<T>(count, T{}), owned);
}

Column corpus() {
    Column c;
    for (const uint64_t n : {kChunk, kChunk + 1, 2 * kChunk, 2 * kChunk + 1})
        for (const uint64_t start : {uint64_t{0}, uint64_t{5}})
            for (const uint64_t at : {uint64_t{0}, n - 2, n - 600})
                for (const bool ccw : {false, true}) {
                    pad_to(c, start);
                    c.add({fan(n, at, ccw)});
                }
    // A lower ring, the other way round, inside the long ring's last chunk.
    pad_to(c, 0);
    c.add({fan(5000, 2500, false)});
    c.add({fan(5, 1, true, 100, -10)});
    // A long hole of a rectangle, both ways round.
    for (const bool ccw : {false, true}) {
        pad_to(c, 7);
        c.add({{{-1, -1}, {9000, -1}, {9000, 5}, {-1, 5}, {-1, -1}}, fan(6000, 3000, ccw)});
    }
    // Visits of (0, 0) at the last vertex of a chunk and 2102 vertices on.
    constexpr uint64_t kLobe = 2101;
    pad_to(c, (kChunk - 1 + kChunk - kLobe) % kChunk);
    c.add({pinched(kLobe)});
    return c;
}

// The topology's sides for `view`, poisoned with 0xee before the run.
std::vector<uint8_t> topology(const cugeo_geometry_cuda_prepared_view& view, const cugeo_geometry_cuda_cpp_gather_counts* extents = nullptr) {
    std::vector<void*> owned;
    const auto& regions = view.regions;
    const auto box = cugeo_geometry_cuda_cpp_region_pair_block_bytes();
    cugeo_geometry_cuda_region_pair_topology out{};
    out.blocks = scratch<uint8_t>(cugeo_geometry_cuda_cpp_region_pair_block_count(&view) * box, owned);
    out.superblocks = scratch<uint8_t>(cugeo_geometry_cuda_cpp_region_pair_superblock_count(&view) * box, owned);
    out.hyperblocks = scratch<uint8_t>(cugeo_geometry_cuda_cpp_region_pair_hyperblock_count(&view) * box, owned);
    out.ring_starts = scratch<uint32_t>((regions.vertices + 31) / 32, owned);
    out.in_band = scratch<uint8_t>(regions.rows, owned);
    out.shells = scratch<uint8_t>(regions.rows * box, owned);
    out.ring_sides = upload(std::vector<uint8_t>(regions.rings, 0xee), owned);
    // Entries chunk_lowest does not write read as vertices far out of range.
    out.chunk_lowest = upload(
        std::vector<uint64_t>(cugeo_geometry_cuda_cpp_region_pair_chunk_count(&view), UINT64_MAX / 2), owned);
    cugeo_geometry_cuda_region_pair_work work{};
    if (const int status = cugeo_geometry_cuda_cpp_region_pair_topology(&view, &out, &work, nullptr, extents, nullptr))
        throw std::runtime_error("topology status " + std::to_string(status));
    check(cudaDeviceSynchronize(), "topology run");
    std::vector<uint8_t> sides(regions.rings);
    check(cudaMemcpy(sides.data(), out.ring_sides, regions.rings, cudaMemcpyDeviceToHost),
          "download sides");
    for (auto* p : owned) cudaFree(p);
    return sides;
}

// Ring sides that differ from the reference for rows declared VALID or not
// (`valid`), the first ten reported.
uint64_t differences(const char* name, const Column& c, const std::vector<uint8_t>& sides,
                     bool valid) {
    uint64_t failures = 0;
    for (uint64_t ring = 0; ring + 1 < c.ring_coordinates.size(); ++ring) {
        const auto want = reference(c, ring, valid);
        if (sides[ring] != want && failures++ < 10)
            std::fprintf(stderr, "%s: ring %llu of %llu vertices from %llu: side %u, expected %u\n",
                         name, static_cast<unsigned long long>(ring),
                         static_cast<unsigned long long>(c.ring_coordinates[ring + 1] -
                                                         c.ring_coordinates[ring]),
                         static_cast<unsigned long long>(c.ring_coordinates[ring]),
                         unsigned(sides[ring]), unsigned(want));
    }
    return failures;
}

// The rows of a prepared view, in its order.
Column column_of(const cugeo_geometry_cuda::geometry::RegionView& r) {
    auto fetch = [](const auto* device, uint64_t count) {
        std::vector<std::remove_const_t<std::remove_pointer_t<decltype(device)>>> host(count);
        check(cudaMemcpy(host.data(), device, count * sizeof(host[0]), cudaMemcpyDeviceToHost),
              "download view");
        return host;
    };
    Column c;
    c.row_parts = fetch(r.row_parts, r.rows + 1);
    c.part_rings = fetch(r.part_rings, r.parts + 1);
    c.ring_coordinates = fetch(r.ring_coordinates, r.rings + 1);
    c.families = fetch(r.families, r.rows);
    const auto strided = fetch(r.coordinates, r.vertices * r.coordinate_stride);
    for (uint64_t v = 0; v < r.vertices; ++v)
        c.coordinates.insert(c.coordinates.end(), {strided[v * r.coordinate_stride],
                                                   strided[v * r.coordinate_stride + 1], 0, 0});
    for (uint64_t row = 0; row < r.rows; ++row)
        for (auto part = c.row_parts[row]; part < c.row_parts[row + 1]; ++part)
            for (auto ring = c.part_rings[part]; ring < c.part_rings[part + 1]; ++ring) {
                c.holes.push_back(ring != c.part_rings[part]);
                c.areal.push_back(c.families[row] != 1 && c.families[row] != 2);
            }
    return c;
}

// Polygons of a square shell and `holes` unit-square holes, each part of
// more than kChunk edges and no ring of more than four.
Column holed(uint64_t rows, uint64_t holes) {
    Column c;
    for (uint64_t r = 0; r < rows; ++r) {
        const double ox = 1000.0 * double(r);
        std::vector<Ring> rings{{{ox, 0}, {ox + 200, 0}, {ox + 200, 200}, {ox, 200}, {ox, 0}}};
        for (uint64_t k = 0; k < holes; ++k) {
            const double x = ox + 1 + double(k % 90) * 2, y = 1 + double(k / 90) * 2;
            const bool ccw = k % 2;
            rings.push_back({{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}, {x, y}});
            if (ccw) std::reverse(rings.back().begin(), rings.back().end());
        }
        c.add(rings);
    }
    return c;
}

// The cugeo_geometry_cuda_rt_zones of `c`, whose arrays it borrows.
struct Zones {
    std::vector<uint8_t> states, dimensions, valid;
    std::vector<int64_t> keys;
    cugeo_geometry_cuda_rt_zones zones;
    explicit Zones(const Column& c)
        : states(c.families.size(), 2), dimensions(c.families.size(), 0),
          valid(c.families.size(), 1), keys(c.families.size()) {
        for (size_t i = 0; i < keys.size(); ++i) keys[i] = int64_t(i);
        zones = {c.coordinates.data(), c.row_parts.data(), c.part_rings.data(),
                 c.ring_coordinates.data(), states.data(), c.families.data(), dimensions.data(),
                 keys.data(), valid.data(), states.size(), c.part_rings.size() - 1,
                 c.ring_coordinates.size() - 1, c.coordinates.size() / 4, {8, 0, 8, 0, 1, 4326}};
    }
};

// A column through cugeo_geometry_cuda_rt_prepare_zones: its view's ring bound is `bound`, the
// long-ring pass runs over every chunk exactly when the bound reaches kChunk,
// and its sides match the reference.
uint64_t prepared(const char* name, const Column& input, uint64_t bound) {
    const Zones zones(input);
    const cugeo_geometry_cuda_rt_options options{preparation_test::memory_cap_with_headroom(UINT64_C(1) << 30), 4096,
                             128};
    cugeo_geometry_cuda_rt_query_session* raw = nullptr;
    cugeo_geometry_cuda_rt_query_stats stats{};
    if (cugeo_geometry_cuda_rt_prepare_zones(&zones.zones, &options, &raw, &stats))
        throw std::runtime_error(std::string(name) + ": " + cugeo_geometry_cuda_rt_query_error());
    const std::unique_ptr<cugeo_geometry_cuda_rt_query_session, decltype(&cugeo_geometry_cuda_rt_release_zones)> session(raw,
                                                                               cugeo_geometry_cuda_rt_release_zones);
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = 1;
    if (cugeo_geometry_cuda_cpp_get_prepared_view(session.get(), &view))
        throw std::runtime_error(std::string(name) + ": prepared view unavailable");
    uint64_t failures = 0;
    if (view.max_ring_edges != bound) {
        std::fprintf(stderr, "%s: max_ring_edges %llu, expected %llu\n", name,
                     static_cast<unsigned long long>(view.max_ring_edges),
                     static_cast<unsigned long long>(bound));
        ++failures;
    }
    const auto chunks = cugeo_geometry_cuda_cpp_region_pair_long_ring_chunks(&view);
    if (chunks != (bound < kChunk ? 0 : cugeo_geometry_cuda_cpp_region_pair_chunk_count(&view))) {
        std::fprintf(stderr, "%s: the long-ring pass covers %llu chunks\n", name,
                     static_cast<unsigned long long>(chunks));
        ++failures;
    }
    return failures + differences(name, column_of(view.regions), topology(view),
                                  view.regions.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID);
}

int run() {
    const Column c = corpus();
    const uint64_t rings = c.ring_coordinates.size() - 1, rows = c.row_parts.size() - 1;
    std::vector<void*> owned;
    cugeo_geometry_cuda_prepared_view view{};
    view.struct_size = sizeof(view);
    view.abi_version = 1;
    auto& regions = view.regions;
    regions.coordinates = upload(c.coordinates, owned);
    regions.row_parts = upload(c.row_parts, owned);
    regions.part_rings = upload(c.part_rings, owned);
    regions.ring_coordinates = upload(c.ring_coordinates, owned);
    regions.states = upload(std::vector<uint8_t>(rows, CUGEO_GEOMETRY_CUDA_NONEMPTY), owned);
    regions.families = upload(c.families, owned);
    regions.dimensions = upload(std::vector<uint8_t>(rows, 2), owned);
    regions.rows = rows;
    regions.parts = c.part_rings.size() - 1;
    regions.rings = rings;
    regions.vertices = c.vertices();
    view.bounds = scratch<uint8_t>(rows * cugeo_geometry_cuda_cpp_region_pair_block_bytes(), owned);
    const auto sides = topology(view);
    const uint64_t prefix_parts = c.row_parts[1], prefix_rings = c.part_rings[prefix_parts];
    const uint64_t prefix_vertices = c.ring_coordinates[prefix_rings];
    auto poisoned = c.coordinates;
    std::fill(poisoned.begin()+4*prefix_vertices, poisoned.end(), NAN);
    check(cudaMemcpy(const_cast<double*>(regions.coordinates), poisoned.data(),
                     poisoned.size()*sizeof(double), cudaMemcpyHostToDevice), "poison inactive vertices");
    const auto* extents = upload(std::vector<cugeo_geometry_cuda_cpp_gather_counts>{{prefix_parts,prefix_rings,prefix_vertices}}, owned);
    regions.rows = 1;
    const auto prefix = topology(view, extents);
    for (uint64_t ring = 0; ring < prefix_rings; ++ring)
        if (prefix[ring] != reference(c, ring, false))
            throw std::runtime_error("live-prefix ring side differs from independent reference");
    for (auto* p : owned) cudaFree(p);
    uint64_t long_rings = 0;
    for (uint64_t ring = 0; ring < rings; ++ring)
        long_rings += c.ring_coordinates[ring + 1] - c.ring_coordinates[ring] > kChunk;
    uint64_t failures = differences("reference corpus", c, sides, false);
    if (long_rings < 40) {
        std::fprintf(stderr, "reference corpus: %llu long rings\n",
                     static_cast<unsigned long long>(long_rings));
        ++failures;
    }
    Column holes = holed(8, 1100);
    failures += prepared("Polygons with many short holes", holes, 4);
    Column mixed;
    Ring line;
    for (uint64_t k = 0; k <= 5000; ++k) line.emplace_back(double(k), double(k % 2));
    mixed.add({line}, 2);
    mixed.add({{{0, 10}, {1, 10}, {1, 11}, {0, 11}, {0, 10}}});
    failures += prepared("a long LineString beside a short Polygon", mixed, 4);
    holes.add({fan(5000, 2500, false, 0, -50)});
    failures += prepared("short holes and a long shell", holes, 4999);
    // A ring of n vertices has n - 1 edges and is long when n > kChunk.
    for (const uint64_t edges : {kChunk - 1, kChunk, kChunk + 1}) {
        Column threshold;
        threshold.add({fan(edges + 1, edges - 599, true, 0, 0)});
        threshold.add({{{-20, 5}, {-10, 5}, {-10, 9}, {-20, 9}, {-20, 5}}});
        const auto name = "a longest ring of " + std::to_string(edges) + " edges";
        failures += prepared(name.c_str(), threshold, edges);
    }
    if (failures) {
        std::fprintf(stderr, "%llu ring-side checks failed\n",
                     static_cast<unsigned long long>(failures));
        return 1;
    }
    std::printf("region-pair ring sides match the sequential reference: %llu rings, %llu long; "
                "prepared columns without a long ring skip the long-ring pass\n",
                static_cast<unsigned long long>(rings),
                static_cast<unsigned long long>(long_rings));
    return 0;
}

}  // namespace ring_sides_test

int main() {
    try {
        return ring_sides_test::run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
