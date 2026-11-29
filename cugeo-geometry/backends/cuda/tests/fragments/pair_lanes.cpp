// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The Point domain must outnumber scheduler lanes to exercise lane reuse.
#include "cugeo/geometry/cuda/api.hpp"
#include "providers/point_region_continuation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace cugeo::geometry::cuda;
using Pair = std::pair<uint64_t, uint64_t>;

namespace {

void expect(bool v, const std::string& why) {
    if (!v) throw std::runtime_error(why);
}

struct Rect { double x0, y0, x1, y1; };
// parts -> rings (ring 0 is the shell, the rest are holes)
struct RegionDef { uint8_t state; uint8_t family; std::vector<std::vector<Rect>> parts; };

struct Data {
    std::vector<double> pc;
    std::vector<uint8_t> ps, pdim;
    std::vector<RegionDef> regions;
    std::vector<double> rc;
    std::vector<uint8_t> rs, rdim, rfam;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coords{0};
    std::vector<int64_t> keys;
    std::vector<uint8_t> kvalid;

    explicit Data(double step) {
        const double lo = -1, hi = 47;
        const int n = int((hi - lo) / step + 0.5) + 1;
        uint64_t row = 0;
        auto add_point = [&](double x, double y, uint8_t st) {
            pc.insert(pc.end(), {x, y, 0., 0.});
            ps.push_back(st);
            pdim.push_back(0);
            ++row;
        };
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                uint8_t st = CUGEO_GEOMETRY_CUDA_NONEMPTY;
                if (row % 97 == 5) st = CUGEO_GEOMETRY_CUDA_NULL;
                else if (row % 101 == 7) st = CUGEO_GEOMETRY_CUDA_EMPTY;
                add_point(lo + step * i, lo + step * j, st);
            }
        // Duplicate Points inside nested zones and on a hole boundary.
        for (int k = 0; k < 200; ++k) add_point(5, 5, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        for (int k = 0; k < 50; ++k) add_point(20, 25, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        auto sq = [](double a, double b) { return Rect{a, a, b, b}; };
        regions = {
            {2, 3, {{sq(0, 10)}}}, {2, 3, {{sq(0, 10)}}}, {2, 3, {{sq(2, 8)}}},
            {2, 3, {{sq(4, 6)}}}, {2, 3, {{sq(5, 15)}}},
            {2, 3, {{sq(20, 30), sq(22, 28)}}},
            {2, 6, {{sq(40, 42)}, {sq(44, 46)}}}, {0, 3, {}}, {1, 3, {}},
            {2, 3, {{Rect{0.25, 0.25, 0.75, 0.75}}}}, {2, 3, {{sq(4, 6)}}},
        };
        for (auto& r : regions) {
            for (auto& part : r.parts) {
                for (auto& q : part) {
                    const double v[10] = {q.x0, q.y0, q.x1, q.y0, q.x1,
                                          q.y1, q.x0, q.y1, q.x0, q.y0};
                    const bool hole = &q != &part[0];
                    for (int t = 0; t < 5; ++t) {
                        const int s = hole ? 4 - t : t;
                        rc.insert(rc.end(), {v[2 * s], v[2 * s + 1], 0., 0.});
                    }
                    ring_coords.push_back(ring_coords.back() + 5);
                }
                part_rings.push_back(part_rings.back() + part.size());
            }
            row_parts.push_back(row_parts.back() + r.parts.size());
            rs.push_back(r.state);
            rdim.push_back(0);
            rfam.push_back(r.family);
            keys.push_back(int64_t(100 + keys.size()));
            kvalid.push_back(1);
        }
    }
    uint64_t points() const { return ps.size(); }
    cugeo_geometry_cuda_geometry_desc point_desc() const {
        auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
        d.kind = CUGEO_GEOMETRY_CUDA_POINT; d.rows = d.vertices = points(); d.coordinate_stride_bytes = 32;
        d.coordinates = pc.data(); d.coordinates_bytes = pc.size() * 8;
        d.states = ps.data(); d.states_bytes = ps.size();
        d.dimensions = pdim.data(); d.dimensions_bytes = pdim.size();
        d.identity.hi = d.identity.assurance_hi = 81; d.identity.assurance = 1; d.identity.srid = 4326;
        return d;
    }
    cugeo_geometry_cuda_geometry_desc region_desc() const {
        auto d = descriptor<cugeo_geometry_cuda_geometry_desc>();
        d.kind = CUGEO_GEOMETRY_CUDA_REGION; d.rows = rs.size(); d.parts = row_parts.back(); d.rings = part_rings.back();
        d.vertices = ring_coords.back(); d.coordinate_stride_bytes = 32;
        d.coordinates = rc.data(); d.coordinates_bytes = rc.size() * 8;
        d.states = rs.data(); d.states_bytes = rs.size();
        d.dimensions = rdim.data(); d.dimensions_bytes = rdim.size();
        d.families = rfam.data(); d.families_bytes = rfam.size();
        d.row_parts = row_parts.data(); d.row_parts_bytes = row_parts.size() * 8;
        d.part_rings = part_rings.data(); d.part_rings_bytes = part_rings.size() * 8;
        d.ring_coordinates = ring_coords.data(); d.ring_coordinates_bytes = ring_coords.size() * 8;
        d.identity.hi = d.identity.assurance_hi = 82; d.identity.assurance = 1; d.identity.srid = 4326;
        return d;
    }
    cugeo_geometry_cuda_group_keys key_desc() const {
        auto k = descriptor<cugeo_geometry_cuda_group_keys>();
        k.values = keys.data(); k.validity = kvalid.data(); k.rows = keys.size(); k.version_hi = 83;
        return k;
    }
    static double seg_dist(double px, double py, double ax, double ay, double bx, double by) {
        const double dx = bx - ax, dy = by - ay;
        double t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy);
        t = std::max(0., std::min(1., t));
        const double qx = ax + t * dx - px, qy = ay + t * dy - py;
        return std::sqrt(qx * qx + qy * qy);
    }
    // Closed-rectangle distance; zero inside a shell and outside its holes.
    double distance(uint64_t p, uint64_t z) const {
        const double x = pc[4 * p], y = pc[4 * p + 1];
        double best = INFINITY;
        for (auto& part : regions[z].parts) {
            const auto& o = part[0];
            bool in = x >= o.x0 && x <= o.x1 && y >= o.y0 && y <= o.y1;
            for (size_t h = 1; h < part.size(); ++h) {
                const auto& q = part[h];
                if (x > q.x0 && x < q.x1 && y > q.y0 && y < q.y1) in = false;
            }
            if (in) return 0;
            for (auto& q : part) {
                const double v[10] = {q.x0, q.y0, q.x1, q.y0, q.x1,
                                      q.y1, q.x0, q.y1, q.x0, q.y0};
                for (int e = 0; e < 4; ++e)
                    best = std::min(best, seg_dist(x, y, v[2 * e], v[2 * e + 1],
                                                   v[2 * e + 2], v[2 * e + 3]));
            }
        }
        return best;
    }
    // Memoized: every page capacity of a matrix compares against the same bag.
    const std::vector<Pair>& oracle(uint32_t op, uint32_t order, double radius,
                                    uint64_t begin, uint64_t count) const {
        auto& out = oracles[std::make_tuple(op, order, radius, begin, count)];
        if (out.empty()) out = compute_oracle(op, order, radius, begin, count);
        return out;
    }

    std::vector<Pair> compute_oracle(uint32_t op, uint32_t order, double radius,
                                     uint64_t begin, uint64_t count) const {
        std::vector<Pair> out;
        for (uint64_t l = begin; l < begin + count; ++l) {
            const uint64_t others = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? rs.size() : points();
            for (uint64_t r = 0; r < others; ++r) {
                const uint64_t p = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? l : r;
                const uint64_t z = order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? r : l;
                if (ps[p] != CUGEO_GEOMETRY_CUDA_NONEMPTY || rs[z] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
                const double d = distance(p, z);
                if (op == CUGEO_GEOMETRY_CUDA_INTERSECTS ? d == 0 : d <= radius) out.emplace_back(l, r);
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    mutable std::map<std::tuple<uint32_t, uint32_t, double, uint64_t, uint64_t>,
                     std::vector<Pair>>
        oracles;
};

struct Run {
    std::vector<Pair> pairs;
    uint64_t nexts = 0, launches = 0, reads = 0, max_launches = 0;
};

Run drain(const context& c, const geometry& p, const cugeo::geometry::cuda::index& idx,
          const cugeo_geometry_cuda_prepared_request& r, uint64_t capacity,
          uint64_t max_nexts) {
    Run run;
    auto cursor = create_cursor(c, p, idx, r);
    while (info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE) {
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto s = descriptor<cugeo_geometry_cuda_stats>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_pair_cursor_next(cursor.get(), capacity, &raw, &s, &d), d);
        result batch(raw);
        const auto n = info(batch).length;
        expect(n <= capacity, "page longer than capacity");
        std::vector<uint64_t> left(n), right(n);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(), right.data(), n, &d), d);
        for (uint64_t i = 0; i < n; ++i) run.pairs.emplace_back(left[i], right[i]);
        ++run.nexts;
        run.launches += s.kernel_launches;
        run.reads += s.scalar_reads;
        run.max_launches = std::max<uint64_t>(run.max_launches, s.kernel_launches);
        expect(s.scalar_reads >= 1, "an ACTIVE next read no progress");
        expect(s.kernel_launches <=
                   cugeo_geometry_cuda::cuda_cpp::kPointRegionMaxLaunchesPerCheckpoint * s.scalar_reads,
               "next ran more than 64 launches between progress reads");
        expect(info(cursor).state != CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE || n == capacity,
               "a page ended before it was full while the domain was incomplete");
        expect(run.nexts < max_nexts, "cursor failed to terminate within bound");
    }
    expect(info(cursor).state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE, "cursor did not finish DONE");
    expect(info(cursor).emitted_rows == run.pairs.size(), "emitted_rows mismatch");
    expect(run.reads >= run.nexts, "fewer progress reads than ACTIVE nexts");
    expect(run.launches <= cugeo_geometry_cuda::cuda_cpp::kPointRegionMaxLaunchesPerCheckpoint * run.reads,
           "launches exceed 64 per progress read");
    auto after = next(cursor, capacity);
    expect(info(after).length == 0, "DONE cursor emitted");
    std::sort(run.pairs.begin(), run.pairs.end());
    return run;
}

struct Op { uint32_t op; double radius; };

cugeo_geometry_cuda_context_options options_for(uint64_t tile, uint64_t work) {
    auto o = descriptor<cugeo_geometry_cuda_context_options>();
    o.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    o.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    o.owned_device_bytes = 2048ull << 20;

    o.host_output_bytes = 64ull << 20;
    o.output_rows = 1 << 20;
    o.point_tile = tile;
    o.work_per_launch = work;
    return o;
}

int run_matrix(const Data& data, uint64_t tile, uint64_t work, bool tight,
               const std::vector<uint64_t>& capacities, const std::vector<Op>& ops,
               bool slices) {
    auto options = options_for(tile, work);
    if (tight) {
        // Measure the owned bytes of inputs and index, then leave headroom whose
        // quarter is below one allocation granule: the wide lane state cannot
        // be admitted, so lanes are exactly min(point_tile, point domain).
        auto c = create_context(options);
        auto p = upload(c, data.point_desc());
        auto z = upload(c, data.region_desc());
        auto idx = prepare(c, z, data.key_desc());
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto m = descriptor<cugeo_geometry_cuda_memory_info>();
        check(cugeo_geometry_cuda_context_get_memory_info(c.get(), &m, &d), d);
        options.owned_device_bytes = m.owned_device_bytes + (7ull << 20);
    }
    auto c = create_context(options);
    auto p = upload(c, data.point_desc());
    auto z = upload(c, data.region_desc());
    auto idx = prepare(c, z, data.key_desc());
    const auto meta = info(idx);
    int configurations = 0;
    for (const auto capacity : capacities)
        for (const auto op : ops)
            for (uint32_t order : {CUGEO_GEOMETRY_CUDA_POINT_REGION, CUGEO_GEOMETRY_CUDA_REGION_POINT})
                for (bool sliced : {false, true}) {
                    if (sliced && !slices) continue;
                    const uint64_t left_rows =
                        order == CUGEO_GEOMETRY_CUDA_POINT_REGION ? data.points() : data.rs.size();
                    const uint64_t begin = sliced ? 3 : 0;
                    const uint64_t count = sliced ? left_rows - 5 : left_rows;
                    auto r = descriptor<cugeo_geometry_cuda_prepared_request>();
                    r.operation = op.op; r.operand_order = order; r.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
                    r.left_offset = begin; r.left_count = count;
                    r.expected_region_identity = meta.region_identity;
                    r.expected_key_version_hi = meta.key_version_hi;
                    r.expected_key_version_lo = meta.key_version_lo;
                    if (op.op == CUGEO_GEOMETRY_CUDA_DWITHIN) {
                        r.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
                        r.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR; r.radius.count = 1;
                        r.radius.scalar_value = op.radius; r.radius.scalar_validity = 1;
                    }
                    const auto& want = data.oracle(op.op, order, op.radius, begin, count);
                    const auto run = drain(c, p, idx, r, capacity, 50000000);
                    // A page that can hold the whole bag drains it in one next.
                    expect(capacity <= want.size() || run.nexts == 1,
                           "a page able to hold the whole bag took several nexts");
                    char label[256];
                    std::snprintf(label, sizeof(label),
                                  "tile=%lu work=%lu tight=%d cap=%lu op=%u r=%.1f order=%u sliced=%d",
                                  (unsigned long)tile, (unsigned long)work, int(tight),
                                  (unsigned long)capacity, op.op, op.radius, order, int(sliced));
                    if (run.pairs != want) {
                        std::fprintf(stderr, "%s: got %zu pairs, oracle %zu\n", label,
                                     run.pairs.size(), want.size());
                        throw std::runtime_error(std::string("pair bag mismatch: ") + label);
                    }
                    expect(!want.empty() || op.op != CUGEO_GEOMETRY_CUDA_INTERSECTS || sliced,
                           "fixture produced no Intersects pairs");
                    std::printf("%s pairs=%zu nexts=%lu launches=%lu reads=%lu max_launches_per_next=%lu\n",
                                label, run.pairs.size(), (unsigned long)run.nexts,
                                (unsigned long)run.launches, (unsigned long)run.reads,
                                (unsigned long)run.max_launches);
                    ++configurations;
                }
    return configurations;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        // Sections (default all): tight_small_pages, tight_large_pages,
        // tile1, work1, wide; "quick" is both tight sections.
        std::vector<std::string> selected(argv + 1, argv + argc);
        const auto run = [&](const char* name) {
            if (selected.empty()) return true;
            for (const auto& s : selected)
                if (s == name || (s == "quick" && !std::strncmp(name, "tight_", 6)))
                    return true;
            return false;
        };
        for (const auto& s : selected)
            expect(s == "quick" || s == "tight_small_pages" || s == "tight_large_pages" ||
                       s == "tile1" || s == "work1" || s == "wide",
                   "unknown section " + s);
        int configurations = 0;
        const std::vector<Op> ops{{CUGEO_GEOMETRY_CUDA_INTERSECTS, 0}, {CUGEO_GEOMETRY_CUDA_DWITHIN, 0.3}};
        const Data small(0.5);
        // Tight: lanes = point_tile < Points. Capacity 1 and 2 stress pending
        // pairs held across nexts; 1024 stresses many lanes claiming at once.
        if (run("tight_small_pages"))
            configurations += run_matrix(small, 33, 128, true, {1, 2}, ops, true);
        if (run("tight_large_pages"))
            configurations += run_matrix(small, 33, 128, true, {1024, 1u << 16}, ops, true);
        if (run("tile1")) configurations += run_matrix(small, 1, 5, true, {2}, ops, false);
        if (run("work1")) configurations += run_matrix(small, 33, 1, true, {1024}, ops, false);
        // Wide: device-sized lanes below the Point count.
        if (run("wide")) {
            const Data big(0.1);
            configurations += run_matrix(big, 4096, 128, false, {1024}, ops, false);
        }
        std::printf("persistent-lane pair bags: %d configurations match the oracle\n",
                    configurations);
    } catch (const std::exception& error) {
        std::cerr << "pair_lanes: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
