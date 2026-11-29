// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A DWithin pair cursor under a shrinking device budget. Its Point order is
// built over the whole domain when the sort storage fits, in row pages when
// only a page's does (point_order_pages > 1), and not at all when not even
// the paged layout fits (point_order_declines == 1). Every budget that
// admits the cursor returns the unbudgeted pair bag, which matches a CPU
// oracle; a budget below the cursor's own state declines with CUGEO_GEOMETRY_CUDA_CAPACITY.
#include "cugeo/geometry/cuda/api.hpp"
#include "row_ordinal_index.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

using namespace cugeo::geometry::cuda;
using Pair = std::pair<uint64_t, uint64_t>;

namespace {

void expect(bool value, const char* why) {
    if (!value) throw std::runtime_error(why);
}

struct BudgetLimit {
    uint64_t owned = 0, base = 0, budget = 0, peak = 0;
    bool armed = false;
};

uint64_t budget_limit(void* state, uint64_t owned) {
    auto& limit = *static_cast<BudgetLimit*>(state);
    limit.owned = owned;
    if (!limit.armed) return UINT64_MAX;
    limit.peak = std::max(limit.peak, owned);
    return limit.base + limit.budget;
}

constexpr int kGrid = 16;      // kGrid x kGrid unit squares two units apart
constexpr double kRadius = 0.7;  // no Point lies exactly this far from a square

struct Scene {
    std::vector<double> point_xy, region_xy;
    std::vector<uint8_t> point_states, point_dimensions;
    std::vector<uint8_t> region_states, region_families, region_dimensions;
    std::vector<uint64_t> row_parts{0}, part_rings{0}, ring_coordinates{0};
    cugeo_geometry_cuda_geometry_desc points = descriptor<cugeo_geometry_cuda_geometry_desc>();
    cugeo_geometry_cuda_geometry_desc regions = descriptor<cugeo_geometry_cuda_geometry_desc>();

    explicit Scene(uint64_t count, uint64_t seed) {
        std::mt19937_64 random(seed);
        for (int j = 0; j < kGrid; ++j)
            for (int i = 0; i < kGrid; ++i) {
                const double x = 2.0 * i, y = 2.0 * j;
                for (auto [px, py] : {std::pair{x, y}, {x + 1, y}, {x + 1, y + 1}, {x, y + 1}, {x, y}})
                    region_xy.insert(region_xy.end(), {px, py, 0.0, 0.0});
                ring_coordinates.push_back(region_xy.size() / 4);
                part_rings.push_back(ring_coordinates.size() - 1);
                row_parts.push_back(part_rings.size() - 1);
                region_states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
                region_families.push_back(3);
                region_dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
            }
        const auto rows = region_states.size();
        regions.kind = CUGEO_GEOMETRY_CUDA_REGION;
        regions.rows = rows;
        regions.parts = regions.rings = rows;
        regions.vertices = region_xy.size() / 4;
        regions.coordinate_stride_bytes = 32;
        regions.coordinates = region_xy.data();
        regions.coordinates_bytes = region_xy.size() * sizeof(double);
        regions.states = region_states.data();
        regions.families = region_families.data();
        regions.dimensions = region_dimensions.data();
        regions.states_bytes = regions.families_bytes = regions.dimensions_bytes = rows;
        regions.row_parts = row_parts.data();
        regions.part_rings = part_rings.data();
        regions.ring_coordinates = ring_coordinates.data();
        regions.row_parts_bytes = regions.part_rings_bytes = regions.ring_coordinates_bytes = (rows + 1) * 8;
        regions.identity = {91, 1, 91, 1, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 3857};

        // Half-integer Points over the grid and a margin around it.
        point_xy.assign(count * 4, 0.0);
        point_states.assign(count, CUGEO_GEOMETRY_CUDA_NONEMPTY);
        point_dimensions.assign(count, CUGEO_GEOMETRY_CUDA_XY);
        for (uint64_t row = 0; row < count; ++row) {
            point_xy[4 * row] = 0.5 * double(random() % (4 * kGrid + 4)) - 1.0;
            point_xy[4 * row + 1] = 0.5 * double(random() % (4 * kGrid + 4)) - 1.0;
            if (row % 97 == 0) point_states[row] = CUGEO_GEOMETRY_CUDA_NULL;
        }
        points.kind = CUGEO_GEOMETRY_CUDA_POINT;
        points.rows = points.vertices = count;
        points.coordinate_stride_bytes = 32;
        points.coordinates = point_xy.data();
        points.coordinates_bytes = point_xy.size() * sizeof(double);
        points.states = point_states.data();
        points.dimensions = point_dimensions.data();
        points.states_bytes = points.dimensions_bytes = count;
        points.identity = {92, 1, 92, 1, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 3857};
    }

    std::vector<Pair> oracle() const {
        std::vector<Pair> pairs;
        for (uint64_t row = 0; row < point_states.size(); ++row) {
            if (point_states[row] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
            const double x = point_xy[4 * row], y = point_xy[4 * row + 1];
            for (uint64_t region = 0; region < region_states.size(); ++region) {
                const double x0 = 2.0 * double(region % kGrid), y0 = 2.0 * double(region / kGrid);
                const double dx = std::max({x0 - x, 0.0, x - x0 - 1});
                const double dy = std::max({y0 - y, 0.0, y - y0 - 1});
                if (std::sqrt(dx * dx + dy * dy) <= kRadius) pairs.emplace_back(row, region);
            }
        }
        std::sort(pairs.begin(), pairs.end());
        return pairs;
    }
};

struct Drained {
    std::vector<Pair> pairs;
    cugeo_geometry_cuda_pair_cursor_telemetry telemetry{};
};

Drained drain(const context& c, const geometry& points, const index& prepared, uint64_t count) {
    const auto metadata = info(prepared);
    auto request = descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    request.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS;
    request.left_count = count;
    request.expected_region_identity = metadata.region_identity;
    request.expected_key_version_hi = metadata.key_version_hi;
    request.expected_key_version_lo = metadata.key_version_lo;
    request.radius = descriptor<cugeo_geometry_cuda_radius_desc>();
    request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    request.radius.count = 1;
    request.radius.scalar_value = kRadius;
    request.radius.scalar_validity = 1;
    auto cursor = create_cursor(c, points, prepared, request);
    Drained out;
    while (info(cursor).state != CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
        auto d = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto s = descriptor<cugeo_geometry_cuda_stats>();
        cugeo_geometry_cuda_result* raw = nullptr;
        check(cugeo_geometry_cuda_pair_cursor_next(cursor.get(), uint64_t(1) << 16, &raw, &s, &d), d);
        result batch(raw);
        const auto n = info(batch).length;
        std::vector<uint64_t> left(n), right(n);
        check(cugeo_geometry_cuda_result_copy_pairs_host(batch.get(), left.data(), right.data(), n, &d), d);
        for (uint64_t i = 0; i < n; ++i) out.pairs.emplace_back(left[i], right[i]);
    }
    out.telemetry = telemetry(cursor);
    std::sort(out.pairs.begin(), out.pairs.end());
    return out;
}

}  // namespace

int main() {
    try {
        const uint64_t count = uint64_t(1) << 19;
        BudgetLimit limit;
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = uint64_t(1) << 30;

        options.host_output_bytes = uint64_t(64) << 20;
        options.output_rows = uint64_t(1) << 24;
        options.point_tile = 4096;
        options.work_per_launch = 8192;
        options.owned_device_limit = budget_limit;
        options.owned_device_limit_state = &limit;
        auto c = create_context(options);
        Scene scene(count, 81);
        auto points = upload(c, scene.points);
        auto regions = upload(c, scene.regions);
        auto prepared = row_ordinal_index::prepare(c, regions);

        const auto arm = [&](uint64_t budget) {
            limit.base = limit.peak = limit.owned;
            limit.budget = budget;
            limit.armed = true;
        };
        arm(UINT64_MAX / 2);
        const auto reference = drain(c, points, prepared, count);
        limit.armed = false;
        const auto needed = limit.peak - limit.base;
        expect(reference.pairs == scene.oracle(), "unbudgeted DWithin cursor differs from the oracle");
        expect(reference.telemetry.point_order_pages == 1 &&
                   reference.telemetry.point_order_declines == 0,
               "unbudgeted cursor did not order the whole domain");
        uint64_t paged = 0, unordered = 0, declined = 0, most_pages = 0;
        const uint64_t step = 128 << 10;
        for (uint64_t cut = step; cut < needed && cut <= (24ull << 20); cut += step) {
            arm(needed - cut);
            Drained got;
            try {
                got = drain(c, points, prepared, count);
            } catch (const error& failure) {
                limit.armed = false;
                expect(failure.status() == CUGEO_GEOMETRY_CUDA_CAPACITY, "a budget refusal other than CUGEO_GEOMETRY_CUDA_CAPACITY");
                ++declined;
                continue;
            }
            limit.armed = false;
            expect(limit.peak - limit.base <= needed - cut, "cursor passed its budget");
            expect(got.pairs == reference.pairs, "budgeted DWithin cursor changed the pair bag");
            const auto& t = got.telemetry;
            expect(t.point_order_declines == (t.point_order_pages ? 0u : 1u),
                   "point order neither built nor declined");
            unordered += t.point_order_declines;
            if (t.point_order_pages > 1) {
                ++paged;
                most_pages = std::max(most_pages, t.point_order_pages);
                expect(t.point_order_pages <= count / (uint64_t(1) << 15) + 1,
                       "point order pages below the floor");
            }
        }
        std::cout << "pair cursor budget: " << reference.pairs.size() << " pairs, " << paged
                  << " paged (up to " << most_pages << " pages), " << unordered << " unordered, "
                  << declined << " declined\n";
        expect(paged > 0 && most_pages > 1 && unordered > 0, "the sweep missed the paged or unordered order");
        std::cout << "pair cursor budget: ok\n";
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << "pair cursor budget: " << failure.what() << '\n';
        return 1;
    }
}
