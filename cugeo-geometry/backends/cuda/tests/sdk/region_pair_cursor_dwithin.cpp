// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Captured distance_pairs_postgis.tsv and validity answers use the band
// 2^-45 S + 2^-510; radius zero uses exact rational intersection.

#include "../proximity/postgis_fixture.hpp"
#include "indexed_distance_fixture.hpp"
#include "validity_shapes.hpp"

#include <cfloat>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <tuple>

namespace {

namespace rp = region_pair_fixture;
namespace dt = distance_test;
namespace pf = proximity_fixture;
namespace id = indexed_distance;
using id::Accumulators;
using id::accumulators;
using id::prepare;
using id::random_rows;
using id::Side;
using id::upload;
using rp::expect;
using rp::Row;

cugeo_geometry_cuda_region_pair_request request(const Side& left, const Side& right, double radius,
                                  bool right_first = false) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto left_info = rp::descriptor<cugeo_geometry_cuda_index_info>();
    auto right_info = rp::descriptor<cugeo_geometry_cuda_index_info>();
    rp::call(cugeo_geometry_cuda_index_get_info(left.index, &left_info, &diagnostic), diagnostic, "left info");
    rp::call(cugeo_geometry_cuda_index_get_info(right.index, &right_info, &diagnostic), diagnostic,
             "right info");
    auto out = rp::descriptor<cugeo_geometry_cuda_region_pair_request>();
    out.operation = CUGEO_GEOMETRY_CUDA_DWITHIN;
    out.flags = right_first ? CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST : 0;
    out.radius = radius;
    out.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    out.left_count = left.rows;
    out.expected_left_identity = left_info.region_identity;
    out.expected_right_identity = right_info.region_identity;
    return out;
}

cugeo_geometry_cuda_status create(dt::Fixture& f, const Side& left, const Side& right,
                    const cugeo_geometry_cuda_region_pair_request& q, cugeo_geometry_cuda_region_pair_cursor** cursor,
                    std::string* message = nullptr) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto status = cugeo_geometry_cuda_region_pair_cursor_create(f.context, left.index, right.index, &q,
                                                        cursor, nullptr, &diagnostic);
    if (message) *message = diagnostic.message;
    return status;
}

struct Run {
    rp::PairBag bag;
    cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry{};
};

Run run(dt::Fixture& f, const Side& left, const Side& right, const cugeo_geometry_cuda_region_pair_request& q,
        uint64_t capacity, bool retry = false) {
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    std::string message;
    const auto status = create(f, left, right, q, &cursor, &message);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        rp::fail("DWithin cursor create: " + message + " (status " + std::to_string(status) + ")");
    Run out;
    try {
        out.bag = rp::drain(cursor, capacity, retry);
        out.telemetry = rp::descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
        auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
        rp::call(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &out.telemetry, &diagnostic),
                 diagnostic, "telemetry");
    } catch (...) {
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        throw;
    }
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    return out;
}

// Expected pairs of `q` over the accumulators (keys from `right` when keyed).
rp::PairBag expected(const Accumulators& acc, const Side& left, const Side& right,
                     const cugeo_geometry_cuda_region_pair_request& q) {
    const bool right_first = q.flags & CUGEO_GEOMETRY_CUDA_REGION_PAIR_RIGHT_FIRST;
    const bool keyed = q.key_relation == CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
    rp::PairBag out;
    for (uint64_t i = q.left_offset; i < q.left_offset + q.left_count; ++i)
        for (uint64_t j = 0; j < right.rows; ++j) {
            const double a = acc.at(i, j, right_first);
            if (std::isnan(a) || !(q.radius >= a)) continue;
            if (keyed && !(right.keys.empty() ? i < j
                                              : right.key_valid[i] && right.key_valid[j] &&
                                                    right.keys[i] < right.keys[j]))
                continue;
            out.emplace(i, j);
        }
    return out;
}

void compare(const rp::PairBag& actual, const rp::PairBag& wanted, const std::string& what) {
    if (actual == wanted) return;
    std::size_t missing = 0, extra = 0;
    for (const auto& pair : wanted) missing += actual.count(pair) == 0;
    for (const auto& pair : actual) extra += wanted.count(pair) == 0;
    for (const auto& pair : wanted)
        if (!actual.count(pair)) {
            std::cerr << "first missing pair (" << pair.first << ", " << pair.second << ")\n";
            break;
        }
    for (const auto& pair : actual)
        if (!wanted.count(pair)) {
            std::cerr << "first extra pair (" << pair.first << ", " << pair.second << ")\n";
            break;
        }
    rp::fail(what + ": " + std::to_string(actual.size()) + " pairs, expected " +
             std::to_string(wanted.size()) + " (" + std::to_string(missing) + " missing, " +
             std::to_string(extra) + " extra)");
}

bool indexable(const std::string& wkt) {
    if (wkt.find("EMPTY") != std::string::npos) return false;
    for (const char* prefix : {"POINT(", "LINESTRING(", "POLYGON(", "MULTIPOLYGON("})
        if (wkt.rfind(prefix, 0) == 0) return true;
    return false;
}

// --sampled reduces tested radii, not the joined row domain.
void corpus(dt::Fixture& f, const std::vector<dt::Reference>& refs, std::size_t step) {
    std::vector<std::optional<std::string>> lefts, rights;
    std::vector<const dt::Reference*> kept;
    for (const auto& r : refs) {
        if (!indexable(r.left) || !indexable(r.right)) continue;
        lefts.emplace_back(r.left);
        rights.emplace_back(r.right);
        kept.push_back(&r);
    }
    expect(kept.size() > 150, "too few indexable corpus pairs");
    Side left, right;
    left.geometry = f.decode(lefts, CUGEO_GEOMETRY_CUDA_ANY, 4326, 7001);
    right.geometry = f.decode(rights, CUGEO_GEOMETRY_CUDA_ANY, 4326, 7002);
    left.rows = right.rows = kept.size();
    left.nonempty.assign(kept.size(), 1);
    right.nonempty.assign(kept.size(), 1);
    prepare(f, left);
    prepare(f, right);
    const auto acc = accumulators(f, left, right);
    const auto left_parts = dt::exact_rows(f, left.geometry.value);
    const auto right_parts = dt::exact_rows(f, right.geometry.value);
    std::size_t cursors = 0, checked = 0, either = 0, zero = 0, placed = 0;
    for (std::size_t k = 0; k < kept.size(); k += step) {
        const auto [scale, finite] = dt::magnitude(left_parts[k], right_parts[k]);
        const double band = exact_distance::reference_band(scale);
        const std::optional<bool> meet =
            finite ? std::optional<bool>(exact_distance::rows_meet(left_parts[k], right_parts[k]))
                   : std::nullopt;
        for (const auto& radius : kept[k]->radii) {
            for (int order = 0; order < 2; ++order) {
                const auto q = request(left, right, radius.value, order == 1);
                const auto out = run(f, left, right, q, UINT64_C(1) << 20);
                compare(out.bag, expected(acc, left, right, q),
                        "corpus radius " + std::to_string(radius.value) + " order " +
                            std::to_string(order));
                ++cursors;
                bool owed = radius.expected[order];
                const auto how = pf::owed_at(
                    radius.value, pf::Bracket::of(kept[k]->distance[order]), band, meet);
                if (how == pf::Owed::meet) {
                    owed = *meet;
                    ++zero;
                } else if (how == pf::Owed::either) {
                    ++either;
                    continue;
                }
                const bool hit = out.bag.count({k, k}) != 0;
                expect(hit == owed,
                       "corpus pair " + std::to_string(k) + " (" + kept[k]->left.substr(0, 50) +
                           " | " + kept[k]->right.substr(0, 50) + ") radius " +
                           std::to_string(radius.value) + " order " + std::to_string(order));
                ++checked;
            }
        }
        for (int order = 0; order < 2; ++order) {
            const auto& stored = kept[k]->distance[order];
            if (!stored) continue;
            for (const auto& [radius, owed] :
                 {std::pair{*stored - 2 * band, false}, std::pair{*stored + 2 * band, true}}) {
                if (!(radius >= 0 && radius < double(FLT_MAX))) continue;
                const auto q = request(left, right, radius, order == 1);
                const auto out = run(f, left, right, q, UINT64_C(1) << 20);
                compare(out.bag, expected(acc, left, right, q),
                        "corpus placed radius " + std::to_string(radius) + " order " +
                            std::to_string(order));
                ++cursors;
                expect((out.bag.count({k, k}) != 0) == owed,
                       "corpus pair " + std::to_string(k) + " placed radius " +
                           std::to_string(radius) + " order " + std::to_string(order));
                ++placed;
            }
        }
    }
    std::cout << "corpus: " << kept.size() << " indexable pairs, " << cursors << " cursors, "
              << checked << " answers owed (" << zero << " at radius 0, decided exactly), "
              << either << " inside the band, " << placed
              << " at radii two bands from the stored distance\n";
    expect(zero != 0 && placed != 0, "the corpus owed no answer outside the band");
}

// The touching polygon of long_edges reflected across y = x, its shell
// subdivided to 35 vertices with the touching one at index 32.
std::string reflected_touching() {
    std::string shell = "POLYGON((0 -3";
    for (int k = 1; k < 30; ++k) {
        std::ostringstream y;
        y.precision(17);
        y << -3 + k * 0.03125;
        shell += ",0 " + y.str();
    }
    return shell + ",0 -2,1 -2,5 0,1 -3,0 -3),(0.2 -2.8,0.8 -2.8,0.8 -2.2,0.2 -2.2,0.2 -2.8))";
}

// Very long edges can round intersection parameters into [0, 1] even when
// the boxes are disjoint; stored distance_pairs_postgis.tsv answers catch this.
void long_edges(dt::Fixture& f, const std::vector<dt::Reference>& refs) {
    const std::string square = "POLYGON((-3 0,-2 0,-2 1,-3 1,-3 0))";
    const std::vector<std::pair<std::string, std::string>> cases{
        {"POLYGON((0 0,1e39 0,1e39 1,0 1,0 0))", square},
        {"POLYGON((0 0,1e17 0,1e17 1,0 1,0 0))", square},
        {"LINESTRING(1e17 1,0 1)", "LINESTRING(-2 0,-2 1)"},
        {"POLYGON((0 0,1e17 0,1e17 1,0 1,0 0))",
         "POLYGON((-3 0,-2 0,-2 1,0 5,-3 1,-3 0),(-2.8 0.2,-2.8 0.8,-2.2 0.8,-2.2 0.2,-2.8 0.2))"},
        {"POLYGON((0 0,0 1e17,1 1e17,1 0,0 0))", "POLYGON((0 -3,0 -2,1 -2,1 -3,0 -3))"},
        {"POLYGON((0 0,0 1e17,1 1e17,1 0,0 0))", reflected_touching()},
        {"LINESTRING(-2 -1,-2 -0.5)", "POLYGON((1e17 -1e17,0 0,1e17 0,1e17 -1e17))"},
        {"POLYGON((-2 -1,-2 -0.5,-3 -0.5,-2 -1))", "POLYGON((1e17 -1e17,0 0,1e17 0,1e17 -1e17))"},
        {"LINESTRING(-2 -1,-2 -0.5)", "POLYGON((1e30 -1e30,0 0,1e30 0,1e30 -1e30))"},
        {"MULTIPOLYGON(((-1 0,-0.5 0,-0.5 1,-1 1,-1 0)),((0 0,1e17 0,1e17 1,0 1,0 0)))", square},
        {"MULTILINESTRING((-1 0.5,-0.5 0.5),(1e17 1,0 1))", "LINESTRING(-2 0,-2 1)"}};
    std::vector<const dt::Reference*> kept;
    std::vector<std::size_t> all, indexed;
    for (const auto& [l, r] : cases) {
        const dt::Reference* found = nullptr;
        for (const auto& ref : refs)
            if (ref.left == l && ref.right == r) found = &ref;
        expect(found && found->distance[0] && found->distance[1],
               "no PostGIS distance in the corpus for " + l + " | " + r);
        if (indexable(l) && indexable(r)) indexed.push_back(kept.size());
        all.push_back(kept.size());
        kept.push_back(found);
    }
    // Two columns whose row k holds the case ids[k].
    const auto columns = [&](const std::vector<std::size_t>& ids, uint64_t identity) {
        std::vector<std::optional<std::string>> lefts, rights;
        for (const auto k : ids) {
            lefts.emplace_back(cases[k].first);
            rights.emplace_back(cases[k].second);
        }
        std::pair<Side, Side> out;
        out.first.geometry = f.decode(lefts, CUGEO_GEOMETRY_CUDA_ANY, 4326, identity);
        out.second.geometry = f.decode(rights, CUGEO_GEOMETRY_CUDA_ANY, 4326, identity + 1);
        for (auto* side : {&out.first, &out.second}) {
            side->rows = ids.size();
            side->nonempty.assign(ids.size(), 1);
        }
        return out;
    };
    // The band of each case, by case.
    std::vector<double> bands;
    {
        const auto [left, right] = columns(all, 7003);
        const auto acc = accumulators(f, left, right);
        const auto left_parts = dt::exact_rows(f, left.geometry.value);
        const auto right_parts = dt::exact_rows(f, right.geometry.value);
        for (std::size_t k = 0; k < kept.size(); ++k) {
            const auto [scale, finite] = dt::magnitude(left_parts[k], right_parts[k]);
            expect(finite, "long-edge pairs are finite");
            bands.push_back(exact_distance::reference_band(scale));
            const bool meet = exact_distance::rows_meet(left_parts[k], right_parts[k]);
            for (int order = 0; order < 2; ++order) {
                const double value = acc.at(k, k, order == 1);
                const auto what = "ST_Distance of long-edge pair " + std::to_string(k) +
                                  " order " + std::to_string(order) + ": " +
                                  std::to_string(value);
                expect((value == 0) == meet, what + ", zero exactly when the rows meet");
                expect(std::fabs(value - *kept[k]->distance[order]) <= bands[k], what);
            }
        }
    }
    auto [left, right] = columns(indexed, 7005);
    prepare(f, left);
    prepare(f, right);
    const auto acc = accumulators(f, left, right);
    for (const double radius : {1.0, 2.0})
        for (int order = 0; order < 2; ++order) {
            const auto q = request(left, right, radius, order == 1);
            const auto bag = run(f, left, right, q, 64).bag;
            for (std::size_t k = 0; k < indexed.size(); ++k) {
                const double stored = *kept[indexed[k]]->distance[order];
                if (std::fabs(radius - stored) <= bands[indexed[k]]) continue;
                expect(bag.count({k, k}) == (radius >= stored),
                       "ST_DWithin of long-edge pair " + std::to_string(indexed[k]) +
                           " at radius " + std::to_string(radius) + " order " +
                           std::to_string(order));
            }
            compare(bag, expected(acc, left, right, q),
                    "long-edge pairs radius " + std::to_string(radius));
        }
}

// Radii at and one step below accumulators sampled from the oracle, and the
// fixed ones.
std::vector<double> radii_of(const Accumulators& acc, std::mt19937_64& rng) {
    std::vector<double> radii{0.0, -0.0, 0.5, 1.75, 4.0};
    std::uniform_int_distribution<std::size_t> pick(0, acc.values[0].size() - 1);
    for (int n = 0; n < 4; ++n) {
        const double a = acc.values[0][pick(rng)];
        if (std::isnan(a) || a >= 8) continue;
        radii.push_back(a);
        radii.push_back(std::nextafter(a, -INFINITY));
    }
    return radii;
}

void random_two_input() {
    dt::Fixture f(64);
    std::mt19937_64 rng(20261004);
    rp::HostRegions left_rows(random_rows(rng, 400), 4326, 801);
    rp::HostRegions right_rows(random_rows(rng, 700), 4326, 802);
    auto left = upload(f, left_rows), right = upload(f, right_rows);
    const auto acc = accumulators(f, left, right);
    std::size_t pairs = 0;
    for (const double radius : radii_of(acc, rng)) {
        for (const bool right_first : {false, true}) {
            auto q = request(left, right, radius, right_first);
            const auto out = run(f, left, right, q, 64, pairs == 0);
            compare(out.bag, expected(acc, left, right, q),
                    "random radius " + std::to_string(radius));
            pairs += out.bag.size();
            // Box pruning: far fewer candidates than the Cartesian product.
            expect(out.telemetry.bbox_candidate_pairs < left.rows * right.rows / 4,
                   "DWithin box pruning kept too many candidates");
            expect(out.telemetry.exact_match_pairs == out.bag.size(),
                   "DWithin match telemetry");
        }
        // A sliced left domain.
        auto q = request(left, right, radius);
        q.left_offset = 37;
        q.left_count = 211;
        const auto out = run(f, left, right, q, 64);
        compare(out.bag, expected(acc, left, right, q), "sliced radius " + std::to_string(radius));
    }
    std::cout << "random two-input: " << pairs << " pairs\n";
}

void random_self_join() {
    dt::Fixture f(64);
    std::mt19937_64 rng(77);
    rp::HostRegions rows(random_rows(rng, 500), 4326, 803);
    std::vector<int64_t> keys(rows.rows.size());
    std::vector<uint8_t> valid(rows.rows.size(), 1);
    for (std::size_t i = 0; i < keys.size(); ++i) keys[i] = int64_t((i * 7919) % 211);
    valid[3] = valid[100] = 0;
    auto side = upload(f, rows, keys, valid);
    const auto acc = accumulators(f, side, side);
    for (const double radius : {0.0, 1.25, 3.5}) {
        auto q = request(side, side, radius);
        auto info = rp::descriptor<cugeo_geometry_cuda_index_info>();
        auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
        rp::call(cugeo_geometry_cuda_index_get_info(side.index, &info, &diagnostic), diagnostic, "info");
        q.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_STRICT_ASCENDING;
        q.expected_key_version_hi = info.key_version_hi;
        q.expected_key_version_lo = info.key_version_lo;
        compare(run(f, side, side, q, 64).bag, expected(acc, side, side, q),
                "keyed self-join radius " + std::to_string(radius));
        auto none = request(side, side, radius, true);
        compare(run(f, side, side, none, 64).bag, expected(acc, side, side, none),
                "unkeyed self-join radius " + std::to_string(radius));
    }
}

// A Point-layout column indexes as family-1 region rows (NULL and EMPTY
// rows hold none): its ST_DWithin pairs against a region index, from either
// side, and with itself equal the unpruned accumulators.
void point_layout_index() {
    dt::Fixture f(64);
    std::mt19937_64 rng(5);
    auto points = id::point_side(f, rng, 300, 901);
    prepare(f, points);
    rp::HostRegions region_rows(random_rows(rng, 300), 4326, 902);
    auto regions = upload(f, region_rows);
    const auto mixed = accumulators(f, points, regions);
    const auto reverse = accumulators(f, regions, points);
    const auto self = accumulators(f, points, points);
    for (const double radius : {0.0, 1.5, 4.0}) {
        for (const bool right_first : {false, true}) {
            auto q = request(points, regions, radius, right_first);
            compare(run(f, points, regions, q, 64).bag, expected(mixed, points, regions, q),
                    "Point index x regions radius " + std::to_string(radius));
            q = request(regions, points, radius, right_first);
            compare(run(f, regions, points, q, 64).bag, expected(reverse, regions, points, q),
                    "regions x Point index radius " + std::to_string(radius));
            q = request(points, points, radius, right_first);
            compare(run(f, points, points, q, 64).bag, expected(self, points, points, q),
                    "Point index self-join radius " + std::to_string(radius));
        }
    }
}

// Coordinates at and beyond the binary32 range: clamped boxes prove nothing,
// so no pair the accumulator admits is pruned.
void extreme_coordinates() {
    dt::Fixture f;
    const double big = 1e39, huge = 1e300;
    rp::HostRegions left_rows({rp::point(big, 0), rp::point(-big, 0), rp::point(huge, huge),
                               rp::linestring({{big, 1}, {big, 9}}),
                               rp::point(3.4e38, 0), rp::point(0, 0)},
                              4326, 811);
    rp::HostRegions right_rows({rp::point(big, 5), rp::point(huge, huge + 1e290),
                                rp::linestring({{big + 1e24, -4}, {big + 1e24, 0.5}}),
                                rp::point(3.4e38, 7), rp::point(-3.4e38, 0),
                                rp::polygon(rp::rectangle(1, 1, 2, 2))},
                               4326, 812);
    auto left = upload(f, left_rows), right = upload(f, right_rows);
    const auto acc = accumulators(f, left, right);
    for (const double radius : {0.0, 5.0, 7.0, 1e24, 1e38, double(FLT_MAX), 1e300,
                                std::numeric_limits<double>::infinity()})
        for (const bool right_first : {false, true}) {
            const auto q = request(left, right, radius, right_first);
            compare(run(f, left, right, q, 1024).bag, expected(acc, left, right, q),
                    "extreme radius " + std::to_string(radius));
        }
}

// Polygons whose boxes are disjoint, one past the binary32 range:
// POLYGON((0 0,1e39 0,1e39 1,0 1,0 0)) and POLYGON((-3 0,-2 0,-2 1,-3 1,-3 0)),
// 2 apart, and the same pair with x and y swapped (boxes disjoint in y only).
// The candidates of the 1e39 edges carry a tolerance far above 2, so
// ST_Distance is positive (the rectangles are disjoint) and at most 2 plus
// the tolerance of the two short edges, 2^-48 sqrt(5) + 2^-511 < 2^-46.
// ST_DWithin is false at radius 0, true at 2 + 2^-40, and equals the
// accumulator oracle at 1 and 2, in both argument orders and with either
// polygon's index on the left.
void past_binary32_disjoint_boxes() {
    struct Rectangle {
        double xmin, ymin, xmax, ymax;
    };
    for (const bool transposed : {false, true}) {
        const auto oriented = [&](Rectangle r) {
            return transposed ? Rectangle{r.ymin, r.xmin, r.ymax, r.xmax} : r;
        };
        const auto wide = oriented({0, 0, 1e39, 1}), near = oriented({-3, 0, -2, 1});
        const double gap = std::hypot(std::fmax(0., std::fmax(near.xmin - wide.xmax,
                                                              wide.xmin - near.xmax)),
                                      std::fmax(0., std::fmax(near.ymin - wide.ymax,
                                                              wide.ymin - near.ymax)));
        expect(gap == 2., "the rectangles are 2 apart");
        dt::Fixture f;
        const auto rows = [](Rectangle r, uint64_t identity) {
            return rp::HostRegions({rp::polygon(rp::rectangle(r.xmin, r.ymin, r.xmax, r.ymax))},
                                   4326, identity);
        };
        auto left = upload(f, rows(wide, 841)), right = upload(f, rows(near, 842));
        for (const auto& [first, second] :
             {std::pair{&left, &right}, std::pair{&right, &left}}) {
            const auto acc = accumulators(f, *first, *second);
            for (const bool reversed : {false, true})
                expect(acc.at(0, 0, reversed) > 0 && acc.at(0, 0, reversed) <= gap + 0x1p-46,
                       std::string("ST_Distance past the binary32 range") +
                           (transposed ? ", transposed" : ""));
            for (const bool right_first : {false, true})
                for (const double radius : {0.0, 1.0, gap, gap + 0x1p-40}) {
                    const auto what = "past binary32 radius " + std::to_string(radius) +
                                      (right_first ? " right first" : " left first") +
                                      (first == &left ? "" : ", near polygon indexed left") +
                                      (transposed ? ", transposed" : "");
                    const auto q = request(*first, *second, radius, right_first);
                    const auto bag = run(f, *first, *second, q, 64).bag;
                    compare(bag, expected(acc, *first, *second, q), what);
                    if (radius == 0.0) compare(bag, rp::PairBag{}, what);
                    if (radius > gap) compare(bag, rp::PairBag{{0, 0}}, what);
                }
        }
    }
}

void guards_and_errors() {
    dt::Fixture f;
    rp::HostRegions left_rows({rp::polygon(rp::rectangle(0, 0, 2, 2)), rp::null_polygon(),
                               rp::empty_polygon(), rp::linestring({{5, 0}, {5, 4}})},
                              4326, 821);
    rp::HostRegions right_rows({rp::point(3, 1), rp::empty_linestring(),
                                rp::polygon(rp::rectangle(2, 0, 3, 1)), rp::null_linestring()},
                               4326, 822);
    rp::HostRegions other_crs({rp::point(3, 1)}, 3857, 823);
    auto left = upload(f, left_rows), right = upload(f, right_rows),
         mercator = upload(f, other_crs);
    using Bag = rp::PairBag;
    auto pairs = [&](double radius) { return run(f, left, right, request(left, right, radius), 64).bag; };
    // (0, 2) touch, (0, 0) and (3, 0) are 1 and 2 apart, (3, 2) is 2 apart.
    compare(pairs(0.0), Bag{{0, 2}}, "zero radius");
    compare(pairs(-0.0), Bag{{0, 2}}, "negative zero radius");
    compare(pairs(1.0), Bag{{0, 0}, {0, 2}}, "unit radius");
    compare(pairs(2.0), Bag{{0, 0}, {0, 2}, {3, 0}, {3, 2}}, "radius 2");
    compare(pairs(std::numeric_limits<double>::quiet_NaN()), Bag{}, "NaN radius");
    const Bag all{{0, 0}, {0, 2}, {3, 0}, {3, 2}};
    compare(pairs(double(FLT_MAX)), all, "FLT_MAX radius");
    compare(pairs(std::numeric_limits<double>::infinity()), all, "infinite radius");

    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    std::string message;
    expect(create(f, left, right, request(left, right, -1.0), &cursor, &message) ==
                   CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS &&
               message == "Tolerance cannot be less than zero\n",
           "negative radius: " + message);
    expect(create(f, left, mercator, request(left, mercator, -1.0), &cursor, &message) ==
               CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
           "the radius error precedes the SRID error");
    expect(create(f, left, mercator, request(left, mercator, 1.0), &cursor, &message) ==
                   CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               message == "LWGEOM_dwithin: Operation on mixed SRID geometries (Polygon, 4326) "
                          "!= (Point, 3857)",
           "SRID mismatch: " + message);
    // The SQL oracle names the operands in SQL argument order.
    expect(create(f, left, mercator, request(left, mercator, 1.0, true), &cursor, &message) ==
                   CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               message == "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 3857) "
                          "!= (Polygon, 4326)",
           "SRID mismatch in reversed argument order: " + message);
    // An empty left domain evaluates no pair and raises nothing.
    auto empty_domain = request(left, right, -1.0);
    empty_domain.left_count = 0;
    compare(run(f, left, right, empty_domain, 64).bag, Bag{}, "empty domain");
    // ST_DWithin is strict: a side whose rows are all NULL evaluates no pair,
    // so neither error is raised; an EMPTY row is evaluated and raises.
    const auto domain = [&](cugeo_geometry_cuda_region_pair_request q, uint64_t offset) {
        q.left_offset = offset;
        q.left_count = 1;
        return q;
    };
    compare(run(f, left, right, domain(request(left, right, -1.0), 1), 64).bag, Bag{},
            "negative radius over a NULL-only left domain");
    compare(run(f, left, mercator, domain(request(left, mercator, 1.0), 1), 64).bag, Bag{},
            "SRID mismatch over a NULL-only left domain");
    expect(create(f, left, right, domain(request(left, right, -1.0), 2), &cursor, &message) ==
               CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
           "negative radius over an EMPTY-only left domain: " + message);
    expect(create(f, left, mercator, domain(request(left, mercator, 1.0), 2), &cursor,
                  &message) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               message == "LWGEOM_dwithin: Operation on mixed SRID geometries (Polygon, 4326) "
                          "!= (Point, 3857)",
           "SRID mismatch over an EMPTY-only left domain: " + message);
    // The diagnostic names the domain's own first row: row 3, a LineString,
    // where row 0 is a Polygon. The SQL oracle raises this message for
    // ST_DWithin('SRID=4326;LINESTRING(5 0,5 4)', 'SRID=3857;POINT(3 1)', 1).
    expect(create(f, left, mercator, domain(request(left, mercator, 1.0), 3), &cursor,
                  &message) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               message == "LWGEOM_dwithin: Operation on mixed SRID geometries (LineString, 4326) "
                          "!= (Point, 3857)",
           "SRID mismatch over a left domain at an offset: " + message);
    rp::HostRegions null_rows({rp::null_polygon(), rp::null_linestring()}, 3857, 824);
    auto nulls = upload(f, null_rows);
    compare(run(f, left, nulls, request(left, nulls, -1.0), 64).bag, Bag{},
            "negative radius against a NULL-only right index");
    compare(run(f, left, nulls, request(left, nulls, 1.0), 64).bag, Bag{},
            "SRID mismatch against a NULL-only right index");
    compare(run(f, nulls, left, request(nulls, left, -1.0), 64).bag, Bag{},
            "negative radius over a NULL-only left index");

    auto bad = request(left, right, 1.0);
    bad.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    expect(create(f, left, right, bad, &cursor) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "a radius under ST_Intersects was admitted");
    bad = request(left, right, 0.0, true);
    bad.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
    expect(create(f, left, right, bad, &cursor) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "the argument-order flag under ST_Intersects was admitted");
    bad = request(left, right, 1.0);
    bad.flags = CUGEO_GEOMETRY_CUDA_REGION_PAIR_FIRST_MATCH << 1;
    expect(create(f, left, right, bad, &cursor) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "an unknown DWithin flag was admitted");
}

void validity_shapes(const std::string& directory) {
    dt::Fixture f;
    const auto rows_of = [](const std::vector<validity::Shape>& shapes) {
        std::vector<Row> out;
        for (const auto& shape : shapes)
            out.push_back({shape.empty() ? uint8_t(CUGEO_GEOMETRY_CUDA_EMPTY) : uint8_t(CUGEO_GEOMETRY_CUDA_NONEMPTY),
                           shape.family(), shape.parts});
        return out;
    };
    const auto shapes = validity::shapes(directory + "/shapes.tsv");
    const auto probes = validity::shapes(directory + "/probes.tsv");
    rp::HostRegions shape_rows(rows_of(shapes), 4326, 831), probe_rows(rows_of(probes), 4326, 832);
    shape_rows.assurance = probe_rows.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
    auto left = upload(f, shape_rows), right = upload(f, probe_rows);
    std::map<int, uint64_t> shape_row, probe_row;
    for (uint64_t i = 0; i < shapes.size(); ++i) shape_row[shapes[i].id] = i;
    for (uint64_t i = 0; i < probes.size(); ++i) probe_row[probes[i].id] = i;
    // Per (shape row, probe row): the stored answers by radius with the shape
    // first and with the probe first.
    std::map<std::pair<uint64_t, uint64_t>, std::vector<std::tuple<double, bool, bool>>> stored;
    std::set<double> radii;
    for (const auto& row : validity::table(directory + "/dwithin.tsv")) {
        stored[{shape_row.at(std::stoi(row[0])), probe_row.at(std::stoi(row[1]))}].push_back(
            {std::stod(row[2]), row[3] == "t", row[4] == "t"});
        radii.insert(std::stod(row[2]));
    }
    // Per radius and order, the pairs owed TRUE and those owed FALSE.
    struct Owed {
        rp::PairBag yes, no;
    };
    std::map<double, std::array<Owed, 2>> owed;
    const auto shape_parts = dt::exact_rows(f, left.geometry.value);
    const auto probe_parts = dt::exact_rows(f, right.geometry.value);
    std::size_t compared = 0, either = 0, zero = 0, overruled = 0;
    for (const auto& [pair, answers] : stored) {
        const auto& a = shape_parts[pair.first];
        const auto& b = probe_parts[pair.second];
        const auto [scale, finite] = dt::magnitude(a, b);
        const double band = exact_distance::reference_band(scale);
        const bool nonempty = !a.empty() && !b.empty();
        const std::optional<bool> meet =
            finite && nonempty ? std::optional<bool>(exact_distance::rows_meet(a, b))
                               : std::nullopt;
        pf::Bracket brackets[2];
        for (const auto& [radius, first, second] : answers)
            for (int order = 0; order < 2; ++order)
                brackets[order].add(radius, order ? second : first);
        for (const auto& [radius, first, second] : answers)
            for (int order = 0; order < 2; ++order) {
                bool answer = order ? second : first;
                const auto how = nonempty ? pf::owed_at(radius, brackets[order], band, meet)
                                          : pf::Owed::stored;
                if (how == pf::Owed::either) {
                    ++either;
                    continue;
                }
                if (how == pf::Owed::meet) {
                    overruled += answer != *meet;
                    answer = *meet;
                    ++zero;
                } else {
                    ++compared;
                }
                (answer ? owed[radius][order].yes : owed[radius][order].no).insert(pair);
            }
    }
    expect(zero != 0 && compared != 0, "the validity shapes owed no answer outside the band");
    const auto holds = [](const rp::PairBag& got, const Owed& o, bool probes_first,
                          const std::string& what) {
        for (const auto* bag : {&o.yes, &o.no})
            for (auto [shape, probe] : *bag)
                expect(got.count(probes_first ? std::pair{probe, shape} : std::pair{shape, probe}) ==
                           (bag == &o.yes),
                       what + " pair (" + std::to_string(shape) + ", " + std::to_string(probe) +
                           ")");
    };
    const auto forward = accumulators(f, left, right);
    const auto backward = accumulators(f, right, left);
    std::size_t pairs = 0;
    for (const double radius : radii)
        for (int order = 0; order < 2; ++order) {
            const auto& sets = owed[radius];
            const auto what = " radius " + std::to_string(radius) + " order " +
                              std::to_string(order);
            auto q = request(left, right, radius, order == 1);
            auto got = run(f, left, right, q, 7).bag;
            holds(got, sets[order], false, "validity shapes x probes, PostGIS," + what);
            compare(got, expected(forward, left, right, q), "validity shapes x probes" + what);
            pairs += got.size();
            q = request(right, left, radius, order == 0);
            got = run(f, right, left, q, 7).bag;
            holds(got, sets[order], true, "validity probes x shapes, PostGIS," + what);
            compare(got, expected(backward, right, left, q), "validity probes x shapes" + what);
        }
    expect(pairs != 0, "the validity shapes gave no DWithin pair");
    std::cout << "validity shapes: " << radii.size() << " radii, " << pairs << " pairs; "
              << compared << " PostGIS answers owed, " << either << " inside the band, " << zero
              << " at radius 0 decided exactly (" << overruled << " stored answers overruled)\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool only_long_edges = argc == 4 && std::string(argv[3]) == "--long-edges";
        const bool sampled = argc == 4 && std::string(argv[3]) == "--sampled";
        expect(argc == 3 || only_long_edges || sampled,
               "usage: cugeo_geometry_cuda_sdk_region_pair_cursor_dwithin "
               "distance_pairs_postgis.tsv <tests/validity> [--long-edges|--sampled]");
        const auto refs = dt::references(argv[1]);
        {
            dt::Fixture f;
            long_edges(f, refs);
        }
        if (only_long_edges) {
            std::cout << "region-pair DWithin cursor, long edges: passed\n";
            return 0;
        }
        guards_and_errors();
        past_binary32_disjoint_boxes();
        extreme_coordinates();
        random_two_input();
        random_self_join();
        point_layout_index();
        validity_shapes(argv[2]);
        dt::Fixture f;
        corpus(f, refs, sampled ? 8 : 1);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "region-pair DWithin cursor tests passed\n";
    return 0;
}
