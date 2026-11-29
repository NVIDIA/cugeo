// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The independent ranking uses unpruned distance accumulators and stored SQL
// nearest_postgis.tsv answers. A binary32-maximum sentinel is ineligible,
// not a far-away neighbour; serialized binary32 boxes can admit disjoint rows.

#include "indexed_distance_fixture.hpp"
#include "nearest_ranking.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>

namespace {

namespace rp = region_pair_fixture;
namespace dt = distance_test;
namespace id = indexed_distance;
using id::Side;
using rp::expect;
using rp::Row;

struct Pair {
    uint64_t query, target;
    double distance;
    bool operator==(const Pair& other) const {
        return query == other.query && target == other.target && distance == other.distance;
    }
};

cugeo_geometry_cuda_geometry_identity identity_of(dt::Fixture& f, const Side& side) {
    auto info = rp::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    rp::call(cugeo_geometry_cuda_geometry_get_info(f.context, side.geometry.value, &info, &diagnostic),
             diagnostic, "query info");
    return info.identity;
}

cugeo_geometry_cuda_point_region_nearest_request request(dt::Fixture& f, const Side& queries,
                                           const Side& targets, uint64_t first,
                                           uint64_t count, uint64_t k) {
    auto index = rp::descriptor<cugeo_geometry_cuda_index_info>();
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    rp::call(cugeo_geometry_cuda_index_get_info(targets.index, &index, &diagnostic), diagnostic,
             "target info");
    auto out = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
    out.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
    out.first_query = first;
    out.query_count = count;
    out.k = k;
    out.expected_query_identity = identity_of(f, queries);
    out.expected_region_identity = index.region_identity;
    return out;
}

struct Run {
    std::vector<Pair> pairs;
    cugeo_geometry_cuda_point_region_nearest_cursor_telemetry telemetry{};
};

Run run(dt::Fixture& f, const Side& queries, const Side& targets,
        const cugeo_geometry_cuda_point_region_nearest_request& q, uint64_t capacity) {
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.context, queries.geometry.value,
                                                      targets.index, &q, &cursor, nullptr,
                                                      &diagnostic),
             diagnostic, "nearest create");
    Run out;
    try {
        for (uint64_t calls = 0;; ++calls) {
            expect(calls < 100000, "nearest cursor made no progress");
            auto info = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
            rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &info, &diagnostic),
                     diagnostic, "nearest info");
            if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
            expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE, "nearest cursor left ACTIVE");
            cugeo_geometry_cuda_result* page = nullptr;
            rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, capacity, &page, nullptr,
                                                            &diagnostic),
                     diagnostic, "nearest next");
            auto page_info = rp::descriptor<cugeo_geometry_cuda_result_info>();
            rp::call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic), diagnostic,
                     "page info");
            expect(page_info.length <= capacity, "nearest page exceeds its capacity");
            std::vector<uint64_t> query_rows(page_info.length), target_rows(page_info.length);
            std::vector<double> distances(page_info.length);
            const auto status = cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
                page, query_rows.data(), target_rows.data(), distances.data(),
                page_info.length, &diagnostic);
            cugeo_geometry_cuda_result_release(page);
            rp::call(status, diagnostic, "copy nearest pairs");
            for (uint64_t i = 0; i < page_info.length; ++i)
                out.pairs.push_back({query_rows[i], target_rows[i], distances[i]});
        }
        out.telemetry = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &out.telemetry,
                                                                 &diagnostic),
                 diagnostic, "nearest telemetry");
    } catch (...) {
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        throw;
    }
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    return out;
}

// The k smallest eligible (accumulator, target row) of each nonempty query
// of the domain, in query order.
std::vector<Pair> expected(const id::Accumulators& acc, const Side& queries,
                           const Side& targets, uint64_t first, uint64_t count, uint64_t k) {
    std::vector<Pair> out;
    for (uint64_t i = first; i < first + count; ++i) {
        if (!queries.nonempty[i]) continue;
        std::vector<Pair> row;
        for (uint64_t j = 0; j < targets.rows; ++j) {
            const double a = acc.at(i, j, false);
            if (!std::isnan(a) && a < double(FLT_MAX)) row.push_back({i, j, a});
        }
        std::sort(row.begin(), row.end(), [](const Pair& l, const Pair& r) {
            return std::tie(l.distance, l.target) < std::tie(r.distance, r.target);
        });
        if (row.size() > k) row.resize(k);
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

void compare(const std::vector<Pair>& actual, const std::vector<Pair>& wanted,
             const std::string& what) {
    if (actual == wanted) return;
    std::size_t at = 0;
    while (at < actual.size() && at < wanted.size() && actual[at] == wanted[at]) ++at;
    std::string detail = " first difference at " + std::to_string(at);
    if (at < actual.size())
        detail += ": got (" + std::to_string(actual[at].query) + ", " +
                  std::to_string(actual[at].target) + ", " +
                  std::to_string(actual[at].distance) + ")";
    if (at < wanted.size())
        detail += " want (" + std::to_string(wanted[at].query) + ", " +
                  std::to_string(wanted[at].target) + ", " +
                  std::to_string(wanted[at].distance) + ")";
    rp::fail(what + ": " + std::to_string(actual.size()) + " pairs, expected " +
             std::to_string(wanted.size()) + detail);
}

void check_all(dt::Fixture& f, const Side& queries, const Side& targets, const std::string& what,
               bool prunes) {
    const auto acc = id::accumulators(f, queries, targets);
    for (const uint64_t k : {uint64_t(1), uint64_t(2), uint64_t(5), uint64_t(100000)}) {
        const auto q = request(f, queries, targets, 0, queries.rows, k);
        const auto out = run(f, queries, targets, q, 37);
        compare(out.pairs, expected(acc, queries, targets, 0, queries.rows, k),
                what + " k " + std::to_string(k));
        if (prunes && k == 1)
            expect(out.telemetry.refinement_pairs < queries.rows * targets.rows / 4,
                   what + ": nearest search refined too many pairs");
    }
    const uint64_t first = queries.rows / 3, count = queries.rows / 3;
    const auto q = request(f, queries, targets, first, count, 3);
    compare(run(f, queries, targets, q, 1 << 20).pairs,
            expected(acc, queries, targets, first, count, 3), what + " sliced");
}

void random_families() {
    dt::Fixture f(1 << 16);
    std::mt19937_64 rng(11);
    rp::HostRegions query_rows(id::random_rows(rng, 300), 4326, 1101);
    rp::HostRegions target_rows(id::random_rows(rng, 500), 4326, 1102);
    auto regions = id::upload(f, query_rows);
    auto targets = id::upload(f, target_rows);
    auto points = id::point_side(f, rng, 260, 1103);
    auto point_targets = id::point_side(f, rng, 410, 1104);
    id::prepare(f, points);
    id::prepare(f, point_targets);
    check_all(f, regions, targets, "regions x regions", true);
    check_all(f, points, targets, "Points x regions", true);
    check_all(f, regions, point_targets, "regions x Points", true);
    check_all(f, points, point_targets, "Points x Points", true);
    check_all(f, regions, regions, "regions self", true);

    // Polygon / MultiPolygon targets: Point queries take the radius
    // schedule, which must agree with the same oracle.
    std::vector<Row> areal;
    for (auto& row : id::random_rows(rng, 400))
        if (row.family == 3 || row.family == 6) areal.push_back(std::move(row));
    auto areal_targets = id::upload(f, rp::HostRegions(std::move(areal), 4326, 1105));
    check_all(f, points, areal_targets, "Points x areal (radius schedule)", false);
    check_all(f, regions, areal_targets, "regions x areal", true);

    // MultiPoint and MultiLineString queries (no index holds them) take the
    // general search against every target family. Only the WKB/WKT decoders
    // produce those families.
    std::uniform_real_distribution<double> unit(0, 64);
    std::vector<std::optional<std::string>> wkt;
    auto at = [](double x, double y) {
        char text[64];
        std::snprintf(text, sizeof(text), "%.17g %.17g", x, y);
        return std::string(text);
    };
    for (int i = 0; i < 120; ++i) {
        const bool multipoint = i % 2 == 0;
        if (i % 13 == 4) {
            wkt.emplace_back(std::nullopt);
            continue;
        }
        if (i % 11 == 7) {
            wkt.emplace_back(multipoint ? "MULTIPOINT EMPTY" : "MULTILINESTRING EMPTY");
            continue;
        }
        const double x = unit(rng), y = unit(rng);
        std::string text = multipoint ? "MULTIPOINT(" : "MULTILINESTRING(";
        for (int part = 0; part < 1 + i % 3; ++part) {
            const double px = x + part * 0.75, py = y - part * 0.5;
            text += part ? "," : "";
            text += multipoint ? "(" + at(px, py) + ")"
                               : "(" + at(px, py) + "," + at(px + 0.5, py + 0.25) + "," +
                                     at(px + 0.25, py + 1) + ")";
        }
        wkt.emplace_back(text + ")");
    }
    Side multi_queries;
    multi_queries.geometry = f.decode(wkt, CUGEO_GEOMETRY_CUDA_ANY, 4326, 1106);
    multi_queries.rows = wkt.size();
    for (std::size_t i = 0; i < wkt.size(); ++i)
        multi_queries.nonempty.push_back(wkt[i] && wkt[i]->find("EMPTY") == std::string::npos);
    check_all(f, multi_queries, targets, "MultiPoint/MultiLineString x regions", false);
    check_all(f, multi_queries, point_targets, "MultiPoint/MultiLineString x Points", false);
    check_all(f, multi_queries, areal_targets, "MultiPoint/MultiLineString x areal", false);
}

// Every target twice: equal distances break on the smaller target row.
void duplicated_targets() {
    dt::Fixture f(1 << 16);
    std::mt19937_64 rng(13);
    auto rows = id::random_rows(rng, 120);
    auto doubled = rows;
    doubled.insert(doubled.end(), rows.begin(), rows.end());
    auto queries = id::upload(f, rp::HostRegions(id::random_rows(rng, 90), 4326, 1201));
    auto targets = id::upload(f, rp::HostRegions(std::move(doubled), 4326, 1202));
    check_all(f, queries, targets, "duplicated targets", false);
}

// A selected index over a Point column's rows: the search sees only the
// selected targets and emits their original row IDs.
void selected_point_targets() {
    dt::Fixture f(1 << 16);
    std::mt19937_64 rng(19);
    auto queries = id::upload(f, rp::HostRegions(id::random_rows(rng, 150), 4326, 1401));
    auto points = id::point_side(f, rng, 330, 1402);
    std::vector<uint64_t> chosen;
    for (uint64_t row = 1; row < points.rows; row += 3) chosen.push_back(row);
    points.index = id::prepare_selected(f, points, chosen);
    const auto acc = id::accumulators(f, queries, points);
    auto kept = points.nonempty;
    std::fill(points.nonempty.begin(), points.nonempty.end(), 0);
    for (const auto row : chosen) points.nonempty[row] = kept[row];
    auto restricted = acc;
    for (uint64_t i = 0; i < queries.rows; ++i)
        for (uint64_t j = 0; j < points.rows; ++j)
            if (!points.nonempty[j])
                restricted.values[0][i * points.rows + j] = std::numeric_limits<double>::quiet_NaN();
    for (const uint64_t k : {uint64_t(1), uint64_t(4)}) {
        const auto q = request(f, queries, points, 0, queries.rows, k);
        compare(run(f, queries, points, q, 64).pairs,
                expected(restricted, queries, points, 0, queries.rows, k),
                "selected Point targets k " + std::to_string(k));
    }
}

// A Point-layout column of the given coordinates; a NaN x is a NULL row.
Side points_at(dt::Fixture& f, const std::vector<std::pair<double, double>>& at,
               uint64_t version) {
    std::vector<double> xy;
    std::vector<uint8_t> states, dimensions;
    for (const auto& [x, y] : at) {
        const bool present = !std::isnan(x);
        xy.insert(xy.end(), {present ? x : 0.0, present ? y : 0.0, 0.0, 0.0});
        states.push_back(present ? CUGEO_GEOMETRY_CUDA_NONEMPTY : CUGEO_GEOMETRY_CUDA_NULL);
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
    auto desc = rp::descriptor<cugeo_geometry_cuda_geometry_desc>();
    desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
    desc.rows = desc.vertices = states.size();
    desc.coordinate_stride_bytes = 32;
    desc.coordinates = xy.data();
    desc.coordinates_bytes = xy.size() * sizeof(double);
    desc.states = states.data();
    desc.dimensions = dimensions.data();
    desc.states_bytes = desc.dimensions_bytes = states.size();
    desc.identity = {version, 29, version, 29, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    Side points;
    points.geometry = f.upload(desc);
    points.rows = states.size();
    for (const auto state : states) points.nonempty.push_back(state == CUGEO_GEOMETRY_CUDA_NONEMPTY);
    return points;
}

// Pairs whose exact distance reaches the binary32 maximum have an
// ST_Distance of NULL and are ineligible on both searches: Point queries
// against Polygon/MultiPolygon targets take the radius schedule, the same
// queries against LineString and Point targets the general search. The
// coordinates fit FP32, so the index proves finite bounds and the radius
// schedule runs its ordinary rounds. One target lies just below the maximum
// from the origin, one query inside a far polygon, and a MultiPolygon has one
// part on each side.
void binary32_limit() {
    dt::Fixture f(1 << 16);
    constexpr double far = 3.0e38, edge = 3.3e38, outer = 3.1e38;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto queries = points_at(f,
                             {{0, 0}, {-far, 0}, {1, 1}, {nan, nan},
                              {far + 1e36, far + 1e36}, {edge, 0}, {1e38, -1e38}},
                             1501);
    auto areal = id::upload(
        f, rp::HostRegions({rp::polygon(rp::rectangle(far, far, outer, outer)),
                            rp::polygon(rp::rectangle(5, 5, 6, 6)),
                            rp::polygon(rp::rectangle(edge, -1, 3.35e38, 1)),
                            rp::multipolygon({rp::rectangle(-outer, -1, -far, 1),
                                              rp::rectangle(far, -outer, outer, -far)}),
                            rp::null_polygon(), rp::empty_polygon()},
                           4326, 1502));
    auto lines = id::upload(
        f, rp::HostRegions({rp::linestring({{far, far}, {outer, outer}}),
                            rp::linestring({{5, 5}, {6, 5}}),
                            rp::linestring({{edge, 0}, {3.35e38, 0}}),
                            rp::null_linestring()},
                           4326, 1503));
    auto points = points_at(f, {{far, far}, {5, 5}, {edge, 0}, {nan, nan}, {-far, 0}}, 1504);
    id::prepare(f, points);
    for (const auto* targets : {&areal, &lines, &points}) {
        const auto acc = id::accumulators(f, queries, *targets);
        uint64_t nonempty = 0, beyond = 0;
        for (uint64_t i = 0; i < queries.rows; ++i)
            for (uint64_t j = 0; j < targets->rows; ++j)
                if (queries.nonempty[i] && targets->nonempty[j]) {
                    ++nonempty;
                    beyond += acc.at(i, j, false) >= double(FLT_MAX);
                }
        expect(beyond > 0 && beyond < nonempty,
               "binary32 limit fixture lost its ineligible or eligible pairs");
    }
    check_all(f, queries, areal, "Points x areal at the binary32 limit", false);
    check_all(f, queries, lines, "Points x lines at the binary32 limit", false);
    check_all(f, queries, points, "Points x Points at the binary32 limit", false);
    check_all(f, areal, areal, "areal self at the binary32 limit", false);
}

// A square query beside rectangles whose top edge is 1e17 and 1e39 long, 2
// away, and a rectangle 1 away. The long edges' rounded intersection
// parameters with the square's right edge both land in [0, 1], but the boxes
// are disjoint, so they rank at their distance 2 (the SQL oracle's, frozen in
// distance_pairs_postgis.tsv), behind the near rectangle, ties by target row.
void long_edge_targets() {
    dt::Fixture f(1 << 16);
    auto queries =
        id::upload(f, rp::HostRegions({rp::polygon(rp::rectangle(-3, 0, -2, 1))}, 4326, 1601));
    auto targets = id::upload(
        f, rp::HostRegions({rp::polygon(rp::rectangle(0, 0, 1e17, 1)),
                            rp::polygon(rp::rectangle(0, 0, 1e39, 1)),
                            rp::polygon(rp::rectangle(-6, 0, -4, 1))},
                           4326, 1602));
    compare(run(f, queries, targets, request(f, queries, targets, 0, 1, 3), 8).pairs,
            {{0, 2, 1.0}, {0, 0, 2.0}, {0, 1, 2.0}}, "long-edge targets");
}

// The SQL oracle's `<->` ranking of query rows over target rows (nearest_postgis.tsv).
void empty_members(const char* members_path, const char* ranking_path) {
    const auto members = region_members::read(members_path, 0);
    std::ifstream in(ranking_path);
    expect(bool(in), std::string("cannot open ") + ranking_path);
    std::vector<region_members::Row> target_rows, query_rows;
    std::map<uint64_t, std::vector<std::string>> rankings;  // by k, one per query
    const auto row_of = [&](const std::string& wkt) {
        if (wkt == "NULL") return region_members::Row{};
        const auto found = members.find(wkt);
        expect(found != members.end(), "no member list for " + wkt);
        return found->second;
    };
    for (std::string line; std::getline(in, line);) {
        const auto field = dt::split(line);
        if (field.size() == 3 && field[0] == "target") {
            expect(field[1] == std::to_string(target_rows.size()), "target order: " + line);
            target_rows.push_back(row_of(field[2]));
        } else {
            expect(field.size() == 5 && field[0] == "query", "nearest line: " + line);
            auto& ranked = rankings[uint64_t(dt::number(field[3]))];
            expect(field[1] == std::to_string(ranked.size()), "query order: " + line);
            if (ranked.size() == query_rows.size()) query_rows.push_back(row_of(field[2]));
            ranked.push_back(field[4]);
        }
    }
    expect(!target_rows.empty() && !rankings.empty(), std::string(ranking_path) + " is empty");
    dt::Fixture f(1 << 16);
    const auto side = [&](const std::vector<region_members::Row>& rows, uint64_t version) {
        Side out;
        out.geometry = f.fill(rows, 4326, version);
        out.rows = rows.size();
        for (const auto& row : rows) out.nonempty.push_back(row.state == CUGEO_GEOMETRY_CUDA_NONEMPTY);
        return out;
    };
    auto targets = side(target_rows, 1601);
    id::prepare(f, targets);
    const auto queries = side(query_rows, 1602);
    double scale = 0;
    for (const auto* rows : {&target_rows, &query_rows})
        for (const auto& row : *rows)
            for (const auto& member : row.members)
                for (const auto& sequence : member)
                    for (const auto& v : sequence)
                        for (const double c : {v.x, v.y})
                            if (std::isfinite(c)) scale = std::fmax(scale, std::fabs(c));
    const double band = exact_distance::reference_band(scale);
    // The reference distance of every ranked (query, target), from the
    // largest k, which ranks every target.
    std::map<std::pair<uint64_t, uint64_t>, double> reference;
    expect(rankings.rbegin()->first >= target_rows.size(), "a ranking of every target");
    for (uint64_t i = 0; i < queries.rows; ++i)
        for (const auto& entry : region_members::split(rankings.rbegin()->second[i], '|')) {
            const auto at = entry.find(':');
            if (entry.substr(at + 1) != "NULL")
                reference[{i, uint64_t(dt::number(entry.substr(0, at)))}] =
                    dt::number(entry.substr(at + 1));
        }
    nearest_ranking::Counts counts;
    for (const auto& [k, ranked] : rankings) {
        expect(ranked.size() == queries.rows, "a ranking per query");
        std::vector<Pair> wanted;
        for (uint64_t i = 0; i < queries.rows; ++i) {
            bool unranked = false;
            for (const auto& entry : region_members::split(ranked[i], '|')) {
                const auto at = entry.find(':');
                const auto target = uint64_t(dt::number(entry.substr(0, at)));
                const auto distance = entry.substr(at + 1);
                if (distance == "NULL") {
                    unranked = true;
                    expect(!targets.nonempty[target] || !queries.nonempty[i],
                           "PostGIS ranks a NONEMPTY pair NULL");
                    continue;
                }
                expect(!unranked, "PostGIS ranks a distance after a NULL");
                wanted.push_back({i, target, dt::number(distance)});
            }
        }
        const auto q = request(f, queries, targets, 0, queries.rows, k);
        const auto got = run(f, queries, targets, q, 2).pairs;
        nearest_ranking::check(
            got, wanted, reference, [&](uint64_t, uint64_t) { return band; },
            "EMPTY members k " + std::to_string(k), counts);
    }
    std::cout << "EMPTY members: " << queries.rows << " queries, " << targets.rows
              << " targets, " << rankings.size() << " values of k; " << counts.reordered
              << " positions differ from the reference inside the band, " << counts.cut
              << " targets across the k cut\n";
}

void guards_and_errors() {
    dt::Fixture f(1 << 16);
    std::mt19937_64 rng(17);
    auto queries = id::upload(f, rp::HostRegions(id::random_rows(rng, 40), 4326, 1301));
    auto targets = id::upload(f, rp::HostRegions(id::random_rows(rng, 40), 3857, 1302));
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    const auto q = request(f, queries, targets, 0, queries.rows, 2);
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.context, queries.geometry.value,
                                                    targets.index, &q, &cursor, nullptr,
                                                    &diagnostic) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               !cursor,
           "nearest search across SRIDs was accepted");

    std::vector<Row> nulls(5, rp::null_polygon());
    nulls.push_back(rp::empty_polygon());
    auto absent = id::upload(f, rp::HostRegions(std::move(nulls), 3857, 1303));
    const auto none = run(f, absent, targets, request(f, absent, targets, 0, absent.rows, 3), 8);
    expect(none.pairs.empty() && none.telemetry.null_query_rows == 5 &&
               none.telemetry.empty_query_rows == 1,
           "NULL / EMPTY queries emitted nearest pairs");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool only_empty_members = argc == 4 && std::string(argv[3]) == "--empty-members";
        expect(argc == 3 || only_empty_members,
               "usage: cugeo_geometry_cuda_sdk_nearest_search distance_pairs_members.tsv "
               "nearest_postgis.tsv [--empty-members]");
        empty_members(argv[1], argv[2]);
        if (only_empty_members) {
            std::cout << "nearest search, EMPTY members: passed\n";
            return 0;
        }
        random_families();
        duplicated_targets();
        selected_point_targets();
        binary32_limit();
        long_edge_targets();
        guards_and_errors();
        std::cout << "general nearest search tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
