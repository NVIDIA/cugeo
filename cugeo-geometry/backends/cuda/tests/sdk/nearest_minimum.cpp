// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "indexed_distance_fixture.hpp"
#include "nearest_point_tile.hpp"
#include "point_region_nearest_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"
#include "cugeo_geometry_cuda_test_support/stream_recorder.hpp"

#include <algorithm>
#include <cfloat>
#include <map>
#include <optional>
#include <regex>
#include <tuple>

namespace {
namespace rp = region_pair_fixture;
namespace dt = distance_test;
namespace id = indexed_distance;
using Rows = std::vector<std::optional<std::string>>;

struct Pair {
    uint64_t query, target;
    double distance;
    bool operator==(const Pair& other) const {
        return query == other.query && target == other.target && distance == other.distance;
    }
    bool operator<(const Pair& other) const {
        return std::tie(query, target, distance) < std::tie(other.query, other.target, other.distance);
    }
};

id::Side decode(dt::Fixture& f, const Rows& rows, uint32_t kind, uint64_t version) {
    id::Side side;
    side.rows = rows.size();
    side.geometry = f.decode(rows, kind, 3857, version);
    id::prepare(f, side);
    return side;
}

cugeo_geometry_cuda_point_region_nearest_request minimum_request(dt::Fixture& f, const id::Side& q,
                                                  const id::Side& t,
                                                  std::optional<double> cutoff = {}) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto qi = rp::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto ti = rp::descriptor<cugeo_geometry_cuda_index_info>();
    rp::call(cugeo_geometry_cuda_geometry_get_info(f.context, q.geometry.value, &qi, &diagnostic), diagnostic, "query info");
    rp::call(cugeo_geometry_cuda_index_get_info(t.index, &ti, &diagnostic), diagnostic, "target info");
    auto request = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_request>();
    request.distance_mode = CUGEO_GEOMETRY_CUDA_KNN_PLANAR;
    request.selection = CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
    request.query_count = q.rows;
    request.expected_query_identity = qi.identity;
    request.expected_region_identity = ti.region_identity;
    if (cutoff) {
        request.flags = CUGEO_GEOMETRY_CUDA_NEAREST_HAS_CUTOFF;
        request.max_distance = *cutoff;
    }
    return request;
}

std::vector<Pair> read(cugeo_geometry_cuda_result* page) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto info = rp::descriptor<cugeo_geometry_cuda_result_info>();
    rp::call(cugeo_geometry_cuda_result_get_info(page, &info, &diagnostic), diagnostic, "page info");
    std::vector<uint64_t> q(info.length), t(info.length);
    std::vector<double> d(info.length);
    if (info.length)
        rp::call(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
                     page, q.data(), t.data(), d.data(), info.length, &diagnostic), diagnostic, "page copy");
    std::vector<Pair> result;
    for (uint64_t i = 0; i < info.length; ++i) result.push_back({q[i], t[i], d[i]});
    return result;
}

struct Outcome {
    cugeo_geometry_cuda_status status;
    std::vector<Pair> pairs;
};

Outcome run(dt::Fixture& f, const id::Side& q, const id::Side& t,
            const cugeo_geometry_cuda_point_region_nearest_request& request, uint64_t capacity,
            const std::vector<uint64_t>* selected = nullptr,
            const std::vector<uint64_t>* capacities = nullptr) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    if (selected) {
        auto rows = dt::device_copy(*selected);
        auto selection = rp::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        selection.rows = static_cast<const uint64_t*>(rows.pointer);
        selection.rows_bytes = selected->size() * 8;
        selection.count = selected->size();
        selection.cuda_context = f.native;
        selection.device_ordinal = f.ordinal;
        selection.producer_stream = reinterpret_cast<CUstream>(f.stream);
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_create_selected_device(
                     f.context, q.geometry.value, t.index, &request, &selection,
                     &cursor, nullptr, &diagnostic), diagnostic, "selected create");
    } else {
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
                     f.context, q.geometry.value, t.index, &request, &cursor, nullptr, &diagnostic),
                 diagnostic, "minimum create");
    }
    Outcome result{CUGEO_GEOMETRY_CUDA_SUCCESS, {}};
    uint64_t batch = 0;
    for (;;) {
        auto info = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &info, &diagnostic), diagnostic, "cursor info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        const auto page_capacity = capacities ? capacities->at(batch++ % capacities->size()) : capacity;
        cugeo_geometry_cuda_result* page = nullptr;
        result.status = cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, page_capacity, &page, nullptr, &diagnostic);
        if (result.status) {
            rp::expect(!page, "failed next published a partial page");
            rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &info, &diagnostic), diagnostic, "failed info");
            rp::expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_FAILED, "unresolved query was not terminal");
            rp::expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, page_capacity, &page, nullptr, &diagnostic)
                           == result.status && !page, "terminal refusal changed on retry");
            break;
        }
        const auto rows = read(page);
        rp::expect(rows.size() <= page_capacity, "page exceeded capacity");
        for (const auto& row : rows) {
            rp::expect(result.pairs.empty() || result.pairs.back().query <= row.query,
                       "query occurrence order changed across pages");
            result.pairs.push_back(row);
        }
        cugeo_geometry_cuda_result_release(page);
    }
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    std::sort(result.pairs.begin(), result.pairs.end());
    return result;
}

void compare(const Outcome& actual, cugeo_geometry_cuda_status status, std::vector<Pair> expected) {
    rp::expect(actual.status == status, "all-minimum status differs from bounded contract");
    if (status) return;
    std::sort(expected.begin(), expected.end());
    rp::expect(actual.pairs == expected, "all-minimum occurrence/distance bag differs");
}

void rejected(const Outcome& wrong, cugeo_geometry_cuda_status status, const std::vector<Pair>& expected) {
    bool failed = false;
    try { compare(wrong, status, expected); }
    catch (const std::runtime_error&) { failed = true; }
    rp::expect(failed, "comparator accepted a counterexample");
}

// The unindexed pair metric owns distance bits (contracts/point-region-nearest.md).
// Its values are independently qualified below against stored PostGIS and exact rational witnesses.
std::vector<Pair> metric_minima(dt::Fixture& f, const id::Side& q, const id::Side& t,
                              std::optional<double> cutoff = {},
                              const std::vector<uint64_t>* selected_targets = nullptr) {
    dt::Pairs pairs;
    pairs.count = q.rows * t.rows;
    pairs.left_rows.emplace();
    pairs.right_rows.emplace();
    for (uint64_t i = 0; i < q.rows; ++i)
        for (uint64_t j = 0; j < t.rows; ++j) {
            pairs.left_rows->push_back(i);
            pairs.right_rows->push_back(j);
        }
    const auto metric = f.run(q.geometry.value, t.geometry.value, pairs);
    rp::expect(metric.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "unindexed metric failed");
    std::vector<Pair> result;
    for (uint64_t i = 0; i < q.rows; ++i) {
        double minimum = INFINITY;
        for (uint64_t j = 0; j < t.rows; ++j)
            if ((!selected_targets || std::binary_search(selected_targets->begin(), selected_targets->end(), j)) &&
                metric.valid[i * t.rows + j]) minimum = std::min(minimum, metric.distances[i * t.rows + j]);
        for (uint64_t j = 0; j < t.rows; ++j)
            if ((!selected_targets || std::binary_search(selected_targets->begin(), selected_targets->end(), j)) &&
                metric.valid[i * t.rows + j] && metric.distances[i * t.rows + j] == minimum &&
                (!cutoff || minimum <= *cutoff)) result.push_back({i, j, minimum});
    }
    return result;
}

using Reference = std::map<std::string, std::map<uint64_t, std::optional<double>>>;
Reference load_reference(const char* path) {
    std::ifstream in(path);
    rp::expect(bool(in), "cannot read stored PostGIS capture");
    const std::regex row(R"json(\{"id"\s*:\s*"([^"]+)",\s*"target"\s*:\s*([0-9]+),\s*"distance"\s*:\s*([^,]+),.*)json");
    Reference result;
    std::string line;
    while (std::getline(in, line)) {
        std::smatch match;
        rp::expect(std::regex_match(line, match, row), "unrecognized stored PostGIS row");
        const std::string value = match[3];
        result[match[1]][std::stoull(match[2])] = value == "null" ? std::nullopt : std::optional(std::stod(value));
    }
    rp::expect(!result.empty(), "PostGIS capture compared nothing");
    return result;
}

double coordinate_scale(const std::optional<std::string>& wkt) {
    if (!wkt) return 0;
    double result = 0;
    const char* p = wkt->c_str();
    while (*p) {
        char* end = nullptr;
        const auto value = std::strtod(p, &end);
        if (end == p) { ++p; continue; }
        if (std::isfinite(value)) result = std::max(result, std::abs(value));
        p = end;
    }
    return result;
}

void qualify_reference(const Outcome& actual, const std::string& name, const Rows& queries,
                       const Rows& targets, std::optional<double> cutoff, const Reference& reference) {
    const auto found = reference.find(name);
    if (found == reference.end() || actual.status) return;
    double minimum = INFINITY;
    for (const auto& [target, distance] : found->second)
        if (distance) minimum = std::min(minimum, *distance);
    for (const auto& [target, distance] : found->second) {
        if (!distance) continue;
        const double scale = std::max(coordinate_scale(queries[0]), coordinate_scale(targets[target]));
        const auto band = std::ldexp(scale, -45) + std::ldexp(1., -510);
        const auto pair = std::find_if(actual.pairs.begin(), actual.pairs.end(), [&](const Pair& p) {
            return p.query == 0 && p.target == target;
        });
        if (pair != actual.pairs.end())
            rp::expect(std::abs(pair->distance - *distance) <= band &&
                           *distance <= minimum + band && (!cutoff || *distance <= *cutoff + band),
                       "native pair lies outside PostGIS comparison band");
        if (*distance == minimum && (!cutoff || *distance < *cutoff - band)) {
            // Within-band ties are decided by the exact native set, checked by compare().
            rp::expect(!actual.pairs.empty(), "lost every required PostGIS minimum");
        }
    }
}

void stored_cases(const char* input, const Reference& reference) {
    dt::Fixture f(64);
    std::ifstream in(input);
    rp::expect(bool(in), "cannot read stored nearest witnesses");
    std::string line, name;
    Rows queries, targets;
    uint32_t qkind = 0, tkind = 0;
    std::vector<std::optional<double>> cutoffs;
    uint64_t version = 9000, profiles = 0, failures = 0;
    while (std::getline(in, line)) {
        if (line.rfind("case ", 0) == 0) {
            std::istringstream fields(line.substr(5));
            fields >> name >> qkind >> tkind;
            rp::expect(bool(fields), "malformed stored case");
            queries.clear(); targets.clear(); cutoffs = {std::nullopt};
        } else if (line.rfind("q ", 0) == 0) {
            queries.push_back(line.substr(2) == "NULL" ? std::nullopt : std::optional(line.substr(2)));
        } else if (line.rfind("t ", 0) == 0) {
            targets.push_back(line.substr(2) == "NULL" ? std::nullopt : std::optional(line.substr(2)));
        } else if (line.rfind("cut ", 0) == 0) {
            cutoffs.push_back(std::stod(line.substr(4)));
        } else if (line == "end") {
            auto q = decode(f, queries, qkind, ++version);
            auto t = decode(f, targets, tkind, ++version);
            for (const auto cutoff : cutoffs) {
                std::vector<Pair> expected;
                cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
                std::string expected_line;
                rp::expect(bool(std::getline(in, expected_line)), "missing stored outcome");
                std::istringstream fields(expected_line);
                std::string marker, value;
                unsigned code = 0;
                fields >> marker >> code;
                rp::expect(marker == "expect", "missing stored expectation marker");
                status = cugeo_geometry_cuda_status(code);
                uint64_t qr = 0, tr = 0;
                while (fields >> qr >> tr >> value) expected.push_back({qr, tr, std::stod(value)});
                for (const uint64_t page : {1, 3}) {
                    const auto actual = run(f, q, t, minimum_request(f, q, t, cutoff), page);
                    try { compare(actual, status, expected); }
                    catch (const std::runtime_error& error) {
                        std::cerr << "stored profile " << name << " cutoff="
                                  << (cutoff ? std::to_string(*cutoff) : "none")
                                  << " page=" << page << ": " << error.what()
                                  << "; expected status=" << status << ", actual status=" << actual.status;
                        for (const auto& pair : actual.pairs)
                            std::cerr << " pair=(" << pair.query << ',' << pair.target << ',' << pair.distance << ')';
                        std::cerr << '\n';
                        ++failures;
                        continue;
                    }
                    qualify_reference(actual, name, queries, targets, cutoff, reference);
                    if (status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED) {
                        rejected({CUGEO_GEOMETRY_CUDA_SUCCESS, {}}, status, expected);
                    } else if (!actual.pairs.empty()) {
                        auto missing = actual;
                        missing.pairs.pop_back();
                        rejected(missing, status, expected);
                        auto extra = actual;
                        extra.pairs.push_back({0, uint64_t(targets.size() - 1), DBL_MAX});
                        rejected(extra, status, expected);
                        if (!cutoff && (name == "rot_pr_1" || name == "rot_pr_5")) {
                            auto reference_tie = actual;
                            reference_tie.pairs.push_back(name == "rot_pr_1"
                                ? Pair{0, 3, 0x1.720550db769f0p+4}
                                : Pair{0, 0, 0x1.c441562257ab3p+2});
                            rejected(reference_tie, status, expected);
                        }
                    }
                    if (!status) {
                        auto model = metric_minima(f, q, t, cutoff);
                        compare(actual, status, std::move(model));
                    }
                }
                ++profiles;
            }
        } else {
            rp::expect(false, "unrecognized stored witness line");
        }
    }
    rp::expect(profiles != 0, "compared no stored profiles");
    rp::expect(failures == 0, "stored all-minimum profile comparisons failed");
    std::cout << "stored all-minimum profiles: " << profiles << " at pages 1 and 3\n";
}

void composition() {
    dt::Fixture f(64);
    const Rows points = {"POINT(0 0)", std::nullopt, "POINT EMPTY", "POINT(0 0)", "POINT(10 0)"};
    const Rows polygons = {"POLYGON((3 -1,4 -1,4 1,3 1,3 -1))",
                           "MULTIPOLYGON(EMPTY,((-4 -1,-3 -1,-3 1,-4 1,-4 -1)))",
                           "POLYGON((3 -1,4 -1,4 1,3 1,3 -1))", std::nullopt, "POLYGON EMPTY"};
    uint64_t version = 10000;
    for (bool query_region : {false, true})
        for (bool target_region : {false, true}) {
            auto q = decode(f, query_region ? polygons : points, query_region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT, ++version);
            auto t = decode(f, target_region ? polygons : points, target_region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT, ++version);
            for (const auto cutoff : {std::optional<double>{}, std::optional<double>{0}, std::optional<double>{3}}) {
                const auto expected = metric_minima(f, q, t, cutoff);
                for (const uint64_t page : {1, 3, 64})
                    compare(run(f, q, t, minimum_request(f, q, t, cutoff), page), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
            }
            const std::vector<uint64_t> selected{0, 3, 4};
            auto request = minimum_request(f, q, t);
            request.query_count = selected.size();
            auto expected = metric_minima(f, q, t);
            expected.erase(std::remove_if(expected.begin(), expected.end(), [&](const Pair& p) {
                return !std::binary_search(selected.begin(), selected.end(), p.query);
            }), expected.end());
            compare(run(f, q, t, request, 1, &selected), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
            auto* full_index = t.index;
            t.index = id::prepare_selected(f, t, {0, 2, 4});
            const std::vector<uint64_t> selected_targets{0, 2, 4};
            expected = metric_minima(f, q, t, {}, &selected_targets);
            expected.erase(std::remove_if(expected.begin(), expected.end(), [](const Pair& p) {
                return p.target != 0 && p.target != 2 && p.target != 4;
            }), expected.end());
            compare(run(f, q, t, minimum_request(f, q, t), 1), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
            cugeo_geometry_cuda_index_release(t.index);
            t.index = full_index;
        }
}

void long_ties_and_tiles() {
    dt::Fixture f(64);
    auto q = decode(f, {"POINT(0 0)", "POINT(0 0)", std::nullopt}, CUGEO_GEOMETRY_CUDA_POINT, 11001);
    Rows targets{std::nullopt, "POINT EMPTY"};
    targets.insert(targets.end(), 9, "POINT(1 0)");
    targets.push_back("POINT(5 0)");
    auto t = decode(f, targets, CUGEO_GEOMETRY_CUDA_POINT, 11002);
    std::vector<Pair> expected;
    for (uint64_t query = 0; query < 2; ++query)
        for (uint64_t target = 2; target < targets.size() - 1; ++target)
            expected.push_back({query, target, 1});
    for (const uint64_t page : {1, 3, 64})
        compare(run(f, q, t, minimum_request(f, q, t), page), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
    auto many = decode(f, Rows(129, "POINT(0 0)"), CUGEO_GEOMETRY_CUDA_POINT, 11003);
    auto one = decode(f, {"POINT(1 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 11004);
    expected.clear();
    for (uint64_t query = 0; query < many.rows; ++query) expected.push_back({query, 0, 1});
    compare(run(f, many, one, minimum_request(f, many, one), 64), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
}

void partial_pages_with_gaps() {
    dt::Fixture f(1024);
    Rows queries;
    const Rows targets{"POINT(-1 0)", "POINT(1 0)", "POINT(9 0)", "POINT(11 0)",
                       "POINT(10 1)", "POINT(19 0)", "POINT(21 0)", "POINT(20 1)", "POINT(20 -1)"};
    std::vector<Pair> expected;
    for (uint64_t row = 0; row < 131; ++row) {
        if (row % 5 == 1) queries.push_back(std::nullopt);
        else if (row % 5 == 2) queries.push_back("POINT EMPTY");
        else {
            const auto group = row % 3;
            queries.push_back("POINT(" + std::to_string(10 * group) + " 0)");
            const uint64_t first = group == 0 ? 0 : group == 1 ? 2 : 5;
            for (uint64_t target = first; target < first + group + 2; ++target)
                expected.push_back({row, target, 1});
        }
    }
    auto q = decode(f, queries, CUGEO_GEOMETRY_CUDA_POINT, 16001);
    auto t = decode(f, targets, CUGEO_GEOMETRY_CUDA_POINT, 16002);
    for (const uint64_t page : {uint64_t{1}, uint64_t{3}, uint64_t{17}, uint64_t(expected.size())})
        compare(run(f, q, t, minimum_request(f, q, t), page), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
}

void uniform_and_unequal_pages() {
    constexpr uint64_t count = 2053;
    constexpr uint64_t shared_count = 7;
    dt::Fixture f(32768, count);
    Rows targets(shared_count, "POINT(0 0)");
    targets.emplace_back("POINT(10 0)");
    targets.insert(targets.end(), 13, "POINT(20 0)");
    auto t = decode(f, targets, CUGEO_GEOMETRY_CUDA_POINT, 19201);

    // The final two unequal counts preserve the tile sum and straddle the page edge.
    constexpr uint64_t capacity = (count - 2) * shared_count + 2;
    for (const bool unequal : {false, true}) {
        Rows queries(count, "POINT(0 0)");
        std::vector<std::pair<uint64_t, uint64_t>> ranges(count, {0, shared_count});
        if (unequal) {
            queries[count - 2] = "POINT(10 0)";
            queries[count - 1] = "POINT(20 0)";
            ranges[count - 2] = {shared_count, shared_count + 1};
            ranges[count - 1] = {shared_count + 1, targets.size()};
        }
        std::vector<Pair> expected;
        for (uint64_t row = 0; row < count; ++row) {
            const auto [first, end] = ranges[row];
            for (auto target = first; target < end; ++target)
                expected.push_back({row, target, 0});
        }
        auto q = decode(f, queries, CUGEO_GEOMETRY_CUDA_POINT, unequal ? 19203 : 19202);
        compare(run(f, q, t, minimum_request(f, q, t), capacity), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
    }
}

void dense_and_resumed_pages() {
    dt::Fixture f(8192, 513);
    Rows rows;
    const Rows targets{"POINT(-1 0)", "POINT(1 0)", "POINT(10 1)",
                       "POINT(19 0)", "POINT(21 0)", "POINT(20 1)"};
    std::vector<Pair> expected;
    for (uint64_t i = 0; i < 1031; ++i) {
        if (i % 11 == 0) rows.push_back(std::nullopt);
        else if (i % 11 == 1) rows.push_back("POINT EMPTY");
        else {
            const auto group = i % 3;
            rows.push_back("POINT(" + std::to_string(10 * group) + " 0)");
            const uint64_t begin = group == 0 ? 0 : group == 1 ? 2 : 3;
            const uint64_t end = group == 0 ? 2 : group == 1 ? 3 : 6;
            for (auto target = begin; target < end; ++target) expected.push_back({i, target, 1});
        }
    }
    auto q = decode(f, rows, CUGEO_GEOMETRY_CUDA_POINT, 19001);
    auto t = decode(f, targets, CUGEO_GEOMETRY_CUDA_POINT, 19002);
    compare(run(f, q, t, minimum_request(f, q, t), 8192), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
    const std::vector<uint64_t> pages{1, 51, 52, 2, 167, 7, 104};
    compare(run(f, q, t, minimum_request(f, q, t), 0, nullptr, &pages), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
    auto request = minimum_request(f, q, t);
    request.first_query = 5;
    request.query_count -= request.first_query;
    auto suffix = expected;
    suffix.erase(std::remove_if(suffix.begin(), suffix.end(), [](const Pair& p) { return p.query < 5; }), suffix.end());
    compare(run(f, q, t, request, 0, nullptr, &pages), CUGEO_GEOMETRY_CUDA_SUCCESS, suffix);
    std::vector<uint64_t> selected;
    for (uint64_t row = 0; row < rows.size(); row += 2) selected.push_back(row);
    request = minimum_request(f, q, t);
    request.query_count = selected.size();
    auto selected_pairs = expected;
    selected_pairs.erase(std::remove_if(selected_pairs.begin(), selected_pairs.end(),
        [](const Pair& p) { return p.query % 2 != 0; }), selected_pairs.end());
    compare(run(f, q, t, request, 0, &selected, &pages), CUGEO_GEOMETRY_CUDA_SUCCESS, selected_pairs);

    Rows sparse(513);
    sparse[0] = "POINT EMPTY";
    sparse.back() = "POINT(0 0)";
    auto one = decode(f, sparse, CUGEO_GEOMETRY_CUDA_POINT, 19003);
    auto ties = decode(f, Rows(257, "POINT(1 0)"), CUGEO_GEOMETRY_CUDA_POINT, 19004);
    expected.clear();
    for (uint64_t target = 0; target < ties.rows; ++target) expected.push_back({512, target, 1});
    compare(run(f, one, ties, minimum_request(f, one, ties), 8192), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
    compare(run(f, one, ties, minimum_request(f, one, ties), 0, nullptr, &pages), CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
}

struct PublicationLaunch {
    std::string name;
    uint64_t warps, block_warps;
};
std::vector<PublicationLaunch> publication_kernels;
std::vector<PublicationLaunch>* solve_observations = nullptr;
void observe_publication(const char* name, dim3 grid, dim3 block) {
    const std::string kernel = name ? name : "UNNAMED";
    const auto block_warps = uint64_t(block.x) * block.y * block.z / 32;
    const PublicationLaunch launch{kernel, uint64_t(grid.x) * grid.y * grid.z * block_warps,
                                    block_warps};
    if (!name || kernel.find("minimum_emit") != std::string::npos)
        publication_kernels.push_back(launch);
    if (solve_observations &&
        (kernel.find("solveINS_11MinimumLaneELb1E") != std::string::npos ||
         (kernel.find("solve<") != std::string::npos && kernel.find("MinimumLane") != std::string::npos &&
          (kernel.find(", true>") != std::string::npos || kernel.find(", (bool)1>") != std::string::npos))))
        solve_observations->push_back(launch);
}

// Performance contract: point-region-nearest.md, "All-minimum selection".
// Uniform ties restrict publication to the page's contributing query range.
void uniform_publication_cost() {
    namespace support = cugeo::geometry::cuda::test_support;
    constexpr uint64_t count = 1027, ties = 3;
    dt::Fixture f(count, count);
    auto q = decode(f, Rows(count, "POINT(0 0)"), CUGEO_GEOMETRY_CUDA_POINT, 19201);
    auto t = decode(f, Rows(ties, "POINT(1 0)"), CUGEO_GEOMETRY_CUDA_POINT, 19202);
    auto request = minimum_request(f, q, t);
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.context, q.geometry.value, t.index,
                 &request, &cursor, nullptr, &diagnostic), diagnostic, "uniform cost create");
    uint64_t first = 0;
    std::vector<Pair> actual;
    for (const uint64_t capacity : {1, 16, 7, 12}) {
        publication_kernels.clear();
        support::kernel_observer = observe_publication;
        cugeo_geometry_cuda_result* page = nullptr;
        const auto status = cugeo_geometry_cuda_point_region_nearest_cursor_next(
            cursor, capacity, &page, nullptr, &diagnostic);
        support::kernel_observer = nullptr;
        rp::call(status, diagnostic, "uniform cost next");
        const auto rows = read(page);
        rp::expect(rows.size() == capacity, "uniform cost page lost ties");
        actual.insert(actual.end(), rows.begin(), rows.end());
        cugeo_geometry_cuda_result_release(page);
        rp::expect(!publication_kernels.empty(), "uniform publication observer saw no kernel");
        const auto required = (first + capacity - 1) / ties + 1 - first / ties;
        for (const auto& launch : publication_kernels) {
            const auto& name = launch.name;
            std::cout << "uniform publication first=" << first << " capacity=" << capacity
                      << " required=" << required << " warps=" << launch.warps
                      << ' ' << name << '\n';
            rp::expect(name.find("minimum_emitILb0E") != std::string::npos ||
                           name.find("minimum_emit<false>") != std::string::npos,
                       "uniform publication searches offsets instead of its query range");
            rp::expect(launch.warps != 0 && launch.warps < required + launch.block_warps,
                       "uniform publication launch exceeds its contributing query range");
        }
        first += capacity;
    }
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    std::sort(actual.begin(), actual.end());
    std::vector<Pair> expected;
    for (uint64_t query = 0; query < first / ties; ++query)
        for (uint64_t target = 0; target < ties; ++target)
            expected.push_back({query, target, 1});
    compare({CUGEO_GEOMETRY_CUDA_SUCCESS, actual}, CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
}

// Performance contract: point-region-nearest.md, "All-minimum selection".
// The named direct specialization contains no offset-search loop.
void dense_publication_cost() {
    namespace support = cugeo::geometry::cuda::test_support;
    const uint64_t count = 16387;
    dt::Fixture f(count, count);
    Rows rows;
    std::vector<Pair> expected;
    for (uint64_t i = 0; i < count; ++i) {
        const auto x = i % 127 + 1;
        rows.push_back("POINT(" + std::to_string(x) + " 0)");
        expected.push_back({i, 0, double(x)});
    }
    auto q = decode(f, rows, CUGEO_GEOMETRY_CUDA_POINT, 19101);
    auto t = decode(f, {"POINT(0 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 19102);
    auto request = minimum_request(f, q, t);
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    uint64_t bit_width = 0;
    for (auto n = count; n; n >>= 1) ++bit_width;
    const auto search_limit = (count - 1) / bit_width;
    int maximum_grid = 0;
    rp::expect(cudaDeviceGetAttribute(&maximum_grid, cudaDevAttrMaxGridDimX, f.ordinal) == cudaSuccess &&
                   maximum_grid > 0, "CUDA grid limit unavailable");
    rp::expect(uint64_t(maximum_grid) >= count / 4 + (count % 4 != 0),
               "CUDA grid limit cannot cover dense cost fixture");
    bool solve_grids = true;
    for (const auto capacity : {search_limit, search_limit + 1, count}) {
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.context, q.geometry.value, t.index,
                     &request, &cursor, nullptr, &diagnostic), diagnostic, "dense cost create");
        publication_kernels.clear();
        std::vector<PublicationLaunch> solves;
        solve_observations = &solves;
        support::kernel_observer = observe_publication;
        cugeo_geometry_cuda_result* page = nullptr;
        const auto status = cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, capacity, &page, nullptr, &diagnostic);
        support::kernel_observer = nullptr;
        solve_observations = nullptr;
        rp::call(status, diagnostic, "dense cost next");
        compare({CUGEO_GEOMETRY_CUDA_SUCCESS, read(page)}, CUGEO_GEOMETRY_CUDA_SUCCESS,
                std::vector<Pair>(expected.begin(), expected.begin() + capacity));
        auto telemetry = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &telemetry, &diagnostic),
                 diagnostic, "dense cost telemetry");
        rp::expect(telemetry.admitted_query_tile_rows == count && telemetry.query_tiles == 1 &&
                       telemetry.completed_query_rows == count && telemetry.emitted_pairs == capacity,
                   "dense cost did not exercise the expected page of one query tile");
        cugeo_geometry_cuda_result_release(page);
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        rp::expect(!publication_kernels.empty(), "dense publication observer saw no kernel");
        const bool search = capacity == search_limit;
        bool variant = true;
        for (const auto& launch : publication_kernels) {
            const auto& name = launch.name;
            const auto work = search ? capacity : count;
            const auto needed = work / 4 + (work % 4 != 0);
            const auto grid = std::min<uint64_t>(needed, maximum_grid);
            std::cout << "dense publication capacity=" << capacity << " warps=" << launch.warps
                      << " required_blocks=" << grid << " grid_limit=" << maximum_grid
                      << " " << name << '\n';
            rp::expect(launch.block_warps == 4 && launch.warps == grid * 4,
                       "publication grid omits queued logical work");
            variant = variant && (name.find(search ? "minimum_emitILb1E" : "minimum_emitILb0E") != std::string::npos ||
                                  name.find(search ? "minimum_emit<true>" : "minimum_emit<false>") != std::string::npos);
        }
        rp::expect(variant, search ? "sparse publication does not use bounded offset searches"
                                  : "dense publication repeats offset searches instead of visiting query lanes");
        rp::expect(!solves.empty(), "dense request observed no minimum solve");
        uint64_t solve_warps = 0;
        for (const auto& launch : solves) {
            std::cout << "minimum solve capacity=" << capacity << " warps=" << launch.warps
                      << " grid_limit=" << maximum_grid << " " << launch.name << '\n';
            solve_grids = solve_grids && launch.block_warps == 4 && launch.warps != 0 &&
                          launch.warps <= uint64_t(maximum_grid) * 4;
            solve_warps += launch.warps;
        }
        const auto padding_limit = uint64_t(solves.size()) * 3;
        std::cout << "minimum solve total capacity=" << capacity << " launches=" << solves.size()
                  << " warps=" << solve_warps << " completed=" << telemetry.completed_query_rows
                  << " padding_limit=" << padding_limit << '\n';
        solve_grids = solve_grids && solve_warps >= telemetry.completed_query_rows &&
                      solve_warps - telemetry.completed_query_rows <= padding_limit;
    }
    rp::expect(solve_grids, "minimum solve grid omits queued logical work");
}

void cutoff_bounds_and_profiles() {
    dt::Fixture f(64);
    auto q = decode(f, {"POINT(0 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 18001);
    auto t = decode(f, {"POINT(-1 0)", "POINT(1 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 18002);
    for (double cutoff : {0., std::nextafter(1., 0.), 1., std::nextafter(1., INFINITY)})
        compare(run(f, q, t, minimum_request(f, q, t, cutoff), 1), CUGEO_GEOMETRY_CUDA_SUCCESS,
                cutoff < 1 ? std::vector<Pair>{} : std::vector<Pair>{{0, 0, 1}, {0, 1, 1}});
    auto touching = decode(f, {"POLYGON((0 0,1 0,1 1,0 1,0 0))"}, CUGEO_GEOMETRY_CUDA_REGION, 18003);
    compare(run(f, q, touching, minimum_request(f, q, touching, 0), 1), CUGEO_GEOMETRY_CUDA_SUCCESS, {{0, 0, 0}});
    auto farther = decode(f, {"POINT(100 100)"}, CUGEO_GEOMETRY_CUDA_POINT, 18004);
    uint64_t profile_version = 18010;
    for (const Rows rows : {Rows{"LINESTRING(0 0,1 0)"}, Rows{"POINT Z(0 0 1)"}}) {
        auto invalid_profile = decode(f, rows, CUGEO_GEOMETRY_CUDA_ANY, profile_version++);
        compare(run(f, invalid_profile, farther,
                    minimum_request(f, invalid_profile, farther, 0), 1), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, {});
    }
    auto mixed = decode(f, {"POLYGON((2 -1,3 -1,3 1,2 1,2 -1))",
                            "LINESTRING(-1 1,1 1)"}, CUGEO_GEOMETRY_CUDA_ANY, 18006);
    compare(run(f, q, mixed, minimum_request(f, q, mixed, 0.5), 1), CUGEO_GEOMETRY_CUDA_SUCCESS, {});
    compare(run(f, q, mixed, minimum_request(f, q, mixed, 1), 1), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, {});
    auto clamped = decode(f, {"POLYGON((2 -1,3 -1,3 1,2 1,2 -1))", "POINT Z(1e39 0 1)"},
                          CUGEO_GEOMETRY_CUDA_ANY, 18007);
    compare(run(f, q, clamped, minimum_request(f, q, clamped, 0), 1), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, {});
}

// Performance contract: point-region-nearest.md, "All-minimum selection".
// Real transfer/wait/launch observations are separate from the row oracle.
void page_costs() {
    namespace support = cugeo::geometry::cuda::test_support;
    dt::Fixture f(64);
    Rows queries(257);
    for (const auto row : {0, 127, 128, 256}) queries[row] = "POINT(0 0)";
    queries[5] = "POINT EMPTY";
    auto q = decode(f, queries, CUGEO_GEOMETRY_CUDA_POINT, 17001);
    auto t = decode(f, {"POINT(-1 0)", "POINT(1 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 17002);
    auto request = minimum_request(f, q, t);
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.context, q.geometry.value, t.index,
              &request, &cursor, nullptr, &diagnostic), diagnostic, "cost create");
    CUdevice device;
    int block_limit = 0;
    rp::expect(cuDeviceGet(&device, f.ordinal) == CUDA_SUCCESS &&
                   cuDeviceGetAttribute(&block_limit, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device)
                       == CUDA_SUCCESS,
               "cost block limit unavailable");
    std::vector<Pair> actual;
    uint64_t batch = 0;
    bool batch_cost = true, ready_cost = true, dispatch_cost = true;
    for (const uint64_t capacity : {1, 1, 7}) {
        const auto copies_before = support::device_to_host_copies();
        const auto waits_before = support::blocking_host_waits();
        const auto dispatch_before = support::kernel_dispatches();
        auto stats = rp::descriptor<cugeo_geometry_cuda_stats>();
        cugeo_geometry_cuda_result* page = nullptr;
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, capacity, &page, &stats, &diagnostic),
                 diagnostic, "cost next");
        const auto copies = support::device_to_host_copies() - copies_before;
        const auto waits = support::blocking_host_waits() - waits_before;
        const auto dispatch = support::kernel_dispatches() - dispatch_before;
        std::cout << "page cost " << batch << " capacity=" << capacity
                  << " copies=" << copies.copies << " waits=" << waits
                  << " launches=" << dispatch.launches << " threads=" << dispatch.threads << '\n';
        batch_cost = batch_cost && copies.copies != 0 && copies.copies == stats.scalar_reads &&
                     copies.bytes == stats.d2h_bytes && waits == copies.copies;
        if (batch == 1) {
            ready_cost = copies.copies == 1 && waits == 1;
            dispatch_cost = dispatch.launches == 1 && dispatch.threads != 0 &&
                            dispatch.threads <= uint64_t(block_limit);
        }
        const auto rows = read(page);
        actual.insert(actual.end(), rows.begin(), rows.end());
        cugeo_geometry_cuda_result_release(page);
        ++batch;
    }
    auto telemetry = rp::descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_telemetry>();
    rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_get_telemetry(cursor, &telemetry, &diagnostic),
             diagnostic, "cost telemetry");
    rp::expect(telemetry.query_tiles == 3 && telemetry.completed_query_rows == queries.size() &&
                   telemetry.emitted_pairs == 8 && telemetry.null_query_rows == 252 &&
                   telemetry.empty_query_rows == 1 && telemetry.refinement_pairs == 16 &&
                   telemetry.finite_distance_pairs == 16,
               "page telemetry lost search or emission work across tiles");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    std::vector<Pair> expected;
    for (const uint64_t row : {0, 127, 128, 256})
        for (uint64_t target = 0; target < 2; ++target) expected.push_back({row, target, 1});
    std::sort(actual.begin(), actual.end());
    compare({CUGEO_GEOMETRY_CUDA_SUCCESS, actual}, CUGEO_GEOMETRY_CUDA_SUCCESS, expected);
    rp::expect(ready_cost, "ready tile page adds a redundant control fence");
    rp::expect(dispatch_cost, "one-result emission dispatch scales with the active tile");
    rp::expect(batch_cost, "page control copy/fence cost differs from performed batches");

    for (bool polygonal : {false, true}) {
        auto miss_q = decode(f, polygonal ? Rows{"POLYGON((-1 -1,1 -1,1 1,-1 1,-1 -1))"}
                                         : Rows{"POINT(0 0)"}, polygonal ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT,
                             polygonal ? 17101 : 17102);
        auto miss_t = decode(f, polygonal ? Rows(64, "POLYGON((100 100,101 100,101 101,100 101,100 100))")
                                         : Rows(64, "POINT(100 100)"),
                             polygonal ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT, polygonal ? 17103 : 17104);
        request = minimum_request(f, miss_q, miss_t, 1);
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_create(f.context, miss_q.geometry.value, miss_t.index,
                  &request, &cursor, nullptr, &diagnostic), diagnostic, "cutoff cost create");
        auto stats = rp::descriptor<cugeo_geometry_cuda_stats>();
        cugeo_geometry_cuda_result* page = nullptr;
        rp::call(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, 1, &page, &stats, &diagnostic),
                 diagnostic, "cutoff cost next");
        rp::expect(read(page).empty(), "disjoint cutoff emitted a pair");
        std::cout << "cutoff cost polygonal=" << polygonal << " refinements=" << stats.refinement_pairs << '\n';
        rp::expect(stats.refinement_pairs == 0, "proved disjoint cutoff still measures target rows");
        cugeo_geometry_cuda_result_release(page);
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    }
}

void unresolved_domain() {
    dt::Fixture f(64);
    auto q = decode(f, {"POINT(0 0)", "POINT(1e39 0)", std::nullopt, "POINT EMPTY"}, CUGEO_GEOMETRY_CUDA_POINT, 12001);
    auto t = decode(f, {"POINT(1e39 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 12002);
    compare(run(f, q, t, minimum_request(f, q, t), 3), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, {});
    compare(run(f, q, t, minimum_request(f, q, t, 1), 3), CUGEO_GEOMETRY_CUDA_SUCCESS, {{1, 0, 0}});
    const std::vector<uint64_t> resolved{1, 2, 3};
    auto request = minimum_request(f, q, t);
    request.query_count = resolved.size();
    compare(run(f, q, t, request, 1, &resolved), CUGEO_GEOMETRY_CUDA_SUCCESS, {{1, 0, 0}});
    auto absent = decode(f, {std::nullopt, "POINT EMPTY"}, CUGEO_GEOMETRY_CUDA_POINT, 12003);
    compare(run(f, q, absent, minimum_request(f, q, absent), 3), CUGEO_GEOMETRY_CUDA_SUCCESS, {});
    auto zero = decode(f, {}, CUGEO_GEOMETRY_CUDA_POINT, 12004);
    compare(run(f, q, zero, minimum_request(f, q, zero), 3), CUGEO_GEOMETRY_CUDA_SUCCESS, {});
    compare(run(f, zero, t, minimum_request(f, zero, t), 3), CUGEO_GEOMETRY_CUDA_SUCCESS, {});
}

// Wide query tiles preserve every query occurrence.
void lanes_past_residency() {
    for (const uint64_t count : {16385, 262147}) {
        const auto points = HostPoints(std::vector<PointRow>(count, {0, 0}));
        const auto capacity = count == 16385 ? 4096 : count;
        auto handles = prepare(points, HostRegions({polygon(rectangle(3, -1, 4, 1))}),
                               1ull << 29, 4326, 4326, 128, count - 1, 1ull << 24, capacity);
        auto value = request(handles, 0, points.states.size(), 0);
        value.selection = CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_point_region_nearest_cursor_create(handles.context, handles.queries, handles.index,
                  &value, &cursor, nullptr, &diagnostic), diagnostic, "wide tile create");
        const auto rows = drain(cursor, capacity, 1ull << 29);
        expect(rows.size() == points.states.size(), "wide tiles lost query occurrences");
        for (uint64_t i = 0; i < rows.size(); ++i)
            expect(rows[i].query == i && rows[i].target == 0 && rows[i].distance == 3,
                   "wide tile occurrence/distance mismatch");
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    }
}

void uniform_pages_past_residency() {
    constexpr uint64_t count = 262147;
    const auto points = HostPoints(std::vector<PointRow>(count, {0, 0}));
    const auto target = polygon(rectangle(3, -1, 4, 1));
    // Wide partial pages split tied occurrences across page boundaries.
    constexpr uint64_t capacity = 2 * 65537 - 1;
    auto handles = prepare(points, HostRegions({target, target}),
                           1ull << 29, 4326, 4326, 128, count, 1ull << 24, capacity);
    auto value = request(handles, 0, count, 0);
    value.selection = CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(handles.context, handles.queries, handles.index,
              &value, &cursor, nullptr, &diagnostic), diagnostic, "uniform wide tile create");
    const auto rows = drain(cursor, capacity, 1ull << 29);
    expect(rows.size() == 2 * count, "uniform wide tile lost tied occurrences");
    for (uint64_t i = 0; i < count; ++i) {
        const auto& first = rows[2 * i];
        const auto& second = rows[2 * i + 1];
        expect(first.query == i && second.query == i && first.target < 2 &&
                   second.target < 2 && first.target != second.target &&
                   first.distance == 3 && second.distance == 3,
               "uniform wide tile occurrence/distance mismatch");
    }
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

void selected_profile() {
    dt::Fixture f(64);
    auto t = decode(f, {"POINT(0 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 13001);
    for (bool dimensions : {false, true}) {
        auto q = decode(f, dimensions ? Rows{"POINT Z(0 0 1)", "POINT(0 0)"}
                                     : Rows{"LINESTRING(0 0,1 0)", "POINT(0 0)"},
                        dimensions ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_ANY, dimensions ? 13002 : 13003);
        auto request = minimum_request(f, q, t);
        request.first_query = 1;
        request.query_count = 1;
        compare(run(f, q, t, request, 1), CUGEO_GEOMETRY_CUDA_SUCCESS, {{1, 0, 0}});
        request.first_query = 0;
        const std::vector<uint64_t> selected{1};
        compare(run(f, q, t, request, 1, &selected), CUGEO_GEOMETRY_CUDA_SUCCESS, {{1, 0, 0}});
        compare(run(f, q, t, minimum_request(f, q, t), 3), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, {});
    }
    auto q = decode(f, {"POINT(0 0)"}, CUGEO_GEOMETRY_CUDA_POINT, 13004);
    auto line = decode(f, {"LINESTRING(0 0,1 0)"}, CUGEO_GEOMETRY_CUDA_REGION, 13005);
    compare(run(f, q, line, minimum_request(f, q, line), 1), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, {});
    auto xyz = decode(f, {"POINT Z(0 0 1)"}, CUGEO_GEOMETRY_CUDA_POINT, 13006);
    compare(run(f, q, xyz, minimum_request(f, q, xyz), 1), CUGEO_GEOMETRY_CUDA_UNSUPPORTED, {});
    auto empty = decode(f, {"LINESTRING EMPTY", std::nullopt}, CUGEO_GEOMETRY_CUDA_REGION, 13007);
    compare(run(f, q, empty, minimum_request(f, q, empty), 1), CUGEO_GEOMETRY_CUDA_SUCCESS, {});
}

void capacity_retry() {
    auto handles = prepare(HostPoints(std::vector<PointRow>(4096, {0, 0})),
                           HostRegions(std::vector<RegionRow>(256, polygon(rectangle(3, -1, 4, 1)))),
                           1ull << 24, 4326, 4326, 128, 128, 1ull << 24, 4096ull * 256);
    auto value = request(handles, 0, 4096, 0);
    value.selection = CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(handles.context, handles.queries, handles.index,
              &value, &cursor, nullptr, &diagnostic), diagnostic, "retry create");
    cugeo_geometry_cuda_result* page = nullptr;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, 4096ull * 256, &page, nullptr, &diagnostic)
               == CUGEO_GEOMETRY_CUDA_CAPACITY && !page, "oversized page was not retryable capacity");
    auto info = descriptor<cugeo_geometry_cuda_point_region_nearest_cursor_info>();
    call(cugeo_geometry_cuda_point_region_nearest_cursor_get_info(cursor, &info, &diagnostic), diagnostic, "retry info");
    expect(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE, "page admission consumed continuation");
    call(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, 1, &page, nullptr, &diagnostic), diagnostic, "smaller retry");
    const auto pairs = read(page);
    expect(pairs.size() == 1 && pairs[0].query == 0 && pairs[0].distance == 3,
           "retry lost the first occurrence");
    cugeo_geometry_cuda_result_release(page);
    call(cugeo_geometry_cuda_point_region_nearest_cursor_cancel(cursor, &diagnostic), diagnostic, "retry cancel");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
}

void refusal_after_a_page() {
    std::vector<PointRow> rows(129, {0, 0});
    rows.back() = {1e39, 0};
    auto handles = prepare(HostPoints(rows), HostRegions({polygon(rectangle(0, 0, 1, 1))}),
                           1ull << 29, 4326, 4326, 128, 128, 1ull << 24, 256);
    auto value = request(handles, 0, rows.size(), 0);
    value.selection = CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(handles.context, handles.queries, handles.index,
              &value, &cursor, nullptr, &diagnostic), diagnostic, "partial domain create");
    cugeo_geometry_cuda_result* first = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, 1, &first, nullptr, &diagnostic), diagnostic, "first page");
    const auto expected = read(first);
    expect(expected == std::vector<Pair>{{0, 0, 0}}, "first page differs");
    cugeo_geometry_cuda_result* failed = nullptr;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, 128, &failed, nullptr, &diagnostic)
               == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !failed, "unresolved later query published a partial page");
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, 1, &failed, nullptr, &diagnostic)
               == CUGEO_GEOMETRY_CUDA_UNSUPPORTED && !failed, "later refusal was retryable");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    expect(read(first) == expected, "later refusal corrupted a retained page");
    cugeo_geometry_cuda_result_release(first);
}

void retry_cancel_lifetime() {
    const auto points = HostPoints({{0, 0}, {0, 0}, {10, 0}});
    const auto regions = HostRegions({polygon(rectangle(3, -1, 4, 1)),
                                      polygon(rectangle(-4, -1, -3, 1)),
                                      polygon(rectangle(3, -1, 4, 1))});
    auto handles = prepare(points, regions, 1ull << 26, 4326, 4326, 128, 2);
    auto request_value = request(handles, 0, 3, 0);
    request_value.selection = CUGEO_GEOMETRY_CUDA_NEAREST_ALL_MINIMUM;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(handles.context, handles.queries, handles.index,
              &request_value, &cursor, nullptr, &diagnostic), diagnostic, "lifetime create");
    cugeo_geometry_cuda_result* page = nullptr;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, 1, &page, nullptr, &diagnostic)
               == CUGEO_GEOMETRY_CUDA_SUCCESS, "first lifetime page failed");
    const auto expected = read(page);
    expect(!expected.empty(), "lifetime witness emitted nothing");
    call(cugeo_geometry_cuda_point_region_nearest_cursor_cancel(cursor, &diagnostic), diagnostic, "cancel");
    cugeo_geometry_cuda_result* cancelled = nullptr;
    expect(cugeo_geometry_cuda_point_region_nearest_cursor_next(cursor, 1, &cancelled, nullptr, &diagnostic)
               == CUGEO_GEOMETRY_CUDA_CANCELLED && !cancelled, "cancel published a page");
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    cugeo_geometry_cuda_index_release(handles.index); handles.index = nullptr;
    cugeo_geometry_cuda_geometry_release(handles.queries); handles.queries = nullptr;
    cugeo_geometry_cuda_geometry_release(handles.regions); handles.regions = nullptr;
    cugeo_geometry_cuda_context_release(handles.context); handles.context = nullptr;
    expect(read(page) == expected, "page changed after parent release");
    cugeo_geometry_cuda_result_release(page);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--cost") {
            page_costs();
            dense_publication_cost();
            uniform_publication_cost();
            return 0;
        }
        // An optional `stored` or `pages` runs only that half.
        const std::string part = argc == 4 ? argv[3] : "";
        rp::expect(argc == 3 || (argc == 4 && (part == "stored" || part == "pages")),
                   "usage: nearest_minimum witnesses.txt nearest.jsonl [stored | pages]");
        if (part != "pages") {
            stored_cases(argv[1], load_reference(argv[2]));
            composition();
            selected_profile();
            long_ties_and_tiles();
        }
        if (part == "stored") {
            std::cout << "all-minimum nearest stored cases passed\n";
            return 0;
        }
        partial_pages_with_gaps();
        uniform_and_unequal_pages();
        dense_and_resumed_pages();
        cutoff_bounds_and_profiles();
        unresolved_domain();
        capacity_retry();
        lanes_past_residency();
        uniform_pages_past_residency();
        retry_cancel_lifetime();
        refusal_after_a_page();
        std::cout << "all-minimum nearest passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
