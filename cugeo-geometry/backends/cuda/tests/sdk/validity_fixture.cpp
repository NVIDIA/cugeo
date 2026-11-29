// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Invalid-polygon answers are captured in backends/cuda/tests/validity.
// Listed differences remain defects under contracts/validity.md.

#include "../geometry/exact_distance_reference.hpp"
#include "region_pair_cursor_fixture.hpp"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"
#include "validity_shapes.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <optional>
#include <set>

namespace {

using namespace region_pair_fixture;

using validity::table;

struct Rows {
    std::vector<int> ids;
    std::vector<Row> rows;
    std::map<int, uint64_t> row_of;
};

// A shape row keeps its EMPTY members as ringless parts; a row with no
// vertex is EMPTY.
Rows rows(const std::string& path) {
    Rows out;
    for (const auto& shape : validity::shapes(path)) {
        out.row_of[shape.id] = out.ids.size();
        out.ids.push_back(shape.id);
        out.rows.push_back({shape.empty() ? uint8_t(CUGEO_GEOMETRY_CUDA_EMPTY) : uint8_t(CUGEO_GEOMETRY_CUDA_NONEMPTY),
                            shape.family(), shape.parts});
    }
    return out;
}

// contracts/validity.md requires exact fixture agreement; the listed
// validity_known_differences.tsv pairs remain defects.
std::map<std::string, std::string> known_differences(const std::string& path) {
    std::map<std::string, std::string> out;
    for (const auto& fields : table(path))
        out[fields[0] + " " + fields[1] + " " + fields[2]] = fields[3];
    return out;
}

uint32_t operation(const std::string& predicate) {
    static const std::map<std::string, uint32_t> operations{
        {"intersects", CUGEO_GEOMETRY_CUDA_INTERSECTS}, {"contains", CUGEO_GEOMETRY_CUDA_CONTAINS},
        {"covers", CUGEO_GEOMETRY_CUDA_COVERS},         {"within", CUGEO_GEOMETRY_CUDA_WITHIN},
        {"coveredby", CUGEO_GEOMETRY_CUDA_COVERED_BY},  {"touches", CUGEO_GEOMETRY_CUDA_TOUCHES}};
    return operations.at(predicate.substr(0, predicate.find('_')));
}

using cugeo::geometry::cuda::test_support::Device;

template <class T>
std::vector<T> download(const void* pointer, size_t count) {
    std::vector<T> out(count);
    if (count && cudaMemcpy(out.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost) !=
                     cudaSuccess)
        fail("cudaMemcpy");
    return out;
}

// Uploads on the consumer's producer stream: a pageable cudaMemcpy may return
// before its DMA lands, and the legacy stream does not order a non-blocking one.
template <class T>
Device upload_span(const std::vector<T>& values, cudaStream_t stream) {
    Device out(values.size() * sizeof(T));
    if (!values.empty() && cudaMemcpyAsync(out.pointer, values.data(), values.size() * sizeof(T),
                                           cudaMemcpyHostToDevice, stream) != cudaSuccess)
        fail("cudaMemcpyAsync");
    return out;
}

struct Points {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, dimensions;
    void add(double x, double y) {
        coordinates.insert(coordinates.end(), {x, y, 0, 0});
        states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
    cugeo_geometry_cuda_geometry_desc geometry(uint64_t version, uint32_t assurance) const {
        auto out = descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_POINT;
        out.rows = out.vertices = states.size();
        out.coordinate_stride_bytes = 32;
        out.coordinates = coordinates.data();
        out.coordinates_bytes = coordinates.size() * sizeof(double);
        out.states = states.data();
        out.states_bytes = states.size();
        out.dimensions = dimensions.data();
        out.dimensions_bytes = dimensions.size();
        out.identity = {version, 29, version, 29, assurance, 4326};
        return out;
    }
};

// One context and the fixture's shapes and probes, uploaded and prepared.
struct Fixture {
    std::string directory;
    std::map<std::string, std::string> known;
    uint32_t assurance;
    Rows shapes, probes;
    Handles shape_handles, probe_handles;
    CUcontext native{};
    int32_t ordinal = 0;
    cudaStream_t stream{};

    Fixture(std::string path, const std::string& differences, uint32_t tag)
        : directory(std::move(path)), known(known_differences(differences)), assurance(tag), shapes(rows(directory + "/shapes.tsv")),
          probes(rows(directory + "/probes.tsv")) {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        auto options = descriptor<cugeo_geometry_cuda_context_options>();
        options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
        options.owned_device_bytes = 1ull << 30;

        options.host_output_bytes = 1ull << 26;
        options.output_rows = 1ull << 20;
        options.point_tile = 128;
        options.work_per_launch = 128;
        call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &shape_handles.context, &diagnostic), diagnostic,
             "context create");
        call(cugeo_geometry_cuda_context_cuda_identity(shape_handles.context, &native, &ordinal, &diagnostic),
             diagnostic, "context identity");
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            fail("stream create");
        HostRegions shape_regions(shapes.rows, 4326, 71);
        HostRegions probe_regions(probes.rows, 4326, 72);
        shape_regions.assurance = probe_regions.assurance = assurance;
        upload_and_prepare(shape_handles, shape_regions);
        probe_handles.context = shape_handles.context;
        upload_and_prepare(probe_handles, probe_regions);
        probe_handles.context = nullptr;
    }
    ~Fixture() { cudaStreamDestroy(stream); }

    cugeo_geometry_cuda_context* context() const { return shape_handles.context; }
    std::string label() const { return " (assurance " + std::to_string(assurance) + ")"; }

    cugeo_geometry_cuda_geometry* upload(const cugeo_geometry_cuda_geometry_desc& desc) const {
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_geometry* out = nullptr;
        call(cugeo_geometry_cuda_geometry_upload(context(), &desc, &out, &diagnostic), diagnostic,
             "geometry upload");
        return out;
    }
};

struct Geometry {
    cugeo_geometry_cuda_geometry* value = nullptr;
    explicit Geometry(cugeo_geometry_cuda_geometry* g) : value(g) {}
    ~Geometry() { cugeo_geometry_cuda_geometry_release(value); }
    Geometry(const Geometry&) = delete;
    Geometry& operator=(const Geometry&) = delete;
};

// A strategy the test knob forces, and whether it runs only over a right
// index of Points; over any other the BVH runs.
struct Strategy {
    const char* knob;
    cugeo_geometry_cuda_candidate_strategy ran;
    bool points_only;
};
constexpr Strategy kStrategies[] = {{"binary_bvh", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH, false},
                                    {"packed_str", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR, false},
                                    {"quadtree", CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE, true}};

PairBag run_pairs(const Fixture& f, const Strategy& strategy, cugeo_geometry_cuda_index* left,
                  cugeo_geometry_cuda_index* right, bool right_points, uint32_t op, uint64_t count,
                  uint64_t capacity = 7) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto left_info = descriptor<cugeo_geometry_cuda_index_info>();
    auto right_info = descriptor<cugeo_geometry_cuda_index_info>();
    call(cugeo_geometry_cuda_index_get_info(left, &left_info, &diagnostic), diagnostic, "left info");
    call(cugeo_geometry_cuda_index_get_info(right, &right_info, &diagnostic), diagnostic, "right info");
    auto request = descriptor<cugeo_geometry_cuda_region_pair_request>();
    request.operation = op;
    request.key_relation = CUGEO_GEOMETRY_CUDA_REGION_PAIR_KEY_NONE;
    request.left_count = count;
    request.expected_left_identity = left_info.region_identity;
    request.expected_right_identity = right_info.region_identity;
    expect(!setenv("CUGEO_GEOMETRY_CUDA_TEST_CANDIDATE_EVIDENCE", strategy.knob, 1), "candidate evidence knob");
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_region_pair_cursor_create(f.context(), left, right, &request, &cursor, nullptr,
                                         &diagnostic),
         diagnostic, "pair cursor create");
    auto telemetry = descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
    const auto status = cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor, &telemetry, &diagnostic);
    const auto ran = strategy.points_only && !right_points ? CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH
                                                           : strategy.ran;
    if (status || telemetry.candidate_strategy != ran) {
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        fail(std::string("a pair cursor under ") + strategy.knob +
             " evidence did not run its strategy");
    }
    auto bag = drain(cursor, capacity, false);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    return bag;
}

struct PairCase {
    std::string predicate;
    int shape = 0, probe = 0;
    bool expected = false;
    bool rule = false;
};

std::vector<PairCase> pair_cases(const std::string& directory) {
    std::vector<PairCase> out;
    for (const auto& fields : table(directory + "/pairs.tsv"))
        out.push_back({fields[0], std::stoi(fields[1]), std::stoi(fields[2]), fields[3] == "t",
                       fields[4] == "rule"});
    return out;
}

bool reversed(const std::string& predicate) {
    return predicate.size() > 4 && predicate.compare(predicate.size() - 4, 4, "_rev") == 0;
}

// Every pair answer of pairs.tsv in its exact multiplicity: a pair the
// fixture expects once, every other pair of the two columns never.
void region_pairs(const Fixture& f, const Strategy& strategy) {
    std::map<std::string, PairBag> answers;
    std::map<std::string, size_t> expected_rows;
    std::set<std::string> visited;
    size_t checked = 0, rule = 0, known = 0;
    std::string failures;
    for (const auto& c : pair_cases(f.directory)) {
        const bool reverse = reversed(c.predicate);
        if (!answers.count(c.predicate)) {
            const auto op = operation(c.predicate);
            answers[c.predicate] =
                reverse ? run_pairs(f, strategy, f.probe_handles.index, f.shape_handles.index,
                                    false, op, f.probes.rows.size())
                        : run_pairs(f, strategy, f.shape_handles.index, f.probe_handles.index,
                                    false, op, f.shapes.rows.size());
        }
        const auto shape = f.shapes.row_of.at(c.shape), probe = f.probes.row_of.at(c.probe);
        const auto key = reverse ? std::make_pair(probe, shape) : std::make_pair(shape, probe);
        const auto rows = answers[c.predicate].count(key);
        const bool actual = rows != 0;
        const auto id = c.predicate + " " + std::to_string(c.shape) + " " +
                        std::to_string(c.probe);
        const bool difference = f.known.count(id) != 0;
        visited.insert(id);
        ++checked;
        rule += c.rule;
        const auto name = c.predicate + "(shape " + std::to_string(c.shape) + ", probe " +
                          std::to_string(c.probe) + ")";
        expected_rows[c.predicate] += rows;
        if (rows > 1)
            failures += "\n  " + name + ": " + std::to_string(rows) + " rows, expected at most 1";
        if (difference) {
            ++known;
            if (actual == c.expected)
                failures += "\n  " + name + " matches the fixture: remove its known difference";
        } else if (actual != c.expected) {
            failures += "\n  " + name + ": expected " + (c.expected ? "t" : "f") +
                        (c.rule ? " (rule)" : " (PostGIS)");
        }
    }
    for (const auto& [predicate, bag] : answers)
        if (bag.size() != expected_rows[predicate])
            failures += "\n  " + predicate + ": " + std::to_string(bag.size()) +
                        " rows, of which " + std::to_string(expected_rows[predicate]) +
                        " are pairs of the fixture";
    for (const auto& [id, cause] : f.known)
        if (!visited.count(id))
            failures += "\n  known difference " + id + " (" + cause +
                        ") names no pair of pairs.tsv";
    expect(failures.empty(), "region pair answers differ" + f.label() + " under " +
                                 strategy.knob + failures);
    std::cout << "region pairs" << f.label() << " " << strategy.knob << ": " << checked
              << " answers, " << rule
              << " by the rule, " << known << " known differences\n";
}

// ST_Intersects(rows[i], literal) for every row of `rows`.
std::vector<uint8_t> literal_intersects(const Fixture& f, cugeo_geometry_cuda_geometry* literal,
                                        uint64_t literal_row, cugeo_geometry_cuda_geometry* rows,
                                        uint64_t count) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto request = descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    request.literal_row = literal_row;
    request.row_count = count;
    cugeo_geometry_cuda_result* result = nullptr;
    call(cugeo_geometry_cuda_filter_literal_region_intersects(f.context(), literal, rows, &request, &result,
                                                nullptr, &diagnostic),
         diagnostic, "literal filter");
    std::vector<uint8_t> values(count), valid(count);
    const auto status =
        cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), valid.data(), count, &diagnostic);
    cugeo_geometry_cuda_result_release(result);
    call(status, diagnostic, "copy booleans");
    for (uint64_t i = 0; i < count; ++i) expect(valid[i], "literal filter answered NULL");
    return values;
}

// ST_Intersects(row, literal) of every shape row against each probe literal,
// and of every probe row against each Polygon shape literal.
void literal_filter(const Fixture& f) {
    std::map<std::pair<int, int>, bool> expected;
    for (const auto& c : pair_cases(f.directory))
        if (c.predicate == "intersects") expected[{c.shape, c.probe}] = c.expected;
    size_t checked = 0;
    std::string failures;
    const auto filter = [&](cugeo_geometry_cuda_geometry* literal, uint64_t literal_row, cugeo_geometry_cuda_geometry* rows,
                            const std::vector<int>& row_ids, int literal_id,
                            bool literal_is_probe) {
        const auto values = literal_intersects(f, literal, literal_row, rows, row_ids.size());
        for (size_t i = 0; i < row_ids.size(); ++i) {
            const auto shape = literal_is_probe ? row_ids[i] : literal_id;
            const auto probe = literal_is_probe ? literal_id : row_ids[i];
            const bool want = expected.at({shape, probe});
            ++checked;
            if (bool(values[i]) != want)
                failures += "\n  literal Intersects(shape " + std::to_string(shape) +
                            ", probe " + std::to_string(probe) + "): expected " +
                            (want ? "t" : "f");
        }
    };
    for (size_t p = 0; p < f.probes.ids.size(); ++p)
        filter(f.probe_handles.geometry, p, f.shape_handles.geometry, f.shapes.ids,
               f.probes.ids[p], true);
    for (size_t s = 0; s < f.shapes.ids.size(); ++s)
        if (f.shapes.rows[s].family == 3)
            filter(f.shape_handles.geometry, s, f.probe_handles.geometry, f.probes.ids,
                   f.shapes.ids[s], false);
    expect(failures.empty(), "literal Intersects filter differs" + f.label() + failures);
    std::cout << "literal filter" << f.label() << ": " << checked << " answers\n";
}

// Per shape id, grid.tsv's ST_Contains / ST_Covers locations and ST_Touches
// answers of the grid Points, in grid id order.
std::map<int, std::pair<std::string, std::string>> grid_answers(const std::string& dir) {
    std::map<int, std::pair<std::string, std::string>> out;
    for (const auto& fields : table(dir + "/grid.tsv"))
        out[std::stoi(fields[0])] = {fields[1], fields[2]};
    return out;
}

// The answer of `op` for a Point at grid `location` ('I', 'B' or 'E') with
// ST_Touches answer `touches` of a shape, the Point first or second.
bool point_answer(uint32_t op, bool point_first, char location, char touches) {
    switch (op) {
    case CUGEO_GEOMETRY_CUDA_INTERSECTS: return location != 'E';
    case CUGEO_GEOMETRY_CUDA_CONTAINS: return !point_first && location == 'I';
    case CUGEO_GEOMETRY_CUDA_WITHIN: return point_first && location == 'I';
    case CUGEO_GEOMETRY_CUDA_COVERS: return !point_first && location != 'E';
    case CUGEO_GEOMETRY_CUDA_COVERED_BY: return point_first && location != 'E';
    default: return touches == 't' || touches == 'T';
    }
}

constexpr uint32_t kTopology[] = {CUGEO_GEOMETRY_CUDA_INTERSECTS, CUGEO_GEOMETRY_CUDA_CONTAINS,   CUGEO_GEOMETRY_CUDA_WITHIN,
                                  CUGEO_GEOMETRY_CUDA_COVERS,     CUGEO_GEOMETRY_CUDA_COVERED_BY, CUGEO_GEOMETRY_CUDA_TOUCHES};

// Every Point/Region predicate of every grid Point and every shape, in both
// operand orders, against ST_Contains / ST_Covers locations and ST_Touches.
void point_grid(const Fixture& f) {
    const auto grid = validity::points(f.directory, "grid");
    const auto expected = grid_answers(f.directory);
    Points host;
    std::vector<uint64_t> targets;
    for (size_t s = 0; s < f.shapes.ids.size(); ++s)
        for (const auto& [x, y] : grid) {
            host.add(x, y);
            targets.push_back(s);
        }
    Geometry geometry(f.upload(host.geometry(81, f.assurance)));
    size_t checked = 0, rule = 0;
    std::string failures;
    for (const uint32_t op : kTopology)
        for (const uint32_t order : {0u, 1u}) {
            auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            auto request = descriptor<cugeo_geometry_cuda_point_region_request>();
            request.operation = op;
            request.operand_order = order;
            request.targets = targets.data();
            request.target_count = targets.size();
            cugeo_geometry_cuda_result* result = nullptr;
            call(cugeo_geometry_cuda_evaluate_point_region(f.context(), geometry.value,
                                             f.shape_handles.geometry, &request, &result,
                                             nullptr, &diagnostic),
                 diagnostic, "point region");
            std::vector<uint8_t> values(targets.size()), valid(targets.size());
            call(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), valid.data(),
                                                 values.size(), &diagnostic),
                 diagnostic, "copy booleans");
            cugeo_geometry_cuda_result_release(result);
            for (size_t i = 0; i < targets.size(); ++i) {
                const auto shape = f.shapes.ids[targets[i]];
                const auto g = i % grid.size();
                const char touches = expected.at(shape).second[g];
                // order 0: the Point is the first argument.
                const bool want =
                    point_answer(op, order == 0, expected.at(shape).first[g], touches);
                rule += op == CUGEO_GEOMETRY_CUDA_TOUCHES && (touches == 'T' || touches == 'F');
                ++checked;
                if (!valid[i] || bool(values[i]) != want)
                    failures += "\n  operation " + std::to_string(op) + " order " +
                                std::to_string(order) + " shape " + std::to_string(shape) +
                                " Point (" + std::to_string(grid[g].first) + ", " +
                                std::to_string(grid[g].second) + "): expected " +
                                (want ? "t" : "f");
            }
        }
    expect(failures.empty(), "Point/Region predicates differ" + f.label() + failures);
    std::cout << "Point grid" << f.label() << ": " << checked << " answers, " << rule
              << " Touches by the rule\n";
}

// The grid Points as the Point rows of a mixed region-layout column, with one
// Polygon row that meets no shape, and as a Point column: every topology
// predicate of every shape and row through the pair cursor in both argument
// orders under each strategy, as exact bags, and the literal Intersects
// filter of each Polygon shape over the mixed column, against the answers of
// the Points in Point layout (grid.tsv).
void mixed_points(const Fixture& f) {
    const auto grid = validity::points(f.directory, "grid");
    const auto expected = grid_answers(f.directory);
    std::vector<Row> rows;
    for (const auto& [x, y] : grid) rows.push_back(point(x, y));
    rows.push_back(polygon(rectangle(100, 100, 101, 101)));
    HostRegions regions(rows, 4326, 73);
    regions.assurance = f.assurance;
    Handles column, points;
    struct Borrowed {
        Handles& handles;
        ~Borrowed() { handles.context = nullptr; }
    } borrowed{column}, borrowed_points{points};
    column.context = points.context = f.context();
    upload_and_prepare(column, regions);
    Points grid_points;
    for (const auto& [x, y] : grid) grid_points.add(x, y);
    upload_and_prepare(points, grid_points.geometry(74, f.assurance));
    size_t checked = 0;
    std::string failures;
    const auto report = [&](const std::string& what, const PairBag& got, const PairBag& want) {
        std::vector<std::pair<uint64_t, uint64_t>> missing, extra;
        std::set_difference(want.begin(), want.end(), got.begin(), got.end(),
                            std::back_inserter(missing));
        std::set_difference(got.begin(), got.end(), want.begin(), want.end(),
                            std::back_inserter(extra));
        const auto list = [&](const char* kind, const auto& pairs) {
            for (size_t i = 0; i < pairs.size() && i < 8; ++i)
                failures += "\n  " + what + " " + kind + " (" + std::to_string(pairs[i].first) +
                            ", " + std::to_string(pairs[i].second) + ")";
        };
        if (!missing.empty() || !extra.empty())
            failures += "\n  " + what + ": " + std::to_string(missing.size()) + " missing, " +
                        std::to_string(extra.size()) + " extra rows";
        list("missing", missing);
        list("extra", extra);
    };
    for (const auto& strategy : kStrategies)
        for (const bool point_column : {false, true})
            for (const uint32_t op : kTopology)
                for (const bool point_first : {false, true}) {
                    auto* index = point_column ? points.index : column.index;
                    const auto count = point_column ? grid.size() : rows.size();
                    const auto got =
                        point_first
                            ? run_pairs(f, strategy, index, f.shape_handles.index, false, op,
                                        count, 1u << 16)
                            : run_pairs(f, strategy, f.shape_handles.index, index, point_column,
                                        op, f.shapes.rows.size(), 1u << 16);
                    PairBag want;
                    for (size_t s = 0; s < f.shapes.ids.size(); ++s)
                        for (size_t g = 0; g < grid.size(); ++g) {
                            const auto& [locations, touches] = expected.at(f.shapes.ids[s]);
                            ++checked;
                            if (point_answer(op, point_first, locations[g], touches[g]))
                                want.emplace(point_first ? std::pair<uint64_t, uint64_t>(g, s)
                                                         : std::pair<uint64_t, uint64_t>(s, g));
                        }
                    report(std::string(strategy.knob) + (point_column ? " Point column" : "") +
                               " operation " + std::to_string(op) +
                               (point_first ? " Point first" : ""),
                           got, want);
                }
    for (size_t s = 0; s < f.shapes.ids.size(); ++s) {
        if (f.shapes.rows[s].family != 3) continue;
        const auto values =
            literal_intersects(f, f.shape_handles.geometry, s, column.geometry, rows.size());
        const auto& locations = expected.at(f.shapes.ids[s]).first;
        for (size_t g = 0; g < rows.size(); ++g) {
            const bool want = g < grid.size() && locations[g] != 'E';
            ++checked;
            if (bool(values[g]) != want)
                failures += "\n  literal Intersects(row " + std::to_string(g) + ", shape " +
                            std::to_string(f.shapes.ids[s]) + "): expected " +
                            (want ? "t" : "f");
        }
    }
    expect(failures.empty(), "mixed-column Points differ" + f.label() + failures);
    std::cout << "mixed-column Points" << f.label() << ": " << checked << " answers\n";
}

std::optional<double> number(const std::string& text) {
    return text.empty() ? std::nullopt : std::optional<double>(std::stod(text));
}

std::string text(const std::optional<double>& value) {
    return value ? std::to_string(*value) : "NULL";
}

// ST_Distance of every distance Point and shape: NULL exactly where the SQL oracle's
// is, otherwise within `2^-45 S + 2^-510` of the SQL oracle's value (S the pair's
// largest coordinate magnitude) and zero exactly when the exact oracle has the
// Point meet the shape (contracts/distance-pairs.md).
void distances(const Fixture& f) {
    const auto set = validity::points(f.directory, "distance");
    Points host;
    for (const auto& [x, y] : set) host.add(x, y);
    Geometry geometry(f.upload(host.geometry(82, f.assurance)));
    std::vector<uint64_t> left, right;
    std::vector<std::optional<double>> want;
    for (const auto& [key, distance] : validity::distances(f.directory)) {
        right.push_back(f.shapes.row_of.at(key.first));
        left.push_back(key.second);
        want.push_back(distance);
    }
    const auto count = want.size();
    auto d_left = upload_span(left, f.stream), d_right = upload_span(right, f.stream);
    Device values(count * 8), valid(count);
    auto request = descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
    request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
    request.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
    request.count = count;
    request.left_rows = static_cast<const uint64_t*>(d_left.pointer);
    request.right_rows = static_cast<const uint64_t*>(d_right.pointer);
    request.left_rows_bytes = request.right_rows_bytes = count * 8;
    request.values = values.pointer;
    request.values_bytes = count * 8;
    request.valid = static_cast<uint8_t*>(valid.pointer);
    request.valid_bytes = count;
    request.cuda_context = f.native;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    request.device_ordinal = f.ordinal;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_measure_distance_pairs_device(f.context(), geometry.value,
                                             f.shape_handles.geometry, &request, nullptr,
                                             &diagnostic),
         diagnostic, "distance pairs");
    const auto got = download<double>(values.pointer, count);
    const auto defined = download<uint8_t>(valid.pointer, count);
    std::string failures;
    uint64_t differing = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto value = defined[i] ? std::optional<double>(got[i]) : std::nullopt;
        const auto [px, py] = set[left[i]];
        double scale = std::fmax(std::fabs(px), std::fabs(py));
        std::vector<exact_distance::Part> shape;
        for (const auto& part : f.shapes.rows[right[i]].parts) {
            if (part.empty() || part[0].empty()) continue;
            exact_distance::Part exact{exact_distance::Part::polygon, {}};
            for (const auto& ring : part) {
                exact.rings.emplace_back();
                for (const auto& [x, y] : ring) {
                    scale = std::fmax(scale, std::fmax(std::fabs(x), std::fabs(y)));
                    exact.rings.back().push_back({x, y});
                }
            }
            shape.push_back(std::move(exact));
        }
        bool agrees = value.has_value() == want[i].has_value();
        if (agrees && value) {
            const bool meet = exact_distance::rows_meet(
                {exact_distance::Part{exact_distance::Part::point, {{{px, py}}}}}, shape);
            agrees = std::fabs(*value - *want[i]) <= exact_distance::reference_band(scale) &&
                     (*value == 0) == meet;
        }
        differing += value != want[i];
        if (!agrees)
            failures += "\n  ST_Distance(Point " + std::to_string(left[i]) + ", shape " +
                        std::to_string(f.shapes.ids[right[i]]) + "): " + text(value) +
                        ", PostGIS " + text(want[i]);
    }
    expect(failures.empty(), "ST_Distance differs" + f.label() + failures);
    std::cout << "distance" << f.label() << ": " << count << " answers, " << differing
              << " differ from PostGIS within the band\n";
}

template <class T>
std::vector<T> measure(const Fixture& f, uint32_t kind, std::vector<uint8_t>& valid) {
    const auto rows = f.shapes.ids.size();
    Device values(rows * sizeof(T)), defined(rows);
    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
    request.measure = kind;
    request.values = values.pointer;
    request.values_bytes = rows * sizeof(T);
    request.valid = static_cast<uint8_t*>(defined.pointer);
    request.valid_bytes = rows;
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_geometry_measure_device(f.context(), f.shape_handles.geometry, &request, nullptr,
                                       &diagnostic),
         diagnostic, "measure");
    valid = download<uint8_t>(defined.pointer, rows);
    return download<T>(values.pointer, rows);
}

// The numbers of a WKT text in order.
std::vector<double> wkt_numbers(const std::string& wkt) {
    std::vector<double> out;
    std::string token;
    for (const char c : wkt + " ") {
        if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == 'e' || c == '+') {
            token += c;
        } else if (!token.empty()) {
            out.push_back(std::stod(token));
            token.clear();
        }
    }
    return out;
}

void unary(const Fixture& f) {
    const auto rows = f.shapes.ids.size();
    std::vector<uint8_t> valid;
    std::string failures;
    const auto expected = table(f.directory + "/unary.tsv");
    expect(expected.size() == rows, "unary.tsv and shapes.tsv differ in rows");
    const auto check = [&](const char* name, size_t column, const std::vector<double>& got) {
        for (size_t i = 0; i < rows; ++i) {
            const auto want = number(expected[i][column]);
            const auto value = valid[i] ? std::optional<double>(got[i]) : std::nullopt;
            if (value != want)
                failures += std::string("\n  ") + name + "(shape " + expected[i][0] + "): " +
                            text(value) + ", PostGIS " + text(want);
        }
    };
    for (size_t i = 0; i < rows; ++i)
        expect(std::stoi(expected[i][0]) == f.shapes.ids[i], "unary.tsv row order");
    check("ST_Area", 1, measure<double>(f, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA, valid));
    const auto npoints = measure<int32_t>(f, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS, valid);
    check("ST_NPoints", 2, std::vector<double>(npoints.begin(), npoints.end()));
    check("ST_XMin", 3, measure<double>(f, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN, valid));
    check("ST_YMin", 4, measure<double>(f, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMIN, valid));
    check("ST_XMax", 5, measure<double>(f, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMAX, valid));
    check("ST_YMax", 6, measure<double>(f, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMAX, valid));

    auto request = descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
    request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE;
    request.identity = {83, 29, 83, 29, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 4326};
    request.cuda_context = f.native;
    request.device_ordinal = f.ordinal;
    request.producer_stream = reinterpret_cast<CUstream>(f.stream);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* raw = nullptr;
    call(cugeo_geometry_cuda_geometry_derive_device(f.context(), f.shape_handles.geometry, &request, &raw,
                                      nullptr, &diagnostic),
         diagnostic, "envelope");
    Geometry envelope(raw);
    auto view = descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    call(cugeo_geometry_cuda_geometry_borrow_storage_device(envelope.value,
                                              reinterpret_cast<CUstream>(f.stream), &view,
                                              &lease, &diagnostic),
         diagnostic, "borrow envelope");
    if (cudaStreamSynchronize(f.stream) != cudaSuccess) fail("stream synchronize");
    const auto& g = view.geometry;
    const auto coordinates = download<double>(g.coordinates, g.coordinates_bytes / 8);
    const auto families = download<uint8_t>(g.families, g.families_bytes);
    const auto states = download<uint8_t>(g.states, g.states_bytes);
    const auto row_parts = download<uint64_t>(g.row_parts, g.row_parts_bytes / 8);
    const auto part_rings = download<uint64_t>(g.part_rings, g.part_rings_bytes / 8);
    const auto ring_coordinates =
        download<uint64_t>(g.ring_coordinates, g.ring_coordinates_bytes / 8);
    call(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic, "lease release");
    const auto stride = g.coordinate_stride_bytes / 8;
    for (size_t i = 0; i < rows; ++i) {
        const auto& wkt = expected[i][7];
        const uint8_t family = wkt.rfind("POLYGON", 0) == 0        ? 3
                               : wkt.rfind("MULTIPOLYGON", 0) == 0 ? 6
                               : wkt.rfind("LINESTRING", 0) == 0   ? 2
                                                                   : 1;
        const uint8_t state =
            wkt.find("EMPTY") != std::string::npos ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
        const auto want = wkt_numbers(wkt);
        std::vector<double> got;
        const auto first = ring_coordinates[part_rings[row_parts[i]]];
        const auto last = ring_coordinates[part_rings[row_parts[i + 1]]];
        for (auto v = first; v < last; ++v)
            got.insert(got.end(), {coordinates[v * stride], coordinates[v * stride + 1]});
        // An EMPTY envelope is the row as stored: one ringless part per EMPTY
        // member of the WKT.
        bool members = true;
        if (state == CUGEO_GEOMETRY_CUDA_EMPTY) {
            size_t empty_members = 0;
            if (const auto open = wkt.find('('); open != std::string::npos)
                for (auto at = wkt.find("EMPTY", open); at != std::string::npos;
                     at = wkt.find("EMPTY", at + 5))
                    ++empty_members;
            members = row_parts[i + 1] - row_parts[i] == empty_members &&
                      part_rings[row_parts[i]] == part_rings[row_parts[i + 1]];
        }
        if (families[i] != family || states[i] != state || got != want || !members)
            failures += "\n  ST_Envelope(shape " + expected[i][0] + ") differs from " + wkt;
    }
    expect(failures.empty(), "unary measures differ" + f.label() + failures);
    std::cout << "unary" << f.label() << ": " << rows * 7 << " answers\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        expect(argc == 3, "usage: cugeo_geometry_cuda_sdk_validity_fixture <tests/validity> "
                          "<validity_known_differences.tsv>");
        for (const auto assurance : {CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID}) {
            Fixture f(argv[1], argv[2], assurance);
            for (const auto& strategy : kStrategies) region_pairs(f, strategy);
            literal_filter(f);
            point_grid(f);
            mixed_points(f);
            distances(f);
            unary(f);
        }
        std::cout << "invalid-polygon fixture answers pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
