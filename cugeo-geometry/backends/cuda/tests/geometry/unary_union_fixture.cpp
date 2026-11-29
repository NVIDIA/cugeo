// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "tests/geometry/unary_union_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <unistd.h>

namespace {
using namespace unary_union_fixture;

template <class F> std::string refused(F call, const std::string& reason) {
    try { call(); } catch (const std::runtime_error& error) { return error.what(); }
    throw std::runtime_error("accepted invalid " + reason);
}

void parser_controls() {
    for (const auto& malformed : {"", "0", "xx", "020300000000000000", "010300000001000000",
                                  "0106000000010000000103000000", "01030000000000000000"})
        refused([&] { parse(malformed); }, malformed);
}

void model_controls(const Geometry& value, unary_union_cases::Model model) {
    require(compare_model(value, model).empty(), "positive typed model comparison");
    ++model.family;
    require(!compare_model(value, model).empty(), "wrong model family accepted");
    --model.family;
    ++model.srid;
    require(!compare_model(value, model).empty(), "wrong model SRID accepted");
    --model.srid;
    model.zm ^= 1;
    require(!compare_model(value, model).empty(), "wrong model axes accepted");
    model.zm ^= 1;
    ++model.members;
    require(!compare_model(value, model).empty(), "wrong model members accepted");
    --model.members;
    model.sequence = "wrong valid coordinate sequence";
    require(!compare_model(value, model).empty(), "wrong model sequence accepted");
}

void comparator_controls(const std::vector<Observation>& rows,
                         const std::vector<Observation>& originals) {
    require(!rows.empty(), "empty scalar comparison domain");
    auto retained = [&](const auto& inventory, const std::string& name, bool scalar) {
        auto found = std::find_if(inventory.begin(), inventory.end(), [&](const auto& record) {
            return split(record.line, '\t').front() == name;
        });
        require(found != inventory.end(), "required retained control case is missing: " + name);
        auto fields = split(found->line, '\t');
        return std::make_pair(parse(fields[scalar ? 3 : 1]), parse(fields[scalar ? 7 : 2]));
    };
    auto vertices = [](const Geometry& geometry) {
        std::vector<std::pair<uint64_t, uint64_t>> result;
        for (const auto& polygon : xy_polygons(geometry))
            for (const auto& ring : polygon)
                for (const auto& point : ring) result.emplace_back(bits(point.x), bits(point.y));
        std::sort(result.begin(), result.end());
        return result;
    };
    auto wrong_geometry = [&](const Geometry& input, const Geometry& expected,
                              const Geometry& actual, const std::string& label) {
        require(!expected.null && !actual.null && expected.family == actual.family &&
                expected.zm == actual.zm && expected.empty == actual.empty &&
                expected.members == actual.members && expected.srid == actual.srid &&
                !expected.zm && !copied_xy_result(input, expected),
                "wrong-valid control does not reach geometric comparison");
        require(vertices(expected) == vertices(actual) &&
                buffer_fixture::polygons_area(xy_polygons(expected)) ==
                buffer_fixture::polygons_area(xy_polygons(actual)),
                "wrong-valid control must preserve vertices and area");
        require(!compare_reference(expected, actual, expected.srid, input).empty(), label);
    };
    auto nonempty_it = std::find_if(rows.begin(), rows.end(), [](const auto& row) {
        return !row.output.null && !row.output.empty && row.output.zm == 0;
    });
    require(nonempty_it != rows.end(), "no nonempty XY scalar case");
    const auto& nonempty = *nonempty_it;
    const auto& input = nonempty.input;
    const auto& expected = nonempty.output;
    auto actual = expected;
    require(compare_reference(expected, actual, expected.srid, input).empty(), "positive comparison");
    actual.family = actual.family == 3 ? 6 : 3;
    require(!compare_reference(expected, actual, expected.srid, input).empty(), "wrong family accepted");
    actual = expected; actual.zm ^= 2;
    require(!compare_reference(expected, actual, expected.srid, input).empty(), "wrong axes accepted");
    actual = expected; actual.members += 1;
    require(!compare_reference(expected, actual, expected.srid, input).empty(), "wrong member count accepted");
    require(!compare_reference(expected, expected, expected.srid + 1, input).empty(),
            "wrong declared SRID accepted");
    actual = expected;
    auto& ring = actual.family == 3 ? actual.polygons.front().front() :
                 actual.children.front().polygons.front().front();
    ring.back()[0] += 1;
    require(!compare_reference(expected, actual, expected.srid, input).empty(), "open ring accepted");
    actual = expected;
    auto& moved = actual.family == 3 ? actual.polygons.front().front() :
                  actual.children.front().polygons.front().front();
    moved[1][0] += 0.5;
    require(!compare_reference(expected, actual, expected.srid, input).empty(),
            "wrong coordinate accepted");
    const auto ccw = retained(unary_union_cases::scalar, "polygon-ccw", true);
    const auto cw = retained(unary_union_cases::scalar, "polygon-cw", true);
    const auto duplicate = retained(unary_union_cases::scalar, "duplicate", true);
    wrong_geometry(duplicate.first, ccw.second, cw.second, "wrong valid observed row accepted");
    wrong_geometry(duplicate.first, cw.second, ccw.second, "wrong valid expected row accepted");
    const auto hole = retained(unary_union_cases::scalar, "polygon-hole", true);
    const auto hole_reversed = retained(unary_union_cases::scalar, "polygon-hole-reversed", true);
    const auto holed_source = retained(unary_union_cases::original, "holed-overlap", false);
    wrong_geometry(holed_source.first, hole.second, hole_reversed.second,
                   "reversed shell and hole accepted");
    wrong_geometry(holed_source.first, hole_reversed.second, hole.second,
                   "reversed expected shell and hole accepted");
    const auto copied = retained(unary_union_cases::scalar, "polygon-repeated", true);
    require(copied_xy_result(copied.first, copied.second), "copied XY control is not exact");
    actual = copied.second;
    auto& copied_ring = actual.polygons.front().front();
    copied_ring[1][0] = std::nextafter(copied_ring[1][0], copied_ring[1][0] + 1.0);
    require(!compare_reference(copied.second, actual, copied.second.srid, copied.first).empty(),
            "one-ULP copied coordinate accepted");
    actual = ccw.second;
    auto& copied_rotation = actual.polygons.front().front();
    std::rotate(copied_rotation.begin(), copied_rotation.begin() + 1, copied_rotation.end() - 1);
    copied_rotation.back() = copied_rotation.front();
    require(!compare_reference(ccw.second, actual, ccw.second.srid, ccw.first).empty(),
            "copied ring rotation accepted");
    require(!compare_reference(ccw.second, cw.second, ccw.second.srid, ccw.first).empty(),
            "copied ring direction accepted");
    for (const auto& name : {"xyz", "xyzm"}) {
        const auto dimensional = retained(unary_union_cases::scalar, name, true);
        require(dimensional.second.zm == 2 && !copied_xy_result(dimensional.first, dimensional.second),
                "dimensional control must use expected axes");
        actual = dimensional.second;
        auto& point = actual.polygons.front().front()[1];
        point[2] = std::nextafter(point[2], point[2] + 1.0);
        require(!compare_reference(dimensional.second, actual, dimensional.second.srid,
                                   dimensional.first).empty(), "changed reference Z accepted");
    }
    const auto null = retained(unary_union_cases::scalar, "null", true);
    require(null.second.null && !compare_reference(null.second, ccw.second, null.second.srid,
                                                   null.first).empty(), "non-NULL result accepted for NULL");
    auto repeated_it = std::find_if(rows.begin(), rows.end(), [](const auto& row) {
        if (row.output.family != 3 || row.output.empty) return false;
        const auto& ring = row.output.polygons.front().front();
        for (size_t i = 1; i < ring.size(); ++i)
            if (bits(ring[i][0]) == bits(ring[i - 1][0]) &&
                bits(ring[i][1]) == bits(ring[i - 1][1])) return true;
        return false;
    });
    require(repeated_it != rows.end(), "no copied repeated-vertex case");
    const auto& repeated = *repeated_it;
    actual = repeated.output;
    auto& repeated_ring = actual.polygons.front().front();
    auto adjacent = std::adjacent_find(repeated_ring.begin(), repeated_ring.end(), [](const auto& a, const auto& b) {
        return bits(a[0]) == bits(b[0]) && bits(a[1]) == bits(b[1]);
    });
    repeated_ring.erase(adjacent);
    require(!compare_reference(repeated.output, actual, repeated.output.srid, repeated.input).empty(),
            "lost copied repeated vertex accepted");
    auto holed_it = std::find_if(rows.begin(), rows.end(), [](const auto& row) {
        return row.output.family == 3 && !row.output.polygons.empty() &&
               row.output.polygons.front().size() > 1;
    });
    require(holed_it != rows.end(), "no holed scalar case");
    const auto& holed = *holed_it;
    actual = holed.output;
    std::swap(actual.polygons.front()[0], actual.polygons.front()[1]);
    require(!compare_reference(holed.output, actual, holed.output.srid, holed_source.first).empty(),
            "shell and hole ownership swap accepted");
    actual = holed.output;
    auto& rotated = actual.polygons.front().front();
    std::rotate(rotated.begin(), rotated.begin() + 1, rotated.end() - 1);
    rotated.back() = rotated.front();
    require(compare_reference(holed.output, actual, holed.output.srid, holed_source.first).empty(),
            "permitted ring rotation refused");
    auto multi_it = std::find_if(rows.begin(), rows.end(), [](const auto& row) {
        return row.output.family == 6 && row.output.children.size() > 1 && !row.output.empty;
    });
    require(multi_it != rows.end(), "no multipart scalar case");
    const auto& multi = *multi_it;
    actual = multi.output;
    std::swap(actual.children[0], actual.children[1]);
    require(compare_reference(multi.output, actual, multi.output.srid, multi.input).empty(),
            "permitted part ordering refused");
    bool crossing = false;
    for (const auto& observation : originals) {
        const auto& source = observation.input;
        const auto& reference = observation.output;
        overlay_tolerance::Operands operands;
        operands.add(xy_polygons(source));
        actual = reference;
        auto nudge = [&](auto&& self, Geometry& geometry) -> bool {
            for (auto& polygon : geometry.polygons)
                for (auto& ring : polygon)
                    for (auto& point : ring)
                        if (!operands.is_vertex({point[0], point[1]})) {
                            point[0] = std::nextafter(point[0], point[0] + 1.0);
                            return true;
                        }
            for (auto& child : geometry.children)
                if (self(self, child)) return true;
            return false;
        };
        if (!nudge(nudge, actual)) continue;
        crossing = true;
        require(compare_reference(reference, actual, reference.srid, source).empty(),
                "permitted crossing rounding refused");
        break;
    }
    require(crossing, "no computed crossing in original retained corpus");
    require(bounded_expectation(Geometry{}, false) == Expectation::bypass,
            "deselection bypass");
    require(status_matches(Expectation::unsupported, CUGEO_GEOMETRY_CUDA_UNSUPPORTED) &&
            !status_matches(Expectation::unsupported, CUGEO_GEOMETRY_CUDA_SUCCESS) &&
            status_matches(Expectation::success, CUGEO_GEOMETRY_CUDA_SUCCESS), "bounded status distinction");
}

template <size_t N>
void inventory_controls(const std::string& path,
                        const std::array<unary_union_cases::Record, N>& expected, bool scalar) {
    auto changed = [&](const std::function<void(std::vector<std::string>&)>& mutate,
                       const std::string& reason, const std::string& guard) {
        require(refused([&] { read_cases(path, expected, scalar, mutate); }, reason) == guard,
                reason + ": wrong rejection guard");
    };
    changed([](auto& lines) { lines.resize(1); }, "missing all cases", "empty comparison domain");
    changed([](auto& lines) { lines.erase(lines.begin() + 1); }, "missing case", "missing retained case");
    changed([](auto& lines) { lines.push_back(lines[1]); }, "duplicate case", "duplicate case");
    changed([](auto& lines) {
        auto extra = lines[1];
        extra.replace(0, extra.find('\t'), "extra");
        lines.push_back(std::move(extra));
    }, "extra case", "extra case");
    changed([](auto& lines) { lines[1].clear(); }, "malformed record", "malformed or truncated fixture record");
    changed([](auto& lines) { lines[1].pop_back(); }, "truncated record",
            "retained record or identity differs");
    if (scalar) {
        for (size_t field : {size_t(5), size_t(15), size_t(16)}) {
            changed([&](auto& lines) {
                auto cells = split(lines[1], '\t');
                cells[field] = field == 5 ? "22023" : "altered";
                lines[1].clear();
                for (const auto& cell : cells) {
                    if (!lines[1].empty()) lines[1] += '\t';
                    lines[1] += cell;
                }
            }, "status/input/record digest", "retained record or identity differs");
        }
    }
    refused([&] { read_cases(path + ".missing", expected, scalar); },
            "missing input");
    char pattern[] = "/tmp/cugeo-unary-union-XXXXXX";
    const int fd = mkstemp(pattern);
    require(fd >= 0, "cannot create header-only fixture");
    close(fd);
    struct RemoveTemp {
        std::string path;
        ~RemoveTemp() { std::remove(path.c_str()); }
    } temp{pattern};
    std::ifstream input(path);
    std::string header;
    require(bool(std::getline(input, header)), "cannot read fixture header");
    {
        std::ofstream output(temp.path);
        output << header << '\n';
        require(bool(output), "cannot write header-only fixture");
    }
    refused([&] { read_cases(temp.path, std::array<unary_union_cases::Record, 0>{}, true); },
            "empty domain");
    require(read_cases(path, expected, scalar).size() == expected.size(),
            "restored inventory differs");
}

void supplement_controls(const std::string& path, const std::vector<Observation>& rows) {
    uint64_t answers = 0, errors = 0;
    for (const auto& observation : rows) {
        const bool error = observation.outcome == Outcome::reference_error;
        const auto* published = error ? nullptr : &observation.output;
        require(compare_observation(observation, observation.outcome, observation.sqlstate,
                                    published, observation.output.srid).empty(),
                "complete supplement positive outcome");
        const auto other = error ? Outcome::answer : Outcome::reference_error;
        require(!compare_observation(observation, other, error ? "00000" : "XX000",
                                    published, observation.output.srid).empty(),
                "wrong valid outcome accepted");
        auto expected = observation;
        expected.sqlstate = "22023";
        require(!compare_observation(expected, observation.outcome, observation.sqlstate,
                                    published, observation.output.srid).empty(),
                "wrong valid expected SQLSTATE accepted");
        require(!compare_observation(observation, observation.outcome, "22023",
                                    published, observation.output.srid).empty(),
                "wrong valid observed SQLSTATE accepted");
        if (error) {
            ++errors;
            require(observation.output.null, "reference error fixture has output geometry");
            require(!compare_observation(observation, observation.outcome, observation.sqlstate,
                                        &observation.output, 0).empty(),
                    "error published as a NULL answer");
        } else {
            ++answers;
            // A wrong answer: the geometry shifted by one unit, or for an EMPTY
            // answer the other EMPTY family.
            auto wrong = observation.output;
            auto shift = [&](auto&& self, Geometry& geometry) -> void {
                for (auto& polygon : geometry.polygons)
                    for (auto& ring : polygon)
                        for (auto& point : ring) point[0] += 1.0;
                for (auto& child : geometry.children) self(self, child);
            };
            if (wrong.empty) wrong.family = wrong.family == 3 ? 6 : 3;
            else shift(shift, wrong);
            require(wrong.members == observation.output.members &&
                    (wrong.family == observation.output.family) != wrong.empty,
                    "wrong valid geometry control setup");
            require(!compare_observation(observation, observation.outcome, observation.sqlstate,
                                        &wrong, wrong.srid).empty(),
                    "wrong valid observed geometry accepted");
            expected = observation;
            expected.output = wrong;
            require(!compare_observation(expected, observation.outcome, observation.sqlstate,
                                        published, observation.output.srid).empty(),
                    "wrong valid expected geometry accepted");
        }
        require(compare_observation(observation, observation.outcome, observation.sqlstate,
                                    published, observation.output.srid).empty(),
                "restored complete supplement outcome");
    }
    require(answers && errors && answers + errors == rows.size(), "empty supplement outcome domain");
    for (bool status : {false, true}) {
        auto expected = unary_union_cases::supplement;
        if (status) expected.front().sqlstate = "22023";
        else expected.front().outcome = expected.front().outcome == Outcome::answer
            ? Outcome::reference_error : Outcome::answer;
        require(refused([&] { read_cases(path, expected, true); }, "generated typed outcome") ==
                "generated answer/error outcome or SQLSTATE differs",
                "generated wrong status did not reach typed comparison");
    }
    require(read_cases(path, unary_union_cases::supplement, true).size() == rows.size(),
            "restored supplement typed models");
    std::cout << "supplement controls: " << answers << " geometry answers and " << errors
              << " typed reference errors; wrong values/statuses rejected and positives restored\n";
}

// A snap-order record's operand vertices may move within S / 1e12 and no
// further; the default comparison keeps them bit for bit.
void snap_order_controls(const std::vector<Observation>& supplement) {
    size_t marked = 0;
    for (const auto& observation : supplement) {
        if (!observation.snap_order) continue;
        ++marked;
        const auto& expected = observation.output;
        const auto& input = observation.input;
        require(expected.family == 3 && !expected.polygons.empty() && !copied_xy_result(input, expected),
                "snap-order control does not reach geometric comparison");
        const double s = [&] {
            overlay_tolerance::Operands operands;
            operands.add(xy_polygons(input));
            return operands.scale();
        }();
        auto actual = expected;
        auto& x = actual.polygons.front().front()[1][0];
        x += 0.5 * s / 1e12;
        require(!compare_reference(expected, actual, expected.srid, input).empty(),
                "moved operand vertex accepted");
        require(compare_reference(expected, actual, expected.srid, input, true).empty(),
                "snap-order vertex within S / 1e12 rejected");
        x += s / 1e12;
        require(!compare_reference(expected, actual, expected.srid, input, true).empty(),
                "snap-order vertex beyond S / 1e12 accepted");
    }
    require(marked == snap_order_divergences.size(), "snap-order divergences not marked");
}

void all_controls(const std::string& fixtures) {
    const auto corpus = read_corpus(fixtures);
    const auto& original = corpus.original;
    const auto& scalar = corpus.scalar;
    parser_controls();
    inventory_controls(fixtures + "/region-union-oracle.tsv", unary_union_cases::original, false);
    inventory_controls(fixtures + "/scalar-unary-union-oracle.tsv", unary_union_cases::scalar, true);
    inventory_controls(fixtures + "/scalar-unary-union-supplement.tsv", unary_union_cases::supplement, true);
    supplement_controls(fixtures + "/scalar-unary-union-supplement.tsv", corpus.supplement);
    model_controls(scalar.front().output, unary_union_cases::scalar.front().output);
    comparator_controls(scalar, original);
    snap_order_controls(corpus.supplement);
    for (const auto& observation : original) {
        const auto& input = observation.input;
        const auto& output = observation.output;
        require(compare_reference(output, output, output.srid, input).empty(),
                "original retained union comparison differs");
    }
    for (const auto& observation : scalar) {
        const auto& input = observation.input;
        const auto& output = observation.output;
        require(observation.outcome == Outcome::answer, "retained scalar answer disposition");
        require(compare_reference(output, output, output.srid, input).empty(),
                "retained scalar reference comparison differs");
        require(bounded_expectation(input, true) ==
                (input.null ? Expectation::bypass : input.zm ? Expectation::unsupported : Expectation::success),
                "bounded capability expectation differs");
    }
    std::cout << "checked " << original.size() << " original and " << scalar.size()
              << " scalar retained cases plus " << corpus.supplement.size()
              << " supplement cases with parser and comparator controls\n";
}
}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "fixture directory required");
        all_controls(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
