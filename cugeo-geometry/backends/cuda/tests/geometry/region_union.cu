// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Oracle answers: ST_UnaryUnion, ST_Buffer(g, 0), ST_Intersection and
// ST_Difference captured by tools/geometry_buffer_oracle.py.
// `--column <file>` times one buffer-oracle-format column and can write output digests.

#include "region_union_harness.hpp"
#include "tests/geometry/overlay_tolerance.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <tuple>
#include <utility>

namespace {

using namespace union_harness;

// Cases read per fixture; a sanitizer run passes a small limit and gets an
// evenly spaced sample.
size_t case_limit = SIZE_MAX;

std::vector<Row> fixture(const char* name) {
    auto rows = read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) + "/tests/geometry/fixtures/" + name);
    if (rows.size() <= case_limit) return rows;
    std::vector<Row> sample;
    for (size_t i = 0; i < case_limit; ++i) sample.push_back(rows[i * rows.size() / case_limit]);
    return sample;
}

struct Stats {
    int cases = 0, exact = 0, failed = 0;
    double worst_area = 0.0;
};

void report(const char* label, const Stats& s) {
    std::printf("%s: %d of %d exact, %d engine failures, worst area relative error %.3g\n", label,
                s.exact, s.cases, s.failed, s.worst_area);
}

// The sorted hole counts of the parts: which shell a hole belongs to
// changes them even where the area does not.
std::vector<size_t> hole_counts(const std::vector<Polygon>& polygons) {
    std::vector<size_t> out;
    for (const auto& polygon : polygons) out.push_back(polygon.size());
    std::sort(out.begin(), out.end());
    return out;
}

// One case: exact rings, else a description; area error tracked.
bool check_case(const std::string& name, const Outcome& got, const Geometry& expected,
                double expected_area, Stats& stats, bool strict) {
    ++stats.cases;
    if (got.result.failure != ru::kNone) {
        ++stats.failed;
        std::cerr << name << ": engine failure " << got.result.failure << " at row "
                  << got.result.failed_row << "\n";
        return false;
    }
    const auto& polygons = got.rows.at(0).second;
    const double area = polygons_area(polygons);
    const double scale = std::max(std::fabs(expected_area), 1e-300);
    const double area_error = std::fabs(area - expected_area) / scale;
    if (expected_area != 0.0 || area != 0.0)
        stats.worst_area = std::max(stats.worst_area, area_error);
    const auto diff = compare_polygons(polygons_of(expected), polygons);
    if (diff.empty()) {
        ++stats.exact;
        return true;
    }
    // Inexact cases are listed; only an area error or another polygon
    // structure (part count, holes per part) fails a non-strict case.
    std::cerr << name << ": " << diff << " area " << area << " vs " << expected_area << "\n";
    return !strict && area_error <= 1e-9 &&
           hole_counts(polygons_of(expected)) == hole_counts(polygons);
}

int union_oracle() {
    const auto cases = fixture("region-union-oracle.tsv");
    Stats vs_union, vs_buffer0;
    int failures = 0;
    for (const auto& c : cases) {
        const auto input = parse_wkb_hex(c.at("input_wkb"));
        const auto got = union_of_polygons(input.parts);
        const auto expected = parse_wkb_hex(c.at("union_wkb"));
        if (!check_case(c.at("name") + " (union)", got, expected, std::stod(c.at("union_area")),
                        vs_union, false))
            ++failures;
        const auto buffer0 = parse_wkb_hex(c.at("buffer0_wkb"));
        check_case(c.at("name") + " (buffer 0)", got, buffer0, polygons_area(buffer0.parts),
                   vs_buffer0, false);
    }
    report("union vs ST_UnaryUnion", vs_union);
    report("union vs ST_Buffer(g, 0)", vs_buffer0);
    return failures;
}

// Weighted overlays of a pair: A (+1) and B (+1) at threshold 2 is their
// intersection; A (+1) and B (-1) at threshold 1 their difference.
int overlay_oracle() {
    const auto cases = fixture("region-overlay-oracle.tsv");
    Stats intersection, difference;
    int failures = 0;
    for (const auto& c : cases) {
        const auto a = parse_wkb_hex(c.at("a_wkb"));
        const auto b = parse_wkb_hex(c.at("b_wkb"));
        std::vector<Polygon> pair = polygons_of(a);
        for (const auto& polygon : polygons_of(b)) pair.push_back(polygon);
        std::vector<int8_t> plus(pair.size(), 1), minus(pair.size(), 1);
        for (size_t k = polygons_of(a).size(); k < pair.size(); ++k) minus[k] = -1;
        const auto both = parse_wkb_hex(c.at("intersection_wkb"));
        if (!check_case(c.at("name") + " (intersection)", union_of_polygons(pair, plus, 2), both,
                        polygons_area(polygons_of(both)), intersection, false))
            ++failures;
        const auto rest = parse_wkb_hex(c.at("difference_wkb"));
        if (!check_case(c.at("name") + " (difference)", union_of_polygons(pair, minus, 1), rest,
                        polygons_area(polygons_of(rest)), difference, false))
            ++failures;
    }
    report("overlay vs ST_Intersection", intersection);
    report("overlay vs ST_Difference", difference);
    return failures;
}

std::vector<Ring> rings_of(const std::vector<Polygon>& polygons) {
    std::vector<Ring> rings;
    for (const auto& polygon : polygons) rings.insert(rings.end(), polygon.begin(), polygon.end());
    return rings;
}

// A buffer row's polygons against the reference by the BUFFER tolerance
// (buffer_fixture.hpp): polygons matched order-free with as many holes, their
// rings with the same vertex counts and directions following each other
// within tau in order, the area within tau times the perimeter; a
// resolution-limited row without the vertex counts. "" when they match, else a
// description; *seen grows to the largest boundary distance.
std::string buffer_row_diff(const Row& c, const std::vector<Polygon>& polygons, double* seen) {
    const auto input = parse_wkb_hex(c.at("input_wkb"));
    const double distance = std::stod(c.at("distance"));
    const auto expected = polygons_of(parse_wkb_hex(c.at("output_wkb")));
    const double tau = buffer_tolerance(input, distance);
    std::string diff = compare_polygons_within(expected, polygons, tau,
                                               !resolution_limited(input, distance), seen);
    const double area = polygons_area(polygons), want = polygons_area(expected);
    if (diff.empty() && !(std::fabs(area - want) <= area_bound(expected, polygons, tau)))
        diff = "area " + std::to_string(area) + " vs " + std::to_string(want);
    return diff;
}

struct BufferStats {
    int rows = 0, exact = 0, within = 0, limited = 0, failures = 0;
    double worst = 0.0, worst_area = 0.0;  // boundary distance over tau; relative area error

    bool check(const std::string& name, const Row& c, const Outcome& got) {
        ++rows;
        if (got.result.failure != ru::kNone) {
            ++failures;
            std::cerr << name << ": engine failure " << got.result.failure << " at row "
                      << got.result.failed_row << "\n";
            return false;
        }
        const auto input = parse_wkb_hex(c.at("input_wkb"));
        const double distance = std::stod(c.at("distance"));
        const auto expected = polygons_of(parse_wkb_hex(c.at("output_wkb")));
        const auto& polygons = got.rows.at(0).second;
        const double tau = buffer_tolerance(input, distance);
        const bool limited_row = resolution_limited(input, distance);
        double seen = 0.0;
        const std::string diff = buffer_row_diff(c, polygons, &seen);
        const double area = polygons_area(polygons), want = polygons_area(expected);
        if (want != 0.0) worst_area = std::fmax(worst_area, std::fabs(area - want) / std::fabs(want));
        if (!diff.empty()) {
            ++failures;
            std::cerr << name << ": " << diff << "\n";
            return false;
        }
        worst = std::fmax(worst, seen / tau);
        if (limited_row) {
            ++limited;
            std::printf("resolution-limited %s\n", name.c_str());
        } else if (same_ring_sets(rings_of(expected), rings_of(polygons))) {
            ++exact;
        } else {
            ++within;
        }
        return true;
    }

    void report(const char* label) const {
        std::printf("%s: %d rows: %d equal, %d within tau (largest boundary distance %.3g tau), "
                    "%d resolution-limited, %d failures; worst area relative error %.3g\n",
                    label, rows, exact, within, worst, limited, failures, worst_area);
    }
};

int buffer_oracle() {
    BufferStats stats;
    for (const char* file : {"buffer-oracle.tsv", "buffer-max-quad-oracle.tsv"})
        for (const auto& c : fixture(file)) {
            HostColumn host;
            host.add(parse_wkb_hex(c.at("input_wkb")));
            DeviceColumn column(host);
            const buffer::Params params{std::stod(c.at("distance")),
                                        std::stoi(c.at("quad_segs"))};
            stats.check(c.at("name"), c, buffer_of(column, params));
        }
    stats.report("buffer vs ST_Buffer");
    return stats.failures;
}

// Corrupted copies of stored reference outputs against buffer_row_diff, each
// accepted or refused as the BUFFER tolerance says: `point` (a Point at
// distance 1, its vertex counts exact) and `utm-tiny-out` (a square at UTM
// magnitude buffered by 1e-6, resolution-limited, its counts free); then a
// square whose ring crosses itself with every vertex on the square's boundary
// and its direction kept; then rings within tau of valid ones that collapse,
// cross or touch themselves, cross another ring or share a segment with it,
// touch the rings of their polygon in a cycle, or put a hole outside its
// shell or inside another hole (refused), or that touch another ring of
// their polygon once, touch another polygon at points, or repeat a vertex
// (accepted), against compare_polygons_within.
int comparison_controls() {
    using Change = std::function<Ring(Ring)>;
    const auto swapped = [](Ring v) {
        std::swap(v[1], v[2]);
        return v;
    };
    const auto moved = [](double delta) -> Change {
        return [delta](Ring v) {
            const P a = v.back(), p = v[0], b = v[1];
            const double length = std::hypot(b.x - a.x, b.y - a.y);
            v[0] = {p.x - (b.y - a.y) / length * delta, p.y + (b.x - a.x) / length * delta};
            return v;
        };
    };
    const auto closing_midpoint = [](double off) -> Change {
        return [off](Ring v) {
            const P a = v.back(), b = v[0];
            v.push_back({(a.x + b.x) / 2 + off, (a.y + b.y) / 2 + off});
            return v;
        };
    };
    // The midpoint of the longest edge, then a vertex `back` behind it along
    // that edge and `aside` to its left, the ring staying simple.
    const auto behind = [](double back, double aside) -> Change {
        return [back, aside](Ring v) {
            const auto edge = [&](size_t i) {
                const P a = v[(i + v.size() - 1) % v.size()], b = v[i];
                return std::hypot(b.x - a.x, b.y - a.y);
            };
            size_t k = 0;
            for (size_t i = 1; i < v.size(); ++i)
                if (edge(i) > edge(k)) k = i;
            const P a = v[(k + v.size() - 1) % v.size()], b = v[k];
            const double ux = (b.x - a.x) / edge(k), uy = (b.y - a.y) / edge(k);
            const P mid{(a.x + b.x) / 2, (a.y + b.y) / 2};
            v.insert(v.begin() + k,
                     {mid, {mid.x - ux * back - uy * aside, mid.y - uy * back + ux * aside}});
            return v;
        };
    };
    int failures = 0;
    std::map<std::string, Row> rows;
    for (const auto& c : read_tsv(std::string(CUGEO_GEOMETRY_CUDA_SOURCE_DIR) +
                                  "/tests/geometry/fixtures/buffer-oracle.tsv"))
        rows[c.at("name")] = c;
    for (const auto& [name, limited] : {std::pair{"point", false}, {"utm-tiny-out", true}}) {
        const Row& c = rows.at(name);
        const auto input = parse_wkb_hex(c.at("input_wkb"));
        const double distance = std::stod(c.at("distance"));
        const double tau = buffer_tolerance(input, distance);
        if (resolution_limited(input, distance) != limited) {
            ++failures;
            std::cerr << name << ": not of its row class\n";
        }
        const std::vector<std::tuple<const char*, Change, bool>> controls = {
            {"same", [](Ring v) { return v; }, true},
            {"another start", [](Ring v) { std::rotate(v.begin(), v.begin() + 5, v.end()); return v; },
             true},
            {"a vertex moved off the boundary by tau / 2", moved(tau / 2), true},
            {"a vertex moved off the boundary by 2 tau", moved(2 * tau), false},
            {"reversed", [](Ring v) { std::reverse(v.begin(), v.end()); return v; }, false},
            {"two vertices swapped, the ring crossing itself", swapped, false},
            {"a vertex on the closing edge", closing_midpoint(0.0), limited},
            {"a vertex 4 tau off the closing edge", closing_midpoint(4 * tau), false},
            {"a vertex tau / 2 back along the ring", behind(tau / 2, tau / 2), limited},
            {"a vertex 4 tau back along the ring", behind(4 * tau, tau / 2), false},
        };
        for (const auto& [label, change, accepted] : controls) {
            auto polygons = polygons_of(parse_wkb_hex(c.at("output_wkb")));
            Ring& shell = polygons.at(0).at(0);
            shell.pop_back();
            shell = change(shell);
            shell.push_back(shell.front());
            const std::string diff = buffer_row_diff(c, polygons, nullptr);
            if (diff.empty() != accepted) {
                ++failures;
                std::cerr << name << ", " << label << ": " << (accepted ? "refused: " : "accepted")
                          << diff << "\n";
            }
        }
    }
    const Ring square{{0, 0}, {2, 0}, {4, 0}, {4, 2}, {4, 4}, {2, 4}, {0, 4}, {0, 2}, {0, 0}};
    const Ring crossed{{0, 0}, {4, 2}, {4, 0}, {2, 0}, {4, 4}, {2, 4}, {0, 4}, {0, 2}, {0, 0}};
    const double tau = 0x1p-46 * 3.0;  // a square (1, 1, 3, 3) buffered by 1
    const std::vector<Polygon> want{Polygon{square}}, got{Polygon{crossed}};
    if (!(ring_area(crossed) > 0.0) || !compare_polygons_within(want, want, tau, true).empty() ||
        compare_polygons_within(want, got, tau, true).empty()) {
        ++failures;
        std::cerr << "a crossed square not refused against its square\n";
    }
    // d = 0 and S = 4, so tau = 2^-44: vertices h = 2^-48 apart lie within tau
    // of each other's position, and a swap steps back less than 2 tau. Each
    // tangled ring keeps the expected direction and vertex count.
    const double h = 0x1p-48, at4 = 0x1p-46 * 4.0;
    const auto sign = [](P o, P a, P b) {
        return exact_dyadic::cross(o.x, o.y, a.x, a.y, b.x, b.y).sign;
    };
    const auto cross = [&](P a, P b, P c, P d) {
        return sign(a, b, c) * sign(a, b, d) < 0 && sign(c, d, a) * sign(c, d, b) < 0;
    };
    const Ring shell{{0, 0}, {2, h}, {2 + h, h}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
    const Ring simple{{0, 0}, {2, 2 * h}, {2 + h, h}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
    const Ring swapped_shell{{0, 0}, {2 + h, h}, {2, h}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
    const Ring notch{{0, 0}, {0, 4}, {4, 4}, {4, 3}, {h, 2}, {4, 1}, {4, 0}, {0, 0}};
    const Ring touching{{0, 0}, {0, 4}, {4, 4}, {4, 3}, {0, 2}, {4, 1}, {4, 0}, {0, 0}};
    const Ring box{{0, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
    const Ring hole{{1, 1}, {2, h}, {3, 1}, {1, 1}}, through{{1, 1}, {2, -h}, {3, 1}, {1, 1}};
    if (!cross(swapped_shell[0], swapped_shell[1], swapped_shell[2], swapped_shell[3]) ||
        sign(notch[0], notch[1], touching[4]) != 0 || !cross(through[0], through[1], box[0], box[1])) {
        ++failures;
        std::cerr << "a tangled control does not cross or touch\n";
    }
    const std::vector<std::tuple<const char*, Polygon, Polygon, bool>> tangles = {
        {"same", {shell}, {shell}, true},
        {"a vertex moved by h, the ring still simple", {shell}, {simple}, true},
        {"two vertices swapped, the ring crossing itself", {shell}, {swapped_shell}, false},
        {"the notch tip moved by h away from its edge", {notch},
         {Ring{{0, 0}, {0, 4}, {4, 4}, {4, 3}, {2 * h, 2}, {4, 1}, {4, 0}, {0, 0}}}, true},
        {"the notch tip moved by h onto an edge, the ring touching itself", {notch}, {touching},
         false},
        {"a hole vertex moved by h, inside the shell", {box, hole},
         {box, Ring{{1, 1}, {2, 2 * h}, {3, 1}, {1, 1}}}, true},
        {"a hole vertex moved by 2 h, across the shell", {box, hole}, {box, through}, false},
    };
    for (const auto& [label, expected, actual, accepted] : tangles) {
        const std::string diff = compare_polygons_within({expected}, {actual}, at4, true);
        if (diff.empty() != accepted) {
            ++failures;
            std::cerr << label << ": " << (accepted ? "refused: " : "accepted") << diff << "\n";
        }
    }
    // Rings that meet at vertices, d = 0 and S = 4 as above. The tent's bottom
    // turns at (2 - h, 0) and (2 + h, 0), left as given and right reversed;
    // the box's runs straight there.
    const Ring tent{{0, -1}, {2 - h, 0}, {2 + h, 0}, {4, -1}, {4, 4}, {0, 4}, {0, -1}};
    const Ring tent_reversed(tent.rbegin(), tent.rend());
    const Ring inside{{1, 1}, {2 - h, 2 * h}, {2, h}, {2 + h, 2 * h}, {3, 1}, {1, 1}};
    const Ring dip{{1, 1}, {2 - h, 0}, {2, -h}, {2 + h, 0}, {3, 1}, {1, 1}};
    const Ring near_edge{{1, 1}, {2 - h, h}, {2 + h, h}, {3, 1}, {1, 1}};
    const Ring on_edge{{1, 1}, {2 - h, 0}, {2 + h, 0}, {3, 1}, {1, 1}};
    const Ring tongue{{0, 0}, {0, 4},        {4, 4}, {4, 3}, {2 * h, 2 + h},
                      {h, 2}, {2 * h, 2 - h}, {4, 1}, {4, 0}, {0, 0}};
    const Ring tongue_through{{0, 0},  {0, 4},     {4, 4}, {4, 3}, {0, 2 + h},
                              {-h, 2}, {0, 2 - h}, {4, 1}, {4, 0}, {0, 0}};
    const Ring on_middle{{1, 1}, {2, 0}, {3, 1}, {1, 1}};
    const Ring above_turn{{1, 1}, {2 - h, h}, {3, 1}, {1, 1}};
    const Ring on_turn{{1, 1}, {2 - h, 0}, {3, 1}, {1, 1}};
    const Ring corner{{0, 0}, {2, 0}, {2, 2}, {0, 2}, {0, 0}};
    const Ring apart{{2 + h, 2 + h}, {4, 2 + h}, {4, 4}, {2 + h, 4}, {2 + h, 2 + h}};
    const Ring at_corner{{2, 2}, {4, 2}, {4, 4}, {2, 4}, {2, 2}};
    const Ring wedge{{2, 2}, {1, 3}, {1, 1}, {2, 2}};
    const Ring wedge_apart{{2 + h, 2}, {3, 0}, {4, 1}, {2 + h, 2}};
    const Ring wedge_at{{2, 2}, {3, 0}, {4, 1}, {2, 2}};
    const Ring repeated{{0, 0}, {4, 0}, {4, 0}, {4, 4}, {0, 4}, {0, 0}};
    const Ring repeated_moved{{0, 0}, {4, 0}, {4, 0}, {4, 4}, {h, 4}, {0, 0}};
    const auto shifted = [](Ring v, double dx, double dy) {
        for (auto& p : v) p = {p.x + dx, p.y + dy};
        return v;
    };
    const Ring diamond{{2, 4 - h}, {h, 2}, {2, h}, {4 - h, 2}, {2, 4 - h}};
    const Ring diamond_at4{{2, 4}, {0, 2}, {2, 0}, {4, 2}, {2, 4}};
    const Ring diamond_at1{{0, 2}, {2, h}, {4 - h, 2}, {2, 4 - h}, {0, 2}};
    const Ring tiny{{2 - h, h}, {2 + h, h}, {2, 2 * h}, {2 - h, h}};
    const Ring frame{{1, 1}, {3, 1}, {3, 3}, {1, 3}, {1, 1}};
    const Ring hook{{2, 0}, {4, -1}, {4, 3}, {2, 2}, {3, 1}, {2, 0}};
    const Ring hook_apart{{2 + h, 0}, {4, -1}, {4, 3}, {2 + h, 2}, {3, 1}, {2 + h, 0}};
    const Polygon corner_holed{corner, Ring{{2, 0}, {1, 0.5}, {1.5, 1}, {2, 0}},
                               Ring{{2, 2}, {1.5, 1.25}, {1, 1.5}, {2, 2}}};
    const Polygon hook_holed{hook, Ring{{2, 0}, {3, -0.25}, {3, 0.5}, {2, 0}},
                             Ring{{2, 2}, {3, 1.5}, {3, 2.25}, {2, 2}}};
    Polygon corner_holed_moved = corner_holed;
    corner_holed_moved[0].front() = corner_holed_moved[0].back() = {h, 0};
    const Ring box_reversed(box.rbegin(), box.rend());
    using Polygons = std::vector<Polygon>;
    const std::vector<std::tuple<const char*, Polygons, Polygons, bool>> contacts = {
        {"a hole crossing the shell through vertices inside its edge", {{box, inside}},
         {{box, dip}}, false},
        {"a hole crossing the shell through vertices where it turns left", {{tent, inside}},
         {{tent, dip}}, false},
        {"a hole crossing the shell through vertices where it turns right",
         {{tent_reversed, inside}}, {{tent_reversed, dip}}, false},
        {"a hole sharing a segment of the shell", {{box, near_edge}}, {{box, on_edge}}, false},
        {"a ring crossing itself through its own vertices", {{tongue}}, {{tongue_through}}, false},
        {"a hole of three vertices on a line", {{box, Ring{{1, 1}, {2, 1 + h}, {3, 1}, {1, 1}}}},
         {{box, Ring{{1, 1}, {2, 1}, {3, 1}, {1, 1}}}}, false},
        {"a hole collapsed to a point", {{box, Ring{{2, 2}, {2, 2 + h}, {2 + h, 2}, {2, 2}}}},
         {{box, Ring{{2, 2}, {2, 2}, {2, 2}, {2, 2}}}}, false},
        {"a hole touching the shell inside its edge", {{box, hole}}, {{box, on_middle}}, true},
        {"a hole touching the shell at a vertex where it turns left", {{tent, above_turn}},
         {{tent, on_turn}}, true},
        {"a hole touching the shell at a vertex where it turns right",
         {{tent_reversed, above_turn}}, {{tent_reversed, on_turn}}, true},
        {"two polygons touching at a corner", {{corner}, {apart}}, {{corner}, {at_corner}}, true},
        {"two polygons touching where each turns", {{wedge}, {wedge_apart}}, {{wedge}, {wedge_at}},
         true},
        {"a shell with a repeated vertex", {{repeated}}, {{repeated_moved}}, true},
        {"two polygons crossing through vertices",
         {{box}, {Ring{{1, -1}, {2 - h, -2 * h}, {2, -h}, {2 + h, -2 * h}, {3, -1}, {1, -1}}}},
         {{box}, {Ring{{1, -1}, {2 - h, 0}, {2, h}, {2 + h, 0}, {3, -1}, {1, -1}}}}, false},
        {"two polygons sharing a segment",
         {{box_reversed}, {Ring{{1, -1}, {2 - h, -h}, {2 + h, -h}, {3, -1}, {1, -1}}}},
         {{box_reversed}, {Ring{{1, -1}, {2 - h, 0}, {2 + h, 0}, {3, -1}, {1, -1}}}}, false},
        {"a hole touching its shell at four points", {{box, diamond}}, {{box, diamond_at4}}, false},
        {"a hole touching its shell at one point", {{box, diamond}}, {{box, diamond_at1}}, true},
        {"two holes and the shell touching in a cycle",
         {{box, Ring{{2, h}, {3, 1}, {2, 2 - h}, {2, h}},
           Ring{{2, 2 + h}, {1, 3}, {2, 4 - h}, {2, 2 + h}}}},
         {{box, Ring{{2, 0}, {3, 1}, {2, 2}, {2, 0}}, Ring{{2, 2}, {1, 3}, {2, 4}, {2, 2}}}},
         false},
        {"a hole moved outside its shell", {{box, tiny}}, {{box, shifted(tiny, 0, -3 * h)}}, false},
        {"a hole moved inside another hole", {{box, frame, shifted(tiny, 0, 1 - 3 * h)}},
         {{box, frame, shifted(tiny, 0, 1)}}, false},
        {"two polygons touching at two points", {{corner}, {hook_apart}}, {{corner}, {hook}}, true},
        {"two polygons whose holes touch their shells where the polygons touch",
         {corner_holed, hook_holed}, {corner_holed_moved, hook_holed}, true},
    };
    for (const auto& [label, expected, actual, accepted] : contacts) {
        const std::string diff = compare_polygons_within(expected, actual, at4, true);
        if (diff.empty() != accepted) {
            ++failures;
            std::cerr << label << ": " << (accepted ? "refused: " : "accepted") << diff << "\n";
        }
    }
    std::printf("buffer comparison controls: %d failures\n", failures);
    return failures;
}

// Rows with a NaN or infinite ordinate, each refused by the reference: the
// passes and the union must finish on them. The engine refuses only the
// rows its union cannot node; refusing the rest is the provider's (Points
// only), a known gap reported here.
int nonfinite_oracle() {
    const auto cases = fixture("buffer-nonfinite-oracle.tsv");
    int failures = cases.empty() ? 1 : 0, refused = 0, buffered = 0;
    for (const auto& c : cases) {
        if (c.at("state") == "00000") {
            ++failures;
            std::cerr << c.at("name") << ": the fixture holds no refusal\n";
        }
        HostColumn host;
        host.add(parse_wkb_hex(c.at("input_wkb")));
        DeviceColumn column(host);
        const buffer::Params params{std::stod(c.at("distance")), std::stoi(c.at("quad_segs"))};
        (buffer_of(column, params).result.failure != ru::kNone ? refused : buffered) += 1;
    }
    std::printf("buffer non-finite rows: %zu refused by the reference; the engine refuses %d, "
                "buffers %d (known gap: the provider refuses Points only)\n",
                cases.size(), refused, buffered);
    return failures;
}

// The buffer snap oracle's rows, by the engine's outcome, against the
// independent model's area of each row's buffer (tools/buffer_area_model.py:
// the exact union of its pieces, built from the input moved to the origin).
// A "refused" row's floating noding fails with kNodingMismatch and, run
// again by the snap-rounding noder (Options::renode), is answered within
// the retry's area bound (overlay_tolerance::snapped_area_bound) of the
// model's pieces' boundary length, which bounds the buffer's; a "floating"
// row is buffered in floating point within 1e-4 of the model's area. The
// SQL oracle's own areas there and moved to the origin are printed: at
// 1e9 its snap-rounded ones are reference divergences.
int snap_oracle() {
    const auto cases = fixture("buffer-snap-oracle.tsv");
    int failures = 0, refused = 0, floating = 0;
    for (const auto& c : cases) {
        HostColumn host;
        host.add(parse_wkb_hex(c.at("input_wkb")));
        DeviceColumn column(host);
        const buffer::Params params{std::stod(c.at("distance")), 8};
        const auto got = buffer_of(column, params);
        const double model = std::stod(c.at("model_area"));
        const auto relative = [&](const char* field) {
            return std::fabs(std::stod(c.at(field)) - model) / model;
        };
        if (c.at("expect") == "refused") {
            if (got.result.failure != ru::kNodingMismatch) {
                ++failures;
                std::cerr << c.at("name") << ": floating attempt failure " << got.result.failure
                          << ", not a noding mismatch\n";
                continue;
            }
            ++refused;
            ru::Options again;
            again.renode = ru::Renode::kSnapRounding;
            const auto snapped = buffer_of(column, params, again);
            const double area = snapped.result.failure == ru::kNone
                                    ? polygons_area(snapped.rows.at(0).second)
                                    : std::nan("");
            double magnitude = 0.0;
            for (const auto& part : parse_wkb_hex(c.at("input_wkb")).parts)
                for (const auto& ring : part)
                    for (const auto& p : ring)
                        magnitude = std::max({magnitude, std::fabs(p.x), std::fabs(p.y)});
            // The offset curves lie within the distance of the input.
            const double bound = overlay_tolerance::snapped_area_bound(
                magnitude + params.distance, std::stod(c.at("model_boundary")));
            const double error = std::fabs(area - model);
            if (snapped.result.renoded != 1 || !(error <= bound)) {
                ++failures;
                std::cerr << c.at("name") << ": snap-rounded area " << area << " vs model "
                          << model << " beyond " << bound << "\n";
            }
            std::printf("  %s: snap-rounded, area error %.3g (bound %.3g), relative %.3g; "
                        "PostGIS %.3g, at the origin %.3g\n",
                        c.at("name").c_str(), error, bound, error / model,
                        relative("postgis_area"), relative("reference_area"));
            continue;
        }
        if (got.result.failure != ru::kNone) {
            ++failures;
            std::cerr << c.at("name") << ": engine failure " << got.result.failure << "\n";
            continue;
        }
        const double area = polygons_area(got.rows.at(0).second);
        const double error = std::fabs(area - model) / model;
        if (!(error <= 1e-4)) {
            ++failures;
            std::cerr << c.at("name") << ": area " << area << " vs model " << model << "\n";
        } else {
            ++floating;
        }
        std::printf("  %s: area relative error %.3g; PostGIS %.3g, at the origin %.3g\n",
                    c.at("name").c_str(), error, relative("postgis_area"),
                    relative("reference_area"));
    }
    std::printf("snap oracle rows: %d refused and snap-rounded, %d buffered in floating point, "
                "%d failures\n",
                refused, floating, failures);
    return failures;
}

// Two fragments of one parcel whose boundaries interleave within 3.5e-14
// (geometry-overlay-oracle.tsv, near-collinear-fragments). Their floating
// noding rounds a crossing onto a point from which two noded edges cross;
// under each depth strategy that row fails the floating attempt with
// kNodingMismatch at check 1 (contracts/region-union.md, "Noder"), and the
// snap-rounding retry answers one polygon within the retry's area bound
// (overlay_tolerance::snapped_area_bound over the rings' boundary length,
// which bounds the union's) of the exact union's area,
// 0.12058926500290043 (an exact rational model:
// each ring split at every exact contact). The same rings node planar in
// rows of their own and as two copies of A, and answer on the floating
// attempt with A and B unchanged.
int crossing_noding() {
    const Polygon a = polygons_of(parse_wkb_hex(
        "01030000000100000007000000908b9fb1b4298640313000ba652f79404b1f37f7cd2a8640ca6e49ca962d"
        "79404c48415aea2b86405c90f883332b79400000000000288640ef6aad08052a79400000000000288640000"
        "00000003079408562b73e2c2986400000000000307940908b9fb1b4298640313000ba652f7940")).at(0);
    const Polygon b = polygons_of(parse_wkb_hex(
        "01030000000100000007000000c3537db83f2a86406689d489c82e794043ab37ff1e2b86401d61249ee82c"
        "7940e4b4998cf12a8640c8a1076fe82a79400000000000288640ef6aad08052a79400000000000288640000"
        "00000003079408562b73e2c2986400000000000307940c3537db83f2a86406689d489c82e7940")).at(0);
    const double exact_area = 0.12058926500290043;
    overlay_tolerance::Operands operands;
    operands.add(std::vector<Polygon>{a, b});
    const std::vector<std::vector<Polygon>> crossing{{a, b}};
    const std::vector<std::vector<Polygon>> planar{{a}, {b}, {a, a}};
    const std::vector<std::vector<Polygon>> planar_expected{{a}, {b}, {a}};
    int failures = 0;
    const auto fail = [&](const char* strategy, const std::string& what) {
        ++failures;
        std::cerr << "crossing noding (" << strategy << "): " << what << "\n";
    };
    const std::tuple<const char*, ru::DepthStrategy, uint64_t> strategies[] = {
        {"block rays", ru::DepthStrategy::kPropagate, 256},
        {"propagated", ru::DepthStrategy::kPropagate, 0},
        {"tree rays", ru::DepthStrategy::kTreeRays, 0}};
    for (const auto& [strategy, depth, ray_row_points] : strategies) {
        ru::Options options;
        options.depth = depth;
        options.ray_row_points = ray_row_points;
        const auto floating = rows_under(crossing, {}, at_least(1), options);
        if (floating.result.failure != ru::kNodingMismatch || floating.result.failed_stage != 1)
            fail(strategy, "floating attempt: failure " + std::to_string(floating.result.failure) +
                               " at check " + std::to_string(floating.result.failed_stage));
        const auto control = rows_under(planar, {}, at_least(1), options);
        if (control.result.failure != ru::kNone) {
            fail(strategy, "planar rows: failure " + std::to_string(control.result.failure));
        } else {
            for (size_t row = 0; row < planar.size(); ++row) {
                const auto diff = compare_polygons(planar_expected[row], control.rows.at(row).second);
                if (!diff.empty()) fail(strategy, "planar row " + std::to_string(row) + ": " + diff);
            }
        }
        options.renode = ru::Renode::kSnapRounding;
        const auto retried = rows_under(crossing, {}, at_least(1), options);
        if (retried.result.failure != ru::kNone || retried.result.renoded != 1) {
            fail(strategy, "retry: failure " + std::to_string(retried.result.failure) +
                               ", renoded " + std::to_string(retried.result.renoded));
            continue;
        }
        const auto& polygons = retried.rows.at(0).second;
        const double error = std::fabs(polygons_area(polygons) - exact_area);
        const double bound = overlay_tolerance::snapped_area_bound(
            operands.scale(), overlay_tolerance::boundary_length({a, b}));
        if (polygons.size() != 1 || polygons[0].size() != 1 || !(error <= bound))
            fail(strategy, std::to_string(polygons.size()) + " polygons, area error " +
                               std::to_string(error) + " beyond " + std::to_string(bound));
        std::printf("crossing noding (%s): retried, area error %.3g (bound %.3g)\n", strategy,
                    error, bound);
    }
    return failures;
}

// A many-row column (with a NULL row) equals its one-row runs.
int batch(double distance) {
    const auto cases = fixture("buffer-oracle.tsv");
    HostColumn host;
    std::vector<Geometry> inputs;
    for (const auto& c : cases) {
        inputs.push_back(parse_wkb_hex(c.at("input_wkb")));
        host.add(inputs.back());
        if (inputs.size() == 5) host.add_null();
    }
    DeviceColumn column(host);
    const buffer::Params params{distance, 8};
    const auto all = buffer_of(column, params);
    if (all.result.failure != ru::kNone) {
        std::cerr << "batch: engine failure " << all.result.failure << " at row "
                  << all.result.failed_row << "\n";
        return 1;
    }
    int failures = 0;
    uint32_t families = 0;  // a NULL row counts as the EMPTY Polygon it would be
    for (const auto& r : all.rows) families |= r.second.size() > 1 ? 1u << 5 : 1u << 2;
    if (all.result.family_mask != families) {
        ++failures;
        std::cerr << "batch: family mask " << all.result.family_mask << " vs " << families << "\n";
    }
    uint64_t row = 0;
    for (size_t i = 0; i < inputs.size(); ++i, ++row) {
        if (i == 5) {
            if (all.rows[row].first != 0 || !all.rows[row].second.empty()) ++failures;
            ++row;
        }
        HostColumn one;
        one.add(inputs[i]);
        DeviceColumn single(one);
        const auto alone = buffer_of(single, params);
        if (alone.result.failure != ru::kNone) continue;
        const auto diff = compare_polygons(alone.rows[0].second, all.rows[row].second);
        if (!diff.empty() || alone.rows[0].first != all.rows[row].first) {
            ++failures;
            std::cerr << "batch row " << row << " (" << cases[i].at("name") << "): " << diff
                      << "\n";
        }
    }
    return failures;
}

struct ColumnOptions {
    int reps = 1;
    bool check = true;
    bool list_failing = false;
    std::string dump;
    ru::Options engine;
};

// Every case of a buffer-oracle-format file as one many-row column, buffered
// in one run (each row at its own case's parameters is not supported: the
// first case's distance and quad_segs apply to all). After a warm-up run it
// times `reps` runs (curves, then union; host reads included) and, unless
// told not to, compares each row with its ST_Buffer. `--dump` writes the
// failure word and a digest of every row's exact output bits, the input of
// an old-versus-new engine differential. `--list-failing` first lists the
// rows the floating noder refuses (a run dropping them) with their
// RowStatus.
int column_oracle(const std::string& path, const ColumnOptions& options) {
    const auto cases = read_tsv(path);
    if (cases.empty()) return 1;
    HostColumn host;
    for (const auto& c : cases) host.add(parse_wkb_hex(c.at("input_wkb")));
    DeviceColumn column(host);
    const buffer::Params params{std::stod(cases[0].at("distance")),
                                std::stoi(cases[0].at("quad_segs"))};
    if (options.list_failing) {
        const DeviceCurves made(region_source_of(column), params);
        const auto& c = made.curves;
        ru::Options drop = options.engine;
        drop.renode = ru::Renode::kNone;
        drop.on_failure = ru::OnFailure::kDropRows;
        const auto statuses =
            union_under(c.xy, c.points, c.curve_points, c.curves, c.row_curves, column.rows,
                        c.states, nullptr, at_least(1), drop, false, true)
                .statuses;
        for (size_t i = 0; i < statuses.size(); ++i)
            if (statuses[i] != ru::kRowOk)
                std::printf("failing row %zu (%s): status 0x%x\n", i, cases[i].at("name").c_str(),
                            statuses[i]);
    }
    buffer_of(column, params, options.engine);  // warm-up
    Outcome all;
    std::vector<double> curve_ms, union_ms, total_ms;
    for (int rep = 0; rep < options.reps; ++rep) {
        const auto start = std::chrono::steady_clock::now();
        const DeviceCurves made(region_source_of(column), params);
        const auto& curves = made.curves;
        checked(cudaDeviceSynchronize(), "curves");
        const auto middle = std::chrono::steady_clock::now();
        all = union_of(curves.xy, curves.points, curves.curve_points, curves.curves,
                       curves.row_curves, column.rows, curves.states, nullptr, 1, options.engine);
        const auto stop = std::chrono::steady_clock::now();
        curve_ms.push_back(std::chrono::duration<double, std::milli>(middle - start).count());
        union_ms.push_back(std::chrono::duration<double, std::milli>(stop - middle).count());
        total_ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
        std::printf("rep %d: %.3f ms (curves %.3f, union %.3f; %llu curve points)\n", rep,
                    total_ms.back(), curve_ms.back(), union_ms.back(),
                    static_cast<unsigned long long>(curves.points));
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const auto& depth = all.result.depth;
    std::printf("depths: %llu edges propagated, %llu rays through segment trees (%llu edges "
                "touching another improperly), %llu rows of block rays\n",
                static_cast<unsigned long long>(depth.propagated),
                static_cast<unsigned long long>(depth.rays),
                static_cast<unsigned long long>(depth.improper),
                static_cast<unsigned long long>(depth.block_rows));
    std::printf("column of %zu rows: median %.3f ms (curves %.3f, union %.3f), min %.3f, max %.3f"
                ", %llu rows run again\n",
                cases.size(), median(total_ms), median(curve_ms), median(union_ms),
                *std::min_element(total_ms.begin(), total_ms.end()),
                *std::max_element(total_ms.begin(), total_ms.end()),
                static_cast<unsigned long long>(all.result.renoded));
    if (!options.dump.empty()) {
        std::ofstream out(options.dump);
        out << "failure\t" << all.result.failure << "\t" << all.result.failed_row << "\n";
        for (size_t i = 0; i < all.rows.size(); ++i) {
            char digest[32];
            std::snprintf(digest, sizeof(digest), "%016llx",
                          static_cast<unsigned long long>(
                              row_digest(all.rows[i].first, all.rows[i].second)));
            out << cases[i].at("name") << "\t" << digest << "\n";
        }
    }
    if (all.result.failure != ru::kNone) {
        std::cerr << "column: engine failure " << all.result.failure << " at row "
                  << all.result.failed_row << "\n";
        return options.dump.empty() ? 1 : 0;
    }
    if (!options.check) return 0;
    BufferStats stats;
    for (size_t i = 0; i < cases.size(); ++i) {
        Outcome one;
        one.result = all.result;
        one.rows = {all.rows[i]};
        stats.check(cases[i].at("name"), cases[i], one);
    }
    stats.report("column vs ST_Buffer");
    return stats.failures;
}

}  // namespace

// Usage: cugeo_geometry_cuda_region_union [cases per fixture]
//        cugeo_geometry_cuda_region_union --column <buffer-oracle-format file>
//            [--reps N] [--no-check] [--dump <digest file>] [--list-failing]
//            [--renode] [--snap-rounding] [--max-points N]
//            [--noding tree|blocks] [--depth propagate|tree-rays|block-rays]
int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--column") {
        ColumnOptions options;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--reps" && i + 1 < argc) options.reps = std::max(1, std::stoi(argv[++i]));
            else if (flag == "--dump" && i + 1 < argc) options.dump = argv[++i];
            else if (flag == "--no-check") options.check = false;
            else if (flag == "--list-failing") options.list_failing = true;
            else if (flag == "--max-points" && i + 1 < argc)
                options.engine.max_points = std::stoull(argv[++i]);
            else if (flag == "--renode") options.engine.renode = ru::Renode::kSnapRounding;
            else if (flag == "--snap-rounding") options.engine.noder = ru::Noder::kSnapRounding;
            else if (flag == "--ray-row-points" && i + 1 < argc)
                options.engine.ray_row_points = std::stoull(argv[++i]);
            else if (flag == "--block-noding-points" && i + 1 < argc)
                options.engine.block_noding_points = std::stoull(argv[++i]);
            else if (flag == "--noding" && i + 1 < argc && std::string(argv[i + 1]) == "blocks")
                options.engine.noding = ru::NodingStrategy::kBlocks, ++i;
            else if (flag == "--noding" && i + 1 < argc && std::string(argv[i + 1]) == "tree")
                options.engine.noding = ru::NodingStrategy::kTree, ++i;
            else if (flag == "--depth" && i + 1 < argc && std::string(argv[i + 1]) == "tree-rays")
                options.engine.depth = ru::DepthStrategy::kTreeRays, ++i;
            else if (flag == "--depth" && i + 1 < argc && std::string(argv[i + 1]) == "block-rays")
                options.engine.depth = ru::DepthStrategy::kBlockRays, ++i;
            else if (flag == "--depth" && i + 1 < argc && std::string(argv[i + 1]) == "propagate")
                options.engine.depth = ru::DepthStrategy::kPropagate, ++i;
            else {
                std::cerr << "unknown option " << flag << "\n";
                return 2;
            }
        }
        try {
            return column_oracle(argv[2], options) ? 1 : 0;
        } catch (const std::exception& e) {
            std::cerr << "error: " << e.what() << "\n";
            return 1;
        }
    }
    if (argc > 1) case_limit = std::stoul(argv[1]);
    try {
        int failures = union_oracle();
        failures += overlay_oracle();
        failures += comparison_controls();
        failures += buffer_oracle();
        failures += nonfinite_oracle();
        failures += snap_oracle();
        failures += crossing_noding();
        failures += batch(0.5);
        failures += batch(-0.3);
        if (failures) {
            std::cerr << failures << " failure(s)\n";
            return 1;
        }
        std::printf("region union: all checks passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
