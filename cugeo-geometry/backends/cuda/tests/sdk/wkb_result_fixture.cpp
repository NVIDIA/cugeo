// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wkb_result_fixture.hpp"
#include <array>
#include <iostream>
#include <map>
#include <set>
using namespace wkb_result_fixture;
#include "wkb_result_records.hpp"
static size_t assertions = 0, wires = 0, malformed = 0;
static void check(bool ok, const std::string& what) { ++assertions; require(ok, what); }
static void rejects(const std::string& wire) {
    bool failed = false;
    try { decode(wire.c_str()); } catch (const std::runtime_error&) { failed = true; }
    check(failed, "malformed wire accepted"); ++malformed;
}
static void transport(const Row& row) {
    if (!row) { check(equal(row, decode(nullptr)), "NULL transport"); return; }
    for (bool little : {false, true}) for (bool iso : {false, true}) {
        const auto wire = encode(*row, little, iso);
        check(equal(row, decode(wire.c_str())), "typed transport"); ++wires;
    }
}
static void captured_srid(const Tree& t) {
    check(t.srid == 4326, "captured inherited SRID");
    for (const auto& child : t.members) captured_srid(child);
}
static void model_controls() {
    const Point a{0, 0}, b{0x3ff0000000000000ULL, 0}, c{0, 0x4000000000000000ULL};
    Tree polygon{3, 0, 4326, {{a, b, c, a}, {b, c, b}, {c, a, c}}, {}};
    auto changed = polygon;
    changed.rings[0] = {b, c, a, b};
    check(equal(polygon, changed, true) && !equal(polygon, changed), "directed rotation");
    std::swap(changed.rings[1], changed.rings[2]);
    check(equal(polygon, changed, true), "hole permutation");
    std::swap(changed.rings[0], changed.rings[1]);
    check(!equal(polygon, changed, true), "shell ownership");
    changed = polygon; std::reverse(changed.rings[0].begin(), changed.rings[0].end());
    check(!equal(polygon, changed, true), "ring direction");
    changed = polygon; changed.rings[0].insert(changed.rings[0].begin(), a);
    check(!equal(polygon, changed, true), "vertex multiplicity");
    changed = polygon; changed.rings[0][1][0] ^= 1;
    check(!equal(polygon, changed, true), "coordinate bits");
    for (unsigned field = 0; field < 3; ++field) {
        changed = polygon;
        if (field == 0) changed.family = 2;
        if (field == 1) changed.axes = 1;
        if (field == 2) changed.srid = 0;
        check(!equal(polygon, changed, true), "type/axes/SRID");
    }
    Tree line{2, 0, 4326, {{a, b, c}}, {}};
    changed = line; std::reverse(changed.rings[0].begin(), changed.rings[0].end());
    check(!equal(line, changed, true), "line direction");
    Tree collection{7, 0, 4326, {}, {polygon, line, Tree{3, 0, 4326, {}, {}}}};
    changed = collection; std::swap(changed.members[0], changed.members[1]);
    check(equal(collection, changed, true) && !equal(collection, changed), "sibling permutation");
    changed.members.pop_back(); check(!equal(collection, changed, true), "EMPTY member retention");
    changed = collection; changed.members.push_back(line);
    check(!equal(collection, changed, true), "member multiplicity");
    changed = collection; changed.members[0] = Tree{7, 0, 4326, {}, {polygon}};
    check(!equal(collection, changed, true), "nesting");
    changed = collection; changed.members[0].rings.pop_back(); changed.members[1].rings.push_back({c, a, c});
    check(!equal(collection, changed, true), "parent ownership");
    auto rotated = polygon;
    for (auto& ring : rotated.rings) {
        std::rotate(ring.begin(), ring.begin() + 1, ring.end() - 1);
        ring.back() = ring.front();
    }
    std::swap(rotated.rings[1], rotated.rings[2]);
    Tree nested{7, 0, 4326, {}, {Tree{6, 0, 4326, {}, {polygon, Tree{3, 0, 4326, {}, {}}}},
                               Tree{7, 0, 4326, {}, {polygon, line}}}};
    changed = nested;
    for (auto& member : changed.members) {
        member.members[0] = rotated;
        std::reverse(member.members.begin(), member.members.end());
    }
    std::reverse(changed.members.begin(), changed.members.end());
    check(equal(nested, changed, true) && !equal(nested, changed), "nested rotation/bags");
    bool unclosed = false;
    try {
        equal(Tree{3, 0, 0, {{a, b, c}}, {}}, Tree{3, 0, 0, {{a, b, b}}, {}}, true);
    } catch (const std::runtime_error&) { unclosed = true; }
    check(unclosed, "unclosed ring rejection");
    check(!equal(Row{}, Tree{3, 0, 0, {}, {}}), "NULL vs typed EMPTY");
    check(!equal(Tree{3, 0, 0, {}, {}}, Tree{6, 0, 0, {}, {}}), "EMPTY family");
    const std::vector<Row> rows{polygon, Row{}, line, polygon};
    auto same_rows = [&](const std::vector<Row>& other) {
        if (rows.size() != other.size()) return false;
        for (size_t i = 0; i < rows.size(); ++i) if (!equal(rows[i], other[i], true)) return false;
        return true;
    };
    auto reordered = rows; std::swap(reordered[0], reordered[2]);
    check(same_rows(rows) && !same_rows(reordered), "row order");
    reordered = rows; reordered.pop_back(); check(!same_rows(reordered), "row occurrence multiplicity");
    for (uint32_t axes = 0; axes < 4; ++axes) {
        Point p{0x8000000000000000ULL, 0x3ff0000000000001ULL};
        if (axes & 1) p.push_back(0x7ff8000000000001ULL);
        if (axes & 2) p.push_back(0x4008000000000000ULL);
        Tree point{1, axes, 4326, {{p}}, {}}, segment{2, axes, 4326, {{p, p}}, {}};
        Tree area{3, axes, 4326, {{p, p, p, p}}, {}};
        for (const auto& t : {point, segment, area, Tree{4, axes, 4326, {}, {point}},
                 Tree{5, axes, 4326, {}, {segment}}, Tree{6, axes, 4326, {}, {area}},
                 Tree{7, axes, 4326, {}, {point, segment, area, collection}}}) transport(t);
        auto iso_wire = encode(point, true, true);
        iso_wire.replace(8, 2, "00"); iso_wire.erase(10, 8); point.srid = 0;
        check(equal(point, decode(iso_wire.c_str())), "ISO axes without SRID");
        Point nan(p.size(), 0x7ff8000000000000ULL);
        transport(Tree{1, axes, 0, {{nan}}, {}});
    }
    check(equal(decode("00000000013ff00000000000004000000000000000"),
        Tree{1, 0, 0, {{{0x3ff0000000000000ULL, 0x4000000000000000ULL}}}, {}}), "known big endian point");
    rejects("010800000000000000");
    rejects("01a10f0000" + std::string(32, '0'));
    rejects("010400000001000000010200000000000000");
    const auto wire = encode(collection, true, false);
    for (size_t n = 0; n < wire.size(); n += 2) rejects(wire.substr(0, n));
    for (const auto& bad : {std::string("0"), std::string("gg"), "02" + wire.substr(2),
                          wire + "00", std::string("0108000000"), std::string("01a10f0000")}) rejects(bad);
}
int main(int argc, char** argv) try {
    require(argc == 1 || (argc == 3 && std::string(argv[1]) == "--case"), "unknown/missing selector");
    model_controls();
    const auto model_assertions = assertions;
    // Expected control bits are canonical(decode(output)) == canonical(decode(control))
    // from tools/geometry_makevalid_oracle.py; makevalid.md permits only directed rings and parent-local bags.
    const std::map<std::string, std::string> expected{
        {"bowtie","01100"}, {"off_grid","01100"}, {"overlapping_parts","01100"},
        {"outward_spike","00110"}, {"inward_spike","00110"}, {"collapsed_line","00100"},
        {"collapsed_point","10100"}, {"outside_hole","01100"}, {"nested_result","00110"},
        {"valid","01100"}, {"valid_hole","01100"}, {"valid_repeated","01100"},
        {"empty_polygon","11101"}, {"empty_multi","11101"}, {"empty_member","00100"},
        {"null","11111"}, {"xyz","01000"}, {"xym","01100"}, {"xyzm","01000"},
        {"point_input","10100"}, {"nested_transport","10110"}, {"explicit_linework","01100"},
        {"structure","01100"}, {"keepcollapsed","01100"}, {"invalid_method",""},
        {"shared_edge_parts","00110"}, {"touching_parts","01100"}, {"hole_touch_valid","01100"},
        {"hole_vertex_touch_valid","01100"}, {"holes_touch_once","01100"}, {"hole_chain","01100"},
        {"shell_in_hole","01100"}, {"shell_in_hole_touches","01100"},
        {"collinear_vertices","01100"}, {"three_point_ring","01100"},
        {"mixed_orientation","01100"}, {"hole_double_touch","01100"},
        {"hole_two_vertex_touches","01100"}, {"hole_cycle","01100"},
        {"holes_touch_twice","00110"}, {"nested_holes","01100"}, {"nested_shells","01100"},
        {"nested_shell_touch","01100"}, {"self_touch_ring","01100"},
        {"hole_outside_touching","01100"}, {"hole_crosses_shell","01100"},
        {"hole_equals_shell","01100"}, {"bowtie_hole","01100"}, {"bowtie_in_square","01100"},
        {"dangle_in_hole","00110"}, {"spike_outside","00110"}, {"three_overlaps","00110"},
        {"pentagram","01100"}, {"duplicate_parts","01100"}, {"empty_member_invalid","01100"},
        {"zero_area","00100"}, {"multi_collapsed_line","00100"},
        {"multi_collapsed_point","10100"}, {"empty_then_collapsed","10100"},
        {"collapsed_later_ring","00110"}, {"collapse_on_edge","00110"},
        {"two_collapsed_points","10110"}, {"first_point_lines","00110"},
        {"first_point_nested","00110"}, {"first_point_on_line","00110"},
        {"first_point_on_area","00110"}, {"first_point_with_area","11111"},
        {"random_crossings_1","01100"}, {"random_crossings_2","01100"},
        {"random_crossings_3","01100"}, {"equal_envelope_area","01100"},
        {"snapped_sliver","00110"}, {"snapped_star","01100"}};
    // The SQL oracle answers NULL where the geometry oracle's MakeValid throws: here the
    // difference of cut edges holding the first point with the built area.
    const std::set<std::string> reference_null{"first_point_with_area"};
    std::set<std::string> names;
    size_t selected = 0, errors = 0, nulls = 0, controls = 0;
    for (const auto& r : records) {
        require(names.insert(r.name).second && expected.count(r.name), "duplicate/unknown record");
        if (argc == 3 && r.name != std::string(argv[2])) continue;
        ++selected;
        const std::string scope(r.scope), state(r.sqlstate);
        if (scope == "semantic_error") {
            check(state == "XX000" && !r.input && !r.output && !r.controls[0], "captured error"); ++errors;
            continue;
        }
        check(state == "00000" && (scope == "selected" || scope == "missing_capability"), "record outcome");
        const auto input = decode(r.input), output = decode(r.output);
        check(input.has_value() == output.has_value() ||
                  (input && reference_null.count(r.name)), "NULL preservation");
        nulls += !input;
        if (input && output) {
            captured_srid(*input); captured_srid(*output);
            const std::string name(r.name);
            const auto axes = name == "xyz" ? 1U : name == "xym" ? 2U : name == "xyzm" ? 3U : 0U;
            check(input->axes == axes && output->axes == (axes & 1U), "captured transport/repair axes");
        }
        transport(input); transport(output);
        for (size_t i = 0; i < r.controls.size(); ++i) {
            const auto control = decode(r.controls[i]); transport(control);
            check(equal(output, control, true) == (expected.at(r.name)[i] == '1'), std::string(r.name) + " control " + std::to_string(i));
            ++controls;
        }
    }
    check(names.size() == expected.size(), "missing records");
    check(selected != 0, "empty/unknown selection");
    std::cout << "PASS records=" << selected << " errors=" << errors << " NULL=" << nulls
              << " captured_controls=" << controls << " transport_wires=" << wires
              << " malformed=" << malformed << " model_assertions=" << model_assertions << " assertions=" << assertions << '\n';
    return 0;
} catch (const std::exception& e) { std::cerr << "FAIL " << e.what() << '\n'; return 1; }
