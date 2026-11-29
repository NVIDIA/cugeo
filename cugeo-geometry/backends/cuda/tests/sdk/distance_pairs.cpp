// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Frozen SQL spatial extension 3.6.4 answers: distance_pairs_postgis.tsv.
// Comparisons use 2^-45 S + 2^-510; radius zero uses exact intersection.
// EMPTY-member operands are adjacent to their partner so an overrun would
// measure the partner itself, not an unrelated row.
#include "../proximity/postgis_fixture.hpp"
#include "distance_pairs_fixture.hpp"

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace distance_test;
namespace pf = proximity_fixture;

namespace {

std::string describe(std::size_t i, const Reference& r) {
    return "pair " + std::to_string(i) + " (" + r.left.substr(0, 60) + " | " +
           r.right.substr(0, 60) + ")";
}

// What the oracle knows of one pair: the band, and whether the two rows
// intersect (unset when a coordinate is not finite).
struct Truth {
    double band;
    std::optional<bool> meet;
};

std::vector<Truth> truths(Fixture& f, cugeo_geometry_cuda_geometry* a, cugeo_geometry_cuda_geometry* b,
                          const std::vector<std::uint64_t>& left_rows,
                          const std::vector<std::uint64_t>& right_rows) {
    const auto ra = exact_rows(f, a), rb = exact_rows(f, b);
    std::vector<Truth> out;
    for (std::size_t i = 0; i < left_rows.size(); ++i) {
        const auto& l = ra[left_rows[i]];
        const auto& r = rb[right_rows[i]];
        const auto [scale, finite] = magnitude(l, r);
        Truth truth{exact_distance::reference_band(scale), std::nullopt};
        if (finite) truth.meet = exact_distance::rows_meet(l, r);
        out.push_back(truth);
    }
    return out;
}

// A published ST_Distance against the stored one: NULL exactly where it is
// NULL, values within the band.
bool agrees(std::uint8_t valid, double value, const std::optional<double>& expected,
            double width, Tally& tally) {
    if (!expected || !valid) return !expected && !valid;
    if (bits(value) == bits(*expected)) return ++tally.identical, true;
    ++tally.in_band;
    return std::fabs(value - *expected) <= width;
}

void check_distances(const std::vector<Reference>& refs, const std::vector<Truth>& truth,
                     const Outcome& out, int order, Tally& tally) {
    check(out.status, descriptor<cugeo_geometry_cuda_diagnostic>());
    for (std::size_t i = 0; i < refs.size(); ++i)
        expect(agrees(out.valid[i], out.distances[i], refs[i].distance[order], truth[i].band,
                      tally),
               "ST_Distance of " + describe(i, refs[i]) + " order " + std::to_string(order));
}

// Both argument orders of ST_Distance and of ST_DWithin at every frozen
// radius, at radius 0 and two bands either side of each stored distance, of
// pairs (left_rows[i] of `a`, right_rows[i] of `b`); `refs[i]` is pair i.
Tally measure(Fixture& f, cugeo_geometry_cuda_geometry* a, cugeo_geometry_cuda_geometry* b,
              const std::vector<Reference>& refs, const std::vector<std::uint64_t>& left_rows,
              const std::vector<std::uint64_t>& right_rows) {
    const auto n = refs.size();
    const auto truth = truths(f, a, b, left_rows, right_rows);
    Tally tally;
    Pairs pairs, swapped;
    pairs.count = swapped.count = n;
    pairs.left_rows = swapped.right_rows = left_rows;
    pairs.right_rows = swapped.left_rows = right_rows;
    check_distances(refs, truth, f.run(a, b, pairs), 0, tally);
    check_distances(refs, truth, f.run(b, a, swapped), 1, tally);

    // One entry per (pair, radius): the stored radii with their answers, then
    // radius 0, then the placed radii, each with the answer it owes in each
    // order (-1: either answer).
    struct Entry {
        std::size_t pair;
        double radius;
        int owed[2];
        bool stored;
    };
    std::vector<Entry> entries;
    for (std::size_t i = 0; i < n; ++i) {
        for (const auto& radius : refs[i].radii) {
            Entry e{i, radius.value, {radius.expected[0], radius.expected[1]}, true};
            for (int order = 0; order < 2; ++order) {
                const auto how = pf::owed_at(radius.value, pf::Bracket::of(refs[i].distance[order]),
                                             truth[i].band, truth[i].meet);
                if (how == pf::Owed::meet) {
                    tally.overruled += radius.expected[order] != int(*truth[i].meet);
                    e.owed[order] = *truth[i].meet;
                } else if (how == pf::Owed::either) {
                    e.owed[order] = -1;
                }
            }
            entries.push_back(e);
        }
        if (truth[i].meet) entries.push_back({i, 0., {*truth[i].meet, *truth[i].meet}, false});
        const auto& d = refs[i].distance[0];
        const double width = truth[i].band;
        if (d && *d > 2 * width && *d + 2 * width < double(FLT_MAX))
            for (double radius : {*d - 2 * width, *d + 2 * width}) {
                Entry e{i, radius, {-1, -1}, false};
                for (int order = 0; order < 2; ++order) {
                    const auto& stored = refs[i].distance[order];
                    if (stored && std::fabs(*stored - radius) > width)
                        e.owed[order] = radius >= *stored;
                }
                entries.push_back(e);
            }
    }
    Pairs within;
    within.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    within.left_rows.emplace();
    within.right_rows.emplace();
    within.radii.emplace();
    for (const auto& e : entries) {
        within.left_rows->push_back(left_rows[e.pair]);
        within.right_rows->push_back(right_rows[e.pair]);
        within.radii->push_back(e.radius);
    }
    within.count = entries.size();
    for (int order = 0; order < 2; ++order) {
        auto p = within;
        if (order) std::swap(p.left_rows, p.right_rows);
        const auto out = order ? f.run(b, a, p) : f.run(a, b, p);
        check(out.status, f.diagnostic);
        for (std::size_t k = 0; k < entries.size(); ++k) {
            const auto& e = entries[k];
            expect(out.valid[k] == 1, "ST_DWithin validity of " + describe(e.pair, refs[e.pair]));
            if (e.owed[order] < 0) {
                ++tally.either;
                continue;
            }
            if (e.radius == 0. && truth[e.pair].meet) ++tally.radius_zero;
            else if (e.stored) ++tally.out_of_band;
            else ++tally.placed;
            std::ostringstream radius;
            radius << std::hexfloat << e.radius;
            expect(out.booleans[k] == e.owed[order],
                   "ST_DWithin at " + radius.str() + " of " + describe(e.pair, refs[e.pair]) +
                       " order " + std::to_string(order));
        }
    }
    return tally;
}

void reference_corpus(Fixture& f, const std::vector<Reference>& refs) {
    std::vector<std::optional<std::string>> lefts, rights;
    for (const auto& r : refs) {
        lefts.emplace_back(r.left);
        rights.emplace_back(r.right);
    }
    auto a = f.decode(lefts), b = f.decode(rights);
    const auto n = refs.size();
    const auto tally = measure(f, a.value, b.value, refs, iota(n), iota(n));
    const auto truth = truths(f, a.value, b.value, iota(n), iota(n));
    Tally layouts;

    // A constant side reads the same rows.
    for (std::size_t i = 0; i < n; i += 7) {
        Pairs one;
        one.count = 1;
        one.left_row = i;
        one.right_rows = std::vector<std::uint64_t>{i};
        const auto out = f.run(a.value, b.value, one);
        check(out.status, f.diagnostic);
        expect(agrees(out.valid[0], out.distances[0], refs[i].distance[0], truth[i].band,
                      layouts),
               "constant left side of " + describe(i, refs[i]));
    }

    // The Point layout: every pair whose left operand is a Point.
    std::vector<std::optional<std::string>> points;
    std::vector<std::uint64_t> rows;
    for (std::size_t i = 0; i < n; ++i)
        if (refs[i].left.rfind("POINT", 0) == 0) {
            points.emplace_back(refs[i].left);
            rows.push_back(i);
        }
    expect(points.size() > 20, "too few Point-layout pairs");
    auto p = f.decode(points, CUGEO_GEOMETRY_CUDA_POINT);
    Pairs layout;
    layout.count = rows.size();
    layout.left_rows = iota(rows.size());
    layout.right_rows = rows;
    for (int order = 0; order < 2; ++order) {
        Pairs swapped = layout;
        if (order) std::swap(swapped.left_rows, swapped.right_rows);
        const auto out = order ? f.run(b.value, p.value, swapped) : f.run(p.value, b.value, layout);
        check(out.status, f.diagnostic);
        for (std::size_t k = 0; k < rows.size(); ++k) {
            expect(agrees(out.valid[k], out.distances[k], refs[rows[k]].distance[order],
                          truth[rows[k]].band, layouts),
                   "Point-layout " + describe(rows[k], refs[rows[k]]));
        }
    }
    tally.print("reference corpus, " + std::to_string(n) + " pairs, both orders");
    tally.require_coverage("reference corpus");
    layouts.print("constant sides and " + std::to_string(points.size()) +
                  " Point-layout pairs");
}

using Members = std::map<std::string, region_members::Row>;

// Whether `wkt` is a MultiPoint or MultiLineString with an EMPTY member, whose
// pair is filled from its member list.
bool has_empty_member(const Members& members, const std::string& wkt) {
    const auto found = members.find(wkt);
    if (found == members.end()) return false;
    const auto& row = found->second;
    if (row.family != 4 && row.family != 5) return false;
    for (const auto& member : row.members)
        if (member.empty()) return true;
    return false;
}

const region_members::Row& member_row(const Members& members, const std::string& wkt) {
    const auto found = members.find(wkt);
    expect(found != members.end(), "no member list for " + wkt);
    return found->second;
}

// The pairs with an EMPTY-member operand, in one filled column: pair i's
// left operand at row 2i and its right operand at row 2i + 1.
void empty_member_pairs(Fixture& f, const std::vector<Reference>& refs, const Members& members) {
    expect(!refs.empty(), "the corpus holds no pair with an EMPTY member");
    std::vector<region_members::Row> rows;
    std::vector<std::uint64_t> lefts, rights;
    for (const auto& r : refs) {
        lefts.push_back(rows.size());
        rows.push_back(member_row(members, r.left));
        rights.push_back(rows.size());
        rows.push_back(member_row(members, r.right));
    }
    auto column = f.fill(rows);
    const auto tally = measure(f, column.value, column.value, refs, lefts, rights);
    tally.print("EMPTY members, " + std::to_string(refs.size()) + " pairs, both orders");
    tally.require_coverage("EMPTY members");
}

std::string unescape(const std::string& text) {
    std::string out;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '\\' || i + 1 == text.size()) {
            out += text[i];
            continue;
        }
        const char next = text[++i];
        out += next == 'n' ? '\n' : next == 't' ? '\t' : next;
    }
    return out;
}

void empty_member_guards(Fixture& f, const char* path, const Members& members) {
    std::ifstream in(path);
    expect(bool(in), std::string("cannot open ") + path);
    std::size_t cases = 0;
    for (std::string line; std::getline(in, line);) {
        const auto field = split(line);
        expect(field.size() == 10, "guard line: " + line);
        const auto& name = field[0];
        const bool dwithin = field[1] == "dwithin";
        expect(dwithin || field[1] == "distance", "guard operation: " + line);
        const auto operand = [&](const std::string& srid, const std::string& wkt) {
            return f.fill({wkt == "NULL" ? region_members::Row{} : member_row(members, wkt)},
                          std::int32_t(number(srid)));
        };
        auto left = operand(field[2], field[3]);
        auto right = operand(field[4], field[5]);
        Pairs p;
        p.count = 1;
        if (dwithin) {
            p.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
            const bool present = field[6] != "NULL";
            p.radii = std::vector<double>{present ? number(field[6]) : 0.0};
            p.radii_valid = std::vector<std::uint8_t>{std::uint8_t(present)};
        }
        const auto out = f.run(left.value, right.value, p);
        const auto& outcome = field[7];
        if (outcome == "error") {
            const auto status = field[8] == "radius" ? CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS
                                : field[8] == "srid" ? CUGEO_GEOMETRY_CUDA_CRS_MISMATCH
                                                     : CUGEO_GEOMETRY_CUDA_SUCCESS;
            expect(status != CUGEO_GEOMETRY_CUDA_SUCCESS, "guard class: " + line);
            expect(out.status == status, name + ": status " + std::to_string(out.status) +
                                             " (" + out.message + ")");
            expect(out.message == unescape(field[9]), name + ": message " + out.message);
        } else {
            check(out.status, f.diagnostic);
            if (outcome == "NULL") {
                expect(!out.valid[0], name + ": not NULL");
            } else if (dwithin) {
                expect(out.valid[0] && out.booleans[0] == (outcome == "t"), name + ": Boolean");
            } else {
                const auto scale =
                    magnitude(exact_rows(f, left.value)[0], exact_rows(f, right.value)[0]).first;
                const auto band = exact_distance::reference_band(scale);
                expect(out.valid[0] && std::fabs(out.distances[0] - number(outcome)) <= band,
                       name + ": distance");
            }
        }
        ++cases;
    }
    expect(cases != 0, std::string(path) + " lists no case");
    std::cout << "EMPTY-member guards: " << cases << " cases\n";
}

// NULL operands and radii, EMPTY, NaN / infinite / negative-zero radii.
void guards(Fixture& f) {
    auto a = f.decode({"POINT(0 0)", std::nullopt, "POLYGON EMPTY", "LINESTRING(3 0,3 5)"});
    auto b = f.decode({"POLYGON((1 -1,2 -1,2 1,1 1,1 -1))"});
    const double nan = std::nan("");
    Pairs p;
    p.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    p.count = 8;
    p.left_rows = std::vector<std::uint64_t>{0, 1, 2, 3, UINT64_MAX, 0, 0, 0};
    p.radii = std::vector<double>{1, -1, -1, 1, -1, nan, INFINITY, -0.0};
    p.radii_valid = std::vector<std::uint8_t>{1, 1, 1, 1, 1, 1, 1, 1};
    auto out = f.run(a.value, b.value, p);
    // Row 2 is EMPTY with a negative radius: a present pair, so an error.
    expect(out.status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS &&
               out.message == "Tolerance cannot be less than zero\n",
           "a negative radius of an EMPTY but non-NULL operand fails the call");
    (*p.radii)[2] = 0;
    out = f.run(a.value, b.value, p);
    check(out.status, f.diagnostic);
    const int expected[8] = {1, -1, 0, 1, -1, 0, 1, 0};
    for (int i = 0; i < 8; ++i)
        expect((out.valid[i] ? int(out.booleans[i]) : -1) == expected[i],
               "DWithin guard of pair " + std::to_string(i));
    // A NULL radius is NULL and never an error.
    (*p.radii)[0] = -5;
    (*p.radii_valid)[0] = 0;
    out = f.run(a.value, b.value, p);
    check(out.status, f.diagnostic);
    expect(!out.valid[0], "a NULL radius is NULL");
    // A scalar negative radius with only NULL pairs is not an error.
    Pairs nulls;
    nulls.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    nulls.count = 2;
    nulls.left_rows = std::vector<std::uint64_t>{1, UINT64_MAX};
    nulls.radius = -1;
    out = f.run(a.value, b.value, nulls);
    check(out.status, f.diagnostic);
    expect(!out.valid[0] && !out.valid[1], "NULL pairs stay NULL under a negative radius");
    nulls.left_rows = std::vector<std::uint64_t>{1, 0};
    out = f.run(a.value, b.value, nulls);
    expect(out.status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, "a scalar negative radius with a present pair");
    // ST_Distance: NULL and EMPTY are NULL.
    Pairs d;
    d.count = 4;
    d.left_rows = std::vector<std::uint64_t>{0, 1, 2, 3};
    out = f.run(a.value, b.value, d);
    check(out.status, f.diagnostic);
    expect(out.valid[0] && out.distances[0] == 1 && !out.valid[1] && !out.valid[2] &&
               out.valid[3] && out.distances[3] == 1,
           "ST_Distance guards");
}

void errors(Fixture& f) {
    auto lines = f.decode({"MULTILINESTRING((0 0,1 1))", "POINT EMPTY"}, CUGEO_GEOMETRY_CUDA_ANY, 4326);
    auto points = f.decode({"POINT EMPTY", "POINT(1 1)"}, CUGEO_GEOMETRY_CUDA_POINT, 3857);
    auto polygons = f.decode({"POLYGON((0 0,1 0,1 1,0 0))"}, CUGEO_GEOMETRY_CUDA_ANY, 3857);
    Pairs p;
    p.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    p.count = 2;
    p.left_rows = std::vector<std::uint64_t>{UINT64_MAX, 0};
    p.right_rows = std::vector<std::uint64_t>{1, 0};
    p.radius = 1;
    auto out = f.run(lines.value, points.value, p);
    // The SQL oracle raises the SRID error before the EMPTY test.
    expect(out.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               out.message == "LWGEOM_dwithin: Operation on mixed SRID geometries "
                              "(MultiLineString, 4326) != (Point, 3857)",
           "DWithin mixed-SRID text: " + out.message);
    // The earliest failing pair decides: a negative radius after the first
    // present pair does not precede its SRID error; on it, it does.
    Pairs order;
    order.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    order.count = 3;
    order.left_rows = std::vector<std::uint64_t>{UINT64_MAX, 0, 0};
    order.right_rows = std::vector<std::uint64_t>{1, 1, 1};
    order.radii = std::vector<double>{-1, 1, -1};
    out = f.run(lines.value, points.value, order);
    expect(out.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
           "a later negative radius preceded the SRID error: " + out.message);
    (*order.radii)[1] = -1;
    out = f.run(lines.value, points.value, order);
    expect(out.status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
           "the SRID error preceded the first present pair's negative radius");
    Pairs d;
    d.count = 1;
    d.left_row = 1;
    out = f.run(lines.value, polygons.value, d);
    expect(out.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
               out.message == "ST_Distance: Operation on mixed SRID geometries "
                              "(Point, 4326) != (Polygon, 3857)",
           "Distance mixed-SRID text: " + out.message);
    // Only NULL pairs: no SRID error.
    p.left_rows = std::vector<std::uint64_t>{UINT64_MAX, UINT64_MAX};
    out = f.run(lines.value, points.value, p);
    check(out.status, f.diagnostic);
    expect(!out.valid[0] && !out.valid[1], "NULL pairs under mixed SRIDs");
    // Map entries outside the geometry name the earliest pair.
    Pairs bad;
    bad.count = 4;
    bad.left_rows = std::vector<std::uint64_t>{0, 0, 0, 0};
    bad.right_rows = std::vector<std::uint64_t>{0, 0, 5, 7};
    out = f.run(lines.value, lines.value, bad);
    expect(out.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               out.message == "distance pair 2 names a right row outside the geometry extent",
           "bad right map: " + out.message);
    bad.right_row = 2;
    bad.right_rows.reset();
    out = f.run(lines.value, lines.value, bad);
    expect(out.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "constant row outside the geometry");
    // Descriptor refusals.
    Pairs radius;
    radius.count = 1;
    radius.radius = 1;
    expect(f.run(lines.value, lines.value, radius).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "ST_Distance takes no radius");
    radius.radius = 0;
    radius.radii = std::vector<double>{1};
    expect(f.run(lines.value, lines.value, radius).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "ST_Distance takes no radii");
    Pairs short_radii;
    short_radii.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    short_radii.count = 2;
    short_radii.radii = std::vector<double>{1};
    expect(f.run(lines.value, lines.value, short_radii).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "radii must cover every pair");
    Pairs unknown;
    unknown.operation = 7;
    unknown.count = 1;
    expect(f.run(lines.value, lines.value, unknown).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "unknown operation");
    Pairs empty;
    empty.count = 0;
    empty.left_row = 99;
    check(f.run(lines.value, lines.value, empty).status, f.diagnostic);
    Pairs modes;
    modes.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR;
    modes.count = 3;
    modes.left_rows = modes.right_rows = std::vector<std::uint64_t>{0, 0, 0};
    expect(f.run(lines.value, lines.value, modes).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "per-pair mode without mode bytes");
    modes.modes = std::vector<std::uint8_t>{1, 2};
    expect(f.run(lines.value, lines.value, modes).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "mode bytes must cover every pair");
    modes.modes = std::vector<std::uint8_t>{1, 2, 0};
    modes.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
    modes.radius = 1;
    modes.radii_valid = std::vector<std::uint8_t>{1, 1, 1};
    expect(f.run(lines.value, lines.value, modes).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "radius validity beside mode bytes");
    modes.radii_valid.reset();
    modes.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
    modes.radius = 0;
    modes.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE;
    expect(f.run(lines.value, lines.value, modes).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "mode bytes need CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR");
    modes.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
    expect(f.run(lines.value, lines.value, modes).status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
           "planar mode with mode bytes");
    modes.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR;
    modes.modes = std::vector<std::uint8_t>{0, 3, 9};
    out = f.run(lines.value, lines.value, modes);
    expect(out.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && out.message == "unknown distance mode byte at pair 1",
           "earliest unknown mode byte: " + out.message);
    modes.modes = std::vector<std::uint8_t>{1, 7, 0};
    out = f.run(lines.value, points.value, modes);
    expect(out.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "an unknown mode byte precedes the SRID error");
    modes.right_rows = std::vector<std::uint64_t>{0, 9, 0};
    out = f.run(lines.value, lines.value, modes);
    expect(out.status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               out.message == "distance pair 1 names a right row outside the geometry extent",
           "a map entry out of range precedes an unknown mode byte: " + out.message);
}

// More pairs than one grid holds warps (the launch caps its blocks).
void many_pairs(Fixture& f) {
    auto points = f.decode({"POINT(0.5 0.5)", "POINT(7 -3)", "POINT(-2 9)"}, CUGEO_GEOMETRY_CUDA_POINT);
    auto regions = f.decode({"POLYGON((0 0,1 0,1 1,0 1,0 0))", "LINESTRING(5 5,6 6)",
                             "MULTIPOINT((1 2),(3 4))", std::nullopt});
    Pairs small;
    small.count = 12;
    small.left_rows.emplace();
    small.right_rows.emplace();
    for (std::uint64_t i = 0; i < 3; ++i)
        for (std::uint64_t j = 0; j < 4; ++j) {
            small.left_rows->push_back(i);
            small.right_rows->push_back(j);
        }
    const auto truth = f.run(points.value, regions.value, small);
    check(truth.status, f.diagnostic);
    const std::uint64_t count = (std::uint64_t(1) << 22) + 12345;
    Pairs big;
    big.count = count;
    big.left_rows.emplace(count);
    big.right_rows.emplace(count);
    for (std::uint64_t k = 0; k < count; ++k) {
        (*big.left_rows)[k] = (k / 4) % 3;
        (*big.right_rows)[k] = k % 4;
    }
    const auto out = f.run(points.value, regions.value, big);
    check(out.status, f.diagnostic);
    for (std::uint64_t k = 0; k < count; ++k) {
        const auto t = ((k / 4) % 3) * 4 + k % 4;
        if (out.valid[k] != truth.valid[t] || bits(out.distances[k]) != bits(truth.distances[t]))
            throw std::runtime_error("multi-block pair " + std::to_string(k));
    }
    expect(out.stats.kernel_launches == 1 && out.stats.output_count == count,
           "multi-block statistics");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const bool only_empty_members = argc == 5 && std::string(argv[4]) == "--empty-members";
        expect(argc == 4 || only_empty_members,
               "usage: cugeo_geometry_cuda_sdk_distance_pairs distance_pairs_postgis.tsv "
               "distance_pairs_members.tsv distance_pairs_guards.tsv [--empty-members]");
        Fixture f;
        const auto members = region_members::read(argv[2], 0);
        std::vector<Reference> decoded, filled;
        for (auto& r : references(argv[1]))
            (has_empty_member(members, r.left) || has_empty_member(members, r.right) ? filled
                                                                                      : decoded)
                .push_back(std::move(r));
        empty_member_pairs(f, filled, members);
        empty_member_guards(f, argv[3], members);
        if (only_empty_members) {
            std::cout << "distance pairs, EMPTY members: ok\n";
            return 0;
        }
        reference_corpus(f, decoded);
        guards(f);
        errors(f);
        many_pairs(f);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "distance pairs: ok\n";
    return 0;
}
