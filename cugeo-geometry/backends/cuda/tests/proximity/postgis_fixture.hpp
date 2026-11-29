// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Reader of the captured SQL oracle Point/Region proximity fixtures
// and the ST_DWithin answers a replay owes against stored thresholds or distances, these fixtures' or another's (`Bracket`,
// `owed_at`). The fixtures store threshold answers, not distances: a pair's
// stored answers in one argument order bracket the reference distance in
// (lo, hi]. A stored answer is owed where its radius lies more than the
// reference band (2^-45 S + 2^-510, S the pair's largest finite coordinate
// magnitude) outside the bracket; inside it either answer is accepted. Guard
// cases, NULL and EMPTY operands, and NULL, NaN, negative, infinite and
// FLT_MAX-or-larger radii owe their stored answer. Radius 0 owes the exact
// intersection decision of the rational oracle
// (tests/geometry/exact_distance_reference.hpp), and radii two bands below and
// above the bracket owe FALSE and TRUE. Nothing here measures.

#include "../classification/fixture_identity.hpp"
#include "../geometry/exact_distance_reference.hpp"
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace proximity_fixture {

inline void require(bool yes, const char* why) {
    if (!yes) throw std::runtime_error(why);
}
template <class T>
T read(std::istream& in) {
    T v{};
    in.read(reinterpret_cast<char*>(&v), sizeof(v));
    require(bool(in), "truncated fixture");
    return v;
}
// One threshold: radius bits, radius validity, and the expected ST_DWithin of
// (point, other) and (other, point): 1/0, -1 NULL, -2 CRS error, -3 radius error,
// -4 invalid input.
struct Radius {
    uint64_t bits;
    uint8_t valid;
    int8_t expected[2];
};
// One pair: a Point and a Point (kind 1), Polygon (3) or MultiPolygon (6).
struct Case {
    std::string name;
    int32_t srid[2];
    uint8_t ps, pd, rs, rd, kind, guard;
    std::array<double, 4> point, other;
    std::vector<uint64_t> parts, rings;
    std::vector<double> coordinates;
    std::vector<Radius> radii;
};
inline std::vector<Case> fixture(const char* path) {
    std::ifstream in(path, std::ios::binary);
    cugeo_geometry_cuda_fixture::read_header(in, cugeo_geometry_cuda_fixture::Kind::proximity);
    const auto rows = read<uint64_t>(in);
    require(rows > 0, "fixture declares no comparison rows");
    require(rows <= 100000, "fixture row bound exceeded");
    std::vector<Case> cases;
    for (uint64_t i = 0; i < rows; ++i) {
        Case c;
        const auto length = read<uint32_t>(in);
        require(length < 1000, "case name too long");
        c.name.resize(length);
        in.read(c.name.data(), length);
        for (auto& v : c.srid) v = read<int32_t>(in);
        c.ps = read<uint8_t>(in);
        c.pd = read<uint8_t>(in);
        c.rs = read<uint8_t>(in);
        c.rd = read<uint8_t>(in);
        c.kind = read<uint8_t>(in);
        c.guard = read<uint8_t>(in);
        const auto parts = read<uint64_t>(in), rings = read<uint64_t>(in),
                   vertices = read<uint64_t>(in);
        require(parts <= 10000 && rings <= 10000 && vertices <= 2000000,
                "fixture extent bound exceeded");
        for (auto& v : c.point) v = read<double>(in);
        for (auto& v : c.other) v = read<double>(in);
        for (uint64_t j = 0; j <= parts; ++j) c.parts.push_back(read<uint64_t>(in));
        for (uint64_t j = 0; j <= rings; ++j) c.rings.push_back(read<uint64_t>(in));
        for (uint64_t j = 0; j < vertices * 4; ++j) c.coordinates.push_back(read<double>(in));
        const auto n = read<uint32_t>(in);
        require(n > 0, "fixture row declares no comparison thresholds");
        require(n <= 100, "threshold bound exceeded");
        for (unsigned j = 0; j < n; ++j) {
            Radius r;
            r.bits = read<uint64_t>(in);
            r.valid = read<uint8_t>(in);
            r.expected[0] = read<int8_t>(in);
            r.expected[1] = read<int8_t>(in);
            for (auto code : r.expected) require(code >= -4 && code <= 1, "unknown expected answer code");
            c.radii.push_back(r);
        }
        cases.push_back(std::move(c));
    }
    require(in.peek() == std::char_traits<char>::eof(), "trailing fixture bytes");
    return cases;
}

// The answer of an observation inside the reference band: either is accepted.
inline constexpr int8_t either = -9;

// One DWithin observation of a case: the radius and its validity, the answer
// owed in each argument order (a Radius code or `either`), whether the exact
// decision overrules the stored answer, and where the radius came from.
struct Observation {
    double radius;
    uint8_t valid;
    int8_t owed[2];
    bool overruled[2];
    enum Source : uint8_t { stored, zero, placed } source;
};

// The two operands of a case as oracle parts; an EMPTY operand has none.
inline std::pair<std::vector<exact_distance::Part>, std::vector<exact_distance::Part>>
exact_operands(const Case& c) {
    using exact_distance::Part;
    std::vector<Part> point, other;
    if (c.ps == 2) point.push_back({Part::point, {{{c.point[0], c.point[1]}}}});
    if (c.rs != 2) return {point, other};
    if (c.kind == 1) {
        other.push_back({Part::point, {{{c.other[0], c.other[1]}}}});
        return {point, other};
    }
    for (size_t j = 0; j + 1 < c.parts.size(); ++j) {
        Part part{Part::polygon, {}};
        for (auto k = c.parts[j]; k < c.parts[j + 1]; ++k) {
            require(c.parts[j + 1] < c.rings.size() && c.rings[k] <= c.rings[k + 1] &&
                        c.rings[k + 1] <= c.coordinates.size() / 4,
                    "fixture offsets out of range");
            std::vector<exact_distance::Point> ring;
            for (auto v = c.rings[k]; v < c.rings[k + 1]; ++v)
                ring.push_back({c.coordinates[4 * v], c.coordinates[4 * v + 1]});
            part.rings.push_back(std::move(ring));
        }
        if (!part.rings.empty() && !part.rings[0].empty()) other.push_back(std::move(part));
    }
    return {point, other};
}

// The bounds a pair's stored ST_DWithin answers in one argument order put on
// its reference distance, which lies in (lo, hi]: the largest radius answered
// FALSE and the smallest answered TRUE. `of` gives the bounds of a stored
// ST_Distance: the distance at both ends or, where it is NULL, bounds that no
// radius lies within the band of.
struct Bracket {
    double lo = -INFINITY, hi = INFINITY;

    static Bracket of(const std::optional<double>& distance) {
        return distance ? Bracket{*distance, *distance} : Bracket{INFINITY, -INFINITY};
    }

    void add(double radius, bool answer) {
        if (answer) hi = std::fmin(hi, radius);
        else lo = std::fmax(lo, radius);
    }
};

// How a replay owes its ST_DWithin answer at a radius in [0, FLT_MAX) for a
// pair with `bracket` on its reference distance in that argument order,
// `band` the pair's reference band and `meet` the exact intersection decision
// of its rows (none where it does not apply): radius 0 owes `meet`, a radius
// within the band of the bracket either answer, any other the stored answer.
enum class Owed { stored, either, meet };
inline Owed owed_at(double radius, const Bracket& bracket, double band,
                    const std::optional<bool>& meet) {
    if (radius == 0. && meet) return Owed::meet;
    if (!(radius > bracket.hi + band || radius < bracket.lo - band)) return Owed::either;
    return Owed::stored;
}

// The observations of a case: its stored thresholds in fixture order, then
// radius 0 unless stored, then the placed radii. A guard case and a case
// with a stored error owe their stored thresholds only.
inline std::vector<Observation> observations(const Case& c) {
    std::vector<Observation> out;
    const auto radius_of = [](const Radius& r) {
        double value = 0;
        if (r.valid) std::memcpy(&value, &r.bits, 8);
        return value;
    };
    for (const auto& r : c.radii)
        out.push_back({radius_of(r), r.valid, {r.expected[0], r.expected[1]}, {false, false},
                       Observation::stored});
    if (c.guard || c.ps != 2 || c.rs != 2) return out;
    for (const auto& o : out)
        if (o.owed[0] < -1 || o.owed[1] < -1) return out;
    const auto [left, right] = exact_operands(c);
    double scale = 0;
    bool finite = true;
    for (const auto* row : {&left, &right})
        for (const auto& part : *row)
            for (const auto& ring : part.rings)
                for (const auto& v : ring)
                    for (const double coordinate : {v.x, v.y}) {
                        if (std::isfinite(coordinate))
                            scale = std::fmax(scale, std::fabs(coordinate));
                        else finite = false;
                    }
    const double band = exact_distance::reference_band(scale);
    const std::optional<bool> meet =
        finite && !left.empty() && !right.empty()
            ? std::optional<bool>(exact_distance::rows_meet(left, right))
            : std::nullopt;
    const auto bracketed = [](const Observation& o) {
        return o.valid == 1 && o.radius >= 0. && o.radius < double(FLT_MAX);
    };
    Bracket brackets[2];
    for (const auto& o : out) {
        if (!bracketed(o)) continue;
        for (int order = 0; order < 2; ++order)
            if (o.owed[order] == 0 || o.owed[order] == 1)
                brackets[order].add(o.radius, o.owed[order] == 1);
    }
    bool zero_stored = false;
    for (auto& o : out) {
        if (!bracketed(o)) continue;
        for (int order = 0; order < 2; ++order) {
            const Owed how = owed_at(o.radius, brackets[order], band, meet);
            if (how == Owed::either) o.owed[order] = either;
            if (how != Owed::meet) continue;
            zero_stored = true;
            o.source = Observation::zero;
            o.overruled[order] = o.owed[order] != int8_t(*meet);
            o.owed[order] = int8_t(*meet);
        }
    }
    if (meet && !zero_stored)
        out.push_back({0., 1, {int8_t(*meet), int8_t(*meet)}, {false, false}, Observation::zero});
    const double low = std::fmin(brackets[0].lo, brackets[1].lo),
                 high = std::fmax(brackets[0].hi, brackets[1].hi);
    if (std::isfinite(low) && low > 2 * band)
        out.push_back({low - 2 * band, 1, {0, 0}, {false, false}, Observation::placed});
    if (std::isfinite(high) && high + 2 * band < double(FLT_MAX))
        out.push_back({high + 2 * band, 1, {1, 1}, {false, false}, Observation::placed});
    return out;
}

// Counts of a replay's observations by how their answer was owed.
struct Coverage {
    uint64_t compared = 0, either = 0, radius_zero = 0, overruled = 0, placed = 0;

    void count(const Observation& o, unsigned order) {
        if (o.owed[order] == proximity_fixture::either) ++either;
        else if (o.source == Observation::zero) ++radius_zero;
        else if (o.source == Observation::placed) ++placed;
        else ++compared;
        overruled += o.overruled[order];
    }
    // Prints the counts and fails when no observation was decided at radius 0
    // or outside the band.
    void report(const std::string& what) const {
        std::cout << what << ": " << compared << " stored answers compared outside the band, "
                  << either << " inside it, " << radius_zero << " radius-0 answers decided exactly ("
                  << overruled << " stored answers overruled), " << placed
                  << " answers at radii two bands outside the bracket\n";
        require(radius_zero != 0, "no radius-0 observation");
        require(compared + placed != 0, "no observation outside the band");
    }
};

}  // namespace proximity_fixture
