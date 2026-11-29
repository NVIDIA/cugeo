// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Operand vertices compare bit for bit. Computed crossings allow 4 eps x S
// (S is the largest operand magnitude), against double-double intersections
// bounded by one ulp + 2^-98 S / sin(angle). Area allows 2B when rings match
// (exact_area.hpp), and 8 eps x S^2 otherwise. Stored reference-defect rings
// are excluded from comparison. A row the engine answers only by its
// snap-rounding retry compares by that retry's rule (Operands::snapped).

#include "tests/geometry/buffer_fixture.hpp"
#include "tests/geometry/exact_area.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace overlay_tolerance {

using buffer_fixture::P;
using buffer_fixture::Polygon;
using buffer_fixture::Ring;

constexpr double kVertexUlps = 4.0;  // computed vertex: |d| <= 4 eps x S
constexpr double kAreaUlps = 8.0;    // area: |dA| <= 8 eps x S^2

inline uint64_t bits(double v) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

// The operands of one overlay: their vertices and coordinate scale S.
class Operands {
public:
    void add(P p) {
        vertices_.emplace(bits(p.x), bits(p.y));
        scale_ = std::max({scale_, std::fabs(p.x), std::fabs(p.y)});
    }
    void add(const std::vector<Polygon>& polygons) {
        for (const auto& polygon : polygons)
            for (const auto& ring : polygon)
                for (const auto& p : ring) add(p);
    }
    // Their scale S alone: every vertex then compares as a computed one.
    void add_scale(const std::vector<Polygon>& polygons) {
        for (const auto& polygon : polygons)
            for (const auto& ring : polygon)
                for (const auto& p : ring) scale_ = std::max({scale_, std::fabs(p.x), std::fabs(p.y)});
    }
    // Computed vertices compare within `tolerance` where it exceeds 4 eps x S.
    void widen(double tolerance) { widened_ = tolerance; }
    // The row is the snap-rounding retry's answer: every vertex, operand
    // vertices included, compares within snapped_reach of S's grid plus
    // 4 eps x S (the reference's), and the area within snapped_area_bound
    // of an expected boundary of `length` more. Call once the operands are
    // added.
    void snapped(double length);
    bool is_snapped() const { return reach_ > 0.0; }
    bool is_vertex(P p) const { return vertices_.count({bits(p.x), bits(p.y)}) != 0; }
    double scale() const { return scale_; }
    double vertex_tolerance() const {
        return std::max(kVertexUlps * DBL_EPSILON * scale_, widened_) + reach_;
    }
    double area_tolerance() const {
        return kAreaUlps * DBL_EPSILON * scale_ * scale_ + snapped_area_;
    }

private:
    std::set<std::pair<uint64_t, uint64_t>> vertices_;
    double scale_ = 0.0;
    double widened_ = 0.0;
    double reach_ = 0.0;
    double snapped_area_ = 0.0;
};

// Half a pixel plus half a unit of the snap-rounding grid of magnitude m
// (contracts/region-union.md, "Snap-rounding noder": pixels of 2^(e-46) for
// 2^(e-1) <= m < 2^e; the half unit of the smallest grid, 2^-1075, taken as
// 2^-1074): how far a snapped point lies from its input curve on each axis.
inline double half_pixel(double m) {
    int e = 0;
    std::frexp(m, &e);
    return std::fmax(std::ldexp(1.0, e - 47), 0x1p-1068) +
           std::fmax(std::ldexp(1.0, e - 54), 0x1p-1074);
}

// How far a snapped point lies from its input curve: 1.5 > sqrt(2) times
// half_pixel.
inline double snapped_reach(double m) { return 1.5 * half_pixel(m); }

// A snap-rounded answer differs from the exact region inside a band of
// half-width snapped_reach around a boundary of `length`: its area by less
// than 2 x snapped_reach x length.
inline double snapped_area_bound(double m, double length) {
    return 2.0 * snapped_reach(m) * length;
}

inline void Operands::snapped(double length) {
    reach_ = snapped_reach(scale_);
    snapped_area_ = snapped_area_bound(scale_, length);
}

// The stored oracles' cases the engine answers only by its snap-rounding
// retry: their floating noding leaves noded edges that cross, which fails
// the floating attempt (contracts/region-union.md, "Noder"). The overlay
// oracle's case and the union-aggregate corpus's.
inline bool retried(const std::string& name) {
    return name == "near-collinear-fragments" || name == "near_collinear_fragments_global";
}

// The boundary length of polygons: every ring's.
inline double boundary_length(const std::vector<Polygon>& polygons) {
    double length = 0.0;
    for (const auto& polygon : polygons)
        for (const auto& ring : polygon)
            for (size_t k = 1; k < ring.size(); ++k)
                length += std::hypot(ring[k].x - ring[k - 1].x, ring[k].y - ring[k - 1].y);
    return length;
}

// "" when `actual` is `expected` in order within the tolerance, else a
// description. `largest` (if given) receives the largest computed-vertex
// displacement over S.
inline std::string compare_in_order(const std::vector<Polygon>& expected,
                                    const std::vector<Polygon>& actual, const Operands& operands,
                                    double* largest = nullptr) {
    std::ostringstream out;
    if (expected.size() != actual.size()) {
        out << "polygon count " << actual.size() << " != expected " << expected.size();
        return out.str();
    }
    const double tolerance = operands.vertex_tolerance();
    for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i].size() != actual[i].size()) {
            out << "polygon " << i << ": ring count " << actual[i].size() << " != expected "
                << expected[i].size();
            return out.str();
        }
        for (size_t r = 0; r < expected[i].size(); ++r) {
            const Ring& e = expected[i][r];
            const Ring& a = actual[i][r];
            if (e.size() != a.size()) {
                out << "polygon " << i << " ring " << r << ": " << a.size() << " points != expected "
                    << e.size();
                return out.str();
            }
            for (size_t k = 0; k < e.size(); ++k) {
                if (bits(e[k].x) == bits(a[k].x) && bits(e[k].y) == bits(a[k].y)) continue;
                const double d = std::hypot(e[k].x - a[k].x, e[k].y - a[k].y);
                if (largest && operands.scale() > 0)
                    *largest = std::max(*largest, d / operands.scale());
                if (operands.is_vertex(e[k]) && !operands.is_snapped()) {
                    out << "polygon " << i << " ring " << r << " point " << k
                        << ": operand vertex moved by " << d;
                    return out.str();
                }
                if (!(d <= tolerance)) {
                    out << "polygon " << i << " ring " << r << " point " << k << ": "
                        << (operands.is_snapped() ? "snapped vertex " : "computed vertex ") << d
                        << " from GEOS's, over " << tolerance;
                    return out.str();
                }
            }
        }
    }
    return "";
}

// Compares closed rings in the same direction, allowing only cyclic rotation.
// Operand vertices and crossing tolerance follow compare_in_order.
inline std::string compare_cyclic(const Ring& expected, const Ring& actual,
                                  const Operands& operands) {
    if (expected.size() != actual.size()) return "ring vertex count differs";
    auto closed = [](const Ring& ring) {
        return ring.size() >= 2 && bits(ring.front().x) == bits(ring.back().x) &&
               bits(ring.front().y) == bits(ring.back().y);
    };
    if (!closed(expected) || !closed(actual)) return "ring is not closed";
    const size_t body = actual.size() - 1;
    Ring rotated(actual.size());
    for (size_t start = 0; start < body; ++start) {
        for (size_t k = 0; k < body; ++k) rotated[k] = actual[(start + k) % body];
        rotated.back() = rotated.front();
        if (compare_in_order({{expected}}, {{rotated}}, operands).empty()) return "";
    }
    return "ring cyclic sequence or coordinates differ";
}

// Polygon sets with part/hole reordering and ring rotation permitted; shell
// ownership, traversal, direction, closure and numerical rules are preserved.
inline std::string compare_unordered(const std::vector<Polygon>& expected,
                                     const std::vector<Polygon>& actual,
                                     const Operands& operands) {
    if (expected.size() != actual.size()) return "polygon count differs";
    std::vector<bool> used(actual.size());
    for (const auto& polygon : expected) {
        bool found = false;
        for (size_t p = 0; p < actual.size() && !found; ++p) {
            const auto& candidate = actual[p];
            if (used[p] || polygon.empty() || polygon.size() != candidate.size() ||
                !compare_cyclic(polygon[0], candidate[0], operands).empty()) continue;
            std::vector<bool> holes(candidate.size());
            bool matched = true;
            for (size_t r = 1; r < polygon.size() && matched; ++r) {
                size_t h = 1;
                while (h < candidate.size() && (holes[h] ||
                       !compare_cyclic(polygon[r], candidate[h], operands).empty())) ++h;
                matched = h < candidate.size();
                if (matched) holes[h] = true;
            }
            if (matched) {
                used[p] = true;
                found = true;
            }
        }
        if (!found) return "polygon has no matching cyclic shell and holes";
    }
    return "";
}

// Whether every vertex of the two results is the same bits.
inline bool identical(const std::vector<Polygon>& a, const std::vector<Polygon>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) return false;
        for (size_t r = 0; r < a[i].size(); ++r) {
            if (a[i][r].size() != b[i][r].size()) return false;
            for (size_t k = 0; k < a[i][r].size(); ++k)
                if (bits(a[i][r][k].x) != bits(b[i][r][k].x) ||
                    bits(a[i][r][k].y) != bits(b[i][r][k].y))
                    return false;
        }
    }
    return true;
}

// An area check: when `rings` (the result's, identical to the reference's)
// within 2B of the reference's area (exact_area::bound, both areas within B
// of the rings' exact one), else within 8 eps x S^2.
inline bool area_within(double got, double expected, const Operands& operands,
                        const std::vector<Polygon>* rings) {
    if (rings) return std::fabs((long double)got - expected) <= 2 * exact_area::bound(*rings);
    return std::fabs(got - expected) <= operands.area_tolerance();
}

// The names of the overlay oracle's cases (geometry-overlay-oracle.tsv under
// `source_dir`) with a nonempty reference_defect.
inline std::set<std::string> reference_defects(const std::string& source_dir) {
    std::set<std::string> names;
    for (const auto& row : buffer_fixture::read_tsv(
             source_dir + "/tests/geometry/fixtures/geometry-overlay-oracle.tsv"))
        if (!row.at("reference_defect").empty()) names.insert(row.at("name"));
    return names;
}

}  // namespace overlay_tolerance
