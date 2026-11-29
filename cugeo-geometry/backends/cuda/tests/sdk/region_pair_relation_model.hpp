// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The sampled areal branches cover rectilinear areal rings with integer
// vertices, Points on the half grid, and LineStrings with integer vertices.
// An areal row has one location throughout each open unit cell and open
// unit grid edge, and at each grid vertex. Half-grid samples therefore
// decide areal containment. Splitting a LineString segment at integer x
// and y crossings leaves each open piece in one cell or grid edge; its
// midpoint and the segment endpoints decide containment of that segment.
// For Touches, two areal interiors meet exactly when some open unit cell
// lies in both, so cell centres decide it.
// For line/point and nonzero line/line rows with half-grid coordinates in
// [-620, 620], exact orientation and endpoint boundaries decide point
// membership; collinear holder spans must cover each held segment end to
// end. Span numerators and their common squared-length denominator are
// exact quarter-integers at this bound. Distinct projected ratios differ
// by at least 1/12,300,800, so rounding preserves their order; the ratios
// themselves need not be exact. Complete frozen answers for crossings and
// folds check those finite line semantics, not a wider domain. The model
// reads host input rows, not SDK intermediates. This proof does not cover
// arbitrary binary64 or nonrectilinear inputs, or ST_Buffer results.

#include "region_pair_cursor_fixture.hpp"

#include <algorithm>
#include <cmath>

namespace region_pair_relation_model {

using namespace region_pair_fixture;

inline bool areal(const Row& row) { return row.family == 3 || row.family == 6; }

struct Box2 {
    double xmin = INFINITY, ymin = INFINITY, xmax = -INFINITY, ymax = -INFINITY;
};

inline Box2 box(const Row& row) {
    Box2 out;
    for (const auto* ring : rings(row))
        for (const auto& [x, y] : *ring) {
            out.xmin = std::min(out.xmin, x);
            out.ymin = std::min(out.ymin, y);
            out.xmax = std::max(out.xmax, x);
            out.ymax = std::max(out.ymax, y);
        }
    return out;
}

inline bool holds(const Box2& a, const Box2& b) {
    return a.xmin <= b.xmin && a.ymin <= b.ymin && a.xmax >= b.xmax && a.ymax >= b.ymax;
}

// Pieces of segment (u, v) between its crossings of integer grid lines:
// each piece's midpoint.
inline std::vector<Point> piece_midpoints(Point u, Point v) {
    std::vector<double> ts{0.0, 1.0};
    auto crossings = [&](double from, double to) {
        if (from == to) return;
        for (double k = std::ceil(std::min(from, to)); k <= std::max(from, to); ++k) {
            const double t = (k - from) / (to - from);
            if (t > 0 && t < 1) ts.push_back(t);
        }
    };
    crossings(u.first, v.first);
    crossings(u.second, v.second);
    std::sort(ts.begin(), ts.end());
    std::vector<Point> out;
    for (size_t i = 1; i < ts.size(); ++i) {
        if (ts[i] == ts[i - 1]) continue;
        const double t = (ts[i] + ts[i - 1]) / 2;
        out.emplace_back(u.first + t * (v.first - u.first), u.second + t * (v.second - u.second));
    }
    return out;
}

// Segment (u, v) lies along the union of the segments of LineString `a`.
inline bool along(const Row& a, Point u, Point v) {
    if (u == v) {
        for (const auto& [p, q] : segments(a))
            if (on_segment(u, p, q)) return true;
        return false;
    }
    const long double dx = v.first - u.first, dy = v.second - u.second;
    const long double length = dx * dx + dy * dy;
    std::vector<std::pair<long double, long double>> spans;
    for (const auto& [p, q] : segments(a)) {
        if (orient(u, v, p) != 0 || orient(u, v, q) != 0) continue;
        auto t = [&](Point w) {
            return ((w.first - u.first) * dx + (w.second - u.second) * dy) / length;
        };
        spans.emplace_back(std::min(t(p), t(q)), std::max(t(p), t(q)));
    }
    std::sort(spans.begin(), spans.end());
    long double reached = 0;
    for (const auto& [from, to] : spans) {
        if (from > reached) return false;
        reached = std::max(reached, to);
        if (reached >= 1) return true;
    }
    return false;
}

inline bool line_end(const Row& line, Point p) {
    const auto& path = *rings(line).front();
    return path.front() != path.back() && (p == path.front() || p == path.back());
}

// Covers(a, b), or Contains(a, b) when `strict`.
inline bool oracle(const Row& a, const Row& b, bool strict) {
    if (a.state != CUGEO_GEOMETRY_CUDA_NONEMPTY || b.state != CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
    if (!holds(box(a), box(b))) return false;
    if (b.family == 1) {
        const auto p = rings(b).front()->front();
        if (a.family == 1) return rings(a).front()->front() == p;
        if (areal(a)) {
            const auto location = classify_row(a, p);
            return strict ? location == 2 : location != 0;
        }
        bool on = false;
        for (const auto& [u, v] : segments(a)) on |= on_segment(p, u, v);
        return on && !(strict && line_end(a, p));
    }
    if (a.family == 1) return false;
    if (a.family == 2) {
        if (b.family != 2) return false;
        for (const auto& [u, v] : segments(b))
            if (!along(a, u, v)) return false;
        return true;
    }
    if (b.family == 2) {
        bool interior = false;
        for (const auto& [u, v] : segments(b)) {
            auto pieces = piece_midpoints(u, v);
            pieces.push_back(u);
            pieces.push_back(v);
            for (const auto& p : pieces) {
                const auto location = classify_row(a, p);
                if (location == 0) return false;
                interior |= location == 2;
            }
        }
        return !strict || interior;
    }
    const auto extent = box(b);
    for (double x = extent.xmin; x <= extent.xmax; x += 0.5)
        for (double y = extent.ymin; y <= extent.ymax; y += 0.5)
            if (classify_row(b, {x, y}) != 0 && classify_row(a, {x, y}) == 0) return false;
    return true;
}

// Apply the zero-length rule from contracts/region-pair-predicates.md.
inline Row as_point_if_zero_length(const Row& row) {
    if (row.family != 2 || row.state != CUGEO_GEOMETRY_CUDA_NONEMPTY) return row;
    const auto& path = *rings(row).front();
    for (const auto& p : path)
        if (p != path.front()) return row;
    return point(path.front().first, path.front().second);
}

// Whether two LineStrings' interiors meet: a collinear run of positive
// length, or a single common point that is an end of neither unclosed line.
inline bool line_interiors_meet(const Row& a, const Row& b) {
    for (const auto& [p, q] : segments(a))
        for (const auto& [u, v] : segments(b)) {
            if (!segment_contact(p, q, u, v)) continue;
            const bool collinear = orient(p, q, u) == 0 && orient(p, q, v) == 0;
            if (collinear && p != q && u != v) {
                // The overlap of two collinear segments: its length.
                const bool by_x = p.first != q.first;
                auto t = [&](Point w) { return by_x ? w.first : w.second; };
                const double lo = std::max(std::min(t(p), t(q)), std::min(t(u), t(v)));
                const double hi = std::min(std::max(t(p), t(q)), std::max(t(u), t(v)));
                if (hi > lo) return true;
            }
            // The single common point: a vertex on the other segment, or the
            // crossing point (then no vertex of a or b lies there unless it
            // is on both segments).
            std::vector<Point> at;
            for (const auto& w : {p, q})
                if (on_segment(w, u, v)) at.push_back(w);
            for (const auto& w : {u, v})
                if (on_segment(w, p, q)) at.push_back(w);
            if (at.empty()) {
                // A proper crossing: is an end of either line at it?
                bool end = false;
                for (const Row* line : {&a, &b}) {
                    const auto& path = *rings(*line).front();
                    if (path.front() == path.back()) continue;
                    for (const auto& w : {path.front(), path.back()})
                        end |= on_segment(w, p, q) && on_segment(w, u, v);
                }
                if (!end) return true;
                continue;
            }
            for (const auto& w : at)
                if (!line_end(a, w) && !line_end(b, w)) return true;
        }
    return false;
}

// Touches(a, b): the rows intersect and their interiors do not.
inline bool touches(const Row& left, const Row& right) {
    if (left.state != CUGEO_GEOMETRY_CUDA_NONEMPTY || right.state != CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
    const Row a = as_point_if_zero_length(left), b = as_point_if_zero_length(right);
    if (!reference_intersects(a, b)) return false;
    if (a.family == 1 && b.family == 1) return false;
    if (a.family == 1 || b.family == 1) {
        const auto& p = a.family == 1 ? a : b;
        const auto& other = a.family == 1 ? b : a;
        const auto at = rings(p).front()->front();
        return areal(other) ? classify_row(other, at) == 1 : line_end(other, at);
    }
    if (a.family == 2 && b.family == 2) return !line_interiors_meet(a, b);
    if (a.family == 2 || b.family == 2) {
        const auto& line = a.family == 2 ? a : b;
        const auto& region = a.family == 2 ? b : a;
        for (const auto& [u, v] : segments(line))
            for (const auto& p : piece_midpoints(u, v))
                if (classify_row(region, p) == 2) return false;
        return true;
    }
    // Cell centres inside both rows' boxes.
    double xmin = -INFINITY, ymin = -INFINITY, xmax = INFINITY, ymax = INFINITY;
    for (const Row* row : {&a, &b}) {
        const auto extent = box(*row);
        xmin = std::max(xmin, extent.xmin), ymin = std::max(ymin, extent.ymin);
        xmax = std::min(xmax, extent.xmax), ymax = std::min(ymax, extent.ymax);
    }
    for (double x = xmin + 0.5; x < xmax; x += 1)
        for (double y = ymin + 0.5; y < ymax; y += 1)
            if (classify_row(a, {x, y}) == 2 && classify_row(b, {x, y}) == 2) return false;
    return true;
}

inline bool qualifies(uint32_t operation, const Row& left, const Row& right) {
    switch (operation) {
        case CUGEO_GEOMETRY_CUDA_CONTAINS: return oracle(left, right, true);
        case CUGEO_GEOMETRY_CUDA_COVERS: return oracle(left, right, false);
        case CUGEO_GEOMETRY_CUDA_WITHIN: return oracle(right, left, true);
        default: return oracle(right, left, false);
    }
}

inline PairBag expected_pairs(uint32_t operation, const HostRegions& left, const HostRegions& right,
                       uint64_t offset, uint64_t count) {
    PairBag expected;
    for (uint64_t l = offset; l < offset + count; ++l)
        for (uint64_t r = 0; r < right.rows.size(); ++r)
            if (qualifies(operation, left.rows[l], right.rows[r])) expected.emplace(l, r);
    return expected;
}

}  // namespace region_pair_relation_model
