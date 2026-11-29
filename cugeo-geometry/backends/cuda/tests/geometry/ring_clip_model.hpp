// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: a host model of the overlay ring clip's contract
// (contracts/geometry-overlay.md, "Clip box"), computed from the stored
// ring P, the box C and the clipped ring Q alone with exact orientations:
// check() says whether Q is a clip of P to C, else the first property it
// breaks.
// - C without interior (empty, inverted, zero width or height, NaN side):
//   Q is empty.
// - Q1: Q is empty or k >= 3 points, closed (the last point q0's bits), no
//   two consecutive points equal (==).
// - Q2: the stored points in closed C appear in Q in stored order, bit for
//   bit (of consecutive equal ones the first), q0 is point 0 bit for bit
//   when it lies in C, and a stored segment with both ends in C and of
//   nonzero length is an edge of Q between those points of Q. A stored
//   point may instead be an equal point of Q it merged into: Q's closing
//   point, or, reached from outside C, q0 as point 0's image or the exit
//   of the segment that last left C, every stored point since outside C.
// - Q3, Q11: each point of Q lies in closed C (so is not NaN); a point
//   that is not a stored point (bit for bit) lies on a side line, and one
//   equal to a corner of C is that corner bit for bit.
// - Q4, Q5, Q8, Q9: read from q0, each edge of Q runs along one side line,
//   or is a piece of a stored segment in its direction whose ends are the
//   segment's ends, points on it, or crossings of a side line within delta
//   of the segment's exact crossing, delta = 16 eps (|v| + |v - r|) for the
//   computed ordinate v and r the nearer end's (the bound of one division
//   and one fused multiply-add from the nearer end); the segments of the
//   pieces increase (a segment has one piece at most); each segment that
//   meets C shrunk by a small margin has a piece.
// - Q7: at sample points of C's interior (near its corners and on a grid
//   over P's box), Q winds as P does, unless the point lies near P.
// A ring with a non-finite stored point, or a segment whose ordinate
// differences overflow, gets the checks that do not compute with its
// points (C, Q1, Q2, and Q3 but for a point with a NaN ordinate on a side
// line).
// Does not own: the code under test or its inputs.

#include "src/geometry/unbounded_orientation.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ring_clip_model {

struct Point {
    double x, y;
};
struct Box {
    double min_x, min_y, max_x, max_y;
};

inline bool same(Point a, Point b) { return a.x == b.x && a.y == b.y; }
inline bool identical(Point a, Point b) {
    return std::memcmp(&a.x, &b.x, 8) == 0 && std::memcmp(&a.y, &b.y, 8) == 0;
}
inline bool finite(Point p) { return std::isfinite(p.x) && std::isfinite(p.y); }

// The exact sign of the orientation of finite a, b, c (> 0: c left of ab):
// a floating filter, else the exact integer evaluation.
inline int orient(Point a, Point b, Point c) {
    const double l = (a.x - c.x) * (b.y - c.y), r = (a.y - c.y) * (b.x - c.x);
    const double det = l - r, size = std::fabs(l) + std::fabs(r);
    if (std::isfinite(det) && std::isfinite(size) && size > 1e-280 &&
        std::fabs(det) > 4e-16 * size)
        return det > 0 ? 1 : -1;
    return cugeo_geometry_cuda::geometry::orient_unbounded(a.x, a.y, b.x, b.y, c.x, c.y);
}

// What check() found, for callers that mutate Q.
struct Found {
    bool full = false;                // every check applied
    std::vector<int64_t> edge;        // per edge of Q: its segment, or -1 along a side line
    bool winds = false;               // P winds about a sample point of C
};

class Model {
  public:
    Model(const std::vector<Point>& stored, const Box& c) : p_(stored), c_(c) {
        n_ = p_.size();
        full_ = true;
        for (uint64_t j = 0; j + 1 < n_; ++j)
            if (!finite(p_[j])) full_ = false;
        for (uint64_t i = 0; full_ && i + 1 < n_; ++i) {
            const Point a = point(i), b = point(i + 1);
            if (!std::isfinite(b.x - a.x) || !std::isfinite(b.y - a.y)) full_ = false;
        }
    }

    std::string check(const std::vector<Point>& q, Found* found = nullptr) const {
        const uint64_t k = q.size();
        const bool open = c_.min_x < c_.max_x && c_.min_y < c_.max_y;
        if (!open) return k ? "Q is not empty for a box without interior" : "";
        if (found) found->full = full_;
        if (k) {
            if (k < 3) return "Q has " + std::to_string(k) + " points";
            if (!identical(q[k - 1], q[0])) return "Q is not closed by q0's bits";
            for (uint64_t t = 0; t + 1 < k; ++t)
                if (same(q[t], q[t + 1])) return "points " + at(t) + " and the next are equal";
        }
        if (std::string e = vertices(q); !e.empty()) return e;
        for (uint64_t t = 0; t < k; ++t) {
            const Point v = q[t];
            const bool nan_on_side = !full_ && (std::isnan(v.x) || std::isnan(v.y)) && on_side(v);
            if (!nan_on_side && !in_c(v)) return "point " + at(t) + " lies outside C";
        }
        if (k) {
            std::unordered_set<std::pair<uint64_t, uint64_t>, Hash> points;
            for (uint64_t j = 0; j + 1 < n_; ++j) points.insert(key(p_[j]));
            for (uint64_t t = 0; t < k; ++t)
                if (!points.count(key(q[t]))) {
                    if (!on_side(q[t]))
                        return "point " + at(t) + " is neither a stored point nor on a side";
                    for (const Point corner :
                         {Point{c_.min_x, c_.min_y}, Point{c_.max_x, c_.min_y},
                          Point{c_.max_x, c_.max_y}, Point{c_.min_x, c_.max_y}})
                        if (same(q[t], corner) && !identical(q[t], corner))
                            return "point " + at(t) + " is a corner of C without its bits";
                }
        }
        if (!full_) return "";
        if (std::string e = pieces(q, found); !e.empty()) return e;
        return winding(q, found);
    }

    Point point(uint64_t j) const { return p_[j + 1 == n_ ? 0 : j]; }
    uint64_t segments() const { return n_ >= 2 ? n_ - 1 : 0; }

  private:
    static std::string at(uint64_t t) { return std::to_string(t); }

    bool in_c(Point v) const {
        return c_.min_x <= v.x && v.x <= c_.max_x && c_.min_y <= v.y && v.y <= c_.max_y;
    }
    bool on_x_side(double x) const { return x == c_.min_x || x == c_.max_x; }
    bool on_y_side(double y) const { return y == c_.min_y || y == c_.max_y; }
    bool on_side(Point v) const { return on_x_side(v.x) || on_y_side(v.y); }
    // A point's bits.
    static std::pair<uint64_t, uint64_t> key(Point v) {
        uint64_t x = 0, y = 0;
        std::memcpy(&x, &v.x, 8);
        std::memcpy(&y, &v.y, 8);
        return {x, y};
    }
    static std::pair<uint64_t, uint64_t> edge_key(Point a, Point b) {
        const auto ka = key(a), kb = key(b);
        return {ka.first * 0x9E3779B97F4A7C15ull ^ ka.second, kb.first * 0xC2B2AE3D27D4EB4Full ^ kb.second};
    }
    struct Hash {
        size_t operator()(const std::pair<uint64_t, uint64_t>& k) const {
            return std::hash<uint64_t>()(k.first * 0x9E3779B97F4A7C15ull ^ k.second);
        }
    };

    // Q2.
    std::string vertices(const std::vector<Point>& q) const {
        const uint64_t k = q.size();
        // Stored points 0..n-1 in C (point n - 1 read as point 0), a run
        // of equal ones once; run[j]: the kept point of stored point j's run.
        std::vector<uint64_t> kept, run(n_, 0);
        for (uint64_t j = 0; j < n_ && n_ >= 2; ++j) {
            const Point v = point(j);
            if (!in_c(v)) continue;
            if (kept.empty() || !same(point(kept.back()), v)) kept.push_back(j);
            run[j] = kept.back();
        }
        if (k == 0) {
            for (uint64_t e = 1; e < kept.size(); ++e)
                if (!same(point(kept[e]), point(kept[0])))
                    return "Q is empty though stored points " + at(kept[0]) + " and " +
                           at(kept[e]) + " lie in C";
            return "";
        }
        if (in_c(point(0)) && !identical(q[0], point(0))) return "q0 is not point 0 though it lies in C";
        // Each kept point's place in Q.
        std::vector<uint64_t> place(n_, 0);
        uint64_t t = 0, previous = 0;
        for (uint64_t j : kept) {
            uint64_t f = t;
            while (f < k && !identical(q[f], point(j))) ++f;
            if (f == k) {
                f = t;
                while (f < k && !same(q[f], point(j))) ++f;
                if (f == k || !merged(q, f, previous, j))
                    return "stored point " + at(j) +
                           " in C is missing, out of order or without its bits";
            }
            place[j] = f;
            t = f + 1;
            previous = j;
        }
        // A stored segment in C is an edge of Q bit for bit, each end with
        // its own bits or its run's point's in Q.
        std::unordered_set<std::pair<uint64_t, uint64_t>, Hash> edges;
        for (uint64_t e = 0; e + 1 < k; ++e) edges.insert(edge_key(q[e], q[e + 1]));
        for (uint64_t j = 0; j + 1 < n_; ++j) {
            const Point a = point(j), b = point(j + 1);
            if (!in_c(a) || !in_c(b) || same(a, b)) continue;
            bool edge = false;
            for (const Point x : {a, q[place[run[j]]]})
                for (const Point y : {b, q[place[run[j + 1]]]})
                    edge = edge || edges.count(edge_key(x, y));
            if (!edge) return "stored segment " + at(j) + " in C is not an edge of Q";
        }
        return "";
    }

    // Whether q[f], equal to stored point j but not its bits, is the point
    // j merged into: q0 (point 0's image: q0 is point 0 when that lies in
    // C), the closing point, or, with every stored point since the ring
    // last left C outside it, the exit of the segment that left (on it,
    // on a side line it crosses outward there).
    bool merged(const std::vector<Point>& q, uint64_t f, uint64_t previous, uint64_t j) const {
        if (f == 0 || f + 1 == q.size()) return true;
        for (uint64_t end = j; end > previous + 1; --end) {
            const Point a = point(end - 2), b = point(end - 1);
            // A stored point in C between (a repeat of one kept before
            // included): j is not reached from the exit.
            if (in_c(b)) return false;
            if (!finite(a) || !finite(b) || !(in_c(a) || touches(a, b, c_))) continue;
            const Point e = q[f];
            bool computed = false;
            return on(a, b, e, computed) &&
                   ((e.x == c_.min_x && b.x < e.x) || (e.x == c_.max_x && b.x > e.x) ||
                    (e.y == c_.min_y && b.y < e.y) || (e.y == c_.max_y && b.y > e.y));
        }
        return false;
    }

    // Segment ab meets closed box r (exact; finite a, b).
    static bool touches(Point a, Point b, const Box& r) {
        if (!(std::max(a.x, b.x) >= r.min_x && std::min(a.x, b.x) <= r.max_x &&
              std::max(a.y, b.y) >= r.min_y && std::min(a.y, b.y) <= r.max_y))
            return false;
        bool left = false, right = false;
        for (Point k : {Point{r.min_x, r.min_y}, Point{r.max_x, r.min_y}, Point{r.max_x, r.max_y},
                        Point{r.min_x, r.max_y}}) {
            const int o = orient(a, b, k);
            if (o == 0) return true;
            left |= o > 0;
            right |= o < 0;
        }
        return left && right;
    }

    // The bound of a computed ordinate v interpolated from ends of
    // ordinates ra and rb.
    static double delta(double v, double ra, double rb) {
        return 16 * DBL_EPSILON * (std::fabs(v) + std::min(std::fabs(v - ra), std::fabs(v - rb))) +
               16 * DBL_TRUE_MIN;
    }

    // Whether e is the crossing of segment ab with a side line within
    // delta along it.
    bool crossing(Point a, Point b, Point e) const {
        auto near = [&](Point lo, Point hi) {
            const int s = orient(a, b, lo), t = orient(a, b, hi);
            return s == 0 || t == 0 || s != t;
        };
        if (on_x_side(e.x) && std::min(a.x, b.x) <= e.x && e.x <= std::max(a.x, b.x) && a.x != b.x) {
            const double d = delta(e.y, a.y, b.y);
            if (near({e.x, std::nextafter(e.y - d, -DBL_MAX)}, {e.x, std::nextafter(e.y + d, DBL_MAX)}))
                return true;
        }
        if (on_y_side(e.y) && std::min(a.y, b.y) <= e.y && e.y <= std::max(a.y, b.y) && a.y != b.y) {
            const double d = delta(e.x, a.x, b.x);
            if (near({std::nextafter(e.x - d, -DBL_MAX), e.y}, {std::nextafter(e.x + d, DBL_MAX), e.y}))
                return true;
        }
        return false;
    }

    // Whether e lies on segment ab: an end, a point of it, or a crossing.
    bool on(Point a, Point b, Point e, bool& computed) const {
        computed = false;
        if (same(e, a) || same(e, b)) return true;
        if (std::min(a.x, b.x) <= e.x && e.x <= std::max(a.x, b.x) && std::min(a.y, b.y) <= e.y &&
            e.y <= std::max(a.y, b.y) && orient(a, b, e) == 0)
            return true;
        computed = true;
        return on_side(e) && crossing(a, b, e);
    }

    bool piece(uint64_t i, Point e1, Point e2) const {
        const Point a = point(i), b = point(i + 1);
        if (same(a, b)) return false;
        // Every accepted end lies within the segment's box grown by delta.
        const double gx = delta(std::max(std::fabs(a.x), std::fabs(b.x)), 0, 0),
                     gy = delta(std::max(std::fabs(a.y), std::fabs(b.y)), 0, 0);
        for (Point e : {e1, e2})
            if (e.x < std::min(a.x, b.x) - 2 * gx || e.x > std::max(a.x, b.x) + 2 * gx ||
                e.y < std::min(a.y, b.y) - 2 * gy || e.y > std::max(a.y, b.y) + 2 * gy)
                return false;
        bool c1 = false, c2 = false;
        if (!on(a, b, e1, c1) || !on(a, b, e2, c2)) return false;
        // long double: no overflow at binary64's range.
        using L = long double;
        const L dot = (L(e2.x) - L(e1.x)) * (L(b.x) - L(a.x)) + (L(e2.y) - L(e1.y)) * (L(b.y) - L(a.y));
        if (dot > 0) return true;
        // Two computed crossings within their bounds of each other.
        return c1 && c2 && std::fabs(e2.x - e1.x) <= 2 * delta(e1.x, a.x, b.x) + 2 * delta(e2.x, a.x, b.x) &&
               std::fabs(e2.y - e1.y) <= 2 * delta(e1.y, a.y, b.y) + 2 * delta(e2.y, a.y, b.y);
    }

    // Segment ab meets the interior of box r (exact).
    static bool meets(Point a, Point b, const Box& r) {
        if (!(std::max(a.x, b.x) > r.min_x && std::min(a.x, b.x) < r.max_x &&
              std::max(a.y, b.y) > r.min_y && std::min(a.y, b.y) < r.max_y))
            return false;
        if (a.x == b.x || a.y == b.y) return true;
        bool left = false, right = false;
        for (Point k : {Point{r.min_x, r.min_y}, Point{r.max_x, r.min_y}, Point{r.max_x, r.max_y},
                        Point{r.min_x, r.max_y}}) {
            const int o = orient(a, b, k);
            left |= o > 0;
            right |= o < 0;
        }
        return left && right;
    }

    // The scale of P and C's finite sides.
    double scale() const {
        double s = 0;
        for (double v : {c_.min_x, c_.min_y, c_.max_x, c_.max_y})
            if (std::isfinite(v)) s = std::max(s, std::fabs(v));
        for (uint64_t j = 0; j + 1 < n_; ++j) s = std::max({s, std::fabs(p_[j].x), std::fabs(p_[j].y)});
        return s;
    }

    // Q4, Q5, Q8, Q9.
    std::string pieces(const std::vector<Point>& q, Found* found) const {
        const uint64_t k = q.size(), m = segments();
        std::vector<uint8_t> covered(m, 0);
        uint64_t cur = 0;
        for (uint64_t t = 0; t + 1 < k; ++t) {
            const Point e1 = q[t], e2 = q[t + 1];
            if ((e1.x == e2.x && on_x_side(e1.x)) || (e1.y == e2.y && on_y_side(e1.y))) {
                if (found) found->edge.push_back(-1);
                continue;
            }
            uint64_t i = cur;
            while (i < m && !piece(i, e1, e2)) ++i;
            if (i == m)
                return "edge " + at(t) + " is neither along a side nor a piece of segment " +
                       at(cur) + " or a later one";
            cur = i + 1;
            covered[i] = 1;
            if (found) found->edge.push_back(int64_t(i));
        }
        const double margin = 1e-9 * scale();
        const Box inner{c_.min_x + margin, c_.min_y + margin, c_.max_x - margin, c_.max_y - margin};
        if (!(inner.min_x < inner.max_x && inner.min_y < inner.max_y)) return "";
        for (uint64_t i = 0; i < m; ++i)
            if (!covered[i] && !same(point(i), point(i + 1)) && meets(point(i), point(i + 1), inner))
                return "segment " + at(i) + " meets C but has no piece in Q";
        return "";
    }

    // The winding number about z of the closed polyline v (finite points).
    template <class At>
    static int64_t winding_of(uint64_t edges, At at_point, Point z) {
        int64_t w = 0;
        for (uint64_t i = 0; i < edges; ++i) {
            const Point a = at_point(i), b = at_point(i + 1);
            if (a.y <= z.y) {
                if (b.y > z.y && orient(a, b, z) > 0) ++w;
            } else if (b.y <= z.y && orient(a, b, z) < 0) {
                --w;
            }
        }
        return w;
    }

    static double distance(Point z, Point a, Point b) {
        using L = long double;
        const L dx = L(b.x) - a.x, dy = L(b.y) - a.y, l = dx * dx + dy * dy;
        L t = l > 0 ? ((L(z.x) - a.x) * dx + (L(z.y) - a.y) * dy) / l : 0;
        t = std::clamp(t, L(0), L(1));
        return double(std::hypot(L(z.x) - (a.x + t * dx), L(z.y) - (a.y + t * dy)));
    }

    // Q7.
    std::string winding(const std::vector<Point>& q, Found* found) const {
        const uint64_t m = segments(), k = q.size();
        if (m == 0) return "";
        std::vector<Point> samples;
        const double w = c_.max_x - c_.min_x, h = c_.max_y - c_.min_y;
        if (std::isfinite(w) && std::isfinite(h)) {
            for (int i = 0; i < 4; ++i) {
                const double fx = i == 0 || i == 3 ? 1e-3 : 1 - 1e-3, fy = i < 2 ? 1e-3 : 1 - 1e-3;
                samples.push_back({c_.min_x + fx * w, c_.min_y + fy * h});
            }
        }
        if (m + k < 20000) {
            Box b{INFINITY, INFINITY, -INFINITY, -INFINITY};
            for (uint64_t j = 0; j < m; ++j) {
                b = {std::min(b.min_x, p_[j].x), std::min(b.min_y, p_[j].y),
                     std::max(b.max_x, p_[j].x), std::max(b.max_y, p_[j].y)};
            }
            const Box g{std::max(b.min_x, c_.min_x), std::max(b.min_y, c_.min_y),
                        std::min(b.max_x, c_.max_x), std::min(b.max_y, c_.max_y)};
            const int grid = 5;
            for (int i = 0; i < grid && g.min_x < g.max_x && g.min_y < g.max_y; ++i)
                for (int j = 0; j < grid; ++j) {
                    const Point z{g.min_x + (g.max_x - g.min_x) * (i + 0.5) / grid,
                                  g.min_y + (g.max_y - g.min_y) * (j + 0.37) / grid};
                    if (c_.min_x < z.x && z.x < c_.max_x && c_.min_y < z.y && z.y < c_.max_y)
                        samples.push_back(z);
                }
        }
        const double margin = 1e-9 * scale();
        for (const Point z : samples) {
            if (!finite(z) || !(c_.min_x < z.x && z.x < c_.max_x && c_.min_y < z.y && z.y < c_.max_y))
                continue;
            const int64_t wp = winding_of(m, [&](uint64_t i) { return point(i); }, z);
            const int64_t wq = k ? winding_of(k - 1, [&](uint64_t t) { return q[t]; }, z) : 0;
            if (found && wp) found->winds = true;
            if (wp == wq) continue;
            bool near = false;
            for (uint64_t i = 0; i < m && !near; ++i) {
                const double d = distance(z, point(i), point(i + 1));
                near = !(d > margin);
            }
            if (!near)
                return "Q winds " + std::to_string(wq) + " times about a point of C that P winds " +
                       std::to_string(wp) + " times about";
        }
        return "";
    }

    const std::vector<Point>& p_;
    Box c_;
    uint64_t n_ = 0;
    bool full_ = true;
};

inline std::string check(const std::vector<Point>& stored, const Box& c, const std::vector<Point>& q,
                         Found* found = nullptr) {
    return Model(stored, c).check(q, found);
}

}  // namespace ring_clip_model
