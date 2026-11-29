// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the exact rational oracle of the distance and ring-membership units
// (contracts/distance-pairs.md, "The value"). Every finite binary64 input is
// taken as the dyadic rational it denotes and every decision is made on
// unbounded integers: point equality, a point on a closed segment, two
// closed segments meeting, ring location by nonzero winding, the part-pair
// intersection of the separating-ring rules, and the squared distances of
// point/point, point/segment and segment/segment candidates. `meets` grades a
// published candidate against the contract's bound 2^-48 E + 2^-511.
// Host only; inputs must be finite unless a function states otherwise.

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace exact_distance {

// A signed integer of unbounded size: magnitude in 32-bit limbs, least
// significant first, without leading zero limbs.
class Integer {
public:
    Integer() = default;
    explicit Integer(uint64_t magnitude, bool negative = false) {
        while (magnitude) {
            limbs_.push_back(uint32_t(magnitude));
            magnitude >>= 32;
        }
        negative_ = negative && !limbs_.empty();
    }

    int sign() const { return limbs_.empty() ? 0 : negative_ ? -1 : 1; }
    Integer negated() const {
        Integer r = *this;
        r.negative_ = !r.limbs_.empty() && !negative_;
        return r;
    }

    unsigned bit_length() const {
        if (limbs_.empty()) return 0;
        unsigned top = 32;
        while (!(limbs_.back() >> (top - 1))) --top;
        return unsigned(32 * (limbs_.size() - 1)) + top;
    }

    unsigned trailing_zeros() const {
        unsigned count = 0;
        for (uint32_t limb : limbs_) {
            if (limb) return count + unsigned(__builtin_ctz(limb));
            count += 32;
        }
        return count;
    }

    Integer shifted_left(unsigned bits) const {
        if (limbs_.empty()) return *this;
        Integer r;
        r.negative_ = negative_;
        r.limbs_.assign(bits / 32, 0);
        const unsigned s = bits % 32;
        uint32_t carry = 0;
        for (uint32_t limb : limbs_) {
            r.limbs_.push_back(s ? (limb << s) | carry : limb);
            carry = s ? limb >> (32 - s) : 0;
        }
        if (carry) r.limbs_.push_back(carry);
        return r;
    }

    // Exact only when the low `bits` bits are zero.
    Integer shifted_right(unsigned bits) const {
        Integer r;
        r.negative_ = negative_;
        const size_t whole = bits / 32;
        const unsigned s = bits % 32;
        for (size_t i = whole; i < limbs_.size(); ++i) {
            const uint64_t next = i + 1 < limbs_.size() ? limbs_[i + 1] : 0;
            r.limbs_.push_back(uint32_t(((uint64_t(limbs_[i]) | (next << 32)) >> s)));
        }
        r.trim();
        return r;
    }

    // The top 64 bits of the magnitude and the shift that restores them.
    std::pair<uint64_t, int> top() const {
        const unsigned length = bit_length();
        const unsigned drop = length > 64 ? length - 64 : 0;
        const Integer high = shifted_right(drop);
        uint64_t value = 0;
        for (size_t i = high.limbs_.size(); i-- > 0;) value = (value << 32) | high.limbs_[i];
        return {value, int(drop)};
    }

    friend Integer operator+(const Integer& a, const Integer& b) {
        if (a.negative_ == b.negative_) {
            Integer r = add_magnitudes(a, b);
            r.negative_ = a.negative_ && !r.limbs_.empty();
            return r;
        }
        const int order = compare_magnitudes(a, b);
        if (order == 0) return Integer();
        Integer r = order > 0 ? subtract_magnitudes(a, b) : subtract_magnitudes(b, a);
        r.negative_ = (order > 0 ? a.negative_ : b.negative_) && !r.limbs_.empty();
        return r;
    }
    friend Integer operator-(const Integer& a, const Integer& b) { return a + b.negated(); }
    friend Integer operator*(const Integer& a, const Integer& b) {
        if (a.limbs_.empty() || b.limbs_.empty()) return Integer();
        Integer r;
        r.limbs_.assign(a.limbs_.size() + b.limbs_.size(), 0);
        for (size_t i = 0; i < a.limbs_.size(); ++i) {
            uint64_t carry = 0;
            for (size_t j = 0; j < b.limbs_.size(); ++j) {
                const uint64_t t = uint64_t(a.limbs_[i]) * b.limbs_[j] + r.limbs_[i + j] + carry;
                r.limbs_[i + j] = uint32_t(t);
                carry = t >> 32;
            }
            r.limbs_[i + b.limbs_.size()] = uint32_t(carry);
        }
        r.trim();
        r.negative_ = a.negative_ != b.negative_;
        return r;
    }
    friend int compare(const Integer& a, const Integer& b) { return (a - b).sign(); }

private:
    void trim() {
        while (!limbs_.empty() && !limbs_.back()) limbs_.pop_back();
        if (limbs_.empty()) negative_ = false;
    }
    static int compare_magnitudes(const Integer& a, const Integer& b) {
        if (a.limbs_.size() != b.limbs_.size()) return a.limbs_.size() < b.limbs_.size() ? -1 : 1;
        for (size_t i = a.limbs_.size(); i-- > 0;)
            if (a.limbs_[i] != b.limbs_[i]) return a.limbs_[i] < b.limbs_[i] ? -1 : 1;
        return 0;
    }
    static Integer add_magnitudes(const Integer& a, const Integer& b) {
        Integer r;
        const size_t n = std::max(a.limbs_.size(), b.limbs_.size());
        uint64_t carry = 0;
        for (size_t i = 0; i < n; ++i) {
            const uint64_t t = uint64_t(i < a.limbs_.size() ? a.limbs_[i] : 0) +
                               (i < b.limbs_.size() ? b.limbs_[i] : 0) + carry;
            r.limbs_.push_back(uint32_t(t));
            carry = t >> 32;
        }
        if (carry) r.limbs_.push_back(uint32_t(carry));
        return r;
    }
    // |a| - |b| for |a| > |b|.
    static Integer subtract_magnitudes(const Integer& a, const Integer& b) {
        Integer r;
        int64_t borrow = 0;
        for (size_t i = 0; i < a.limbs_.size(); ++i) {
            int64_t t = int64_t(a.limbs_[i]) - (i < b.limbs_.size() ? b.limbs_[i] : 0) - borrow;
            borrow = t < 0;
            if (t < 0) t += int64_t(1) << 32;
            r.limbs_.push_back(uint32_t(t));
        }
        r.trim();
        return r;
    }

    bool negative_ = false;
    std::vector<uint32_t> limbs_;
};

// m * 2^e, with m odd or zero.
struct Dyadic {
    Integer m;
    int e = 0;

    static Dyadic of(double value) {
        uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        const bool negative = bits >> 63;
        const int biased = int((bits >> 52) & 0x7ff);
        uint64_t significand = bits & ((uint64_t(1) << 52) - 1);
        int exponent = -1074;
        if (biased) {
            significand |= uint64_t(1) << 52;
            exponent = biased - 1075;
        }
        return normal({Integer(significand, negative), exponent});
    }

    static Dyadic power(int exponent) { return {Integer(1), exponent}; }

    int sign() const { return m.sign(); }

    static Dyadic normal(Dyadic x) {
        if (!x.m.sign()) return {Integer(), 0};
        const unsigned zeros = x.m.trailing_zeros();
        if (zeros) x.m = x.m.shifted_right(zeros), x.e += int(zeros);
        return x;
    }

    friend Dyadic operator+(const Dyadic& a, const Dyadic& b) {
        if (!a.sign()) return b;
        if (!b.sign()) return a;
        if (a.e <= b.e) return normal({a.m + b.m.shifted_left(unsigned(b.e - a.e)), a.e});
        return normal({a.m.shifted_left(unsigned(a.e - b.e)) + b.m, b.e});
    }
    friend Dyadic operator-(const Dyadic& a, const Dyadic& b) { return a + Dyadic{b.m.negated(), b.e}; }
    friend Dyadic operator*(const Dyadic& a, const Dyadic& b) {
        return normal({a.m * b.m, a.e + b.e});
    }
    friend int compare(const Dyadic& a, const Dyadic& b) { return (a - b).sign(); }

    // x ~= mantissa * 2^exponent with mantissa in [0.5, 1), relative error
    // below 2^-52. Zero gives {0, 0}.
    std::pair<double, int> approximate() const {
        if (!sign()) return {0., 0};
        const auto [high, drop] = m.top();
        int exponent = 0;
        const double mantissa = std::frexp(double(high), &exponent);
        return {sign() < 0 ? -mantissa : mantissa, exponent + drop + e};
    }
};

// sqrt(x) for x >= 0, rounded outward by more than its approximation error:
// a lower bound when `upper` is false, else an upper bound.
inline Dyadic sqrt_bound(const Dyadic& x, bool upper) {
    if (!x.sign()) return {};
    auto [mantissa, exponent] = x.approximate();
    if (exponent % 2) mantissa *= 2., exponent -= 1;
    const double root = std::sqrt(mantissa) * (upper ? 1. + 0x1p-49 : 1. - 0x1p-49);
    Dyadic r = Dyadic::of(root);
    r.e += exponent / 2;
    return r;
}

inline Dyadic square(const Dyadic& x) { return x * x; }

struct Point {
    double x, y;
};

inline bool finite(Point p) { return std::isfinite(p.x) && std::isfinite(p.y); }
inline bool equal(Point p, Point q) { return p.x == q.x && p.y == q.y; }

// sign((B - A) x (P - A)): +1 when P is left of A->B.
inline int orientation(Point a, Point b, Point p) {
    const Dyadic ax = Dyadic::of(a.x), ay = Dyadic::of(a.y);
    return compare((Dyadic::of(b.x) - ax) * (Dyadic::of(p.y) - ay),
                   (Dyadic::of(b.y) - ay) * (Dyadic::of(p.x) - ax));
}

inline bool between(double v, double a, double b) {
    return (a <= v && v <= b) || (b <= v && v <= a);
}

// P on the closed segment [A, B] (A == B: P == A).
inline bool on_segment(Point p, Point a, Point b) {
    return between(p.x, a.x, b.x) && between(p.y, a.y, b.y) && orientation(a, b, p) == 0;
}

// The closed segments [A, B] and [C, D] share a point.
inline bool segments_meet(Point a, Point b, Point c, Point d) {
    if (on_segment(a, c, d) || on_segment(b, c, d) || on_segment(c, a, b) || on_segment(d, a, b))
        return true;
    const int oc = orientation(a, b, c), od = orientation(a, b, d);
    const int oa = orientation(c, d, a), ob = orientation(c, d, b);
    return oc * od < 0 && oa * ob < 0;
}

// A squared distance num / den, den > 0.
struct Square {
    Dyadic num, den;
};

inline Dyadic norm2(Point p, Point q) {
    return square(Dyadic::of(p.x) - Dyadic::of(q.x)) + square(Dyadic::of(p.y) - Dyadic::of(q.y));
}

inline int compare(const Square& a, const Square& b) {
    return compare(a.num * b.den, b.num * a.den);
}

inline Square point_point2(Point p, Point q) { return {norm2(p, q), Dyadic::power(0)}; }

// The squared distance from P to the closed segment [A, B].
inline Square point_segment2(Point p, Point a, Point b) {
    const Dyadic ex = Dyadic::of(b.x) - Dyadic::of(a.x), ey = Dyadic::of(b.y) - Dyadic::of(a.y);
    const Dyadic sx = Dyadic::of(p.x) - Dyadic::of(a.x), sy = Dyadic::of(p.y) - Dyadic::of(a.y);
    const Dyadic length2 = square(ex) + square(ey);
    const Dyadic t = sx * ex + sy * ey;
    if (!length2.sign() || t.sign() <= 0) return point_point2(p, a);
    if (compare(t, length2) >= 0) return point_point2(p, b);
    return {square(ex * sy - ey * sx), length2};
}

inline Square segment_segment2(Point a, Point b, Point c, Point d) {
    if (segments_meet(a, b, c, d)) return {Dyadic(), Dyadic::power(0)};
    Square best = point_segment2(a, c, d);
    for (const Square& s : {point_segment2(b, c, d), point_segment2(c, a, b), point_segment2(d, a, b)})
        if (compare(s, best) < 0) best = s;
    return best;
}

// Squared local extents of the contract's candidates.
inline Dyadic extent2(Point p, Point q) { return norm2(p, q); }
inline Dyadic extent2(Point p, Point a, Point b) {
    const Dyadic u = norm2(p, a), v = norm2(p, b);
    return compare(u, v) >= 0 ? u : v;
}
inline Dyadic extent2(Point a, Point b, Point c, Point d) {
    Dyadic best = norm2(a, c);
    for (const Dyadic& v : {norm2(a, d), norm2(b, c), norm2(b, d)})
        if (compare(v, best) > 0) best = v;
    return best;
}

// Whether `published` meets the candidate contract for the true squared
// distance `d2` and squared extent `e2`: +0 exactly when d2 is zero, else
// positive and within k * 2^-53 * E + 2^-511 of sqrt(d2) (k = 32 is the
// contract's 2^-48 E). The bound is applied through a lower bound of E, so
// a pass is a pass for the exact bound.
inline bool meets(double published, const Square& d2, const Dyadic& e2, int k = 32) {
    if (std::isnan(published) || std::signbit(published) || std::isinf(published)) return false;
    if (!d2.num.sign()) return published == 0.;
    if (!(published > 0.)) return false;
    const Dyadic tolerance =
        Dyadic{Integer(uint64_t(k)), -53} * sqrt_bound(e2, false) + Dyadic::power(-511);
    const Dyadic value = Dyadic::of(published);
    if (compare(d2.num, square(value + tolerance) * d2.den) > 0) return false;
    const Dyadic low = value - tolerance;
    return low.sign() <= 0 || compare(square(low) * d2.den, d2.num) <= 0;
}

// The band within which a reference's published distance may differ from
// the exact distance, for a pair whose largest finite coordinate magnitude is
// `scale`: 2^-45 scale + 2^-510.
inline double reference_band(double scale) { return 0x1p-45 * scale + 0x1p-510; }

// A candidate that left the accumulator unchanged must have d + tau >= FLT_MAX.
inline bool may_leave(const Square& d2, const Dyadic& e2) {
    const Dyadic tolerance =
        Dyadic{Integer(32), -53} * sqrt_bound(e2, true) + Dyadic::power(-511);
    const Dyadic floor = Dyadic::of(double(FLT_MAX)) - tolerance;
    return floor.sign() <= 0 || compare(d2.num, square(floor) * d2.den) >= 0;
}

// The fixed-lattice clause: published >= (1 - 3u) d.
inline bool lattice_holds(double published, const Square& d2) {
    const Dyadic shave = Dyadic::power(0) - Dyadic{Integer(3), -53};
    return compare(square(Dyadic::of(published)) * d2.den, square(shave) * d2.num) >= 0;
}

enum class Location { outside, boundary, inside };

// The winding number of a ring's edges about a P that no edge holds: upward
// edges crossing the horizontal through P with P strictly left, less downward
// ones with P strictly right, each edge's y-range half open at its top.
inline long long winding_number(const std::vector<Point>& ring, Point p) {
    long long winding = 0;
    for (size_t i = 0; i + 1 < ring.size(); ++i) {
        const Point a = ring[i], b = ring[i + 1];
        if (a.y <= p.y) {
            if (b.y > p.y && orientation(a, b, p) > 0) ++winding;
        } else if (b.y <= p.y && orientation(a, b, p) < 0) {
            --winding;
        }
    }
    return winding;
}

// P against a ring (vertex list, closed when first == last): boundary on an
// edge of nonzero length, else inside at a nonzero winding number of a
// closed ring, else outside.
inline Location locate(const std::vector<Point>& ring, Point p) {
    for (size_t i = 0; i + 1 < ring.size(); ++i)
        if (!equal(ring[i], ring[i + 1]) && on_segment(p, ring[i], ring[i + 1]))
            return Location::boundary;
    const bool closed = !ring.empty() && equal(ring.front(), ring.back());
    return closed && winding_number(ring, p) ? Location::inside : Location::outside;
}

// One part: a point (one sequence of one vertex), a line (one sequence) or
// a polygon (shell, then holes).
struct Part {
    enum Kind { point, line, polygon } kind;
    std::vector<std::vector<Point>> rings;
};

inline bool sequence_holds(const std::vector<Point>& q, Point p) {
    if (q.size() == 1) return equal(q[0], p);
    for (size_t i = 0; i + 1 < q.size(); ++i)
        if (on_segment(p, q[i], q[i + 1])) return true;
    return false;
}

inline bool sequences_meet(const std::vector<Point>& s, const std::vector<Point>& t) {
    if (s.empty() || t.empty()) return false;
    if (s.size() == 1) return sequence_holds(t, s[0]);
    if (t.size() == 1) return sequence_holds(s, t[0]);
    for (size_t i = 0; i + 1 < s.size(); ++i)
        for (size_t j = 0; j + 1 < t.size(); ++j)
            if (segments_meet(s[i], s[i + 1], t[j], t[j + 1])) return true;
    return false;
}

// The first ring of polygon `g`, from `first`, whose closed region holds P;
// g.rings.size() when none does.
inline size_t first_holding(const Part& g, size_t first, Point p) {
    for (size_t h = first; h < g.rings.size(); ++h)
        if (locate(g.rings[h], p) != Location::outside) return h;
    return g.rings.size();
}

// Whether two parts intersect under the separating-ring rules (exact for
// every finite input; the closed-set intersection for OGC-valid polygons).
inline bool parts_meet(const Part& a, const Part& b) {
    if (a.rings.empty() || a.rings[0].empty() || b.rings.empty() || b.rings[0].empty())
        return false;
    if (a.kind != Part::polygon && b.kind != Part::polygon)
        return sequences_meet(a.rings[0], b.rings[0]);
    if (a.kind != Part::polygon || b.kind != Part::polygon) {
        const Part& g = a.kind == Part::polygon ? a : b;
        const Part& other = a.kind == Part::polygon ? b : a;
        const Point v = other.rings[0][0];
        if (locate(g.rings[0], v) == Location::outside)
            return sequences_meet(other.rings[0], g.rings[0]);
        const size_t h = first_holding(g, 1, v);
        return h == g.rings.size() || sequences_meet(other.rings[0], g.rings[h]);
    }
    const Point x1 = a.rings[0][0], x2 = b.rings[0][0];
    if (locate(b.rings[0], x1) == Location::outside && locate(a.rings[0], x2) == Location::outside)
        return sequences_meet(a.rings[0], b.rings[0]);
    const size_t h1 = first_holding(a, 1, x2);
    if (h1 != a.rings.size()) return sequences_meet(a.rings[h1], b.rings[0]);
    const size_t h2 = first_holding(b, 1, x1);
    if (h2 != b.rings.size()) return sequences_meet(a.rings[0], b.rings[h2]);
    return true;
}

inline bool rows_meet(const std::vector<Part>& a, const std::vector<Part>& b) {
    for (const Part& p : a)
        for (const Part& q : b)
            if (parts_meet(p, q)) return true;
    return false;
}

}  // namespace exact_distance
