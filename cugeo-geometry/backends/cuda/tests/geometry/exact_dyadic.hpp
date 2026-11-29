// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: exact dyadic arithmetic for host test models. A finite binary64 is an
// integer times a power of two, so sums, differences and products of them are
// exact as a sign, a big-integer magnitude and a binary exponent; signs and
// comparisons of such values are exact. Inputs are finite.
// Does not own: the code under test or its models (the suites that include
// this).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace exact_dyadic {

using Mag = std::vector<uint32_t>;

inline void trim(Mag& a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}

inline int compare(const Mag& a, const Mag& b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (size_t i = a.size(); i-- > 0;)
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
}

inline Mag shifted(const Mag& a, int bits) {
    Mag out(size_t(bits / 32), 0u);
    const int part = bits % 32;
    uint32_t carry = 0;
    for (const uint32_t word : a) {
        const uint64_t v = (uint64_t(word) << part) | carry;
        out.push_back(uint32_t(v));
        carry = uint32_t(v >> 32);
    }
    out.push_back(carry);
    trim(out);
    return out;
}

inline Mag sum(const Mag& a, const Mag& b) {
    Mag out(std::max(a.size(), b.size()) + 1, 0u);
    uint64_t carry = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        const uint64_t v = carry + (i < a.size() ? a[i] : 0u) + (i < b.size() ? b[i] : 0u);
        out[i] = uint32_t(v);
        carry = v >> 32;
    }
    trim(out);
    return out;
}

// a - b for a >= b.
inline Mag difference(const Mag& a, const Mag& b) {
    Mag out(a.size(), 0u);
    int64_t borrow = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const int64_t v = int64_t(a[i]) - (i < b.size() ? int64_t(b[i]) : 0) - borrow;
        borrow = v < 0;
        out[i] = uint32_t(v + (borrow << 32));
    }
    trim(out);
    return out;
}

inline Mag product(const Mag& a, const Mag& b) {
    Mag out(a.size() + b.size(), 0u);
    for (size_t i = 0; i < a.size(); ++i) {
        uint64_t carry = 0;
        for (size_t j = 0; j < b.size(); ++j) {
            const uint64_t v = uint64_t(a[i]) * b[j] + out[i + j] + carry;
            out[i + j] = uint32_t(v);
            carry = v >> 32;
        }
        out[i + b.size()] = uint32_t(carry);
    }
    trim(out);
    return out;
}

// sign * magnitude * 2^exponent.
struct Exact {
    int sign = 0;
    Mag magnitude;
    int exponent = 0;
};

inline Exact exact(double v) {
    Exact out;
    if (v == 0.0) return out;
    int e = 0;
    const uint64_t m = uint64_t(std::ldexp(std::frexp(std::fabs(v), &e), 53));
    out.sign = v < 0.0 ? -1 : 1;
    out.magnitude = {uint32_t(m), uint32_t(m >> 32)};
    trim(out.magnitude);
    out.exponent = e - 53;
    return out;
}

inline Exact operator-(Exact a) {
    a.sign = -a.sign;
    return a;
}

inline Exact operator+(const Exact& a, const Exact& b) {
    if (a.sign == 0) return b;
    if (b.sign == 0) return a;
    const int e = std::min(a.exponent, b.exponent);
    const Mag x = shifted(a.magnitude, a.exponent - e), y = shifted(b.magnitude, b.exponent - e);
    Exact out;
    out.exponent = e;
    if (a.sign == b.sign) {
        out.sign = a.sign;
        out.magnitude = sum(x, y);
        return out;
    }
    const int order = compare(x, y);
    if (order == 0) return Exact{};
    out.sign = order > 0 ? a.sign : b.sign;
    out.magnitude = order > 0 ? difference(x, y) : difference(y, x);
    return out;
}

inline Exact operator-(const Exact& a, const Exact& b) { return a + (-b); }

inline Exact operator*(const Exact& a, const Exact& b) {
    if (a.sign == 0 || b.sign == 0) return Exact{};
    return {a.sign * b.sign, product(a.magnitude, b.magnitude), a.exponent + b.exponent};
}

inline Exact magnitude_of(Exact a) {
    a.sign = a.sign != 0;
    return a;
}

// A value with the leading bits of a, for reports only.
inline double approximate(const Exact& a) {
    double v = 0.0;
    const size_t n = a.magnitude.size();
    for (size_t i = n; i-- > 0 && i + 3 >= n;)
        v += std::ldexp(double(a.magnitude[i]), int(32 * i) + a.exponent);
    return a.sign * v;
}

// (a - o) x (b - o).
inline Exact cross(double ox, double oy, double ax, double ay, double bx, double by) {
    return (exact(ax) - exact(ox)) * (exact(by) - exact(oy)) -
           (exact(ay) - exact(oy)) * (exact(bx) - exact(ox));
}

}  // namespace exact_dyadic
