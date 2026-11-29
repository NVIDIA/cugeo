// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: generated test rows that do not depend on the platform's random
// generators: noisy stars, zigzag lines, random walks, rows with NaN and
// infinite coordinates, and the polygon and line geometries that wrap them.
// Does not own: fixtures from files (buffer_fixture.hpp) or any assertion.

#include "buffer_fixture.hpp"
#include "splitmix.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace generated_rows {

using namespace buffer_fixture;

inline Geometry polygon(Ring ring) {
    ring.push_back(ring.front());
    Geometry g;
    g.family = 3;
    g.parts.push_back({ring});
    return g;
}

inline Geometry line(const Ring& points) {
    Geometry g;
    g.family = 2;
    g.parts.push_back({points});
    return g;
}

inline Geometry star(int n, uint64_t seed) {
    Random random{seed};
    Ring ring;
    for (int i = 0; i < n; ++i) {
        const double r = 10.0 + random.range(-0.5, 0.5), t = 2.0 * M_PI * i / n;
        ring.push_back({r * std::cos(t), r * std::sin(t)});
    }
    return polygon(ring);
}

inline Geometry zigzag(int n, uint64_t seed) {
    Random random{seed};
    Ring points;
    for (int i = 0; i < n; ++i) points.push_back({random.next(), random.next()});
    return line(points);
}

inline Geometry walk(int n, uint64_t seed) {
    Random random{seed};
    Ring points{{0.0, 0.0}};
    for (int i = 1; i < n; ++i)
        points.push_back({points.back().x + random.range(-1, 1), points.back().y + random.range(-1, 1)});
    return line(points);
}

// Rows with a NaN or infinite coordinate: in a polygon ring (inside, at its
// first and closing vertex), in a line, and as a point.
inline std::vector<Geometry> non_finite_rows() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<Geometry> rows;
    for (int k = 0; k < 3; ++k) {
        Geometry g = star(40, 31 + k);
        auto& ring = g.parts[0][0];
        if (k == 0) ring[7].x = nan;
        if (k == 1) ring[11].y = inf;
        if (k == 2) ring.front() = ring.back() = {nan, nan};
        rows.push_back(g);
    }
    Ring w;
    for (int i = 0; i < 60; ++i) w.push_back({0.01 * i, 0.02 * (i % 2)});
    Ring v = w;
    w[30].x = nan;
    v[20] = {-inf, 1.0};
    rows.push_back(line(w));
    rows.push_back(line(v));
    rows.push_back(Geometry{1, {{Ring{{nan, 1.0}}}}});
    rows.push_back(Geometry{1, {{Ring{{inf, 2.0}}}}});
    return rows;
}

}  // namespace generated_rows
