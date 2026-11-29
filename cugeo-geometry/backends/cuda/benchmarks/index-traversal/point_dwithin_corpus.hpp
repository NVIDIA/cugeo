// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Seeded draws agree across hosts; contraction and libm can change the
// last bits of derived floating-point coordinates.

#include "cost_corpus.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace point_dwithin_corpus {

using cost_corpus::kExtent;
using generated_rows::Random;

constexpr uint64_t kClusters = 64;
constexpr double kSigma = kExtent / 100;
constexpr double kTau = 6.283185307179586;

struct Cell {
    uint64_t n = 0, q = 0;
    double radius_sides = 0;
    bool clustered = false, nulls = false;

    std::string distribution() const { return clustered ? "clustered" : "uniform"; }
    std::string name() const {
        return "n" + std::to_string(n) + "/q" + std::to_string(q) + "/r" +
               std::to_string(radius_sides) + "/" + distribution() + (nulls ? "/nulls" : "");
    }
};

struct Data {
    cost_corpus::Column regions;
    std::vector<double> xy;
    std::vector<uint8_t> states, dimensions;
    double median_side = 0, radius = 0;

    cugeo_geometry_cuda_geometry_desc points(uint64_t version) const {
        auto out = region_pair_fixture::descriptor<cugeo_geometry_cuda_geometry_desc>();
        out.kind = CUGEO_GEOMETRY_CUDA_POINT;
        out.rows = out.vertices = states.size();
        out.coordinate_stride_bytes = 32;
        out.coordinates = xy.data();
        out.coordinates_bytes = xy.size() * sizeof(double);
        out.states = states.data();
        out.dimensions = dimensions.data();
        out.states_bytes = out.dimensions_bytes = states.size();
        out.identity = {version, 29, version, 29, CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 4326};
        return out;
    }
};

inline Data generate(const Cell& cell) {
    if (cell.n == 0 || cell.q == 0) throw std::invalid_argument("a cell needs Points and Regions");
    Data d;
    Random r{cost_corpus::seed_of(cell.name())};
    const double side = kExtent / std::sqrt(double(cell.n));
    std::vector<double> sides;
    sides.reserve(cell.n);
    for (uint64_t i = 0; i < cell.n; ++i) {
        const auto c = cost_corpus::uniform(r);
        d.regions.row(3, {{cost_corpus::jittered_box(r, c, side)}});
        const auto& b = d.regions.boxes.back();
        sides.push_back((b.xmax - b.xmin + b.ymax - b.ymin) / 2);
    }
    std::nth_element(sides.begin(), sides.begin() + sides.size() / 2, sides.end());
    d.median_side = sides[sides.size() / 2];
    d.radius = cell.radius_sides * d.median_side;
    std::vector<cost_corpus::Point> centers;
    if (cell.clustered)
        for (uint64_t k = 0; k < kClusters; ++k) {
            const double x = r.range(0.1 * kExtent, 0.9 * kExtent);
            const double y = r.range(0.1 * kExtent, 0.9 * kExtent);
            centers.emplace_back(x, y);
        }
    d.xy.reserve(cell.q * 4);
    for (uint64_t i = 0; i < cell.q; ++i) {
        cost_corpus::Point p;
        if (cell.clustered) {
            const auto& c = centers[std::min<uint64_t>(uint64_t(r.next() * kClusters), kClusters - 1)];
            const double u = 1 - r.next(), v = r.next();
            const double radial = kSigma * std::sqrt(-2 * std::log(u));
            p = {c.first + radial * std::cos(kTau * v), c.second + radial * std::sin(kTau * v)};
        } else
            p = cost_corpus::uniform(r);
        const uint8_t state = !cell.nulls          ? CUGEO_GEOMETRY_CUDA_NONEMPTY
                              : i % 17 == 3        ? CUGEO_GEOMETRY_CUDA_NULL
                              : i % 19 == 5        ? CUGEO_GEOMETRY_CUDA_EMPTY
                                                   : CUGEO_GEOMETRY_CUDA_NONEMPTY;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        if (state == CUGEO_GEOMETRY_CUDA_NONEMPTY) d.xy.insert(d.xy.end(), {p.first, p.second, 0, 0});
        else if (state == CUGEO_GEOMETRY_CUDA_EMPTY) d.xy.insert(d.xy.end(), {nan, nan, 0, 0});
        else d.xy.insert(d.xy.end(), {0, 0, 0, 0});
        d.states.push_back(state);
        d.dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
    return d;
}

inline std::vector<std::pair<uint64_t, uint64_t>> oracle(const Data& d) {
    std::vector<std::pair<uint64_t, uint64_t>> out;
    for (uint64_t i = 0; i < d.states.size(); ++i) {
        if (d.states[i] != CUGEO_GEOMETRY_CUDA_NONEMPTY) continue;
        const double x = d.xy[4 * i], y = d.xy[4 * i + 1];
        for (uint64_t j = 0; j < d.regions.boxes.size(); ++j) {
            const auto& b = d.regions.boxes[j];
            const double dx = std::max({b.xmin - x, 0.0, x - b.xmax});
            const double dy = std::max({b.ymin - y, 0.0, y - b.ymax});
            if (std::sqrt(dx * dx + dy * dy) <= d.radius) out.emplace_back(i, j);
        }
    }
    return out;
}

inline std::vector<Cell> grid(const std::string& name) {
    std::vector<uint64_t> ns, qs;
    bool nulls = false;
    if (name == "smoke") {
        ns = {uint64_t{1} << 12};
        qs = {(uint64_t{1} << 10) + 3, (uint64_t{1} << 13) + 1};
        nulls = true;
    } else if (name == "full") {
        for (int e = 16; e <= 22; e += 2) ns.push_back(uint64_t{1} << e);
        qs.push_back(uint64_t{1} << 10);
        for (int e = 12; e <= 20; ++e) qs.push_back(uint64_t{1} << e);
        qs.push_back(uint64_t{1} << 22);
    } else
        throw std::invalid_argument("unknown grid '" + name + "'");
    std::vector<Cell> out;
    for (const auto n : ns)
        for (const auto q : qs)
            for (const double radius : {0.1, 0.5, 2.0})
                for (const bool clustered : {false, true}) out.push_back({n, q, radius, clustered, nulls});
    return out;
}

}  // namespace point_dwithin_corpus
