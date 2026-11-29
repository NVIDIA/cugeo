// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: host fixtures shared by the tests of indexed distance operations
// (region-pair ST_DWithin, fixed-k nearest): an uploaded geometry with its
// prepared index, seeded random rows of every indexable family with NULL and
// EMPTY rows, a seeded Point-layout column, and the unpruned
// cugeo_geometry_cuda_measure_distance_pairs_device accumulator of every cross pair.
// Does not own: any test case.

#include "distance_pairs_fixture.hpp"
#include "region_pair_cursor_fixture.hpp"
#include "row_ordinal_index.hpp"

#include <cfloat>
#include <cmath>
#include <limits>
#include <random>

namespace indexed_distance {

namespace rp = region_pair_fixture;
namespace dt = distance_test;
using rp::Row;

// One uploaded geometry and its prepared index.
struct Side {
    dt::Geometry geometry;
    cugeo_geometry_cuda_index* index = nullptr;
    uint64_t rows = 0;
    std::vector<uint8_t> nonempty;
    // VALUES group keys; empty keys the index by row ordinal.
    std::vector<int64_t> keys;
    std::vector<uint8_t> key_valid;
    Side() = default;
    Side(Side&& other) noexcept
        : geometry(std::move(other.geometry)), index(other.index), rows(other.rows),
          nonempty(std::move(other.nonempty)), keys(std::move(other.keys)),
          key_valid(std::move(other.key_valid)) {
        other.index = nullptr;
    }
    ~Side() { cugeo_geometry_cuda_index_release(index); }
};

inline void prepare(dt::Fixture& f, Side& side) {
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    if (side.keys.empty()) {
        rp::call(row_ordinal_index::prepare(f.context, side.geometry.value, &side.index, nullptr,
                                            &diagnostic),
                 diagnostic, "index prepare");
        return;
    }
    auto keys = rp::descriptor<cugeo_geometry_cuda_group_keys>();
    keys.values = side.keys.data();
    keys.validity = side.key_valid.data();
    keys.rows = side.rows;
    keys.version_hi = 501;
    keys.version_lo = 503;
    rp::call(cugeo_geometry_cuda_index_prepare(f.context, side.geometry.value, &keys, &side.index, nullptr,
                                 &diagnostic),
             diagnostic, "index prepare");
}

inline Side upload(dt::Fixture& f, const rp::HostRegions& regions, std::vector<int64_t> keys = {},
            std::vector<uint8_t> key_valid = {}) {
    Side side;
    side.geometry = f.upload(regions.geometry());
    side.rows = regions.rows.size();
    for (const auto& row : regions.rows) side.nonempty.push_back(row.state == CUGEO_GEOMETRY_CUDA_NONEMPTY);
    side.keys = std::move(keys);
    side.key_valid = std::move(key_valid);
    prepare(f, side);
    return side;
}

// The index of `side`'s rows `chosen` only (cugeo_geometry_cuda_index_prepare_selected):
// pairs keep the original row IDs.
inline cugeo_geometry_cuda_index* prepare_selected(dt::Fixture& f, const Side& side,
                                     const std::vector<uint64_t>& chosen) {
    dt::Device rows = dt::device_copy(chosen);
    auto selection = rp::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    selection.count = chosen.size();
    selection.rows = static_cast<const uint64_t*>(rows.pointer);
    selection.rows_bytes = chosen.size() * sizeof(uint64_t);
    selection.cuda_context = f.native;
    selection.device_ordinal = f.ordinal;
    selection.producer_stream = reinterpret_cast<CUstream>(f.stream);
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* mask = nullptr;
    rp::call(cugeo_geometry_cuda_region_selection_create_device(f.context, side.geometry.value, &selection,
                                                  &mask, nullptr, &diagnostic),
             diagnostic, "region selection");
    cugeo_geometry_cuda_index* index = nullptr;
    const auto status = row_ordinal_index::prepare_selected(f.context, side.geometry.value, mask,
                                                            &index, nullptr, nullptr, &diagnostic);
    cugeo_geometry_cuda_result_release(mask);
    rp::call(status, diagnostic, "selected index prepare");
    return index;
}

// A seeded Point-layout column on [0, 64)^2 with NULL and EMPTY rows (no
// index until prepare).
inline Side point_side(dt::Fixture& f, std::mt19937_64& rng, std::size_t count,
                       std::uint64_t version) {
    std::uniform_real_distribution<double> unit(0, 64);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> xy;
    std::vector<uint8_t> states, dimensions;
    for (std::size_t i = 0; i < count; ++i) {
        const uint8_t state = i % 17 == 3 ? CUGEO_GEOMETRY_CUDA_NULL : i % 19 == 5 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NONEMPTY;
        const bool present = state == CUGEO_GEOMETRY_CUDA_NONEMPTY;
        xy.insert(xy.end(), {present ? unit(rng) : state == CUGEO_GEOMETRY_CUDA_EMPTY ? nan : 0.0,
                             present ? unit(rng) : state == CUGEO_GEOMETRY_CUDA_EMPTY ? nan : 0.0, 0.0, 0.0});
        states.push_back(state);
        dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    }
    auto desc = rp::descriptor<cugeo_geometry_cuda_geometry_desc>();
    desc.kind = CUGEO_GEOMETRY_CUDA_POINT;
    desc.rows = desc.vertices = states.size();
    desc.coordinate_stride_bytes = 32;
    desc.coordinates = xy.data();
    desc.coordinates_bytes = xy.size() * sizeof(double);
    desc.states = states.data();
    desc.dimensions = dimensions.data();
    desc.states_bytes = desc.dimensions_bytes = states.size();
    desc.identity = {version, 29, version, 29, CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 4326};
    Side points;
    points.geometry = f.upload(desc);
    points.rows = states.size();
    for (const auto state : states) points.nonempty.push_back(state == CUGEO_GEOMETRY_CUDA_NONEMPTY);
    return points;
}

// The unpruned accumulator of every (left i, right j) pair, row-major, in the
// SQL argument order the flag names; FLT_MAX where ST_Distance is NULL for two
// nonempty rows, NaN where a row is NULL or EMPTY.
struct Accumulators {
    uint64_t right_rows = 0;
    std::vector<double> values[2];  // [right_first]
    double at(uint64_t i, uint64_t j, bool right_first) const {
        return values[right_first][i * right_rows + j];
    }
};

inline Accumulators accumulators(dt::Fixture& f, const Side& left, const Side& right) {
    Accumulators out;
    out.right_rows = right.rows;
    const auto count = left.rows * right.rows;
    dt::Pairs pairs;
    pairs.count = count;
    pairs.left_rows.emplace();
    pairs.right_rows.emplace();
    for (uint64_t i = 0; i < left.rows; ++i)
        for (uint64_t j = 0; j < right.rows; ++j) {
            pairs.left_rows->push_back(i);
            pairs.right_rows->push_back(j);
        }
    for (int order = 0; order < 2; ++order) {
        auto p = pairs;
        if (order) std::swap(p.left_rows, p.right_rows);
        const auto measured = order ? f.run(right.geometry.value, left.geometry.value, p)
                                    : f.run(left.geometry.value, right.geometry.value, p);
        dt::check(measured.status, f.diagnostic);
        auto& values = out.values[order];
        values.resize(count);
        for (uint64_t i = 0; i < left.rows; ++i)
            for (uint64_t j = 0; j < right.rows; ++j) {
                const auto k = i * right.rows + j;
                values[k] = !(left.nonempty[i] && right.nonempty[j])
                                ? std::numeric_limits<double>::quiet_NaN()
                            : measured.valid[k] ? measured.distances[k]
                                                : double(FLT_MAX);
            }
    }
    return out;
}

// Rows of every indexable family on [0, 64)^2 with eighth-unit jitter, and
// some NULL and EMPTY rows.
inline std::vector<Row> random_rows(std::mt19937_64& rng, std::size_t count) {
    std::uniform_real_distribution<double> unit(0, 1);
    std::uniform_int_distribution<int> kind(0, 11);
    auto at = [&] { return std::floor(unit(rng) * 512) / 8 + unit(rng) * 1e-3; };
    std::vector<Row> rows;
    for (std::size_t i = 0; i < count; ++i) {
        switch (kind(rng)) {
            case 0: rows.push_back(rp::point(at(), at())); break;
            case 1:
            case 2: {
                rp::Ring line{{at(), at()}};
                const auto n = 1 + int(unit(rng) * 5);
                for (int v = 0; v < n; ++v)
                    line.emplace_back(line.back().first + unit(rng) * 6 - 3,
                                      line.back().second + unit(rng) * 6 - 3);
                rows.push_back(rp::linestring(line));
                break;
            }
            case 3:
            case 4:
            case 5: {
                const auto x = at(), y = at(), w = 0.25 + unit(rng) * 4,
                           h = 0.25 + unit(rng) * 4;
                rows.push_back(rp::polygon(rp::rectangle(x, y, x + w, y + h)));
                break;
            }
            case 6: {
                const auto x = at(), y = at();
                rows.push_back(rp::polygon(rp::rectangle(x, y, x + 6, y + 6),
                                           {rp::rectangle(x + 1, y + 1, x + 5, y + 5)}));
                break;
            }
            case 7: {
                // A triangle with a skew edge: segment metrics round.
                const auto x = at(), y = at();
                rows.push_back(rp::polygon(
                    {{x, y}, {x + 3.3, y + 0.7}, {x + 1.1, y + 2.9}, {x, y}}));
                break;
            }
            case 8:
            case 9: {
                const auto x = at(), y = at();
                rows.push_back(rp::multipolygon(
                    {rp::rectangle(x, y, x + 1, y + 1),
                     rp::rectangle(x + 4.5, y + 0.5, x + 6, y + 2.25)}));
                break;
            }
            case 10:
                rows.push_back(unit(rng) < 0.5 ? rp::null_polygon() : rp::empty_polygon());
                break;
            default:
                rows.push_back(unit(rng) < 0.5 ? rp::null_linestring() : rp::empty_linestring());
                break;
        }
    }
    return rows;
}

}  // namespace indexed_distance
