// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the differential and contract tests of the keyless Point x Point
// ST_DWithin join (cugeo_geometry_cuda_point_grid_* / cugeo_geometry_cuda_point_dwithin_join_cursor_*)
// against an independent brute-force host oracle of the Point/Point
// accumulator (contracts/distance-pairs.md). Does not own: the kernels or the provider.
#include "cugeo/geometry/cuda/api.h"
#include "point_dwithin_srid_cases.hpp"

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

template <class T>
T desc() {
    T value = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(T);
    return value;
}
void need(bool value, const std::string& why) {
    if (!value) throw std::runtime_error(why);
}
void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status) throw std::runtime_error(diagnostic.message);
}

struct Context {
    cugeo_geometry_cuda_context* p = nullptr;
    ~Context() { cugeo_geometry_cuda_context_release(p); }
};
struct Geometry {
    cugeo_geometry_cuda_geometry* p = nullptr;
    ~Geometry() { cugeo_geometry_cuda_geometry_release(p); }
};
struct Grid {
    cugeo_geometry_cuda_point_grid* p = nullptr;
    ~Grid() { cugeo_geometry_cuda_point_grid_release(p); }
};
struct Cursor {
    cugeo_geometry_cuda_point_dwithin_join_cursor* p = nullptr;
    ~Cursor() { cugeo_geometry_cuda_point_dwithin_join_cursor_release(p); }
};
struct Result {
    cugeo_geometry_cuda_result* p = nullptr;
    ~Result() { cugeo_geometry_cuda_result_release(p); }
};

struct Point {
    double x = 0, y = 0;
    uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
};
using Pairs = std::vector<std::pair<uint64_t, uint64_t>>;

void make_context(Context& out, uint64_t output_rows = 1u << 22) {
    auto options = desc<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.owned_device_bytes = 1ull << 30;

    options.host_output_bytes = 8ull << 20;
    options.output_rows = output_rows;
    options.point_tile = 1024;
    options.work_per_launch = 64;
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &out.p, &diagnostic), diagnostic);
}

void upload(cugeo_geometry_cuda_context* c, const std::vector<Point>& rows, int srid, uint64_t id,
            Geometry& out, const std::vector<int32_t>& labels = {}) {
    need(labels.empty() || labels.size() == rows.size(), "label extent");
    std::vector<double> coordinates;
    std::vector<uint8_t> states, dimensions(rows.size(), CUGEO_GEOMETRY_CUDA_XY);
    for (const auto& row : rows) {
        coordinates.insert(coordinates.end(), {row.x, row.y, 0.0, 0.0});
        states.push_back(row.state);
    }
    auto input = desc<cugeo_geometry_cuda_geometry_desc>();
    input.kind = CUGEO_GEOMETRY_CUDA_POINT;
    input.rows = input.vertices = rows.size();
    input.coordinate_stride_bytes = 32;
    input.coordinates = coordinates.empty() ? nullptr : coordinates.data();
    input.coordinates_bytes = coordinates.size() * sizeof(double);
    input.states = states.empty() ? nullptr : states.data();
    input.states_bytes = states.size();
    input.dimensions = dimensions.empty() ? nullptr : dimensions.data();
    input.dimensions_bytes = dimensions.size();
    input.identity.hi = input.identity.assurance_hi = id;
    input.identity.lo = input.identity.assurance_lo = id + 1;
    input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    input.identity.srid = srid;
    if (!labels.empty()) {
        input.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        input.row_srid = labels.data();
        input.row_srid_bytes = labels.size() * sizeof(int32_t);
    }
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_geometry_upload(c, &input, &out.p, &diagnostic), diagnostic);
}

cugeo_geometry_cuda_point_grid_request grid_request(uint64_t first, uint64_t count, double radius,
                                      bool valid = true) {
    auto request = desc<cugeo_geometry_cuda_point_grid_request>();
    request.first_row = first;
    request.row_count = count;
    request.radius = desc<cugeo_geometry_cuda_radius_desc>();
    request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    request.radius.count = 1;
    request.radius.scalar_validity = valid ? 1 : 0;
    request.radius.scalar_value = valid ? radius : 0;
    return request;
}

// The Point/Point DWithin accumulator, independently in host binary64: the
// FLT_MAX sentinel when a coordinate is NaN or infinite; else sqrt(dx*dx +
// dy*dy) with each operation rounded, taken on dx and dy scaled by 2^600 and
// scaled back when the sum is below DBL_MIN, +0 exactly for IEEE-equal
// Points, and the sentinel when that is not below it.
bool oracle_match(const Point& a, const Point& b, double radius) {
    if (a.state != CUGEO_GEOMETRY_CUDA_NONEMPTY || b.state != CUGEO_GEOMETRY_CUDA_NONEMPTY) return false;
    double best = double(FLT_MAX);
    for (const double c : {a.x, a.y, b.x, b.y})
        if (!std::isfinite(c)) return radius >= best;
    volatile double dx = b.x - a.x, dy = b.y - a.y;
    const auto square = [&] {
        volatile double xx = dx * dx, yy = dy * dy;
        volatile double sum = xx + yy;
        return double(sum);
    };
    const bool small = square() < DBL_MIN;
    if (small) dx = dx * 0x1p600, dy = dy * 0x1p600;
    double distance = std::sqrt(square()) * (small ? 0x1p-600 : 1.);
    if (a.x == b.x && a.y == b.y) distance = 0;
    if (best - distance > 0) best = distance;
    return radius >= best;
}

Pairs oracle(const std::vector<Point>& left, uint64_t lf, uint64_t ln,
             const std::vector<Point>& right, uint64_t rf, uint64_t rn, double radius,
             bool valid) {
    Pairs out;
    if (!valid) return out;
    for (uint64_t i = lf; i < lf + ln; ++i)
        for (uint64_t j = rf; j < rf + rn; ++j)
            if (oracle_match(left[i], right[j], radius)) out.emplace_back(i, j);
    std::sort(out.begin(), out.end());
    return out;
}

struct Run {
    Pairs pairs;
    uint64_t pages = 0;
    cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
    std::string message;
};

// Joins left[lf, lf+ln) with right[rf, rf+rn), gridding `grid_left` side.
Run join(cugeo_geometry_cuda_context* c, cugeo_geometry_cuda_geometry* left, uint64_t lf, uint64_t ln,
         cugeo_geometry_cuda_geometry* right, uint64_t rf, uint64_t rn, double radius, bool valid,
         bool grid_left, uint64_t capacity) {
    Run run;
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    Grid grid;
    auto prepare = grid_left ? grid_request(lf, ln, radius, valid)
                             : grid_request(rf, rn, radius, valid);
    check(cugeo_geometry_cuda_point_grid_prepare(c, grid_left ? left : right, &prepare, &grid.p, nullptr,
                                   &diagnostic),
          diagnostic);
    auto request = desc<cugeo_geometry_cuda_point_dwithin_join_request>();
    request.grid_side = grid_left ? CUGEO_GEOMETRY_CUDA_POINT_GRID_LEFT : CUGEO_GEOMETRY_CUDA_POINT_GRID_RIGHT;
    request.first_row = grid_left ? rf : lf;
    request.row_count = grid_left ? rn : ln;
    Cursor cursor;
    run.status = cugeo_geometry_cuda_point_dwithin_join_cursor_create(c, grid.p, grid_left ? right : left,
                                                         &request, &cursor.p, nullptr,
                                                         &diagnostic);
    if (run.status) {
        run.message = diagnostic.message;
        return run;
    }
    for (;;) {
        need(run.pages < 10'000'000, "cursor termination");
        Result page;
        check(cugeo_geometry_cuda_point_dwithin_join_cursor_next(cursor.p, capacity, &page.p, nullptr,
                                                   &diagnostic),
              diagnostic);
        ++run.pages;
        auto info = desc<cugeo_geometry_cuda_result_info>();
        check(cugeo_geometry_cuda_result_get_info(page.p, &info, &diagnostic), diagnostic);
        need(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_PAIRS && info.length <= capacity, "page kind/capacity");
        std::vector<uint64_t> l(info.length), r(info.length);
        if (info.length)
            check(cugeo_geometry_cuda_result_copy_pairs_host(page.p, l.data(), r.data(), info.length,
                                               &diagnostic),
                  diagnostic);
        for (uint64_t k = 0; k < info.length; ++k) run.pairs.emplace_back(l[k], r[k]);
        auto state = desc<cugeo_geometry_cuda_point_dwithin_join_cursor_info>();
        check(cugeo_geometry_cuda_point_dwithin_join_cursor_get_info(cursor.p, &state, &diagnostic),
              diagnostic);
        if (state.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
            need(state.completed_probe_rows == request.row_count, "completed probe rows");
            need(state.emitted_rows == run.pairs.size(), "emitted rows");
            break;
        }
        need(state.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE, "active cursor");
    }
    std::sort(run.pairs.begin(), run.pairs.end());
    return run;
}

std::vector<Point> random_points(std::mt19937_64& rng, uint64_t n, double extent,
                                 bool adversarial) {
    std::uniform_real_distribution<double> uniform(-extent, extent);
    std::uniform_int_distribution<int> pick(0, 99);
    std::vector<Point> out(n);
    for (auto& p : out) {
        p.x = uniform(rng);
        p.y = uniform(rng);
        if (!adversarial) continue;
        const int k = pick(rng);
        if (k < 5) p.state = CUGEO_GEOMETRY_CUDA_NULL;
        else if (k < 9) { p.state = CUGEO_GEOMETRY_CUDA_EMPTY; p.x = p.y = 0; }
        // Finite extremes overflow the distance, and a NaN or infinite
        // coordinate makes it NaN (the FLT_MAX sentinel either way).
        else if (k < 11) p.x = DBL_MAX;
        else if (k < 12) p.y = -DBL_MAX;
        else if (k < 13) { p.x = 4.9e-324; p.y = -4.9e-324; }
        else if (k < 14) { p.x = 1e300; p.y = -1e300; }
        else if (k < 15) p.x = std::numeric_limits<double>::quiet_NaN();
        else if (k < 16) p.y = std::numeric_limits<double>::infinity();
        else if (k < 17) { p.x = -std::numeric_limits<double>::infinity(); p.y = std::numeric_limits<double>::quiet_NaN(); }
        else if (k < 24) { p.x = 0.25; p.y = -0.5; }  // a dense duplicate cell
        else if (k < 28) { p.x = std::round(p.x); p.y = std::round(p.y); }  // cell corners
    }
    return out;
}

void differential(bool quick) {
    Context c;
    make_context(c);
    std::mt19937_64 rng(20261002);
    uint64_t cases = 0;
    for (const bool adversarial : {false, true}) {
        if (quick && !adversarial) continue;
        for (const double extent : {1.0, 1000.0}) {
            if (quick && extent != 1.0) continue;
            auto lp = random_points(rng, 700, extent, adversarial);
            auto rp = random_points(rng, 500, extent, adversarial);
            Geometry left, right;
            upload(c.p, lp, 4326, 100 + cases, left);
            upload(c.p, rp, 4326, 200 + cases, right);
            const double radii[] = {0.0, -0.0, extent * 1e-3, extent * 0.05, 1.0,
                                    extent * 3, double(FLT_MAX) * 0.5, double(FLT_MAX),
                                    std::numeric_limits<double>::infinity(),
                                    std::numeric_limits<double>::quiet_NaN()};
            for (const double radius : radii) {
                for (const bool grid_left : {false, true}) {
                    for (const uint64_t capacity : {uint64_t{1}, uint64_t{7}, uint64_t{1000},
                                                    uint64_t{1} << 20}) {
                        const uint64_t lf = capacity == 7 ? 13 : 0;
                        const uint64_t ln = capacity == 7 ? 400 : lp.size();
                        const uint64_t rf = capacity == 7 ? 50 : 0;
                        const uint64_t rn = capacity == 7 ? 300 : rp.size();
                        const auto expected = oracle(lp, lf, ln, rp, rf, rn, radius, true);
                        // Tiny pages on a large bag only cost time: at most ~64 pages.
                        const auto page = std::max<uint64_t>(capacity, expected.size() / 64);
                        const auto got = join(c.p, left.p, lf, ln, right.p, rf, rn, radius,
                                              true, grid_left, page);
                        need(got.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "differential status " + got.message);
                        if (got.pairs != expected) {
                            throw std::runtime_error(
                                "differential mismatch: radius " + std::to_string(radius) +
                                " extent " + std::to_string(extent) + " grid_left " +
                                std::to_string(grid_left) + " capacity " +
                                std::to_string(capacity) + " got " +
                                std::to_string(got.pairs.size()) + " expected " +
                                std::to_string(expected.size()));
                        }
                        ++cases;
                    }
                }
            }
        }
    }
    std::cout << "differential cases " << cases << "\n";
}

// A self join over one geometry (same handle on both sides), dense duplicates
// so one probe's matches span many pages.
void self_join_dense(bool quick) {
    Context c;
    make_context(c);
    std::vector<Point> points;
    for (int i = 0; i < (quick ? 200 : 1200); ++i) points.push_back({1.5, 2.5});
    for (int i = 0; i < 300; ++i) points.push_back({1.5 + i * 1e-6, 2.5});
    Geometry g;
    upload(c.p, points, 0, 900, g);
    for (const uint64_t capacity : {uint64_t{999}, uint64_t{4096}, uint64_t{1} << 22}) {
        const double radius = 1e-4;
        const auto expected = oracle(points, 0, points.size(), points, 0, points.size(), radius,
                                     true);
        const auto got = join(c.p, g.p, 0, points.size(), g.p, 0, points.size(), radius, true,
                              true, capacity);
        need(got.status == CUGEO_GEOMETRY_CUDA_SUCCESS && got.pairs == expected, "dense self join");
        need(capacity != 999 || got.pages > expected.size() / 999, "dense pages");
    }
    std::cout << "dense self join pairs " << points.size() << "\n";
}

void per_value_radius() {
    Context context;
    make_context(context);
    for (const auto& captured : nan_srid::cases) {
        Geometry left, right;
        upload(context.p, std::vector<Point>(captured.left.size(), {1, 2}), 0, 101,
               left, captured.left);
        upload(context.p, std::vector<Point>(captured.right.size(), {1, 2}), 0, 201,
               right, captured.right);
        for (bool grid_left : {false, true}) {
            const auto run = join(context.p, left.p, 0, captured.left.size(), right.p, 0,
                                  captured.right.size(), captured.radius, true, grid_left, 1);
            const auto expected = !captured.sqlstate ? CUGEO_GEOMETRY_CUDA_SUCCESS
                : captured.radius < 0 ? CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS : CUGEO_GEOMETRY_CUDA_CRS_MISMATCH;
            need(run.status == expected, std::string{captured.name} + ": " + run.message);
            if (!captured.sqlstate)
                need(run.pairs.size() == size_t(captured.rows), captured.name);
            else if (expected == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH) {
                bool witness = false;
                for (auto l : captured.left) for (auto r : captured.right) {
                    if (l == r) continue;
                    const auto ordered = "(Point, " + std::to_string(l) + ") != (Point, " +
                                         std::to_string(r) + ")";
                    witness |= run.message.find(ordered) != std::string::npos;
                }
                need(witness, std::string{captured.name} + " SQL operand order: " + run.message);
            }
        }
    }
}

void semantics() {
    Context c;
    make_context(c);
    Geometry a, b, nulls, other;
    upload(c.p, {{0, 0}, {1, 0}, {0, 0, CUGEO_GEOMETRY_CUDA_EMPTY}}, 4326, 1, a);
    upload(c.p, {{0, 0}, {0, 1}}, 4326, 3, b);
    upload(c.p, {{0, 0, CUGEO_GEOMETRY_CUDA_NULL}, {0, 0, CUGEO_GEOMETRY_CUDA_NULL}}, 4326, 5, nulls);
    upload(c.p, {{0, 0}}, 3857, 7, other);
    // Inclusive boundary: distance exactly the radius matches.
    auto run = join(c.p, a.p, 0, 3, b.p, 0, 2, 1.0, true, false, 16);
    need(run.status == 0 && run.pairs == Pairs({{0, 0}, {0, 1}, {1, 0}}), "boundary");
    // Negative radius with present Points on both sides fails.
    run = join(c.p, a.p, 0, 3, b.p, 0, 2, -1.0, true, true, 16);
    need(run.status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS &&
             run.message == "Tolerance cannot be less than zero\n",
         "negative radius");
    // ... but strict NULL wins: no present Point on one side, no error.
    run = join(c.p, a.p, 0, 3, nulls.p, 0, 2, -1.0, true, true, 16);
    need(run.status == 0 && run.pairs.empty(), "negative radius over NULLs");
    run = join(c.p, a.p, 0, 0, b.p, 0, 2, -1.0, true, false, 16);
    need(run.status == 0 && run.pairs.empty(), "negative radius over an empty window");
    // A NULL radius matches nothing and raises nothing.
    run = join(c.p, a.p, 0, 3, other.p, 0, 1, 0, false, true, 16);
    need(run.status == 0 && run.pairs.empty(), "NULL radius");
    // Differing SRIDs fail in SQL operand order, EMPTY Points included.
    run = join(c.p, a.p, 2, 1, other.p, 0, 1, 1.0, true, false, 16);
    need(run.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
             run.message ==
                 "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 4326) != (Point, 3857)",
         "CRS mismatch: " + run.message);
    run = join(c.p, other.p, 0, 1, a.p, 0, 1, std::numeric_limits<double>::quiet_NaN(), true,
               true, 16);
    need(run.status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH &&
             run.message ==
                 "LWGEOM_dwithin: Operation on mixed SRID geometries (Point, 3857) != (Point, 4326)",
         "CRS mismatch before NaN: " + run.message);
    // Grid info.
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    Grid grid;
    auto request = grid_request(0, 3, 0.5);
    check(cugeo_geometry_cuda_point_grid_prepare(c.p, a.p, &request, &grid.p, nullptr, &diagnostic),
          diagnostic);
    auto info = desc<cugeo_geometry_cuda_point_grid_info>();
    check(cugeo_geometry_cuda_point_grid_get_info(grid.p, &info, &diagnostic), diagnostic);
    need(info.mode == 1 && info.nonnull_rows == 3 && info.active_rows == 2 &&
             info.cell_size >= 0.5,
         "grid info");
    // Bad descriptors.
    request.flags = 1;
    Grid bad;
    need(cugeo_geometry_cuda_point_grid_prepare(c.p, a.p, &request, &bad.p, nullptr, &diagnostic) ==
             CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
         "grid flags");
    request = grid_request(2, 2, 0.5);
    need(cugeo_geometry_cuda_point_grid_prepare(c.p, a.p, &request, &bad.p, nullptr, &diagnostic) ==
             CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
         "grid window");
    // Cancellation after the first page.
    auto join_request = desc<cugeo_geometry_cuda_point_dwithin_join_request>();
    join_request.row_count = 2;
    Cursor cursor;
    check(cugeo_geometry_cuda_point_dwithin_join_cursor_create(c.p, grid.p, b.p, &join_request, &cursor.p,
                                                 nullptr, &diagnostic),
          diagnostic);
    check(cugeo_geometry_cuda_point_dwithin_join_cursor_cancel(cursor.p, &diagnostic), diagnostic);
    Result page;
    need(cugeo_geometry_cuda_point_dwithin_join_cursor_next(cursor.p, 4, &page.p, nullptr, &diagnostic) ==
             CUGEO_GEOMETRY_CUDA_CANCELLED,
         "cancelled next");
    std::cout << "semantics ok\n";
}

// Windows whose spans are tiny: dx*dx + dy*dy underflows (to zero or a
// subnormal) and is taken again on scaled differences, and a subnormal radius
// leaves the cell no margin above it. A distinct pair measures a positive
// distance, so it never matches at radius 0 (the SQL oracle's
// ST_DWithin('POINT(0 0)', 'POINT(0 1e-170)', 0) is true).
void tiny_scales() {
    Context c;
    make_context(c);
    uint64_t cases = 0;
    for (const double unit : {1e-150, 1e-170, 1e-200, 1e-300, 1e-310, 4.9e-324}) {
        std::vector<Point> points;
        for (const double k : {0.0, 1.0, -1.0, 2.0, 3.0, 0.5, -7.0, 1000.0, 1e6}) {
            points.push_back({k * unit, 0});
            points.push_back({0, k * unit});
            points.push_back({k * unit, -k * unit});
        }
        Geometry g;
        upload(c.p, points, 0, 1000 + cases, g);
        for (const double radius : {0.0, 4.9e-324, 1e-310, 1e-300, 1e-200, 1e-160, unit,
                                    2 * unit}) {
            const auto expected = oracle(points, 0, points.size(), points, 0, points.size(),
                                         radius, true);
            for (const bool grid_left : {false, true}) {
                for (const uint64_t capacity : {uint64_t{61}, uint64_t{1} << 20}) {
                    const auto got = join(c.p, g.p, 0, points.size(), g.p, 0, points.size(),
                                          radius, true, grid_left, capacity);
                    need(got.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "tiny scales status " + got.message);
                    if (got.pairs != expected) {
                        char message[160];
                        std::snprintf(message, sizeof(message),
                                      "tiny scales mismatch: unit %g radius %g got %zu "
                                      "expected %zu",
                                      unit, radius, got.pairs.size(), expected.size());
                        throw std::runtime_error(message);
                    }
                    ++cases;
                }
            }
        }
    }
    std::cout << "tiny scales cases " << cases << "\n";
}

// The keyless join and cugeo_geometry_cuda_evaluate_dwithin_pairs over the same Cartesian
// product: equal and distinct nonfinite Points, equal finite Points, and
// distinct Points whose squared distance underflows. Every pair's answer
// agrees, and the oracle's with both.
void nonfinite_agreement() {
    Context c;
    make_context(c);
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<Point> points = {{inf, 2},    {inf, 2},  {2, -inf}, {-inf, -inf},
                                       {-inf, -inf}, {nan, 0}, {nan, 0},  {0, 0},
                                       {0, 1e-170},  {0, 0},   {3, 4}};
    Geometry g;
    upload(c.p, points, 0, 1100, g);
    const uint64_t n = points.size();
    std::vector<uint64_t> left, right;
    for (uint64_t i = 0; i < n; ++i)
        for (uint64_t j = 0; j < n; ++j) left.push_back(i), right.push_back(j);
    uint64_t compared = 0, matched = 0;
    for (const double radius : {0.0, 4.9e-324, 1.0, 5.0, 1e30, double(FLT_MAX), inf}) {
        auto request = desc<cugeo_geometry_cuda_dwithin_pairs_request>();
        request.mode = CUGEO_GEOMETRY_CUDA_PAIR_INDEXED;
        request.pair_count = left.size();
        request.left_indices = left.data();
        request.right_indices = right.data();
        request.left_indices_bytes = request.right_indices_bytes = left.size() * 8;
        request.radius = desc<cugeo_geometry_cuda_radius_desc>();
        request.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
        request.radius.count = 1;
        request.radius.scalar_validity = 1;
        request.radius.scalar_value = radius;
        auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
        Result all;
        check(cugeo_geometry_cuda_evaluate_dwithin_pairs(c.p, g.p, g.p, &request, &all.p, nullptr, &diagnostic),
              diagnostic);
        std::vector<uint8_t> values(left.size()), valid(left.size());
        check(cugeo_geometry_cuda_result_copy_booleans_host(all.p, values.data(), valid.data(), left.size(),
                                              &diagnostic),
              diagnostic);
        Pairs pairwise;
        for (uint64_t k = 0; k < left.size(); ++k) {
            need(valid[k] == 1, "all-pairs validity");
            if (values[k]) pairwise.emplace_back(left[k], right[k]);
        }
        const auto expected = oracle(points, 0, n, points, 0, n, radius, true);
        need(pairwise == expected,
             "all-pairs DWithin against the oracle at radius " + std::to_string(radius));
        for (const bool grid_left : {false, true}) {
            const auto got = join(c.p, g.p, 0, n, g.p, 0, n, radius, true, grid_left, 1u << 10);
            need(got.status == CUGEO_GEOMETRY_CUDA_SUCCESS, "nonfinite join status " + got.message);
            need(got.pairs == pairwise,
                 "keyless join against all-pairs DWithin at radius " + std::to_string(radius));
        }
        compared += left.size();
        matched += pairwise.size();
    }
    // The equal infinite Points (rows 0 and 1) match only at radius >= FLT_MAX.
    need(!oracle_match(points[0], points[1], double(FLT_MAX) * 0.5) &&
             oracle_match(points[0], points[1], double(FLT_MAX)),
         "equal infinite Points");
    need(matched != 0 && compared != 0, "nonfinite agreement compared nothing");
    std::cout << "nonfinite agreement pairs " << compared << ", matched " << matched << "\n";
}

// A larger uniform join whose pages hold many probes, compared by bag.
void scale() {
    Context c;
    make_context(c);
    std::mt19937_64 rng(7);
    auto lp = random_points(rng, 20000, 100.0, false);
    auto rp = random_points(rng, 15000, 100.0, false);
    Geometry left, right;
    upload(c.p, lp, 4326, 300, left);
    upload(c.p, rp, 4326, 400, right);
    const auto expected = oracle(lp, 0, lp.size(), rp, 0, rp.size(), 0.7, true);
    for (const uint64_t capacity : {uint64_t{3001}, uint64_t{1} << 22}) {
        const auto got = join(c.p, left.p, 0, lp.size(), right.p, 0, rp.size(), 0.7, true,
                              capacity == 3001, capacity);
        need(got.status == 0 && got.pairs == expected, "scale bag");
    }
    std::cout << "scale pairs " << expected.size() << "\n";
}

}  // namespace

template <class F>
void timed(const char* name, F f) {
    const auto start = std::chrono::steady_clock::now();
    f();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start);
    std::cout << name << " " << ms.count() << " ms" << std::endl;
}

// `quick` (the sanitizer runs) keeps every path on smaller inputs.
int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "quick";
    try {
        timed("semantics", semantics);
        timed("per_value_radius", per_value_radius);
        timed("self_join_dense", [&] { self_join_dense(quick); });
        timed("tiny_scales", tiny_scales);
        timed("nonfinite_agreement", nonfinite_agreement);
        timed("differential", [&] { differential(quick); });
        if (!quick) timed("scale", scale);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
