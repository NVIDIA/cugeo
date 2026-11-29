// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "host_allocator.hpp"
#include "tests/geometry/exact_area.hpp"
#include "cugeo_geometry_cuda_test_support/sdk.hpp"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

template <class T>
T descriptor() {
    T value = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(T);
    return value;
}

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

void expect(bool condition, const std::string& message) {
    if (!condition) fail(message);
}

void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) fail(diagnostic.message);
}

void driver_check(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    fail(std::string(operation) + ": " +
         (message ? message : "CUDA failure"));
}

uint64_t bits(double value) {
    uint64_t result = 0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

struct Context {
    cugeo_geometry_cuda_context* value = nullptr;
    Context() = default;
    Context(const Context&) = delete;
    Context(Context&& other) noexcept : value(other.value) {
        other.value = nullptr;
    }
    ~Context() { cugeo_geometry_cuda_context_release(value); }
};

struct Geometry {
    cugeo_geometry_cuda_geometry* value = nullptr;
    cugeo_geometry_cuda_geometry_identity identity{};
    Geometry() = default;
    Geometry(const Geometry&) = delete;
    Geometry(Geometry&& other) noexcept
        : value(other.value), identity(other.identity) {
        other.value = nullptr;
    }
    ~Geometry() { cugeo_geometry_cuda_geometry_release(value); }
};

struct Result {
    cugeo_geometry_cuda_result* value = nullptr;
    Result() = default;
    Result(const Result&) = delete;
    Result(Result&& other) noexcept : value(other.value) { other.value = nullptr; }
    ~Result() { cugeo_geometry_cuda_result_release(value); }
};

Context make_context(uint64_t output_rows = 64,
                     uint64_t owned_bytes = UINT64_C(64) << 20,
                     uint64_t host_bytes = UINT64_C(8) << 20,
                     const cugeo_geometry_cuda_device_allocator* allocator = nullptr) {
    auto options = descriptor<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = owned_bytes;

    options.host_output_bytes = host_bytes;
    options.output_rows = output_rows;
    options.point_tile = 8;
    options.work_per_launch = 64;
    options.device_allocator = allocator;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Context result;
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &result.value, &diagnostic), diagnostic);
    return result;
}

Geometry make_points(cugeo_geometry_cuda_context* owner,
                     const std::vector<std::array<double, 2>>& xy,
                     const std::vector<uint8_t>& states,
                     uint64_t version = 101,
                     const std::vector<int32_t>& labels = {}) {
    expect(xy.size() == states.size(), "Point test shape mismatch");
    std::vector<double> coordinates;
    for (const auto& point : xy)
        coordinates.insert(coordinates.end(),
                           {point[0], point[1], 77.0, 88.0});
    std::vector<uint8_t> dimensions(xy.size(), CUGEO_GEOMETRY_CUDA_XYZM);
    auto input = descriptor<cugeo_geometry_cuda_geometry_desc>();
    input.kind = CUGEO_GEOMETRY_CUDA_POINT;
    input.rows = input.vertices = xy.size();
    input.coordinate_stride_bytes = 32;
    input.coordinates = coordinates.empty() ? nullptr : coordinates.data();
    input.coordinates_bytes = coordinates.size() * sizeof(double);
    input.states = states.empty() ? nullptr : states.data();
    input.states_bytes = states.size();
    input.dimensions = dimensions.empty() ? nullptr : dimensions.data();
    input.dimensions_bytes = dimensions.size();
    input.identity.hi = input.identity.assurance_hi = version;
    input.identity.lo = input.identity.assurance_lo = version + 1;
    input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    input.identity.srid = 2263;
    if (!labels.empty()) {
        input.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        input.identity.srid = 0;
        input.row_srid = labels.data();
        input.row_srid_bytes = labels.size() * sizeof(int32_t);
    }
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Geometry result;
    result.identity = input.identity;
    check(cugeo_geometry_cuda_geometry_upload(owner, &input, &result.value, &diagnostic),
          diagnostic);
    return result;
}

struct DeviceGroups {
    CUcontext native = nullptr;
    CUcontext previous = nullptr;
    int32_t ordinal = -1;
    CUstream producer = nullptr;
    CUstream consumer = nullptr;
    CUdeviceptr rows = 0;
    CUdeviceptr offsets = 0;
    uint64_t member_count = 0;
    uint64_t group_count = 0;
    bool primary_retained = false;

    DeviceGroups(cugeo_geometry_cuda_context* owner, const std::vector<uint64_t>& members,
                 const std::vector<uint64_t>& group_offsets)
        : DeviceGroups(owner, members.size(), group_offsets,
                       [&](CUdeviceptr device_rows, CUstream stream) {
                           if (!members.empty())
                               driver_check(cuMemcpyHtoDAsync(
                                                device_rows, members.data(),
                                                members.size() * sizeof(uint64_t),
                                                stream),
                                            "upload member rows");
                       }) {}

    template <class Fill>
    DeviceGroups(cugeo_geometry_cuda_context* owner, uint64_t members,
                 const std::vector<uint64_t>& group_offsets, Fill fill)
        : member_count(members),
          group_count(group_offsets.empty() ? 0 : group_offsets.size() - 1) {
        expect(!group_offsets.empty(), "group offsets must include zero endpoint");
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        check(cugeo_geometry_cuda_context_cuda_identity(owner, &native, &ordinal, &diagnostic),
              diagnostic);
        CUcontext retained = nullptr;
        driver_check(cuDevicePrimaryCtxRetain(&retained, ordinal),
                     "retain provider primary context for test streams");
        expect(retained == native, "provider primary context identity");
        primary_retained = true;
        driver_check(cuCtxGetCurrent(&previous), "read current context");
        driver_check(cuCtxSetCurrent(native), "bind provider context");
        driver_check(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING),
                     "create producer stream");
        driver_check(cuStreamCreate(&consumer, CU_STREAM_NON_BLOCKING),
                     "create consumer stream");
        const auto row_bytes = members * sizeof(uint64_t);
        const auto offset_bytes = group_offsets.size() * sizeof(uint64_t);
        driver_check(cuMemAlloc(&rows, row_bytes ? row_bytes : sizeof(uint64_t)),
                     "allocate member rows");
        driver_check(cuMemAlloc(&offsets, offset_bytes),
                     "allocate group offsets");
        fill(rows, producer);
        driver_check(cuMemcpyHtoDAsync(offsets, group_offsets.data(),
                                       offset_bytes, producer),
                     "upload group offsets");
    }

    DeviceGroups(const DeviceGroups&) = delete;
    ~DeviceGroups() {
        if (!native) return;
        cuCtxSetCurrent(native);
        if (rows) cuMemFree(rows);
        if (offsets) cuMemFree(offsets);
        if (producer) cuStreamDestroy(producer);
        if (consumer) cuStreamDestroy(consumer);
        cuCtxSetCurrent(previous);
        if (primary_retained) cuDevicePrimaryCtxRelease(ordinal);
    }

    cugeo_geometry_cuda_cuda_grouped_point_rows_desc describe(
        const cugeo_geometry_cuda_geometry_identity& identity) const {
        auto result = descriptor<cugeo_geometry_cuda_cuda_grouped_point_rows_desc>();
        result.member_count = member_count;
        result.point_rows = reinterpret_cast<const uint64_t*>(rows);
        result.point_rows_bytes = member_count * sizeof(uint64_t);
        result.group_count = group_count;
        result.group_offsets = reinterpret_cast<const uint64_t*>(offsets);
        result.group_offsets_bytes = (group_count + 1) * sizeof(uint64_t);
        result.expected_point_identity = identity;
        result.cuda_context = native;
        result.producer_stream = producer;
        result.device_ordinal = ordinal;
        return result;
    }
};

Result execute(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
               const cugeo_geometry_cuda_cuda_grouped_point_rows_desc& groups,
               cugeo_geometry_cuda_stats* stats = nullptr) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Result result;
    check(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
              context, points, &groups, &result.value, stats, &diagnostic),
          diagnostic);
    return result;
}

std::pair<std::vector<double>, std::vector<uint8_t>> copy(Result& result) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto info = descriptor<cugeo_geometry_cuda_result_info>();
    check(cugeo_geometry_cuda_result_get_info(result.value, &info, &diagnostic), diagnostic);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS,
           "grouped hull result kind");
    std::vector<double> areas(info.length);
    std::vector<uint8_t> validity(info.length);
    check(cugeo_geometry_cuda_result_copy_grouped_point_hull_areas_host(
              result.value, areas.data(), validity.data(), info.length,
              &diagnostic),
          diagnostic);
    return {areas, validity};
}

using cugeo::geometry::cuda::test_support::memory;

void exact_groups_and_lease() {
    auto context = make_context();
    const double base = 1.0e16;
    std::vector<std::array<double, 2>> xy{
        {-0.0, 0}, {2, 0}, {2, 2}, {1, 1}, {0, 2}, {0, 0}, {0, 1},
        {9, 9}, {9, 9}, {1, 0}, {3, 0},
        {base, base}, {base + 4, base}, {base, base + 4},
        {4, 0}, {4, 4}, {2, 1}, {0, 4}};
    std::vector<uint8_t> states(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY);
    states[7] = CUGEO_GEOMETRY_CUDA_NULL;
    states[8] = CUGEO_GEOMETRY_CUDA_EMPTY;
    auto points = make_points(context.value, xy, states);

    const std::vector<uint64_t> rows{
        7, 7, 8, 0, 5, 0, 0, 9, 1, 10,
        0, 1,
        2, 3, 6, 1, 4, 0, 5,
        13, 11, 12,
        17, 16, 15, 14, 0};
    const std::vector<uint64_t> offsets{0, 0, 1, 3, 6, 10, 12, 19, 22, 27};
    DeviceGroups device(context.value, rows, offsets);
    auto groups = device.describe(points.identity);
    auto stats = descriptor<cugeo_geometry_cuda_stats>();
    auto result = execute(context.value, points.value, groups, &stats);
    auto [areas, validity] = copy(result);
    expect(validity ==
               std::vector<uint8_t>({0, 0, 1, 1, 1, 1, 1, 1, 1}),
           "NULL/EMPTY/group validity");
    expect(bits(areas[0]) == bits(0.0) && bits(areas[1]) == bits(0.0) &&
               bits(areas[2]) == bits(0.0) && bits(areas[3]) == bits(0.0) &&
               bits(areas[4]) == bits(0.0) && bits(areas[5]) == bits(0.0),
           "degenerate areas are positive zero");
    expect(areas[6] == 4.0, "duplicates/equal-x/interior square hull");
    expect(areas[7] == 8.0, "large-offset exact area");
    // Independent non-Q5 caller shape: a concave selection whose interior
    // member must not affect the rectangular hull.
    expect(areas[8] == 16.0, "second caller concave/interior hull");
    // cugeo_geometry_cuda_stats counts CUB sort launches under primitive_calls, not kernel_launches.
    expect(stats.candidate_pairs == rows.size() &&
               stats.output_count == offsets.size() - 1 &&
               stats.kernel_launches == 8 && stats.primitive_calls == 4 &&
               stats.primitive_scratch_bytes > 0,
           "grouped hull telemetry");

    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto view = descriptor<cugeo_geometry_cuda_cuda_grouped_point_hull_area_result_view>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    check(cugeo_geometry_cuda_result_borrow_grouped_point_hull_areas_device(
              result.value, device.consumer, &view, &lease, &diagnostic),
          diagnostic);
    expect(view.kind == CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS &&
               view.length == areas.size() && view.areas && view.validity && lease,
           "typed grouped hull lease");
    std::array<double, 9> leased_areas{};
    driver_check(cuMemcpyDtoHAsync(leased_areas.data(),
                                   reinterpret_cast<CUdeviceptr>(view.areas),
                                   sizeof(leased_areas), device.consumer),
                 "copy leased areas");
    cugeo_geometry_cuda_result_release(result.value);
    result.value = nullptr;
    cugeo_geometry_cuda_geometry_release(points.value);
    points.value = nullptr;
    cugeo_geometry_cuda_context_release(context.value);
    context.value = nullptr;
    check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
    expect(leased_areas[6] == 4.0 && leased_areas[7] == 8.0 &&
               leased_areas[8] == 16.0,
           "lease outlives result/geometry/context");
}

// The exact model's hull area of the closed ring `hull` (counterclockwise,
// first point repeated last) and the tolerance B of
// contracts/grouped-point-hull-area.md for it.
struct HullXY {
    double x, y;
};
using HullRing = std::vector<HullXY>;

bool within_hull_bound(double area, const HullRing& hull) {
    const std::vector<std::vector<HullRing>> polygons{{hull}};
    return std::fabs((long double)area - exact_area::of(polygons)) <=
           exact_area::bound(polygons);
}

// Groups whose hull is every point of a parabola arc (strictly convex, so
// all are hull vertices) and whose other members lie inside it, at decimal
// ordinates near the origin, at UTM offsets and at lon/lat scale: each
// area lies within B of the exact area of that hull, and a group's area
// bits do not depend on the order of its members.
void hull_area_tolerance() {
    struct Arc {
        double x0, y0, step, rise;
    };
    const Arc arcs[] = {{0, 0, 0.1, 0.01}, {500000.1, 4100000.7, 0.1, 0.01},
                        {-111.5, 35.1, 0.001, 0.00001}};
    std::vector<std::array<double, 2>> xy;
    std::vector<HullRing> hulls;
    std::vector<uint64_t> first, count;
    for (const Arc& a : arcs) {
        first.push_back(xy.size());
        HullRing hull;
        for (int i = -20; i <= 20; ++i) {
            const double x = a.x0 + i * a.step, y = a.y0 + i * i * a.rise;
            xy.push_back({x, y});
            hull.push_back({x, y});
        }
        hull.push_back(hull.front());
        xy.push_back({a.x0, a.y0 + 100 * a.rise});
        xy.push_back({a.x0 + 5 * a.step, a.y0 + 300 * a.rise});
        count.push_back(xy.size() - first.back());
        hulls.push_back(std::move(hull));
    }
    auto context = make_context(64);
    auto points = make_points(context.value, xy,
                              std::vector<uint8_t>(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY), 331);
    // Each arc's group three times: members in order, reversed, and
    // interleaved odd positions first.
    std::vector<uint64_t> members, offsets{0};
    for (size_t g = 0; g < hulls.size(); ++g) {
        for (uint64_t k = 0; k < count[g]; ++k) members.push_back(first[g] + k);
        offsets.push_back(members.size());
        for (uint64_t k = count[g]; k-- > 0;) members.push_back(first[g] + k);
        offsets.push_back(members.size());
        for (uint64_t start : {1, 0})
            for (uint64_t k = start; k < count[g]; k += 2) members.push_back(first[g] + k);
        offsets.push_back(members.size());
    }
    DeviceGroups device(context.value, members, offsets);
    auto result = execute(context.value, points.value, device.describe(points.identity));
    auto [areas, validity] = copy(result);
    for (size_t g = 0; g < hulls.size(); ++g) {
        const auto name = "hull area of arc " + std::to_string(g);
        expect(validity[3 * g] == 1 && within_hull_bound(areas[3 * g], hulls[g]),
               name + " lies within B of the exact hull area");
        expect(bits(areas[3 * g + 1]) == bits(areas[3 * g]) &&
                   bits(areas[3 * g + 2]) == bits(areas[3 * g]),
               name + " is stable under member permutation");
    }
}

// A triangle whose ordinate differences overflow binary64 but whose area,
// about 1.8e8, does not: its area is finite and within 2^-40 of the exact
// one (B, which grows with the extent, admits far more).
void hull_overflowing_differences() {
    const double M = DBL_MAX;
    const std::vector<std::array<double, 2>> xy{{-M, 0}, {M, 0}, {0, 1e-300}};
    auto context = make_context(8);
    auto points = make_points(context.value, xy, std::vector<uint8_t>(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY), 337);
    DeviceGroups device(context.value, {2, 0, 1}, {0, 3});
    auto result = execute(context.value, points.value, device.describe(points.identity));
    auto [areas, validity] = copy(result);
    const HullRing hull{{-M, 0}, {M, 0}, {0, 1e-300}, {-M, 0}};
    const double exact = exact_area::of(std::vector<std::vector<HullRing>>{{hull}});
    expect(validity[0] == 1 && std::isfinite(exact) &&
               std::fabs(areas[0] - exact) <= 0x1p-40 * exact,
           "a finite hull area whose ordinate differences overflow");
}

// The hull of each rectangle's corners (0 0, s 0, s h, 0 h), s = 2^512 a
// and h = 2^512 b, whose exact area lies near 2^1024 (geometry_functions'
// near_overflow_rectangles): +inf beyond 2^1024 - 2^970, else finite and
// within B of the exact area.
void hull_near_overflow_rectangles() {
    const double i = 41943040 * 0x1p-52;
    const struct {
        double a, b;
        bool beyond;
    } cases[] = {{1, 1 + 20 * 0x1p-52, true},
                 {1 + 0x1p-28, 1 - 0x1p-28, true},
                 {1 + i, 1 - i, false},
                 {1, 1 - 0x1p-53, false},
                 {1, 1 - 20 * 0x1p-53, false}};
    std::vector<std::array<double, 2>> xy;
    std::vector<uint64_t> members, offsets{0};
    for (const auto& c : cases) {
        const double s = 0x1p512 * c.a, h = 0x1p512 * c.b;
        for (const auto& p : {std::array<double, 2>{0, 0}, {s, 0}, {s, h}, {0, h}}) {
            members.push_back(xy.size());
            xy.push_back(p);
        }
        offsets.push_back(members.size());
    }
    auto context = make_context(8);
    auto points = make_points(context.value, xy, std::vector<uint8_t>(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY), 339);
    DeviceGroups device(context.value, members, offsets);
    auto result = execute(context.value, points.value, device.describe(points.identity));
    auto [areas, validity] = copy(result);
    for (size_t g = 0; g < std::size(cases); ++g) {
        const double s = 0x1p512 * cases[g].a, h = 0x1p512 * cases[g].b;
        const HullRing hull{{0, 0}, {s, 0}, {s, h}, {0, h}, {0, 0}};
        const double exact = exact_area::of(std::vector<std::vector<HullRing>>{{hull}});
        const std::string name = "near-overflow rectangle hull " + std::to_string(g);
        expect(std::isinf(exact) == cases[g].beyond, name + " lies on its side of binary64");
        expect(validity[g] == 1 && (cases[g].beyond ? areas[g] == INFINITY
                                                     : std::isfinite(areas[g]) &&
                                                           within_hull_bound(areas[g], hull)),
               name + ": +inf beyond binary64, else within B of the exact area");
    }
}

// The hulls of thin triangles whose exact area 2^1024 - 2^970 - 2^866
// rounds to the largest finite binary64 but whose double-double measurement
// exceeds it by 2^920 and by 2^924, beyond 2^1024 - 2^970 (geometry_functions'
// uncertified_overflow_triangles, in the hull's vertex order): the area is
// finite, the bound proving no overflow, and within B of the exact area.
void hull_uncertified_overflow_triangles() {
    const std::array<std::array<double, 2>, 3> triangles[] = {
        {{{0x1.1d495e4ab73dap+410, -0x1.1d495e4ab73d8p+411},
          {0x1.66288292f6c5fp+515, 0x1.4cebbeb6849d0p+517},
          {0x1.65288292f6c5fp+515, 0x1.4d6bbeb6849d0p+517}}},
        {{{0x1.aa021527e22e6p+410, -0x1.aa021527e22e4p+411},
          {0x1.7c08e3fef8317p+515, 0x1.41fb8e0083e74p+517},
          {0x1.7b08e3fef8317p+515, 0x1.427b8e0083e74p+517}}}};
    std::vector<std::array<double, 2>> xy;
    std::vector<uint64_t> members, offsets{0};
    for (const auto& t : triangles) {
        for (const auto& p : t) {
            members.push_back(xy.size());
            xy.push_back(p);
        }
        offsets.push_back(members.size());
    }
    auto context = make_context(8);
    auto points = make_points(context.value, xy, std::vector<uint8_t>(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY), 341);
    DeviceGroups device(context.value, members, offsets);
    auto result = execute(context.value, points.value, device.describe(points.identity));
    auto [areas, validity] = copy(result);
    for (size_t g = 0; g < std::size(triangles); ++g) {
        const auto& t = triangles[g];
        const HullRing hull{{t[0][0], t[0][1]}, {t[1][0], t[1][1]}, {t[2][0], t[2][1]},
                            {t[0][0], t[0][1]}};
        const std::string name = "uncertified overflow hull " + std::to_string(g);
        expect(exact_area::of(std::vector<std::vector<HullRing>>{{hull}}) == DBL_MAX,
               name + "'s exact area rounds to the largest finite binary64");
        expect(validity[g] == 1 && std::isfinite(areas[g]) && within_hull_bound(areas[g], hull),
               name + ": finite and within B of the exact area");
    }
}

void exact_large_group() {
    auto context = make_context(2);
    std::vector<std::array<double, 2>> xy{{-2, -2}, {0, 2}, {2, -2}};
    for (uint64_t index = 0; index < 2046; ++index) {
        const double x = -0.9 + 1.8 * static_cast<double>(index) / 2045.0;
        xy.push_back({x, index % 2 ? 0.0 : -1.0});
    }
    std::vector<uint8_t> states(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY);
    auto points = make_points(context.value, xy, states, 201);
    std::vector<uint64_t> rows(xy.size());
    for (uint64_t index = 0; index < rows.size(); ++index)
        rows[index] = rows.size() - 1 - index;
    DeviceGroups device(context.value, rows, {0, rows.size()});
    auto result = execute(context.value, points.value,
                          device.describe(points.identity));
    auto [areas, validity] = copy(result);
    expect(validity == std::vector<uint8_t>{1} && areas[0] == 8.0,
           "2049-member donor fallback witness remains exact");
}

// The pinned reference rejects demanded nonfinite Points.
void nonfinite_members() {
    auto context = make_context(64);
    const double inf = INFINITY, nan = std::nan("");
    auto points = make_points(context.value,
                              {{0, 0}, {1, 0}, {0, 1}, {0, 0}, {1, 0}, {0, 1}, {inf, 0.5},
                               {0, 0}, {1, 0}, {0, 1}, {nan, 0.5}, {0.5, -inf}, {0.5, nan}},
                              std::vector<uint8_t>(13, CUGEO_GEOMETRY_CUDA_NONEMPTY), 261);
    using Call = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*,
                                  const cugeo_geometry_cuda_cuda_grouped_point_rows_desc*,
                                  cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
    const std::pair<Call, const char*> calls[] = {
        {cugeo_geometry_cuda_compute_grouped_point_hull_areas_device, "area"},
        {cugeo_geometry_cuda_select_grouped_point_hull_vertices_device, "vertex selection"}};
    struct Case {
        std::vector<uint64_t> members, offsets;
        cugeo_geometry_cuda_status status;
        std::string expected;
    };
    std::vector<Case> cases{
        {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {0, 3, 7, 11}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
         "row 6 at membership position 6"},
        {{10, 0, 1}, {0, 3}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "row 10 at membership position 0"},
        {{0, 1, 11}, {0, 3}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "row 11 at membership position 2"},
        {{12}, {0, 1}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "row 12 at membership position 0"},
        {{6, 99}, {0, 2}, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "row 99 at membership position 1"},
    };
    {
        Case wide{{0}, {0}, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "row 10 at membership position 4096"};
        wide.members.clear();
        for (uint64_t index = 0; index < 9000; ++index)
            wide.members.push_back(index == 4096 ? 10 : index == 7000 ? 6 : index % 3);
        wide.offsets.push_back(wide.members.size());
        cases.push_back(wide);
    }
    for (const auto& [call, name] : calls) {
        for (size_t index = 0; index < cases.size(); ++index) {
            const auto& c = cases[index];
            DeviceGroups device(context.value, c.members, c.offsets);
            auto groups = device.describe(points.identity);
            auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
            const auto status =
                call(context.value, points.value, &groups, &rejected, nullptr, &diagnostic);
            const auto label = std::string(name) + " non-finite case " + std::to_string(index);
            expect(status == c.status && !rejected, label + " is refused without a result");
            expect(std::string(diagnostic.message).find(c.expected) != std::string::npos,
                   label + " expected \"" + c.expected + "\" but reported \"" +
                       diagnostic.message + "\"");
        }
    }
    DeviceGroups finite(context.value, {0, 1, 2, 7, 8, 9}, {0, 3, 6});
    auto result = execute(context.value, points.value, finite.describe(points.identity));
    auto [areas, validity] = copy(result);
    expect(validity == std::vector<uint8_t>({1, 1}) && bits(areas[0]) == bits(0.5) &&
               bits(areas[1]) == bits(0.5),
           "groups of finite members beside unnamed non-finite rows keep their exact areas");
}

void zero_member_domains() {
    auto context = make_context(2);
    auto points = make_points(context.value, {{0, 0}}, {CUGEO_GEOMETRY_CUDA_NONEMPTY}, 251);

    DeviceGroups empty_groups(context.value, {}, {0, 0, 0});
    auto empty_result = execute(context.value, points.value,
                                empty_groups.describe(points.identity));
    auto [areas, validity] = copy(empty_result);
    expect(validity == std::vector<uint8_t>({0, 0}) &&
               bits(areas[0]) == bits(0.0) && bits(areas[1]) == bits(0.0),
           "zero-member groups use NULL positive-zero results");

    DeviceGroups zero_groups(context.value, {}, {0});
    auto zero_result = execute(context.value, points.value,
                               zero_groups.describe(points.identity));
    auto [zero_areas, zero_validity] = copy(zero_result);
    expect(zero_areas.empty() && zero_validity.empty(),
           "zero-group domain produces an empty result");
}

void failures_are_atomic_and_retryable() {
    auto context = make_context();
    std::vector<std::array<double, 2>> xy{{0, 0}, {2, 0}, {0, 2}};
    std::vector<uint8_t> states(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY);
    auto points = make_points(context.value, xy, states, 301);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);

    DeviceGroups valid_device(context.value, {0, 1, 2}, {0, 3});
    auto valid = valid_device.describe(points.identity);
    const auto baseline = memory(context.value);

    auto row_overflow = valid;
    row_overflow.member_count = UINT64_MAX;
    rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &row_overflow, &rejected, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY && !rejected,
           "membership byte overflow rejected");
    auto offset_overflow = valid;
    offset_overflow.group_count = UINT64_MAX;
    rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &offset_overflow, &rejected,
               nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY && !rejected,
           "group-offset count overflow rejected");

    auto stale = valid;
    ++stale.expected_point_identity.hi;
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &stale, &rejected, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE && !rejected,
           "stale geometry identity rejected");

    auto short_rows = valid;
    short_rows.point_rows_bytes -= sizeof(uint64_t);
    rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &short_rows, &rejected, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
           "row extent rejected");

    auto wrong_owner = valid;
    wrong_owner.cuda_context = nullptr;
    rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &wrong_owner, &rejected, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_WRONG_OWNER && !rejected,
           "foreign membership identity rejected");

    DeviceGroups bad_offsets_device(context.value, {0, 1, 2}, {0, 3, 2});
    auto bad_offsets = bad_offsets_device.describe(points.identity);
    rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &bad_offsets, &rejected, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
           "nonmonotone offsets rejected");

    DeviceGroups bad_row_device(context.value, {0, 99, 2}, {0, 3});
    auto bad_row = bad_row_device.describe(points.identity);
    rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &bad_row, &rejected, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
           "out-of-range row rejected");

    const auto after = memory(context.value);
    expect(after.owned_device_bytes == baseline.owned_device_bytes &&
               after.host_reserved_bytes == baseline.host_reserved_bytes,
           "failures leave no provider-owned or host reservation residue");
    auto retry = execute(context.value, points.value, valid);
    double untouched_area = 123.0;
    uint8_t untouched_validity = 77;
    expect(cugeo_geometry_cuda_result_copy_grouped_point_hull_areas_host(
               retry.value, &untouched_area, &untouched_validity, 0,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY && untouched_area == 123.0 &&
               untouched_validity == 77,
           "host export capacity is failure atomic");
    auto [areas, validity] = copy(retry);
    expect(validity == std::vector<uint8_t>{1} && areas[0] == 2.0,
           "immediate retry after failure");
}

void capacity_is_atomic() {
    auto context = make_context(1);
    auto points = make_points(context.value,
                              {{0, 0}, {1, 0}, {0, 1}},
                              {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                               CUGEO_GEOMETRY_CUDA_NONEMPTY},
                              401);
    DeviceGroups device(context.value, {0, 1, 2}, {0, 1, 3});
    auto groups = device.describe(points.identity);
    const auto before = memory(context.value);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &groups, &rejected, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY && !rejected,
           "output row capacity rejects before publication");
    const auto after = memory(context.value);
    expect(after.owned_device_bytes == before.owned_device_bytes &&
               after.host_reserved_bytes == before.host_reserved_bytes,
           "capacity failure leaves no residue");
}

void workspace_capacity_is_atomic() {
    auto context = make_context(2, UINT64_C(4) << 20);
    auto points = make_points(context.value, {{0, 0}}, {CUGEO_GEOMETRY_CUDA_NONEMPTY}, 451);
    std::vector<uint64_t> rows(300000, 0);
    DeviceGroups device(context.value, rows, {0, rows.size()});
    auto groups = device.describe(points.identity);
    const auto before = memory(context.value);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
               context.value, points.value, &groups, &rejected, nullptr,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_CAPACITY && !rejected,
           "global hull workspace obeys the owned-device budget");
    const auto after = memory(context.value);
    expect(after.owned_device_bytes == before.owned_device_bytes &&
               after.host_reserved_bytes == before.host_reserved_bytes,
           "workspace capacity failure leaves no residue");

    DeviceGroups retry_device(context.value, {0, 0, 0}, {0, 3});
    auto retry = execute(context.value, points.value,
                         retry_device.describe(points.identity));
    auto [areas, validity] = copy(retry);
    expect(validity == std::vector<uint8_t>{1} &&
               bits(areas[0]) == bits(0.0),
           "workspace capacity failure is immediately retryable");
}


void ragged_segments_and_degenerate_groups() {
    auto context = make_context(64);
    const std::vector<std::array<double, 2>> xy{
        {0, 0},            // 0
        {-0.0, 0.0},       // 1  compares equal to row 0 under the comparator
        {0.0, -0.0},       // 2  likewise
        {-0.0, -0.0},      // 3  likewise
        {4, 0},            // 4
        {4, 4},            // 5
        {0, 4},            // 6
        {2, 2},            // 7  interior
        {1, 0},            // 8  collinear with 0 and 4
        {2, 0},            // 9  collinear with 0 and 4
        {3, 3},            // 10 collinear with 0 and 5
        {7, 7},            // 11 NULL
        {8, 8},            // 12 EMPTY
        {-4, -4}};         // 13
    std::vector<uint8_t> states(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY);
    states[11] = CUGEO_GEOMETRY_CUDA_NULL;
    states[12] = CUGEO_GEOMETRY_CUDA_EMPTY;
    auto points = make_points(context.value, xy, states, 501);

    const std::vector<std::vector<uint64_t>> cases{
        {},                              // 0  empty interval
        {11},                            // 1  single NULL member
        {12},                            // 2  single EMPTY member
        {0},                             // 3  single nonempty member
        {0, 4},                          // 4  two distinct
        {0, 1, 2, 3},                    // 5  four signed-zero spellings
        {0, 0, 0, 0, 0},                 // 6  all duplicate
        {0, 8, 9, 4},                    // 7  all collinear, unsorted
        {0, 5, 10},                      // 8  all collinear diagonal
        {0, 4, 5, 6},                    // 9  square
        {6, 5, 4, 0},                    // 10 square, reversed
        {0, 4, 5, 6, 7},                 // 11 square with interior
        {11, 0, 12, 4, 11, 5, 12, 6},    // 12 candidates behind NULL/EMPTY
        {0, 4, 5, 6, 11, 12, 7, 8, 9},   // 13 mixed
    };
    std::vector<uint64_t> members;
    std::vector<uint64_t> offsets{0};
    for (const auto& c : cases) {
        members.insert(members.end(), c.begin(), c.end());
        offsets.push_back(members.size());
    }
    // One large segment appended after many tiny ones: the shape most likely
    // to expose a segmented-sort offset error.
    for (uint64_t index = 0; index < 4000; ++index)
        members.push_back(index % xy.size());
    offsets.push_back(members.size());

    DeviceGroups device(context.value, members, offsets);
    auto result = execute(context.value, points.value,
                          device.describe(points.identity));
    auto [areas, validity] = copy(result);
    expect(validity == std::vector<uint8_t>({0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                             1, 1, 1, 1}),
           "ragged validity: only empty and all-NULL intervals are invalid");
    for (size_t group = 0; group < 9; ++group)
        expect(bits(areas[group]) == bits(0.0),
               "degenerate ragged group " + std::to_string(group) +
                   " has positive-zero area");
    expect(areas[9] == 16.0 && areas[10] == 16.0 && areas[11] == 16.0 &&
               areas[12] == 16.0 && areas[13] == 16.0,
           "square hull is invariant to order, interior points and "
           "NULL/EMPTY members");
    // Hull of the trailing segment is (-4,-4),(4,0),(4,4),(0,4): shoelace 64.
    expect(areas[14] == 32.0, "large trailing segment hull area");
}

void preflight_reports_the_first_invalid_position() {
    auto context = make_context(64);
    std::vector<std::array<double, 2>> xy{{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    std::vector<uint8_t> states(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY);
    auto points = make_points(context.value, xy, states, 701);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();

    struct Case {
        std::vector<uint64_t> members;
        std::vector<uint64_t> offsets;
        std::string expected;
    };
    std::vector<Case> cases{
        {{0, 1, 2}, {1, 3}, "group offset 1 at position 0"},
        {{0, 1, 2}, {0, 3, 2}, "group offset 2 at position 2"},
        {{0, 1, 2}, {0, 2, 1, 3}, "group offset 1 at position 2"},
        {{0, 1, 2}, {0, 9, 3}, "group offset 9 at position 1"},
        {{0, 1, 2}, {0, 1, 2}, "group offset 2 at position 2"},
        {{0, 1, 2}, {0}, "group offset 0 at position 0"},
        {{0, 9, 2}, {0, 3}, "row 9 at membership position 1"},
        {{9, 9, 9}, {0, 3}, "row 9 at membership position 0"},
        {{0, 9, 2}, {0, 4, 3}, "group offset 4 at position 1"},
    };
    // Many invalid rows spread across a long membership: the smallest position
    // must be reported no matter which thread observes its row first.
    {
        Case wide;
        wide.offsets = {0};
        for (uint64_t index = 0; index < 9000; ++index)
            wide.members.push_back(index == 4096 || index == 7000 ? 99
                                                                  : index % 4);
        wide.offsets.push_back(wide.members.size());
        wide.expected = "row 99 at membership position 4096";
        cases.push_back(wide);
    }

    for (size_t index = 0; index < cases.size(); ++index) {
        const auto& c = cases[index];
        DeviceGroups device(context.value, c.members, c.offsets);
        auto groups = device.describe(points.identity);
        cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
        const auto status = cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(
            context.value, points.value, &groups, &rejected, nullptr,
            &diagnostic);
        expect(status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && !rejected,
               "preflight case " + std::to_string(index) + " rejected");
        expect(std::string(diagnostic.message).find(c.expected) !=
                   std::string::npos,
               "preflight case " + std::to_string(index) + " expected \"" +
                   c.expected + "\" but reported \"" + diagnostic.message +
                   "\"");
    }
}

}  // namespace

std::vector<uint64_t> select_vertices(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points,
                                      const cugeo_geometry_cuda_cuda_grouped_point_rows_desc& groups) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    Result result;
    check(cugeo_geometry_cuda_select_grouped_point_hull_vertices_device(
              context, points, &groups, &result.value, nullptr, &diagnostic),
          diagnostic);
    auto info = descriptor<cugeo_geometry_cuda_result_info>();
    check(cugeo_geometry_cuda_result_get_info(result.value, &info, &diagnostic), diagnostic);
    expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_SELECTION, "vertex selection result kind");
    std::vector<uint64_t> rows(info.length);
    check(cugeo_geometry_cuda_result_copy_selection_host(result.value, rows.data(), rows.size(),
                                           &diagnostic),
          diagnostic);
    expect(std::is_sorted(rows.begin(), rows.end()) &&
               std::adjacent_find(rows.begin(), rows.end()) == rows.end(),
           "vertex selection is sorted and unique");
    return rows;
}

// Cross INT32_MAX offsets and CUB's 500-segment kernel switch. Parabola
// Points keep every distinct vertex on the hull with an exact integer area.
// Groups wider than a warp take the chunked hull pass, which drops interior
// members; every present member's label, EMPTY included, is still checked,
// and a refusal names the collect operation and both labels
// (contracts/grouped-point-hull-area.md).
void per_value_labels_in_wide_groups() {
    auto context = make_context(64);
    std::vector<std::array<double, 2>> xy{{0, 0}, {4, 0}, {4, 4}, {0, 4}, {9, 9}, {9, 9},
                                          {2, 2}, {9, 9}, {10, 10}, {13, 10}, {13, 13}, {10, 13}};
    std::vector<uint8_t> states{CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                CUGEO_GEOMETRY_CUDA_EMPTY,    CUGEO_GEOMETRY_CUDA_NULL,     CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY,
                                CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY};
    std::vector<int32_t> labels{4326, 4326, 4326, 4326, 4326, 0, 3857, 3857, 3857, 3857, 3857, 3857};
    for (uint64_t i = 0; i < 40; ++i) {
        xy.push_back({0.5 + 0.4 * static_cast<double>(i % 8), 0.5 + 0.6 * static_cast<double>(i / 8)});
        states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
        labels.push_back(4326);
    }
    auto points = make_points(context.value, xy, states, 271, labels);
    std::vector<uint64_t> wide{0, 1, 2, 3, 4, 5};
    for (uint64_t row = 12; row < xy.size(); ++row) wide.push_back(row);
    std::vector<uint64_t> members = wide;
    for (uint64_t i = 0; i < 40; ++i) members.push_back(8 + i % 4);
    DeviceGroups valid(context.value, members, {0, wide.size(), members.size()});
    auto result = execute(context.value, points.value, valid.describe(points.identity));
    auto [areas, validity] = copy(result);
    expect(validity == std::vector<uint8_t>({1, 1}) && bits(areas[0]) == bits(16.0) &&
               bits(areas[1]) == bits(9.0),
           "wide per-value groups of different labels, a NULL member labelled 0, keep exact areas");
    expect(select_vertices(context.value, points.value, valid.describe(points.identity)) ==
               std::vector<uint64_t>({0, 1, 2, 3, 8, 9, 10, 11}),
           "wide per-value groups select their hull corners");
    struct Refusal {
        std::vector<uint64_t> members, offsets;
        cugeo_geometry_cuda_status status;
        std::vector<std::string> named;
    };
    std::vector<Refusal> refusals;
    for (const uint64_t odd : {uint64_t{6}, uint64_t{7}}) {
        std::vector<uint64_t> mixed = wide;
        mixed.insert(mixed.begin() + 20, odd);
        refusals.push_back({mixed, {0, mixed.size()}, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                            {"LWGEOM_collect_garray", "3857", "4326"}});
    }
    // A mixed group behind an invalid descriptor reports the descriptor: the
    // label check never reads past an offset or row the preflight rejects.
    const auto mixed = refusals.front().members;
    const uint64_t far = mixed.size() + 1000;
    refusals.push_back({mixed, {0, far}, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                        {"group offset " + std::to_string(far) + " at position 1"}});
    auto bad_row = mixed;
    bad_row.insert(bad_row.begin() + 30, 999);
    refusals.push_back({bad_row, {0, bad_row.size()}, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                        {"row 999 at membership position 30"}});
    for (size_t index = 0; index < refusals.size(); ++index) {
        const auto& r = refusals[index];
        for (const auto call : {cugeo_geometry_cuda_compute_grouped_point_hull_areas_device,
                                cugeo_geometry_cuda_select_grouped_point_hull_vertices_device}) {
            DeviceGroups device(context.value, r.members, r.offsets);
            auto groups = device.describe(points.identity);
            auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
            const auto status = call(context.value, points.value, &groups, &rejected, nullptr, &diagnostic);
            const std::string message = diagnostic.message;
            bool named = true;
            for (const auto& item : r.named) named = named && message.find(item) != std::string::npos;
            expect(status == r.status && !rejected && named,
                   "per-value refusal " + std::to_string(index) + " reported " +
                       std::to_string(status) + " \"" + message + "\"");
        }
    }
}

int large_group(uint64_t members) {
    constexpr uint64_t parabola = 512, period = parabola + 2;
    std::vector<std::array<double, 2>> xy;
    std::vector<uint8_t> states;
    for (uint64_t x = 0; x < parabola; ++x) {
        xy.push_back({double(x), double(x * x)});
        states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
    }
    xy.insert(xy.end(), {{1, 1}, {2, 2}, {0, 0}, {4, 0}, {0, 4}});
    states.insert(states.end(), {CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_NONEMPTY,
                                 CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY});
    constexpr uint64_t most_triangles = 600;
    const uint64_t total = members + 3 * most_triangles;
    // Per member: its row, the workspace's sorted rows, keys and ring (five
    // uint64) and the parallel hull's chains and chunk records (about five
    // more); plus 1 GiB for the sort scratch, geometry and results.
    const uint64_t needed = total * (11 * sizeof(uint64_t)) + (UINT64_C(1) << 30);
    expect(members > 0, "large group member count");
    auto context = make_context(std::max<uint64_t>(xy.size(), most_triangles + 1),
                                UINT64_MAX);
    auto points = make_points(context.value, xy, states, 401);
    size_t free_bytes = 0, total_bytes = 0;
    {
        CUdevice ordinal{};
        CUcontext previous = nullptr, primary = nullptr;
        driver_check(cuDeviceGet(&ordinal, 0), "get device");
        driver_check(cuDevicePrimaryCtxRetain(&primary, ordinal), "retain primary context");
        driver_check(cuCtxGetCurrent(&previous), "read current context");
        driver_check(cuCtxSetCurrent(primary), "bind primary context");
        const auto status = cuMemGetInfo(&free_bytes, &total_bytes);
        cuCtxSetCurrent(previous);
        cuDevicePrimaryCtxRelease(ordinal);
        driver_check(status, "query free device memory");
    }
    if (free_bytes < needed) {
        std::printf("SKIP large grouped hull: %llu members need about %llu bytes, "
                    "%llu of %llu device bytes are free\n",
                    static_cast<unsigned long long>(members),
                    static_cast<unsigned long long>(needed),
                    static_cast<unsigned long long>(free_bytes),
                    static_cast<unsigned long long>(total_bytes));
        return 77;
    }
    uint64_t twice = 0;
    for (uint64_t b = 1; b < parabola; ++b) {
        const uint64_t a = b - 1;
        twice += a * b * (b - a);
    }
    std::vector<uint64_t> vertices(parabola);
    for (uint64_t row = 0; row < parabola; ++row) vertices[row] = row;
    vertices.insert(vertices.end(), {period, period + 1, period + 2});
    std::printf("large grouped hull: %llu members, %llu of %llu device bytes free\n",
                static_cast<unsigned long long>(members),
                static_cast<unsigned long long>(free_bytes),
                static_cast<unsigned long long>(total_bytes));
    for (const uint64_t triangles : {uint64_t(1), most_triangles}) {
        const uint64_t count = members + 3 * triangles;
        std::vector<uint64_t> offsets{0};
        for (uint64_t end = members; end <= count; end += 3) offsets.push_back(end);
        DeviceGroups device(
            context.value, count, offsets, [&](CUdeviceptr rows, CUstream stream) {
                std::vector<uint64_t> chunk(period << 13);
                for (uint64_t position = 0; position < chunk.size(); ++position)
                    chunk[position] = position * 7919 % period;
                for (uint64_t begin = 0; begin < members; begin += chunk.size()) {
                    const uint64_t length = std::min<uint64_t>(chunk.size(), members - begin);
                    driver_check(cuMemcpyHtoDAsync(rows + begin * sizeof(uint64_t),
                                                   chunk.data(), length * sizeof(uint64_t),
                                                   stream),
                                 "upload large group rows");
                }
                std::vector<uint64_t> tail;
                for (uint64_t triangle = 0; triangle < triangles; ++triangle)
                    tail.insert(tail.end(), {period + 2, period + 1, period});
                driver_check(cuMemcpyHtoDAsync(rows + members * sizeof(uint64_t), tail.data(),
                                               tail.size() * sizeof(uint64_t), stream),
                             "upload trailing group rows");
                driver_check(cuStreamSynchronize(stream), "finish member upload");
            });
        const std::string layout = std::to_string(triangles + 1) + " groups";
        auto result = execute(context.value, points.value, device.describe(points.identity));
        const auto [areas, validity] = copy(result);
        std::vector<double> expected_areas(triangles + 1, 8.0);
        expected_areas[0] = double(twice) / 2.0;
        expect(validity == std::vector<uint8_t>(triangles + 1, 1) && areas == expected_areas,
               "the large group and the groups after it have exact areas, " + layout);
        expect(select_vertices(context.value, points.value,
                               device.describe(points.identity)) == vertices,
               "the large group selects every parabola vertex once, " + layout);
    }
    std::puts("large grouped hull: ok");
    return 0;
}

void optional_workspace_capacity_falls_back() {
    struct PrimaryContext {
        CUdevice device{};
        CUcontext previous = nullptr, native = nullptr;
        PrimaryContext() {
            driver_check(cuInit(0), "initialize CUDA");
            driver_check(cuDeviceGet(&device, 0), "get allocator device");
            driver_check(cuCtxGetCurrent(&previous), "get allocator context");
            driver_check(cuDevicePrimaryCtxRetain(&native, device),
                         "retain allocator context");
            driver_check(cuCtxSetCurrent(native), "bind allocator context");
        }
        ~PrimaryContext() {
            cuCtxSetCurrent(previous);
            cuDevicePrimaryCtxRelease(device);
        }
    } primary;
    cugeo::geometry::cuda::test::HostAllocator host;
    const auto callbacks = host.callbacks();
    {
        auto context = make_context(64, UINT64_C(64) << 20,
                                    UINT64_C(8) << 20, &callbacks);
        const std::vector<std::array<double, 2>> xy{
            {99, 99}, {99, 99}, {-0.0, 0}, {0, -0.0},
            {4, 0}, {4, 4}, {0, 4}, {2, 2}, {1, 0}, {99, 99}};
        const std::vector<uint8_t> states{
            CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
            CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
            CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NULL};
        auto points = make_points(context.value, xy, states, 951);
        std::vector<uint64_t> members(32768);
        for (uint64_t i = 0; i < members.size(); ++i) members[i] = i % 9;
        const uint64_t large_end = members.size();
        members.insert(members.end(), {0, 9, 0, 1, 2, 8, 4});
        DeviceGroups device(context.value, members,
                            {0, large_end, large_end + 2, large_end + 4,
                             large_end + 4, large_end + 7});
        const auto groups = device.describe(points.identity);
        driver_check(cuCtxSynchronize(), "complete allocator baseline");
        const auto baseline = memory(context.value);
        const uint64_t live = host.live.load();
        const uint64_t outstanding = host.outstanding();
        const uint64_t pool_used = host.pool_used();
        auto balanced = [&] {
            driver_check(cuCtxSynchronize(), "complete hull allocator frees");
            const auto after = memory(context.value);
            expect(after.owned_device_bytes == baseline.owned_device_bytes &&
                       after.host_reserved_bytes == baseline.host_reserved_bytes &&
                       host.live.load() == live &&
                       host.outstanding() == outstanding && host.pool_used() == pool_used,
                   "hull execution returns context and allocator charges to baseline");
        };
        auto areas = [&] {
            auto result = execute(context.value, points.value, groups);
            const auto values = copy(result);
            expect(values.second == std::vector<uint8_t>({1, 0, 1, 0, 1}),
                   "capacity fallback preserves every group's validity");
            // The nondegenerate group's extrema bound an axis-aligned square.
            const double square = (xy[5][0] - xy[2][0]) * (xy[5][1] - xy[2][1]);
            expect(values.first.size() == 5 && bits(values.first[0]) == bits(square) &&
                       bits(values.first[2]) == bits(0.0) &&
                       bits(values.first[4]) == bits(0.0),
                   "capacity fallback preserves exact square and degenerate areas");
        };
        auto vertices = [&] {
            expect(select_vertices(context.value, points.value, groups) ==
                       std::vector<uint64_t>({1, 2, 4, 5, 6}),
                   "capacity fallback preserves extrema, signed-zero representative and EMPTY row");
        };
        auto refused_but_answered = [&](auto operation, auto invoke) {
            host.budget = UINT64_MAX;
            host.peak = live;
            operation();
            balanced();
            const uint64_t peak = host.peak.load();
            expect(peak > live + 256, "large hull requires temporary workspace");
            // HostAllocator charges 256-byte granules; the smaller budget
            // forces a refusal without depending on a private workspace layout.
            host.budget = peak - 256;
            const uint64_t refusals = host.refusals.load();
            operation();
            expect(host.refusals.load() != refusals,
                   "a successful public hull call must exercise capacity retry");
            balanced();
            host.refusal = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
            const uint64_t errors = host.refusals.load();
            auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
            const auto status = invoke(context.value, points.value, &groups, &rejected,
                                       nullptr, &diagnostic);
            expect(status == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && !rejected,
                   "non-capacity workspace refusal propagates without publishing a result");
            expect(host.refusals.load() != errors,
                   "non-capacity hull call reaches the refusing allocator");
            balanced();
            host.refusal = CUGEO_GEOMETRY_CUDA_CAPACITY;
            operation();
            balanced();
            host.budget = UINT64_MAX;
            operation();
            balanced();
        };
        refused_but_answered(areas, cugeo_geometry_cuda_compute_grouped_point_hull_areas_device);
        refused_but_answered(vertices, cugeo_geometry_cuda_select_grouped_point_hull_vertices_device);
    }
    driver_check(cuCtxSynchronize(), "complete hull allocator teardown");
    expect(host.live.load() == 0 && host.outstanding() == 0 &&
               host.pool_used() == 0 && host.releases.load() == 1,
           "last context release returns all allocator bytes and releases its owner once");
}

// Members (rows with their group) laid out group by group.
struct Membership {
    std::vector<uint64_t> rows;
    std::vector<uint64_t> offsets;
};

Membership membership(const std::vector<uint64_t>& rows,
                      const std::vector<uint32_t>& group_of, uint32_t groups) {
    Membership result;
    result.offsets.assign(groups + 1, 0);
    for (auto row : rows) ++result.offsets[group_of[row] + 1];
    for (uint32_t g = 0; g < groups; ++g) result.offsets[g + 1] += result.offsets[g];
    result.rows.resize(rows.size());
    auto cursor = result.offsets;
    for (auto row : rows) result.rows[cursor[group_of[row]]++] = row;
    return result;
}

std::pair<std::vector<double>, std::vector<uint8_t>> areas_of(
    cugeo_geometry_cuda_context* context, const Geometry& points, const Membership& members) {
    DeviceGroups device(context, members.rows, members.offsets);
    auto result = execute(context, points.value, device.describe(points.identity));
    return copy(result);
}

std::vector<uint64_t> selection_of(cugeo_geometry_cuda_context* context, const Geometry& points,
                                   const Membership& members) {
    DeviceGroups device(context, members.rows, members.offsets);
    return select_vertices(context, points.value, device.describe(points.identity));
}

// The vertex selection keeps exactly what the area needs: areas over the
// union of per-part selections, and over a selection of that union, equal
// the areas over all members bit for bit, validity included.
void vertex_selection_is_exact() {
    constexpr uint32_t groups = 64;
    constexpr uint64_t count = 6000;
    auto context = make_context(count);
    uint64_t seed = 0x9e3779b97f4a7c15ull;
    const auto next = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    std::vector<std::array<double, 2>> xy(count);
    std::vector<uint8_t> states(count, CUGEO_GEOMETRY_CUDA_NONEMPTY);
    std::vector<uint32_t> group_of(count);
    for (uint64_t row = 0; row < count; ++row) {
        auto group = static_cast<uint32_t>(next() % groups);
        // Groups 0-4 are small special shapes; keep them small.
        if (group < 5 && next() % 16 != 0) group = 5 + static_cast<uint32_t>(next() % (groups - 5));
        group_of[row] = group;
        const auto kind = next() % 4;
        if (group == 2 || kind == 0) {
            // Integer lattice, and y = 2x + 1 for group 2: duplicates and
            // exact collinearity.
            const double x = static_cast<double>(next() % 21) - 10.0;
            xy[row] = {x, group == 2 ? 2.0 * x + 1.0 : static_cast<double>(next() % 21) - 10.0};
        } else if (kind == 1) {
            xy[row] = {-0.0, static_cast<double>(next() % 5)};
        } else {
            const auto unit = [&] { return static_cast<double>(next() >> 11) * 0x1.0p-53; };
            xy[row] = {1000.0 * (2.0 * unit() - 1.0), 1000.0 * (2.0 * unit() - 1.0)};
        }
        const auto state = next() % 20;
        if (group == 0) states[row] = CUGEO_GEOMETRY_CUDA_NULL;
        else if (group == 1) states[row] = state < 10 ? CUGEO_GEOMETRY_CUDA_EMPTY : CUGEO_GEOMETRY_CUDA_NULL;
        else if (state == 0) states[row] = CUGEO_GEOMETRY_CUDA_NULL;
        else if (state == 1) states[row] = CUGEO_GEOMETRY_CUDA_EMPTY;
    }
    auto points = make_points(context.value, xy, states, 301);
    std::vector<uint64_t> all(count);
    for (uint64_t row = 0; row < count; ++row) all[row] = count - 1 - row;
    const auto expected = areas_of(context.value, points, membership(all, group_of, groups));
    uint64_t areas_nonzero = 0;
    for (uint32_t g = 0; g < groups; ++g) areas_nonzero += expected.first[g] != 0.0;
    expect(expected.second[0] == 0 && expected.second[1] == 1 &&
               bits(expected.first[1]) == bits(0.0) && areas_nonzero > groups / 2,
           "vertex selection fixture shape");

    for (uint64_t parts : {1u, 3u, 7u}) {
        std::vector<uint64_t> merged;
        for (uint64_t part = 0; part < parts; ++part) {
            std::vector<uint64_t> rows;
            for (auto row : all)
                if (row % parts == part) rows.push_back(row);
            auto const selected = selection_of(context.value, points,
                                               membership(rows, group_of, groups));
            expect(selected.size() <= rows.size(), "selection is a subset");
            for (auto row : selected)
                expect(row % parts == part && states[row] != CUGEO_GEOMETRY_CUDA_NULL,
                       "selection holds only non-NULL rows of its request");
            merged.insert(merged.end(), selected.begin(), selected.end());
        }
        const auto reduced = areas_of(context.value, points, membership(merged, group_of, groups));
        const auto twice = selection_of(context.value, points, membership(merged, group_of, groups));
        const auto reduced_twice = areas_of(context.value, points, membership(twice, group_of, groups));
        expect(twice.size() < count / 4, "selection keeps hull vertices, not members");
        for (uint32_t g = 0; g < groups; ++g) {
            expect(reduced.second[g] == expected.second[g] &&
                       bits(reduced.first[g]) == bits(expected.first[g]) &&
                       reduced_twice.second[g] == expected.second[g] &&
                       bits(reduced_twice.first[g]) == bits(expected.first[g]),
                   "areas over selected rows equal the areas over all members, group " +
                       std::to_string(g) + ", " + std::to_string(parts) + " parts");
        }
    }

    // Shapes: a square with an interior point and a duplicate corner keeps its
    // four corners once; a collinear group its two extremes; an EMPTY-only
    // group one EMPTY row; a NULL-only group nothing.
    auto small = make_points(
        context.value,
        {{0, 0}, {2, 0}, {2, 2}, {0, 2}, {1, 1}, {2, 2}, {0, 0}, {1, 2}, {2, 4}, {5, 5}, {5, 5}, {6, 6}},
        {CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY,
         CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_EMPTY,
         CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NULL},
        303);
    DeviceGroups device(context.value, {5, 4, 3, 2, 1, 0, 6, 8, 7, 10, 9, 11},
                        {0, 6, 9, 11, 12});
    const auto selected = select_vertices(context.value, small.value,
                                          device.describe(small.identity));
    // Coincident candidates keep the lowest row; the EMPTY row is the
    // group's first present member.
    expect(selected == std::vector<uint64_t>({0, 1, 2, 3, 6, 8, 10}),
           "square corners, collinear extremes and one EMPTY row");
}

void extreme_groups_are_answered_per_group() {
    const double M = DBL_MAX;
    const double t = 0x1.0p-1074;
    const std::vector<std::vector<std::array<double, 2>>> shapes{
        {{1e149, 1e149}, {2e149, 2e149}, {3e149, 3e149}, {4e149, 4e149}},
        // One ulp from collinear at 1e149. Compare within B of exact.
        {{1e149, 1e149}, {2e149, 2e149}, {3e149, 3.0000000000000003e149}},
        // Coordinate differences overflow.
        {{M, 0}, {-M, 0}, {0, M}},
        {{1e300, 0}, {0, 1e300}, {-1e300, 0}, {0, -1e300}},
        // Subnormal area 2e-320, within B.
        {{1e-160, 0}, {0, 1e-160}, {-1e-160, 0}, {0, -1e-160}},
        {{0, 0}, {1e-300, 1e-300}, {1e300, 1e300}, {2e300, 2e300}},
        {{0, 0}, {t, t}, {2 * t, 2 * t}, {3 * t, 3 * t}},
        // The pinned reference collapses this triangle to a LineString; its true hull's area also underflows to +0.
        {{0, 0}, {4 * t, 0}, {0, 4 * t}},
        // Exact area DBL_MAX^2 overflows to +inf. The reference collapses the
        // hull to a line and measures the true triangle as NaN.
        {{-M, 0}, {M, 0}, {M, M}},
        // 9: the ordinary group around them.
        {{0, 0}, {2, 0}, {0, 2}},
    };
    std::vector<std::array<double, 2>> xy;
    std::vector<uint64_t> first;
    for (const auto& shape : shapes) {
        first.push_back(xy.size());
        xy.insert(xy.end(), shape.begin(), shape.end());
    }
    auto context = make_context(4096);
    auto points = make_points(context.value, xy,
                              std::vector<uint8_t>(xy.size(), CUGEO_GEOMETRY_CUDA_NONEMPTY), 611);

    // 600 groups: every 7th is an extreme shape, the rest ordinary, members
    // reversed so the sort does the work.
    std::vector<uint64_t> members;
    std::vector<uint64_t> offsets{0};
    std::vector<size_t> shape_of;
    for (uint64_t group = 0; group < 600; ++group) {
        const size_t shape = group % 7 == 3 ? (group / 7) % 9 : 9;
        shape_of.push_back(shape);
        for (size_t index = shapes[shape].size(); index-- > 0;)
            members.push_back(first[shape] + index);
        offsets.push_back(members.size());
    }
    DeviceGroups device(context.value, members, offsets);
    auto result = execute(context.value, points.value, device.describe(points.identity));
    auto [areas, validity] = copy(result);
    // Exact bits, but for the shapes 1 and 4 whose areas need rounding:
    // within B of the exact area of their hulls (counterclockwise from the
    // least vertex).
    const std::array<uint64_t, 10> expected{
        bits(0.0), 0, bits(INFINITY), bits(INFINITY), 0,
        bits(0.0), bits(0.0), bits(0.0), bits(INFINITY), bits(2.0)};
    const HullRing shape_1{{1e149, 1e149}, {2e149, 2e149}, {3e149, 3.0000000000000003e149},
                           {1e149, 1e149}};
    const HullRing shape_4{{-1e-160, 0}, {0, -1e-160}, {1e-160, 0}, {0, 1e-160}, {-1e-160, 0}};
    for (uint64_t group = 0; group < shape_of.size(); ++group) {
        const auto shape = shape_of[group];
        expect(validity[group] == 1, "extreme group is valid");
        const bool ok = shape == 1   ? within_hull_bound(areas[group], shape_1)
                        : shape == 4 ? within_hull_bound(areas[group], shape_4)
                                     : bits(areas[group]) == expected[shape];
        expect(ok, "group " + std::to_string(group) + " (shape " + std::to_string(shape) +
                       ") has its area");
    }

    // The vertex selection over the same request reproduces every area.
    const auto selected = select_vertices(context.value, points.value,
                                          device.describe(points.identity));
    std::vector<uint64_t> reduced_members;
    std::vector<uint64_t> reduced_offsets{0};
    for (uint64_t group = 0; group < shape_of.size(); ++group) {
        const auto begin = first[shape_of[group]];
        const auto end = begin + shapes[shape_of[group]].size();
        for (auto row : selected)
            if (row >= begin && row < end) reduced_members.push_back(row);
        reduced_offsets.push_back(reduced_members.size());
    }
    DeviceGroups reduced_device(context.value, reduced_members, reduced_offsets);
    auto reduced = execute(context.value, points.value,
                           reduced_device.describe(points.identity));
    auto [reduced_areas, reduced_validity] = copy(reduced);
    for (uint64_t group = 0; group < shape_of.size(); ++group)
        expect(reduced_validity[group] == 1 &&
                   bits(reduced_areas[group]) == bits(areas[group]),
               "selected vertices reproduce extreme group " + std::to_string(group));
}

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "capacity-fallback") == 0) {
        optional_workspace_capacity_falls_back();
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "per-value-labels") == 0) {
        per_value_labels_in_wide_groups();
        return 0;
    }
    if ((argc == 2 || argc == 3) && std::strcmp(argv[1], "large-group") == 0)
        return large_group(argc == 3 ? std::strtoull(argv[2], nullptr, 10)
                                     : (UINT64_C(1) << 31) + 1);
    expect(argc == 1, "unknown grouped hull test argument");
    exact_groups_and_lease();
    hull_area_tolerance();
    hull_overflowing_differences();
    hull_near_overflow_rectangles();
    hull_uncertified_overflow_triangles();
    exact_large_group();
    vertex_selection_is_exact();
    zero_member_domains();
    nonfinite_members();
    per_value_labels_in_wide_groups();
    ragged_segments_and_degenerate_groups();
    extreme_groups_are_answered_per_group();
    preflight_reports_the_first_invalid_position();
    failures_are_atomic_and_retryable();
    capacity_is_atomic();
    workspace_capacity_is_atomic();
    optional_workspace_capacity_falls_back();
    return 0;
}
