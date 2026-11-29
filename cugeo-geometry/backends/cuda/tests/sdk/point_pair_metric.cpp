// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

template <class T>
T desc() {
    T value = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(T);
    return value;
}
void need(bool value, const char* why) {
    if (!value) throw std::runtime_error(why);
}
void check(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
    if (status) throw std::runtime_error(diagnostic.message);
}
uint64_t bits(double value) {
    uint64_t output = 0;
    std::memcpy(&output, &value, sizeof(output));
    return output;
}

// contracts/point-pair-metric.md: finite metric band, exact zero and sentinel classes.
bool metric_agrees(double got, double want, bool distance = false) {
    if (std::isnan(want)) return std::isnan(got);
    if (!std::isfinite(got) || !std::isfinite(want)) return got == want;
    if (got == 0 || want == 0 || (distance && (got == FLT_MAX || want == FLT_MAX)))
        return bits(got) == bits(want);
    return got > 0 && want > 0 &&
           std::fabs(got - want) <= 1e-14 * std::max(1., std::fabs(want));
}

struct Context {
    cugeo_geometry_cuda_context* p = nullptr;
    ~Context() { cugeo_geometry_cuda_context_release(p); }
};
struct Geometry {
    cugeo_geometry_cuda_geometry* p = nullptr;
    Geometry() = default;
    Geometry(Geometry&& other) noexcept : p(other.p) { other.p = nullptr; }
    ~Geometry() { cugeo_geometry_cuda_geometry_release(p); }
};
struct Cursor {
    cugeo_geometry_cuda_point_pair_metric_cursor* p = nullptr;
    ~Cursor() { cugeo_geometry_cuda_point_pair_metric_cursor_release(p); }
};
struct Result {
    cugeo_geometry_cuda_result* p = nullptr;
    ~Result() { cugeo_geometry_cuda_result_release(p); }
};
struct PointRow {
    double x, y, z = 0.0, m = 0.0;
    uint8_t state = CUGEO_GEOMETRY_CUDA_NONEMPTY;
    uint8_t dimension = CUGEO_GEOMETRY_CUDA_XY;
};
struct PageData {
    std::vector<uint64_t> rows;
    std::vector<double> distances;
    std::vector<uint8_t> validity;
};

Context context(uint64_t output_rows = 64) {
    auto options = desc<cugeo_geometry_cuda_context_options>();
    options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    options.device_ordinal = 0;
    options.owned_device_bytes = 64ull << 20;

    options.host_output_bytes = 8ull << 20;
    options.output_rows = output_rows;
    options.point_tile = 8;
    options.work_per_launch = 64;
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    Context result;
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options, &result.p, &diagnostic), diagnostic);
    return result;
}

// Non-empty `labels` binds each row's SRID (PER_VALUE) in place of `srid`.
Geometry points(cugeo_geometry_cuda_context* context, const std::vector<PointRow>& rows,
                int srid = 4326, uint64_t identity = 11,
                const std::vector<int32_t>& labels = {}) {
    std::vector<double> coordinates;
    std::vector<uint8_t> states, dimensions;
    for (const auto& row : rows) {
        coordinates.insert(coordinates.end(), {row.x, row.y, row.z, row.m});
        states.push_back(row.state);
        dimensions.push_back(row.dimension);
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
    input.identity.hi = input.identity.assurance_hi = identity;
    input.identity.lo = input.identity.assurance_lo = identity + 1;
    input.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
    input.identity.srid = labels.empty() ? srid : 0;
    if (!labels.empty()) {
        input.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        input.row_srid = labels.data();
        input.row_srid_bytes = labels.size() * sizeof(int32_t);
    }
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    Geometry result;
    check(cugeo_geometry_cuda_geometry_upload(context, &input, &result.p, &diagnostic),
          diagnostic);
    return result;
}

cugeo_geometry_cuda_point_pair_metric_request request(uint64_t first, uint64_t count) {
    auto result = desc<cugeo_geometry_cuda_point_pair_metric_request>();
    result.first_row = first;
    result.row_count = count;
    return result;
}

Cursor create(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* left,
              cugeo_geometry_cuda_geometry* right,
              const cugeo_geometry_cuda_point_pair_metric_request& input) {
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    Cursor cursor;
    check(cugeo_geometry_cuda_point_pair_metric_cursor_create(
              context, left, right, &input, &cursor.p, nullptr, &diagnostic),
          diagnostic);
    return cursor;
}

PageData drain(Cursor& cursor, uint64_t capacity) {
    PageData output;
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    for (unsigned calls = 0;; ++calls) {
        need(calls < 100, "point-pair cursor termination");
        Result page;
        check(cugeo_geometry_cuda_point_pair_metric_cursor_next(
                  cursor.p, capacity, &page.p, nullptr, &diagnostic),
              diagnostic);
        auto info = desc<cugeo_geometry_cuda_result_info>();
        check(cugeo_geometry_cuda_result_get_info(page.p, &info, &diagnostic), diagnostic);
        need(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS &&
                 info.length <= capacity,
             "point-pair page kind/capacity");
        const auto begin = output.rows.size();
        output.rows.resize(begin + info.length);
        output.distances.resize(begin + info.length);
        output.validity.resize(begin + info.length);
        check(cugeo_geometry_cuda_result_copy_point_pair_metrics_host(
                  page.p, output.rows.data() + begin,
                  output.distances.data() + begin,
                  output.validity.data() + begin, info.length, &diagnostic),
              diagnostic);
        auto cursor_info = desc<cugeo_geometry_cuda_point_pair_metric_cursor_info>();
        check(cugeo_geometry_cuda_point_pair_metric_cursor_get_info(
                  cursor.p, &cursor_info, &diagnostic),
              diagnostic);
        if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        need(cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE,
             "point-pair cursor active state");
    }
    return output;
}

void exact_null_empty_z_pages() {
    auto c = context(3);
    const double subnormal = std::numeric_limits<double>::denorm_min();
    auto left = points(
        c.p,
        {{0, 0},
         {3, 4, 1000, 0, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZ},
         {1, 1},
         {1, 1},
         {7, 8, 0, 0, CUGEO_GEOMETRY_CUDA_NULL},
         {7, 8},
         {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY},
         {2, 2},
         {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY},
         {-0.0, +0.0},
         {subnormal, 0},
         {DBL_MAX, 0}},
        4326, 101);
    auto right = points(
        c.p,
        {{3, 4},
         {0, 0, -1000, 9, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZM},
         {0, 0},
         {0, 0},
         {0, 0},
         {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL},
         {9, 9},
         {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY},
         {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY},
         {+0.0, -0.0},
         {0, 0},
         {-DBL_MAX, 0}},
        4326, 201);
    auto cursor = create(c.p, left.p, right.p, request(0, 12));
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    auto initial = desc<cugeo_geometry_cuda_point_pair_metric_cursor_telemetry>();
    check(cugeo_geometry_cuda_point_pair_metric_cursor_get_telemetry(cursor.p, &initial,
                                                        &diagnostic),
          diagnostic);
    need(initial.kernel_launches == 1 && initial.scanned_rows == 0,
         "point-pair preflight telemetry");

    auto output = drain(cursor, 3);
    need(output.rows.size() == 12 && output.distances.size() == 12 &&
             output.validity.size() == 12,
         "point-pair aligned output extent");
    for (uint64_t row = 0; row < output.rows.size(); ++row)
        need(output.rows[row] == row, "point-pair original row order");
    need(metric_agrees(output.distances[0], 5.) && metric_agrees(output.distances[1], 5.),
         "diagonal/reversed/Z-ignored metric tolerance");
    need(metric_agrees(output.distances[2], std::sqrt(2.)) &&
             output.distances[3] == output.distances[2],
         "non-square diagonal tolerance and duplicate equality");
    need(output.validity[4] == 0 && output.validity[5] == 0 &&
             bits(output.distances[4]) == 0 && bits(output.distances[5]) == 0,
         "strict NULL validity/payload");
    for (unsigned row : {6u, 7u, 8u})
        need(output.validity[row] == 1 && bits(output.distances[row]) == 0,
             "typed empty valid positive zero");
    need(output.validity[9] == 1 && bits(output.distances[9]) == 0 &&
             output.validity[10] == 1 && bits(output.distances[10]) == 0,
         "signed-zero and underflow exact bits");
    need(output.validity[11] == 1 && std::isinf(output.distances[11]) &&
             output.distances[11] > 0,
         "overflow remains valid infinity without sentinel");

    auto telemetry = desc<cugeo_geometry_cuda_point_pair_metric_cursor_telemetry>();
    check(cugeo_geometry_cuda_point_pair_metric_cursor_get_telemetry(
              cursor.p, &telemetry, &diagnostic),
          diagnostic);
    need(telemetry.first_row == 0 && telemetry.row_count == 12 &&
             telemetry.scanned_rows == 12 && telemetry.null_rows == 2 &&
             telemetry.empty_rows == 3 && telemetry.evaluated_rows == 7 &&
             telemetry.valid_rows == 10 && telemetry.invalid_rows == 2 &&
             telemetry.emitted_rows == 12,
         "point-pair cumulative row telemetry");
    need(telemetry.requested_page_capacity == 3 &&
             telemetry.effective_page_capacity == 3 &&
             telemetry.maximum_emitted_page_rows == 3 &&
             telemetry.kernel_launches == 5,
         "point-pair page/kernel telemetry");
    auto info = desc<cugeo_geometry_cuda_point_pair_metric_cursor_info>();
    check(cugeo_geometry_cuda_point_pair_metric_cursor_get_info(cursor.p, &info, &diagnostic),
          diagnostic);
    need(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE && info.batches == 4 &&
             info.scanned_rows == 12 && info.emitted_rows == 12 &&
             info.submitted_launches >= 9,
         "point-pair cursor info");
}

void postgis_length_tolerance() {
    auto c = context();
    std::vector<PointRow> a{{0, 0}, {0, 0}, {1e16, 1e16}, {0, 0}, {0, 0}, {0, 0}};
    std::vector<PointRow> b{{2.7e-5, 3.6e-5}, {1e200, 0}, {1e16 + 2, 1e16 - 2},
                            {0x1.6a09e667f3badp+511, 0x1.6a09e667f3becp+511},
                            {double(FLT_MAX), 0}, {std::nextafter(double(FLT_MAX), 0.), 0}};
    uint64_t seed = 3450;
    const auto random = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return double(seed >> 11) * 0x1p-53;
    };
    for (unsigned i = 0; i < 512; ++i) {
        const double scale = std::ldexp(1., int((i * 37) % 1536) - 1024);
        const PointRow p{scale * (2 * random() - 1), scale * (2 * random() - 1)};
        a.push_back(p);
        b.push_back(i % 2 ? PointRow{p.x + scale * random() * 1e-10,
                                    p.y - scale * random() * 1e-10}
                         : PointRow{scale * (2 * random() - 1), scale * (2 * random() - 1)});
    }
    a.push_back({0, 0});
    b.push_back({0x1.6a09e667f3becp+511, 0x1.6a09e667f3badp+511});
    auto left = points(c.p, a, 0, 211);
    auto right = points(c.p, b, 0, 221);
    for (bool distance : {false, true}) {
        auto req = request(0, a.size());
        req.flags = distance ? CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE : 0;
        auto cursor = create(c.p, left.p, right.p, req);
        auto output = drain(cursor, 64);
        need(output.rows.size() == a.size() && output.distances.size() == a.size() &&
                 output.validity.size() == a.size(), "metric corpus extent");
        double maximum = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double dx = b[i].x - a[i].x, dy = b[i].y - a[i].y;
            // Volatile preserves the independent model's separate product rounding.
            volatile double xx = dx * dx, yy = dy * dy;
            const double squared = xx + yy;
            double reference = std::sqrt(squared);
            if (distance && squared < DBL_MIN)
                reference = double(std::hypot((long double)b[i].x - a[i].x,
                                              (long double)b[i].y - a[i].y));
            if (distance && !(reference < FLT_MAX)) reference = FLT_MAX;
            const double got = output.distances[i];
            need(output.rows[i] == i && output.validity[i] == 1,
                 "metric corpus row identity and validity");
            need(metric_agrees(got, reference, distance), "metric corpus classification and tolerance");
            if (!std::isfinite(reference)) continue;
            const double error = std::fabs(got - reference) / std::max(1., std::fabs(reference));
            maximum = std::max(maximum, error);
        }
        std::cout << (distance ? "distance" : "length") << " corpus rows=" << a.size()
                  << " maximum normalized deviation=" << maximum << "\n";
    }
}

// Distance's FLT_MAX sentinel is NULL to the shared distance-pairs owner.
// That owner and the cursor publish the same metric for the same pairs.
void distance_metric() {
    auto c = context();
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<PointRow> left_rows = {{0, 0},       {inf, 2}, {nan, 0}, {1, 1},
                                             {DBL_MAX, 0}, {inf, 2}, {0, 0},   {-0.0, 0}};
    const std::vector<PointRow> right_rows = {{0, 1e-170},   {inf, 2}, {nan, 0}, {1, 1},
                                              {-DBL_MAX, 0}, {inf, 3}, {3, 4},   {0.0, -0.0}};
    const uint64_t n = left_rows.size();
    auto left = points(c.p, left_rows, 0, 1501);
    auto right = points(c.p, right_rows, 0, 1601);
    const double sentinel = double(FLT_MAX);
    const std::vector<double> distance = {1e-170, sentinel, sentinel, 0., sentinel, sentinel, 5., 0.};
    const std::vector<double> length = {0., nan, nan, 0., inf, nan, 5., 0.};
    auto distance_request = request(0, n);
    distance_request.flags = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE;
    auto cursor = create(c.p, left.p, right.p, distance_request);
    const auto measured = drain(cursor, n);
    auto length_cursor = create(c.p, left.p, right.p, request(0, n));
    const auto lengths = drain(length_cursor, n);
    need(measured.rows.size() == n && lengths.rows.size() == n, "distance metric extent");
    for (uint64_t row = 0; row < n; ++row) {
        need(measured.validity[row] == 1 && metric_agrees(measured.distances[row], distance[row], true),
             "distance metric classification and tolerance");
        need(lengths.validity[row] == 1 && metric_agrees(lengths.distances[row], length[row]),
             "length metric classification and tolerance");
    }

    CUcontext native = nullptr, previous = nullptr;
    int32_t ordinal = -1;
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    check(cugeo_geometry_cuda_context_cuda_identity(c.p, &native, &ordinal, &diagnostic), diagnostic);
    need(cuCtxGetCurrent(&previous) == CUDA_SUCCESS && cuCtxSetCurrent(native) == CUDA_SUCCESS,
         "distance pairs context bind");
    std::vector<uint64_t> rows(n);
    for (uint64_t row = 0; row < n; ++row) rows[row] = row;
    CUstream stream = nullptr;
    need(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
         "distance pairs stream create");
    CUdeviceptr device_rows = 0, values = 0, valid = 0;
    // Copies run on the producer stream: a synchronous copy runs on the legacy
    // stream, which does not order the non-blocking producer stream.
    need(cuMemAlloc(&device_rows, n * 8) == CUDA_SUCCESS &&
             cuMemAlloc(&values, n * 8) == CUDA_SUCCESS && cuMemAlloc(&valid, n) == CUDA_SUCCESS &&
             cuMemcpyHtoDAsync(device_rows, rows.data(), n * 8, stream) == CUDA_SUCCESS,
         "distance pairs buffers");
    auto pairs = desc<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
    pairs.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
    pairs.operation = CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE;
    pairs.count = n;
    pairs.left_rows = pairs.right_rows = reinterpret_cast<const uint64_t*>(device_rows);
    pairs.left_rows_bytes = pairs.right_rows_bytes = n * 8;
    pairs.values = reinterpret_cast<void*>(values);
    pairs.values_bytes = n * 8;
    pairs.valid = reinterpret_cast<uint8_t*>(valid);
    pairs.valid_bytes = n;
    pairs.cuda_context = native;
    pairs.producer_stream = stream;
    pairs.device_ordinal = ordinal;
    const auto status =
        cugeo_geometry_cuda_measure_distance_pairs_device(c.p, left.p, right.p, &pairs, nullptr, &diagnostic);
    std::vector<double> published(n);
    std::vector<uint8_t> defined(n);
    bool copied = status == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                  cuMemcpyDtoHAsync(published.data(), values, n * 8, stream) == CUDA_SUCCESS &&
                  cuMemcpyDtoHAsync(defined.data(), valid, n, stream) == CUDA_SUCCESS;
    copied = cuStreamSynchronize(stream) == CUDA_SUCCESS && copied;
    cuMemFree(device_rows);
    cuMemFree(values);
    cuMemFree(valid);
    need(cuStreamDestroy(stream) == CUDA_SUCCESS && cuCtxSetCurrent(previous) == CUDA_SUCCESS,
         "distance pairs stream/context retire");
    check(status, diagnostic);
    need(copied, "distance pairs readback");
    for (uint64_t row = 0; row < n; ++row)
        need(defined[row] == (distance[row] < sentinel) &&
                 (!defined[row] || bits(published[row]) == bits(measured.distances[row])),
             "distance metric against cugeo_geometry_cuda_measure_distance_pairs_device");
}

void srid_strictness_and_failure_cleanup() {
    auto c = context();
    auto left = points(c.p,
                       {{0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL},
                        {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY}},
                       4326, 301);
    auto right = points(c.p, {{1, 1}, {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY}}, 3857,
                        401);
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    auto before = desc<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(c.p, &before, &diagnostic), diagnostic);
    cugeo_geometry_cuda_point_pair_metric_cursor* rejected = nullptr;
    auto full = request(0, 2);
    auto status = cugeo_geometry_cuda_point_pair_metric_cursor_create(
        c.p, left.p, right.p, &full, &rejected, nullptr, &diagnostic);
    need(status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH && !rejected,
         "typed empty participates in SRID error");
    auto after = desc<cugeo_geometry_cuda_memory_info>();
    check(cugeo_geometry_cuda_context_get_memory_info(c.p, &after, &diagnostic), diagnostic);
    need(after.owned_device_bytes == before.owned_device_bytes &&
             after.host_reserved_bytes == before.host_reserved_bytes,
         "failed cursor creation restores resource reservations");

    auto null_left = points(c.p,
                            {{0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL}, {2, 2}}, 4326,
                            501);
    auto null_right = points(c.p,
                             {{1, 1}, {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL}}, 3857,
                             601);
    auto suppressed = create(c.p, null_left.p, null_right.p, request(0, 2));
    const auto output = drain(suppressed, 1);
    need(output.validity == std::vector<uint8_t>({0, 0}),
         "strict NULL rows suppress mixed-SRID body error");

    auto compatible_right = points(c.p, {{1, 1}, {2, 2}}, 4326, 701);
    auto recovered = create(c.p, left.p, compatible_right.p, request(0, 2));
    need(drain(recovered, 2).rows.size() == 2,
         "successful cursor after failed creation");

    auto empty_left = points(c.p, {}, 4326, 801);
    auto empty_right = points(c.p, {}, 3857, 901);
    auto zero = create(c.p, empty_left.p, empty_right.p, request(0, 0));
    need(drain(zero, 1).rows.empty(), "empty domain suppresses SRID error");
}

// The Point PostgreSQL's geography(geometry) cast stores (PostGIS 3.6.4), on
// the host's C library: the 1e-10 degree snap to the boundary, then degree
// reduction and reflection of a Point still out of range.
void postgis_geography(double& lon, double& lat) {
    if (lon < -180.0 && -180.0 - lon <= 1e-10) lon = -180.0;
    if (lon > 180.0 && lon - 180.0 <= 1e-10) lon = 180.0;
    if (lat < -90.0 && -90.0 - lat <= 1e-10) lat = -90.0;
    if (lat > 90.0 && lat - 90.0 <= 1e-10) lat = 90.0;
    if (!(lon < -180.0 || lon > 180.0 || lat < -90.0 || lat > 90.0)) return;
    if (lon > 360.0) lon = std::remainder(lon, 360.0);
    if (lon < -360.0) lon = std::remainder(lon, -360.0);
    if (lon > 180.0) lon = -360.0 + lon;
    if (lon < -180.0) lon = 360 + lon;
    if (lon == -180.0) lon = 180.0;
    if (lon == -360.0) lon = 0.0;
    if (lat > 360.0) lat = std::remainder(lat, 360.0);
    if (lat < -360.0) lat = std::remainder(lat, -360.0);
    if (lat > 180.0) lat = 180.0 - lat;
    if (lat < -180.0) lat = -180.0 - lat;
    if (lat > 90.0) lat = 180.0 - lat;
    if (lat < -90.0) lat = -180.0 - lat;
}

// The angle PostGIS 3.6.4's ST_DistanceSphere(a, b, 1.0) returns, on the
// host's C library (radian normalization, 1e-12 coincidence test, atan2
// form), or with `geography` the angle of the Points cast to geography.
double postgis_sphere_angle(double lon0, double lat0, double lon1, double lat1,
                            bool geography) {
    if (geography) {
        postgis_geography(lon0, lat0);
        postgis_geography(lon1, lat1);
    }
    const double pi = M_PI;
    auto longitude = [pi](double lon) {
        if (lon == -1.0 * pi) return pi;
        if (lon == -2.0 * pi) return 0.0;
        if (lon > 2.0 * pi) lon = std::remainder(lon, 2.0 * pi);
        if (lon < -2.0 * pi) lon = std::remainder(lon, -2.0 * pi);
        if (lon > pi) lon = -2.0 * pi + lon;
        if (lon < -1.0 * pi) lon = 2.0 * pi + lon;
        if (lon == -2.0 * pi) lon *= -1.0;
        return lon;
    };
    auto latitude = [pi](double lat) {
        if (lat > 2.0 * pi) lat = std::remainder(lat, 2.0 * pi);
        if (lat < -2.0 * pi) lat = std::remainder(lat, -2.0 * pi);
        if (lat > pi) lat = pi - lat;
        if (lat < -1.0 * pi) lat = -1.0 * pi - lat;
        if (lat > M_PI_2) lat = pi - lat;
        if (lat < -1.0 * M_PI_2) lat = -1.0 * pi - lat;
        return lat;
    };
    const double s_lat = latitude(pi * lat0 / 180.0), s_lon = longitude(pi * lon0 / 180.0);
    const double e_lat = latitude(pi * lat1 / 180.0), e_lon = longitude(pi * lon1 / 180.0);
    if (std::fabs(s_lat - e_lat) <= 1e-12 && std::fabs(s_lon - e_lon) <= 1e-12) return 0.0;
    const double d_lon = e_lon - s_lon;
    const double a1 = std::cos(e_lat) * std::sin(d_lon);
    const double a2 = std::cos(s_lat) * std::sin(e_lat) - std::sin(s_lat) * std::cos(e_lat) * std::cos(d_lon);
    return std::atan2(std::sqrt(a1 * a1 + a2 * a2),
                      std::sin(s_lat) * std::sin(e_lat) + std::cos(s_lat) * std::cos(e_lat) * std::cos(d_lon));
}

// The SPHERE metric, and with GEOGRAPHY of the Points cast to geography,
// against the PostGIS model within the contract's 2^-50 radians: coincident
// and nearly coincident Points, antipodes, the poles, both sides of the
// antimeridian, out-of-range and huge ordinates (whose exact degree reduction
// differs from the radian one), ordinates within the cast's 1e-10 nudge,
// signed zeros, Z ignored; NaN for a NaN or infinite ordinate; NULL and EMPTY
// by the row rules.
void sphere_metric() {
    auto c = context();
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<PointRow> left_rows = {
        {-73.98, 40.75}, {-73.98, 40.75}, {0, 0},     {0, 0},      {0, 90},    {0, 90},
        {179.9, 10},     {180, 0},        {0, 100},   {540, 0},    {-0.0, 0},  {1e-9, 0},
        {10, 20, 5, 0, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZ}, {nan, 0}, {inf, 0}, {1e300, 1e300},
        {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL}, {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY}, {-122.4194, 37.7749},
        {180.00000000005, 90.00000000005}};
    const std::vector<PointRow> right_rows = {
        {-73.97, 40.76}, {-73.98, 40.75}, {180, 0},   {0, 1e-9},   {180, 90},  {0, -90},
        {-179.9, -10},   {-180, 0},       {0, 80},    {-180, 0},   {0.0, -0.0}, {0, 0},
        {-10, -20, -5, 0, CUGEO_GEOMETRY_CUDA_NONEMPTY, CUGEO_GEOMETRY_CUDA_XYZ}, {0, 0}, {0, 0}, {0, 0},
        {1, 1},          {1, 1},          {151.2093, -33.8688},
        {-180, 90}};
    const uint64_t n = left_rows.size();
    auto left = points(c.p, left_rows, 4326, 2501);
    auto right = points(c.p, right_rows, 4326, 2601);
    for (const bool geography : {false, true}) {
        auto sphere_request = request(0, n);
        sphere_request.flags = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE |
                               (geography ? uint32_t{CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY} : 0u);
        auto cursor = create(c.p, left.p, right.p, sphere_request);
        const auto measured = drain(cursor, 7);
        need(measured.rows.size() == n, "sphere metric extent");
        for (uint64_t row = 0; row < n; ++row) {
            need(measured.rows[row] == row, "sphere metric original row order");
            if (left_rows[row].state == CUGEO_GEOMETRY_CUDA_NULL || right_rows[row].state == CUGEO_GEOMETRY_CUDA_NULL) {
                need(measured.validity[row] == 0, "sphere metric strict NULL");
                continue;
            }
            need(measured.validity[row] == 1, "sphere metric validity");
            if (left_rows[row].state == CUGEO_GEOMETRY_CUDA_EMPTY || right_rows[row].state == CUGEO_GEOMETRY_CUDA_EMPTY) {
                need(bits(measured.distances[row]) == 0, "sphere metric typed empty +0");
                continue;
            }
            const double expected = postgis_sphere_angle(left_rows[row].x, left_rows[row].y,
                                                         right_rows[row].x, right_rows[row].y,
                                                         geography);
            const double actual = measured.distances[row];
            if (std::isnan(expected) ? !std::isnan(actual)
                                     : !(std::fabs(actual - expected) <= std::ldexp(1.0, -50)))
                throw std::runtime_error(
                    "sphere metric within 2^-50 radians of PostGIS's angle: row " +
                    std::to_string(row) + (geography ? " geography " : " ") +
                    std::to_string(actual) + " against " + std::to_string(expected) +
                    ", difference " + std::to_string(actual - expected));
        }
        need(bits(measured.distances[1]) == 0 && bits(measured.distances[7]) == 0 &&
                 bits(measured.distances[10]) == 0,
             "sphere metric coincident Points after normalization are +0");
        need(!geography || bits(measured.distances[15]) == 0,
             "a geography cast reduces a huge Point in degrees exactly, to (0, 0)");
    }

    auto both = request(0, n);
    both.flags = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE | CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE;
    cugeo_geometry_cuda_point_pair_metric_cursor* raw = nullptr;
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    need(cugeo_geometry_cuda_point_pair_metric_cursor_create(c.p, left.p, right.p, &both, &raw, nullptr,
                                                &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
             !raw,
         "sphere and distance flags together");
    // The geography cast labels SRID 0 as 4326; SPHERE alone keeps both labels.
    auto unlabeled = points(c.p, left_rows, 0, 2701);
    for (const bool geography : {false, true}) {
        auto labels = request(0, n);
        labels.flags = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE |
                       (geography ? uint32_t{CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY} : 0u);
        const auto status = cugeo_geometry_cuda_point_pair_metric_cursor_create(
            c.p, unlabeled.p, right.p, &labels, &raw, nullptr, &diagnostic);
        cugeo_geometry_cuda_point_pair_metric_cursor_release(raw);
        raw = nullptr;
        need(geography ? status == CUGEO_GEOMETRY_CUDA_SUCCESS : status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
             "SRID 0 beside 4326: geography reads it as 4326, the sphere metric alone does not");
    }
    auto alone = request(0, n);
    alone.flags = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY;
    need(cugeo_geometry_cuda_point_pair_metric_cursor_create(c.p, left.p, right.p, &alone, &raw, nullptr,
                                                &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
             !raw,
         "geography flag without the sphere metric");
}

// GEOGRAPHY reads SRIDs per row: per-value labels mixing 0 and 4326 are
// measured against the PostGIS model; a row with two present operands and
// another SRID is CUGEO_GEOMETRY_CUDA_UNSUPPORTED (before a mixed-SRID error), uniform or
// per-value, unless its other operand is NULL or the request does not
// declare it; SPHERE alone keeps raw labels.
void geography_srid_rows() {
    auto c = context();
    const std::vector<PointRow> left_rows = {
        {-73.98, 40.75}, {0, 0}, {179.9, 10}, {0, 90}, {10, 20}, {-122.4194, 37.7749},
        {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_EMPTY}};
    std::vector<PointRow> right_rows = {
        {-73.97, 40.76}, {180, 0}, {-179.9, -10}, {0, -90}, {0, 0, 0, 0, CUGEO_GEOMETRY_CUDA_NULL},
        {151.2093, -33.8688}, {1, 1}};
    const uint64_t n = left_rows.size();
    // Row 4's 3857 has a NULL partner, so no row demands it.
    const std::vector<int32_t> left_labels = {0, 4326, 0, 4326, 3857, 0, 4326};
    const std::vector<int32_t> right_labels = {4326, 0, 0, 4326, 0, 4326, 0};
    auto left = points(c.p, left_rows, 0, 3001, left_labels);
    auto uniform_4326 = points(c.p, right_rows, 4326, 3101);
    auto uniform_0 = points(c.p, right_rows, 0, 3201);
    auto per_value = points(c.p, right_rows, 0, 3301, right_labels);
    auto geography = request(0, n);
    geography.flags = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE | CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY;
    for (const auto* right : {&uniform_4326, &uniform_0, &per_value}) {
        auto cursor = create(c.p, left.p, right->p, geography);
        const auto measured = drain(cursor, 3);
        need(measured.rows.size() == n, "geography per-value extent");
        for (uint64_t row = 0; row < n; ++row) {
            need(measured.rows[row] == row, "geography per-value row order");
            if (right_rows[row].state == CUGEO_GEOMETRY_CUDA_NULL) {
                need(measured.validity[row] == 0, "geography per-value strict NULL");
                continue;
            }
            need(measured.validity[row] == 1, "geography per-value validity");
            if (left_rows[row].state == CUGEO_GEOMETRY_CUDA_EMPTY) {
                need(bits(measured.distances[row]) == 0, "geography per-value typed empty +0");
                continue;
            }
            const double expected = postgis_sphere_angle(left_rows[row].x, left_rows[row].y,
                                                         right_rows[row].x, right_rows[row].y, true);
            need(std::fabs(measured.distances[row] - expected) <= std::ldexp(1.0, -50),
                 "geography per-value labels 0 and 4326 within 2^-50 radians of PostGIS's angle");
        }
    }

    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    auto status_of = [&](const Geometry& l, const Geometry& r,
                         const cugeo_geometry_cuda_point_pair_metric_request& input) {
        cugeo_geometry_cuda_point_pair_metric_cursor* raw = nullptr;
        const auto status = cugeo_geometry_cuda_point_pair_metric_cursor_create(c.p, l.p, r.p, &input, &raw,
                                                                  nullptr, &diagnostic);
        need(!status == (raw != nullptr), "cursor exactly on success");
        cugeo_geometry_cuda_point_pair_metric_cursor_release(raw);
        return status;
    };
    auto sphere = request(0, n);
    sphere.flags = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE;
    need(status_of(left, uniform_4326, sphere) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
         "SPHERE alone: per-value 0 beside 4326 is a mixed-SRID error");

    // Row 2 holds (0, 3857); row 6 (4326, 3857) with an EMPTY left operand.
    auto unsupported_labels = right_labels;
    unsupported_labels[2] = 3857;
    auto unsupported = points(c.p, right_rows, 0, 3401, unsupported_labels);
    need(status_of(left, unsupported, geography) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
         "geography: a demanded per-value 3857 row is unsupported, not mixed");
    need(status_of(left, unsupported, sphere) == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
         "SPHERE alone: raw labels give a mixed-SRID error first");
    auto after_row_2 = request(3, n - 3);
    after_row_2.flags = geography.flags;
    need(status_of(left, unsupported, after_row_2) == CUGEO_GEOMETRY_CUDA_SUCCESS,
         "geography: an undeclared 3857 row is not demanded");
    auto empty_labels = right_labels;
    empty_labels[6] = 3857;
    auto empty_unsupported = points(c.p, right_rows, 0, 3501, empty_labels);
    need(status_of(left, empty_unsupported, after_row_2) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
         "geography: a typed EMPTY operand demands its row's SRIDs");
    auto uniform_3857 = points(c.p, right_rows, 3857, 3601);
    need(status_of(left, uniform_3857, geography) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
         "geography: uniform 3857 is unsupported");
    auto only_row_4 = request(4, 1);
    only_row_4.flags = geography.flags;
    need(status_of(left, uniform_3857, only_row_4) == CUGEO_GEOMETRY_CUDA_SUCCESS,
         "geography: a NULL partner suppresses the SRID refusal");
    // Equal SRIDs the cast does not read are refused too, not measured.
    auto left_3857 = points(c.p, left_rows, 3857, 3701);
    need(status_of(left_3857, uniform_3857, geography) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
         "geography: uniform 3857 on both operands is unsupported");
    need(status_of(left_3857, uniform_3857, sphere) == CUGEO_GEOMETRY_CUDA_SUCCESS,
         "SPHERE alone: equal 3857 labels are measured");
    auto row_5_labels = right_labels;
    row_5_labels[5] = 3857;
    auto left_row_5_labels = left_labels;
    left_row_5_labels[5] = 3857;
    auto left_row_5 = points(c.p, left_rows, 0, 3801, left_row_5_labels);
    auto right_row_5 = points(c.p, right_rows, 0, 3901, row_5_labels);
    need(status_of(left_row_5, right_row_5, after_row_2) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
         "geography: a per-value row of 3857 on both operands is unsupported");
}

void guards_capacity_and_cancel() {
    auto c = context(1);
    auto left = points(c.p, {{0, 0}, {1, 0}}, 0, 1001);
    auto right = points(c.p, {{3, 4}, {1, 1}}, 0, 1101);
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_pair_metric_cursor* raw = nullptr;
    auto bad = request(0, 1);
    bad.flags = CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY << 1;
    need(cugeo_geometry_cuda_point_pair_metric_cursor_create(c.p, left.p, right.p, &bad,
                                                &raw, nullptr,
                                                &diagnostic) ==
                 CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
             !raw,
         "point-pair request flags");
    auto short_right = points(c.p, {{0, 0}}, 0, 1201);
    auto complete = request(0, 2);
    need(cugeo_geometry_cuda_point_pair_metric_cursor_create(
              c.p, left.p, short_right.p, &complete, &raw, nullptr,
              &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
             !raw,
         "point-pair same row domain");
    auto outside = request(2, 1);
    need(cugeo_geometry_cuda_point_pair_metric_cursor_create(c.p, left.p, right.p, &outside,
                                                &raw, nullptr,
                                                &diagnostic) ==
                 CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
             !raw,
         "point-pair range guard");

    auto cursor = create(c.p, left.p, right.p, complete);
    Result none;
    need(cugeo_geometry_cuda_point_pair_metric_cursor_next(cursor.p, 0, &none.p, nullptr,
                                              &diagnostic) ==
                 CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
             !none.p,
         "point-pair zero page capacity guard");
    need(cugeo_geometry_cuda_point_pair_metric_cursor_next(cursor.p, 2, &none.p, nullptr,
                                              &diagnostic) ==
                 CUGEO_GEOMETRY_CUDA_CAPACITY &&
             !none.p,
         "point-pair retryable capacity");
    auto info = desc<cugeo_geometry_cuda_point_pair_metric_cursor_info>();
    check(cugeo_geometry_cuda_point_pair_metric_cursor_get_info(cursor.p, &info, &diagnostic),
          diagnostic);
    need(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE && info.batches == 0 &&
             info.scanned_rows == 0 && info.emitted_rows == 0,
         "capacity does not advance continuation");
    auto output = drain(cursor, 1);
    need(output.rows == std::vector<uint64_t>({0, 1}),
         "capacity retry preserves full order");

    auto window = create(c.p, left.p, right.p, request(1, 1));
    output = drain(window, 1);
    need(output.rows == std::vector<uint64_t>({1}),
         "point-pair window preserves original row identity");

    auto cancelled = create(c.p, left.p, right.p, complete);
    check(cugeo_geometry_cuda_point_pair_metric_cursor_cancel(cancelled.p, &diagnostic),
          diagnostic);
    need(cugeo_geometry_cuda_point_pair_metric_cursor_next(cancelled.p, 1, &none.p, nullptr,
                                              &diagnostic) ==
                 CUGEO_GEOMETRY_CUDA_CANCELLED &&
             !none.p,
         "point-pair cancellation prevents publication");
    info = desc<cugeo_geometry_cuda_point_pair_metric_cursor_info>();
    check(cugeo_geometry_cuda_point_pair_metric_cursor_get_info(cancelled.p, &info,
                                                   &diagnostic),
          diagnostic);
    need(info.state == CUGEO_GEOMETRY_CUDA_CURSOR_CANCELLED &&
             info.terminal_status == CUGEO_GEOMETRY_CUDA_CANCELLED && info.batches == 0,
         "point-pair cancelled terminal info");
}

void page_and_lease_lifetime() {
    auto c = context();
    auto left = points(c.p, {{0, 0}}, 4326, 1301);
    auto right = points(c.p, {{3, 4}}, 4326, 1401);
    auto cursor = create(c.p, left.p, right.p, request(0, 1));
    auto diagnostic = desc<cugeo_geometry_cuda_diagnostic>();
    Result result;
    check(cugeo_geometry_cuda_point_pair_metric_cursor_next(cursor.p, 1, &result.p, nullptr,
                                               &diagnostic),
          diagnostic);
    CUcontext native = nullptr, previous = nullptr;
    int32_t ordinal = -1;
    check(cugeo_geometry_cuda_context_cuda_identity(c.p, &native, &ordinal, &diagnostic),
          diagnostic);
    cugeo_geometry_cuda_point_pair_metric_cursor_release(cursor.p);
    cursor.p = nullptr;
    cugeo_geometry_cuda_geometry_release(left.p);
    left.p = nullptr;
    cugeo_geometry_cuda_geometry_release(right.p);
    right.p = nullptr;
    cugeo_geometry_cuda_context_release(c.p);
    c.p = nullptr;

    uint64_t row = UINT64_MAX;
    double distance = -1;
    uint8_t validity = 0;
    check(cugeo_geometry_cuda_result_copy_point_pair_metrics_host(
              result.p, &row, &distance, &validity, 1, &diagnostic),
          diagnostic);
    need(row == 0 && metric_agrees(distance, 5.) &&
             validity == 1,
         "result page outlives cursor/inputs/context handle");

    cugeo_geometry_cuda_result_info result_info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_result_info);
    check(cugeo_geometry_cuda_result_get_info(result.p, &result_info, &diagnostic),
          diagnostic);
    auto view = desc<cugeo_geometry_cuda_cuda_point_pair_metric_result_view>();
    need(cuCtxGetCurrent(&previous) == CUDA_SUCCESS &&
             cuCtxSetCurrent(native) == CUDA_SUCCESS,
         "lease context bind");
    CUstream stream = nullptr;
    need(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
         "lease stream create");
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    check(cugeo_geometry_cuda_result_borrow_point_pair_metrics_device(
              result.p, stream, &view, &lease, &diagnostic),
          diagnostic);
    need(view.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_PAIR_METRICS && view.length == 1 &&
             view.capacity == 1 && view.source_rows && view.distances &&
             view.validity && view.cuda_context == native &&
             view.device_ordinal == ordinal,
         "typed point-pair metric device lease");
    uint64_t device_row = UINT64_MAX;
    double device_distance = -1;
    uint8_t device_validity = 0;
    need(cuMemcpyDtoHAsync(&device_row,
                           reinterpret_cast<CUdeviceptr>(view.source_rows),
                           sizeof(device_row), stream) == CUDA_SUCCESS &&
             cuMemcpyDtoHAsync(&device_distance,
                               reinterpret_cast<CUdeviceptr>(view.distances),
                               sizeof(device_distance), stream) == CUDA_SUCCESS &&
             cuMemcpyDtoHAsync(&device_validity,
                               reinterpret_cast<CUdeviceptr>(view.validity),
                               sizeof(device_validity), stream) == CUDA_SUCCESS,
         "typed lease device reads");
    cugeo_geometry_cuda_result_release(result.p);
    result.p = nullptr;
    check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
    need(device_row == 0 &&
             bits(device_distance) == bits(distance) &&
             device_validity == 1,
         "lease outlives result and blocks through consumer reads");
    need(cuStreamDestroy(stream) == CUDA_SUCCESS &&
             cuCtxSetCurrent(previous) == CUDA_SUCCESS,
         "lease stream/context retire");
}

int main() {
    try {
        exact_null_empty_z_pages();
        postgis_length_tolerance();
        distance_metric();
        sphere_metric();
        geography_srid_rows();
        srid_strictness_and_failure_cleanup();
        guards_capacity_and_cancel();
        page_and_lease_lifetime();
        std::cout << "aligned point-pair metric cursor passes\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
