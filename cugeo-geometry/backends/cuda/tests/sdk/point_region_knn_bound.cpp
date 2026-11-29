// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_region_nearest_fixture.hpp"

#include <cfloat>
#include <random>

namespace {

cugeo_geometry_cuda_point_region_knn_bound_request bound_request(
    const Handles& handles, uint64_t first, uint64_t count, uint64_t k,
    uint32_t aggregate = CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG,
    uint32_t direction = CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER) {
    const auto nearest = request(handles, first, count, k);
    auto out = descriptor<cugeo_geometry_cuda_point_region_knn_bound_request>();
    out.distance_mode = nearest.distance_mode;
    out.aggregate = aggregate;
    out.direction = direction;
    out.first_query = first;
    out.query_count = count;
    out.k = k;
    out.expected_query_identity = nearest.expected_query_identity;
    out.expected_region_identity = nearest.expected_region_identity;
    return out;
}

struct Certificate {
    uint64_t query;
    double upper;
};

std::vector<Certificate> drain_upper(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor, uint64_t capacity) {
    std::vector<Certificate> output;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    for (;;) {
        auto cursor_info =
            descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(
                 cursor, &cursor_info, &diagnostic),
             diagnostic, "certificate cursor info");
        if (cursor_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        cugeo_geometry_cuda_result* page = nullptr;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
                 cursor, capacity, &page, &stats, &diagnostic),
             diagnostic, "certificate cursor next");
        auto info = descriptor<cugeo_geometry_cuda_result_info>();
        call(cugeo_geometry_cuda_result_get_info(page, &info, &diagnostic), diagnostic,
             "certificate page info");
        std::vector<uint64_t> rows(info.length);
        std::vector<double> values(info.length);
        call(cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(
                 page, rows.data(), values.data(), info.length, &diagnostic),
             diagnostic, "copy certificate page");
        // A request whose k exceeds the eligible targets writes its pages
        // unproved in one launch and skips the finite-count reduction.
        const bool reduced = stats.primitive_calls == 1;
        bool unproved = true;
        for (const double value : values) unproved = unproved && std::isinf(value);
        expect(info.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND &&
                   info.length <= capacity &&
                   stats.output_count == info.length &&
                   stats.kernel_launches >= 1 &&
                   (reduced ? stats.primitive_scratch_bytes &&
                                  stats.scratch_bytes >=
                                      stats.primitive_scratch_bytes
                            : !stats.primitive_calls && unproved),
               "certificate page shape mismatch");
        for (uint64_t i = 0; i < info.length; ++i)
            output.push_back({rows[i], values[i]});
        cugeo_geometry_cuda_result_release(page);
    }
    return output;
}

std::vector<double> exact_averages(Handles& handles, uint64_t query_count,
                                   uint64_t k) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto nearest_request = request(handles, 0, query_count, k);
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_nearest_cursor_create(
             handles.context, handles.queries, handles.index,
             &nearest_request, &cursor, nullptr, &diagnostic),
         diagnostic, "exact cursor create");
    const auto pairs = drain(cursor, 64, 1ull << 29);
    cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    std::vector<double> sums(query_count, 0.0);
    std::vector<uint64_t> counts(query_count, 0);
    for (const auto& row : pairs) {
        volatile double sum = sums[row.query];
        sum = sum + row.distance;
        sums[row.query] = sum;
        ++counts[row.query];
    }
    for (uint64_t row = 0; row < sums.size(); ++row)
        sums[row] = counts[row] == k ? sums[row] / double(k) : INFINITY;
    return sums;
}

// Small-k admission must not depend on unused wider kernel instantiations.
void narrow_request_certificates() {
    HostPoints points({{0.0, 0.0}, {10.0, 10.0}});
    HostRegions regions({
        polygon(rectangle(1.0, 1.0, 2.0, 2.0)),
        polygon(rectangle(3.0, 3.0, 4.0, 4.0)),
        polygon(rectangle(5.0, 5.0, 6.0, 6.0)),
        polygon(rectangle(7.0, 7.0, 8.0, 8.0)),
        polygon(rectangle(9.0, 9.0, 10.0, 10.0)),
    });
    auto handles = prepare(points, regions);
    const auto exact = exact_averages(handles, 2, 5);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    for (uint32_t flags : {uint32_t{0}, uint32_t{CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT},
                           uint32_t{CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES}}) {
        for (uint32_t direction : {uint32_t{CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER},
                                   uint32_t{CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER}}) {
            auto request = bound_request(handles, 0, 2, 5,
                                         CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG, direction);
            request.flags = direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER ? flags : 0;
            cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
            call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
                     handles.context, handles.queries, handles.index,
                     &request, &cursor, nullptr, &diagnostic),
                 diagnostic, "small-k certificate cursor create");
            const auto certificates = drain_upper(cursor, 1);
            expect(certificates.size() == 2, "small-k cursor lost rows");
            for (size_t row = 0; row < certificates.size(); ++row)
                expect(certificates[row].query == row &&
                           std::isfinite(certificates[row].upper) &&
                           (direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER
                                ? certificates[row].upper >= exact[row]
                                : certificates[row].upper <= exact[row]),
                       "small-k certificate did not bound exact KNN AVG");
            cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
        }
    }
}

void finite_and_fallback_certificates() {
    const auto adjacent = std::nextafter(1.0, 2.0);
    HostPoints points({
        {0.0, 0.0}, {5.0, 5.0}, {-2.0, 3.0},
        {1000000.25, -999999.75}, {adjacent, -adjacent},
        {0.0, 0.0, CUGEO_GEOMETRY_CUDA_NULL}, {0.0, 0.0, CUGEO_GEOMETRY_CUDA_EMPTY},
    });
    HostRegions regions({
        polygon(rectangle(-1.0, -1.0, 1.0, 1.0),
                {rectangle(-0.25, -0.25, 0.25, 0.25)}),
        multipolygon({rectangle(4.0, 4.0, 4.5, 4.5),
                      rectangle(8.0, 8.0, 9.0, 9.0)}),
        polygon(rectangle(-4.0, 2.0, -3.0, 4.0)),
        polygon(rectangle(999999.0, -1000001.0,
                          1000002.0, -999998.0)),
        polygon(rectangle(adjacent, adjacent, adjacent + 0.5,
                          adjacent + 0.5)),
        null_polygon(), empty_polygon(),
    });
    auto handles = prepare(points, regions);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    for (uint64_t k : {1ull, 3ull, 5ull}) {
        const auto exact = exact_averages(handles, 7, k);
        auto upper_request = bound_request(handles, 0, 7, k);
        cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
        auto create_stats = descriptor<cugeo_geometry_cuda_stats>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
                 handles.context, handles.queries, handles.index,
                 &upper_request, &cursor, &create_stats, &diagnostic),
             diagnostic, "certificate cursor create");
        // Creation of a seeded cursor launches the seed kernel, which
        // kernel_launches counts (contracts/point-region-knn-bound.md,
        // "Execution and lifetime").
        expect(create_stats.kernel_launches >= 1,
               "certificate build launch accounting mismatch");
        const auto certificates = drain_upper(cursor, 2);
        expect(certificates.size() == 7,
               "certificate cursor lost query rows");
        for (uint64_t row = 0; row < 5; ++row)
            expect(certificates[row].query == row &&
                       std::isfinite(certificates[row].upper) &&
                       certificates[row].upper >= exact[row],
                   "finite certificate did not dominate exact KNN AVG");
        expect(std::isinf(certificates[5].upper) &&
                   std::isinf(certificates[6].upper),
               "NULL/empty query did not request exact fallback");
        auto telemetry = descriptor<
            cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
                 cursor, &telemetry, &diagnostic),
             diagnostic, "certificate telemetry");
        // Five nonempty queries get finite certificates and the NULL and
        // EMPTY queries fallbacks, over ceil(7 / 2) pages. UPPER with
        // k <= 32 takes the seeded path, which retains a 16 x 16 x k seed
        // directory (contracts/point-region-knn-bound.md, "Two execution
        // paths").
        expect(telemetry.completed_query_rows == 7 &&
                   telemetry.finite_certificates == 5 &&
                   telemetry.fallback_certificates == 2 &&
                   telemetry.certificate_pages == 4 &&
                   telemetry.grid_cells == 256 &&
                   telemetry.retained_seed_rows == 256 * k &&
                   telemetry.index_preparation_count == 1 &&
                   telemetry.index_reuse_count >= 1,
               "certificate telemetry/reuse mismatch");
        cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
    }

    auto too_few = bound_request(handles, 0, 7, 6);
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             handles.context, handles.queries, handles.index, &too_few,
             &cursor, nullptr, &diagnostic),
         diagnostic, "too-few-target cursor create");
    for (const auto& value : drain_upper(cursor, 2))
        expect(std::isinf(value.upper),
               "fewer-than-k targets did not request exact fallback");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);

    for (uint64_t invalid : {uint64_t{0}, uint64_t(INT32_MAX) + 1}) {
        auto unsupported = bound_request(handles, 0, 7, invalid);
        cursor = reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(1);
        expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
                   handles.context, handles.queries, handles.index,
                   &unsupported, &cursor, nullptr, &diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
                   !cursor,
               "unproved certificate k was accepted");
    }
    auto maximum = bound_request(handles, 0, 7, 32);
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             handles.context, handles.queries, handles.index, &maximum,
             &cursor, nullptr, &diagnostic),
         diagnostic, "k=32 certificate cursor create");
    for (const auto& value : drain_upper(cursor, 2))
        expect(std::isinf(value.upper),
               "k=32 with too few witnesses did not fail closed");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
}

// A query whose directed-up reach to the root box's farthest corner, plus
// the witness guard over the root's magnitude, is at or above the binary32
// maximum stays unproved: UPPER +INFINITY, LOWER -INFINITY
// (contracts/point-region-knn-bound.md, "Admitted profile"). Both targets
// sit at the origin, so the root box is {0, 0, 0, 0}; the query's reach is
// 2^78 below FLT_MAX, inside its guard of about 2^82, so only the guard
// decides. A query at (1, 0) beside it keeps finite certificates. The index
// has two rows because a one-row index proves no certificate at all.
void root_reach_at_binary32_maximum_is_unproved() {
    HostPoints points({{1.0, 0.0}, {0x1.fffffdffffff8p+127, 0.0}});
    HostRegions regions({polygon(rectangle(0.0, 0.0, 0.0, 0.0)),
                         polygon(rectangle(0.0, 0.0, 0.0, 0.0))});
    auto handles = prepare(points, regions);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    for (const uint32_t direction :
         {uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER), uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER)}) {
        auto bound = bound_request(handles, 0, 2, 1, CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG,
                                   direction);
        cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
                 handles.context, handles.queries, handles.index, &bound,
                 &cursor, nullptr, &diagnostic),
             diagnostic, "root reach cursor create");
        const auto certificates = drain_upper(cursor, 2);
        cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
        const bool upper = direction == CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER;
        expect(certificates.size() == 2 && certificates[0].query == 0 &&
                   certificates[1].query == 1,
               "root reach certificate rows mismatch");
        expect(std::isfinite(certificates[0].upper) &&
                   (upper ? certificates[0].upper >= 1.0
                          : certificates[0].upper <= 1.0),
               "query at (1, 0) lost its finite certificate");
        expect(certificates[1].upper == (upper ? INFINITY : -INFINITY),
               "query whose guarded root reach reaches FLT_MAX was proved");
    }
}

// Every finite certificate must dominate the exact KNN AVG, whatever the
// target shapes: witnesses come from grid-cell seeds and from the BVH
// subtree near each query, and each is bounded through a one-ULP strip of a
// box side that holds a region vertex. Long thin boxes, triangles whose box
// corners are far from the shape, multipolygons and far queries exercise
// both sources and every strip.
void random_certificates_dominate_exact() {
    std::mt19937_64 random(0x6b6e6e41ULL);
    std::uniform_real_distribution<double> near(-20.0, 20.0);
    std::uniform_real_distribution<double> size(0.01, 3.0);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::vector<RegionRow> rows;
    for (int target = 0; target < 400; ++target) {
        const double x = near(random), y = near(random);
        const double w = size(random), h = size(random);
        switch (target % 4) {
        case 0:
            rows.push_back(polygon(rectangle(x, y, x + w, y + h)));
            break;
        case 1:  // long thin box
            rows.push_back(polygon(rectangle(x, y, x + 8.0 * w, y + 0.01)));
            break;
        case 2: {  // triangle touching its box at three points only
            Ring ring{{x, y}, {x + w, y + unit(random) * h},
                      {x + unit(random) * w, y + h}, {x, y}};
            rows.push_back(polygon(ring));
            break;
        }
        default:
            rows.push_back(multipolygon(
                {rectangle(x, y, x + w, y + h),
                 rectangle(x + 5.0, y - 4.0, x + 5.0 + h, y - 4.0 + w)}));
        }
    }
    std::vector<PointRow> points;
    for (int query = 0; query < 3000; ++query)
        points.push_back(query % 50 == 0
                             ? PointRow{near(random) * 10.0, near(random) * 10.0}
                             : PointRow{near(random), near(random)});
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 29,
                           4326, 4326, 1024, 256);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    for (uint64_t k : {1ull, 5ull, 8ull, 13ull}) {
        const auto exact = exact_averages(handles, points.size(), k);
        auto upper_request = bound_request(handles, 0, points.size(), k);
        cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
                 handles.context, handles.queries, handles.index,
                 &upper_request, &cursor, nullptr, &diagnostic),
             diagnostic, "random certificate cursor create");
        auto admitted = descriptor<
            cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
                 cursor, &admitted, &diagnostic),
             diagnostic, "random certificate admitted page");
        const auto certificates =
            drain_upper(cursor, admitted.admitted_page_rows);
        cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
        expect(certificates.size() == points.size(),
               "random certificate cursor lost query rows");
        uint64_t finite = 0;
        for (const auto& certificate : certificates) {
            expect(certificate.query < exact.size(),
                   "random certificate row out of range");
            if (!std::isfinite(certificate.upper)) continue;
            ++finite;
            expect(certificate.upper >= exact[certificate.query],
                   "random certificate did not dominate exact KNN AVG");
        }
        expect(finite == points.size(),
               "random certificates fell back without cause");
    }
}

void evidence_capacity_and_lifecycle() {
    const double outside_float = double(FLT_MAX) * 2.0;
    HostPoints extreme_points({{0.0, 0.0}, {outside_float, 0.0}});
    HostRegions extreme_regions({
        polygon(rectangle(0.0, 0.0, 1.0, 1.0)),
        polygon(rectangle(outside_float, 0.0,
                          std::nextafter(outside_float, INFINITY), 1.0)),
    });
    auto extreme = prepare(extreme_points, extreme_regions);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto extreme_request = bound_request(extreme, 0, 2, 1);
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             extreme.context, extreme.queries, extreme.index,
             &extreme_request, &cursor, nullptr, &diagnostic),
         diagnostic, "out-of-FP32 cursor create");
    for (const auto& value : drain_upper(cursor, 2))
        expect(std::isinf(value.upper),
               "missing finite-bounds evidence did not force exact fallback");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);

    std::vector<PointRow> capacity_rows(6, PointRow{0.5, 0.5});
    auto handles = prepare(
        HostPoints(capacity_rows),
        HostRegions({polygon(rectangle(0.0, 0.0, 1.0, 1.0)),
                     polygon(rectangle(2.0, 2.0, 3.0, 3.0))}),
        1ull << 29, 4326, 4326, 1024, 2);
    auto upper_request = bound_request(handles, 0, 6, 1);
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             handles.context, handles.queries, handles.index,
             &upper_request, &cursor, nullptr, &diagnostic),
         diagnostic, "capacity cursor create");
    // The admitted page is sized from the device budget, not the two-row
    // point tile: it covers all six query rows, and only a larger page is
    // rejected (retryably).
    auto admitted =
        descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
             cursor, &admitted, &diagnostic),
         diagnostic, "admitted certificate page telemetry");
    expect(admitted.admitted_page_rows == 6,
           "certificate page was not sized to the query domain");
    cugeo_geometry_cuda_result* rejected = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
               cursor, 7, &rejected, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_CAPACITY &&
               !rejected,
           "oversized certificate page was not retryable");
    auto retry_info =
        descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(
             cursor, &retry_info, &diagnostic),
         diagnostic, "capacity retry info");
    expect(retry_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_ACTIVE &&
               !retry_info.batches && !retry_info.completed_query_rows,
           "capacity rejection advanced certificate continuation");
    expect(drain_upper(cursor, 2).size() == 6,
           "capacity retry lost certificate rows");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);

    HostPoints safe_points({{0.5, 0.5}});
    HostRegions safe_regions({
        polygon(rectangle(0.0, 0.0, 1.0, 1.0)),
        polygon(rectangle(2.0, 2.0, 3.0, 3.0)),
    });
    auto safe = prepare(safe_points, safe_regions);
    auto safe_request = bound_request(safe, 0, 1, 1);
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             safe.context, safe.queries, safe.index, &safe_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "lifetime cursor create");
    cugeo_geometry_cuda_result* page = nullptr;
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
             cursor, 1, &page, nullptr, &diagnostic),
         diagnostic, "lifetime cursor next");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
    uint64_t row = UINT64_MAX;
    double upper = INFINITY;
    call(cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(
             page, &row, &upper, 1, &diagnostic),
         diagnostic, "page after cursor release");
    expect(row == 0 && std::isfinite(upper),
           "certificate page did not outlive cursor");
    uint64_t wrong_target = UINT64_MAX;
    double wrong_distance = -1.0;
    expect(cugeo_geometry_cuda_result_copy_point_region_nearest_pairs_host(
               page, &row, &wrong_target, &wrong_distance, 1,
               &diagnostic) == CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
           "certificate page was accepted as an exact-nearest result");

    CUcontext native = nullptr;
    CUcontext previous = nullptr;
    int32_t ordinal = -1;
    call(cugeo_geometry_cuda_context_cuda_identity(safe.context, &native, &ordinal,
                                     &diagnostic),
         diagnostic, "certificate CUDA identity");
    expect(cuCtxGetCurrent(&previous) == CUDA_SUCCESS &&
               cuCtxSetCurrent(native) == CUDA_SUCCESS,
           "certificate lease context bind failed");
    CUstream stream = nullptr;
    expect(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
           "certificate consumer stream create failed");
    auto wrong_view =
        descriptor<cugeo_geometry_cuda_cuda_point_region_nearest_result_view>();
    cugeo_geometry_cuda_device_lease* wrong_lease =
        reinterpret_cast<cugeo_geometry_cuda_device_lease*>(1);
    expect(cugeo_geometry_cuda_result_borrow_point_region_nearest_pairs_device(
               page, stream, &wrong_view, &wrong_lease, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_UNSUPPORTED &&
               !wrong_lease,
           "certificate device page was accepted as exact-nearest pairs");
    auto view = descriptor<
        cugeo_geometry_cuda_cuda_point_region_knn_bound_result_view>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    call(cugeo_geometry_cuda_result_borrow_point_region_knn_bound_device(
             page, stream, &view, &lease, &diagnostic),
         diagnostic, "borrow certificate page");
    expect(view.kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_KNN_BOUND &&
               view.length == 1 && view.query_rows && view.bounds,
           "typed certificate device view mismatch");
    uint64_t device_row = UINT64_MAX;
    double device_upper = -1.0;
    expect(cuMemcpyDtoHAsync(
               &device_row,
               reinterpret_cast<CUdeviceptr>(view.query_rows),
               sizeof(device_row), stream) == CUDA_SUCCESS &&
               cuMemcpyDtoHAsync(
                   &device_upper,
                   reinterpret_cast<CUdeviceptr>(view.bounds),
                   sizeof(device_upper), stream) == CUDA_SUCCESS,
           "typed certificate device reads failed");
    cugeo_geometry_cuda_result_release(page);
    call(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic,
         "release certificate lease");
    expect(device_row == 0 && bits(device_upper) == bits(upper),
           "typed lease did not preserve certificate page storage");
    expect(cuStreamDestroy(stream) == CUDA_SUCCESS &&
               cuCtxSetCurrent(previous) == CUDA_SUCCESS,
           "certificate consumer stream/context retire failed");

    auto empty_request = bound_request(safe, 0, 0, 1);
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             safe.context, safe.queries, safe.index, &empty_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "empty certificate cursor create");
    auto empty_info =
        descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
    auto empty_telemetry = descriptor<
        cugeo_geometry_cuda_point_region_knn_bound_cursor_telemetry>();
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(
             cursor, &empty_info, &diagnostic),
         diagnostic, "empty certificate cursor info");
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_telemetry(
             cursor, &empty_telemetry, &diagnostic),
         diagnostic, "empty certificate telemetry");
    expect(empty_info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE &&
               !empty_telemetry.grid_cells &&
               !empty_telemetry.retained_seed_rows &&
               drain_upper(cursor, 1).empty(),
           "empty query retained/executed certificate workspace");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);

    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             safe.context, safe.queries, safe.index, &safe_request,
             &cursor, nullptr, &diagnostic),
         diagnostic, "cancel certificate cursor create");
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_cancel(cursor,
                                                        &diagnostic),
         diagnostic, "cancel certificate cursor");
    page = reinterpret_cast<cugeo_geometry_cuda_result*>(1);
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
               cursor, 1, &page, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_CANCELLED &&
               !page,
           "cancelled certificate cursor published a page");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
}

void domain_identity_and_profile_edges() {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();

    HostPoints points({{0.0, 0.0}, {1.0, 1.0}, {2.0, 2.0}});
    HostRegions no_regions({});
    auto empty_target = prepare(points, no_regions);
    auto upper_request = bound_request(empty_target, 0, 3, 1);
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             empty_target.context, empty_target.queries, empty_target.index,
             &upper_request, &cursor, nullptr, &diagnostic),
         diagnostic, "empty-target certificate cursor create");
    for (const auto& value : drain_upper(cursor, 2))
        expect(std::isinf(value.upper),
               "empty target index did not request exact fallback");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);

    HostRegions singleton_regions(
        {polygon(rectangle(-1.0, -1.0, 1.0, 1.0))});
    auto singleton = prepare(points, singleton_regions);
    upper_request = bound_request(singleton, 0, 3, 1);
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             singleton.context, singleton.queries, singleton.index,
             &upper_request, &cursor, nullptr, &diagnostic),
         diagnostic, "missing-evidence certificate cursor create");
    for (const auto& value : drain_upper(cursor, 2))
        expect(std::isinf(value.upper),
               "null proximity evidence did not force exact fallback");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);

    HostRegions two_regions({
        polygon(rectangle(-1.0, -1.0, 1.0, 1.0)),
        polygon(rectangle(3.0, 3.0, 4.0, 4.0)),
    });
    auto mismatched = prepare(points, two_regions, 1ull << 29, 4326, 3857);
    upper_request = bound_request(mismatched, 0, 3, 1);
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             mismatched.context, mismatched.queries, mismatched.index,
             &upper_request, &cursor, nullptr, &diagnostic),
         diagnostic, "CRS-mismatch certificate cursor create");
    for (const auto& value : drain_upper(cursor, 2))
        expect(std::isinf(value.upper),
               "CRS mismatch did not request exact fallback");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);

    auto handles = prepare(points, two_regions);
    upper_request = bound_request(handles, 1, 2, 1);
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             handles.context, handles.queries, handles.index,
             &upper_request, &cursor, nullptr, &diagnostic),
         diagnostic, "subset certificate cursor create");
    const auto subset = drain_upper(cursor, 1);
    expect(subset.size() == 2 && subset[0].query == 1 &&
               subset[1].query == 2,
           "first_query subset/order contract changed");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);

    auto stale = bound_request(handles, 0, 3, 1);
    ++stale.expected_query_identity.hi;
    cursor = reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(1);
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
               handles.context, handles.queries, handles.index, &stale,
               &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE &&
               !cursor,
           "stale query identity was accepted");
    stale = bound_request(handles, 0, 3, 1);
    ++stale.expected_region_identity.lo;
    cursor = reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(1);
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
               handles.context, handles.queries, handles.index, &stale,
               &cursor, nullptr, &diagnostic) == CUGEO_GEOMETRY_CUDA_STALE_RESOURCE &&
               !cursor,
           "stale target identity was accepted");
    // Uniform SRID 0 and per-value labels share srid 0; only srid_mode
    // tells the versions apart.
    auto unlabelled = prepare(points, two_regions, 1ull << 29, 0, 0);
    for (const bool query : {true, false}) {
        stale = bound_request(unlabelled, 0, 3, 1);
        (query ? stale.expected_query_identity : stale.expected_region_identity)
            .srid_mode = CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
        cursor = reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(1);
        expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
                   unlabelled.context, unlabelled.queries, unlabelled.index,
                   &stale, &cursor, nullptr, &diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_STALE_RESOURCE &&
                   !cursor,
               query ? "stale query SRID mode was accepted"
                     : "stale target SRID mode was accepted");
    }

    std::vector<RegionRow> rows;
    rows.reserve(32);
    for (int i = 0; i < 32; ++i) {
        const double x = double(i * 2);
        rows.push_back(polygon(rectangle(x, 0.0, x + 0.5, 0.5)));
    }
    auto maximum = prepare(HostPoints({{0.0, 0.0}}), HostRegions(rows));
    const auto exact = exact_averages(maximum, 1, 32);
    auto maximum_request = bound_request(maximum, 0, 1, 32);
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             maximum.context, maximum.queries, maximum.index,
             &maximum_request, &cursor, nullptr, &diagnostic),
         diagnostic, "finite k=32 certificate cursor create");
    const auto certificate = drain_upper(cursor, 1);
    expect(certificate.size() == 1 &&
               std::isfinite(certificate[0].upper) &&
               certificate[0].upper >= exact[0],
           "finite k=32 certificate did not dominate exact AVG");
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
}

double add_up(double left, double right) {
    const long double exact = static_cast<long double>(left) + right;
    double rounded = static_cast<double>(exact);
    if (static_cast<long double>(rounded) < exact)
        rounded = std::nextafter(rounded, INFINITY);
    return rounded;
}

// Drains a cursor with one page capacity and returns every certificate by
// query row, with the kernel launches of each page.
std::vector<double> drain_with_launches(Handles& handles,
                                        cugeo_geometry_cuda_point_region_knn_bound_request
                                            bound,
                                        uint64_t capacity,
                                        std::vector<uint64_t>* launches) {
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
    call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create(
             handles.context, handles.queries, handles.index, &bound, &cursor,
             nullptr, &diagnostic),
         diagnostic, "split-launch cursor create");
    std::vector<double> output(bound.query_count, std::nan(""));
    for (;;) {
        auto info = descriptor<cugeo_geometry_cuda_point_region_knn_bound_cursor_info>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(cursor, &info,
                                                         &diagnostic),
             diagnostic, "split-launch cursor info");
        if (info.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) break;
        cugeo_geometry_cuda_result* page = nullptr;
        auto stats = descriptor<cugeo_geometry_cuda_stats>();
        call(cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
                 cursor, capacity, &page, &stats, &diagnostic),
             diagnostic, "split-launch cursor next");
        auto page_info = descriptor<cugeo_geometry_cuda_result_info>();
        call(cugeo_geometry_cuda_result_get_info(page, &page_info, &diagnostic),
             diagnostic, "split-launch page info");
        std::vector<uint64_t> rows(page_info.length);
        std::vector<double> values(page_info.length);
        call(cugeo_geometry_cuda_result_copy_point_region_knn_bound_host(
                 page, rows.data(), values.data(), page_info.length,
                 &diagnostic),
             diagnostic, "split-launch page copy");
        for (uint64_t i = 0; i < page_info.length; ++i)
            output[rows[i]] = values[i];
        launches->push_back(stats.kernel_launches);
        cugeo_geometry_cuda_result_release(page);
    }
    cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
    return output;
}

// A tree-walk page is Morton ordered (two launches: keys and radix sort) and
// split into walk launches of at most 2^20 query-passes; at k = 33 (two
// passes) a 600000-row page takes two walk launches, and its certificates
// equal those of small single-walk-launch pages row for row.
void walk_page_splits_into_bounded_launches() {
    std::mt19937_64 random(0x5b117ULL);
    std::uniform_real_distribution<double> at(0.0, 100.0);
    std::vector<RegionRow> rows;
    for (int target = 0; target < 40; ++target) {
        const double x = at(random), y = at(random);
        rows.push_back(polygon(rectangle(x, y, x + 2.0, y + 1.0)));
    }
    std::vector<PointRow> points;
    constexpr uint64_t count = 600000;
    for (uint64_t query = 0; query < count; ++query)
        points.push_back({at(random), at(random)});
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024, 1ull << 26, count);
    for (const auto direction : {uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER),
                                 uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER)}) {
        const auto bound = bound_request(handles, 0, count, 33,
                                         CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG, direction);
        std::vector<uint64_t> whole_launches, small_launches;
        const auto whole =
            drain_with_launches(handles, bound, count, &whole_launches);
        const auto small =
            drain_with_launches(handles, bound, 4096, &small_launches);
        constexpr uint64_t order_launches = 2;
        expect(whole_launches == std::vector<uint64_t>{order_launches + 2},
               "a 600000-row k=33 walk page did not split into two launches");
        for (const auto launches : small_launches)
            expect(launches == order_launches + 1,
                   "a small walk page took several launches");
        for (uint64_t row = 0; row < count; ++row)
            expect(std::isfinite(whole[row]) &&
                       bits(whole[row]) == bits(small[row]),
                   "split walk launches changed row " + std::to_string(row));
    }
}

// A selected domain certifies exactly its rows, in selection order, with
// the certificates the contiguous domain gives those rows, for the ordinary
// and TIGHT requests in both directions, seeded and walked. Unsorted,
// duplicate and out-of-range selections fail before any certificate.
void selected_domain_matches_contiguous() {
    std::mt19937_64 random(0x73656cULL);
    std::uniform_real_distribution<double> at(0.0, 100.0);
    std::vector<RegionRow> rows;
    for (int target = 0; target < 60; ++target) {
        const double x = at(random), y = at(random);
        rows.push_back(polygon({{x, y}, {x + 3.0, y + 0.5}, {x + 1.0, y + 2.0},
                                {x, y}}));
    }
    std::vector<PointRow> points;
    for (int query = 0; query < 3000; ++query)
        points.push_back({at(random), at(random)});
    points[7] = {0, 0, CUGEO_GEOMETRY_CUDA_NULL};
    auto handles = prepare(HostPoints(points), HostRegions(rows), 1ull << 30,
                           4326, 4326, 1024, 1024, 1ull << 26, 1000);
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    CUcontext native = nullptr, previous = nullptr;
    int32_t ordinal = -1;
    call(cugeo_geometry_cuda_context_cuda_identity(handles.context, &native, &ordinal,
                                     &diagnostic),
         diagnostic, "selected certificate CUDA identity");
    expect(cuCtxGetCurrent(&previous) == CUDA_SUCCESS &&
               cuCtxSetCurrent(native) == CUDA_SUCCESS,
           "selected certificate CUDA context bind failed");
    std::vector<uint64_t> selected;
    for (uint64_t row = 1; row < points.size(); row += 1 + row % 5)
        selected.push_back(row);
    CUstream producer = nullptr;
    CUdeviceptr device_rows = 0;
    const auto bytes = selected.size() * sizeof(uint64_t);
    expect(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
               cuMemAlloc(&device_rows, bytes) == CUDA_SUCCESS,
           "selected certificate device input allocation failed");
    const auto selection = [&](const std::vector<uint64_t>& ids) {
        expect(ids.size() <= selected.size() &&
                   (ids.empty() ||
                    cuMemcpyHtoDAsync(device_rows, ids.data(),
                                      ids.size() * sizeof(uint64_t),
                                      producer) == CUDA_SUCCESS),
               "selected certificate row upload failed");
        auto out = descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
        out.count = ids.size();
        out.rows = ids.empty() ? nullptr
                               : reinterpret_cast<const uint64_t*>(device_rows);
        out.rows_bytes = ids.size() * sizeof(uint64_t);
        out.cuda_context = native;
        out.producer_stream = producer;
        out.device_ordinal = ordinal;
        return out;
    };
    for (const uint32_t flags : {0u, uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_TIGHT),
                                 uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_VERTICES)})
        for (const uint64_t k : {5ull, 40ull})
            for (const auto direction : {uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_UPPER),
                                         uint32_t(CUGEO_GEOMETRY_CUDA_KNN_BOUND_LOWER)}) {
                auto whole = bound_request(handles, 0, points.size(), k,
                                           CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG, direction);
                whole.flags = flags;
                std::vector<uint64_t> launches;
                const auto contiguous =
                    drain_with_launches(handles, whole, 1000, &launches);
                auto request = bound_request(handles, 0, selected.size(), k,
                                             CUGEO_GEOMETRY_CUDA_KNN_BOUND_AVG, direction);
                request.flags = flags;
                const auto desc = selection(selected);
                cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
                auto stats = descriptor<cugeo_geometry_cuda_stats>();
                call(cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
                         handles.context, handles.queries, handles.index,
                         &request, &desc, &cursor, &stats, &diagnostic),
                     diagnostic, "selected certificate cursor");
                expect(stats.d2d_bytes == bytes,
                       "selected certificate rows were not retained "
                       "device-to-device");
                const auto output = drain_upper(cursor, 500);
                cugeo_geometry_cuda_point_region_knn_bound_cursor_release(cursor);
                const auto where = std::string(" k=") + std::to_string(k) +
                                   " flags=" + std::to_string(flags);
                expect(output.size() == selected.size(),
                       "selected certificate row count changed" + where);
                for (size_t i = 0; i < output.size(); ++i)
                    expect(output[i].query == selected[i] &&
                               bits(output[i].upper) ==
                                   bits(contiguous[selected[i]]),
                           "selected certificate differs at position " +
                               std::to_string(i) + where);
            }
    const auto rejected = [&](const std::vector<uint64_t>& ids,
                              const char* message) {
        auto request = bound_request(handles, 0, ids.size(), 5);
        const auto desc = selection(ids);
        cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor =
            reinterpret_cast<cugeo_geometry_cuda_point_region_knn_bound_cursor*>(
                uintptr_t{1});
        expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
                   handles.context, handles.queries, handles.index, &request,
                   &desc, &cursor, nullptr, &diagnostic) ==
                       CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                   !cursor,
               message);
    };
    rejected({0, points.size()}, "out-of-range selected certificate row");
    rejected({4, 4}, "duplicate selected certificate row");
    rejected({9, 3}, "unsorted selected certificate rows");
    auto shifted = bound_request(handles, 1, 1, 5);
    const auto one = selection({2});
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor = nullptr;
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
               handles.context, handles.queries, handles.index, &shifted,
               &one, &cursor, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               !cursor,
           "selected certificate rows with first_query were accepted");
    auto unknown = bound_request(handles, 0, 1, 5);
    unknown.flags = 4;
    expect(cugeo_geometry_cuda_point_region_knn_bound_cursor_create_selected_device(
               handles.context, handles.queries, handles.index, &unknown,
               &one, &cursor, nullptr, &diagnostic) ==
                   CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
               !cursor,
           "unknown certificate flags were accepted");
    expect(cuMemFree(device_rows) == CUDA_SUCCESS &&
               cuStreamDestroy(producer) == CUDA_SUCCESS &&
               cuCtxSetCurrent(previous) == CUDA_SUCCESS,
           "selected certificate cleanup failed");
}

void consumer_contract_regressions() {
    const auto may_prune = [](double certificate, double threshold) {
        return std::isfinite(certificate) && std::isfinite(threshold) &&
               certificate < threshold;
    };
    expect(may_prune(1.0, 2.0) && !may_prune(1.0, 1.0) &&
               !may_prune(INFINITY, 2.0) &&
               !may_prune(1.0, std::numeric_limits<double>::quiet_NaN()),
           "strict certificate consumer fallback contract changed");

    const double r1a = 0x1.160703e423918p+100;
    const double r1b = 0x1.d9887fed00b7fp+100;
    const double r2a = 0x1.12728d94fb246p+100;
    const double r2b = 0x1.d532cf1d25bf6p+100;
    volatile double actual = 0.0;
    for (double value : {r1a, r1b, r2a, r2b}) actual = actual + value;
    actual = actual / 4.0;
    const double row1 = add_up(r1a, r1b) / 2.0;
    const double row2 = add_up(r2a, r2b) / 2.0;
    const double invalid_group_fold = add_up(row1, row2) / 2.0;
    expect(bits(actual) == bits(0x1.75cd3820d14b6p+100) &&
               bits(invalid_group_fold) ==
                   bits(0x1.75cd3820d14b5p+100) &&
               invalid_group_fold < actual,
           "duplicate-group one-ulp fallback regression changed");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        narrow_request_certificates();
        if (argc == 2 && std::string(argv[1]) == "--narrow") return 0;
        finite_and_fallback_certificates();
        root_reach_at_binary32_maximum_is_unproved();
        random_certificates_dominate_exact();
        evidence_capacity_and_lifecycle();
        domain_identity_and_profile_edges();
        consumer_contract_regressions();
        walk_page_splits_into_bounded_launches();
        selected_domain_matches_contiguous();
        std::cout << "fixed-k Point-to-Region AVG upper certificates pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
