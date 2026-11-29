// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "point_windows.hpp"

#include "../device/scalar_region_point_count.h"

#include <cstring>

namespace cugeo_geometry_cuda::cuda_cpp {

namespace {

// One scalar-region pass: the TRUE count, and with `emit_mask` the per-Point
// Boolean result of the same evaluation (returned; otherwise null).
std::unique_ptr<Result> scalar_region_pass(
    Context* c, Geometry* points, Geometry* regions,
    const cugeo_geometry_cuda_scalar_region_point_count_request* request, bool emit_mask, uint64_t* count,
    cugeo_geometry_cuda_stats* stats) {
    Scope scope(c);
    const bool demanded =
        request->operation != CUGEO_GEOMETRY_CUDA_DWITHIN || (request->flags & CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS) != 0;
    PointWindows windows(c,stats,points,0,regions,request->region_row);
    launched(cugeo_geometry_cuda_cpp_scalar_region_point_count_ready(request->operation),
             "scalar-region Point count readiness/local-memory check failed");

    stats->runtime_baseline = c->residency();
    AllocationPlan plan(c, stats);
    // A Boolean mask holds a value and a validity byte per Point.
    if (emit_mask) windows.reserved=mul(request->point_count,2);
    if (demanded) windows.prepare(request->first_point,request->point_count);
    windows.load(request->first_point,demanded ? windows.size(request->point_count) : 0);
    require_point_region_families(windows.region_family_mask);
    std::unique_ptr<Result> mask;
    if (emit_mask) mask = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS, request->point_count);
    Layout layout;
    const auto control_offset = layout.slot(sizeof(cugeo_geometry_cuda_scalar_region_point_count_control));
    // No later window exceeds the first.
    const auto window = demanded ? windows.size(request->point_count) : request->point_count;
    const auto scratch_offset =
        layout.slot(cugeo_geometry_cuda_cpp_scalar_region_point_count_scratch_bytes(request->operation, window));
    Buffer buffer(c, layout.bytes);
    Drain drain{c};
    auto* control = at<cugeo_geometry_cuda_scalar_region_point_count_control>(buffer, control_offset);
    // DWithin: the API admitted exactly one radius flag; reserved[0] carries
    // the binary64 radius bits for a non-NULL radius.
    const bool dwithin = request->operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
    const bool radius_valid = dwithin && (request->flags & CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS) != 0;
    double radius = 0;
    if (radius_valid) std::memcpy(&radius, &request->reserved[0], sizeof(radius));
    uint64_t offset=0;
    do {
        auto n=request->point_count;
        if (demanded) n=windows.next(request->first_point+offset,n-offset);
        else windows.load(request->first_point+offset,0);
        require_point_region_families(windows.region_family_mask);
        const geometry::ZonesView region_view{windows.region_view};
        launched(cugeo_geometry_cuda_cpp_scalar_region_point_count_launch(
                     &windows.view, &region_view, request->region_row,
                     request->first_point+offset, n, request->operation,
                     request->operand_order, radius, radius_valid ? 1u : 0u, 0, offset==0,
                     at<uint8_t>(buffer, scratch_offset), control,
                     mask != nullptr ? static_cast<uint8_t*>(mask->values)+offset : nullptr,
                     mask != nullptr ? mask->validity+offset : nullptr, c->stream),
                 "scalar-region Point count launch failed");
        stats->kernel_launches=add(stats->kernel_launches,
            cugeo_geometry_cuda_cpp_scalar_region_point_count_launches(request->operation, n));
        offset+=n;
    } while (offset<request->point_count);
    const auto& zones=windows.region_view;

    cugeo_geometry_cuda_scalar_region_point_count_control host{};
    download(c, &host, control, sizeof(host));
    drain.retire();
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
    stats->scalar_reads = add(stats->scalar_reads, 1);
    // The pairs classifier's order: a negative radius on any present pair
    // (radius precedes CRS pair by pair and is constant here), then the
    // earliest of a CRS mismatch and a malformed ring.
    require(!host.negative_radius, CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, "Tolerance cannot be less than zero\n");
    require(host.malformed_row == UINT64_MAX || host.crs_error_row < host.malformed_row,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "invalid device DWithin pair geometry");
    if (host.crs_error_row != UINT64_MAX) {
        uint8_t family = 0;
        download(c, &family, operand_byte(c,zones.families,zones.operand_rows,request->region_row,
            reinterpret_cast<uint8_t*>(control),stats),1);
        synchronize(c);
        stats->d2h_bytes = add(stats->d2h_bytes, 1);
        ++stats->scalar_reads;
        crs_error(request->operation, request->operand_order,
                  observed_label(c,points->row_labels(),points->identity.srid,host.crs_error_row,stats),
                  observed_label(c,regions->row_labels(),regions->identity.srid,request->region_row,stats),family);
    }
    require(host.matches <= host.refinements && host.refinements <= host.evaluated &&
                host.evaluated <= request->point_count,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "scalar-region Point count telemetry is inconsistent");

    *count = host.matches;
    stats->candidate_pairs = host.evaluated;
    stats->refinement_pairs = host.refinements;
    stats->matched_pairs = host.matches;
    stats->output_count = mask != nullptr ? request->point_count : 1;
    stats->scratch_bytes = buffer.bytes;
    if (mask != nullptr) stats->retained_bytes = mask->buffer->bytes;
    stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&buffer});
    stats->observed_peak = c->observed_residency();
    if (mask != nullptr) mask->length = request->point_count;
    return mask;
}

}  // namespace

cugeo_geometry_cuda_status count_scalar_region_points(
    void* context,
    void* point_resource,
    void* region_resource,
    const cugeo_geometry_cuda_scalar_region_point_count_request* request,
    uint64_t* count,
    cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        (void)scalar_region_pass(static_cast<Context*>(context),
                                 static_cast<Geometry*>(point_resource),
                                 static_cast<Geometry*>(region_resource), request, false, count,
                                 stats);
    });
}

cugeo_geometry_cuda_status evaluate_scalar_region_points(
    void* context,
    void* point_resource,
    void* region_resource,
    const cugeo_geometry_cuda_scalar_region_point_count_request* request,
    void** out,
    cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        uint64_t count = 0;
        *out = scalar_region_pass(static_cast<Context*>(context),
                                  static_cast<Geometry*>(point_resource),
                                  static_cast<Geometry*>(region_resource), request, true, &count,
                                  stats)
                   .release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
