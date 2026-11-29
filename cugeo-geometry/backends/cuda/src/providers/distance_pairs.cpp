// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "pair_rows.hpp"
#include "srid_labels.hpp"

#include "../device/distance_pairs.h"

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

cugeo_geometry_cuda_cpp_distance_operand operand_of(Context* c, const Geometry& geometry, const uint64_t* rows,
                                      uint64_t rows_bytes, uint64_t row, uint64_t count,
                                      const char* side,const Operands& owner) {
    char message[160]{};
    if (rows) {
        std::snprintf(message, sizeof(message), "%s distance row map span/extent mismatch", side);
        require(rows_bytes == mul(count, 8), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
        require(reinterpret_cast<uintptr_t>(rows) % 8 == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "misaligned distance row map");
        device_span(c, rows, rows_bytes);
    } else {
        std::snprintf(message, sizeof(message),
                      "%s constant distance row is outside the geometry extent", side);
        require(rows_bytes == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a constant side has no row map bytes");
        require(!count || row < owner.extent(&geometry), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
    }
    cugeo_geometry_cuda_cpp_distance_operand operand{};
    operand.points = owner.points(&geometry);
    operand.zones = owner.zones(&geometry);
    operand.region = geometry.kind == CUGEO_GEOMETRY_CUDA_REGION ? 1u : 0u;
    if (geometry.wkb) operand.encoded = geometry.wkb->view;
    operand.extent = owner.extent(&geometry);
    operand.rows = rows;
    operand.row = rows ? 0 : row;
    return operand;
}

const char* family_name(Context* c, const Geometry& geometry, const uint64_t* rows,
                        uint64_t row, uint64_t position,const Operands& owner,uint8_t* scratch,cugeo_geometry_cuda_stats* stats) {
    static const char* families[] = {"Point",      "LineString",      "Polygon",
                                     "MultiPoint", "MultiLineString", "MultiPolygon",
                                     "GeometryCollection"};
    if (!geometry.wkb && geometry.kind != CUGEO_GEOMETRY_CUDA_REGION) return "Point";
    if (rows) {
        download(c, &row, rows + position, sizeof(row));
        synchronize(c);
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(row));++stats->scalar_reads;
    }
    uint8_t family = 0;
    const auto* families_device = geometry.wkb ? geometry.wkb->view.families : geometry.zones.families;
    download(c, &family, operand_byte(c,families_device,owner.mapping(&geometry),row,scratch,stats),1);
    synchronize(c);
    ++stats->d2h_bytes;++stats->scalar_reads;
    return family >= 1 && family <= 7 ? families[family - 1] : "Geometry";
}

int32_t label_at(Context* c,const Geometry& geometry,const uint64_t* rows,uint64_t row,
                 uint64_t position,cugeo_geometry_cuda_stats* stats) {
    if (geometry.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) return geometry.identity.srid;
    if (rows) {
        download(c,&row,rows+position,sizeof(row));
        synchronize(c);
        stats->d2h_bytes=add(stats->d2h_bytes,sizeof(row));++stats->scalar_reads;
    }
    const auto* labels=geometry.row_labels();
    return observed_label(c,labels,geometry.identity.srid,row,stats);
}

}  // namespace

cugeo_geometry_cuda_status measure_distance_pairs_device(void* context, void* left_resource,
                                           void* right_resource,
                                           const cugeo_geometry_cuda_cuda_distance_pairs_desc* request,
                                           cugeo_geometry_cuda_stats* stats,
                                           cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        const auto& left = *static_cast<Geometry*>(left_resource);
        const auto& right = *static_cast<Geometry*>(right_resource);
        const auto& in = *request;
        require(in.operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE ||
                    in.operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown distance pair operation");
        const bool dwithin = in.operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        const bool geography = in.distance_mode != CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
        const auto point = [&](const Geometry& geometry) {
            return geometry.kind == CUGEO_GEOMETRY_CUDA_POINT || geometry.family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT ||
                   (!in.count && !geometry.rows && !geometry.family_mask);
        };
        const bool geography_shapes = geography && !(point(left) && point(right));
        require(dwithin || (in.radius == 0.0 && !in.radii && !in.radii_bytes && !in.radii_valid &&
                            !in.radii_valid_bytes),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "an ST_Distance request has no radius");
        launched(cugeo_geometry_cuda_cpp_distance_pairs_ready(), "distance pair kernel readiness check failed");
        const auto count = in.count;
        Operands operands(c, stats);
        const auto width = dwithin ? uint64_t{1} : uint64_t{8};
        require(in.values_bytes == mul(count, width) && in.valid_bytes == count,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "distance pair output span/extent mismatch");
        require(!count || (in.values && in.valid), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing distance pair output span");
        require(reinterpret_cast<uintptr_t>(in.values) % width == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "misaligned distance pair values span");
        device_span(c, in.values, in.values_bytes);
        device_span(c, in.valid, in.valid_bytes);
        if (in.raised) {
            require(in.raised_bytes == count, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "distance pair raised span/extent mismatch");
            device_span(c, in.raised, in.raised_bytes);
        } else {
            require(!in.raised_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "distance pair raised bytes without a span");
        }
        if (in.radii) {
            require(in.radius == 0.0 && in.radii_bytes == mul(count, 8), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "per-pair distance radii span/extent mismatch or a scalar radius beside it");
            require(reinterpret_cast<uintptr_t>(in.radii) % 8 == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "misaligned distance radii span");
            device_span(c, in.radii, in.radii_bytes);
        } else {
            require(!in.radii_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "distance radii bytes without a span");
        }
        if (in.radii_valid) {
            require(in.radii_valid_bytes == count, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "distance radius validity span/extent mismatch");
            device_span(c, in.radii_valid, in.radii_valid_bytes);
        } else {
            require(!in.radii_valid_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "distance radius validity bytes without a span");
        }
        if (in.distance_mode == CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR) {
            require(in.modes_bytes == count && (!count || in.modes), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "per-pair distance mode span/extent mismatch");
            require(!in.radii_valid && !in.radii_valid_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "per-pair distance modes carry radius validity");
            device_span(c, in.modes, in.modes_bytes);
        } else {
            require(!in.modes && !in.modes_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "distance modes without CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR");
        }
        const uint8_t* demanded = in.modes ? in.modes : in.radii_valid;
        auto left_operand = operand_of(c, left, in.left_rows, in.left_rows_bytes, in.left_row, count, "left", operands);
        auto right_operand =
            operand_of(c, right, in.right_rows, in.right_rows_bytes, in.right_row, count, "right", operands);
        require(in.device_ordinal == c->options.device_ordinal && in.cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "distance pair context/device mismatch");
        stream_owner(c, in.producer_stream);
        Event ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = c->residency();
        stats->candidate_pairs = count;
        auto *normalized_left = static_cast<Geometry *>(left_resource);
        auto *normalized_right = static_cast<Geometry *>(right_resource);
        if (!geography_shapes) {
            operands.pairs(normalized_left, normalized_right, count, in.left_rows, in.right_rows, in.left_row,
                           in.left_rows ? 1 : 0, in.right_row, in.right_rows ? 1 : 0, demanded,
                           in.producer_stream);
            left_operand = operand_of(c, *normalized_left, in.left_rows, in.left_rows_bytes, in.left_row, count,
                                      "left", operands);
            right_operand = operand_of(c, *normalized_right, in.right_rows, in.right_rows_bytes, in.right_row,
                                       count, "right", operands);
        }
        if (!count) {
            stats->context_owned_device_bytes = c->owned;
            stats->observed_peak = c->observed_residency();
            return;
        }
        const auto left_srid = left.identity.srid;
        const auto right_srid = right.identity.srid;
        // With differing uniform SRIDs, every present pair fails.
        const bool crs = left.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM &&
                         right.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM && left_srid != right_srid;
        // Geography reads one uniform WGS84 label; per-value labels are planar only.
        const bool unsupported_srid = geography && !crs &&
            (left_srid != 4326 || left.identity.srid_mode != CUGEO_GEOMETRY_CUDA_SRID_UNIFORM ||
             right.identity.srid_mode != CUGEO_GEOMETRY_CUDA_SRID_UNIFORM);
        const uint32_t mode = dwithin ? CUGEO_GEOMETRY_CUDA_CPP_DISTANCE_DWITHIN : CUGEO_GEOMETRY_CUDA_CPP_DISTANCE_MEASURE;
        AllocationPlan plan(c, stats);
        cugeo_geometry_cuda_cpp_distance_control host{};
        Buffer control_buffer(c, sizeof(cugeo_geometry_cuda_cpp_distance_control));
        {
            Drain drain{c};
            auto* control = static_cast<cugeo_geometry_cuda_cpp_distance_control*>(control_buffer.address);
            launched(cugeo_geometry_cuda_cpp_distance_control_init(control, c->stream),
                     "distance pair control initialization failed");
            const cugeo_geometry_cuda_cpp_distance_radius radius{in.radius, in.radii, in.radii_valid};
            launched(cugeo_geometry_cuda_cpp_distance_pairs(left_operand, right_operand, count, mode, in.distance_mode,
                                              in.modes, crs || unsupported_srid, geography_shapes, radius,
                                              in.values, in.valid, in.raised, control, c->stream),
                     "distance pair launch failed");
            stats->kernel_launches = add(stats->kernel_launches, 1);
            download(c, &host, control, sizeof(host));
            drain.retire();
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
            stats->scalar_reads = add(stats->scalar_reads, 1);
        }
        pair_row_failure(host.bad_key, "distance pair", "left", "right");
        if (host.first_bad_mode != ~0ull) {
            char message[96]{};
            std::snprintf(message, sizeof(message), "unknown distance mode byte at pair %llu",
                          host.first_bad_mode);
            throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
        }
        // Planar negative radii precede a same-pair SRID error. Geography
        // records no negative-radius error, so its mixed-SRID guard wins.
        const bool negative = host.first_negative != ~0ull && host.first_negative <= host.first_mixed &&
                              host.first_negative < host.first_evaluation_failure;
        // ST_DWithin requires the trailing newline in its negative-radius diagnostic.
        require(!negative, CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS, "Tolerance cannot be less than zero\n");
        if (host.first_mixed != ~0ull && !unsupported_srid &&
            host.first_mixed < host.first_evaluation_failure) {
            const auto first = host.first_mixed;
            const char *left_family = family_name(c, *normalized_left, in.left_rows, in.left_row, first,operands,static_cast<uint8_t*>(control_buffer.address),stats);
            const char *right_family = family_name(c, *normalized_right, in.right_rows, in.right_row, first,operands,static_cast<uint8_t*>(control_buffer.address),stats);
            char message[192]{};
            std::snprintf(message, sizeof(message),
                          "%s: Operation on mixed SRID geometries (%s, %d) != (%s, %d)",
                          geography ? (dwithin ? "geography_dwithin" : "geography_distance")
                                    : dwithin ? "LWGEOM_dwithin" : "ST_Distance", left_family,
                          static_cast<int>(label_at(c,left,in.left_rows,in.left_row,first,stats)), right_family,
                          static_cast<int>(label_at(c,right,in.right_rows,in.right_row,first,stats)));
            throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, message);
        }
        require(!unsupported_srid || host.first_mixed == ~0ull, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "MissingCapability: geography Distance requires WGS84 SRID 4326");
        require(host.first_unsupported == ~0ull, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "MissingCapability: geography Distance requires normalized finite XY");
        require(host.first_antipodal == ~0ull, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "MissingCapability: geography arc has nonunique antipodal endpoints");
        require(host.first_refinement == ~0ull, CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED,
                "geography pair requires further numerical refinement");
        require(host.first_evaluation_failure==~0ull,CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED,
            "ptarray_contains_point called on unclosed ring");
        stats->output_count = count;
        stats->matched_pairs = host.valid_pairs;
        stats->scratch_bytes = pin_bytes({&control_buffer});
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&control_buffer});
        stats->observed_peak = c->observed_residency();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
