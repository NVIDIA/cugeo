// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "../device/grouped_point_hull.h"
#include "../device/segments/convex_hulls.h"

#include <cstdio>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};

bool identity_equal(const cugeo_geometry_cuda_geometry_identity& left,
                    const cugeo_geometry_cuda_geometry_identity& right) {
    return left.hi == right.hi && left.lo == right.lo &&
           left.assurance_hi == right.assurance_hi &&
           left.assurance_lo == right.assurance_lo &&
           left.assurance == right.assurance && left.srid == right.srid && left.srid_mode == right.srid_mode;
}

uint64_t selected_value(Context* context, const uint64_t* values,
                        uint64_t position, cugeo_geometry_cuda_stats* stats) {
    uint64_t value = UINT64_MAX;
    download(context, &value, values + position, sizeof(value));
    synchronize(context);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(value));
    stats->scalar_reads = add(stats->scalar_reads, 1);
    return value;
}

[[noreturn]] void invalid_offset(uint64_t position, uint64_t value) {
    char message[224]{};
    std::snprintf(message, sizeof(message),
                  "group offset %llu at position %llu is outside the monotone membership domain",
                  static_cast<unsigned long long>(value),
                  static_cast<unsigned long long>(position));
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
}

[[noreturn]] void invalid_row(uint64_t position, uint64_t row) {
    char message[224]{};
    std::snprintf(message, sizeof(message),
                  "grouped Point row %llu at membership position %llu is outside the geometry extent",
                  static_cast<unsigned long long>(row),
                  static_cast<unsigned long long>(position));
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
}

// The reference's convex hull raises on a non-finite vertex of every group it
// cannot answer as degenerate; the engine refuses each call that holds one.
[[noreturn]] void nonfinite_member(uint64_t position, uint64_t row) {
    char message[224]{};
    std::snprintf(message, sizeof(message),
                  "grouped Point row %llu at membership position %llu has NaN or infinite X or Y",
                  static_cast<unsigned long long>(row),
                  static_cast<unsigned long long>(position));
    throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
}

// Validates the membership request and orders the context stream after its
// producer stream.
void admit(Context* c, Geometry* geometry,
           const cugeo_geometry_cuda_cuda_grouped_point_rows_desc* groups) {
    launched(cugeo_geometry_cuda_cpp_grouped_point_hull_ready(), "grouped Point hull kernel readiness check failed");
    require(groups->device_ordinal == c->options.device_ordinal &&
                groups->cuda_context == c->context,
            CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
            "grouped Point membership context/device mismatch");
    stream_owner(c, groups->producer_stream);
    require(identity_equal(groups->expected_point_identity, geometry->identity),
            CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
            "grouped Point membership expected a different geometry identity");

    const auto rows_bytes = mul(groups->member_count, sizeof(uint64_t));
    const auto offsets_count = add(groups->group_count, 1);
    const auto offsets_bytes = mul(offsets_count, sizeof(uint64_t));
    require(groups->point_rows_bytes == rows_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "grouped Point row-ID span/extent mismatch");
    require(groups->group_offsets_bytes == offsets_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "grouped Point offset span/extent mismatch");
    require(!groups->member_count || groups->point_rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "missing grouped Point row-ID span");
    require(groups->group_offsets, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "missing grouped Point offset span");
    require(!groups->point_rows ||
                reinterpret_cast<uintptr_t>(groups->point_rows) % 8 == 0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "misaligned grouped Point row-ID span");
    require(reinterpret_cast<uintptr_t>(groups->group_offsets) % 8 == 0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "misaligned grouped Point offset span");
    device_span(c, groups->point_rows, groups->point_rows_bytes);
    device_span(c, groups->group_offsets, groups->group_offsets_bytes);

    ProducerEvent ready;
    driver(cuEventRecord(ready.value, groups->producer_stream));
    driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
}

// Runs the device preflight, throwing the documented descriptor and workspace
// overflow failures, and returns the request's workspace layout.
cugeo_geometry_cuda_grouped_point_hull_workspace_layout preflight(
    Context* c, const cugeo_geometry_cuda_rt_points* geometry,
    const cugeo_geometry_cuda_cuda_grouped_point_rows_desc* groups,
    cugeo_geometry_cuda_grouped_point_hull_control* control, cugeo_geometry_cuda_stats* stats) {
    cugeo_geometry_cuda_grouped_point_hull_telemetry preflight_telemetry{};
    launched(cugeo_geometry_cuda_cpp_grouped_point_hull_preflight(
                 geometry, groups->point_rows, groups->member_count,
                 groups->group_offsets, groups->group_count, control,
                 &preflight_telemetry, c->stream),
             "grouped Point hull preflight launch failed");
    stats->kernel_launches = add(stats->kernel_launches, preflight_telemetry.kernel_launches);

    cugeo_geometry_cuda_grouped_point_hull_control host{};
    download(c, &host, control, sizeof(host));
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
    stats->scalar_reads = add(stats->scalar_reads, 1);
    if (host.invalid_offset_position != UINT64_MAX)
        invalid_offset(host.invalid_offset_position,
                       selected_value(c, groups->group_offsets,
                                      host.invalid_offset_position, stats));
    if (host.invalid_row_position != UINT64_MAX)
        invalid_row(host.invalid_row_position,
                    selected_value(c, groups->point_rows,
                                   host.invalid_row_position, stats));
    if (host.nonfinite_position != UINT64_MAX)
        nonfinite_member(host.nonfinite_position,
                         selected_value(c, groups->point_rows,
                                        host.nonfinite_position, stats));

    if (host.mixed_srid) {
        char message[192]{};
        std::snprintf(message,sizeof(message),"LWGEOM_collect_garray: Operation on mixed SRID geometries Point %d != %d",
                      int(host.left_srid),int(host.right_srid));
        throw Failure(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,message);
    }

    cugeo_geometry_cuda_grouped_point_hull_workspace_layout layout{};
    uint64_t chunk = 0;
    launched(segments::hull_chunk(&chunk), "grouped Point hull chunk query failed");
    const int status = cugeo_geometry_cuda_cpp_grouped_point_hull_workspace_layout(
        groups->member_count, groups->group_count, groups->group_offsets,
        host.longest_group, chunk, &layout);
    require(status != CUGEO_GEOMETRY_CUDA_CPP_HULL_LAYOUT_OVERFLOW, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "grouped Point hull workspace byte/count overflow");
    launched(status, "grouped Point hull workspace layout query failed");
    return layout;
}

// Reads the control block after the vertex selection (its marked count).
void finish_control(Context* c, const cugeo_geometry_cuda_grouped_point_hull_control* control,
                    cugeo_geometry_cuda_grouped_point_hull_control* host, cugeo_geometry_cuda_stats* stats) {
    download(c, host, control, sizeof(*host));
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(*host));
    stats->scalar_reads = add(stats->scalar_reads, 1);
}

void add_execute_telemetry(cugeo_geometry_cuda_stats* stats,
                           const cugeo_geometry_cuda_grouped_point_hull_telemetry& telemetry) {
    stats->kernel_launches = add(stats->kernel_launches, telemetry.kernel_launches);
    // The segmented sort is a CUB call: cugeo_geometry_cuda_stats counts it under
    // primitive_calls/primitive_scratch_bytes, not kernel_launches.
    stats->primitive_calls = add(stats->primitive_calls, telemetry.primitive_calls);
    stats->primitive_scratch_bytes = std::max(stats->primitive_scratch_bytes,telemetry.primitive_scratch_bytes);
}

std::unique_ptr<Buffer> hull_workspace(Context* c,
                                      cugeo_geometry_cuda_grouped_point_hull_workspace_layout& layout) {
    try {
        return std::make_unique<Buffer>(c, layout.bytes);
    } catch (const Failure& error) {
        if (error.status != CUGEO_GEOMETRY_CUDA_CAPACITY || !layout.chunk) throw;
        layout = layout.generic();
        return std::make_unique<Buffer>(c, layout.bytes);
    }
}

}  // namespace

cugeo_geometry_cuda_status grouped_point_hull_areas_device(
    void* context, void* geometry_resource,
    const cugeo_geometry_cuda_cuda_grouped_point_rows_desc* groups, void** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* geometry = static_cast<Geometry*>(geometry_resource);
        Scope scope(c);
        admit(c, geometry, groups);
        Operands operands(c, stats);
        operands.rows(geometry, groups->member_count, groups->point_rows, 0, 1, groups->producer_stream);
        const auto point_view=operands.points(geometry);
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        Buffer control_buffer(c, sizeof(cugeo_geometry_cuda_grouped_point_hull_control));
        Drain drain{c};
        auto* control = static_cast<cugeo_geometry_cuda_grouped_point_hull_control*>(
            control_buffer.address);
        auto workspace_layout = preflight(c, &point_view, groups, control, stats);
        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS,
                                  groups->group_count);
        auto workspace_storage = hull_workspace(c, workspace_layout);
        auto& workspace = *workspace_storage;
        cugeo_geometry_cuda_grouped_point_hull_telemetry execute_telemetry{};
        launched(cugeo_geometry_cuda_cpp_grouped_point_hull_execute(
                     &point_view, groups->point_rows,
                     groups->member_count, groups->group_offsets,
                     groups->group_count,
                     static_cast<double*>(result->values), result->validity,
                     workspace.address, workspace.logical_bytes,
                     &workspace_layout, control, &execute_telemetry,
                     c->stream),
                 "grouped Point hull-area execution launch failed");
        add_execute_telemetry(stats, execute_telemetry);
        // Every group is answered, so nothing is read back: the call only
        // waits for the areas before publishing them.
        drain.retire();

        result->length = groups->group_count;
        stats->candidate_pairs = groups->member_count;
        stats->output_count = groups->group_count;
        stats->retained_bytes = result->buffer->bytes;
        stats->scratch_bytes = std::max(stats->scratch_bytes,pin_bytes({&control_buffer, &workspace}));
        stats->context_owned_device_bytes =
            c->owned - reclaimable_bytes({&control_buffer, &workspace});
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}

cugeo_geometry_cuda_status grouped_point_hull_vertices_device(
    void* context, void* geometry_resource,
    const cugeo_geometry_cuda_cuda_grouped_point_rows_desc* groups, void** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* geometry = static_cast<Geometry*>(geometry_resource);
        Scope scope(c);
        admit(c, geometry, groups);
        Operands operands(c, stats);
        operands.rows(geometry, groups->member_count, groups->point_rows, 0, 1, groups->producer_stream);
        const auto point_view=operands.points(geometry);
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        Buffer control_buffer(c, sizeof(cugeo_geometry_cuda_grouped_point_hull_control));
        Drain drain{c};
        auto* control = static_cast<cugeo_geometry_cuda_grouped_point_hull_control*>(
            control_buffer.address);
        auto workspace_layout = preflight(c, &point_view, groups, control, stats);
        const auto point_rows = geometry->points.rows;
        Buffer selected(c, mul(point_rows, sizeof(uint32_t)));
        auto workspace_storage = hull_workspace(c, workspace_layout);
        auto& workspace = *workspace_storage;
        cugeo_geometry_cuda_grouped_point_hull_telemetry execute_telemetry{};
        launched(cugeo_geometry_cuda_cpp_grouped_point_hull_select_execute(
                     &point_view, groups->point_rows,
                     groups->member_count, groups->group_offsets,
                     groups->group_count,
                     static_cast<uint32_t*>(selected.address),
                     workspace.address, workspace.logical_bytes,
                     &workspace_layout, control, &execute_telemetry,
                     c->stream),
                 "grouped Point hull vertex selection launch failed");
        add_execute_telemetry(stats, execute_telemetry);
        cugeo_geometry_cuda_grouped_point_hull_control host{};
        finish_control(c, control, &host, stats);
        const auto selection_scratch = pin_bytes({&control_buffer, &workspace, &selected});
        workspace_storage.reset();

        auto result = make_result(c, CUGEO_GEOMETRY_CUDA_RESULT_SELECTION, host.selected_count);
        size_t compact_bytes = 0;
        launched(cugeo_geometry_cuda_cpp_grouped_point_hull_select_compact(
                     nullptr, point_rows, point_view.operand_rows.keys, nullptr, nullptr, nullptr,
                     &compact_bytes, c->stream),
                 "grouped Point hull vertex compaction sizing failed");
        Buffer compact_scratch(c, compact_bytes);
        launched(cugeo_geometry_cuda_cpp_grouped_point_hull_select_compact(
                     static_cast<const uint32_t*>(selected.address), point_rows, point_view.operand_rows.keys,
                     static_cast<uint64_t*>(result->values), result->device_count,
                     compact_scratch.address, &compact_bytes, c->stream),
                 "grouped Point hull vertex compaction launch failed");
        stats->primitive_calls = add(stats->primitive_calls, 1);
        drain.retire();

        result->length = host.selected_count;
        stats->candidate_pairs = groups->member_count;
        stats->output_count = host.selected_count;
        stats->retained_bytes = result->buffer->bytes;
        stats->scratch_bytes =
            std::max({stats->scratch_bytes,selection_scratch, pin_bytes({&control_buffer, &selected, &compact_scratch})});
        stats->context_owned_device_bytes =
            c->owned - reclaimable_bytes({&control_buffer, &selected, &compact_scratch});
        stats->observed_peak = c->observed_residency();
        *out = result.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
