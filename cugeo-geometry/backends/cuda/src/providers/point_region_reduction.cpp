// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"

#include "fragment_internal.hpp"
#include "point_region_continuation.hpp"
#include "point_region_order.hpp"
#include "point_windows.hpp"
#include "proximity_error.hpp"
#include "../device/point_region_reduction.h"
#include "../fragments/proximity_query.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <memory>
#include <vector>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};



std::unique_ptr<Result> make_reduction_result(Context* context,
                                               uint64_t regions,
                                               uint64_t accumulators) {
    require(regions <= context->options.output_rows, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "point-region reduction exceeds output row budget");
    const auto cells = mul(regions, accumulators);
    // Reported export size only; the caller owns host export destinations.
    const auto host_bytes = add(mul(regions, 8), mul(cells, 17));

    auto result = std::make_unique<Result>(context);
    result->kind = CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS;
    result->capacity = result->length = regions;
    result->accumulator_count = accumulators;
    result->host_bytes = host_bytes;

    Layout layout;
    const auto region_rows = layout.slot(mul(regions, 8));
    const auto values = layout.slot(mul(cells, 8));
    const auto counts = layout.slot(mul(cells, 8));
    const auto validity = layout.slot(cells);
    result->buffer = std::make_unique<Buffer>(context, layout.bytes);
    result->region_rows = at<uint64_t>(*result->buffer, region_rows);
    result->values = at<int64_t>(*result->buffer, values);
    result->valid_counts = at<uint64_t>(*result->buffer, counts);
    result->validity = at<uint8_t>(*result->buffer, validity);
    return result;
}

uint64_t bitmap_bytes(uint64_t bit_offset, uint64_t rows) {
    if (!rows) return 0;
    const auto bits = add(bit_offset, rows);
    return add(bits, 7) / 8;
}

void validate_accumulator(Context* context, uint64_t rows,
                          const cugeo_geometry_cuda_cuda_point_region_accumulator_desc& input,
                          cugeo_geometry_cuda_point_region_accumulator_device* output) {
    require(input.kind == CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID ||
                input.kind == CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64,
            CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "unsupported point-region reduction accumulator");
    require(input.validity_encoding <= CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "invalid point-region reduction validity encoding");
    if (input.kind == CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64) {
        require(input.values_bytes == mul(rows, 8) &&
                    (!rows || input.values),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "SUM_VALID_I64 values span/extent mismatch");
        require(!input.values ||
                    reinterpret_cast<uintptr_t>(input.values) % 8 == 0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "misaligned SUM_VALID_I64 values span");
        device_span(context, input.values, input.values_bytes);
    } else {
        require(!input.values && !input.values_bytes, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "COUNT_VALID must not supply values");
    }
    if (input.validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID) {
        require(!input.validity && !input.validity_bytes &&
                    !input.validity_bit_offset,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "all-valid accumulator has a validity span");
    } else if (input.validity_encoding == CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_U8) {
        require(!input.validity_bit_offset && input.validity_bytes >= rows &&
                    (!rows || input.validity),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "byte validity span/extent mismatch");
        device_span(context, input.validity, input.validity_bytes);
    } else {
        const auto needed = bitmap_bytes(input.validity_bit_offset, rows);
        require(input.validity_bytes >= needed &&
                    (!needed || input.validity),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "Arrow validity span/extent mismatch");
        device_span(context, input.validity, input.validity_bytes);
    }
    *output = {input.kind, input.validity_encoding, input.values,
               input.validity, input.validity_bit_offset};
}

}  // namespace

cugeo_geometry_cuda_status reduce_prepared_point_regions(
    void* context, void* point_resource, void* index_resource,
    const cugeo_geometry_cuda_cuda_point_region_reduction_desc* request, void* cancel,
    void** out, cugeo_geometry_cuda_point_region_reduction_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* points = static_cast<Geometry*>(point_resource);
        auto* index = static_cast<Index*>(index_resource);
        Scope scope(c);
        launched(cugeo_geometry_cuda_cpp_point_region_reduction_ready(), "point-region reduction kernel readiness check failed");
        require(request->device_ordinal == c->options.device_ordinal &&
                    request->cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER,
                "point-region reduction context/device mismatch");
        stream_owner(c, request->producer_stream);
        require(same_identity(request->expected_point_identity,
                              points->identity),
                CUGEO_GEOMETRY_CUDA_STALE_RESOURCE,
                "point-region reduction Point identity is stale");

        const Prepared prepared(c, points, index, request->spatial);
        PointWindows windows(c,stats,points);
        windows.admit(prepared.domain.point_begin,prepared.domain.region_count ? prepared.domain.point_count : 0);
        auto point_view=windows.view;
        require(request->spatial.operand_order == CUGEO_GEOMETRY_CUDA_POINT_REGION &&
                    request->spatial.consumer == CUGEO_GEOMETRY_CUDA_COUNT_ROWS,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "reduction requires Point-to-Region CountRows spatial metadata");
        const bool proximity = request->spatial.operation == CUGEO_GEOMETRY_CUDA_DWITHIN;
        launched(proximity ? cugeo_geometry_cuda_cpp_proximity_query_ready() : cugeo_geometry_cuda_cpp_query_ready(),
                 "point-region continuation readiness check failed");
        require(prepared.domain.region_begin == 0 &&
                    prepared.domain.region_count == index->rows,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "phase-one reduction requires the complete prepared region domain");

        telemetry->provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        telemetry->first_point = prepared.domain.point_begin;
        telemetry->point_count = prepared.domain.point_count;
        telemetry->region_count = prepared.domain.region_count;
        telemetry->accumulator_count = request->accumulator_count;
        const auto baseline_point_tile =
            std::min(c->options.point_tile, prepared.domain.point_count);
        telemetry->admitted_point_tile_rows = baseline_point_tile;
        if (prepared.domain.point_count && prepared.domain.region_count)
            point_region_path(prepared.view, proximity, &telemetry->branch,
                              &telemetry->fallback_reason);
        stats->point_region_path = {telemetry->branch,
                                    telemetry->fallback_reason};
        require(request->accumulator_count > 0 &&
                    request->accumulator_count <=
                        CUGEO_GEOMETRY_CUDA_POINT_REGION_MAX_ACCUMULATORS,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "point-region reduction accumulator count is unsupported");
        std::vector<cugeo_geometry_cuda_point_region_accumulator_device> device_specs(
            request->accumulator_count);
        for (uint64_t i = 0; i < request->accumulator_count; ++i)
            validate_accumulator(c, points->rows, request->accumulators[i],
                                 &device_specs[i]);

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        auto result = make_reduction_result(c, prepared.domain.region_count,
                                            request->accumulator_count);

        bool has_sum = false;
        for (const auto& spec : device_specs)
            has_sum |= spec.kind == CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64;
        std::unique_ptr<Buffer> bound_output;
        std::unique_ptr<Buffer> bound_scratch;

        Layout scratch_layout;
        const auto specs_offset = scratch_layout.slot(
            mul(request->accumulator_count,
                sizeof(cugeo_geometry_cuda_point_region_accumulator_device)));
        const auto control_offset =
            scratch_layout.slot(sizeof(cugeo_geometry_cuda_point_region_reduction_control));
        const auto operation = request->spatial.operation;
        // Bulk bytes per lane, for admission of the widened lane count.
        const auto state_bytes =
            proximity ? cugeo_geometry_cuda_cpp_proximity_query_state_bytes()
                      : cugeo_geometry_cuda::fragments::kPointRegionGroupLaneBytes;
        const auto state_offset = scratch_layout.slot(
            cugeo_geometry_cuda_cpp_point_region_reduction_state_bytes(
                operation, baseline_point_tile));
        Buffer scratch(c, scratch_layout.bytes);
        auto* specs = at<cugeo_geometry_cuda_point_region_accumulator_device>(scratch,
                                                                specs_offset);
        auto* control = at<cugeo_geometry_cuda_point_region_reduction_control>(scratch,
                                                                  control_offset);
        auto* states = at<uint8_t>(scratch, state_offset);
        std::unique_ptr<Buffer> adaptive_states;
        PointOrder point_order;
        // Every window's Point order reuses these sort pages.
        SortStorage order_pages;

        // The bound-buffer owning handles are declared before the drain even
        // though their allocations follow semantic preflight. Therefore the
        // drain retires before every async-referenced buffer unwinds on
        // cancellation or any later provider failure.
        ProducerEvent producer_ready;
        Drain drain{c};
        driver(cuEventRecord(producer_ready.value, request->producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),
                                 producer_ready.value, 0));
        upload(c, specs, device_specs.data(),
               mul(request->accumulator_count,
                   sizeof(cugeo_geometry_cuda_point_region_accumulator_device)));
        stats->h2d_bytes = add(
            stats->h2d_bytes,
            mul(request->accumulator_count,
                sizeof(cugeo_geometry_cuda_point_region_accumulator_device)));

        // Semantic errors retain the same precedence as the prepared pair-bag
        // path.  Conservative aggregate overflow admission follows preflight
        // but still precedes initialization of any output state.
        submitted(cugeo_geometry_cuda_cpp_query_reset(&control->traversal, c->stream));
        const bool evaluate = proximity
            ? proximity_preflight(c, &point_view, prepared, request->spatial,
                                  &control->traversal, cancel, stats)
            : true;
        if (!proximity)
            preflight(c, &point_view, prepared, request->spatial,
                      &control->traversal, cancel, stats);
        if (proximity && evaluate)
            require(std::isfinite(request->spatial.radius.scalar_value),
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                    "point-region reduction requires a finite DWithin radius");
        if (proximity && evaluate)
            require(windows.operands.planar_xy(points,prepared.domain.point_count,nullptr,
                                               prepared.domain.point_begin) &&
                        index->axes_mask == CUGEO_GEOMETRY_CUDA_AXES_MASK_XY,
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                    "point-region DWithin reduction requires planar XY geometry");
        checkpoint(cancel);

        const bool requires_sum_bound =
            has_sum && prepared.domain.point_count &&
            prepared.domain.region_count && (!proximity || evaluate);

        if (prepared.domain.point_count > uint64_t(INT64_MAX)) {
            telemetry->decline_reason =
                CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_COUNT_OVERFLOW;
            throw Failure(
                CUGEO_GEOMETRY_CUDA_CAPACITY,
                "COUNT_VALID conservative overflow admission declined");
        }

        uint64_t bound_scratch_bytes = 0;
        if (requires_sum_bound)
            submitted(cugeo_geometry_cuda_cpp_point_region_sum_bound_scratch(
                prepared.domain.point_count, c->stream,
                &bound_scratch_bytes));
        bound_output = std::make_unique<Buffer>(
            c, requires_sum_bound ? sizeof(cugeo_geometry_cuda_point_region_sum_bound) : 0);
        bound_scratch = std::make_unique<Buffer>(c, bound_scratch_bytes);

        for (const auto& spec : device_specs) {
            if (spec.kind != CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64 ||
                !requires_sum_bound)
                continue;
            checkpoint(cancel);
            submitted(cugeo_geometry_cuda_cpp_point_region_sum_bound_reduce(
                spec.values, spec.validity, spec.validity_encoding,
                spec.validity_bit_offset, prepared.domain.point_begin,
                prepared.domain.point_count,
                static_cast<cugeo_geometry_cuda_point_region_sum_bound*>(
                    bound_output->address),
                bound_scratch->address, bound_scratch->logical_bytes,
                c->stream));
            ++stats->primitive_calls;
            ++telemetry->overflow_reduction_passes;
            cugeo_geometry_cuda_point_region_sum_bound bound{};
            download(c, &bound, bound_output->address, sizeof(bound));
            synchronize(c);
            stats->d2h_bytes = add(stats->d2h_bytes, sizeof(bound));
            ++stats->scalar_reads;
            ++telemetry->scalar_reads;
            checkpoint(cancel);
            if (bound.overflow) {
                telemetry->decline_reason =
                    CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_SUM_OVERFLOW;
                throw Failure(
                    CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "SUM_VALID_I64 conservative overflow admission declined");
            }
        }
        submitted(cugeo_geometry_cuda_cpp_point_region_reduction_initialize(
            &prepared.view, specs, request->accumulator_count,
            prepared.domain.region_count, result->region_rows,
            static_cast<int64_t*>(result->values), result->valid_counts,
            result->validity, control, c->stream));
        if (prepared.domain.region_count) ++stats->kernel_launches;

        telemetry->logical_workspace_peak_bytes = add(
            add(scratch.logical_bytes, bound_output->logical_bytes),
            bound_scratch->logical_bytes);

        windows.prepare(prepared.domain.point_begin,
                        evaluate && prepared.domain.region_count ? prepared.domain.point_count : 0);

        // Proximity metadata is an optional retained accelerator. Build it
        // only after every mandatory SUM bound has been admitted and proved,
        // immediately before traversal. A tight-cap decline must therefore
        // leave the mandatory reduction admitted and run the same exact
        // unindexed proximity evaluator without mutating the index first.
        if (proximity && evaluate && prepared.domain.region_count > 1 &&
            request->spatial.radius.scalar_value < FLT_MAX)
            build_proximity_flags(
                c, index, cancel, stats, &scratch, bound_output.get(),
                bound_scratch.get(),
                &telemetry->logical_workspace_peak_bytes);
        // DWithin over proximity flags runs warp-cooperative Point groups
        // (fragments/proximity_group.cuh) once the Point order below groups
        // the Points spatially; otherwise one lane per Point.
        const bool group_flags =
            proximity && evaluate && bool(index->proximity_flags);
        bool proximity_groups = false;
        if (prepared.domain.point_count && prepared.domain.region_count) {
            point_region_path(prepared.view, proximity, &telemetry->branch,
                              &telemetry->fallback_reason);
            stats->point_region_path = {telemetry->branch,
                                        telemetry->fallback_reason};
        }
        checkpoint(cancel);

        // Persistent lanes (fragments/persistent_lanes.cuh): each resident
        // lane owns one Point at a time and claims the next unstarted Point
        // when it completes. WKB coordinates are decoded a window at a time.
        // The configured tile's state, already allocated, is the admitted
        // floor and the exact fallback; the device's resident lane capacity
        // widens it only when that optional allocation fits. Each window
        // launches whole waves of the kernel it runs within these lanes.
        const auto work_per_launch =
            point_region_proximity_work_quantum(c->options.work_per_launch);
        auto lanes = baseline_point_tile;
        if (evaluate && prepared.domain.point_count &&
            prepared.domain.region_count) {
            uint64_t resident = 0;
            submitted(cugeo_geometry_cuda_cpp_point_region_reduction_resident_lanes(
                request->spatial.operation, &resident));
            // Point groups run one warp per possible group (32 lanes);
            // per-Point DWithin runs one lane per Point.
            const auto wide = (proximity && !group_flags
                                   ? point_region_pair_lane_rows
                                   : point_region_group_lane_rows)(
                windows.size(prepared.domain.point_count), c->options.point_tile, resident,
                point_region_state_capacity_rows(c->cap(0), c->granularity,
                                                 state_bytes));
            if (wide > lanes) {
                try {
                    auto candidate = std::make_unique<Buffer>(
                        c, cugeo_geometry_cuda_cpp_point_region_reduction_state_bytes(
                               operation, wide));
                    states = static_cast<uint8_t*>(candidate->address);
                    lanes = wide;
                    telemetry->adaptive_state_logical_bytes =
                        candidate->logical_bytes;
                    adaptive_states = std::move(candidate);
                } catch (const Failure& failure) {
                    if (failure.status != CUGEO_GEOMETRY_CUDA_CAPACITY) throw;
                }
            }
        }
        // Points in flight: group lanes may exceed the Point domain (one
        // warp per possible group), but never hold more Points than it.
        telemetry->admitted_point_tile_rows =
            std::min(lanes, windows.size(prepared.domain.point_count));
        telemetry->logical_workspace_peak_bytes = std::max(
            telemetry->logical_workspace_peak_bytes,
            add(add(add(scratch.logical_bytes, bound_output->logical_bytes),
                    bound_scratch->logical_bytes),
                adaptive_states ? adaptive_states->logical_bytes : 0));
        if (evaluate && prepared.domain.point_count &&
            prepared.domain.region_count) {
            telemetry->admitted_point_tile_rows = 0;
            uint64_t launches_per_checkpoint=1;
            for (uint64_t offset=0; offset<prepared.domain.point_count;) {
                auto window=prepared;
                window.domain.point_begin+=offset;
                checkpoint(cancel);
                point_order=PointOrder{};
                window.domain.point_count=windows.next(window.domain.point_begin,
                                                       prepared.domain.point_count-offset);
                point_view=windows.view;
                launched(cudaMemsetAsync(&control->next,0,sizeof(control->next),
                             static_cast<cudaStream_t>(c->stream)),
                         "point-region reduction window rewind failed");
                // DWithin lanes claim Points in this order too
                // (fragments/proximity_query.cu).
                point_order = build_point_order(c, &point_view, window, lanes,
                                                order_pages, stats);
                telemetry->point_order_pages += point_order.pages;
                telemetry->point_order_declines += point_order.declined;
                // An unordered group of 32 input rows can span the whole domain,
                // so its walk would visit nearly every leaf; a lone Point is a
                // group of its own without an order.
                proximity_groups =
                    group_flags &&
                    (point_order.layout() || window.domain.point_count == 1);
                if (proximity_groups) {
                    telemetry->branch =
                        CUGEO_GEOMETRY_CUDA_POINT_REGION_BRANCH_DWITHIN_POINT_GROUPS;
                    stats->point_region_path = {telemetry->branch,
                                                telemetry->fallback_reason};
                }
                // Per-Point lanes beyond the window's Points have nothing to
                // claim; lanes beyond whole waves of the launched kernel
                // would run a partial wave on every launch.
                uint64_t wave = 0;
                submitted(cugeo_geometry_cuda_cpp_point_region_reduction_wave(
                    request->spatial.operation, proximity_groups, &wave));
                const auto window_lanes = point_region_whole_waves(
                    group_flags && !proximity_groups
                        ? std::min(lanes, window.domain.point_count)
                        : lanes,
                    wave);
                telemetry->admitted_point_tile_rows =
                    std::max(telemetry->admitted_point_tile_rows,
                             std::min(window_lanes, window.domain.point_count));
                telemetry->logical_workspace_peak_bytes = std::max(
                    telemetry->logical_workspace_peak_bytes,
                    add(add(add(add(scratch.logical_bytes,
                                    bound_output->logical_bytes),
                                bound_scratch->logical_bytes),
                            adaptive_states ? adaptive_states->logical_bytes : 0),
                        add(point_order.logical_bytes(),
                            order_pages.storage
                                ? order_pages.storage->logical_bytes
                                : 0)));
                submitted(cugeo_geometry_cuda_cpp_point_region_reduction_park(
                    request->spatial.operation, proximity_groups, states,
                    window_lanes, c->stream));
                ++stats->kernel_launches;
                cugeo_geometry_cuda_point_region_reduction_control progress{};
                progress.traversal.pending = 1;
                // Carry the ramp across windows, but bound each first batch
                // by the launches that full lane completions need.
                uint64_t rounds = 0;
                auto batch=std::min(launches_per_checkpoint,
                    (window.domain.point_count-1)/window_lanes+1);
                while (progress.traversal.pending) {
                    for (uint64_t launch = 0; launch < batch;
                         ++launch) {
                        submitted(cugeo_geometry_cuda_cpp_point_region_reduction_step(
                            &point_view, &prepared.view, &window.domain,
                            request->spatial.operation, proximity_groups,
                            request->spatial.radius.scalar_value,
                            index->proximity_flags
                                ? static_cast<const uint8_t*>(
                                      index->proximity_flags->address)
                                : nullptr,
                            specs,
                            request->accumulator_count, window_lanes, work_per_launch,
                            states, point_order.layout(),
                            static_cast<int64_t*>(result->values),
                            result->valid_counts, control, c->stream));
                        ++stats->kernel_launches;
                        ++telemetry->continuation_launches;
                    }
                    download(c, &progress, control, sizeof(progress));
                    synchronize(c);
                    stats->d2h_bytes = add(stats->d2h_bytes, sizeof(progress));
                    ++stats->scalar_reads;
                    ++telemetry->scalar_reads;
                    ++telemetry->progress_scalar_reads;
                    ++rounds;
                    batch = launches_per_checkpoint =
                        std::min(kPointRegionMaxLaunchesPerCheckpoint,
                                 launches_per_checkpoint * 2);
                    if (proximity)
                        proximity_control_error(progress.traversal.error);
                    else
                        require(!progress.traversal.error, CUGEO_GEOMETRY_CUDA_CAPACITY,
                                "point-region reduction telemetry overflow");
                    require(!progress.fault, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                            "point-region reduction lane stalled");
                    require(progress.traversal.output_count <=
                                offset+window.domain.point_count,
                            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                            "point-region reduction completion count exceeds domain");
                    telemetry->completed_point_rows =
                        progress.traversal.output_count;
                    checkpoint(cancel);
                }
                telemetry->maximum_continuation_rounds = std::max(telemetry->maximum_continuation_rounds,rounds);
                require(progress.traversal.output_count ==
                            offset+window.domain.point_count,
                        CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                        "point-region reduction pass is incomplete");
                ++telemetry->point_tiles;
                offset+=window.domain.point_count;
            }
        }
        if (!evaluate || !prepared.domain.region_count)
            telemetry->completed_point_rows = prepared.domain.point_count;

        checkpoint(cancel);
        submitted(cugeo_geometry_cuda_cpp_point_region_reduction_finalize(
            specs, request->accumulator_count, prepared.domain.region_count,
            static_cast<int64_t*>(result->values), result->valid_counts,
            result->validity, c->stream));
        if (prepared.domain.region_count) ++stats->kernel_launches;
        cugeo_geometry_cuda_point_region_reduction_control host{};
        download(c, &host, control, sizeof(host));
        drain.retire();
        checkpoint(cancel);
        if (proximity)
            proximity_control_error(host.traversal.error);
        else
            require(!host.traversal.error, CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "point-region reduction telemetry overflow");
        stats->d2h_bytes = add(stats->d2h_bytes, sizeof(host));
        ++stats->scalar_reads;
        ++telemetry->scalar_reads;
        stats->candidate_pairs = host.traversal.candidates;
        stats->refinement_pairs = host.traversal.refinements;
        stats->matched_pairs = host.traversal.matches;
        stats->edge_visits = host.traversal.edge_visits;
        stats->edge_skips = host.traversal.edge_skips;
        stats->output_count = result->length;
        stats->reused_index = 1;
        telemetry->candidate_pairs = host.traversal.candidates;
        telemetry->refinement_pairs = host.traversal.refinements;
        telemetry->exact_match_pairs = host.traversal.matches;
        telemetry->edge_visits = host.traversal.edge_visits;
        telemetry->edge_skips = host.traversal.edge_skips;
        telemetry->aggregate_updates = host.aggregate_updates;
        telemetry->kernel_launches = stats->kernel_launches;
        telemetry->scalar_reads = stats->scalar_reads;
        telemetry->physical_workspace_peak_bytes = std::max(
            stats->scratch_bytes,
            pin_bytes({&scratch, bound_output.get(), bound_scratch.get(),
                       adaptive_states.get(), point_order.storage.get(),
                       order_pages.storage.get()}));
        stats->scratch_bytes = std::max(
            stats->scratch_bytes,
            telemetry->physical_workspace_peak_bytes);
        stats->primitive_scratch_bytes = std::max(
            stats->primitive_scratch_bytes, bound_scratch->logical_bytes);
        stats->retained_bytes = retained_bytes(index, {result->buffer.get()});
        stats->context_owned_device_bytes =
            c->owned - reclaimable_bytes(
                           {&scratch, bound_output.get(), bound_scratch.get(),
                            adaptive_states.get(), point_order.storage.get(),
                            order_pages.storage.get()});
        stats->observed_peak = c->observed_residency();
        record_index_reuse(index);
        *out = result.release();
    });
}

cugeo_geometry_cuda_status result_copy_point_region_reductions(
    void* context, void* resource, uint64_t* region_rows, int64_t* values,
    uint64_t* valid_counts, uint8_t* validity, uint64_t accumulator_count,
    uint64_t region_capacity, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        auto* result = static_cast<Result*>(resource);
        Scope scope(c);
        require(result->kind == CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS,
                CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "wrong result export kind");
        require(accumulator_count == result->accumulator_count,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "point-region reduction accumulator count mismatch");
        require(region_capacity >= result->length, CUGEO_GEOMETRY_CUDA_CAPACITY,
                "host output capacity below logical length");
        const auto cells = mul(result->length, result->accumulator_count);
        require((!result->length || region_rows) &&
                    (!cells || (values && valid_counts && validity)),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing point-region reduction host output span");
        Drain drain{c};
        download(c, region_rows, result->region_rows, mul(result->length, 8));
        download(c, values, result->values, mul(cells, 8));
        download(c, valid_counts, result->valid_counts, mul(cells, 8));
        download(c, validity, result->validity, cells);
        drain.retire();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
