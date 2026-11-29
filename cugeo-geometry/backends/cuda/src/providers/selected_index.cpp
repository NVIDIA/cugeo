// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_cpp_internal.hpp"
#include "group_keys.hpp"

#include "../fragments/prepared_view.h"
#include "../preparation/device_input.h"
#include "../preparation/selected_regions.h"

#include <cuda.h>

#include <algorithm>
#include <cstdint>
#include <memory>

extern "C" uint64_t cugeo_geometry_cuda_cpp_prepared_group_count(const cugeo_geometry_cuda_rt_query_session*);

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

void selected_status(int status,const char* message) {
    if (!status) return;
    require(status>=CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && status<=CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,message);
    throw Failure(static_cast<cugeo_geometry_cuda_status>(status),message);
}

}  // namespace

cugeo_geometry_cuda_status index_prepare_selected(
    void* context,
    void* region_resource,
    void* selection_resource,
    const cugeo_geometry_cuda_group_keys* keys,
    void** out,
    cugeo_geometry_cuda_selected_index_telemetry* telemetry,
    cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic,[&] {
        auto* c=static_cast<Context*>(context);
        auto* regions=static_cast<Geometry*>(region_resource);
        auto* selection=static_cast<Result*>(selection_resource);
        Scope scope(c);
        require(selection->kind==CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS && selection->all_valid,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"selected index requires an all-valid Boolean mask");
        const auto rows = regions->rows;
        require(selection->length==rows && selection->capacity==rows,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"selection mask must cover the full region relation");
        launched(cugeo_geometry_cuda_cpp_selected_region_ready(),
                 "selected-region readiness/local-memory check failed");

        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c,stats);
        Drain drain{c};
        const auto* mask=static_cast<const uint8_t*>(selection->values);
        Operands operands(c, stats);
        operands.use(regions, mask, CUGEO_GEOMETRY_CUDA_REGION);
        // A compacted WKB operand holds only selected rows, in slot order.
        auto region=region_source(c,regions,stats,operands.mapping(regions).keys ? nullptr : mask);
        auto& zones=region.zones;
        zones = operands.zones(regions, zones);

        Layout key_layout;
        const auto key_values=key_layout.slot(mul(keys->rows,8));
        const auto key_validity=key_layout.slot(keys->rows);
        Buffer key_buffer(c,key_layout.bytes);
        const auto key_bytes=write_group_keys(c,*keys,at<int64_t>(key_buffer,key_values),
                                              at<uint8_t>(key_buffer,key_validity));

        uint64_t analyze_bytes=0;
        selected_status(cugeo_geometry_cuda_cpp_selected_region_analyze_scratch(
                            zones.rows,&analyze_bytes,c->stream),
                        "selected-region analysis scratch query failed");
        Buffer analyze_buffer(c,analyze_bytes);
        cugeo_geometry_cuda_selected_region_shape shape{};
        cugeo_geometry_cuda_selected_region_telemetry analyze{};
        const geometry::ZonesView source{zones};
        selected_status(cugeo_geometry_cuda_cpp_selected_region_analyze(
                            &source,nullptr,
                            static_cast<const uint8_t*>(selection->values),
                            zones.rows,analyze_buffer.address,
                            analyze_buffer.logical_bytes,&shape,&analyze,c->stream),
                        "selected-region analysis failed");

        uint64_t materialize_scratch_bytes=0;
        selected_status(cugeo_geometry_cuda_cpp_selected_region_materialize_scratch(
                            zones.rows,&shape,
                            &materialize_scratch_bytes,c->stream),
                        "selected-region materialization scratch query failed");
        Layout compact_layout;
        const auto coordinates=compact_layout.slot(mul(shape.vertices,32));
        const auto states=compact_layout.slot(shape.rows);
        const auto dimensions=compact_layout.slot(shape.rows);
        const auto families=compact_layout.slot(shape.rows);
        const auto row_parts=compact_layout.slot(mul(add(shape.rows,1),8));
        const auto part_rings=compact_layout.slot(mul(add(shape.parts,1),8));
        const auto ring_coordinates=compact_layout.slot(mul(add(shape.rings,1),8));
        const auto group_values=compact_layout.slot(mul(shape.rows,8));
        const auto group_validity=compact_layout.slot(shape.rows);
        const auto source_rows=compact_layout.slot(mul(shape.rows,8));
        const auto source_families=compact_layout.slot(zones.source_families ? shape.rows : 0);
        const auto labels=compact_layout.slot(zones.row_srid ? mul(shape.rows,4) : 0);
        Buffer compact_buffer(c,compact_layout.bytes);
        Buffer materialize_scratch(c,materialize_scratch_bytes);

        geometry::ZonesView selected{};
        selected.coordinates=at<double>(compact_buffer,coordinates);
        selected.row_parts=at<uint64_t>(compact_buffer,row_parts);
        selected.part_rings=at<uint64_t>(compact_buffer,part_rings);
        selected.ring_coordinates=at<uint64_t>(compact_buffer,ring_coordinates);
        selected.states=at<uint8_t>(compact_buffer,states);
        selected.families=at<uint8_t>(compact_buffer,families);
        selected.dimensions=at<uint8_t>(compact_buffer,dimensions);
        if (zones.source_families) selected.source_families=at<uint8_t>(compact_buffer,source_families);
        selected.row_srid=zones.row_srid ? at<int32_t>(compact_buffer,labels) : nullptr;
        selected.ids=at<int64_t>(compact_buffer,group_values);
        selected.id_valid=at<uint8_t>(compact_buffer,group_validity);
        selected.rows=shape.rows;
        selected.parts=shape.parts;
        selected.rings=shape.rings;
        selected.vertices=shape.vertices;
        selected.coordinate_stride=4;
        selected.identity=source.identity;
        cugeo_geometry_cuda_selected_region_output compact{selected,
            at<uint64_t>(compact_buffer,source_rows),0};
        cugeo_geometry_cuda_selected_region_telemetry materialized{};
        selected_status(cugeo_geometry_cuda_cpp_selected_region_materialize(
                            &source,nullptr,
                            static_cast<const uint8_t*>(selection->values),
                            at<int64_t>(key_buffer,key_values),
                            at<uint8_t>(key_buffer,key_validity),keys->rows,
                            &shape,&compact,materialize_scratch.address,
                            materialize_scratch.logical_bytes,&materialized,c->stream),
                        "selected-region materialization failed");

        auto index=std::make_unique<Index>(c);
        auto options=c->execution();
        cugeo_geometry_cuda_rt_query_stats prepared{};
        uint64_t d2d=0;
        const auto prepare_status=preparation::prepare_selected_device(
            &compact.regions,compact.source_rows,&options,c->stream,nullptr,
            &index->session,&prepared,&d2d,nullptr);
        statistics(c,prepared,d2d,stats,true);
        check(prepare_status);

        index->bytes=prepared.retained_bytes;
        c->owned=add(c->owned,index->bytes); c->owned_changed();
        index->family_mask=shape.family_mask;
        index->axes_mask=shape.axes_mask;
        index->empty_parts=compact.empty_parts;
        index->identity=compact.regions.identity;
        index->rows=shape.rows;
        index->groups=cugeo_geometry_cuda_cpp_prepared_group_count(index->session);
        const auto version=group_key_version(*keys,source.identity);
        index->key_hi=version.hi;
        index->key_lo=version.lo;
        cugeo_geometry_cuda_prepared_view prepared_view{};
        prepared_view.struct_size=sizeof(prepared_view);
        prepared_view.abi_version=1;
        check(cugeo_geometry_cuda_cpp_get_prepared_view(index->session,&prepared_view));
        if (shape.rows)
            point_region_path(prepared_view,false,
                              &index->point_region_branch,
                              &index->point_region_fallback);

        stats->h2d_bytes=add(stats->h2d_bytes,key_bytes);
        stats->kernel_launches=add(stats->kernel_launches,
                                  add(analyze.kernel_launches,
                                      materialized.kernel_launches));
        stats->primitive_calls=add(stats->primitive_calls,
                                   add(analyze.primitive_calls,
                                       materialized.primitive_calls));
        stats->scalar_reads=add(stats->scalar_reads,
                                add(analyze.scalar_reads,
                                    materialized.scalar_reads));
        stats->d2h_bytes=add(stats->d2h_bytes,
                             add(analyze.d2h_bytes,materialized.d2h_bytes));
        stats->output_count=shape.rows;
        stats->candidate_pairs=zones.rows;
        stats->matched_pairs=shape.rows;
        stats->retained_bytes=index->bytes;
        stats->scratch_bytes=add(stats->scratch_bytes,
                                 pin_bytes({&key_buffer,&analyze_buffer,
                                            &compact_buffer,
                                            &materialize_scratch}));
        stats->point_region_path.branch=index->point_region_branch;
        stats->point_region_path.fallback_reason=index->point_region_fallback;
        stats->context_owned_device_bytes=
            c->owned-reclaimable_bytes({&key_buffer,&analyze_buffer,
                                        &compact_buffer,&materialize_scratch});

        telemetry->provider=CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
        telemetry->input_rows=zones.rows;
        telemetry->selected_rows=shape.rows;
        telemetry->selected_parts=shape.parts;
        telemetry->selected_rings=shape.rings;
        telemetry->selected_vertices=shape.vertices;
        telemetry->selection_items=materialized.selection_items;
        telemetry->topology_items=materialized.topology_items;
        telemetry->copied_vertices=materialized.copied_vertices;
        telemetry->primitive_calls=stats->primitive_calls;
        telemetry->kernel_launches=stats->kernel_launches;
        telemetry->scalar_reads=stats->scalar_reads;
        telemetry->retained_index_bytes=index->bytes;
        telemetry->index_preparation_count=1;

        stats->observed_peak=std::max(stats->observed_peak,c->observed_residency());
        *out=index.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
