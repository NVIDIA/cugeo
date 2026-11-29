// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: cuda_cpp normalized and private WKB gather validation, the output
// layout, allocation, stream ordering, pass sequencing and owned geometry
// publication.
// Does not own: the public boundary (api/geometry_gather.cpp) or the kernels
// (device/geometry_gather.cu).
#include "geometry_gather.hpp"
#include "../geometry/region_layout.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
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

void validate_selection(Context* c, const cugeo_geometry_cuda_cuda_geometry_gather_desc& in,
                        uint32_t source_count) {
    require(in.device_ordinal == c->options.device_ordinal &&
                in.cuda_context == c->context,
            CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "geometry gather selection context/device mismatch");
    stream_owner(c, in.producer_stream);
    require(in.rows_bytes == mul(in.count, 8), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "geometry gather row-ID span/extent mismatch");
    require(!in.count || in.rows, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "missing geometry gather row-ID span");
    require(!in.rows || reinterpret_cast<uintptr_t>(in.rows) % 8 == 0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "misaligned geometry gather row-ID span");
    require(in.source_of_bytes == (in.source_of ? mul(in.count, 4) : 0),
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "geometry gather source span/extent mismatch");
    require(!in.count || in.source_of || source_count == 1, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "several gather sources need a per-row source span");
    require(!in.source_of || reinterpret_cast<uintptr_t>(in.source_of) % 4 == 0,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "misaligned geometry gather source span");
    device_span(c, in.rows, in.rows_bytes);
    device_span(c, in.source_of, in.source_of_bytes);
    assurance(in.identity);
}

[[noreturn]] void invalid_row(Context* c, const cugeo_geometry_cuda_cuda_geometry_gather_desc& in,
                              uint64_t position, cugeo_geometry_cuda_stats* stats) {
    uint64_t row = UINT64_MAX;
    uint32_t source = 0;
    download(c, &row, in.rows + position, sizeof(row));
    if (in.source_of) download(c, &source, in.source_of + position, sizeof(source));
    synchronize(c);
    stats->d2h_bytes = add(stats->d2h_bytes, in.source_of ? 12 : 8);
    stats->scalar_reads += in.source_of ? 2 : 1;
    char message[224]{};
    std::snprintf(message, sizeof(message),
                  "selected row %llu of source %u at position %llu is outside "
                  "the source geometries",
                  static_cast<unsigned long long>(row), source,
                  static_cast<unsigned long long>(position));
    throw Failure(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, message);
}

// The dimensions of the present Point rows of `source`: its present axes
// when every present row is a Point, else those its producer recorded.
uint32_t point_axes(const Geometry& source) {
    const auto families = source.present_family_mask;
    if (!(families & CUGEO_GEOMETRY_CUDA_FAMILY_POINT)) return 0;
    const auto axes = families == CUGEO_GEOMETRY_CUDA_FAMILY_POINT ? source.present_axes_mask
                                                     : source.present_point_axes_mask;
    require(axes != 0, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "geometry gather source has Point rows of no dimension");
    return axes;
}

// A gather of no row: the empty output of its layout, which keeps the present
// rows of its sources (of their Point rows for a Point output) and the
// dimensions of their present Point rows, from the sources' recorded masks:
// it reads no row and does no device work but the region output's offsets.
std::unique_ptr<Geometry> empty_gather(Context* c, void* const* sources, uint32_t source_count,
                                       bool region, const cugeo_geometry_cuda_geometry_identity& id,
                                       cugeo_geometry_cuda_stats* stats) {
    auto geometry = std::make_unique<Geometry>();
    geometry->kind = region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
    geometry->allocation_evidence = c->owned_evidence();
    geometry->identity = id;
    uint32_t points = 0;
    for (uint32_t i = 0; i < source_count; ++i) {
        const auto& source = *static_cast<const Geometry*>(sources[i]);
        if (region) {
            geometry->present_family_mask |= source.present_family_mask;
            geometry->present_axes_mask |= source.present_axes_mask;
        } else {
            geometry->present_family_mask |= source.present_family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
        }
        points |= point_axes(source);
    }
    if (region) geometry->present_point_axes_mask = points;
    else geometry->present_axes_mask = points;
    Layout layout;
    if (region) {
        // The layout of gather_regions for no row: the row, part and ring
        // offsets each hold their one zero.
        const auto co = layout.slot(0), ost = layout.slot(0), odi = layout.slot(0),
                   ofa = layout.slot(0), rp = layout.slot(8), pr = layout.slot(8),
                   rc = layout.slot(8);
        geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
        auto& output = *geometry->buffer;
        Drain drain{c};
        driver(cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(output.address), 0, layout.bytes,
                               static_cast<CUstream>(c->stream)));
        geometry->completion.record(c);
        drain.deferred();
        geometry->zones = {at<double>(output, co), at<uint64_t>(output, rp),
                           at<uint64_t>(output, pr), at<uint64_t>(output, rc),
                           at<uint8_t>(output, ost), at<uint8_t>(output, ofa),
                           at<uint8_t>(output, odi), nullptr, nullptr, 0, 0, 0, 0,
                           identity(id)};
    } else {
        const auto co = layout.slot(0), st = layout.slot(0), di = layout.slot(0);
        geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
        auto& output = *geometry->buffer;
        geometry->family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
        geometry->points = {at<double>(output, co), at<uint8_t>(output, st),
                            at<uint8_t>(output, di), 0, identity(id)};
    }
    stats->retained_bytes = geometry->buffer->bytes;
    stats->context_owned_device_bytes = c->owned;
    stats->observed_peak = c->observed_residency();
    return geometry;
}

}  // namespace

std::unique_ptr<Geometry> allocate_gather_regions(
    Context* c, uint64_t rows, cugeo_geometry_cuda_cpp_gather_counts totals, cugeo_geometry_cuda_geometry_identity tag,
    bool source_families) {
    Layout layout;
    const auto co = layout.slot(mul(totals.vertices, 32)), st = layout.slot(rows),
               di = layout.slot(rows), fa = layout.slot(rows),
               sf = source_families ? layout.slot(rows) : 0,
               labels = tag.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? layout.slot(mul(rows,4)) : 0,
               rp = layout.slot(mul(add(rows, 1), 8)),
               pr = layout.slot(mul(add(totals.parts, 1), 8)),
               rc = layout.slot(mul(add(totals.rings, 1), 8));
    auto geometry = std::make_unique<Geometry>();
    geometry->kind = CUGEO_GEOMETRY_CUDA_REGION; geometry->allocation_evidence = c->owned_evidence();
    geometry->rows = rows; geometry->identity = tag;
    geometry->parts = totals.parts; geometry->rings = totals.rings;
    geometry->vertices = totals.vertices;
    geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
    auto& b = *geometry->buffer;
    geometry->zones = {at<double>(b, co), at<uint64_t>(b, rp), at<uint64_t>(b, pr),
        at<uint64_t>(b, rc), at<uint8_t>(b, st), at<uint8_t>(b, fa), at<uint8_t>(b, di),
        nullptr, nullptr, rows, totals.parts, totals.rings, totals.vertices, identity(tag)};
    if (source_families) geometry->zones.source_families = at<uint8_t>(b, sf);
    if (tag.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) geometry->zones.row_srid=at<int32_t>(b,labels);
    return geometry;
}

void fill_gather_regions(Context* c, Geometry& geometry, cugeo_geometry_cuda_cpp_gather_selection selection,
    const cugeo_geometry_cuda_cpp_gather_counts* counts, void* scratch, uint64_t scratch_bytes,
    const cugeo_geometry_cuda_cpp_gather_counts* device_totals, uint32_t* fault, cugeo_geometry_cuda_stats* stats, uint8_t null_family) {
    auto& z = geometry.zones;
    launched(cugeo_geometry_cuda_cpp_gather_region_fill(selection, counts,
        {geometry.parts, geometry.rings, geometry.vertices},
        {const_cast<uint8_t*>(z.states), const_cast<uint8_t*>(z.families),
         const_cast<uint8_t*>(z.dimensions), const_cast<uint8_t*>(z.source_families),const_cast<int32_t*>(z.row_srid)}, null_family, const_cast<uint64_t*>(z.row_parts),
        const_cast<uint64_t*>(z.part_rings), const_cast<uint64_t*>(z.ring_coordinates),
        const_cast<double*>(z.coordinates), scratch, scratch_bytes, c->stream,
        &stats->kernel_launches, &stats->primitive_calls, device_totals, fault),
        "geometry gather fill launch failed");
}

std::unique_ptr<Geometry> gather_regions(
    Context* c, const cugeo_geometry_cuda_cpp_gather_source* views, uint32_t source_count,
    const cugeo_geometry_cuda_cuda_geometry_gather_desc& in, uint64_t parts_bound, cugeo_geometry_cuda_stats* stats) {
    cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    const bool sample_residency = stats != nullptr;
    if (!stats) stats = &local;
    Buffer source_buffer(c, mul(source_count, sizeof(cugeo_geometry_cuda_cpp_gather_source)));
    // Phase-one scratch: [counts count+1 | control] contiguous, so one read
    // returns the totals and the validation word; then the CUB temp.
    Layout scratch_layout;
    const auto counts_bytes = mul(add(in.count, 1), sizeof(cugeo_geometry_cuda_cpp_gather_counts));
    const auto counts_offset =
        scratch_layout.slot(add(counts_bytes, sizeof(cugeo_geometry_cuda_cpp_gather_control)));
    uint64_t temp_bytes = 0;
    const cugeo_geometry_cuda_cpp_gather_selection device_selection{
        static_cast<const cugeo_geometry_cuda_cpp_gather_source*>(source_buffer.address),
        source_count, in.rows, in.source_of, in.count};
    launched(cugeo_geometry_cuda_cpp_gather_region_scratch(device_selection, &temp_bytes, c->stream),
             "geometry gather scratch query failed");
    const auto temp_offset = scratch_layout.slot(temp_bytes);
    Buffer scratch(c, scratch_layout.bytes);
    auto* counts = at<cugeo_geometry_cuda_cpp_gather_counts>(scratch, counts_offset);
    auto* control = reinterpret_cast<cugeo_geometry_cuda_cpp_gather_control*>(
        static_cast<uint8_t*>(scratch.address) + counts_offset + counts_bytes);

    std::unique_ptr<Geometry> geometry;
    struct {
        cugeo_geometry_cuda_cpp_gather_counts totals;
        cugeo_geometry_cuda_cpp_gather_control control;
    } evidence{};
    static_assert(sizeof(evidence) == sizeof(cugeo_geometry_cuda_cpp_gather_counts) +
                                      sizeof(cugeo_geometry_cuda_cpp_gather_control),
                  "gather evidence must be the contiguous totals+control tail");
    {
        Drain drain{c};
        upload(c, source_buffer.address, views,
               mul(source_count, sizeof(cugeo_geometry_cuda_cpp_gather_source)));
        launched(cugeo_geometry_cuda_cpp_gather_region_counts(device_selection, counts, control,
                                                c->stream, &stats->kernel_launches, nullptr),
                 "geometry gather count launch failed");
        launched(cugeo_geometry_cuda_cpp_gather_region_scan(counts, in.count,
                                              at<uint8_t>(scratch, temp_offset), temp_bytes,
                                              c->stream, &stats->primitive_calls),
                 "geometry gather scan failed");
        launched(cugeo_geometry_cuda_cpp_gather_region_empty_parts(device_selection, counts,
                                                     parts_bound, control, c->stream,
                                                     &stats->kernel_launches),
                 "geometry gather empty-part count launch failed");
        download(c, &evidence, counts + in.count, sizeof(evidence));
        synchronize(c);
        stats->d2h_bytes = sizeof(evidence);
        stats->scalar_reads = 1;
        if (evidence.control.invalid_position != UINT64_MAX)
            invalid_row(c, in, evidence.control.invalid_position, stats);
        if (evidence.control.nonfinite_position != UINT64_MAX) {
            char message[192]{};
            std::snprintf(message, sizeof(message),
                          "selected Point at position %llu has one NaN or an infinite X or Y; "
                          "region rows take finite Points only",
                          static_cast<unsigned long long>(evidence.control.nonfinite_position));
            throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
        }
        const auto& totals = evidence.totals;
        // A NULL row of a Point-layout source takes the family a decode of the
        // output's rows gives a NULL row: the lowest family of the present
        // rows, else a region decode's default, Polygon (providers/cuda_cpp.cpp).
        const auto null_family = geometry::null_family(evidence.control.present_families, 3);
        if (evidence.control.null_points)
            evidence.control.family_mask |= uint32_t{1} << (null_family - 1);
        bool source_families = false;
        for (uint32_t s = 0; s < source_count; ++s)
            source_families |= !views[s].point && views[s].zones.source_families;
        geometry = allocate_gather_regions(c, in.count, totals, in.identity, source_families);
        fill_gather_regions(c, *geometry, device_selection, counts,
            at<uint8_t>(scratch, temp_offset), temp_bytes, nullptr, nullptr, stats, null_family);
        drain.retire();
        geometry->family_mask = evidence.control.family_mask;
        geometry->present_family_mask = evidence.control.present_families;
        geometry->present_axes_mask = evidence.control.present_axes & 0xfu;
        geometry->present_point_axes_mask = evidence.control.present_axes >> 4;
    }
    geometry->axes_mask = evidence.control.axes_mask;
    geometry->empty_parts = evidence.control.empty_parts;
    stats->output_count = in.count;
    stats->retained_bytes = geometry->buffer->bytes;
    stats->scratch_bytes = pin_bytes({&scratch, &source_buffer});
    stats->context_owned_device_bytes =
        c->owned - reclaimable_bytes({&scratch, &source_buffer});
    stats->observed_peak = sample_residency ? c->observed_residency() : 0;
    return geometry;
}

cugeo_geometry_cuda_status geometry_gather_device(
    void* context, void* const* source_resources, uint32_t source_count,
    const cugeo_geometry_cuda_cuda_geometry_gather_desc* selection, void** out,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
        const bool sample_residency = stats != nullptr;
        if (!stats) stats = &local;
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        launched(cugeo_geometry_cuda_cpp_geometry_gather_ready(), "geometry gather readiness/local-memory check failed");
        const auto& in = *selection;
        validate_selection(c, in, source_count);
        bool wkb = false;
        for (uint32_t i = 0; i < source_count; ++i)
            wkb = wkb || static_cast<Geometry*>(source_resources[i])->storage == Geometry::Storage::Wkb;
        if (wkb) {
            std::vector<const Geometry*> sources(source_count);
            for (uint32_t i = 0; i < source_count; ++i)
                sources[i] = static_cast<Geometry*>(source_resources[i]);
            require(!in.flags, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "WKB gather has no layout promotion");
            *out = gather_wkb(c, sources.data(), source_count, in, sample_residency ? stats : nullptr).release();
            return;
        }
        std::vector<cugeo_geometry_cuda_cpp_gather_source> views(source_count);
        uint64_t source_parts = 0;
        const bool region_layout = in.flags & CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
        const bool point_layout = in.flags & CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT;
        const auto kind = static_cast<Geometry*>(source_resources[0])->kind;
        const bool region = region_layout || (!point_layout && kind == CUGEO_GEOMETRY_CUDA_REGION);
        for (uint32_t i = 0; i < source_count; ++i) {
            const auto* source = static_cast<Geometry*>(source_resources[i]);
            require(region_layout || point_layout || source->kind == kind, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                    "geometry gather sources mix Point and region kinds");
            assurance(source->identity);
            require(in.identity.assurance != CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID ||
                        source->identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a VALID gather output needs VALID sources");
            require(in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
                    (source->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM && source->identity.srid == in.identity.srid), CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                    "geometry gather sources and output differ in SRID");
            require(in.identity.srid_mode!=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || source->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
                    (source->identity.srid>=0 && source->identity.srid<=999999),CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "uniform source SRID is outside the normalized numeric label domain");
            views[i].points = source->points;
            views[i].zones = source->zones;
            views[i].point = source->kind == CUGEO_GEOMETRY_CUDA_POINT;
            // A Point-layout row is at most one part.
            source_parts = std::max(source_parts,
                                    views[i].point ? uint64_t{1} : source->zones.parts);
        }
        // Every output row holds at most its source's parts.
        const auto parts_bound =
            source_parts && in.count > UINT64_MAX / source_parts ? UINT64_MAX
                                                                 : in.count * source_parts;
        require(!region || in.count < CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT,
                CUGEO_GEOMETRY_CUDA_CAPACITY, "geometry gather row count exceeds the scan domain");

        ProducerEvent ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->runtime_baseline = sample_residency ? c->residency() : 0;
        AllocationPlan plan(c, stats);

        if (!in.count) {
            *out = empty_gather(c, source_resources, source_count, region, in.identity, stats)
                       .release();
            return;
        }
        if (region) {
            *out = gather_regions(c, views.data(), source_count, in, parts_bound,
                                  sample_residency ? stats : nullptr).release();
            return;
        }

        Buffer source_buffer(c, mul(source_count, sizeof(cugeo_geometry_cuda_cpp_gather_source)));
        Layout scratch_layout;
        const auto counts_bytes = 0;
        const auto counts_offset =
            scratch_layout.slot(add(counts_bytes, sizeof(cugeo_geometry_cuda_cpp_gather_control)));
        uint64_t temp_bytes = 0;
        const cugeo_geometry_cuda_cpp_gather_selection device_selection{
            static_cast<const cugeo_geometry_cuda_cpp_gather_source*>(source_buffer.address),
            source_count, in.rows, in.source_of, in.count};
        const auto temp_offset = scratch_layout.slot(temp_bytes);
        Buffer scratch(c, scratch_layout.bytes);
        auto* control = reinterpret_cast<cugeo_geometry_cuda_cpp_gather_control*>(
            static_cast<uint8_t*>(scratch.address) + counts_offset + counts_bytes);

        auto geometry = std::make_unique<Geometry>();
        geometry->kind = CUGEO_GEOMETRY_CUDA_POINT;
        geometry->allocation_evidence = c->owned_evidence();
        geometry->rows = in.count;
        geometry->identity = in.identity;
        struct {
            cugeo_geometry_cuda_cpp_gather_counts totals;
            cugeo_geometry_cuda_cpp_gather_control control;
        } evidence{};
        static_assert(sizeof(evidence) == sizeof(cugeo_geometry_cuda_cpp_gather_counts) +
                                              sizeof(cugeo_geometry_cuda_cpp_gather_control),
                      "gather evidence must be the contiguous totals+control tail");
        {
            Drain drain{c};
            upload(c, source_buffer.address, views.data(),
                   mul(source_count, sizeof(cugeo_geometry_cuda_cpp_gather_source)));
            Layout layout;
            const bool per_value=in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
            const auto labels=layout.slot(per_value ? mul(in.count,4) : 0);
            const auto co = layout.slot(mul(in.count, 32)), st = layout.slot(in.count),
                       di = layout.slot(in.count);
            geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
            auto& output = *geometry->buffer;
            launched(cugeo_geometry_cuda_cpp_gather_points(device_selection, at<double>(output, co),
                                             at<uint8_t>(output, st), at<uint8_t>(output, di),
                                             per_value ? at<int32_t>(output,labels) : nullptr,
                                             control, c->stream, &stats->kernel_launches),
                     "geometry gather point launch failed");
            download(c, &evidence.control, control, sizeof(evidence.control));
            drain.retire();
            stats->d2h_bytes = sizeof(evidence.control);
            stats->scalar_reads = 1;
            if (evidence.control.invalid_position != UINT64_MAX)
                invalid_row(c, in, evidence.control.invalid_position, stats);
            if (evidence.control.non_point_position != UINT64_MAX) {
                char message[160]{};
                std::snprintf(message, sizeof(message),
                              "selected row at position %llu is neither NULL nor a Point",
                              static_cast<unsigned long long>(
                                  evidence.control.non_point_position));
                throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
            }
            geometry->vertices = in.count;
            geometry->family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
            geometry->present_axes_mask = evidence.control.present_axes;
            if (geometry->present_axes_mask) geometry->present_family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
            geometry->points = {at<double>(output, co), at<uint8_t>(output, st),
                                at<uint8_t>(output, di), in.count, identity(in.identity)};
            geometry->points.row_srid=per_value ? at<int32_t>(output,labels) : nullptr;
        }
        geometry->axes_mask = evidence.control.axes_mask;
        geometry->empty_parts = evidence.control.empty_parts;
        stats->output_count = in.count;
        stats->retained_bytes = geometry->buffer->bytes;
        stats->scratch_bytes = pin_bytes({&scratch, &source_buffer});
        stats->context_owned_device_bytes =
            c->owned - reclaimable_bytes({&scratch, &source_buffer});
        stats->observed_peak = sample_residency ? c->observed_residency() : 0;
        *out = geometry.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp

namespace cugeo_geometry_cuda::cuda_cpp {
std::unique_ptr<Geometry> gather_wkb(Context* c,const Geometry* const* sources,uint32_t source_count,
    const cugeo_geometry_cuda_cuda_geometry_gather_desc& in,cugeo_geometry_cuda_stats* stats) {
    cugeo_geometry_cuda_stats local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
    const bool sample_residency = stats != nullptr;
    if (!stats) stats = &local;
    require(sources && source_count,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"private WKB gather needs sources");
    validate_selection(c,in,source_count);
    require(in.count<CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT,CUGEO_GEOMETRY_CUDA_CAPACITY,"private WKB gather exceeds scan domain");
    std::vector<cugeo_geometry_cuda_cpp_export_geometry> views;
    bool carry_families=false;
    for (uint32_t i=0;i<source_count;++i) {
        const auto* source=sources[i];
        require(source && !source->import_failure, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                "WKB gather needs completed sources");
        require(source->buffer->owner==c,CUGEO_GEOMETRY_CUDA_WRONG_OWNER,"private WKB gather source owner differs");
        assurance(source->identity);
        require(in.identity.assurance!=CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID || source->identity.assurance==CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"a VALID gather output needs VALID sources");
        require(in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
                (in.identity.srid==source->identity.srid && source->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM),
                CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,"private WKB gather SRID differs");
        require(in.identity.srid_mode!=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE || source->identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
                (source->identity.srid>=0 && source->identity.srid<=999999),
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,"per-value gather requires normalized source labels");
        if (!i) views.reserve(source_count);
        views.push_back(export_geometry_view(*source));
        carry_families |= source->source_family_codes()!=nullptr;
    }
    ProducerEvent ready;
    driver(cuEventRecord(ready.value,in.producer_stream));
    driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream),ready.value,0));
    stats->runtime_baseline=sample_residency ? c->residency() : 0;
    AllocationPlan plan(c,stats);
    Buffer source_buffer(c,mul(source_count,sizeof(cugeo_geometry_cuda_cpp_export_geometry)));
    cugeo_geometry_cuda_cpp_wkb_gather_selection selection{static_cast<const cugeo_geometry_cuda_cpp_export_geometry*>(source_buffer.address),
                                            source_count,in.rows,in.source_of,in.count,in.identity.srid};
    uint64_t temp_bytes=0;
    launched(cugeo_geometry_cuda_cpp_wkb_gather_scratch(selection,&temp_bytes,c->stream),"private WKB gather scratch query failed");
    Layout scratch_layout;
    const auto counts_bytes=mul(add(in.count,1),sizeof(cugeo_geometry_cuda_cpp_wkb_gather_counts));
    const auto counts_offset=scratch_layout.slot(add(counts_bytes,sizeof(cugeo_geometry_cuda_cpp_wkb_gather_control)));
    const auto temp_offset=scratch_layout.slot(temp_bytes);
    Buffer scratch(c,scratch_layout.bytes);
    auto* counts=at<cugeo_geometry_cuda_cpp_wkb_gather_counts>(scratch,counts_offset);
    auto* control=reinterpret_cast<cugeo_geometry_cuda_cpp_wkb_gather_control*>(reinterpret_cast<uint8_t*>(counts)+counts_bytes);
    struct { cugeo_geometry_cuda_cpp_wkb_gather_counts totals;cugeo_geometry_cuda_cpp_wkb_gather_control control; } evidence{};
    static_assert(sizeof(evidence)==sizeof(evidence.totals)+sizeof(evidence.control),"contiguous gather readback");
    std::unique_ptr<Buffer> ring_destinations, output, source_families;
    Drain drain{c};
    upload(c,source_buffer.address,views.data(),mul(source_count,sizeof(cugeo_geometry_cuda_cpp_export_geometry)));
    launched(cugeo_geometry_cuda_cpp_wkb_gather_counts_scan(selection,counts,control,at<uint8_t>(scratch,temp_offset),
        temp_bytes,c->stream,&stats->kernel_launches,&stats->primitive_calls),"private WKB gather count/scan failed");
    download(c,&evidence,counts+in.count,sizeof(evidence));
    synchronize(c);
    stats->d2h_bytes=sizeof(evidence);stats->scalar_reads=1;
    if (evidence.control.selection.invalid_position!=UINT64_MAX) invalid_row(c,in,evidence.control.selection.invalid_position,stats);
    require(!evidence.control.selection.serialization_failure, CUGEO_GEOMETRY_CUDA_CAPACITY,
            "a gathered row exceeds WKB member, ring or vertex counts");
    require(evidence.totals.bytes<=uint64_t(INT64_MAX) && evidence.totals.exceptions<=uint64_t(INT64_MAX),
            CUGEO_GEOMETRY_CUDA_CAPACITY,"private WKB gathered extent overflow");
    require(!evidence.totals.rings || evidence.totals.bytes<(uint64_t(1)<<62),
            CUGEO_GEOMETRY_CUDA_CAPACITY,"decoded ring destinations exceed the tagged-byte domain");
    require(!evidence.control.facts.malformed && !evidence.control.facts.crs_mismatch,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,"gather source WKB facts differ");
    auto summary=evidence.control.facts.summary;
    summary.payload_bytes=evidence.totals.bytes;
    cugeo_geometry_cuda_cpp_wkb_view view{};
    for (uint32_t i=0;i<source_count;++i)
        view.explicit_srid |= sources[i]->wkb && sources[i]->wkb->view.explicit_srid;
    view.rows=in.count;view.offsets_bytes=mul(add(in.count,1),8);view.payload_bytes=evidence.totals.bytes;
    view.states_bytes=view.dimensions_bytes=view.families_bytes=in.count;
    view.nan_points_bytes=mul(evidence.totals.exceptions,8);
    ring_destinations=std::make_unique<Buffer>(c, mul(evidence.totals.rings, 8));
    Layout output_layout;
    const auto offsets=output_layout.slot(view.offsets_bytes),payload=output_layout.slot(view.payload_bytes);
    const auto states=output_layout.slot(in.count),dimensions=output_layout.slot(in.count),families=output_layout.slot(in.count);
    const auto nan_points=output_layout.slot(view.nan_points_bytes);
    const auto labels=output_layout.slot(in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? mul(in.count,4) : 0);
    output=std::make_unique<Buffer>(c,output_layout.bytes);
    if (carry_families) source_families=std::make_unique<Buffer>(c,in.count);
    view.offsets=at<int64_t>(*output,offsets);view.payload=at<uint8_t>(*output,payload);
    view.row_srid=in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? at<int32_t>(*output,labels) : nullptr;
    view.states=at<uint8_t>(*output,states);view.dimensions=at<uint8_t>(*output,dimensions);
    view.families=at<uint8_t>(*output,families);view.nan_points=at<uint64_t>(*output,nan_points);
    launched(cugeo_geometry_cuda_cpp_wkb_gather_fill(selection,counts,view,
        source_families ? at<uint8_t>(*source_families,0) : nullptr,
        at<uint64_t>(*ring_destinations,0),evidence.totals.vertices,at<uint8_t>(scratch,temp_offset),temp_bytes,
        c->stream,&stats->kernel_launches,&stats->primitive_calls),"private WKB gather fill failed");
    drain.retire();
    auto result=std::make_unique<Geometry>(std::move(output),view,summary,in.identity);
    // A gather of no row keeps its sources' present rows (cugeo_geometry_cuda_geometry_info).
    if (!in.count)
        for (uint32_t i=0;i<source_count;++i) {
            result->present_family_mask|=sources[i]->present_family_mask;
            result->present_axes_mask|=sources[i]->present_axes_mask;
        }
    result->source_families=std::move(source_families);
    stats->retained_bytes=pin_bytes({result->buffer.get(),result->source_families.get()});
    stats->scratch_bytes=pin_bytes({&source_buffer,&scratch,ring_destinations.get()});
    stats->context_owned_device_bytes=c->owned-reclaimable_bytes({&source_buffer,&scratch,ring_destinations.get()});
    stats->output_count=in.count;stats->observed_peak=sample_residency ? c->observed_residency() : 0;
    return result;
}
}
