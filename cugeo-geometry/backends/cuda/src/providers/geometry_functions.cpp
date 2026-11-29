// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the cuda_cpp provider side of cugeo_geometry_cuda_geometry_measure_device and
// cugeo_geometry_cuda_geometry_derive_device: span, stream, identity and parameter
// validation, allocation, the device passes' sequencing and publication of a
// derived geometry.
// Does not own: the public boundaries (api/geometry_functions.cpp), the
// kernels (device/geometry_functions.cu), the buffer and convex hull
// derivations (providers/geometry_buffer.cpp, providers/geometry_hull.cpp),
// the unary union (providers/geometry_unary_union.cpp) or the Intersects
// operand (providers/geometry_intersects_operand.cpp).
#include "cuda_cpp_internal.hpp"
#include "srid_labels.hpp"

#include "../device/geometry_functions.h"
#include "geometry_buffer.hpp"
#include "geometry_boundary.hpp"
#include "geometry_hull.hpp"
#include "geometry_intersects_operand.hpp"
#include "geometry_unary_union.hpp"

#include <optional>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};

void wait_for(Context* c, CUcontext cuda_context, int32_t device_ordinal, CUstream producer,
              ProducerEvent& ready, const char* subject) {
    require(device_ordinal == c->options.device_ordinal && cuda_context == c->context,
            CUGEO_GEOMETRY_CUDA_WRONG_OWNER, subject);
    stream_owner(c, producer);
    driver(cuEventRecord(ready.value, producer));
    driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
}

cugeo_geometry_cuda_cpp_function_source source_of(const Geometry& geometry, const Operands& operands) {
    cugeo_geometry_cuda_cpp_function_source source{};
    source.points = operands.points(&geometry);
    source.zones = operands.zones(&geometry);
    source.region = geometry.kind == CUGEO_GEOMETRY_CUDA_REGION ? 1u : 0u;
    source.rows = operands.extent(&geometry);
    if (geometry.wkb) {
        source.region = 1;
        source.zones.states = geometry.wkb->view.states;
        source.zones.dimensions = geometry.wkb->view.dimensions;
        source.zones.families = geometry.wkb->view.families;
        source.zones.rows = geometry.rows;
        source.zones.identity = identity(geometry.identity);
    }
    return source;
}

uint64_t measure_width(uint32_t measure) {
    switch (measure) {
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA:
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH:
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER:
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN:
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMIN:
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMAX:
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMAX:
            return 8;
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX:
            return 32;
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS:
            return 4;
        case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE:
            return 1;
        default:
            return 0;
    }
}

}  // namespace

cugeo_geometry_cuda_status geometry_measure_device(void* context, void* resource,
                                     const cugeo_geometry_cuda_cuda_geometry_measure_desc* request,
                                     cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        const auto& geometry = *static_cast<Geometry*>(resource);
        const auto& in = *request;
        const auto width = measure_width(in.measure);
        require(width != 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown geometry measure");
        const auto rows = geometry.rows;
        require(in.values_bytes == mul(rows, width) && in.valid_bytes == rows,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "geometry measure span/extent mismatch");
        require(!rows || (in.values && in.valid), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "missing geometry measure output span");
        require(reinterpret_cast<uintptr_t>(in.values) % (width < 8 ? width : 8) == 0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "misaligned geometry measure values span");
        device_span(c, in.values, in.values_bytes);
        device_span(c, in.valid, in.valid_bytes);
        require(in.selected_bytes == (in.selected != nullptr ? rows : 0), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "geometry measure selection span/extent mismatch");
        if (in.selected != nullptr) device_span(c, in.selected, in.selected_bytes);
        ProducerEvent ready;
        wait_for(c, in.cuda_context, in.device_ordinal, in.producer_stream, ready,
                 "geometry measure context/device mismatch");
        stats->runtime_baseline = c->residency();
        Operands operands(c, stats);
        auto *normalized = static_cast<Geometry *>(resource);
        if (in.measure != CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE)
            operands.use(normalized, in.selected);
        auto source = source_of(*normalized, operands);
        source.selected = in.selected;
        uint64_t scratch_bytes = 0;
        launched(cugeo_geometry_cuda_cpp_measure_scratch(source, in.measure, &scratch_bytes, c->stream),
                 "geometry measure scratch query failed");
        Buffer scratch(c, scratch_bytes);
        {
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_measure_rows(source, in.measure, in.flags, in.values, in.valid,
                                            scratch.address, c->stream, &stats->kernel_launches),
                     "geometry measure launch failed");
            drain.retire();
        }
        stats->output_count = rows;
        stats->scratch_bytes = pin_bytes({&scratch});
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&scratch});
        stats->observed_peak = c->observed_residency();
    });
}

cugeo_geometry_cuda_status geometry_derive_device(void* context, void* resource,
                                    const cugeo_geometry_cuda_cuda_geometry_derive_desc* request, void** out,
                                    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        const auto& input = *static_cast<Geometry*>(resource);
        const auto& in = *request;
        require(in.operation >= CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID &&
                    in.operation <= CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "unknown geometry derivation");
        const bool buffer = in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER;
        if (buffer) {
            require(in.quadrant_segments >= 1 && in.quadrant_segments <= 65536,
                    CUGEO_GEOMETRY_CUDA_UNSUPPORTED, "buffer quadrant segments must be in [1, 65536]");
        } else {
            require(in.distance == 0.0 && in.quadrant_segments == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                    "distance and quadrant segments are buffer parameters");
        }
        assurance(input.identity);
        assurance(in.identity);
        require(input.identity.srid == in.identity.srid && input.identity.srid_mode == in.identity.srid_mode, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH,
                "a derived geometry keeps its input's SRID");
        const bool unary_union = in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION;
        require(!unary_union || in.identity.assurance != CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID ||
                    input.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a VALID unary union output needs a VALID input");
        require(in.operation != CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND ||
                    in.identity.assurance != CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "an Intersects operand is no VALID geometry");
        const auto rows = input.rows;
        require(rows < CUGEO_GEOMETRY_CUDA_CPP_GATHER_SCAN_COUNT_LIMIT, CUGEO_GEOMETRY_CUDA_CAPACITY,
                "geometry derivation row count exceeds the scan domain");
        require(in.selected_bytes == (in.selected != nullptr ? rows : 0), CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "geometry derivation selection span/extent mismatch");
        if (in.selected != nullptr) device_span(c, in.selected, in.selected_bytes);
        ProducerEvent ready;
        wait_for(c, in.cuda_context, in.device_ordinal, in.producer_stream, ready,
                 "geometry derivation context/device mismatch");
        stats->runtime_baseline = c->residency();
        AllocationPlan plan(c, stats);
        if (in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND) {
            auto geometry = derive_intersects_operand(
                c, input, in.selected, in.flags, in.identity, stats);
            { Drain labels{c};enqueue_labels(c,input,*geometry,stats);labels.retire(); }
            stats->output_count = rows;
            stats->retained_bytes =
                pin_bytes({geometry->buffer.get(), geometry->source_families.get(),geometry->label_storage.get()});
            stats->context_owned_device_bytes = c->owned;
            stats->observed_peak = c->observed_residency();
            *out = geometry.release();
            return;
        }
        const bool hull = in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL;
        std::optional<TemporaryScope> temporaries;
        if (hull) temporaries.emplace(c);
        Operands operands(c, stats);
        auto *normalized = static_cast<Geometry *>(resource);
        const bool boundary_points = in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BOUNDARY &&
            input.wkb && !input.import_failure &&
            !(input.wkb->summary.families() & ~uint32_t(CUGEO_GEOMETRY_CUDA_FAMILY_POINT));
        if (!boundary_points) operands.use(normalized, in.selected);
        auto source = source_of(*normalized, operands);
        if (boundary_points) {
            // Verified Point roots need only row metadata; publication validates
            // selected dimensions without decoding or copying coordinates.
            source.region = 0;
            source.points = operands.states(&input);
            source.points.dimensions = input.wkb->view.dimensions;
        }
        source.selected = in.selected;
        if (hull) {
            auto geometry = derive_convex_hull(c, source, input.empty_parts != 0, in,
                                               *temporaries, operands.buffer(0), stats);
            if (input.identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) {
                // The labels outlive the call, so they are no temporary pin.
                temporaries.reset();
                { Drain labels{c};enqueue_labels(c,input,*geometry,stats);labels.retire(); }
                stats->retained_bytes =
                    pin_bytes({geometry->buffer.get(), geometry->label_storage.get()});
                // The labels may take a slot on the operand's page, which
                // then outlives the operand's release.
                stats->context_owned_device_bytes =
                    c->owned - reclaimable_bytes({operands.buffer(0)});
                stats->observed_peak = c->observed_residency();
            }
            *out = geometry.release();
            return;
        }
        if (buffer || unary_union || in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BOUNDARY) {
            auto geometry = buffer ? derive_buffer(c, source, in, stats)
                : unary_union ? derive_unary_union(c, source, in.identity, stats)
                              : derive_boundary(c, source, in.identity, stats);
            { Drain labels{c};enqueue_labels(c,input,*geometry,stats);labels.retire(); }
            stats->output_count = rows;
            stats->retained_bytes = add(geometry->buffer->bytes,geometry->label_storage ? geometry->label_storage->bytes : 0);
            stats->context_owned_device_bytes = c->owned;
            stats->observed_peak = c->observed_residency();
            *out = geometry.release();
            return;
        }
        const bool region = in.operation == CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE;

        // Scratch: [control | counts rows+1 | boxes 4 per row | scan temp].
        uint64_t scan_bytes = 0;
        if (region) {
            launched(cugeo_geometry_cuda_cpp_envelope_scan_scratch(rows, &scan_bytes, c->stream),
                     "geometry derivation scan query failed");
        }
        Layout scratch_layout;
        const auto control_offset = scratch_layout.slot(sizeof(cugeo_geometry_cuda_cpp_function_control));
        const auto counts_offset =
            region ? scratch_layout.slot(mul(add(rows, 1), sizeof(cugeo_geometry_cuda_cpp_gather_counts))) : 0;
        const auto boxes_offset = region ? scratch_layout.slot(mul(rows, 32)) : 0;
        const auto scan_offset = scratch_layout.slot(scan_bytes);
        Buffer scratch(c, scratch_layout.bytes);
        auto* control = at<cugeo_geometry_cuda_cpp_function_control>(scratch, control_offset);
        auto* counts = region ? at<cugeo_geometry_cuda_cpp_gather_counts>(scratch, counts_offset) : nullptr;
        auto* boxes = region ? at<double>(scratch, boxes_offset) : nullptr;

        auto geometry = std::make_unique<Geometry>();
        geometry->kind = region ? CUGEO_GEOMETRY_CUDA_REGION : CUGEO_GEOMETRY_CUDA_POINT;
        geometry->allocation_evidence = c->owned_evidence();
        geometry->rows = rows;
        geometry->identity = in.identity;
        struct {
            cugeo_geometry_cuda_cpp_gather_counts totals;
        } totals{};
        cugeo_geometry_cuda_cpp_function_control evidence{};
        {
            Drain drain{c};
            launched(cugeo_geometry_cuda_cpp_function_control_init(control, c->stream, &stats->kernel_launches),
                     "geometry derivation control launch failed");
            if (!region) {
                Layout layout;
                const auto co = layout.slot(mul(rows, 32)), st = layout.slot(rows),
                           di = layout.slot(rows);
                geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
                auto& output = *geometry->buffer;
                launched(cugeo_geometry_cuda_cpp_centroid_rows(source, in.flags, at<double>(output, co),
                                                 at<uint8_t>(output, st), at<uint8_t>(output, di),
                                                 control, c->stream, &stats->kernel_launches),
                         "centroid launch failed");
                download(c, &evidence, control, sizeof(evidence));
                drain.retire();
                stats->d2h_bytes = add(stats->d2h_bytes, sizeof(evidence));
                stats->scalar_reads = add(stats->scalar_reads, 1);
                geometry->vertices = rows;
                geometry->family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
                geometry->points = {at<double>(output, co), at<uint8_t>(output, st),
                                    at<uint8_t>(output, di), rows, identity(in.identity)};
            } else {
                launched(cugeo_geometry_cuda_cpp_envelope_counts(source, input.empty_parts != 0, counts, boxes,
                                                   control, c->stream, &stats->kernel_launches),
                         "geometry derivation count launch failed");
                launched(cugeo_geometry_cuda_cpp_envelope_scan(counts, rows, at<uint8_t>(scratch, scan_offset),
                                                 scan_bytes, c->stream,
                                                 &stats->primitive_calls),
                         "geometry derivation scan failed");
                download(c, &totals, counts + rows, sizeof(totals));
                download(c, &evidence, control, sizeof(evidence));
                synchronize(c);
                stats->d2h_bytes = add(stats->d2h_bytes, sizeof(totals) + sizeof(evidence));
                stats->scalar_reads = add(stats->scalar_reads, 2);
                if (evidence.nonfinite_row != UINT64_MAX) {
                    char message[160]{};
                    std::snprintf(message, sizeof(message),
                                  "envelope of row %llu: a Point with NaN or infinite X or Y",
                                  static_cast<unsigned long long>(evidence.nonfinite_row));
                    throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED, message);
                }
                const auto& sum = totals.totals;
                Layout layout;
                const auto co = layout.slot(mul(sum.vertices, 32)), ost = layout.slot(rows),
                           odi = layout.slot(rows), ofa = layout.slot(rows),
                           rp = layout.slot(mul(add(rows, 1), 8)),
                           pr = layout.slot(mul(add(sum.parts, 1), 8)),
                           rc = layout.slot(mul(add(sum.rings, 1), 8));
                geometry->buffer = std::make_unique<Buffer>(c, layout.bytes);
                auto& output = *geometry->buffer;
                launched(cugeo_geometry_cuda_cpp_envelope_fill(
                             source, counts, boxes,
                             {at<uint8_t>(output, ost), at<uint8_t>(output, ofa),
                              at<uint8_t>(output, odi)},
                             at<uint64_t>(output, rp), at<uint64_t>(output, pr),
                             at<uint64_t>(output, rc), at<double>(output, co), c->stream,
                             &stats->kernel_launches),
                         "geometry derivation fill launch failed");
                geometry->parts = sum.parts;
                geometry->rings = sum.rings;
                geometry->vertices = sum.vertices;
                geometry->family_mask = evidence.family_mask;
                geometry->zones = {at<double>(output, co), at<uint64_t>(output, rp),
                                   at<uint64_t>(output, pr), at<uint64_t>(output, rc),
                                   at<uint8_t>(output, ost), at<uint8_t>(output, ofa),
                                   at<uint8_t>(output, odi), nullptr, nullptr, rows,
                                   sum.parts, sum.rings, sum.vertices, identity(in.identity)};
            }
            enqueue_labels(c,input,*geometry,stats);
            drain.retire();
        }
        geometry->axes_mask = evidence.axes_mask;
        geometry->present_family_mask = evidence.present_families;
        geometry->present_axes_mask = evidence.present_axes;
        geometry->present_point_axes_mask = evidence.present_point_axes;
        geometry->empty_parts = evidence.empty_parts;
        stats->output_count = rows;
        stats->retained_bytes = add(geometry->buffer->bytes,geometry->label_storage ? geometry->label_storage->bytes : 0);
        stats->scratch_bytes = pin_bytes({&scratch});
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&scratch});
        stats->observed_peak = c->observed_residency();
        *out = geometry.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
