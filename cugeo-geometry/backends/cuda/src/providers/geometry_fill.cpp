// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the cuda_cpp provider side of cugeo_geometry_cuda_geometry_fill_device (shape
// validation, the owned allocation, the caller's fill, GPU validation and
// publication).
// Does not own: the public boundary (api/geometry_fill.cpp) or the device
// validator (validation.cu).
#include "cuda_cpp_internal.hpp"
#include "../geometry/region_layout.h"

#include <cuda.h>

#include <cstddef>
#include <type_traits>

extern "C" int cugeo_geometry_cuda_cpp_validate_geometry_device(const cugeo_geometry_cuda_geometry_desc*, uint32_t, uint32_t,
                                                  void*, int*, uint64_t*, uint32_t*, uint64_t*);

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

// The validator's verdict, empty-part count and present-row families and
// dimensions, read back in one download of the bytes it writes (through
// present; the tail padding is never written).
struct Validation {
    uint64_t empty_parts;
    int invalid;
    uint32_t present[3];
};
constexpr auto kValidationBytes = offsetof(Validation, present) + 3 * sizeof(uint32_t);
constexpr uint32_t kAxes = CUGEO_GEOMETRY_CUDA_AXES_MASK_XY | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZ | CUGEO_GEOMETRY_CUDA_AXES_MASK_XYM |
                           CUGEO_GEOMETRY_CUDA_AXES_MASK_XYZM;

struct ProducerEvent {
    CUevent value = nullptr;
    ProducerEvent() { driver(cuEventCreate(&value, CU_EVENT_DISABLE_TIMING)); }
    ~ProducerEvent() {
        if (value) cuEventDestroy(value);
    }
};

}  // namespace

cugeo_geometry_cuda_status geometry_fill(void* context, const cugeo_geometry_cuda_cuda_geometry_desc* shape,
                           cugeo_geometry_cuda_geometry_fill_fn fill, void* fill_state, void** out,
                           cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* d) noexcept {
    return guarded(d, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        const auto& in = shape->geometry;
        const bool wkb = in.kind == CUGEO_GEOMETRY_CUDA_WKB;
        require(shape->device_ordinal == c->options.device_ordinal &&
                    shape->cuda_context == c->context,
                CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "geometry fill context/device mismatch");
        stream_owner(c, shape->producer_stream);
        require(!in.coordinates && !in.states && !in.dimensions && !in.families && !in.row_parts &&
                    !in.part_rings && !in.ring_coordinates && !in.wkb_offsets && !in.wkb_payload &&
                    !in.wkb_nan_points && !in.row_srid,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "geometry fill shape carries span pointers");
        require(in.kind == CUGEO_GEOMETRY_CUDA_POINT
                    ? shape->family_mask == CUGEO_GEOMETRY_CUDA_FAMILY_POINT
                    : (shape->family_mask & ~(wkb ? 127u : cugeo_geometry_cuda::geometry::fill_families)) == 0,
                CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "geometry fill family_mask outside its kind's families");
        require((shape->axes_mask & ~kAxes) == 0, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "geometry fill axes_mask outside the dimensions");
        if (wkb) {
            require(!in.coordinate_stride_bytes && !in.coordinates_bytes && !in.row_parts_bytes &&
                        !in.part_rings_bytes && !in.ring_coordinates_bytes &&
                        in.wkb_offsets_bytes == mul(add(in.rows, 1), 8) && in.states_bytes == in.rows &&
                        in.dimensions_bytes == in.rows && in.families_bytes == in.rows &&
                        in.wkb_nan_points_bytes % 8 == 0,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "WKB fill named span extents differ");
            require(in.wkb_payload_bytes <= uint64_t(INT64_MAX), CUGEO_GEOMETRY_CUDA_CAPACITY,
                    "WKB fill payload exceeds Int64");
        }

        AllocationPlan plan(c, stats);
        Layout layout;
        const auto co = layout.slot(in.coordinates_bytes), st = layout.slot(in.states_bytes),
                   di = layout.slot(in.dimensions_bytes), fa = layout.slot(in.families_bytes),
                   rp = layout.slot(in.row_parts_bytes), pr = layout.slot(in.part_rings_bytes),
                   rc = layout.slot(in.ring_coordinates_bytes), wo = layout.slot(in.wkb_offsets_bytes),
                   wp = layout.slot(in.wkb_payload_bytes), wn = layout.slot(in.wkb_nan_points_bytes),
                   labels = layout.slot(in.row_srid_bytes);
        auto g = std::make_unique<Geometry>();
        g->buffer = std::make_unique<Buffer>(c, layout.bytes);
        auto& b = *g->buffer;
        auto storage = *shape;
        auto& s = storage.geometry;
        auto place = [&](auto*& pointer, uint64_t bytes, uint64_t offset) {
            using T = std::remove_const_t<std::remove_pointer_t<std::remove_reference_t<decltype(pointer)>>>;
            pointer = bytes ? at<T>(b, offset) : nullptr;
        };
        place(s.coordinates, in.coordinates_bytes, co);
        place(s.states, in.states_bytes, st);
        place(s.dimensions, in.dimensions_bytes, di);
        place(s.families, in.families_bytes, fa);
        place(s.row_parts, in.row_parts_bytes, rp);
        place(s.part_rings, in.part_rings_bytes, pr);
        place(s.ring_coordinates, in.ring_coordinates_bytes, rc);
        place(s.wkb_offsets, in.wkb_offsets_bytes, wo);
        place(s.wkb_payload, in.wkb_payload_bytes, wp);
        place(s.wkb_nan_points, in.wkb_nan_points_bytes, wn);
        place(s.row_srid, in.row_srid_bytes, labels);
        metadata(s);

        // A host allocator allocates the storage in stream order on the
        // context's stream; the fill writes it on the producer's stream.
        ProducerEvent allocated;
        driver(cuEventRecord(allocated.value, static_cast<CUstream>(c->stream)));
        driver(cuStreamWaitEvent(shape->producer_stream, allocated.value, 0));
        const auto filled = fill(fill_state, &storage);
        ProducerEvent ready;
        driver(cuEventRecord(ready.value, shape->producer_stream));
        // An abandoning fill may have enqueued writes: they must land before
        // the storage is released.
        if (filled != 0) driver(cuEventSynchronize(ready.value));
        require(filled == 0, CUGEO_GEOMETRY_CUDA_CANCELLED, "geometry fill abandoned");
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        if (wkb) {
            cugeo_geometry_cuda_cpp_wkb_view view{in.rows,
                                          s.wkb_offsets,
                                          s.wkb_offsets_bytes,
                                          s.wkb_payload,
                                          s.wkb_payload_bytes,
                                          s.states,
                                          s.states_bytes,
                                          s.dimensions,
                                          s.dimensions_bytes,
                                          s.families,
                                          s.families_bytes,
                                          s.wkb_nan_points,
                                          s.wkb_nan_points_bytes};
            view.row_srid = s.row_srid;
            view.explicit_srid = (in.flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_STORAGE_EXPLICIT_SRID) != 0;
            const auto summary = validate_wkb(c, b, view, in.identity.srid, stats);
            require(summary.parts == in.parts && summary.rings == in.rings &&
                        summary.vertices == in.vertices && summary.families() == shape->family_mask &&
                        summary.axes_mask == shape->axes_mask,
                    CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "filled WKB inventory or root masks differ from shape");
            auto result = std::make_unique<Geometry>(std::move(g->buffer), view, summary, in.identity);
            stats->retained_bytes = result->buffer->bytes;
            stats->context_owned_device_bytes = c->owned;
            stats->output_count = in.rows;
            *out = result.release();
            return;
        }
        Buffer error(c, sizeof(Validation));
        Drain drain{c};
        stats->scratch_bytes = error.bytes;
        auto* device = static_cast<Validation*>(error.address);
        launched(cugeo_geometry_cuda_cpp_validate_geometry_device(&s, shape->family_mask, shape->axes_mask,
                                                    c->stream, &device->invalid,
                                                    &device->empty_parts, device->present,
                                                    &stats->kernel_launches),
                 "device geometry validator launch failed");
        Validation validation{};
        download(c, &validation, error.address, kValidationBytes);
        drain.retire();
        stats->d2h_bytes = kValidationBytes;
        stats->scalar_reads = 2;
        require(!validation.invalid, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
                "invalid filled geometry offsets, state, ring encoding, finite XY, or a row "
                "family or dimension outside the shape's evidence");

        g->kind = in.kind;
        g->family_mask = shape->family_mask;
        g->axes_mask = shape->axes_mask;
        g->present_family_mask = validation.present[0];
        g->present_axes_mask = validation.present[1];
        g->present_point_axes_mask = validation.present[2];
        g->empty_parts = validation.empty_parts;
        g->allocation_evidence = c->owned_evidence();
        g->rows = in.rows;
        g->parts = in.parts;
        g->rings = in.rings;
        g->vertices = in.vertices;
        g->identity = in.identity;
        if (in.kind == CUGEO_GEOMETRY_CUDA_POINT) {
            g->points = {s.coordinates, s.states, s.dimensions, in.rows, identity(in.identity)};
            g->points.row_srid = s.row_srid;
        } else {
            g->zones = {s.coordinates, s.row_parts,  s.part_rings, s.ring_coordinates,
                        s.states,      s.families,   s.dimensions, nullptr,
                        nullptr,       in.rows,      in.parts,     in.rings,
                        in.vertices,   identity(in.identity)};
            g->zones.row_srid = s.row_srid;
        }
        stats->context_owned_device_bytes = c->owned - reclaimable_bytes({&error});
        *out = g.release();
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
