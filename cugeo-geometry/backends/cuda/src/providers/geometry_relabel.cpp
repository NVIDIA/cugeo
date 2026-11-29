// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the cuda_cpp provider side of cugeo_geometry_cuda_geometry_relabel_device and of
// cugeo_geometry_cuda_geometry_to_geography_device: span, stream and identity validation,
// copying or sharing immutable storage, the Geography XY normalization of a
// copy, and publication under an independent identity with the input's
// evidence.
// Does not own: the public boundaries (api/geometry_relabel.cpp,
// api/geometry_geography.cpp) or the normalization kernels
// (device/geography_cast.cu, io/wkb_geography.cu).
#include "cuda_cpp_internal.hpp"
#include "../device/geography_cast.h"
#include "../io/wkb_geography.h"

#include <vector>

namespace cugeo_geometry_cuda::cuda_cpp {
namespace {

// A nonempty span moves to the same offset of the copy; an empty span owns no bytes.
template <class T>
T* rebased(T* pointer, uint64_t bytes, const Buffer& from, const Buffer& to) {
    if (!pointer || !bytes) return nullptr;
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    const auto base = reinterpret_cast<uintptr_t>(from.address);
    require(from.address && address >= base && bytes <= from.logical_bytes &&
                address - base <= from.logical_bytes - bytes,
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "geometry storage span outside its allocation");
    return reinterpret_cast<T*>(static_cast<uint8_t*>(to.address) + (address - base));
}

// One storage span: its bytes at the same offset of the input and the copy.
struct Span {
    const void* from;
    void* to;
    uint64_t bytes;
};

// The copy of every row of `input` under `in`'s identity, published in *out.
// With `geography` its XY is normalized (cugeo_geometry_cuda_geometry_to_geography_device):
// the assurance is the caller's declaration, and the input's row ids and
// source family codes are not carried. The input's storage was validated
// when it was published, so the copy keeps its evidence and is not validated
// again; nothing is read back.
void copy(Context* c, Geometry& input, const cugeo_geometry_cuda_cuda_geometry_relabel_desc& in,
          bool geography, void** out, cugeo_geometry_cuda_stats* stats) {
    require(!input.import_failure, CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
            "a geometry relabel reads completed device storage");
    assurance(input.identity);
    assurance(in.identity);
    require(in.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM,CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR,
            "a relabel assigns one uniform label");
    require(geography || in.identity.assurance != CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID ||
                input.identity.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID,
            CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "a VALID relabel output needs a VALID input");
    require(in.device_ordinal == c->options.device_ordinal && in.cuda_context == c->context,
            CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "geometry relabel context/device mismatch");
    stream_owner(c, in.producer_stream);
    require(input.buffer || (!input.points.coordinates && !input.zones.row_parts),
            CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "geometry storage invariant");
    stats->runtime_baseline = c->residency();
    AllocationPlan plan(c, stats);
    auto geometry = std::make_unique<Geometry>();
    geometry->storage = input.storage;
    geometry->kind = input.kind;
    geometry->allocation_evidence = c->owned_evidence();
    geometry->family_mask = input.family_mask;
    geometry->axes_mask = input.axes_mask;
    geometry->present_family_mask = input.present_family_mask;
    geometry->present_axes_mask = input.present_axes_mask;
    geometry->present_point_axes_mask = input.present_point_axes_mask;
    geometry->rows = input.rows;
    geometry->parts = input.parts;
    geometry->rings = input.rings;
    geometry->vertices = input.vertices;
    geometry->empty_parts = input.empty_parts;
    geometry->identity = in.identity;
    geometry->points = input.points;
    geometry->zones = input.zones;
    geometry->points.identity = identity(in.identity);
    geometry->zones.identity = identity(in.identity);
    geometry->points.row_srid=nullptr;
    geometry->zones.row_srid=nullptr;
    if (in.flags & CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE) {
        geometry->allocation_evidence = input.allocation_evidence;
        geometry->buffer = input.buffer;
        geometry->source_families = input.source_families;
        if (input.wkb) {
            geometry->wkb = std::make_unique<Geometry::Wkb>(*input.wkb);
            geometry->wkb->view.row_srid = nullptr;
            geometry->wkb->view.explicit_srid = true;
        }
        Event ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(static_cast<CUstream>(c->stream), ready.value, 0));
        stats->retained_bytes = pin_bytes({geometry->buffer.get(), geometry->source_families.get()});
        stats->output_count = input.rows;
        stats->context_owned_device_bytes = c->owned;
        *out = geometry.release();
        return;
    }
    if (input.buffer) {
        const auto& from = *input.buffer;
        geometry->buffer = std::make_unique<Buffer>(c, from.logical_bytes);
        const auto& to = *geometry->buffer;
        if (input.wkb) {
            geometry->wkb = std::make_unique<Geometry::Wkb>(*input.wkb);
            auto& v = geometry->wkb->view;
            v.row_srid=nullptr;
            v.offsets = rebased(v.offsets, v.offsets_bytes, from, to);
            v.payload = rebased(v.payload, v.payload_bytes, from, to);
            v.states = rebased(v.states, v.states_bytes, from, to);
            v.dimensions = rebased(v.dimensions, v.dimensions_bytes, from, to);
            v.families = rebased(v.families, v.families_bytes, from, to);
            v.nan_points = rebased(v.nan_points, v.nan_points_bytes, from, to);
        }
        auto& p = geometry->points;
        p.coordinates = rebased(p.coordinates, mul(input.vertices, 32), from, to);
        p.states = rebased(p.states, input.rows, from, to);
        p.dimensions = rebased(p.dimensions, input.rows, from, to);
        auto& z = geometry->zones;
        z.coordinates = rebased(z.coordinates, mul(input.vertices, 32), from, to);
        z.row_parts = rebased(z.row_parts, mul(add(input.rows, 1), 8), from, to);
        z.part_rings = rebased(z.part_rings, mul(add(input.parts, 1), 8), from, to);
        z.ring_coordinates = rebased(z.ring_coordinates, mul(add(input.rings, 1), 8), from, to);
        z.states = rebased(z.states, input.rows, from, to);
        z.families = rebased(z.families, input.rows, from, to);
        z.dimensions = rebased(z.dimensions, input.rows, from, to);
        z.ids = geography ? nullptr : rebased(z.ids, mul(input.rows, 8), from, to);
        z.id_valid = geography ? nullptr : rebased(z.id_valid, input.rows, from, to);
        if (geography)
            z.source_families = nullptr;
        else if (!input.source_families)
            z.source_families = rebased(z.source_families, input.rows, from, to);
    }
    // Only the spans are copied: the allocation's alignment gaps were
    // never written.
    std::vector<Span> spans;
    auto span = [&](const void* from_span, const void* to_span, uint64_t bytes) {
        if (!from_span || !bytes) return;
        require(input.buffer != nullptr, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, "geometry storage invariant");
        const auto offset = uint64_t(static_cast<const uint8_t*>(from_span) -
                                     static_cast<const uint8_t*>(input.buffer->address));
        require(add(offset, bytes) <= input.buffer->logical_bytes, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR,
                "geometry storage span outside its allocation");
        spans.push_back({from_span, const_cast<void*>(to_span), bytes});
    };
    const auto rows = input.rows;
    if (input.wkb) {
        const auto &from = input.wkb->view, &to = geometry->wkb->view;
        span(from.offsets, to.offsets, from.offsets_bytes);
        span(from.payload, to.payload, from.payload_bytes);
        span(from.states, to.states, from.states_bytes);
        span(from.dimensions, to.dimensions, from.dimensions_bytes);
        span(from.families, to.families, from.families_bytes);
        span(from.nan_points, to.nan_points, from.nan_points_bytes);
    } else if (input.kind == CUGEO_GEOMETRY_CUDA_POINT) {
        // The Geography kernel writes every coordinate.
        const auto &from = input.points, &to = geometry->points;
        if (!geography) span(from.coordinates, to.coordinates, mul(input.vertices, 32));
        span(from.states, to.states, rows);
        span(from.dimensions, to.dimensions, rows);
    } else {
        const auto &from = input.zones, &to = geometry->zones;
        if (!geography) span(from.coordinates, to.coordinates, mul(input.vertices, 32));
        span(from.states, to.states, rows);
        span(from.dimensions, to.dimensions, rows);
        span(from.families, to.families, rows);
        span(from.row_parts, to.row_parts, mul(add(rows, 1), 8));
        span(from.part_rings, to.part_rings, mul(add(input.parts, 1), 8));
        span(from.ring_coordinates, to.ring_coordinates, mul(add(input.rings, 1), 8));
        if (!geography) {
            span(from.ids, to.ids, mul(rows, 8));
            span(from.id_valid, to.id_valid, rows);
            if (!input.source_families) span(from.source_families, to.source_families, rows);
        }
    }
    uint64_t copied = 0;
    for (const auto& each : spans) copied = add(copied, each.bytes);
    if (input.source_families && !geography) {
        geometry->source_families = std::make_unique<Buffer>(c, rows);
        auto* codes = at<uint8_t>(*geometry->source_families, 0);
        if (geometry->storage == Geometry::Storage::Normalized)
            geometry->zones.source_families = codes;
        spans.push_back({input.source_family_codes(), codes, rows});
        copied = add(copied, rows);
    }
    auto* stream = static_cast<CUstream>(c->stream);
    {
        Event ready;
        driver(cuEventRecord(ready.value, in.producer_stream));
        driver(cuStreamWaitEvent(stream, ready.value, 0));
    }
    Drain drain{c};
    for (const auto& each : spans)
        driver(cuMemcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(each.to),
                                 reinterpret_cast<CUdeviceptr>(each.from), each.bytes, stream));
    if (geography && geometry->wkb) {
        launched(cugeo_geometry_cuda_cpp_wkb_geography_transform(input.wkb->view, geometry->wkb->view, c->stream,
                                                   &stats->kernel_launches),
                 "WKB Geography normalization launch failed");
    } else if (geography) {
        cugeo_geometry_cuda_geometry_desc from = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
        storage_desc(&input, from);
        auto* coordinates = const_cast<double*>(input.kind == CUGEO_GEOMETRY_CUDA_POINT ? geometry->points.coordinates
                                                                          : geometry->zones.coordinates);
        launched(cugeo_geometry_cuda_geography_cast_coordinates(from, coordinates, c->stream, &stats->kernel_launches),
                 "Geography normalization launch failed");
    }
    if (geometry->wkb)
        launched(cugeo_geometry_cuda_cpp_wkb_relabel_srid(geometry->wkb->view, in.identity.srid,
                                            c->stream, &stats->kernel_launches),
                 "WKB relabel SRID launch failed");
    {
        Event done;
        driver(cuEventRecord(done.value, stream));
        driver(cuStreamWaitEvent(in.producer_stream, done.value, 0));
    }
    drain.deferred();
    stats->d2d_bytes = copied;
    stats->output_count = input.rows;
    stats->retained_bytes = pin_bytes({geometry->buffer.get(), geometry->source_families.get()});
    stats->context_owned_device_bytes = c->owned;
    stats->observed_peak = c->observed_residency();
    *out = geometry.release();
}

}  // namespace

cugeo_geometry_cuda_status geometry_relabel_device(void* context, void* resource,
                                     const cugeo_geometry_cuda_cuda_geometry_relabel_desc* request,
                                     void** out, cugeo_geometry_cuda_stats* stats,
                                     cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        copy(c, *static_cast<Geometry*>(resource), *request, false, out, stats);
    });
}

cugeo_geometry_cuda_status geometry_to_geography_device(void* context, void* resource,
                                          const cugeo_geometry_cuda_cuda_geometry_relabel_desc* request,
                                          void** out, cugeo_geometry_cuda_stats* stats,
                                          cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return guarded(diagnostic, [&] {
        auto* c = static_cast<Context*>(context);
        Scope scope(c);
        copy(c, *static_cast<Geometry*>(resource), *request, true, out, stats);
    });
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
