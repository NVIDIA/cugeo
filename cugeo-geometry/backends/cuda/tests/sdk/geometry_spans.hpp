// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// The spans of a cugeo_geometry_cuda_geometry_desc, for the SDK tests that borrow, compare
// and fill geometry storage: a walk over them in descriptor order, the
// evidence an upload of a descriptor's rows reports, the shape
// cugeo_geometry_cuda_geometry_fill_device takes, and a fill that copies a source
// descriptor's spans, host or device (unified addressing), on the fill's
// producer stream. A pageable synchronous copy may return before its DMA
// lands, so every copy is ordered on that stream. C++17.
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cugeo::geometry::cuda::sdk_test {

// Calls visit(pointer, bytes, name) for every span of `g`, in descriptor order;
// visit may rewrite the pointer.
template <class Visit>
void each_span(cugeo_geometry_cuda_geometry_desc& g, Visit&& visit) {
    visit(reinterpret_cast<const void *&>(g.coordinates), g.coordinates_bytes, "coordinates");
    visit(reinterpret_cast<const void *&>(g.states), g.states_bytes, "states");
    visit(reinterpret_cast<const void *&>(g.dimensions), g.dimensions_bytes, "dimensions");
    visit(reinterpret_cast<const void *&>(g.families), g.families_bytes, "families");
    visit(reinterpret_cast<const void *&>(g.row_parts), g.row_parts_bytes, "row_parts");
    visit(reinterpret_cast<const void *&>(g.part_rings), g.part_rings_bytes, "part_rings");
    visit(reinterpret_cast<const void *&>(g.ring_coordinates), g.ring_coordinates_bytes, "ring_coordinates");
    visit(reinterpret_cast<const void *&>(g.wkb_offsets), g.wkb_offsets_bytes, "wkb_offsets");
    visit(reinterpret_cast<const void *&>(g.wkb_payload), g.wkb_payload_bytes, "wkb_payload");
    visit(reinterpret_cast<const void *&>(g.wkb_nan_points), g.wkb_nan_points_bytes, "wkb_nan_points");
    visit(reinterpret_cast<const void *&>(g.row_srid), g.row_srid_bytes, "row_srid");
}

// A geometry's family and axes evidence (cugeo_geometry_cuda_geometry_info).
struct Evidence {
    std::uint32_t family_mask = 0, axes_mask = 0;
};

// A copy of `bytes` bytes at `data`, host or device, read on `stream`. The
// unified copy infers the source's memory type; a pointer query would raise a
// CUDA API error on pageable host memory, which memcheck reports.
inline std::vector<std::uint8_t> span_bytes(const std::uint8_t* data, std::uint64_t bytes,
                                            CUstream stream) {
    std::vector<std::uint8_t> host(bytes);
    if (bytes == 0) return host;
    if (cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(host.data()),
                      reinterpret_cast<CUdeviceptr>(data), bytes, stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(stream) != CUDA_SUCCESS)
        throw std::runtime_error("read of a geometry span failed");
    return host;
}

// The evidence of `source`'s rows as cugeo_geometry_cuda_geometry_upload derives it: Point
// for CUGEO_GEOMETRY_CUDA_POINT, otherwise the union of every row's family bit, and the
// union of every row's dimension bit, NULL rows included. A code outside the
// masks maps to bit 31, which no fill admits.
inline Evidence row_evidence(const cugeo_geometry_cuda_geometry_desc& source, CUstream stream) {
    auto bit = [](std::uint32_t shift) { return shift < 31 ? 1u << shift : 1u << 31; };
    Evidence evidence;
    for (auto dimension : span_bytes(source.dimensions, source.dimensions_bytes, stream))
        evidence.axes_mask |= bit(dimension);
    if (source.kind == CUGEO_GEOMETRY_CUDA_POINT) {
        evidence.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
        return evidence;
    }
    for (auto family : span_bytes(source.families, source.families_bytes, stream))
        if (family != 0 || source.kind != CUGEO_GEOMETRY_CUDA_WKB)
            evidence.family_mask |= family == 0 ? bit(31) : bit(family - 1u);
    return evidence;
}

// The fill shape of `source`: its kind, extents, span lengths and identity,
// every span pointer null, carrying `evidence`, on `context`, `stream` and
// `ordinal`.
inline cugeo_geometry_cuda_cuda_geometry_desc fill_shape(cugeo_geometry_cuda_geometry_desc source, Evidence evidence,
                                           CUcontext context, CUstream stream,
                                           int32_t ordinal) {
    cugeo_geometry_cuda_cuda_geometry_desc shape{};
    shape.struct_size = sizeof(shape);

    shape.geometry = source;
    each_span(shape.geometry, [](const void *&pointer, std::uint64_t, const char *) { pointer = nullptr; });
    shape.family_mask = evidence.family_mask;
    shape.axes_mask = evidence.axes_mask;
    shape.cuda_context = context;
    shape.producer_stream = stream;
    shape.device_ordinal = ordinal;
    return shape;
}

// Enqueues the copy of each span of `source` into the same span of
// `storage` on its producer stream. False when a span's length differs or a
// copy fails to enqueue; spans after that are not copied.
inline bool copy_spans(cugeo_geometry_cuda_geometry_desc source, const cugeo_geometry_cuda_cuda_geometry_desc& storage) {
    std::vector<std::pair<const void*, std::uint64_t>> sources;
    each_span(source, [&](const void *&pointer, std::uint64_t bytes, const char *) {
        sources.emplace_back(pointer, bytes);
    });
    auto target = storage.geometry;
    std::size_t span = 0;
    bool ok = true;
    each_span(target, [&](const void *&pointer, std::uint64_t bytes, const char *) {
        const auto& [data, size] = sources[span++];
        ok = ok && size == bytes;
        if (ok && bytes)
            ok = cuMemcpyAsync(reinterpret_cast<CUdeviceptr>(pointer),
                               reinterpret_cast<CUdeviceptr>(data), bytes,
                               storage.producer_stream) == CUDA_SUCCESS;
    });
    return ok;
}

// A cugeo_geometry_cuda_geometry_fill_fn whose state is the source cugeo_geometry_cuda_geometry_desc:
// copy_spans, 0 on success and 99 otherwise.
inline int fill_from_spans(void* state, const cugeo_geometry_cuda_cuda_geometry_desc* storage) {
    return copy_spans(*static_cast<const cugeo_geometry_cuda_geometry_desc*>(state), *storage) ? 0 : 99;
}

}  // namespace cugeo::geometry::cuda::sdk_test
