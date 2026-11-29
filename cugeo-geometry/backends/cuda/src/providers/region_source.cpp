// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the region view an operation reads from a geometry: a region
// geometry's own arrays, or the family-1 view of a Point geometry
// (device/point_regions.h) in a buffer the caller holds while it reads the
// view.
// Does not own: the operations (index preparation in cuda_cpp.cpp and
// selected_index.cpp, geometry_overlay.cpp, geometry_make_valid.cpp).
#include "cuda_cpp_internal.hpp"

#include "../device/point_regions.h"

namespace cugeo_geometry_cuda::cuda_cpp {

RegionSource region_source(Context* c, Geometry* g, cugeo_geometry_cuda_stats* stats, const uint8_t* selected) {
    RegionSource out;
    if (g->kind != CUGEO_GEOMETRY_CUDA_POINT) {
        out.zones = g->zones;
        return out;
    }
    const auto rows = g->points.rows;
    size_t scratch = 0;
    launched(cugeo_geometry_cuda_cpp_point_regions_scratch(rows, &scratch), "Point region view scratch sizing failed");
    Layout layout;
    // row_parts[rows + 1] holds the first non-finite row, so one read takes
    // it with the NONEMPTY count.
    const auto parts_at = layout.slot(mul(add(rows, 2), 8));
    const auto sequence_at = layout.slot(mul(add(rows, 1), 8));
    const auto families_at = layout.slot(rows);
    const auto coordinates_at = layout.slot(mul(rows, 32));
    const auto scratch_at = layout.slot(scratch);
    out.owner = std::make_unique<Buffer>(c, layout.bytes);
    auto& b = *out.owner;
    auto* row_parts = at<uint64_t>(b, parts_at);
    auto* sequence = at<uint64_t>(b, sequence_at);
    auto* families = at<uint8_t>(b, families_at);
    auto* coordinates = at<double>(b, coordinates_at);
    launched(cugeo_geometry_cuda_cpp_point_regions(&g->points, row_parts, sequence, families, coordinates,
                                      selected, row_parts + rows + 1, at<uint8_t>(b, scratch_at),
                                      scratch, c->stream),
             "Point region view submission failed");
    if (stats) ++stats->kernel_launches;
    uint64_t read[2]{};
    download(c, read, row_parts + rows, sizeof(read));
    synchronize(c);
    if (stats) {
        stats->d2h_bytes = add(stats->d2h_bytes, sizeof(read));
        ++stats->scalar_reads;
    }
    const auto nonempty = read[0];
    if (read[1] != UINT64_MAX)
        throw Failure(CUGEO_GEOMETRY_CUDA_UNSUPPORTED,
                      ("Point row " + std::to_string(read[1]) +
                       " has NaN or infinite X or Y; region rows take finite Points only")
                          .c_str());
    out.zones = {coordinates,         row_parts, sequence, sequence, g->points.states,
                 families,            g->points.dimensions, nullptr, nullptr, rows,
                 nonempty,            nonempty,  nonempty, g->points.identity};
    out.zones.row_srid = g->points.row_srid;
    return out;
}

}  // namespace cugeo_geometry_cuda::cuda_cpp
