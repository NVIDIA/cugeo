// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

// Owns: the bridge from the private query descriptor (cugeo_geometry_cuda_rt_zones) to the
// column views: column_of() and region_view(), the geometry of a descriptor,
// and ZonesView, a RegionView that also keeps the descriptor's row keys
// (ids, id_valid) and identity, for the prepared index and the keyed pair
// cursors that read them.
// Does not own: the views themselves (geometry_column.h, region_view.cuh)
// or descriptor validation (providers, preparation). The engine layers and
// the operations never include this header.

#include "geometry_column.h"
#include "region_view.cuh"

namespace cugeo_geometry_cuda::geometry {

inline GeometryColumn column_of(const cugeo_geometry_cuda_rt_zones& z) {
    return {z.coordinates, z.row_parts, z.part_rings, z.ring_coordinates, z.states,
            z.families,    z.dimensions, z.rows,     z.parts,            z.rings,
            z.vertices,    z.operand_rows, z.source_families, z.row_srid};
}

inline RegionView region_view(const cugeo_geometry_cuda_rt_zones& z) { return RegionView(column_of(z)); }

struct ZonesView : RegionView {
    const int64_t* ids = nullptr;
    const uint8_t* id_valid = nullptr;
    cugeo_geometry_cuda_rt_identity identity{};
    ZonesView() = default;
    explicit ZonesView(const cugeo_geometry_cuda_rt_zones& z)
        : RegionView(column_of(z)), ids(z.ids), id_valid(z.id_valid), identity(z.identity) {}
    // The descriptor again (four-slot views only: cugeo_geometry_cuda_rt_zones has no stride).
    cugeo_geometry_cuda_rt_zones zones() const {
        return {coordinates, row_parts, part_rings, ring_coordinates, states, families, dimensions,
                ids,         id_valid,  rows,       parts,            rings,  vertices,  identity, operand_rows,
                source_families, row_srid};
    }
};

}  // namespace cugeo_geometry_cuda::geometry
