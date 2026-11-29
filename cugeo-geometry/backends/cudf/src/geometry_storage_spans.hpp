// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/geometry/cuda/api.h>

#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf::detail {

inline constexpr std::size_t kGeometryStorageSpans = 11;

// Calls visit(index, pointer, bytes) for coordinates, states, dimensions,
// families, row_parts, part_rings, ring_coordinates, wkb_offsets,
// wkb_payload, wkb_nan_points and row_srid (indexes 0..kGeometryStorageSpans - 1),
// with `pointer` a reference to the span's pointer field, so the visitor may
// replace it.
template <class Visit>
void each_geometry_span(cugeo_geometry_cuda_geometry_desc& g, Visit&& visit) {
  visit(std::size_t{0}, reinterpret_cast<void const*&>(g.coordinates), g.coordinates_bytes);
  visit(std::size_t{1}, reinterpret_cast<void const*&>(g.states), g.states_bytes);
  visit(std::size_t{2}, reinterpret_cast<void const*&>(g.dimensions), g.dimensions_bytes);
  visit(std::size_t{3}, reinterpret_cast<void const*&>(g.families), g.families_bytes);
  visit(std::size_t{4}, reinterpret_cast<void const*&>(g.row_parts), g.row_parts_bytes);
  visit(std::size_t{5}, reinterpret_cast<void const*&>(g.part_rings), g.part_rings_bytes);
  visit(std::size_t{6}, reinterpret_cast<void const*&>(g.ring_coordinates),
        g.ring_coordinates_bytes);
  visit(std::size_t{7}, reinterpret_cast<void const*&>(g.wkb_offsets), g.wkb_offsets_bytes);
  visit(std::size_t{8}, reinterpret_cast<void const*&>(g.wkb_payload), g.wkb_payload_bytes);
  visit(std::size_t{9}, reinterpret_cast<void const*&>(g.wkb_nan_points),
        g.wkb_nan_points_bytes);
  visit(std::size_t{10}, reinterpret_cast<void const*&>(g.row_srid), g.row_srid_bytes);
}

}  // namespace cugeo::geometry::cudf::detail
