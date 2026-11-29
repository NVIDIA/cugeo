// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

// Owns: the region-layout view of a Point-layout geometry, so that one
// prepared region index (and every region operation over it) takes Point
// columns: row r holds one part of one single-vertex ring (region family 1,
// a Point row of a mixed column) when NONEMPTY and nothing otherwise; the
// vertices are the NONEMPTY rows' coordinates in row order. States and
// dimensions are the Point geometry's own.
// Does not own: index preparation (providers/cuda_cpp.cpp,
// providers/selected_index.cpp), which copies the view into the index.


#include <cstddef>
#include <cstdint>

// Scratch bytes of cugeo_geometry_cuda_cpp_point_regions over `rows` Points.
extern "C" int cugeo_geometry_cuda_cpp_point_regions_scratch(uint64_t rows, size_t* bytes);
// Writes row_parts[0..rows] (the exclusive count of NONEMPTY rows before each
// row; row_parts[rows] is their total n), sequence[0..rows] = 0..rows (the
// part_rings and ring_coordinates of the view, n + 1 entries each), families
// (1 per row), the n vertices (four binary64 slots each) of `points` and
// *nonfinite_row: the first NONEMPTY row, among those `selected` marks
// nonzero (every row when `selected` is null), with NaN or infinite X or Y,
// whose region row the region validation rejects; UINT64_MAX when none.
extern "C" int cugeo_geometry_cuda_cpp_point_regions(const cugeo_geometry_cuda_rt_points* points, uint64_t* row_parts,
                                       uint64_t* sequence, uint8_t* families,
                                       double* coordinates, const uint8_t* selected,
                                       uint64_t* nonfinite_row, void* scratch, size_t scratch_bytes,
                                       void* stream);
