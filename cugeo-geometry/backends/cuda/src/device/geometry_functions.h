// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

// Owns: the device passes of cugeo_geometry_cuda_geometry_measure_device and
// cugeo_geometry_cuda_geometry_derive_device (per-row measures, centroids and envelopes;
// buffers are geometry_buffer.h and region_union.h, convex hulls
// geometry_hull.h).
// Does not own: descriptor, identity or span validation, allocation sizing
// or publication (providers/geometry_functions.cpp), or the per-row area and
// bounds (geometry/region_row_measure.cuh).

#include "geometry_gather.h"

#include <stdint.h>

// One input geometry as the passes read it: `region` selects `zones`, else
// `points`.
// A row whose `selected` byte is zero reads as NULL (no selection: NULL).
struct cugeo_geometry_cuda_cpp_function_source {
    cugeo_geometry_cuda_rt_points points;
    cugeo_geometry_cuda_rt_zones zones;
    uint32_t region;
    uint32_t reserved;
    uint64_t rows;
    const uint8_t* selected;
};

// Written by the passes, read back once: the families and dimensions of
// every output row (a NULL row counts as the EMPTY row it would derive), the
// ringless parts of an envelope or hull output, the lowest NONEMPTY Point
// row with NaN or infinite X or Y the envelope count read, and the lowest row
// a derivation refuses (both UINT64_MAX when none).
// family_mask and axes_mask cover every output row; present_families and
// present_axes the rows that are not NULL, present_point_axes those of them
// that are Points.
struct cugeo_geometry_cuda_cpp_function_control {
    uint32_t family_mask, axes_mask;
    uint32_t present_families, present_axes;
    uint32_t present_point_axes, reserved;
    uint64_t empty_parts;
    uint64_t nonfinite_row;
    uint64_t refused_row;
};

extern "C" int cugeo_geometry_cuda_cpp_function_control_init(cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                               uint64_t* launches);

// The device scratch bytes cugeo_geometry_cuda_cpp_measure_rows needs: a scan over the
// rows and an area per ring of the storage for CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA
// of a region source, none otherwise.
extern "C" int cugeo_geometry_cuda_cpp_measure_scratch(cugeo_geometry_cuda_cpp_function_source source, uint32_t measure,
                                         uint64_t* bytes, void* stream);

// `measure` is a CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_*; `flags` are the measure flags the
// provider validated; values/valid have source.rows entries; scratch holds
// cugeo_geometry_cuda_cpp_measure_scratch's bytes (null when 0).
extern "C" int cugeo_geometry_cuda_cpp_measure_rows(cugeo_geometry_cuda_cpp_function_source source, uint32_t measure,
                                      uint32_t flags, void* values, uint8_t* valid, void* scratch,
                                      void* stream,
                                      uint64_t* launches);

// Point output (source.rows rows): coordinates (4 slots), states, dimensions;
// `flags` the descriptor's validated derive flags.
extern "C" int cugeo_geometry_cuda_cpp_centroid_rows(cugeo_geometry_cuda_cpp_function_source source, uint32_t flags,
                                       double* coordinates, uint8_t* states, uint8_t* dimensions,
                                       cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                       uint64_t* launches);

// Envelopes, pass one: counts[0..rows] (counts[rows] zero) for the scan;
// boxes (4 doubles per row) receive each nonempty row's XY box. `members`
// (the input's empty_parts is nonzero) keeps an EMPTY row's ringless parts
// and adds them to control->empty_parts; otherwise an EMPTY row holds no
// part.
extern "C" int cugeo_geometry_cuda_cpp_envelope_counts(cugeo_geometry_cuda_cpp_function_source source, bool members,
                                         cugeo_geometry_cuda_cpp_gather_counts* counts, double* boxes,
                                         cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                         uint64_t* launches);

// Exclusive scan of rows + 1 counts in place.
extern "C" int cugeo_geometry_cuda_cpp_envelope_scan_scratch(uint64_t rows, uint64_t* bytes, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_envelope_scan(cugeo_geometry_cuda_cpp_gather_counts* counts, uint64_t rows,
                                       void* scratch, uint64_t scratch_bytes, void* stream,
                                       uint64_t* primitive_calls);

// Pass two (after the scan): row bytes, offsets and coordinates; an EMPTY
// row's counted parts are written ringless.
extern "C" int cugeo_geometry_cuda_cpp_envelope_fill(cugeo_geometry_cuda_cpp_function_source source,
                                       const cugeo_geometry_cuda_cpp_gather_counts* bases, const double* boxes,
                                       cugeo_geometry_cuda_cpp_gather_rows rows, uint64_t* row_parts,
                                       uint64_t* part_rings, uint64_t* ring_coordinates,
                                       double* coordinates, void* stream, uint64_t* launches);
