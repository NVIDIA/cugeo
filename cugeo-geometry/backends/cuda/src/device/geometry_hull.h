// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

// Owns: the device passes of the CONVEX_HULL derivation of
// cugeo_geometry_cuda_geometry_derive_device: each row's hull candidates and their order,
// each row's hull in PostGIS's vertex order by the parallel or the
// sequential strategy, and the output rows.
// Does not own: validation, allocation or publication
// (providers/geometry_hull.cpp), the output count scan
// (cugeo_geometry_cuda_cpp_envelope_scan) or building a hull (segments/convex_hulls.h,
// geometry/monotone_hull.cuh).

#include "geometry_functions.h"
#include "segments/convex_hulls.h"

#include <stdint.h>

// Pass one, one warp per row: candidates[row] is the number of the row's
// hull candidates (every vertex of a nonempty row, only the shell of a
// Polygon row; one for a nonempty Point-layout row) and candidates[rows]
// zero; *longest the most candidates of a row. The lowest nonempty row with
// a Z ordinate goes to control->refused_row, and the lowest nonempty
// Point-layout row with NaN or infinite X or Y to control->nonfinite_row.
extern "C" int cugeo_geometry_cuda_cpp_hull_candidate_counts(cugeo_geometry_cuda_cpp_function_source source,
                                               uint64_t* candidates, uint64_t* longest,
                                               cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                               uint64_t* launches);

// Scratch of the candidate order over `total` candidates in `rows` segments
// (offsets: rows + 1 scanned counts). Returns a cudaError_t.
extern "C" int cugeo_geometry_cuda_cpp_hull_order_scratch(uint64_t total, uint64_t rows,
                                            const uint64_t* offsets, uint64_t* bytes);

// Pass two: writes each row's candidates (vertex indices; the row index of
// a Point-layout row) in input order into values[0], then orders each row's
// candidates by X, then Y, then vertex index (two stable segmented sorts;
// keys[0] and keys[1] are their key ping-pong, values[1] the value
// ping-pong). *ordered receives the buffer holding the order. total > 0.
extern "C" int cugeo_geometry_cuda_cpp_hull_order(cugeo_geometry_cuda_cpp_function_source source, const uint64_t* offsets,
                                    uint64_t total, uint64_t* values[2], uint64_t* keys[2],
                                    void* scratch, uint64_t scratch_bytes, uint64_t** ordered,
                                    void* stream, uint64_t* launches, uint64_t* primitive_calls);

// Pass three: the exact convex hull of each nonempty row in PostGIS's vertex
// order, into ring[offsets[row] + row ...] as ordered positions: one vertex
// (a Point), two (a LineString, in vertex order) or a closed clockwise ring
// (a Polygon); hulls[row] its counts. `keys` (2 * total words, the dead key
// ping-pong) is work space. With `chunk` nonzero the parallel strategy
// writes the candidates' X and Y there and runs segments::convex_hulls with
// `hull_scratch` for `chunk` and `longest`; with chunk zero the sequential
// strategy, one thread per row, keeps its chains there and the hull scratch
// is not read. With total zero every row is EMPTY or NULL and only counts
// and control are written. counts[0..rows] (counts[rows] zero) for the
// output scan; `members` (the input's empty_parts is nonzero) keeps an
// EMPTY row's ringless parts and adds them to control->empty_parts.
extern "C" int cugeo_geometry_cuda_cpp_hull_rows(cugeo_geometry_cuda_cpp_function_source source, bool members,
                                   const uint64_t* offsets, uint64_t total, uint64_t longest,
                                   uint64_t chunk, const uint64_t* ordered, uint64_t* keys,
                                   uint64_t* ring, cugeo_geometry_cuda::segments::HullCounts* hulls,
                                   void* hull_scratch, uint64_t hull_scratch_bytes,
                                   cugeo_geometry_cuda_cpp_gather_counts* counts,
                                   cugeo_geometry_cuda_cpp_function_control* control, void* stream,
                                   uint64_t* launches, uint64_t* primitive_calls);

// Pass four (after the scan of counts): row bytes and offsets; then, one
// thread per output vertex (`vertices` in all), the coordinates of each
// ring position's candidate; an EMPTY row's counted parts are written
// ringless.
extern "C" int cugeo_geometry_cuda_cpp_hull_fill(cugeo_geometry_cuda_cpp_function_source source, const uint64_t* offsets,
                                   const uint64_t* ordered, const uint64_t* ring,
                                   const cugeo_geometry_cuda_cpp_gather_counts* bases, uint64_t vertices,
                                   cugeo_geometry_cuda_cpp_gather_rows rows, uint64_t* row_parts,
                                   uint64_t* part_rings, uint64_t* ring_coordinates,
                                   double* coordinates, void* stream, uint64_t* launches);
