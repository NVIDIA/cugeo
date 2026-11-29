// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuda_cpp_internal.hpp"

namespace cugeo_geometry_cuda::cuda_cpp {
// Materializes one validated private WKB handle into the existing normalized
// operand layout. The whole-handle root-family mask selects Point or Region;
// required selects the layout only when no root is present, and region_layout
// selects Region for any mask and keeps every row. selected is an optional
// rows-byte mask. Compact output has physical rows; mapping retains sorted
// original IDs for the source-domain view. Undemanded source rows read as NULL.
// Input/selection borrows last through this blocking call, which waits on
// producer. Output owns independent context-accounted storage and preserves
// identity/assurance. One D2H packet per batch returns complete facts/failures
// (and Region sizes). Certified XY Point rows decode with no scan; their
// packet is only a demand mask's count, which decides compaction.
// Copy completion remains checked. The caller serializes/binds c and keeps its context alive
// through output destruction. Demanded collections raise CUGEO_GEOMETRY_CUDA_UNSUPPORTED;
// descriptor, capacity and device failures retain their existing classes.
// Normalization work leaves stats->output_count unchanged.
// Whether a private WKB handle holds only XY Point records (NULL rows
// included) and lays out as Point for `required`: its rows decode without a
// scan and cannot fail.
bool certified_points(const Geometry& g,cugeo_geometry_cuda_geometry_kind required);
// The device bytes an OperandWorkspace holds for a WKB Point window of
// `rows`: the demand keys and their sort scratch, the conversion scratch and
// the decoded Points with their row map.
uint64_t point_window_bytes(Context* c,uint64_t rows,bool labels);
std::unique_ptr<Geometry> wkb_operand(Context* c,const Geometry& input,
    const uint8_t* selected,CUstream producer,cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_cpp_wkb_operand_domain domain = {},geometry::OperandRows* mapping = nullptr,
    const Buffer* demand = nullptr,const Buffer* staged = nullptr,
    cugeo_geometry_cuda_geometry_kind required = CUGEO_GEOMETRY_CUDA_POINT, OperandWorkspace* workspace = nullptr,
    bool region_layout = false);
}
