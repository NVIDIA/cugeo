// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../geometry/geometry_column.h"
#include "../io/wkb_states.h"
#include "segments/workspace.h"

namespace cugeo_geometry_cuda::boundary {
struct Source {
    geometry::GeometryColumn column;
    const uint8_t* selected;
    uint64_t rows;
    bool point;
};
struct Counts { uint64_t bytes, rings, vertices; };
struct Control {
    uint64_t unsupported, capacity;
    cugeo_geometry_cuda_cpp_wkb_summary summary;
};
// Selected XY Point/polygonal rows, counted for exact WKB extents. NULL and
// suppressed rows count nothing. The final counts entry is zero before scan;
// control names the lowest unsupported/capacity row, UINT64_MAX when absent.
// Its summary describes the exact produced WKB, with payload_bytes/vertices
// supplied by the scanned totals. Count/scan share one sizing/control download.
int count(Source, Counts*, Control*, segments::Workspace&);
int scan(Counts*, uint64_t rows, segments::Workspace&);
// The scanned counts and validated source remain alive through stream completion.
// Output owns offsets, XY states/families, headers and copied coordinate bits.
// Vertex grids cover the vertex count up to the device grid limit.
int write(Source, const Counts*, Counts totals, cugeo_geometry_cuda_cpp_wkb_view,
          uint64_t* ring_bytes, segments::Workspace&);
// Publish normalized POINT EMPTY/NULL rows and initialize unused coordinates.
// One pass and one UInt64 verdict; no per-row counts or prefix scan.
// Pass all three output pointers null to validate without publishing.
// Selected present rows must be XY, EMPTY included. The verdict word's low
// 63 bits receive the lowest failing demand row (all ones when none) and its
// kAbsent bit clears when a selected row is present; NULL/suppressed
// dimensions are unread. Rows stay below kAbsent - 1 (Int64 offsets).
constexpr uint64_t kAbsent=uint64_t(1)<<63;
int points(Source, double*, uint8_t* states, uint8_t* dimensions, uint64_t* unsupported, segments::Workspace&);
}
