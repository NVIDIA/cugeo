// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// ST_MakeValid linework repair emits ISO WKB. Valid rows are unchanged;
// a mixed-dimension difference yields NULL.

#include "../geometry/geometry_column.h"
#include "region_union.h"

#include <memory>
#include <stdint.h>

namespace cugeo_geometry_cuda::make_valid {

using region_union::Workspace;

// Output row i is the result for column row rows[i] (row i when rows is
// null; CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW gives a NULL row). A row with selected[i] == 0
// (when selected is not null) is NULL and its geometry is not read. Device
// pointers, read during admit, Run::execute and Run::write.
struct Request {
    geometry::GeometryColumn column;
    const uint64_t* rows = nullptr;
    const uint8_t* selected = nullptr;
    uint64_t count = 0;
    // Candidate segment pairs a tree pass tests at once (17 bytes a pair).
    uint64_t chunk_pairs = uint64_t(1) << 24;
};

// Why an output row has no result. kRowRange is a descriptor error; kPoints
// a resource limit; the others missing capabilities.
enum Refusal : uint32_t {
    kNoRefusal = 0,
    kRowRange = 1,
    kFamily = 2,      // a non-NULL row that is not a Polygon or MultiPolygon
    kDimension = 3,   // a non-NULL row with Z or M
    kRing = 4,        // a ring with no point, or not closed
    kCoordinate = 5,  // a coordinate that is not finite, or (nonzero) of magnitude
                      // outside [2^-300, 2^300], where the exact predicates decline
    kNoding = 6,      // floating-point noding fails validation; requires snapping
    kPoints = 7,      // the demanded rows' rings exceed 2^31 - 1 points, as read
                      // or once noded (the segment index's 31-bit positions)
};

// The input's facts per column row, as the input stores them (a region or
// Point layout, or WKB storage): its state (CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY or
// CUGEO_GEOMETRY_CUDA_NONEMPTY), WKB family and CUGEO_GEOMETRY_CUDA_* dimensions. families is null for
// a Point layout, whose rows are all Points. Device spans of `rows` bytes.
struct Facts {
    uint64_t rows = 0;
    const uint8_t* states = nullptr;
    const uint8_t* families = nullptr;
    const uint8_t* dimensions = nullptr;
};

// A run's result, once execute() returns 0.
struct Outcome {
    uint64_t refused_row = UINT64_MAX;
    uint32_t refusal = kNoRefusal;
    uint32_t family_mask = 0;   // CUGEO_GEOMETRY_CUDA_FAMILY_* bits of the non-NULL rows
    uint64_t payload_bytes = 0;  // the WKB rows' bytes
    uint64_t subjects = 0;      // rows read: demanded, non-NULL and nonempty
    uint64_t repaired = 0;      // of those, rows the validity check rejects
    uint64_t iterations = 0;    // area-building rounds of the longest repair
    uint64_t edges = 0;         // noded edges of the rows read
};

// The output column: count rows, Int64 offsets (count + 1), payload,
// and per row its state (CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY or CUGEO_GEOMETRY_CUDA_NONEMPTY), WKB
// family (0 for NULL) and dimensions (CUGEO_GEOMETRY_CUDA_XY). Device spans.
struct WkbOutput {
    int64_t* offsets;
    uint8_t* payload;
    uint8_t* states;
    uint8_t* families;
    uint8_t* dimensions;
};

// Admits a request against its input before any row is read: a row id
// outside the input is kRowRange, demanded or not; a demanded non-NULL row
// that is not a Polygon or MultiPolygon is kFamily, and one that is not XY
// kDimension. outcome names the lowest refused output row (kNoRefusal when
// none is). One read of the stream's result. Returns a cudaError_t.
int admit(const Request& request, const Facts& input, Workspace& workspace, Outcome& outcome);

// One MakeValid of a request admit() accepted, on the workspace's stream,
// with request.column the input's demanded rows in region layout. execute()
// runs every pass up to the output's size, stopping at the first pass that
// refuses a row (outcome names the lowest row it refuses); write() fills an
// output of that size. The run holds its scratch until it is destroyed.
// Both return a cudaError_t.
class Run {
  public:
    Run(const Request& request, Workspace& workspace);
    ~Run();
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;
    int execute();
    const Outcome& outcome() const;
    int write(const WkbOutput& out);

  private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace cugeo_geometry_cuda::make_valid
