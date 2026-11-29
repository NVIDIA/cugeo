// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "../geometry/zones_view.h"

#include <cstdint>

enum cugeo_geometry_cuda_selected_region_error : uint32_t {
    CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OK = 0,
    CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_MASK = 1,
    CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_SOURCE_ROW = 2,
    CUGEO_GEOMETRY_CUDA_SELECTED_REGION_UNSTABLE_LINEAGE = 3,
    CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_TOPOLOGY = 4,
    CUGEO_GEOMETRY_CUDA_SELECTED_REGION_OVERFLOW = 5,
    CUGEO_GEOMETRY_CUDA_SELECTED_REGION_BAD_OUTPUT = 6,
};

struct cugeo_geometry_cuda_selected_region_shape {
    uint64_t rows;
    uint64_t parts;
    uint64_t rings;
    uint64_t vertices;
    uint64_t error_row;
    uint32_t error;
    uint16_t family_mask;
    uint16_t axes_mask;
    uint32_t reserved;
};

struct cugeo_geometry_cuda_selected_region_telemetry {
    uint64_t input_rows;
    uint64_t selected_rows;
    uint64_t selected_parts;
    uint64_t selected_rings;
    uint64_t selected_vertices;
    uint64_t selection_items;
    uint64_t topology_items;
    uint64_t copied_vertices;
    uint64_t primitive_calls;
    uint64_t kernel_launches;
    uint64_t scalar_reads;
    uint64_t d2h_bytes;  // bytes the call's reads copied to the host
};

struct cugeo_geometry_cuda_selected_region_output {
    cugeo_geometry_cuda::geometry::ZonesView regions;
    uint64_t* source_rows;
    uint64_t empty_parts;  // written by materialize: regions' ringless parts
};

// Two-phase provider-private compaction. Analyze reads one aligned relation row
// per lane, validates its source lineage and selected topology, and returns
// only a fixed-size shape packet. Materialize requires exact output extents and
// keeps selected rows in input order; its one read also returns the selected
// rows' ringless parts as output->empty_parts. Both calls submit to the supplied stream;
// the analyze call completes the stream to make the shape packet authoritative.
extern "C" int cugeo_geometry_cuda_cpp_selected_region_ready();
extern "C" int cugeo_geometry_cuda_cpp_selected_region_analyze_scratch(
    uint64_t input_rows, uint64_t* bytes, void* stream);
extern "C" int cugeo_geometry_cuda_cpp_selected_region_analyze(
    const cugeo_geometry_cuda::geometry::ZonesView* source,
    const uint64_t* source_rows,
    const uint8_t* selection_mask,
    uint64_t input_rows,
    void* scratch,
    uint64_t scratch_bytes,
    cugeo_geometry_cuda_selected_region_shape* shape,
    cugeo_geometry_cuda_selected_region_telemetry* telemetry,
    void* stream);

extern "C" int cugeo_geometry_cuda_cpp_selected_region_materialize_scratch(
    uint64_t input_rows,
    const cugeo_geometry_cuda_selected_region_shape* shape,
    uint64_t* bytes,
    void* stream);
extern "C" int cugeo_geometry_cuda_cpp_selected_region_materialize(
    const cugeo_geometry_cuda::geometry::ZonesView* source,
    const uint64_t* source_rows,
    const uint8_t* selection_mask,
    const int64_t* group_keys,
    const uint8_t* group_validity,
    uint64_t input_rows,
    const cugeo_geometry_cuda_selected_region_shape* shape,
    cugeo_geometry_cuda_selected_region_output* output,
    void* scratch,
    uint64_t scratch_bytes,
    cugeo_geometry_cuda_selected_region_telemetry* telemetry,
    void* stream);
