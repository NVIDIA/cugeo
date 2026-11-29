// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the device count of a region layout's ringless parts
// (geometry::ringless_part), which the decoders publish as
// cugeo_geometry_cuda_geometry_info.empty_parts; producers that validate, gather, copy or
// select rows count them in passes of their own.
// Does not own: the ringless-part test (geometry/region_layout.h), the
// readback of the count or its publication (providers).

#include <stdint.h>

// Enqueues on `stream` the number of ringless parts among parts [0, n) of
// `part_rings` (n + 1 offsets, device memory) into `*count`, a device word:
// one memset, then, when parts != 0, one launch added to *launches. n is
// `parts`, or the device word *bound when it is smaller (bound may be null;
// part_rings then holds at least parts + 1 offsets of which n + 1 are
// written). The launch's block size comes from an occupancy query and its
// grid from the SM count. The caller reads *count back after the stream
// passes it. Returns a cudaError_t value.
extern "C" int cugeo_geometry_cuda_cpp_count_empty_parts(const uint64_t* part_rings, uint64_t parts,
                                           const uint64_t* bound, uint64_t* count, void* stream,
                                           uint64_t* launches);

// cudaSuccess when the counting kernel loads and uses no local memory.
extern "C" int cugeo_geometry_cuda_cpp_empty_parts_ready();
