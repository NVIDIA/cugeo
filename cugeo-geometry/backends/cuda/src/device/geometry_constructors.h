// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cugeo/geometry/cuda/cuda_interop.h"
#include "../io/wkb_states.h"

// Present rows, NONEMPTY NaN-XY Points among them, and whether a U8
// validity or demand byte exceeds 1.
struct cugeo_geometry_cuda_cpp_constructor_facts { uint64_t present, nan_points; uint32_t invalid, reserved; };
extern "C" int cugeo_geometry_cuda_cpp_constructor_count(cugeo_geometry_cuda_cuda_geometry_construct_desc,
    cugeo_geometry_cuda_cpp_constructor_facts*, void* stream);
// Packed layout: writes offsets[0..rows] as the exclusive sum of record bytes
// over present rows. Null scratch queries *bytes only.
extern "C" int cugeo_geometry_cuda_cpp_constructor_offsets(cugeo_geometry_cuda_cuda_geometry_construct_desc, uint64_t record,
    int64_t* offsets, void* scratch, uint64_t* bytes, void* stream);
// Writes row facts and present records. Fixed (packed == 0): offsets are
// i*record and a NULL row's slot holds zeros. Packed: reads the offsets the
// presence scan wrote; a NULL row has no bytes.
extern "C" int cugeo_geometry_cuda_cpp_constructor_write(cugeo_geometry_cuda_cuda_geometry_construct_desc,
    cugeo_geometry_cuda_cpp_wkb_view, uint64_t record, int packed, void* stream);
// Selects the sorted header offsets of NONEMPTY NaN-XY Points into claims and
// their count into *selected; offsets is null for the fixed layout. Null
// scratch queries *bytes only.
extern "C" int cugeo_geometry_cuda_cpp_constructor_claims(cugeo_geometry_cuda_cuda_geometry_construct_desc, uint64_t record,
    const int64_t* offsets, uint64_t* claims, uint64_t* selected, void* scratch, uint64_t* bytes, void* stream);
