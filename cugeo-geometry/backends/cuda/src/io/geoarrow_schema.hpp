// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Host recognition of one GeoArrow field (ArrowSchema + ArrowArray) into the
// private import plan consumed by io/geoarrow_import.cu. Throws Reject; never
// dereferences device memory.
#include "cugeo/geometry/cuda/api.h"
#include "cugeo/geometry/cuda/arrow_c_device.h"
#include "geoarrow_import.h"

namespace cugeo_geometry_cuda::geoarrow {
struct Reject { cugeo_geometry_cuda_status status; const char* message; };

// Device spans the plan reads, to be admitted by the provider before launch.
struct Spans {
    struct Span { const void* pointer; uint64_t bytes; };
    Span items[32]; unsigned count=0;
    // Admits elements*element_bytes bytes at pointer. Only a zero element
    // count may omit the pointer; the byte count is overflow-checked.
    void add(const void* pointer,uint64_t elements,uint64_t element_bytes,uint64_t alignment);
};

// Nested validity bitmaps whose producer reported null_count == -1
// (unknown). The provider proves them all-valid on the device before reading.
struct UnknownValidity {
    struct Bitmap { const uint8_t* bits; uint64_t bit_offset,length; };
    Bitmap items[8]; unsigned count=0;
};

struct Recognized {
    cugeo_geometry_cuda_cpp_geoarrow_column column{};
    bool wkb=false;
    uint32_t wkb_width=0;          /* 4 binary, 8 large_binary */
    const void* wkb_offsets=nullptr; /* rows+1 offsets, adjusted for array.offset */
    const uint8_t* wkb_payload=nullptr;
    Spans spans;
    UnknownValidity unknown_validity;
    // A row may be present: some row, and the row validity's null count is
    // below the rows or unknown (-1).
    bool present=false;
};

Recognized recognize(const ArrowSchema& schema,const ArrowArray& array);
}
