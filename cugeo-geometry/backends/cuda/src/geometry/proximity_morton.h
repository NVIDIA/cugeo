// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "morton_code.h"

#include <cstdint>

namespace cugeo_geometry_cuda::proximity_morton {

constexpr uint64_t minimum_index_rows = 128;

#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDA_PROXIMITY_MORTON_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDA_PROXIMITY_MORTON_HD
#endif

// Optional immutable overlay on the canonical prepared region index.  Rows
// remain physical prepared rows; the overlay changes candidate enumeration,
// never exact distance or topology evaluation.
//
// Size classes. A row is a candidate only if its box center lies in the
// Point's window widened by the radius and by the largest box half-extents,
// so one widening for the whole relation lets a few very large rows (for
// example counties among neighborhoods) widen every Point's window and its
// Morton span over thousands of small rows. Each row is therefore assigned a
// class from its largest half-extent relative to the overlay extent (class c
// holds half-extents in (S / 2^(c+1), S / 2^c], S the larger overlay side;
// the last class also takes smaller and zero extents), keys order rows by
// (class, Morton code of the center), and each class keeps its own largest
// half-extents. A Point scans one Morton range per nonempty class, widened
// only by that class's extents. The assignment only groups rows: any class
// holds the same guarantee because its extents are maxima over its rows.
constexpr uint32_t size_classes = 48;
constexpr uint32_t class_shift = 58;  // 6 class bits over 29-bit axes

struct ClassExtent {
    double left;
    double right;
    double lower;
    double upper;
};

struct Header {
    struct {
        float xmin;
        float ymin;
        float xmax;
        float ymax;
    } extent;
    uint32_t valid;
    uint32_t reserved;
    uint64_t nonempty_rows;
    // UINT32_MAX over each extent side, rounded down (x, y) and up (x, y),
    // for the division-free window quantization of proximity_morton.cuh.
    double window_scale[4];
    ClassExtent classes[size_classes];
    // Sorted positions: class c occupies [begin[c], begin[c + 1]); rows
    // without a key (NULL, EMPTY or outside the domain) follow the last.
    uint64_t begin[size_classes + 1];
};

// Key of a row center in class c from 32-bit quantized axes (29 bits kept,
// so a cell of the key is eight cells of the quantization; both the row
// keys and the window bounds drop the same bits, which keeps every center
// inside its window's key interval).
CUGEO_GEOMETRY_CUDA_PROXIMITY_MORTON_HD constexpr uint64_t class_key(uint32_t size_class,
                                                       uint32_t qx,
                                                       uint32_t qy) {
    return (uint64_t(size_class) << class_shift) |
           geometry::morton_code::encode(qx >> 3, qy >> 3);
}

// The Morton bits of a key below its class bits.
constexpr uint64_t code_mask = (uint64_t(1) << class_shift) - 1;
constexpr uint64_t x_plane = UINT64_C(0x5555555555555555) & code_mask;
constexpr uint64_t y_plane = UINT64_C(0xaaaaaaaaaaaaaaaa) & code_mask;

// Whether the Morton code `code` lies in the axis-aligned rectangle whose
// corner codes are `low` and `high`. Bit interleaving is monotone on each
// bit plane, so each axis compares as the masked integer.
CUGEO_GEOMETRY_CUDA_PROXIMITY_MORTON_HD constexpr bool code_in_box(uint64_t code,
                                                     uint64_t low,
                                                     uint64_t high) {
    return (code & x_plane) >= (low & x_plane) &&
           (code & x_plane) <= (high & x_plane) &&
           (code & y_plane) >= (low & y_plane) &&
           (code & y_plane) <= (high & y_plane);
}

// BIGMIN (Tropf and Herzog, 1981): the least Morton code greater than
// `code` inside the rectangle with corner codes `low` <= `high`, for a
// `code` in [low, high] that lies outside the rectangle; UINT64_MAX when
// there is none. Codes are code_mask bits. Bits above the highest bit in
// which the corners differ are shared by every code of the interval.
CUGEO_GEOMETRY_CUDA_PROXIMITY_MORTON_HD constexpr uint64_t bigmin(uint64_t code,
                                                    uint64_t low,
                                                    uint64_t high) {
    uint64_t result = UINT64_MAX;
    const uint64_t differ = low ^ high;
    if (!differ) return result;
    int bit = 63;
    while (!((differ >> bit) & 1)) --bit;
    for (; bit >= 0; --bit) {
        const uint64_t mask = uint64_t(1) << bit;
        // Lower bits of the same axis as `bit`.
        const uint64_t same =
            ((bit & 1) ? UINT64_C(0xaaaaaaaaaaaaaaaa)
                       : UINT64_C(0x5555555555555555)) &
            (mask - 1);
        const unsigned case_bits = unsigned((code >> bit) & 1) << 2 |
                                   unsigned((low >> bit) & 1) << 1 |
                                   unsigned((high >> bit) & 1);
        switch (case_bits) {
            case 0b001:
                // The upper half of this axis starts the next candidate
                // run; continue in the lower half.
                result = (low | mask) & ~same;
                high = (high & ~mask) | same;
                break;
            case 0b011:
                return low;
            case 0b100:
                return result;
            case 0b101:
                low = (low | mask) & ~same;
                break;
            case 0b000:
            case 0b111:
                break;
            default:
                // low > high on this axis: not a rectangle.
                return result;
        }
    }
    return result;
}

// Class of a row whose largest half-extent is `half`, S the larger overlay
// side (both finite). Deterministic but not exact: correctness never
// depends on which class a row lands in.
CUGEO_GEOMETRY_CUDA_PROXIMITY_MORTON_HD inline uint32_t size_class(double half,
                                                     double side) {
    if (!(half > 0.) || !(side > 0.)) return size_classes - 1;
    if (!(half < side)) return 0;
    uint32_t level = 0;
    double bound = side;
    while (level + 1 < size_classes && half <= bound * 0.5) {
        bound *= 0.5;
        ++level;
    }
    return level;
}

struct View {
    const Header* header;
    const uint64_t* keys;
    const uint64_t* rows;
    uint64_t count;
};

// A range is used only when it is substantially narrower than the complete
// prepared relation.  This is a cardinality policy, independent of any query
// identity.  Broad intervals retain the canonical BVH traversal.
CUGEO_GEOMETRY_CUDA_PROXIMITY_MORTON_HD constexpr bool admit_span(uint64_t span,
                                                     uint64_t region_count) {
    constexpr uint64_t minimum_useful_span = 64;
    return span <= (region_count / 4 > minimum_useful_span
                        ? region_count / 4
                        : minimum_useful_span);
}

#undef CUGEO_GEOMETRY_CUDA_PROXIMITY_MORTON_HD

}  // namespace cugeo_geometry_cuda::proximity_morton
