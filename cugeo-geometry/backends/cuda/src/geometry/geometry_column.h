// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Coordinates have four binary64 slots (X,Y,Z,M) per vertex; row/part/ring
// offset spans include their final sentinel.

#include <stdint.h>

namespace cugeo_geometry_cuda::geometry {

// Maps original source IDs to compact normalized slots. Sorted keys encode
// source_row*2 + !demanded; the final all-ones key owns a NULL slot.
struct OperandRows {
    const uint64_t* keys = nullptr;
    uint64_t count = 0;
    uint64_t first = 0;
#ifdef __CUDACC__
    __host__ __device__
#endif
    uint64_t lower(uint64_t row) const {
        if (!keys) return row;
        if (row > UINT64_MAX / 2 - first) return count - 1;
        row += first;
        uint64_t lo = 0, hi = count;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (keys[mid] < row * 2) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    uint64_t slot(uint64_t row) const {
        const auto at = lower(row);
        return !keys || (at < count && (keys[at] >> 1) == row + first) ? at : count - 1;
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    uint64_t offset(uint64_t row, bool end) const {
        const auto at = lower(row);
        return at + (end && (!keys || (at < count && (keys[at] >> 1) == row + first)));
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    uint64_t source(uint64_t slot) const {
        return keys ? (keys[slot] >> 1) - first : slot;
    }
};

// Whether storage slot is an Intersects point-set image. Both column views
// and runtime descriptors carry the same family fields; slot must be in range.
template<class Column>
#ifdef __CUDACC__
__host__ __device__
#endif
inline bool intersects_image(const Column& column, uint64_t slot) {
    return column.source_families && column.families[slot] == 6 &&
           column.source_families[slot] != 0 && column.source_families[slot] != 6;
}

struct GeometryColumn {
    const double* coordinates;         // 4 doubles per vertex
    const uint64_t* row_parts;         // rows + 1
    const uint64_t* part_rings;        // parts + 1
    const uint64_t* ring_coordinates;  // rings + 1
    const uint8_t* states;
    const uint8_t* families;
    const uint8_t* dimensions;
    uint64_t rows, parts, rings, vertices;
    OperandRows operand_rows{};
    // Logical WKB family codes (1..7) by storage slot for Intersects images;
    // null uses the stored family.
    const uint8_t* source_families = nullptr;
    const int32_t* row_srid = nullptr;
#ifdef __CUDACC__
    __host__ __device__
#endif
    uint64_t storage_rows() const { return operand_rows.keys ? operand_rows.count : rows; }
    // Whether the row in `slot` is an image of a row of another family:
    // Points are located in it by the region rule (contracts/validity.md).
#ifdef __CUDACC__
    __host__ __device__
#endif
    bool imaged(uint64_t slot) const {
        return intersects_image(*this, slot);
    }
#ifdef __CUDACC__
    __host__ __device__
#endif
    bool points(uint64_t slot) const {
        return families[slot] == 1 || (source_families && source_families[slot] == 4);
    }
};


}  // namespace cugeo_geometry_cuda::geometry
