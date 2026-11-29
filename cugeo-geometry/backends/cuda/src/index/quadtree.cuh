// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "quadtree.h"
#include "../geometry/morton_code.h"

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDA_QUADTREE_HD __host__ __device__
#define CUGEO_GEOMETRY_CUDA_QUADTREE_DEVICE __device__ __forceinline__
#else
#define CUGEO_GEOMETRY_CUDA_QUADTREE_HD
#define CUGEO_GEOMETRY_CUDA_QUADTREE_DEVICE inline
#endif

namespace cugeo_geometry_cuda::index::quadtree {

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline bool ordered(Bounds value) noexcept {
    return value.xmin <= value.xmax && value.ymin <= value.ymax;
}

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline bool overlaps(Bounds lhs, Bounds rhs) noexcept {
    return ordered(lhs) && ordered(rhs) && lhs.xmin <= rhs.xmax &&
           lhs.xmax >= rhs.xmin && lhs.ymin <= rhs.ymax &&
           lhs.ymax >= rhs.ymin;
}

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline bool empty(Bounds value) noexcept {
    return value.xmin > value.xmax || value.ymin > value.ymax;
}

// Halving before addition stays finite for every finite ordered pair, unlike
// minimum + (maximum - minimum) / 2 when the span exceeds DBL_MAX.
CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline double safe_midpoint(double minimum,
                                              double maximum) noexcept {
    return minimum * 0.5 + maximum * 0.5;
}

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline uint64_t coordinate_code(
    double value, double minimum, double maximum, uint32_t depth) noexcept;

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline uint64_t morton_code(double x, double y,
                                               Bounds root,
                                               uint32_t depth) noexcept {
    return geometry::morton_code::encode(
        uint32_t(coordinate_code(x, root.xmin, root.xmax, depth)),
        uint32_t(coordinate_code(y, root.ymin, root.ymax, depth)));
}

struct GridBounds {
    uint64_t xmin;
    uint64_t ymin;
    uint64_t xmax;
    uint64_t ymax;
};

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline uint64_t coordinate_code(
    double value, double minimum, double maximum, uint32_t depth) noexcept {
    uint64_t code = 0;
    for (uint32_t level = 0; level < depth; ++level) {
        const double middle = safe_midpoint(minimum, maximum);
        const uint64_t high = value >= middle;
        code = (code << 1) | high;
        if (high)
            minimum = middle;
        else
            maximum = middle;
    }
    return code;
}

// Order-preserving image of a non-NaN double: a <= b iff
// split_key(a) <= split_key(b). -0.0 and +0.0 share +0.0's image, as the
// midpoint decisions treat them alike.
CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline uint64_t split_key(double value) noexcept {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if (!(bits << 1)) return uint64_t{1} << 63;
    return bits >> 63 ? ~bits : bits | (uint64_t{1} << 63);
}

// The double whose split_key is `key`; +0.0 for the zeros' shared image.
CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline double split_value(uint64_t key) noexcept {
    const uint64_t bits = key >> 63 ? key & ~(uint64_t{1} << 63) : ~key;
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

// The bounds coordinate_code's loop holds over [minimum, maximum] after the
// `levels` decisions spelled by `cell`, most significant bit first. A
// cell's maximum is bit for bit the next cell's minimum: both are the
// midpoint of the node where their paths part.
CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline void split_cell(uint64_t cell, double& minimum,
                                         double& maximum,
                                         uint32_t levels) noexcept {
    for (uint32_t level = levels; level-- > 0;) {
        const double middle = safe_midpoint(minimum, maximum);
        if ((cell >> level) & 1)
            minimum = middle;
        else
            maximum = middle;
    }
}

// Whether a split table decreases from the cell whose split_cell bounds are
// [lower, upper] to the next cell, whose minimum is `upper`.
CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline bool split_decreases(double lower,
                                              double upper) noexcept {
    return split_key(upper) < split_key(lower);
}

// coordinate_code(value, minimum, maximum, depth) for every finite value in
// [minimum, maximum]; unspecified outside it. `splits` holds the split_key
// of the split_cell minimum of each of the 2^levels cells over
// [minimum, maximum], levels <= depth.
// - Without `narrow`, a bisection over [0, 2^levels) takes the loop's first
//   `levels` decisions on any table: its probe splits[first | half] is the
//   minimum of the upper child of the node [first, first + 2 * half), the
//   loop's midpoint there, and `splits[...] <= split_key(value)` is the
//   loop's `value >= middle`.
// - `narrow` starts the bisection from a window around an FP32 estimate.
//   That finds the last cell whose minimum is at most `value`, which is
//   the loop's cell only on a nondecreasing table. Pass it only for a table
//   that split_decreases certifies for every cell but the last: halving
//   rounds below 2^-1021, and a root a few subnormal steps wide can then
//   put a midpoint outside its node.
// The remaining levels run the loop over the cell's bounds, its own and the
// next cell's minimum (`maximum` past the last cell). Equal to the loop's
// bounds up to the sign of zero, they yield its decisions. O(levels) table
// reads and O(depth - levels) FP64 operations.
CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline uint64_t split_coordinate_code(
    double value, double minimum, double maximum, const uint64_t* splits,
    uint32_t levels, uint32_t depth, bool narrow) noexcept {
    const uint64_t key = split_key(value);
    const uint64_t cells = uint64_t{1} << levels;
    // Invariant: splits[first] <= key, or first is 0; key < splits[last],
    // or last is `cells`.
    uint64_t first = 0;
    uint64_t last = cells;
    if (narrow) {
        const float fraction = (float(value) - float(minimum)) /
                               (float(maximum) - float(minimum));
        uint64_t guess = fraction >= 0 && fraction < 1
                             ? uint64_t(fraction * float(cells))
                             : 0;
        guess = guess < cells ? guess : cells - 1;
        if (const uint64_t below = guess > 2 ? guess - 2 : 0;
            splits[below] <= key)
            first = below;
        if (const uint64_t above = guess + 3;
            above < cells && splits[above] > key)
            last = above;
    }
    while (last - first > 1) {
        const uint64_t middle = first + (last - first) / 2;
        if (splits[middle] <= key)
            first = middle;
        else
            last = middle;
    }
    if (depth == levels) return first;
    const double upper =
        first + 1 < cells ? split_value(splits[first + 1]) : maximum;
    return (first << (depth - levels)) |
           coordinate_code(value, split_value(splits[first]), upper,
                           depth - levels);
}

// Query endpoints are clamped to the root then quantized by the exact same
// monotone midpoint decisions used for point keys. Comparing integer cell
// ranges avoids reconstructing floating cell boxes whose rounding could shrink
// a boundary and drop a true candidate.
CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline GridBounds quantized_query(
    Bounds query, Bounds root, uint32_t depth) noexcept {
    query.xmin = query.xmin < root.xmin ? root.xmin : query.xmin;
    query.ymin = query.ymin < root.ymin ? root.ymin : query.ymin;
    query.xmax = query.xmax > root.xmax ? root.xmax : query.xmax;
    query.ymax = query.ymax > root.ymax ? root.ymax : query.ymax;
    return {coordinate_code(query.xmin, root.xmin, root.xmax, depth),
            coordinate_code(query.ymin, root.ymin, root.ymax, depth),
            coordinate_code(query.xmax, root.xmin, root.xmax, depth),
            coordinate_code(query.ymax, root.ymin, root.ymax, depth)};
}

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline GridBounds node_grid_bounds(
    uint64_t prefix, uint32_t depth, uint32_t max_depth) noexcept {
    const auto decoded = geometry::morton_code::decode(prefix);
    const uint64_t xprefix = decoded.x;
    const uint64_t yprefix = decoded.y;
    const uint32_t remaining = max_depth - depth;
    const uint64_t xmin = xprefix << remaining;
    const uint64_t ymin = yprefix << remaining;
    return {xmin,
            ymin,
            ((xprefix + 1) << remaining) - 1,
            ((yprefix + 1) << remaining) - 1};
}

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline bool overlaps(GridBounds lhs,
                                       GridBounds rhs) noexcept {
    return lhs.xmin <= rhs.xmax && lhs.xmax >= rhs.xmin &&
           lhs.ymin <= rhs.ymax && lhs.ymax >= rhs.ymin;
}

CUGEO_GEOMETRY_CUDA_QUADTREE_DEVICE uint64_t lower_bound(const uint64_t* values,
                                            uint64_t count,
                                            uint64_t needle) noexcept {
    uint64_t first = 0;
    while (first < count) {
        const uint64_t middle = first + (count - first) / 2;
        if (values[middle] < needle)
            first = middle + 1;
        else
            count = middle;
    }
    return first;
}

enum class CursorStatus : uint32_t {
    active = 0,
    done = 1,
    invalid_query = 2,
    invalid_capacity = 3,
    invalid_view = 4,
    cancelled = 5,
    device_error = 6,
};

struct DeviceView {
    Bounds root;
    uint32_t max_depth;
    uint32_t reserved;
    uint64_t leaf_capacity;
    uint64_t active_rows;
    const uint64_t* codes;
    const uint64_t* rows;
};

struct Cursor {
    GridBounds query;
    uint64_t prefix;
    uint64_t range_begin;
    uint64_t range_end;
    uint64_t position;
    uint32_t depth;
    CursorStatus status;
    uint8_t initialized;
    uint8_t leaf_active;
    uint16_t reserved;
};

struct BatchTelemetry {
    uint64_t visited_nodes;
    uint64_t visited_leaves;
    uint64_t candidates;
    uint64_t emitted;
    uint64_t consumed_work;
};

struct BatchResult {
    CursorStatus status;
    BatchTelemetry telemetry;
};

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline bool finite_query(Bounds query) noexcept {
    return isfinite(query.xmin) && isfinite(query.ymin) &&
           isfinite(query.xmax) && isfinite(query.ymax);
}

CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline bool valid_view(const DeviceView& view) noexcept {
    if (!finite_query(view.root) || !ordered(view.root) ||
        view.max_depth > 31 || !view.leaf_capacity ||
        (view.active_rows && (!view.codes || !view.rows)))
        return false;
    const double xmid = safe_midpoint(view.root.xmin, view.root.xmax);
    const double ymid = safe_midpoint(view.root.ymin, view.root.ymax);
    if (!isfinite(xmid) || !isfinite(ymid) || xmid < view.root.xmin ||
        xmid > view.root.xmax || ymid < view.root.ymin ||
        ymid > view.root.ymax)
        return false;
    return true;
}

// The common candidate cursor snapshots identity and lifetime. This private
// continuation snapshots only the already-validated query grid.
CUGEO_GEOMETRY_CUDA_QUADTREE_HD inline Cursor make_cursor(const DeviceView& view,
                                            Bounds query) noexcept {
    Cursor cursor{};
    if (!valid_view(view)) {
        cursor.status = CursorStatus::invalid_view;
    } else if (!finite_query(query)) {
        cursor.status = CursorStatus::invalid_query;
    } else if (empty(query) || query.xmax < view.root.xmin ||
               query.xmin > view.root.xmax || query.ymax < view.root.ymin ||
               query.ymin > view.root.ymax || !view.active_rows) {
        cursor.status = CursorStatus::done;
    } else {
        cursor.query = quantized_query(query, view.root, view.max_depth);
        cursor.status = CursorStatus::active;
    }
    return cursor;
}

}  // namespace cugeo_geometry_cuda::index::quadtree

#undef CUGEO_GEOMETRY_CUDA_QUADTREE_HD
#undef CUGEO_GEOMETRY_CUDA_QUADTREE_DEVICE
