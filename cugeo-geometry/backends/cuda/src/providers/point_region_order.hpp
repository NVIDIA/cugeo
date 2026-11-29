// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cuda_cpp_internal.hpp"
#include "fragment_internal.hpp"
#include "prepared_metadata.hpp"
#include "../device/point_region_order.h"
#include "../fragments/point_region_group.h"

#include <exception>
#include <initializer_list>
#include <memory>

namespace cugeo_geometry_cuda::cuda_cpp {

// Point-quadtree groups of the Point domain for the warp-cooperative group
// traversal (device/point_region_order.h). They only improve grouping; the
// null layout (32 consecutive entries in identity order) is equally exact.
// They are omitted when the domain fits one group of `capacity` or exceeds
// 32-bit entries, and when not even their paged storage fits (a capacity
// failure of these optional buffers only).
//
// Leaf capacity: a warp walks one group at a time, so the groups must at
// least fill the admitted warps or most of the GPU idles while a few warps
// walk wide groups serially. Full 32-Point groups share one walk among many
// Points; when the domain is too small to give every warp a full group the
// capacity drops to Points per warp, down to 1, where every Point has a
// warp of its own and that warp's 32 lanes split its BVH, part and edge
// walk.
constexpr uint32_t point_region_group_capacity(uint64_t point_count,
                                               uint64_t lanes) {
    const auto warps = lanes / cugeo_geometry_cuda::fragments::kPointRegionGroupSize;
    if (!warps) return cugeo_geometry_cuda::fragments::kPointRegionGroupSize;
    const auto per_warp = point_count / warps;
    return per_warp < 1 ? 1u
           : per_warp >= cugeo_geometry_cuda::fragments::kPointRegionGroupSize
               ? cugeo_geometry_cuda::fragments::kPointRegionGroupSize
               : static_cast<uint32_t>(per_warp);
}
static_assert(point_region_group_capacity(37, 1184) == 1);
static_assert(point_region_group_capacity(6000000, 218112) == 32);
static_assert(point_region_group_capacity(100000, 218112) == 14);
static_assert(point_region_group_capacity(10, 31) == 32);
static_assert(point_region_group_capacity(0, 64) == 1);
struct PointOrder {
    std::unique_ptr<Buffer> storage;
    cugeo_geometry_cuda::fragments::PointRegionGroups groups{};
    // Row pages the groups were built over (1: the whole domain at once; 0:
    // no groups), and whether wanted groups were dropped because not even
    // their paged storage fit.
    uint64_t pages = 0;
    bool declined = false;
    // The pin footprint (pin_bytes) of the caller's `held` Buffers together
    // with the order's storage, sort pages and primitive scratch, at its
    // largest during the build.
    uint64_t peak_pin_bytes = 0;
    const cugeo_geometry_cuda::fragments::PointRegionGroups* layout() const {
        return groups.order ? &groups : nullptr;
    }
    uint64_t logical_bytes() const {
        return storage ? storage->logical_bytes : 0;
    }
};

// Domain rows below which a paged order is not attempted.
constexpr uint64_t kPointOrderMinimumPageRows = uint64_t(1) << 15;

// Sort storage for ordering up to `rows` Points: double-buffered keys and
// entries (whose spare halves take the starts and leaf flags), the group
// count, the present-Point count and the primitive scratch. `storage` is null
// when it did not fit.
struct SortStorage {
    std::unique_ptr<Buffer> storage;
    uint64_t rows = 0;
    uint32_t *keys = nullptr, *entries = nullptr;
    uint64_t* groups = nullptr;
    uint64_t* present = nullptr;
    uint8_t* scratch = nullptr;
    uint64_t scratch_bytes = 0;
};

// Builds the groups over the whole domain when their sort storage fits.
// Otherwise it keeps only the final layout (one entry and at most one start
// per Point) and orders the domain in row pages of `pages`, appending each
// page's groups; groups never span pages, so a page boundary only splits a
// leaf cell. `pages` is allocated here on first need (point_order_page) and
// reused while it holds storage, so one caller-owned workspace serves every
// window of a domain; the build's kernels read it on the context stream, so
// the caller releases it only after that stream completes them. When the
// final layout or a page at the floor size cannot fit, the domain is left
// unordered (`declined`), which is exact but walks a wider envelope per
// group. `held` are the caller's Buffers live across the build, for
// `peak_pin_bytes`, which also counts `pages`.
PointOrder build_point_order(Context* c, const cugeo_geometry_cuda_rt_points* points,
                             const Prepared& prepared, uint64_t lanes,
                             SortStorage& pages, cugeo_geometry_cuda_stats* stats,
                             std::initializer_list<const Buffer*> held = {});

// The sort storage of the largest row page of a `count`-Point domain that
// fits, halving from half the domain down to kPointOrderMinimumPageRows (or
// the half, when smaller); null storage when not even that fits.
SortStorage point_order_page(Context* c, uint64_t count);

// The groups of domain rows [begin, begin + rows), rows at most
// `sort.rows`, in `sort`'s storage: one page that a pass of its own walks
// over the whole domain, so no whole-domain layout is held. Entries are
// relative to the domain and starts to the page. Valid until `sort` orders
// another page; ordered on the context stream.
cugeo_geometry_cuda::fragments::PointRegionGroups order_point_page(
    Context* c, const cugeo_geometry_cuda_rt_points* points, const Prepared& prepared, uint64_t begin,
    uint64_t rows, uint64_t lanes, const SortStorage& sort,
    cugeo_geometry_cuda_stats* stats);

}  // namespace cugeo_geometry_cuda::cuda_cpp
