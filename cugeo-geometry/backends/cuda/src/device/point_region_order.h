// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "../runtime/runtime.h"

#include "../fragments/point_region_group.h"
#include "../fragments/prepared_view.h"
#include "../fragments/query.h"

#include <cstdint>

// Point groups for the warp-cooperative traversal
// (fragments/point_region_group.cuh): the leaves of a point quadtree with
// leaf capacity `capacity` (1..32; see point_region_group_capacity).
//
// Entries (`entry_base` plus the offset from the domain's first Point) are
// sorted by a 32-bit Morton key (16 levels) inside the prepared regions' root
// envelope. NULL and EMPTY Points take the key UINT32_MAX, present Points
// keys below it, so the NULL and EMPTY Points follow every present one and
// the first of them starts a group. A group is then a maximal quadtree cell
// holding at most `capacity` Points, so dense areas form full groups with
// tiny envelopes. A domain that is sparse everywhere (a small selection)
// still forms cells spanning a wide area at capacity 32; the caller lowers
// the capacity until the groups fill the admitted warps, down to one Point
// per warp. A depth-16 cell with more Points is split every `capacity`
// positions.
// Grouping never changes which (Point, Region) pairs are evaluated or their
// results; only the envelope used to reject no-op edges and parts.
//
// Storage: `keys` and `entries` each hold 2 * point_count words (CUB double
// buffers); the spare halves are reused for leaf flags and group starts.
// `groups` is a device word receiving the group count. `present`, when
// non-null, is a device word receiving the number of present Points, and
// out->present points at it (null otherwise). Requires
// entry_base + point_count < UINT32_MAX.
extern "C" int cugeo_geometry_cuda_cpp_point_region_order_scratch(uint64_t point_count,
                                                    uint64_t* bytes);
extern "C" int cugeo_geometry_cuda_cpp_point_region_order(
    const cugeo_geometry_cuda_rt_points* points, const cugeo_geometry_cuda_prepared_view* view,
    const cugeo_geometry_cuda_query_domain* domain, uint64_t entry_base, uint32_t capacity,
    uint32_t* keys, uint32_t* entries, void* scratch, uint64_t scratch_bytes,
    uint64_t* groups, uint64_t* present,
    cugeo_geometry_cuda::fragments::PointRegionGroups* out, void* stream);

// Appends one row page's groups to a whole-domain layout. The page was
// ordered as the domain [page_begin, page_begin + page_count) of the same
// Points (so its entries and starts are page-relative); its entries are
// written to order[page_begin...] rebased to the domain, and its starts to
// starts[*groups...] rebased likewise. *groups then advances by
// *page_groups and starts[*groups] closes the layout at the page's end, which
// is also the next page's first start. Pages appended in row order build a
// layout whose groups never span pages.
extern "C" int cugeo_geometry_cuda_cpp_point_region_order_append(
    const cugeo_geometry_cuda::fragments::PointRegionGroups* page, uint64_t page_begin,
    uint64_t page_count, uint32_t* order, uint32_t* starts, uint64_t* groups,
    void* stream);
