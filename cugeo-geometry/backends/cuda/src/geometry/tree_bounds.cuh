// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "profile_bounds.cuh"
#include <cstdint>

namespace cugeo_geometry_cuda::geometry {
// Private complete binary tree: slots [1, leaves) own internal bounds, and
// logical leaves [leaves, 2*leaves) borrow the canonical per-region bounds.
// The padded permutation uses UINT64_MAX; never dereference it as a row ID.
__device__ __forceinline__ uint64_t next_node(uint64_t node) {
    while (node > 1 && (node & 1)) node >>= 1;
    return node == 1 ? 0 : node + 1;
}

__device__ __forceinline__ Box tree_box(const Box* internal,const Box* bounds,
                                      const uint64_t* order,uint64_t leaves,uint64_t node) {
    if (node<leaves) return internal[node];
    const auto row=order[node-leaves];
    return row==UINT64_MAX ? empty_box() : bounds[row];
}

// Nearest-child-first preorder without a stack. Bit d of `first_right`
// records whether the node at depth d sent the traversal to its right child
// first; a node's successor is the sibling of the nearest ancestor-or-self
// that was entered first, or 0 once the root is left. Any visiting order
// enumerates the same nodes; this one tightens a distance bound sooner.
__device__ __forceinline__ uint64_t next_ordered(uint64_t node,uint64_t first_right) {
    while (node > 1) {
        const int parent_depth=62-__clzll(node);
        const bool right_first=(first_right>>parent_depth)&1;
        if (bool(node&1)==right_first) return node^1;
        node>>=1;
    }
    return 0;
}

// Float ranking of a box's nearest point. It only orders children, so it
// needs no directed rounding; a box that is not present ranks last.
__device__ __forceinline__ float approx_near_squared(float x,float y,Box box) {
    if (!present(box)) return INFINITY;
    const float dx=fmaxf(0.f,fmaxf(box.xmin-x,x-box.xmax));
    const float dy=fmaxf(0.f,fmaxf(box.ymin-y,y-box.ymax));
    return dx*dx+dy*dy;
}

// Float ranking of the gap between two boxes, as approx_near_squared.
__device__ __forceinline__ float approx_gap_squared(Box query,Box box) {
    if (!present(box)) return INFINITY;
    const float dx=fmaxf(0.f,fmaxf(box.xmin-query.xmax,query.xmin-box.xmax));
    const float dy=fmaxf(0.f,fmaxf(box.ymin-query.ymax,query.ymin-box.ymax));
    return dx*dx+dy*dy;
}

// The child of internal node `node` nearer to box `query`, left on ties, with
// the choice recorded in `first_right` for next_ordered.
__device__ __forceinline__ uint64_t nearer_child(const Box* internal,const Box* bounds,
                                                 const uint64_t* order,uint64_t leaves,
                                                 uint64_t node,Box query,
                                                 uint64_t& first_right) {
    const auto left=2*node;
    const bool right=approx_gap_squared(query,tree_box(internal,bounds,order,leaves,left+1))<
                     approx_gap_squared(query,tree_box(internal,bounds,order,leaves,left));
    const int depth=63-__clzll(node);
    first_right=(first_right&~(uint64_t{1}<<depth))|(uint64_t(right)<<depth);
    return left+(right ? 1 : 0);
}

// The child of internal node `node` nearer to (x, y), left on ties, with the
// choice recorded in `first_right` for next_ordered.
__device__ __forceinline__ uint64_t nearer_child(const Box* internal,const Box* bounds,
                                                 const uint64_t* order,uint64_t leaves,
                                                 uint64_t node,float x,float y,
                                                 uint64_t& first_right) {
    const auto left=2*node;
    const bool right=approx_near_squared(x,y,tree_box(internal,bounds,order,leaves,left+1))<
                     approx_near_squared(x,y,tree_box(internal,bounds,order,leaves,left));
    const int depth=63-__clzll(node);
    first_right=(first_right&~(uint64_t{1}<<depth))|(uint64_t(right)<<depth);
    return left+(right ? 1 : 0);
}
}
