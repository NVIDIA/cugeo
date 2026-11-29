// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Packed STR candidate strategy. Leaves test each row's own build box, so a
// query publishes exactly the rows whose finite, nonempty box meets the
// closed query box, each once: an exact filter, stronger than the
// conservative stream candidate_index.h requires of every strategy.

#include "../primitives/bridge.h"
#include "candidate_index.h"

#include <cstdint>
#include <limits>

namespace cugeo_geometry_cuda::index {

// The SDK builds at fanout 8. CUGEO_GEOMETRY_CUDA_PACKED_STR_BENCHMARK_FANOUT (4 or 16) is
// defined only by the walk variant benchmark's targets
// (cmake/IndexVariantTargets.cmake), which compile the packed STR sources
// again at that fanout.
#ifdef CUGEO_GEOMETRY_CUDA_PACKED_STR_BENCHMARK_FANOUT
inline constexpr std::uint32_t packed_str_fanout = CUGEO_GEOMETRY_CUDA_PACKED_STR_BENCHMARK_FANOUT;
#else
inline constexpr std::uint32_t packed_str_fanout = 8;
#endif
static_assert(packed_str_fanout == 4 || packed_str_fanout == 8 || packed_str_fanout == 16,
              "the batch walk's lane tiles are aligned sub-warps");
inline constexpr std::uint32_t packed_str_leaf_capacity = packed_str_fanout;
// Node and row tests one cursor page may consume before it returns Progress.
// The single-query traversal checks it between rounds of at most
// 4096 * (fanout + 1) tests, so a page can exceed it by less than one round.
inline constexpr std::uint64_t packed_str_work_per_slice = 65536;
// Bits of the batch walk's child mask per height, and the levels of the
// deepest representable tree: its 192 mask bits hold 24 heights at fanout 8,
// where 2^64 rows need 22.
inline constexpr std::uint32_t packed_str_mask_bits = packed_str_fanout < 8 ? 8 : packed_str_fanout;
inline constexpr std::uint32_t packed_str_max_levels = 192 / packed_str_mask_bits;

inline constexpr std::uint32_t packed_str_cooperative_doublings = 3;

inline constexpr std::uint64_t packed_str_cooperative_limit(
    std::uint64_t lanes, double l2, double working_set) noexcept {
    std::uint64_t limit = lane_scale(lanes);
    double held = l2;
    for (std::uint32_t doubling = 0;
         doubling < packed_str_cooperative_doublings && held > 0 &&
         held < working_set && limit <= UINT64_MAX / 2;
         ++doubling, held += held)
        limit <<= 1;
    return limit;
}

inline constexpr std::uint32_t packed_str_planned_resume = 6;

inline constexpr std::uint64_t packed_str_planned_cooperative_limit(
    std::uint64_t lanes, double l2, double working_set) noexcept {
    std::uint64_t limit = packed_str_cooperative_limit(lanes, l2, working_set);
    double held = l2;
    for (std::uint32_t doubling = 0; doubling < packed_str_planned_resume;
         ++doubling)
        held += held;
    for (; held > 0 && held < working_set && limit <= UINT64_MAX / 2;
         held += held)
        limit <<= 1;
    return limit;
}

struct PackedStrNode {
    CandidateBox bounds{};
    std::uint64_t first = 0;
    std::uint32_t count = 0;
    std::uint32_t leaf = 0;
};

// Alignment of every retained and scratch slot of a packed STR build.
inline constexpr std::uint64_t packed_str_slot_alignment = 256;

// Calls `visit` with the node count of each tree height over `rows` rows,
// leaves first, without allocating; no call for zero rows.
template <class Visit>
void packed_str_for_each_level_count(std::uint64_t rows, Visit&& visit) {
    const auto up = [](std::uint64_t value, std::uint64_t divisor) {
        return value / divisor + (value % divisor != 0);
    };
    if (!rows) return;
    for (auto count = up(rows, packed_str_leaf_capacity);;
         count = up(count, packed_str_fanout)) {
        visit(count);
        if (count == 1) break;
    }
}

// The retained allocation of a tree over `rows` rows: the offset of each
// slot, in build order (source boxes, ordered boxes, order, nodes, child
// lists), at packed_str_slot_alignment, 0 for an empty slot; `bytes`, the
// end of the last nonempty slot (PackedStrBuildRequirements::retained_bytes);
// and the tree's leaves, nodes and heights.
struct PackedStrRetainedLayout {
    std::uint64_t source_bounds = 0;
    std::uint64_t ordered_bounds = 0;
    std::uint64_t order = 0;
    std::uint64_t nodes = 0;
    std::uint64_t children = 0;
    std::uint64_t bytes = 0;
    std::uint64_t leaf_count = 0;
    std::uint64_t node_count = 0;
    std::uint64_t depth = 0;
};

// The build's sizing (requirement_layouts) and the walk-form limit read
// this one layout. False, leaving `*out` untouched, when a count or offset
// does not fit in 64 bits.
inline bool packed_str_retained_layout(std::uint64_t rows,
                                       PackedStrRetainedLayout* out) noexcept {
    PackedStrRetainedLayout layout{};
    bool fits = true;
    packed_str_for_each_level_count(rows, [&](std::uint64_t count) {
        if (!layout.depth) layout.leaf_count = count;
        fits = fits && layout.node_count <= UINT64_MAX - count;
        layout.node_count += count;
        ++layout.depth;
    });
    const auto product = [&](std::uint64_t a, std::uint64_t b) {
        fits = fits && (!b || a <= UINT64_MAX / b);
        return fits ? a * b : 0;
    };
    const auto slot = [&](std::uint64_t size) -> std::uint64_t {
        constexpr auto alignment = packed_str_slot_alignment;
        if (!fits || !size) return 0;
        fits = layout.bytes <= UINT64_MAX - (alignment - 1);
        const auto offset =
            fits ? (layout.bytes + alignment - 1) / alignment * alignment : 0;
        fits = fits && size <= UINT64_MAX - offset;
        if (fits) layout.bytes = offset + size;
        return offset;
    };
    layout.source_bounds = slot(product(rows, sizeof(CandidateBox)));
    layout.ordered_bounds = slot(product(rows, sizeof(CandidateBox)));
    layout.order = slot(product(rows, sizeof(std::uint64_t)));
    layout.nodes = slot(product(layout.node_count, sizeof(PackedStrNode)));
    layout.children = slot(product(
        layout.node_count - layout.leaf_count,
        product(packed_str_fanout, sizeof(std::uint64_t))));
    if (fits) *out = layout;
    return fits;
}

// Bytes a traversal pass over a tree of `rows` rows keeps live: its
// retained layout's bytes, or infinity when they do not fit in 64 bits.
inline double packed_str_working_set_bytes(std::uint64_t rows) noexcept {
    PackedStrRetainedLayout layout{};
    return packed_str_retained_layout(rows, &layout)
               ? double(layout.bytes)
               : std::numeric_limits<double>::infinity();
}

struct PackedStrOwnerOps {
    bool (*retain)(void*) noexcept = nullptr;
    void (*release)(void*) noexcept = nullptr;
    void* state = nullptr;
};

struct PackedStrBuildInput {
    const CandidateBox* bounds = nullptr;
    // Optional compact-to-original mapping. When absent, physical row IDs are
    // emitted. Mapped IDs must be unique and less than original_rows.
    const std::uint64_t* original_row_ids = nullptr;
    std::uint64_t physical_rows = 0;
    std::uint64_t original_rows = 0;
};

struct PackedStrPayload {
    const void* publication = nullptr;
    const void* retained_base = nullptr;
    const CandidateBox* ordered_bounds = nullptr;
    const PackedStrNode* nodes = nullptr;
    const std::uint64_t* children = nullptr;
    const std::uint64_t* ordered_rows = nullptr;
    CandidateBuildTelemetry build{};
    void* cuda_context = nullptr;
    std::int32_t device = -1;
    // CTAs of the widest single-query cursor page `device` can launch (1 to
    // 16; 1 without cooperative launch or when the build's device query
    // fails, and the build fails with DeviceError instead when that failure
    // leaves the context unusable), fixed by the build. Cursor storage is
    // sized for this window and no page launches a wider grid. A build under
    // the test-only OneCta grid (cursor_grid.cuh) records 1.
    std::uint32_t cursor_ctas = 0;
    std::uint64_t physical_rows = 0;
    std::uint64_t original_rows = 0;
    std::uint64_t active_rows = 0;
    std::uint64_t node_count = 0;
    std::uint64_t leaf_count = 0;
    std::uint64_t root = UINT64_MAX;
    std::uint64_t depth = 0;
    // Deepest single-thread depth-first stack (1 + (fanout - 1)(depth - 1)).
    std::uint64_t stack_slots = 0;
    std::uint32_t fanout = packed_str_fanout;
    std::uint32_t leaf_capacity = packed_str_leaf_capacity;
    // Implicit level layout (every published tree). Heights count from the
    // leaves (0) to the root (depth - 1); height h holds count(h) nodes at
    // IDs [first(h), first(h) + count(h)), first(0) = 0, each height after
    // the one below. Every node's children occupy consecutive positions of
    // the height below, in child order, and a leaf's rows consecutive
    // positions of ordered_bounds/ordered_rows, so `children` is the
    // identity and a node's children follow from its position alone: at
    // most one node per height (position level_partial[h]) has fewer than
    // `fanout` children (see packed_str_child_start). The tree, its child
    // order and each leaf's row order are those of the STR packing, so this
    // numbering never changes a traversal's candidate sequence.
    std::uint64_t level_partial[packed_str_max_levels]{};
};

// Child layout of one height (see PackedStrPayload::level_partial); the
// children of height 0 are rows.
struct PackedStrLevelShape {
    std::uint64_t partial = 0;
    std::uint64_t remainder = 0;  // children of the partial node, 1..fanout
};

#if defined(__CUDACC__)
#define CUGEO_GEOMETRY_CUDA_PACKED_STR_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDA_PACKED_STR_HD
#endif
CUGEO_GEOMETRY_CUDA_PACKED_STR_HD inline std::uint64_t packed_str_child_start(
    PackedStrLevelShape shape, std::uint64_t position) noexcept {
    return position * packed_str_fanout -
           (position > shape.partial ? packed_str_fanout - shape.remainder
                                     : 0);
}
CUGEO_GEOMETRY_CUDA_PACKED_STR_HD inline std::uint64_t packed_str_child_count(
    PackedStrLevelShape shape, std::uint64_t position) noexcept {
    return position == shape.partial ? shape.remainder : packed_str_fanout;
}
// Position of the parent (one height up) of child position `child`.
CUGEO_GEOMETRY_CUDA_PACKED_STR_HD inline std::uint64_t packed_str_parent(
    PackedStrLevelShape shape, std::uint64_t child) noexcept {
    return child < shape.partial * packed_str_fanout + shape.remainder
               ? child / packed_str_fanout
               : (child + packed_str_fanout - shape.remainder) /
                     packed_str_fanout;
}
#undef CUGEO_GEOMETRY_CUDA_PACKED_STR_HD

struct PackedStrIndexStorage {
    PackedStrIndexStorage() noexcept = default;
    ~PackedStrIndexStorage() noexcept;
    PackedStrIndexStorage(const PackedStrIndexStorage&) = delete;
    PackedStrIndexStorage& operator=(const PackedStrIndexStorage&) = delete;
    PackedStrIndexStorage(PackedStrIndexStorage&&) = delete;
    PackedStrIndexStorage& operator=(PackedStrIndexStorage&&) = delete;

    void reset() noexcept;

    CandidateIndexView view{};
    void* publication = nullptr;
};

struct PackedStrBuildRequirements {
    std::uint64_t retained_bytes = 0;
    std::uint64_t scratch_bytes = 0;
    std::uint64_t build_peak_bytes = 0;
    std::uint64_t maximum_nodes = 0;
    std::uint64_t maximum_leaves = 0;
    std::uint64_t maximum_depth = 0;
};

struct PackedStrCancellation {
    bool (*requested)(void*) noexcept = nullptr;
    void* state = nullptr;
};

CandidateStatus packed_str_build_requirements(
    const cugeo_geometry_cuda_primitive_context&, std::uint64_t,
    PackedStrBuildRequirements*) noexcept;

// Both spans are caller-owned device memory in the primitive context.  Output
// is assigned only after every launch completes and the stream is drained;
// failure or cancellation leaves the previous output value untouched.
CandidateStatus build_packed_str(
    const cugeo_geometry_cuda_primitive_context&, PackedStrBuildInput,
    CandidateOwnerIdentity, std::uint64_t, PackedStrOwnerOps,
    cugeo_geometry_cuda_primitive_span, cugeo_geometry_cuda_primitive_span, PackedStrIndexStorage*,
    CandidateBuildTelemetry*, PackedStrCancellation = {}) noexcept;

// Single-query cursor storage (operations->requirements): 1 KiB of control
// block and grid exchange plus 16 bytes per stack slot, with one slot per
// node of each tree height up to 256 * cursor_ctas * fanout -- for the
// 16-CTA window about 0.8 MiB at 1M rows and 1.6 MiB at 16M rows, for the
// one-CTA window about 100 KiB and 140 KiB; about 2 KiB for a 512-row tree.
// Callers holding many cursors should budget accordingly. The
// batch cursor (operations->batch) walks the implicit level layout without a
// stack; its storage is about 80 bytes per query of the largest page chunk
// (at most 2^20 queries), including a four-row per-query candidate cache,
// plus CCCL scan/sort scratch.
const CandidateCursorOperations* packed_str_cursor_operations() noexcept;

// The batch cursor's requirements for `queries` queries under `paging` over
// any packed-STR view built in `context`, before it is built; equal to
// candidate_batch_requirements of each such view, status included.
CandidateStatus packed_str_batch_requirements(
    const cugeo_geometry_cuda_primitive_context&, std::uint64_t queries,
    CandidateBatchPaging paging, CandidateCursorRequirements* output) noexcept;

}  // namespace cugeo_geometry_cuda::index
