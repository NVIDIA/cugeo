// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "candidate_index.h"
#include "../primitives/bridge.h"
#include "cugeo/geometry/cuda/api.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cugeo_geometry_cuda::index::quadtree {

// Provider-private point partition. Public geometry and prepared-index ABIs do
// not expose this layout.
struct Bounds {
    double xmin;
    double ymin;
    double xmax;
    double ymax;
};

struct Config {
    uint32_t max_depth;
    uint64_t leaf_capacity;
};

enum class Decline : uint32_t {
    none = 0,
    empty = 1,
    shape = 2,
    capacity = 3,
    primitive = 4,
};

enum BuildError : uint32_t {
    build_error_none = 0,
    build_error_nonfinite = 1u << 0,
    build_error_outside_root = 1u << 1,
    build_error_row_state = 1u << 2,
    build_error_cancelled = 1u << 3,
};

// `base` * (points / 2^20)^(1/4), rounded to nearest; UINT64_MAX past it.
inline uint64_t points_scaled_limit(uint64_t base, uint64_t points) noexcept {
    const double limit =
        std::floor(double(base) *
                       std::sqrt(std::sqrt(double(points) / 1048576.0)) +
                   0.5);
    // 2^64: the first double a uint64_t cannot hold.
    return limit < 18446744073709551616.0 ? uint64_t(limit) : UINT64_MAX;
}

inline uint64_t batch_cooperative_limit(uint64_t lanes,
                                        uint64_t points) noexcept {
    if (lanes == 0) return 0;
    const uint64_t base = lane_scale(lanes) / 8;
    return points_scaled_limit(base > 4096 ? base : 4096, points);
}

inline constexpr uint32_t planned_page_resume = 4;

inline uint64_t planned_page_cooperative_limit(uint64_t lanes, double l2,
                                               uint64_t points) noexcept {
    uint64_t limit = batch_cooperative_limit(lanes, points);
    double held = l2;
    for (uint32_t doubling = 0; doubling < planned_page_resume; ++doubling)
        held += held;
    for (const double codes = 8.0 * double(points);
         held > 0 && held < codes && limit <= UINT64_MAX / 2; held += held)
        limit <<= 1;
    return limit;
}

inline uint64_t directory_cooperative_limit(uint32_t mode,
                                            uint64_t active_rows,
                                            uint64_t lanes) noexcept {
    const double rows = double(active_rows) / double(1 << 20);
    const double scale = rows > 1.0 ? rows : 1.0;
    switch (CandidateBatchResult(mode)) {
        case CandidateBatchResult::ExactPoints:
            return uint64_t(131072 * scale);
        case CandidateBatchResult::CellSuperset:
            return uint64_t(262144 * scale);
        case CandidateBatchResult::Candidates:
            break;
    }
    return lane_scale(lanes) / 8;
}

inline uint64_t directory_page_cooperative_limit(uint32_t mode,
                                                 uint64_t active_rows,
                                                 uint64_t lanes) noexcept {
    const uint64_t count = directory_cooperative_limit(mode, active_rows, lanes);
    const uint64_t page = points_scaled_limit(lane_scale(lanes) / 8, active_rows);
    return count > page ? count : page;
}

struct BuildInput {
    const double* coordinates;
    const uint8_t* states;
    uint64_t rows;
    uint64_t coordinate_stride;
    Bounds root;
    Config config;
    // Optional device word. A nonzero value suppresses publication. The
    // builder still drains its submitted CCCL sort before ownership can end.
    const uint32_t* cancellation;
};

struct BuildRequirements {
    Decline decline;
    uint64_t item_bytes;
    uint64_t persistent_bytes;
    uint64_t alternate_bytes;
    uint64_t scratch_bytes;
    uint64_t build_peak_bytes;
    uint64_t scratch_alignment;
    uint32_t sort_end_bit;
};

struct BuildStorage {
    uint64_t* codes[2];
    uint64_t* rows[2];
    uint64_t item_bytes;
    void* scratch;
    uint64_t scratch_bytes;
    uint32_t* error;
    // Device scalar populated after sorting. The caller must copy this value
    // after stream completion and install it in CandidateIndexView::active_rows
    // before publishing the immutable view.
    uint64_t* active_rows;
};

// The common CandidateIndexView owns identity, generation, row counts and
// retained-byte accounting. This payload contains only quadtree strategy data
// plus callbacks that retain its complete allocation owner.
struct Payload;

struct PayloadOwner {
    void* state;
    bool (*retain)(void*) noexcept;
    void (*release)(void*) noexcept;
    // Runs once after retention and before any strategy kernel launch. The
    // provider authenticates the address-stable descriptor, complete code/row
    // spans, owning CUDA context/device, and supplied stream.
    bool (*validate)(void*, const Payload*, uint64_t, void*) noexcept;
};

// Optional point directory: an accelerator over one built quadtree that
// shares its sorted codes and rows. `offsets` holds 4^level + 1 entries:
// offsets[c] is the first sorted position whose code lies in depth-`level`
// Morton cell c (offsets[4^level] = active rows), so any node at depth <=
// level has an O(1) sorted range. `points` holds the active points'
// coordinates (x, y) in sorted order. The directory never changes the
// strategy's candidate sequence; it makes batch traversal cheaper and
// enables CandidateBatchResult::ExactPoints and CellSuperset. Level 0 is the
// absent sentinel, so a max_depth 0 tree cannot have a directory.
struct Directory {
    uint32_t level;  // 0: absent
    uint32_t reserved;
    // Active rows the directory was built over; a view whose active rows
    // differ fails closed (BadView).
    uint64_t active_rows;
    const uint64_t* offsets;
    const double* points;
};

struct Payload {
    Bounds root;
    uint32_t max_depth;
    // CTAs of the widest single-query cursor page the build's device can
    // launch, 1 to 16; sizes the cursor's stack (build_async records it).
    uint32_t cursor_ctas;
    uint64_t leaf_capacity;
    const uint64_t* codes;
    const uint64_t* rows;
    // Logical spans from the CCCL builder are distinct from the provider's
    // page-union accounting installed at transactional publication.
    uint64_t logical_persistent_bytes;
    uint64_t build_scratch_bytes;
    uint64_t retained_bytes;
    uint64_t build_peak_bytes;
    PayloadOwner owner;
    // Installed by the owner before publication (build_directory_async);
    // the owner retains its storage with the payload.
    Directory directory;
};

struct DirectoryRequirements {
    uint32_t level;
    uint32_t reserved;
    uint64_t offsets_bytes;
    uint64_t points_bytes;
    uint64_t bytes;  // offsets, then points at a 256-byte aligned offset
};

// Deepest supported directory level (4^11 + 1 offsets, 32 MiB).
inline constexpr uint32_t directory_max_level = 11;

// `level` 0 selects about eight points per cell (at least 64 and at most
// 2048 cells per side), clamped to max_depth. An explicit level must be in
// [1, min(max_depth, directory_max_level)]; anything else, and any
// max_depth 0 tree, is CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID. No allocation or launch.
int directory_requirements(const Payload& payload, uint64_t active_rows,
                           uint32_t level,
                           DirectoryRequirements* requirements) noexcept;

// Directory build errors (bits of the device error word).
enum DirectoryBuildError : uint32_t {
    directory_error_none = 0,
    // A point's build coordinates are nonfinite, outside the root, or
    // quantize to a code other than the tree's sorted code: the coordinates
    // are not the tree's build input, or `active_rows` exceeds the tree's.
    directory_error_coordinates = 1u << 0,
};

// Submission only: fills `storage` (device, 256-byte aligned) from the
// published payload's sorted arrays and the build coordinates (the same
// array and stride the tree was built from), recomputing every point's
// Morton code to verify them. `error` is a device word the build zeroes and
// sets (DirectoryBuildError). The caller must wait for its stream and
// install `*directory` in the payload only if the word is still zero.
int build_directory_async(const cugeo_geometry_cuda_primitive_context& context,
                          const Payload& payload, uint64_t active_rows,
                          const double* coordinates,
                          uint64_t coordinate_stride,
                          const DirectoryRequirements& requirements,
                          void* storage, uint64_t storage_bytes,
                          uint32_t* error, Directory* directory) noexcept;

struct BuildResult {
    Payload payload;
    uint32_t selected_buffer;
    // With a nonzero status of build_async, whether the build itself refused:
    // a launch launch_kernel reports failed, a request a bridge primitive
    // refuses, or a plan build_requirements declines. False for a failed CUDA
    // API call or device query (a primitive's CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA included),
    // missing storage and capacity.
    bool refused;
};

bool finite_bounds(Bounds bounds) noexcept;
bool valid_config(Config config) noexcept;
uint64_t code_limit(uint32_t max_depth) noexcept;

// Querying requirements performs no allocation or launch. It delegates radix
// scratch sizing to the sole CCCL primitive bridge used by the provider.
int build_requirements(const cugeo_geometry_cuda_primitive_context& context,
                       const BuildInput& input,
                       BuildRequirements* requirements) noexcept;
// batch_operations.requirements of `queries` queries under `paging` over any
// view this context builds without a point directory, before it is built,
// status included.
CandidateStatus batch_requirements_before_build(
    const cugeo_geometry_cuda_primitive_context& context, uint64_t queries,
    CandidateBatchPaging paging, CandidateCursorRequirements* output) noexcept;

// Submission only. The caller owns every span and must wait for its stream,
// read storage.error, and recheck cancellation before transactionally
// publishing a common view. A nonzero error must never publish a partial view.
// Records the cursor window of `context.device` in Payload::cursor_ctas; a
// sticky CUDA error in that query returns CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA.
// result->refused tells the build's own refusals from other failures.
int build_async(const cugeo_geometry_cuda_primitive_context& context,
                const BuildInput& input,
                const BuildStorage& storage,
                BuildResult* result) noexcept;

// Creates a common immutable strategy view after successful build completion,
// error/cancellation validation, and download of the exact active-row count.
// The payload and its retained owner must outlive the returned view.
cugeo_geometry_cuda::index::CandidateIndexView make_candidate_view(
    const Payload* payload, cugeo_geometry_cuda::index::CandidateOwnerIdentity owner,
    uint64_t generation, uint64_t original_rows,
    uint64_t active_rows) noexcept;

namespace testing {
// TEST-ONLY. Replaces the per-page work quantum (node visits plus published
// rows) of single-query cursors initialized afterwards; 0 restores the
// default 65,536. Exists so the zero-row Progress path stays covered: with
// the default quantum a descent reaches its first leaf long before the
// quantum is spent. Each cursor captures the quantum when it is initialized,
// so a change never affects a live cursor; the setting itself is an atomic.
// Never call from production code.
void set_cursor_work_quantum(uint64_t quantum) noexcept;

// TEST-ONLY. Rounds of the single-query cursor in `storage` that spanned
// more than one CTA, summed over its pages (saturating at 2^32 - 1);
// UINT64_MAX when the read fails. Synchronizes `stream`. The page grid is
// set by cursor_grid_testing::set_cursor_grid (cursor_grid.cuh). Never call
// from production code.
uint64_t cursor_grid_rounds(const void* storage, void* stream) noexcept;
}  // namespace testing

}  // namespace cugeo_geometry_cuda::index::quadtree
