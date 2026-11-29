// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the point quadtree build (Morton codes, sort through the primitive
// bridge, active-row count) and the optional dense directory over it.
// Does not own: traversal (quadtree_cursor.cu, quadtree_batch.cu) or the
// device tree model (quadtree.cuh).

#include "kernel_launch.cuh"
#include "quadtree_internal.cuh"

#include "../fragments/kernel_residency.cuh"
#include "../primitives/call_site.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

namespace cugeo_geometry_cuda::index::quadtree {
namespace {

// Split tables of `levels` levels: the x axis's 2^levels split_keys of the
// split_cell minima, then the y axis's. Sets decreasing[axis] when that
// axis's table decreases anywhere (split_decreases); a one-block launch
// zeroes the two words itself, a larger one needs them zeroed by the
// caller. Zeroes the build's error word and active-row count, which only
// later launches on the stream write.
__global__ void split_tables(Bounds root, uint32_t levels, uint64_t* splits,
                             uint32_t* decreasing, uint32_t* error,
                             uint64_t* active_rows) {
    const uint64_t cells = uint64_t{1} << levels;
    if (!blockIdx.x && !threadIdx.x) {
        *error = 0;
        *active_rows = 0;
        if (gridDim.x == 1) decreasing[0] = decreasing[1] = 0;
    }
    __syncthreads();
    for (uint64_t item = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         item < 2 * cells; item += uint64_t(gridDim.x) * blockDim.x) {
        const uint32_t axis = item >= cells;
        const uint64_t cell = item - (axis ? cells : 0);
        double lower = axis ? root.ymin : root.xmin;
        double upper = axis ? root.ymax : root.xmax;
        split_cell(cell, lower, upper, levels);
        splits[item] = split_key(lower);
        if (cell + 1 < cells && split_decreases(lower, upper))
            atomicOr(decreasing + axis, 1u);
    }
}

__global__ void initialize(BuildInput input, uint64_t limit,
                           const uint64_t* splits,
                           const uint32_t* decreasing, uint32_t levels,
                           uint64_t* codes, uint64_t* rows,
                           uint32_t* error) {
    const uint32_t depth = input.config.max_depth;
    const uint64_t* xsplits = splits;
    const uint64_t* ysplits = splits + (uint64_t{1} << levels);
    const bool xnarrow = !decreasing[0];
    const bool ynarrow = !decreasing[1];
    for (uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         row < input.rows; row += uint64_t(gridDim.x) * blockDim.x) {
        rows[row] = row;
        const uint8_t state =
            input.states ? input.states[row] : uint8_t{CUGEO_GEOMETRY_CUDA_NONEMPTY};
        if (state > CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            atomicOr(error, uint32_t(build_error_row_state));
            codes[row] = limit;
            continue;
        }
        if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
            codes[row] = limit;
            continue;
        }
        if (input.cancellation && *input.cancellation) {
            atomicOr(error, uint32_t(build_error_cancelled));
            codes[row] = limit;
            continue;
        }
        const double x = input.coordinates[input.coordinate_stride * row];
        const double y = input.coordinates[input.coordinate_stride * row + 1];
        if (!(isfinite(x) && isfinite(y))) {
            atomicOr(error, uint32_t(build_error_nonfinite));
            codes[row] = limit;
            continue;
        }
        if (x < input.root.xmin || x > input.root.xmax ||
            y < input.root.ymin || y > input.root.ymax) {
            atomicOr(error, uint32_t(build_error_outside_root));
            codes[row] = limit;
            continue;
        }
        codes[row] = geometry::morton_code::encode(
            uint32_t(split_coordinate_code(x, input.root.xmin,
                                           input.root.xmax, xsplits, levels,
                                           depth, xnarrow)),
            uint32_t(split_coordinate_code(y, input.root.ymin,
                                           input.root.ymax, ysplits, levels,
                                           depth, ynarrow)));
    }
}

__global__ void finish(const uint64_t* sorted_codes, uint64_t rows,
                       uint64_t limit, const uint32_t* cancellation,
                       uint32_t* error, uint64_t* active_rows) {
    *active_rows = lower_bound(sorted_codes, rows, limit);
    if (cancellation && *cancellation)
        atomicOr(error, uint32_t(build_error_cancelled));
}

using SplitTables = void (*)(Bounds, uint32_t, uint64_t*, uint32_t*,
                             uint32_t*, uint64_t*);
using Initialize = void (*)(BuildInput, uint64_t, const uint64_t*,
                            const uint32_t*, uint32_t, uint64_t*, uint64_t*,
                            uint32_t*);
constexpr uint32_t build_threads = 256;
constexpr SplitTables split_tables_variants[] = {split_tables};
constexpr Initialize initialize_variants[] = {initialize};
fragments::KernelResidency<SplitTables, 1> split_tables_residency(
    split_tables_variants, build_threads);
fragments::KernelResidency<Initialize, 1> initialize_residency(
    initialize_variants, build_threads);

// Resident blocks, or fewer when `items` fill fewer; each kernel strides.
template <class Residency>
int launch_shape(Residency& residency, uint64_t items,
                 typename Residency::Launch* launch, unsigned* blocks) {
    if (residency.launch(*launch)) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
    *blocks = unsigned(std::min<uint64_t>(
        launch->resident_blocks, (items + build_threads - 1) / build_threads));
    return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}

// Split-table levels of a build of `rows` (at least one) rows: at most 16
// (two 512 KiB tables), the depth, and floor(log2(rows)), so that a table
// has no more cells than the build has rows. A one-row build has a
// one-cell table, and the FP64 continuation takes every level.
uint32_t split_levels(uint64_t rows, uint32_t max_depth) noexcept {
    uint32_t levels = 0;
    while (levels < 16 && levels < max_depth && rows >> (levels + 1)) ++levels;
    return levels;
}

// Both axes' tables, then their two decreasing words.
uint64_t split_table_bytes(uint64_t rows, uint32_t max_depth) noexcept {
    return 2 * (uint64_t{1} << split_levels(rows, max_depth)) *
               sizeof(uint64_t) +
           2 * sizeof(uint32_t);
}

}  // namespace

bool finite_bounds(Bounds bounds) noexcept {
    if (!(std::isfinite(bounds.xmin) && std::isfinite(bounds.ymin) &&
          std::isfinite(bounds.xmax) && std::isfinite(bounds.ymax) &&
          ordered(bounds)))
        return false;
    const double xmid = safe_midpoint(bounds.xmin, bounds.xmax);
    const double ymid = safe_midpoint(bounds.ymin, bounds.ymax);
    return std::isfinite(xmid) && std::isfinite(ymid) &&
           xmid >= bounds.xmin && xmid <= bounds.xmax &&
           ymid >= bounds.ymin && ymid <= bounds.ymax;
}

bool valid_config(Config config) noexcept {
    return config.max_depth <= 31 && config.leaf_capacity != 0;
}

uint64_t code_limit(uint32_t max_depth) noexcept {
    if (max_depth > 31) return 0;
    return uint64_t{1} << (2 * max_depth);
}

int build_requirements(const cugeo_geometry_cuda_primitive_context& context,
                       const BuildInput& input,
                       BuildRequirements* requirements) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(
        cugeo_geometry_cuda::primitives::CallSite::QuadtreeSizeQuery);
    if (!requirements) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    *requirements = {};
    if (!finite_bounds(input.root) || !valid_config(input.config) ||
        (!input.coordinates && input.rows) || input.coordinate_stride < 2 ||
        (input.rows && input.coordinate_stride > UINT64_MAX / input.rows)) {
        requirements->decline = Decline::shape;
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
    }
    if (!input.rows) {
        // Reuse the sole primitive bridge as the context/stream authority even
        // though an empty tree submits no sort. A one-item sizing query has no
        // span access or launch and keeps empty/nonempty validation identical.
        cugeo_geometry_cuda_primitive_request validation{};
        validation.struct_size = sizeof(validation);
        validation.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_KEYS_U64;
        validation.count = 1;
        validation.end_bit = 1;
        cugeo_geometry_cuda_primitive_requirements primitive{};
        const int status =
            cugeo_geometry_cuda_primitive_query(&context, &validation, &primitive);
        if (status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY) {
            requirements->decline = Decline::capacity;
            return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
        }
        if (status) {
            requirements->decline = Decline::primitive;
            return status;
        }
        requirements->decline = Decline::empty;
        requirements->sort_end_bit = 2 * input.config.max_depth + 1;
        requirements->scratch_alignment = 256;
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
    }

    uint64_t item_bytes = 0;
    uint64_t persistent = 0;
    uint64_t alternate = 0;
    uint64_t live_arrays = 0;
    if (!checked_mul(input.rows, sizeof(uint64_t), &item_bytes) ||
        !checked_mul(item_bytes, 2, &persistent) ||
        !checked_mul(item_bytes, 2, &alternate) ||
        !checked_add(persistent, alternate, &live_arrays)) {
        requirements->decline = Decline::capacity;
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
    }

    cugeo_geometry_cuda_primitive_request sort{};
    sort.struct_size = sizeof(sort);
    sort.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64;
    sort.count = input.rows;
    sort.begin_bit = 0;
    sort.end_bit = 2 * input.config.max_depth + 1;
    cugeo_geometry_cuda_primitive_requirements primitive{};
    const int status = cugeo_geometry_cuda_primitive_query(&context, &sort, &primitive);
    if (status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY) {
        requirements->decline = Decline::capacity;
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
    }
    if (status) {
        requirements->decline = Decline::primitive;
        return status;
    }
    // The split tables are dead before the sort runs on the same stream, so
    // both share one scratch span.
    const uint64_t scratch_bytes = std::max(
        primitive.scratch_bytes,
        split_table_bytes(input.rows, input.config.max_depth));
    uint64_t build_peak = 0;
    if (!checked_add(live_arrays, scratch_bytes, &build_peak) ||
        !checked_add(build_peak, sizeof(uint32_t), &build_peak) ||
        !checked_add(build_peak, sizeof(uint64_t), &build_peak)) {
        requirements->decline = Decline::capacity;
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
    }
    *requirements = {Decline::none,
                     item_bytes,
                     persistent,
                     alternate,
                     scratch_bytes,
                     build_peak,
                     std::max<uint64_t>(primitive.scratch_alignment,
                                        alignof(uint64_t)),
                     sort.end_bit};
    return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}

int build_async(const cugeo_geometry_cuda_primitive_context& context,
                const BuildInput& input,
                const BuildStorage& storage,
                BuildResult* result) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::QuadtreeBuild);
    if (!result) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    *result = {};
    const auto refused = [result](int status) {
        result->refused = true;
        return status;
    };
    BuildRequirements required{};
    const int query = build_requirements(context, input, &required);
    if (query) return query == CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA ? query : refused(query);
    if (required.decline == Decline::capacity)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY;
    if (required.decline == Decline::shape ||
        required.decline == Decline::primitive)
        return refused(CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    if (!storage.error || !storage.active_rows)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    uint32_t cursor_ctas = 1;
    if (!cursor_window_ctas(context.device, &cursor_ctas))
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
    if (input.rows &&
        (storage.item_bytes < required.item_bytes || !storage.codes[0] ||
         !storage.codes[1] || !storage.rows[0] || !storage.rows[1] ||
         storage.scratch_bytes < required.scratch_bytes ||
         (required.scratch_bytes && !storage.scratch)))
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY;
    auto stream = static_cast<cudaStream_t>(context.stream);
    if (!input.rows) {
        if (cudaMemsetAsync(storage.error, 0, sizeof(uint32_t), stream) !=
                cudaSuccess ||
            cudaMemsetAsync(storage.active_rows, 0, sizeof(uint64_t),
                            stream) != cudaSuccess)
            return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
        if (launch_kernel(finish, 1, 1, stream, nullptr, 0,
                          code_limit(input.config.max_depth),
                          input.cancellation, storage.error,
                          storage.active_rows) != cudaSuccess)
            return refused(CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA);
        result->payload = {input.root,
                           input.config.max_depth,
                           cursor_ctas,
                           input.config.leaf_capacity,
                           nullptr,
                           nullptr,
                           0,
                           0,
                           0,
                           0,
                           {}};
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
    }
    const uint32_t levels = split_levels(input.rows, input.config.max_depth);
    auto* splits = static_cast<uint64_t*>(storage.scratch);
    auto* decreasing =
        reinterpret_cast<uint32_t*>(splits + (uint64_t{2} << levels));
    decltype(split_tables_residency)::Launch tables{};
    unsigned blocks = 0;
    if (const int failed = launch_shape(split_tables_residency,
                                        uint64_t{2} << levels, &tables,
                                        &blocks))
        return failed;
    if (blocks > 1 && cudaMemsetAsync(decreasing, 0, 2 * sizeof(uint32_t),
                                      stream) != cudaSuccess)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
    if (launch_kernel(tables.kernel, blocks, build_threads, stream,
                      input.root, levels, splits, decreasing, storage.error,
                      storage.active_rows) != cudaSuccess)
        return refused(CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA);
    decltype(initialize_residency)::Launch keys{};
    if (const int failed =
            launch_shape(initialize_residency, input.rows, &keys, &blocks))
        return failed;
    if (launch_kernel(keys.kernel, blocks, build_threads, stream, input,
                      code_limit(input.config.max_depth), splits, decreasing,
                      levels, storage.codes[0], storage.rows[0],
                      storage.error) != cudaSuccess)
        return refused(CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA);

    cugeo_geometry_cuda_primitive_request sort{};
    sort.struct_size = sizeof(sort);
    sort.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64;
    sort.count = input.rows;
    sort.input = {storage.codes[0], storage.item_bytes};
    sort.output = {storage.codes[1], storage.item_bytes};
    sort.values_input = {storage.rows[0], storage.item_bytes};
    sort.values_output = {storage.rows[1], storage.item_bytes};
    sort.begin_bit = 0;
    sort.end_bit = required.sort_end_bit;
    uint32_t selected = 0;
    const int status = cugeo_geometry_cuda_primitive_execute(
        &context, &sort, {storage.scratch, storage.scratch_bytes}, &selected);
    if (status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY || status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA) return status;
    if (status) return refused(status);
    if (launch_kernel(finish, 1, 1, stream, storage.codes[selected],
                      input.rows, code_limit(input.config.max_depth),
                      input.cancellation, storage.error,
                      storage.active_rows) != cudaSuccess)
        return refused(CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA);

    result->selected_buffer = selected;
    result->payload = {input.root,
                       input.config.max_depth,
                       cursor_ctas,
                       input.config.leaf_capacity,
                       storage.codes[selected],
                       storage.rows[selected],
                       required.persistent_bytes,
                       required.scratch_bytes,
                       0,
                       0,
                       {}};
    return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}

namespace {

constexpr uint64_t directory_alignment = 256;

uint32_t automatic_directory_level(uint64_t active_rows) noexcept {
    // About eight points per cell, 64..2048 cells per side.
    const double target = std::sqrt(
        static_cast<double>(active_rows ? active_rows : 1) / 8.0);
    uint32_t level = 6;
    while (level < directory_max_level &&
           static_cast<double>(uint64_t{1} << level) < target)
        ++level;
    return level;
}

__global__ void directory_offsets(const uint64_t* codes, uint64_t rows,
                                  uint32_t shift, uint64_t cells,
                                  uint64_t* offsets) {
    for (uint64_t cell = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         cell <= cells; cell += uint64_t(gridDim.x) * blockDim.x)
        offsets[cell] =
            cell == cells ? rows : lower_bound(codes, rows, cell << shift);
}

// Gathers each sorted point and verifies it against the tree: the same
// finite/in-root rule and Morton code the build applied (`initialize`).
__global__ void directory_points(const double* coordinates, uint64_t stride,
                                 const uint64_t* codes, const uint64_t* rows,
                                 uint64_t count, Bounds root,
                                 uint32_t max_depth, double* points,
                                 uint32_t* error) {
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < count; k += uint64_t(gridDim.x) * blockDim.x) {
        const auto row = rows[k];
        const double x = coordinates[stride * row];
        const double y = coordinates[stride * row + 1];
        points[2 * k] = x;
        points[2 * k + 1] = y;
        if (!(isfinite(x) && isfinite(y)) || x < root.xmin ||
            x > root.xmax || y < root.ymin || y > root.ymax ||
            morton_code(x, y, root, max_depth) != codes[k])
            atomicOr(error, uint32_t(directory_error_coordinates));
    }
}

}  // namespace

int directory_requirements(const Payload& payload, uint64_t active_rows,
                           uint32_t level,
                           DirectoryRequirements* requirements) noexcept {
    if (!requirements) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    *requirements = {};
    if (!valid_config({payload.max_depth, payload.leaf_capacity}) ||
        !payload.max_depth)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    if (!level)
        level = std::min(automatic_directory_level(active_rows),
                         payload.max_depth);
    if (level > payload.max_depth || level > directory_max_level)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    const uint64_t cells = uint64_t{1} << (2 * level);
    uint64_t points = 0;
    if (!checked_mul(active_rows, 2 * sizeof(double), &points))
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY;
    const uint64_t offsets = (cells + 1) * sizeof(uint64_t);
    const uint64_t points_offset =
        (offsets + directory_alignment - 1) / directory_alignment *
        directory_alignment;
    uint64_t bytes = 0;
    if (!checked_add(points_offset, points, &bytes))
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY;
    *requirements = {level, 0, offsets, points, bytes};
    return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}

int build_directory_async(const cugeo_geometry_cuda_primitive_context& context,
                          const Payload& payload, uint64_t active_rows,
                          const double* coordinates,
                          uint64_t coordinate_stride,
                          const DirectoryRequirements& requirements,
                          void* storage, uint64_t storage_bytes,
                          uint32_t* error, Directory* directory) noexcept {
    if (!directory) return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    *directory = {};
    DirectoryRequirements expected{};
    if (!error ||
        directory_requirements(payload, active_rows, requirements.level,
                               &expected) != CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK ||
        expected.level != requirements.level ||
        expected.bytes != requirements.bytes)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    // The tree's sorted arrays hold one entry per original row.
    const uint64_t original_rows =
        payload.logical_persistent_bytes / (2 * sizeof(uint64_t));
    if (!storage || storage_bytes < expected.bytes ||
        reinterpret_cast<uintptr_t>(storage) % directory_alignment ||
        coordinate_stride < 2 || active_rows > original_rows ||
        (active_rows &&
         (!coordinates || !payload.codes || !payload.rows ||
          coordinate_stride > (UINT64_MAX - 1) / original_rows)))
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID;
    auto stream = static_cast<cudaStream_t>(context.stream);
    if (cudaMemsetAsync(error, 0, sizeof(uint32_t), stream) != cudaSuccess)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
    auto* offsets = static_cast<uint64_t*>(storage);
    auto* points = reinterpret_cast<double*>(
        static_cast<uint8_t*>(storage) + (expected.bytes - expected.points_bytes));
    const uint64_t cells = uint64_t{1} << (2 * expected.level);
    const auto grid = [](uint64_t count) {
        return static_cast<unsigned>(
            std::min<uint64_t>(65535, (count + 255) / 256));
    };
    if (launch_kernel(directory_offsets, grid(cells + 1), 256, stream,
                      payload.codes, active_rows,
                      2 * (payload.max_depth - expected.level), cells,
                      offsets) != cudaSuccess)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
    if (active_rows &&
        launch_kernel(directory_points, grid(active_rows), 256, stream,
                      coordinates, coordinate_stride, payload.codes,
                      payload.rows, active_rows, payload.root,
                      payload.max_depth, points, error) != cudaSuccess)
        return CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA;
    *directory = {expected.level, 0, active_rows, offsets, points};
    return CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
}

}  // namespace cugeo_geometry_cuda::index::quadtree
