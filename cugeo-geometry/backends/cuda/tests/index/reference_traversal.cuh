// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// TEST-ONLY ORACLE: sequential single-thread models of the packed STR and
// quadtree candidate traversals. For each query a model publishes the ordered
// candidate row sequence and its count; the traversal differential requires
// the provider's single-query and batch cursors to publish that same sequence
// in that order. A model's sequence is not its own completeness proof: the
// differential checks it separately against a brute-force filter over the
// input boxes (equal for packed STR, a superset for the quadtree, which
// publishes whole leaves). The models also count visited nodes and leaves;
// the differential compares the quadtree's counts with the quadtree
// single-query cursor's once that cursor is done, as
// contracts/quadtree-candidate-index.md states. Never link this into the
// provider: `<<<1, 1>>>` here walks the whole tree in one thread.

#include "index/packed_str.h"
#include "index/quadtree.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cugeo_geometry_cuda::index::legacy {

struct Result {
    std::vector<std::uint64_t> rows;
    std::uint64_t visited_nodes = 0;
    std::uint64_t visited_leaves = 0;
    std::uint64_t candidate_rows = 0;
};

inline void check_legacy(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

// ---------------------------------------------------------------- packed STR

namespace str {

__device__ inline bool present(CandidateBox box) {
    return box.xmin <= box.xmax && box.ymin <= box.ymax;
}

__device__ inline bool overlaps(CandidateBox a, CandidateBox b) {
    return present(a) && present(b) && a.xmin <= b.xmax &&
           a.xmax >= b.xmin && a.ymin <= b.ymax && a.ymax >= b.ymin;
}

struct Control {
    CandidateBox query{};
    std::uint64_t generation = 0;
    std::uint64_t payload_token = 0;
    std::uint64_t depth = 0;
    std::uint64_t active_leaf = UINT64_MAX;
    std::uint64_t leaf_offset = 0;
    std::uint64_t visited_nodes = 0;
    std::uint64_t visited_leaves = 0;
    std::uint64_t candidate_rows = 0;
    std::uint64_t pages = 0;
    std::uint64_t page_count = 0;
    std::uint32_t done = 0;
    std::uint32_t error = 0;
};

__global__ void initialize_cursor(Control* control, std::uint64_t* stack,
                                  CandidateBox query,
                                  std::uint64_t generation,
                                  std::uint64_t payload_token,
                                  std::uint64_t root, bool done) {
    if (blockIdx.x || threadIdx.x) return;
    *control = {};
    control->query = query;
    control->generation = generation;
    control->payload_token = payload_token;
    control->active_leaf = UINT64_MAX;
    control->done = done;
    if (!done) {
        stack[0] = root;
        control->depth = 1;
    }
}

// Sequential model of the packed STR cursor `next_page`: one thread walks
// the stack depth first and pages out every leaf row whose box meets the query.
__global__ void next_page(PackedStrPayload payload, std::uint64_t generation,
                          Control* control, std::uint64_t* stack,
                          std::uint64_t* output, std::uint64_t capacity) {
    if (blockIdx.x || threadIdx.x) return;
    control->page_count = 0;
    ++control->pages;
    if (control->generation != generation ||
        control->payload_token !=
            reinterpret_cast<std::uint64_t>(payload.publication)) {
        control->error = 1;
        return;
    }
    auto work = std::uint64_t{4096};
    while (!control->done && control->page_count < capacity && work) {
        if (control->active_leaf != UINT64_MAX) {
            const auto& leaf = payload.nodes[control->active_leaf];
            while (control->leaf_offset < leaf.count &&
                   control->page_count < capacity && work) {
                const auto ordered = leaf.first + control->leaf_offset++;
                --work;
                if (overlaps(control->query,
                             payload.ordered_bounds[ordered])) {
                    output[control->page_count++] =
                        payload.ordered_rows[ordered];
                    ++control->candidate_rows;
                }
            }
            if (control->leaf_offset == leaf.count) {
                control->active_leaf = UINT64_MAX;
                control->leaf_offset = 0;
            }
            continue;
        }
        if (!control->depth) {
            control->done = 1;
            break;
        }
        const auto node_id = stack[--control->depth];
        --work;
        ++control->visited_nodes;
        const auto& node = payload.nodes[node_id];
        if (!overlaps(control->query, node.bounds)) continue;
        if (node.leaf) {
            control->active_leaf = node_id;
            control->leaf_offset = 0;
            ++control->visited_leaves;
            continue;
        }
        if (control->depth + node.count > payload.stack_slots) {
            control->error = 2;
            break;
        }
        for (std::uint32_t i = node.count; i; --i)
            stack[control->depth++] = payload.children[node.first + i - 1];
    }
}

// Enumerates one query to completion with the sequential model. The payload is
// the published immutable payload of a packed STR view.
inline Result enumerate(const PackedStrPayload& payload,
                        std::uint64_t generation, CandidateBox query,
                        cudaStream_t stream = nullptr) {
    Result result;
    Control* control = nullptr;
    std::uint64_t* stack = nullptr;
    std::uint64_t* output = nullptr;
    constexpr std::uint64_t capacity = 1 << 16;
    check_legacy(cudaMalloc(&control, sizeof(Control)));
    check_legacy(cudaMalloc(
        &stack, sizeof(std::uint64_t) * (payload.stack_slots + 1)));
    check_legacy(cudaMalloc(&output, sizeof(std::uint64_t) * capacity));
    initialize_cursor<<<1, 1, 0, stream>>>(
        control, stack, query, generation,
        reinterpret_cast<std::uint64_t>(payload.publication), payload.root,
        !payload.node_count);
    check_legacy(cudaGetLastError());
    std::vector<std::uint64_t> page(capacity);
    for (;;) {
        next_page<<<1, 1, 0, stream>>>(payload, generation, control, stack,
                                       output, capacity);
        check_legacy(cudaGetLastError());
        Control host{};
        check_legacy(cudaMemcpyAsync(&host, control, sizeof(host),
                                     cudaMemcpyDeviceToHost, stream));
        check_legacy(cudaStreamSynchronize(stream));
        if (host.error) throw std::runtime_error("legacy STR oracle error");
        if (host.page_count) {
            check_legacy(cudaMemcpyAsync(
                page.data(), output, host.page_count * sizeof(std::uint64_t),
                cudaMemcpyDeviceToHost, stream));
            check_legacy(cudaStreamSynchronize(stream));
            result.rows.insert(result.rows.end(), page.begin(),
                               page.begin() + host.page_count);
        }
        if (host.done) {
            result.visited_nodes = host.visited_nodes;
            result.visited_leaves = host.visited_leaves;
            result.candidate_rows = host.candidate_rows;
            break;
        }
    }
    cudaFree(output);
    cudaFree(stack);
    cudaFree(control);
    return result;
}

}  // namespace str

// ------------------------------------------------------------------ quadtree

namespace qt {

using namespace cugeo_geometry_cuda::index::quadtree;

// Sequential model of the quadtree walk: one thread visits Morton cells depth
// first in prefix order, skips cells the query misses or that hold no rows,
// and publishes every row of each remaining leaf cell.
__device__ inline void next_subtree(Cursor& cursor) noexcept {
    if (cursor.depth == 0) {
        cursor.status = CursorStatus::done;
        return;
    }
    while (cursor.depth) {
        const uint32_t child = uint32_t(cursor.prefix & 3u);
        if (child != 3u) {
            ++cursor.prefix;
            return;
        }
        cursor.prefix = geometry::morton_code::parent(cursor.prefix);
        --cursor.depth;
    }
    cursor.status = CursorStatus::done;
}

__device__ inline void descend(Cursor& cursor) noexcept {
    cursor.prefix = geometry::morton_code::child(cursor.prefix, 0);
    ++cursor.depth;
}

__device__ inline BatchResult enumerate(const DeviceView& view,
                                        uint64_t work_budget,
                                        uint64_t* output_rows,
                                        uint64_t output_capacity,
                                        Cursor& cursor) noexcept {
    BatchTelemetry telemetry{};
    if (!output_capacity || !work_budget || !output_rows)
        return {CursorStatus::invalid_capacity, telemetry};
    if (cursor.status != CursorStatus::active)
        return {cursor.status, telemetry};

    if (!cursor.initialized) {
        cursor.prefix = 0;
        cursor.depth = 0;
        cursor.range_begin = 0;
        cursor.range_end = view.active_rows;
        cursor.position = 0;
        cursor.initialized = 1;
        cursor.leaf_active = 0;
        if (!cursor.range_end) {
            cursor.status = CursorStatus::done;
            return {CursorStatus::done, telemetry};
        }
    }

    while (cursor.status == CursorStatus::active &&
           telemetry.consumed_work < work_budget &&
           telemetry.emitted < output_capacity) {
        if (cursor.leaf_active) {
            if (cursor.position < cursor.range_end) {
                output_rows[telemetry.emitted++] = view.rows[cursor.position++];
                ++telemetry.candidates;
                ++telemetry.consumed_work;
                continue;
            }
            cursor.leaf_active = 0;
            next_subtree(cursor);
            continue;
        }

        ++telemetry.visited_nodes;
        ++telemetry.consumed_work;
        const auto node_bounds =
            node_grid_bounds(cursor.prefix, cursor.depth, view.max_depth);
        if (!overlaps(node_bounds, cursor.query)) {
            next_subtree(cursor);
            continue;
        }

        const auto code_range = geometry::morton_code::prefix_range(
            cursor.prefix, cursor.depth, view.max_depth);
        const uint64_t begin_code = code_range.first;
        const uint64_t end_code = code_range.last + 1;
        cursor.range_begin =
            lower_bound(view.codes, view.active_rows, begin_code);
        cursor.range_end = lower_bound(view.codes, view.active_rows, end_code);
        if (cursor.range_begin == cursor.range_end) {
            next_subtree(cursor);
            continue;
        }

        const uint64_t count = cursor.range_end - cursor.range_begin;
        if (count <= view.leaf_capacity || cursor.depth == view.max_depth) {
            ++telemetry.visited_leaves;
            cursor.position = cursor.range_begin;
            cursor.leaf_active = 1;
            continue;
        }
        descend(cursor);
    }

    return {cursor.status, telemetry};
}

struct State {
    Cursor cursor;
    BatchResult last;
    BatchTelemetry cumulative;
};

__global__ void initialize(DeviceView view, Bounds query, State* state) {
    if (blockIdx.x || threadIdx.x) return;
    *state = {};
    state->cursor = make_cursor(view, query);
}

__global__ void advance(DeviceView view, uint64_t* output,
                        uint64_t capacity, State* state) {
    if (blockIdx.x || threadIdx.x) return;
    auto batch = enumerate(view, 64, output, capacity, state->cursor);
    state->cumulative.visited_nodes += batch.telemetry.visited_nodes;
    state->cumulative.visited_leaves += batch.telemetry.visited_leaves;
    state->cumulative.candidates += batch.telemetry.candidates;
    state->last = batch;
}

inline Result enumerate_all(const DeviceView& view, Bounds query,
                            cudaStream_t stream = nullptr) {
    Result result;
    State* state = nullptr;
    uint64_t* output = nullptr;
    constexpr uint64_t capacity = 1 << 16;
    check_legacy(cudaMalloc(&state, sizeof(State)));
    check_legacy(cudaMalloc(&output, sizeof(uint64_t) * capacity));
    initialize<<<1, 1, 0, stream>>>(view, query, state);
    check_legacy(cudaGetLastError());
    std::vector<uint64_t> page(capacity);
    for (;;) {
        advance<<<1, 1, 0, stream>>>(view, output, capacity, state);
        check_legacy(cudaGetLastError());
        State host{};
        check_legacy(cudaMemcpyAsync(&host, state, sizeof(host),
                                     cudaMemcpyDeviceToHost, stream));
        check_legacy(cudaStreamSynchronize(stream));
        const auto emitted = host.last.telemetry.emitted;
        if (emitted) {
            check_legacy(cudaMemcpyAsync(page.data(), output,
                                         emitted * sizeof(uint64_t),
                                         cudaMemcpyDeviceToHost, stream));
            check_legacy(cudaStreamSynchronize(stream));
            result.rows.insert(result.rows.end(), page.begin(),
                               page.begin() + emitted);
        }
        if (host.last.status == CursorStatus::active) continue;
        if (host.last.status != CursorStatus::done)
            throw std::runtime_error("legacy quadtree oracle error");
        result.visited_nodes = host.cumulative.visited_nodes;
        result.visited_leaves = host.cumulative.visited_leaves;
        result.candidate_rows = host.cumulative.candidates;
        break;
    }
    cudaFree(output);
    cudaFree(state);
    return result;
}

}  // namespace qt

}  // namespace cugeo_geometry_cuda::index::legacy
