// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the single-query cursor and its page launch, the view check, the publication lifetime hooks, the cursor operations table and
// packed_str_cursor_operations.
// Does not own: the build (packed_str_build.cu) or the many-query batch
// (packed_str_batch.cu), which this table only references.

#include "cursor_grid.cuh"
#include "packed_str_internal.cuh"

#include <cooperative_groups.h>
#include <cub/block/block_scan.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cub/warp/warp_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace cugeo_geometry_cuda::index {
using namespace packed_str_detail;
namespace {

// ------------------------------------------------------------------------
// Single-query cursor: windowed depth-first traversal over a grid of up to
// `traversal_ctas` CTAs.
//
// The stack holds pending work in exact depth-first order (top = next). Each
// round pops a window of the top items, one per thread, tests them in
// parallel, and one scan over the window places the round's results:
//  * leaves in the window prefix that precedes the first internal node publish
//    their overlapping rows in window order (clipped to page capacity);
//  * every other item is replaced in place by its ordered children, or pushed
//    back unchanged as an already-tested leaf, so the stack stays in DFS
//    order.
// The published sequence and the visit totals are therefore identical to the
// sequential depth-first walk for any window size and grid width. A page ends
// at its capacity or, between rounds, at the work budget; where the budget
// ends it, the row it ends at depends on the window. While the stack fits one
// CTA's window, CTA 0 runs rounds alone and the other CTAs wait at one grid
// barrier; wider rounds span every CTA, exchange per-CTA scan totals through
// cursor storage and take two grid barriers each. Every loop condition is
// read from shared memory after a barrier and every CTA derives it from the
// same totals, so all block and grid collectives are reached uniformly.
//
// Stack bound: items are distinct nodes, so height h never holds more than
// its count(h) nodes, and with leaves at height zero the stack's heights are
// nondecreasing from the top. Height h gains items only in a round whose
// window holds nodes of height h + 1; every older item of height h is then
// above them, inside the window, and leaves the stack or is replaced by at
// most one item of height h (a leaf pushed back). After that round height h
// holds at most fanout items per window item. The stack therefore needs
// min(count(h), window * fanout) slots per height for the widest window a
// page of the view launches, 256 * PackedStrPayload::cursor_ctas items.

constexpr unsigned traversal_threads = cursor_threads;
constexpr unsigned traversal_ctas = cursor_max_ctas;

struct StackItem {
    std::uint64_t node;
    // Next unexamined slot of an already-tested overlapping leaf.
    std::uint32_t offset;
    // 1 when `node` is a tested overlapping leaf; 0 when untested.
    std::uint32_t active;
};

struct PackedStrCursorControl {
    CandidateBox query{};
    std::uint64_t generation = 0;
    std::uint64_t payload_token = 0;
    std::uint64_t depth = 0;
    std::uint64_t stack_slots = 0;
    std::uint64_t visited_nodes = 0;
    std::uint64_t visited_leaves = 0;
    std::uint64_t candidate_rows = 0;
    std::uint64_t pages = 0;
    std::uint64_t page_count = 0;
    std::uint32_t done = 0;
    std::uint32_t error = 0;
};

// Scan value of one window item, combined in window order: `candidates`
// counts only rows of leaves before the first internal node. No padding: a
// grid round copies every byte of each CTA's total through cursor storage.
struct Tally {
    std::uint64_t candidates;
    std::uint64_t pushes;
    std::uint64_t work;
    std::uint64_t internal;
};

struct Combine {
    __device__ Tally operator()(const Tally& a, const Tally& b) const {
        return {a.internal ? a.candidates : a.candidates + b.candidates,
                a.pushes + b.pushes, a.work + b.work, a.internal | b.internal};
    }
};

// Per-cursor grid exchange: the traversal state CTA 0 hands to the grid
// after rounds it ran alone, and each CTA's totals of a grid round.
struct GridExchange {
    std::uint64_t depth;
    std::uint64_t page;
    std::uint64_t work;
    std::uint64_t error;
    Tally tallies[traversal_ctas];
    std::uint64_t settled[traversal_ctas];
};

std::uint64_t round_up(std::uint64_t bytes) {
    return (bytes + alignment - 1) / alignment * alignment;
}

std::uint64_t cursor_exchange_offset() {
    return round_up(sizeof(PackedStrCursorControl));
}

std::uint64_t cursor_stack_offset() {
    return round_up(cursor_exchange_offset() + sizeof(GridExchange));
}

std::uint64_t cursor_stack_slots(const PackedStrPayload& payload) {
    const auto window =
        std::uint64_t{traversal_threads} * payload.cursor_ctas;
    const auto reach = multiply(window, packed_str_fanout);
    std::uint64_t slots = 0;
    packed_str_for_each_level_count(payload.active_rows, [&](std::uint64_t count) {
        slots += std::min(count, reach);
    });
    return slots;
}

CandidateCursorRequirements cursor_requirements(
    const CandidateIndexView& view) noexcept {
    if (view.kind != CandidateIndexKind::PackedStr ||
        !view.strategy_payload)
        return {};
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    try {
        return {cursor_stack_offset() + multiply(cursor_stack_slots(*payload),
                                                 sizeof(StackItem)),
                alignment};
    } catch (...) {
        return {};
    }
}

// Stack slots of storage sized by cursor_requirements.
std::uint64_t required_slots(CandidateCursorRequirements required) {
    return (required.bytes - cursor_stack_offset()) / sizeof(StackItem);
}

__global__ void initialize_cursor(PackedStrCursorControl* control,
                                  StackItem* stack,
                                  CandidateBox query,
                                  std::uint64_t generation,
                                  std::uint64_t payload_token,
                                  std::uint64_t root,
                                  std::uint64_t stack_slots,
                                  bool done) {
    // O(1) control-block setup only; next_page traverses.
    if (blockIdx.x || threadIdx.x) return;
    *control = {};
    control->query = query;
    control->generation = generation;
    control->payload_token = payload_token;
    control->stack_slots = stack_slots;
    control->done = done;
    if (!done) {
        stack[0] = {root, 0, 0};
        control->depth = 1;
    }
}

// Launched as one CTA, or as a cooperative grid of at most traversal_ctas
// co-resident CTAs.
__global__ void __launch_bounds__(traversal_threads)
    next_page(PackedStrPayload payload, std::uint64_t generation,
              PackedStrCursorControl* control, GridExchange* exchange,
              StackItem* stack, std::uint64_t* output,
              std::uint64_t capacity) {
    using Scan =
        cub::BlockScan<Tally, traversal_threads, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ union {
        typename Scan::TempStorage block;
        typename cub::WarpScan<Tally>::TempStorage warp;
        typename cub::WarpReduce<std::uint64_t>::TempStorage reduce;
    } scan;
    __shared__ CandidateBox query;
    __shared__ std::uint64_t depth;
    __shared__ std::uint64_t slots;
    __shared__ std::uint64_t page;
    __shared__ std::uint64_t work;
    __shared__ unsigned long long nodes;
    __shared__ unsigned long long leaves;
    __shared__ Tally grid_prior;
    __shared__ Tally grid_round;
    __shared__ unsigned error;

    const unsigned thread = threadIdx.x;
    const bool lead = !blockIdx.x;
    if (!thread) {
        if (lead) {
            control->page_count = 0;
            ++control->pages;
        }
        error = control->generation != generation ||
                        control->payload_token !=
                            reinterpret_cast<std::uint64_t>(
                                payload.publication)
                    ? 1u
                    : 0u;
        if (lead && error) control->error = error;
        query = control->query;
        depth = control->done ? 0 : control->depth;
        slots = control->stack_slots;
        page = 0;
        work = 0;
        nodes = 0;
        leaves = 0;
    }
    __syncthreads();
    const auto box = query;

    // CTA 0 runs rounds alone while one CTA covers the window (the other
    // CTAs wait at the hand-over barrier); wider rounds span the grid.
    bool grid = false;
    for (;;) {
        const auto stack_depth = depth;
        const auto page_rows = page;
        const bool stop = error || !stack_depth || page_rows >= capacity ||
                          work >= packed_str_work_per_slice;
        if ((lead || grid) && stop && (grid || gridDim.x == 1)) break;
        const bool wide = gridDim.x > 1 && stack_depth > traversal_threads;
        if (grid && !wide) {
            grid = false;
            continue;
        }
        if (!(lead || grid) || stop || wide != grid) {
            if (lead && !thread) {
                exchange->depth = stack_depth;
                exchange->page = page_rows;
                exchange->work = work;
                exchange->error = error;
            }
            cooperative_groups::this_grid().sync();
            if (!thread) {
                depth = exchange->depth;
                page = exchange->page;
                work = exchange->work;
                error = static_cast<unsigned>(exchange->error);
            }
            __syncthreads();
            grid = true;
            continue;
        }
        const auto lanes =
            std::uint64_t{traversal_threads} * (grid ? gridDim.x : 1);
        const auto window = stack_depth < lanes ? stack_depth : lanes;
        const auto lane =
            std::uint64_t{traversal_threads} * (grid ? blockIdx.x : 0) + thread;
        const bool has = lane < window;
        StackItem item{0, 0, 0};
        if (has) item = stack[stack_depth - 1 - lane];

        // 0: nothing, 1: leaf rows, 2: ordered children.
        unsigned kind = 0;
        unsigned visits = 0;
        unsigned leaf_hit = 0;
        unsigned tests = 0;
        std::uint32_t mask = 0;
        PackedStrNode node{};
        if (has) {
            node = payload.nodes[item.node];
            if (item.active) {
                kind = 1;
            } else {
                visits = 1;
                if (overlaps(box, node.bounds)) {
                    kind = node.leaf ? 1u : 2u;
                    leaf_hit = node.leaf ? 1u : 0u;
                }
            }
            if (kind == 1) {
                for (std::uint32_t slot = item.offset; slot < node.count;
                     ++slot) {
                    ++tests;
                    if (overlaps(box,
                                 payload.ordered_bounds[node.first + slot]))
                        mask |= 1u << slot;
                }
            }
        }
        const Tally mine{kind == 1 ? std::uint64_t(__popc(mask)) : 0,
                         kind == 1 ? std::uint64_t(mask != 0)
                                   : (kind == 2 ? node.count : 0),
                         std::uint64_t{visits} + tests,
                         std::uint64_t(kind == 2)};
        Tally prior{};
        Tally round{};
        // The scan's barriers order every stack read above before the writes
        // below, which may reuse the popped slots.
        Scan(scan.block).ExclusiveScan(mine, prior, Tally{}, Combine{}, round);
        if (grid) {
            static_assert(traversal_ctas <= 32, "one warp folds CTA totals");
            if (!thread) exchange->tallies[blockIdx.x] = round;
            cooperative_groups::this_grid().sync();
            if (thread < 32) {
                Tally share_prior{};
                cub::WarpScan<Tally>(scan.warp).ExclusiveScan(
                    thread < gridDim.x ? exchange->tallies[thread]
                                       : Tally{},
                    share_prior, Tally{}, Combine{}, round);
                if (thread == blockIdx.x) grid_prior = share_prior;
                if (!thread) grid_round = round;
            }
            __syncthreads();
            prior = Combine{}(grid_prior, prior);
            round = grid_round;
        }
        const bool eligible = kind == 1 && !prior.internal;
        const std::uint64_t candidates = eligible ? __popc(mask) : 0;
        const auto before = prior.candidates;
        const auto remaining = capacity - page_rows;
        const std::uint64_t emit =
            remaining > before
                ? (candidates < remaining - before ? candidates
                                                   : remaining - before)
                : 0;

        // Items that remain pending, in DFS order within this thread. The
        // scan gave every leaf with overlapping rows a position; those of
        // eligible leaves whose rows all publish (settled) are its first
        // ones (window order, nondecreasing candidate prefix), the top of
        // the new stack, so dropping them moves no other item.
        std::uint64_t push = 0;
        std::uint32_t resume = item.offset;
        if (kind == 1 && eligible) {
            if (emit < candidates) {
                push = 1;
                if (emit) {
                    auto bits = mask;
                    for (std::uint64_t i = 1; i < emit; ++i)
                        bits &= bits - 1;
                    resume = __ffs(bits);  // One past the last emitted slot.
                } else if (!item.active) {
                    resume = 0;
                }
            }
        } else if (kind == 1) {
            if (mask) {
                push = 1;
                if (!item.active) resume = 0;
            }
        } else if (kind == 2) {
            push = node.count;
        }
        const auto position = prior.pushes;
        const auto base = stack_depth - window;
        const auto top = base + round.pushes - 1;
        if (kind == 1 && push && top - position < slots) {
            stack[top - position] = {item.node, resume, 1};
        } else if (kind == 2) {
            for (std::uint32_t child = 0; child < node.count; ++child)
                if (top - position - child < slots)
                    stack[top - position - child] = {
                        payload.children[node.first + child], 0, 0};
        }
        if (emit) {
            auto bits = mask;
            const auto first = page_rows + before;
            for (std::uint64_t i = 0; i < emit; ++i) {
                const auto slot = __ffs(bits) - 1;
                bits &= bits - 1;
                output[first + i] = payload.ordered_rows[node.first + slot];
            }
        }
        if (visits) atomicAdd(&nodes, 1ull);
        if (leaf_hit) atomicAdd(&leaves, 1ull);
        std::uint64_t settled = __syncthreads_count(candidates && !push);
        if (grid) {
            if (!thread) exchange->settled[blockIdx.x] = settled;
            cooperative_groups::this_grid().sync();
            if (thread < 32)
                settled = cub::WarpReduce<std::uint64_t>(scan.reduce).Sum(
                    thread < gridDim.x ? exchange->settled[thread]
                                       : 0);
        }
        if (!thread) {
            const auto pushed = round.pushes - settled;
            if (pushed > slots - base) {
                error = 2;
            } else {
                depth = base + pushed;
                page = page_rows + (round.candidates < remaining
                                        ? round.candidates
                                        : remaining);
            }
            work += round.work;
        }
        __syncthreads();
    }

    if (!thread) {
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &control->visited_nodes),
                  nodes);
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &control->visited_leaves),
                  leaves);
    }
    if (lead && !thread && error != 1) {
        control->depth = depth;
        control->page_count = page;
        control->candidate_rows += page;
        if (error) control->error = error;
        control->done = !error && !depth;
    }
}

CandidateStatus initialize(const CandidateIndexView& view, CandidateBox query,
                           void* storage, std::uint64_t storage_bytes,
                           void* stream_value) noexcept {
    if (!valid_view(view)) return CandidateStatus::BadView;
    if (!std::isfinite(query.xmin) || !std::isfinite(query.ymin) ||
        !std::isfinite(query.xmax) || !std::isfinite(query.ymax) ||
        query.xmin > query.xmax || query.ymin > query.ymax)
        return CandidateStatus::BadQuery;
    const auto required = cursor_requirements(view);
    if (!required.bytes || storage_bytes < required.bytes ||
        !aligned_pointer(storage, required.alignment))
        return CandidateStatus::Capacity;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    if (current_cuda_identity(payload->cuda_context, payload->device, stream_value) !=
            CudaIdentity::matches ||
        !device_pointer(storage, payload->device))
        return CandidateStatus::BadView;
    const cugeo_geometry_cuda_primitive_span cursor_span{storage, required.bytes};
    const cugeo_geometry_cuda_primitive_span index_span{
        const_cast<void*>(payload->retained_base), view.retained_bytes};
    if (overlap(cursor_span, index_span)) return CandidateStatus::BadView;
    auto* control = static_cast<PackedStrCursorControl*>(storage);
    auto* stack = reinterpret_cast<StackItem*>(
        static_cast<std::uint8_t*>(storage) + cursor_stack_offset());
    const bool empty = !payload->node_count;
    const auto stream = static_cast<cudaStream_t>(stream_value);
    if (cursor_grid_detail::launch_cursor_kernel(
            initialize_cursor, cursor_grid_detail::initialization_ctas(), 1,
            stream, control, stack, query, view.generation,
            reinterpret_cast<std::uint64_t>(payload->publication),
            payload->root, required_slots(required), empty) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        return CandidateStatus::DeviceError;
    return CandidateStatus::Success;
}

CandidateStatus next(const CandidateIndexView& view, void* storage,
                     std::uint64_t storage_bytes, std::uint64_t* output,
                     std::uint64_t capacity, std::uint64_t* output_count,
                     void* stream_value) noexcept {
    if (output_count) *output_count = 0;
    if (!valid_view(view)) return CandidateStatus::BadView;
    const auto required = cursor_requirements(view);
    if (!capacity || !required.bytes || storage_bytes < required.bytes ||
        !storage || !output || !output_count)
        return CandidateStatus::Capacity;
    if (capacity > UINT64_MAX / sizeof(std::uint64_t))
        return CandidateStatus::Capacity;
    auto stream = static_cast<cudaStream_t>(stream_value);
    auto* control = static_cast<PackedStrCursorControl*>(storage);
    auto* stack = reinterpret_cast<StackItem*>(
        static_cast<std::uint8_t*>(storage) + cursor_stack_offset());
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    if (current_cuda_identity(payload->cuda_context, payload->device, stream_value) !=
            CudaIdentity::matches ||
        !device_pointer(storage, payload->device) ||
        !device_pointer(output, payload->device))
        return CandidateStatus::BadView;
    const cugeo_geometry_cuda_primitive_span cursor_span{storage, required.bytes};
    const cugeo_geometry_cuda_primitive_span output_span{
        output, capacity * sizeof(std::uint64_t)};
    const cugeo_geometry_cuda_primitive_span index_span{
        const_cast<void*>(payload->retained_base), view.retained_bytes};
    if (overlap(cursor_span, output_span) ||
        overlap(cursor_span, index_span) ||
        overlap(output_span, index_span))
        return CandidateStatus::BadView;
    auto* exchange = reinterpret_cast<GridExchange*>(
        static_cast<std::uint8_t*>(storage) + cursor_exchange_offset());
    const auto ctas = cursor_grid_detail::page_grid_ctas(
        next_page, payload->device, required_slots(required),
        payload->cursor_ctas);
    const auto launched = cursor_grid_detail::launch_cursor_kernel(
        next_page, ctas, traversal_threads, stream, *payload,
        view.generation, control, exchange, stack, output, capacity);
    PackedStrCursorControl host{};
    if (launched != cudaSuccess ||
        cudaMemcpyAsync(&host, control, sizeof(host), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        return CandidateStatus::DeviceError;
    // 1: stale view identity (fail closed as BadView); 2: stack overflow,
    // an internal invariant failure reported like the quadtree's.
    if (host.error == 1) return CandidateStatus::BadView;
    if (host.error) return CandidateStatus::DeviceError;
    if (host.page_count > capacity) return CandidateStatus::DeviceError;
    *output_count = host.page_count;
    if (host.done) return CandidateStatus::Done;
    return host.page_count ? CandidateStatus::Success
                           : CandidateStatus::Progress;
}

CandidateStatus cursor_telemetry(const CandidateIndexView& view,
                                 const void* storage,
                                 std::uint64_t storage_bytes,
                                 CandidateTelemetry* telemetry,
                                 void* stream_value) noexcept {
    if (!valid_view(view) || !telemetry) return CandidateStatus::BadView;
    const auto required = cursor_requirements(view);
    if (storage_bytes < required.bytes || !storage)
        return CandidateStatus::Capacity;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    if (current_cuda_identity(payload->cuda_context, payload->device, stream_value) !=
            CudaIdentity::matches ||
        !device_pointer(storage, payload->device))
        return CandidateStatus::BadView;
    const cugeo_geometry_cuda_primitive_span cursor_span{const_cast<void*>(storage),
                                           required.bytes};
    const cugeo_geometry_cuda_primitive_span index_span{
        const_cast<void*>(payload->retained_base), view.retained_bytes};
    if (overlap(cursor_span, index_span)) return CandidateStatus::BadView;
    auto stream = static_cast<cudaStream_t>(stream_value);
    PackedStrCursorControl host{};
    if (cudaMemcpyAsync(&host, storage, sizeof(host), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        return CandidateStatus::DeviceError;
    CandidateTelemetry candidate{};
    candidate.build = payload->build;
    candidate.traversal.visited_nodes = host.visited_nodes;
    candidate.traversal.visited_leaves = host.visited_leaves;
    candidate.traversal.candidate_rows = host.candidate_rows;
    candidate.traversal.pages = host.pages;
    *telemetry = candidate;
    if (host.error == 1) return CandidateStatus::BadView;
    if (host.error) return CandidateStatus::DeviceError;
    return host.done ? CandidateStatus::Done : CandidateStatus::Success;
}

bool retain(const CandidateIndexView& view) noexcept {
    if (!valid_view(view)) return false;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    return retain_publication(const_cast<PackedStrPublication*>(
        static_cast<const PackedStrPublication*>(payload->publication)));
}

void release(const CandidateIndexView& view) noexcept {
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    release_publication(const_cast<PackedStrPublication*>(
        static_cast<const PackedStrPublication*>(payload->publication)));
}

const CandidateCursorOperations operations{
    cursor_requirements, initialize, next, cursor_telemetry, destroy,
    &batch_operations};

}  // namespace

namespace packed_str_detail {

bool valid_view(const CandidateIndexView& view) {
    if (view.kind != CandidateIndexKind::PackedStr ||
        !view.strategy_payload ||
        view.operations != packed_str_cursor_operations())
        return false;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    const auto* publication =
        static_cast<const PackedStrPublication*>(payload->publication);
    return publication && &publication->payload == payload &&
           publication->references.load(std::memory_order_acquire) != 0 &&
           publication->owner.retain && publication->owner.release &&
           payload->cuda_context && payload->device >= 0 &&
           payload->cursor_ctas >= 1 &&
           payload->cursor_ctas <= traversal_ctas &&
           payload->original_rows == view.original_rows &&
           payload->active_rows == view.active_rows &&
           payload->active_rows <= payload->physical_rows &&
           payload->physical_rows <= payload->original_rows &&
           payload->build.selected == CandidateIndexKind::PackedStr &&
           payload->build.view_generation == view.generation &&
           payload->build.original_rows == view.original_rows &&
           payload->build.active_rows == view.active_rows &&
           payload->build.retained_bytes == view.retained_bytes &&
           (!view.retained_bytes || payload->retained_base) &&
           (!payload->node_count ||
            (payload->nodes && payload->ordered_bounds &&
             payload->ordered_rows && payload->root < payload->node_count));
}

void destroy(const CandidateIndexView& view, void*, std::uint64_t,
             void* stream_value) noexcept {
    if (!valid_view(view)) return;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    if (current_cuda_identity(payload->cuda_context, payload->device, stream_value) ==
        CudaIdentity::matches)
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream_value));
}

const CandidateViewLifetime lifetime{retain, release};

CandidateStatus cursor_grid_ctas(std::int32_t device,
                                 std::uint32_t* ctas) noexcept {
    return cursor_grid_detail::cursor_window_ctas(next_page, device, ctas)
               ? CandidateStatus::Success
               : CandidateStatus::DeviceError;
}

}  // namespace packed_str_detail


const CandidateCursorOperations* packed_str_cursor_operations() noexcept {
    return &operations;
}

}  // namespace cugeo_geometry_cuda::index
