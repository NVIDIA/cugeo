// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the single-query cursor and its page launch with its test hooks, the
// candidate-view checks, the payload lifetime hooks, the cursor operations
// table and make_candidate_view.
// Does not own: the build (quadtree_build.cu) or the many-query batch
// (quadtree_batch.cu), which this table only references.

#include "cursor_grid.cuh"
#include "quadtree_internal.cuh"

#include <cooperative_groups.h>
#include <cub/block/block_scan.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <cub/warp/warp_scan.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>

namespace cugeo_geometry_cuda::index::quadtree {

DeviceView device_view(const CandidateIndexView& view) noexcept {
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    if (!payload) return {};
    return {payload->root,
            payload->max_depth,
            0,
            payload->leaf_capacity,
            view.active_rows,
            payload->codes,
            payload->rows};
}

bool valid_payload(const CandidateIndexView& view) noexcept {
    if (view.kind != CandidateIndexKind::Quadtree ||
        view.active_rows > view.original_rows)
        return false;
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    if (!payload || !payload->cursor_ctas ||
        payload->cursor_ctas > cursor_max_ctas ||
        !finite_bounds(payload->root) ||
        !valid_config({payload->max_depth, payload->leaf_capacity}) ||
        !payload->owner.state || !payload->owner.retain ||
        !payload->owner.release || !payload->owner.validate ||
        (view.original_rows && (!payload->codes || !payload->rows)))
        return false;
    const auto& directory = payload->directory;
    if (directory.level &&
        (directory.reserved || directory.level > payload->max_depth ||
         directory.level > directory_max_level || !directory.offsets ||
         directory.active_rows != view.active_rows ||
         (view.active_rows && !directory.points)))
        return false;
    uint64_t item_bytes = 0;
    uint64_t expected_logical = 0;
    return checked_mul(view.original_rows, sizeof(uint64_t), &item_bytes) &&
           checked_mul(item_bytes, 2, &expected_logical) &&
           expected_logical == payload->logical_persistent_bytes &&
           payload->retained_bytes == view.retained_bytes &&
           payload->retained_bytes >= payload->logical_persistent_bytes &&
           payload->build_peak_bytes >= payload->retained_bytes &&
           payload->build_peak_bytes >= payload->build_scratch_bytes &&
           valid_view(device_view(view));
}

bool device_allocation(const void* pointer) noexcept {
    if (!pointer) return false;
    int device = -1;
    cudaPointerAttributes attributes{};
    return cudaGetDevice(&device) == cudaSuccess &&
           cudaPointerGetAttributes(&attributes, pointer) == cudaSuccess &&
           (attributes.type == cudaMemoryTypeDevice ||
            attributes.type == cudaMemoryTypeManaged) &&
           (attributes.type == cudaMemoryTypeManaged ||
            attributes.device == device);
}

namespace {

// ------------------------------------------------------------------------
// Single-query cursor: windowed depth-first traversal over a grid of up to
// `traversal_ctas` CTAs.
//
// The stack holds pending work in exact depth-first (ascending Morton) order
// (top = next): untested cells carry their parent's sorted-code range as a
// search window, and tested overlapping leaves carry their remaining row
// range. Each round pops a window of the top items, one per thread, tests
// them in parallel, and one scan over the window places the round's results:
//  * leaves in the window prefix that precedes the first internal cell
//    publish their rows in window order (clipped to page capacity; each CTA
//    copies its own leaves' rows cooperatively, so one huge leaf is not
//    serialized);
//  * every other item is replaced in place by its four ordered children, or
//    pushed back as a leaf with its unpublished rows, so the stack stays in
//    depth-first order.
// The published sequence and the visit totals are therefore identical to the
// sequential depth-first walk for any window size and grid width. A page ends
// at its capacity or, between rounds, at the work quantum; where the quantum
// ends it, the row it ends at depends on the window. While the window fits
// one CTA, CTA 0 runs rounds alone and the other CTAs wait at one grid
// barrier; wider rounds span every CTA, exchange per-CTA scan totals through
// cursor storage and take two grid barriers each. Every loop condition is
// read from shared memory after a barrier and every CTA derives it from the
// same totals, so all block and grid collectives are reached uniformly.
//
// Stack bound: the window is shrunk so a round can never leave more than
// `slots - reserve` items; when it reaches one item the traversal is exactly
// sequential DFS, which grows by at most 3 per level (< reserve) above the
// depth it started from. Hence the stack never exceeds `slots`.

constexpr unsigned traversal_threads = cursor_threads;
constexpr unsigned traversal_ctas = cursor_max_ctas;
constexpr uint64_t traversal_window =
    uint64_t{traversal_threads} * traversal_ctas;
// Node visits plus emitted rows one page may consume before returning
// Progress; checked between rounds.
constexpr uint64_t default_work_quantum = uint64_t{1} << 16;
// Test hook only (testing::set_cursor_work_quantum); captured per cursor.
std::atomic<uint64_t> traversal_work_quantum{default_work_quantum};
constexpr uint64_t control_alignment = 256;

struct StackItem {
    uint64_t prefix;
    // Untested: parent's code range (search window). Active leaf: remaining
    // unpublished rows.
    uint64_t begin;
    uint64_t end;
    uint32_t depth;
    uint32_t active;
};

struct TraversalControl {
    GridBounds query;
    uint64_t depth;
    uint64_t slots;
    uint64_t work_quantum;
    BatchResult last;
    BatchTelemetry cumulative;
    uint64_t pages;
    CursorStatus status;
    // Rounds that spanned the grid, summed over pages and saturated; read
    // only by testing::cursor_grid_rounds.
    uint32_t grid_rounds;
};

// Scan value of one window item, combined in window order: `candidates`
// counts only rows of leaves before the first internal cell. No padding: a
// grid round copies every byte of each CTA's total through cursor storage.
// A round's counters are bounded by four children per window item.
static_assert(4 * traversal_window <= UINT32_MAX);
struct Tally {
    uint64_t candidates;
    uint32_t pushes;
    uint32_t visits;
    uint32_t leaves;
    uint32_t internal;
};

struct Combine {
    __device__ Tally operator()(const Tally& a, const Tally& b) const {
        return {a.internal ? a.candidates : a.candidates + b.candidates,
                a.pushes + b.pushes, a.visits + b.visits, a.leaves + b.leaves,
                a.internal | b.internal};
    }
};

// Per-cursor grid exchange: the traversal state CTA 0 hands to the grid
// after rounds it ran alone, and each CTA's totals of a grid round.
struct GridExchange {
    uint64_t depth;
    uint64_t page;
    uint64_t nodes;
    uint64_t leaves;
    uint64_t overflow;
    Tally tallies[traversal_ctas];
    uint64_t settled[traversal_ctas];
};

__host__ __device__ uint64_t reserve_slots(uint32_t max_depth) noexcept {
    return 3 * (uint64_t{max_depth} + 1) + 1;
}

uint64_t round_up(uint64_t bytes) noexcept {
    return (bytes + control_alignment - 1) / control_alignment *
           control_alignment;
}

uint64_t exchange_offset() noexcept {
    return round_up(sizeof(TraversalControl));
}

uint64_t stack_offset() noexcept {
    return round_up(exchange_offset() + sizeof(GridExchange));
}

// Room for the smallest of: four children of every item of the device's
// widest window on each level; every cell the tree can hold on the stack
// (stack items are disjoint cells, each a child of an expanded internal
// cell, and one level holds at most active_rows / (leaf_capacity + 1)
// internal cells); and eight windows of the widest grid. Any size is safe,
// as the window shrinks to the room left. Eight windows keep wide queries at
// full window width while storage stays near 1 MiB: on GB10, cursor storage
// of 2 MiB or more slowed narrow queries over a 6M-point tree by a third.
uint64_t stack_slots(const Payload& payload, uint64_t active_rows) noexcept {
    const auto window = uint64_t{traversal_threads} * payload.cursor_ctas;
    const auto window_bound =
        std::min(traversal_window * 8,
                 4 * window * (uint64_t{payload.max_depth} + 1));
    const auto per_level =
        active_rows / (payload.leaf_capacity == UINT64_MAX
                           ? payload.leaf_capacity
                           : payload.leaf_capacity + 1);
    uint64_t internal = 0;
    for (uint32_t level = 0; level < payload.max_depth; ++level)
        internal = std::min(
            window_bound,
            internal + std::min(per_level, uint64_t{1} << (2 * level)));
    return reserve_slots(payload.max_depth) +
           std::min(window_bound, 4 * internal);
}

__device__ bool add_counter(uint64_t* total, uint64_t value) {
    if (value > UINT64_MAX - *total) return false;
    *total += value;
    return true;
}

__global__ void initialize_strategy_cursor(DeviceView view, Bounds query,
                                           uint64_t slots,
                                           uint64_t work_quantum,
                                           TraversalControl* control,
                                           StackItem* stack) {
    // O(1) control-block setup only; advance_strategy_cursor traverses.
    if (blockIdx.x || threadIdx.x) return;
    const auto cursor = make_cursor(view, query);
    *control = {};
    control->query = cursor.query;
    control->status = cursor.status;
    control->slots = slots;
    control->work_quantum = work_quantum;
    if (cursor.status == CursorStatus::active) {
        stack[0] = {0, 0, view.active_rows, 0, 0};
        control->depth = 1;
    }
}

// Launched as one CTA, or as a cooperative grid of at most traversal_ctas
// co-resident CTAs.
__global__ void __launch_bounds__(traversal_threads)
    advance_strategy_cursor(DeviceView view, uint64_t* output_rows,
                            uint64_t output_capacity,
                            TraversalControl* control, GridExchange* exchange,
                            StackItem* stack) {
    using Scan =
        cub::BlockScan<Tally, traversal_threads, cub::BLOCK_SCAN_WARP_SCANS>;
    __shared__ union {
        typename Scan::TempStorage block;
        typename cub::WarpScan<Tally>::TempStorage warp;
        typename cub::WarpReduce<uint64_t>::TempStorage reduce;
    } scan;
    __shared__ uint64_t before_of[traversal_threads];
    __shared__ uint64_t begin_of[traversal_threads];
    __shared__ GridBounds query;
    __shared__ uint64_t depth;
    __shared__ uint64_t slots;
    __shared__ uint64_t page;
    __shared__ uint64_t work_quantum;
    __shared__ uint64_t nodes;
    __shared__ uint64_t leaves;
    __shared__ Tally grid_prior;
    __shared__ Tally grid_round;
    __shared__ unsigned overflow;
    __shared__ unsigned grid_rounds;
    __shared__ CursorStatus status;

    const unsigned thread = threadIdx.x;
    const bool lead = !blockIdx.x;
    if (!thread) {
        query = control->query;
        depth = control->depth;
        slots = control->slots;
        status = control->status;
        work_quantum = control->work_quantum;
        page = 0;
        nodes = 0;
        leaves = 0;
        overflow = 0;
        grid_rounds = 0;
    }
    __syncthreads();
    const auto reserve = reserve_slots(view.max_depth);

    // CTA 0 runs rounds alone while one CTA covers the window (the other
    // CTAs wait at the hand-over barrier); wider rounds span the grid.
    bool spread = false;
    for (;;) {
        const auto stack_depth = depth;
        const auto page_rows = page;
        // Work consumed so far: node visits plus published rows.
        const bool stop = status != CursorStatus::active || overflow ||
                          !stack_depth || page_rows >= output_capacity ||
                          nodes + page_rows >= work_quantum;
        if ((lead || spread) && stop && (spread || gridDim.x == 1)) break;
        const uint64_t headroom = slots - reserve > stack_depth
                                      ? (slots - reserve - stack_depth) / 3
                                      : 0;
        const uint64_t room = headroom ? headroom : 1;
        const uint64_t frontier = stack_depth < room ? stack_depth : room;
        const bool wide = gridDim.x > 1 && frontier > traversal_threads;
        if (spread && !wide) {
            spread = false;
            continue;
        }
        if (!(lead || spread) || stop || wide != spread) {
            if (lead && !thread) {
                exchange->depth = stack_depth;
                exchange->page = page_rows;
                exchange->nodes = nodes;
                exchange->leaves = leaves;
                exchange->overflow = overflow;
            }
            cooperative_groups::this_grid().sync();
            if (!thread) {
                depth = exchange->depth;
                page = exchange->page;
                nodes = exchange->nodes;
                leaves = exchange->leaves;
                overflow = static_cast<unsigned>(exchange->overflow);
            }
            __syncthreads();
            spread = true;
            continue;
        }
        const auto lanes =
            uint64_t{traversal_threads} * (spread ? gridDim.x : 1);
        const auto window = frontier < lanes ? frontier : lanes;
        const auto lane =
            uint64_t{traversal_threads} * (spread ? blockIdx.x : 0) + thread;
        const bool has = lane < window;
        StackItem item{0, 0, 0, 0, 0};
        if (has) item = stack[stack_depth - 1 - lane];

        // 0: nothing, 1: leaf rows [range_begin, range_end), 2: children.
        unsigned kind = 0;
        unsigned visits = 0;
        unsigned leaf_hit = 0;
        uint64_t range_begin = 0;
        uint64_t range_end = 0;
        if (has) {
            if (item.active) {
                kind = 1;
                range_begin = item.begin;
                range_end = item.end;
            } else {
                visits = 1;
                // Read from shared memory at each test: a register copy of
                // the query spills on sm_121, and its reload is in the loop.
                if (overlaps(node_grid_bounds(item.prefix, item.depth,
                                              view.max_depth),
                             query)) {
                    const auto codes = geometry::morton_code::prefix_range(
                        item.prefix, item.depth, view.max_depth);
                    range_begin = first_at_least(view.codes, item.begin,
                                                 item.end, codes.first);
                    range_end = first_at_least(view.codes, range_begin,
                                               item.end, codes.last + 1);
                    if (range_begin != range_end) {
                        const bool leaf =
                            range_end - range_begin <= view.leaf_capacity ||
                            item.depth == view.max_depth;
                        kind = leaf ? 1u : 2u;
                        leaf_hit = leaf ? 1u : 0u;
                    }
                }
            }
        }
        const Tally mine{kind == 1 ? range_end - range_begin : 0,
                         kind == 1 ? 1u : (kind == 2 ? 4u : 0u), visits,
                         leaf_hit, kind == 2 ? 1u : 0u};
        Tally prior{};
        Tally round{};
        // The scan's barriers, and in a grid round the grid barrier after the
        // tally exchange, order every CTA's stack reads above before the
        // writes below, which may reuse the popped slots.
        Scan(scan.block).ExclusiveScan(mine, prior, Tally{}, Combine{}, round);
        before_of[thread] = prior.candidates;
        begin_of[thread] = range_begin;
        // Candidates of this CTA's leaves, and those of earlier CTAs.
        auto block_candidates = round.candidates;
        uint64_t block_before = 0;
        if (spread) {
            static_assert(traversal_ctas <= 32, "one warp folds CTA totals");
            if (!thread) exchange->tallies[blockIdx.x] = round;
            cooperative_groups::this_grid().sync();
            if (thread < 32) {
                Tally share_prior{};
                cub::WarpScan<Tally>(scan.warp).ExclusiveScan(
                    thread < gridDim.x ? exchange->tallies[thread] : Tally{},
                    share_prior, Tally{}, Combine{}, round);
                if (thread == blockIdx.x) grid_prior = share_prior;
                if (!thread) grid_round = round;
            }
            __syncthreads();
            if (grid_prior.internal) block_candidates = 0;
            block_before = grid_prior.candidates;
            prior = Combine{}(grid_prior, prior);
            round = grid_round;
        } else {
            __syncthreads();  // Publish before_of and begin_of.
        }
        const bool eligible = kind == 1 && !prior.internal;
        const uint64_t candidates = eligible ? range_end - range_begin : 0;
        const auto before = prior.candidates;
        const auto remaining = output_capacity - page_rows;
        const uint64_t emit =
            remaining > before
                ? (candidates < remaining - before ? candidates
                                                   : remaining - before)
                : 0;

        // Items that remain pending, in DFS order within this thread. The
        // scan gave every leaf a position; those of eligible leaves whose
        // rows all publish (settled) are its first ones (window order,
        // nondecreasing candidate prefix), the top of the new stack, so
        // dropping them moves no other item.
        uint64_t push = 0;
        if (kind == 1)
            push = eligible && emit == candidates ? 0 : 1;
        else if (kind == 2)
            push = 4;
        const auto position = prior.pushes;
        const auto base = stack_depth - window;
        const auto top = base + round.pushes - 1;
        if (kind == 1 && push && top - position < slots) {
            stack[top - position] = {item.prefix, range_begin + emit,
                                     range_end, item.depth, 1};
        } else if (kind == 2) {
            for (uint32_t quadrant = 0; quadrant < 4; ++quadrant)
                if (top - position - quadrant < slots)
                    stack[top - position - quadrant] = {
                        geometry::morton_code::child(item.prefix, quadrant),
                        range_begin, range_end, item.depth + 1, 0};
        }
        // Cooperative publication of this CTA's rows: slot k belongs to the
        // last window entry whose exclusive offset is <= k.
        const uint64_t block_emit =
            remaining > block_before
                ? (block_candidates < remaining - block_before
                       ? block_candidates
                       : remaining - block_before)
                : 0;
        for (uint64_t k = thread; k < block_emit; k += traversal_threads) {
            unsigned low = 0;
            unsigned high = traversal_threads;
            while (high - low > 1) {
                const unsigned middle = (low + high) / 2;
                if (before_of[middle] <= k)
                    low = middle;
                else
                    high = middle;
            }
            output_rows[page_rows + block_before + k] =
                view.rows[begin_of[low] + (k - before_of[low])];
        }
        uint64_t settled = __syncthreads_count(candidates && !push);
        if (spread) {
            if (!thread) exchange->settled[blockIdx.x] = settled;
            cooperative_groups::this_grid().sync();
            if (thread < 32)
                settled = cub::WarpReduce<uint64_t>(scan.reduce).Sum(
                    thread < gridDim.x ? exchange->settled[thread] : 0);
        }
        if (!thread) {
            const auto pushed = round.pushes - settled;
            if (pushed > slots - base) {
                overflow = 1;
            } else {
                depth = base + pushed;
                page = page_rows + (round.candidates < remaining
                                        ? round.candidates
                                        : remaining);
            }
            nodes += round.visits;
            leaves += round.leaves;
            grid_rounds += spread ? 1 : 0;
        }
        __syncthreads();
    }

    if (lead && !thread) {
        BatchResult batch{status, {}};
        batch.telemetry.visited_nodes = nodes;
        batch.telemetry.visited_leaves = leaves;
        batch.telemetry.candidates = page;
        batch.telemetry.emitted = page;
        batch.telemetry.consumed_work = nodes + page;
        if (overflow) {
            batch.status = CursorStatus::device_error;
        } else if (status == CursorStatus::active && !depth) {
            batch.status = CursorStatus::done;
        }
        auto& cumulative = control->cumulative;
        if (!add_counter(&cumulative.visited_nodes,
                         batch.telemetry.visited_nodes) ||
            !add_counter(&cumulative.visited_leaves,
                         batch.telemetry.visited_leaves) ||
            !add_counter(&cumulative.candidates,
                         batch.telemetry.candidates) ||
            !add_counter(&cumulative.emitted, batch.telemetry.emitted) ||
            !add_counter(&cumulative.consumed_work,
                         batch.telemetry.consumed_work) ||
            !add_counter(&control->pages, 1)) {
            batch.status = CursorStatus::device_error;
            batch.telemetry.emitted = 0;
        }
        control->depth = depth;
        control->status = batch.status;
        control->last = batch;
        control->grid_rounds =
            control->grid_rounds > UINT32_MAX - grid_rounds
                ? UINT32_MAX
                : control->grid_rounds + grid_rounds;
    }
}

CandidateCursorRequirements cursor_requirements(
    const CandidateIndexView& view) noexcept {
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    if (!payload || payload->max_depth > 31 || !payload->leaf_capacity)
        return {};
    return {stack_offset() +
                stack_slots(*payload, view.active_rows) * sizeof(StackItem),
            control_alignment};
}

CandidateStatus initialize_cursor(const CandidateIndexView& view,
                                  CandidateBox query, void* storage,
                                  uint64_t storage_bytes,
                                  void* stream_value) noexcept {
    if (!valid_payload(view)) return CandidateStatus::BadView;
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    if (!payload->owner.validate(payload->owner.state, payload,
                                 view.original_rows, stream_value))
        return CandidateStatus::BadView;
    const auto required = cursor_requirements(view);
    if (!storage || !required.bytes || storage_bytes < required.bytes ||
        reinterpret_cast<uintptr_t>(storage) % required.alignment)
        return CandidateStatus::Capacity;
    if (!device_allocation(storage)) return CandidateStatus::BadView;
    auto stream = static_cast<cudaStream_t>(stream_value);
    auto* control = static_cast<TraversalControl*>(storage);
    auto* stack = reinterpret_cast<StackItem*>(
        static_cast<uint8_t*>(storage) + stack_offset());
    if (cursor_grid_detail::launch_cursor_kernel(
            initialize_strategy_cursor,
            cursor_grid_detail::initialization_ctas(), 1, stream,
            device_view(view),
            Bounds{query.xmin, query.ymin, query.xmax, query.ymax},
            stack_slots(*payload, view.active_rows),
            traversal_work_quantum.load(std::memory_order_relaxed), control,
            stack) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        return CandidateStatus::DeviceError;
    return CandidateStatus::Success;
}

CandidateStatus next_cursor(const CandidateIndexView& view, void* storage,
                            uint64_t storage_bytes, uint64_t* output,
                            uint64_t capacity, uint64_t* output_count,
                            void* stream_value) noexcept {
    if (output_count) *output_count = 0;
    const auto required = cursor_requirements(view);
    if (!output_count || !valid_payload(view) || !storage ||
        !required.bytes || storage_bytes < required.bytes ||
        !device_allocation(storage))
        return CandidateStatus::BadView;
    if (!capacity) return CandidateStatus::Capacity;
    if (!output) return CandidateStatus::BadQuery;
    if (!device_allocation(output)) return CandidateStatus::BadView;

    auto stream = static_cast<cudaStream_t>(stream_value);
    auto* control = static_cast<TraversalControl*>(storage);
    auto* stack = reinterpret_cast<StackItem*>(
        static_cast<uint8_t*>(storage) + stack_offset());
    auto* exchange = reinterpret_cast<GridExchange*>(
        static_cast<uint8_t*>(storage) + exchange_offset());
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    const auto tree = device_view(view);
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess)
        return CandidateStatus::DeviceError;
    const auto ctas = cursor_grid_detail::page_grid_ctas(
        advance_strategy_cursor, device,
        stack_slots(*payload, view.active_rows), payload->cursor_ctas);
    if (cursor_grid_detail::launch_cursor_kernel(
            advance_strategy_cursor, ctas, traversal_threads, stream, tree,
            output, capacity, control, exchange, stack) != cudaSuccess)
        return CandidateStatus::DeviceError;
    BatchResult batch{};
    if (cudaMemcpyAsync(&batch, &control->last, sizeof(batch),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        cudaStreamSynchronize(stream);
        return CandidateStatus::DeviceError;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return CandidateStatus::DeviceError;
    if (batch.telemetry.emitted > capacity)
        return CandidateStatus::DeviceError;
    *output_count = batch.telemetry.emitted;
    switch (batch.status) {
        case CursorStatus::active:
            return batch.telemetry.emitted ? CandidateStatus::Success
                                           : CandidateStatus::Progress;
        case CursorStatus::done:
            return CandidateStatus::Done;
        case CursorStatus::invalid_capacity:
            *output_count = 0;
            return CandidateStatus::Capacity;
        case CursorStatus::invalid_query:
            *output_count = 0;
            return CandidateStatus::BadQuery;
        case CursorStatus::invalid_view:
            *output_count = 0;
            return CandidateStatus::BadView;
        case CursorStatus::cancelled:
            *output_count = 0;
            return CandidateStatus::Cancelled;
        case CursorStatus::device_error:
            *output_count = 0;
            return CandidateStatus::DeviceError;
    }
    *output_count = 0;
    return CandidateStatus::DeviceError;
}

CandidateStatus cursor_telemetry(const CandidateIndexView& view,
                                 const void* storage,
                                 uint64_t storage_bytes,
                                 CandidateTelemetry* telemetry,
                                 void* stream_value) noexcept {
    const auto required = cursor_requirements(view);
    if (!telemetry || !valid_payload(view) || !storage ||
        !required.bytes || storage_bytes < required.bytes ||
        !device_allocation(storage))
        return CandidateStatus::BadView;
    auto stream = static_cast<cudaStream_t>(stream_value);
    TraversalControl control{};
    if (cudaMemcpyAsync(&control, storage, sizeof(control),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        cudaStreamSynchronize(stream);
        return CandidateStatus::DeviceError;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return CandidateStatus::DeviceError;
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    *telemetry = {};
    telemetry->build = {CandidateIndexKind::Quadtree,
                        CandidateDeclineReason::None,
                        view.generation,
                        view.original_rows,
                        view.active_rows,
                        payload->build_scratch_bytes,
                        view.retained_bytes,
                        payload->build_peak_bytes,
                        0,
                        0,
                        payload->max_depth};
    telemetry->traversal = {control.cumulative.visited_nodes,
                            control.cumulative.visited_leaves,
                            control.cumulative.candidates,
                            control.pages,
                            0};
    return CandidateStatus::Success;
}

void destroy_cursor(const CandidateIndexView&, void*, uint64_t,
                    void* stream_value) noexcept {
    // Retire every submitted initialization/advance/copy before the common
    // wrapper releases the immutable payload owner.
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream_value));
}

bool retain_payload(const CandidateIndexView& view) noexcept {
    if (!valid_payload(view)) return false;
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    return payload->owner.retain(payload->owner.state);
}

void release_payload(const CandidateIndexView& view) noexcept {
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    if (payload && payload->owner.release)
        payload->owner.release(payload->owner.state);
}

const CandidateCursorOperations operations{
    cursor_requirements, initialize_cursor, next_cursor, cursor_telemetry,
    destroy_cursor, &batch_operations};
const CandidateViewLifetime lifetime{retain_payload, release_payload};

}  // namespace

bool cursor_window_ctas(int32_t device, uint32_t* ctas) noexcept {
    return cursor_grid_detail::cursor_window_ctas(advance_strategy_cursor,
                                                  device, ctas);
}

namespace testing {
void set_cursor_work_quantum(uint64_t quantum) noexcept {
    traversal_work_quantum.store(quantum ? quantum : default_work_quantum,
                                 std::memory_order_relaxed);
}

uint64_t cursor_grid_rounds(const void* storage, void* stream) noexcept {
    const auto* control = static_cast<const TraversalControl*>(storage);
    uint32_t rounds = 0;
    if (cudaMemcpyAsync(&rounds, &control->grid_rounds, sizeof(rounds),
                        cudaMemcpyDeviceToHost,
                        static_cast<cudaStream_t>(stream)) != cudaSuccess ||
        cudaStreamSynchronize(static_cast<cudaStream_t>(stream)) !=
            cudaSuccess)
        return UINT64_MAX;
    return rounds;
}
}  // namespace testing

CandidateIndexView make_candidate_view(
    const Payload* payload, CandidateOwnerIdentity owner, uint64_t generation,
    uint64_t original_rows, uint64_t active_rows) noexcept {
    return {CandidateIndexKind::Quadtree,
            owner,
            generation,
            original_rows,
            active_rows,
            payload ? payload->retained_bytes : 0,
            payload,
            &operations,
            &lifetime};
}

}  // namespace cugeo_geometry_cuda::index::quadtree
