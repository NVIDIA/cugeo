// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "packed_str_internal.cuh"
#include "candidate_batch.cuh"
#include "../primitives/call_site.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace cugeo_geometry_cuda::index {
using namespace packed_str_detail;
namespace {

// Thread and fanout-tile walks share resume records and must preserve
// identical depth-first candidate order across pages.

constexpr unsigned str_tile = packed_str_fanout;
static_assert(batch::threads % 32 == 0 && 32 % str_tile == 0,
              "tiles must be aligned sub-warps");
std::uint64_t str_cooperative_limit(const PackedStrPayload& payload,
                                    const batch::Hardware& h) {
    return packed_str_cooperative_limit(
        h.lanes, h.l2, packed_str_working_set_bytes(payload.active_rows));
}

std::uint64_t str_planned_cooperative_limit(const PackedStrPayload& payload,
                                            const batch::Hardware& h) {
    return packed_str_planned_cooperative_limit(
        h.lanes, h.l2, packed_str_working_set_bytes(payload.active_rows));
}

constexpr std::uint64_t str_sorted_tree_rows = 262144;

std::uint64_t str_sort_threshold(const PackedStrPayload& payload,
                                 const batch::Hardware& h) {
    if (payload.active_rows < str_sorted_tree_rows) return UINT64_MAX;
    const auto limit = str_cooperative_limit(payload, h);
    const auto tiles = lane_scale(h.lanes);
    return (tiles <= UINT64_MAX / 2 && 2 * tiles < limit ? 2 * tiles : limit) + 1;
}
// Leading candidates the count pass caches per query; point probes average
// under two candidates, so most queries skip the scatter pass's walk.
constexpr std::uint64_t str_cache_rows = 4;

// Child layout per height, plus the virtual parent of the root at
// shape[heights] (one child: the root).
struct StrLevels {
    PackedStrLevelShape shape[packed_str_max_levels + 1];
    std::uint64_t first[packed_str_max_levels];
    std::uint32_t heights;
};

StrLevels str_levels(const PackedStrPayload& payload) {
    StrLevels levels{};
    const auto shape = tree_shape(payload.active_rows);
    const auto heights = static_cast<std::uint32_t>(shape.level_counts.size());
    levels.heights = heights;
    for (std::uint32_t h = 0; h < heights; ++h) {
        const auto count = shape.level_counts[h];
        const auto below = h ? shape.level_counts[h - 1] : payload.active_rows;
        levels.first[h] = h ? levels.first[h - 1] + shape.level_counts[h - 1]
                            : 0;
        levels.shape[h] = {payload.level_partial[h],
                           below - packed_str_fanout * (count - 1)};
    }
    levels.shape[heights] = {0, 1};
    return levels;
}

enum StrPhase : std::uint32_t {
    str_expand = 0,  // test the children of (height >= 1, position)
    str_leaf = 1,    // test rows [slot, count) of leaf (0, position)
    str_enter = 2,   // enter the next overlapping sibling at `height`
    str_done = 3,
};

// Walk state and resume record (the latter positioned just after the last
// candidate a page published).
struct StrWalk {
    // packed_str_mask_bits bits per height below the virtual root, `per_word`
    // heights per word, kept as scalars so the walk stays in registers.
    static constexpr unsigned per_word = 64 / packed_str_mask_bits;
    static constexpr std::uint64_t field = (std::uint64_t{1} << packed_str_mask_bits) - 1;
    std::uint64_t mask_low;
    std::uint64_t mask_mid;
    std::uint64_t mask_high;
    std::uint64_t position;
    std::uint64_t emitted;
    std::uint32_t height;
    std::uint32_t slot;
    std::uint32_t phase;
    std::uint32_t reserved;

    __device__ void start(const StrLevels& levels) {
        mask_low = mask_mid = mask_high = 0;
        position = 0;
        emitted = 0;
        height = levels.heights;  // the root's virtual parent
        slot = 0;
        phase = str_expand;
        reserved = 0;
    }

    __device__ unsigned mask(unsigned h) const {
        const auto word = h < per_word ? mask_low : (h < 2 * per_word ? mask_mid : mask_high);
        return unsigned((word >> ((h % per_word) * packed_str_mask_bits)) & field);
    }
    __device__ void set_mask(unsigned h, unsigned value) {
        const unsigned shift = (h % per_word) * packed_str_mask_bits;
        const auto keep = ~(field << shift);
        const auto bits = std::uint64_t(value) << shift;
        if (h < per_word)
            mask_low = (mask_low & keep) | bits;
        else if (h < 2 * per_word)
            mask_mid = (mask_mid & keep) | bits;
        else
            mask_high = (mask_high & keep) | bits;
    }

    // str_enter: advance to the next node to test, or str_done.
    __device__ void enter(const StrLevels& levels) {
        for (;;) {
            const auto remaining = mask(height);
            const auto parent_shape = levels.shape[height + 1];
            if (remaining) {
                const unsigned child = __ffs(remaining) - 1;
                set_mask(height, remaining & (remaining - 1));
                position = packed_str_child_start(
                               parent_shape,
                               packed_str_parent(parent_shape, position)) +
                           child;
                phase = height ? str_expand : str_leaf;
                slot = 0;
                return;
            }
            if (height + 1 >= levels.heights) {
                phase = str_done;
                return;
            }
            position = packed_str_parent(parent_shape, position);
            ++height;
        }
    }

    // After testing the children of (height, position) with result `hits`.
    __device__ void expanded(const StrLevels& levels, unsigned hits) {
        --height;
        set_mask(height, hits);
        position =
            packed_str_child_start(levels.shape[height + 1], position);
        phase = str_enter;
    }
};

// A retained box as ordered integer keys (batch::ordered).
__device__ batch::OrderedBox load_box(const CandidateBox* box) {
    // Nodes (48-byte stride) and ordered bounds (32-byte stride) start at
    // 256-byte aligned retained slots, so every box is 16-byte aligned.
    const auto* half = reinterpret_cast<const double2*>(box);
    const double2 low = __ldg(half);
    const double2 high = __ldg(half + 1);
    return batch::ordered(CandidateBox{low.x, low.y, high.x, high.y});
}

// Thread form: returns false when the sink stops (the walk then resumes
// after the candidate that stopped it).
template <class Sink>
__device__ bool run_thread(StrWalk& walk, const PackedStrPayload& payload,
                           const StrLevels& levels,
                           const batch::OrderedBox& box, Sink& sink) {
    for (;;) {
        if (walk.phase == str_enter) walk.enter(levels);
        if (walk.phase == str_done) return true;
        const auto shape = levels.shape[walk.height];
        const auto start = packed_str_child_start(shape, walk.position);
        const auto count =
            static_cast<unsigned>(packed_str_child_count(shape, walk.position));
        unsigned hits = 0;
        if (walk.phase == str_expand) {
            const auto* children =
                payload.nodes + levels.first[walk.height - 1] + start;
#pragma unroll
            for (unsigned child = 0; child < packed_str_fanout; ++child)
                if (child < count &&
                    batch::overlaps(box, load_box(&children[child].bounds)))
                    hits |= 1u << child;
            walk.expanded(levels, hits);
            continue;
        }
#pragma unroll
        for (unsigned slot = 0; slot < packed_str_leaf_capacity; ++slot)
            if (slot >= walk.slot && slot < count &&
                batch::overlaps(box,
                                load_box(payload.ordered_bounds + start + slot)))
                hits |= 1u << slot;
        unsigned resume = 0;
        if (!sink.emit(hits, payload.ordered_rows + start, &resume)) {
            walk.slot = resume;
            return false;
        }
        walk.phase = str_enter;
    }
}

// Tile form (lane group contract): `member` is the lane's index in its
// query's fanout-lane tile; `live` is tile uniform. Returns with `live` false.
template <class Sink>
__device__ void run_tile(StrWalk& walk, bool live,
                         const PackedStrPayload& payload,
                         const StrLevels& levels,
                         const batch::OrderedBox& box, Sink& sink,
                         unsigned member, unsigned tile) {
    for (;;) {
        if (live && walk.phase == str_enter) walk.enter(levels);
        if (live && walk.phase == str_done) live = false;
        if (!__any_sync(batch::full_mask, live)) return;
        bool hit = false;
        std::uint64_t row = 0;
        std::uint64_t start = 0;
        if (live) {
            const auto shape = levels.shape[walk.height];
            start = packed_str_child_start(shape, walk.position);
            const auto count = packed_str_child_count(shape, walk.position);
            if (walk.phase == str_expand) {
                hit = member < count &&
                      batch::overlaps(
                          box, load_box(&payload
                                             .nodes[levels.first[walk.height -
                                                                 1] +
                                                    start + member]
                                             .bounds));
            } else {
                hit = member >= walk.slot && member < count &&
                      batch::overlaps(box, load_box(payload.ordered_bounds +
                                                    start + member));
                if (hit) row = payload.ordered_rows[start + member];
            }
        }
        const unsigned hits =
            (__ballot_sync(batch::full_mask, hit) >> (tile * str_tile)) &
            ((1u << str_tile) - 1u);
        if (!live) continue;
        if (walk.phase == str_expand) {
            walk.expanded(levels, hits);
            continue;
        }
        const auto taken = sink.warp_mask(hits, member, row);
        if (sink.full()) {
            // Resume just after the last taken candidate (taken >= 1: a sink
            // only fills while taking a candidate).
            auto bits = hits;
            for (unsigned k = 1; k < taken; ++k) bits &= bits - 1;
            walk.slot = __ffs(bits);
            live = false;
            continue;
        }
        walk.phase = str_enter;
    }
}

// A query whose earlier pages published `skip` > 0 of its candidates
// resumes the suspended walk.
__device__ bool begin_walk(const StrLevels& levels, std::uint64_t skip,
                           const StrWalk* resume, StrWalk& walk) {
    if (!skip) {
        walk.start(levels);
        return true;
    }
    if (resume->emitted != skip) return false;
    walk = *resume;
    return true;
}

// Width 1: one thread per chunk entry; str_tile: one tile per entry.
template <unsigned Width>
__global__ void __launch_bounds__(batch::threads)
    count_candidates(const __grid_constant__ PackedStrPayload payload,
                     const __grid_constant__ StrLevels levels,
                     const CandidateBox* queries, std::uint64_t first,
                     std::uint64_t chunk, std::uint64_t skip,
                     std::uint64_t capacity, const StrWalk* resume,
                     std::uint64_t* counts, std::uint64_t* cache,
                     const std::uint64_t* order, batch::Control* control) {
    const auto global = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto t = global / Width;
    const unsigned member = threadIdx.x % Width;
    bool live = t < chunk;  // Tile uniform.
    if (Width == 1 && !live) return;
    const auto i = live ? batch::entry(order, t) : 0;
    StrWalk walk;
    if (live && !begin_walk(levels, i ? 0 : skip, resume, walk)) {
        // A resume record that does not match the continuation fails the
        // page (BadQuery); the walk was never initialized, so it must not
        // run. The tile form keeps the lane in its warp-uniform loop with
        // `live` false, where it touches no walk state.
        if (!member) {
            control->error = 2;
            counts[i] = 0;
        }
        live = false;
        if (Width == 1) return;
    }
    batch::CountSink sink{0, batch::count_limit(capacity),
                          cache ? cache + i * str_cache_rows : nullptr,
                          cache ? str_cache_rows : 0};
    const auto box = batch::ordered(live ? queries[first + i]
                                         : CandidateBox{});
    if constexpr (Width == 1)
        run_thread(walk, payload, levels, box, sink);
    else
        run_tile(walk, live, payload, levels, box, sink, member,
                 (threadIdx.x & 31u) / Width);
    if (live && !member) counts[i] = sink.count;
}

// Under continuation paging (null plan.starts) entry t is chunk entry
// order[t]; under planned paging the plan's t-th query meeting the page,
// which `fault` reports when its walk disagrees with the plan.
template <unsigned Width>
__global__ void __launch_bounds__(batch::threads) scatter_candidates(
    const __grid_constant__ PackedStrPayload payload,
    const __grid_constant__ StrLevels levels, const CandidateBox* queries,
    std::uint64_t first, std::uint64_t chunk, std::uint64_t skip,
    const batch::Spans page, std::uint64_t capacity,
    std::uint64_t* query_output, std::uint64_t* row_output,
    const StrWalk* resume, StrWalk* suspended, const batch::Plan plan,
    std::uint32_t* fault) {
    const auto global = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto t = global / Width;
    const unsigned member = threadIdx.x % Width;
    bool live = t < chunk;  // Tile uniform.
    if (Width == 1 && !live) return;
    std::uint64_t i = 0;
    std::uint64_t start = 0;
    std::uint64_t query_skip = 0;
    std::uint64_t end = capacity;
    bool straddles = false;
    if (plan.starts) {
        if (live && !batch::plan_slot(plan, t, capacity, &i, &start,
                                      &query_skip, &end, &straddles))
            live = false;
    } else {
        i = live ? batch::entry(page.order, t) : 0;
        if (live && !batch::page_slot(i, chunk, first, skip, page.counts,
                                      page.offsets, capacity, page.control,
                                      &start, &query_skip, &straddles,
                                      !member))
            live = false;
        if (live && batch::publish_cached(page, i, start, straddles,
                                          first + i, query_output, row_output,
                                          member, Width))
            live = false;
    }
    StrWalk walk;
    if (live && !begin_walk(levels, query_skip, resume, walk)) {
        if (plan.starts && !member) *fault = 1;
        live = false;
    }
    if (Width == 1 && !live) return;
    auto sink = batch::entry_sink(plan, start, end, straddles, first + i,
                                  query_output, row_output);
    const auto box = batch::ordered(live ? queries[first + i]
                                         : CandidateBox{});
    const bool walked = live;
    if constexpr (Width == 1)
        run_thread(walk, payload, levels, box, sink);
    else
        run_tile(walk, live, payload, levels, box, sink, member,
                 (threadIdx.x & 31u) / Width);
    if (walked && straddles && !member) {
        walk.emitted = query_skip + (capacity - start);
        *suspended = walk;
    }
    if (walked && plan.starts && !member && sink.slot != end) *fault = 1;
}

// The batch cursor's requirements over any packed-STR view built on `device`
// in `cuda_context`.
CandidateStatus requirements(std::int32_t device, void* cuda_context,
                             std::uint64_t queries, CandidateBatchPaging paging,
                             CandidateCursorRequirements* output) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::BatchRequirements);
    batch::Layout layout{};
    const auto status = batch::layout(device, cuda_context, queries,
                                      sizeof(StrWalk), &layout, str_cache_rows,
                                      0, paging);
    if (status == CandidateStatus::Success)
        *output = {layout.bytes, batch::alignment};
    return status;
}

CandidateStatus batch_requirements(const CandidateIndexView& view,
                                   std::uint64_t queries,
                                   CandidateBatchPaging paging,
                                   CandidateCursorRequirements* output) noexcept {
    if (!valid_view(view)) return CandidateStatus::BadView;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    return requirements(payload->device, payload->cuda_context, queries,
                        paging, output);
}

CandidateStatus batch_spans(const CandidateIndexView& view,
                            CandidateBatchQueries queries, void* storage,
                            std::uint64_t storage_bytes, void* stream_value,
                            batch::Spans* out) {
    if (!valid_view(view)) return CandidateStatus::BadView;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    if (payload->depth > packed_str_max_levels - 1)
        return CandidateStatus::BadView;
    if (queries.result != CandidateBatchResult::Candidates ||
        !batch::valid_schedule(queries.schedule))
        return CandidateStatus::BadQuery;
    batch::Layout layout{};
    if (const auto status = batch::layout(
            payload->device, payload->cuda_context, queries.count,
            sizeof(StrWalk), &layout, str_cache_rows, 0, queries.paging);
        status != CandidateStatus::Success)
        return status;
    if (!storage || storage_bytes < layout.bytes ||
        !aligned_pointer(storage, batch::alignment))
        return CandidateStatus::Capacity;
    if (current_cuda_identity(payload->cuda_context, payload->device, stream_value) !=
            CudaIdentity::matches ||
        !device_pointer(storage, payload->device) ||
        (queries.count && !device_pointer(queries.boxes, payload->device)))
        return CandidateStatus::BadView;
    try {
        const cugeo_geometry_cuda_primitive_span storage_span{storage, layout.bytes};
        const cugeo_geometry_cuda_primitive_span query_span{
            const_cast<CandidateBox*>(queries.boxes),
            multiply(queries.count, sizeof(CandidateBox))};
        const cugeo_geometry_cuda_primitive_span index_span{
            const_cast<void*>(payload->retained_base), view.retained_bytes};
        if (overlap(storage_span, index_span) ||
            overlap(storage_span, query_span))
            return CandidateStatus::BadView;
    } catch (...) {
        return CandidateStatus::Capacity;
    }
    *out = batch::spans(storage, layout);
    return CandidateStatus::Success;
}

// Whether both output arrays of `capacity` entries are device memory that
// overlaps neither each other, the storage, the query boxes nor the index.
bool disjoint_outputs(const CandidateIndexView& view,
                      CandidateBatchQueries queries, const batch::Spans& spans,
                      std::uint64_t* query_output, std::uint64_t* row_output,
                      std::uint64_t capacity) {
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    if (!device_pointer(query_output, payload->device) ||
        !device_pointer(row_output, payload->device))
        return false;
    const cugeo_geometry_cuda_primitive_span query_out{
        query_output, capacity * sizeof(std::uint64_t)};
    const cugeo_geometry_cuda_primitive_span row_out{row_output,
                                       capacity * sizeof(std::uint64_t)};
    const cugeo_geometry_cuda_primitive_span storage_span{spans.control,
                                            spans.layout.bytes};
    const cugeo_geometry_cuda_primitive_span query_span{
        const_cast<CandidateBox*>(queries.boxes),
        queries.count * sizeof(CandidateBox)};
    const cugeo_geometry_cuda_primitive_span index_span{
        const_cast<void*>(payload->retained_base), view.retained_bytes};
    for (const auto& out : {query_out, row_out})
        if (overlap(out, storage_span) || overlap(out, query_span) ||
            overlap(out, index_span))
            return false;
    return !overlap(query_out, row_out);
}

CandidateStatus batch_initialize(const CandidateIndexView& view,
                                 CandidateBatchQueries queries, void* storage,
                                 std::uint64_t storage_bytes,
                                 void* stream_value,
                                 CandidateWork* work) noexcept {
    batch::Spans spans{};
    const auto status = batch_spans(view, queries, storage, storage_bytes,
                                    stream_value, &spans);
    if (status != CandidateStatus::Success) return status;
    return batch::validate(spans, queries,
                           static_cast<cudaStream_t>(stream_value), work);
}

CandidateStatus batch_next(const CandidateIndexView& view,
                           CandidateBatchQueries queries, void* storage,
                           std::uint64_t storage_bytes,
                           CandidateBatchContinuation* continuation,
                           std::uint64_t* query_output,
                           std::uint64_t* row_output, std::uint64_t capacity,
                           std::uint64_t* output_count,
                           void* stream_value,
                           CandidateWork* work) noexcept {
    if (output_count) *output_count = 0;
    if (!output_count || !continuation) return CandidateStatus::BadQuery;
    if (!capacity || capacity > UINT64_MAX / sizeof(std::uint64_t))
        return CandidateStatus::Capacity;
    batch::Spans spans{};
    const auto status = batch_spans(view, queries, storage, storage_bytes,
                                    stream_value, &spans);
    if (status != CandidateStatus::Success) return status;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    if (!disjoint_outputs(view, queries, spans, query_output, row_output,
                          capacity))
        return CandidateStatus::BadView;

    const auto first = continuation->next_query;
    if (first > queries.count ||
        (first == queries.count && continuation->skip))
        return CandidateStatus::BadQuery;
    if (first == queries.count || !payload->node_count) {
        *continuation = {queries.count, 0, continuation->chunk};
        return CandidateStatus::Done;
    }
    const auto levels = str_levels(*payload);
    const auto boxes = queries.boxes;
    const auto schedule = queries.schedule;
    const auto hardware = batch::hardware(payload->device);
    const auto limit = str_cooperative_limit(*payload, hardware);
    const auto grid = [](std::uint64_t chunk, unsigned width) {
        return static_cast<unsigned>(
            divide_up(chunk * width, batch::threads));
    };
    const auto launch_count = [&](std::uint64_t begin, std::uint64_t chunk,
                                  std::uint64_t skip,
                                  const batch::Spans& page,
                                  cudaStream_t stream, CandidateWork* work) {
        const auto* resume = static_cast<const StrWalk*>(page.resume_read);
        auto launch = [&](auto kernel, unsigned width) {
            return batch::launch(work, kernel, grid(chunk, width), stream,
                                 *payload, levels, boxes, begin, chunk, skip,
                                 capacity, resume, page.counts, page.cache,
                                 page.order, page.control);
        };
        return batch::cooperative(schedule, chunk, limit)
                   ? launch(count_candidates<str_tile>, str_tile)
                   : launch(count_candidates<1>, 1);
    };
    const auto launch_scatter =
        [&](std::uint64_t begin, std::uint64_t chunk, std::uint64_t skip,
            std::uint64_t page_capacity, std::uint64_t* queries_out,
            std::uint64_t* rows_out, const batch::Spans& page,
            cudaStream_t stream, CandidateWork* work) {
            const auto* resume =
                static_cast<const StrWalk*>(page.resume_read);
            auto* suspended = static_cast<StrWalk*>(page.resume_write);
            auto launch = [&](auto kernel, unsigned width) {
                return batch::launch(work, kernel, grid(chunk, width), stream,
                                     *payload, levels, boxes, begin, chunk,
                                     skip, page, page_capacity, queries_out,
                                     rows_out, resume, suspended,
                                     batch::Plan{}, nullptr);
            };
            return batch::cooperative(schedule, chunk, limit)
                       ? launch(scatter_candidates<str_tile>, str_tile)
                       : launch(scatter_candidates<1>, 1);
        };
    const cugeo_geometry_cuda_primitive_context context{
        sizeof(cugeo_geometry_cuda_primitive_context), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
        CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, payload->device, 0,
        payload->cuda_context, stream_value};
    // The root node's bounds (first member of the node) quantize centers.
    const batch::Domain domain{&payload->nodes[payload->root].bounds, {}};
    return batch::next_page(
        context, spans, queries.count, continuation, query_output, row_output,
        capacity, output_count, queries.boxes, domain,
        batch::sort_threshold(schedule, str_sort_threshold(*payload, hardware)),
        launch_count,
        launch_scatter, work);
}

unsigned launch_grid(std::uint64_t entries, unsigned width) {
    return static_cast<unsigned>(divide_up(entries * width, batch::threads));
}

CandidateStatus batch_plan(const CandidateIndexView& view,
                           CandidateBatchQueries queries, void* storage,
                           std::uint64_t storage_bytes, std::uint64_t first,
                           std::uint64_t count, std::uint64_t* total,
                           std::uint64_t* selected, void* stream_value,
                           CandidateWork* work) noexcept {
    batch::Spans spans{};
    const auto status = batch_spans(view, queries, storage, storage_bytes,
                                    stream_value, &spans);
    if (status != CandidateStatus::Success) return status;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    const auto levels = str_levels(*payload);
    const auto boxes = queries.boxes;
    const auto limit = str_planned_cooperative_limit(
        *payload, batch::hardware(payload->device));
    const auto launch_count = [&](std::uint64_t begin, std::uint64_t chunk,
                                  const batch::Spans& plan,
                                  cudaStream_t stream, CandidateWork* work) {
        if (!payload->node_count)
            return cudaMemsetAsync(plan.counts, 0,
                                   chunk * sizeof(std::uint64_t),
                                   stream) == cudaSuccess;
        auto launch = [&](auto kernel, unsigned width) {
            return batch::launch(work, kernel, launch_grid(chunk, width),
                                 stream, *payload, levels, boxes, begin, chunk,
                                 0, UINT64_MAX - 1, nullptr, plan.counts,
                                 nullptr, nullptr, plan.control);
        };
        return batch::cooperative(queries.schedule, chunk, limit)
                   ? launch(count_candidates<str_tile>, str_tile)
                   : launch(count_candidates<1>, 1);
    };
    const cugeo_geometry_cuda_primitive_context context{
        sizeof(cugeo_geometry_cuda_primitive_context), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
        CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, payload->device, 0,
        payload->cuda_context, stream_value};
    return batch::plan(context, spans, first, count, total, selected,
                       launch_count, work);
}

CandidateStatus batch_page(const CandidateIndexView& view,
                           CandidateBatchQueries queries, void* storage,
                           std::uint64_t storage_bytes,
                           const CandidateBatchPage& page,
                           std::uint64_t* query_output,
                           std::uint64_t* row_output, std::uint32_t* fault,
                           void* stream_value, CandidateWork* work) noexcept {
    batch::Spans spans{};
    const auto status = batch_spans(view, queries, storage, storage_bytes,
                                    stream_value, &spans);
    if (status != CandidateStatus::Success) return status;
    if (!page.rows) return CandidateStatus::BadQuery;
    if (!disjoint_outputs(view, queries, spans, query_output, row_output,
                          page.rows))
        return CandidateStatus::BadView;
    const auto* payload =
        static_cast<const PackedStrPayload*>(view.strategy_payload);
    void* read = nullptr;
    void* write = nullptr;
    const auto plan = batch::planned_page(spans, page, &read, &write);
    const auto entries = batch::planned_entries(page);
    const auto levels = str_levels(*payload);
    auto stream = static_cast<cudaStream_t>(stream_value);
    auto launch = [&](auto kernel, unsigned width) {
        return batch::launch(work, kernel, launch_grid(entries, width), stream,
                             *payload, levels, queries.boxes, page.first,
                             entries, 0, spans, page.rows, query_output,
                             row_output, static_cast<const StrWalk*>(read),
                             static_cast<StrWalk*>(write), plan, fault);
    };
    if (batch::cooperative(
            queries.schedule, batch::planned_queries(page),
            str_planned_cooperative_limit(
                *payload, batch::hardware(payload->device)))
            ? launch(scatter_candidates<str_tile>, str_tile)
            : launch(scatter_candidates<1>, 1))
        return CandidateStatus::Success;
    cudaStreamSynchronize(stream);
    return CandidateStatus::DeviceError;
}

void batch_destroy(const CandidateIndexView& view, void*, std::uint64_t,
                   void* stream_value) noexcept {
    destroy(view, nullptr, 0, stream_value);
}

}  // namespace

namespace packed_str_detail {

const CandidateBatchOperations batch_operations{
    batch_requirements, batch_initialize, batch_next,  batch_destroy,
    batch_plan,         batch_page};

}  // namespace packed_str_detail

CandidateStatus packed_str_batch_requirements(
    const cugeo_geometry_cuda_primitive_context& context, std::uint64_t queries,
    CandidateBatchPaging paging, CandidateCursorRequirements* output) noexcept {
    return requirements(context.device, context.context, queries, paging,
                        output);
}

}  // namespace cugeo_geometry_cuda::index
