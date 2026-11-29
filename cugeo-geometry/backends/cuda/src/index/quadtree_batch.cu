// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "quadtree_directory_walk.cuh"
#include "../primitives/call_site.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace cugeo_geometry_cuda::index::quadtree {
namespace {

constexpr uint64_t directory_sorted_rows = uint64_t{1} << 22;

uint64_t qt_sort_threshold(uint64_t lanes) { return lane_scale(lanes) / 32; }

uint64_t directory_sort_threshold(uint32_t mode, uint64_t active_rows) {
    return mode == uint32_t(CandidateBatchResult::ExactPoints) &&
                   active_rows >= directory_sorted_rows
               ? 16384
               : UINT64_MAX;
}

// Four threads per query, one per box coordinate: each bisection runs once
// and the four run concurrently (make_cursor's decisions exactly).
__global__ void quantize_queries(DeviceView view, const CandidateBox* queries,
                                 uint64_t first, uint64_t chunk,
                                 QueryGrid* grids) {
    for (uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         k < chunk * 4; k += uint64_t(gridDim.x) * blockDim.x) {
        const auto t = k / 4;
        const unsigned side = unsigned(k % 4);  // xmin, ymin, xmax, ymax
        const auto box = queries[first + t];
        const Bounds query{box.xmin, box.ymin, box.xmax, box.ymax};
        const auto root = view.root;
        const bool active =
            valid_view(view) && finite_query(query) && !empty(query) &&
            query.xmax >= root.xmin && query.xmin <= root.xmax &&
            query.ymax >= root.ymin && query.ymin <= root.ymax &&
            view.active_rows;
        auto* out = reinterpret_cast<uint32_t*>(grids + t) + side;
        if (!active) {
            *out = side < 2 ? 1u : 0u;  // xmin > xmax: no candidates
            continue;
        }
        const bool x = side % 2 == 0;
        const double low = x ? root.xmin : root.ymin;
        const double high = x ? root.xmax : root.ymax;
        double value = side == 0   ? query.xmin
                       : side == 1 ? query.ymin
                       : side == 2 ? query.xmax
                                   : query.ymax;
        if (side < 2)
            value = value < low ? low : value;
        else
            value = value > high ? high : value;
        *out = uint32_t(
            batch_coordinate_code(value, low, high, view.max_depth));
    }
}

// Warp = false: one thread per chunk entry; true: one warp per entry.
template <bool Warp>
__global__ void __launch_bounds__(batch::threads)
    count_candidates(DeviceView view, const QueryGrid* grids,
                     uint64_t first, uint64_t chunk, uint64_t skip,
                     uint64_t capacity, const QtWalk* resume,
                     uint64_t* counts, const uint64_t* order,
                     batch::Control* control) {
    const auto global = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto t = Warp ? global / 32 : global;
    const unsigned lane = Warp ? batch::lane_id() : 0;
    if (t >= chunk) return;  // Warp uniform: all lanes share t.
    const auto i = batch::entry(order, t);
    QtWalk walk;
    if (!begin_walk(view, grids[i], i ? 0 : skip, resume, walk)) {
        if (!lane) {
            control->error = 2;
            counts[i] = 0;
        }
        return;
    }
    batch::CountSink sink{0, batch::count_limit(capacity)};
    if constexpr (Warp)
        run_warp<true>(walk, view, sink, lane);
    else
        walk.run<true>(view, sink);
    if (!lane) counts[i] = sink.count;
}

// The entry of thread slot `t` of a scatter pass: under continuation paging
// (null plan.starts) chunk entry order[t] by page_slot; under planned
// paging the plan's t-th query meeting the page by plan_slot. False when the
// entry writes nothing.
__device__ bool scatter_entry(const batch::Plan& plan, uint64_t t,
                              uint64_t chunk, uint64_t first, uint64_t skip,
                              const uint64_t* counts, const uint64_t* offsets,
                              uint64_t capacity, const uint64_t* order,
                              batch::Control* control, bool writer,
                              uint64_t* i, uint64_t* start,
                              uint64_t* query_skip, uint64_t* end,
                              bool* straddles) {
    *end = capacity;
    if (plan.starts)
        return batch::plan_slot(plan, t, capacity, i, start, query_skip, end,
                                straddles);
    *i = batch::entry(order, t);
    return batch::page_slot(*i, chunk, first, skip, counts, offsets, capacity,
                            control, start, query_skip, straddles, writer);
}

// A planned page's `fault` reports a walk that disagrees with the plan.
template <bool Warp>
__global__ void __launch_bounds__(batch::threads) scatter_candidates(
    DeviceView view, const QueryGrid* grids, uint64_t first,
    uint64_t chunk, uint64_t skip, const uint64_t* counts,
    const uint64_t* offsets, uint64_t capacity, uint64_t* query_output,
    uint64_t* row_output, const QtWalk* resume, QtWalk* suspended,
    const uint64_t* order, batch::Control* control, const batch::Plan plan,
    uint32_t* fault) {
    const auto global = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto t = Warp ? global / 32 : global;
    const unsigned lane = Warp ? batch::lane_id() : 0;
    if (t >= chunk) return;  // Warp uniform: all lanes share t.
    uint64_t i = 0, start = 0, query_skip = 0, end = 0;
    bool straddles = false;
    if (!scatter_entry(plan, t, chunk, first, skip, counts, offsets, capacity,
                       order, control, !lane, &i, &start, &query_skip, &end,
                       &straddles))
        return;
    QtWalk walk;
    if (!begin_walk(view, grids[i], query_skip, resume, walk)) {
        if (plan.starts && !lane) *fault = 1;
        return;
    }
    auto sink = batch::entry_sink(plan, start, end, straddles, first + i,
                                  query_output, row_output);
    if constexpr (Warp)
        run_warp<false>(walk, view, sink, lane);
    else
        walk.run<false>(view, sink);
    if (straddles && !lane) {
        walk.emitted = query_skip + (capacity - start);
        *suspended = walk;
    }
    if (plan.starts && !lane && sink.slot != end) *fault = 1;
}

template <bool Warp>
__global__ void __launch_bounds__(batch::threads)
    dir_count(DirectoryView dir, const CandidateBox* queries,
              const QueryGrid* grids, uint64_t first, uint64_t chunk,
              uint64_t skip, uint64_t capacity, const DirWalk* resume,
              uint64_t* counts, const uint64_t* order,
              batch::Control* control) {
    const auto global = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto t = Warp ? global / 32 : global;
    const unsigned lane = Warp ? batch::lane_id() : 0;
    if (t >= chunk) return;  // Warp uniform: all lanes share t.
    const auto i = batch::entry(order, t);
    const auto box = queries[first + i];
    const auto limit = batch::count_limit(capacity);
    const auto key = batch::ordered(box);
    if constexpr (Warp) {
        if (dir.mode != uint32_t(CandidateBatchResult::Candidates) &&
            (i || !skip)) {
            auto cover = cover_cell(dir, grids[i], lane);
            batch::CountSink sink{0, limit};
            dir_run<true>(dir, cover.walk, key, sink);
            const auto total = cover_total(sink.count, limit);
            if (!lane) counts[i] = total;
            return;
        }
    }
    DirWalk walk;
    if (!dir_begin(dir, grids[i], i ? 0 : skip, resume, walk)) {
        if (!lane) {
            control->error = 2;
            counts[i] = 0;
        }
        return;
    }
    batch::CountSink sink{0, limit};
    if constexpr (Warp)
        dir_run_warp(dir, walk, key, sink, lane);
    else
        dir_run<true>(dir, walk, key, sink);
    if (!lane) counts[i] = sink.count;
}

// Planned pages hold Candidates results only, which never take the cover
// form.
template <bool Warp>
__global__ void __launch_bounds__(batch::threads) dir_scatter(
    DirectoryView dir, const CandidateBox* queries, const QueryGrid* grids,
    uint64_t first, uint64_t chunk, uint64_t skip, const uint64_t* counts,
    const uint64_t* offsets, uint64_t capacity, uint64_t* query_output,
    uint64_t* row_output, const DirWalk* resume, DirWalk* suspended,
    const uint64_t* order, batch::Control* control, const batch::Plan plan,
    uint32_t* fault) {
    const auto global = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto t = Warp ? global / 32 : global;
    const unsigned lane = Warp ? batch::lane_id() : 0;
    if (t >= chunk) return;  // Warp uniform: all lanes share t.
    uint64_t i = 0, start = 0, query_skip = 0, end = 0;
    bool straddles = false;
    if (!scatter_entry(plan, t, chunk, first, skip, counts, offsets, capacity,
                       order, control, !lane, &i, &start, &query_skip, &end,
                       &straddles))
        return;
    const auto box = queries[first + i];
    const auto key = batch::ordered(box);
    if constexpr (Warp) {
        if (dir.mode != uint32_t(CandidateBatchResult::Candidates) &&
            (i || !skip)) {
            // Count each lane's cell and place it in Morton order. A lane
            // whose cell is at most `cover_ranges` whole ranges (and does not
            // hold the page boundary) is copied by the whole warp with
            // coalesced writes; every other lane walks its cell again into
            // its slots, and the lane holding the page boundary suspends
            // the query.
            constexpr unsigned cover_ranges = 4;
            __shared__ uint64_t range_begin[batch::threads / 32][32]
                                           [cover_ranges];
            __shared__ uint64_t range_length[batch::threads / 32][32]
                                            [cover_ranges];
            const unsigned warp = threadIdx.x / 32;
            const auto cover = cover_cell(dir, grids[i], lane);
            auto walk = cover.walk;
            uint64_t count = 0;
            unsigned ranges = 0;
            uint64_t range_end = UINT64_MAX;
            bool whole = true;
            for (;;) {
                dir_seek<false>(dir, walk, 0);
                if (walk.phase == dir_done) break;
                if (walk.phase == dir_emit) {
                    // Consecutive blocks are often adjacent sorted ranges.
                    if (walk.position == range_end) {
                        if (ranges <= cover_ranges)
                            range_length[warp][lane][ranges - 1] +=
                                walk.end - walk.position;
                    } else {
                        if (ranges < cover_ranges) {
                            range_begin[warp][lane][ranges] = walk.position;
                            range_length[warp][lane][ranges] =
                                walk.end - walk.position;
                        }
                        ++ranges;
                    }
                    range_end = walk.end;
                    count += walk.end - walk.position;
                } else {
                    whole = false;
                    range_end = UINT64_MAX;
                    for (; walk.position < walk.end; ++walk.position)
                        count += point_in_box(dir.points, walk.position, key);
                    ++ranges;
                }
                walk.next_subtree();
            }
            __syncwarp(batch::full_mask);
            const auto before = cover_offset(cover.code, count);
            const auto room = capacity - start;
            const bool boundary = straddles && count && before < room &&
                                  before + count >= room;
            const bool shared =
                count && whole && ranges <= cover_ranges && !boundary;
            // Lanes in Morton order: rank r belongs to lane source(r).
            unsigned rank = 0;
            for (unsigned other = 0; other < 32; ++other) {
                const auto code = __shfl_sync(batch::full_mask, cover.code,
                                              other);
                rank += code < cover.code ||
                        (code == cover.code && other < lane);
            }
            unsigned source = lane;
            for (unsigned r = 0; r < 32; ++r) {
                const auto owner = __ballot_sync(batch::full_mask, rank == r);
                if (lane == r && owner) source = __ffs(owner) - 1;
            }
            const auto sorted_before =
                __shfl_sync(batch::full_mask, before, source);
            const auto sorted_count =
                __shfl_sync(batch::full_mask, count, source);
            const bool sorted_shared =
                __shfl_sync(batch::full_mask, shared ? 1u : 0u, source);
            const auto total = cover_total(count, UINT64_MAX);
            const auto published = total < room ? total : room;
            for (uint64_t base = 0; base < published; base += 32) {
                const auto k = base + lane;
                // Last rank whose output starts at or before k.
                unsigned owner = 0;
                for (unsigned step = 16; step; step >>= 1) {
                    const auto probe = __shfl_sync(batch::full_mask,
                                                   sorted_before,
                                                   owner + step);
                    if (probe <= k) owner += step;
                }
                const auto owner_lane =
                    __shfl_sync(batch::full_mask, source, owner);
                const auto owner_before =
                    __shfl_sync(batch::full_mask, sorted_before, owner);
                const auto owner_count =
                    __shfl_sync(batch::full_mask, sorted_count, owner);
                const bool owner_shared =
                    __shfl_sync(batch::full_mask, sorted_shared ? 1u : 0u,
                                owner);
                if (k < published && owner_shared && k >= owner_before &&
                    k < owner_before + owner_count) {
                    auto offset = k - owner_before;
                    unsigned range = 0;
                    while (offset >= range_length[warp][owner_lane][range])
                        offset -= range_length[warp][owner_lane][range++];
                    query_output[start + k] = first + i;
                    row_output[start + k] =
                        dir.view.rows[range_begin[warp][owner_lane][range] +
                                      offset];
                }
            }
            if (count && !shared && before < room) {
                batch::ScatterSink sink{start + before, capacity, first + i,
                                        query_output, row_output};
                walk = cover.walk;
                dir_run<false>(dir, walk, key, sink);
                if (boundary) {
                    walk.top = 0;
                    walk.emitted = query_skip + room;
                    *suspended = walk;
                }
            }
            return;
        }
    }
    DirWalk walk;
    if (!dir_begin(dir, grids[i], query_skip, resume, walk)) {
        if (plan.starts && !lane) *fault = 1;
        return;
    }
    auto sink = batch::entry_sink(plan, start, end, straddles, first + i,
                                  query_output, row_output);
    if constexpr (Warp)
        dir_run_warp(dir, walk, key, sink, lane);
    else
        dir_run<false>(dir, walk, key, sink);
    if (straddles && !lane) {
        walk.emitted = query_skip + (capacity - start);
        *suspended = walk;
    }
    if (plan.starts && !lane && sink.slot != end) *fault = 1;
}

bool current_context(int* device, void** context) noexcept {
    CUcontext current = nullptr;
    if (cudaGetDevice(device) != cudaSuccess ||
        cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
        return false;
    *context = current;
    return true;
}

// The suspended walk of the view's form, the record its straddling query
// writes whole: a cursor's form is fixed by its view, and the next page
// copies exactly this many bytes. `view` passed valid_payload.
uint64_t resume_bytes(const CandidateIndexView& view) noexcept {
    return static_cast<const Payload*>(view.strategy_payload)->directory.level
               ? sizeof(DirWalk)
               : sizeof(QtWalk);
}

CandidateStatus requirements(int device, void* context, uint64_t queries,
                             uint64_t resume_bytes, CandidateBatchPaging paging,
                             CandidateCursorRequirements* output) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::BatchRequirements);
    batch::Layout layout{};
    const auto status = batch::layout(device, context, queries, resume_bytes,
                                      &layout, 0, sizeof(QueryGrid), paging);
    if (status == CandidateStatus::Success)
        *output = {layout.bytes, batch::alignment};
    return status;
}

CandidateStatus batch_requirements(const CandidateIndexView& view,
                                   uint64_t queries, CandidateBatchPaging paging,
                                   CandidateCursorRequirements* output) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::BatchRequirements);
    if (!valid_payload(view)) return CandidateStatus::BadView;
    int device = -1;
    void* context = nullptr;
    if (!current_context(&device, &context)) return CandidateStatus::DeviceError;
    return requirements(device, context, queries, resume_bytes(view), paging,
                        output);
}

bool disjoint(const void* a, uint64_t a_bytes, const void* b,
              uint64_t b_bytes) noexcept {
    if (!a_bytes || !b_bytes) return true;
    const auto aa = reinterpret_cast<uintptr_t>(a);
    const auto bb = reinterpret_cast<uintptr_t>(b);
    if (a_bytes > UINTPTR_MAX - aa || b_bytes > UINTPTR_MAX - bb)
        return false;
    return aa + a_bytes <= bb || bb + b_bytes <= aa;
}

CandidateStatus batch_spans(const CandidateIndexView& view,
                            CandidateBatchQueries queries, void* storage,
                            uint64_t storage_bytes, void* stream_value,
                            batch::Spans* out) {
    if (!valid_payload(view)) return CandidateStatus::BadView;
    const auto* payload =
        static_cast<const Payload*>(view.strategy_payload);
    if (!payload->owner.validate(payload->owner.state, payload,
                                 view.original_rows, stream_value))
        return CandidateStatus::BadView;
    int device = -1;
    void* context = nullptr;
    batch::Layout layout{};
    if (!current_context(&device, &context)) return CandidateStatus::DeviceError;
    if (const auto status =
            batch::layout(device, context, queries.count, resume_bytes(view),
                          &layout, 0, sizeof(QueryGrid), queries.paging);
        status != CandidateStatus::Success)
        return status;
    if (queries.count > UINT64_MAX / sizeof(CandidateBox))
        return CandidateStatus::Capacity;
    const bool directory = payload->directory.level;
    if (!batch::valid_schedule(queries.schedule) ||
        (queries.result != CandidateBatchResult::Candidates &&
         (!directory ||
          (queries.result != CandidateBatchResult::ExactPoints &&
           queries.result != CandidateBatchResult::CellSuperset))))
        return CandidateStatus::BadQuery;
    if (!storage || storage_bytes < layout.bytes ||
        reinterpret_cast<uintptr_t>(storage) % batch::alignment)
        return CandidateStatus::Capacity;
    if (!device_allocation(storage) ||
        (queries.count && !device_allocation(queries.boxes)) ||
        !disjoint(storage, layout.bytes, queries.boxes,
                  queries.count * sizeof(CandidateBox)))
        return CandidateStatus::BadView;
    *out = batch::spans(storage, layout);
    return CandidateStatus::Success;
}

// Whether both output arrays of `capacity` entries are device memory that
// overlaps neither each other, the storage nor the query boxes.
bool disjoint_outputs(CandidateBatchQueries queries, const batch::Spans& spans,
                      uint64_t* query_output, uint64_t* row_output,
                      uint64_t capacity) {
    const auto out_bytes = capacity * sizeof(uint64_t);
    if (!device_allocation(query_output) || !device_allocation(row_output) ||
        !disjoint(query_output, out_bytes, row_output, out_bytes))
        return false;
    for (const auto* out : {query_output, row_output})
        if (!disjoint(out, out_bytes, spans.control, spans.layout.bytes) ||
            !disjoint(out, out_bytes, queries.boxes,
                      queries.count * sizeof(CandidateBox)))
            return false;
    return true;
}

CandidateStatus batch_initialize(const CandidateIndexView& view,
                                 CandidateBatchQueries queries, void* storage,
                                 uint64_t storage_bytes,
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
                           uint64_t storage_bytes,
                           CandidateBatchContinuation* continuation,
                           uint64_t* query_output, uint64_t* row_output,
                           uint64_t capacity, uint64_t* output_count,
                           void* stream_value,
                           CandidateWork* work) noexcept {
    if (output_count) *output_count = 0;
    if (!output_count || !continuation) return CandidateStatus::BadQuery;
    if (!capacity || capacity > UINT64_MAX / sizeof(uint64_t))
        return CandidateStatus::Capacity;
    batch::Spans spans{};
    const auto status = batch_spans(view, queries, storage, storage_bytes,
                                    stream_value, &spans);
    if (status != CandidateStatus::Success) return status;
    if (!disjoint_outputs(queries, spans, query_output, row_output, capacity))
        return CandidateStatus::BadView;
    const auto first = continuation->next_query;
    if (first > queries.count ||
        (first == queries.count && continuation->skip))
        return CandidateStatus::BadQuery;
    const auto device = device_view(view);
    if (first == queries.count || !device.active_rows) {
        *continuation = {queries.count, 0, continuation->chunk};
        return CandidateStatus::Done;
    }
    const auto boxes = queries.boxes;
    const auto schedule = queries.schedule;
    const auto* payload = static_cast<const Payload*>(view.strategy_payload);
    const DirectoryView dir{device, payload->directory.offsets,
                            payload->directory.points,
                            payload->directory.level,
                            uint32_t(queries.result)};
    const bool directory = dir.level;
    const auto grid = [](uint64_t chunk, bool warp) {
        return static_cast<unsigned>(
            ((warp ? chunk * 32 : chunk) + batch::threads - 1) /
            batch::threads);
    };
    int device_id = -1;
    void* context = nullptr;
    if (!current_context(&device_id, &context)) return CandidateStatus::DeviceError;
    const auto lanes = batch::hardware(device_id).lanes;
    const auto cooperative_limit =
        directory ? directory_cooperative_limit(dir.mode, device.active_rows,
                                                lanes)
                  : batch_cooperative_limit(lanes, device.active_rows);
    const auto launch_count = [&](uint64_t begin, uint64_t chunk,
                                  uint64_t skip, const batch::Spans& page,
                                  cudaStream_t stream, CandidateWork* work) {
        const bool warp =
            batch::cooperative(schedule, chunk, cooperative_limit);
        auto* grids = static_cast<QueryGrid*>(page.entries);
        const auto quantize = static_cast<unsigned>(std::min<uint64_t>(
            65535, (4 * chunk + batch::threads - 1) / batch::threads));
        if (!batch::launch(work, quantize_queries, quantize, stream, device,
                           boxes, begin, chunk, grids))
            return false;
        if (directory) {
            const auto* resume = static_cast<const DirWalk*>(page.resume_read);
            auto launch = [&](auto kernel) {
                return batch::launch(work, kernel, grid(chunk, warp), stream,
                                     dir, boxes, grids, begin, chunk, skip,
                                     capacity, resume, page.counts, page.order,
                                     page.control);
            };
            return warp ? launch(dir_count<true>) : launch(dir_count<false>);
        }
        const auto* resume = static_cast<const QtWalk*>(page.resume_read);
        auto launch = [&](auto kernel) {
            return batch::launch(work, kernel, grid(chunk, warp), stream,
                                 device, grids, begin, chunk, skip, capacity,
                                 resume, page.counts, page.order,
                                 page.control);
        };
        return warp ? launch(count_candidates<true>)
                    : launch(count_candidates<false>);
    };
    const auto launch_scatter =
        [&](uint64_t begin, uint64_t chunk, uint64_t skip,
            uint64_t page_capacity, uint64_t* queries_out,
            uint64_t* rows_out, const batch::Spans& page,
            cudaStream_t stream, CandidateWork* work) {
            const bool warp =
                batch::cooperative(schedule, chunk, cooperative_limit);
            const auto* grids = static_cast<const QueryGrid*>(page.entries);
            if (directory) {
                const auto* resume =
                    static_cast<const DirWalk*>(page.resume_read);
                auto* suspended = static_cast<DirWalk*>(page.resume_write);
                auto launch = [&](auto kernel) {
                    return batch::launch(
                        work, kernel, grid(chunk, warp), stream, dir, boxes,
                        grids, begin, chunk, skip, page.counts, page.offsets,
                        page_capacity, queries_out, rows_out, resume,
                        suspended, page.order, page.control, batch::Plan{},
                        nullptr);
                };
                return warp ? launch(dir_scatter<true>)
                            : launch(dir_scatter<false>);
            }
            const auto* resume = static_cast<const QtWalk*>(page.resume_read);
            auto* suspended = static_cast<QtWalk*>(page.resume_write);
            auto launch = [&](auto kernel) {
                return batch::launch(
                    work, kernel, grid(chunk, warp), stream, device, grids,
                    begin, chunk, skip, page.counts, page.offsets,
                    page_capacity, queries_out, rows_out, resume, suspended,
                    page.order, page.control, batch::Plan{}, nullptr);
            };
            return warp ? launch(scatter_candidates<true>)
                        : launch(scatter_candidates<false>);
        };
    const cugeo_geometry_cuda_primitive_context primitive{
        sizeof(cugeo_geometry_cuda_primitive_context), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
        CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, device_id, 0, context, stream_value};
    const batch::Domain domain{
        nullptr,
        {device.root.xmin, device.root.ymin, device.root.xmax,
         device.root.ymax}};
    return batch::next_page(
        primitive, spans, queries.count, continuation, query_output,
        row_output, capacity, output_count, queries.boxes, domain,
        batch::sort_threshold(
            schedule, directory ? directory_sort_threshold(
                                      dir.mode, device.active_rows)
                                : qt_sort_threshold(lanes)),
        launch_count,
        launch_scatter, work);
}

// The view's kernels and schedule as one plan or planned page launches them.
struct Planned {
    DeviceView device;
    DirectoryView dir;
    // The count pass's limit, then a page's.
    uint64_t cooperative_limit;
    uint64_t page_limit;
    int device_id;
    void* context;
};

bool planned(const CandidateIndexView& view, CandidateBatchQueries queries,
             Planned* out) noexcept {
    const auto* payload = static_cast<const Payload*>(view.strategy_payload);
    out->device = device_view(view);
    out->dir = {out->device, payload->directory.offsets,
                payload->directory.points, payload->directory.level,
                uint32_t(queries.result)};
    if (!current_context(&out->device_id, &out->context)) return false;
    const auto h = batch::hardware(out->device_id);
    const auto points = out->device.active_rows;
    out->cooperative_limit =
        out->dir.level
            ? directory_cooperative_limit(out->dir.mode, points, h.lanes)
            : batch_cooperative_limit(h.lanes, points);
    out->page_limit =
        out->dir.level
            ? directory_page_cooperative_limit(out->dir.mode, points, h.lanes)
            : planned_page_cooperative_limit(h.lanes, h.l2, points);
    return true;
}

unsigned launch_grid(uint64_t entries, bool warp) {
    return static_cast<unsigned>(
        ((warp ? entries * 32 : entries) + batch::threads - 1) /
        batch::threads);
}

CandidateStatus batch_plan(const CandidateIndexView& view,
                           CandidateBatchQueries queries, void* storage,
                           uint64_t storage_bytes, uint64_t first,
                           uint64_t count, uint64_t* total, uint64_t* selected,
                           void* stream_value, CandidateWork* work) noexcept {
    batch::Spans spans{};
    const auto status = batch_spans(view, queries, storage, storage_bytes,
                                    stream_value, &spans);
    if (status != CandidateStatus::Success) return status;
    Planned k{};
    if (!planned(view, queries, &k)) return CandidateStatus::BadView;
    const auto boxes = queries.boxes;
    const auto launch_count = [&](uint64_t begin, uint64_t chunk,
                                  const batch::Spans& plan,
                                  cudaStream_t stream, CandidateWork* work) {
        if (!k.device.active_rows)
            return cudaMemsetAsync(plan.counts, 0, chunk * sizeof(uint64_t),
                                   stream) == cudaSuccess;
        const bool warp =
            batch::cooperative(queries.schedule, chunk, k.cooperative_limit);
        auto* grids = static_cast<QueryGrid*>(plan.entries);
        const auto quantize = static_cast<unsigned>(std::min<uint64_t>(
            65535, (4 * chunk + batch::threads - 1) / batch::threads));
        if (!batch::launch(work, quantize_queries, quantize, stream, k.device,
                           boxes, begin, chunk, grids))
            return false;
        const auto blocks = launch_grid(chunk, warp);
        if (k.dir.level) {
            auto launch = [&](auto kernel) {
                return batch::launch(work, kernel, blocks, stream, k.dir,
                                     boxes, grids, begin, chunk, 0,
                                     UINT64_MAX - 1, nullptr, plan.counts,
                                     nullptr, plan.control);
            };
            return warp ? launch(dir_count<true>) : launch(dir_count<false>);
        }
        auto launch = [&](auto kernel) {
            return batch::launch(work, kernel, blocks, stream, k.device, grids,
                                 begin, chunk, 0, UINT64_MAX - 1, nullptr,
                                 plan.counts, nullptr, plan.control);
        };
        return warp ? launch(count_candidates<true>)
                    : launch(count_candidates<false>);
    };
    const cugeo_geometry_cuda_primitive_context primitive{
        sizeof(cugeo_geometry_cuda_primitive_context), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
        CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, k.device_id, 0, k.context, stream_value};
    return batch::plan(primitive, spans, first, count, total, selected,
                       launch_count, work);
}

CandidateStatus batch_page(const CandidateIndexView& view,
                           CandidateBatchQueries queries, void* storage,
                           uint64_t storage_bytes,
                           const CandidateBatchPage& page,
                           uint64_t* query_output, uint64_t* row_output,
                           uint32_t* fault, void* stream_value,
                           CandidateWork* work) noexcept {
    batch::Spans spans{};
    const auto status = batch_spans(view, queries, storage, storage_bytes,
                                    stream_value, &spans);
    if (status != CandidateStatus::Success) return status;
    if (!page.rows) return CandidateStatus::BadQuery;
    Planned k{};
    if (!planned(view, queries, &k) ||
        !disjoint_outputs(queries, spans, query_output, row_output, page.rows))
        return CandidateStatus::BadView;
    void* read = nullptr;
    void* write = nullptr;
    const auto plan = batch::planned_page(spans, page, &read, &write);
    const auto entries = batch::planned_entries(page);
    const bool warp = batch::cooperative(
        queries.schedule, batch::planned_queries(page), k.page_limit);
    const auto* grids = static_cast<const QueryGrid*>(spans.entries);
    auto stream = static_cast<cudaStream_t>(stream_value);
    const auto grid = launch_grid(entries, warp);
    bool launched = false;
    if (k.dir.level) {
        const auto* resume = static_cast<const DirWalk*>(read);
        auto* suspended = static_cast<DirWalk*>(write);
        auto launch = [&](auto kernel) {
            return batch::launch(work, kernel, grid, stream, k.dir,
                                 queries.boxes, grids, page.first, entries, 0,
                                 spans.counts, spans.offsets, page.rows,
                                 query_output, row_output, resume, suspended,
                                 nullptr, spans.control, plan, fault);
        };
        launched =
            warp ? launch(dir_scatter<true>) : launch(dir_scatter<false>);
    } else {
        const auto* resume = static_cast<const QtWalk*>(read);
        auto* suspended = static_cast<QtWalk*>(write);
        auto launch = [&](auto kernel) {
            return batch::launch(work, kernel, grid, stream, k.device, grids,
                                 page.first, entries, 0, spans.counts,
                                 spans.offsets, page.rows, query_output,
                                 row_output, resume, suspended, nullptr,
                                 spans.control, plan, fault);
        };
        launched = warp ? launch(scatter_candidates<true>)
                        : launch(scatter_candidates<false>);
    }
    if (launched) return CandidateStatus::Success;
    cudaStreamSynchronize(stream);
    return CandidateStatus::DeviceError;
}

void batch_destroy(const CandidateIndexView&, void*, uint64_t,
                   void* stream_value) noexcept {
    cudaStreamSynchronize(static_cast<cudaStream_t>(stream_value));
}

}  // namespace

const CandidateBatchOperations batch_operations{
    batch_requirements, batch_initialize, batch_next, batch_destroy,
    batch_plan,         batch_page};

CandidateStatus batch_requirements_before_build(
    const cugeo_geometry_cuda_primitive_context& context, uint64_t queries,
    CandidateBatchPaging paging, CandidateCursorRequirements* output) noexcept {
    return requirements(context.device, context.context, queries,
                        sizeof(QtWalk), paging, output);
}

}  // namespace cugeo_geometry_cuda::index::quadtree
