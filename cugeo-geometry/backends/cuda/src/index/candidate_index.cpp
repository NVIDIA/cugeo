// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "candidate_index.h"

#include "../primitives/call_site.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cugeo_geometry_cuda::index {
namespace {

bool checked_add(std::uint64_t* target, std::uint64_t value) {
    if (value > UINT64_MAX - *target) return false;
    *target += value;
    return true;
}

bool known_index_kind(CandidateIndexKind kind) {
    switch (kind) {
        case CandidateIndexKind::Unpruned:
        case CandidateIndexKind::BinaryBvh:
        case CandidateIndexKind::PackedStr:
        case CandidateIndexKind::Quadtree:
            return true;
    }
    return false;
}

bool valid_query_box(const CandidateBox& box) {
    return std::isfinite(box.xmin) && std::isfinite(box.ymin) &&
           std::isfinite(box.xmax) && std::isfinite(box.ymax) &&
           box.xmin <= box.xmax && box.ymin <= box.ymax;
}

bool valid_view(const CandidateIndexView& view,
                CandidateOwnerIdentity owner,
                std::uint64_t generation) {
    if (!known_index_kind(view.kind) ||
        view.kind == CandidateIndexKind::Unpruned ||
        !same_owner(view.owner, owner) || view.generation != generation ||
        view.active_rows > view.original_rows || !view.strategy_payload ||
        !view.operations || !view.lifetime || !view.lifetime->retain ||
        !view.lifetime->release)
        return false;
    const auto* operations = view.operations;
    return operations->requirements && operations->initialize &&
           operations->next && operations->telemetry && operations->destroy;
}

bool valid_alignment(std::uint64_t value) {
    return value && !(value & (value - 1));
}

bool same_build_telemetry(const CandidateBuildTelemetry& left,
                          const CandidateBuildTelemetry& right) {
    return left.selected == right.selected &&
           left.decline == right.decline &&
           left.view_generation == right.view_generation &&
           left.original_rows == right.original_rows &&
           left.active_rows == right.active_rows &&
           left.build_scratch_bytes == right.build_scratch_bytes &&
           left.retained_bytes == right.retained_bytes &&
           left.build_peak_bytes == right.build_peak_bytes &&
           left.nodes == right.nodes && left.leaves == right.leaves &&
           left.depth == right.depth;
}

}  // namespace

CandidateCursor::CandidateCursor(CandidateCursor&& other) noexcept
    : snapshot(other.snapshot),
      storage(other.storage),
      storage_bytes(other.storage_bytes),
      state(other.state),
      terminal_status(other.terminal_status) {
    other.snapshot = {};
    other.storage = nullptr;
    other.storage_bytes = 0;
    other.state = CandidateCursorState::Empty;
    other.terminal_status = CandidateStatus::BadView;
}

bool same_owner(const CandidateOwnerIdentity& left,
                const CandidateOwnerIdentity& right) noexcept {
    return left.geometry_hi == right.geometry_hi &&
           left.geometry_lo == right.geometry_lo &&
           left.row_domain_hi == right.row_domain_hi &&
           left.row_domain_lo == right.row_domain_lo;
}

bool accumulate_candidate_telemetry(
    CandidateTelemetry* total, const CandidateTelemetry& addition) noexcept {
    if (!total || !same_build_telemetry(total->build, addition.build))
        return false;
    auto candidate = *total;
    auto& traversal = candidate.traversal;
    const auto& other_traversal = addition.traversal;
    auto& consumer = candidate.consumer;
    const auto& other_consumer = addition.consumer;
    if (!checked_add(&traversal.visited_nodes,
                     other_traversal.visited_nodes) ||
        !checked_add(&traversal.visited_leaves,
                     other_traversal.visited_leaves) ||
        !checked_add(&traversal.candidate_rows,
                     other_traversal.candidate_rows) ||
        !checked_add(&traversal.pages, other_traversal.pages) ||
        !checked_add(&traversal.capacity_retries,
                     other_traversal.capacity_retries) ||
        !checked_add(&consumer.refinement_rows,
                     other_consumer.refinement_rows) ||
        !checked_add(&consumer.exact_match_rows,
                     other_consumer.exact_match_rows))
        return false;
    *total = candidate;
    return true;
}

CandidateStatus create_candidate_cursor(
    const CandidateIndexView& view, CandidateOwnerIdentity expected_owner,
    std::uint64_t expected_generation, CandidateBox query, void* storage,
    std::uint64_t storage_bytes, void* stream,
    CandidateCursor* output) noexcept {
    if (!output || output->state != CandidateCursorState::Empty ||
        !valid_view(view, expected_owner, expected_generation))
        return CandidateStatus::BadView;
    if (!valid_query_box(query)) return CandidateStatus::BadQuery;
    const auto required = view.operations->requirements(view);
    if (!valid_alignment(required.alignment) ||
        required.bytes > storage_bytes ||
        (required.bytes &&
         (!storage || reinterpret_cast<std::uintptr_t>(storage) %
                          required.alignment)))
        return CandidateStatus::Capacity;
    if (!view.lifetime->retain(view)) return CandidateStatus::BadView;
    const auto status = view.operations->initialize(
        view, query, storage, storage_bytes, stream);
    if (status != CandidateStatus::Success) {
        view.operations->destroy(view, storage, storage_bytes, stream);
        view.lifetime->release(view);
        return status;
    }
    output->snapshot = view;
    output->storage = storage;
    output->storage_bytes = storage_bytes;
    output->state = CandidateCursorState::Active;
    output->terminal_status = CandidateStatus::BadView;
    return CandidateStatus::Success;
}

CandidateStatus candidate_cursor_next(CandidateCursor* cursor,
                                      std::uint64_t* output,
                                      std::uint64_t capacity,
                                      std::uint64_t* output_count,
                                      void* stream) noexcept {
    if (!output_count) {
        if (cursor && cursor->state == CandidateCursorState::Active) {
            cursor->state = CandidateCursorState::Terminal;
            cursor->terminal_status = CandidateStatus::BadQuery;
        }
        return CandidateStatus::BadQuery;
    }
    *output_count = 0;
    if (!cursor || cursor->state == CandidateCursorState::Empty)
        return CandidateStatus::BadView;
    if (cursor->state == CandidateCursorState::Done)
        return CandidateStatus::Done;
    if (cursor->state == CandidateCursorState::Terminal)
        return cursor->terminal_status;
    if (!capacity) return CandidateStatus::Capacity;
    if (!output) {
        cursor->state = CandidateCursorState::Terminal;
        cursor->terminal_status = CandidateStatus::BadQuery;
        return cursor->terminal_status;
    }
    std::uint64_t candidate_count = 0;
    const auto status = cursor->snapshot.operations->next(
        cursor->snapshot, cursor->storage, cursor->storage_bytes, output,
        capacity, &candidate_count, stream);
    switch (status) {
        case CandidateStatus::Success:
            if (!candidate_count || candidate_count > capacity) {
                cursor->state = CandidateCursorState::Terminal;
                cursor->terminal_status = CandidateStatus::DeviceError;
                return cursor->terminal_status;
            }
            *output_count = candidate_count;
            return status;
        case CandidateStatus::Done:
            if (candidate_count > capacity) {
                cursor->state = CandidateCursorState::Terminal;
                cursor->terminal_status = CandidateStatus::DeviceError;
                return cursor->terminal_status;
            }
            cursor->state = CandidateCursorState::Done;
            *output_count = candidate_count;
            return status;
        case CandidateStatus::Capacity:
            if (candidate_count) {
                cursor->state = CandidateCursorState::Terminal;
                cursor->terminal_status = CandidateStatus::DeviceError;
                return cursor->terminal_status;
            }
            return status;
        case CandidateStatus::Progress:
            if (candidate_count) {
                cursor->state = CandidateCursorState::Terminal;
                cursor->terminal_status = CandidateStatus::DeviceError;
                return cursor->terminal_status;
            }
            return status;
        case CandidateStatus::BadView:
        case CandidateStatus::BadQuery:
        case CandidateStatus::DeviceError:
        case CandidateStatus::Cancelled:
            cursor->state = CandidateCursorState::Terminal;
            cursor->terminal_status = status;
            return status;
    }
    cursor->state = CandidateCursorState::Terminal;
    cursor->terminal_status = CandidateStatus::DeviceError;
    return cursor->terminal_status;
}

CandidateStatus candidate_cursor_telemetry(
    const CandidateCursor* cursor, CandidateTelemetry* telemetry,
    void* stream) noexcept {
    if (!cursor || cursor->state == CandidateCursorState::Empty || !telemetry)
        return CandidateStatus::BadView;
    return cursor->snapshot.operations->telemetry(
        cursor->snapshot, cursor->storage, cursor->storage_bytes, telemetry,
        stream);
}

void destroy_candidate_cursor(CandidateCursor* cursor, void* stream) noexcept {
    if (!cursor || cursor->state == CandidateCursorState::Empty) return;
    const auto snapshot = cursor->snapshot;
    snapshot.operations->destroy(snapshot, cursor->storage,
                                 cursor->storage_bytes, stream);
    snapshot.lifetime->release(snapshot);
    cursor->snapshot = {};
    cursor->storage = nullptr;
    cursor->storage_bytes = 0;
    cursor->state = CandidateCursorState::Empty;
    cursor->terminal_status = CandidateStatus::BadView;
}

CandidateBatchCursor::CandidateBatchCursor(
    CandidateBatchCursor&& other) noexcept
    : snapshot(other.snapshot),
      queries(other.queries),
      storage(other.storage),
      storage_bytes(other.storage_bytes),
      continuation(other.continuation),
      pages(other.pages),
      candidate_rows(other.candidate_rows),
      plan_first(other.plan_first),
      plan_selected(other.plan_selected),
      plan_capacity(other.plan_capacity),
      plan_total(other.plan_total),
      plan_submitted(other.plan_submitted),
      work(other.work),
      state(other.state),
      terminal_status(other.terminal_status) {
    other.snapshot = {};
    other.queries = {};
    other.storage = nullptr;
    other.storage_bytes = 0;
    other.continuation = {};
    other.pages = 0;
    other.candidate_rows = 0;
    other.plan_first = other.plan_selected = other.plan_capacity = 0;
    other.plan_total = other.plan_submitted = 0;
    other.work = {};
    other.state = CandidateCursorState::Empty;
    other.terminal_status = CandidateStatus::BadView;
}

namespace {

const CandidateBatchOperations* batch_operations(
    const CandidateIndexView& view) {
    const auto* batch = view.operations ? view.operations->batch : nullptr;
    return batch && batch->requirements && batch->initialize && batch->next &&
                   batch->destroy
               ? batch
               : nullptr;
}

bool plans(const CandidateBatchOperations* batch) {
    return batch->plan && batch->page;
}

CandidateStatus terminal(CandidateBatchCursor* cursor,
                         CandidateStatus status) {
    cursor->state = CandidateCursorState::Terminal;
    cursor->terminal_status = status;
    return status;
}

}  // namespace

CandidateStatus candidate_batch_requirements(
    const CandidateIndexView& view, std::uint64_t query_count,
    CandidateBatchPaging paging, CandidateCursorRequirements* output) noexcept {
    const auto* batch = batch_operations(view);
    if (batch && (paging == CandidateBatchPaging::Continuation ||
                  (paging == CandidateBatchPaging::Planned && plans(batch))))
        return batch->requirements(view, query_count, paging, output);
    *output = {0, 0};
    return CandidateStatus::Success;
}

CandidateStatus create_candidate_batch_cursor(
    const CandidateIndexView& view, CandidateOwnerIdentity expected_owner,
    std::uint64_t expected_generation, CandidateBatchQueries queries,
    void* storage, std::uint64_t storage_bytes, void* stream,
    CandidateBatchCursor* output) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(
        cugeo_geometry_cuda::primitives::CallSite::BatchCursor);
    if (!output || output->state != CandidateCursorState::Empty ||
        !valid_view(view, expected_owner, expected_generation))
        return CandidateStatus::BadView;
    const auto* batch = batch_operations(view);
    if (!batch) return CandidateStatus::BadView;
    if (queries.count && !queries.boxes) return CandidateStatus::BadQuery;
    if (queries.paging != CandidateBatchPaging::Continuation &&
        (queries.paging != CandidateBatchPaging::Planned || !plans(batch) ||
         queries.result != CandidateBatchResult::Candidates))
        return CandidateStatus::BadQuery;
    CandidateCursorRequirements required{};
    if (const auto status =
            batch->requirements(view, queries.count, queries.paging, &required);
        status != CandidateStatus::Success)
        return status;
    if (!valid_alignment(required.alignment) ||
        required.bytes > storage_bytes ||
        (required.bytes &&
         (!storage || reinterpret_cast<std::uintptr_t>(storage) %
                          required.alignment)))
        return CandidateStatus::Capacity;
    if (!view.lifetime->retain(view)) return CandidateStatus::BadView;
    CandidateWork work{};
    const auto status = batch->initialize(view, queries, storage,
                                          storage_bytes, stream, &work);
    output->work = work;
    if (status != CandidateStatus::Success) {
        batch->destroy(view, storage, storage_bytes, stream);
        view.lifetime->release(view);
        return status;
    }
    output->snapshot = view;
    output->queries = queries;
    output->storage = storage;
    output->storage_bytes = storage_bytes;
    output->continuation = {};
    output->pages = 0;
    output->candidate_rows = 0;
    output->plan_first = output->plan_selected = output->plan_capacity = 0;
    output->plan_total = output->plan_submitted = 0;
    output->state = CandidateCursorState::Active;
    output->terminal_status = CandidateStatus::BadView;
    return CandidateStatus::Success;
}

CandidateStatus candidate_batch_cursor_next(CandidateBatchCursor* cursor,
                                            std::uint64_t* query_output,
                                            std::uint64_t* row_output,
                                            std::uint64_t capacity,
                                            std::uint64_t* output_count,
                                            void* stream) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(
        cugeo_geometry_cuda::primitives::CallSite::BatchCursor);
    if (!output_count) {
        if (cursor && cursor->state == CandidateCursorState::Active)
            terminal(cursor, CandidateStatus::BadQuery);
        return CandidateStatus::BadQuery;
    }
    *output_count = 0;
    if (!cursor || cursor->state == CandidateCursorState::Empty)
        return CandidateStatus::BadView;
    if (cursor->state == CandidateCursorState::Done)
        return CandidateStatus::Done;
    if (cursor->state == CandidateCursorState::Terminal)
        return cursor->terminal_status;
    if (!capacity) return CandidateStatus::Capacity;
    if (!query_output || !row_output ||
        cursor->queries.paging != CandidateBatchPaging::Continuation)
        return terminal(cursor, CandidateStatus::BadQuery);
    const auto* batch = batch_operations(cursor->snapshot);
    if (!batch) return terminal(cursor, CandidateStatus::BadView);
    auto continuation = cursor->continuation;
    std::uint64_t candidate_count = 0;
    const auto status = batch->next(
        cursor->snapshot, cursor->queries, cursor->storage,
        cursor->storage_bytes, &continuation, query_output, row_output,
        capacity, &candidate_count, stream, &cursor->work);
    const auto commit = [&] {
        cursor->continuation = continuation;
        ++cursor->pages;
        cursor->candidate_rows += candidate_count;
        *output_count = candidate_count;
    };
    switch (status) {
        case CandidateStatus::Success:
            if (!candidate_count || candidate_count > capacity)
                return terminal(cursor, CandidateStatus::DeviceError);
            commit();
            return status;
        case CandidateStatus::Done:
            if (candidate_count > capacity)
                return terminal(cursor, CandidateStatus::DeviceError);
            commit();
            cursor->state = CandidateCursorState::Done;
            return status;
        case CandidateStatus::Capacity:
            if (candidate_count)
                return terminal(cursor, CandidateStatus::DeviceError);
            return status;
        case CandidateStatus::Progress:
            if (candidate_count)
                return terminal(cursor, CandidateStatus::DeviceError);
            commit();
            return status;
        case CandidateStatus::BadView:
        case CandidateStatus::BadQuery:
        case CandidateStatus::DeviceError:
        case CandidateStatus::Cancelled:
            return terminal(cursor, status);
    }
    return terminal(cursor, CandidateStatus::DeviceError);
}

namespace {

// The active planned cursor's operations, or null after making it terminal
// with BadView or BadQuery.
const CandidateBatchOperations* planned(CandidateBatchCursor* cursor) {
    if (!cursor || cursor->state != CandidateCursorState::Active)
        return nullptr;
    const auto* batch = batch_operations(cursor->snapshot);
    if (!batch || !plans(batch)) {
        terminal(cursor, CandidateStatus::BadView);
        return nullptr;
    }
    if (cursor->queries.paging != CandidateBatchPaging::Planned) {
        terminal(cursor, CandidateStatus::BadQuery);
        return nullptr;
    }
    return batch;
}

CandidateStatus inactive(const CandidateBatchCursor* cursor) {
    if (!cursor || cursor->state == CandidateCursorState::Empty)
        return CandidateStatus::BadView;
    return cursor->state == CandidateCursorState::Terminal
               ? cursor->terminal_status
               : CandidateStatus::BadQuery;
}

}  // namespace

CandidateStatus candidate_batch_cursor_plan(CandidateBatchCursor* cursor,
                                            std::uint64_t first,
                                            std::uint64_t count,
                                            std::uint64_t capacity,
                                            std::uint64_t* pages,
                                            void* stream) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(
        cugeo_geometry_cuda::primitives::CallSite::BatchCursor);
    if (pages) *pages = 0;
    const auto* batch = planned(cursor);
    if (!batch) return inactive(cursor);
    if (!pages || !capacity || first > cursor->queries.count ||
        count > cursor->queries.count - first ||
        count > candidate_batch_plan_limit)
        return terminal(cursor, CandidateStatus::BadQuery);
    cursor->plan_first = first;
    cursor->plan_selected = cursor->plan_capacity = 0;
    cursor->plan_total = cursor->plan_submitted = 0;
    std::uint64_t total = 0;
    std::uint64_t selected = 0;
    const auto status =
        batch->plan(cursor->snapshot, cursor->queries, cursor->storage,
                    cursor->storage_bytes, first, count, &total, &selected,
                    stream, &cursor->work);
    if (status != CandidateStatus::Success) return terminal(cursor, status);
    cursor->plan_selected = selected;
    cursor->plan_capacity = capacity;
    cursor->plan_total = total;
    *pages = total / capacity + (total % capacity != 0);
    return total ? CandidateStatus::Success : CandidateStatus::Done;
}

CandidateStatus candidate_batch_cursor_page(CandidateBatchCursor* cursor,
                                            std::uint64_t* query_output,
                                            std::uint64_t* row_output,
                                            std::uint64_t* output_count,
                                            std::uint32_t* fault,
                                            void* stream) noexcept {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(
        cugeo_geometry_cuda::primitives::CallSite::BatchCursor);
    if (output_count) *output_count = 0;
    const auto* batch = planned(cursor);
    if (!batch) return inactive(cursor);
    if (!output_count || !query_output || !row_output || !fault ||
        cursor->plan_submitted >= cursor->plan_total)
        return terminal(cursor, CandidateStatus::BadQuery);
    const auto capacity = cursor->plan_capacity;
    const CandidateBatchPage page{
        cursor->plan_first, cursor->plan_selected, cursor->plan_submitted,
        std::min(capacity, cursor->plan_total - cursor->plan_submitted),
        cursor->plan_submitted / capacity, cursor->plan_total};
    const auto status = batch->page(cursor->snapshot, cursor->queries,
                                    cursor->storage, cursor->storage_bytes,
                                    page, query_output, row_output, fault,
                                    stream, &cursor->work);
    if (status != CandidateStatus::Success) return terminal(cursor, status);
    cursor->plan_submitted += page.rows;
    ++cursor->pages;
    cursor->candidate_rows += page.rows;
    *output_count = page.rows;
    return cursor->plan_submitted == cursor->plan_total
               ? CandidateStatus::Done
               : CandidateStatus::Success;
}

void destroy_candidate_batch_cursor(CandidateBatchCursor* cursor,
                                    void* stream) noexcept {
    if (!cursor || cursor->state == CandidateCursorState::Empty) return;
    const auto snapshot = cursor->snapshot;
    if (const auto* batch = batch_operations(snapshot))
        batch->destroy(snapshot, cursor->storage, cursor->storage_bytes,
                       stream);
    snapshot.lifetime->release(snapshot);
    CandidateBatchCursor released(std::move(*cursor));
    (void)released;
}

}  // namespace cugeo_geometry_cuda::index
