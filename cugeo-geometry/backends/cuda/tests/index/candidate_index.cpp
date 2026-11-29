// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/index/candidate_index.h"
#include "../../src/index/packed_str.h"
#include "../../src/index/quadtree.h"

#include <cstdint>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace {
using namespace cugeo_geometry_cuda::index;
std::uint64_t checks = 0;

void expect(bool value, const char* message) {
    ++checks;
    if (!value) throw std::runtime_error(message);
}

void expect(bool value, const std::string& message) {
    expect(value, message.c_str());
}

struct MockPayload {
    std::uint64_t retains = 0;
    std::uint64_t releases = 0;
    std::uint64_t initializes = 0;
    std::uint64_t destroys = 0;
    std::uint64_t nexts = 0;
    CandidateStatus initialize_status = CandidateStatus::Success;
    CandidateStatus next_status = CandidateStatus::Done;
    std::uint64_t next_count = 0;
};

MockPayload* mock(const CandidateIndexView& view) {
    return static_cast<MockPayload*>(
        const_cast<void*>(view.strategy_payload));
}

CandidateCursorRequirements mock_requirements(
    const CandidateIndexView&) noexcept {
    return {64, 64};
}

CandidateStatus mock_initialize(const CandidateIndexView& view, CandidateBox,
                                void*, std::uint64_t, void*) noexcept {
    ++mock(view)->initializes;
    return mock(view)->initialize_status;
}

CandidateStatus mock_next(const CandidateIndexView& view, void*, std::uint64_t,
                          std::uint64_t*, std::uint64_t,
                          std::uint64_t* count, void*) noexcept {
    ++mock(view)->nexts;
    if (count) *count = mock(view)->next_count;
    return mock(view)->next_status;
}

CandidateStatus mock_telemetry(const CandidateIndexView&, const void*,
                               std::uint64_t, CandidateTelemetry*,
                               void*) noexcept {
    return CandidateStatus::Success;
}

void mock_destroy(const CandidateIndexView& view, void*, std::uint64_t,
                  void*) noexcept {
    ++mock(view)->destroys;
}

bool mock_retain(const CandidateIndexView& view) noexcept {
    ++mock(view)->retains;
    return true;
}

void mock_release(const CandidateIndexView& view) noexcept {
    ++mock(view)->releases;
}

const CandidateCursorOperations mock_operations{
    mock_requirements, mock_initialize, mock_next, mock_telemetry,
    mock_destroy};
const CandidateViewLifetime mock_lifetime{mock_retain, mock_release};

CandidateIndexView mock_view(MockPayload* payload) {
    return {CandidateIndexKind::PackedStr,
            {1, 2, 3, 4},
            9,
            10,
            8,
            1024,
            payload,
            &mock_operations,
            &mock_lifetime};
}

void cursor_lifecycle_and_snapshot() {
    static_assert(!std::is_copy_constructible_v<CandidateCursor>);
    static_assert(!std::is_copy_assignable_v<CandidateCursor>);
    static_assert(std::is_move_constructible_v<CandidateCursor>);
    static_assert(!std::is_move_assignable_v<CandidateCursor>);
    alignas(64) std::uint8_t storage[128]{};
    MockPayload payload{};
    auto view = mock_view(&payload);
    CandidateCursor cursor{};
    auto unknown_view = view;
    unknown_view.kind = static_cast<CandidateIndexKind>(99);
    auto status = create_candidate_cursor(
        unknown_view, unknown_view.owner, unknown_view.generation,
        {0, 0, 1, 1}, storage, 64, nullptr, &cursor);
    expect(status == CandidateStatus::BadView && payload.retains == 0,
           "unknown strategy kind dispatched provider operations");

    for (auto query : {CandidateBox{NAN, 0, 1, 1},
                       CandidateBox{0, INFINITY, 1, 1},
                       CandidateBox{2, 0, 1, 1},
                       CandidateBox{0, 2, 1, 1}}) {
        status = create_candidate_cursor(view, view.owner, view.generation,
                                         query, storage, 64, nullptr, &cursor);
        expect(status == CandidateStatus::BadQuery && payload.retains == 0 &&
                   payload.initializes == 0 &&
                   cursor.state == CandidateCursorState::Empty,
               "malformed query box reached provider initialization");
    }

    status = create_candidate_cursor(
        view, view.owner, view.generation, {0, 0, 1, 1}, storage, 64,
        nullptr, &cursor);
    expect(status == CandidateStatus::Success &&
               cursor.state == CandidateCursorState::Active &&
               payload.retains == 1 && payload.initializes == 1,
           "cursor did not retain and initialize one immutable snapshot");

    view.generation = 99;
    view.owner.geometry_hi = 99;
    std::uint64_t page[2]{};
    std::uint64_t count = 99;
    status = candidate_cursor_next(&cursor, nullptr, 0, &count, nullptr);
    expect(status == CandidateStatus::Capacity && count == 0 &&
               payload.nexts == 0 &&
               cursor.state == CandidateCursorState::Active,
           "zero-capacity page consumed provider progress");

    payload.next_status = CandidateStatus::Done;
    payload.next_count = 0;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::Done && count == 0 &&
               payload.nexts == 1 &&
               cursor.state == CandidateCursorState::Done &&
               cursor.snapshot.generation == 9 &&
               cursor.snapshot.owner.geometry_hi == 1,
           "cursor next re-read a replaceable view");
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::Done && count == 0 &&
               payload.nexts == 1,
           "post-Done next redispatched provider storage");
    CandidateCursor moved(std::move(cursor));
    expect(cursor.state == CandidateCursorState::Empty &&
               moved.state == CandidateCursorState::Done &&
               payload.retains == 1,
           "cursor move did not transfer exactly one retained snapshot");
    destroy_candidate_cursor(&moved, nullptr);
    destroy_candidate_cursor(&moved, nullptr);
    destroy_candidate_cursor(&cursor, nullptr);
    expect(payload.destroys == 1 && payload.releases == 1 &&
               cursor.state == CandidateCursorState::Empty,
           "cursor destroy was not exactly-once and idempotent");

    status = create_candidate_cursor(
        mock_view(&payload), {8, 2, 3, 4}, 9, {0, 0, 1, 1}, storage, 64,
        nullptr, &cursor);
    expect(status == CandidateStatus::BadView && payload.retains == 1,
           "wrong owner retained strategy state");
    status = create_candidate_cursor(
        mock_view(&payload), {1, 2, 3, 4}, 8, {0, 0, 1, 1}, storage, 64,
        nullptr, &cursor);
    expect(status == CandidateStatus::BadView && payload.retains == 1,
           "wrong generation retained strategy state");
    status = create_candidate_cursor(
        mock_view(&payload), {1, 2, 3, 4}, 9, {0, 0, 1, 1}, storage + 1,
        64, nullptr, &cursor);
    expect(status == CandidateStatus::Capacity && payload.retains == 1,
           "misaligned cursor storage reached strategy initialization");

    payload.initialize_status = CandidateStatus::DeviceError;
    status = create_candidate_cursor(
        mock_view(&payload), {1, 2, 3, 4}, 9, {0, 0, 1, 1}, storage, 64,
        nullptr, &cursor);
    expect(status == CandidateStatus::DeviceError &&
               cursor.state == CandidateCursorState::Empty &&
               payload.retains == 2 && payload.releases == 2 &&
               payload.destroys == 2,
           "failed initialization did not rollback retained partial state");
    payload.initialize_status = CandidateStatus::Success;
    status = create_candidate_cursor(
        mock_view(&payload), {1, 2, 3, 4}, 9, {0, 0, 1, 1}, storage, 64,
        nullptr, &cursor);
    expect(status == CandidateStatus::Success &&
               cursor.state == CandidateCursorState::Active,
           "clean retry after initialization failure did not succeed");
    destroy_candidate_cursor(&cursor, nullptr);

    auto malformed = mock_view(&payload);
    malformed.active_rows = malformed.original_rows + 1;
    status = create_candidate_cursor(
        malformed, malformed.owner, malformed.generation, {0, 0, 1, 1},
        storage, 64, nullptr, &cursor);
    expect(status == CandidateStatus::BadView,
           "active row count exceeded original row domain");
}

void cursor_terminal_and_retry_state() {
    alignas(64) std::uint8_t storage[128]{};
    std::uint64_t page[2]{};
    MockPayload payload{};
    auto view = mock_view(&payload);
    CandidateCursor cursor{};
    auto open = [&] {
        const auto status = create_candidate_cursor(
            view, view.owner, view.generation, {0, 0, 1, 1}, storage, 64,
            nullptr, &cursor);
        expect(status == CandidateStatus::Success &&
                   cursor.state == CandidateCursorState::Active,
               "terminal-state test could not open cursor");
    };
    auto repeat_terminal = [&](CandidateStatus expected,
                               std::uint64_t provider_calls,
                               const char* message) {
        std::uint64_t count = 99;
        const auto status =
            candidate_cursor_next(&cursor, page, 1, &count, nullptr);
        expect(status == expected && count == 0 &&
                   payload.nexts == provider_calls,
               message);
        destroy_candidate_cursor(&cursor, nullptr);
    };

    open();
    std::uint64_t count = 99;
    auto status = candidate_cursor_next(&cursor, page, 1, nullptr, nullptr);
    expect(status == CandidateStatus::BadQuery && payload.nexts == 0 &&
               cursor.state == CandidateCursorState::Terminal,
           "null output count did not latch terminal BadQuery");
    repeat_terminal(CandidateStatus::BadQuery, 0,
                    "latched null-count failure redispatched provider");

    open();
    count = 99;
    status = candidate_cursor_next(&cursor, nullptr, 1, &count, nullptr);
    expect(status == CandidateStatus::BadQuery && count == 0 &&
               payload.nexts == 0 &&
               cursor.state == CandidateCursorState::Terminal,
           "null output did not latch terminal BadQuery");
    repeat_terminal(CandidateStatus::BadQuery, 0,
                    "latched null-output failure redispatched provider");

    payload.next_status = CandidateStatus::DeviceError;
    payload.next_count = 1;
    open();
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::DeviceError && count == 0 &&
               payload.nexts == 1 &&
               cursor.state == CandidateCursorState::Terminal,
           "provider failure published count or remained active");
    repeat_terminal(CandidateStatus::DeviceError, 1,
                    "latched provider failure redispatched provider");

    payload.next_status = CandidateStatus::Success;
    payload.next_count = 0;
    open();
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::DeviceError && count == 0 &&
               payload.nexts == 2 &&
               cursor.state == CandidateCursorState::Terminal,
           "empty Success did not latch nonprogress failure");
    repeat_terminal(CandidateStatus::DeviceError, 2,
                    "latched nonprogress failure redispatched provider");

    payload.next_status = CandidateStatus::Success;
    payload.next_count = 2;
    open();
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::DeviceError && count == 0 &&
               payload.nexts == 3 &&
               cursor.state == CandidateCursorState::Terminal,
           "over-capacity count did not latch provider violation");
    repeat_terminal(CandidateStatus::DeviceError, 3,
                    "latched over-capacity failure redispatched provider");

    payload.next_status = CandidateStatus::Cancelled;
    payload.next_count = 0;
    open();
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::Cancelled && count == 0 &&
               payload.nexts == 4 &&
               cursor.state == CandidateCursorState::Terminal,
           "Cancelled did not latch terminal state");
    repeat_terminal(CandidateStatus::Cancelled, 4,
                    "latched cancellation redispatched provider");

    for (auto provider_status : {CandidateStatus::BadQuery,
                                 CandidateStatus::BadView}) {
        payload.next_status = provider_status;
        payload.next_count = 0;
        open();
        count = 99;
        status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
        const auto provider_calls = payload.nexts;
        expect(status == provider_status && count == 0 &&
                   cursor.state == CandidateCursorState::Terminal,
               "provider query/view failure did not latch terminal state");
        repeat_terminal(provider_status, provider_calls,
                        "latched provider query/view failure redispatched");
    }

    payload.next_status = CandidateStatus::Capacity;
    payload.next_count = 0;
    open();
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    const auto capacity_calls = payload.nexts;
    expect(status == CandidateStatus::Capacity && count == 0 &&
               cursor.state == CandidateCursorState::Active,
           "non-consuming provider Capacity became terminal");
    payload.next_status = CandidateStatus::Done;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::Done && count == 0 &&
               payload.nexts == capacity_calls + 1 &&
               cursor.state == CandidateCursorState::Done,
           "retry after provider Capacity did not resume exactly once");
    destroy_candidate_cursor(&cursor, nullptr);

    payload.next_status = CandidateStatus::Capacity;
    payload.next_count = 1;
    open();
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    const auto invalid_capacity_calls = payload.nexts;
    expect(status == CandidateStatus::DeviceError && count == 0 &&
               cursor.state == CandidateCursorState::Terminal,
           "Capacity with output count remained retryable");
    repeat_terminal(CandidateStatus::DeviceError, invalid_capacity_calls,
                    "invalid Capacity redispatched provider");

    payload.next_status = CandidateStatus::Progress;
    payload.next_count = 0;
    open();
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    const auto progress_calls = payload.nexts;
    expect(status == CandidateStatus::Progress && count == 0 &&
               cursor.state == CandidateCursorState::Active,
           "consuming Progress did not preserve active cursor state");
    payload.next_status = CandidateStatus::Success;
    payload.next_count = 1;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::Success && count == 1 &&
               payload.nexts == progress_calls + 1 &&
               cursor.state == CandidateCursorState::Active,
           "Progress did not resume into an emitting page exactly once");
    payload.next_status = CandidateStatus::Done;
    payload.next_count = 0;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::Done && count == 0 &&
               payload.nexts == progress_calls + 2 &&
               cursor.state == CandidateCursorState::Done,
           "emitting page did not resume into terminal Done");
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    expect(status == CandidateStatus::Done && count == 0 &&
               payload.nexts == progress_calls + 2,
           "post-Progress Done redispatched provider storage");
    destroy_candidate_cursor(&cursor, nullptr);

    payload.next_status = CandidateStatus::Progress;
    payload.next_count = 1;
    open();
    count = 99;
    status = candidate_cursor_next(&cursor, page, 1, &count, nullptr);
    const auto invalid_progress_calls = payload.nexts;
    expect(status == CandidateStatus::DeviceError && count == 0 &&
               cursor.state == CandidateCursorState::Terminal,
           "Progress with output count remained active");
    repeat_terminal(CandidateStatus::DeviceError, invalid_progress_calls,
                    "invalid Progress redispatched provider");
}

void telemetry_aggregation() {
    CandidateTelemetry total{};
    total.build = {CandidateIndexKind::PackedStr,
                   CandidateDeclineReason::None,
                   7,
                   20,
                   18,
                   100,
                   200,
                   300,
                   4,
                   3,
                   2};
    total.traversal = {1, 2, 3, 4, 5};
    total.consumer = {6, 7};
    auto addition = total;
    expect(accumulate_candidate_telemetry(&total, addition) &&
               total.traversal.visited_nodes == 2 &&
               total.traversal.candidate_rows == 6 &&
               total.consumer.refinement_rows == 12,
           "checked telemetry aggregation changed field authority");

    addition.build.view_generation = 8;
    expect(!accumulate_candidate_telemetry(&total, addition),
           "telemetry combined different immutable views");
    addition.build = total.build;
    total.traversal.pages = std::numeric_limits<std::uint64_t>::max();
    addition.traversal.pages = 1;
    expect(!accumulate_candidate_telemetry(&total, addition),
           "telemetry counter overflow was not rejected");
}

}  // namespace

struct MockBatch {
    std::uint64_t initializes = 0;
    std::uint64_t nexts = 0;
    std::uint64_t destroys = 0;
    CandidateStatus next_status = CandidateStatus::Success;
    std::uint64_t next_count = 1;
    CandidateBatchContinuation next_continuation{};
};
MockBatch batch_state{};

CandidateStatus mock_batch_requirements(
    const CandidateIndexView&, std::uint64_t queries, CandidateBatchPaging,
    CandidateCursorRequirements* output) noexcept {
    *output = {64 + queries, 64};
    return CandidateStatus::Success;
}
CandidateStatus mock_batch_initialize(const CandidateIndexView&,
                                      CandidateBatchQueries, void*,
                                      std::uint64_t, void*,
                                      CandidateWork* work) noexcept {
    ++batch_state.initializes;
    ++work->kernel_launches;
    return CandidateStatus::Success;
}
CandidateStatus mock_batch_next(const CandidateIndexView&,
                                CandidateBatchQueries, void*, std::uint64_t,
                                CandidateBatchContinuation* continuation,
                                std::uint64_t*, std::uint64_t*,
                                std::uint64_t, std::uint64_t* count,
                                void*, CandidateWork* work) noexcept {
    ++batch_state.nexts;
    ++work->scalar_reads;
    *count = batch_state.next_count;
    // A provider may scribble on failure; only accepted pages commit.
    *continuation = batch_state.next_continuation;
    return batch_state.next_status;
}
void mock_batch_destroy(const CandidateIndexView&, void*, std::uint64_t,
                        void*) noexcept {
    ++batch_state.destroys;
}
const CandidateBatchOperations mock_batch_operations{
    mock_batch_requirements, mock_batch_initialize, mock_batch_next,
    mock_batch_destroy};
const CandidateCursorOperations mock_batch_cursor_operations{
    mock_requirements, mock_initialize, mock_next, mock_telemetry,
    mock_destroy, &mock_batch_operations};

void batch_cursor_lifecycle() {
    static_assert(!std::is_copy_constructible_v<CandidateBatchCursor>);
    static_assert(std::is_move_constructible_v<CandidateBatchCursor>);
    alignas(64) std::uint8_t storage[256]{};
    CandidateBox boxes[3]{};
    MockPayload payload{};
    auto view = mock_view(&payload);
    CandidateBatchCursor cursor{};
    CandidateCursorRequirements required{1, 1};
    expect(candidate_batch_requirements(view, 3,
                                        CandidateBatchPaging::Continuation,
                                        &required) ==
                   CandidateStatus::Success &&
               required.bytes == 0 &&
               create_candidate_batch_cursor(view, view.owner,
                                             view.generation, {boxes, 3},
                                             storage, 256, nullptr,
                                             &cursor) ==
                   CandidateStatus::BadView &&
               payload.retains == 0,
           "strategy without batch operations admitted a batch cursor");
    view.operations = &mock_batch_cursor_operations;
    expect(candidate_batch_requirements(view, 3,
                                        CandidateBatchPaging::Continuation,
                                        &required) ==
                   CandidateStatus::Success &&
               required.bytes == 67,
           "batch requirements did not dispatch to the strategy");
    expect(create_candidate_batch_cursor(view, view.owner, view.generation,
                                         {nullptr, 3}, storage, 256, nullptr,
                                         &cursor) ==
                   CandidateStatus::BadQuery &&
               payload.retains == 0,
           "missing query boxes reached batch initialization");
    expect(create_candidate_batch_cursor(view, view.owner, view.generation,
                                         {boxes, 3}, storage, 66, nullptr,
                                         &cursor) ==
                   CandidateStatus::Capacity &&
               payload.retains == 0,
           "short batch storage reached batch initialization");
    expect(create_candidate_batch_cursor(view, view.owner, view.generation,
                                         {boxes, 3}, storage, 256, nullptr,
                                         &cursor) ==
                   CandidateStatus::Success &&
               payload.retains == 1 && batch_state.initializes == 1 &&
               cursor.state == CandidateCursorState::Active,
           "batch cursor did not retain and initialize one snapshot");

    std::uint64_t queries[4]{};
    std::uint64_t rows[4]{};
    std::uint64_t count = 99;
    expect(candidate_batch_cursor_next(&cursor, queries, rows, 0, &count,
                                       nullptr) ==
                   CandidateStatus::Capacity &&
               count == 0 && batch_state.nexts == 0,
           "zero-capacity batch page consumed provider progress");

    batch_state.next_status = CandidateStatus::Success;
    batch_state.next_count = 4;
    batch_state.next_continuation = {1, 2, 8};
    expect(candidate_batch_cursor_next(&cursor, queries, rows, 4, &count,
                                       nullptr) ==
                   CandidateStatus::Success &&
               count == 4 && cursor.continuation.next_query == 1 &&
               cursor.continuation.skip == 2 && cursor.pages == 1 &&
               cursor.candidate_rows == 4,
           "accepted batch page did not commit its continuation");

    batch_state.next_status = CandidateStatus::Progress;
    batch_state.next_count = 0;
    batch_state.next_continuation = {2, 0, 16};
    expect(candidate_batch_cursor_next(&cursor, queries, rows, 4, &count,
                                       nullptr) ==
                   CandidateStatus::Progress &&
               count == 0 && cursor.continuation.next_query == 2 &&
               cursor.state == CandidateCursorState::Active,
           "zero-row Progress did not commit consumed queries");

    batch_state.next_status = CandidateStatus::Capacity;
    batch_state.next_continuation = {3, 0, 0};
    expect(candidate_batch_cursor_next(&cursor, queries, rows, 4, &count,
                                       nullptr) ==
                   CandidateStatus::Capacity &&
               cursor.continuation.next_query == 2 &&
               cursor.state == CandidateCursorState::Active,
           "retryable batch Capacity advanced the continuation");

    batch_state.next_status = CandidateStatus::Success;
    batch_state.next_count = 0;
    expect(candidate_batch_cursor_next(&cursor, queries, rows, 4, &count,
                                       nullptr) ==
                   CandidateStatus::DeviceError &&
               cursor.continuation.next_query == 2 &&
               cursor.state == CandidateCursorState::Terminal,
           "empty Success batch page was accepted");
    const auto nexts = batch_state.nexts;
    expect(candidate_batch_cursor_next(&cursor, queries, rows, 4, &count,
                                       nullptr) ==
                   CandidateStatus::DeviceError &&
               batch_state.nexts == nexts,
           "terminal batch cursor redispatched provider storage");

    CandidateBatchCursor moved(std::move(cursor));
    // Every dispatched next adds its work, the rejected ones too.
    expect(cursor.state == CandidateCursorState::Empty &&
               moved.state == CandidateCursorState::Terminal &&
               moved.continuation.next_query == 2 &&
               moved.work.kernel_launches == 1 &&
               moved.work.scalar_reads == batch_state.nexts &&
               !cursor.work.scalar_reads,
           "batch cursor move did not transfer its snapshot");
    destroy_candidate_batch_cursor(&moved, nullptr);
    destroy_candidate_batch_cursor(&moved, nullptr);
    expect(batch_state.destroys == 1 && payload.releases == 1 &&
               moved.state == CandidateCursorState::Empty,
           "batch cursor destroy was not exactly-once and idempotent");

    expect(create_candidate_batch_cursor(view, view.owner, view.generation,
                                         {boxes, 3}, storage, 256, nullptr,
                                         &cursor) ==
               CandidateStatus::Success,
           "batch cursor could not be recreated");
    batch_state.next_status = CandidateStatus::Done;
    batch_state.next_count = 3;
    batch_state.next_continuation = {3, 0, 0};
    expect(candidate_batch_cursor_next(&cursor, queries, rows, 4, &count,
                                       nullptr) ==
                   CandidateStatus::Done &&
               count == 3 && cursor.state == CandidateCursorState::Done &&
               cursor.continuation.next_query == 3,
           "final partial batch page did not complete the cursor");
    expect(candidate_batch_cursor_next(&cursor, queries, rows, 4, &count,
                                       nullptr) ==
                   CandidateStatus::Done &&
               count == 0,
           "post-Done batch page published rows");
    destroy_candidate_batch_cursor(&cursor, nullptr);
    expect(payload.releases == 2, "completed batch cursor leaked its view");
}

// packed_str_cooperative_limit on the GB10's properties (73,728 lanes, 24 MiB
// of L2) and the RTX 6000 Ada's (218,112, 96 MiB) over trees of 2^k rows:
// lane_scale(L) doubled until L2 times as much holds the tree, at most to
// 8 * lane_scale(L).
void str_limits() {
    const auto limit = [](std::uint64_t lanes, double l2, int k) {
        return packed_str_cooperative_limit(
            lanes, l2, packed_str_working_set_bytes(std::uint64_t{1} << k));
    };
    const std::uint64_t gb10[] = {65536, 131072, 262144, 524288, 524288, 524288};
    for (int k = 18; k <= 23; ++k)
        expect(limit(73728, 25165824.0, k) == gb10[k - 18],
               "GB10 packed STR limit over 2^" + std::to_string(k) + " rows");
    for (int k : {22, 23})
        expect(candidate_batch_plan_limit > limit(73728, 25165824.0, k),
               "a 2^20-query chunk over 2^" + std::to_string(k) +
                   " rows on the GB10 walks with a tile per query");
    const std::uint64_t ada[] = {131072, 131072, 131072, 131072, 131072,
                                 262144, 524288, 1048576};
    for (int k = 16; k <= 23; ++k)
        expect(limit(218112, 100663296.0, k) == ada[k - 16],
               "Ada packed STR limit over 2^" + std::to_string(k) + " rows");
    for (int k = 24; k <= 30; ++k)
        expect(limit(218112, 100663296.0, k) == candidate_batch_plan_limit,
               "Ada packed STR limit over 2^" + std::to_string(k) + " rows");
}

// quadtree::batch_cooperative_limit on the resident lanes of the RTX 6000 Ada
// (218,112), GB10 (73,728) and Thor (30,720) at the point counts
// traversal_benchmark --sweep measures (2^18 and 2^20 to 2^23):
// max(lane_scale(L) / 8, 4096) * (N / 2^20)^(1/4), rounded to nearest. Each
// lies inside its device's crossover bracket from the sweep's forced forms (at
// least the largest measured power-of-two query count at which the warp form
// beats the thread form, and below twice it, where the thread form wins),
// with one known miss among them: the Ada at 2^23 points, below its
// bracket. Thor's limits are the floor's; lane_scale(L) / 8 alone (2048)
// leaves them below. A known miss is a measured point where the limit lies
// outside its bracket or above 1.25 times the interpolated crossover. The
// A16 (L = 15360) and A30 (L = 114688), one sweep each, add known misses:
// the A16's limit at 2^18 points (2896) is 1.27 times its interpolated
// crossover; at 2^20 points (4096, the floor) it is above its bracket
// [2048, 4096) and 1.07 times the crossover; and the A30's at 2^21 to 2^23
// points (9742, 11585, 13777) are below their brackets.
void quadtree_limits() {
    struct Device {
        const char* name;
        std::uint64_t lanes;
        std::uint64_t limit[5];
        std::uint64_t warp_wins[5];
        bool inside[5];
    };
    const int points[] = {18, 20, 21, 22, 23};
    const Device devices[] = {
        {"Ada", 218112, {11585, 16384, 19484, 23170, 27554},
         {8192, 16384, 16384, 16384, 32768}, {true, true, true, true, false}},
        {"GB10", 73728, {5793, 8192, 9742, 11585, 13777},
         {4096, 8192, 8192, 8192, 8192}, {true, true, true, true, true}},
        {"Thor", 30720, {2896, 4096, 4871, 5793, 6889},
         {2048, 4096, 4096, 4096, 4096}, {true, true, true, true, true}},
    };
    for (const auto& d : devices)
        for (int i = 0; i < 5; ++i) {
            const auto limit = quadtree::batch_cooperative_limit(
                d.lanes, std::uint64_t{1} << points[i]);
            const auto at = std::string(d.name) + " quadtree limit over 2^" +
                            std::to_string(points[i]) + " points";
            expect(limit == d.limit[i], at);
            expect((limit >= d.warp_wins[i] && limit < 2 * d.warp_wins[i]) ==
                       d.inside[i],
                   at + (d.inside[i] ? " inside its crossover bracket"
                                     : " below its crossover bracket"));
        }
    expect(quadtree::batch_cooperative_limit(0, std::uint64_t{1} << 20) == 0,
           "no lanes give the thread walk");
    expect(quadtree::batch_cooperative_limit(1, std::uint64_t{1} << 20) == 4096,
           "one lane gets the floor");
    expect(quadtree::batch_cooperative_limit(UINT64_MAX,
                                             std::uint64_t{1} << 20) ==
               std::uint64_t{1} << 60,
           "the most lanes");
}

// The planned limits on the A16's properties (15,360 lanes, 2 MiB of L2),
// the GB10's and the RTX 6000 Ada's. Packed STR's planned limit doubles past
// continuation's for trees of more than 2^6 L2 of working set, which only
// the A16's 2^21- to 2^23-row trees reach; traversal_benchmark --sweep's
// forced planned forms put the tile form's crossover at [131072, 262144)
// queries over 2^21 rows and [262144, 524288) over 2^22, and past 1048576
// over 2^23. A plain quadtree page's limit doubles past
// batch_cooperative_limit for codes of more than 2^4 L2, which only the
// A16's 2^23-point tree reaches, where the warp page wins at 11,993 and
// 20,776 queries.
void planned_limits() {
    const auto str = [](std::uint64_t lanes, double l2, int k, bool planned) {
        const auto ws = packed_str_working_set_bytes(std::uint64_t{1} << k);
        return planned ? packed_str_planned_cooperative_limit(lanes, l2, ws)
                       : packed_str_cooperative_limit(lanes, l2, ws);
    };
    const double a16_l2 = 2097152.0;
    const std::uint64_t a16[] = {32768, 65536, 65536, 65536, 65536,
                                 131072, 262144, 524288};
    for (int k = 16; k <= 23; ++k)
        expect(str(15360, a16_l2, k, true) == a16[k - 16],
               "A16 planned packed STR limit over 2^" + std::to_string(k) +
                   " rows");
    for (int k = 16; k <= 20; ++k)
        expect(str(15360, a16_l2, k, true) == str(15360, a16_l2, k, false),
               "A16 planned packed STR limit is continuation's over 2^" +
                   std::to_string(k) + " rows");
    for (int k = 16; k <= 23; ++k)
        for (const auto& [lanes, l2] :
             {std::pair{std::uint64_t{73728}, 25165824.0},
              std::pair{std::uint64_t{218112}, 100663296.0}})
            expect(str(lanes, l2, k, true) == str(lanes, l2, k, false),
                   "GB10 and Ada planned packed STR limits are "
                   "continuation's over 2^" + std::to_string(k) + " rows");
    // Each doubling boundary of the A16's planned packed STR limit: a working
    // set of exactly 2^k L2 bytes is held, one byte-ulp more is not.
    const std::pair<int, std::uint64_t> str_steps[] = {
        {0, 8192}, {1, 16384}, {2, 32768}, {6, 65536}, {7, 131072},
        {8, 262144}};
    for (const auto& [k, at] : str_steps) {
        const double edge = std::ldexp(a16_l2, k);
        const auto label = " 2^" + std::to_string(k) + " L2";
        expect(packed_str_planned_cooperative_limit(
                   15360, a16_l2, std::nextafter(edge, 0.0)) == at,
               "A16 planned packed STR limit just below" + label);
        expect(packed_str_planned_cooperative_limit(15360, a16_l2, edge) == at,
               "A16 planned packed STR limit at" + label);
        expect(packed_str_planned_cooperative_limit(
                   15360, a16_l2, std::nextafter(edge, 1e300)) == 2 * at,
               "A16 planned packed STR limit just above" + label);
    }
    expect(packed_str_planned_cooperative_limit(15360, 0.0, 1e12) == 8192,
           "an unknown L2 holds every packed STR working set");
    expect(packed_str_planned_cooperative_limit(0, a16_l2, 1e12) == 0,
           "no lanes give packed STR's thread walk");

    for (int k : {18, 20, 21, 22})
        expect(quadtree::planned_page_cooperative_limit(
                   15360, a16_l2, std::uint64_t{1} << k) ==
                   quadtree::batch_cooperative_limit(15360,
                                                     std::uint64_t{1} << k),
               "A16 plain quadtree page limit over 2^" + std::to_string(k) +
                   " points");
    const auto a16_page = quadtree::planned_page_cooperative_limit(
        15360, a16_l2, std::uint64_t{1} << 23);
    expect(a16_page == 13778, "A16 plain quadtree page limit over 2^23 points");
    for (int k : {18, 20, 21, 22, 23})
        for (const auto& [lanes, l2] :
             {std::pair{std::uint64_t{73728}, 25165824.0},
              std::pair{std::uint64_t{218112}, 100663296.0}})
            expect(quadtree::planned_page_cooperative_limit(
                       lanes, l2, std::uint64_t{1} << k) ==
                       quadtree::batch_cooperative_limit(
                           lanes, std::uint64_t{1} << k),
                   "GB10 and Ada plain quadtree page limits over 2^" +
                       std::to_string(k) + " points");
    // The A16's doubling boundaries: codes of 2^4 and 2^5 L2 bytes, at 2^22
    // and 2^23 points.
    for (const auto& [k, doublings] : {std::pair{22, 0}, std::pair{23, 1}}) {
        const std::uint64_t edge = std::uint64_t{1} << k;
        const auto page = [&](std::uint64_t points) {
            return quadtree::planned_page_cooperative_limit(15360, a16_l2,
                                                            points);
        };
        const auto plain = [](std::uint64_t points) {
            return quadtree::batch_cooperative_limit(15360, points);
        };
        const auto label = " 2^" + std::to_string(k) + " points";
        expect(page(edge - 1) == plain(edge - 1) << doublings,
               "A16 plain quadtree page limit just below" + label);
        expect(page(edge) == plain(edge) << doublings,
               "A16 plain quadtree page limit at" + label);
        expect(page(edge + 1) == plain(edge + 1) << (doublings + 1),
               "A16 plain quadtree page limit just above" + label);
    }
    expect(quadtree::planned_page_cooperative_limit(
               15360, 0.0, std::uint64_t{1} << 40) ==
               quadtree::batch_cooperative_limit(15360, std::uint64_t{1} << 40),
           "an unknown L2 holds every quadtree's codes");
    expect(quadtree::planned_page_cooperative_limit(0, a16_l2,
                                                    std::uint64_t{1} << 40) ==
               0,
           "no lanes give the quadtree's thread page");

    const auto candidates = std::uint32_t(CandidateBatchResult::Candidates);
    const auto directory_page = [&](std::uint64_t lanes,
                                    std::uint64_t points) {
        return quadtree::directory_page_cooperative_limit(candidates, points,
                                                          lanes);
    };
    const std::pair<std::uint64_t, std::uint64_t> a16_directory[] = {
        {std::uint64_t{1} << 18, 1024}, {std::uint64_t{1} << 20, 1024},
        {std::uint64_t{1} << 21, 1218}, {std::uint64_t{1} << 22, 1448},
        {std::uint64_t{1} << 23, 1722}};
    for (const auto& [points, limit] : a16_directory)
        expect(directory_page(15360, points) == limit,
               "A16 directory page limit over " + std::to_string(points) +
                   " points");
    expect(directory_page(73728, 6000000) == 12670 &&
               directory_page(73728, std::uint64_t{1} << 23) == 13777,
           "GB10 directory page limits");
    expect(directory_page(218112, 6000000) == 25340 &&
               directory_page(218112, std::uint64_t{1} << 23) == 27554,
           "Ada directory page limits");
    expect(directory_page(0, std::uint64_t{1} << 23) == 0,
           "no lanes give the directory's thread page");
    for (const auto mode : {CandidateBatchResult::ExactPoints,
                            CandidateBatchResult::CellSuperset})
        expect(quadtree::directory_page_cooperative_limit(
                   std::uint32_t(mode), std::uint64_t{1} << 23, 15360) ==
                   quadtree::directory_cooperative_limit(
                       std::uint32_t(mode), std::uint64_t{1} << 23, 15360),
               "an exact or cell directory page keeps the count pass's limit");
}

int main() {
    try {
        cursor_lifecycle_and_snapshot();
        cursor_terminal_and_retry_state();
        batch_cursor_lifecycle();
        telemetry_aggregation();
        str_limits();
        quadtree_limits();
        planned_limits();
        std::cout << "candidate-index strategy seam: " << checks
                  << " checks pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
