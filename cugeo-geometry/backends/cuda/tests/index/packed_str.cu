// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "index/cursor_grid.cuh"
#include "index/kernel_launch.cuh"
#include "index/packed_str.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#define REQUIRE(value)                                                       \
    do {                                                                     \
        if (!(value)) {                                                      \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #value);        \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)
#define CUDA(value) REQUIRE((value) == cudaSuccess)

namespace {
using namespace cugeo_geometry_cuda::index;

struct Buffer {
    void* data = nullptr;
    std::uint64_t bytes = 0;

    explicit Buffer(std::uint64_t size) : bytes(size) {
        if (bytes) CUDA(cudaMalloc(&data, bytes));
    }
    ~Buffer() {
        if (data) cudaFree(data);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    cugeo_geometry_cuda_primitive_span span() const { return {data, bytes}; }
};

struct OwnerState {
    std::uint64_t retains = 0;
    std::uint64_t releases = 0;
    bool allow_retain = true;
};

bool retain_owner(void* state) noexcept {
    auto* owner = static_cast<OwnerState*>(state);
    if (!owner->allow_retain) return false;
    ++owner->retains;
    return true;
}

void release_owner(void* state) noexcept {
    ++static_cast<OwnerState*>(state)->releases;
}

struct Context {
    cudaStream_t stream = nullptr;
    cugeo_geometry_cuda_primitive_context primitive{};

    Context() {
        CUDA(cudaSetDevice(0));
        CUDA(cudaFree(nullptr));
        CUcontext current = nullptr;
        REQUIRE(cuCtxGetCurrent(&current) == CUDA_SUCCESS);
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        primitive = {sizeof(primitive), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
                     CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, 0, 0, current, stream};
    }
    ~Context() { cudaStreamDestroy(stream); }
};

struct BuildFixture {
    Context& context;
    std::vector<CandidateBox> bounds;
    std::vector<std::uint64_t> row_ids;
    std::uint64_t original_rows = 0;
    // The publication's release callback must run before this state and every
    // device allocation it represents are destroyed (members unwind in
    // reverse declaration order).
    OwnerState owner{};
    Buffer device_bounds;
    Buffer device_rows;
    PackedStrBuildRequirements requirements{};
    std::unique_ptr<Buffer> retained;
    std::unique_ptr<Buffer> scratch;
    CandidateBuildTelemetry telemetry{};
    PackedStrIndexStorage storage{};

    BuildFixture(Context& context_value, std::vector<CandidateBox> values,
                 std::vector<std::uint64_t> ids = {},
                 std::uint64_t original_count = 0,
                 std::uint8_t retained_poison = 0xa5)
        : context(context_value),
          bounds(std::move(values)),
          row_ids(std::move(ids)),
          original_rows(original_count ? original_count : bounds.size()),
          device_bounds(bounds.size() * sizeof(CandidateBox)),
          device_rows(row_ids.size() * sizeof(std::uint64_t)) {
        REQUIRE(row_ids.empty() || row_ids.size() == bounds.size());
        if (!bounds.empty())
            CUDA(cudaMemcpyAsync(device_bounds.data, bounds.data(),
                                 device_bounds.bytes, cudaMemcpyHostToDevice,
                                 context.stream));
        if (!row_ids.empty())
            CUDA(cudaMemcpyAsync(device_rows.data, row_ids.data(),
                                 device_rows.bytes, cudaMemcpyHostToDevice,
                                 context.stream));
        REQUIRE(packed_str_build_requirements(
                    context.primitive, bounds.size(), &requirements) ==
                CandidateStatus::Success);
        retained = std::make_unique<Buffer>(requirements.retained_bytes);
        scratch = std::make_unique<Buffer>(requirements.scratch_bytes);
        if (retained->bytes)
            CUDA(cudaMemsetAsync(retained->data, retained_poison,
                                 retained->bytes,
                                 context.stream));
        if (scratch->bytes)
            CUDA(cudaMemsetAsync(scratch->data, 0x5a, scratch->bytes,
                                 context.stream));
    }

    const PackedStrPayload& payload() const {
        REQUIRE(storage.view.strategy_payload);
        return *static_cast<const PackedStrPayload*>(
            storage.view.strategy_payload);
    }

    PackedStrBuildInput input() const {
        return {static_cast<const CandidateBox*>(device_bounds.data),
                row_ids.empty()
                    ? nullptr
                    : static_cast<const std::uint64_t*>(device_rows.data),
                bounds.size(), original_rows};
    }

    CandidateStatus build(
        cugeo_geometry_cuda_primitive_span retained_span = {},
        cugeo_geometry_cuda_primitive_span scratch_span = {},
        PackedStrCancellation cancellation = {}) {
        if (!retained_span.data && !retained_span.bytes)
            retained_span = retained->span();
        if (!scratch_span.data && !scratch_span.bytes)
            scratch_span = scratch->span();
        return build_packed_str(
            context.primitive, input(), {11, 12, 13, 14}, 7,
            {retain_owner, release_owner, &owner}, retained_span,
            scratch_span, &storage, &telemetry, cancellation);
    }

    std::vector<std::uint8_t> retained_image() const {
        std::vector<std::uint8_t> result(retained->bytes);
        if (!result.empty())
            CUDA(cudaMemcpyAsync(result.data(), retained->data,
                                 result.size(), cudaMemcpyDeviceToHost,
                                 context.stream));
        CUDA(cudaStreamSynchronize(context.stream));
        return result;
    }
};

struct QueryResult {
    std::vector<std::uint64_t> rows;
    CandidateTelemetry telemetry{};
    std::uint64_t progress_calls = 0;
};

QueryResult query(BuildFixture& fixture, CandidateBox box,
                  std::uint64_t capacity = 3) {
    REQUIRE(capacity);
    const auto requirements =
        fixture.storage.view.operations->requirements(fixture.storage.view);
    Buffer cursor_storage(requirements.bytes);
    Buffer output(capacity * sizeof(std::uint64_t));
    CandidateCursor cursor{};
    REQUIRE(create_candidate_cursor(
                fixture.storage.view, fixture.storage.view.owner,
                fixture.storage.view.generation, box, cursor_storage.data,
                cursor_storage.bytes, fixture.context.stream, &cursor) ==
            CandidateStatus::Success);

    QueryResult result{};
    for (std::uint64_t calls = 0;; ++calls) {
        REQUIRE(calls < fixture.storage.view.active_rows * 4 +
                            fixture.payload().node_count * 4 + 32);
        std::uint64_t count = 99;
        const auto status = candidate_cursor_next(
            &cursor, static_cast<std::uint64_t*>(output.data), capacity,
            &count, fixture.context.stream);
        if (status == CandidateStatus::Progress) {
            REQUIRE(count == 0);
            ++result.progress_calls;
            continue;
        }
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done);
        std::vector<std::uint64_t> page(count);
        if (count)
            CUDA(cudaMemcpyAsync(page.data(), output.data,
                                 count * sizeof(std::uint64_t),
                                 cudaMemcpyDeviceToHost,
                                 fixture.context.stream));
        CUDA(cudaStreamSynchronize(fixture.context.stream));
        result.rows.insert(result.rows.end(), page.begin(), page.end());
        if (status == CandidateStatus::Done) break;
    }
    const auto telemetry_status = candidate_cursor_telemetry(
        &cursor, &result.telemetry, fixture.context.stream);
    REQUIRE(telemetry_status == CandidateStatus::Done ||
            telemetry_status == CandidateStatus::Success);
    destroy_candidate_cursor(&cursor, fixture.context.stream);
    return result;
}

bool finite_present(CandidateBox box) {
    return std::isfinite(box.xmin) && std::isfinite(box.ymin) &&
           std::isfinite(box.xmax) && std::isfinite(box.ymax) &&
           box.xmin <= box.xmax && box.ymin <= box.ymax;
}

bool intersects(CandidateBox left, CandidateBox right) {
    return finite_present(left) && left.xmin <= right.xmax &&
           left.xmax >= right.xmin && left.ymin <= right.ymax &&
           left.ymax >= right.ymin;
}

std::vector<std::uint64_t> unpruned(
    const std::vector<CandidateBox>& bounds, CandidateBox box,
    const std::vector<std::uint64_t>& row_ids = {}) {
    std::vector<std::uint64_t> result;
    for (std::uint64_t row = 0; row < bounds.size(); ++row)
        if (intersects(bounds[row], box))
            result.push_back(row_ids.empty() ? row : row_ids[row]);
    std::sort(result.begin(), result.end());
    return result;
}

void deterministic_duplicate_empty_boundary(Context& context) {
    const CandidateBox empty{INFINITY, INFINITY, -INFINITY, -INFINITY};
    std::vector<CandidateBox> bounds{
        {0, 0, 1, 1}, {0, 0, 1, 1}, {1, 1, 2, 2},
        {10, 10, 11, 11}, empty, {-4, -4, -3, -3}};
    BuildFixture first(context, bounds);
    BuildFixture second(context, bounds, {}, 0, 0x3c);
    REQUIRE(first.build() == CandidateStatus::Success);
    REQUIRE(second.build() == CandidateStatus::Success);
    REQUIRE(first.retained_image() == second.retained_image());
    REQUIRE(first.telemetry.active_rows == 5);
    REQUIRE(first.telemetry.original_rows == bounds.size());
    REQUIRE(first.telemetry.retained_bytes ==
            first.requirements.retained_bytes);

    auto result = query(first, {1, 1, 1, 1}, 1);
    std::sort(result.rows.begin(), result.rows.end());
    REQUIRE((result.rows == std::vector<std::uint64_t>{0, 1, 2}));
    REQUIRE(std::adjacent_find(result.rows.begin(), result.rows.end()) ==
            result.rows.end());
    REQUIRE(result.telemetry.build.selected == CandidateIndexKind::PackedStr);
    REQUIRE(result.telemetry.traversal.candidate_rows == result.rows.size());
    REQUIRE(first.owner.retains == 1 && first.owner.releases == 0);
    first.storage.reset();
    REQUIRE(first.owner.releases == 1);

    BuildFixture only_empty(context, {empty, empty});
    REQUIRE(only_empty.build() == CandidateStatus::Success);
    REQUIRE(only_empty.storage.view.active_rows == 0);
    REQUIRE(query(only_empty, {0, 0, 1, 1}).rows.empty());

    BuildFixture zero(context, {});
    REQUIRE(zero.build() == CandidateStatus::Success);
    REQUIRE(zero.storage.view.original_rows == 0 &&
            zero.storage.view.active_rows == 0);
    REQUIRE(query(zero, {0, 0, 1, 1}).rows.empty());
}

void randomized_differential(Context& context) {
    std::vector<CandidateBox> bounds;
    bounds.reserve(513);
    std::uint64_t state = UINT64_C(0x9e3779b97f4a7c15);
    auto sample = [&] {
        state = state * UINT64_C(6364136223846793005) + 1;
        return static_cast<double>((state >> 32) % 2001) / 10.0 - 100.0;
    };
    for (std::uint64_t row = 0; row < 513; ++row) {
        if (row && row % 29 == 0) {
            bounds.push_back({INFINITY, INFINITY, -INFINITY, -INFINITY});
        } else if (row && row % 17 == 0) {
            bounds.push_back(bounds[row - 1]);
        } else {
            const auto x = sample();
            const auto y = sample();
            const auto width = static_cast<double>(row % 7) / 3.0;
            const auto height = static_cast<double>(row % 5) / 4.0;
            bounds.push_back({x, y, x + width, y + height});
        }
    }
    BuildFixture fixture(context, bounds);
    REQUIRE(fixture.build() == CandidateStatus::Success);
    for (std::uint64_t probe = 0; probe < 64; ++probe) {
        const auto x = sample();
        const auto y = sample();
        const CandidateBox box{x, y, x + static_cast<double>(probe % 11),
                               y + static_cast<double>(probe % 13)};
        auto indexed = query(fixture, box, 7).rows;
        std::sort(indexed.begin(), indexed.end());
        REQUIRE(indexed == unpruned(bounds, box));
        REQUIRE(std::adjacent_find(indexed.begin(), indexed.end()) ==
                indexed.end());
    }
}

void compact_u64_mapping_and_shape_rejection(Context& context) {
    const auto high = std::uint64_t{UINT32_MAX} + 1;
    std::vector<CandidateBox> bounds{{0, 0, 0, 0}, {1, 1, 1, 1},
                                     {2, 2, 2, 2}};
    std::vector<std::uint64_t> ids{high, high + 6, 3};
    BuildFixture mapped(context, bounds, ids, high + 7);
    REQUIRE(mapped.build() == CandidateStatus::Success);
    auto rows = query(mapped, {-1, -1, 3, 3}, 2).rows;
    std::sort(rows.begin(), rows.end());
    auto expected = ids;
    std::sort(expected.begin(), expected.end());
    REQUIRE(rows == expected);
    REQUIRE(mapped.storage.view.original_rows == high + 7);

    BuildFixture duplicate(context, bounds, {high, high, 3}, high + 7);
    duplicate.storage.view.generation = 777;
    REQUIRE(duplicate.build() == CandidateStatus::BadQuery);
    REQUIRE(!duplicate.storage.view.strategy_payload);
    REQUIRE(duplicate.storage.view.generation == 777);
    REQUIRE(duplicate.telemetry.decline == CandidateDeclineReason::Shape);

    BuildFixture outside(context, bounds, {high, high + 7, 3}, high + 7);
    REQUIRE(outside.build() == CandidateStatus::BadQuery);
    REQUIRE(!outside.storage.view.strategy_payload);
    REQUIRE(outside.telemetry.decline == CandidateDeclineReason::Shape);
}

bool cancel_requested(void* state) noexcept {
    return *static_cast<bool*>(state);
}

void rejection_rollback_and_retry(Context& context) {
    std::vector<CandidateBox> ordinary{{0, 0, 1, 1}, {2, 2, 3, 3}};
    PackedStrBuildRequirements impossible{};
    REQUIRE(packed_str_build_requirements(
                context.primitive, UINT64_MAX, &impossible) ==
            CandidateStatus::Capacity);
    REQUIRE(packed_str_build_requirements(context.primitive, 1, nullptr) ==
            CandidateStatus::BadView);

    BuildFixture retained_short(context, ordinary);
    auto short_retained = retained_short.retained->span();
    --short_retained.bytes;
    retained_short.storage.view.generation = 313;
    retained_short.telemetry.nodes = 991;
    retained_short.telemetry.leaves = 992;
    retained_short.telemetry.depth = 993;
    REQUIRE(retained_short.build(short_retained,
                                 retained_short.scratch->span()) ==
            CandidateStatus::Capacity);
    REQUIRE(!retained_short.storage.view.strategy_payload);
    REQUIRE(retained_short.storage.view.generation == 313);
    REQUIRE(retained_short.telemetry.decline ==
            CandidateDeclineReason::Capacity);
    REQUIRE(retained_short.telemetry.active_rows == 0 &&
            retained_short.telemetry.nodes == 0 &&
            retained_short.telemetry.leaves == 0 &&
            retained_short.telemetry.depth == 0);

    BuildFixture scratch_short(context, ordinary);
    auto short_scratch = scratch_short.scratch->span();
    --short_scratch.bytes;
    REQUIRE(scratch_short.build(scratch_short.retained->span(),
                                short_scratch) ==
            CandidateStatus::Capacity);
    REQUIRE(!scratch_short.storage.view.strategy_payload);

    BuildFixture nonfinite(
        context, {{0, 0, 1, 1}, {NAN, 0, 2, 2}, {0, 0, INFINITY, 1}});
    nonfinite.storage.view.generation = 99;
    REQUIRE(nonfinite.build() == CandidateStatus::BadQuery);
    REQUIRE(!nonfinite.storage.view.strategy_payload);
    REQUIRE(nonfinite.storage.view.generation == 99);
    REQUIRE(nonfinite.telemetry.decline ==
            CandidateDeclineReason::Nonfinite);

    BuildFixture cancelled(context, ordinary);
    bool requested = true;
    cancelled.storage.view.generation = 41;
    REQUIRE(cancelled.build({}, {}, {cancel_requested, &requested}) ==
            CandidateStatus::Cancelled);
    REQUIRE(!cancelled.storage.view.strategy_payload);
    REQUIRE(cancelled.storage.view.generation == 41);
    REQUIRE(cancelled.telemetry.decline == CandidateDeclineReason::Cancelled);
    requested = false;
    REQUIRE(cancelled.build({}, {}, {cancel_requested, &requested}) ==
            CandidateStatus::Success);
    const auto published_payload = cancelled.storage.view.strategy_payload;
    REQUIRE(cancelled.build() == CandidateStatus::BadView);
    REQUIRE(cancelled.storage.view.strategy_payload == published_payload);

    BuildFixture too_many_physical(context, ordinary);
    too_many_physical.original_rows = 1;
    REQUIRE(too_many_physical.build() == CandidateStatus::BadQuery);
    REQUIRE(!too_many_physical.storage.view.strategy_payload);

    BuildFixture denied_owner(context, ordinary);
    denied_owner.owner.allow_retain = false;
    REQUIRE(denied_owner.build() == CandidateStatus::BadView);
    REQUIRE(!denied_owner.storage.view.strategy_payload);
    REQUIRE(!denied_owner.storage.publication);
    REQUIRE(denied_owner.telemetry.decline ==
            CandidateDeclineReason::Unavailable);
    REQUIRE(denied_owner.owner.retains == 0 &&
            denied_owner.owner.releases == 0);

    BuildFixture wrong_context(context, ordinary);
    auto mismatched = context.primitive;
    ++mismatched.device;
    REQUIRE(build_packed_str(
                mismatched, wrong_context.input(), {11, 12, 13, 14}, 7,
                {retain_owner, release_owner, &wrong_context.owner},
                wrong_context.retained->span(), wrong_context.scratch->span(),
                &wrong_context.storage, &wrong_context.telemetry) ==
            CandidateStatus::BadView);
    REQUIRE(!wrong_context.storage.view.strategy_payload);
    REQUIRE(wrong_context.telemetry.decline == CandidateDeclineReason::Shape);

    BuildFixture host_input(context, ordinary);
    auto input = host_input.input();
    input.bounds = ordinary.data();
    REQUIRE(build_packed_str(
                context.primitive, input, {11, 12, 13, 14}, 7,
                {retain_owner, release_owner, &host_input.owner},
                host_input.retained->span(), host_input.scratch->span(),
                &host_input.storage, &host_input.telemetry) ==
            CandidateStatus::BadView);
    REQUIRE(!host_input.storage.view.strategy_payload);
    REQUIRE(host_input.telemetry.decline == CandidateDeclineReason::Shape);
}

void publication_outlives_external_handle(Context& context) {
    BuildFixture fixture(context,
                         {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}});
    REQUIRE(fixture.build() == CandidateStatus::Success);
    const auto view = fixture.storage.view;
    const auto requirements = view.operations->requirements(view);
    Buffer cursor_storage(requirements.bytes);
    Buffer output(4 * sizeof(std::uint64_t));
    CandidateCursor cursor{};
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {-1, -1, 3, 3},
                cursor_storage.data, cursor_storage.bytes, context.stream,
                &cursor) == CandidateStatus::Success);
    const auto* stable_payload = static_cast<const PackedStrPayload*>(
        cursor.snapshot.strategy_payload);
    REQUIRE(stable_payload && stable_payload->active_rows == 3);
    REQUIRE(fixture.owner.retains == 1 && fixture.owner.releases == 0);

    // Drop the only external index handle. The cursor's retained publication
    // must keep both this host metadata address and its device owner alive.
    fixture.storage.reset();
    REQUIRE(!fixture.storage.view.strategy_payload);
    REQUIRE(!fixture.storage.publication);
    REQUIRE(fixture.owner.releases == 0);
    REQUIRE(cursor.snapshot.strategy_payload == stable_payload);
    REQUIRE(stable_payload->active_rows == 3 && stable_payload->node_count > 0);

    std::vector<std::uint64_t> rows;
    for (std::uint64_t calls = 0;; ++calls) {
        REQUIRE(calls < 16);
        std::uint64_t count = 77;
        const auto status = candidate_cursor_next(
            &cursor, static_cast<std::uint64_t*>(output.data), 4, &count,
            context.stream);
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done ||
                status == CandidateStatus::Progress);
        if (count) {
            const auto first = rows.size();
            rows.resize(first + count);
            CUDA(cudaMemcpyAsync(rows.data() + first, output.data,
                                 count * sizeof(std::uint64_t),
                                 cudaMemcpyDeviceToHost, context.stream));
            CUDA(cudaStreamSynchronize(context.stream));
        }
        if (status == CandidateStatus::Done) break;
    }
    std::sort(rows.begin(), rows.end());
    REQUIRE((rows == std::vector<std::uint64_t>{0, 1, 2}));
    REQUIRE(fixture.owner.releases == 0);
    destroy_candidate_cursor(&cursor, context.stream);
    REQUIRE(fixture.owner.releases == 1);
}

void alias_capacity_and_pointer_rejection(Context& context) {
    std::vector<CandidateBox> bounds{{0, 0, 0, 0}, {1, 1, 1, 1},
                                     {2, 2, 2, 2}};

    BuildFixture build_alias(context, bounds);
    Buffer aliased(std::max(build_alias.requirements.retained_bytes,
                            build_alias.requirements.scratch_bytes));
    REQUIRE(build_alias.build(
                {aliased.data, build_alias.requirements.retained_bytes},
                {aliased.data, build_alias.requirements.scratch_bytes}) ==
            CandidateStatus::BadView);
    REQUIRE(!build_alias.storage.view.strategy_payload);
    REQUIRE(build_alias.telemetry.decline == CandidateDeclineReason::Shape);

    BuildFixture fixture(context, bounds);
    REQUIRE(fixture.build() == CandidateStatus::Success);
    const auto view = fixture.storage.view;
    const auto required = view.operations->requirements(view);
    REQUIRE(required.bytes <= 4096);

    alignas(256) std::uint8_t host_storage[4096]{};
    CandidateCursor cursor{};
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {-1, -1, 3, 3},
                host_storage, required.bytes, context.stream, &cursor) ==
            CandidateStatus::BadView);
    REQUIRE(cursor.state == CandidateCursorState::Empty);

    auto make_cursor = [&](Buffer& storage, CandidateCursor* output) {
        REQUIRE(create_candidate_cursor(
                    view, view.owner, view.generation, {-1, -1, 3, 3},
                    storage.data, storage.bytes, context.stream, output) ==
                CandidateStatus::Success);
    };

    Buffer shared(required.bytes);
    make_cursor(shared, &cursor);
    std::uint64_t count = 99;
    REQUIRE(candidate_cursor_next(
                &cursor, static_cast<std::uint64_t*>(shared.data), 1, &count,
                context.stream) == CandidateStatus::BadView);
    REQUIRE(count == 0 && cursor.state == CandidateCursorState::Terminal);
    destroy_candidate_cursor(&cursor, context.stream);

    Buffer partial_storage(required.bytes + sizeof(std::uint64_t));
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {-1, -1, 3, 3},
                partial_storage.data, required.bytes, context.stream,
                &cursor) == CandidateStatus::Success);
    auto* partial_output = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(partial_storage.data) + required.bytes - 4);
    count = 99;
    REQUIRE(candidate_cursor_next(&cursor, partial_output, 1, &count,
                                  context.stream) ==
            CandidateStatus::BadView);
    REQUIRE(count == 0 && cursor.state == CandidateCursorState::Terminal);
    destroy_candidate_cursor(&cursor, context.stream);

    Buffer adjacent_storage(required.bytes + sizeof(std::uint64_t));
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {-1, -1, 3, 3},
                adjacent_storage.data, required.bytes, context.stream,
                &cursor) == CandidateStatus::Success);
    auto* adjacent_output = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(adjacent_storage.data) + required.bytes);
    count = 99;
    const auto adjacent_status = candidate_cursor_next(
        &cursor, adjacent_output, 1, &count, context.stream);
    REQUIRE((adjacent_status == CandidateStatus::Success ||
             adjacent_status == CandidateStatus::Done) &&
            count == 1);
    destroy_candidate_cursor(&cursor, context.stream);

    Buffer storage_index(required.bytes);
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {-1, -1, 3, 3},
                const_cast<CandidateBox*>(fixture.payload().ordered_bounds),
                required.bytes, context.stream, &cursor) ==
            CandidateStatus::BadView);
    REQUIRE(cursor.state == CandidateCursorState::Empty);

    make_cursor(storage_index, &cursor);
    count = 99;
    REQUIRE(candidate_cursor_next(
                &cursor,
                const_cast<std::uint64_t*>(fixture.payload().ordered_rows), 1,
                &count, context.stream) == CandidateStatus::BadView);
    REQUIRE(count == 0 && cursor.state == CandidateCursorState::Terminal);
    destroy_candidate_cursor(&cursor, context.stream);

    Buffer host_output_storage(required.bytes);
    make_cursor(host_output_storage, &cursor);
    std::uint64_t host_output = 0;
    count = 99;
    REQUIRE(candidate_cursor_next(&cursor, &host_output, 1, &count,
                                  context.stream) ==
            CandidateStatus::BadView);
    REQUIRE(count == 0 && cursor.state == CandidateCursorState::Terminal);
    destroy_candidate_cursor(&cursor, context.stream);

    Buffer overflow_storage(required.bytes);
    Buffer device_output(sizeof(std::uint64_t));
    make_cursor(overflow_storage, &cursor);
    count = 99;
    REQUIRE(candidate_cursor_next(
                &cursor, static_cast<std::uint64_t*>(device_output.data),
                UINT64_MAX, &count, context.stream) ==
            CandidateStatus::Capacity);
    REQUIRE(count == 0 && cursor.state == CandidateCursorState::Active);
    destroy_candidate_cursor(&cursor, context.stream);

    Buffer wrap_storage(required.bytes);
    make_cursor(wrap_storage, &cursor);
    count = 99;
    REQUIRE(candidate_cursor_next(
                &cursor, static_cast<std::uint64_t*>(device_output.data),
                UINT64_MAX / sizeof(std::uint64_t), &count,
                context.stream) == CandidateStatus::BadView);
    REQUIRE(count == 0 && cursor.state == CandidateCursorState::Terminal);
    destroy_candidate_cursor(&cursor, context.stream);

    BuildFixture index_edges(context, bounds);
    index_edges.retained = std::make_unique<Buffer>(
        index_edges.requirements.retained_bytes + sizeof(std::uint64_t));
    CUDA(cudaMemsetAsync(index_edges.retained->data, 0x6b,
                         index_edges.retained->bytes, context.stream));
    REQUIRE(index_edges.build() == CandidateStatus::Success);
    const auto edge_view = index_edges.storage.view;
    const auto edge_required =
        edge_view.operations->requirements(edge_view);
    Buffer edge_storage(edge_required.bytes);
    REQUIRE(create_candidate_cursor(
                edge_view, edge_view.owner, edge_view.generation,
                {-1, -1, 3, 3}, edge_storage.data, edge_storage.bytes,
                context.stream, &cursor) == CandidateStatus::Success);
    auto* index_partial = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(index_edges.retained->data) +
        edge_view.retained_bytes - 4);
    count = 99;
    REQUIRE(candidate_cursor_next(&cursor, index_partial, 1, &count,
                                  context.stream) ==
            CandidateStatus::BadView);
    REQUIRE(count == 0 && cursor.state == CandidateCursorState::Terminal);
    destroy_candidate_cursor(&cursor, context.stream);

    REQUIRE(create_candidate_cursor(
                edge_view, edge_view.owner, edge_view.generation,
                {-1, -1, 3, 3}, edge_storage.data, edge_storage.bytes,
                context.stream, &cursor) == CandidateStatus::Success);
    auto* index_adjacent = reinterpret_cast<std::uint64_t*>(
        static_cast<std::uint8_t*>(index_edges.retained->data) +
        edge_view.retained_bytes);
    count = 99;
    const auto index_adjacent_status = candidate_cursor_next(
        &cursor, index_adjacent, 1, &count, context.stream);
    REQUIRE((index_adjacent_status == CandidateStatus::Success ||
             index_adjacent_status == CandidateStatus::Done) &&
            count == 1);
    destroy_candidate_cursor(&cursor, context.stream);
}

void corrupted_view_and_device_admission(Context& context) {
    BuildFixture fixture(context,
                         {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}});
    REQUIRE(fixture.build() == CandidateStatus::Success);
    const auto view = fixture.storage.view;
    const auto required = view.operations->requirements(view);
    Buffer storage(required.bytes);
    CandidateCursor cursor{};

    auto bad_bytes = view;
    ++bad_bytes.retained_bytes;
    REQUIRE(!bad_bytes.lifetime->retain(bad_bytes));
    REQUIRE(create_candidate_cursor(
                bad_bytes, bad_bytes.owner, bad_bytes.generation,
                {-1, -1, 3, 3}, storage.data, storage.bytes, context.stream,
                &cursor) == CandidateStatus::BadView);
    REQUIRE(cursor.state == CandidateCursorState::Empty);
    REQUIRE(fixture.owner.retains == 1 && fixture.owner.releases == 0);

    auto* payload = const_cast<PackedStrPayload*>(
        static_cast<const PackedStrPayload*>(view.strategy_payload));
    const auto* retained_base = payload->retained_base;
    payload->retained_base = nullptr;
    REQUIRE(!view.lifetime->retain(view));
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {-1, -1, 3, 3},
                storage.data, storage.bytes, context.stream, &cursor) ==
            CandidateStatus::BadView);
    REQUIRE(cursor.state == CandidateCursorState::Empty);
    REQUIRE(fixture.owner.retains == 1 && fixture.owner.releases == 0);
    payload->retained_base = retained_base;

    const auto cursor_ctas = payload->cursor_ctas;
    for (const std::uint32_t forged : {0u, 17u}) {
        payload->cursor_ctas = forged;
        REQUIRE(!view.lifetime->retain(view));
        REQUIRE(create_candidate_cursor(
                    view, view.owner, view.generation, {-1, -1, 3, 3},
                    storage.data, storage.bytes, context.stream, &cursor) ==
                CandidateStatus::BadView);
        REQUIRE(cursor.state == CandidateCursorState::Empty);
    }
    payload->cursor_ctas = cursor_ctas;
    REQUIRE(fixture.owner.retains == 1 && fixture.owner.releases == 0);

    int device_count = 0;
    CUDA(cudaGetDeviceCount(&device_count));
    if (device_count < 2) {
        std::puts("packed STR wrong-device cursor paths: SKIP (one GPU)");
    } else {
        void* wrong_storage = nullptr;
        void* wrong_output = nullptr;
        CUDA(cudaSetDevice(1));
        CUDA(cudaMalloc(&wrong_storage, required.bytes));
        CUDA(cudaMalloc(&wrong_output, sizeof(std::uint64_t)));
        CUDA(cudaSetDevice(context.primitive.device));

        REQUIRE(create_candidate_cursor(
                    view, view.owner, view.generation, {-1, -1, 3, 3},
                    wrong_storage, required.bytes, context.stream, &cursor) ==
                CandidateStatus::BadView);
        REQUIRE(cursor.state == CandidateCursorState::Empty);

        REQUIRE(create_candidate_cursor(
                    view, view.owner, view.generation, {-1, -1, 3, 3},
                    storage.data, storage.bytes, context.stream, &cursor) ==
                CandidateStatus::Success);
        std::uint64_t count = 99;
        REQUIRE(candidate_cursor_next(
                    &cursor, static_cast<std::uint64_t*>(wrong_output), 1,
                    &count, context.stream) == CandidateStatus::BadView);
        REQUIRE(count == 0 &&
                cursor.state == CandidateCursorState::Terminal);
        destroy_candidate_cursor(&cursor, context.stream);

        CandidateTelemetry telemetry{};
        REQUIRE(view.operations->telemetry(
                    view, wrong_storage, required.bytes, &telemetry,
                    context.stream) == CandidateStatus::BadView);

        CUDA(cudaSetDevice(1));
        CUDA(cudaFree(wrong_output));
        CUDA(cudaFree(wrong_storage));
        CUDA(cudaSetDevice(context.primitive.device));
    }
    fixture.storage.reset();
    REQUIRE(fixture.owner.releases == 1);
}

void cross_stream_continuation(Context& context) {
    BuildFixture fixture(context,
                         {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2},
                          {3, 3, 3, 3}, {4, 4, 4, 4}});
    REQUIRE(fixture.build() == CandidateStatus::Success);
    const auto view = fixture.storage.view;
    const auto required = view.operations->requirements(view);
    Buffer cursor_storage(required.bytes);
    Buffer output(2 * sizeof(std::uint64_t));
    CandidateCursor cursor{};
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {-1, -1, 5, 5},
                cursor_storage.data, cursor_storage.bytes, context.stream,
                &cursor) == CandidateStatus::Success);

    cudaStream_t continuation = nullptr;
    CUDA(cudaStreamCreateWithFlags(&continuation, cudaStreamNonBlocking));
    std::vector<std::uint64_t> rows;
    for (std::uint64_t calls = 0;; ++calls) {
        REQUIRE(calls < 16);
        std::uint64_t count = 99;
        const auto status = candidate_cursor_next(
            &cursor, static_cast<std::uint64_t*>(output.data), 2, &count,
            continuation);
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done ||
                status == CandidateStatus::Progress);
        if (count) {
            const auto first = rows.size();
            rows.resize(first + count);
            CUDA(cudaMemcpyAsync(rows.data() + first, output.data,
                                 count * sizeof(std::uint64_t),
                                 cudaMemcpyDeviceToHost, continuation));
            CUDA(cudaStreamSynchronize(continuation));
        }
        if (status == CandidateStatus::Done) break;
    }
    destroy_candidate_cursor(&cursor, continuation);
    CUDA(cudaStreamDestroy(continuation));
    std::sort(rows.begin(), rows.end());
    REQUIRE((rows == std::vector<std::uint64_t>{0, 1, 2, 3, 4}));
}

void interleaved_cursors_survive_reset(Context& context) {
    BuildFixture fixture(context,
                         {{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2},
                          {10, 10, 10, 10}, {11, 11, 11, 11},
                          {12, 12, 12, 12}});
    REQUIRE(fixture.build() == CandidateStatus::Success);
    const auto view = fixture.storage.view;
    const auto required = view.operations->requirements(view);
    Buffer storage_a(required.bytes);
    Buffer storage_b(required.bytes);
    Buffer output_a(sizeof(std::uint64_t));
    Buffer output_b(sizeof(std::uint64_t));
    CandidateCursor a{};
    CandidateCursor b{};
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {-1, -1, 3, 3},
                storage_a.data, storage_a.bytes, context.stream, &a) ==
            CandidateStatus::Success);
    REQUIRE(create_candidate_cursor(
                view, view.owner, view.generation, {9, 9, 13, 13},
                storage_b.data, storage_b.bytes, context.stream, &b) ==
            CandidateStatus::Success);
    const auto* stable_payload = a.snapshot.strategy_payload;
    REQUIRE(b.snapshot.strategy_payload == stable_payload);
    fixture.storage.reset();
    REQUIRE(fixture.owner.releases == 0);

    bool done_a = false;
    bool done_b = false;
    std::vector<std::uint64_t> rows_a;
    std::vector<std::uint64_t> rows_b;
    auto step = [&](CandidateCursor* cursor, Buffer& output,
                    std::vector<std::uint64_t>& rows, bool* done) {
        if (*done) return;
        std::uint64_t count = 99;
        const auto status = candidate_cursor_next(
            cursor, static_cast<std::uint64_t*>(output.data), 1, &count,
            context.stream);
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done ||
                status == CandidateStatus::Progress);
        if (count) {
            std::uint64_t row = UINT64_MAX;
            CUDA(cudaMemcpyAsync(&row, output.data, sizeof(row),
                                 cudaMemcpyDeviceToHost, context.stream));
            CUDA(cudaStreamSynchronize(context.stream));
            rows.push_back(row);
        }
        *done = status == CandidateStatus::Done;
    };
    for (std::uint64_t calls = 0; !done_a || !done_b; ++calls) {
        REQUIRE(calls < 32);
        step(&a, output_a, rows_a, &done_a);
        step(&b, output_b, rows_b, &done_b);
    }
    std::sort(rows_a.begin(), rows_a.end());
    std::sort(rows_b.begin(), rows_b.end());
    REQUIRE((rows_a == std::vector<std::uint64_t>{0, 1, 2}));
    REQUIRE((rows_b == std::vector<std::uint64_t>{3, 4, 5}));
    REQUIRE(a.snapshot.strategy_payload == stable_payload &&
            b.snapshot.strategy_payload == stable_payload);
    destroy_candidate_cursor(&a, context.stream);
    REQUIRE(fixture.owner.releases == 0);
    destroy_candidate_cursor(&b, context.stream);
    REQUIRE(fixture.owner.releases == 1);
}

void bounded_progress(Context& context) {
    // Every node overlaps the query but no row does, so the traversal must
    // visit more nodes than one page's work budget before it can finish.
    constexpr std::uint64_t rows = 600000;
    static_assert(rows / packed_str_leaf_capacity > packed_str_work_per_slice);
    std::vector<CandidateBox> bounds;
    bounds.reserve(rows);
    for (std::uint64_t row = 0; row < rows; ++row) {
        if (row & 1)
            bounds.push_back({-10, -1, 10, 1});
        else
            bounds.push_back({-1, -10, 1, 10});
    }
    BuildFixture fixture(context, std::move(bounds));
    REQUIRE(fixture.build() == CandidateStatus::Success);
    const auto result = query(fixture, {9, 9, 9, 9}, 1);
    REQUIRE(result.rows.empty());
    REQUIRE(result.progress_calls > 0);
    REQUIRE(result.telemetry.traversal.pages == result.progress_calls + 1);
    REQUIRE(result.telemetry.traversal.visited_nodes ==
            fixture.payload().node_count);
}

// Stack slots the single-query cursor storage holds (packed_str.h): each
// tree height's node count, at most `reach` (fanout * the window's items),
// with the heights derived from the row count alone.
std::uint64_t modeled_stack_slots(std::uint64_t rows, std::uint64_t reach) {
    std::uint64_t slots = 0;
    for (auto count = (rows + 7) / 8; count;) {
        slots += std::min(count, reach);
        count = count == 1 ? 0 : (count + 7) / 8;
    }
    return slots;
}

// Cursor storage is 16 bytes per stack slot over a fixed header, sized for
// the widest page grid of the view's device (one CTA without cooperative
// launch, simulated by building under the OneCta setting), and no larger
// than the depth * 4096 * fanout + 4096 slot bound. Every tree is drained
// with storage of exactly the required bytes while pages request the
// default grid; on a tree whose leaf level is wider than the storage's
// window (20,000 and 300,000 rows for the one-CTA window), a page wider
// than that window overflows its stack and fails the query.
void cursor_storage_bound(Context& context) {
    using cursor_grid_testing::CursorGrid;
    int cooperative = 0;
    int processors = 0;
    CUDA(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch,
                                context.primitive.device));
    CUDA(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount,
                                context.primitive.device));
    const CandidateBox empty{INFINITY, INFINITY, -INFINITY, -INFINITY};
    BuildFixture no_nodes(context, {empty, empty});
    REQUIRE(no_nodes.build() == CandidateStatus::Success);
    const auto header =
        no_nodes.storage.view.operations->requirements(no_nodes.storage.view)
            .bytes;
    REQUIRE(header != 0);
    for (const auto window : {CursorGrid::Default, CursorGrid::OneCta}) {
        for (const std::uint64_t rows : {512, 20000, 300000}) {
            std::vector<CandidateBox> bounds;
            for (std::uint64_t row = 0; row < rows; ++row) {
                const double x = row % 1000;
                const double y = row / 1000;
                bounds.push_back({x, y, x, y});
            }
            BuildFixture fixture(context, bounds);
            cursor_grid_testing::set_cursor_grid(window);
            const auto built = fixture.build();
            cursor_grid_testing::set_cursor_grid(CursorGrid::Default);
            REQUIRE(built == CandidateStatus::Success);
            const auto& payload = fixture.payload();
            const std::uint64_t ctas = payload.cursor_ctas;
            if (window == CursorGrid::OneCta || !cooperative)
                REQUIRE(ctas == 1);
            else
                REQUIRE(ctas >= 1 && ctas <= 16 &&
                        (processors < 16 || ctas == 16));
            REQUIRE(modeled_stack_slots(rows, UINT64_MAX) ==
                    payload.node_count);
            const auto reach = 256 * ctas * packed_str_fanout;
            const auto slots = modeled_stack_slots(rows, reach);
            const auto& view = fixture.storage.view;
            REQUIRE(view.operations->requirements(view).bytes ==
                    header + 16 * slots);
            REQUIRE(slots <= std::min<std::uint64_t>(
                                 payload.node_count,
                                 payload.depth * 4096 * 8 + 4096));
            // Trees whose leaf level is wider than the window, and trees
            // whose every level fits it.
            REQUIRE((slots < payload.node_count) == ((rows + 7) / 8 > reach));
            const CandidateBox whole{-1, -1, 1001, 1001};
            auto result = query(fixture, whole, 1 << 20);
            std::sort(result.rows.begin(), result.rows.end());
            REQUIRE(result.rows == unpruned(bounds, whole));
            if (rows != 300000) continue;
            std::uint64_t large[2]{};
            for (int i = 0; i < 2; ++i) {
                const std::uint64_t forged_rows = i ? 16000000 : 1000000;
                auto copy = payload;
                copy.active_rows = forged_rows;
                auto forged = view;
                forged.strategy_payload = &copy;
                large[i] = view.operations->requirements(forged).bytes;
                REQUIRE(large[i] ==
                        header + 16 * modeled_stack_slots(forged_rows, reach));
            }
            std::printf("packed STR cursor storage, %llu-CTA window: "
                        "1M rows %llu B, 16M rows %llu B\n",
                        static_cast<unsigned long long>(ctas),
                        static_cast<unsigned long long>(large[0]),
                        static_cast<unsigned long long>(large[1]));
        }
    }
}

QueryResult expanded_envelope_caller(BuildFixture& fixture, double radius) {
    auto result = query(fixture, {-radius, -radius, radius, radius}, 2);
    result.telemetry.consumer.refinement_rows = result.rows.size();
    std::uint64_t exact = 0;
    for (const auto row : result.rows) {
        const auto& point = fixture.bounds[row];
        if (point.xmin * point.xmin + point.ymin * point.ymin <=
            radius * radius)
            ++exact;
    }
    result.telemetry.consumer.exact_match_rows = exact;
    return result;
}

void direct_second_caller(Context& context) {
    std::vector<CandidateBox> points{{0, 0, 0, 0},   {2, 0, 2, 0},
                                     {-2, 0, -2, 0}, {0, 2, 0, 2},
                                     {0, -2, 0, -2}, {2, 2, 2, 2},
                                     {-2, -2, -2, -2}};
    BuildFixture fixture(context, points);
    REQUIRE(fixture.build() == CandidateStatus::Success);
    const auto result = expanded_envelope_caller(fixture, 2.0);
    REQUIRE(result.telemetry.consumer.refinement_rows == 7);
    REQUIRE(result.telemetry.consumer.exact_match_rows == 5);
    REQUIRE(result.telemetry.build.build_scratch_bytes ==
            fixture.requirements.scratch_bytes);
    REQUIRE(result.telemetry.build.retained_bytes ==
            fixture.requirements.retained_bytes);
}

// The walk-form limit's working set (packed_str_working_set_bytes) is the
// retained allocation the build sizes (PackedStrBuildRequirements::
// retained_bytes) for trees of one row, one full leaf, a full leaf and one
// row, and 2^10 to 2^23 rows, and the one a real build reports up to 2^10
// rows. A tree whose sizes overflow fits no cache.
void working_set_is_retained_bytes(Context& context) {
    std::vector<std::uint64_t> counts{1, packed_str_leaf_capacity,
                                      packed_str_leaf_capacity + 1};
    for (int k = 10; k <= 23; ++k) counts.push_back(std::uint64_t{1} << k);
    for (const auto rows : counts) {
        PackedStrBuildRequirements requirements{};
        REQUIRE(packed_str_build_requirements(context.primitive, rows,
                                              &requirements) ==
                CandidateStatus::Success);
        REQUIRE(packed_str_working_set_bytes(rows) ==
                double(requirements.retained_bytes));
        if (rows > 1024) continue;
        std::vector<CandidateBox> boxes;
        for (std::uint64_t i = 0; i < rows; ++i)
            boxes.push_back({double(i), 0, double(i) + 0.5, 1});
        BuildFixture fixture(context, boxes);
        REQUIRE(fixture.build() == CandidateStatus::Success);
        REQUIRE(packed_str_working_set_bytes(rows) ==
                double(fixture.telemetry.retained_bytes));
    }
    REQUIRE(packed_str_working_set_bytes(UINT64_MAX) ==
            std::numeric_limits<double>::infinity());
}

// Every build launch fails in turn: the first launch through launch_kernel
// is refused, then the second, and so on, until a build survives its
// refusal (still pending after it). A refused build returns DeviceError with
// ConstructionFailed, leaves its output untouched (packed_str.h), balances
// its owner retains and leaves no CUDA error pending; a clean build after it
// answers a query as brute force does, and so does the surviving build, so
// each launch it made was refused once and checked. A build with no launch
// through launch_kernel fails, so the check cannot pass vacuously. Mapped
// row ids and several tree levels reach every build kernel.
void launch_failures(Context& context) {
    namespace launch = kernel_launch_testing;
    std::vector<CandidateBox> bounds;
    std::vector<std::uint64_t> ids;
    for (std::uint64_t row = 0; row < 1500; ++row) {
        const auto x = static_cast<double>((row * 7919) % 1000) / 5.0 - 100.0;
        const auto y = static_cast<double>((row * 104729) % 1000) / 5.0 - 100.0;
        bounds.push_back({x, y, x + static_cast<double>(row % 3),
                          y + static_cast<double>(row % 4)});
        ids.push_back(3 * row + 1);
    }
    const CandidateBox box{-20, -30, 40, 25};
    const auto answers = [&](BuildFixture& fixture) {
        auto indexed = query(fixture, box, 64).rows;
        std::sort(indexed.begin(), indexed.end());
        REQUIRE(!indexed.empty() && indexed == unpruned(bounds, box, ids));
    };
    for (std::uint32_t ordinal = 1;; ++ordinal) {
        BuildFixture fixture(context, bounds, ids, 3 * bounds.size());
        fixture.storage.view.generation = 77;
        launch::refuse_launch(ordinal);
        const auto status = fixture.build();
        const bool pending =
            launch::refused_launch.load(std::memory_order_relaxed) != 0;
        launch::refuse_launch(0);
        if (status != CandidateStatus::DeviceError) {
            REQUIRE(status == CandidateStatus::Success && pending &&
                    ordinal > 1);
            answers(fixture);
            std::printf("packed STR build: %u launches refused in turn\n",
                        ordinal - 1);
            return;
        }
        REQUIRE(!fixture.storage.view.strategy_payload &&
                fixture.storage.view.generation == 77);
        REQUIRE(fixture.telemetry.decline ==
                CandidateDeclineReason::ConstructionFailed);
        REQUIRE(fixture.owner.retains == fixture.owner.releases);
        REQUIRE(cudaGetLastError() == cudaSuccess);
        BuildFixture clean(context, bounds, ids, 3 * bounds.size());
        REQUIRE(clean.build() == CandidateStatus::Success);
        answers(clean);
    }
}

}  // namespace

int main() {
    Context context;
    deterministic_duplicate_empty_boundary(context);
    randomized_differential(context);
    compact_u64_mapping_and_shape_rejection(context);
    rejection_rollback_and_retry(context);
    publication_outlives_external_handle(context);
    alias_capacity_and_pointer_rejection(context);
    corrupted_view_and_device_admission(context);
    cross_stream_continuation(context);
    interleaved_cursors_survive_reset(context);
    bounded_progress(context);
    cursor_storage_bound(context);
    direct_second_caller(context);
    working_set_is_retained_bytes(context);
    launch_failures(context);
    std::puts(
        "packed STR deterministic/differential/lifetime/launch failure "
        "contracts: PASS");
    return 0;
}
