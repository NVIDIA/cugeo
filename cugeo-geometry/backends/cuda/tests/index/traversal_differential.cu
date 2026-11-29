// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Both traversals read the same built index, so a brute-force input filter
// also checks coverage independently of traversal order.

#include "reference_traversal.cuh"

#include "index/candidate_batch.cuh"
#include "index/candidate_index.h"
#include "index/cursor_grid.cuh"
#include "index/kernel_launch.cuh"
#include "index/packed_str.h"
#include "index/quadtree.cuh"
#include "index/quadtree.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cugeo_geometry_cuda::index;
namespace qt = cugeo_geometry_cuda::index::quadtree;

std::uint64_t checks = 0;
// Cursor pages requested (each a host round trip), the run's cost driver.
std::uint64_t pages_requested = 0;

#define REQUIRE(value)                                                      \
    do {                                                                    \
        ++checks;                                                           \
        if (!(value)) {                                                     \
            std::fprintf(stderr, "%s:%d: %s [%s]\n", __FILE__, __LINE__,     \
                         #value, current_case.c_str());                     \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)
#define CUDA(value) REQUIRE((value) == cudaSuccess)

std::string current_case;
// --small: reduced fixtures (still wider than one CTA window), a bounded
// number of pages per check and the automatic directory level only; every
// schedule and page capacity still runs.
bool small_run = false;
// --sanitize: the minimal fixture set for compute-sanitizer runs; every
// batch walk form, result mode, resume path and cache path still runs.
bool sanitize_run = false;
enum class GridPlan { Default, OneCta, Alternate, Oversized };
GridPlan cursor_grid_plan = GridPlan::Default;
// Set while a fixture's extra (directory) views are checked: fewer
// schedules (still both forms and a per-page form switch) and a shorter
// head, which keeps the full run within a shared-GPU ctest budget.
bool reduced_checks = false;

template <class T>
struct Device {
    T* data = nullptr;
    std::uint64_t count = 0;
    Device() = default;
    explicit Device(std::uint64_t n) : count(n) {
        if (n) CUDA(cudaMalloc(&data, sizeof(T) * n));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& other) noexcept
        : data(std::exchange(other.data, nullptr)),
          count(std::exchange(other.count, 0)) {}
    Device& operator=(Device&& other) noexcept {
        if (this != &other) {
            if (data) cudaFree(data);
            data = std::exchange(other.data, nullptr);
            count = std::exchange(other.count, 0);
        }
        return *this;
    }
    ~Device() {
        if (data) cudaFree(data);
    }
    void upload(const std::vector<T>& host) {
        REQUIRE(host.size() == count);
        if (count)
            CUDA(cudaMemcpy(data, host.data(), sizeof(T) * count,
                            cudaMemcpyHostToDevice));
    }
    std::vector<T> download(std::uint64_t n) const {
        std::vector<T> host(n);
        if (n)
            CUDA(cudaMemcpy(host.data(), data, sizeof(T) * n,
                            cudaMemcpyDeviceToHost));
        return host;
    }
};

cugeo_geometry_cuda_primitive_context primitive_context() {
    CUDA(cudaFree(nullptr));
    int device = -1;
    CUDA(cudaGetDevice(&device));
    CUcontext context = nullptr;
    REQUIRE(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context);
    return {sizeof(cugeo_geometry_cuda_primitive_context), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, device, 0, context, nullptr};
}

// The batch cursor's requirements of `view`; the query succeeds.
CandidateCursorRequirements batch_requirements(
    const CandidateIndexView& view, std::uint64_t queries,
    CandidateBatchPaging paging = CandidateBatchPaging::Continuation) {
    CandidateCursorRequirements required{};
    REQUIRE(candidate_batch_requirements(view, queries, paging, &required) ==
            CandidateStatus::Success);
    return required;
}

// -------------------------------------------------------------- packed STR

bool retain_nothing(void*) noexcept { return true; }
void release_nothing(void*) noexcept {}

struct StrTree {
    Device<CandidateBox> bounds;
    Device<std::uint8_t> retained;
    Device<std::uint8_t> scratch;
    PackedStrIndexStorage storage;
    CandidateIndexView view() const { return storage.view; }
    const PackedStrPayload& payload() const {
        return *static_cast<const PackedStrPayload*>(
            storage.view.strategy_payload);
    }
};

// `window` is the cursor grid setting during the build: OneCta builds the
// view of a device without cooperative launch.
std::unique_ptr<StrTree> build_str(
    const std::vector<CandidateBox>& boxes,
    cursor_grid_testing::CursorGrid window =
        cursor_grid_plan == GridPlan::OneCta
            ? cursor_grid_testing::CursorGrid::OneCta
            : cursor_grid_testing::CursorGrid::Default) {
    auto tree = std::make_unique<StrTree>();
    const auto context = primitive_context();
    tree->bounds = Device<CandidateBox>(boxes.size());
    tree->bounds.upload(boxes);
    PackedStrBuildRequirements requirements{};
    REQUIRE(packed_str_build_requirements(context, boxes.size(),
                                          &requirements) ==
            CandidateStatus::Success);
    tree->retained = Device<std::uint8_t>(requirements.retained_bytes);
    tree->scratch = Device<std::uint8_t>(requirements.scratch_bytes);
    CandidateBuildTelemetry telemetry{};
    cursor_grid_testing::set_cursor_grid(window);
    const auto built = build_packed_str(
        context, {tree->bounds.data, nullptr, boxes.size(), boxes.size()},
        {1, 2, 3, 4}, 5, {retain_nothing, release_nothing, nullptr},
        {tree->retained.data, tree->retained.count},
        {tree->scratch.data, tree->scratch.count}, &tree->storage, &telemetry);
    cursor_grid_testing::set_cursor_grid(
        cursor_grid_testing::CursorGrid::Default);
    REQUIRE(built == CandidateStatus::Success);
    return tree;
}

// ---------------------------------------------------------------- quadtree

struct QtOwner {
    std::atomic<std::uint64_t> references{1};
    qt::Payload payload{};
    Device<std::uint64_t> codes;
    Device<std::uint64_t> rows;
    std::uint64_t original_rows = 0;
};

bool qt_retain(void* state) noexcept {
    static_cast<QtOwner*>(state)->references.fetch_add(1);
    return true;
}
void qt_release(void* state) noexcept {
    static_cast<QtOwner*>(state)->references.fetch_sub(1);
}
bool qt_validate(void* state, const qt::Payload* payload,
                 std::uint64_t original_rows, void*) noexcept {
    const auto* owner = static_cast<const QtOwner*>(state);
    return payload == &owner->payload && owner->original_rows == original_rows;
}

struct QtTree {
    QtOwner owner;
    std::uint64_t active_rows = 0;
    // A second payload over the same sorted arrays with a point directory
    // installed (build_directory).
    QtOwner directory_owner;
    Device<std::uint8_t> directory_storage;
    CandidateIndexView view() const {
        return qt::make_candidate_view(&owner.payload, {9, 8, 7, 6}, 3,
                                       owner.original_rows, active_rows);
    }
    CandidateIndexView directory_view() const {
        return qt::make_candidate_view(&directory_owner.payload,
                                       {9, 8, 7, 6}, 3,
                                       directory_owner.original_rows,
                                       active_rows);
    }
    qt::DeviceView device_view() const {
        return {owner.payload.root,       owner.payload.max_depth, 0,
                owner.payload.leaf_capacity, active_rows,
                owner.payload.codes,      owner.payload.rows};
    }
};

// Under the OneCta plan the build records the one-CTA window of a device
// without cooperative launch, as build_str does.
std::unique_ptr<QtTree> build_quadtree(const std::vector<double>& xy,
                                       qt::Bounds root, qt::Config config) {
    auto tree = std::make_unique<QtTree>();
    const std::uint64_t n = xy.size() / 2;
    const auto context = primitive_context();
    Device<double> coordinates(xy.size());
    coordinates.upload(xy);
    qt::BuildInput input{coordinates.data, nullptr, n, 2, root, config,
                         nullptr};
    qt::BuildRequirements requirements{};
    REQUIRE(qt::build_requirements(context, input, &requirements) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(requirements.decline ==
            (n ? qt::Decline::none : qt::Decline::empty));
    Device<std::uint64_t> codes[2]{Device<std::uint64_t>(n),
                                   Device<std::uint64_t>(n)};
    Device<std::uint64_t> rows[2]{Device<std::uint64_t>(n),
                                  Device<std::uint64_t>(n)};
    Device<std::uint8_t> scratch(requirements.scratch_bytes);
    Device<std::uint32_t> error(1);
    Device<std::uint64_t> active(1);
    qt::BuildStorage storage{{codes[0].data, codes[1].data},
                             {rows[0].data, rows[1].data},
                             requirements.item_bytes,
                             scratch.data,
                             scratch.count,
                             error.data,
                             active.data};
    qt::BuildResult result{};
    cursor_grid_testing::set_cursor_grid(
        cursor_grid_plan == GridPlan::OneCta
            ? cursor_grid_testing::CursorGrid::OneCta
            : cursor_grid_testing::CursorGrid::Default);
    const int built = qt::build_async(context, input, storage, &result);
    cursor_grid_testing::set_cursor_grid(
        cursor_grid_testing::CursorGrid::Default);
    REQUIRE(built == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaDeviceSynchronize());
    REQUIRE(error.download(1)[0] == 0);
    tree->active_rows = active.download(1)[0];
    tree->owner.original_rows = n;
    tree->owner.payload = result.payload;
    tree->owner.codes = std::move(codes[result.selected_buffer]);
    tree->owner.rows = std::move(rows[result.selected_buffer]);
    tree->owner.payload.retained_bytes = 2 * requirements.item_bytes;
    tree->owner.payload.build_peak_bytes =
        4 * requirements.item_bytes + requirements.scratch_bytes;
    tree->owner.payload.owner = {&tree->owner, qt_retain, qt_release,
                                 qt_validate};
    return tree;
}

// Installs a point directory (level 0: automatic) on the tree's second
// payload; returns the level built.
std::uint32_t build_directory(QtTree& tree, const std::vector<double>& xy,
                              std::uint32_t level) {
    const auto context = primitive_context();
    qt::DirectoryRequirements requirements{};
    REQUIRE(qt::directory_requirements(tree.owner.payload, tree.active_rows,
                                       level, &requirements) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    tree.directory_storage = Device<std::uint8_t>(requirements.bytes);
    Device<double> coordinates(xy.size());
    coordinates.upload(xy);
    Device<std::uint32_t> error(1);
    qt::Directory directory{};
    REQUIRE(qt::build_directory_async(
                context, tree.owner.payload, tree.active_rows,
                coordinates.data, 2, requirements,
                tree.directory_storage.data, tree.directory_storage.count,
                error.data, &directory) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaDeviceSynchronize());
    REQUIRE(error.download(1)[0] == qt::directory_error_none);
    tree.directory_owner.original_rows = tree.owner.original_rows;
    tree.directory_owner.payload = tree.owner.payload;
    tree.directory_owner.payload.directory = directory;
    tree.directory_owner.payload.owner = {&tree.directory_owner, qt_retain,
                                          qt_release, qt_validate};
    return requirements.level;
}

// ------------------------------------------------------------- execution

struct Sequence {
    std::vector<std::uint64_t> rows;
    std::uint64_t candidate_rows = 0;
    std::uint64_t visited_nodes = 0;
    std::uint64_t visited_leaves = 0;
    std::uint64_t pages = 0;
    std::uint64_t progress = 0;
    // Pages before the last that end short of the capacity: the work budget
    // ended them.
    std::uint64_t budget_pages = 0;
    // Quadtree cursors only: rounds that spanned more than one CTA.
    std::uint64_t grid_rounds = 0;
};

void set_cursor_grid(GridPlan plan, std::uint64_t page) {
    using cursor_grid_testing::CursorGrid;
    const bool one = plan == GridPlan::OneCta ||
                     (plan == GridPlan::Alternate && page % 2 == 1);
    cursor_grid_testing::set_cursor_grid(
        one                           ? CursorGrid::OneCta
        : plan == GridPlan::Oversized ? CursorGrid::Oversized
                                      : CursorGrid::Default);
}

Sequence run_cursor(const CandidateIndexView& view, CandidateBox query,
                    std::uint64_t capacity,
                    GridPlan grid = cursor_grid_plan) {
    const auto required = view.operations->requirements(view);
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> output(capacity);
    CandidateCursor cursor{};
    REQUIRE(create_candidate_cursor(view, view.owner, view.generation, query,
                                    storage.data, storage.count, nullptr,
                                    &cursor) == CandidateStatus::Success);
    Sequence result;
    for (;;) {
        std::uint64_t count = UINT64_MAX;
        set_cursor_grid(grid, result.pages);
        const auto status = candidate_cursor_next(&cursor, output.data,
                                                  capacity, &count, nullptr);
        set_cursor_grid(GridPlan::Default, 0);
        REQUIRE(count <= capacity);
        ++result.pages;
        ++pages_requested;
        // Each row publishes once and each Progress page consumes a work
        // quantum, so a cursor that republishes fails here instead of
        // paging forever.
        REQUIRE(result.pages <= 2 * view.active_rows + 64);
        if (status == CandidateStatus::Progress) {
            REQUIRE(count == 0);
            ++result.progress;
            ++result.budget_pages;
            continue;
        }
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done);
        if (status == CandidateStatus::Success) REQUIRE(count > 0);
        // A non-final page is always full unless it hit the work budget.
        const auto page = output.download(count);
        result.rows.insert(result.rows.end(), page.begin(), page.end());
        if (status == CandidateStatus::Done) break;
        if (count < capacity) ++result.budget_pages;
    }
    CandidateTelemetry telemetry{};
    const auto telemetry_status =
        candidate_cursor_telemetry(&cursor, &telemetry, nullptr);
    REQUIRE(telemetry_status == CandidateStatus::Success ||
            telemetry_status == CandidateStatus::Done);
    REQUIRE(telemetry.traversal.pages == result.pages);
    result.candidate_rows = telemetry.traversal.candidate_rows;
    result.visited_nodes = telemetry.traversal.visited_nodes;
    result.visited_leaves = telemetry.traversal.visited_leaves;
    if (view.kind == CandidateIndexKind::Quadtree) {
        result.grid_rounds = qt::testing::cursor_grid_rounds(storage.data,
                                                             nullptr);
        REQUIRE(result.grid_rounds != UINT64_MAX);
    }
    destroy_candidate_cursor(&cursor, nullptr);
    return result;
}

using Pairs = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

// Growing resumed chunks must cross the cooperative-limit boundary.
struct NamedSchedule {
    const char* name;
    CandidateBatchSchedule schedule;
    // Flip the forced walk form on every page (resume across forms).
    bool alternate = false;
};

std::vector<NamedSchedule> batch_schedules() {
    std::vector<NamedSchedule> schedules;
    schedules.push_back({"default", {}});
    CandidateBatchSchedule thread{};
    thread.walk = CandidateBatchWalk::Thread;
    schedules.push_back({"thread", thread});
    CandidateBatchSchedule cooperative{};
    cooperative.walk = CandidateBatchWalk::Cooperative;
    schedules.push_back({"cooperative", cooperative});
    CandidateBatchSchedule mixed{};
    mixed.cooperative_limit = 64;
    schedules.push_back({"cooperative<=64", mixed});
    CandidateBatchSchedule sorted = thread;
    sorted.sort_threshold = 1;
    schedules.push_back({"thread sorted", sorted, true});
    CandidateBatchSchedule unsorted = cooperative;
    unsorted.sort_threshold = UINT64_MAX;
    schedules.push_back({"cooperative unsorted", unsorted, true});
    // Each form, and forms switching mid-cursor; the sanitizer set skips the
    // sorted schedule (CCCL's radix sort dominates racecheck time).
    if (sanitize_run) schedules = {schedules[1], schedules[2], schedules[5]};
    else if (reduced_checks)
        schedules = {schedules[0], schedules[1], schedules[2], schedules[4]};
    return schedules;
}

// Runs the many-query cursor to completion and checks after every page that
// the continuation is the exact position of the published prefix.
Pairs run_batch(const CandidateIndexView& view,
                const std::vector<CandidateBox>& queries,
                std::uint64_t capacity,
                const std::vector<std::uint64_t>& per_query,
                const NamedSchedule& schedule = {"default", {}},
                CandidateBatchResult result = CandidateBatchResult::Candidates) {
    if (std::getenv("CUGEO_GEOMETRY_CUDA_DIFFERENTIAL_TRACE"))
        std::printf("   batch %s capacity %llu result %u queries %zu\n",
                    schedule.name, static_cast<unsigned long long>(capacity),
                    unsigned(result), queries.size());
    Device<CandidateBox> boxes(queries.size());
    boxes.upload(queries);
    const auto required = batch_requirements(view, queries.size());
    REQUIRE(required.bytes && required.alignment);
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> query_out(capacity);
    Device<std::uint64_t> row_out(capacity);
    CandidateBatchCursor cursor{};
    CandidateBatchQueries batch_queries{boxes.data, queries.size()};
    batch_queries.schedule = schedule.schedule;
    batch_queries.result = result;
    REQUIRE(create_candidate_batch_cursor(
                view, view.owner, view.generation, batch_queries,
                storage.data, storage.count, nullptr, &cursor) ==
            CandidateStatus::Success);
    std::vector<std::uint64_t> prefix(per_query.size() + 1, 0);
    for (std::size_t i = 0; i < per_query.size(); ++i)
        prefix[i + 1] = prefix[i] + per_query[i];
    Pairs pairs;
    for (std::uint64_t pages = 0;; ++pages, ++pages_requested) {
        REQUIRE(pages < 4 * (prefix.back() + queries.size()) + 64);
        if (schedule.alternate)
            cursor.queries.schedule.walk =
                pages % 2 ? CandidateBatchWalk::Thread
                          : CandidateBatchWalk::Cooperative;
        std::uint64_t count = UINT64_MAX;
        const auto status = candidate_batch_cursor_next(
            &cursor, query_out.data, row_out.data, capacity, &count, nullptr);
        REQUIRE(count <= capacity);
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done ||
                status == CandidateStatus::Progress);
        if (status == CandidateStatus::Success) REQUIRE(count > 0);
        if (status == CandidateStatus::Progress) REQUIRE(count == 0);
        const auto q = query_out.download(count);
        const auto r = row_out.download(count);
        for (std::uint64_t i = 0; i < count; ++i) pairs.push_back({q[i], r[i]});
        // Exact continuation: (next_query, skip) names the next unpublished
        // candidate in single-query order.
        const auto& at = cursor.continuation;
        REQUIRE(at.next_query <= queries.size());
        REQUIRE(prefix[at.next_query] + at.skip == pairs.size());
        if (at.next_query < queries.size())
            REQUIRE(at.skip < per_query[at.next_query] ||
                    (at.skip == 0 && per_query[at.next_query] == 0));
        if (status == CandidateStatus::Done) {
            REQUIRE(at.next_query == queries.size());
            break;
        }
    }
    REQUIRE(cursor.candidate_rows == pairs.size());
    destroy_candidate_batch_cursor(&cursor, nullptr);
    REQUIRE(cursor.state == CandidateCursorState::Empty);
    return pairs;
}

// Admission reads a strategy's planned requirements for `queries` queries
// before the build; they equal the built `view`'s, for a quadtree without a
// point directory, as the provider builds.
void require_before_build(const CandidateIndexView& view,
                          std::uint64_t queries) {
    const auto required = batch_requirements(
        view, queries, CandidateBatchPaging::Planned);
    const bool directory =
        view.kind == CandidateIndexKind::Quadtree &&
        static_cast<const qt::Payload*>(view.strategy_payload)->directory.level;
    auto before_build = required;
    if (view.kind == CandidateIndexKind::PackedStr)
        REQUIRE(packed_str_batch_requirements(primitive_context(), queries,
                                              CandidateBatchPaging::Planned,
                                              &before_build) ==
                CandidateStatus::Success);
    else if (view.kind == CandidateIndexKind::Quadtree && !directory)
        REQUIRE(qt::batch_requirements_before_build(
                    primitive_context(), queries,
                    CandidateBatchPaging::Planned, &before_build) ==
                CandidateStatus::Success);
    REQUIRE(before_build.bytes == required.bytes &&
            before_build.alignment == required.alignment);
}

Pairs run_planned(const CandidateIndexView& view,
                  const std::vector<CandidateBox>& queries,
                  std::uint64_t capacity,
                  const std::vector<std::uint64_t>& per_query,
                  const NamedSchedule& schedule = {"default", {}}) {
    Device<CandidateBox> boxes(queries.size());
    boxes.upload(queries);
    const auto limit = candidate_batch_plan_limit;
    const auto required = batch_requirements(
        view, queries.size(), CandidateBatchPaging::Planned);
    REQUIRE(required.bytes && required.alignment);
    REQUIRE(required.bytes ==
            batch_requirements(
                view, std::min<std::uint64_t>(queries.size(), limit),
                CandidateBatchPaging::Planned)
                .bytes);
    require_before_build(view, queries.size());
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> query_out(capacity), row_out(capacity);
    Device<std::uint32_t> fault(1);
    fault.upload(std::vector<std::uint32_t>{0});
    CandidateBatchCursor cursor{};
    CandidateBatchQueries batch_queries{boxes.data, queries.size()};
    batch_queries.schedule = schedule.schedule;
    batch_queries.paging = CandidateBatchPaging::Planned;
    REQUIRE(create_candidate_batch_cursor(
                view, view.owner, view.generation, batch_queries,
                storage.data, storage.count, nullptr, &cursor) ==
            CandidateStatus::Success);
    Pairs pairs;
    const std::uint64_t split = queries.size() / 3;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (const auto& [begin, end] :
         {std::pair{std::uint64_t{0}, split},
          std::pair{split, std::uint64_t(queries.size())}})
        for (auto first = begin;;) {
            ranges.push_back({first, std::min(end, first + limit)});
            if (ranges.back().second == end) break;
            first = ranges.back().second;
        }
    for (const auto& [first, last] : ranges) {
        std::uint64_t total = 0;
        for (auto q = first; q < last; ++q) total += per_query[q];
        std::uint64_t pages = UINT64_MAX;
        const auto planned = candidate_batch_cursor_plan(
            &cursor, first, last - first, capacity, &pages, nullptr);
        REQUIRE(planned == (total ? CandidateStatus::Success
                                  : CandidateStatus::Done));
        REQUIRE(pages == (total + capacity - 1) / capacity);
        for (std::uint64_t page = 0; page < pages; ++page) {
            if (schedule.alternate)
                cursor.queries.schedule.walk =
                    page % 2 ? CandidateBatchWalk::Thread
                             : CandidateBatchWalk::Cooperative;
            std::uint64_t count = 0;
            const auto status = candidate_batch_cursor_page(
                &cursor, query_out.data, row_out.data, &count, fault.data,
                nullptr);
            REQUIRE(status == (page + 1 == pages ? CandidateStatus::Done
                                                 : CandidateStatus::Success));
            REQUIRE(count == std::min(capacity, total - page * capacity));
            const auto q = query_out.download(count);
            const auto r = row_out.download(count);
            for (std::uint64_t i = 0; i < count; ++i)
                pairs.push_back({q[i], r[i]});
        }
    }
    REQUIRE(fault.download(1)[0] == 0);
    // A plan past one range, or a page past the last plan, is refused and
    // ends the cursor.
    std::uint64_t count = 1, pages = 1;
    REQUIRE((queries.size() > limit
                 ? candidate_batch_cursor_plan(&cursor, 0, limit + 1, capacity,
                                               &pages, nullptr) ==
                           CandidateStatus::BadQuery &&
                       pages == 0
                 : candidate_batch_cursor_page(&cursor, query_out.data,
                                               row_out.data, &count,
                                               fault.data, nullptr) ==
                           CandidateStatus::BadQuery &&
                       count == 0) &&
            cursor.state == CandidateCursorState::Terminal);
    destroy_candidate_batch_cursor(&cursor, nullptr);
    return pairs;
}

struct Stats {
    std::uint64_t queries = 0;
    std::uint64_t candidates = 0;
    std::uint64_t max_candidates = 0;
};
Stats totals;

// Page capacities that replace batch_checks' defaults while set (exact-count
// boundary fixtures).
std::vector<std::uint64_t> capacity_override;

void batch_checks(const CandidateIndexView& view,
                  const std::vector<CandidateBox>& queries,
                  const std::vector<std::vector<std::uint64_t>>& expected,
                  CandidateBatchResult result =
                      CandidateBatchResult::Candidates) {
    // 1 to 257 queries cross the 256-byte alignment step of every per-query
    // array, byte arrays included.
    if (result == CandidateBatchResult::Candidates)
        for (std::uint64_t count = 1; count <= 257; ++count)
            require_before_build(view, count);
    std::vector<std::uint64_t> per_query;
    Pairs expected_pairs;
    for (std::uint64_t q = 0; q < queries.size(); ++q) {
        per_query.push_back(expected[q].size());
        for (auto row : expected[q]) expected_pairs.push_back({q, row});
    }
    const std::uint64_t large = 1 << 22;
    const std::uint64_t small =
        expected_pairs.size() > 60000 ? 4093 : 7;
    // 5000 keeps Morton-ordered chunks (>= 4096 queries) on multi-page
    // many-query fixtures.
    auto capacities = capacity_override;
    if (capacities.empty())
        capacities = {large, std::uint64_t{5000}, std::uint64_t{1000}, small};
    for (const auto& schedule : batch_schedules())
        for (auto capacity : capacities) {
            // Tiny pages over a large result cost one host round trip each
            // (and several instrumented launches under a sanitizer); the
            // bounded head below keeps capacities 1 and 2 covered.
            if (expected_pairs.size() / capacity >
                (sanitize_run ? 400u : small_run ? 500u : 20000u))
                continue;
            REQUIRE(run_batch(view, queries, capacity, per_query, schedule,
                              result) == expected_pairs);
            if (result == CandidateBatchResult::Candidates)
                REQUIRE(run_planned(view, queries, capacity, per_query,
                                    schedule) == expected_pairs);
        }
    std::vector<CandidateBox> head;
    std::vector<std::uint64_t> head_counts;
    Pairs head_pairs;
    std::uint64_t head_rows = 0;
    const std::uint64_t head_limit =
        sanitize_run || small_run ? 60 : (reduced_checks ? 1000 : 3000);
    for (std::uint64_t q = 0; q < queries.size() && head_rows < head_limit;
         ++q) {
        if (per_query[q] > (small_run ? 2 * head_limit : 1500)) continue;
        for (auto row : expected[q])
            head_pairs.push_back({head.size(), row});
        head.push_back(queries[q]);
        head_counts.push_back(per_query[q]);
        head_rows += per_query[q];
    }
    for (const auto& schedule : batch_schedules())
        for (std::uint64_t capacity : {std::uint64_t{1}, std::uint64_t{2}}) {
            REQUIRE(run_batch(view, head, capacity, head_counts, schedule,
                              result) == head_pairs);
            if (result == CandidateBatchResult::Candidates)
                REQUIRE(run_planned(view, head, capacity, head_counts,
                                    schedule) == head_pairs);
        }
}

// Packed STR candidates are exact box overlaps; quadtree whole leaves
// may add false positives, so only coverage is required there.
enum class Completeness { Exact, Superset };

// The candidate sequence of one query, checked against `brute` (the sorted
// rows a brute-force filter over every input row selects): each row once and
// below `rows`, and equal to or a superset of `brute`.
void complete(std::vector<std::uint64_t> sequence,
              const std::vector<std::uint64_t>& brute, std::uint64_t rows,
              Completeness completeness) {
    std::sort(sequence.begin(), sequence.end());
    REQUIRE(std::adjacent_find(sequence.begin(), sequence.end()) ==
            sequence.end());
    REQUIRE(sequence.empty() || sequence.back() < rows);
    if (completeness == Completeness::Exact)
        REQUIRE(sequence == brute);
    else
        REQUIRE(std::includes(sequence.begin(), sequence.end(), brute.begin(),
                              brute.end()));
}

template <class Oracle>
std::vector<legacy::Result> differential(
    const CandidateIndexView& view, const std::vector<CandidateBox>& queries,
    Oracle oracle, const std::vector<std::vector<std::uint64_t>>& brute,
    Completeness completeness, std::uint64_t small_capacity_queries,
    std::uint64_t cursor_queries) {
    std::vector<legacy::Result> expected;
    expected.reserve(queries.size());
    std::vector<std::vector<std::uint64_t>> sequences;
    std::uint64_t candidates = 0;
    // The oracle is a function of the query box, so a repeated box (by bit
    // pattern, NaN included) reuses the first answer.
    std::map<std::array<std::uint64_t, 4>, std::uint64_t> first_of;
    for (std::uint64_t q = 0; q < queries.size(); ++q) {
        std::array<std::uint64_t, 4> key;
        static_assert(sizeof(key) == sizeof(CandidateBox));
        std::memcpy(key.data(), &queries[q], sizeof(key));
        const auto [seen, fresh] = first_of.emplace(key, q);
        expected.push_back(fresh ? oracle(queries[q]) : expected[seen->second]);
        REQUIRE(expected.back().rows.size() ==
                expected.back().candidate_rows);
        complete(expected.back().rows, brute[q], view.original_rows,
                 completeness);
        sequences.push_back(expected.back().rows);
        candidates += expected.back().rows.size();
        totals.max_candidates =
            std::max<std::uint64_t>(totals.max_candidates,
                                    expected.back().rows.size());
    }
    totals.queries += queries.size();
    totals.candidates += candidates;

    // Small page capacities cost one host round trip per page, so they run
    // on bounded outputs; wide queries use a mid-size page instead.
    for (std::uint64_t q = 0; q < queries.size() && q < cursor_queries;
         ++q) {
        const std::uint64_t large = 1 << 20;
        const std::uint64_t per = sequences[q].size();
        const std::uint64_t mid = per > 8192 ? 4093 : 7;
        for (std::uint64_t capacity :
             {large, mid, std::uint64_t{2}, std::uint64_t{1}}) {
            if (capacity <= 2 && (q >= small_capacity_queries ||
                                  per > (small_run ? 256u : 2048u)))
                continue;
            const auto actual = run_cursor(view, queries[q], capacity);
            REQUIRE(actual.rows == expected[q].rows);
            REQUIRE(actual.candidate_rows == expected[q].candidate_rows);
            // The quadtree cursor's node and leaf counters equal the
            // reference's once it is done
            // (contracts/quadtree-candidate-index.md, single-query cursor).
            if (view.kind == CandidateIndexKind::Quadtree) {
                REQUIRE(actual.visited_nodes == expected[q].visited_nodes);
                REQUIRE(actual.visited_leaves == expected[q].visited_leaves);
            }
        }
    }
    batch_checks(view, queries, sequences);
    return expected;
}

bool finite_present(CandidateBox box) {
    return std::isfinite(box.xmin) && std::isfinite(box.ymin) &&
           std::isfinite(box.xmax) && std::isfinite(box.ymax) &&
           box.xmin <= box.xmax && box.ymin <= box.ymax;
}

// Brute force over every input box: the rows whose finite, nonempty box
// meets the closed query box, ascending.
std::vector<std::vector<std::uint64_t>> brute_boxes(
    const std::vector<CandidateBox>& boxes,
    const std::vector<CandidateBox>& queries) {
    std::vector<std::vector<std::uint64_t>> result(queries.size());
    for (std::uint64_t q = 0; q < queries.size(); ++q) {
        const auto& query = queries[q];
        for (std::uint64_t row = 0; row < boxes.size(); ++row) {
            const auto& box = boxes[row];
            if (finite_present(box) && box.xmin <= query.xmax &&
                box.xmax >= query.xmin && box.ymin <= query.ymax &&
                box.ymax >= query.ymin)
                result[q].push_back(row);
        }
    }
    return result;
}

void str_case(const char* name, const std::vector<CandidateBox>& boxes,
              const std::vector<CandidateBox>& queries,
              std::uint64_t small_capacity_queries = 24,
              std::uint64_t cursor_queries = UINT64_MAX) {
    current_case = std::string("packed STR: ") + name;
    const std::uint64_t first_page = pages_requested;
    std::printf("%s ...\n", current_case.c_str());
    auto tree = build_str(boxes);
    const auto view = tree->view();
    const auto& payload = tree->payload();
    differential(
        view, queries,
        [&](CandidateBox query) {
            return legacy::str::enumerate(payload, view.generation, query);
        },
        brute_boxes(boxes, queries), Completeness::Exact,
        small_capacity_queries, cursor_queries);
    std::printf("%-44s rows=%-8zu queries=%-5zu pages=%-7llu PASS\n",
                current_case.c_str(), boxes.size(), queries.size(),
                static_cast<unsigned long long>(pages_requested - first_page));
}

bool point_in_box(const std::vector<double>& xy, std::uint64_t row,
                  CandidateBox box) {
    const double x = xy[2 * row];
    const double y = xy[2 * row + 1];
    return x >= box.xmin && x <= box.xmax && y >= box.ymin && y <= box.ymax;
}

// Brute force over every input point: the rows in the closed query box,
// ascending.
std::vector<std::vector<std::uint64_t>> brute_points(
    const std::vector<double>& xy, const std::vector<CandidateBox>& queries) {
    std::vector<std::vector<std::uint64_t>> result(queries.size());
    for (std::uint64_t q = 0; q < queries.size(); ++q)
        for (std::uint64_t row = 0; row < xy.size() / 2; ++row)
            if (point_in_box(xy, row, queries[q])) result[q].push_back(row);
    return result;
}

// Whole-cell superset oracle: every active point, in sorted order, whose
// depth-`level` directory cell the clamped, quantized query grid touches.
// `cells` holds each sorted point's cell coordinates at that level.
std::vector<std::uint64_t> cell_superset(
    const qt::DeviceView& view,
    const std::vector<std::pair<std::uint32_t, std::uint32_t>>& cells,
    const std::vector<std::uint64_t>& rows, std::uint32_t level,
    CandidateBox box) {
    std::vector<std::uint64_t> result;
    const auto cursor =
        qt::make_cursor(view, {box.xmin, box.ymin, box.xmax, box.ymax});
    if (cursor.status != qt::CursorStatus::active) return result;
    const auto shift = view.max_depth - level;
    const auto x0 = cursor.query.xmin >> shift;
    const auto x1 = cursor.query.xmax >> shift;
    const auto y0 = cursor.query.ymin >> shift;
    const auto y1 = cursor.query.ymax >> shift;
    // Sorted positions are in Morton order, so the window's points lie
    // between its lower-left and upper-right cells' codes.
    const auto low = cugeo_geometry_cuda::geometry::morton_code::encode(
        std::uint32_t(x0), std::uint32_t(y0));
    const auto high = cugeo_geometry_cuda::geometry::morton_code::encode(
        std::uint32_t(x1), std::uint32_t(y1));
    for (std::uint64_t k = 0; k < cells.size(); ++k) {
        const auto [x, y] = cells[k];
        const auto code = cugeo_geometry_cuda::geometry::morton_code::encode(x, y);
        if (code < low) continue;
        if (code > high) break;
        if (x >= x0 && x <= x1 && y >= y0 && y <= y1)
            result.push_back(rows[k]);
    }
    return result;
}

void directory_checks(QtTree& tree, const std::vector<double>& xy,
                      std::uint32_t level,
                      const std::vector<CandidateBox>& queries,
                      const std::vector<legacy::Result>& expected,
                      const std::vector<std::vector<std::uint64_t>>& brute) {
    if (tree.owner.payload.max_depth == 0) return;
    const auto built = build_directory(tree, xy, level);
    const auto device = tree.device_view();
    const auto view = tree.directory_view();
    const Device<std::uint64_t>& codes = tree.owner.codes;
    const Device<std::uint64_t>& rows = tree.owner.rows;
    const auto host_codes = codes.download(tree.active_rows);
    const auto host_rows = rows.download(tree.active_rows);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> host_cells;
    for (auto code : host_codes) {
        const auto cell = cugeo_geometry_cuda::geometry::morton_code::decode(code);
        const auto shift = tree.owner.payload.max_depth - built;
        host_cells.push_back({cell.x >> shift, cell.y >> shift});
    }
    std::vector<std::vector<std::uint64_t>> candidates, exact, cells;
    for (std::uint64_t q = 0; q < queries.size(); ++q) {
        candidates.push_back(expected[q].rows);
        exact.emplace_back();
        for (auto row : expected[q].rows)
            if (point_in_box(xy, row, queries[q])) exact.back().push_back(row);
        cells.push_back(cell_superset(device, host_cells, host_rows, built,
                                      queries[q]));
        auto sorted_exact = exact.back();
        auto sorted_cells = cells.back();
        std::sort(sorted_exact.begin(), sorted_exact.end());
        std::sort(sorted_cells.begin(), sorted_cells.end());
        REQUIRE(sorted_exact == brute[q]);
        REQUIRE(std::includes(sorted_cells.begin(), sorted_cells.end(),
                              sorted_exact.begin(), sorted_exact.end()));
    }
    batch_checks(view, queries, candidates);
    batch_checks(view, queries, exact, CandidateBatchResult::ExactPoints);
    // Coarse cells make huge supersets; check a query prefix whose superset
    // stays bounded (it still spans many small pages).
    std::uint64_t cell_pairs = 0;
    std::uint64_t cell_queries = 0;
    while (cell_queries < queries.size() &&
           cell_pairs + cells[cell_queries].size() <= 400000)
        cell_pairs += cells[cell_queries++].size();
    if (cell_queries == queries.size()) {
        batch_checks(view, queries, cells,
                     CandidateBatchResult::CellSuperset);
    } else if (cell_queries) {
        batch_checks(view,
                     std::vector<CandidateBox>(queries.begin(),
                                               queries.begin() +
                                                   cell_queries),
                     std::vector<std::vector<std::uint64_t>>(
                         cells.begin(), cells.begin() + cell_queries),
                     CandidateBatchResult::CellSuperset);
    }
    // Result modes the plain quadtree view cannot serve fail closed.
    Device<CandidateBox> boxes(1);
    boxes.upload({CandidateBox{0, 0, 0, 0}});
    const auto plain = tree.view();
    const auto required = batch_requirements(plain, 1);
    Device<std::uint8_t> storage(required.bytes);
    for (auto result : {CandidateBatchResult::ExactPoints,
                        CandidateBatchResult::CellSuperset}) {
        CandidateBatchQueries request{boxes.data, 1};
        request.result = result;
        CandidateBatchCursor cursor{};
        REQUIRE(create_candidate_batch_cursor(
                    plain, plain.owner, plain.generation, request,
                    storage.data, storage.count, nullptr, &cursor) ==
                CandidateStatus::BadQuery);
    }
    std::printf("   directory level %u: candidates, exact and cell modes "
                "PASS\n",
                built);
}

void quadtree_case(const char* name, const std::vector<double>& xy,
                   qt::Bounds root, qt::Config config,
                   const std::vector<CandidateBox>& queries,
                   std::uint64_t small_capacity_queries = 24,
                   std::uint64_t cursor_queries = UINT64_MAX) {
    current_case = std::string("quadtree: ") + name;
    std::printf("%s ...\n", current_case.c_str());
    const std::uint64_t first_page = pages_requested;
    auto tree = build_quadtree(xy, root, config);
    const auto view = tree->view();
    const auto device = tree->device_view();
    const auto brute = brute_points(xy, queries);
    const auto expected = differential(
        view, queries,
        [&](CandidateBox query) {
            return legacy::qt::enumerate_all(
                device, {query.xmin, query.ymin, query.xmax, query.ymax});
        },
        brute, Completeness::Superset, small_capacity_queries,
        cursor_queries);
    // Automatic, coarsest and deepest supported directory levels; --small
    // the automatic level and --sanitize the deepest. The directory walks
    // launch no single-query cursor, so a --cursor-grid run skips them.
    for (std::uint32_t level :
         {0u, 1u, std::min(config.max_depth, qt::directory_max_level)})
        if (cursor_grid_plan == GridPlan::Default &&
            (!small_run || level == 0) && (!sanitize_run || level > 1)) {
            reduced_checks = true;
            directory_checks(*tree, xy, level, queries, expected, brute);
            reduced_checks = false;
        }
    std::printf("%-44s rows=%-8zu queries=%-5zu pages=%-7llu PASS\n",
                current_case.c_str(), xy.size() / 2, queries.size(),
                static_cast<unsigned long long>(pages_requested - first_page));
}

// ---------------------------------------------------------------- fixtures

std::mt19937_64 rng(0x5eed5eedULL);

double uniform(double low, double high) {
    return std::uniform_real_distribution<double>(low, high)(rng);
}

// Coordinates on a 1/8 grid make exact edge contacts and equal centers
// common instead of measure-zero.
double snapped(double low, double high) {
    return std::floor(uniform(low, high) * 8.0) / 8.0;
}

std::vector<CandidateBox> random_boxes(std::uint64_t n, double extent,
                                       double max_size) {
    std::vector<CandidateBox> boxes;
    boxes.reserve(n);
    for (std::uint64_t i = 0; i < n; ++i) {
        const auto x = snapped(-extent, extent);
        const auto y = snapped(-extent, extent);
        const auto w = std::floor(uniform(0, max_size) * 8.0) / 8.0;
        const auto h = std::floor(uniform(0, max_size) * 8.0) / 8.0;
        boxes.push_back({x, y, x + w, y + h});
    }
    return boxes;
}

std::vector<CandidateBox> random_queries(std::uint64_t n, double extent,
                                         double max_size) {
    auto queries = random_boxes(n, extent, max_size);
    // Zero-area point and line queries, and the whole domain.
    queries.push_back({0, 0, 0, 0});
    queries.push_back({-extent, 0, extent, 0});
    queries.push_back({-2 * extent, -2 * extent, 2 * extent, 2 * extent});
    return queries;
}

// Every node's bounds span [-10, 10]^2, but only every `stride`-th row (a
// bar through y = 9) meets a query at (9, 9): the window spans many CTAs
// while few rows publish, so small pages cut rounds between CTAs.
std::vector<CandidateBox> crosses(std::uint64_t n, std::uint64_t stride) {
    std::vector<CandidateBox> boxes;
    boxes.reserve(n);
    for (std::uint64_t i = 0; i < n; ++i)
        if (i % stride == 0)
            boxes.push_back({-10, 8.5, 10, 9.5});
        else if (i & 1)
            boxes.push_back({-10, -1, 10, 1});
        else
            boxes.push_back({-1, -10, 1, 10});
    return boxes;
}
const std::vector<CandidateBox> cross_queries{
    {9, 9, 9, 9}, {9, -9, 9, -9}, {-0.5, -0.5, 0.5, 0.5}};

// Page boundaries may vary with grid size; the concatenated sequence must not.
void str_budget_case() {
    current_case = "packed STR: pages the work budget ends, every grid";
    std::printf("%s ...\n", current_case.c_str());
    const auto boxes = crosses(small_run ? 150000 : 400000, 997);
    const std::vector<CandidateBox> queries{{9, 9, 9, 9},
                                            {-20, -20, 20, 20}};
    const auto brute = brute_boxes(boxes, queries);
    for (const auto window : {cursor_grid_testing::CursorGrid::Default,
                              cursor_grid_testing::CursorGrid::OneCta}) {
        auto tree = build_str(boxes, window);
        const auto view = tree->view();
        for (std::uint64_t q = 0; q < queries.size(); ++q) {
            const auto expected = legacy::str::enumerate(
                tree->payload(), view.generation, queries[q]);
            complete(expected.rows, brute[q], view.original_rows,
                     Completeness::Exact);
            for (auto grid : {GridPlan::Default, GridPlan::OneCta,
                              GridPlan::Alternate, GridPlan::Oversized})
                for (std::uint64_t capacity : {std::uint64_t{1} << 20,
                                               std::uint64_t{4093}}) {
                    const auto actual =
                        run_cursor(view, queries[q], capacity, grid);
                    REQUIRE(actual.rows == expected.rows);
                    REQUIRE(actual.candidate_rows ==
                            expected.candidate_rows);
                    if (capacity > boxes.size())
                        REQUIRE(actual.budget_pages != 0);
                }
        }
    }
    std::printf("%s PASS\n", current_case.c_str());
}

// Unrelated recoverable CUDA errors must survive a successful direct launch.
void launch_failure_checks(const CandidateIndexView& view,
                           CandidateBox query) {
    using cursor_grid_testing::CursorGrid;
    const auto required = view.operations->requirements(view);
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> output(64);
    CandidateCursor cursor{};
    cursor_grid_testing::set_cursor_grid(CursorGrid::Unlaunchable);
    const auto created =
        create_candidate_cursor(view, view.owner, view.generation, query,
                                storage.data, storage.count, nullptr, &cursor);
    cursor_grid_testing::set_cursor_grid(CursorGrid::Default);
    REQUIRE(created == CandidateStatus::DeviceError);
    REQUIRE(cudaGetLastError() == cudaSuccess);

    REQUIRE(create_candidate_cursor(view, view.owner, view.generation, query,
                                    storage.data, storage.count, nullptr,
                                    &cursor) == CandidateStatus::Success);
    std::uint64_t count = UINT64_MAX;
    cursor_grid_testing::set_cursor_grid(CursorGrid::Unlaunchable);
    const auto status =
        candidate_cursor_next(&cursor, output.data, 64, &count, nullptr);
    cursor_grid_testing::set_cursor_grid(CursorGrid::Default);
    REQUIRE(status == CandidateStatus::DeviceError);
    REQUIRE(count == 0);
    REQUIRE(cudaGetLastError() == cudaSuccess);
    destroy_candidate_cursor(&cursor, nullptr);

    // A refused allocation leaves a recoverable error pending.
    const auto provoke = [] {
        void* unused = nullptr;
        REQUIRE(cudaMalloc(&unused, SIZE_MAX / 2) ==
                cudaErrorMemoryAllocation);
    };
    provoke();
    REQUIRE(create_candidate_cursor(view, view.owner, view.generation, query,
                                    storage.data, storage.count, nullptr,
                                    &cursor) == CandidateStatus::Success);
    REQUIRE(cudaGetLastError() == cudaErrorMemoryAllocation);
    provoke();
    count = UINT64_MAX;
    const auto paged =
        candidate_cursor_next(&cursor, output.data, 64, &count, nullptr);
    REQUIRE(paged == CandidateStatus::Success ||
            paged == CandidateStatus::Done);
    REQUIRE(count > 0);
    REQUIRE(cudaGetLastError() == cudaErrorMemoryAllocation);
    destroy_candidate_cursor(&cursor, nullptr);
}

struct BatchRun {
    CandidateStatus status = CandidateStatus::Done;
    Pairs pairs;
};

BatchRun batch_run(const CandidateIndexView& view,
                   const Device<CandidateBox>& boxes, std::uint64_t capacity,
                   CandidateBatchPaging paging,
                   const CandidateBatchSchedule& schedule,
                   CandidateBatchResult result) {
    const auto required =
        batch_requirements(view, boxes.count, paging);
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> query_out(capacity), row_out(capacity);
    Device<std::uint32_t> fault(1);
    fault.upload(std::vector<std::uint32_t>{0});
    CandidateBatchQueries queries{boxes.data, boxes.count, schedule, result,
                                  paging};
    CandidateBatchCursor cursor{};
    BatchRun run;
    run.status = create_candidate_batch_cursor(
        view, view.owner, view.generation, queries, storage.data,
        storage.count, nullptr, &cursor);
    if (run.status != CandidateStatus::Success) return run;
    const auto page_done = [&](CandidateStatus status, std::uint64_t count) {
        if (status != CandidateStatus::Success &&
            status != CandidateStatus::Progress &&
            status != CandidateStatus::Done) {
            REQUIRE(count == 0 &&
                    cursor.state == CandidateCursorState::Terminal);
            run.status = status;
            return true;
        }
        const auto q = query_out.download(count);
        const auto r = row_out.download(count);
        for (std::uint64_t i = 0; i < count; ++i)
            run.pairs.push_back({q[i], r[i]});
        run.status = CandidateStatus::Done;
        return status == CandidateStatus::Done;
    };
    if (paging == CandidateBatchPaging::Continuation) {
        for (bool ended = false; !ended;) {
            std::uint64_t count = UINT64_MAX;
            const auto status = candidate_batch_cursor_next(
                &cursor, query_out.data, row_out.data, capacity, &count,
                nullptr);
            ended = page_done(status, count);
        }
    } else {
        std::uint64_t pages = 0;
        const auto planned = candidate_batch_cursor_plan(
            &cursor, 0, boxes.count, capacity, &pages, nullptr);
        if (planned != CandidateStatus::Success)
            page_done(planned, 0);
        for (bool ended = planned != CandidateStatus::Success; !ended;) {
            std::uint64_t count = UINT64_MAX;
            const auto status = candidate_batch_cursor_page(
                &cursor, query_out.data, row_out.data, &count, fault.data,
                nullptr);
            ended = page_done(status, count);
        }
        REQUIRE(fault.download(1)[0] == 0);
    }
    destroy_candidate_batch_cursor(&cursor, nullptr);
    return run;
}

// A pending refusal after success proves every actual launch was failed
// once. Start without CUDA errors: the layout sizing query consumes them.
void batch_launch_failure_checks(const CandidateIndexView& view,
                                 const std::vector<CandidateBox>& queries,
                                 const Pairs& expected,
                                 CandidateBatchResult result) {
    namespace launch = kernel_launch_testing;
    Device<CandidateBox> boxes(queries.size());
    boxes.upload(queries);
    const std::uint64_t capacity = std::max<std::uint64_t>(
        1, expected.size() / 3);
    CandidateBatchSchedule sorted{};
    sorted.walk = CandidateBatchWalk::Thread;
    sorted.sort_threshold = 1;
    CandidateBatchSchedule cooperative{};
    cooperative.walk = CandidateBatchWalk::Cooperative;
    for (auto paging : {CandidateBatchPaging::Continuation,
                        CandidateBatchPaging::Planned}) {
        if (paging == CandidateBatchPaging::Planned &&
            result != CandidateBatchResult::Candidates)
            continue;
        for (const auto& schedule : {sorted, cooperative}) {
            const auto run = [&] {
                return batch_run(view, boxes, capacity, paging, schedule,
                                 result);
            };
            for (std::uint32_t ordinal = 1;; ++ordinal) {
                launch::refuse_launch(ordinal);
                const auto refused = run();
                const bool pending =
                    launch::refused_launch.load(std::memory_order_relaxed);
                launch::refuse_launch(0);
                if (refused.status != CandidateStatus::DeviceError) {
                    REQUIRE(refused.status == CandidateStatus::Done &&
                            refused.pairs == expected);
                    REQUIRE(pending && ordinal > 1);
                    std::printf("   batch %s paging, result %u: %u launches "
                                "refused in turn\n",
                                paging == CandidateBatchPaging::Planned
                                    ? "planned"
                                    : "continuation",
                                unsigned(result), ordinal - 1);
                    break;
                }
                REQUIRE(cudaGetLastError() == cudaSuccess);
                const auto clean = run();
                REQUIRE(clean.status == CandidateStatus::Done &&
                        clean.pairs == expected);
                REQUIRE(cudaGetLastError() == cudaSuccess);
            }
        }
    }
}

// The oracle's pairs, query by query, after checking each query's sequence
// against the brute-force rows.
template <class Oracle>
Pairs oracle_pairs(const CandidateIndexView& view,
                   const std::vector<CandidateBox>& queries, Oracle oracle,
                   const std::vector<std::vector<std::uint64_t>>& brute,
                   Completeness completeness) {
    Pairs pairs;
    for (std::uint64_t q = 0; q < queries.size(); ++q) {
        const auto rows = oracle(queries[q]).rows;
        complete(rows, brute[q], view.original_rows, completeness);
        for (auto row : rows) pairs.push_back({q, row});
    }
    return pairs;
}

void str_launch_failure_check() {
    current_case = "packed STR: failed and stale-error launches";
    const auto boxes = crosses(3000, 29);
    auto tree = build_str(boxes);
    const auto view = tree->view();
    launch_failure_checks(view, cross_queries[0]);
    const auto& payload = tree->payload();
    batch_launch_failure_checks(
        view, cross_queries,
        oracle_pairs(
            view, cross_queries,
            [&](CandidateBox query) {
                return legacy::str::enumerate(payload, view.generation, query);
            },
            brute_boxes(boxes, cross_queries), Completeness::Exact),
        CandidateBatchResult::Candidates);
    std::printf("%s PASS\n", current_case.c_str());
}

void packed_str_fixtures() {
    const CandidateBox empty{INFINITY, INFINITY, -INFINITY, -INFINITY};
    str_case("empty tree", {}, {{0, 0, 1, 1}, {-1, -1, -1, -1}});
    str_case("only empty rows", {empty, empty, empty}, {{0, 0, 1, 1}});
    str_case("single row", {{1, 1, 1, 1}},
             {{1, 1, 1, 1}, {0, 0, 0.5, 0.5}, {1, 0, 2, 1}});
    std::vector<CandidateBox> one_leaf;
    for (int i = 0; i < 8; ++i)
        one_leaf.push_back({double(i), 0, double(i) + 0.5, 1});
    str_case("single node (8 rows)", one_leaf,
             {{2, 0, 5, 1}, {0.5, 0.5, 0.5, 0.5}, {-9, -9, 9, 9}});
    one_leaf.push_back({3.5, 0.25, 3.5, 0.25});
    str_case("two leaves (9 rows)", one_leaf,
             {{3.5, 0.25, 3.5, 0.25}, {3, 0, 4, 1}, {-9, -9, 9, 9}});

    auto boxes = random_boxes(6000, 50, 6);
    for (std::uint64_t i = 0; i < 400; ++i) {
        boxes.push_back(boxes[i * 7]);  // exact duplicates
        const auto x = snapped(-50, 50);
        const auto y = snapped(-50, 50);
        boxes.push_back({x, y, x, y});  // zero-area
        if (i % 40 == 0) boxes.push_back(empty);
    }
    str_case("random, duplicates, zero-area, empty rows", boxes,
             random_queries(small_run ? 24 : 160, 50, 20));
    // Many shuffled small queries: pages traverse chunks in Morton order.
    str_case("many queries (Morton-ordered chunks)", boxes,
             random_queries(small_run ? 4500 : 12000, 60, 1), 8,
             small_run ? 8 : 64);

    // Heavily skewed: a dense cluster, sparse outliers and a few boxes that
    // span the whole domain.
    std::vector<CandidateBox> skewed;
    for (std::uint64_t i = 0; i < 20000; ++i) {
        const auto x = uniform(0, 1e-6);
        const auto y = uniform(0, 1e-6);
        skewed.push_back({x, y, x + 1e-9, y});
    }
    for (std::uint64_t i = 0; i < 200; ++i) {
        const auto x = uniform(-1e6, 1e6);
        const auto y = uniform(-1e6, 1e6);
        skewed.push_back({x, y, x + 1, y + 1});
    }
    for (int i = 0; i < 5; ++i) skewed.push_back({-2e6, -2e6, 2e6, 2e6});
    str_case("skewed cluster + outliers + giant boxes", skewed,
             {{0, 0, 1e-6, 1e-6},
              {0, 0, 0, 0},
              {5e-7, 5e-7, 5e-7, 5e-7},
              {-1e6, -1e6, 1e6, 1e6},
              {1e5, 1e5, 1e5 + 1, 1e5 + 1},
              {-3e6, 0, -2.5e6, 1}},
             6);

    // More pending tree items than CTA lanes: whole-domain query over a tree
    // whose widest level far exceeds 256 nodes.
    str_case("wide windows (lanes < pending items)",
             random_boxes(small_run ? 20000 : 200000, 1000, 3),
             {{-2000, -2000, 2000, 2000}, {-500, -500, 500, 500},
              {0, -1000, 0, 1000}},
             0);
    str_case("multi-CTA rounds, sparse rows, pages down to 1 row",
             crosses(small_run ? 12000 : 40000, small_run ? 61 : 197),
             cross_queries);
    if (cursor_grid_plan == GridPlan::Default) {
        str_budget_case();
        str_launch_failure_check();
    }
}

void qt_budget_case() {
    current_case = "quadtree: pages the work quantum ends, every grid";
    std::printf("%s ...\n", current_case.c_str());
    std::vector<double> xy;
    for (int i = 0; i < (small_run ? 60000 : 200000); ++i) {
        xy.push_back(uniform(-1, 1));
        xy.push_back(uniform(-1, 1));
    }
    auto tree = build_quadtree(xy, {-1, -1, 1, 1}, {16, 4});
    const auto view = tree->view();
    const auto device = tree->device_view();
    const std::vector<CandidateBox> queries{{-1, -1, 1, 1},
                                            {-1, 0.25, 1, 0.25}};
    const auto brute = brute_points(xy, queries);
    for (std::uint64_t q = 0; q < queries.size(); ++q) {
        const auto& query = queries[q];
        const auto expected = legacy::qt::enumerate_all(
            device, {query.xmin, query.ymin, query.xmax, query.ymax});
        complete(expected.rows, brute[q], view.original_rows,
                 Completeness::Superset);
        // 0 keeps the default quantum.
        for (std::uint64_t quantum : {0, 16, 3000})
            for (auto grid : {GridPlan::Default, GridPlan::OneCta,
                              GridPlan::Alternate, GridPlan::Oversized})
                for (std::uint64_t capacity : {std::uint64_t{1} << 20,
                                               std::uint64_t{4093}}) {
                    qt::testing::set_cursor_work_quantum(quantum);
                    const auto actual =
                        run_cursor(view, query, capacity, grid);
                    qt::testing::set_cursor_work_quantum(0);
                    REQUIRE(actual.rows == expected.rows);
                    REQUIRE(actual.candidate_rows ==
                            expected.candidate_rows);
                    REQUIRE(actual.visited_nodes == expected.visited_nodes);
                    REQUIRE(actual.visited_leaves ==
                            expected.visited_leaves);
                    const auto quantum_used =
                        quantum ? quantum : std::uint64_t{1} << 16;
                    if (capacity > xy.size() / 2 &&
                        expected.visited_nodes + expected.rows.size() >
                            quantum_used)
                        REQUIRE(actual.budget_pages != 0);
                    if (quantum == 16) REQUIRE(actual.progress != 0);
                }
    }
    std::printf("%s PASS\n", current_case.c_str());
}

void qt_launch_failure_check() {
    current_case = "quadtree: failed and stale-error launches";
    std::vector<double> xy;
    for (int i = 0; i < 3000; ++i) {
        xy.push_back(uniform(-1, 1));
        xy.push_back(uniform(-1, 1));
    }
    auto tree = build_quadtree(xy, {-1, -1, 1, 1}, {16, 4});
    launch_failure_checks(tree->view(), {-1, -1, 1, 1});
    const std::vector<CandidateBox> queries{
        {-1, -1, 1, 1}, {-0.5, -0.5, 0.25, 0.75}, {0, -1, 0, 1}, {2, 2, 3, 3}};
    const auto device = tree->device_view();
    const auto brute = brute_points(xy, queries);
    const auto expected = oracle_pairs(
        tree->view(), queries,
        [&](CandidateBox query) {
            return legacy::qt::enumerate_all(
                device, {query.xmin, query.ymin, query.xmax, query.ymax});
        },
        brute, Completeness::Superset);
    batch_launch_failure_checks(tree->view(), queries, expected,
                                CandidateBatchResult::Candidates);
    build_directory(*tree, xy, 0);
    batch_launch_failure_checks(tree->directory_view(), queries, expected,
                                CandidateBatchResult::Candidates);
    Pairs exact;
    for (const auto& [q, row] : expected)
        if (point_in_box(xy, row, queries[q])) exact.push_back({q, row});
    batch_launch_failure_checks(tree->directory_view(), queries, exact,
                                CandidateBatchResult::ExactPoints);
    std::printf("%s PASS\n", current_case.c_str());
}

// A lattice with one point per leaf: lines along cell boundaries meet
// hundreds of cells per level but publish few rows, so windows span several
// CTAs while pages of one or two rows cut rounds between CTAs.
std::vector<double> lattice(int side) {
    std::vector<double> xy;
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j) {
            xy.push_back((i + 0.5) / side);
            xy.push_back((j + 0.5) / side);
        }
    return xy;
}

// Missing multi-CTA cooperative coverage must report skip; sanitizer exit
// status belongs to its runner.
bool grid_rounds_unchecked = false;

// Requires that the quadtree cursor ran `rounds` > 0 rounds across more
// than one CTA, unless the plan forces one CTA per page or the device cannot
// launch such a grid.
void require_grid_rounds(std::uint64_t rounds) {
    if (cursor_grid_plan == GridPlan::OneCta) return;
    int device = 0;
    int cooperative = 0;
    int processors = 0;
    CUDA(cudaGetDevice(&device));
    CUDA(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch,
                                device));
    CUDA(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount,
                                device));
    if (!cooperative || processors < 2) {
        grid_rounds_unchecked = !sanitize_run;
        return;
    }
    REQUIRE(rounds > 0);
}

// contracts/quadtree-candidate-index.md: a frontier wider than one CTA must preserve the sequential cursor's completed row sequence and cumulative counters.
void qt_grid_round_case(const char* name, int side,
                        const std::vector<CandidateBox>& queries,
                        std::initializer_list<std::uint64_t> capacities) {
    current_case = std::string("quadtree: ") + name;
    std::printf("%s ...\n", current_case.c_str());
    const auto xy = lattice(side);
    auto tree = build_quadtree(xy, {0, 0, 1, 1}, {16, 1});
    const auto view = tree->view();
    const auto brute = brute_points(xy, queries);
    std::uint64_t rounds = 0;
    for (std::size_t q = 0; q < queries.size(); ++q) {
        const auto& query = queries[q];
        const auto expected = legacy::qt::enumerate_all(
            tree->device_view(),
            {query.xmin, query.ymin, query.xmax, query.ymax});
        complete(expected.rows, brute[q], view.original_rows,
                 Completeness::Superset);
        const auto check = [&](const Sequence& actual) {
            REQUIRE(actual.rows == expected.rows);
            REQUIRE(actual.candidate_rows == expected.candidate_rows);
            REQUIRE(actual.visited_nodes == expected.visited_nodes);
            REQUIRE(actual.visited_leaves == expected.visited_leaves);
            rounds += actual.grid_rounds;
        };
        for (const auto capacity : capacities)
            check(run_cursor(view, query, capacity, cursor_grid_plan));
        qt::testing::set_cursor_work_quantum(16);
        const auto budgeted =
            run_cursor(view, query, std::uint64_t{1} << 20, cursor_grid_plan);
        qt::testing::set_cursor_work_quantum(0);
        REQUIRE(budgeted.progress != 0);
        check(budgeted);
    }
    require_grid_rounds(rounds);
    std::printf("%s PASS\n", current_case.c_str());
}

// Nine full levels of internal cells: the walk holds more pending cells than
// the cursor stack, so windows shrink to the room left, down to one cell.
void qt_stack_bound_case() {
    current_case = "quadtree: windows bounded by the stack";
    std::printf("%s ...\n", current_case.c_str());
    const auto xy = lattice(512);
    auto tree = build_quadtree(xy, {0, 0, 1, 1}, {16, 1});
    const auto view = tree->view();
    const CandidateBox query{0, 0, 1, 1};
    const auto expected = legacy::qt::enumerate_all(
        tree->device_view(), {query.xmin, query.ymin, query.xmax, query.ymax});
    complete(expected.rows, brute_points(xy, {query})[0], view.original_rows,
             Completeness::Superset);
    for (std::uint64_t capacity :
         {std::uint64_t{1} << 20, std::uint64_t{4093}}) {
        const auto actual =
            run_cursor(view, query, capacity, cursor_grid_plan);
        REQUIRE(actual.rows == expected.rows);
        REQUIRE(actual.candidate_rows == expected.candidate_rows);
        REQUIRE(actual.visited_nodes == expected.visited_nodes);
        REQUIRE(actual.visited_leaves == expected.visited_leaves);
        require_grid_rounds(actual.grid_rounds);
    }
    std::printf("%s PASS\n", current_case.c_str());
}

void quadtree_fixtures() {
    const qt::Bounds unit{0, 0, 1, 1};
    quadtree_case("empty tree", {}, unit, {8, 4}, {{0, 0, 1, 1}});
    quadtree_case("single point", {0.5, 0.5}, unit, {8, 4},
                  {{0.5, 0.5, 0.5, 0.5}, {0, 0, 0.25, 0.25}, {0, 0, 1, 1}});
    std::vector<double> small;
    for (int i = 0; i < 6; ++i) {
        small.push_back(i / 8.0);
        small.push_back(1 - i / 8.0);
    }
    quadtree_case("single node (capacity >= rows)", small, unit, {8, 64},
                  {{0, 0, 1, 1}, {0.1, 0.1, 0.2, 0.9}});
    quadtree_case("max depth zero", small, unit, {0, 1},
                  {{0, 0, 1, 1}, {0.4, 0.4, 0.4, 0.4}});

    // Points exactly on cell boundaries at several levels, duplicates, and
    // zero-area queries through those boundaries.
    std::vector<double> boundary;
    for (int i = 0; i <= 16; ++i)
        for (int j = 0; j <= 16; ++j) {
            boundary.push_back(-8 + i);
            boundary.push_back(-8 + j);
            if ((i + j) % 5 == 0) {
                boundary.push_back(-8 + i);
                boundary.push_back(-8 + j);
            }
        }
    quadtree_case("cell-boundary points and duplicates", boundary,
                  {-8, -8, 8, 8}, {10, 2},
                  {{0, 0, 0, 0},
                   {-8, -8, -8, -8},
                   {8, 8, 8, 8},
                   {0, -8, 0, 8},
                   {-4, -4, 4, 4},
                   {-1, -1, 0, 0},
                   {-20, -20, 20, 20},
                   {-20, -20, -9, -9}});

    std::vector<double> duplicates;
    for (int i = 0; i < 700; ++i) {
        duplicates.push_back(2);
        duplicates.push_back(3);
    }
    quadtree_case("max-depth duplicates", duplicates, {2, 3, 2, 3}, {31, 2},
                  {{2, 3, 2, 3}, {1, 1, 4, 4}}, 2);

    std::vector<double> uniform_points;
    for (int i = 0; i < 30000; ++i) {
        uniform_points.push_back(snapped(-100, 100));
        uniform_points.push_back(snapped(-100, 100));
    }
    std::vector<CandidateBox> queries;
    for (const auto& box : random_queries(small_run ? 24 : 160, 100, 25))
        queries.push_back(box);
    quadtree_case("random points", uniform_points, {-100, -100, 100, 100},
                  {16, 8}, queries);
    quadtree_case("many queries (Morton-ordered chunks)", uniform_points,
                  {-100, -100, 100, 100}, {16, 8},
                  random_queries(small_run ? 4500 : 12000, 120, 1), 8,
                  small_run ? 8 : 64);

    std::vector<double> skewed;
    for (int i = 0; i < 20000; ++i) {
        skewed.push_back(uniform(0, 1e-3));
        skewed.push_back(uniform(0, 1e-3));
    }
    for (int i = 0; i < 300; ++i) {
        skewed.push_back(uniform(-1e3, 1e3));
        skewed.push_back(uniform(-1e3, 1e3));
    }
    quadtree_case("skewed cluster + outliers", skewed, {-1e3, -1e3, 1e3, 1e3},
                  {24, 4},
                  {{0, 0, 1e-3, 1e-3},
                   {5e-4, 5e-4, 5e-4, 5e-4},
                   {-1e3, -1e3, 1e3, 1e3},
                   {-500, -500, -1, -1},
                   {0, 0, 0, 0}},
                  3);

    std::vector<double> wide;
    for (int i = 0; i < (small_run ? 20000 : 200000); ++i) {
        wide.push_back(uniform(-1, 1));
        wide.push_back(uniform(-1, 1));
    }
    quadtree_case("wide windows (lanes < pending items)", wide,
                  {-1, -1, 1, 1}, {16, 4},
                  {{-1, -1, 1, 1}, {-0.5, -0.5, 0.5, 0.5}, {0, -1, 0, 1}}, 0);
    quadtree_case("multi-CTA rounds, sparse rows, pages down to 1 row",
                  lattice(small_run ? 128 : 256), {0, 0, 1, 1}, {16, 1},
                  {{0, 0.5, 1, 0.5},
                   {0.5, 0, 0.5, 1},
                   {0.25, 0, 0.25, 0.75},
                   {0, 0, 1, 1}},
                  3);
    qt_grid_round_case("multi-CTA rounds counted", small_run ? 128 : 256,
                       {{0, 0.5, 1, 0.5}, {0, 0, 1, 1}, {0.2, 0.2, 0.8, 0.8}},
                       {std::uint64_t{1} << 20});
    qt_stack_bound_case();
    if (cursor_grid_plan == GridPlan::Default) {
        qt_budget_case();
        qt_launch_failure_check();
    }
}



// Quadtree chains down to depth 31: each level holds three single-point
// siblings and continues into its lower-left quadrant; each chain ends in
// a max-depth leaf of `tail` duplicate points (`heavy_tail` for chain 37).
std::vector<double> deep_chains(int chains_side, int tail, int heavy_tail) {
    std::vector<double> xy;
    const int max_depth = 31;
    int start_depth = 0;
    while ((1 << start_depth) < chains_side) ++start_depth;
    int chain = 0;
    for (int cx = 0; cx < chains_side; ++cx)
        for (int cy = 0; cy < chains_side; ++cy, ++chain) {
            double side = 1.0 / chains_side;
            const double x0 = cx * side;
            const double y0 = cy * side;
            for (int level = start_depth; level < max_depth; ++level) {
                const double half = side / 2;
                for (int q = 1; q < 4; ++q) {
                    xy.push_back(x0 + (q & 1) * half + half / 2);
                    xy.push_back(y0 + (q >> 1) * half + half / 2);
                }
                side = half;
            }
            const int n = chain == 37 ? heavy_tail : tail;
            for (int i = 0; i < n; ++i) {
                xy.push_back(x0 + side / 2);
                xy.push_back(y0 + side / 2);
            }
        }
    return xy;
}

// Queries over the line of points x = 0..n-1 (y = 0): [s, s + k - 1] holds
// exactly k points. Many empty queries grow pages past the Morton
// threshold; sparse 1..3-point queries straddle small pages.
std::vector<CandidateBox> exact_count_queries(std::uint64_t n,
                                              std::uint64_t tail) {
    std::vector<CandidateBox> queries;
    std::mt19937_64 random(7);
    auto span = [&](std::uint64_t first, std::uint64_t k) {
        if (!k) return CandidateBox{-10.0, 5, -5, 6};
        return CandidateBox{double(first), -1, double(first + k - 1), 1};
    };
    for (std::uint64_t k : {7, 0, 7, 14, 6, 1, 0, 8, 0, 0, 7, 21, 13})
        queries.push_back(span(random() % (n - 64), k));
    for (std::uint64_t i = 0; i < tail; ++i) {
        const auto k = (i % 97 == 0) ? 1 + (i % 3) : 0;
        queries.push_back(span(random() % (n - 64), k));
    }
    queries.push_back(span(0, n));  // every row
    for (std::uint64_t i = 0; i < tail / 2; ++i)
        queries.push_back(span(random() % (n - 64), (i % 501 == 0) ? 7 : 0));
    return queries;
}

void adversarial_fixtures() {
    const std::uint64_t n = 3000;
    const auto boundary_queries = exact_count_queries(n, small_run ? 300 : 9000);
    capacity_override = {1, 2, 3, 6, 7, 8, 14, 3000, 3001, 1 << 22};
    if (small_run) capacity_override = {1, 7, 3001, 1 << 22};
    {
        std::vector<CandidateBox> boxes;
        for (std::uint64_t i = 0; i < n; ++i)
            boxes.push_back({double(i), 0, double(i), 0});
        str_case("exact-count batch boundaries", boxes, boundary_queries, 0,
                 16);
    }
    {
        std::vector<double> xy;
        for (std::uint64_t i = 0; i < n; ++i) {
            xy.push_back(double(i));
            xy.push_back(0);
        }
        quadtree_case("exact-count batch boundaries", xy,
                      {0, -1, double(n), 1}, {20, 4}, boundary_queries, 0,
                      16);
    }
    // More queries than one plan covers: the second plan runs in two ranges.
    capacity_override = {1 << 22};
    {
        const std::uint64_t rows = 300;
        const auto count = candidate_batch_plan_limit * 3 / 2 + 3;
        std::vector<CandidateBox> boxes;
        std::vector<double> xy;
        for (std::uint64_t i = 0; i < rows; ++i) {
            boxes.push_back({double(i), 0, double(i), 0});
            xy.insert(xy.end(), {double(i), 0});
        }
        std::vector<CandidateBox> queries;
        for (std::uint64_t q = 0; q < count; ++q) {
            const double x = double(q * 7919 % (rows + 20)) - 10;
            queries.push_back({x, -1, x + double(q % 3), 1});
        }
        str_case("queries past one plan", boxes, queries, 0, 4);
        quadtree_case("queries past one plan", xy, {0, -1, double(rows), 1},
                      {20, 4}, queries, 0, 4);
    }
    capacity_override.clear();

    const auto chains = deep_chains(small_run ? 4 : 16, small_run ? 2 : 3,
                                    small_run ? 70 : 5000);
    std::vector<CandidateBox> chain_queries{
        {0, 0, 1, 1},                                      // every chain
        {0, 0, 0.5, 0.5},                                  // a quarter
        {0.0625 * 5, 0.0625 * 5, 0.0625 * 6, 0.0625 * 6},  // one chain cell
        {0.3, 0.3, 0.3, 0.3},                              // zero area
        {0, 0, 1e-9, 1e-9},                                // deepest corner
        {0.5, 0, 0.5, 1},                                  // line on a boundary
        {0.125, 0.3125, 0.1875, 0.375},                    // heavy chain 37
        {0.9, 0.9, 0.95, 0.95},
        {2, 2, 3, 3},                                      // outside the root
    };
    quadtree_case("deep skewed chains, depth 31, leaf 1", chains, {0, 0, 1, 1},
                  {31, 1}, chain_queries, 9);

    std::vector<double> grid;
    const int side = small_run ? 64 : 256;
    for (int i = 0; i < side; ++i)
        for (int j = 0; j < side; ++j) {
            grid.push_back((i + 0.5) / side);
            grid.push_back((j + 0.5) / side);
        }
    quadtree_case("full grid, leaf 1, depth 8", grid, {0, 0, 1, 1}, {8, 1},
                  {{0, 0, 1, 1}, {0.25, 0.25, 0.75, 0.75}}, 0);

    // 8^5 * 8 + 1 rows on a diagonal: a single-row last leaf on a skinny
    // right spine; wedge queries overlap many nodes but few rows.
    const std::uint64_t spine = small_run ? 4097 : 262145;
    std::vector<CandidateBox> diagonal;
    for (std::uint64_t i = 0; i < spine; ++i)
        diagonal.push_back({double(i), double(i), double(i), double(i)});
    std::vector<CandidateBox> wedges{
        {-1, -1, 1e7, 1e7},                                   // everything
        {double(spine - 1), double(spine - 1), 1e7, 1e7},     // spine leaf
        {1000, -1e7, 1e7, 1000.5},                            // one row
        {5, 0, 1e7, 4.5},                                     // no rows
        {0, 100, 50, 1e7},                                    // no rows
    };
    for (std::uint64_t k = 0; k < (small_run ? 20 : 200); ++k) {
        const double a = double((k * 7919) % spine);
        wedges.push_back({a, a - 5000, a + 5000, a + 3});
    }
    str_case("diagonal, skinny spine, node-only overlaps", diagonal, wedges,
             5, 30);

    // Roots whose bisection midpoints go subnormal, and huge roots at depth
    // 31: batch quantization (integer-assisted) must match make_cursor.
    for (const double scale : {4e-308, 1e300}) {
        std::vector<double> xy;
        for (int i = 0; i < (small_run ? 300 : 3000); ++i) {
            xy.push_back(uniform(-1, 1) * scale);
            xy.push_back(uniform(-1, 1) * scale);
        }
        std::vector<CandidateBox> queries;
        for (int i = 0; i < (small_run ? 40 : 400); ++i) {
            const double x = uniform(-1.2, 1) * scale;
            const double y = uniform(-1.2, 1) * scale;
            const double w = uniform(0, 0.3) * scale;
            queries.push_back({x, y, x + w, y + w});
        }
        queries.push_back({-0.0, -0.0, 0.0, 0.0});
        queries.push_back({-scale, 0.0, scale, 0.0});
        quadtree_case(scale < 1 ? "subnormal midpoints, depth 31"
                                : "huge root, depth 31",
                      xy, {-scale, -scale, scale, scale}, {31, 4}, queries,
                      4, 16);
    }
}

constexpr int kChainShares = 8;
constexpr int kSanitizeParts = 5 + kChainShares;

void sanitize_fixtures(int part) {
    capacity_override = {3, 1 << 20};
    if (part < 3) {
        std::vector<CandidateBox> line;
        for (std::uint64_t i = 0; i < 700; ++i)
            line.push_back({double(i), 0, double(i), 0});
        std::vector<CandidateBox> queries{
            {-1, -1, 1e4, 1}, {3, -1, 9, 1}, {-10, 5, -5, 6}, {100, -1, 107, 1}};
        for (int i = 0; i < 37; ++i)  // not a multiple of the tiles per warp
            queries.push_back(
                {double(i * 13), -1, double(i * 13 + (i % 4)), 1});
        if (part == 0) str_case("sanitize: line", line, queries, 2, 0);
        if (part == 1)
            str_case("sanitize: random boxes, 4 levels",
                     random_boxes(5000, 40, 3), random_queries(40, 40, 2), 2, 0);
        if (part == 2)
            str_case("sanitize: multi-CTA single-query rounds", crosses(3000, 29),
                     cross_queries);
    } else {
        const auto chains = deep_chains(4, 2, 300);  // one heavy chain tail
        std::vector<CandidateBox> queries{
            {0, 0, 1, 1}, {0, 0, 0.25, 0.25}, {0.3, 0.3, 0.3, 0.3},
            {2, 2, 3, 3}, {0.5, 0, 0.5, 1}};
        for (int i = 0; i < 37; ++i)
            queries.push_back({i / 40.0, 0, i / 40.0 + 0.02, 1});
        if (part >= 3 && part < 3 + kChainShares) {
            std::vector<CandidateBox> share;
            for (std::size_t i = part - 3; i < queries.size(); i += kChainShares)
                share.push_back(queries[i]);
            quadtree_case("sanitize: deep chains, depth 31", chains, {0, 0, 1, 1},
                          {31, 1}, share, 2, 0);
        }
        std::vector<double> grid;
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j) {
                grid.push_back((i + 0.5) / 64);
                grid.push_back((j + 0.5) / 64);
            }
        if (part == 3 + kChainShares)
            quadtree_case("sanitize: grid, many blocks per query", grid,
                          {0, 0, 1, 1}, {8, 2},
                          {{0.01, 0.02, 0.97, 0.99}, {0.3, 0.3, 0.7, 0.35},
                           {0, 0, 1, 1}},
                          1, 0);
        if (part == 4 + kChainShares)
            qt_grid_round_case("sanitize: multi-CTA single-query rounds", 128,
                               {{0.3, 0.3, 0.7, 0.7}}, {7, std::uint64_t{1} << 20});
    }
    capacity_override.clear();
}

// --------------------------------------------- fail-closed contracts

// Every published pair of one batch cursor, without continuation checks.
Pairs collect_batch(const CandidateIndexView& view,
                    const Device<CandidateBox>& boxes,
                    CandidateBatchQueries request, std::uint64_t capacity) {
    const auto required = batch_requirements(view, boxes.count);
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> query_out(capacity);
    Device<std::uint64_t> row_out(capacity);
    request.boxes = boxes.data;
    request.count = boxes.count;
    CandidateBatchCursor cursor{};
    REQUIRE(create_candidate_batch_cursor(
                view, view.owner, view.generation, request, storage.data,
                storage.count, nullptr, &cursor) == CandidateStatus::Success);
    Pairs pairs;
    for (;;) {
        std::uint64_t count = 0;
        const auto status = candidate_batch_cursor_next(
            &cursor, query_out.data, row_out.data, capacity, &count, nullptr);
        REQUIRE(status == CandidateStatus::Success ||
                status == CandidateStatus::Done ||
                status == CandidateStatus::Progress);
        const auto q = query_out.download(count);
        const auto r = row_out.download(count);
        for (std::uint64_t k = 0; k < count; ++k) pairs.push_back({q[k], r[k]});
        if (status == CandidateStatus::Done) break;
    }
    destroy_candidate_batch_cursor(&cursor, nullptr);
    return pairs;
}

void corrupted_resume(const CandidateIndexView& view,
                      const Device<CandidateBox>& boxes,
                      CandidateBatchResult result, CandidateBatchWalk walk,
                      const Pairs& reference, int fill) {
    const std::uint64_t capacity = 4;
    const auto required = batch_requirements(view, boxes.count);
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> query_out(capacity);
    Device<std::uint64_t> row_out(capacity);
    CandidateBatchQueries request{boxes.data, boxes.count};
    request.result = result;
    request.schedule.walk = walk;
    CandidateBatchCursor cursor{};
    REQUIRE(create_candidate_batch_cursor(
                view, view.owner, view.generation, request, storage.data,
                storage.count, nullptr, &cursor) == CandidateStatus::Success);
    std::uint64_t count = 0;
    REQUIRE(candidate_batch_cursor_next(&cursor, query_out.data,
                                        row_out.data, capacity, &count,
                                        nullptr) == CandidateStatus::Success);
    REQUIRE(count == capacity && cursor.continuation.skip != 0);
    const auto control = batch::align_up(sizeof(batch::Control));
    CUDA(cudaMemset(storage.data + control, fill, required.bytes - control));
    for (int attempt = 0; attempt < 2; ++attempt) {  // then terminal
        count = UINT64_MAX;
        REQUIRE(candidate_batch_cursor_next(&cursor, query_out.data,
                                            row_out.data, capacity, &count,
                                            nullptr) ==
                CandidateStatus::BadQuery);
        REQUIRE(count == 0);
        REQUIRE(cursor.state == CandidateCursorState::Terminal);
    }
    destroy_candidate_batch_cursor(&cursor, nullptr);
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaGetLastError());
    REQUIRE(collect_batch(view, boxes, request, capacity) == reference);
}

// A planned page whose walk yields fewer (`delta` > 0) or more (`delta` < 0)
// candidates than its plan counted for a query sets the fault word: the
// first query's planned count is changed on the device after the plan.
void corrupted_plan(const CandidateIndexView& view,
                    const Device<CandidateBox>& boxes, CandidateBatchWalk walk,
                    std::int64_t delta) {
    const std::uint64_t capacity = 1 << 20;
    const auto required = batch_requirements(
        view, boxes.count, CandidateBatchPaging::Planned);
    Device<std::uint8_t> storage(required.bytes);
    Device<std::uint64_t> query_out(capacity), row_out(capacity);
    Device<std::uint32_t> fault(1);
    fault.upload(std::vector<std::uint32_t>{0});
    CandidateBatchQueries request{boxes.data, boxes.count};
    request.paging = CandidateBatchPaging::Planned;
    request.schedule.walk = walk;
    CandidateBatchCursor cursor{};
    REQUIRE(create_candidate_batch_cursor(
                view, view.owner, view.generation, request, storage.data,
                storage.count, nullptr, &cursor) == CandidateStatus::Success);
    std::uint64_t pages = 0;
    REQUIRE(candidate_batch_cursor_plan(&cursor, 0, boxes.count, capacity,
                                        &pages, nullptr) ==
                CandidateStatus::Success &&
            pages == 1);
    auto* counts = reinterpret_cast<std::uint64_t*>(
        storage.data + batch::align_up(sizeof(batch::Control)));
    std::uint64_t planned = 0;
    CUDA(cudaMemcpy(&planned, counts, sizeof(planned),
                    cudaMemcpyDeviceToHost));
    REQUIRE(planned > 1);
    planned += delta;
    CUDA(cudaMemcpy(counts, &planned, sizeof(planned),
                    cudaMemcpyHostToDevice));
    std::uint64_t count = 0;
    REQUIRE(candidate_batch_cursor_page(&cursor, query_out.data, row_out.data,
                                        &count, fault.data, nullptr) ==
            CandidateStatus::Done);
    REQUIRE(fault.download(1)[0] == 1);
    destroy_candidate_batch_cursor(&cursor, nullptr);
}

void resume_corruption_checks(int repeats) {
    current_case = "fail closed: corrupted resume records";
    std::printf("%s x%d ...\n", current_case.c_str(), repeats);
    std::vector<CandidateBox> line;
    for (std::uint64_t i = 0; i < 1000; ++i)
        line.push_back({double(i), 0, double(i), 0});
    auto str = build_str(line);
    std::vector<double> xy;
    for (int i = 0; i < 1000; ++i) {
        xy.push_back(i / 1000.0);
        xy.push_back(0.5);
    }
    auto tree = build_quadtree(xy, {0, 0, 1, 1}, {16, 4});
    build_directory(*tree, xy, 0);
    struct Case {
        CandidateIndexView view;
        CandidateBatchResult result;
    };
    const std::vector<Case> cases{
        {str->view(), CandidateBatchResult::Candidates},
        {tree->view(), CandidateBatchResult::Candidates},
        {tree->directory_view(), CandidateBatchResult::Candidates},
        {tree->directory_view(), CandidateBatchResult::ExactPoints},
        {tree->directory_view(), CandidateBatchResult::CellSuperset}};
    Device<CandidateBox> str_boxes(2);
    str_boxes.upload({{0, -1, 999, 1}, {5, -1, 50, 1}});
    Device<CandidateBox> qt_boxes(2);
    qt_boxes.upload({{0, 0, 1, 1}, {0.2, 0.2, 0.4, 0.6}});
    std::vector<Pairs> references;
    for (const auto& c : cases) {
        const auto& boxes =
            c.view.kind == CandidateIndexKind::PackedStr ? str_boxes
                                                         : qt_boxes;
        CandidateBatchQueries request{};
        request.result = c.result;
        references.push_back(collect_batch(c.view, boxes, request, 1 << 20));
        REQUIRE(references.back().size() > 4);
    }
    for (int repeat = 0; repeat < repeats; ++repeat)
        for (std::size_t k = 0; k < cases.size(); ++k)
            for (auto walk : {CandidateBatchWalk::Thread,
                              CandidateBatchWalk::Cooperative})
                for (int fill : {0xa5, 0x00})
                    corrupted_resume(cases[k].view,
                                     cases[k].view.kind ==
                                             CandidateIndexKind::PackedStr
                                         ? str_boxes
                                         : qt_boxes,
                                     cases[k].result, walk, references[k],
                                     fill);
    for (std::size_t k = 0; k < 3; ++k)
        for (auto walk : {CandidateBatchWalk::Thread,
                          CandidateBatchWalk::Cooperative})
            for (std::int64_t delta : {1, -1})
                corrupted_plan(cases[k].view, k ? qt_boxes : str_boxes, walk,
                               delta);
    std::printf("%s PASS\n", current_case.c_str());
}

void directory_guard_checks() {
    current_case = "fail closed: directory inputs";
    std::printf("%s ...\n", current_case.c_str());
    const auto context = primitive_context();
    // 1500 active rows, then 500 inactive (CUGEO_GEOMETRY_CUDA_EMPTY) rows.
    const std::uint64_t n = 2000;
    const std::uint64_t active = 1500;
    std::vector<double> xy;
    for (std::uint64_t i = 0; i < n + 1; ++i) {
        xy.push_back(uniform(-10, 10));
        xy.push_back(uniform(-10, 10));
    }
    std::vector<std::uint8_t> states(n, CUGEO_GEOMETRY_CUDA_NONEMPTY);
    for (std::uint64_t i = active; i < n; ++i) states[i] = CUGEO_GEOMETRY_CUDA_EMPTY;
    Device<double> coordinates(xy.size());
    coordinates.upload(xy);
    Device<std::uint8_t> device_states(n);
    device_states.upload(states);
    qt::BuildInput input{coordinates.data, device_states.data, n, 2,
                         {-10, -10, 10, 10}, {16, 8}, nullptr};
    qt::BuildRequirements requirements{};
    REQUIRE(qt::build_requirements(context, input, &requirements) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    Device<std::uint64_t> codes[2]{Device<std::uint64_t>(n),
                                   Device<std::uint64_t>(n)};
    Device<std::uint64_t> rows[2]{Device<std::uint64_t>(n),
                                  Device<std::uint64_t>(n)};
    Device<std::uint8_t> scratch(requirements.scratch_bytes);
    Device<std::uint32_t> build_error(1);
    Device<std::uint64_t> active_rows(1);
    qt::BuildStorage storage{{codes[0].data, codes[1].data},
                             {rows[0].data, rows[1].data},
                             requirements.item_bytes, scratch.data,
                             scratch.count, build_error.data,
                             active_rows.data};
    qt::BuildResult result{};
    REQUIRE(qt::build_async(context, input, storage, &result) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    CUDA(cudaDeviceSynchronize());
    REQUIRE(build_error.download(1)[0] == 0);
    REQUIRE(active_rows.download(1)[0] == active);
    auto payload = result.payload;
    payload.retained_bytes = 2 * requirements.item_bytes;
    payload.build_peak_bytes =
        4 * requirements.item_bytes + requirements.scratch_bytes;

    std::vector<Device<std::uint8_t>> directories;  // outlive every view
    const auto build = [&](std::uint64_t rows_in, const double* points,
                           std::uint32_t* error_word, qt::Directory* out) {
        qt::DirectoryRequirements needs{};
        REQUIRE(qt::directory_requirements(payload, rows_in, 0, &needs) ==
                CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
        directories.emplace_back(needs.bytes);
        auto& bytes = directories.back();
        Device<std::uint32_t> error(1);
        const int status = qt::build_directory_async(
            context, payload, rows_in, points, 2, needs, bytes.data,
            bytes.count, error.data, out);
        CUDA(cudaDeviceSynchronize());
        *error_word = status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK ? error.download(1)[0]
                                                   : UINT32_MAX;
        return status;
    };
    qt::Directory directory{};
    std::uint32_t error = 0;
    REQUIRE(build(active, coordinates.data, &error, &directory) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(error == qt::directory_error_none);
    REQUIRE(directory.active_rows == active);
    // Coordinates of a different array (every row reads its neighbour's).
    REQUIRE(build(active, coordinates.data + 2, &error, &directory) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(error == qt::directory_error_coordinates);
    // More active rows than the tree: inactive rows carry the limit code.
    REQUIRE(build(active + 1, coordinates.data, &error, &directory) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(error == qt::directory_error_coordinates);
    // More than the tree's original rows is rejected outright.
    REQUIRE(build(n + 1, coordinates.data, &error, &directory) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);
    // Fewer active rows builds cleanly, but a view over the tree's active
    // rows then rejects the directory (BadView).
    REQUIRE(build(active - 1, coordinates.data, &error, &directory) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    REQUIRE(error == qt::directory_error_none);
    {
        QtOwner owner;
        owner.original_rows = n;
        owner.payload = payload;
        owner.payload.directory = directory;
        owner.payload.owner = {&owner, qt_retain, qt_release, qt_validate};
        const auto view = qt::make_candidate_view(&owner.payload,
                                                  {9, 8, 7, 6}, 3, n, active);
        Device<CandidateBox> boxes(1);
        boxes.upload({CandidateBox{-1, -1, 1, 1}});
        Device<std::uint8_t> cursor_storage(1 << 20);
        CandidateBatchCursor cursor{};
        REQUIRE(create_candidate_batch_cursor(
                    view, view.owner, view.generation, {boxes.data, 1},
                    cursor_storage.data, cursor_storage.count, nullptr,
                    &cursor) == CandidateStatus::BadView);
    }
    // Levels: explicit levels must lie in [1, min(max_depth, 11)].
    qt::DirectoryRequirements needs{};
    REQUIRE(qt::directory_requirements(payload, active, 16, &needs) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);  // above directory_max_level
    REQUIRE(qt::directory_requirements(payload, active, 11, &needs) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK);
    auto shallow = payload;
    shallow.max_depth = 3;
    REQUIRE(qt::directory_requirements(shallow, active, 4, &needs) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);  // above max_depth: no silent clamp
    REQUIRE(qt::directory_requirements(shallow, active, 3, &needs) ==
                CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK &&
            needs.level == 3);
    REQUIRE(qt::directory_requirements(shallow, active, 0, &needs) ==
                CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK &&
            needs.level == 3);  // automatic: clamped to max_depth
    auto flat = payload;
    flat.max_depth = 0;
    REQUIRE(qt::directory_requirements(flat, active, 0, &needs) ==
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID);  // level 0 is the absent sentinel
    std::printf("%s PASS\n", current_case.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int corrupt_repeats = 0;
    bool launch_failures = false;
    std::string fixtures;
    std::vector<bool> sanitize_parts;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--small") small_run = true;
        else if (std::string(argv[i]) == "--launch-failures")
            launch_failures = true;
        else if (std::string(argv[i]) == "--sanitize") sanitize_run = true;
        else if (std::string(argv[i]) == "--sanitize-parts" && i + 1 < argc) {
            sanitize_run = true;
            sanitize_parts.assign(kSanitizeParts + 1, false);
            std::string list = argv[++i];
            for (std::size_t at = 0; at <= list.size();) {
                const auto end = std::min(list.find(',', at), list.size());
                const int part = std::atoi(list.substr(at, end - at).c_str());
                if (end == at || part < 0 || part > kSanitizeParts) {
                    std::fprintf(stderr, "bad --sanitize-parts %s\n", list.c_str());
                    return 2;
                }
                sanitize_parts[part] = true;
                at = end + 1;
            }
        }
        else if (std::string(argv[i]) == "--corrupt" && i + 1 < argc)
            corrupt_repeats = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--fixtures" && i + 1 < argc)
            fixtures = argv[++i];
        else if (std::string(argv[i]) == "--cursor-grid" && i + 1 < argc &&
                 (std::string(argv[i + 1]) == "one" ||
                  std::string(argv[i + 1]) == "alternate"))
            cursor_grid_plan = std::string(argv[++i]) == "one"
                                   ? GridPlan::OneCta
                                   : GridPlan::Alternate;
        else {
            std::fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    if (launch_failures) {
        str_launch_failure_check();
        qt_launch_failure_check();
    } else if (!fixtures.empty()) {
        if (fixtures == "packed_str") packed_str_fixtures();
        else if (fixtures == "quadtree") quadtree_fixtures();
        else if (fixtures == "adversarial") adversarial_fixtures();
        else {
            std::fprintf(stderr, "unknown fixtures %s\n", fixtures.c_str());
            return 2;
        }
    } else if (corrupt_repeats) {
        resume_corruption_checks(corrupt_repeats);
        directory_guard_checks();
    } else if (sanitize_run) {
        for (int part = 0; part < kSanitizeParts; ++part)
            if (sanitize_parts.empty() || sanitize_parts[part])
                sanitize_fixtures(part);
        if (sanitize_parts.empty() || sanitize_parts[kSanitizeParts]) {
            resume_corruption_checks(1);
            directory_guard_checks();
        }
    } else {
        packed_str_fixtures();
        quadtree_fixtures();
        adversarial_fixtures();
        resume_corruption_checks(3);
        directory_guard_checks();
    }
    std::printf(
        "index traversal differential: %llu checks, %llu pages, %llu "
        "queries, %llu candidates (max %llu per query) identical to the "
        "single-thread oracle\n",
        static_cast<unsigned long long>(checks),
        static_cast<unsigned long long>(pages_requested),
        static_cast<unsigned long long>(totals.queries),
        static_cast<unsigned long long>(totals.candidates),
        static_cast<unsigned long long>(totals.max_candidates));
    if (grid_rounds_unchecked) {
        std::printf(
            "SKIP: the device cannot launch a cooperative grid of two or more "
            "CTAs; the quadtree cursor's grid rounds are unchecked\n");
        return 77;
    }
    return 0;
}
