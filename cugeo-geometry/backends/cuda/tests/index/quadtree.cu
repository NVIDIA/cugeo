// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../../src/index/cursor_grid.cuh"
#include "../../src/index/kernel_launch.cuh"
#include "../../src/index/quadtree.cuh"
#include "../../src/index/quadtree_owner.h"
#include "build_study_support.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace qt = cugeo_geometry_cuda::index::quadtree;
namespace ci = cugeo_geometry_cuda::index;

namespace {

void expect(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
struct Device {
    T* value = nullptr;
    uint64_t count = 0;
    Device() = default;
    explicit Device(uint64_t n) : count(n) {
        if (n) check(cudaMalloc(&value, sizeof(T) * n));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    Device(Device&& other) noexcept
        : value(std::exchange(other.value, nullptr)), count(other.count) {}
    Device& operator=(Device&& other) noexcept {
        if (this != &other) {
            if (value) cudaFree(value);
            value = std::exchange(other.value, nullptr);
            count = other.count;
        }
        return *this;
    }
    ~Device() {
        if (value) cudaFree(value);
    }
    void upload(const std::vector<T>& source) {
        expect(source.size() == count, "upload extent mismatch");
        if (count)
            check(cudaMemcpy(value, source.data(), sizeof(T) * count,
                             cudaMemcpyHostToDevice));
        // A pageable legacy-stream copy may return before its DMA lands, and
        // a nonblocking stream does not wait for it: complete the upload.
        if (count) check(cudaDeviceSynchronize());
    }
    std::vector<T> download() const {
        std::vector<T> result(count);
        if (count)
            check(cudaMemcpy(result.data(), value, sizeof(T) * count,
                             cudaMemcpyDeviceToHost));
        return result;
    }
    void clear() {
        if (count) {
            check(cudaMemset(value, 0, sizeof(T) * count));
            // Legacy-stream memset is asynchronous; complete it before a
            // nonblocking stream can write the same output.
            check(cudaDeviceSynchronize());
        }
    }
};

constexpr uint64_t fixture_page_bytes = 64 * 1024;

uint64_t fixture_physical_bytes(uint64_t logical_bytes) {
    if (!logical_bytes) return 0;
    expect(logical_bytes <= UINT64_MAX - (fixture_page_bytes - 1),
           "fixture physical-byte accounting overflow");
    return ((logical_bytes + fixture_page_bytes - 1) / fixture_page_bytes) *
           fixture_page_bytes;
}

struct LifetimeProbe {
    std::atomic<uint64_t> retain_calls{0};
    std::atomic<uint64_t> release_calls{0};
    std::atomic<bool> reject_retain{false};
    std::atomic<bool> destroyed{false};
};

struct PublishedPayload {
    std::atomic<uint64_t> references{1};
    std::shared_ptr<LifetimeProbe> probe;
    CUcontext cuda_context = nullptr;
    int device = -1;
    qt::Payload payload{};
    Device<uint64_t> codes;
    Device<uint64_t> rows;
};

bool retain_owner(void* state) noexcept {
    auto* publication = static_cast<PublishedPayload*>(state);
    if (!publication ||
        publication->probe->reject_retain.load(std::memory_order_acquire))
        return false;
    auto count = publication->references.load(std::memory_order_relaxed);
    while (count != UINT64_MAX) {
        if (publication->references.compare_exchange_weak(
                count, count + 1, std::memory_order_acq_rel,
                std::memory_order_relaxed)) {
            publication->probe->retain_calls.fetch_add(
                1, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}

void release_owner(void* state) noexcept {
    auto* publication = static_cast<PublishedPayload*>(state);
    if (!publication) return;
    publication->probe->release_calls.fetch_add(1,
                                                 std::memory_order_relaxed);
    if (publication->references.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        publication->probe->destroyed.store(true, std::memory_order_release);
        delete publication;
    }
}

bool validate_owner(void* state, const qt::Payload* payload,
                    uint64_t original_rows, void* stream_value) noexcept {
    const auto* publication = static_cast<const PublishedPayload*>(state);
    if (!publication || payload != &publication->payload ||
        publication->codes.count != original_rows ||
        publication->rows.count != original_rows ||
        payload->codes != publication->codes.value ||
        payload->rows != publication->rows.value)
        return false;
    int device = -1;
    CUcontext context = nullptr;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cuCtxGetCurrent(&context) != CUDA_SUCCESS ||
        device != publication->device || context != publication->cuda_context)
        return false;
    if (stream_value) {
        CUcontext stream_context = nullptr;
        if (cuStreamGetCtx(static_cast<CUstream>(stream_value),
                           &stream_context) != CUDA_SUCCESS ||
            stream_context != context)
            return false;
    }
    return true;
}

struct PublishedHandle {
    PublishedPayload* value = nullptr;
    PublishedHandle() = default;
    PublishedHandle(const PublishedHandle&) = delete;
    PublishedHandle& operator=(const PublishedHandle&) = delete;
    PublishedHandle(PublishedHandle&& other) noexcept
        : value(std::exchange(other.value, nullptr)) {}
    PublishedHandle& operator=(PublishedHandle&&) = delete;
    ~PublishedHandle() { reset(); }
    void reset() noexcept {
        if (value) release_owner(std::exchange(value, nullptr));
    }
};

struct Built {
    Device<double> coordinates;
    Device<uint8_t> states;
    Device<uint64_t> codes[2];
    Device<uint64_t> rows[2];
    Device<uint8_t> scratch;
    Device<uint32_t> error{1};
    Device<uint64_t> active_rows{1};
    Device<uint32_t> cancellation{1};
    qt::BuildRequirements requirements{};
    qt::BuildResult result{};
    int submitted = CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK;
    uint32_t error_value = 0;
    uint64_t active_value = 0;
    uint64_t original_rows = 0;
    uint64_t generation = 0;
    std::shared_ptr<LifetimeProbe> lifetime =
        std::make_shared<LifetimeProbe>();
    PublishedHandle published;

    ci::CandidateOwnerIdentity owner() const noexcept {
        return {reinterpret_cast<uintptr_t>(coordinates.value),
                UINT64_C(0x5155414454524545), original_rows,
                UINT64_C(0x504f494e54524f57)};
    }

    ci::CandidateIndexView view() const noexcept {
        if (!published.value) return {};
        return qt::make_candidate_view(
            &published.value->payload, owner(), generation, original_rows,
            active_value);
    }

    const qt::Payload& payload() const noexcept {
        return published.value->payload;
    }
};

cugeo_geometry_cuda_primitive_context primitive_context(cudaStream_t stream = nullptr) {
    check(cudaFree(nullptr));
    int device = -1;
    check(cudaGetDevice(&device));
    CUcontext context = nullptr;
    expect(cuCtxGetCurrent(&context) == CUDA_SUCCESS && context,
           "missing CUDA context");
    return {sizeof(cugeo_geometry_cuda_primitive_context), CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI,
            CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER, device, 0, context, stream};
}

// `submission` of build(): accept any status, record it in Built::submitted.
constexpr int any_submission = -1;

Built build(const std::vector<double>& xy, const std::vector<uint8_t>& states,
            qt::Bounds root, qt::Config config,
            uint32_t cancellation = 0, uint64_t generation = 7,
            cudaStream_t stream = nullptr,
            int submission = CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK) {
    expect(xy.size() % 2 == 0, "point coordinates are not XY pairs");
    const uint64_t n = xy.size() / 2;
    expect(states.empty() || states.size() == n, "state extent mismatch");
    Built built;
    built.coordinates = Device<double>(xy.size());
    built.coordinates.upload(xy);
    if (!states.empty()) {
        built.states = Device<uint8_t>(states.size());
        built.states.upload(states);
    }
    built.cancellation.upload({cancellation});
    auto context = primitive_context(stream);
    qt::BuildInput input{built.coordinates.value,
                         built.states.value,
                         n,
                         2,
                         root,
                         config,
                         built.cancellation.value};
    expect(qt::build_requirements(context, input, &built.requirements) ==
               CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK,
           "quadtree requirements failed");
    expect(built.requirements.decline ==
               (n ? qt::Decline::none : qt::Decline::empty),
           "unexpected quadtree admission");
    if (n) {
        built.codes[0] = Device<uint64_t>(n);
        built.codes[1] = Device<uint64_t>(n);
        built.rows[0] = Device<uint64_t>(n);
        built.rows[1] = Device<uint64_t>(n);
        built.scratch = Device<uint8_t>(built.requirements.scratch_bytes);
    }
    qt::BuildStorage storage{{built.codes[0].value, built.codes[1].value},
                             {built.rows[0].value, built.rows[1].value},
                             built.requirements.item_bytes,
                             built.scratch.value,
                             built.scratch.count,
                             built.error.value,
                             built.active_rows.value};
    built.submitted = qt::build_async(context, input, storage, &built.result);
    expect(submission == any_submission || built.submitted == submission,
           "quadtree build submission returned an unexpected status");
    if (built.submitted != CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK) return built;
    check(stream ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize());
    built.error_value = built.error.download()[0];
    built.active_value = built.active_rows.download()[0];
    built.original_rows = n;
    built.generation = generation;
    if (!built.error_value) {
        auto* publication = new PublishedPayload;
        publication->probe = built.lifetime;
        publication->cuda_context = static_cast<CUcontext>(context.context);
        publication->device = context.device;
        publication->payload = built.result.payload;
        const auto selected = built.result.selected_buffer;
        publication->codes = std::move(built.codes[selected]);
        publication->rows = std::move(built.rows[selected]);
        const auto item_physical =
            fixture_physical_bytes(built.requirements.item_bytes);
        publication->payload.retained_bytes = 2 * item_physical;
        publication->payload.build_peak_bytes =
            4 * item_physical +
            fixture_physical_bytes(built.requirements.scratch_bytes) +
            fixture_physical_bytes(sizeof(uint32_t)) +
            fixture_physical_bytes(sizeof(uint64_t));
        publication->payload.owner = {publication, retain_owner,
                                      release_owner, validate_owner};
        built.published.value = publication;
    }
    return built;
}

struct Enumerated {
    std::vector<uint64_t> rows;
    ci::CandidateTelemetry telemetry{};
    ci::CandidateStatus status = ci::CandidateStatus::Success;
    uint64_t progress_pages = 0;
};

Enumerated enumerate_all(const ci::CandidateIndexView& view,
                         qt::Bounds query, uint64_t capacity,
                         cudaStream_t stream = nullptr) {
    Device<uint64_t> output(capacity);
    const auto required = view.operations->requirements(view);
    Device<uint8_t> storage(required.bytes);
    ci::CandidateCursor cursor{};
    auto status = ci::create_candidate_cursor(
        view, view.owner, view.generation,
        {query.xmin, query.ymin, query.xmax, query.ymax}, storage.value,
        storage.count, stream, &cursor);
    expect(status == ci::CandidateStatus::Success,
           "common candidate cursor initialization failed");
    Enumerated all;
    for (uint64_t iteration = 0; iteration < 100000; ++iteration) {
        output.clear();
        uint64_t emitted = UINT64_MAX;
        status = ci::candidate_cursor_next(&cursor, output.value, capacity,
                                           &emitted, stream);
        expect(emitted <= capacity,
               "quadtree batch exceeded output capacity");
        const auto values = output.download();
        all.rows.insert(all.rows.end(), values.begin(),
                        values.begin() + emitted);
        all.status = status;
        if (status == ci::CandidateStatus::Progress) {
            expect(emitted == 0,
                   "bounded Progress published candidate rows");
            ++all.progress_pages;
            continue;
        }
        if (status == ci::CandidateStatus::Success) {
            expect(emitted != 0,
                   "successful candidate page made no progress");
            continue;
        }
        if (status == ci::CandidateStatus::Done) {
            expect(ci::candidate_cursor_telemetry(
                       &cursor, &all.telemetry, stream) ==
                       ci::CandidateStatus::Success,
                   "quadtree telemetry download failed");
            ci::destroy_candidate_cursor(&cursor, stream);
            return all;
        }
        ci::destroy_candidate_cursor(&cursor, stream);
        throw std::runtime_error("quadtree candidate cursor failed");
    }
    ci::destroy_candidate_cursor(&cursor, stream);
    throw std::runtime_error("quadtree cursor made no bounded completion");
}

void nondefault_stream_contract() {
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto tree = build({0, 0, 1, 1}, {}, {0, 0, 1, 1}, {4, 1}, 0, 11,
                      stream);
    expect(!tree.error_value && tree.active_value == 2,
           "nondefault-stream build did not retire exactly");
    const auto indexed = enumerate_all(tree.view(), {0, 0, 1, 1}, 1,
                                       stream);
    expect(indexed.rows == std::vector<uint64_t>({0, 1}),
           "nondefault-stream publication lost a point row");
    check(cudaStreamDestroy(stream));
}

std::vector<uint64_t> exact_box(const std::vector<double>& xy,
                                const std::vector<uint64_t>& candidates,
                                qt::Bounds query) {
    std::vector<uint64_t> result;
    for (auto row : candidates) {
        const double x = xy[2 * row];
        const double y = xy[2 * row + 1];
        if (x >= query.xmin && x <= query.xmax && y >= query.ymin &&
            y <= query.ymax)
            result.push_back(row);
    }
    std::sort(result.begin(), result.end());
    return result;
}

std::vector<uint64_t> unpruned_box(const std::vector<double>& xy,
                                   qt::Bounds query) {
    std::vector<uint64_t> all(xy.size() / 2);
    for (uint64_t row = 0; row < all.size(); ++row) all[row] = row;
    return exact_box(xy, all, query);
}

std::vector<uint64_t> exact_dwithin(const std::vector<double>& xy,
                                    const std::vector<uint64_t>& candidates,
                                    double qx, double qy, double radius) {
    std::vector<uint64_t> result;
    for (auto row : candidates) {
        const double dx = xy[2 * row] - qx;
        const double dy = xy[2 * row + 1] - qy;
        if (dx * dx + dy * dy <= radius * radius) result.push_back(row);
    }
    std::sort(result.begin(), result.end());
    return result;
}

void host_contracts() {
    expect(qt::valid_config({0, 1}) && qt::valid_config({31, UINT64_MAX}),
           "valid depth/capacity rejected");
    expect(!qt::valid_config({32, 1}) && !qt::valid_config({1, 0}),
           "invalid depth/capacity admitted");
    expect(qt::code_limit(0) == 1 && qt::code_limit(16) == (uint64_t{1} << 32) &&
               qt::code_limit(31) == (uint64_t{1} << 62) &&
               qt::code_limit(32) == 0,
           "Morton domain boundary changed");
    expect(qt::finite_bounds({0, 0, 0, 0}) &&
               qt::finite_bounds({-DBL_MAX, -DBL_MAX, DBL_MAX, DBL_MAX}) &&
               !qt::finite_bounds({1, 0, 0, 1}) &&
               !qt::finite_bounds({0, 0, INFINITY, 1}),
           "root-bound admission changed");

    auto context = primitive_context();
    qt::BuildRequirements requirements{};
    const double value = 0;
    qt::BuildInput bad_depth{&value, nullptr, 1, 2, {0, 0, 1, 1},
                             {32, 1}, nullptr};
    expect(qt::build_requirements(context, bad_depth, &requirements) ==
               CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK &&
               requirements.decline == qt::Decline::shape,
           "bad-depth shape did not decline deterministically");
    qt::BuildInput overflow{&value, nullptr, UINT64_MAX, 2, {0, 0, 1, 1},
                            {16, 1}, nullptr};
    expect(qt::build_requirements(context, overflow, &requirements) ==
               CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK &&
               requirements.decline == qt::Decline::shape,
           "coordinate extent overflow did not decline before a primitive");
    qt::BuildInput allocation_overflow{
        &value, nullptr, UINT64_MAX / sizeof(uint64_t) + 1, 2,
        {0, 0, 1, 1}, {16, 1}, nullptr};
    cugeo_geometry_cuda_primitive_context invalid_context{};
    qt::BuildInput empty_input{nullptr, nullptr, 0, 2, {0, 0, 0, 0},
                               {0, 1}, nullptr};
    expect(qt::build_requirements(invalid_context, empty_input,
                                  &requirements) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_INVALID &&
               requirements.decline == qt::Decline::primitive,
           "empty construction bypassed the central context authority");
    expect(qt::build_requirements(invalid_context, allocation_overflow,
                                  &requirements) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK &&
               requirements.decline == qt::Decline::capacity,
           "allocation overflow did not decline before a CCCL query");
    qt::BuildStorage no_storage{};
    qt::BuildResult no_result{};
    expect(qt::build_async(invalid_context, allocation_overflow, no_storage,
                           &no_result) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_CAPACITY,
           "capacity decline lost its retryable build status");
}

void empty_and_fail_closed() {
    const auto empty = build({}, {}, {0, 0, 0, 0}, {0, 1});
    expect(!empty.error_value && !empty.original_rows && !empty.active_value &&
               !empty.result.payload.codes && !empty.result.payload.rows,
           "empty quadtree did not publish the canonical empty view");
    const auto cancelled_empty = build({}, {}, {0, 0, 0, 0}, {0, 1}, 1);
    expect(cancelled_empty.error_value & qt::build_error_cancelled,
           "empty cancelled construction remained publishable");

    const auto nonfinite = build({0, 0, NAN, 1}, {}, {0, 0, 2, 2}, {4, 1});
    expect(nonfinite.error_value & qt::build_error_nonfinite,
           "nonfinite nonempty point did not fail closed");
    const auto outside = build({0, 0, 3, 1}, {}, {0, 0, 2, 2}, {4, 1});
    expect(outside.error_value & qt::build_error_outside_root,
           "out-of-root point did not fail closed");
    const auto bad_state =
        build({0, 0}, {CUGEO_GEOMETRY_CUDA_NONEMPTY + 1}, {0, 0, 1, 1}, {4, 1});
    expect(bad_state.error_value & qt::build_error_row_state,
           "invalid row state did not fail closed");
    const auto cancelled = build({0, 0}, {}, {0, 0, 1, 1}, {4, 1}, 1);
    expect(cancelled.error_value & qt::build_error_cancelled,
           "cancelled construction remained publishable");

    const auto ignored = build({NAN, NAN, NAN, NAN, 1, 1},
                               {CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY},
                               {0, 0, 2, 2}, {4, 1});
    expect(!ignored.error_value,
           "NULL point coordinates were inspected by construction");
    expect(ignored.active_value == 1,
           "exact active-row metadata counted an ignored point");
    const auto candidates =
        enumerate_all(ignored.view(), {0.5, 0.5, 1.5, 1.5}, 1);
    expect(candidates.rows == std::vector<uint64_t>{2},
           "NULL/EMPTY point row entered the quadtree domain");
}

void differential_and_resumption() {
    std::vector<double> xy;
    for (uint64_t row = 0; row < 257; ++row) {
        const double x = double((row * 37) % 201) / 10.0 - 10.0;
        const double y = double((row * 91) % 199) / 10.0 - 9.9;
        xy.push_back(x);
        xy.push_back(y);
    }
    // Duplicate and exact-root-boundary points exercise stable equal keys and
    // closed candidate boxes.
    xy.insert(xy.end(), {-10, -10, 10, 10, 0, 0, 0, 0});
    auto tree = build(xy, {}, {-10, -10, 10, 10}, {8, 4});
    expect(!tree.error_value, "finite differential tree did not build");
    expect(tree.requirements.persistent_bytes == (xy.size() / 2) * 16 &&
               tree.requirements.alternate_bytes == (xy.size() / 2) * 16 &&
               tree.requirements.build_peak_bytes ==
                   tree.requirements.persistent_bytes +
                       tree.requirements.alternate_bytes +
                       tree.requirements.scratch_bytes + sizeof(uint32_t) +
                       sizeof(uint64_t),
           "quadtree memory accounting changed");
    expect(tree.payload().logical_persistent_bytes ==
                   tree.requirements.persistent_bytes &&
               tree.payload().retained_bytes >
                   tree.payload().logical_persistent_bytes &&
               tree.payload().build_peak_bytes >=
                   tree.payload().retained_bytes,
           "logical spans were conflated with physical publication bytes");

    const std::vector<qt::Bounds> queries{{-10, -10, -10, -10},
                                          {-1.25, -2.5, 3.75, 4.5},
                                          {0, 0, 0, 0},
                                          {9.999, 9.999, 10, 10},
                                          {-20, -20, 20, 20}};
    for (auto query : queries) {
        const auto indexed = enumerate_all(tree.view(), query, 3);
        expect(indexed.status == ci::CandidateStatus::Done,
               "resumable bbox cursor did not finish");
        expect(indexed.telemetry.traversal.candidate_rows ==
                   indexed.rows.size() &&
                   indexed.telemetry.traversal.visited_nodes &&
                   indexed.telemetry.traversal.pages,
               "quadtree telemetry did not describe committed work");
        expect(indexed.telemetry.build.selected ==
                       ci::CandidateIndexKind::Quadtree &&
                   indexed.telemetry.build.decline ==
                       ci::CandidateDeclineReason::None &&
                   indexed.telemetry.build.view_generation ==
                       tree.generation &&
                   indexed.telemetry.build.original_rows ==
                       tree.original_rows &&
                   indexed.telemetry.build.active_rows == tree.active_value &&
                   indexed.telemetry.build.build_scratch_bytes ==
                       tree.requirements.scratch_bytes &&
                   indexed.telemetry.build.retained_bytes ==
                       tree.payload().retained_bytes &&
                   indexed.telemetry.build.build_peak_bytes ==
                       tree.payload().build_peak_bytes &&
                   indexed.telemetry.build.depth ==
                       tree.payload().max_depth,
               "quadtree common build telemetry lost immutable facts");
        auto unique = indexed.rows;
        std::sort(unique.begin(), unique.end());
        expect(std::adjacent_find(unique.begin(), unique.end()) == unique.end(),
               "quadtree candidate enumeration duplicated a point row");
        expect(exact_box(xy, indexed.rows, query) == unpruned_box(xy, query),
               "indexed bbox refinement differs from unpruned refinement");
        const auto repeat = enumerate_all(tree.view(), query, 7);
        expect(repeat.rows == indexed.rows,
               "page capacity/work budget changed deterministic output order");
    }
    for (auto query : {qt::Bounds{-20, -20, -11, -11}}) {
        const auto rejected = enumerate_all(tree.view(), query, 1);
        expect(rejected.status == ci::CandidateStatus::Done &&
                   rejected.rows.empty() &&
                   !rejected.telemetry.traversal.visited_nodes,
               "out-of-root query performed traversal work");
    }
    const auto view = tree.view();
    const auto required = view.operations->requirements(view);
    Device<uint8_t> storage(required.bytes);
    ci::CandidateCursor invalid_query{};
    expect(ci::create_candidate_cursor(
               view, view.owner, view.generation, {1, 1, 0, 0},
               storage.value, storage.count, nullptr, &invalid_query) ==
               ci::CandidateStatus::BadQuery &&
               invalid_query.state == ci::CandidateCursorState::Empty,
           "reversed query box entered bounded traversal");

    // A second operation family uses the same conservative bbox enumerator,
    // then retains its existing exact distance authority.
    constexpr double qx = 1.125;
    constexpr double qy = -2.25;
    constexpr double radius = 3.75;
    const qt::Bounds expanded{
        std::nextafter(qx - radius,
                       -std::numeric_limits<double>::infinity()),
        std::nextafter(qy - radius,
                       -std::numeric_limits<double>::infinity()),
        std::nextafter(qx + radius,
                       std::numeric_limits<double>::infinity()),
        std::nextafter(qy + radius,
                       std::numeric_limits<double>::infinity())};
    const auto indexed = enumerate_all(tree.view(), expanded, 2);
    std::vector<uint64_t> all(xy.size() / 2);
    for (uint64_t row = 0; row < all.size(); ++row) all[row] = row;
    expect(exact_dwithin(xy, indexed.rows, qx, qy, radius) ==
               exact_dwithin(xy, all, qx, qy, radius),
           "quadtree DWithin candidate superset lost an exact match");
}

void degenerate_duplicates_and_cursor_guards() {
    std::vector<double> xy;
    for (uint64_t row = 0; row < 33; ++row) {
        xy.push_back(2);
        xy.push_back(3);
    }
    auto tree = build(xy, {}, {2, 3, 2, 3}, {31, 2}, 0, 99);
    expect(!tree.error_value, "degenerate duplicate tree did not build");
    const auto indexed = enumerate_all(tree.view(), {2, 3, 2, 3}, 1);
    std::vector<uint64_t> expected(33);
    for (uint64_t row = 0; row < expected.size(); ++row) expected[row] = row;
    expect(indexed.rows == expected,
           "maximum-depth duplicate ordering is not stable");
    // Root plus four children at each of 31 levels, then one leaf of 33
    // rows: far below one page's work quantum, so no zero-row Progress page.
    expect(indexed.progress_pages == 0 &&
               indexed.telemetry.traversal.visited_nodes == 1 + 4 * 31 &&
               indexed.telemetry.traversal.visited_leaves == 1 &&
               indexed.telemetry.traversal.pages == 33,
           "deep duplicate traversal did not descend within one page");

    // A tiny test-only quantum must expose bounded zero-row Progress pages
    // during the 125-visit descent without changing the published rows.
    qt::testing::set_cursor_work_quantum(16);
    const auto sliced = enumerate_all(tree.view(), {2, 3, 2, 3}, 1);
    qt::testing::set_cursor_work_quantum(0);
    expect(sliced.rows == expected && sliced.progress_pages != 0 &&
               sliced.telemetry.traversal.pages > sliced.progress_pages &&
               sliced.telemetry.traversal.visited_nodes == 1 + 4 * 31,
           "bounded work quantum hid zero-row Progress or changed output");

    const auto view = tree.view();
    const auto required = view.operations->requirements(view);
    Device<uint8_t> storage(required.bytes);
    Device<uint64_t> output(1);
    ci::CandidateCursor cursor{};
    auto status = ci::create_candidate_cursor(
        view, view.owner, view.generation + 1, {2, 3, 2, 3}, storage.value,
        storage.count, nullptr, &cursor);
    expect(status == ci::CandidateStatus::BadView,
           "cursor accepted a different immutable view generation");
    auto wrong_owner = view.owner;
    ++wrong_owner.geometry_hi;
    status = ci::create_candidate_cursor(
        view, wrong_owner, view.generation, {2, 3, 2, 3}, storage.value,
        storage.count, nullptr, &cursor);
    expect(status == ci::CandidateStatus::BadView,
           "cursor accepted a different immutable view owner");
    status = ci::create_candidate_cursor(
        view, view.owner, view.generation, {NAN, 0, 1, 1}, storage.value,
        storage.count, nullptr, &cursor);
    expect(status == ci::CandidateStatus::BadQuery,
           "nonfinite query bounds entered traversal");

    auto malformed_view = view;
    malformed_view.active_rows = malformed_view.original_rows + 1;
    status = ci::create_candidate_cursor(
        malformed_view, malformed_view.owner, malformed_view.generation,
        {2, 3, 2, 3}, storage.value, storage.count, nullptr, &cursor);
    expect(status == ci::CandidateStatus::BadView,
           "malformed active-row metadata entered traversal");
    malformed_view = view;
    --malformed_view.retained_bytes;
    status = ci::create_candidate_cursor(
        malformed_view, malformed_view.owner, malformed_view.generation,
        {2, 3, 2, 3}, storage.value, storage.count, nullptr, &cursor);
    expect(status == ci::CandidateStatus::BadView,
           "malformed retained-byte metadata entered traversal");
    // A recorded cursor window outside 1 to 16 CTAs is not a built view.
    const auto cursor_ctas = tree.published.value->payload.cursor_ctas;
    for (const uint32_t forged : {0u, 17u}) {
        tree.published.value->payload.cursor_ctas = forged;
        expect(!view.lifetime->retain(view),
               "payload with a forged cursor window was retained");
        status = ci::create_candidate_cursor(
            view, view.owner, view.generation, {2, 3, 2, 3}, storage.value,
            storage.count, nullptr, &cursor);
        expect(status == ci::CandidateStatus::BadView &&
                   cursor.state == ci::CandidateCursorState::Empty,
               "forged cursor window entered traversal");
    }
    tree.published.value->payload.cursor_ctas = cursor_ctas;
    const auto* device_codes = tree.published.value->payload.codes;
    uint64_t host_code = 0;
    tree.published.value->payload.codes = &host_code;
    status = ci::create_candidate_cursor(
        view, view.owner, view.generation, {2, 3, 2, 3}, storage.value,
        storage.count, nullptr, &cursor);
    tree.published.value->payload.codes = device_codes;
    expect(status == ci::CandidateStatus::BadView &&
               cursor.state == ci::CandidateCursorState::Empty,
           "owner validation admitted a forged host index span");

    const auto retains_before =
        tree.lifetime->retain_calls.load(std::memory_order_relaxed);
    const auto releases_before =
        tree.lifetime->release_calls.load(std::memory_order_relaxed);
    status = ci::create_candidate_cursor(
        view, view.owner, view.generation, {2, 3, 2, 3}, storage.value,
        storage.count, nullptr, &cursor);
    expect(status == ci::CandidateStatus::Success &&
               tree.lifetime->retain_calls.load(std::memory_order_relaxed) ==
                   retains_before + 1,
           "common cursor did not retain the complete quadtree owner");
    uint64_t emitted = UINT64_MAX;
    status = ci::candidate_cursor_next(&cursor, nullptr, 0, &emitted, nullptr);
    expect(status == ci::CandidateStatus::Capacity && emitted == 0 &&
               cursor.state == ci::CandidateCursorState::Active,
           "zero-capacity rejection consumed continuation");
    status = ci::candidate_cursor_next(&cursor, output.value, 1, &emitted,
                                       nullptr);
    expect(status == ci::CandidateStatus::Success && emitted == 1 &&
               cursor.state == ci::CandidateCursorState::Active,
           "first bounded page did not publish the first duplicate row");
    ci::CandidateTelemetry telemetry{};
    expect(ci::candidate_cursor_telemetry(&cursor, &telemetry, nullptr) ==
                   ci::CandidateStatus::Success &&
               telemetry.traversal.visited_nodes == 1 + 4 * 31 &&
               telemetry.traversal.visited_leaves == 1 &&
               telemetry.traversal.candidate_rows == 1 &&
               telemetry.traversal.pages == 1,
           "first page telemetry did not describe exactly its committed work");
    status = ci::candidate_cursor_next(&cursor, output.value, 1, &emitted,
                                       nullptr);
    expect(status == ci::CandidateStatus::Success && emitted == 1 &&
               ci::candidate_cursor_telemetry(&cursor, &telemetry,
                                              nullptr) ==
                   ci::CandidateStatus::Success &&
               telemetry.traversal.visited_nodes == 1 + 4 * 31 &&
               telemetry.traversal.candidate_rows == 2 &&
               telemetry.traversal.pages == 2,
           "resumed leaf page revisited nodes or lost its row offset");
    ci::destroy_candidate_cursor(&cursor, nullptr);
    expect(tree.lifetime->release_calls.load(std::memory_order_relaxed) ==
               releases_before + 1,
           "cursor destruction did not release the retained payload owner");

    tree.lifetime->reject_retain.store(true, std::memory_order_release);
    status = ci::create_candidate_cursor(
        view, view.owner, view.generation, {2, 3, 2, 3}, storage.value,
        storage.count, nullptr, &cursor);
    expect(status == ci::CandidateStatus::BadView &&
               cursor.state == ci::CandidateCursorState::Empty,
           "failed payload retention published a cursor");
}

void retained_publication_lifetime() {
    auto tree = build({0, 0, 0.5, 0.5, 1, 1}, {}, {0, 0, 1, 1},
                      {8, 1}, 0, 123);
    const auto view = tree.view();
    const auto probe = tree.lifetime;
    const auto required = view.operations->requirements(view);
    Device<uint8_t> storage(required.bytes);
    Device<uint64_t> output(1);
    ci::CandidateCursor cursor{};
    auto status = ci::create_candidate_cursor(
        view, view.owner, view.generation, {0, 0, 1, 1}, storage.value,
        storage.count, nullptr, &cursor);
    expect(status == ci::CandidateStatus::Success &&
               probe->retain_calls.load(std::memory_order_relaxed) == 1,
           "cursor did not retain the publication owner");

    tree.published.reset();
    expect(!probe->destroyed.load(std::memory_order_acquire),
           "dropping the index handle destroyed a retained cursor snapshot");

    std::vector<uint64_t> rows;
    for (uint64_t iteration = 0; iteration < 1000; ++iteration) {
        output.clear();
        uint64_t emitted = UINT64_MAX;
        status = ci::candidate_cursor_next(&cursor, output.value, 1,
                                           &emitted, nullptr);
        expect(emitted <= 1, "retained cursor exceeded output capacity");
        const auto values = output.download();
        rows.insert(rows.end(), values.begin(), values.begin() + emitted);
        if (status == ci::CandidateStatus::Success ||
            status == ci::CandidateStatus::Progress)
            continue;
        expect(status == ci::CandidateStatus::Done,
               "retained cursor failed after index-handle release");
        break;
    }
    expect(status == ci::CandidateStatus::Done &&
               rows == std::vector<uint64_t>({0, 1, 2}),
           "retained cursor lost rows after index-handle release");
    ci::CandidateTelemetry telemetry{};
    expect(ci::candidate_cursor_telemetry(&cursor, &telemetry, nullptr) ==
                   ci::CandidateStatus::Success &&
               telemetry.build.view_generation == 123 &&
               telemetry.traversal.candidate_rows == 3,
           "retained payload did not survive through telemetry");
    ci::destroy_candidate_cursor(&cursor, nullptr);
    expect(probe->destroyed.load(std::memory_order_acquire) &&
               probe->release_calls.load(std::memory_order_relaxed) == 2,
           "final cursor release did not destroy the complete publication");
}

bool record_owner(void* state, const qt::Payload* payload, uint64_t original_rows,
                  void* stream) noexcept {
    return qt::owner_matches(*static_cast<const qt::OwnerRecord*>(state), payload,
                             original_rows, stream);
}

void provider_owner_record() {
    auto tree = build({0, 0, 0.5, 0.5, 1, 1}, {}, {0, 0, 1, 1}, {8, 1});
    const uint64_t n = tree.original_rows;
    Device<uint64_t> retained(2 * n);
    check(cudaMemcpy(retained.value, tree.payload().codes, n * sizeof(uint64_t),
                     cudaMemcpyDeviceToDevice));
    check(cudaMemcpy(retained.value + n, tree.payload().rows, n * sizeof(uint64_t),
                     cudaMemcpyDeviceToDevice));
    qt::Payload payload = tree.payload();
    payload.codes = retained.value;
    payload.rows = retained.value + n;
    const auto context = primitive_context();
    qt::OwnerRecord record{&payload, retained.value, 2 * n * sizeof(uint64_t), n,
                           context.context, context.device};
    payload.owner = {&record, study::retain_nothing, study::release_nothing, record_owner};
    const auto view_of = [&](const qt::Payload* published) {
        return qt::make_candidate_view(published, tree.owner(), 1, n, tree.active_value);
    };
    const auto view = view_of(&payload);
    expect(enumerate_all(view, {0, 0, 1, 1}, 4).rows == std::vector<uint64_t>({0, 1, 2}),
           "a cursor under its provider's owner record lost rows");
    Device<uint8_t> storage(view.operations->requirements(view).bytes);
    const auto refused = [&](const ci::CandidateIndexView& forged, void* stream = nullptr) {
        ci::CandidateCursor cursor{};
        const auto status = ci::create_candidate_cursor(forged, forged.owner, forged.generation,
                                                        {0, 0, 1, 1}, storage.value,
                                                        storage.count, stream, &cursor);
        if (status == ci::CandidateStatus::Success) ci::destroy_candidate_cursor(&cursor, stream);
        return status == ci::CandidateStatus::BadView;
    };
    auto copy = payload;
    expect(refused(view_of(&copy)), "the owner accepted another payload descriptor");
    payload.codes = retained.value + n + 1;
    expect(refused(view), "the owner accepted codes past its allocation");
    payload.codes = retained.value;
    payload.rows = reinterpret_cast<const uint64_t*>(
        reinterpret_cast<uintptr_t>(retained.value) - sizeof(uint64_t));
    expect(refused(view), "the owner accepted rows before its allocation");
    payload.rows = retained.value + n;
    ++record.rows;
    expect(refused(view), "the owner accepted another row count");
    --record.rows;
    ++record.device;
    expect(refused(view), "the owner accepted another device");
    --record.device;

    CUcontext foreign = nullptr;
    expect(cuCtxCreate(&foreign, nullptr, 0, context.device) == CUDA_SUCCESS,
           "foreign context create failed");
    CUstream foreign_stream = nullptr;
    expect(cuStreamCreate(&foreign_stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
           "foreign stream create failed");
    const bool foreign_current = refused(view);
    CUcontext popped = nullptr;
    expect(cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == foreign,
           "foreign context pop failed");
    const bool foreign_stream_refused = refused(view, foreign_stream);
    expect(cuStreamDestroy(foreign_stream) == CUDA_SUCCESS &&
               cuCtxDestroy(foreign) == CUDA_SUCCESS,
           "foreign context release failed");
    expect(foreign_current, "the owner accepted another current context");
    expect(foreign_stream_refused, "the owner accepted a stream of another context");
    expect(enumerate_all(view, {0, 0, 1, 1}, 4).rows == std::vector<uint64_t>({0, 1, 2}),
           "the owner refused its own payload after the forgeries");
}

// Every sorted key of a build against the host model (study::host_key), and
// the rows a permutation of the input's.
void expect_model_keys(const Built& tree, const std::vector<double>& xy,
                       qt::Bounds root, uint32_t depth) {
    const study::Points points{"", xy, root};
    const uint64_t rows = points.size();
    const auto codes = tree.published.value->codes.download();
    const auto order = tree.published.value->rows.download();
    expect(rows && codes.size() == rows && order.size() == rows,
           "no key compared with the host model");
    std::vector<char> seen(rows, 0);
    for (uint64_t k = 0; k < rows; ++k) {
        expect(order[k] < rows && !seen[order[k]]++,
               "quadtree build lost or repeated a row");
        expect(codes[k] == study::host_key(points, order[k], depth),
               "quadtree build key differs from the host model");
    }
}

// Outnumber resident threads to force the strided key path.
void keys_beyond_the_resident_grid() {
    int device = 0, multiprocessors = 0, threads = 0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&multiprocessors,
                                 cudaDevAttrMultiProcessorCount, device));
    check(cudaDeviceGetAttribute(
        &threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    const uint64_t rows = uint64_t(multiprocessors) * uint64_t(threads) + 4099;
    const qt::Bounds root{-1000, -0.0, 1000, 0x1.8p-7};
    std::mt19937_64 random(29);
    const auto coordinate = [&](double low, double high) {
        const uint32_t levels = 1 + random() % 24;
        const uint64_t cell = random() & ((uint64_t{1} << levels) - 1);
        for (uint32_t level = levels; level-- > 0;)
            ((cell >> level) & 1 ? low : high) = low * 0.5 + high * 0.5;
        switch (random() % 4) {
        case 0: return low;
        case 1: return std::nextafter(low, -INFINITY);
        case 2: return std::nextafter(low, INFINITY);
        default:
            return low + (high - low) *
                             std::uniform_real_distribution<double>(0, 1)(random);
        }
    };
    std::vector<double> xy;
    xy.reserve(2 * rows);
    for (uint64_t row = 0; row < rows; ++row) {
        xy.push_back(std::clamp(coordinate(root.xmin, root.xmax), root.xmin,
                                root.xmax));
        xy.push_back(std::clamp(coordinate(root.ymin, root.ymax), root.ymin,
                                root.ymax));
    }
    for (uint32_t depth : {16u, 31u}) {
        auto tree = build(xy, {}, root, {depth, 16});
        expect(!tree.error_value && tree.active_value == rows,
               "strided key build rejected in-root points");
        expect_model_keys(tree, xy, root, depth);
    }
}

// Builds with fewer rows than a full table has cells: one row (a one-cell
// table, keys from the FP64 continuation alone) and 1,000 rows (9 levels).
// Every key is the host model's at depths 16 and 31.
void small_builds() {
    std::mt19937_64 random(41);
    std::uniform_real_distribution<double> unit(-1000, 1000);
    const qt::Bounds root{-1000, -1000, 1000, 1000};
    for (uint64_t rows : {uint64_t{1}, uint64_t{1000}}) {
        std::vector<double> xy;
        for (uint64_t row = 0; row < rows; ++row)
            xy.push_back(unit(random)), xy.push_back(unit(random));
        for (uint32_t depth : {16u, 31u}) {
            auto tree = build(xy, {}, root, {depth, 4});
            expect(!tree.error_value && tree.active_value == rows,
                   "small build rejected in-root points");
            expect_model_keys(tree, xy, root, depth);
        }
    }
}

// contracts/quadtree-candidate-index.md: one-CTA storage admission must remain valid when pages request the default grid.
void cursor_storage_window() {
    using ci::cursor_grid_testing::CursorGrid;
    int device = -1;
    int cooperative = 0;
    int processors = 0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch,
                                 device));
    check(cudaDeviceGetAttribute(&processors,
                                 cudaDevAttrMultiProcessorCount, device));
    std::mt19937_64 random(43);
    std::uniform_real_distribution<double> unit(0, 1);
    const qt::Bounds root{0, 0, 1, 1};
    const qt::Config config{16, 16};
    for (const uint64_t rows : {uint64_t{1000}, uint64_t{20000}}) {
        std::vector<double> xy;
        for (uint64_t value = 0; value < 2 * rows; ++value)
            xy.push_back(unit(random));
        uint64_t internal = 0;
        for (uint32_t level = 0; level < config.max_depth; ++level)
            internal += std::min(uint64_t{1} << (2 * level),
                                 rows / (config.leaf_capacity + 1));
        std::vector<uint64_t> expected(rows);
        for (uint64_t row = 0; row < rows; ++row) expected[row] = row;
        for (const auto window : {CursorGrid::Default, CursorGrid::OneCta}) {
            ci::cursor_grid_testing::set_cursor_grid(window);
            auto tree = build(xy, {}, root, config);
            ci::cursor_grid_testing::set_cursor_grid(CursorGrid::Default);
            expect(!tree.error_value && tree.active_value == rows,
                   "storage-window build rejected in-root points");
            const uint64_t ctas = tree.payload().cursor_ctas;
            if (window == CursorGrid::OneCta || !cooperative)
                expect(ctas == 1, "one-CTA build recorded a wider window");
            else
                expect(ctas >= 1 && ctas <= 16 &&
                           (processors < 16 || ctas == 16),
                       "build recorded a window other than the device's");
            const uint64_t slots =
                3 * (config.max_depth + 1) + 1 +
                std::min({uint64_t{32768},
                          1024 * ctas * (config.max_depth + 1),
                          4 * internal});
            if (rows == 20000 && ctas == 1)
                expect(slots == 17460,
                       "one-CTA window model differs from 17,460 slots");
            const auto view = tree.view();
            const auto bytes = view.operations->requirements(view).bytes;
            expect(bytes == 1024 + 32 * slots && bytes <= 1059061,
                   "cursor storage differs from the contract's model");
            auto all = enumerate_all(view, root, 4093);
            std::sort(all.rows.begin(), all.rows.end());
            expect(all.rows == expected,
                   "root query over the window's storage lost rows");
        }
    }
}

// Build scratch is the larger of the sort's scratch and the split tables:
// 2^min(16, max_depth, floor(log2(rows))) cells per axis plus two words.
void split_table_requirements() {
    const auto context = primitive_context();
    const double coordinate = 0;
    struct Case {
        uint64_t rows;
        uint32_t depth;
        uint32_t levels;
    };
    for (const auto& c : {Case{1, 16, 0}, Case{1000, 16, 9},
                          Case{6000000, 16, 16}, Case{6000000, 31, 16},
                          Case{1000, 4, 4}}) {
        qt::BuildInput input{&coordinate, nullptr, c.rows, 2,
                             {-1, -1, 1, 1}, {c.depth, 4}, nullptr};
        qt::BuildRequirements required{};
        expect(qt::build_requirements(context, input, &required) ==
                       CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK &&
                   required.decline == qt::Decline::none,
               "quadtree requirements failed");
        cugeo_geometry_cuda_primitive_request sort{};
        sort.struct_size = sizeof(sort);
        sort.operation = CUGEO_GEOMETRY_CUDA_PRIMITIVE_RADIX_PAIRS_U64;
        sort.count = c.rows;
        sort.end_bit = 2 * c.depth + 1;
        cugeo_geometry_cuda_primitive_requirements primitive{};
        expect(cugeo_geometry_cuda_primitive_query(&context, &sort, &primitive) ==
                   CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK,
               "sort requirements failed");
        const uint64_t tables =
            2 * (uint64_t{1} << c.levels) * sizeof(uint64_t) +
            2 * sizeof(uint32_t);
        expect(required.scratch_bytes ==
                       std::max<uint64_t>(primitive.scratch_bytes, tables) &&
                   required.build_peak_bytes ==
                       4 * c.rows * sizeof(uint64_t) +
                           required.scratch_bytes + sizeof(uint32_t) +
                           sizeof(uint64_t),
               "split table scratch does not follow the rows rule");
    }
}

// Subnormal midpoint rounding can make a split table decrease.
void subnormal_roots() {
    const double u = std::numeric_limits<double>::denorm_min();
    struct Case {
        qt::Bounds root;
        double match;
        double other;
    };
    for (const auto& c : {Case{{-10 * u, 0, -9 * u, 1}, -9 * u, -9 * u},
                          Case{{-38 * u, 0, -37 * u, 1}, -37 * u, -38 * u}}) {
        for (uint64_t rows : {uint64_t{65536}, uint64_t{100}}) {
            std::vector<double> xy;
            for (uint64_t row = 0; row < rows; ++row) {
                xy.push_back(row % 2 ? c.other : c.match);
                xy.push_back(c.match == c.other ? 0.0 : double(row % 7) / 7);
            }
            const qt::Bounds query{c.match, c.root.ymin, c.match, c.root.ymax};
            const auto expected = unpruned_box(xy, query);
            expect(!expected.empty(), "subnormal query matches no point");
            for (uint32_t depth : {16u, 31u}) {
                auto tree = build(xy, {}, c.root, {depth, 1});
                expect(!tree.error_value && tree.active_value == rows,
                       "subnormal root build rejected in-root points");
                expect_model_keys(tree, xy, c.root, depth);
                const auto indexed = enumerate_all(tree.view(), query, 4096);
                auto unique = indexed.rows;
                std::sort(unique.begin(), unique.end());
                expect(indexed.status == ci::CandidateStatus::Done &&
                           std::adjacent_find(unique.begin(), unique.end()) ==
                               unique.end() &&
                           exact_box(xy, indexed.rows, query) == expected,
                       "subnormal root query lost a matching point");
            }
        }
    }
}

bool same_bits(double lhs, double rhs) {
    return !std::memcmp(&lhs, &rhs, sizeof(double));
}

// Each minimum comes from a parent minimum or midpoint; narrowed search
// is valid only when table monotonicity is certified.
void split_table_differential() {
    const double u = std::numeric_limits<double>::denorm_min();
    uint64_t checks = 0, narrowed = 0, uncertified = 0, mismatches = 0;
    std::vector<double> minima, next;
    std::vector<uint64_t> splits;
    // Bound slow host subnormal arithmetic: widths 3 through 12 already leave a 16-level table uncertified.
    for (int a = -40; a <= 40; ++a) {
        for (int b = a; b <= a + 12; ++b) {
            const double lo = a * u, hi = b * u;
            std::vector<double> values;
            for (int k = a; k <= b; ++k) values.push_back(k * u);
            if (a <= 0 && b >= 0) values.push_back(-0.0);
            minima.assign(1, lo);
            for (uint32_t levels = 1; levels <= 16; ++levels) {
                const uint64_t parents = minima.size();
                next.resize(2 * parents);
                for (uint64_t c = 0; c < parents; ++c) {
                    next[2 * c] = minima[c];
                    next[2 * c + 1] = qt::safe_midpoint(
                        minima[c], c + 1 < parents ? minima[c + 1] : hi);
                }
                minima.swap(next);
                const uint64_t cells = minima.size();
                splits.resize(cells);
                bool decreases = false;
                for (uint64_t c = 0; c < cells; ++c) {
                    splits[c] = qt::split_key(minima[c]);
                    decreases |= c + 1 < cells &&
                                 qt::split_decreases(minima[c], minima[c + 1]);
                }
                for (uint64_t c = 0; c < cells; c += 1 + cells / 64) {
                    double lower = lo, upper = hi;
                    qt::split_cell(c, lower, upper, levels);
                    expect(same_bits(lower, minima[c]) &&
                               same_bits(upper,
                                         c + 1 < cells ? minima[c + 1] : hi),
                           "split_cell differs from the level-by-level bounds");
                }
                uncertified += decreases;
                for (uint32_t depth : {levels, 16u, 31u}) {
                    if (depth == 16 && levels == 16) continue;
                    for (double value : values) {
                        const uint64_t loop =
                            qt::coordinate_code(value, lo, hi, depth);
                        for (bool narrow : {false, true}) {
                            if (narrow && decreases) continue;
                            ++checks;
                            narrowed += narrow;
                            mismatches +=
                                qt::split_coordinate_code(value, lo, hi,
                                                          splits.data(), levels,
                                                          depth, narrow) != loop;
                        }
                    }
                }
            }
        }
    }
    std::cout << "split table differential: " << checks << " checks ("
              << narrowed << " narrowed), " << uncertified
              << " uncertified tables, " << mismatches << " mismatches\n";
    expect(!mismatches, "split_coordinate_code differs from coordinate_code");
    expect(checks && narrowed && uncertified,
           "split table differential compared no certified or uncertified table");
}

}  // namespace

// Submits a directory over `tree` at the automatic level; on success, waits
// for it and checks its error word.
int submit_directory(const Built& tree) {
    qt::DirectoryRequirements required{};
    expect(qt::directory_requirements(tree.payload(), tree.active_value, 0,
                                      &required) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK,
           "directory requirements failed");
    Device<uint8_t> storage(required.bytes);
    Device<uint32_t> error(1);
    qt::Directory directory{};
    const int status = qt::build_directory_async(
        primitive_context(), tree.payload(), tree.active_value,
        tree.coordinates.value, 2, required, storage.value, storage.count,
        error.value, &directory);
    if (status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK) {
        check(cudaDeviceSynchronize());
        expect(error.download()[0] == qt::directory_error_none &&
                   directory.active_rows == tree.active_value,
               "directory build over its own tree failed");
    }
    return status;
}

// A surviving run must leave the next refusal pending, proving every
// earlier launch was exercised. Reject runs with no launch.
template <class Submit, class Clean>
void refuse_each_launch(Submit submit, Clean clean, const char* message) {
    namespace launch = ci::kernel_launch_testing;
    for (uint32_t ordinal = 1;; ++ordinal) {
        launch::refuse_launch(ordinal);
        const int status = submit();
        const bool pending =
            launch::refused_launch.load(std::memory_order_relaxed) != 0;
        launch::refuse_launch(0);
        if (status != CUGEO_GEOMETRY_CUDA_PRIMITIVE_CUDA) {
            expect(status == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK && pending, message);
            expect(ordinal > 1, "no launch of the call was refused");
            return;
        }
        clean();
    }
}

// Primitive sizing consumes pending errors; direct directory launches
// preserve unrelated errors. Both paths must recover after launch failure.
void launch_failures() {
    std::vector<double> xy;
    std::mt19937_64 random(1889);
    std::uniform_real_distribution<double> coordinate(-10, 10);
    for (int i = 0; i < 2048; ++i) xy.push_back(coordinate(random));
    const qt::Bounds root{-10, -10, 10, 10};
    const qt::Config config{8, 4};
    const auto expect_clean_build = [&](const char* message) {
        const auto next = build(xy, {}, root, config);
        expect(!next.error_value && next.active_value == xy.size() / 2,
               message);
        expect(cudaGetLastError() == cudaSuccess, message);
    };
    const auto submit_build = [](const std::vector<double>& points,
                                 qt::Bounds bounds, qt::Config shape) {
        const auto built =
            build(points, {}, bounds, shape, 0, 7, nullptr, any_submission);
        expect(built.submitted != CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK || !built.error_value,
               "a surviving build failed on the device");
        expect(built.submitted == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK || built.result.refused,
               "a refused build launch was not reported as the build's refusal");
        return built.submitted;
    };
    refuse_each_launch([&] { return submit_build(xy, root, config); },
                       [&] { expect_clean_build("a failed nonempty build "
                                                "launch left its error"); },
                       "a nonempty build launch went unchecked");
    refuse_each_launch([&] { return submit_build({}, {0, 0, 0, 0}, {0, 1}); },
                       [&] { expect_clean_build("a failed empty build "
                                                "launch left its error"); },
                       "an empty build launch went unchecked");

    const auto tree = build(xy, {}, root, config);
    refuse_each_launch(
        [&] { return submit_directory(tree); },
        [&] {
            expect(submit_directory(tree) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK &&
                       cudaGetLastError() == cudaSuccess,
                   "a failed directory launch left its error");
        },
        "a directory launch went unchecked");

    // A refused allocation leaves a recoverable error pending.
    const auto refuse_allocation = [] {
        void* unused = nullptr;
        expect(cudaMalloc(&unused, SIZE_MAX / 2) == cudaErrorMemoryAllocation,
               "oversized allocation was not refused");
    };
    refuse_allocation();
    expect(submit_directory(tree) == CUGEO_GEOMETRY_CUDA_PRIMITIVE_OK &&
               cudaGetLastError() == cudaErrorMemoryAllocation,
           "a directory build blamed or cleared an earlier error");

    refuse_allocation();
    const auto pending = build(xy, {}, root, config);
    expect(!pending.error_value && pending.active_value == xy.size() / 2 &&
               cudaGetLastError() == cudaSuccess,
           "a nonempty tree build blamed or kept an earlier error");
    expect_model_keys(pending, xy, root, config.max_depth);
    refuse_allocation();
    const auto empty = build({}, {}, {0, 0, 0, 0}, {0, 1});
    expect(!empty.error_value && !empty.active_value &&
               cudaGetLastError() == cudaSuccess,
           "an empty tree build blamed or kept an earlier error");
}

int main() {
    try {
        host_contracts();
        nondefault_stream_contract();
        empty_and_fail_closed();
        differential_and_resumption();
        degenerate_duplicates_and_cursor_guards();
        retained_publication_lifetime();
        provider_owner_record();
        split_table_differential();
        keys_beyond_the_resident_grid();
        subnormal_roots();
        small_builds();
        split_table_requirements();
        cursor_storage_window();
        launch_failures();
        std::cout
            << "quadtree depth/capacity, empty/nonfinite, duplicates, boundary, "
               "resumption, deterministic output, rollback, provider owner "
               "record, bbox/DWithin "
               "differentials, telemetry, strided keys, subnormal roots, "
               "small builds, split table sizing, the split table "
               "differential, cursor storage per window and launch "
               "failures pass\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
