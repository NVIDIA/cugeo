// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the reuse of the page-locked control mirrors that a context without
// a pinned allocator pins itself, and their place in the host budget
// (contracts/allocation-accounting.md, "Control mirrors"), observed through
// the CUDA runtime entry points the provider calls, interposed here:
// cudaHostAlloc (made to report page-locked memory exhausted),
// cudaFreeHost (each freed block checked to be one the provider pinned and
// has not freed; made to fail after freeing), cudaStreamSynchronize (made to
// fail) and operator new (made to fail); and the destinations of the SDK's device-to-host copies
// (copy_recorder.hpp), attributed to the call under way by the provider
// block that holds them.
// - Creating and releasing N region-pair cursors one after another pins one
//   block, for N = 1, 2 and 16.
// - Two live region-pair cursors copy into disjoint blocks, both when the
//   context pins them and when it hands on released ones; a cursor takes the
//   kept block of its own size when blocks of two sizes are kept.
// - A block whose release synchronization fails is freed and never handed
//   on: the next cursor pins anew.
// - A release completes and keeps its block while every host allocation
//   fails. A release whose synchronization and free fail completes and
//   quarantines its block whichever host allocation fails, and a context
//   destroyed while the free of its kept block fails frees it whichever host
//   allocation fails.
// - The region-pair cursor, the point-region nearest cursor and
//   cugeo_geometry_cuda_evaluate_region_pairs_device return their block exactly once, on
//   success and when they fail after taking it: a stale identity, a host
//   budget that admits the mirror but not the cursor, mixed SRIDs. A block a
//   failed call pinned is freed with it and its charge returned; a block it
//   took goes back to the context. A call with no host room for its mirror
//   is refused before it pins one.
// - Kept blocks count in cugeo_geometry_cuda_context_get_memory_info's host reservation
//   and its peak until the context is destroyed, which frees every block
//   once. A replaced block takes its charge with it: the reservation equals
//   that of a new context that ran only the last call.
// - The context keeps no more blocks than mirrors were live at once, each
//   the size of a mirror it pinned, within host_output_bytes.
// - A context's kept blocks never cause a host-budget refusal or a refused
//   pin in that context: two pieces of work that each succeed alone under a
//   host budget succeed in turn on one context under it, and a pin refused
//   for exhausted page-locked memory is retried after the kept blocks are
//   freed.
// Every cursor and call result equals the exact CPU reference.
// Does not own: a context with a pinned allocator (pinned_allocator.cpp).
#include "point_region_nearest_fixture.hpp"
#include "region_pair_cursor_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/copy_recorder.hpp"

#include "cugeo/geometry/cuda/cuda_interop/geometry_operations.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <new>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>

namespace {

std::mutex blocks_mutex;
// Provider blocks pinned and not yet freed, by address.
std::map<void*, size_t> live_blocks;
uint64_t pinned_blocks = 0, freed_blocks = 0, foreign_frees = 0;
std::atomic<bool> fail_stream_sync{false};
std::atomic<uint64_t> failed_stream_syncs{0};
// When set, cudaFreeHost frees the block and then reports an error.
std::atomic<bool> fail_host_free{false};
std::atomic<uint64_t> failed_host_frees{0};
// The provider blocks page-locked memory holds; cudaHostAlloc reports it
// exhausted beyond them.
std::atomic<uint64_t> pinned_capacity{UINT64_MAX};
std::atomic<uint64_t> refused_pins{0};
// On a thread, operator new succeeds allocations_left more times, then
// fails; allocations counts the ones it made.
thread_local uint64_t allocations_left = UINT64_MAX;
thread_local uint64_t allocations = 0;

}  // namespace

void* operator new(std::size_t bytes) {
    if (!allocations_left) throw std::bad_alloc();
    void* block = std::malloc(bytes ? bytes : 1);
    if (!block) throw std::bad_alloc();
    if (allocations_left != UINT64_MAX) --allocations_left;
    ++allocations;
    return block;
}
void operator delete(void* block) noexcept { std::free(block); }
void operator delete(void* block, std::size_t) noexcept { std::free(block); }

extern "C" cudaError_t cudaHostAlloc(void** pointer, size_t bytes, unsigned int flags) {
    using Function = cudaError_t (*)(void**, size_t, unsigned int);
    static auto const next = cugeo::geometry::cuda::test_support::next_symbol<Function>("cudaHostAlloc");
    {
        std::lock_guard<std::mutex> lock(blocks_mutex);
        if (live_blocks.size() >= pinned_capacity.load()) {
            ++refused_pins;
            return cudaErrorMemoryAllocation;
        }
    }
    auto const status = next(pointer, bytes, flags);
    if (status == cudaSuccess) {
        std::lock_guard<std::mutex> lock(blocks_mutex);
        live_blocks.emplace(*pointer, bytes);
        ++pinned_blocks;
    }
    return status;
}

extern "C" cudaError_t cudaFreeHost(void* pointer) {
    using Function = cudaError_t (*)(void*);
    static auto const next = cugeo::geometry::cuda::test_support::next_symbol<Function>("cudaFreeHost");
    {
        std::lock_guard<std::mutex> lock(blocks_mutex);
        auto const found = live_blocks.find(pointer);
        if (found == live_blocks.end()) {
            ++foreign_frees;
            return cudaErrorInvalidValue;
        }
        live_blocks.erase(found);
        ++freed_blocks;
    }
    auto const status = next(pointer);
    if (status == cudaSuccess && fail_host_free.load()) {
        ++failed_host_frees;
        return cudaErrorLaunchFailure;
    }
    return status;
}

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    using Function = cudaError_t (*)(cudaStream_t);
    static auto const next =
        cugeo::geometry::cuda::test_support::next_symbol<Function>("cudaStreamSynchronize");
    auto const status = next(stream);
    if (status == cudaSuccess && fail_stream_sync.load()) {
        ++failed_stream_syncs;
        return cudaErrorLaunchFailure;
    }
    return status;
}

namespace {

namespace rp = region_pair_fixture;

struct Blocks {
    uint64_t pinned = 0, freed = 0, live = 0;
};

Blocks blocks() {
    std::lock_guard<std::mutex> lock(blocks_mutex);
    return {pinned_blocks, freed_blocks, live_blocks.size()};
}

bool live(void* block) {
    std::lock_guard<std::mutex> lock(blocks_mutex);
    return live_blocks.count(block) != 0;
}

// The provider blocks that `work` copies into.
template <class Work>
std::set<void*> copies(Work&& work) {
    std::vector<void const*> destinations;
    {
        cugeo::geometry::cuda::test_support::DeviceToHostDestinations recording;
        work();
        destinations = recording.addresses();
    }
    std::set<void*> into;
    std::lock_guard<std::mutex> lock(blocks_mutex);
    for (auto const* destination : destinations) {
        auto const* at = static_cast<char const*>(destination);
        for (auto const& [block, size] : live_blocks)
            if (at >= static_cast<char const*>(block) && at < static_cast<char const*>(block) + size)
                into.insert(block);
    }
    return into;
}

bool disjoint(std::set<void*> const& a, std::set<void*> const& b) {
    for (auto* block : a)
        if (b.count(block)) return false;
    return true;
}

cugeo_geometry_cuda_context_options options(uint64_t host_output_bytes) {
    auto value = rp::descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.device_ordinal = 0;
    value.owned_device_bytes = 1ull << 30;
    value.host_output_bytes = host_output_bytes;
    value.output_rows = 64;
    value.point_tile = 3;
    value.work_per_launch = 2;
    return value;
}

cugeo_geometry_cuda_memory_info memory(cugeo_geometry_cuda_context* context) {
    auto info = rp::descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    rp::call(cugeo_geometry_cuda_context_get_memory_info(context, &info, &diagnostic), diagnostic,
             "memory info");
    return info;
}

struct Regions {
    rp::HostRegions regions{{
        rp::linestring({{0, 0}, {10, 10}}),
        rp::linestring({{0, 10}, {10, 0}}),
        rp::polygon(rp::rectangle(2, 2, 8, 8)),
        rp::polygon(rp::rectangle(0, 0, 10, 10), {rp::rectangle(3, 3, 7, 7)}),
        rp::linestring({{4, 5}, {6, 5}}),
        rp::linestring({{20, 20}, {21, 21}}),
        rp::null_polygon(),
        rp::empty_polygon(),
    }};
    std::vector<int64_t> keys{1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<uint8_t> validity = std::vector<uint8_t>(8, 1);
    rp::PairBag expected;

    Regions() {
        auto const rows = regions.rows.size();
        for (uint64_t left = 0; left < rows; ++left)
            for (uint64_t right = 0; right < rows; ++right)
                if (keys[left] < keys[right] &&
                    rp::reference_intersects(regions.rows[left], regions.rows[right]))
                    expected.emplace(left, right);
        rp::expect(!expected.empty(), "empty reference");
    }
};

rp::Handles prepared(Regions const& work, uint64_t host_output_bytes = 1ull << 24) {
    rp::Handles handles;
    auto value = options(host_output_bytes);
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    rp::call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&value, &handles.context, &diagnostic), diagnostic,
             "context create");
    rp::upload_and_prepare(handles, work.regions, work.keys, work.validity);
    return handles;
}

cugeo_geometry_cuda_status open_cursor(rp::Handles const& handles, Regions const& work,
                  cugeo_geometry_cuda_region_pair_cursor** cursor, bool stale = false) {
    auto request = rp::request(handles.index, work.regions.rows.size());
    if (stale) request.expected_left_identity.hi ^= 1;
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    *cursor = nullptr;
    return cugeo_geometry_cuda_region_pair_cursor_create(handles.context, handles.index, handles.index,
                                           &request, cursor, nullptr, &diagnostic);
}

cugeo_geometry_cuda_region_pair_cursor* opened(rp::Handles const& handles, Regions const& work) {
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    auto const status = open_cursor(handles, work, &cursor);
    rp::expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS && cursor, "cursor create " + std::to_string(status));
    return cursor;
}

void expect_pairs(cugeo_geometry_cuda_region_pair_cursor* cursor, Regions const& work, char const* what) {
    rp::expect(rp::drain(cursor, 7, false) == work.expected,
               std::string(what) + ": pairs differ from the reference");
}

// One cursor created, drained against the reference and released.
void cursor_round(rp::Handles const& handles, Regions const& work, char const* what) {
    auto* cursor = opened(handles, work);
    expect_pairs(cursor, work, what);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
}

// Contract: N cursors created and released one after another pin one block.
void sequential(Regions const& work, uint64_t n) {
    auto const before = blocks();
    {
        auto handles = prepared(work);
        uint64_t retained = 0;
        for (uint64_t i = 0; i < n; ++i) {
            cursor_round(handles, work, "sequential cursor");
            auto const reserved = memory(handles.context).host_reserved_bytes;
            rp::expect(!i || reserved == retained,
                       "a released cursor's block grew the context's reservation");
            retained = reserved;
        }
        auto const during = blocks();
        rp::expect(during.pinned - before.pinned == 1,
                   std::to_string(n) + " cursors in turn pinned " +
                       std::to_string(during.pinned - before.pinned) + " blocks, not 1");
        rp::expect(during.freed == before.freed,
                   "a released block was freed while its context lives");
    }
    auto const after = blocks();
    rp::expect(after.freed - before.freed == 1 && after.live == before.live,
               "context destruction did not free its one block once");
    std::printf("sequential: %llu cursors, 1 block pinned and freed once\n",
                static_cast<unsigned long long>(n));
}

// Contract: live mirrors never share a block.
void concurrent(Regions const& work) {
    auto const before = blocks();
    {
        auto handles = prepared(work);
        for (int round = 0; round < 2; ++round) {
            auto const start = blocks();
            cugeo_geometry_cuda_region_pair_cursor* a = nullptr;
            cugeo_geometry_cuda_region_pair_cursor* b = nullptr;
            auto into_a = copies([&] { a = opened(handles, work); });
            auto into_b = copies([&] { b = opened(handles, work); });
            auto const drained_a = copies([&] { expect_pairs(a, work, "first live cursor"); });
            auto const drained_b = copies([&] { expect_pairs(b, work, "second live cursor"); });
            into_a.insert(drained_a.begin(), drained_a.end());
            into_b.insert(drained_b.begin(), drained_b.end());
            rp::expect(!into_a.empty() && !into_b.empty(),
                       "a live cursor copied into no provider block");
            rp::expect(disjoint(into_a, into_b), "two live cursors copied into one block");
            auto const pinned = blocks().pinned - start.pinned;
            rp::expect(pinned == (round ? 0u : 2u),
                       std::string(round ? "released" : "new") + " blocks: " +
                           std::to_string(pinned) + " pinned for two live cursors");
            cugeo_geometry_cuda_region_pair_cursor_release(a);
            cugeo_geometry_cuda_region_pair_cursor_release(b);
        }
    }
    auto const after = blocks();
    rp::expect(after.pinned - before.pinned == 2 && after.freed - before.freed == 2 &&
                   after.live == before.live,
               "two live cursors' blocks were not each freed once at context destruction");
    std::printf("concurrent: two live cursors, disjoint blocks, both reused\n");
}

// Contract: a block whose release synchronization fails is never handed on.
void quarantine(Regions const& work) {
    auto const before = blocks();
    {
        auto handles = prepared(work);
        auto const idle = memory(handles.context).host_reserved_bytes;
        cursor_round(handles, work, "cursor before the failed fence");
        auto* cursor = opened(handles, work);
        auto const used = copies([&] { expect_pairs(cursor, work, "cursor of the failed fence"); });
        rp::expect(used.size() == 1, "the cursor of the failed fence used one block");
        auto* const block = *used.begin();
        auto const failures = failed_stream_syncs.load();
        fail_stream_sync = true;
        cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        fail_stream_sync = false;
        rp::expect(failed_stream_syncs.load() != failures, "no stream synchronization failed");
        rp::expect(!live(block), "a block whose fence failed was kept");
        rp::expect(memory(handles.context).host_reserved_bytes == idle,
                   "a block whose fence failed stayed charged");
        rp::expect(memory(handles.context).host_kept_bytes == 0,
                   "a block whose fence failed was reported kept");
        auto const pinned = blocks().pinned;
        auto* next = opened(handles, work);
        auto const next_used = copies([&] { expect_pairs(next, work, "cursor after the failed fence"); });
        rp::expect(blocks().pinned == pinned + 1, "the cursor after the failed fence pinned no block");
        rp::expect(!next_used.empty() && live(*next_used.begin()),
                   "the cursor after the failed fence copied into no live block");
        cugeo_geometry_cuda_region_pair_cursor_release(next);
    }
    auto const after = blocks();
    rp::expect(after.freed - before.freed == after.pinned - before.pinned &&
                   after.live == before.live,
               "blocks pinned around a failed fence were not each freed once");
    std::printf("quarantine: the failed fence's block freed, never handed on\n");
}

// Contract: retained blocks count in the reserved host bytes and their peak,
// and host_kept_bytes reports them.
void host_report(Regions const& work) {
    auto handles = prepared(work);
    auto const idle = memory(handles.context);
    auto* cursor = opened(handles, work);
    auto const open = memory(handles.context);
    expect_pairs(cursor, work, "reported cursor");
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    auto const released = memory(handles.context);
    rp::expect(released.host_reserved_bytes > idle.host_reserved_bytes &&
                   released.host_reserved_bytes < open.host_reserved_bytes,
               "a released cursor returned its bookkeeping but not a retained block: idle " +
                   std::to_string(idle.host_reserved_bytes) + ", open " +
                   std::to_string(open.host_reserved_bytes) + ", released " +
                   std::to_string(released.host_reserved_bytes));
    rp::expect(released.host_reserved_peak_bytes >= open.host_reserved_bytes,
               "the reserved peak lost the open cursor");
    rp::expect(idle.host_kept_bytes == 0 && open.host_kept_bytes == 0,
               "a block no released cursor handed back was reported kept");
    rp::expect(released.host_kept_bytes ==
                   released.host_reserved_bytes - idle.host_reserved_bytes,
               "the kept bytes are not the retained block's: kept " +
                   std::to_string(released.host_kept_bytes) + ", retained " +
                   std::to_string(released.host_reserved_bytes - idle.host_reserved_bytes));
    cursor_round(handles, work, "cursor on the retained block");
    auto const again = memory(handles.context);
    rp::expect(again.host_reserved_bytes == released.host_reserved_bytes &&
                   again.host_reserved_peak_bytes == released.host_reserved_peak_bytes &&
                   again.host_kept_bytes == released.host_kept_bytes,
               "a cursor on the retained block changed the reservation, its peak or the "
               "kept bytes");
    std::printf("host report: idle %llu, open %llu, released %llu bytes\n",
                static_cast<unsigned long long>(idle.host_reserved_bytes),
                static_cast<unsigned long long>(open.host_reserved_bytes),
                static_cast<unsigned long long>(released.host_reserved_bytes));
}

// Checks one failure after the mirror: `fail` returns its status. With
// `pooled`, the context already holds a released block, which the failure
// must give back; otherwise the failure pins a block and must free it.
template <class Fail>
void failed_after_mirror(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_status expected, bool pooled,
                         char const* what, Fail&& fail) {
    auto const reserved = memory(context).host_reserved_bytes;
    auto const before = blocks();
    auto const status = fail();
    auto const after = blocks();
    rp::expect(status == expected, std::string(what) + ": status " + std::to_string(status) +
                                       ", expected " + std::to_string(expected));
    if (pooled)
        rp::expect(after.pinned == before.pinned && after.freed == before.freed,
                   std::string(what) + ": a taken block was not given back");
    else
        rp::expect(after.pinned == before.pinned + 1 && after.freed == before.freed + 1,
                   std::string(what) + ": the failure did not pin and free one block");
    rp::expect(memory(context).host_reserved_bytes == reserved,
               std::string(what) + ": the failure changed the host reservation");
}

// Every region-pair cursor teardown: success, release with pages pending,
// cancellation, and a failed creation.
void region_pair_teardown(Regions const& work) {
    auto const before = blocks();
    {
        auto handles = prepared(work);
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        failed_after_mirror(handles.context, CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, false,
                            "stale cursor on a new context", [&] {
                                return open_cursor(handles, work, &cursor, true);
                            });
        rp::expect(!cursor, "a failed cursor was published");
        cursor_round(handles, work, "cursor after a failed creation");
        failed_after_mirror(handles.context, CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, true,
                            "stale cursor on a retained block", [&] {
                                return open_cursor(handles, work, &cursor, true);
                            });
        auto const pinned = blocks().pinned;
        auto* pending = opened(handles, work);
        cugeo_geometry_cuda_region_pair_cursor_release(pending);
        auto* cancelled = opened(handles, work);
        auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
        rp::call(cugeo_geometry_cuda_region_pair_cursor_cancel(cancelled, &diagnostic), diagnostic,
                 "cursor cancel");
        cugeo_geometry_cuda_region_pair_cursor_release(cancelled);
        cursor_round(handles, work, "cursor after cancellation");
        rp::expect(blocks().pinned == pinned, "a teardown did not give its block back");
    }
    auto const after = blocks();
    rp::expect(after.freed - before.freed == after.pinned - before.pinned &&
                   after.live == before.live,
               "region-pair cursor blocks were not each freed once");
    std::printf("region-pair cursor teardown: every block back once\n");
}

// A host budget one byte short of the least at which a cursor succeeds
// fails it after its mirror, which its construction takes before it admits
// its own metadata. `make(budget)` prepares a context with that budget;
// `attempt(handles)` creates a cursor on it, releases it on success and
// returns the status. The search runs between the peak reservation of a
// roomy context after preparation (`low`) and with a cursor created
// (`high`).
template <class Make, class Attempt>
void over_budget(char const* what, uint64_t low, uint64_t high, Make&& make, Attempt&& attempt) {
    auto const succeeds = [&](uint64_t budget) {
        auto handles = make(budget);
        return attempt(handles) == CUGEO_GEOMETRY_CUDA_SUCCESS;
    };
    rp::expect(succeeds(high), std::string(what) + ": the measured budget refused the cursor");
    rp::expect(!succeeds(low), std::string(what) + ": the preparation's budget admitted a cursor");
    while (high - low > 1) {
        auto const middle = low + (high - low) / 2;
        (succeeds(middle) ? high : low) = middle;
    }
    auto const before = blocks();
    {
        auto handles = make(low);
        failed_after_mirror(handles.context, CUGEO_GEOMETRY_CUDA_CAPACITY, false, what,
                            [&] { return attempt(handles); });
    }
    rp::expect(blocks().live == before.live, std::string(what) + ": a block outlived its context");
    std::printf("%s: refused one byte short of %llu, its block pinned and freed\n", what,
                static_cast<unsigned long long>(high));
}

void region_pair_budget(Regions const& work) {
    auto const attempt = [&](rp::Handles const& handles) {
        cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
        auto const status = open_cursor(handles, work, &cursor);
        rp::expect(!status == !!cursor, "a cursor's status and publication disagree");
        if (cursor) cugeo_geometry_cuda_region_pair_cursor_release(cursor);
        return status;
    };
    auto roomy = prepared(work);
    auto const low = memory(roomy.context).host_reserved_peak_bytes;
    auto* cursor = opened(roomy, work);
    auto const high = memory(roomy.context).host_reserved_peak_bytes;
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    over_budget("region-pair cursor over the host budget", low, high,
                [&](uint64_t budget) { return prepared(work, budget); }, attempt);
}

// Every nearest cursor teardown against the brute-force nearest target.
void nearest_teardown() {
    HostPoints const points({{-3, 0}, {8, 0}, {9.5, 4}});
    std::vector<RegionRow> const targets{polygon(rectangle(-1, -1, 1, 1)),
                                         polygon(rectangle(5, -1, 7, 1)),
                                         polygon(rectangle(11, -1, 13, 1))};
    HostRegions const regions(targets);
    std::vector<Row> expected;
    auto const distances = measured(points, targets);
    for (uint64_t query = 0; query < 3; ++query) {
        Row best{query, 0, 0};
        for (uint64_t target = 0; target < 3; ++target) {
            auto const d = distances[query * 3 + target];
            if (!target || d < best.distance) best = {query, target, d};
        }
        expected.push_back(best);
    }
    auto const matches = [&](std::vector<Row> rows) {
        std::sort(rows.begin(), rows.end(), [](Row const& a, Row const& b) {
            return a.query < b.query || (a.query == b.query && a.target < b.target);
        });
        if (rows.size() != expected.size()) return false;
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i].query != expected[i].query || rows[i].target != expected[i].target ||
                rows[i].distance != expected[i].distance)
                return false;
        return true;
    };
    auto const create = [](Handles const& handles, bool stale,
                           cugeo_geometry_cuda_point_region_nearest_cursor** cursor) {
        auto cursor_request = request(handles, 0, 3, 1);
        if (stale) cursor_request.expected_query_identity.hi ^= 1;
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        *cursor = nullptr;
        return cugeo_geometry_cuda_point_region_nearest_cursor_create(handles.context, handles.queries,
                                                        handles.index, &cursor_request, cursor,
                                                        nullptr, &diagnostic);
    };
    auto const nearest_round = [&](Handles const& handles, char const* what) {
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        expect(create(handles, false, &cursor) == CUGEO_GEOMETRY_CUDA_SUCCESS && cursor,
               std::string(what) + ": create");
        expect(matches(drain(cursor, 2, 1ull << 29)),
               std::string(what) + ": nearest rows differ from the brute force");
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
    };
    auto const make = [&](uint64_t budget) {
        return prepare(points, regions, 1ull << 29, 4326, 4326, 1024, 2, budget);
    };
    auto const before = blocks();
    uint64_t low = 0, high = 0;
    {
        auto handles = make(1ull << 24);
        low = memory(handles.context).host_reserved_peak_bytes;
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        failed_after_mirror(handles.context, CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, false,
                            "stale nearest cursor on a new context",
                            [&] { return create(handles, true, &cursor); });
        expect(!cursor, "a stale nearest cursor was published");
        nearest_round(handles, "nearest cursor");
        high = memory(handles.context).host_reserved_peak_bytes;
        auto const pinned = blocks().pinned;
        failed_after_mirror(handles.context, CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, true,
                            "stale nearest cursor on a retained block",
                            [&] { return create(handles, true, &cursor); });
        expect(create(handles, false, &cursor) == CUGEO_GEOMETRY_CUDA_SUCCESS && cursor,
               "nearest create to cancel");
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        call(cugeo_geometry_cuda_point_region_nearest_cursor_cancel(cursor, &diagnostic), diagnostic,
             "nearest cancel");
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        nearest_round(handles, "nearest cursor after cancellation");
        expect(blocks().pinned == pinned, "a nearest teardown did not give its block back");
    }
    over_budget("nearest cursor over the host budget", low, high, make,
                [&](Handles const& handles) {
                    cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
                    auto const status = create(handles, false, &cursor);
                    expect(!status == !!cursor, "a nearest status and publication disagree");
                    if (cursor) cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
                    return status;
                });
    auto const after = blocks();
    expect(after.freed - before.freed == after.pinned - before.pinned &&
               after.live == before.live,
           "nearest cursor blocks were not each freed once");
    std::printf("nearest cursor teardown: every block back once\n");
}

// cugeo_geometry_cuda_evaluate_region_pairs_device over every ordered pair of the rows,
// repeated `copies` times, with maps written on a producer stream the call
// waits for.
struct PairsCall {
    rp::Handles const& handles;
    Regions const& work;
    std::vector<uint64_t> left, right;
    CUcontext previous = nullptr;
    CUstream producer = nullptr;
    CUdeviceptr maps = 0;
    cugeo_geometry_cuda_cuda_region_pairs_desc in = rp::descriptor<cugeo_geometry_cuda_cuda_region_pairs_desc>();

    PairsCall(rp::Handles const& on, Regions const& rows, uint64_t copies = 1)
        : handles(on), work(rows) {
        auto const n = work.regions.rows.size();
        for (uint64_t copy = 0; copy < copies; ++copy)
            for (uint64_t l = 0; l < n; ++l)
                for (uint64_t r = 0; r < n; ++r) {
                    left.push_back(l);
                    right.push_back(r);
                }
        auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
        CUcontext native = nullptr;
        int32_t ordinal = 0;
        rp::call(cugeo_geometry_cuda_context_cuda_identity(handles.context, &native, &ordinal, &diagnostic),
                 diagnostic, "context identity");
        rp::expect(cuCtxGetCurrent(&previous) == CUDA_SUCCESS &&
                       cuCtxSetCurrent(native) == CUDA_SUCCESS,
                   "bind context");
        rp::expect(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS,
                   "producer stream");
        auto const bytes = 8 * left.size();
        rp::expect(cuMemAlloc(&maps, 2 * bytes) == CUDA_SUCCESS, "map alloc");
        rp::expect(cuMemcpyHtoDAsync(maps, left.data(), bytes, producer) == CUDA_SUCCESS &&
                       cuMemcpyHtoDAsync(maps + bytes, right.data(), bytes, producer) ==
                           CUDA_SUCCESS,
                   "map upload");
        in.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        in.count = left.size();
        in.left_rows = reinterpret_cast<uint64_t const*>(maps);
        in.right_rows = reinterpret_cast<uint64_t const*>(maps + bytes);
        in.left_rows_bytes = in.right_rows_bytes = bytes;
        in.cuda_context = native;
        in.producer_stream = producer;
        in.device_ordinal = ordinal;
    }
    ~PairsCall() {
        cuStreamSynchronize(producer);
        cuMemFree(maps);
        cuStreamDestroy(producer);
        cuCtxSetCurrent(previous);
    }
    PairsCall(PairsCall const&) = delete;
    PairsCall& operator=(PairsCall const&) = delete;

    // The call's status against `other` as the right index; its answers,
    // 2 for NULL, into `answers` on success.
    cugeo_geometry_cuda_status evaluate(cugeo_geometry_cuda_index* other, std::vector<uint8_t>* answers) const {
        cugeo_geometry_cuda_result* result = nullptr;
        auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto const status = cugeo_geometry_cuda_evaluate_region_pairs_device(
            handles.context, handles.index, other, &in, &result, nullptr, &diagnostic);
        if (status) {
            rp::expect(!result, "a failed region pair call published a result");
            return status;
        }
        std::vector<uint8_t> values(in.count), validity(in.count);
        rp::call(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(),
                                                 in.count, &diagnostic),
                 diagnostic, "copy booleans");
        cugeo_geometry_cuda_result_release(result);
        answers->resize(in.count);
        for (uint64_t i = 0; i < in.count; ++i) (*answers)[i] = validity[i] ? values[i] != 0 : 2;
        return status;
    }

    void check(char const* what) const {
        std::vector<uint8_t> answers;
        auto const status = evaluate(handles.index, &answers);
        rp::expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS, std::string(what) + ": status " + std::to_string(status));
        for (uint64_t i = 0; i < in.count; ++i) {
            auto const& a = work.regions.rows[left[i]];
            auto const& b = work.regions.rows[right[i]];
            uint8_t const want = a.state == CUGEO_GEOMETRY_CUDA_NULL || b.state == CUGEO_GEOMETRY_CUDA_NULL
                                     ? 2
                                     : rp::reference_intersects(a, b);
            rp::expect(answers[i] == want,
                       std::string(what) + ": pair " + std::to_string(i) + " differs from PostGIS");
        }
    }
};

// The call's block on success and after a mixed SRID failure, which it
// reports once it has read its first counts.
void region_pairs_teardown(Regions const& work) {
    rp::HostRegions const other(work.regions.rows, 3857, 72);
    auto const before = blocks();
    {
        auto handles = prepared(work);
        cugeo_geometry_cuda_geometry* other_geometry = nullptr;
        cugeo_geometry_cuda_index* other_index = nullptr;
        auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
        auto geometry = other.geometry();
        rp::call(cugeo_geometry_cuda_geometry_upload(handles.context, &geometry, &other_geometry, &diagnostic),
                 diagnostic, "other geometry upload");
        auto keys = rp::descriptor<cugeo_geometry_cuda_group_keys>();
        keys.values = work.keys.data();
        keys.validity = work.validity.data();
        keys.rows = work.keys.size();
        keys.version_hi = 102;
        keys.version_lo = 304;
        rp::call(cugeo_geometry_cuda_index_prepare(handles.context, other_geometry, &keys, &other_index,
                                     nullptr, &diagnostic),
                 diagnostic, "other index prepare");
        {
            PairsCall const pairs(handles, work);
            std::vector<uint8_t> unused;
            failed_after_mirror(handles.context, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, false,
                                "mixed SRID pairs on a new context",
                                [&] { return pairs.evaluate(other_index, &unused); });
            auto const pinned = blocks().pinned;
            pairs.check("region pairs");
            rp::expect(blocks().pinned == pinned + 1, "the region pair call pinned no block");
            failed_after_mirror(handles.context, CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, true,
                                "mixed SRID pairs on a retained block",
                                [&] { return pairs.evaluate(other_index, &unused); });
            pairs.check("region pairs after a failure");
            rp::expect(blocks().pinned == pinned + 1,
                       "a region pair call did not give its block back");
        }
        cugeo_geometry_cuda_index_release(other_index);
        cugeo_geometry_cuda_geometry_release(other_geometry);
    }
    auto const after = blocks();
    rp::expect(after.freed - before.freed == after.pinned - before.pinned &&
                   after.live == before.live,
               "region pair call blocks were not each freed once");
    std::printf("region pairs teardown: every block back once\n");
}

// Contract: returning a block to the context allocates nothing, so a release
// completes, and keeps its block, while every host allocation fails. Two live
// cursors released in turn on a new context give the context its first and
// second kept block.
void release_without_allocation(Regions const& work) {
    allocations_left = 0;
    bool armed = false;
    try {
        ::operator delete(::operator new(16));
    } catch (std::bad_alloc const&) {
        armed = true;
    }
    allocations_left = UINT64_MAX;
    rp::expect(armed, "the failing operator new did not fail");
    uint64_t kept = 0;
    {
        auto twice = prepared(work);
        auto* a = opened(twice, work);
        auto* b = opened(twice, work);
        cugeo_geometry_cuda_region_pair_cursor_release(a);
        cugeo_geometry_cuda_region_pair_cursor_release(b);
        kept = memory(twice.context).host_reserved_bytes;
    }
    auto handles = prepared(work);
    auto* a = opened(handles, work);
    auto* b = opened(handles, work);
    expect_pairs(a, work, "first cursor released while allocation fails");
    expect_pairs(b, work, "second cursor released while allocation fails");
    auto const pinned = blocks().pinned;
    allocations_left = 0;
    cugeo_geometry_cuda_region_pair_cursor_release(a);
    cugeo_geometry_cuda_region_pair_cursor_release(b);
    allocations_left = UINT64_MAX;
    rp::expect(memory(handles.context).host_reserved_bytes == kept,
               "releases under failing allocation did not keep their blocks charged");
    a = opened(handles, work);
    b = opened(handles, work);
    expect_pairs(a, work, "first cursor after the failing releases");
    expect_pairs(b, work, "second cursor after the failing releases");
    cugeo_geometry_cuda_region_pair_cursor_release(a);
    cugeo_geometry_cuda_region_pair_cursor_release(b);
    rp::expect(blocks().pinned == pinned,
               "a block released under failing allocation was not handed on");
    std::printf("release without allocation: both blocks kept while operator new fails\n");
}

// Contract: release allocates nothing, so a release whose synchronization
// and free both fail completes and quarantines its block whichever
// allocation would fail: on a new thread, operator new refuses the first, or
// allows the first and refuses the second, or allows two and refuses the
// third, and as many more as a release with allocation allowed made. A
// context destroyed while the free of its kept block fails completes and
// frees the block whichever allocation is refused.
void failed_release_without_allocation(Regions const& work) {
    auto const before = blocks();
    // Runs `teardown` on a new thread, which starts with no thread-local
    // storage that an earlier teardown grew, with `allowed` allocations
    // allowed there; returns the allocations it made.
    auto const on_new_thread = [](uint64_t allowed, auto&& teardown) {
        uint64_t allocated = 0;
        std::thread([&] {
            allocations_left = allowed;
            teardown();
            allocations_left = UINT64_MAX;
            allocated = allocations;
        }).join();
        return allocated;
    };
    {
        auto handles = prepared(work);
        auto const idle = memory(handles.context).host_reserved_bytes;
        auto const failed_release = [&](uint64_t allowed) {
            auto* cursor = opened(handles, work);
            auto const used =
                copies([&] { expect_pairs(cursor, work, "cursor of the failed fence"); });
            rp::expect(used.size() == 1, "the cursor of the failed fence used one block");
            auto* const block = *used.begin();
            auto const syncs = failed_stream_syncs.load();
            auto const frees = failed_host_frees.load();
            fail_stream_sync = true;
            fail_host_free = true;
            auto const allocated =
                on_new_thread(allowed, [&] { cugeo_geometry_cuda_region_pair_cursor_release(cursor); });
            fail_host_free = false;
            fail_stream_sync = false;
            rp::expect(failed_stream_syncs.load() != syncs, "no stream synchronization failed");
            rp::expect(failed_host_frees.load() != frees,
                       "the quarantined block's free did not fail");
            rp::expect(!live(block),
                       "a block whose fence failed under refused allocation was kept");
            rp::expect(memory(handles.context).host_reserved_bytes == idle,
                       "a block whose fence failed under refused allocation stayed charged");
            return allocated;
        };
        auto const allocated = failed_release(UINT64_MAX);
        for (uint64_t allowed = 0; allowed <= std::max<uint64_t>(allocated, 2); ++allowed)
            failed_release(allowed);
        rp::expect(allocated == 0, "a release whose fence failed allocated");
    }
    auto const destroyed = [&](uint64_t allowed) {
        auto handles = prepared(work);
        auto const idle = memory(handles.context).host_reserved_bytes;
        cursor_round(handles, work, "cursor that leaves a kept block");
        rp::expect(memory(handles.context).host_reserved_bytes > idle, "the context kept no block");
        cugeo_geometry_cuda_index_release(handles.index);
        cugeo_geometry_cuda_geometry_release(handles.geometry);
        handles.index = nullptr;
        handles.geometry = nullptr;
        auto const frees = failed_host_frees.load();
        fail_host_free = true;
        auto const allocated =
            on_new_thread(allowed, [&] { cugeo_geometry_cuda_context_release(handles.context); });
        fail_host_free = false;
        handles.context = nullptr;
        rp::expect(failed_host_frees.load() != frees, "no kept block's free failed");
        return allocated;
    };
    auto const allocated = destroyed(UINT64_MAX);
    for (uint64_t allowed = 0; allowed <= std::max<uint64_t>(allocated, 2); ++allowed)
        destroyed(allowed);
    auto const after = blocks();
    rp::expect(after.freed - before.freed == after.pinned - before.pinned && after.live == before.live,
               "a failed release or destruction did not free each block once");
    std::printf("failed release without allocation: every block quarantined or freed\n");
}

// The owned device budget of a prepared context: a context with 16 MiB more
// gives cugeo_geometry_cuda_evaluate_region_pairs_device tiles small enough that a call over
// 2^20 pairs needs a mirror larger than a cursor's.
uint64_t prepared_owned(Regions const& work) {
    auto roomy = prepared(work);
    return memory(roomy.context).owned_device_bytes;
}

rp::Handles budgeted(Regions const& work, uint64_t owned, uint64_t host_output_bytes) {
    rp::Handles handles;
    auto value = options(host_output_bytes);
    value.owned_device_bytes = owned + (16ull << 20);
    value.output_rows = 1ull << 21;
    auto diagnostic = rp::descriptor<cugeo_geometry_cuda_diagnostic>();
    rp::call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&value, &handles.context, &diagnostic), diagnostic,
             "budgeted context create");
    rp::upload_and_prepare(handles, work.regions, work.keys, work.validity);
    return handles;
}

void large_call(rp::Handles const& handles, Regions const& work, char const* what) {
    PairsCall const pairs(handles, work, 1u << 14);
    pairs.check(what);
}

template <class Steps>
uint64_t reserved_after(Regions const& work, uint64_t owned, Steps&& steps) {
    auto handles = budgeted(work, owned, 1ull << 24);
    steps(handles);
    return memory(handles.context).host_reserved_bytes;
}

// Contract: a block that a larger mirror replaces is freed with its charge, and
// a mirror takes a block of its own size: after each call the reservation is
// that of a new context that ran only that call.
void region_pairs_growth(Regions const& work, uint64_t owned) {
    auto const call_only = reserved_after(work, owned, [&](rp::Handles const& handles) {
        large_call(handles, work, "large call on a new context");
    });
    auto const cursor_only = reserved_after(work, owned, [&](rp::Handles const& handles) {
        cursor_round(handles, work, "cursor on a new context");
    });
    auto const before = blocks();
    {
        auto handles = budgeted(work, owned, 1ull << 24);
        cursor_round(handles, work, "cursor before the large call");
        auto const kept = blocks();
        large_call(handles, work, "region pairs over many tiles");
        auto const grown = blocks();
        rp::expect(grown.pinned == kept.pinned + 1 && grown.freed == kept.freed + 1,
                   "a call whose mirror outgrew the kept block did not replace it: pinned " +
                       std::to_string(grown.pinned - kept.pinned) + ", freed " +
                       std::to_string(grown.freed - kept.freed));
        auto const reserved = memory(handles.context).host_reserved_bytes;
        rp::expect(reserved == call_only,
                   "the replaced block kept its charge: reserved " + std::to_string(reserved) +
                       ", a new context that ran only the call " + std::to_string(call_only));
        cursor_round(handles, work, "cursor after the large call");
        auto const shrunk = blocks();
        rp::expect(shrunk.pinned == grown.pinned + 1 && shrunk.freed == grown.freed + 1,
                   "a cursor took a block larger than its mirror");
        rp::expect(memory(handles.context).host_reserved_bytes == cursor_only,
                   "the cursor's reservation differs from a new context's");
    }
    auto const after = blocks();
    rp::expect(after.freed - before.freed == after.pinned - before.pinned &&
                   after.live == before.live,
               "blocks of a grown mirror were not each freed once");
    std::printf("region pairs growth: each replaced block freed with its charge\n");
}

// Contract: a mirror takes the kept block of its own size. A cursor live
// through the large call leaves blocks of two sizes; the next cursor copies
// into the smaller, the one of its size, and pins nothing.
void own_size(Regions const& work, uint64_t owned) {
    auto handles = budgeted(work, owned, 1ull << 24);
    cugeo_geometry_cuda_region_pair_cursor* live_cursor = nullptr;
    auto const small = copies([&] {
        live_cursor = opened(handles, work);
        expect_pairs(live_cursor, work, "cursor live through the large call");
    });
    large_call(handles, work, "large call beside a live cursor");
    cugeo_geometry_cuda_region_pair_cursor_release(live_cursor);
    std::set<size_t> sizes;
    {
        std::lock_guard<std::mutex> lock(blocks_mutex);
        for (auto const& [block, size] : live_blocks) sizes.insert(size);
    }
    rp::expect(small.size() == 1 && sizes.size() == 2, "the context does not keep two sizes");
    auto const reserved = memory(handles.context).host_reserved_bytes;
    auto const pinned = blocks().pinned;
    auto const into = copies([&] { cursor_round(handles, work, "cursor beside two kept sizes"); });
    rp::expect(into == small, "the cursor did not copy into the kept block of its size");
    rp::expect(blocks().pinned == pinned && memory(handles.context).host_reserved_bytes == reserved,
               "a cursor beside two kept sizes pinned or charged a block");
    std::printf("own size: the cursor took the kept block of its size\n");
}

// Contract: the context keeps no more blocks than mirrors were live at once,
// each the size of a mirror it pinned, and every kept byte is charged within
// host_output_bytes.
void kept_bytes_bound(Regions const& work, uint64_t owned) {
    auto handles = budgeted(work, owned, 1ull << 24);
    auto const idle = memory(handles.context).host_reserved_bytes;
    uint64_t peak_live = 0, largest = 0;
    auto const step = [&](char const* what, uint64_t live_mirrors, auto&& run) {
        run();
        peak_live = std::max(peak_live, live_mirrors);
        uint64_t count = 0, bytes = 0, biggest = 0;
        {
            std::lock_guard<std::mutex> lock(blocks_mutex);
            for (auto const& [block, size] : live_blocks) {
                ++count;
                bytes += size;
                biggest = std::max<uint64_t>(biggest, size);
            }
        }
        largest = std::max(largest, biggest);
        auto const info = memory(handles.context);
        auto const state = std::string(what) + ": " + std::to_string(count) + " blocks, " +
                           std::to_string(bytes) + " bytes";
        rp::expect(count <= peak_live,
                   state + ", more than the " + std::to_string(peak_live) + " mirrors once live");
        rp::expect(info.host_reserved_bytes - idle == bytes, state + ", not all charged");
        rp::expect(bytes <= peak_live * largest && info.host_reserved_bytes <= info.host_limit,
                   state + ", beyond the bound");
    };
    step("one cursor", 1, [&] { cursor_round(handles, work, "bounded cursor"); });
    step("then the large call", 1, [&] { large_call(handles, work, "bounded large call"); });
    step("then one cursor", 1, [&] { cursor_round(handles, work, "bounded cursor again"); });
    step("then two live cursors", 2, [&] {
        auto* a = opened(handles, work);
        auto* b = opened(handles, work);
        expect_pairs(a, work, "first bounded live cursor");
        expect_pairs(b, work, "second bounded live cursor");
        cugeo_geometry_cuda_region_pair_cursor_release(a);
        cugeo_geometry_cuda_region_pair_cursor_release(b);
    });
    step("then the large call", 1, [&] { large_call(handles, work, "bounded large call again"); });
    step("then a small call", 1, [&] { PairsCall(handles, work).check("bounded small call"); });
    std::printf("kept bytes: within %llu mirrors of at most %llu bytes\n",
                static_cast<unsigned long long>(peak_live),
                static_cast<unsigned long long>(largest));
}

// Contract: a context's kept blocks never cause a host-budget refusal in that
// context. `first` and `second` each succeed alone on a new context whose
// host budget is the larger of their peak reservations; on one context under
// that budget, they succeed in turn.
template <class Make, class First, class Second>
void in_turn(char const* what, Make&& make, First&& first, Second&& second) {
    auto const peak = [&](auto&& run) {
        auto handles = make(1ull << 24);
        run(handles);
        return memory(handles.context).host_reserved_peak_bytes;
    };
    auto const budget = std::max(peak(first), peak(second));
    auto handles = make(budget);
    first(handles);
    second(handles);
    std::printf("%s: both in turn under %llu host bytes\n", what,
                static_cast<unsigned long long>(budget));
}

void region_pairs_then_cursor(Regions const& work, uint64_t owned) {
    in_turn(
        "large call then cursor",
        [&](uint64_t budget) { return budgeted(work, owned, budget); },
        [&](rp::Handles const& handles) { large_call(handles, work, "large call first"); },
        [&](rp::Handles const& handles) { cursor_round(handles, work, "cursor after it"); });
}

// A nearest cursor over the first three of 512 query points, and an
// Intersects pairs job over all 512 against the first target, whose staging
// charges 8 bytes a point and so outweighs the cursor.
void nearest_then_job() {
    std::vector<PointRow> rows{{-3, 0}, {8, 0}, {9.5, 4}};
    while (rows.size() < 512) rows.push_back({rows.size() % 2 ? 0.25 : 20.0, 0.5});
    HostPoints const points(rows);
    std::vector<RegionRow> const targets{polygon(rectangle(-1, -1, 1, 1)),
                                         polygon(rectangle(5, -1, 7, 1)),
                                         polygon(rectangle(11, -1, 13, 1))};
    HostRegions const regions(targets);
    std::vector<Row> nearest;
    auto const distances = measured(rows, targets);
    for (uint64_t query = 0; query < 3; ++query) {
        Row best{query, 0, 0};
        for (uint64_t target = 0; target < 3; ++target) {
            auto const d = distances[query * 3 + target];
            if (!target || d < best.distance) best = {query, target, d};
        }
        nearest.push_back(best);
    }
    std::vector<uint64_t> const job_targets(rows.size(), 0);
    auto const nearest_round = [&](Handles const& handles) {
        auto cursor_request = request(handles, 0, 3, 1);
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_point_region_nearest_cursor* cursor = nullptr;
        call(cugeo_geometry_cuda_point_region_nearest_cursor_create(handles.context, handles.queries,
                                                      handles.index, &cursor_request, &cursor,
                                                      nullptr, &diagnostic),
             diagnostic, "nearest cursor before the job");
        auto found = drain(cursor, 2, 1ull << 29);
        cugeo_geometry_cuda_point_region_nearest_cursor_release(cursor);
        std::sort(found.begin(), found.end(),
                  [](Row const& a, Row const& b) { return a.query < b.query; });
        expect(found.size() == nearest.size(), "nearest rows differ from the brute force");
        for (size_t i = 0; i < found.size(); ++i)
            expect(found[i].query == nearest[i].query && found[i].target == nearest[i].target &&
                       found[i].distance == nearest[i].distance,
                   "nearest rows differ from the brute force");
    };
    auto const job_round = [&](Handles const& handles) {
        auto pairs_request = descriptor<cugeo_geometry_cuda_pairs_request>();
        pairs_request.operation = CUGEO_GEOMETRY_CUDA_INTERSECTS;
        pairs_request.targets = job_targets.data();
        pairs_request.target_count = job_targets.size();
        auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
        cugeo_geometry_cuda_job* job = nullptr;
        call(cugeo_geometry_cuda_evaluate_pairs_submit(handles.context, handles.queries, handles.regions,
                                         &pairs_request, &job, &diagnostic),
             diagnostic, "pairs job submit");
        call(cugeo_geometry_cuda_job_wait(job, UINT64_MAX, &diagnostic), diagnostic, "pairs job");
        cugeo_geometry_cuda_result* result = nullptr;
        call(cugeo_geometry_cuda_job_get_result(job, &result, &diagnostic), diagnostic, "pairs job result");
        std::vector<uint8_t> values(rows.size()), validity(rows.size());
        call(cugeo_geometry_cuda_result_copy_booleans_host(result, values.data(), validity.data(), rows.size(),
                                             &diagnostic),
             diagnostic, "pairs job booleans");
        cugeo_geometry_cuda_result_release(result);
        cugeo_geometry_cuda_job_release(job);
        for (size_t i = 0; i < rows.size(); ++i) {
            bool const inside = rows[i].x >= -1 && rows[i].x <= 1 && rows[i].y >= -1 &&
                                rows[i].y <= 1;
            expect(validity[i] && (values[i] != 0) == inside,
                   "pairs job row " + std::to_string(i) + " differs from the rectangle");
        }
    };
    in_turn(
        "nearest cursor then pairs job",
        [&](uint64_t budget) {
            return prepare(points, regions, 1ull << 29, 4326, 4326, 1024, 2, budget, rows.size());
        },
        nearest_round, job_round);
}

// Contract: when cudaHostAlloc reports page-locked memory exhausted, the
// context frees its kept blocks and retries before it refuses. Page-locked
// memory holds one provider block while two cursors' blocks are kept, and
// the large call needs a third.
void pinned_pressure(Regions const& work, uint64_t owned) {
    auto const before = blocks();
    {
        auto handles = budgeted(work, owned, 1ull << 24);
        auto* a = opened(handles, work);
        auto* b = opened(handles, work);
        expect_pairs(a, work, "first cursor before the pressure");
        expect_pairs(b, work, "second cursor before the pressure");
        cugeo_geometry_cuda_region_pair_cursor_release(a);
        cugeo_geometry_cuda_region_pair_cursor_release(b);
        auto const kept = blocks();
        auto const refused = refused_pins.load();
        pinned_capacity = 1;
        large_call(handles, work, "large call under page-locked pressure");
        pinned_capacity = UINT64_MAX;
        auto const after = blocks();
        rp::expect(refused_pins.load() != refused, "page-locked memory was never exhausted");
        rp::expect(after.pinned == kept.pinned + 1 && after.freed == kept.freed + 2,
                   "the kept blocks were not freed for the refused pin");
    }
    rp::expect(blocks().live == before.live, "a block outlived its context");
    std::printf("pinned pressure: kept blocks freed, the pin retried\n");
}

// Contract: a call's mirror is admitted against host_output_bytes. With the
// budget a prepared context peaks at, the call is refused CUGEO_GEOMETRY_CUDA_CAPACITY
// before it pins, publishes no result and leaves the reservation as it was.
void region_pairs_refused(Regions const& work) {
    uint64_t budget = 0;
    {
        auto roomy = prepared(work);
        budget = memory(roomy.context).host_reserved_peak_bytes;
    }
    auto handles = prepared(work, budget);
    auto const reserved = memory(handles.context).host_reserved_bytes;
    auto const before = blocks();
    {
        PairsCall const pairs(handles, work);
        std::vector<uint8_t> unused;
        auto const status = pairs.evaluate(handles.index, &unused);
        rp::expect(status == CUGEO_GEOMETRY_CUDA_CAPACITY,
                   "a call with no room for its mirror: status " + std::to_string(status));
    }
    auto const after = blocks();
    rp::expect(after.pinned == before.pinned, "a refused call pinned a block");
    rp::expect(memory(handles.context).host_reserved_bytes == reserved,
               "a refused call changed the host reservation");
    std::printf("region pairs refused: no room for the mirror under %llu host bytes\n",
                static_cast<unsigned long long>(budget));
}

}  // namespace

// With no argument every case runs, as the registered entries run it; a
// case name runs that case alone.
int main(int argc, char** argv) {
    try {
        Regions const work;
        uint64_t owned = 0;
        auto const owned_budget = [&] { return owned ? owned : owned = prepared_owned(work); };
        std::vector<std::pair<std::string, std::function<void()>>> const cases{
            {"sequential",
             [&] {
                 for (uint64_t n : {1u, 2u, 16u}) sequential(work, n);
             }},
            {"concurrent", [&] { concurrent(work); }},
            {"quarantine", [&] { quarantine(work); }},
            {"host_report", [&] { host_report(work); }},
            {"region_pair_teardown", [&] { region_pair_teardown(work); }},
            {"region_pair_budget", [&] { region_pair_budget(work); }},
            {"nearest_teardown", [&] { nearest_teardown(); }},
            {"region_pairs_teardown", [&] { region_pairs_teardown(work); }},
            {"release_without_allocation", [&] { release_without_allocation(work); }},
            {"failed_release_without_allocation", [&] { failed_release_without_allocation(work); }},
            {"region_pairs_refused", [&] { region_pairs_refused(work); }},
            {"region_pairs_growth", [&] { region_pairs_growth(work, owned_budget()); }},
            {"own_size", [&] { own_size(work, owned_budget()); }},
            {"kept_bytes_bound", [&] { kept_bytes_bound(work, owned_budget()); }},
            {"region_pairs_then_cursor", [&] { region_pairs_then_cursor(work, owned_budget()); }},
            {"nearest_then_job", [&] { nearest_then_job(); }},
            {"pinned_pressure", [&] { pinned_pressure(work, owned_budget()); }},
        };
        bool ran = false;
        for (auto const& [name, run] : cases)
            if (argc < 2 || name == argv[1]) {
                run();
                ran = true;
            }
        rp::expect(ran, std::string("no case named ") + (argc < 2 ? "" : argv[1]));
        std::lock_guard<std::mutex> lock(blocks_mutex);
        rp::expect(!foreign_frees, "a block was freed that the provider had not pinned or had freed");
        rp::expect(live_blocks.empty(), "a provider block outlived every context");
    } catch (std::exception const& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    return 0;
}
