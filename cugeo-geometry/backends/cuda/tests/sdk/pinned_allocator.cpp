// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cuda_context_options.pinned_allocator: a context given a pinned allocator
// takes every page-locked block of its host staging (the region-pair
// cursor's control mirror) from it and pins nothing itself.
//
// Owns: the cursor's pairs, with and without the allocator, equal to the
// exact CPU Intersects reference; the provider's own cudaHostAlloc calls
// (interposed and counted here) happening without the allocator and never
// with it; every block returned once, at the size and alignment it was lent
// with, before release; release called once, after the last child, and never
// for a failed creation; a refusal failing the cursor with
// CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED without a cudaHostAlloc in its place, and the
// context still usable after it; the first block's check (pageable memory
// refused with CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED naming why, after the block was
// returned; memory registered with cudaHostRegister without the portable flag,
// as a NUMA-node allocator makes it, accepted); without the allocator, the
// provider's own
// cudaHostAlloc failing (interposed) with
// cudaErrorMemoryAllocation failing the cursor with
// CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED and with any other error with
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, publishing no cursor and keeping no reservation, the
// context still usable after either; a mirror whose stream
// synchronization fails (cudaStreamSynchronize interposed to fail) kept, not
// returned, and release then never called; the test frees that block itself
// once the context is gone.
// Does not own: the other cursors' use of the same mirror, or the reuse of
// the blocks the provider pins itself (pinned_mirror_reuse.cpp).
#include "region_pair_cursor_fixture.hpp"
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace {

using namespace region_pair_fixture;

std::atomic<uint64_t> provider_pins{0};
thread_local bool in_allocator = false;
std::atomic<bool> fail_stream_sync{false};
std::atomic<uint64_t> failed_stream_syncs{0};
std::atomic<int> fail_host_alloc{cudaSuccess};

}  // namespace

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    using Function = cudaError_t (*)(cudaStream_t);
    static auto const next = cugeo::geometry::cuda::test_support::next_symbol<Function>("cudaStreamSynchronize");
    auto const status = next(stream);
    if (status == cudaSuccess && fail_stream_sync.load()) {
        ++failed_stream_syncs;
        return cudaErrorLaunchFailure;
    }
    return status;
}

extern "C" cudaError_t cudaHostAlloc(void** pointer, size_t bytes, unsigned int flags) {
    using Function = cudaError_t (*)(void**, size_t, unsigned int);
    static auto const next = cugeo::geometry::cuda::test_support::next_symbol<Function>("cudaHostAlloc");
    if (in_allocator) return next(pointer, bytes, flags);
    ++provider_pins;
    if (auto const injected = fail_host_alloc.load(); injected != cudaSuccess)
        return static_cast<cudaError_t>(injected);
    return next(pointer, bytes, flags);
}

namespace {

// How the allocator makes its blocks.
enum class Memory {
    pinned,      // cudaHostAlloc, portable and mapped
    registered,  // mmap + cudaHostRegister(mapped), not portable
    pageable,    // aligned_alloc
};

uint64_t mapping_bytes(uint64_t bytes) {
    auto const page = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    return (std::max<uint64_t>(bytes, 1) + page - 1) / page * page;
}

struct PinnedAllocator {
    explicit PinnedAllocator(Memory selected = Memory::pinned) : memory(selected) {}

    Memory memory;
    std::mutex mutex;
    std::map<void*, std::pair<uint64_t, uint64_t>> blocks;
    std::atomic<uint64_t> allocations{0}, deallocations{0}, live{0};
    std::atomic<int> releases{0};
    std::atomic<bool> refuse{false};

    static cugeo_geometry_cuda_status allocate(void* state, uint64_t bytes, uint64_t alignment, void** out) {
        auto& self = *static_cast<PinnedAllocator*>(state);
        if (self.refuse) return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
        void* block = nullptr;
        switch (self.memory) {
            case Memory::pinned: {
                in_allocator = true;
                auto const status =
                    cudaHostAlloc(&block, bytes, cudaHostAllocPortable | cudaHostAllocMapped);
                in_allocator = false;
                if (status != cudaSuccess) return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                break;
            }
            case Memory::registered: {
                auto const length = mapping_bytes(bytes);
                block = mmap(nullptr, length, PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (block == MAP_FAILED) return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                if (cudaHostRegister(block, length, cudaHostRegisterMapped) != cudaSuccess) {
                    munmap(block, length);
                    return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                }
                break;
            }
            case Memory::pageable:
                block = std::aligned_alloc(alignment,
                                           (std::max<uint64_t>(bytes, 1) + alignment - 1) /
                                               alignment * alignment);
                if (!block) return CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
                break;
        }
        expect(reinterpret_cast<uintptr_t>(block) % alignment == 0, "pinned block alignment");
        std::lock_guard<std::mutex> lock(self.mutex);
        self.blocks.emplace(block, std::make_pair(bytes, alignment));
        ++self.allocations;
        self.live += bytes;
        *out = block;
        return CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    static void deallocate(void* state, void* pointer, uint64_t bytes, uint64_t alignment) {
        auto& self = *static_cast<PinnedAllocator*>(state);
        {
            std::lock_guard<std::mutex> lock(self.mutex);
            auto const found = self.blocks.find(pointer);
            expect(found != self.blocks.end() &&
                       found->second == std::make_pair(bytes, alignment),
                   "pinned block returned twice or with another size");
            self.blocks.erase(found);
        }
        self.live -= bytes;
        ++self.deallocations;
        self.free(pointer, bytes);
    }
    static void release(void* state) { ++static_cast<PinnedAllocator*>(state)->releases; }

    // Frees the blocks no context returned, once no context can still use them.
    void reclaim() {
        std::map<void*, std::pair<uint64_t, uint64_t>> kept;
        {
            std::lock_guard<std::mutex> lock(mutex);
            kept.swap(blocks);
        }
        for (auto const& [block, size] : kept) {
            live -= size.first;
            free(block, size.first);
        }
    }

    void free(void* pointer, uint64_t bytes) const {
        switch (memory) {
            case Memory::pinned:
                expect(cudaFreeHost(pointer) == cudaSuccess, "pinned block free");
                break;
            case Memory::registered:
                expect(cudaHostUnregister(pointer) == cudaSuccess, "pinned block unregister");
                munmap(pointer, mapping_bytes(bytes));
                break;
            case Memory::pageable:
                std::free(pointer);
                break;
        }
    }

    cugeo_geometry_cuda_pinned_allocator callbacks() {
        auto value = descriptor<cugeo_geometry_cuda_pinned_allocator>();
        value.user_data = this;
        value.allocate = allocate;
        value.deallocate = deallocate;
        value.release = release;
        return value;
    }
};

cugeo_geometry_cuda_context_options options() {
    auto value = descriptor<cugeo_geometry_cuda_context_options>();
    value.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
    value.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
    value.device_ordinal = 0;
    value.owned_device_bytes = 1ull << 30;

    value.host_output_bytes = 1ull << 24;
    value.output_rows = 64;
    value.point_tile = 3;
    value.work_per_launch = 2;
    return value;
}

cugeo_geometry_cuda_context* create(cugeo_geometry_cuda_pinned_allocator const* pinned) {
    auto value = options();
    value.pinned_allocator = pinned;
    cugeo_geometry_cuda_context* context = nullptr;
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&value, &context, &diagnostic), diagnostic, "context create");
    return context;
}

struct Workload {
    HostRegions regions{{
        linestring({{0, 0}, {10, 10}}),
        linestring({{0, 10}, {10, 0}}),
        polygon(rectangle(2, 2, 8, 8)),
        polygon(rectangle(0, 0, 10, 10), {rectangle(3, 3, 7, 7)}),
        linestring({{4, 5}, {6, 5}}),
        linestring({{20, 20}, {21, 21}}),
        null_polygon(),
        empty_polygon(),
    }};
    PairBag expected;

    Workload() {
        for (uint64_t left = 0; left < regions.rows.size(); ++left)
            for (uint64_t right = 0; right < regions.rows.size(); ++right)
                if (left < right &&
                    reference_intersects(regions.rows[left], regions.rows[right]))
                    expected.emplace(left, right);
        expect(!expected.empty(), "empty reference");
    }
};

cugeo_geometry_cuda_status open_cursor(Handles const& handles, Workload const& work,
                         cugeo_geometry_cuda_region_pair_cursor** cursor, std::string* message = nullptr) {
    auto cursor_request = request(handles.index, work.regions.rows.size());
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const status = cugeo_geometry_cuda_region_pair_cursor_create(
        handles.context, handles.index, handles.index, &cursor_request, cursor, nullptr,
        &diagnostic);
    if (message) *message = diagnostic.message;
    return status;
}

cugeo_geometry_cuda_memory_info memory(cugeo_geometry_cuda_context* context) {
    auto info = descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
    call(cugeo_geometry_cuda_context_get_memory_info(context, &info, &diagnostic), diagnostic, "memory info");
    return info;
}

PairBag pairs(Handles const& handles, Workload const& work) {
    cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
    auto const status = open_cursor(handles, work, &cursor);
    expect(status == CUGEO_GEOMETRY_CUDA_SUCCESS && cursor, "cursor create " + std::to_string(status));
    auto bag = drain(cursor, 7, false);
    cugeo_geometry_cuda_region_pair_cursor_release(cursor);
    return bag;
}

}  // namespace

int main() {
    try {
        Workload const work;
        {
            Handles handles;
            handles.context = create(nullptr);
            upload_and_prepare(handles, work.regions);
            auto const before = provider_pins.load();
            expect(pairs(handles, work) == work.expected, "pairs without an allocator");
            expect(provider_pins.load() > before, "the provider pinned nothing of its own");

            struct Fault {
                cudaError_t injected;
                cugeo_geometry_cuda_status expected;
            };
            for (auto const fault : {Fault{cudaErrorMemoryAllocation, CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED},
                                     Fault{cudaErrorInvalidValue, CUGEO_GEOMETRY_CUDA_DEVICE_ERROR}}) {
                // A new context keeps no released block, so its first cursor
                // pins one.
                Handles faulted;
                faulted.context = create(nullptr);
                upload_and_prepare(faulted, work.regions);
                auto const pins = provider_pins.load();
                auto const before_memory = memory(faulted.context);
                cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
                fail_host_alloc = fault.injected;
                auto const status = open_cursor(faulted, work, &cursor);
                fail_host_alloc = cudaSuccess;
                expect(provider_pins.load() > pins, "the injected cudaHostAlloc failure was not reached");
                expect(status == fault.expected && cursor == nullptr,
                       std::string(cudaGetErrorName(fault.injected)) + " from cudaHostAlloc: status " +
                           std::to_string(status));
                auto const after_memory = memory(faulted.context);
                expect(after_memory.host_reserved_bytes == before_memory.host_reserved_bytes &&
                           after_memory.owned_device_bytes == before_memory.owned_device_bytes,
                       "a failed cursor kept its host or device reservation");
                expect(pairs(faulted, work) == work.expected,
                       std::string("pairs after ") + cudaGetErrorName(fault.injected));
            }
        }
        PinnedAllocator pinned;
        auto const callbacks = pinned.callbacks();
        {
            auto invalid = options();
            invalid.pinned_allocator = &callbacks;
            invalid.flags = 1;
            cugeo_geometry_cuda_context* context = nullptr;
            auto diagnostic = descriptor<cugeo_geometry_cuda_diagnostic>();
            expect(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&invalid, &context, &diagnostic) == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR &&
                       !context,
                   "invalid options accepted");
            expect(pinned.releases.load() == 0, "release called for a failed creation");
        }
        {
            Handles handles;
            handles.context = create(&callbacks);
            upload_and_prepare(handles, work.regions);
            auto const before = provider_pins.load();
            expect(pairs(handles, work) == work.expected, "pairs with the allocator");
            expect(pinned.allocations.load() != 0, "nothing lent by the allocator");
            expect(pinned.live.load() == 0, "a block outlived its cursor");

            pinned.refuse = true;
            cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
            auto const refused = open_cursor(handles, work, &cursor);
            pinned.refuse = false;
            expect(refused == CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED && cursor == nullptr,
                   "refusal status " + std::to_string(refused));
            expect(pairs(handles, work) == work.expected, "pairs after a refusal");
            expect(provider_pins.load() == before, "the provider pinned its own block");
            expect(pinned.releases.load() == 0, "released while the context is live");
        }
        expect(pinned.releases.load() == 1,
               "release calls " + std::to_string(pinned.releases.load()));
        expect(pinned.live.load() == 0 && pinned.blocks.empty(), "blocks never returned");
        {
            PinnedAllocator pageable{Memory::pageable};
            auto const pageable_callbacks = pageable.callbacks();
            Handles handles;
            handles.context = create(&pageable_callbacks);
            upload_and_prepare(handles, work.regions);
            auto const before = provider_pins.load();
            cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
            std::string message;
            auto const refused = open_cursor(handles, work, &cursor, &message);
            expect(refused == CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED && cursor == nullptr,
                   "pageable status " + std::to_string(refused));
            expect(message.find("not page-locked") != std::string::npos,
                   "pageable refusal message: " + message);
            expect(pageable.allocations.load() == 1 && pageable.deallocations.load() == 1 &&
                       pageable.blocks.empty(),
                   "a refused block was not returned");
            expect(provider_pins.load() == before, "the provider pinned in a refused block's place");
        }
        {
            PinnedAllocator registered{Memory::registered};
            auto const registered_callbacks = registered.callbacks();
            {
                Handles handles;
                handles.context = create(&registered_callbacks);
                upload_and_prepare(handles, work.regions);
                expect(pairs(handles, work) == work.expected, "pairs with registered memory");
                expect(registered.allocations.load() != 0, "nothing lent from registered memory");
            }
            expect(registered.releases.load() == 1 && registered.blocks.empty(),
                   "registered blocks never returned");
        }
        {
            PinnedAllocator kept;
            auto const kept_callbacks = kept.callbacks();
            {
                Handles handles;
                handles.context = create(&kept_callbacks);
                upload_and_prepare(handles, work.regions);
                cugeo_geometry_cuda_region_pair_cursor* cursor = nullptr;
                expect(open_cursor(handles, work, &cursor) == CUGEO_GEOMETRY_CUDA_SUCCESS && cursor,
                       "cursor for the failed fence");
                expect(drain(cursor, 7, false) == work.expected, "pairs before the failed fence");
                expect(kept.allocations.load() == 1 && kept.blocks.size() == 1,
                       "one mirror block lent");
                fail_stream_sync = true;
                cugeo_geometry_cuda_region_pair_cursor_release(cursor);
                fail_stream_sync = false;
                expect(failed_stream_syncs.load() != 0, "no stream synchronization failed");
                expect(kept.deallocations.load() == 0 && kept.blocks.size() == 1,
                       "a block returned after its stream synchronization failed");
            }
            expect(kept.releases.load() == 0, "release called with a block kept");
            kept.reclaim();
            std::printf("failed fence: %llu failed synchronizations, block kept, no release\n",
                        static_cast<unsigned long long>(failed_stream_syncs.load()));
        }
        std::printf("pinned allocator: %llu blocks lent, all returned, released once\n",
                    static_cast<unsigned long long>(pinned.allocations.load()));
    } catch (std::exception const& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    return 0;
}
