// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the helpers shared by the packed STR build translation units:
// requirement layouts, build context check, launch
// sizing, failure/drain/cancellation handling, and the sort-and-pack step
// (packed_str_pack.cu).
// Does not own: traversal (packed_str_cursor.cu, packed_str_batch.cu).

#include "kernel_launch.cuh"
#include "packed_str_internal.cuh"
#include "primitive_status.h"
#include "../primitives/call_site.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace cugeo_geometry_cuda::index::packed_str_build_testing {
// TEST-ONLY. The phases of a build, as phase_mark reports them.
enum class Phase : std::uint32_t {
    validate = 0,  // bounds check, active-row selection and its readback
    keys = 1,      // the leaf packing's sort keys
    sort = 2,      // the leaf packing's radix sorts
    pack = 3,      // the leaf packing's order gathers and the leaves
    levels = 4,    // every parent height: its packing and its nodes
    layout = 5,    // renumbering and the published row gather
    end = 6,       // after the last launch
};
// TEST-ONLY. When set, a build calls it with its stream each time a phase
// starts, before that phase's first submission; keys, sort and pack
// alternate within the leaf packing. Set it only while no build runs; never
// from production code.
inline std::atomic<void (*)(Phase, cudaStream_t)> phase_mark{nullptr};
}  // namespace cugeo_geometry_cuda::index::packed_str_build_testing

namespace cugeo_geometry_cuda::index::packed_str_detail {

inline void mark(packed_str_build_testing::Phase phase, cudaStream_t stream) {
    if (const auto f = packed_str_build_testing::phase_mark.load(std::memory_order_relaxed))
        f(phase, stream);
}

struct RequirementLayouts {
    PackedStrBuildRequirements requirements{};
    std::uint64_t source_bounds = 0;
    std::uint64_t ordered_bounds = 0;
    std::uint64_t order = 0;
    std::uint64_t nodes = 0;
    std::uint64_t children = 0;
    std::uint64_t flags = 0;
    std::uint64_t keys_a = 0;
    std::uint64_t keys_b = 0;
    std::uint64_t values_a = 0;
    std::uint64_t values_b = 0;
    std::uint64_t positions = 0;
    std::uint64_t renumbered = 0;
    std::uint64_t partials = 0;
    std::uint64_t controls = 0;
    std::uint64_t primitive = 0;
    std::uint64_t primitive_bytes = 0;
};

CandidateStatus requirement_layouts(const cugeo_geometry_cuda_primitive_context& context,
                                    std::uint64_t rows,
                                    RequirementLayouts* out);

// Success for a build context of this provider whose device, CUDA context
// and stream are current; BadView for another descriptor or identity;
// DeviceError when a query of the current identity fails.
inline CandidateStatus build_context_status(const cugeo_geometry_cuda_primitive_context& context) {
    const cugeo_geometry_cuda::primitives::CallSiteScope site(cugeo_geometry_cuda::primitives::CallSite::PackedStrBuildContext);
    if (context.struct_size != sizeof(context) || context.abi_version != CUGEO_GEOMETRY_CUDA_PRIMITIVE_ABI ||
        context.provider != CUGEO_GEOMETRY_CUDA_PRIMITIVE_CPP_PROVIDER || context.reserved)
        return CandidateStatus::BadView;
    switch (current_cuda_identity(context.context, context.device, context.stream)) {
        case CudaIdentity::matches: return CandidateStatus::Success;
        case CudaIdentity::failed: return CandidateStatus::DeviceError;
        case CudaIdentity::differs: break;
    }
    return CandidateStatus::BadView;
}

inline unsigned blocks(std::uint64_t count) {
    return static_cast<unsigned>(
        std::min<std::uint64_t>(65535, divide_up(count, 128)));
}

// The build's stream, whether work on it is still pending, and the work the
// build has submitted.
struct BuildDrain {
    cudaStream_t stream = nullptr;
    bool submitted = false;
    CandidateWork* work = nullptr;
    ~BuildDrain() {
        if (submitted) cudaStreamSynchronize(stream);
    }
};

struct BuildFailure {
    CandidateStatus status;
    CandidateDeclineReason decline;
};

// A CUDA API call or device query of the build: memory exhaustion is
// Capacity, any other failure a device error that declines nothing.
inline void check_cuda(cudaError_t status) {
    if (status == cudaSuccess) return;
    const bool exhausted = status == cudaErrorMemoryAllocation;
    throw BuildFailure{
        exhausted ? CandidateStatus::Capacity : CandidateStatus::DeviceError,
        exhausted ? CandidateDeclineReason::Capacity
                  : CandidateDeclineReason::None};
}

// A kernel launch of the build, by the status the launch reports: memory
// exhaustion is Capacity, any other failure the build's own refusal.
inline void check_launch(cudaError_t status) {
    if (status == cudaSuccess) return;
    const bool exhausted = status == cudaErrorMemoryAllocation;
    throw BuildFailure{
        exhausted ? CandidateStatus::Capacity : CandidateStatus::DeviceError,
        exhausted ? CandidateDeclineReason::Capacity
                  : CandidateDeclineReason::ConstructionFailed};
}

// The decline of a failed primitive by its mapped status: Capacity, none for
// a CUDA failure the primitive reports (DeviceError), else ConstructionFailed
// for a request it refuses.
inline CandidateDeclineReason primitive_decline(CandidateStatus mapped) {
    return mapped == CandidateStatus::Capacity      ? CandidateDeclineReason::Capacity
           : mapped == CandidateStatus::DeviceError ? CandidateDeclineReason::None
                                                    : CandidateDeclineReason::ConstructionFailed;
}

inline void check_primitive(BuildDrain& drain, int status) {
    if (!status) {
        ++drain.work->primitive_calls;
        return;
    }
    const auto mapped = primitive_status(status);
    throw BuildFailure{mapped, primitive_decline(mapped)};
}

inline void checkpoint(PackedStrCancellation cancellation) {
    if (cancellation.requested && cancellation.requested(cancellation.state))
        throw BuildFailure{CandidateStatus::Cancelled,
                           CandidateDeclineReason::Cancelled};
}

struct SortBuffers {
    std::uint64_t* keys_a;
    std::uint64_t* keys_b;
    std::uint64_t* values_a;
    std::uint64_t* values_b;
    cugeo_geometry_cuda_primitive_span primitive;
};

// Launches `kernel` through launch_kernel on `ctas` CTAs of `threads`
// threads on the build's stream, counts it, then checks for cancellation.
// Throws BuildFailure, by check_launch, when the runtime refuses the launch.
template <class... Params, class... Args>
void launch(BuildDrain& drain, PackedStrCancellation cancellation,
            void (*kernel)(Params...), unsigned ctas, unsigned threads,
            Args... args) {
    drain.submitted = true;
    check_launch(launch_kernel(kernel, ctas, threads, drain.stream, args...));
    ++drain.work->kernel_launches;
    checkpoint(cancellation);
}

inline void copy_order(cudaStream_t stream, std::uint64_t* destination,
                       const std::uint64_t* source, std::uint64_t count) {
    check_cuda(cudaMemcpyAsync(destination, source, multiply(count, 8),
                               cudaMemcpyDeviceToDevice, stream));
}

// Device-to-host copy on the build's stream; the caller drains it.
inline void read_back(BuildDrain& drain, void* host, const void* device,
                      std::uint64_t bytes) {
    check_cuda(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost,
                               drain.stream));
    drain.submitted = true;
    ++drain.work->scalar_reads;
    drain.work->d2h_bytes += bytes;
}

std::uint64_t* radix_keys(const cugeo_geometry_cuda_primitive_context& context,
                          BuildDrain& drain, std::uint64_t count,
                          std::uint64_t* keys_input,
                          std::uint64_t* keys_output,
                          cugeo_geometry_cuda_primitive_span primitive);

void pack_rows(const cugeo_geometry_cuda_primitive_context& context,
               const CandidateBox* bounds, PackedStrNode* nodes,
               bool node_source, std::uint64_t* base_order,
               std::uint64_t count, std::uint64_t width,
               const SortBuffers& buffers, BuildDrain& drain,
               PackedStrCancellation cancellation);

}  // namespace cugeo_geometry_cuda::index::packed_str_detail
