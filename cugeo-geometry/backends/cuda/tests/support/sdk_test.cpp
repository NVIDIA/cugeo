// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo_geometry_cuda_test_support's SDK setup helpers: Device owns a
// device allocation of at least its size, frees it on destruction, allocates
// nothing for zero bytes, leaves a moved-from owner null and throws, with the
// runtime's last error cleared, on an allocation the device cannot hold;
// memory() reports a context's owned device and reserved host bytes as an
// upload and a lease change them; options() holds the shared values and
// creates a context whose accounting reports them.
#include "cugeo_geometry_cuda_test_support/sdk.hpp"

#include "../../examples/sample_data.h"
#include "cugeo/geometry/cuda/cuda_interop.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
using cugeo::geometry::cuda::test_support::Device;
using cugeo::geometry::cuda::test_support::memory;
using cugeo::geometry::cuda::test_support::options;

void expect(bool value, const char* what) {
    if (value) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
}
void cuda(cudaError_t status, const char* what) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(status));
    std::exit(1);
}

// The size of the live device allocation holding `pointer`, or 0 when no
// allocation holds it.
std::size_t allocation_bytes(const void* pointer) {
    CUdeviceptr base = 0;
    std::size_t bytes = 0;
    if (cuMemGetAddressRange(&base, &bytes, reinterpret_cast<CUdeviceptr>(pointer)) != CUDA_SUCCESS)
        return 0;
    return bytes;
}

void device_owns_its_allocation() {
    constexpr std::size_t bytes = 3 << 20;
    void* freed = nullptr;
    {
        Device owner(bytes);
        expect(owner.pointer != nullptr, "a nonzero size allocates");
        cudaPointerAttributes attributes{};
        cuda(cudaPointerGetAttributes(&attributes, owner.pointer), "pointer attributes");
        expect(attributes.type == cudaMemoryTypeDevice, "the allocation is device memory");
        expect(allocation_bytes(owner.pointer) >= bytes, "the allocation holds the requested bytes");
        cuda(cudaMemset(owner.pointer, 0x5A, bytes), "the whole allocation is writable");
        freed = owner.pointer;
    }
    expect(allocation_bytes(freed) == 0, "destruction frees the allocation");
    Device empty(0);
    expect(empty.pointer == nullptr, "zero bytes allocate nothing");
}

void device_moves_ownership() {
    Device source(1 << 20);
    void* const pointer = source.pointer;
    Device moved(std::move(source));
    expect(source.pointer == nullptr && moved.pointer == pointer, "a move leaves the source null");
    { Device drained(std::move(moved)); }
    expect(moved.pointer == nullptr && allocation_bytes(pointer) == 0,
           "the last owner frees a moved allocation");
    Device kept(1 << 20), replaced(1 << 20);
    void* const kept_pointer = kept.pointer;
    void* const replaced_pointer = replaced.pointer;
    replaced = std::move(kept);
    expect(kept.pointer == nullptr && replaced.pointer == kept_pointer,
           "move assignment leaves the source null");
    expect(allocation_bytes(replaced_pointer) == 0, "move assignment frees the replaced allocation");
    expect(allocation_bytes(kept_pointer) != 0, "move assignment keeps the moved allocation");
}

void device_refuses_an_impossible_size() {
    bool refused = false;
    try {
        Device impossible(std::numeric_limits<std::size_t>::max() / 2);
    } catch (const std::runtime_error& error) {
        refused = std::string(error.what()).find("cudaErrorMemoryAllocation") != std::string::npos;
    }
    expect(refused, "an impossible size throws naming the CUDA error");
    expect(cudaGetLastError() == cudaSuccess, "the refusal clears the runtime's last error");
}

void options_create_the_shared_context() {
    const auto value = options();
    expect(value.struct_size == sizeof(value),
           "options carry the descriptor envelope");
    expect(value.provider == CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP && value.profile == CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS &&
               value.device_ordinal == 0,
           "options select the cuda-cpp provider, the PostGIS profile and device 0");
    expect(value.owned_device_bytes == 512ull << 20 && value.host_output_bytes == 1ull << 20,
           "options hold the shared byte limits");
    expect(value.output_rows == 1024 && value.point_tile == 3 && value.work_per_launch == 7,
           "options hold the shared rows, tile and launch width");
    auto context = cugeo::geometry::cuda::create_context(value);
    const auto info = memory(context);
    expect(info.provider == CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP && info.device_ordinal == 0,
           "the context runs the selected provider on device 0");
    expect(info.owned_device_limit == value.owned_device_bytes && info.host_limit == value.host_output_bytes,
           "the context reports the options' limits");
}

void memory_reports_the_accounting() {
    sample_data data;
    sample_initialize(&data);
    auto context = cugeo::geometry::cuda::create_context(options());
    const auto empty = memory(context);
    expect(empty.owned_device_bytes == 0 && empty.host_reserved_bytes == 0, "a new context owns nothing");
    auto points = cugeo::geometry::cuda::upload(context, data.point_desc);
    const auto uploaded = memory(context.get());
    expect(uploaded.owned_device_bytes > empty.owned_device_bytes, "an upload charges owned device bytes");
    cudaStream_t consumer = nullptr;
    cuda(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking), "consumer stream");
    auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_device_lease* lease = nullptr;
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_geometry_borrow_row_states_device(points.get(), reinterpret_cast<CUstream>(consumer),
                                                                &view, &lease, &diagnostic),
                        diagnostic);
    expect(memory(context).host_reserved_bytes > uploaded.host_reserved_bytes, "a lease reserves host bytes");
    cugeo::geometry::cuda::check(cugeo_geometry_cuda_device_lease_release(lease, &diagnostic), diagnostic);
    expect(memory(context).host_reserved_bytes == uploaded.host_reserved_bytes, "a released lease returns its host bytes");
    points.reset();
    expect(memory(context).owned_device_bytes == 0, "a released geometry returns its owned bytes");
    cuda(cudaStreamDestroy(consumer), "destroy consumer stream");
    bool refused = false;
    try {
        memory(static_cast<cugeo_geometry_cuda_context*>(nullptr));
    } catch (const cugeo::geometry::cuda::error& error) {
        refused = error.status() != CUGEO_GEOMETRY_CUDA_SUCCESS;
    }
    expect(refused, "memory() throws cugeo::geometry::cuda::error when the query fails");
}

}  // namespace

int main() {
    try {
        device_owns_its_allocation();
        device_moves_ownership();
        device_refuses_an_impossible_size();
        options_create_the_shared_context();
        memory_reports_the_accounting();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::puts("sdk test support: passed");
    return 0;
}
