// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Counts the device-to-host copies libcugeo_geometry_cuda makes, to check the bytes
// and reads cugeo_geometry_cuda_stats reports (d2h_bytes, scalar_reads) against what the SDK
// copied.
//
// Including this header defines, in front of the CUDA runtime and driver, the
// entry points the SDK imports for a device-to-host copy: cudaMemcpyAsync and
// cudaMemcpy2DAsync with cudaMemcpyDeviceToHost, and cuMemcpyDtoHAsync_v2. The
// definitions are not inline: include it from exactly one translation unit of
// the executable and set ENABLE_EXPORTS on the target, so the library's calls
// bind to them before the CUDA libraries'. Each call is forwarded unchanged
// (next_symbol, driver_symbol).
//
// A copy counts when its caller lies in the SDK image (called_from_sdk): the
// default filter excludes the test image; an anchored executable scopes its
// own setup/oracle calls outside measurement. Host-to-device observations
// are limited to the caller-owned spans registered on the calling thread.
// word_copies counts eight-byte D2H submissions; it is not scalar_reads.
// bytes is the copied size (width * height for the 2D copy); copies is the
// number of calls. Counted at submission on the calling thread, whatever the
// stream; the counters are atomic, so calls from several threads are summed.
// While a DeviceToHostDestinations lives, it also records the destination
// address of each counted copy, in submission order; one may live at a time.
// Copies through other entry points (the synchronous cudaMemcpy and
// cuMemcpyDtoH, cuMemcpyAsync, graph copies) are not seen.
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <array>
#include <initializer_list>
#include <mutex>
#include <vector>

namespace cugeo::geometry::cuda::test_support {

struct DeviceToHostCopies {
    std::uint64_t bytes = 0, copies = 0, word_copies = 0;
    DeviceToHostCopies operator-(const DeviceToHostCopies& earlier) const {
        return {bytes - earlier.bytes, copies - earlier.copies, word_copies - earlier.word_copies};
    }
};

struct HostCopySpan { const void* data; std::uint64_t bytes; };
namespace detail {
inline thread_local std::array<HostCopySpan,3> host_spans{};
inline thread_local DeviceToHostCopies host_copies{};
inline thread_local std::uint64_t download_size = 0;
inline thread_local DeviceToHostCopies sized_downloads{};
inline void note_upload(const void* caller,const void* source,std::uint64_t count) {
    if (!called_from_sdk(caller)) return;
    const auto address=reinterpret_cast<std::uintptr_t>(source);
    for (const auto span:host_spans) {
        const auto begin=reinterpret_cast<std::uintptr_t>(span.data);
        if (span.data && address>=begin && address-begin<=span.bytes && count<=span.bytes-(address-begin)) {
            host_copies.bytes+=count; ++host_copies.copies; return;
        }
    }
}
struct CopyCounters {
    std::atomic<std::uint64_t> bytes{0}, copies{0}, word_copies{0};
    std::mutex mutex;
    std::vector<const void*>* destinations = nullptr;
};
inline CopyCounters& copy_counters() {
    static CopyCounters counters;
    return counters;
}
inline void note_copy(const void* caller, const void* destination, std::uint64_t count) {
    if (!called_from_sdk(caller)) return;
    auto& counters = copy_counters();
    counters.bytes += count;
    ++counters.copies;
    if (count==sizeof(std::uint64_t)) ++counters.word_copies;
    if (download_size && count == download_size) {
        sized_downloads.bytes += count;
        ++sized_downloads.copies;
        if (count == sizeof(std::uint64_t))
            ++sized_downloads.word_copies;
    }
    std::lock_guard<std::mutex> lock(counters.mutex);
    if (counters.destinations) counters.destinations->push_back(destination);
}
}  // namespace detail

// The destinations of the SDK's device-to-host copies submitted during this
// object's life, in submission order.
class DeviceToHostDestinations {
public:
    DeviceToHostDestinations() {
        auto& counters = detail::copy_counters();
        std::lock_guard<std::mutex> lock(counters.mutex);
        counters.destinations = &recorded_;
    }
    ~DeviceToHostDestinations() {
        auto& counters = detail::copy_counters();
        std::lock_guard<std::mutex> lock(counters.mutex);
        counters.destinations = nullptr;
    }
    DeviceToHostDestinations(const DeviceToHostDestinations&) = delete;
    DeviceToHostDestinations& operator=(const DeviceToHostDestinations&) = delete;
    std::vector<const void*> addresses() const {
        std::lock_guard<std::mutex> lock(detail::copy_counters().mutex);
        return recorded_;
    }

private:
    std::vector<const void*> recorded_;
};

// The SDK's device-to-host copies so far; subtract an earlier one to scope a call.
inline DeviceToHostCopies device_to_host_copies() {
    return {detail::copy_counters().bytes.load(), detail::copy_counters().copies.load(),
            detail::copy_counters().word_copies.load()};
}

// Scope observations to SDK packets of this size on the calling thread.
// Zero disables the observation. Every transfer is still forwarded unchanged.
inline void observe_device_downloads(std::uint64_t bytes) {
    detail::download_size = bytes;
    detail::sized_downloads = {};
}
inline DeviceToHostCopies observed_device_downloads() { return detail::sized_downloads; }

// Observe submissions from these caller-owned host spans on the calling thread.
// Empty spans disable observation. Calls continue to forward every argument.
inline void observe_host_uploads(std::initializer_list<HostCopySpan> spans) {
    detail::host_spans={};
    std::size_t i=0;
    for (const auto span:spans) {
        if (i==detail::host_spans.size()) std::abort();
        detail::host_spans[i++]=span;
    }
}
inline DeviceToHostCopies host_to_device_copies() { return detail::host_copies; }

}  // namespace cugeo::geometry::cuda::test_support

extern "C" __attribute__((visibility("default"))) cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                       cudaStream_t stream) {
    static const auto real = cugeo::geometry::cuda::test_support::next_symbol<
        cudaError_t (*)(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t)>("cudaMemcpyAsync");
    if (kind == cudaMemcpyDeviceToHost)
        cugeo::geometry::cuda::test_support::detail::note_copy(__builtin_return_address(0), dst, count);
    if (kind == cudaMemcpyHostToDevice)
        cugeo::geometry::cuda::test_support::detail::note_upload(__builtin_return_address(0), src, count);
    const auto status=real(dst,src,count,kind,stream);
    if (status==cudaSuccess) cugeo::geometry::cuda::test_support::note_enqueue(__builtin_return_address(0),stream);
    return status;
}

extern "C" __attribute__((visibility("default"))) cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width,
                                         size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
    static const auto real = cugeo::geometry::cuda::test_support::next_symbol<
        cudaError_t (*)(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t)>(
        "cudaMemcpy2DAsync");
    if (kind == cudaMemcpyDeviceToHost)
        cugeo::geometry::cuda::test_support::detail::note_copy(__builtin_return_address(0), dst, width * height);
    if (kind == cudaMemcpyHostToDevice)
        cugeo::geometry::cuda::test_support::detail::note_upload(__builtin_return_address(0), src, width * height);
    const auto status=real(dst,dpitch,src,spitch,width,height,kind,stream);
    if (status==cudaSuccess) cugeo::geometry::cuda::test_support::note_enqueue(__builtin_return_address(0),stream);
    return status;
}

extern "C" __attribute__((visibility("default"))) CUresult CUDAAPI cuMemcpyDtoHAsync_v2(void* dst, CUdeviceptr src, size_t count, CUstream stream) {
    static const auto real =
        cugeo::geometry::cuda::test_support::driver_symbol<CUresult(CUDAAPI*)(void*, CUdeviceptr, size_t, CUstream)>(
            "cuMemcpyDtoHAsync_v2");
    cugeo::geometry::cuda::test_support::detail::note_copy(__builtin_return_address(0), dst, count);
    const auto status=real(dst,src,count,stream);
    if (status==CUDA_SUCCESS) cugeo::geometry::cuda::test_support::note_enqueue(__builtin_return_address(0),stream);
    return status;
}

extern "C" __attribute__((visibility("default"))) CUresult CUDAAPI cuMemcpyHtoDAsync_v2(CUdeviceptr dst,const void* src,size_t count,CUstream stream) {
    static const auto real=cugeo::geometry::cuda::test_support::driver_symbol<CUresult(CUDAAPI*)(CUdeviceptr,const void*,size_t,CUstream)>("cuMemcpyHtoDAsync_v2");
    cugeo::geometry::cuda::test_support::detail::note_upload(__builtin_return_address(0),src,count);
    const auto status=real(dst,src,count,stream);
    if (status==CUDA_SUCCESS) cugeo::geometry::cuda::test_support::note_enqueue(__builtin_return_address(0),stream);
    return status;
}
