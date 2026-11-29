// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Symbol lookups for fault seams: interposers that define a CUDA or SDK entry
// point in front of the real one, and tests that drive a seam through the
// control functions it exports.
//
// Each lookup fails closed: when the symbol is absent it prints the name and
// what was looked up to stderr and aborts, so a seam that is not loaded, or
// an interposer with nothing behind it, stops the test instead of passing
// it. A seam proves it intercepted by a count or flag its control functions
// report, which the test asserts; a seam whose effect a passing test cannot
// observe (a delay) also writes a proof file that its runner checks, as
// backends/cuda/cmake/RunLateH2d.cmake does.
//
// Linux only (dlfcn.h, dladdr). C++17.
#include <dlfcn.h>
#include <atomic>
#include <cstdint>

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace cugeo::geometry::cuda::test_support {

namespace detail {
[[noreturn]] inline void missing(const char* lookup, const char* name, const char* hint) {
    std::fprintf(stderr, "FAIL: %s found no definition of %s%s%s\n", lookup, name, hint[0] ? ": " : "", hint);
    std::abort();
}
}  // namespace detail

// The definition of `name` after the calling object in lookup order
// (dlsym(RTLD_NEXT)): what an interposer forwards to.
template <class Function>
Function next_symbol(const char* name) {
    void* symbol = ::dlsym(RTLD_NEXT, name);
    if (!symbol) detail::missing("dlsym(RTLD_NEXT)", name, "");
    return reinterpret_cast<Function>(symbol);
}

// The CUDA driver's definition of `name`, for an interposer of a driver entry
// point: next_symbol's lookup, then libcuda.so.1 opened by name, which a
// process that reaches the driver only through the CUDA runtime loads after
// the interposer. Aborts when neither has it. The opened handle is never
// closed.
template <class Function>
Function driver_symbol(const char* name) {
    if (void* symbol = ::dlsym(RTLD_NEXT, name)) return reinterpret_cast<Function>(symbol);
    static void* const driver = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver) detail::missing("dlsym(RTLD_NEXT)", name, "libcuda.so.1 does not load");
    void* symbol = ::dlsym(driver, name);
    if (!symbol) detail::missing("dlsym(RTLD_NEXT) and libcuda.so.1", name, "");
    return reinterpret_cast<Function>(symbol);
}

// The process-wide definition of a seam's control function
// (dlsym(RTLD_DEFAULT)). `hint` says how the seam is loaded, for the message.
template <class Function>
Function seam_symbol(const char* name, const char* hint = "") {
    void* symbol = ::dlsym(RTLD_DEFAULT, name);
    if (!symbol) detail::missing("dlsym(RTLD_DEFAULT)", name, hint);
    return reinterpret_cast<Function>(symbol);
}

// An optional address in an executable that compiles the SDK sources directly.
// Set before measuring and keep it unchanged through the measured call.
inline std::atomic<const void*> sdk_image_anchor{nullptr};

// Whether the caller belongs to the anchored image, or libcugeo_geometry_cuda when
// no anchor was supplied. Setup and oracle calls in an anchored executable
// must stay outside the measured interval.
inline bool called_from_sdk(const void* return_address) {
    Dl_info info{};
    if (!::dladdr(return_address, &info) || !info.dli_fname) return false;
    if (const auto anchor = sdk_image_anchor.load()) {
        Dl_info image{};
        return ::dladdr(anchor, &image) && info.dli_fbase == image.dli_fbase;
    }
    std::string_view name(info.dli_fname);
    if (const auto slash = name.rfind('/'); slash != std::string_view::npos) name.remove_prefix(slash + 1);
    constexpr std::string_view sdk_prefix = "libcugeo_geometry_cuda";
    return name.compare(0, sdk_prefix.size(), sdk_prefix) == 0;
}

// Calling-thread SDK submissions shared by copy and stream recorders. A wait
// covers the last enqueue only when it completes successfully on that stream.
struct StreamActivity {
    std::uint64_t sequence=0,last_enqueue=0,last_kernel=0,last_wait=0;
    const void* enqueue_stream=nullptr;
};
inline thread_local StreamActivity stream_activity;
inline void note_enqueue(const void* caller,const void* stream,bool kernel=false) {
    if (!called_from_sdk(caller)) return;
    auto& activity=stream_activity;
    activity.last_enqueue=++activity.sequence;
    activity.enqueue_stream=stream;
    if (kernel) activity.last_kernel=activity.last_enqueue;
}

}  // namespace cugeo::geometry::cuda::test_support
