// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the test-only attribution of the SDK's CUDA calls to named sites.
// A CallSiteScope reports entering and leaving its site to
// cugeo_geometry_cuda_test_call_site, a weak hook that only a test's preloaded fault
// seam defines (tests/sdk/runtime_faults.cpp), so the seam can fail a call by
// the site that makes it, wherever the code places it. A scope changes no
// behavior: without the hook it reads one null symbol address and nothing
// else.

#include <cstdint>

extern "C" __attribute__((weak, visibility("default"))) void cugeo_geometry_cuda_test_call_site(
    std::uint32_t site, int entered);

namespace cugeo_geometry_cuda::primitives {

// A site is a bit of the seam's mask of the sites a call is made inside.
enum class CallSite : std::uint32_t {
    // packed_str_build_requirements: a packed STR build's size query.
    PackedStrSizeQuery = 0,
    // quadtree build_requirements: a quadtree build's size query.
    QuadtreeSizeQuery = 1,
    // build_context_status: the packed STR build's check of its device,
    // CUDA context and stream.
    PackedStrBuildContext = 2,
    // build_packed_str: the packed STR build.
    PackedStrBuild = 3,
    // The packed STR build's sequence: its bridge call
    // (CUGEO_GEOMETRY_CUDA_PRIMITIVE_SEQUENCE_U64) and nothing else.
    PackedStrSequence = 4,
    // quadtree build_async: the quadtree build.
    QuadtreeBuild = 5,
    // cugeo_geometry_cuda_primitive_query and cugeo_geometry_cuda_primitive_execute.
    Primitive = 6,
    // A batch cursor's requirement query, before or after its build.
    BatchRequirements = 7,
    // cursor_grid_detail::cursor_window_ctas: a cursor window's device query.
    CursorWindow = 8,
    // A batch cursor's start, plan, pages and continuation pages
    // (candidate_index.cpp).
    BatchCursor = 9,
    // packed_str_overlay and quadtree_overlay (candidate_strategy.cpp): an
    // overlay's construction, from its size query to its publication.
    Overlay = 10,
    // The synchronize ~Drain makes for a provider Drain its scope left
    // unretired (cuda_cpp_internal.hpp), whether that scope exits by a
    // failure or normally; its status is discarded.
    UnretiredDrain = 11,
    // region_pair_cursor_create's final synchronize, which retires its Drain.
    CreationSynchronize = 12,
    // lease_release (providers/cuda_cpp.cpp): the release of a device lease,
    // from cugeo_geometry_cuda_device_lease_release or the SDK's own retirement of a lease.
    LeaseRelease = 13,
};

// TEST-ONLY attribution: marks the calls made during its lifetime as `site`'s.
class CallSiteScope {
  public:
    explicit CallSiteScope(CallSite site) noexcept : site_(static_cast<std::uint32_t>(site)) {
        if (cugeo_geometry_cuda_test_call_site) cugeo_geometry_cuda_test_call_site(site_, 1);
    }
    ~CallSiteScope() {
        if (cugeo_geometry_cuda_test_call_site) cugeo_geometry_cuda_test_call_site(site_, 0);
    }
    CallSiteScope(const CallSiteScope&) = delete;
    CallSiteScope& operator=(const CallSiteScope&) = delete;

  private:
    std::uint32_t site_;
};

}  // namespace cugeo_geometry_cuda::primitives
