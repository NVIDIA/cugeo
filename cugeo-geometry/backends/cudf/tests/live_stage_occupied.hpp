// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A context's device memory as the C ABI reports it, and an allocation that
// holds all but a given number of the bytes the context may still allocate:
// the live stage tests that run under a device memory limit share them.
#include "live_stage_context.hpp"
#include "native_context_state.hpp"

#include <rmm/device_buffer.hpp>

#include <cstdint>
#include <memory>

namespace {

cugeo_geometry_cudf_device_memory_info device_memory(Context const& context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "device memory %s", diag.message);
  return info;
}

// Holds all but `leave` bytes of what a context may still allocate, through
// its own input resource.
class Occupied final {
 public:
  Occupied(Context const& context, std::uint64_t leave) : context_(context) {
    auto const available = device_memory(context).available_bytes;
    CHECK(available > leave, "available %llu", static_cast<unsigned long long>(available));
    auto& native =
        *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
    CurrentContext current(context.cuda());
    buffer_ = std::make_unique<rmm::device_buffer>(available - leave, ::cuda::stream_ref{cudaStream_t{}},
                                                   native.input_resource());
  }
  Occupied(Occupied const&) = delete;
  Occupied& operator=(Occupied const&) = delete;
  ~Occupied() {
    CurrentContext current(context_.cuda());
    buffer_.reset();
  }

 private:
  Context const& context_;
  std::unique_ptr<rmm::device_buffer> buffer_;
};

}
