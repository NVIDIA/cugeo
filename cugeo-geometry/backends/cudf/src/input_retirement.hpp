// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device reads finish before an input is released or its producer runs again.

#include "cuda_failure.hpp"

#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

namespace cugeo::geometry::cudf::detail {

// Retires all device work on `stream`, then, with `retained` (the
// execution's retained exports, whose copies run on `stream`), releases the
// owners that work completed, so the producer that runs next is not charged
// for them. The release adds no wait of its own; it runs the owners'
// destructors (stream_retention). Raises as require_cuda(`subject`).
inline void retire_input(::cuda::stream_ref stream, cugeo::geometry::cudf_interop::stream_retention* retained,
                         char const* subject) {
  require_cuda(cudaStreamSynchronize(stream.get()), subject);
  if (retained != nullptr) retained->release_completed();
}

}
