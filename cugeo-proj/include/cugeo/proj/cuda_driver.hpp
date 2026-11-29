// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/proj/cuda.hpp>

#if __has_include(<cuda.h>)
#include <cuda.h>

namespace cugeo::proj {

[[nodiscard]] inline cuda_context_ref context_ref(CUcontext context) {
  return cuda_context_ref(reinterpret_cast<std::uintptr_t>(context));
}

[[nodiscard]] inline cuda_stream_ref stream_ref(CUstream stream) noexcept {
  return cuda_stream_ref(reinterpret_cast<std::uintptr_t>(stream));
}

}  // namespace cugeo::proj
#endif
