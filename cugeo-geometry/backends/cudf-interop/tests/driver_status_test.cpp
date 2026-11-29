// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: real Driver error status preservation and runtime_error compatibility.
// Does not own: event cleanup, stream ordering or device memory.
#include "check.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cuda.h>
#include <functional>
#include <stdexcept>
#include <utility>

namespace {
namespace interop = cugeo::geometry::cudf_interop;
using interop_test::require;

void driver_failures_retain_status() {
  require(cuInit(0) == CUDA_SUCCESS, "driver initializes");
  CUdevice device{};
  auto const invalid_device = cuDeviceGet(&device, -1);
  require(invalid_device == CUDA_ERROR_INVALID_DEVICE && static_cast<int>(invalid_device) == 101,
      "driver rejects negative device ordinal");
  bool compatible = false;
  try {
    interop::check_cuda(invalid_device);
  } catch (std::runtime_error const& error) {
    auto const* typed = dynamic_cast<interop::driver_error const*>(&error);
    compatible = typed != nullptr && typed->status() == invalid_device;
  }
  require(compatible, "checked driver failure retains actual CUresult and runtime_error compatibility");
  interop::check_cuda(CUDA_SUCCESS);
}
} // namespace

int main() {
  const std::pair<const char*, std::function<void()>> cases[] = {
      {"driver_failures_retain_status", driver_failures_retain_status},
  };
  return interop_test::run_cases(cases);
}
