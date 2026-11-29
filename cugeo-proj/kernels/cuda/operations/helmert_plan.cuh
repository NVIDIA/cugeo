// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Interface between the Helmert host plan (helmert_plan.cu) and the Helmert
// device artifact (helmert.cu): shared plan-domain constants, public error
// reporting, and host plan and IO validation.
#pragma once

#include "cugeo/proj/helmert.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kArcsecondsToRadians = kPi / (180.0 * 3600.0);
constexpr double kPpmToFactor = 1.0e-6;
constexpr double kMaximumSmallAngleRadians = 0.01;
constexpr double kMinimumScaleFactor = 0.5;
constexpr double kMaximumScaleFactor = 2.0;

void clear_public_error(cugeo_proj_error* error) {
  if (error == nullptr) return;
  error->code = CUGEO_PROJ_SUCCESS;
  error->message[0] = '\0';
}

cugeo_proj_error_code public_error(cugeo_proj_error* error,
                                cugeo_proj_error_code code,
                                const char* message) {
  if (error != nullptr) {
    error->code = static_cast<uint32_t>(code);
    if (error->abi_size == sizeof(cugeo_proj_error)) {
      std::snprintf(error->message, sizeof(error->message), "%s", message);
    }
  }
  return code;
}

}  // namespace

namespace cugeo_proj_helmert {

// True when `p` is a self-consistent argument layout version 1 plan: method,
// convention, and epoch mode agree; units are the registered units; both
// ellipsoids, all domains, and the effective parameters at every admissible
// epoch are finite and in range.
bool valid_plan(const cugeo_proj_helmert_plan_v1& p);

// True when `io` is valid for `p`: ABI sizes, buffer and status extents,
// fp64 alignment, the arity of `p`, validity bitmaps with output word
// padding, and no overlap between buffers other than exact in-place numeric
// and validity layouts.
bool valid_io(const cugeo_proj_helmert_plan_v1& p,
              const cugeo_proj_helmert_io_v1& io);

// True when a CUDA context is current, a non-null `stream` belongs to it, and
// every device buffer that `p` and `io` reference belongs to it.
bool valid_context(const cugeo_proj_helmert_plan_v1& p,
                   const cugeo_proj_helmert_io_v1& io, cudaStream_t stream);

// True when `plan` is bytewise equal to the plan that
// cugeo_proj_helmert_plan_from_profile_v1_impl builds for a registered
// profile with the same direction, epoch mode, and coordinate epoch.
bool registered_plan_matches(const cugeo_proj_helmert_plan_v1& plan);

}  // namespace cugeo_proj_helmert
