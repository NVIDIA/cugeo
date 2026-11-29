// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: minting geometry identities unique within the process.
// Does not own: the assurance or SRID an identity carries; the caller's
// declarations decide both.
#pragma once
#include <cugeo/geometry/cuda/api.h>
#include <cstdint>

namespace cugeo::geometry::cudf_interop {
// A new geometry identity with the caller's assurance (CUGEO_GEOMETRY_CUDA_ASSURANCE_*) and
// uniform SRID. No two calls in one process return the same (hi, lo): hi is
// cudf-interop's identity namespace and lo a process-wide sequence.
// assurance_hi and assurance_lo repeat hi and lo, so a VALID declaration is
// bound to this version, as the SDK requires. Thread-safe.
[[nodiscard]] cugeo_geometry_cuda_geometry_identity geometry_identity(uint32_t assurance, int32_t srid) noexcept;
} // namespace cugeo::geometry::cudf_interop
