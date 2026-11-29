// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the process-wide geometry identity sequence.
// Does not own: assurance, SRID or the geometry an identity names.
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <atomic>

namespace cugeo::geometry::cudf_interop {
namespace {
// "cudfintr": keeps interop identities apart from those other minters in the
// process derive.
constexpr uint64_t kNamespace = 0x63756466'696e7472ull;
std::atomic<uint64_t> sequence{0};
} // namespace
cugeo_geometry_cuda_geometry_identity geometry_identity(uint32_t assurance, int32_t srid) noexcept {
  const auto lo = sequence.fetch_add(1, std::memory_order_relaxed) + 1;
  return {kNamespace, lo, kNamespace, lo, assurance, srid, CUGEO_GEOMETRY_CUDA_SRID_UNIFORM};
}
} // namespace cugeo::geometry::cudf_interop
