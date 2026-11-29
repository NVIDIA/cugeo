// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "spatial_status.hpp"

#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>

#include <chrono>
#include <cstdint>

// The SDK's opaque device lease (cugeo/geometry/cuda/cuda_interop/common.h), declared
// here so this header builds without the CUDA headers, as the descriptor-only
// tests that include it do.
struct cugeo_geometry_cuda_device_lease;

namespace cugeo::geometry::cudf::detail {

// Raises the SDK failures of the cudf-interop owners and page advance as
// StatusError: map_spatial_status of the status (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE for a
// broken provider contract, CUGEO_GEOMETRY_CUDA_SUCCESS), with the SDK's diagnostic message
// or, when it is empty, the subject.
struct ProviderFailure final {
  [[noreturn]] static void raise(cugeo_geometry_cuda_status status,
                                 cugeo_geometry_cuda_diagnostic const& diagnostic,
                                 char const* subject)
  {
    throw_spatial_failure(status, diagnostic, subject);
  }
};

template <typename Handle>
using ProviderHandleOwner =
    cugeo::geometry::cudf_interop::handle_owner<Handle, ProviderFailure>;
template <typename Cursor>
using ProviderCursorOwner =
    cugeo::geometry::cudf_interop::cursor_owner<Cursor, ProviderFailure>;
template <typename Lease>
using ProviderDeviceLeaseOwner =
    cugeo::geometry::cudf_interop::lease_owner<Lease, ProviderFailure>;

// Where a provider lease owner hands a lease whose release failed: the
// borrowing native context's account (NativeContextState::retained_leases()),
// which that context's next execution retries and its retirement ends, or,
// for work outside any native context, cudf-interop's
// retained_device_leases() unowned. It has no default, so every stage
// environment, request and cache that borrows leases names it.
struct RetainedLeases final {
  explicit RetainedLeases(
      cugeo::geometry::cudf_interop::lease_quarantine<cugeo_geometry_cuda_device_lease> value) noexcept
      : quarantine(value) {}
  cugeo::geometry::cudf_interop::lease_quarantine<cugeo_geometry_cuda_device_lease> quarantine;
};

// An empty owner of one device lease borrowed from the linked SDK, raising
// through ProviderFailure. It releases with cugeo_geometry_cuda_device_lease_release, which
// blocks until the borrowing stream finishes (without a wait once it has), and
// hands a lease whose release fails to `retained`, where it stays live in the
// SDK until released again.
[[nodiscard]] ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease> sdk_device_lease(
    RetainedLeases retained);

// cugeo::geometry::cudf_interop::next_pair_page raising through ProviderFailure: a
// cursor left in a state other than ACTIVE by a capacity refusal is
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. next_ms accumulates the time spent advancing,
// including halved retries.
inline cugeo_geometry_cuda_status next_pair_batch(cugeo_geometry_cuda_pair_cursor* cursor,
                                    std::uint64_t& capacity,
                                    cugeo_geometry_cuda_result** batch, cugeo_geometry_cuda_stats& stats,
                                    cugeo_geometry_cuda_diagnostic& diagnostic,
                                    double& next_ms, char const* subject,
                                    bool (*inject_capacity)(void*) noexcept = nullptr,
                                    void* inject_state = nullptr)
{
  auto const started = std::chrono::steady_clock::now();
  struct Elapsed final {
    std::chrono::steady_clock::time_point started;
    double& next_ms;
    ~Elapsed()
    {
      next_ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - started)
                     .count();
    }
  } const elapsed{started, next_ms};
  return cugeo::geometry::cudf_interop::next_pair_page<ProviderFailure>(
      cursor, capacity, batch, &stats, diagnostic, subject, inject_capacity,
      inject_state);
}

}
