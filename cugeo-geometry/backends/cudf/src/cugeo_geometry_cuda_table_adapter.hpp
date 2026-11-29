// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "table_validation.hpp"
#include "verified_geometry.hpp"

#include <cuda.h>

#include <memory>
#include <string_view>

namespace cugeo::geometry::cudf::detail {

struct CugeoGeometryCudaGeometryObservation final {
  std::uint32_t provider{};
  std::uint32_t profile{};
  std::uint32_t kind{};
  std::uint64_t rows{};
  std::uint32_t family_mask{};
  std::uint32_t axes_mask{};
  std::uint32_t allocation_evidence{};
  cugeo_geometry_cudf_identity identity{};
  std::uint64_t assurance_hi{};
  std::uint64_t assurance_lo{};
  std::uint32_t assurance{};
  std::int32_t srid{};
  std::uint8_t srid_mode{};
};

inline constexpr std::uint32_t kGeometryRowStateEncodingU8 = 1;
inline constexpr std::uint8_t kGeometryRowStateNull = 0;
inline constexpr std::uint8_t kGeometryRowStateEmpty = 1;
inline constexpr std::uint8_t kGeometryRowStateNonempty = 2;
#if defined(__CUDACC__)
#define CUGEO_GEOMETRY_CUDF_GEOMETRY_STATE_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDF_GEOMETRY_STATE_HD
#endif
[[nodiscard]] CUGEO_GEOMETRY_CUDF_GEOMETRY_STATE_HD constexpr bool geometry_row_state_valid(
    std::uint8_t state) noexcept {
  return state == kGeometryRowStateEmpty ||
         state == kGeometryRowStateNonempty;
}
[[nodiscard]] CUGEO_GEOMETRY_CUDF_GEOMETRY_STATE_HD constexpr bool geometry_row_state_is_null(
    std::uint8_t state) noexcept {
  return state == kGeometryRowStateNull;
}
#undef CUGEO_GEOMETRY_CUDF_GEOMETRY_STATE_HD

// Provider-neutral authenticated row-state view. CugeoGeometryCuda ABI types stay in
// the adapter implementation; execution receives only the exact facts it needs
// to construct a temporary libcudf validity view.
struct GeometryRowStateView final {
  std::uint32_t kind{};
  std::uint32_t provider{};
  std::uint32_t encoding{};
  std::uint64_t length{};
  std::uint64_t bytes{};
  std::uint8_t const* states{};
  CUcontext cuda_context{};
  std::int32_t device_ordinal{-1};
};

// All-valid WHERE mask returned by CugeoGeometryCuda's bounded scalar Polygon vs
// Polygon/MultiPolygon Intersects bridge. The owning lease fences the producer
// against the explicit consumer stream and retains the provider result.
struct LiteralRegionIntersectsMaskView final {
  std::uint64_t length{};
  std::uint8_t const* values{};
  std::uint8_t const* validity{};
  CUcontext cuda_context{};
  std::int32_t device_ordinal{-1};
};

using GeometryLeaseFailureCallback = void (*)(void*) noexcept;
struct GeometryRowStateBorrow;

struct CugeoGeometryCudaImageIdentity final {
  void const* base{};
  std::string_view path{};
};

// Shared by the production dladdr check and host-only mismatch tests.
[[nodiscard]] bool cugeo_geometry_cuda_symbols_share_image(
    CugeoGeometryCudaImageIdentity anchor, CugeoGeometryCudaImageIdentity borrow,
    CugeoGeometryCudaImageIdentity release) noexcept;

using GeometryLeaseAllocationCheckpoint = bool (*)(void*) noexcept;

// Provider-specific injection seam. Opaque handles and normalized evidence
// keep CugeoGeometryCuda C types and entry points inside the adapter implementation.
struct CugeoGeometryCudaAdapterOps final {
  void (*retain)(void*) noexcept;
  void (*release)(void*) noexcept;
  cugeo_geometry_cudf_status (*inspect)(void*, void*,
                          CugeoGeometryCudaGeometryObservation*) noexcept;
  cugeo_geometry_cudf_status (*borrow_row_states)(void*, CUstream, GeometryRowStateView*,
                                    void**) noexcept{};
  cugeo_geometry_cudf_status (*release_row_states)(void*) noexcept{};
  cugeo_geometry_cudf_status (*filter_literal_region_intersects)(
      void*, void*, void*, std::uint64_t, std::uint64_t, std::uint64_t,
      CUstream, LiteralRegionIntersectsMaskView*, void**) noexcept{};
};

struct LiteralRegionIntersectsMaskBorrow;
class LiteralRegionIntersectsMaskLease final {
 public:
  LiteralRegionIntersectsMaskLease(LiteralRegionIntersectsMaskLease const&) = delete;
  LiteralRegionIntersectsMaskLease& operator=(LiteralRegionIntersectsMaskLease const&) = delete;
  LiteralRegionIntersectsMaskLease(LiteralRegionIntersectsMaskLease&&) = delete;
  LiteralRegionIntersectsMaskLease& operator=(LiteralRegionIntersectsMaskLease&&) = delete;
  ~LiteralRegionIntersectsMaskLease() noexcept;

  [[nodiscard]] cugeo_geometry_cudf_status release() noexcept;

 private:
  friend struct LiteralRegionIntersectsMaskBorrow;
  friend LiteralRegionIntersectsMaskBorrow filter_literal_region_intersects(
      VerifiedGeometryField const&, VerifiedGeometryField const&, void*,
      std::uint64_t, std::uint64_t, std::uint64_t, CUcontext, std::int32_t,
      CUstream, CugeoGeometryCudaAdapterOps const&, GeometryLeaseFailureCallback,
      void*);
  LiteralRegionIntersectsMaskLease(CugeoGeometryCudaAdapterOps const&, void*,
                                   GeometryLeaseFailureCallback,
                                   void*) noexcept;
  void adopt(void* token) noexcept { token_ = token; }
  cugeo_geometry_cudf_status (*release_)(void*) noexcept{};
  void* token_{};
  GeometryLeaseFailureCallback on_failure_{};
  void* failure_state_{};
};

struct LiteralRegionIntersectsMaskBorrow final {
  LiteralRegionIntersectsMaskView view{};
  std::unique_ptr<LiteralRegionIntersectsMaskLease> lease;
};

// Move-only owner for one authenticated provider lease. A failed provider
// release remains retryable. Destruction deliberately abandons the opaque
// token only after invoking the supplied fail-closed callback; callers that
// also own dependent buffers keep the wrapper inside a larger quarantine
// closure so those buffers remain live with the token.
class GeometryRowStateLease final {
 public:
  GeometryRowStateLease(GeometryRowStateLease const&) = delete;
  GeometryRowStateLease& operator=(GeometryRowStateLease const&) = delete;
  GeometryRowStateLease(GeometryRowStateLease&&) = delete;
  GeometryRowStateLease& operator=(GeometryRowStateLease&&) = delete;
  ~GeometryRowStateLease() noexcept;

  [[nodiscard]] cugeo_geometry_cudf_status release() noexcept;
  [[nodiscard]] bool live() const noexcept { return token_ != nullptr; }

 private:
  friend struct GeometryRowStateBorrow;
  friend GeometryRowStateBorrow borrow_geometry_row_states(
      VerifiedGeometryFacts const&, std::uintptr_t, CUcontext, std::int32_t,
      CUstream, CugeoGeometryCudaAdapterOps const&, GeometryLeaseFailureCallback,
      void*, GeometryLeaseAllocationCheckpoint, void*);
  GeometryRowStateLease(CugeoGeometryCudaAdapterOps const&, void*,
                        GeometryLeaseFailureCallback, void*) noexcept;
  void adopt(void* token) noexcept { token_ = token; }

  cugeo_geometry_cudf_status (*release_)(void*) noexcept{};
  void* token_{};
  GeometryLeaseFailureCallback on_failure_{};
  void* failure_state_{};
};

struct GeometryRowStateBorrow final {
  GeometryRowStateView view{};
  std::unique_ptr<GeometryRowStateLease> lease;
};

[[nodiscard]] CugeoGeometryCudaAdapterOps const&
real_cugeo_geometry_cuda_adapter_ops() noexcept;

// Borrows and independently reconciles the provider result against the
// already-authenticated field facts plus the exact query CUDA identity. Only
// Point and Polygon v1 sidecars are admitted for this Phase 5 slice.
[[nodiscard]] GeometryRowStateBorrow borrow_geometry_row_states(
    VerifiedGeometryFacts const& facts, std::uintptr_t provider_token,
    CUcontext expected_context, std::int32_t expected_device,
    CUstream consumer_stream, CugeoGeometryCudaAdapterOps const& ops,
    GeometryLeaseFailureCallback on_release_failure = nullptr,
    void* failure_state = nullptr,
    GeometryLeaseAllocationCheckpoint allocation_checkpoint = nullptr,
    void* allocation_state = nullptr);

// Validates only type/layout/context facts here. Row-state-sensitive strict CRS
// behavior remains in CugeoGeometryCuda, where NULL rows can correctly precede the
// CRS check. No SQL text or query identity enters this bridge.
[[nodiscard]] LiteralRegionIntersectsMaskBorrow
filter_literal_region_intersects(
    VerifiedGeometryField const& literal, VerifiedGeometryField const& rows,
    void* child_context, std::uint64_t literal_row, std::uint64_t first_row,
    std::uint64_t row_count, CUcontext expected_context,
    std::int32_t expected_device, CUstream consumer_stream,
    CugeoGeometryCudaAdapterOps const& ops = real_cugeo_geometry_cuda_adapter_ops(),
    GeometryLeaseFailureCallback on_release_failure = nullptr,
    void* failure_state = nullptr);

// Selects the pinned CugeoGeometryCuda adapter, acquires one retain per unique object,
// and returns only provider-independent evidence. The operation must execute
// while the retained primary CUDA context is current.
[[nodiscard]] VerifiedGeometrySet verify_cugeo_geometry_cuda_geometries(
    void* child_context, TablePreflight const& table,
    CugeoGeometryCudaAdapterOps const& ops,
    std::pmr::memory_resource* resource);

}
