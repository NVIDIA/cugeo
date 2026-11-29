// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "provider_lifecycle.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>

namespace cudf {
class column_view;
class table;
}

namespace cugeo::geometry::cudf::detail {

// Streamed executions keep selected Point rows past the release of the chunk
// that decoded them. These helpers carry exact XY bits, an SRID label and
// CugeoGeometryCuda row state (CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY, CUGEO_GEOMETRY_CUDA_NONEMPTY) and turn such
// rows back into an XY Point geometry, so spatial computation over the carried
// rows sees exactly the decoded Points.

// Gathers the selected rows of a decoded Point geometry, in selection order,
// into owned columns x (FLOAT64), y (FLOAT64), state (UINT8) and srid (INT32).
// XY bits are
// defined only for NONEMPTY rows. `rows` is a device span of `count` row IDs
// ordered on `stream`; CugeoGeometryCuda validates each against the geometry extent.
[[nodiscard]] std::unique_ptr<::cudf::table> gather_point_rows(
    cugeo_geometry_cuda_context* spatial_context, cugeo_geometry_cuda_geometry* points,
    std::uint64_t const* rows, std::uint64_t count, CUcontext cuda_context,
    std::int32_t device_ordinal, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource,
    cugeo::geometry::cudf_interop::lease_quarantine<cugeo_geometry_cuda_device_lease> quarantine);

// An XY Point geometry in provider-owned CugeoGeometryCuda storage, filled from
// x/y/state columns of equal length (cugeo_geometry_cuda_geometry_fill_device): row i has
// state state[i] and, when NONEMPTY, the exact XY bits x[i], y[i]. CugeoGeometryCuda
// validates the rows on the GPU; a state outside NULL/EMPTY/NONEMPTY is
// CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, and a NONEMPTY row keeps any XY, NaN and infinities
// included. The input columns,
// on `cuda_context` and ordered on `stream`, may be released once the
// constructor returns. A PER_VALUE identity requires srid, one INT32 label
// per row; a UNIFORM identity requires no label column.
class PointRowGeometry final {
 public:
  PointRowGeometry(cugeo_geometry_cuda_context* spatial_context, ::cudf::column_view const& x,
                   ::cudf::column_view const& y, ::cudf::column_view const& state,
                   ::cudf::column_view const* srid,
                   cugeo_geometry_cuda_geometry_identity identity, CUcontext cuda_context,
                   std::int32_t device_ordinal, ::cuda::stream_ref stream);
  PointRowGeometry(PointRowGeometry const&) = delete;
  PointRowGeometry& operator=(PointRowGeometry const&) = delete;
  ~PointRowGeometry() noexcept;

  [[nodiscard]] cugeo_geometry_cuda_geometry* get() const noexcept { return geometry_; }
  [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }
  [[nodiscard]] cugeo_geometry_cuda_geometry_identity const& identity() const noexcept
  {
    return identity_;
  }

 private:
  cugeo_geometry_cuda_geometry* geometry_{};
  std::uint64_t rows_{};
  cugeo_geometry_cuda_geometry_identity identity_{};
};

// A fresh MISSING-assurance identity for a geometry derived from `basis` (the
// identity of the rows it was built from). `salt` distinguishes derivations of
// one basis. The result is never zero.
[[nodiscard]] cugeo_geometry_cuda_geometry_identity derived_point_identity(
    std::uint64_t basis_hi, std::uint64_t basis_lo, std::uint64_t salt) noexcept;

}
