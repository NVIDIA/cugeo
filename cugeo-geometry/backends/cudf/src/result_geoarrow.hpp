// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "geoarrow_result_schema.hpp"
#include "logical_type_contract.hpp"
#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>

#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail {

// The device buffers of one GEOMETRY_GEOARROW column. `validity` is the
// rows' LSB0 bitmap, null when no row is NULL (null_count 0). offsets[k]
// (k < levels, outermost first) holds offset_entries[k] Int64 entries
// starting at 0: rows + 1 for the first level, 1 + the last entry of level
// k - 1 after it. ordinate_data[j] (j < ordinates; x, y, then z and m as the
// type has them) holds `coordinates` binary64 values: rows for a Point, the
// last entry of the innermost level otherwise. A buffer of zero bytes may be
// null.
struct GeoArrowBuffers final {
  std::uint32_t geometry_type{};
  std::uint64_t rows{};
  void const* validity{};
  std::uint64_t null_count{};
  std::uint32_t levels{};
  std::int64_t const* offsets[3]{};
  std::uint64_t offset_entries[3]{};
  std::uint32_t ordinates{};
  double const* ordinate_data[4]{};
  std::uint64_t coordinates{};

  // The packed host offsets (cugeo_geometry_cudf_result_to_host text_offsets) bytes.
  [[nodiscard]] std::uint64_t offsets_bytes() const noexcept;
  // The packed host ordinates (cugeo_geometry_cudf_result_to_host values) bytes.
  [[nodiscard]] std::uint64_t values_bytes() const noexcept;
};

// One GEOMETRY_GEOARROW result column. Exactly one of `exported` and `owned`
// holds the storage `buffers` name; `allocation_base` and `allocation_bytes`
// are that storage's one allocation (both 0 when it has none).
struct GeoArrowColumn final {
  GeoArrowBuffers buffers{};
  std::uintptr_t allocation_base{};
  std::uint64_t allocation_bytes{};
  std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export> exported;
  std::unique_ptr<rmm::device_buffer> owned;
};

// The column of a CugeoGeometryCuda GEOARROW export with Int64 offsets, which it
// keeps, of `geometry_type`, or of the type the export chose when
// `geometry_type` is 0. A tree that is not that type's GeoArrow array throws
// CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE.
[[nodiscard]] std::unique_ptr<GeoArrowColumn> adopt_geoarrow_export(
  std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export> exported, std::uint32_t geometry_type);

// `rows` NULL rows of `geometry_type` in one allocation from `mr`, written on
// `stream` (zero offsets, zero Point ordinates, a zero validity bitmap).
[[nodiscard]] std::unique_ptr<GeoArrowColumn> null_geoarrow_column(
  std::uint32_t geometry_type, std::uint64_t rows, ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

// `rows` repetitions of the one non-NULL row `one` holds, in one allocation
// from `mr`, written on `stream`; `one` must stay alive until that work
// completes. Offsets and ordinates repeat the row's; no row is NULL.
[[nodiscard]] std::unique_ptr<GeoArrowColumn> repeat_geoarrow_row(
  GeoArrowBuffers const& one, std::uint64_t rows, ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

// The top-level ArrowArray of `buffers`: every node aliases the buffers and,
// through `retain`, holds `owner` until its own release (`release` once per
// node), so a moved descendant keeps the storage. The top node's release
// releases the children still in it.
[[nodiscard]] ArrowArray make_geoarrow_array(GeoArrowBuffers const& buffers, void* owner,
                                             void (*retain)(void*) noexcept,
                                             void (*release)(void*) noexcept);

}
