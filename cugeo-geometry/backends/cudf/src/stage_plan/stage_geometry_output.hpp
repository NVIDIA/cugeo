// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "result_columns.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

// `geometry` at each row of `relation` in the encoding the result field's
// `layout` selects: EWKB for CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, ISO WKB for
// CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, native GeoArrow of the field's `geometry_type`
// (cugeo_geometry_cudf_geometry_type; 0: the rows decide) for
// CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, and for CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB
// native GeoArrow of its Multi geometry_type unless the rows' family mask
// holds the single family that type promotes, ISO WKB then (api.h); the
// column's `geoarrow` is set exactly when it is GeoArrow. A geometry with a
// row per frame row is the CugeoGeometryCuda export itself, adopted without a
// copy; a GeoArrow constant is the export of its row gathered once per frame
// row. Other constants, a NULL
// constant and zero rows are columns allocated from `mr`. Temporaries come
// from env.mr. GeoArrow promotes a LineString row of a MultiLineString type
// and a Polygon row of a MultiPolygon type, at equal axes, to one part. A
// GeoArrow column of undeclared type takes the type its non-NULL rows give,
// or without one its geometry's family and axes masks, a family and its
// Multi family together giving the Multi type. CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE: a row
// of a declared `geometry_type` that is neither that type nor the single
// family it promotes at its axes, and a declared Point over a geometry that
// is not of the Point kind; for an undeclared type, a NULL constant,
// zero rows with no geometry, and rows or masks that hold more than one axes
// set or families other than one family with its Multi family. A row a
// decode rejected that no read of its field evaluated raises that decode's
// error (raise_rejected_rows).
[[nodiscard]] ResultColumn geometry_result_rows(Env& env, Frame const& relation,
                                                GeometryColumn const& geometry,
                                                std::uint32_t layout,
                                                std::uint32_t geometry_type,
                                                rmm::device_async_resource_ref mr);

// The ORDER BY key (CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY) of `geometry` at each
// row of `relation`, a STRING column allocated from `mr`: Int32 offsets when
// the keys hold at most 2^31 - 1 bytes, Int64 offsets past that. A key
// longer than 2^31 - 1 bytes (libcudf's string length) raises
// CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED.
[[nodiscard]] std::unique_ptr<::cudf::column> geometry_order_keys(Env& env, Frame const& relation,
                                                                GeometryColumn const& geometry,
                                                                rmm::device_async_resource_ref mr);

// NULL geometry yields NULL text. Each value is limited to 2^31 - 1 bytes;
// offsets widen to Int64 when the total payload exceeds the Int32 range.
[[nodiscard]] std::unique_ptr<::cudf::column> geometry_text(Env& env, Frame const& relation,
                                                          GeometryColumn const& geometry,
                                                          bool extended, std::uint32_t digits,
                                                          rmm::device_async_resource_ref mr);

// geometry_text of row `row` of `handle` alone, a one-row STRING column
// allocated from env.mr.
[[nodiscard]] std::unique_ptr<::cudf::column> geometry_text_row(Env& env, cugeo_geometry_cuda_geometry* handle,
                                                              std::uint64_t row, bool extended,
                                                              std::uint32_t digits);
// NULL geometry yields NULL WKB. Each value is limited to 2^31 - 1 bytes;
// offsets widen to Int64 when the total payload exceeds the Int32 range.
[[nodiscard]] std::unique_ptr<::cudf::column> geometry_wkb_rows(Env& env, Frame const& relation,
                                                              GeometryColumn const& geometry,
                                                              std::uint32_t flags,
                                                              rmm::device_async_resource_ref mr);

}
