// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "result_geoarrow.hpp"
#include "spatial_memory_snapshot.hpp"

#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// Exactly one of `owned`, `adopted` and `geoarrow` is set. An adopted export
// is a WKB array with Int64 offsets; its storage, and that of a GeoArrow
// column's export, is CugeoGeometryCuda's, charged to the context's spatial budget,
// and is freed when the export is released, without ordering after any
// stream: every reader must have completed by then.
struct ResultColumn final {
  std::unique_ptr<::cudf::column> owned;
  std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export> adopted;
  std::unique_ptr<GeoArrowColumn> geoarrow;
  // The SRID a geometry column's rows carry (0 for a geometry with no row)
  // when its field's metadata SRID comes from the rows;
  // 0 otherwise.
  std::int32_t srid{};

  [[nodiscard]] cugeo::geometry::cudf_interop::geometry_export* spatial_export() const noexcept {
    if (adopted != nullptr) return adopted.get();
    return geoarrow == nullptr ? nullptr : geoarrow->exported.get();
  }

  // A GeoArrow column's view is a placeholder STRUCT of its rows with no
  // children and no buffer: libcudf carries the table, and the column's
  // buffers are published from `geoarrow`. An adopted export with an empty
  // payload has no chars pointer, as a libcudf column's empty chars buffer
  // has none.
  [[nodiscard]] ::cudf::column_view view() const {
    if (owned != nullptr) return owned->view();
    if (geoarrow != nullptr) {
      return ::cudf::column_view{::cudf::data_type{::cudf::type_id::STRUCT},
                               static_cast<::cudf::size_type>(geoarrow->buffers.rows), nullptr,
                               nullptr, 0};
    }
    auto const view =
        cugeo::geometry::cudf_interop::export_wkb_view(adopted->array(), ::cudf::type_id::INT64);
    if (adopted->info().payload_bytes != 0) return view;
    return ::cudf::column_view{view.type(),       view.size(), nullptr,       view.null_mask(),
                             view.null_count(), 0,           {view.child(0)}};
  }
  // The device storage a CugeoGeometryCuda export holds (cugeo_geometry_cuda_geometry_export_info
  // allocation_bytes); zero for a column the result allocated.
  [[nodiscard]] std::uint64_t adopted_bytes() const noexcept {
    auto const* exported = spatial_export();
    return exported == nullptr ? 0 : exported->info().allocation_bytes;
  }
};

// The memory of a CugeoGeometryCuda context; false when it cannot be read.
using SpatialMemorySnapshotFn = bool (*)(cugeo_geometry_cuda_context*, spatial_memory_info_snapshot*) noexcept;

[[nodiscard]] inline bool read_spatial_memory(cugeo_geometry_cuda_context* context,
                                              spatial_memory_info_snapshot* output) noexcept {
  try {
    *output = spatial_memory(context);
    return true;
  } catch (...) {
    return false;
  }
}

struct ResultColumns final {
  std::vector<ResultColumn> columns;
  ::cudf::size_type rows{};
  // How the spatial charge of the adopted exports is reconciled; a test
  // replaces it.
  SpatialMemorySnapshotFn spatial_snapshot{read_spatial_memory};

  [[nodiscard]] ::cudf::table_view view() const {
    std::vector<::cudf::column_view> views;
    views.reserve(columns.size());
    for (auto const& column : columns) views.push_back(column.view());
    return ::cudf::table_view{views, rows};
  }
  // The CugeoGeometryCuda context every adopted export is charged to; null when
  // every column is owned.
  [[nodiscard]] cugeo_geometry_cuda_context* spatial_context() const noexcept {
    for (auto const& column : columns) {
      if (auto const* exported = column.spatial_export()) return exported->context();
    }
    return nullptr;
  }
  [[nodiscard]] std::uint64_t adopted_bytes() const noexcept {
    std::uint64_t total{};
    for (auto const& column : columns) total += column.adopted_bytes();
    return total;
  }
  // Releases every adopted export and returns the adopted bytes of those
  // whose roots the release left released. The exports keep their
  // CugeoGeometryCuda context alive only until they are released, so a caller that
  // reads the context afterwards holds it some other way.
  [[nodiscard]] std::uint64_t release_adopted() noexcept {
    std::uint64_t released{};
    for (auto& column : columns) {
      auto* exported = column.spatial_export();
      if (exported == nullptr) continue;
      auto const bytes = column.adopted_bytes();
      if (exported->reset()) released += bytes;
    }
    return released;
  }
};

// Every column of `table`, owned.
[[nodiscard]] inline std::unique_ptr<ResultColumns> owned_result_columns(
    std::unique_ptr<::cudf::table> table) {
  auto result = std::make_unique<ResultColumns>();
  result->rows = table->num_rows();
  for (auto& column : table->release()) result->columns.push_back({std::move(column), nullptr, nullptr});
  return result;
}

}
