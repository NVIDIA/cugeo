// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "filegdb_format.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <memory>
#include <string_view>

namespace cugeo::geometry::cudf::detail::filegdb {

struct CatalogTable final {
  std::uint32_t object_id{};
  std::optional<std::string> name;
  std::int32_t format{};
};
struct CatalogItem final {
  std::uint32_t object_id{};
  std::optional<std::string> name, path;
  std::string type;
  std::string feature_dataset() const;
};
struct CatalogState;
struct BindingState;

class Binding final {
public:
  Schema const& schema() const noexcept;
  std::vector<RowSpan> const& rows() const noexcept;
  CatalogItem const& item() const noexcept;
  cugeo_geometry_cudf_identity schema_identity() const noexcept;
  cugeo_geometry_cudf_identity row_identity() const noexcept;
  cugeo_geometry_cudf_identity geometry_identity() const noexcept;
  cugeo_geometry_cudf_identity cache_identity() const noexcept;
  // Borrowed regular table descriptor, valid while this binding is retained.
  int table_descriptor() const noexcept;
  // Root direct-child SpatialReference: positive LatestWKID, then WKID.
  // Codes above 32767 name the GDAL ESRI authority branch, not EPSG.
  // No authority is inferred from WKT; unknown XML layouts name no ID.
  std::optional<std::int32_t> wkid() const;
  // Rechecks the held and named catalog/table/index components. Changes are
  // CUGEO_GEOMETRY_CUDF_IO_ERROR. This is mutation detection, not a transactional snapshot.
  void check_unchanged() const;

private:
  friend class Catalog;
  explicit Binding(std::shared_ptr<BindingState> state) : state_(std::move(state)) {}
  std::shared_ptr<BindingState> state_;
};

class Catalog final {
public:
  // Host-only discovery holds both catalog table/index pairs until the last
  // catalog or binding copy is released. The directory path is resolved once.
  // Unusable/NULL names and paths are absent metadata. Unselected user tables
  // are not opened. Names are exact UTF-8 catalog names, never aliases.
  // I/O/structural errors are CUGEO_GEOMETRY_CUDF_IO_ERROR; unknown layouts are
  // CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE; host exhaustion raises HostAllocationFailed.
  explicit Catalog(std::string_view directory);
  std::vector<CatalogTable> const& tables() const noexcept;
  std::vector<CatalogItem> const& items() const noexcept;
  // Empty/missing/ambiguous names are CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT; unsupported
  // selected storage is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE; unusable selected item/parent
  // metadata or changed components are CUGEO_GEOMETRY_CUDF_IO_ERROR. Unknown geometry and
  // Raster attributes retain metadata; their demanding owner decides support.
  // Each call mints distinct schema, row and cache identities, and a geometry
  // identity only for a spatial binding (otherwise zero). Copies retain one
  // binding's identities and components. Host exhaustion is HostAllocationFailed.
  Binding bind(std::string_view name) const;
  void check_unchanged() const;

private:
  std::shared_ptr<CatalogState> state_;
};

}
