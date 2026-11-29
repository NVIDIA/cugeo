// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "source_metadata.hpp"
#include "api_boundary.hpp"
#include "logical_type_contract.hpp"
#include "geometry_literal_contract.hpp"
#include "sha256.hpp"
#include <cugeo/geometry/metadata/geoarrow.h>
#include <cstring>

namespace cugeo::geometry::cudf::detail {
void resolve_source_srid(SourceColumnMetadata& value) {
  if (value.geometry_crs_format != CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_POSTGIS_SRID || value.geometry_srid == 0)
    return;
  auto const authority = cugeo::geometry::metadata::postgisAuthority(value.geometry_srid);
  if (!authority || (authority->authority != "EPSG" && authority->authority != "ESRI")) return;
  value.geometry_crs = "\"" + std::string{authority->authority} + ":" + std::to_string(authority->code) + "\"";
  value.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_OTHER;
  value.geometry_crs_format = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_FORMAT_JSON;
}

cugeo_geometry_cudf_digest256 source_type_digest(SourceColumnMetadata const& value) try {
  if (value.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY && value.geometry) {
    auto const axes = value.geometry_axes == 0 ? 15u : geometry_axes_mask(value.geometry_axes);
    auto const digest = canonical_geometry_type_digest(
        value.geometry_family_mask == 0 ? 127u : value.geometry_family_mask,
        axes, true, value.nullable, value.geometry_srid, value.geometry_srid == 0 &&
          value.geometry_crs_state != CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NONE,
        CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY);
    if (digest.has_value()) return *digest;
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "source Geography type metadata");
  }
  if (auto const digest = canonical_value_type_digest(
          value.logical_type, value.decimal_precision, value.decimal_scale,
          value.time_unit, value.timestamp_adjusted_to_utc,
          value.nullable ? 1u : 0u)) {
    return *digest;
  }
  if (value.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      "source logical type metadata");
  }
  auto const data =
      R"({"kind":"Opaque","detail":{"namespace":"parquet","name":"source-type-)" +
      std::to_string(value.source_type) + R"(","version":1}})";
  auto const preimage =
      std::string{R"({"domain":"spatial-execution/value-type","value":{"data":)"} +
      data + R"(,"nullable":)" + (value.nullable ? "true" : "false") + "}}";
  auto const digest = Sha256::hash(preimage);
  cugeo_geometry_cudf_digest256 result{};
  std::memcpy(result.bytes, digest.data(), digest.size());
  return result;
} catch (HostAllocationFailed const&) {
  throw;
} catch (std::bad_alloc const&) {
  throw HostAllocationFailed("source type metadata allocation failed");
}

}
