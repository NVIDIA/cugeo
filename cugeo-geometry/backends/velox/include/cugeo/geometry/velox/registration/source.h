// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: projected native connector plans with explicit physical/semantic fields.
// Does not own: file acquisition, footer interpretation or geometry assurance.
#pragma once
#include <cugeo/geometry/fragment.h>
#include <cugeo/geometry/metadata/geoparquet.h>
#include <velox/core/PlanNode.h>
namespace cugeo::geometry::velox {
struct SourceField {
  std::string sourceName, outputName;
  CuGeoGeometryFragmentField declaration;
};
struct ProjectedSource {
  facebook::velox::core::PlanNodePtr node;
  std::vector<CuGeoGeometryFragmentField> declarations;
  struct GeometryMetadata { uint32_t fieldId; cugeo::geometry::metadata::Column declared; };
  std::vector<GeometryMetadata> geometryMetadata;
};
// The embedding registers a CudfHiveConnector and supplies its splits through
// Task. Declarations are caller evidence; GeoParquet metadata alone does not
// establish valid topology. Names only bind columns, never spatial capability.
ProjectedSource projectedParquetSource(facebook::velox::core::PlanNodeId,
    const std::string& connectorId,const std::vector<SourceField>&,
    const std::vector<cugeo::geometry::metadata::Column>& metadata={});
} // namespace cugeo::geometry::velox
