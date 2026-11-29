// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: typed projected TableScan construction against the upstream connector.
// Does not own: decoding, GPU scheduling, JSON interpretation or file reads.
#include <cugeo/geometry/velox/registration/source.h>
#include <cugeo/geometry/velox/registration/schema.h>
#include <velox/connectors/hive/TableHandle.h>
#include <set>
namespace cugeo::geometry::velox {
using namespace facebook::velox;
ProjectedSource projectedParquetSource(core::PlanNodeId id,const std::string& connectorId,
    const std::vector<SourceField>& fields,const std::vector<cugeo::geometry::metadata::Column>& metadata) {
  require(!connectorId.empty(),RefusalClass::UnsupportedMeaning,"Parquet source","the connector identity is empty");
  require(!fields.empty(),RefusalClass::UnsupportedMeaning,"Parquet source","a source projects at least one field");
  std::vector<std::string> names; std::vector<TypePtr> types;
  connector::ColumnHandleMap assignments; ProjectedSource source;
  std::set<uint32_t> ids;
  for (const auto& field:fields) {
    require(!field.sourceName.empty() && !field.outputName.empty(),RefusalClass::UnsupportedMeaning,
        "Parquet source","a source or output field name is empty");
    require(ids.insert(field.declaration.id).second,RefusalClass::UnsupportedMeaning,field.sourceName,
        "the stable source field ID is duplicated");
    auto type=physicalType(field.declaration.kind);
    if (field.declaration.kind==7 && !metadata.empty()) {
      const auto found=std::find_if(metadata.begin(),metadata.end(),
          [&](const auto& column){return column.name==field.sourceName;});
      require(found!=metadata.end(),RefusalClass::MissingCapability,field.sourceName,
          "the projected geometry has no GeoParquet metadata");
      require(found->encoding=="WKB",RefusalClass::MissingCapability,field.sourceName,
          "the geometry encoding is "+found->encoding+", not WKB");
      require(found->axes==cugeo::geometry::metadata::Axes::XY,RefusalClass::UnsupportedMeaning,field.sourceName,
          "the geometry axes differ from the planar XY binding");
      require(found->edges==cugeo::geometry::metadata::Edges::Planar && found->crs==cugeo::geometry::metadata::Crs::Null,
          RefusalClass::UnsupportedMeaning,field.sourceName,
          "the GeoParquet CRS or edges differ from the planar SRID-0 binding");
      require(!found->family_mask || !(found->family_mask & ~field.declaration.family_mask),
          RefusalClass::UnsupportedMeaning,field.sourceName,"the geometry family contradicts the typed binding");
      // Footer declarations retain their own provenance; they do not upgrade
      // the caller's topology assurance or observed payload validity.
      source.geometryMetadata.push_back({field.declaration.id,*found});
    }
    auto handle=std::make_shared<connector::hive::HiveColumnHandle>(field.sourceName,
        connector::hive::HiveColumnHandle::ColumnType::kRegular,type,type);
    require(assignments.emplace(field.outputName,std::move(handle)).second,RefusalClass::UnsupportedMeaning,
        field.outputName,"the source output name is duplicated");
    names.push_back(field.outputName); types.push_back(type); source.declarations.push_back(field.declaration);
  }
  auto type=ROW(std::move(names),std::move(types)); validateSchema(type,source.declarations);
  auto handle=std::make_shared<connector::hive::HiveTableHandle>(connectorId,id,
      common::SubfieldFilters{},nullptr);
  source.node=std::make_shared<core::TableScanNode>(id,std::move(type),handle,assignments);
  return source;
}
} // namespace cugeo::geometry::velox
