// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: independent file-source occurrence rows, aggregation and TopK oracles.
// Does not own: connector reads, geometry computation or production selection.
#include <cugeo/geometry/velox/registration/source.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/registration/join.h>
#include <cugeo/geometry/velox/registration/function.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include "embedding.h"
#include <cugeo/geometry/velox/registration/rewrite.h>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <folly/init/Init.h>
#include <velox/common/file/FileSystems.h>
#include <velox/connectors/ConnectorRegistry.h>
#include <velox/core/QueryCtx.h>
#include <velox/exec/PlanNodeStats.h>
#include <velox/exec/Task.h>
#include <velox/experimental/cudf/CudfConfig.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <velox/experimental/cudf/connectors/hive/CudfHiveConnector.h>
#include <velox/experimental/cudf/connectors/hive/CudfHiveConnectorSplit.h>
#include <velox/functions/prestosql/aggregates/RegisterAggregateFunctions.h>
#include <velox/vector/FlatVector.h>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <tuple>
#include <optional>
#include <future>
namespace facebook::velox::aggregate::prestosql { void registerCountAggregate(const std::vector<std::string>&,bool,bool); }
namespace {
using namespace facebook::velox;
using namespace cugeo::geometry::velox;
namespace gpuHive=cudf_velox::connector::hive;
const std::string connectorId="cugeo-file";
const SpatialBindings bindings{{{"geo_center",2},{"geo_metric",3}},{{"geo_inside",CUGEO_GEOMETRY_PREDICATE_WITHIN}}};
struct FilePlan { core::PlanNodePtr node; std::vector<CuGeoGeometryFragmentField> declarations; SourceDeclarations sources; };
std::vector<cugeo::geometry::metadata::Column> footerMetadata(const std::string& path) {
  // Footer-only inspection through public cuDF metadata; rows are acquired by
  // the native Velox connector, with its normal projection and split lifecycle.
  auto footer=::cudf::io::read_parquet_metadata(::cudf::io::source_info(path));
  const auto found=footer.metadata().find("geo"); VELOX_CHECK(found!=footer.metadata().end());
  return cugeo::geometry::metadata::parseGeoParquet(found->second);
}
FilePlan join(uint64_t page,int mode=0,
    const std::vector<cugeo::geometry::metadata::Column>& pointMetadata={},
    const std::vector<cugeo::geometry::metadata::Column>& regionMetadata={}) {
  auto points=projectedParquetSource("points",connectorId,{
      {"occurrence","point_occ",{91,2,0,0,0}},
      {"note","point_text",{7,5,1,0,0}},
      {"blob","point_geometry",{501,7,1,1,1}},
      {"key","point_id",{31,3,0,0,0}}},pointMetadata);
  auto regions=projectedParquetSource("regions",connectorId,{
      {"note","region_text",{900,5,1,0,0}},
      {"key","region_id",{700,3,0,0,0}},
      {"blob","region_geometry",{600,7,0,4,1}}},regionMetadata);
  if (!pointMetadata.empty()) {
    VELOX_CHECK_EQ(points.geometryMetadata.size(),1);
    VELOX_CHECK_EQ(points.geometryMetadata[0].fieldId,501);
    VELOX_CHECK_EQ(points.geometryMetadata[0].declared.family_mask,cugeo::geometry::metadata::Point);
  }
  if (!regionMetadata.empty()) {
    VELOX_CHECK_EQ(regions.geometryMetadata.size(),1);
    VELOX_CHECK_EQ(regions.geometryMetadata[0].fieldId,600);
  }
  // Keep both geometry columns for a later geometry-producing call and distance.
  std::vector<CuGeoGeometryProjection> projections{{0,0},{1,1},{0,3},{0,1},{1,0},{0,2},{1,2}};
  JoinLimits limits; limits.pageRows=page;
  auto node=std::make_shared<SpatialJoinNode>("spatial",points.node,regions.node,
      std::array{points.declarations,regions.declarations},std::array<uint32_t,2>{2,2},
      CUGEO_GEOMETRY_PREDICATE_WITHIN,CUGEO_GEOMETRY_JOIN_INNER,projections,
      std::vector<std::string>{"point_occ","region_id","point_id","point_text","region_text","point_geometry","region_geometry"},limits);
  core::PlanNodePtr output=node;
  SourceDeclarations sources{{"points",points.declarations},{"regions",regions.declarations}};
  if (mode) {
    auto condition=std::make_shared<core::CallTypedExpr>(BOOLEAN(),std::vector<core::TypedExprPtr>{
        std::make_shared<core::FieldAccessTypedExpr>(VARBINARY(),"point_geometry"),
        std::make_shared<core::FieldAccessTypedExpr>(VARBINARY(),"region_geometry")},"geo_inside");
    output=std::make_shared<core::NestedLoopJoinNode>("spatial",core::JoinType::kInner,condition,
        points.node,regions.node,node->outputType());
    if (mode==1) output=insertSpatialFragments(output,sources,bindings);
  }
  return {output,{{91,2,0,0,0},{700,3,0,0,0},{31,3,0,0,0},{7,5,1,0,0},
      {900,5,1,0,0},{501,7,1,1,1},{600,7,0,4,1}},sources};
}
core::PlanNodePtr grouped(core::PlanNodePtr input) {
  core::AggregationNode::Aggregate count{};
  count.call=std::make_shared<core::CallTypedExpr>(BIGINT(),std::vector<core::TypedExprPtr>{},"count");
  return std::make_shared<core::AggregationNode>("group",core::AggregationNode::Step::kSingle,
      std::vector<core::FieldAccessTypedExprPtr>{std::make_shared<core::FieldAccessTypedExpr>(BIGINT(),"region_id")},
      std::vector<core::FieldAccessTypedExprPtr>{},std::vector<std::string>{"matches"},
      std::vector<core::AggregationNode::Aggregate>{count},false,false,input);
}
core::PlanNodePtr topK(FilePlan input,bool rewrite=false,uint64_t offset=0,uint64_t count=3) {
  core::PlanNodePtr centroid=std::make_shared<SpatialFunctionNode>("centroid",input.node,input.declarations,
      2,std::vector<uint32_t>{6},"centroid");
  input.declarations.push_back({777,7,1,1,1});
  core::PlanNodePtr distance=std::make_shared<SpatialFunctionNode>("distance",centroid,input.declarations,
      3,std::vector<uint32_t>{5,7},"distance");
  if (rewrite) {
    auto project=[](core::PlanNodePtr source,std::string id,std::string name,core::TypedExprPtr value) {
      std::vector<core::TypedExprPtr> columns; auto names=source->outputType()->names();
      for (size_t i=0;i<names.size();++i) columns.push_back(std::make_shared<core::FieldAccessTypedExpr>(source->outputType()->childAt(i),names[i]));
      names.push_back(name); columns.push_back(value);
      return std::make_shared<core::ProjectNode>(id,names,columns,source);
    };
    centroid=project(input.node,"centroid","centroid",std::make_shared<core::CallTypedExpr>(VARBINARY(),
        std::vector<core::TypedExprPtr>{std::make_shared<core::FieldAccessTypedExpr>(VARBINARY(),"region_geometry")},"geo_center"));
    distance=project(centroid,"distance","distance",std::make_shared<core::CallTypedExpr>(DOUBLE(),
        std::vector<core::TypedExprPtr>{std::make_shared<core::FieldAccessTypedExpr>(VARBINARY(),"point_geometry"),
          std::make_shared<core::FieldAccessTypedExpr>(VARBINARY(),"centroid")},"geo_metric"));
  }
  auto sort=std::make_shared<core::OrderByNode>("sort",
      std::vector<core::FieldAccessTypedExprPtr>{
        std::make_shared<core::FieldAccessTypedExpr>(DOUBLE(),"distance"),
        std::make_shared<core::FieldAccessTypedExpr>(INTEGER(),"point_occ"),
        std::make_shared<core::FieldAccessTypedExpr>(BIGINT(),"region_id")},
      std::vector<core::SortOrder>(3,core::SortOrder(true,true)),false,distance);
  core::PlanNodePtr plan=std::make_shared<core::LimitNode>("limit",offset,count,false,sort);
  return rewrite ? insertSpatialFragments(plan,input.sources,bindings) : plan;
}
std::shared_ptr<exec::Task> task(core::PlanNodePtr plan,const std::string& directory) {
  auto query=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {core::QueryConfig::kPreferredOutputBatchRows,"2"}}}).build();
  auto task=exec::Task::create("file-spatial",core::PlanFragment{plan},0,std::move(query),exec::Task::ExecutionMode::kSerial);
  for (const std::string id:{"points","regions"}) {
    task->addSplit(id,exec::Split(std::make_shared<gpuHive::CudfHiveConnectorSplit>(connectorId,directory+"/"+id+".parquet")));
    task->noMoreSplits(id);
  }
  return task;
}
void checkDelivery(const std::shared_ptr<exec::Task>& task) {
  const auto stats=exec::toPlanStats(task->taskStats());
  VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialProbe"));
  VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialBuild"));
  for (const auto& [id,value]:stats) {
    VELOX_CHECK(!value.operatorStats.count("CudfFromVelox"),"file input must originate on device");
    if (id!=task->planFragment().planNode->id()) VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
  }
}
void fullRows(const std::string& directory,uint64_t page,bool rewrite=false,bool metadata=false) {
  auto query=task(join(page,rewrite ? 1 : 0,
      metadata ? footerMetadata(directory+"/points.parquet") : std::vector<cugeo::geometry::metadata::Column>{},
      metadata ? footerMetadata(directory+"/regions.parquet") : std::vector<cugeo::geometry::metadata::Column>{}).node,directory);
  using Row=std::tuple<int32_t,int64_t,int64_t,bool,std::string,bool,std::string>;
  std::vector<Row> actual;
  cugeo::geometry::velox::test::consumeRows(query,[&](const RowVectorPtr& output,vector_size_t i) {
    auto integer=[&](int column){return output->childAt(column)->as<FlatVector<int64_t>>()->valueAt(i);};
    auto text=[&](int column){return output->childAt(column)->isNullAt(i) ? std::string{} :
        output->childAt(column)->as<FlatVector<StringView>>()->valueAt(i).str();};
    actual.emplace_back(output->childAt(0)->as<FlatVector<int32_t>>()->valueAt(i),integer(1),integer(2),
        output->childAt(3)->isNullAt(i),text(3),output->childAt(4)->isNullAt(i),text(4));
  });
  const std::vector<Row> expected{{0,41,9007199254740993LL,false,"P",false,"A"},
      {1,41,3,true,"",false,"A"},{1,42,3,true,"",true,""},
      {2,42,5,false,"P",true,""},{6,41,3,false,"P",false,"A"},{6,42,3,false,"P",true,""}};
  std::sort(actual.begin(),actual.end()); VELOX_CHECK(actual==expected,"file occurrence oracle"); checkDelivery(query);
}
void aggregateRows(const std::string& directory,bool rewrite=false) {
  auto input=join(2,rewrite ? 2 : 0);
  auto plan=grouped(input.node); if (rewrite) plan=insertSpatialFragments(plan,input.sources,bindings);
  auto query=task(plan,directory); std::vector<std::pair<int64_t,int64_t>> actual;
  cugeo::geometry::velox::test::consumeRows(query,[&](const RowVectorPtr& output,vector_size_t i) {
    actual.emplace_back(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i),output->childAt(1)->as<FlatVector<int64_t>>()->valueAt(i));
  });
  std::sort(actual.begin(),actual.end());
  VELOX_CHECK((actual==std::vector<std::pair<int64_t,int64_t>>{{41,3},{42,3}})); checkDelivery(query);
  bool gpu=false;
  const auto stats=exec::toPlanStats(query->taskStats());
  for (const auto& [name,value]:stats.at("group").operatorStats) gpu|=name.starts_with("CudfGroupby");
  VELOX_CHECK(gpu);
}
void distanceTopK(const std::string& directory,bool rewrite=false,uint64_t offset=0,uint64_t count=3) {
  auto query=task(topK(join(1,rewrite ? 2 : 0),rewrite,offset,count),directory); std::vector<std::pair<int32_t,int64_t>> actual;
  cugeo::geometry::velox::test::consumeRows(query,[&](const RowVectorPtr& output,vector_size_t i) {
    actual.emplace_back(output->childAt(0)->as<FlatVector<int32_t>>()->valueAt(i),output->childAt(1)->as<FlatVector<int64_t>>()->valueAt(i));
    const auto occurrence=output->childAt(0)->as<FlatVector<int32_t>>()->valueAt(i);
    VELOX_CHECK_EQ(output->childAt(8)->as<FlatVector<double>>()->valueAt(i),
        occurrence==2 ? std::sqrt(3.25) : std::sqrt(2.));
  });
  const std::vector<std::pair<int32_t,int64_t>> ordered{{0,41},{1,41},{1,42},{6,41},{6,42},{2,42}};
  const auto begin=std::min<uint64_t>(offset,ordered.size());
  const auto end=begin+std::min<uint64_t>(count,ordered.size()-begin);
  const std::vector<std::pair<int32_t,int64_t>> expected(ordered.begin()+begin,ordered.begin()+end);
  VELOX_CHECK(actual==expected,"ordered LIMIT offset/count occurrence oracle"); checkDelivery(query);
  const auto stats=exec::toPlanStats(query->taskStats());
  if (!rewrite) for (auto id:{"centroid","distance"}) VELOX_CHECK(stats.at(id).operatorStats.count("CuGeoSpatialFunction"));
  else {
    size_t functions=0;
    for (const auto& [id,value]:stats) functions+=value.operatorStats.count("CuGeoSpatialFunction");
    VELOX_CHECK_EQ(functions,2);
  }
  VELOX_CHECK(stats.at("sort").operatorStats.count("CudfOrderBy"));
}
void concurrentTasks(const std::string& directory) {
  auto run=[&](bool rewrite) {
    auto query=task(topK(join(1,rewrite ? 2 : 0),rewrite),directory);
    std::vector<std::pair<int32_t,int64_t>> actual;
    cugeo::geometry::velox::test::consumeRows(query,[&](const RowVectorPtr& output,vector_size_t i) {
      actual.emplace_back(output->childAt(0)->as<FlatVector<int32_t>>()->valueAt(i),output->childAt(1)->as<FlatVector<int64_t>>()->valueAt(i));
      VELOX_CHECK_EQ(output->childAt(8)->as<FlatVector<double>>()->valueAt(i),std::sqrt(2.));
    });
    VELOX_CHECK((actual==std::vector<std::pair<int32_t,int64_t>>{{0,41},{1,41},{1,42}}));
    checkDelivery(query);
  };
  auto first=std::async(std::launch::async,run,false);
  auto second=std::async(std::launch::async,run,true);
  first.get(); second.get();
}
void cancellation(const std::string& directory) {
  auto query=task(join(1).node,directory);
  cugeo::geometry::velox::test::SerialExecutor executor;
  cugeo::geometry::velox::test::withTaskRetirement(query,executor,[] {},[&] {
  auto first=query->next();
  VELOX_CHECK(first && first->size()>0 && first->size()<6,"cancel between bounded result pages");
  VELOX_CHECK_EQ(query->state(),exec::TaskState::kRunning);
  first.reset();
  auto cancelled=query->requestCancel();
  try { std::move(cancelled).get(std::chrono::seconds(30)); }
  catch (...) { cugeo::geometry::velox::test::tasksRetired=false; throw; }
  VELOX_CHECK_EQ(query->state(),exec::TaskState::kCanceled);
  auto deleted=query->taskDeletionFuture(); query.reset();
  try { std::move(deleted).get(std::chrono::seconds(30)); }
  catch (...) { cugeo::geometry::velox::test::tasksRetired=false; throw; }
  });
  fullRows(directory,1); // fresh ownership and exact results immediately after cancellation
}
void metadataAdmission(const std::string& directory) {
  auto metadata=footerMetadata(directory+"/points.parquet");
  const std::vector<SourceField> fields{{"blob","renamed_geometry",{91,7,1,1,0}}};
  auto source=projectedParquetSource("metadata-binding",connectorId,fields,metadata);
  VELOX_CHECK_EQ(source.declarations[0].assurance,0,"metadata cannot assert topology validity");
  VELOX_CHECK_EQ(source.geometryMetadata[0].fieldId,91);
  for (int change=0;change<5;++change) {
    auto invalid=metadata;
    if (change==0) invalid[0].axes=cugeo::geometry::metadata::Axes::XYZ;
    if (change==1) invalid[0].crs=cugeo::geometry::metadata::Crs::Omitted;
    if (change==2) invalid[0].edges=cugeo::geometry::metadata::Edges::Spherical;
    if (change==3) invalid[0].family_mask=cugeo::geometry::metadata::Polygon;
    if (change==4) invalid[0].encoding="point";
    using cugeo::geometry::velox::RefusalClass;
    const auto expected=change==4 ? RefusalClass::MissingCapability : RefusalClass::UnsupportedMeaning;
    std::optional<RefusalClass> refused;
    try { projectedParquetSource("metadata-refusal",connectorId,fields,invalid); }
    catch (const std::exception& error) { refused=cugeo::geometry::velox::refusalClass(error); }
    VELOX_CHECK(refused==expected,"contradictory metadata {} must decline binding with its class",change);
  }
  auto mixedFields=fields;
  mixedFields[0].declaration.family_mask=cugeo::geometry::metadata::Point|cugeo::geometry::metadata::Polygon;
  auto mixed=metadata;
  mixed[0].family_mask=cugeo::geometry::metadata::Point|cugeo::geometry::metadata::Polygon;
  for (auto mask:{uint32_t(cugeo::geometry::metadata::Point),mixed[0].family_mask,uint32_t(0)}) {
    mixed[0].family_mask=mask;
    auto admitted=projectedParquetSource("mixed-metadata",connectorId,mixedFields,mixed);
    VELOX_CHECK_EQ(admitted.declarations[0].family_mask,cugeo::geometry::metadata::Point|cugeo::geometry::metadata::Polygon);
    VELOX_CHECK_EQ(admitted.geometryMetadata[0].declared.family_mask,mask);
  }
  mixed[0].family_mask=cugeo::geometry::metadata::LineString;
  std::optional<cugeo::geometry::velox::RefusalClass> refused;
  try { projectedParquetSource("mixed-mismatch",connectorId,mixedFields,mixed); }
  catch (const std::exception& error) { refused=cugeo::geometry::velox::refusalClass(error); }
  VELOX_CHECK(refused==cugeo::geometry::velox::RefusalClass::UnsupportedMeaning);
  fullRows(directory,2,false,true); fullRows(directory,2,true,true);
}
} // namespace
int main(int argc,char** argv) {
  bool connectorInserted=false;
  return cugeo::geometry::velox::test::runEmbedding([&] {
    VELOX_CHECK(argc==2);
    const std::string directory=std::filesystem::absolute(argv[1]).string();
    folly::Init init(&argc,&argv,folly::InitOptions{}.useGFlags(false));
    VELOX_CHECK(::cudf::config_default_pinned_memory_resource({size_t{0}}));
    memory::MemoryManager::initialize({}); filesystems::registerLocalFileSystem();
    aggregate::prestosql::registerCountAggregate({"count"},false,false);
    auto& config=cudf_velox::CudfConfig::getInstance(); config.allowCpuFallback=false; config.memoryResource="async";
    cudf_velox::registerCudf(); registerCuGeo();
    gpuHive::CudfHiveConnectorFactory factory;
    auto connector=factory.newConnector(connectorId,std::make_shared<config::ConfigBase>(
        std::unordered_map<std::string,std::string>{{"cudf.hive.use-buffered-input","false"}}),nullptr);
    connector::ConnectorRegistry::global().insert(connectorId,connector);
    connectorInserted=true;
    for (uint64_t page:{1,2,8}) fullRows(directory,page);
    aggregateRows(directory); distanceTopK(directory);
    fullRows(directory,1,true); aggregateRows(directory,true); distanceTopK(directory,true);
    for (bool rewrite:{false,true}) {
      distanceTopK(directory,rewrite,1,2); distanceTopK(directory,rewrite,4,20);
      distanceTopK(directory,rewrite,6,3);
    }
    metadataAdmission(directory);
    concurrentTasks(directory); cancellation(directory);
    std::cout<<"Projected Parquet -> GPU Within/full rows/group/centroid-WKB/distance/TopK: PASS\n";
    return 0;
  },[&] {
    if (connectorInserted) connector::ConnectorRegistry::global().erase(connectorId);
  });
}
