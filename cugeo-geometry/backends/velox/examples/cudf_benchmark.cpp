// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: matched GPU query validation and explicitly scoped benchmark observations.
// Does not own: spatial algorithms, admission, kernel timing or production policy.
#include "benchmark_fixture.h"
#include <cugeo/geometry/velox/registration/join.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include "embedding.h"
#include <cudf/utilities/pinned_memory.hpp>
#include <folly/init/Init.h>
#include <nvtx3/nvtx3.hpp>
#include <velox/core/QueryCtx.h>
#include <velox/exec/PlanNodeStats.h>
#include <velox/exec/Task.h>
#include <velox/experimental/cudf/CudfConfig.h>
#include <velox/experimental/cudf/exec/CudfConversion.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <cstdlib>
namespace facebook::velox::aggregate::prestosql {
void registerCountAggregate(const std::vector<std::string>&,bool,bool);
}
namespace {
using namespace facebook::velox;
namespace bench=cugeo::geometry::velox::benchmark;
core::PlanNodePtr grouped(core::PlanNodePtr source) {
  auto key=std::make_shared<core::FieldAccessTypedExpr>(BIGINT(),"region_id");
  core::AggregationNode::Aggregate count{};
  count.call=std::make_shared<core::CallTypedExpr>(BIGINT(),std::vector<core::TypedExprPtr>{},"count");
  auto group=std::make_shared<core::AggregationNode>("group",core::AggregationNode::Step::kSingle,
      std::vector<core::FieldAccessTypedExprPtr>{key},std::vector<core::FieldAccessTypedExprPtr>{},
      std::vector<std::string>{"matches"},std::vector<core::AggregationNode::Aggregate>{count},false,false,source);
  return std::make_shared<core::OrderByNode>("sort",std::vector<core::FieldAccessTypedExprPtr>{key},
      std::vector<core::SortOrder>{core::SortOrder(true,true)},false,group);
}
void validatePairBag(core::PlanNodePtr spatial,const bench::Config& config,
    const std::shared_ptr<cugeo::geometry::velox::JoinObservations>& observed) {
  auto context=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,std::to_string(config.batch)}}}).build();
  auto task=exec::Task::create("gpu-benchmark-pairs",core::PlanFragment{spatial},0,std::move(context),
      exec::Task::ExecutionMode::kSerial);
  bench::Counts pairs;
  cugeo::geometry::velox::test::consumePages(task,[&](const RowVectorPtr& output) { bench::collect(output,pairs); });
  const auto stats=exec::toPlanStats(task->taskStats()); task.reset();
  std::sort(pairs.begin(),pairs.end());
  VELOX_CHECK(pairs==bench::expectedPairs(config.rows),"matched independent occurrence-pair oracle");
  VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialProbe"));
  VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialBuild"));
  // Final owned host rows are the validation boundary; no preceding operator
  // may convert an intermediate geometry or pair payload back to the host.
  for (const auto& [id,value]:stats) if (id!="spatial")
    VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
  VELOX_CHECK_LE(observed->pairs.load(),observed->pages.load()*config.page);
  if (config.rows) VELOX_CHECK_EQ(observed->preparations.load(),1);
}
void run(memory::MemoryPool* pool,const bench::Config& config,bool validatePairs=false) {
  std::vector<RowVectorPtr> inputs;
  for (uint64_t begin=0;begin<config.rows;begin+=config.batch)
    inputs.push_back(bench::rows(pool,begin,std::min(config.rows,begin+config.batch)));
  if (inputs.empty()) inputs.push_back(bench::rows(pool,0,0));
  auto points=std::make_shared<core::ValuesNode>("points",inputs);
  auto regions=std::make_shared<core::ValuesNode>("regions",std::vector<RowVectorPtr>{bench::rows(pool,0,2,true)});
  const std::array<std::vector<CuGeoGeometryFragmentField>,2> declarations{
      std::vector<CuGeoGeometryFragmentField>{{0,3,0,0,0},{1,7,1,1,1}},
      std::vector<CuGeoGeometryFragmentField>{{0,3,0,0,0},{1,7,0,4,1}}};
  cugeo::geometry::velox::JoinLimits limits;limits.pageRows=config.page;
  auto spatial=[&](const std::shared_ptr<cugeo::geometry::velox::JoinObservations>& observed) {
    return std::make_shared<cugeo::geometry::velox::SpatialJoinNode>("spatial",points,regions,declarations,
        std::array<uint32_t,2>{1,1},CUGEO_GEOMETRY_PREDICATE_WITHIN,CUGEO_GEOMETRY_JOIN_INNER,
        std::vector<CuGeoGeometryProjection>{{0,0},{1,0}},
        std::vector<std::string>{"point_id","region_id"},limits,observed);
  };
  // Only validation modes execute the unaggregated pair bag. Benchmark mode
  // reaches its first measured query without an earlier preparation/query.
  if (validatePairs && config.rows<=64) {
    auto observed=std::make_shared<cugeo::geometry::velox::JoinObservations>();
    validatePairBag(spatial(observed),config,observed);
  }
  for (uint64_t iteration=0;iteration<config.repetitions;++iteration) {
    auto observed=std::make_shared<cugeo::geometry::velox::JoinObservations>();
    auto start=std::chrono::steady_clock::now();
    auto plan=grouped(spatial(observed));
    const auto planNs=bench::elapsed(start);
    auto context=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
        {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,std::to_string(config.batch)}}}).build();
    bench::Counts actual;
    const auto [stats,queryNs]=[&] {
      nvtx3::scoped_range range{"cugeo.query"};
      start=std::chrono::steady_clock::now();
      auto task=exec::Task::create("gpu-benchmark",core::PlanFragment{plan},0,std::move(context),
          exec::Task::ExecutionMode::kSerial);
      cugeo::geometry::velox::test::consumePages(task,[&](const RowVectorPtr& output) { bench::collect(output,actual); });
      auto stats=exec::toPlanStats(task->taskStats());
      task.reset();
      return std::pair{std::move(stats),bench::elapsed(start)};
    }();
    VELOX_CHECK(actual==bench::expected(config.rows),"independent matched benchmark count oracle");
    VELOX_CHECK_LE(observed->pairs.load(),observed->pages.load()*config.page);
    if (config.rows) VELOX_CHECK_EQ(observed->preparations.load(),1);
    VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialProbe"));
    VELOX_CHECK(stats.at("group").operatorStats.count(std::string{"CudfGroupby"}+
        std::string{core::AggregationNode::toName(core::AggregationNode::Step::kSingle)}));
    VELOX_CHECK(stats.at("sort").operatorStats.count("CudfOrderBy"));
    for (const auto& [id,value]:stats) if (id!="sort") VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
    bench::report("velox_cudf",config,iteration,planNs,queryNs,observed->preparations.load(),
        observed->probeBatches.load(),observed->pages.load(),std::nullopt,
        observed.get());
  }
}
} // namespace
int main(int argc,char** argv) {
  return cugeo::geometry::velox::test::runEmbedding([&] {
    const bool validate=argc==2 && std::string(argv[1])=="--validate";
    const bool validateBenchmark=argc==6 && std::string(argv[1])=="--validate-benchmark";
    VELOX_CHECK(validate || validateBenchmark || (argc==6 && std::string(argv[1])=="--benchmark"));
    auto config=validate ? bench::Config{} : bench::Config::parse(argc,argv);
    config.emit=!validate && !validateBenchmark;
    folly::Init init(&argc,&argv,folly::InitOptions{}.useGFlags(false));
    VELOX_CHECK(::cudf::config_default_pinned_memory_resource({size_t{0}}));
    memory::MemoryManager::initialize({});auto pool=cugeo::geometry::velox::test::keepAlive(memory::memoryManager()->addLeafPool("benchmark-inputs"));
    aggregate::prestosql::registerCountAggregate({"count"},false,false);
    auto& cudfConfig=cudf_velox::CudfConfig::getInstance();
    // CUGEO_VELOX_BENCH_DEVICE_RESOURCE names a Velox-cuDF resource mode (cuda, async, pool, ...);
    // registerCudf installs it as both the process-default and the output resource.
    const char* deviceResource=std::getenv("CUGEO_VELOX_BENCH_DEVICE_RESOURCE");
    cudfConfig.allowCpuFallback=false;
    cudfConfig.memoryResource=deviceResource && *deviceResource ? deviceResource : "async";
    cudf_velox::registerCudf();cugeo::geometry::velox::registerCuGeo();
    if (config.emit) std::cout<<"{\"velox_benchmark_config\":1,\"device_resource\":\""<<cudfConfig.memoryResource
        <<"\",\"output_resource\":\""<<(cudfConfig.outputMemoryResource.empty() ?
            cudfConfig.memoryResource : cudfConfig.outputMemoryResource)
        <<"\",\"memory_percent\":"<<cudfConfig.memoryPercent<<"}\n";
    if (validate) {
      for (uint64_t rows:{0ull,7ull,19ull,64ull,65537ull}) run(pool.get(),{rows,1,4096,4096,false},true);
      std::cout<<"matched counts, small occurrence-pair bags, GPU delivery: PASS\n";
    } else {
      run(pool.get(),config,validateBenchmark);
      if (validateBenchmark) std::cout<<"matched counts; exact pair bag when rows <=64: PASS\n";
    }
    return 0;
  });
}
