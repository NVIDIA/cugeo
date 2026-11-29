// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: independent rectangular-hole row bags, written predicate orientations, carried types and refusal/retry checks.
// Does not own: spatial computation, production admission, indexes or row mapping.
#include <cugeo/geometry/velox/registration/join.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include <cugeo/geometry/velox/registration/rewrite.h>
#include "embedding.h"
#include <cudf/utilities/pinned_memory.hpp>
#include <folly/init/Init.h>
#include <velox/core/QueryCtx.h>
#include <velox/exec/PlanNodeStats.h>
#include <velox/exec/Task.h>
#include <velox/experimental/cudf/CudfConfig.h>
#include <velox/experimental/cudf/exec/CudfConversion.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <velox/vector/FlatVector.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>

namespace {
using namespace facebook::velox;
struct Point { double x, y; bool null = false, empty = false, keep = true; };
struct Region { double lo, hi; bool hole = false, null = false, empty = false, keep = true; };
void word(std::string& out, uint32_t value) {
  for (unsigned i = 0; i < 4; ++i) out.push_back((value >> (8*i)) & 255);
}
void real(std::string& out, double value) {
  uint64_t bits; std::memcpy(&bits, &value, 8);
  for (unsigned i = 0; i < 8; ++i) out.push_back((bits >> (8*i)) & 255);
}
std::string encoded(Point value) {
  std::string out(1, '\1'); word(out, 1);
  real(out, value.empty ? std::numeric_limits<double>::quiet_NaN() : value.x);
  real(out, value.empty ? std::numeric_limits<double>::quiet_NaN() : value.y);
  return out;
}
void ring(std::string& out, double low, double high) {
  word(out, 5);
  for (auto [x,y]:{std::pair{low,low}, {high,low}, {high,high}, {low,high}, {low,low}}) {
    real(out,x); real(out,y);
  }
}
std::string encoded(Region value) {
  std::string out(1, '\1'); word(out, 3); word(out, value.empty ? 0 : value.hole ? 2 : 1);
  if (!value.empty) { ring(out,value.lo,value.hi); if (value.hole) ring(out,2,4); }
  return out;
}
// A mathematical oracle for these axis-aligned squares, independent of WKB
// parsing and SDK predicates; its pairs over the inputs of main match PostGIS
// 3.6.4. Within excludes every shell and hole boundary; Intersects includes them.
bool within(Point p, Region r) {
  return !p.null && !p.empty && !r.null && !r.empty && p.keep && r.keep &&
      p.x > r.lo && p.x < r.hi && p.y > r.lo && p.y < r.hi &&
      !(r.hole && p.x >= 2 && p.x <= 4 && p.y >= 2 && p.y <= 4);
}
bool intersects(Point p, Region r) {
  return !p.null && !p.empty && !r.null && !r.empty && p.keep && r.keep &&
      p.x >= r.lo && p.x <= r.hi && p.y >= r.lo && p.y <= r.hi &&
      !(r.hole && p.x > 2 && p.x < 4 && p.y > 2 && p.y < 4);
}
// A join condition as a frontend writes it: `function(first, second)`, with
// the Point input on the left or the right of the native join.
struct Written { std::string function; bool polygonFirst, pointLeft; };
const cugeo::geometry::velox::SpatialBindings bindings{{},{{"st_intersects",CUGEO_GEOMETRY_PREDICATE_INTERSECTS},
    {"st_contains",CUGEO_GEOMETRY_PREDICATE_CONTAINS},{"st_within",CUGEO_GEOMETRY_PREDICATE_WITHIN}}};
// Logical order: occurrence, wide ID, text, binary, double, keep, geometry, mixed payload.
const std::vector<std::string> names{"occ", "wide", "text", "bytes", "number", "keep", "shape", "payload"};
const std::vector<TypePtr> types{INTEGER(), BIGINT(), VARCHAR(), VARBINARY(), DOUBLE(), BOOLEAN(), VARBINARY(), VARBINARY()};
const std::string blob("\0opaque\xff", 8);
std::optional<std::string> payload(size_t row) {
  switch (row % 4) {
    case 0: return encoded(Point{1,1});
    case 1: return encoded(Region{0,6});
    case 2: return encoded(Region{0,0,false,false,true});
    default: return std::nullopt;
  }
}
int64_t sourceId(size_t row) { return 9007199254740993LL + row % 3; }
struct Input {
  core::PlanNodePtr node;
  std::vector<CuGeoGeometryFragmentField> fields;
  uint32_t geometry;
  std::array<uint32_t,8> channel;
};
template<class Value>
Input source(memory::MemoryPool* pool, const std::vector<Value>& values, size_t batch,
             bool permute, const std::string& id, bool filter, bool malformed = false) {
  const uint32_t kinds[]{2,3,5,6,4,1,7,7};
  const std::string prefix = std::is_same_v<Value,Point> ? "p_" : "r_";
  const std::vector<uint32_t> order = permute ? std::vector<uint32_t>{7,6,3,5,0,4,1,2} :
      std::vector<uint32_t>{0,1,2,3,4,5,6,7};
  Input out; std::vector<std::string> physicalNames; std::vector<TypePtr> physicalTypes;
  for (auto logical:order) {
    out.channel[logical] = physicalNames.size();
    physicalNames.push_back(prefix + names[logical]); physicalTypes.push_back(types[logical]);
    constexpr uint32_t family = std::is_same_v<Value,Point> ? 1u << 0 : 1u << 2;
    out.fields.push_back({1001 + logical*17, kinds[logical], 1, logical == 6 ? family : logical == 7 ? 5u : 0, logical == 6 ? 1u : 0u});
  }
  out.geometry = out.channel[6];
  auto type = ROW(physicalNames,physicalTypes); std::vector<RowVectorPtr> vectors;
  for (size_t begin = 0; begin < values.size(); begin += batch) {
    const auto end = std::min(values.size(),begin+batch);
    auto vector = BaseVector::create<RowVector>(type,end-begin,pool);
    for (size_t row = begin; row < end; ++row) {
      const auto i = row-begin;
      vector->childAt(out.channel[0])->template as<FlatVector<int32_t>>()->set(i,row);
      vector->childAt(out.channel[1])->template as<FlatVector<int64_t>>()->set(i,sourceId(row));
      vector->childAt(out.channel[2])->template as<FlatVector<StringView>>()->set(i,StringView("carried text"));
      vector->childAt(out.channel[2])->setNull(i,row%5==1);
      vector->childAt(out.channel[3])->template as<FlatVector<StringView>>()->set(i,StringView(blob));
      vector->childAt(out.channel[4])->template as<FlatVector<double>>()->set(i,double(row)+.25);
      vector->childAt(out.channel[5])->template as<FlatVector<bool>>()->set(i,values[row].keep);
      const auto bytes = malformed && row == 0 ? std::string("broken WKB") : encoded(values[row]);
      vector->childAt(out.channel[6])->template as<FlatVector<StringView>>()->set(i,StringView(bytes));
      vector->childAt(out.channel[6])->setNull(i,values[row].null);
      const auto carried = payload(row);
      const auto carriedBytes = carried.value_or("");
      vector->childAt(out.channel[7])->template as<FlatVector<StringView>>()->set(i,StringView(carriedBytes));
      vector->childAt(out.channel[7])->setNull(i,!carried);
    }
    vectors.push_back(std::move(vector));
  }
  if (vectors.empty()) vectors.push_back(BaseVector::create<RowVector>(type,0,pool));
  out.node = std::make_shared<core::ValuesNode>(id,std::move(vectors));
  if (filter) out.node = std::make_shared<core::FilterNode>(id+"-filter",
      std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(),prefix + "keep"),out.node);
  return out;
}
std::shared_ptr<cugeo::geometry::velox::JoinObservations> run(memory::MemoryPool* pool, const std::vector<Point>& points,
         const std::vector<Region>& regions, size_t batch, uint64_t page,
         bool permute, bool filters = false, cugeo::geometry::velox::JoinLimits limits = {},
         bool malformedProbe = false, bool nonnullable = false, std::optional<Written> written = std::nullopt) {
  auto left = source(pool,points,batch,permute,"probe",filters,malformedProbe);
  auto right = source(pool,regions,batch,!permute,"build",filters);
  if (nonnullable) left.fields[left.geometry].nullable = 0;
  auto observed = std::make_shared<cugeo::geometry::velox::JoinObservations>(); limits.pageRows = page;
  const std::vector<std::pair<uint32_t,uint32_t>> logicalColumns{{0,0},{1,0},{0,1},{0,2},{1,2},
      {0,3},{0,4},{0,5},{0,6},{0,0},{0,7},{1,7},{0,7}};
  const std::vector<std::string> outputNames{"p", "r", "id", "pt", "rt", "bytes", "number", "keep", "shape",
      "p_again", "point_payload", "region_payload", "payload_again"};
  core::PlanNodePtr spatial;
  if (!written) {
    std::vector<CuGeoGeometryProjection> columns;
    for (auto [side,logical]:logicalColumns) columns.push_back({side,(side ? right : left).channel[logical]});
    spatial = std::make_shared<cugeo::geometry::velox::SpatialJoinNode>("spatial",left.node,right.node,
        std::array{left.fields,right.fields},std::array{left.geometry,right.geometry},
        CUGEO_GEOMETRY_PREDICATE_WITHIN,CUGEO_GEOMETRY_JOIN_INNER,columns,outputNames,limits,observed);
  } else {
    // A native nested-loop join over prefixed input columns, then the same
    // output rows; the rewrite replaces the join with a spatial node.
    auto field = [](uint32_t side,uint32_t logical) {
      return std::make_shared<core::FieldAccessTypedExpr>(types[logical],(side ? "r_" : "p_") + names[logical]);
    };
    std::vector<std::string> joinNames; std::vector<TypePtr> joinTypes; std::vector<core::TypedExprPtr> outputs;
    for (auto [side,logical]:logicalColumns) {
      auto column = field(side,logical); outputs.push_back(column);
      if (std::find(joinNames.begin(),joinNames.end(),column->name())!=joinNames.end()) continue;
      joinNames.push_back(column->name()); joinTypes.push_back(column->type());
    }
    auto condition = std::make_shared<core::CallTypedExpr>(BOOLEAN(),std::vector<core::TypedExprPtr>{
        field(written->polygonFirst,6),field(!written->polygonFirst,6)},written->function);
    auto [first,second] = written->pointLeft ? std::pair{left.node,right.node} : std::pair{right.node,left.node};
    auto native = std::make_shared<core::NestedLoopJoinNode>("spatial",core::JoinType::kInner,condition,
        first,second,ROW(joinNames,joinTypes));
    spatial = cugeo::geometry::velox::insertSpatialFragments(std::make_shared<core::ProjectNode>("output",outputNames,outputs,native),
        {{"probe",left.fields},{"build",right.fields}},bindings);
    auto node = std::dynamic_pointer_cast<const cugeo::geometry::velox::SpatialJoinNode>(spatial->sources().at(0));
    VELOX_CHECK(node,"the rewrite replaces the native join with a spatial node");
    observed = node->config->observations; page = node->config->limits.pageRows;
  }
  auto context = core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,std::to_string(batch)}}}).build();
  auto task = exec::Task::create("spatial-contract",core::PlanFragment{spatial},0,
      std::move(context),exec::Task::ExecutionMode::kSerial);
  std::vector<std::pair<int32_t,int32_t>> actual,expected;
  uint64_t largestPage=0;
  cugeo::geometry::velox::test::consumePages(task,[&](const RowVectorPtr& output) {
    largestPage=std::max(largestPage,uint64_t(output->size()));
    for (vector_size_t i = 0; i < output->size(); ++i) {
    const auto p = output->childAt(0)->as<FlatVector<int32_t>>()->valueAt(i);
    const auto r = output->childAt(1)->as<FlatVector<int32_t>>()->valueAt(i);
    VELOX_CHECK_GE(p,0); VELOX_CHECK_LT(p,points.size()); VELOX_CHECK_GE(r,0); VELOX_CHECK_LT(r,regions.size());
    actual.emplace_back(p,r);
    VELOX_CHECK_EQ(output->childAt(2)->as<FlatVector<int64_t>>()->valueAt(i),sourceId(p));
    for (auto [column,row]:{std::pair{3,p},{4,r}}) {
      VELOX_CHECK_EQ(output->childAt(column)->isNullAt(i),row%5==1);
      if (row%5!=1) VELOX_CHECK_EQ(output->childAt(column)->as<FlatVector<StringView>>()->valueAt(i).str(),"carried text");
    }
    VELOX_CHECK_EQ(output->childAt(5)->as<FlatVector<StringView>>()->valueAt(i).str(),blob);
    VELOX_CHECK_EQ(output->childAt(6)->as<FlatVector<double>>()->valueAt(i),p+.25);
    VELOX_CHECK(output->childAt(7)->as<FlatVector<bool>>()->valueAt(i));
    VELOX_CHECK_EQ(output->childAt(8)->as<FlatVector<StringView>>()->valueAt(i).str(),encoded(points[p]));
    VELOX_CHECK_EQ(output->childAt(9)->as<FlatVector<int32_t>>()->valueAt(i),p);
    for (auto [column,row]:{std::pair{10,p},{11,r},{12,p}}) {
      const auto carried = payload(row);
      VELOX_CHECK_EQ(output->childAt(column)->isNullAt(i),!carried);
      if (carried) VELOX_CHECK_EQ(output->childAt(column)->as<FlatVector<StringView>>()->valueAt(i).str(),*carried);
    }
    }
  });
  const auto holds = written && written->function == "st_intersects" ? intersects : within;
  for (size_t p = 0; p < points.size(); ++p) for (size_t r = 0; r < regions.size(); ++r)
    if (holds(points[p],regions[r])) expected.emplace_back(p,r);
  std::sort(actual.begin(),actual.end());
  VELOX_CHECK(actual==expected,"independent exact occurrence bag differs");
  VELOX_CHECK_EQ(observed->preparations.load(),1);
  VELOX_CHECK_EQ(observed->pairs.load(),expected.size());
  VELOX_CHECK_LE(largestPage,page,"output allocation must remain page bounded");
  if (points.size()>batch && !filters) VELOX_CHECK_GT(observed->probeBatches.load(),1);
  const auto stats = exec::toPlanStats(task->taskStats());
  VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialProbe"));
  VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialBuild"));
  // The only GPU->host conversion is terminal result consumption.
  for (const auto& [id,value]:stats) if (id!=spatial->id()) VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
  if (filters) for (auto id:{"probe-filter","build-filter"})
    VELOX_CHECK(stats.at(id).operatorStats.count("CudfFilterProject"));
  task.reset();
  VELOX_CHECK_EQ(observed->buildInputRows.load(),std::count_if(regions.begin(),regions.end(),
      [&](const Region& region){return !filters || region.keep;}));
  VELOX_CHECK_LE(observed->pairs.load(),observed->pages.load()*page);
  std::cout<<"independent GPU join bag: "<<actual.size()<<" pairs; batch="<<batch<<" page="<<page
           <<" last page capacity="<<observed->pageCapacity.load()<<" PASS\n";
  return observed;
}
// failure raises exactly the refusal class or the evaluation error
// expected, decided by error code; the message is printed, never matched.
template<class Failure,class Retry>
void refused(std::optional<cugeo::geometry::velox::RefusalClass> expected,std::optional<cugeo::geometry::velox::EvaluationError> error,
             Failure failure,Retry retry) {
  bool rejected = false;
  try { failure(); } catch (const std::exception& raised) {
    VELOX_CHECK(cugeo::geometry::velox::refusalClass(raised)==expected && cugeo::geometry::velox::evaluationError(raised)==error,
        "unexpected failure: {}",raised.what());
    if (auto velox=dynamic_cast<const VeloxException*>(&raised))
      std::cout<<"expected "<<velox->errorCode()<<": "<<velox->message()<<'\n';
    rejected = true;
  }
  VELOX_CHECK(rejected,"expected a failure"); retry();
}
} // namespace
int main(int argc,char** argv) {
  return cugeo::geometry::velox::test::runEmbedding([&] {
    // Optional: MEMORY_RESOURCE [OUTPUT_MEMORY_RESOURCE], Velox-cuDF mode names.
    VELOX_CHECK_LE(argc,3);
    const std::string memoryResource=argc>1 ? argv[1] : "async";
    const std::string outputMemoryResource=argc>2 ? argv[2] : "";
    folly::Init init(&argc,&argv,folly::InitOptions{}.useGFlags(false));
    VELOX_CHECK(::cudf::config_default_pinned_memory_resource({size_t{0}}));
    memory::MemoryManager::initialize({}); auto pool = cugeo::geometry::velox::test::keepAlive(memory::memoryManager()->addLeafPool("contract"));
    auto& config = cudf_velox::CudfConfig::getInstance(); config.allowCpuFallback=false;
    config.memoryResource=memoryResource; config.outputMemoryResource=outputMemoryResource; config.memoryPercent=10;
    cudf_velox::registerCudf(); cugeo::geometry::velox::registerCuGeo();
    std::vector<Point> points{{1,1},{3,3},{2,3},{0,1},{6,6},{4,3},{5,5},{1,1,true},{1,1,false,true}};
    for (size_t i = points.size(); i < 193; ++i) points.push_back({double(i%9),double((i*7)%9)});
    std::vector<Region> regions{{0,6,true},{1,7},{0,6,false,true},{0,6,false,false,true},{0,6,true}};
    for (auto [batch,page]:{std::pair{1,1},{17,3},{193,19}})
      for (bool permutation:{false,true}) run(pool.get(),points,regions,batch,page,permutation);
    run(pool.get(),{},regions,7,3,false); run(pool.get(),points,{},17,3,true);
    auto retry = [&] { run(pool.get(),{{1,1}},{{0,6}},1,1,false); };
    auto excluded = points; excluded[0].keep = false;
    auto filtered = regions; filtered[1].keep = false;
    run(pool.get(),excluded,filtered,17,3,true,true,{},true);
    // Every valid point is inside every valid region: result state is much
    // larger than a probe batch or leased page. NULL/EMPTY preserve no matches.
    std::vector<Point> densePoints(257,Point{3,3});
    densePoints[1].null=true; densePoints[2].empty=true;
    std::vector<Region> denseRegions(67,Region{0,6});
    denseRegions[1].null=true; denseRegions[2].empty=true;
    for (auto [batch,page]:{std::pair{31,127},{113,257}}) {
      cugeo::geometry::velox::JoinLimits limits; limits.buildRows=128; limits.buildBytes=1ull<<20;
      run(pool.get(),densePoints,denseRegions,batch,page,true,false,limits);
    }
    // A page of 1<<20 pairs needs 16 MiB of device row maps, above the 4 MiB
    // context budget: the SDK refuses it for capacity before any work, and
    // the probe retries at half the rows until a page fits, at least three
    // halvings. Each probe batch starts again at the full page size, so every
    // batch is refused at least three times.
    {
      cugeo::geometry::velox::JoinLimits limits; limits.buildRows=128; limits.buildBytes=1ull<<20;
      limits.spatialDeviceBytes=4ull<<20;
      const auto observed=run(pool.get(),densePoints,denseRegions,97,1ull<<20,true,false,limits);
      VELOX_CHECK_LT(observed->pageCapacity.load(),1ull<<20,"a capacity refusal halves the page");
      VELOX_CHECK_GE(observed->probeBatches.load(),3);
      VELOX_CHECK_GE(observed->capacityRefusals.load(),3*observed->probeBatches.load(),
          "each probe batch starts at the full page size");
    }
    using cugeo::geometry::velox::RefusalClass;
    // Each written form the runtime executes, with the Point input on either
    // side of the native join; the Polygon-first forms run as their converse.
    for (bool pointLeft:{true,false}) {
      for (auto [function,polygonFirst]:{std::pair{"st_intersects",false},{"st_intersects",true},
                                         {"st_contains",true},{"st_within",false}})
        run(pool.get(),points,regions,17,3,pointLeft,false,{},false,false,Written{function,polygonFirst,pointLeft});
      // Their converse is not Point-first ST_Within or ST_Intersects: the
      // native join keeps them.
      for (auto [function,polygonFirst]:{std::pair{"st_within",true},{"st_contains",false}})
        refused(RefusalClass::MissingCapability,std::nullopt,[&] {
          run(pool.get(),points,regions,17,3,pointLeft,false,{},false,false,Written{function,polygonFirst,pointLeft});
        },retry);
    }
    refused(RefusalClass::ResourceLimit,std::nullopt,[&] {
      cugeo::geometry::velox::JoinLimits limits; limits.buildRows=1;
      run(pool.get(),points,regions,17,3,false,false,limits);
    },retry);
    refused(RefusalClass::ResourceLimit,std::nullopt,[&] {
      cugeo::geometry::velox::JoinLimits limits; limits.buildBytes=1;
      run(pool.get(),points,regions,17,3,false,false,limits);
    },retry);
    // The SDK context's device budget is exhausted by the first decode.
    refused(RefusalClass::ResourceLimit,std::nullopt,[&] {
      cugeo::geometry::velox::JoinLimits limits; limits.spatialDeviceBytes=1;
      run(pool.get(),points,regions,17,3,false,false,limits);
    },retry);
    refused(std::nullopt,cugeo::geometry::velox::EvaluationError::InvalidGeometry,[&] { run(pool.get(),points,regions,17,3,false,false,{},true); },retry);
    refused(RefusalClass::UnsupportedMeaning,std::nullopt,[&] {
      run(pool.get(),points,regions,17,3,false,false,{},false,true);
    },retry);
    return 0;
  });
}
