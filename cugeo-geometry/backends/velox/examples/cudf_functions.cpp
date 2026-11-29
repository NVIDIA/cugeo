// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: independent scalar/geometry-chain oracles, the Presto scalar oracle rows
// and demanded-row error and restoration checks.
// Does not own: spatial algorithms, canonical selection, masks or production state.
#include <cugeo/geometry/velox/registration/function.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include "embedding.h"
#include <cugeo/geometry/velox/registration/rewrite.h>
#include <cugeo/geometry/velox/interop/function_values.h>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reshape.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <folly/init/Init.h>
#include <velox/core/QueryCtx.h>
#include <velox/exec/PlanNodeStats.h>
#include <velox/exec/Task.h>
#include <velox/experimental/cudf/CudfConfig.h>
#include <velox/experimental/cudf/exec/CudfConversion.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <velox/functions/Registerer.h>
#include <velox/functions/prestosql/Comparisons.h>
#include <velox/vector/FlatVector.h>
#include "../../../tests/fixtures/presto_scalar_oracle/presto_scalar_oracle.inc"
#include "../../../tests/fixtures/srid_mismatch_oracle/srid_mismatch_oracle.inc"
#include <algorithm>
#include <functional>
#include <type_traits>
#include <vector>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <limits>
#include <tuple>
#include <mutex>
#include <set>
#include <thread>
#include <condition_variable>
namespace {
using namespace facebook::velox;
using cugeo::geometry::velox::SpatialFunctionNode;
void word(std::string& out,uint32_t value) { for (unsigned i=0;i<4;++i) out.push_back((value>>(8*i))&255); }
void real(std::string& out,double value) {
  uint64_t bits; std::memcpy(&bits,&value,8); for (unsigned i=0;i<8;++i) out.push_back((bits>>(8*i))&255);
}
std::string point(double x,double y) { std::string out(1,'\1'); word(out,1); real(out,x); real(out,y); return out; }
std::string rectangle(double lo,double hi,double height) {
  std::string out(1,'\1'); word(out,3); word(out,1); word(out,5);
  for (auto [x,y]:{std::pair{lo,0.},{hi,0.},{hi,height},{lo,height},{lo,0.}}) { real(out,x); real(out,y); }
  return out;
}
std::string emptyPolygon() { std::string out(1,'\1'); word(out,3); word(out,0); return out; }
struct Row { std::optional<std::string> shape,reference; std::optional<bool> guard=true; };
std::vector<CuGeoGeometryFragmentField> fields() {
  return {{91,3,0,0,0},{7,7,1,4,1},{501,7,1,1,1},{31,1,1,0,0}};
}
core::PlanNodePtr source(memory::MemoryPool* pool,const std::vector<Row>& rows,size_t batch,bool parallel=false) {
  auto type=ROW({"id","shape","reference","guard"},{BIGINT(),VARBINARY(),VARBINARY(),BOOLEAN()});
  std::vector<RowVectorPtr> inputs;
  for (size_t begin=0;begin<rows.size();begin+=batch) {
    const auto end=std::min(rows.size(),begin+batch); auto input=BaseVector::create<RowVector>(type,end-begin,pool);
    for (size_t row=begin;row<end;++row) {
      const auto i=row-begin; input->childAt(0)->as<FlatVector<int64_t>>()->set(i,9007199254740993LL+row);
      for (auto [column,bytes]:{std::pair{1,&rows[row].shape},{2,&rows[row].reference}}) {
        const auto storage=bytes->value_or("masked invalid WKB");
        input->childAt(column)->as<FlatVector<StringView>>()->set(i,StringView(storage));
        input->childAt(column)->setNull(i,!bytes->has_value());
      }
      input->childAt(3)->as<FlatVector<bool>>()->set(i,rows[row].guard.value_or(false));
      input->childAt(3)->setNull(i,!rows[row].guard.has_value());
    }
    inputs.push_back(std::move(input));
  }
  if (inputs.empty()) inputs.push_back(BaseVector::create<RowVector>(type,0,pool));
  return std::make_shared<core::ValuesNode>("input",std::move(inputs),parallel);
}
template<class T>
std::unique_ptr<::cudf::column> booleanInput(::cudf::data_type type,const std::vector<int>& states,
    ::cuda::stream_ref stream,rmm::device_async_resource_ref mr,bool initializeNulls=false) {
  const T values[]{T{0},T{1}};
  auto source=::cudf::make_numeric_column(type,2,::cudf::mask_state::UNALLOCATED,stream,mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(source->mutable_view().head<T>(),values,sizeof(values),cudaMemcpyHostToDevice,stream.get()));
  std::vector<int32_t> indices(states.begin(),states.end());
  auto map=::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32},states.size(),::cudf::mask_state::UNALLOCATED,stream,mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(map->mutable_view().head<int32_t>(),indices.data(),indices.size()*sizeof(int32_t),cudaMemcpyHostToDevice,stream.get()));
  auto gathered=::cudf::gather(::cudf::table_view({source->view()}),map->view(),::cudf::out_of_bounds_policy::NULLIFY,
      stream,::cudf::memory_resources{mr,mr});
  auto result=std::move(gathered->release()[0]);
  if (initializeNulls) {
    std::vector<T> payload; for (auto state:states) payload.push_back(state==1 ? T{1} : T{0});
    CUDF_CUDA_TRY(cudaMemcpyAsync(result->mutable_view().head<T>(),payload.data(),payload.size()*sizeof(T),cudaMemcpyHostToDevice,stream.get()));
    stream.sync();
  } else {
    stream.sync();
  }
  if (std::find(states.begin(),states.end(),2)==states.end()) result->set_null_mask(rmm::device_buffer{},0);
  return result;
}
std::optional<bool> booleanModel(int left,int right,bool kleene) {
  if (!kleene) return left==2 || right==2 ? std::nullopt : std::optional{left==1 && right==1};
  std::set<bool> completions;
  for (int a=0;a<2;++a) for (int b=0;b<2;++b)
    if ((left==2 || left==a) && (right==2 || right==b)) completions.insert(a && b);
  return completions.size()==1 ? std::optional{*completions.begin()} : std::nullopt;
}
void checkBooleans(::cudf::column_view actual,const std::vector<int>& left,const std::vector<int>& right,
    bool kleene,::cuda::stream_ref stream,rmm::device_async_resource_ref mr) {
  VELOX_CHECK_EQ(actual.size(),left.size()); VELOX_CHECK_EQ(left.size(),right.size());
  auto validity=::cudf::is_valid(actual,stream,mr);
  // The validity filter guards payload access; nonnullable branches avoid a count readback.
  ::cudf::column_view payload(actual.type(),actual.size(),actual.data<bool>(),nullptr,0);
  auto values=::cudf::copy_if_else(payload,validity->view(),validity->view(),stream,mr);
  auto packed=::cudf::interleave_columns(::cudf::table_view({validity->view(),values->view()}),stream,mr);
  std::vector<uint8_t> observed(packed->size());
  CUDF_CUDA_TRY(cudaMemcpyAsync(observed.data(),packed->view().data<bool>(),observed.size(),cudaMemcpyDeviceToHost,stream.get()));
  stream.sync();
  for (size_t i=0;i<left.size();++i) {
    const auto expected=booleanModel(left[i],right[i],kleene);
    VELOX_CHECK_EQ(bool(observed[2*i]),expected.has_value(),"Boolean validity at row {}",i);
    if (expected) VELOX_CHECK_EQ(bool(observed[2*i+1]),*expected,"Boolean value at row {}",i);
  }
}
template<class L,class R>
size_t strictBooleanForms(::cudf::data_type leftType,::cudf::data_type rightType,::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr) {
  size_t cases=0;
  for (int size:{9,33,65}) for (int offset:{0,1}) {
    std::vector<int> left,right;
    for (int i=0;i<size+offset;++i) { left.push_back((i/3)%3); right.push_back(i%3); }
    auto lhs=booleanInput<L>(leftType,left,stream,mr),rhs=booleanInput<R>(rightType,right,stream,mr);
    auto lv=::cudf::slice(lhs->view(),{offset,size+offset},stream)[0];
    auto rv=::cudf::slice(rhs->view(),{offset,size+offset},stream)[0];
    left.erase(left.begin(),left.begin()+offset); right.erase(right.begin(),right.begin()+offset);
    auto result=::cudf::binary_operation(lv,rv,::cudf::binary_operator::LOGICAL_AND,::cudf::data_type{::cudf::type_id::BOOL8},stream,mr);
    checkBooleans(result->view(),left,right,false,stream,mr); ++cases;
    for (int state:{0,1,2}) {
      ::cudf::numeric_scalar<std::conditional_t<std::is_same_v<L,int8_t>,bool,L>> scalarLeft(state==1 ? -1 : 0,state!=2,stream,mr);
      ::cudf::numeric_scalar<std::conditional_t<std::is_same_v<R,int8_t>,bool,R>> scalarRight(state==1 ? -1 : 0,state!=2,stream,mr);
      const std::vector<int> scalarStates(size,state);
      result=::cudf::binary_operation(scalarLeft,rv,::cudf::binary_operator::LOGICAL_AND,::cudf::data_type{::cudf::type_id::BOOL8},stream,mr);
      checkBooleans(result->view(),scalarStates,right,false,stream,mr); ++cases;
      result=::cudf::binary_operation(lv,scalarRight,::cudf::binary_operator::LOGICAL_AND,::cudf::data_type{::cudf::type_id::BOOL8},stream,mr);
      checkBooleans(result->view(),left,scalarStates,false,stream,mr); ++cases;
    }
  }
  return cases;
}
void booleanContracts() {
  rmm::cuda_stream owned; const ::cuda::stream_ref stream=owned; const auto mr=::cudf::get_current_device_resource_ref();
  auto cases=strictBooleanForms<int8_t,int8_t>(::cudf::data_type{::cudf::type_id::BOOL8},::cudf::data_type{::cudf::type_id::BOOL8},stream,mr);
  cases+=strictBooleanForms<int32_t,double>(::cudf::data_type{::cudf::type_id::INT32},::cudf::data_type{::cudf::type_id::FLOAT64},stream,mr);
  const std::vector<int> left{0,0,0,1,1,1,2,2,2},right{0,1,2,0,1,2,0,1,2};
  auto lhs=booleanInput<int8_t>(::cudf::data_type{::cudf::type_id::BOOL8},left,stream,mr,true);
  auto rhs=booleanInput<int8_t>(::cudf::data_type{::cudf::type_id::BOOL8},right,stream,mr,true);
  auto kleene=::cudf::binary_operation(lhs->view(),rhs->view(),::cudf::binary_operator::NULL_LOGICAL_AND,::cudf::data_type{::cudf::type_id::BOOL8},stream,mr);
  checkBooleans(kleene->view(),left,right,true,stream,mr);
  const std::vector<int> validLeft{0,0,1,1},validRight{0,1,0,1};
  lhs=booleanInput<int8_t>(::cudf::data_type{::cudf::type_id::BOOL8},validLeft,stream,mr);
  rhs=booleanInput<int8_t>(::cudf::data_type{::cudf::type_id::BOOL8},validRight,stream,mr);
  auto valid=::cudf::binary_operation(lhs->view(),rhs->view(),::cudf::binary_operator::LOGICAL_AND,::cudf::data_type{::cudf::type_id::BOOL8},stream,mr);
  checkBooleans(valid->view(),validLeft,validRight,false,stream,mr);
  std::cout<<"strict Boolean column/scalar cases="<<cases<<"; Kleene nine-state contrast: PASS\n";
}
void parallelDrivers(memory::MemoryPool* pool,bool cancel=false) {
  constexpr size_t drivers=4, count=32;
  const size_t batch=cancel ? 4 : 2;
  std::vector<Row> rows;
  for (size_t i=0;i<count;++i) {
    if (i%4==0) rows.push_back({std::nullopt,point(0,0)});
    else if (i%4==1) rows.push_back({"undemanded invalid WKB",point(0,0),false});
    else if (i%4==2) rows.push_back({emptyPolygon(),point(0,0)});
    else rows.push_back({rectangle(0,i+1,2),point(0,0)});
  }
  auto observed=std::make_shared<cugeo::geometry::velox::FunctionObservations>();
  auto plan=std::make_shared<SpatialFunctionNode>("parallel-area",source(pool,rows,batch,true),fields(),
      1,std::vector<uint32_t>{1},"area",3,cugeo::geometry::velox::FunctionLimits{},observed);
  auto state=std::make_shared<cugeo::geometry::velox::test::ParallelConsumers>(drivers,count);
  auto context=core::QueryCtx::Builder().executor(&state->executor).queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,std::to_string(batch)}}}).build();
  exec::Consumer consume=[state,cancel,count](RowVectorPtr output,bool done,ContinueFuture* future) {
    std::lock_guard lock(state->mutex); state->threads.insert(std::this_thread::get_id()); state->closed+=!output && !done;
    if (output) for (vector_size_t i=0;i<output->size();++i) {
      const auto row=output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i)-9007199254740993LL;
      VELOX_CHECK_GE(row,0); VELOX_CHECK_LT(row,count); ++state->seen[row];
      const auto area=output->childAt(4);
      VELOX_CHECK_EQ(area->isNullAt(i),row%4<2);
      if (row%4>=2) VELOX_CHECK_EQ(area->as<FlatVector<double>>()->valueAt(i),row%4==2 ? 0. : 2.*(row+1));
    }
    if (cancel && output) {
      state->backpressure.emplace_back("parallel cancellation consumer");
      *future=state->backpressure.back().getSemiFuture(); state->ready.notify_all();
      return exec::BlockingReason::kWaitForConsumer;
    }
    return exec::BlockingReason::kNotBlocked;
  };
  auto query=exec::Task::create("parallel-spatial",core::PlanFragment{plan},0,std::move(context),
      exec::Task::ExecutionMode::kParallel,std::move(consume));
  cugeo::geometry::velox::test::withTaskRetirement(query,state->executor,[&] {
    std::lock_guard lock(state->mutex); for (auto& promise:state->backpressure) promise.setValue(); state->backpressure.clear();
  },[&] {
    query->start(drivers);
    if (cancel) {
      std::vector<ContinuePromise> release;
      {
        std::unique_lock lock(state->mutex);
        VELOX_CHECK(state->ready.wait_for(lock,std::chrono::seconds(30),[&]{return state->backpressure.size()==drivers;}));
        release=std::move(state->backpressure);
      }
      // All four consumers apply backpressure after one page; no worker is
      // blocked on the test thread. Cancel before releasing the continuations.
      auto cancelled=query->requestCancel();
      for (auto& promise:release) promise.setValue();
      std::move(cancelled).get(std::chrono::seconds(30));
    }
    std::move(query->taskCompletionFuture()).get(std::chrono::seconds(30));
    VELOX_CHECK_EQ(query->state(),cancel ? exec::TaskState::kCanceled : exec::TaskState::kFinished);
    VELOX_CHECK_EQ(query->numOutputDrivers(),drivers);
    if (!cancel) VELOX_CHECK_EQ(query->taskStats().numCompletedDrivers,drivers);
    {
      std::lock_guard lock(state->mutex);
      // Parallel Values replicates the input once per driver; preserve every occurrence.
      for (size_t row=0;row<count;++row) VELOX_CHECK_EQ(state->seen[row],cancel && row>=batch ? 0 : drivers);
      VELOX_CHECK_EQ(state->closed,drivers); VELOX_CHECK_GE(state->threads.size(),2);
    }
    VELOX_CHECK_EQ(observed->demandedRows.load(),drivers*(cancel ? batch : count)/2);
    const auto stats=exec::toPlanStats(query->taskStats());
    VELOX_CHECK(stats.at("parallel-area").operatorStats.count("CuGeoSpatialFunction"));
    for (const auto& [id,value]:stats) if (id!="parallel-area") VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
    auto deleted=query->taskDeletionFuture(); query.reset();
    std::move(deleted).get(std::chrono::seconds(30));
  },state);
  std::cout<<"parallel GPU scalar drivers="<<drivers<<" cancelled="<<cancel
      <<" exact occurrences="<<drivers*(cancel ? batch : count)<<'\n';
}
using Expected=std::vector<std::vector<std::optional<double>>>;
// `check`, when set, also checks each output row i of expected row `row`.
using RowCheck=std::function<void(const RowVectorPtr& output,vector_size_t i,size_t row)>;
void execute(core::PlanNodePtr plan,size_t batch,const Expected& expected,
             const std::vector<std::string>& outputs,const std::vector<std::string>& operators,
             const RowCheck& check={}) {
  auto context=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,std::to_string(batch)}}}).build();
  auto task=exec::Task::create("spatial-functions",core::PlanFragment{plan},0,std::move(context),exec::Task::ExecutionMode::kSerial);
  std::vector<bool> seen(expected.size(),false);
  cugeo::geometry::velox::test::consumeRows(task,[&](const RowVectorPtr& output,vector_size_t i) {
    const auto row=output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i)-9007199254740993LL;
    VELOX_CHECK_GE(row,0); VELOX_CHECK_LT(row,expected.size()); VELOX_CHECK(!seen[row]); seen[row]=true;
    for (size_t value=0;value<outputs.size();++value) {
      auto column=output->childAt(plan->outputType()->getChildIdx(outputs[value]));
      VELOX_CHECK_EQ(column->isNullAt(i),!expected[row][value].has_value());
      if (expected[row][value]) {
        const auto kind=column->typeKind();
        const double actual=kind==TypeKind::BOOLEAN ? column->as<FlatVector<bool>>()->valueAt(i) : kind==TypeKind::INTEGER ?
            column->as<FlatVector<int32_t>>()->valueAt(i) : kind==TypeKind::BIGINT ? double(column->as<FlatVector<int64_t>>()->valueAt(i)) :
            column->as<FlatVector<double>>()->valueAt(i);
        const auto wanted=*expected[row][value];
        VELOX_CHECK_LE(std::abs(actual-wanted),1e-14*std::max(1.,std::abs(wanted)),"independent scalar oracle");
      }
    }
    if (check) check(output,i,row);
  });
  for (bool row:seen) VELOX_CHECK(row,"lost row in scalar projection");
  auto stats=exec::toPlanStats(task->taskStats());
  for (const auto& id:operators) VELOX_CHECK(stats.at(id).operatorStats.count("CuGeoSpatialFunction"));
  for (const auto& [id,value]:stats) if (id!=plan->id()) VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
}
// The XY of an exported XY Point WKB.
std::pair<double,double> pointXy(StringView wkb) {
  uint32_t type; double x,y;
  VELOX_CHECK_EQ(wkb.size(),21); VELOX_CHECK_EQ(wkb.data()[0],1);
  std::memcpy(&type,wkb.data()+1,4); std::memcpy(&x,wkb.data()+5,8); std::memcpy(&y,wkb.data()+13,8);
  VELOX_CHECK_EQ(type,1u,"an XY Point");
  return {x,y};
}
void guarded(memory::MemoryPool* pool,size_t batch,bool malformedDemand=false) {
  std::vector<Row> rows{{rectangle(0,6,4),point(0,0)}, {emptyPolygon(),point(3,2)},
      {std::nullopt,"invalid reference"}, {"invalid polygon",point(0,0),malformedDemand},
      {rectangle(0,6,4),"invalid reference",std::nullopt}, {rectangle(2,4,2),point(7,6)}};
  auto declarations=fields(); auto area=std::make_shared<cugeo::geometry::velox::FunctionObservations>();
  auto distance=std::make_shared<cugeo::geometry::velox::FunctionObservations>();
  core::PlanNodePtr plan=std::make_shared<SpatialFunctionNode>("area",source(pool,rows,batch),declarations,
      1,std::vector<uint32_t>{1},"area",3,cugeo::geometry::velox::FunctionLimits{},area);
  declarations.push_back({101,4,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("distance",plan,declarations,3,std::vector<uint32_t>{1,2},
      "distance",3,cugeo::geometry::velox::FunctionLimits{},distance);
  declarations.push_back({102,4,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("centroid",plan,declarations,2,std::vector<uint32_t>{1},"centroid",3);
  // PostGIS: the rectangles' centres, POINT EMPTY (NaN NaN in WKB) for EMPTY, NULL where not demanded.
  const std::vector<std::optional<std::pair<double,double>>> centroids{std::pair{3.,2.},
      std::pair{NAN,NAN},std::nullopt,std::nullopt,std::nullopt,std::pair{3.,1.}};
  const auto centroid=plan->outputType()->getChildIdx("centroid");
  execute(plan,batch,{{24.,0.},{0.,std::nullopt},{std::nullopt,std::nullopt},
      {std::nullopt,std::nullopt},{std::nullopt,std::nullopt},{4.,5.}}, {"area","distance"},{"area","distance","centroid"},
      [&](const RowVectorPtr& output,vector_size_t i,size_t row) {
    const auto& column=*output->childAt(centroid);
    VELOX_CHECK_EQ(column.isNullAt(i),!centroids[row].has_value(),"guarded PostGIS centroid NULL at row {}",row);
    if (!centroids[row]) return;
    const auto [x,y]=pointXy(column.as<FlatVector<StringView>>()->valueAt(i)); const auto [wx,wy]=*centroids[row];
    const auto near=[](double got,double want) { return std::isnan(want) ? std::isnan(got) : std::abs(got-want)<=1e-14*std::abs(want); };
    VELOX_CHECK(near(x,wx) && near(y,wy),"guarded PostGIS centroid at row {}: {} {}",row,x,y);
  });
  VELOX_CHECK_EQ(area->demandedRows.load(),3); VELOX_CHECK_EQ(area->decodedRows.load(),3);
  VELOX_CHECK_EQ(distance->demandedRows.load(),3); VELOX_CHECK_EQ(distance->decodedRows.load(),6);
}
void mixedPayload(memory::MemoryPool* pool,size_t batch,bool rewrite) {
  const std::vector<std::optional<std::string>> payloads{
      point(1,2),rectangle(0,2,2),std::nullopt,emptyPolygon(),
      point(1,2),rectangle(0,2,2),std::nullopt,emptyPolygon()};
  auto type=ROW({"id","shape","payload"},{BIGINT(),VARBINARY(),VARBINARY()});
  std::vector<RowVectorPtr> inputs;
  for (size_t begin=0;begin<payloads.size();begin+=batch) {
    auto rows=BaseVector::create<RowVector>(type,std::min(batch,payloads.size()-begin),pool);
    for (vector_size_t i=0;i<rows->size();++i) {
      const auto row=begin+i;
      rows->childAt(0)->as<FlatVector<int64_t>>()->set(i,row%4);
      const auto shapeBytes=rectangle(0,2,2);
      rows->childAt(1)->as<FlatVector<StringView>>()->set(i,StringView(shapeBytes));
      rows->childAt(1)->setNull(i,row%4==2);
      const auto payloadBytes=payloads[row].value_or("");
      rows->childAt(2)->as<FlatVector<StringView>>()->set(i,StringView(payloadBytes));
      rows->childAt(2)->setNull(i,!payloads[row]);
    }
    inputs.push_back(std::move(rows));
  }
  auto source=std::make_shared<core::ValuesNode>("mixed-input",std::move(inputs));
  const std::vector<CuGeoGeometryFragmentField> declarations{{1,3,0,0,0},{2,7,1,4,1},{3,7,1,5,0}};
  core::PlanNodePtr plan;
  if (rewrite) {
    std::vector<core::TypedExprPtr> columns;
    for (size_t i=0;i<type->size();++i)
      columns.push_back(std::make_shared<core::FieldAccessTypedExpr>(type->childAt(i),type->nameOf(i)));
    columns.push_back(std::make_shared<core::CallTypedExpr>(DOUBLE(),
        std::vector<core::TypedExprPtr>{columns[1]},"bound_area"));
    auto project=std::make_shared<core::ProjectNode>("mixed-area",
        std::vector<std::string>{"id","shape","payload","area"},columns,source);
    plan=cugeo::geometry::velox::insertSpatialFragments(project,{{"mixed-input",declarations}},{{{"bound_area",1}},{},{}});
  } else plan=std::make_shared<SpatialFunctionNode>("mixed-area",source,declarations,1,std::vector<uint32_t>{1},"area");
  auto context=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,std::to_string(batch)}}}).build();
  auto task=exec::Task::create("mixed-payload",core::PlanFragment{plan},0,std::move(context),exec::Task::ExecutionMode::kSerial);
  using Output=std::tuple<int64_t,std::optional<std::string>,std::optional<std::string>,std::optional<double>>;
  std::vector<Output> actual,expected;
  cugeo::geometry::velox::test::consumeRows(task,[&](const RowVectorPtr& output,vector_size_t i) {
    auto bytes=[&](size_t channel)->std::optional<std::string> {
      const auto value=output->childAt(channel);
      return value->isNullAt(i) ? std::nullopt : std::optional{value->as<FlatVector<StringView>>()->valueAt(i).str()};
    };
    const auto area=output->childAt(3);
    actual.emplace_back(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i),bytes(1),bytes(2),
        area->isNullAt(i) ? std::nullopt : std::optional{area->as<FlatVector<double>>()->valueAt(i)});
  });
  for (size_t row=0;row<payloads.size();++row) expected.emplace_back(row%4,
      row%4==2 ? std::nullopt : std::optional{rectangle(0,2,2)},payloads[row],
      row%4==2 ? std::nullopt : std::optional{4.});
  std::sort(actual.begin(),actual.end()); std::sort(expected.begin(),expected.end());
  VELOX_CHECK(actual==expected,"mixed payload bytes, NULLs and duplicate full rows must survive scalar execution");
}
// restoreDemandedRows: rows where demand is false are NULL, dense NULLs stay
// NULL, and a fixed-width result holds zero bytes under every NULL. Every
// allocation starts as poison; the unwritten column shows the check sees bytes
// nothing wrote.
template<class T>
void restoredPayload(::cudf::type_id id) {
  rmm::cuda_stream owned; const ::cuda::stream_ref stream=owned; const ::cudf::data_type type{id};
  constexpr uint8_t poison=0xA5;
  // BOOL8 stores one byte per row; odd values are true.
  using S=std::conditional_t<std::is_same_v<T,bool>,uint8_t,T>;
  auto value=[](int n) { return std::is_same_v<T,bool> ? S(n%2) : S(n); };
  rmm::mr::callback_memory_resource resource(
      [](size_t bytes,::cuda::stream_ref stream,void*)->void* {
        void* pointer=rmm::mr::cuda_memory_resource{}.allocate(stream,bytes,256);
        CUDF_CUDA_TRY(cudaMemsetAsync(pointer,poison,bytes,stream.get()));
        return pointer;
      },
      [](void* pointer,size_t bytes,::cuda::stream_ref stream,void*) {
        rmm::mr::cuda_memory_resource{}.deallocate(stream,pointer,bytes,256);
      });
  const rmm::device_async_resource_ref mr{resource};
  auto upload=[&](::cudf::data_type type,const auto& host) {
    auto column=::cudf::make_numeric_column(type,host.size(),::cudf::mask_state::UNALLOCATED,stream,mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().head(),host.data(),host.size()*sizeof(host[0]),
        cudaMemcpyHostToDevice,stream.get()));
    return column;
  };
  auto bytes=[&](::cudf::column_view column) {
    std::vector<uint8_t> out(column.size()*sizeof(S));
    CUDF_CUDA_TRY(cudaMemcpyAsync(out.data(),column.head(),out.size(),cudaMemcpyDeviceToHost,stream.get()));
    stream.sync();
    return out;
  };
  auto unwritten=::cudf::make_numeric_column(type,2,::cudf::mask_state::UNALLOCATED,stream,mr);
  for (auto byte:bytes(unwritten->view())) VELOX_CHECK_EQ(byte,poison,"the witness sees unwritten bytes");
  // Rows 1..3 are the dense input: 3, NULL over a nonzero payload, 4.
  const std::vector<S> denseValues{value(7),value(3),value(9),value(4)};
  auto dense=upload(type,denseValues);
  dense->set_null_mask(::cudf::create_null_mask(4,::cudf::mask_state::ALL_VALID,stream,mr),0);
  ::cudf::set_null_mask(dense->mutable_view().null_mask(),2,3,false,stream); dense->set_null_count(1);
  const auto view=::cudf::slice(dense->view(),{1,4},stream)[0];
  const std::vector<std::optional<S>> values{value(3),std::nullopt,value(4)};
  // Each demand's first row is dropped by its slice.
  for (const std::vector<uint8_t>& demand:{std::vector<uint8_t>{1,0,1,1,0,1},{0,1,0,1,0,1},{0,1,1,1}}) {
    auto mask=upload(::cudf::data_type{::cudf::type_id::BOOL8},demand);
    const auto rows=::cudf::slice(mask->view(),{1,int(demand.size())},stream)[0];
    auto restored=cugeo::geometry::velox::restoreDemandedRows(view,rows,stream,mr);
    VELOX_CHECK_EQ(restored->size(),rows.size());
    auto valid=::cudf::is_valid(restored->view(),stream,mr);
    std::vector<uint8_t> flags(rows.size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(flags.data(),valid->view().head(),flags.size(),cudaMemcpyDeviceToHost,stream.get()));
    const auto payload=bytes(restored->view());
    ::cudf::size_type expectedNulls=0;
    for (size_t row=1,next=0;row<demand.size();++row) {
      const auto expected=demand[row] ? values[next++] : std::nullopt;
      VELOX_CHECK_EQ(bool(flags[row-1]),expected.has_value(),"validity of row {}",row-1);
      expectedNulls+=!expected.has_value();
      const S want=expected.value_or(S{});
      VELOX_CHECK(std::memcmp(payload.data()+(row-1)*sizeof(S),&want,sizeof(S))==0,
          "row {}: the value, or zero bytes under NULL",row-1);
    }
    VELOX_CHECK_EQ(restored->null_count(),expectedNulls,"restored NULL count");
  }
}
// Exact rows of each fixed-width result kind, with demand mixed in both orders,
// all-NULL and all-demanded batches when batch is 2.
void demandKinds(memory::MemoryPool* pool,size_t batch) {
  const std::vector<Row> rows{{std::nullopt,point(0,0)},{rectangle(0,6,4),point(0,0)},
      {rectangle(2,4,2),point(7,6)},{rectangle(0,6,4),point(0,0),false},
      {std::nullopt,"invalid reference"},{std::nullopt,point(0,0),std::nullopt},
      {rectangle(0,6,4),point(0,0)},{emptyPolygon(),point(0,0)},
      {emptyPolygon(),point(3,2)},{rectangle(2,4,2),std::nullopt},
      {rectangle(2,4,2),point(7,6)},{std::nullopt,point(0,0)}};
  // Presto's NPoints of a one-ring Polygon of five positions and of EMPTY.
  std::optional<double> ring,empty;
  for (const auto& row:presto_scalar_oracle::kRows) {
    if (std::string(row.name)=="ccw_polygon") ring=double(row.npoints);
    if (std::string(row.name)=="empty_polygon") empty=double(row.npoints);
  }
  VELOX_CHECK(ring && empty);
  // area, distance, dwithin 5, NPoints (Int32), unguarded Presto NPoints (bigint)
  const auto none=std::nullopt;
  const Expected expected{{none,none,none,none,none},{24.,0.,1.,5.,ring},{4.,5.,1.,5.,ring},
      {none,none,none,none,ring},{none,none,none,none,none},{none,none,none,none,none},
      {24.,0.,1.,5.,ring},{0.,none,0.,0.,empty},{0.,none,0.,0.,empty},{4.,none,none,5.,ring},
      {4.,5.,1.,5.,ring},{none,none,none,none,none}};
  auto declarations=fields();
  core::PlanNodePtr plan=std::make_shared<SpatialFunctionNode>("payload-area",source(pool,rows,batch),
      declarations,CUGEO_GEOMETRY_FUNCTION_AREA,std::vector<uint32_t>{1},"area",3);
  declarations.push_back({101,CUGEO_GEOMETRY_FIELD_FLOAT64,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("payload-distance",plan,declarations,
      CUGEO_GEOMETRY_FUNCTION_DISTANCE,std::vector<uint32_t>{1,2},"distance",3);
  declarations.push_back({111,CUGEO_GEOMETRY_FIELD_FLOAT64,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("payload-near",plan,declarations,
      CUGEO_GEOMETRY_FUNCTION_DWITHIN,std::vector<uint32_t>{1,2},"near",3,cugeo::geometry::velox::FunctionLimits{},
      nullptr,cugeo::geometry::velox::FunctionRadius{CUGEO_GEOMETRY_RADIUS_VALUE,5.});
  declarations.push_back({121,CUGEO_GEOMETRY_FIELD_BOOLEAN,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("payload-vertices",plan,declarations,
      CUGEO_GEOMETRY_FUNCTION_NPOINTS,std::vector<uint32_t>{1},"vertices",3);
  declarations.push_back({131,CUGEO_GEOMETRY_FIELD_INT32,1,0,0});
  declarations[1].assurance=CUGEO_GEOMETRY_ASSURANCE_MISSING;
  plan=std::make_shared<SpatialFunctionNode>("payload-npoints",plan,declarations,
      CUGEO_GEOMETRY_FUNCTION_NPOINTS,std::vector<uint32_t>{1},"npoints",UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},
      nullptr,cugeo::geometry::velox::FunctionRadius{},CUGEO_GEOMETRY_PROFILE_PRESTO);
  const std::vector<std::string> outputs{"area","distance","near","vertices","npoints"};
  execute(plan,batch,expected,outputs,{"payload-area","payload-distance","payload-near","payload-vertices","payload-npoints"});
  std::cout<<"fixed-width demand orders rows="<<rows.size()<<" batch="<<batch<<": PASS\n";
}
void nullableGuardRows(memory::MemoryPool* pool,size_t batch) {
  std::vector<Row> rows;
  for (size_t i=0;i<36;++i) {
    const auto state=i%9;
    rows.push_back({state/3==0 ? std::nullopt : std::optional{rectangle(0,2,2)},point(0,0),
        state%3==2 ? std::nullopt : std::optional{state%3==1}});
  }
  auto type=ROW({"id","shape","reference","guard"},{BIGINT(),VARBINARY(),VARBINARY(),BOOLEAN()});
  std::vector<RowVectorPtr> inputs;
  for (size_t begin=0;begin<rows.size();begin+=batch) {
    auto input=BaseVector::create<RowVector>(type,std::min(batch,rows.size()-begin),pool);
    for (vector_size_t i=0;i<input->size();++i) {
      const auto row=begin+i;
      input->childAt(0)->as<FlatVector<int64_t>>()->set(i,9007199254740993LL+row%9);
      for (auto [channel,value]:{std::pair{1,&rows[row].shape},{2,&rows[row].reference}}) {
        const auto storage=value->value_or("");
        input->childAt(channel)->as<FlatVector<StringView>>()->set(i,StringView(storage));
        input->childAt(channel)->setNull(i,!value->has_value());
      }
      input->childAt(3)->as<FlatVector<bool>>()->set(i,rows[row].guard.value_or(false));
      input->childAt(3)->setNull(i,!rows[row].guard.has_value());
    }
    inputs.push_back(std::move(input));
  }
  auto declarations=fields();
  core::PlanNodePtr plan=std::make_shared<SpatialFunctionNode>("nullable-area",
      std::make_shared<core::ValuesNode>("nullable-input",std::move(inputs)),declarations,
      1,std::vector<uint32_t>{1},"area",3);
  declarations.push_back({101,4,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("nullable-distance",plan,declarations,3,std::vector<uint32_t>{1,2},"distance",3);
  auto context=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,std::to_string(batch)}}}).build();
  auto task=exec::Task::create("nullable-guards",core::PlanFragment{plan},0,std::move(context),exec::Task::ExecutionMode::kSerial);
  using Output=std::tuple<int64_t,std::optional<std::string>,std::optional<std::string>,std::optional<bool>,std::optional<double>,std::optional<double>>;
  std::vector<Output> actual,expected;
  cugeo::geometry::velox::test::consumeRows(task,[&](const RowVectorPtr& output,vector_size_t i) {
    auto bytes=[&](size_t c)->std::optional<std::string> { const auto v=output->childAt(c);
      return v->isNullAt(i) ? std::nullopt : std::optional{v->as<FlatVector<StringView>>()->valueAt(i).str()}; };
    auto number=[&](size_t c)->std::optional<double> { const auto v=output->childAt(c);
      return v->isNullAt(i) ? std::nullopt : std::optional{v->as<FlatVector<double>>()->valueAt(i)}; };
    const auto guard=output->childAt(3);
    actual.emplace_back(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i),bytes(1),bytes(2),
        guard->isNullAt(i) ? std::nullopt : std::optional{guard->as<FlatVector<bool>>()->valueAt(i)},number(4),number(5));
  });
  for (size_t i=0;i<rows.size();++i) {
    const auto& row=rows[i]; const bool demanded=row.shape && row.guard.value_or(false);
    expected.emplace_back(9007199254740993LL+i%9,row.shape,row.reference,row.guard,
        demanded ? std::optional{4.} : std::nullopt,demanded ? std::optional{0.} : std::nullopt);
  }
  std::sort(actual.begin(),actual.end()); std::sort(expected.begin(),expected.end());
  VELOX_CHECK(actual==expected,"nullable guard complete carried rows, NULLs and duplicate occurrence bag");
  std::cout<<"nullable guard full rows="<<actual.size()<<" batch="<<batch<<": PASS\n";
}
void geometryChain(memory::MemoryPool* pool,size_t batch) {
  std::vector<Row> rows{{rectangle(0,6,4),point(0,0)},{rectangle(2,4,2),point(0,0)},
      {emptyPolygon(),point(0,0)},{std::nullopt,point(0,0)}};
  auto declarations=fields(); auto centroid=std::make_shared<cugeo::geometry::velox::FunctionObservations>();
  core::PlanNodePtr plan=std::make_shared<SpatialFunctionNode>("centroid",source(pool,rows,batch),declarations,
      2,std::vector<uint32_t>{1},"centroid",UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},centroid);
  declarations.push_back({111,7,1,1,1});
  plan=std::make_shared<SpatialFunctionNode>("xmin",plan,declarations,4,std::vector<uint32_t>{4},"xmin");
  declarations.push_back({121,4,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("metric",plan,declarations,3,std::vector<uint32_t>{4,2},"metric");
  declarations.push_back({131,4,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("vertices",plan,declarations,5,std::vector<uint32_t>{4},"vertices");
  execute(plan,batch,{{3.,std::sqrt(13.),1.},{3.,std::sqrt(10.),1.},
      {std::nullopt,std::nullopt,0.},{std::nullopt,std::nullopt,std::nullopt}},
      {"xmin","metric","vertices"},{"centroid","xmin","metric","vertices"});
  VELOX_CHECK_EQ(centroid->demandedRows.load(),3); VELOX_CHECK_GT(centroid->exports.load(),0);
}
// An EWKB row carrying its own SRID under the SRID 0 every Velox geometry
// column declares: PostgreSQL answers (srid_mismatch_oracle's
// csv_ewkb_declared_0), so the row is a data-contract violation, neither a
// refusal nor an evaluation error.
void declaredSrid(memory::MemoryPool* pool) {
  const auto& entry=srid_mismatch_oracle::find("csv_ewkb_declared_0");
  VELOX_CHECK(!entry.sqlstate && entry.declared_srid==0 && entry.srid!=0);
  std::string ewkb;
  for (const char* hex=entry.input;hex[0] && hex[1];hex+=2) ewkb.push_back(char(std::stoi(std::string(hex,2),nullptr,16)));
  auto plan=std::make_shared<SpatialFunctionNode>("srid-distance",source(pool,{{rectangle(0,6,4),ewkb}},1),fields(),
      3,std::vector<uint32_t>{1,2},"metric",UINT32_MAX);
  bool contract=false;
  try { execute(plan,1,{{0.}},{"metric"},{"srid-distance"}); }
  catch (const std::exception& error) {
    contract=cugeo::geometry::velox::dataContract(error) && !cugeo::geometry::velox::refusalClass(error) &&
        !cugeo::geometry::velox::evaluationError(error);
  }
  VELOX_CHECK(contract,"an SRID under declared SRID 0 is a data-contract violation");
}
// Area, NPoints and Centroid under the Presto profile, row for row against
// Presto's native CPU worker (presto_scalar_oracle): the Polygon cases in a
// Polygon column and the Point cases in a Point column, each beside NULLs in
// the other, over unchecked geometry. Z, M and an EWKB SRID decode as Velox
// decodes them; NPoints publishes Presto's bigint; Centroid is NULL for an
// EMPTY row, a Point's exactly the oracle's and a Polygon's within the
// profile's band |got - want| <= 2^-45 S + 2^-510 per coordinate.
std::optional<std::string> oracleWkb(const char* hex) {
  if (!hex) return std::nullopt;
  std::string wkb;
  for (;hex[0] && hex[1];hex+=2) wkb.push_back(char(std::stoi(std::string(hex,2),nullptr,16)));
  return wkb;
}
// Row i of a Presto Centroid column against the oracle's row `want`.
void checkPrestoCentroid(const BaseVector& column,vector_size_t i,const presto_scalar_oracle::Row& want) {
  const auto name=std::string("Presto centroid of ")+want.name;
  if (std::string(want.name)=="nan_point") {
    VELOX_CHECK(!column.isNullAt(i),"{}: cuGeo's listed answer is the Point",name);
    const auto [x,y]=pointXy(column.as<FlatVector<StringView>>()->valueAt(i));
    VELOX_CHECK(std::isnan(x) && y==1.,"{}: cuGeo's listed answer is the Point",name);
    return;
  }
  VELOX_CHECK_EQ(column.isNullAt(i),!want.centroid_present,"{}",name);
  if (column.isNullAt(i)) return;
  const auto [x,y]=pointXy(column.as<FlatVector<StringView>>()->valueAt(i));
  const double band=want.family==CUGEO_GEOMETRY_FAMILY_POINT ? 0. : std::ldexp(want.scale,-45)+std::ldexp(1.,-510);
  VELOX_CHECK(std::abs(x-want.centroid_x)<=band && std::abs(y-want.centroid_y)<=band,
      "{}: {} {}, want {} {}",name,x,y,want.centroid_x,want.centroid_y);
}
void prestoScalars(memory::MemoryPool* pool,size_t batch) {
  const std::vector<CuGeoGeometryFragmentField> declarations{{91,3,0,0,0},
      {7,7,1,1u<<(CUGEO_GEOMETRY_FAMILY_POLYGON-1),CUGEO_GEOMETRY_ASSURANCE_MISSING},
      {501,7,1,1u<<(CUGEO_GEOMETRY_FAMILY_POINT-1),CUGEO_GEOMETRY_ASSURANCE_MISSING},{31,1,1,0,0}};
  for (uint32_t family:{CUGEO_GEOMETRY_FAMILY_POLYGON,CUGEO_GEOMETRY_FAMILY_POINT}) {
    std::vector<Row> rows; Expected expected; std::vector<const presto_scalar_oracle::Row*> oracle;
    for (const auto& row:presto_scalar_oracle::kRows) {
      if (row.family!=family) continue;
      oracle.push_back(&row);
      const auto wkb=oracleWkb(row.wkb);
      rows.push_back(family==CUGEO_GEOMETRY_FAMILY_POLYGON ? Row{wkb,std::nullopt} : Row{std::nullopt,wkb});
      // A divergence the Presto profile's definition lists: Velox decodes a
      // Point with a NaN ordinate as POINT EMPTY (0 points, NULL centroid);
      // cuGeo keeps it (1 point, the Point as its centroid).
      const bool nanPoint=std::string(row.name)=="nan_point";
      if (nanPoint) VELOX_CHECK(row.npoints==0 && !row.centroid_present,"Presto decodes a NaN Point as EMPTY");
      expected.push_back({row.present ? std::optional{row.area} : std::nullopt,
          row.present ? std::optional{nanPoint ? 1. : double(row.npoints)} : std::nullopt});
    }
    VELOX_CHECK(!rows.empty(),"the oracle holds rows of family {}",family);
    const uint32_t channel=family==CUGEO_GEOMETRY_FAMILY_POLYGON ? 1u : 2u;
    core::PlanNodePtr plan=std::make_shared<SpatialFunctionNode>("presto-area",source(pool,rows,batch),declarations,
        CUGEO_GEOMETRY_FUNCTION_AREA,std::vector<uint32_t>{channel},"area",
        UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},std::make_shared<cugeo::geometry::velox::FunctionObservations>(),
        cugeo::geometry::velox::FunctionRadius{},CUGEO_GEOMETRY_PROFILE_PRESTO);
    auto withArea=declarations; withArea.push_back({111,CUGEO_GEOMETRY_FIELD_FLOAT64,1,0,0});
    plan=std::make_shared<SpatialFunctionNode>("presto-npoints",plan,withArea,
        CUGEO_GEOMETRY_FUNCTION_NPOINTS,std::vector<uint32_t>{channel},"npoints",
        UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},std::make_shared<cugeo::geometry::velox::FunctionObservations>(),
        cugeo::geometry::velox::FunctionRadius{},CUGEO_GEOMETRY_PROFILE_PRESTO);
    VELOX_CHECK(plan->outputType()->findChild("npoints")->kind()==TypeKind::BIGINT,"Presto ST_NumPoints is bigint");
    auto withNPoints=withArea; withNPoints.push_back({121,CUGEO_GEOMETRY_FIELD_INT64,1,0,0});
    plan=std::make_shared<SpatialFunctionNode>("presto-centroid",plan,withNPoints,
        CUGEO_GEOMETRY_FUNCTION_CENTROID,std::vector<uint32_t>{channel},"centroid",
        UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},std::make_shared<cugeo::geometry::velox::FunctionObservations>(),
        cugeo::geometry::velox::FunctionRadius{},CUGEO_GEOMETRY_PROFILE_PRESTO);
    const auto centroid=plan->outputType()->getChildIdx("centroid");
    execute(plan,batch,expected,{"area","npoints"},{"presto-area","presto-npoints","presto-centroid"},
        [&](const RowVectorPtr& output,vector_size_t i,size_t row) {
      checkPrestoCentroid(*output->childAt(centroid),i,*oracle[row]);
    });
  }
}
// Area, NPoints and Centroid under the Presto profile with a guard (the
// fragment's CASE WHEN guard THEN call ELSE NULL END) over every
// presto_scalar_oracle row with a guard that is TRUE, FALSE and NULL: a TRUE
// row is the oracle's (the NaN Point's NPoints and Centroid are cuGeo's listed
// answers), every other row is NULL.
void prestoGuarded(memory::MemoryPool* pool,size_t batch) {
  const std::vector<CuGeoGeometryFragmentField> declarations{{91,3,0,0,0},
      {7,7,1,1u<<(CUGEO_GEOMETRY_FAMILY_POLYGON-1),CUGEO_GEOMETRY_ASSURANCE_MISSING},
      {501,7,1,1u<<(CUGEO_GEOMETRY_FAMILY_POINT-1),CUGEO_GEOMETRY_ASSURANCE_MISSING},{31,1,1,0,0}};
  for (uint32_t family:{CUGEO_GEOMETRY_FAMILY_POLYGON,CUGEO_GEOMETRY_FAMILY_POINT}) {
    std::vector<Row> rows; Expected expected;
    std::vector<std::pair<const presto_scalar_oracle::Row*,std::optional<bool>>> oracle;
    for (const auto& row:presto_scalar_oracle::kRows) {
      if (row.family!=family) continue;
      const auto wkb=oracleWkb(row.wkb);
      const bool nanPoint=std::string(row.name)=="nan_point";
      for (const std::optional<bool> guard:{std::optional{true},std::optional{false},std::optional<bool>{}}) {
        oracle.push_back({&row,guard});
        rows.push_back(family==CUGEO_GEOMETRY_FAMILY_POLYGON ? Row{wkb,std::nullopt,guard} : Row{std::nullopt,wkb,guard});
        const bool selected=row.present && guard==true;
        expected.push_back({selected ? std::optional{row.area} : std::nullopt,
            selected ? std::optional{nanPoint ? 1. : double(row.npoints)} : std::nullopt});
      }
    }
    const uint32_t channel=family==CUGEO_GEOMETRY_FAMILY_POLYGON ? 1u : 2u;
    core::PlanNodePtr plan=std::make_shared<SpatialFunctionNode>("presto-guarded-area",source(pool,rows,batch),declarations,
        CUGEO_GEOMETRY_FUNCTION_AREA,std::vector<uint32_t>{channel},"area",3,cugeo::geometry::velox::FunctionLimits{},
        std::make_shared<cugeo::geometry::velox::FunctionObservations>(),cugeo::geometry::velox::FunctionRadius{},CUGEO_GEOMETRY_PROFILE_PRESTO);
    auto withArea=declarations; withArea.push_back({111,CUGEO_GEOMETRY_FIELD_FLOAT64,1,0,0});
    plan=std::make_shared<SpatialFunctionNode>("presto-guarded-npoints",plan,withArea,
        CUGEO_GEOMETRY_FUNCTION_NPOINTS,std::vector<uint32_t>{channel},"npoints",3,cugeo::geometry::velox::FunctionLimits{},
        std::make_shared<cugeo::geometry::velox::FunctionObservations>(),cugeo::geometry::velox::FunctionRadius{},CUGEO_GEOMETRY_PROFILE_PRESTO);
    auto withNPoints=withArea; withNPoints.push_back({121,CUGEO_GEOMETRY_FIELD_INT64,1,0,0});
    plan=std::make_shared<SpatialFunctionNode>("presto-guarded-centroid",plan,withNPoints,
        CUGEO_GEOMETRY_FUNCTION_CENTROID,std::vector<uint32_t>{channel},"centroid",3,cugeo::geometry::velox::FunctionLimits{},
        std::make_shared<cugeo::geometry::velox::FunctionObservations>(),cugeo::geometry::velox::FunctionRadius{},CUGEO_GEOMETRY_PROFILE_PRESTO);
    const auto centroid=plan->outputType()->getChildIdx("centroid");
    execute(plan,batch,expected,{"area","npoints"},{"presto-guarded-area","presto-guarded-npoints","presto-guarded-centroid"},
        [&](const RowVectorPtr& output,vector_size_t i,size_t row) {
      const auto& [want,guard]=oracle[row]; const auto& column=*output->childAt(centroid);
      if (want->present && guard==true) checkPrestoCentroid(column,i,*want);
      else VELOX_CHECK(column.isNullAt(i),"guarded Presto centroid of {} is NULL where the guard is not TRUE",want->name);
    });
  }
}
// Distance under the Presto profile, pair for pair against Presto's native CPU
// worker (presto_scalar_oracle kDistanceRows): every ordered pair of the
// oracle's cases over unchecked geometry, each operand column declared with
// its case's family. A pair is NULL where Presto's is, else within the
// profile's band |got - want| <= 2^-45 S + 2^-510, S the pair's largest finite
// coordinate magnitude.
void prestoDistance(memory::MemoryPool* pool,size_t batch) {
  const auto declared=[](uint32_t family) { return 1u<<(family-1); };
  for (uint32_t left:{CUGEO_GEOMETRY_FAMILY_POLYGON,CUGEO_GEOMETRY_FAMILY_POINT})
    for (uint32_t right:{CUGEO_GEOMETRY_FAMILY_POLYGON,CUGEO_GEOMETRY_FAMILY_POINT}) {
      const std::vector<CuGeoGeometryFragmentField> declarations{{91,3,0,0,0},
          {7,7,1,declared(left),CUGEO_GEOMETRY_ASSURANCE_MISSING},
          {501,7,1,declared(right),CUGEO_GEOMETRY_ASSURANCE_MISSING},{31,1,1,0,0}};
      std::vector<Row> rows; Expected expected; std::vector<const presto_scalar_oracle::DistanceRow*> oracle;
      for (const auto& pair:presto_scalar_oracle::kDistanceRows) {
        const auto& a=presto_scalar_oracle::kRows[pair.left]; const auto& b=presto_scalar_oracle::kRows[pair.right];
        if (a.family!=left || b.family!=right) continue;
        rows.push_back({oracleWkb(a.wkb),oracleWkb(b.wkb)}); expected.emplace_back(); oracle.push_back(&pair);
      }
      VELOX_CHECK(!rows.empty(),"the oracle holds distance rows of families {} {}",left,right);
      core::PlanNodePtr plan=std::make_shared<SpatialFunctionNode>("presto-distance",source(pool,rows,batch),declarations,
          CUGEO_GEOMETRY_FUNCTION_DISTANCE,std::vector<uint32_t>{1,2},"distance",UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},
          std::make_shared<cugeo::geometry::velox::FunctionObservations>(),cugeo::geometry::velox::FunctionRadius{},CUGEO_GEOMETRY_PROFILE_PRESTO);
      const auto distance=plan->outputType()->getChildIdx("distance");
      execute(plan,batch,expected,{},{"presto-distance"},[&](const RowVectorPtr& output,vector_size_t i,size_t row) {
        const auto& want=*oracle[row]; const auto& column=output->childAt(distance);
        const auto name=std::string("Presto distance of ")+presto_scalar_oracle::kRows[want.left].name+" and "+
            presto_scalar_oracle::kRows[want.right].name;
        VELOX_CHECK_EQ(column->isNullAt(i),!want.present,"{}",name);
        if (column->isNullAt(i)) return;
        const double got=column->as<FlatVector<double>>()->valueAt(i);
        VELOX_CHECK(std::abs(got-want.distance)<=std::ldexp(want.scale,-45)+std::ldexp(1.,-510),
            "{}: {}, want {}",name,got,want.distance);
      });
    }
}
void strictNull(memory::MemoryPool* pool) {
  const std::vector<Row> rows{{"invalid polygon",std::nullopt},{std::nullopt,"invalid reference"}};
  auto observed=std::make_shared<cugeo::geometry::velox::FunctionObservations>();
  auto plan=std::make_shared<SpatialFunctionNode>("null-distance",source(pool,rows,1),fields(),
      3,std::vector<uint32_t>{1,2},"metric",UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},observed);
  execute(plan,1,{{std::nullopt},{std::nullopt}},{"metric"},{"null-distance"});
  VELOX_CHECK_EQ(observed->decodedRows.load(),0);
}
void predicates(memory::MemoryPool* pool,size_t batch) {
  const std::vector<Row> rows{{rectangle(0,6,4),point(0,0)},
      {rectangle(2,4,2),point(7,6)}, {emptyPolygon(),point(0,0)},
      {std::nullopt,"invalid reference"}, {"invalid polygon",point(0,0),false},
      {rectangle(0,6,4),"invalid reference",std::nullopt}};
  for (double radius:{0.,5.,std::numeric_limits<double>::quiet_NaN(),std::numeric_limits<double>::infinity()}) {
    auto observed=std::make_shared<cugeo::geometry::velox::FunctionObservations>();
    auto plan=std::make_shared<SpatialFunctionNode>("predicate",source(pool,rows,batch),fields(),
        6,std::vector<uint32_t>{1,2},"near",3,cugeo::geometry::velox::FunctionLimits{},observed,cugeo::geometry::velox::FunctionRadius{CUGEO_GEOMETRY_RADIUS_VALUE,radius});
    execute(plan,batch,{{double(radius>=0.)},{double(radius>=5.)},{0.},
        {std::nullopt},{std::nullopt},{std::nullopt}},{"near"},{"predicate"});
    VELOX_CHECK_EQ(observed->decodedRows.load(),6);
  }
  auto observed=std::make_shared<cugeo::geometry::velox::FunctionObservations>();
  auto nullRadius=std::make_shared<SpatialFunctionNode>("null-radius",source(pool,{{"invalid polygon","invalid point"}},1),
      fields(),6,std::vector<uint32_t>{1,2},"near",UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},observed,cugeo::geometry::velox::FunctionRadius{CUGEO_GEOMETRY_RADIUS_NULL});
  execute(nullRadius,1,{{std::nullopt}},{"near"},{"null-radius"});
  VELOX_CHECK_EQ(observed->decodedRows.load(),0);
  auto suppressed=std::make_shared<SpatialFunctionNode>("suppressed-negative",source(pool,
      {{emptyPolygon(),point(0,0),false},{std::nullopt,"invalid point"}},1),fields(),
      6,std::vector<uint32_t>{1,2},"near",3,cugeo::geometry::velox::FunctionLimits{},nullptr,cugeo::geometry::velox::FunctionRadius{CUGEO_GEOMETRY_RADIUS_VALUE,-1.});
  execute(suppressed,1,{{std::nullopt},{std::nullopt}},{"near"},{"suppressed-negative"});
  bool refused=false;
  try {
    auto negative=std::make_shared<SpatialFunctionNode>("negative-radius",source(pool,
        {{emptyPolygon(),point(0,0)}},1),fields(),6,std::vector<uint32_t>{1,2},"near",
        UINT32_MAX,cugeo::geometry::velox::FunctionLimits{},nullptr,cugeo::geometry::velox::FunctionRadius{CUGEO_GEOMETRY_RADIUS_VALUE,-1.});
    execute(negative,1,{{0.}},{"near"},{"negative-radius"});
  } catch (const std::exception& error) {
    refused=cugeo::geometry::velox::evaluationError(error)==cugeo::geometry::velox::EvaluationError::NegativeRadius &&
        std::string(error.what()).find("Tolerance cannot be less than zero")!=std::string::npos;
  }
  VELOX_CHECK(refused,"negative radius with non-NULL EMPTY must raise the profile error");
  guarded(pool,batch);
}
void rewrittenGuard(memory::MemoryPool* pool) {
  const std::vector<Row> rows{{rectangle(0,6,4),point(0,0)}, {emptyPolygon(),point(0,0)},
      {std::nullopt,point(0,0)}, {"invalid polygon",point(0,0),false},
      {"invalid polygon",point(0,0),std::nullopt}};
  auto input=source(pool,rows,2); auto names=input->outputType()->names();
  std::vector<core::TypedExprPtr> expressions;
  for (size_t i=0;i<names.size();++i)
    expressions.push_back(std::make_shared<core::FieldAccessTypedExpr>(input->outputType()->childAt(i),names[i]));
  auto area=std::make_shared<core::CallTypedExpr>(DOUBLE(),std::vector<core::TypedExprPtr>{
      std::make_shared<core::FieldAccessTypedExpr>(VARBINARY(),"shape")},"bound_area_alias");
  auto guard=std::make_shared<core::CallTypedExpr>(DOUBLE(),std::vector<core::TypedExprPtr>{
      std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(),"guard"),area,
      std::make_shared<core::ConstantTypedExpr>(DOUBLE(),variant::null(TypeKind::DOUBLE))},"if");
  names.push_back("area"); expressions.push_back(guard);
  auto native=std::make_shared<core::ProjectNode>("guard-project",names,expressions,input);
  auto lowered=cugeo::geometry::velox::insertSpatialFragments(native,{{"input",fields()}},{{{"bound_area_alias",1}},{{"bound_within",CUGEO_GEOMETRY_PREDICATE_WITHIN}}});
  execute(lowered,2,{{24.},{0.},{std::nullopt},{std::nullopt},{std::nullopt}},{"area"},{});
  auto spatial=std::dynamic_pointer_cast<const SpatialFunctionNode>(lowered->sources()[0]);
  VELOX_CHECK(spatial); VELOX_CHECK_EQ(spatial->config->observations->decodedRows.load(),2);
  // Unknown special forms cannot authorize eager hoisting of a spatial child.
  expressions.back()=std::make_shared<core::CallTypedExpr>(DOUBLE(),std::vector<core::TypedExprPtr>{area},"unbound_lazy_form");
  std::optional<cugeo::geometry::velox::RefusalClass> refused;
  try {
    cugeo::geometry::velox::insertSpatialFragments(std::make_shared<core::ProjectNode>("unsupported",names,expressions,input),
        {{"input",fields()}},{{{"bound_area_alias",1}},{{"bound_within",CUGEO_GEOMETRY_PREDICATE_WITHIN}}});
  } catch (const std::exception& error) { refused=cugeo::geometry::velox::refusalClass(error); }
  VELOX_CHECK(refused==cugeo::geometry::velox::RefusalClass::MissingCapability,"unbound evaluation domain must decline insertion");
}
void rewrittenOrdinary(memory::MemoryPool* pool) {
  using cugeo::geometry::velox::OrdinaryDemand;
  const cugeo::geometry::velox::SpatialBindings bindings{{{"bound_area_alias",1}},{{"bound_within",CUGEO_GEOMETRY_PREDICATE_WITHIN}},
      {{"gt",OrdinaryDemand::AllInputRows}}};
  auto input=source(pool,{{rectangle(0,6,4),point(0,0)}, {emptyPolygon(),point(0,0)},
      {std::nullopt,point(0,0)}, {"invalid polygon",point(0,0),false},
      {"invalid polygon",point(0,0),std::nullopt}},2);
  auto area=std::make_shared<core::CallTypedExpr>(DOUBLE(),std::vector<core::TypedExprPtr>{
      std::make_shared<core::FieldAccessTypedExpr>(VARBINARY(),"shape")},"bound_area_alias");
  auto guard=std::make_shared<core::CallTypedExpr>(DOUBLE(),std::vector<core::TypedExprPtr>{
      std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(),"guard"),area,
      std::make_shared<core::ConstantTypedExpr>(DOUBLE(),variant::null(TypeKind::DOUBLE))},"if");
  auto compare=[](core::TypedExprPtr left,core::TypedExprPtr right) {
    return std::make_shared<core::CallTypedExpr>(BOOLEAN(),
        std::vector<core::TypedExprPtr>{left,right},"gt");
  };
  auto zero=std::make_shared<core::ConstantTypedExpr>(DOUBLE(),variant(0.));
  auto null=std::make_shared<core::ConstantTypedExpr>(DOUBLE(),variant::null(TypeKind::DOUBLE));
  auto positive=compare(guard,zero);
  auto id=std::make_shared<core::FieldAccessTypedExpr>(BIGINT(),"id");
  auto native=std::make_shared<core::ProjectNode>("ordinary-project",
      std::vector<std::string>{"id","positive","nullable"},
      std::vector<core::TypedExprPtr>{id,positive,compare(guard,null)},input);
  auto lowered=cugeo::geometry::velox::insertSpatialFragments(native,{{"input",fields()}},bindings);
  execute(lowered,2,{{1.,std::nullopt},{0.,std::nullopt},{std::nullopt,std::nullopt},
      {std::nullopt,std::nullopt},{std::nullopt,std::nullopt}},{"positive","nullable"},{});
  auto filter=std::make_shared<core::FilterNode>("ordinary-filter",positive,input);
  auto filtered=cugeo::geometry::velox::insertSpatialFragments(filter,{{"input",fields()}},bindings);
  auto query=exec::Task::create("ordinary-filter",core::PlanFragment{filtered},0,
      core::QueryCtx::Builder().build(),exec::Task::ExecutionMode::kSerial);
  size_t count=0;
  cugeo::geometry::velox::test::consumeRows(query,[&](const RowVectorPtr& output,vector_size_t i) {
    VELOX_CHECK_EQ(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i),9007199254740993LL); ++count;
  });
  VELOX_CHECK_EQ(count,1);
  bool spatial=false,ordinary=false;
  for (const auto& [node,value]:exec::toPlanStats(query->taskStats())) {
    spatial|=value.operatorStats.count("CuGeoSpatialFunction");
    ordinary|=value.operatorStats.count("CudfFilterProject");
    if (node!=filtered->id()) VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
  }
  VELOX_CHECK(spatial && ordinary,"ordinary wrapper filter must execute in the GPU region");
  // Even a NULL sibling does not suppress an eagerly demanded malformed child.
  bool raised=false;
  try {
    auto bad=std::make_shared<core::ProjectNode>("ordinary-error",
        std::vector<std::string>{"id","positive"},
        std::vector<core::TypedExprPtr>{id,compare(area,null)},input);
    execute(cugeo::geometry::velox::insertSpatialFragments(bad,{{"input",fields()}},bindings),2,
        Expected(5,{std::nullopt}),{"positive"},{});
  } catch (const std::exception& error) { raised=cugeo::geometry::velox::evaluationError(error)==cugeo::geometry::velox::EvaluationError::InvalidGeometry; }
  VELOX_CHECK(raised,"all-row ordinary demand must preserve a malformed-child error");
  auto branch=std::make_shared<core::CallTypedExpr>(BOOLEAN(),std::vector<core::TypedExprPtr>{
      std::make_shared<core::FieldAccessTypedExpr>(BOOLEAN(),"guard"),compare(area,zero),
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(),variant::null(TypeKind::BOOLEAN))},"if");
  std::optional<cugeo::geometry::velox::RefusalClass> refused;
  try {
    cugeo::geometry::velox::insertSpatialFragments(std::make_shared<core::ProjectNode>("ordinary-branch",
        std::vector<std::string>{"positive"},std::vector<core::TypedExprPtr>{branch},input),
        {{"input",fields()}},bindings);
  } catch (const std::exception& error) { refused=cugeo::geometry::velox::refusalClass(error); }
  VELOX_CHECK(refused==cugeo::geometry::velox::RefusalClass::MissingCapability,"eager binding alone cannot authorize branch hoisting");
}
core::PlanNodePtr positive(core::PlanNodePtr input,const std::string& column,const std::string& id) {
  auto condition=std::make_shared<core::CallTypedExpr>(BOOLEAN(),std::vector<core::TypedExprPtr>{
      std::make_shared<core::FieldAccessTypedExpr>(DOUBLE(),column),
      std::make_shared<core::ConstantTypedExpr>(DOUBLE(),variant(0.))},"gt");
  return std::make_shared<core::FilterNode>(id,condition,std::move(input));
}
void ordinaryComposition(memory::MemoryPool* pool) {
  const std::vector<Row> rows{{rectangle(0,6,4),point(0,0)},{rectangle(2,4,2),point(0,0)},
      {emptyPolygon(),point(0,0)},{std::nullopt,point(0,0)}};
  auto declarations=fields();
  core::PlanNodePtr left=std::make_shared<SpatialFunctionNode>("area",source(pool,rows,2),declarations,
      1,std::vector<uint32_t>{1},"area");
  declarations.push_back({101,4,1,0,0}); left=positive(left,"area","before-join");
  auto rightType=ROW({"lookup_id","label"},{BIGINT(),VARCHAR()});
  auto lookup=BaseVector::create<RowVector>(rightType,3,pool);
  for (int32_t i=0;i<3;++i) {
    lookup->childAt(0)->as<FlatVector<int64_t>>()->set(i,9007199254740993LL+(i>0));
    lookup->childAt(1)->as<FlatVector<StringView>>()->set(i,StringView(i==0 ? "A" : "B"));
  }
  lookup->childAt(1)->setNull(2,true);
  auto right=std::make_shared<core::ValuesNode>("lookup",std::vector<RowVectorPtr>{lookup});
  auto names=left->outputType()->names(); auto types=left->outputType()->children();
  names.push_back("label"); types.push_back(VARCHAR());
  core::PlanNodePtr plan=std::make_shared<core::HashJoinNode>("ordinary-join",core::JoinType::kInner,false,
      std::vector<core::FieldAccessTypedExprPtr>{std::make_shared<core::FieldAccessTypedExpr>(BIGINT(),"id")},
      std::vector<core::FieldAccessTypedExprPtr>{std::make_shared<core::FieldAccessTypedExpr>(BIGINT(),"lookup_id")},
      nullptr,left,right,ROW(names,types));
  declarations.push_back({151,5,1,0,0});
  plan=std::make_shared<SpatialFunctionNode>("centroid",plan,declarations,2,std::vector<uint32_t>{1},"centroid");
  declarations.push_back({111,7,1,1,1});
  plan=std::make_shared<SpatialFunctionNode>("metric",plan,declarations,3,std::vector<uint32_t>{6,2},"metric");
  plan=positive(plan,"metric","after-join");
  auto context=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,"2"}}}).build();
  auto task=exec::Task::create("ordinary-spatial-composition",core::PlanFragment{plan},0,
      std::move(context),exec::Task::ExecutionMode::kSerial);
  std::vector<std::tuple<int64_t,bool,std::string,double>> actual;
  cugeo::geometry::velox::test::consumeRows(task,[&](const RowVectorPtr& output,vector_size_t i) {
    const auto id=output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i);
    const bool null=output->childAt(5)->isNullAt(i);
    actual.emplace_back(id,null,null ? "" : output->childAt(5)->as<FlatVector<StringView>>()->valueAt(i).str(),
        output->childAt(7)->as<FlatVector<double>>()->valueAt(i));
  });
  const std::vector<std::tuple<int64_t,bool,std::string,double>> expected{
      {9007199254740993LL,false,"A",std::sqrt(13.)},
      {9007199254740994LL,false,"B",std::sqrt(10.)},
      {9007199254740994LL,true,"",std::sqrt(10.)}};
  std::sort(actual.begin(),actual.end()); VELOX_CHECK(actual==expected,"ordinary join multiplicity or spatial values differ");
  const auto stats=exec::toPlanStats(task->taskStats());
  for (auto id:{"area","centroid","metric"}) VELOX_CHECK(stats.at(id).operatorStats.count("CuGeoSpatialFunction"));
  for (auto id:{"before-join","after-join"}) VELOX_CHECK(stats.at(id).operatorStats.count("CudfFilterProject"));
  bool gpuJoin=false;
  for (const auto& [name,value]:stats.at("ordinary-join").operatorStats)
    gpuJoin|=name.starts_with("CudfHash");
  VELOX_CHECK(gpuJoin,"ordinary equality join must execute on GPU");
  for (const auto& [id,value]:stats) if (id!=plan->id()) VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
}
void leftJoinComposition(memory::MemoryPool* pool,size_t batch,bool rewrite,
    bool emptyLeft,bool emptyRight) {
  constexpr int64_t base=9007199254740993LL;
  const std::vector<Row> rows{{rectangle(0,4,4),point(0,0)},
      {rectangle(6,8,2),point(0,0)}, {"NULL-suppressed malformed polygon",point(0,0)},
      {rectangle(10,12,2),point(0,0)}};
  auto leftFields=fields();
  const std::vector<CuGeoGeometryFragmentField> rightFields{
      {2001,3,1,0,0},{2003,7,1,1,1},{2005,5,1,0,0}};
  auto lookup=BaseVector::create<RowVector>(ROW({"lookup_id","target","label"},
      {BIGINT(),VARBINARY(),VARCHAR()}),emptyRight ? 0 : 5,pool);
  for (vector_size_t i=0;i<lookup->size();++i) {
    lookup->childAt(0)->as<FlatVector<int64_t>>()->set(i,i<2 ? base : i==2 ? base+2 : base+42);
    const auto bytes=i==0 ? point(2,2) : i==1 ? point(8,2) : point(100,100);
    lookup->childAt(1)->as<FlatVector<StringView>>()->set(i,StringView(bytes));
    lookup->childAt(2)->as<FlatVector<StringView>>()->set(i,StringView(i<2 ? "A" : i==2 ? "N" : "unmatched"));
  }
  if (!emptyRight) {
    lookup->childAt(0)->setNull(4,true);
    lookup->childAt(1)->setNull(2,true);
    lookup->childAt(2)->setNull(1,true);
  }
  auto append=[&](core::PlanNodePtr input,const std::vector<CuGeoGeometryFragmentField>& declarations,
      uint32_t operation,const std::vector<uint32_t>& arguments,const std::string& name)->core::PlanNodePtr {
    if (!rewrite) return std::make_shared<SpatialFunctionNode>(name,input,declarations,operation,arguments,name);
    std::vector<core::TypedExprPtr> expressions,operands;
    for (size_t i=0;i<input->outputType()->size();++i)
      expressions.push_back(std::make_shared<core::FieldAccessTypedExpr>(input->outputType()->childAt(i),input->outputType()->nameOf(i)));
    for (auto channel:arguments) operands.push_back(expressions.at(channel));
    const TypePtr resultType=operation==5 ? TypePtr{INTEGER()} : TypePtr{DOUBLE()};
    expressions.push_back(std::make_shared<core::CallTypedExpr>(resultType,
        operands,operation==5 ? "bound_vertices" : "bound_distance"));
    auto names=input->outputType()->names(); names.push_back(name);
    return std::make_shared<core::ProjectNode>(name,names,expressions,input);
  };
  auto left=append(source(pool,emptyLeft ? std::vector<Row>{} : rows,batch),leftFields,5,{2},"left_vertices");
  leftFields.push_back({1001,2,1,0,0});
  auto right=append(std::make_shared<core::ValuesNode>("left-lookup",std::vector<RowVectorPtr>{lookup}),
      rightFields,5,{1},"right_vertices");
  auto names=left->outputType()->names(); auto types=left->outputType()->children();
  names.insert(names.end(),right->outputType()->names().begin(),right->outputType()->names().end());
  types.insert(types.end(),right->outputType()->children().begin(),right->outputType()->children().end());
  core::PlanNodePtr plan=std::make_shared<core::HashJoinNode>("left-composition",core::JoinType::kLeft,false,
      std::vector<core::FieldAccessTypedExprPtr>{std::make_shared<core::FieldAccessTypedExpr>(BIGINT(),"id")},
      std::vector<core::FieldAccessTypedExprPtr>{std::make_shared<core::FieldAccessTypedExpr>(BIGINT(),"lookup_id")},
      nullptr,left,right,ROW(names,types));
  auto declarations=leftFields;
  declarations.insert(declarations.end(),rightFields.begin(),rightFields.end());
  declarations.push_back({2011,2,1,0,0});
  plan=append(plan,declarations,3,{1,6},"distance");
  if (rewrite) plan=cugeo::geometry::velox::insertSpatialFragments(plan,{{"input",fields()},{"left-lookup",rightFields}},
      {{{"bound_vertices",5},{"bound_distance",3}},{},{}});
  auto context=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,std::to_string(batch)}}}).build();
  auto task=exec::Task::create("left-spatial-composition",core::PlanFragment{plan},0,
      std::move(context),exec::Task::ExecutionMode::kSerial);
  using Output=std::tuple<int64_t,std::optional<int64_t>,std::optional<std::string>,int32_t,
      std::optional<int32_t>,std::optional<double>>;
  std::vector<Output> actual;
  cugeo::geometry::velox::test::consumeRows(task,[&](const RowVectorPtr& output,vector_size_t i) {
    const auto match=output->childAt(5),label=output->childAt(7),vertices=output->childAt(8),distance=output->childAt(9);
    actual.emplace_back(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i),
        match->isNullAt(i) ? std::nullopt : std::optional{match->as<FlatVector<int64_t>>()->valueAt(i)},
        label->isNullAt(i) ? std::nullopt : std::optional{label->as<FlatVector<StringView>>()->valueAt(i).str()},
        output->childAt(4)->as<FlatVector<int32_t>>()->valueAt(i),
        vertices->isNullAt(i) ? std::nullopt : std::optional{vertices->as<FlatVector<int32_t>>()->valueAt(i)},
        distance->isNullAt(i) ? std::nullopt : std::optional{distance->as<FlatVector<double>>()->valueAt(i)});
  });
  std::vector<Output> expected{{base,base,"A",1,1,0.},{base,base,std::nullopt,1,1,4.},
      {base+1,std::nullopt,std::nullopt,1,std::nullopt,std::nullopt},
      {base+2,base+2,"N",1,std::nullopt,std::nullopt},
      {base+3,std::nullopt,std::nullopt,1,std::nullopt,std::nullopt}};
  if (emptyRight) {
    expected.clear();
    // Every left occurrence survives. No shape is demanded against a NULL
    // target, including the malformed polygon in the third source row.
    for (int64_t row=0;row<4;++row)
      expected.emplace_back(base+row,std::nullopt,std::nullopt,1,std::nullopt,std::nullopt);
  }
  if (emptyLeft) expected.clear();
  std::sort(actual.begin(),actual.end()); std::sort(expected.begin(),expected.end());
  VELOX_CHECK(actual==expected,"left join NULL-extension, duplicate bag and demanded geometry oracle");
  size_t spatial=0; bool gpuJoin=false;
  for (const auto& [id,value]:exec::toPlanStats(task->taskStats())) {
    spatial+=value.operatorStats.count("CuGeoSpatialFunction");
    for (const auto& [name,stats]:value.operatorStats) gpuJoin|=name.starts_with("CudfHash");
    if (id!=plan->id()) VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
  }
  VELOX_CHECK_EQ(spatial,3); VELOX_CHECK(gpuJoin,"left composition must keep its ordinary join on GPU");
}
void rewrittenResidual(memory::MemoryPool* pool,bool empty=false) {
  const std::vector<Row> rows{{rectangle(0,6,4),point(0,0)},
      {rectangle(2,4,2),point(0,0)}, {emptyPolygon(),point(0,0)},
      {std::nullopt,point(0,0)}, {"guarded invalid polygon",point(0,0),false},
      {"unmatched invalid polygon",point(0,0)}};
  auto left=source(pool,empty ? std::vector<Row>{} : rows,2);
  auto type=ROW({"lookup_id","label","target"},{BIGINT(),VARCHAR(),VARBINARY()});
  auto lookup=BaseVector::create<RowVector>(type,6,pool);
  for (int32_t i=0;i<6;++i) {
    const auto row=i ? i-1 : 0;
    lookup->childAt(0)->as<FlatVector<int64_t>>()->set(i,9007199254740993LL+row);
    lookup->childAt(1)->as<FlatVector<StringView>>()->set(i,StringView(i<2 ? "A" : "B"));
    const auto target=row==1 ? point(7,6) : row==3 ? "NULL-suppressed invalid point" : point(0,0);
    lookup->childAt(2)->as<FlatVector<StringView>>()->set(i,StringView(target));
  }
  lookup->childAt(1)->setNull(1,true);
  auto right=std::make_shared<core::ValuesNode>("lookup",std::vector<RowVectorPtr>{lookup});
  auto field=[](TypePtr type,const std::string& name) {
    return std::make_shared<core::FieldAccessTypedExpr>(type,name);
  };
  auto near=std::make_shared<core::CallTypedExpr>(BOOLEAN(),std::vector<core::TypedExprPtr>{
      field(VARBINARY(),"shape"),field(VARBINARY(),"target"),
      std::make_shared<core::ConstantTypedExpr>(DOUBLE(),variant(5.))},"bound_near");
  auto condition=std::make_shared<core::CallTypedExpr>(BOOLEAN(),std::vector<core::TypedExprPtr>{
      field(BOOLEAN(),"guard"),near,
      std::make_shared<core::ConstantTypedExpr>(BOOLEAN(),variant::null(TypeKind::BOOLEAN))},"if");
  auto native=std::make_shared<core::HashJoinNode>("residual-join",core::JoinType::kInner,false,
      std::vector<core::FieldAccessTypedExprPtr>{field(BIGINT(),"id")},
      std::vector<core::FieldAccessTypedExprPtr>{field(BIGINT(),"lookup_id")},condition,left,right,
      ROW({"id","label"},{BIGINT(),VARCHAR()}));
  cugeo::geometry::velox::SourceDeclarations declarations{{"input",fields()},
      {"lookup",{{801,3,0,0,0},{15,5,1,0,0},{301,7,0,1,1}}}};
  cugeo::geometry::velox::SpatialBindings bindings{{{"bound_near",6}},{{"bound_inside",CUGEO_GEOMETRY_PREDICATE_WITHIN}}};
  auto plan=cugeo::geometry::velox::insertSpatialFragments(native,declarations,bindings);
  auto context=core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,"2"}}}).build();
  auto query=exec::Task::create("residual-domain",core::PlanFragment{plan},0,
      std::move(context),exec::Task::ExecutionMode::kSerial);
  std::vector<std::tuple<int64_t,bool,std::string>> actual;
  cugeo::geometry::velox::test::consumeRows(query,[&](const RowVectorPtr& output,vector_size_t i) {
    VELOX_CHECK_EQ(output->childrenSize(),2);
    const auto label=output->childAt(1);
    actual.emplace_back(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i),label->isNullAt(i),
        label->isNullAt(i) ? "" : label->as<FlatVector<StringView>>()->valueAt(i).str());
  });
  std::sort(actual.begin(),actual.end());
  const std::vector<std::tuple<int64_t,bool,std::string>> expected{
      {9007199254740993LL,false,"A"},{9007199254740993LL,true,""},{9007199254740994LL,false,"B"}};
  VELOX_CHECK(actual==(empty ? decltype(expected){} : expected),"inner residual occurrence oracle");
  const auto stats=exec::toPlanStats(query->taskStats()); bool spatial=false,gpuJoin=false;
  for (const auto& [id,value]:stats) {
    spatial|=value.operatorStats.count("CuGeoSpatialFunction");
    for (const auto& [name,ignored]:value.operatorStats) gpuJoin|=name.starts_with("CudfHash");
    if (id!=plan->id()) VELOX_CHECK(!value.operatorStats.count("CudfToVelox"));
  }
  VELOX_CHECK(spatial && gpuJoin,"rewritten residual must remain in the GPU region");
  std::optional<cugeo::geometry::velox::RefusalClass> refused;
  try {
    auto outer=core::HashJoinNode::Builder(*native).joinType(core::JoinType::kLeft).build();
    cugeo::geometry::velox::insertSpatialFragments(outer,declarations,bindings);
  } catch (const std::exception& error) { refused=cugeo::geometry::velox::refusalClass(error); }
  VELOX_CHECK(refused==cugeo::geometry::velox::RefusalClass::MissingCapability,"outer residual needs its own match semantics");
}
} // namespace
int main(int argc,char** argv) {
  return cugeo::geometry::velox::test::runEmbedding([&] {
    const bool strictOnly=argc==2 && std::strcmp(argv[1],"--strict-and")==0;
    VELOX_CHECK(argc==1 || strictOnly);
    folly::Init init(&argc,&argv,folly::InitOptions{}.useGFlags(false));
    VELOX_CHECK(::cudf::config_default_pinned_memory_resource({size_t{0}}));
    memory::MemoryManager::initialize({}); auto pool=cugeo::geometry::velox::test::keepAlive(memory::memoryManager()->addLeafPool("function-fixture"));
    facebook::velox::registerFunction<facebook::velox::functions::GtFunction,bool,double,double>({"gt"});
    auto& config=cudf_velox::CudfConfig::getInstance(); config.allowCpuFallback=false; config.memoryResource="async";
    cudf_velox::registerCudf(); cugeo::geometry::velox::registerCuGeo();
    booleanContracts();
    for (auto batch:{1,7,33}) nullableGuardRows(pool.get(),batch);
    if (strictOnly) return 0;
    for (auto batch:{1,2,7}) for (bool rewrite:{false,true}) mixedPayload(pool.get(),batch,rewrite);
    restoredPayload<bool>(::cudf::type_id::BOOL8); restoredPayload<int32_t>(::cudf::type_id::INT32);
    restoredPayload<int64_t>(::cudf::type_id::INT64); restoredPayload<double>(::cudf::type_id::FLOAT64);
    for (auto batch:{2,12}) demandKinds(pool.get(),batch);
    for (auto batch:{1,2,7}) { guarded(pool.get(),batch); geometryChain(pool.get(),batch); predicates(pool.get(),batch); }
    for (auto batch:{1,2,7}) { prestoScalars(pool.get(),batch); prestoGuarded(pool.get(),batch); prestoDistance(pool.get(),batch); }
    strictNull(pool.get()); declaredSrid(pool.get()); ordinaryComposition(pool.get()); rewrittenGuard(pool.get()); rewrittenOrdinary(pool.get());
    for (auto batch:{1,2,7}) for (bool rewrite:{false,true})
      for (auto [emptyLeft,emptyRight]:{std::pair{false,false},{true,false},{false,true},{true,true}})
        leftJoinComposition(pool.get(),batch,rewrite,emptyLeft,emptyRight);
    rewrittenResidual(pool.get()); rewrittenResidual(pool.get(),true);
    parallelDrivers(pool.get(),true); parallelDrivers(pool.get());
    bool rejected=false;
    try { guarded(pool.get(),2,true); } catch (const std::exception& error) {
      rejected=cugeo::geometry::velox::evaluationError(error)==cugeo::geometry::velox::EvaluationError::InvalidGeometry;
    }
    VELOX_CHECK(rejected,"a demanded malformed geometry must fail"); guarded(pool.get(),2); geometryChain(pool.get(),2);
    std::cout<<"GPU area/distance/centroid-WKB->xmin/distance/NPoints; Presto Area/NPoints/Centroid/Distance oracle, guarded Area/NPoints/Centroid; NULL/EMPTY/guards/retry: PASS\n";
    return 0;
  });
}
