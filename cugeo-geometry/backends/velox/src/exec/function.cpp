// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: demanded-row compaction, public provider calls and scalar publication.
// Does not own: canonical admission, masks/layout plumbing or spatial algorithms.
#include <cugeo/geometry/velox/exec/function.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/interop/columns.h>
#include <cugeo/geometry/velox/interop/function_values.h>
#include <cugeo/geometry/velox/runtime/resource.h>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>
#include <cuda_runtime_api.h>
namespace cugeo::geometry::velox {
using namespace facebook::velox;
SpatialFunction::SpatialFunction(int32_t id,exec::DriverCtx* context,RowTypePtr type,
    const core::PlanNodeId& node,std::shared_ptr<const FunctionConfig> config)
    : CudfOperatorBase(id,context,std::move(type),node,"CuGeoSpatialFunction"),config_(std::move(config)) {}
void SpatialFunction::doAddInput(RowVectorPtr input) {
  VELOX_CHECK(needsInput()); auto device=std::dynamic_pointer_cast<cudf_velox::CudfVector>(input);
  VELOX_CHECK(device,"spatial function requires CudfVector");
  require(uint64_t(device->size())<=config_->limits.batchRows,RefusalClass::ResourceLimit,"spatial function",
      "batch rows exceed FunctionLimits::batchRows");
  VELOX_CHECK_EQ(device->size(),device->getTableView().num_rows());
  validateColumns(device->getTableView(),config_->fields,device->stream(),cudf_velox::get_output_mr()); input_=std::move(input);
}
RowVectorPtr SpatialFunction::doGetOutput() {
  if (!input_) return nullptr;
  auto input=std::static_pointer_cast<cudf_velox::CudfVector>(input_);
  const auto stream=input->stream(); const auto resource=cudf_velox::get_output_mr(); const auto& recipe=config_->recipe;
  if (!session_) session_=openSession({.profile=sdkProfile(config_->profile()),
      .device_bytes=config_->limits.spatialDeviceBytes,.host_bytes=config_->limits.hostBytes,
      .page_rows=config_->limits.batchRows,.point_tile=config_->limits.pointTile,
      .work_per_launch=config_->limits.workPerLaunch});
  auto demand=demandedRows(input->getTableView(),recipe,stream,resource);
  std::vector<::cudf::column_view> arguments;
  for (uint32_t i=0;i<recipe.argument_count;++i) arguments.push_back(input->getTableView().column(recipe.arguments[i]));
  auto compact=::cudf::apply_retention_mask(::cudf::table_view(arguments),demand->view(),stream,resource);
  const auto count=compact->num_rows();
  std::unique_ptr<::cudf::column> values;
  if (count) {
    auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(); std::vector<cugeo::geometry::cuda::geometry> geometries;
    for (uint32_t i=0;i<recipe.argument_count;++i)
      geometries.push_back(decodeWkb(*session_,compact->view().column(i),recipe.families[i],
          geometryIdentity(recipe.assurance[i]),stream,resource,wkbDecodeOptions(config_->profile())));
    std::unique_ptr<::cudf::column> dense;
    if (recipe.operation==2) {
      auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>(); request.operation=CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID;
      if (recipe.variant==CUGEO_GEOMETRY_FUNCTION_VARIANT_CENTROID_EMPTY_AS_NULL)
        request.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_EMPTY_AS_NULL;
      request.identity=cudf_interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING,0);
      request.cuda_context=session_->cuda_context(); request.device_ordinal=session_->device(); request.producer_stream=stream.get();
      cugeo_geometry_cuda_geometry* raw=nullptr;
      const auto status=cugeo_geometry_cuda_geometry_derive_device(session_->get(),geometries[0].get(),&request,&raw,nullptr,&diagnostic);
      cugeo::geometry::cuda::geometry derived(raw); checkSpatial(status,diagnostic);
      dense=exportWkb(*session_,derived.get(),count,stream,resource);
      config_->observations->exports.fetch_add(1);
    } else {
      dense=::cudf::make_numeric_column(physicalColumnType(recipe.result_kind),count,::cudf::mask_state::UNALLOCATED,stream,resource);
      auto valid=::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8},count,::cudf::mask_state::UNALLOCATED,stream,resource);
      if (recipe.operation==3 || recipe.operation==6) {
        ::cudf::numeric_scalar<uint64_t> zero(0,true,stream,resource),one(1,true,stream,resource);
        auto rows=::cudf::sequence(count,zero,one,stream,resource);
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
        request.distance_mode = CUGEO_GEOMETRY_CUDA_DISTANCE_PLANAR;
        request.operation=recipe.operation==3 ? CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE : CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
        request.radius=recipe.radius; request.count=count;
        request.left_rows=request.right_rows=rows->view().data<uint64_t>();
        request.left_rows_bytes=request.right_rows_bytes=uint64_t(count)*8;
        request.values=dense->mutable_view().head<void>(); request.values_bytes=uint64_t(count)*::cudf::size_of(dense->type());
        request.valid=valid->mutable_view().data<uint8_t>(); request.valid_bytes=count;
        request.cuda_context=session_->cuda_context(); request.device_ordinal=session_->device(); request.producer_stream=stream.get();
        checkSpatial(cugeo_geometry_cuda_measure_distance_pairs_device(session_->get(),geometries[0].get(),geometries[1].get(),&request,nullptr,&diagnostic),diagnostic);
      } else {
        auto request=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
        request.measure=recipe.operation==1 ? CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA : recipe.operation==4 ? CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN : CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS;
        if (recipe.variant==CUGEO_GEOMETRY_FUNCTION_VARIANT_NPOINTS_OMIT_RING_CLOSURE)
          request.flags=CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_OMIT_RING_CLOSURES;
        request.values=dense->mutable_view().head<void>(); request.values_bytes=uint64_t(count)*::cudf::size_of(dense->type());
        request.valid=valid->mutable_view().data<uint8_t>(); request.valid_bytes=count;
        request.cuda_context=session_->cuda_context(); request.device_ordinal=session_->device(); request.producer_stream=stream.get();
        checkSpatial(cugeo_geometry_cuda_geometry_measure_device(session_->get(),geometries[0].get(),&request,nullptr,&diagnostic),diagnostic);
      }
      applyProviderValidity(*dense,valid->view(),stream,resource);
    }
    if (config_->publishedKind()!=recipe.result_kind)
      dense=::cudf::cast(dense->view(),physicalColumnType(config_->publishedKind()),stream,resource);
    values=restoreDemandedRows(dense->view(),demand->view(),stream,resource);
    config_->observations->decodedRows.fetch_add(uint64_t(count)*recipe.argument_count);
  } else values=nullColumn(config_->publishedKind(),input->size(),stream,resource);
  const auto rows=input->size();
  // Retire every input read before transferring ownership. An exclusively
  // held CudfVector can carry its existing columns forward without copying
  // their payloads; shared input retains the safe device-copy route.
  cudf_interop::check_cuda(cuStreamSynchronize(stream.get())); input_.reset();
  std::vector<std::unique_ptr<::cudf::column>> columns;
  if (input.use_count()==1) columns=input->release()->release();
  else for (auto column:input->getTableView()) columns.push_back(std::make_unique<::cudf::column>(column,stream,resource));
  columns.push_back(std::move(values));
  // All input/temporary reads precede publication and owner retirement.
  cudf_interop::check_cuda(cuStreamSynchronize(stream.get()));
  config_->observations->batches.fetch_add(1); config_->observations->rows.fetch_add(rows);
  config_->observations->demandedRows.fetch_add(count);
  return std::make_shared<cudf_velox::CudfVector>(pool(),outputType_,rows,
      std::make_unique<::cudf::table>(std::move(columns)),stream);
}
void SpatialFunction::doClose() {
  input_.reset(); session_.reset(); CudfOperatorBase::doClose();
}
} // namespace cugeo::geometry::velox
