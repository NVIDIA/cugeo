// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: resident build preparation, input declarations and bridge publication.
// Does not own: semantic selection, spatial kernels, pair gathers or registration.
#include <cugeo/geometry/velox/exec/join_state.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/interop/columns.h>
#include <cugeo/geometry/velox/runtime/resource.h>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/null_mask.hpp>
#include <cuda_runtime_api.h>
#include <velox/experimental/cudf/exec/GpuResources.h>
#include <nvtx3/nvtx3.hpp>

namespace cugeo::geometry::velox {
using namespace facebook::velox;
void validateJoinInput(const cudf_velox::CudfVector& input,
                       const std::vector<CuGeoGeometryFragmentField>& fields) {
  const auto table = input.getTableView();
  VELOX_CHECK_EQ(table.num_rows(), input.size(), "runtime row extent differs from GPU table");
  validateColumns(table,fields,input.stream(),cudf_velox::get_output_mr());
}
JoinState::JoinState(const JoinConfig& config, std::vector<cudf_velox::CudfVectorPtr> inputs)
    : session(openSession({.profile = sdkProfile(config.profile()),
                           .device_bytes = config.limits.spatialDeviceBytes,
                           .host_bytes = config.limits.hostBytes,
                           .page_rows = config.limits.pageRows,
                           .point_tile = config.limits.pointTile,
                           .work_per_launch = config.limits.workPerLaunch})) {
  ::cuda::stream_ref stream = buildStream;
  {
    nvtx3::scoped_range range{"cugeo.build_assemble"};
    std::vector<::cudf::table_view> views;
    for (const auto& input : inputs) {
      cudf_interop::wait_for(stream, input->stream());
      views.push_back(input->getTableView());
    }
    if (views.empty()) {
      std::vector<std::unique_ptr<::cudf::column>> columns;
      for (auto field : config.fields[1]) columns.push_back(::cudf::make_empty_column(physicalColumnType(field.kind)));
      table = std::make_unique<::cudf::table>(std::move(columns));
    } else {
      table = ::cudf::concatenate(views, stream, cudf_velox::get_output_mr());
    }
  }
  {
    nvtx3::scoped_range range{"cugeo.build_decode"};
    geometry = decodeWkb(*session, table->view().column(config.recipe.geometry_channels[1]),
      declaredFamily(config.fields[1][config.recipe.geometry_channels[1]]),
      geometryIdentity(config.recipe.assurance[1]), stream, cudf_velox::get_output_mr(),
      wkbDecodeOptions(config.profile()));
  }
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  checkSpatial(cugeo_geometry_cuda_geometry_get_info(session->get(), geometry.get(), &info, &diagnostic), diagnostic);
  VELOX_CHECK_EQ(info.rows, table->num_rows());
  identity = info.identity;
  auto keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
  keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS; keys.rows = info.rows;
  cugeo_geometry_cuda_index* prepared = nullptr;
  cugeo_geometry_cuda_status status;
  {
    nvtx3::scoped_range range{"cugeo.index_prepare"};
    status = cugeo_geometry_cuda_index_prepare(session->get(), geometry.get(), &keys, &prepared, nullptr, &diagnostic);
  }
  index.reset(prepared); checkSpatial(status, diagnostic);
  config.observations->preparations.fetch_add(1);
  // SDK decode/preparation are blocking. Concatenation reads and all input
  // stream dependencies completed before the borrowed batch owners retire.
}
void SpatialJoinBridge::publish(std::shared_ptr<JoinState> state) {
  std::vector<ContinuePromise> waiters;
  {
    std::lock_guard lock(mutex_);
    VELOX_CHECK(!cancelled_ && !state_, "build cancelled or already published");
    state_ = std::move(state); waiters = std::move(promises_);
  }
  notify(std::move(waiters));
}
std::shared_ptr<JoinState> SpatialJoinBridge::get(ContinueFuture* future) {
  std::lock_guard lock(mutex_);
  VELOX_CHECK(!cancelled_, "spatial build cancelled");
  if (!state_) {
    promises_.emplace_back("cuGeo GPU build");
    *future = promises_.back().getSemiFuture();
  }
  return state_;
}
} // namespace cugeo::geometry::velox
