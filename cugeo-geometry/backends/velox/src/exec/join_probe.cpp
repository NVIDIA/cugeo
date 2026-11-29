// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: one bounded probe batch/cursor, leased pairs and output publication.
// Does not own: canonical selection, spatial kernels, build preparation or registration.
#include <cugeo/geometry/velox/exec/join.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/interop/columns.h>
#include <cugeo/geometry/cudf_interop/interop/pairs.hpp>
#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <velox/exec/Task.h>
#include <velox/experimental/cudf/exec/GpuResources.h>
#include <nvtx3/nvtx3.hpp>
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

namespace cugeo::geometry::velox {
using namespace facebook::velox;
SpatialProbe::SpatialProbe(int32_t id, exec::DriverCtx* context, RowTypePtr output,
    const core::PlanNodeId& node, std::shared_ptr<const JoinConfig> config)
    : CudfOperatorBase(id, context, std::move(output), node, "CuGeoSpatialProbe"), config_(std::move(config)) {}
exec::BlockingReason SpatialProbe::isBlocked(ContinueFuture* future) {
  if (!state_) {
    auto bridge = std::dynamic_pointer_cast<SpatialJoinBridge>(operatorCtx_->task()->getCustomJoinBridge(
        operatorCtx_->driverCtx()->splitGroupId, planNodeId()));
    VELOX_CHECK(bridge);
    state_ = bridge->get(future);
  }
  return state_ ? exec::BlockingReason::kNotBlocked : exec::BlockingReason::kWaitForJoinBuild;
}
void SpatialProbe::doAddInput(RowVectorPtr input) {
  VELOX_CHECK(needsInput());
  auto device = std::dynamic_pointer_cast<cudf_velox::CudfVector>(input);
  VELOX_CHECK(device, "spatial probe requires CudfVector");
  validateJoinInput(*device, config_->fields[0]);
  input_ = std::move(input);
}
RowVectorPtr SpatialProbe::doGetOutput() {
  if (!input_ || !state_) return nullptr;
  auto device = std::static_pointer_cast<cudf_velox::CudfVector>(input_);
  const auto stream = device->stream();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  if (!cursor_) {
    {
      nvtx3::scoped_range range{"cugeo.probe_decode"};
      geometry_ = decodeWkb(*state_->session, device->getTableView().column(config_->recipe.geometry_channels[0]),
        declaredFamily(config_->fields[0][config_->recipe.geometry_channels[0]]),
        geometryIdentity(config_->recipe.assurance[0]), stream, cudf_velox::get_output_mr(),
        wkbDecodeOptions(config_->profile()));
    }
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    checkSpatial(cugeo_geometry_cuda_geometry_get_info(state_->session->get(), geometry_.get(), &info, &diagnostic), diagnostic);
    VELOX_CHECK_EQ(info.rows, device->size());
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
    request.operation = config_->recipe.operation; request.operand_order = config_->recipe.operand_order;
    request.consumer = CUGEO_GEOMETRY_CUDA_EMIT_PAIRS; request.left_count = device->size();
    request.expected_region_identity = state_->identity;
    request.expected_key_version_hi = state_->identity.hi; request.expected_key_version_lo = state_->identity.lo;
    cugeo_geometry_cuda_pair_cursor* cursor = nullptr;
    cugeo_geometry_cuda_status status;
    {
      nvtx3::scoped_range range{"cugeo.cursor_create"};
      status = cugeo_geometry_cuda_pair_cursor_create(state_->session->get(), geometry_.get(), state_->index.get(),
          &request, &cursor, nullptr, &diagnostic);
    }
    cursor_.reset(cursor); checkSpatial(status, diagnostic);
    pageCapacity_ = config_->limits.pageRows;
    config_->observations->probeBatches.fetch_add(1);
  }
  const auto requested = pageCapacity_;
  cugeo_geometry_cuda_result* raw = nullptr;
  auto status = [&] {
    nvtx3::scoped_range range{"cugeo.spatial_page"};
    return cudf_interop::next_pair_page<EngineFailure>(cursor_.get(), pageCapacity_, &raw, nullptr, diagnostic,
                                                       "spatial join page");
  }();
  cugeo::geometry::cuda::result result(raw); checkSpatial(status, diagnostic);
  config_->observations->pageCapacity.store(pageCapacity_);
  for (auto tried = requested; tried > pageCapacity_; tried = std::max<uint64_t>(1, tried / 2))
    config_->observations->capacityRefusals.fetch_add(1);
  auto pairs = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
  auto lease = std::move(reusable_lease_);
  {
    nvtx3::scoped_range range{"cugeo.pair_readiness"};
    if (const auto fault = cudf_interop::borrow_pairs(lease, result.get(), stream, &pairs,
                                                      {std::nullopt, state_->session->cuda_context(),
                                                       state_->session->device()}, "cuGeo SDK");
        fault != cudf_interop::pair_view_fault::none) {
      throw std::runtime_error(std::string{"SDK pair page lease breaks its view contract: "} +
                               cudf_interop::pair_view_fault_name(fault));
    }
  }
  auto table = [&] {
    nvtx3::scoped_range range{"cugeo.pair_gather"};
    return cudf_interop::gather_pairs({device->getTableView(), state_->table->view()}, pairs,
        config_->projections, stream, cudf_velox::get_output_mr());
  }();
  // This completes all pair/table reads. CudfVector's constructor itself
  // supplies no producer wait, so readiness must precede publication.
  {
    nvtx3::scoped_range range{"cugeo.consumer_retirement"};
    lease.release("cuGeo SDK");
    reusable_lease_ = std::move(lease);
  }
  config_->observations->pages.fetch_add(1);
  config_->observations->pairs.fetch_add(pairs.length);
  auto progress = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_pair_cursor_info>();
  checkSpatial(cugeo_geometry_cuda_pair_cursor_get_info(cursor_.get(), &progress, &diagnostic), diagnostic);
  if (progress.state == CUGEO_GEOMETRY_CUDA_CURSOR_DONE) {
    cursor_.reset(); geometry_.reset(); input_.reset();
  }
  if (!pairs.length) return nullptr;
  return std::make_shared<cudf_velox::CudfVector>(pool(), outputType_, pairs.length, std::move(table), stream);
}
void SpatialProbe::doClose() {
  cursor_.reset(); geometry_.reset(); input_.reset(); state_.reset();
  CudfOperatorBase::doClose();
}
} // namespace cugeo::geometry::velox
