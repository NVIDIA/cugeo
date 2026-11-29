// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: bounded resident build ingestion and one index publication.
// Does not own: admission, table conversion, spatial computation or probing.
#include <cugeo/geometry/velox/exec/join.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <velox/exec/Task.h>
#include <limits>

namespace cugeo::geometry::velox {
using namespace facebook::velox;
SpatialBuild::SpatialBuild(int32_t id, exec::DriverCtx* context, const core::PlanNodeId& node,
                           std::shared_ptr<const JoinConfig> config)
    : CudfOperatorBase(id, context, nullptr, node, "CuGeoSpatialBuild"), config_(std::move(config)) {}
void SpatialBuild::doAddInput(RowVectorPtr rows) {
  VELOX_CHECK(needsInput());
  auto input = std::dynamic_pointer_cast<cudf_velox::CudfVector>(rows);
  VELOX_CHECK(input, "spatial build requires CudfVector");
  validateJoinInput(*input, config_->fields[1]);
  const uint64_t count = input->size(), bytes = input->estimateFlatSize();
  require(count <= config_->limits.buildRows - rows_, RefusalClass::ResourceLimit, "spatial build",
      "resident build rows exceed JoinLimits::buildRows");
  require(bytes <= config_->limits.buildBytes - bytes_, RefusalClass::ResourceLimit, "spatial build",
      "resident build bytes exceed JoinLimits::buildBytes");
  require(count <= uint64_t(std::numeric_limits<::cudf::size_type>::max()) - rows_, RefusalClass::ResourceLimit,
      "spatial build", "resident build rows exceed the cuDF table extent");
  rows_ += count; bytes_ += bytes;
  inputs_.push_back(std::move(input));
  config_->observations->buildInputRows.fetch_add(count);
}
void SpatialBuild::doNoMoreInput() {
  CudfOperatorBase::doNoMoreInput();
  auto state = std::make_shared<JoinState>(*config_, std::move(inputs_));
  auto bridge = std::dynamic_pointer_cast<SpatialJoinBridge>(operatorCtx_->task()->getCustomJoinBridge(
      operatorCtx_->driverCtx()->splitGroupId, planNodeId()));
  VELOX_CHECK(bridge);
  bridge->publish(std::move(state));
}
void SpatialBuild::doClose() { inputs_.clear(); CudfOperatorBase::doClose(); }
} // namespace cugeo::geometry::velox
