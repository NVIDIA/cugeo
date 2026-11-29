// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: explicit typed spatial projection node and immutable configuration.
// Does not own: shared semantics, values, resources or spatial computation.
#pragma once
#include <cugeo/geometry/velox/contracts/function_config.h>
#include <velox/core/PlanNode.h>
namespace cugeo::geometry::velox {
// profile is the CUGEO_GEOMETRY_PROFILE_* value the request binds under; Select
// refuses an operation the profile does not admit.
class SpatialFunctionNode final : public facebook::velox::core::PlanNode {
 public:
  SpatialFunctionNode(facebook::velox::core::PlanNodeId,facebook::velox::core::PlanNodePtr,
      const std::vector<CuGeoGeometryFragmentField>&,uint32_t operation,std::vector<uint32_t> arguments,
      std::string outputName,uint32_t guard=UINT32_MAX,FunctionLimits={},
      std::shared_ptr<FunctionObservations> = {}, FunctionRadius radius={},
      CuGeoGeometryProfile profile=CUGEO_GEOMETRY_PROFILE_POSTGIS);
  const facebook::velox::RowTypePtr& outputType() const override { return output_; }
  const std::vector<facebook::velox::core::PlanNodePtr>& sources() const override { return sources_; }
  std::string_view name() const override { return "CuGeoSpatialFunction"; }
  const std::shared_ptr<const FunctionConfig> config;
 private:
  void addDetails(std::stringstream&) const override;
  std::vector<facebook::velox::core::PlanNodePtr> sources_;
  facebook::velox::RowTypePtr output_;
};
} // namespace cugeo::geometry::velox
