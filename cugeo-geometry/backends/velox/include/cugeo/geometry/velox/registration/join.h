// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: explicit Velox spatial node and binding to a typed compiled fragment.
// Does not own: physical selection, device data, index state or join execution.
#pragma once
#include <cugeo/geometry/velox/contracts/join.h>
#include <velox/core/PlanNode.h>

namespace cugeo::geometry::velox {
// profile is the CUGEO_GEOMETRY_PROFILE_* value the request binds under; Select
// refuses an operation the profile does not admit.
class SpatialJoinNode final : public facebook::velox::core::PlanNode {
 public:
  SpatialJoinNode(facebook::velox::core::PlanNodeId id,
      facebook::velox::core::PlanNodePtr points, facebook::velox::core::PlanNodePtr regions,
      const std::array<std::vector<CuGeoGeometryFragmentField>, 2>& declarations,
      std::array<uint32_t, 2> geometryChannels, uint32_t predicate, uint32_t joinKind,
      const std::vector<CuGeoGeometryProjection>& projections, std::vector<std::string> outputNames,
      JoinLimits limits = {}, std::shared_ptr<JoinObservations> observations = nullptr,
      CuGeoGeometryProfile profile = CUGEO_GEOMETRY_PROFILE_POSTGIS);
  const facebook::velox::RowTypePtr& outputType() const override { return output_; }
  const std::vector<facebook::velox::core::PlanNodePtr>& sources() const override { return sources_; }
  std::string_view name() const override { return "CuGeoSpatialJoin"; }
  const std::shared_ptr<const JoinConfig> config;
 private:
  void addDetails(std::stringstream&) const override;
  const std::vector<facebook::velox::core::PlanNodePtr> sources_;
  facebook::velox::RowTypePtr output_;
};
} // namespace cugeo::geometry::velox
