// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: extension-spike Velox node and binding of delivery observations.
// Does not own: spatial semantics, GPU execution or resource allocation.
#pragma once
#include <cugeo/geometry/velox/contracts/passthrough.h>
#include <velox/core/PlanNode.h>

namespace cugeo::geometry::velox {
class DevicePassthroughNode final : public facebook::velox::core::PlanNode {
 public:
  DevicePassthroughNode(facebook::velox::core::PlanNodeId id,
                       facebook::velox::core::PlanNodePtr source,
                       std::shared_ptr<DeliveryObservations> observed)
      : PlanNode(std::move(id)), observations(std::move(observed)),
        sources_{std::move(source)} {}
  const facebook::velox::RowTypePtr& outputType() const override {
    return sources_[0]->outputType();
  }
  const std::vector<facebook::velox::core::PlanNodePtr>& sources() const override {
    return sources_;
  }
  std::string_view name() const override { return "CuGeoDevicePassthrough"; }
  const std::shared_ptr<DeliveryObservations> observations;
 private:
  void addDetails(std::stringstream& out) const override { out << "device delivery check"; }
  const std::vector<facebook::velox::core::PlanNodePtr> sources_;
};
} // namespace cugeo::geometry::velox
