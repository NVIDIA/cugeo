// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: one pending CudfVector, backpressure, and delivery observations.
// Does not own: CUDA kernels, buffer conversion, stream readiness, registration.
#include <cugeo/geometry/velox/exec/passthrough.h>
#include <velox/experimental/cudf/vector/CudfVector.h>
#include <utility>

namespace cugeo::geometry::velox {
using namespace facebook::velox;
DevicePassthrough::DevicePassthrough(int32_t id, exec::DriverCtx* ctx,
                                   RowTypePtr output, const core::PlanNodeId& nodeId,
                                   std::shared_ptr<DeliveryObservations> observations)
    : CudfOperatorBase(id, ctx, std::move(output), nodeId, "CuGeoDevicePassthrough"),
      observations_(std::move(observations)) {}

void DevicePassthrough::doAddInput(RowVectorPtr input) {
  VELOX_CHECK(needsInput(), "undrained cuGeo output");
  VELOX_CHECK(std::dynamic_pointer_cast<cudf_velox::CudfVector>(input),
              "cuGeo GPU operator requires CudfVector delivery");
  observations_->deviceBatches.fetch_add(1);
  observations_->deviceRows.fetch_add(input->size());
  input_ = std::move(input);
}

RowVectorPtr DevicePassthrough::doGetOutput() {
  // Keep both the owner and its producer stream. No new work/dependency exists.
  return std::exchange(input_, nullptr);
}
} // namespace cugeo::geometry::velox
