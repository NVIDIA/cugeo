// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: bounded device-batch pass-through operator used by the extension spike.
// Does not own: spatial computation, copies, stream changes, registration.
#pragma once
#include <cugeo/geometry/velox/contracts/passthrough.h>
#include <velox/experimental/cudf/exec/CudfOperator.h>

namespace cugeo::geometry::velox {
class DevicePassthrough final : public facebook::velox::cudf_velox::CudfOperatorBase {
 public:
  DevicePassthrough(int32_t id, facebook::velox::exec::DriverCtx* ctx,
                    facebook::velox::RowTypePtr output,
                    const facebook::velox::core::PlanNodeId& nodeId,
                    std::shared_ptr<DeliveryObservations> observations);
  bool needsInput() const override { return !noMoreInput_ && !input_; }
  bool isFinished() override { return noMoreInput_ && !input_; }
  facebook::velox::exec::BlockingReason isBlocked(facebook::velox::ContinueFuture*) override {
    return facebook::velox::exec::BlockingReason::kNotBlocked;
  }
 protected:
  void doAddInput(facebook::velox::RowVectorPtr input) override;
  facebook::velox::RowVectorPtr doGetOutput() override;
 private:
  std::shared_ptr<DeliveryObservations> observations_;
};
} // namespace cugeo::geometry::velox
