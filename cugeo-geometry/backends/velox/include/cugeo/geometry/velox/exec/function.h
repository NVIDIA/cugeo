// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: one bounded scalar batch and provider session per operator instance.
// Does not own: semantic binding, relational selection or geometry algorithms.
#pragma once
#include <cugeo/geometry/velox/contracts/function_config.h>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <velox/experimental/cudf/exec/CudfOperator.h>
namespace cugeo::geometry::velox {
class SpatialFunction final : public facebook::velox::cudf_velox::CudfOperatorBase {
 public:
  SpatialFunction(int32_t,facebook::velox::exec::DriverCtx*,facebook::velox::RowTypePtr,
      const facebook::velox::core::PlanNodeId&,std::shared_ptr<const FunctionConfig>);
  bool needsInput() const override { return !noMoreInput_ && !input_; }
  bool isFinished() override { return noMoreInput_ && !input_; }
  facebook::velox::exec::BlockingReason isBlocked(facebook::velox::ContinueFuture*) override {
    return facebook::velox::exec::BlockingReason::kNotBlocked;
  }
 protected:
  void doAddInput(facebook::velox::RowVectorPtr) override;
  facebook::velox::RowVectorPtr doGetOutput() override;
  void doClose() override;
 private:
  std::shared_ptr<const FunctionConfig> config_;
  std::unique_ptr<cudf_interop::spatial_session> session_;
};
} // namespace cugeo::geometry::velox
