// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: bounded build/probe operator lifecycle for one admitted spatial join.
// Does not own: canonical admission, spatial kernels or driver registration.
#pragma once
#include <cugeo/geometry/velox/exec/join_state.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <velox/experimental/cudf/exec/CudfOperator.h>

namespace cugeo::geometry::velox {
class SpatialBuild final : public facebook::velox::cudf_velox::CudfOperatorBase {
 public:
  SpatialBuild(int32_t, facebook::velox::exec::DriverCtx*, const facebook::velox::core::PlanNodeId&,
               std::shared_ptr<const JoinConfig>);
  bool needsInput() const override { return !noMoreInput_; }
  bool isFinished() override { return noMoreInput_; }
  facebook::velox::exec::BlockingReason isBlocked(facebook::velox::ContinueFuture*) override {
    return facebook::velox::exec::BlockingReason::kNotBlocked;
  }
 protected:
  void doAddInput(facebook::velox::RowVectorPtr) override;
  facebook::velox::RowVectorPtr doGetOutput() override { return nullptr; }
  void doNoMoreInput() override;
  void doClose() override;
 private:
  std::shared_ptr<const JoinConfig> config_;
  std::vector<facebook::velox::cudf_velox::CudfVectorPtr> inputs_;
  uint64_t rows_ = 0, bytes_ = 0;
};
class SpatialProbe final : public facebook::velox::cudf_velox::CudfOperatorBase {
 public:
  SpatialProbe(int32_t, facebook::velox::exec::DriverCtx*, facebook::velox::RowTypePtr,
               const facebook::velox::core::PlanNodeId&, std::shared_ptr<const JoinConfig>);
  bool needsInput() const override { return !noMoreInput_ && !input_; }
  bool isFinished() override { return noMoreInput_ && !input_; }
  facebook::velox::exec::BlockingReason isBlocked(facebook::velox::ContinueFuture*) override;
 protected:
  void doAddInput(facebook::velox::RowVectorPtr) override;
  facebook::velox::RowVectorPtr doGetOutput() override;
  void doClose() override;
 private:
  std::shared_ptr<const JoinConfig> config_;
  std::shared_ptr<JoinState> state_;
  cugeo::geometry::cuda::geometry geometry_;
  cugeo::geometry::cuda::pair_cursor cursor_;
  cudf_interop::lease_owner<cugeo_geometry_cuda_device_lease, EngineFailure> reusable_lease_ =
      cudf_interop::make_device_lease_owner<EngineFailure>(
          cudf_interop::retained_device_leases().quarantine());
  // JoinLimits::pageRows at each new cursor; keeps that cursor's halvings
  // across its pages.
  uint64_t pageCapacity_ = 0;
};
} // namespace cugeo::geometry::velox
