// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: one resident build domain, prepared index and query-local join bridge.
// Does not own: binding, spatial algorithms, table gathers or registration.
#pragma once
#include <cugeo/geometry/velox/contracts/join.h>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <velox/exec/JoinBridge.h>
#include <velox/experimental/cudf/vector/CudfVector.h>
#include <rmm/cuda_stream.hpp>

namespace cugeo::geometry::velox {
struct JoinState {
  JoinState(const JoinConfig&, std::vector<facebook::velox::cudf_velox::CudfVectorPtr>);
  std::unique_ptr<cudf_interop::spatial_session> session;
  rmm::cuda_stream buildStream;
  std::unique_ptr<::cudf::table> table;
  cugeo::geometry::cuda::geometry geometry;
  cugeo::geometry::cuda::index index;
  cugeo_geometry_cuda_geometry_identity identity{};
};
class SpatialJoinBridge final : public facebook::velox::exec::JoinBridge {
 public:
  void publish(std::shared_ptr<JoinState>);
  std::shared_ptr<JoinState> get(facebook::velox::ContinueFuture*);
 private:
  std::shared_ptr<JoinState> state_;
};
void validateJoinInput(const facebook::velox::cudf_velox::CudfVector&,
                       const std::vector<CuGeoGeometryFragmentField>&);
} // namespace cugeo::geometry::velox
