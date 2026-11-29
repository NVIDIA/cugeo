// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: Velox translator and GPU-delivery registration.
// Does not own: operation meaning, query state, resource lifetime, GPU execution.
#include <cugeo/geometry/velox/registration/registration.h>
#include <cugeo/geometry/velox/registration/passthrough.h>
#include <cugeo/geometry/velox/registration/join.h>
#include <cugeo/geometry/velox/registration/function.h>
#include <cugeo/geometry/velox/exec/passthrough.h>
#include <cugeo/geometry/velox/exec/join.h>
#include <cugeo/geometry/velox/exec/function.h>
#include <cugeo/geometry/velox/runtime/resource.h>
#include <velox/experimental/cudf/exec/OperatorAdapters.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <mutex>

namespace cugeo::geometry::velox {
using namespace facebook::velox;
namespace {
class Translator final : public exec::Operator::PlanNodeTranslator {
 public:
  std::unique_ptr<exec::Operator> toOperator(exec::DriverCtx* ctx, int32_t id,
                                           const core::PlanNodePtr& node) override {
    if (auto typed = std::dynamic_pointer_cast<const DevicePassthroughNode>(node)) {
      return std::make_unique<DevicePassthrough>(id, ctx, typed->outputType(),
                                                typed->id(), typed->observations);
    }
    if (auto join = std::dynamic_pointer_cast<const SpatialJoinNode>(node)) {
      return std::make_unique<SpatialProbe>(id, ctx, join->outputType(), join->id(), join->config);
    }
    if (auto function = std::dynamic_pointer_cast<const SpatialFunctionNode>(node)) {
      return std::make_unique<SpatialFunction>(id, ctx, function->outputType(), function->id(), function->config);
    }
    return nullptr;
  }
  std::unique_ptr<exec::JoinBridge> toJoinBridge(const core::PlanNodePtr& node) override {
    return std::dynamic_pointer_cast<const SpatialJoinNode>(node) ? std::make_unique<SpatialJoinBridge>() : nullptr;
  }
  exec::OperatorSupplier toOperatorSupplier(const core::PlanNodePtr& node) override {
    if (auto join = std::dynamic_pointer_cast<const SpatialJoinNode>(node)) {
      return [join](int32_t id, exec::DriverCtx* ctx) {
        return std::make_unique<SpatialBuild>(id, ctx, join->id(), join->config);
      };
    }
    return nullptr;
  }
  std::optional<uint32_t> maxDrivers(const core::PlanNodePtr& node) override {
    // The SDK context serializes calls and this build owns one resident table.
    // Do not claim multi-driver coordination until its dedicated gate passes.
    return std::dynamic_pointer_cast<const SpatialJoinNode>(node) ? std::optional<uint32_t>{1} : std::nullopt;
  }
};
class DeliveryAdapter final : public cudf_velox::OperatorAdapter {
 public:
  DeliveryAdapter() : OperatorAdapter("CuGeoDeviceDelivery") {}
  bool canHandle(const exec::Operator* op) const override {
    return dynamic_cast<const DevicePassthrough*>(op) != nullptr ||
        dynamic_cast<const SpatialBuild*>(op) != nullptr || dynamic_cast<const SpatialProbe*>(op) != nullptr ||
        dynamic_cast<const SpatialFunction*>(op) != nullptr;
  }
  bool canRunOnGPU(const exec::Operator*, const core::PlanNodePtr&,
                   exec::DriverCtx*) const override { return true; }
  bool acceptsGpuInput() const override { return true; }
  bool producesGpuOutput() const override { return true; }
  bool keepOperator() const override { return true; }
  std::vector<std::unique_ptr<exec::Operator>> createReplacements(
      const exec::Operator*, const core::PlanNodePtr&, exec::DriverCtx*,
      int32_t) const override { return {}; }
};
} // namespace
void registerCuGeo() {
  VELOX_CHECK(cudf_velox::cudfIsRegistered(), "registerCudf must precede registerCuGeo");
  bindEngineResource();
  // Translators have process lifetime; only register that factory once, while
  // the GPU registry is cleared by upstream unregisterCudf().
  static std::once_flag translator;
  std::call_once(translator, [] {
    exec::Operator::registerOperator(std::make_unique<Translator>());
  });
  auto& registry = cudf_velox::OperatorAdapterRegistry::getInstance();
  for (const auto& adapter : registry.getAdapters()) {
    VELOX_CHECK(adapter->name() != "CuGeoDeviceDelivery", "cuGeo already registered");
  }
  registry.registerAdapter(std::make_unique<DeliveryAdapter>());
}
} // namespace cugeo::geometry::velox
