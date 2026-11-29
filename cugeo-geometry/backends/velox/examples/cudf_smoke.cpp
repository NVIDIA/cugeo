// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: independent extension-spike results and GPU-selection assertions.
// Does not own: spatial kernels, admission, production resources or operators.
#include <cugeo/geometry/velox/registration/passthrough.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include "embedding.h"
#include <cudf/utilities/pinned_memory.hpp>
#include <folly/init/Init.h>
#include <velox/core/QueryCtx.h>
#include <velox/exec/PlanNodeStats.h>
#include <velox/exec/Task.h>
#include <velox/experimental/cudf/CudfConfig.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <velox/functions/Registerer.h>
#include <velox/functions/prestosql/Comparisons.h>
#include <velox/vector/FlatVector.h>
#include <iostream>

namespace facebook::velox::aggregate::prestosql {
void registerCountAggregate(const std::vector<std::string>&, bool, bool);
}
namespace {
using namespace facebook::velox;
// A deliberately CPU-only embedding operator, with no cuDF adapter. This
// proves explicit conversions and rejection when fallback is disabled.
class CpuNode final : public core::PlanNode {
 public:
  explicit CpuNode(core::PlanNodePtr source) : PlanNode("cpu"), sources_{std::move(source)} {}
  const RowTypePtr& outputType() const override { return sources_[0]->outputType(); }
  const std::vector<core::PlanNodePtr>& sources() const override { return sources_; }
  std::string_view name() const override { return "CpuOnlyFixture"; }
 private:
  void addDetails(std::stringstream&) const override {}
  std::vector<core::PlanNodePtr> sources_;
};
class CpuOperator final : public exec::Operator {
 public:
  CpuOperator(int32_t id, exec::DriverCtx* ctx, const std::shared_ptr<const CpuNode>& node)
      : Operator(ctx, node->outputType(), id, node->id(), "CpuOnlyFixture") {}
  bool needsInput() const override { return !noMoreInput_ && !input_; }
  void addInput(RowVectorPtr input) override {
    VELOX_CHECK(needsInput());
    VELOX_CHECK(input->childAt(0)->as<FlatVector<int64_t>>(), "CPU fallback needs host vectors");
    input_ = std::move(input);
  }
  RowVectorPtr getOutput() override { return std::exchange(input_, nullptr); }
  bool isFinished() override { return noMoreInput_ && !input_; }
  exec::BlockingReason isBlocked(ContinueFuture*) override { return exec::BlockingReason::kNotBlocked; }
};
class CpuTranslator final : public exec::Operator::PlanNodeTranslator {
 public:
  std::unique_ptr<exec::Operator> toOperator(exec::DriverCtx* ctx, int32_t id,
                                           const core::PlanNodePtr& node) override {
    if (auto typed = std::dynamic_pointer_cast<const CpuNode>(node)) {
      return std::make_unique<CpuOperator>(id, ctx, typed);
    }
    return nullptr;
  }
};
core::PlanNodePtr plan(memory::MemoryPool* pool,
                      std::shared_ptr<cugeo::geometry::velox::DeliveryObservations> observed,
                      bool fallback) {
  auto type = ROW({"key", "payload"}, {BIGINT(), VARCHAR()});
  auto input = BaseVector::create<RowVector>(type, 5, pool);
  auto* key = input->childAt(0)->as<FlatVector<int64_t>>();
  auto* payload = input->childAt(1)->as<FlatVector<StringView>>();
  const int64_t keys[]{2, 1, 2, 3, 1};
  for (int i = 0; i < 5; ++i) {
    key->set(i, keys[i]);
    payload->set(i, StringView("carried"));
  }
  payload->setNull(3, true);
  auto values = std::make_shared<core::ValuesNode>("values", std::vector<RowVectorPtr>{input});
  auto field = std::make_shared<core::FieldAccessTypedExpr>(BIGINT(), "key");
  auto literal = std::make_shared<core::ConstantTypedExpr>(BIGINT(), variant(int64_t{1}));
  auto condition = std::make_shared<core::CallTypedExpr>(BOOLEAN(),
      std::vector<core::TypedExprPtr>{field, literal}, "gt");
  core::PlanNodePtr filtered = std::make_shared<core::FilterNode>("filter", condition, values);
  if (fallback) filtered = std::make_shared<CpuNode>(filtered);
  auto device = std::make_shared<cugeo::geometry::velox::DevicePassthroughNode>(
      "device", filtered, std::move(observed));
  core::AggregationNode::Aggregate count{};
  count.call = std::make_shared<core::CallTypedExpr>(BIGINT(),
      std::vector<core::TypedExprPtr>{}, "count");
  auto groups = std::make_shared<core::AggregationNode>("group",
      core::AggregationNode::Step::kSingle,
      std::vector<core::FieldAccessTypedExprPtr>{field},
      std::vector<core::FieldAccessTypedExprPtr>{}, std::vector<std::string>{"count"},
      std::vector<core::AggregationNode::Aggregate>{count}, false, false, device);
  return std::make_shared<core::OrderByNode>("sort",
      std::vector<core::FieldAccessTypedExprPtr>{field},
      std::vector<core::SortOrder>{core::SortOrder(true, true)}, false, groups);
}
void smoke(memory::MemoryPool* pool, bool fallback = false) {
  auto observed = std::make_shared<cugeo::geometry::velox::DeliveryObservations>();
  auto task = exec::Task::create("cugeo-cudf-extension", core::PlanFragment{plan(pool, observed, fallback)},
      0, core::QueryCtx::create(), exec::Task::ExecutionMode::kSerial);
  std::vector<std::pair<int64_t, int64_t>> result;
  cugeo::geometry::velox::test::consumePages(task,[&](const RowVectorPtr& output) {
    auto* key = output->childAt(0)->as<FlatVector<int64_t>>();
    auto* count = output->childAt(1)->as<FlatVector<int64_t>>();
    VELOX_CHECK(key && count, "final conversion must produce host vectors");
    for (vector_size_t i = 0; i < output->size(); ++i) {
      result.emplace_back(key->valueAt(i), count->valueAt(i));
    }
  });
  const std::vector<std::pair<int64_t, int64_t>> expected{{2, 2}, {3, 1}};
  VELOX_CHECK(result == expected, "incorrect filtered/grouped/sorted result");
  VELOX_CHECK_EQ(observed->deviceRows.load(), 3);
  VELOX_CHECK_GT(observed->deviceBatches.load(), 0);
  auto stats = exec::toPlanStats(task->taskStats());
  auto groupOperator = std::string{"CudfGroupby"} +
      std::string{core::AggregationNode::toName(core::AggregationNode::Step::kSingle)};
  for (const auto& [node, op] : std::vector<std::pair<std::string, std::string>>{
      {"filter", "CudfFilterProject"}, {"group", groupOperator}, {"sort", "CudfOrderBy"}}) {
    const auto& operators = stats.at(node).operatorStats;
    VELOX_CHECK(operators.count(op), "{} did not use {}", node, op);
  }
  VELOX_CHECK(stats.at("values").operatorStats.count("Values"));
  VELOX_CHECK(stats.at("filter").operatorStats.count("CudfFromVelox"));
  VELOX_CHECK(stats.at("sort").operatorStats.count("CudfToVelox"));
  VELOX_CHECK_EQ(stats.at("device").operatorStats.size(), fallback ? 2 : 1);
  VELOX_CHECK(stats.at("device").operatorStats.count("CuGeoDevicePassthrough"));
  if (fallback) {
    VELOX_CHECK(stats.at("filter").operatorStats.count("CudfToVelox"));
    VELOX_CHECK(stats.at("device").operatorStats.count("CudfFromVelox"));
    VELOX_CHECK(stats.at("cpu").operatorStats.count("CpuOnlyFixture"));
  }
  std::cout << "Velox-cuDF Values/filter/custom-device/group/sort: PASS\n";
}
} // namespace
int main(int argc, char** argv) {
  return cugeo::geometry::velox::test::runEmbedding([&] {
    folly::Init init(&argc, &argv, folly::InitOptions{}.useGFlags(false));
    // Qualification owns no process-lifetime pinned cache. Configure cuDF's
    // public resource before its first allocation; zero retains the upstream
    // pinned allocator and makes each allocation's retirement observable.
    // Production pool sizing belongs to the embedding process, not registration.
    VELOX_CHECK(::cudf::config_default_pinned_memory_resource({size_t{0}}),
                "fixture must configure pinned memory before any cuDF allocation");
    facebook::velox::memory::MemoryManager::initialize({});
    auto pool = cugeo::geometry::velox::test::keepAlive(facebook::velox::memory::memoryManager()->addLeafPool("cugeo-fixture"));
    facebook::velox::registerFunction<facebook::velox::functions::GtFunction,
                                      bool, int64_t, int64_t>({"gt"});
    facebook::velox::aggregate::prestosql::registerCountAggregate({"count"}, false, false);
    facebook::velox::exec::Operator::registerOperator(std::make_unique<CpuTranslator>());
    auto& config = facebook::velox::cudf_velox::CudfConfig::getInstance();
    config.allowCpuFallback = false; // Values/output are permitted explicit boundaries.
    config.memoryResource = "async";
    facebook::velox::cudf_velox::registerCudf();
    cugeo::geometry::velox::registerCuGeo();
    smoke(pool.get());
    smoke(pool.get()); // immediate task/process reuse and owner retirement
    cugeo::geometry::velox::test::retireResources();
    config.allowCpuFallback = true;
    facebook::velox::cudf_velox::registerCudf();
    cugeo::geometry::velox::registerCuGeo();
    smoke(pool.get(), true);
    cugeo::geometry::velox::test::retireResources();
    config.allowCpuFallback = false;
    facebook::velox::cudf_velox::registerCudf();
    cugeo::geometry::velox::registerCuGeo();
    bool rejected = false;
    try { smoke(pool.get(), true); }
    catch (const facebook::velox::VeloxException& error) {
      rejected = std::string(error.what()).find("Replacement with cuDF operator failed") != std::string::npos;
    }
    VELOX_CHECK(rejected, "CPU-only operator must be rejected without fallback");
    smoke(pool.get());
    cugeo::geometry::velox::test::retireResources();
    return 0;
  });
}
