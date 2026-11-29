// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: real serial caller-failure retirement and independent geometry result controls.
// Does not own: scheduling, registration or geometry computation.
#include "embedding.h"
#include "benchmark_fixture.h"
#include <cugeo/geometry/velox/registration/function.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include <cudf/utilities/pinned_memory.hpp>
#include <folly/init/Init.h>
#include <velox/experimental/cudf/CudfConfig.h>
#include <velox/experimental/cudf/exec/CudfConversion.h>
#include <optional>
#include <sstream>

namespace {
using namespace facebook::velox;
namespace test = cugeo::geometry::velox::test;
using Result = std::pair<int64_t, std::optional<double>>;
enum class Shape { Rectangle, Null, Empty };
const std::vector<std::pair<int64_t,Shape>> inputRows{{7,Shape::Rectangle}, {7,Shape::Rectangle},
    {9,Shape::Null}, {11,Shape::Empty}, {7,Shape::Rectangle}, {9,Shape::Null},
    {11,Shape::Empty}, {7,Shape::Rectangle}};
const std::vector<Result> expected{{7,16.}, {7,16.}, {9,std::nullopt}, {11,0.},
                                   {7,16.}, {9,std::nullopt}, {11,0.}, {7,16.}};
struct CallerFailure : std::runtime_error {
  CallerFailure() : std::runtime_error("between-page caller failure") {}
};
struct ErrorCapture {
  std::ostringstream text;
  std::streambuf* previous = std::cerr.rdbuf(text.rdbuf());
  ~ErrorCapture() { std::cerr.rdbuf(previous); std::cerr << text.str(); }
};
std::shared_ptr<exec::Task> task(memory::MemoryPool* pool) {
  auto type = ROW({"id","shape"}, {BIGINT(),VARBINARY()});
  std::vector<RowVectorPtr> inputs;
  std::string empty(1,'\1');
  cugeo::geometry::velox::benchmark::word(empty,3); cugeo::geometry::velox::benchmark::word(empty,0);
  for (size_t begin = 0; begin < inputRows.size(); begin += 2) {
    auto input = BaseVector::create<RowVector>(type,2,pool);
    for (size_t i = 0; i < 2; ++i) {
      const auto& row = inputRows[begin+i];
      input->childAt(0)->as<FlatVector<int64_t>>()->set(i,row.first);
      const auto bytes = row.second == Shape::Empty ? empty : cugeo::geometry::velox::benchmark::rectangle(0);
      input->childAt(1)->as<FlatVector<StringView>>()->set(i,StringView(bytes));
      input->childAt(1)->setNull(i,row.second == Shape::Null);
    }
    inputs.push_back(std::move(input));
  }
  auto values = std::make_shared<core::ValuesNode>("rows",std::move(inputs));
  auto plan = std::make_shared<cugeo::geometry::velox::SpatialFunctionNode>("area",values,
      std::vector<CuGeoGeometryFragmentField>{{91,3,0,0,0},{7,7,1,4,1}},
      CUGEO_GEOMETRY_FUNCTION_AREA,std::vector<uint32_t>{1},"area");
  auto context = core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {core::QueryConfig::kPreferredOutputBatchRows,"2"},
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows,"2"}}}).build();
  return exec::Task::create("serial-lifetime",core::PlanFragment{plan},0,
      std::move(context),exec::Task::ExecutionMode::kSerial);
}
void registerEngine() {
  cudf_velox::registerCudf(); cugeo::geometry::velox::registerCuGeo();
}
void serialFailureAndReuse(const std::shared_ptr<memory::MemoryPool>& pool) {
  std::weak_ptr<exec::Task> retired;
  std::weak_ptr<RowVector> releasedOutput;
  ContinueFuture deleted;
  bool primaryObserved = false;
  ErrorCapture errors;
  const auto failed = test::runEmbedding([&]() -> int {
    test::keepAlive(pool); registerEngine();
    auto query = task(pool.get()); retired = query;
    deleted = query->taskDeletionFuture();
    try {
      test::consumePages(query,[&](const RowVectorPtr& output) {
        releasedOutput = output;
        VELOX_CHECK_GT(output->size(),0);
        VELOX_CHECK_LT(output->size(),expected.size(),"caller failure must be between pages");
        VELOX_CHECK_EQ(query->state(),exec::TaskState::kRunning);
        throw CallerFailure{};
      });
    } catch (const CallerFailure&) { primaryObserved = true; throw; }
    VELOX_FAIL("caller failure was not delivered");
  });
  VELOX_CHECK(primaryObserved && failed != 0,"primary caller failure must remain observable");
  VELOX_CHECK(retired.expired(),"serial task must be deleted before embedding teardown returns");
  VELOX_CHECK(deleted.isReady(),"Task deletion completion must be delivered");
  std::move(deleted).get();
  VELOX_CHECK(releasedOutput.expired(),"caller result must retire before upstream teardown");
  const auto diagnostic = errors.text.str();
  const auto primary = diagnostic.find("between-page caller failure");
  const auto cleanup = diagnostic.find("task cleanup: cancelling and waiting");
  VELOX_CHECK(primary != std::string::npos && cleanup != std::string::npos && primary < cleanup,
      "primary diagnostic must precede the cancellation wait");
  const auto recovered = test::runEmbedding([&] {
    test::keepAlive(pool); registerEngine();
    auto query = task(pool.get());
    std::vector<Result> actual;
    test::consumeRows(query,[&](const RowVectorPtr& output,vector_size_t row) {
      const auto area = output->childAt(2);
      actual.emplace_back(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(row),
          area->isNullAt(row) ? std::nullopt : std::optional{area->as<FlatVector<double>>()->valueAt(row)});
    });
    auto oracle = expected;
    std::sort(actual.begin(),actual.end()); std::sort(oracle.begin(),oracle.end());
    VELOX_CHECK(actual == oracle,"4x4 area, EMPTY, NULL and duplicate occurrence bag");
    return 0;
  });
  VELOX_CHECK_EQ(recovered,0,"registration and full geometry results after caller failure");
  std::cout << "serial caller status=" << failed << "; task/output deleted; rebind exact rows="
            << expected.size() << '\n';
}
void cleanupDiagnostic() {
  ErrorCapture errors;
  const auto status = test::runEmbedding([]() -> int { throw CallerFailure{}; },[] {
    throw std::logic_error("caller cleanup failure");
  });
  VELOX_CHECK_NE(status,0,"cleanup failure must not become successful teardown");
  const auto diagnostic = errors.text.str();
  const auto primary = diagnostic.find("between-page caller failure");
  const auto cleanup = diagnostic.find("embedding cleanup failed: caller cleanup failure");
  VELOX_CHECK(primary != std::string::npos && cleanup != std::string::npos && primary < cleanup,
      "primary and actual cleanup callback failures must be reported separately");
  test::retireResources();
  std::cout << "separate primary/cleanup diagnostics: PASS\n";
}
struct CancellationCompletionFailure : std::runtime_error {
  CancellationCompletionFailure() : std::runtime_error("injected exceptional cancellation completion") {}
};
struct ExceptionalCancellation {
  std::shared_ptr<exec::Task> actual;
  std::shared_ptr<bool> injected;
  ContinueFuture requestCancel() {
    // The task cancels normally; only its completion continuation throws.
    return actual->requestCancel().deferValue([signal = injected](folly::Unit) -> folly::Unit {
      *signal = true;
      throw CancellationCompletionFailure{};
    });
  }
};
struct PendingCapture {
  RowVectorPtr output;
  std::shared_ptr<memory::MemoryPool> inputPool;
};
int exceptionalCancellation() {
  std::weak_ptr<exec::Task> retainedTask;
  std::weak_ptr<RowVector> retainedOutput;
  std::weak_ptr<PendingCapture> retainedCapture;
  std::weak_ptr<memory::MemoryPool> retainedPool;
  auto injected = std::make_shared<bool>(false);
  bool primaryObserved = false, cleanupCalled = false;
  ErrorCapture errors;
  const auto status = test::runEmbedding([&]() -> int {
    auto pool = test::keepAlive(memory::memoryManager()->addLeafPool("exceptional-completion-input"));
    retainedPool = pool;
    registerEngine();
    auto query = std::make_shared<ExceptionalCancellation>(ExceptionalCancellation{task(pool.get()),injected});
    retainedTask = query->actual;
    auto capture = std::make_shared<PendingCapture>();
    capture->inputPool = pool; retainedCapture = capture;
    test::SerialExecutor executor;
    try {
      test::withTaskRetirement(query,executor,[] {},[&] {
        capture->output = query->actual->next(); retainedOutput = capture->output;
        VELOX_CHECK(capture->output && capture->output->size() > 0);
        VELOX_CHECK_LT(capture->output->size(),expected.size(),"failure must follow a partial real GPU page");
        throw CallerFailure{};
      },capture);
    } catch (const CallerFailure&) { primaryObserved = true; throw; }
    VELOX_FAIL("caller failure was not delivered");
  },[&] { cleanupCalled = true; });
  VELOX_CHECK(primaryObserved && status != 0,"primary exception must survive exceptional cancellation");
  VELOX_CHECK(*injected,"the real cancellation completion continuation must run");
  VELOX_CHECK(cudf_velox::cudfIsRegistered() && !cleanupCalled,
      "exceptional cancellation completion must block upstream teardown");
  auto binding = cugeo::geometry::velox::engineResource();
  bool teardownBlocked = false;
  try { test::retireResources(); }
  catch (const std::runtime_error&) { teardownBlocked = true; }
  VELOX_CHECK(teardownBlocked && cudf_velox::cudfIsRegistered(),"explicit teardown must retain uncertain owners");
  VELOX_CHECK(!retainedTask.expired() && !retainedOutput.expired() &&
      !retainedCapture.expired() && !retainedPool.expired(),"uncertain task/output/captures/input pool must remain reachable");
  VELOX_CHECK_EQ(retainedTask.lock()->state(),exec::TaskState::kCanceled);
  auto output = retainedOutput.lock();
  std::vector<Result> actual;
  for (vector_size_t row = 0; row < output->size(); ++row) {
    const auto area = output->childAt(2);
    actual.emplace_back(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(row),
        area->isNullAt(row) ? std::nullopt : std::optional{area->as<FlatVector<double>>()->valueAt(row)});
  }
  const std::vector<Result> prefix(expected.begin(),expected.begin()+actual.size());
  VELOX_CHECK(actual == prefix,"retained partial geometry output remains readable");
  const auto diagnostic = errors.text.str();
  const auto primary = diagnostic.find("between-page caller failure");
  const auto cleanup = diagnostic.find("task cleanup failed: injected exceptional cancellation completion");
  VELOX_CHECK(primary != std::string::npos && cleanup != std::string::npos && primary < cleanup,
      "primary and exceptional completion diagnostics must remain separate and ordered");
  std::cout << "exceptional cancellation: primary preserved; task/output/captures/input pool retained; upstream teardown blocked\n";
  return 0;
}
}
int main(int argc,char** argv) {
  try {
    const bool exceptional = argc == 2 && std::string(argv[1]) == "--exceptional-cancellation";
    VELOX_CHECK(argc == 1 || exceptional,"unknown embedding contract selector");
    folly::Init init(&argc,&argv,folly::InitOptions{}.useGFlags(false));
    VELOX_CHECK(::cudf::config_default_pinned_memory_resource({size_t{0}}));
    memory::MemoryManager::initialize({});
    auto& config = cudf_velox::CudfConfig::getInstance();
    config.allowCpuFallback = false; config.memoryResource = "async";
    if (exceptional) return exceptionalCancellation();
    auto pool = memory::memoryManager()->addLeafPool("embedding-contract");
    serialFailureAndReuse(pool); cleanupDiagnostic();
    return 0;
  } catch (...) {
    test::reportFailure("embedding contract failed",std::current_exception());
    return 1;
  }
}
