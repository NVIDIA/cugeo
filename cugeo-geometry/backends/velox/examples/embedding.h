// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: explicit example task, capture and resource retirement and failure reporting.
// Does not own: SDK children, quarantine or production registration.
#pragma once
#include <cugeo/geometry/velox/runtime/resource.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <velox/exec/Task.h>
#include <folly/executors/CPUThreadPoolExecutor.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <set>
#include <thread>
#include <iostream>
#include <exception>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cugeo::geometry::velox::test {
inline std::atomic<bool> tasksRetired{true};
inline std::mutex ownerMutex;
// Uncertain retirement keeps these owners reachable through process shutdown.
inline auto* embeddingOwners = new std::vector<std::shared_ptr<void>>;
template<class T>
std::shared_ptr<T> keepAlive(std::shared_ptr<T> owner) {
  std::lock_guard lock(ownerMutex);
  embeddingOwners->push_back(owner);
  return owner;
}
inline void reportFailure(const char* context, const std::exception_ptr& failure) {
  try { std::rethrow_exception(failure); }
  catch (const std::exception& error) { std::cerr << context << ": " << error.what() << std::endl; }
  catch (...) { std::cerr << context << ": unknown failure" << std::endl; }
}
struct ParallelConsumers {
  folly::CPUThreadPoolExecutor executor;
  std::mutex mutex;
  std::vector<size_t> seen;
  std::set<std::thread::id> threads;
  size_t closed = 0;
  std::condition_variable ready;
  std::vector<facebook::velox::ContinuePromise> backpressure;
  ParallelConsumers(size_t drivers, size_t rows) : executor(drivers), seen(rows, 0) {}
};
inline void retireResources() {
  if (!tasksRetired) throw std::runtime_error("task retirement failed; resource owners retained");
  unbindEngineResource();
  facebook::velox::cudf_velox::unregisterCudf();
}
// Consumers retire tasks and outputs before embedding cleanup. Uncertain
// retirement retains their owners and prevents upstream teardown.
template<class Body, class Cleanup = void(*)()>
int runEmbedding(Body&& body, Cleanup cleanup = +[] {}) {
  int status = 1;
  try { status = body(); }
  catch (...) { reportFailure("embedding failure", std::current_exception()); }
  if (!tasksRetired) {
    std::cerr << "task retirement failed; embedding and resource owners retained\n";
    return 1;
  }
  try { cleanup(); }
  catch (const std::exception& failure) {
    std::cerr << "embedding cleanup failed: " << failure.what() << '\n';
    return 1;
  }
  catch (...) { std::cerr << "unknown embedding cleanup failure\n"; return 1; }
  try {
    retireResources();
    { std::lock_guard lock(ownerMutex); embeddingOwners->clear(); }
  }
  catch (const std::exception& cleanup) {
    std::cerr << "resource cleanup failed: " << cleanup.what() << '\n';
    status = 1;
  }
  catch (...) { std::cerr << "unknown resource cleanup failure\n"; status = 1; }
  return status;
}
// Join while the task's consumer captures and executor are still alive. A
// timeout from the body does not establish retirement.
template<class Task, class Executor, class Release, class Body>
void withTaskRetirement(Task& task, Executor& executor, Release release, Body body,
                        std::shared_ptr<void> captures = {}) {
  std::exception_ptr primary;
  try { body(); }
  catch (...) {
    primary = std::current_exception();
    reportFailure("embedding failure", primary);
  }
  std::exception_ptr cleanupFailure;
  if (primary && task) {
    try {
      std::cerr << "task cleanup: cancelling and waiting" << std::endl;
      auto cancelled = task->requestCancel();
      release();
      std::move(cancelled).get();
    } catch (...) { cleanupFailure = std::current_exception(); }
  }
  try { executor.join(); }
  catch (...) { if (!cleanupFailure) cleanupFailure = std::current_exception(); }
  if (cleanupFailure) {
    tasksRetired = false;
    keepAlive(task); keepAlive(captures);
    try { std::rethrow_exception(cleanupFailure); }
    catch (const std::exception& cleanup) {
      std::cerr << "task cleanup failed: " << cleanup.what() << '\n';
    }
    catch (...) { std::cerr << "unknown task cleanup failure\n"; }
    if (!primary) std::rethrow_exception(cleanupFailure);
  }
  if (primary) std::rethrow_exception(primary);
}
struct SerialExecutor { void join() {} };
template<class Task, class Body>
void consumePages(Task& task, Body body) {
  SerialExecutor executor;
  auto output = std::make_shared<facebook::velox::RowVectorPtr>();
  withTaskRetirement(task, executor, [&] { output->reset(); }, [&] {
    while ((*output = task->next())) {
      body(*output);
      output->reset();
    }
  }, output);
}
template<class Task, class Body>
void consumeRows(Task& task, Body body) {
  consumePages(task, [&](const facebook::velox::RowVectorPtr& output) {
    for (facebook::velox::vector_size_t row = 0; row < output->size(); ++row) body(output, row);
  });
}
} // namespace cugeo::geometry::velox::test
