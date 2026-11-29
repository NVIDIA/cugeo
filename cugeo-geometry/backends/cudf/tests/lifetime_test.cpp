// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "context_core.hpp"
#include "program_fixtures.hpp"
#include "program_records.hpp"
#include "ref_counted.hpp"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory_resource>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

using namespace cugeo::geometry::cudf::detail;

struct TestObject final : RefCounted {
  explicit TestObject(std::pmr::memory_resource* resource) : RefCounted(resource) {}
  std::pmr::memory_resource* resource_for_destroy() const noexcept { return resource(); }

 private:
  void destroy() noexcept override { destroy_object(this); }
};

void context_and_program_destruction_orders() {
  cugeo::geometry::cudf::test::UnitProgramFixture fixture;

  auto* context = create_test_context(fixture.backend, std::pmr::get_default_resource());
  auto preflight = validate_program(*context, fixture.descriptor,
                                    std::pmr::get_default_resource());
  auto* program = copy_program(context, fixture.descriptor, preflight,
                               std::pmr::get_default_resource());
  assert(context->reference_count_for_test() == 2);
  program->release();
  assert(context->reference_count_for_test() == 1);
  context->release();

  context = create_test_context(fixture.backend, std::pmr::get_default_resource());
  preflight = validate_program(*context, fixture.descriptor,
                               std::pmr::get_default_resource());
  program = copy_program(context, fixture.descriptor, preflight,
                         std::pmr::get_default_resource());
  context->release();
  assert(program->info().operation_count == fixture.operations.size());
  program->release();
}

void concurrent_program_references() {
  cugeo::geometry::cudf::test::UnitProgramFixture fixture;
  auto* context = create_test_context(fixture.backend, std::pmr::get_default_resource());
  auto preflight = validate_program(*context, fixture.descriptor,
                                    std::pmr::get_default_resource());
  auto* program = copy_program(context, fixture.descriptor, preflight,
                               std::pmr::get_default_resource());
  context->release();

  program->retain();  // anchor while worker references race
  std::vector<std::thread> workers;
  for (unsigned thread = 0; thread < 8; ++thread) {
    workers.emplace_back([program] {
      for (unsigned iteration = 0; iteration < 10'000; ++iteration) {
        program->retain();
        assert(std::memcmp(program->info().contract_digest, CUGEO_GEOMETRY_CUDF_CONTRACT_DIGEST, 64) == 0);
        program->release();
      }
    });
  }
  for (auto& worker : workers) worker.join();
  assert(program->reference_count_for_test() == 2);
  program->release();
  program->release();
}

void reference_overflow_terminates() {
#if defined(__unix__) || defined(__APPLE__)
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    std::set_terminate([] { std::_Exit(73); });
    auto* object = allocate_object<TestObject>(std::pmr::get_default_resource());
    object->seed_reference_count_for_test(std::numeric_limits<std::uint64_t>::max());
    object->retain();
    std::_Exit(74);
  }
  int status = 0;
  assert(waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 73);
#endif
}

// Keeps its storage after the last release so a second release reads a live
// count of zero instead of freed memory.
struct RetainedStorageObject final : RefCounted {
  explicit RetainedStorageObject(std::pmr::memory_resource* resource)
      : RefCounted(resource) {}

  unsigned destroyed = 0;

 private:
  void destroy() noexcept override { ++destroyed; }
};

void double_release_terminates() {
#if defined(__unix__) || defined(__APPLE__)
  pid_t child = fork();
  assert(child >= 0);
  if (child == 0) {
    std::set_terminate([] { std::_Exit(73); });
    RetainedStorageObject object(std::pmr::get_default_resource());
    object.release();
    if (object.destroyed != 1 || object.reference_count_for_test() != 0) std::_Exit(75);
    object.release();
    std::_Exit(74);
  }
  int status = 0;
  assert(waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 73);
#endif
}

}

int main() {
  context_and_program_destruction_orders();
  concurrent_program_references();
  reference_overflow_terminates();
  double_release_terminates();
}
