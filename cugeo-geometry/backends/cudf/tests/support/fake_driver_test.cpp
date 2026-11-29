// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Self-test of cugeo::geometry::cudf::test::fake (fake_driver.hpp), through the
// `fake::ops` table: each creating call counts its live object and each
// release uncounts it; the fail_at-th fallible call fails and no other does;
// reject_push refuses a push; pop of an empty stack is refused; while
// retiring, the cleanup calls are recorded in order and cleanup_fail fails
// the chosen one; a released spatial child drains child_frees into the
// reserve and a trim keeps the bytes asked for.
#include "fake_driver.hpp"
#include "self_test.hpp"

#include <cstdint>
#include <vector>

namespace cugeo::geometry::cudf::test {
namespace {

using namespace fake;

// Creates one of every object through `ops`, between a push and a pop of the
// primary context over a stack already holding it, so a failed push leaves
// the pop something to pop; the number of calls that failed.
int create_all()
{
  driver.stack.push_back(primary());
  int failed = 0;
  auto const count = [&](bool ok) { failed += ok ? 0 : 1; };
  int devices{};
  CUdevice device{};
  CUcontext context{};
  CUstream created_stream{};
  CUevent event{};
  CUdeviceptr block{};
  cugeo_geometry_cuda_context* spatial{};
  CUcontext identity{};
  std::int32_t ordinal{};
  auto options = cugeo_geometry_cuda_context_options{};
  options.device_ordinal = 0;
  count(ops.init(0) == CUDA_SUCCESS);
  count(ops.device_get_count(&devices) == CUDA_SUCCESS);
  count(ops.device_get(&device, 0) == CUDA_SUCCESS);
  count(ops.primary_retain(&context, kDevice) == CUDA_SUCCESS);
  count(ops.push_current(primary()) == CUDA_SUCCESS);
  count(ops.stream_create(&created_stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS);
  count(ops.event_create(&event, CU_EVENT_DISABLE_TIMING) == CUDA_SUCCESS);
  count(ops.event_record(reinterpret_cast<CUevent>(kFirstEvent), stream()) == CUDA_SUCCESS);
  count(ops.mem_alloc(&block, cugeo::geometry::cudf::detail::kNativeValidationStatusBytes) ==
        CUDA_SUCCESS);
  count(ops.spatial_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &spatial, nullptr) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  count(ops.spatial_identity(spatial, &identity, &ordinal, nullptr) == CUGEO_GEOMETRY_CUDA_SUCCESS);
  count(ops.pop_current(&identity) == CUDA_SUCCESS);
  return failed;
}

constexpr int kFallibleCalls = 12;

void counts_live_objects()
{
  driver = {};
  expect(create_all() == 0, "fail_at 0 fails no call");
  expect(driver.primaries == 1 && driver.streams == 1 && driver.events == 1 &&
             driver.validation_blocks == 1 && driver.spatials == 1,
         "each create counts one live object");
  expect(driver.stack.size() == 1, "a push and a pop leave the stack as it was");
  expect(driver.cleanup_calls.empty(), "a create outside retirement records no cleanup");
  CUcontext current{};
  expect(ops.push_current(primary()) == CUDA_SUCCESS, "push");
  expect(ops.mem_free(kValidation) == CUDA_SUCCESS, "mem_free under the primary context");
  expect(ops.pop_current(&current) == CUDA_SUCCESS && current == primary(), "pop");
  ops.spatial_release(reinterpret_cast<cugeo_geometry_cuda_context*>(kSpatial));
  expect(ops.event_destroy(reinterpret_cast<CUevent>(kFirstEvent)) == CUDA_SUCCESS,
         "event destroy");
  expect(ops.stream_destroy(stream()) == CUDA_SUCCESS, "stream destroy");
  expect(ops.primary_release(kDevice) == CUDA_SUCCESS, "primary release");
  expect(driver.primaries == 0 && driver.streams == 0 && driver.events == 0 &&
             driver.validation_blocks == 0 && driver.spatials == 0,
         "each release uncounts its object");
}

void fails_the_chosen_call()
{
  for (int at = 1; at <= kFallibleCalls; ++at) {
    driver = {};
    driver.fail_at = at;
    expect(create_all() == 1, "fail_at fails exactly one call");
    expect(driver.call == kFallibleCalls, "every fallible call is counted");
  }
  driver = {};
  driver.fail_at = kFallibleCalls + 1;
  expect(create_all() == 0, "fail_at past the last call fails none");
}

void refuses_push_and_empty_pop()
{
  driver = {};
  driver.reject_push = true;
  expect(ops.push_current(primary()) == CUDA_ERROR_INVALID_CONTEXT, "reject_push refuses a push");
  expect(driver.stack.empty(), "a refused push pushes nothing");
  CUcontext current{};
  expect(ops.pop_current(&current) == CUDA_ERROR_INVALID_CONTEXT,
         "a pop of an empty stack is refused");
}

void records_retirement()
{
  driver = {};
  driver.primaries = 1;
  driver.retiring = true;
  CUcontext current{};
  expect(ops.push_current(primary()) == CUDA_SUCCESS, "retiring push");
  expect(ops.event_record(reinterpret_cast<CUevent>(kFirstEvent), stream()) == CUDA_SUCCESS,
         "retiring event record");
  expect(ops.stream_synchronize(stream()) == CUDA_SUCCESS, "retiring sync");
  expect(ops.mem_free(kValidation) == CUDA_SUCCESS, "retiring mem_free");
  expect(ops.pop_current(&current) == CUDA_SUCCESS, "retiring pop");
  expect(ops.primary_release(kDevice) == CUDA_SUCCESS, "retiring primary release");
  expect(driver.cleanup_calls == std::vector<int>{kPushCleanup, kEventRecordCleanup,
                                                  kStreamSyncCleanup, kMemFreeCleanup,
                                                  kPopCleanup, kPrimaryReleaseCleanup},
         "retirement records each cleanup call in order");
  driver = {};
  driver.retiring = true;
  driver.cleanup_fail = kStreamSyncCleanup;
  expect(ops.stream_synchronize(stream()) == CUDA_ERROR_UNKNOWN, "cleanup_fail fails its call");
  expect(ops.push_current(primary()) == CUDA_SUCCESS, "cleanup_fail fails no other call");
  expect(driver.cleanup_calls == std::vector<int>{kStreamSyncCleanup, kPushCleanup},
         "a failed cleanup call is recorded");
}

void accounts_the_pool()
{
  driver = {};
  driver.reserve = 64;
  CUmemoryPool created{};
  expect(ops.device_pool->create(&created, 0) == CUDA_SUCCESS && created == pool() &&
             driver.pools == 1,
         "the pool is created and counted");
  std::uint64_t reserved{};
  std::uint64_t used{};
  expect(ops.device_pool->usage(pool(), &reserved, &used) == CUDA_SUCCESS && reserved == 64 &&
             used == 0,
         "usage reports the reserve");
  driver.spatials = 1;
  driver.child_frees = 10;
  ops.spatial_release(reinterpret_cast<cugeo_geometry_cuda_context*>(kSpatial));
  expect(driver.reserve == 74 && driver.child_frees == 0,
         "a released child drains its frees into the reserve");
  driver.stack.push_back(primary());
  expect(ops.device_pool->trim_to(pool(), 0) == CUDA_SUCCESS && driver.reserve == 0 &&
             driver.trims == 1,
         "a trim keeps the bytes asked for");
}

}

void fake_driver_self_test()
{
  counts_live_objects();
  fails_the_chosen_call();
  refuses_push_and_empty_pop();
  records_retirement();
  accounts_the_pool();
  driver = {};
}

}
