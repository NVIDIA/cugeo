// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_executor_support.hpp"

#include "context_core.hpp"
#include "device_memory_pool.hpp"
#include "native_context_state.hpp"
#include "support/profile_events.hpp"
#include "support/refused_pool_growth.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace {

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;
constexpr char kIntegrated[] = "CUGEO_GEOMETRY_CUDF_TEST_DEVICE_INTEGRATED";

using cugeo::geometry::cudf::detail::idle_release_counts;
using cugeo::geometry::cudf::detail::IdleReleaseHold;
using cugeo::geometry::cudf::detail::set_idle_release_interval;
using namespace std::chrono_literals;

// Waits up to `limit` for `done`.
template <typename Done>
bool within(std::chrono::milliseconds limit, Done&& done) {
  auto const end = std::chrono::steady_clock::now() + limit;
  while (!done()) {
    if (std::chrono::steady_clock::now() >= end) return false;
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

struct Pool final {
  std::uint64_t reserved{};
  std::uint64_t used{};
  [[nodiscard]] std::uint64_t free() const { return reserved > used ? reserved - used : 0; }
};

Pool pool_now() {
  auto const* pool = cugeo::geometry::cudf::detail::existing_device_pool(0);
  CHECK(pool != nullptr, "device 0's process pool exists");
  Pool value;
  CHECK(cuMemPoolGetAttribute(pool->handle(), CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                              &value.reserved) == CUDA_SUCCESS,
        "read the pool's reserved bytes");
  CHECK(cuMemPoolGetAttribute(pool->handle(), CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &value.used) ==
            CUDA_SUCCESS,
        "read the pool's used bytes");
  return value;
}

std::uint64_t reserve_get() {
  std::uint64_t reserve{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_device_reserve_get(0, &reserve, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "reserve get %s",
        diag.message);
  return reserve;
}

std::uint64_t release_reserve() {
  std::uint64_t released{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_device_reserve_release(0, &released, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "reserve release %s", diag.message);
  return released;
}

void set_policy(cugeo_geometry_cudf_device_reserve_policy policy) {
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_device_reserve_policy_set(policy, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "policy %s",
        diag.message);
}

struct Grown final {
  cugeo_geometry_cudf_status status{};
  cugeo_geometry_cudf_device_reservation record{};
  std::vector<std::string> events;
};

Grown grow(cugeo_geometry_cudf_context* context, std::uint64_t bytes) {
  Grown grown;
  grown.record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_reservation);
  auto const log = std::filesystem::temp_directory_path() /
                   ("live_device_reserve_" + std::to_string(::getpid()) + ".log");
  grown.events = cugeo::geometry::cudf::test::profile_events(log, "device_reserve", [&] {
    auto diag = diagnostic();
    grown.status = cugeo_geometry_cudf_device_reserve_grow(context, bytes, &grown.record, &diag);
    if (grown.status != CUGEO_GEOMETRY_CUDF_SUCCESS) std::fprintf(stderr, "grow: %s\n", diag.message);
  });
  std::filesystem::remove(log);
  return grown;
}

cugeo_geometry_cudf_device_memory_info device_memory(cugeo_geometry_cudf_context* context) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_context_get_device_memory(context, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "device memory %s", diag.message);
  return info;
}

bool has_outcome(std::string const& event, char const* outcome) {
  return event.find(std::string{"\"outcome\":\""} + outcome + "\"") != std::string::npos;
}

// The device_reserve profile record and cugeo_geometry_cudf_context_get_device_memory
// report the call's request, target and outcome (api.h).
void reported(cugeo_geometry_cudf_context* context, Grown const& grown, char const* outcome) {
  using cugeo::geometry::cudf::test::profile_field;
  CHECK(grown.events.size() == 1, "one device_reserve record, got %zu", grown.events.size());
  auto const& event = grown.events.front();
  CHECK(profile_field(event, "requested_bytes") == grown.record.requested_bytes &&
            profile_field(event, "target_bytes") == grown.record.target_bytes &&
            profile_field(event, "reserve_before_bytes") == grown.record.reserve_before_bytes &&
            profile_field(event, "reserve_after_bytes") == grown.record.reserve_after_bytes &&
            has_outcome(event, outcome),
        "the profile record is the call's: %s", event.c_str());
  auto const info = device_memory(context);
  CHECK(info.reservation_outcome == grown.record.outcome &&
            info.reservation_requested_bytes == grown.record.requested_bytes &&
            info.reservation_target_bytes == grown.record.target_bytes,
        "the context reports its last reservation");
}

void q1_returns_the_oracle_rows(Executor& executor, Tables const& tables, char const* check) {
  compare_case(check,
               execute(executor, [](auto& b) { sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 5}); },
                       trip_only(tables)),
               find_case("q1_generic"));
}

// Arguments the call refuses change nothing (api.h).
void invalid_arguments_change_nothing(cugeo_geometry_cudf_context* context) {
  auto const before = device_memory(context);
  auto const pool = pool_now();
  auto refuse = [&](cugeo_geometry_cudf_context* target, std::uint64_t bytes, cugeo_geometry_cudf_device_reservation* output,
                    char const* check) {
    cugeo_geometry_cudf_device_reservation sentinel{};
    if (output != nullptr) {
      std::memset(&sentinel, 0xab, sizeof(sentinel));
      sentinel.struct_size = output->struct_size;
      *output = sentinel;
    }
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_device_reserve_grow(target, bytes, output, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
              diag.status == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
          "%s: CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT", check);
    CHECK(output == nullptr || std::memcmp(output, &sentinel, sizeof(sentinel)) == 0,
          "%s: the output is unchanged", check);
  };
  auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_reservation);
  refuse(nullptr, kGiB, &record, "null context");
  refuse(context, kGiB, nullptr, "null output");
  refuse(context, 0, &record, "zero bytes");
  auto wrong_size = record;
  wrong_size.struct_size = sizeof(record) - 8;
  refuse(context, kGiB, &wrong_size, "struct_size");
  auto zero_size = record;
  zero_size.struct_size = 0;
  refuse(context, kGiB, &zero_size, "zero struct_size");
  auto const after = device_memory(context);
  CHECK(after.reservation_outcome == before.reservation_outcome &&
            after.reservation_requested_bytes == before.reservation_requested_bytes &&
            after.reservation_target_bytes == before.reservation_target_bytes,
        "the context's last reservation is unchanged");
  CHECK(pool_now().reserved == pool.reserved, "the pool is unchanged");
}

// A device allocator lending from cudaMalloc.
cugeo_geometry_cudf_status lend(void*, std::uint64_t bytes, std::uint64_t, std::uintptr_t, void** out) {
  return cudaMalloc(out, bytes) == cudaSuccess ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
}
void give_back(void*, void* pointer, std::uint64_t, std::uint64_t, std::uintptr_t) {
  static_cast<void>(cudaFree(pointer));
}

// NOT_APPLICABLE reserves nothing and leaves the pool alone (api.h).
void not_applicable(cugeo_geometry_cudf_context* context, char const* check) {
  auto const pool = pool_now();
  auto const grown = grow(context, kGiB);
  CHECK(grown.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
            grown.record.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NOT_APPLICABLE &&
            grown.record.requested_bytes == kGiB && grown.record.target_bytes == 0 &&
            grown.record.cuda_status == 0,
        "%s: NOT_APPLICABLE with target 0", check);
  CHECK(pool_now().reserved == pool.reserved, "%s: the pool is unchanged", check);
  reported(context, grown, "not_applicable");
}

void reserves_nothing_where_it_does_not_apply(bool discrete) {
  auto allocator = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
  allocator.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
  allocator.allocate = lend;
  allocator.deallocate = give_back;
  {
    ContextResources resources;
    resources.device_allocator = &allocator;
    Context context{resources};
    not_applicable(context.value, "device_allocator");
  }
  if (!discrete) {
    std::puts("device 0 is integrated: native_lifecycle_test's discrete fake device checks the "
              "discrete case");
    return;
  }
  CHECK(unsetenv(kIntegrated) == 0, "unset %s", kIntegrated);
  {
    Context context;
    not_applicable(context.value, "discrete");
  }
  CHECK(setenv(kIntegrated, "1", 1) == 0, "set %s", kIntegrated);
}

// A request above the limit in force reserves the limit, and so does the
// largest request (cugeo-geometry-query's --device-reserve limit).
void reserves_the_limit(cugeo_geometry_cudf_context* context, std::uint64_t above, char const* check) {
  auto const limit = device_memory(context).limit_bytes;
  CHECK(limit != 0 && limit < above, "%s: the limit %llu is under %llu", check,
        static_cast<unsigned long long>(limit), static_cast<unsigned long long>(above));
  for (auto const requested : {above, UINT64_MAX}) {
    release_reserve();
    auto const grown = grow(context, requested);
    CHECK(grown.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
              grown.record.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED &&
              grown.record.requested_bytes == requested && grown.record.target_bytes == limit,
          "%s: a request of %llu bytes reserves the limit in force, %llu", check,
          static_cast<unsigned long long>(requested), static_cast<unsigned long long>(limit));
    CHECK(pool_now().free() >= limit, "%s: the pool holds the limit free", check);
    reported(context, grown, "reserved");
  }
  release_reserve();
}

void caps_at_the_limit_in_force() {
  {
    ContextResources resources;
    resources.device_memory_limit_bytes = 2 * kGiB;
    Context context{resources};
    auto const limit = device_memory(context.value).limit_bytes;
    CHECK(limit != 0 && limit <= 2 * kGiB, "a 2 GiB descriptor limit: the limit %llu",
          static_cast<unsigned long long>(limit));
    reserves_the_limit(context.value, 4 * kGiB, "a 2 GiB descriptor limit");
  }
  // The integrated bound is the allocatable bytes less a host reserve of at
  // least 2 GiB, and at least 1 GiB (contracts/device-memory.md): 3 GiB
  // allocatable bounds a context at 1 GiB.
  constexpr char kFreeBytes[] = "CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES";
  CHECK(setenv(kFreeBytes, "3221225472", 1) == 0, "set %s", kFreeBytes);
  {
    Context context;
    auto const limit = device_memory(context.value).limit_bytes;
    CHECK(limit == kGiB, "the integrated bound alone: the limit %llu is 1 GiB",
          static_cast<unsigned long long>(limit));
    reserves_the_limit(context.value, 2 * kGiB, "the integrated bound alone");
  }
  CHECK(unsetenv(kFreeBytes) == 0, "unset %s", kFreeBytes);
}

// 4 GiB reserved, then returned by the idle release after the next
// execution under the release policy, down to the reserve before it, and
// kept under the retain policy.
// Returns false, having checked nothing, when the context's limit is under
// 4 GiB.
bool reserves_ahead_and_follows_the_policy() {
  Context context;
  auto const limit = device_memory(context.value).limit_bytes;
  if (limit < 4 * kGiB) {
    std::printf("SKIP reserves_ahead_and_follows_the_policy: device 0 bounds an integrated "
                "context at %llu bytes, under 4 GiB\n",
                static_cast<unsigned long long>(limit));
    return false;
  }
  auto tables = import_tables(context);
  Executor executor{context};
  for (auto const policy : {CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE, CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN}) {
    set_policy(policy);
    release_reserve();
    auto const baseline = reserve_get();
    auto const grown = grow(context.value, 4 * kGiB);
    CHECK(grown.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
              grown.record.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED &&
              grown.record.requested_bytes == 4 * kGiB && grown.record.target_bytes == 4 * kGiB &&
              grown.record.cuda_status == 0,
          "4 GiB is RESERVED");
    auto const pool = pool_now();
    CHECK(pool.free() >= 4 * kGiB, "the pool holds 4 GiB free");
    CHECK(grown.record.reserve_before_bytes == baseline &&
              grown.record.reserve_after_bytes == pool.free() &&
              grown.record.reserve_after_bytes == reserve_get(),
          "the record reads the reserve as cugeo_geometry_cudf_device_reserve_get does");
    reported(context.value, grown, "reserved");
    auto const releases = idle_release_counts().releases;
    q1_returns_the_oracle_rows(executor, tables, "q1 after a reservation");
    CHECK(within(60s, [&] { return idle_release_counts().releases > releases; }),
          "the execution's end armed an idle release that ran");
    auto const after = reserve_get();
    if (policy == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE) {
      // The baseline is what the pool keeps around the tables' live
      // allocations when it is trimmed to nothing.
      CHECK(after <= baseline,
            "the idle release returned the reservation (reserve %llu after, %llu before it)",
            static_cast<unsigned long long>(after), static_cast<unsigned long long>(baseline));
    } else {
      CHECK(after >= 4 * kGiB, "the retain policy keeps the reservation");
    }
    std::printf("policy %s: reserve %llu before the reservation, %llu after the execution\n",
                policy == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE ? "release" : "retain",
                static_cast<unsigned long long>(baseline), static_cast<unsigned long long>(after));
  }
  set_policy(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE);
  release_reserve();
  release_tables(tables);
  return true;
}

int run_reserved(bool discrete) {
  {
    Context context;
    invalid_arguments_change_nothing(context.value);
    auto const grown = grow(context.value, kGiB);
    CHECK(grown.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "a reservation");
    invalid_arguments_change_nothing(context.value);
  }
  reserves_nothing_where_it_does_not_apply(discrete);
  caps_at_the_limit_in_force();
  // Last, so a skip reports every other check as run.
  auto const reserved = reserves_ahead_and_follows_the_policy();
  std::printf("device reservation: %d checks PASS\n", g_checks);
  return reserved ? 0 : 77;
}

// Makes device 0's process pool with `ops`: the process's pool is made once,
// by its first caller, with that caller's ops, and every context after it
// uses it.
void make_the_process_pool(cugeo::geometry::cudf::detail::DevicePoolOps const& ops) {
  CUdevice device{};
  CUcontext primary{};
  cuda_check(cuDeviceGet(&device, 0));
  cuda_check(cuDevicePrimaryCtxRetain(&primary, device));
  cuda_check(cuCtxPushCurrent(primary));
  CHECK(cugeo::geometry::cudf::detail::existing_device_pool(0) == nullptr, "no pool before the test's");
  CHECK(cugeo::geometry::cudf::detail::device_pool(0, ops) != nullptr, "the test's pool");
  CUcontext popped{};
  cuda_check(cuCtxPopCurrent(&popped));
  cuda_check(cuDevicePrimaryCtxRelease(device));
}

int run_refused() {
  static cugeo::geometry::cudf::detail::DevicePoolOps const refusing = [] {
    auto ops = cugeo::geometry::cudf::detail::real_device_pool_ops();
    ops.grow = cugeo::geometry::cudf::test::refused_after_growing;
    return ops;
  }();
  make_the_process_pool(refusing);
  {
    Context context;
    auto tables = import_tables(context);
    Executor executor{context};
    q1_returns_the_oracle_rows(executor, tables, "q1 before a refused reservation");
    {
      // q1's end armed an idle release, which synchronizes the stream
      // and so can return blocks the explicit release leaves; held off, it
      // cannot move the pool between the reading and the check.
      IdleReleaseHold const settled{IdleReleaseHold::Work::reservation};
      release_reserve();
      auto const pool = pool_now();
      auto const grown = grow(context.value, kGiB);
      CHECK(grown.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
                grown.record.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED &&
                grown.record.cuda_status == CUDA_ERROR_OUT_OF_MEMORY &&
                grown.record.target_bytes == kGiB,
            "a refused reservation succeeds with REFUSED and the allocation's CUresult");
      CHECK(pool_now().reserved == pool.reserved &&
                grown.record.reserve_after_bytes == grown.record.reserve_before_bytes,
            "the pool holds what it held before the refused reservation");
      reported(context.value, grown, "refused");
    }
    q1_returns_the_oracle_rows(executor, tables, "q1 after a refused reservation");
    release_tables(tables);
  }
  std::printf("refused device reservation: %d checks PASS\n", g_checks);
  return 0;
}

// Set by the injected growth, so the pool's next usage reading, the growth's
// reading after its allocation, release and synchronization, fails.
bool fail_next_reading = false;

CUresult grow_then_fail_the_reading(CUmemoryPool pool, CUstream stream, std::size_t bytes,
                                    bool* allocated) {
  auto const status =
      cugeo::geometry::cudf::detail::real_device_pool_ops().grow(pool, stream, bytes, allocated);
  fail_next_reading = true;
  return status;
}

CUresult usage_unless_failed(CUmemoryPool pool, std::uint64_t* reserved, std::uint64_t* used) {
  if (std::exchange(fail_next_reading, false)) return CUDA_ERROR_UNKNOWN;
  return cugeo::geometry::cudf::detail::real_device_pool_ops().usage(pool, reserved, used);
}

int run_unreadable() {
  static cugeo::geometry::cudf::detail::DevicePoolOps const unreadable = [] {
    auto ops = cugeo::geometry::cudf::detail::real_device_pool_ops();
    ops.grow = grow_then_fail_the_reading;
    ops.usage = usage_unless_failed;
    return ops;
  }();
  make_the_process_pool(unreadable);
  {
    Context context;
    auto tables = import_tables(context);
    Executor executor{context};
    release_reserve();
    auto const before = reserve_get();
    auto const grown = grow(context.value, kGiB);
    CHECK(grown.status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "a failed reading fails the call, status %d",
          static_cast<int>(grown.status));
    CHECK(grown.record.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_REFUSED &&
              grown.record.cuda_status == CUDA_ERROR_UNKNOWN &&
              grown.record.requested_bytes == kGiB && grown.record.target_bytes == kGiB &&
              grown.record.reserve_before_bytes == before &&
              grown.record.reserve_after_bytes == 0,
          "the record is filled as far as it was read, REFUSED with the reading's CUresult");
    CHECK(pool_now().free() >= kGiB, "the served growth stays in the pool");
    reported(context.value, grown, "refused");
    q1_returns_the_oracle_rows(executor, tables, "q1 after a failed reading");
    release_tables(tables);
  }
  release_reserve();
  std::printf("unreadable device reservation: %d checks PASS\n", g_checks);
  return 0;
}

// Allocates `bytes` from the process pool on the context's execution stream
// and frees them on it, without synchronizing it.
void free_on_the_context_stream(cugeo_geometry_cudf_context* context, std::uint64_t bytes) {
  auto const stream =
      static_cast<cugeo::geometry::cudf::detail::NativeContextState const*>(context->native_state())
          ->execution_stream();
  auto const* pool = cugeo::geometry::cudf::detail::existing_device_pool(0);
  CHECK(pool != nullptr, "device 0's process pool exists");
  CUdevice device{};
  CUcontext primary{};
  cuda_check(cuDeviceGet(&device, 0));
  cuda_check(cuDevicePrimaryCtxRetain(&primary, device));
  cuda_check(cuCtxPushCurrent(primary));
  CUdeviceptr allocation{};
  CHECK(cuMemAllocFromPoolAsync(&allocation, bytes, pool->handle(), stream) == CUDA_SUCCESS,
        "allocate %llu bytes from the pool", static_cast<unsigned long long>(bytes));
  CHECK(cuMemFreeAsync(allocation, stream) == CUDA_SUCCESS, "free them on the stream");
  CUcontext popped{};
  cuda_check(cuCtxPopCurrent(&popped));
  cuda_check(cuDevicePrimaryCtxRelease(device));
}

// Once an idle release has run after `releases`, within a minute, an
// explicit release finds nothing left to return: the idle release returned
// all the reserve the driver can return. What stays is the free part of the
// pool's blocks that hold live allocations, which no trim returns.
bool reserve_returned(std::uint64_t releases) {
  return within(60s, [&] { return idle_release_counts().releases > releases; }) &&
         release_reserve() == 0;
}

int run_idle() {
  set_policy(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE);
  {
    Context context;
    auto tables = import_tables(context);
    Executor executor{context};
    // q1 alone fits the free part of the pool block that holds the tables,
    // which no trim returns; a reservation ahead of it leaves a reserve of
    // whole blocks for the execution's end to arm the release of.
    auto const reserve_ahead = [&] {
      auto const grown = grow(context.value, kGiB / 4);
      CHECK(grown.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
                grown.record.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED,
            "a 256 MiB reservation");
    };

    // Within the interval the next execution finds the reserve.
    set_idle_release_interval(10min);
    reserve_ahead();
    q1_returns_the_oracle_rows(executor, tables, "q1 that leaves a reserve");
    auto const held = pool_now();
    CHECK(held.free() >= kGiB / 4, "the execution left a reserve");
    auto releases = idle_release_counts().releases;
    CHECK(reserve_get() == held.free(), "the reserve is unreleased when the next execution starts");
    q1_returns_the_oracle_rows(executor, tables, "q1 within the interval");
    auto const next = pool_now();
    CHECK(idle_release_counts().releases == releases, "no idle release ran");
    CHECK(next.reserved <= held.reserved, "the second execution grew the pool by %lld bytes",
          static_cast<long long>(next.reserved - held.reserved));
    std::printf("back to back: reserved %llu before the second execution, %llu after it\n",
                static_cast<unsigned long long>(held.reserved),
                static_cast<unsigned long long>(next.reserved));

    // Idle for the interval: the whole reserve goes back, the tables stay.
    set_idle_release_interval(100ms);
    q1_returns_the_oracle_rows(executor, tables, "q1 before the process idles");
    CHECK(reserve_returned(releases), "an idle process returns its whole reserve");
    auto const floor = reserve_get();
    CHECK(floor + kGiB / 8 <= held.free(),
          "the idle release returned the reservation (reserve %llu, %llu held)",
          static_cast<unsigned long long>(floor), static_cast<unsigned long long>(held.free()));
    CHECK(pool_now().used == held.used, "the tables' live allocations survive the idle release");
    reserve_ahead();
    releases = idle_release_counts().releases;
    q1_returns_the_oracle_rows(executor, tables, "q1 after the idle release");
    CHECK(reserve_returned(releases), "the next idle release returns the reserve again");
    CHECK(reserve_get() == floor, "to the same floor");

    // The retain policy keeps it through an idle release. A hold alive
    // from before the execution until the reading keeps the release from
    // running first: the execution's end leaves it pending, and the hold's
    // end arms it.
    set_policy(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN);
    reserve_ahead();
    releases = idle_release_counts().releases;
    auto const retained = [&] {
      IdleReleaseHold const until_read{IdleReleaseHold::Work::reservation};
      q1_returns_the_oracle_rows(executor, tables, "q1 under the retain policy");
      return reserve_get();
    }();
    CHECK(retained >= kGiB / 4, "the execution left a reserve to retain");
    CHECK(within(60s, [&] { return idle_release_counts().releases > releases; }),
          "the idle release ran under the retain policy");
    CHECK(reserve_get() == retained, "the retain policy keeps the reserve");
    set_policy(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE);

    // An explicit release returns it at once.
    set_idle_release_interval(10min);
    q1_returns_the_oracle_rows(executor, tables, "q1 before an explicit release");
    CHECK(reserve_get() == retained, "the reserve is held within the interval");
    CHECK(release_reserve() > 0 && reserve_get() == floor && release_reserve() == 0,
          "cugeo_geometry_cudf_device_reserve_release returns the reserve before it returns");

    // The idle release synchronizes the context's stream before it trims,
    // so memory freed on it after an execution's end, which the host has
    // not observed, returns too. As above, a hold keeps the release from
    // running before the free and the reading.
    set_idle_release_interval(2s);
    auto const freed = [&] {
      IdleReleaseHold const until_read{IdleReleaseHold::Work::reservation};
      q1_returns_the_oracle_rows(executor, tables, "q1 whose end makes the release pending");
      releases = idle_release_counts().releases;
      free_on_the_context_stream(context.value, kGiB / 2);
      return pool_now();
    }();
    CHECK(freed.free() >= kGiB / 2, "the stream-ordered free left a reserve");
    CHECK(within(60s, [&] { return idle_release_counts().releases > releases; }),
          "the idle release ran");
    CHECK(pool_now().reserved + kGiB / 4 <= freed.reserved,
          "the idle release returned memory freed on the context's stream after the execution "
          "(reserved %llu, %llu before)",
          static_cast<unsigned long long>(pool_now().reserved),
          static_cast<unsigned long long>(freed.reserved));
    set_idle_release_interval(10min);

    // So does the context's destruction, below, with the tables released.
    reserve_ahead();
    q1_returns_the_oracle_rows(executor, tables, "q1 before the context's destruction");
    CHECK(reserve_get() >= kGiB / 4, "the reserve is held within the interval");
    release_tables(tables);
  }
  CHECK(reserve_get() == 0, "a context's destruction returns the reserve before it returns");
  set_idle_release_interval(cugeo::geometry::cudf::detail::kIdleReleaseInterval);
  std::printf("idle device reserve release: %d checks PASS\n", g_checks);
  return 0;
}

// The two contexts' coordination with the injected trim. While `watching`,
// every trim is an idle release's (nothing else trims during the threads'
// executions), so a hold alive in one is an overlap.
std::atomic<bool> watching{false};
std::atomic<std::uint64_t> overlaps{0};
std::atomic<std::uint64_t> idle_trims{0};
// Set by a round: the next trim holds its release in flight, reading the
// holds alive throughout, until the round opens `release_gate`.
std::atomic<bool> hold_next_trim{false};
std::atomic<bool> trim_in_flight{false};
std::atomic<bool> release_gate{false};

// The readings step sets -1: the next trim then waits for a reading before
// it trims (phase 1, read at 2) and for another after it (phase 3, read at 4).
std::atomic<int> reading_phase{0};

bool reach(int phase) {
  return within(60s, [&] { return reading_phase.load() >= phase; });
}

CUresult trim_watched(CUmemoryPool pool, std::size_t keep_bytes) {
  if (int armed = -1; reading_phase.compare_exchange_strong(armed, 1)) {
    static_cast<void>(reach(2));
    auto const status = cugeo::geometry::cudf::detail::real_device_pool_ops().trim_to(pool, keep_bytes);
    reading_phase = 3;
    static_cast<void>(reach(4));
    return status;
  }
  if (watching) {
    ++idle_trims;
    bool overlapped = idle_release_counts().holds != 0;
    if (hold_next_trim.exchange(false)) {
      trim_in_flight = true;
      static_cast<void>(within(60s, [&] {
        overlapped = overlapped || idle_release_counts().holds != 0;
        return release_gate.load();
      }));
      overlapped = overlapped || idle_release_counts().holds != 0;
      release_gate = false;
      trim_in_flight = false;
    }
    if (overlapped) ++overlaps;
  }
  return cugeo::geometry::cudf::detail::real_device_pool_ops().trim_to(pool, keep_bytes);
}

struct Side final {
  Context context;
  Tables tables{import_tables(context)};
  Executor executor{context};
  ~Side() { release_tables(tables); }
};

struct Reading final {
  std::uint64_t free{};
  std::uint64_t reserve{};
  std::uint64_t available{};
};

Reading read_budgets(cugeo_geometry_cudf_context* context) {
  Reading value;
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_device_free_get(0, &value.free, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "free get %s",
        diag.message);
  value.reserve = reserve_get();
  value.available = device_memory(context).available_bytes;
  return value;
}

// Budget readings taken on another thread while an idle release runs, before
// and after its trim: each succeeds without waiting for the release; the
// device's free bytes plus the reserve, what a budget sizes from, stay as
// they were while the release moves 1 GiB from one to the other; and the
// context's available bytes do not grow by the bytes released. The 256 MiB
// tolerance covers other processes on the device meanwhile.
void readings_while_a_release_runs(Side& side) {
  constexpr std::uint64_t kTolerance = std::uint64_t{256} << 20;
  set_idle_release_interval(0ms);
  release_reserve();
  auto const grown = grow(side.context.value, kGiB);
  CHECK(grown.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
            grown.record.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_RESERVED,
        "a 1 GiB reservation");
  reading_phase = -1;
  q1_returns_the_oracle_rows(side.executor, side.tables, "q1 whose end arms the release");
  CHECK(reach(1), "the release reached its trim");
  auto const before = read_budgets(side.context.value);
  reading_phase = 2;
  CHECK(reach(3), "the release trimmed");
  auto const during = read_budgets(side.context.value);
  reading_phase = 4;
  CHECK(before.reserve >= kGiB && during.reserve + kGiB / 2 <= before.reserve,
        "the release moved the reserve (%llu before its trim, %llu after)",
        static_cast<unsigned long long>(before.reserve),
        static_cast<unsigned long long>(during.reserve));
  auto const held = before.free + before.reserve;
  auto const now = during.free + during.reserve;
  CHECK((now > held ? now - held : held - now) <= kTolerance,
        "free plus reserve is %llu while the release runs, %llu before it",
        static_cast<unsigned long long>(now), static_cast<unsigned long long>(held));
  CHECK(during.available <= before.available + kTolerance,
        "the available bytes do not grow by the release (%llu before, %llu during)",
        static_cast<unsigned long long>(before.available),
        static_cast<unsigned long long>(during.available));
  CHECK(within(60s, [] { return idle_release_counts().holds == 0; }), "every hold ended");
  std::printf("readings while a release runs: free %llu + reserve %llu before its trim, "
              "%llu + %llu during it; available %llu, %llu\n",
              static_cast<unsigned long long>(before.free),
              static_cast<unsigned long long>(before.reserve),
              static_cast<unsigned long long>(during.free),
              static_cast<unsigned long long>(during.reserve),
              static_cast<unsigned long long>(before.available),
              static_cast<unsigned long long>(during.available));
}

// An execution on a context with an application allocator allocates from no
// process pool: it runs while the pool context's idle release is in flight
// without waiting for it, and its end arms no release.
void application_allocator_executions_leave_the_release_alone(Side& pooled) {
  auto allocator = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
  allocator.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
  allocator.allocate = lend;
  allocator.deallocate = give_back;
  ContextResources resources;
  resources.device_allocator = &allocator;
  Context context{resources};
  auto tables = import_tables(context);
  {
    Executor executor{context};
    set_idle_release_interval(0ms);
    hold_next_trim = true;
    q1_returns_the_oracle_rows(pooled.executor, pooled.tables, "q1 whose end arms the release");
    CHECK(within(60s, [] { return trim_in_flight.load(); }), "a release in flight");
    auto const before = idle_release_counts();
    q1_returns_the_oracle_rows(executor, tables, "q1 on an application allocator");
    auto const during = idle_release_counts();
    bool const in_flight = trim_in_flight;
    release_gate = true;
    CHECK(in_flight && during.waited == before.waited && during.releases == before.releases,
          "the application allocator's q1 ran while the release was in flight, without waiting "
          "for it");
    CHECK(within(60s, [&] { return idle_release_counts().releases > before.releases; }),
          "the release ended");
    auto const ended = idle_release_counts().releases;
    q1_returns_the_oracle_rows(executor, tables, "q1 on an application allocator alone");
    // Far longer than the 0 ms interval.
    std::this_thread::sleep_for(500ms);
    CHECK(idle_release_counts().releases == ended,
          "the application allocator's execution armed no release");
  }
  release_tables(tables);
}

int run_two_contexts() {
  static cugeo::geometry::cudf::detail::DevicePoolOps const watched = [] {
    auto ops = cugeo::geometry::cudf::detail::real_device_pool_ops();
    ops.trim_to = trim_watched;
    return ops;
  }();
  make_the_process_pool(watched);
  set_policy(CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE);
  {
    Side first;
    Side second;
    readings_while_a_release_runs(first);
    std::mutex comparing;
    auto q1 = [&](Side& side, char const* check) {
      auto run = execute(side.executor,
                         [](auto& b) { sb::build_q1_generic(b, {"POINT (5 5)", 3.0, 5}); },
                         trip_only(side.tables));
      std::lock_guard lock{comparing};
      compare_case(check, run, find_case("q1_generic"));
    };
    set_idle_release_interval(0ms);
    watching = true;
    constexpr int kRounds = 6;
    // A hold waits for the readings' release, which may still be in flight,
    // so the counts are read after it ends.
    auto const settled = [] {
      IdleReleaseHold const hold{IdleReleaseHold::Work::reservation};
      return idle_release_counts();
    }();
    auto const waited = settled.waited;
    auto const releases = settled.releases;
    for (int round = 0; round < kRounds; ++round) {
      auto& ending = round % 2 == 0 ? first : second;
      auto& starting = round % 2 == 0 ? second : first;
      hold_next_trim = true;
      q1(ending, "q1 whose end arms the release");
      CHECK(within(60s, [] { return trim_in_flight.load(); }), "round %d: a release in flight",
            round);
      auto const waited_before = idle_release_counts().waited;
      std::atomic<bool> start_ended{false};
      std::thread start{[&] {
        q1(starting, "q1 started while the release is in flight");
        start_ended = true;
      }};
      CHECK(within(60s, [&] { return idle_release_counts().waited > waited_before; }),
            "round %d: the start found the release in flight", round);
      // Far longer than q1 takes once it enters.
      std::this_thread::sleep_for(500ms);
      bool const ended_in_flight = start_ended;
      release_gate = true;
      start.join();
      CHECK(!ended_in_flight, "round %d: the start ran while the release was in flight", round);
      // Each end arms one release; the next round starts once the second ran.
      auto const ran = releases + 2 * static_cast<std::uint64_t>(round + 1);
      CHECK(within(60s, [&] { return idle_release_counts().releases >= ran; }),
            "round %d: both ends' releases ran", round);
    }
    CHECK(idle_release_counts().waited >= waited + kRounds,
          "each round's start waited for the release in flight");
    application_allocator_executions_leave_the_release_alone(first);

    set_idle_release_interval(1ms);
    auto free_running = [&](Side& side) {
      for (int i = 0; i < 20; ++i) q1(side, "q1 beside the other context");
    };
    std::thread a{free_running, std::ref(first)};
    std::thread b{free_running, std::ref(second)};
    a.join();
    b.join();
    CHECK(within(60s, [] { return idle_release_counts().holds == 0; }), "every hold ended");
    watching = false;
  }
  CHECK(overlaps == 0, "%llu idle releases ran while an execution was alive",
        static_cast<unsigned long long>(overlaps.load()));
  CHECK(idle_trims > 0, "idle releases ran");
  set_idle_release_interval(cugeo::geometry::cudf::detail::kIdleReleaseInterval);
  std::printf("two contexts: %llu idle releases, %d checks PASS\n",
              static_cast<unsigned long long>(idle_trims.load()), g_checks);
  return 0;
}

// The exit children. The second's trim prints when its release, in flight
// at exit, finishes.
std::atomic<bool> exit_trim_started{false};
std::thread::id g_main_thread;

// Slow for the first trim off the main thread: the idle release's, not the
// context destruction's.
CUresult slow_first_trim(CUmemoryPool pool, std::size_t keep_bytes) {
  static std::atomic<bool> first{true};
  if (std::this_thread::get_id() != g_main_thread && first.exchange(false)) {
    exit_trim_started = true;
    std::this_thread::sleep_for(1s);
    std::puts("the release in flight finished");
    std::fflush(stdout);
  }
  return cugeo::geometry::cudf::detail::real_device_pool_ops().trim_to(pool, keep_bytes);
}

void setup_device();

[[noreturn]] void exit_child(bool in_flight) {
  g_main_thread = std::this_thread::get_id();
  setup_device();
  static cugeo::geometry::cudf::detail::DevicePoolOps const slow = [] {
    auto ops = cugeo::geometry::cudf::detail::real_device_pool_ops();
    ops.trim_to = slow_first_trim;
    return ops;
  }();
  if (in_flight) make_the_process_pool(slow);
  set_idle_release_interval(in_flight ? 0ms : 10min);
  // Alive at exit: destroying the context would wait for the release in
  // flight.
  static Context context;
  auto tables = import_tables(context);
  {
    Executor executor{context};
    q1_returns_the_oracle_rows(executor, tables, "q1 before the exit");
  }
  if (in_flight) CHECK(within(60s, [] { return exit_trim_started.load(); }), "a release in flight");
  std::puts("exiting");
  std::fflush(stdout);
  std::exit(0);
}

// Runs one exit child, this binary run again with "exit_armed" or
// "exit_in_flight": a forked process may not use the library, so the child
// is a new image.
void exits_promptly(bool in_flight) {
  int pipe_ends[2];
  CHECK(::pipe(pipe_ends) == 0, "pipe");
  auto const child = ::fork();
  CHECK(child >= 0, "fork");
  if (child == 0) {
    ::close(pipe_ends[0]);
    if (::dup2(pipe_ends[1], STDOUT_FILENO) < 0) ::_exit(126);
    char const* mode = in_flight ? "exit_in_flight" : "exit_armed";
    ::execl("/proc/self/exe", "/proc/self/exe", mode, static_cast<char*>(nullptr));
    ::_exit(127);
  }
  ::close(pipe_ends[1]);
  auto const started = std::chrono::steady_clock::now();
  int status{};
  pid_t done{};
  while ((done = ::waitpid(child, &status, WNOHANG)) == 0 &&
         std::chrono::steady_clock::now() - started < 300s) {
    std::this_thread::sleep_for(10ms);
  }
  if (done == 0) {
    ::kill(child, SIGKILL);
    ::waitpid(child, &status, 0);
  }
  std::string output;
  char buffer[256];
  for (ssize_t n{}; (n = ::read(pipe_ends[0], buffer, sizeof(buffer))) > 0;) output.append(buffer, n);
  ::close(pipe_ends[0]);
  auto const seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  char const* name = in_flight ? "a release in flight" : "a release armed";
  CHECK(done == child, "exit with %s: no exit within 300 s", name);
  CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0, "exit with %s: status %d, output %s", name,
        status, output.c_str());
  auto const exiting = output.find("exiting");
  CHECK(exiting != std::string::npos, "exit with %s: the child ran q1: %s", name, output.c_str());
  if (in_flight) {
    CHECK(output.find("the release in flight finished", exiting) != std::string::npos,
          "the exit waited for the release in flight: %s", output.c_str());
  }
  ++g_checks;
  std::printf("exit with %s: status 0 after %.1f s\n", name, seconds);
}

int run_exit() {
  exits_promptly(false);
  exits_promptly(true);
  std::printf("exit within the interval: %d checks PASS\n", g_checks);
  return 0;
}

}

namespace {

int g_integrated{};

void setup_device() {
  cuda_check(cuInit(0));
  CHECK(cudaDeviceGetAttribute(&g_integrated, cudaDevAttrIntegrated, 0) == cudaSuccess,
        "device 0's integrated attribute");
  CHECK(setenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1", 1) == 0, "enable the profile");
  if (g_integrated == 0) CHECK(setenv(kIntegrated, "1", 1) == 0, "set %s", kIntegrated);
}

}

int main(int argc, char** argv) {
  std::string_view const mode = argc == 2 ? argv[1] : "";
  // Before any CUDA call: the children initialize it.
  if (mode == "exit") return run_exit();
  if (mode == "exit_armed") exit_child(false);
  if (mode == "exit_in_flight") exit_child(true);
  setup_device();
  // The reservation checks shorten the interval; each mode sets its own.
  set_idle_release_interval(100ms);
  if (mode == "refused") return run_refused();
  if (mode == "unreadable") return run_unreadable();
  if (mode == "idle") return run_idle();
  if (mode == "two_contexts") return run_two_contexts();
  CHECK(argc == 1, "usage: live_device_reserve_test [refused|unreadable|idle|two_contexts|exit]");
  return run_reserved(g_integrated == 0);
}
