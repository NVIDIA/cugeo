// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "native_ops.hpp"
#include "native_context_state.hpp"
#include "device_memory_pool.hpp"
#include "native_result_state.hpp"
#include "support/fake_driver.hpp"
#include "support/self_test.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <rmm/error.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using cugeo::geometry::cudf::test::fake::ops;
using cugeo::geometry::cudf::test::fake::pool_grow;
using cugeo::geometry::cudf::test::fake::pool_trim;
using cugeo::geometry::cudf::test::fake::pool_usage;
using cugeo::geometry::cudf::test::fake::primary;
auto& fake = cugeo::geometry::cudf::test::fake::driver;

// A driver whose pool holds a 64-byte reserve and whose spatial child takes
// the descriptor's 10-byte spatial budget.
cugeo::geometry::cudf::test::fake::Driver fresh() {
  cugeo::geometry::cudf::test::fake::Driver value;
  value.reserve = 64;
  value.spatial_owned_bytes = 10;
  return value;
}

// A device without stream-ordered pools.
CUresult pool_unsupported(CUmemoryPool*, int) { return CUDA_ERROR_NOT_SUPPORTED; }
cugeo::geometry::cudf::detail::DevicePoolOps const no_pool_ops{pool_unsupported, pool_trim, pool_usage,
                                                     pool_grow};
cugeo::geometry::cudf::detail::NativeOps const no_pool_native_ops = [] {
  auto value = ops;
  value.device_pool = &no_pool_ops;
  return value;
}();

cugeo_geometry_cudf_context_desc descriptor(bool with_input = true) {
  cugeo_geometry_cudf_context_desc result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_desc);
  result.device_ordinal = 0;
  result.maximum_rows = 32;
  result.input_device_bytes = with_input ? 32 : 0;
  result.spatial_device_bytes = 10;
  result.relational_device_bytes = 10;
  result.composite_device_bytes = 80;
  result.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE;
  return result;
}

// The SDK's reading for process_device_free_bytes, each taken under the
// pushed primary context.
cugeo_geometry_cuda_status free_five(cugeo_geometry_cuda_device_free_memory* memory, cugeo_geometry_cuda_diagnostic*) {
  assert(!fake.stack.empty() && fake.stack.back() == primary());
  memory->driver_free_bytes = 5;
  memory->driver_total_bytes = 64;
  memory->allocatable_bytes = 5;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status free_zero(cugeo_geometry_cuda_device_free_memory* memory, cugeo_geometry_cuda_diagnostic*) {
  memory->driver_total_bytes = 64;
  return CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status free_fails(cugeo_geometry_cuda_device_free_memory*, cugeo_geometry_cuda_diagnostic*) { return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR; }
cugeo_geometry_cuda_status free_exhausted(cugeo_geometry_cuda_device_free_memory*, cugeo_geometry_cuda_diagnostic*) { return CUGEO_GEOMETRY_CUDA_CAPACITY; }
// Leaves another context current, so the pop returns it.
cugeo_geometry_cuda_status free_switches(cugeo_geometry_cuda_device_free_memory* memory, cugeo_geometry_cuda_diagnostic* diagnostic) {
  auto const status = free_five(memory, diagnostic);
  fake.stack.push_back(reinterpret_cast<CUcontext>(std::uintptr_t{0x900}));
  return status;
}

// Leaves another context current before popping, so the pop returns it.
CUresult switching_pop(CUcontext* value) {
  fake.stack.push_back(reinterpret_cast<CUcontext>(std::uintptr_t{0x900}));
  return cugeo::geometry::cudf::test::fake::pop(value);
}
cugeo::geometry::cudf::detail::NativeOps const switching_pop_ops = [] {
  auto value = ops;
  value.pop_current = switching_pop;
  return value;
}();

cugeo_geometry_cudf_status reserve_release_status(cugeo::geometry::cudf::detail::NativeOps const& with_ops) {
  try {
    static_cast<void>(cugeo::geometry::cudf::detail::release_process_device_reserve(0, with_ops));
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    return error.status();
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status free_status(cugeo_geometry_cuda_status (*reader)(cugeo_geometry_cuda_device_free_memory*, cugeo_geometry_cuda_diagnostic*)) {
  try {
    static_cast<void>(cugeo::geometry::cudf::detail::process_device_free_bytes(0, ops, reader));
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    return error.status();
  } catch (rmm::out_of_memory const&) {
    return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

void assert_retired() {
  assert(fake.primaries == 0);
  assert(fake.streams == 0);
  assert(fake.events == 0);
  assert(fake.spatials == 0);
  assert(fake.validation_blocks == 0);
  assert(fake.stack.empty());
}

// A lease the retainer must not release: its releases are counted and fail,
// as the SDK keeps a lease live when its release fails.
int sentinel_object;
cugeo_geometry_cuda_device_lease* const sentinel = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&sentinel_object);
int sentinel_releases;
cugeo_geometry_cuda_status counted_release(cugeo_geometry_cuda_device_lease* lease, cugeo_geometry_cuda_diagnostic*) {
  if (lease == sentinel) ++sentinel_releases;
  return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
}

// A context holding a retained lease that retires without pushing its primary
// (`quarantined` false: the push fails) or after its pending work was
// quarantined forgets the lease without releasing it, since nothing proves
// its stream idle, and leaves its closure alive.
void check_retained_lease_abandons(bool quarantined) {
  using namespace cugeo::geometry::cudf::detail;
  fake = fresh();
  reset_native_retirement_telemetry();
  sentinel_releases = 0;
  cugeo::geometry::cudf_interop::lease_retainer retainer(counted_release);
  auto* state = create_native_state_for_test(descriptor(), ops, retainer);
  auto* native = static_cast<NativeContextState*>(state);
  auto const quarantine = native->retained_leases().quarantine();
  auto ticket = std::make_unique<cugeo::geometry::cudf_interop::lease_record<cugeo_geometry_cuda_device_lease>>();
  ticket->value = sentinel;
  quarantine.take(quarantine.state, std::move(ticket));
  assert(native->retained_leases().size() == 1 && retainer.size() == 1);
  if (quarantined) {
    native->quarantine_pending_work();
  } else {
    fake.retiring = true;
    fake.cleanup_fail = 1;
  }
  native->retire();
  assert(native_retirement_telemetry().abandoned == 1);
  assert(sentinel_releases == 0);
  assert(native->retained_leases().size() == 0 && retainer.size() == 0);
  // No CUDA cleanup: a failed push is the only cleanup call.
  assert(quarantined ? fake.cleanup_calls.empty()
                     : (fake.cleanup_calls == std::vector<int>{1}));
  destroy_native_state_for_test(state);
  assert(native_retirement_telemetry().abandoned == 1 && sentinel_releases == 0);
}

std::uint64_t cleared_bytes;
std::uint64_t clear_available() {
  assert(fake.stack.back() == primary());
  cleared_bytes = 8192;
  return cleared_bytes;
}
std::uint64_t clear_throws() {
  static_cast<void>(clear_available());
  throw std::runtime_error("deallocation failed after a partial clear");
}
std::uint64_t clear_exhausted() { throw std::bad_alloc{}; }

void check_io_trim() {
  using namespace cugeo::geometry::cudf::detail;
  auto const caller = reinterpret_cast<CUcontext>(std::uintptr_t{0x901});
  auto run = [&](std::uint64_t (*clear)(), NativeOps const& selected = ops) {
    cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
    auto const status = boundary(&diagnostic, [&] {
      static_cast<void>(trim_process_io_pinned_cache(0, selected, clear));
    });
    assert(diagnostic.status == status);
    return status;
  };
  fake = {};
  fake.stack = {caller};
  assert(trim_process_io_pinned_cache(0, ops, clear_available) == 8192);
  assert(fake.primaries == 0 && fake.stack == std::vector{caller});
  assert(run(clear_throws) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(cleared_bytes != 0 && fake.primaries == 0 && fake.stack == std::vector{caller});
  assert(run(clear_exhausted) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
  assert(fake.primaries == 0 && fake.stack == std::vector{caller});
  auto unavailable = ops;
  unavailable.device_get = [](CUdevice*, int) { return CUDA_ERROR_INVALID_DEVICE; };
  assert(run(clear_available, unavailable) == CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH);
  assert(fake.primaries == 0 && fake.stack == std::vector{caller});
  auto init_failure = ops;
  init_failure.init = [](unsigned int) { return CUDA_ERROR_UNKNOWN; };
  auto device_failure = ops;
  device_failure.device_get = [](CUdevice*, int) { return CUDA_ERROR_UNKNOWN; };
  auto retain_failure = ops;
  retain_failure.primary_retain = [](CUcontext*, CUdevice) { return CUDA_ERROR_UNKNOWN; };
  auto push_failure = ops;
  push_failure.push_current = [](CUcontext) { return CUDA_ERROR_UNKNOWN; };
  for (auto const& setup_failure : {init_failure, device_failure, retain_failure, push_failure}) {
    fake = {};
    fake.stack = {caller};
    cleared_bytes = 0;
    assert(run(clear_available, setup_failure) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(cleared_bytes == 0 && fake.primaries == 0 && fake.stack == std::vector{caller});
  }
  for (auto clear : {clear_available, clear_throws}) {
    fake = {};
    fake.stack = {caller};
    fake.retiring = true;
    fake.cleanup_fail = cugeo::geometry::cudf::test::fake::kPopCleanup;
    assert(run(clear) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(fake.primaries == 0 && fake.stack.back() == primary());
    fake = {};
    fake.stack = {caller};
    fake.retiring = true;
    fake.cleanup_fail = cugeo::geometry::cudf::test::fake::kPrimaryReleaseCleanup;
    assert(run(clear) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    assert(fake.primaries == 0 && fake.stack == std::vector{caller});
    assert(run(clear, switching_pop_ops) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
    assert(fake.primaries == 0 && fake.stack.back() == primary());
  }
  fake = {};
}

// The pool's growth ahead of work (DevicePool::grow; api.h,
// cugeo_geometry_cudf_device_reserve_grow), under the device's primary context (the fake's
// grow and trim assert it is current): the reserve grows to at least the
// bytes asked; a refused allocation trims the pool back to the bytes it held
// before, whatever the refusal had mapped, and reports the allocation's
// CUresult, with a reserve held and an allocation live as well; a failed
// usage reading before the growth stops it, and a failed release, trim back
// or usage reading after the growth is the growth's failure.
void check_pool_growth() {
  using cugeo::geometry::cudf::detail::DevicePool;
  using cugeo::geometry::cudf::detail::PoolGrowth;
  DevicePool const pool{cugeo::geometry::cudf::test::fake::pool(), cugeo::geometry::cudf::test::fake::pool_ops};
  auto const grow = [&](std::uint64_t bytes) {
    fake.stack.push_back(primary());
    auto const growth = pool.grow(cugeo::geometry::cudf::test::fake::stream(), bytes);
    fake.stack.pop_back();
    return growth;
  };
  fake = fresh();
  auto growth = grow(1000);
  assert(growth.allocation == CUDA_SUCCESS && growth.failure == CUDA_SUCCESS);
  assert(growth.reserve_before == 64 && growth.reserve_after == 1000 && fake.reserve == 1000);

  fake = fresh();
  fake.grow_refusal = CUDA_ERROR_OUT_OF_MEMORY;
  fake.grow_partial = 500;
  growth = grow(1000);
  assert(growth.allocation == CUDA_ERROR_OUT_OF_MEMORY && growth.failure == CUDA_SUCCESS);
  assert(growth.reserve_before == 64 && growth.reserve_after == 64 && fake.reserve == 64);

  fake = fresh();
  fake.grow_release_failure = CUDA_ERROR_UNKNOWN;
  growth = grow(1000);
  assert(growth.allocation == CUDA_SUCCESS && growth.failure == CUDA_ERROR_UNKNOWN);

  fake = fresh();
  fake.grow_refusal = CUDA_ERROR_OUT_OF_MEMORY;
  fake.grow_partial = 500;
  fake.trim_failure = CUDA_ERROR_UNKNOWN;
  growth = grow(1000);
  assert(growth.allocation == CUDA_ERROR_OUT_OF_MEMORY && growth.failure == CUDA_ERROR_UNKNOWN);

  // The trim back keeps the pool's reserved bytes, the live allocation's
  // included, not only its free reserve.
  fake = fresh();
  fake.used = 200;
  fake.reserve = 264;
  fake.grow_refusal = CUDA_ERROR_OUT_OF_MEMORY;
  fake.grow_partial = 500;
  growth = grow(1000);
  assert(growth.allocation == CUDA_ERROR_OUT_OF_MEMORY && growth.failure == CUDA_SUCCESS);
  assert(growth.reserve_before == 64 && growth.reserve_after == 64 && fake.reserve == 264);

  fake = fresh();
  fake.usage_failure = CUDA_ERROR_UNKNOWN;
  fake.usage_failure_at = 1;
  growth = grow(1000);
  assert(growth.allocation == CUDA_SUCCESS && growth.failure == CUDA_ERROR_UNKNOWN);
  assert(fake.grows == 0 && growth.reserve_before == 0 && growth.reserve_after == 0);

  // The reading after a served allocation, its release and synchronization.
  fake = fresh();
  fake.usage_failure = CUDA_ERROR_UNKNOWN;
  fake.usage_failure_at = 2;
  growth = grow(1000);
  assert(growth.allocation == CUDA_SUCCESS && growth.failure == CUDA_ERROR_UNKNOWN);
  assert(fake.grows == 1 && growth.reserve_before == 64 && growth.reserve_after == 0 &&
         fake.reserve == 1000);
  fake = {};
}

// A reservation acts only on an integrated device whose context allocates
// from the process pool (api.h, cugeo_geometry_cudf_device_reserve_grow): the fake device
// is discrete, so `state`, with a pool or without one, reserves nothing,
// reports NOT_APPLICABLE with target 0, leaves the pool's reserve alone and
// keeps the record as its last reservation (NONE before any).
void check_reservation_not_applicable(cugeo::geometry::cudf::detail::NativeContextState& state) {
  auto const reserve = fake.reserve;
  assert(state.last_reservation().outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NONE);
  auto record = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_reservation);
  state.reserve_device(std::uint64_t{4} << 30, record);
  assert(record.outcome == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVATION_NOT_APPLICABLE);
  assert(record.requested_bytes == std::uint64_t{4} << 30 && record.target_bytes == 0);
  assert(record.cuda_status == 0 && fake.grows == 0 && fake.reserve == reserve);
  auto const last = state.last_reservation();
  assert(last.outcome == record.outcome && last.requested_bytes == record.requested_bytes);
}

}

int main() {
  cugeo::geometry::cudf::test::fake_driver_self_test();
  using namespace cugeo::geometry::cudf::detail;
  check_io_trim();
  check_pool_growth();
  // Without stream-ordered pools a context still creates: it allocates
  // without a pool and admits no pool's memory.
  fake = fresh();
  {
    auto* plain = static_cast<NativeContextState*>(
        create_native_state_for_test(descriptor(), no_pool_native_ops));
    assert(plain->admission_pool() == nullptr && plain->device_memory().pool() == nullptr);
    assert(fake.pools == 0);
    check_reservation_not_applicable(*plain);
    destroy_native_state_for_test(plain);
    assert_retired();
    assert(fake.trims == 0);
  }
  fake = fresh();
  reset_native_retirement_telemetry();
  auto* state = create_native_state_for_test(descriptor(), ops);
  assert(fake.primaries == 1 && fake.streams == 1 && fake.events == 2 &&
         fake.spatials == 1 && fake.pools == 1 && fake.validation_blocks == 1);
  assert(fake.stack.empty());
  auto* native = static_cast<NativeContextState*>(state);
  assert(native->device_ordinal() == 0 && native->cuda_context() == primary());
  assert(native->execution_stream() == reinterpret_cast<CUstream>(std::uintptr_t{0x200}));
  assert(native->spatial_context() ==
         reinterpret_cast<cugeo_geometry_cuda_context*>(std::uintptr_t{0x400}));
  {
    auto scope = native->primary_scope();
    assert(fake.stack.back() == primary());
    scope.finish();
  }
  {
    auto validation = native->acquire_validation_status();
    assert(validation.address() == CUdeviceptr{0x600});
    assert(validation.size_bytes() == kNativeValidationStatusBytes);
  }
  check_reservation_not_applicable(*native);
  auto memory = native->memory().telemetry();
  assert(memory.bootstrap.process_device_obligations_bytes ==
         kNativeValidationStatusBytes);
  assert(memory.bootstrap.input_device_limit_bytes == 32);
  auto input = native->admit_input(cugeo::geometry::cudf::persistent_input_request{1, {}});
  assert(input.active());
  input.release();
  destroy_native_state_for_test(state);
  assert_retired();
  assert(fake.trims == 1);
  auto telemetry = native_retirement_telemetry();
  assert(telemetry.calls == 9 && telemetry.errors == 0 && telemetry.error_mask == 0);

  // Under the retain policy a context's destruction keeps the pool's reserve,
  // which a query reports without trimming it. An explicit release still
  // returns it, under the device's primary context (pool_trim asserts it is
  // current), and balances the primary retain; a device without a pool
  // reports and releases nothing. The release policy restores the default.
  fake = fresh();
  set_idle_reserve_policy(IdleReservePolicy::retain);
  state = create_native_state_for_test(descriptor(), ops);
  destroy_native_state_for_test(state);
  assert_retired();
  assert(fake.trims == 0 && fake.reserve == 64);
  assert(process_device_reserve_bytes(0) == 64 && fake.trims == 0);
  assert(process_device_reserve_bytes(1) == 0);
  assert(release_process_device_reserve(0, ops) == 64);
  assert(fake.trims == 1 && fake.reserve == 0);
  assert(process_device_reserve_bytes(0) == 0);
  assert_retired();
  assert(release_process_device_reserve(1, ops) == 0);
  assert(fake.trims == 1);

  // A failed push, pop or primary release fails the release with
  // CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, and a pop that returns another context with
  // CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, which wins over a failed release (api.h,
  // cugeo_geometry_cudf_device_reserve_release). Each failure comes after the retain is
  // balanced; a failed push keeps the reserve, a later failure comes after
  // it is returned, and a failed pop, or one that returns another context,
  // leaves the pushed context current.
  fake = fresh();
  fake.retiring = true;
  fake.cleanup_fail = cugeo::geometry::cudf::test::fake::kPopCleanup;
  assert(reserve_release_status(ops) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.reserve == 0 && fake.primaries == 0 && fake.stack.size() == 1);
  fake = fresh();
  fake.retiring = true;
  fake.cleanup_fail = cugeo::geometry::cudf::test::fake::kPrimaryReleaseCleanup;
  assert(reserve_release_status(ops) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.reserve == 0 && fake.primaries == 0 && fake.stack.empty());
  fake = fresh();
  fake.retiring = true;
  fake.cleanup_fail = cugeo::geometry::cudf::test::fake::kPrimaryReleaseCleanup;
  assert(reserve_release_status(switching_pop_ops) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  assert(fake.reserve == 0 && fake.primaries == 0 && fake.stack.size() == 1);
  fake = fresh();
  fake.retiring = true;
  fake.cleanup_fail = cugeo::geometry::cudf::test::fake::kPushCleanup;
  assert(reserve_release_status(ops) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.reserve == 64 && fake.primaries == 0 && fake.stack.empty());

  // The free reading runs under the device's primary context; a device with
  // nothing free reads 0. Every failure, the context's pop and release
  // included, fails the reading once the retain is balanced, and the first
  // failure is the one reported. A failed pop, or one that returns another
  // context, leaves the pushed context current.
  fake = {};
  assert(process_device_free_bytes(0, ops, free_five) == 5);
  assert_retired();
  assert(process_device_free_bytes(0, ops, free_zero) == 0);
  assert_retired();
  assert(free_status(free_fails) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert_retired();
  assert(free_status(free_exhausted) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);
  assert_retired();
  fake.fail_at = 5;  // init, device_get, primary_retain, push, pop
  assert(free_status(free_five) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.primaries == 0 && fake.stack.size() == 1);
  fake = {};
  fake.retiring = true;
  fake.cleanup_fail = 7;  // primary_release
  assert(free_status(free_five) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.primaries == 0 && fake.stack.empty());
  assert(free_status(free_switches) == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  assert(fake.primaries == 0 && fake.stack.size() == 1);
  fake = {};
  // Under the retain policy the policy-bound release keeps the reserve
  // (DeviceMemoryLimit::release_idle_reserve), and
  // DeviceMemoryLimit::release_reserve, which a streamed read or a spill
  // calls when it runs out of device memory, still returns all of it.
  fake = fresh();
  state = create_native_state_for_test(descriptor(), ops);
  native = static_cast<NativeContextState*>(state);
  {
    auto scope = native->primary_scope();
    assert(native->device_memory().release_idle_reserve() == 0 && fake.reserve == 64);
    assert(native->device_memory().release_reserve() == 64);
    assert(fake.trims == 1 && fake.reserve == 0);
    scope.finish();
  }
  destroy_native_state_for_test(state);
  assert_retired();
  set_idle_reserve_policy(IdleReservePolicy::release);
  fake = fresh();
  state = create_native_state_for_test(descriptor(), ops);
  destroy_native_state_for_test(state);
  assert(fake.trims == 1);

  // Under the release policy a destroyed context leaves no reserve, the blocks
  // its spatial child frees when released included (api.h,
  // cugeo_geometry_cudf_device_reserve_policy_set: the reserve goes back before a context's
  // destruction returns). Under the retain policy they stay.
  fake = fresh();
  state = create_native_state_for_test(descriptor(), ops);
  fake.child_frees = 32;
  destroy_native_state_for_test(state);
  assert_retired();
  assert(fake.reserve == 0);
  fake = fresh();
  set_idle_reserve_policy(IdleReservePolicy::retain);
  state = create_native_state_for_test(descriptor(), ops);
  fake.child_frees = 32;
  destroy_native_state_for_test(state);
  assert_retired();
  assert(fake.trims == 0 && fake.reserve == 64 + 32);
  set_idle_reserve_policy(IdleReservePolicy::release);

  // Every acquisition call through the final balanced pop may fail once. Each
  // partial state must unwind in reverse order and restore the fake context stack.
  for (int failure = 1; failure <= 13; ++failure) {
    fake = fresh();
    fake.fail_at = failure;
    bool rejected = false;
    try {
      auto* partial = create_native_state_for_test(descriptor(), ops);
      destroy_native_state_for_test(partial);
    } catch (std::exception const&) {
      rejected = true;
    }
    assert(rejected);
    assert_retired();
  }

  // A cleanup error is recorded and does not prevent subsequent safe cleanup.
  for (int failure = 2; failure <= 8; ++failure) {
    fake = fresh();
    reset_native_retirement_telemetry();
    state = create_native_state_for_test(descriptor(), ops);
    fake.retiring = true;
    fake.cleanup_fail = failure;
    destroy_native_state_for_test(state);
    telemetry = native_retirement_telemetry();
    assert(telemetry.errors >= 1);
    assert(!fake.cleanup_calls.empty() && fake.cleanup_calls.back() == 7);
  }

  // If the primary cannot be pushed, only context-independent coordinator and
  // primary-retain cleanup are attempted; device-sensitive destruction is skipped.
  fake = fresh();
  reset_native_retirement_telemetry();
  state = create_native_state_for_test(descriptor(), ops);
  fake.retiring = true;
  fake.cleanup_fail = 1;
  destroy_native_state_for_test(state);
  telemetry = native_retirement_telemetry();
  assert(telemetry.errors == 1);
  assert((fake.cleanup_calls == std::vector<int>{1, 7}));
  assert(fake.trims == 0);

  // A context without an input envelope acquires no validation allocation and
  // exposes no table-import admission facility.
  fake = fresh();
  state = create_native_state_for_test(descriptor(false), ops);
  native = static_cast<NativeContextState*>(state);
  assert(fake.validation_blocks == 0);
  bool rejected = false;
  try {
    auto unavailable = native->acquire_validation_status();
    (void)unavailable;
  } catch (std::exception const&) {
    rejected = true;
  }
  assert(rejected);
  memory = native->memory().telemetry();
  assert(memory.bootstrap.process_device_obligations_bytes == 0);
  assert(memory.bootstrap.input_device_limit_bytes == 0);
  destroy_native_state_for_test(state);
  assert_retired();

  // An export-only context still has RMM resources for future exported
  // buffers, carries the exact export ceiling into the coordinator, and
  // returns the pool's reserve under its primary CUDA context.
  fake = fresh();
  auto export_only = descriptor(false);
  export_only.spatial_device_bytes = 0;
  export_only.relational_device_bytes = 0;
  export_only.export_device_bytes = 17;
  export_only.composite_device_bytes = 17;
  state = create_native_state_for_test(export_only, ops);
  native = static_cast<NativeContextState*>(state);
  assert(fake.primaries == 1 && fake.streams == 1 && fake.events == 2);
  assert(fake.spatials == 0 && fake.validation_blocks == 0);
  memory = native->memory().telemetry();
  assert(memory.bootstrap.input_device_limit_bytes == 0);
  assert(memory.bootstrap.export_device_limit_bytes == 17);
  assert(memory.bootstrap.device_cap_bytes == 17);
  destroy_native_state_for_test(state);
  assert_retired();

  // A one-byte public input budget still gets the separate fixed validation
  // block and retains its full one-byte persistent input limit.
  fake = fresh();
  auto tiny = descriptor();
  tiny.input_device_bytes = 1;
  tiny.composite_device_bytes = 37;
  state = create_native_state_for_test(tiny, ops);
  native = static_cast<NativeContextState*>(state);
  memory = native->memory().telemetry();
  assert(memory.bootstrap.process_device_obligations_bytes ==
         kNativeValidationStatusBytes);
  assert(memory.bootstrap.input_device_limit_bytes == 1);
  destroy_native_state_for_test(state);
  assert_retired();

  // The application-declared pinned-host envelope is one shared process
  // contract. Compatible contexts share it and report the complete process
  // reservation; incompatible simultaneous declarations fail before spatial or
  // RMM construction and leave the existing leases intact.
  fake = fresh();
  auto pinned = descriptor();
  pinned.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE;
  pinned.pinned_host_bytes = 65536;
  auto* first_pinned = create_native_state_for_test(pinned, ops);
  auto* second_pinned = create_native_state_for_test(pinned, ops);
  auto* first_native = static_cast<NativeContextState*>(first_pinned);
  auto* second_native = static_cast<NativeContextState*>(second_pinned);
  for (auto* current : {first_native, second_native}) {
    auto const pinned_memory = current->memory().telemetry();
    assert(pinned_memory.bootstrap.pinned_host ==
           cugeo::geometry::cudf::pinned_host_policy::application_managed);
    assert(pinned_memory.bootstrap.pinned_host_reserved_bytes == 65536);
    assert(pinned_memory.bootstrap.pinned_host_limit_bytes == 65536);
    assert(pinned_memory.categories[static_cast<std::size_t>(
               cugeo::geometry::cudf::memory_category::process_pinned_host)].live ==
           65536);
  }

  auto incompatible = pinned;
  incompatible.pinned_host_bytes = 32768;
  rejected = false;
  try {
    auto* invalid = create_native_state_for_test(incompatible, ops);
    destroy_native_state_for_test(invalid);
  } catch (StatusError const& error) {
    rejected = true;
    assert(error.status() == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  assert(rejected);

  auto disabled = descriptor();
  rejected = false;
  try {
    auto* invalid = create_native_state_for_test(disabled, ops);
    destroy_native_state_for_test(invalid);
  } catch (StatusError const& error) {
    rejected = true;
    assert(error.status() == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH);
  }
  assert(rejected);
  destroy_native_state_for_test(first_pinned);
  assert(second_native->memory().telemetry()
             .categories[static_cast<std::size_t>(
               cugeo::geometry::cudf::memory_category::process_pinned_host)]
             .live == 65536);
  destroy_native_state_for_test(second_pinned);
  assert_retired();

  // Once every process lease retires, a later application configuration may be
  // declared; the backend still does not mutate the process resource itself.
  state = create_native_state_for_test(disabled, ops);
  native = static_cast<NativeContextState*>(state);
  memory = native->memory().telemetry();
  assert(memory.bootstrap.pinned_host ==
         cugeo::geometry::cudf::pinned_host_policy::disabled);
  assert(memory.categories[static_cast<std::size_t>(
             cugeo::geometry::cudf::memory_category::process_pinned_host)].live == 0);
  destroy_native_state_for_test(state);
  assert_retired();

  // Once any result retirement quarantines the context, a repeated uncertain
  // notification is idempotent and subsequent execution admission and result
  // context entry fail before creating another query closure or touching CUDA.
  fake = fresh();
  state = create_native_state_for_test(descriptor(), ops);
  native = static_cast<NativeContextState*>(state);
  auto const before_quarantine = native->memory().telemetry();
  native->quarantine_pending_work();
  native->quarantine_pending_work();
  rejected = false;
  try {
    auto query = native->admit_query(cugeo::geometry::cudf::query_envelope{0, 0, 0});
    (void)query;
  } catch (StatusError const& error) {
    rejected = error.status() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  assert(rejected);
  auto const after_quarantine = native->memory().telemetry();
  assert(after_quarantine.live_queries == before_quarantine.live_queries);
  assert(after_quarantine.admitted_queries == before_quarantine.admitted_queries);
  assert(fake.stack.empty());
  assert(real_native_result_ops().enter_context(native) == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  assert(fake.stack.empty());
  destroy_native_state_for_test(state);

  check_retained_lease_abandons(false);
  check_retained_lease_abandons(true);
}
