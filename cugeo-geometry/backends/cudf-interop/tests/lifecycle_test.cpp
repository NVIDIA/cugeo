// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the retirement guarantees of the handle, cursor and lease owners over
// fake operation tables: each value retires exactly once on every path, an
// abandoned cursor is cancelled before its release, a failed lease release
// quarantines the exact lease, the retainer keeps quarantined leases until a
// retry releases them, the checks of a borrowed pair view name the first
// fault, and every failure reaches the failure policy with its status.
// Does not own: the SDK calls behind the tables; next_pair_page runs against a
// real cursor in pair_gather_test.
#include "check.hpp"
#include <cugeo_geometry_cudf_interop_test_support/lifecycle_fakes.hpp>
#include <cugeo/geometry/cudf_interop/interop/pairs.hpp>
#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <thread>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <functional>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <cugeo_geometry_cudf_interop_test_support/host_allocation.hpp>
using cugeo_geometry_cudf_interop_test_support::host_allocation::fail_allocations;

namespace {
namespace interop = cugeo::geometry::cudf_interop;
using interop::failure;
using interop_test::require;

using namespace cugeo_geometry_cudf_interop_test_support::lifecycle;

// Runs body and requires it to raise interop::error with this status, class
// and message.
template <class Body>
void raises(const char* label, cugeo_geometry_cuda_status status, failure kind, const std::string& message, Body body) {
  try {
    body();
  } catch (const interop::error& raised) {
    require(raised.sdk_status() == status && raised.kind() == kind, std::string{label} + ": status and class");
    require(raised.what() == message, std::string{label} + ": message " + raised.what());
    return;
  }
  require(false, std::string{label} + ": expected an error");
}
template <class Acquired>
auto acquiring(Acquired* value, cugeo_geometry_cuda_status status, const char* message) {
  return [=](Acquired** output, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    *output = value;
    write_diagnostic(diagnostic, message);
    return status;
  };
}

void handle_null_move_and_reset_release_exactly_once() {
  State state;
  FakeHandle first{1}, second{2};
  auto ops = handle_ops(state);
  {
    interop::handle_owner<FakeHandle> empty{ops};
    interop::handle_owner<FakeHandle> moved_empty{std::move(empty)};
    require(!empty && !moved_empty, "moving an empty owner leaves both empty");
    moved_empty.reset(&first);
    interop::handle_owner<FakeHandle> moved{std::move(moved_empty)};
    require(!moved_empty && moved.get() == &first, "a move transfers the handle");
    interop::handle_owner<FakeHandle> assigned{ops, &second};
    ops.release = nullptr;
    assigned = std::move(moved);
    require(state.handle_releases[second.id] == 1 && !moved && assigned.get() == &first,
            "move assignment releases the old handle once");
    assigned.reset(&first);
    require(state.handle_releases[first.id] == 0, "resetting to the same handle keeps it");
    assigned.reset();
    require(state.handle_releases[first.id] == 1, "reset releases");
    assigned.reset();
  }
  require(state.handle_releases[first.id] == 1 && state.handle_releases[second.id] == 1,
          "each handle released exactly once");
}

void failed_acquisition_owns_its_output() {
  State state;
  FakeHandle handle{3};
  raises("handle", CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, failure::internal, "acquire provider handle: provider rejected owned output",
         [&] {
           interop::handle_owner<FakeHandle> owner{handle_ops(state)};
           owner.acquire(acquiring(&handle, CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, "provider rejected owned output"),
                         "acquire provider handle");
         });
  require(state.handle_releases[handle.id] == 1, "a failed acquisition's output is released once");
}

void success_without_output_is_internal() {
  State state;
  raises("null output", CUGEO_GEOMETRY_CUDA_SUCCESS, failure::internal, "acquire provider handle", [&] {
    interop::handle_owner<FakeHandle> owner{handle_ops(state)};
    owner.acquire(acquiring<FakeHandle>(nullptr, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "acquire provider handle");
  });
  require(state.events.empty(), "nothing to release");
}

void cursor_failure_with_output_cancels_then_releases() {
  State state;
  FakeCursor cursor{5};
  raises("cursor", CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, failure::internal, "acquire provider cursor: provider rejected owned cursor",
         [&] {
           interop::cursor_owner<FakeCursor> owner{cursor_ops(state)};
           owner.acquire(acquiring(&cursor, CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, "provider rejected owned cursor"),
                         "acquire provider cursor");
         });
  require(state.events == std::vector{Event::cursor_cancel, Event::cursor_release}, "cancel precedes release");
}

void lease_failure_with_output_is_retired() {
  State state;
  FakeLease lease{7};
  raises("lease", CUGEO_GEOMETRY_CUDA_WRONG_OWNER, failure::internal, "borrow provider lease: provider rejected owned lease", [&] {
    interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
    owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_WRONG_OWNER, "provider rejected owned lease"), "borrow provider lease");
  });
  require(state.events == std::vector{Event::lease_release} && state.quarantined.empty(),
          "the failed borrow's lease is released");
}

void failed_borrow_keeps_its_error_when_cleanup_quarantines() {
  State state;
  state.lease_status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  FakeLease lease{7};
  raises("borrow", CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, failure::invalid_input, "borrow provider lease: borrow failed before unwind",
         [&] {
           interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
           owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, "borrow failed before unwind"),
                         "borrow provider lease");
         });
  require(state.events == std::vector{Event::lease_release, Event::lease_quarantine}, "release, then quarantine");
  require(state.quarantined == std::vector{&lease}, "the exact lease is quarantined");
}

void done_cursor_skips_cancel() {
  State state;
  FakeCursor cursor{1};
  {
    interop::cursor_owner<FakeCursor> owner{cursor_ops(state), &cursor};
    owner.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, true, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(), "validate completed cursor");
  }
  require(state.events == std::vector{Event::cursor_release}, "a done cursor is only released");
}

void active_cursor_cancels_before_release() {
  State state;
  FakeCursor cursor{2};
  { interop::cursor_owner<FakeCursor> owner{cursor_ops(state), &cursor}; }
  require(state.events == std::vector{Event::cursor_cancel, Event::cursor_release}, "cancel precedes release");
}

void invalid_done_observation_leaves_cursor_active() {
  State state;
  FakeCursor cursor{3};
  raises("not done", CUGEO_GEOMETRY_CUDA_SUCCESS, failure::internal, "cursor did not report DONE", [&] {
    interop::cursor_owner<FakeCursor> owner{cursor_ops(state), &cursor};
    owner.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, false, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(), "cursor did not report DONE");
  });
  require(state.events == std::vector{Event::cursor_cancel, Event::cursor_release}, "the cursor stays active");
}

void failed_inspection_raises_its_status() {
  State state;
  FakeCursor cursor{3};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  write_diagnostic(&diagnostic, "device lost");
  raises("inspection", CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, failure::device_failure, "inspect cursor: device lost", [&] {
    interop::cursor_owner<FakeCursor> owner{cursor_ops(state), &cursor};
    owner.mark_done(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, true, diagnostic, "inspect cursor");
  });
  require(state.events == std::vector{Event::cursor_cancel, Event::cursor_release}, "the cursor stays active");
}

void cancel_failure_still_releases_cursor() {
  State state;
  state.cancel_status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  FakeCursor cursor{4};
  { interop::cursor_owner<FakeCursor> owner{cursor_ops(state), &cursor}; }
  require(state.events == std::vector{Event::cursor_cancel, Event::cursor_release}, "release follows a failed cancel");
}

struct Sentinel final {};

void cancel_failure_keeps_the_active_exception() {
  State state;
  state.cancel_status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  FakeCursor cursor{6};
  bool caught = false;
  try {
    interop::cursor_owner<FakeCursor> owner{cursor_ops(state), &cursor};
    throw Sentinel{};
  } catch (const Sentinel&) {
    caught = true;
  }
  require(caught && state.events == std::vector{Event::cursor_cancel, Event::cursor_release},
          "unwinding cancels and releases without replacing the exception");
}

void explicit_lease_release_succeeds_once() {
  State state;
  FakeLease lease{1};
  {
    interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
    owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    state.observed_lease_owner = &owner;
    owner.release("release provider lease");
    owner.release("release provider lease again");
  }
  require(state.events == std::vector{Event::lease_release} && state.observed_lease_owner_empty &&
              state.quarantined.empty(),
          "one release, observed with the owner already empty");
}

void explicit_lease_failure_quarantines_exact_lease() {
  State state;
  state.lease_status = CUGEO_GEOMETRY_CUDA_CAPACITY;
  state.lease_diagnostic = "provider retained retry token";
  FakeLease lease{2};
  raises("release", CUGEO_GEOMETRY_CUDA_CAPACITY, failure::resource_limit,
         "release bounded provider lease: provider retained retry token", [&] {
           interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
           owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
           owner.release("release bounded provider lease");
         });
  require(state.events == std::vector{Event::lease_release, Event::lease_quarantine} &&
              state.quarantined == std::vector{&lease},
          "the exact lease is quarantined once");
}

void explicit_lease_failure_without_diagnostic_names_subject() {
  State state;
  state.lease_status = CUGEO_GEOMETRY_CUDA_WRONG_OWNER;
  FakeLease lease{3};
  raises("release", CUGEO_GEOMETRY_CUDA_WRONG_OWNER, failure::internal, "release lease owned by another context", [&] {
    interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
    owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    owner.release("release lease owned by another context");
  });
  require(state.quarantined == std::vector{&lease} && state.events.size() == 2, "quarantined once");
}

void destructor_lease_failure_keeps_the_active_exception() {
  State state;
  state.lease_status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  FakeLease lease{4};
  bool caught = false;
  try {
    interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
    owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    throw Sentinel{};
  } catch (const Sentinel&) {
    caught = true;
  }
  require(caught && state.events == std::vector{Event::lease_release, Event::lease_quarantine} &&
              state.quarantined == std::vector{&lease},
          "unwinding quarantines the lease without replacing the exception");
}

void reacquire_after_failed_retirement() {
  State state;
  state.lease_status = CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  FakeLease old_lease{5}, new_lease{6};
  {
    interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
    owner.acquire(acquiring(&old_lease, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    owner.acquire(
        [&](FakeLease** output, cugeo_geometry_cuda_diagnostic*) noexcept {
          state.lease_status = CUGEO_GEOMETRY_CUDA_SUCCESS;
          *output = &new_lease;
          return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
        },
        "replace provider lease");
    require(owner.get() == &new_lease, "the owner holds the new lease");
  }
  require(state.events == std::vector{Event::lease_release, Event::lease_quarantine, Event::lease_release} &&
              state.quarantined == std::vector{&old_lease},
          "the old lease is quarantined, the new one released");
}

// A finished cursor stays finished when its owner moves: it is released
// without a cancel.
void moved_done_cursor_skips_cancel() {
  State state;
  FakeCursor cursor{1};
  {
    interop::cursor_owner<FakeCursor> finished{cursor_ops(state), &cursor};
    finished.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, true, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(), "finished cursor");
    interop::cursor_owner<FakeCursor> moved{std::move(finished)};
    require(!finished && moved.get() == &cursor, "a move transfers the cursor");
  }
  require(state.events == std::vector<Event>{Event::cursor_release}, "a moved finished cursor is only released");
}

// Move assignment retires the cursor it replaces at once, cancelling it
// first because it is active, and the moved-in cursor at the owner's end.
void cursor_move_assignment_retires_the_replaced_cursor() {
  State state;
  FakeCursor replaced{1}, kept{2};
  {
    interop::cursor_owner<FakeCursor> owner{cursor_ops(state), &replaced};
    interop::cursor_owner<FakeCursor> other{cursor_ops(state), &kept};
    owner = std::move(other);
    require(owner.get() == &kept && !other, "move assignment transfers the cursor");
    require(state.cancelled_cursors == std::vector<unsigned>{1} && state.released_cursors == std::vector<unsigned>{1},
            "the replaced active cursor is cancelled and released during the assignment");
  }
  require(state.cancelled_cursors == std::vector<unsigned>{1, 2} &&
          state.released_cursors == std::vector<unsigned>{1, 2}, "each cursor retires exactly once");
}

// Move assignment releases the lease it replaces at once.
void lease_move_assignment_retires_the_replaced_lease() {
  State state;
  FakeLease replaced{1}, kept{2};
  {
    interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
    owner.acquire(acquiring(&replaced, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    interop::lease_owner<FakeLease> other{lease_ops(state), quarantine(state)};
    other.acquire(acquiring(&kept, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    owner = std::move(other);
    require(owner.get() == &kept && !other, "move assignment transfers the lease");
    require(state.released_leases == std::vector<unsigned>{1}, "the replaced lease is released during the assignment");
  }
  require(state.released_leases == std::vector<unsigned>{1, 2} && state.quarantined.empty(),
          "each lease is released exactly once");
}

void operation_tables_are_copied_by_value() {
  State original, replacement;
  FakeHandle handle{6};
  FakeCursor cursor{7};
  FakeLease lease{7};
  auto handles = handle_ops(original);
  auto cursors = cursor_ops(original);
  auto leases = lease_ops(original);
  auto quarantined = quarantine(original);
  {
    interop::handle_owner<FakeHandle> handle_owner{handles, &handle};
    interop::cursor_owner<FakeCursor> cursor_owner{cursors, &cursor};
    interop::lease_owner<FakeLease> lease_owner{leases, quarantined};
    lease_owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    handles = handle_ops(replacement);
    cursors = cursor_ops(replacement);
    leases = lease_ops(replacement);
    quarantined = quarantine(replacement);
  }
  require(original.events == std::vector{Event::lease_release, Event::cursor_cancel, Event::cursor_release,
                                         Event::handle_release} &&
              original.handle_releases[handle.id] == 1 && replacement.events.empty(),
          "owners use the tables they were given");
}

void cursor_retires_before_its_index() {
  State state;
  FakeHandle index{7};
  FakeCursor cursor{7};
  {
    interop::handle_owner<FakeHandle> index_owner{handle_ops(state), &index};
    interop::cursor_owner<FakeCursor> cursor_owner{cursor_ops(state), &cursor};
  }
  require(state.events == std::vector{Event::cursor_cancel, Event::cursor_release, Event::handle_release},
          "the cursor retires before the index it reads");
}

void lease_retires_before_its_result() {
  State state;
  FakeHandle result{5};
  FakeLease lease{5};
  {
    interop::handle_owner<FakeHandle> result_owner{handle_ops(state), &result};
    { interop::lease_owner<FakeLease> lease_owner{lease_ops(state), quarantine(state)};
    lease_owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease"); }
  }
  require(state.events == std::vector{Event::lease_release, Event::handle_release},
          "the lease retires before the result it borrows");
}

// An engine's policy: every failure of every owner reaches it, with the status
// and the subject, instead of interop::error.
struct EngineError final {
  cugeo_geometry_cuda_status status;
  std::string subject;
};
struct EnginePolicy final {
  [[noreturn]] static void raise(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic&, const char* subject) {
    throw EngineError{status, subject};
  }
};
void failures_reach_the_engine_policy() {
  State state;
  state.lease_status = CUGEO_GEOMETRY_CUDA_CAPACITY;
  FakeHandle handle{1};
  FakeCursor cursor{1};
  FakeLease lease{1};
  const std::vector<std::tuple<const char*, cugeo_geometry_cuda_status, std::function<void()>>> paths{
      {"handle", CUGEO_GEOMETRY_CUDA_UNSUPPORTED, [&] {
         interop::handle_owner<FakeHandle, EnginePolicy> owner{handle_ops(state)};
         owner.acquire(acquiring(&handle, CUGEO_GEOMETRY_CUDA_UNSUPPORTED, nullptr), "handle");
       }},
      {"cursor", CUGEO_GEOMETRY_CUDA_CAPACITY, [&] {
         interop::cursor_owner<FakeCursor, EnginePolicy> owner{cursor_ops(state)};
         owner.acquire(acquiring(&cursor, CUGEO_GEOMETRY_CUDA_CAPACITY, nullptr), "cursor");
       }},
      {"done", CUGEO_GEOMETRY_CUDA_SUCCESS, [&] {
         interop::cursor_owner<FakeCursor, EnginePolicy> owner{cursor_ops(state), &cursor};
         owner.mark_done(CUGEO_GEOMETRY_CUDA_SUCCESS, false, cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>(), "done");
       }},
      {"borrow", CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED, [&] {
         interop::lease_owner<FakeLease, EnginePolicy> owner{lease_ops(state), quarantine(state)};
         owner.acquire(acquiring<FakeLease>(nullptr, CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED, nullptr), "borrow");
       }},
      {"release", CUGEO_GEOMETRY_CUDA_CAPACITY, [&] {
         interop::lease_owner<FakeLease, EnginePolicy> owner{lease_ops(state), quarantine(state)};
         owner.acquire(acquiring(&lease, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
         owner.release("release");
       }},
  };
  for (const auto& [subject, status, path] : paths) {
    try {
      path();
    } catch (const EngineError& raised) {
      require(raised.status == status && raised.subject == subject, std::string{subject} + " reaches the policy");
      continue;
    }
    require(false, std::string{subject} + ": expected the engine's error");
  }
}
} // namespace

// Releases of the retained leases below: the leases that fail, and what each
// release does first (it runs with the retainer unlocked).
std::vector<cugeo_geometry_cuda_device_lease*> failing_leases;
std::vector<cugeo_geometry_cuda_device_lease*> attempted_leases;
std::function<void()> during_release;
// Decides its result before the hook runs, so a hook that changes
// failing_leases affects only the releases after it. The hook runs as a
// copy, so it may reset during_release.
cugeo_geometry_cuda_status retained_release(cugeo_geometry_cuda_device_lease* lease, cugeo_geometry_cuda_diagnostic*) {
  const bool fails = std::find(failing_leases.begin(), failing_leases.end(), lease) != failing_leases.end();
  attempted_leases.push_back(lease);
  if (const auto hook = during_release) hook();
  return fails ? CUGEO_GEOMETRY_CUDA_DEVICE_ERROR : CUGEO_GEOMETRY_CUDA_SUCCESS;
}
cugeo_geometry_cuda_status failing_lease_release(void*, cugeo_geometry_cuda_device_lease*, cugeo_geometry_cuda_diagnostic*) noexcept {
  return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
}
void take(const interop::lease_quarantine<cugeo_geometry_cuda_device_lease>& quarantine, cugeo_geometry_cuda_device_lease* lease) {
  auto ticket = std::make_unique<interop::lease_record<cugeo_geometry_cuda_device_lease>>();
  ticket->value = lease;
  quarantine.take(quarantine.state, std::move(ticket));
}

auto retained_ticket(cugeo_geometry_cuda_device_lease* value) {
  auto ticket = std::make_unique<interop::lease_record<cugeo_geometry_cuda_device_lease>>();
  ticket->value = value;
  return ticket;
}

void retainer_keeps_leases_until_a_retry_releases_them() {
  FakeLease first, second;
  auto* one = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&first);
  auto* two = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&second);
  interop::lease_retainer retainer(retained_release);
  require(retainer.size() == 0 && retainer.retry() == 0, "a new retainer holds nothing");
  const auto quarantine = retainer.quarantine();
  quarantine.take(quarantine.state, retained_ticket(one));
  quarantine.take(quarantine.state, retained_ticket(two));
  require(retainer.size() == 2 && attempted_leases.empty(), "taking a lease retains it without releasing it");
  failing_leases = {one, two};
  require(retainer.retry() == 2 && attempted_leases == std::vector{one, two}, "a retry releases each retained lease");
  attempted_leases.clear();
  failing_leases = {one};
  require(retainer.retry() == 1 && retainer.size() == 1, "a lease whose release succeeds is forgotten");
  attempted_leases.clear();
  failing_leases.clear();
  require(retainer.retry() == 0 && attempted_leases == std::vector{one}, "only the failing lease is retried");
  require(retainer.retry() == 0 && attempted_leases.size() == 1, "an empty retainer releases nothing");
  attempted_leases.clear();
  quarantine.take(quarantine.state, retained_ticket(two));
  require(retainer.retry() == 0 && attempted_leases == std::vector{two},
          "a retainer accepts and releases another lease after all earlier retries succeed");
}

// A retry that cannot record its leases releases none of them, and a lease a
// retry released is never released again: the SDK frees a lease on a
// successful release.
void retry_never_releases_a_lease_twice() {
  FakeLease first, second;
  auto* one = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&first);
  auto* two = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&second);
  interop::lease_retainer retainer(retained_release);
  const auto quarantine = retainer.quarantine();
  quarantine.take(quarantine.state, retained_ticket(one));
  quarantine.take(quarantine.state, retained_ticket(two));
  attempted_leases.clear();
  failing_leases = {two};
  fail_allocations = true;
  bool raised = false;
  try {
    (void)retainer.retry();
  } catch (const std::bad_alloc&) {
    raised = true;
  }
  fail_allocations = false;
  require(raised && attempted_leases.empty() && retainer.size() == 2,
          "a retry that cannot record its leases releases none and keeps them");
  require(retainer.retry() == 1 && attempted_leases == std::vector{one, two}, "the next retry releases each lease");
  attempted_leases.clear();
  failing_leases.clear();
  require(retainer.retry() == 0 && attempted_leases == std::vector{two},
          "a lease released by an earlier retry is not released again");
  attempted_leases.clear();
}

// An account's retry releases its own leases alone: neither another
// account's nor the unowned ones.
void accounts_retry_only_their_own_leases() {
  FakeLease first, second, third;
  auto* one = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&first);
  auto* two = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&second);
  auto* unowned = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&third);
  interop::lease_retainer retainer(retained_release);
  interop::lease_retainer::account a(retainer), b(retainer);
  take(a.quarantine(), one);
  take(b.quarantine(), two);
  take(retainer.quarantine(), unowned);
  require(retainer.size() == 3 && a.size() == 1 && b.size() == 1 && attempted_leases.empty(),
          "each account counts its own retained leases");
  failing_leases = {one};
  require(a.retry() == 1 && attempted_leases == std::vector{one} && a.size() == 1,
          "an account's failing lease stays retained by it");
  attempted_leases.clear();
  failing_leases.clear();
  require(a.retry() == 0 && attempted_leases == std::vector{one} && a.size() == 0 && b.size() == 1,
          "an account's retry releases its own lease alone");
  attempted_leases.clear();
  require(retainer.retry() == 0 && attempted_leases == std::vector{unowned} && b.size() == 1,
          "the retainer's retry releases the unowned leases alone");
  attempted_leases.clear();
  require(b.retry() == 0 && attempted_leases == std::vector{two} && retainer.size() == 0,
          "the other account's retry releases its lease");
  attempted_leases.clear();
}

// retire() releases an account's leases again and forgets them all; forget()
// and the destructor forget them without a release.
void account_retire_and_forget_end_its_leases() {
  FakeLease first, second, third, fourth;
  auto* one = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&first);
  auto* two = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&second);
  auto* three = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&third);
  auto* four = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&fourth);
  interop::lease_retainer retainer(retained_release);
  interop::lease_retainer::account kept(retainer);
  take(kept.quarantine(), four);
  {
    interop::lease_retainer::account a(retainer);
    take(a.quarantine(), one);
    take(a.quarantine(), two);
    failing_leases = {two};
    require(a.retire() == 1 && attempted_leases == std::vector{one, two} && a.size() == 0 && kept.size() == 1,
            "retire releases each lease and forgets the one that still fails");
    attempted_leases.clear();
    failing_leases.clear();
    take(a.quarantine(), three);
    fail_allocations = true;
    bool raised = false;
    try {
      (void)a.retire();
    } catch (const std::bad_alloc&) {
      raised = true;
    }
    fail_allocations = false;
    require(raised && attempted_leases.empty() && a.size() == 1,
            "a retire that cannot record its leases releases none and keeps them");
    require(a.forget() == 1 && a.size() == 0 && attempted_leases.empty(), "forget ends the leases without a release");
    take(a.quarantine(), three);
  }
  require(retainer.size() == 1 && kept.size() == 1 && attempted_leases.empty(),
          "a destroyed account forgets its leases without a release");
  require(kept.retire() == 0 && attempted_leases == std::vector{four} && retainer.size() == 0,
          "retire forgets a lease whose release succeeds");
  attempted_leases.clear();
}

// A release runs with the retainer unlocked: during it another account takes
// a lease and the retainer counts, and the retry leaves that lease alone.
void account_release_runs_unlocked() {
  FakeLease first, second;
  auto* one = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&first);
  auto* two = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&second);
  interop::lease_retainer retainer(retained_release);
  interop::lease_retainer::account a(retainer), b(retainer);
  take(a.quarantine(), one);
  std::size_t seen = 0;
  during_release = [&] {
    take(b.quarantine(), two);
    seen = retainer.size();
  };
  require(a.retry() == 0 && seen == 2, "another account takes a lease while one is released");
  during_release = nullptr;
  require(attempted_leases == std::vector{one} && a.size() == 0 && b.size() == 1,
          "the retry settles only the lease it released");
  attempted_leases.clear();
  require(b.retire() == 0 && retainer.size() == 0, "the other account still releases its lease");
  attempted_leases.clear();
}

// A retry settles only the entries it collected. The SDK may hand a freed
// lease's address to a new lease: one retained at that address during the
// release that freed it, and failed by a nested retry of the same account,
// stays retained once, and the freed lease is not released again.
void retry_settles_only_the_leases_it_collected() {
  FakeLease first;
  auto* lease = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&first);
  interop::lease_retainer retainer(retained_release);
  interop::lease_retainer::account a(retainer);
  take(a.quarantine(), lease);
  std::size_t nested = 0;
  during_release = [&] {
    during_release = nullptr;
    take(a.quarantine(), lease);
    failing_leases = {lease};
    nested = a.retry();
  };
  const auto held = a.retry();
  during_release = nullptr;
  require(attempted_leases == std::vector{lease, lease} && nested == 1,
          "the nested retry releases the new lease alone and keeps it");
  require(held == 1 && a.size() == 1, "the outer retry forgets the lease it freed and keeps the new one");
  attempted_leases.clear();
  failing_leases.clear();
  require(a.retry() == 0 && attempted_leases == std::vector{lease} && a.size() == 0,
          "the next retry releases the new lease once");
  attempted_leases.clear();
}

// session.hpp's lease_retainer contract keeps each failed lease reachable;
// cuda_interop/leases.h consumes it only on successful release.
void failed_owner_release_survives_retainer_allocation_failure() {
  FakeLease lease;
  auto* token = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&lease);
  attempted_leases.clear();
  attempted_leases.reserve(4);
  failing_leases = {token};
  interop::lease_retainer retainer(retained_release);
  bool raised = false;
  bool empty = false;
  {
    interop::lease_owner<cugeo_geometry_cuda_device_lease, EnginePolicy> owner{
        {nullptr, [](void*, cugeo_geometry_cuda_device_lease* value, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
           return retained_release(value, diagnostic);
         }}, retainer.quarantine()};
    owner.acquire(acquiring(token, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    fail_allocations = true;
    try {
      owner.release("release");
    } catch (const EngineError& error) {
      raised = error.status == CUGEO_GEOMETRY_CUDA_DEVICE_ERROR && error.subject == "release";
    } catch (...) {
      fail_allocations = false;
      throw;
    }
    empty = !owner;
    owner.release("release");
  }
  fail_allocations = false;
  require(raised && empty, "the original release failure reaches the policy and empties the owner");
  require(attempted_leases == std::vector{token}, "the owner releases the failed lease only once");
  attempted_leases.clear();
  require(retainer.retry() == 1 && attempted_leases == std::vector{token},
          "after allocation recovers, retry reaches the exact failed lease and keeps it on failure");
  attempted_leases.clear();
  failing_leases.clear();
  require(retainer.retry() == 0 && attempted_leases == std::vector{token},
          "a successful retry releases and forgets the exact lease");
  attempted_leases.clear();
  require(retainer.retry() == 0 && attempted_leases.empty(), "a successfully released lease is never retried");
}

void account_retirement_keeps_pending_caller_storage_recoverable() {
  for (bool retry_before_forget : {false, true}) {
    FakeLease lease;
    auto* token = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&lease);
    attempted_leases.clear();
    attempted_leases.reserve(8);
    failing_leases = {token};
    interop::lease_retainer retainer(retained_release);
    interop::lease_retainer::account account(retainer);
    bool destroyed = false;
    auto storage = std::shared_ptr<int>(new int{37}, [&](int* value) {
      require(retainer.size() == 0, "storage destruction can reenter the unlocked retainer");
      destroyed = true;
      delete value;
    });
    std::weak_ptr<int> live = storage;
    {
      interop::lease_owner<cugeo_geometry_cuda_device_lease, EnginePolicy> owner{
          {nullptr, [](void*, cugeo_geometry_cuda_device_lease* value, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
             return retained_release(value, diagnostic);
           }}, account.quarantine()};
      owner.acquire(acquiring(token, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow", storage);
      storage.reset();
      fail_allocations = true;
    }
    fail_allocations = false;
    require(account.size() == 1 && !live.expired(), "the account retains failed-release caller storage");
    if (retry_before_forget) {
      require(account.retire() == 1, "retirement reports the still-live lease");
    } else {
      fail_allocations = true;
      auto forgotten = account.forget();
      fail_allocations = false;
      require(forgotten == 1, "forget transfers prepared ownership without allocation");
    }
    require(account.size() == 0 && retainer.size() == 1 && !live.expired() && !destroyed,
            "ending the account preserves pending caller storage and its retry token");
    failing_leases.clear();
    attempted_leases.clear();
    require(retainer.retry() == 0 && attempted_leases == std::vector{token} && live.expired() && destroyed,
            "only completed release destroys the retained caller storage");
    attempted_leases.clear();
    require(retainer.retry() == 0 && attempted_leases.empty(), "completed retirement never releases twice");
  }
}

void account_forget_during_release_preserves_pending_storage() {
  FakeLease lease;
  auto* token = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&lease);
  attempted_leases.clear();
  attempted_leases.reserve(8);
  failing_leases = {token};
  interop::lease_retainer retainer(retained_release);
  interop::lease_retainer::account account(retainer);
  auto storage = std::make_shared<int>(37);
  std::weak_ptr<int> live = storage;
  auto ticket = retained_ticket(token);
  ticket->keepalive = storage;
  auto const quarantine = account.quarantine();
  quarantine.take(quarantine.state, std::move(ticket));
  storage.reset();
  during_release = [&] {
    require(account.forget() == 1 && account.size() == 0 && !live.expired(),
            "ending an account during release cannot destroy pending caller storage");
  };
  require(account.retry() == 0 && !live.expired() && retainer.size() == 1,
          "the active release settles its recorded slot after account retirement");
  during_release = nullptr;
  failing_leases.clear();
  attempted_leases.clear();
  require(retainer.retry() == 0 && live.expired() && attempted_leases == std::vector{token},
          "the transferred token and storage retire only after completed release");
  attempted_leases.clear();
}

void failed_lease_keeps_caller_storage_until_retry_succeeds() {
  FakeLease lease;
  auto* token = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&lease);
  attempted_leases.clear();
  attempted_leases.reserve(4);
  failing_leases = {token};
  interop::lease_retainer retainer(retained_release);
  auto storage = std::make_shared<int>(37);
  std::weak_ptr<int> live = storage;
  {
    interop::lease_owner<cugeo_geometry_cuda_device_lease, EnginePolicy> owner{
        {nullptr, [](void*, cugeo_geometry_cuda_device_lease* value, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
           return retained_release(value, diagnostic);
         }}, retainer.quarantine()};
    owner.acquire(acquiring(token, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow", storage);
    storage.reset();
    fail_allocations = true;
  }
  fail_allocations = false;
  require(!live.expired() && retainer.size() == 1,
          "failed destructor retirement retains caller storage with the lease");
  require(retainer.retry() == 1 && !live.expired(), "failed retry preserves caller storage");
  failing_leases.clear();
  require(retainer.retry() == 0 && live.expired(), "successful retry retires caller storage");
  require(attempted_leases == std::vector{token, token, token}, "only the exact lease was retried");
  attempted_leases.clear();
}

void successful_release_drops_keepalive_and_reuses_its_record() {
  State state;
  state.events.reserve(4);
  state.released_leases.reserve(4);
  FakeLease first{1}, second{2};
  auto storage = std::make_shared<int>(37);
  std::weak_ptr<int> live = storage;
  interop::lease_owner<FakeLease> owner{lease_ops(state), quarantine(state)};
  owner.acquire(acquiring(&first, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow", storage);
  storage.reset();
  owner.release("release");
  require(live.expired(), "completed release no longer retains caller storage");
  fail_allocations = true;
  owner.acquire(acquiring(&second, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "reuse");
  owner.release("release");
  fail_allocations = false;
  require(!owner && state.released_leases == std::vector<unsigned>{1, 2},
          "a completed keepalive still leaves a reusable prepared record");
}

// lifecycle.hpp reserves before exposing an output slot or invoking a borrow.
void reservation_failure_precedes_borrow_and_adoption() {
  FakeLease lease;
  auto* token = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&lease);
  interop::lease_retainer retainer(retained_release);
  interop::lease_owner<cugeo_geometry_cuda_device_lease, EnginePolicy> owner{
      {nullptr, failing_lease_release}, retainer.quarantine()};
  bool borrowed = false;
  unsigned failures = 0;
  fail_allocations = true;
  try {
    owner.acquire([&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic*) noexcept {
      borrowed = true;
      *output = token;
      return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
    }, "borrow");
  } catch (const EngineError& error) {
    if (error.status == CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED && error.subject == "borrow") ++failures;
  } catch (...) {
    fail_allocations = false;
    throw;
  }
  try {
    (void)owner.output("adopt");
  } catch (const EngineError& error) {
    if (error.status == CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED && error.subject == "adopt") ++failures;
  } catch (...) {
    fail_allocations = false;
    throw;
  }
  fail_allocations = false;
  require(failures == 2 && !borrowed && !owner && retainer.size() == 0,
          "reservation exhaustion raises host allocation failure before borrowing or exposing adoption storage");
  owner.acquire(acquiring(token, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow");
  require(owner.get() == token, "the owner can borrow after host allocation recovers");
}

void successful_release_reuses_prepared_storage() {
  FakeLease first, second;
  auto* one = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&first);
  auto* two = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&second);
  attempted_leases.clear();
  attempted_leases.reserve(4);
  failing_leases.clear();
  interop::lease_retainer retainer(retained_release);
  interop::lease_owner<cugeo_geometry_cuda_device_lease, EnginePolicy> owner{
      {nullptr, [](void*, cugeo_geometry_cuda_device_lease* lease, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return retained_release(lease, diagnostic);
      }}, retainer.quarantine()};
  owner.acquire(acquiring(one, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow");
  fail_allocations = true;
  try {
    owner.acquire(acquiring(two, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow");
    owner.release("release");
  } catch (...) {
    fail_allocations = false;
    throw;
  }
  fail_allocations = false;
  require(!owner && attempted_leases == std::vector{one, two} && retainer.size() == 0,
          "successful retirement can reuse its reservation while allocation is unavailable");
}

void failed_retirement_transfers_storage_on_move_and_reacquire() {
  FakeLease first, second, third;
  auto* one = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&first);
  auto* two = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&second);
  auto* three = reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&third);
  attempted_leases.clear();
  attempted_leases.reserve(8);
  failing_leases = {one, two, three};
  interop::lease_retainer retainer(retained_release);
  using Owner = interop::lease_owner<cugeo_geometry_cuda_device_lease, EnginePolicy>;
  const interop::lease_ops<cugeo_geometry_cuda_device_lease> ops{
      nullptr, [](void*, cugeo_geometry_cuda_device_lease* value, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return retained_release(value, diagnostic);
      }};
  bool borrowed = false, raised = false;
  {
    Owner replaced{ops, retainer.quarantine()}, source{ops, retainer.quarantine()};
    replaced.acquire(acquiring(one, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow");
    source.acquire(acquiring(two, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow");
    fail_allocations = true;
    replaced = std::move(source);
    Owner moved{std::move(replaced)};
    const bool transferred = !replaced && !source && moved.get() == two;
    try {
      moved.acquire([&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic*) noexcept {
        borrowed = true;
        *output = three;
        return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
      }, "borrow");
    } catch (const EngineError& error) {
      raised = error.status == CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED;
    } catch (...) {
      fail_allocations = false;
      throw;
    }
    fail_allocations = false;
    require(transferred && raised && !borrowed && !moved && retainer.size() == 2,
            "moves preserve prepared ownership and a failed reacquire retains the old lease before refusing a new one");
    moved.acquire(acquiring(three, CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow");
    fail_allocations = true;
  }
  fail_allocations = false;
  require(attempted_leases == std::vector{one, two, three} && retainer.size() == 3,
          "assignment, reacquire and destruction each transfer exactly their failed lease without allocation");
  attempted_leases.clear();
  failing_leases.clear();
  require(retainer.retry() == 0 && attempted_leases == std::vector{one, two, three},
          "every transferred lease remains reachable after its owner is gone");
  attempted_leases.clear();
  require(retainer.retry() == 0 && attempted_leases.empty(), "successful retries consume every record once");
}

void retainer_accepts_and_retries_concurrently() {
  struct Token final { std::atomic<unsigned> releases{}; };
  std::array<Token, 16> tokens;
  interop::lease_retainer retainer([](cugeo_geometry_cuda_device_lease* lease, cugeo_geometry_cuda_diagnostic*) {
    reinterpret_cast<Token*>(lease)->releases.fetch_add(1);
    return cugeo_geometry_cuda_status{CUGEO_GEOMETRY_CUDA_SUCCESS};
  });
  std::barrier start(5);
  std::array<std::thread, 4> workers;
  for (std::size_t worker = 0; worker < workers.size(); ++worker) {
    workers[worker] = std::thread([&, worker] {
      start.arrive_and_wait();
      for (std::size_t i = worker; i < tokens.size(); i += workers.size()) {
        interop::lease_owner<cugeo_geometry_cuda_device_lease, EnginePolicy> owner{
            {nullptr, failing_lease_release}, retainer.quarantine()};
        owner.acquire(acquiring(reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&tokens[i]), CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow");
      }
    });
  }
  start.arrive_and_wait();
  for (unsigned i = 0; i < tokens.size(); ++i) (void)retainer.retry();
  for (auto& worker : workers) worker.join();
  require(retainer.retry() == 0 && retainer.size() == 0, "concurrent failed owners are all recoverable");
  for (const auto& token : tokens) require(token.releases == 1, "concurrent retries consume each exact lease once");
}

void failed_owner_release_goes_to_the_retainer() {
  FakeLease lease;
  interop::lease_retainer retainer(retained_release);
  {
    interop::lease_owner<cugeo_geometry_cuda_device_lease> owner{
        {nullptr, failing_lease_release}, retainer.quarantine()};
    owner.acquire(acquiring(reinterpret_cast<cugeo_geometry_cuda_device_lease*>(&lease), CUGEO_GEOMETRY_CUDA_SUCCESS, nullptr), "borrow lease");
    bool raised = false;
    try {
      owner.release("release");
    } catch (const interop::error&) {
      raised = true;
    }
    require(raised && !owner && retainer.size() == 1, "a failed release is raised and the lease is retained");
  }
  require(retainer.size() == 1, "the retained lease outlives its owner");
  auto owner = interop::make_device_lease_owner(interop::retained_device_leases().quarantine());
  require(!owner, "the default owner starts empty");
}

void pair_view_checks_name_the_first_fault() {
  using interop::pair_view_fault;
  uint64_t maps[2]{};
  auto* context = reinterpret_cast<CUcontext>(std::uintptr_t{0x10});
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
  view.kind = CUGEO_GEOMETRY_CUDA_RESULT_PAIRS;
  view.length = 2;
  view.capacity = 4;
  view.left_rows = maps;
  view.right_rows = maps;
  view.cuda_context = context;
  view.device_ordinal = 3;
  const interop::pair_view_expectation exact{2, context, 3};
  require(interop::check_pair_view(view, {}) == pair_view_fault::none &&
              interop::check_pair_view(view, exact) == pair_view_fault::none, "a consistent view passes");
  auto selection = view;
  selection.kind = CUGEO_GEOMETRY_CUDA_RESULT_SELECTION;
  require(interop::check_pair_view(selection, exact) == pair_view_fault::kind, "another result kind");
  auto over = view;
  over.length = 5;
  require(interop::check_pair_view(over, {}) == pair_view_fault::capacity, "length above capacity");
  require(interop::check_pair_view(over, {5, nullptr, std::nullopt}) == pair_view_fault::capacity,
          "capacity is checked before the expected length");
  require(interop::check_pair_view(view, {3, nullptr, std::nullopt}) == pair_view_fault::length, "another length");
  auto no_maps = view;
  no_maps.right_rows = nullptr;
  require(interop::check_pair_view(no_maps, {}) == pair_view_fault::maps, "a null map of a nonempty page");
  no_maps.length = 0;
  require(interop::check_pair_view(no_maps, {0, nullptr, std::nullopt}) == pair_view_fault::none,
          "an empty page needs no maps");
  const interop::pair_view_expectation other_context{std::nullopt, reinterpret_cast<CUcontext>(std::uintptr_t{0x20}),
                                                     std::nullopt};
  require(interop::check_pair_view(view, other_context) == pair_view_fault::context, "another CUDA context");
  require(interop::check_pair_view(view, {std::nullopt, nullptr, 4}) == pair_view_fault::device, "another device");
  for (auto fault : {pair_view_fault::none, pair_view_fault::kind, pair_view_fault::capacity,
                     pair_view_fault::length, pair_view_fault::maps, pair_view_fault::context,
                     pair_view_fault::device}) {
    require(interop::pair_view_fault_name(fault)[0] != '\0', "every fault has a name");
  }
}

// session.hpp's process retainer must be available to noexcept failure
// callbacks even when its first use occurs during allocation exhaustion.
void process_retainer_first_use_needs_no_allocation() {
  fail_allocations = true;
  interop::retain_device_lease(nullptr, {});
  fail_allocations = false;
  require(interop::retained_device_leases().size() == 0,
          "first-use shared retention accepts an empty ticket without allocating");
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view{argv[1]} == "--retainer-first-use") {
    const std::pair<const char*, void(*)()> cases[]{
        {"process_retainer_first_use_needs_no_allocation", process_retainer_first_use_needs_no_allocation}};
    return interop_test::run_cases(cases);
  }
  if (argc != 1) return 1;
  const std::vector<std::pair<const char*, std::function<void()>>> cases{
      {"handle_null_move_and_reset_release_exactly_once", handle_null_move_and_reset_release_exactly_once},
      {"failed_acquisition_owns_its_output", failed_acquisition_owns_its_output},
      {"success_without_output_is_internal", success_without_output_is_internal},
      {"cursor_failure_with_output_cancels_then_releases", cursor_failure_with_output_cancels_then_releases},
      {"lease_failure_with_output_is_retired", lease_failure_with_output_is_retired},
      {"failed_borrow_keeps_its_error_when_cleanup_quarantines",
       failed_borrow_keeps_its_error_when_cleanup_quarantines},
      {"done_cursor_skips_cancel", done_cursor_skips_cancel},
      {"active_cursor_cancels_before_release", active_cursor_cancels_before_release},
      {"invalid_done_observation_leaves_cursor_active", invalid_done_observation_leaves_cursor_active},
      {"failed_inspection_raises_its_status", failed_inspection_raises_its_status},
      {"cancel_failure_still_releases_cursor", cancel_failure_still_releases_cursor},
      {"cancel_failure_keeps_the_active_exception", cancel_failure_keeps_the_active_exception},
      {"explicit_lease_release_succeeds_once", explicit_lease_release_succeeds_once},
      {"explicit_lease_failure_quarantines_exact_lease", explicit_lease_failure_quarantines_exact_lease},
      {"explicit_lease_failure_without_diagnostic_names_subject",
       explicit_lease_failure_without_diagnostic_names_subject},
      {"destructor_lease_failure_keeps_the_active_exception", destructor_lease_failure_keeps_the_active_exception},
      {"reacquire_after_failed_retirement", reacquire_after_failed_retirement},
      {"moved_done_cursor_skips_cancel", moved_done_cursor_skips_cancel},
      {"cursor_move_assignment_retires_the_replaced_cursor", cursor_move_assignment_retires_the_replaced_cursor},
      {"lease_move_assignment_retires_the_replaced_lease", lease_move_assignment_retires_the_replaced_lease},
      {"operation_tables_are_copied_by_value", operation_tables_are_copied_by_value},
      {"cursor_retires_before_its_index", cursor_retires_before_its_index},
      {"lease_retires_before_its_result", lease_retires_before_its_result},
      {"failures_reach_the_engine_policy", failures_reach_the_engine_policy},
      {"retainer_keeps_leases_until_a_retry_releases_them", retainer_keeps_leases_until_a_retry_releases_them},
      {"retry_never_releases_a_lease_twice", retry_never_releases_a_lease_twice},
      {"failed_owner_release_survives_retainer_allocation_failure",
       failed_owner_release_survives_retainer_allocation_failure},
      {"failed_lease_keeps_caller_storage_until_retry_succeeds", failed_lease_keeps_caller_storage_until_retry_succeeds},
      {"successful_release_drops_keepalive_and_reuses_its_record", successful_release_drops_keepalive_and_reuses_its_record},
      {"reservation_failure_precedes_borrow_and_adoption", reservation_failure_precedes_borrow_and_adoption},
      {"successful_release_reuses_prepared_storage", successful_release_reuses_prepared_storage},
      {"failed_retirement_transfers_storage_on_move_and_reacquire", failed_retirement_transfers_storage_on_move_and_reacquire},
      {"retainer_accepts_and_retries_concurrently", retainer_accepts_and_retries_concurrently},
      {"account_retirement_keeps_pending_caller_storage_recoverable", account_retirement_keeps_pending_caller_storage_recoverable},
      {"account_forget_during_release_preserves_pending_storage", account_forget_during_release_preserves_pending_storage},
      {"accounts_retry_only_their_own_leases", accounts_retry_only_their_own_leases},
      {"account_retire_and_forget_end_its_leases", account_retire_and_forget_end_its_leases},
      {"account_release_runs_unlocked", account_release_runs_unlocked},
      {"retry_settles_only_the_leases_it_collected", retry_settles_only_the_leases_it_collected},
      {"failed_owner_release_goes_to_the_retainer", failed_owner_release_goes_to_the_retainer},
      {"pair_view_checks_name_the_first_fault", pair_view_checks_name_the_first_fault},
  };
  return interop_test::run_cases(cases);
}
