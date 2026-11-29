// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Disable libcudf's pinned pool: its bookkeeping can recover an allocation
// failure internally, while a free-list insertion failure terminates.
#include "live_stage_aggregate_fixture.hpp"

#include "stage_plan/stage_merge_spool.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/reduction.hpp>
#include <cudf/stream_compaction.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <tuple>
#include <vector>

namespace {
// Global allocations left before the next one throws; negative: none fails.
thread_local long g_allocations_left = -1;
int g_failures = 0;

void* allocate(std::size_t bytes, std::size_t alignment) {
  if (g_allocations_left >= 0 && g_allocations_left-- == 0) throw std::bad_alloc{};
  void* pointer = nullptr;
  if (posix_memalign(&pointer, std::max(alignment, sizeof(void*)), std::max<std::size_t>(bytes, 1))) {
    throw std::bad_alloc{};
  }
  return pointer;
}
}

[[gnu::noinline]] void* operator new(std::size_t bytes) { return allocate(bytes, 16); }
[[gnu::noinline]] void* operator new(std::size_t bytes, std::align_val_t alignment) {
  return allocate(bytes, static_cast<std::size_t>(alignment));
}
[[gnu::noinline]] void operator delete(void* pointer) noexcept { std::free(pointer); }
[[gnu::noinline]] void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
[[gnu::noinline]] void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }

namespace {

constexpr std::size_t kTableRows = 300;
constexpr std::size_t kNever = 99;
constexpr std::uint64_t kBlobBytes = std::uint64_t{1} << 20;
constexpr auto kAll = std::numeric_limits<std::uint64_t>::max();
stage::KeyedSpool::Batch const kEverything{kAll, kAll};

std::unique_ptr<::cudf::table> table(Device& d, std::size_t i) {
  std::vector<std::optional<std::int64_t>> keys;
  std::vector<std::optional<std::int64_t>> ids;
  for (auto id = i * kTableRows; id < (i + 1) * kTableRows; ++id) {
    keys.push_back(id % 13 == 0 ? std::nullopt : std::optional<std::int64_t>{id % 97});
    ids.emplace_back(static_cast<std::int64_t>(id));
  }
  std::vector<ColumnPtr> columns;
  columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, keys));
  columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids));
  return std::make_unique<::cudf::table>(std::move(columns));
}

bool same_rows(Device& d, ::cudf::table_view a, ::cudf::table_view b) {
  if (a.num_rows() != b.num_rows() || a.num_columns() != b.num_columns()) return false;
  for (::cudf::size_type c = 0; a.num_rows() != 0 && c < a.num_columns(); ++c) {
    auto equal = ::cudf::binary_operation(a.column(c), b.column(c), ::cudf::binary_operator::NULL_EQUALS,
                                        ::cudf::data_type{::cudf::type_id::BOOL8}, d.stream(), d.mr());
    auto all = ::cudf::reduce(equal->view(), *::cudf::make_all_aggregation<::cudf::reduce_aggregation>(),
                            ::cudf::data_type{::cudf::type_id::BOOL8}, d.stream(), d.mr());
    if (!static_cast<::cudf::numeric_scalar<bool> const&>(*all).value(d.stream())) return false;
  }
  return true;
}

// Tables `tables` added to one range, the first `spilled` of them spilled to
// the host before the rest are added (kNever: none is).
struct Recipe final {
  char const* name;
  std::vector<std::size_t> tables;
  std::size_t spilled;
};

std::unique_ptr<stage::MergingSpool> build(Device& d, stage::Env& env, Recipe const& recipe) {
  auto spool = std::make_unique<stage::MergingSpool>(
      1,
      [](stage::Env& e, ::cudf::table_view rows) {
        return std::make_unique<::cudf::table>(rows, e.stream, e.mr);
      },
      true);
  for (std::size_t k = 0; k < recipe.tables.size(); ++k) {
    spool->add(env, table(d, recipe.tables[k]));
    if (k + 1 == recipe.spilled) static_cast<void>(spool->spool().spill(env, 0, kBlobBytes));
  }
  return spool;
}

// What a caller can observe of the spool: per range, its rows, bytes, resident
// rows, resident bytes and resident pieces; then each piece taken one at a
// time (which empties the spool).
struct Observed final {
  std::vector<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t>>
      counts;
  std::vector<std::unique_ptr<::cudf::table>> pieces;
};

Observed observe(stage::Env& env, stage::KeyedSpool& spool) {
  Observed out;
  for (std::size_t r = 0; r < spool.ranges(); ++r) {
    out.counts.emplace_back(spool.rows(r), spool.bytes(r), spool.resident_rows(r),
                            spool.resident_bytes(r), spool.resident_pieces(r));
  }
  for (std::size_t r = 0; r < spool.ranges(); ++r) {
    for (;;) {
      bool more = false;
      auto piece = spool.take(env, r, r + 1, stage::KeyedSpool::Batch{1, 1}, more);
      if (piece == nullptr) break;
      out.pieces.push_back(std::move(piece));
    }
  }
  return out;
}

bool same(Device& d, Observed const& a, Observed const& b) {
  if (a.counts != b.counts || a.pieces.size() != b.pieces.size()) return false;
  for (std::size_t p = 0; p < a.pieces.size(); ++p) {
    if (!same_rows(d, a.pieces[p]->view(), b.pieces[p]->view())) return false;
  }
  return true;
}

// Runs `operation` on a freshly built spool with its n-th host allocation
// failing, for n = 0, 1, ... until it completes. `operation` calls arm(n)
// right before the call under test, and puts back what that call did not.
using Operation = std::function<void(stage::Env&, stage::MergingSpool&, long)>;

void arm(long n) { g_allocations_left = n; }

void raw_first_piece(Device& d, stage::Env& env) {
  stage::StageRuntimeTestHooks hooks;
  hooks.merge_rows = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::MergingSpool spool(1, [](stage::Env& e, ::cudf::table_view rows) {
    return ::cudf::distinct(rows, {0}, ::cudf::duplicate_keep_option::KEEP_ANY,
                          ::cudf::null_equality::EQUAL, ::cudf::nan_equality::ALL_EQUAL,
                          e.stream, e.mr);
  }, false);
  auto const values = [&](std::size_t count) {
    std::vector<ColumnPtr> columns;
    columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64},
        std::vector<std::optional<std::int64_t>>(count, 42)));
    return std::make_unique<::cudf::table>(std::move(columns));
  };
  spool.add(env, values(kTableRows));
  CHECK(spool.spool().rows(0) == 1, "one raw piece was retained without reduction");
  auto result = spool.finish_rows(env, 0, 1, kEverything, true);
  CHECK(result != nullptr && same_rows(d, result->view(), values(1)->view()),
        "one raw piece changed its distinct key");
  stage::set_stage_runtime_test_hooks(nullptr);
  ++g_checks;
}

void sweep(Device& d, stage::Env& env, char const* name, Recipe const& recipe,
           Operation const& operation) {
  auto const want = observe(env, build(d, env, recipe)->spool());
  for (long n = 0;; ++n) {
    CHECK(n < 4000, "[%s %s] the call never completed", name, recipe.name);
    auto spool = build(d, env, recipe);
    auto failed = false;
    try {
      operation(env, *spool, n);
    } catch (std::bad_alloc const&) {
      failed = true;
    }
    auto const left = g_allocations_left;
    g_allocations_left = -1;
    CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "sync");
    ++g_checks;
    CHECK(failed == (left < 0), "[%s %s, allocation %ld] a failure was swallowed", name,
          recipe.name, n);
    if (!failed) {
      CHECK(n > 0, "[%s %s] no host allocation to fail", name, recipe.name);
      return;
    }
    ++g_failures;
    CHECK(same(d, observe(env, spool->spool()), want),
          "[%s %s, allocation %ld] the spool differs from its twin", name, recipe.name, n);
  }
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  Device device;
  Fixture fixture{device, zone::kName, false};
  auto& env = fixture.env;
  raw_first_piece(device, env);
  Recipe const resident{"one resident piece", {0}, kNever};
  Recipe const resident_two{"two resident pieces", {0, 1}, kNever};
  Recipe const spilled{"one spilled piece", {0}, 1};
  Recipe const mixed{"a spilled and a resident piece", {0, 1}, 1};

  auto const release = [](stage::Env& e, stage::MergingSpool& s, long n) {
    auto taken = s.spool().take(e, 0, 1, kEverything);
    try {
      arm(n);
      static_cast<void>(taken.release());
    } catch (...) {
      s.spool().restore(std::move(taken));
      throw;
    }
  };
  auto const take_rows = [](stage::Env& e, stage::MergingSpool& s, long n) {
    bool more = false;
    arm(n);
    static_cast<void>(s.spool().take(e, 0, 1, kEverything, more));
  };
  auto const take_taken = [](stage::Env& e, stage::MergingSpool& s, long n) {
    arm(n);
    static_cast<void>(s.spool().take(e, 0, 1, kEverything));
  };
  auto const finish_rows = [](stage::Env& e, stage::MergingSpool& s, long n) {
    arm(n);
    static_cast<void>(s.finish_rows(e, 0, 1, kEverything, true));
  };
  for (auto const* r : {&resident, &resident_two, &mixed}) {
    sweep(device, env, "Taken::release", *r, release);
  }
  for (auto const* r : {&resident, &resident_two, &spilled, &mixed}) {
    sweep(device, env, "take(more)", *r, take_rows);
    sweep(device, env, "take(Taken)", *r, take_taken);
    sweep(device, env, "finish_rows", *r, finish_rows);
  }
  CHECK(cudaStreamSynchronize(device.raw) == cudaSuccess, "complete");
  std::printf("keyed spool host failure: %d checks, %d injected failures PASS\n", g_checks,
              g_failures);
  return 0;
}
