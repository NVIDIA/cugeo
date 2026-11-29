// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// KeyedSpool spill and split, and the SpoolSet relief and spill over them,
// under injected device-memory failures, on the GPU.
#include "live_stage_aggregate_fixture.hpp"

#include "api_boundary.hpp"
#include "stage_plan/stage_keyed_spool.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_spool_set.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <limits>
#include <memory>
#include <new>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr std::size_t kTableRows = 2000;
constexpr std::size_t kLargeRows = 20000;
constexpr auto kAll = std::numeric_limits<std::uint64_t>::max();
constexpr stage::KeyedSpool::Counters kCounters{&stage::Env::Hulls::merge_batched_reductions,
                                                &stage::Env::Hulls::merge_reduction_batches,
                                                &stage::Env::Hulls::merge_skipped_reductions};

// Rows [first, first + count): key id % 997 (NULL every 53rd id), the id,
// and text "t<id % 11>" (NULL every 7th id).
std::unique_ptr<::cudf::table> rows(Device& d, std::size_t first, std::size_t count) {
  std::vector<std::optional<std::int64_t>> keys;
  std::vector<std::optional<std::int64_t>> ids;
  std::vector<std::optional<std::string>> texts;
  for (auto id = first; id < first + count; ++id) {
    keys.push_back(id % 53 == 0 ? std::nullopt
                                : std::optional<std::int64_t>{static_cast<std::int64_t>(id % 997)});
    ids.emplace_back(static_cast<std::int64_t>(id));
    texts.push_back(id % 7 == 0 ? std::nullopt
                                : std::optional<std::string>{"t" + std::to_string(id % 11)});
  }
  std::vector<ColumnPtr> columns;
  columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, keys));
  columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids));
  columns.push_back(strings(d, texts));
  return std::make_unique<::cudf::table>(std::move(columns));
}

// The ids of table i: tables 0 to 9 hold kTableRows rows each; table
// kLarge holds kLargeRows.
constexpr std::size_t kLarge = 10;
std::unique_ptr<::cudf::table> table(Device& d, std::size_t i) {
  return i == kLarge ? rows(d, 10 * kTableRows, kLargeRows) : rows(d, i * kTableRows, kTableRows);
}

// An Env over a resource that counts its live bytes.
struct Harness final {
  Device& d;
  Fixture fixture;
  rmm::mr::statistics_resource_adaptor stats;
  stage::Env env;
  stage::StageRuntimeTestHooks hooks;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  explicit Harness(Device& device)
      : d{device},
        fixture{device, zone::kName, false},
        stats{rmm::mr::cuda_memory_resource{}},
        env{fixture.plan, fixture.schema, device.stream(), rmm::device_async_resource_ref{stats},
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}} {
    stage::set_stage_runtime_test_hooks(&hooks);
  }
#pragma GCC diagnostic pop
  ~Harness() { stage::set_stage_runtime_test_hooks(nullptr); }
  Harness(Harness const&) = delete;
  Harness& operator=(Harness const&) = delete;

  [[nodiscard]] std::int64_t live_bytes() {
    CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "sync");
    return stats.get_bytes_counter().value;
  }
};

// Everything a caller can observe of a spool without reading its rows.
using RangeFacts = std::tuple<std::uint32_t, std::uint64_t, std::uint64_t, std::uint64_t,
                              std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                              std::uint64_t, std::uint64_t, std::uint64_t>;
std::vector<RangeFacts> facts(stage::KeyedSpool& spool) {
  std::vector<RangeFacts> out;
  for (std::size_t r = 0; r < spool.ranges(); ++r) {
    auto const& marks = spool.marks(r);
    out.emplace_back(spool.depth(r), spool.first_hash(r), spool.last_hash(r), spool.rows(r),
                     spool.bytes(r), spool.resident_rows(r), spool.resident_bytes(r),
                     spool.resident_pieces(r), marks.held, marks.backoff, spool.split_floor(r));
  }
  return out;
}

// What a failed split keeps of a spool: each range's depth, hash bounds,
// rows, resident rows, marks and split floor.
using LogicalFacts = std::tuple<std::uint32_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t>;
std::vector<LogicalFacts> logical(stage::KeyedSpool& spool) {
  std::vector<LogicalFacts> out;
  for (std::size_t r = 0; r < spool.ranges(); ++r) {
    auto const& marks = spool.marks(r);
    out.emplace_back(spool.depth(r), spool.first_hash(r), spool.last_hash(r), spool.rows(r),
                     spool.resident_rows(r), marks.held, marks.backoff, spool.split_floor(r));
  }
  return out;
}

// The rows and bytes of the spool's spilled pieces, in all ranges or in one.
std::pair<std::uint64_t, std::uint64_t> on_host(stage::KeyedSpool& spool, std::size_t first,
                                                std::size_t last) {
  std::pair<std::uint64_t, std::uint64_t> out;
  for (auto r = first; r < last; ++r) {
    out.first += spool.rows(r) - spool.resident_rows(r);
    out.second += spool.bytes(r) - spool.resident_bytes(r);
  }
  return out;
}

// Whether two tables hold the same rows in the same order (NULL equal to
// NULL).
bool same_rows(Device& d, ::cudf::table_view a, ::cudf::table_view b) {
  if (a.num_rows() != b.num_rows() || a.num_columns() != b.num_columns()) return false;
  if (a.num_rows() == 0) return true;
  for (::cudf::size_type c = 0; c < a.num_columns(); ++c) {
    auto equal = ::cudf::binary_operation(a.column(c), b.column(c),
                                        ::cudf::binary_operator::NULL_EQUALS,
                                        ::cudf::data_type{::cudf::type_id::BOOL8}, d.stream(), d.mr());
    auto all = ::cudf::reduce(equal->view(), *::cudf::make_all_aggregation<::cudf::reduce_aggregation>(),
                            ::cudf::data_type{::cudf::type_id::BOOL8}, d.stream(), d.mr());
    if (!static_cast<::cudf::numeric_scalar<bool> const&>(*all).value(d.stream())) return false;
  }
  return true;
}

// Whether each range of `a` holds the bag of rows the same range of `b`
// holds, compared on copies: take() and restore() put every piece back as
// it was.
bool same_bags(Harness& h, stage::KeyedSpool& a, stage::KeyedSpool& b) {
  if (a.ranges() != b.ranges()) return false;
  stage::KeyedSpool::Batch const everything{kAll, kAll};
  for (std::size_t r = 0; r < a.ranges(); ++r) {
    auto x = a.take(h.env, r, r + 1, everything);
    auto y = b.take(h.env, r, r + 1, everything);
    auto const same =
        x.view().num_rows() == y.view().num_rows() &&
        (x.view().num_rows() == 0 ||
         same_rows(h.d, sorted_rows(h.d, x.view())->view(), sorted_rows(h.d, y.view())->view()));
    a.restore(std::move(x));
    b.restore(std::move(y));
    if (!same) return false;
  }
  return true;
}

// Whether the spool's ranges tile the hash space in order (the first from
// hash 0, each next one from the hash after the last's, the last to the
// largest) and each range's rows hash into it (KeyedSpool::hashes of the key
// column), checked on copies as same_bags() does.
bool well_formed(Harness& h, stage::KeyedSpool& spool) {
  auto const n = spool.ranges();
  if (n == 0 || spool.first_hash(0) != 0 || spool.last_hash(n - 1) != kAll) return false;
  for (std::size_t r = 0; r < n; ++r) {
    if (spool.first_hash(r) > spool.last_hash(r)) return false;
    // A range before the last that ends at the largest hash leaves no room
    // for its successor; checked first so that last_hash + 1 cannot wrap.
    if (r + 1 < n &&
        (spool.last_hash(r) == kAll || spool.last_hash(r) + 1 != spool.first_hash(r + 1))) {
      return false;
    }
  }
  stage::KeyedSpool::Batch const everything{kAll, kAll};
  for (std::size_t r = 0; r < n; ++r) {
    auto taken = spool.take(h.env, r, r + 1, everything);
    auto inside = true;
    if (taken.view().num_rows() != 0) {
      auto const hashes = stage::KeyedSpool::hashes(h.env, taken.view().select({0}));
      auto const [low, high] = ::cudf::minmax(hashes->view(), h.env.stream, h.env.mr);
      auto const value = [&](::cudf::scalar const& v) {
        return static_cast<::cudf::numeric_scalar<std::uint64_t> const&>(v).value(h.env.stream);
      };
      inside = value(*low) >= spool.first_hash(r) && value(*high) <= spool.last_hash(r);
    }
    spool.restore(std::move(taken));
    if (!inside) return false;
  }
  return true;
}

// Takes every piece out of the spool, one at a time, range by range.
using Pieces = std::vector<std::vector<std::unique_ptr<::cudf::table>>>;
Pieces drain(stage::Env& env, stage::KeyedSpool& spool) {
  Pieces out(spool.ranges());
  for (std::size_t r = 0; r < spool.ranges(); ++r) {
    for (;;) {
      bool more = false;
      auto piece = spool.take(env, r, r + 1, stage::KeyedSpool::Batch{1, 1}, more);
      if (piece == nullptr) break;
      out[r].push_back(std::move(piece));
    }
  }
  return out;
}

bool same_pieces(Device& d, Pieces const& a, Pieces const& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t r = 0; r < a.size(); ++r) {
    if (a[r].size() != b[r].size()) return false;
    for (std::size_t p = 0; p < a[r].size(); ++p) {
      if (!same_rows(d, a[r][p]->view(), b[r][p]->view())) return false;
    }
  }
  return true;
}

// Whether `pieces` hold exactly the rows of `tables` (as bags).
bool holds(Device& d, Pieces const& pieces, std::vector<std::size_t> const& tables) {
  std::vector<::cudf::table_view> held;
  for (auto const& range : pieces) {
    for (auto const& piece : range) held.push_back(piece->view());
  }
  std::vector<std::unique_ptr<::cudf::table>> added;
  std::vector<::cudf::table_view> want;
  for (auto const i : tables) {
    added.push_back(table(d, i));
    want.push_back(added.back()->view());
  }
  if (held.empty()) return want.empty();
  auto const all = [&](std::vector<::cudf::table_view> const& views) {
    return sorted_rows(d, ::cudf::concatenate(views, d.stream(), d.mr())->view());
  };
  return same_rows(d, all(held)->view(), all(want)->view());
}

// A spool of tables `whole` added to its one range, then split `bits` deep,
// then range `spilled` spilled (none past the last range), then tables
// `routed` added.
struct Recipe final {
  std::vector<std::size_t> whole;
  std::uint32_t bits{};
  std::size_t spilled{kAll};
  std::vector<std::size_t> routed;

  [[nodiscard]] std::vector<std::size_t> tables() const {
    auto all = whole;
    all.insert(all.end(), routed.begin(), routed.end());
    return all;
  }
};

// Table i, allocated from the harness's counted resource, so the device
// bytes a spool frees count too.
std::unique_ptr<::cudf::table> counted_table(Harness& h, std::size_t i) {
  return std::make_unique<::cudf::table>(table(h.d, i)->view(), h.env.stream, h.env.mr);
}

void build(Harness& h, stage::KeyedSpool& spool, Recipe const& recipe) {
  for (auto const i : recipe.whole) spool.add(h.env, counted_table(h, i));
  if (recipe.bits != 0) spool.split(h.env, 0, recipe.bits);
  if (recipe.spilled < spool.ranges()) {
    static_cast<void>(spool.spill(h.env, recipe.spilled, std::uint64_t{1} << 20));
  }
  for (auto const i : recipe.routed) spool.add(h.env, counted_table(h, i));
}

// What an operation writes to the host: a spill of range `range` writes its
// resident rows; a split of it writes the parts of its spilled pieces.
enum class Writes : std::uint8_t { kSpill, kSplit };

// Runs `operation` on a spool and its twin: on the spool with `inject` set,
// where it must run out of device memory, and then, as on the twin, without.
// After the failure the spool must equal the twin: piece for piece after a
// spill, with every device byte the spill allocated released and nothing
// counted spilled; range by range after a split (its rows, resident rows and
// bag of rows), with counted the parts of the range's spilled pieces it
// wrote again (each case fails past every spilled piece). After the second
// run both must be equal again in the same way and hold every added row, the
// spilled rows and bytes counted must be those the operation wrote, and once
// every piece is taken and dropped no device byte may be left.
template <class Inject, class Operation>
void unchanged(Device& d, char const* name, Recipe const& recipe, Writes writes, std::size_t range,
               Inject const& inject, Operation const& operation) {
  Harness h{d};
  stage::KeyedSpool spool{1};
  stage::KeyedSpool twin{1};
  auto const empty = h.live_bytes();
  build(h, spool, recipe);
  build(h, twin, recipe);
  auto const split = writes == Writes::kSplit;
  auto const before = h.live_bytes();
  auto const failed_before = h.env.hull.failed_spills;
  auto const counted = [&] { return std::pair{h.env.hull.spilled_rows, h.env.hull.spilled_bytes}; };
  auto const counted_before = counted();
  inject(h.hooks);
  bool ran_out = false;
  try {
    operation(h.env, spool);
  } catch (rmm::out_of_memory const&) {
    ran_out = true;
  }
  auto const consumed = h.hooks.spill_fail_at == 0 && h.hooks.spill_fail_slice == 0 &&
                        h.hooks.split_fail_at == 0;
  h.hooks = stage::StageRuntimeTestHooks{};
  ++g_checks;
  CHECK(ran_out && consumed && h.env.hull.failed_spills == failed_before + 1,
        "[%s] the injected failure did not end the operation where injected", name);
  // A failed split's re-cut pieces may pack to other sizes.
  ++g_checks;
  CHECK(split || h.live_bytes() == before,
        "[%s] %lld device bytes left by the failure, %lld before", name,
        static_cast<long long>(h.live_bytes()), static_cast<long long>(before));
  auto const rewritten =
      split ? on_host(spool, range, range + 1) : std::pair<std::uint64_t, std::uint64_t>{};
  ++g_checks;
  CHECK((split ? logical(spool) == logical(twin) : facts(spool) == facts(twin)) &&
            counted().first - counted_before.first == rewritten.first &&
            counted().second - counted_before.second == rewritten.second,
        "[%s] ranges or counts changed by the failure", name);
  ++g_checks;
  CHECK(well_formed(h, spool), "[%s] ranges or routing broken by the failure", name);
  if (split) {
    ++g_checks;
    CHECK(same_bags(h, spool, twin), "[%s] a range's rows changed by the failure", name);
  } else {
    // The pieces themselves, compared on copies: take() and restore() put
    // every piece back as it was.
    stage::KeyedSpool::Batch const everything{kAll, kAll};
    auto a = spool.take(h.env, 0, spool.ranges(), everything);
    auto b = twin.take(h.env, 0, twin.ranges(), everything);
    ++g_checks;
    CHECK(same_rows(d, a.view(), b.view()), "[%s] rows changed by the failure", name);
    spool.restore(std::move(a));
    twin.restore(std::move(b));
  }
  // A spill writes what leaves the range; a split writes again the rows its
  // spilled pieces held (their old blobs stay in the store, uncounted).
  auto const host_before = on_host(spool, 0, spool.ranges());
  auto const range_before = on_host(spool, range, range + 1);
  auto const counted_run = counted();
  operation(h.env, spool);
  auto const host_after = on_host(spool, 0, spool.ranges());
  auto const want_rows = host_after.first - host_before.first + (split ? range_before.first : 0);
  auto const want_bytes =
      host_after.second - host_before.second + (split ? range_before.second : 0);
  ++g_checks;
  CHECK(counted().first - counted_run.first == want_rows &&
            counted().second - counted_run.second == want_bytes &&
            (want_rows != 0) == (!split || range_before.first != 0),
        "[%s] counted %llu rows and %llu bytes spilled, wrote %llu and %llu", name,
        static_cast<unsigned long long>(counted().first - counted_run.first),
        static_cast<unsigned long long>(counted().second - counted_run.second),
        static_cast<unsigned long long>(want_rows), static_cast<unsigned long long>(want_bytes));
  operation(h.env, twin);
  ++g_checks;
  CHECK(well_formed(h, spool), "[%s] ranges or routing broken by the operation", name);
  ++g_checks;
  CHECK(split ? logical(spool) == logical(twin) && same_bags(h, spool, twin)
              : facts(spool) == facts(twin),
        "[%s] the operation run again differs from the twin's", name);
  auto got = drain(h.env, spool);
  auto want = drain(h.env, twin);
  ++g_checks;
  CHECK(split || same_pieces(d, got, want), "[%s] pieces differ from the twin's", name);
  auto const [left_rows, left_bytes] = on_host(spool, 0, spool.ranges());
  ++g_checks;
  CHECK(spool.rows() == 0 && left_rows == 0 && left_bytes == 0,
        "[%s] rows or bytes counted after every piece was taken", name);
  ++g_checks;
  CHECK(holds(d, got, recipe.tables()), "[%s] rows lost or repeated", name);
  auto const ranges = got.size();
  got.clear();
  want.clear();
  ++g_checks;
  CHECK(h.live_bytes() == empty, "[%s] %lld device bytes left once every piece was dropped",
        name, static_cast<long long>(h.live_bytes() - empty));
  std::printf("%s: unchanged after the failure, %zu ranges after the operation\n", name,
              ranges);
  std::fflush(stdout);
}

// Each case fails after part of its output is written, where a spill or
// split that commits as it goes would leave pieces moved.
void spill_cases(Device& d) {
  // One range of five whole tables, spilled in blobs of two tables: the
  // fourth piece fails after the first blob is on the host.
  Recipe const whole{{0, 1, 2, 3, 4}, 0, kAll, {}};
  std::uint64_t piece_bytes{};
  {
    Harness h{d};
    stage::KeyedSpool probe{1};
    build(h, probe, whole);
    piece_bytes = probe.bytes(0) / 5;
  }
  auto const pairs = piece_bytes * 5 / 2;
  unchanged(
      d, "spill of whole tables, fourth piece fails", whole, Writes::kSpill, 0,
      [](auto& hooks) { hooks.spill_fail_at = 4; },
      [&](stage::Env& env, stage::KeyedSpool& spool) {
        static_cast<void>(spool.spill(env, 0, pairs));
      });
  // Four ranges of packed pieces, one of them part of the large table:
  // the pieces before it are written as they are, then its second slice
  // fails.
  Recipe const sliced{{0, 1, 2}, 2, kAll, {3, kLarge, 4}};
  unchanged(
      d, "spill of packed pieces, a large piece's second slice fails", sliced, Writes::kSpill, 2,
      [](auto& hooks) { hooks.spill_fail_slice = 1; },
      [&](stage::Env& env, stage::KeyedSpool& spool) {
        static_cast<void>(spool.spill(env, 2, piece_bytes));
      });
  // A range of three spilled pieces, then two resident ones: the second
  // resident piece fails after the first is on the host.
  Recipe const mixed{{0, 1, 2}, 2, 1, {3, 4}};
  unchanged(
      d, "spill of a partly spilled range, second resident piece fails", mixed, Writes::kSpill,
      1,
      [](auto& hooks) { hooks.spill_fail_at = 2; },
      [&](stage::Env& env, stage::KeyedSpool& spool) {
        static_cast<void>(spool.spill(env, 1, std::uint64_t{1} << 20));
      });
}

void split_cases(Device& d) {
  // Range 1 holds three spilled pieces and two resident ones: three pieces
  // are read back, routed and spilled again before the fourth fails.
  Recipe const mixed{{0, 1, 2}, 2, 1, {3, 4}};
  unchanged(
      d, "split of a partly spilled range, fourth piece fails", mixed, Writes::kSplit, 1,
      [](auto& hooks) { hooks.split_fail_at = 4; },
      [](stage::Env& env, stage::KeyedSpool& spool) {
        spool.split(env, 1, 3);
      });
  // One range of five whole tables, split 3 bits deep: the third fails.
  Recipe const whole{{0, 1, 2, 3, 4}, 0, kAll, {}};
  unchanged(
      d, "split of whole tables, third piece fails", whole, Writes::kSplit, 0,
      [](auto& hooks) { hooks.split_fail_at = 3; },
      [](stage::Env& env, stage::KeyedSpool& spool) {
        spool.split(env, 0, 3);
      });
  // One range of five whole tables, split 1 bit deep: the second fails.
  unchanged(
      d, "split of whole tables one bit deep, second piece fails", whole, Writes::kSplit, 0,
      [](auto& hooks) { hooks.split_fail_at = 2; },
      [](stage::Env& env, stage::KeyedSpool& spool) {
        spool.split(env, 0, 1);
      });
}

// SpoolSet::finish_step over a range past the range limit (16 KiB) whose
// split runs out of device memory: the range spills and is split from the
// host.
void finish_step_past_a_failed_split(Device& d) {
  Harness h{d};
  stage::KeyedSpool spool{1};
  Recipe const recipe{{0, 1, 2, 3}, 0, kAll, {}};
  build(h, spool, recipe);
  stage::SpoolSet set{{&spool}, 4};
  h.hooks.hull_range_bytes = 1;
  h.hooks.hull_bytes_floor = 16 << 10;
  h.hooks.split_fail_at = 1;
  auto const step = set.finish_step(h.env, 0);
  auto const reached = h.hooks.split_fail_at == 0;
  h.hooks = stage::StageRuntimeTestHooks{};
  ++g_checks;
  CHECK(reached && h.env.hull.failed_spills == 1 && spool.ranges() > 1 &&
            spool.resident_bytes() == 0 && step.last >= 1,
        "[finish step past a failed split] failure reached %d, %llu failed spills, %zu ranges, "
        "%llu bytes resident",
        reached, static_cast<unsigned long long>(h.env.hull.failed_spills), spool.ranges(),
        static_cast<unsigned long long>(spool.resident_bytes()));
  ++g_checks;
  CHECK(holds(d, drain(h.env, spool), recipe.tables()),
        "[finish step past a failed split] rows lost or repeated");
  std::printf("finish step past a failed split: spilled, then split into %zu ranges\n",
              spool.ranges());
  std::fflush(stdout);
}

// SpoolSet::finish_step over a range past the range limit (16 KiB) whose
// split runs out of device memory and whose spill then fails in one spool:
// the step tries no second split, so every spool keeps its one range, each
// spool whose spill ran spilled it and the failed one's stays resident. One
// spool fails its first piece; of two spools, the second fails its first
// piece after the first spool's four are on the host; one spool fails the
// second slice of its first piece, which the spill cuts in blobs of the
// test hooks' range limit (StageRuntimeTestHooks::hull_range_bytes sizes
// the spill blobs).
void finish_step_past_a_failed_spill(Device& d) {
  struct Case final {
    char const* name;
    std::vector<Recipe> recipes;
    std::uint64_t spill_fail_at{};
    std::uint64_t spill_fail_slice{};
  };
  Recipe const four{{0, 1, 2, 3}, 0, kAll, {}};
  Recipe const two{{5, 6}, 0, kAll, {}};
  for (auto const& c : {Case{"one spool", {four}, 1}, Case{"two spools", {four, two}, 5},
                        Case{"one spool, a later slice", {four}, 0, 1}}) {
    Harness h{d};
    std::vector<std::unique_ptr<stage::KeyedSpool>> spools;
    std::vector<stage::KeyedSpool*> members;
    for (auto const& recipe : c.recipes) {
      spools.push_back(std::make_unique<stage::KeyedSpool>(1));
      build(h, *spools.back(), recipe);
      members.push_back(spools.back().get());
    }
    auto const failing = spools.back().get();
    auto const before = facts(*failing);
    stage::SpoolSet set{members, 4};
    h.hooks.hull_range_bytes = 1;
    h.hooks.hull_bytes_floor = 16 << 10;
    h.hooks.split_fail_at = 1;
    h.hooks.spill_fail_at = c.spill_fail_at;
    h.hooks.spill_fail_slice = c.spill_fail_slice;
    auto const step = set.finish_step(h.env, 0);
    auto const reached =
        h.hooks.split_fail_at == 0 && h.hooks.spill_fail_at == 0 && h.hooks.spill_fail_slice == 0;
    h.hooks = stage::StageRuntimeTestHooks{};
    auto unsplit = true;
    auto spilled = true;
    for (auto const& spool : spools) {
      unsplit = unsplit && spool->ranges() == 1;
      if (spool.get() != failing) spilled = spilled && spool->resident_bytes() == 0;
    }
    ++g_checks;
    CHECK(reached && h.env.hull.failed_spills == 2 && unsplit && spilled &&
              facts(*failing) == before && step.last == 1,
          "[finish step past a failed spill, %s] failure reached %d, %llu failed spills, "
          "unsplit %d, the others spilled %d",
          c.name, reached, static_cast<unsigned long long>(h.env.hull.failed_spills), unsplit,
          spilled);
    for (std::size_t i = 0; i < spools.size(); ++i) {
      ++g_checks;
      CHECK(holds(d, drain(h.env, *spools[i]), c.recipes[i].tables()),
            "[finish step past a failed spill, %s] rows lost or repeated in spool %zu", c.name, i);
    }
    std::printf("finish step past a failed spill, %s: unsplit\n", c.name);
    std::fflush(stdout);
  }
}

// Relief (with headroom to spare) over four ranges past the range limit
// (16 KiB): it re-splits every range, so each ends within the limit or can
// be split no further (under its split floor, kMaximumDepth deep, or under
// two rows).
void relief_resplits_every_range(Device& d) {
  Harness h{d};
  stage::KeyedSpool spool{1};
  Recipe const recipe{{0, 1, 2}, 2, kAll, {3}};
  build(h, spool, recipe);
  stage::SpoolSet set{{&spool}, 4};
  constexpr std::uint64_t kLimit = 16 << 10;
  h.hooks.hull_range_bytes = 1;
  h.hooks.hull_bytes_floor = kLimit;
  set.relieve(h.env, 0);
  h.hooks = stage::StageRuntimeTestHooks{};
  std::size_t over = 0;
  for (std::size_t r = 0; r < spool.ranges(); ++r) {
    auto const bytes = spool.bytes(r);
    if (bytes > kLimit && bytes >= spool.split_floor(r) &&
        spool.depth(r) < stage::KeyedSpool::kMaximumDepth && spool.rows(r) >= 2) {
      ++over;
    }
  }
  ++g_checks;
  auto const host = on_host(spool, 0, spool.ranges());
  CHECK(spool.ranges() > 8 && over == 0 && host.first == 0,
        "[relief re-split] %zu of %zu ranges past the limit, %llu rows spilled", over,
        spool.ranges(), static_cast<unsigned long long>(host.first));
  ++g_checks;
  CHECK(well_formed(h, spool), "[relief re-split] ranges or routing broken");
  ++g_checks;
  CHECK(holds(d, drain(h.env, spool), recipe.tables()), "[relief re-split] rows lost or repeated");
  std::printf("relief re-split four ranges into %zu\n", spool.ranges());
  std::fflush(stdout);
}

// SpoolSet::spill_at_least of one byte over four resident ranges whose last
// range's spill runs out of device memory: the range before it spills, and
// the others stay as they were.
void bounded_spill_past_a_failure(Device& d) {
  Harness h{d};
  stage::KeyedSpool spool{1};
  Recipe const recipe{{0, 1, 2}, 2, kAll, {3}};
  build(h, spool, recipe);
  stage::SpoolSet set{{&spool}, 4};
  auto const before = facts(spool);
  auto const resident = spool.resident_bytes();
  auto const third = spool.resident_bytes(2);
  h.hooks.spill_fail_pieces = 1;
  auto const freed = set.spill_at_least(h.env, 1);
  auto const reached = h.hooks.spill_fail_pieces == 0;
  h.hooks = stage::StageRuntimeTestHooks{};
  auto const after = facts(spool);
  ++g_checks;
  CHECK(reached && h.env.hull.failed_spills == 1 && freed == third && third != 0 &&
            resident - spool.resident_bytes() == freed && spool.resident_rows(2) == 0 &&
            after.size() == 4 && after[0] == before[0] && after[1] == before[1] &&
            after[3] == before[3],
        "[bounded spill past a failure] failure reached %d, %llu failed spills, freed %llu, range "
        "2 held %llu",
        reached, static_cast<unsigned long long>(h.env.hull.failed_spills),
        static_cast<unsigned long long>(freed), static_cast<unsigned long long>(third));
  ++g_checks;
  CHECK(holds(d, drain(h.env, spool), recipe.tables()),
        "[bounded spill past a failure] rows lost or repeated");
  std::printf("spill_at_least of one byte past a failed range: %llu bytes left the device\n",
              static_cast<unsigned long long>(freed));
  std::fflush(stdout);
}

// SpoolSet::spill_at_least of exactly what it asks over four resident
// ranges: 0 bytes spill nothing, and the last range's resident bytes spill
// that range alone.
void exact_spill_requests(Device& d) {
  Harness h{d};
  stage::KeyedSpool spool{1};
  Recipe const recipe{{0, 1, 2}, 2, kAll, {3}};
  build(h, spool, recipe);
  stage::SpoolSet set{{&spool}, 4};
  auto const before = facts(spool);
  auto const none = set.spill_at_least(h.env, 0);
  ++g_checks;
  CHECK(none == 0 && facts(spool) == before, "[exact spill request] 0 bytes freed %llu",
        static_cast<unsigned long long>(none));
  auto const last = spool.resident_bytes(3);
  auto const freed = set.spill_at_least(h.env, last);
  auto const after = facts(spool);
  ++g_checks;
  CHECK(last != 0 && freed == last && spool.resident_rows(3) == 0 && after[0] == before[0] &&
            after[1] == before[1] && after[2] == before[2],
        "[exact spill request] asked %llu, freed %llu", static_cast<unsigned long long>(last),
        static_cast<unsigned long long>(freed));
  ++g_checks;
  CHECK(holds(d, drain(h.env, spool), recipe.tables()), "[exact spill request] rows lost");
  std::printf("spill_at_least of exactly the last range's %llu bytes: that range alone\n",
              static_cast<unsigned long long>(last));
  std::fflush(stdout);
}

// SpoolSet::spill_at_least of one byte over 64 resident ranges whose every
// spill but the first range's runs out of device memory: it tries each range
// in turn from the last, the first range spills, and the others stay as they
// were.
void spill_past_many_failures(Device& d) {
  Harness h{d};
  stage::KeyedSpool spool{1};
  Recipe const recipe{{0, 1, 2}, 6, kAll, {3}};
  build(h, spool, recipe);
  stage::SpoolSet set{{&spool}, 4};
  auto const before = facts(spool);
  auto const resident = spool.resident_bytes();
  auto const first = spool.resident_bytes(0);
  auto every = spool.ranges() == 64;
  for (std::size_t r = 0; r < spool.ranges(); ++r) every = every && spool.resident_rows(r) != 0;
  h.hooks.spill_fail_pieces = 63;
  auto const freed = set.spill_at_least(h.env, 1);
  auto const reached = h.hooks.spill_fail_pieces == 0;
  h.hooks = stage::StageRuntimeTestHooks{};
  auto const after = facts(spool);
  auto others = after.size() == before.size();
  for (std::size_t r = 1; others && r < after.size(); ++r) others = after[r] == before[r];
  ++g_checks;
  CHECK(every && reached && h.env.hull.failed_spills == 63 && freed == first && first != 0 &&
            resident - spool.resident_bytes() == freed && spool.resident_rows(0) == 0 && others,
        "[spill past many failures] 64 resident ranges %d, failure reached %d, %llu failed "
        "spills, freed %llu, range 0 held %llu, others unchanged %d",
        every, reached, static_cast<unsigned long long>(h.env.hull.failed_spills),
        static_cast<unsigned long long>(freed), static_cast<unsigned long long>(first), others);
  ++g_checks;
  CHECK(holds(d, drain(h.env, spool), recipe.tables()),
        "[spill past many failures] rows lost or repeated");
  std::printf("spill_at_least of one byte past 63 failed ranges: %llu bytes left the device\n",
              static_cast<unsigned long long>(freed));
  std::fflush(stdout);
}

// SpoolSet::spill_at_least of exactly the last range's resident bytes, over
// four resident ranges whose owner's reduction before the spill keeps half
// of each range's rows: the bytes the reduction freed count, so that range
// alone is reduced and spills.
void spill_counts_the_reduction(Device& d) {
  Harness h{d};
  stage::KeyedSpool spool{1};
  Recipe const recipe{{0, 1, 2}, 2, kAll, {3}};
  build(h, spool, recipe);
  std::vector<std::pair<std::size_t, std::size_t>> calls;
  std::uint64_t reduced{};
  auto const reduce = [&](stage::Env& env, std::size_t first, std::size_t last) {
    calls.emplace_back(first, last);
    for (auto r = first; r < last; ++r) {
      auto const kept = spool.reduce_resident(
          env, {r},
          [](stage::Env& e, ::cudf::table_view rows) {
            return std::make_unique<::cudf::table>(
                ::cudf::slice(rows, {0, rows.num_rows() / 2}).front(), e.stream, e.mr);
          },
          kCounters);
      CHECK(kept.has_value(), "[spill counts the reduction] reduction refused");
      reduced += spool.resident_bytes(r);
    }
  };
  stage::SpoolSet set{{&spool}, 4, reduce};
  auto const before = facts(spool);
  auto const last = spool.resident_bytes(3);
  auto const last_rows = spool.resident_rows(3);
  auto const freed = set.spill_at_least(h.env, last);
  auto const after = facts(spool);
  ++g_checks;
  CHECK(calls.size() == 1 && calls.front() == std::make_pair(std::size_t{3}, std::size_t{4}) &&
            reduced != 0 && reduced < last && freed == last && spool.resident_rows(3) == 0 &&
            spool.rows(3) == last_rows / 2 && after.size() == 4 && after[0] == before[0] &&
            after[1] == before[1] && after[2] == before[2],
        "[spill counts the reduction] %zu reductions, asked %llu, reduced to %llu, freed %llu",
        calls.size(), static_cast<unsigned long long>(last),
        static_cast<unsigned long long>(reduced), static_cast<unsigned long long>(freed));
  std::printf("spill_at_least of the last range's %llu bytes, reduced to %llu: that range alone\n",
              static_cast<unsigned long long>(last), static_cast<unsigned long long>(reduced));
  std::fflush(stdout);
}

// A partition of two spools (a set's), failing in the second after the
// first is split: both spools hold the ranges and rows they held, rows
// staged in the first before it hold after it, and no device byte is left
// once their pieces are taken and dropped.
void partition_case(Device& d) {
  Harness h{d};
  stage::KeyedSpool first{1};
  stage::KeyedSpool second{1};
  stage::KeyedSpool first_twin{1};
  stage::KeyedSpool second_twin{1};
  auto const empty = h.live_bytes();
  Recipe const a{{0, 1, 2}, 0, kAll, {}};
  Recipe const b{{5, 6}, 0, kAll, {}};
  build(h, first, a);
  build(h, second, b);
  build(h, first_twin, a);
  build(h, second_twin, b);
  stage::SpoolSet set{{&first, &second}, 4};
  stage::SpoolSet twins{{&first_twin, &second_twin}, 4};
  auto extra = counted_table(h, 7);
  auto staged = first.stage(h.env, *extra);
  h.hooks.hull_partition_bits = 2;
  // The first spool's three pieces split, then the second's first fails.
  h.hooks.split_fail_at = 4;
  bool ran_out = false;
  try {
    set.partition(h.env, first.resident_bytes() + second.resident_bytes());
  } catch (rmm::out_of_memory const&) {
    ran_out = true;
  }
  auto const reached = h.hooks.split_fail_at == 0;
  h.hooks.split_fail_at = 0;
  ++g_checks;
  CHECK(ran_out && reached, "[partition] failure %d, reached %d", ran_out, reached);
  auto staged_held = true;
  try {
    first.hold(std::move(staged), std::move(extra));
  } catch (cugeo::geometry::cudf::detail::StatusError const&) {
    staged_held = false;
  }
  first_twin.add(h.env, counted_table(h, 7));
  ++g_checks;
  CHECK(staged_held, "[partition] rows staged before the failure refused after it");
  ++g_checks;
  CHECK(logical(first) == logical(first_twin) && logical(second) == logical(second_twin) &&
            same_bags(h, first, first_twin) && same_bags(h, second, second_twin) &&
            !set.partitioned(),
        "[partition] a spool's ranges or rows changed by the failure");
  set.partition(h.env, first.resident_bytes() + second.resident_bytes());
  twins.partition(h.env, first_twin.resident_bytes() + second_twin.resident_bytes());
  h.hooks.hull_partition_bits = 0;
  ++g_checks;
  CHECK(set.partitioned() && first.ranges() == 4 && logical(first) == logical(first_twin) &&
            logical(second) == logical(second_twin) && same_bags(h, first, first_twin) &&
            same_bags(h, second, second_twin),
        "[partition] the partition run again differs from the twins'");
  ++g_checks;
  CHECK(well_formed(h, first) && well_formed(h, second), "[partition] ranges or routing broken");
  ++g_checks;
  CHECK(holds(d, drain(h.env, first), {0, 1, 2, 7}) && holds(d, drain(h.env, second), b.tables()),
        "[partition] rows lost or repeated");
  static_cast<void>(drain(h.env, first_twin));
  static_cast<void>(drain(h.env, second_twin));
  ++g_checks;
  CHECK(h.live_bytes() == empty, "[partition] %lld device bytes left once every piece was dropped",
        static_cast<long long>(h.live_bytes() - empty));
  std::printf("partition of two spools, the second failing: both unchanged\n");
  std::fflush(stdout);
}

// SpoolSet::spill_at_least whose first spill or whose partition runs out of
// device memory: what failed stays as it was, everything else spills, and
// nothing escapes. Over four resident ranges of one spool, the first range
// fails; over two such spools, the first spool's first range fails and the
// second spool's still spills; over one unpartitioned spool, the partition
// fails and the state spills as one range.
void spill_past_a_failure(Device& d) {
  struct Case final {
    char const* name;
    std::vector<Recipe> recipes;
    bool partition_fails{};
  };
  Recipe const four{{0, 1, 2}, 2, kAll, {3}};
  Recipe const four_more{{5, 6}, 2, kAll, {7}};
  Recipe const one{{0, 1, 2, 3}, 0, kAll, {}};
  for (auto const& c : {Case{"a failed range", {four}},
                        Case{"a failed range of another spool", {four, four_more}},
                        Case{"a failed partition", {one}, true}}) {
    Harness h{d};
    std::vector<std::unique_ptr<stage::KeyedSpool>> spools;
    std::vector<stage::KeyedSpool*> members;
    std::uint64_t resident{};
    for (auto const& recipe : c.recipes) {
      spools.push_back(std::make_unique<stage::KeyedSpool>(1));
      build(h, *spools.back(), recipe);
      members.push_back(spools.back().get());
      resident += spools.back()->resident_bytes();
    }
    stage::SpoolSet set{members, 4};
    auto const failed_first = facts(*spools.front()).front();
    if (c.partition_fails) {
      h.hooks.hull_partition_bits = 2;
      h.hooks.split_fail_at = 1;
    } else {
      h.hooks.spill_fail_pieces = 1;
    }
    std::uint64_t freed{};
    bool escaped = false;
    try {
      freed = set.spill_at_least(h.env, kAll);
    } catch (rmm::out_of_memory const&) {
      escaped = true;
    }
    auto const reached = h.hooks.spill_fail_pieces == 0 && h.hooks.split_fail_at == 0;
    h.hooks = stage::StageRuntimeTestHooks{};
    // What stays resident: the failed first range of the first spool, or
    // nothing when only the partition failed.
    auto const kept = c.partition_fails ? 0 : spools.front()->resident_bytes(0);
    std::uint64_t left{};
    for (auto const& spool : spools) left += spool->resident_bytes();
    ++g_checks;
    CHECK(!escaped && reached && h.env.hull.failed_spills == 1,
          "[spill past %s] escaped %d, failure reached %d, %llu failed spills", c.name, escaped,
          reached, static_cast<unsigned long long>(h.env.hull.failed_spills));
    ++g_checks;
    CHECK(left == kept && freed == resident - kept && freed != 0 &&
              (c.partition_fails ? !set.partitioned() && spools.front()->ranges() == 1
                                 : facts(*spools.front()).front() == failed_first),
          "[spill past %s] freed %llu of %llu, %llu resident, %llu in the failed range", c.name,
          static_cast<unsigned long long>(freed), static_cast<unsigned long long>(resident),
          static_cast<unsigned long long>(left), static_cast<unsigned long long>(kept));
    for (std::size_t i = 0; i < spools.size(); ++i) {
      ++g_checks;
      CHECK(holds(d, drain(h.env, *spools[i]), c.recipes[i].tables()),
            "[spill past %s] rows lost or repeated in spool %zu", c.name, i);
    }
    std::printf("spill_at_least past %s: %llu bytes left the device\n", c.name,
                static_cast<unsigned long long>(freed));
    std::fflush(stdout);
  }
}

// The owner's reduction before a spill, refused past the spatial SDK's
// capacity (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED): the ranges spill unreduced. Any other
// error, such as a value out of range, is the owner's to raise: it leaves
// spill_at_least before anything spills.
void reducer_errors(Device& d) {
  for (cugeo_geometry_cudf_status const status : {CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE}) {
    Harness h{d};
    stage::KeyedSpool spool{1};
    Recipe const recipe{{0, 1, 2}, 2, kAll, {3}};
    build(h, spool, recipe);
    std::uint64_t calls{};
    auto const reduce = [&](stage::Env&, std::size_t, std::size_t) {
      ++calls;
      throw cugeo::geometry::cudf::detail::StatusError(status, "injected reduction error");
    };
    stage::SpoolSet set{{&spool}, 4, reduce};
    auto const before = facts(spool);
    auto const resident = spool.resident_bytes();
    std::uint64_t freed{};
    cugeo_geometry_cudf_status raised = CUGEO_GEOMETRY_CUDF_SUCCESS;
    try {
      freed = set.spill_at_least(h.env, kAll);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      raised = error.status();
    }
    auto const refused = status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    ++g_checks;
    CHECK(calls == 1 &&
              (refused ? raised == CUGEO_GEOMETRY_CUDF_SUCCESS && freed == resident &&
                             spool.resident_bytes() == 0
                       : raised == status && facts(spool) == before),
          "[reducer error %d] raised %d after %llu calls, freed %llu of %llu",
          static_cast<int>(status), static_cast<int>(raised),
          static_cast<unsigned long long>(calls), static_cast<unsigned long long>(freed),
          static_cast<unsigned long long>(resident));
    ++g_checks;
    CHECK(holds(d, drain(h.env, spool), recipe.tables()),
          "[reducer error %d] rows lost or repeated", static_cast<int>(status));
    std::printf("reducer error %d: %s\n", static_cast<int>(status),
                refused ? "the ranges spilled unreduced" : "raised, nothing spilled");
    std::fflush(stdout);
  }
}

// Relief under no device headroom whose partition (forced by the test hooks,
// or due by the state's size) or re-split of an oversized range runs out of
// device memory: relief still spills.
void relief_past_a_failed_split(Device& d) {
  struct Case final {
    char const* name;
    Recipe recipe;
    // The range limit (16 KiB: every range of these recipes is past it), or
    // the forced partition.
    bool limited{};
    bool forced{};
  };
  for (auto const& c : {Case{"re-split", {{0, 1, 2}, 2, kAll, {3}}, true, false},
                        Case{"partition", {{0, 1, 2, 3}, 0, kAll, {}}, false, false},
                        Case{"forced partition", {{0, 1, 2, 3}, 0, kAll, {}}, false, true}}) {
    Harness h{d};
    stage::KeyedSpool spool{1};
    build(h, spool, c.recipe);
    stage::SpoolSet set{{&spool}, 4};
    auto const ranges = spool.ranges();
    auto const resident = spool.resident_bytes();
    h.hooks.hull_device_headroom = 1;
    h.hooks.hull_bytes_floor = 16 << 10;
    if (c.limited) h.hooks.hull_range_bytes = 1;
    if (c.forced) h.hooks.hull_partition_bits = 2;
    h.hooks.split_fail_at = 1;
    set.relieve(h.env, 0);
    auto const reached = h.hooks.split_fail_at == 0;
    h.hooks = stage::StageRuntimeTestHooks{};
    std::uint64_t spilled_ranges = 0;
    for (std::size_t r = 0; r < spool.ranges(); ++r) {
      spilled_ranges += spool.resident_rows(r) == 0 && spool.rows(r) != 0 ? 1 : 0;
    }
    ++g_checks;
    CHECK(reached && spool.resident_bytes() < resident && spilled_ranges != 0,
          "[relief past a failed %s] failure reached %d, %llu of %llu bytes resident, ranges "
          "%zu -> %zu",
          c.name, reached, static_cast<unsigned long long>(spool.resident_bytes()),
          static_cast<unsigned long long>(resident), ranges, spool.ranges());
    auto const got = drain(h.env, spool);
    ++g_checks;
    CHECK(holds(d, got, c.recipe.tables()), "[relief past a failed %s] rows lost or repeated",
          c.name);
    std::printf("relief past a failed %s: %llu of %zu ranges spilled\n", c.name,
                static_cast<unsigned long long>(spilled_ranges), spool.ranges());
    std::fflush(stdout);
  }
}

// The device peak of a forced 16-way partition of ten resident tables of
// kLargeRows rows, held in the counted resource, above the state's own bytes:
// a split routes one piece at a time and frees it once routed, so the peak
// is about one piece's routing, not a second copy of the state.
void partition_peak(Device& d) {
  Harness h{d};
  stage::KeyedSpool spool{1};
  constexpr std::size_t kTables = 10;
  for (std::size_t i = 0; i < kTables; ++i) {
    auto const rows_i = rows(d, i * kLargeRows, kLargeRows);
    spool.add(h.env, std::make_unique<::cudf::table>(rows_i->view(), h.env.stream, h.env.mr));
  }
  stage::SpoolSet set{{&spool}, 4};
  auto const resident = spool.resident_bytes();
  static_cast<void>(h.live_bytes());
  h.hooks.hull_partition_bits = 4;
  // The counters pushed count from zero: their peak is the rise above here.
  static_cast<void>(h.stats.push_counters());
  set.partition(h.env, resident);
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "sync");
  auto const bytes = h.stats.pop_counters().first;
  h.hooks = stage::StageRuntimeTestHooks{};
  auto const ratio = static_cast<double>(bytes.peak) / static_cast<double>(resident);
  std::printf("partition peak: %lld bytes above the state of %llu bytes (%.2fx), %zu ranges\n",
              static_cast<long long>(bytes.peak), static_cast<unsigned long long>(resident), ratio,
              spool.ranges());
  ++g_checks;
  CHECK(spool.ranges() == 16 && ratio < 0.5,
        "[partition peak] %.2fx of the state above it, want under 0.5x", ratio);
  ++g_checks;
  auto const drained = drain(h.env, spool);
  std::uint64_t held{};
  for (auto const& range : drained) {
    for (auto const& piece : range) held += static_cast<std::uint64_t>(piece->num_rows());
  }
  CHECK(held == kTables * kLargeRows, "[partition peak] %llu rows held",
        static_cast<unsigned long long>(held));
  std::fflush(stdout);
}

}

// A stage that fails as a host allocation, in a spool of one range and in
// one of four ranges (one spilled): every range keeps its rows, bytes and
// pieces, as its twin that was never staged, and the rows staged again hold.
void stage_host_failure(Device& d) {
  for (auto const& recipe : {Recipe{{0, 1}, 0, kAll, {}}, Recipe{{0, 1}, 2, 1, {2}}}) {
    Harness h{d};
    stage::KeyedSpool spool{1};
    stage::KeyedSpool twin{1};
    build(h, spool, recipe);
    build(h, twin, recipe);
    auto extra = counted_table(h, 3);
    h.hooks.spool_stage_host_failures = 1;
    auto threw = false;
    try {
      static_cast<void>(spool.stage(h.env, *extra));
    } catch (std::bad_alloc const&) {
      threw = true;
    }
    ++g_checks;
    CHECK(threw && h.hooks.spool_stage_host_failures == 0 && facts(spool) == facts(twin),
          "[stage host failure, %zu ranges] the spool changed (threw %d)", spool.ranges(),
          static_cast<int>(threw));
    auto staged = spool.stage(h.env, *extra);
    spool.hold(std::move(staged), std::move(extra));
    twin.add(h.env, counted_table(h, 3));
    ++g_checks;
    CHECK(facts(spool) == facts(twin) && same_bags(h, spool, twin),
          "[stage host failure, %zu ranges] staged again, the spool differs from its twin",
          spool.ranges());
  }
}

// Rows staged in halves before a split of two spools whose second spool runs
// out of device memory: the first spool's split, which fans its range out
// into more pieces than it held, is merged back, the rows stay staged for
// the same ranges, and they hold, each row once.
void hold_past_a_failed_split(Device& d) {
  Harness h{d};
  stage::KeyedSpool first{1};
  stage::KeyedSpool second{1};
  Recipe const recipe{{0}, 1, kAll, {}};
  build(h, first, recipe);
  build(h, second, Recipe{{5}, 1, kAll, {}});
  auto const ranges = first.ranges();
  auto extra = counted_table(h, 3);
  h.hooks.spool_route_rows = kTableRows - 1;
  auto staged = first.stage(h.env, *extra);
  auto const halved = h.env.hull.route_splits != 0;
  h.hooks = stage::StageRuntimeTestHooks{};
  h.hooks.split_fail_at = 2;
  auto ran_out = false;
  try {
    stage::KeyedSpool::split(h.env, {&first, &second}, 0, 1);
  } catch (rmm::out_of_memory const&) {
    ran_out = true;
  }
  auto const reached = h.hooks.split_fail_at == 0;
  h.hooks = stage::StageRuntimeTestHooks{};
  ++g_checks;
  CHECK(halved && ran_out && reached && first.ranges() == ranges,
        "[hold past a failed split] halved %d, ran out %d, failure reached %d, ranges %zu -> %zu",
        static_cast<int>(halved), static_cast<int>(ran_out), static_cast<int>(reached), ranges,
        first.ranges());
  auto held = false;
  try {
    first.hold(std::move(staged), std::move(extra));
    held = true;
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    std::printf("[hold past a failed split] hold raised status %d: %s\n",
                static_cast<int>(error.status()), error.what());
    std::fflush(stdout);
  }
  ++g_checks;
  CHECK(held, "[hold past a failed split] rows staged before the split did not hold");
  ++g_checks;
  CHECK(well_formed(h, first), "[hold past a failed split] ranges or routing broken");
  auto const got = drain(h.env, first);
  auto want = recipe.tables();
  want.push_back(3);
  ++g_checks;
  CHECK(holds(d, got, want), "[hold past a failed split] rows lost or repeated");
}

// A device resource that refuses every allocation larger than `largest`
// bytes as an exhausted pool does (rmm::out_of_memory), counting the
// refusals; it takes the others from cudaMalloc.
struct LargeAllocationsRefused final {
  std::size_t largest{};
  std::shared_ptr<std::uint64_t> refused{std::make_shared<std::uint64_t>(0)};
  rmm::mr::cuda_memory_resource upstream;

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment) {
    if (bytes > largest) {
      ++*refused;
      throw rmm::out_of_memory{"injected refusal of a large allocation"};
    }
    return rmm::device_async_resource_ref{upstream}.allocate(stream, bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream, void* pointer, std::size_t bytes,
                  std::size_t alignment) noexcept {
    rmm::device_async_resource_ref{upstream}.deallocate(stream, pointer, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment) {
    auto* pointer = allocate(::cuda::stream_ref{cudaStream_t{}}, bytes, alignment);
    CHECK(cudaStreamSynchronize(cudaStream_t{}) == cudaSuccess, "refusing resource sync");
    return pointer;
  }
  void deallocate_sync(void* pointer, std::size_t bytes, std::size_t alignment) noexcept {
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "refusing resource sync");
    deallocate(::cuda::stream_ref{cudaStream_t{}}, pointer, bytes, alignment);
  }
  friend bool operator==(LargeAllocationsRefused const& left,
                         LargeAllocationsRefused const& right) noexcept {
    return left.refused == right.refused;
  }
  friend bool operator!=(LargeAllocationsRefused const& left,
                         LargeAllocationsRefused const& right) noexcept {
    return !(left == right);
  }
  friend constexpr void get_property(LargeAllocationsRefused const&,
                                     ::cuda::mr::device_accessible) noexcept {}
};

// KeyedSpool::reduce_resident of one range past its batch, over a resource
// that refuses any allocation past the batch. The range's first rows hold
// 1 KiB text keys among short ones, so a copy sized from the piece's average
// row width passes the batch and its allocation is refused; the copy is
// taken again over half its rows, so the reduction completes, no table it
// reduces passes the batch, and the range holds every row once (the
// reduction keeps every row).
void batched_copy_past_a_failure(Device& d) {
  Harness h{d};
  constexpr std::size_t kRows = 20000;
  constexpr std::size_t kWide = 200;
  constexpr std::uint64_t kBatchBytes = std::uint64_t{64} << 10;
  std::vector<std::optional<std::string>> keys;
  std::vector<std::optional<std::int64_t>> ids;
  for (std::size_t i = 0; i < kRows; ++i) {
    keys.emplace_back(i < kWide ? std::string(1024, static_cast<char>('a' + i % 26))
                                : "k" + std::to_string(i % 997));
    ids.emplace_back(static_cast<std::int64_t>(i));
  }
  std::vector<ColumnPtr> columns;
  columns.push_back(strings(d, keys));
  columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids));
  ::cudf::table const input{std::move(columns)};
  stage::KeyedSpool spool{1};
  spool.add(h.env, std::make_unique<::cudf::table>(input.view(), h.env.stream, h.env.mr));
  LargeAllocationsRefused refuse;
  refuse.largest = kBatchBytes;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  stage::Env env{h.fixture.plan, h.fixture.schema, d.stream(),
                 rmm::device_async_resource_ref{refuse},
                 {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}};
#pragma GCC diagnostic pop
  auto const kept = spool.reduce_resident(
      env, {0},
      [](stage::Env& e, ::cudf::table_view rows) {
        return std::make_unique<::cudf::table>(rows, e.stream, e.mr);
      },
      kCounters, stage::KeyedSpool::Batch{kAll, kBatchBytes});
  ++g_checks;
  CHECK(kept.has_value() && *refuse.refused != 0 && env.hull.merge_batched_reductions != 0 &&
            kept->max_bytes <= kBatchBytes && kept->before == kRows && kept->after == kRows,
        "[batched copy past a failure] %s, %llu refusals, %llu bytes at once",
        kept.has_value() ? "reduced" : "abandoned",
        static_cast<unsigned long long>(*refuse.refused),
        static_cast<unsigned long long>(kept.has_value() ? kept->max_bytes : 0));
  auto const held = drain(h.env, spool);
  std::vector<::cudf::table_view> views;
  for (auto const& range : held) {
    for (auto const& piece : range) views.push_back(piece->view());
  }
  ++g_checks;
  CHECK(!views.empty() &&
            same_rows(d,
                      sorted_rows(d, ::cudf::concatenate(views, d.stream(), d.mr())->view())->view(),
                      sorted_rows(d, input.view())->view()),
        "[batched copy past a failure] rows lost or repeated");
  std::printf("batched copy past %llu refused allocations: reduced, at most %llu bytes at once\n",
              static_cast<unsigned long long>(*refuse.refused),
              static_cast<unsigned long long>(kept->max_bytes));
  std::fflush(stdout);
}

int main() {
  cuda_check(cuInit(0));
  Context context;
  Device device;
  spill_cases(device);
  split_cases(device);
  partition_case(device);
  stage_host_failure(device);
  hold_past_a_failed_split(device);
  spill_past_a_failure(device);
  reducer_errors(device);
  relief_past_a_failed_split(device);
  finish_step_past_a_failed_split(device);
  finish_step_past_a_failed_spill(device);
  relief_resplits_every_range(device);
  bounded_spill_past_a_failure(device);
  exact_spill_requests(device);
  spill_past_many_failures(device);
  spill_counts_the_reduction(device);
  partition_peak(device);
  batched_copy_past_a_failure(device);
  CHECK(cudaStreamSynchronize(device.raw) == cudaSuccess, "complete");
  std::printf("keyed spool failure atomicity: %d checks PASS\n", g_checks);
  return 0;
}
