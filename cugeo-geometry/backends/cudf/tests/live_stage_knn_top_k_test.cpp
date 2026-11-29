// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "sdk_fast_path_fault.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_knn_support.hpp"
#include "sdk_status_expectations.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Spec = sb::KnnTopKSpec;
using Hooks = std::function<void(stage::StageRuntimeTestHooks&)>;
// Stages a program adds over the query rows; returns the query side.
using QueryStages = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;

// trip (id, the query Point, vendor, passengers, tip) x a KNN target table.
// Only the decoded Point is read: a WKB field no decode reads binds raw.
std::uint64_t query_rows(StageProgramBuilder& b, std::uint32_t point) {
  auto fields = sb::trip_fields({trip::kId, trip::kVendor, trip::kPassengers, trip::kTip});
  fields.push_back(sb::trip_field(point));
  return b.read(sb::kTrip, sb::kTripRows, fields);
}

Spec q12(std::uint64_t k, std::uint64_t limit, bool descending) {
  Spec spec;
  spec.k = k;
  spec.limit = limit;
  spec.query_field = trip::kPickupWkb;
  spec.target_field = kTargetWkb;
  spec.keys = {trip::kId};
  spec.average_descending = descending;
  return spec;
}

// A target table supplied in row-range partitions: its 0-row descriptor
// table, which the program binds, and its partitions.
struct TargetParts final {
  char const* layout{};
  cugeo_geometry_cudf_table* empty{};
  Chunks parts;
};

Observed run_top_k(Executor& ex, KnnTables& t, char const* table, Spec const& spec,
                   bool streamed, std::uint64_t capacity, Hooks const& setup = {},
                   TargetParts* parts = nullptr, QueryStages const& query_stages = {}) {
  stage::StageRuntimeTestHooks hooks;
  hooks.knn_join_page_capacity = capacity;
  if (setup) setup(hooks);
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  auto query = query_rows(b, spec.query_field);
  if (query_stages) query = query_stages(b, query);
  auto const target = targets(b, table, true);
  b.result(sb::knn_top_k_program(b, query, target, spec));
  auto* const target_table = parts != nullptr                   ? parts->empty
                             : table == std::string_view{kTies} ? t.ties
                                                                : t.general;
  std::vector<Input> inputs{{sb::kTrip, t.base.trip}, {table, target_table}};
  auto run = ex.run(b, inputs, streamed ? &t.base.chunks : nullptr,
                    parts != nullptr ? &parts->parts : nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

std::string label_of(std::string const& name, bool streamed, std::uint64_t capacity) {
  return name + (streamed ? " streamed" : " resident") + " capacity " + std::to_string(capacity);
}

struct Expect final {
  // A frame takes the branch-and-bound at the budget-derived page capacity;
  // otherwise none does.
  bool fast{true};
  // Every frame is delivered whole (its rows fit the LIMIT): DEFAULT ran,
  // the branch-and-bound never did.
  bool whole{};
  bool streamed{true};
  // Compare with the same stages under DEFAULT.
  bool generic{true};
  // No group key repeats across the streamed chunks (no replay).
  bool disjoint{true};
  // At the budget-derived KNN page capacity, and at capacities 1 (unless
  // not `unit_pages`) and 3.
  bool budget_pages{true};
  bool small_pages{true};
  bool unit_pages{true};
  CompareOptions options{};
};

// `spec` over `table` equals oracle case `name`, and (`generic`) the same
// stages without demand terms (DEFAULT) bitwise, resident and streamed, at
// KNN page capacities 0 (`budget_pages`), 1 and 3 (`small_pages`); the
// group bound's kernel ran where it applies and never otherwise
// (path-reached guards).
void expect_top_k(Executor& ex, KnnTables& t, std::string const& name, char const* table,
                  Spec const& spec, Expect const& expect = {}) {
  for (auto const streamed : {false, true}) {
    if (streamed && !expect.streamed) continue;
    bool paged{};
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      if (capacity == 0 ? !expect.budget_pages : !expect.small_pages) continue;
      if (capacity == 1 && !expect.unit_pages) continue;
      // Every page capacity runs the same query path.
      if (std::exchange(paged, true) && router_coverage::paths_only()) break;
      auto const check = label_of(name, streamed, capacity);
      auto const bound = run_top_k(ex, t, table, spec, streamed, capacity);
      compare_knn(check, bound.run, find_case(name), expect.options);
      if (expect.generic) {
        auto generic_spec = spec;
        generic_spec.terms = false;
        auto const generic = run_top_k(ex, t, table, generic_spec, streamed, capacity);
        expect_same(check + " group bound vs DEFAULT", bound.run, generic.run, true);
      }
      auto const& hooks = bound.hooks;
      ++g_checks;
      CHECK((hooks.rewinds == 0 && hooks.replay_passes == 0) || !expect.disjoint,
            "[%s] %llu rewinds of a stream whose keys never repeat", check.c_str(),
            static_cast<unsigned long long>(hooks.rewinds));
      if (spec.limit == 0) continue;
      ++g_checks;
      if (!expect.fast) {
        CHECK(hooks.fused_fast_frames == 0, "[%s] %llu kernel frames outside the group bound",
              check.c_str(), static_cast<unsigned long long>(hooks.fused_fast_frames));
        if (expect.whole) {
          ++g_checks;
          CHECK(hooks.fused_generic_frames != 0, "[%s] no frame delivered whole", check.c_str());
        }
      } else if (capacity == 0) {
        CHECK(hooks.fused_fast_frames != 0, "[%s] no frame took the branch-and-bound",
              check.c_str());
      }
    }
  }
}


// Every case over `table` at the budget-derived KNN page capacity, or
// (`small_pages`) at page capacities 1 and 3 the LIMIT 7 cases (every k and
// order) and three more. The LIMIT shapes the branch-and-bound's paged drains:
// with per-row keys, a frame of at least LIMIT rows seeds 4 x LIMIT rows,
// then drains the survivors of the LIMIT-th seed AVG (tightened by the
// earlier frames' LIMIT-th AVG), or every row again when the seeds give no
// threshold; a smaller frame drains every row once. Over these 48 trips
// (streamed 17, 0, 13, 18) and zone_g, LIMIT 7 seeds every streamed row and
// leaves survivors only resident at k 10 and 40; k 1 LIMIT 1 ASC falls back
// from the seeds (resident, last chunk) and has streamed survivors under the
// floor; k 10 LIMIT 1 DESC has survivors in every frame; k 5 LIMIT 1000
// drains every row, LIMIT 100 and 1000 hold every row of each table (48
// trips, 43 zones), so no selection can reduce a frame and each is
// delivered whole. `Pages::merge` runs the small-page cases at capacity 3,
// and at capacity 1 only k 1 and k 5 LIMIT 7 DESC (one page per pair; the
// larger k drain the same way through more pages).
enum class Pages { budget, small, merge };

// `part` of `parts`: the cases whose index (among those `pages` runs) is
// `part` modulo `parts`.
void q12_cases(Executor& ex, KnnTables& t, char const* table, Pages pages, std::size_t part = 0,
               std::size_t parts = 1) {
  auto const small_pages = pages != Pages::budget;
  std::size_t index = 0;
  struct Order final {
    char const* name;
    bool descending;
    bool tie_descending;
  };
  {
    for (std::uint64_t const k : {1, 5, 10, 40}) {
      for (auto const order : {Order{"desc", true, false}, Order{"asc", false, false},
                               Order{"tiedesc", true, true}}) {
        for (std::uint64_t const limit : {1, 7, 100, 1000}) {
          if (order.tie_descending && limit != 7) continue;
          auto spec = q12(k, limit, order.descending);
          spec.ties = {{0, order.tie_descending}};
          auto const name = std::string{"knn_top_k_"} + table[5] + "_k" + std::to_string(k) +
                            "_l" + std::to_string(limit) + "_" + order.name;
          auto const paged = limit == 7 ||
                             (limit == 1 && k == 1 && std::string_view{order.name} == "asc") ||
                             (limit == 1 && k == 10 && std::string_view{order.name} == "desc") ||
                             (limit == 1000 && k == 5 && std::string_view{order.name} == "desc");
          if (small_pages && !paged) continue;
          if (index++ % parts != part) continue;
          Expect expect;
          expect.fast = limit <= 7;
          expect.whole = !expect.fast;
          expect.budget_pages = !small_pages;
          expect.small_pages = small_pages;
          expect.unit_pages = pages != Pages::merge || k == 1 ||
                              (k == 5 && limit == 7 && std::string_view{order.name} == "desc");
          expect_top_k(ex, t, name, table, spec, expect);
        }
      }
    }
  }
}

// One expect_top_k call of a section's list.
struct TopKCase final {
  std::string name;
  char const* table;
  Spec spec;
  Expect expect;
};

// The cases whose index is `part` modulo `parts` (the sections that share a
// list run side by side).
void expect_part(Executor& ex, KnnTables& t, std::vector<TopKCase> const& cases,
                 std::size_t part, std::size_t parts) {
  for (auto i = part; i < cases.size(); i += parts) {
    expect_top_k(ex, t, cases[i].name, cases[i].table, cases[i].spec, cases[i].expect);
  }
}

constexpr std::size_t kVariantParts = 2;
constexpr std::size_t kQ12MergeParts = 4;
constexpr std::size_t kExtremaParts = 5;

// Structurally equivalent shapes take the fast path too.
void variants(Executor& ex, KnnTables& t, std::size_t part) {
  std::vector<TopKCase> cases;
  auto const base = q12(5, 7, true);
  auto renamed = base;
  renamed.post = Spec::Post::kRename;
  renamed.first_output_id = 1100;
  cases.push_back({"knn_top_k_g_k5_l7_desc", kGeneral, renamed, {}});
  auto reordered = base;
  reordered.post = Spec::Post::kReorder;
  Expect swapped;
  swapped.options.columns = {1, 0};
  cases.push_back({"knn_top_k_g_k5_l7_desc", kGeneral, reordered, swapped});
  auto direct = base;
  direct.pre_project = false;
  cases.push_back({"knn_top_k_g_k5_l7_desc", kGeneral, direct, {}});
  auto dropoff = base;
  dropoff.query_field = trip::kDropoffWkb;
  cases.push_back({"knn_top_k_dropoff", kGeneral, dropoff, {}});
  auto composite = base;
  composite.keys = {trip::kId, trip::kPassengers};
  composite.ties = {{1, true}, {0, false}};
  cases.push_back({"knn_top_k_composite", kGeneral, composite, {}});
  // A text key repeats across chunks: resident here (see duplicates()).
  // ORDERED is PostgreSQL's float8_accum fold. TOLERANCE rounds the exact
  // sum once, so it may differ from that sequential fold in the last place,
  // but equals the generic AGGREGATE bitwise. Both compare with the oracle
  // as knn_options declares an AVG of distances.
  auto vendor = base;
  vendor.keys = {trip::kVendor};
  Expect resident;
  resident.streamed = false;
  cases.push_back({"knn_top_k_vendor", kGeneral, vendor, resident});
  vendor.aggregate = sb::AggKind::AVG;
  cases.push_back({"knn_top_k_vendor", kGeneral, vendor, resident});
  expect_part(ex, t, cases, part, kVariantParts);
}

// Plans outside the group bound's facts run DEFAULT, streamed too.
// `target_weight`: the target-column AVG and its shared index, else the tip
// key.
void generic_regions(Executor& ex, KnnTables& t, bool target_weight) {
  Expect generic;
  generic.fast = false;
  if (!target_weight) {
    auto tip = q12(5, 7, true);
    tip.keys = {trip::kTip};
    generic.options.signless_zero = {0};
    expect_top_k(ex, t, "knn_top_k_tip", kGeneral, tip, generic);
    return;
  }
  auto weight = q12(5, 7, true);
  weight.argument = kTargetW;
  expect_top_k(ex, t, "knn_top_k_avg_w", kGeneral, weight, generic);
  // Performance contract, not a result: the KNN_JOIN target frame is indexed
  // once per execution and every run shares the index
  // (backends/cudf/contracts/knn-join.md, KNN_JOIN, "Target
  // index"). Streamed at page capacity 1, the generic join runs per chunk and
  // per page.
  auto const shared = run_top_k(ex, t, kGeneral, weight, true, 1);
  compare_knn("knn_top_k_avg_w index shared", shared.run, find_case("knn_top_k_avg_w"));
  ++g_checks;
  CHECK(shared.hooks.knn_join.runs > 1 && shared.hooks.knn_join.index_preparations == 1,
        "[knn_top_k_avg_w index shared] %llu runs, %llu index preparations",
        static_cast<unsigned long long>(shared.hooks.knn_join.runs),
        static_cast<unsigned long long>(shared.hooks.knn_join.index_preparations));
}

// MAX and MIN of the distance take the fast path, pruning on MAX or MIN
// certificates.
void extrema(Executor& ex, KnnTables& t, std::size_t part) {
  std::vector<TopKCase> cases;
  auto maximum = q12(5, 7, true);
  maximum.aggregate = sb::AggKind::MAX;
  cases.push_back({"knn_top_k_max", kGeneral, maximum, {}});
  for (auto const aggregate : {sb::AggKind::MAX, sb::AggKind::MIN}) {
    auto const fn = std::string{aggregate == sb::AggKind::MAX ? "max" : "min"};
    for (auto const* table : {kGeneral, kTies}) {
      for (std::uint64_t const k : {5, 40}) {
        for (auto const descending : {true, false}) {
          auto spec = q12(k, 7, descending);
          spec.aggregate = aggregate;
          auto const name = "knn_top_k_" + fn + "_" + table[5] + "_k" + std::to_string(k) +
                            (descending ? "_desc" : "_asc");
          cases.push_back({name, table, spec, {}});
        }
      }
    }
    // A text key repeats within and across chunks: resident (see
    // duplicates()).
    for (auto const descending : {true, false}) {
      auto vendor = q12(5, 7, descending);
      vendor.aggregate = aggregate;
      vendor.keys = {trip::kVendor};
      Expect resident;
      resident.streamed = false;
      cases.push_back({"knn_top_k_" + fn + "_vendor" + (descending ? "_desc" : "_asc"),
                       kGeneral, vendor, resident});
    }
  }
  expect_part(ex, t, cases, part, kExtremaParts);
}

// Injected declines: every frame, and one frame of the stream.
void declines(Executor& ex, KnnTables& t) {
  auto const spec = q12(5, 7, true);
  auto const& expected = find_case("knn_top_k_g_k5_l7_desc");
  for (auto const streamed : {false, true}) {
    auto const all = run_top_k(ex, t, kGeneral, spec, streamed, 0, [](auto& hooks) {
      hooks.knn_top_k_decline_first = 1;
      hooks.knn_top_k_decline_count = std::numeric_limits<std::uint64_t>::max() / 2;
    });
    auto const check = label_of("decline every frame", streamed, 0);
    compare_knn(check, all.run, expected, {});
    ++g_checks;
    CHECK(all.hooks.fused_generic_frames != 0 && all.hooks.knn_top_k_declines != 0,
          "[%s] %llu generic frames, %llu declines", check.c_str(),
          static_cast<unsigned long long>(all.hooks.fused_generic_frames),
          static_cast<unsigned long long>(all.hooks.knn_top_k_declines));
  }
  auto const one = run_top_k(ex, t, kGeneral, spec, true, 0, [](auto& hooks) {
    hooks.knn_top_k_decline_first = 2;
    hooks.knn_top_k_decline_count = 1;
  });
  compare_knn("decline the second kernel attempt", one.run, expected, {});
  ++g_checks;
  CHECK(one.hooks.fused_generic_frames != 0 && one.hooks.fused_fast_frames != 0,
        "[decline one] %llu generic, %llu fast frames",
        static_cast<unsigned long long>(one.hooks.fused_generic_frames),
        static_cast<unsigned long long>(one.hooks.fused_fast_frames));
}

// DEFAULT from the first frame (the test hook) equals the oracle, including
// over keys that repeat across chunks.
void full_state(Executor& ex, KnnTables& t) {
  auto const set = [](auto& hooks) { hooks.knn_top_k_full_state = true; };
  auto vendor = q12(5, 7, true);
  vendor.keys = {trip::kVendor};
  for (auto const& [name, spec] :
       {std::pair{"knn_top_k_g_k5_l7_desc", q12(5, 7, true)},
        std::pair{"knn_top_k_g_k40_l100_asc", q12(40, 100, false)},
        std::pair{"knn_top_k_vendor", vendor}}) {
    for (auto const streamed : {false, true}) {
      auto const observed = run_top_k(ex, t, kGeneral, spec, streamed, 3, set);
      auto const check = label_of(std::string{"full state "} + name, streamed, 3);
      compare_knn(check, observed.run, find_case(name), {});
      ++g_checks;
      CHECK(observed.hooks.fused_fast_frames == 0, "[%s] fast frames", check.c_str());
    }
  }
}

// DEFAULT of a MAX with the last trip chunk's first pull refused for
// device memory: the input reclaim reaches the AGGREGATE's state,
// which spills, and the same chunk is pulled again; the result is exact. (An
// AVG's state is the ORDERED fold, which stays resident.)
void full_state_reclaim(Executor& ex, KnnTables& t) {
  auto const set = [](auto& hooks) { hooks.knn_top_k_full_state = true; };
  auto maximum = q12(5, 7, true);
  maximum.aggregate = sb::AggKind::MAX;
  auto& chunks = t.base.chunks;
  chunks.exhaust_chunk = chunks.tables.size() - 1;
  chunks.exhaust_pulls = 1;
  auto const observed = run_top_k(ex, t, kGeneral, maximum, true, 3, set);
  auto const exhausted = chunks.exhausted;
  chunks.exhaust_chunk = 0;
  chunks.exhaust_pulls = 0;
  auto const check = label_of("full state reclaim knn_top_k_max", true, 3);
  compare_knn(check, observed.run, find_case("knn_top_k_max"), {});
  ++g_checks;
  CHECK(exhausted == 1 && observed.hooks.input_reclaims == 1 &&
            observed.hooks.hull.spilled_rows != 0,
        "[%s] refused %zu, reclaims %llu, spilled %llu rows", check.c_str(), exhausted,
        static_cast<unsigned long long>(observed.hooks.input_reclaims),
        static_cast<unsigned long long>(observed.hooks.hull.spilled_rows));
}

// The group bound with the last trip chunk's first pull refused for device
// memory: the AGGREGATE holds no pair yet, so the one input reclaim frees
// memory only by releasing the key certificate's spare words; the refused
// chunk is pulled again, the branch-and-bound runs, and the result is exact.
void shortcut_reclaim(Executor& ex, KnnTables& t) {
  auto& chunks = t.base.chunks;
  chunks.exhaust_chunk = chunks.tables.size() - 1;
  chunks.exhaust_pulls = 1;
  auto const observed = run_top_k(ex, t, kGeneral, q12(5, 7, true), true, 0);
  auto const exhausted = chunks.exhausted;
  chunks.exhaust_chunk = 0;
  chunks.exhaust_pulls = 0;
  auto const check = label_of("shortcut reclaim knn_top_k_g_k5_l7_desc", true, 0);
  compare_knn(check, observed.run, find_case("knn_top_k_g_k5_l7_desc"), {});
  ++g_checks;
  CHECK(exhausted == 1 && observed.hooks.input_reclaims == 1 &&
            observed.hooks.fused_fast_frames != 0,
        "[%s] refused %zu, reclaims %llu, fast frames %llu", check.c_str(), exhausted,
        static_cast<unsigned long long>(observed.hooks.input_reclaims),
        static_cast<unsigned long long>(observed.hooks.fused_fast_frames));
}

// A text group key repeated across the chunks of a forward-only stream:
// DEFAULT from the first chunk (the stream cannot be scanned again), exact.
void duplicates(Executor& ex, KnnTables& t) {
  auto vendor = q12(5, 7, true);
  vendor.keys = {trip::kVendor};
  t.base.chunks.rewindable = false;
  auto const observed = run_top_k(ex, t, kGeneral, vendor, true, 0);
  t.base.chunks.rewindable = true;
  compare_knn("vendor forward-only", observed.run, find_case("knn_top_k_vendor"), {});
  ++g_checks;
  CHECK(observed.hooks.fused_fast_frames + observed.hooks.fused_generic_frames == 0 &&
            observed.hooks.rewinds == 0 && observed.hooks.replay_passes == 0,
        "[vendor forward-only] %llu fast, %llu generic frames, %llu rewinds",
        static_cast<unsigned long long>(observed.hooks.fused_fast_frames),
        static_cast<unsigned long long>(observed.hooks.fused_generic_frames),
        static_cast<unsigned long long>(observed.hooks.rewinds));
}

// A group key the query side projects as a constant (one group, a scalar
// column the strategy materializes for its key ids, which the
// key-disjointness certificate and the held rows' membership read): the
// group bound equals DEFAULT, resident and over a stream whose one key
// repeats in every chunk (one replay). `declined`: every branch-and-bound
// attempt is declined, so each frame's TopK comes from DEFAULT's pairs and
// no cub::DeviceTopK of the kernel runs (the memcheck entry's form; that
// call is a declared external memcheck defect).
void scalar_key(Executor& ex, KnnTables& t, bool declined) {
  constexpr std::uint32_t kGroup = 1200;
  QueryStages const constant = [](StageProgramBuilder& b, std::uint64_t query) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    return b.project(query,
                     {b.field_in(query, trip::kId), b.literal(sb::int64(false), true, sb::signed_bits(7)),
                      b.field_in(query, trip::kPickupWkb)},
                     {{trip::kId, "id", sb::int64(false)},
                      {kGroup, "g", sb::int64(false)},
                      {trip::kPickupWkb, "pickup_wkb", sb::binary(true)}});
  };
  auto spec = q12(5, 1, true);
  spec.keys = {kGroup};
  auto generic = spec;
  generic.terms = false;
  Hooks const decline = [&](stage::StageRuntimeTestHooks& hooks) {
    if (!declined) return;
    hooks.knn_top_k_decline_first = 1;
    hooks.knn_top_k_decline_count = std::numeric_limits<std::uint64_t>::max() / 2;
  };
  for (auto const streamed : {false, true}) {
    auto const check = label_of(declined ? "scalar key declined" : "scalar key", streamed, 0);
    auto const bound = run_top_k(ex, t, kGeneral, spec, streamed, 0, decline, nullptr, constant);
    auto const fallback = run_top_k(ex, t, kGeneral, generic, streamed, 0, {}, nullptr, constant);
    expect_same(check + " group bound vs DEFAULT", bound.run, fallback.run, true);
    ++g_checks;
    CHECK(bound.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && bound.run.result->rows == 1 &&
              bound.hooks.fused_fast_frames + bound.hooks.fused_generic_frames != 0 &&
              bound.hooks.replay_passes == (streamed ? 1u : 0u),
          "[%s] status %d, %llu group bound frames, %llu replay passes", check.c_str(),
          static_cast<int>(bound.run.status),
          static_cast<unsigned long long>(bound.hooks.fused_fast_frames +
                                          bound.hooks.fused_generic_frames),
          static_cast<unsigned long long>(bound.hooks.replay_passes));
  }
}

// LIMIT 0 reads no input and yields no row.
void limit_zero(Executor& ex, KnnTables& t) {
  for (auto const streamed : {false, true}) {
    auto const observed = run_top_k(ex, t, kGeneral, q12(5, 0, true), streamed, 0);
    auto const check = label_of("limit 0", streamed, 0);
    ++g_checks;
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result.has_value() &&
              observed.run.result->rows == 0,
          "[%s] status %d %s", check.c_str(), observed.run.status, observed.run.message.c_str());
    CHECK(observed.hooks.fused_fast_frames + observed.hooks.fused_generic_frames == 0,
          "[%s] frames read", check.c_str());
  }
}

void fault_injection(Executor& ex, KnnTables& t, Context const& context) {
  auto const baseline = context.spatial_owned_bytes();
  auto const& expected = find_case("knn_top_k_g_k5_l7_desc");
  for (auto const streamed : {false, true}) {
    auto const name = std::string{"faults knn top k"} + (streamed ? " streamed" : "");
    inject_every_spatial_call(
        name, 5,
        [&](std::uint64_t n) {
          auto observed = run_top_k(ex, t, kGeneral, q12(5, 7, true), streamed, 0,
                                    [n](auto& hooks) { hooks.faults.fail_spatial_call = n; });
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& run) { compare_knn(check, run, expected, {}); },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  }
  CHECK(context.spatial_owned_bytes() == baseline, "knn top k fault injection: final baseline");
}

// SDK cursor calls answered in place of the SDK while armed (the interposers
// before main): unpublished CUGEO_GEOMETRY_CUDA_CAPACITY on a page call, and
// CUGEO_GEOMETRY_CUDA_DEVICE_ERROR on the inspection that follows a one-row answer. The
// one-row answer ends the arming, so the generic composition a decline runs,
// which pages the same nearest cursor, is answered by the SDK.
namespace sdk_cursor {

enum class Kind { none, nearest, upper };

struct State final {
  Kind kind{Kind::none};
  // Every page call of `kind` up to the first at one row answers capacity;
  // else only the first call, at a page of more than one row.
  bool every_page{};
  bool spent{};
  // The inspection after a one-row capacity answer fails.
  bool failing_inspection{};
  bool inspect_next{};
  std::uint64_t capacities{};
  std::uint64_t one_row_capacities{};
  std::uint64_t inspection_errors{};
};

State state;
constexpr char kCapacityMessage[] = "page capacity";
constexpr char kInspectionFailure[] = "cursor state inspection failed";

void answer(cugeo_geometry_cuda_status status, char const* message, cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (diagnostic == nullptr) return;
  diagnostic->status = status;
  std::snprintf(diagnostic->message, sizeof(diagnostic->message), "%s", message);
}

bool refuses_page(Kind kind, std::uint64_t capacity) {
  if (state.kind != kind || state.spent) return false;
  if (!state.every_page && (state.capacities != 0 || capacity == 1)) return false;
  ++state.capacities;
  if (capacity == 1) {
    ++state.one_row_capacities;
    state.inspect_next = state.failing_inspection;
    state.spent = true;
  }
  return true;
}

bool fails_inspection(Kind kind) {
  if (state.kind != kind || !state.inspect_next) return false;
  state.inspect_next = false;
  ++state.inspection_errors;
  return true;
}

}

void sdk_statuses(Executor& ex, KnnTables& t, Context const& context, bool exhaustive) {
  using namespace sdk_fast_path_fault;
  auto const spec = q12(5, 7, true);
  auto const& expected = find_case("knn_top_k_g_k5_l7_desc");
  for (auto streamed : {false, true}) {
    for (auto const& fault : sdk_decode_fault::kFaults) {
      if (!exhaustive && fault.status != CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED &&
          fault.status != CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
      for (auto publish : {false, true}) {
        if (publish && fault.status == CUGEO_GEOMETRY_CUDA_SUCCESS) continue;
        auto const check = std::string{"KNN SDK "} + fault.name +
                           (publish ? " published" : " no output");
        {
          Armed injection{Entry::index, fault, publish};
          auto const got = run_top_k(ex, t, kGeneral, spec, streamed, 3);
          CHECK(injection.fired, "[%s] injection not reached", check.c_str());
          if (!publish && sdk_status_expectations::declines(fault.status)) {
            compare_knn(check, got.run, expected, {});
            CHECK(got.hooks.knn_top_k_declines != 0 && got.hooks.fused_generic_frames != 0,
                  "[%s] no generic frame", check.c_str());
          } else {
            auto const want = sdk_status_expectations::expected(
                fault.status, &cugeo::geometry::cudf::detail::SdkStatusMap::spatial);
            CHECK(got.run.status == want && !got.run.result,
                  "[%s] status %d want %d", check.c_str(), got.run.status, want);
          }
          ++g_checks;
        }
        compare_knn(check + " then clean",
                    run_top_k(ex, t, kGeneral, spec, streamed, 3).run, expected, {});
      }
    }
  }
  {
    struct Scenario final {
      char const* name;
      sdk_cursor::Kind cursor;
      char const* oracle;
      Spec spec;
    };
    std::vector<Scenario> const scenarios{
        {"upper cursor", sdk_cursor::Kind::upper, "knn_top_k_g_k5_l7_desc", q12(5, 7, true)},
        {"nearest cursor", sdk_cursor::Kind::nearest, "knn_top_k_g_k40_l7_asc",
         q12(40, 7, false)},
        {"nearest cursor after certificates", sdk_cursor::Kind::nearest, "knn_top_k_g_k5_l7_desc",
         q12(5, 7, true)}};
    auto const baseline = context.spatial_owned_bytes();
    auto const failure = sdk_status_expectations::expected(
        CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, &cugeo::geometry::cudf::detail::SdkStatusMap::spatial);
    for (auto const& scenario : scenarios) {
      auto const& expected = find_case(scenario.oracle);
      for (auto const streamed : {false, true}) {
        auto const arm = [&](bool every_page, bool failing_inspection) {
          CHECK(sdk_fast_path_fault::armed == nullptr, "a cursor case runs with no SDK fault armed");
          sdk_cursor::state = {};
          sdk_cursor::state.kind = scenario.cursor;
          sdk_cursor::state.every_page = every_page;
          sdk_cursor::state.failing_inspection = failing_inspection;
        };
        auto const run = [&] {
          auto observed = run_top_k(ex, t, kGeneral, scenario.spec, streamed, 0);
          sdk_cursor::state.kind = sdk_cursor::Kind::none;
          return observed;
        };
        auto const label = [&](char const* what) {
          return std::string{scenario.name} + " " + what + (streamed ? " streamed" : " resident");
        };

        arm(true, false);
        auto const declined = run();
        auto name = label("capacity at one row, inspection succeeds");
        compare_knn(name, declined.run, expected, {});
        CHECK(sdk_cursor::state.one_row_capacities != 0 && sdk_cursor::state.inspection_errors == 0 &&
                  declined.hooks.knn_top_k_declines != 0 &&
                  declined.hooks.fused_generic_frames != 0,
              "[%s] %llu one-row answers, %llu declines and %llu generic frames", name.c_str(),
              static_cast<unsigned long long>(sdk_cursor::state.one_row_capacities),
              static_cast<unsigned long long>(declined.hooks.knn_top_k_declines),
              static_cast<unsigned long long>(declined.hooks.fused_generic_frames));

        arm(false, false);
        auto const paged = run();
        name = label("page capacity halved, inspection succeeds");
        compare_knn(name, paged.run, expected, {});
        CHECK(sdk_cursor::state.capacities == 1 && sdk_cursor::state.one_row_capacities == 0 &&
                  paged.hooks.knn_top_k_declines == 0 && paged.hooks.fused_generic_frames == 0,
              "[%s] %llu capacity answers, %llu declines and %llu generic frames", name.c_str(),
              static_cast<unsigned long long>(sdk_cursor::state.capacities),
              static_cast<unsigned long long>(paged.hooks.knn_top_k_declines),
              static_cast<unsigned long long>(paged.hooks.fused_generic_frames));

        arm(true, true);
        auto const failed = run();
        name = label("capacity at one row, inspection fails");
        ++g_checks;
        CHECK(sdk_cursor::state.one_row_capacities != 0 && sdk_cursor::state.inspection_errors == 1,
              "[%s] %llu one-row answers, %llu inspection failures", name.c_str(),
              static_cast<unsigned long long>(sdk_cursor::state.one_row_capacities),
              static_cast<unsigned long long>(sdk_cursor::state.inspection_errors));
        CHECK(failed.run.status == failure && !failed.run.result.has_value(),
              "[%s] status %d (%s), want %d and no result", name.c_str(),
              static_cast<int>(failed.run.status), failed.run.message.c_str(),
              static_cast<int>(failure));
        CHECK(failed.hooks.knn_top_k_declines == 0 && failed.hooks.fused_generic_frames == 0,
              "[%s] %llu declines, %llu generic frames", name.c_str(),
              static_cast<unsigned long long>(failed.hooks.knn_top_k_declines),
              static_cast<unsigned long long>(failed.hooks.fused_generic_frames));
        CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked provider bytes",
              name.c_str());
        compare_knn(label("follow-up after the failure"),
                    run_top_k(ex, t, kGeneral, scenario.spec, streamed, 0).run, expected, {});
      }
    }
    CHECK(context.spatial_owned_bytes() == baseline, "sdk statuses: final baseline");
  }
}

}


// Rows [begin, end) of zone_d or zone_g.
cugeo_geometry_cudf_table* import_target_rows(Context const& context, char const* table, std::size_t begin,
                                std::size_t end) {
  if (std::string_view{table} == kTies) {
    return import_targets(context, kTies, kTiesRows, oracle::kZoneKnnTiesId,
                          oracle::kZoneKnnTiesName, oracle::kZoneKnnTiesBoundaryWkb,
                          oracle::kZoneKnnTiesW, begin, end);
  }
  return import_general(context, begin, end);
}

// `table` of `rows` rows in partitions at row-range `bounds` (0 to rows).
TargetParts import_parts(Context const& context, char const* layout, char const* table,
                         std::size_t rows, std::vector<std::size_t> const& bounds) {
  TargetParts parts;
  parts.layout = layout;
  parts.empty = import_target_rows(context, table, 0, 0);
  parts.parts.input_id = table;
  parts.parts.total_rows = rows;
  append_chunks(parts.parts, bounds, [&](std::size_t first, std::size_t last) {
    return import_target_rows(context, table, first, last);
  });
  return parts;
}

void release_parts(TargetParts& parts) {
  for (auto* part : parts.parts.tables) cugeo_geometry_cudf_table_release(part);
  cugeo_geometry_cudf_table_release(parts.empty);
}

// `spec` over `table` in `parts` (checks labelled `name`) equals oracle case
// `oracle` (unless empty), the run over the whole table bitwise, and
// (`expect.generic`) the same stages without demand terms over the same
// partitions bitwise, resident and streamed at each KNN page capacity of
// `capacities`. Path-reached guards: the partitioned run searched
// partitions and ran DEFAULT, since the branch-and-bound reads the whole
// target (stage_knn_group_bound.hpp); the whole-table run searched none
// and, where `expect.fast`, took the branch-and-bound at the budget
// capacity, so a target that fits keeps the resident paths.
void expect_partitioned_top_k(Executor& ex, KnnTables& t, std::string const& name,
                              std::string const& oracle, char const* table, Spec const& spec,
                              TargetParts& parts,
                              std::vector<std::uint64_t> const& capacities,
                              Expect const& expect = {}) {
  for (auto const streamed : {false, true}) {
    if (streamed && !expect.streamed) continue;
    for (auto const capacity : capacities) {
      // Every page capacity runs the same query path.
      if (capacity != capacities.front() && router_coverage::paths_only()) break;
      auto const check = label_of(name, streamed, capacity) + " target " + parts.layout;
      auto const partitioned = run_top_k(ex, t, table, spec, streamed, capacity, {}, &parts);
      if (!oracle.empty()) {
        compare_knn(check, partitioned.run, find_case(oracle), expect.options);
      }
      auto const whole = run_top_k(ex, t, table, spec, streamed, capacity);
      expect_same(check + " vs the whole target", partitioned.run, whole.run, true);
      if (expect.generic) {
        auto generic_spec = spec;
        generic_spec.terms = false;
        auto const generic =
            run_top_k(ex, t, table, generic_spec, streamed, capacity, {}, &parts);
        expect_same(check + " group bound vs DEFAULT", partitioned.run, generic.run, true);
      }
      auto const& hooks = partitioned.hooks;
      ++g_checks;
      CHECK(hooks.knn_join.target_partitions != 0 && hooks.fused_fast_frames == 0 &&
                hooks.fused_generic_frames == 0,
            "[%s] %llu partition searches, %llu fast and %llu generic frames", check.c_str(),
            static_cast<unsigned long long>(hooks.knn_join.target_partitions),
            static_cast<unsigned long long>(hooks.fused_fast_frames),
            static_cast<unsigned long long>(hooks.fused_generic_frames));
      ++g_checks;
      CHECK(whole.hooks.knn_join.target_partitions == 0 &&
                (!expect.fast || capacity != 0 || whole.hooks.fused_fast_frames != 0),
            "[%s] whole target: %llu partition searches, %llu fast frames", check.c_str(),
            static_cast<unsigned long long>(whole.hooks.knn_join.target_partitions),
            static_cast<unsigned long long>(whole.hooks.fused_fast_frames));
    }
  }
}

// A partition producer over `chunks` that counts its `next` and `rewind`
// callbacks in `calls`.
struct CountedChunks final {
  Chunks* chunks{};
  std::size_t calls{};
};

cugeo_geometry_cudf_status counted_next(void* state, cugeo_geometry_cudf_table** chunk, std::uint64_t* first,
                          cugeo_geometry_cudf_diagnostic* diagnostic) {
  auto* counted = static_cast<CountedChunks*>(state);
  ++counted->calls;
  return next_chunk(counted->chunks, chunk, first, diagnostic);
}

cugeo_geometry_cudf_status counted_rewind(void* state, cugeo_geometry_cudf_diagnostic* diagnostic) {
  auto* counted = static_cast<CountedChunks*>(state);
  ++counted->calls;
  return rewind_chunks(counted->chunks, diagnostic);
}

// `b` run with the inputs `first` and `second` supply in partitions (their
// descriptor tables among `inputs`), through two partition producers;
// `callbacks` is the number of producer callbacks the execution made.
Run run_two_partitioned(Executor& ex, Context const& context, StageProgramBuilder& b,
                        std::vector<Input> const& inputs, TargetParts& first,
                        TargetParts& second, std::size_t& callbacks) {
  callbacks = 0;
  auto const prepared = ex.prepare(b, inputs, nullptr, &first.parts);
  if (prepared->status != CUGEO_GEOMETRY_CUDF_SUCCESS) return {prepared->status, prepared->message, std::nullopt};
  std::array<TargetParts*, 2> const parts{&first, &second};
  std::array<CountedChunks, 2> counted{};
  std::array<cugeo_geometry_cudf_table_partition_stream, 2> producers{};
  for (std::size_t i = 0; i < parts.size(); ++i) {
    auto const& bound = prepared->bound;
    auto const ordinal = static_cast<std::size_t>(
        std::find_if(bound.begin(), bound.end(),
                     [&](auto const& input) { return input.table == parts[i]->empty; }) -
        bound.begin());
    CHECK(ordinal < bound.size() &&
              std::count_if(bound.begin(), bound.end(),
                            [&](auto const& input) { return input.table == parts[i]->empty; }) ==
                  1,
          "[two partitioned inputs] one Read binds %s", parts[i]->parts.input_id);
    auto& chunks = parts[i]->parts;
    chunks.next = 0;
    chunks.rewinds = 0;
    chunks.rewindable = true;
    producers[i] = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_partition_stream);
    producers[i].input_ordinal = ordinal;
    producers[i].total_rows = chunks.total_rows;
    counted[i].chunks = &chunks;
    producers[i].state = &counted[i];
    producers[i].next = counted_next;
    producers[i].rewind = counted_rewind;
  }
  cugeo_geometry_cudf_result* result{};
  auto diag = diagnostic();
  auto const status = cugeo_geometry_cudf_execute_streamed(context.value, prepared->program, &prepared->desc,
                                             nullptr, producers.data(), producers.size(), &result,
                                             &diag);
  callbacks = counted[0].calls + counted[1].calls;
  Run run{status, diag.message, std::nullopt};
  if (result != nullptr) {
    run.result = to_host(result);
    cugeo_geometry_cudf_result_release(result);
  }
  return run;
}

// The KNN_JOIN of trip against zone_d's rows, each with a row count over
// zone_g (a CONSTANT_JOIN on zone_d's side), as (trip id, zone_d id, count)
// rows: the count of a KNN_JOIN group bound's TOP_K over zone_g, or of a SPATIAL_JOIN
// of trip pickups intersecting zone_g under its AGGREGATE's REDUCE term. zone_d in
// partitions computes the constant side when its first partition is bound,
// where zone_g in partitions cannot be scanned: that is refused before any
// device work and any producer callback (CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, api.h
// cugeo_geometry_cudf_execute_streamed). Whole, or with either input alone in partitions,
// it runs, the same rows each way.
void constant_side_cases(Executor& ex, KnnTables& t, Context const& context) {
  auto const build = [](StageProgramBuilder& b, std::uint64_t constant) {
    std::uint64_t n{};
    if (constant == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN) {
      auto const top = sb::knn_top_k_program(b, query_rows(b, trip::kPickupWkb),
                                             targets(b, kGeneral, true), q12(5, 7, true));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      n = b.aggregate(top, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                      {{990, "n", sb::int64(false)}});
    } else {
      auto const points = trips(b);
      auto const zones = targets(b, kGeneral, true);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on = sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, points),
                                            target_of(b, zones));
      auto const joined = b.join(points, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
      n = b.aggregate(joined, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                      {{990, "n", sb::int64(false)}});
      b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, joined, n);
    }
    auto const ties = targets(b, kTies);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const target = b.constant_join(ties, n);
    auto const pairs = knn(b, trips(b), target, 2);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(pairs,
                       {b.field_in(pairs, trip::kId), b.field_in(pairs, kTargetId),
                        b.field_in(pairs, 990)},
                       {{991, "trip", sb::int64(false)},
                        {992, "zone", sb::int64(false)},
                        {993, "n", sb::int64(false)}}));
  };
  auto const bounds = [](std::size_t rows) {
    return std::vector<std::size_t>{0, 1, 1, std::min<std::size_t>(4, rows), rows};
  };
  auto general = import_parts(context, "uneven partitions", kGeneral,
                              oracle::kZoneKnnGeneralRows, bounds(oracle::kZoneKnnGeneralRows));
  auto ties = import_parts(context, "uneven partitions", kTies, oracle::kZoneKnnTiesRows,
                           bounds(oracle::kZoneKnnTiesRows));
  auto const inputs = [&](bool general_parts, bool ties_parts) {
    return std::vector<Input>{{kGeneral, general_parts ? general.empty : t.general},
                              {kTies, ties_parts ? ties.empty : t.ties},
                              {sb::kTrip, t.base.trip}};
  };
  for (auto const constant :
       {std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN}, std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN}}) {
    std::string const form = constant == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN
                                 ? "KNN_JOIN group bound"
                                 : "SPATIAL_JOIN region reduction";
    StageProgramBuilder whole_program;
    build(whole_program, constant);
    auto const whole = ex.run(whole_program, inputs(false, false));
    ++g_checks;
    CHECK(whole.status == CUGEO_GEOMETRY_CUDF_SUCCESS && whole.result.has_value() && whole.result->rows != 0,
          "[%s constant side whole] status %d: %s", form.c_str(), static_cast<int>(whole.status),
          whole.message.c_str());
    for (auto* const parts : {&general, &ties}) {
      StageProgramBuilder b;
      build(b, constant);
      auto const one =
          ex.run(b, inputs(parts == &general, parts == &ties), nullptr, &parts->parts);
      expect_same(form + " constant side, " + parts->parts.input_id + " partitioned", one, whole,
                  true);
    }
    StageProgramBuilder b;
    build(b, constant);
    std::size_t callbacks{};
    auto const both =
        run_two_partitioned(ex, context, b, inputs(true, true), general, ties, callbacks);
    ++g_checks;
    CHECK(both.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE &&
              both.message.find("CONSTANT_JOIN: the constant side of a partitioned row side "
                                "reads no partitioned input") != std::string::npos &&
              callbacks == 0,
          "[%s constant side, both partitioned] status %d %s, %zu producer callbacks",
          form.c_str(), static_cast<int>(both.status), both.message.c_str(), callbacks);
  }
  release_parts(general);
  release_parts(ties);
}

// A partition stream that holds no partition, and a query side whose filter
// keeps no row over partitions in `uneven_bounds`.
void empty_target_streams(
    Executor& ex, KnnTables& t, Context const& context,
    std::function<std::vector<std::size_t>(std::size_t)> const& uneven_bounds) {
  // A partition stream that holds no partition: the run over an empty target.
  TargetParts none;
  none.layout = "no partition";
  none.empty = import_target_rows(context, kTies, 0, 0);
  none.parts.input_id = kTies;
  auto const spec = q12(5, 7, true);
  for (auto const streamed : {false, true}) {
    auto const check = std::string{"no target partition"} + (streamed ? " streamed" : "");
    auto const observed = run_top_k(ex, t, kTies, spec, streamed, 0, {}, &none);
    auto* const ties_whole = std::exchange(t.ties, none.empty);
    auto const whole = run_top_k(ex, t, kTies, spec, streamed, 0);
    t.ties = ties_whole;
    expect_same(check, observed.run, whole.run, true);
    ++g_checks;
    CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result->rows == 0 &&
              observed.hooks.knn_join.target_partitions != 0,
          "[%s] status %d, %llu partition searches", check.c_str(),
          static_cast<int>(observed.run.status),
          static_cast<unsigned long long>(observed.hooks.knn_join.target_partitions));
  }
  release_parts(none);
  // A query side whose filter keeps no row, resident and streamed: the
  // first frame's run searches every partition whatever its rows, so the
  // target side is evaluated as over a resident target, and each later
  // frame's run searches none (contracts/knn-join.md, Target partitions).
  auto uneven = import_parts(context, "uneven partitions", kTies, oracle::kZoneKnnTiesRows,
                             uneven_bounds(oracle::kZoneKnnTiesRows));
  auto const no_query = [](StageProgramBuilder& b, std::uint64_t query) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    return b.filter(query, sb::compare(b, "core:less_than", "int64",
                                       {b.field_in(query, trip::kId),
                                        b.literal(sb::int64(false), true, sb::signed_bits(0))}));
  };
  for (auto const streamed : {false, true}) {
    auto const check = std::string{"no query row"} + (streamed ? " streamed" : " resident");
    auto const filtered = run_top_k(ex, t, kTies, spec, streamed, 0, {}, &uneven, no_query);
    auto const whole = run_top_k(ex, t, kTies, spec, streamed, 0, {}, nullptr, no_query);
    expect_same(check + " vs the whole target", filtered.run, whole.run, true);
    auto const& runs = filtered.hooks.knn_join;
    ++g_checks;
    CHECK(filtered.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && filtered.run.result->rows == 0 &&
              runs.runs >= (streamed ? 2U : 1U) && runs.empty_query_runs == runs.runs - 1 &&
              runs.target_partitions == uneven.parts.tables.size(),
          "[%s] status %d, %llu runs (%llu with no query row), %llu partition searches over "
          "%zu partitions",
          check.c_str(), static_cast<int>(filtered.run.status),
          static_cast<unsigned long long>(runs.runs),
          static_cast<unsigned long long>(runs.empty_query_runs),
          static_cast<unsigned long long>(runs.target_partitions), uneven.parts.tables.size());
  }
  release_parts(uneven);
}

// The target table in row-range partitions (one row each; uneven, one
// partition empty): the Q12 shapes over zone_d, whose ties at the k-th place
// then fall in different partitions, and zone_g, at the budget capacity
// (and at 1 and 3 pairs per page for k 5); the vendor key, which repeats
// within and across the streamed chunks, under both AVG rounding contracts
// (ORDERED and TOLERANCE); and the AVG of a target column, read from the
// target rows the selection keeps across partitions, over zone_g and over
// zone_d's tied targets. Then a partition
// stream that holds no partition: the run over an empty target; and a query
// side whose filter keeps no row, over the uneven partitions; and the
// constant side cases (constant_side_cases). `reduced` (the sanitizer run):
// the uneven layout, k 5 DESC over zone_d at capacities 0 and 3, the
// target-column cases, the vendor cases, the stream of no partition, the
// query side with no row and the constant side cases. `family`, of the
// reduced run: 0 its zone_d cases, 1 its zone_g cases, 2 the streams of no
// partition and of no query row, 3 the constant side cases.
constexpr int kTargetPartitionFamilies = 4;
void target_partitions(Executor& ex, KnnTables& t, Context const& context, bool reduced,
                       std::optional<int> family = std::nullopt) {
  auto const runs = [&](int f) { return !family || *family == f; };
  struct Layout final {
    char const* name;
    std::function<std::vector<std::size_t>(std::size_t)> bounds;
  };
  std::vector<Layout> const layouts{
      {"one row per partition",
       [](std::size_t rows) {
         std::vector<std::size_t> bounds(rows + 1);
         std::iota(bounds.begin(), bounds.end(), std::size_t{0});
         return bounds;
       }},
      {"uneven partitions", [](std::size_t rows) {
         return std::vector<std::size_t>{0, 1, 1, std::min<std::size_t>(4, rows), rows};
       }}};
  struct Order final {
    char const* name;
    bool descending;
    bool tie_descending;
  };
  // The uneven layout is last.
  for (auto i = reduced ? layouts.size() - 1 : 0; i < layouts.size(); ++i) {
    auto const& layout = layouts[i];
    for (auto const& [table, rows] : {std::pair{kTies, oracle::kZoneKnnTiesRows},
                                      std::pair{kGeneral, oracle::kZoneKnnGeneralRows}}) {
      if (!runs(std::string_view{table} == kTies ? 0 : 1)) continue;
      auto parts = import_parts(context, layout.name, table, rows, layout.bounds(rows));
      for (std::uint64_t const k : {1, 5, 10, 40}) {
        for (auto const order : {Order{"desc", true, false}, Order{"asc", false, false},
                                 Order{"tiedesc", true, true}}) {
          if (order.tie_descending && k != 5) continue;
          if (reduced && (std::string_view{table} != kTies || k != 5 || !order.descending ||
                          order.tie_descending)) {
            continue;
          }
          auto spec = q12(k, 7, order.descending);
          spec.ties = {{0, order.tie_descending}};
          auto const name = std::string{"knn_top_k_"} + table[5] + "_k" + std::to_string(k) +
                            "_l7_" + order.name;
          auto const capacities = k != 5                 ? std::vector<std::uint64_t>{0}
                                  : reduced              ? std::vector<std::uint64_t>{0, 3}
                                                         : std::vector<std::uint64_t>{0, 1, 3};
          expect_partitioned_top_k(ex, t, name, name, table, spec, parts, capacities);
        }
      }
      if (std::string_view{table} == kGeneral) {
        auto vendor = q12(5, 7, true);
        vendor.keys = {trip::kVendor};
        expect_partitioned_top_k(ex, t, "knn_top_k_vendor", "knn_top_k_vendor", kGeneral, vendor,
                                 parts, {0, 3});
        vendor.aggregate = sb::AggKind::AVG;
        expect_partitioned_top_k(ex, t, "knn_top_k_vendor tolerance", "knn_top_k_vendor",
                                 kGeneral, vendor, parts, {0, 3});
        auto weight = q12(5, 7, true);
        weight.argument = kTargetW;
        Expect generic;
        generic.fast = false;
        expect_partitioned_top_k(ex, t, "knn_top_k_avg_w", "knn_top_k_avg_w", kGeneral, weight,
                                 parts, {0}, generic);
      } else {
        // The AVG of zone_d's weights, which differ between tied targets, at
        // k 2 and 3, which cut its ties at the k-th place: which tied target
        // fills it SQL leaves to the engine, so no oracle case fixes the
        // AVG, and the partitioned run must choose the targets the whole
        // target's run does (contracts/knn-join.md, Semantics).
        for (std::uint64_t const k : {2, 3}) {
          auto weight = q12(k, 7, true);
          weight.argument = kTargetW;
          Expect generic;
          generic.fast = false;
          expect_partitioned_top_k(ex, t, "zone_d tied weights k" + std::to_string(k), "",
                                   kTies, weight, parts, {0}, generic);
        }
      }
      release_parts(parts);
    }
  }
  if (runs(2)) empty_target_streams(ex, t, context, layouts.back().bounds);
  if (runs(3)) constant_side_cases(ex, t, context);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_next(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor, uint64_t capacity, cugeo_geometry_cuda_result** output,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (sdk_cursor::refuses_page(sdk_cursor::Kind::nearest, capacity)) {
    *output = nullptr;
    sdk_cursor::answer(CUGEO_GEOMETRY_CUDA_CAPACITY, sdk_cursor::kCapacityMessage, diagnostic);
    return CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_point_region_nearest_cursor*, uint64_t, cugeo_geometry_cuda_result**,
                                    cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
  static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>(
      "cugeo_geometry_cuda_point_region_nearest_cursor_next");
  return forward(cursor, capacity, output, stats, diagnostic);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_nearest_cursor_get_info(
    cugeo_geometry_cuda_point_region_nearest_cursor* cursor, cugeo_geometry_cuda_point_region_nearest_cursor_info* info,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (sdk_cursor::fails_inspection(sdk_cursor::Kind::nearest)) {
    sdk_cursor::answer(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, sdk_cursor::kInspectionFailure, diagnostic);
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_point_region_nearest_cursor*,
                                    cugeo_geometry_cuda_point_region_nearest_cursor_info*, cugeo_geometry_cuda_diagnostic*);
  static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>(
      "cugeo_geometry_cuda_point_region_nearest_cursor_get_info");
  return forward(cursor, info, diagnostic);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_next(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor, uint64_t capacity, cugeo_geometry_cuda_result** output,
    cugeo_geometry_cuda_stats* stats, cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (sdk_cursor::refuses_page(sdk_cursor::Kind::upper, capacity)) {
    *output = nullptr;
    sdk_cursor::answer(CUGEO_GEOMETRY_CUDA_CAPACITY, sdk_cursor::kCapacityMessage, diagnostic);
    return CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_point_region_knn_bound_cursor*, uint64_t,
                                    cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
  static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>(
      "cugeo_geometry_cuda_point_region_knn_bound_cursor_next");
  return forward(cursor, capacity, output, stats, diagnostic);
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info(
    cugeo_geometry_cuda_point_region_knn_bound_cursor* cursor, cugeo_geometry_cuda_point_region_knn_bound_cursor_info* info,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
  if (sdk_cursor::fails_inspection(sdk_cursor::Kind::upper)) {
    sdk_cursor::answer(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR, sdk_cursor::kInspectionFailure, diagnostic);
    return CUGEO_GEOMETRY_CUDA_DEVICE_ERROR;
  }
  using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_point_region_knn_bound_cursor*,
                                    cugeo_geometry_cuda_point_region_knn_bound_cursor_info*, cugeo_geometry_cuda_diagnostic*);
  static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>(
      "cugeo_geometry_cuda_point_region_knn_bound_cursor_get_info");
  return forward(cursor, info, diagnostic);
}

// Sections run: all, or those named on the command line (e.g. a sanitizer
// run of "variants declines").
int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  KnnTables tables;
  tables.base.trip = import_trip(context, 0, oracle::kTripRows);
  tables.ties = import_ties(context);
  tables.general = import_general(context);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.base.chunks.input_id = sb::kTrip;
  tables.base.chunks.total_rows = oracle::kTripRows;
  // Rewindable: a forward-only stream runs DEFAULT (see duplicates()).
  tables.base.chunks.rewindable = true;
  append_chunks(tables.base.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("q12_general", [&] { q12_cases(executor, tables, kGeneral, Pages::budget); });
    sections("q12_ties", [&] { q12_cases(executor, tables, kTies, Pages::budget); });
    sections("q12_general_pages", [&] { q12_cases(executor, tables, kGeneral, Pages::small); });
    sections("q12_ties_pages", [&] { q12_cases(executor, tables, kTies, Pages::small); });
    for (std::size_t part = 0; part < kQ12MergeParts; ++part) {
      for (auto const* table : {kGeneral, kTies}) {
        auto const name = std::string{"q12_"} + (table == kGeneral ? "general" : "ties") +
                          "_pages_merge_" + std::to_string(part);
        sections.named_only(name.c_str(), [&] {
          q12_cases(executor, tables, table, Pages::merge, part, kQ12MergeParts);
        });
      }
    }
    for (std::size_t part = 0; part < kVariantParts; ++part) {
      auto const name = "variants_" + std::to_string(part);
      sections(name.c_str(), [&] { variants(executor, tables, part); });
    }
    sections("generic_regions_tip", [&] { generic_regions(executor, tables, false); });
    sections("generic_regions_weight", [&] { generic_regions(executor, tables, true); });
    for (std::size_t part = 0; part < kExtremaParts; ++part) {
      auto const name = "extrema_" + std::to_string(part);
      sections(name.c_str(), [&] { extrema(executor, tables, part); });
    }
    sections("sdk_statuses", [&] { sdk_statuses(executor, tables, context, true); });
    sections("sdk_statuses_merge", [&] { sdk_statuses(executor, tables, context, false); });
    sections("declines", [&] { declines(executor, tables); });
    sections("full_state", [&] { full_state(executor, tables); });
    sections("full_state_reclaim", [&] { full_state_reclaim(executor, tables); });
    sections("shortcut_reclaim", [&] { shortcut_reclaim(executor, tables); });
    sections("duplicates", [&] { duplicates(executor, tables); });
    sections("limit_zero", [&] { limit_zero(executor, tables); });
    sections("scalar_key", [&] { scalar_key(executor, tables, false); });
    sections("scalar_key_declined", [&] { scalar_key(executor, tables, true); });
    sections("fault_injection", [&] { fault_injection(executor, tables, context); });
    sections("target_partitions", [&] { target_partitions(executor, tables, context, false); });
    sections.named_only("target_partitions_reduced",
                        [&] { target_partitions(executor, tables, context, true); });
    for (int family = 0; family < kTargetPartitionFamilies; ++family) {
      auto const name = "target_partitions_reduced_" + std::to_string(family);
      sections.named_only(name.c_str(), [&] {
        target_partitions(executor, tables, context, true, family);
      });
    }
  }
  sections.finish();
  release_tables(tables);
  std::printf("native KNN_JOIN group bound (PostgreSQL oracle): %d checks PASS\n", g_checks);
  return 0;
}
