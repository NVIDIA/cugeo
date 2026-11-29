// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_vend_table.hpp"
#include "live_stage_failing_pool.hpp"
#include "native_context_state.hpp"
#include "point_region_knn_average_top_k_kernels.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr char const* kF8 = "f8";
constexpr char const* kF8RowsDomain = "f8_rows";
constexpr std::uint32_t kF8Ord = 710;
constexpr std::uint32_t kF8Grp = 711;
constexpr std::uint32_t kF8V = 712;
constexpr std::uint32_t kOutId = 720;
constexpr std::uint32_t kOutLabel = 721;
constexpr std::uint32_t kOutA = 722;
constexpr std::uint32_t kOutB = 723;
constexpr std::uint32_t kOutC = 724;
constexpr std::uint32_t kOutD = 725;

struct EjTables final {
  Tables base;
  // The trip table one row per chunk.
  Chunks single;
  cugeo_geometry_cudf_table* vend{};
  cugeo_geometry_cudf_table* f8{};
  Chunks f8_chunks;
};

cugeo_geometry_cudf_table* import_f8(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int64_t>> ords;
  for (auto i = begin; i < end; ++i) ords.emplace_back(static_cast<std::int64_t>(i));
  table.fixed<std::int64_t>(kF8Ord, "ord", sb::int64(false), ords);
  table.text(kF8Grp, "grp", sb::text(true),
             {oracle::kF8Grp + begin, oracle::kF8Grp + end});
  table.fixed<double>(kF8V, "v", sb::float64(true), {oracle::kF8V + begin, oracle::kF8V + end});
  return table.import(kF8, kF8RowsDomain);
}

// A WKB field a program reads must be decoded by it (the binding admits
// decoded geometry storage only), so the pickup is read only where used.
std::uint64_t trip_read(StageProgramBuilder& b, bool pickup = false) {
  if (pickup) {
    return b.read(sb::kTrip, sb::kTripRows,
                  sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kFare, trip::kVendor,
                                   trip::kPassengers}));
  }
  return b.read(sb::kTrip, sb::kTripRows,
                sb::trip_fields({trip::kId, trip::kFare, trip::kVendor, trip::kPassengers}));
}

// Key pair builders: (trips, vend) -> the ON conjunct.
using On = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t, std::uint64_t)>;

On on_text() {
  return [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return sb::compare(b, "core:equal", "text_binary",
                       {b.field_in(t, trip::kVendor), b.field_in(v, kVendVendor)});
  };
}
On on_int32() {
  return [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return sb::compare(b, "core:equal", "int32",
                       {b.field_in(v, kVendCode), b.field_in(t, trip::kPassengers)});
  };
}
On on_int64() {
  return [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return sb::compare(b, "core:equal", "int64",
                       {b.field_in(t, trip::kId), b.field_in(v, kVendId64)});
  };
}
// IS NOT DISTINCT FROM: the null-safe key (a non-nullable Boolean).
On on_text_null_safe() {
  return [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return b.call("core:not_distinct", "text_binary",
                  {b.field_in(t, trip::kVendor), b.field_in(v, kVendVendor)}, sb::boolean(false));
  };
}
On on_int32_null_safe() {
  return [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return b.call("core:not_distinct", "int32",
                  {b.field_in(t, trip::kPassengers), b.field_in(v, kVendCode)},
                  sb::boolean(false));
  };
}
On on_both(On first, On second) {
  return [=](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return sb::and_(b, first(b, t, v), second(b, t, v));
  };
}
// No key pair: `vend.code < trip.passengers` only.
On on_keyless() {
  return [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return sb::compare(b, "core:less_than", "int32",
                       {b.field_in(v, kVendCode), b.field_in(t, trip::kPassengers)});
  };
}
// CROSS JOIN: the condition TRUE.
On on_true() {
  return [](StageProgramBuilder& b, std::uint64_t, std::uint64_t) {
    return b.literal(sb::boolean(false), true, 1);
  };
}
On on_residual() {
  return on_both(on_text(), [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return sb::compare(b, "core:less_than", "int32",
                       {b.field_in(v, kVendCode), b.field_in(t, trip::kPassengers)});
  });
}

// trip JOIN vend (or vend JOIN trip when `vend_left`) as EQUI_JOIN.
std::uint64_t equi(StageProgramBuilder& b, On const& on, bool vend_left,
                   std::uint64_t join_kind = CUGEO_GEOMETRY_CUDF_JOIN_INNER, bool pickup = false) {
  auto const trips = trip_read(b, pickup);
  auto const vend = vend_read(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const condition = on(b, trips, vend);
  return vend_left ? b.join(vend, trips, condition, join_kind)
                   : b.join(trips, vend, condition, join_kind);
}

// SELECT t.id, v.label over the pairs; a LEFT join null-extends the side it
// does not preserve.
void pairs_result(StageProgramBuilder& b, std::uint64_t joined, bool null_id = false,
                  bool null_label = false) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(joined, {b.field_in(joined, trip::kId), b.field_in(joined, kVendLabel)},
                     {{kOutId, "id", sb::int64(null_id)},
                      {kOutLabel, "label", sb::text(null_label)}}));
}

// Programs that read the zone table bind it (the input inventory must equal
// the program's).
bool g_with_zone = false;

Observed run_ej(Executor& ex, EjTables& t, Chunks* chunks, std::uint64_t capacity,
                Program const& build, bool with_vend = true) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = capacity;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  std::vector<Input> inputs{{sb::kZone, t.base.zone}, {sb::kTrip, t.base.trip}, {kVend, t.vend}};
  if (!with_vend) inputs.pop_back();
  if (!g_with_zone) inputs.erase(inputs.begin());
  auto run = ex.run(b, inputs, chunks);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

// `name`'s case run resident, streamed in the trip chunks and, with
// `single_rows`, one trip row per chunk, at page capacities 0, 1 and 3.
// When g_ej_parts > 1, expect_ej runs only its calls `i` (counted from the
// last reset of g_ej_calls) with i % g_ej_parts == g_ej_part.
std::size_t g_ej_calls = 0;
std::size_t g_ej_part = 0;
std::size_t g_ej_parts = 1;

void expect_ej(Executor& ex, EjTables& t, char const* name, std::string const& label,
               Program const& build, bool single_rows = false) {
  if (g_ej_calls++ % g_ej_parts != g_ej_part) return;
  std::vector<std::pair<Chunks*, char const*>> feeds{{nullptr, " resident"},
                                                     {&t.base.chunks, " streamed"}};
  if (single_rows) feeds.emplace_back(&t.single, " one row per chunk");
  for (auto const& [chunks, feed] : feeds) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      // Every page capacity runs the same query path.
      if (capacity != 0 && router_coverage::paths_only()) break;
      auto const observed = run_ej(ex, t, chunks, capacity, build);
      auto const check = label + feed + " capacity " + std::to_string(capacity);
      compare_or_status(check, observed.run, find_case(name));
      if (capacity != 0 && observed.hooks.equi_join_pairs > capacity) {
        CHECK(observed.hooks.equi_join_pages > 1, "[%s] pages split at the capacity",
              check.c_str());
      }
      ++g_checks;
    }
  }
}

constexpr std::size_t kEquiJoinParts = 6;

void equi_joins(Executor& ex, EjTables& t, bool build_once = true) {
  // Performance contract, not a result: the build side's keys are hashed once
  // per execution and every run probes that table
  // (backends/cudf/contracts/equi-join.md, EQUI_JOIN, "Hash
  // table"). Streamed at page capacity 1, the join runs per chunk and page.
  if (build_once) {
    auto const observed = run_ej(ex, t, &t.base.chunks, 1, [](StageProgramBuilder& b) {
      pairs_result(b, equi(b, on_text(), false));
    });
    compare_or_status("Text keys build once", observed.run, find_case("ej_text"));
    ++g_checks;
    CHECK(observed.hooks.equi_join_pages > 1 && observed.hooks.equi_join_builds == 1,
          "[Text keys build once] %llu pages, %llu builds",
          static_cast<unsigned long long>(observed.hooks.equi_join_pages),
          static_cast<unsigned long long>(observed.hooks.equi_join_builds));
  }
  for (auto const vend_left : {false, true}) {
    auto const side = std::string{vend_left ? " (vend left)" : " (trip left)"};
    expect_ej(ex, t, "ej_text", "Text keys" + side, [&](StageProgramBuilder& b) {
      pairs_result(b, equi(b, on_text(), vend_left));
    });
    expect_ej(ex, t, "ej_int32", "Int32 keys" + side, [&](StageProgramBuilder& b) {
      pairs_result(b, equi(b, on_int32(), vend_left));
    });
    expect_ej(ex, t, "ej_int64", "Int64 keys" + side, [&](StageProgramBuilder& b) {
      pairs_result(b, equi(b, on_int64(), vend_left));
    });
    expect_ej(ex, t, "ej_two_keys", "two key pairs" + side, [&](StageProgramBuilder& b) {
      pairs_result(b, equi(b, on_both(on_text(), on_int32()), vend_left));
    });
    expect_ej(ex, t, "ej_residual", "residual conjunct" + side, [&](StageProgramBuilder& b) {
      pairs_result(b, equi(b, on_residual(), vend_left));
    });
    expect_ej(ex, t, "ej_keyless", "no key, a residual" + side, [&](StageProgramBuilder& b) {
      pairs_result(b, equi(b, on_keyless(), vend_left));
    });
    expect_ej(ex, t, "ej_cross", "no key, TRUE" + side, [&](StageProgramBuilder& b) {
      pairs_result(b, equi(b, on_true(), vend_left));
    });
  }
  expect_ej(ex, t, "ej_left_keyless", "LEFT, no key, trip preserved", [](StageProgramBuilder& b) {
    pairs_result(b, equi(b, on_keyless(), false, CUGEO_GEOMETRY_CUDF_JOIN_LEFT), false, true);
  });
  expect_ej(ex, t, "ej_left_vend_keyless", "LEFT, no key, vend preserved",
            [](StageProgramBuilder& b) {
              pairs_result(b, equi(b, on_keyless(), true, CUGEO_GEOMETRY_CUDF_JOIN_LEFT), true, false);
            });
  expect_ej(ex, t, "ej_left_text", "LEFT, trip preserved", [](StageProgramBuilder& b) {
    pairs_result(b, equi(b, on_text(), false, CUGEO_GEOMETRY_CUDF_JOIN_LEFT), false, true);
  });
  expect_ej(ex, t, "ej_left_vend", "LEFT, vend preserved", [](StageProgramBuilder& b) {
    pairs_result(b, equi(b, on_text(), true, CUGEO_GEOMETRY_CUDF_JOIN_LEFT), true, false);
  });
  expect_ej(ex, t, "ej_left_residual", "LEFT with a residual conjunct",
            [](StageProgramBuilder& b) {
              pairs_result(b, equi(b, on_residual(), false, CUGEO_GEOMETRY_CUDF_JOIN_LEFT), false, true);
            });
  for (auto const vend_left : {false, true}) {
    auto const side = std::string{vend_left ? " (vend left)" : " (trip left)"};
    expect_ej(ex, t, "ej_ndf_text", "IS NOT DISTINCT FROM key" + side,
              [&](StageProgramBuilder& b) {
                pairs_result(b, equi(b, on_text_null_safe(), vend_left));
              });
    expect_ej(ex, t, "ej_ndf_mixed", "IS NOT DISTINCT FROM and = keys" + side,
              [&](StageProgramBuilder& b) {
                pairs_result(b, equi(b, on_both(on_text_null_safe(), on_int32()), vend_left));
              });
  }
  expect_ej(ex, t, "ej_left_ndf", "LEFT, = and IS NOT DISTINCT FROM keys",
            [](StageProgramBuilder& b) {
              pairs_result(b,
                           equi(b, on_both(on_int32_null_safe(), on_text()), false,
                                CUGEO_GEOMETRY_CUDF_JOIN_LEFT),
                           false, true);
            });
  expect_ej(ex, t, "ej_left_aggregate", "AGGREGATE over LEFT PAIRS", [](StageProgramBuilder& b) {
    auto const joined = equi(b, on_text_null_safe(), false, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(joined, {b.field_in(joined, kVendLabel)},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{kOutLabel, "label", sb::text(true)},
                          {kOutA, "rows", sb::int64(false)}}));
  });
  expect_ej(ex, t, "ej_aggregate", "AGGREGATE over PAIRS", [](StageProgramBuilder& b) {
    auto const joined = equi(b, on_text(), false);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(
        joined, {b.field_in(joined, kVendLabel)},
        {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
         {sb::AggKind::SUM, b.field_in(joined, trip::kPassengers), sb::int64(true)},
         {sb::AggKind::MAX, b.field_in(joined, trip::kFare), sb::decimal(15, 2, true)}},
        {{kOutLabel, "label", sb::text(false)},
         {kOutA, "rows", sb::int64(false)},
         {kOutB, "passengers", sb::int64(true)},
         {kOutC, "fare", sb::decimal(15, 2, true)}}));
  });
  // Grouped by a build-side Text key that two matching build rows share:
  // with the trip side streamed the vend side builds and its key is held by
  // label (one per distinct value, never per build row).
  for (auto const vend_left : {false, true}) {
    Program const program = [=](StageProgramBuilder& b) {
      auto const joined = equi(b, on_int32(), vend_left);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      b.result(b.aggregate(
          joined, {b.field_in(joined, kVendVendor)},
          {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
           {sb::AggKind::SUM, b.field_in(joined, trip::kPassengers), sb::int64(true)}},
          {{kOutLabel, "vendor", sb::text(true)},
           {kOutA, "rows", sb::int64(false)},
           {kOutB, "passengers", sb::int64(true)}}));
    };
    auto const side = std::string{vend_left ? " (vend left)" : " (trip left)"};
    expect_ej(ex, t, "ej_aggregate_build_key", "AGGREGATE by a build-side key" + side, program);
    auto const observed = run_ej(ex, t, &t.base.chunks, 1, program);
    compare_or_status("AGGREGATE by a build-side key, labelled" + side, observed.run,
                      find_case("ej_aggregate_build_key"));
    auto const& hull = observed.hooks.hull;
    CHECK(hull.label_mapped + hull.label_lookups > 0,
          "[AGGREGATE by a build-side key%s] no frame labelled", side.c_str());
    ++g_checks;
  }
  // The same grouping with a constant of the build side as a second key (a
  // PROJECT stage over vend adds it): the two keys are not gathered through
  // one map, so each frame's key tuples are looked up in the dictionary.
  for (auto const vend_left : {false, true}) {
    constexpr std::uint32_t kTagVendor = 730;
    constexpr std::uint32_t kTagCode = 731;
    constexpr std::uint32_t kTag = 732;
    constexpr std::uint32_t kTagSum = 733;
    Program const program = [=](StageProgramBuilder& b) {
      auto const trips = trip_read(b, false);
      auto const vend = vend_read(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const tagged = b.project(
          vend, {b.field_in(vend, kVendVendor), b.field_in(vend, kVendCode), b.literal_text("x")},
          {{kTagVendor, "vendor", sb::text(true)},
           {kTagCode, "code", sb::int32(true)},
           {kTag, "tag", sb::text(false)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on = sb::compare(b, "core:equal", "int32",
                                  {b.field_in(tagged, kTagCode),
                                   b.field_in(trips, trip::kPassengers)});
      auto const joined = vend_left ? b.join(tagged, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                                    : b.join(trips, tagged, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto const grouped = b.aggregate(
          joined, {b.field_in(joined, kTagVendor), b.field_in(joined, kTag)},
          {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
           {sb::AggKind::SUM, b.field_in(joined, trip::kPassengers), sb::int64(true)}},
          {{kOutLabel, "vendor", sb::text(true)},
           {kOutD, "tag", sb::text(false)},
           {kOutA, "rows", sb::int64(false)},
           {kOutB, "passengers", sb::int64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(grouped,
                         {b.field_in(grouped, kOutLabel), b.field_in(grouped, kOutA),
                          b.field_in(grouped, kOutB)},
                         {{kOutId, "vendor", sb::text(true)},
                          {kOutC, "rows", sb::int64(false)},
                          {kTagSum, "passengers", sb::int64(true)}}));
    };
    auto const side = std::string{vend_left ? " (vend left)" : " (trip left)"};
    auto const observed = run_ej(ex, t, &t.base.chunks, 1, program);
    compare_or_status("AGGREGATE by a build-side key and constant, looked up" + side,
                      observed.run, find_case("ej_aggregate_build_key"));
    auto const& hull = observed.hooks.hull;
    CHECK(hull.label_lookups > 0,
          "[AGGREGATE by a build-side key and constant%s] no frame looked up", side.c_str());
    ++g_checks;
  }
  expect_ej(ex, t, "ej_top_k", "TOP_K over PAIRS", [](StageProgramBuilder& b) {
    auto const joined = equi(b, on_int32(), true);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    auto const kept = b.top_k(joined,
                              {{b.field_in(joined, trip::kId), true, true},
                               {b.field_in(joined, kVendLabel), false, false}},
                              5);
    pairs_result(b, kept);
  });
  g_with_zone = true;
  expect_ej(ex, t, "ej_chain", "SPATIAL_JOIN chained on EQUI_JOIN pages",
            [](StageProgramBuilder& b) {
              auto const joined = equi(b, on_text(), false, CUGEO_GEOMETRY_CUDF_JOIN_INNER, true);
              auto const zones = all_zones(b);
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
              auto const chained = b.join(
                  joined, zones,
                  sb::spatial_predicate(b, "spatial:within", pickup_of(b, joined),
                                        boundary_of(b, zones)),
                  CUGEO_GEOMETRY_CUDF_JOIN_INNER);
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
              b.result(b.aggregate(
                  chained, {b.field_in(chained, kVendLabel), b.field_in(chained, zone::kZoneId)},
                  {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                  {{kOutLabel, "label", sb::text(false)},
                   {kOutA, "zone_id", sb::int64(false)},
                   {kOutB, "rows", sb::int64(false)}}));
            });
  g_with_zone = false;
}

// With both inputs resident, the input with fewer rows builds, the right one
// on a tie: vend (7 rows) on either side of trip (48 rows), for every join
// kind, keys alone and with a residual, and trip filtered to as many rows
// as vend and to fewer (contracts/equi-join.md, "Build side"). Each result
// equals the oracle (the right-build answer), and a SEMI or ANTI join's rows
// come in left order, the one order the contract defines.
void build_side(Executor& ex, EjTables& t) {
  struct Kind final {
    std::uint64_t join;
    char const* trip_left;
    char const* vend_left;
  };
  struct Condition final {
    char const* suffix;
    On on;
  };
  for (auto const& condition : {Condition{"", on_text()}, Condition{"_residual", on_residual()}}) {
    for (auto const& kind :
         {Kind{CUGEO_GEOMETRY_CUDF_JOIN_INNER, "ej_text", "ej_text"},
          Kind{CUGEO_GEOMETRY_CUDF_JOIN_LEFT, "ej_left_text", "ej_left_vend"},
          Kind{CUGEO_GEOMETRY_CUDF_JOIN_SEMI, "sj_trip_vend_semi", "sj_vend_trip_semi"},
          Kind{CUGEO_GEOMETRY_CUDF_JOIN_ANTI, "sj_trip_vend_anti", "sj_vend_trip_anti"}}) {
      auto const filtering = kind.join == CUGEO_GEOMETRY_CUDF_JOIN_SEMI || kind.join == CUGEO_GEOMETRY_CUDF_JOIN_ANTI;
      for (auto const vend_left : {false, true}) {
        auto name = std::string{vend_left ? kind.vend_left : kind.trip_left};
        if (*condition.suffix != '\0') {
          if (kind.join == CUGEO_GEOMETRY_CUDF_JOIN_INNER) name = "ej_residual";
          else if (kind.join == CUGEO_GEOMETRY_CUDF_JOIN_LEFT && vend_left) continue;
          else if (kind.join == CUGEO_GEOMETRY_CUDF_JOIN_LEFT) name = "ej_left_residual";
          else name += condition.suffix;
        }
        auto const check = name + (vend_left ? " vend left" : " trip left") + " build side";
        auto const observed = run_ej(ex, t, nullptr, 0, [&](StageProgramBuilder& b) {
          auto const joined = equi(b, condition.on, vend_left, kind.join);
          if (!filtering) {
            pairs_result(b, joined, kind.join == CUGEO_GEOMETRY_CUDF_JOIN_LEFT && vend_left,
                         kind.join == CUGEO_GEOMETRY_CUDF_JOIN_LEFT && !vend_left);
            return;
          }
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          b.result(vend_left ? b.project(joined, {b.field_in(joined, kVendLabel)},
                                         {{kOutLabel, "label", sb::text(false)}})
                             : b.project(joined, {b.field_in(joined, trip::kId)},
                                         {{kOutId, "id", sb::int64(false)}}));
        });
        compare_or_status(check, observed.run, find_case(name));
        auto const& h = observed.hooks;
        CHECK(h.equi_join_builds == 1 && h.equi_join_left_builds == (vend_left ? 1U : 0U),
              "[%s] %llu builds, %llu on the left input; want one, on vend", check.c_str(),
              static_cast<unsigned long long>(h.equi_join_builds),
              static_cast<unsigned long long>(h.equi_join_left_builds));
        ++g_checks;
        if (!filtering || observed.run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) continue;
        std::vector<std::string> left_order;
        for (std::size_t r = 0; r < (vend_left ? oracle::kVendRows : oracle::kTripRows); ++r) {
          left_order.push_back(vend_left ? std::string{oracle::kVendLabel[r]}
                                         : std::to_string(*oracle::kTripId[r]));
        }
        auto const& column = observed.run.result->columns.at(0);
        std::size_t next = 0;
        for (std::uint64_t r = 0; r < observed.run.result->rows; ++r) {
          auto const at = std::find(left_order.begin() + static_cast<std::ptrdiff_t>(next),
                                    left_order.end(),
                                    native_cell(column, r, vend_left ? 's' : 'i'));
          CHECK(at != left_order.end(), "[%s] row %llu out of left order", check.c_str(),
                static_cast<unsigned long long>(r));
          next = static_cast<std::size_t>(at - left_order.begin()) + 1;
        }
        ++g_checks;
      }
    }
  }
  // Trip filtered to the ids below `bound` JOIN vend: 7 trip rows tie vend's
  // 7, so the right input builds; 6 make trip the smaller input, which
  // builds although the LEFT join preserves it and has a residual. The
  // expected rows are the oracle rows of the unfiltered join whose trip id is
  // below `bound`: a filter on the left input of an INNER or LEFT join
  // selects exactly those rows.
  struct Narrowed final {
    char const* name;
    std::uint64_t join;
    On on;
    std::int64_t bound;
    bool left_builds;
  };
  for (auto const& c : {Narrowed{"ej_text", CUGEO_GEOMETRY_CUDF_JOIN_INNER, on_text(), 1007, false},
                        Narrowed{"ej_left_residual", CUGEO_GEOMETRY_CUDF_JOIN_LEFT, on_residual(), 1006, true}}) {
    auto const check = std::string{c.name} + " trip id < " + std::to_string(c.bound) +
                       " build side";
    auto const observed = run_ej(ex, t, nullptr, 0, [&](StageProgramBuilder& b) {
      auto trips = trip_read(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      trips = b.filter(trips, sb::compare(b, "core:less_than", "int64",
                                          {b.field_in(trips, trip::kId),
                                           b.literal(sb::int64(false), true,
                                                     sb::signed_bits(c.bound))}));
      auto const vend = vend_read(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      pairs_result(b, b.join(trips, vend, c.on(b, trips, vend), c.join), false,
                   c.join == CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    });
    auto narrowed = find_case(c.name);
    auto const width = std::strlen(narrowed.types);
    std::vector<char const*> cells;
    for (std::size_t r = 0; r < narrowed.rows; ++r) {
      if (std::stoll(narrowed.cells[r * width]) >= c.bound) continue;
      cells.insert(cells.end(), narrowed.cells + r * width, narrowed.cells + (r + 1) * width);
    }
    narrowed.rows = cells.size() / width;
    narrowed.cells = cells.data();
    compare_case(check, observed.run, narrowed);
    auto const& h = observed.hooks;
    CHECK(h.equi_join_builds == 1 && h.equi_join_left_builds == (c.left_builds ? 1U : 0U),
          "[%s] %llu builds, %llu on the left input; want one, on the %s input", check.c_str(),
          static_cast<unsigned long long>(h.equi_join_builds),
          static_cast<unsigned long long>(h.equi_join_left_builds),
          c.left_builds ? "left" : "right");
    ++g_checks;
  }
}

// A residual's row error under LIMIT n (contracts/limit.md), the re_ej_*
// cases of oracle_limit_row_error_cases.py: trip rows 1001 and 1003 (and
// 1000 for ANTI) JOIN vend ON the vendor AND 1.0 / (passengers - code - 2) <
// 0, which holds on 1001's pair with v1 and divides by zero on 1003's with
// v7. `_enough` keeps the one row that raises nothing, `_few` asks for two;
// ANTI has no `_enough` case, as PostgreSQL's plan can raise there. The
// re_ej_wrapped_* cases read 10 / (passengers - code - 2) in int8 through
// IS NULL OR t.id = 1001, which is TRUE on 1003's pair once its division
// yields NULL: the pair still raised and is not kept. `wrapped` runs the
// re_ej_wrapped_* cases, else the re_ej_* ones.
void limit_residual_errors(Executor& ex, EjTables& t, bool wrapped_cases) {
  auto const quotient = [](StageProgramBuilder& b, std::uint64_t trips, std::uint64_t vend) {
    auto const call = [&](char const* name, char const* detail, std::uint64_t left,
                          std::uint64_t right) {
      return b.call(name, detail, {left, right},
                    sb::float64(sb::any_nullable(b, {left, right})));
    };
    auto const literal = [&](double value) {
      return b.literal(sb::float64(false), true, sb::float_bits(value));
    };
    auto const difference =
        call("core:subtract", "float64", sb::to_float64(b, b.field_in(trips, trip::kPassengers)),
             sb::to_float64(b, b.field_in(vend, kVendCode)));
    auto const divisor = call("core:subtract", "float64", difference, literal(2.0));
    return call("core:divide", "float64_checked", literal(1.0), divisor);
  };
  auto const negative = on_both(on_text(), [=](StageProgramBuilder& b, std::uint64_t trips,
                                               std::uint64_t vend) {
    return sb::compare(b, "core:less_than", "float64",
                       {quotient(b, trips, vend),
                        b.literal(sb::float64(false), true, sb::float_bits(0.0))});
  });
  auto const wrapped = on_both(on_text(), [](StageProgramBuilder& b, std::uint64_t trips,
                                             std::uint64_t vend) {
    auto const int8 = [&](char const* name, std::uint64_t left, std::uint64_t right) {
      return b.call(name, "int64_int64", {left, right},
                    sb::int64(sb::any_nullable(b, {left, right})));
    };
    auto const literal = [&](std::int64_t value) {
      return b.literal(sb::int64(false), true, sb::signed_bits(value));
    };
    auto const difference =
        int8("core:subtract", sb::to_int64(b, b.field_in(trips, trip::kPassengers)),
             sb::to_int64(b, b.field_in(vend, kVendCode)));
    auto const quotient =
        int8("core:divide", literal(10), int8("core:subtract", difference, literal(2)));
    return sb::or_(b, sb::is_null(b, quotient),
                   sb::compare(b, "core:equal", "int64",
                               {b.field_in(trips, trip::kId), literal(1001)}));
  });
  {
    auto const prefix = wrapped_cases ? "re_ej_wrapped_" : "re_ej_";
    auto const on = wrapped_cases ? wrapped : negative;
    for (auto const& kind :
         {std::pair{CUGEO_GEOMETRY_CUDF_JOIN_INNER, "inner"}, std::pair{CUGEO_GEOMETRY_CUDF_JOIN_LEFT, "left"},
          std::pair{CUGEO_GEOMETRY_CUDF_JOIN_SEMI, "semi"}, std::pair{CUGEO_GEOMETRY_CUDF_JOIN_ANTI, "anti"}}) {
      auto const join = kind.first;
      auto const filtering = join == CUGEO_GEOMETRY_CUDF_JOIN_SEMI || join == CUGEO_GEOMETRY_CUDF_JOIN_ANTI;
      auto const ids = join == CUGEO_GEOMETRY_CUDF_JOIN_ANTI ? std::vector<std::int64_t>{1000, 1001, 1003}
                                               : std::vector<std::int64_t>{1001, 1003};
      for (auto const& rows_asked : {std::pair{"enough", 1}, std::pair{"few", 2}}) {
        if (join == CUGEO_GEOMETRY_CUDF_JOIN_ANTI && rows_asked.second == 1) continue;
        auto const limit = rows_asked.second;
        auto const oracle = std::string{prefix} + kind.second + "_" + rows_asked.first;
        expect_ej(
            ex, t, oracle.c_str(), oracle,
            [&](StageProgramBuilder& b) {
              auto trips = trip_read(b);
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              std::vector<std::uint64_t> listed{b.field_in(trips, trip::kId)};
              for (auto const id : ids) {
                listed.push_back(b.literal(sb::int64(false), true, sb::signed_bits(id)));
              }
              trips = b.filter(trips, sb::compare(b, "core:in_list", "int64", listed));
              auto const vend = vend_read(b);
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
              auto const joined = b.join(trips, vend, on(b, trips, vend), join);
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              std::vector<std::uint64_t> items{b.field_in(joined, trip::kId)};
              std::vector<sb::FieldSpec> outputs{{kOutId, "id", b.occurrence_type(items[0])}};
              if (!filtering) {
                items.push_back(b.field_in(joined, kVendLabel));
                outputs.push_back({kOutLabel, "label", b.occurrence_type(items[1])});
              }
              auto const rows = b.project(joined, items, outputs);
              b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
              b.result(b.limit(rows, static_cast<std::uint64_t>(limit)));
            },
            true);
      }
    }
  }
}

void refusals(Executor& ex, EjTables& t) {
  // The build side is an AGGREGATE over the streamed trips (complete only
  // after the stream) while the probe is the stream itself.
  auto const both = run_ej(ex, t, &t.base.chunks, 0, [](StageProgramBuilder& b) {
    auto const trips = trip_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const vendors = b.aggregate(trips, {b.field_in(trips, trip::kVendor)},
                                     {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                     {{kOutLabel, "vendor2", sb::text(true)},
                                      {kOutA, "rows", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined =
        b.join(trips, vendors,
               sb::compare(b, "core:equal", "text_binary",
                           {b.field_in(trips, trip::kVendor), b.field_in(vendors, kOutLabel)}),
               CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined, {b.field_in(joined, trip::kId)},
                       {{kOutId, "id", sb::int64(false)}}));
  }, false);
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, both.run, "build side after the stream");
  expect_names("build side after the stream", both.run,
               "EQUI_JOIN: stream contract: the resident side depends on the streamed input");
  // Both inputs are pages of upstream equi-joins (trip x vend twice, each
  // projected to its trip id): neither is a resident build side.
  auto const paged = run_ej(ex, t, nullptr, 0, [](StageProgramBuilder& b) {
    auto const ids = [&](std::uint32_t out) {
      auto const joined = equi(b, on_text(), false);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      return b.project(joined, {b.field_in(joined, trip::kId)}, {{out, "id", sb::int64(false)}});
    };
    auto const first = ids(kOutA);
    auto const second = ids(kOutB);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined = b.join(first, second,
                               sb::compare(b, "core:equal", "int64",
                                           {b.field_in(first, kOutA), b.field_in(second, kOutB)}),
                               CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined, {b.field_in(joined, kOutA)}, {{kOutId, "id", sb::int64(false)}}));
  });
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, paged.run, "both sides paged");
  expect_names("both sides paged", paged.run,
               "EQUI_JOIN: both join inputs are pages of upstream joins (the build side must "
               "be resident)");
}


constexpr std::uint32_t kOutE = 726;
constexpr std::uint32_t kOutF = 727;
constexpr std::uint32_t kOutG = 728;

// `pairs` (a join's pages) EQUI_JOINed on `key` (Int64 or Text) to
// `SELECT key, COUNT(*) GROUP BY key` over themselves, then grouped by `key`
// with COUNT(*) and the SUM of the group's count. The group's outputs are
// `group_key`, `group_value`; the result's `out_key`, `out_rows`, `out_sum`.
struct SelfGroup final {
  std::uint32_t key;
  sb::Type key_type;
  char const* equal;
  std::uint32_t group_key, group_value, out_key, out_rows, out_sum;
};

std::uint64_t self_group(StageProgramBuilder& b, std::uint64_t pairs, SelfGroup const& g,
                         bool result) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const groups = b.aggregate(pairs, {b.field_in(pairs, g.key)},
                                  {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                  {{g.group_key, "key2", g.key_type},
                                   {g.group_value, "c", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const chained =
      b.join(pairs, groups,
             sb::compare(b, "core:equal", g.equal,
                         {b.field_in(pairs, g.key), b.field_in(groups, g.group_key)}),
             CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  if (!result) return chained;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  return b.aggregate(chained, {b.field_in(chained, g.key)},
                     {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                      {sb::AggKind::SUM, b.field_in(chained, g.group_value),
                       sb::decimal(38, 0, true)}},
                     {{g.out_key, "key", g.key_type},
                      {g.out_rows, "rows", sb::int64(false)},
                      {g.out_sum, "sum", sb::decimal(38, 0, true)}});
}

// The chained join's resident side waits for a whole pass of the root join:
// resident, the root's page loop runs once more per such dependency (one
// index / hash build per join throughout) and the result equals PostgreSQL's;
// with the root stream-driven, that would be a second pass over the stream,
// refused before any device work.
void self_cycles(Executor& ex, EjTables& t) {
  struct Shape final {
    char const* oracle;
    bool spatial_root;
    bool twice;
  };
  for (auto const shape : {Shape{"ej_self_group", false, false},
                           Shape{"sj2_self_group", true, false},
                           Shape{"sj2_self_group_twice", true, true}}) {
    Program const build = [&](StageProgramBuilder& b) {
      if (!shape.spatial_root) {
        SelfGroup const labels{kVendLabel, sb::text(false), "text_binary", kOutLabel,
                               kOutA, kOutB, kOutC, kOutD};
        b.result(self_group(b, equi(b, on_text(), false), labels, true));
        return;
      }
      auto const pairs = within_join(b, all_trips(b), all_zones(b));
      SelfGroup const first{zone::kZoneId, sb::int64(false), "int64", kOutA,
                            kOutB, kOutC, kOutD, kOutE};
      if (!shape.twice) {
        b.result(self_group(b, pairs, first, true));
        return;
      }
      SelfGroup const second{zone::kZoneId, sb::int64(false), "int64", kOutC,
                             kOutD, kOutE, kOutF, kOutG};
      b.result(self_group(b, self_group(b, pairs, first, false), second, true));
    };
    g_with_zone = shape.spatial_root;
    std::uint64_t const passes = shape.twice ? 3 : 2;
    std::uint64_t const builds = shape.spatial_root ? (shape.twice ? 2 : 1) : 2;
    for (auto const streamed : {false, true}) {
      for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
        auto const observed = run_ej(ex, t, streamed ? &t.base.chunks : nullptr, capacity, build,
                                     !shape.spatial_root);
        auto const check = std::string{shape.oracle} + (streamed ? " streamed" : " resident") +
                           " capacity " + std::to_string(capacity);
        ++g_checks;
        if (streamed) {
          expect_refused(check.c_str(), observed.run, observed.hooks,
                         "EQUI_JOIN: the resident side depends on the join driving the other "
                         "side, which needs a second pass over the streamed input",
                         true);
          continue;
        }
        compare_or_status(check, observed.run, find_case(shape.oracle));
        auto const& h = observed.hooks;
        CHECK(h.equi_join_builds == builds, "[%s] %llu hash builds, want %llu", check.c_str(),
              static_cast<unsigned long long>(h.equi_join_builds),
              static_cast<unsigned long long>(builds));
        if (shape.spatial_root) {
          CHECK(h.spatial_join_runs == passes && h.spatial_join_index_preparations == 1,
                "[%s] %llu passes over %llu index preparations, want %llu over one",
                check.c_str(), static_cast<unsigned long long>(h.spatial_join_runs),
                static_cast<unsigned long long>(h.spatial_join_index_preparations),
                static_cast<unsigned long long>(passes));
        }
      }
    }
  }
  g_with_zone = false;
}


Run run_f8(Executor& ex, EjTables& t, bool streamed, Program const& build) {
  StageProgramBuilder b;
  build(b);
  return ex.run(b, {{kF8, t.f8}}, streamed ? &t.f8_chunks : nullptr);
}

std::uint64_t f8_read(StageProgramBuilder& b) {
  return b.read(kF8, kF8RowsDomain,
                {{kF8Ord, "ord", sb::int64(false)},
                 {kF8Grp, "grp", sb::text(true)},
                 {kF8V, "v", sb::float64(true)}});
}

std::uint64_t f8_filter(StageProgramBuilder& b, std::uint64_t rows, char const* group) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  if (group == nullptr) {
    return b.filter(rows, sb::compare(b, "core:less_than", "int64",
                                      {b.field_in(rows, kF8Ord),
                                       b.literal(sb::int64(false), true,
                                                 sb::signed_bits(oracle::kF8Ok))}));
  }
  return b.filter(rows, sb::compare(b, "core:equal", "text_binary",
                                    {b.field_in(rows, kF8Grp), b.literal_text(group)}));
}

Program f8_average(char const* group, bool keyed, sb::AggKind kind) {
  return [=](StageProgramBuilder& b) {
    auto const rows = f8_filter(b, f8_read(b), group);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
                  keyed ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    std::vector<std::uint64_t> keys;
    std::vector<sb::FieldSpec> outputs;
    if (keyed) {
      keys.push_back(b.field_in(rows, kF8Grp));
      outputs.push_back({kOutLabel, "grp", sb::text(true)});
    }
    outputs.push_back({kOutA, "average", sb::float64(true)});
    b.result(b.aggregate(rows, keys, {{kind, b.field_in(rows, kF8V), sb::float64(true)}},
                         outputs));
  };
}

// Result cells of one run, for the run-to-run determinism check.
std::vector<std::string> cells(Run const& run, char const* types) {
  std::vector<std::string> out;
  if (!run.result.has_value()) return out;
  for (std::uint64_t r = 0; r < run.result->rows; ++r) {
    std::string row;
    for (std::size_t c = 0; c < run.result->columns.size(); ++c) {
      row += native_cell(run.result->columns[c], r, types[c]) + ",";
    }
    out.push_back(row);
  }
  std::sort(out.begin(), out.end());
  return out;
}

// ORDERED over a SORT, TOP_K or LIMIT of f8 (rows ord < F8_OK), or over a
// CONSTANT_JOIN's row side (f8 x its own row count): the fold follows the
// order those deliver (ord DESC, the 20 largest ord DESC, the first 20 rows,
// source order).
enum class F8Over : std::uint8_t { kSort, kTopK, kLimit, kConstantJoin };
Program f8_ordered_over(F8Over over) {
  return [=](StageProgramBuilder& b) {
    auto rows = f8_filter(b, f8_read(b), nullptr);
    // A key built after its stage begins, so that stage consumes it.
    auto const descending = [&] { return sb::KeySpec{b.field_in(rows, kF8Ord), true, false}; };
    switch (over) {
      case F8Over::kSort:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.sort(rows, {descending()});
        break;
      case F8Over::kTopK:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        rows = b.top_k(rows, {descending()}, 20);
        break;
      case F8Over::kLimit:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.limit(rows, 20);
        break;
      case F8Over::kConstantJoin: {
        auto const all = f8_read(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        auto const count = b.aggregate(all, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                       {{kOutD, "rows", sb::int64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.constant_join(rows, count);
        break;
      }
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(rows, {b.field_in(rows, kF8Grp)},
                         {{sb::AggKind::AVG_ORDERED, b.field_in(rows, kF8V), sb::float64(true)}},
                         {{kOutLabel, "grp", sb::text(true)},
                          {kOutA, "average", sb::float64(true)}}));
  };
}

void ordered_float8(Executor& ex, EjTables& t) {
  struct Shape final {
    char const* name;
    char const* group;
    bool keyed;
  };
  for (auto const& shape : {Shape{"f8_ordered", nullptr, true},
                            Shape{"f8_ordered_keyless", "c", false},
                            Shape{"f8_overflow_sum", "big", false},
                            Shape{"f8_overflow_squares", "sq", false}}) {
    std::optional<std::vector<std::string>> first;
    for (int repeat = 0; repeat < 3; ++repeat) {
      for (auto const streamed : {false, true}) {
        auto const run =
            run_f8(ex, t, streamed, f8_average(shape.group, shape.keyed, sb::AggKind::AVG_ORDERED));
        auto const check = std::string{shape.name} + (streamed ? " streamed" : " resident") +
                           " run " + std::to_string(repeat);
        compare_or_status(check, run, find_case(shape.name));
        if (run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) continue;
        // ORDERED: every run and every chunking gives the same bits.
        auto const got = cells(run, find_case(shape.name).types);
        if (!first.has_value()) first = got;
        CHECK(got == *first, "[%s] differs from the first run", check.c_str());
      }
    }
  }
  struct Over final {
    char const* name;
    F8Over over;
  };
  for (auto const& shape : {Over{"f8_ordered_sorted", F8Over::kSort},
                            Over{"f8_ordered_top_k", F8Over::kTopK},
                            Over{"f8_ordered_limit", F8Over::kLimit},
                            Over{"f8_ordered", F8Over::kConstantJoin}}) {
    // The constant side counts the f8 stream, so it is resident only.
    for (auto const streamed : {false, true}) {
      if (streamed && shape.over == F8Over::kConstantJoin) continue;
      auto const run = run_f8(ex, t, streamed, f8_ordered_over(shape.over));
      compare_or_status(std::string{shape.name} + " over " +
                            (shape.over == F8Over::kConstantJoin ? "a CONSTANT_JOIN" : "rows") +
                            (streamed ? " streamed" : " resident"),
                        run, find_case(shape.name));
    }
  }
  // TOLERANCE: the unordered sum, within the Float64 tolerance.
  for (auto const streamed : {false, true}) {
    auto const run =
        run_f8(ex, t, streamed, f8_average("k", false, sb::AggKind::AVG));
    compare_case(std::string{"f8_tolerance_keyless"} + (streamed ? " streamed" : " resident"),
                 run, find_case("f8_tolerance_keyless"), CompareOptions{{0}, {}, {}});
  }
}

// The fused KNN average's device transition (the kernel's own entry) over
// group 'c' in input order gives the bits the generic ORDERED fold gives.
void fused_transition_matches(Executor& ex, EjTables& t, Context const& context) {
  std::vector<double> values;
  for (std::size_t i = 0; i < oracle::kF8Rows; ++i) {
    if (std::strcmp(oracle::kF8Grp[i] == nullptr ? "" : oracle::kF8Grp[i], "c") == 0 &&
        oracle::kF8V[i].has_value()) {
      values.push_back(*oracle::kF8V[i]);
    }
  }
  auto const rows = values.size();
  std::vector<std::int32_t> order(rows);
  for (std::size_t i = 0; i < rows; ++i) order[i] = static_cast<std::int32_t>(i);
  std::vector<std::int32_t> labels(rows, 0);
  CurrentContext current(context.cuda());
  double const zero_state[3]{};
  std::uint32_t const zero_status{};
  DeviceBytes d_order(context.cuda(), order.data(), rows * sizeof(std::int32_t));
  DeviceBytes d_labels(context.cuda(), labels.data(), rows * sizeof(std::int32_t));
  DeviceBytes d_values(context.cuda(), values.data(), rows * sizeof(double));
  DeviceBytes d_state(context.cuda(), zero_state, sizeof(zero_state));
  DeviceBytes d_status(context.cuda(), &zero_status, sizeof(zero_status));
  auto* state = const_cast<double*>(d_state.get<double>());
  cudaStream_t stream{};
  CHECK(cudaStreamCreate(&stream) == cudaSuccess, "stream");
  CHECK(cugeo_geometry_cudf_launch_ordered_postgresql_float8_average(
            d_order.get<std::int32_t>(), d_labels.get<std::int32_t>(), d_values.get<double>(),
            rows, 1, state, state + 1, state + 2,
            const_cast<std::uint32_t*>(d_status.get<std::uint32_t>()), stream) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "fused transition launch");
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "fused transition");
  cudaStreamDestroy(stream);
  double host[3]{};
  cuda_check(cuMemcpyDtoH(host, reinterpret_cast<CUdeviceptr>(state), sizeof(host)));
  auto const fused = host[1] / host[0];
  auto const run = run_f8(ex, t, true, f8_average("c", false, sb::AggKind::AVG_ORDERED));
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "generic ordered AVG");
  auto const generic = run.result->columns.at(0).fixed<double>(0);
  CHECK(std::bit_cast<std::uint64_t>(fused) == std::bit_cast<std::uint64_t>(generic),
        "fused %.17g != generic %.17g", fused, generic);
  ++g_checks;
}

// Fails each pool allocation of an EQUI_JOIN run, and of an ORDERED Float8
// AVG run, in turn, as running out of memory. `part` 0 and 1 run the INNER
// and the LEFT join, 2 the ORDERED AVG.
constexpr int kPoolExhaustionParts = 3;

void pool_exhaustion(EjTables& t, Context const& context, int part) {
  auto& native =
      *static_cast<cugeo::geometry::cudf::detail::NativeContextState*>(context.value->native_state());
  auto& state = *native.device_memory().state();
  CHECK(native.device_memory().pool() != nullptr, "the context has no device pool");
  auto const pool = std::make_shared<FailingPool::Shared>(state);
  state.upstream = ::cuda::mr::any_resource<::cuda::mr::device_accessible>{FailingPool{pool}};
  std::uint64_t split_recoveries = 0;
  if (part < 2) {
    Executor executor{context};
    executor.after_execute = [&] { pool->armed = false; };
    struct Program final {
      char const* name;
      std::uint64_t kind;
    };
    Program const programs[] = {{"ej_text", CUGEO_GEOMETRY_CUDF_JOIN_INNER},
                                {"ej_left_text", CUGEO_GEOMETRY_CUDF_JOIN_LEFT}};
    for (auto const program : {programs[part]}) {
      auto const build = [&](StageProgramBuilder& b) {
        auto const left = program.kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
        pairs_result(b, equi(b, on_text(), false, program.kind), false, left);
      };
      for (auto const streamed : {false, true}) {
        auto const tag = std::string{program.name} + (streamed ? " streamed" : " resident");
        auto const run = [&] {
          pool->allocations = 0;
          pool->failures = 0;
          pool->armed = true;
          return run_ej(executor, t, streamed ? &t.base.chunks : nullptr, 0, build);
        };
        auto const whole = run();
        auto const allocations = pool->allocations.load();
        compare_or_status(tag + " whole", whole.run, find_case(program.name));
        CHECK(pool->failures == 0 && allocations != 0, "[%s] %llu allocations", tag.c_str(),
              static_cast<unsigned long long>(allocations));
        std::uint64_t recovered = 0;
        std::uint64_t split = 0;
        std::uint64_t refused = 0;
        for (std::uint64_t at = 1; at <= allocations; ++at) {
          auto const label = tag + " pool exhausted at allocation " + std::to_string(at);
          pool->fail_at = at;
          auto const got = run();
          pool->fail_at = 0;
          CHECK(pool->failures == 1, "[%s] %llu failures", label.c_str(),
                static_cast<unsigned long long>(pool->failures.load()));
          if (got.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
            compare_or_status(label, got.run, find_case(program.name));
            ++recovered;
            if (got.hooks.equi_join_probe_splits != 0) ++split;
          } else {
            CHECK(got.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "[%s] status %d (%s)",
                  label.c_str(), got.run.status, got.run.message.c_str());
            CHECK(got.hooks.equi_join_probe_splits == 0, "[%s] split, then refused",
                  label.c_str());
            ++refused;
          }
          g_checks += 2;
        }
        std::printf("pool exhausted %s: %llu allocations, %llu recovered (%llu by probing "
                    "halves), %llu refused\n",
                    tag.c_str(), static_cast<unsigned long long>(allocations),
                    static_cast<unsigned long long>(recovered),
                    static_cast<unsigned long long>(split),
                    static_cast<unsigned long long>(refused));
        std::fflush(stdout);
        split_recoveries += split;
        auto const again = run();
        compare_or_status(tag + " after the failures", again.run, find_case(program.name));
      }
    }
  }
  if (part == 2) {
    // ORDERED Float8 AVG: its key levels' hash tables come from the current
    // device resource, which routes to the failing pool.
    Executor executor{context};
    executor.after_execute = [&] { pool->armed = false; };
    for (auto const streamed : {false, true}) {
      auto const tag = std::string{"f8_ordered"} + (streamed ? " streamed" : " resident");
      auto const run = [&] {
        pool->allocations = 0;
        pool->failures = 0;
        pool->armed = true;
        return run_f8(executor, t, streamed, f8_average(nullptr, true, sb::AggKind::AVG_ORDERED));
      };
      auto const whole = run();
      auto const allocations = pool->allocations.load();
      compare_or_status(tag + " whole", whole, find_case("f8_ordered"));
      CHECK(pool->failures == 0 && allocations != 0, "[%s] %llu allocations", tag.c_str(),
            static_cast<unsigned long long>(allocations));
      std::uint64_t recovered = 0;
      std::uint64_t refused = 0;
      for (std::uint64_t at = 1; at <= allocations; ++at) {
        auto const label = tag + " pool exhausted at allocation " + std::to_string(at);
        pool->fail_at = at;
        auto const got = run();
        pool->fail_at = 0;
        CHECK(pool->failures == 1, "[%s] %llu failures", label.c_str(),
              static_cast<unsigned long long>(pool->failures.load()));
        if (got.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
          compare_or_status(label, got, find_case("f8_ordered"));
          ++recovered;
        } else {
          CHECK(got.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, "[%s] status %d (%s)", label.c_str(),
                got.status, got.message.c_str());
          ++refused;
        }
      }
      std::printf("pool exhausted %s: %llu allocations, %llu recovered, %llu refused\n",
                  tag.c_str(), static_cast<unsigned long long>(allocations),
                  static_cast<unsigned long long>(recovered),
                  static_cast<unsigned long long>(refused));
      std::fflush(stdout);
      compare_or_status(tag + " after the failures", run(), find_case("f8_ordered"));
    }
  }
  state.upstream = std::move(pool->pool);
  if (part < 2) CHECK(split_recoveries != 0, "no failure was recovered by probing halves");
}

}

// GROUP BY a resident build input's Text key: the build input holds 2^20
// rows, each its own 64-byte name, and streamed probe row j (of
// `fact_rows`, in chunks of `chunk_rows`) matches build row j % `matched`
// with value `matched` - j % `matched`, under relational envelope
// `relational`; with `top`, a TOP_K keeps the `top` groups of greatest
// total, those of the first build rows; `unlabel_failures` sets the test
// hook of that name, which the run must use up. Checks the run's rows against a host
// model and returns its labelling counters.
constexpr std::uint64_t kDimRows = std::uint64_t{1} << 20;

stage::Env::Hulls grouped_names(std::string const& label, std::uint64_t relational,
                                std::uint64_t matched, std::uint64_t fact_rows,
                                std::uint64_t chunk_rows, std::uint64_t top = 0,
                                std::uint64_t unlabel_failures = 0) {
  ContextResources resources;
  resources.maximum_rows = kDimRows;
  resources.input_device_bytes = 512 * kMiB;
  resources.relational_device_bytes = relational;
  resources.composite_device_bytes = resources.input_device_bytes +
                                     resources.spatial_device_bytes +
                                     resources.relational_device_bytes +
                                     resources.export_device_bytes + 16;
  Context context{resources};
  Executor ex{context};
  constexpr std::uint32_t kDimKey = 960;
  constexpr std::uint32_t kDimName = 961;
  constexpr std::uint32_t kFactKey = 962;
  constexpr std::uint32_t kFactValue = 963;
  auto const name = [](std::uint64_t key) {
    char text[65];
    std::snprintf(text, sizeof text, "%064llu", static_cast<unsigned long long>(key));
    return std::string{text};
  };
  std::vector<std::string> names;
  std::vector<std::optional<std::int64_t>> dim_keys;
  for (std::uint64_t i = 0; i < kDimRows; ++i) {
    names.push_back(name(i));
    dim_keys.emplace_back(static_cast<std::int64_t>(i));
  }
  std::vector<char const*> name_ptrs;
  for (auto const& value : names) name_ptrs.push_back(value.c_str());
  TableImport dim_table(context, kDimRows);
  dim_table.fixed<std::int64_t>(kDimKey, "k", sb::int64(false), dim_keys);
  dim_table.text(kDimName, "name", sb::text(false), name_ptrs);
  auto* dim = dim_table.import("dim", "dim_rows");
  // Fact row j: key j % matched, value j.
  Chunks chunks;
  chunks.input_id = "fact";
  chunks.total_rows = fact_rows;
  std::vector<std::size_t> bounds;
  for (std::uint64_t row = 0; row <= fact_rows; row += chunk_rows) bounds.push_back(row);
  append_chunks(chunks, bounds, [&](std::size_t begin, std::size_t end) {
    std::vector<std::optional<std::int64_t>> keys;
    std::vector<std::optional<std::int32_t>> values;
    for (auto j = begin; j < end; ++j) {
      keys.emplace_back(static_cast<std::int64_t>(j % matched));
      values.emplace_back(static_cast<std::int32_t>(matched - j % matched));
    }
    TableImport table(context, end - begin);
    table.fixed<std::int64_t>(kFactKey, "k", sb::int64(false), keys);
    table.fixed<std::int32_t>(kFactValue, "v", sb::int32(false), values);
    return table.import("fact", "fact_rows");
  });
  StageProgramBuilder b;
  auto const facts = b.read("fact", "fact_rows",
                            {{kFactKey, "k", sb::int64(false)}, {kFactValue, "v", sb::int32(false)}});
  auto const dims = b.read("dim", "dim_rows",
                           {{kDimKey, "k", sb::int64(false)}, {kDimName, "name", sb::text(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const joined = b.join(
      facts, dims,
      sb::compare(b, "core:equal", "int64", {b.field_in(facts, kFactKey), b.field_in(dims, kDimKey)}),
      CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const grouped =
      b.aggregate(joined, {b.field_in(joined, kDimName)},
                  {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                   {sb::AggKind::SUM, b.field_in(joined, kFactValue), sb::int64(true)}},
                  {{kOutLabel, "name", sb::text(false)},
                   {kOutA, "rows", sb::int64(false)},
                   {kOutB, "total", sb::int64(true)}});
  if (top == 0) {
    b.result(grouped);
  } else {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(grouped, {{b.field_in(grouped, kOutB), true, false}}, top));
  }
  auto const groups = top == 0 ? matched : top;
  stage::StageRuntimeTestHooks hooks;
  hooks.unlabel_failures = unlabel_failures;
  stage::set_stage_runtime_test_hooks(&hooks);
  auto const run = ex.run(b, {{"fact", chunks.tables.front()}, {"dim", dim}}, &chunks);
  stage::set_stage_runtime_test_hooks(nullptr);
  CHECK(hooks.unlabel_failures == 0, "%s %llu injected key move failures left", label.c_str(),
        static_cast<unsigned long long>(hooks.unlabel_failures));
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result->rows == groups,
        "%s status %d (%s), %llu rows", label.c_str(), run.status, run.message.c_str(),
        static_cast<unsigned long long>(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS
                                            ? run.result->rows
                                            : 0));
  std::map<std::string, std::pair<std::int64_t, std::int64_t>> want;
  for (std::uint64_t j = 0; j < fact_rows; ++j) {
    auto& group = want[name(j % matched)];
    ++group.first;
    group.second += static_cast<std::int64_t>(matched - j % matched);
  }
  if (top != 0) {
    std::vector<std::int64_t> totals;
    for (auto const& [key, group] : want) totals.push_back(group.second);
    std::nth_element(totals.begin(), totals.begin() + static_cast<std::ptrdiff_t>(top - 1),
                     totals.end(), std::greater<>{});
    auto const least = totals[top - 1];
    std::erase_if(want, [&](auto const& entry) { return entry.second.second < least; });
  }
  std::size_t differing = 0;
  for (std::size_t r = 0; r < run.result->rows; ++r) {
    auto const key = run.result->columns[0].text(r);
    auto const found = want.find(key);
    if (found == want.end() || found->second.first != run.result->columns[1].integer(r) ||
        found->second.second != run.result->columns[2].integer(r)) {
      ++differing;
      continue;
    }
    want.erase(found);
  }
  CHECK(differing == 0 && want.empty(), "%s %zu rows differ from the host model, %zu missing",
        label.c_str(), differing, want.size());
  g_checks += 3;
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(dim);
  return hooks.hull;
}

// The tight envelopes hold the join and its pages (Int64 text mode widens
// the build names) but not labelling every build row.
std::uint64_t tight_envelope() { return (int64_text_mode() ? 112 : 40) * kMiB; }

// 4096 probe rows match 8 build names. Labelling every build name (64 MiB of
// characters) fits only the roomy envelope, so the build input is labelled
// once there (the dictionary holds 2^20 tuples) and each page is looked up
// in the tight one (it holds the 8 matched).
void labels_bounded() {
  constexpr std::uint64_t kMatched = 8;
  for (auto const labelled : {false, true}) {
    auto const relational = labelled ? 1024 * kMiB : tight_envelope();
    auto const label =
        std::string{"[labels bounded, "} + std::to_string(relational / kMiB) + " MiB]";
    auto const hull = grouped_names(label, relational, kMatched, 4096, 1024);
    if (labelled) {
      CHECK(hull.label_mapped > 0 && hull.label_lookups == 0 && hull.label_tuples == kDimRows,
            "%s build input not labelled once: %llu mapped, %llu looked up, %llu tuples",
            label.c_str(), static_cast<unsigned long long>(hull.label_mapped),
            static_cast<unsigned long long>(hull.label_lookups),
            static_cast<unsigned long long>(hull.label_tuples));
    } else {
      CHECK(hull.label_mapped == 0 && hull.label_lookups > 0 && hull.label_tuples <= kMatched &&
                hull.label_host_reads == hull.label_lookups,
            "%s pages not looked up: %llu mapped, %llu looked up, %llu tuples, %llu host reads",
            label.c_str(), static_cast<unsigned long long>(hull.label_mapped),
            static_cast<unsigned long long>(hull.label_lookups),
            static_cast<unsigned long long>(hull.label_tuples),
            static_cast<unsigned long long>(hull.label_host_reads));
    }
    ++g_checks;
  }
}

// 2^16 probe rows, in 64 chunks of 1024, each match their own build name, so
// every looked-up page brings 1024 new tuples. The dictionary appends a key
// level per page: each page builds at most two levels amortized (its own,
// and the merges it makes due), and a tuple is copied into at most
// 1 + log_{3/2}(pages) levels, so the labelling's work grows linearly in
// pages up to that logarithm; each page reads the host once.
void labels_paged() {
  constexpr std::uint64_t kMatched = std::uint64_t{1} << 16;
  auto const label = std::string{"[labels paged]"};
  auto const hull = grouped_names(label, 256 * kMiB, kMatched, kMatched, 1024);
  auto const pages = hull.label_lookups;
  CHECK(hull.label_mapped == 0 && pages == kMatched / 1024 && hull.label_tuples == kMatched &&
            hull.label_unresident == 0,
        "%s %llu mapped, %llu looked up, %llu tuples, %llu unresident", label.c_str(),
        static_cast<unsigned long long>(hull.label_mapped), static_cast<unsigned long long>(pages),
        static_cast<unsigned long long>(hull.label_tuples),
        static_cast<unsigned long long>(hull.label_unresident));
  std::uint64_t copies = 1;
  for (std::uint64_t grown = 2; grown < 2 * pages; grown = grown * 3 / 2) ++copies;
  CHECK(hull.label_levels_built <= 2 * pages && hull.label_indexed <= kMatched * copies &&
            hull.label_host_reads == pages,
        "%s %llu levels built, %llu tuples indexed and %llu host reads over %llu pages",
        label.c_str(), static_cast<unsigned long long>(hull.label_levels_built),
        static_cast<unsigned long long>(hull.label_indexed),
        static_cast<unsigned long long>(hull.label_host_reads),
        static_cast<unsigned long long>(pages));
  g_checks += 2;
}

// Every build name matched twice, by 2^21 probe rows in 128 chunks, and the
// 8 groups of greatest total kept, the first 8 build names: the dictionary
// of 2^20 64-byte names cannot stay resident in a 96 MiB envelope (192 MiB
// in Int64 text mode), so the aggregate takes the names by value and
// spills its state. The kept groups are labelled by the first chunk, before
// the dictionary is dropped, and recur after it, so their rows hold state
// from both sides of the move; they equal the 1 GiB envelope's, where the
// build input is labelled once. Run again with the move's preparation
// running out of device memory once: it is retried with the state as it
// was, and the rows are the same.
void labels_unresident() {
  constexpr std::pair<bool, std::uint64_t> kRuns[] = {{false, 0}, {false, 1}, {true, 0}};
  for (auto const& [roomy, failures] : kRuns) {
    auto const relational = roomy ? 1024 * kMiB : (int64_text_mode() ? 192 : 96) * kMiB;
    auto const label = std::string{"[labels unresident, "} + std::to_string(relational / kMiB) +
                       " MiB, " + std::to_string(failures) + " injected]";
    auto const hull =
        grouped_names(label, relational, kDimRows, 2 * kDimRows, kDimRows / 64, 8, failures);
    if (roomy) {
      CHECK(hull.label_unresident == 0 && hull.label_lookups == 0,
            "%s %llu unresident, %llu looked up", label.c_str(),
            static_cast<unsigned long long>(hull.label_unresident),
            static_cast<unsigned long long>(hull.label_lookups));
    } else {
      CHECK(hull.label_unresident == 1 && hull.label_tuples > 0 && hull.label_tuples < kDimRows &&
                hull.spilled_rows > 0,
            "%s %llu unresident, %llu tuples, %llu rows spilled", label.c_str(),
            static_cast<unsigned long long>(hull.label_unresident),
            static_cast<unsigned long long>(hull.label_tuples),
            static_cast<unsigned long long>(hull.spilled_rows));
    }
    ++g_checks;
  }
}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  EjTables t;
  t.base.trip = import_trip(context, 0, oracle::kTripRows);
  t.base.zone = import_zone(context);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  t.base.chunks.input_id = sb::kTrip;
  t.base.chunks.total_rows = oracle::kTripRows;
  append_chunks(t.base.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  t.single.input_id = sb::kTrip;
  t.single.total_rows = oracle::kTripRows;
  std::vector<std::size_t> each;
  for (std::size_t row = 0; row <= oracle::kTripRows; ++row) each.push_back(row);
  append_chunks(t.single, each, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  t.vend = import_vend(context);
  t.f8 = import_f8(context, 0, oracle::kF8Rows);
  // Group rows spread over [0,5) [5,5) [5,13) [13,33): every group spans chunks.
  std::vector<std::size_t> const f8_bounds{0, 5, 5, 13, oracle::kF8Rows};
  t.f8_chunks.input_id = kF8;
  t.f8_chunks.total_rows = oracle::kF8Rows;
  append_chunks(t.f8_chunks, f8_bounds, [&](std::size_t first, std::size_t last) {
    return import_f8(context, first, last);
  });
  {
    Executor executor{context};
    sections.named_only("equi_joins", [&] { equi_joins(executor, t); });
    // equi_joins in kEquiJoinParts shares of its cases, the first with the
    // build-once check.
    for (std::size_t part = 0; part < kEquiJoinParts; ++part) {
      auto const name = "equi_joins_" + std::to_string(part);
      sections(name.c_str(), [&] {
        g_ej_calls = 0;
        g_ej_part = part;
        g_ej_parts = kEquiJoinParts;
        equi_joins(executor, t, part == 0);
        g_ej_parts = 1;
        g_ej_part = 0;
      });
    }
    sections("build_side", [&] { build_side(executor, t); });
    sections("limit_residual_errors", [&] { limit_residual_errors(executor, t, false); });
    sections("limit_residual_errors_wrapped",
             [&] { limit_residual_errors(executor, t, true); });
    sections("refusals", [&] { refusals(executor, t); });
    sections("self_cycles", [&] { self_cycles(executor, t); });
    sections("ordered_float8", [&] { ordered_float8(executor, t); });
    sections("fused_transition_matches", [&] { fused_transition_matches(executor, t, context); });
  }
  sections("labels_bounded", labels_bounded);
  sections("labels_paged", labels_paged);
  sections("labels_unresident", labels_unresident);
  for (int part = 0; part < kPoolExhaustionParts; ++part) {
    auto const name = "pool_exhaustion_" + std::to_string(part);
    sections(name.c_str(), [&] { pool_exhaustion(t, context, part); });
  }
  sections.finish();
  for (auto* chunk : t.base.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : t.single.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : t.f8_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.f8);
  cugeo_geometry_cudf_table_release(t.vend);
  cugeo_geometry_cudf_table_release(t.base.zone);
  cugeo_geometry_cudf_table_release(t.base.trip);
  std::printf("EQUI_JOIN / ordered Float8 AVG (PostgreSQL oracle): %d checks PASS\n", g_checks);
  return 0;
}
