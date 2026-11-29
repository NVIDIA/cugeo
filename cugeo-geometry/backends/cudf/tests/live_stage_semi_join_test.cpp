// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_vend_table.hpp"
#include "spatial_status.hpp"

#include <cugeo_geometry_cuda_test_support/interposer.hpp>

namespace {

enum class SelectionFault { kNone, kUnsupported, kCapacity };
SelectionFault g_selection_fault{};
bool g_selection_fault_fired{};

}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_execute_prepared(
    cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* points, cugeo_geometry_cuda_index* index,
    cugeo_geometry_cuda_prepared_request const* request, cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_stats* stats,
    cugeo_geometry_cuda_diagnostic* diagnostic) {
  using Function = decltype(&cugeo_geometry_cuda_execute_prepared);
  static auto const forward =
      cugeo::geometry::cuda::test_support::next_symbol<Function>("cugeo_geometry_cuda_execute_prepared");
  if (request->consumer == CUGEO_GEOMETRY_CUDA_EXISTS && g_selection_fault != SelectionFault::kNone) {
    g_selection_fault_fired = true;
    *output = nullptr;
    return g_selection_fault == SelectionFault::kUnsupported ? CUGEO_GEOMETRY_CUDA_UNSUPPORTED : CUGEO_GEOMETRY_CUDA_CAPACITY;
  }
  return forward(context, points, index, request, output, stats, diagnostic);
}

namespace {

constexpr std::uint32_t kOutId = 980;
constexpr std::uint32_t kOutLabel = 981;
constexpr std::uint32_t kOutVendor = 982;
constexpr std::uint32_t kOutRows = 983;

struct Kind final {
  char const* name;
  std::uint64_t join;
};
constexpr Kind kKinds[] = {{"semi", CUGEO_GEOMETRY_CUDF_JOIN_SEMI}, {"anti", CUGEO_GEOMETRY_CUDF_JOIN_ANTI}};

std::string case_name(char const* prefix, Kind const& kind, char const* suffix = "") {
  return std::string{prefix} + kind.name + suffix;
}

std::uint64_t int64_literal(StageProgramBuilder& b, std::int64_t value) {
  return b.literal(sb::int64(false), true, sb::signed_bits(value));
}

// t.id < bound.
std::uint64_t id_below(StageProgramBuilder& b, std::uint64_t trips, std::int64_t bound) {
  return sb::compare(b, "core:less_than", "int64",
                     {b.field_in(trips, trip::kId), int64_literal(b, bound)});
}

void result_ids(StageProgramBuilder& b, std::uint64_t kept) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(kept, {b.field_in(kept, trip::kId)}, {{kOutId, "id", sb::int64(false)}}));
}

void result_zones(StageProgramBuilder& b, std::uint64_t kept) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(kept, {b.field_in(kept, zone::kZoneId)},
                     {{kOutZoneId, "zone_id", sb::int64(false)}}));
}

void result_labels(StageProgramBuilder& b, std::uint64_t kept) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(kept, {b.field_in(kept, kVendLabel)},
                     {{kOutLabel, "label", sb::text(false)}}));
}

void point_side(Executor& ex, Tables& t) {
  for (auto const& kind : kKinds) {
    auto const label = std::string{"trip "} + kind.name + " zone";
    expect_oracle(ex, t, case_name("sj_point_", kind).c_str(), label,
                  [&](StageProgramBuilder& b) {
                    auto const trips = all_trips(b);
                    auto const zones = all_zones(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                                          boundary_of(b, zones));
                    result_ids(b, b.join(trips, zones, on, kind.join));
                  });
    expect_oracle(ex, t, case_name("sj_point_", kind, "_residual").c_str(),
                  label + " with a residual", [&](StageProgramBuilder& b) {
                    auto const trips = all_trips(b);
                    auto const zones = all_zones(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const on = sb::and_(
                        b,
                        sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                              boundary_of(b, zones)),
                        sb::not_(b, sb::compare(b, "core:equal", "int64",
                                                {b.field_in(zones, zone::kZoneId),
                                                 int64_literal(b, 1)})));
                    result_ids(b, b.join(trips, zones, on, kind.join));
                  });
    expect_oracle(ex, t, case_name("sj_point_", kind, "_dwithin_count").c_str(),
                  label + " DWithin COUNT(*)", [&](StageProgramBuilder& b) {
                    auto const trips = all_trips(b);
                    auto const zones = all_zones(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const on = sb::dwithin(b, boundary_of(b, zones), pickup_of(b, trips),
                                                radius(b, 0.25));
                    b.result(keyless_count(b, b.join(trips, zones, on, kind.join)));
                  });
    expect_oracle(ex, t, case_name("sj_point_", kind, "_groups").c_str(),
                  label + " grouped by vendor", [&](StageProgramBuilder& b) {
                    auto const trips = b.read(
                        sb::kTrip, sb::kTripRows,
                        sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kVendor}));
                    auto const zones = all_zones(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                                          boundary_of(b, zones));
                    auto const kept = b.join(trips, zones, on, kind.join);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
                    b.result(b.aggregate(kept, {b.field_in(kept, trip::kVendor)},
                                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                         {{kOutVendor, "vendor", sb::text(true)},
                                          {kOutRows, "n", sb::int64(false)}}));
                  });
  }
}

void region_side(Executor& ex, Tables& t) {
  for (auto const& kind : kKinds) {
    auto const label = std::string{"zone "} + kind.name + " trip";
    expect_oracle(ex, t, case_name("sj_zone_", kind).c_str(), label,
                  [&](StageProgramBuilder& b) {
                    auto const zones = all_zones(b);
                    auto const trips = all_trips(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const on = sb::and_(b,
                                             sb::spatial_predicate(b, "spatial:within",
                                                                   pickup_of(b, trips),
                                                                   boundary_of(b, zones)),
                                             id_below(b, trips, 1012));
                    result_zones(b, b.join(zones, trips, on, kind.join));
                  });
    expect_oracle(ex, t, case_name("sj_zone_", kind, "_dwithin").c_str(), label + " DWithin",
                  [&](StageProgramBuilder& b) {
                    auto const zones = all_zones(b);
                    auto const trips = all_trips(b);
                    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                    auto const on = sb::and_(b,
                                             sb::dwithin(b, boundary_of(b, zones),
                                                         pickup_of(b, trips), radius(b, 0.25)),
                                             id_below(b, trips, 1010));
                    result_zones(b, b.join(zones, trips, on, kind.join));
                  });
  }
}

struct ExistencePredicate final {
  char const* name;
  char const* call;
  bool region_first;
};
constexpr ExistencePredicate kExistencePredicates[]{
    {"within", "spatial:within", false},
    {"contains", "spatial:contains", true},
    {"intersects", "spatial:intersects", false},
    {"covers", "spatial:covers", true},
    {"covered_by", "spatial:covered_by", false},
    {"touches", "spatial:touches", false},
    {"point_contains", "spatial:contains", false},
};

std::uint64_t payload_trips(StageProgramBuilder& b) {
  return b.read(sb::kTrip, sb::kTripRows,
                sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kVendor,
                                 trip::kPassengers}));
}

void result_payload(StageProgramBuilder& b, std::uint64_t kept, bool regions,
                    bool repeated = false) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> items{
      b.field_in(kept, regions ? zone::kZoneId : trip::kId),
      b.field_in(kept, regions || repeated ? zone::kName : trip::kVendor)};
  std::vector<sb::FieldSpec> fields{
      {kOutId, "id", sb::int64(false)},
      {kOutLabel, "payload", sb::text(!regions && !repeated)}};
  if (!regions || repeated) {
    items.push_back(b.field_in(kept, trip::kPassengers));
    fields.push_back({kOutRows, "passengers", sb::int32(true)});
  }
  b.result(b.project(kept, std::move(items), std::move(fields)));
}

void existence_filtering(Executor& ex, Tables& t, Kind const& kind) {
  for (auto const regions : {false, true}) {
    auto const side = regions ? "region" : "point";
    auto const expect = [&](char const* suffix, Program const& build,
                            bool resident_only = false) {
      auto const name = std::string{"sj_exists_"} + kind.name + "_" + side + "_" + suffix;
      expect_oracle(ex, t, name.c_str(), name, build, resident_only,
                    [=](Observed const& observed, bool) {
                      if (std::string{suffix} == "empty") return;
                      CHECK(observed.hooks.spatial_join_existence_runs != 0,
                            "[%s] EXISTS selection route was not reached", name.c_str());
                    });
    };
    for (auto const& predicate : kExistencePredicates) {
      expect(predicate.name, [&](StageProgramBuilder& b) {
        auto const trips = payload_trips(b);
        auto const zones = all_zones(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const point = pickup_of(b, trips);
        auto const region = boundary_of(b, zones);
        auto const on = sb::spatial_predicate(b, predicate.call,
                                             predicate.region_first ? region : point,
                                             predicate.region_first ? point : region);
        result_payload(b, b.join(regions ? zones : trips, regions ? trips : zones, on,
                                  kind.join), regions);
      });
    }
    for (auto const empty : {false, true}) {
      expect(empty ? "empty" : "selected", [&](StageProgramBuilder& b) {
        auto trips = payload_trips(b);
        auto zones = all_zones(b);
        if (empty) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const no = b.literal(sb::boolean(false), true, 0);
          if (regions) trips = b.filter(trips, no);
          else zones = b.filter(zones, no);
        } else {
          trips = id_filter(b, trips, trip::kId, {1000,1002,1003,1005,1018,1031,1047});
          zones = id_filter(b, zones, zone::kZoneId, regions ? std::vector<std::int64_t>{1,3,5}
                                                           : std::vector<std::int64_t>{1,3});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          if (regions) zones = b.sort(zones, {{b.field_in(zones, zone::kZoneId), true, false}});
          else trips = b.sort(trips, {{b.field_in(trips, trip::kId), true, false}});
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                              boundary_of(b, zones));
        result_payload(b, b.join(regions ? zones : trips, regions ? trips : zones, on,
                                  kind.join), regions);
      });
    }
    expect("repeated", [&](StageProgramBuilder& b) {
      auto trips = payload_trips(b);
      auto zones = all_zones(b);
      if (regions) zones = id_filter(b, zones, zone::kZoneId, {1,3,5});
      else trips = id_filter(b, trips, trip::kId, {1000,1002,1003,1005,1018,1031,1047});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto repeated = b.join(regions ? trips : zones, regions ? zones : trips,
                              b.literal(sb::boolean(false), true, 1), CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      repeated = b.sort(repeated, {{b.field_in(repeated, trip::kId), true, false},
                                    {b.field_in(repeated, zone::kZoneId), true, false}});
      std::uint64_t opposite{};
      constexpr std::uint32_t kOtherPoint = 984;
      if (regions) {
        auto const other = payload_trips(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const geometry = pickup_of(b, other);
        opposite = b.project(other, {geometry},
                               {{kOtherPoint, "other_point", b.occurrence_type(geometry)}});
      } else {
        opposite = destination_zones(b);
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const point = regions ? b.field_in(opposite, kOtherPoint) : pickup_of(b, repeated);
      auto const region = regions ? boundary_of(b, repeated) : b.field_in(opposite, kRegionD);
      auto const on = sb::spatial_predicate(b, "spatial:within", point, region);
      result_payload(b, b.join(repeated, opposite, on, kind.join), regions, true);
    }, true);
  }
}

void existence_fallback(Executor& ex, Tables& t, Kind const& kind) {
  for (auto const absorbed : {false, true}) {
    auto const name = case_name("sj_exists_", kind, absorbed ? "_error_absorbed" : "_error_demanded");
    expect_oracle(ex, t, name.c_str(), name, [&](StageProgramBuilder& b) {
      auto const trips = payload_trips(b);
      auto const zones = all_zones(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto on = sb::dwithin(b, pickup_of(b, trips), boundary_of(b, zones), radius(b, -0.5));
      if (absorbed) on = sb::and_(b, on, id_below(b, trips, 0));
      result_payload(b, b.join(trips, zones, on, kind.join), false);
    });
  }
  // Operand expressions keep generic execution (contracts/semi-anti-joins.md).
  // The selection provider must therefore be unreachable on this query.
  g_selection_fault = SelectionFault::kUnsupported;
  g_selection_fault_fired = false;
  expect_oracle(ex, t, case_name("sj_exists_", kind, "_guarded").c_str(), "guarded geometry operand",
                [&](StageProgramBuilder& b) {
    auto const trips = payload_trips(b);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const point = pickup_of(b, trips);
    auto const guarded = b.call("core:case_when", "searched_geometry",
                                {id_below(b, trips, 1010), point, point},
                                b.occurrence_type(point));
    auto const on = sb::spatial_predicate(b, "spatial:within", guarded, boundary_of(b, zones));
    result_payload(b, b.join(trips, zones, on, kind.join), false);
  });
  expect_oracle(ex, t, case_name("sj_exists_", kind, "_point_within").c_str(), "LIMIT row-error scope",
                [&](StageProgramBuilder& b) {
    auto const trips = payload_trips(b);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                          boundary_of(b, zones));
    auto const kept = b.join(trips, zones, on, kind.join);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    result_payload(b, b.limit(kept, oracle::kTripRows), false);
  });
  g_selection_fault = SelectionFault::kNone;
  CHECK(!g_selection_fault_fired, "guarded/error scope reached the selection provider");
}

void selection_decline(Executor& ex, Tables& t, Context const& context, Kind const& kind) {
  for (auto const regions : {false, true}) {
    auto const build = [&](StageProgramBuilder& b) {
      auto const trips = payload_trips(b);
      auto const zones = all_zones(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                            boundary_of(b, zones));
      result_payload(b, b.join(regions ? zones : trips, regions ? trips : zones, on,
                                kind.join), regions);
    };
    auto const& expected = find_case(case_name("sj_exists_", kind, regions ? "_region_within" : "_point_within"));
    compare_or_status("selection baseline", run_built(ex, t, false, 0, build).run, expected);
    auto const baseline = context.spatial_owned_bytes();
    for (auto const fault : {SelectionFault::kUnsupported, SelectionFault::kCapacity}) {
      for (auto const streamed : {false, true}) {
        g_selection_fault = fault;
        g_selection_fault_fired = false;
        auto const got = run_built(ex, t, streamed, 0, build);
        g_selection_fault = SelectionFault::kNone;
        CHECK(g_selection_fault_fired, "selection provider refusal did not fire");
        compare_or_status("selection declined", got.run, expected);
        CHECK(context.spatial_owned_bytes() == baseline, "selection decline retained device bytes");
        compare_or_status("selection recovered", run_built(ex, t, streamed, 0, build).run, expected);
        ++g_checks;
      }
    }
  }
}

void anti_chunks(Executor& ex, Tables& t, Context const& context) {
  auto const& expected = find_case("sj_exists_anti_final_chunk");
  auto const& early = find_case("sj_exists_anti_before_final");
  CHECK(early.rows == oracle::kZoneRows && expected.rows != 0 && expected.rows < early.rows,
        "reference fixture needs no early hit and both late-hit and unmatched regions");
  for (auto const replay : {false, true}) {
    Program const build = [=](StageProgramBuilder& b) {
      auto zones = all_zones(b);
      if (replay) {
        auto const input = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
        auto const count = b.aggregate(input, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                        {{985, "input_rows", sb::int64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        zones = b.constant_join(zones, count);
      }
      auto const trips = id_filter(b, payload_trips(b), trip::kId, {1000, 1043});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                            boundary_of(b, zones));
      result_payload(b, b.join(zones, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_ANTI), true);
    };
    compare_or_status("ANTI complete resident", run_built(ex, t, false, 1, build).run, expected);
    t.chunks.rewindable = replay;
    auto const baseline = context.spatial_owned_bytes();
    for (auto const exhaust : {false, true}) {
      t.chunks.exhaust_chunk = exhaust ? t.chunks.tables.size() - 1 : 0;
      t.chunks.exhaust_pulls = exhaust ? 1 : 0;
      auto const got = run_built(ex, t, true, 1, build);
      auto const exhausted = t.chunks.exhausted;
      t.chunks.exhaust_chunk = t.chunks.exhaust_pulls = 0;
      if (got.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        compare_or_status("ANTI waits for the last chunk", got.run, expected);
        CHECK(got.hooks.spatial_join_existence_runs != 0, "ANTI did not consume EXISTS");
        // Rewindable execution re-reads Points after its resident count is final (api.h).
        if (replay) CHECK(t.chunks.rewinds != 0, "ANTI deferred input did not rewind");
      } else {
        expect_status(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, got.run, "ANTI input resource refusal");
        CHECK(exhaust && !got.run.result.has_value(), "incomplete ANTI published rows");
      }
      if (exhaust) CHECK(exhausted != 0, "ANTI input resource boundary not reached");
      CHECK(context.spatial_owned_bytes() == baseline, "ANTI chunk/retry retained SDK bytes");
      compare_or_status("ANTI clean execution after retry", run_built(ex, t, true, 1, build).run,
                        expected);
      ++g_checks;
    }
    t.chunks.rewindable = false;
  }
}

void anti_mixed(Executor& ex, Tables& t, Context const& context) {
  TableImport input(context, oracle::kZoneMixedRows);
  std::vector<std::optional<std::int64_t>> ids(std::begin(oracle::kZoneMixedId),
                                              std::end(oracle::kZoneMixedId));
  input.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
  input.text(zone::kName, "name", sb::text(false),
               slice(oracle::kZoneMixedName, 0, oracle::kZoneMixedRows));
  input.geometry(zone::kBoundaryWkb, "boundary_wkb", true,
                   decode_wkb(context, slice(oracle::kZoneMixedBoundaryWkb, 0,
                                               oracle::kZoneMixedRows), CUGEO_GEOMETRY_CUDA_ANY));
  Tables mixed{t.trip, input.import(sb::kZone, sb::kZoneRows), t.chunks};
  for (auto const regions : {false, true}) {
    auto const* name = regions ? "sj_exists_anti_region_mixed" : "sj_exists_anti_point_mixed";
    expect_oracle(ex, mixed, name, name, [=](StageProgramBuilder& b) {
      auto const trips = payload_trips(b);
      auto const zones = b.read(sb::kZone, sb::kZoneRows,
                                 {{zone::kZoneId, "zone_id", sb::int64(false)},
                                  {zone::kName, "name", sb::text(false)},
                                  {zone::kBoundaryWkb, "boundary_wkb", sb::binary(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const region = sb::geom_from_wkb(b, b.field_in(zones, zone::kBoundaryWkb),
                                            sb::kPointFamily | sb::kRegionFamilies);
      auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), region);
      result_payload(b, b.join(regions ? zones : trips, regions ? trips : zones, on,
                                CUGEO_GEOMETRY_CUDF_JOIN_ANTI), regions);
    }, false, [](Observed const& got, bool) {
      CHECK(got.hooks.spatial_join_existence_runs != 0, "mixed NULL/EMPTY ANTI missed EXISTS");
    });
  }
  cugeo_geometry_cudf_table_release(mixed.zone);
}

void anti_partitions(Executor& ex, Tables& t, Context const& context) {
  auto const import = [&](std::size_t first, std::size_t last) {
    TableImport input(context, last - first);
    std::vector<std::optional<std::int64_t>> ids;
    for (auto row = first; row < last; ++row) ids.push_back(oracle::kTripId[row]);
    input.fixed<std::int64_t>(zone::kZoneId, "point_id", sb::int64(false), ids);
    input.geometry(zone::kBoundaryWkb, "point_wkb", true,
                     decode_wkb(context, slice(oracle::kTripPickupWkb, first, last), CUGEO_GEOMETRY_CUDA_POINT,
                                0, nullptr, sb::kPointFamily));
    return input.import(sb::kZone, sb::kZoneRows);
  };
  Chunks parts;
  parts.input_id = sb::kZone;
  parts.total_rows = oracle::kTripRows;
  std::vector<std::size_t> const bounds{0, 0, 1, 17, 17, 30, oracle::kTripRows, oracle::kTripRows};
  append_chunks(parts, bounds, import);
  auto* const empty = import(0, 0);
  auto* const whole = import(0, oracle::kTripRows);
  auto const build = [](StageProgramBuilder& b) {
    auto const trips = payload_trips(b);
    auto const other = b.read(sb::kZone, sb::kZoneRows,
                               {{zone::kZoneId, "point_id", sb::int64(false)},
                                {zone::kBoundaryWkb, "point_wkb", sb::binary(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::dwithin(b, pickup_of(b, trips),
                                 sb::geom_from_wkb(b, b.field_in(other, zone::kBoundaryWkb),
                                                   sb::kPointFamily), radius(b, 0.5));
    result_payload(b, b.join(trips, other, on, CUGEO_GEOMETRY_CUDF_JOIN_ANTI), false);
  };
  auto const& expected = find_case("sj_exists_anti_empty_partitions");
  for (auto const streamed : {false, true}) {
    StageProgramBuilder resident;
    build(resident);
    compare_or_status("ANTI whole grid", ex.run(resident, {{sb::kTrip, t.trip},
                                                           {sb::kZone, whole}},
                                                   streamed ? &t.chunks : nullptr), expected);
    StageProgramBuilder partitioned;
    build(partitioned);
    auto const got = ex.run(partitioned, {{sb::kTrip, t.trip}, {sb::kZone, empty}},
                             streamed ? &t.chunks : nullptr, &parts);
    compare_or_status("ANTI empty grid partitions", got, expected);
    ++g_checks;
  }
  for (auto* table : parts.tables) cugeo_geometry_cudf_table_release(table);
  cugeo_geometry_cudf_table_release(whole);
  cugeo_geometry_cudf_table_release(empty);
}

// zone_d (the oracle's KNN tie targets) as a second region input: duplicate
// rows, a MultiPolygon touching zone 5's shell, an EMPTY, a NULL and a far
// row.
constexpr char const* kTies = "zone_d";
constexpr char const* kTiesRows = "zone_d_rows";
constexpr std::uint32_t kTieId = 986;
constexpr std::uint32_t kTieName = 987;
constexpr std::uint32_t kTieWkb = 988;

cugeo_geometry_cudf_table* import_ties(Context const& context, std::size_t first, std::size_t last) {
  TableImport input(context, last - first);
  input.fixed<std::int64_t>(kTieId, "zone_id", sb::int64(false),
                            std::vector<std::optional<std::int64_t>>(
                                oracle::kZoneKnnTiesId + first, oracle::kZoneKnnTiesId + last));
  input.text(kTieName, "name", sb::text(false), slice(oracle::kZoneKnnTiesName, first, last));
  input.geometry(kTieWkb, "boundary_wkb", true,
                 decode_wkb(context, slice(oracle::kZoneKnnTiesBoundaryWkb, first, last),
                            CUGEO_GEOMETRY_CUDA_ANY));
  return input.import(kTies, kTiesRows);
}

// Region x region SEMI and ANTI joins over ST_Intersects stop each preserved
// row at its first match (contracts/semi-anti-joins.md): zone_d (NULL and
// EMPTY rows) or zone preserved, with no input streamed, zone_d streamed or
// zone streamed (a streamed right input in chunks smaller than the preserved
// side keeps pair execution); a residual keeps pair execution; preserved
// zones repeated by a cross join keep every repetition.
void region_first_match(Executor& ex, Tables& t, Context const& context, Kind const& kind) {
  auto* const ties = import_ties(context, 0, oracle::kZoneKnnTiesRows);
  Chunks tie_chunks;
  tie_chunks.input_id = kTies;
  tie_chunks.total_rows = oracle::kZoneKnnTiesRows;
  append_chunks(tie_chunks, std::vector<std::size_t>{0, 3, 3, oracle::kZoneKnnTiesRows},
                [&](std::size_t first, std::size_t last) {
                  return import_ties(context, first, last);
                });
  Chunks zone_chunks;
  zone_chunks.input_id = sb::kZone;
  zone_chunks.total_rows = oracle::kZoneRows;
  append_chunks(zone_chunks, std::vector<std::size_t>{0, 2, oracle::kZoneRows},
                [&](std::size_t first, std::size_t last) {
                  return import_zone_rows(context, first, last);
                });
  auto const all_ties = [](StageProgramBuilder& b) {
    return b.read(kTies, kTiesRows, {{kTieId, "zone_id", sb::int64(false)},
                                     {kTieName, "name", sb::text(false)},
                                     {kTieWkb, "boundary_wkb", sb::binary(true)}});
  };
  auto const intersects = [](StageProgramBuilder& b, std::uint64_t ties, std::uint64_t zones) {
    return sb::spatial_predicate(
        b, "spatial:intersects",
        sb::geom_from_wkb(b, b.field_in(ties, kTieWkb), sb::kRegionFamilies),
        boundary_of(b, zones));
  };
  struct Shape final {
    char const* name;
    bool ties_preserved, residual, repeated;
  };
  for (auto const& shape : {Shape{"_ties", true, false, false}, Shape{"_zones", false, false, false},
                            Shape{"_residual", false, true, false},
                            Shape{"_repeated", false, false, true}}) {
    auto const name = case_name("sj_regions_", kind, shape.name);
    auto const build = [&](StageProgramBuilder& b) {
      auto const tie_rows = all_ties(b);
      auto zones = all_zones(b);
      if (shape.repeated) {
        auto const trips = id_filter(b, payload_trips(b), trip::kId, {1000, 1002});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        zones = b.join(zones, trips, b.literal(sb::boolean(false), true, 1), CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto on = intersects(b, tie_rows, zones);
      if (shape.residual) {
        on = sb::and_(b, on, sb::compare(b, "core:less_than", "int64",
                                         {int64_literal(b, 2), b.field_in(tie_rows, kTieId)}));
      }
      auto const kept = shape.ties_preserved ? b.join(tie_rows, zones, on, kind.join)
                                             : b.join(zones, tie_rows, on, kind.join);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      std::vector<std::uint64_t> items{
          b.field_in(kept, shape.ties_preserved ? kTieId : zone::kZoneId),
          b.field_in(kept, shape.ties_preserved ? kTieName : zone::kName)};
      std::vector<sb::FieldSpec> fields{{kOutId, "id", sb::int64(false)},
                                        {kOutLabel, "name", sb::text(false)}};
      if (shape.repeated) {
        items.push_back(b.field_in(kept, trip::kPassengers));
        fields.push_back({kOutRows, "passengers", sb::int32(true)});
      }
      b.result(b.project(kept, std::move(items), std::move(fields)));
    };
    for (auto* const chunks : {static_cast<Chunks*>(nullptr), &tie_chunks, &zone_chunks}) {
      if (shape.repeated && chunks != nullptr) continue;
      for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
        stage::StageRuntimeTestHooks hooks;
        hooks.spatial_join_page_capacity = capacity;
        stage::set_stage_runtime_test_hooks(&hooks);
        StageProgramBuilder b;
        build(b);
        std::vector<Input> inputs{
            {sb::kZone, chunks == &zone_chunks ? zone_chunks.tables.front() : t.zone},
            {kTies, chunks == &tie_chunks ? tie_chunks.tables.front() : ties}};
        if (shape.repeated) inputs.push_back({sb::kTrip, t.trip});
        auto const got = ex.run(b, std::move(inputs), chunks);
        stage::set_stage_runtime_test_hooks(nullptr);
        auto const check = name +
                           (chunks == nullptr       ? " resident"
                            : chunks == &tie_chunks ? " zone_d streamed"
                                                    : " zone streamed") +
                           " capacity " + std::to_string(capacity);
        compare_or_status(check, got, find_case(name));
        // A right chunk smaller than the resident preserved side probes it as
        // pairs (semi-anti-joins.md); every chunk here is.
        auto const right_moves =
            chunks == (shape.ties_preserved ? &zone_chunks : &tie_chunks);
        if (!shape.residual && !right_moves && got.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
          CHECK(hooks.spatial_join_region_first_match_runs != 0,
                "[%s] first-match region route was not reached", check.c_str());
        }
        ++g_checks;
      }
    }
  }
  for (auto* chunk : tie_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : zone_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(ties);
}

// sj_far's rows (one LineString, one NULL) against sj_near's rows: one
// refused, one hit (oracle_semi_cases.py), resident, as one chunk of both
// rows, which walks sj_far's two rows to their first match, and as one row
// per chunk in both orders, each probing sj_far's index as pairs until a
// refusal sends its chunk to first match (contracts/semi-anti-joins.md);
// against the refused row alone the refusal is demanded and raised, naming
// the refused source pair (cugeo_geometry_cuda_region_pair_request, numeric envelope).
// With sj_far's LineString repeated, one chunk of both rows probes the
// three preserved rows as pairs until the refusal runs it again as a first
// match: SEMI keeps both repetitions once each, ANTI only the NULL row. Refused id arrays capped by an allocator below their first size halve
// until they fit, and raise when one entry does not.
void region_refusals(Executor& ex, Context const& context, Kind const& kind) {
  constexpr char const* kFar = "sj_far";
  constexpr char const* kNear = "sj_near";
  constexpr std::uint32_t kFarId = 989, kFarG = 990, kNearId = 991, kNearG = 992;
  auto const import_into = [&](Context const& into, char const* input, char const* domain,
                               std::uint32_t id, std::uint32_t g,
                               std::optional<std::int64_t> const* ids, char const* const* wkb,
                               std::vector<std::size_t> const& rows) {
    TableImport table(into, rows.size());
    std::vector<std::optional<std::int64_t>> keys;
    std::vector<char const*> blobs;
    for (auto const row : rows) {
      keys.push_back(ids[row]);
      blobs.push_back(wkb[row]);
    }
    table.fixed<std::int64_t>(id, "id", sb::int64(false), keys);
    table.geometry(g, "g", true, decode_wkb(into, blobs, CUGEO_GEOMETRY_CUDA_ANY));
    return table.import(input, domain);
  };
  auto const import = [&](char const* input, char const* domain, std::uint32_t id,
                          std::uint32_t g, std::optional<std::int64_t> const* ids,
                          char const* const* wkb, std::vector<std::size_t> const& rows) {
    return import_into(context, input, domain, id, g, ids, wkb, rows);
  };
  auto const near_rows = [&](std::vector<std::size_t> const& rows) {
    return import(kNear, "sj_near_rows", kNearId, kNearG, oracle::kSjNearId, oracle::kSjNearGWkb,
                  rows);
  };
  auto* const far =
      import(kFar, "sj_far_rows", kFarId, kFarG, oracle::kSjFarId, oracle::kSjFarGWkb, {0, 1});
  auto* const far_repeated =
      import(kFar, "sj_far_rows", kFarId, kFarG, oracle::kSjFarId, oracle::kSjFarGWkb, {0, 1, 0});
  auto* const both = near_rows({0, 1});
  auto* const refused = near_rows({0});
  auto const one_per_chunk = [&](std::vector<std::size_t> const& order) {
    Chunks chunks;
    chunks.input_id = kNear;
    chunks.total_rows = order.size();
    for (std::size_t i = 0; i < order.size(); ++i) {
      chunks.tables.push_back(near_rows({order[i]}));
      chunks.firsts.push_back(i);
    }
    return chunks;
  };
  Chunks refusal_first = one_per_chunk({0, 1});
  Chunks hit_first = one_per_chunk({1, 0});
  Chunks refusal_only = one_per_chunk({0});
  Chunks one_chunk;
  one_chunk.input_id = kNear;
  one_chunk.total_rows = 2;
  one_chunk.tables.push_back(near_rows({0, 1}));
  one_chunk.firsts.push_back(0);
  auto const build = [&](StageProgramBuilder& b) {
    auto const l = b.read(kFar, "sj_far_rows", {{kFarId, "id", sb::int64(false)},
                                                {kFarG, "g", sb::binary(true)}});
    auto const r = b.read(kNear, "sj_near_rows", {{kNearId, "id", sb::int64(false)},
                                                  {kNearG, "g", sb::binary(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::spatial_predicate(
        b, "spatial:intersects", sb::geom_from_wkb(b, b.field_in(l, kFarG), sb::kRegionFamilies),
        sb::geom_from_wkb(b, b.field_in(r, kNearG), sb::kRegionFamilies));
    auto const kept = b.join(l, r, on, kind.join);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(kept, {b.field_in(kept, kFarId)}, {{kOutId, "id", sb::int64(false)}}));
  };
  // The route of the region-pair runs: unchecked, first match walking the
  // preserved rows, or a pair run per chunk, a refusal sending it to first
  // match.
  enum class Route : std::uint8_t { kAny, kWalk, kPairs };
  struct Delivery final {
    char const* name;
    cugeo_geometry_cudf_table* near;
    Chunks* chunks;
    bool refusal_only;
    Route route;
  };
  auto const run = [&](Delivery const& delivery, stage::StageRuntimeTestHooks& hooks,
                       cugeo_geometry_cudf_table* preserved = nullptr) {
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    build(b);
    auto* const near = delivery.chunks ? delivery.chunks->tables.front() : delivery.near;
    auto got = ex.run(b, {{kFar, preserved ? preserved : far}, {kNear, near}}, delivery.chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    return got;
  };
  for (auto const& delivery :
       {Delivery{"resident", both, nullptr, false, Route::kWalk},
        Delivery{"both rows one chunk", nullptr, &one_chunk, false, Route::kWalk},
        Delivery{"refusal chunk first", nullptr, &refusal_first, false, Route::kPairs},
        Delivery{"hit chunk first", nullptr, &hit_first, false, Route::kPairs},
        Delivery{"refused row resident", refused, nullptr, true, Route::kAny},
        Delivery{"refused row streamed", nullptr, &refusal_only, true, Route::kAny}}) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      stage::StageRuntimeTestHooks hooks;
      hooks.spatial_join_page_capacity = capacity;
      auto const got = run(delivery, hooks);
      auto const check = case_name("sj_regions_", kind, "_refused ") + delivery.name +
                         " capacity " + std::to_string(capacity);
      if (delivery.refusal_only) {
        expect_status(cugeo::geometry::cudf::detail::map_spatial_status(CUGEO_GEOMETRY_CUDA_UNSUPPORTED), got, check);
        CHECK(got.message.find("ST_Intersects source pair (0, 0)") != std::string::npos,
              "[%s] the refusal does not name its source pair: %s", check.c_str(),
              got.message.c_str());
      } else {
        compare_or_status(check, got, find_case(case_name("sj_regions_", kind, "_refused")));
      }
      auto const walks = hooks.spatial_join_region_first_match_runs;
      auto const pair_runs = hooks.spatial_join_region_pair_runs - walks;
      CHECK(delivery.route == Route::kAny || walks != 0,
            "[%s] first-match region route was not reached", check.c_str());
      CHECK(delivery.route != Route::kWalk || pair_runs == 0,
            "[%s] %llu pair runs beside the first-match walk", check.c_str(),
            static_cast<unsigned long long>(pair_runs));
      CHECK(delivery.route != Route::kPairs || pair_runs == delivery.chunks->tables.size(),
            "[%s] %llu pair runs for %zu chunks", check.c_str(),
            static_cast<unsigned long long>(pair_runs), delivery.chunks->tables.size());
      ++g_checks;
    }
  }
  Delivery const walk{"both rows one chunk", nullptr, &one_chunk, false, Route::kWalk};
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
    stage::StageRuntimeTestHooks hooks;
    hooks.spatial_join_page_capacity = capacity;
    auto const got = run(walk, hooks, far_repeated);
    auto const check = case_name("sj_regions_", kind, "_refused_repeated capacity ") +
                       std::to_string(capacity);
    compare_or_status(check, got, find_case(case_name("sj_regions_", kind, "_refused_repeated")));
    auto const walks = hooks.spatial_join_region_first_match_runs;
    CHECK(walks != 0 && hooks.spatial_join_region_pair_runs - walks == 1,
          "[%s] want one pair run then a first match, got %llu runs, %llu first match",
          check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_region_pair_runs),
          static_cast<unsigned long long>(walks));
    ++g_checks;
  }
  // Refused id arrays of two entries (16 bytes each) under an 8-byte cap
  // halve to one entry; under a 4-byte cap one entry does not fit either.
  for (auto const cap : {std::uint64_t{8}, std::uint64_t{4}}) {
    stage::StageRuntimeTestHooks hooks;
    hooks.faults.refused_ids_bytes = cap;
    auto const got = run(walk, hooks);
    auto const check = case_name("sj_regions_", kind, "_refused refused ids capped at ") +
                       std::to_string(cap) + " bytes";
    if (cap == 8) {
      compare_or_status(check, got, find_case(case_name("sj_regions_", kind, "_refused")));
      CHECK(hooks.spatial_join_capacity_retries == 1, "[%s] %llu capacity retries, not 1",
            check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_capacity_retries));
    } else {
      expect_status(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, got, check);
    }
    ++g_checks;
  }
  // A context of three rows caps each pair batch at three candidates
  // (cugeo-geometry-cuda region-pair cursor), so one chunk of both sj_near rows,
  // the hit first, against sj_far's repeated LineString emits the hit's two
  // pairs, one per page, before the zigzag's batch declines; the first-match
  // rerun then marks both repetitions again. A mark that a second mark undid
  // would keep them under ANTI and drop them under SEMI.
  {
    ContextResources resources;
    resources.maximum_rows = 3;
    Context const small(resources);
    Executor small_ex{small};
    auto* const small_far = import_into(small, kFar, "sj_far_rows", kFarId, kFarG,
                                        oracle::kSjFarId, oracle::kSjFarGWkb, {0, 1, 0});
    Chunks hit_row_first;
    hit_row_first.input_id = kNear;
    hit_row_first.total_rows = 2;
    hit_row_first.tables.push_back(import_into(small, kNear, "sj_near_rows", kNearId, kNearG,
                                               oracle::kSjNearId, oracle::kSjNearGWkb, {1, 0}));
    hit_row_first.firsts.push_back(0);
    stage::StageRuntimeTestHooks hooks;
    hooks.spatial_join_page_capacity = 1;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    build(b);
    auto const got = small_ex.run(b, {{kFar, small_far}, {kNear, hit_row_first.tables.front()}},
                                  &hit_row_first);
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const check = case_name("sj_regions_", kind, "_refused_repeated three-row batches");
    compare_or_status(check, got, find_case(case_name("sj_regions_", kind, "_refused_repeated")));
    auto const walks = hooks.spatial_join_region_first_match_runs;
    CHECK(walks != 0 && hooks.spatial_join_region_pair_runs - walks == 1,
          "[%s] want one pair run then a first match, got %llu runs, %llu first match",
          check.c_str(), static_cast<unsigned long long>(hooks.spatial_join_region_pair_runs),
          static_cast<unsigned long long>(walks));
    ++g_checks;
    cugeo_geometry_cudf_table_release(hit_row_first.tables.front());
    cugeo_geometry_cudf_table_release(small_far);
  }
  for (auto* chunks : {&refusal_first, &hit_first, &refusal_only, &one_chunk}) {
    for (auto* chunk : chunks->tables) cugeo_geometry_cudf_table_release(chunk);
  }
  cugeo_geometry_cudf_table_release(refused);
  cugeo_geometry_cudf_table_release(both);
  cugeo_geometry_cudf_table_release(far_repeated);
  cugeo_geometry_cudf_table_release(far);
}

struct SjTables final {
  Tables base;
  cugeo_geometry_cudf_table* vend{};
};

Observed run_vend(Executor& ex, SjTables& t, bool streamed, std::uint64_t capacity,
                  Program const& build) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = capacity;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  std::vector<Input> inputs{{sb::kTrip, t.base.trip}, {kVend, t.vend}};
  auto run = ex.run(b, inputs, streamed ? &t.base.chunks : nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

// With `pairless`, the condition has no key and no residual: every left row
// matches once both inputs have rows, and no pair is built.
void expect_vend(Executor& ex, SjTables& t, std::string const& name, std::string const& label,
                 Program const& build, bool pairless) {
  for (auto const streamed : {false, true}) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      auto const observed = run_vend(ex, t, streamed, capacity, build);
      auto const check = label + (streamed ? " streamed" : " resident") + " capacity " +
                         std::to_string(capacity);
      compare_or_status(check, observed.run, find_case(name.c_str()));
      CHECK(observed.hooks.equi_join_builds == 1, "[%s] %llu builds, want one per execution",
            check.c_str(), static_cast<unsigned long long>(observed.hooks.equi_join_builds));
      CHECK(!pairless || observed.hooks.equi_join_pairs == 0, "[%s] %llu pairs, want none",
            check.c_str(), static_cast<unsigned long long>(observed.hooks.equi_join_pairs));
      ++g_checks;
    }
  }
}

using On = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t, std::uint64_t)>;

std::uint64_t vendor_equal(StageProgramBuilder& b, std::uint64_t trips, std::uint64_t vend) {
  return sb::compare(b, "core:equal", "text_binary",
                     {b.field_in(vend, kVendVendor), b.field_in(trips, trip::kVendor)});
}

struct Condition final {
  char const* suffix;
  On on;
  bool pairless{};
};

std::vector<Condition> vend_conditions() {
  return {
      {"", vendor_equal},
      {"_residual",
       [](StageProgramBuilder& b, std::uint64_t trips, std::uint64_t vend) {
         return sb::and_(b, vendor_equal(b, trips, vend),
                         sb::compare(b, "core:less_than", "int32",
                                     {b.field_in(vend, kVendCode),
                                      b.field_in(trips, trip::kPassengers)}));
       }},
      {"_null_safe",
       [](StageProgramBuilder& b, std::uint64_t trips, std::uint64_t vend) {
         return b.call("core:not_distinct", "text_binary",
                       {b.field_in(vend, kVendVendor), b.field_in(trips, trip::kVendor)},
                       sb::boolean(false));
       }},
      {"_keyless",
       [](StageProgramBuilder& b, std::uint64_t trips, std::uint64_t vend) {
         return sb::compare(b, "core:less_than", "int32",
                            {b.field_in(vend, kVendCode), b.field_in(trips, trip::kPassengers)});
       }},
      {"_true", [](StageProgramBuilder& b, std::uint64_t, std::uint64_t) {
         return b.literal(sb::boolean(false), true, 1);
       },
       true},
      {"_true_keyless",
       [](StageProgramBuilder& b, std::uint64_t trips, std::uint64_t vend) {
         return sb::and_(b, b.literal(sb::boolean(false), true, 1),
                         sb::compare(b, "core:less_than", "int32",
                                     {b.field_in(vend, kVendCode),
                                      b.field_in(trips, trip::kPassengers)}));
       }},
  };
}

void equi(Executor& ex, SjTables& t, Kind const& kind) {
  for (auto const& condition : vend_conditions()) {
    auto const build = [&](StageProgramBuilder& b, bool vend_left) {
      auto const trips =
          b.read(sb::kTrip, sb::kTripRows,
                 sb::trip_fields({trip::kId, trip::kVendor, trip::kPassengers}));
      auto const vend = vend_read(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on = condition.on(b, trips, vend);
      return vend_left ? b.join(vend, trips, on, kind.join)
                       : b.join(trips, vend, on, kind.join);
    };
    expect_vend(ex, t, case_name("sj_trip_vend_", kind, condition.suffix),
                std::string{"trip "} + kind.name + " vend" + condition.suffix,
                [&](StageProgramBuilder& b) { result_ids(b, build(b, false)); },
                condition.pairless);
    expect_vend(ex, t, case_name("sj_vend_trip_", kind, condition.suffix),
                std::string{"vend "} + kind.name + " trip" + condition.suffix,
                [&](StageProgramBuilder& b) { result_labels(b, build(b, true)); },
                condition.pairless);
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  SjTables tables;
  tables.base.trip = import_trip(context, 0, oracle::kTripRows);
  tables.base.zone = import_zone(context);
  tables.vend = import_vend(context);
  // Contiguous chunks [0,17) [17,17) [17,30) [30,48), as in the join tests.
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.base.chunks.input_id = sb::kTrip;
  tables.base.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.base.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("point_side", [&] { point_side(executor, tables.base); });
    sections("region_side", [&] { region_side(executor, tables.base); });
    for (auto const& kind : kKinds) {
      sections((std::string{"equi_"} + kind.name).c_str(), [&] { equi(executor, tables, kind); });
    }
    sections("existence_semi", [&] { existence_filtering(executor, tables.base, kKinds[0]); });
    sections("existence_anti", [&] { existence_filtering(executor, tables.base, kKinds[1]); });
    sections("anti_chunks", [&] { anti_chunks(executor, tables.base, context); });
    sections("anti_mixed", [&] { anti_mixed(executor, tables.base, context); });
    sections("anti_partitions", [&] { anti_partitions(executor, tables.base, context); });
    sections("region_first_match", [&] {
      for (auto const& kind : kKinds) region_first_match(executor, tables.base, context, kind);
    });
    sections("region_refusals", [&] {
      for (auto const& kind : kKinds) region_refusals(executor, context, kind);
    });
    sections("selection_decline", [&] { for (auto const& kind : kKinds) selection_decline(executor, tables.base, context, kind); });
    for (auto const& kind : kKinds) {
      sections((std::string{"existence_fallback_"} + kind.name).c_str(),
               [&] { existence_fallback(executor, tables.base, kind); });
    }
    sections.named_only("existence_memcheck", [&] {
      for (auto const& kind : kKinds) for (auto const regions : {false, true}) {
        StageProgramBuilder b;
        auto const trips = payload_trips(b);
        auto const zones = all_zones(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                              boundary_of(b, zones));
        auto const kept = b.join(regions ? zones : trips, regions ? trips : zones, on,
                                   kind.join);
        if (regions) result_payload(b, kept, true);
        else result_ids(b, kept);
        auto const got = executor.run(b, {{sb::kTrip, tables.base.trip},
                                          {sb::kZone, tables.base.zone}}, &tables.base.chunks);
        compare_or_status("EXISTS selection lease", got,
                          find_case(regions ? case_name("sj_exists_", kind, "_region_within")
                                            : case_name("sj_point_", kind)));
        ++g_checks;
      }
    });
  }
  sections.finish();
  for (auto* chunk : tables.base.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.vend);
  cugeo_geometry_cudf_table_release(tables.base.zone);
  cugeo_geometry_cudf_table_release(tables.base.trip);
  std::printf("SEMI / ANTI SPATIAL_JOIN and EQUI_JOIN (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
