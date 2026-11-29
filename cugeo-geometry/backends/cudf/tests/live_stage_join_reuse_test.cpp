// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace {

constexpr char const* kZoneN = "zone_n";
constexpr char const* kZoneNRows = "zone_n_rows";
constexpr std::uint32_t kNameD = 51;  // second zone Read: name

std::vector<std::int64_t> const kFilteredTrips{1001, 1002, 1007, 1010, 1013, 1016, 1017,
                                               1020, 1022, 1028, 1029, 1033, 1037, 1043};

cugeo_geometry_cudf_table* import_zone_n(Context const& context) {
  TableImport table(context, oracle::kZoneNullRows);
  std::vector<std::optional<std::int64_t>> ids(std::begin(oracle::kZoneNullId),
                                               std::end(oracle::kZoneNullId));
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(false), ids);
  table.text(zone::kName, "name", sb::text(false),
             slice(oracle::kZoneNullName, 0, oracle::kZoneNullRows));
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", true,
                 decode_wkb(context,
                            slice(oracle::kZoneNullBoundaryWkb, 0, oracle::kZoneNullRows),
                            CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(kZoneN, kZoneNRows);
}

enum class Key : std::uint8_t { kIdDiffer, kIdSame, kNameDiffer, kVendorDiffer };

struct Chain final {
  char const* oracle;
  char const* label;
  Key key{Key::kIdDiffer};
  bool zone_n{};
  bool filtered{};
  bool dwithin{};
  bool region_first{};
};

// A second region Read minting zone_id as 50, name as 51, the geometry as 52.
std::uint64_t second_zones(StageProgramBuilder& b, bool zone_n) {
  auto const zones =
      zone_n ? b.read(kZoneN, kZoneNRows,
                      {{zone::kZoneId, "zone_id", sb::int64(false)},
                       {zone::kName, "name", sb::text(false)},
                       {zone::kBoundaryWkb, "boundary_wkb", sb::binary(true)}})
             : all_zones(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const g = boundary_of(b, zones);
  return b.project(zones,
                   {b.field_in(zones, zone::kZoneId), b.field_in(zones, zone::kName), g},
                   {{kZoneD, "zone_id2", sb::int64(false)},
                    {kNameD, "name2", sb::text(false)},
                    {kRegionD, "region2", b.occurrence_type(g)}});
}

Program chain(Chain const& c) {
  return [c](StageProgramBuilder& b) {
    auto trips = b.read(sb::kTrip, sb::kTripRows,
                        sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb,
                                         trip::kVendor}));
    if (c.filtered) trips = id_filter(b, trips, trip::kId, kFilteredTrips);
    auto const first = within_join(b, trips, all_zones(b));
    auto const zd = second_zones(b, c.zone_n);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const point = dropoff_of(b, first);
    auto const region = b.field_in(zd, kRegionD);
    auto const driver =
        c.dwithin        ? sb::dwithin(b, point, region, radius(b, 0.75))
        : c.region_first ? sb::spatial_predicate(b, "spatial:contains", region, point)
                         : sb::spatial_predicate(b, "spatial:within", point, region);
    auto const equal = [&](char const* type, std::uint64_t a, std::uint64_t z) {
      return sb::compare(b, "core:equal", type, {a, z});
    };
    std::uint64_t residual{};
    switch (c.key) {
      case Key::kIdDiffer:
        residual = sb::not_(b, equal("int64", b.field_in(first, zone::kZoneId),
                                     b.field_in(zd, kZoneD)));
        break;
      case Key::kIdSame:
        residual = equal("int64", b.field_in(first, zone::kZoneId), b.field_in(zd, kZoneD));
        break;
      case Key::kNameDiffer:
        residual = sb::not_(b, equal("text_binary", b.field_in(first, zone::kName),
                                     b.field_in(zd, kNameD)));
        break;
      case Key::kVendorDiffer:
        residual = sb::not_(b, equal("text_binary", b.field_in(zd, kNameD),
                                     b.field_in(first, trip::kVendor)));
        break;
    }
    auto const on = sb::and_(b, driver, residual);
    auto const second = c.region_first ? b.join(zd, first, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                                       : b.join(first, zd, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.result(keyless_count(b, second));
  };
}

struct Setup final {
  Tables& t;
  cugeo_geometry_cudf_table* zone_n{};
};

Observed run_chain(Executor& ex, Setup& s, Chain const& c, bool streamed,
                   std::uint64_t capacity, stage::StageFaults faults = {}) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = capacity;
  hooks.faults = faults;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  chain(c)(b);
  std::vector<Input> inputs{{sb::kZone, s.t.zone}, {sb::kTrip, s.t.trip}};
  if (c.zone_n) inputs.push_back({kZoneN, s.zone_n});
  auto run = ex.run(b, inputs, streamed ? &s.t.chunks : nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

std::vector<Chain> const kChains{
    {"sj2_q11_core", "Q11 core"},
    {"cr_same_zone", "same zone (=)", Key::kIdSame},
    {"cr_text_keys", "Text keys", Key::kNameDiffer},
    {"cr_null_keys", "NULL key", Key::kVendorDiffer},
    {"cr_zone_n", "zone_n second region", Key::kIdDiffer, true},
    {"cr_filtered", "filtered Points", Key::kIdDiffer, false, true},
    {"sj2_q11_core", "Q11 core, region first", Key::kIdDiffer, false, false, false, true},
    {"cr_dwithin", "DWithin second join", Key::kIdDiffer, false, false, true},
};

void chains(Executor& ex, Setup& s) {
  for (auto const& c : kChains) {
    for (auto const streamed : {false, true}) {
      for (auto const capacity : {0, 1, 2, 3, 7}) {
        auto const observed = run_chain(ex, s, c, streamed, capacity);
        auto const check = std::string{c.label} + (streamed ? " streamed" : " resident") +
                           " capacity " + std::to_string(capacity);
        compare_or_status(check, observed.run, find_case(c.oracle));
        auto const& h = observed.hooks;
        // The chained join compacts its distinct dropoffs, and every pair of
        // a repeated dropoff comes from one classification of it.
        CHECK(h.spatial_join_compacted_point_runs >= 1, "[%s] no compacted Point run",
              check.c_str());
        CHECK(h.spatial_join_classify_declines == 0, "[%s] %llu declines", check.c_str(),
              static_cast<unsigned long long>(h.spatial_join_classify_declines));
        if (c.dwithin) {
          CHECK(h.spatial_join_cursor_runs >= 1, "[%s] DWithin without the cursor",
                check.c_str());
        } else {
          CHECK(h.spatial_join_cursor_runs == 0 && h.spatial_join_classified_points > 0,
                "[%s] topology through the cursor (%llu runs)", check.c_str(),
                static_cast<unsigned long long>(h.spatial_join_cursor_runs));
        }
        if (capacity == 0 && !streamed && !c.filtered) {
          // One page per run: each distinct dropoff is evaluated once, so
          // the chain emits more pairs than it evaluated.
          CHECK(h.spatial_join_index_pairs < h.spatial_join_pairs,
                "[%s] %llu evaluated pairs for %llu emitted", check.c_str(),
                static_cast<unsigned long long>(h.spatial_join_index_pairs),
                static_cast<unsigned long long>(h.spatial_join_pairs));
        }
        ++g_checks;
      }
    }
  }
}

// Declines at classification attempts [first, first + count): the cursor
// takes over the rest of that run and the join's later runs.
void declines(Executor& ex, Setup& s) {
  struct Window final {
    std::uint64_t first;
    std::uint64_t count;
  };
  for (auto const& c : {kChains[0], kChains[2], kChains[5]}) {
    for (auto const streamed : {false, true}) {
      for (auto const capacity : {0, 3}) {
        for (auto const w : {Window{1, 1}, Window{2, 1}, Window{3, 2}, Window{1, 1000}}) {
          stage::StageFaults faults;
          faults.classify_decline_first = w.first;
          faults.classify_decline_count = w.count;
          auto const observed = run_chain(ex, s, c, streamed, capacity, faults);
          auto const check = std::string{c.label} + (streamed ? " streamed" : " resident") +
                             " capacity " + std::to_string(capacity) + " declines [" +
                             std::to_string(w.first) + ", +" + std::to_string(w.count) + ")";
          compare_or_status(check, observed.run, find_case(c.oracle));
          auto const& h = observed.hooks;
          if (h.faults.classify_attempts >= w.first) {
            CHECK(h.spatial_join_classify_declines >= 1 && h.spatial_join_cursor_runs >= 1,
                  "[%s] %llu declines, %llu cursor runs", check.c_str(),
                  static_cast<unsigned long long>(h.spatial_join_classify_declines),
                  static_cast<unsigned long long>(h.spatial_join_cursor_runs));
          }
          ++g_checks;
        }
      }
    }
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  tables.zone = import_zone(context);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  Setup setup{tables, import_zone_n(context)};
  {
    Executor executor{context};
    sections("chains", [&] { chains(executor, setup); });
    sections("declines", [&] { declines(executor, setup); });
  }
  sections.finish();
  cugeo_geometry_cudf_table_release(setup.zone_n);
  for (auto* chunk : tables.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("chained SPATIAL_JOIN Point reuse (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
