// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Streamed region geometry across stage breakers on the GPU, through the
// public C ABI, over the stage oracle's `zone` table (Polygons, a
// MultiPolygon and a holed Polygon) streamed in chunks [0,2) [2,2) [2,5) and
// one row per chunk, a LEFT join's null-extended region geometry kept live
// by a breaker, `zone_m` and `zone_n`, whose chunks decode in the Point and
// the region layout, and the trips' pickups under a declared mask holding
// region families, whose NULL-only chunks decode in the region layout.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "status_classes.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

Chunks chunking(Context const& context, char const* input, std::uint64_t rows,
                std::vector<std::size_t> const& bounds,
                cugeo_geometry_cudf_table* (*import)(Context const&, std::size_t, std::size_t)) {
  Chunks chunks;
  chunks.input_id = input;
  chunks.total_rows = rows;
  append_chunks(chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import(context, first, last);
  });
  return chunks;
}

std::vector<std::size_t> one_row_bounds(std::size_t rows) {
  std::vector<std::size_t> bounds;
  for (std::size_t row = 0; row <= rows; ++row) bounds.push_back(row);
  return bounds;
}

cugeo_geometry_cudf_table* import_trip_rows(Context const& context, std::size_t begin, std::size_t end) {
  return import_trip(context, begin, end);
}

// One of `count` interleaved shares of a section's cases, so a long
// section runs as several ctest entries (see
// cmake/CugeoGeometryCudfLiveStageTests.cmake).
struct Part final {
  std::size_t index{};
  std::size_t count{1};
  bool owns(std::size_t case_index) const { return case_index % count == index; }
};

// Shares of the two LEFT null-extended sections, each a fraction of the
// suite's longest entry: every execution there pages one to three pairs at a
// time, so it pays thousands of host synchronizations and slows the most
// when other processes share the GPU.
constexpr std::size_t kLeftNullParts = 2;
constexpr std::size_t kReviewLeftNullParts = 4;

void release(Chunks& chunks) {
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  chunks.tables.clear();
}

// Streamed runs carry geometry; resident runs need not.
auto carried(std::string label, bool resident_too = false) {
  return [label, resident_too](Observed const& o, bool streamed) {
    CHECK(!(streamed || resident_too) || o.hooks.carried_geometry_rows > 0,
          "[%s] carried region rows", label.c_str());
  };
}

struct Fixture final {
  Executor& ex;
  Tables& t;
  Chunks& zone_single;

  // `build` against oracle `name`, zones streamed in chunks and one row per chunk.
  void both_chunkings(char const* name, std::string const& label, Program const& build) {
    expect_oracle(ex, t, name, label, build, false, carried(label));
    std::swap(t.chunks, zone_single);
    expect_oracle(ex, t, name, label + " one row per chunk", build, false, carried(label));
    std::swap(t.chunks, zone_single);
  }

  // Streamed equals resident, both chunkings, capacities 0, 1 and 3: row for
  // row when `ordered`, else as row sets (a grouped AGGREGATE's output order
  // is not specified).
  void same_as_resident(std::string const& label, bool ordered, Program const& build) {
    auto const resident = run_built(ex, t, false, 0, build);
    ++g_checks;
    CHECK(resident.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && resident.run.result->rows > 0,
          "[%s resident] status %d %s", label.c_str(), resident.run.status,
          resident.run.message.c_str());
    for (auto const one_row : {false, true}) {
      for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
        if (one_row) std::swap(t.chunks, zone_single);
        auto const observed = run_built(ex, t, true, capacity, build);
        if (one_row) std::swap(t.chunks, zone_single);
        auto const name = label + (one_row ? " one row per chunk" : " streamed") +
                          " capacity " + std::to_string(capacity);
        expect_same(name, observed.run, resident.run, ordered);
        ++g_checks;
        CHECK(observed.hooks.carried_geometry_rows > 0, "[%s] nothing carried", name.c_str());
      }
    }
  }
};

std::uint64_t sorted_zones(StageProgramBuilder& b, bool descending) {
  auto const zones = all_zones(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  return b.sort(zones, {{b.field_in(zones, zone::kZoneId), descending, false}});
}

std::uint64_t top_zones(StageProgramBuilder& b, std::uint64_t zones, bool descending,
                        std::uint64_t k) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  return b.top_k(zones, {{b.field_in(zones, zone::kZoneId), descending, false}}, k);
}

// The zones' region rows read after SORT, TOP_K and LIMIT by a SPATIAL_JOIN
// over them (its region index), against sj_q4_within (every zone kept) and
// sj_sparse_zones (zones 2, 4, 5 kept); TOP_K and LIMIT that drop rows (the
// carried rows shrink to the winners) against the resident run.
void regions_through_breakers(Fixture& f) {
  auto const join_count = [](StageProgramBuilder& b, std::uint64_t zones) {
    b.result(grouped_count(b, within_join(b, all_trips(b), zones)));
  };
  f.both_chunkings("sj_q4_within", "join over SORT", [&](StageProgramBuilder& b) {
    join_count(b, sorted_zones(b, true));
  });
  f.both_chunkings("sj_q4_within", "join over TOP_K 5", [&](StageProgramBuilder& b) {
    join_count(b, top_zones(b, all_zones(b), true, 5));
  });
  f.both_chunkings("sj_q4_within", "join over LIMIT 5", [&](StageProgramBuilder& b) {
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    join_count(b, b.limit(zones, 5));
  });
  f.both_chunkings("sj_sparse_zones", "join over FILTER then TOP_K 3",
                   [&](StageProgramBuilder& b) {
                     auto const trips = all_trips(b);
                     auto const zones = all_zones(b);
                     b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                     auto const kept = b.filter(
                         zones, sb::compare(b, "core:in_list", "int64",
                                            {b.field_in(zones, zone::kZoneId),
                                             b.literal(sb::int64(false), true, sb::signed_bits(2)),
                                             b.literal(sb::int64(false), true, sb::signed_bits(4)),
                                             b.literal(sb::int64(false), true, sb::signed_bits(5))}));
                     auto const top = top_zones(b, kept, false, 3);
                     b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
                     auto const joined = b.join(
                         trips, top,
                         sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, trips),
                                               boundary_of(b, top)),
                         CUGEO_GEOMETRY_CUDF_JOIN_INNER);
                     b.result(grouped_count(b, joined));
                   });
  // TOP_K 2 by zone_id DESC keeps the holed Polygon and zone 4; ASC keeps
  // zone 1 and the MultiPolygon; LIMIT 2 over SORT keeps the latter too.
  for (auto const descending : {true, false}) {
    f.same_as_resident(std::string{"join over TOP_K 2 "} + (descending ? "DESC" : "ASC"), false,
                       [&, descending](StageProgramBuilder& b) {
                         join_count(b, top_zones(b, all_zones(b), descending, 2));
                       });
  }
  f.same_as_resident("join over SORT then LIMIT 2", false, [&](StageProgramBuilder& b) {
    auto const zones = sorted_zones(b, false);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    join_count(b, b.limit(zones, 2));
  });
  // The literal Intersects prefilter reading the carried boundary.
  f.both_chunkings("sj2_literal_prefilter", "literal prefilter over SORT",
                   [&](StageProgramBuilder& b) {
                     auto const zones = sorted_zones(b, false);
                     b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
                     auto const kept = b.filter(
                         zones, sb::spatial_predicate(b, "spatial:intersects",
                                                      b.literal_geometry(kSj2Literal),
                                                      boundary_of(b, zones)));
                     join_count(b, kept);
                   });
}

// zones -> SORT (carries the streamed boundaries; a join's region side is
// never streamed) -> zone JOIN trip ON Contains(boundary, pickup) -> SORT /
// TOP_K -> FILTER Intersects(boundary, dropoff): the carried boundary repeats
// across the pairs of each zone (join fan-out) on the zone lineage slot, and
// a TOP_K re-carries only its winners' distinct zones. Against
// sj2_intra_zone_pairs, or the resident run for a TOP_K that drops pairs.
void fan_out_pairs(Fixture& f) {
  auto const program = [](int form) {
    return [form](StageProgramBuilder& b) {
      auto const trips = all_trips(b, true);
      auto const zones = sorted_zones(b, true);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const joined = b.join(
          zones, trips,
          sb::spatial_predicate(b, "spatial:contains", boundary_of(b, zones), pickup_of(b, trips)),
          CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(form == 0 ? CUGEO_GEOMETRY_CUDF_IMPL_SORT : CUGEO_GEOMETRY_CUDF_IMPL_TOP_K,
                    form == 0 ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      std::vector<sb::KeySpec> keys{{b.field_in(joined, trip::kId), false, false},
                                    {b.field_in(joined, zone::kZoneId), true, false}};
      auto const kept = form == 0   ? b.sort(joined, keys)
                        : form == 1 ? b.top_k(joined, keys, 1000)
                                    : b.top_k(joined, keys, 6);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const filtered = b.filter(
          kept, sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, kept),
                                      dropoff_of(b, kept)));
      b.result(project_pairs(b, filtered));
    };
  };
  f.both_chunkings("sj2_intra_zone_pairs", "intra-zone pairs, boundary after SORT", program(0));
  f.both_chunkings("sj2_intra_zone_pairs", "intra-zone pairs, boundary after TOP_K 1000",
                   program(1));
  f.same_as_resident("intra-zone pairs, boundary after TOP_K 6", true, program(2));
}

// trip LEFT JOIN zone ON Within AND zone_id <> 5 -> breaker -> FILTER that
// reads the boundary and keeps every row (Intersects(boundary, pickup) IS
// NULL OR NOT ... IS NULL) -> (id, zone_id): the breaker merges the
// null-extended pages (NULL boundary) with the matched ones, the zones
// resident (trips resident or streamed) or streamed through a SORT first.
// Against lj_point_pairs (48 rows, 31 null-extended).
void left_null_extended(Fixture& f, Chunks& trip_chunks, Chunks& trip_single, Part part) {
  std::size_t case_index = 0;
  for (auto const zones_sorted : {false, true}) {
    for (auto const form : {0, 1, 2, 3}) {
      if (!part.owns(case_index++)) continue;
      auto const label = std::string{"LEFT boundary through "} +
                         (form == 0 ? "SORT" : form == 1 ? "TOP_K 48" : form == 2 ? "TOP_K 100" : "LIMIT 100") +
                         (zones_sorted ? " (zones sorted first)" : "");
      Program const build = [form, zones_sorted](StageProgramBuilder& b) {
        auto const trips = all_trips(b);
        auto const zones = zones_sorted ? sorted_zones(b, false) : all_zones(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const on = sb::and_(
            b, sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), boundary_of(b, zones)),
            sb::not_(b, sb::compare(b, "core:equal", "int64",
                                    {b.field_in(zones, zone::kZoneId),
                                     b.literal(sb::int64(false), true, sb::signed_bits(5))})));
        auto const joined = b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
        // Keys are built inside the breaker's stage.
        auto const keys = [&] {
          return std::vector<sb::KeySpec>{{b.field_in(joined, trip::kId), true, false},
                                          {b.field_in(joined, zone::kZoneId), false, true}};
        };
        std::uint64_t kept{};
        if (form == 0) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          kept = b.sort(joined, keys());
        } else if (form == 3) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          kept = b.limit(joined, 100);
        } else {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
          kept = b.top_k(joined, keys(), form == 1 ? 48 : 100);
        }
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const null_hit = [&] {
          return sb::is_null(b, sb::spatial_predicate(b, "spatial:intersects",
                                                      boundary_of(b, kept), pickup_of(b, kept)));
        };
        kept = b.filter(kept, sb::or_(b, null_hit(), sb::not_(b, null_hit())));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.project(kept, {b.field_in(kept, trip::kId), b.field_in(kept, zone::kZoneId)},
                           {{kOutTripId, "id", sb::int64(false)},
                            {kOutZoneId, "zone_id", sb::int64(true)}}));
      };
      if (zones_sorted) {
        f.both_chunkings("lj_point_pairs", label, build);
        continue;
      }
      // Resident zones: every run merges (resident too); trips streamed.
      std::swap(f.t.chunks, trip_chunks);
      expect_oracle(f.ex, f.t, "lj_point_pairs", label, build, false, carried(label, true));
      std::swap(f.t.chunks, trip_single);
      expect_oracle(f.ex, f.t, "lj_point_pairs", label + " one row per chunk", build, false,
                    carried(label, true));
      std::swap(f.t.chunks, trip_single);
      std::swap(f.t.chunks, trip_chunks);
    }
  }
}

// Every spatial call of a streamed region carry and merge (SORT over zone
// chunks, then the join over the carried rows) failed in turn.
void region_carry_faults(Fixture& f, Context const& context) {
  Program const build = [](StageProgramBuilder& b) {
    b.result(grouped_count(b, within_join(b, all_trips(b), sorted_zones(b, true))));
  };
  auto const reference = run_built(f.ex, f.t, false, 0, build);
  ++g_checks;
  CHECK(reference.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "fault reference: %d %s", reference.run.status,
        reference.run.message.c_str());
  auto const baseline = context.spatial_owned_bytes();
  inject_every_spatial_call(
      "faults region SORT streamed", 3,
      [&](std::uint64_t n) {
        auto observed = run_built(f.ex, f.t, true, 0, build, n);
        return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
      },
      [&](std::string const& check, Run const& run) {
        expect_same(check, run, reference.run, false);
      },
      [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
}

constexpr char const* kMixed = "zone_m";
constexpr char const* kMixedRows = "zone_m_rows";
constexpr std::uint32_t kMixedId = 71;
constexpr std::uint32_t kMixedWkb = 72;
constexpr std::uint32_t kMixedOutId = 73;
constexpr std::uint32_t kMixedOutWkb = 74;

// zone_m rows [begin, end), the boundary decoded with CUGEO_GEOMETRY_CUDA_ANY: Point
// layout when the rows hold only Points, EMPTY Points and NULL.
cugeo_geometry_cudf_table* import_mixed_rows(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int64_t>> ids;
  for (std::size_t z = begin; z < end; ++z) ids.emplace_back(oracle::kZoneMixedId[z]);
  table.fixed<std::int64_t>(kMixedId, "zone_id", sb::int64(false), ids);
  table.geometry(kMixedWkb, "boundary_wkb", true,
                 decode_wkb(context, slice(oracle::kZoneMixedBoundaryWkb, begin, end), CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(kMixed, kMixedRows);
}

// `run` with its WKB geometry column (the second) as Text: the hex of each
// valid row's ISO WKB, the oracle's encode(ST_AsBinary(...), 'hex').
Run wkb_as_hex(Run run) {
  if (run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) return run;
  auto& host = *run.result;
  CHECK(host.columns.size() == 2, "%zu columns", host.columns.size());
  auto& column = host.columns[1];
  CHECK(column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, "geometry layout %u", column.layout);
  static char const digits[] = "0123456789abcdef";
  std::vector<std::uint8_t> chars;
  std::vector<std::int64_t> offsets{0};
  for (std::size_t row = 0; row < host.rows; ++row) {
    if (column.valid(row)) {
      for (auto at = column.offsets.at(row); at < column.offsets.at(row + 1); ++at) {
        auto const byte = column.chars.at(static_cast<std::size_t>(at));
        chars.push_back(static_cast<std::uint8_t>(digits[byte >> 4]));
        chars.push_back(static_cast<std::uint8_t>(digits[byte & 15]));
      }
    }
    offsets.push_back(static_cast<std::int64_t>(chars.size()));
  }
  column.logical = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  column.chars = std::move(chars);
  column.offsets = std::move(offsets);
  return run;
}

// zone_m (Points, an EMPTY Point and a NULL beside Polygons and a
// MultiPolygon in one `any` column) -> SORT or TOP_K 5 by zone_id DESC ->
// RESULT (zone_id, boundary as ISO WKB), resident and streamed in chunks
// [0,1) [1,3) [3,4) [4,7) and one row per chunk: the chunks of only Point,
// EMPTY Point or NULL rows decode in the Point layout, the others in the
// region layout, and the breaker merges both ("Merged layouts" in
// contracts/carried-geometry.md). Against bm_mixed_sort_wkb and
// bm_mixed_top_k_wkb, every row's WKB bytes.
void mixed_layouts(Executor& ex, Context const& context) {
  auto const whole = import_mixed_rows(context, 0, oracle::kZoneMixedRows);
  auto contiguous = chunking(context, kMixed, oracle::kZoneMixedRows, {0, 1, 3, 4, 7},
                             import_mixed_rows);
  auto single = chunking(context, kMixed, oracle::kZoneMixedRows,
                         one_row_bounds(oracle::kZoneMixedRows), import_mixed_rows);
  auto const program = [](bool top_k) {
    return [top_k](StageProgramBuilder& b) {
      auto const zones =
          b.read(kMixed, kMixedRows,
                 {{kMixedId, "zone_id", sb::int64(false)},
                  {kMixedWkb, "boundary_wkb", sb::binary(true)}});
      b.begin_stage(top_k ? CUGEO_GEOMETRY_CUDF_IMPL_TOP_K : CUGEO_GEOMETRY_CUDF_IMPL_SORT,
                    top_k ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      std::vector<sb::KeySpec> const keys{{b.field_in(zones, kMixedId), true, false}};
      auto const kept = top_k ? b.top_k(zones, keys, 5) : b.sort(zones, keys);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const boundary =
          sb::geom_from_wkb(b, b.field_in(kept, kMixedWkb),
                            sb::kPointFamily | sb::kRegionFamilies);
      auto const project = b.project(
          kept, {b.field_in(kept, kMixedId), boundary},
          {{kMixedOutId, "zone_id", sb::int64(false)},
           {kMixedOutWkb, "boundary", b.occurrence_type(boundary)}});
      b.result(project, std::vector<sb::FieldSpec>{
                            {kMixedOutId, "zone_id", sb::int64(false)},
                            {kMixedOutWkb, "boundary", b.field_type(project, kMixedOutWkb), 0,
                             CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB}});
    };
  };
  for (auto const top_k : {false, true}) {
    auto const name = top_k ? "bm_mixed_top_k_wkb" : "bm_mixed_sort_wkb";
    auto const label = std::string{top_k ? "mixed layouts TOP_K 5" : "mixed layouts SORT"};
    StageProgramBuilder resident;
    program(top_k)(resident);
    compare_case(label + " resident", wkb_as_hex(ex.run(resident, {{kMixed, whole}})),
                 find_case(name));
    for (auto* chunks : {&contiguous, &single}) {
      stage::StageRuntimeTestHooks hooks;
      stage::set_stage_runtime_test_hooks(&hooks);
      StageProgramBuilder b;
      program(top_k)(b);
      auto run = wkb_as_hex(ex.run(b, {{kMixed, whole}}, chunks));
      stage::set_stage_runtime_test_hooks(nullptr);
      auto const check = label + (chunks == &single ? " one row per chunk" : " streamed");
      compare_case(check, run, find_case(name));
      ++g_checks;
      CHECK(hooks.carried_geometry_rows > 0 && hooks.region_layout_merges != 0,
            "[%s] %llu rows carried, %llu region-layout merges", check.c_str(),
            static_cast<unsigned long long>(hooks.carried_geometry_rows),
            static_cast<unsigned long long>(hooks.region_layout_merges));
    }
  }
  release(contiguous);
  release(single);
  cugeo_geometry_cudf_table_release(whole);
}

constexpr char const* kNullZones = "zone_n";
constexpr char const* kNullZoneRows = "zone_n_rows";
constexpr std::uint32_t kNullZoneId = 75;
constexpr std::uint32_t kNullZoneWkb = 76;
constexpr std::uint32_t kNullOutId = 77;
constexpr std::uint32_t kNullOutHit = 78;

// zone_n rows [begin, end), the boundary decoded with CUGEO_GEOMETRY_CUDA_ANY: a chunk of
// only the NULL row decodes in the Point layout.
cugeo_geometry_cudf_table* import_null_zone_rows(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int64_t>> ids;
  for (std::size_t z = begin; z < end; ++z) ids.emplace_back(oracle::kZoneNullId[z]);
  table.fixed<std::int64_t>(kNullZoneId, "zone_id", sb::int64(false), ids);
  table.geometry(kNullZoneWkb, "boundary_wkb", true,
                 decode_wkb(context, slice(oracle::kZoneNullBoundaryWkb, begin, end), CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(kNullZones, kNullZoneRows);
}

// The CUGEO_GEOMETRY_CUDF_FAMILY_* bits of zone_n's non-NULL boundaries, read from their
// ISO WKB type codes: what a decode of the whole column publishes.
std::uint32_t null_zone_families() {
  std::uint32_t families = 0;
  for (std::size_t z = 0; z < oracle::kZoneNullRows; ++z) {
    auto const* hex = oracle::kZoneNullBoundaryWkb[z];
    if (hex == nullptr) continue;
    std::uint32_t type = 0;
    for (int byte = 3; byte >= 0; --byte)
      type = type << 8 | static_cast<std::uint32_t>(
                             std::stoul(std::string(hex + 2 + 2 * byte, 2), nullptr, 16));
    families |= 1u << (type % 1000 - 1);
  }
  return families;
}

// zone_n (Polygons, a MultiPolygon, a holed Polygon and a NULL boundary in
// one `any` column) -> SORT by zone_id -> each per-row region x constant
// Polygon predicate of the rc_* oracle cases -> RESULT, resident and
// streamed in chunks [0,2) [2,5) [5,6) and one row per chunk: the chunk of
// the NULL row alone decodes in the Point layout, the others in the region
// layout, and the breaker merges both. Against the oracle and the resident
// run; and the merged column publishes the families of the column decoded
// at once, so the NULL row adds none ("Merged layouts" in
// contracts/carried-geometry.md: StageRuntimeTestHooks::merged_families).
void null_chunk_regions(Executor& ex, Context const& context) {
  auto const whole = import_null_zone_rows(context, 0, oracle::kZoneNullRows);
  auto contiguous = chunking(context, kNullZones, oracle::kZoneNullRows, {0, 2, 5, 6},
                             import_null_zone_rows);
  auto single = chunking(context, kNullZones, oracle::kZoneNullRows,
                         one_row_bounds(oracle::kZoneNullRows), import_null_zone_rows);
  auto const families = null_zone_families();
  struct Constant {
    char const* name;
    char const* wkt;
  };
  struct Predicate {
    char const* name;
    char const* call;
  };
  Constant const constants[] = {{"hole", "POLYGON ((4 4, 6 4, 6 6, 4 6, 4 4))"},
                                {"big", "POLYGON ((-1 -1, 11 -1, 11 11, -1 11, -1 -1))"}};
  Predicate const predicates[] = {{"intersects", "spatial:intersects"},
                                  {"contains", "spatial:contains"},
                                  {"within", "spatial:within"},
                                  {"covers", "spatial:covers"},
                                  {"coveredby", "spatial:covered_by"},
                                  {"touches", "spatial:touches"}};
  for (auto const& constant : constants) {
    for (auto const& predicate : predicates) {
      auto const build = [&](StageProgramBuilder& b) {
        auto const zones = b.read(kNullZones, kNullZoneRows,
                                  {{kNullZoneId, "zone_id", sb::int64(false)},
                                   {kNullZoneWkb, "boundary_wkb", sb::binary(true)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const kept = b.sort(zones, {{b.field_in(zones, kNullZoneId), false, false}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const literal = b.literal_geometry(constant.wkt);
        auto const boundary = sb::geom_from_wkb(b, b.field_in(kept, kNullZoneWkb),
                                                sb::kPointFamily | sb::kRegionFamilies);
        auto const hit = sb::spatial_predicate(b, predicate.call, boundary, literal);
        b.result(b.project(kept, {b.field_in(kept, kNullZoneId), hit},
                           {{kNullOutId, "zone_id", sb::int64(false)},
                            {kNullOutHit, "hit", sb::boolean(true)}}));
      };
      auto const name = std::string{"rc_"} + predicate.name + "_" + constant.name;
      auto const label = "NULL chunk " + name;
      StageProgramBuilder resident_program;
      build(resident_program);
      auto const resident = ex.run(resident_program, {{kNullZones, whole}});
      compare_case(label + " resident", resident, find_case(name.c_str()));
      for (auto* chunks : {&contiguous, &single}) {
        stage::StageRuntimeTestHooks hooks;
        stage::set_stage_runtime_test_hooks(&hooks);
        StageProgramBuilder b;
        build(b);
        auto const run = ex.run(b, {{kNullZones, whole}}, chunks);
        stage::set_stage_runtime_test_hooks(nullptr);
        auto const check = label + (chunks == &single ? " one row per chunk" : " streamed");
        compare_case(check, run, find_case(name.c_str()));
        expect_same(check + " as resident", run, resident, true);
        ++g_checks;
        CHECK(hooks.region_layout_merges != 0 && hooks.merged_families == families,
              "[%s] %llu region-layout merges, merged families %#x, the column's %#x",
              check.c_str(), static_cast<unsigned long long>(hooks.region_layout_merges),
              hooks.merged_families, families);
      }
    }
  }
  release(contiguous);
  release(single);
  cugeo_geometry_cudf_table_release(whole);
}

// Point consumers of zone_m's boundary: ST_X and ST_Y, or ST_DWithin
// against a constant Point (the Point path) and the Point/region predicates
// ST_Within(g, polygon) and ST_Contains(polygon, g).
enum class PointConsumers { kCoordinates, kPredicates };

constexpr std::uint32_t kPointOutId = 4601;
constexpr std::uint32_t kPointOutFirst = 4602;
constexpr std::uint32_t kPointOutSecond = 4603;
constexpr std::uint32_t kPointOutThird = 4604;

// zone_m -> SORT by zone_id -> FILTER zone_id IN (1, 3, 4, 6), its Point,
// EMPTY Point and NULL rows (every row without `point_rows`) -> PROJECT
// (zone_id, `consumers`) -> RESULT.
std::function<void(StageProgramBuilder&)> point_consumer_program(PointConsumers consumers,
                                                                 bool point_rows) {
  return [consumers, point_rows](StageProgramBuilder& b) {
    auto const zones = b.read(kMixed, kMixedRows,
                              {{kMixedId, "zone_id", sb::int64(false)},
                               {kMixedWkb, "boundary_wkb", sb::binary(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto rows = b.sort(zones, {{b.field_in(zones, kMixedId), false, false}});
    if (point_rows) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const id = [&](std::int64_t value) {
        return b.literal(sb::int64(false), true, sb::signed_bits(value));
      };
      rows = b.filter(rows, sb::compare(b, "core:in_list", "int64",
                                        {b.field_in(rows, kMixedId), id(1), id(3), id(4), id(6)}));
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const boundary = [&] {
      return sb::geom_from_wkb(b, b.field_in(rows, kMixedWkb),
                               sb::kPointFamily | sb::kRegionFamilies);
    };
    std::vector<std::uint64_t> items{b.field_in(rows, kMixedId)};
    if (consumers == PointConsumers::kCoordinates) {
      items.push_back(sb::st_x(b, boundary()));
      items.push_back(sb::st_y(b, boundary()));
    } else {
      constexpr char const* square = "POLYGON ((0 0, 5 0, 5 5, 0 5, 0 0))";
      auto const radius = b.literal(sb::float64(false), true, sb::float_bits(1.5));
      items.push_back(sb::dwithin(b, boundary(), b.literal_geometry("POINT (2 3)"), radius));
      items.push_back(
          sb::spatial_predicate(b, "spatial:within", boundary(), b.literal_geometry(square)));
      items.push_back(
          sb::spatial_predicate(b, "spatial:contains", b.literal_geometry(square), boundary()));
    }
    std::uint32_t const ids[] = {kPointOutId, kPointOutFirst, kPointOutSecond, kPointOutThird};
    char const* const names[] = {"zone_id", "first", "second", "third"};
    std::vector<sb::FieldSpec> fields;
    for (std::size_t i = 0; i < items.size(); ++i) {
      fields.push_back({ids[i], names[i], b.occurrence_type(items[i])});
    }
    b.result(b.project(rows, items, fields));
  };
}

// A region-layout operand of Point rows ("Point consumers over region-layout
// rows" in contracts/carried-geometry.md): zone_m resident (decoded at once
// in the region layout) and streamed in chunks [0,1) [1,3) [3,4) [4,7) and
// one row per chunk (a SORT merging Point-layout and region-layout chunks
// into the region layout), filtered to its Point, EMPTY Point and NULL rows:
// ST_X and ST_Y (bm_mixed_point_xy) read the frame's rows in the Point
// layout (StageRuntimeTestHooks::point_layout_conversions is nonzero). Over
// every row, a Polygon row among them, ST_X and ST_Y refuse with
// CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. The column's families are mixed, so ST_DWithin's
// Point path and the Point/region predicates attempt no conversion (no
// conversion and no decline) and answer through their any-family
// evaluators, filtered (bm_mixed_point_predicates) or not
// (bm_mixed_predicates).
void point_operand_merged(Executor& ex, Context const& context) {
  auto const whole = import_mixed_rows(context, 0, oracle::kZoneMixedRows);
  auto contiguous = chunking(context, kMixed, oracle::kZoneMixedRows, {0, 1, 3, 4, 7},
                             import_mixed_rows);
  auto single = chunking(context, kMixed, oracle::kZoneMixedRows,
                         one_row_bounds(oracle::kZoneMixedRows), import_mixed_rows);
  struct Form {
    PointConsumers consumers;
    bool point_rows;
    char const* oracle;  // nullptr: refused
    char const* label;
  };
  Form const forms[] = {
      {PointConsumers::kCoordinates, true, "bm_mixed_point_xy", "ST_X, ST_Y of Point rows"},
      {PointConsumers::kPredicates, true, "bm_mixed_point_predicates",
       "ST_DWithin, ST_Within, ST_Contains of Point rows"},
      {PointConsumers::kCoordinates, false, nullptr, "ST_X, ST_Y of every row"},
      {PointConsumers::kPredicates, false, "bm_mixed_predicates",
       "ST_DWithin, ST_Within, ST_Contains of every row"},
  };
  for (auto const& form : forms) {
    std::optional<Run> resident;
    for (auto* chunks : {static_cast<Chunks*>(nullptr), &contiguous, &single}) {
      stage::StageRuntimeTestHooks hooks;
      stage::set_stage_runtime_test_hooks(&hooks);
      StageProgramBuilder b;
      point_consumer_program(form.consumers, form.point_rows)(b);
      auto run = ex.run(b, {{kMixed, whole}}, chunks);
      stage::set_stage_runtime_test_hooks(nullptr);
      auto const check = std::string{form.label} +
                         (chunks == nullptr  ? " resident"
                          : chunks == &single ? " one row per chunk"
                                              : " streamed");
      ++g_checks;
      if (form.oracle == nullptr) {
        CHECK(run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "[%s] status %d: %s", check.c_str(),
              run.status, run.message.c_str());
        continue;
      }
      compare_case(check, run, find_case(form.oracle));
      auto const converted = form.consumers == PointConsumers::kCoordinates
                                 ? hooks.point_layout_conversions != 0
                                 : hooks.point_layout_conversions == 0 &&
                                       hooks.point_layout_declines == 0;
      CHECK(converted, "[%s] %llu Point-layout conversions, %llu declined", check.c_str(),
            static_cast<unsigned long long>(hooks.point_layout_conversions),
            static_cast<unsigned long long>(hooks.point_layout_declines));
      CHECK(chunks == nullptr || hooks.region_layout_merges != 0,
            "[%s] the SORT merged no region-layout parts", check.c_str());
      if (chunks == nullptr) {
        resident = std::move(run);
      } else {
        expect_same(check + " as resident", run, *resident, true);
      }
    }
  }
  release(contiguous);
  release(single);
  cugeo_geometry_cudf_table_release(whole);
}

constexpr char const* kDeclaredTrips = "trip_d";
constexpr char const* kDeclaredTripRows = "trip_d_rows";
constexpr std::uint32_t kDeclaredId = 4611;
constexpr std::uint32_t kDeclaredPickup = 4612;
constexpr std::uint32_t kDeclaredOutId = 4613;
constexpr std::uint32_t kDeclaredOutX = 4614;
constexpr std::uint32_t kDeclaredOutY = 4615;
constexpr std::uint32_t kDeclaredFamilies =
    CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;

Decoded decode_declared_pickups(Context const& context, std::size_t begin, std::size_t end) {
  return decode_wkb(context, slice(oracle::kTripPickupWkb, begin, end), CUGEO_GEOMETRY_CUDA_ANY, 0, nullptr,
                    kDeclaredFamilies);
}

// The trips' ids and pickups [begin, end), the pickups decoded with
// CUGEO_GEOMETRY_CUDA_ANY under a declared mask holding region families, as a file source
// whose schema declares them decodes them.
cugeo_geometry_cudf_table* import_declared_pickups(Context const& context, std::size_t begin,
                                     std::size_t end) {
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(kDeclaredId, "id", sb::int64(false),
                            slice(oracle::kTripId, begin, end));
  table.geometry(kDeclaredPickup, "pickup_wkb", true,
                 decode_declared_pickups(context, begin, end));
  return table.import(kDeclaredTrips, kDeclaredTripRows);
}

// The trips' pickups (Points, EMPTY Points, NULL) under a declared mask of
// Point, Polygon and MultiPolygon -> PROJECT (id, ST_X, ST_Y) -> RESULT,
// resident and streamed in chunks [0,3) [3,4) [4,14) [14,15) [15,48) and one
// row per chunk, against null_chunk_point_xy and the resident run. Resident,
// the column decodes in the Point layout and converts nothing; a streamed
// chunk of only NULL rows decodes in the region layout, and ST_X and ST_Y
// read it in the Point layout (StageRuntimeTestHooks::
// point_layout_conversions is nonzero streamed, zero resident).
void null_chunk_points(Executor& ex, Context const& context) {
  auto const kind_of = [&](std::size_t begin, std::size_t end) {
    auto const decoded = decode_declared_pickups(context, begin, end);
    auto const kind = decoded.info.kind;
    cugeo_geometry_cuda_geometry_release(decoded.geometry);
    return kind;
  };
  ++g_checks;
  CHECK(kind_of(0, oracle::kTripRows) == CUGEO_GEOMETRY_CUDA_POINT && kind_of(3, 4) == CUGEO_GEOMETRY_CUDA_REGION,
        "the whole column decodes in the Point layout and a NULL-only chunk in the region "
        "layout");
  auto const whole = import_declared_pickups(context, 0, oracle::kTripRows);
  std::vector<std::size_t> const bounds{0, 3, 4, 14, 15, oracle::kTripRows};
  auto contiguous = chunking(context, kDeclaredTrips, oracle::kTripRows, bounds,
                             import_declared_pickups);
  auto single = chunking(context, kDeclaredTrips, oracle::kTripRows,
                         one_row_bounds(oracle::kTripRows), import_declared_pickups);
  auto const null_chunks = [](std::vector<std::size_t> const& chunk_bounds) {
    std::uint64_t count = 0;
    for (std::size_t c = 0; c + 1 < chunk_bounds.size(); ++c) {
      auto all_null = chunk_bounds[c] < chunk_bounds[c + 1];
      for (auto row = chunk_bounds[c]; row < chunk_bounds[c + 1]; ++row) {
        all_null = all_null && oracle::kTripPickupWkb[row] == nullptr;
      }
      count += all_null ? 1 : 0;
    }
    return count;
  };
  auto const build = [](StageProgramBuilder& b) {
    auto const trips = b.read(kDeclaredTrips, kDeclaredTripRows,
                              {{kDeclaredId, "id", sb::int64(false)},
                               {kDeclaredPickup, "pickup_wkb", sb::binary(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const pickup = [&] {
      return sb::geom_from_wkb(b, b.field_in(trips, kDeclaredPickup),
                               sb::kPointFamily | sb::kRegionFamilies);
    };
    auto const x = sb::st_x(b, pickup());
    auto const y = sb::st_y(b, pickup());
    b.result(b.project(trips, {b.field_in(trips, kDeclaredId), x, y},
                       {{kDeclaredOutId, "id", sb::int64(false)},
                        {kDeclaredOutX, "x", b.occurrence_type(x)},
                        {kDeclaredOutY, "y", b.occurrence_type(y)}}));
  };
  std::optional<Run> resident;
  struct Chunking {
    Chunks* chunks;
    std::uint64_t null_chunks;
    char const* label;
  };
  Chunking const chunkings[] = {
      {nullptr, 0, "resident"},
      {&contiguous, null_chunks(bounds), "streamed"},
      {&single, null_chunks(one_row_bounds(oracle::kTripRows)), "one row per chunk"}};
  for (auto const& chunking : chunkings) {
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    build(b);
    auto run = ex.run(b, {{kDeclaredTrips, whole}}, chunking.chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const check = std::string{"NULL-only chunk ST_X, ST_Y "} + chunking.label;
    compare_case(check, run, find_case("null_chunk_point_xy"));
    ++g_checks;
    CHECK(chunking.chunks == nullptr
              ? hooks.point_layout_conversions == 0
              : chunking.null_chunks != 0 && hooks.point_layout_conversions != 0,
          "[%s] %llu Point-layout conversions, %llu NULL-only chunks", check.c_str(),
          static_cast<unsigned long long>(hooks.point_layout_conversions),
          static_cast<unsigned long long>(chunking.null_chunks));
    if (chunking.chunks == nullptr) {
      resident = std::move(run);
    } else {
      expect_same(check + " as resident", run, *resident, true);
    }
  }
  release(contiguous);
  release(single);
  cugeo_geometry_cudf_table_release(whole);
}

constexpr std::uint32_t kRegionOutId = 4621;
constexpr std::uint32_t kRegionOutDWithin = 4622;
constexpr std::uint32_t kRegionOutWithin = 4623;
constexpr std::uint32_t kRegionOutContains = 4624;

// trip_d -> SORT by id -> PROJECT (id, ST_DWithin(pickup, POINT (3.5 4), 2)
// and, unless `dwithin_only`, ST_Within(pickup, square) and
// ST_Contains(square, pickup)) -> RESULT.
std::function<void(StageProgramBuilder&)> sorted_pickup_program(bool dwithin_only) {
  return [dwithin_only](StageProgramBuilder& b) {
    auto const trips = b.read(kDeclaredTrips, kDeclaredTripRows,
                              {{kDeclaredId, "id", sb::int64(false)},
                               {kDeclaredPickup, "pickup_wkb", sb::binary(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const rows = b.sort(trips, {{b.field_in(trips, kDeclaredId), false, false}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const pickup = [&] {
      return sb::geom_from_wkb(b, b.field_in(rows, kDeclaredPickup),
                               sb::kPointFamily | sb::kRegionFamilies);
    };
    constexpr char const* square = "POLYGON ((0 0, 4 0, 4 5, 0 5, 0 0))";
    auto const radius = b.literal(sb::float64(false), true, sb::float_bits(2.0));
    std::vector<std::uint64_t> items{
        b.field_in(rows, kDeclaredId),
        sb::dwithin(b, pickup(), b.literal_geometry("POINT (3.5 4)"), radius)};
    if (!dwithin_only) {
      items.push_back(
          sb::spatial_predicate(b, "spatial:within", pickup(), b.literal_geometry(square)));
      items.push_back(
          sb::spatial_predicate(b, "spatial:contains", b.literal_geometry(square), pickup()));
    }
    std::uint32_t const ids[] = {kRegionOutId, kRegionOutDWithin, kRegionOutWithin,
                                 kRegionOutContains};
    char const* const names[] = {"id", "dwithin", "within", "contains"};
    std::vector<sb::FieldSpec> fields;
    for (std::size_t i = 0; i < items.size(); ++i) {
      fields.push_back({ids[i], names[i], b.occurrence_type(items[i])});
    }
    b.result(b.project(rows, items, fields));
  };
}

// A region-layout operand whose families are the Point family alone: the
// trips' pickups under a declared mask holding region families, streamed in
// chunks [0,3) [3,4) [4,14) [14,15) [15,48) and one row per chunk, so that
// their NULL-only chunks decode in the region layout, and kept by a SORT,
// which merges them into the region layout with the families of the pickups
// (StageRuntimeTestHooks::merged_families). ST_DWithin's Point path and the
// Point/region predicates after it read the merged rows in the Point layout
// (point_layout_conversions is nonzero); resident, the column is in the
// Point layout and converts nothing. Against region_point_predicates and the
// resident run.
void region_points(Executor& ex, Context const& context) {
  auto const whole = import_declared_pickups(context, 0, oracle::kTripRows);
  auto contiguous = chunking(context, kDeclaredTrips, oracle::kTripRows,
                             {0, 3, 4, 14, 15, oracle::kTripRows}, import_declared_pickups);
  auto single = chunking(context, kDeclaredTrips, oracle::kTripRows,
                         one_row_bounds(oracle::kTripRows), import_declared_pickups);
  std::optional<Run> resident;
  for (auto* chunks : {static_cast<Chunks*>(nullptr), &contiguous, &single}) {
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    sorted_pickup_program(false)(b);
    auto run = ex.run(b, {{kDeclaredTrips, whole}}, chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const check = std::string{"sorted pickups, predicates "} +
                       (chunks == nullptr  ? "resident"
                        : chunks == &single ? "one row per chunk"
                                            : "streamed");
    compare_case(check, run, find_case("region_point_predicates"));
    ++g_checks;
    if (chunks == nullptr) {
      CHECK(hooks.point_layout_conversions == 0 && hooks.point_layout_declines == 0,
            "[%s] %llu Point-layout conversions, %llu declined", check.c_str(),
            static_cast<unsigned long long>(hooks.point_layout_conversions),
            static_cast<unsigned long long>(hooks.point_layout_declines));
      resident = std::move(run);
      continue;
    }
    CHECK(hooks.region_layout_merges != 0 && hooks.merged_families == CUGEO_GEOMETRY_CUDA_FAMILY_POINT &&
              hooks.point_layout_conversions != 0,
          "[%s] %llu region-layout merges of families %#x; %llu Point-layout conversions",
          check.c_str(), static_cast<unsigned long long>(hooks.region_layout_merges),
          hooks.merged_families, static_cast<unsigned long long>(hooks.point_layout_conversions));
    expect_same(check + " as resident", run, *resident, true);
  }
  release(contiguous);
  release(single);
  cugeo_geometry_cudf_table_release(whole);
}

// ST_DWithin's Point path over the sorted pickups streamed in chunks [0,3)
// [3,4) [4,14) [14,15) [15,48) (a region-layout operand of the Point family
// alone, as region_points), with `hooks` (fault injection, telemetry).
Run sorted_pickup_dwithin(Executor& ex, cugeo_geometry_cudf_table* whole, Chunks& chunks,
                          stage::StageRuntimeTestHooks& hooks) {
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  sorted_pickup_program(true)(b);
  auto run = ex.run(b, {{kDeclaredTrips, whole}}, &chunks);
  stage::set_stage_runtime_test_hooks(nullptr);
  return run;
}

// The Point-layout conversion of sorted_pickup_dwithin failing at its gather
// (StageFaults::point_operand_call, located by a counting run), each failure
// thrown in place of the gather: CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED and host staging
// exhaustion (HostAllocationFailed) each decline it, and the any-family
// evaluator answers region_point_dwithin with a decline counted; a device
// fault (map_spatial_status(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR)) ends the run with that
// status, no result and no decline. A clean run after them is exact.
void point_operand_capacity_merge(Executor& ex, Context const& context) {
  using Failure = stage::StageFaults::Failure;
  auto const whole = import_declared_pickups(context, 0, oracle::kTripRows);
  auto contiguous = chunking(context, kDeclaredTrips, oracle::kTripRows,
                             {0, 3, 4, 14, 15, oracle::kTripRows}, import_declared_pickups);
  auto const& expected = find_case("region_point_dwithin");
  auto const injected = [&](std::uint64_t call, Failure as, stage::StageRuntimeTestHooks& hooks) {
    hooks.faults.fail_spatial_call = call;
    hooks.faults.fail_spatial_as = as;
    return sorted_pickup_dwithin(ex, whole, contiguous, hooks);
  };
  stage::StageRuntimeTestHooks counting;
  auto const counted =
      injected(std::numeric_limits<std::uint64_t>::max(), Failure::kCapacity, counting);
  compare_case("ST_DWithin Point path, counted", counted, expected);
  auto const call = counting.faults.point_operand_call;
  ++g_checks;
  CHECK(call != 0 && counting.point_layout_conversions != 0,
        "the counting run converted (gather at spatial call %llu, %llu conversions)",
        static_cast<unsigned long long>(call),
        static_cast<unsigned long long>(counting.point_layout_conversions));
  struct Declined {
    Failure as;
    char const* label;
  };
  for (auto const& form : {Declined{Failure::kCapacity, "capacity refusal"},
                           Declined{Failure::kHostAllocation, "host allocation failure"}}) {
    stage::StageRuntimeTestHooks hooks;
    auto const run = injected(call, form.as, hooks);
    auto const check = std::string{"ST_DWithin Point path, "} + form.label + " at the gather";
    compare_case(check, run, expected);
    ++g_checks;
    CHECK(hooks.faults.point_operand_call == call && hooks.point_layout_declines != 0,
          "[%s] gather at spatial call %llu (injected at %llu), %llu declined", check.c_str(),
          static_cast<unsigned long long>(hooks.faults.point_operand_call),
          static_cast<unsigned long long>(call),
          static_cast<unsigned long long>(hooks.point_layout_declines));
  }
  {
    stage::StageRuntimeTestHooks hooks;
    auto const run = injected(call, Failure::kDeviceFault, hooks);
    ++g_checks;
    CHECK(run.status == cugeo::geometry::cudf::detail::map_spatial_status(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR) &&
              !run.result.has_value() && hooks.faults.point_operand_call == call &&
              hooks.point_layout_declines == 0,
          "[ST_DWithin Point path, device fault at the gather] status %d, result %d, gather at "
          "spatial call %llu (injected at %llu), %llu declined",
          run.status, run.result.has_value() ? 1 : 0,
          static_cast<unsigned long long>(hooks.faults.point_operand_call),
          static_cast<unsigned long long>(call),
          static_cast<unsigned long long>(hooks.point_layout_declines));
  }
  stage::StageRuntimeTestHooks clean;
  compare_case("ST_DWithin Point path, clean after the faults",
               sorted_pickup_dwithin(ex, whole, contiguous, clean), expected);
  release(contiguous);
  cugeo_geometry_cudf_table_release(whole);
}

// sorted_pickup_dwithin with a terminal CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED injected at
// every cuda-provider call in turn (inject_every_spatial_call; the SDK
// is not called, so no driver retry runs): a failure at a
// call of the Point-layout conversion is absorbed (the conversion declines
// and the any-family evaluator answers region_point_dwithin); a failure at
// any other call ends the run with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED; nothing leaks.
// At least one injection is absorbed.
void point_operand_capacity(Executor& ex, Context const& context) {
  auto const whole = import_declared_pickups(context, 0, oracle::kTripRows);
  auto contiguous = chunking(context, kDeclaredTrips, oracle::kTripRows,
                             {0, 3, 4, 14, 15, oracle::kTripRows}, import_declared_pickups);
  auto const& expected = find_case("region_point_dwithin");
  auto const baseline = context.spatial_owned_bytes();
  std::uint64_t declined_runs = 0;
  inject_every_spatial_call(
      "ST_DWithin Point path, capacity", 1,
      [&](std::uint64_t n) {
        stage::StageRuntimeTestHooks hooks;
        hooks.faults.fail_spatial_call = n;
        auto run = sorted_pickup_dwithin(ex, whole, contiguous, hooks);
        auto const calls = hooks.faults.spatial_calls;
        auto const absorbed =
            run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && calls >= n ? hooks.point_layout_declines : 0;
        if (absorbed != 0) ++declined_runs;
        return FaultRun{std::move(run), calls, absorbed};
      },
      [&](std::string const& check, Run const& run) { compare_case(check, run, expected); },
      [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  ++g_checks;
  CHECK(declined_runs != 0, "no injected capacity refusal declined a Point-layout conversion");
  release(contiguous);
  cugeo_geometry_cudf_table_release(whole);
}

// The (id, zone_id) rows of a result, sorted; zone_id -1 for NULL.
std::vector<std::pair<std::int64_t, std::int64_t>> id_zone_rows(Run const& run) {
  std::vector<std::pair<std::int64_t, std::int64_t>> rows;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "id/zone rows of a failed run: %d %s", run.status,
        run.message.c_str());
  auto const& r = *run.result;
  for (std::size_t i = 0; i < r.rows; ++i) {
    rows.emplace_back(r.columns[0].integer(i),
                      r.columns[1].valid(i) ? r.columns[1].integer(i) : -1);
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

// Adversarial review cases. review_left_nulls: a later read of the
// null-extended side's boundary is NULL on exactly the null-extended rows
// (FILTER ... IS NULL keeps exactly them, IS NOT NULL exactly the matched
// ones), through SORT, TOP_K 48, TOP_K 5 and LIMIT 100. review_ties_limits:
// TOP_K keyed only by zone_id over fan-out pairs (ties broken by row id),
// LIMIT 0 and 1 over streamed zones, and a boundary read only through a
// renaming PROJECT after the breaker.
void review_left_nulls(Fixture& f, Chunks& trip_chunks, Chunks& trip_single, Part part) {
  enum class Keep { kAll, kNullBoundary, kBoundary };
  auto const left_program = [](int form, bool zones_sorted, Keep keep) -> Program {
    return [=](StageProgramBuilder& b) {
      auto const trips = all_trips(b);
      auto const zones = zones_sorted ? sorted_zones(b, false) : all_zones(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on = sb::and_(
          b, sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), boundary_of(b, zones)),
          sb::not_(b, sb::compare(b, "core:equal", "int64",
                                  {b.field_in(zones, zone::kZoneId),
                                   b.literal(sb::int64(false), true, sb::signed_bits(5))})));
      auto const joined = b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
      auto const keys = [&] {
        return std::vector<sb::KeySpec>{{b.field_in(joined, trip::kId), true, false},
                                        {b.field_in(joined, zone::kZoneId), false, true}};
      };
      std::uint64_t kept{};
      if (form == 0) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        kept = b.sort(joined, keys());
      } else if (form == 3) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        kept = b.limit(joined, 100);
      } else {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        kept = b.top_k(joined, keys(), form == 1 ? 48 : 5);
      }
      if (keep != Keep::kAll) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const null_hit = sb::is_null(
            b, sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, kept),
                                     pickup_of(b, kept)));
        kept = b.filter(kept, keep == Keep::kNullBoundary ? null_hit : sb::not_(b, null_hit));
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.project(kept, {b.field_in(kept, trip::kId), b.field_in(kept, zone::kZoneId)},
                         {{kOutTripId, "id", sb::int64(false)},
                          {kOutZoneId, "zone_id", sb::int64(true)}}));
    };
  };
  std::vector<std::pair<std::int64_t, std::int64_t>> oracle_rows;
  auto const& oracle_case = find_case("lj_point_pairs");
  for (std::size_t i = 0; i < oracle_case.rows; ++i) {
    auto const* zone_cell = oracle_case.cells[2 * i + 1];
    oracle_rows.emplace_back(std::stoll(oracle_case.cells[2 * i]),
                             zone_cell == nullptr ? -1 : std::stoll(zone_cell));
  }
  std::sort(oracle_rows.begin(), oracle_rows.end());
  std::size_t case_index = 0;
  for (auto const zones_sorted : {false, true}) {
    for (auto const form : {0, 1, 2, 3}) {
      if (!part.owns(case_index++)) continue;
      auto const label = std::string{"review LEFT NULL rows, form "} + std::to_string(form) +
                         (zones_sorted ? " zones sorted" : " zones resident");
      // The resident unfiltered run splits into the expected NULL / non-NULL rows.
      auto const all = run_built(f.ex, f.t, false, 0, left_program(form, zones_sorted, Keep::kAll));
      auto const rows = id_zone_rows(all.run);
      std::vector<std::pair<std::int64_t, std::int64_t>> nulls, matched;
      for (auto const& row : rows) (row.second < 0 ? nulls : matched).push_back(row);
      // Every form but TOP_K 5 keeps all 48 rows: the oracle's (34 NULL).
      ++g_checks;
      CHECK(form == 2 || rows == oracle_rows, "[%s] resident rows differ from lj_point_pairs",
            label.c_str());
      for (auto const keep : {Keep::kNullBoundary, Keep::kBoundary}) {
        auto const& want = keep == Keep::kNullBoundary ? nulls : matched;
        auto const program = left_program(form, zones_sorted, keep);
        for (auto const chunking : {0, 1, 2}) {  // resident, chunked, one row per chunk
          auto* stream = zones_sorted ? &f.zone_single : &trip_single;
          if (chunking == 1 && !zones_sorted) std::swap(f.t.chunks, trip_chunks);
          if (chunking == 2) std::swap(f.t.chunks, *stream);
          for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
            auto const observed = run_built(f.ex, f.t, chunking != 0, capacity, program);
            auto const name = label + (keep == Keep::kNullBoundary ? " IS NULL" : " NOT NULL") +
                              " chunking " + std::to_string(chunking) + " capacity " +
                              std::to_string(capacity);
            ++g_checks;
            CHECK(id_zone_rows(observed.run) == want, "[%s] rows differ (%zu expected)",
                  name.c_str(), want.size());
          }
          if (chunking == 2) std::swap(f.t.chunks, *stream);
          if (chunking == 1 && !zones_sorted) std::swap(f.t.chunks, trip_chunks);
        }
      }
    }
  }
}

void review_ties_limits(Fixture& f) {
  // Ties: pairs keyed only by zone_id DESC (many pairs per zone), k = 2, 6,
  // 1000. (TOP_K 1 makes both operands zero-or-one constants, which the plan
  // refuses for a two-geometry predicate, resident too.)
  for (auto const k : {std::uint64_t{2}, std::uint64_t{6}, std::uint64_t{1000}}) {
    f.same_as_resident("review ties TOP_K " + std::to_string(k), true, [k](StageProgramBuilder& b) {
      auto const trips = all_trips(b, true);
      auto const zones = sorted_zones(b, true);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const joined = b.join(
          zones, trips,
          sb::spatial_predicate(b, "spatial:contains", boundary_of(b, zones), pickup_of(b, trips)),
          CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      auto const kept = b.top_k(joined, {{b.field_in(joined, zone::kZoneId), true, false}}, k);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const filtered = b.filter(
          kept, sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, kept),
                                      dropoff_of(b, kept)));
      b.result(project_pairs(b, filtered));
    });
  }
  // LIMIT 1 keeps the first streamed zone; LIMIT 0 never pulls it.
  f.same_as_resident("review LIMIT 1", false, [](StageProgramBuilder& b) {
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const limited = b.limit(zones, 1);
    auto const trips = all_trips(b);
    b.result(grouped_count(b, within_join(b, trips, limited)));
  });
  {
    Program const limit0 = [](StageProgramBuilder& b) {
      auto const zones = sorted_zones(b, true);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const limited = b.limit(zones, 0);
      auto const trips = all_trips(b);
      b.result(grouped_count(b, within_join(b, trips, limited)));
    };
    auto const resident = run_built(f.ex, f.t, false, 0, limit0);
    for (auto const streamed : {false, true}) {
      auto const observed = run_built(f.ex, f.t, streamed, 0, limit0);
      ++g_checks;
      CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result->rows == 0,
            "[review LIMIT 0 %d] status %d rows", int(streamed), observed.run.status);
      same_result("review LIMIT 0", observed.run, resident.run);
    }
  }
  // The boundary read after the breaker only through a renaming PROJECT.
  // (Group output order is unspecified: compared as a row set.)
  f.both_chunkings("sj_q4_within", "review renamed boundary after SORT",
                   [](StageProgramBuilder& b) {
    auto const zones = sorted_zones(b, false);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const g = boundary_of(b, zones);
    auto const renamed = b.project(zones, {b.field_in(zones, zone::kZoneId), g},
                                   {{kZoneD, "zone_id2", sb::int64(false)},
                                    {kRegionD, "region2", b.occurrence_type(g)}});
    auto const trips = all_trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined = b.join(
        trips, renamed,
        sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                              b.field_in(renamed, kRegionD)),
        CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(joined, {b.field_in(joined, kZoneD)},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{kOutZoneId, "zone_id", sb::int64(false)},
                          {kOutCount, "n", sb::int64(false)}}));
  });
}

// A spatial budget scan: every streamed run of a SORT carrying the zones one
// row per chunk either equals the resident run or fails LIMIT_EXCEEDED from a
// real provider capacity refusal, leaving no spatial bytes owned. (These
// fixtures are small, so the refusal lands before the carry; the gather's own
// refusal is tested in backends/cuda/tests/sdk/geometry_gather.cpp.)
// The budgets are multiples of the bytes the imported inputs own in the
// spatial child, which charges whole pinned pages without a pool and 256-byte
// allocations through the context's pool (cugeo_geometry_cuda_device_allocator), so the
// scan reaches both outcomes on either route.
void review_budget() {
  Program const build = [](StageProgramBuilder& b) {
    b.result(grouped_count(b, within_join(b, all_trips(b), sorted_zones(b, true))));
  };
  auto const import_all = [](Context& context) {
    Tables tables;
    tables.trip = import_trip(context, 0, oracle::kTripRows);
    tables.zone = import_zone(context);
    tables.chunks = chunking(context, sb::kZone, oracle::kZoneRows,
                             one_row_bounds(oracle::kZoneRows), import_zone_rows);
    return tables;
  };
  auto const release_all = [](Tables& tables) {
    release(tables.chunks);
    cugeo_geometry_cudf_table_release(tables.zone);
    cugeo_geometry_cudf_table_release(tables.trip);
  };
  std::uint64_t inputs = 0;
  {
    Context probe;
    auto tables = import_all(probe);
    inputs = probe.spatial_owned_bytes();
    release_all(tables);
  }
  CHECK(inputs != 0, "the imported inputs own no spatial bytes");
  int exceeded = 0, succeeded = 0;
  for (std::uint64_t quarters : {5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64}) {
    auto const budget = inputs * quarters / 4;
    ContextResources resources;
    resources.spatial_device_bytes = budget;
    Context context{resources};
    auto tables = import_all(context);
    {
      Executor ex{context};
      auto const reference = run_built(ex, tables, false, 0, build);
      auto const baseline = context.spatial_owned_bytes();
      auto const observed = run_built(ex, tables, true, 0, build);
      auto const owned = context.spatial_owned_bytes();
      std::fprintf(stderr, "review budget %llu bytes: resident %d, streamed %d %s (owned %llu -> %llu)\n",
                   static_cast<unsigned long long>(budget), reference.run.status, observed.run.status,
                   observed.run.message.c_str(), static_cast<unsigned long long>(baseline),
                   static_cast<unsigned long long>(owned));
      ++g_checks;
      CHECK(owned == baseline, "[review budget %llu bytes] owned %llu -> %llu",
            static_cast<unsigned long long>(budget), static_cast<unsigned long long>(baseline),
            static_cast<unsigned long long>(owned));
      if (observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        ++succeeded;
        if (reference.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
          expect_same("review budget " + std::to_string(budget), observed.run, reference.run,
                      false);
        }
      } else {
        ++exceeded;
        CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED &&
                  observed.run.message.find("injected") == std::string::npos,
              "[review budget %llu bytes] status %d %s", static_cast<unsigned long long>(budget),
              observed.run.status, observed.run.message.c_str());
      }
    }
    release_all(tables);
  }
  ++g_checks;
  CHECK(exceeded > 0 && succeeded > 0, "review budget: %d exceeded, %d succeeded", exceeded,
        succeeded);
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  tables.zone = import_zone(context);
  tables.chunks = chunking(context, sb::kZone, oracle::kZoneRows, {0, 2, 2, oracle::kZoneRows},
                           import_zone_rows);
  auto zone_single = chunking(context, sb::kZone, oracle::kZoneRows,
                              one_row_bounds(oracle::kZoneRows), import_zone_rows);
  auto trip_chunks = chunking(context, sb::kTrip, oracle::kTripRows,
                              {0, 17, 17, 30, oracle::kTripRows}, import_trip_rows);
  auto trip_single = chunking(context, sb::kTrip, oracle::kTripRows,
                              one_row_bounds(oracle::kTripRows), import_trip_rows);
  {
    Executor executor{context};
    Fixture fixture{executor, tables, zone_single};
    sections("regions_through_breakers", [&] { regions_through_breakers(fixture); });
    sections("fan_out_pairs", [&] { fan_out_pairs(fixture); });
    for (std::size_t index = 0; index < kLeftNullParts; ++index) {
      auto const name = "left_null_extended_" + std::to_string(index);
      sections(name.c_str(), [&] {
        left_null_extended(fixture, trip_chunks, trip_single, {index, kLeftNullParts});
      });
    }
    sections("region_carry_faults", [&] { region_carry_faults(fixture, context); });
    sections("mixed_layouts", [&] { mixed_layouts(executor, context); });
    sections("null_chunk_regions", [&] { null_chunk_regions(executor, context); });
    sections("point_operand_merged", [&] { point_operand_merged(executor, context); });
    sections("null_chunk_points", [&] { null_chunk_points(executor, context); });
    sections("region_points", [&] { region_points(executor, context); });
    sections("point_operand_capacity_merge",
             [&] { point_operand_capacity_merge(executor, context); });
    sections("point_operand_capacity", [&] { point_operand_capacity(executor, context); });
    for (std::size_t index = 0; index < kReviewLeftNullParts; ++index) {
      auto const name = "review_left_nulls_" + std::to_string(index);
      sections(name.c_str(), [&] {
        review_left_nulls(fixture, trip_chunks, trip_single, {index, kReviewLeftNullParts});
      });
    }
    sections("review_ties_limits", [&] { review_ties_limits(fixture); });
    sections("review_budget", [] { review_budget(); });
  }
  for (auto* chunks : {&tables.chunks, &zone_single, &trip_chunks, &trip_single}) release(*chunks);
  cugeo_geometry_cudf_table_release(tables.zone);
  cugeo_geometry_cudf_table_release(tables.trip);
  sections.finish();
  std::printf("streamed region geometry across breakers (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
