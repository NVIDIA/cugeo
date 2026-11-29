// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

#include "live_stage_grouped_region_shapes.inc"

struct Zones final {
  std::size_t rows{};
  std::function<cugeo_geometry_cudf_table*(std::size_t, std::size_t)> import;
  cugeo_geometry_cudf_table* whole{};
  cugeo_geometry_cudf_table* empty{};
};

struct Fixture final {
  Tables t;
  cugeo_geometry_cudf_table* trip_empty{};
  Zones zone;
  Zones zone_n;
  Zones zone_k;
  Zones& of(Regions regions) {
    return regions == Regions::kZoneN ? zone_n : regions == Regions::kZoneK ? zone_k : zone;
  }
};

// The INNER shapes and the forced-generic twins run in this many sections
// each (one ctest entry per section; cmake/CugeoGeometryCudfLiveStageTests.cmake).
constexpr std::size_t kInnerParts = 2;
constexpr std::size_t kSpatialJoinParts = 7;

// Partition bounds over `rows` region rows: whole, one row each, and empty
// partitions first, between and last.
std::vector<std::vector<std::size_t>> schemes(std::size_t rows) {
  std::vector<std::size_t> each;
  for (std::size_t r = 0; r <= rows; ++r) each.push_back(r);
  return {{0, rows}, each, {0, 0, 2, 2, rows}, {0, 3, 3, rows, rows}};
}

std::string describe(std::vector<std::size_t> const& bounds) {
  std::string text = "[";
  for (std::size_t i = 0; i < bounds.size(); ++i) text += (i ? "," : "") + std::to_string(bounds[i]);
  return text + "]";
}

struct Partitions final {
  Chunks chunks;
  ~Partitions() {
    for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  }
};

std::unique_ptr<Partitions> partitions(Zones& zones, std::vector<std::size_t> const& bounds) {
  auto result = std::make_unique<Partitions>();
  result->chunks.input_id = sb::kZone;
  result->chunks.total_rows = zones.rows;
  append_chunks(result->chunks, bounds, zones.import);
  return result;
}

// How the Point side reaches the join: resident, or streamed forward-only or
// rewindable.
enum class Mode { kResident, kForwardOnly, kRewindable };
constexpr Mode kModes[] = {Mode::kResident, Mode::kForwardOnly, Mode::kRewindable};

bool streams(Mode mode) { return mode != Mode::kResident; }

char const* name(Mode mode) {
  switch (mode) {
    case Mode::kResident: return "resident";
    case Mode::kForwardOnly: return "streamed";
    case Mode::kRewindable: return "rewindable";
  }
  return "?";
}

// The grouped-region program of `s` (with the join's REDUCE term when
// `reduce`) over the zone input whole or in `parts`.
Observed execute(Executor& ex, Fixture& f, Shape const& s, bool reduce, Mode mode,
                 Partitions* parts,
                 std::function<void(stage::StageRuntimeTestHooks&)> const& setup = {}) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = 3;
  if (setup) setup(hooks);
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  b.result(grouped_region(b, s, reduce));
  auto& zones = f.of(s.regions);
  f.t.chunks.rewindable = mode == Mode::kRewindable;
  auto result = ex.run(b, {{sb::kZone, parts != nullptr ? zones.empty : zones.whole},
                           {sb::kTrip, f.t.trip}},
                       streams(mode) ? &f.t.chunks : nullptr,
                       parts != nullptr ? &parts->chunks : nullptr);
  f.t.chunks.rewindable = false;
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(result), hooks};
}

std::string label(Shape const& s, char const* what, Mode mode,
                  std::vector<std::size_t> const& bounds) {
  return std::string{what} + " " + oracle_of(s) + (s.zones_left ? " zones-left" : "") + " " +
         name(mode) + " partitions " + describe(bounds);
}

bool ordered(Shape const& s) { return s.tail != Tail::kNone || s.keys == Keys::kNone; }

std::uint64_t point_frames(Shape const& s, Mode mode) {
  return streams(mode) && s.points != Points::kTopK ? 4 : 1;
}

// The partition scans: once per Point frame (and once more for a LEFT
// join's unmatched rows), every partition pulled per scan.
void expect_scans(Shape const& s, Mode mode, std::vector<std::size_t> const& bounds,
                  stage::StageRuntimeTestHooks const& h) {
  auto const partitions = static_cast<std::uint64_t>(bounds.size() - 1);
  auto const scans = point_frames(s, mode) + (s.join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT ? 1 : 0);
  CHECK(h.region_partition_scans == scans && h.region_partition_pulls == scans * partitions &&
            h.replay_passes == 0,
        "[%s] scans %llu pulls %llu", label(s, "scans", mode, bounds).c_str(),
        static_cast<unsigned long long>(h.region_partition_scans),
        static_cast<unsigned long long>(h.region_partition_pulls));
  ++g_checks;
}

// A LEFT join preserving the partitioned zones keeps at most one
// partition's match state on the device: each one with rows moves to host
// memory after its runs, once per Point frame.
void expect_one_partition_of_matches(Shape const& s, Mode mode,
                                     std::vector<std::size_t> const& bounds,
                                     stage::StageRuntimeTestHooks const& h) {
  if (s.join_kind != CUGEO_GEOMETRY_CUDF_JOIN_LEFT) return;
  std::uint64_t with_rows = 0;
  for (std::size_t i = 1; i < bounds.size(); ++i) with_rows += bounds[i] > bounds[i - 1] ? 1 : 0;
  CHECK(h.partition_matches_peak <= 1 && h.partition_match_spills >= with_rows,
        "[%s] %llu partitions' match states on the device at once, %llu spills for %llu partitions",
        label(s, "match states", mode, bounds).c_str(),
        static_cast<unsigned long long>(h.partition_matches_peak),
        static_cast<unsigned long long>(h.partition_match_spills),
        static_cast<unsigned long long>(with_rows));
  ++g_checks;
}

// The region reduction over partitions == resident == oracle for every
// scheme and Point mode, with the setup's injections; without them, every
// partition with a region row reduces each Point frame.
void expect_partitioned(Executor& ex, Fixture& f, Shape const& s,
                        std::function<void(stage::StageRuntimeTestHooks&)> const& setup = {}) {
  auto const& oracle = find_case(oracle_of(s));
  for (auto const mode : kModes) {
    auto const resident = execute(ex, f, s, true, mode, nullptr, setup);
    for (auto const& bounds : schemes(f.of(s.regions).rows)) {
      auto parts = partitions(f.of(s.regions), bounds);
      auto const partitioned = execute(ex, f, s, true, mode, parts.get(), setup);
      compare_or_status(label(s, "partitioned", mode, bounds), partitioned.run, oracle);
      expect_same(label(s, "partitioned == resident", mode, bounds), partitioned.run,
                  resident.run, ordered(s));
      expect_scans(s, mode, bounds, partitioned.hooks);
      expect_one_partition_of_matches(s, mode, bounds, partitioned.hooks);
      if (setup || s.points == Points::kEmpty) continue;
      CHECK(partitioned.hooks.region_reduction_runs != 0,
            "[%s] no reduced run", label(s, "reduced", mode, bounds).c_str());
      ++g_checks;
    }
  }
}

// A guarded consumer of the grouped region (a CONSTANT_JOIN whose constant
// side sums its counts) over the zone in partitions, INNER and Q10's LEFT:
// reduced, every run declined, without the REDUCE term, and with the index
// declined.
void deferred(Executor& ex, Fixture& f, bool left) {
  Shape shape;
  if (left) {
    shape.oracle = "gra_q10";
    shape.zones_left = true;
    shape.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
    shape.keys = Keys::kIdName;
    shape.tail = Tail::kById;
  }
  auto const& captured = find_case(oracle_of(shape));
  std::int64_t sum = 0;
  for (std::size_t r = 0; r < captured.rows; ++r) {
    sum += std::stoll(captured.cells[r * std::strlen(captured.types) + (left ? 2 : 1)]);
  }
  auto const expected = std::to_string(sum);
  for (auto const mode : kModes) {
    for (int strategy = 0; strategy < 4; ++strategy) {
      for (bool const cache : {false, true}) {
        for (bool const demanded : {false, true}) {
          auto parts = partitions(f.zone, schemes(f.zone.rows)[1]);
          StageProgramBuilder b;
          auto const rows = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}));
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
          auto guard = b.aggregate(rows, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                   {{980, "n", sb::int64(false)}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          auto const n = b.field_in(guard, 980), zero = b.literal(sb::int64(false), true, 0);
          guard = b.filter(guard, sb::compare(b, "core:less_than", "int64",
              demanded ? std::vector{zero, n} : std::vector{n, zero}));
          auto body = grouped_region(b, shape, strategy != 2);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
          body = b.aggregate(body, {}, {{AggKind::SUM, b.field_in(body, kGraRows), sb::decimal(38, 0, true)}},
                             {{981, "pair_sum", sb::decimal(38, 0, true)}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
          body = b.scalarize(body, {982, "r", sb::decimal(38, 0, true)});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          b.result(b.constant_join(guard, body));
          stage::StageRuntimeTestHooks hooks;
          hooks.spatial_join_page_capacity = 3;
          hooks.region_partition_cache_off = !cache;
          if (strategy == 1) {
            hooks.region_reduction_run_decline_first = 1;
            hooks.region_reduction_run_decline_count = 1 << 20;
          }
          hooks.region_reduction_index_capacity = strategy == 3;
          f.t.chunks.rewindable = mode == Mode::kRewindable;
          f.t.chunks.rewinds = 0;
          stage::set_stage_runtime_test_hooks(&hooks);
          auto const run = ex.run(b, {{sb::kZone, f.zone.empty}, {sb::kTrip, f.t.trip}},
                                  streams(mode) ? &f.t.chunks : nullptr, &parts->chunks);
          stage::set_stage_runtime_test_hooks(nullptr);
          expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, run, "deferred partitions");
          auto const& result = *run.result;
          CHECK(result.names == std::vector<std::string>({"n", "r"}), "deferred partitions schema names");
          CHECK(result.columns.size() == 2 && result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
                    !result.columns[0].nullable && result.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL &&
                    result.columns[1].nullable && result.columns[1].precision == 38 && result.columns[1].scale == 0,
                "deferred partitions complete schema");
          CHECK(result.rows == (demanded ? 1u : 0u), "deferred partitions complete rows");
          if (demanded) {
            CHECK(result.columns[0].valid(0) && result.columns[0].integer(0) ==
                      static_cast<std::int64_t>(oracle::kTripRows) && result.columns[1].valid(0) &&
                      native_cell(result.columns[1], 0, 'n') == oracle_cell(expected.c_str(), 'n'),
                  "deferred partitions sum every captured count with its multiplicity");
            if (f.t.chunks.rewindable) CHECK(f.t.chunks.rewinds != 0, "materialization.md: deferred partition pass");
          }
          std::cerr << "deferred-partitions left=" << left << " mode=" << name(mode)
                    << " strategy=" << strategy << " cache=" << cache << " demanded=" << demanded
                    << " passes=" << hooks.replay_passes << " rewinds=" << f.t.chunks.rewinds
                    << " scans=" << hooks.region_partition_scans << " restores=" << hooks.region_partition_restores
                    << " reduced=" << hooks.region_reduction_runs
                    << " declined=" << hooks.region_reduction_declines << '\n';
          ++g_checks;
        }
      }
    }
  }
  f.t.chunks.rewindable = false;
}

// The INNER shapes: predicate orientations in both input orders, then a
// NULL region row.
std::vector<Shape> inner_shapes() {
  std::vector<Shape> shapes;
  for (auto const& form : {kForms[0], kForms[1], kForms[3], kForms[6], kForms[7]}) {
    for (auto const zones_left : {false, true}) {
      Shape s;
      s.form = form;
      s.zones_left = zones_left;
      shapes.push_back(s);
    }
  }
  Shape inner_null;
  inner_null.oracle = "gra_null_region";
  inner_null.regions = Regions::kZoneN;
  inner_null.keys = Keys::kIdName;
  shapes.push_back(inner_null);
  return shapes;
}

// Part `part` of `parts` of `shapes`, in order.
std::vector<Shape> part_of(std::vector<Shape> const& shapes, std::size_t part, std::size_t parts) {
  auto const begin = shapes.size() * part / parts, end = shapes.size() * (part + 1) / parts;
  return {shapes.begin() + static_cast<std::ptrdiff_t>(begin),
          shapes.begin() + static_cast<std::ptrdiff_t>(end)};
}

void inner(Executor& ex, Fixture& f, std::size_t part, std::size_t parts) {
  for (auto const& s : part_of(inner_shapes(), part, parts)) expect_partitioned(ex, f, s);
}

// Q10: unmatched zones in several partitions, a sparse and an empty Point
// side, a NULL region row; keyless.
void region_preserving_left(Executor& ex, Fixture& f) {
  struct Case final {
    char const* oracle;
    Points points;
    Regions regions;
  };
  for (auto const& c : {Case{"gra_q10", Points::kAll, Regions::kZone},
                        Case{"gra_q10_sparse", Points::kSparse, Regions::kZone},
                        Case{"gra_q10_empty", Points::kEmpty, Regions::kZone},
                        Case{"gra_q10_null_region", Points::kAll, Regions::kZoneN}}) {
    Shape s;
    s.oracle = c.oracle;
    s.zones_left = true;
    s.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
    s.points = c.points;
    s.regions = c.regions;
    s.keys = Keys::kIdName;
    s.tail = Tail::kById;
    expect_partitioned(ex, f, s);
  }
  Shape keyless;
  keyless.oracle = "gra_keyless_left";
  keyless.zones_left = true;
  keyless.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  keyless.keys = Keys::kNone;
  expect_partitioned(ex, f, keyless);
}

// SQL keys repeated across partitions ('dup' names; zone_k's two (3, 'dup')
// rows) or NULL (zone_k) fold into one group, INNER and LEFT.
void keys(Executor& ex, Fixture& f) {
  for (auto const left : {false, true}) {
    Shape names;
    names.oracle = left ? "gra_dup_names_left" : "gra_dup_names";
    names.keys = Keys::kName;
    names.zones_left = left;
    names.join_kind = left ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER;
    expect_partitioned(ex, f, names);
    Shape keyed = names;
    keyed.oracle = left ? "gra_keyed_left" : "gra_keyed";
    keyed.keys = Keys::kIdName;
    keyed.regions = Regions::kZoneK;
    expect_partitioned(ex, f, keyed);
  }
}

// Q6 (a FILTER over the partitioned READ: a selected region index per
// partition, some partitions filtered empty) and Q4 (a resident TOP_K Point
// frame read against every partition once).
void canonical_shapes(Executor& ex, Fixture& f) {
  Shape q6;
  q6.oracle = "gra_q6";
  q6.regions = Regions::kPrefilter;
  q6.keys = Keys::kIdName;
  expect_partitioned(ex, f, q6);
  Shape q4;
  q4.oracle = "gra_q4";
  q4.zones_left = true;
  q4.points = Points::kTopK;
  q4.keys = Keys::kIdName;
  q4.aggregates = Aggregates::kCount;
  q4.tail = Tail::kByCountDesc;
  expect_partitioned(ex, f, q4);
}

// DEFAULT per partition: every run declined, and the region index
// declined, INNER and LEFT (Q10); then one run declined alone, the other
// runs reduced, the LEFT marks of both combined.
void declines(Executor& ex, Fixture& f, bool left) {
  Shape q10;
  q10.oracle = "gra_q10";
  q10.zones_left = true;
  q10.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  q10.keys = Keys::kIdName;
  q10.tail = Tail::kById;
  Shape names;
  names.oracle = "gra_dup_names";
  names.keys = Keys::kName;
  auto const& shape = left ? q10 : names;
  expect_partitioned(ex, f, shape, [](auto& hooks) {
    hooks.region_reduction_run_decline_first = 1;
    hooks.region_reduction_run_decline_count = 1 << 20;
  });
  expect_partitioned(ex, f, shape,
                     [](auto& hooks) { hooks.region_reduction_index_capacity = true; });
  for (auto const mode : kModes) {
    auto const bounds = schemes(f.zone.rows)[1];
    auto parts = partitions(f.zone, bounds);
    auto const run = execute(ex, f, shape, true, mode, parts.get(), [](auto& hooks) {
      hooks.region_reduction_run_decline_first = 2;
      hooks.region_reduction_run_decline_count = 1;
    });
    auto const what = label(shape, "one run declined", mode, bounds);
    compare_or_status(what, run.run, find_case(oracle_of(shape)));
    CHECK(run.hooks.region_reduction_declines == 1 && run.hooks.region_reduction_runs > 0,
          "[%s] reduced %llu declined %llu", what.c_str(),
          static_cast<unsigned long long>(run.hooks.region_reduction_runs),
          static_cast<unsigned long long>(run.hooks.region_reduction_declines));
    ++g_checks;
  }
}

// The DEFAULT twin over partitions: its INNER SPATIAL_JOIN probes
// every partition of the zone with each Point frame (one scan per frame,
// every partition pulled per scan, in every mode), so it returns the oracle
// and its resident run.
void expect_join_partitioned(Executor& ex, Fixture& f, Shape const& s) {
  auto const& oracle = find_case(oracle_of(s));
  for (auto const mode : kModes) {
    auto const resident = execute(ex, f, s, false, mode, nullptr);
    compare_or_status(label(s, "join resident", mode, {}), resident.run, oracle);
    for (auto const& bounds : schemes(f.of(s.regions).rows)) {
      auto parts = partitions(f.of(s.regions), bounds);
      auto const partitioned = execute(ex, f, s, false, mode, parts.get());
      auto const what = label(s, "join partitioned", mode, bounds);
      compare_or_status(what, partitioned.run, oracle);
      expect_same(what + " == resident", partitioned.run, resident.run, ordered(s));
      auto const& h = partitioned.hooks;
      auto const scans = point_frames(s, mode);
      auto const pulls = scans * static_cast<std::uint64_t>(bounds.size() - 1);
      CHECK(h.region_partition_scans == scans && h.region_partition_pulls == pulls &&
                h.replay_passes == 0,
            "[%s] scans %llu pulls %llu replay passes %llu", what.c_str(),
            static_cast<unsigned long long>(h.region_partition_scans),
            static_cast<unsigned long long>(h.region_partition_pulls),
            static_cast<unsigned long long>(h.replay_passes));
      ++g_checks;
    }
  }
}

// Every INNER shape's DEFAULT twin: predicate orientations, both
// input orders, a NULL region row, repeated and NULL keys, Q6's FILTER over
// the partitioned READ and Q4's resident TOP_K Point frame.
void spatial_join(Executor& ex, Fixture& f, std::size_t part, std::size_t parts) {
  auto shapes = inner_shapes();
  Shape keyed;
  keyed.oracle = "gra_keyed";
  keyed.keys = Keys::kIdName;
  keyed.regions = Regions::kZoneK;
  shapes.push_back(keyed);
  Shape q6;
  q6.oracle = "gra_q6";
  q6.regions = Regions::kPrefilter;
  q6.keys = Keys::kIdName;
  shapes.push_back(q6);
  Shape q4;
  q4.oracle = "gra_q4";
  q4.zones_left = true;
  q4.points = Points::kTopK;
  q4.keys = Keys::kIdName;
  q4.aggregates = Aggregates::kCount;
  q4.tail = Tail::kByCountDesc;
  shapes.push_back(q4);
  for (auto const& s : part_of(shapes, part, parts)) expect_join_partitioned(ex, f, s);
}

// A partitioned input read outside the region side of an INNER join, and
// producers breaking the contract.
void refusals(Executor& ex, Fixture& f) {
  auto const bounds = std::vector<std::size_t>{0, 2, f.zone.rows};
  Shape s;
  {
    // The Point side in partitions: admitted (the families are observed),
    // then refused once the first run observes them, with the reason that
    // lets the caller replan the join from observed families.
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    b.result(grouped_region(b, s, false));
    auto const run =
        ex.run(b, {{sb::kZone, f.zone.whole}, {sb::kTrip, f.trip_empty}}, nullptr, &f.t.chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    f.t.chunks.rewindable = false;
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE &&
              run.reason == CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL &&
              run.message.find("a partitioned join side is the region side of a Point x "
                               "region join, not its Point side") != std::string::npos,
          "partitioned Point side: %d reason %d %s", run.status, static_cast<int>(run.reason),
          run.message.c_str());
    ++g_checks;
  }
  // A region x region join with either zone Read in partitions, and a LEFT
  // ST_DWithin join (trip preserved, either operand order) with zone in
  // partitions: admitted, then refused once the first run observes the
  // families, with the reason that lets the caller replan the join from
  // observed families.
  auto const expect_observed_refusal = [](Run const& run, char const* what, char const* rule) {
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE &&
              run.reason == CUGEO_GEOMETRY_CUDF_REASON_OBSERVED_FAMILY_REFUSAL &&
              run.message.find(rule) != std::string::npos,
          "%s: %d reason %d %s", what, run.status, static_cast<int>(run.reason),
          run.message.c_str());
    ++g_checks;
  };
  for (int const partitioned : {0, 1}) {
    auto const region_pair = [](StageProgramBuilder& b) {
      constexpr std::uint32_t kRightId = 980;
      constexpr std::uint32_t kRightBoundary = 981;
      auto const left = region_input(b, Regions::kZone);
      auto const right =
          b.read(sb::kZone, sb::kZoneRows,
                 {{kRightId, "zone_id", sb::int64(false), zone::kZoneId},
                  {kRightBoundary, "boundary_wkb", sb::binary(false), zone::kBoundaryWkb}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const right_boundary =
          sb::geom_from_wkb(b, b.field_in(right, kRightBoundary), sb::kRegionFamilies);
      auto const joined =
          b.join(left, right,
                 sb::spatial_predicate(b, "spatial:intersects", boundary_of(b, left),
                                       right_boundary));
      b.result(keyless_count(b, joined));
    };
    StageProgramBuilder reads;
    region_pair(reads);
    auto const zone_reads = reads_of(reads.finish(), sb::kZone);
    CHECK(zone_reads.size() == 2, "two zone Reads");
    auto parts = partitions(f.zone, bounds);
    StageProgramBuilder b;
    region_pair(b);
    // The partitioned ordinal is the last input of the partitioned id.
    auto const run = ex.run(
        b,
        {{sb::kZone, f.zone.whole, zone_reads[static_cast<std::size_t>(1 - partitioned)]},
         {sb::kZone, f.zone.empty, zone_reads[static_cast<std::size_t>(partitioned)]}},
        nullptr, &parts->chunks);
    expect_observed_refusal(run, partitioned == 0 ? "partitioned left region x region side"
                                                  : "partitioned right region x region side",
                            "a partitioned join side is the grid of a Point x Point ST_DWithin "
                            "join or the region side of a Point x region join only");
  }
  for (auto const& form : {kForms[6], kForms[7]}) {
    Shape left;
    left.form = form;
    left.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
    left.keys = Keys::kNone;
    for (auto const mode : {Mode::kResident, Mode::kForwardOnly}) {
      auto parts = partitions(f.zone, bounds);
      auto const run = execute(ex, f, left, false, mode, parts.get());
      expect_observed_refusal(run.run,
                              (std::string{"LEFT "} + form.oracle + " " + name(mode)).c_str(),
                              "a partitioned side of a LEFT, SEMI or ANTI join is the grid of a "
                              "Point x Point ST_DWithin join only");
    }
  }
  {
    // The descriptor table of a partitioned input holds rows.
    auto parts = partitions(f.zone, bounds);
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    b.result(grouped_region(b, s, true));
    auto const run =
        ex.run(b, {{sb::kZone, f.zone.whole}, {sb::kTrip, f.t.trip}}, nullptr, &parts->chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "non-empty partitioned descriptor table: %d %s",
          run.status, run.message.c_str());
    ++g_checks;
  }
  {
    // A rewind that changes the partition boundaries (forward-only streamed
    // Points scan the partitions once per chunk).
    auto parts = partitions(f.zone, bounds);
    auto other = partitions(f.zone, {0, 1, f.zone.rows});
    parts->chunks.replay_tables = other->chunks.tables;
    parts->chunks.replay_firsts = other->chunks.firsts;
    auto const run = execute(ex, f, s, true, Mode::kForwardOnly, parts.get());
    // Swap back so each table is released once.
    if (parts->chunks.tables == other->chunks.tables) {
      std::swap(parts->chunks.tables, parts->chunks.replay_tables);
    }
    parts->chunks.replay_tables.clear();
    CHECK(run.run.status == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "rewound partition boundaries: %d %s",
          run.run.status, run.run.message.c_str());
    ++g_checks;
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Fixture f;
  f.t.trip = import_trip(context, 0, oracle::kTripRows);
  f.trip_empty = import_trip(context, 0, 0);
  std::vector<std::size_t> const bounds{0, 17, 17, 30, oracle::kTripRows};
  f.t.chunks.input_id = sb::kTrip;
  f.t.chunks.total_rows = oracle::kTripRows;
  append_chunks(f.t.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  f.zone.rows = oracle::kZoneRows;
  f.zone.import = [&](std::size_t begin, std::size_t end) {
    return import_zone_rows(context, begin, end);
  };
  f.zone_n.rows = oracle::kZoneNullRows;
  f.zone_n.import = [&](std::size_t begin, std::size_t end) {
    std::vector<std::optional<std::int64_t>> ids(oracle::kZoneNullId + begin,
                                                 oracle::kZoneNullId + end);
    return import_zones(context, end - begin, ids, slice(oracle::kZoneNullName, begin, end),
                        slice(oracle::kZoneNullBoundaryWkb, begin, end), false);
  };
  f.zone_k.rows = oracle::kZoneKeyedRows;
  f.zone_k.import = [&](std::size_t begin, std::size_t end) {
    return import_zones(context, end - begin, slice(oracle::kZoneKeyedId, begin, end),
                        slice(oracle::kZoneKeyedName, begin, end),
                        slice(oracle::kZoneKeyedBoundaryWkb, begin, end), true);
  };
  for (auto* zones : {&f.zone, &f.zone_n, &f.zone_k}) {
    zones->whole = zones->import(0, zones->rows);
    zones->empty = zones->import(0, 0);
  }
  {
    Executor executor{context};
    sections("deferred_inner", [&] { deferred(executor, f, false); });
    sections("deferred_left", [&] { deferred(executor, f, true); });
    for (std::size_t part = 0; part < kInnerParts; ++part) {
      sections(("inner_" + std::to_string(part)).c_str(),
               [&] { inner(executor, f, part, kInnerParts); });
    }
    sections("region_preserving_left", [&] { region_preserving_left(executor, f); });
    sections("keys", [&] { keys(executor, f); });
    sections("canonical_shapes", [&] { canonical_shapes(executor, f); });
    sections("declines_left", [&] { declines(executor, f, true); });
    sections("declines_inner", [&] { declines(executor, f, false); });
    for (std::size_t part = 0; part < kSpatialJoinParts; ++part) {
      sections(("spatial_join_" + std::to_string(part)).c_str(),
               [&] { spatial_join(executor, f, part, kSpatialJoinParts); });
    }
    sections("refusals", [&] { refusals(executor, f); });
  }
  sections.finish();
  for (auto* chunk : f.t.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* zones : {&f.zone, &f.zone_n, &f.zone_k}) {
    cugeo_geometry_cudf_table_release(zones->empty);
    cugeo_geometry_cudf_table_release(zones->whole);
  }
  cugeo_geometry_cudf_table_release(f.trip_empty);
  cugeo_geometry_cudf_table_release(f.t.trip);
  std::printf("SPATIAL_JOIN region reduction over partitions (PostgreSQL oracle + resident "
              "twin): %d checks PASS\n",
              g_checks);
  return 0;
}
