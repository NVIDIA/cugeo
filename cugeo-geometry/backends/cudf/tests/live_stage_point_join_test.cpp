// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_pair_support.hpp"
#include "live_stage_sections.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "support/join_profile.hpp"

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
using namespace pair_tables;

constexpr std::uint32_t kOutA = 1460;
constexpr std::uint32_t kOutB = 1461;
constexpr std::uint32_t kOutDistance = 1462;
// The b side names the same source columns under its own field ids.
constexpr std::uint32_t kOtherId = 1470;
constexpr std::uint32_t kOtherPickup = 1472;
constexpr std::uint32_t kOtherDropoff = 1473;

// pp_trip's rows again under another input id, so the two sides are
// different inputs.
constexpr char const* kSecond = "pp_trip_b";
constexpr char const* kSecondDomain = "pp_trip_b_rows";

cugeo_geometry_cudf_table* import_second(Context const& context, std::size_t begin, std::size_t end) {
  auto const& t = kPpTrip;
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(kTripId, "id", sb::int64(false), {t.id + begin, t.id + end});
  table.fixed<std::int64_t>(kTripDist, "dist", sb::decimal(15, 5, true),
                            {t.dist + begin, t.dist + end});
  table.geometry(kTripPickup, "pickup", true,
                 decode_wkb(context, {t.pickup + begin, t.pickup + end}, CUGEO_GEOMETRY_CUDA_POINT));
  table.geometry(kTripDropoff, "dropoff", true,
                 decode_wkb(context, {t.dropoff + begin, t.dropoff + end}, CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(kSecond, kSecondDomain);
}

struct Shape final {
  char const* oracle{};
  double radius{};
  bool null_radius{};
  bool swapped{};        // ST_DWithin(b.<col>, a.pickup, r)
  bool pickup_pickup{};  // b.pickup instead of b.dropoff
  bool residual_lt{};    // a.id < b.id AND ...
  std::vector<std::int64_t> a_ids{};  // WHERE a.id IN (...)
  std::int64_t a_below{};           // WHERE a.id < a_below (0: none)
  bool left{};
  bool distance{};  // ST_Distance(a.pickup, b.dropoff) over the pairs
  std::int64_t b_below{};  // WHERE b.id < b_below (0: none)
  // What consumes the pairs: PROJECT (a_id, b_id[, d]) into the result, or
  // a breaker over them (Tail).
  enum class Tail : std::uint8_t {
    kProject,
    kLimit,         // PROJECT then LIMIT k
    kTopK,          // PROJECT then ORDER BY a_id, b_id LIMIT k
    kCount,         // COUNT(*)
    kGroupB,        // GROUP BY b.id COUNT(*)
    kTopKGeometry,  // ORDER BY a.id, b.id LIMIT k over the pairs, then
                    // PROJECT (a_id, b_id, ST_Distance(a.pickup, b.dropoff))
  } tail{};
  std::uint64_t k{};
};

std::uint64_t int64_literal(StageProgramBuilder& b, std::int64_t value) {
  return b.literal(sb::int64(false), true, sb::signed_bits(value));
}
std::uint64_t point(StageProgramBuilder& b, std::uint64_t relation, std::uint32_t field) {
  return sb::geom_from_wkb(b, b.field_in(relation, field), sb::kPointFamily);
}

void program(StageProgramBuilder& b, Shape const& s, bool self) {
  auto a = trip_read(b, kPpTrip);
  if (!s.a_ids.empty() || s.a_below != 0) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> args{b.field_in(a, kTripId)};
    if (s.a_ids.empty()) {
      args.push_back(int64_literal(b, s.a_below));
    } else {
      for (auto const id : s.a_ids) args.push_back(int64_literal(b, id));
    }
    a = b.filter(a, sb::compare(b, s.a_ids.empty() ? "core:less_than" : "core:in_list", "int64",
                                args));
  }
  auto other = b.read(self ? kPpTrip.input : kSecond, self ? kPpTrip.domain : kSecondDomain,
                      {{kOtherId, "id", sb::int64(false), kTripId},
                       {kOtherPickup, "pickup", sb::binary(true), kTripPickup},
                       {kOtherDropoff, "dropoff", sb::binary(true), kTripDropoff}});
  if (s.b_below != 0) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    other = b.filter(other, sb::compare(b, "core:less_than", "int64",
                                        {b.field_in(other, kOtherId), int64_literal(b, s.b_below)}));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const radius = s.null_radius ? b.literal(sb::float64(true), false, 0)
                                    : b.literal(sb::float64(false), true, sb::float_bits(s.radius));
  auto const p = point(b, a, kTripPickup);
  auto const q = point(b, other, s.pickup_pickup ? kOtherPickup : kOtherDropoff);
  auto on = s.swapped ? sb::dwithin(b, q, p, radius) : sb::dwithin(b, p, q, radius);
  if (s.residual_lt) {
    on = sb::and_(b,
                  sb::compare(b, "core:less_than", "int64",
                              {b.field_in(a, kTripId), b.field_in(other, kOtherId)}),
                  on);
  }
  auto joined = b.join(a, other, on, s.left ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  using Tail = Shape::Tail;
  if (s.tail == Tail::kCount || s.tail == Tail::kGroupB) {
    auto const grouped = s.tail == Tail::kGroupB;
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, grouped ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    std::vector<std::uint64_t> keys;
    std::vector<sb::FieldSpec> outputs;
    if (grouped) {
      keys.push_back(b.field_in(joined, kOtherId));
      outputs.push_back({kOutB, "b_id", sb::int64(s.left)});
    }
    outputs.push_back({kOutA, "n", sb::int64(false)});
    b.result(b.aggregate(joined, keys, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}}, outputs));
    return;
  }
  if (s.tail == Tail::kTopKGeometry) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    joined = b.top_k(joined, {{b.field_in(joined, kTripId)}, {b.field_in(joined, kOtherId)}},
                     s.k);
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> values{b.field_in(joined, kTripId), b.field_in(joined, kOtherId)};
  std::vector<sb::FieldSpec> outputs{{kOutA, "a_id", sb::int64(false)},
                                  {kOutB, "b_id", sb::int64(s.left)}};
  if (s.distance) {
    auto const d = sb::distance(b, point(b, joined, kTripPickup), point(b, joined, kOtherDropoff));
    values.push_back(d);
    outputs.push_back({kOutDistance, "d", b.occurrence_type(d)});
  }
  auto const projected = b.project(joined, values, outputs);
  if (s.tail == Tail::kLimit) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(projected, s.k));
    return;
  }
  if (s.tail == Tail::kTopK) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(projected,
                     {{b.field_in(projected, kOutA)}, {b.field_in(projected, kOutB), false, true}},
                     s.k));
    return;
  }
  b.result(projected);
}


struct Tables final {
  Chunked first;      // pp_trip at [0,9) [9,9) [9,20) [20,27)
  Chunked first_one;  // pp_trip one row per chunk
  Chunked second;     // pp_trip as pp_trip_b at the same bounds
  Chunked second_one;
  // Partitions: [0,5) [5,5) [5,13) [13,27) of each input, one row each of
  // pp_trip_b, and each input's 0-row table (a partitioned input's binding).
  Chunked first_parts;
  Chunked second_parts;
  Chunked second_parts_one;
  cugeo_geometry_cudf_table* first_empty{};
  cugeo_geometry_cudf_table* second_empty{};
  Tables() = default;
  ~Tables() {
    if (first_empty != nullptr) cugeo_geometry_cudf_table_release(first_empty);
    if (second_empty != nullptr) cugeo_geometry_cudf_table_release(second_empty);
  }
  Tables(Tables const&) = delete;
  Tables& operator=(Tables const&) = delete;
};

enum class Mode : std::uint8_t {
  kSelf,
  kResident,
  kStreamA,
  kStreamA1,
  kStreamB,
  kStreamB1,
  kPartB,          // b partitioned, a resident
  kPartB1,         // b partitioned one row each, a resident
  kPartBStreamA,   // b partitioned, a streamed
  kPartBStreamA1,  // b partitioned, a streamed one row per chunk
  kPartA,          // a partitioned, b resident
  kPartAStreamB,   // a partitioned, b streamed
};

char const* mode_name(Mode mode) {
  switch (mode) {
    case Mode::kSelf: return "self";
    case Mode::kResident: return "resident";
    case Mode::kStreamA: return "stream a";
    case Mode::kStreamA1: return "stream a by row";
    case Mode::kStreamB: return "stream b";
    case Mode::kStreamB1: return "stream b by row";
    case Mode::kPartB: return "partition b";
    case Mode::kPartB1: return "partition b by row";
    case Mode::kPartBStreamA: return "partition b stream a";
    case Mode::kPartBStreamA1: return "partition b stream a by row";
    case Mode::kPartA: return "partition a";
    case Mode::kPartAStreamB: return "partition a stream b";
  }
  return "?";
}

bool partitions_a(Mode mode) { return mode == Mode::kPartA || mode == Mode::kPartAStreamB; }
bool partitions_b(Mode mode) {
  return mode == Mode::kPartB || mode == Mode::kPartB1 || mode == Mode::kPartBStreamA ||
         mode == Mode::kPartBStreamA1;
}

void check_case(Executor& ex, Tables& t, Shape const& s, std::vector<Mode> const& modes,
                std::vector<std::uint64_t> const& pages) {
  auto const& expected = find_case(s.oracle);
  for (auto const mode : modes) {
    for (auto const page : pages) {
      stage::StageRuntimeTestHooks hooks;
      hooks.spatial_join_page_capacity = page;
      stage::set_stage_runtime_test_hooks(&hooks);
      StageProgramBuilder b;
      program(b, s, mode == Mode::kSelf);
      auto& second = t.second;
      auto const part_a = partitions_a(mode);
      auto const part_b = partitions_b(mode);
      std::vector<Input> inputs{{kPpTrip.input, part_a ? t.first_empty : t.first.whole}};
      if (mode != Mode::kSelf) inputs.push_back({kSecond, part_b ? t.second_empty : second.whole});
      Chunks* chunks = mode == Mode::kStreamA || mode == Mode::kPartBStreamA ? &t.first.chunks
                       : mode == Mode::kStreamA1 || mode == Mode::kPartBStreamA1
                           ? &t.first_one.chunks
                       : mode == Mode::kStreamB || mode == Mode::kPartAStreamB ? &second.chunks
                       : mode == Mode::kStreamB1 ? &t.second_one.chunks
                                                 : nullptr;
      Chunks* parts = part_a                   ? &t.first_parts.chunks
                      : mode == Mode::kPartB1  ? &t.second_parts_one.chunks
                      : part_b                 ? &t.second_parts.chunks
                                               : nullptr;
      auto const run = join_profile::run([&] { return ex.run(b, inputs, chunks, parts); });
      if (chunks != nullptr) chunks->next = 1;
      if (parts != nullptr) parts->next = 1;
      stage::set_stage_runtime_test_hooks(nullptr);
      auto const label =
          std::string(s.oracle) + " " + mode_name(mode) + " page " + std::to_string(page);
      compare_or_status(label, run, expected);
      join_profile::last.check(run.status);
      if (run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && !s.left && !s.residual_lt) {
        CHECK(join_profile::last.sums.matches == expected.rows,
              "[%s] exact matches differ from PostGIS rows", label.c_str());
      }
      ++g_checks;
      if (parts == nullptr) {
        // One grid per execution, shared by every run; the joins that pair
        // rows ran the grid cursor.
        CHECK(hooks.spatial_join_index_preparations <= 1, "[%s] %llu grid preparations",
              label.c_str(),
              static_cast<unsigned long long>(hooks.spatial_join_index_preparations));
        if (run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && !s.left && expected.rows != 0) {
          CHECK(hooks.spatial_join_index_preparations == 1 && hooks.spatial_join_cursor_runs >= 1,
                "[%s] the join did not run the Point grid", label.c_str());
        }
      } else if (run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        // Each run scans every partition and grids each nonempty one (at
        // most one grid per partition of a scan).
        auto const partitions = static_cast<std::uint64_t>(parts->tables.size());
        CHECK(hooks.region_partition_scans >= 1 &&
                  hooks.region_partition_pulls == hooks.region_partition_scans * partitions &&
                  hooks.spatial_join_index_preparations <= hooks.region_partition_pulls,
              "[%s] %llu scans, %llu pulls, %llu grid preparations", label.c_str(),
              static_cast<unsigned long long>(hooks.region_partition_scans),
              static_cast<unsigned long long>(hooks.region_partition_pulls),
              static_cast<unsigned long long>(hooks.spatial_join_index_preparations));
        if (!s.left && expected.rows != 0) {
          CHECK(hooks.spatial_join_index_preparations >= 2,
                "[%s] the join did not grid the partitions", label.c_str());
        }
      }
      if (page != 0 && run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
        CHECK(hooks.spatial_join_max_page_pairs <= page, "[%s] page of %llu pairs",
              label.c_str(), static_cast<unsigned long long>(hooks.spatial_join_max_page_pairs));
      }
    }
  }
}

// One execution of `s` under `mode` at join pages of `page` pairs; `parts`
// overrides the partitions of the mode's partitioned side.
Run execute(Executor& ex, Tables& t, Shape const& s, Mode mode, std::uint64_t page,
            stage::StageRuntimeTestHooks& hooks, Chunks* parts = nullptr) {
  hooks.spatial_join_page_capacity = page;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  program(b, s, mode == Mode::kSelf);
  auto const part_a = partitions_a(mode);
  auto const part_b = partitions_b(mode);
  std::vector<Input> inputs{{kPpTrip.input, part_a ? t.first_empty : t.first.whole}};
  if (mode != Mode::kSelf) inputs.push_back({kSecond, part_b ? t.second_empty : t.second.whole});
  Chunks* chunks = mode == Mode::kStreamA || mode == Mode::kPartBStreamA ? &t.first.chunks
                   : mode == Mode::kStreamA1 || mode == Mode::kPartBStreamA1
                       ? &t.first_one.chunks
                   : mode == Mode::kStreamB || mode == Mode::kPartAStreamB ? &t.second.chunks
                   : mode == Mode::kStreamB1 ? &t.second_one.chunks
                                             : nullptr;
  if (parts == nullptr) {
    parts = part_a                  ? &t.first_parts.chunks
            : mode == Mode::kPartB1 ? &t.second_parts_one.chunks
            : part_b                ? &t.second_parts.chunks
                                    : nullptr;
  }
  auto run = join_profile::run([&] { return ex.run(b, inputs, chunks, parts); });
  if (chunks != nullptr) chunks->next = 1;
  if (parts != nullptr) parts->next = 1;
  stage::set_stage_runtime_test_hooks(nullptr);
  return run;
}

// `got` holds min(k, rows of `full`) rows, each a distinct row of `full`
// (a LIMIT without ORDER BY keeps any k of them).
void expect_subset(std::string const& label, Run const& got, Run const& full, std::uint64_t k) {
  ++g_checks;
  CHECK(got.status == CUGEO_GEOMETRY_CUDF_SUCCESS && full.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d: %s",
        label.c_str(), got.status, got.message.c_str());
  auto const& x = *got.result;
  auto const& y = *full.result;
  CHECK(x.rows == std::min<std::uint64_t>(k, y.rows), "[%s] %llu rows of %llu, LIMIT %llu",
        label.c_str(), static_cast<unsigned long long>(x.rows),
        static_cast<unsigned long long>(y.rows), static_cast<unsigned long long>(k));
  std::multiset<std::string> pool;
  for (std::size_t r = 0; r < y.rows; ++r) pool.insert(row_bytes(y, r));
  for (std::size_t r = 0; r < x.rows; ++r) {
    auto const found = pool.find(row_bytes(x, r));
    CHECK(found != pool.end(), "[%s] row %zu is no row of the unlimited result", label.c_str(),
          r);
    pool.erase(found);
  }
}

// Every breaker over the pairs of a partitioned grid side keeps what it
// needs of each partition's rows (key values, row ids, carried geometry)
// before the partition is released, and a LIMIT stops the scan early: the
// result equals the unpartitioned run's (a LIMIT's rows are rows of it).
void check_partitioned_consumers(Executor& ex, Tables& t, Shape const& s,
                                 std::vector<Mode> const& modes) {
  stage::StageRuntimeTestHooks reference_hooks;
  auto const want = execute(ex, t, s, Mode::kResident, 0, reference_hooks);
  auto unlimited = s;
  unlimited.tail = Shape::Tail::kProject;
  auto const full = execute(ex, t, unlimited, Mode::kResident, 0, reference_hooks);
  CHECK(want.status == CUGEO_GEOMETRY_CUDF_SUCCESS && full.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] reference status %d: %s",
        s.oracle, want.status, want.message.c_str());
  auto const ordered = s.tail == Shape::Tail::kTopK || s.tail == Shape::Tail::kTopKGeometry;
  for (auto const mode : modes) {
    for (auto const page : {std::uint64_t{0}, std::uint64_t{3}}) {
      stage::StageRuntimeTestHooks hooks;
      auto const run = execute(ex, t, s, mode, page, hooks);
      auto const label = std::string(s.oracle) + " tail " +
                         std::to_string(static_cast<int>(s.tail)) + " " + mode_name(mode) +
                         " page " + std::to_string(page);
      if (s.tail == Shape::Tail::kLimit) {
        expect_subset(label, run, full, s.k);
      } else {
        expect_same(label, run, want, ordered);
      }
      join_profile::last.check(run.status);
    }
  }
}

// A partitioned grid side whose stream holds no partition (an empty input)
// joins like a resident empty side: no pair, and a LEFT join emits every
// preserved row once, null-extended.
void check_no_partitions(Executor& ex, Tables& t, Shape const& s) {
  Chunks none;
  none.input_id = kSecond;
  none.total_rows = 0;
  for (auto const& [mode, partitioned] :
       {std::pair{Mode::kResident, Mode::kPartB}, std::pair{Mode::kStreamA, Mode::kPartBStreamA},
        std::pair{Mode::kStreamA1, Mode::kPartBStreamA1}}) {
    stage::StageRuntimeTestHooks hooks;
    // The unpartitioned reference reads b as its empty table.
    auto* const whole = t.second.whole;
    t.second.whole = t.second_empty;
    auto const want = execute(ex, t, s, mode, 0, hooks);
    t.second.whole = whole;
    auto const got = execute(ex, t, s, partitioned, 0, hooks, &none);
    auto const label = std::string(s.oracle) + " no partitions tail " +
                       std::to_string(static_cast<int>(s.tail)) + " " + mode_name(partitioned);
    expect_same(label, got, want, false);
    join_profile::last.check(got.status);
    if (want.status == CUGEO_GEOMETRY_CUDF_SUCCESS && s.tail == Shape::Tail::kProject) {
      ++g_checks;
      CHECK(want.result->rows == (s.left ? oracle::kPpTripRows : 0), "[%s] %llu reference rows",
            label.c_str(), static_cast<unsigned long long>(want.result->rows));
    }
  }
}

std::vector<Mode> const kAll{Mode::kSelf,         Mode::kResident,       Mode::kStreamA,
                             Mode::kStreamA1,      Mode::kStreamB,        Mode::kStreamB1,
                             Mode::kPartB,         Mode::kPartB1,         Mode::kPartBStreamA,
                             Mode::kPartBStreamA1, Mode::kPartA,          Mode::kPartAStreamB};
// A LEFT join's preserved side (a) is never partitioned.
std::vector<Mode> const kLeftModes{Mode::kSelf,         Mode::kResident, Mode::kStreamA,
                                   Mode::kStreamA1,     Mode::kPartB,    Mode::kPartB1,
                                   Mode::kPartBStreamA, Mode::kPartBStreamA1};
std::vector<std::uint64_t> const kPages{0, 1, 3, 7};

// The inner and partition cases run in this many sections each, side by
// side (cmake/CugeoGeometryCudfLiveStageTests.cmake).
constexpr std::size_t kInnerParts = 8;
constexpr std::size_t kPartitionParts = 9;

// `part` of kInnerParts: the cases whose index is `part` modulo kInnerParts.
void inner_cases(Executor& ex, Tables& t, std::size_t part) {
  struct Case final {
    Shape shape;
    std::vector<std::uint64_t> pages;
  };
  std::vector<Case> const cases{
      {{.oracle = "pp_pj_one", .radius = 1.0}, kPages},
      {{.oracle = "pp_pj_zero", .radius = 0.0}, kPages},
      {{.oracle = "pp_pj_five", .radius = 5.0}, kPages},
      {{.oracle = "pp_pj_swapped", .radius = 1.0, .swapped = true}, kPages},
      {{.oracle = "pp_pj_self_lt", .radius = 2.0, .pickup_pickup = true, .residual_lt = true},
       kPages},
      {{.oracle = "pp_pj_filtered", .radius = 2.0, .a_below = 50}, kPages},
      {{.oracle = "pp_pj_distance", .radius = 5.0, .distance = true}, {0, 3}},
      {{.oracle = "pp_pj_flt_max_distance", .radius = 3.4028234663852886e38, .distance = true},
       {0, 7}},
  };
  for (auto i = part; i < cases.size(); i += kInnerParts) {
    check_case(ex, t, cases[i].shape, kAll, cases[i].pages);
  }
}

void edge_cases(Executor& ex, Tables& t) {
  check_case(ex, t, {.oracle = "pp_pj_left", .radius = 1.0, .left = true}, kLeftModes, kPages);
  check_case(ex, t, {.oracle = "pp_pj_null", .null_radius = true}, kAll, {0});
  check_case(ex, t, {.oracle = "pp_pj_null_left", .null_radius = true, .left = true},
             kLeftModes, {0, 3});
  check_case(ex, t, {.oracle = "pp_pj_negative", .radius = -1.0}, kAll, {0});
  check_case(ex, t, {.oracle = "pp_pj_negative_nullonly", .radius = -1.0, .a_ids = {31, 3}},
             kAll, {0});
  check_case(ex, t,
             {.oracle = "pp_pj_negative_emptyonly", .radius = -1.0, .a_ids = {27, 1, 31}},
             kAll, {0});
}

// `part` of kPartitionParts: the (tail, k) pairs whose index is `part` modulo
// kPartitionParts; the last part also runs the streams without partitions.
void partition_cases(Executor& ex, Tables& t, std::size_t part) {
  using Tail = Shape::Tail;
  std::size_t pair = 0;
  std::vector<Mode> const inner{Mode::kPartB, Mode::kPartB1, Mode::kPartBStreamA,
                                Mode::kPartBStreamA1, Mode::kPartA, Mode::kPartAStreamB};
  std::vector<Mode> const left{Mode::kPartB, Mode::kPartB1, Mode::kPartBStreamA,
                               Mode::kPartBStreamA1};
  for (auto const tail : {Tail::kLimit, Tail::kTopK, Tail::kCount, Tail::kGroupB,
                          Tail::kTopKGeometry}) {
    for (std::uint64_t const k : {1, 4, 1000}) {
      if (k != 4 && tail != Tail::kLimit && tail != Tail::kTopK) continue;
      if (pair++ % kPartitionParts != part) continue;
      auto const distance = tail == Tail::kTopKGeometry;
      check_partitioned_consumers(
          ex, t, {.oracle = "pp_pj_five", .radius = 5.0, .distance = distance, .tail = tail, .k = k},
          inner);
      check_partitioned_consumers(ex, t,
                                  {.oracle = "left, b filtered", .radius = 1.0, .left = true,
                                   .distance = distance, .b_below = 15, .tail = tail, .k = k},
                                  left);
      check_partitioned_consumers(ex, t,
                                  {.oracle = "swapped, b filtered", .radius = 2.0,
                                   .swapped = true, .distance = distance, .b_below = 15,
                                   .tail = tail, .k = k},
                                  inner);
    }
  }
  if (part + 1 != kPartitionParts) return;
  for (auto const tail : {Tail::kProject, Tail::kCount, Tail::kGroupB}) {
    check_no_partitions(ex, t, {.oracle = "pp_pj_one", .radius = 1.0, .tail = tail});
    check_no_partitions(ex, t, {.oracle = "pp_pj_left", .radius = 1.0, .left = true, .tail = tail});
  }
}

// Two keyless joins whose grid sides read pp_trip_b: `SELECT a.id, b.id, n
// FROM pp_trip a JOIN pp_trip_b b ON ST_DWithin(a.pickup, b.dropoff, 1),
// (SELECT COUNT(*) AS n FROM pp_trip c JOIN pp_trip_b e ON ST_DWithin(
// c.pickup, e.dropoff, r) [WHERE c.id < 50])`, r = 5 (2 when filtered).
// Resident, it is the pp_pj_one pairs, each with pp_pj_five's (or
// pp_pj_filtered's) pair count.
void two_grids_program(StageProgramBuilder& b, bool filtered) {
  auto const join = [&](double radius, bool filter) {
    auto a = trip_read(b, kPpTrip);
    if (filter) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      a = b.filter(a, sb::compare(b, "core:less_than", "int64",
                                  {b.field_in(a, kTripId), int64_literal(b, 50)}));
    }
    auto const other = b.read(kSecond, kSecondDomain,
                              {{kOtherId, "id", sb::int64(false), kTripId},
                               {kOtherPickup, "pickup", sb::binary(true), kTripPickup},
                               {kOtherDropoff, "dropoff", sb::binary(true), kTripDropoff}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const r = b.literal(sb::float64(false), true, sb::float_bits(radius));
    return b.join(a, other,
                  sb::dwithin(b, point(b, a, kTripPickup), point(b, other, kOtherDropoff), r),
                  CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  };
  auto const pairs = join(1.0, false);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const projected = b.project(pairs, {b.field_in(pairs, kTripId), b.field_in(pairs, kOtherId)},
                                   {{kOutA, "a_id", sb::int64(false)},
                                    {kOutB, "b_id", sb::int64(false)}});
  auto const counted = join(filtered ? 2.0 : 5.0, filtered);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  auto const n = b.aggregate(counted, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                             {{kOutDistance, "n", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.constant_join(projected, n));
}

// A partitioned input is the grid side of one join only: the runtime binds
// one partition scan at a time, so pp_trip_b partitioned under both joins
// is refused at admission, before any partition is read. Whole, the program
// runs and matches the oracle.
void shared_grid_cases(Executor& ex, Tables& t) {
  for (auto const filtered : {false, true}) {
    auto const& pairs = find_case("pp_pj_one");
    auto const& counted = find_case(filtered ? "pp_pj_filtered" : "pp_pj_five");
    for (auto const partitioned : {false, true}) {
      stage::StageRuntimeTestHooks hooks;
      stage::set_stage_runtime_test_hooks(&hooks);
      StageProgramBuilder b;
      two_grids_program(b, filtered);
      std::vector<Input> inputs{{kPpTrip.input, t.first.whole},
                                {kSecond, partitioned ? t.second_empty : t.second.whole}};
      auto* parts = partitioned ? &t.second_parts.chunks : nullptr;
      auto const run = ex.run(b, inputs, nullptr, parts);
      if (parts != nullptr) parts->next = 1;
      stage::set_stage_runtime_test_hooks(nullptr);
      auto const label = std::string("two grids") + (filtered ? " filtered" : "") +
                         (partitioned ? " partition b" : " resident");
      ++g_checks;
      if (partitioned) {
        CHECK(run.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE &&
                  run.message.find("SPATIAL_JOIN: a partitioned side of a SPATIAL_JOIN or "
                                   "KNN_JOIN is read by no other partitioned consumer") !=
                      std::string::npos &&
                  hooks.region_partition_scans == 0 && hooks.region_partition_pulls == 0,
              "[%s] %d %s, %llu scans, %llu pulls", label.c_str(), run.status,
              run.message.c_str(), static_cast<unsigned long long>(hooks.region_partition_scans),
              static_cast<unsigned long long>(hooks.region_partition_pulls));
        continue;
      }
      CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "[%s] %d %s", label.c_str(),
            run.status, run.message.c_str());
      auto const& got = *run.result;
      CHECK(got.rows == pairs.rows && got.columns.size() == 3, "[%s] %llu rows, %zu columns",
            label.c_str(), static_cast<unsigned long long>(got.rows), got.columns.size());
      std::vector<std::int64_t> n(got.rows);
      std::memcpy(n.data(), got.columns[2].values.data(), n.size() * sizeof(std::int64_t));
      for (auto const value : n) {
        CHECK(value == static_cast<std::int64_t>(counted.rows), "[%s] n %lld, oracle %llu",
              label.c_str(), static_cast<long long>(value),
              static_cast<unsigned long long>(counted.rows));
      }
    }
  }
}

// One part per streaming mode; part `i` runs every shape in mode `i`.
constexpr Mode kEmptyPrefixModes[]{Mode::kStreamA, Mode::kStreamB, Mode::kPartBStreamA,
                                   Mode::kPartAStreamB};
constexpr std::size_t kEmptyPrefixParts = std::size(kEmptyPrefixModes);

void empty_prefix_chunks(Executor& executor, Context const& context, std::size_t part) {
  CHECK(part < kEmptyPrefixParts, "empty prefix part %zu does not exist", part);
  // Both Point columns begin with EMPTY, then NULL; the unordered oracle
  // rows are unchanged by the input permutation.
  auto const reorder = []<typename T>(T const* values) {
    std::vector<T> result{values[13], values[20]};
    for (std::size_t row = 0; row < oracle::kPpTripRows; ++row) {
      if (row != 13 && row != 20) result.push_back(values[row]);
    }
    return result;
  };
  auto const ids = reorder(oracle::kPpTripId);
  auto const distances = reorder(oracle::kPpTripDist);
  auto const pickups = reorder(oracle::kPpTripPickupWkb);
  auto const dropoffs = reorder(oracle::kPpTripDropoffWkb);
  TripRows const first{kPpTrip.input, kPpTrip.domain, oracle::kPpTripRows,
                        ids.data(), distances.data(), pickups.data(), dropoffs.data()};
  auto second = first;
  second.input = kSecond;
  second.domain = kSecondDomain;
  auto const import_first = [&](Context const& c, std::size_t begin, std::size_t end) {
    return import_trip_rows(c, first, begin, end);
  };
  auto const import_other = [&](Context const& c, std::size_t begin, std::size_t end) {
    return import_trip_rows(c, second, begin, end);
  };
  Tables tables;
  std::vector<std::size_t> const bounds{0, 1, 2, oracle::kPpTripRows};
  chunk(tables.first, context, first.input, first.rows, bounds, import_first);
  chunk(tables.second, context, second.input, second.rows, bounds, import_other);
  chunk(tables.first_parts, context, first.input, first.rows, bounds, import_first);
  chunk(tables.second_parts, context, second.input, second.rows, bounds, import_other);
  tables.first_empty = import_first(context, 0, 0);
  tables.second_empty = import_other(context, 0, 0);
  Shape const shapes[]{
      Shape{.oracle = "pp_pj_one", .radius = 1},
      Shape{.oracle = "pp_pj_swapped", .radius = 1, .swapped = true},
      Shape{.oracle = "pp_pj_left", .radius = 1, .left = true},
      Shape{.oracle = "pp_pj_null", .null_radius = true},
      Shape{.oracle = "pp_pj_negative", .radius = -1}};
  auto const mode = kEmptyPrefixModes[part];
  for (auto const& shape : shapes) {
    if (shape.left && (mode == Mode::kStreamB || partitions_a(mode))) continue;
    for (auto const page : {std::uint64_t{0}, std::uint64_t{3}}) {
      stage::StageRuntimeTestHooks hooks;
      auto const run = execute(executor, tables, shape, mode, page, hooks);
      auto const label = std::string(shape.oracle) + " empty prefix " + mode_name(mode) +
                         " page " + std::to_string(page);
      compare_or_status(label, run, find_case(shape.oracle));
      join_profile::last.check(run.status);
    }
  }
}

void uniform_srid_joins(Executor& executor, Context const& context) {
  struct Shape {
    char const* name;
    std::int32_t left, right;
    double radius;
    bool null, swap;
    std::size_t first{}, last{oracle::kTripRows};
  };
  for (auto const shape : {
      Shape{"srid_join_4326", 4326, 4326, 5, false, false},
      Shape{"srid_join_3857", 3857, 3857, 5, false, false},
      Shape{"srid_join_mixed", 4326, 3857, 5, false, false},
      Shape{"srid_join_swapped", 4326, 3857, 5, false, true},
      Shape{"srid_join_zero_mixed", 0, 4326, 5, false, false},
      Shape{"srid_join_negative", 4326, 3857, -1, false, false},
      Shape{"srid_join_null", 4326, 3857, 5, true, false},
      Shape{"srid_join_null_operand", 4326, 3857, -1, false, false, 3, 4},
      Shape{"srid_join_empty_operand", 4326, 3857, 5, false, false, 5, 6},
      Shape{"srid_join_empty_negative", 4326, 3857, -1, false, false, 5, 6}}) {
    auto const& expected = find_case(shape.name);
    auto const import = [&](bool right, std::size_t first, std::size_t last) {
      auto const srid = right ? shape.right : shape.left;
      TableImport table(context, last - first);
      if (!right) {
        first += shape.first;
        last += shape.first;
      }
      table.fixed<std::int64_t>(right ? 11 : 1, "id", sb::int64(false), slice(oracle::kTripId, first, last));
      table.fixed<std::int32_t>(right ? 13 : 3, "payload", sb::int32(true), slice(oracle::kTripPassengers, first, last));
      table.geometry(right ? 12 : 2, "point", true, decode_wkb(context,
          right ? slice(oracle::kTripDropoffWkb, first, last) : slice(oracle::kTripPickupWkb, first, last),
          CUGEO_GEOMETRY_CUDA_POINT, srid), srid);
      return table.import(right ? "srid_right" : "srid_left", right ? "right_rows" : "left_rows");
    };
    auto const rows = shape.last - shape.first;
    auto const cut = std::min(std::size_t{17}, rows);
    auto* left = import(false, 0, rows);
    auto* right = import(true, 0, oracle::kTripRows);
    Chunks chunks;
    chunks.input_id = "srid_left";
    chunks.total_rows = rows;
    chunks.tables = {import(false, 0, cut), import(false, cut, rows)};
    chunks.firsts = {0, cut};
    for (bool streamed : {false, true}) {
      StageProgramBuilder builder;
      auto const a = builder.read("srid_left", "left_rows", {{1, "id", sb::int64(false)},
          {2, "point", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, shape.left)}, {3, "payload", sb::int32(true)}});
      auto const b = builder.read("srid_right", "right_rows", {{11, "id", sb::int64(false)},
          {12, "point", sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, shape.right)}, {13, "payload", sb::int32(true)}});
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const p = builder.field_in(a, 2), q = builder.field_in(b, 12);
      auto const radius = builder.literal(sb::float64(shape.null), !shape.null, sb::float_bits(shape.radius));
      auto const joined = builder.join(a, b, sb::dwithin(builder, shape.swap ? q : p, shape.swap ? p : q, radius));
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      builder.result(builder.project(joined,
          {builder.field_in(joined, 1), builder.field_in(joined, 11), builder.field_in(joined, 13)},
          {{101, "a_id", sb::int64(false)}, {102, "b_id", sb::int64(false)}, {103, "payload", sb::int32(true)}}));
      std::vector<Input> const inputs{{"srid_left", streamed ? chunks.tables[0] : left},
                                      {"srid_right", right}};
      auto const compiled = executor.prepare(builder, inputs, streamed ? &chunks : nullptr);
      CHECK(compiled->status == CUGEO_GEOMETRY_CUDF_SUCCESS && compiled->program != nullptr,
            "[%s] compile: %d %s", shape.name, compiled->status, compiled->message.c_str());
      auto const run = executor.run(builder, inputs, streamed ? &chunks : nullptr);
      compare_or_status(shape.name, run, expected);
    }
    cugeo_geometry_cudf_table_release(left);
    cugeo_geometry_cudf_table_release(right);
    for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  }
}

void per_value_srid_joins(Executor& executor, Context const& context) {
  auto type=sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT,true);
  type.unknown_crs=true;
  auto const import=[&](bool right,std::size_t first,std::size_t last) {
    TableImport table(context,last-first);
    table.fixed<std::int64_t>(right ? 11 : 1,"id",sb::int64(false),
                             slice(oracle::kPpTripSridId,first,last));
    table.geometry(right ? 12 : 2,"point",true,
        decode_wkb(context,right ? slice(oracle::kPpTripSridDropoffWkb,first,last)
                                 : slice(oracle::kPpTripSridPickupWkb,first,last),
                   CUGEO_GEOMETRY_CUDA_POINT,0,nullptr,0,nullptr,CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),0,std::nullopt,std::nullopt,nullptr,true);
    return table.import(right ? "per_value_right" : "per_value_left",right ? "right_rows" : "left_rows");
  };
  auto* left=import(false,0,oracle::kPpTripSridRows);
  auto* right=import(true,0,oracle::kPpTripSridRows);
  Chunks chunks;
  chunks.input_id="per_value_left";
  chunks.total_rows=oracle::kPpTripSridRows;
  chunks.tables={import(false,0,1),import(false,1,1),import(false,1,oracle::kPpTripSridRows)};
  chunks.firsts={0,1,1};
  for (bool guard : {false,true}) {
    auto const* name=guard ? "pp_pj_srid_same" : "pp_pj_srid";
    for (bool streamed : {false,true}) {
      StageProgramBuilder builder;
      auto a=builder.read("per_value_left","left_rows",{{1,"id",sb::int64(false)},{2,"point",type}});
      auto b=builder.read("per_value_right","right_rows",{{11,"id",sb::int64(false)},{12,"point",type}});
      if (guard) {
        builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER,CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const three=builder.literal(sb::int64(false),true,3);
        a=builder.filter(a,builder.call("core:equal","int64",
            {builder.field_in(a,1),three},sb::boolean(false)));
        builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER,CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b=builder.filter(b,builder.call("core:equal","int64",
            {builder.field_in(b,11),builder.literal(sb::int64(false),true,3)},sb::boolean(false)));
      }
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN,CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const radius=builder.literal(sb::float64(false),true,sb::float_bits(guard ? 5.0 : 1.0));
      auto const joined=builder.join(a,b,sb::dwithin(builder,builder.field_in(a,2),builder.field_in(b,12),radius));
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      builder.result(builder.project(joined,{builder.field_in(joined,1),builder.field_in(joined,11)},
          {{101,"a_id",sb::int64(false)},{102,"b_id",sb::int64(false)}}));
      std::vector<Input> const inputs{{"per_value_left",streamed ? chunks.tables[0] : left},
                                      {"per_value_right",right}};
      auto const compiled=executor.prepare(builder,inputs,streamed ? &chunks : nullptr);
      CHECK(compiled->status==CUGEO_GEOMETRY_CUDF_SUCCESS && compiled->program!=nullptr,
            "[%s] compile: %d %s",name,compiled->status,compiled->message.c_str());
      compare_or_status(name,executor.run(builder,inputs,streamed ? &chunks : nullptr),find_case(name));
    }
  }
  cugeo_geometry_cudf_table_release(left);
  cugeo_geometry_cudf_table_release(right);
  for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
}

// Same whole rows and query as pp_pj_self_lt; only the storage label mode
// differs. Both inputs retain their original NULL/EMPTY rows.
void observed_uniform_per_value_joins(Executor& executor, Context const& context) {
  auto type=sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT,true);
  type.unknown_crs=true;
  auto const import=[&](bool right,std::size_t first,std::size_t last) {
    TableImport table(context,last-first);
    table.fixed<std::int64_t>(right ? 11 : 1,"id",sb::int64(false),slice(oracle::kPpTripId,first,last));
    table.geometry(right ? 12 : 2,"point",true,
        decode_wkb(context,slice(oracle::kPpTripPickupWkb,first,last),CUGEO_GEOMETRY_CUDA_POINT,0,nullptr,0,nullptr,
                   CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),0,std::nullopt,std::nullopt,nullptr,true);
    return table.import(right ? "observed_right" : "observed_left",right ? "right_rows" : "left_rows");
  };
  auto* left=import(false,0,oracle::kPpTripRows);
  auto* right=import(true,0,oracle::kPpTripRows);
  auto* partitioned_descriptor=import(false,0,0);
  for (int delivery : {0,1,2,3}) {
    Chunks chunks;
    chunks.input_id=delivery==2 ? "observed_right" : "observed_left";
    chunks.total_rows=oracle::kPpTripRows;
    chunks.tables={import(delivery==2,0,9),import(delivery==2,9,9),
                   import(delivery==2,9,oracle::kPpTripRows)};
    chunks.firsts={0,9,9};
    StageProgramBuilder b;
    auto a=b.read("observed_left","left_rows",{{1,"id",sb::int64(false)},{2,"point",type}});
    auto other=b.read("observed_right","right_rows",{{11,"id",sb::int64(false)},{12,"point",type}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN,CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const radius=b.literal(sb::float64(false),true,sb::float_bits(2.0));
    auto const ordered=sb::compare(b,"core:less_than","int64",{b.field_in(a,1),b.field_in(other,11)});
    auto const join=b.join(a,other,sb::and_(b,ordered,
        sb::dwithin(b,b.field_in(a,2),b.field_in(other,12),radius)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT,CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(join,{b.field_in(join,1),b.field_in(join,11)},
        {{101,"a_id",sb::int64(false)},{102,"b_id",sb::int64(false)}}));
    bool const streamed=delivery==1 || delivery==2;
    bool const partitioned=delivery==3;
    std::vector<Input> const inputs{{"observed_left",delivery==1 ? chunks.tables[0] :
                                         partitioned ? partitioned_descriptor : left},
                                     {"observed_right",delivery==2 ? chunks.tables[0] : right}};
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    auto const run=executor.run(b,inputs,streamed ? &chunks : nullptr,partitioned ? &chunks : nullptr);
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const label="observed uniform PER_VALUE delivery "+std::to_string(delivery);
    compare_or_status(label,run,find_case("pp_pj_self_lt"));
    CHECK(hooks.spatial_join_index_preparations!=0 && hooks.spatial_join_cursor_runs!=0,
          "[%s] compatible observed labels did not reach the indexed join",label.c_str());
    std::printf("%s: pairs=%llu index_pairs=%llu residual_pairs=%llu cursor_runs=%llu\n",label.c_str(),
        static_cast<unsigned long long>(hooks.spatial_join_pairs),
        static_cast<unsigned long long>(hooks.spatial_join_index_pairs),
        static_cast<unsigned long long>(hooks.spatial_join_residual_pairs),
        static_cast<unsigned long long>(hooks.spatial_join_cursor_runs));
    for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
  }
  cugeo_geometry_cudf_table_release(partitioned_descriptor);
  cugeo_geometry_cudf_table_release(left);cugeo_geometry_cudf_table_release(right);
}


void per_value_empty_fallback(Executor& executor, Context const& context) {
  auto type = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true);
  type.unknown_crs = true;
  auto const import = [&](bool right, bool region_layout, std::size_t first, std::size_t last,
                          bool uniform_chunk = false) {
    auto const decode = [&](auto const& values) {
      auto decoded = decode_wkb(context, slice(values, first, last), CUGEO_GEOMETRY_CUDA_POINT,
                                uniform_chunk && first != 0 ? 4326 : 0, nullptr, 0, nullptr,
                                uniform_chunk ? CUGEO_GEOMETRY_CUDA_SRID_UNIFORM : CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
      if (!region_layout) return decoded;
      std::vector<std::uint64_t> rows(last - first);
      for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = i;
      DeviceBytes selected(context.cuda(), rows.data(), rows.size() * sizeof(std::uint64_t));
      auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
      selection.flags = CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT;
      selection.count = rows.size();
      selection.rows = selected.get<std::uint64_t>();
      selection.rows_bytes = rows.size() * sizeof(std::uint64_t);
      auto const version = next_identity();
      selection.identity = decoded.info.identity;
      selection.identity.hi = version.hi;
      selection.identity.lo = version.lo;
      selection.identity.assurance_hi = version.hi;
      selection.identity.assurance_lo = version.lo;
      selection.cuda_context = context.cuda();
      selection.device_ordinal = context.info.device_ordinal;
      selection.producer_stream = reinterpret_cast<CUstream>(context.info.execution_stream);
      auto diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      cugeo_geometry_cuda_geometry* converted{};
      auto* source = decoded.geometry;
      auto const status = cugeo_geometry_cuda_geometry_gather_device(context.spatial, &source, 1, &selection,
                                                       &converted, nullptr, &diag);
      CHECK(status == CUGEO_GEOMETRY_CUDA_SUCCESS && converted != nullptr, "region Point import: %d %s", status, diag.message);
      if (converted != nullptr) {
        cugeo_geometry_cuda_geometry_release(decoded.geometry);
        decoded.geometry = converted;
        decoded.version = version;
        decoded.info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
        CHECK(cugeo_geometry_cuda_geometry_get_info(context.spatial, converted, &decoded.info, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS &&
                  decoded.info.kind == CUGEO_GEOMETRY_CUDA_REGION, "actual region-layout Point input");
      }
      return decoded;
    };
    TableImport table(context, last - first);
    table.fixed<std::int64_t>(right ? 11 : 1, "id", sb::int64(false),
        right ? slice(oracle::kPpTripSridId, first, last) : slice(oracle::kPpTripSridEmptyId, first, last));
    if (right) {
      table.geometry(12, "pickup", true, decode(oracle::kPpTripSridPickupWkb), 0, std::nullopt, std::nullopt, nullptr, true);
      table.geometry(13, "dropoff", true, decode(oracle::kPpTripSridDropoffWkb), 0, std::nullopt, std::nullopt, nullptr, true);
    } else {
      auto decoded = decode(oracle::kPpTripSridEmptyPickupWkb);
      table.geometry(2, "pickup", true, decoded, decoded.info.identity.srid, std::nullopt, 0, nullptr, true);
    }
    return table.import(right ? "empty_label_right" : "empty_label_left", right ? "right_rows" : "left_rows");
  };
  for (bool region_layout : {false, true}) {
    auto* left = import(false, region_layout, 0, oracle::kPpTripSridEmptyRows);
    auto* right = import(true, region_layout, 0, oracle::kPpTripSridRows);
    Chunks chunks;
    chunks.input_id = "empty_label_left";
    chunks.total_rows = oracle::kPpTripSridEmptyRows;
    chunks.tables = {import(false, region_layout, 0, 1), import(false, region_layout, 1, oracle::kPpTripSridEmptyRows)};
    chunks.firsts = {0, 1};
    Chunks uniform_chunks;
    uniform_chunks.input_id = "empty_label_left";
    uniform_chunks.total_rows = oracle::kPpTripSridEmptyRows;
    uniform_chunks.tables = {import(false, region_layout, 0, 1, true),
                             import(false, region_layout, 1, oracle::kPpTripSridEmptyRows, true)};
    uniform_chunks.firsts = {0, 1};
    for (auto const* suffix : {"mixed", "same", "null", "negative", "null_radius", "guarded", "swapped", "zero"}) {
      auto const name = std::string{"pp_pj_empty_labels_"} + suffix;
      auto const is = [&](char const* value) { return std::strcmp(suffix, value) == 0; };
      for (bool pair_guard : {false, true}) {
        if (pair_guard && !is("same") && !is("guarded")) continue;
        for (int mode = 0; mode != 3; ++mode) {
          StageProgramBuilder b;
          auto a = b.read("empty_label_left", "left_rows", {{1, "id", sb::int64(false)}, {2, "pickup", type}});
          auto c = b.read("empty_label_right", "right_rows", {{11, "id", sb::int64(false)}, {12, "pickup", type}, {13, "dropoff", type}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          a = b.filter(a, sb::compare(b, "core:equal", "int64", {b.field_in(a, 1),
              b.literal(sb::int64(false), true, is("guarded") ? 1 : 2)}));
          if (!pair_guard && (is("same") || is("null") || is("guarded"))) {
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            c = b.filter(c, sb::compare(b, "core:equal", "int64", {b.field_in(c, 11),
                b.literal(sb::int64(false), true, is("same") ? 3 : is("null") ? 2 : 1)}));
          }
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
          auto const radius = b.literal(sb::float64(is("null_radius")), !is("null_radius"),
              is("null_radius") ? 0 : sb::float_bits(is("negative") || is("null") ? -1.0 :
                                                    is("guarded") ? 5.0 : is("zero") ? 0.0 : 1.0));
          auto const first = b.field_in(a, 2);
          auto const second = b.field_in(c, is("null") ? 12 : 13);
          auto on = sb::dwithin(b, is("swapped") ? second : first,
                                  is("swapped") ? first : second, radius);
          if (pair_guard) {
            on = sb::and_(b, sb::compare(b, "core:equal", "int64", {b.field_in(c, 11),
                b.literal(sb::int64(false), true, is("same") ? 3 : 1)}), on);
          }
          auto const joined = b.join(a, c, on);
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          b.result(b.project(joined, {b.field_in(joined, 1), b.field_in(joined, 11)},
              {{101, "a_id", sb::int64(false)}, {102, "b_id", sb::int64(false)}}));
          stage::StageRuntimeTestHooks hooks;
          if (mode != 0) hooks.faults.point_operand_map_bytes = 1;
          stage::set_stage_runtime_test_hooks(&hooks);
          auto* const stream = mode == 0 ? nullptr : mode == 1 ? &chunks : &uniform_chunks;
          auto const observed = executor.run(b, {{"empty_label_left", stream ? stream->tables[0] : left},
                                                  {"empty_label_right", right}}, stream);
          stage::set_stage_runtime_test_hooks(nullptr);
          auto const& expected = find_case(name);
          compare_or_status(name, observed, expected);
          if (std::string_view{expected.status} == "CUGEO_GEOMETRY_CUDF_MIXED_SRID") {
            auto const diagnostic_case = is("swapped") ? "error_filter_mixed_evaluated"
                                                       : "error_filter_mixed_empty";
            auto const* message = error_message(diagnostic_case);
            expect_names(name, observed, message);
          }
          if (region_layout && !pair_guard && mode != 0 && is("same") && observed.status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
            CHECK(hooks.point_layout_declines != 0, "per-value EMPTY fallback after capacity decline");
          }
        }
      }
    }
    cugeo_geometry_cudf_table_release(left);
    cugeo_geometry_cudf_table_release(right);
    for (auto* table : chunks.tables) cugeo_geometry_cudf_table_release(table);
    for (auto* table : uniform_chunks.tables) cugeo_geometry_cudf_table_release(table);
  }
}

}

int main(int argc, char** argv) {
  ::setenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE", "1", 1);
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  {
    Tables t;
    std::vector<std::size_t> const bounds{0, 9, 9, 20, oracle::kPpTripRows};
    auto const first = [](Context const& c, std::size_t begin, std::size_t end) {
      return import_trip_rows(c, kPpTrip, begin, end);
    };
    auto const second = [](Context const& c, std::size_t begin, std::size_t end) {
      return import_second(c, begin, end);
    };
    chunk(t.first, context, kPpTrip.input, oracle::kPpTripRows, bounds, first);
    chunk(t.first_one, context, kPpTrip.input, oracle::kPpTripRows, {}, first);
    chunk(t.second, context, kSecond, oracle::kPpTripRows, bounds, second);
    chunk(t.second_one, context, kSecond, oracle::kPpTripRows, {}, second);
    std::vector<std::size_t> const partition_bounds{0, 5, 5, 13, oracle::kPpTripRows};
    chunk(t.first_parts, context, kPpTrip.input, oracle::kPpTripRows, partition_bounds, first);
    chunk(t.second_parts, context, kSecond, oracle::kPpTripRows, partition_bounds, second);
    chunk(t.second_parts_one, context, kSecond, oracle::kPpTripRows, {}, second);
    t.first_empty = first(context, 0, 0);
    t.second_empty = second(context, 0, 0);
    Executor executor{context};
    for (std::size_t part = 0; part < kEmptyPrefixParts; ++part) {
      auto const name = "empty_prefix_chunks_" + std::to_string(part);
      sections(name.c_str(), [&] { empty_prefix_chunks(executor, context, part); });
    }
    sections("uniform_srid_joins", [&] { uniform_srid_joins(executor, context); });
    sections("per_value_srid_joins", [&] { per_value_srid_joins(executor, context); });
    sections("per_value_empty_fallback", [&] { per_value_empty_fallback(executor, context); });
    sections("observed_uniform_joins", [&] { observed_uniform_per_value_joins(executor, context); });
    for (std::size_t part = 0; part < kInnerParts; ++part) {
      auto const name = "inner_" + std::to_string(part);
      sections(name.c_str(), [&] { inner_cases(executor, t, part); });
    }
    sections("edges", [&] { edge_cases(executor, t); });
    for (std::size_t part = 0; part < kPartitionParts; ++part) {
      auto const name = "partitions_" + std::to_string(part);
      sections(name.c_str(), [&] { partition_cases(executor, t, part); });
    }
    sections("shared", [&] { shared_grid_cases(executor, t); });
  }
  sections.finish();
  std::printf("Point x Point DWithin join (PostgreSQL oracle): %d checks PASS\n", g_checks);
  return 0;
}
