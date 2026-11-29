// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_pair_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
using namespace pair_tables;

constexpr std::uint32_t kOutId = 1440;
constexpr std::uint32_t kOutReported = 1441;
constexpr std::uint32_t kOutLine = 1442;
constexpr std::uint32_t kOutRatio = 1443;
// The other side of the self-join names the same source columns.
constexpr std::uint32_t kOtherId = 1450;
constexpr std::uint32_t kOtherDist = 1451;
constexpr std::uint32_t kOtherPickup = 1452;
constexpr std::uint32_t kOtherDropoff = 1453;

using Program = std::function<void(StageProgramBuilder&)>;

std::uint64_t f64(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}
std::uint64_t point(StageProgramBuilder& b, std::uint64_t relation, std::uint32_t field) {
  return sb::geom_from_wkb(b, b.field_in(relation, field), sb::kPointFamily);
}

std::uint64_t other_read(StageProgramBuilder& b, TripRows const& t) {
  return b.read(t.input, t.domain,
                {{kOtherId, "id", sb::int64(false), kTripId},
                 {kOtherDist, "dist", sb::decimal(15, 5, true), kTripDist},
                 {kOtherPickup, "pickup", sb::binary(true), kTripPickup},
                 {kOtherDropoff, "dropoff", sb::binary(true), kTripDropoff}});
}

enum class Source : std::uint8_t { kRows, kPairs };
enum class Filter : std::uint8_t { kNone, kDistance, kDWithin };

// The frame the metric runs over and its (pickup, dropoff) operands: one
// Read's rows, or `a JOIN b ON a.id = b.id` (EQUI_JOIN) with a's pickup and
// b's dropoff. An optional FILTER over that frame keeps the pairs with
// ST_Distance(p, d) < radius or ST_DWithin(p, d, radius).
struct Frame final {
  std::uint64_t rows{};
  std::uint32_t pickup{kTripPickup};
  std::uint32_t dropoff{kTripDropoff};
};

Frame frame(StageProgramBuilder& b, TripRows const& t, Source source, Filter filter = {},
            double radius = 0.0) {
  Frame f;
  f.rows = trip_read(b, t);
  if (source == Source::kPairs) {
    auto const other = other_read(b, t);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::compare(b, "core:equal", "int64",
                                {b.field_in(f.rows, kTripId), b.field_in(other, kOtherId)});
    f.rows = b.join(f.rows, other, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    f.dropoff = kOtherDropoff;
  }
  if (filter != Filter::kNone) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const p = point(b, f.rows, f.pickup);
    auto const d = point(b, f.rows, f.dropoff);
    auto const keep = filter == Filter::kDistance
                          ? sb::compare(b, "core:less_than", "float64",
                                        {sb::distance(b, p, d), f64(b, radius)})
                          : sb::dwithin(b, p, d, f64(b, radius));
    f.rows = b.filter(f.rows, keep);
  }
  return f;
}

// SELECT id, ST_Distance(p, d) [FROM the frame]: a generic PROJECT.
void distances(StageProgramBuilder& b, TripRows const& t, Source source, Filter filter = {},
               double radius = 0.0) {
  auto const f = frame(b, t, source, filter, radius);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = sb::distance(b, point(b, f.rows, f.pickup), point(b, f.rows, f.dropoff));
  b.result(b.project(f.rows, {b.field_in(f.rows, kTripId), d},
                     {{kOutId, "id", sb::int64(false)}, {kOutLine, "d", b.occurrence_type(d)}}));
}

// The Q7 shape with ST_Distance in a generic PROJECT over the frame:
// PROJECT (id, reported, d / 9e-6) -> PROJECT (.., ratio) -> TOP_K.
void q7_distance(StageProgramBuilder& b, TripRows const& t, Source source) {
  auto const f = frame(b, t, source);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = sb::distance(b, point(b, f.rows, f.pickup), point(b, f.rows, f.dropoff));
  auto const line = b.call("core:divide", "float64_nonzero_literal", {d, f64(b, 0.000009)},
                           sb::float64(true));
  auto const lines = b.project(f.rows,
                               {b.field_in(f.rows, kTripId), b.field_in(f.rows, kTripDist), line},
                               {{kOutId, "id", sb::int64(false)},
                                {kOutReported, "reported", sb::decimal(15, 5, true)},
                                {kOutLine, "line", b.occurrence_type(line)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const reported = sb::to_float64(b, b.field_in(lines, kOutReported));
  auto const zero_guard = b.call("core:null_if", "float64_equality",
                                 {b.field_in(lines, kOutLine), f64(b, 0.0)}, sb::float64(true));
  auto const ratio = b.call("core:divide", "float64_nullif_zero", {reported, zero_guard},
                            sb::float64(true));
  auto const out = b.project(lines,
                             {b.field_in(lines, kOutId), b.field_in(lines, kOutReported),
                              b.field_in(lines, kOutLine), ratio},
                             {{kOutId + 100, "id", sb::int64(false)},
                              {kOutReported + 100, "reported", sb::decimal(15, 5, true)},
                              {kOutLine + 100, "line", b.occurrence_type(line)},
                              {kOutRatio + 100, "ratio", b.occurrence_type(ratio)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  b.result(b.top_k(out,
                   {{b.field_in(out, kOutRatio + 100), true, false},
                    {b.field_in(out, kOutReported + 100), true, true},
                    {b.field_in(out, kOutId + 100), false, false}},
                   100));
}


struct Tables final {
  Chunked trip;    // pp_trip at [0,9) [9,9) [9,20) [20,27)
  Chunked single;  // pp_trip one row per chunk
  std::vector<std::pair<char const*, cugeo_geometry_cudf_table*>> others;
  Tables() = default;
  Tables(Tables const&) = delete;
  Tables& operator=(Tables const&) = delete;
  ~Tables() {
    for (auto& [id, table] : others) cugeo_geometry_cudf_table_release(table);
  }
};

enum class Mode : std::uint8_t { kResident, kStreamed, kChunk1 };

struct Observed final {
  Run run;
  stage::StageRuntimeTestHooks hooks;
};

Observed run(Executor& ex, Tables& t, Program const& build, Mode mode = Mode::kResident,
             std::uint64_t pair_page = 0) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = pair_page;
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  std::vector<Input> inputs{{kPpTrip.input, t.trip.whole}};
  for (auto const& [id, table] : t.others) inputs.push_back({id, table});
  auto const& read = b.read_inputs();
  std::erase_if(inputs, [&](Input const& input) { return !read.contains(input.id); });
  Chunks* chunks = mode == Mode::kStreamed ? &t.trip.chunks
                   : mode == Mode::kChunk1 ? &t.single.chunks
                                           : nullptr;
  auto result = ex.run(b, inputs, chunks);
  if (chunks != nullptr) chunks->next = 1;
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(result), hooks};
}

char const* mode_name(Mode mode) {
  return mode == Mode::kResident ? "resident" : mode == Mode::kStreamed ? "streamed" : "chunk1";
}

// The (id, distance) rows of pp_metric_bag whose distance is non-NULL and
// passes `keep`, or every row when `keep` is empty, as an oracle-shaped case.
struct BagRows final {
  std::vector<char const*> cells;
  oracle::Case value{};
};

void bag_rows(BagRows& out, std::function<bool(double)> const& keep) {
  auto const& bag = find_case("pp_metric_bag");
  constexpr std::size_t kWidth = 4;
  for (std::size_t r = 0; r < bag.rows; ++r) {
    auto const* distance = bag.cells[r * kWidth + 2];
    if (keep && (distance == nullptr || !keep(parse_double(distance)))) continue;
    out.cells.push_back(bag.cells[r * kWidth]);
    out.cells.push_back(distance);
  }
  out.value = {"pp_metric_bag (id, distance)", "", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, "if",
               out.cells.size() / 2, out.cells.data(), "CUGEO_GEOMETRY_CUDF_SUCCESS", nullptr};
}

// Every run of `build` over the given modes and pair pages returns `expected`.
void expect_all(Executor& ex, Tables& t, std::string const& name, Program const& build,
                oracle::Case const& expected, std::vector<Mode> const& modes,
                std::vector<std::uint64_t> const& pages,
                CompareOptions const& options = {.metrics = {1}}) {
  for (auto const mode : modes) {
    for (auto const page : pages) {
      auto const observed = run(ex, t, build, mode, page);
      auto const label = name + " " + mode_name(mode) + " page " + std::to_string(page);
      compare_or_status(label, observed.run, expected, options);
      ++g_checks;
      CHECK(observed.run.status != CUGEO_GEOMETRY_CUDF_SUCCESS ||
                observed.hooks.point_pair_metric.compacted_measurements +
                        observed.hooks.point_pair_metric.direct_measurements >=
                    1,
            "[%s] the distance did not run the point-pair metric", label.c_str());
    }
  }
}


std::vector<Mode> const kRowModes{Mode::kResident, Mode::kStreamed, Mode::kChunk1};
std::vector<Mode> const kResident{Mode::kResident};
std::vector<std::uint64_t> const kPairPages{0, 1, 3};

void rows_cases(Executor& ex, Tables& t) {
  BagRows all;
  bag_rows(all, {});
  expect_all(ex, t, "rows project",
             [](StageProgramBuilder& b) { distances(b, kPpTrip, Source::kRows); }, all.value,
             kRowModes, {0});
  BagRows near;
  bag_rows(near, [](double d) { return d < 2.0; });
  expect_all(ex, t, "rows distance filter",
             [](StageProgramBuilder& b) {
               distances(b, kPpTrip, Source::kRows, Filter::kDistance, 2.0);
             },
             near.value, kRowModes, {0});
  BagRows within;
  bag_rows(within, [](double d) { return d <= 1.0; });
  expect_all(ex, t, "rows dwithin filter",
             [](StageProgramBuilder& b) {
               distances(b, kPpTrip, Source::kRows, Filter::kDWithin, 1.0);
             },
             within.value, kRowModes, {0});
  expect_all(ex, t, "pp_q7_distance rows",
             [](StageProgramBuilder& b) { q7_distance(b, kPpTrip, Source::kRows); },
             find_case("pp_q7_distance"), kRowModes, {0}, {});
}

void pairs_cases(Executor& ex, Tables& t) {
  BagRows all;
  bag_rows(all, {});
  expect_all(ex, t, "pairs project",
             [](StageProgramBuilder& b) { distances(b, kPpTrip, Source::kPairs); }, all.value,
             kResident, kPairPages);
  BagRows near;
  bag_rows(near, [](double d) { return d < 2.0; });
  expect_all(ex, t, "pairs distance filter",
             [](StageProgramBuilder& b) {
               distances(b, kPpTrip, Source::kPairs, Filter::kDistance, 2.0);
             },
             near.value, kResident, kPairPages);
  BagRows within;
  bag_rows(within, [](double d) { return d <= 1.0; });
  expect_all(ex, t, "pairs dwithin filter",
             [](StageProgramBuilder& b) {
               distances(b, kPpTrip, Source::kPairs, Filter::kDWithin, 1.0);
             },
             within.value, kResident, kPairPages);
  expect_all(ex, t, "pp_q7_distance pairs",
             [](StageProgramBuilder& b) { q7_distance(b, kPpTrip, Source::kPairs); },
             find_case("pp_q7_distance"), kResident, kPairPages, {});
  expect_all(ex, t, "pp_q7_big_distance pairs",
             [](StageProgramBuilder& b) { q7_distance(b, kPpTripBig, Source::kPairs); },
             find_case("pp_q7_big_distance"), kResident, {0, 1}, {});
  expect_all(ex, t, "pp_q7_big_distance rows",
             [](StageProgramBuilder& b) { q7_distance(b, kPpTripBig, Source::kRows); },
             find_case("pp_q7_big_distance"), kResident, {0}, {});
}

}

int main(int argc, char** argv) {
  auto const selected = [&](char const* section) {
    if (argc < 2) return true;
    for (int i = 1; i < argc; ++i) {
      if (std::strcmp(argv[i], section) == 0) return true;
    }
    return false;
  };
  cuda_check(cuInit(0));
  Context context;
  {
    Tables t;
    auto const trips = [](Context const& c, std::size_t begin, std::size_t end) {
      return import_trip_rows(c, kPpTrip, begin, end);
    };
    chunk(t.trip, context, kPpTrip.input, oracle::kPpTripRows, {0, 9, 9, 20, oracle::kPpTripRows},
          trips);
    chunk(t.single, context, kPpTrip.input, oracle::kPpTripRows, {}, trips);
    t.others.emplace_back(kPpTripBig.input,
                          import_trip_rows(context, kPpTripBig, 0, kPpTripBig.rows));
    Executor executor{context};
    if (selected("rows")) rows_cases(executor, t);
    if (selected("pairs")) pairs_cases(executor, t);
  }
  std::printf("per-row point-pair distance and DWithin (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
