// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native KNN_JOIN group bound over a streamed query input whose group keys
// repeat across chunks, on the GPU, through the public C ABI.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_knn_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <optional>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

using Spec = sb::KnnTopKSpec;
using Hooks = std::function<void(stage::StageRuntimeTestHooks&)>;

std::vector<std::size_t> const kBounds{0, 10, 20, 20, 42, 48};
constexpr std::uint64_t kChunks = 5;

std::uint64_t query_rows(StageProgramBuilder& b) {
  return b.read(sb::kTrip, sb::kTripRows,
                sb::trip_fields({trip::kId, trip::kRkey, trip::kPickupWkb}));
}

Spec q12(std::uint32_t key, std::uint64_t limit, bool descending) {
  Spec spec;
  spec.k = 5;
  spec.limit = limit;
  spec.query_field = trip::kPickupWkb;
  spec.target_field = kTargetWkb;
  spec.keys = {key};
  spec.average_descending = descending;
  return spec;
}

Observed run_top_k(Executor& ex, KnnTables& t, Spec const& spec, Chunks* chunks,
                   std::uint64_t capacity, Hooks const& setup = {}) {
  stage::StageRuntimeTestHooks hooks;
  hooks.knn_join_page_capacity = capacity;
  if (setup) setup(hooks);
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  auto const query = query_rows(b);
  auto const target = targets(b, kGeneral, true);
  b.result(sb::knn_top_k_program(b, query, target, spec));
  auto run = ex.run(b, {{sb::kTrip, t.base.trip}, {kGeneral, t.general}}, chunks);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(run), hooks};
}

std::string order_name(bool descending) { return descending ? "desc" : "asc"; }

void expect_passes(std::string const& check, Observed const& observed, Chunks const& chunks,
                   std::uint64_t replays) {
  auto const& hooks = observed.hooks;
  ++g_checks;
  CHECK(hooks.chunks == kChunks && hooks.replay_passes == replays && hooks.rewinds == replays &&
            hooks.replay_chunks == replays * kChunks && chunks.rewinds == replays,
        "[%s] %llu chunks, %llu replay passes, %llu rewinds (producer %zu), %llu replay chunks",
        check.c_str(), static_cast<unsigned long long>(hooks.chunks),
        static_cast<unsigned long long>(hooks.replay_passes),
        static_cast<unsigned long long>(hooks.rewinds), chunks.rewinds,
        static_cast<unsigned long long>(hooks.replay_chunks));
}

void deferred(Executor& ex, KnnTables& t, Chunks& stream, Context const& context) {
  auto const baseline = context.spatial_owned_bytes();
  for (bool const rewindable : {false, true}) {
    for (bool const full : {false, true}) {
      {
        for (bool const demanded : {false, true}) {
          for (bool const fail : {false, true}) {
            StageProgramBuilder b;
            auto const rows = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}));
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
            auto guard = b.aggregate(rows, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                     {{980, "n", sb::int64(false)}});
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            auto const n = b.field_in(guard, 980), zero = b.literal(sb::int64(false), true, 0);
            guard = b.filter(guard, sb::compare(b, "core:less_than", "int64",
                demanded ? std::vector{zero, n} : std::vector{n, zero}));
            auto body = sb::knn_top_k_program(b, query_rows(b), targets(b, kGeneral, true),
                                             q12(trip::kRkey, 1, false));
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            body = b.project(body, {b.field_in(body, b.fields_of(body).back().id)},
                             {{981, "average", sb::float64(true)}});
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
            body = b.scalarize(body, {982, "r", sb::float64(true)});
            b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
            b.result(b.constant_join(guard, body));
            stage::StageRuntimeTestHooks hooks;
            hooks.knn_join_page_capacity = 1;
            hooks.knn_top_k_full_state = full;
            hooks.faults.fail_spatial_call = fail ? 1 : 0;
            stage::set_stage_runtime_test_hooks(&hooks);
            stream.rewindable = rewindable;
            auto const run = ex.run(b, {{sb::kTrip, t.base.trip}, {kGeneral, t.general}}, &stream);
            stage::set_stage_runtime_test_hooks(nullptr);
            // Forward-only history validates retained geometry columns before
            // guard resolution; a rewindable unused body needs no such READ.
            expect_status(fail && (demanded || !rewindable) ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_SUCCESS,
                          run, "deferred KNN");
            if (run.result) {
              auto const& result = *run.result;
              CHECK(result.names == std::vector<std::string>({"n", "r"}), "deferred KNN schema names");
              CHECK(result.columns.size() == 2 && result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
                        !result.columns[0].nullable && result.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
                        result.columns[1].nullable, "deferred KNN complete schema");
              CHECK(result.rows == (demanded ? 1u : 0u), "deferred KNN complete rows");
              if (demanded) {
                CHECK(result.columns[0].valid(0) && result.columns[0].integer(0) == static_cast<std::int64_t>(oracle::kTripRows) &&
                          result.columns[1].valid(0) && result.columns[1].fixed<double>(0) ==
                              parse_double(find_case("knn_top_k_rkey_l1_asc").cells[1]),
                      "deferred KNN complete captured scalar value");
                if (rewindable) {
                  CHECK(stream.rewinds != 0, "materialization.md: deferred KNN first activation");
                  if (!full) CHECK(stream.rewinds > 1, "stage_runtime.hpp: KNN internal replay also reached");
                }
              }
            }
            std::cerr << "deferred-knn rewindable=" << rewindable << " full=" << full
                      << " demanded=" << demanded
                      << " fail=" << fail << " status=" << run.status << " passes=" << hooks.replay_passes
                      << " callbacks-rewind=" << stream.rewinds << " replay-chunks=" << hooks.replay_chunks
                      << " fast=" << hooks.fused_fast_frames << " generic=" << hooks.fused_generic_frames << '\n';
            CHECK(context.spatial_owned_bytes() == baseline, "deferred KNN releases provider state");
            ++g_checks;
          }
        }
      }
    }
  }
  stream.rewindable = true;
}

// Every capacity, both directions, LIMIT 1 / 7 / all: oracle, DEFAULT from
// the first chunk and resident, bitwise; one rewind each. `small` (for the
// sanitizers): the budget-derived capacity and LIMIT 1 and 7 only.
// `capacity_index`, when given, runs one of kReplayCapacities.
constexpr std::uint64_t kReplayCapacities[] = {0, 1, 3};

void replay(Executor& ex, KnnTables& t, Chunks& stream, bool small = false,
            std::optional<std::size_t> capacity_index = std::nullopt) {
  auto const capacities = small ? std::vector<std::uint64_t>{0}
                          : capacity_index
                              ? std::vector<std::uint64_t>{kReplayCapacities[*capacity_index]}
                              : std::vector<std::uint64_t>(std::begin(kReplayCapacities),
                                                           std::end(kReplayCapacities));
  auto const limits = small ? std::vector<std::uint64_t>{1, 7} : std::vector<std::uint64_t>{1, 7, 1000};
  for (auto const capacity : capacities) {
    for (auto const descending : {true, false}) {
      for (auto const limit : limits) {
        auto const spec = q12(trip::kRkey, limit, descending);
        auto const name = "knn_top_k_rkey_l" + std::to_string(limit) + "_" +
                          order_name(descending);
        auto const check = name + " capacity " + std::to_string(capacity);
        auto const full = run_top_k(ex, t, spec, &stream, capacity,
                                    [](auto& hooks) { hooks.knn_top_k_full_state = true; });
        expect_passes(check + " DEFAULT", full, stream, 0);
        auto const resident = run_top_k(ex, t, spec, nullptr, capacity);
        auto const replayed = run_top_k(ex, t, spec, &stream, capacity);
        compare_knn(check, replayed.run, find_case(name), {});
        expect_passes(check, replayed, stream, 1);
        expect_same(check + " vs DEFAULT", replayed.run, full.run, true);
        expect_same(check + " vs resident", replayed.run, resident.run, true);
      }
    }
  }
}

// The repeated-key rows of the replay: kept (owned, their Points carried)
// for one TopK at finish under the default bound, the largest chunk's rows;
// delivered unpruned when the bound is one row, and at LIMIT 1000, whose
// first-pass chunks fit the LIMIT and are delivered whole. All equal the
// oracle and the resident run.
void kept_rows(Executor& ex, KnnTables& t, Chunks& stream) {
  for (auto const cap : {std::uint64_t{0}, std::uint64_t{1}}) {
    for (auto const descending : {true, false}) {
      for (auto const limit : {std::uint64_t{1}, std::uint64_t{7}, std::uint64_t{1000}}) {
        auto const spec = q12(trip::kRkey, limit, descending);
        auto const name = "knn_top_k_rkey_l" + std::to_string(limit) + "_" +
                          order_name(descending);
        auto const resident = run_top_k(ex, t, spec, nullptr, 0);
        {
          auto const check = name + " kept cap " + std::to_string(cap);
          auto const replayed = run_top_k(ex, t, spec, &stream, 0, [&](auto& hooks) {
            hooks.knn_top_k_kept_rows_cap = cap;
          });
          compare_knn(check, replayed.run, find_case(name), {});
          expect_passes(check, replayed, stream, 1);
          expect_same(check + " vs resident", replayed.run, resident.run, true);
          auto const& hooks = replayed.hooks;
          auto const kept = cap == 0 && limit < 1000;
          ++g_checks;
          CHECK((hooks.knn_top_k_kept_rows != 0) == kept &&
                    (hooks.knn_top_k_folded_rows != 0) == !kept,
                "[%s] %llu kept, %llu delivered rows", check.c_str(),
                static_cast<unsigned long long>(hooks.knn_top_k_kept_rows),
                static_cast<unsigned long long>(hooks.knn_top_k_folded_rows));
        }
      }
    }
  }
}

// A bound the kept rows outgrow after earlier chunks were kept: the kept
// frames and every later repeated-key row are delivered unpruned, all of
// them counted, and the result still equals the oracle.
void kept_rows_overflow(Executor& ex, KnnTables& t, Chunks& stream) {
  for (auto const descending : {true, false}) {
    auto const spec = q12(trip::kRkey, 7, descending);
    auto const name = "knn_top_k_rkey_l7_" + order_name(descending);
    {
      auto const all = run_top_k(ex, t, spec, &stream, 0);
      auto const total = all.hooks.knn_top_k_kept_rows;
      ++g_checks;
      CHECK(total > 2 && all.hooks.knn_top_k_folded_rows == 0, "[%s] %llu kept rows",
            name.c_str(), static_cast<unsigned long long>(total));
      for (auto const cap : {total / 2, total - 1}) {
        auto const check = name + " kept cap " + std::to_string(cap);
        auto const replayed = run_top_k(ex, t, spec, &stream, 0, [&](auto& hooks) {
          hooks.knn_top_k_kept_rows_cap = cap;
        });
        compare_knn(check, replayed.run, find_case(name), {});
        expect_passes(check, replayed, stream, 1);
        expect_same(check + " vs uncapped", replayed.run, all.run, true);
        ++g_checks;
        CHECK(replayed.hooks.knn_top_k_kept_rows == 0 &&
                  replayed.hooks.knn_top_k_folded_rows == total,
              "[%s] %llu kept, %llu delivered rows of %llu", check.c_str(),
              static_cast<unsigned long long>(replayed.hooks.knn_top_k_kept_rows),
              static_cast<unsigned long long>(replayed.hooks.knn_top_k_folded_rows),
              static_cast<unsigned long long>(total));
      }
    }
  }
}

// MAX of the distance by rkey: both directions, LIMIT 1 and 7, at the budget-derived capacity and at 3 pairs per page: the oracle
// and the resident run, with one rewind.
void extrema(Executor& ex, KnnTables& t, Chunks& stream) {
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{3}}) {
    for (auto const descending : {true, false}) {
      for (auto const limit : {std::uint64_t{1}, std::uint64_t{7}}) {
        auto spec = q12(trip::kRkey, limit, descending);
        spec.aggregate = sb::AggKind::MAX;
        auto const name = "knn_top_k_max_rkey_l" + std::to_string(limit) + "_" +
                          order_name(descending);
        auto const resident = run_top_k(ex, t, spec, nullptr, capacity);
        compare_knn(name + " resident", resident.run, find_case(name), {});
        {
          auto const check = name + " capacity " + std::to_string(capacity);
          auto const replayed = run_top_k(ex, t, spec, &stream, capacity);
          compare_knn(check, replayed.run, find_case(name), {});
          expect_passes(check, replayed, stream, 1);
          expect_same(check + " vs resident", replayed.run, resident.run, true);
        }
      }
    }
  }
}

// Forward-only with repeated keys: DEFAULT from the first chunk.
void forward_only(Executor& ex, KnnTables& t, Chunks& stream) {
  stream.rewindable = false;
  for (auto const descending : {true, false}) {
    auto const name = "knn_top_k_rkey_l7_" + order_name(descending);
    auto const observed = run_top_k(ex, t, q12(trip::kRkey, 7, descending), &stream, 0);
    auto const check = name + " forward-only";
    compare_knn(check, observed.run, find_case(name), {});
    expect_passes(check, observed, stream, 0);
    ++g_checks;
    CHECK(observed.hooks.fused_fast_frames + observed.hooks.fused_generic_frames == 0,
          "[%s] %llu group bound frames", check.c_str(),
          static_cast<unsigned long long>(observed.hooks.fused_fast_frames +
                                          observed.hooks.fused_generic_frames));
  }
  stream.rewindable = true;
}

// Keys that never repeat: SHORTCUT to the end, no rewind, every nonempty
// chunk a fast frame (the empty one is no frame).
void disjoint(Executor& ex, KnnTables& t, Chunks& stream) {
  {
    auto const check = std::string{"disjoint"};
    auto const observed = run_top_k(ex, t, q12(trip::kId, 7, true), &stream, 0);
    compare_knn(check, observed.run, find_case("knn_top_k_g_k5_l7_desc"), {});
    expect_passes(check, observed, stream, 0);
    ++g_checks;
    CHECK(observed.hooks.fused_fast_frames == kChunks - 1 &&
              observed.hooks.fused_generic_frames == 0,
          "[%s] %llu fast, %llu generic frames", check.c_str(),
          static_cast<unsigned long long>(observed.hooks.fused_fast_frames),
          static_cast<unsigned long long>(observed.hooks.fused_generic_frames));
  }
}

// Hex WKB of POINT (x y).
std::string point_hex(double x, double y) {
  std::string wkb = "0101000000";
  for (double const value : {x, y}) {
    std::uint8_t raw[8];
    std::memcpy(raw, &value, sizeof(raw));
    for (auto const byte : raw) {
      constexpr char digits[] = "0123456789abcdef";
      wkb += digits[byte >> 4u];
      wkb += digits[byte & 0x0fu];
    }
  }
  return wkb;
}

// Groups spanning both chunks whose winner in each chunk is not the global
// one. The one target is the unit square, so a Point (1 + d, 0.5) lies at
// distance d and (0.5, 0.5) at 0 (exact in binary64). Chunk 0 holds A at
// 100, B at 110 and C at 0; chunk 1 A at 100, B at 0 and C at 110. With
// k = 1, AVG DESC LIMIT 1 is A (100) over B and C (55 each), while each
// chunk alone ranks B or C first: a bound that prunes a chunk's groups
// before the key certificate holds returns B or C. The group bound returns
// A over a rewindable stream (through its replay) and over one it cannot
// rewind (DEFAULT), and so does the program without demand terms.
void cross_frame_winner(Executor& ex, Context const& context) {
  constexpr char const* kQuery = "cf_trip";
  constexpr char const* kQueryRows = "cf_trip_rows";
  constexpr char const* kSquare = "cf_square";
  constexpr char const* kSquareRows = "cf_square_rows";
  constexpr std::int64_t kA = 1, kB = 2, kC = 3;
  std::vector<std::int64_t> const groups{kA, kB, kC, kA, kB, kC};
  std::vector<double> const distances{100, 110, 0, 100, 0, 110};
  std::vector<std::string> points;
  for (auto const d : distances) points.push_back(d == 0 ? point_hex(0.5, 0.5) : point_hex(1 + d, 0.5));
  auto const query_table = [&](std::size_t first, std::size_t last) {
    TableImport table(context, last - first);
    std::vector<std::optional<std::int64_t>> ids, keys;
    std::vector<char const*> wkb;
    for (auto row = first; row < last; ++row) {
      ids.emplace_back(static_cast<std::int64_t>(row + 1));
      keys.emplace_back(groups[row]);
      wkb.push_back(points[row].c_str());
    }
    table.fixed<std::int64_t>(trip::kId, "id", sb::int64(false), ids);
    table.fixed<std::int64_t>(trip::kRkey, "rkey", sb::int64(true), keys);
    table.geometry(trip::kPickupWkb, "pickup_wkb", true,
                   decode_wkb(context, wkb, CUGEO_GEOMETRY_CUDA_POINT));
    return table.import(kQuery, kQueryRows);
  };
  auto* const whole = query_table(0, groups.size());
  auto* const square = import_targets(context, kSquare, kSquareRows, {1}, {"square"},
                                      {"0103000000010000000500000000000000000000000000000000000000"
                                       "000000000000f03f0000000000000000000000000000f03f00000000"
                                       "0000f03f0000000000000000000000000000f03f0000000000000000"
                                       "0000000000000000"},
                                      {std::nullopt});
  Chunks stream;
  stream.input_id = kQuery;
  stream.total_rows = groups.size();
  append_chunks(stream, std::vector<std::size_t>{0, 3, 6}, query_table);
  auto const run = [&](bool terms, Chunks* chunks) {
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    auto const query =
        b.read(kQuery, kQueryRows, sb::trip_fields({trip::kId, trip::kRkey, trip::kPickupWkb}));
    auto const target = b.read(kSquare, kSquareRows,
                               {{kTargetId, "zone_id", sb::int64(false)},
                                {kTargetName, "name", sb::text(false)},
                                {kTargetWkb, "boundary_wkb", sb::binary(true)},
                                {kTargetW, "w", sb::float64(true)}});
    auto spec = q12(trip::kRkey, 1, true);
    spec.k = 1;
    spec.terms = terms;
    b.result(sb::knn_top_k_program(b, query, target, spec));
    auto observed = ex.run(b, {{kQuery, whole}, {kSquare, square}}, chunks);
    stage::set_stage_runtime_test_hooks(nullptr);
    return Observed{std::move(observed), hooks};
  };
  auto const expect_a = [](std::string const& check, Run const& observed) {
    ++g_checks;
    auto const& result = observed.result;
    CHECK(observed.status == CUGEO_GEOMETRY_CUDF_SUCCESS && result.has_value() && result->rows == 1 &&
              result->columns.size() == 2 && result->columns[0].integer(0) == kA &&
              result->columns[1].valid(0) && result->columns[1].fixed<double>(0) == 100.0,
          "[%s] status %d %s: want the one row (A, 100)", check.c_str(),
          static_cast<int>(observed.status), observed.message.c_str());
  };
  for (bool const rewindable : {true, false}) {
    stream.rewindable = rewindable;
    stream.rewinds = 0;
    auto const check = std::string{"cross-frame winner "} +
                       (rewindable ? "rewindable" : "forward-only");
    auto const bound = run(true, &stream);
    expect_a(check, bound.run);
    expect_a(check + " DEFAULT", run(false, &stream).run);
    ++g_checks;
    CHECK(rewindable ? bound.hooks.replay_passes == 1 && bound.hooks.fused_fast_frames != 0
                     : bound.hooks.replay_passes == 0 &&
                           bound.hooks.fused_fast_frames + bound.hooks.fused_generic_frames == 0,
          "[%s] %llu replay passes, %llu branch-and-bound frames", check.c_str(),
          static_cast<unsigned long long>(bound.hooks.replay_passes),
          static_cast<unsigned long long>(bound.hooks.fused_fast_frames));
  }
  expect_a("cross-frame winner resident", run(true, nullptr).run);
  for (auto* chunk : stream.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(whole);
  cugeo_geometry_cudf_table_release(square);
}

// Survivors past one frame: two three-row chunks of disjoint groups, k = 1,
// AVG DESC LIMIT 2, under a frame-row bound of three. Each chunk keeps two
// groups, so the held rows outgrow one frame; the group bound answers as the
// program without demand terms does, with no replay.
void survivors_past_one_frame(Executor& ex, Context const& context) {
  constexpr char const* kQuery = "sp_trip";
  constexpr char const* kQueryRows = "sp_trip_rows";
  constexpr char const* kSquare = "sp_square";
  constexpr char const* kSquareRows = "sp_square_rows";
  std::vector<double> const distances{100, 110, 0, 120, 5, 90};
  std::vector<std::string> points;
  for (auto const d : distances) points.push_back(d == 0 ? point_hex(0.5, 0.5) : point_hex(1 + d, 0.5));
  auto const query_table = [&](std::size_t first, std::size_t last) {
    TableImport table(context, last - first);
    std::vector<std::optional<std::int64_t>> ids, keys;
    std::vector<char const*> wkb;
    for (auto row = first; row < last; ++row) {
      ids.emplace_back(static_cast<std::int64_t>(row + 1));
      keys.emplace_back(static_cast<std::int64_t>(row + 1));
      wkb.push_back(points[row].c_str());
    }
    table.fixed<std::int64_t>(trip::kId, "id", sb::int64(false), ids);
    table.fixed<std::int64_t>(trip::kRkey, "rkey", sb::int64(true), keys);
    table.geometry(trip::kPickupWkb, "pickup_wkb", true,
                   decode_wkb(context, wkb, CUGEO_GEOMETRY_CUDA_POINT));
    return table.import(kQuery, kQueryRows);
  };
  auto* const whole = query_table(0, distances.size());
  auto* const square = import_targets(context, kSquare, kSquareRows, {1}, {"square"},
                                      {"0103000000010000000500000000000000000000000000000000000000"
                                       "000000000000f03f0000000000000000000000000000f03f00000000"
                                       "0000f03f0000000000000000000000000000f03f0000000000000000"
                                       "0000000000000000"},
                                      {std::nullopt});
  Chunks stream;
  stream.input_id = kQuery;
  stream.total_rows = distances.size();
  stream.rewindable = true;
  append_chunks(stream, std::vector<std::size_t>{0, 3, 6}, query_table);
  auto const run = [&](bool terms) {
    stage::StageRuntimeTestHooks hooks;
    hooks.frame_row_bound = 3;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    auto const query =
        b.read(kQuery, kQueryRows, sb::trip_fields({trip::kId, trip::kRkey, trip::kPickupWkb}));
    auto const target = b.read(kSquare, kSquareRows,
                               {{kTargetId, "zone_id", sb::int64(false)},
                                {kTargetName, "name", sb::text(false)},
                                {kTargetWkb, "boundary_wkb", sb::binary(true)},
                                {kTargetW, "w", sb::float64(true)}});
    auto spec = q12(trip::kRkey, 2, true);
    spec.k = 1;
    spec.terms = terms;
    b.result(sb::knn_top_k_program(b, query, target, spec));
    auto observed = ex.run(b, {{kQuery, whole}, {kSquare, square}}, &stream);
    stage::set_stage_runtime_test_hooks(nullptr);
    return Observed{std::move(observed), hooks};
  };
  auto const bound = run(true);
  auto const plain = run(false);
  auto const check = std::string{"survivors past one frame"};
  ++g_checks;
  CHECK(bound.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && plain.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
            bound.run.result.has_value() && bound.run.result->rows == 2 &&
            bound.run.result->columns[0].integer(0) == 4 &&
            bound.run.result->columns[0].integer(1) == 2,
        "[%s] status %d %s (DEFAULT %d %s): want groups 4 (120) and 2 (110)", check.c_str(),
        static_cast<int>(bound.run.status), bound.run.message.c_str(),
        static_cast<int>(plain.run.status), plain.run.message.c_str());
  expect_same(check + " vs DEFAULT", bound.run, plain.run, true);
  ++g_checks;
  CHECK(bound.hooks.replay_passes == 0 && bound.hooks.fused_fast_frames == 2,
        "[%s] %llu replay passes, %llu branch-and-bound frames", check.c_str(),
        static_cast<unsigned long long>(bound.hooks.replay_passes),
        static_cast<unsigned long long>(bound.hooks.fused_fast_frames));
  for (auto* chunk : stream.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(whole);
  cugeo_geometry_cudf_table_release(square);
}

// The producer cannot rewind: the execution fails with its status and
// message, and nothing leaks.
void rewind_failure(Executor& ex, KnnTables& t, Chunks& stream, Context const& context) {
  auto const baseline = context.spatial_owned_bytes();
  stream.rewind_status = CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  {
    auto const observed = run_top_k(ex, t, q12(trip::kRkey, 7, true), &stream, 0);
    auto const check = std::string{"rewind failure"};
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, observed.run, check);
    expect_names(check, observed.run, "the chunk source is gone");
    ++g_checks;
    CHECK(stream.rewinds == 1 && context.spatial_owned_bytes() == baseline,
          "[%s] %zu rewinds, %lld bytes leaked", check.c_str(), stream.rewinds,
          static_cast<long long>(context.spatial_owned_bytes() - baseline));
  }
  stream.rewind_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  auto const after = run_top_k(ex, t, q12(trip::kRkey, 7, true), &stream, 0);
  compare_knn("after a rewind failure", after.run, find_case("knn_top_k_rkey_l7_desc"), {});
}

// Injected kernel declines in either pass: the attempts [first, first +
// count) take their TopK from DEFAULT's pairs (the first pass attempts only
// chunk 0; later attempts are the replay's), and the answer stays the
// oracle's.
void declines(Executor& ex, KnnTables& t, Chunks& stream) {
  struct Window final {
    std::uint64_t first;
    std::uint64_t count;
  };
  {
    for (auto const window : {Window{1, 1}, Window{2, 1}, Window{3, 2}, Window{1, 1000}}) {
      for (auto const descending : {true, false}) {
        auto const name = "knn_top_k_rkey_l7_" + order_name(descending);
        auto const check = name + " declines " + std::to_string(window.first) + "+" +
                           std::to_string(window.count);
        auto const observed = run_top_k(ex, t, q12(trip::kRkey, 7, descending), &stream, 0,
                                        [&](auto& hooks) {
                                          hooks.knn_top_k_decline_first = window.first;
                                          hooks.knn_top_k_decline_count = window.count;
                                        });
        compare_knn(check, observed.run, find_case(name), {});
        expect_passes(check, observed, stream, 1);
        auto const& hooks = observed.hooks;
        auto const declined = std::min(window.count, hooks.knn_top_k_attempts + 1 - window.first);
        ++g_checks;
        CHECK(hooks.knn_top_k_attempts >= window.first && hooks.knn_top_k_declines == declined &&
                  hooks.fused_generic_frames >= declined,
              "[%s] %llu attempts, %llu declines, %llu generic frames", check.c_str(),
              static_cast<unsigned long long>(hooks.knn_top_k_attempts),
              static_cast<unsigned long long>(hooks.knn_top_k_declines),
              static_cast<unsigned long long>(hooks.fused_generic_frames));
      }
    }
  }
}

// Every spatial provider call of a replayed execution, the replay pass's
// included, fails once: the injected error, no leak, and a clean rerun.
void fault_injection(Executor& ex, KnnTables& t, Chunks& stream, Context const& context) {
  auto const baseline = context.spatial_owned_bytes();
  auto const& expected = find_case("knn_top_k_rkey_l7_asc");
  {
    auto const name = std::string{"faults replay"};
    inject_every_spatial_call(
        name, 5,
        [&](std::uint64_t n) {
          auto observed = run_top_k(ex, t, q12(trip::kRkey, 7, false), &stream, 0,
                                    [&](auto& hooks) {
                                      hooks.faults.fail_spatial_call = n;
                                    });
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& run) { compare_knn(check, run, expected, {}); },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  }
  CHECK(context.spatial_owned_bytes() == baseline, "replay fault injection: final baseline");
}

}

// Sections run: all, or those named on the command line.
int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  KnnTables tables;
  tables.base.trip = import_trip(context, 0, oracle::kTripRows);
  tables.general = import_general(context);
  Chunks stream;
  stream.input_id = sb::kTrip;
  stream.total_rows = oracle::kTripRows;
  stream.rewindable = true;
  append_chunks(stream, kBounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("deferred", [&] { deferred(executor, tables, stream, context); });
    for (std::size_t i = 0; i < std::size(kReplayCapacities); ++i) {
      auto const name = "replay_capacity_" + std::to_string(kReplayCapacities[i]);
      sections(name.c_str(), [&] { replay(executor, tables, stream, false, i); });
    }
    sections.named_only("replay_small", [&] { replay(executor, tables, stream, true); });
    sections("kept_rows", [&] { kept_rows(executor, tables, stream); });
    sections("kept_rows_overflow", [&] { kept_rows_overflow(executor, tables, stream); });
    sections("extrema", [&] { extrema(executor, tables, stream); });
    sections("forward_only", [&] { forward_only(executor, tables, stream); });
    sections("cross_frame_winner", [&] { cross_frame_winner(executor, context); });
    sections("survivors_past_one_frame", [&] { survivors_past_one_frame(executor, context); });
    sections("disjoint", [&] { disjoint(executor, tables, stream); });
    sections("rewind_failure", [&] { rewind_failure(executor, tables, stream, context); });
    sections("declines", [&] { declines(executor, tables, stream); });
    sections("fault_injection", [&] { fault_injection(executor, tables, stream, context); });
  }
  sections.finish();
  for (auto* chunk : stream.tables) cugeo_geometry_cudf_table_release(chunk);
  release_tables(tables);
  std::printf("native KNN_JOIN group bound replay (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
