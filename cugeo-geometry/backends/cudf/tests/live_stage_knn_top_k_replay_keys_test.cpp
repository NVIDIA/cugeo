// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Native KNN_JOIN group bound replay over other chunkings, key types and
// producers, on the GPU, through the public C ABI.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_knn_support.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <vector>

namespace {

using Spec = sb::KnnTopKSpec;
using Hooks = std::function<void(stage::StageRuntimeTestHooks&)>;
using Bounds = std::vector<std::size_t>;

Bounds const kFixed{0, 10, 20, 20, 42, 48};

std::uint64_t query_rows(StageProgramBuilder& b) {
  return b.read(sb::kTrip, sb::kTripRows,
                sb::trip_fields({trip::kId, trip::kRkey, trip::kPickupWkb, trip::kVendor,
                                 trip::kPassengers, trip::kFare, trip::kTip, trip::kPickupTs,
                                 trip::kRideMs}));
}

Spec q12(std::vector<std::uint32_t> keys, std::uint64_t limit, bool descending) {
  Spec spec;
  spec.k = 5;
  spec.limit = limit;
  spec.query_field = trip::kPickupWkb;
  spec.target_field = kTargetWkb;
  spec.keys = std::move(keys);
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

Observed full_state(Executor& ex, KnnTables& t, Spec const& spec, Chunks* chunks) {
  return run_top_k(ex, t, spec, chunks, 0,
                   [](auto& hooks) { hooks.knn_top_k_full_state = true; });
}

Observed replayed(Executor& ex, KnnTables& t, Spec const& spec, Chunks* chunks,
                  std::uint64_t capacity) {
  return run_top_k(ex, t, spec, chunks, capacity);
}

Chunks make_chunks(Context const& context, Bounds const& bounds) {
  Chunks stream;
  stream.input_id = sb::kTrip;
  stream.total_rows = oracle::kTripRows;
  stream.rewindable = true;
  append_chunks(stream, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  return stream;
}

void release(Chunks& stream) {
  for (auto* table : stream.tables) cugeo_geometry_cudf_table_release(table);
  for (auto* table : stream.replay_tables) cugeo_geometry_cudf_table_release(table);
  stream.tables.clear();
  stream.replay_tables.clear();
}

std::string describe(Bounds const& bounds) {
  std::string out;
  for (auto const b : bounds) out += std::to_string(b) + ",";
  return out;
}

Bounds random_bounds(std::mt19937& rng) {
  std::uniform_int_distribution<int> cuts_of(1, 6);
  std::uniform_int_distribution<std::size_t> cut_of(0, oracle::kTripRows);
  Bounds bounds{0, oracle::kTripRows};
  for (int i = cuts_of(rng); i > 0; --i) bounds.push_back(cut_of(rng));
  std::sort(bounds.begin(), bounds.end());
  return bounds;
}

// The rkey stream over fixed and seeded random chunkings: every direction
// and limit equals the oracle (LIMIT 1/7/1000) and DEFAULT bitwise. Every
// chunking, direction and LIMIT at the budget-derived KNN page capacity,
// and LIMIT 7 also at capacity 1. The replay test runs capacities 0, 1 and
// 3 at every LIMIT on the fixed chunking; here the chunk bounds are the
// variable. Runs the chunkings `i` with i % parts == part.
void chunkings(Executor& ex, KnnTables& t, Context const& context, int random, int part = 0,
               int parts = 1) {
  std::vector<Bounds> all{{0, 3, 10, 48},  // row 2 (key 1) alone in chunk 0
                          {0, 3, 20, 29, 33, 48},
                          {0, 7, 12, 21, 44, 48},
                          {0, 3, 42, 42, 45, 48}};
  std::mt19937 rng{20260929};
  for (int i = 0; i < random; ++i) all.push_back(random_bounds(rng));
  std::uint64_t replays{};
  std::size_t run{};
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (static_cast<int>(i % parts) != part) continue;
    auto const& bounds = all[i];
    ++run;
    auto stream = make_chunks(context, bounds);
    for (auto const descending : {true, false}) {
      for (std::uint64_t const limit : {1, 5, 7, 1000}) {
        auto const spec = q12({trip::kRkey}, limit, descending);
        auto const full = full_state(ex, t, spec, &stream);
        auto const oracle_name = "knn_top_k_rkey_l" + std::to_string(limit) + "_" +
                                 (descending ? "desc" : "asc");
        auto const has_oracle = limit == 1 || limit == 7 || limit == 1000;
        if (has_oracle) {
          compare_knn(oracle_name + " full " + describe(bounds), full.run,
                      find_case(oracle_name), {});
        }
        for (std::uint64_t const capacity : {0, 1}) {
          if (capacity != 0 && limit != 7) continue;
          auto const check = oracle_name + " cap " + std::to_string(capacity) + " bounds " +
                             describe(bounds);
          auto const observed = replayed(ex, t, spec, &stream, capacity);
          if (has_oracle) compare_knn(check, observed.run, find_case(oracle_name), {});
          expect_same(check + " vs DEFAULT", observed.run, full.run, true);
          replays += observed.hooks.replay_passes;
        }
      }
    }
    release(stream);
  }
  std::printf("chunkings: %zu, replays %llu\n", run, static_cast<unsigned long long>(replays));
}

// Hashed ids: a Text key (vendor, NULLs included), a small-integer key and
// multi-column keys, replayed; vs the oracle (vendor DESC LIMIT 7) and FULL
// STATE / resident. Runs the chunkings `i` with i % parts == part.
void hashed_keys(Executor& ex, KnnTables& t, Context const& context, int random, int part = 0,
                 int parts = 1) {
  struct KeySet final {
    char const* name;
    std::vector<std::uint32_t> keys;
  };
  KeySet const sets[] = {{"vendor", {trip::kVendor}},
                         {"passengers", {trip::kPassengers}},
                         {"rkey,passengers", {trip::kRkey, trip::kPassengers}},
                         {"vendor,rkey", {trip::kVendor, trip::kRkey}}};
  std::vector<Bounds> all{kFixed};
  std::mt19937 rng{7};
  for (int i = 0; i < random; ++i) all.push_back(random_bounds(rng));
  std::uint64_t replays{};
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (static_cast<int>(i % parts) != part) continue;
    auto const& bounds = all[i];
    auto stream = make_chunks(context, bounds);
    for (auto const& set : sets) {
      for (auto const descending : {true, false}) {
        for (std::uint64_t const limit : {1, 7, 1000}) {
          auto const spec = q12(set.keys, limit, descending);
          auto const full = full_state(ex, t, spec, &stream);
          auto const resident = run_top_k(ex, t, spec, nullptr, 0);
          auto const base = std::string{set.name} + (descending ? " desc" : " asc") + " l" +
                            std::to_string(limit) + " bounds " + describe(bounds);
          expect_same(base + " full vs resident", full.run, resident.run, true);
          if (std::strcmp(set.name, "vendor") == 0 && descending && limit == 7) {
            compare_knn(base + " full", full.run, find_case("knn_top_k_vendor"), {});
          }
          auto const observed = replayed(ex, t, spec, &stream, 0);
          expect_same(base + " replay", observed.run, full.run, true);
          replays += observed.hooks.replay_passes;
        }
      }
    }
    release(stream);
  }
  std::printf("hashed keys: %llu replays\n", static_cast<unsigned long long>(replays));
  ++g_checks;
  CHECK(replays != 0, "hashed keys never replayed");
}

// Shapes outside the group bound's facts, and admitted shapes with other key
// types and tie orders: the program with demand terms (streamed, resident,
// and DEFAULT from the first chunk) against the same program without terms.
// Runs the shapes with index % kShapeParts == part.
constexpr int kShapeParts = 3;

void generic_shapes(Executor& ex, KnnTables& t, Context const& context, int part) {
  struct Shape final {
    char const* name;
    std::vector<std::uint32_t> keys;
    std::vector<std::pair<std::size_t, bool>> ties;
    bool full_order;  // the TopK order is total (else compare as multisets)
  };
  Shape const shapes[] = {
      {"target key", {kTargetId}, {}, true},
      {"decimal key", {trip::kFare}, {}, true},
      {"float key", {trip::kTip}, {}, true},
      {"partial ties", {trip::kRkey, trip::kPassengers}, {{0, false}}, false},
      {"timestamp key", {trip::kPickupTs}, {}, true},
      {"duration key", {trip::kRideMs}, {}, true},
      {"desc tie", {trip::kRkey}, {{0, true}}, true},
      {"two keys desc/asc", {trip::kPassengers, trip::kRkey}, {{0, true}, {1, false}}, true},
  };
  auto stream = make_chunks(context, kFixed);
  for (std::size_t index = 0; index < std::size(shapes); ++index) {
    if (static_cast<int>(index % kShapeParts) != part) continue;
    auto const& shape = shapes[index];
    for (auto const descending : {true, false}) {
      for (std::uint64_t const limit : {1, 7, 1000}) {
        if (!shape.full_order && limit != 1000) continue;
        auto spec = q12(shape.keys, limit, descending);
        spec.ties = shape.ties;
        auto unfused_spec = spec;
        unfused_spec.terms = false;
        auto const base = std::string{shape.name} + (descending ? " desc" : " asc") + " l" +
                          std::to_string(limit);
        auto const unfused = run_top_k(ex, t, unfused_spec, nullptr, 0);
        auto const resident = run_top_k(ex, t, spec, nullptr, 0);
        expect_same(base + " resident vs unfused", resident.run, unfused.run, shape.full_order);
        auto const full = full_state(ex, t, spec, &stream);
        expect_same(base + " full state vs unfused", full.run, unfused.run, shape.full_order);
        auto const observed = replayed(ex, t, spec, &stream, 0);
        expect_same(base + " replay vs unfused", observed.run, unfused.run, shape.full_order);
      }
    }
  }
  release(stream);
}

// Integer-representation keys spread over a wide, sparse range stream like
// any other key: timestamp(ms) over about a month (a range-sized key bitmap
// would be hundreds of MB for 48 keys), durations and ids.
void wide_keys(Executor& ex, KnnTables& t, Context const& context) {
  auto stream = make_chunks(context, kFixed);
  struct Key final {
    char const* name;
    std::uint32_t field;
  };
  for (auto const key : {Key{"pickup_ts ms", trip::kPickupTs}, Key{"ride_ms", trip::kRideMs},
                         Key{"id", trip::kId}}) {
    for (auto const descending : {true, false}) {
      for (std::uint64_t const limit : {1, 1000}) {
        auto const spec = q12({key.field}, limit, descending);
        auto const resident = run_top_k(ex, t, spec, nullptr, 0);
        auto const full = full_state(ex, t, spec, &stream);
        auto const base = std::string{key.name} + (descending ? " desc" : " asc") + " l" +
                          std::to_string(limit);
        expect_same(base + " full state vs resident", full.run, resident.run, true);
        auto const observed = replayed(ex, t, spec, &stream, 0);
        expect_same(base + " replay vs resident", observed.run, resident.run, true);
      }
    }
  }
  release(stream);
}

// A producer whose rewind yields other chunk boundaries (the same rows in the
// same order) breaks the rewind contract; the replay must refuse it instead
// of pairing pass-1 chunk state with other rows.
void boundaries(Executor& ex, KnnTables& t, Context const& context) {
  std::vector<Bounds> const others{{0, 48},         {0, 5, 25, 48},     {0, 16, 48},
                                   {0, 10, 20, 42, 48}, {0, 12, 30, 44, 48},
                                   {0, 1, 2, 3, 4, 5, 10, 20, 42, 48}};
  for (auto const& other : others) {
    {
      for (auto const descending : {true, false}) {
        auto stream = make_chunks(context, kFixed);
        auto alternate = make_chunks(context, other);
        stream.replay_tables = std::move(alternate.tables);
        stream.replay_firsts = std::move(alternate.firsts);
        auto const spec = q12({trip::kRkey}, 7, descending);
        auto const observed = replayed(ex, t, spec, &stream, 0);
        auto const check = std::string{descending ? "desc" : "asc"} +
                           " replay bounds " + describe(other);
        ++g_checks;
        CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH &&
                  observed.run.message.rfind("rewound streamed input changed its chunk", 0) == 0,
              "%s: status %d '%s', want a chunk boundary contract mismatch", check.c_str(),
              observed.run.status, observed.run.message.c_str());
        ++g_checks;
        CHECK(stream.rewinds == 1, "%s: one rewind", check.c_str());
        release(stream);
      }
    }
  }
}

}

// Sections run: all, or those named on the command line.
constexpr int kChunkingParts = 3;
constexpr int kHashedKeyParts = 2;

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  KnnTables tables;
  tables.base.trip = import_trip(context, 0, oracle::kTripRows);
  tables.general = import_general(context);
  {
    Executor executor{context};
    for (int part = 0; part < kChunkingParts; ++part) {
      auto const name = "chunkings_" + std::to_string(part);
      sections(name.c_str(), [&] { chunkings(executor, tables, context, 1, part, kChunkingParts); });
    }
    sections.named_only("chunkings_small", [&] { chunkings(executor, tables, context, 0); });
    for (int part = 0; part < kHashedKeyParts; ++part) {
      auto const name = "hashed_keys_" + std::to_string(part);
      sections(name.c_str(),
               [&] { hashed_keys(executor, tables, context, 1, part, kHashedKeyParts); });
    }
    for (int part = 0; part < kShapeParts; ++part) {
      auto const name = "generic_shapes_" + std::to_string(part);
      sections(name.c_str(), [&] { generic_shapes(executor, tables, context, part); });
    }
    sections("wide_keys", [&] { wide_keys(executor, tables, context); });
    sections("boundaries", [&] { boundaries(executor, tables, context); });
  }
  sections.finish();
  release_tables(tables);
  std::printf("native KNN_JOIN group bound replay keys and chunkings: %d checks PASS\n",
              g_checks);
  return 0;
}
