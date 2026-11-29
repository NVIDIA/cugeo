// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A derived geometry over a filtered relation, on the GPU through the public
// C ABI, over the stage oracle's `trip` table (48 Points, NULL and EMPTY
// among them).
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <vector>

namespace {

constexpr std::uint32_t kOutId = 401;
constexpr std::uint32_t kOutX = 402;
constexpr std::uint32_t kOutY = 403;

// Pickups: 1001, 1011, 1040 valid; 1003, 1025 NULL; 1005, 1018 EMPTY.
constexpr std::int64_t kKept[] = {1001, 1003, 1005, 1011, 1018, 1025, 1040};

std::uint64_t kept_trips(StageProgramBuilder& b) {
  auto const trips =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> in_list{b.field_in(trips, trip::kId)};
  for (auto const id : kKept) {
    in_list.push_back(b.literal(sb::int64(false), true, sb::signed_bits(id)));
  }
  return b.filter(trips, sb::compare(b, "core:in_list", "int64", in_list));
}

void centroid_ordinates(StageProgramBuilder& b, std::uint64_t input) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup =
      sb::geom_from_wkb(b, b.field_in(input, trip::kPickupWkb), sb::kPointFamily);
  auto const centroid = [&] {
    return b.call("spatial:centroid", "planar_geometry", {pickup},
                  sb::geometry(sb::kPointFamily, b.occurrence_type(pickup).nullable));
  };
  b.result(b.project(input,
                     {b.field_in(input, trip::kId), sb::st_x(b, centroid()),
                      sb::st_y(b, centroid())},
                     {{kOutId, "id", sb::int64(false)},
                      {kOutX, "x", sb::float64(true)},
                      {kOutY, "y", sb::float64(true)}}));
}

void build_filtered(StageProgramBuilder& b) { centroid_ordinates(b, kept_trips(b)); }

void build_filtered_sorted(StageProgramBuilder& b) {
  auto const kept = kept_trips(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  centroid_ordinates(b, b.sort(kept, {{b.field_in(kept, trip::kId), true, false}}));
}

struct ModelRow final {
  std::int64_t id{};
  std::optional<double> x;
  std::optional<double> y;
};

std::vector<ModelRow> model(bool descending) {
  std::vector<ModelRow> rows;
  for (auto const id : kKept) {
    auto const r = static_cast<std::size_t>(id - *oracle::kTripId[0]);
    CHECK(*oracle::kTripId[r] == id, "trip %lld at row %zu", static_cast<long long>(id), r);
    rows.push_back({id, wkb_point_ordinate(oracle::kTripPickupWkb[r], 0),
                    wkb_point_ordinate(oracle::kTripPickupWkb[r], 1)});
  }
  if (descending) std::reverse(rows.begin(), rows.end());
  return rows;
}

void same_bits(char const* label, std::int64_t id, char const* column, std::optional<double> got,
               std::optional<double> want) {
  CHECK(got.has_value() == want.has_value(), "[%s] trip %lld %s validity", label,
        static_cast<long long>(id), column);
  if (want.has_value()) {
    CHECK(std::bit_cast<std::uint64_t>(*got) == std::bit_cast<std::uint64_t>(*want),
          "[%s] trip %lld %s: %.17g, want %.17g", label, static_cast<long long>(id), column,
          *got, *want);
  }
}

// Rows in model order when `ordered`, else matched by id.
void check_model(char const* label, Run const& run, std::vector<ModelRow> const& want,
                 bool ordered) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", label, run.status,
        run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.columns.size() == 3, "[%s] %zu columns", label, result.columns.size());
  CHECK(result.rows == want.size(), "[%s] %llu rows, want %zu", label,
        static_cast<unsigned long long>(result.rows), want.size());
  std::map<std::int64_t, ModelRow> by_id;
  for (std::size_t r = 0; r < result.rows; ++r) {
    auto const cell = [&](std::size_t c) -> std::optional<double> {
      auto const& column = result.columns[c];
      if (!column.valid(r)) return std::nullopt;
      return column.fixed<double>(r);
    };
    ModelRow const got{result.columns[0].integer(r), cell(1), cell(2)};
    if (ordered) {
      CHECK(got.id == want[r].id, "[%s] row %zu is trip %lld, want %lld", label, r,
            static_cast<long long>(got.id), static_cast<long long>(want[r].id));
    }
    CHECK(by_id.emplace(got.id, got).second, "[%s] trip %lld twice", label,
          static_cast<long long>(got.id));
  }
  for (auto const& row : want) {
    auto const found = by_id.find(row.id);
    CHECK(found != by_id.end(), "[%s] trip %lld missing", label, static_cast<long long>(row.id));
    same_bits(label, row.id, "centroid x", found->second.x, row.x);
    same_bits(label, row.id, "centroid y", found->second.y, row.y);
  }
}

struct Tables final {
  cugeo_geometry_cudf_table* whole{};
  Chunks chunks;
};

void derived(Executor& ex, Tables& t) {
  for (auto const streamed : {false, true}) {
    auto const run = [&](void (*build)(StageProgramBuilder&)) {
      StageProgramBuilder b;
      build(b);
      return ex.run(b, {{sb::kTrip, t.whole}}, streamed ? &t.chunks : nullptr);
    };
    check_model(streamed ? "filtered, streamed" : "filtered", run(build_filtered), model(false),
                false);
    check_model(streamed ? "filtered and sorted, streamed" : "filtered and sorted",
                run(build_filtered_sorted), model(true), true);
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.whole = import_trip(context, 0, oracle::kTripRows);
  tables.chunks.input_id = sb::kTrip;
  tables.chunks.total_rows = oracle::kTripRows;
  std::vector<std::size_t> const bounds{0, 16, 16, oracle::kTripRows};
  append_chunks(tables.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import_trip(context, first, last);
  });
  {
    Executor executor{context};
    sections("derived", [&] { derived(executor, tables); });
  }
  sections.finish();
  cugeo_geometry_cudf_table_release(tables.whole);
  for (auto* table : tables.chunks.tables) cugeo_geometry_cudf_table_release(table);
  std::printf("live derived geometry over selected rows (host WKB model): %d checks PASS\n",
              g_checks);
  return 0;
}
