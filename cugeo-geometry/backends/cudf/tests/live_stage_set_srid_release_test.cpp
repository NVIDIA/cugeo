// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// ST_SetSRID over a computed operand, on the GPU through the public C ABI,
// over the stage oracle's `trip` table (48 Points, NULL and EMPTY among
// them): releasing the operand never waits for the device.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"

#include <cugeo/geometry/cuda/cuda_interop/geometry_operations.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>

#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace {

using cugeo::geometry::cuda::test_support::StreamGate;

// The gate of the last relabel, until the release after it.
std::mutex g_mutex;
std::shared_ptr<StreamGate> g_gate;
int g_relabels = 0;
int g_released_held = 0;
int g_waited = 0;

}

// Interposes the SDK entry the evaluator calls: the copy is held pending.
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_relabel_device(cugeo_geometry_cuda_context* context,
                                                      cugeo_geometry_cuda_geometry* geometry,
                                                      cugeo_geometry_cuda_cuda_geometry_relabel_desc const* request,
                                                      cugeo_geometry_cuda_geometry** out, cugeo_geometry_cuda_stats* stats,
                                                      cugeo_geometry_cuda_diagnostic* diagnostic) {
  using Relabel = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*,
                                   cugeo_geometry_cuda_cuda_geometry_relabel_desc const*, cugeo_geometry_cuda_geometry**,
                                   cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);
  static auto const real =
      cugeo::geometry::cuda::test_support::next_symbol<Relabel>("cugeo_geometry_cuda_geometry_relabel_device");
  auto gate = std::make_shared<StreamGate>(std::chrono::seconds(3));
  CHECK(gate->hold(reinterpret_cast<cudaStream_t>(request->producer_stream)) == cudaSuccess,
        "hold the producer stream");
  CHECK(gate->wait_entered(), "the producer stream reached the gate");
  auto const status = real(context, geometry, request, out, stats, diagnostic);
  std::lock_guard<std::mutex> lock(g_mutex);
  ++g_relabels;
  g_gate = std::move(gate);
  return status;
}

extern "C" void cugeo_geometry_cuda_geometry_release(cugeo_geometry_cuda_geometry* geometry) {
  using Release = void (*)(cugeo_geometry_cuda_geometry*);
  static auto const real = cugeo::geometry::cuda::test_support::next_symbol<Release>("cugeo_geometry_cuda_geometry_release");
  std::shared_ptr<StreamGate> gate;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    gate = std::move(g_gate);
  }
  real(geometry);
  if (!gate) return;
  std::lock_guard<std::mutex> lock(g_mutex);
  ++g_released_held;
  if (!gate->held() || gate->expired()) ++g_waited;
  gate->open();
}

namespace {

constexpr std::uint32_t kOutId = 501;
constexpr std::uint32_t kOutX = 502;
constexpr std::uint32_t kOutY = 503;

void build(StageProgramBuilder& b) {
  auto const trips =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup =
      sb::geom_from_wkb(b, b.field_in(trips, trip::kPickupWkb), sb::kPointFamily);
  auto const relabeled = [&] {
    auto const type = sb::geometry(sb::kPointFamily, b.occurrence_type(pickup).nullable);
    auto const centroid = b.call("spatial:centroid", "planar_geometry", {pickup}, type);
    auto const web = b.call("spatial:set_srid", "geometry_srid_literal",
                            {centroid, b.literal(sb::int32(false), true, 3857)}, type);
    return b.call("spatial:set_srid", "geometry_srid_literal",
                  {web, b.literal(sb::int32(false), true, 4326)}, type);
  };
  b.result(b.project(trips,
                     {b.field_in(trips, trip::kId), sb::st_x(b, relabeled()),
                      sb::st_y(b, relabeled())},
                     {{kOutId, "id", sb::int64(false)},
                      {kOutX, "x", sb::float64(true)},
                      {kOutY, "y", sb::float64(true)}}));
}

struct ModelRow final {
  std::optional<double> x;
  std::optional<double> y;
};

std::map<std::int64_t, ModelRow> model() {
  std::map<std::int64_t, ModelRow> rows;
  for (std::size_t r = 0; r < oracle::kTripRows; ++r) {
    rows[*oracle::kTripId[r]] = {wkb_point_ordinate(oracle::kTripPickupWkb[r], 0),
                                 wkb_point_ordinate(oracle::kTripPickupWkb[r], 1)};
  }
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

void check_model(char const* label, Run const& run) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", label, run.status,
        run.message.c_str());
  auto const& result = *run.result;
  auto const want = model();
  CHECK(result.columns.size() == 3, "[%s] %zu columns", label, result.columns.size());
  CHECK(result.rows == want.size(), "[%s] %llu rows, want %zu", label,
        static_cast<unsigned long long>(result.rows), want.size());
  for (std::size_t r = 0; r < result.rows; ++r) {
    auto const cell = [&](std::size_t c) -> std::optional<double> {
      auto const& column = result.columns[c];
      if (!column.valid(r)) return std::nullopt;
      return column.fixed<double>(r);
    };
    auto const id = result.columns[0].integer(r);
    auto const found = want.find(id);
    CHECK(found != want.end(), "[%s] trip %lld unknown", label, static_cast<long long>(id));
    same_bits(label, id, "x", cell(1), found->second.x);
    same_bits(label, id, "y", cell(2), found->second.y);
  }
}

struct Tables final {
  cugeo_geometry_cudf_table* whole{};
  Chunks chunks;
};

void released_without_waiting(Executor& ex, Tables& t) {
  for (auto const streamed : {false, true}) {
    auto const label = streamed ? "streamed" : "resident";
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      g_relabels = g_released_held = g_waited = 0;
    }
    StageProgramBuilder b;
    build(b);
    check_model(label, ex.run(b, {{sb::kTrip, t.whole}}, streamed ? &t.chunks : nullptr));
    std::lock_guard<std::mutex> lock(g_mutex);
    CHECK(g_relabels > 0, "[%s] the program ran no relabel", label);
    CHECK(g_released_held == g_relabels, "[%s] %d relabels, %d followed by a release", label,
          g_relabels, g_released_held);
    CHECK(g_waited == 0, "[%s] %d of %d operand releases waited for the held copy", label,
          g_waited, g_released_held);
    std::printf("[%s] %d relabels, each operand released while its copy was pending\n", label,
                g_relabels);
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
    sections("released", [&] { released_without_waiting(executor, tables); });
  }
  sections.finish();
  cugeo_geometry_cudf_table_release(tables.whole);
  for (auto* table : tables.chunks.tables) cugeo_geometry_cudf_table_release(table);
  std::printf("live ST_SetSRID operand release (host WKB model): %d checks PASS\n", g_checks);
  return 0;
}
