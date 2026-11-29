// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The release of an execution's retained WKB exports when its input retires,
// through cugeo_geometry_cudf_execute_streamed: READ points -> PROJECT (id,
// ST_AsBinary(ST_GeomFromWKB(wkb))) -> RESULT over a chunk stream of 1 then 64
// Point rows. The producer of the second chunk finds the SDK context charged
// with no more than before the execution: what the first chunk's exports held
// is released when that chunk retires, before the producer runs and decodes
// its rows into the same context. Every row's WKB equals its input's bytes.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

constexpr char const* kPoints = "points";
constexpr char const* kPointRows = "point_rows";
constexpr std::uint32_t kId = 1;
constexpr std::uint32_t kWkb = 2;
constexpr std::uint32_t kOutId = 11;
constexpr std::uint32_t kOutWkb = 12;
constexpr std::uint64_t kBounds[] = {0, 1, 65};
constexpr std::uint64_t kRows = 65;

// Little-endian ISO WKB of POINT(row, -row).
std::vector<std::uint8_t> point_wkb(std::uint64_t row) {
  std::vector<std::uint8_t> wkb{1, 1, 0, 0, 0};
  for (double const coordinate : {static_cast<double>(row), -static_cast<double>(row)}) {
    std::uint8_t bytes[sizeof(double)];
    std::memcpy(bytes, &coordinate, sizeof(double));
    wkb.insert(wkb.end(), bytes, bytes + sizeof(double));
  }
  return wkb;
}

std::string hex(std::vector<std::uint8_t> const& bytes) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string text;
  for (auto const byte : bytes) {
    text.push_back(kDigits[byte >> 4]);
    text.push_back(kDigits[byte & 15]);
  }
  return text;
}

cugeo_geometry_cudf_table* import_points(Context const& context, std::uint64_t first, std::uint64_t last) {
  std::vector<std::optional<std::int64_t>> ids;
  std::vector<std::string> texts;
  for (auto row = first; row < last; ++row) {
    ids.emplace_back(static_cast<std::int64_t>(row));
    texts.push_back(hex(point_wkb(row)));
  }
  std::vector<char const*> rows;
  for (auto const& text : texts) rows.push_back(text.c_str());
  TableImport table(context, last - first);
  table.fixed<std::int64_t>(kId, "id", sb::int64(false), ids);
  table.geometry(kWkb, "wkb", false, decode_wkb(context, rows, CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(kPoints, kPointRows);
}

void build(StageProgramBuilder& b) {
  auto const relation =
      b.read(kPoints, kPointRows, {{kId, "id", sb::int64(false)}, {kWkb, "wkb", sb::binary(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const geometry = sb::geom_from_wkb(b, b.field_in(relation, kWkb), sb::kPointFamily);
  auto const written = b.call("spatial:as_binary", "geometry", {geometry}, sb::binary(false));
  b.result(b.project(relation, {b.field_in(relation, kId), written},
                     {{kOutId, "id", sb::int64(false)}, {kOutWkb, "wkb", sb::binary(false)}}));
}

// Chunk 0 is `first_chunk`; each later chunk is decoded by its producer, and
// `charged` records the SDK bytes owned when the producer is called, before
// it decodes.
Chunks producer(Context const& context, cugeo_geometry_cudf_table* first_chunk,
                std::vector<std::uint64_t>& charged) {
  Chunks chunks;
  chunks.input_id = kPoints;
  chunks.total_rows = kRows;
  chunks.tables.assign(std::size(kBounds) - 1, nullptr);
  chunks.tables.front() = first_chunk;
  chunks.firsts.assign(std::begin(kBounds), std::end(kBounds) - 1);
  chunks.loader = [&context, &charged](std::size_t index, std::uint64_t* first) {
    charged.push_back(context.spatial_owned_bytes());
    *first = kBounds[index];
    return import_points(context, kBounds[index], kBounds[index + 1]);
  };
  return chunks;
}

void expect_rows(Run const& run) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "status %d %s", run.status, run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.rows == kRows && result.columns.size() == 2, "%llu rows, %zu columns",
        static_cast<unsigned long long>(result.rows), result.columns.size());
  auto const& wkb = result.columns[1];
  for (std::size_t r = 0; r < result.rows; ++r) {
    auto const row = static_cast<std::uint64_t>(result.columns[0].integer(r));
    auto const want = point_wkb(row);
    auto const begin = static_cast<std::size_t>(wkb.offsets.at(r));
    auto const end = static_cast<std::size_t>(wkb.offsets.at(r + 1));
    CHECK(std::vector<std::uint8_t>(wkb.chars.begin() + begin, wkb.chars.begin() + end) == want,
          "row %llu: WKB differs from its input", static_cast<unsigned long long>(row));
  }
}

void expect_released(std::vector<std::uint64_t> const& charged, std::uint64_t before) {
  ++g_checks;
  CHECK(charged.size() == std::size(kBounds) - 2, "%zu producer calls", charged.size());
  for (std::size_t i = 0; i < charged.size(); ++i) {
    CHECK(charged[i] == before,
          "producer call %zu: the SDK context owns %llu bytes, %llu before the execution", i,
          static_cast<unsigned long long>(charged[i]), static_cast<unsigned long long>(before));
  }
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  auto* const first_chunk = import_points(context, kBounds[0], kBounds[1]);
  {
    Executor executor{context};
    std::vector<std::uint64_t> charged;
    auto chunks = producer(context, first_chunk, charged);
    StageProgramBuilder b;
    build(b);
    auto const before = context.spatial_owned_bytes();
    auto const run = executor.run(b, {{kPoints, first_chunk}}, &chunks);
    expect_rows(run);
    expect_released(charged, before);
  }
  cugeo_geometry_cudf_table_release(first_chunk);
  std::printf("live stage streamed export release: %d checks PASS\n", g_checks);
  return 0;
}
