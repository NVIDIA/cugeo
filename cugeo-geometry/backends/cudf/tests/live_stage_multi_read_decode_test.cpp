// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Two Reads of one input, each decoding a different geometry column, on the
// GPU through the public C ABI, over the stage oracle's `trip` table (48
// Points: NULL and EMPTY in both columns) imported with only the decoded
// geometry of pickup_wkb and dropoff_wkb.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <vector>

namespace {

// The second Read's own field ids for the same source columns.
constexpr std::uint32_t kIdB = 301;
constexpr std::uint32_t kPickupB = 302;
constexpr std::uint32_t kDropoffB = 303;
constexpr std::uint32_t kOutIdA = 401;
constexpr std::uint32_t kOutA = 402;
constexpr std::uint32_t kOutIdB = 403;
constexpr std::uint32_t kOutB = 404;
constexpr std::uint32_t kResultId = 405;
constexpr std::uint32_t kResultA = 406;
constexpr std::uint32_t kResultB = 407;
constexpr std::int64_t kConstantTrip = 1003;

std::uint64_t read_a(StageProgramBuilder& b) {
  return b.read(sb::kTrip, sb::kTripRows,
                sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}));
}

std::uint64_t read_b(StageProgramBuilder& b) {
  return b.read(sb::kTrip, sb::kTripRows,
                {{kIdB, "id", sb::int64(false), trip::kId},
                 {kPickupB, "pickup_wkb", sb::binary(true), trip::kPickupWkb},
                 {kDropoffB, "dropoff_wkb", sb::binary(true), trip::kDropoffWkb}});
}

std::uint64_t pickup(StageProgramBuilder& b, std::uint64_t a) {
  return sb::geom_from_wkb(b, b.field_in(a, trip::kPickupWkb), sb::kPointFamily);
}

std::uint64_t dropoff(StageProgramBuilder& b, std::uint64_t r) {
  return sb::geom_from_wkb(b, b.field_in(r, kDropoffB), sb::kPointFamily);
}

std::uint64_t join_ids(StageProgramBuilder& b, std::uint64_t left, std::uint64_t right) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  return b.join(left, right,
                sb::compare(b, "core:equal", "int64",
                            {b.field_in(left, kOutIdA), b.field_in(right, kOutIdB)}),
                CUGEO_GEOMETRY_CUDF_JOIN_INNER);
}

void result_of(StageProgramBuilder& b, std::uint64_t input) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(input,
                     {b.field_in(input, kOutIdA), b.field_in(input, kOutA),
                      b.field_in(input, kOutB)},
                     {{kResultId, "id", sb::int64(false)},
                      {kResultA, "a", sb::float64(true)},
                      {kResultB, "b", sb::float64(true)}}));
}

// A: [id, ST_X(pickup)], B: [id, ST_Y(dropoff)], joined on id.
void build_ordinates(StageProgramBuilder& b) {
  auto const a = read_a(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const left = b.project(a, {b.field_in(a, trip::kId), sb::st_x(b, pickup(b, a))},
                              {{kOutIdA, "id", sb::int64(false)}, {kOutA, "x", sb::float64(true)}});
  auto const r = read_b(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const right =
      b.project(r, {b.field_in(r, kIdB), sb::st_y(b, dropoff(b, r))},
                {{kOutIdB, "id", sb::int64(false)}, {kOutB, "y", sb::float64(true)}});
  auto const joined = join_ids(b, left, right);
  result_of(b, joined);
}

// A: [id, pickup], B: [id, dropoff] as geometry, joined on id, then
// ST_X(pickup) and ST_Y(dropoff) of each pair.
void build_geometry_through_join(StageProgramBuilder& b) {
  auto const a = read_a(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const p = pickup(b, a);
  auto const left = b.project(a, {b.field_in(a, trip::kId), p},
                              {{kOutIdA, "id", sb::int64(false)},
                               {kOutA, "pickup", b.occurrence_type(p)}});
  auto const r = read_b(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const d = dropoff(b, r);
  auto const right = b.project(r, {b.field_in(r, kIdB), d},
                               {{kOutIdB, "id", sb::int64(false)},
                                {kOutB, "dropoff", b.occurrence_type(d)}});
  auto const joined = join_ids(b, left, right);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(joined,
                     {b.field_in(joined, kOutIdA), sb::st_x(b, b.field_in(joined, kOutA)),
                      sb::st_y(b, b.field_in(joined, kOutB))},
                     {{kResultId, "id", sb::int64(false)},
                      {kResultA, "a", sb::float64(true)},
                      {kResultB, "b", sb::float64(true)}}));
}

// A: [id, ST_X(pickup)] beside the one row of B (id = 1003): ST_Y(dropoff).
void build_constant_side(StageProgramBuilder& b) {
  auto const a = read_a(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const left = b.project(a, {b.field_in(a, trip::kId), sb::st_x(b, pickup(b, a))},
                              {{kOutIdA, "id", sb::int64(false)}, {kOutA, "x", sb::float64(true)}});
  auto const r = read_b(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const one = b.filter(
      r, sb::compare(b, "core:equal", "int64",
                     {b.field_in(r, kIdB), b.literal(sb::int64(false), true,
                                                     sb::signed_bits(kConstantTrip))}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const y = b.project(one, {sb::st_y(b, dropoff(b, one))}, {{kOutB, "y", sb::float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  auto const first = b.limit(y, 1);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const joined = b.constant_join(left, first);
  result_of(b, joined);
}


struct ModelRow final {
  std::optional<double> a;
  std::optional<double> b;
};

using Model = std::map<std::int64_t, ModelRow>;

std::size_t row_of(std::int64_t id) {
  for (std::size_t r = 0; r < oracle::kTripRows; ++r) {
    if (*oracle::kTripId[r] == id) return r;
  }
  CHECK(false, "trip %lld not in the fixture", static_cast<long long>(id));
  return 0;
}

Model pickup_x_dropoff_y() {
  Model model;
  for (std::size_t r = 0; r < oracle::kTripRows; ++r) {
    model[*oracle::kTripId[r]] = {wkb_point_ordinate(oracle::kTripPickupWkb[r], 0),
                                  wkb_point_ordinate(oracle::kTripDropoffWkb[r], 1)};
  }
  return model;
}

Model pickup_x_constant_dropoff_y() {
  auto const y = wkb_point_ordinate(oracle::kTripDropoffWkb[row_of(kConstantTrip)], 1);
  CHECK(y.has_value(), "the constant trip's dropoff is a non-empty Point");
  auto model = pickup_x_dropoff_y();
  for (auto& [id, row] : model) row.b = y;
  return model;
}

void same_bits(char const* label, std::int64_t id, char const* column,
               std::optional<double> got, std::optional<double> want) {
  CHECK(got.has_value() == want.has_value(), "[%s] trip %lld %s validity", label,
        static_cast<long long>(id), column);
  if (want.has_value()) {
    CHECK(std::bit_cast<std::uint64_t>(*got) == std::bit_cast<std::uint64_t>(*want),
          "[%s] trip %lld %s: %.17g, want %.17g", label, static_cast<long long>(id), column,
          *got, *want);
  }
}

void check_model(char const* label, Run const& run, Model const& model) {
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d %s", label, run.status,
        run.message.c_str());
  auto const& result = *run.result;
  CHECK(result.columns.size() == 3, "[%s] %zu columns", label, result.columns.size());
  CHECK(result.rows == model.size(), "[%s] %llu rows, want %zu", label,
        static_cast<unsigned long long>(result.rows), model.size());
  std::map<std::int64_t, ModelRow> got;
  for (std::size_t r = 0; r < result.rows; ++r) {
    auto const cell = [&](std::size_t c) -> std::optional<double> {
      auto const& column = result.columns[c];
      if (!column.valid(r)) return std::nullopt;
      return column.fixed<double>(r);
    };
    auto const id = result.columns[0].integer(r);
    CHECK(got.emplace(id, ModelRow{cell(1), cell(2)}).second, "[%s] trip %lld twice", label,
          static_cast<long long>(id));
  }
  for (auto const& [id, want] : model) {
    auto const found = got.find(id);
    CHECK(found != got.end(), "[%s] trip %lld missing", label, static_cast<long long>(id));
    same_bits(label, id, "pickup x", found->second.a, want.a);
    same_bits(label, id, "dropoff y", found->second.b, want.b);
  }
}

struct Tables final {
  cugeo_geometry_cudf_table* trip{};
};

Run execute(Executor& ex, Tables const& t, void (*build)(StageProgramBuilder&)) {
  StageProgramBuilder b;
  build(b);
  return ex.run(b, {{sb::kTrip, t.trip}});
}

void two_columns(Executor& ex, Tables& t) {
  check_model("ordinates", execute(ex, t, build_ordinates), pickup_x_dropoff_y());
  check_model("geometry_through_join", execute(ex, t, build_geometry_through_join),
              pickup_x_dropoff_y());
  check_model("constant_side", execute(ex, t, build_constant_side),
              pickup_x_constant_dropoff_y());
}


void checked_point_raw_reads(Executor& ex, Context const& context) {
  // fixtures/stage_oracle/collect/families/cases.json records XX000 for
  // mixed_dimensionality_error over these XY/XYZ members.
  std::vector<char const*> const members{
      "010100000000000000000000000000000000000000",
      "0101000080000000000000f03f000000000000f03f0000000000000040"};
  auto import = [&](std::size_t begin, std::size_t end) {
    TableImport table(context, end - begin);
    std::vector<std::uint8_t> payload;
    std::vector<std::int64_t> offsets{0};
    for (auto i = begin; i < end; ++i) {
      auto const row = unhex(members[i]);
      payload.insert(payload.end(), row->begin(), row->end());
      offsets.push_back(payload.size());
    }
    table.sliced_binary(1, "geometry", sb::binary(true), std::move(payload),
                         std::move(offsets), std::vector<std::uint8_t>(end - begin, 1));
    return table.import("members", "member_rows");
  };
  auto* whole = import(0, members.size());
  Chunks chunks;
  chunks.input_id = "members";
  chunks.total_rows = members.size();
  append_chunks(chunks, std::array<std::size_t, 3>{0, 1, members.size()}, import);
  for (bool raw_min : {true, false}) {
    for (bool top_k : {false, true}) {
      for (bool streamed : {false, true}) {
        StageProgramBuilder b;
        auto const input = b.read("members", "member_rows", {{1, "geometry", sb::binary(true)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        auto const raw = b.field_in(input, 1);
        auto const geometry = sb::geometry(
            CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON |
                CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING |
                CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION,
            true);
        auto const decoded = sb::geom_from_wkb(b, raw, geometry.families);
        std::vector<sb::AggSpec> aggregates{{AggKind::COLLECT, decoded, geometry}};
        std::vector<sb::FieldSpec> fields{{2, "collected", geometry}};
        if (raw_min) {
          aggregates.push_back({AggKind::MIN, raw, sb::binary(true)});
          fields.push_back({3, "raw_min", sb::binary(true)});
        } else {
          auto const second = b.call("spatial:geom_from_wkb", "binary_wkb_srid_literal",
                                      {b.field_in(input, 1), b.literal(sb::int32(false), true, 0)},
                                      geometry);
          aggregates.push_back({AggKind::COLLECT, second, geometry});
          fields.push_back({3, "collected2", geometry});
        }
        auto const grouped = b.aggregate(input, {}, aggregates, fields);
        // The AGGREGATE's VALUE terms admit its hull-members strategy.
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        std::uint64_t hulls[2]{};
        std::vector<std::uint64_t> items{sb::hull_area(b, b.field_in(grouped, 2), &hulls[0])};
        std::vector<sb::FieldSpec> outputs{{4, "area", sb::float64(true)}};
        items.push_back(raw_min ? b.field_in(grouped, 3)
                                : sb::hull_area(b, b.field_in(grouped, 3), &hulls[1]));
        outputs.push_back({5, "other", raw_min ? sb::binary(true) : sb::float64(true)});
        auto result = b.project(grouped, items, outputs);
        for (auto const hull : hulls) {
          if (hull != 0) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, grouped, hull);
        }
        if (top_k) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
          result = b.top_k(result, {{b.field_in(result, 4), true, false}}, 1);
        }
        b.result(result);
        b.set_backend_digest(context.backend);
        for (auto& record : b.semantics()) {
          if (record.kind == CUGEO_GEOMETRY_CUDF_RECORD_READ_FIELD) record.arguments[7] = CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY;
        }
        auto const run = ex.run(b, {{"members", whole}}, streamed ? &chunks : nullptr);
        CHECK(run.status == CUGEO_GEOMETRY_CUDF_GEOMETRY_EVALUATION_FAILED && !run.result.has_value(),
              "checked Point raw_min=%d top_k=%d streamed=%d: status %d %s", raw_min, top_k,
              streamed, run.status, run.message.c_str());
        ++g_checks;
      }
    }
  }
  for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(whole);
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Tables tables;
  tables.trip = import_trip(context, 0, oracle::kTripRows);
  {
    Executor executor{context};
    sections("two_columns", [&] { two_columns(executor, tables); });
    sections("checked_point_raw_reads", [&] { checked_point_raw_reads(executor, context); });
  }
  sections.finish();
  cugeo_geometry_cudf_table_release(tables.trip);
  std::printf("live multi-Read decode (host WKB model): %d checks PASS\n", g_checks);
  return 0;
}
