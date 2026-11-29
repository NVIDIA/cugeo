// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Result streams (cugeo_geometry_cudf_execute_result_stream) on the GPU, through the public
// C ABI.
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_vend_table.hpp"
#include "result_stream.hpp"

#include <cudf/utilities/pinned_memory.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace detail = cugeo::geometry::cudf::detail;

// The context the streams run on (Executor compiles against the same one).
cugeo_geometry_cudf_context* g_context{};

constexpr std::uint32_t kOutId = 1720;
constexpr std::uint32_t kOutLabel = 1721;
constexpr std::uint32_t kOutPickup = 1722;

// One stream's batches and its end.
struct Streamed final {
  cugeo_geometry_cudf_status create{CUGEO_GEOMETRY_CUDF_SUCCESS};
  cugeo_geometry_cudf_status status{CUGEO_GEOMETRY_CUDF_SUCCESS};  // the first failing next(), if any
  std::string message;
  std::vector<HostResult> batches;
  std::vector<cugeo_geometry_cudf_result_info> infos;
  std::vector<std::string> schemas;
  std::string stream_schema;  // cugeo_geometry_cudf_result_stream_export_arrow_schema before next()
  cugeo_geometry_cudf_result_stream_info info{};
  detail::ResultStreamTestHooks hooks;
  stage::StageRuntimeTestHooks runtime;
};

std::string schema_text(ArrowSchema const& schema) {
  std::string out = std::string{schema.format} + '|' + (schema.name ? schema.name : "") + '|' +
                    std::to_string(schema.flags) + '|';
  if (schema.metadata != nullptr) {
    auto const* at = schema.metadata;
    auto const read = [&] {
      std::int32_t value{};
      std::memcpy(&value, at, sizeof(value));
      at += sizeof(value);
      return value;
    };
    auto const pairs = read();
    for (std::int32_t p = 0; p < pairs; ++p) {
      auto const key_length = read();
      std::string const key{at, static_cast<std::size_t>(key_length)};
      at += key_length;
      auto const value_length = read();
      std::string const value{at, static_cast<std::size_t>(value_length)};
      at += value_length;
      // Each batch is a result of its own, with its own column identities.
      if (key.starts_with("spatial-cudf.column-owner") ||
          key.starts_with("spatial-cudf.column-version")) {
        continue;
      }
      out += key + '=' + value + ';';
    }
  }
  out += '(';
  for (std::int64_t c = 0; c < schema.n_children; ++c) out += schema_text(*schema.children[c]) + ',';
  return out + ')';
}

std::string stream_schema(cugeo_geometry_cudf_result_stream* stream,
                          cugeo_geometry_cudf_arrow_export_options const* options = nullptr) {
  ArrowSchema schema{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_export_arrow_schema(stream, options, &schema, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "stream schema export %s", diag.message);
  auto text = schema_text(schema);
  schema.release(&schema);
  return text;
}

std::string batch_schema(cugeo_geometry_cudf_result* batch,
                         cugeo_geometry_cudf_arrow_export_options const* options = nullptr) {
  ArrowSchema schema{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_export_arrow_schema(batch, options, &schema, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "batch schema export %s", diag.message);
  auto text = schema_text(schema);
  schema.release(&schema);
  return text;
}

cugeo_geometry_cudf_result_stream_info stream_info(cugeo_geometry_cudf_result_stream* stream) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_result_stream_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_get_info(stream, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "stream info %s",
        diag.message);
  return info;
}

cugeo_geometry_cudf_result_info result_info(cugeo_geometry_cudf_result* result) {
  auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_result_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_get_info(result, &info, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "result info");
  return info;
}

// How a test consumes a stream: `stop_after` batches then close (0: read to
// the end); `hold` keeps every batch until the end instead of releasing each
// after its copy.
struct Policy final {
  std::uint64_t chunk_read_limit{};
  std::uint64_t page_capacity{};
  std::uint64_t batch_rows{};
  std::uint64_t fail_batch{};
  std::size_t stop_after{};
  bool hold{};
  std::uint64_t out_of_memory_rows{};
  std::uint64_t failed_retirements{};
  std::function<void()> before_scalar_materialization{};
};

Streamed stream_program(Executor& ex, Program const& build, std::vector<Input> const& inputs,
                        Policy const& policy) {
  Streamed out;
  out.runtime.spatial_join_page_capacity = policy.page_capacity;
  out.runtime.before_scalar_materialization = policy.before_scalar_materialization;
  out.hooks.batch_rows = policy.batch_rows;
  out.hooks.fail_batch = policy.fail_batch;
  out.hooks.out_of_memory_rows = policy.out_of_memory_rows;
  out.hooks.failed_retirements = policy.failed_retirements;
  stage::set_stage_runtime_test_hooks(&out.runtime);
  detail::set_result_stream_test_hooks(&out.hooks);
  StageProgramBuilder b;
  build(b);
  auto const prepared = ex.prepare(b, inputs);
  CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "compile %s", prepared->message.c_str());
  cugeo_geometry_cudf_result_stream* stream{};
  auto diag = diagnostic();
  out.create = cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc,
                                           policy.chunk_read_limit, &stream, &diag);
  out.message = diag.message;
  CHECK((out.create == CUGEO_GEOMETRY_CUDF_SUCCESS) == (stream != nullptr), "stream handle");
  if (stream != nullptr) {
    out.stream_schema = stream_schema(stream);
    std::vector<cugeo_geometry_cudf_result*> held;
    for (;;) {
      cugeo_geometry_cudf_result* batch{};
      diag = diagnostic();
      auto const status = cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag);
      CHECK(diag.status == status, "next diagnostic status");
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        CHECK(batch == nullptr, "a failed next returns no batch");
        out.status = status;
        out.message = diag.message;
        break;
      }
      if (batch == nullptr) break;
      out.infos.push_back(result_info(batch));
      out.schemas.push_back(batch_schema(batch));
      out.batches.push_back(to_host(batch));
      if (policy.hold) {
        held.push_back(batch);
      } else {
        cugeo_geometry_cudf_result_release(batch);
      }
      if (policy.stop_after != 0 && out.batches.size() == policy.stop_after) break;
    }
    out.info = stream_info(stream);
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "close %s", diag.message);
    cugeo_geometry_cudf_result_stream_release(stream);
    for (auto* batch : held) cugeo_geometry_cudf_result_release(batch);
  }
  detail::set_result_stream_test_hooks(nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  return out;
}

// The batches as one result, row order kept.
HostResult concatenate(std::vector<HostResult> const& batches) {
  HostResult out;
  if (batches.empty()) return out;
  out.names = batches.front().names;
  out.columns.resize(batches.front().columns.size());
  for (std::size_t c = 0; c < out.columns.size(); ++c) {
    auto const& first = batches.front().columns[c];
    auto& column = out.columns[c];
    column.logical = first.logical;
    column.precision = first.precision;
    column.scale = first.scale;
    column.unit = first.unit;
    column.nullable = first.nullable;
  }
  for (auto const& batch : batches) {
    CHECK(batch.columns.size() == out.columns.size(), "batch arity");
    out.rows += batch.rows;
    for (std::size_t c = 0; c < out.columns.size(); ++c) {
      auto const& part = batch.columns[c];
      auto& column = out.columns[c];
      column.values.insert(column.values.end(), part.values.begin(), part.values.end());
      column.validity.insert(column.validity.end(), part.validity.begin(), part.validity.end());
      if (!part.offsets.empty()) {
        auto const base = static_cast<std::int64_t>(column.chars.size());
        for (std::size_t k = column.offsets.empty() ? 0 : 1; k < part.offsets.size(); ++k) {
          column.offsets.push_back(part.offsets[k] - part.offsets.front() + base);
        }
      }
      column.chars.insert(column.chars.end(), part.chars.begin(), part.chars.end());
    }
  }
  return out;
}

// One row's cells, exact bytes, offsets columns by their slice.
std::string row_cells(HostResult const& result, std::size_t row) {
  std::string out;
  for (auto const& column : result.columns) {
    if (!column.valid(row)) {
      out += "\x1e\x1f";
      continue;
    }
    if (!column.offsets.empty()) {
      out += column.text(row);
    } else {
      auto const width = column.values.size() / result.rows;
      out.append(reinterpret_cast<char const*>(column.values.data() + row * width), width);
    }
    out += '\x1f';
  }
  return out;
}

void expect_same_bag(std::string const& check, HostResult const& a, HostResult const& b) {
  ++g_checks;
  CHECK(a.rows == b.rows, "[%s] rows %llu vs %llu", check.c_str(),
        static_cast<unsigned long long>(a.rows), static_cast<unsigned long long>(b.rows));
  std::vector<std::string> left;
  std::vector<std::string> right;
  for (std::size_t r = 0; r < a.rows; ++r) {
    left.push_back(row_cells(a, r));
    right.push_back(row_cells(b, r));
  }
  std::sort(left.begin(), left.end());
  std::sort(right.begin(), right.end());
  CHECK(left == right, "[%s] row bags differ", check.c_str());
}

// The stream's invariants: every batch has the stream's schema and at least
// one row (a single zero-row batch for an empty result), each fits
// chunk_read_limit unless it holds one row, and the counters add up.
void expect_batches(std::string const& check, Streamed const& s, std::uint64_t limit) {
  ++g_checks;
  CHECK(s.create == CUGEO_GEOMETRY_CUDF_SUCCESS && s.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] status %d/%d %s",
        check.c_str(), s.create, s.status, s.message.c_str());
  CHECK(!s.batches.empty(), "[%s] no batch", check.c_str());
  std::uint64_t rows = 0;
  for (std::size_t i = 0; i < s.batches.size(); ++i) {
    CHECK(s.schemas[i] == s.stream_schema, "[%s] batch %zu schema %s vs the stream's %s",
          check.c_str(), i, s.schemas[i].c_str(), s.stream_schema.c_str());
    CHECK(s.batches[i].rows != 0 || s.batches.size() == 1, "[%s] empty batch %zu",
          check.c_str(), i);
    CHECK(limit == 0 || s.batches[i].rows <= 1 || s.infos[i].retained_device_bytes <= limit,
          "[%s] batch %zu holds %llu bytes over the limit %llu", check.c_str(), i,
          static_cast<unsigned long long>(s.infos[i].retained_device_bytes),
          static_cast<unsigned long long>(limit));
    rows += s.batches[i].rows;
  }
  CHECK(s.info.published_batches == s.batches.size() && s.info.published_rows == rows,
        "[%s] published %llu batches %llu rows, read %zu batches %llu rows", check.c_str(),
        static_cast<unsigned long long>(s.info.published_batches),
        static_cast<unsigned long long>(s.info.published_rows), s.batches.size(),
        static_cast<unsigned long long>(rows));
  CHECK(s.info.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_ENDED, "[%s] state %u", check.c_str(), s.info.state);
}

Run as_run(Streamed const& s) {
  Run run{s.create != CUGEO_GEOMETRY_CUDF_SUCCESS ? s.create : s.status, s.message, std::nullopt};
  if (run.status == CUGEO_GEOMETRY_CUDF_SUCCESS) run.result = concatenate(s.batches);
  return run;
}

struct Fixture final {
  Executor ex;
  Tables t;
  cugeo_geometry_cudf_table* vend{};
};

// trip LEFT JOIN zone ON Within(pickup, boundary) AND zone_id <> 5: the
// rows of lj_point_pairs (31 of 48 null-extended), and the pickup when
// `pickup`.
Program point_pairs(bool pickup, bool sorted) {
  return [pickup, sorted](StageProgramBuilder& b) {
    auto const trips = all_trips(b);
    auto const zones = all_zones(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::and_(
        b, sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips), boundary_of(b, zones)),
        sb::not_(b, sb::compare(b, "core:equal", "int64",
                                {b.field_in(zones, zone::kZoneId),
                                 b.literal(sb::int64(false), true, sb::signed_bits(5))})));
    auto joined = b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    if (sorted) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      joined = b.sort(joined, {{b.field_in(joined, trip::kId), true, false},
                               {b.field_in(joined, zone::kZoneId), false, true}});
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> items{b.field_in(joined, trip::kId),
                                     b.field_in(joined, zone::kZoneId)};
    std::vector<sb::FieldSpec> outputs{{kOutTripId, "id", sb::int64(false)},
                                       {kOutZoneId, "zone_id", sb::int64(true)}};
    if (pickup) {
      auto const g = pickup_of(b, joined);
      items.push_back(g);
      outputs.push_back({kOutPickup, "pickup", b.occurrence_type(g)});
    }
    b.result(b.project(joined, items, outputs));
  };
}

// SELECT t.id, v.label FROM trip t [LEFT] JOIN vend v ON `on`.
Program trip_vend(std::string const& on, std::uint64_t join_kind) {
  return [on, join_kind](StageProgramBuilder& b) {
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({trip::kId, trip::kVendor, trip::kPassengers}));
    auto const vend = vend_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const condition =
        on == "equal" ? sb::compare(b, "core:equal", "text_binary",
                                    {b.field_in(trips, trip::kVendor), b.field_in(vend, kVendVendor)})
                      : b.call("core:not_distinct", "text_binary",
                               {b.field_in(trips, trip::kVendor), b.field_in(vend, kVendVendor)},
                               sb::boolean(false));
    auto const joined = b.join(trips, vend, condition, join_kind);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined, {b.field_in(joined, trip::kId), b.field_in(joined, kVendLabel)},
                       {{kOutId, "id", sb::int64(false)},
                        {kOutLabel, "label", sb::text(join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT)}}));
  };
}

std::vector<Input> join_inputs(Fixture& f) {
  return {{sb::kZone, f.t.zone}, {sb::kTrip, f.t.trip}};
}
std::vector<Input> vend_inputs(Fixture& f) {
  return {{sb::kTrip, f.t.trip}, {kVend, f.vend}};
}

// Each oracle program streamed at page capacities 0 (budget), 1 and 3 and
// chunk_read_limit 0 and 1 (one row per batch): the concatenated batches
// equal the oracle's bag; at capacity 1 the first batch comes before the
// join's last page.
void oracle_bags(Fixture& f) {
  struct Case final {
    char const* name;
    Program build;
    bool vend;
  };
  std::vector<Case> const cases{
      {"lj_point_pairs", point_pairs(false, false), false},
      {"ej_text", trip_vend("equal", CUGEO_GEOMETRY_CUDF_JOIN_INNER), true},
      {"ej_left_text", trip_vend("equal", CUGEO_GEOMETRY_CUDF_JOIN_LEFT), true},
      {"ej_ndf_text", trip_vend("not_distinct", CUGEO_GEOMETRY_CUDF_JOIN_INNER), true},
  };
  for (auto const& c : cases) {
    for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3}}) {
      for (auto const limit : {std::uint64_t{0}, std::uint64_t{1}}) {
        auto const check = std::string{c.name} + " capacity " + std::to_string(capacity) +
                           " limit " + std::to_string(limit);
        auto const s = stream_program(f.ex, c.build, c.vend ? vend_inputs(f) : join_inputs(f),
                                      {limit, capacity});
        expect_batches(check, s, limit);
        compare_or_status(check, as_run(s), find_case(c.name));
        if (limit == 1) {
          for (auto const& batch : s.batches) {
            CHECK(batch.rows == 1, "[%s] a 1-byte limit gives one row per batch", check.c_str());
          }
        }
        if (capacity == 1) {
          CHECK(s.batches.size() > 1 && s.hooks.join_pages_at_first_batch < s.hooks.join_pages,
                "[%s] first batch at page %llu of %llu, %zu batches", check.c_str(),
                static_cast<unsigned long long>(s.hooks.join_pages_at_first_batch),
                static_cast<unsigned long long>(s.hooks.join_pages), s.batches.size());
        }
      }
    }
  }
}

// The same LEFT pairs through SORT (id DESC, zone_id ASC NULLS FIRST, a
// total order of these rows): the oracle's bag, in that order, in batches of
// 5 rows and under a 64-byte limit.
void sorted_sequence(Fixture& f) {
  for (auto const& policy : {Policy{0, 1, 5}, Policy{64, 0, 0}, Policy{}}) {
    auto const check = "sorted pairs limit " + std::to_string(policy.chunk_read_limit) +
                       " batch rows " + std::to_string(policy.batch_rows);
    auto const s = stream_program(f.ex, point_pairs(false, true), join_inputs(f), policy);
    expect_batches(check, s, policy.chunk_read_limit);
    auto const run = as_run(s);
    compare_or_status(check, run, find_case("lj_point_pairs"));
    auto const& rows = *run.result;
    auto const& id = rows.columns[0];
    auto const& zone_id = rows.columns[1];
    for (std::size_t r = 1; r < rows.rows; ++r) {
      auto const a = id.integer(r - 1);
      auto const b = id.integer(r);
      auto const ordered = a > b || (a == b && (!zone_id.valid(r - 1) ||
                                                (zone_id.valid(r) &&
                                                 zone_id.integer(r - 1) < zone_id.integer(r))));
      CHECK(ordered, "[%s] row %zu out of order", check.c_str(), r);
    }
    CHECK(policy.batch_rows == 0 || s.batches.size() == (rows.rows + 4) / 5,
          "[%s] %zu batches", check.c_str(), s.batches.size());
    ++g_checks;
  }
}

// (id, zone_id, pickup): the geometry column streamed equals cugeo_geometry_cudf_execute's.
void geometry_column(Fixture& f) {
  StageProgramBuilder b;
  point_pairs(true, false)(b);
  auto const whole = f.ex.run(b, join_inputs(f));
  CHECK(whole.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "geometry pairs execute %d %s", whole.status,
        whole.message.c_str());
  for (auto const capacity : {std::uint64_t{0}, std::uint64_t{1}}) {
    for (auto const limit : {std::uint64_t{0}, std::uint64_t{200}}) {
      auto const check = "geometry pairs capacity " + std::to_string(capacity) + " limit " +
                         std::to_string(limit);
      auto const s = stream_program(f.ex, point_pairs(true, false), join_inputs(f),
                                    {limit, capacity});
      expect_batches(check, s, limit);
      expect_same_bag(check, concatenate(s.batches), *whole.result);
      CHECK(capacity == 0 || s.batches.size() > 1, "[%s] one batch", check.c_str());
    }
  }
}

// No trip row matches: one zero-row batch, then the end.
void empty_result(Fixture& f) {
  auto const build = [](StageProgramBuilder& b) {
    auto const trips = all_trips(b);
    auto const zones = all_zones(b);
    auto const none = id_filter(b, trips, trip::kId, {0});
    auto const joined = within_join(b, none, zones);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined, {b.field_in(joined, trip::kId)},
                       {{kOutTripId, "id", sb::int64(false)}}));
  };
  auto const s = stream_program(f.ex, build, join_inputs(f), {});
  expect_batches("empty result", s, 0);
  CHECK(s.batches.size() == 1 && s.batches.front().rows == 0, "empty result: %zu batches",
        s.batches.size());
}

void existence_close(Fixture& f, Context const& context, bool anti) {
  for (auto const regions : {false, true}) {
    Program const build = [=](StageProgramBuilder& b) {
      auto trips = b.read(sb::kTrip, sb::kTripRows,
                                sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kVendor,
                                                 trip::kPassengers}));
      if (anti && regions) trips = id_filter(b, trips, trip::kId, {1000, 1043});
      auto const zones = all_zones(b);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const on = sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                            boundary_of(b, zones));
      auto const kept = b.join(regions ? zones : trips, regions ? trips : zones, on,
                                anti ? CUGEO_GEOMETRY_CUDF_JOIN_ANTI : CUGEO_GEOMETRY_CUDF_JOIN_SEMI);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      std::vector<std::uint64_t> items{
          b.field_in(kept, regions ? zone::kZoneId : trip::kId),
          b.field_in(kept, regions ? zone::kName : trip::kVendor)};
      std::vector<sb::FieldSpec> fields{{kOutId, "id", sb::int64(false)},
                                         {kOutLabel, "payload", sb::text(!regions)}};
      if (!regions) {
        items.push_back(b.field_in(kept, trip::kPassengers));
        fields.push_back({kOutLabel + 10, "passengers", sb::int32(true)});
      }
      b.result(b.project(kept, std::move(items), std::move(fields)));
    };
    auto const& expected = find_case(anti ? (regions ? "sj_exists_anti_final_chunk" : "sj_exists_anti_point_within")
                                         : (regions ? "sj_exists_semi_region_within"
                                                    : "sj_exists_semi_point_within"));
    auto const full = stream_program(f.ex, build, join_inputs(f), {0, 1, 1});
    expect_batches("EXISTS result stream", full, 0);
    compare_or_status("EXISTS result stream", as_run(full), expected);
    CHECK(full.runtime.spatial_join_existence_runs != 0, "result stream did not consume EXISTS");
    auto const baseline = context.spatial_owned_bytes();
    stage::StageRuntimeTestHooks runtime;
    runtime.spatial_join_page_capacity = 1;
    stage::set_stage_runtime_test_hooks(&runtime);
    StageProgramBuilder b;
    build(b);
    auto const prepared = f.ex.prepare(b, join_inputs(f));
    CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "compile filtering result stream");
    cugeo_geometry_cudf_result_stream* stream{};
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc, 0,
                                      &stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "create filtering stream");
    cugeo_geometry_cudf_result* first{};
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &first, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS && first != nullptr,
          "first filtering batch");
    CHECK(expected.rows > 1 && stream_info(stream).state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_OPEN,
          "filtering stream did not leave output to cancel");
    CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "close filtering stream");
    CHECK(stream_info(stream).state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_CLOSED, "filtering stream not closed");
    cugeo_geometry_cudf_result* again{};
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &again, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
              again == nullptr, "closed filtering stream accepted next");
    // A published batch remains readable after its stream closes (api.h).
    auto const held = to_host(first);
    CHECK(held.rows != 0 && held.columns.size() == std::strlen(expected.types),
          "closed filtering batch lost its rows or schema");
    std::vector<bool> consumed(expected.rows);
    for (std::size_t row = 0; row < held.rows; ++row) {
      bool found = false;
      for (std::size_t at = 0; at < expected.rows && !found; ++at) {
        if (consumed[at]) continue;
        bool same = true;
        for (std::size_t c = 0; c < held.columns.size(); ++c) {
          auto const* cell = expected.cells[at * held.columns.size() + c];
          same = same && native_cell(held.columns[c], row, expected.types[c]) ==
                             (cell == nullptr ? "\x1e" : cell);
        }
        if (same) { found = true; consumed[at] = true; }
      }
      CHECK(found, "closed filtering stream batch differs from the PostGIS row bag");
    }
    cugeo_geometry_cudf_result_release(first);
    cugeo_geometry_cudf_result_stream_release(stream);
    stage::set_stage_runtime_test_hooks(nullptr);
    CHECK(context.spatial_owned_bytes() == baseline, "closed filtering stream retained SDK bytes");
    ++g_checks;
  }
}

// A RESULT that reads an AGGREGATE is not a stream: refused before any device
// work, and cugeo_geometry_cudf_execute still runs it.
void refusal(Fixture& f) {
  auto const build = [](StageProgramBuilder& b) {
    auto const joined = within_join(b, all_trips(b), all_zones(b));
    b.result(grouped_count(b, joined));
  };
  auto const s = stream_program(f.ex, build, join_inputs(f), {});
  CHECK(s.create == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "aggregate stream status %d %s", s.create,
        s.message.c_str());
  CHECK(s.runtime.spatial_join_runs == 0 && s.runtime.chunks == 0,
        "refused after device work");
  StageProgramBuilder b;
  build(b);
  CHECK(f.ex.run(b, join_inputs(f)).status == CUGEO_GEOMETRY_CUDF_SUCCESS, "aggregate execute");
  ++g_checks;
}

void parameter_payload_lifetime(Fixture& f) {
  StageProgramBuilder b;
  auto const trips = b.read(sb::kTrip, sb::kTripRows,
                            sb::trip_fields({trip::kId, trip::kVendor}));
  auto const vend = vend_read(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const condition = sb::compare(
      b, "core:equal", "text_binary",
      {b.field_in(trips, trip::kVendor), b.field_in(vend, kVendVendor)});
  auto const joined = b.join(trips, vend, condition, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const type = sb::text(true);
  b.result(b.project(joined, {b.field_in(joined, trip::kId), b.parameter("bound", type)},
                     {{kOutTripId, "id", sb::int64(false)}, {kOutLabel, "bound", type}}));
  auto prepared = f.ex.prepare(b, vend_inputs(f));
  CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "parameter program %s", prepared->message.c_str());
  detail::ResultStreamTestHooks hooks;
  hooks.batch_rows = 1;
  detail::set_result_stream_test_hooks(&hooks);
  std::vector<std::pair<cugeo_geometry_cudf_result_stream*, std::optional<std::string>>> streams;
  std::vector<std::optional<std::string>> const values{
      "caller bytes", "", std::nullopt, "changed\tvalue", "UTF-8 λ", "caller bytes", ""};
  for (auto const& expected : values) {
    std::string name = "bound";
    std::string text = expected.value_or("");
    auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
    value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    value.nullable = 1;
    value.valid = expected.has_value();
    value.type_digest = sb::type_digest(type);
    value.name = {reinterpret_cast<std::uint8_t const*>(name.data()), name.size()};
    if (!text.empty()) {
      value.text = {reinterpret_cast<std::uint8_t const*>(text.data()), text.size()};
    }
    prepared->desc.parameter_count = 1;
    prepared->desc.parameters = &value;
    prepared->desc.result_version = next_identity();
    prepared->desc.result_owner = next_identity();
    prepared->desc.result_row_domain_version = next_identity();
    prepared->desc.result_row_domain_owner = next_identity();
    auto diag = diagnostic();
    cugeo_geometry_cudf_result_stream* stream{};
    CHECK(cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc,
                                      1, &stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "parameter stream admission %s", diag.message);
    streams.emplace_back(stream, expected);
    std::fill(name.begin(), name.end(), 'x');
    std::fill(text.begin(), text.end(), 'x');
    value = {};
  }
  prepared.reset();
  auto const& oracle = find_case("ej_text");
  for (auto const& [stream, expected] : streams) {
    std::vector<cugeo_geometry_cudf_result*> held;
    for (;;) {
      cugeo_geometry_cudf_result* batch{};
      auto diag = diagnostic();
      CHECK(cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
            "parameter next %s", diag.message);
      if (batch == nullptr) break;
      held.push_back(batch);
    }
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "parameter close %s", diag.message);
    cugeo_geometry_cudf_result_stream_release(stream);
    using Row = std::pair<std::string, std::optional<std::string>>;
    std::vector<Row> actual;
    std::vector<Row> model;
    for (auto* batch : held) {
      auto const host = to_host(batch);
      CHECK(host.columns.size() == 2 && host.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
                host.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT,
            "parameter result schema");
      for (std::size_t row = 0; row < host.rows; ++row) {
        actual.emplace_back(std::to_string(host.columns[0].integer(row)),
                            host.columns[1].valid(row)
                                ? std::optional{host.columns[1].text(row)} : std::nullopt);
      }
      cugeo_geometry_cudf_result_release(batch);
    }
    for (std::size_t row = 0; row < oracle.rows; ++row) {
      model.emplace_back(oracle.cells[row * 2], expected);
    }
    std::sort(actual.begin(), actual.end());
    std::sort(model.begin(), model.end());
    CHECK(actual == model, "parameter rows after caller/program/stream release");
    ++g_checks;
  }
  detail::set_result_stream_test_hooks(nullptr);
}

// Held batches count until released; closing early cancels the join (fewer
// pages than the full run) and keeps the batches read; a failure building the
// second batch fails the stream for good after one published batch.
void batch_handling(Fixture& f) {
  parameter_payload_lifetime(f);
  auto const build = point_pairs(true, false);
  auto const full = stream_program(f.ex, build, join_inputs(f), {0, 1});
  expect_batches("full", full, 0);
  {
    auto const s = stream_program(f.ex, build, join_inputs(f), {0, 1, 0, 0, 0, true});
    expect_batches("delayed release", s, 0);
    std::uint64_t bytes = 0;
    for (auto const& info : s.infos) bytes += info.retained_device_bytes;
    CHECK(s.info.held_batches == s.batches.size() && s.info.held_device_bytes == bytes,
          "held %llu batches %llu bytes, want %zu and %llu",
          static_cast<unsigned long long>(s.info.held_batches),
          static_cast<unsigned long long>(s.info.held_device_bytes), s.batches.size(),
          static_cast<unsigned long long>(bytes));
    expect_same_bag("delayed release", concatenate(s.batches), concatenate(full.batches));
  }
  {
    auto const s = stream_program(f.ex, build, join_inputs(f), {0, 1, 0, 0, 2});
    CHECK(s.status == CUGEO_GEOMETRY_CUDF_SUCCESS && s.batches.size() == 2, "early close read %zu",
          s.batches.size());
    CHECK(s.info.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_OPEN && s.info.published_batches == 2,
          "early close state %u", s.info.state);
    CHECK(s.hooks.join_pages < full.hooks.join_pages, "early close ran %llu of %llu pages",
          static_cast<unsigned long long>(s.hooks.join_pages),
          static_cast<unsigned long long>(full.hooks.join_pages));
  }
  {
    detail::ResultStreamTestHooks hooks;
    hooks.fail_batch = 2;
    stage::StageRuntimeTestHooks runtime;
    runtime.spatial_join_page_capacity = 1;
    stage::set_stage_runtime_test_hooks(&runtime);
    detail::set_result_stream_test_hooks(&hooks);
    StageProgramBuilder b;
    build(b);
    auto const prepared = f.ex.prepare(b, join_inputs(f));
    cugeo_geometry_cudf_result_stream* stream{};
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc, 0, &stream,
                                      &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "create %s", diag.message);
    cugeo_geometry_cudf_result* first{};
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &first, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS && first != nullptr,
          "first batch");
    auto const rows = result_info(first).row_count;
    for (int attempt = 0; attempt < 3; ++attempt) {
      cugeo_geometry_cudf_result* batch{};
      diag = diagnostic();
      auto const status = cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag);
      CHECK(status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE && batch == nullptr,
            "failed batch attempt %d: status %d %s", attempt, status, diag.message);
    }
    auto const info = stream_info(stream);
    CHECK(info.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_FAILED && info.error == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE &&
              info.published_batches == 1 && info.published_rows == rows,
          "failed stream state %u error %d batches %llu", info.state, info.error,
          static_cast<unsigned long long>(info.published_batches));
    auto const host = to_host(first);
    CHECK(host.rows == rows, "the first batch survives the failure");
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "close failed stream");
    cugeo_geometry_cudf_result* none{};
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &none, &diag) == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
          "next after close");
    CHECK(stream_info(stream).state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_CLOSED, "closed state");
    cugeo_geometry_cudf_result_stream_release(stream);
    cugeo_geometry_cudf_result_release(first);
    detail::set_result_stream_test_hooks(nullptr);
    stage::set_stage_runtime_test_hooks(nullptr);
    ++g_checks;
  }
  {
    // Released while OPEN with the execution suspended: the release closes it.
    StageProgramBuilder b;
    build(b);
    stage::StageRuntimeTestHooks runtime;
    runtime.spatial_join_page_capacity = 1;
    stage::set_stage_runtime_test_hooks(&runtime);
    auto const prepared = f.ex.prepare(b, join_inputs(f));
    cugeo_geometry_cudf_result_stream* stream{};
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc, 0, &stream,
                                      &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "create");
    cugeo_geometry_cudf_result* first{};
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &first, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "first");
    cugeo_geometry_cudf_result_stream_release(stream);
    CHECK(to_host(first).rows == result_info(first).row_count, "batch outlives its stream");
    cugeo_geometry_cudf_result_release(first);
    stage::set_stage_runtime_test_hooks(nullptr);
    ++g_checks;
  }
}

// Calls on the context between next() calls (the batch's copy and a whole
// execution of the same program) leave the stream's rows unchanged, over
// join pages of 4 pairs.
void interleaved_calls(Fixture& f) {
  auto const build = point_pairs(true, false);
  auto const full = stream_program(f.ex, build, join_inputs(f), {0, 1});
  stage::StageRuntimeTestHooks runtime;
  runtime.spatial_join_page_capacity = 4;
  stage::set_stage_runtime_test_hooks(&runtime);
  StageProgramBuilder b;
  build(b);
  auto const prepared = f.ex.prepare(b, join_inputs(f));
  cugeo_geometry_cudf_result_stream* stream{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc, 0, &stream,
                                    &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "interleaved create %s", diag.message);
  std::vector<HostResult> batches;
  for (;;) {
    cugeo_geometry_cudf_result* batch{};
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "interleaved next %s", diag.message);
    if (batch == nullptr) break;
    batches.push_back(to_host(batch));
    cugeo_geometry_cudf_result_release(batch);
    StageProgramBuilder whole;
    build(whole);
    auto const run = f.ex.run(whole, join_inputs(f));
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && run.result.has_value(), "interleaved execute %d %s",
          run.status, run.message.c_str());
    expect_same_bag("interleaved execute", *run.result, concatenate(full.batches));
  }
  CHECK(batches.size() > 2, "interleaved stream read %zu batches", batches.size());
  expect_same_bag("interleaved stream", concatenate(batches), concatenate(full.batches));
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "interleaved close");
  cugeo_geometry_cudf_result_stream_release(stream);
  stage::set_stage_runtime_test_hooks(nullptr);
}

// The stream's schema is built before any join runs, repeats, outlives the
// stream and is refused once the stream is closed; asked after the end (built
// inside next()), it equals every batch's.
void stream_schema(Fixture& f) {
  auto const build = point_pairs(true, false);
  stage::StageRuntimeTestHooks runtime;
  runtime.spatial_join_page_capacity = 1;
  detail::ResultStreamTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&runtime);
  detail::set_result_stream_test_hooks(&hooks);
  StageProgramBuilder b;
  build(b);
  auto const prepared = f.ex.prepare(b, join_inputs(f));
  cugeo_geometry_cudf_result_stream* stream{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc, 0, &stream,
                                    &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "schema stream %s", diag.message);
  ArrowSchema early{};
  CHECK(cugeo_geometry_cudf_result_stream_export_arrow_schema(stream, nullptr, &early, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "schema export %s", diag.message);
  auto const text = schema_text(early);
  // The producer stops at the schema: no batch was built for it.
  CHECK(hooks.built_batches == 0, "the schema export built %llu batches",
        static_cast<unsigned long long>(hooks.built_batches));
  CHECK(stream_schema(stream) == text && hooks.built_batches == 0, "schema again");
  auto const opened = stream_info(stream);
  CHECK(opened.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_OPEN && opened.published_batches == 0 &&
            early.n_children == static_cast<std::int64_t>(opened.column_count),
        "schema stream state %u batches %llu children %lld", opened.state,
        static_cast<unsigned long long>(opened.published_batches),
        static_cast<long long>(early.n_children));
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "close schema stream");
  CHECK(hooks.join_pages == 0, "the schema stream emitted %llu join pages",
        static_cast<unsigned long long>(hooks.join_pages));
  ArrowSchema closed{};
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_export_arrow_schema(stream, nullptr, &closed, &diag) ==
                CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT &&
            closed.release == nullptr,
        "schema of a closed stream");
  cugeo_geometry_cudf_result_stream_release(stream);
  CHECK(schema_text(early) == text, "the schema outlives its stream");
  early.release(&early);

  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc, 0, &stream,
                                    &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "schema stream %s", diag.message);
  std::size_t batches = 0;
  for (;;) {
    cugeo_geometry_cudf_result* batch{};
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "next %s",
          diag.message);
    if (batch == nullptr) break;
    CHECK(batch_schema(batch) == text, "batch %zu schema %s vs the stream's %s", batches,
          batch_schema(batch).c_str(), text.c_str());
    ++batches;
    cugeo_geometry_cudf_result_release(batch);
  }
  CHECK(batches > 1 && stream_schema(stream) == text, "schema after the end (%zu batches)",
        batches);
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "close schema stream");
  cugeo_geometry_cudf_result_stream_release(stream);
  detail::set_result_stream_test_hooks(nullptr);
  stage::set_stage_runtime_test_hooks(nullptr);
  ++g_checks;
}

// SELECT t.id, t.fare FROM trip t JOIN vend v ON t.vendor = v.vendor,
// streamed in batches of at most 64 bytes, exported at each Decimal width:
// the stream's schema and every batch's give fare (Decimal(15,2), DECIMAL64
// storage) as "d:15,2,64" by precision and as "d:15,2" when decimal128 is
// forced, and each batch's device export holds the fixture's fare of the
// row's trip (negative fares sign-extended, NULL fares NULL). The forced
// export widens into memory of its own, which its release frees.
void forced_decimal_width(Fixture& f) {
  constexpr std::uint32_t kOutFare = 1723;
  auto const build = [](StageProgramBuilder& b) {
    auto const trips =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kVendor, trip::kFare}));
    auto const vend = vend_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined = b.join(
        trips, vend,
        sb::compare(b, "core:equal", "text_binary",
                    {b.field_in(trips, trip::kVendor), b.field_in(vend, kVendVendor)}),
        CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined, {b.field_in(joined, trip::kId), b.field_in(joined, trip::kFare)},
                       {{kOutId, "id", sb::int64(false)},
                        {kOutFare, "fare", sb::decimal(15, 2, true)}}));
  };
  auto const fare_of = [](std::int64_t id) {
    for (std::size_t row = 0; row < oracle::kTripRows; ++row) {
      if (oracle::kTripId[row] == id) return oracle::kTripFareCents[row];
    }
    CHECK(false, "trip %lld is not in the fixture", static_cast<long long>(id));
    return std::optional<std::int64_t>{};
  };
  StageProgramBuilder b;
  build(b);
  auto const prepared = f.ex.prepare(b, vend_inputs(f));
  CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "compile %s", prepared->message.c_str());
  for (auto const width : {cugeo_geometry_cudf_arrow_decimal_width{CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION},
                           cugeo_geometry_cudf_arrow_decimal_width{CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128}}) {
    auto const forced = width == CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128;
    auto const check = std::string{"fare decimal width "} + (forced ? "128" : "by precision");
    auto options = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_export_options);
    options.decimal_width = width;
    std::size_t const bytes = forced ? 16 : 8;
    cugeo_geometry_cudf_result_stream* stream{};
    auto diag = diagnostic();
    CHECK(cugeo_geometry_cudf_execute_result_stream(g_context, prepared->program, &prepared->desc, 64, &stream,
                                      &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
          "[%s] stream %s", check.c_str(), diag.message);
    auto const schema = stream_schema(stream, &options);
    auto const fare_format = std::string{forced ? "d:15,2" : "d:15,2,64"};
    CHECK(schema.find("(l|id|0|") != std::string::npos &&
              schema.find("," + fare_format + "|fare|") != std::string::npos,
          "[%s] stream schema %s", check.c_str(), schema.c_str());
    std::size_t batches = 0;
    std::uint64_t rows = 0;
    std::uint64_t nulls = 0;
    for (;;) {
      cugeo_geometry_cudf_result* batch{};
      diag = diagnostic();
      CHECK(cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] next %s",
            check.c_str(), diag.message);
      if (batch == nullptr) break;
      ++batches;
      CHECK(batch_schema(batch, &options) == schema, "[%s] batch %zu schema %s vs the stream's %s",
            check.c_str(), batches, batch_schema(batch, &options).c_str(), schema.c_str());
      auto const host = to_host(batch);
      ArrowSchema exported{};
      ArrowDeviceArray device{};
      diag = diagnostic();
      CHECK(cugeo_geometry_cudf_result_export_arrow_device(batch, nullptr, &options, &exported, &device,
                                             &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
            "[%s] device export %s", check.c_str(), diag.message);
      CHECK(std::string_view{exported.children[1]->format} == fare_format, "[%s] fare format %s",
            check.c_str(), exported.children[1]->format);
      auto const& child = *device.array.children[1];
      auto const length = static_cast<std::size_t>(child.length);
      auto const offset = static_cast<std::size_t>(child.offset);
      CHECK(length == host.rows, "[%s] fare length", check.c_str());
      // The copies run on a stream that waits on the export's sync_event, as
      // an Arrow C Device consumer reads it.
      cudaStream_t copies{};
      CHECK(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking) == cudaSuccess,
            "[%s] copy stream", check.c_str());
      CHECK(cudaStreamWaitEvent(copies, *static_cast<cudaEvent_t const*>(device.sync_event)) ==
                cudaSuccess,
            "[%s] wait on the export event", check.c_str());
      std::vector<std::uint8_t> values(length * bytes);
      if (length != 0) {
        CHECK(cudaMemcpyAsync(values.data(),
                              static_cast<std::uint8_t const*>(child.buffers[1]) + offset * bytes,
                              values.size(), cudaMemcpyDeviceToHost, copies) == cudaSuccess,
              "[%s] fare copy", check.c_str());
      }
      std::vector<std::uint8_t> validity((offset + length + 7) / 8);
      if (!validity.empty() && child.buffers[0] != nullptr) {
        CHECK(cudaMemcpyAsync(validity.data(), child.buffers[0], validity.size(),
                              cudaMemcpyDeviceToHost, copies) == cudaSuccess,
              "[%s] fare validity copy", check.c_str());
      }
      CHECK(cudaStreamSynchronize(copies) == cudaSuccess && cudaStreamDestroy(copies) == cudaSuccess,
            "[%s] copy stream sync", check.c_str());
      std::int64_t batch_nulls = 0;
      for (std::size_t row = 0; row < length; ++row) {
        auto const id = host.columns[0].fixed<std::int64_t>(row);
        auto const expected = fare_of(id);
        auto const at = offset + row;
        bool const valid =
            child.buffers[0] == nullptr || ((validity[at / 8] >> (at % 8)) & 1u) != 0;
        CHECK(valid == expected.has_value(), "[%s] trip %lld fare validity", check.c_str(),
              static_cast<long long>(id));
        if (!valid) {
          ++batch_nulls;
          continue;
        }
        std::int64_t low{};
        std::memcpy(&low, values.data() + row * bytes, sizeof(low));
        CHECK(low == *expected, "[%s] trip %lld fare %lld, expected %lld", check.c_str(),
              static_cast<long long>(id), static_cast<long long>(low),
              static_cast<long long>(*expected));
        if (forced) {
          std::int64_t high{};
          std::memcpy(&high, values.data() + row * bytes + sizeof(low), sizeof(high));
          CHECK(high == (*expected < 0 ? -1 : 0), "[%s] trip %lld fare high word %lld",
                check.c_str(), static_cast<long long>(id), static_cast<long long>(high));
        }
      }
      CHECK(child.null_count == batch_nulls, "[%s] fare null_count %lld, expected %lld",
            check.c_str(), static_cast<long long>(child.null_count),
            static_cast<long long>(batch_nulls));
      rows += length;
      nulls += static_cast<std::uint64_t>(batch_nulls);
      exported.release(&exported);
      device.array.release(&device.array);
      cugeo_geometry_cudf_result_release(batch);
    }
    CHECK(batches > 1 && rows > 0 && nulls > 0,
          "[%s] %zu batches, %llu rows, %llu NULL fares", check.c_str(), batches,
          static_cast<unsigned long long>(rows), static_cast<unsigned long long>(nulls));
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] close",
          check.c_str());
    cugeo_geometry_cudf_result_stream_release(stream);
    g_checks += 4;
  }
}

// On a context with a host_allocator, libcudf's pinned resource is the
// process's between next() calls: the suspended execution leaves the
// context's host staging, so it does not hold the context's router there.
void host_staging() {
  ApplicationPinnedAllocator host{false};
  auto const callbacks = host.callbacks();
  ContextResources resources;
  resources.host_allocator = &callbacks;
  Context context{resources};
  Tables t;
  t.trip = import_trip(context, 0, oracle::kTripRows);
  t.zone = import_zone(context);
  Executor ex{context};
  stage::StageRuntimeTestHooks runtime;
  runtime.spatial_join_page_capacity = 1;
  stage::set_stage_runtime_test_hooks(&runtime);
  StageProgramBuilder b;
  point_pairs(false, false)(b);
  auto const prepared = ex.prepare(b, {{sb::kZone, t.zone}, {sb::kTrip, t.trip}});
  CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "host staging compile %s", prepared->message.c_str());
  auto const process = ::cudf::get_pinned_memory_resource();
  cugeo_geometry_cudf_result_stream* stream{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_execute_result_stream(context.value, prepared->program, &prepared->desc, 0,
                                    &stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "host staging stream %s", diag.message);
  std::size_t batches = 0;
  for (;;) {
    cugeo_geometry_cudf_result* batch{};
    diag = diagnostic();
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "next %s",
          diag.message);
    CHECK(::cudf::get_pinned_memory_resource() == process,
          "after next() %zu libcudf's pinned resource is not the process's", batches);
    if (batch == nullptr) break;
    ++batches;
    CHECK(to_host(batch).rows == result_info(batch).row_count, "batch copy");
    CHECK(::cudf::get_pinned_memory_resource() == process,
          "after a batch copy libcudf's pinned resource is not the process's");
    cugeo_geometry_cudf_result_release(batch);
  }
  CHECK(batches > 1, "host staging stream read %zu batches", batches);
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "close");
  cugeo_geometry_cudf_result_stream_release(stream);
  stage::set_stage_runtime_test_hooks(nullptr);
  cugeo_geometry_cudf_table_release(t.zone);
  cugeo_geometry_cudf_table_release(t.trip);
  ++g_checks;
}


constexpr char const* kLeft = "big_left";
constexpr char const* kLeftRows = "big_left_rows";
constexpr char const* kRight = "big_right";
constexpr char const* kRightRows = "big_right_rows";
constexpr std::uint32_t kLeftId = 1800;
constexpr std::uint32_t kLeftKey = 1801;
constexpr std::uint32_t kRightId = 1810;
constexpr std::uint32_t kRightKey = 1811;
constexpr std::uint32_t kOutLeft = 1820;
constexpr std::uint32_t kOutRight = 1821;

cugeo_geometry_cudf_table* import_keyed(Context const& context, char const* name, char const* domain,
                          std::uint32_t id_field, std::uint32_t key_field, std::int64_t rows,
                          std::int64_t keys) {
  TableImport table(context, static_cast<std::uint64_t>(rows));
  std::vector<std::optional<std::int64_t>> ids;
  std::vector<std::optional<std::int64_t>> key;
  for (std::int64_t i = 0; i < rows; ++i) {
    ids.emplace_back(i);
    key.emplace_back(i % keys);
  }
  table.fixed<std::int64_t>(id_field, "id", sb::int64(false), ids);
  table.fixed<std::int64_t>(key_field, "k", sb::int64(false), key);
  return table.import(name, domain);
}

void big_join(StageProgramBuilder& b) {
  auto const left = b.read(kLeft, kLeftRows,
                           {{kLeftId, "id", sb::int64(false)}, {kLeftKey, "k", sb::int64(false)}});
  auto const right = b.read(kRight, kRightRows, {{kRightId, "id", sb::int64(false)},
                                                 {kRightKey, "k", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const joined = b.join(left, right,
                             sb::compare(b, "core:equal", "int64",
                                         {b.field_in(left, kLeftKey), b.field_in(right, kRightKey)}),
                             CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(joined, {b.field_in(joined, kLeftId), b.field_in(joined, kRightId)},
                     {{kOutLeft, "left_id", sb::int64(false)},
                      {kOutRight, "right_id", sb::int64(false)}}));
}

std::uint64_t mix(std::uint64_t value) {
  value ^= value >> 33;
  value *= 0xff51afd7ed558ccdULL;
  value ^= value >> 33;
  return value;
}

// left rows i and right rows j (keys i % K, j % K): every left row pairs with
// the M / K right rows of its key. Each batch is checked against that model
// (every pair key-equal; per left row the count, sum and hash of its right
// ids) and released, or held until next() refuses.
void large_join(bool hold) {
  constexpr std::int64_t kRows = 1'000'000;
  constexpr std::int64_t kKeys = 4'000;
  constexpr std::uint64_t kLimit = std::uint64_t{1} << 30;
  ContextResources resources;
  resources.maximum_rows = std::uint64_t{1} << 24;
  resources.device_memory_limit_bytes = kLimit;
  Context context{resources};
  auto* const left = import_keyed(context, kLeft, kLeftRows, kLeftId, kLeftKey, kRows, kKeys);
  auto* const right = import_keyed(context, kRight, kRightRows, kRightId, kRightKey, kRows, kKeys);
  std::vector<Input> const inputs{{kLeft, left}, {kRight, right}};
  Executor ex{context};
  auto* const saved = g_context;
  g_context = context.value;
  StageProgramBuilder b;
  big_join(b);
  auto const prepared = ex.prepare(b, inputs);
  CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "big join compile %s", prepared->message.c_str());
  constexpr auto kPerLeft = static_cast<std::uint64_t>(kRows / kKeys);
  std::vector<std::uint64_t> count(kRows);
  std::vector<std::uint64_t> sum(kRows);
  std::vector<std::uint64_t> hash(kRows);
  auto const started = std::chrono::steady_clock::now();
  cugeo_geometry_cudf_result_stream* stream{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_execute_result_stream(context.value, prepared->program, &prepared->desc, 0, &stream,
                                    &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "big join stream %s", diag.message);
  double first_ms = 0;
  std::uint64_t batches = 0;
  std::uint64_t rows = 0;
  std::uint64_t largest = 0;
  std::vector<cugeo_geometry_cudf_result*> held;
  cugeo_geometry_cudf_status ended = CUGEO_GEOMETRY_CUDF_SUCCESS;
  std::string ended_message;
  for (;;) {
    cugeo_geometry_cudf_result* batch{};
    diag = diagnostic();
    auto const status = cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      ended = status;
      ended_message = diag.message;
      break;
    }
    if (batch == nullptr) break;
    if (batches == 0) {
      first_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                           started).count();
    }
    ++batches;
    auto const info = result_info(batch);
    largest = std::max(largest, info.retained_device_bytes);
    auto const host = to_host(batch);
    rows += host.rows;
    for (std::uint64_t r = 0; r < host.rows; ++r) {
      auto const i = static_cast<std::uint64_t>(host.columns[0].integer(r));
      auto const j = static_cast<std::uint64_t>(host.columns[1].integer(r));
      CHECK(i < kRows && j < kRows && i % kKeys == j % kKeys, "pair (%llu, %llu)",
            static_cast<unsigned long long>(i), static_cast<unsigned long long>(j));
      ++count[i];
      sum[i] += j;
      hash[i] ^= mix(j + 1);
    }
    if (hold) {
      held.push_back(batch);
    } else {
      cugeo_geometry_cudf_result_release(batch);
    }
  }
  auto const total_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
  auto const info = stream_info(stream);
  auto memory = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &memory, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "device memory");
  if (hold) {
    // Refused by the held-batch check before the execution ran out of memory.
    CHECK(ended == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && info.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_FAILED &&
              info.error_held_device_bytes != 0 && info.held_batches == held.size() &&
              ended_message.find("batches still held") != std::string::npos,
          "held batches: status %d (%s) state %u held %llu bytes at the error (%zu batches)",
          ended, ended_message.c_str(), info.state,
          static_cast<unsigned long long>(info.error_held_device_bytes), held.size());
    cugeo_geometry_cudf_result* again{};
    CHECK(cugeo_geometry_cudf_result_stream_next(stream, &again, &diag) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
          "the refusal is sticky");
    std::printf("held batches: refused after %zu batches holding %llu bytes (limit %llu)\n",
                held.size(), static_cast<unsigned long long>(info.error_held_device_bytes),
                static_cast<unsigned long long>(kLimit));
  } else {
    CHECK(ended == CUGEO_GEOMETRY_CUDF_SUCCESS, "big join stream failed %d %s", ended, diag.message);
    CHECK(rows == kRows * kPerLeft, "big join rows %llu", static_cast<unsigned long long>(rows));
    for (std::uint64_t i = 0; i < static_cast<std::uint64_t>(kRows); ++i) {
      std::uint64_t want_sum = 0;
      std::uint64_t want_hash = 0;
      for (auto j = i % kKeys; j < static_cast<std::uint64_t>(kRows); j += kKeys) {
        want_sum += j;
        want_hash ^= mix(j + 1);
      }
      CHECK(count[i] == kPerLeft && sum[i] == want_sum && hash[i] == want_hash,
            "left row %llu: %llu pairs", static_cast<unsigned long long>(i),
            static_cast<unsigned long long>(count[i]));
    }
    auto const output_bytes = rows * 2 * sizeof(std::int64_t);
    CHECK(output_bytes > 3 * kLimit && batches > 1, "output %llu bytes in %llu batches",
          static_cast<unsigned long long>(output_bytes), static_cast<unsigned long long>(batches));
    std::printf("big join: %llu rows (%.2f GiB of int64 pairs) in %llu batches under a %.2f GiB "
                "limit; largest batch %.1f MiB; first batch %.1f ms, total %.1f ms; device "
                "peak %.1f MiB\n",
                static_cast<unsigned long long>(rows),
                static_cast<double>(output_bytes) / (1u << 30),
                static_cast<unsigned long long>(batches),
                static_cast<double>(kLimit) / (1u << 30),
                static_cast<double>(largest) / (1u << 20), first_ms, total_ms,
                static_cast<double>(memory.peak_bytes) / (1u << 20));
  }
  if (!hold) {
    // The same program as one result cannot fit the limit.
    StageProgramBuilder whole;
    big_join(whole);
    auto const run = ex.run(whole, inputs);
    CHECK(run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED || run.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
          "big join as one result: status %d %s", run.status, run.message.c_str());
    std::printf("big join as one result: status %d (%s)\n", run.status, run.message.c_str());
  }
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "close big stream");
  cugeo_geometry_cudf_result_stream_release(stream);
  for (auto* batch : held) cugeo_geometry_cudf_result_release(batch);
  g_context = saved;
  cugeo_geometry_cudf_table_release(right);
  cugeo_geometry_cudf_table_release(left);
  ++g_checks;
}

// big_join over two 50,000-row tables keyed by row (left row i pairs with
// right row i only), on a context of its own.
struct KeyedJoin final {
  static constexpr std::int64_t kRows = 50'000;

  KeyedJoin() : context{resources()}, ex{context} {
    left = import_keyed(context, kLeft, kLeftRows, kLeftId, kLeftKey, kRows, kRows);
    right = import_keyed(context, kRight, kRightRows, kRightId, kRightKey, kRows, kRows);
    saved = std::exchange(g_context, context.value);
  }
  KeyedJoin(KeyedJoin const&) = delete;
  KeyedJoin& operator=(KeyedJoin const&) = delete;
  ~KeyedJoin() {
    g_context = saved;
    cugeo_geometry_cudf_table_release(right);
    cugeo_geometry_cudf_table_release(left);
  }

  static ContextResources resources() {
    ContextResources value;
    value.maximum_rows = std::uint64_t{1} << 20;
    return value;
  }

  Streamed stream(Policy const& policy) {
    return stream_program(ex, big_join, {{kLeft, left}, {kRight, right}}, policy);
  }

  // Every pair (i, i) once.
  static void expect_pairs(std::string const& check, Streamed const& s) {
    auto const all = concatenate(s.batches);
    CHECK(all.rows == static_cast<std::uint64_t>(kRows), "[%s] %llu rows", check.c_str(),
          static_cast<unsigned long long>(all.rows));
    std::vector<bool> seen(kRows);
    for (std::uint64_t r = 0; r < all.rows; ++r) {
      auto const i = all.columns[0].integer(r);
      auto const j = all.columns[1].integer(r);
      CHECK(i == j && i >= 0 && i < kRows && !seen[static_cast<std::size_t>(i)],
            "[%s] pair (%lld, %lld)", check.c_str(), static_cast<long long>(i),
            static_cast<long long>(j));
      seen[static_cast<std::size_t>(i)] = true;
    }
  }

  Context context;
  Executor ex;
  cugeo_geometry_cudf_table* left{};
  cugeo_geometry_cudf_table* right{};
  cugeo_geometry_cudf_context* saved{};
};

// Under a chunk_read_limit the 4,096-row probe batch is discarded and the
// batch rebuilt with the rows the limit holds at the probe's bytes per row;
// a batch that runs out of device memory is built again with half its rows
// until it fits; a single row that does not fit is CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED.
void batch_sizing() {
  KeyedJoin join;
  {
    constexpr std::uint64_t kLimit = 256 * 1024;
    auto const s = join.stream({kLimit});
    expect_batches("probe growth", s, kLimit);
    KeyedJoin::expect_pairs("probe growth", s);
    CHECK(s.batches.front().rows > 4096 && s.batches.size() > 1,
          "probe growth: first batch %llu rows of %zu batches",
          static_cast<unsigned long long>(s.batches.front().rows), s.batches.size());
    CHECK(s.hooks.built_batches == s.batches.size() + 1 + s.hooks.rebuilt_batches,
          "probe growth: built %llu, published %zu, rebuilt %llu",
          static_cast<unsigned long long>(s.hooks.built_batches), s.batches.size(),
          static_cast<unsigned long long>(s.hooks.rebuilt_batches));
  }
  {
    constexpr std::uint64_t kFails = 15'000;
    auto const s = join.stream({0, 0, 0, 0, 0, false, kFails});
    expect_batches("out of memory", s, 0);
    KeyedJoin::expect_pairs("out of memory", s);
    // The model: one page of every pair, each batch halved until it holds
    // fewer than kFails rows (the out-of-memory rule of
    // backends/cudf/contracts/result-streams.md, Result streams).
    CHECK(s.hooks.join_pages == 1, "out of memory: %llu join pages",
          static_cast<unsigned long long>(s.hooks.join_pages));
    std::vector<std::uint64_t> want;
    std::uint64_t rebuilt = 0;
    for (auto left = static_cast<std::uint64_t>(KeyedJoin::kRows); left != 0;) {
      auto rows = left;
      for (; rows >= kFails; rows /= 2) ++rebuilt;
      want.push_back(rows);
      left -= rows;
    }
    std::vector<std::uint64_t> got;
    for (auto const& batch : s.batches) got.push_back(batch.rows);
    CHECK(got == want && s.hooks.rebuilt_batches == rebuilt,
          "out of memory: %zu batches (want %zu), rebuilt %llu (want %llu)", got.size(),
          want.size(), static_cast<unsigned long long>(s.hooks.rebuilt_batches),
          static_cast<unsigned long long>(rebuilt));
  }
  {
    auto const s = join.stream({0, 0, 0, 0, 0, false, 1});
    std::uint64_t rebuilt = 0;
    for (auto rows = static_cast<std::uint64_t>(KeyedJoin::kRows); rows > 1; rows /= 2) ++rebuilt;
    CHECK(s.status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && s.batches.empty() &&
              s.info.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_FAILED &&
              s.info.error == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && s.hooks.rebuilt_batches == rebuilt,
          "one row: status %d (%s) state %u rebuilt %llu", s.status, s.message.c_str(),
          s.info.state, static_cast<unsigned long long>(s.hooks.rebuilt_batches));
  }
  ++g_checks;
}

// A batch whose retirement synchronization runs out of device memory is
// built again with half its rows once its cleanup synchronization retires
// its work. When the cleanup fails too, the context is quarantined and the
// stream fails with the retirement's CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED instead of
// trying a smaller batch the quarantined context refuses. Each case runs on
// a context of its own.
void failed_retirement() {
  {
    KeyedJoin join;
    auto const s = join.stream({0, 0, 0, 0, 0, false, 0, 1});
    expect_batches("one failed retirement", s, 0);
    KeyedJoin::expect_pairs("one failed retirement", s);
    CHECK(s.status == CUGEO_GEOMETRY_CUDF_SUCCESS && s.info.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_ENDED &&
              s.hooks.failed_retirements == 0 && s.hooks.rebuilt_batches == 1 &&
              s.batches.front().rows == KeyedJoin::kRows / 2,
          "one failed retirement: status %d (%s) state %u rebuilt %llu first batch %llu rows",
          s.status, s.message.c_str(), s.info.state,
          static_cast<unsigned long long>(s.hooks.rebuilt_batches),
          static_cast<unsigned long long>(s.batches.empty() ? 0 : s.batches.front().rows));
  }
  {
    KeyedJoin join;
    auto const s = join.stream({0, 0, 0, 0, 0, false, 0, 2});
    CHECK(s.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && s.batches.empty() &&
              s.info.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_FAILED &&
              s.info.error == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && s.hooks.failed_retirements == 0 &&
              s.hooks.rebuilt_batches == 0,
          "failed cleanup: status %d (%s) state %u error %d rebuilt %llu", s.status,
          s.message.c_str(), s.info.state, s.info.error,
          static_cast<unsigned long long>(s.hooks.rebuilt_batches));
  }
  ++g_checks;
}

// Every batch held to the end, and then the context filled until less than
// the largest batch is available: the stream builds no further batch, so it
// ends (NULL, ENDED) instead of refusing.
void held_to_end() {
  constexpr std::int64_t kRows = 300'000;
  constexpr std::int64_t kKeys = 4'000;
  constexpr auto kPairs = static_cast<std::uint64_t>(kRows * (kRows / kKeys));
  constexpr std::uint64_t kLimit = std::uint64_t{1} << 30;
  constexpr std::uint64_t kChunk = std::uint64_t{16} << 20;
  ContextResources resources;
  resources.maximum_rows = std::uint64_t{1} << 25;
  resources.device_memory_limit_bytes = kLimit;
  // The fillers are persistent inputs: the input envelope admits them all.
  resources.input_device_bytes = kLimit;
  resources.composite_device_bytes += kLimit;
  Context context{resources};
  auto* const left = import_keyed(context, kLeft, kLeftRows, kLeftId, kLeftKey, kRows, kKeys);
  auto* const right = import_keyed(context, kRight, kRightRows, kRightId, kRightKey, kRows, kKeys);
  Executor ex{context};
  StageProgramBuilder b;
  big_join(b);
  auto const prepared = ex.prepare(b, {{kLeft, left}, {kRight, right}});
  CHECK(prepared->status == CUGEO_GEOMETRY_CUDF_SUCCESS, "held join compile %s", prepared->message.c_str());
  cugeo_geometry_cudf_result_stream* stream{};
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_execute_result_stream(context.value, prepared->program, &prepared->desc, kChunk,
                                    &stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "held join stream %s", diag.message);
  std::vector<cugeo_geometry_cudf_result*> held;
  std::vector<cugeo_geometry_cudf_table*> fillers;
  std::vector<std::string> names;
  std::uint64_t rows = 0;
  std::uint64_t largest = 0;
  std::uint64_t available = 0;
  cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  for (;;) {
    cugeo_geometry_cudf_result* batch{};
    diag = diagnostic();
    status = cugeo_geometry_cudf_result_stream_next(stream, &batch, &diag);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS || batch == nullptr) break;
    held.push_back(batch);
    auto const info = result_info(batch);
    rows += info.row_count;
    largest = std::max(largest, info.retained_device_bytes);
    if (rows != kPairs) continue;
    for (int n = 0; n < 64; ++n) {
      auto memory = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
      auto memory_diag = diagnostic();
      CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &memory, &memory_diag) ==
                CUGEO_GEOMETRY_CUDF_SUCCESS,
            "device memory");
      available = memory.available_bytes;
      if (available < largest) break;
      // Two Int64 columns: 16 bytes a row, half of the room above largest / 2.
      auto const fill = std::max<std::uint64_t>((available - largest / 2) / 32, 1024);
      names.push_back("filler_" + std::to_string(n));
      names.push_back("filler_rows_" + std::to_string(n));
      fillers.push_back(import_keyed(context, names[names.size() - 2].c_str(),
                                     names.back().c_str(), kLeftId, kLeftKey,
                                     static_cast<std::int64_t>(fill), kKeys));
    }
  }
  auto const info = stream_info(stream);
  CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS && rows == kPairs && held.size() > 1 && available < largest &&
            info.state == CUGEO_GEOMETRY_CUDF_RESULT_STREAM_ENDED && info.held_batches == held.size(),
        "held to the end: status %d (%s), %llu of %llu rows in %zu batches, %llu bytes "
        "available for a %llu-byte batch, state %u",
        status, diag.message, static_cast<unsigned long long>(rows),
        static_cast<unsigned long long>(kPairs), held.size(),
        static_cast<unsigned long long>(available), static_cast<unsigned long long>(largest),
        info.state);
  cugeo_geometry_cudf_result* again{};
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_next(stream, &again, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS && again == nullptr,
        "the end repeats");
  diag = diagnostic();
  CHECK(cugeo_geometry_cudf_result_stream_close(stream, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS, "close held stream");
  cugeo_geometry_cudf_result_stream_release(stream);
  for (auto* batch : held) cugeo_geometry_cudf_result_release(batch);
  for (auto* filler : fillers) cugeo_geometry_cudf_table_release(filler);
  cugeo_geometry_cudf_table_release(right);
  cugeo_geometry_cudf_table_release(left);
  ++g_checks;
}

void scalar_publication() {
  CUdevice device{};
  cuda_check(cuDeviceGet(&device, 0));
  CUmemoryPool pool{};
  cuda_check(cuDeviceGetDefaultMemPool(&pool, device));
  ApplicationAllocator allocator{pool};
  auto callbacks = allocator.callbacks();
  callbacks.available = nullptr;
  ContextResources resources;
  resources.device_allocator = &callbacks;
  Context context{resources};
  Executor executor{context};
  auto* const previous_context = g_context;
  g_context = context.value;
  TableImport input{context, 3};
  input.fixed<std::int64_t>(950, "i8", sb::int64(false), {1, 1, 2});
  input.fixed<double>(951, "f8", sb::float64(false), {1, 1, 3});
  input.fixed<double>(952, "g8", sb::float64(false), {0, 2, 1});
  input.text(953, "name", sb::text(false), {"b", "a", "c"});
  input.text(954, "payload", sb::text(true), {nullptr, "A", "C"});
  auto* numbers = input.import("numbers", "number_rows");
  TableImport keys{context, 2};
  keys.fixed<std::int64_t>(955, "key", sb::int64(false), {1, 2});
  auto* lookup = keys.import("lookup", "lookup_rows");
  for (bool const sorted : {false, true}) {
    for (int kind = 0; kind < 5; ++kind) {
      Program const program = [=](StageProgramBuilder& b) {
        auto rows = b.read("numbers", "number_rows", {
            {950, "i8", sb::int64(false)}, {951, "f8", sb::float64(false)},
            {952, "g8", sb::float64(false)}, {953, "name", sb::text(false)},
            {954, "payload", sb::text(true)}});
        auto const other = b.read("lookup", "lookup_rows", {{955, "key", sb::int64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        rows = b.join(rows, other, sb::compare(b, "core:equal", "int64",
            {b.field_in(rows, 950), b.field_in(other, 955)}));
        auto body = rows;
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        body = b.filter(body, sb::compare(b, "core:equal", "float64",
            {b.field_in(body, 952), b.literal(sb::float64(false), true,
                                             sb::float_bits(kind == 0 || kind == 3 ? 2.0 : 0.0))}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const division = b.call("core:divide", "float64_checked",
            {b.field_in(body, 951), b.field_in(body, 952)}, sb::float64(false));
        body = b.project(body, {division}, {{956, "value", sb::float64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
        body = b.top_k(body, {{b.field_in(body, 956), false, false}}, 1);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        body = b.scalarize(body, {957, "scalar", sb::float64(true)});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.constant_join(rows, body);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const selected = [&] {
          if (kind >= 3) return b.field_in(rows, 957);
          auto const id = b.field_in(rows, 950);
          auto const zero = b.literal(sb::int64(false), true, 0);
          auto const condition = sb::compare(b, "core:less_than", "int64",
              kind == 1 ? std::vector{id, zero} : std::vector{zero, id});
          return b.call("core:case_when", "searched_float64",
              {condition, b.field_in(rows, 957), b.literal(sb::float64(true), false, 0)},
              sb::float64(true));
        }();
        rows = b.project(rows, {b.field_in(rows, 950), b.field_in(rows, 953),
                                b.field_in(rows, 954), selected},
            {{950, "i8", sb::int64(false)}, {953, "name", sb::text(false)},
             {954, "payload", sb::text(true)}, {958, "r", sb::float64(true)}});
        if (sorted) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          rows = b.sort(rows, {{b.field_in(rows, 953), false, false}});
        }
        b.result(rows);
      };
      std::vector<Policy> policies{Policy{0, 1}, Policy{0, 3, 0, 0, 0, false, 2},
                                   Policy{1, 1, 0, 0, 0, true}};
      if (kind == 4) policies.push_back(Policy{0, 1, 0, 0, 0, false, 1});
      if (kind == 3) {
        policies.push_back(Policy{0, 1, 0, 0, 0, false, 1, 0,
            [&] { allocator.budget = allocator.live.load(); }});
      }
      for (auto const& policy : policies) {
        auto const baseline = allocator.live.load();
        auto const refused = allocator.refusals.load();
        auto out = stream_program(executor, program, {{"numbers", numbers}, {"lookup", lookup}}, policy);
        CHECK(out.create == CUGEO_GEOMETRY_CUDF_SUCCESS, "[scalar publication] admitted shape");
        if (policy.before_scalar_materialization) {
          CHECK(out.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && out.batches.empty(),
                "[scalar publication] provider allocation failure precedes batch refusal");
          CHECK(allocator.refusals.load() > refused,
                "[scalar publication] actual context allocator refusal");
          // api.h: each context allocation is returned to its allocator.
          CHECK(allocator.live.load() == baseline,
                "[scalar publication] failed provider releases its allocations");
          std::cerr << "scalar-materialization sorted=" << sorted << " status=" << out.status
                    << " refusals=" << allocator.refusals.load() - refused
                    << " live=" << allocator.live.load() << " baseline=" << baseline << '\n';
          allocator.budget = UINT64_MAX;
          auto recovered = policy;
          recovered.before_scalar_materialization = {};
          recovered.page_capacity = 3;
          recovered.out_of_memory_rows = 2;
          out = stream_program(executor, program, {{"numbers", numbers}, {"lookup", lookup}}, recovered);
        }
        if (kind == 2 || kind == 4) {
          CHECK(out.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO && out.batches.empty(),
                "[scalar publication] whole demanded body error before any batch");
          continue;
        }
        CHECK(out.status == CUGEO_GEOMETRY_CUDF_SUCCESS && !out.batches.empty(),
              "[scalar publication] completed result");
        expect_batches("scalar publication", out, policy.chunk_read_limit);
        auto const result = concatenate(out.batches);
        CHECK(result.rows == 3 && result.columns.size() == 4 &&
                  result.names == std::vector<std::string>({"i8", "name", "payload", "r"}) &&
                  result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 && !result.columns[0].nullable &&
                  result.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && !result.columns[1].nullable &&
                  result.columns[2].logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT && result.columns[2].nullable &&
                  result.columns[3].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 && result.columns[3].nullable,
              "[scalar publication] complete schema");
        std::vector<std::string> actual;
        for (std::size_t row = 0; row < result.rows; ++row) {
          auto const name = result.columns[1].text(row);
          auto const key = name == "c" ? 2 : 1;
          CHECK(result.columns[0].integer(row) == key &&
                    result.columns[2].valid(row) == (name != "b") &&
                    result.columns[3].valid(row) == (kind == 0 || kind == 3),
                "[scalar publication] exact NULL and payload domains");
          if (name != "b") CHECK(result.columns[2].text(row) == (name == "a" ? "A" : "C"),
                                   "[scalar publication] exact payload value");
          if (kind == 0 || kind == 3) CHECK(result.columns[3].fixed<double>(row) == 1.0 / 2.0,
                                "[scalar publication] Ready value survives prior batch release");
          actual.push_back(name);
        }
        if (!sorted) std::sort(actual.begin(), actual.end());
        CHECK(actual == std::vector<std::string>({"a", "b", "c"}),
              "[scalar publication] full rows and sorted delivery");
        CHECK(out.runtime.equi_join_pages != 0, "[scalar publication] actual pair pages");
        if (policy.out_of_memory_rows != 0) {
          CHECK(out.hooks.rebuilt_batches != 0, "[scalar publication] actual batch retry");
        }
        std::cerr << "scalar-publication sorted=" << sorted << " kind=" << kind
                  << " pages=" << out.runtime.equi_join_pages
                  << " batches=" << out.batches.size() << " rebuilt=" << out.hooks.rebuilt_batches << '\n';
      }
    }
  }
  cugeo_geometry_cudf_table_release(lookup);
  cugeo_geometry_cudf_table_release(numbers);
  g_context = previous_context;
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  {
    Context context;
    g_context = context.value;
    Fixture f{Executor{context}, {}, nullptr};
    f.t.trip = import_trip(context, 0, oracle::kTripRows);
    f.t.zone = import_zone(context);
    f.vend = import_vend(context);
    sections("oracle_bags", [&] { oracle_bags(f); });
    sections("sorted_sequence", [&] { sorted_sequence(f); });
    sections("geometry_column", [&] { geometry_column(f); });
    sections("empty_result", [&] { empty_result(f); });
    sections("refusal", [&] { refusal(f); });
    sections("batch_handling", [&] { batch_handling(f); });
    sections("existence_close", [&] { existence_close(f, context, false); });
    sections("existence_close_anti", [&] { existence_close(f, context, true); });
    sections("scalar_publication", [&] { scalar_publication(); });
    sections("interleaved_calls", [&] { interleaved_calls(f); });
    sections("stream_schema", [&] { stream_schema(f); });
    sections("forced_decimal_width", [&] { forced_decimal_width(f); });
    cugeo_geometry_cudf_table_release(f.vend);
    cugeo_geometry_cudf_table_release(f.t.zone);
    cugeo_geometry_cudf_table_release(f.t.trip);
  }
  sections("host_staging", [&] { host_staging(); });
  sections("batch_sizing", [&] { batch_sizing(); });
  sections("failed_retirement", [&] { failed_retirement(); });
  sections("held_to_end", [&] { held_to_end(); });
  sections("large_join", [&] { large_join(false); });
  sections("held_refusal", [&] { large_join(true); });
  sections.finish();
  std::printf("result streams (PostgreSQL oracle, host model): %d checks PASS\n", g_checks);
  return 0;
}
