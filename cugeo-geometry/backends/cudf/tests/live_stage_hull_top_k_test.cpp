// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"

#include "exact_arithmetic_contract.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr char const* kHq = "hq";
constexpr char const* kHqRowsId = "hq_rows";
constexpr char const* kHc = "hc";
constexpr char const* kHcRowsId = "hc_rows";
constexpr char const* kVend = "vend";
constexpr char const* kVendRowsId = "vend_rows";
constexpr std::uint32_t kHqKey = 780;
constexpr std::uint32_t kHqTs = 781;
constexpr std::uint32_t kHqPt = 782;
constexpr std::uint32_t kHcKey = 790;
constexpr std::uint32_t kHcName = 791;
constexpr std::uint32_t kVendVendor = 700;
constexpr std::uint32_t kVendCode = 701;
constexpr std::uint32_t kVendLabel = 703;
// Prelude Project outputs, Aggregate outputs and Project outputs.
constexpr std::uint32_t kPreKey = 820;
constexpr std::uint32_t kPrePoint = 829;
constexpr std::uint32_t kAggKey = 800;
constexpr std::uint32_t kAggCollect = 805;
constexpr std::uint32_t kAggRows = 806;
constexpr std::uint32_t kOutKey = 810;
constexpr std::uint32_t kOutArea = 815;
constexpr std::uint32_t kOutRows = 816;

struct HullTables final {
  cugeo_geometry_cudf_table* hq{};
  cugeo_geometry_cudf_table* hc{};
  cugeo_geometry_cudf_table* trip{};
  cugeo_geometry_cudf_table* vend{};
  Chunks hq_chunks;
  Chunks hq_fine;
  Chunks trip_chunks;
  Chunks trip_fine;
};

cugeo_geometry_cudf_table* import_hq(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(kHqKey, "custkey", sb::int64(true), slice(oracle::kHqCustkey, begin, end));
  table.fixed<std::int64_t>(kHqTs, "pickup_ts", sb::timestamp_us(true),
                            slice(oracle::kHqPickupUs, begin, end));
  table.geometry(kHqPt, "dropoff", true,
                 decode_wkb(context, slice(oracle::kHqDropoffWkb, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(kHq, kHqRowsId);
}

cugeo_geometry_cudf_table* import_hc(Context const& context) {
  TableImport table(context, oracle::kHcRows);
  table.fixed<std::int64_t>(kHcKey, "custkey", sb::int64(true),
                            {std::begin(oracle::kHcCustkey), std::end(oracle::kHcCustkey)});
  table.text(kHcName, "name", sb::text(true), {oracle::kHcName, oracle::kHcName + oracle::kHcRows});
  return table.import(kHc, kHcRowsId);
}

cugeo_geometry_cudf_table* import_vend(Context const& context) {
  TableImport table(context, oracle::kVendRows);
  table.text(kVendVendor, "vendor", sb::text(true),
             {oracle::kVendVendor, oracle::kVendVendor + oracle::kVendRows});
  table.fixed<std::int32_t>(kVendCode, "code", sb::int32(true),
                            {std::begin(oracle::kVendCode), std::end(oracle::kVendCode)});
  table.text(kVendLabel, "label", sb::text(false),
             {oracle::kVendLabel, oracle::kVendLabel + oracle::kVendRows});
  return table.import(kVend, kVendRowsId);
}

Chunks chunks_of(char const* id, std::size_t total, std::vector<std::size_t> const& bounds,
                 std::function<cugeo_geometry_cudf_table*(std::size_t, std::size_t)> const& import) {
  Chunks chunks;
  chunks.input_id = id;
  chunks.total_rows = total;
  append_chunks(chunks, bounds, import);
  return chunks;
}

// One- to three-row chunk bounds over `rows`.
std::vector<std::size_t> fine_bounds(std::size_t rows) {
  std::vector<std::size_t> bounds{0};
  for (std::size_t step = 1; bounds.back() < rows; step = step % 3 + 1) {
    bounds.push_back(std::min(rows, bounds.back() + step));
  }
  return bounds;
}

using Expr = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;
using Having = Expr;

struct Key final {
  Expr value;
  sb::Type type;
};

struct OrderKey final {
  std::size_t column;  // Project output ordinal
  bool descending;
  bool nulls_first;
};

// One hull TopK query: the probe Read, the optional build Read and join
// condition, the Aggregate keys and collected Point over the joined rows,
// HAVING over the Aggregate, the TopK over [keys..., area, COUNT(*)].
struct Shape final {
  bool trip{};  // probe = trip (else hq)
  std::function<std::uint64_t(StageProgramBuilder&)> build;
  std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t, std::uint64_t)> condition;
  std::vector<Key> keys;
  Expr point;
  std::vector<Having> having;
  std::vector<OrderKey> order;
  std::uint64_t limit{};
  bool prelude{};
  std::uint64_t join_kind{CUGEO_GEOMETRY_CUDF_JOIN_INNER};
  bool swap{};  // join(build, probe): the build side on the left
};

std::uint64_t read_hq(StageProgramBuilder& b) {
  return b.read(kHq, kHqRowsId,
                {{kHqKey, "custkey", sb::int64(true)},
                 {kHqTs, "pickup_ts", sb::timestamp_us(true)},
                 {kHqPt, "dropoff", sb::binary(true)}});
}

std::uint64_t read_hc(StageProgramBuilder& b) {
  return b.read(kHc, kHcRowsId, {{kHcKey, "custkey", sb::int64(true)}, {kHcName, "name", sb::text(true)}});
}

std::uint64_t read_vend(StageProgramBuilder& b) {
  return b.read(kVend, kVendRowsId,
                {{kVendVendor, "vendor", sb::text(true)},
                 {kVendCode, "code", sb::int32(true)},
                 {kVendLabel, "label", sb::text(false)}});
}

// [EQUI_JOIN ->] [PROJECT ->] AGGREGATE -> FILTER* -> PROJECT -> TOP_K, one
// stage each; AGGREGATE carries a VALUE term for the Project's ST_ConvexHull
// (its hull-members strategy).
Program program(Shape const& shape) {
  return [=](StageProgramBuilder& b) {
    auto const probe =
        shape.trip ? b.read(sb::kTrip, sb::kTripRows,
                            sb::trip_fields({trip::kVendor, trip::kDropoffWkb, trip::kPickupTsUs,
                                             trip::kTip, trip::kPassengers}))
                   : read_hq(b);
    auto const build = shape.build != nullptr ? shape.build(b) : 0;
    // As Select emits it: a TopK of LIMIT 0 or 1 outputs ZERO_OR_ONE.
    auto const top_k_kind = shape.limit <= 1 ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE : CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K;
    auto input = probe;
    if (build != 0) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      input = shape.swap
                  ? b.join(build, probe, shape.condition(b, probe, build), shape.join_kind)
                  : b.join(probe, build, shape.condition(b, probe, build), shape.join_kind);
    }
    std::vector<Key> keys = shape.keys;
    Expr point = shape.point;
    if (shape.prelude) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      std::vector<std::uint64_t> items;
      std::vector<sb::FieldSpec> fields;
      for (std::size_t k = 0; k < keys.size(); ++k) {
        items.push_back(keys[k].value(b, input));
        fields.push_back({kPreKey + static_cast<std::uint32_t>(k), "pre" + std::to_string(k),
                          keys[k].type});
        keys[k].value = [k](StageProgramBuilder& b2, std::uint64_t r) {
          return b2.field_in(r, kPreKey + static_cast<std::uint32_t>(k));
        };
      }
      items.push_back(shape.point(b, input));
      fields.push_back({kPrePoint, "point", b.occurrence_type(items.back())});
      point = [](StageProgramBuilder& b2, std::uint64_t r) { return b2.field_in(r, kPrePoint); };
      input = b.project(input, items, fields);
    }
    auto const keyless = keys.empty();
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, keyless ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR : CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    std::vector<std::uint64_t> key_values;
    std::vector<sb::FieldSpec> outputs;
    for (std::size_t k = 0; k < keys.size(); ++k) {
      key_values.push_back(keys[k].value(b, input));
      outputs.push_back({kAggKey + static_cast<std::uint32_t>(k), "key" + std::to_string(k),
                         keys[k].type});
    }
    auto const geometry = point(b, input);
    auto collected = b.occurrence_type(geometry);
    collected.nullable = true;
    outputs.push_back({kAggCollect, "collected", collected});
    outputs.push_back({kAggRows, "rows", sb::int64(false)});
    auto const aggregate = b.aggregate(input, key_values,
                                       {{sb::AggKind::COLLECT, geometry, collected},
                                        {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                       outputs);
    auto grouped = aggregate;
    for (auto const& condition : shape.having) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, keyless ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      grouped = b.filter(grouped, condition(b, grouped));
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, !keyless              ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS
                                      : shape.having.empty() ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR
                                                             : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
    std::uint64_t hull{};
    std::vector<std::uint64_t> items;
    std::vector<sb::FieldSpec> projected;
    for (std::size_t k = 0; k < keys.size(); ++k) {
      items.push_back(b.field_in(grouped, kAggKey + static_cast<std::uint32_t>(k)));
      projected.push_back({kOutKey + static_cast<std::uint32_t>(k), "key" + std::to_string(k),
                           keys[k].type});
    }
    items.push_back(sb::hull_area(b, b.field_in(grouped, kAggCollect), &hull));
    projected.push_back({kOutArea, "area", sb::float64(true)});
    items.push_back(b.field_in(grouped, kAggRows));
    projected.push_back({kOutRows, "rows", sb::int64(false)});
    auto const rows = b.project(grouped, items, projected);
    b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, aggregate, hull);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, top_k_kind);
    std::vector<sb::KeySpec> order;
    for (auto const& key : shape.order) {
      order.push_back({b.field_in(rows, projected[key.column].id), key.descending, key.nulls_first});
    }
    b.result(b.top_k(rows, order, shape.limit));
  };
}

Having rows_above(std::int64_t bound) {
  return [=](StageProgramBuilder& b, std::uint64_t g) {
    return sb::compare(b, "core:less_than", "int64",
                       {b.literal(sb::int64(false), true, bound), b.field_in(g, kAggRows)});
  };
}

Key field_key(std::uint32_t id, sb::Type type) {
  return {[=](StageProgramBuilder& b, std::uint64_t r) { return b.field_in(r, id); }, type};
}

Key bucket(char const* unit, std::uint32_t id) {
  return {[=](StageProgramBuilder& b, std::uint64_t r) {
            return sb::date_trunc(b, unit, b.field_in(r, id));
          },
          sb::timestamp_us(true)};
}

Expr hq_dropoff() {
  return [](StageProgramBuilder& b, std::uint64_t r) {
    return sb::geom_from_wkb(b, b.field_in(r, kHqPt), sb::kPointFamily);
  };
}

// SpatialBench Q5's shape over hq x hc (ON t.custkey = c.custkey).
Shape q5(std::vector<Having> having, std::vector<OrderKey> order, std::uint64_t limit,
         bool month = true) {
  Shape shape;
  shape.build = read_hc;
  shape.condition = [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t c) {
    return sb::compare(b, "core:equal", "int64", {b.field_in(t, kHqKey), b.field_in(c, kHcKey)});
  };
  shape.keys = {field_key(kHcKey, sb::int64(true)), field_key(kHcName, sb::text(true))};
  if (month) shape.keys.push_back(bucket("month", kHqTs));
  shape.point = hq_dropoff();
  shape.having = std::move(having);
  shape.order = std::move(order);
  shape.limit = limit;
  return shape;
}

// SQL defaults: ASC NULLS LAST, DESC NULLS FIRST.
OrderKey asc(std::size_t column) { return {column, false, false}; }
OrderKey desc(std::size_t column) { return {column, true, true}; }

struct Case final {
  char const* name;
  std::string label;
  Shape shape;
  unsigned reads;  // 1 hq+hc, 2 trip+vend, 4 trip only, 8 hq only
  CompareOptions options;
};

std::vector<Case> cases() {
  std::vector<Case> out;
  auto const q5_order = std::vector<OrderKey>{desc(3), asc(0), asc(2)};
  out.push_back({"hq5", "hq5 (Q5)", q5({rows_above(2)}, q5_order, 8), 1, {{3}, {}, {}}});
  out.push_back({"hq5_asc", "hq5_asc", q5({rows_above(2)}, {asc(3), asc(0), asc(2)}, 8), 1,
                 {{3}, {}, {}}});
  out.push_back({"hq5_no_month", "hq5_no_month", q5({rows_above(2)}, {desc(2), asc(0)}, 5, false), 1,
                 {{2}, {}, {}}});
  out.push_back({"hq5_having0", "hq5_having0", q5({rows_above(0)}, q5_order, 10), 1, {{3}, {}, {}}});
  out.push_back({"hq5_no_having", "hq5_no_having", q5({}, {{3, true, false}, asc(0), asc(2)}, 1000), 1,
                 {{3}, {}, {}}});
  {
    auto shape = q5({rows_above(1)}, {desc(4), desc(3), asc(0), asc(2)}, 6);
    shape.keys[2] = bucket("quarter", kHqTs);
    out.push_back({"hq5_quarter_count", "hq5_quarter_count", shape, 1, {{3}, {}, {}}});
  }
  {
    auto shape = q5({rows_above(2)}, {asc(0)}, 1);
    shape.keys.clear();
    out.push_back({"hq5_keyless", "hq5_keyless", shape, 1, {{0}, {}, {}}});
  }
  out.push_back({"hq5_limit0", "hq5_limit0", q5({rows_above(2)}, q5_order, 0), 1, {}});
  {
    auto shape = q5({rows_above(2)}, q5_order, 8);
    shape.prelude = true;
    out.push_back({"hq5", "hq5 through a Project", shape, 1, {{3}, {}, {}}});
  }
  Shape cast;
  cast.trip = true;
  cast.build = read_vend;
  cast.condition = [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return sb::compare(b, "core:equal", "int64",
                       {sb::to_int64(b, b.field_in(t, trip::kPassengers)),
                        sb::to_int64(b, b.field_in(v, kVendCode))});
  };
  cast.keys = {field_key(kVendLabel, sb::text(false)), field_key(kVendCode, sb::int32(true))};
  cast.point = dropoff_of;
  cast.having = {rows_above(1)};
  cast.order = {desc(2), asc(1), asc(0)};
  cast.limit = 5;
  out.push_back({"hq_cast_key", "hq_cast_key (computed Int64 key)", cast, 2, {{2}, {}, {}}});
  Shape text = cast;
  text.condition = [](StageProgramBuilder& b, std::uint64_t t, std::uint64_t v) {
    return sb::compare(b, "core:equal", "text_binary",
                       {b.field_in(t, trip::kVendor), b.field_in(v, kVendVendor)});
  };
  text.keys = {field_key(kVendLabel, sb::text(false)), bucket("year", trip::kPickupTsUs)};
  text.order = {desc(2), asc(0), asc(1)};
  text.limit = 4;
  out.push_back({"hq_text_key", "hq_text_key (Text key)", text, 2, {{2}, {}, {}}});
  Shape tip;
  tip.trip = true;
  tip.keys = {field_key(trip::kTip, sb::float64(true)), bucket("year", trip::kPickupTsUs)};
  tip.point = dropoff_of;
  tip.having = {[](StageProgramBuilder& b, std::uint64_t g) {
    return sb::compare(b, "core:less_equal", "int64",
                       {b.literal(sb::int64(false), true, 1), b.field_in(g, kAggRows)});
  }};
  tip.order = {desc(3), {2, false, true}, {0, false, true}, {1, false, true}};
  tip.limit = 6;
  out.push_back({"hq_tip_year", "hq_tip_year (no join)", tip, 4, {{2}, {0}, {}}});
  return out;
}

struct Runner final {
  Executor& ex;
  HullTables& t;
  // StageRuntimeTestHooks::merge_rows: resident rows below which no merge,
  // and so no vertex reduction, runs (0: the default).
  std::uint64_t merge_rows{};
  std::uint64_t page_capacity{};
  // Keyed state partitioning and spill (StageRuntimeTestHooks::hull_*).
  std::uint32_t partition_bits{};
  std::uint64_t spill_ranges{};
  std::uint64_t finish_ranges{};
  std::uint64_t headroom{};
  std::uint64_t partition_after{};
  std::uint64_t batch_rows{};
  std::uint64_t range_bytes{};
  std::uint64_t bytes_floor{};
  // The streamed chunk read size (StageRuntimeTestHooks::input_read_bytes).
  std::uint64_t input_read{};
  // State merges and reductions run out of device memory
  // (StageRuntimeTestHooks::hull_fail_reductions).
  bool fail_reductions{};
  bool fine{};
  // Per streamed chunk, the injected device headroom (cycled; none: the
  // constant `headroom`).
  std::vector<std::uint64_t> headrooms{};

  void reset() {
    merge_rows = page_capacity = 0;
    partition_bits = 0;
    spill_ranges = finish_ranges = headroom = 0;
    partition_after = batch_rows = range_bytes = bytes_floor = input_read = 0;
    fail_reductions = fine = false;
    headrooms.clear();
  }

  Observed run(Program const& build, unsigned reads, bool streamed, std::uint64_t fail_call = 0) {
    stage::StageRuntimeTestHooks hooks;
    hooks.faults.fail_spatial_call = fail_call;
    hooks.merge_rows = merge_rows;
    hooks.spatial_join_page_capacity = page_capacity;
    hooks.hull_partition_bits = partition_bits;
    hooks.hull_spill_ranges = spill_ranges;
    hooks.hull_finish_ranges = finish_ranges;
    hooks.hull_device_headroom = headroom;
    hooks.hull_partition_after = partition_after;
    hooks.hull_finish_batch_rows = batch_rows;
    hooks.hull_range_bytes = range_bytes;
    hooks.hull_bytes_floor = bytes_floor;
    hooks.input_read_bytes = input_read;
    hooks.hull_fail_reductions = fail_reductions;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    build(b);
    std::vector<Input> inputs;
    Chunks* chunks = nullptr;
    if ((reads & 9) != 0) {
      inputs = {{kHq, t.hq}};
      if ((reads & 1) != 0) inputs.push_back({kHc, t.hc});
      chunks = fine ? &t.hq_fine : &t.hq_chunks;
    } else {
      inputs = {{sb::kTrip, t.trip}};
      if ((reads & 2) != 0) inputs.push_back({kVend, t.vend});
      chunks = fine ? &t.trip_fine : &t.trip_chunks;
    }
    // The injected headroom changes as each chunk is pulled.
    if (streamed && !headrooms.empty()) {
      hooks.hull_device_headroom = headrooms.front();
      chunks->loader = [&hooks, chunks, this](std::size_t i, std::uint64_t* first) {
        hooks.hull_device_headroom = headrooms[i % headrooms.size()];
        cugeo_geometry_cudf_table_retain(chunks->tables[i]);
        *first = chunks->firsts[i];
        return chunks->tables[i];
      };
    }
    auto const started = std::chrono::steady_clock::now();
    auto run = ex.run(b, inputs, streamed ? chunks : nullptr);
    chunks->loader = nullptr;
    stage::set_stage_runtime_test_hooks(nullptr);
    if (std::getenv("HULL_TOP_K_TELEMETRY") != nullptr) {
      auto const& h = hooks.hull;
      std::printf("telemetry: %.1f ms, reductions %llu, bits %llu, spilled rows %llu, "
                  "finish ranges %llu\n",
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
                      .count(),
                  static_cast<unsigned long long>(h.reductions),
                  static_cast<unsigned long long>(h.partition_bits),
                  static_cast<unsigned long long>(h.spilled_rows),
                  static_cast<unsigned long long>(h.finish_ranges));
    }
    return {std::move(run), hooks};
  }
};

// The spill sections compare every case with the oracle (full), or only
// hq5 (an Int64 key join, also through a Project), hq_text_key (a Text key
// join), hq_tip_year (no join) and hq5_keyless (merge).
enum class Scope { full, merge };

bool oracle_checked(Scope scope, char const* name) {
  if (scope == Scope::full) return true;
  for (auto const* kept : {"hq5", "hq_text_key", "hq_tip_year", "hq5_keyless"}) {
    if (std::strcmp(name, kept) == 0) return true;
  }
  return false;
}

// Every case (of `scope`), resident and streamed, equals the oracle.
// `part` of `parts`: the cases whose index is `part` modulo `parts`.
void oracle_cases(Runner& r, std::string const& pass, Scope scope = Scope::full,
                  std::size_t part = 0, std::size_t parts = 1) {
  auto const* only = std::getenv("HULL_TOP_K_CASES");  // a comma list, to reproduce
  auto const all = cases();
  for (std::size_t i = part; i < all.size(); i += parts) {
    auto const& c = all[i];
    if (only != nullptr &&
        std::string{","}.append(only).append(",").find(std::string{","} + c.name + ",") ==
            std::string::npos) {
      continue;
    }
    if (!oracle_checked(scope, c.name)) continue;
    for (auto const streamed : {false, true}) {
      auto const label = c.label + (streamed ? " streamed" : " resident") + pass;
      auto const observed = r.run(program(c.shape), c.reads, streamed);
      compare_case(label, observed.run, find_case(c.name), c.options);
    }
  }
}

// One- to three-row chunks, three-pair join pages and the member state
// merged, and so reduced, after every frame: the same answers, and each
// mechanism ran (path-reached guards, not counts).
// `part` of `parts`: the oracle cases oracle_cases runs for it; part 0 also
// runs the telemetry run.
void stress(Runner& r, std::size_t part, std::size_t parts) {
  r.fine = true;
  r.merge_rows = 1;
  r.page_capacity = 3;
  oracle_cases(r, " (stress)", Scope::full, part, parts);
  if (part != 0) {
    r.reset();
    return;
  }
  auto const observed = r.run(program(cases().front().shape), 1, true);
  compare_case("hq5 stress telemetry run", observed.run, find_case("hq5"), {{3}, {}, {}});
  CHECK(observed.hooks.hull_reductions >= 3, "hull reductions %llu",
        static_cast<unsigned long long>(observed.hooks.hull_reductions));
  CHECK(observed.hooks.equi_join_pages > 4, "EQUI_JOIN pages %llu",
        static_cast<unsigned long long>(observed.hooks.equi_join_pages));
  g_checks += 2;
  r.reset();
}

// `streamed`: the streamed, reduced run's injections (the `calls` share of
// them), else the resident's.
void faults(Runner& r, Context const& context, bool streamed, FaultCalls calls = {}) {
  auto const baseline = context.spatial_owned_bytes();
  auto const shape = cases().front().shape;
  {
    r.merge_rows = streamed ? 1 : 0;
    r.fine = streamed;
    inject_every_spatial_call(
        std::string{"faults hq5"} + (streamed ? " streamed, reduced" : ""), 3,
        [&](std::uint64_t n) {
          auto observed = r.run(program(shape), 1, streamed, n);
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls,
                          observed.hooks.hull.abandoned_reductions +
                              observed.hooks.hull.room_retries +
                              observed.hooks.hull.group_splits +
                              observed.hooks.hull.area_splits +
                              observed.hooks.hull.finish_narrowings +
                              observed.hooks.hull.parted_finishes};
        },
        [&](std::string const& check, Run const& run) {
          compare_case(check, run, find_case("hq5"), {{3}, {}, {}});
        },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); },
        calls);
  }
  r.reset();
}

// The build input on the left (probe right, streamed right), HAVING that
// drops every group, keyless HAVING that drops the one group.
void swapped_and_empty(Runner& r) {
  auto const q5_order = std::vector<OrderKey>{desc(3), asc(0), asc(2)};
  for (auto const prelude : {false, true}) {
    auto shape = q5({rows_above(2)}, q5_order, 8);
    shape.swap = true;
    shape.prelude = prelude;
    for (auto const streamed : {false, true}) {
      for (auto const stress : {false, true}) {
        r.fine = stress;
        r.merge_rows = stress ? 1 : 0;
        r.page_capacity = stress ? 3 : 0;
        auto const label = std::string{"hq5 swapped"} + (prelude ? " prelude" : "") +
                           (streamed ? " streamed" : " resident") + (stress ? " stress" : "");
        auto const observed = r.run(program(shape), 1, streamed);
        compare_case(label, observed.run, find_case("hq5"), {{3}, {}, {}});
        r.reset();
      }
    }
  }
  for (auto const keyless : {false, true}) {
    auto shape = q5({rows_above(1000)}, q5_order, 8);
    if (keyless) {
      shape.keys.clear();
      shape.order = {asc(0)};
    }
    for (auto const streamed : {false, true}) {
      auto const label = std::string{"having-all-dropped"} + (keyless ? " keyless" : "") +
                         (streamed ? " streamed" : " resident");
      auto const observed = r.run(program(shape), 1, streamed);
      CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS, "[%s] %d %s", label.c_str(), observed.run.status,
            observed.run.message.c_str());
      CHECK(observed.run.result.has_value() && observed.run.result->rows == 0, "[%s] rows %llu",
            label.c_str(),
            static_cast<unsigned long long>(observed.run.result ? observed.run.result->rows : 99));
      ++g_checks;
    }
  }
}

// The hull state partitioned from the first frame into 4 or 8 ranges, none,
// the last or all of them spilled to the host after every frame, finished
// one range at a time or as device memory allows; then the automatic path
// under an injected 1-byte device headroom (partition by the state, spill
// every range, finish range by range). Every case of `scope`, resident and
// streamed, equals the oracle, and hq5 (totally ordered) equals its
// unspilled run bit for bit. `part` of `parts`: the
// modes whose index is `part` modulo `parts`.
void spill(Runner& r, Scope scope, std::size_t part = 0, std::size_t parts = 1) {
  auto const hq5 = cases().front().shape;
  Observed const baseline[2] = {r.run(program(hq5), 1, false), r.run(program(hq5), 1, true)};
  struct Mode final {
    std::uint32_t bits;
    std::uint64_t spill;
    std::uint64_t finish;
    bool fine;
    std::uint64_t headroom;
  };
  constexpr auto kAll = ~std::uint64_t{0};
  std::vector<Mode> const modes{{2, 0, 1, false, 0}, {2, 1, 0, false, 0}, {2, 1, 1, true, 0},
                                {3, kAll, 1, false, 0}, {3, kAll, 0, true, 0}, {0, 0, 0, false, 1}};
  CHECK(part < parts && part < modes.size(), "spill part %zu/%zu selects no mode", part, parts);
  for (auto i = part; i < modes.size(); i += parts) {
    auto const& mode = modes[i];
    auto const tag = " (spill bits " + std::to_string(mode.bits) + ", spill " +
                     (mode.spill == kAll ? std::string{"all"} : std::to_string(mode.spill)) +
                     ", finish " + std::to_string(mode.finish) + (mode.fine ? ", fine" : "") +
                     (mode.headroom != 0 ? ", headroom 1" : "") + ")";
    auto set = [&] {
      r.reset();
      r.partition_bits = mode.bits;
      r.spill_ranges = mode.spill;
      r.finish_ranges = mode.finish;
      r.headroom = mode.headroom;
      // Under the 1-byte headroom, no bytes floor: the finish goes range by
      // range (the `schedules` section runs the floor).
      r.bytes_floor = mode.headroom != 0 ? 1 : 0;
      r.fine = mode.fine;
      r.merge_rows = mode.fine ? 1 : 0;
    };
    set();
    oracle_cases(r, tag, scope);
    for (auto const streamed : {false, true}) {
      set();
      auto const observed = r.run(program(hq5), 1, streamed);
      auto const label = "hq5" + std::string{streamed ? " streamed" : " resident"} + tag;
      same_result(label, observed.run, baseline[streamed ? 1 : 0].run);
      // Path-reached guards: the state was partitioned into at least the
      // forced bits (by the state under the headroom), spilled exactly when
      // the mode spills, and a forced range-by-range finish took at least one
      // step per forced range (more than one under the headroom).
      auto const& hull = observed.hooks.hull;
      CHECK(mode.headroom != 0 ? hull.partition_bits != 0 : hull.partition_bits >= mode.bits,
            "[%s] partition bits %llu", label.c_str(),
            static_cast<unsigned long long>(hull.partition_bits));
      CHECK((mode.spill != 0 || mode.headroom != 0) == (hull.spilled_rows != 0),
            "[%s] spilled rows %llu", label.c_str(),
            static_cast<unsigned long long>(hull.spilled_rows));
      CHECK(mode.headroom != 0  ? hull.finish_ranges > 1
            : mode.finish == 1 ? hull.finish_ranges >= (std::uint64_t{1} << mode.bits)
                               : true,
            "[%s] finish ranges %llu", label.c_str(),
            static_cast<unsigned long long>(hull.finish_ranges));
      g_checks += 3;
    }
  }
  r.reset();
}

// Exhaustion at the last streamed chunk. Its first pull
// is refused for device memory: the hull state spills and the same chunk is
// pulled again, and the result equals the unrefused run, also when every
// state merge and reduction runs out of device memory (the rows then stay
// and spill unreduced, as they do when every range spills every frame). A
// pull that never fits fails with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED once nothing more can spill, and
// the context stays usable. The chunk read size counts in the working
// reserve: under a fixed headroom the state spills only when the read does
// not fit beside the frames' reserve.
void exhaustion(Runner& r) {
  auto const hq5 = cases().front().shape;
  auto& chunks = r.t.hq_chunks;
  {
    std::string const label{"hq5"};
    r.reset();
    auto const baseline = r.run(program(hq5), 1, true);
    compare_case(label + " baseline", baseline.run, find_case("hq5"), {{3}, {}, {}});
    CHECK(baseline.hooks.hull.spilled_rows == 0 && baseline.hooks.input_reclaims == 0,
          "[%s] baseline spilled %llu rows", label.c_str(),
          static_cast<unsigned long long>(baseline.hooks.hull.spilled_rows));
    chunks.exhaust_chunk = chunks.tables.size() - 1;
    chunks.exhaust_pulls = 1;
    // A cugeo-geometry-cuda capacity refusal (a WKB decode at the device memory
    // limit) is reclaimed as an allocation failure is.
    for (auto const status : {CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED}) {
      chunks.exhaust_status = status;
      auto const once = r.run(program(hq5), 1, true);
      same_result(label + " last chunk refused once", once.run, baseline.run);
      CHECK(chunks.exhausted == 1 && once.hooks.input_reclaims == 1 &&
                once.hooks.hull.spilled_rows != 0 && once.hooks.hull.abandoned_reductions == 0,
            "[%s] status %d refused %zu, reclaims %llu, spilled %llu rows", label.c_str(),
            status, chunks.exhausted, static_cast<unsigned long long>(once.hooks.input_reclaims),
            static_cast<unsigned long long>(once.hooks.hull.spilled_rows));
    }
    chunks.exhaust_status = CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    // Every merge and reduction runs out of memory: the ranges keep their
    // rows and spill unreduced (the spill-all case below reaches the
    // reductions).
    r.fail_reductions = true;
    auto const unreduced = r.run(program(hq5), 1, true);
    same_result(label + " refused once, reductions failing", unreduced.run, baseline.run);
    CHECK(chunks.exhausted == 1 && unreduced.hooks.input_reclaims == 1 &&
              unreduced.hooks.hull.spilled_rows != 0,
          "[%s] reductions failing: reclaims %llu, spilled %llu rows, abandoned %llu",
          label.c_str(), static_cast<unsigned long long>(unreduced.hooks.input_reclaims),
          static_cast<unsigned long long>(unreduced.hooks.hull.spilled_rows),
          static_cast<unsigned long long>(unreduced.hooks.hull.abandoned_reductions));
    r.fail_reductions = false;
    chunks.exhaust_pulls = 1000;
    auto const never = r.run(program(hq5), 1, true);
    CHECK(never.run.status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED && chunks.exhausted == 2,
          "[%s] never fits: status %d after %zu pulls: %s", label.c_str(), never.run.status,
          chunks.exhausted, never.run.message.c_str());
    // A producer that advances on a refused pull is caught, never skipped:
    // the retried chunk does not start where the refused one did, or the
    // stream ends before its declared rows.
    chunks.exhaust_pulls = 1;
    chunks.exhaust_advances = true;
    for (auto const at : {chunks.tables.size() - 2, chunks.tables.size() - 1}) {
      chunks.exhaust_chunk = at;
      auto const skipped = r.run(program(hq5), 1, true);
      CHECK(skipped.run.status == CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH && chunks.exhausted == 1,
            "[%s] advancing refusal at chunk %zu: status %d: %s", label.c_str(), at,
            skipped.run.status, skipped.run.message.c_str());
    }
    chunks.exhaust_advances = false;
    chunks.exhaust_chunk = chunks.exhaust_pulls = 0;
    auto const after = r.run(program(hq5), 1, true);
    same_result(label + " after an exhausted run", after.run, baseline.run);
    for (auto const read : {std::uint64_t{0}, std::uint64_t{64} << 20}) {
      r.reset();
      r.headroom = std::uint64_t{64} << 20;
      r.input_read = read;
      auto const observed = r.run(program(hq5), 1, true);
      same_result(label + " read " + std::to_string(read), observed.run, baseline.run);
      CHECK((read != 0) == (observed.hooks.hull.spilled_rows != 0),
            "[%s] read %llu: spilled %llu rows", label.c_str(),
            static_cast<unsigned long long>(read),
            static_cast<unsigned long long>(observed.hooks.hull.spilled_rows));
    }
    // Every range spills after every frame, and every merge and reduction
    // fails.
    r.reset();
    r.partition_bits = 3;
    r.spill_ranges = ~std::uint64_t{0};
    r.finish_ranges = 1;
    r.fine = true;
    r.merge_rows = 1;
    r.fail_reductions = true;
    auto const spilled = r.run(program(hq5), 1, true);
    same_result(label + " spill all, reductions failing", spilled.run, baseline.run);
    CHECK(spilled.hooks.hull.abandoned_reductions != 0 && spilled.hooks.hull.spilled_rows != 0,
          "[%s] spill all: abandoned %llu, spilled %llu rows", label.c_str(),
          static_cast<unsigned long long>(spilled.hooks.hull.abandoned_reductions),
          static_cast<unsigned long long>(spilled.hooks.hull.spilled_rows));
    g_checks += 9;
  }
  r.reset();
}

// The chunk read size the working reserves count is measured from the
// chunks the producer returns, whatever made them: here tables imported from
// host memory (no Parquet read). The measure covers at least each chunk's two
// INT64 columns and its points' coordinates (the SDK reports the device bytes
// a point object owns: whole pinned pages without a pool, 256-byte
// allocations through the context's pool), and the reserves use it: at the
// least headroom under which a 1-byte read size (the override) does not
// spill, the measured read size makes the state spill.
void chunk_size(Runner& r) {
  auto const hq5 = cases().front().shape;
  for (auto const fine : {false, true}) {
    auto const label = std::string{"hq5 "} + (fine ? "fine" : "coarse") + " chunks";
    auto const& chunks = fine ? r.t.hq_fine : r.t.hq_chunks;
    std::uint64_t most_rows = 0;
    for (std::size_t i = 0; i < chunks.firsts.size(); ++i) {
      auto const end = i + 1 < chunks.firsts.size() ? chunks.firsts[i + 1] : chunks.total_rows;
      most_rows = std::max<std::uint64_t>(most_rows, end - chunks.firsts[i]);
    }
    r.reset();
    r.fine = fine;
    auto const observed = r.run(program(hq5), 1, true);
    compare_case(label, observed.run, find_case("hq5"), {{3}, {}, {}});
    auto const bytes = observed.hooks.input_chunk_bytes;
    CHECK(bytes >= most_rows * (2 * sizeof(std::int64_t) + 2 * sizeof(double)) &&
              observed.hooks.input_read_used == bytes,
          "[%s] chunk bytes %llu for %llu rows, read used %llu", label.c_str(),
          static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(most_rows),
          static_cast<unsigned long long>(observed.hooks.input_read_used));
    auto const bounded = [&](std::uint64_t headroom, std::uint64_t read) {
      r.reset();
      r.fine = fine;
      r.headroom = headroom;
      r.input_read = read;
      auto run = r.run(program(hq5), 1, true);
      auto const tag = label + " headroom " + std::to_string(headroom) + ", read " +
                       (read == 0 ? "measured" : "1 byte");
      compare_case(tag, run.run, find_case("hq5"), {{3}, {}, {}});
      CHECK(run.hooks.input_read_used == (read == 0 ? bytes : read),
            "[%s] read used %llu (chunk %llu)", tag.c_str(),
            static_cast<unsigned long long>(run.hooks.input_read_used),
            static_cast<unsigned long long>(bytes));
      return run.hooks.hull.spilled_rows;
    };
    // A 1-byte headroom spills whatever the read size; `fits` is the least
    // headroom found above `spills` under which the 1-byte read does not.
    std::uint64_t spills = 1;
    std::uint64_t fits = std::uint64_t{1} << 10;
    CHECK(bounded(spills, 1) != 0, "[%s] a 1-byte headroom did not spill", label.c_str());
    while (bounded(fits, 1) != 0) {
      spills = fits;
      fits *= 2;
      CHECK(fits <= (std::uint64_t{1} << 40), "[%s] no headroom fits the 1-byte read",
            label.c_str());
    }
    while (fits - spills > 1) {
      auto const middle = spills + (fits - spills) / 2;
      (bounded(middle, 1) != 0 ? spills : fits) = middle;
    }
    auto const spilled = bounded(fits, 0);
    CHECK(spilled != 0, "[%s] headroom %llu: the measured read (chunk %llu) spilled no rows",
          label.c_str(), static_cast<unsigned long long>(fits),
          static_cast<unsigned long long>(bytes));
    g_checks += 3;
  }
  r.reset();
}

// An exact arithmetic call typed as the SQL frontend types it.
std::uint64_t exact_call(StageProgramBuilder& b, char const* name, std::uint64_t l,
                         std::uint64_t r) {
  namespace sd = cugeo::geometry::cudf::detail;
  auto const x = b.occurrence_type(l);
  auto const y = b.occurrence_type(r);
  auto const overload = sd::exact_overload(*sd::exact_op(name), {x.logical, x.precision, x.scale},
                                           {y.logical, y.precision, y.scale});
  CHECK(overload.has_value(), "no exact overload for %s", name);
  sb::Type result{overload->result.logical, overload->result.precision, overload->result.scale,
                  0, 0, sb::any_nullable(b, {l, r})};
  return b.call(name, std::string(overload->detail), {l, r}, result);
}

// GROUP BY custkey * 0 / (custkey * 2500) (NUMERIC): 0 at display scale 20
// for custkey 1..3 and 24 for custkey 4..8 (a five-digit divisor), so one
// group printed at scale 24, and the NULL group, resident and streamed, also
// in one- to three-row chunks.
void numeric_key(Runner& r) {
  Shape shape;
  shape.keys = {{[](StageProgramBuilder& b, std::uint64_t row) {
                   auto const key = b.call("core:to_decimal", "integer_to_decimal",
                                           {b.field_in(row, kHqKey)}, sb::decimal(19, 0, true));
                   auto const zero = b.literal(sb::decimal(1, 0, false), true, sb::signed_bits(0));
                   auto const factor = b.literal(sb::decimal(4, 0, false), true,
                                                 sb::signed_bits(2500));
                   return exact_call(b, "core:divide", exact_call(b, "core:multiply", key, zero),
                                     exact_call(b, "core:multiply", key, factor));
                 },
                 sb::numeric(true)}};
  shape.point = hq_dropoff();
  shape.order = {desc(1), asc(0)};
  shape.limit = 10;
  for (auto const fine : {false, true}) {
    for (auto const streamed : {false, true}) {
      r.fine = fine;
      auto const label = std::string{"numeric key"} + (streamed ? " streamed" : " resident") +
                         (fine ? " fine" : "");
      auto const observed = r.run(program(shape), 8, streamed);
      CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result.has_value(),
            "[%s] status %d (%s)", label.c_str(), observed.run.status,
            observed.run.message.c_str());
      if (!observed.run.result.has_value()) continue;
      auto const& result = *observed.run.result;
      std::vector<std::string> keys;
      for (std::size_t row = 0; row < result.rows; ++row) {
        keys.push_back(result.columns[0].valid(row) ? result.columns[0].text(row) : "NULL");
      }
      std::sort(keys.begin(), keys.end());
      CHECK(keys == (std::vector<std::string>{"0.000000000000000000000000", "NULL"}),
            "[%s] %zu groups", label.c_str(), keys.size());
      ++g_checks;
    }
  }
  r.reset();
}

#include "live_stage_hull_top_k_modes.inc"

// The adversarial modes (a section each) and the streamed fault injections
// run as this many sections.
constexpr std::size_t kAdversarialParts = 13;
constexpr std::uint64_t kFaultParts = 3;
constexpr std::size_t kStressParts = 3;
constexpr std::size_t kSpillMergeParts = 6;

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  HullTables t;
  t.hq = import_hq(context, 0, oracle::kHqRows);
  t.hc = import_hc(context);
  t.trip = import_trip(context, 0, oracle::kTripRows);
  t.vend = import_vend(context);
  auto const hq = [&](std::size_t begin, std::size_t end) { return import_hq(context, begin, end); };
  auto const trips = [&](std::size_t begin, std::size_t end) {
    return import_trip(context, begin, end);
  };
  t.hq_chunks = chunks_of(kHq, oracle::kHqRows, {0, 50, 50, 111, oracle::kHqRows}, hq);
  t.hq_fine = chunks_of(kHq, oracle::kHqRows, fine_bounds(oracle::kHqRows), hq);
  t.trip_chunks = chunks_of(sb::kTrip, oracle::kTripRows, {0, 17, 17, 30, oracle::kTripRows}, trips);
  t.trip_fine = chunks_of(sb::kTrip, oracle::kTripRows, fine_bounds(oracle::kTripRows), trips);
  {
    Executor executor{context};
    Runner runner{executor, t};
    sections("oracle", [&] { oracle_cases(runner, ""); });
    sections("swapped", [&] { swapped_and_empty(runner); });
    for (std::size_t part = 0; part < kStressParts; ++part) {
      auto const name = "stress_" + std::to_string(part);
      sections(name.c_str(), [&] { stress(runner, part, kStressParts); });
    }
    sections("spill", [&] { spill(runner, Scope::full); });
    for (std::size_t part = 0; part < kSpillMergeParts; ++part) {
      auto const name = "spill_merge_" + std::to_string(part);
      sections.named_only(name.c_str(),
                          [&] { spill(runner, Scope::merge, part, kSpillMergeParts); });
    }
    sections("exhaustion", [&] { exhaustion(runner); });
    sections("chunk_size", [&] { chunk_size(runner); });
    sections("numeric_key", [&] { numeric_key(runner); });
    sections("faults", [&] { faults(runner, context, false); });
    for (std::uint64_t part = 0; part < kFaultParts; ++part) {
      auto const name = "faults_streamed_" + std::to_string(part);
      sections(name.c_str(), [&] { faults(runner, context, true, {part, kFaultParts}); });
    }
    for (std::size_t part = 0; part < kAdversarialParts; ++part) {
      auto const name = "adversarial_" + std::to_string(part);
      sections(name.c_str(),
               [&] { adversarial(runner, part, kAdversarialParts, Scope::full); });
    }
    sections.named_only("adversarial_merge", [&] { adversarial(runner, 0, 9, Scope::merge); });
    for (std::size_t part = 0; part < kScheduleParts; ++part) {
      auto const shares = part == kSplitSchedule ? kSplitScheduleShares : std::size_t{1};
      for (std::size_t share = 0; share < shares; ++share) {
        auto const name = "schedules_" + std::to_string(part) +
                          (shares == 1 ? std::string{} : "_" + std::to_string(share));
        sections(name.c_str(), [&] { schedules(runner, part, share, shares); });
      }
    }
  }
  sections.finish();
  for (auto* chunks : {&t.hq_chunks, &t.hq_fine, &t.trip_chunks, &t.trip_fine}) {
    for (auto* chunk : chunks->tables) cugeo_geometry_cudf_table_release(chunk);
  }
  cugeo_geometry_cudf_table_release(t.vend);
  cugeo_geometry_cudf_table_release(t.trip);
  cugeo_geometry_cudf_table_release(t.hc);
  cugeo_geometry_cudf_table_release(t.hq);
  std::printf("grouped hull area TopK (PostgreSQL oracle): %d checks PASS\n", g_checks);
  return 0;
}
