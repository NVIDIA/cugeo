// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_failing_pool.hpp"
#include "../../cuda/tests/sdk/geometry_spans.hpp"
#include "live_stage_occupied.hpp"

// For live_stage_hull_aggregate_limit.inc and _allocator.inc.
#include "device_memory_limit_state.hpp"
#include "device_memory_router.hpp"
#include "native_context_state.hpp"
#include "program_execution_schema.hpp"
#include "spatial_child_allocator.hpp"
#include "stage_plan/stage_hull_vertices.hpp"
#include "stage_plan/stage_merge_spool.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>

#include <rmm/cuda_stream.hpp>

#include <cugeo_geometry_cuda_test_support/lease.hpp>
#include <rmm/error.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/devices>
#include <cuda/memory_pool>
#include <cuda/stream_ref>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <new>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr char const* kHp = "hp";
constexpr char const* kHpRows = "hp_rows";
constexpr char const* kVend = "vend";
constexpr char const* kVendRows = "vend_rows";
constexpr std::uint32_t kHpGrp = 740;
constexpr std::uint32_t kHpPt = 741;
constexpr std::uint32_t kHpKeep = 742;
constexpr std::uint32_t kVendVendor = 700;
constexpr std::uint32_t kVendCode = 701;
constexpr std::uint32_t kVendLabel = 703;
// The hull stage's Aggregate outputs (named through its references) and
// Project outputs.
constexpr std::uint32_t kAggKey = 750;
constexpr std::uint32_t kAggKey2 = 751;
constexpr std::uint32_t kAggCollect = 752;
constexpr std::uint32_t kAggRows = 753;
constexpr std::uint32_t kOutKey = 760;
constexpr std::uint32_t kOutKey2 = 761;
constexpr std::uint32_t kOutArea = 762;
constexpr std::uint32_t kOutRows = 763;
constexpr std::uint32_t kOutArea2 = 764;

struct HullTables final {
  cugeo_geometry_cudf_table* hp{};
  Chunks hp_chunks;
  cugeo_geometry_cudf_table* trip{};
  Chunks trip_chunks;
  // One- to three-row chunks: every group spans several.
  Chunks hp_fine;
  Chunks trip_fine;
  cugeo_geometry_cudf_table* vend{};
  cugeo_geometry_cudf_table* zone{};
};

cugeo_geometry_cudf_table* import_hp(Context const& context, std::size_t begin, std::size_t end) {
  TableImport table(context, end - begin);
  table.text(kHpGrp, "grp", sb::text(true), slice(oracle::kHullGrp, begin, end));
  table.geometry(kHpPt, "pt", true,
                 decode_wkb(context, slice(oracle::kHullPointWkb, begin, end), CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(kHp, kHpRows);
}

cugeo_geometry_cudf_table* import_vend(Context const& context) {
  TableImport table(context, oracle::kVendRows);
  table.text(kVendVendor, "vendor", sb::text(true),
             {oracle::kVendVendor, oracle::kVendVendor + oracle::kVendRows});
  table.fixed<std::int32_t>(kVendCode, "code", sb::int32(true),
                            {std::begin(oracle::kVendCode), std::end(oracle::kVendCode)});
  table.text(kVendLabel, "label", sb::text(false),
             {oracle::kVendLabel, oracle::kVendLabel + oracle::kVendRows});
  return table.import(kVend, kVendRows);
}

Chunks chunks_of(char const* id, std::size_t total, std::vector<std::size_t> const& bounds,
                 std::function<cugeo_geometry_cudf_table*(std::size_t, std::size_t)> const& import) {
  Chunks chunks;
  chunks.input_id = id;
  chunks.total_rows = total;
  append_chunks(chunks, bounds, import);
  return chunks;
}

std::uint64_t hp_read(StageProgramBuilder& b) {
  return b.read(kHp, kHpRows, {{kHpGrp, "grp", sb::text(true)}, {kHpPt, "pt", sb::binary(true)}});
}

std::uint64_t hp_point(StageProgramBuilder& b, std::uint64_t rows) {
  return sb::geom_from_wkb(b, b.field_in(rows, kHpPt), sb::kPointFamily);
}

// Every family, as a plain Geometry column (a Parquet GEOMETRY without a
// narrower declaration) is typed.
constexpr std::uint32_t kAnyFamily =
    CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON |
    CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON |
    CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION;

std::uint64_t hp_geometry(StageProgramBuilder& b, std::uint64_t rows) {
  return sb::geom_from_wkb(b, b.field_in(rows, kHpPt), kAnyFamily);
}

// One hull stage key: its expression (built in the hull stage over the
// input) and its output type.
struct Key final {
  std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)> value;
  sb::Type type;
};

// A hull program composes an AGGREGATE stage, a FILTER stage per HAVING, a
// PROJECT stage, then a SORT stage; with g_value_terms the AGGREGATE carries
// a VALUE term per ST_ConvexHull of its collection (its hull-members
// strategy), else it keeps complete members (DEFAULT).
bool g_value_terms = true;

// The hull composition over `input`: keys, CollectGeometry(point) and
// COUNT(*), then `having` Filters over the Aggregate output, then the Project
// [keys..., hull area, COUNT(*) when `rows`, the hull area again when
// `twice`]. Returns the Project. A keyless AGGREGATE is a SCALAR, a FILTER
// over it ZERO_OR_ONE (HAVING can drop the keyless group), and the PROJECT
// takes its input's kind unless `kind` overrides it.
using Having = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;
std::uint64_t hull_stage(StageProgramBuilder& b, std::uint64_t input, std::vector<Key> const& keys,
                         std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)> const& point,
                         bool rows, std::vector<Having> const& having = {},
                         std::uint64_t kind = 0, bool twice = false) {
  auto const keyless = keys.empty();
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, keyless ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR : CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  std::vector<std::uint64_t> key_values;
  std::vector<sb::FieldSpec> outputs;
  std::uint32_t const key_ids[] = {kAggKey, kAggKey2};
  std::uint32_t const out_ids[] = {kOutKey, kOutKey2};
  for (std::size_t k = 0; k < keys.size(); ++k) {
    key_values.push_back(keys[k].value(b, input));
    outputs.push_back({key_ids[k], "key" + std::to_string(k), keys[k].type});
  }
  auto const geometry = point(b, input);
  outputs.push_back({kAggCollect, "collected", b.occurrence_type(geometry)});
  outputs.back().type.nullable = true;
  outputs.push_back({kAggRows, "rows", sb::int64(false)});
  auto const aggregate = b.aggregate(input, key_values,
                                     {{sb::AggKind::COLLECT, geometry, outputs[keys.size()].type},
                                      {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                     outputs);
  auto grouped = aggregate;
  for (auto const& condition : having) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, keyless ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    grouped = b.filter(grouped, condition(b, grouped));
  }
  if (kind == 0) {
    kind = !keyless          ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS
           : having.empty() ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR
                            : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, kind);
  std::vector<std::uint64_t> hulls(2);
  std::vector<std::uint64_t> items;
  std::vector<sb::FieldSpec> projected;
  for (std::size_t k = 0; k < keys.size(); ++k) {
    items.push_back(b.field_in(grouped, key_ids[k]));
    projected.push_back({out_ids[k], "key" + std::to_string(k), keys[k].type});
  }
  items.push_back(sb::hull_area(b, b.field_in(grouped, kAggCollect), &hulls[0]));
  projected.push_back({kOutArea, "area", sb::float64(true)});
  if (rows) {
    items.push_back(b.field_in(grouped, kAggRows));
    projected.push_back({kOutRows, "rows", sb::int64(false)});
  }
  if (twice) {
    items.push_back(sb::hull_area(b, b.field_in(grouped, kAggCollect), &hulls[1]));
    projected.push_back({kOutArea2, "area2", sb::float64(true)});
  }
  auto const project = b.project(grouped, items, projected);
  if (g_value_terms) {
    for (auto const hull : hulls) {
      if (hull != 0) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, aggregate, hull);
    }
  }
  return project;
}

// The Project's rows ordered by its keys in a SORT stage (none when
// keyless): ascending, NULLs first for the first key (ORDER BY grp NULLS
// FIRST), last for the second (the SQL default).
void sorted_result(StageProgramBuilder& b, std::uint64_t input, std::size_t keys) {
  if (keys == 0) {
    b.result(input);
    return;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<sb::KeySpec> order;
  order.push_back({b.field_in(input, kOutKey), false, true});
  if (keys > 1) order.push_back({b.field_in(input, kOutKey2), false, false});
  b.result(b.sort(input, order));
}

Key grp_key() {
  return {[](StageProgramBuilder& b, std::uint64_t rows) { return b.field_in(rows, kHpGrp); },
          sb::text(true)};
}

using PointOf = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;

Program hp_groups(std::vector<Having> const& having = {}, PointOf const& point = hp_point) {
  return [=](StageProgramBuilder& b) {
    auto const rows = hp_read(b);
    sorted_result(b, hull_stage(b, rows, {grp_key()}, point, true, having), 1);
  };
}

// The hull of the zone boundaries (Polygons) by name, the collected geometry
// declared with `families`.
Program zone_hull(std::uint32_t families) {
  return [=](StageProgramBuilder& b) {
    auto const zones =
        b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kName, zone::kBoundaryWkb}));
    Key name{[](StageProgramBuilder& b2, std::uint64_t r) { return b2.field_in(r, zone::kName); },
             sb::text(false)};
    sorted_result(b,
                  hull_stage(b, zones, {name},
                             [=](StageProgramBuilder& b2, std::uint64_t r) {
                               return sb::geom_from_wkb(b2, b2.field_in(r, zone::kBoundaryWkb),
                                                        families);
                             },
                             false),
                  1);
  };
}

Program hp_keyless(char const* group, std::vector<Having> const& having = {},
                   std::uint64_t kind = 0) {
  return [=](StageProgramBuilder& b) {
    auto const rows = hp_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(rows, sb::compare(b, "core:equal", "text_binary",
                                                 {b.field_in(rows, kHpGrp), b.literal_text(group)}));
    sorted_result(b, hull_stage(b, kept, {}, hp_point, false, having, kind), 0);
  };
}

Program trip_by_vendor() {
  return [](StageProgramBuilder& b) {
    auto const trips =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kVendor, trip::kPickupWkb}));
    Key vendor{[](StageProgramBuilder& b2, std::uint64_t r) { return b2.field_in(r, trip::kVendor); },
               sb::text(true)};
    sorted_result(b, hull_stage(b, trips, {vendor}, pickup_of, true), 1);
  };
}

Program q5() {
  return [](StageProgramBuilder& b) {
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({trip::kVendor, trip::kDropoffWkb,
                                               trip::kPickupTsUs}));
    auto const vend = b.read(kVend, kVendRows,
                             {{kVendVendor, "vendor", sb::text(true)},
                              {kVendLabel, "label", sb::text(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined =
        b.join(trips, vend,
               sb::compare(b, "core:equal", "text_binary",
                           {b.field_in(trips, trip::kVendor), b.field_in(vend, kVendVendor)}),
               CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    Key label{[](StageProgramBuilder& b2, std::uint64_t r) { return b2.field_in(r, kVendLabel); },
              sb::text(false)};
    Key month{[](StageProgramBuilder& b2, std::uint64_t r) {
                return sb::date_trunc(b2, "month", b2.field_in(r, trip::kPickupTsUs));
              },
              sb::timestamp_us(true)};
    sorted_result(b, hull_stage(b, joined, {label, month}, dropoff_of, true), 2);
  };
}

// GROUP BY v.vendor over trip JOIN vend ON t.passengers = v.code, either
// input order: a key of the build side that two matching vend rows share.
Program build_key(bool vend_left) {
  return [=](StageProgramBuilder& b) {
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({trip::kPassengers, trip::kDropoffWkb}));
    auto const vend = b.read(kVend, kVendRows,
                             {{kVendVendor, "vendor", sb::text(true)},
                              {kVendCode, "code", sb::int32(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const on = sb::compare(b, "core:equal", "int32",
                                {b.field_in(vend, kVendCode), b.field_in(trips, trip::kPassengers)});
    auto const joined = vend_left ? b.join(vend, trips, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)
                                  : b.join(trips, vend, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    Key vendor{[](StageProgramBuilder& b2, std::uint64_t r) { return b2.field_in(r, kVendVendor); },
               sb::text(true)};
    sorted_result(b, hull_stage(b, joined, {vendor}, dropoff_of, true), 1);
  };
}

// Float64 keys (NaN, -0/+0, +-inf, NULL), alone and with a Text key.
Program trip_by_tip(bool vendor) {
  return [=](StageProgramBuilder& b) {
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({trip::kVendor, trip::kTip, trip::kPickupWkb}));
    Key tip{[](StageProgramBuilder& b2, std::uint64_t r) { return b2.field_in(r, trip::kTip); },
            sb::float64(true)};
    Key vend{[](StageProgramBuilder& b2, std::uint64_t r) { return b2.field_in(r, trip::kVendor); },
             sb::text(true)};
    std::vector<Key> keys{tip};
    if (vendor) keys.push_back(vend);
    sorted_result(b, hull_stage(b, trips, keys, pickup_of, true), keys.size());
  };
}

// The inputs a program reads (the execution binds exactly those).
enum Reads : unsigned { kReadsHp = 1, kReadsTrip = 2, kReadsVend = 4, kReadsZone = 8 };

struct Runner final {
  Executor& ex;
  HullTables& t;
  // The fine chunks.
  bool fine{};
  // Hull state partitioning and spill (StageRuntimeTestHooks::hull_*).
  std::uint32_t partition_bits{};
  std::uint64_t spill_ranges{};
  std::uint64_t finish_ranges{};
  std::uint64_t headroom{};
  std::uint64_t partition_after{};
  std::uint64_t batch_rows{};
  std::uint64_t range_bytes{};
  std::uint64_t bytes_floor{};
  // Per streamed chunk, the injected device headroom (cycled; none: the
  // constant `headroom`).
  std::vector<std::uint64_t> headrooms{};
  // StageRuntimeTestHooks::hull_area_rows and spill_fail_pieces.
  std::uint64_t area_rows{};
  std::uint64_t spill_fail_pieces{};
  // StageRuntimeTestHooks::merge_rows: resident rows below which no merge,
  // and so no vertex reduction, runs (0: the default).
  std::uint64_t merge_rows{};
  // StageRuntimeTestHooks::aggregate_group_rows (an AGGREGATE folds a frame
  // of more rows in halves).
  std::uint64_t group_rows{};

  Observed run(Program const& build, unsigned reads, char const* streamed_input,
               std::uint64_t fail_call = 0) {
    stage::StageRuntimeTestHooks hooks;
    hooks.faults.fail_spatial_call = fail_call;
    hooks.hull_partition_bits = partition_bits;
    hooks.hull_spill_ranges = spill_ranges;
    hooks.hull_finish_ranges = finish_ranges;
    hooks.hull_device_headroom = headroom;
    hooks.hull_partition_after = partition_after;
    hooks.hull_finish_batch_rows = batch_rows;
    hooks.hull_range_bytes = range_bytes;
    hooks.hull_bytes_floor = bytes_floor;
    hooks.hull_area_rows = area_rows;
    hooks.spill_fail_pieces = spill_fail_pieces;
    hooks.merge_rows = merge_rows;
    hooks.aggregate_group_rows = group_rows;
    stage::set_stage_runtime_test_hooks(&hooks);
    StageProgramBuilder b;
    build(b);
    std::vector<Input> inputs;
    if ((reads & kReadsHp) != 0) inputs.push_back({kHp, t.hp});
    if ((reads & kReadsTrip) != 0) inputs.push_back({sb::kTrip, t.trip});
    if ((reads & kReadsVend) != 0) inputs.push_back({kVend, t.vend});
    if ((reads & kReadsZone) != 0) inputs.push_back({sb::kZone, t.zone});
    Chunks* chunks = nullptr;
    if (streamed_input != nullptr) {
      auto const hp = std::string_view{streamed_input} == kHp;
      chunks = fine ? (hp ? &t.hp_fine : &t.trip_fine) : (hp ? &t.hp_chunks : &t.trip_chunks);
    }
    // The injected headroom changes as each chunk is pulled.
    if (chunks != nullptr && !headrooms.empty()) {
      hooks.hull_device_headroom = headrooms.front();
      chunks->loader = [&hooks, chunks, this](std::size_t i, std::uint64_t* first) {
        hooks.hull_device_headroom = headrooms[i % headrooms.size()];
        cugeo_geometry_cudf_table_retain(chunks->tables[i]);
        *first = chunks->firsts[i];
        return chunks->tables[i];
      };
    }
    auto run = ex.run(b, inputs, chunks);
    if (chunks != nullptr) chunks->loader = nullptr;
    stage::set_stage_runtime_test_hooks(nullptr);
    return {std::move(run), hooks};
  }
};

// Hull areas compare within the Float64 tolerance.
void expect_hull(Runner& r, char const* name, std::string const& label, Program const& build,
                 unsigned reads, std::size_t area_column, char const* streamed_input,
                 CompareOptions options = {}) {
  if (options.approximate.empty()) options.approximate.push_back(area_column);
  auto const form = g_value_terms ? " generic" : " default";
  for (auto const streamed : {false, true}) {
    auto const observed = r.run(build, reads, streamed ? streamed_input : nullptr);
    compare_case(label + form + (streamed ? " streamed" : " resident"), observed.run,
                 find_case(name), options);
  }
}

// HAVING COUNT(*) > `bound`.
Having rows_above(std::int64_t bound) {
  return [=](StageProgramBuilder& b, std::uint64_t g) {
    return sb::compare(b, "core:less_than", "int64",
                       {b.literal(sb::int64(false), true, bound), b.field_in(g, kAggRows)});
  };
}

// hull_having's HAVING count(*) > 2 AND grp IS NOT NULL, as two Filters.
std::vector<Having> hull_having() {
  return {rows_above(2), [](StageProgramBuilder& b, std::uint64_t g) {
            return sb::not_(b, sb::is_null(b, b.field_in(g, kAggKey)));
          }};
}

// The stored hp_srid rows a query reads, by group, as PostGIS's ST_Collect
// and ST_Union read them: the EWKB SRIDs of the present members and the XY
// box of the nonempty ones. `member(row)` is nullopt for a row the query
// filters out, false for a row whose member is NULL.
struct LabelGroup final {
  std::set<std::int32_t> srids;
  double box[4]{INFINITY, INFINITY, -INFINITY, -INFINITY};
  bool nonempty{};
};
std::map<std::string, LabelGroup> label_groups(
    std::function<std::optional<bool>(std::size_t)> const& member) {
  std::map<std::string, LabelGroup> groups;
  for (std::size_t row = 0; row < oracle::kHullSridRows; ++row) {
    auto const kept = member(row);
    if (!kept.has_value()) continue;
    auto& group = groups[oracle::kHullSridGrp[row]];
    auto const wkb = *kept ? unhex(oracle::kHullSridPointWkb[row]) : std::nullopt;
    if (!wkb.has_value()) continue;
    CHECK(wkb->size() >= 21 && (*wkb)[0] == 1, "stored hp_srid row %zu is little-endian EWKB", row);
    auto const word = [&](std::size_t at) {
      std::uint32_t value;
      std::memcpy(&value, wkb->data() + at, sizeof(value));
      return value;
    };
    auto const labelled = (word(1) & 0x20000000u) != 0;
    group.srids.insert(labelled ? static_cast<std::int32_t>(word(5)) : 0);
    double xy[2];
    std::memcpy(xy, wkb->data() + (labelled ? 9 : 5), sizeof(xy));
    if (std::isnan(xy[0]) && std::isnan(xy[1])) continue;  // POINT EMPTY
    group.nonempty = true;
    for (int k = 0; k < 2; ++k) {
      group.box[k] = std::min(group.box[k], xy[k]);
      group.box[k + 2] = std::max(group.box[k + 2], xy[k]);
    }
  }
  return groups;
}

// Cells of an unordered oracle::Case built from `groups`: per group its key,
// its one SRID and, with `box`, its box; NULL for a group with no present
// member.
struct ModelCase final {
  std::string types;
  std::vector<std::string> text;
  std::vector<char const*> cells;
  oracle::Case value(char const* name) {
    cells.clear();
    for (auto const& cell : text) cells.push_back(cell == "\x1e" ? nullptr : cell.c_str());
    return {name, "", "CUGEO_GEOMETRY_CUDF_SUCCESS", false, types.c_str(),
            cells.size() / types.size(), cells.data(), nullptr, nullptr};
  }
};
ModelCase model_case(std::map<std::string, LabelGroup> const& groups, bool box) {
  ModelCase out;
  out.types = box ? "siffff" : "si";
  for (auto const& [key, group] : groups) {
    CHECK(group.srids.size() <= 1, "model group %s has one SRID", key.c_str());
    CHECK(!box || group.srids.empty() || group.nonempty, "model group %s is boxed", key.c_str());
    out.text.push_back(key);
    out.text.push_back(group.srids.empty() ? "\x1e" : std::to_string(*group.srids.begin()));
    if (!box) continue;
    for (auto const value : group.box) {
      char text[64];
      std::snprintf(text, sizeof(text), "%.17g", value);
      out.text.push_back(group.srids.empty() ? "\x1e" : text);
    }
  }
  return out;
}

// Generic AGGREGATE ST_Collect (read by ST_Envelope or ST_ConvexHull, whose
// box is its members' box) and ST_Union over the per-value hp_srid rows,
// apart from the point-hull stage: each group's result carries its members'
// SRID, groups of different SRIDs answer
// together, and a group whose members differ raises PostGIS's mixed-SRID
// error (aggregate-state.md). Successful rows come from the stored EWKB
// rows (label_groups); the ST_Collect errors are the stored hull_srid_*
// captures, raised by ST_Collect before the hull reads it.
void per_value_aggregate_cases(Runner& runner, sb::Type const& type) {
  enum class Rows { groups, interior, guarded, case_null, empty_mixed, empty_nonempty };
  struct Query final {
    char const* name;
    Rows rows;
    bool union_members;
    bool having;
    bool set_srid;
    char const* capture;  // the stored error, or nullptr
    bool hull = false;    // ST_ConvexHull in place of ST_Envelope
    bool terms = false;   // a VALUE term per ST_ConvexHull: HULL_MEMBERS
  };
  Query const queries[]{
      {"envelope groups", Rows::groups, false, false, false, nullptr},
      {"envelope guarded", Rows::guarded, false, false, false, nullptr},
      {"envelope case null", Rows::case_null, false, false, false, nullptr},
      {"envelope set_srid", Rows::groups, false, false, true, nullptr},
      {"hull groups", Rows::groups, false, false, false, nullptr, true},
      {"hull groups members", Rows::groups, false, false, false, nullptr, true, true},
      {"hull mixed members", Rows::interior, false, false, false, nullptr, true, true},
      {"envelope set_srid interior", Rows::interior, false, false, true, nullptr},
      {"envelope mixed", Rows::interior, false, false, false, "hull_srid_mixed"},
      {"envelope having", Rows::interior, false, true, false, "hull_srid_having"},
      {"envelope empty mixed", Rows::empty_mixed, false, false, false, "hull_srid_empty_mixed"},
      {"envelope empty nonempty", Rows::empty_nonempty, false, false, false,
       "hull_srid_empty_nonempty"},
      {"union groups", Rows::groups, true, false, false, nullptr},
      {"union guarded", Rows::guarded, true, false, false, nullptr},
      {"union mixed", Rows::interior, true, false, false, nullptr},
  };
  auto const in_rows = [](Rows rows, std::size_t row) -> std::optional<bool> {
    std::string_view const grp{oracle::kHullSridGrp[row]};
    auto const keep = oracle::kHullSridKeep[row] == 1;
    switch (rows) {
      case Rows::groups:
        if (grp == "zero" || grp == "wgs" || grp == "web" || grp == "nulls") return true;
        return std::nullopt;
      case Rows::interior: return grp == "interior" ? std::optional<bool>{true} : std::nullopt;
      case Rows::guarded:
        return grp == "interior" && keep ? std::optional<bool>{true} : std::nullopt;
      case Rows::case_null: return grp == "interior" ? std::optional<bool>{keep} : std::nullopt;
      case Rows::empty_mixed:
        return grp == "empty_mixed" ? std::optional<bool>{true} : std::nullopt;
      case Rows::empty_nonempty:
        return grp == "empty_nonempty" ? std::optional<bool>{true} : std::nullopt;
    }
    return std::nullopt;
  };
  constexpr std::uint32_t kOutSrid = kOutArea;
  for (auto const& query : queries) {
    Program build = [&](StageProgramBuilder& b) {
      auto rows = b.read(kHp, kHpRows, {{kHpGrp, "grp", sb::text(true)}, {kHpPt, "pt", type},
                                        {kHpKeep, "keep", sb::int32(false)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const equal_group = [&](char const* group) {
        return sb::compare(b, "core:equal", "text_binary",
                           {b.field_in(rows, kHpGrp), b.literal_text(group)});
      };
      auto const keep = [&](StageProgramBuilder& builder, std::uint64_t input) {
        return sb::compare(builder, "core:equal", "int32",
                           {builder.field_in(input, kHpKeep),
                            builder.literal(sb::int32(false), true, 1)});
      };
      std::uint64_t condition{};
      switch (query.rows) {
        case Rows::groups:
          condition = equal_group("zero");
          for (auto const* group : {"wgs", "web", "nulls"}) {
            condition = sb::or_(b, condition, equal_group(group));
          }
          break;
        case Rows::interior:
        case Rows::case_null: condition = equal_group("interior"); break;
        case Rows::guarded: condition = sb::and_(b, equal_group("interior"), keep(b, rows)); break;
        case Rows::empty_mixed: condition = equal_group("empty_mixed"); break;
        case Rows::empty_nonempty: condition = equal_group("empty_nonempty"); break;
      }
      rows = b.filter(rows, condition);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto member = b.field_in(rows, kHpPt);
      auto member_type = type;
      if (query.rows == Rows::case_null) {
        member = b.call("core:case_when", "searched_geometry",
                        {keep(b, rows), member, b.literal(type, false, 0)}, type);
      }
      if (query.set_srid) {
        member_type = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true, true, 4326);
        member = b.call("spatial:set_srid", "geometry_srid_literal",
                        {member, b.literal(sb::int32(false), true, 4326)}, member_type);
      }
      if (query.union_members) {
        member_type.families = sb::kRegionFamilies;
        member = b.call("spatial:buffer", "geometry_float64",
                        {member, b.literal(sb::float64(false), true, sb::float_bits(1.0))},
                        member_type);
      }
      auto const result_type = b.occurrence_type(member);
      auto grouped = b.aggregate(
          rows, {b.field_in(rows, kHpGrp)},
          {{query.union_members ? sb::AggKind::UNION : sb::AggKind::COLLECT, member, result_type},
           {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
          {{kAggKey, "grp", sb::text(true)}, {kAggCollect, "members", result_type},
           {kAggRows, "rows", sb::int64(false)}});
      auto const aggregate = grouped;
      std::vector<std::uint64_t> hulls;
      if (query.having) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        grouped = b.filter(grouped, rows_above(100)(b, grouped));
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const geometry = [&] {
        auto const field = b.field_in(grouped, kAggCollect);
        if (query.union_members) return field;
        auto const call = b.call(query.hull ? "spatial:convex_hull" : "spatial:envelope",
                                 "planar_geometry", {field}, result_type);
        if (query.hull) hulls.push_back(call);
        return call;
      };
      std::vector<std::uint64_t> items{b.field_in(grouped, kAggKey),
                                       b.call("spatial:srid", "geometry", {geometry()},
                                              sb::int32(true))};
      std::vector<sb::FieldSpec> outputs{{kOutKey, "grp", sb::text(true)},
                                         {kOutSrid, "srid", sb::int32(true)}};
      if (!query.union_members) {
        std::uint32_t id = kOutSrid + 10;
        for (auto const* bound : {"spatial:xmin", "spatial:ymin", "spatial:xmax", "spatial:ymax"}) {
          items.push_back(b.call(bound, "geometry", {geometry()}, sb::float64(true)));
          outputs.push_back({id, std::string{bound}.substr(8), sb::float64(true)});
          ++id;
        }
      }
      auto const project = b.project(grouped, items, outputs);
      if (query.terms) {
        for (auto const hull : hulls) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, aggregate, hull);
      }
      b.result(project);
    };
    auto groups = label_groups([&](std::size_t row) { return in_rows(query.rows, row); });
    if (query.set_srid) {
      for (auto& [key, group] : groups) {
        if (!group.srids.empty()) group.srids = {4326};
      }
    }
    auto const mixed = std::any_of(groups.begin(), groups.end(),
                                   [](auto const& entry) { return entry.second.srids.size() > 1; });
    CHECK(mixed == (query.capture != nullptr || (query.rows == Rows::interior && !query.set_srid)),
          "[%s] stored rows' labels", query.name);
    // Resident, one-row streamed chunks, and streamed with partitioned,
    // spilled state finished one range at a time.
    for (int mode = 0; mode != 3; ++mode) {
      runner.partition_bits = mode == 2 ? 2 : 0;
      runner.spill_ranges = mode == 2 ? ~std::uint64_t{0} : 0;
      runner.finish_ranges = mode == 2 ? 1 : 0;
      runner.merge_rows = query.terms ? 1 : 0;
      auto const observed = runner.run(build, kReadsHp, mode == 0 ? nullptr : kHp);
      auto const label = std::string{query.name} + " mode " + std::to_string(mode);
      CHECK(!query.terms || observed.run.status != CUGEO_GEOMETRY_CUDF_SUCCESS ||
                observed.hooks.hull_reductions != 0,
            "[%s] HULL_MEMBERS reduced its Point members", label.c_str());
      if (query.capture != nullptr) {
        CompareOptions options;
        options.unordered_collect_srid_labels = true;
        compare_or_status(label, observed.run, find_case(query.capture), options);
      } else if (mixed) {
        expect_status(CUGEO_GEOMETRY_CUDF_MIXED_SRID, observed.run, label);
        for (auto const srid : groups.at("interior").srids) {
          CHECK(observed.run.message.find(std::to_string(srid)) != std::string::npos,
                "[%s] the error names SRID %d: %s", label.c_str(), srid,
                observed.run.message.c_str());
        }
      } else {
        auto model = model_case(groups, !query.union_members);
        compare_case(label, observed.run, model.value(query.name));
      }
    }
  }
  runner.partition_bits = 0;
  runner.spill_ranges = 0;
  runner.finish_ranges = 0;
  runner.merge_rows = 0;
}

// The stored hp_srid case `name`'s program over the hp table's `type` column, in
// the form g_value_terms selects.
Program hull_srid_program(char const* name, sb::Type type) {
  return [=](StageProgramBuilder& b) {
    auto rows=b.read(kHp,kHpRows,{{kHpGrp,"grp",sb::text(true)},
        {kHpPt,"pt",type},{kHpKeep,"keep",sb::int32(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER,CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const equal_group=[&](char const* group) {
      return sb::compare(b,"core:equal","text_binary",{b.field_in(rows,kHpGrp),b.literal_text(group)});
    };
    auto condition=equal_group(std::strcmp(name,"hull_srid_groups")==0 ? "zero" :
        std::strcmp(name,"hull_srid_nulls")==0 ? "nulls" :
        std::strcmp(name,"hull_srid_empty_mixed")==0 ? "empty_mixed" :
        std::strcmp(name,"hull_srid_empty_nonempty")==0 ? "empty_nonempty" :
        std::strcmp(name,"hull_srid_nonfinite_null")==0 ? "nonfinite_null" :
        std::strcmp(name,"hull_srid_nonfinite_zero")==0 ? "nonfinite_zero" : "interior");
    if (std::strcmp(name,"hull_srid_groups")==0) {
      for (auto const* group : {"wgs","web","nulls","empty_uniform"})
        condition=sb::or_(b,condition,equal_group(group));
    }
    if (std::strcmp(name,"hull_srid_guarded")==0) {
      auto const keep=sb::compare(b,"core:equal","int32",
          {b.field_in(rows,kHpKeep),b.literal(sb::int32(false),true,1)});
      condition=sb::and_(b,condition,keep);
    }
    rows=b.filter(rows,condition);
    PointOf point=[=](StageProgramBuilder& builder,std::uint64_t input) {
      auto value=builder.field_in(input,kHpPt);
      if (std::strcmp(name,"hull_srid_case_null")==0) {
        auto const keep=sb::compare(builder,"core:equal","int32",
            {builder.field_in(input,kHpKeep),builder.literal(sb::int32(false),true,1)});
        value=builder.call("core:case_when","searched_geometry",
            {keep,value,builder.literal(type,false,0)},type);
      }
      return value;
    };
    std::vector<Having> having;
    if (std::strcmp(name,"hull_srid_having")==0) having.push_back(rows_above(100));
    sorted_result(b,hull_stage(b,rows,{grp_key()},point,true,having),1);
  };
}

// Streamed hp_srid "interior" rows whose first frames each carry the uniform
// SRID 4326 (rows 0 to 3) and whose last frame (row 23, SRID 3857, and the
// NULL row 24) is a uniform 3857 frame or a per-value frame: HULL_MEMBERS'
// side table takes its uniform path, reductions and merges included, until
// the last frame, which must still raise the stored mixed-SRID error, with or
// without a HAVING that keeps no group (aggregate-state.md). Without row 23
// every frame is uniform and the stored guarded answer holds.
void uniform_then_mixed_frames(Executor& executor, Context const& context) {
  auto type=sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT,true);
  type.unknown_crs=true;
  enum class Last { uniform, per_value, none };
  for (auto const last : {Last::uniform, Last::per_value, Last::none}) {
    std::vector<std::size_t> picked{0,1,2,3,24};
    if (last!=Last::none) picked.insert(picked.end()-1,23);
    auto const rows_of=[&](auto const* column,std::size_t first,std::size_t end) {
      std::vector<std::remove_cvref_t<decltype(column[0])>> out;
      for (auto i=first;i<end;++i) out.push_back(column[picked[i]]);
      return out;
    };
    auto const import=[&](std::size_t first,std::size_t end,bool whole) {
      auto const later=end>4;
      auto const mode=whole || (later && last==Last::per_value) ? CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE
                                                                : CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
      auto const srid=mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ? 0 : later && last==Last::uniform ? 3857 : 4326;
      TableImport table(context,end-first);
      table.text(kHpGrp,"grp",sb::text(true),rows_of(oracle::kHullSridGrp,first,end));
      table.fixed<std::int32_t>(kHpKeep,"keep",sb::int32(false),rows_of(oracle::kHullSridKeep,first,end));
      table.geometry(kHpPt,"pt",true,
          decode_wkb(context,rows_of(oracle::kHullSridPointWkb,first,end),CUGEO_GEOMETRY_CUDA_POINT,srid,nullptr,0,nullptr,mode),
          srid,std::nullopt,0,nullptr,true);
      return table.import(kHp,kHpRows);
    };
    HullTables tables;
    tables.hp=import(0,picked.size(),true);
    tables.hp_chunks=chunks_of(kHp,picked.size(),{0,0,1,2,3,4,picked.size()},
        [&](std::size_t first,std::size_t end) { return import(first,end,false); });
    Runner runner{executor,tables,{},{},{},{},{},{},{},{},{},{},{},{}};
    auto const last_name=last==Last::uniform ? " last uniform" : last==Last::per_value ? " last per-value" : " all uniform";
    for (auto const terms : {true, false}) {
      g_value_terms = terms;
      auto const form_name = terms ? " generic" : " default";
      auto const names=last==Last::none ? std::vector<char const*>{"hull_srid_guarded"}
                                        : std::vector<char const*>{"hull_srid_mixed","hull_srid_having"};
      for (auto const* name : names) {
        auto const build=hull_srid_program(name,type);
        // Streamed: one frame per row, then the last. Modes 2 and 3 set the
        // merge threshold to one row (growth and back-off still decide when
        // each merge runs); mode 3 also partitions and spills.
        for (int mode=1;mode!=4;++mode) {
          runner.merge_rows=mode>=2 ? 1 : 0;
          runner.partition_bits=mode==3 ? 2 : 0;
          runner.spill_ranges=mode==3 ? ~std::uint64_t{0} : 0;
          runner.finish_ranges=mode==3 ? 1 : 0;
          auto const observed=runner.run(build,kReadsHp,kHp);
          auto const label=std::string{name}+last_name+form_name+" mode "+std::to_string(mode);
          CHECK(mode<2 || !terms ||
                    observed.run.status!=CUGEO_GEOMETRY_CUDF_SUCCESS || observed.hooks.hull_reductions!=0,
                "[%s] HULL_MEMBERS reduced its Point members", label.c_str());
          CompareOptions options;
          options.approximate = {1};
          options.unordered_collect_srid_labels = true;
          compare_or_status(label,observed.run,find_case(name),options);
        }
      }
    }
    for (auto* table : tables.hp_chunks.tables) cugeo_geometry_cudf_table_release(table);
    cugeo_geometry_cudf_table_release(tables.hp);
  }
  g_value_terms = true;
}

// With `hulls`, the stored hp_srid hull cases in the generic forms
// (HULL_MEMBERS and DEFAULT); otherwise the per-value aggregate cases.
void per_value_hull_cases(Executor& executor, Context const& context, bool hulls) {
  auto type=sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT,true);
  type.unknown_crs=true;
  auto const import=[&](std::size_t first,std::size_t last) {
    TableImport table(context,last-first);
    table.text(kHpGrp,"grp",sb::text(true),slice(oracle::kHullSridGrp,first,last));
    table.fixed<std::int32_t>(kHpKeep,"keep",sb::int32(false),slice(oracle::kHullSridKeep,first,last));
    table.geometry(kHpPt,"pt",true,
        decode_wkb(context,slice(oracle::kHullSridPointWkb,first,last),CUGEO_GEOMETRY_CUDA_POINT,0,nullptr,0,nullptr,CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),
        0,std::nullopt,std::nullopt,nullptr,true);
    return table.import(kHp,kHpRows);
  };
  HullTables tables;
  tables.hp=import(0,oracle::kHullSridRows);
  std::vector<std::size_t> bounds{0,0};
  for (std::size_t i=1;i<=oracle::kHullSridRows;++i) bounds.push_back(i);
  tables.hp_chunks=chunks_of(kHp,oracle::kHullSridRows,bounds,import);
  Runner runner{executor,tables,{},{},{},{},{},{},{},{},{},{},{},{}};
  for (auto const terms : hulls ? std::vector{true, false} : std::vector<bool>{}) {
  g_value_terms = terms;
  auto const form_name = terms ? " generic" : " default";
  for (auto const* name : {"hull_srid_groups","hull_srid_mixed","hull_srid_empty_mixed",
                          "hull_srid_empty_nonempty","hull_srid_guarded","hull_srid_case_null",
                          "hull_srid_nulls","hull_srid_having","hull_srid_nonfinite_null",
                          "hull_srid_nonfinite_zero"}) {
    auto const build=hull_srid_program(name,type);
    for (int mode=0;mode!=4;++mode) {
      runner.merge_rows=mode>=2 ? 1 : 0;
      runner.partition_bits=mode==3 ? 2 : 0;
      runner.spill_ranges=mode==3 ? ~std::uint64_t{0} : 0;
      runner.finish_ranges=mode==3 ? 1 : 0;
      auto const observed=runner.run(build,kReadsHp,mode==0 ? nullptr : kHp);
      CompareOptions options;
      options.approximate = {1};
      options.unordered_collect_srid_labels = true;
      compare_or_status(std::string{name}+form_name+" mode "+std::to_string(mode),observed.run,
                        find_case(name),options);
      if (mode==3 && std::strcmp(name,"hull_srid_groups")==0 &&
          observed.run.status==CUGEO_GEOMETRY_CUDF_SUCCESS) {
        CHECK(observed.hooks.hull.spilled_rows!=0,"per-value hull spill path");
      }
    }
  }
  }
  g_value_terms = true;
  runner.merge_rows = 0;
  runner.partition_bits = 0;
  runner.spill_ranges = 0;
  runner.finish_ranges = 0;
  if (!hulls) per_value_aggregate_cases(runner,type);
  for (auto* table : tables.hp_chunks.tables) cugeo_geometry_cudf_table_release(table);
  cugeo_geometry_cudf_table_release(tables.hp);
}

void oracle_cases_in_form(Runner& r) {
  // count(pt) (column 3) counts EMPTY Points; COUNT has no Geometry argument.
  expect_hull(r, "hull_groups", "hull_groups", hp_groups(), kReadsHp, 1, kHp,
              CompareOptions{{1}, {}, {0, 1, 2, kSkip}});
  // A plain Geometry column (every family declared) whose rows are Points.
  expect_hull(r, "hull_groups", "hull_groups over a Geometry column",
              hp_groups({}, hp_geometry), kReadsHp, 1, kHp,
              CompareOptions{{1}, {}, {0, 1, 2, kSkip}});
  // One hull area read by two Project items: each is the group's area.
  Program const twice = [](StageProgramBuilder& b) {
    auto const rows = hp_read(b);
    sorted_result(b, hull_stage(b, rows, {grp_key()}, hp_point, true, {}, 0, true), 1);
  };
  for (std::size_t const area : {1, 3}) {
    expect_hull(r, "hull_groups", "hull_groups, area read twice, column " + std::to_string(area),
                twice, kReadsHp, 1, kHp, CompareOptions{{1}, {}, {0, area, 2, kSkip}});
  }
  expect_hull(r, "hull_having", "hull_having (two HAVING Filters)", hp_groups(hull_having()),
              kReadsHp, 1, kHp);
  expect_hull(r, "hull_keyless", "hull_keyless", hp_keyless("square"), kReadsHp, 0, kHp);
  expect_hull(r, "hull_keyless_empty", "hull_keyless_empty", hp_keyless("none"), kReadsHp, 0, kHp);
  expect_hull(r, "hull_keyless_having_none", "hull_keyless_having_none (HAVING drops the group)",
              hp_keyless("square", {rows_above(100)}), kReadsHp, 0, kHp);
  expect_hull(r, "hull_keyless_having_one", "hull_keyless_having_one (HAVING keeps the group)",
              hp_keyless("square", {rows_above(2)}), kReadsHp, 0, kHp);
  expect_hull(r, "hull_trip", "hull_trip", trip_by_vendor(), kReadsTrip, 1, sb::kTrip);
  expect_hull(r, "hull_q5", "hull_q5", q5(), kReadsTrip | kReadsVend, 2, sb::kTrip);
  // Streamed, the vend side builds and the aggregate state and its member
  // side table hold its key by label (one per distinct value, never per
  // build row).
  for (auto const vend_left : {false, true}) {
    auto const label = std::string{"hull_build_key"} + (vend_left ? " (vend left)" : "");
    expect_hull(r, "hull_build_key", label, build_key(vend_left), kReadsTrip | kReadsVend, 1,
                sb::kTrip);
    auto const streamed = r.run(build_key(vend_left), kReadsTrip | kReadsVend, sb::kTrip);
    auto const& hull = streamed.hooks.hull;
    CHECK(hull.label_mapped + hull.label_lookups > 0, "[%s] no frame labelled", label.c_str());
  }
}

// The oracle cases under the hull-members strategy and without VALUE terms
// (DEFAULT: complete members).
void oracle_cases(Runner& r) {
  for (auto const terms : {true, false}) {
    g_value_terms = terms;
    oracle_cases_in_form(r);
  }
  g_value_terms = true;
}

// The member state merged, and so reduced to its hull candidates, after
// every frame: the oracle cases in chunks of one to three rows (every group
// spans chunks, duplicates, collinear, NULL-only and EMPTY-only groups
// split), resident and streamed, equal the oracle; the reductions ran, and
// the reduced areas equal those of the state held whole until the finish bit
// for bit.
void reduced_state(Runner& r) {
  r.merge_rows = 1;
  r.fine = true;
  oracle_cases(r);
  auto const streamed = r.run(q5(), kReadsTrip | kReadsVend, sb::kTrip);
  compare_case("hull_q5 fine chunks, reduced", streamed.run, find_case("hull_q5"),
               CompareOptions{{2}, {}, {}});
  auto const groups = r.run(hp_groups(), kReadsHp, kHp);
  CHECK(streamed.hooks.hull_reductions >= 1 && groups.hooks.hull_reductions >= 1,
        "hull reductions: q5 %llu, hp %llu",
        static_cast<unsigned long long>(streamed.hooks.hull_reductions),
        static_cast<unsigned long long>(groups.hooks.hull_reductions));
  r.merge_rows = 0;
  r.fine = false;
  auto const held = r.run(hp_groups(), kReadsHp, kHp);
  for (auto const* reduced : {&groups, &streamed}) {
    auto const& baseline = reduced == &groups ? held : r.run(q5(), kReadsTrip | kReadsVend, nullptr);
    auto const area = reduced == &groups ? std::size_t{1} : std::size_t{2};
    CHECK(reduced->run.result.has_value() && baseline.run.result.has_value(), "hull results");
    if (!reduced->run.result.has_value() || !baseline.run.result.has_value()) continue;
    auto const& a = reduced->run.result->columns.at(area);
    auto const& b = baseline.run.result->columns.at(area);
    auto const rows = b.values.size() / sizeof(double);
    CHECK(a.values.size() == b.values.size(), "hull area rows");
    for (std::size_t row = 0; row < rows && a.values.size() == b.values.size(); ++row) {
      CHECK(a.valid(row) == b.valid(row) &&
                (!b.valid(row) || std::bit_cast<std::uint64_t>(a.fixed<double>(row)) ==
                                      std::bit_cast<std::uint64_t>(b.fixed<double>(row))),
            "reduced hull area row %zu differs", row);
      ++g_checks;
    }
  }
  CHECK(held.hooks.hull_reductions == 0, "default threshold: reductions %llu",
        static_cast<unsigned long long>(held.hooks.hull_reductions));
}

void refusals(Runner& r) {
  auto const raw_collection = [](StageProgramBuilder& b) {
    auto const rows = hp_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const geometry = hp_point(b, rows);
    auto type = b.occurrence_type(geometry);
    type.nullable = true;
    auto const grouped = b.aggregate(rows, {b.field_in(rows, kHpGrp)},
                                     {{sb::AggKind::COLLECT, geometry, type}},
                                     {{kAggKey, "grp", sb::text(true)},
                                      {kAggCollect, "collected", type}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(grouped, {b.field_in(grouped, kAggKey), b.field_in(grouped, kAggCollect)},
                       {{kOutKey, "grp", sb::text(true)}, {kOutArea, "collected", type}}));
  };
  auto const keyless =
      r.run(hp_keyless("square", {rows_above(2)}, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR), kReadsHp, nullptr);
  expect_status(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, keyless.run, "keyless HAVING as a scalar");
  expect_names("keyless HAVING as a scalar", keyless.run, "stage output kind");
  // Family capability belongs to the geometry algorithm, after admission.
  auto const declared = r.run(zone_hull(sb::kRegionFamilies), kReadsZone, nullptr);
  expect_status(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, declared.run, "collected geometry declared Polygon");
  auto const polygon_rows = r.run(zone_hull(kAnyFamily), kReadsZone, nullptr);
  expect_status(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, polygon_rows.run, "Polygon rows in a Geometry column");
  auto const projected_raw = r.run(raw_collection, kReadsHp, nullptr);
  expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, projected_raw.run, "collected geometry projected raw");
  // Ordinary Aggregate output is geometry that the result can publish.
  auto const generic = r.run(
      [](StageProgramBuilder& b) {
        auto const rows = hp_read(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
        auto const geometry = hp_point(b, rows);
        auto type = b.occurrence_type(geometry);
        type.nullable = true;
        b.result(b.aggregate(rows, {b.field_in(rows, kHpGrp)},
                             {{sb::AggKind::COLLECT, geometry, type}},
                             {{kAggKey, "grp", sb::text(true)}, {kAggCollect, "c", type}}));
      },
      kReadsHp, nullptr);
  expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, generic.run, "CollectGeometry in AGGREGATE");
  auto const project = r.run(
      [](StageProgramBuilder& b) {
        auto const rows = hp_read(b);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.project(rows, {sb::hull_area(b, hp_point(b, rows))},
                           {{kOutArea, "area", sb::float64(true)}}));
      },
      kReadsHp, nullptr);
  expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, project.run, "ST_ConvexHull in PROJECT");
  CHECK(project.run.result && project.run.result->rows == oracle::kHullRows,
        "ST_ConvexHull in PROJECT: one row per input row");
}

// The generic AGGREGATE's strategy, as native admission chooses it from the
// program (CPU): HULL_MEMBERS for the generic form with its VALUE terms,
// DEFAULT without them, for members declared without Point, and beside a
// read of the collection that is not an ST_ConvexHull.
void strategy_choice() {
  auto const chosen = [](Program const& build) {
    StageProgramBuilder b;
    build(b);
    stage::StagePlan const plan{b.finish()};
    for (auto const& stage : plan.stages()) {
      if (stage.implementation == CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE) return plan.strategy(stage.index);
    }
    return stage::StageStrategy{};
  };
  auto const expect = [](char const* label, stage::StageStrategy const& got,
                         stage::Strategy want, char const* reason) {
    ++g_checks;
    auto const* declined = got.declined.empty() ? "" : got.declined.front().reason;
    CHECK(got.strategy == want && (reason == nullptr || std::string_view{declined} == reason),
          "[%s] strategy %s, declined: %s", label, stage::strategy_name(got.strategy), declined);
  };
  expect("hull area", chosen(hp_groups()), stage::Strategy::kHullMembers, nullptr);
  expect("hull area under HAVING", chosen(hp_groups({rows_above(2)})),
         stage::Strategy::kHullMembers, nullptr);
  expect("keyless hull area", chosen(hp_keyless("square")), stage::Strategy::kHullMembers,
         nullptr);
  expect("members declared Polygon", chosen(zone_hull(sb::kRegionFamilies)),
         stage::Strategy::kDefault, "the members are declared without Point");
  expect("hull area beside the collection",
         chosen([](StageProgramBuilder& b) {
           auto const rows = hp_read(b);
           b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
           auto const geometry = hp_point(b, rows);
           auto type = b.occurrence_type(geometry);
           type.nullable = true;
           auto const grouped = b.aggregate(rows, {b.field_in(rows, kHpGrp)},
                                            {{sb::AggKind::COLLECT, geometry, type}},
                                            {{kAggKey, "grp", sb::text(true)},
                                             {kAggCollect, "collected", type}});
           b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
           std::uint64_t hull{};
           auto const area = sb::hull_area(b, b.field_in(grouped, kAggCollect), &hull);
           b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, grouped, hull);
           b.result(b.project(grouped, {area, b.field_in(grouped, kAggCollect)},
                              {{kOutArea, "area", sb::float64(true)},
                               {kOutKey, "collected", type}}));
         }),
         stage::Strategy::kDefault, "a read of the collection is not an ST_ConvexHull of it");
  g_value_terms = false;
  expect("hull area without VALUE terms", chosen(hp_groups()), stage::Strategy::kDefault,
         "an ST_ConvexHull of the collection is not a VALUE consumer");
  g_value_terms = true;
}

// The generic form under HULL_MEMBERS: merging the member state after every
// one- to three-row chunk keeps each group's hull candidates through the
// SDK's grouped vertex selection, and without VALUE terms (DEFAULT) no
// reduction runs; both equal the oracle. ST_ConvexHull runs only for the
// groups the HAVING keeps, a row per kept group.
void hull_members(Runner& r) {
  r.fine = true;
  r.merge_rows = 1;
  for (auto const terms : {true, false}) {
    g_value_terms = terms;
    auto const label = std::string{"hull_groups merged per chunk"} + (terms ? "" : " without terms");
    auto const observed = r.run(hp_groups(), kReadsHp, kHp);
    compare_case(label, observed.run, find_case("hull_groups"),
                 CompareOptions{{1}, {}, {0, 1, 2, kSkip}});
    ++g_checks;
    CHECK(terms == (observed.hooks.hull_reductions != 0), "[%s] vertex reductions %llu",
          label.c_str(), static_cast<unsigned long long>(observed.hooks.hull_reductions));
  }
  g_value_terms = true;
  r.fine = false;
  r.merge_rows = 0;
  auto const all = r.run(hp_groups(), kReadsHp, kHp);
  auto const kept = r.run(hp_groups(hull_having()), kReadsHp, kHp);
  compare_case("hull_having", kept.run, find_case("hull_having"), CompareOptions{{1}, {}, {}});
  auto const rows = [](Observed const& observed) {
    return observed.run.result.has_value() ? observed.run.result->rows : std::uint64_t{0};
  };
  g_checks += 2;
  CHECK(all.hooks.convex_hull_rows == rows(all) && kept.hooks.convex_hull_rows == rows(kept),
        "ST_ConvexHull rows %llu of %llu groups, %llu of %llu kept groups",
        static_cast<unsigned long long>(all.hooks.convex_hull_rows),
        static_cast<unsigned long long>(rows(all)),
        static_cast<unsigned long long>(kept.hooks.convex_hull_rows),
        static_cast<unsigned long long>(rows(kept)));
  CHECK(rows(kept) < rows(all), "HAVING keeps %llu of %llu groups",
        static_cast<unsigned long long>(rows(kept)), static_cast<unsigned long long>(rows(all)));
}

void faults(Runner& r, Context const& context) {
  auto const baseline = context.spatial_owned_bytes();
  // The last pass merges the state after every one- to three-row chunk, so
  // faults also land in the vertex selections.
  for (auto const reduced : {0, 1, 2}) {
    auto const* streamed = reduced == 0 ? nullptr : kHp;
    r.merge_rows = reduced == 2 ? 1 : 0;
    r.fine = reduced == 2;
    auto const name = std::string{"faults hull_groups"} + (streamed != nullptr ? " streamed" : "") +
                      (reduced == 2 ? " reduced" : "");
    auto const& expected = find_case("hull_groups");
    inject_every_spatial_call(
        name, 3,
        [&](std::uint64_t n) {
          auto observed = r.run(hp_groups(), kReadsHp, streamed, n);
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls,
                          observed.hooks.hull.abandoned_reductions +
                              observed.hooks.hull.room_retries +
                              observed.hooks.hull.group_splits +
                              observed.hooks.hull.area_splits +
                              observed.hooks.hull.finish_narrowings +
                              observed.hooks.hull.parted_finishes};
        },
        [&](std::string const& check, Run const& run) {
          compare_case(check, run, expected, CompareOptions{{1}, {}, {0, 1, 2, kSkip}});
        },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  }
  r.merge_rows = 0;
  r.fine = false;
}

}

// The member state partitioned from the first frame into 4 or 8 ranges,
// none, the last or all of them spilled to the host after every frame, and
// finished one range at a time or as device memory allows; then the automatic
// path under an injected 1-byte device headroom. Every case equals the oracle,
// and hull_q5 (sorted) equals its unspilled run bit for bit.
void spilled_state(Runner& r) {
  Observed const baseline[2] = {r.run(q5(), kReadsTrip | kReadsVend, nullptr),
                                r.run(q5(), kReadsTrip | kReadsVend, sb::kTrip)};
  struct Mode final {
    std::uint32_t bits;
    std::uint64_t spill;
    std::uint64_t finish;
    bool fine;
    std::uint64_t headroom;
  };
  constexpr auto kAll = ~std::uint64_t{0};
  for (auto const mode : {Mode{2, 0, 1, false, 0}, Mode{2, 1, 0, false, 0}, Mode{2, 1, 1, true, 0},
                          Mode{3, kAll, 1, false, 0}, Mode{3, kAll, 0, true, 0},
                          Mode{0, 0, 0, false, 1}}) {
    r.partition_bits = mode.bits;
    r.spill_ranges = mode.spill;
    r.finish_ranges = mode.finish;
    r.headroom = mode.headroom;
    r.fine = mode.fine;
    r.merge_rows = mode.fine ? 1 : 0;
    auto const tag = " (spill bits " + std::to_string(mode.bits) + ", spill " +
                     (mode.spill == kAll ? std::string{"all"} : std::to_string(mode.spill)) +
                     ", finish " + std::to_string(mode.finish) + (mode.fine ? ", fine" : "") +
                     (mode.headroom != 0 ? ", headroom 1" : "") + ")";
    oracle_cases(r);
    for (auto const streamed : {false, true}) {
      auto const observed = r.run(q5(), kReadsTrip | kReadsVend, streamed ? sb::kTrip : nullptr);
      auto const label = "hull_q5" + std::string{streamed ? " streamed" : " resident"} + tag;
      same_result(label, observed.run, baseline[streamed ? 1 : 0].run);
      auto const& hull = observed.hooks.hull;
      auto const expected_bits = mode.headroom != 0 ? 8U : mode.bits;
      CHECK(hull.partition_bits == expected_bits, "[%s] partition bits %llu", label.c_str(),
            static_cast<unsigned long long>(hull.partition_bits));
      CHECK((mode.spill != 0 || mode.headroom != 0) == (hull.spilled_rows != 0),
            "[%s] spilled rows %llu", label.c_str(),
            static_cast<unsigned long long>(hull.spilled_rows));
      g_checks += 2;
    }
  }
  r.partition_bits = 0;
  r.spill_ranges = r.finish_ranges = r.headroom = r.merge_rows = 0;
  r.fine = false;
}

// The coarse adversarial modes' sections (adversarial_<n>).
constexpr std::size_t kAdversarialParts = 2;

// Adversarial spill modes: spill before partitioning (partition only after
// a frame or two, or never), finish batches of a few rows, 256 ranges, and
// ranges over a small byte limit, which split by more hash bits as frames
// come and again at the finish -- from one bit, or from one never
// partitioned range, with everything spilled. Float64 keys (NaN, -0/+0,
// +-inf, NULL) and Float64 + Text keys among them. Each against the oracle
// and bit for bit against the unspilled run. `fine`: the modes over the
// fine chunks (1-3 rows), else those over the coarse chunks. Part `part` of
// `parts` runs the programs `part`, `part + parts`, ...; the last part also
// runs the oracle cases under each mode.
void adversarial(Runner& r, bool fine, std::size_t part = 0, std::size_t parts = 1) {
  struct P final {
    char const* name;
    Program program;
    unsigned reads;
    char const* streamed;
  };
  std::vector<P> const programs{
      {"q5", q5(), kReadsTrip | kReadsVend, sb::kTrip},
      {"tip", trip_by_tip(false), kReadsTrip, sb::kTrip},
      {"tip_vendor", trip_by_tip(true), kReadsTrip, sb::kTrip},
      {"vendor", trip_by_vendor(), kReadsTrip, sb::kTrip},
      {"hp_groups", hp_groups(), kReadsHp, kHp},
      {"hp_keyless", hp_keyless("square"), kReadsHp, kHp},
  };
  struct Mode final {
    std::uint32_t bits;
    std::uint64_t after;
    std::uint64_t spill;
    std::uint64_t finish;
    bool fine;
    std::uint64_t batch;
    std::uint64_t range;
  };
  constexpr auto kAll = ~std::uint64_t{0};
  std::vector<Mode> const modes{
      {3, 2, kAll, 1, true, 0, 0},       {3, 2, 1, 0, true, 0, 0},
      {3, 1, 1, 1, false, 0, 0},         {0, 0, kAll, 0, true, 1, 0},
      {3, 0, kAll, 1, true, 2, 0},       {8, 1, kAll, 0, false, 3, 0},
      {3, 1000, kAll, 0, true, 0, 0},    {8, 3, kAll, 0, true, 1, 0},
      {2, 0, 0, 0, true, 1, 0},          {1, 0, kAll, 0, false, 0, 1024},
      {1, 0, kAll, 1, true, 0, 512},     {3, 1000, kAll, 0, false, 0, 1024},
      {2, 0, 0, 0, false, 0, 256}};
  auto clear = [&] {
    r.partition_bits = 0;
    r.spill_ranges = r.finish_ranges = r.headroom = r.partition_after = r.batch_rows = 0;
    r.range_bytes = r.merge_rows = r.bytes_floor = 0;
    r.fine = false;
  };
  auto apply = [&](Mode const& m) {
    r.partition_bits = m.bits;
    r.partition_after = m.after;
    r.spill_ranges = m.spill;
    r.finish_ranges = m.finish;
    r.batch_rows = m.batch;
    r.range_bytes = m.range;
    // The small limits must bite: no bytes floor under them.
    r.bytes_floor = m.range != 0 ? 1 : 0;
    r.fine = m.fine;
    r.merge_rows = m.fine ? 1 : 0;
  };
  CHECK(part < parts && part < programs.size(), "adversarial part %zu/%zu selects no program",
        part, parts);
  for (auto i = part; i < programs.size(); i += parts) {
    auto const& p = programs[i];
    for (auto const streamed : {false, true}) {
      clear();
      r.fine = fine;
      auto const base = r.run(p.program, p.reads, streamed ? p.streamed : nullptr);
      for (auto const& m : modes) {
        if (m.fine != fine) continue;
        apply(m);
        auto const got = r.run(p.program, p.reads, streamed ? p.streamed : nullptr);
        char tag[240];
        std::snprintf(tag, sizeof tag,
                      "adversarial %s %s bits %u after %llu spill %llx finish %llu batch %llu "
                      "range %llu%s",
                      p.name, streamed ? "streamed" : "resident", m.bits,
                      static_cast<unsigned long long>(m.after),
                      static_cast<unsigned long long>(m.spill),
                      static_cast<unsigned long long>(m.finish),
                      static_cast<unsigned long long>(m.batch),
                      static_cast<unsigned long long>(m.range), fine ? " fine" : "");
        auto const& hull = got.hooks.hull;
        std::printf("%s: bits %llu spilled %llu finish %llu reductions %llu splits %llu depth "
                    "%llu\n",
                    tag, static_cast<unsigned long long>(hull.partition_bits),
                    static_cast<unsigned long long>(hull.spilled_rows),
                    static_cast<unsigned long long>(hull.finish_ranges),
                    static_cast<unsigned long long>(hull.reductions),
                    static_cast<unsigned long long>(hull.splits),
                    static_cast<unsigned long long>(hull.max_depth));
        same_result(tag, got.run, base.run);
        if (m.range != 0 && std::string{p.name} == "q5") {
          // q5's state is several times the range limit: it must split.
          CHECK(hull.splits != 0 && hull.max_depth > m.bits, "[%s] splits %llu depth %llu", tag,
                static_cast<unsigned long long>(hull.splits),
                static_cast<unsigned long long>(hull.max_depth));
          ++g_checks;
        }
      }
    }
  }
  if (part + 1 == parts) {
    for (auto const& m : modes) {
      if (m.fine != fine) continue;
      clear();
      apply(m);
      oracle_cases(r);
    }
  }
  clear();
}

// Grouped hull-area calls of several groups the spatial SDK refuses past a few
// member rows: the reading stage's call splits them by halves of their groups,
// resident and streamed, bit for bit to the run without refusals; then the
// oracle cases under the same refusals.
void area_splits(Runner& r) {
  struct P final {
    char const* name;
    Program program;
    unsigned reads;
    char const* streamed;
  };
  std::vector<P> const programs{
      {"q5", q5(), kReadsTrip | kReadsVend, sb::kTrip},
      {"vendor", trip_by_vendor(), kReadsTrip, sb::kTrip},
      {"hp_groups", hp_groups(), kReadsHp, kHp},
  };
  for (auto const& p : programs) {
    for (auto const streamed : {false, true}) {
      auto const* input = streamed ? p.streamed : nullptr;
      auto const base = r.run(p.program, p.reads, input);
      r.area_rows = 4;
      auto const got = r.run(p.program, p.reads, input);
      r.area_rows = 0;
      auto const tag = std::string{"area splits "} + p.name + (streamed ? " streamed" : "");
      same_result(tag, got.run, base.run);
      CHECK(got.hooks.hull.area_splits != 0, "[%s] no area split", tag.c_str());
      ++g_checks;
    }
  }
  r.area_rows = 4;
  oracle_cases(r);
  r.area_rows = 0;
}

#include "live_stage_hull_aggregate_skewed.inc"
#include "live_stage_hull_aggregate_limit.inc"
#include "live_stage_hull_aggregate_allocator.inc"
#include "live_stage_hull_aggregate_pool.inc"
#include "live_stage_hull_aggregate_areas.inc"

// The rows of a hull members case: a key and one Point, or a closed Polygon
// ring.
struct HullMemberRow final {
  std::optional<std::string> key;
  std::vector<std::pair<double, double>> vertices;
};

// `hex_rows`, each an XY Point, as one geometry kept in WKB storage
// (CUGEO_GEOMETRY_CUDA_WKB), as an imported WKB column without a Point layout is.
Decoded wkb_storage_points(Context const& context, std::vector<char const*> const& hex_rows) {
  std::vector<std::uint8_t> payload;
  std::vector<std::uint8_t> states;
  std::vector<std::uint8_t> dimensions;
  std::vector<std::uint8_t> families;
  std::vector<std::int64_t> offsets{0};
  auto shape = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  shape.kind = CUGEO_GEOMETRY_CUDA_WKB;
  Decoded decoded;
  decoded.version = next_identity();
  shape.identity.hi = decoded.version.hi;
  shape.identity.lo = decoded.version.lo;
  for (auto const* row : hex_rows) {
    auto const bytes = unhex(row);
    CHECK(bytes.has_value(), "WKB storage row");
    payload.insert(payload.end(), bytes->begin(), bytes->end());
    offsets.push_back(static_cast<std::int64_t>(payload.size()));
    states.push_back(CUGEO_GEOMETRY_CUDA_NONEMPTY);
    dimensions.push_back(CUGEO_GEOMETRY_CUDA_XY);
    families.push_back(1);  // Point
    ++shape.parts;
    ++shape.vertices;
  }
  shape.rows = states.size();
  shape.states = states.data();
  shape.states_bytes = states.size();
  shape.dimensions = dimensions.data();
  shape.dimensions_bytes = dimensions.size();
  shape.families = families.data();
  shape.families_bytes = families.size();
  shape.wkb_offsets = offsets.data();
  shape.wkb_offsets_bytes = offsets.size() * sizeof(std::int64_t);
  shape.wkb_payload = payload.data();
  shape.wkb_payload_bytes = payload.size();
  CurrentContext current(context.cuda());
  CUstream stream{};
  cuda_check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
  auto fill = ::cugeo::geometry::cuda::sdk_test::fill_shape(shape, {CUGEO_GEOMETRY_CUDA_FAMILY_POINT, CUGEO_GEOMETRY_CUDA_AXES_MASK_XY},
                                                context.cuda(), stream,
                                                context.info.device_ordinal);
  auto diag = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  CHECK(cugeo_geometry_cuda_geometry_fill_device(context.spatial, &fill, ::cugeo::geometry::cuda::sdk_test::fill_from_spans,
                                   &shape, &decoded.geometry, nullptr, &diag) == CUGEO_GEOMETRY_CUDA_SUCCESS,
        "fill WKB storage: %s", diag.message);
  CHECK(cugeo_geometry_cuda_geometry_get_info(context.spatial, decoded.geometry, &decoded.info, &diag) ==
                CUGEO_GEOMETRY_CUDA_SUCCESS &&
            decoded.info.kind == CUGEO_GEOMETRY_CUDA_WKB,
        "WKB storage info: %s", diag.message);
  cuda_check(cuStreamSynchronize(stream));
  cuda_check(cuStreamDestroy(stream));
  return decoded;
}

// Runs hp_groups over `rows` (the collected column decoded as `kind`) under
// HULL_MEMBERS and DEFAULT, in one- to three-row chunks merged after every
// chunk; each hull area must equal an independent hull of every Point and
// Polygon vertex of its group.
void hull_members_over(Runner& r, HullTables& t, Context const& context,
                       std::vector<HullMemberRow> const& rows, std::uint32_t kind,
                       std::string const& name) {
  auto const hex = [](HullMemberRow const& row) {
    if (row.vertices.size() == 1) return skewed_data::point_hex(row.vertices[0].first,
                                                                 row.vertices[0].second);
    std::vector<unsigned char> bytes{1};
    auto const put = [&](auto value) {
      unsigned char raw[sizeof value];
      std::memcpy(raw, &value, sizeof value);
      bytes.insert(bytes.end(), raw, raw + sizeof value);
    };
    put(std::uint32_t{3});
    put(std::uint32_t{1});
    put(static_cast<std::uint32_t>(row.vertices.size()));
    for (auto const& [x, y] : row.vertices) {
      put(x);
      put(y);
    }
    static char const* digits = "0123456789abcdef";
    std::string out;
    for (auto const b : bytes) {
      out.push_back(digits[b >> 4]);
      out.push_back(digits[b & 15]);
    }
    return out;
  };
  std::vector<std::string> hexes;
  for (auto const& row : rows) hexes.push_back(hex(row));
  auto const import = [&](std::size_t begin, std::size_t end) {
    std::vector<char const*> keys;
    std::vector<char const*> wkb;
    for (auto i = begin; i < end; ++i) {
      keys.push_back(rows[i].key ? rows[i].key->c_str() : nullptr);
      wkb.push_back(hexes[i].c_str());
    }
    TableImport table(context, end - begin);
    table.text(kHpGrp, "grp", sb::text(true), keys);
    table.geometry(kHpPt, "pt", true,
                   kind == CUGEO_GEOMETRY_CUDA_WKB ? wkb_storage_points(context, wkb)
                                     : decode_wkb(context, wkb, kind));
    return table.import(kHp, kHpRows);
  };
  std::map<std::optional<std::string>,
           std::pair<std::vector<std::pair<double, double>>, std::int64_t>>
      groups;
  for (auto const& row : rows) {
    auto& group = groups[row.key];
    group.first.insert(group.first.end(), row.vertices.begin(), row.vertices.end());
    ++group.second;
  }
  std::vector<skewed_data::Expected> want;
  for (auto& [key, group] : groups) {
    want.push_back({key, skewed_data::hull_area(group.first), group.second});
  }
  std::vector<std::size_t> bounds;
  for (std::size_t b = 0; b < rows.size(); b += 1 + b % 3) bounds.push_back(b);
  bounds.push_back(rows.size());
  auto* const saved_hp = t.hp;
  auto saved_fine = std::move(t.hp_fine);
  t.hp = import(0, rows.size());
  t.hp_fine = chunks_of(kHp, rows.size(), bounds, import);
  r.fine = true;
  r.merge_rows = 1;
  for (auto const terms : {true, false}) {
    g_value_terms = terms;
    auto const label = name + (terms ? "" : " (DEFAULT)");
    auto const observed = r.run(hp_groups({}, hp_geometry), kReadsHp, kHp);
    skewed_data::check_oracle(label, observed.run, want, false);
    ++g_checks;
    CHECK(terms == (observed.hooks.hull_reductions != 0), "[%s] vertex reductions %llu",
          label.c_str(), static_cast<unsigned long long>(observed.hooks.hull_reductions));
  }
  g_value_terms = true;
  r.fine = false;
  r.merge_rows = 0;
  for (auto* chunk : t.hp_fine.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.hp);
  t.hp = saved_hp;
  t.hp_fine = std::move(saved_fine);
}

// Many small groups (about 40,000 of 7 XY Points, a few smaller) under
// HULL_MEMBERS with every read an area, HAVING COUNT(*) > 5, streamed in
// 4099-row chunks, under a 32 MiB spatial budget. The areas equal an
// independent hull of each group's Points. The implementation that rebuilt
// every kept Point as a collection and handed the HAVING's whole output to
// the reading stage refuses here (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED); that the areas came
// from the published Point lists is hull_area_sum_folds' check.
void hull_members_budget(HullTables& t) {
  constexpr std::uint64_t kSpatialBudget = 32 * kMiB;
  ContextResources resources;
  resources.maximum_rows = std::uint64_t{1} << 20;
  resources.spatial_device_bytes = kSpatialBudget;
  resources.composite_device_bytes = resources.input_device_bytes + kSpatialBudget +
                                     resources.relational_device_bytes +
                                     resources.export_device_bytes + 16;
  Context context{resources};
  Executor executor{context};
  Runner r{executor, t, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
  skewed_data::Data data;
  std::mt19937_64 rng(20261126);
  std::uniform_int_distribution<int> coord(0, 9999);
  for (int g = 0; g < 40000; ++g) {
    char name[16];
    std::snprintf(name, sizeof name, "g%05d", g);
    for (int i = 0; i < (g % 97 == 0 ? 4 : 7); ++i) {
      data.keys.push_back(std::string{name});
      data.points.push_back(std::pair{static_cast<double>(coord(rng)),
                                      static_cast<double>(coord(rng))});
    }
  }
  for (auto const& p : data.points) data.hex.push_back(skewed_data::point_hex(p->first, p->second));
  auto const total = data.keys.size();
  auto* const saved_hp = t.hp;
  auto saved_chunks = std::move(t.hp_chunks);
  t.hp = skewed_data::import(context, data, 0, total);
  std::vector<std::size_t> bounds;
  for (std::size_t b = 0; b < total; b += 4099) bounds.push_back(b);
  bounds.push_back(total);
  t.hp_chunks = chunks_of(kHp, total, bounds, [&](std::size_t begin, std::size_t end) {
    return skewed_data::import(context, data, begin, end);
  });
  auto const observed = r.run(hp_groups({rows_above(5)}), kReadsHp, kHp);
  skewed_data::check_oracle("many small groups under a spatial budget", observed.run,
                            skewed_data::expected(data, 5), false);
  for (auto* chunk : t.hp_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.hp);
  t.hp = saved_hp;
  t.hp_chunks = std::move(saved_chunks);
}

// SUM(ST_Area(ST_ConvexHull(collected))) over the hp groups, the hull read by
// a second AGGREGATE (VALUE terms naming the first in the generic form).
// Folded in halves down to two group rows a fold (StageRuntimeTestHooks::
// aggregate_group_rows), the second AGGREGATE reads slices of the published
// Point lists, prefixes included. The sum equals an independent hull of each
// group's Points of the fixture, under HULL_MEMBERS and DEFAULT, folded or not;
// HULL_MEMBERS measures the areas from the published Point lists and DEFAULT
// from collections (Env::hull_list_rows nonzero / zero).
void hull_area_sum_folds(Runner& r) {
  auto const program = [](StageProgramBuilder& b) {
    auto const rows = hp_read(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const geometry = hp_point(b, rows);
    auto type = b.occurrence_type(geometry);
    type.nullable = true;
    auto const grouped = b.aggregate(rows, {b.field_in(rows, kHpGrp)},
                                     {{sb::AggKind::COLLECT, geometry, type}},
                                     {{kAggKey, "grp", sb::text(true)},
                                      {kAggCollect, "collected", type}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    std::uint64_t hull{};
    auto const area = sb::hull_area(b, b.field_in(grouped, kAggCollect), &hull);
    if (g_value_terms) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, grouped, hull);
    b.result(b.aggregate(grouped, {}, {{sb::AggKind::SUM, area, sb::float64(true)}},
                         {{kOutArea, "total", sb::float64(true)}}));
  };
  std::map<std::optional<std::string>, std::vector<std::pair<double, double>>> groups;
  for (std::size_t i = 0; i < oracle::kHullRows; ++i) {
    auto const key = oracle::kHullGrp[i] != nullptr ? std::optional<std::string>{oracle::kHullGrp[i]}
                                                    : std::nullopt;
    auto& points = groups[key];
    if (oracle::kHullPointWkb[i] == nullptr) continue;
    auto const wkb = unhex(oracle::kHullPointWkb[i]);
    double x{};
    double y{};
    std::memcpy(&x, wkb->data() + 5, 8);
    std::memcpy(&y, wkb->data() + 13, 8);
    if (!std::isnan(x)) points.emplace_back(x, y);  // POINT EMPTY adds no vertex
  }
  double want = 0;
  for (auto const& [key, points] : groups) want += skewed_data::hull_area(points).value_or(0);
  for (auto const terms : {true, false}) {
    for (auto const folded : {false, true}) {
      g_value_terms = terms;
      r.group_rows = folded ? 2 : 0;
      auto const label = std::string{"hull area sum"} + (folded ? " folded in halves" : "") +
                         (terms ? "" : " (DEFAULT)");
      auto const observed = r.run(program, kReadsHp, nullptr);
      CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result.has_value() &&
                observed.run.result->rows == 1,
            "[%s] status %d: %s", label.c_str(), observed.run.status,
            observed.run.message.c_str());
      if (observed.run.result.has_value() && observed.run.result->rows == 1) {
        auto const got = observed.run.result->columns[0].fixed<double>(0);
        CHECK(std::fabs(got - want) <= 1e-9 * std::max(1.0, std::fabs(want)),
              "[%s] sum %.17g want %.17g", label.c_str(), got, want);
      }
      CHECK(terms == (observed.hooks.hull_list_rows != 0), "[%s] list-measured rows %llu",
            label.c_str(), static_cast<unsigned long long>(observed.hooks.hull_list_rows));
      g_checks += 3;
    }
  }
  r.group_rows = 0;
  g_value_terms = true;
}

// A HAVING whose parameter conjunct ($1) is false or NULL rejects its FILTER
// stage inside a generic AGGREGATE's part chain, under a second FILTER or
// under a PROJECT, the chain's end read as the result (no TOP_K): no row is
// demanded, so the aggregate below it is never read and the division by zero
// in its SUM is not raised, resident or streamed (AGENTS.md, "The reference
// defines semantics"). A true conjunct demands the groups and raises it.
// SELECT rkey, count(*), sum(passengers / (passengers - passengers)) FROM trip
// GROUP BY rkey HAVING $1 [AND count(*) > 0].
void guarded_part_chain(Runner& r) {
  auto const program = [](bool under_project) {
    return [=](StageProgramBuilder& b) {
      auto const rows = b.read(sb::kTrip, sb::kTripRows,
                               sb::trip_fields({trip::kRkey, trip::kPassengers}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
      auto const passengers = b.field_in(rows, trip::kPassengers);
      auto const zero =
          b.call("core:subtract", "int32_int32", {passengers, passengers}, sb::int32(true));
      auto const quotient =
          b.call("core:divide", "int32_int32", {passengers, zero}, sb::int32(true));
      auto relation = b.aggregate(rows, {b.field_in(rows, trip::kRkey)},
                                  {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                                   {sb::AggKind::SUM, quotient, sb::int64(true)}},
                                  {{kAggKey, "rkey", sb::int64(true)},
                                   {kAggRows, "rows", sb::int64(false)},
                                   {kAggCollect, "quotients", sb::int64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      relation = b.filter(relation, b.parameter("enabled", sb::boolean(true)));
      if (under_project) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        relation = b.project(relation,
                             {b.field_in(relation, kAggKey), b.field_in(relation, kAggRows),
                              b.field_in(relation, kAggCollect)},
                             {{kOutKey, "rkey", sb::int64(true)},
                              {kOutRows, "rows", sb::int64(false)},
                              {kOutArea, "quotients", sb::int64(true)}});
      } else {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        relation = b.filter(relation, sb::compare(b, "core:less_than", "int64",
                                                  {b.literal(sb::int64(false), true, 0),
                                                   b.field_in(relation, kAggRows)}));
      }
      b.result(relation);
    };
  };
  std::string const name = "enabled";
  auto const type = sb::boolean(true);
  for (auto const under_project : {false, true}) {
    for (auto const& [bound, enabled] : {std::pair{"false", std::optional<bool>{false}},
                                        std::pair{"NULL", std::optional<bool>{}},
                                        std::pair{"true", std::optional<bool>{true}}}) {
      auto value = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parameter_value);
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
      value.nullable = 1;
      value.valid = enabled.has_value() ? 1 : 0;
      value.type_digest = sb::type_digest(type);
      value.name = {reinterpret_cast<std::uint8_t const*>(name.data()), name.size()};
      value.value_bits = enabled.value_or(false) ? 1 : 0;
      r.ex.parameters = {value};
      for (auto const* streamed : {static_cast<char const*>(nullptr), sb::kTrip}) {
        auto const label = std::string{"guarded part chain "} +
                           (under_project ? "under a PROJECT" : "under a FILTER") + ", $1 " +
                           bound + (streamed != nullptr ? ", streamed" : ", resident");
        auto const observed = r.run(program(under_project), kReadsTrip, streamed);
        if (enabled.value_or(false)) {
          CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO, "[%s] status %d (%s), want %d",
                label.c_str(), observed.run.status, observed.run.message.c_str(),
                CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO);
        } else {
          CHECK(observed.run.status == CUGEO_GEOMETRY_CUDF_SUCCESS && observed.run.result.has_value() &&
                    observed.run.result->rows == 0,
                "[%s] status %d (%s), want no row", label.c_str(), observed.run.status,
                observed.run.message.c_str());
        }
        ++g_checks;
      }
    }
  }
  r.ex.parameters.clear();
}

// HULL_MEMBERS over members of every family: a frame whose members are all
// NULL or XY Point adds Point rows the merges reduce; a frame holding a
// Polygon adds its complete members, never reduced. Polygon rows of groups d
// and e sit among the Point rows of groups a and c, so those groups' Points
// arrive both ways. (A group mixing Points and Polygons collects to a
// GeometryCollection, whose hull the SDK does not take.) Then XY Points kept
// in WKB storage (CUGEO_GEOMETRY_CUDA_WKB), which are Point operands as the Point layout's
// are.
void hull_members_complete(Runner& r, HullTables& t, Context const& context) {
  std::vector<HullMemberRow> rows;
  std::mt19937_64 rng(20261126);
  std::uniform_int_distribution<int> coord(0, 999);
  for (auto const* key : {"a", "b", "c"}) {
    for (int i = 0; i < 30; ++i) {
      rows.push_back({std::string{key}, {{coord(rng), coord(rng)}}});
    }
  }
  std::vector<std::pair<double, double>> const triangle{
      {-50, 500}, {500, 1200}, {1050, 500}, {-50, 500}};
  std::vector<std::pair<double, double>> const square{
      {200, 200}, {200, 1500}, {1500, 1500}, {1500, 200}, {200, 200}};
  rows.insert(rows.begin() + 15, HullMemberRow{std::string{"d"}, triangle});
  rows.insert(rows.begin() + 76, HullMemberRow{std::string{"d"}, square});
  rows.insert(rows.begin() + 40, HullMemberRow{std::string{"e"}, triangle});
  for (int i = 0; i < 4; ++i) rows.push_back({std::nullopt, {{coord(rng), coord(rng)}}});
  hull_members_over(r, t, context, rows, CUGEO_GEOMETRY_CUDA_ANY, "mixed families merged per chunk");
  std::vector<HullMemberRow> const stored{
      {std::string{"w"}, {{0, 0}}}, {std::string{"w"}, {{4, 0}}}, {std::string{"w"}, {{0, 3}}}};
  hull_members_over(r, t, context, stored, CUGEO_GEOMETRY_CUDA_WKB, "Points in WKB storage");
}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  HullTables t;
  t.hp = import_hp(context, 0, oracle::kHullRows);
  // Groups split across chunks: [0,7) [7,7) [7,20) [20,33).
  t.hp_chunks = chunks_of(kHp, oracle::kHullRows, {0, 7, 7, 20, oracle::kHullRows},
                          [&](std::size_t begin, std::size_t end) {
                            return import_hp(context, begin, end);
                          });
  t.trip = import_trip(context, 0, oracle::kTripRows);
  t.trip_chunks = chunks_of(sb::kTrip, oracle::kTripRows, {0, 17, 17, 30, oracle::kTripRows},
                            [&](std::size_t begin, std::size_t end) {
                              return import_trip(context, begin, end);
                            });
  std::vector<std::size_t> fine_bounds{0};
  for (std::size_t step = 1; fine_bounds.back() < oracle::kTripRows; step = step % 3 + 1) {
    fine_bounds.push_back(std::min(oracle::kTripRows, fine_bounds.back() + step));
  }
  t.trip_fine = chunks_of(sb::kTrip, oracle::kTripRows, fine_bounds,
                          [&](std::size_t begin, std::size_t end) {
                            return import_trip(context, begin, end);
                          });
  std::vector<std::size_t> hp_bounds;
  for (auto const bound : fine_bounds) {
    if (bound < oracle::kHullRows) hp_bounds.push_back(bound);
  }
  hp_bounds.push_back(oracle::kHullRows);
  t.hp_fine = chunks_of(kHp, oracle::kHullRows, hp_bounds, [&](std::size_t begin, std::size_t end) {
    return import_hp(context, begin, end);
  });
  t.vend = import_vend(context);
  t.zone = import_zone(context);
  {
    Executor executor{context};
    Runner runner{executor, t, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    sections("per_value_labels", [&] { per_value_hull_cases(executor, context, false); });
    sections("per_value_labels_generic", [&] { per_value_hull_cases(executor, context, true); });
    sections("uniform_then_mixed", [&] { uniform_then_mixed_frames(executor, context); });
    sections("oracle", [&] { oracle_cases(runner); });
    sections("reduced", [&] { reduced_state(runner); });
    sections("spill", [&] { spilled_state(runner); });
    sections("refusals", [&] { refusals(runner); });
    sections("strategy", [&] {
      strategy_choice();
      hull_members(runner);
      hull_members_complete(runner, t, context);
      hull_members_budget(t);
      hull_area_sum_folds(runner);
      guarded_part_chain(runner);
    });
    sections("faults", [&] { faults(runner, context); });
    sections("area_splits", [&] { area_splits(runner); });
    sections("grouped_areas", [&] { grouped_areas(context); });
    for (std::size_t part = 0; part < kAdversarialParts; ++part) {
      auto const name = "adversarial_" + std::to_string(part);
      sections(name.c_str(), [&] { adversarial(runner, false, part, kAdversarialParts); });
    }
    sections("adversarial_fine", [&] { adversarial(runner, true); });
    for (std::size_t mode = 0; mode < kSkewedModes; ++mode) {
      sections(("skewed_" + std::to_string(mode)).c_str(),
               [&] { skewed(t, SkewedPart::modes, mode); });
    }
    sections("skewed_bounds", [&] { skewed(t, SkewedPart::bounds); });
    for (std::uint64_t part = 0; part < kSkewedFaultParts; ++part) {
      sections(("skewed_merge_bound_faults_" + std::to_string(part)).c_str(), [&] {
        skewed(t, SkewedPart::merge_bound_faults, 0, {part, kSkewedFaultParts});
      });
    }
    sections("device_memory_limit", [&] { device_memory_limit(t); });
    sections("device_allocator", [&] { device_allocator(t); });
    sections("pool_accounting", [&] { pool_accounting(context); });
    sections("device_free_samples", [&] { device_free_samples(context); });
    sections("pool_errors", [&] { pool_errors(context); });
    sections("pool_exhaustion", [&] { pool_exhaustion(t, 1); });
    // Every seventh allocation, for the sanitizers.
    sections.named_only("pool_exhaustion_sampled", [&] { pool_exhaustion(t, 7); });
  }
  sections.finish();
  for (auto* chunk : t.hp_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : t.trip_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : t.hp_fine.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : t.trip_fine.tables) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(t.zone);
  cugeo_geometry_cudf_table_release(t.vend);
  cugeo_geometry_cudf_table_release(t.trip);
  cugeo_geometry_cudf_table_release(t.hp);
  std::printf("grouped Point hulls (PostgreSQL oracle): %d checks PASS\n", g_checks);
  return 0;
}
