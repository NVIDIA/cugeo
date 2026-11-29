// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_pair_support.hpp"
#include "live_stage_sections.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
using namespace pair_tables;

constexpr std::uint32_t kOutId = 1340;
constexpr std::uint32_t kOutReported = 1341;
constexpr std::uint32_t kOutLine = 1342;
constexpr std::uint32_t kOutRatio = 1343;
constexpr std::uint32_t kOutB1 = 1350;
constexpr std::uint32_t kOutB2 = 1351;
constexpr std::uint32_t kOutArea1 = 1352;
constexpr std::uint32_t kOutArea2 = 1353;
constexpr std::uint32_t kOutOverlap = 1354;
constexpr std::uint32_t kOutIou = 1355;
constexpr std::uint32_t kOutCount = 1356;
// A second Project re-emits its input's values under these ids.
constexpr std::uint32_t kRenamed = 100;

using Program = std::function<void(StageProgramBuilder&)>;


bool nullable(StageProgramBuilder& b, std::initializer_list<std::uint64_t> args) {
  return sb::any_nullable(b, args);
}
std::uint64_t f64(StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}
std::uint64_t add(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:add", "float64", {l, r}, sb::float64(nullable(b, {l, r})));
}
std::uint64_t sub(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return b.call("core:subtract", "float64", {l, r}, sb::float64(nullable(b, {l, r})));
}
std::uint64_t div_literal(StageProgramBuilder& b, std::uint64_t l, double divisor) {
  return b.call("core:divide", "float64_nonzero_literal", {l, f64(b, divisor)},
                sb::float64(nullable(b, {l})));
}
// l / NULLIF(v, 0).
std::uint64_t div_guarded(StageProgramBuilder& b, std::uint64_t l, std::uint64_t v) {
  auto const d = b.call("core:null_if", "float64_equality", {v, f64(b, 0.0)}, sb::float64(true));
  return b.call("core:divide", "float64_nullif_zero", {l, d}, sb::float64(true));
}
std::uint64_t case_when(StageProgramBuilder& b, std::uint64_t c, std::uint64_t t,
                        std::uint64_t e) {
  return b.call("core:case_when", "searched_float64", {c, t, e},
                sb::float64(nullable(b, {t, e})));
}
std::uint64_t eq0(StageProgramBuilder& b, std::uint64_t v) {
  return sb::compare(b, "core:equal", "float64", {v, f64(b, 0.0)});
}
std::uint64_t point(StageProgramBuilder& b, std::uint64_t relation, std::uint32_t field) {
  auto const value = b.field_in(relation, field);
  return b.occurrence_type(value).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
      ? value : sb::geom_from_wkb(b, value, sb::kPointFamily);
}
std::uint64_t region(StageProgramBuilder& b, std::uint64_t relation, std::uint32_t field) {
  auto const value = b.field_in(relation, field);
  return b.occurrence_type(value).logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY
      ? value : sb::geom_from_wkb(b, value, sb::kRegionFamilies);
}
std::uint64_t make_line(StageProgramBuilder& b, std::uint64_t a, std::uint64_t c) {
  auto type = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, nullable(b, {a, c}));
  type.unknown_crs = b.occurrence_type(a).unknown_crs || b.occurrence_type(c).unknown_crs;
  return b.call("spatial:make_line", "point_point", {a, c}, type);
}
std::uint64_t length(StageProgramBuilder& b, std::uint64_t line) {
  return b.call("spatial:length", "geometry", {line},
                sb::float64(nullable(b, {line})));
}
std::uint64_t area(StageProgramBuilder& b, std::uint64_t g) {
  return b.call("spatial:area", "geometry", {g}, sb::float64(nullable(b, {g})));
}
std::uint64_t intersection(StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  constexpr std::uint32_t kAll = (CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION << 1) - 1;
  return b.call("spatial:intersection", "geometry_geometry", {l, r},
                sb::geometry(kAll, nullable(b, {l, r})));
}
// ST_Length(ST_MakeLine(pickup, dropoff)) or ST_Distance(pickup, dropoff).
std::uint64_t metric(StageProgramBuilder& b, std::uint64_t rows, bool distance,
                     bool swap = false) {
  auto p = point(b, rows, kTripPickup);
  auto d = point(b, rows, kTripDropoff);
  if (swap) std::swap(p, d);
  return distance ? sb::distance(b, p, d) : length(b, make_line(b, p, d));
}


struct Q7 final {
  TripRows const* table{&kPpTrip};
  bool distance{};
  bool filter{};        // WHERE dist > 0 (a sparse frame: compacted operands)
  bool inline_ratio{};  // ratio computed in the metric Project (an equal call)
  bool swap{};          // ST_MakeLine(dropoff, pickup)
  bool ratio_ascending{};
  bool ratio_nulls_first{};
  std::uint64_t limit{100};
  // SORT (reported DESC NULLS FIRST, id DESC) before the metric: a breaker's
  // rows (streamed, its carried Points) feed the metric Project.
  bool sort_first{};
  bool unconstrained{};
  bool line_key{};  // TOP_K orders by line first (with inline_ratio: both equal calls are keys)
};

// READ [-> FILTER] [-> SORT] -> PROJECT (id, reported, line[, ratio])
// [-> PROJECT (.., ratio)] -> TOP_K (ratio, reported DESC, id).
void q7(StageProgramBuilder& b, Q7 const& q) {
  auto const read = trip_read(b, *q.table, q.unconstrained);
  auto rows = read;
  if (q.filter) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const zero = b.literal(sb::decimal(15, 5, false), true, sb::signed_bits(0));
    rows = b.filter(read, sb::compare(b, "core:less_than", "decimal",
                                      {zero, b.field_in(read, kTripDist)}));
  }
  if (q.sort_first) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    rows = b.sort(rows, {{b.field_in(rows, kTripDist), true, true},
                         {b.field_in(rows, kTripId), true, false}});
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const line = div_literal(b, metric(b, rows, q.distance, q.swap), 0.000009);
  std::vector<std::uint64_t> items{b.field_in(rows, kTripId), b.field_in(rows, kTripDist), line};
  std::vector<sb::FieldSpec> outputs{{kOutId, "id", sb::int64(false)},
                                     {kOutReported, "reported", sb::decimal(15, 5, true)},
                                     {kOutLine, "line", b.occurrence_type(line)}};
  auto const ratio_of = [&](std::uint64_t reported, std::uint64_t value) {
    return div_guarded(b, sb::to_float64(b, reported), value);
  };
  std::uint64_t out{};
  std::uint32_t base = 0;
  if (q.inline_ratio) {
    auto const again = div_literal(b, metric(b, rows, q.distance, q.swap), 0.000009);
    auto const ratio = ratio_of(b.field_in(rows, kTripDist), again);
    items.push_back(ratio);
    outputs.push_back({kOutRatio, "ratio", b.occurrence_type(ratio)});
    out = b.project(rows, items, outputs);
  } else {
    auto const lines = b.project(rows, items, outputs);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    base = kRenamed;
    auto const ratio = ratio_of(b.field_in(lines, kOutReported), b.field_in(lines, kOutLine));
    out = b.project(lines,
                    {b.field_in(lines, kOutId), b.field_in(lines, kOutReported),
                     b.field_in(lines, kOutLine), ratio},
                    {{base + kOutId, "id", sb::int64(false)},
                     {base + kOutReported, "reported", sb::decimal(15, 5, true)},
                     {base + kOutLine, "line", b.occurrence_type(line)},
                     {base + kOutRatio, "ratio", b.occurrence_type(ratio)}});
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  std::vector<sb::KeySpec> keys{
      {b.field_in(out, base + kOutRatio), !q.ratio_ascending, q.ratio_nulls_first},
      {b.field_in(out, base + kOutReported), true, true},
      {b.field_in(out, base + kOutId), false, false}};
  if (q.line_key) keys.insert(keys.begin(), {b.field_in(out, base + kOutLine), true, true});
  b.result(b.top_k(out, keys, q.limit));
}

// PROJECT (id, Length(p, d), Distance(p, d), Length(d, p)): three distinct
// metrics, over the rows of one Read, or over the PAIRS of the self-join on
// id that reads the dropoff from the right side (each pair joins a row with
// itself, so the oracle is pp_metric_bag's).
constexpr std::uint32_t kOtherTripId = 1310;
constexpr std::uint32_t kOtherTripDropoff = 1313;

void metric_bag_generic(StageProgramBuilder& b, TripRows const& table, bool pairs) {
  auto rows = trip_read(b, table);
  auto dropoff = kTripDropoff;
  if (pairs) {
    auto const other = b.read(table.input, table.domain,
                              {{kOtherTripId, "id", sb::int64(false), kTripId},
                               {kOtherTripDropoff, "dropoff", sb::binary(true), kTripDropoff}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    rows = b.join(rows, other,
                  sb::compare(b, "core:equal", "int64",
                              {b.field_in(rows, kTripId), b.field_in(other, kOtherTripId)}),
                  CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    dropoff = kOtherTripDropoff;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const p = [&] { return point(b, rows, kTripPickup); };
  auto const d = [&] { return point(b, rows, dropoff); };
  auto const l1 = length(b, make_line(b, p(), d()));
  auto const dist = sb::distance(b, p(), d());
  auto const l2 = length(b, make_line(b, d(), p()));
  b.result(b.project(rows, {b.field_in(rows, kTripId), l1, dist, l2},
                     {{kOutId, "id", sb::int64(false)},
                      {kOutLine, "l1", b.occurrence_type(l1)},
                      {kOutRatio, "d", b.occurrence_type(dist)},
                      {kOutReported, "l2", b.occurrence_type(l2)}}));
}

// pp_trip's rows with pickup and dropoff as raw WKB the Read decodes, so a
// program can project the raw payload beside its decodes.
TripRows const kPpTripRaw{"pp_trip_raw", "pp_trip_raw_rows", oracle::kPpTripRows,
                          oracle::kPpTripId, oracle::kPpTripDist,
                          oracle::kPpTripPickupWkb, oracle::kPpTripDropoffWkb};

cugeo_geometry_cudf_table* import_trip_raw(Context const& context, TripRows const& t) {
  TableImport table(context, t.rows);
  table.fixed<std::int64_t>(kTripId, "id", sb::int64(false), {t.id, t.id + t.rows});
  table.fixed<std::int64_t>(kTripDist, "dist", sb::decimal(15, 5, true), {t.dist, t.dist + t.rows});
  for (auto const& [field, name, rows] : {std::tuple{kTripPickup, "pickup", t.pickup},
                                          std::tuple{kTripDropoff, "dropoff", t.dropoff}}) {
    std::vector<std::uint8_t> chars, valid;
    std::vector<std::int64_t> offsets{0};
    for (std::size_t row = 0; row < t.rows; ++row) {
      auto const bytes = unhex(rows[row]);
      valid.push_back(bytes.has_value() ? 1 : 0);
      if (bytes.has_value()) chars.insert(chars.end(), bytes->begin(), bytes->end());
      offsets.push_back(static_cast<std::int64_t>(chars.size()));
    }
    table.sliced_binary(field, name, sb::binary(true), chars, offsets, valid);
    table.declare_wkb(field, CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  }
  return table.import(t.input, t.domain);
}

// The operands of each Length(MakeLine(a, b)) call equal_lengths projects:
// decoded pickup and dropoff, also with both raw payloads projected beside
// them, a literal second end, a SetSRID'd or a Centroid first end, or
// (kDifferent) (pickup, dropoff) and (dropoff, pickup) alternating.
enum class Operands : std::uint8_t { kDecoded, kRawKept, kLiteral, kSetSrid, kCentroid, kDifferent };

// PROJECT (id, `copies` Length(MakeLine(a, b)) calls[, raw pickup, raw dropoff]), over
// rows or over metric_bag_generic's PAIRS.
void equal_lengths(StageProgramBuilder& b, TripRows const& table, bool pairs,
                   std::uint32_t copies, Operands operands) {
  auto rows = trip_read(b, table);
  auto dropoff = kTripDropoff;
  if (pairs) {
    auto const other = b.read(table.input, table.domain,
                              {{kOtherTripId, "id", sb::int64(false), kTripId},
                               {kOtherTripDropoff, "dropoff", sb::binary(true), kTripDropoff}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    rows = b.join(rows, other,
                  sb::compare(b, "core:equal", "int64",
                              {b.field_in(rows, kTripId), b.field_in(other, kOtherTripId)}),
                  CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    dropoff = kOtherTripDropoff;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> items{b.field_in(rows, kTripId)};
  std::vector<sb::FieldSpec> outputs{{kOutId, "id", sb::int64(false)}};
  for (std::uint32_t i = 0; i < copies; ++i) {
    auto first = point(b, rows, kTripPickup);
    auto const type = b.occurrence_type(first);
    if (operands == Operands::kSetSrid) {
      first = b.call("spatial:set_srid", "geometry_srid_literal",
                     {first, b.literal(sb::int32(false), true, 0)}, type);
    } else if (operands == Operands::kCentroid) {
      first = b.call("spatial:centroid", "planar_geometry", {first}, type);
    }
    auto second = operands == Operands::kLiteral ? b.literal_geometry("POINT (1 2)")
                                                 : point(b, rows, dropoff);
    if (operands == Operands::kDifferent && i % 2 == 1) std::swap(first, second);
    auto const value = length(b, make_line(b, first, second));
    items.push_back(value);
    outputs.push_back({kOutLine + i, "l", b.occurrence_type(value)});
  }
  if (operands == Operands::kRawKept) {
    items.push_back(b.field_in(rows, kTripPickup));
    outputs.push_back({kOutLine + copies, "raw_pickup", sb::binary(true)});
    items.push_back(b.field_in(rows, dropoff));
    outputs.push_back({kOutLine + copies + 1, "raw_dropoff", sb::binary(true)});
  }
  b.result(b.project(rows, items, outputs));
}

// SELECT id, ST_Length(ST_MakeLine(pickup, dropoff)) / divisor ... ORDER BY id.
void length_over(StageProgramBuilder& b, TripRows const& table, double divisor) {
  auto const read = trip_read(b, table);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const v = div_literal(b, metric(b, read, false), divisor);
  auto const out = b.project(read, {b.field_in(read, kTripId), v},
                             {{kOutId, "id", sb::int64(false)},
                              {kOutLine, "v", b.occurrence_type(v)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(out, {{b.field_in(out, kOutId), false, false}}));
}


// pp_bldg32: pp_bldg with its ids as Int32. Int32 equality binds unwidened,
// so `b1.id <> b2.id` reaches the keyed self-pairs over bare Int32 key fields.
constexpr char const* kPpBldg32 = "pp_bldg32";
// pp_bldg_points' first three rows, ids 1, 2 and 3: one Point (0 0).
BldgRows const kPpBldgPoints3{"pp_bldg_points3", "pp_bldg_points3_rows", 3,
                              oracle::kPpBldgPointsId, oracle::kPpBldgPointsGeomWkb,
                              CUGEO_GEOMETRY_CUDF_FAMILY_POINT};

cugeo_geometry_cudf_table* import_bldg32(Context const& context) {
  TableImport table(context, kPpBldg.rows);
  std::vector<std::optional<std::int32_t>> ids;
  for (std::size_t row = 0; row < kPpBldg.rows; ++row) {
    auto const id = kPpBldg.id[row];
    ids.push_back(id.has_value() ? std::optional{static_cast<std::int32_t>(*id)} : std::nullopt);
  }
  table.fixed<std::int32_t>(kBldgId, "id", sb::int32(true), ids);
  table.geometry(kBldgGeom, "geom", true,
                 decode_wkb(context, {kPpBldg.geom, kPpBldg.geom + kPpBldg.rows}, CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(kPpBldg32, "pp_bldg32_rows");
}

std::uint64_t bldg32_read(StageProgramBuilder& b, bool other, std::uint32_t decode) {
  if (!other) {
    return b.read(kPpBldg32, "pp_bldg32_rows",
                  {{kBldgId, "id", sb::int32(true)},
                   {kBldgGeom, "geom", sb::binary(true), 0, 0, 0, 0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED, decode}});
  }
  return b.read(kPpBldg32, "pp_bldg32_rows",
                {{kBldgOtherId, "id", sb::int32(true), kBldgId},
                 {kBldgOtherGeom, "geom", sb::binary(true), kBldgGeom, 0, 0, 0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED, decode}});
}

enum class Key : std::uint8_t { kLess, kUnequal, kLessEqual };
enum class Out : std::uint8_t {
  kIou,
  kCount,
  kAreas,
  kSortedArea2,
  kOverlapOnly,
  kArea2Only,
  kLimitIds,  // LIMIT `limit` over (b1.id, b2.id)
};

struct Q9 final {
  BldgRows const* table{&kPpBldg};
  BldgRows const* other{};  // the right side's table (default: `table`)
  Key key{Key::kLess};
  bool swap_inputs{};   // JOIN(b2, b1): the key reads the right input first
  bool argswap{};       // ST_Intersects(b2, b1)
  bool inter_swap{};    // ST_Intersection(b2, b1)
  bool filter_right{};  // b2 = FILTER(id > 0)
  bool left_join{};
  bool area_conjunct{};  // AND ST_Area(ST_Intersection(b1, b2)) = 0
  bool int32_key{};      // pp_bldg32: the ids as Int32 (`<>` binds int4 equality)
  bool nullif_iou{};     // iou = ov / NULLIF(a1 + a2 - ov, 0), without the CASE
  std::optional<double> division_at{};  // AND 1 / (b2.id - division_at) < 1
  // AND (b2.id / (b2.id - division_at) IS NULL OR b2.id < division_at)
  bool division_wrapped{};
  Out out{Out::kIou};
  std::uint64_t limit{100};
  bool unconstrained{};
  // The planned decode of both geometry fields (default: the table's).
  std::optional<std::uint32_t> decode{};
};

// b1 JOIN b2 ON <key>(b1.id, b2.id) AND ST_Intersects(b1.geom, b2.geom).
std::uint64_t q9_pairs(StageProgramBuilder& b, Q9 const& q) {
  auto const decode = q.decode.value_or(q.table->decode_family);
  auto const r1 = q.int32_key ? bldg32_read(b, false, decode)
                              : bldg_read(b, *q.table, false, q.unconstrained, decode);
  auto r2 = q.int32_key
                ? bldg32_read(b, true, decode)
                : bldg_read(b, q.other != nullptr ? *q.other : *q.table, true, q.unconstrained,
                            q.decode.has_value() || q.other == nullptr ? std::optional{decode}
                                                                      : std::nullopt);
  if (q.filter_right) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const zero = b.literal(sb::int64(false), true, sb::signed_bits(0));
    r2 = b.filter(r2, sb::compare(b, "core:less_than", "int64",
                                  {zero, b.field_in(r2, kBldgOtherId)}));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const id1 = b.field_in(r1, kBldgId);
  auto const id2 = b.field_in(r2, kBldgOtherId);
  std::uint64_t key{};
  switch (q.key) {
    case Key::kLess:
      key = sb::compare(b, "core:less_than", "int64", {id1, id2});
      break;
    case Key::kUnequal:
      key = sb::not_(b, sb::compare(b, "core:equal", q.int32_key ? "int32" : "int64", {id1, id2}));
      break;
    case Key::kLessEqual:
      key = sb::compare(b, "core:less_equal", "int64", {id1, id2});
      break;
  }
  auto g1 = region(b, r1, kBldgGeom);
  auto g2 = region(b, r2, kBldgOtherGeom);
  auto const intersects = q.argswap ? sb::spatial_predicate(b, "spatial:intersects", g2, g1)
                                    : sb::spatial_predicate(b, "spatial:intersects", g1, g2);
  auto on = sb::and_(b, key, intersects);
  if (q.area_conjunct) {
    on = sb::and_(b, on, eq0(b, area(b, intersection(b, region(b, r1, kBldgGeom),
                                                     region(b, r2, kBldgOtherGeom)))));
  }
  if (q.division_at.has_value()) {
    if (q.division_wrapped) {
      auto const id = b.field_in(r2, kBldgOtherId);
      auto const at = b.literal(sb::int64(false), true,
                                sb::signed_bits(static_cast<std::int64_t>(*q.division_at)));
      auto const int8 = [&](char const* name, std::uint64_t left, std::uint64_t right) {
        return b.call(name, "int64_int64", {left, right}, sb::int64(nullable(b, {left, right})));
      };
      auto const quotient = int8("core:divide", id, int8("core:subtract", id, at));
      on = sb::and_(b, on,
                    sb::or_(b, sb::is_null(b, quotient),
                            sb::compare(b, "core:less_than", "int64", {id, at})));
    } else {
      auto const id = sb::to_float64(b, b.field_in(r2, kBldgOtherId));
      auto const quotient = b.call("core:divide", "float64_checked",
                                   {f64(b, 1.0), sub(b, id, f64(b, *q.division_at))},
                                   sb::float64(nullable(b, {id})));
      on = sb::and_(b, on,
                    sb::compare(b, "core:less_than", "float64", {quotient, f64(b, 1.0)}));
    }
  }
  return q.swap_inputs
             ? b.join(r2, r1, on, q.left_join ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER)
             : b.join(r1, r2, on, q.left_join ? CUGEO_GEOMETRY_CUDF_JOIN_LEFT : CUGEO_GEOMETRY_CUDF_JOIN_INNER);
}

void q9(StageProgramBuilder& b, Q9 const& q) {
  auto const pairs = q9_pairs(b, q);
  if (q.out == Out::kLimitIds) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const ids = b.project(pairs, {b.field_in(pairs, kBldgId), b.field_in(pairs, kBldgOtherId)},
                               {{kOutB1, "building_1", sb::int64(true)},
                                {kOutB2, "building_2", sb::int64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.limit(ids, q.limit));
    return;
  }
  if (q.out == Out::kCount) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    b.result(b.aggregate(pairs, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{kOutCount, "count", sb::int64(false)}}));
    return;
  }
  if (q.out == Out::kSortedArea2) {
    // ST_Area(r.geom) read after the pairs are sorted.
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sorted = b.sort(pairs, {{b.field_in(pairs, kBldgId), false, false},
                                       {b.field_in(pairs, kBldgOtherId), false, false}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const a2 = area(b, region(b, sorted, kBldgOtherGeom));
    b.result(b.project(sorted, {b.field_in(sorted, kBldgId), b.field_in(sorted, kBldgOtherId), a2},
                       {{kOutB1, "building_1", sb::int64(true)},
                        {kOutB2, "building_2", sb::int64(true)},
                        {kOutArea2, "area2", b.occurrence_type(a2)}}));
    return;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const g1 = [&] { return region(b, pairs, kBldgGeom); };
  auto const g2 = [&] { return region(b, pairs, kBldgOtherGeom); };
  std::vector<std::uint64_t> items{b.field_in(pairs, kBldgId), b.field_in(pairs, kBldgOtherId)};
  std::vector<sb::FieldSpec> outputs{{kOutB1, "building_1", sb::int64(true)},
                                     {kOutB2, "building_2", sb::int64(true)}};
  auto const push = [&](std::uint64_t value, std::uint32_t id, char const* name) {
    items.push_back(value);
    outputs.push_back({id, name, b.occurrence_type(value)});
  };
  auto const overlap = [&] {
    return area(b, q.inter_swap ? intersection(b, g2(), g1()) : intersection(b, g1(), g2()));
  };
  switch (q.out) {
    case Out::kOverlapOnly:
      push(overlap(), kOutOverlap, "overlap_area");
      b.result(b.project(pairs, items, outputs));
      return;
    case Out::kArea2Only:
      push(area(b, g2()), kOutArea2, "area2");
      b.result(b.project(pairs, items, outputs));
      return;
    case Out::kAreas: {
      push(area(b, g1()), kOutArea1, "area1");
      push(area(b, g2()), kOutArea2, "area2");
      auto const projected = b.project(pairs, items, outputs);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      b.result(b.sort(projected, {{b.field_in(projected, kOutB1), false, false},
                                  {b.field_in(projected, kOutB2), false, false}}));
      return;
    }
    default:
      break;
  }
  push(area(b, g1()), kOutArea1, "area1");
  push(area(b, g2()), kOutArea2, "area2");
  push(overlap(), kOutOverlap, "overlap_area");
  auto const p = b.project(pairs, items, outputs);
  // CASE WHEN ov = 0 THEN 0.0 WHEN (a1 + a2 - ov) = 0 THEN 1.0
  //      ELSE ov / NULLIF(a1 + a2 - ov, 0) END
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const f = [&](std::uint32_t id) { return b.field_in(p, id); };
  auto const union_of = [&] { return sub(b, add(b, f(kOutArea1), f(kOutArea2)), f(kOutOverlap)); };
  auto const iou =
      q.nullif_iou
          ? div_guarded(b, f(kOutOverlap), union_of())
          : case_when(b, eq0(b, f(kOutOverlap)), f64(b, 0.0),
                      case_when(b, eq0(b, union_of()), f64(b, 1.0),
                                div_guarded(b, f(kOutOverlap), union_of())));
  std::vector<std::uint64_t> all;
  std::vector<sb::FieldSpec> renamed;
  for (auto const& field : outputs) {
    all.push_back(f(field.id));
    renamed.push_back({kRenamed + field.id, field.name, field.type});
  }
  all.push_back(iou);
  renamed.push_back({kRenamed + kOutIou, "iou", b.occurrence_type(iou)});
  auto const scored = b.project(p, all, renamed);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  b.result(b.top_k(scored,
                   {{b.field_in(scored, kRenamed + kOutIou), true, true},
                    {b.field_in(scored, kRenamed + kOutB1), false, false},
                    {b.field_in(scored, kRenamed + kOutB2), false, false}},
                   q.limit));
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

struct Pages final {
  std::uint64_t metric{};  // point-pair metric page (0: budget-derived)
  std::uint64_t pairs{};   // SPATIAL_JOIN page (0: budget-derived)
};

Observed run(Executor& ex, Tables& t, Program const& build, Mode mode = Mode::kResident,
             Pages pages = {}, stage::StageFaults faults = {}, bool default_segments = false) {
  stage::StageRuntimeTestHooks hooks;
  hooks.default_segments = default_segments;
  hooks.point_pair_metric_page_capacity = pages.metric;
  hooks.spatial_join_page_capacity = pages.pairs;
  hooks.faults = faults;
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

// Oracle case `name` resident, streamed and one row per chunk, and resident
// at metric pages of 1 and 3; every successful run is bit-identical to the
// resident one (ordered) or the same multiset (unordered).
void expect_q7(Executor& ex, Tables& t, char const* name, Program const& build,
               std::vector<std::size_t> metrics, std::size_t input_rows,
               bool compacted = false, std::uint64_t measurements_per_frame = 1) {
  auto const& expected = find_case(name);
  CompareOptions options;
  options.metrics = std::move(metrics);
  auto const resident = run(ex, t, build);
  compare_case(std::string{name} + " resident", resident.run, expected, options);
  auto const& m = resident.hooks.point_pair_metric;
  ++g_checks;
  CHECK((compacted ? m.compacted_measurements : m.direct_measurements) ==
                measurements_per_frame &&
            (compacted ? m.direct_measurements : m.compacted_measurements) == 0,
        "[%s] %llu direct, %llu compacted measurements", name,
        static_cast<unsigned long long>(m.direct_measurements),
        static_cast<unsigned long long>(m.compacted_measurements));
  auto const same = [&](std::string const& label, Run const& got) {
    if (expected.ordered) {
      same_result(label, got, resident.run);
    } else {
      expect_same(label, got, resident.run, false);
    }
  };
  for (auto const mode : {Mode::kStreamed, Mode::kChunk1}) {
    auto const observed = run(ex, t, build, mode);
    auto const label = std::string{name} + " " + mode_name(mode);
    compare_case(label, observed.run, expected, options);
    same(label + " bits", observed.run);
    ++g_checks;
    auto const& streamed = observed.hooks.point_pair_metric;
    CHECK(streamed.direct_measurements + streamed.compacted_measurements >=
              measurements_per_frame,
          "[%s] no measurement", label.c_str());
  }
  for (auto const page : {std::uint64_t{1}, std::uint64_t{3}}) {
    auto const observed = run(ex, t, build, Mode::kResident, {page, 0});
    auto const label = std::string{name} + " page " + std::to_string(page);
    compare_case(label, observed.run, expected, options);
    same(label + " bits", observed.run);
    auto const& paged = observed.hooks.point_pair_metric;
    ++g_checks;
    CHECK(paged.pages * page >= input_rows * measurements_per_frame,
          "[%s] %llu pages for %zu rows",
          label.c_str(), static_cast<unsigned long long>(paged.pages), input_rows);
  }
}

// How a q9 join runs: the strategy admission records from the planned
// decode, when its frame's layout holds, else the default pairs. The
// keyed self-pairs need region-layout decodes and region rows; the Point
// equality join (whose key comparison stays a residual) Point decodes and
// Point rows.
enum class Strategy : std::uint8_t { kKeyed, kPointEquality, kDefault };

bool q9_points(Q9 const& q) { return q.table == &kPpBldgPoints || q.table == &kPpBldgPoints3; }

Strategy q9_strategy(Q9 const& q) {
  auto const decode = q.decode.value_or(q.table->decode_family);
  if (q.left_join) return Strategy::kDefault;
  if (decode == CUGEO_GEOMETRY_CUDF_FAMILY_POINT) {
    return q9_points(q) ? Strategy::kPointEquality : Strategy::kDefault;
  }
  if (decode != CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION || q9_points(q) || q.filter_right ||
      q.other != nullptr || q.key == Key::kLessEqual) {
    return Strategy::kDefault;
  }
  return Strategy::kKeyed;
}

// Whether a q9 program measures overlap areas through the SDK: Point-layout
// operands give +0 without a call.
bool q9_measures_overlap(Q9 const& q) {
  return (q.out == Out::kIou || q.out == Out::kOverlapOnly) && !q9_points(q);
}

// The strategy counters of one q9 run at page bound `page` (0: the
// budget-derived page; a failed run publishes none).
void check_q9_strategy(std::string const& label, Q9 const& q, Observed const& observed,
                       std::uint64_t page, bool forced_default = false) {
  if (observed.run.status != CUGEO_GEOMETRY_CUDF_SUCCESS) return;
  auto const& h = observed.hooks;
  auto const strategy = forced_default ? Strategy::kDefault : q9_strategy(q);
  ++g_checks;
  CHECK(h.spatial_join_keyed_runs == (strategy == Strategy::kKeyed ? 1u : 0u) &&
            h.spatial_join_point_equality_runs == (strategy == Strategy::kPointEquality ? 1u : 0u),
        "[%s] %llu keyed, %llu Point equality runs", label.c_str(),
        static_cast<unsigned long long>(h.spatial_join_keyed_runs),
        static_cast<unsigned long long>(h.spatial_join_point_equality_runs));
  // Keyed self-pairs prepare one index of both inputs, and open one cold
  // ST_Intersects cursor, which runs the BVH with decline NONE as the build
  // rule picks it (cugeo_geometry_cuda_candidate_decline); the Point equality join opens
  // none.
  if (strategy == Strategy::kKeyed) {
    auto const& c = h.region_pair_cursors;
    CHECK(h.spatial_join_index_preparations == 1 && h.spatial_join_probe_index_preparations == 0 &&
              c.opened == 1 && c.strategies[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH] == 1 &&
              c.declines[CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE] == 1,
          "[%s] %llu index preparations, %llu probe, %llu cursors", label.c_str(),
          static_cast<unsigned long long>(h.spatial_join_index_preparations),
          static_cast<unsigned long long>(h.spatial_join_probe_index_preparations),
          static_cast<unsigned long long>(c.opened));
  } else if (strategy == Strategy::kPointEquality) {
    CHECK(h.region_pair_cursors.opened == 0, "[%s] %llu region-pair cursors", label.c_str(),
          static_cast<unsigned long long>(h.region_pair_cursors.opened));
    // One host read of the pair count per run, and no more pairs held at
    // once than a page: pp_bldg_points repeats (0, 0) four times, more
    // than pages of 1, 2 and 3 hold.
    CHECK(h.spatial_join_point_equality_reads == 1 &&
              (page == 0 || h.spatial_join_point_equality_max_pairs <= page) &&
              (h.spatial_join_pairs == 0) == (h.spatial_join_point_equality_max_pairs == 0),
          "[%s] %llu Point equality reads, %llu pairs held at once", label.c_str(),
          static_cast<unsigned long long>(h.spatial_join_point_equality_reads),
          static_cast<unsigned long long>(h.spatial_join_point_equality_max_pairs));
  }
  // Keyed self-pairs over one page measure each unordered pair once: a
  // `<>` key's two orders of a pair read one measurement.
  if (strategy == Strategy::kKeyed && q.key == Key::kUnequal && page == 0 &&
      q9_measures_overlap(q) && h.spatial_join_pages == 1) {
    CHECK(2 * h.overlap_areas.pairs == h.spatial_join_residual_pairs,
          "[%s] %llu overlap pairs measured for %llu pairs", label.c_str(),
          static_cast<unsigned long long>(h.overlap_areas.pairs),
          static_cast<unsigned long long>(h.spatial_join_residual_pairs));
  }
  CHECK((h.overlap_areas.calls != 0) == (q9_measures_overlap(q) && h.spatial_join_pairs != 0),
        "[%s] %llu overlap area calls", label.c_str(),
        static_cast<unsigned long long>(h.overlap_areas.calls));
}

// Oracle case `name` through the generic composition (SPATIAL_JOIN, then
// PROJECT): at the budget-derived page and at pages of 1, 2, 3 and 7, each
// identical to the budget-derived run, with the strategy its join condition
// and rows admit; and at the budget-derived page with every join forced to
// its default pairs, the same result.
void expect_q9(Executor& ex, Tables& t, char const* name, Q9 const& q,
               std::vector<std::size_t> approximate) {
  auto const& expected = find_case(name);
  CompareOptions options;
  options.approximate = std::move(approximate);
  auto const build = [q](StageProgramBuilder& b) { q9(b, q); };
  auto const first = run(ex, t, build);
  auto const same = [&](std::string const& label, Run const& got) {
    if (expected.ordered) {
      same_result(label, got, first.run);
    } else {
      expect_same(label, got, first.run, false);
    }
  };
  for (auto const page : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
                          std::uint64_t{3}, std::uint64_t{7}}) {
    auto const observed = page == 0 ? first : run(ex, t, build, Mode::kResident, {0, page});
    auto const label = std::string{name} + " page " + std::to_string(page);
    compare_case(label, observed.run, expected, options);
    if (page != 0) same(label + " bits", observed.run);
    check_q9_strategy(label, q, observed, page);
  }
  stage::StageFaults faults;
  faults.default_join_strategies = true;
  auto const fallback = run(ex, t, build, Mode::kResident, {}, faults);
  auto const label = std::string{name} + " default pairs";
  compare_case(label, fallback.run, expected, options);
  same(label + " bits", fallback.run);
  check_q9_strategy(label, q, fallback, 0, true);
  if (!q9_measures_overlap(q)) return;
  // Every overlap measurement of more than one pair refused for capacity:
  // each range is measured again in halves down to single pairs.
  stage::StageFaults capacity;
  capacity.overlap_area_pairs = 1;
  auto const split = run(ex, t, build, Mode::kResident, {}, capacity);
  auto const split_label = std::string{name} + " overlap capacity";
  compare_case(split_label, split.run, expected, options);
  same(split_label + " bits", split.run);
  auto const& o = split.hooks.overlap_areas;
  ++g_checks;
  auto const& unfaulted = first.hooks.overlap_areas;
  CHECK(o.calls == o.pairs && o.pairs == unfaulted.pairs &&
            (unfaulted.calls == unfaulted.pairs || o.splits != 0),
        "[%s] %llu calls, %llu pairs, %llu splits", split_label.c_str(),
        static_cast<unsigned long long>(o.calls), static_cast<unsigned long long>(o.pairs),
        static_cast<unsigned long long>(o.splits));
}


void q7_cases(Executor& ex, Tables& t) {
  auto const shape = [](Q7 q) { return [q](StageProgramBuilder& b) { q7(b, q); }; };
  auto const rows = oracle::kPpTripRows;
  expect_q7(ex, t, "pp_q7", shape({}), {}, rows);
  expect_q7(ex, t, "pp_q7_distance", shape({.distance = true}), {}, rows);
  expect_q7(ex, t, "pp_q7_makeline_swap", shape({.swap = true}), {}, rows);
  expect_q7(ex, t, "pp_q7_asc", shape({.ratio_ascending = true}), {}, rows);
  expect_q7(ex, t, "pp_q7_nulls_first", shape({.ratio_nulls_first = true}), {}, rows);
  expect_q7(ex, t, "pp_q7_limit7", shape({.limit = 7}), {}, rows);
  expect_q7(ex, t, "pp_q7_limit1", shape({.limit = 1}), {}, rows);
  expect_q7(ex, t, "pp_q7_limit1000", shape({.limit = 1000}), {}, rows);
  // The inline ratio's two equal metric calls. The PROJECT -> TOP_K segment
  // evaluates the key items (the ratio's call) over the rows, then the line
  // over the TOP_K candidates in a second frame: one measurement per frame.
  expect_q7(ex, t, "pp_q7_inline", shape({.inline_ratio = true}), {}, rows, false, 2);
  // A filtered (sparse) frame: both operands compacted in frame order.
  expect_q7(ex, t, "pp_q7_filter", shape({.filter = true}), {}, 21, true);
  expect_q7(ex, t, "pp_metric_bag",
            [](StageProgramBuilder& b) { metric_bag_generic(b, kPpTrip, false); }, {1, 2, 3},
            rows, false, 3);
  // SORT -> PROJECT: the metric reads the sorted (so compacted)
  // operands; streamed, the SORT's carried Points. The TOP_K's total order
  // makes the result the oracle's.
  expect_q7(ex, t, "pp_q7", shape({.sort_first = true}), {}, rows, true);
  expect_q7(ex, t, "pp_q7_filter", shape({.filter = true, .sort_first = true}), {}, 21,
            true);
  expect_q7(ex, t, "pp_q7_limit7", shape({.limit = 7, .sort_first = true}), {}, rows, true);
  // Distance over the sorted operands: its NULL for a NULL or EMPTY operand
  // reads the row states of the gathered geometries.
  expect_q7(ex, t, "pp_q7_distance", shape({.distance = true, .sort_first = true}), {}, rows,
            true);
}

// The plan numbers a Project's distinct metric calls as compact slots
// [0, point_pair_metrics()), equal calls sharing one, so each frame's cache
// is sized once and read by slot.
void metric_slots() {
  struct Shape final {
    char const* name;
    Program build;
    std::size_t calls;
    std::size_t slots;
  };
  auto const q7_inline = [](StageProgramBuilder& b) { q7(b, {.inline_ratio = true}); };
  std::vector<Shape> const shapes{
      {"q7 inline", q7_inline, 2, 1},
      {"metric bag", [](StageProgramBuilder& b) { metric_bag_generic(b, kPpTrip, false); }, 3, 3},
      {"metric bag pairs", [](StageProgramBuilder& b) { metric_bag_generic(b, kPpTrip, true); },
       3, 3},
      {"three equal", [](StageProgramBuilder& b) {
         equal_lengths(b, kPpTrip, false, 3, Operands::kDecoded); }, 3, 1},
      {"alternating", [](StageProgramBuilder& b) {
         equal_lengths(b, kPpTrip, false, 4, Operands::kDifferent); }, 4, 2},
  };
  for (auto const& shape : shapes) {
    StageProgramBuilder b;
    shape.build(b);
    stage::StagePlan const plan{b.finish()};
    std::vector<std::size_t> slots;
    for (auto const& expression : plan.expressions()) {
      if (expression.point_pair_metric != stage::kNone) slots.push_back(expression.point_pair_metric);
    }
    auto const count = plan.point_pair_metrics();
    auto distinct = slots;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    ++g_checks;
    CHECK(slots.size() == shape.calls && count == shape.slots && distinct.size() == count &&
              (distinct.empty() || distinct.back() == count - 1),
          "[%s] %zu calls, %zu slots of %zu distinct, largest %zu", shape.name, slots.size(),
          count, distinct.size(), distinct.empty() ? stage::kNone : distinct.back());
  }
}

// Equal metric calls of a PROJECT inside a PROJECT -> TOP_K segment chain are
// measured once per frame the chain evaluates; the same program run DEFAULT
// (no segments) evaluates the PROJECT over one frame, measured once, and
// returns the same rows.
void segment_sharing(Executor& ex, Tables& t) {
  struct Shape final {
    char const* name;
    Q7 q;
    std::uint64_t segmented;  // measurements under the segment chain
  };
  // inline: the key frame measures the ratio's call, the candidates' frame the
  // line's. both keys: both equal calls are keys, measured in the key frame.
  for (auto const& shape : {Shape{"inline", {.inline_ratio = true}, 2},
                            Shape{"both keys", {.inline_ratio = true, .line_key = true}, 1}}) {
    auto const build = [&](StageProgramBuilder& b) { q7(b, shape.q); };
    auto const segmented = run(ex, t, build);
    auto const plain = run(ex, t, build, Mode::kResident, {}, {}, true);
    auto const measured = [](Observed const& o) {
      return o.hooks.point_pair_metric.direct_measurements +
             o.hooks.point_pair_metric.compacted_measurements;
    };
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, segmented.run, shape.name);
    same_result(std::string{shape.name} + " segments vs DEFAULT", segmented.run, plain.run);
    ++g_checks;
    CHECK(segmented.hooks.segment_frames > 0 && plain.hooks.segment_frames == 0 &&
              measured(segmented) == shape.segmented && measured(plain) == 1,
          "[%s] segment frames %llu / %llu, measurements %llu segmented, %llu DEFAULT",
          shape.name, static_cast<unsigned long long>(segmented.hooks.segment_frames),
          static_cast<unsigned long long>(plain.hooks.segment_frames),
          static_cast<unsigned long long>(measured(segmented)),
          static_cast<unsigned long long>(measured(plain)));
  }
}

// ST_Length(ST_MakeLine) and ST_Distance: the generic evaluator measures
// every pair with the same metric and semantics (NULL for a NULL operand,
// Length +0 and Distance NULL for an EMPTY one), over rows (resident,
// streamed, one row per chunk) and over a join's PAIRS. Equal calls of one
// PROJECT are measured once per frame, over rows and over PAIRS.
void generic_metrics(Executor& ex, Tables& t) {
  auto const& expected = find_case("pp_metric_bag");
  auto const check = [&](std::string const& label, Observed const& observed) {
    compare_case(label, observed.run, expected, CompareOptions{.metrics = {1, 2, 3}});
    auto const& m = observed.hooks.point_pair_metric;
    ++g_checks;
    CHECK(m.direct_measurements + m.compacted_measurements >= 3,
          "[%s] %llu direct, %llu compacted measurements", label.c_str(),
          static_cast<unsigned long long>(m.direct_measurements),
          static_cast<unsigned long long>(m.compacted_measurements));
  };
  auto const rows = [](StageProgramBuilder& b) { metric_bag_generic(b, kPpTrip, false); };
  for (auto const mode : {Mode::kResident, Mode::kStreamed, Mode::kChunk1}) {
    check(std::string{"generic rows "} + mode_name(mode), run(ex, t, rows, mode));
  }
  auto const pairs = [](StageProgramBuilder& b) { metric_bag_generic(b, kPpTrip, true); };
  check("generic pairs", run(ex, t, pairs));
  check("generic pairs page 1", run(ex, t, pairs, Mode::kResident, {1, 0}));
  auto const measured = [](Observed const& observed) {
    auto const& m = observed.hooks.point_pair_metric;
    return m.direct_measurements + m.compacted_measurements;
  };
  struct Form final {
    char const* name;
    Operands operands;
  };
  for (auto const& form : {Form{"decoded", Operands::kDecoded}, Form{"raw kept", Operands::kRawKept},
                           Form{"literal", Operands::kLiteral}, Form{"set_srid", Operands::kSetSrid},
                           Form{"centroid", Operands::kCentroid},
                           Form{"different", Operands::kDifferent}}) {
    for (auto const over_pairs : {false, true}) {
      for (auto const mode : {Mode::kResident, Mode::kStreamed}) {
        if (over_pairs && mode != Mode::kResident) continue;
        auto const label = std::string{"equal calls "} + form.name + (over_pairs ? " pairs " : " rows ") +
                           mode_name(mode);
        auto const copies = form.operands == Operands::kDifferent ? 2u : 3u;
        if (form.operands == Operands::kRawKept && mode != Mode::kResident) continue;
        auto const& table = form.operands == Operands::kRawKept ? kPpTripRaw : kPpTrip;
        auto const one = run(ex, t, [&](StageProgramBuilder& b) {
          equal_lengths(b, table, over_pairs, 1, form.operands);
        }, mode);
        auto const many = run(ex, t, [&](StageProgramBuilder& b) {
          equal_lengths(b, table, over_pairs, copies, form.operands);
        }, mode);
        expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, one.run, label + " one");
        expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, many.run, label + " many");
        // Equal calls are measured once per frame; different ones each.
        auto const want = form.operands == Operands::kDifferent ? copies * measured(one)
                                                                : measured(one);
        ++g_checks;
        CHECK(measured(one) >= 1 && measured(many) == want,
              "[%s] one call %llu measurements, %u calls %llu (want %llu)", label.c_str(),
              static_cast<unsigned long long>(measured(one)), copies,
              static_cast<unsigned long long>(measured(many)),
              static_cast<unsigned long long>(want));
      }
    }
  }
}

// Huge coordinates and non-finite ones (resident: the tables are not chunked).
// PostgreSQL measures a Point with a NaN (not POINT EMPTY) or infinite
// coordinate: its Length is NaN or +Inf and its Distance NULL.
void q7_edges(Executor& ex, Tables& t) {
  struct Edge final {
    char const* name;
    Program build;
    std::vector<std::size_t> metrics;
  };
  auto const shape = [](Q7 q) { return [q](StageProgramBuilder& b) { q7(b, q); }; };
  std::vector<Edge> const edges{
      {"pp_q7_big", shape({.table = &kPpTripBig}), {}},
      {"pp_q7_big_distance", shape({.table = &kPpTripBig, .distance = true}), {}},
      {"pp_len_div_underflow", [](StageProgramBuilder& b) { length_over(b, kPpTripBig, 1e300); },
       {}},
      {"pp_len_div_overflow", [](StageProgramBuilder& b) { length_over(b, kPpTripBig, 1e-160); },
       {}},
      {"pp_q7_nonfinite", shape({.table = &kPpTripNonfinite}), {}},
      {"pp_q7_nonfinite_distance", shape({.table = &kPpTripNonfinite, .distance = true}), {}},
      {"pp_metric_bag_nonfinite",
       [](StageProgramBuilder& b) { metric_bag_generic(b, kPpTripNonfinite, false); }, {1, 2, 3}},
      {"pp_metric_bag_nonfinite",
       [](StageProgramBuilder& b) { metric_bag_generic(b, kPpTripNonfinite, true); }, {1, 2, 3}},
  };
  for (auto const& edge : edges) {
    auto const& expected = find_case(edge.name);
    CompareOptions options;
    options.metrics = edge.metrics;
    for (auto const page : {std::uint64_t{0}, std::uint64_t{1}}) {
      auto const observed = run(ex, t, edge.build, Mode::kResident, {page, 0});
      compare_or_status(std::string{edge.name} + " page " + std::to_string(page), observed.run,
                        expected, options);
    }
  }
}

void q9_cases(Executor& ex, Tables& t) {
  std::vector<std::size_t> const areas{2, 3, 4, 5};
  expect_q9(ex, t, "pp_q9", {}, areas);
  expect_q9(ex, t, "pp_q9_limit10", {.limit = 10}, areas);
  expect_q9(ex, t, "pp_q9_limit1000", {.limit = 1000}, areas);
  expect_q9(ex, t, "pp_q9_argswap", {.argswap = true}, areas);
  expect_q9(ex, t, "pp_q9_inter_swap", {.inter_swap = true}, areas);
  expect_q9(ex, t, "pp_q9_neq", {.key = Key::kUnequal}, areas);
  // The key reads the join's right input first: descending orientation.
  expect_q9(ex, t, "pp_q9", {.swap_inputs = true}, areas);
  expect_q9(ex, t, "pp_q9_neq", {.key = Key::kUnequal, .swap_inputs = true}, areas);
  expect_q9(ex, t, "pp_q9_count_pairs", {.out = Out::kCount}, {});
  expect_q9(ex, t, "pp_q9_count_pairs_neq", {.key = Key::kUnequal, .argswap = true, .out = Out::kCount},
            {});
  // The same `<>` pairs over Int32 key fields (widened exactly by the stage).
  expect_q9(ex, t, "pp_q9_count_pairs_neq",
            {.key = Key::kUnequal, .argswap = true, .int32_key = true, .out = Out::kCount}, {});
  // r.id > l.id AND ST_Intersects(r.geom, l.geom).
  expect_q9(ex, t, "pp_q9_overlap_only", {.argswap = true, .out = Out::kOverlapOnly}, {});
  expect_q9(ex, t, "pp_q9_area2_only", {.out = Out::kArea2Only}, {});
  // The pairs are sorted before the area is read: the area slots ride
  // through the pages' concatenation and the sort's gather.
  expect_q9(ex, t, "pp_q9_area2_only", {.out = Out::kSortedArea2}, {});
}

// Q9 over the other building tables.
void q9_tables(Executor& ex, Tables& t) {
  std::vector<std::size_t> const areas{2, 3, 4, 5};
  expect_q9(ex, t, "pp_q9_non_dyadic", {.table = &kPpBldgNd}, areas);
  // LineStrings beside Polygons: line contacts pair, a line's area and
  // overlap are 0, and a zero union follows the query's CASE or NULLIF.
  expect_q9(ex, t, "pp_q9_mixed", {.table = &kPpBldgMixed}, areas);
  expect_q9(ex, t, "pp_q9_mixed_neq", {.table = &kPpBldgMixed, .key = Key::kUnequal}, areas);
  expect_q9(ex, t, "pp_q9_mixed_nullif", {.table = &kPpBldgMixed, .nullif_iou = true}, areas);
  // A Point column: equal coordinates pair (-0 equals 0), every area is 0.
  expect_q9(ex, t, "pp_q9_points", {.table = &kPpBldgPoints}, areas);
  expect_q9(ex, t, "pp_q9_points_neq", {.table = &kPpBldgPoints, .key = Key::kUnequal}, areas);
  // Admission records the planned decode's strategy; a frame whose layout
  // the strategy does not hold runs the default pairs, never the other
  // strategy: Point rows planned as region decodes (KEYED_SELF_PAIRS
  // recorded), and region rows planned as Point decodes (POINT_EQUALITY
  // recorded).
  expect_q9(ex, t, "pp_q9_points",
            {.table = &kPpBldgPoints, .decode = CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION}, areas);
  expect_q9(ex, t, "pp_q9_non_dyadic", {.table = &kPpBldgNd, .decode = CUGEO_GEOMETRY_CUDF_FAMILY_POINT},
            areas);
  expect_q9(ex, t, "pp_q9_zero_length", {.table = &kPpBldgZero}, areas);
  expect_q9(ex, t, "pp_q9_topology_areas", {.table = &kPpBldgBad, .out = Out::kAreas}, {2, 3});
  expect_q9(ex, t, "pp_q9_topology_count", {.table = &kPpBldgBad, .out = Out::kCount}, {});
  // Captured TopologyException (XX000) maps to the invalid-operand capability-gap status.
  for (auto const page : {std::uint64_t{0}, std::uint64_t{1}}) {
    auto const observed =
        run(ex, t, [](StageProgramBuilder& b) { q9(b, {.table = &kPpBldgBad}); },
            Mode::kResident, {0, page});
    compare_or_status("pp_q9_topology_error page " + std::to_string(page), observed.run,
                      find_case("pp_q9_topology_error"));
    std::fprintf(stderr, "[pp_q9_topology_error] native: %s\n", observed.run.message.c_str());
  }
}

void fault_injection(Executor& ex, Tables& t, Context const& context) {
  struct Shape final {
    char const* oracle;
    Program build;
    Pages pages;
    CompareOptions comparison;
    Mode mode{Mode::kResident};
  };
  std::vector<Shape> const shapes{
      {"pp_q7", [](StageProgramBuilder& b) { q7(b, {}); }, {3, 0}, CompareOptions{}},
      {"pp_q7_filter", [](StageProgramBuilder& b) { q7(b, {.filter = true}); }, {0, 0}, CompareOptions{}},
      // Streamed SORT -> PROJECT: the SORT carries Points per chunk.
      {"pp_q7", [](StageProgramBuilder& b) { q7(b, {.sort_first = true}); }, {3, 0}, CompareOptions{},
       Mode::kStreamed},
      {"pp_q9", [](StageProgramBuilder& b) { q9(b, {}); }, {0, 3}, CompareOptions{.approximate = {2, 3, 4, 5}}},
      {"pp_q9_neq", [](StageProgramBuilder& b) { q9(b, {.key = Key::kUnequal}); }, {0, 0},
       CompareOptions{.approximate = {2, 3, 4, 5}}},
      {"pp_q9_mixed", [](StageProgramBuilder& b) { q9(b, {.table = &kPpBldgMixed}); }, {0, 2},
       CompareOptions{.approximate = {2, 3, 4, 5}}},
      {"pp_q9_points", [](StageProgramBuilder& b) { q9(b, {.table = &kPpBldgPoints}); },
       {0, 2}, CompareOptions{.approximate = {2, 3, 4, 5}}},
  };
  auto const baseline = context.spatial_owned_bytes();
  for (auto const& shape : shapes) {
    auto const& options = shape.comparison;
    auto const& expected = find_case(shape.oracle);
    auto const name = std::string{"faults "} + shape.oracle + " " + mode_name(shape.mode);
    inject_every_spatial_call(
        name, 2,
        [&](std::uint64_t n) {
          stage::StageFaults faults;
          faults.fail_spatial_call = n;
          auto observed = run(ex, t, shape.build, shape.mode, shape.pages, faults);
          return FaultRun{std::move(observed.run), observed.hooks.faults.spatial_calls};
        },
        [&](std::string const& check, Run const& result) {
          compare_case(check, result, expected, options);
        },
        [&] { return static_cast<std::int64_t>(context.spatial_owned_bytes() - baseline); });
  }
  ++g_checks;
  CHECK(context.spatial_owned_bytes() == baseline, "pair fault injection: final baseline");
}

// Retryable CUGEO_GEOMETRY_CUDA_CAPACITY from a cursor advance halves the page: the
// point-pair metric's and the keyed self-pairs' cursor alike. Nothing leaks.
void capacity(Executor& ex, Tables& t, Context const& context) {
  auto const baseline = context.spatial_owned_bytes();
  struct Window final {
    char const* oracle;
    Program build;
    Pages pages;
    CompareOptions comparison;
    std::uint64_t first{};
    std::uint64_t count{};
  };
  auto const q7_default = [](StageProgramBuilder& b) { q7(b, {}); };
  auto const q9_default = [](StageProgramBuilder& b) { q9(b, {}); };
  auto const q9_neq = [](StageProgramBuilder& b) { q9(b, {.key = Key::kUnequal}); };
  std::vector<Window> const windows{
      {"pp_q7", q7_default, {3, 0}, CompareOptions{}, 1, 1},
      {"pp_q7", q7_default, {4, 0}, CompareOptions{}, 3, 2},
      {"pp_q9", q9_default, {0, 3}, CompareOptions{.approximate = {2, 3, 4, 5}}, 1, 1},
      // `<>` asks the cursor for half the page: 4, halved twice.
      {"pp_q9_neq", q9_neq, {0, 8}, CompareOptions{.approximate = {2, 3, 4, 5}}, 1, 2},
  };
  for (auto const& w : windows) {
    stage::StageFaults faults;
    faults.pair_capacity_first = w.first;
    faults.pair_capacity_count = w.count;
    auto const observed = run(ex, t, w.build, Mode::kResident, w.pages, faults);
    auto const label = std::string{w.oracle} + " advance capacity window " +
                       std::to_string(w.first) + "+" + std::to_string(w.count);
    compare_case(label, observed.run, find_case(w.oracle), w.comparison);
    auto const& h = observed.hooks;
    auto const retries = w.pages.metric != 0 ? h.point_pair_metric.capacity_retries
                                             : h.spatial_join_capacity_retries;
    ++g_checks;
    CHECK(retries == w.count, "[%s] %llu retries", label.c_str(),
          static_cast<unsigned long long>(retries));
    CHECK(context.spatial_owned_bytes() == baseline, "[%s] leaked", label.c_str());
  }
}

// A residual's row error under LIMIT n (contracts/limit.md), the
// pp_limit_region_pair_residual_* cases of oracle_pair_cases.py:
// pp_bldg_points' rows 1, 2 and 3 paired on id < id AND ST_Intersects AND
// 1 / (b2.id - 3) < 1, which raises on the pairs of row 3, or (`_wrapped`)
// (b2.id / (b2.id - 3) IS NULL OR b2.id < 3) in int8; `_enough` has exactly
// n pairs that raise nothing, `_few` fewer. At the budget-derived page and
// one pair per page, resident, through the Point equality join.
void limit_residual_errors(Executor& ex, Tables& t) {
  for (std::size_t row = 0; row < kPpBldgPoints3.rows; ++row) {
    ++g_checks;
    CHECK(kPpBldgPoints3.id[row] == static_cast<std::int64_t>(row + 1), "pp_bldg_points row %zu",
          row);
  }
  struct Case final {
    char const* name;
    bool wrapped;
    int n;
  };
  for (auto const& [name, wrapped, n] :
       {Case{"pp_limit_region_pair_residual_enough", false, 1},
        Case{"pp_limit_region_pair_residual_few", false, 2},
        Case{"pp_limit_region_pair_residual_wrapped_enough", true, 1},
        Case{"pp_limit_region_pair_residual_wrapped_few", true, 2}}) {
    Q9 const q{.table = &kPpBldgPoints3,
               .division_at = 3.0,
               .division_wrapped = wrapped,
               .out = Out::kLimitIds,
               .limit = static_cast<std::uint64_t>(n)};
    for (auto const page : {std::uint64_t{0}, std::uint64_t{1}}) {
      auto const observed = run(ex, t, [q](StageProgramBuilder& b) { q9(b, q); },
                                Mode::kResident, {0, page});
      auto const label = std::string{name} + " page " + std::to_string(page);
      compare_or_status(label, observed.run, find_case(name));
      check_q9_strategy(label, q, observed, page);
    }
  }
}

// Joins outside the keyed facts run their default pairs, with the same
// result as the keyed self-pairs where both answer: two region relations, a
// filtered side, a LEFT join and a non-strict key, and an area in a join
// conjunct, which the residual evaluates per pair.
void declines(Executor& ex, Tables& t) {
  struct Decline final {
    char const* label;
    Q9 q;
  };
  for (auto const& [label, q] :
       {Decline{"two region relations", {.other = &kPpBldgNd, .out = Out::kCount}},
        Decline{"a filtered side", {.filter_right = true, .out = Out::kCount}},
        Decline{"LEFT join", {.left_join = true, .out = Out::kCount}},
        Decline{"non-strict key", {.key = Key::kLessEqual, .out = Out::kCount}},
        Decline{"area in a join conjunct", {.area_conjunct = true, .out = Out::kCount}}}) {
    auto const build = [q](StageProgramBuilder& b) { q9(b, q); };
    auto const observed = run(ex, t, build);
    expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, observed.run, label);
    stage::StageFaults faults;
    faults.default_join_strategies = true;
    auto const fallback = run(ex, t, build, Mode::kResident, {}, faults);
    same_result(std::string{label} + " default pairs", fallback.run, observed.run);
    ++g_checks;
    CHECK(observed.hooks.spatial_join_keyed_runs == (q.area_conjunct ? 1u : 0u),
          "[%s] %llu keyed runs", label,
          static_cast<unsigned long long>(observed.hooks.spatial_join_keyed_runs));
  }
}

// pp_srid_filtered's rows from the per-value trips streamed in chunks [1],
// [2] and [3, 4] under a declared Point/Polygon mask: trip 2's NULL-only
// pickup chunk decodes in the region layout, so a SORT by id DESC merges the
// pickups into the region layout. PROJECT id, ST_Distance(pickup, dropoff)
// then ORDER BY id LIMIT 3: ST_Distance runs in row-error mode over the
// pickups' Point-layout conversion, trip 4's mixed-label error belongs to the
// row the LIMIT discards, and the compatible trips 3, 2 and 1, after trip 4
// in the frame, are measured again. The distance of two Points equals the
// stored MakeLine length.
void limited_region_layout_distance(Executor& executor, Context const& context) {
  auto const& trips = kPpTripSrid;
  auto const families = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
  Chunked inputs;
  chunk(inputs, context, trips.input, trips.rows, {0, 1, 2, trips.rows},
        [&](Context const& c, std::size_t first, std::size_t last) {
          TableImport table(c, last - first);
          std::vector<std::optional<std::int64_t>> ids(trips.id + first, trips.id + last);
          table.fixed<std::int64_t>(kTripId, "id", sb::int64(false), ids);
          table.fixed<std::int64_t>(kTripDist, "dist", sb::decimal(15, 5, true),
                                    {trips.dist + first, trips.dist + last});
          for (auto const& [field, name, wkb] :
               {std::tuple{kTripPickup, "pickup", trips.pickup},
                std::tuple{kTripDropoff, "dropoff", trips.dropoff}}) {
            table.geometry(field, name, true,
                           decode_wkb(c, {wkb + first, wkb + last}, CUGEO_GEOMETRY_CUDA_ANY, 0, nullptr,
                                      CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON, nullptr,
                                      CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE),
                           0, std::nullopt, std::nullopt, nullptr, true);
          }
          return table.import(trips.input, trips.domain);
        });
  StageProgramBuilder b;
  auto rows = b.read(trips.input, trips.domain,
                     {{kTripId, "id", sb::int64(false)},
                      {kTripDist, "dist", sb::decimal(15, 5, true)},
                      {kTripPickup, "pickup", input_geometry(families, true)},
                      {kTripDropoff, "dropoff", input_geometry(families, true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  rows = b.sort(rows, {{b.field_in(rows, kTripId), true, false}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const value =
      sb::distance(b, b.field_in(rows, kTripPickup), b.field_in(rows, kTripDropoff));
  rows = b.project(rows, {b.field_in(rows, kTripId), value},
                   {{kOutId, "id", sb::int64(false)},
                    {kOutLine, "length", b.occurrence_type(value)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  rows = b.sort(rows, {{b.field_in(rows, kOutId), false, false}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.limit(rows, 3));
  CompareOptions options;
  options.distances = {1};
  options.scale = 5;
  compare_or_status("pp_srid_filtered, limited region-layout distance",
                    executor.run(b, {{trips.input, inputs.whole}}, &inputs.chunks),
                    find_case("pp_srid_filtered"), options);
}

void per_value_metrics(Executor& executor, Context const& context) {
  for (auto const* trips : {&kPpTripSrid, &kPpTripSridEmpty}) {
    Chunked inputs;
    chunk(inputs, context, trips->input, trips->rows, {0, 1, 1, trips->rows},
          [&](Context const& c, std::size_t first, std::size_t last) {
            return import_trip_rows(c, *trips, first, last, true);
          });
    for (bool distance : {false, true}) {
      auto const name = std::string{"pp_q7_srid"} +
          (trips == &kPpTripSridEmpty ? "_empty" : "") + (distance ? "_distance" : "");
      StageProgramBuilder builder;
      q7(builder, {.table = trips, .distance = distance, .unconstrained = true});
      for (bool streamed : {false, true}) {
        compare_or_status(name, executor.run(builder, {{trips->input, inputs.whole}},
            streamed ? &inputs.chunks : nullptr), find_case(name));
        inputs.chunks.next = 1;
      }
    }
    if (trips == &kPpTripSrid) {
      StageProgramBuilder builder;
      auto rows = trip_read(builder, *trips, true);
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const four = builder.literal(sb::int64(false), true, 4);
      rows = builder.filter(rows, sb::not_(builder, sb::compare(builder, "core:equal", "int64",
          {builder.field_in(rows, kTripId), four})));
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const value = metric(builder, rows, false);
      rows = builder.project(rows, {builder.field_in(rows, kTripId), value},
          {{kOutId, "id", sb::int64(false)}, {kOutLine, "length", builder.occurrence_type(value)}});
      builder.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      builder.result(builder.sort(rows, {{builder.field_in(rows, kOutId), false, false}}));
      CompareOptions options;
      options.distances = {1};
      options.scale = 5;
      for (bool streamed : {false, true}) {
        compare_or_status("pp_srid_filtered", executor.run(builder, {{trips->input, inputs.whole}},
            streamed ? &inputs.chunks : nullptr), find_case("pp_srid_filtered"), options);
        inputs.chunks.next = 1;
      }
    }
  }
  limited_region_layout_distance(executor, context);
  auto* buildings = import_bldg(context, kPpBldgSrid, true);
  StageProgramBuilder builder;
  q9(builder, {.table = &kPpBldgSrid, .out = Out::kCount, .unconstrained = true});
  compare_or_status("pp_q9_srid_count", executor.run(builder, {{kPpBldgSrid.input, buildings}}),
                    find_case("pp_q9_srid_count"));
  // b1.id <= b2.id: the join evaluates ST_Intersects on the pairs (1, 2) and
  // (1, 3) of unequal SRIDs, and the count depends on them, so it raises as
  // the < form does.
  StageProgramBuilder or_equal;
  q9(or_equal, {.table = &kPpBldgSrid, .key = Key::kLessEqual, .out = Out::kCount,
                .unconstrained = true});
  compare_or_status("pp_q9_srid_count <=",
                    executor.run(or_equal, {{kPpBldgSrid.input, buildings}}),
                    find_case("pp_q9_srid_count"));
  cugeo_geometry_cudf_table_release(buildings);
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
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
    for (auto const* table : {&kPpTripBig, &kPpTripNonfinite}) {
      t.others.emplace_back(table->input, import_trip_rows(context, *table, 0, table->rows));
    }
    for (auto const* table : {&kPpBldg, &kPpBldgNd, &kPpBldgBad, &kPpBldgMixed, &kPpBldgPoints,
                              &kPpBldgZero}) {
      t.others.emplace_back(table->input, import_bldg(context, *table));
    }
    t.others.emplace_back(kPpBldg32, import_bldg32(context));
    t.others.emplace_back(kPpTripRaw.input, import_trip_raw(context, kPpTripRaw));
    t.others.emplace_back(kPpBldgPoints3.input, import_bldg(context, kPpBldgPoints3));
    Executor executor{context};
    sections("per_value", [&] { per_value_metrics(executor, context); });
    sections("q7", [&] { q7_cases(executor, t); });
    sections("q7_edges", [&] { q7_edges(executor, t); });
    sections("segments", [&] { segment_sharing(executor, t); });
    sections("generic", [&] { generic_metrics(executor, t); });
    sections("slots", [] { metric_slots(); });
    sections("q9", [&] { q9_cases(executor, t); });
    sections("q9_tables", [&] { q9_tables(executor, t); });
    sections("capacity", [&] { capacity(executor, t, context); });
    sections("limit", [&] { limit_residual_errors(executor, t); });
    sections("declines", [&] { declines(executor, t); });
    sections("fault_injection", [&] { fault_injection(executor, t, context); });
  }
  sections.finish();
  std::printf("Point-pair metrics and the q9 pairs (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
