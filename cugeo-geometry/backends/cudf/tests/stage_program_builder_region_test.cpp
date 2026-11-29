// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the builder tests of SPATIAL_JOIN's region reduction admission and of
// FILTER's region point count admission. Does not own the shared checks
// (stage_program_builder_test_support.hpp) or the join tests.

#include "stage_program_builder_test_support.hpp"

#include "stage_plan/stage_region_point_count_rule.hpp"
#include "stage_plan/stage_region_reduction_rule.hpp"

#include <algorithm>
#include <array>
#include <string_view>
#include <utility>
#include <variant>

namespace cugeo::geometry::cudf::test::stage_builder_test {

// SPATIAL_JOIN -> AGGREGATE over trip x zone, the join carrying its
// AGGREGATE as a REDUCE term unless `no_term`.
struct ReductionShape final {
  bool native_geometry{};
  std::int32_t srid{};
  bool unknown_crs{};
  std::uint64_t join_kind{CUGEO_GEOMETRY_CUDF_JOIN_INNER};
  std::uint64_t output_kind{CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS};
  char const* predicate{"spatial:within"};
  bool region_first{};      // SQL operand 0 is the zone boundary
  bool zones_left{};        // the join's left input is zone
  bool dwithin{};
  bool residual{};          // ON ... AND z.zone_id = 1
  bool keyless{};           // no GROUP BY
  bool count_star_only{};   // COUNT(*) is the only aggregate
  bool both_keys{};         // GROUP BY z.zone_id, t.id
  bool region_argument{};   // SUM(z.zone_id)
  bool min{};               // MIN(t.id)
  bool undeclared{};        // both operands declared Point | Polygon
  bool ordered_average{};   // AVG(t.id::float8) under the ORDERED contract
  bool no_term{};           // no REDUCE term on the join
};

void build_reduction(sb::StageProgramBuilder& b, ReductionShape const& s) {
  auto trip_fields = sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb});
  auto zone_fields = sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb});
  if (s.native_geometry) {
    trip_fields[1].type = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true);
    zone_fields[1].type = sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON, true);
    for (auto* type : {&trip_fields[1].type, &zone_fields[1].type}) {
      type->srid = s.srid;
      type->unknown_crs = s.unknown_crs;
    }
  }
  auto const trips = b.read(sb::kTrip, sb::kTripRows, trip_fields);
  auto const zones = b.read(sb::kZone, sb::kZoneRows, zone_fields);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const mixed = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON;
  auto const point = s.native_geometry ? b.field_in(trips, sb::trip::kPickupWkb) :
      sb::geom_from_wkb(b, b.field_in(trips, sb::trip::kPickupWkb), s.undeclared ? mixed : sb::kPointFamily);
  auto const region = s.native_geometry ? b.field_in(zones, sb::zone::kBoundaryWkb) :
      sb::geom_from_wkb(b, b.field_in(zones, sb::zone::kBoundaryWkb), s.undeclared ? mixed : sb::kRegionFamilies);
  auto const first = s.region_first ? region : point;
  auto const second = s.region_first ? point : region;
  auto condition = s.dwithin ? sb::dwithin(b, first, second,
                                           b.literal(sb::float64(false), true,
                                                     sb::float_bits(0.5)))
                             : sb::spatial_predicate(b, s.predicate, first, second);
  if (s.residual) {
    condition = sb::and_(b, condition,
                         sb::compare(b, "core:equal", "int64",
                                     {b.field_in(zones, sb::zone::kZoneId),
                                      b.literal(sb::int64(false), true, 1)}));
  }
  auto const joined = s.zones_left ? b.join(zones, trips, condition, s.join_kind)
                                   : b.join(trips, zones, condition, s.join_kind);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, s.output_kind);
  std::vector<std::uint64_t> keys;
  std::vector<sb::FieldSpec> outputs;
  if (!s.keyless) {
    keys.push_back(b.field_in(joined, sb::zone::kZoneId));
    outputs.push_back({900, "zone_id", sb::int64(s.join_kind != CUGEO_GEOMETRY_CUDF_JOIN_INNER &&
                                                 !s.zones_left)});
    if (s.both_keys) {
      keys.push_back(b.field_in(joined, sb::trip::kId));
      outputs.push_back({902, "trip_id", sb::int64(s.join_kind != CUGEO_GEOMETRY_CUDF_JOIN_INNER)});
    }
  }
  std::vector<sb::AggSpec> aggregates{{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}};
  outputs.push_back({901, "n", sb::int64(false)});
  if (!s.count_star_only) {
    auto const argument = s.region_argument ? b.field_in(joined, sb::zone::kZoneId)
                                            : b.field_in(joined, sb::trip::kId);
    auto const total = s.min ? sb::int64(true) : sb::decimal(38, 0, true);
    aggregates.push_back({s.min ? sb::AggKind::MIN : sb::AggKind::SUM, argument, total});
    outputs.push_back({903, "total", total});
    aggregates.push_back({sb::AggKind::COUNT_VALID, argument, sb::int64(false)});
    outputs.push_back({904, "valid", sb::int64(false)});
  }
  if (s.ordered_average) {
    aggregates.push_back({sb::AggKind::AVG_ORDERED,
                          sb::to_float64(b, b.field_in(joined, sb::trip::kId)),
                          sb::float64(true)});
    outputs.push_back({905, "ordered_average", sb::float64(true)});
  }
  auto const aggregated = b.aggregate(joined, keys, aggregates, outputs);
  if (!s.no_term) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, joined, aggregated);
  b.result(aggregated);
}

// SPATIAL_JOIN's region reduction: admitted by its REDUCE term and the join's
// and AGGREGATE's facts (stage_region_reduction_rule.hpp), in every
// orientation; each fact outside it declines to DEFAULT with its reason; and
// what no strategy changes stays a refusal.
void region_reduction_strategies() {
  struct Admitted final {
    ReductionShape shape;
    std::uint8_t point_operand;
  };
  std::vector<Admitted> admitted;
  for (bool zones_left : {false, true}) {
    for (int form = 0; form < 6; ++form) {
      ReductionShape s;
      s.zones_left = zones_left;
      s.region_first = form % 2 == 1;
      s.predicate = form < 2   ? (s.region_first ? "spatial:contains" : "spatial:within")
                    : form < 4 ? "spatial:intersects"
                               : (s.region_first ? "spatial:covers" : "spatial:covered_by");
      admitted.push_back({s, static_cast<std::uint8_t>(s.region_first ? 1 : 0)});
    }
    ReductionShape dwithin;
    dwithin.zones_left = zones_left;
    dwithin.dwithin = true;
    admitted.push_back({dwithin, 0});
  }
  ReductionShape left;
  left.zones_left = true;
  left.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
  admitted.push_back({left, 0});
  ReductionShape keyless;
  keyless.keyless = true;
  keyless.output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR;
  admitted.push_back({keyless, 0});
  ReductionShape left_keyless_star = left;
  left_keyless_star.keyless = true;
  left_keyless_star.count_star_only = true;
  left_keyless_star.output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR;
  admitted.push_back({left_keyless_star, 0});
  // INNER keyless COUNT(*): the region side is the operand declared
  // region-family, in either join input order and operand order.
  for (bool zones_left : {false, true}) {
    for (bool region_first : {false, true}) {
      ReductionShape count_star;
      count_star.keyless = true;
      count_star.count_star_only = true;
      count_star.output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR;
      count_star.zones_left = zones_left;
      count_star.region_first = region_first;
      count_star.predicate = region_first ? "spatial:contains" : "spatial:within";
      admitted.push_back({count_star, static_cast<std::uint8_t>(region_first ? 1 : 0)});
      for (auto const& [srid, unknown] : std::array<std::pair<std::int32_t, bool>, 4>{
               {{0, false}, {0, true}, {4326, false}, {999999, false}}}) {
        auto native = count_star;
        native.native_geometry = true;
        native.srid = srid;
        native.unknown_crs = unknown;
        admitted.push_back({native, static_cast<std::uint8_t>(region_first ? 1 : 0)});
      }
    }
  }
  // The join is stage 2 (after the two Reads), its AGGREGATE stage 3.
  constexpr std::size_t kJoin = 2;
  for (auto const& [s, point_operand] : admitted) {
    sb::StageProgramBuilder b;
    build_reduction(b, s);
    auto const plan = accept("region reduction admitted", b.finish());
    if (!plan) continue;
    CHECK(plan->stages()[kJoin].implementation == CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN);
    CHECK(plan->strategy(kJoin).strategy == st::Strategy::kRegionReduction);
    CHECK(plan->strategy(kJoin + 1).strategy == st::Strategy::kDefault);
    auto const facts = st::region_reduction_facts(*plan, kJoin);
    auto const* admitted_facts = std::get_if<st::RegionReductionFacts>(&facts);
    CHECK(admitted_facts != nullptr);
    if (admitted_facts == nullptr) continue;
    auto const& shape = plan->spatial_join(kJoin);
    CHECK(admitted_facts->point_left == !s.zones_left);
    CHECK(admitted_facts->point_operand == shape.operands[point_operand]);
    CHECK(admitted_facts->region_operand == shape.operands[1 - point_operand]);
    CHECK(admitted_facts->aggregate_stage == kJoin + 1);
    CHECK(admitted_facts->aggregate == plan->stages()[kJoin + 1].first_relation);
    CHECK((admitted_facts->radius != st::kNone) == s.dwithin);
    CHECK(admitted_facts->aggregates.size() == (s.count_star_only ? 1u : 3u));
  }
  struct Declined final {
    char const* name;
    ReductionShape shape;
    char const* reason;
  };
  auto shape = [](auto&& edit) {
    ReductionShape s;
    edit(s);
    return s;
  };
  Declined const declined[] = {
      {"no REDUCE term", shape([](ReductionShape& s) { s.no_term = true; }), "no REDUCE term"},
      {"residual", shape([](ReductionShape& s) { s.residual = true; }),
       "a residual conjunct in the ON condition"},
      {"LEFT preserving trips", shape([](ReductionShape& s) { s.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT; }),
       "a LEFT join preserving the Point input"},
      {"MIN", shape([](ReductionShape& s) { s.min = true; }),
       "an aggregate outside COUNT(*), COUNT(x), and SUM and AVG of exact values"},
      {"keys of both inputs", shape([](ReductionShape& s) { s.both_keys = true; }),
       "the group keys read the Point input"},
      {"region argument", shape([](ReductionShape& s) { s.region_argument = true; }),
       "an aggregate argument reads the region input"},
      {"Contains with the Point first",
       shape([](ReductionShape& s) { s.predicate = "spatial:contains"; }),
       "the predicate has no Point-first reduction"},
      // INNER keyless COUNT(*) over operands whose declared families do not
      // tell Point from region.
      {"keyless COUNT(*) undeclared families", shape([](ReductionShape& s) {
         s.keyless = true;
         s.count_star_only = true;
         s.output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR;
         s.undeclared = true;
       }),
       "no key, argument or declared family decides the region input"},
  };
  for (auto const& decline : declined) {
    sb::StageProgramBuilder b;
    build_reduction(b, decline.shape);
    auto const plan = accept(decline.name, b.finish());
    if (!plan) continue;
    auto const& chosen = plan->strategy(kJoin);
    CHECK(chosen.strategy == st::Strategy::kDefault);
    // Every SPATIAL_JOIN row before DEFAULT declined: the keyed self-pairs
    // and Point equality rows, then the region reduction for its reason.
    CHECK(chosen.declined.size() == 3 &&
          chosen.declined[0].strategy == st::Strategy::kKeyedSelfPairs &&
          chosen.declined[1].strategy == st::Strategy::kPointEquality &&
          chosen.declined[2].strategy == st::Strategy::kRegionReduction &&
          std::string_view{chosen.declined[2].reason} == decline.reason);
  }
  struct Refusal final {
    char const* name;
    ReductionShape shape;
    char const* reason;
  };
  Refusal const refusals[] = {
      {"FULL", shape([](ReductionShape& s) {
         s.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_FULL;
         s.zones_left = true;
       }),
       "only INNER, LEFT, SEMI and ANTI spatial joins are executable"},
      {"ordered Float8 AVG", shape([](ReductionShape& s) { s.ordered_average = true; }),
       "ordered Float8 AVG needs a defined input order"},
  };
  for (auto const& refusal : refusals) {
    sb::StageProgramBuilder b;
    build_reduction(b, refusal.shape);
    reject(refusal.name, b.finish(), std::nullopt, refusal.reason);
  }
}

// READ trip -> FILTER predicate(pickup, Q3 polygon literal) [-> PROJECT] ->
// keyless AGGREGATE COUNT(*), the FILTER carrying the AGGREGATE as a REDUCE
// term unless `no_term`.
struct PointCountShape final {
  char const* predicate{"spatial:intersects"};
  bool constant_first{};    // SQL operand 0 is the polygon
  bool no_term{};
  bool residual{};          // AND 0 < t.id
  bool dwithin{};           // ST_DWithin(pickup, polygon, 0.5)
  bool per_row_region{};    // the second operand is the per-row dropoff
  bool region_points{};     // the pickup decoded as region families
  bool keyed{};             // GROUP BY t.id
  bool count_id{};          // and COUNT(t.id), declared NOT NULL
  bool count_passengers{};  // and COUNT(t.passengers), nullable
  bool project{};           // a PROJECT between the FILTER and the AGGREGATE
};

void build_point_count(sb::StageProgramBuilder& b, PointCountShape const& s) {
  auto const trips =
      b.read(sb::kTrip, sb::kTripRows,
             sb::trip_fields({sb::trip::kId, sb::trip::kPassengers, sb::trip::kPickupWkb,
                              sb::trip::kDropoffWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const points = sb::geom_from_wkb(b, b.field_in(trips, sb::trip::kPickupWkb),
                                        s.region_points ? sb::kRegionFamilies : sb::kPointFamily);
  auto const region =
      s.per_row_region
          ? sb::geom_from_wkb(b, b.field_in(trips, sb::trip::kDropoffWkb), sb::kPointFamily)
          : b.literal_geometry("POLYGON ((3 3, 7 3, 7 7, 3 7, 3 3))");
  auto const first = s.constant_first ? region : points;
  auto const second = s.constant_first ? points : region;
  auto condition =
      s.dwithin ? sb::dwithin(b, first, second,
                              b.literal(sb::float64(false), true, sb::float_bits(0.5)))
                : sb::spatial_predicate(b, s.predicate, first, second);
  if (s.residual) {
    condition = sb::and_(b, condition,
                         sb::compare(b, "core:less_than", "int64",
                                     {b.literal(sb::int64(false), true, 0),
                                      b.field_in(trips, sb::trip::kId)}));
  }
  auto const filter = b.filter(trips, condition);
  auto input = filter;
  if (s.project) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    input = b.project(filter, {b.field_in(filter, sb::trip::kId)}, {sb::trip_field(sb::trip::kId)});
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, s.keyed ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS
                                                            : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  std::vector<std::uint64_t> keys;
  std::vector<sb::FieldSpec> outputs;
  if (s.keyed) {
    keys.push_back(b.field_in(input, sb::trip::kId));
    outputs.push_back({900, "id", sb::int64(false)});
  }
  std::vector<sb::AggSpec> aggregates{{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}};
  outputs.push_back({901, "n", sb::int64(false)});
  if (s.count_id) {
    aggregates.push_back(
        {sb::AggKind::COUNT_VALID, b.field_in(input, sb::trip::kId), sb::int64(false)});
    outputs.push_back({902, "ids", sb::int64(false)});
  }
  if (s.count_passengers) {
    aggregates.push_back(
        {sb::AggKind::COUNT_VALID, b.field_in(input, sb::trip::kPassengers), sb::int64(false)});
    outputs.push_back({903, "passengers", sb::int64(false)});
  }
  auto const aggregated = b.aggregate(input, keys, aggregates, outputs);
  if (!s.no_term) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, filter, aggregated);
  b.result(aggregated);
}

// FILTER's region point count: admitted by its REDUCE term and the
// condition's and AGGREGATE's facts (stage_region_point_count_rule.hpp), for
// every topology predicate in both operand orders; each fact outside it
// declines to DEFAULT with its reason.
void region_point_count_strategies() {
  std::vector<PointCountShape> admitted;
  for (auto const* predicate : {"spatial:intersects", "spatial:contains", "spatial:within",
                                "spatial:covers", "spatial:covered_by", "spatial:touches"}) {
    for (bool const constant_first : {false, true}) {
      PointCountShape s;
      s.predicate = predicate;
      s.constant_first = constant_first;
      admitted.push_back(s);
    }
  }
  PointCountShape count_id;
  count_id.count_id = true;
  admitted.push_back(count_id);
  // The FILTER is stage 1 (after the Read), its AGGREGATE stage 2.
  constexpr std::size_t kFilter = 1;
  for (auto const& s : admitted) {
    sb::StageProgramBuilder b;
    build_point_count(b, s);
    auto const plan = accept("region point count admitted", b.finish());
    if (!plan) continue;
    CHECK(plan->strategy(kFilter).strategy == st::Strategy::kRegionPointCount);
    CHECK(plan->strategy(kFilter + 1).strategy == st::Strategy::kDefault);
    auto const facts = st::region_point_count_facts(*plan, kFilter);
    auto const* admitted_facts = std::get_if<st::RegionPointCountFacts>(&facts);
    CHECK(admitted_facts != nullptr);
    if (admitted_facts == nullptr) continue;
    auto const& condition =
        plan->expressions()[plan->relations()[plan->stages()[kFilter].first_relation].condition];
    auto const operands = plan->call_arguments(condition);
    CHECK(admitted_facts->constant_left == s.constant_first);
    CHECK(admitted_facts->points == operands[s.constant_first ? 1 : 0]);
    CHECK(admitted_facts->constant == operands[s.constant_first ? 0 : 1]);
    CHECK(admitted_facts->predicate == condition.call);
    CHECK(admitted_facts->aggregate_stage == kFilter + 1);
    CHECK(admitted_facts->aggregate == plan->stages()[kFilter + 1].first_relation);
  }
  struct Declined final {
    char const* name;
    PointCountShape shape;
    char const* reason;
  };
  auto shape = [](auto&& edit) {
    PointCountShape s;
    edit(s);
    return s;
  };
  Declined const declined[] = {
      {"no REDUCE term", shape([](PointCountShape& s) { s.no_term = true; }), "no REDUCE term"},
      {"residual conjunct", shape([](PointCountShape& s) { s.residual = true; }),
       "the condition is not one topology predicate"},
      {"DWithin", shape([](PointCountShape& s) { s.dwithin = true; }),
       "the condition is not one topology predicate"},
      {"two per-row operands", shape([](PointCountShape& s) { s.per_row_region = true; }),
       "the predicate is not between a per-row and a constant operand"},
      {"per-row regions", shape([](PointCountShape& s) { s.region_points = true; }),
       "the per-row operand is declared without Points"},
      {"group keys", shape([](PointCountShape& s) { s.keyed = true; }), "group keys"},
      {"COUNT of a nullable field", shape([](PointCountShape& s) { s.count_passengers = true; }),
       "an aggregate other than COUNT(*) and COUNT of a NOT NULL field"},
      {"PROJECT", shape([](PointCountShape& s) { s.project = true; }),
       "a PROJECT between the FILTER and its AGGREGATE"},
  };
  for (auto const& decline : declined) {
    sb::StageProgramBuilder b;
    build_point_count(b, decline.shape);
    auto const plan = accept(decline.name, b.finish());
    if (!plan) continue;
    auto const& chosen = plan->strategy(kFilter);
    CHECK(chosen.strategy == st::Strategy::kDefault);
    auto const row = std::find_if(chosen.declined.begin(), chosen.declined.end(), [](auto const& d) {
      return d.strategy == st::Strategy::kRegionPointCount;
    });
    CHECK(row != chosen.declined.end() && std::string_view{row->reason} == decline.reason);
  }
}

}
