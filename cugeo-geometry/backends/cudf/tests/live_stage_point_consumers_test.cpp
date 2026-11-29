// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#include "live_stage_sections.hpp"
#include "live_stage_join_support.hpp"
#include "live_stage_knn_support.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "status_classes.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kPointConsumerOut = 5200;  // output fields 5200...
constexpr std::uint32_t kHullVendor = 5220;
constexpr std::uint32_t kHullCollected = 5221;
constexpr std::uint32_t kHullRows = 5222;
constexpr std::uint32_t kOtherId = 5230;
constexpr std::uint32_t kOtherDropoff = 5231;
constexpr std::uint32_t kThirdId = 5240;
constexpr std::uint32_t kThirdPickup = 5241;
// The keyed self-join's sides: each the trips' id and pickup.
constexpr std::uint32_t kPairAId = 5250;
constexpr std::uint32_t kPairAPickup = 5251;
constexpr std::uint32_t kPairBId = 5252;
constexpr std::uint32_t kPairBPickup = 5253;
// The SPATIAL_JOIN page bound of point_join_pages: several pages per join.
constexpr std::uint64_t kJoinPagePairs = 8;
constexpr char const* kDropoffs = "trip_b";
constexpr char const* kDropoffRows = "trip_b_rows";
constexpr std::uint32_t kDeclaredFamilies =
    CUGEO_GEOMETRY_CUDA_FAMILY_POINT | CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;

enum class Pickups : std::uint8_t { kPoint, kDeclared };

// One run's input: the pickups' decode, resident or streamed, read directly
// or after a SORT by id.
struct Form final {
  Pickups pickups;
  bool streamed;
  bool sorted;
  char const* label;
};

constexpr Form kBaseline{Pickups::kPoint, false, false, "Point layout, resident"};
constexpr Form kRunForms[] = {
    kBaseline,
    {Pickups::kPoint, true, false, "Point layout, streamed"},
    {Pickups::kDeclared, true, false, "declared mask, NULL-only chunks"},
    {Pickups::kPoint, true, true, "Point layout, streamed, sorted"},
    {Pickups::kDeclared, true, true, "declared mask, sorted into the region layout"},
};

// The declared mask streamed directly: its NULL-only chunks are region-layout
// operands with the declared (mixed) families.
bool null_chunks(Form const& f) { return f.pickups == Pickups::kDeclared && !f.sorted; }
// The declared mask streamed through the SORT: a region-layout operand whose
// families are the Point family alone.
bool region_points(Form const& f) { return f.pickups == Pickups::kDeclared && f.sorted; }

// The inputs besides trip a consumer's program reads.
enum Extra : std::uint8_t {
  kTripOnly = 0,
  kZoneInput = 1,
  kDropoffInput = 2,
  kGeneralInput = 4,
};

// How a consumer chooses its path: no general path (it converts its evaluated
// rows or refuses), the generic stage composition over the families the
// program declares (kGeneric; kJoinChain: chained SPATIAL_JOINs, a
// region-layout Point operand taking the join's region-pair strategy with no
// conversion), a fused stage's fast path or generic frames, the Point x Point
// join's grid or region-pair strategy, the join's indexed residual, or per
// call the Point kernels or the general evaluator (ST_Distance, a topology
// predicate of two per-row operands), or the Point equality join.
enum class Path : std::uint8_t {
  kNoGeneral,
  kGeneric,
  kJoinChain,
  kFused,
  kRegionReduction,
  kRegionPointCount,
  kPointJoin,
  kResidual,
  kDistance,
  kPairPredicate,
  kPointEquality,
  kPointMetricScan
};

bool no_general(Path path) { return path == Path::kNoGeneral; }

using Build = std::function<void(StageProgramBuilder&, bool)>;

struct PointConsumer final {
  char const* name;
  char const* oracle;
  bool ordered;
  std::uint8_t extra;
  Path path;
  Build build;  // (builder, sorted)
  // The oracle case of the sorted forms when it differs (their order, or a
  // selection), else null; they then compare with the sorted Point-layout run.
  char const* sorted_oracle{};
  // The oracle case over import_polygon_pickups, for a consumer with a
  // general path; null otherwise.
  char const* polygon_oracle{};
  // The trips may stream into the consumer; false where its strategy reads
  // two resident sides (the Point equality join), which runs the resident
  // and sorted forms.
  bool streams{true};
  // Oracle columns that hold a distance (CompareOptions::distances), and
  // the AVGs of distances among them.
  std::vector<std::size_t> distances{};
  std::vector<std::size_t> averages{};
  // Raw aligned pair metrics use contracts/point-pair-metric.md.
  std::vector<std::size_t> metrics{};
};

// S of the distance band of the consumers' distances: the trips' pickups and
// dropoffs, the zone and zone_g targets, and the constant operands, whose
// largest coordinate is 5 (POINT (5 5); the square's is 4).
double consumer_scale() {
  static double const scale = std::max(
      5.0, coordinate_scale({slice(oracle::kTripPickupWkb, 0, oracle::kTripRows),
                             slice(oracle::kTripDropoffWkb, 0, oracle::kTripRows),
                             slice(oracle::kZoneBoundaryWkb, 0, oracle::kZoneRows),
                             slice(oracle::kZoneKnnGeneralBoundaryWkb, 0,
                                   oracle::kZoneKnnGeneralRows)}));
  return scale;
}

CompareOptions options_of(PointConsumer const& c) {
  static bool const controlled = (check_float_compare(), true);
  static_cast<void>(controlled);
  CompareOptions options;
  options.distances = c.distances;
  options.approximate = c.averages;
  options.metrics = c.metrics;
  if (!c.distances.empty()) options.scale = consumer_scale();
  return options;
}

struct Inputs final {
  std::array<cugeo_geometry_cudf_table*, 2> trips{};
  std::array<Chunks, 2> chunks{};
  cugeo_geometry_cudf_table* zone{};
  cugeo_geometry_cudf_table* dropoffs{};
  cugeo_geometry_cudf_table* general{};
  cugeo_geometry_cudf_table* general_empty{};  // zone_g's 0-row descriptor table
  Chunks general_parts;          // zone_g in partitions [0,2) [2,5)
};

using Setup = std::function<void(stage::StageRuntimeTestHooks&)>;

Observed run(Executor& ex, Inputs& in, PointConsumer const& c, Form const& f,
             Setup const& setup = {}, bool target_parts = false,
             cugeo_geometry_cudf_table* trips = nullptr) {
  stage::StageRuntimeTestHooks hooks;
  if (setup) setup(hooks);
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  c.build(b, f.sorted);
  auto const p = static_cast<std::size_t>(f.pickups);
  std::vector<Input> inputs{{sb::kTrip, trips != nullptr ? trips : in.trips[p]}};
  if ((c.extra & kZoneInput) != 0) inputs.push_back({sb::kZone, in.zone});
  if ((c.extra & kDropoffInput) != 0) inputs.push_back({kDropoffs, in.dropoffs});
  if ((c.extra & kGeneralInput) != 0) {
    inputs.push_back({kGeneral, target_parts ? in.general_empty : in.general});
  }
  auto* const parts = target_parts ? &in.general_parts : nullptr;
  auto result = ex.run(b, inputs, f.streamed ? &in.chunks[p] : nullptr, parts);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(result), hooks};
}


// READ trip `fields` [-> SORT by id DESC]. The trips arrive by ascending id,
// so the SORT's rows reverse the geometry's: frame row i holds geometry row
// 47 - i.
std::uint64_t trip_rows(StageProgramBuilder& b, std::vector<sb::FieldSpec> fields, bool sorted) {
  auto const trips = b.read(sb::kTrip, sb::kTripRows, std::move(fields));
  if (!sorted) return trips;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  return b.sort(trips, {{b.field_in(trips, trip::kId), true, false}});
}

// trip -> PROJECT (id, ST_Distance(pickup, dropoff),
// ST_Length(ST_MakeLine(pickup, dropoff))) -> RESULT.
void metric_program(StageProgramBuilder& b, bool sorted) {
  auto const trips =
      trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}), sorted);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const distance = sb::distance(b, pickup_of(b, trips), dropoff_of(b, trips));
  auto const line =
      b.call("spatial:make_line", "point_point", {pickup_of(b, trips), dropoff_of(b, trips)},
             sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, true));
  auto const length = b.call("spatial:length", "geometry", {line}, sb::float64(true));
  b.result(b.project(trips, {b.field_in(trips, trip::kId), distance, length},
                     {{kPointConsumerOut, "id", sb::int64(false)},
                      {kPointConsumerOut + 1, "distance", b.occurrence_type(distance)},
                      {kPointConsumerOut + 2, "length", b.occurrence_type(length)}}));
}

// trip -> AGGREGATE by vendor (CollectGeometry(pickup), COUNT(*)) -> PROJECT
// (vendor, ST_Area(ST_ConvexHull(collected))) -> TOP_K keeping every group ->
// RESULT, the AGGREGATE under its hull-members strategy (a VALUE term).
void hull_program(StageProgramBuilder& b, bool sorted, std::uint32_t families) {
  auto const trips =
      trip_rows(b, sb::trip_fields({trip::kId, trip::kVendor, trip::kPickupWkb}), sorted);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const members = sb::geom_from_wkb(b, b.field_in(trips, trip::kPickupWkb), families);
  auto collected = b.occurrence_type(members);
  collected.nullable = true;
  auto const grouped =
      b.aggregate(trips, {b.field_in(trips, trip::kVendor)},
                  {{sb::AggKind::COLLECT, members, collected},
                   {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                  {{kHullVendor, "vendor", sb::text(true)},
                   {kHullCollected, "collected", collected},
                   {kHullRows, "rows", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::uint64_t hull{};
  auto const project =
      b.project(grouped,
                {b.field_in(grouped, kHullVendor),
                 sb::hull_area(b, b.field_in(grouped, kHullCollected), &hull)},
                {{kPointConsumerOut, "vendor", sb::text(true)},
                 {kPointConsumerOut + 1, "area", sb::float64(true)}});
  b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, grouped, hull);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  b.result(b.top_k(project, {{b.field_in(project, kPointConsumerOut), false, false}}, 1000));
}

// trip -> FILTER ST_DWithin(pickup, POINT (5 5), 3) -> PROJECT (id,
// ST_Distance(pickup, POINT (5 5))) -> TOP_K 5 by distance -> RESULT, the
// distance handed over by a VALUE term.
void metric_top_k_program(StageProgramBuilder& b, bool sorted) {
  auto const trips = trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb}), sorted);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const within =
      sb::dwithin(b, pickup_of(b, trips), b.literal_geometry("POINT (5 5)"), radius(b, 3.0));
  auto const filter = b.filter(trips, within);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const distance = sb::distance(b, pickup_of(b, filter), b.literal_geometry("POINT (5 5)"));
  b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, within, distance);
  auto const project = b.project(filter, {b.field_in(filter, trip::kId), distance},
                                 {{kPointConsumerOut, "id", sb::int64(false)},
                                  {kPointConsumerOut + 1, "distance", sb::float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  b.result(b.top_k(project, {{b.field_in(project, kPointConsumerOut + 1), false, false}}, 5));
}

// The sorted region count's trips: 1003, 1014 and the upper half
// 1024...1047, so that the counted rows are not the geometry's first rows.
std::vector<std::int64_t> counted_ids() {
  std::vector<std::int64_t> ids{1003, 1014};
  for (std::int64_t id = 1024; id < 1048; ++id) ids.push_back(id);
  return ids;
}

// trip [-> SORT by id DESC -> FILTER id IN counted_ids()] -> FILTER
// ST_Intersects(pickup, Q3 polygon) under its AGGREGATE's REDUCE term (the
// region point count) -> COUNT(*) -> RESULT. A count reads a whole frame's
// rows in any order; the selection makes it read which rows.
void region_count_program(StageProgramBuilder& b, bool sorted) {
  auto trips = trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb}), sorted);
  if (sorted) trips = id_filter(b, trips, trip::kId, counted_ids());
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter = b.filter(trips, sb::spatial_predicate(b, "spatial:intersects",
                                                            pickup_of(b, trips),
                                                            b.literal_geometry(kQ3Literal)));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  auto const aggregated =
      b.aggregate(filter, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                  {{kPointConsumerOut, "count", sb::int64(false)}});
  b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, filter, aggregated);
  b.result(aggregated);
}

// trip JOIN zone ON ST_Intersects(pickup, boundary) under its AGGREGATE's
// REDUCE term (the region reduction) -> GROUPS by zone_id (COUNT(*),
// SUM(passengers)) -> RESULT.
void grouped_region_program(StageProgramBuilder& b, bool sorted) {
  auto const trips = trip_rows(
      b, sb::trip_fields({trip::kId, trip::kPassengers, trip::kPickupWkb}), sorted);
  auto const zones = all_zones(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const on = sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, trips),
                                        boundary_of(b, zones));
  auto const joined = b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const aggregated =
      b.aggregate(joined, {b.field_in(joined, zone::kZoneId)},
                  {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                   {sb::AggKind::SUM, b.field_in(joined, trip::kPassengers), sb::int64(true)}},
                  {{kPointConsumerOut, "zone_id", sb::int64(false)},
                   {kPointConsumerOut + 1, "n", sb::int64(false)},
                   {kPointConsumerOut + 2, "passengers", sb::int64(true)}});
  b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, joined, aggregated);
  b.result(aggregated);
}

// trip a JOIN trip_b b ON ST_DWithin(a.pickup, b.dropoff, 0.75) -> PROJECT
// (a.id, b.id) -> RESULT.
void point_join_program(StageProgramBuilder& b, bool sorted) {
  auto const a = trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb}), sorted);
  auto const other = b.read(kDropoffs, kDropoffRows,
                            {{kOtherId, "id", sb::int64(false)},
                             {kOtherDropoff, "dropoff_wkb", sb::binary(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const dropoff = sb::geom_from_wkb(b, b.field_in(other, kOtherDropoff), sb::kPointFamily);
  auto const joined = b.join(a, other, sb::dwithin(b, pickup_of(b, a), dropoff, radius(b, 0.75)),
                             CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(joined, {b.field_in(joined, trip::kId), b.field_in(joined, kOtherId)},
                     {{kPointConsumerOut, "a_id", sb::int64(false)},
                      {kPointConsumerOut + 1, "b_id", sb::int64(false)}}));
}

// trip JOIN zone ON ST_Within(dropoff, boundary) AND ST_Intersects(pickup,
// boundary) -> PROJECT (id, zone_id) -> RESULT: the dropoff drives the join
// and the index serves the pickup's conjunct.
void residual_program(StageProgramBuilder& b, bool sorted) {
  auto const trips = trip_rows(
      b, sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}), sorted);
  auto const zones = all_zones(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const on = sb::and_(
      b, sb::spatial_predicate(b, "spatial:within", dropoff_of(b, trips), boundary_of(b, zones)),
      sb::spatial_predicate(b, "spatial:intersects", pickup_of(b, trips),
                            boundary_of(b, zones)));
  b.result(project_pairs(b, b.join(trips, zones, on, CUGEO_GEOMETRY_CUDF_JOIN_INNER)));
}

// trip x zone_g -> KNN_JOIN under its group bound -> AGGREGATE (k 5, AVG
// distance by trip id) -> TOP_K (LIMIT 7 DESC) -> RESULT.
void knn_program(StageProgramBuilder& b, bool sorted) {
  auto fields = sb::trip_fields({trip::kId, trip::kVendor, trip::kPassengers, trip::kTip});
  fields.push_back(sb::trip_field(trip::kPickupWkb));
  auto const query = trip_rows(b, std::move(fields), sorted);
  auto const target = targets(b, kGeneral, true);
  sb::KnnTopKSpec spec;
  spec.k = 5;
  spec.limit = 7;
  spec.query_field = trip::kPickupWkb;
  spec.target_field = kTargetWkb;
  spec.keys = {trip::kId};
  spec.average_descending = true;
  b.result(sb::knn_top_k_program(b, query, target, spec));
}

// trip [-> SORT by id DESC] -> PROJECT (id, ST_Distance(pickup, dropoff),
// ST_Distance(pickup, POINT (5 5))) -> RESULT, in the generic evaluator.
void distance_program(StageProgramBuilder& b, bool sorted) {
  auto const trips =
      trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}), sorted);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pairwise = sb::distance(b, pickup_of(b, trips), dropoff_of(b, trips));
  auto const to_point =
      sb::distance(b, pickup_of(b, trips), b.literal_geometry("POINT (5 5)"));
  b.result(b.project(trips, {b.field_in(trips, trip::kId), pairwise, to_point},
                     {{kPointConsumerOut, "id", sb::int64(false)},
                      {kPointConsumerOut + 1, "distance", b.occurrence_type(pairwise)},
                      {kPointConsumerOut + 2, "to_point", b.occurrence_type(to_point)}}));
}

// trip [-> SORT by id DESC] -> PROJECT (id, ST_Distance(pickup, a constant
// Polygon)) -> RESULT: a Point operand beside a region-family constant, which
// no Point path takes.
void distance_to_polygon_program(StageProgramBuilder& b, bool sorted) {
  auto const trips = trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb}), sorted);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const to_polygon = sb::distance(b, pickup_of(b, trips),
                                       b.literal_geometry("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))"));
  b.result(b.project(trips, {b.field_in(trips, trip::kId), to_polygon},
                     {{kPointConsumerOut, "id", sb::int64(false)},
                      {kPointConsumerOut + 1, "to_polygon", b.occurrence_type(to_polygon)}}));
}

// trip [-> SORT by id DESC] JOIN zone ON ST_Within(dropoff, boundary) ->
// PROJECT (id, zone_id, ST_Intersects(pickup, boundary)) -> RESULT, the
// boundary the left operand where `region_first`: the predicate reads two
// per-row operands of the join's pairs.
void pair_predicate_program(StageProgramBuilder& b, bool sorted, bool region_first) {
  auto const trips =
      trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}), sorted);
  auto const zones = all_zones(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const joined =
      b.join(trips, zones,
             sb::spatial_predicate(b, "spatial:within", dropoff_of(b, trips), boundary_of(b, zones)),
             CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup = pickup_of(b, joined);
  auto const boundary = boundary_of(b, joined);
  auto const intersects =
      region_first ? sb::spatial_predicate(b, "spatial:intersects", boundary, pickup)
                   : sb::spatial_predicate(b, "spatial:intersects", pickup, boundary);
  b.result(b.project(joined,
                     {b.field_in(joined, trip::kId), b.field_in(joined, zone::kZoneId), intersects},
                     {{kPointConsumerOut, "id", sb::int64(false)},
                      {kPointConsumerOut + 1, "zone_id", sb::int64(false)},
                      {kPointConsumerOut + 2, "intersects", b.occurrence_type(intersects)}}));
}

// trip [-> SORT by id DESC -> FILTER id IN counted_ids()] -> SPATIAL_JOIN
// zone zp ON ST_Within(pickup, zp.boundary) -> SPATIAL_JOIN zone zd ON
// ST_Within(pickup, zd.boundary) AND NOT zp.zone_id = zd.zone_id ->
// AGGREGATE COUNT(*) -> RESULT. Both Point operands are the pickup, so that a
// region-layout pickup column puts every Point operand of the frame in the
// region layout; with `mixed` the second is the dropoff, which stays in the
// Point layout beside the pickup.
void join_chain_program(StageProgramBuilder& b, bool sorted, bool mixed) {
  auto trips = trip_rows(b,
                         mixed ? sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb})
                               : sb::trip_fields({trip::kId, trip::kPickupWkb}),
                         sorted);
  if (sorted) trips = id_filter(b, trips, trip::kId, counted_ids());
  auto const zones = all_zones(b);
  auto const zd = destination_zones(b);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const first = b.join(trips, zones,
                            sb::spatial_predicate(b, "spatial:within", pickup_of(b, trips),
                                                  boundary_of(b, zones)));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const within = sb::spatial_predicate(
      b, "spatial:within", mixed ? dropoff_of(b, first) : pickup_of(b, first),
      b.field_in(zd, kRegionD));
  auto const equal = sb::compare(b, "core:equal", "int64",
                                 {b.field_in(first, zone::kZoneId), b.field_in(zd, kZoneD)});
  auto const second = b.join(first, zd, sb::and_(b, within, sb::not_(b, equal)));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  b.result(b.aggregate(second, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                       {{kPointConsumerOut, "count", sb::int64(false)}}));
}

// trip [-> SORT by id DESC] as a JOIN the same rows as b ON a.id < b.id AND
// ST_Intersects(a.pickup, b.pickup) -> SPATIAL_JOIN -> PROJECT (a.id, b.id)
// -> RESULT. Each side is a PROJECT forwarding the trips' id and pickup
// fields: one relation, so that both sides read one geometry.
void region_pairs_program(StageProgramBuilder& b, bool sorted) {
  auto const trips = trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb}), sorted);
  auto const side = [&](std::uint32_t id, std::uint32_t pickup) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const point = b.field_in(trips, trip::kPickupWkb);
    return b.project(trips, {b.field_in(trips, trip::kId), point},
                     {{id, "id", sb::int64(false)}, {pickup, "pickup", b.occurrence_type(point)}});
  };
  auto const a = side(kPairAId, kPairAPickup);
  auto const other = side(kPairBId, kPairBPickup);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const key = sb::compare(b, "core:less_than", "int64",
                               {b.field_in(a, kPairAId), b.field_in(other, kPairBId)});
  auto const intersects = sb::spatial_predicate(
      b, "spatial:intersects",
      sb::geom_from_wkb(b, b.field_in(a, kPairAPickup), sb::kPointFamily),
      sb::geom_from_wkb(b, b.field_in(other, kPairBPickup), sb::kPointFamily));
  auto const pairs = b.join(a, other, sb::and_(b, key, intersects), CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(pairs, {b.field_in(pairs, kPairAId), b.field_in(pairs, kPairBId)},
                     {{kPointConsumerOut, "a_id", sb::int64(false)},
                      {kPointConsumerOut + 1, "b_id", sb::int64(false)}}));
}

PointConsumer const kMetric{"point-pair metric", "pc_metric", true, kTripOnly,
                            Path::kNoGeneral, metric_program, "pc_metric_desc",
                            nullptr, true, {}, {}, {1, 2}};
PointConsumer const kHull{"grouped hull area", "pc_hull", false, kTripOnly, Path::kGeneric,
                          [](StageProgramBuilder& b, bool sorted) {
                            hull_program(b, sorted, sb::kPointFamily);
                          }};
PointConsumer const kMetricTopK{"ST_DWithin TopK, distance handed over", "pc_metric_top_k",
                                true, kTripOnly, Path::kPointMetricScan, metric_top_k_program};
PointConsumer const kRegionCount{"region point count", "pc_region_count", true, kTripOnly,
                                 Path::kRegionPointCount, region_count_program,
                                 "pc_region_count_selected"};
PointConsumer const kGroupedRegion{"grouped region aggregate", "pc_grouped_region", false,
                                   kZoneInput, Path::kRegionReduction, grouped_region_program};
PointConsumer const kPointJoin{"Point x Point ST_DWithin join", "pc_point_join", false,
                               kDropoffInput, Path::kPointJoin, point_join_program};
PointConsumer const kResidual{"indexed residual", "pc_residual", false, kZoneInput,
                              Path::kResidual, residual_program};
PointConsumer const kKnn{"KNN AVG TopK", "knn_top_k_g_k5_l7_desc", true, kGeneralInput,
                         Path::kFused, knn_program, nullptr, nullptr, true, {1}, {1}};
PointConsumer const kDistance{"ST_Distance", "pc_distance", true, kTripOnly, Path::kDistance,
                              distance_program, "pc_distance_desc", "pc_distance_polygon",
                              true, {1, 2}};
PointConsumer const kDistanceToPolygon{"ST_Distance to a constant Polygon",
                                       "pc_distance_to_polygon", false, kTripOnly,
                                       Path::kDistance, distance_to_polygon_program,
                                       nullptr, nullptr, true, {1}};
PointConsumer const kPairPredicate{
    "pairwise topology predicate", "pc_pair_predicate", false, kZoneInput,
    Path::kPairPredicate, [](StageProgramBuilder& b, bool sorted) {
      pair_predicate_program(b, sorted, false);
    },
    nullptr, "pc_pair_predicate_polygon"};
PointConsumer const kPairPredicateRegionFirst{
    "pairwise topology predicate, region operand first", "pc_pair_predicate_region_first", false,
    kZoneInput, Path::kPairPredicate, [](StageProgramBuilder& b, bool sorted) {
      pair_predicate_program(b, sorted, true);
    },
    nullptr, "pc_pair_predicate_region_first_polygon"};
Build join_chain(bool mixed) {
  return [mixed](StageProgramBuilder& b, bool sorted) { join_chain_program(b, sorted, mixed); };
}
PointConsumer const kJoinChain{"two-join count", "pc_dual_count", true, kZoneInput,
                               Path::kJoinChain, join_chain(false), "pc_dual_count_selected",
                               "pc_dual_count_polygon"};
PointConsumer const kJoinChainMixed{"two-join count of the pickup and the dropoff",
                                    "pc_dual_count_mixed", true, kZoneInput, Path::kJoinChain,
                                    join_chain(true), "pc_dual_count_mixed_selected",
                                    "pc_dual_count_mixed_polygon"};
PointConsumer const kRegionPairs{"keyed self-join", "pc_region_pairs", false, kTripOnly,
                                 Path::kPointEquality, region_pairs_program, nullptr,
                                 "pc_region_pairs_polygon", false};


std::string label_of(PointConsumer const& c, Form const& f) {
  return std::string{c.name} + ", " + f.label;
}

// The counters of the Point path of a consumer that chooses it per call, each
// nonzero when it took that path: the point-pair metric pages and the
// constant-Point metric cursors (ST_Distance), the Point kernels' predicate
// calls, the Point equality join's runs, or the DWithin scan's cursors and
// the ST_Distance values it handed over. For a fused
// consumer, its fast frames.
std::vector<std::uint64_t> point_path(PointConsumer const& c,
                                      stage::StageRuntimeTestHooks const& h) {
  switch (c.path) {
    case Path::kDistance:
      return {h.point_pair_metric.pages, h.point_metric.scans};
    case Path::kPairPredicate:
      return {h.pair_predicates.point_calls};
    case Path::kPointEquality:
      return {h.spatial_join_point_equality_runs};
    case Path::kPointMetricScan:
      return {h.point_metric.scans, h.point_metric.reused};
    default:
      return {h.fused_fast_frames};
  }
}

std::string describe(std::vector<std::uint64_t> const& counters) {
  std::string text;
  for (auto const count : counters) text += (text.empty() ? "" : ", ") + std::to_string(count);
  return text;
}

// The path `o` took (contract: "Point consumers over region-layout rows").
// Over Point-layout pickups, no conversion and, read directly, the
// consumer's own path. Through the SORT under the declared mask, a
// region-layout merge of the Point family alone, a conversion and the same
// path (kJoinChain: no conversion). Directly under the declared mask, a consumer with no general path
// converts the NULL-only chunks; one with a general path attempts no
// conversion (their declared families hold a region family) and runs those
// chunks on it, the Point x Point join adding no pair for them.
void expect_path(std::string const& check, PointConsumer const& c, Form const& f,
                 Observed const& o) {
  auto const& h = o.hooks;
  auto const converts = (region_points(f) && c.path != Path::kJoinChain) ||
                        (null_chunks(f) && no_general(c.path));
  ++g_checks;
  CHECK((h.point_layout_conversions != 0) == converts && h.point_layout_declines == 0,
        "[%s] %llu Point-layout conversions, %llu declined", check.c_str(),
        static_cast<unsigned long long>(h.point_layout_conversions),
        static_cast<unsigned long long>(h.point_layout_declines));
  if (region_points(f)) {
    ++g_checks;
    CHECK(h.region_layout_merges != 0 && h.merged_families == CUGEO_GEOMETRY_CUDA_FAMILY_POINT,
          "[%s] %llu region-layout merges of families %#x", check.c_str(),
          static_cast<unsigned long long>(h.region_layout_merges), h.merged_families);
  }
  // Point-layout rows carried by the SORT take whichever path their
  // alignment allows; only their conversion count is this test's.
  if (f.sorted && !region_points(f)) return;
  switch (c.path) {
    case Path::kNoGeneral:
    case Path::kGeneric:
    case Path::kJoinChain:
      break;
    case Path::kDistance:
    case Path::kPairPredicate:
    case Path::kPointEquality:
    case Path::kPointMetricScan: {
      auto const counters = point_path(c, h);
      ++g_checks;
      CHECK(std::ranges::find(counters, 0) == counters.end(), "[%s] Point path counters %s",
            check.c_str(), describe(counters).c_str());
      break;
    }
    case Path::kFused: {
      // The KNN group bound, streamed unsorted: the first chunks (3 and 1
      // rows) fit LIMIT 7 and are delivered whole.
      auto const whole =
          std::string_view{c.oracle} == kKnn.oracle && f.streamed && !f.sorted;
      ++g_checks;
      CHECK(h.fused_fast_frames != 0 && (h.fused_generic_frames != 0) == (null_chunks(f) || whole),
            "[%s] %llu fast, %llu generic frames", check.c_str(),
            static_cast<unsigned long long>(h.fused_fast_frames),
            static_cast<unsigned long long>(h.fused_generic_frames));
      break;
    }
    case Path::kRegionReduction:
      ++g_checks;
      CHECK(h.region_reduction_runs != 0 && (h.region_reduction_declines != 0) == null_chunks(f),
            "[%s] %llu reduced, %llu declined runs", check.c_str(),
            static_cast<unsigned long long>(h.region_reduction_runs),
            static_cast<unsigned long long>(h.region_reduction_declines));
      break;
    case Path::kRegionPointCount:
      ++g_checks;
      CHECK(h.region_point_count_frames != 0 &&
                (h.region_point_count_declines != 0) == null_chunks(f),
            "[%s] %llu counted, %llu declined frames", check.c_str(),
            static_cast<unsigned long long>(h.region_point_count_frames),
            static_cast<unsigned long long>(h.region_point_count_declines));
      break;
    case Path::kPointJoin:
      ++g_checks;
      CHECK(h.spatial_join_grid_runs != 0 && h.spatial_join_region_pair_runs == 0,
            "[%s] %llu Point grid runs, %llu region-pair runs", check.c_str(),
            static_cast<unsigned long long>(h.spatial_join_grid_runs),
            static_cast<unsigned long long>(h.spatial_join_region_pair_runs));
      break;
    case Path::kResidual:
      ++g_checks;
      CHECK(h.spatial_join_indexed_residual_batches != 0, "[%s] no indexed residual batch",
            check.c_str());
      break;
  }
}

// `c` over each run form equals its oracle case and the Point-layout
// resident run (the sorted forms, where sorted_oracle names their case, that
// case and the sorted Point-layout run), and took the path expect_path
// states. Resident, the declared-mask column decodes in the Point layout, so
// it runs streamed only. A consumer whose trips cannot stream runs the
// resident and sorted forms. The Point x Point join decides its grid on the
// first chunk's Points and joins the later NULL-only probe chunks under the
// declared mask to no pair.
void expect_consumer(Executor& ex, Inputs& in, PointConsumer const& c) {
  std::array<std::optional<Run>, 2> baselines;
  for (auto const& form : kRunForms) {
    if (!c.streams && form.streamed && !form.sorted) continue;
    auto const check = label_of(c, form);
    auto observed = run(ex, in, c, form);
    auto const reordered = form.sorted && c.sorted_oracle != nullptr;
    compare_case(check, observed.run, find_case(reordered ? c.sorted_oracle : c.oracle),
                 options_of(c));
    expect_path(check, c, form, observed);
    auto& baseline = baselines[reordered ? 1 : 0];
    if (!baseline.has_value()) {
      baseline = std::move(observed.run);
    } else {
      expect_same(check + " as the Point layout", observed.run, *baseline, c.ordered);
    }
  }
}

// The trips' ids, vendors and Point-layout dropoffs, with zone 1's Polygon
// replacing trip 1001's pickup or, for all_polygons, every present pickup.
cugeo_geometry_cudf_table* import_polygon_pickups(Context const& context, bool all_polygons = false) {
  auto pickups = slice(oracle::kTripPickupWkb, 0, oracle::kTripRows);
  if (all_polygons) {
    for (auto& pickup : pickups) {
      if (pickup != nullptr) pickup = oracle::kZoneBoundaryWkb[0];
    }
  } else {
    pickups[1] = oracle::kZoneBoundaryWkb[0];
  }
  TableImport table(context, oracle::kTripRows);
  table.fixed<std::int64_t>(trip::kId, "id", sb::int64(false),
                            slice(oracle::kTripId, 0, oracle::kTripRows));
  table.text(trip::kVendor, "vendor", sb::text(true),
             slice(oracle::kTripVendor, 0, oracle::kTripRows));
  table.geometry(trip::kPickupWkb, "pickup_wkb", true, decode_wkb(context, pickups, CUGEO_GEOMETRY_CUDA_ANY));
  table.geometry(trip::kDropoffWkb, "dropoff_wkb", true,
                 decode_wkb(context, slice(oracle::kTripDropoffWkb, 0, oracle::kTripRows),
                            CUGEO_GEOMETRY_CUDA_POINT));
  return table.import(sb::kTrip, sb::kTripRows);
}

// A consumer with a general path answers the trips with trip 1001's pickup a
// Polygon (c.polygon_oracle) on it: no conversion attempted or declined (the
// column's families hold the Polygon family) and no Point path.
void expect_general(Executor& ex, Inputs& in, Context const& context, PointConsumer const& c) {
  auto* polygons = import_polygon_pickups(context);
  auto const observed = run(ex, in, c, kBaseline, {}, false, polygons);
  auto const check = std::string{c.name} + ", a Polygon pickup";
  compare_case(check, observed.run, find_case(c.polygon_oracle), options_of(c));
  auto const& h = observed.hooks;
  auto const counters = point_path(c, h);
  ++g_checks;
  CHECK(h.point_layout_conversions == 0 && h.point_layout_declines == 0 &&
            std::ranges::count(counters, 0) == static_cast<std::ptrdiff_t>(counters.size()),
        "[%s] %llu conversions, %llu declined, Point path counters %s", check.c_str(),
        static_cast<unsigned long long>(h.point_layout_conversions),
        static_cast<unsigned long long>(h.point_layout_declines), describe(counters).c_str());
  cugeo_geometry_cudf_table_release(polygons);
}

// `c` over the declared-mask pickups sorted into the region layout, every
// Point-layout conversion of more than one row refused for capacity
// (StageFaults::point_operand_rows): each conversion declines and the general
// path answers its oracle case, with no Point path.
void expect_declined(Executor& ex, Inputs& in, PointConsumer const& c) {
  auto const& form = kRunForms[4];
  auto const observed = run(ex, in, c, form, [](stage::StageRuntimeTestHooks& hooks) {
    hooks.faults.point_operand_rows = 1;
  });
  auto const check = label_of(c, form) + ", conversions refused for capacity";
  compare_case(check, observed.run,
               find_case(c.sorted_oracle != nullptr ? c.sorted_oracle : c.oracle),
               options_of(c));
  auto const& h = observed.hooks;
  auto const counters = point_path(c, h);
  ++g_checks;
  CHECK(h.point_layout_conversions == 0 && h.point_layout_declines != 0 &&
            std::ranges::count(counters, 0) == static_cast<std::ptrdiff_t>(counters.size()),
        "[%s] %llu conversions, %llu declined, Point path counters %s", check.c_str(),
        static_cast<unsigned long long>(h.point_layout_conversions),
        static_cast<unsigned long long>(h.point_layout_declines), describe(counters).c_str());
}

// `c` reads the pickups beside an operand whose families hold a region
// family, so it answers on its general path over each run form: equal to its
// oracle case, with no Point path and no Point-layout conversion begun, the
// region-layout pickups' included.
void expect_unconverted(Executor& ex, Inputs& in, PointConsumer const& c) {
  for (auto const& form : kRunForms) {
    auto const check = label_of(c, form);
    auto const observed = run(ex, in, c, form);
    compare_case(check, observed.run, find_case(c.oracle), options_of(c));
    auto const& h = observed.hooks;
    auto const counters = point_path(c, h);
    ++g_checks;
    CHECK(h.point_layout_conversions == 0 && h.point_layout_declines == 0 &&
              std::ranges::count(counters, 0) == static_cast<std::ptrdiff_t>(counters.size()),
          "[%s] %llu conversions, %llu declined, Point path counters %s", check.c_str(),
          static_cast<unsigned long long>(h.point_layout_conversions),
          static_cast<unsigned long long>(h.point_layout_declines), describe(counters).c_str());
  }
}

// A Polygon outside the program's family or capability contract is refused
// with the owning layer's status, without a Point-layout conversion.
void expect_refused(Executor& ex, Inputs& in, Context const& context, PointConsumer const& c,
                    cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE) {
  auto* polygons = import_polygon_pickups(context);
  auto const observed = run(ex, in, c, kBaseline, {}, false, polygons);
  ++g_checks;
  CHECK(observed.run.status == status &&
            observed.hooks.point_layout_conversions == 0,
        "[%s, a Polygon pickup] status %d, %llu conversions: %s", c.name, observed.run.status,
        static_cast<unsigned long long>(observed.hooks.point_layout_conversions),
        observed.run.message.c_str());
  cugeo_geometry_cudf_table_release(polygons);
}

void hull_polygon_members(Executor& ex, Inputs& in, Context const& context) {
  auto general = kHull;
  general.build = [](StageProgramBuilder& b, bool sorted) {
    hull_program(b, sorted, sb::kRegionFamilies);
  };
  auto* polygons = import_polygon_pickups(context, true);
  auto const observed = run(ex, in, general, kBaseline, {}, false, polygons);
  auto expected = find_case(kHull.oracle);
  std::vector<char const*> cells(expected.cells, expected.cells + 2 * expected.rows);
  for (std::size_t row = 0; row < expected.rows; ++row) {
    // Every group has a present copy of the square [2,8]^2.
    cells[2 * row + 1] = "36";
  }
  expected.cells = cells.data();
  compare_case("general hull with a Polygon member", observed.run, expected, options_of(kHull));
  CHECK(observed.hooks.point_layout_conversions == 0,
        "general hull converted Polygon members to Points");
  cugeo_geometry_cudf_table_release(polygons);
}

// KNN's AVG TopK with zone_g in partitions [0,2) [2,5): the partitioned
// target runs every frame generic (the fused kernel reads the whole target),
// over each run form, equal to the oracle and to the Point-layout resident
// run, with no conversion declined.
void knn_target_partitions(Executor& ex, Inputs& in) {
  std::optional<Run> baseline;
  for (auto const& form : kRunForms) {
    auto const check = label_of(kKnn, form) + ", target partitions";
    auto observed = run(ex, in, kKnn, form, {}, true);
    compare_case(check, observed.run, find_case(kKnn.oracle), options_of(kKnn));
    auto const& h = observed.hooks;
    ++g_checks;
    CHECK(h.knn_join.target_partitions != 0 && h.fused_fast_frames == 0 &&
              h.point_layout_declines == 0,
          "[%s] %llu partition searches, %llu fast frames, %llu declined", check.c_str(),
          static_cast<unsigned long long>(h.knn_join.target_partitions),
          static_cast<unsigned long long>(h.fused_fast_frames),
          static_cast<unsigned long long>(h.point_layout_declines));
    if (!baseline.has_value()) {
      baseline = std::move(observed.run);
    } else {
      expect_same(check + " as the Point layout", observed.run, *baseline, true);
    }
  }
}

// The region point count over the declared-mask pickups sorted into the
// region layout, its Point-layout conversion failing at its gather
// (StageFaults::point_operand_call, located by a counting run):
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED and host staging exhaustion each decline it, and
// DEFAULT answers pc_region_count_selected in a declined frame with the
// decline counted; a device fault ends the run with that status, no result
// and no decline. A clean run after them counts every frame.
void point_operand_capacity(Executor& ex, Inputs& in) {
  using Failure = stage::StageFaults::Failure;
  auto const& form = kRunForms[4];
  auto const& expected = find_case(kRegionCount.sorted_oracle);
  auto const injected = [&](std::uint64_t call, Failure as) {
    return run(ex, in, kRegionCount, form, [&](stage::StageRuntimeTestHooks& hooks) {
      hooks.faults.fail_spatial_call = call;
      hooks.faults.fail_spatial_as = as;
    });
  };
  auto const counted = injected(std::numeric_limits<std::uint64_t>::max(), Failure::kCapacity);
  compare_case("region count, counted", counted.run, expected);
  auto const call = counted.hooks.faults.point_operand_call;
  ++g_checks;
  CHECK(call != 0 && counted.hooks.point_layout_conversions != 0 &&
            counted.hooks.region_point_count_frames != 0 &&
            counted.hooks.region_point_count_declines == 0,
        "the counting run converted in the region point count (gather at spatial call %llu, "
        "%llu conversions, %llu counted and %llu declined frames)",
        static_cast<unsigned long long>(call),
        static_cast<unsigned long long>(counted.hooks.point_layout_conversions),
        static_cast<unsigned long long>(counted.hooks.region_point_count_frames),
        static_cast<unsigned long long>(counted.hooks.region_point_count_declines));
  struct Declined {
    Failure as;
    char const* label;
  };
  for (auto const& declined : {Declined{Failure::kCapacity, "capacity refusal"},
                               Declined{Failure::kHostAllocation, "host allocation failure"}}) {
    auto const observed = injected(call, declined.as);
    auto const check = std::string{"region count, "} + declined.label + " at the gather";
    compare_case(check, observed.run, expected);
    auto const& h = observed.hooks;
    ++g_checks;
    CHECK(h.faults.point_operand_call == call && h.point_layout_declines == 1 &&
              h.region_point_count_frames == 0 && h.region_point_count_declines != 0,
          "[%s] gather at spatial call %llu (injected at %llu), %llu declined, %llu counted "
          "and %llu declined frames",
          check.c_str(), static_cast<unsigned long long>(h.faults.point_operand_call),
          static_cast<unsigned long long>(call),
          static_cast<unsigned long long>(h.point_layout_declines),
          static_cast<unsigned long long>(h.region_point_count_frames),
          static_cast<unsigned long long>(h.region_point_count_declines));
  }
  {
    auto const observed = injected(call, Failure::kDeviceFault);
    auto const& h = observed.hooks;
    ++g_checks;
    CHECK(observed.run.status == cugeo::geometry::cudf::detail::map_spatial_status(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR) &&
              !observed.run.result.has_value() && h.faults.point_operand_call == call &&
              h.point_layout_declines == 0,
          "[region count, device fault at the gather] status %d, result %d, gather at spatial "
          "call %llu (injected at %llu), %llu declined",
          observed.run.status, observed.run.result.has_value() ? 1 : 0,
          static_cast<unsigned long long>(h.faults.point_operand_call),
          static_cast<unsigned long long>(call),
          static_cast<unsigned long long>(h.point_layout_declines));
  }
  auto const clean = run(ex, in, kRegionCount, form);
  compare_case("region count, clean after the faults", clean.run, expected);
  expect_path("region count, clean after the faults", kRegionCount, form, clean);
}

// The grouped hull area over the declared-mask pickups sorted into the region
// layout, its Point-layout conversions short of room: every conversion of more
// than 16 rows refused for capacity (StageFaults::point_operand_rows), and
// every row-map allocation of more than 128 bytes (16 UINT64 rows) for a
// conversion out of device memory (StageFaults::point_operand_map_bytes).
// Each time the AGGREGATE's frame step splits the frame's rows until each
// part's conversion fits, and answers pc_hull.
void hull_conversion_capacity(Executor& ex, Inputs& in) {
  auto const& form = kRunForms[4];
  auto const& expected = find_case(kHull.oracle);
  auto const clean = run(ex, in, kHull, form);
  compare_case("hull, clean", clean.run, expected);
  auto const& c = clean.hooks;
  ++g_checks;
  CHECK(c.point_layout_conversions != 0 && c.hull.group_splits == 0,
        "[hull, clean] %llu conversions, %llu group splits",
        static_cast<unsigned long long>(c.point_layout_conversions),
        static_cast<unsigned long long>(c.hull.group_splits));
  struct Short {
    char const* label;
    std::uint64_t rows;
    std::uint64_t map_bytes;
  };
  for (auto const& limit : {Short{"conversions over 16 rows refused", 16, 0},
                            Short{"row maps over 128 bytes out of memory", 0, 128}}) {
    auto const check = std::string{"hull, "} + limit.label;
    auto const observed = run(ex, in, kHull, form, [&](stage::StageRuntimeTestHooks& hooks) {
      hooks.faults.point_operand_rows = limit.rows;
      hooks.faults.point_operand_map_bytes = limit.map_bytes;
    });
    compare_case(check, observed.run, expected);
    auto const& h = observed.hooks;
    ++g_checks;
    CHECK(h.hull.group_splits != 0 && h.point_layout_conversions > c.point_layout_conversions,
          "[%s] %llu group splits, %llu conversions (%llu unsplit)", check.c_str(),
          static_cast<unsigned long long>(h.hull.group_splits),
          static_cast<unsigned long long>(h.point_layout_conversions),
          static_cast<unsigned long long>(c.point_layout_conversions));
  }
}

// trip a [-> SORT by id DESC] JOIN trip_b b ON ST_DWithin(a.pickup, b.dropoff,
// 0.75), its pages JOIN (trip c -> SORT by id DESC -> PROJECT (id, pickup))
// ON ST_DWithin(a.pickup, c.pickup, 0.5) -> PROJECT (a.id, b.id, c.id) ->
// RESULT. The second join's probe side is the first join's pages, which
// carry a's pickups (in the region layout through the SORT under the declared
// mask), against c resident. `preserved`: c LEFT JOIN the pages ON
// ST_DWithin(c.pickup, a.pickup, 0.5) -> PROJECT (c.id, a.id, b.id) instead,
// the pages streamed on the right against the preserved c.
void point_join_pages_program(StageProgramBuilder& b, bool sorted, bool preserved) {
  auto const a = trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb}), sorted);
  auto const other = b.read(kDropoffs, kDropoffRows,
                            {{kOtherId, "id", sb::int64(false)},
                             {kOtherDropoff, "dropoff_wkb", sb::binary(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const dropoff = sb::geom_from_wkb(b, b.field_in(other, kOtherDropoff), sb::kPointFamily);
  auto const first = b.join(a, other, sb::dwithin(b, pickup_of(b, a), dropoff, radius(b, 0.75)),
                            CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  auto const again = trip_rows(b, sb::trip_fields({trip::kId, trip::kPickupWkb}), true);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup = pickup_of(b, again);
  auto const c = b.project(again, {b.field_in(again, trip::kId), pickup},
                           {{kThirdId, "id", sb::int64(false)},
                            {kThirdPickup, "pickup", b.occurrence_type(pickup)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  if (preserved) {
    auto const second = b.join(c, first,
                               sb::dwithin(b, b.field_in(c, kThirdPickup), pickup_of(b, first),
                                           radius(b, 0.5)),
                               CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(second,
                       {b.field_in(second, kThirdId), b.field_in(second, trip::kId),
                        b.field_in(second, kOtherId)},
                       {{kPointConsumerOut, "c_id", sb::int64(false)},
                        {kPointConsumerOut + 1, "a_id", sb::int64(true)},
                        {kPointConsumerOut + 2, "b_id", sb::int64(true)}}));
    return;
  }
  auto const second = b.join(first, c,
                             sb::dwithin(b, pickup_of(b, first), b.field_in(c, kThirdPickup),
                                         radius(b, 0.5)),
                             CUGEO_GEOMETRY_CUDF_JOIN_INNER);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(second,
                     {b.field_in(second, trip::kId), b.field_in(second, kOtherId),
                      b.field_in(second, kThirdId)},
                     {{kPointConsumerOut, "a_id", sb::int64(false)},
                      {kPointConsumerOut + 1, "b_id", sb::int64(false)},
                      {kPointConsumerOut + 2, "c_id", sb::int64(false)}}));
}

Observed run_pages(Executor& ex, Inputs& in, Form const& f, bool preserved,
                   Setup const& setup = {}) {
  stage::StageRuntimeTestHooks hooks;
  hooks.spatial_join_page_capacity = kJoinPagePairs;
  if (setup) setup(hooks);
  stage::set_stage_runtime_test_hooks(&hooks);
  StageProgramBuilder b;
  point_join_pages_program(b, f.sorted, preserved);
  auto const p = static_cast<std::size_t>(f.pickups);
  std::vector<Input> inputs{{sb::kTrip, in.trips[p]}, {kDropoffs, in.dropoffs}};
  auto result = ex.run(b, inputs, &in.chunks[p]);
  stage::set_stage_runtime_test_hooks(nullptr);
  return {std::move(result), hooks};
}

// The Point x Point join over later region-layout Point chunks: the pages of
// an upstream join through the SORT under the declared mask, beside the
// Point-layout pages through the SORT. Clean, both joins grid every run and
// the second converts its first page's operands and each later page.
// A capacity refusal injected at a later page's conversion
// (StageFaults::point_operand_call, located by point_operand_skip) declines
// it, and that run and every later one take the region-pair strategy: the
// oracle's rows, no earlier page emitted again. Both the second page and the
// last page. `preserved`: the LEFT join of c with the pages streamed on its
// right, whose matched c rows the runs before the switch and after it mark
// together (pc_point_join_pages_left).
void join_pages(Executor& ex, Inputs& in, bool preserved) {
  auto const& expected =
      find_case(preserved ? "pc_point_join_pages_left" : "pc_point_join_pages");
  std::string const name = preserved ? "LEFT join pages" : "join pages";
  auto const point = run_pages(ex, in, kRunForms[3], preserved);
  compare_case(name + ", Point layout", point.run, expected);
  auto const clean = run_pages(ex, in, kRunForms[4], preserved);
  compare_case(name + ", region layout", clean.run, expected);
  expect_same(name + ", region layout as the Point layout", clean.run, point.run, false);
  auto const& h = clean.hooks;
  auto const runs = h.spatial_join_runs;
  ++g_checks;
  CHECK(runs >= 4 && h.spatial_join_grid_runs == runs && h.spatial_join_region_pair_runs == 0 &&
            h.point_layout_conversions == runs + 1 && h.point_layout_declines == 0,
        "[%s, region layout] %llu runs, %llu grid and %llu region-pair runs, %llu "
        "conversions, %llu declined",
        name.c_str(), static_cast<unsigned long long>(runs),
        static_cast<unsigned long long>(h.spatial_join_grid_runs),
        static_cast<unsigned long long>(h.spatial_join_region_pair_runs),
        static_cast<unsigned long long>(h.point_layout_conversions),
        static_cast<unsigned long long>(h.point_layout_declines));
  // Conversions in order: the first join's operand, the second join's two
  // at its first page, then one per later page.
  struct Declined {
    std::uint64_t conversion;  // 0-based
    char const* label;
  };
  for (auto const declined : {Declined{3, "the second page"}, Declined{runs, "the last page"}}) {
    auto const check = name + ", capacity refusal at " + declined.label;
    auto const at = [&](std::uint64_t call) {
      return run_pages(ex, in, kRunForms[4], preserved, [&](stage::StageRuntimeTestHooks& hooks) {
        hooks.faults.fail_spatial_call = call;
        hooks.faults.fail_spatial_as = stage::StageFaults::Failure::kCapacity;
        hooks.faults.point_operand_skip = declined.conversion;
      });
    };
    auto const call = at(std::numeric_limits<std::uint64_t>::max()).hooks.faults.point_operand_call;
    auto const observed = at(call);
    compare_case(check, observed.run, expected);
    auto const& o = observed.hooks;
    // Runs before the declined page's: the first join's and the second's
    // pages before it.
    auto const gridded = declined.conversion - 1;
    ++g_checks;
    CHECK(call != 0 && o.faults.point_operand_call == call && o.point_layout_declines == 1 &&
              o.point_layout_conversions == declined.conversion &&
              o.spatial_join_runs == runs && o.spatial_join_grid_runs == gridded &&
              o.spatial_join_region_pair_runs == runs - gridded,
          "[%s] gather at spatial call %llu, %llu declined, %llu conversions, %llu runs, %llu "
          "grid and %llu region-pair runs",
          check.c_str(), static_cast<unsigned long long>(call),
          static_cast<unsigned long long>(o.point_layout_declines),
          static_cast<unsigned long long>(o.point_layout_conversions),
          static_cast<unsigned long long>(o.spatial_join_runs),
          static_cast<unsigned long long>(o.spatial_join_grid_runs),
          static_cast<unsigned long long>(o.spatial_join_region_pair_runs));
  }
}

void point_join_pages(Executor& ex, Inputs& in) { join_pages(ex, in, false); }
void point_join_pages_left(Executor& ex, Inputs& in) { join_pages(ex, in, true); }

// EMPTY does not suppress a negative ST_DWithin radius; failed point conversion
// must preserve that demanded error.
void point_join_negative_empty(Executor& ex, Inputs& in) {
  PointConsumer const negative{
      "Point x Point ST_DWithin join, EMPTY rows, negative radius",
      "pc_point_join_negative_empty", false, kDropoffInput, Path::kPointJoin,
      [](StageProgramBuilder& b, bool sorted) {
        auto const trips =
            b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
        auto a = id_filter(b, trips, trip::kId, {1003, 1005, 1018});
        if (sorted) {
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          a = b.sort(a, {{b.field_in(a, trip::kId), true, false}});
        }
        auto const other = b.read(kDropoffs, kDropoffRows,
                                  {{kOtherId, "id", sb::int64(false)},
                                   {kOtherDropoff, "dropoff_wkb", sb::binary(true)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const dropoff =
            sb::geom_from_wkb(b, b.field_in(other, kOtherDropoff), sb::kPointFamily);
        auto const joined = b.join(
            a, other, sb::dwithin(b, pickup_of(b, a), dropoff, radius(b, -1.0)), CUGEO_GEOMETRY_CUDF_JOIN_INNER);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.project(joined, {b.field_in(joined, trip::kId), b.field_in(joined, kOtherId)},
                           {{kPointConsumerOut, "a_id", sb::int64(false)},
                            {kPointConsumerOut + 1, "b_id", sb::int64(false)}}));
      }};
  auto const& expected = find_case(negative.oracle);
  for (auto const& form : kRunForms) {
    auto const check = label_of(negative, form);
    auto const observed = run(ex, in, negative, form);
    compare_or_status(check, observed.run, expected);
  }
  using Failure = stage::StageFaults::Failure;
  auto const& form = kRunForms[4];
  auto const injected = [&](std::uint64_t call, Failure as) {
    return run(ex, in, negative, form, [&](stage::StageRuntimeTestHooks& hooks) {
      hooks.faults.fail_spatial_call = call;
      hooks.faults.fail_spatial_as = as;
    });
  };
  auto const call =
      injected(std::numeric_limits<std::uint64_t>::max(), Failure::kCapacity).hooks.faults
          .point_operand_call;
  struct Declined {
    Failure as;
    char const* label;
  };
  for (auto const& declined : {Declined{Failure::kCapacity, "capacity refusal"},
                               Declined{Failure::kHostAllocation, "host allocation failure"}}) {
    auto const check = label_of(negative, form) + ", " + declined.label + " at the gather";
    auto const observed = injected(call, declined.as);
    ++g_checks;
    CHECK(call != 0 && observed.hooks.faults.point_operand_call == call,
          "[%s] gather at spatial call %llu (injected at %llu)", check.c_str(),
          static_cast<unsigned long long>(observed.hooks.faults.point_operand_call),
          static_cast<unsigned long long>(call));
    compare_or_status(check, observed.run, expected);
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;
  Inputs in;
  std::vector<std::size_t> const bounds{0, 3, 4, 14, 15, oracle::kTripRows};
  for (auto const pickups : {Pickups::kPoint, Pickups::kDeclared}) {
    auto const p = static_cast<std::size_t>(pickups);
    auto const decode = pickups == Pickups::kPoint ? PickupDecode{CUGEO_GEOMETRY_CUDA_POINT, 0}
                                                   : PickupDecode{CUGEO_GEOMETRY_CUDA_ANY, kDeclaredFamilies};
    in.trips[p] = import_trip(context, 0, oracle::kTripRows, true, nullptr, decode);
    in.chunks[p].input_id = sb::kTrip;
    in.chunks[p].total_rows = oracle::kTripRows;
    // A stream that cannot be rewound runs the KNN_JOIN's DEFAULT, without its
    // group bound (stage_knn_group_bound.hpp).
    in.chunks[p].rewindable = true;
    append_chunks(in.chunks[p], bounds, [&](std::size_t first, std::size_t last) {
      return import_trip(context, first, last, true, nullptr, decode);
    });
  }
  in.zone = import_zone(context);
  {
    TableImport table(context, oracle::kTripRows);
    table.fixed<std::int64_t>(kOtherId, "id", sb::int64(false),
                              slice(oracle::kTripId, 0, oracle::kTripRows));
    table.geometry(kOtherDropoff, "dropoff_wkb", true,
                   decode_wkb(context, slice(oracle::kTripDropoffWkb, 0, oracle::kTripRows),
                              CUGEO_GEOMETRY_CUDA_POINT));
    in.dropoffs = table.import(kDropoffs, kDropoffRows);
  }
  in.general = import_general(context);
  in.general_empty = import_general(context, 0, 0);
  in.general_parts.input_id = kGeneral;
  in.general_parts.total_rows = oracle::kZoneKnnGeneralRows;
  std::vector<std::size_t> const target_bounds{0, 2, oracle::kZoneKnnGeneralRows};
  append_chunks(in.general_parts, target_bounds, [&](std::size_t first, std::size_t last) {
    return import_general(context, first, last);
  });
  {
    Executor executor{context};
    sections("metric", [&] {
      expect_consumer(executor, in, kMetric);
      expect_refused(executor, in, context, kMetric);
    });
    sections("hull", [&] {
      expect_consumer(executor, in, kHull);
      expect_refused(executor, in, context, kHull, CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH);
      hull_polygon_members(executor, in, context);
    });
    sections("metric_top_k", [&] { expect_consumer(executor, in, kMetricTopK); });
    sections("region_count", [&] { expect_consumer(executor, in, kRegionCount); });
    sections("grouped_region", [&] { expect_consumer(executor, in, kGroupedRegion); });
    sections("point_join", [&] { expect_consumer(executor, in, kPointJoin); });
    sections("residual", [&] { expect_consumer(executor, in, kResidual); });
    sections("knn", [&] { expect_consumer(executor, in, kKnn); });
    sections("knn_target_partitions", [&] { knn_target_partitions(executor, in); });
    sections("point_operand_capacity", [&] { point_operand_capacity(executor, in); });
    sections("hull_conversion_capacity", [&] { hull_conversion_capacity(executor, in); });
    sections("point_join_pages", [&] { point_join_pages(executor, in); });
    sections("point_join_pages_left", [&] { point_join_pages_left(executor, in); });
    sections("point_join_negative_empty", [&] { point_join_negative_empty(executor, in); });
    sections("distance", [&] {
      expect_consumer(executor, in, kDistance);
      expect_general(executor, in, context, kDistance);
      expect_declined(executor, in, kDistance);
      expect_unconverted(executor, in, kDistanceToPolygon);
    });
    sections("pair_predicate", [&] {
      expect_consumer(executor, in, kPairPredicate);
      expect_general(executor, in, context, kPairPredicate);
      expect_declined(executor, in, kPairPredicate);
      expect_consumer(executor, in, kPairPredicateRegionFirst);
      expect_general(executor, in, context, kPairPredicateRegionFirst);
      expect_declined(executor, in, kPairPredicateRegionFirst);
    });
    sections("join_chain", [&] {
      expect_consumer(executor, in, kJoinChain);
      expect_general(executor, in, context, kJoinChain);
      expect_consumer(executor, in, kJoinChainMixed);
      expect_general(executor, in, context, kJoinChainMixed);
    });
    sections("region_pairs", [&] {
      expect_consumer(executor, in, kRegionPairs);
      expect_general(executor, in, context, kRegionPairs);
      expect_declined(executor, in, kRegionPairs);
    });
  }
  for (auto& chunks : in.chunks) {
    for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  }
  for (auto* chunk : in.general_parts.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* table : in.trips) cugeo_geometry_cudf_table_release(table);
  cugeo_geometry_cudf_table_release(in.general_empty);
  cugeo_geometry_cudf_table_release(in.general);
  cugeo_geometry_cudf_table_release(in.dropoffs);
  cugeo_geometry_cudf_table_release(in.zone);
  sections.finish();
  std::printf("Point consumers over region-layout operands (PostgreSQL oracle): %d checks PASS\n",
              g_checks);
  return 0;
}
