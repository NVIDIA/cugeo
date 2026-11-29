// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The small stage programs of live_stage_executor_test.cpp (beside P1-P9 of
// stage_program_queries.hpp), each checked there against its stage oracle
// case; live_stage_lease_test.cpp runs spatial_null_empty.

namespace {


// spatial_null_empty: trip x Z1 scalar -> PROJECT [id, intersects(pickup, Z1),
// distance(pickup, P), x(pickup), y(pickup), distance(dropoff, P),
// dwithin(pickup, P, 3)] [-> SORT id] -> RESULT.
void build_spatial_null_empty(StageProgramBuilder& b, bool sorted) {
  constexpr std::uint32_t kScalar = 102;
  auto const scalar = zone_scalar(b, "Z1", kScalar);
  auto const read =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(read, scalar);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup = [&] {
    return sb::geom_from_wkb(b, b.field_in(join, trip::kPickupWkb), sb::kPointFamily);
  };
  auto const point = [&] { return b.literal_geometry("POINT (5 5)"); };
  auto const id = b.field_in(join, trip::kId);
  auto const intersects =
      sb::spatial_predicate(b, "spatial:intersects", pickup(), b.field_in(join, kScalar));
  auto const distance = sb::distance(b, pickup(), point());
  auto const x = sb::st_x(b, pickup());
  auto const y = sb::st_y(b, pickup());
  auto const dropoff_distance = sb::distance(
      b, sb::geom_from_wkb(b, b.field_in(join, trip::kDropoffWkb), sb::kPointFamily), point());
  auto const within = sb::dwithin(b, pickup(), point(), f64(b, 3.0));
  auto const project = b.project(
      join, {id, intersects, distance, x, y, dropoff_distance, within},
      {{110, "id", sb::int64(false)},
       {111, "intersects", b.occurrence_type(intersects)},
       {112, "distance", sb::float64(true)},
       {113, "x", sb::float64(true)},
       {114, "y", sb::float64(true)},
       {115, "dropoff_distance", sb::float64(true)},
       {116, "dwithin", b.occurrence_type(within)}});
  if (!sorted) {
    b.result(project);
    return;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(project, {{b.field_in(project, 110), false, false}}));
}

// One ST_DWithin of a Point row and a Point constant per radius.
struct PointRadius final {
  double radius;
  bool constant_first;
};

// dwithin_unbounded_radius: READ trip -> PROJECT [id, dwithin(pickup, P, r)
// or dwithin(P, pickup, r) per radius] -> SORT id -> RESULT.
void build_dwithin_radii(StageProgramBuilder& b, std::vector<PointRadius> const& radii) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  std::vector<std::uint64_t> items{b.field_in(read, trip::kId)};
  std::vector<sb::FieldSpec> outputs{{120, "id", sb::int64(false)}};
  for (std::size_t i = 0; i < radii.size(); ++i) {
    auto const pickup = sb::geom_from_wkb(b, b.field_in(read, trip::kPickupWkb), sb::kPointFamily);
    auto const point = b.literal_geometry("POINT (5 5)");
    auto const radius = f64(b, radii[i].radius);
    auto const within = radii[i].constant_first ? sb::dwithin(b, point, pickup, radius)
                                                : sb::dwithin(b, pickup, point, radius);
    items.push_back(within);
    outputs.push_back({static_cast<std::uint32_t>(121 + i), "dwithin" + std::to_string(i),
                       b.occurrence_type(within)});
  }
  auto const project = b.project(read, std::move(items), std::move(outputs));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(project, {{b.field_in(project, 120), false, false}}));
}

// READ trip -> PROJECT [id, decode(pickup), decode(dropoff)] -> RESULT: two
// geometry result columns, each published in the CugeoGeometryCuda export's
// storage and charged to the spatial budget.
void build_geometry_result(StageProgramBuilder& b) {
  auto const read = b.read(sb::kTrip, sb::kTripRows,
                           sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup = sb::geom_from_wkb(b, b.field_in(read, trip::kPickupWkb), sb::kPointFamily);
  auto const dropoff =
      sb::geom_from_wkb(b, b.field_in(read, trip::kDropoffWkb), sb::kPointFamily);
  b.result(b.project(read, {b.field_in(read, trip::kId), pickup, dropoff},
                     {{197, "id", sb::int64(false)},
                      {198, "pickup", b.occurrence_type(pickup)},
                      {199, "dropoff", b.occurrence_type(dropoff)}}));
}

// READ trip (id, tip) -> SORT (tip, id ASC) [-> LIMIT n] -> RESULT.
void build_sort_tip(StageProgramBuilder& b, bool descending, bool nulls_first,
                    std::optional<std::uint64_t> limit) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kTip}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto relation = b.sort(read, {{b.field_in(read, trip::kTip), descending, nulls_first},
                                {b.field_in(read, trip::kId), false, false}});
  if (limit.has_value()) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.limit(relation, *limit);
  }
  b.result(relation);
}

// READ trip (fields) -> FILTER condition -> SORT id -> PROJECT [id] -> RESULT.
using Condition = std::function<std::uint64_t(StageProgramBuilder&, std::uint64_t)>;
void build_filter_ids(StageProgramBuilder& b, std::initializer_list<std::uint32_t> fields,
                      Condition const& condition) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields(fields));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter = b.filter(read, condition(b, read));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const sorted = b.sort(filter, {{b.field_in(filter, trip::kId), false, false}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const project =
      b.project(sorted, {b.field_in(sorted, trip::kId)}, {{150, "id", sb::int64(false)}});
  b.result(project);
}

// READ zone -> FILTER name = 'none' -> PROJECT [zone_id] -> LIMIT 1 (ZERO_OR_ONE).
std::uint64_t empty_zone(StageProgramBuilder& b) {
  auto const read = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId, zone::kName}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter = b.filter(
      read, sb::compare(b, "core:equal", "text_binary",
                        {b.field_in(read, zone::kName), b.literal_text("none")}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const project = b.project(filter, {b.field_in(filter, zone::kZoneId)},
                                 {{120, "zone_id", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  return b.limit(project, 1);
}

enum class EmptyJoin : std::uint8_t { kRows, kKeyless, kGrouped };
void build_join_empty(StageProgramBuilder& b, EmptyJoin shape) {
  auto const z = empty_zone(b);
  auto const read = b.read(sb::kTrip, sb::kTripRows,
                           shape == EmptyJoin::kRows
                               ? sb::trip_fields({trip::kId})
                               : sb::trip_fields({trip::kId, trip::kFare, trip::kTip,
                                                  trip::kVendor, trip::kPassengers}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(read, z);
  if (shape == EmptyJoin::kRows) {
    b.result(join);
    return;
  }
  if (shape == EmptyJoin::kKeyless) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const aggregate = b.aggregate(
        join, {},
        {{AggKind::COUNT_ROWS, 0, sb::int64(false)},
         {AggKind::SUM, b.field_in(join, trip::kPassengers), sb::int64(true)},
         {AggKind::AVG, b.field_in(join, trip::kFare), sb::numeric(true)},
         {AggKind::MIN, b.field_in(join, trip::kVendor), sb::text(true)},
         {AggKind::MAX, b.field_in(join, trip::kTip), sb::float64(true)}},
        {{121, "count", sb::int64(false)},
         {122, "sum_passengers", sb::int64(true)},
         {123, "avg_fare", sb::numeric(true)},
         {124, "min_vendor", sb::text(true)},
         {125, "max_tip", sb::float64(true)}});
    b.result(aggregate);
    return;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const aggregate =
      b.aggregate(join, {b.field_in(join, trip::kVendor)},
                  {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                  {{126, "vendor", sb::text(true)}, {127, "count", sb::int64(false)}});
  b.result(aggregate);
}

// READ trip -> PROJECT [vendor, passengers, id, fare, dropoff_ts - pickup_ts_us]
// -> AGGREGATE by vendor (AVG shape or SUM shape) -> RESULT.
void build_vendor_aggregates(StageProgramBuilder& b, bool averages) {
  auto const read = b.read(sb::kTrip, sb::kTripRows,
                           sb::trip_fields({trip::kId, trip::kFare, trip::kDropoffTs,
                                            trip::kVendor, trip::kPassengers, trip::kPickupTsUs}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const duration = sb::subtract_timestamp(b, b.field_in(read, trip::kDropoffTs),
                                               b.field_in(read, trip::kPickupTsUs));
  auto const project = b.project(
      read,
      {b.field_in(read, trip::kVendor), b.field_in(read, trip::kPassengers),
       b.field_in(read, trip::kId), b.field_in(read, trip::kFare), duration},
      {{130, "vendor", sb::text(true)},
       {131, "passengers", sb::int32(true)},
       {132, "id", sb::int64(false)},
       {133, "fare", sb::decimal(15, 2, true)},
       {134, "duration", sb::duration_us(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const key = b.field_in(project, 130);
  if (averages) {
    auto const aggregate = b.aggregate(
        project, {key},
        {{AggKind::AVG, b.field_in(project, 131), sb::numeric(true)},
         {AggKind::AVG, b.field_in(project, 132), sb::numeric(true)},
         {AggKind::AVG, b.field_in(project, 133), sb::numeric(true)},
         {AggKind::AVG, b.field_in(project, 134), sb::duration_us(true)},
         {AggKind::COUNT_VALID, b.field_in(project, 133), sb::int64(false)}},
        {{140, "vendor", sb::text(true)},
         {141, "avg_passengers", sb::numeric(true)},
         {142, "avg_id", sb::numeric(true)},
         {143, "avg_fare", sb::numeric(true)},
         {144, "avg_duration", sb::duration_us(true)},
         {145, "count_fare", sb::int64(false)}});
    b.result(aggregate);
    return;
  }
  auto const aggregate = b.aggregate(
      project, {key},
      {{AggKind::SUM, b.field_in(project, 131), sb::int64(true)},
       {AggKind::SUM, b.field_in(project, 132), sb::decimal(38, 0, true)},
       {AggKind::SUM, b.field_in(project, 133), sb::decimal(38, 2, true)},
       {AggKind::SUM, b.field_in(project, 134), sb::duration_us(true)}},
      {{140, "vendor", sb::text(true)},
       {141, "sum_passengers", sb::int64(true)},
       {142, "sum_id", sb::decimal(38, 0, true)},
       {143, "sum_fare", sb::decimal(38, 2, true)},
       {144, "sum_duration", sb::duration_us(true)}});
  b.result(aggregate);
}

// READ trip (field) [-> FILTER] -> AGGREGATE (keys, aggregates) -> RESULT.
void build_trip_aggregate(StageProgramBuilder& b, std::initializer_list<std::uint32_t> fields,
                          std::optional<Condition> const& where, bool grouped_by_tip,
                          std::vector<std::pair<AggKind, std::uint32_t>> const& aggregates) {
  auto relation = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields(fields));
  if (where.has_value()) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.filter(relation, (*where)(b, relation));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
                grouped_by_tip ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  std::vector<std::uint64_t> keys;
  std::vector<sb::FieldSpec> outputs;
  std::uint32_t next_id = 160;
  if (grouped_by_tip) {
    keys.push_back(b.field_in(relation, trip::kTip));
    outputs.push_back({next_id++, "tip", sb::float64(true)});
  }
  std::vector<sb::AggSpec> specs;
  for (auto const& [kind, field] : aggregates) {
    sb::Type type = kind == AggKind::COUNT_ROWS ? sb::int64(false) : b.field_type(relation, field);
    if (kind == AggKind::SUM || kind == AggKind::MIN || kind == AggKind::MAX) type.nullable = true;
    specs.push_back({kind, kind == AggKind::COUNT_ROWS ? 0 : b.field_in(relation, field), type});
    outputs.push_back({next_id++, "value", type});
  }
  b.result(b.aggregate(relation, std::move(keys), std::move(specs), std::move(outputs)));
}

// SELECT (SELECT zone_id FROM zone WHERE name = 'none').
void build_scalar_value(StageProgramBuilder& b) {
  auto const read = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId, zone::kName}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter = b.filter(
      read, sb::compare(b, "core:equal", "text_binary",
                        {b.field_in(read, zone::kName), b.literal_text("none")}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const project = b.project(filter, {b.field_in(filter, zone::kZoneId)},
                                 {{170, "zone_id", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  b.result(b.scalarize(project, {171, "zone_id", sb::int64(true)}));
}

// READ trip (tip) -> SCALARIZE -> RESULT (48 rows: cardinality; streamed:
// the stream contract).
void build_scalarize_trip(StageProgramBuilder& b) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kTip}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  b.result(b.scalarize(read, {172, "tip", sb::float64(true)}));
}

// READ trip -> FILTER NOT tip IS NULL -> LIMIT n -> RESULT (stream-order LIMIT).
void build_limit(StageProgramBuilder& b, std::uint64_t limit) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kTip}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter =
      b.filter(read, sb::not_(b, sb::is_null(b, b.field_in(read, trip::kTip))));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.limit(filter, limit));
}

// SUM of a Duration(us) whose total leaves the int64 microsecond range.
void build_duration_sum_overflow(StageProgramBuilder& b) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kPickupTsUs}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  // 9e18 us after the epoch is year ~287,000: inside PostgreSQL's timestamp
  // range (up to 294276 AD), so each difference is a valid interval of
  // ~9.198e18 us; two of them exceed the int64 microsecond interval range.
  auto const far = b.literal(sb::timestamp_us(false), true,
                             sb::signed_bits(9'000'000'000'000'000'000));
  auto const duration = sb::subtract_timestamp(b, far, b.field_in(read, trip::kPickupTsUs));
  auto const project =
      b.project(read, {duration}, {{180, "duration", b.occurrence_type(duration)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  b.result(b.aggregate(project, {},
                       {{AggKind::SUM, b.field_in(project, 180), sb::duration_us(true)}},
                       {{181, "sum_duration", sb::duration_us(true)}}));
}

// The pickup source column decoded by one Read and mapped raw by a second
// Read of the same input, carried through a constant join. Unread there, it
// binds the decoded sidecar the input carries; published (`publish_raw`),
// the second Read needs the WKB column, which a decoded-only input lacks.
void build_second_raw_read(StageProgramBuilder& b, bool publish_raw) {
  auto const decoded =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const x = sb::st_x(
      b, sb::geom_from_wkb(b, b.field_in(decoded, trip::kPickupWkb), sb::kPointFamily));
  auto const project = b.project(decoded, {b.field_in(decoded, trip::kId), x},
                                 {{190, "id", sb::int64(false)}, {191, "x", sb::float64(true)}});
  auto const raw = b.read(sb::kTrip, sb::kTripRows,
                          {{200, "pickup_wkb", sb::binary(true), trip::kPickupWkb}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  auto const first = b.limit(raw, 1);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(project, first);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  if (publish_raw) {
    b.result(b.project(join, {b.field_in(join, 190), b.field_in(join, 200)},
                       {{192, "id", sb::int64(false)}, {193, "wkb", sb::binary(true)}}));
    return;
  }
  b.result(b.project(join, {b.field_in(join, 190), b.field_in(join, 191)},
                     {{192, "id", sb::int64(false)}, {193, "x", sb::float64(true)}}));
}

// The pickup column decoded AND passed raw to the Result.
void build_raw_result(StageProgramBuilder& b) {
  auto const read =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const x =
      sb::st_x(b, sb::geom_from_wkb(b, b.field_in(read, trip::kPickupWkb), sb::kPointFamily));
  b.result(b.project(read,
                     {b.field_in(read, trip::kId), x, b.field_in(read, trip::kPickupWkb)},
                     {{194, "id", sb::int64(false)},
                      {195, "x", sb::float64(true)},
                      {196, "pickup_wkb", sb::binary(true)}}));
}

// Output 10 named "pickup_wkb" mapped from source column 3 (dropoff): the
// source name check must refuse it instead of returning dropoff values.
void build_swapped_source(StageProgramBuilder& b) {
  auto const read = b.read(sb::kTrip, sb::kTripRows,
                           {{10, "pickup_wkb", sb::binary(true), trip::kDropoffWkb},
                            {12, "id", sb::int64(false), trip::kId}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const x = sb::st_x(b, sb::geom_from_wkb(b, b.field_in(read, 10), sb::kPointFamily));
  b.result(b.project(read, {b.field_in(read, 12), x},
                     {{192, "id", sb::int64(false)}, {193, "x", sb::float64(true)}}));
}

// MIN/MAX over int4 (passengers) and int8 (id), keyless or grouped by
// vendor, over every trip row or none (id < 0).
void build_minmax_int(StageProgramBuilder& b, bool grouped, bool empty) {
  auto relation = b.read(sb::kTrip, sb::kTripRows,
                         sb::trip_fields({trip::kId, trip::kVendor, trip::kPassengers}));
  if (empty) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.filter(relation, sb::compare(b, "core:less_than", "int64",
                                              {b.field_in(relation, trip::kId),
                                               b.literal(sb::int64(false), true, 0)}));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, grouped ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  std::vector<std::uint64_t> keys;
  std::vector<sb::FieldSpec> outputs;
  if (grouped) {
    keys.push_back(b.field_in(relation, trip::kVendor));
    outputs.push_back({220, "vendor", sb::text(true)});
  }
  std::vector<sb::AggSpec> specs{
      {AggKind::MIN, b.field_in(relation, trip::kPassengers), sb::int32(true)},
      {AggKind::MAX, b.field_in(relation, trip::kPassengers), sb::int32(true)},
      {AggKind::MIN, b.field_in(relation, trip::kId), sb::int64(true)},
      {AggKind::MAX, b.field_in(relation, trip::kId), sb::int64(true)}};
  outputs.push_back({221, "min_passengers", sb::int32(true)});
  outputs.push_back({222, "max_passengers", sb::int32(true)});
  outputs.push_back({223, "min_id", sb::int64(true)});
  outputs.push_back({224, "max_id", sb::int64(true)});
  b.result(b.aggregate(relation, std::move(keys), std::move(specs), std::move(outputs)));
}

// empty_region_count / empty_region_rows: trip x (zone 'none' LIMIT 1).
void build_empty_region(StageProgramBuilder& b, bool count) {
  constexpr std::uint32_t kG = 230;
  auto const z = zone_row(b, "none", kG);
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(read, z);
  auto const pickup = [&] {
    return sb::geom_from_wkb(b, b.field_in(join, trip::kPickupWkb), sb::kPointFamily);
  };
  if (count) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const filter = b.filter(
        join, sb::spatial_predicate(b, "spatial:intersects", pickup(), b.field_in(join, kG)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    b.result(b.aggregate(filter, {}, {{AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{231, "count", sb::int64(false)}}));
    return;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const contains =
      sb::spatial_predicate(b, "spatial:contains", b.field_in(join, kG), pickup());
  auto const within = sb::spatial_predicate(b, "spatial:within", pickup(), b.field_in(join, kG));
  b.result(b.project(join, {b.field_in(join, trip::kId), contains, within},
                     {{232, "id", sb::int64(false)},
                      {233, "contains", b.occurrence_type(contains)},
                      {234, "within", b.occurrence_type(within)}}));
}

// trip x (zero-or-one trip Point row) -> PROJECT [id, distance, dwithin 3,
// (intersects | x(g))] -> SORT id -> RESULT. `row` empty = no row (id < 0).
enum class PointTail : std::uint8_t { kNone, kIntersects, kX };
void build_point_row(StageProgramBuilder& b, std::optional<std::int64_t> row, PointTail tail) {
  constexpr std::uint32_t kG = 240;
  auto const p = trip_point_row(b, row, kG);
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(read, p);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup = [&] {
    return sb::geom_from_wkb(b, b.field_in(join, trip::kPickupWkb), sb::kPointFamily);
  };
  auto const distance = sb::distance(b, pickup(), b.field_in(join, kG));
  auto const within = sb::dwithin(b, pickup(), b.field_in(join, kG), f64(b, 3.0));
  std::vector<std::uint64_t> items{b.field_in(join, trip::kId), distance, within};
  std::vector<sb::FieldSpec> outputs{{241, "id", sb::int64(false)},
                                     {242, "distance", sb::float64(true)},
                                     {243, "dwithin", b.occurrence_type(within)}};
  if (tail == PointTail::kIntersects) {
    auto const intersects =
        sb::spatial_predicate(b, "spatial:intersects", pickup(), b.field_in(join, kG));
    items.push_back(intersects);
    outputs.push_back({244, "intersects", b.occurrence_type(intersects)});
  } else if (tail == PointTail::kX) {
    auto const x = sb::st_x(b, b.field_in(join, kG));
    items.push_back(x);
    outputs.push_back({244, "x", sb::float64(true)});
  }
  auto const project = b.project(join, std::move(items), std::move(outputs));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(project, {{b.field_in(project, 241), false, false}}));
}

// trip x (zone `name` Scalarize) -> PROJECT [id, contains(R,P), contains(P,R),
// within(P,R), within(R,P), covers(R,P), covers(P,R), covered_by(P,R),
// covered_by(R,P)] -> SORT id -> RESULT.
void build_topology_orientations(StageProgramBuilder& b, std::string const& name) {
  constexpr std::uint32_t kScalar = 251;
  auto const scalar = zone_scalar(b, name, kScalar);
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(read, scalar);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup = [&] {
    return sb::geom_from_wkb(b, b.field_in(join, trip::kPickupWkb), sb::kPointFamily);
  };
  auto const region = [&] { return b.field_in(join, kScalar); };
  std::vector<std::uint64_t> items{b.field_in(join, trip::kId)};
  std::vector<sb::FieldSpec> outputs{{252, "id", sb::int64(false)}};
  std::uint32_t next = 253;
  for (char const* call :
       {"spatial:contains", "spatial:within", "spatial:covers", "spatial:covered_by"}) {
    // SQL order of the oracle: contains/covers list (R, P) first; within and
    // covered_by list (P, R) first.
    auto const region_first = std::string_view{call} == "spatial:contains" ||
                              std::string_view{call} == "spatial:covers";
    for (bool const swapped : {false, true}) {
      auto const left_region = region_first != swapped;
      auto const value = left_region ? sb::spatial_predicate(b, call, region(), pickup())
                                     : sb::spatial_predicate(b, call, pickup(), region());
      items.push_back(value);
      outputs.push_back({next++, "predicate", b.occurrence_type(value)});
    }
  }
  auto const project = b.project(join, std::move(items), std::move(outputs));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(project, {{b.field_in(project, 252), false, false}}));
}

// L3d: trip x (zone `name` LIMIT 1) -> PROJECT [id, dwithin(P,R,0),
// dwithin(R,P,0.5), dwithin(P,R,1.25), dwithin(R,P,1e300), dwithin(P,R,NULL)]
// -> SORT id -> RESULT. The zone row is a zero-or-one relation whose region
// geometry may have several rows ('dup'): the scalar-region DWithin mode
// selects the constant row directly (no per-pair host maps).
void build_dwithin_rows(StageProgramBuilder& b, std::string const& name) {
  constexpr std::uint32_t kG = 291;
  auto const zone = zone_row(b, name, kG);
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(read, zone);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const pickup = [&] {
    return sb::geom_from_wkb(b, b.field_in(join, trip::kPickupWkb), sb::kPointFamily);
  };
  auto const region = [&] { return b.field_in(join, kG); };
  std::vector<std::uint64_t> items{b.field_in(join, trip::kId)};
  std::vector<sb::FieldSpec> outputs{{292, "id", sb::int64(false)}};
  std::uint32_t next = 293;
  auto const add = [&](std::uint64_t value) {
    items.push_back(value);
    outputs.push_back({next++, "dwithin", b.occurrence_type(value)});
  };
  add(sb::dwithin(b, pickup(), region(), f64(b, 0.0)));
  add(sb::dwithin(b, region(), pickup(), f64(b, 0.5)));
  add(sb::dwithin(b, pickup(), region(), f64(b, 1.25)));
  add(sb::dwithin(b, region(), pickup(), f64(b, 1e300)));
  add(sb::dwithin(b, pickup(), region(), b.literal(sb::float64(true), false, 0)));
  auto const project = b.project(join, std::move(items), std::move(outputs));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(project, {{b.field_in(project, 292), false, false}}));
}

// READ trip -> FILTER id < 0 -> AGGREGATE by vendor [AVG(fare) NUMERIC,
// SUM(id) Decimal(38,0)] -> RESULT (zero rows).
void build_zero_row_numeric(StageProgramBuilder& b) {
  auto const read =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kFare, trip::kVendor}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const filter = b.filter(read, sb::compare(b, "core:less_than", "int64",
                                                 {b.field_in(read, trip::kId),
                                                  b.literal(sb::int64(false), true, 0)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const aggregate = b.aggregate(
      filter, {b.field_in(filter, trip::kVendor)},
      {{AggKind::AVG, b.field_in(filter, trip::kFare), sb::numeric(true)},
       {AggKind::SUM, b.field_in(filter, trip::kId), sb::decimal(38, 0, true)}},
      {{260, "vendor", sb::text(true)},
       {261, "avg_fare", sb::numeric(true)},
       {262, "sum_id", sb::decimal(38, 0, true)}});
  b.result(aggregate);
}

// 0.5 (Decimal(18,18)) < SUM(`per_row` int8 over every trip row)
// (Decimal(38,0)). Column path: the SUM column itself; scalar path: the SUM
// broadcast by a constant join onto the zone rows.
// SQL three-valued IN as projected values, so FALSE and NULL stay apart:
// [id, vendor IN ('a', 'b'), vendor IN ('a', NULL), NOT (vendor IN ('a', 'b'))]
// over rows whose vendor is 'a', another text or NULL.
void build_in_list_values(StageProgramBuilder& b) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kVendor}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const sorted = b.sort(read, {{b.field_in(read, trip::kId), false, false}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const in_ab = [&] {
    return sb::compare(b, "core:in_list", "text_binary",
                       {b.field_in(sorted, trip::kVendor), b.literal_text("a"),
                        b.literal_text("b")});
  };
  auto const match_or_null = sb::compare(
      b, "core:in_list", "text_binary",
      {b.field_in(sorted, trip::kVendor), b.literal_text("a"), b.literal_text("", false)});
  auto const in_list = in_ab();
  auto const not_in = sb::not_(b, in_ab());
  b.result(b.project(sorted, {b.field_in(sorted, trip::kId), in_list, match_or_null, not_in},
                     {{275, "id", sb::int64(false)},
                      {276, "in_ab", b.occurrence_type(in_list)},
                      {277, "in_a_null", b.occurrence_type(match_or_null)},
                      {278, "not_in_ab", b.occurrence_type(not_in)}}));
}

void build_decimal_rescale(StageProgramBuilder& b, std::int64_t per_row, bool scalar_path) {
  auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const project =
      b.project(read, {b.literal(sb::int64(false), true, sb::signed_bits(per_row))},
                {{270, "v", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  auto const sum = b.aggregate(project, {},
                               {{AggKind::SUM, b.field_in(project, 270), sb::decimal(38, 0, true)}},
                               {{271, "total", sb::decimal(38, 0, true)}});
  auto const half = [&] {
    return b.literal(sb::decimal(18, 18, false), true, sb::signed_bits(500'000'000'000'000'000));
  };
  if (!scalar_path) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const less = sb::compare(b, "core:less_than", "decimal", {half(), b.field_in(sum, 271)});
    b.result(b.project(sum, {less}, {{272, "greater", b.occurrence_type(less)}}));
    return;
  }
  auto const zones = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({zone::kZoneId}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const join = b.constant_join(zones, sum);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const less = sb::compare(b, "core:less_than", "decimal", {half(), b.field_in(join, 271)});
  auto const out = b.project(join, {b.field_in(join, zone::kZoneId), less},
                             {{273, "zone_id", sb::int64(false)},
                              {274, "greater", b.occurrence_type(less)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.sort(out, {{b.field_in(out, 273), false, false}}));
}

}
