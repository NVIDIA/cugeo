// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


namespace {


namespace stage = cugeo::geometry::cudf::detail::stage;

constexpr char kPointWkt[] = "POINT (5 5)";

// FILTER -> PROJECT -> TOP_K: [trip (pre-filtered)] [x zero-or-one trip
// Point] -> dwithin(P, Q, r) -> [id, distance, (x, y, pickup_ts, tip)] ->
// TopK distance (dir, nulls) [, tip ASC NULLS FIRST], row id. With
// `handover`, a VALUE term binds each projected ST_Distance to the DWithin,
// as Select derives it.
struct MetricParams final {
  double radius{3.0};
  std::uint64_t k{5};
  bool descending{};
  bool nulls_first{};
  bool swapped{};      // dwithin(Q, P, r) and distance(Q, P)
  bool coordinates{};  // project x, y, pickup_ts, tip; tip is the second key
  int prefilter{};     // 0 none, 1 NOT tip IS NULL, 2 id < 0,
                       // 3 NOT (far_ts - '4713-11-24 BC') IS NULL (raises on 1022)
  bool trip_constant{};                // Q = trip row `constant_id`'s pickup
  std::optional<std::int64_t> constant_id{};
  // Project far_ts - '4713-11-24 BC' (raises "interval out of range" on
  // trip 1022 only, the one row with a far_ts).
  bool far{};
  // Then project date_trunc('month', far_ts): raises "DateTrunc
  // microsecond overflow" on a far_ts near the int64 minimum (only in the
  // metric_error_order table; PostgreSQL cannot hold such a timestamp).
  bool far_month{};
  // Then project ST_Distance(pickup, P) / tip (raises "division by zero" on
  // the zero tips; trip 1020, the 12th nearest within 3.5, is the nearest of
  // them).
  bool distance_per_tip{};
};

void build_metric(StageProgramBuilder& b, MetricParams const& p, bool handover) {
  constexpr std::uint32_t kG = 240;
  std::optional<std::uint64_t> constant;
  if (p.trip_constant) constant = trip_point_row(b, p.constant_id, kG);
  auto relation = b.read(sb::kTrip, sb::kTripRows,
                         sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kPickupTsUs,
                                          trip::kTip, trip::kFarTsUs}));
  if (p.prefilter != 0) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::uint64_t condition{};
    if (p.prefilter == 1) {
      condition = sb::not_(b, sb::is_null(b, b.field_in(relation, trip::kTip)));
    } else if (p.prefilter == 2) {
      condition = sb::compare(b, "core:less_than", "int64",
                              {b.field_in(relation, trip::kId),
                               b.literal(sb::int64(false), true, 0)});
    } else {
      auto const earliest =
          b.literal(sb::timestamp_us(false), true, sb::signed_bits(oracle::kEarliestUs));
      condition = sb::not_(b, sb::is_null(b, sb::subtract_timestamp(
                                                 b, b.field_in(relation, trip::kFarTsUs),
                                                 earliest)));
    }
    relation = b.filter(relation, condition);
  }
  if (constant.has_value()) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.constant_join(relation, *constant);
  }
  auto const point = [&](std::uint64_t in) {
    return sb::geom_from_wkb(b, b.field_in(in, trip::kPickupWkb), sb::kPointFamily);
  };
  auto const operands = [&](std::uint64_t in) {
    auto const p_ = point(in);
    auto const q = constant.has_value() ? b.field_in(in, kG) : b.literal_geometry(kPointWkt);
    return p.swapped ? std::pair{q, p_} : std::pair{p_, q};
  };
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const [fl, fr] = operands(relation);
  auto const within = sb::dwithin(b, fl, fr, f64(b, p.radius));
  auto const filter = b.filter(relation, within);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const measured = [&](std::uint64_t in) {
    auto const [dl, dr] = operands(in);
    auto const value = sb::distance(b, dl, dr);
    if (handover) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, within, value);
    return value;
  };
  std::vector<std::uint64_t> items{b.field_in(filter, trip::kId), measured(filter)};
  std::vector<sb::FieldSpec> outputs{{250, "id", sb::int64(false)},
                                     {251, "distance", sb::float64(true)}};
  if (p.coordinates) {
    items.push_back(sb::st_x(b, point(filter)));
    items.push_back(sb::st_y(b, point(filter)));
    items.push_back(b.field_in(filter, trip::kPickupTsUs));
    items.push_back(b.field_in(filter, trip::kTip));
    outputs.push_back({252, "x", sb::float64(true)});
    outputs.push_back({253, "y", sb::float64(true)});
    outputs.push_back({254, "pickup_ts", sb::timestamp_us(true)});
    outputs.push_back({255, "tip", sb::float64(true)});
  }
  if (p.far) {
    auto const earliest =
        b.literal(sb::timestamp_us(false), true, sb::signed_bits(oracle::kEarliestUs));
    auto const span = sb::subtract_timestamp(b, b.field_in(filter, trip::kFarTsUs), earliest);
    items.push_back(span);
    outputs.push_back({256, "far_span", b.occurrence_type(span)});
  }
  if (p.far_month) {
    auto const month = sb::date_trunc(b, "month", b.field_in(filter, trip::kFarTsUs));
    items.push_back(month);
    outputs.push_back({257, "far_month", b.occurrence_type(month)});
  }
  if (p.distance_per_tip) {
    auto const tip = b.field_in(filter, trip::kTip);
    items.push_back(b.call("core:divide", "float64_checked", {measured(filter), tip},
                           sb::float64(true)));
    outputs.push_back({258, "distance_per_tip", sb::float64(true)});
  }
  auto const project = b.project(filter, items, outputs);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  std::vector<sb::KeySpec> keys{{b.field_in(project, 251), p.descending, p.nulls_first}};
  if (p.coordinates) keys.push_back({b.field_in(project, 255), false, true});
  b.result(b.top_k(project, keys, p.k));
}

// trip [x zone scalar / zone LIMIT 1] -> FILTER predicate(P, R) or (R, P)
// -> AGGREGATE COUNT(*) or COUNT(id). `reduce`: the FILTER carries the
// AGGREGATE's REDUCE term, which admits the region point count; without it
// the FILTER runs DEFAULT, as on the forced-generic route.
struct CountParams final {
  std::string zone{"Z1"};  // "literal": the Q3 polygon literal, no join
  std::string predicate{"intersects"};
  bool constant_left{};
  bool count_valid{};
  bool zone_row{};  // the zone through LIMIT 1 (ZERO_OR_ONE) instead of Scalarize
  bool prefilter{};  // FILTER id < 1030 first: the relation is not the Point rows
};

void build_region_count(StageProgramBuilder& b, CountParams const& p, bool reduce) {
  constexpr std::uint32_t kScalar = 261;
  constexpr std::uint32_t kRow = 262;
  std::optional<std::uint64_t> constant;
  if (p.zone != "literal") {
    constant = p.zone_row ? zone_row(b, p.zone, kRow) : zone_scalar(b, p.zone, kScalar);
  }
  auto relation =
      b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kPickupWkb}));
  if (p.prefilter) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.filter(relation, sb::compare(b, "core:less_than", "int64",
                                              {b.field_in(relation, trip::kId),
                                               b.literal(sb::int64(false), true, 1030)}));
  }
  if (constant.has_value()) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.constant_join(relation, *constant);
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const points =
      sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
  auto const region = constant.has_value()
                          ? b.field_in(relation, p.zone_row ? kRow : kScalar)
                          : b.literal_geometry(oracle::kQ3PolygonWkt);
  auto const name = "spatial:" + p.predicate;
  auto const filter = b.filter(relation, p.constant_left
                                             ? sb::spatial_predicate(b, name, region, points)
                                             : sb::spatial_predicate(b, name, points, region));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  sb::AggSpec const count =
      p.count_valid ? sb::AggSpec{AggKind::COUNT_VALID, b.field_in(filter, trip::kId),
                                  sb::int64(false)}
                    : sb::AggSpec{AggKind::COUNT_ROWS, 0, sb::int64(false)};
  auto const aggregate = b.aggregate(filter, {}, {count}, {{263, "count", sb::int64(false)}});
  if (reduce) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, filter, aggregate);
  b.result(aggregate);
}

// FILTER[one spatial predicate against a constant] -> AGGREGATE shapes (each
// with its oracle case).
enum class FilteredAggregate : std::uint8_t {
  kQ3Month,         // dwithin(P, POLYGON, 1) by month: q3_generic
  kZoneVendor,      // intersects(P, Z2 scalar) by vendor: sel_zone_vendor
  kPointKeyless,    // dwithin(P, POINT (5 5), 2.5) keyless: sel_point_keyless
  kCoversHole,      // covers(hole scalar, P) by passengers: sel_covers_hole_rp
  kWithinZ1Month,   // within(P, Z1 LIMIT 1) by month, sorted: sel_within_z1_month
  kEmptyGrouped,    // dwithin(P, POINT (100 100), 1) by vendor: sel_empty_grouped
  kEmptyKeyless,    // same, keyless: sel_empty_keyless
  kDWithinHoleRp,   // dwithin(hole scalar, P, 0.5) by passengers: sel_dwithin_hole_rp
  kDWithinZ2Zero,   // dwithin(P, Z2 scalar, 0) keyless: sel_dwithin_z2_zero
  kDWithinNone,     // dwithin(P, missing zone scalar, 1) keyless: sel_dwithin_none
  kDWithinNegative, // dwithin(P, Z1 scalar, -1): sel_dwithin_negative (error)
};

void build_filtered_aggregate(StageProgramBuilder& b, FilteredAggregate shape) {
  constexpr std::uint32_t kZone = 271;
  std::optional<std::uint64_t> constant;
  switch (shape) {
    case FilteredAggregate::kZoneVendor: constant = zone_scalar(b, "Z2", kZone); break;
    case FilteredAggregate::kCoversHole: constant = zone_scalar(b, "hole", kZone); break;
    case FilteredAggregate::kWithinZ1Month: constant = zone_row(b, "Z1", kZone); break;
    case FilteredAggregate::kDWithinHoleRp: constant = zone_scalar(b, "hole", kZone); break;
    case FilteredAggregate::kDWithinZ2Zero: constant = zone_scalar(b, "Z2", kZone); break;
    case FilteredAggregate::kDWithinNone: constant = zone_scalar(b, "none", kZone); break;
    case FilteredAggregate::kDWithinNegative: constant = zone_scalar(b, "Z1", kZone); break;
    default: break;
  }
  auto relation = b.read(
      sb::kTrip, sb::kTripRows,
      sb::trip_fields({trip::kPickupWkb, trip::kFare, trip::kTip, trip::kDropoffTs,
                       trip::kPickupTsUs, trip::kVendor, trip::kPassengers, trip::kRideMs}));
  if (constant.has_value()) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    relation = b.constant_join(relation, *constant);
  }
  auto const keyless = shape == FilteredAggregate::kPointKeyless || shape == FilteredAggregate::kEmptyKeyless ||
                       shape == FilteredAggregate::kDWithinZ2Zero || shape == FilteredAggregate::kDWithinNone ||
                       shape == FilteredAggregate::kDWithinNegative;
  auto const aggregate_kind = keyless ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR : CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const points =
      sb::geom_from_wkb(b, b.field_in(relation, trip::kPickupWkb), sb::kPointFamily);
  std::uint64_t condition{};
  switch (shape) {
    case FilteredAggregate::kQ3Month:
      condition = sb::dwithin(b, points, b.literal_geometry(oracle::kQ3PolygonWkt), f64(b, 1.0));
      break;
    case FilteredAggregate::kZoneVendor:
      condition = sb::spatial_predicate(b, "spatial:intersects", points,
                                        b.field_in(relation, kZone));
      break;
    case FilteredAggregate::kPointKeyless:
      condition = sb::dwithin(b, points, b.literal_geometry(kPointWkt), f64(b, 2.5));
      break;
    case FilteredAggregate::kCoversHole:
      condition = sb::spatial_predicate(b, "spatial:covers", b.field_in(relation, kZone),
                                        points);
      break;
    case FilteredAggregate::kWithinZ1Month:
      condition = sb::spatial_predicate(b, "spatial:within", points,
                                        b.field_in(relation, kZone));
      break;
    case FilteredAggregate::kEmptyGrouped:
    case FilteredAggregate::kEmptyKeyless:
      condition = sb::dwithin(b, points, b.literal_geometry("POINT (100 100)"), f64(b, 1.0));
      break;
    case FilteredAggregate::kDWithinHoleRp:
      condition = sb::dwithin(b, b.field_in(relation, kZone), points, f64(b, 0.5));
      break;
    case FilteredAggregate::kDWithinZ2Zero:
      condition = sb::dwithin(b, points, b.field_in(relation, kZone), f64(b, 0.0));
      break;
    case FilteredAggregate::kDWithinNone:
      condition = sb::dwithin(b, points, b.field_in(relation, kZone), f64(b, 1.0));
      break;
    case FilteredAggregate::kDWithinNegative:
      condition = sb::dwithin(b, points, b.field_in(relation, kZone), f64(b, -1.0));
      break;
  }
  auto const filter = b.filter(relation, condition);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, aggregate_kind);
  auto const f = [&](std::uint32_t id) { return b.field_in(filter, id); };
  auto const count = sb::AggSpec{AggKind::COUNT_ROWS, 0, sb::int64(false)};
  std::uint64_t aggregate{};
  bool sorted = false;
  switch (shape) {
    case FilteredAggregate::kQ3Month: {
      auto const key = sb::date_trunc(b, "month", f(trip::kPickupTsUs));
      auto const duration = sb::subtract_timestamp(b, f(trip::kDropoffTs), f(trip::kPickupTsUs));
      aggregate = b.aggregate(
          filter, {key},
          {count, {AggKind::AVG, f(trip::kFare), sb::numeric(true)},
           {AggKind::AVG, duration, sb::duration_us(true)},
           {AggKind::SUM, f(trip::kTip), sb::float64(true)},
           {AggKind::MIN, f(trip::kFare), sb::decimal(15, 2, true)},
           {AggKind::MAX, f(trip::kTip), sb::float64(true)}},
          {{280, "month", b.occurrence_type(key)},
           {281, "trips", sb::int64(false)},
           {282, "avg_fare", sb::numeric(true)},
           {283, "avg_duration", sb::duration_us(true)},
           {284, "sum_tip", sb::float64(true)},
           {285, "min_fare", sb::decimal(15, 2, true)},
           {286, "max_tip", sb::float64(true)}});
      sorted = true;
      break;
    }
    case FilteredAggregate::kZoneVendor:
      aggregate = b.aggregate(
          filter, {f(trip::kVendor)},
          {count, {AggKind::SUM, f(trip::kPassengers), sb::int64(true)},
           {AggKind::MIN, f(trip::kFare), sb::decimal(15, 2, true)},
           {AggKind::MAX, f(trip::kTip), sb::float64(true)},
           {AggKind::MAX, f(trip::kVendor), sb::text(true)},
           {AggKind::AVG, f(trip::kPassengers), sb::numeric(true)}},
          {{280, "vendor", sb::text(true)},
           {281, "trips", sb::int64(false)},
           {282, "sum_passengers", sb::int64(true)},
           {283, "min_fare", sb::decimal(15, 2, true)},
           {284, "max_tip", sb::float64(true)},
           {285, "max_vendor", sb::text(true)},
           {286, "avg_passengers", sb::numeric(true)}});
      break;
    case FilteredAggregate::kPointKeyless:
      aggregate = b.aggregate(
          filter, {},
          {count, {AggKind::SUM, f(trip::kPassengers), sb::int64(true)},
           {AggKind::MIN, f(trip::kFare), sb::decimal(15, 2, true)},
           {AggKind::MAX, f(trip::kPickupTsUs), sb::timestamp_us(true)},
           {AggKind::AVG, f(trip::kTip), sb::float64(true)},
           {AggKind::SUM, f(trip::kRideMs), sb::duration_ms(true)}},
          {{281, "trips", sb::int64(false)},
           {282, "sum_passengers", sb::int64(true)},
           {283, "min_fare", sb::decimal(15, 2, true)},
           {284, "max_pickup", sb::timestamp_us(true)},
           {285, "avg_tip", sb::float64(true)},
           {286, "sum_ride", sb::duration_ms(true)}});
      break;
    case FilteredAggregate::kCoversHole:
      aggregate = b.aggregate(
          filter, {f(trip::kPassengers)},
          {count, {AggKind::MAX, f(trip::kFare), sb::decimal(15, 2, true)},
           {AggKind::MIN, f(trip::kTip), sb::float64(true)}},
          {{280, "passengers", sb::int32(true)},
           {281, "trips", sb::int64(false)},
           {282, "max_fare", sb::decimal(15, 2, true)},
           {283, "min_tip", sb::float64(true)}});
      break;
    case FilteredAggregate::kWithinZ1Month: {
      auto const key = sb::date_trunc(b, "month", f(trip::kPickupTsUs));
      aggregate = b.aggregate(filter, {key},
                              {count, {AggKind::SUM, f(trip::kPassengers), sb::int64(true)}},
                              {{280, "month", b.occurrence_type(key)},
                               {281, "trips", sb::int64(false)},
                               {282, "sum_passengers", sb::int64(true)}});
      sorted = true;
      break;
    }
    case FilteredAggregate::kEmptyGrouped:
      aggregate = b.aggregate(filter, {f(trip::kVendor)}, {count},
                              {{280, "vendor", sb::text(true)}, {281, "trips", sb::int64(false)}});
      break;
    case FilteredAggregate::kEmptyKeyless:
      aggregate = b.aggregate(
          filter, {},
          {count, {AggKind::SUM, f(trip::kPassengers), sb::int64(true)},
           {AggKind::MAX, f(trip::kTip), sb::float64(true)}},
          {{281, "trips", sb::int64(false)},
           {282, "sum_passengers", sb::int64(true)},
           {283, "max_tip", sb::float64(true)}});
      break;
    case FilteredAggregate::kDWithinHoleRp:
      aggregate = b.aggregate(
          filter, {f(trip::kPassengers)},
          {count, {AggKind::MAX, f(trip::kFare), sb::decimal(15, 2, true)}},
          {{280, "passengers", sb::int32(true)},
           {281, "trips", sb::int64(false)},
           {282, "max_fare", sb::decimal(15, 2, true)}});
      break;
    case FilteredAggregate::kDWithinZ2Zero:
      aggregate = b.aggregate(filter, {},
                              {count, {AggKind::SUM, f(trip::kPassengers), sb::int64(true)}},
                              {{281, "trips", sb::int64(false)},
                               {282, "sum_passengers", sb::int64(true)}});
      break;
    case FilteredAggregate::kDWithinNone:
    case FilteredAggregate::kDWithinNegative:
      aggregate = b.aggregate(filter, {}, {count}, {{281, "trips", sb::int64(false)}});
      break;
  }
  if (sorted) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    aggregate = b.sort(aggregate, {{b.field_in(aggregate, 280), false, false}});
  }
  b.result(aggregate);
}

}
