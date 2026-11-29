// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns the query-shaped and guarded-expression stage programs shared by
// live and CPU tests. It does not own the builder, value types, specs, expression
// helpers or table schemas, which live in stage_program_builder.hpp.

#include "stage_program_builder.hpp"

namespace cugeo::geometry::cudf::test::stage_builder {

// contracts/expressions.md: an unselected CASE arm or AND/OR operand must
// not evaluate a topology refinement that can refuse its finite input.
inline std::vector<std::uint64_t> build_topology_guards(StageProgramBuilder& b) {
  auto const rows = b.read("topology_guard", "topology_guard_rows",
      {{1, "left", binary(false)}, {2, "right", binary(false)}, {3, "keep", boolean(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const left = geom_from_wkb(b, b.field_in(rows, 1), CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON);
  auto const right = geom_from_wkb(b, b.field_in(rows, 2), CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON);
  auto const keep = b.field_in(rows, 3);
  auto const no = b.literal(boolean(false), true, 0);
  std::vector<std::uint64_t> items, witnesses;
  std::vector<FieldSpec> outputs;
  for (auto const* name : {"spatial:intersects", "spatial:contains", "spatial:within",
                           "spatial:covers", "spatial:covered_by", "spatial:touches"}) {
    auto const predicate = spatial_predicate(b, name, left, right);
    auto const conditional = b.call("core:case_when", "searched_value",
        {keep, predicate, no}, b.occurrence_type(predicate));
    auto const both = and_(b, keep, predicate);
    auto const either = or_(b, not_(b, keep), predicate);
    witnesses.insert(witnesses.end(), {predicate, conditional, both, either});
    for (auto item : {conditional, both, either}) {
      items.push_back(item);
      outputs.push_back({static_cast<std::uint32_t>(100 + outputs.size()), name,
                         b.occurrence_type(item)});
    }
  }
  b.result(b.project(rows, items, outputs));
  return witnesses;
}


// P1 (Q1-shaped, generic stages): READ trip -> FILTER dwithin(decode(pickup),
// POINT, r) -> PROJECT [id, distance(decode(pickup), POINT)] -> TOP_K distance
// ASC NULLS LAST limit k -> RESULT.
namespace q1 {
inline constexpr std::uint32_t kOutId = 50;
inline constexpr std::uint32_t kOutDistance = 51;
}
struct Q1Params {
  std::string point_wkt{"POINT (1 2)"};
  double radius{5.0};
  std::uint64_t k{3};
  // The distance key's direction and SQL NULL placement.
  bool descending{};
  bool nulls_first{};
};
struct Q1Program {
  std::uint64_t read{}, filter{}, project{}, top_k{};
};
inline Q1Program build_q1_generic(StageProgramBuilder& b, Q1Params const& p = {}) {
  Q1Program r;
  r.read = b.read(kTrip, kTripRows, trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const points = geom_from_wkb(b, b.field_in(r.read, trip::kPickupWkb), kPointFamily);
  auto const query = b.literal_geometry(p.point_wkt);
  auto const radius = b.literal(float64(false), true, float_bits(p.radius));
  r.filter = b.filter(r.read, dwithin(b, points, query, radius));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const id = b.field_in(r.filter, trip::kId);
  auto const metric = distance(
      b, geom_from_wkb(b, b.field_in(r.filter, trip::kPickupWkb), kPointFamily),
      b.literal_geometry(p.point_wkt));
  r.project = b.project(r.filter, {id, metric},
                        {{q1::kOutId, "id", int64(false)},
                         {q1::kOutDistance, "distance", float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  r.top_k = b.top_k(r.project,
                    {{b.field_in(r.project, q1::kOutDistance), p.descending, p.nulls_first}},
                    p.k);
  b.result(r.top_k);
  return r;
}

// P2 (Q2-shaped, generic): READ zone -> FILTER name = 'Z1' -> PROJECT
// [decode(boundary)] -> SCALARIZE (SCALAR); READ trip -> CONSTANT_JOIN(trip,
// scalar) -> FILTER predicate(decode(pickup), scalar geometry) -> AGGREGATE
// keyless COUNT_ROWS (SCALAR) -> RESULT.
namespace q2 {
inline constexpr std::uint32_t kZoneGeometry = 30;
inline constexpr std::uint32_t kScalarGeometry = 31;
inline constexpr std::uint32_t kCount = 32;
}
struct Q2Params {
  std::string zone_name{"Z1"};
  std::string predicate{"spatial:intersects"};
  bool constant_left{};  // predicate(R, P) instead of predicate(P, R)
};
struct Q2Program {
  std::uint64_t zone_read{}, zone_filter{}, zone_project{}, scalar{};
  std::uint64_t trip_read{}, join{}, filter{}, count{};
};
inline Q2Program build_q2_generic(StageProgramBuilder& b, Q2Params const& p = {}) {
  Q2Program r;
  r.zone_read = b.read(kZone, kZoneRows,
                       zone_fields({zone::kZoneId, zone::kName, zone::kBoundaryWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.zone_filter = b.filter(
      r.zone_read, compare(b, "core:equal", "text_binary",
                           {b.field_in(r.zone_read, zone::kName), b.literal_text(p.zone_name)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const region =
      geom_from_wkb(b, b.field_in(r.zone_filter, zone::kBoundaryWkb), kRegionFamilies);
  r.zone_project = b.project(r.zone_filter, {region},
                             {{q2::kZoneGeometry, "zone_geometry",
                               b.occurrence_type(region)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  r.scalar = b.scalarize(r.zone_project, {q2::kScalarGeometry, "zone_geometry_scalar",
                                          geometry(kRegionFamilies, true)});
  r.trip_read = b.read(kTrip, kTripRows, trip_fields({trip::kId, trip::kPickupWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.join = b.constant_join(r.trip_read, r.scalar);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const points = geom_from_wkb(b, b.field_in(r.join, trip::kPickupWkb), kPointFamily);
  auto const constant = b.field_in(r.join, q2::kScalarGeometry);
  r.filter = b.filter(r.join, p.constant_left
                                  ? spatial_predicate(b, p.predicate, constant, points)
                                  : spatial_predicate(b, p.predicate, points, constant));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  r.count = b.aggregate(r.filter, {}, {{AggKind::COUNT_ROWS, 0, int64(false)}},
                        {{q2::kCount, "count", int64(false)}});
  b.result(r.count);
  return r;
}

// P3 (Q3-shaped, generic): READ trip -> FILTER dwithin(decode(pickup), POLYGON,
// r) -> PROJECT [date_trunc('month', pickup_ts), dropoff_ts - pickup_ts_us,
// fare, tip] -> AGGREGATE by month [COUNT_ROWS, AVG(fare) NUMERIC,
// AVG(duration), SUM(tip), MIN(fare), MAX(tip)] -> SORT month ASC -> RESULT.
namespace q3 {
inline constexpr std::uint32_t kMonth = 60;
inline constexpr std::uint32_t kDuration = 61;
inline constexpr std::uint32_t kFare = 62;
inline constexpr std::uint32_t kTip = 63;
inline constexpr std::uint32_t kOutMonth = 70;
inline constexpr std::uint32_t kOutCount = 71;
inline constexpr std::uint32_t kOutAvgFare = 72;
inline constexpr std::uint32_t kOutAvgDuration = 73;
inline constexpr std::uint32_t kOutSumTip = 74;
inline constexpr std::uint32_t kOutMinFare = 75;
inline constexpr std::uint32_t kOutMaxTip = 76;
}
struct Q3Params {
  std::string polygon_wkt{"POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))"};
  double radius{1.0};
  // The date_trunc('month', ...) source: pickup_ts (ms) or pickup_ts_us (us).
  std::uint32_t month_source{trip::kPickupTs};
  // Evaluate date_trunc and the duration inside the AGGREGATE (key and AVG
  // argument are computed expressions, as the Rust emitter writes them)
  // instead of in a PROJECT stage before it.
  bool inline_aggregate{};
};
struct Q3Program {
  std::uint64_t read{}, filter{}, project{}, aggregate{}, sort{};
};
inline Q3Program build_q3_generic(StageProgramBuilder& b, Q3Params const& p = {}) {
  Q3Program r;
  r.read = b.read(kTrip, kTripRows,
                  trip_fields({trip::kPickupWkb, trip::kFare, trip::kTip, trip::kPickupTs,
                               trip::kDropoffTs, trip::kPickupTsUs}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.filter = b.filter(
      r.read, dwithin(b, geom_from_wkb(b, b.field_in(r.read, trip::kPickupWkb), kPointFamily),
                      b.literal_geometry(p.polygon_wkt),
                      b.literal(float64(false), true, float_bits(p.radius))));
  if (p.inline_aggregate) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const key = date_trunc(b, "month", b.field_in(r.filter, p.month_source));
    auto const duration = subtract_timestamp(b, b.field_in(r.filter, trip::kDropoffTs),
                                             b.field_in(r.filter, trip::kPickupTsUs));
    r.aggregate = b.aggregate(
        r.filter, {key},
        {{AggKind::COUNT_ROWS, 0, int64(false)},
         {AggKind::AVG, b.field_in(r.filter, trip::kFare), numeric(true)},
         {AggKind::AVG, duration, duration_us(true)},
         {AggKind::SUM, b.field_in(r.filter, trip::kTip), float64(true)},
         {AggKind::MIN, b.field_in(r.filter, trip::kFare), decimal(15, 2, true)},
         {AggKind::MAX, b.field_in(r.filter, trip::kTip), float64(true)}},
        {{q3::kOutMonth, "month", b.occurrence_type(key)},
         {q3::kOutCount, "trips", int64(false)},
         {q3::kOutAvgFare, "avg_fare", numeric(true)},
         {q3::kOutAvgDuration, "avg_duration", duration_us(true)},
         {q3::kOutSumTip, "sum_tip", float64(true)},
         {q3::kOutMinFare, "min_fare", decimal(15, 2, true)},
         {q3::kOutMaxTip, "max_tip", float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    r.sort = b.sort(r.aggregate, {{b.field_in(r.aggregate, q3::kOutMonth), false, false}});
    b.result(r.sort);
    return r;
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const month = date_trunc(b, "month", b.field_in(r.filter, p.month_source));
  auto const duration = subtract_timestamp(b, b.field_in(r.filter, trip::kDropoffTs),
                                           b.field_in(r.filter, trip::kPickupTsUs));
  auto const fare = b.field_in(r.filter, trip::kFare);
  auto const tip = b.field_in(r.filter, trip::kTip);
  r.project = b.project(r.filter, {month, duration, fare, tip},
                        {{q3::kMonth, "month", b.occurrence_type(month)},
                         {q3::kDuration, "duration", b.occurrence_type(duration)},
                         {q3::kFare, "fare", b.occurrence_type(fare)},
                         {q3::kTip, "tip", b.occurrence_type(tip)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const key = b.field_in(r.project, q3::kMonth);
  auto const fare_arg = b.field_in(r.project, q3::kFare);
  auto const duration_arg = b.field_in(r.project, q3::kDuration);
  auto const tip_arg = b.field_in(r.project, q3::kTip);
  auto const fare_min = b.field_in(r.project, q3::kFare);
  auto const tip_max = b.field_in(r.project, q3::kTip);
  r.aggregate = b.aggregate(
      r.project, {key},
      {{AggKind::COUNT_ROWS, 0, int64(false)},
       {AggKind::AVG, fare_arg, numeric(true)},
       {AggKind::AVG, duration_arg, duration_us(true)},
       {AggKind::SUM, tip_arg, float64(true)},
       {AggKind::MIN, fare_min, decimal(15, 2, true)},
       {AggKind::MAX, tip_max, float64(true)}},
      {{q3::kOutMonth, "month", b.occurrence_type(key)},
       {q3::kOutCount, "trips", int64(false)},
       {q3::kOutAvgFare, "avg_fare", numeric(true)},
       {q3::kOutAvgDuration, "avg_duration", duration_us(true)},
       {q3::kOutSumTip, "sum_tip", float64(true)},
       {q3::kOutMinFare, "min_fare", decimal(15, 2, true)},
       {q3::kOutMaxTip, "max_tip", float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.sort = b.sort(r.aggregate, {{b.field_in(r.aggregate, q3::kOutMonth), false, false}});
  b.result(r.sort);
  return r;
}

// P4: grouped exact sums and text MIN/MAX: READ trip -> AGGREGATE by vendor
// [SUM(passengers) int64, SUM(id) decimal(38,0), SUM(fare) decimal(38,2),
// MIN(vendor), MAX(vendor)] -> SORT vendor ASC NULLS LAST -> RESULT.
namespace q4 {
inline constexpr std::uint32_t kOutVendor = 80;
inline constexpr std::uint32_t kOutSumPassengers = 81;
inline constexpr std::uint32_t kOutSumId = 82;
inline constexpr std::uint32_t kOutSumFare = 83;
inline constexpr std::uint32_t kOutMinVendor = 84;
inline constexpr std::uint32_t kOutMaxVendor = 85;
}
struct Q4Params {
  // Declare the Decimal(38,s) sums NUMERIC at the Result, a change of type
  // across the RESULT boundary StagePlan refuses.
  bool numeric_result{};
};
struct Q4Program {
  std::uint64_t read{}, aggregate{}, sort{};
};
inline Q4Program build_q4_sums(StageProgramBuilder& b, Q4Params const& p = {}) {
  Q4Program r;
  r.read = b.read(kTrip, kTripRows,
                  trip_fields({trip::kId, trip::kFare, trip::kVendor, trip::kPassengers}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const key = b.field_in(r.read, trip::kVendor);
  r.aggregate = b.aggregate(
      r.read, {key},
      {{AggKind::SUM, b.field_in(r.read, trip::kPassengers), int64(true)},
       {AggKind::SUM, b.field_in(r.read, trip::kId), decimal(38, 0, true)},
       {AggKind::SUM, b.field_in(r.read, trip::kFare), decimal(38, 2, true)},
       {AggKind::MIN, b.field_in(r.read, trip::kVendor), text(true)},
       {AggKind::MAX, b.field_in(r.read, trip::kVendor), text(true)}},
      {{q4::kOutVendor, "vendor", text(true)},
       {q4::kOutSumPassengers, "sum_passengers", int64(true)},
       {q4::kOutSumId, "sum_id", decimal(38, 0, true)},
       {q4::kOutSumFare, "sum_fare", decimal(38, 2, true)},
       {q4::kOutMinVendor, "min_vendor", text(true)},
       {q4::kOutMaxVendor, "max_vendor", text(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.sort = b.sort(r.aggregate, {{b.field_in(r.aggregate, q4::kOutVendor), false, false}});
  if (!p.numeric_result) {
    b.result(r.sort);
    return r;
  }
  auto published = b.fields_of(r.sort);
  for (auto& field : published) {
    if (field.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && field.type.precision > 18) {
      field.type = numeric(field.type.nullable);
    }
  }
  b.result(r.sort, std::move(published));
  return r;
}

// P5: typed comparisons: READ trip -> FILTER (fare <= 10.00 AND vendor IN
// ('a', 'b', NULL)) AND (NOT tip IS NULL AND pickup_ts(ms) < ts(us) literal)
// -> SORT id ASC -> RESULT.
struct Q5Params {
  std::int64_t fare_coefficient{1000};  // Decimal(4,2) 10.00
  std::int32_t fare_precision{4};
  std::int32_t fare_scale{2};
  std::string vendor_a{"a"};
  std::string vendor_b{"b"};
  bool null_list_item{true};
  std::int64_t pickup_before_us{1'700'000'000'000'000};
};
struct Q5Program {
  std::uint64_t read{}, filter{}, sort{};
};
inline Q5Program build_q5_comparisons(StageProgramBuilder& b, Q5Params const& p = {}) {
  Q5Program r;
  r.read = b.read(kTrip, kTripRows,
                  trip_fields({trip::kId, trip::kFare, trip::kTip, trip::kPickupTs,
                               trip::kVendor}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const fare_ok = compare(
      b, "core:less_equal", "decimal",
      {b.field_in(r.read, trip::kFare),
       b.literal(decimal(p.fare_precision, p.fare_scale, false), true,
                 signed_bits(p.fare_coefficient))});
  std::vector<std::uint64_t> list{b.field_in(r.read, trip::kVendor),
                                  b.literal_text(p.vendor_a), b.literal_text(p.vendor_b)};
  if (p.null_list_item) list.push_back(b.literal_text("", false));
  auto const vendor_ok = compare(b, "core:in_list", "text_binary", std::move(list));
  auto const tip_present = not_(b, is_null(b, b.field_in(r.read, trip::kTip)));
  auto const early = compare(b, "core:less_than", "timestamp",
                             {b.field_in(r.read, trip::kPickupTs),
                              b.literal(timestamp_us(false), true,
                                        signed_bits(p.pickup_before_us))});
  r.filter = b.filter(r.read, and_(b, and_(b, fare_ok, vendor_ok),
                                   and_(b, tip_present, early)));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.sort = b.sort(r.filter, {{b.field_in(r.filter, trip::kId), false, false}});
  b.result(r.sort);
  return r;
}

// P6: SORT (tip DESC NULLS FIRST, id ASC NULLS LAST) -> LIMIT n -> RESULT.
struct Q6Params {
  std::uint64_t limit{2};  // 0 is valid
};
struct Q6Program {
  std::uint64_t read{}, sort{}, limit{};
};
inline Q6Program build_q6_sort_limit(StageProgramBuilder& b, Q6Params const& p = {}) {
  Q6Program r;
  r.read = b.read(kTrip, kTripRows, trip_fields({trip::kId, trip::kTip}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.sort = b.sort(r.read, {{b.field_in(r.read, trip::kTip), true, true},
                           {b.field_in(r.read, trip::kId), false, false}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.limit = b.limit(r.sort, p.limit);
  b.result(r.limit);
  return r;
}

// P7: zero-or-one relations. READ trip -> LIMIT 1 (ZERO_OR_ONE) -> PROJECT
// [tip] (ZERO_OR_ONE) -> SCALARIZE (SCALAR); READ zone -> LIMIT 0
// (ZERO_OR_ONE, empty) ; CONSTANT_JOIN(trip, empty zone) -> AGGREGATE keyless
// [COUNT_ROWS, SUM(tip)] (SCALAR) ; CONSTANT_JOIN(aggregate, scalar) (SCALAR)
// -> RESULT.
namespace q7 {
inline constexpr std::uint32_t kFirstTip = 41;
inline constexpr std::uint32_t kScalarTip = 42;
inline constexpr std::uint32_t kCount = 43;
inline constexpr std::uint32_t kSumTip = 44;
}
struct Q7Program {
  std::uint64_t trip_read{}, first{}, first_tip{}, scalar{};
  std::uint64_t zone_read{}, empty{}, join{}, aggregate{}, final_join{};
};
inline Q7Program build_q7_zero_or_one(StageProgramBuilder& b) {
  Q7Program r;
  r.trip_read = b.read(kTrip, kTripRows, trip_fields({trip::kId, trip::kTip}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  r.first = b.limit(r.trip_read, 1);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  r.first_tip = b.project(r.first, {b.field_in(r.first, trip::kTip)},
                          {{q7::kFirstTip, "first_tip", float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  r.scalar = b.scalarize(r.first_tip, {q7::kScalarTip, "scalar_tip", float64(true)});
  r.zone_read = b.read(kZone, kZoneRows, zone_fields({zone::kZoneId}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  r.empty = b.limit(r.zone_read, 0);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.join = b.constant_join(r.trip_read, r.empty);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  r.aggregate = b.aggregate(r.join, {},
                            {{AggKind::COUNT_ROWS, 0, int64(false)},
                             {AggKind::SUM, b.field_in(r.join, trip::kTip), float64(true)}},
                            {{q7::kCount, "count", int64(false)},
                             {q7::kSumTip, "sum_tip", float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  r.final_join = b.constant_join(r.aggregate, r.scalar);
  b.result(r.final_join);
  return r;
}

// P8: shared stages (evaluate once): READ zone -> FILTER name = 'Z1' ->
// PROJECT [decode(boundary)] -> SCALARIZE; READ trip; two CONSTANT_JOIN(trip,
// scalar) consumers, one filtering pickup and one dropoff by the predicate,
// each feeding a keyless COUNT; CONSTANT_JOIN(count_a, count_b) -> RESULT.
namespace q8 {
inline constexpr std::uint32_t kZoneGeometry = 30;
inline constexpr std::uint32_t kScalarGeometry = 31;
inline constexpr std::uint32_t kPickupCount = 33;
inline constexpr std::uint32_t kDropoffCount = 34;
}
struct Q8Params {
  std::string zone_name{"Z1"};
  std::string predicate{"spatial:intersects"};
};
struct Q8Program {
  std::uint64_t zone_read{}, zone_filter{}, zone_project{}, scalar{}, trip_read{};
  std::uint64_t pickup_join{}, pickup_filter{}, pickup_count{};
  std::uint64_t dropoff_join{}, dropoff_filter{}, dropoff_count{}, final_join{};
};
inline Q8Program build_q8_shared(StageProgramBuilder& b, Q8Params const& p = {}) {
  Q8Program r;
  r.zone_read = b.read(kZone, kZoneRows,
                       zone_fields({zone::kZoneId, zone::kName, zone::kBoundaryWkb}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.zone_filter = b.filter(
      r.zone_read, compare(b, "core:equal", "text_binary",
                           {b.field_in(r.zone_read, zone::kName), b.literal_text(p.zone_name)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const region =
      geom_from_wkb(b, b.field_in(r.zone_filter, zone::kBoundaryWkb), kRegionFamilies);
  r.zone_project = b.project(r.zone_filter, {region},
                             {{q8::kZoneGeometry, "zone_geometry", b.occurrence_type(region)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  r.scalar = b.scalarize(r.zone_project, {q8::kScalarGeometry, "zone_geometry_scalar",
                                          geometry(kRegionFamilies, true)});
  r.trip_read = b.read(kTrip, kTripRows,
                       trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb}));
  auto side = [&](std::uint32_t wkb, std::uint32_t count_id, char const* name,
                  std::uint64_t& join, std::uint64_t& filtered, std::uint64_t& count) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    join = b.constant_join(r.trip_read, r.scalar);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    filtered = b.filter(
        join, spatial_predicate(b, p.predicate,
                                geom_from_wkb(b, b.field_in(join, wkb), kPointFamily),
                                b.field_in(join, q8::kScalarGeometry)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    count = b.aggregate(filtered, {}, {{AggKind::COUNT_ROWS, 0, int64(false)}},
                        {{count_id, name, int64(false)}});
  };
  side(trip::kPickupWkb, q8::kPickupCount, "pickup_count", r.pickup_join, r.pickup_filter,
       r.pickup_count);
  side(trip::kDropoffWkb, q8::kDropoffCount, "dropoff_count", r.dropoff_join,
       r.dropoff_filter, r.dropoff_count);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  r.final_join = b.constant_join(r.pickup_count, r.dropoff_count);
  b.result(r.final_join);
  return r;
}

// P9: renumbered/swapped field ids. READ trip outputs {10 pickup_wkb (src 2),
// 11 dropoff_wkb (src 3), 12 id (src 1)}; PROJECT mints swapped ids {11 <-
// FIELD 10, 10 <- FIELD 11, 12 <- FIELD 12}; PROJECT [id, ST_X(decode(FIELD
// 11)) (pickup by lineage), ST_Y(decode(FIELD 10)) (dropoff by lineage)].
namespace q9 {
inline constexpr std::uint32_t kReadPickup = 10;
inline constexpr std::uint32_t kReadDropoff = 11;
inline constexpr std::uint32_t kReadId = 12;
inline constexpr std::uint32_t kOutId = 13;
inline constexpr std::uint32_t kOutPickupX = 14;
inline constexpr std::uint32_t kOutDropoffY = 15;
}
struct Q9Program {
  std::uint64_t read{}, swap{}, project{};
  std::uint64_t pickup_decode{};   // decode of FIELD 11 (pickup by lineage)
  std::uint64_t dropoff_decode{};  // decode of FIELD 10 (dropoff by lineage)
};
inline Q9Program build_q9_renumbered(StageProgramBuilder& b) {
  Q9Program r;
  r.read = b.read(kTrip, kTripRows,
                  {{q9::kReadPickup, "pickup_wkb", binary(true), trip::kPickupWkb},
                   {q9::kReadDropoff, "dropoff_wkb", binary(true), trip::kDropoffWkb},
                   {q9::kReadId, "id", int64(false), trip::kId}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.swap = b.project(r.read,
                     {b.field_in(r.read, q9::kReadPickup), b.field_in(r.read, q9::kReadDropoff),
                      b.field_in(r.read, q9::kReadId)},
                     {{q9::kReadDropoff, "pickup_wkb", binary(true)},
                      {q9::kReadPickup, "dropoff_wkb", binary(true)},
                      {q9::kReadId, "id", int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  r.pickup_decode = geom_from_wkb(b, b.field_in(r.swap, q9::kReadDropoff), kPointFamily);
  r.dropoff_decode = geom_from_wkb(b, b.field_in(r.swap, q9::kReadPickup), kPointFamily);
  r.project = b.project(r.swap,
                        {b.field_in(r.swap, q9::kReadId), st_x(b, r.pickup_decode),
                         st_y(b, r.dropoff_decode)},
                        {{q9::kOutId, "id", int64(false)},
                         {q9::kOutPickupX, "pickup_x", float64(true)},
                         {q9::kOutDropoffY, "dropoff_y", float64(true)}});
  b.result(r.project);
  return r;
}

// KNN_JOIN -> [PROJECT (keys, value)] -> AGGREGATE (keys; one aggregate of
// value) -> [PROJECT] -> TOP_K (aggregate, tie keys), one generic stage
// each. With `terms`, the KNN_JOIN carries the REDUCE, BOUND and VALUE terms
// Select derives for this chain (so native admission may choose its group
// bound); without, none (DEFAULT). Returns the TopK relation id; the caller
// adds the RESULT. The value is ST_Distance of the join operands unless
// `argument` names a field of the pairs.
struct KnnTopKSpec final {
  std::uint64_t k{5};
  std::uint64_t limit{5};
  std::uint32_t query_field{};   // the query input's Point WKB field
  std::uint32_t target_field{};  // the target input's region WKB field
  std::vector<std::uint32_t> keys;  // group keys: fields of the pairs
  // TopK keys after the aggregate: (index into `keys`, descending); a
  // descending key sorts NULLS FIRST, an ascending one NULLS LAST. Empty:
  // every key in group order, ascending.
  std::vector<std::pair<std::size_t, bool>> ties;
  bool average_descending{true};
  AggKind aggregate{AggKind::AVG_ORDERED};
  std::optional<std::uint32_t> argument;
  bool pre_project{true};
  enum class Post : std::uint8_t { kNone, kRename, kReorder };
  Post post{Post::kNone};
  bool terms{true};
  std::uint32_t first_output_id{940};
  std::uint32_t nulls{CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY};  // the KNN_JOIN null contract
};

inline std::uint64_t knn_top_k_program(StageProgramBuilder& b, std::uint64_t query,
                                       std::uint64_t target, KnnTopKSpec const& spec) {
  auto const nullable = [](Type type) {
    type.nullable = true;
    return type;
  };
  auto const id = [&](std::uint32_t offset) { return spec.first_output_id + offset; };
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const q = geom_from_wkb(b, b.field_in(query, spec.query_field), kPointFamily);
  auto const t = geom_from_wkb(b, b.field_in(target, spec.target_field), kRegionFamilies);
  auto const pairs = b.knn_join(query, target, q, t, spec.k, spec.nulls);
  std::optional<std::uint64_t> distance_call;
  auto value_over = [&](std::uint64_t relation) {
    if (spec.argument.has_value()) return b.field_in(relation, *spec.argument);
    auto const qd = geom_from_wkb(b, b.field_in(relation, spec.query_field), kPointFamily);
    auto const td = geom_from_wkb(b, b.field_in(relation, spec.target_field), kRegionFamilies);
    distance_call = distance(b, qd, td);
    return *distance_call;
  };
  // Group keys and the aggregated value over the Aggregate's input.
  auto input = pairs;
  std::vector<std::uint64_t> keys;
  std::uint64_t value{};
  if (spec.pre_project) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::uint64_t> items;
    std::vector<FieldSpec> outputs;
    for (std::size_t i = 0; i < spec.keys.size(); ++i) {
      items.push_back(b.field_in(pairs, spec.keys[i]));
      outputs.push_back({id(static_cast<std::uint32_t>(i)), "key", b.occurrence_type(items.back())});
    }
    items.push_back(value_over(pairs));
    outputs.push_back({id(9), "value", b.occurrence_type(items.back())});
    input = b.project(pairs, items, outputs);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    for (std::size_t i = 0; i < spec.keys.size(); ++i) {
      keys.push_back(b.field_in(input, id(static_cast<std::uint32_t>(i))));
    }
    value = b.field_in(input, id(9));
  } else {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    for (auto const key : spec.keys) keys.push_back(b.field_in(pairs, key));
    value = value_over(pairs);
  }
  std::vector<FieldSpec> grouped_fields;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    grouped_fields.push_back({id(10 + static_cast<std::uint32_t>(i)), "key", b.occurrence_type(keys[i])});
  }
  auto const aggregate_type = nullable(b.occurrence_type(value));
  grouped_fields.push_back({id(19), "aggregate", aggregate_type});
  auto const grouped = b.aggregate(input, keys, {{spec.aggregate, value, aggregate_type}},
                                   grouped_fields);
  // Aggregate output ordinal -> the TopK input's field id.
  std::vector<std::uint32_t> field_of(keys.size() + 1);
  for (std::size_t i = 0; i < field_of.size(); ++i) field_of[i] = grouped_fields[i].id;
  auto ordered_input = grouped;
  if (spec.post != KnnTopKSpec::Post::kNone) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::vector<std::size_t> order(field_of.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    if (spec.post == KnnTopKSpec::Post::kReorder) {
      order.assign(1, keys.size());
      for (std::size_t i = keys.size(); i-- > 0;) order.push_back(i);
    }
    std::vector<std::uint64_t> items;
    std::vector<FieldSpec> outputs;
    for (auto const ordinal : order) {
      items.push_back(b.field_in(grouped, grouped_fields[ordinal].id));
      auto const output = id(20 + static_cast<std::uint32_t>(ordinal));
      outputs.push_back({output, "out", grouped_fields[ordinal].type});
      field_of[ordinal] = output;
    }
    ordered_input = b.project(grouped, items, outputs);
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
  std::vector<KeySpec> sort{{b.field_in(ordered_input, field_of[keys.size()]),
                             spec.average_descending, spec.average_descending}};
  if (spec.ties.empty()) {
    for (std::size_t i = 0; i < keys.size(); ++i) {
      sort.push_back({b.field_in(ordered_input, field_of[i]), false, false});
    }
  }
  for (auto const& [key, descending] : spec.ties) {
    sort.push_back({b.field_in(ordered_input, field_of[key]), descending, descending});
  }
  auto const top = b.top_k(ordered_input, sort, spec.limit);
  if (spec.terms) {
    b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, pairs, grouped);
    b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_BOUND, pairs, top);
    if (distance_call.has_value()) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, pairs, *distance_call);
  }
  return top;
}

}
