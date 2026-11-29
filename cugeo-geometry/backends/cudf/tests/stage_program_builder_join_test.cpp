// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the builder tests of the relational joins over PAIRS: SPATIAL_JOIN
// and EQUI_JOIN shapes and refusals, the ORDERED Float8 AVG input-order
// rule over join pairs (KNN_JOIN included), and a LIMIT's row-error scope
// over a join's inputs. Does not own the shared checks
// (stage_program_builder_test_support.hpp) or the fused-region tests.

#include "stage_program_builder_test_support.hpp"

namespace cugeo::geometry::cudf::test::stage_builder_test {

struct JoinShape final {
  std::uint64_t implementation{CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN};
  std::uint64_t output_kind{CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS};
  std::uint64_t join_kind{CUGEO_GEOMETRY_CUDF_JOIN_INNER};
  char const* predicate{"spatial:within"};
  bool region_first{};
  bool zones_left{};
  bool residual{};
  bool literal_region{};    // the region operand is a POLYGON literal
  bool same_side{};         // both operands read the trip input
  bool value_condition{};   // ON t.id = z.zone_id
  bool dwithin{};
  // The AGGREGATE is AVG(tip) under the ORDERED Float8 contract, reading the
  // pairs directly or through a FILTER stage.
  bool ordered_average{};
  bool filter_pairs{};
};

std::uint64_t spatial_condition(sb::StageProgramBuilder& b, JoinShape const& s,
                                std::uint64_t trips, std::uint64_t zones) {
  auto const point = sb::geom_from_wkb(b, b.field_in(trips, sb::trip::kPickupWkb),
                                       sb::kPointFamily);
  std::uint64_t region{};
  if (s.literal_region) {
    region = b.literal_geometry("POLYGON ((2 2, 8 2, 8 8, 2 8, 2 2))");
  } else if (s.same_side) {
    region = sb::geom_from_wkb(b, b.field_in(trips, sb::trip::kDropoffWkb), sb::kPointFamily);
  } else {
    region = sb::geom_from_wkb(b, b.field_in(zones, sb::zone::kBoundaryWkb),
                               sb::kRegionFamilies);
  }
  auto const first = s.region_first ? region : point;
  auto const second = s.region_first ? point : region;
  if (s.dwithin) {
    return sb::dwithin(b, first, second,
                       b.literal(sb::float64(false), true, sb::float_bits(0.5)));
  }
  return sb::spatial_predicate(b, s.predicate, first, second);
}

void build_join_shape(sb::StageProgramBuilder& b, JoinShape const& s) {
  auto const trips =
      b.read(sb::kTrip, sb::kTripRows,
             s.ordered_average
                 ? sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb, sb::trip::kDropoffWkb,
                                    sb::trip::kTip})
                 : sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb,
                                    sb::trip::kDropoffWkb}));
  auto const zones = b.read(sb::kZone, sb::kZoneRows,
                            sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}));
  b.begin_stage(s.implementation, s.output_kind);
  std::uint64_t condition{};
  if (s.value_condition) {
    condition = sb::compare(b, "core:equal", "int64",
                            {b.field_in(trips, sb::trip::kId),
                             b.field_in(zones, sb::zone::kZoneId)});
  } else {
    condition = spatial_condition(b, s, trips, zones);
  }
  if (s.residual) {
    condition = sb::and_(b, condition,
                         sb::compare(b, "core:equal", "int64",
                                     {b.field_in(zones, sb::zone::kZoneId),
                                      b.literal(sb::int64(false), true, 1)}));
  }
  auto joined = s.zones_left ? b.join(zones, trips, condition, s.join_kind)
                             : b.join(trips, zones, condition, s.join_kind);
  if (s.filter_pairs) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    joined = b.filter(joined, sb::compare(b, "core:less_than", "int64",
                                          {b.literal(sb::int64(false), true, 0),
                                           b.field_in(joined, sb::trip::kId)}));
  }
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  if (s.ordered_average) {
    b.result(b.aggregate(joined, {b.field_in(joined, sb::zone::kZoneId)},
                         {{sb::AggKind::AVG_ORDERED, b.field_in(joined, sb::trip::kTip),
                           sb::float64(true)}},
                         {{900, "zone_id", sb::int64(false)}, {901, "avg", sb::float64(true)}}));
    return;
  }
  b.result(b.aggregate(joined, {b.field_in(joined, sb::zone::kZoneId)},
                       {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                       {{900, "zone_id", sb::int64(false)}, {901, "n", sb::int64(false)}}));
}

// An ORDERED Float8 AVG needs a defined input order: SPATIAL_JOIN and
// EQUI_JOIN pairs have none, directly or through a FILTER stage; a Read's
// rows through a FILTER stage have one.
void ordered_average_input_order() {
  for (auto const implementation :
       {std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN}, std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN}}) {
    for (bool const filter_pairs : {false, true}) {
      JoinShape s;
      s.implementation = implementation;
      s.value_condition = implementation == CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN;
      s.filter_pairs = filter_pairs;
      {
        sb::StageProgramBuilder b;
        build_join_shape(b, s);
        (void)accept("tolerance AVG over pairs", b.finish());
      }
      s.ordered_average = true;
      sb::StageProgramBuilder b;
      build_join_shape(b, s);
      auto const name = std::string{"ordered AVG over "} +
                        (s.value_condition ? "EQUI_JOIN" : "SPATIAL_JOIN") +
                        (filter_pairs ? " pairs through a FILTER" : " pairs");
      reject(name.c_str(), b.finish(), CUGEO_GEOMETRY_CUDF_SUCCESS,
             "ordered Float8 AVG needs a defined input order");
    }
  }
  sb::StageProgramBuilder b;
  auto const read = b.read(sb::kTrip, sb::kTripRows,
                           sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const kept = b.filter(read, sb::compare(b, "core:less_than", "int64",
                                               {b.literal(sb::int64(false), true, 0),
                                                b.field_in(read, sb::trip::kId)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  b.result(b.aggregate(kept, {b.field_in(kept, sb::trip::kId)},
                       {{sb::AggKind::AVG_ORDERED, b.field_in(kept, sb::trip::kTip),
                         sb::float64(true)}},
                       {{900, "id", sb::int64(false)}, {901, "avg", sb::float64(true)}}));
  auto const plan = accept("ordered AVG over a Read through a FILTER", b.finish());
  CHECK(plan.has_value() && plan->aggregates().size() == 1 && plan->aggregates()[0].ordered);

  // SORT, TOP_K and LIMIT keep a defined order (sorted with ties by row
  // identity, or a prefix) when their input has one; so does a
  // CONSTANT_JOIN's row side. The same stages over SPATIAL_JOIN pairs do not.
  enum class Over : std::uint8_t { kSort, kTopK, kLimit, kConstantJoin };
  struct Shape final {
    char const* name;
    Over over;
    bool pairs;
  };
  for (auto const& shape : {Shape{"ordered AVG over a sorted Read", Over::kSort, false},
                            Shape{"ordered AVG over a top-k Read", Over::kTopK, false},
                            Shape{"ordered AVG over a Read's LIMIT", Over::kLimit, false},
                            Shape{"ordered AVG over a CONSTANT_JOIN's Read row side",
                                  Over::kConstantJoin, false},
                            Shape{"ordered AVG over sorted SPATIAL_JOIN pairs", Over::kSort, true},
                            Shape{"ordered AVG over a LIMIT of SPATIAL_JOIN pairs", Over::kLimit,
                                  true},
                            Shape{"ordered AVG over a CONSTANT_JOIN of SPATIAL_JOIN pairs",
                                  Over::kConstantJoin, true}}) {
    sb::StageProgramBuilder b;
    std::uint64_t rows{};
    if (shape.pairs) {
      auto const trips = b.read(sb::kTrip, sb::kTripRows,
                                sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb,
                                                 sb::trip::kTip}));
      auto const zones = b.read(sb::kZone, sb::kZoneRows,
                                sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      rows = b.join(trips, zones, spatial_condition(b, JoinShape{}, trips, zones),
                    CUGEO_GEOMETRY_CUDF_JOIN_INNER);
    } else {
      rows = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    }
    switch (shape.over) {
      case Over::kSort:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.sort(rows, {{b.field_in(rows, sb::trip::kId), true, true}});
        break;
      case Over::kTopK:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        rows = b.top_k(rows, {{b.field_in(rows, sb::trip::kId), true, true}}, 5);
        break;
      case Over::kLimit:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.limit(rows, 5);
        break;
      case Over::kConstantJoin: {
        auto const zones = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({sb::zone::kName}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        auto const count = b.aggregate(zones, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                       {{950, "zones", sb::int64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        rows = b.constant_join(count, rows);
        break;
      }
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(rows, {b.field_in(rows, sb::trip::kId)},
                         {{sb::AggKind::AVG_ORDERED, b.field_in(rows, sb::trip::kTip),
                           sb::float64(true)}},
                         {{900, "id", sb::int64(false)}, {901, "avg", sb::float64(true)}}));
    if (shape.pairs) {
      reject(shape.name, b.finish(), CUGEO_GEOMETRY_CUDF_SUCCESS,
             "ordered Float8 AVG needs a defined input order");
    } else {
      auto const accepted = accept(shape.name, b.finish());
      CHECK(accepted.has_value() && !accepted->aggregates().empty() &&
            accepted->aggregates().back().ordered);
    }
  }
}

// ORDERED over fixed-k KNN_JOIN pairs follows the pair order, defined only
// when both join inputs have a defined order (the query side orders the
// pairs, the target side's rows break distance ties): a Read, a sorted or
// top-k Read, or an upstream fixed-k KNN_JOIN's pairs (a chained join) is admitted
// on either side; SPATIAL_JOIN pairs on either side, or a top-k of them, are
// refused.
void ordered_average_over_knn() {
  enum class Side : std::uint8_t { kRead, kSorted, kTopK, kSpatialJoin, kSortedJoin, kKnn };
  struct Shape final {
    char const* name;
    Side query;
    Side target;
    bool accepted;
  };
  for (auto const& shape :
       {Shape{"ordered AVG over KNN pairs of two Reads", Side::kRead, Side::kRead, true},
        Shape{"ordered AVG over KNN pairs of a sorted query", Side::kSorted, Side::kRead, true},
        Shape{"ordered AVG over KNN pairs of a sorted target", Side::kRead, Side::kSorted, true},
        Shape{"ordered AVG over KNN pairs of a top-k target", Side::kRead, Side::kTopK, true},
        Shape{"ordered AVG over chained KNN pairs", Side::kKnn, Side::kRead, true},
        Shape{"ordered AVG over KNN pairs of SPATIAL_JOIN pairs", Side::kSpatialJoin,
              Side::kRead, false},
        Shape{"ordered AVG over KNN pairs of a sorted SPATIAL_JOIN", Side::kSortedJoin,
              Side::kRead, false},
        Shape{"ordered AVG over KNN pairs of a SPATIAL_JOIN target", Side::kRead,
              Side::kSpatialJoin, false}}) {
    sb::StageProgramBuilder b;
    auto query = b.read(sb::kTrip, sb::kTripRows,
                        sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    auto target = b.read(sb::kZone, sb::kZoneRows,
                         sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}));
    auto const region_of = [&](std::uint64_t relation) {
      return sb::geom_from_wkb(b, b.field_in(relation, sb::zone::kBoundaryWkb),
                               sb::kRegionFamilies);
    };
    auto const point_of = [&](std::uint64_t relation) {
      return sb::geom_from_wkb(b, b.field_in(relation, sb::trip::kPickupWkb), sb::kPointFamily);
    };
    // Point rows derived from trips: the pairs of a join with zones,
    // projected back to the trip fields.
    auto const trip_pairs = [&](std::uint64_t rows, bool knn) {
      auto const zones = b.read(sb::kZone, sb::kZoneRows,
                                sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}));
      std::uint64_t joined{};
      if (knn) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        joined = b.knn_join(rows, zones, point_of(rows), region_of(zones), 2);
      } else {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        joined = b.join(rows, zones,
                        sb::spatial_predicate(b, "spatial:within", point_of(rows),
                                              region_of(zones)),
                        CUGEO_GEOMETRY_CUDF_JOIN_INNER);
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      return b.project(joined, {b.field_in(joined, sb::trip::kId),
                                b.field_in(joined, sb::trip::kPickupWkb)},
                       sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    };
    switch (shape.query) {
      case Side::kSorted:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        query = b.sort(query, {{b.field_in(query, sb::trip::kId), true, true}});
        break;
      case Side::kSpatialJoin:
        query = trip_pairs(query, false);
        break;
      case Side::kSortedJoin:
        query = trip_pairs(query, false);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        query = b.top_k(query, {{b.field_in(query, sb::trip::kId), false, false}}, 10);
        break;
      case Side::kKnn:
        query = trip_pairs(query, true);
        break;
      default:
        break;
    }
    switch (shape.target) {
      case Side::kSorted:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        target = b.sort(target, {{b.field_in(target, sb::zone::kZoneId), true, true}});
        break;
      case Side::kTopK:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        target = b.top_k(target, {{b.field_in(target, sb::zone::kZoneId), true, true}}, 3);
        break;
      case Side::kSpatialJoin: {
        // Zones once per trip within them (a breaker over the pairs keeps
        // the target resident): repeated target rows in pair order.
        auto const trips = b.read(sb::kTrip, sb::kTripRows,
                                  sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
        auto const joined = b.join(target, trips,
                                   sb::spatial_predicate(b, "spatial:within", point_of(trips),
                                                         region_of(target)),
                                   CUGEO_GEOMETRY_CUDF_JOIN_INNER);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        target = b.project(joined, {b.field_in(joined, sb::zone::kZoneId),
                                    b.field_in(joined, sb::zone::kBoundaryWkb)},
                           sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}));
        break;
      }
      default:
        break;
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const pairs = b.knn_join(query, target, point_of(query), region_of(target), 3);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const d = sb::distance(b, point_of(pairs), region_of(pairs));
    auto const projected =
        b.project(pairs, {b.field_in(pairs, sb::trip::kId), d},
                  {{900, "id", sb::int64(false)}, {901, "d", b.occurrence_type(d)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(projected, {b.field_in(projected, 900)},
                         {{sb::AggKind::AVG_ORDERED, b.field_in(projected, 901),
                           sb::float64(true)}},
                         {{902, "id", sb::int64(false)}, {903, "avg", sb::float64(true)}}));
    if (shape.accepted) {
      auto const plan = accept(shape.name, b.finish());
      CHECK(plan.has_value() && plan->aggregates().size() == 1 && plan->aggregates()[0].ordered);
    } else {
      reject(shape.name, b.finish(), CUGEO_GEOMETRY_CUDF_SUCCESS,
             "ordered Float8 AVG needs a defined input order");
    }
  }
}

// contracts/knn-join.md, "Distance binding": a later ST_Distance of the KNN
// join's two operands, in either order, reads the join's distance only where
// a VALUE term binds it, through a FILTER and a PROJECT; without the term it
// is evaluated. A VALUE term whose call reads other operands is a false
// claim: CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT.
void knn_distance_value_binding() {
  enum class Operand { kPickup, kDropoff, kZone };
  struct Case final {
    char const* name;
    Operand left;
    Operand right;
    bool term;
    cugeo_geometry_cudf_status status;
  };
  for (auto const& c : {Case{"zone, pickup", Operand::kZone, Operand::kPickup, true, CUGEO_GEOMETRY_CUDF_SUCCESS},
                        Case{"pickup, zone", Operand::kPickup, Operand::kZone, true, CUGEO_GEOMETRY_CUDF_SUCCESS},
                        Case{"no term", Operand::kZone, Operand::kPickup, false, CUGEO_GEOMETRY_CUDF_SUCCESS},
                        Case{"pickup, pickup", Operand::kPickup, Operand::kPickup, true,
                             CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
                        Case{"zone, zone", Operand::kZone, Operand::kZone, true,
                             CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT},
                        Case{"dropoff, zone", Operand::kDropoff, Operand::kZone, true,
                             CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT}}) {
    sb::StageProgramBuilder b;
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb,
                                               sb::trip::kDropoffWkb}));
    auto const zones = b.read(sb::kZone, sb::kZoneRows,
                              sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}));
    auto const operand = [&](std::uint64_t relation, Operand which) {
      if (which == Operand::kZone) {
        return sb::geom_from_wkb(b, b.field_in(relation, sb::zone::kBoundaryWkb),
                                 sb::kRegionFamilies);
      }
      return sb::geom_from_wkb(
          b, b.field_in(relation, which == Operand::kPickup ? sb::trip::kPickupWkb
                                                             : sb::trip::kDropoffWkb),
          sb::kPointFamily);
    };
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const pairs = b.knn_join(trips, zones, operand(trips, Operand::kPickup),
                                  operand(zones, Operand::kZone), 2);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(pairs, sb::compare(b, "core:less_than", "int64",
        {b.literal(sb::int64(false), true, 0), b.field_in(pairs, sb::zone::kZoneId)}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const d = sb::distance(b, operand(kept, c.left), operand(kept, c.right));
    if (c.term) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, pairs, d);
    b.result(b.project(kept, {b.field_in(kept, sb::trip::kId), d},
                       {{990, "id", sb::int64(false)}, {991, "d", b.occurrence_type(d)}}));
    auto const& descriptor = b.finish();
    std::optional<st::StagePlan> plan;
    auto const staged = run([&] { plan.emplace(descriptor); });
    report(c.name, "StagePlan", staged);
    CHECK(staged.status == c.status);
    if (!plan.has_value()) continue;
    std::size_t join = st::kNone;
    for (std::size_t r = 0; r < plan->relations().size(); ++r) {
      if (plan->relations()[r].kind == st::RelKind::kJoin) join = r;
    }
    auto const distance = std::find_if(plan->expressions().begin(), plan->expressions().end(),
                                       [](auto const& e) {
      return e.kind == st::ExprKind::kCall && e.call == st::Call::kDistance;
    });
    CHECK(join != st::kNone && distance != plan->expressions().end() &&
          distance->knn_join == (c.term ? join : st::kNone));
  }
  // A call's operands, not the KNN join's: ST_Within is not symmetric, so
  // ST_Within(zone, pickup) does not re-read ST_Within(pickup, zone).
  for (auto const swapped : {false, true}) {
    sb::StageProgramBuilder b;
    auto const trips =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    auto const point_of = [&](std::uint64_t relation) {
      return sb::geom_from_wkb(b, b.field_in(relation, sb::trip::kPickupWkb), sb::kPointFamily);
    };
    auto const zone = [&] {
      return b.literal_geometry("POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))");
    };
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const within = sb::spatial_predicate(b, "spatial:within", point_of(trips), zone());
    auto const kept = b.filter(trips, within);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const again = swapped ? sb::spatial_predicate(b, "spatial:within", zone(), point_of(kept))
                               : sb::spatial_predicate(b, "spatial:within", point_of(kept), zone());
    b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, within, again);
    b.result(b.project(kept, {b.field_in(kept, sb::trip::kId), again},
                       {{992, "id", sb::int64(false)}, {993, "w", b.occurrence_type(again)}}));
    auto const staged = run([&] { st::StagePlan plan(b.finish()); });
    report(swapped ? "Within swapped" : "Within", "StagePlan", staged);
    CHECK(staged.status == (swapped ? CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT : CUGEO_GEOMETRY_CUDF_SUCCESS));
  }
}

// contracts/carried-geometry.md, "A FILTER's ST_DWithin distance, handed to
// ST_Distance": a VALUE term from a FILTER's top-level ST_DWithin conjunct to
// a later ST_Distance of its two operands, either order, binds the call to
// the FILTER and the FILTER stage runs POINT_METRIC_SCAN; without the term,
// or under OR, the call is unbound and the FILTER runs DEFAULT. A term whose
// call reads another operand or another constant is a false claim:
// CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT.
void dwithin_distance_value_binding() {
  enum class Operand { kPickup, kDropoff, kCenter, kOther };
  struct Case final {
    char const* name;
    Operand left;
    Operand right;
    bool term;
    bool disjunct;
    cugeo_geometry_cudf_status status;
    bool bound;
  };
  for (auto const& c :
       {Case{"pickup, center", Operand::kPickup, Operand::kCenter, true, false, CUGEO_GEOMETRY_CUDF_SUCCESS, true},
        Case{"center, pickup", Operand::kCenter, Operand::kPickup, true, false, CUGEO_GEOMETRY_CUDF_SUCCESS, true},
        Case{"no term", Operand::kPickup, Operand::kCenter, false, false, CUGEO_GEOMETRY_CUDF_SUCCESS, false},
        Case{"under OR", Operand::kPickup, Operand::kCenter, true, true, CUGEO_GEOMETRY_CUDF_SUCCESS, false},
        Case{"dropoff, center", Operand::kDropoff, Operand::kCenter, true, false,
             CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, false},
        Case{"pickup, other", Operand::kPickup, Operand::kOther, true, false,
             CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, false}}) {
    sb::StageProgramBuilder b;
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb,
                                               sb::trip::kDropoffWkb, sb::trip::kTip}));
    auto const operand = [&](std::uint64_t relation, Operand which) {
      switch (which) {
        case Operand::kCenter: return b.literal_geometry("POINT (5 5)");
        case Operand::kOther: return b.literal_geometry("POINT (6 5)");
        default:
          return sb::geom_from_wkb(
              b, b.field_in(relation, which == Operand::kPickup ? sb::trip::kPickupWkb
                                                                 : sb::trip::kDropoffWkb),
              sb::kPointFamily);
      }
    };
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const within =
        sb::dwithin(b, operand(trips, Operand::kPickup), operand(trips, Operand::kCenter),
                    b.literal(sb::float64(false), true, sb::float_bits(3.0)));
    auto const tipped = sb::compare(b, "core:less_than", "float64",
                                    {b.literal(sb::float64(false), true, sb::float_bits(0.0)),
                                     b.field_in(trips, sb::trip::kTip)});
    auto const kept =
        b.filter(trips, c.disjunct ? sb::or_(b, within, tipped) : sb::and_(b, within, tipped));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const d = sb::distance(b, operand(kept, c.left), operand(kept, c.right));
    if (c.term) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, within, d);
    b.result(b.project(kept, {b.field_in(kept, sb::trip::kId), d},
                       {{994, "id", sb::int64(false)}, {995, "d", b.occurrence_type(d)}}));
    auto const& descriptor = b.finish();
    std::optional<st::StagePlan> plan;
    auto const staged = run([&] { plan.emplace(descriptor); });
    report(c.name, "StagePlan", staged);
    CHECK(staged.status == c.status);
    if (!plan.has_value()) continue;
    std::size_t filter = st::kNone;
    for (std::size_t r = 0; r < plan->relations().size(); ++r) {
      if (plan->relations()[r].kind == st::RelKind::kFilter) filter = r;
    }
    auto const distance = std::find_if(plan->expressions().begin(), plan->expressions().end(),
                                       [](auto const& e) {
      return e.kind == st::ExprKind::kCall && e.call == st::Call::kDistance;
    });
    CHECK(filter != st::kNone && distance != plan->expressions().end() &&
          distance->dwithin_filter == (c.bound ? filter : st::kNone) &&
          (plan->relations()[filter].distance_conjunct != st::kNone) == c.bound);
    auto const& strategy = plan->strategy(plan->relations()[filter].stage);
    CHECK(strategy.strategy ==
          (c.bound ? st::Strategy::kPointMetricScan : st::Strategy::kDefault));
  }
}

void spatial_joins() {
  // Accepted: both input orders x both SQL operand orders, and DWithin.
  for (bool zones_left : {false, true}) {
    for (bool region_first : {false, true}) {
      JoinShape s;
      s.zones_left = zones_left;
      s.region_first = region_first;
      s.predicate = region_first ? "spatial:contains" : "spatial:within";
      sb::StageProgramBuilder b;
      build_join_shape(b, s);
      auto const plan = accept("SJ accepted", b.finish());
      if (!plan) continue;
      CHECK(plan->stages()[2].implementation == CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN);
      auto const& region = plan->spatial_join(2);
      CHECK(region.predicate == (region_first ? st::Call::kContains : st::Call::kWithin));
      // The Point operand reads the trip input, wherever it sits.
      auto const point_operand = region_first ? 1 : 0;
      CHECK(region.operand_reads_left[point_operand] == !zones_left);
      CHECK(region.operand_reads_left[1 - point_operand] == zones_left);
      CHECK(region.left_fields == (zones_left ? 2u : 3u));
      CHECK(region.radius == st::kNone);
      // Stream contract (classify_stages, CPU only): resident, or with the
      // Point side streamed. Which side is the region is observed at run
      // time, so streaming the zones is not refused here.
      auto const& descriptor = b.finish();
      CHECK(admit_stream(descriptor, *plan, nullptr).status == CUGEO_GEOMETRY_CUDF_SUCCESS);
      CHECK(admit_stream(descriptor, *plan, sb::kTrip).status == CUGEO_GEOMETRY_CUDF_SUCCESS);
    }
  }
  {
    JoinShape s;
    s.dwithin = true;
    sb::StageProgramBuilder b;
    build_join_shape(b, s);
    auto const plan = accept("SJ dwithin", b.finish());
    if (plan) CHECK(plan->spatial_join(2).radius != st::kNone);
  }
  {
    JoinShape s;
    s.residual = true;
    sb::StageProgramBuilder b;
    build_join_shape(b, s);
    auto const plan = accept("SJ residual AND", b.finish());
    if (plan) {
      auto const& region = plan->spatial_join(2);
      CHECK(region.predicate == st::Call::kWithin);
      CHECK(region.residuals.size() == 1);
    }
  }
  // PAIRS only for SPATIAL_JOIN; SPATIAL_JOIN only with PAIRS.
  {
    JoinShape s;
    s.output_kind = CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
    sb::StageProgramBuilder b;
    build_join_shape(b, s);
    reject("SJ output ROWS", b.finish(), std::nullopt, "stage output kind");
  }
  for (auto const implementation :
       {std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_FILTER}, std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_PROJECT},
        std::uint64_t{CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE}}) {
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId}));
    b.begin_stage(implementation, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    std::uint64_t out{};
    auto const id = b.field_in(read, sb::trip::kId);
    if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_FILTER) {
      out = b.filter(read, sb::compare(b, "core:less_than", "int64",
                                       {id, b.literal(sb::int64(false), true, 0)}));
    } else if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_PROJECT) {
      out = b.project(read, {id}, {{40, "id", sb::int64(false)}});
    } else {
      out = b.aggregate(read, {id}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                        {{40, "id", sb::int64(false)}, {41, "n", sb::int64(false)}});
    }
    b.result(out);
    reject("SJ PAIRS elsewhere", b.finish(), std::nullopt, "stage output kind");
  }
  // Outside the executable domain.
  struct Refusal final {
    char const* name;
    JoinShape shape;
    char const* reason;
  };
  {
    JoinShape left;
    left.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
    left.zones_left = true;  // zone LEFT JOIN trip: the zone key stays non-null
    sb::StageProgramBuilder b;
    build_join_shape(b, left);
    auto const plan = accept("SJ LEFT", b.finish());
    CHECK(plan.has_value());
    if (plan.has_value()) {
      auto const& region = plan->spatial_join(2);
      auto const& join = plan->relations()[region.join];
      auto const fields = plan->fields_of(region.join);
      CHECK(region.left_join && join.left_join);
      auto const left_fields = plan->relations()[join.input].field_count;
      for (std::size_t i = 0; i < fields.size(); ++i) {
        if (i >= left_fields) CHECK(fields[i].type.nullable);
      }
    }
  }
  // Inside a LEFT join's ON a right field has its input's (non-null)
  // type; over the join's output it is null-extended, so an ON expression
  // must never be reused over the join's output with its ON typing. The
  // expression memo keys builds by ON-ness (a reuse fails "a LEFT join's ON
  // expression is shared outside the ON"). Today a SPATIAL_JOIN stage holds
  // only the join and an expression must live in its consumer's stage, so a
  // FILTER / PROJECT / AGGREGATE reusing an ON op is refused one step
  // earlier; the memo key is what keeps a fused region (a join and its
  // Aggregate in one stage) from reaching the bypass. The same FILTER
  // written with its own (nullable) ops is accepted.
  for (bool const reuse : {false, true}) {
    sb::StageProgramBuilder b;
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    auto const zones = b.read(sb::kZone, sb::kZoneRows,
                              sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const below = [&b](std::uint64_t id) {
      return sb::compare(b, "core:less_than", "int64",
                         {id, b.literal(sb::int64(false), true, 1020)});
    };
    auto const in_on = below(b.field_in(trips, sb::trip::kId));
    JoinShape shape;
    shape.zones_left = true;
    auto const joined = b.join(zones, trips,
                               sb::and_(b, spatial_condition(b, shape, trips, zones), in_on),
                               CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(joined, reuse ? in_on : below(b.field_in(joined, sb::trip::kId)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(kept, {b.field_in(kept, sb::zone::kZoneId)},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{900, "zone_id", sb::int64(false)}, {901, "n", sb::int64(false)}}));
    if (reuse) {
      reject("SJ LEFT ON expression reused by a FILTER", b.finish(), std::nullopt,
             "an expression must live in its consumer's stage");
    } else {
      (void)accept("SJ LEFT FILTER with its own ops", b.finish());
    }
  }
  JoinShape literal;
  literal.literal_region = true;
  JoinShape same_side;
  same_side.same_side = true;
  JoinShape value;
  value.value_condition = true;
  JoinShape full;
  full.join_kind = CUGEO_GEOMETRY_CUDF_JOIN_FULL;
  for (auto const& refusal :
       {Refusal{"SJ FULL", full, "only INNER, LEFT, SEMI and ANTI spatial joins are executable"},
        // No conjunct is a spatial predicate between the two join inputs.
        Refusal{"SJ literal region", literal, "per-row operands read one join input each"},
        Refusal{"SJ same side", same_side, "per-row operands read one join input each"},
        Refusal{"SJ value condition", value, "needs a Point/region spatial predicate"}}) {
    sb::StageProgramBuilder b;
    build_join_shape(b, refusal.shape);
    reject(refusal.name, b.finish(), std::nullopt, refusal.reason);
  }
}

// A right field its input projects from a literal holds one value for
// every row of that input, so a LEFT join's ON, which reads the pair's
// values, sees it constant and may buffer by it (ST_Buffer needs a distance
// constant over the rows); over the join's output the null-extended rows
// hold NULL, so the field varies by row.
void left_join_on_constant_right_field() {
  sb::StageProgramBuilder b;
  auto const trips = b.read(sb::kTrip, sb::kTripRows,
                            sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
  auto const zones = b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({sb::zone::kZoneId}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const radii =
      b.project(zones,
                {b.field_in(zones, sb::zone::kZoneId),
                 b.literal(sb::float64(false), true, sb::float_bits(1.0))},
                {{30, "zone_id", sb::int64(false)}, {31, "d", sb::float64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const key = sb::compare(b, "core:equal", "int64",
                               {b.field_in(trips, sb::trip::kId), b.field_in(radii, 30)});
  auto const buffered = b.call(
      "spatial:buffer", "geometry_float64",
      {sb::geom_from_wkb(b, b.field_in(trips, sb::trip::kPickupWkb), sb::kPointFamily),
       b.field_in(radii, 31)},
      sb::geometry(sb::kRegionFamilies, true));
  auto const covers = sb::compare(
      b, "core:less_than", "float64",
      {b.literal(sb::float64(false), true, sb::float_bits(0.0)),
       b.call("spatial:area", "geometry", {buffered}, sb::float64(true))});
  auto const joined = b.join(trips, radii, sb::and_(b, key, covers), CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.project(joined, {b.field_in(joined, sb::trip::kId), b.field_in(joined, 31)},
                     {{40, "id", sb::int64(false)}, {41, "d", sb::float64(true)}}));
  auto const plan = accept("LEFT ON buffers by a constant right field", b.finish());
  CHECK(plan.has_value());
  if (!plan.has_value()) return;
  auto const relations = plan->relations();
  auto const join = std::find_if(relations.begin(), relations.end(),
                                 [](st::Relation const& r) { return r.left_join; });
  CHECK(join != relations.end());
  if (join == relations.end()) return;
  auto const right = plan->fields_of(join->right);
  auto const output = plan->fields_of(static_cast<std::size_t>(join - relations.begin()));
  CHECK(right.size() == 2 && right[1].constant);
  CHECK(output.size() == 4 && !output[3].constant && output[3].type.nullable);
}

// A LIMIT's row-error scope (contracts/limit.md) over a pair join: both
// inputs of an INNER or SEMI join, only the preserved input of a LEFT or
// ANTI join.
void limit_row_error_join_scopes() {
  for (std::uint64_t const kind : {std::uint64_t{CUGEO_GEOMETRY_CUDF_JOIN_INNER}, std::uint64_t{CUGEO_GEOMETRY_CUDF_JOIN_SEMI},
                                   std::uint64_t{CUGEO_GEOMETRY_CUDF_JOIN_LEFT}, std::uint64_t{CUGEO_GEOMETRY_CUDF_JOIN_ANTI}}) {
    sb::StageProgramBuilder b;
    auto const trips = b.read(sb::kTrip, sb::kTripRows,
                              sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    auto const zones = b.read(sb::kZone, sb::kZoneRows,
                              sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const joined =
        b.join(trips, zones, spatial_condition(b, JoinShape{}, trips, zones), kind);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const limited = b.limit(joined, 3);
    b.result(limited);
    auto const plan = accept("RE pair join under a LIMIT", b.finish());
    if (!plan) continue;
    auto const& relations = plan->relations();
    auto const limit = rel(*plan, limited);
    auto const both = kind == CUGEO_GEOMETRY_CUDF_JOIN_INNER || kind == CUGEO_GEOMETRY_CUDF_JOIN_SEMI;
    CHECK(relations[rel(*plan, joined)].row_error_limit == limit);
    CHECK(relations[rel(*plan, trips)].row_error_limit == limit);
    CHECK(relations[rel(*plan, zones)].row_error_limit == (both ? limit : st::kNone));
  }
}

}
