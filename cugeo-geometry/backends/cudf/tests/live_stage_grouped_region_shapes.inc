// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The grouped point-region program shapes shared by the region reduction
// tests (live_stage_grouped_region_test.cpp, live_stage_partitioned_region_test.cpp):
// the predicate forms, Point and region inputs, keys, aggregates and tails,
// SPATIAL_JOIN + AGGREGATE with the join's REDUCE term (the region reduction
// strategy) and without it (its DEFAULT twin), and the keyed / nullable zone
// tables. Included inside each test's anonymous namespace, after
// live_stage_support.hpp and live_stage_join_support.hpp.
constexpr std::uint32_t kGraZone = 970;
constexpr std::uint32_t kGraName = 971;
constexpr std::uint32_t kGraRows = 972;
constexpr std::uint32_t kGraFirst = 973;  // the aggregates after COUNT(*): 973...

// The predicate of the join, written as SQL writes it.
struct Form final {
  char const* oracle;
  char const* predicate;  // nullptr: DWithin
  bool region_first;      // SQL operand 0 is the zone boundary
  double radius{};
};

constexpr Form kWithin{"gra_within", "spatial:within", false};
constexpr Form kForms[] = {
    kWithin,
    {"gra_contains", "spatial:contains", true},
    {"gra_intersects", "spatial:intersects", false},
    {"gra_intersects_rp", "spatial:intersects", true},
    {"gra_covers", "spatial:covers", true},
    {"gra_covered_by", "spatial:covered_by", false},
    {"gra_dwithin", nullptr, false, 0.5},
    {"gra_dwithin_rp", nullptr, true, 1.25},
};

enum class Regions : std::uint8_t { kZone, kZoneN, kZoneK, kPrefilter };
enum class Points : std::uint8_t { kAll, kSparse, kEmpty, kTopK };
// kQuotient: the one key `100 / (zone_id - key_zero)` (int8).
enum class Keys : std::uint8_t { kId, kIdName, kName, kNone, kQuotient };
// kNone: no aggregate (an AGGREGATE of keys only).
enum class Aggregates : std::uint8_t { kExact, kCount, kBig, kFloat, kNone };
enum class Tail : std::uint8_t { kNone, kById, kByCountDesc, kTop3 };

struct Shape final {
  Form form{kWithin};
  bool zones_left{};
  std::uint64_t join_kind{CUGEO_GEOMETRY_CUDF_JOIN_INNER};
  Regions regions{Regions::kZone};
  Points points{Points::kAll};
  Keys keys{Keys::kId};
  std::int64_t key_zero{};
  Aggregates aggregates{Aggregates::kExact};
  Tail tail{Tail::kNone};
  char const* oracle{};  // defaults to form.oracle
};

char const* oracle_of(Shape const& s) { return s.oracle != nullptr ? s.oracle : s.form.oracle; }

std::uint64_t trip_reads(StageProgramBuilder& b) {
  std::vector<sb::FieldSpec> fields;
  for (auto const id : {trip::kId, trip::kPickupWkb, trip::kFare, trip::kTip, trip::kPassengers,
                        trip::kPickupTsUs, trip::kDropoffTs, trip::kBig}) {
    fields.push_back(sb::trip_field(id));
  }
  return b.read(sb::kTrip, sb::kTripRows, fields);
}

std::uint64_t int64_literal(StageProgramBuilder& b, std::int64_t value) {
  return b.literal(sb::int64(false), true, sb::signed_bits(value));
}

std::uint64_t point_input(StageProgramBuilder& b, Points points) {
  auto const trips = trip_reads(b);
  switch (points) {
    case Points::kAll:
      return trips;
    case Points::kSparse:
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      return b.filter(trips, sb::compare(b, "core:less_than", "int32",
                                         {b.literal(sb::int32(false), true, 2),
                                          b.field_in(trips, trip::kPassengers)}));
    case Points::kEmpty:
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      return b.filter(trips, sb::compare(b, "core:less_than", "int64",
                                         {b.field_in(trips, trip::kId), int64_literal(b, 0)}));
    case Points::kTopK:
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      return b.top_k(trips,
                     {{b.field_in(trips, trip::kTip), true, true},
                      {b.field_in(trips, trip::kId), false, false}},
                     20);
  }
  return trips;
}

std::uint64_t region_input(StageProgramBuilder& b, Regions regions) {
  auto const nullable = regions == Regions::kZoneK;
  auto const zones =
      b.read(sb::kZone, sb::kZoneRows,
             {{zone::kZoneId, "zone_id", sb::int64(nullable)},
              {zone::kName, "name", sb::text(nullable)},
              {zone::kBoundaryWkb, "boundary_wkb", sb::binary(regions == Regions::kZoneN)}});
  if (regions != Regions::kPrefilter) return zones;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  return b.filter(zones, sb::spatial_predicate(b, "spatial:intersects",
                                               b.literal_geometry(kQ3Literal),
                                               boundary_of(b, zones)));
}

// The aggregates of `joined` and their output fields (after the keys).
void aggregates_of(StageProgramBuilder& b, std::uint64_t joined, Aggregates kind,
                   std::vector<sb::AggSpec>& aggregates, std::vector<sb::FieldSpec>& outputs) {
  if (kind == Aggregates::kNone) return;
  auto next = kGraFirst;
  auto const add = [&](sb::AggKind agg, std::uint64_t argument, sb::Type type) {
    aggregates.push_back({agg, argument, type});
    outputs.push_back({next++, "a", type});
  };
  add(sb::AggKind::COUNT_ROWS, 0, sb::int64(false));
  outputs.back().id = kGraRows;
  --next;
  switch (kind) {
    case Aggregates::kExact: {
      auto const ride = sb::subtract_timestamp(b, b.field_in(joined, trip::kDropoffTs),
                                               b.field_in(joined, trip::kPickupTsUs));
      add(sb::AggKind::COUNT_VALID, b.field_in(joined, trip::kId), sb::int64(false));
      add(sb::AggKind::COUNT_VALID, b.field_in(joined, trip::kFare), sb::int64(false));
      add(sb::AggKind::SUM, b.field_in(joined, trip::kPassengers), sb::int64(true));
      add(sb::AggKind::SUM, b.field_in(joined, trip::kFare), sb::decimal(38, 2, true));
      add(sb::AggKind::AVG, b.field_in(joined, trip::kFare), sb::numeric(true));
      add(sb::AggKind::AVG, ride, sb::duration_us(true));
      break;
    }
    case Aggregates::kCount:
    case Aggregates::kNone:
      break;
    case Aggregates::kBig:
      add(sb::AggKind::SUM, b.field_in(joined, trip::kBig), sb::decimal(38, 0, true));
      break;
    case Aggregates::kFloat:
      add(sb::AggKind::AVG, b.field_in(joined, trip::kTip), sb::float64(true));
      add(sb::AggKind::SUM, b.field_in(joined, trip::kTip), sb::float64(true));
      break;
  }
}

std::uint64_t predicate_of(StageProgramBuilder& b, Form const& form, std::uint64_t point,
                           std::uint64_t region) {
  auto const first = form.region_first ? region : point;
  auto const second = form.region_first ? point : region;
  if (form.predicate == nullptr) return sb::dwithin(b, first, second, radius(b, form.radius));
  return sb::spatial_predicate(b, form.predicate, first, second);
}

// A grouped-region relation: SPATIAL_JOIN -> AGGREGATE, the join carrying
// its AGGREGATE as a REDUCE term when `reduce`. The caller adds RESULT.
std::uint64_t grouped_region(StageProgramBuilder& b, Shape const& s, bool reduce) {
  auto const trips = point_input(b, s.points);
  auto const zones = region_input(b, s.regions);
  auto const keyless = s.keys == Keys::kNone;
  auto const groups = keyless ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR : CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS;
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const on = predicate_of(b, s.form, pickup_of(b, trips), boundary_of(b, zones));
  auto const joined =
      s.zones_left ? b.join(zones, trips, on, s.join_kind) : b.join(trips, zones, on, s.join_kind);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, groups);
  auto const nullable = s.regions == Regions::kZoneK;
  std::vector<std::uint64_t> keys;
  std::vector<sb::FieldSpec> outputs;
  if (s.keys == Keys::kId || s.keys == Keys::kIdName) {
    keys.push_back(b.field_in(joined, zone::kZoneId));
    outputs.push_back({kGraZone, "zone_id", sb::int64(nullable)});
  }
  if (s.keys == Keys::kIdName || s.keys == Keys::kName) {
    keys.push_back(b.field_in(joined, zone::kName));
    outputs.push_back({kGraName, "name", sb::text(nullable)});
  }
  if (s.keys == Keys::kQuotient) {
    auto const int8 = [&](char const* name, std::uint64_t left, std::uint64_t right) {
      return b.call(name, "int64_int64", {left, right},
                    sb::int64(sb::any_nullable(b, {left, right})));
    };
    keys.push_back(int8("core:divide", int64_literal(b, 100),
                        int8("core:subtract", b.field_in(joined, zone::kZoneId),
                             int64_literal(b, s.key_zero))));
    outputs.push_back({kGraZone, "quotient", sb::int64(nullable)});
  }
  std::vector<sb::AggSpec> aggregates;
  aggregates_of(b, joined, s.aggregates, aggregates, outputs);
  auto const aggregated = b.aggregate(joined, keys, aggregates, outputs);
  if (reduce) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE, joined, aggregated);
  switch (s.tail) {
    case Tail::kNone:
      return aggregated;
    case Tail::kById:
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      return b.sort(aggregated, {{b.field_in(aggregated, kGraZone), false, false}});
    case Tail::kByCountDesc:
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      return b.sort(aggregated, {{b.field_in(aggregated, kGraRows), true, false},
                                {b.field_in(aggregated, kGraZone), false, false}});
    case Tail::kTop3:
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      return b.top_k(aggregated, {{b.field_in(aggregated, kGraRows), true, false},
                                 {b.field_in(aggregated, kGraZone), false, false}}, 3);
  }
  throw std::logic_error("unknown grouped-region tail");
}

// A zone table: nullable keys (zone_k) or a nullable boundary (zone_n).
[[maybe_unused]] cugeo_geometry_cudf_table* import_zones(Context const& context, std::size_t rows,
                                           std::vector<std::optional<std::int64_t>> const& ids,
                                           std::vector<char const*> const& names,
                                           std::vector<char const*> const& boundaries,
                                           bool nullable_keys) {
  TableImport table(context, rows);
  table.fixed<std::int64_t>(zone::kZoneId, "zone_id", sb::int64(nullable_keys), ids);
  table.text(zone::kName, "name", sb::text(nullable_keys), names);
  table.geometry(zone::kBoundaryWkb, "boundary_wkb", !nullable_keys,
                 decode_wkb(context, boundaries, CUGEO_GEOMETRY_CUDA_ANY));
  return table.import(sb::kZone, sb::kZoneRows);
}
