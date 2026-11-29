// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "live_stage_join_support.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// The KNN target tables (zone_d, zone_g, zone_r and zone_rw, zone_r between two
// runs of targets beyond FLT_MAX): zone_id, name, a nullable boundary,
// a nullable Float8 weight `w`.
constexpr char const* kTies = "zone_d";
constexpr char const* kTiesRows = "zone_d_rows";
constexpr char const* kGeneral = "zone_g";
constexpr char const* kGeneralRows = "zone_g_rows";
constexpr char const* kRanked = "zone_r";
constexpr char const* kRankedRows = "zone_r_rows";
constexpr char const* kRankedWide = "zone_rw";
constexpr char const* kRankedWideRows = "zone_rw_rows";
constexpr char const* kPoints = "zone_p";
constexpr char const* kPointsRows = "zone_p_rows";
constexpr std::uint32_t kTargetId = 60;
constexpr std::uint32_t kTargetName = 61;
constexpr std::uint32_t kTargetWkb = 62;
constexpr std::uint32_t kTargetW = 63;

constexpr std::uint32_t kOutId = 920;
constexpr std::uint32_t kOutTarget = 921;
constexpr std::uint32_t kOutDistance = 922;
constexpr std::uint32_t kOutAverage = 923;
constexpr std::uint32_t kOutN = 924;
constexpr std::uint32_t kOutPickupZone = 925;
constexpr std::uint32_t kRepeatedId = 926;
constexpr std::uint32_t kRepeatedWkb = 927;
constexpr std::uint32_t kOutKey = 928;
constexpr std::uint32_t kOutWeight = 929;

struct KnnTables final {
  Tables base;
  cugeo_geometry_cudf_table* ties{};
  cugeo_geometry_cudf_table* general{};
  cugeo_geometry_cudf_table* ranked{};
  cugeo_geometry_cudf_table* ranked_wide{};
  cugeo_geometry_cudf_table* points{};                        // zone_d's schema over Points
  cugeo_geometry_cudf_table* gap{};                           // kn_gap: trip's id, pickup, passengers
  Chunks gap_chunks;                            // kn_gap in contiguous chunks, one of them empty
  std::array<cugeo_geometry_cudf_table*, 2> general_chunks{};  // zone_g rows [0,2) [2,5)
};

[[maybe_unused]] cugeo_geometry_cudf_table* import_targets(Context const& context, char const* id, char const* rows,
                            std::vector<std::int64_t> const& ids,
                            std::vector<char const*> const& names,
                            std::vector<char const*> const& wkb,
                            std::vector<std::optional<double>> const& w) {
  TableImport table(context, ids.size());
  std::vector<std::optional<std::int64_t>> keys(ids.begin(), ids.end());
  table.fixed<std::int64_t>(kTargetId, "zone_id", sb::int64(false), keys);
  table.text(kTargetName, "name", sb::text(false), names);
  table.geometry(kTargetWkb, "boundary_wkb", true, decode_wkb(context, wkb, CUGEO_GEOMETRY_CUDA_ANY));
  table.fixed<double>(kTargetW, "w", sb::float64(true), w);
  return table.import(id, rows);
}
template <std::size_t N>
[[maybe_unused]] cugeo_geometry_cudf_table* import_targets(Context const& context, char const* id, char const* rows,
                            std::int64_t const (&ids)[N], char const* const (&names)[N],
                            char const* const (&wkb)[N], std::optional<double> const (&w)[N],
                            std::size_t begin = 0, std::size_t end = N) {
  return import_targets(context, id, rows, {ids + begin, ids + end}, slice(names, begin, end),
                        slice(wkb, begin, end), {w + begin, w + end});
}

// zone_d: the oracle's tie targets, every row.
[[maybe_unused]] cugeo_geometry_cudf_table* import_ties(Context const& context) {
  return import_targets(context, kTies, kTiesRows, oracle::kZoneKnnTiesId,
                        oracle::kZoneKnnTiesName, oracle::kZoneKnnTiesBoundaryWkb,
                        oracle::kZoneKnnTiesW);
}
// zone_g: the oracle's general targets, rows [begin, end).
[[maybe_unused]] cugeo_geometry_cudf_table* import_general(Context const& context, std::size_t begin = 0,
                                             std::size_t end = oracle::kZoneKnnGeneralRows) {
  return import_targets(context, kGeneral, kGeneralRows, oracle::kZoneKnnGeneralId,
                        oracle::kZoneKnnGeneralName, oracle::kZoneKnnGeneralBoundaryWkb,
                        oracle::kZoneKnnGeneralW, begin, end);
}
// zone_r: the oracle's ranked targets, every row.
[[maybe_unused]] cugeo_geometry_cudf_table* import_ranked(Context const& context) {
  return import_targets(context, kRanked, kRankedRows, oracle::kZoneKnnRankedId,
                        oracle::kZoneKnnRankedName, oracle::kZoneKnnRankedBoundaryWkb,
                        oracle::kZoneKnnRankedW);
}

// Negative controls of the Float64 compare through cell_agrees: a column
// outside `distances` and `approximate` refuses one ulp, a distance column
// twice its band, an AVG of distances twice the band plus D7's tolerance and
// a SUM/AVG column twice D7's; each admits half as much.
[[maybe_unused]] void check_float_compare() {
  CompareOptions options;
  options.distances = {1, 2};
  options.approximate = {2, 3};
  options.scale = 50;
  double const want = 62.18992957539041;
  double const band = std::ldexp(options.scale, -45) + std::ldexp(1.0, -510);
  double const d7 = 1e-12 * want;
  struct Probe final {
    std::size_t c;
    double got;
    bool agrees;
  };
  Probe const probes[] = {{0, want, true},
                          {0, std::nextafter(want, 0.0), false},
                          {1, want - band / 2, true},
                          {1, want - 2 * band, false},
                          {2, want + (band + d7) / 2, true},
                          {2, want + 2 * (band + d7), false},
                          {3, want + d7 / 2, true},
                          {3, want + 2 * d7, false}};
  for (auto const& probe : probes) {
    HostColumn column;
    column.logical = CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    column.values.resize(sizeof(double));
    std::memcpy(column.values.data(), &probe.got, sizeof(double));
    ++g_checks;
    CHECK(cell_agrees(options, probe.c, 'f', "62.18992957539041", column, 0) == probe.agrees &&
              float_agrees(options, probe.c, want, probe.got) == probe.agrees,
          "Float64 compare of column %zu: %.17g against %.17g must %s", probe.c, probe.got,
          want, probe.agrees ? "agree" : "differ");
  }
}

// S of the distance band over the hex WKB geometries of `tables` (NULL rows
// skipped): their largest finite coordinate magnitude below FLT_MAX. In the
// oracle tables a coordinate at or above FLT_MAX belongs to a target every
// distance from which is NULL, which compares exactly; a present distance of
// such a pair would exceed this S's band and fail.
[[maybe_unused]] double coordinate_scale(std::vector<std::vector<char const*>> const& tables) {
  double scale = 0;
  std::vector<std::uint8_t> bytes;
  std::size_t at = 0;
  auto const take = [&](std::size_t size, bool little, void* out) {
    CHECK(at + size <= bytes.size(), "WKB of %zu bytes read at %zu", bytes.size(), at);
    std::uint8_t ordered[8];
    for (std::size_t i = 0; i < size; ++i) ordered[i] = bytes[at + (little ? i : size - 1 - i)];
    std::memcpy(out, ordered, size);
    at += size;
  };
  auto const count = [&](bool little) {
    std::uint32_t value{};
    take(sizeof(value), little, &value);
    return value;
  };
  auto const coordinates = [&](bool little, std::uint32_t points) {
    for (std::uint64_t i = 0; i < 2ull * points; ++i) {
      double value{};
      take(sizeof(value), little, &value);
      value = std::fabs(value);
      if (value < std::numeric_limits<float>::max()) scale = std::max(scale, value);
    }
  };
  std::function<void()> geometry = [&] {
    CHECK(at < bytes.size(), "WKB of %zu bytes read at %zu", bytes.size(), at);
    auto const little = bytes[at++] == 1;
    switch (auto const type = count(little)) {
      case 1: coordinates(little, 1); break;
      case 2: coordinates(little, count(little)); break;
      case 3:
        for (auto rings = count(little); rings > 0; --rings) coordinates(little, count(little));
        break;
      case 4:
      case 5:
      case 6:
      case 7:
        for (auto parts = count(little); parts > 0; --parts) geometry();
        break;
      default: CHECK(false, "WKB type %u", type);
    }
  };
  for (auto const& rows : tables) {
    for (auto const* hex : rows) {
      if (hex == nullptr) continue;
      auto const length = std::strlen(hex);
      CHECK(length % 2 == 0, "odd hex WKB %s", hex);
      bytes.resize(length / 2);
      for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<std::uint8_t>(std::stoul(std::string{hex + 2 * i, 2}, nullptr, 16));
      }
      at = 0;
      geometry();
      CHECK(at == bytes.size(), "WKB %s holds %zu bytes past its geometry", hex, bytes.size() - at);
    }
  }
  return scale;
}

// S of the distance band for the KNN oracle cases: the trips' pickup and
// dropoff Points, kn_gap's pickups, and the zone, zone_d, zone_g and zone_r
// targets.
[[maybe_unused]] double knn_scale() {
  static double const scale = coordinate_scale(
      {slice(oracle::kTripPickupWkb, 0, oracle::kTripRows),
       slice(oracle::kTripDropoffWkb, 0, oracle::kTripRows),
       slice(oracle::kKnGapPickupWkb, 0, oracle::kKnGapRows),
       slice(oracle::kZoneBoundaryWkb, 0, oracle::kZoneRows),
       slice(oracle::kZoneKnnTiesBoundaryWkb, 0, oracle::kZoneKnnTiesRows),
       slice(oracle::kZoneKnnGeneralBoundaryWkb, 0, oracle::kZoneKnnGeneralRows),
       slice(oracle::kZoneKnnRankedBoundaryWkb, 0, oracle::kZoneKnnRankedRows)});
  return scale;
}

// What the last column of a KNN oracle case holds.
enum class KnnLast { kDistance, kAverage, kExact };

// The last column of each KNN oracle case with a Float64 column
// (fixtures/stage_oracle/oracle_join_cases.py): a distance (ST_Distance, or
// its MIN or MAX over the nearest targets), an AVG of values derived from
// distances, or an AVG of a target weight, compared exactly. The columns
// before it hold keys, counts and copied inputs, compared exactly.
[[maybe_unused]] std::map<std::string, KnnLast, std::less<>> const& knn_last_columns() {
  static auto const columns = [] {
    std::map<std::string, KnnLast, std::less<>> m;
    auto const name = [](char const* format, auto... values) {
      char text[64];
      std::snprintf(text, sizeof(text), format, values...);
      return std::string{text};
    };
    for (auto const* c :
         {"knn_ties_k1", "knn_ties_k2", "knn_ties_k3", "knn_ties_all", "knn_ties_near",
          "knn_general_1nn_filtered", "knn_general_k_max", "knn_general_limit1_query",
          "knn_general_limit1_target", "knn_general_limit0_query", "knn_general_limit0_target",
          "knn_general_order_sorted", "knn_general_order_repeated", "knn_repeated_targets",
          "knn_hole_only", "knn_hole_zones_k2", "knn_self_targets", "knn_ranked_ties_k3",
          "knn_ranked_ties_k6", "knn_ranked_ties_k10", "knn_ranked_gap_k3", "knn_ranked_gap_k6",
          "knn_top_k_max"}) {
      m.emplace(c, KnnLast::kDistance);
    }
    for (auto const* c :
         {"knn_ties_q12", "knn_general_by_target", "knn_ordered_avg_query",
          "knn_ordered_avg_query_ties", "knn_ordered_avg_target", "knn_ordered_avg_chained",
          "knn_ordered_avg_cancel_vendor", "knn_ordered_avg_cancel_target",
          "knn_ordered_avg_cancel_query", "knn_tolerance_avg_vendor", "knn_ranked_avg_query",
          "knn_ranked_avg_fill", "knn_top_k_vendor", "knn_top_k_composite", "knn_top_k_tip",
          "knn_top_k_dropoff"}) {
      m.emplace(c, KnnLast::kAverage);
    }
    m.emplace("knn_ordered_avg_tie_weights", KnnLast::kExact);
    m.emplace("knn_top_k_avg_w", KnnLast::kExact);
    for (auto const* z : {"g", "d"}) {
      for (int const k : {1, 5, 10, 40}) {
        m.emplace(name("knn_top_k_%s_k%d_l7_tiedesc", z, k), KnnLast::kAverage);
      }
    }
    for (auto const* order : {"desc", "asc"}) {
      for (auto const* z : {"g", "d"}) {
        for (int const k : {1, 5, 10, 40}) {
          for (int const limit : {1, 7, 100, 1000}) {
            m.emplace(name("knn_top_k_%s_k%d_l%d_%s", z, k, limit, order), KnnLast::kAverage);
          }
        }
        for (auto const* aggregate : {"max", "min"}) {
          for (int const k : {5, 40}) {
            m.emplace(name("knn_top_k_%s_%s_k%d_%s", aggregate, z, k, order),
                      KnnLast::kDistance);
          }
        }
      }
      for (auto const* aggregate : {"max", "min"}) {
        m.emplace(name("knn_top_k_%s_vendor_%s", aggregate, order), KnnLast::kDistance);
      }
      for (int const limit : {1, 7, 1000}) {
        m.emplace(name("knn_top_k_rkey_l%d_%s", limit, order), KnnLast::kAverage);
      }
      for (int const limit : {1, 7}) {
        m.emplace(name("knn_top_k_max_rkey_l%d_%s", limit, order), KnnLast::kDistance);
      }
    }
    return m;
  }();
  return columns;
}

// `options` with the last column of `expected` compared as
// knn_last_columns declares it: a distance within the distance band at
// knn_scale(), an AVG of distances within that band plus D7's tolerance for
// its fold. A case with a Float64 column it does not declare, and `options`
// that list a tolerant column themselves, fail.
[[maybe_unused]] CompareOptions knn_options(oracle::Case const& expected,
                                            CompareOptions options = {}) {
  CHECK(options.approximate.empty() && options.distances.empty(),
        "KNN oracle case %s: tolerant columns come from knn_last_columns", expected.name);
  auto const width = std::strlen(expected.types);
  if (std::strchr(expected.types, 'f') == nullptr) return options;
  static bool const controlled = (check_float_compare(), true);
  static_cast<void>(controlled);
  auto const& columns = knn_last_columns();
  auto const found = columns.find(std::string_view{expected.name});
  CHECK(found != columns.end(), "KNN oracle case %s: knn_last_columns declares no Float64 column",
        expected.name);
  if (found->second == KnnLast::kExact) return options;
  options.distances = {width - 1};
  options.scale = knn_scale();
  if (found->second == KnnLast::kAverage) options.approximate = {width - 1};
  return options;
}

// compare_case with knn_options.
[[maybe_unused]] void compare_knn(std::string_view check, Run const& run,
                                  oracle::Case const& expected, CompareOptions options = {}) {
  compare_case(check, run, expected, knn_options(expected, std::move(options)));
}

// Releases every table `tables` holds, chunk tables included; null members
// are skipped by cugeo_geometry_cudf_table_release.
[[maybe_unused]] void release_tables(KnnTables& tables) {
  for (auto* chunk : tables.base.chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : tables.gap_chunks.tables) cugeo_geometry_cudf_table_release(chunk);
  for (auto* chunk : tables.general_chunks) cugeo_geometry_cudf_table_release(chunk);
  cugeo_geometry_cudf_table_release(tables.gap);
  cugeo_geometry_cudf_table_release(tables.general);
  cugeo_geometry_cudf_table_release(tables.ranked);
  cugeo_geometry_cudf_table_release(tables.ranked_wide);
  cugeo_geometry_cudf_table_release(tables.points);
  cugeo_geometry_cudf_table_release(tables.ties);
  cugeo_geometry_cudf_table_release(tables.base.zone);
  cugeo_geometry_cudf_table_release(tables.base.trip);
}

[[maybe_unused]] std::uint64_t targets(StageProgramBuilder& b, char const* table, bool weight = false) {
  auto const name = std::string_view{table};
  auto const rows = name == kTies      ? kTiesRows
                    : name == kGeneral ? kGeneralRows
                    : name == kRanked  ? kRankedRows
                    : name == kRankedWide ? kRankedWideRows
                                       : kPointsRows;
  std::vector<sb::FieldSpec> fields{{kTargetId, "zone_id", sb::int64(false)},
                                    {kTargetName, "name", sb::text(false)},
                                    {kTargetWkb, "boundary_wkb", sb::binary(true)}};
  if (weight) fields.push_back({kTargetW, "w", sb::float64(true)});
  return b.read(table, rows, fields);
}
[[maybe_unused]] std::uint64_t target_of(StageProgramBuilder& b, std::uint64_t relation,
                        std::uint32_t field = kTargetWkb) {
  return sb::geom_from_wkb(b, b.field_in(relation, field), sb::kRegionFamilies);
}
[[maybe_unused]] std::uint64_t trips(StageProgramBuilder& b, bool dropoff = false) {
  return b.read(sb::kTrip, sb::kTripRows,
                dropoff ? sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kDropoffWkb,
                                           trip::kPassengers})
                        : sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kPassengers}));
}

// KNN_JOIN(query rows' Point `query_field`, target rows' boundary, k) under
// the null contract `nulls`.
[[maybe_unused]] std::uint64_t knn(StageProgramBuilder& b, std::uint64_t query, std::uint64_t target,
                  std::uint64_t k, std::uint32_t query_field = trip::kPickupWkb,
                  std::uint32_t target_field = kTargetWkb,
                  std::uint32_t nulls = CUGEO_GEOMETRY_CUDF_NULL_KNN_SKIPS_NULL_EMPTY) {
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const q = sb::geom_from_wkb(b, b.field_in(query, query_field), sb::kPointFamily);
  auto const t = target_of(b, target, target_field);
  return b.knn_join(query, target, q, t, k, nulls);
}
// ST_Distance(pickup, boundary) over `relation` (KNN pairs or rows of them).
// Where Select would, it declares the VALUE term that binds it to the KNN
// join's distance: the join is reached through FILTER and PROJECT relations
// only, from a later stage.
[[maybe_unused]] std::uint64_t knn_distance(StageProgramBuilder& b, std::uint64_t relation,
                           std::uint32_t target_field = kTargetWkb) {
  auto const distance = sb::distance(b, pickup_of(b, relation), target_of(b, relation, target_field));
  auto join = relation;
  while (b.relation_kind(join) == CUGEO_GEOMETRY_CUDF_OP_FILTER || b.relation_kind(join) == CUGEO_GEOMETRY_CUDF_OP_PROJECT) {
    join = b.relation_input(join);
  }
  if (b.relation_kind(join) == CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN && b.stage_of(join) != b.current_stage()) {
    b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, join, distance);
  }
  return distance;
}

}
