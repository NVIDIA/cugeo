// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Native imports of the pp_* oracle tables (fixtures/stage_oracle/
// oracle_pair_cases.py, emitted into stage_oracle.inc by generate.py).

#include "live_stage_support.hpp"
#include "stage_program_builder.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace {
namespace pair_tables {

// pp_f8 (ord bigint NOT NULL, grp text, a, b, c float8).
inline constexpr char const* kF8 = "pp_f8";
inline constexpr char const* kF8Domain = "pp_f8_rows";
inline constexpr std::uint32_t kF8Ord = 1200;
inline constexpr std::uint32_t kF8Grp = 1201;
inline constexpr std::uint32_t kF8A = 1202;
inline constexpr std::uint32_t kF8B = 1203;
inline constexpr std::uint32_t kF8C = 1204;

template <typename T, std::size_t N>
std::vector<std::remove_const_t<T>> rows_of(T (&values)[N], std::size_t begin,
                                            std::size_t end) {
  return {values + begin, values + end};
}

[[maybe_unused]] inline cugeo_geometry_cudf_table* import_f8(Context const& context, std::size_t begin,
                                               std::size_t end) {
  TableImport table(context, end - begin);
  table.fixed<std::int64_t>(kF8Ord, "ord", sb::int64(false),
                            rows_of(oracle::kPpF8Ord, begin, end));
  table.text(kF8Grp, "grp", sb::text(true), rows_of(oracle::kPpF8Grp, begin, end));
  table.fixed<double>(kF8A, "a", sb::float64(true), rows_of(oracle::kPpF8A, begin, end));
  table.fixed<double>(kF8B, "b", sb::float64(true), rows_of(oracle::kPpF8B, begin, end));
  table.fixed<double>(kF8C, "c", sb::float64(true), rows_of(oracle::kPpF8C, begin, end));
  return table.import(kF8, kF8Domain);
}

[[maybe_unused]] inline std::uint64_t f8_read(StageProgramBuilder& b) {
  return b.read(kF8, kF8Domain,
                {{kF8Ord, "ord", sb::int64(false)},
                 {kF8Grp, "grp", sb::text(true)},
                 {kF8A, "a", sb::float64(true)},
                 {kF8B, "b", sb::float64(true)},
                 {kF8C, "c", sb::float64(true)}});
}

// pp_trip (id bigint NOT NULL, dist numeric(15,5), pickup, dropoff Point
// WKB), and its pp_trip_* variants of the same shape.
inline constexpr std::uint32_t kTripId = 1300;
inline constexpr std::uint32_t kTripDist = 1301;
inline constexpr std::uint32_t kTripPickup = 1302;
inline constexpr std::uint32_t kTripDropoff = 1303;

struct TripRows final {
  char const* input;
  char const* domain;
  std::size_t rows;
  std::optional<std::int64_t> const* id;
  std::optional<std::int64_t> const* dist;  // numeric(15,5) coefficients
  char const* const* pickup;
  char const* const* dropoff;
};
inline TripRows const kPpTrip{"pp_trip", "pp_trip_rows", oracle::kPpTripRows,
                              oracle::kPpTripId, oracle::kPpTripDist,
                              oracle::kPpTripPickupWkb, oracle::kPpTripDropoffWkb};
inline TripRows const kPpTripNonfinite{
    "pp_trip_nonfinite", "pp_trip_nonfinite_rows", oracle::kPpTripNonfiniteRows,
    oracle::kPpTripNonfiniteId, oracle::kPpTripNonfiniteDist,
    oracle::kPpTripNonfinitePickupWkb, oracle::kPpTripNonfiniteDropoffWkb};
inline TripRows const kPpTripBig{"pp_trip_big", "pp_trip_big_rows", oracle::kPpTripBigRows,
                                 oracle::kPpTripBigId, oracle::kPpTripBigDist,
                                 oracle::kPpTripBigPickupWkb, oracle::kPpTripBigDropoffWkb};
inline TripRows const kPpTripSrid{"pp_trip_srid", "pp_trip_srid_rows", oracle::kPpTripSridRows,
    oracle::kPpTripSridId, oracle::kPpTripSridDist,
    oracle::kPpTripSridPickupWkb, oracle::kPpTripSridDropoffWkb};
inline TripRows const kPpTripSridEmpty{"pp_trip_srid_empty", "pp_trip_srid_empty_rows",
    oracle::kPpTripSridEmptyRows, oracle::kPpTripSridEmptyId, oracle::kPpTripSridEmptyDist,
    oracle::kPpTripSridEmptyPickupWkb, oracle::kPpTripSridEmptyDropoffWkb};

inline sb::Type input_geometry(std::uint32_t families, bool unconstrained) {
  auto type = sb::geometry(families, true);
  type.unknown_crs = unconstrained;
  return type;
}

[[maybe_unused]] inline cugeo_geometry_cudf_table* import_trip_rows(Context const& context,
                                                      TripRows const& t, std::size_t begin,
                                                      std::size_t end, bool unconstrained = false) {
  TableImport table(context, end - begin);
  std::vector<std::optional<std::int64_t>> ids(t.id + begin, t.id + end);
  table.fixed<std::int64_t>(kTripId, "id", sb::int64(false), ids);
  table.fixed<std::int64_t>(kTripDist, "dist", sb::decimal(15, 5, true),
                            {t.dist + begin, t.dist + end});
  table.geometry(kTripPickup, "pickup", true,
                 decode_wkb(context, {t.pickup + begin, t.pickup + end}, CUGEO_GEOMETRY_CUDA_POINT,
                            0, nullptr, 0, nullptr, unconstrained ? CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE : CUGEO_GEOMETRY_CUDA_SRID_UNIFORM),
                 0, std::nullopt, std::nullopt, nullptr, unconstrained);
  table.geometry(kTripDropoff, "dropoff", true,
                 decode_wkb(context, {t.dropoff + begin, t.dropoff + end}, CUGEO_GEOMETRY_CUDA_POINT,
                            0, nullptr, 0, nullptr, unconstrained ? CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE : CUGEO_GEOMETRY_CUDA_SRID_UNIFORM),
                 0, std::nullopt, std::nullopt, nullptr, unconstrained);
  return table.import(t.input, t.domain);
}

[[maybe_unused]] inline std::uint64_t trip_read(StageProgramBuilder& b, TripRows const& t,
                                               bool unconstrained = false) {
  return b.read(t.input, t.domain,
                {{kTripId, "id", sb::int64(false)},
                 {kTripDist, "dist", sb::decimal(15, 5, true)},
                 {kTripPickup, "pickup", unconstrained ? input_geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true) : sb::binary(true)},
                 {kTripDropoff, "dropoff", unconstrained ? input_geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POINT, true) : sb::binary(true)}});
}

// pp_bldg (id bigint, geom Polygon/MultiPolygon WKB), and its pp_bldg_*
// variants of the same shape (pp_bldg_mixed adds LineStrings, pp_bldg_points
// holds Points, pp_bldg_zero zero-length LineStrings, pp_empty_srid EMPTY
// rows with SRIDs 4326 and 0, pp_knn_srid SRID-4326 Polygons after a NULL
// row). A second Read of one table (a self-join's other side) names
// the same source columns under its own field ids.
inline constexpr std::uint32_t kBldgId = 1310;
inline constexpr std::uint32_t kBldgGeom = 1311;
inline constexpr std::uint32_t kBldgOtherId = 1320;
inline constexpr std::uint32_t kBldgOtherGeom = 1321;

struct BldgRows final {
  char const* input;
  char const* domain;
  std::size_t rows;
  std::optional<std::int64_t> const* id;
  char const* const* geom;
  std::uint32_t families{sb::kRegionFamilies};
  // The decode a planner chooses for `geom` from its families
  // (READ_FIELD geometry_family_mask).
  std::uint32_t decode_family{};
};
inline BldgRows const kPpBldg{"pp_bldg", "pp_bldg_rows", oracle::kPpBldgRows,
                              oracle::kPpBldgId, oracle::kPpBldgGeomWkb,
                              sb::kRegionFamilies, CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION};
inline BldgRows const kPpBldgNd{"pp_bldg_nd", "pp_bldg_nd_rows", oracle::kPpBldgNdRows,
                                oracle::kPpBldgNdId, oracle::kPpBldgNdGeomWkb,
                                sb::kRegionFamilies, CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION};
inline BldgRows const kPpBldgBad{"pp_bldg_bad", "pp_bldg_bad_rows", oracle::kPpBldgBadRows,
                                 oracle::kPpBldgBadId, oracle::kPpBldgBadGeomWkb,
                                 sb::kRegionFamilies, CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION};
inline BldgRows const kPpBldgMixed{"pp_bldg_mixed", "pp_bldg_mixed_rows",
                                   oracle::kPpBldgMixedRows, oracle::kPpBldgMixedId,
                                   oracle::kPpBldgMixedGeomWkb};
inline BldgRows const kPpBldgPoints{"pp_bldg_points", "pp_bldg_points_rows",
                                    oracle::kPpBldgPointsRows, oracle::kPpBldgPointsId,
                                    oracle::kPpBldgPointsGeomWkb,
                                    sb::kRegionFamilies, CUGEO_GEOMETRY_CUDF_FAMILY_POINT};
inline BldgRows const kPpBldgZero{"pp_bldg_zero", "pp_bldg_zero_rows", oracle::kPpBldgZeroRows,
                                  oracle::kPpBldgZeroId, oracle::kPpBldgZeroGeomWkb,
                                  sb::kRegionFamilies, CUGEO_GEOMETRY_CUDF_READ_DECODE_REGION};
inline BldgRows const kPpEmptySrid{"pp_empty_srid", "pp_empty_srid_rows",
                                   oracle::kPpEmptySridRows, oracle::kPpEmptySridId,
                                   oracle::kPpEmptySridGeomWkb};
inline BldgRows const kPpKnnSrid{"pp_knn_srid", "pp_knn_srid_rows", oracle::kPpKnnSridRows,
                                 oracle::kPpKnnSridId, oracle::kPpKnnSridGeomWkb};
inline BldgRows const kPpBldgSrid{"pp_bldg_srid", "pp_bldg_srid_rows", oracle::kPpBldgSridRows,
    oracle::kPpBldgSridId, oracle::kPpBldgSridGeomWkb, CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON};
inline BldgRows const kPpBldgSridEmpty{"pp_bldg_srid_empty", "pp_bldg_srid_empty_rows",
    oracle::kPpBldgSridEmptyRows, oracle::kPpBldgSridEmptyId, oracle::kPpBldgSridEmptyGeomWkb,
    CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON};

[[maybe_unused]] inline cugeo_geometry_cudf_table* import_bldg(Context const& context, BldgRows const& t,
                                                bool unconstrained = false) {
  TableImport table(context, t.rows);
  table.fixed<std::int64_t>(kBldgId, "id", sb::int64(true), {t.id, t.id + t.rows});
  table.geometry(kBldgGeom, "geom", true,
                 decode_wkb(context, {t.geom, t.geom + t.rows}, CUGEO_GEOMETRY_CUDA_ANY,
                            0, nullptr, 0, nullptr, unconstrained ? CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE : CUGEO_GEOMETRY_CUDA_SRID_UNIFORM),
                 0, std::nullopt, std::nullopt, nullptr, unconstrained);
  return table.import(t.input, t.domain);
}

// Reads `t`, its geometry planned as `decode` (default `t.decode_family`);
// `other` names the second side's field ids (same source columns).
[[maybe_unused]] inline std::uint64_t bldg_read(StageProgramBuilder& b, BldgRows const& t,
                                                bool other = false, bool unconstrained = false,
                                                std::optional<std::uint32_t> decode = {}) {
  auto const type = unconstrained ? input_geometry(t.families, true) : sb::binary(true);
  auto const family = decode.value_or(t.decode_family);
  if (!other) {
    return b.read(t.input, t.domain,
                  {{kBldgId, "id", sb::int64(true)},
                   {kBldgGeom, "geom", type, 0, 0, 0, 0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED, family}});
  }
  return b.read(t.input, t.domain,
                {{kBldgOtherId, "id", sb::int64(true), kBldgId},
                 {kBldgOtherGeom, "geom", type, kBldgGeom, 0, 0, 0, CUGEO_GEOMETRY_CUDF_SRID_DECLARED, family}});
}

// A table and its chunked copies at the given row bounds.
struct Chunked final {
  cugeo_geometry_cudf_table* whole{};
  Chunks chunks;
  Chunked() = default;
  Chunked(Chunked const&) = delete;
  Chunked& operator=(Chunked const&) = delete;
  ~Chunked() {
    for (auto* chunk : chunks.tables) cugeo_geometry_cudf_table_release(chunk);
    if (whole != nullptr) cugeo_geometry_cudf_table_release(whole);
  }
};

// `import(context, begin, end)` at [0, rows) and at `bounds` (or at every
// row when `bounds` is empty).
template <typename Import>
void chunk(Chunked& out, Context const& context, char const* input_id, std::size_t rows,
           std::vector<std::size_t> bounds, Import import) {
  out.whole = import(context, 0, rows);
  if (bounds.empty()) {
    for (std::size_t row = 0; row <= rows; ++row) bounds.push_back(row);
  }
  out.chunks.input_id = input_id;
  out.chunks.total_rows = rows;
  append_chunks(out.chunks, bounds, [&](std::size_t first, std::size_t last) {
    return import(context, first, last);
  });
}

}
}
