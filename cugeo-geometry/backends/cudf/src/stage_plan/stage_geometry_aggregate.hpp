// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

// The members `argument` (a GEOMETRY column evaluated over `input`) gives,
// one row per input row: owned columns of input.rows rows.
struct GeometryMembers final {
  // EWKB; NULL for a NULL geometry.
  std::unique_ptr<::cudf::column> wkb;
  std::unique_ptr<::cudf::column> dimensions;
  // INT32 SRID (ST_SRID), without nulls: 0 where `wkb` is NULL.
  std::unique_ptr<::cudf::column> srid;
};
[[nodiscard]] GeometryMembers geometry_members(Env& env, Frame const& input, Column const& argument,
                                               bool planar = false);

// Whether every SRID label observed so far is one value: `srid` holds it,
// nullopt once an observation was not that value or was per-value labels
// (nullopt). Never uniform again once it is not; nothing observed is
// `seen` false.
struct MemberLabels final {
  bool seen{};
  std::optional<std::int32_t> srid;
  void observe(std::optional<std::int32_t> uniform) {
    if (!seen) srid = uniform;
    else if (srid != uniform) srid.reset();
    seen = true;
  }
  void observe(MemberLabels const& other) {
    if (other.seen) observe(other.srid);
  }
};

// The members `argument` (a GEOMETRY column evaluated over `input`) gives as
// Point rows, one per input row, when every row is NULL or an XY Point:
// x FLOAT64 (NULL for a NULL member), y FLOAT64, state UINT8 and srid INT32
// (geometry_members' SRID), as member_points gives them
// (stage_hull_vertices.hpp).
struct HullMemberPoints final {
  std::unique_ptr<::cudf::table> rows;
  // With `planar`: each row's dimension (XY), NULL for a NULL member.
  std::unique_ptr<::cudf::column> dimensions;
  // The argument's labels: one uniform SRID when its geometry carries one,
  // per-value otherwise; not seen for a NULL constant.
  MemberLabels labels;
};
// nullopt when a row is of another family or has Z or M: those members stay
// complete (geometry_members).
[[nodiscard]] std::optional<HullMemberPoints> hull_member_points(Env& env, Frame const& input,
                                                                 Column const& argument,
                                                                 bool planar);

// The members of `rows` (`key_count` keys, then hull_member_points' x, y,
// state and srid, no NULL member) as aggregate_geometry_groups reads them:
// the keys, then the EWKB and SRID columns.
[[nodiscard]] std::unique_ptr<::cudf::table> hull_member_wkb(Env& env, std::size_t relation,
                                                           ::cudf::table_view rows,
                                                           ::cudf::size_type key_count);

// The members of `members` (`key_count` keys, then hull_member_points' x, y,
// state and srid, no NULL member) of each of `groups` groups as one
// LIST<STRUCT<x FLOAT64, y FLOAT64, state UINT8>> row, matched to
// the target rows as aggregate_geometry_groups matches them; a group with no
// member is an empty list. A group whose members differ in SRID is
// CUGEO_GEOMETRY_CUDF_MIXED_SRID (PostGIS's ST_Collect error, naming the member family when
// `families` holds one), whether or not a later FILTER keeps it; with
// `uniform_srid`, every member's label is that SRID and no group is checked.
// ST_Area(ST_ConvexHull(·)) reads the lists (hull_member_list_areas).
[[nodiscard]] std::unique_ptr<::cudf::column> hull_member_lists(Env& env, ::cudf::table_view members,
                                                              ::cudf::size_type key_count,
                                                              ::cudf::table_view targets,
                                                              ::cudf::size_type groups,
                                                              std::uint32_t families,
                                                              std::optional<std::int32_t> uniform_srid);

// Per group of `offsets` (UINT64, groups + 1), the least and greatest of
// `labels` (INT32): NULL for a group with no labelled member.
[[nodiscard]] std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>>
group_labels(Env& env, ::cudf::column_view labels, ::cudf::column_view offsets);

// Output row g is the collection (collect) or union of group g's members,
// through the corresponding SDK operation: `members` holds the key
// columns (the first `key_count`) then geometry_members' WKB and SRID, NULL
// rows dropped; no columns or no rows for none. Group g is row g of `targets`
// (`groups` rows; no columns when there is no group key row to match, every
// group then having no member); a member row matches the target row with
// equal keys (NULL keys equal). A group with no member is NULL. The result is
// positional geometry (GeometryColumn::positional), `groups` rows long, each
// row labelled with its members' SRID (publish_labelled_geometry). A group
// whose members differ in SRID is CUGEO_GEOMETRY_CUDF_MIXED_SRID (PostGIS's ST_Collect or
// ST_Union error), naming the member family when `families` (theirs) holds
// one; checked before any member is decoded. Collection members must be XY
// Point..MultiPolygon; union members must be polygonal and nodeable. Missing
// capability is CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH; exhausted SDK capacity is
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED.
[[nodiscard]] Column aggregate_geometry_groups(Env& env, std::size_t relation, ::cudf::table_view members,
                                  ::cudf::size_type key_count, ::cudf::table_view targets,
                                  ::cudf::size_type groups, std::uint32_t families, bool collect);

}
