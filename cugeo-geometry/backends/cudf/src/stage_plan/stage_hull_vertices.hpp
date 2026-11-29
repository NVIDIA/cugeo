// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>

#include <cstddef>
#include <memory>
#include <optional>

namespace cugeo::geometry::cudf::detail::stage {

// The x FLOAT64, y FLOAT64, state UINT8, srid INT32 rows of the collected `geometry`
// aligned with `frame`'s rows [begin, begin + count), owned. A geometry that
// is not a Point operand (point_geometry: Point layout, or Point-family WKB
// storage) is CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH.
[[nodiscard]] std::unique_ptr<::cudf::table> member_points(Env& env, Frame const& frame,
                                                         GeometryColumn const& geometry,
                                                         ::cudf::size_type begin,
                                                         ::cudf::size_type count);

// INT32 positions retaining the same Point convex hull for each key. Points
// are x FLOAT64, y FLOAT64, state UINT8, srid INT32 (read without
// `uniform_srid`); nonfinite NONEMPTY rows are retained. A key whose labels
// differ raises PostGIS's ST_Collect error before any row is dropped.
[[nodiscard]] std::unique_ptr<::cudf::column> point_hull_member_rows(
    Env& env, std::size_t stage, ::cudf::table_view keys, ::cudf::table_view points,
    std::optional<std::int32_t> uniform_srid);

// `rows` (`key_count` keys, then x FLOAT64, y FLOAT64, state UINT8, srid
// INT32) reduced to the rows their keys' Point hulls depend on
// (point_hull_member_rows, which checks each key's labels first).
[[nodiscard]] std::unique_ptr<::cudf::table> reduced_point_hull_rows(
    Env& env, std::size_t stage, ::cudf::table_view rows, std::size_t key_count,
    std::optional<std::int32_t> uniform_srid);

// ST_Area(ST_ConvexHull(·)) of each row of `lists` (hull_member_lists' Point
// members of a group per row, x, y and state): the grouped hull areas, nullable FLOAT64, one
// per row, through grouped_hull_areas; counted in Env::convex_hull_rows and
// Env::hull_list_rows.
[[nodiscard]] std::unique_ptr<::cudf::column> hull_member_list_areas(Env& env, std::size_t stage,
                                                                   ::cudf::column_view lists);

// The nullable FLOAT64 hull areas of the groups of `members` (x FLOAT64,
// y FLOAT64, state UINT8 and, without `uniform_srid`, srid INT32 rows, group
// by group) bounded by `offsets` (UINT64, groups + 1, read from the view's
// offset: 0 first, members.num_rows() last), ordered on env.stream. With
// `uniform_srid` the members carry that SRID; without it a group whose present
// members' labels differ raises PostGIS's ST_Collect error. A hull
// computation over two or more groups that runs out of device memory, or
// that the spatial SDK refuses past its capacity, returns the pool reserve
// and runs over each half of the groups, down to one group
// (Env::Hulls::area_splits); any other failed step escapes, for the caller's
// retry.
[[nodiscard]] std::unique_ptr<::cudf::column> grouped_hull_areas(
    Env& env, std::size_t stage, ::cudf::table_view members, ::cudf::column_view offsets,
    std::optional<std::int32_t> uniform_srid = std::nullopt);

}
