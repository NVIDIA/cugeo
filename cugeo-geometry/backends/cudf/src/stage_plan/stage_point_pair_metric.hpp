// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// EMPTY yields NULL for ST_Distance but a zero-length ST_MakeLine.

#include "stage_plan/stage_values.hpp"

#include <cstddef>
#include <functional>

namespace cugeo::geometry::cudf::detail::stage {

// ST_Distance(left, right) of two per-row Point operands, pair by pair over
// any frame (rows, a streamed chunk, or a join's PAIRS page), through the
// SDK point-pair metric (contracts/expressions.md). The evaluator calls it
// (stage_values_geometry.cpp); a non-Point family is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
[[nodiscard]] Column point_pair_distance(Env& env, GeometryColumn const& left,
                                         GeometryColumn const& right, Frame const& frame);

// ST_DistanceSphere(left, right[, radius]) of two Point operands, per-row or
// constant, pair by pair over any frame through the SDK's SPHERE metric (the
// unit-sphere central angle of lon/lat degrees). With `radius` (Float64,
// per-row or scalar): radius * angle, -1 where an operand is EMPTY, NULL
// where an operand or the radius is NULL, mixed SRIDs raised as
// geometry_distance_spheroid's error on rows of two present operands and a
// non-NULL radius. Without it (PostGIS's geography distance): the WGS 84 mean
// radius * the angle of the Points cast to geography
// (CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY), NULL where an operand is NULL or
// EMPTY; SRID 0 reads as 4326, and an operand of another SRID is
// CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE. A non-Point
// family is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
[[nodiscard]] Column point_pair_sphere_distance(Env& env, GeometryColumn const& left,
                                                GeometryColumn const& right,
                                                Column const* radius, Frame const& frame);

// ST_Length(ST_MakeLine(left, right)) of two per-row or constant Point
// operands, pair by pair over any frame (rows, a streamed chunk, or a join's
// PAIRS page), through the SDK point-pair metric (contracts/expressions.md).
[[nodiscard]] Column point_pair_length(Env& env, GeometryColumn const& left,
                                       GeometryColumn const& right, Frame const& frame);

}
