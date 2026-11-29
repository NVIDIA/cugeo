// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

std::unique_ptr<::cudf::column> device_rows(Env& env, Frame const& relation,
                                          GeometryColumn const& geometry) {
  auto const rows = geometry_rows(env, relation, geometry);
  return ::cudf::cast(rows->view(), ::cudf::data_type{::cudf::type_id::UINT64}, env.stream, env.mr);
}

DistanceRadii distance_radii(Env& env, ::cudf::column_view radii,
                             std::vector<std::unique_ptr<::cudf::column>>& keep) {
  keep.push_back(::cudf::is_valid(radii, env.stream, env.mr));
  auto const valid = keep.back()->view();
  if (radii.nullable()) {
    // Select before reading: NULL payloads may be unset, even during preparation.
    ::cudf::numeric_scalar<double> zero{0.0, true, env.stream, env.mr};
    auto const values = ::cudf::column_view{radii.type(), radii.size(), radii.data<double>(), nullptr, 0};
    keep.push_back(::cudf::copy_if_else(values, zero, valid, env.stream, env.mr));
    radii = keep.back()->view();
  }
  return {radii, valid};
}

Column distance_pairs(Env& env, std::uint32_t operation, GeometryColumn const& left,
                      GeometryColumn const& right, std::optional<double> radius,
                      Frame const& relation, cugeo_geometry_cuda_stats* stats,
                      std::optional<DistanceRadii> radii, std::uint32_t distance_mode,
                      ::cudf::column_view const* modes) {
  auto const dwithin = operation == CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN;
  auto const type = ::cudf::data_type{dwithin ? ::cudf::type_id::BOOL8 : ::cudf::type_id::FLOAT64};
  auto const rows = relation.rows;
  if (left.null_constant || right.null_constant) {
    return value_column(all_null_column(env, type, rows));
  }
  if (rows == 0) return value_column(::cudf::make_empty_column(type));
  if (dwithin && !radius.has_value() && !radii.has_value()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_DWithin pairs without a radius");
  }
  if ((modes != nullptr) != (distance_mode == CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_PER_PAIR) ||
      (modes != nullptr && (modes->type().id() != ::cudf::type_id::BOOL8 || modes->size() != rows))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "distance pair mode column");
  }
  auto const left_rows = left.constant ? nullptr : paired_rows(env, relation, left);
  auto const right_rows = right.constant ? nullptr : paired_rows(env, relation, right);
  auto values =
      ::cudf::make_fixed_width_column(type, rows, ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  auto valid = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, rows,
                                         ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  auto const count = static_cast<std::uint64_t>(rows);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_distance_pairs_desc>();
  request.distance_mode = distance_mode;
  request.operation = operation;
  request.count = count;
  if (left_rows) {
    request.left_rows = left_rows->view().data<std::uint64_t>();
    request.left_rows_bytes = count * sizeof(std::uint64_t);
  } else {
    request.left_row = left.constant_row;
  }
  if (right_rows) {
    request.right_rows = right_rows->view().data<std::uint64_t>();
    request.right_rows_bytes = count * sizeof(std::uint64_t);
  } else {
    request.right_row = right.constant_row;
  }
  if (radii.has_value()) {
    if (!dwithin || radii->values.type().id() != ::cudf::type_id::FLOAT64 ||
        radii->values.size() != rows || radii->valid.type().id() != ::cudf::type_id::BOOL8 ||
        radii->valid.size() != rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_DWithin radius column");
    }
    request.radii = radii->values.data<double>();
    request.radii_bytes = count * sizeof(double);
    if (modes == nullptr) {
      request.radii_valid = radii->valid.data<std::uint8_t>();
      request.radii_valid_bytes = count;
    }
  }
  request.radius = radius.value_or(0.0);
  std::unique_ptr<::cudf::column> mode_codes;
  if (modes != nullptr) {
    // A per-pair mode carries the radius presence: radii_valid stays absent.
    mode_codes = boolean_codes(*modes, radii.has_value() ? &radii->valid : nullptr,
                               CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHERE, CUGEO_GEOMETRY_CUDA_DISTANCE_WGS84_SPHEROID,
                               env.stream, env.mr);
    request.modes = mode_codes->view().data<std::uint8_t>();
    request.modes_bytes = count;
  }
  request.values = values->mutable_view().head<void>();
  request.values_bytes = count * (dwithin ? 1 : sizeof(double));
  request.valid = valid->mutable_view().data<std::uint8_t>();
  request.valid_bytes = count;
  std::unique_ptr<::cudf::column> raised;
  if (env.row_errors != nullptr) {
    raised = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, rows,
                                       ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
    request.raised = raised->mutable_view().data<std::uint8_t>();
    request.raised_bytes = count;
  }
  request.cuda_context = env.cuda_context;
  request.device_ordinal = env.device_ordinal;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const subject = dwithin ? "measure ST_DWithin pairs" : "measure ST_Distance pairs";
  env.spatial_call(subject);
  cugeo_geometry_cuda_stats call = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  auto const status = cugeo_geometry_cuda_measure_distance_pairs_device(env.spatial, left.handle, right.handle,
                                                          &request, &call, &diagnostic);
  if (stats != nullptr) *stats = call;
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw_paired_spatial_failure(status, diagnostic, left, right, subject);
  if (raised != nullptr) add_row_marks(env, raised->view());
  return value_column(bool_column_with_validity(env, std::move(values), valid->view(),
                                                static_cast<::cudf::size_type>(call.matched_pairs)));
}

}
