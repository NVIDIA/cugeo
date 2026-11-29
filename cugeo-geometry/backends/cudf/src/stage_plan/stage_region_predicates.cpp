// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_join_rows.hpp"
#include "stage_plan/stage_region_pair_source.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cuda_runtime_api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace cugeo::geometry::cudf::detail::stage::values_internal {
namespace {

struct IndexRelease final {
  void operator()(cugeo_geometry_cuda_index* index) const noexcept { cugeo_geometry_cuda_index_release(index); }
};
using IndexOwner = std::unique_ptr<cugeo_geometry_cuda_index, IndexRelease>;

// An index over the geometry rows of `geometry`, each its own group key;
// only `row` when one is given.
IndexOwner prepare(Env& env, GeometryColumn const& geometry, std::optional<std::uint64_t> row,
                   cugeo_geometry_cuda_index_info& info, cugeo::geometry::cuda::result& selection) {
  auto group_keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
  group_keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
  group_keys.rows = geometry.rows;
  cugeo_geometry_cuda_index* raw{};
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_status status{};
  char const* subject = "prepare constant-region predicate index";
  if (!row.has_value()) {
    env.spatial_call(subject);
    status = cugeo_geometry_cuda_index_prepare(env.spatial, geometry.handle, &group_keys, &raw, &stats,
                                 &diagnostic);
  } else {
    auto device_row = constant_column(::cudf::data_type{::cudf::type_id::UINT64}, *row, 1,
                                      env.stream, env.mr);
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
    request.count = 1;
    request.rows = device_row->view().data<std::uint64_t>();
    request.rows_bytes = sizeof(std::uint64_t);
    request.cuda_context = env.cuda_context;
    request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
    request.device_ordinal = env.device_ordinal;
    cugeo_geometry_cuda_result* mask{};
    env.spatial_call("select the constant region");
    status = cugeo_geometry_cuda_region_selection_create_device(env.spatial, geometry.handle, &request, &mask,
                                                  nullptr, &diagnostic);
    selection.reset(mask);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "select the constant region");
    }
    auto telemetry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
    diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call(subject);
    status = cugeo_geometry_cuda_index_prepare_selected(env.spatial, geometry.handle, selection.get(),
                                          &group_keys, &raw, &telemetry, &stats, &diagnostic);
  }
  IndexOwner index{raw};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, subject);
  info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("inspect constant-region predicate index");
  status = cugeo_geometry_cuda_index_get_info(index.get(), &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "inspect constant-region predicate index");
  }
  return index;
}

}

Column region_constant_predicate(Env& env, Call call, GeometryColumn const& rows,
                                 GeometryColumn const& constant, bool constant_first,
                                 Frame const& relation) {
  if (!region_pair_geometry_for(rows, call) || !region_pair_geometry_for(constant, call)) {
    std::string reason = "a topology predicate between a per-row operand and a constant "
                         "needs Point, LineString, Polygon or MultiPolygon operands; observed "
                         "families ";
    reason += family_names(rows.family_mask);
    reason += " and ";
    reason += family_names(constant.family_mask);
    not_executable(reason);
  }
  auto const count = static_cast<::cudf::size_type>(rows.rows);
  if (count != 0 && geometry_row_state(env, constant, constant.constant_row) == CUGEO_GEOMETRY_CUDA_EMPTY) {
    return constant_first ? region_pairs_predicate(env, call, constant, rows, relation)
                          : region_pairs_predicate(env, call, rows, constant, relation);
  }
  auto per_row = constant_column(::cudf::data_type{::cudf::type_id::BOOL8}, 0, count, env.stream,
                                 env.mr);
  // Without a nonempty row on either side nothing pairs: every present row
  // is FALSE (an EMPTY operand satisfies no topology predicate).
  if (count != 0 && rows.family_mask != 0 &&
      geometry_row_state(env, constant, constant.constant_row) == CUGEO_GEOMETRY_CUDA_NONEMPTY) {
    auto rows_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
    auto constant_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
    cugeo::geometry::cuda::result rows_selection;
    cugeo::geometry::cuda::result constant_selection;
    auto const rows_index = prepare(env, rows, std::nullopt, rows_info, rows_selection);
    auto const constant_index =
        prepare(env, constant, constant.constant_row, constant_info, constant_selection);
    // The cursor decides `left operation right` in the call's own order.
    auto source = constant_first
                      ? region_pair_source(env, constant_index.get(), constant_info,
                                           rows_index.get(), rows_info,
                                           spatial_operation(call), false)
                      : region_pair_source(env, rows_index.get(), rows_info,
                                           constant_index.get(), constant_info,
                                           spatial_operation(call), false);
    // One constant row: at most one pair per geometry row.
    auto capacity = std::max<std::uint64_t>(1, rows.rows);
    while (auto batch = source->next(env, capacity)) {
      auto& matched = constant_first ? batch->regions : batch->points;
      if (matched->size() == 0) continue;
      auto const yes =
          constant_column(::cudf::data_type{::cudf::type_id::BOOL8}, 1, matched->size(), env.stream,
                          env.mr);
      auto scattered = ::cudf::scatter(::cudf::table_view{{yes->view()}}, matched->view(),
                                     ::cudf::table_view{{per_row->view()}}, env.stream, env.mr);
      per_row = std::move(scattered->release().front());
    }
  }
  if (count != 0) {
    auto const present = present_rows(env, rows);
    if (present != nullptr) {
      per_row = bool_column_with_validity(env, std::move(per_row), present->view());
    }
  }
  return align_to_relation(env, relation, rows, std::move(per_row));
}

Column region_pairs_predicate(Env& env, Call call, GeometryColumn const& left,
                              GeometryColumn const& right, Frame const& relation,
                              std::optional<std::array<::cudf::column_view, 2>> maps) {
  if (!region_pair_geometry_for(left, call) || !region_pair_geometry_for(right, call)) {
    std::string reason = "a per-pair topology predicate needs Point, LineString, Polygon or "
                         "MultiPolygon operands; observed families ";
    reason += family_names(left.family_mask);
    reason += " and ";
    reason += family_names(right.family_mask);
    not_executable(reason);
  }
  auto const rows = static_cast<std::uint64_t>(relation.rows);
  if (rows == 0) {
    return value_column(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::BOOL8}));
  }
  auto const left_rows = maps ? nullptr : paired_rows(env, relation, left);
  auto const right_rows = maps || (same_geometry(left, right) && !left.occurrences && !right.occurrences)
                              ? nullptr : paired_rows(env, relation, right);
  auto describe = [&](auto& request) {
    request.count = rows;
    request.left_rows = (maps ? (*maps)[0] : left_rows->view()).data<std::uint64_t>();
    request.right_rows = (maps ? (*maps)[1] : (right_rows ? right_rows : left_rows)->view()).data<std::uint64_t>();
    request.left_rows_bytes = rows * sizeof(std::uint64_t);
    request.right_rows_bytes = rows * sizeof(std::uint64_t);
    request.cuda_context = env.cuda_context;
    request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
    request.device_ordinal = env.device_ordinal;
  };
  cugeo_geometry_cuda_result* result{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  cugeo_geometry_cuda_status status{};
  char const* subject{};
  if (call == Call::kIntersects ||
      (call == Call::kContains && left.kind == CUGEO_GEOMETRY_CUDA_REGION && right.kind == CUGEO_GEOMETRY_CUDA_REGION)) {
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
    describe(request);
    subject = "evaluate selected region predicate";
    env.spatial_call(subject);
    status = cugeo_geometry_cuda_evaluate_selected_region_pairs_device(env.spatial, left.handle, right.handle,
                                                         spatial_operation(call), &request,
                                                         &result, env.collect_pair_predicate_stats ? &stats : nullptr,
                                                         &diagnostic);
  } else {
    auto left_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
    auto right_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
    cugeo::geometry::cuda::result left_selection;
    cugeo::geometry::cuda::result right_selection;
    auto const left_index = prepare(env, left, std::nullopt, left_info, left_selection);
    auto const right_index = right.handle == left.handle
                                 ? IndexOwner{}
                                 : prepare(env, right, std::nullopt, right_info, right_selection);
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_region_pairs_desc>();
    request.operation = spatial_operation(call);
    describe(request);
    subject = "evaluate per-pair region predicate";
    env.spatial_call(subject);
    status = cugeo_geometry_cuda_evaluate_region_pairs_device(
        env.spatial, left_index.get(), right_index ? right_index.get() : left_index.get(),
        &request, &result, &stats, &diagnostic);
  }
  cugeo::geometry::cuda::result owned{result};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw_paired_spatial_failure(status, diagnostic, left, right, subject);
  count_pair_predicate(env, rows, stats);
  return value_column(boolean_result(env, owned.get(), rows));
}

}
