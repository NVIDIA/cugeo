// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_values_internal.hpp"

#include "stage_plan/stage_row_errors.hpp"

#include "api_boundary.hpp"
#include "parquet_column_view.hpp"
#include "spatial_status.hpp"
#include "wkb_record_errors.hpp"

#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_uvector.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <optional>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

Column wkb_is_empty(Env& env, Column const& wkb, Frame const& relation, Expr const& decode) {
  if (wkb.kind == Column::Kind::kScalar && !wkb.scalar->is_valid(env.stream)) {
    return scalar_column(
        std::make_unique<::cudf::numeric_scalar<bool>>(false, false, env.stream, env.mr));
  }
  if (wkb.kind == Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_IsEmpty WKB operand is a geometry");
  }
  if (relation.rows == 0) {
    return value_column(::cudf::make_empty_column(::cudf::type_id::BOOL8));
  }
  std::shared_ptr<::cudf::column> keep;
  auto const view = as_column(env, wkb, relation.rows, keep);
  if (view.type().id() != ::cudf::type_id::STRING || view.size() != relation.rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_IsEmpty WKB operand layout");
  }
  auto const rows = static_cast<std::uint64_t>(view.size());
  auto const bytes = parquet_byte_span(view, true, env.stream);

  auto desc = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
  desc.kind = CUGEO_GEOMETRY_CUDA_ANY;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> empty_offsets;
  if (auto const described = cugeo::geometry::cudf_interop::describe_wkb_column(
          view, bytes, env.stream, env.mr, &desc, &empty_offsets, &diagnostic);
      described != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw StatusError(map_geometry_decode_status(described, 0),
                      std::string{spatial_diagnostic_message(diagnostic, "CugeoGeometryCuda WKB row states")});
  }
  if (!decode.wkb_explicit_srid) desc.flags |= CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID;
  desc.identity.hi = 1;
  desc.identity.lo = rows;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  desc.identity.srid = decode.wkb_srid;
  if (decode.wkb_explicit_srid) desc.flags |= CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID;
  desc.cuda_context = env.cuda_context;
  desc.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  desc.device_ordinal = env.device_ordinal;
  auto report = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_decode_report>();
  desc.report = &report;

  // In row-error mode a malformed record reads as NULL, and its row status
  // names it.
  auto const admit = env.row_errors != nullptr;
  std::optional<rmm::device_uvector<std::uint8_t>> statuses;
  if (admit) {
    desc.flags |= CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED;
    statuses.emplace(rows, env.stream, env.mr);
    desc.row_status = statuses->data();
    desc.row_status_bytes = rows;
  }

  rmm::device_uvector<std::uint8_t> states(rows, env.stream, env.mr);
  auto out = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_states_desc>();
  out.row_states = states.data();
  out.row_states_bytes = rows;
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("WKB row states");
  auto const status =
      cugeo_geometry_cuda_geometry_wkb_states_device(env.spatial, &desc, &out, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    // A malformed record (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR from the scan, whose report
    // names its lowest row) raises its record's error, a row error under a
    // LIMIT's scope; any other failure fails the query as the adapter's
    // decode does.
    if (status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && report.row_statuses_final == 1 &&
        report.failed_rows != 0) {
      auto error = wkb_record_error(static_cast<std::uint8_t>(report.first_failure_status));
      error.mark_row_rejection();
      throw error;
    }
    throw StatusError(wkb_decode_status(status, desc),
                      std::string{spatial_diagnostic_message(diagnostic, "CugeoGeometryCuda WKB row states")});
  }
  check_wkb_source_declaration(env, wkb, relation, report);
  // The scan completed on the SDK stream before returning; the states are
  // read on env.stream after it.
  ::cudf::column_view const state_view{::cudf::data_type{::cudf::type_id::UINT8},
                                     static_cast<::cudf::size_type>(rows), states.data(),
                                     nullptr, 0};
  ::cudf::numeric_scalar<std::uint8_t> const empty{CUGEO_GEOMETRY_CUDA_EMPTY, true, env.stream};
  auto result = ::cudf::binary_operation(state_view, empty, ::cudf::binary_operator::EQUAL,
                                       ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                       env.mr);
  if (view.nullable()) {
    result->set_null_mask(::cudf::copy_bitmask(view, env.stream, env.mr), view.null_count(),
                          env.stream);
  }
  if (admit && report.failed_rows != 0) {
    ::cudf::column_view const status_view{::cudf::data_type{::cudf::type_id::UINT8},
                                        static_cast<::cudf::size_type>(rows), statuses->data(),
                                        nullptr, 0};
    ::cudf::numeric_scalar<std::uint8_t> const first_failure{CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE, true,
                                                           env.stream};
    auto const rejected = ::cudf::binary_operation(
        status_view, first_failure, ::cudf::binary_operator::GREATER_EQUAL,
        ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
    if (!mark_rows(env, rejected->view())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "admitted WKB rows without a row status");
    }
    auto valid = ::cudf::unary_operation(rejected->view(), ::cudf::unary_operator::NOT, env.stream,
                                       env.mr);
    if (view.nullable()) {
      auto const present = ::cudf::is_valid(view, env.stream, env.mr);
      valid = ::cudf::binary_operation(valid->view(), present->view(),
                                     ::cudf::binary_operator::LOGICAL_AND,
                                     ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
    }
    result = bool_column_with_validity(env, std::move(result), valid->view());
  }
  // `states` and `statuses` are freed on env.stream, after the comparisons
  // that read them.
  return value_column(std::move(result));
}

}
