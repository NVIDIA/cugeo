// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns demanded WKB decoding into positional geometry. The SDK validates and
// decodes bytes; source declarations remain independent of result type facts.
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "parquet_column_view.hpp"
#include "spatial_status.hpp"
#include "wkb_record_errors.hpp"

#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar.hpp>

#include <algorithm>
#include <limits>
#include <string>

namespace cugeo::geometry::cudf::detail::stage::values_internal {
namespace {

std::string dataset_row(Env& env, Column const& source, Frame const& frame,
                        std::uint64_t row) {
  if (row == std::numeric_limits<std::uint64_t>::max()) return {};
  if (row >= static_cast<std::uint64_t>(frame.rows))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "WKB diagnostic row");
  if (source.wkb_source_row != nullptr) {
    auto const mapped = static_cast<::cudf::numeric_scalar<std::uint64_t> const&>(
        *source.wkb_source_row).value(env.stream);
    return " at dataset row " + std::to_string(mapped);
  }
  GeometryColumn alignment;
  alignment.lineage = source.wkb_lineage.value_or(0);
  auto const& ids = geometry_ids(frame, alignment);
  if (ids == nullptr) return {};
  std::uint64_t mapped{};
  require_cuda(cudaMemcpyAsync(&mapped, ids->view().data<std::uint64_t>() + row,
                              sizeof(mapped), cudaMemcpyDeviceToHost, env.stream.get()),
               "WKB diagnostic dataset row");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "WKB diagnostic dataset row");
  return " at dataset row " + std::to_string(mapped);
}

}

void check_wkb_source_declaration(Env& env, Column const& wkb, Frame const& frame,
                                  cugeo_geometry_cuda_cuda_wkb_decode_report const& report) {
  auto const declared = wkb.wkb_declared_family_mask;
  if (declared == 0 || (report.family_mask & ~declared) == 0) return;
  auto row = std::numeric_limits<std::uint64_t>::max();
  if ((report.family_mask & ~declared & CUGEO_GEOMETRY_CUDA_FAMILY_POINT) != 0) row = report.first_point_row;
  auto const regions = report.family_mask & ~CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
  if (regions != 0 && (regions & declared) == 0) row = std::min(row, report.first_region_row);
  throw StatusError(CUGEO_GEOMETRY_CUDF_DATA_CONTRACT, "WKB source declaration excludes observed families " +
      std::to_string(report.family_mask) + dataset_row(env, wkb, frame, row));
}

Column decode_wkb(Env& env, Column const& wkb, Frame const& frame, Expr const& decode) {
  std::shared_ptr<::cudf::column> keep;
  auto const view = as_column(env, wkb, frame.rows, keep);
  if (view.type().id() != ::cudf::type_id::STRING || view.size() != frame.rows)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "WKB decode column layout");
  auto desc = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_column_desc>();
  desc.kind = CUGEO_GEOMETRY_CUDA_ANY;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo::geometry::cudf_interop::byte_span bytes;
  if (frame.rows != 0) bytes = parquet_byte_span(view, true, env.stream);
  std::unique_ptr<::cudf::column> empty_offsets;
  auto const described = cugeo::geometry::cudf_interop::describe_wkb_column(
      view, bytes, env.stream, env.mr, &desc, &empty_offsets, &diagnostic);
  if (described != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw StatusError(map_geometry_decode_status(described, decode.wkb_srid),
                      std::string{spatial_diagnostic_message(diagnostic, "describe WKB decode")});
  if (!decode.wkb_collect_member && !decode.wkb_preserve_axes)
    desc.flags |= CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY;
  desc.flags |= decode.wkb_explicit_srid ? CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID : CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID;
  desc.identity.hi = 1;
  desc.identity.lo = env.positional_ids;
  desc.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  desc.identity.srid = decode.wkb_srid;
  desc.cuda_context = env.cuda_context;
  desc.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  desc.device_ordinal = env.device_ordinal;
  auto report = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_wkb_decode_report>();
  desc.report = &report;
  cugeo_geometry_cuda_geometry* decoded{};
  env.spatial_call("decode demanded WKB");
  auto const status = cugeo_geometry_cuda_geometry_decode_wkb_device(env.spatial, &desc, &decoded,
                                                       nullptr, &diagnostic);
  CarriedGeometry::Owned owned{decoded};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    auto const row = report.failed_rows != 0 ? report.first_failure_row
                                           : std::numeric_limits<std::uint64_t>::max();
    throw StatusError(wkb_decode_status(status, desc),
                      std::string{spatial_diagnostic_message(diagnostic, "decode demanded WKB")} +
                          dataset_row(env, wkb, frame, row));
  }
  if (!decode.wkb_preserve_axes && (report.axes_mask & CUGEO_GEOMETRY_CUDA_AXES_MASK_XYM) != 0 && decode.wkb_names_m)
    not_executable("GeometryType of an XYM record decoded as planar XY");
  if (!decode.wkb_preserve_axes && (report.axes_mask & ~CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) != 0 &&
      decode.wkb_keeps_axes)
    not_executable("a result geometry, geometry ORDER BY key or ST_Collect member keeps Z/M "
                   "ordinates");
  auto const declared = wkb.wkb_declared_family_mask;
  if ((report.family_mask & (CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOINT | CUGEO_GEOMETRY_CUDA_FAMILY_MULTILINESTRING)) != 0 &&
      !decode.wkb_every_family_consumer &&
      (declared == 0 || (report.family_mask & ~declared) == 0))
    not_executable("decode-only geometry family has an unsupported consumer");
  check_wkb_source_declaration(env, wkb, frame, report);
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const inspected = cugeo_geometry_cuda_geometry_get_info(env.spatial, decoded, &info, &diagnostic);
  if (inspected != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(inspected, diagnostic, "inspect decoded WKB");
  auto carried = std::make_shared<CarriedGeometry>();
  ::cudf::numeric_scalar<std::uint64_t> first{env.positional_ids, true, env.stream, env.mr};
  carried->ids = std::shared_ptr<::cudf::column>(::cudf::sequence(frame.rows, first, env.stream, env.mr).release());
  env.positional_ids += static_cast<std::uint64_t>(frame.rows);
  carried->geometry = std::move(owned);
  carried->identity = info.identity;
  Column result;
  result.kind = Column::Kind::kGeometry;
  result.geometry.handle = carried->geometry.get();
  result.geometry.rows = static_cast<std::uint64_t>(frame.rows);
  result.geometry.kind = info.kind;
  result.geometry.family_mask = info.family_mask;
  result.geometry.carried = std::move(carried);
  result.geometry.positional = true;
  return result;
}

}
