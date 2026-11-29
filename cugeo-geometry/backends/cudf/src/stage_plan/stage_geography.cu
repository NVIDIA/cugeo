// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_values_internal.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/metadata/geoarrow.h>
#ifdef CUGEO_GEOMETRY_CUDF_HAS_PROJ
#include <cugeo/proj/crs.h>
#endif
#include <cudf/column/column_factories.hpp>
#include <memory>
#include <string>

namespace cugeo::geometry::cudf::detail::stage::values_internal {
namespace {

void require_geographic_crs(std::int32_t srid) {
  if (srid == 0 || srid == 4326) return;
#ifdef CUGEO_GEOMETRY_CUDF_HAS_PROJ
  auto const authority = cugeo::geometry::metadata::postgisAuthority(srid);
  if (!authority.has_value()) not_executable("missing capability: geography CRS authority is unavailable");
  auto const name = authority->authority;
  if (name.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") != std::string_view::npos)
    not_executable("missing capability: geography CRS authority identifier");
  auto const request = std::string{"{\"format\":\"authority\",\"authority\":\""} +
      std::string{name} + "\",\"code\":\"" + std::to_string(authority->code) + "\"}";
  cugeo_proj_error error{};
  error.abi_size = sizeof(error);
  cugeo_proj_crs* raw{};
  auto status = cugeo_proj_crs_create(request.c_str(), 0, 0, nullptr, &raw, &error);
  std::unique_ptr<cugeo_proj_crs, decltype(&cugeo_proj_crs_release)> crs{raw, cugeo_proj_crs_release};
  if (status != CUGEO_PROJ_SUCCESS)
    not_executable(std::string{"missing capability: geography CRS cannot be resolved by cugeo-proj: "} + error.message);
  std::uint32_t geographic{};
  status = cugeo_proj_crs_is_geographic(crs.get(), &geographic, &error);
  if (status != CUGEO_PROJ_SUCCESS)
    not_executable("missing capability: geography CRS cannot be inspected by cugeo-proj");
  if (geographic == 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_GEOGRAPHY_CRS, "Only lon/lat coordinate systems are supported in geography.");
#else
  not_executable("missing capability: geography CRS inspection requires an installed cugeo-proj runtime");
#endif
}

Column gather_geography_input(Env& env, Column const& source, Frame const& relation) {
  inspect_pending_geometry(env, source.geometry);
  PositionalGeometry gathered;
  if (source.geometry.constant) {
    auto rows = constant_column(::cudf::data_type{::cudf::type_id::UINT64},
                                source.geometry.constant_row, 1, env.stream, env.mr);
    gathered.identity = derived_identity(env, source.geometry);
    gathered.geometry = gather_geometry_rows(env, source.geometry.handle, rows->view(), gathered.identity);
  } else {
    gathered = gather_positional(env, relation, source.geometry);
  }
  const auto info = inspected_geometry(env, gathered.geometry.get(), "inspect gathered geography input");
  auto result = publish_positional_geometry(env, std::move(gathered.geometry), info,
      gathered.identity, source.geometry.constant ? 1 : relation.rows);
  result.geometry.constant = source.geometry.constant;
  return result;
}

}  // namespace

Column to_geography(Env& env, Expr const& expression, Frame const& relation) {
  auto value = evaluate(env, env.plan.call_arguments(expression)[0], relation);
  auto const& geometry = value.geometry;
  if (relation.rows == 0 || geometry.null_constant) return value;
  if (geometry.unavailable) not_executable("missing capability: geography operand is unavailable");
  // Geography reads one uniform SRID; per-value labels are planar Geometry only.
  if (geometry_identity(env, geometry).srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE)
    not_executable("missing capability: geography construction from per-value SRID labels");
  auto identity = derived_identity(env, geometry);
  auto const srid = static_cast<std::uint32_t>(geographic_srid(identity.srid));
  auto const cache_source = geometry;
  auto const key = constant_geometry_key(expression, srid, {&cache_source});
  if (key.has_value()) {
    if (auto const* known = computed_constant(env, *key)) return known->value;
  }
  try {
    require_geographic_crs(identity.srid);
  } catch (StatusError const& error) {
    // The CRS refusal belongs to the rows whose geometry is present.
    auto const present = present_relation_rows(env, relation, geometry);
    if (!any_marked(env, present->view())) return value;
    if (error.status() != CUGEO_GEOMETRY_CUDF_INVALID_GEOGRAPHY_CRS || env.row_errors == nullptr) throw;
    (void)mark_rows(env, present->view());
    value.geometry.constant = true;
    value.geometry.null_constant = true;
    return value;
  }
  identity.srid = static_cast<std::int32_t>(srid);
  if (geometry.constant ? geometry.rows != 1 : !geometry_dense(relation, geometry))
    value = gather_geography_input(env, value, relation);
  inspect_pending_geometry(env, geometry);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
  request.identity = identity;
  request.cuda_context = env.cuda_context;
  request.device_ordinal = env.device_ordinal;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* output{};
  env.spatial_call("construct geography");
  auto const status = cugeo_geometry_cuda_geometry_to_geography_device(env.spatial, geometry.handle, &request,
                                                         &output, &stats, &diagnostic);
  CarriedGeometry::Owned owned{output};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "construct geography");
  auto const info = inspected_geometry(env, owned.get(), "inspect geography");
  auto result = publish_row_preserving_geometry(value, std::move(owned), identity, info);
  if (key.has_value()) remember_constant(env, *key, result, {&cache_source});
  return result;
}

}  // namespace cugeo::geometry::cudf::detail::stage::values_internal
