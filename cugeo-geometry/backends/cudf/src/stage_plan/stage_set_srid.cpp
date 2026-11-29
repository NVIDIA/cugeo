// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "geometry_literal_contract.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cstdint>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

Column set_srid_geometry(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto value = evaluate(env, arguments[0], relation);
  if (value.kind != Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_SetSRID operand");
  }
  auto const& label = env.plan.operation(env.plan.expressions()[arguments[1]].op_index);
  // STRICT: a NULL label makes every row NULL.
  if (label.value_valid == 0) {
    value.geometry.constant = true;
    value.geometry.null_constant = true;
    return value;
  }
  auto const& geometry = value.geometry;
  if (geometry.constant && geometry.null_constant) return value;
  if (geometry.unavailable) {
    not_executable(
        "a geometry function's operand is unavailable (streamed rows not kept past a stage "
        "breaker)");
  }
  auto const srid = canonical_postgis_srid(
      static_cast<std::int32_t>(static_cast<std::int64_t>(label.value_bits)));
  auto identity = derived_identity(env, geometry);
  if (identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_UNIFORM && identity.srid == srid) return value;
  identity.srid = srid;
  identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
  auto const key = constant_geometry_key(expression, static_cast<std::uint32_t>(srid), {&geometry});
  if (key.has_value()) {
    if (auto const* known = computed_constant(env, *key)) return known->value;
  }
  inspect_pending_geometry(env, geometry);

  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
  request.identity = identity;
  if (env.plan.source_geometry(arguments[0]))
    request.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE;
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* relabeled{};
  env.spatial_call("relabel geometry");
  auto const status = cugeo_geometry_cuda_geometry_relabel_device(env.spatial, geometry.handle, &request,
                                                    &relabeled, &stats, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "relabel geometry");
  CarriedGeometry::Owned owned{relabeled};
  auto const info = inspected_geometry(env, owned.get(), "inspect relabeled geometry");
  auto result = publish_row_preserving_geometry(value, std::move(owned), identity, info);
  if (key.has_value()) remember_constant(env, *key, result, {&geometry});
  return result;
}

}
