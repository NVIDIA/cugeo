// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CUGEO_GEOMETRY_CUDF_TRANSFORM_SRID and CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE are row errors: in
// row-error mode the rows that raise them are marked, their values are
// unspecified, and only the other failures raise.

#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_transform_kernels.hpp"
#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "coordinate_transforms.hpp"
#include "cuda_failure.hpp"
#include "geometry_storage_spans.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"

#include <rmm/device_uvector.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>

namespace cugeo::geometry::cudf::detail::stage::values_internal {
namespace {

// The reference's reserved SRIDs at or above 999000 that name a projection:
// world Mercator, the UTM zones, the
// polar Lambert azimuthal and stereographic projections and the LAEA bands.
bool reserved_projection(std::int32_t srid) noexcept {
  return (srid >= 999000 && srid <= 999062) || (srid >= 999101 && srid <= 999282);
}

// The reference's error when `srid` resolves to no CRS: the catalog below 999000,
// the reserved projections at or above it.
std::optional<std::string> resolve_error(std::int32_t srid,
                                         CoordinateTransforms const& transforms) {
  if (srid < 999000) {
    if (transforms.definition(srid).has_value()) return std::nullopt;
    return "Cannot find SRID (" + std::to_string(srid) + ") in spatial_ref_sys";
  }
  if (reserved_projection(srid)) return std::nullopt;
  if (srid == 999283) return "Unknown yzone encountered!";
  return "Invalid reserved SRID (" + std::to_string(srid) + ")";
}

// The reference's CUGEO_GEOMETRY_CUDF_TRANSFORM_SRID error for a non-NULL row, in its guard
// order: a zero target, a zero source, then, unless the SRIDs are equal, the
// source and the target resolving.
std::optional<std::string> guard_error(std::int32_t source, std::int32_t target,
                                       CoordinateTransforms const& transforms) {
  if (target == 0) return "ST_Transform: 0 is an invalid target SRID";
  if (source == 0) return "ST_Transform: Input geometry has unknown (0) SRID";
  if (source == target) return std::nullopt;
  if (auto error = resolve_error(source, transforms)) return error;
  return resolve_error(target, transforms);
}

// The CRS definition a resolved SRID runs with; CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE when the
// catalog stores it without one or it is a reserved projection, whose
// definition the reference builds itself.
std::string_view runnable_definition(std::int32_t srid, CoordinateTransforms const& transforms) {
  auto const definition = srid < 999000 ? transforms.definition(srid) : std::nullopt;
  if (!definition.has_value() || definition->empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                      "spatial:transform has no CRS definition for SRID " + std::to_string(srid));
  }
  return *definition;
}

constexpr std::uint32_t cause_bit(std::uint8_t cause) noexcept { return 1u << cause; }

// The failure causes of a vertex PROJ rejects, which raise the reference's error.
constexpr std::uint32_t kRejectedCauses = cause_bit(kProjFailureOperationDomain) |
                                          cause_bit(kProjFailureOutsideGrid) |
                                          cause_bit(kProjFailureGridNodata);
constexpr std::uint32_t kKnownCauses =
    cause_bit(kProjFailureNone) | cause_bit(kProjFailureInvalidInput) | kRejectedCauses |
    cause_bit(kProjFailureNumerical) | cause_bit(kProjFailureImplementationLimits);

// The cugeo_geometry_cudf_status of the union of the failure causes (bit 1 << cause) of the
// demanded vertices. A vertex PROJ rejects raises the reference's error, which no
// other row's outcome changes; a vertex cugeo-proj fails under a bound of its
// own, or numerically, is a capability gap. A cause this stage does not know
// is an internal failure.
void raise_row_failures(std::uint32_t found) {
  if ((found & ~kKnownCauses) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_Transform: unknown cugeo-proj failure cause");
  }
  if ((found & cause_bit(kProjFailureInvalidInput)) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_Transform: nonfinite coordinate in geometry");
  }
  if ((found & kRejectedCauses) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TRANSFORM_COORDINATE, "transform: Invalid coordinate");
  }
  if ((found & cause_bit(kProjFailureImplementationLimits)) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                      "spatial:transform: a coordinate lies outside cugeo-proj's implementation "
                      "bounds for the selected operation");
  }
  if ((found & cause_bit(kProjFailureNumerical)) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                      "spatial:transform: cugeo-proj could not transform a coordinate within its "
                      "numerical contract");
  }
}

// The union of the failure causes of the vertices of `storage` whose row has
// no flag in `excluded` (every vertex when it is null), read back on `stream`.
std::uint32_t vertex_causes(cugeo_geometry_cuda_geometry_desc const& storage, std::uint8_t const* cause,
                            std::uint8_t const* excluded, Env& env) {
  rmm::device_uvector<std::uint32_t> found(1, env.stream, env.mr);
  require_cuda(cudaMemsetAsync(found.data(), 0, sizeof(std::uint32_t), env.stream.get()),
               "clear ST_Transform failure causes");
  vertex_value_bits(storage, cause, excluded, found.data(), env.stream);
  std::uint32_t found_bits{};
  require_cuda(cudaMemcpyAsync(&found_bits, found.data(), sizeof(found_bits),
                               cudaMemcpyDeviceToHost, env.stream.get()),
               "read ST_Transform failure causes");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "read ST_Transform failure causes");
  return found_bits;
}

// Fills the result geometry: a copy of every span of `source`, with the
// transformed XY written over the vertices whose status is ok.
struct TransformFill final {
  cugeo_geometry_cuda_geometry_desc const* source{};
  double const* xy{};
  std::uint8_t const* status{};
  ::cuda::stream_ref stream;
  std::exception_ptr failure;
};

int fill_transformed(void* state, cugeo_geometry_cuda_cuda_geometry_desc const* storage) {
  auto& fill = *static_cast<TransformFill*>(state);
  try {
    auto target = storage->geometry;
    auto source = *fill.source;
    void const* sources[kGeometryStorageSpans]{};
    each_geometry_span(source, [&](std::size_t span, void const*& pointer, std::uint64_t) {
      sources[span] = pointer;
    });
    each_geometry_span(target, [&](std::size_t span, void const*& pointer, std::uint64_t bytes) {
      if (bytes == 0) return;
      require_cuda(cudaMemcpyAsync(const_cast<void*>(pointer), sources[span], bytes,
                                   cudaMemcpyDeviceToDevice, fill.stream.get()),
                   "copy ST_Transform geometry storage");
    });
    if (fill.xy != nullptr) {
      write_transformed(const_cast<double*>(target.coordinates), fill.xy, fill.status,
                        target.vertices, fill.stream);
    }
    return 0;
  } catch (...) {
    fill.failure = std::current_exception();
    return 1;
  }
}

}  // namespace

Column transform_geometry(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto value = evaluate(env, arguments[0], relation);
  if (value.kind != Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_Transform operand");
  }
  auto const& target_literal = env.plan.operation(env.plan.expressions()[arguments[1]].op_index);
  // STRICT: a NULL target makes every row NULL.
  if (target_literal.value_valid == 0) {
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
  inspect_pending_geometry(env, geometry);
  if (env.coordinate_transforms == nullptr) {
    not_executable("spatial:transform requires a coordinate transformation executor");
  }
  auto const& transforms = *env.coordinate_transforms;
  auto const target = static_cast<std::int32_t>(static_cast<std::int64_t>(target_literal.value_bits));
  auto identity = derived_identity(env, geometry);
  auto const source = identity.srid;
  auto const selected = selected_rows(env, relation, geometry);
  auto const demanded = relation.rows == 0 && !geometry.constant
                            ? std::uint8_t{CUGEO_GEOMETRY_CUDA_NULL}
                            : geometry_largest_state(env, geometry, selected.get());
  if (demanded != CUGEO_GEOMETRY_CUDA_NULL) {
    if (auto const error = guard_error(source, target, transforms)) {
      if (env.row_errors == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_TRANSFORM_SRID, *error);
      // Every non-NULL row, EMPTY included, raises the guard's error.
      mark_geometry_rows(env, relation, geometry, present_rows(env, geometry));
      value.geometry.constant = true;
      value.geometry.null_constant = true;
      return value;
    }
  }
  if (source == target) return value;
  std::optional<CoordinateOperation> operation;
  if (demanded != CUGEO_GEOMETRY_CUDA_NULL) {
    auto const from = runnable_definition(source, transforms);
    auto const to = runnable_definition(target, transforms);
    if (demanded == CUGEO_GEOMETRY_CUDA_NONEMPTY) operation = transforms.prepare(from, to);
  }
  identity.srid = target;

  auto storage = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
  storage.geometry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  auto lease = sdk_device_lease(env.retained_leases);
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  env.spatial_call("borrow geometry storage");
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_storage_device(geometry.handle, stream, &storage, out,
                                                    diagnostic);
      },
      "borrow geometry storage");
  auto const& view = storage.geometry;
  // WKB storage (a GeometryCollection row, a repaired geometry) keeps its
  // coordinates inside the records; only an EMPTY or NULL demand copies it.
  if (operation.has_value() && view.kind == CUGEO_GEOMETRY_CUDA_WKB) {
    not_executable("spatial:transform over WKB geometry storage (a GeometryCollection row or a "
                   "repaired geometry)");
  }
  auto const vertices = view.kind == CUGEO_GEOMETRY_CUDA_WKB ? std::size_t{0} : static_cast<std::size_t>(view.vertices);
  if (view.kind != CUGEO_GEOMETRY_CUDA_WKB &&
      (view.coordinate_stride_bytes != 32 || view.coordinates_bytes != view.vertices * 32)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_Transform coordinate storage layout");
  }
  rmm::device_uvector<double> xy(0, env.stream, env.mr);
  rmm::device_uvector<std::uint8_t> status(0, env.stream, env.mr);
  if (operation.has_value() && vertices != 0) {
    xy.resize(vertices * 2, env.stream);
    status.resize(vertices, env.stream);
    rmm::device_uvector<std::uint8_t> cause(vertices, env.stream, env.mr);
    // Point storage keeps a placeholder vertex for each NULL and EMPTY row,
    // which must never reach cugeo-proj; region storage has none.
    auto const masked = selected != nullptr || view.kind == CUGEO_GEOMETRY_CUDA_POINT;
    rmm::device_uvector<std::uint32_t> bits(0, env.stream, env.mr);
    if (masked) {
      bits.resize((vertices + 31) / 32, env.stream);
      demanded_vertex_bits(view,
                           selected != nullptr ? selected->view().head<std::uint8_t>() : nullptr,
                           bits.data(), env.stream);
    }
    transforms.transform(*operation, view.coordinates, view.coordinates_bytes, 0, 8, 32,
                         vertices, xy.data(), status.data(), cause.data(),
                         masked ? reinterpret_cast<std::uint8_t const*>(bits.data()) : nullptr,
                         env.stream);
    auto found = vertex_causes(view, cause.data(), nullptr, env);
    if ((found & kRejectedCauses) != 0 && (found & ~kKnownCauses) == 0 &&
        env.row_errors != nullptr) {
      // A row with a vertex PROJ rejects raises the reference's error whatever its
      // other vertices' outcomes, so only the other rows' causes remain.
      auto rejected = rows_with_values(view, cause.data(), kRejectedCauses, env.stream, env.mr);
      found = vertex_causes(view, cause.data(), rejected->view().data<std::uint8_t>(), env);
      mark_geometry_rows(env, relation, geometry, std::move(rejected));
    }
    raise_row_failures(found);
  }

  auto shape = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
  shape.geometry = view;
  each_geometry_span(shape.geometry,
                     [](std::size_t, void const*& pointer, std::uint64_t) { pointer = nullptr; });
  shape.geometry.identity = identity;
  shape.family_mask = storage.family_mask;
  shape.axes_mask = storage.axes_mask;
  shape.cuda_context = env.cuda_context;
  shape.producer_stream = stream;
  shape.device_ordinal = env.device_ordinal;
  TransformFill fill{&view, xy.size() == 0 ? nullptr : xy.data(),
                     status.size() == 0 ? nullptr : status.data(), env.stream, {}};
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* transformed{};
  env.spatial_call("fill transformed geometry");
  auto const filled = cugeo_geometry_cuda_geometry_fill_device(env.spatial, &shape, fill_transformed, &fill,
                                                 &transformed, &stats, &diagnostic);
  if (fill.failure) std::rethrow_exception(fill.failure);
  if (filled != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(filled, diagnostic, "fill transformed geometry");
  CarriedGeometry::Owned owned{transformed};
  lease.release("release geometry storage");
  auto const info = inspected_geometry(env, owned.get(), "inspect transformed geometry");
  return publish_row_preserving_geometry(value, std::move(owned), identity, info);
}

}  // namespace cugeo::geometry::cudf::detail::stage::values_internal
