// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_geometry_output.hpp"

#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "geometry_export.hpp"
#include "logical_type_contract.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cugeo/geometry/cuda/api.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table_view.hpp>

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

// One binary export (`encoding`, `offsets` wide, WKT `decimal_digits`) of a
// geometry at each row of `relation`; `what` names it in diagnostics.
// `values`: a column libcudf compares and gathers (ORDER BY keys, WKT text
// and bytea values), copied with the narrowest offsets that hold it.
struct BinaryExport {
  std::uint32_t encoding, flags;
  ::cudf::type_id offsets;
  char const* what;
  bool keys;
  bool values;
  std::uint32_t decimal_digits{};
};

// Rows [first, first + count) of `handle`. The call is blocking: on return
// the export's buffers are ready on every stream.
std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export> export_rows(Env& env, BinaryExport const& as,
                                            cugeo_geometry_cuda_geometry* handle, std::uint64_t first,
                                            std::uint64_t count) {
  auto exported = std::make_unique<cugeo::geometry::cudf_interop::geometry_export>();
  env.spatial_call(as.what);
  auto const flags =
      as.flags | (as.offsets == ::cudf::type_id::INT32
                      ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS)
                      : 0u);
  run_geometry_export(*exported, env.spatial, handle, as.encoding, flags, first, count, {}, 0, as.decimal_digits);
  return exported;
}

// `hooked`, or INT32_MAX when it is 0.
std::uint64_t int32_bound(std::uint64_t hooked) {
  return hooked != 0 ? hooked : std::uint64_t{std::numeric_limits<std::int32_t>::max()};
}

// A copy of the INT64-offset rows of `exported` (`as.values`): Int32 offsets
// when the payload fits them, else Int64 (copy_wkb_export). A libcudf
// string's length is Int32, so a row longer than INT32_MAX bytes raises
// CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED; only a payload past that bound is read, on the
// device, for its longest row. The test hooks bound ORDER BY keys only. The
// copy is not waited for: env.retained_exports holds the export until
// env.stream passes it.
std::unique_ptr<::cudf::column> copied_values(Env& env, BinaryExport const& as,
                                            std::shared_ptr<cugeo::geometry::cudf_interop::geometry_export const> exported,
                                            rmm::device_async_resource_ref mr) {
  auto* const hooks = as.keys ? stage_runtime_test_hooks() : nullptr;
  auto const payload = exported->info().payload_bytes;
  cugeo::geometry::cudf_interop::wkb_copy_bounds const bounds{
      int32_bound(hooks != nullptr ? hooks->order_key_int32_payload : 0),
      int32_bound(hooks != nullptr ? hooks->order_key_length_bound : 0)};
  std::optional<std::uint64_t> longest;
  if (payload > bounds.row) {
    auto const keys = cugeo::geometry::cudf_interop::export_wkb_view(exported->array(), ::cudf::type_id::INT64);
    longest = longest_row_bytes(keys.child(0).data<std::int64_t>(),
                                static_cast<std::size_t>(keys.size()), env.stream, env.mr);
  }
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<::cudf::column> column;
  auto const status = cugeo::geometry::cudf_interop::copy_wkb_export(
      std::move(exported), bounds, longest, env.stream, mr, *env.retained_exports, &column,
      &diagnostic);
  if (status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED,
                      std::string{as.what} + ": " +
                          std::string{diagnostic.message,
                                      strnlen(diagnostic.message, sizeof(diagnostic.message))});
  }
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, as.what);
  if (hooks != nullptr && payload > bounds.int32_payload) ++hooks->order_key_int64_columns;
  return column;
}

// A copy of `exported` allocated from `mr`.
std::unique_ptr<::cudf::column> copied(Env& env, BinaryExport const& as,
                                     std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export> exported,
                                     rmm::device_async_resource_ref mr) {
  if (as.values) return copied_values(env, as, std::move(exported), mr);
  // The copy reads the export's buffers on env.stream; they are released
  // with `exported`, so the copy completes first, on every exit.
  cugeo::geometry::cudf_interop::wait_on_unwind const drain{env.stream};
  auto column = std::make_unique<::cudf::column>(
      cugeo::geometry::cudf_interop::export_wkb_view(exported->array(), as.offsets), env.stream, mr);
  require_cuda(cudaStreamSynchronize(env.stream.get()), "geometry export copy");
  return column;
}

ResultColumn geometry_binary(Env &env, BinaryExport as, Frame const &relation, GeometryColumn const &geometry,
                             rmm::device_async_resource_ref mr) {
  auto const rows = relation.rows;
  if (geometry.kind == CUGEO_GEOMETRY_CUDA_WKB)
    as.offsets = ::cudf::type_id::INT64;
  if (rows == 0) return {::cudf::make_empty_column(::cudf::type_id::STRING), nullptr, nullptr};
  if (geometry.unavailable) {
    values_internal::not_executable(
        "a geometry is unavailable (streamed rows not kept past a stage breaker)");
  }
  inspect_pending_geometry(env, geometry);
  if (geometry.constant) {
    if (geometry.null_constant) {
      ::cudf::string_scalar null_row{"", false, env.stream, env.mr};
      return {::cudf::make_column_from_scalar(null_row, rows, env.stream, mr), nullptr, nullptr};
    }
    // The constant's row, repeated.
    auto const one = copied(env, as, export_rows(env, as, geometry.handle, geometry.constant_row, 1),
                            env.mr);
    ::cudf::numeric_scalar<std::int32_t> zero{0, true, env.stream, env.mr};
    auto const map = ::cudf::make_column_from_scalar(zero, rows, env.stream, env.mr);
    auto gathered = ::cudf::gather(::cudf::table_view{{one->view()}}, map->view(),
                                 ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, mr);
    return {std::move(gathered->release().front()), nullptr, nullptr};
  }
  if (values_internal::geometry_dense(relation, geometry)) {
    return {nullptr, export_rows(env, as, geometry.handle, 0, static_cast<std::uint64_t>(rows)),
          nullptr};
  }
  auto const dense = gather_positional(env, relation, geometry);
  return {nullptr,
          export_rows(env, as, dense.geometry.get(), 0, static_cast<std::uint64_t>(rows)),
          nullptr};
}

// The native GeoArrow column of rows [first, first + rows) of `handle`,
// declared `geometry_type` (0: the rows decide).
std::unique_ptr<GeoArrowColumn> geoarrow_rows(Env& env, cugeo_geometry_cuda_geometry* handle,
                                              std::uint64_t first, std::uint64_t rows,
                                              std::uint32_t geometry_type) {
  auto exported = std::make_unique<cugeo::geometry::cudf_interop::geometry_export>();
  env.spatial_call("write result geometry rows as GeoArrow");
  run_geometry_export(*exported, env.spatial, handle, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_GEOARROW, 0, first,
                      rows, {}, geometry_type);
  return adopt_geoarrow_export(std::move(exported), geometry_type);
}

ResultColumn export_geoarrow(Env& env, cugeo_geometry_cuda_geometry* handle, std::uint64_t rows,
                             std::uint32_t geometry_type) {
  return {nullptr, nullptr, geoarrow_rows(env, handle, 0, rows, geometry_type)};
}

cugeo_geometry_cuda_geometry_info result_geometry_info(Env& env, cugeo_geometry_cuda_geometry* handle) {
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("inspect result geometry families");
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, handle, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "inspect result geometry families");
  }
  return info;
}

// The type of rows of no family: Polygon XY.
constexpr std::uint32_t kNullRowsGeoArrowType = 3;

// The first `rows` of `handle` (none, or every row of a dense geometry) as
// GeoArrow of the type their non-NULL rows decide. Without such a row the
// SDK takes the type from the geometry's present-row masks: the rows that
// are not NULL among those the read decoded, whichever a filter kept, which
// a gather of no row unites across a stream's chunks. A geometry without a
// present row gives Polygon XY, whatever layout its rows decoded to.
ResultColumn open_type_rows(Env& env, cugeo_geometry_cuda_geometry* handle, std::uint64_t rows,
                            rmm::device_async_resource_ref mr) {
  if (result_geometry_info(env, handle).present_family_mask == 0) {
    return {nullptr, nullptr, null_geoarrow_column(kNullRowsGeoArrowType, rows, env.stream, mr)};
  }
  return {nullptr, nullptr, geoarrow_rows(env, handle, 0, rows, 0)};
}

ResultColumn geometry_geoarrow(Env& env, std::uint32_t geometry_type, Frame const& relation,
                               GeometryColumn const& geometry, rmm::device_async_resource_ref mr) {
  auto const rows = static_cast<std::uint64_t>(relation.rows);
  if (geometry_type != 0 && (rows == 0 || geometry.null_constant)) {
    return {nullptr, nullptr, null_geoarrow_column(geometry_type, rows, env.stream, mr)};
  }
  if (geometry.null_constant) {
    values_internal::not_executable(
        "a GeoArrow result of a NULL constant whose type the facts leave open has no geometry "
        "to decide it");
  }
  if (geometry.unavailable) {
    values_internal::not_executable(
        "a geometry is unavailable (streamed rows not kept past a stage breaker)");
  }
  if (rows == 0) {
    if (geometry.handle == nullptr) {
      values_internal::not_executable(
          "a zero-row GeoArrow result whose type the facts leave open has no geometry to decide it");
    }
    return open_type_rows(env, geometry.handle, 0, mr);
  }
  if (geometry.constant) {
    // The constant's row, exported once and repeated.
    auto const one = geoarrow_rows(env, geometry.handle, geometry.constant_row, 1, geometry_type);
    auto repeated = repeat_geoarrow_row(one->buffers, rows, env.stream, mr);
    // The repeat reads `one`'s buffers on env.stream; they are released
    // with `one`, so the repeat completes first.
    require_cuda(cudaStreamSynchronize(env.stream.get()), "repeated GeoArrow result");
    return {nullptr, nullptr, std::move(repeated)};
  }
  auto const exported = [&](cugeo_geometry_cuda_geometry* handle) {
    return geometry_type == 0 ? open_type_rows(env, handle, rows, mr)
                              : export_geoarrow(env, handle, rows, geometry_type);
  };
  if (values_internal::geometry_dense(relation, geometry)) return exported(geometry.handle);
  auto const dense = gather_positional(env, relation, geometry);
  return exported(dense.geometry.get());
}

// Whether `handle`, published as GeoArrow of the Multi `geometry_type`,
// would change the type of a row: it holds a row of the single family the
// type promotes. The family mask is the union over the handle's rows that
// CugeoGeometryCuda records when it creates the geometry, read with no device wait.
bool geoarrow_promotes(Env& env, cugeo_geometry_cuda_geometry* handle, std::uint32_t geometry_type) {
  auto const info = result_geometry_info(env, handle);
  auto const single = geometry_type % 1000 == 5 ? std::uint32_t{CUGEO_GEOMETRY_CUDA_FAMILY_LINESTRING}
                                                : std::uint32_t{CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON};
  return (info.family_mask & single) != 0;
}

BinaryExport const kIsoWkb{CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, 0, ::cudf::type_id::INT64,
                           "write result geometry rows as ISO WKB", false, false};
BinaryExport text_export(bool extended, std::uint32_t digits) {
  return {CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKT,
          extended ? static_cast<std::uint32_t>(CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKT) : 0u,
          ::cudf::type_id::INT64, extended ? "write ST_AsEWKT text" : "write ST_AsText text",
          false, true, digits};
}

// A GEOMETRY_GEOARROW_OR_WKB field's rows: GeoArrow of the Multi
// `geometry_type` unless the geometry holding exactly the relation's rows
// has a row of the single family it promotes, ISO WKB then. Rows gathered
// from a filtered or reordered frame are decided on the gathered rows; a
// constant on its geometry. Zero rows and a NULL constant have no row to
// change.
ResultColumn geometry_geoarrow_or_wkb(Env& env, std::uint32_t geometry_type,
                                      Frame const& relation, GeometryColumn const& geometry,
                                      rmm::device_async_resource_ref mr) {
  auto const rows = static_cast<std::uint64_t>(relation.rows);
  if (rows == 0 || geometry.null_constant || geometry.unavailable) {
    return geometry_geoarrow(env, geometry_type, relation, geometry, mr);
  }
  if (geometry.constant || values_internal::geometry_dense(relation, geometry)) {
    return geoarrow_promotes(env, geometry.handle, geometry_type)
             ? geometry_binary(env, kIsoWkb, relation, geometry, mr)
             : geometry_geoarrow(env, geometry_type, relation, geometry, mr);
  }
  auto const dense = gather_positional(env, relation, geometry);
  if (geoarrow_promotes(env, dense.geometry.get(), geometry_type)) {
    return {nullptr, export_rows(env, kIsoWkb, dense.geometry.get(), 0, rows), nullptr};
  }
  return export_geoarrow(env, dense.geometry.get(), rows, geometry_type);
}

}

ResultColumn geometry_result_rows(Env& env, Frame const& relation, GeometryColumn const& geometry,
                                  std::uint32_t layout, std::uint32_t geometry_type,
                                  rmm::device_async_resource_ref mr) {
  raise_rejected_rows(env, relation, geometry);
  if (layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB) {
    if (!geoarrow_or_wkb_type_valid(geometry_type)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result geometry type");
    }
    return geometry_geoarrow_or_wkb(env, geometry_type, relation, geometry, mr);
  }
  if (layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
    return geometry_geoarrow(env, geometry_type, relation, geometry, mr);
  }
  if (geometry_type != 0) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result geometry type");
  if (layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB) {
    return geometry_binary(env, kIsoWkb, relation, geometry, mr);
  }
  if (layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result geometry layout");
  }
  return geometry_binary(
      env,
      {CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, ::cudf::type_id::INT64,
       "write result geometry rows as EWKB", false, false},
      relation, geometry, mr);
}

std::unique_ptr<::cudf::column> geometry_order_keys(Env& env, Frame const& relation,
                                                  GeometryColumn const& geometry,
                                                  rmm::device_async_resource_ref mr) {
  BinaryExport const as{CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_ORDER_KEY, 0, ::cudf::type_id::INT64,
                        "write geometry ORDER BY keys", true, true};
  auto keys = geometry_binary(env, as, relation, geometry, mr);
  return keys.owned != nullptr ? std::move(keys.owned) : copied(env, as, std::move(keys.adopted), mr);
}

std::unique_ptr<::cudf::column> geometry_wkb_rows(Env& env, Frame const& relation,
                                                GeometryColumn const& geometry,
                                                std::uint32_t flags,
                                                rmm::device_async_resource_ref mr) {
  BinaryExport const as{CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_WKB, flags, ::cudf::type_id::INT64,
                        "write geometry rows as WKB values", false, true};
  auto rows = geometry_binary(env, as, relation, geometry, mr);
  return rows.owned != nullptr ? std::move(rows.owned) : copied(env, as, std::move(rows.adopted), mr);
}

std::unique_ptr<::cudf::column> geometry_text(Env& env, Frame const& relation,
                                            GeometryColumn const& geometry, bool extended,
                                            std::uint32_t digits,
                                            rmm::device_async_resource_ref mr) {
  auto const as = text_export(extended, digits);
  auto text = geometry_binary(env, as, relation, geometry, mr);
  return text.owned != nullptr ? std::move(text.owned) : copied(env, as, std::move(text.adopted), mr);
}

std::unique_ptr<::cudf::column> geometry_text_row(Env& env, cugeo_geometry_cuda_geometry* handle,
                                                std::uint64_t row, bool extended,
                                                std::uint32_t digits) {
  auto const as = text_export(extended, digits);
  return copied(env, as, export_rows(env, as, handle, row, 1), env.mr);
}

}
