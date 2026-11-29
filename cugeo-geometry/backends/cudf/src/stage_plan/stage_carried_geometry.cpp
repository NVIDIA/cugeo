// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_carried_geometry.hpp"

#include "api_boundary.hpp"
#include "point_row_geometry.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::shared_ptr<::cudf::column>;

[[noreturn]] void not_executable(char const* reason) {
  std::string message = "stage program not executable at run time: ";
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
}

cugeo_geometry_cuda_geometry_info geometry_info(Env& env, cugeo_geometry_cuda_geometry* handle) {
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("inspect breaker geometry");
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, handle, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "inspect breaker geometry");
  }
  return info;
}

// Ascending distinct values of a UINT64 column.
ColumnPtr sorted_distinct(Env& env, ::cudf::column_view ids) {
  return ColumnPtr(sorted_distinct_ids(ids, env.stream, env.mr).release());
}

std::unique_ptr<::cudf::column> minus(Env& env, ::cudf::column_view ids, std::uint64_t base) {
  return offset_ids(ids, base, ::cudf::data_type{::cudf::type_id::UINT64}, env.stream, env.mr);
}

// Row rows[i] of sources[source_of[i]] (of sources[0] without source_of),
// as one owned geometry: of the sources' layout, or of the layout `flags`
// names (CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT, CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT), with
// which the sources may mix layouts. Returns the SDK's status; the geometry
// is null unless it is CUGEO_GEOMETRY_CUDA_SUCCESS.
std::pair<cugeo_geometry_cuda_status, CarriedGeometry::Owned> try_gather_rows(
    Env& env, std::vector<cugeo_geometry_cuda_geometry*> const& sources, ::cudf::column_view rows,
    ::cudf::column_view const* source_of, cugeo_geometry_cuda_geometry_identity const& identity,
    std::uint32_t flags, char const* subject, cugeo_geometry_cuda_diagnostic& diagnostic) {
  for (auto* source : sources) (void)geometry_info(env, source);
  auto const count = static_cast<std::uint64_t>(rows.size());
  auto selection = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_gather_desc>();
  selection.flags = flags;
  selection.count = count;
  selection.rows = count == 0 ? nullptr : rows.data<std::uint64_t>();
  selection.rows_bytes = count * sizeof(std::uint64_t);
  if (source_of != nullptr && count != 0) {
    selection.source_of = source_of->data<std::uint32_t>();
    selection.source_of_bytes = count * sizeof(std::uint32_t);
  }
  selection.identity = identity;
  selection.cuda_context = env.cuda_context;
  selection.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  selection.device_ordinal = env.device_ordinal;
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call(subject);
  cugeo_geometry_cuda_geometry* gathered{};
  auto const status = cugeo_geometry_cuda_geometry_gather_device(
      env.spatial, sources.data(), static_cast<std::uint32_t>(sources.size()), &selection,
      &gathered, nullptr, &diagnostic);
  CarriedGeometry::Owned owned{gathered};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) owned.reset();
  return {status, std::move(owned)};
}

CarriedGeometry::Owned gather_rows(Env& env, std::vector<cugeo_geometry_cuda_geometry*> const& sources,
                                   ::cudf::column_view rows, ::cudf::column_view const* source_of,
                                   cugeo_geometry_cuda_geometry_identity const& identity,
                                   bool region_layout = false) {
  if (region_layout) {
    for (auto* source : sources) {
      if (geometry_info(env, source).kind == CUGEO_GEOMETRY_CUDA_WKB) {
        region_layout = false;
        break;
      }
    }
  }
  constexpr char const* subject = "gather breaker geometry rows";
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto [status, owned] =
      try_gather_rows(env, sources, rows, source_of, identity,
                      region_layout ? CUGEO_GEOMETRY_CUDA_GATHER_REGION_LAYOUT : 0U, subject, diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || owned == nullptr) {
    throw_spatial_failure(status, diagnostic, subject);
  }
  return std::move(owned);
}

// `geometry` relabeled to `srid`, sharing its storage.
CarriedGeometry::Owned relabeled(Env& env, GeometryColumn const& geometry, std::int32_t srid) {
  inspect_pending_geometry(env, geometry);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
  request.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE;
  request.identity = derived_identity(env, geometry);
  request.identity.srid = srid;
  request.identity.srid_mode = CUGEO_GEOMETRY_CUDA_SRID_UNIFORM;
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* output{};
  env.spatial_call("relabel breaker geometry");
  auto const status = cugeo_geometry_cuda_geometry_relabel_device(env.spatial, geometry.handle, &request,
                                                    &output, nullptr, &diagnostic);
  CarriedGeometry::Owned owned{output};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "relabel breaker geometry");
  }
  return owned;
}

GeometryColumn make_carried(Env& env, GeometryColumn const& like, ColumnPtr ids,
                            CarriedGeometry::Owned geometry,
                            cugeo_geometry_cuda_geometry_identity const& identity) {
  auto carried = std::make_shared<CarriedGeometry>();
  carried->ids = std::move(ids);
  carried->geometry = std::move(geometry);
  carried->identity = identity;
  GeometryColumn result;
  result.handle = carried->geometry.get();
  result.rows = static_cast<std::uint64_t>(carried->ids->size());
  result.kind = like.kind;
  result.family_mask = like.family_mask;
  result.lineage = like.lineage;
  result.rejected = like.rejected;
  result.unconstrained_labels = like.unconstrained_labels;
  env.carried_geometry_rows += result.rows;
  result.carried = std::move(carried);
  return result;
}

bool borrowed_chunk(GeometryColumn const& geometry) noexcept {
  return geometry.streamed && geometry.carried == nullptr && !geometry.constant &&
         !geometry.unavailable;
}

}

bool covers_geometry(Frame const& relation, GeometryColumn const& geometry) noexcept {
  return relation.lineage.empty() && geometry.lineage == 0 && geometry.carried == nullptr &&
         !geometry.constant && !geometry.unavailable && geometry.handle != nullptr &&
         relation.dense_first.has_value() && *relation.dense_first == geometry.base_first_row &&
         static_cast<std::uint64_t>(relation.rows) == geometry.rows;
}

cugeo_geometry_cuda_geometry_identity geometry_identity(Env& env, GeometryColumn const& geometry) {
  if (geometry.null_constant || (geometry.pending == nullptr && geometry.carried == nullptr &&
                                  geometry.handle == nullptr)) return {};
  if (geometry.pending!=nullptr) return geometry.pending->identity;
  return geometry.carried!=nullptr ? geometry.carried->identity
                                   : geometry_info(env,geometry.handle).identity;
}

cugeo_geometry_cuda_geometry_identity gathered_identity(Env& env,std::vector<cugeo_geometry_cuda_geometry*> const& sources,
                                             cugeo_geometry_cuda_geometry_identity identity,
                                             char const* uniform_refusal,
                                             bool unconstrained_labels) {
  bool per_value = identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
  bool mixed = false;
  for (auto* source:sources) {
    auto const tag=geometry_info(env,source).identity;
    per_value = per_value || tag.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
    mixed = mixed || tag.srid != identity.srid;
  }
  if (mixed && !per_value && !unconstrained_labels) not_executable(uniform_refusal);
  if (per_value || mixed) {
    identity.srid=0;identity.srid_mode=CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
  }
  return identity;
}

std::int32_t geometry_srid(Env& env, GeometryColumn const& geometry) {
  return geometry_identity(env, geometry).srid;
}

void SridAgreement::refuse(char const* refusal) { not_executable(refusal); }

bool SridAgreement::fold(Env& env, Frame const& relation, GeometryColumn const& geometry,
                         std::uint32_t srid_source, char const* refusal) {
  if (srid_source == CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS &&
      geometry_identity(env, geometry).srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) {
    auto const labels = geometry_labels(env, relation, geometry);
    if (labels.mixed) refuse(refusal);
    return labels.srid.has_value() && fold(*labels.srid, [] { return true; }, refusal);
  }
  return fold(geometry_srid(env, geometry),
              [&] { return has_geometry_row(env, relation, geometry); }, refusal);
}

std::int32_t published_row_srid(Env& env, Frame const& relation, GeometryColumn const& geometry,
                                std::uint32_t srid_source, char const* refusal) {
  auto const per_value = geometry_identity(env, geometry).srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
  if (per_value ? srid_source != CUGEO_GEOMETRY_CUDF_SRID_FROM_ROWS : geometry_srid(env, geometry) == 0)
    return 0;
  SridAgreement agreed;
  return agreed.fold(env, relation, geometry, srid_source, refusal) ? *agreed.srid() : 0;
}

bool has_geometry_row(Env& env, GeometryColumn const& geometry, ::cudf::column_view const* rows) {
  if (geometry.null_constant) return false;
  if (geometry.constant) {
    return (rows == nullptr || rows->size() != 0) &&
           !geometry_row_null(env, geometry, geometry.constant_row);
  }
  if (geometry.rows == 0 || (rows != nullptr && rows->size() == 0)) return false;
  auto present = values_internal::present_rows(env, geometry);
  if (rows != nullptr) {
    // CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW casts to -1, a row NULLIFY gathers as NULL.
    auto const map = ::cudf::cast(*rows, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
    auto gathered = ::cudf::gather(::cudf::table_view{{present->view()}}, map->view(),
                                 ::cudf::out_of_bounds_policy::NULLIFY, env.stream, env.mr);
    present = std::move(gathered->release().front());
  }
  auto const any =
      ::cudf::reduce(present->view(), *::cudf::make_any_aggregation<::cudf::reduce_aggregation>(),
                   ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  return any->is_valid(env.stream) &&
         static_cast<::cudf::numeric_scalar<bool> const&>(*any).value(env.stream);
}

bool has_geometry_row(Env& env, Frame const& relation, GeometryColumn const& geometry) {
  if (relation.rows == 0) return false;
  if (geometry.constant || geometry.null_constant) return has_geometry_row(env, geometry);
  auto const rows = values_internal::device_rows(env, relation, geometry);
  auto const view = rows->view();
  return has_geometry_row(env, geometry, &view);
}

cugeo_geometry_cuda_geometry_identity derived_identity(Env& env, GeometryColumn const& geometry) {
  auto const basis = geometry_identity(env, geometry);
  auto identity = derived_point_identity(basis.hi, basis.lo, ++env.derived_geometries);
  identity.srid = basis.srid;
  identity.srid_mode = basis.srid_mode;
  return identity;
}

Frame carry_geometry(Env& env, Frame const& input, std::size_t relation) {
  Frame result = input;
  for (std::size_t i = 0; i < result.columns.size(); ++i) {
    auto& column = result.columns[i];
    if (column.kind != Column::Kind::kGeometry ||
        (relation != kNone && !env.plan.kept_field_live(relation, i))) continue;
    auto const& geometry = column.geometry;
    if (geometry.constant || geometry.unavailable) continue;
    // A streamed chunk's geometry, or a carried one holding more rows than
    // the frame still uses (a TOP_K merge keeps k of up to 2k): re-carry
    // only the frame's rows, so the carried rows stay bounded by the frame.
    auto const streamed = borrowed_chunk(geometry);
    auto const shrink = geometry.carried != nullptr &&
                        geometry.carried->ids->size() > input.rows;
    if (!streamed && !shrink) continue;
    // With no row the gather selects none and keeps the present rows of the
    // geometry it gathers from (cugeo_geometry_cuda_geometry_info), which a zero-row
    // result's GeoArrow type follows.
    auto ids = sorted_distinct(env, geometry_ids(input, geometry)->view());
    std::unique_ptr<::cudf::column> rows;
    if (streamed) {
      rows = minus(env, ids->view(), geometry.base_first_row);
    } else {
      rows = lower_bound_ids(geometry.carried->ids->view(), ids->view(), env.stream, env.mr);
    }
    auto const identity = derived_identity(env, geometry);
    auto gathered = gather_rows(env, {geometry.handle}, rows->view(), nullptr, identity);
    column.geometry = make_carried(env, geometry, std::move(ids), std::move(gathered), identity);
  }
  compact_row_errors(env, result);
  compact_rejections(env, result);
  return result;
}

bool pending_null_ids(GeometryColumn const& geometry) noexcept {
  return geometry.null_constant && geometry.carried != nullptr &&
         geometry.carried->geometry == nullptr;
}

void keep_positional(Frame& frame) {
  for (auto& column : frame.columns) {
    if (column.kind != Column::Kind::kGeometry) continue;
    auto& geometry = column.geometry;
    auto const null_ids = pending_null_ids(geometry);
    if (!geometry.positional && !null_ids) continue;
    if (geometry.carried == nullptr || geometry.carried->ids == nullptr ||
        geometry.carried->ids->size() != frame.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "positional geometry ids");
    }
    frame.lineage.push_back(geometry.carried->ids);
    geometry.lineage = static_cast<std::uint32_t>(frame.lineage.size());
    geometry.positional = false;
    if (null_ids) geometry.carried = nullptr;
  }
}

PositionalGeometry gather_positional(Env& env, Frame const& relation,
                                     GeometryColumn const& geometry) {
  if (geometry.constant || geometry.unavailable || geometry.handle == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "positional gather of a constant geometry");
  }
  auto const ids = geometry_ids(relation, geometry)->view();
  std::unique_ptr<::cudf::column> rows;
  if (geometry.carried == nullptr) {
    rows = minus(env, ids, geometry.base_first_row);
  } else {
    rows = lower_bound_ids(geometry.carried->ids->view(), ids, env.stream, env.mr);
  }
  inspect_pending_geometry(env, geometry);
  PositionalGeometry result;
  result.identity = derived_identity(env, geometry);
  result.geometry = gather_rows(env, {geometry.handle}, rows->view(), nullptr, result.identity);
  return result;
}

CarriedGeometry::Owned gather_geometry_rows(Env& env, cugeo_geometry_cuda_geometry* source,
                                            ::cudf::column_view rows,
                                            cugeo_geometry_cuda_geometry_identity const& identity) {
  if (source == nullptr || rows.type().id() != ::cudf::type_id::UINT64 || rows.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry row gather");
  }
  return gather_rows(env, {source}, rows, nullptr, identity);
}

CarriedGeometry::Owned gather_geometry_rows(Env& env,
                                            std::vector<cugeo_geometry_cuda_geometry*> const& sources,
                                            ::cudf::column_view rows,
                                            ::cudf::column_view const* source_of,
                                            cugeo_geometry_cuda_geometry_identity const& identity,
                                            bool region_layout) {
  if (sources.empty() || rows.type().id() != ::cudf::type_id::UINT64 || rows.has_nulls() ||
      (source_of != nullptr &&
       (source_of->type().id() != ::cudf::type_id::UINT32 || source_of->has_nulls() ||
        source_of->size() != rows.size()))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "multi-source geometry row gather");
  }
  return gather_rows(env, sources, rows, source_of, identity, region_layout);
}

std::optional<CarriedGeometry::Owned> gather_point_rows(
    Env& env, cugeo_geometry_cuda_geometry* source, ::cudf::column_view rows,
    cugeo_geometry_cuda_geometry_identity const& identity) {
  if (source == nullptr || rows.type().id() != ::cudf::type_id::UINT64 || rows.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Point-layout geometry row gather");
  }
  constexpr char const* subject = "gather Point rows into the Point layout";
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto [status, owned] = try_gather_rows(env, {source}, rows, nullptr, identity,
                                         CUGEO_GEOMETRY_CUDA_GATHER_POINT_LAYOUT, subject, diagnostic);
  if (status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED) return std::nullopt;
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || owned == nullptr) {
    throw_spatial_failure(status, diagnostic, subject);
  }
  return std::move(owned);
}

GeometryColumn merge_geometry(Env& env, std::vector<GeometryPart> const& parts) {
  // A NULL-only part with a different label contributes NULL rows, so it
  // cannot turn a uniform result into a per-value column.
  std::vector<bool> carries(parts.size());
  GeometryColumn const* first = nullptr;
  GeometryColumn const* carrying = nullptr;
  for (std::size_t p = 0; p < parts.size(); ++p) {
    auto const& geometry = *parts[p].geometry;
    if (geometry.null_constant) continue;
    if (geometry.unavailable || geometry.constant) {
      not_executable("a geometry column differs across the chunks a breaker merges");
    }
    if (borrowed_chunk(geometry)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "a breaker merges a borrowed chunk geometry");
    }
    if (first == nullptr) first = &geometry;
    if (geometry.lineage != first->lineage) {
      not_executable("a geometry column's rows differ in lineage across the chunks a breaker merges");
    }
    auto const identity = geometry_identity(env, geometry);
    auto const lead = carrying != nullptr ? geometry_identity(env, *carrying) : identity;
    carries[p] = (carrying != nullptr && identity.srid == lead.srid &&
                  identity.srid_mode == lead.srid_mode) || has_geometry_row(env, geometry);
    if (carries[p] && carrying == nullptr) carrying = &geometry;
  }
  if (first == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "breaker geometry merge without rows");
  }
  for (auto const& part : parts) {
    auto const& geometry = *part.geometry;
    if (geometry.null_constant && geometry.rejected != nullptr &&
        geometry.lineage != first->lineage) {
      not_executable("a geometry column's rows differ in lineage across the chunks a breaker merges");
    }
  }
  auto const& like = carrying != nullptr ? *carrying : *first;
  // Parts of one `any` column decode each in its own layout (Point when its
  // rows are Points or NULL): differing Point and region parts merge into the region layout; with WKB,
  // all parts merge into WKB (gather_rows).
  auto region_layout = false;
  std::vector<cugeo_geometry_cuda_geometry*> sources;
  auto const label = geometry_identity(env, like);
  for (std::size_t p = 0; p < parts.size(); ++p) {
    auto const& geometry = *parts[p].geometry;
    if (!geometry.null_constant && !carries[p]) {
      // A NULL-only source joins the gather when its label is the output's.
      auto const identity = geometry_identity(env, geometry);
      carries[p] = identity.srid == label.srid && identity.srid_mode == label.srid_mode;
    }
    if (geometry.null_constant || (!carries[p] && &geometry != &like)) continue;
    region_layout = region_layout || geometry.kind != like.kind;
    if (std::find(sources.begin(), sources.end(), geometry.handle) == sources.end()) {
      sources.push_back(geometry.handle);
    }
  }
  // Each part's ids ascend without repeats, so one k-way merge orders them.
  // An id names one source row of the lineage slot, so a repeated id (a
  // row a fan-out put in several parts) is the same row: keep the first.
  std::vector<ColumnPtr> holds;
  std::vector<KeyedPart> keyed;
  for (std::size_t p = 0; p < parts.size(); ++p) {
    auto const& part = parts[p];
    auto const& geometry = *part.geometry;
    ColumnPtr ids;
    ColumnPtr rows;
    std::uint32_t source = 0;
    if (geometry.null_constant) {
      // A LEFT join's null-extended rows (their ids in the slot are the
      // UINT64_MAX sentinel): NULL rows.
      ids = sorted_distinct(env, geometry_ids(*part.frame, like)->view());
      rows = constant_column(::cudf::data_type{::cudf::type_id::UINT64}, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW,
                             ids->size(), env.stream, env.mr);
    } else {
      if (geometry.carried != nullptr) {
        ids = geometry.carried->ids;
      } else {
        ids = sorted_distinct(env, geometry_ids(*part.frame, geometry)->view());
      }
      if (!carries[p] && &geometry != &like) {
        rows = constant_column(::cudf::data_type{::cudf::type_id::UINT64}, CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW,
                               ids->size(), env.stream, env.mr);
      } else {
        source = static_cast<std::uint32_t>(
            std::find(sources.begin(), sources.end(), geometry.handle) - sources.begin());
        rows = geometry.carried != nullptr ? dense_row_ids(env, 0, ids->size())
                                           : minus(env, ids->view(), geometry.base_first_row);
      }
    }
    ColumnPtr sources_of = constant_column(::cudf::data_type{::cudf::type_id::UINT32}, source,
                                           ids->size(), env.stream, env.mr);
    keyed.push_back({ids->view(), sources_of->view(), rows->view()});
    holds.insert(holds.end(), {ids, sources_of, rows});
  }
  auto distinct = merge_first_of_each_id(keyed, env.stream, env.mr);
  keyed.clear();
  holds.clear();
  auto const unconstrained = std::any_of(parts.begin(), parts.end(), [](GeometryPart const& part) {
    return part.geometry->unconstrained_labels;
  });
  auto const identity = gathered_identity(env,sources,derived_identity(env,like),
      "a breaker merges rows of different SRIDs into one geometry column", unconstrained);
  // A gather of no row keeps its sources' present rows (cugeo_geometry_cuda_geometry_info),
  // so a merge without rows also reads the NULL-only parts of another label,
  // relabeled: its type then does not depend on how the rows were split.
  std::vector<CarriedGeometry::Owned> labeled;
  if (distinct.rows->size() == 0) {
    for (std::size_t p = 0; p < parts.size(); ++p) {
      auto const& geometry = *parts[p].geometry;
      if (geometry.null_constant || carries[p] || &geometry == &like) continue;
      region_layout = region_layout || geometry.kind != like.kind;
      labeled.push_back(relabeled(env, geometry, identity.srid));
      sources.push_back(labeled.back().get());
    }
  }
  auto const source_of = distinct.sources->view();
  auto gathered =
      gather_rows(env, sources, distinct.rows->view(), &source_of, identity, region_layout);
  // The merged rows' families are the gathered geometry's, as a resident
  // decode of those rows publishes them; a union of the parts' masks would
  // keep the Point family of a part whose rows are all NULL.
  auto const info = geometry_info(env, gathered.get());
  GeometryColumn result = make_carried(env, like, ColumnPtr(distinct.ids.release()),
                                       std::move(gathered), identity);
  std::vector<GeometryColumn const*> columns;
  for (auto const& part : parts) columns.push_back(part.geometry);
  result.rejected = merged_rejections(columns);
  if (region_layout && info.kind == CUGEO_GEOMETRY_CUDA_REGION) ++env.region_layout_merges;
  result.unconstrained_labels = unconstrained;
  result.kind = info.kind;
  result.family_mask = info.family_mask;
  env.merged_families |= result.family_mask;
  return result;
}

Frame own_relation(Env& env, Frame const& input, std::size_t relation) {
  Frame result = carry_geometry(env, input, relation);
  result.streamed = false;
  resolve_all(env, result.columns);
  for (std::size_t i = 0; i < result.columns.size(); ++i) {
    auto& column = result.columns[i];
    if (absent_column(column)) continue;
    // A lazy column's gather is owned storage from the query resource.
    if (column.lazy != nullptr) {
      column = resolved(env, column);
      continue;
    }
    if (column.kind == Column::Kind::kGeometry) {
      auto& geometry = column.geometry;
      if (geometry.constant || geometry.unavailable) continue;
      // A dead geometry is dropped even when resident: nothing reads it, and
      // a breaker may then merge it with a LEFT join's null-extended pages.
      if (relation != kNone && !env.plan.kept_field_live(relation, i)) {
        geometry = GeometryColumn{};
        geometry.unavailable = true;
        continue;
      }
      if (borrowed_chunk(geometry)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "a stage breaker would keep a borrowed chunk geometry");
      }
      continue;
    }
    if (column.kind == Column::Kind::kValue && input.streamed) {
      column.owned = std::make_shared<::cudf::column>(column.view, env.stream, env.mr);
      column.view = column.owned->view();
    }
  }
  if (input.streamed) {
    result.row_ids = std::make_shared<::cudf::column>(input.row_ids->view(), env.stream, env.mr);
  }
  return result;
}

}
