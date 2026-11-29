// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_geometry_aggregate.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "provider_lifecycle.hpp"
#include "point_row_geometry.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_geometry_output.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_member_grouping.hpp"
#include "stage_plan/stage_hull_vertices.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/unary.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cugeo/geometry/cuda/api.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>

#include <string>
#include <bit>
#include <tuple>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr std::uint64_t kGeometryAggregateBasis = 0x67656f6d2d616767ULL;

// SRID 0: member labels are carried as columns, and member EWKB decodes
// under explicit_srid.
cugeo_geometry_cuda_geometry_identity aggregate_identity(Env& env, std::size_t relation) {
  return derived_point_identity(kGeometryAggregateBasis, relation, ++env.derived_geometries);
}

// INT32 ST_SRID of each row of `geometry` over `input`, 0 for a NULL member,
// whose row is dropped with it.
std::unique_ptr<::cudf::column> member_srids(Env& env, Frame const& input,
                                           GeometryColumn const& geometry) {
  auto const labels = values_internal::geometry_srids(env, input, geometry);
  std::shared_ptr<::cudf::column> keep;
  return ::cudf::replace_nulls(as_column(env, labels, input.rows, keep),
                             ::cudf::numeric_scalar<std::int32_t>{0, true, env.stream, env.mr},
                             env.stream, env.mr);
}

}

std::pair<std::unique_ptr<::cudf::column>, std::unique_ptr<::cudf::column>> group_labels(
    Env& env, ::cudf::column_view labels, ::cudf::column_view offsets) {
  auto const bounds =
      ::cudf::cast(offsets, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
  ::cudf::device_span<::cudf::size_type const> const span{bounds->view().data<::cudf::size_type>(),
                                                       static_cast<std::size_t>(bounds->size())};
  auto const reduce = [&](std::unique_ptr<::cudf::segmented_reduce_aggregation> aggregation) {
    return ::cudf::segmented_reduce(labels, span, *aggregation,
                                  ::cudf::data_type{::cudf::type_id::INT32},
                                  ::cudf::null_policy::EXCLUDE, env.stream, env.mr);
  };
  return {reduce(::cudf::make_min_aggregation<::cudf::segmented_reduce_aggregation>()),
          reduce(::cudf::make_max_aggregation<::cudf::segmented_reduce_aggregation>())};
}

GeometryMembers geometry_members(Env& env, Frame const& input, Column const& argument, bool planar) {
  if (argument.kind != Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry aggregate argument");
  }
  auto const& geometry = argument.geometry;
  GeometryMembers out;
  out.srid = member_srids(env, input, geometry);
  if (planar) {
    auto const info = geometry.null_constant ? cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>()
        : values_internal::inspected_geometry(env, geometry.handle, "inspect collected dimensions");
    auto const axes = static_cast<std::uint32_t>(info.axes_mask);
    if (axes == 0 || std::has_single_bit(axes)) {
      auto const dimension = axes == 0 ? CUGEO_GEOMETRY_CUDA_XY : std::countr_zero(axes);
      out.dimensions = constant_column(::cudf::data_type{::cudf::type_id::UINT8}, dimension,
                                       input.rows, env.stream, env.mr);
    } else {
      auto const selected = geometry_rows(env, input, geometry);
      auto const gather = ::cudf::cast(selected->view(), ::cudf::data_type{::cudf::type_id::UINT64},
                                      env.stream, env.mr);
      auto aligned = gather_geometry_rows(env, geometry.handle, gather->view(),
                                          derived_identity(env, geometry));
      auto storage = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
      auto lease = sdk_device_lease(env.retained_leases);
      lease.acquire([&](cugeo_geometry_cuda_device_lease** result, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_storage_device(aligned.get(),
            reinterpret_cast<CUstream>(env.stream.get()), &storage, result, diagnostic);
      }, "borrow collected dimensions");
      out.dimensions = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::UINT8},
          input.rows, ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
      require_cuda(cudaMemcpyAsync(out.dimensions->mutable_view().head<std::uint8_t>(),
          storage.geometry.dimensions, static_cast<std::size_t>(input.rows),
          cudaMemcpyDeviceToDevice, env.stream.get()), "copy collected dimensions");
      lease.release("release collected dimensions");
    }
    if ((axes & ~CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) != 0) {
      if ((info.family_mask & ~CUGEO_GEOMETRY_CUDA_FAMILY_POINT) != 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, "planar collection of non-Point Z/M members");
      auto original = geometry_members(env, input, argument);
      auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
      cugeo_geometry_cuda_geometry* projected_geometry{};
      auto const status = cugeo::geometry::cudf_interop::decode_wkb(
          env.spatial, env.cuda_context, env.device_ordinal, original.wkb->view(),
          cugeo::geometry::cudf_interop::wkb_family::point, aggregate_identity(env, 0), env.stream, env.mr,
          &projected_geometry, &diagnostic, {.project_xy = true, .explicit_srid = true});
      CarriedGeometry::Owned xy{projected_geometry};
      if (status.status != CUGEO_GEOMETRY_CUDA_SUCCESS)
        throw_spatial_failure(status.status, diagnostic, "project collected Point ordinates");
      if (status.mismatch)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "project collected Point dimensions");
      Frame projected;
      projected.rows = input.rows;
      projected.row_ids = dense_row_ids(env, 0, input.rows);
      projected.dense_first = 0;
      Column operand;
      operand.kind = Column::Kind::kGeometry;
      operand.geometry.handle = xy.get();
      operand.geometry.rows = input.rows;
      operand.geometry.kind = CUGEO_GEOMETRY_CUDA_POINT;
      operand.geometry.positional = true;
      out.wkb = std::move(geometry_members(env, projected, operand).wkb);
      return out;
    }
  }
  auto rows = geometry_result_rows(env, input, geometry, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, 0, env.mr);
  if (rows.owned != nullptr) {
    out.wkb = std::move(rows.owned);
    return out;
  }
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const status = cugeo::geometry::cudf_interop::copy_wkb_export(std::move(rows.adopted),
      {.row = std::nullopt, .keep_int64 = true}, std::nullopt, env.stream, env.mr, *env.retained_exports,
      &out.wkb, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw_spatial_failure(status, diagnostic, "copy aggregate member WKB");
  return out;
}

std::optional<HullMemberPoints> hull_member_points(Env& env, Frame const& input,
                                                   Column const& argument, bool planar) {
  if (argument.kind != Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry aggregate argument");
  }
  auto const& geometry = argument.geometry;
  HullMemberPoints out;
  if (!geometry.null_constant) {
    auto const info = values_internal::inspected_geometry(env, geometry.handle,
                                                          "inspect hull members");
    if ((info.family_mask & ~CUGEO_GEOMETRY_CUDA_FAMILY_POINT) != 0 ||
        (static_cast<std::uint32_t>(info.axes_mask) & ~CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) != 0) {
      return std::nullopt;
    }
  }
  if (geometry.kind == CUGEO_GEOMETRY_CUDA_REGION && !geometry.null_constant) {
    auto const converted = point_operand(env, geometry, input);
    if (!converted.has_value()) return std::nullopt;
    Frame range;
    range.rows = input.rows;
    out.rows = member_points(env, range, *converted, 0, input.rows);
  } else {
    out.rows = member_points(env, input, geometry, 0, input.rows);
  }
  auto columns = out.rows->release();
  auto const null_state = ::cudf::numeric_scalar<std::uint8_t>(CUGEO_GEOMETRY_CUDA_NULL, true, env.stream, env.mr);
  auto const present = ::cudf::binary_operation(columns[2]->view(), null_state,
      ::cudf::binary_operator::NOT_EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  auto [mask, nulls] = ::cudf::bools_to_mask(present->view(), env.stream, env.mr);
  if (!geometry.null_constant) {
    auto const identity = geometry_identity(env, geometry);
    out.labels.observe(identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM
                           ? std::optional<std::int32_t>{identity.srid}
                           : std::nullopt);
    columns[3] = out.labels.srid
                     ? constant_column(::cudf::data_type{::cudf::type_id::INT32}, *out.labels.srid,
                                       input.rows, env.stream, env.mr)
                     : member_srids(env, input, geometry);
  }
  if (planar) {
    out.dimensions = constant_column(::cudf::data_type{::cudf::type_id::UINT8}, CUGEO_GEOMETRY_CUDA_XY, input.rows,
                                     env.stream, env.mr);
  }
  if (nulls != 0) {
    if (planar) {
      out.dimensions->set_null_mask(
          std::move(*::cudf::bools_to_mask(present->view(), env.stream, env.mr).first), nulls);
    }
    columns[0]->set_null_mask(std::move(*mask), nulls);
  }
  out.rows = std::make_unique<::cudf::table>(std::move(columns));
  return out;
}

std::unique_ptr<::cudf::table> hull_member_wkb(Env& env, std::size_t relation, ::cudf::table_view rows,
                                             ::cudf::size_type key_count) {
  std::vector<std::unique_ptr<::cudf::column>> columns;
  for (::cudf::size_type k = 0; k < key_count; ++k) {
    columns.push_back(std::make_unique<::cudf::column>(rows.column(k), env.stream, env.mr));
  }
  PointRowGeometry const points{env.spatial, rows.column(key_count),
                                rows.column(key_count + 1), rows.column(key_count + 2), nullptr,
                                aggregate_identity(env, relation), env.cuda_context,
                                env.device_ordinal, env.stream};
  Frame frame;
  frame.rows = rows.num_rows();
  frame.row_ids = dense_row_ids(env, 0, frame.rows);
  frame.dense_first = 0;
  Column operand;
  operand.kind = Column::Kind::kGeometry;
  operand.geometry.handle = points.get();
  operand.geometry.rows = frame.rows;
  operand.geometry.kind = CUGEO_GEOMETRY_CUDA_POINT;
  operand.geometry.positional = true;
  columns.push_back(std::move(geometry_members(env, frame, operand).wkb));
  columns.push_back(std::make_unique<::cudf::column>(rows.column(key_count + 3), env.stream, env.mr));
  return std::make_unique<::cudf::table>(std::move(columns));
}

std::unique_ptr<::cudf::column> hull_member_lists(Env& env, ::cudf::table_view members,
                                                ::cudf::size_type key_count, ::cudf::table_view targets,
                                                ::cudf::size_type groups, std::uint32_t families,
                                                std::optional<std::int32_t> uniform_srid) {
  std::vector<std::unique_ptr<::cudf::column>> children;
  std::unique_ptr<::cudf::column> offsets;
  if (members.num_columns() != 0 && members.num_rows() != 0 && targets.num_columns() != 0) {
    if (members.num_columns() != key_count + 4 || targets.num_columns() != key_count ||
        targets.num_rows() != groups) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "hull member layout");
    }
    auto grouped = grouping(env, leading(members, static_cast<std::size_t>(key_count)),
                            members.num_rows(), &targets, groups);
    if (!uniform_srid) {
      auto const labels = ::cudf::gather(::cudf::table_view{{members.column(key_count + 3)}},
                                       grouped.rows->view(), ::cudf::out_of_bounds_policy::DONT_CHECK,
                                       env.stream, env.mr);
      auto const [low, high] = group_labels(env, labels->get_column(0).view(), grouped.offsets->view());
      if (auto const mixed = values_internal::differing_labels(env, low->view(), high->view())) {
        throw aggregate_mixed_srid_error("LWGEOM_collect_garray", families, *mixed);
      }
    }
    children = ::cudf::gather(leading(members, 3, static_cast<std::size_t>(key_count)),
                            grouped.rows->view(), ::cudf::out_of_bounds_policy::DONT_CHECK,
                            env.stream, env.mr)
                   ->release();
    offsets = ::cudf::cast(grouped.offsets->view(), ::cudf::data_type{::cudf::type_id::INT32},
                         env.stream, env.mr);
  } else {
    children.push_back(::cudf::make_empty_column(::cudf::type_id::FLOAT64));
    children.push_back(::cudf::make_empty_column(::cudf::type_id::FLOAT64));
    children.push_back(::cudf::make_empty_column(::cudf::type_id::UINT8));
    offsets = constant_column(::cudf::data_type{::cudf::type_id::INT32}, 0, groups + 1, env.stream,
                              env.mr);
  }
  auto const rows = children.front()->size();
  auto points = ::cudf::make_structs_column(rows, std::move(children), 0, rmm::device_buffer{},
                                          env.stream, env.mr);
  return ::cudf::make_lists_column(groups, std::move(offsets), std::move(points), 0,
                                 rmm::device_buffer{});
}

Column aggregate_geometry_groups(Env& env, std::size_t relation, ::cudf::table_view members,
                    ::cudf::size_type key_count, ::cudf::table_view targets,
                    ::cudf::size_type groups, std::uint32_t families, bool collect) {
  auto const count = static_cast<std::uint64_t>(groups);
  std::unique_ptr<::cudf::column> wkb;
  std::unique_ptr<::cudf::column> offsets;
  std::unique_ptr<::cudf::column> low;
  std::unique_ptr<::cudf::column> high;
  if (members.num_columns() != 0 && members.num_rows() != 0 && targets.num_columns() != 0) {
    if (members.num_columns() != key_count + 2 || targets.num_columns() != key_count ||
        targets.num_rows() != groups) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry aggregate member layout");
    }
    auto grouped = grouping(env, leading(members, static_cast<std::size_t>(key_count)),
                            members.num_rows(), &targets, groups);
    auto gathered = ::cudf::gather(
        ::cudf::table_view{{members.column(key_count), members.column(key_count + 1)}},
        grouped.rows->view(), ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
    auto columns = gathered->release();
    wkb = std::move(columns[0]);
    offsets = std::move(grouped.offsets);
    std::tie(low, high) = group_labels(env, columns[1]->view(), offsets->view());
  } else {
    wkb = ::cudf::make_empty_column(::cudf::type_id::STRING);
    offsets = constant_column(::cudf::data_type{::cudf::type_id::UINT64}, 0, groups + 1, env.stream,
                              env.mr);
    high = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, groups,
                                         ::cudf::mask_state::ALL_NULL, env.stream, env.mr);
  }
  if (low != nullptr) {
    if (auto const mixed = values_internal::differing_labels(env, low->view(), high->view())) {
      throw aggregate_mixed_srid_error(collect ? "LWGEOM_collect_garray" : "ST_Union", families,
                                       *mixed);
    }
    low.reset();
  }

  cugeo_geometry_cuda_geometry* decoded{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("decode geometry aggregate members");
  auto const decode = cugeo::geometry::cudf_interop::decode_wkb(
      env.spatial, env.cuda_context, env.device_ordinal, wkb->view(),
      collect ? cugeo::geometry::cudf_interop::wkb_family::any : cugeo::geometry::cudf_interop::wkb_family::multipolygon,
      aggregate_identity(env, relation), env.stream,
      env.mr, &decoded, &diagnostic, {.explicit_srid = true});
  CarriedGeometry::Owned member_geometry{decoded};
  auto const mismatch = collect ? "ST_Collect aggregate member that is not XY" :
      "ST_Union aggregate member that is not an XY Polygon or MultiPolygon";
  // The members are this stage's own EWKB, so an unsupported family is
  // the only rejected record the decode can meet.
  if (decode.status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
                      std::string{mismatch} + ": " +
                          std::string{spatial_diagnostic_message(diagnostic, "")});
  }
  if (decode.status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(decode.status, diagnostic, "decode geometry aggregate members");
  }
  if (decode.mismatch) throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, mismatch);
  wkb.reset();

  cugeo_geometry_cuda_geometry* unioned{};
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const identity = aggregate_identity(env, relation);
  auto const finish = [&]<class Request>(Request request, auto call) {
    request.group_count = count;
    request.group_offsets = offsets->view().head<std::uint64_t>();
    request.group_offsets_bytes = (count + 1) * sizeof(std::uint64_t);
    request.identity = identity;
    request.cuda_context = env.cuda_context;
    request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
    request.device_ordinal = env.device_ordinal;
    return call(env.spatial, member_geometry.get(), &request, &unioned, nullptr, &diagnostic);
  };
  env.spatial_call(collect ? "collect geometry groups" : "union geometry groups");
  auto const status = collect
      ? finish(cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_collect_groups_desc>(),
               cugeo_geometry_cuda_geometry_collect_groups_device)
      : finish(cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_union_groups_desc>(),
               cugeo_geometry_cuda_geometry_union_groups_device);
  CarriedGeometry::Owned owned{unioned};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "finish geometry aggregate groups");
  member_geometry.reset();
  return values_internal::publish_labelled_geometry(env, std::move(owned), identity, high->view(),
                                                   groups);
}

}
