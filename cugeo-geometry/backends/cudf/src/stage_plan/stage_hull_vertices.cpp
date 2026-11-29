// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the Point hull member rows (see stage_hull_vertices.hpp): their
// extraction, the grouped hull vertex selection that reduces them and the
// grouped hull-area SDK call. Does not own the generic aggregates, or the
// partition and spill policy.

#include "stage_plan/stage_hull_vertices.hpp"
#include "stage_plan/stage_member_grouping.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "point_row_geometry.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_fused.hpp"
#include "stage_plan/stage_hull_span.hpp"
#include "stage_plan/stage_geometry_aggregate.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <cuda_runtime_api.h>
#include <rmm/error.hpp>

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::unique_ptr<::cudf::column>;
using TablePtr = std::unique_ptr<::cudf::table>;

// Member columns after the keys.
constexpr std::size_t kPointColumns = 4;

void release_result(void*, cugeo_geometry_cuda_result* result) noexcept { cugeo_geometry_cuda_result_release(result); }

ColumnPtr int32_zeros(Env& env, ::cudf::size_type rows) {
  return constant_column(::cudf::data_type{::cudf::type_id::INT32}, 0, rows, env.stream, env.mr);
}

ColumnPtr all_null_areas(Env& env, ::cudf::size_type rows) {
  return ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::FLOAT64}, rows,
                                       ::cudf::mask_state::ALL_NULL, env.stream, env.mr);
}

[[noreturn]] void unsupported_points(std::string_view reason) {
  std::string message = "Point hull members: ";
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, std::string_view{message});
}

// Point geometry over the x, y, state and original SRID columns of `points`.
std::unique_ptr<PointRowGeometry> point_geometry(Env& env, std::size_t stage,
                                                 ::cudf::table_view points,
                                                 std::optional<std::int32_t> uniform_srid) {
  auto identity = derived_point_identity(0x686f6c6c2d616767ULL, stage, ++env.derived_geometries);
  identity.srid = uniform_srid.value_or(0);
  identity.srid_mode = uniform_srid ? CUGEO_GEOMETRY_CUDA_SRID_UNIFORM : CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
  env.spatial_call("build collected Point geometry");
  return std::make_unique<PointRowGeometry>(env.spatial, points.column(0), points.column(1),
                                            points.column(2), uniform_srid ? nullptr : &points.column(3), identity, env.cuda_context,
                                            env.device_ordinal, env.stream);
}

cugeo_geometry_cuda_cuda_grouped_point_rows_desc membership(Env& env, PointRowGeometry const& geometry,
                                              ::cudf::column_view point_rows,
                                              ::cudf::column_view offsets) {
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_grouped_point_rows_desc>();
  request.member_count = static_cast<std::uint64_t>(point_rows.size());
  request.point_rows = point_rows.data<std::uint64_t>();
  request.point_rows_bytes = request.member_count * sizeof(std::uint64_t);
  request.group_count = static_cast<std::uint64_t>(offsets.size() - 1);
  request.group_offsets = offsets.data<std::uint64_t>();
  request.group_offsets_bytes = (request.group_count + 1) * sizeof(std::uint64_t);
  request.expected_point_identity = geometry.identity();
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  return request;
}

// The hull areas of the groups of `point_rows` (UINT64 rows of `points`,
// bounded by `offsets`), through collect, convex hull and area. Without a
// uniform SRID a group whose present members' labels (column 3 of `table`;
// EMPTY members included, NULL members excluded by column 2) differ raises
// PostGIS's ST_Collect error first.
ColumnPtr composed_hull_areas(Env& env, std::size_t stage, PointRowGeometry const& points,
                              ::cudf::table_view table, ::cudf::column_view rows,
                              ::cudf::column_view offsets, std::optional<std::int32_t> uniform_srid) {
  auto const groups = offsets.size() - 1;
  if (!uniform_srid) {
    auto const map = ::cudf::cast(rows, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
    auto gathered = ::cudf::gather(::cudf::table_view{{table.column(2), table.column(3)}},
                                 map->view(), ::cudf::out_of_bounds_policy::DONT_CHECK,
                                 env.stream, env.mr);
    auto const present = ::cudf::binary_operation(
        gathered->get_column(0).view(),
        ::cudf::numeric_scalar<std::uint8_t>{CUGEO_GEOMETRY_CUDA_NULL, true, env.stream, env.mr},
        ::cudf::binary_operator::NOT_EQUAL, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
        env.mr);
    // NULL members keep their gathered label as payload: libcudf's segmented
    // reductions load the payload under NULL rows on some architectures.
    auto [mask, nulls] = ::cudf::bools_to_mask(present->view(), env.stream, env.mr);
    auto& labels = gathered->get_column(1);
    labels.set_null_mask(std::move(*mask), nulls);
    auto const [low, high] = group_labels(env, labels.view(), offsets);
    if (auto const mixed = values_internal::differing_labels(env, low->view(), high->view())) {
      throw aggregate_mixed_srid_error("LWGEOM_collect_garray", CUGEO_GEOMETRY_CUDF_FAMILY_POINT, *mixed);
    }
  }
  auto const identity = [&](std::uint8_t mode) {
    auto value = derived_point_identity(0x68756c6c2d617265ULL, stage, ++env.derived_geometries);
    value.srid = uniform_srid.value_or(0);
    value.srid_mode = mode;
    return value;
  };
  auto const derive = [&]<class Request>(cugeo_geometry_cuda_geometry* source, Request request, auto call,
                                        char const* subject) {
    request.identity = identity(CUGEO_GEOMETRY_CUDA_SRID_UNIFORM);
    request.cuda_context = env.cuda_context;
    request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
    request.device_ordinal = env.device_ordinal;
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_geometry* raw{};
    env.spatial_call(subject);
    auto const status = call(env.spatial, source, &request, &raw, nullptr, &diagnostic);
    CarriedGeometry::Owned owned{raw};
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, subject);
    return owned;
  };
  auto members = gather_geometry_rows(env, points.get(), rows,
      identity(uniform_srid ? CUGEO_GEOMETRY_CUDA_SRID_UNIFORM : CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE));
  // Collection takes one uniform label; the checked labels do not reach the
  // areas.
  if (!uniform_srid) {
    auto relabel = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_relabel_desc>();
    relabel.flags = CUGEO_GEOMETRY_CUDA_GEOMETRY_RELABEL_SHARE_STORAGE;
    members = derive(members.get(), relabel, cugeo_geometry_cuda_geometry_relabel_device,
                     "relabel hull-area members");
  }
  auto collect = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_collect_groups_desc>();
  collect.group_count = static_cast<std::uint64_t>(groups);
  collect.group_offsets = offsets.head<std::uint64_t>();
  collect.group_offsets_bytes = static_cast<std::uint64_t>(offsets.size()) * sizeof(std::uint64_t);
  auto collection = derive(members.get(), collect, cugeo_geometry_cuda_geometry_collect_groups_device,
                            "collect hull-area members");
  auto hull = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
  hull.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL;
  auto geometry = derive(collection.get(), hull, cugeo_geometry_cuda_geometry_derive_device,
                          "derive collected hulls");
  Frame relation;
  relation.rows = groups;
  GeometryColumn operand;
  operand.handle = geometry.get();
  operand.rows = static_cast<std::uint64_t>(groups);
  operand.positional = true;
  return values_internal::measure_rows(env, relation, operand, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA);
}

// Nullable FLOAT64 hull areas of the groups of `grouped`.
ColumnPtr hull_areas(Env& env, std::size_t stage, ::cudf::table_view points,
                     ::cudf::column_view point_rows, ::cudf::column_view offsets,
                     std::optional<std::int32_t> uniform_srid) {
  auto const groups = offsets.size() - 1;
  if (auto const* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->hull_area_rows != 0 && groups > 1 &&
      static_cast<std::uint64_t>(point_rows.size()) > hooks->hull_area_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "grouped Point hull areas past the test capacity");
  }
  auto const geometry = point_geometry(env, stage, points, uniform_srid);
  auto const request = membership(env, *geometry, point_rows, offsets);
  ProviderHandleOwner<cugeo_geometry_cuda_result> result{{nullptr, release_result}};
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  env.spatial_call("compute grouped Point hull areas");
  try {
    result.acquire(
      [&](cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_compute_grouped_point_hull_areas_device(env.spatial, geometry->get(),
                                                             &request, output, &stats,
                                                             diagnostic);
      },
      "compute grouped Point hull areas");
  } catch (StatusError const& error) {
    if (error.status() != CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH) throw;
    return composed_hull_areas(env, stage, *geometry, points, point_rows, offsets, uniform_srid);
  }
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_grouped_point_hull_area_result_view>();
  auto lease = sdk_device_lease(env.retained_leases);
  env.spatial_call("borrow grouped Point hull areas");
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_result_borrow_grouped_point_hull_areas_device(
            result.get(), reinterpret_cast<CUstream>(env.stream.get()), &view, output,
            diagnostic);
      },
      "borrow grouped Point hull areas");
  if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_GROUPED_POINT_HULL_AREAS ||
      view.length != static_cast<std::uint64_t>(groups) || view.capacity < view.length ||
      view.areas == nullptr || view.validity == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed grouped Point hull-area lease");
  }
  auto areas = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::FLOAT64}, groups,
                                             ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  require_cuda(cudaMemcpyAsync(areas->mutable_view().head<double>(), view.areas,
                               static_cast<std::size_t>(groups) * sizeof(double),
                               cudaMemcpyDeviceToDevice, env.stream.get()),
               "copy grouped Point hull areas");
  // Byte-per-group validity (0 or 1) read as BOOL8.
  ::cudf::column_view const validity{::cudf::data_type{::cudf::type_id::BOOL8}, groups,
                                   view.validity, nullptr, 0};
  auto [mask, nulls] = ::cudf::bools_to_mask(validity, env.stream, env.mr);
  // The blocking release fences every read of the lease on the stream.
  lease.release("release grouped Point hull areas");
  result.reset();
  if (nulls != 0) areas->set_null_mask(std::move(*mask), nulls);
  return areas;
}

}

ColumnPtr grouped_hull_areas(Env& env, std::size_t stage, ::cudf::table_view members,
                             ::cudf::column_view offsets, std::optional<std::int32_t> uniform_srid) {
  HullSpan const span{env, &Env::Hulls::area_ns};
  auto const groups = offsets.size() - 1;
  if (members.num_rows() == 0) {
    return all_null_areas(env, groups);
  }
  try {
    auto const in_order = dense_row_ids(env, 0, members.num_rows());
    return hull_areas(env, stage, members, in_order->view(), offsets, uniform_srid);
  } catch (rmm::out_of_memory const&) {
    if (groups < 2) throw;
  } catch (StatusError const& error) {
    if (error.status() != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED || groups < 2) throw;
  }
  if (env.release_device_reserve != nullptr) env.release_device_reserve(env.device_headroom_state);
  std::vector<std::uint64_t> bounds(static_cast<std::size_t>(groups) + 1);
  require_cuda(cudaMemcpyAsync(bounds.data(), offsets.data<std::uint64_t>(),
                               bounds.size() * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                               env.stream.get()),
               "hull group offsets");
  require_cuda(cudaStreamSynchronize(env.stream.get()), "hull group offsets");
  ++env.hull.area_splits;
  auto const middle = groups / 2;
  std::vector<ColumnPtr> halves;
  for (auto const& [first, last] : {std::pair{0, middle}, std::pair{middle, groups}}) {
    auto const begin = static_cast<::cudf::size_type>(bounds[first]);
    auto const end = static_cast<::cudf::size_type>(bounds[last]);
    std::vector<std::uint64_t> part(bounds.begin() + first, bounds.begin() + last + 1);
    for (auto& bound : part) bound -= bounds[first];
    auto const part_offsets = ::cudf::make_numeric_column(
        ::cudf::data_type{::cudf::type_id::UINT64}, last - first + 1, ::cudf::mask_state::UNALLOCATED,
        env.stream, env.mr);
    require_cuda(cudaMemcpyAsync(part_offsets->mutable_view().data<std::uint64_t>(), part.data(),
                                 part.size() * sizeof(std::uint64_t), cudaMemcpyHostToDevice,
                                 env.stream.get()),
                 "hull group offsets");
    require_cuda(cudaStreamSynchronize(env.stream.get()), "hull group offsets");
    auto const half = ::cudf::slice(members, {begin, end}, env.stream).front();
    halves.push_back(grouped_hull_areas(env, stage, half, part_offsets->view(), uniform_srid));
  }
  return ::cudf::concatenate(std::vector<::cudf::column_view>{halves[0]->view(), halves[1]->view()},
                           env.stream, env.mr);
}

namespace {

// The rows of `points` the hull areas of its groups depend on, ascending, as
// an INT32 gather map.
ColumnPtr hull_vertices(Env& env, std::size_t stage, ::cudf::table_view points,
                        ::cudf::column_view point_rows, ::cudf::column_view offsets,
                     std::optional<std::int32_t> uniform_srid) {
  auto const geometry = point_geometry(env, stage, points, uniform_srid);
  auto const request = membership(env, *geometry, point_rows, offsets);
  ProviderHandleOwner<cugeo_geometry_cuda_result> result{{nullptr, release_result}};
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  env.spatial_call("select grouped Point hull vertices");
  result.acquire(
      [&](cugeo_geometry_cuda_result** output, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_select_grouped_point_hull_vertices_device(env.spatial, geometry->get(),
                                                               &request, output, &stats,
                                                               diagnostic);
      },
      "select grouped Point hull vertices");
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_result_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  if (cugeo_geometry_cuda_result_get_info(result.get(), &info, &diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS ||
      info.kind != CUGEO_GEOMETRY_CUDA_RESULT_SELECTION || info.length > geometry->rows()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed grouped Point hull vertex selection");
  }
  auto const length = static_cast<::cudf::size_type>(info.length);
  if (length == 0) return int32_zeros(env, 0);
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
  auto lease = sdk_device_lease(env.retained_leases);
  env.spatial_call("borrow grouped Point hull vertices");
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* lease_diagnostic) noexcept {
        return cugeo_geometry_cuda_result_borrow_rows_device(result.get(),
                                               reinterpret_cast<CUstream>(env.stream.get()),
                                               &view, output, lease_diagnostic);
      },
      "borrow grouped Point hull vertices");
  if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_SELECTION || view.length != info.length ||
      view.left_rows == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "malformed grouped Point hull vertex lease");
  }
  ::cudf::column_view const rows{::cudf::data_type{::cudf::type_id::UINT64}, length, view.left_rows,
                               nullptr, 0};
  auto map = ::cudf::cast(rows, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
  lease.release("release grouped Point hull vertices");
  result.reset();
  return map;
}

}

std::unique_ptr<::cudf::table> member_points(Env& env, Frame const& frame,
                                           GeometryColumn const& geometry, ::cudf::size_type begin,
                                           ::cudf::size_type count) {
  if (geometry.unavailable) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "stream contract: collected geometry is unavailable");
  }
  if (geometry.constant && geometry.null_constant) {
    std::vector<ColumnPtr> columns;
    ::cudf::data_type const float64{::cudf::type_id::FLOAT64};
    columns.push_back(constant_column(float64, 0, count, env.stream, env.mr));  // 0.0
    columns.push_back(constant_column(float64, 0, count, env.stream, env.mr));
    columns.push_back(constant_column(::cudf::data_type{::cudf::type_id::UINT8}, CUGEO_GEOMETRY_CUDA_NULL, count,
                                      env.stream, env.mr));
    columns.push_back(
        constant_column(::cudf::data_type{::cudf::type_id::INT32}, 0, count, env.stream, env.mr));
    return std::make_unique<::cudf::table>(std::move(columns));
  }
  if (!point_geometry(geometry) || geometry.handle == nullptr) {
    unsupported_points("the collected geometry is not a Point geometry");
  }
  ColumnPtr source_rows;
  if (geometry.constant) {
    source_rows = constant_column(::cudf::data_type{::cudf::type_id::UINT64}, geometry.constant_row,
                                  count, env.stream, env.mr);
  } else {
    auto const rows = geometry_rows(env, frame, geometry);
    source_rows = ::cudf::cast(::cudf::slice(rows->view(), {begin, begin + count}, env.stream).front(),
                             ::cudf::data_type{::cudf::type_id::UINT64}, env.stream, env.mr);
  }
  env.spatial_call("gather collected Point rows");
  return ::cugeo::geometry::cudf::detail::gather_point_rows(env.spatial, geometry.handle,
                           source_rows->view().data<std::uint64_t>(),
                           static_cast<std::uint64_t>(count), env.cuda_context,
                           env.device_ordinal, env.stream, env.mr,
                           env.retained_leases.quarantine);
}

ColumnPtr point_hull_member_rows(Env& env, std::size_t stage, ::cudf::table_view keys,
                                 ::cudf::table_view points,
                                 std::optional<std::int32_t> uniform_srid) {
  ++env.hull.reductions;
  auto const grouped = grouping(env, keys, points.num_rows(), nullptr, 0);
  auto const rows = ::cudf::cast(grouped.rows->view(), ::cudf::data_type{::cudf::type_id::UINT64},
                              env.stream, env.mr);
  try {
    return hull_vertices(env, stage, points, rows->view(), grouped.offsets->view(), uniform_srid);
  } catch (StatusError const& error) {
    if (error.status() != CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH) throw;
    return row_positions(env, points.num_rows());
  }
}

ColumnPtr hull_member_list_areas(Env& env, std::size_t stage, ::cudf::column_view lists) {
  if (lists.type().id() != ::cudf::type_id::LIST || lists.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "hull member lists");
  }
  // A list column of no row may hold no offsets at all.
  if (lists.size() == 0) return ::cudf::make_empty_column(::cudf::type_id::FLOAT64);
  // A view of rows [offset, offset + size) of a larger list column, a prefix
  // included, shares its parent's offsets and Points: grouped_hull_areas
  // reads these rows' Points and their offsets rebased to 0.
  ::cudf::lists_column_view const groups{lists};
  auto const points = groups.get_sliced_child(env.stream);
  if (points.num_children() != 3) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "hull member lists");
  ::cudf::structs_column_view const fields{points};
  ::cudf::table_view const members{{fields.get_sliced_child(0, env.stream),
                                  fields.get_sliced_child(1, env.stream),
                                  fields.get_sliced_child(2, env.stream)}};
  auto const bounds =
      ::cudf::slice(groups.offsets(), {lists.offset(), lists.offset() + lists.size() + 1},
                  env.stream)
          .front();
  auto const first = ::cudf::get_element(bounds, 0, env.stream, env.mr);
  auto const offsets = ::cudf::binary_operation(bounds, *first, ::cudf::binary_operator::SUB,
                                              ::cudf::data_type{::cudf::type_id::UINT64},
                                              env.stream, env.mr);
  env.convex_hull_rows += static_cast<std::uint64_t>(lists.size());
  env.hull_list_rows += static_cast<std::uint64_t>(lists.size());
  // hull_member_lists raised for every group whose labels differ, and an
  // area reads no label: the members need no per-value labels.
  return grouped_hull_areas(env, stage, members, offsets->view(), 0);
}

TablePtr reduced_point_hull_rows(Env& env, std::size_t stage, ::cudf::table_view rows,
                                 std::size_t key_count, std::optional<std::int32_t> uniform_srid) {
  auto const kept = point_hull_member_rows(env, stage, leading(rows, key_count),
                                          leading(rows, kPointColumns, key_count), uniform_srid);
  return ::cudf::gather(rows, kept->view(), ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream,
                      env.mr);
}

}
