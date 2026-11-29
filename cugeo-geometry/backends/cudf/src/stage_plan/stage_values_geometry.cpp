// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cuda_failure.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "date_trunc.hpp"
#include "date_trunc_kernels.hpp"
#include "geometry_literal_contract.hpp"
#include "point_metric_pages.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_arithmetic.hpp"
#include "stage_plan/stage_capped_resource.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_kernels.hpp"
#include "stage_plan/stage_point_pair_metric.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_guarded_eval.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "timestamp_subtract_kernels.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/merge.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

// --- geometry alignment ---------------------------------------------------

bool geometry_dense(Frame const& relation, GeometryColumn const& geometry) {
  if (geometry.positional) return static_cast<std::uint64_t>(relation.rows) == geometry.rows;
  return geometry.lineage == 0 && geometry.carried == nullptr && relation.dense_first.has_value() &&
         *relation.dense_first == geometry.base_first_row &&
         static_cast<std::uint64_t>(relation.rows) == geometry.rows;
}

// Aligns a column computed for every geometry row [0, geometry.rows) with
// the relation's rows.
Column align_to_relation(Env& env, Frame const& relation,
                         GeometryColumn const& geometry,
                         std::unique_ptr<::cudf::column> per_geometry_row) {
  if (geometry_dense(relation, geometry)) {
    return value_column(std::move(per_geometry_row));
  }
  auto const map = geometry_rows(env, relation, geometry);
  auto gathered = cudf_compat::gather(::cudf::table_view{{per_geometry_row->view()}},
                                      map->view(), ::cudf::out_of_bounds_policy::DONT_CHECK,
                                      ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                      env.mr, env.mr);
  auto columns = gathered->release();
  return value_column(std::move(columns.front()));
}

namespace {

// A geometry column's stored labels: for per-value storage `rows` holds each
// geometry row's label (INT32, 0 under NULL) and `present` whether it is
// non-NULL (BOOL8); both are null for uniform storage, whose label is `srid`.
struct StoredLabels final {
  std::unique_ptr<::cudf::column> rows;
  std::unique_ptr<::cudf::column> present;
  std::int32_t srid{};
};

// Reads `geometry`'s storage under `lease`, which stays borrowed: the copies
// into `rows` and `present` are queued on env.stream, and the caller releases
// `lease` after them.
StoredLabels stored_labels(Env& env, GeometryColumn const& geometry,
                           ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease>& lease) {
  inspect_pending_geometry(env,geometry);
  auto storage=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_desc>();
  storage.geometry=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_desc>();
  env.spatial_call("borrow geometry labels");
  lease.acquire([&](cugeo_geometry_cuda_device_lease** out,cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
    return cugeo_geometry_cuda_geometry_borrow_storage_device(geometry.handle,
        reinterpret_cast<CUstream>(env.stream.get()),&storage,out,diagnostic);
  },"borrow geometry labels");
  auto const& view=storage.geometry;
  if (view.rows!=geometry.rows || (view.rows && !view.states) ||
      (view.identity.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE && view.rows && !view.row_srid))
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,"geometry label storage extent");
  StoredLabels stored{nullptr,nullptr,view.identity.srid};
  if (view.identity.srid_mode != CUGEO_GEOMETRY_CUDA_SRID_UNIFORM) {
    auto const rows=static_cast<::cudf::size_type>(view.rows);
    stored.rows=geometry_labels(view.states,view.row_srid,view.identity.srid,rows,env.stream,
                                env.mr);
    stored.present=non_null_rows(view.states,rows,env.stream,env.mr);
  }
  return stored;
}

}

SridRows per_value_srid_rows(Env& env, Frame const& relation, GeometryColumn const& geometry) {
  if (geometry.constant || geometry.null_constant)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,"per-value labels of a constant");
  auto lease=sdk_device_lease(env.retained_leases);
  auto stored=stored_labels(env,geometry,lease);
  if (!stored.rows) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,"per-value geometry label storage");
  auto labels=align_to_relation(env,relation,geometry,std::move(stored.rows));
  auto present=align_to_relation(env,relation,geometry,std::move(stored.present));
  return {std::move(labels),std::move(present),std::move(lease)};
}

Column geometry_srids(Env& env, Frame const& relation, GeometryColumn const& geometry) {
  if (geometry.null_constant)
    return value_column(all_null_column(env,::cudf::data_type{::cudf::type_id::INT32},relation.rows));
  auto lease=sdk_device_lease(env.retained_leases);
  auto stored=stored_labels(env,geometry,lease);
  lease.release("release geometry labels");
  if (!stored.rows) {
    if (geometry.constant) {
      auto const present = geometry_row_state(env, geometry, geometry.constant_row) != CUGEO_GEOMETRY_CUDA_NULL;
      return scalar_column(std::make_unique<::cudf::numeric_scalar<std::int32_t>>(
          stored.srid, present, env.stream, env.mr));
    }
    ::cudf::numeric_scalar<std::int32_t> value{stored.srid, true, env.stream, env.mr};
    auto rows = ::cudf::make_column_from_scalar(value, relation.rows, env.stream, env.mr);
    auto const present = present_relation_rows(env, relation, geometry);
    return value_column(bool_column_with_validity(env, std::move(rows), present->view()));
  }
  if (geometry.constant) {
    auto value=::cudf::get_element(stored.rows->view(),static_cast<::cudf::size_type>(geometry.constant_row),
                                env.stream,env.mr);
    value->set_valid_async(geometry_row_state(env,geometry,geometry.constant_row)!=CUGEO_GEOMETRY_CUDA_NULL,env.stream);
    return scalar_column(std::move(value));
  }
  auto aligned=align_to_relation(env,relation,geometry,std::move(stored.rows));
  auto present=align_to_relation(env,relation,geometry,std::move(stored.present));
  auto [mask,nulls]=::cudf::bools_to_mask(present.view,env.stream,env.mr);
  auto rows=std::make_unique<::cudf::column>(aligned.view,env.stream,env.mr);
  if (nulls) rows->set_null_mask(std::move(*mask),nulls);
  return value_column(std::move(rows));
}

// Byte-per-row validity from provider row states (NULL=0).
namespace {

// Per geometry row, or per row of `relation` when one is given: whether its
// SDK row state (CUGEO_GEOMETRY_CUDA_NULL, CUGEO_GEOMETRY_CUDA_EMPTY or CUGEO_GEOMETRY_CUDA_NONEMPTY) equals `state`
// (or differs from it, when `equal` is false). Over a relation only the
// states of its rows are read.
std::unique_ptr<::cudf::column> row_state_is(Env& env, GeometryColumn const& geometry,
                                           std::uint8_t state, bool equal,
                                           Frame const* relation = nullptr) {
  inspect_pending_geometry(env, geometry);
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
  auto lease = sdk_device_lease(env.retained_leases);
  env.spatial_call("borrow geometry row states");
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry.handle, stream, &view, out,
                                                       diagnostic);
      },
      "borrow geometry row states");
  if (view.length != geometry.rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry row state extent");
  }
  ::cudf::column_view states{::cudf::data_type{::cudf::type_id::UINT8},
                           static_cast<::cudf::size_type>(view.length), view.states, nullptr, 0};
  std::unique_ptr<::cudf::table> gathered;
  if (relation != nullptr && !geometry_dense(*relation, geometry)) {
    auto const map = geometry_rows(env, *relation, geometry);
    gathered = cudf_compat::gather(::cudf::table_view{{states}}, map->view(),
                                   ::cudf::out_of_bounds_policy::DONT_CHECK,
                                   ::cudf::negative_index_policy::NOT_ALLOWED, env.stream, env.mr,
                                   env.mr);
    states = gathered->view().column(0);
  }
  ::cudf::numeric_scalar<std::uint8_t> compared{state, true, env.stream, env.mr};
  auto present = ::cudf::binary_operation(
      states, compared, equal ? ::cudf::binary_operator::EQUAL : ::cudf::binary_operator::NOT_EQUAL,
      ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  lease.release("release geometry row states");
  return present;
}

}

std::unique_ptr<::cudf::column> present_rows(Env& env, GeometryColumn const& geometry) {
  return row_state_is(env, geometry, CUGEO_GEOMETRY_CUDA_NULL, false);
}

std::unique_ptr<::cudf::column> present_relation_rows(Env& env, Frame const& relation,
                                                    GeometryColumn const& geometry) {
  if (geometry.constant) {
    auto const present = !geometry.null_constant &&
                         geometry_row_state(env, geometry, geometry.constant_row) != CUGEO_GEOMETRY_CUDA_NULL;
    ::cudf::numeric_scalar<bool> value{present, true, env.stream, env.mr};
    return ::cudf::make_column_from_scalar(value, relation.rows, env.stream, env.mr);
  }
  return row_state_is(env, geometry, CUGEO_GEOMETRY_CUDA_NULL, false, &relation);
}

std::unique_ptr<::cudf::column> nonempty_rows(Env& env, GeometryColumn const& geometry) {
  return row_state_is(env, geometry, CUGEO_GEOMETRY_CUDA_NONEMPTY, true);
}

std::unique_ptr<::cudf::column> absent_rows(Env& env, GeometryColumn const& geometry) {
  return row_state_is(env, geometry, CUGEO_GEOMETRY_CUDA_NONEMPTY, false);
}

namespace {

// Per row of `relation`: whether `operand` holds a value there, non-NULL and,
// with `nonempty` set, nonempty (BOOL8, no NULLs).
Column operand_rows(Env& env, GeometryColumn const& operand, Frame const& relation,
                    bool nonempty) {
  if (operand.constant) {
    auto const present =
        !operand.null_constant &&
        (!nonempty || geometry_row_state(env, operand, operand.constant_row) == CUGEO_GEOMETRY_CUDA_NONEMPTY);
    ::cudf::numeric_scalar<bool> value{present, true, env.stream, env.mr};
    return value_column(::cudf::make_column_from_scalar(value, relation.rows, env.stream, env.mr));
  }
  return align_to_relation(env, relation, operand,
                           nonempty ? nonempty_rows(env, operand) : present_rows(env, operand));
}

// Per row of `relation`: whether both operands hold a value there.
std::unique_ptr<::cudf::column> operands_present(Env& env, GeometryColumn const& first,
                                               GeometryColumn const& second,
                                               Frame const& relation, bool nonempty) {
  auto const a = operand_rows(env, first, relation, nonempty);
  auto const b = operand_rows(env, second, relation, nonempty);
  return ::cudf::binary_operation(a.view, b.view, ::cudf::binary_operator::LOGICAL_AND,
                                ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
}

}

namespace {

// `relation` with `operands` aligned through its lineage, so a filter of the
// frame keeps them aligned with its rows: a positional operand (geometry row
// i is relation row i) becomes a lineage slot of the returned frame, through
// its carried ids (keep_positional) or, for one that carries none (a local
// Point-layout conversion, point_operand), through fresh ids offset by the
// first of them.
Frame bind_positional(Env& env, Frame const& relation, GeometryColumn (&operands)[2]) {
  auto bound = relation;
  auto const first = bound.columns.size();
  for (auto& geometry : operands) {
    if (geometry.positional && geometry.carried == nullptr) {
      if (geometry.rows != static_cast<std::uint64_t>(relation.rows)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "positional geometry rows");
      }
      geometry.base_first_row = env.positional_ids;
      bound.lineage.push_back(fresh_positional_ids(env, relation.rows));
      geometry.lineage = static_cast<std::uint32_t>(bound.lineage.size());
      geometry.positional = false;
    }
    Column value;
    value.kind = Column::Kind::kGeometry;
    value.geometry = geometry;
    bound.columns.push_back(std::move(value));
  }
  keep_positional(bound);
  for (std::size_t i = 0; i != 2; ++i) operands[i] = bound.columns[first + i].geometry;
  bound.columns.resize(first);
  return bound;
}


// TRUE within `rows` (BOOL8) where the SRID labels `left` and `right`
// (geometry_srids over a frame of `count` rows) differ as the call compares
// them: through geographic_srid where it reads geography, else exactly.
// FALSE where either label is NULL.
std::unique_ptr<::cudf::column> mixed_srid_rows(Env& env, ::cudf::size_type count, Column const& left,
                                              Column const& right, bool geography,
                                              ::cudf::column_view rows) {
  std::shared_ptr<::cudf::column> keep[2];
  ::cudf::column_view labels[2]{as_column(env, left, count, keep[0]),
                              as_column(env, right, count, keep[1])};
  std::unique_ptr<::cudf::column> compared[2];
  if (geography) {
    auto const label = [&](std::int32_t value) {
      return ::cudf::make_column_from_scalar(
          ::cudf::numeric_scalar<std::int32_t>(value, true, env.stream, env.mr), 1, env.stream,
          env.mr);
    };
    auto const unknown = label(0);
    auto const geographic = label(geographic_srid(0));
    for (std::size_t i = 0; i < 2; ++i) {
      compared[i] = ::cudf::find_and_replace_all(labels[i], unknown->view(), geographic->view(),
                                               env.stream, env.mr);
      labels[i] = compared[i]->view();
    }
  }
  auto mixed = ::cudf::binary_operation(labels[0], labels[1], ::cudf::binary_operator::NOT_EQUAL,
                                      ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  mixed = ::cudf::replace_nulls(mixed->view(),
                              ::cudf::numeric_scalar<bool>(false, true, env.stream, env.mr),
                              env.stream, env.mr);
  return ::cudf::binary_operation(rows, mixed->view(), ::cudf::binary_operator::LOGICAL_AND,
                                ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
}
}

Column spatial_value_errors(Env& env, Call call, bool geography, GeometryColumn const& first,
                            GeometryColumn const& second, Frame const& relation,
                            std::function<Column(Frame const&, GeometryColumn const&, GeometryColumn const&)> const& evaluate,
                            std::function<Column(::cudf::column_view valid)> const& absent,
                            std::optional<::cudf::column_view> extra_valid) {
  auto const recover = [&](StatusError const& error) -> Column {
    auto valid = operands_present(env, first, second, relation, false);
    if (extra_valid.has_value()) {
      valid = ::cudf::binary_operation(valid->view(), *extra_valid, ::cudf::binary_operator::LOGICAL_AND,
                                      ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
    }
    auto const raising = value_error_skips_empty(call)
                             ? operands_present(env, first, second, relation, true)
                             : nullptr;
    auto rows = raising != nullptr ? raising->view() : valid->view();
    std::unique_ptr<::cudf::column> incompatible;
    Column left_labels,right_labels;
    if (error.status()==CUGEO_GEOMETRY_CUDF_MIXED_SRID) {
      left_labels=geometry_srids(env,relation,first);
      right_labels=geometry_srids(env,relation,second);
      incompatible=mixed_srid_rows(env,relation.rows,left_labels,right_labels,geography,rows);
      rows=incompatible->view();
    }
    if (any_marked(env, rows)) {
      if (env.row_errors == nullptr) {
        auto const function = spatial_error_name(call, geography);
        if (error.status() != CUGEO_GEOMETRY_CUDF_MIXED_SRID || function.empty()) throw error;
        auto const positions = row_positions(env, relation.rows);
        auto const selected = cudf_compat::apply_retention_mask(
            ::cudf::table_view{{positions->view()}}, rows, env.stream, env.mr);
        auto const at = ::cudf::get_element(selected->view().column(0), 0, env.stream, env.mr);
        auto const row = static_cast<::cudf::numeric_scalar<::cudf::size_type> const&>(*at)
                             .value(env.stream);
        std::uint32_t const families[2]{relation_row_family(env, relation, first, row),
                                        relation_row_family(env, relation, second, row)};
        auto label=[&](Column const& value) {
          std::shared_ptr<::cudf::column> keep;
          auto view=as_column(env,value,relation.rows,keep);
          auto at=::cudf::get_element(view,row,env.stream,env.mr);
          return static_cast<::cudf::numeric_scalar<std::int32_t> const&>(*at).value(env.stream);
        };
        std::int32_t const srids[2]{label(left_labels),label(right_labels)};
        throw mixed_srid_error(function, families, srids);
      }
      (void)mark_rows(env, rows);
    }
    // Two uniform operands reach here only with unequal SRIDs, so no present
    // pair is compatible and absent(valid) answers every unmarked row; the
    // SDK refuses such operands whatever rows a retry selects.
    if (error.status()==CUGEO_GEOMETRY_CUDF_MIXED_SRID &&
        (geometry_identity(env,first).srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
         geometry_identity(env,second).srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE)) {
      auto compatible=::cudf::unary_operation(rows,::cudf::unary_operator::NOT,env.stream,env.mr);
      // A row outside extra_valid is NULL and may hold an incompatible pair
      // the SDK would refuse again.
      if (extra_valid.has_value()) {
        compatible=::cudf::binary_operation(compatible->view(),*extra_valid,
            ::cudf::binary_operator::LOGICAL_AND,::cudf::data_type{::cudf::type_id::BOOL8},
            env.stream,env.mr);
      }
      if (any_marked(env,compatible->view())) {
        GeometryColumn operands[2]{first, second};
        std::optional<Frame> bound;
        if (first.positional || second.positional) {
          bound = bind_positional(env, relation, operands);
        }
        return evaluate_selected_rows(env, bound ? *bound : relation, compatible->view(),
                                      [&](Frame const& subset) {
                                        return evaluate(subset, operands[0], operands[1]);
                                      });
      }
    }
    return absent(valid->view());
  };
  // The SDK compares per-value labels where it constructs a geometry; a
  // predicate or measure reads coordinates alone. After the call, whose own
  // errors (a negative radius) take precedence, a present pair whose labels
  // the call compares as unequal (mixed_srid_rows) raises here, as PostGIS
  // raises it, whatever the call computes.
  auto const mixed_labels = [&] {
    if (geometry_identity(env, first).srid_mode != CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE &&
        geometry_identity(env, second).srid_mode != CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE) {
      return false;
    }
    auto evaluated = operands_present(env, first, second, relation, false);
    if (extra_valid.has_value()) {
      evaluated = ::cudf::binary_operation(evaluated->view(), *extra_valid,
                                         ::cudf::binary_operator::LOGICAL_AND,
                                         ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
    }
    auto const mixed = mixed_srid_rows(env, relation.rows, geometry_srids(env, relation, first),
                                       geometry_srids(env, relation, second), geography,
                                       evaluated->view());
    return any_marked(env, mixed->view());
  };
  try {
    auto value = evaluate(relation, first, second);
    if (!mixed_labels()) return value;
  } catch (StatusError const& error) {
    if (error.status() != CUGEO_GEOMETRY_CUDF_MIXED_SRID && error.status() != CUGEO_GEOMETRY_CUDF_NEGATIVE_RADIUS) throw;
    return recover(error);
  }
  return recover(StatusError(CUGEO_GEOMETRY_CUDF_MIXED_SRID, "operation on mixed SRID geometries"));
}

Column strict_placeholder(Env& env, ::cudf::data_type type, ::cudf::column_view valid) {
  std::unique_ptr<::cudf::scalar> zero;
  if (type.id() == ::cudf::type_id::BOOL8) {
    zero = std::make_unique<::cudf::numeric_scalar<bool>>(false, true, env.stream, env.mr);
  } else if (type.id() == ::cudf::type_id::FLOAT64) {
    zero = std::make_unique<::cudf::numeric_scalar<double>>(0.0, true, env.stream, env.mr);
  } else {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial call placeholder type");
  }
  return value_column(bool_column_with_validity(
      env, ::cudf::make_column_from_scalar(*zero, valid.size(), env.stream, env.mr), valid));
}

std::pair<rmm::device_buffer, ::cudf::size_type> validity_mask(
    Env& env, ::cudf::column_view valid, std::optional<::cudf::size_type> valid_rows) {
  auto [mask, nulls] = boolean_mask(valid, env.stream, env.mr, valid_rows);
  if (nulls != 0) cudf_compat::initialize_mask_padding(mask, valid.size(), env.stream);
  return {std::move(mask), nulls};
}

std::unique_ptr<::cudf::column> bool_column_with_validity(
    Env& env, std::unique_ptr<::cudf::column> values, ::cudf::column_view valid,
    std::optional<::cudf::size_type> valid_rows) {
  if (valid_rows == valid.size()) return values;
  auto [mask, nulls] = validity_mask(env, valid, valid_rows);
  if (nulls != 0) values->set_null_mask(std::move(mask), nulls);
  return values;
}

std::unique_ptr<::cudf::column> empty_rows(Env& env, GeometryColumn const& geometry) {
  auto empty = row_state_is(env, geometry, CUGEO_GEOMETRY_CUDA_EMPTY, true);
  auto const present = present_rows(env, geometry);
  return bool_column_with_validity(env, std::move(empty), present->view());
}

[[noreturn]] void refuse_point(GeometryColumn const& geometry, char const* operation) {
  std::string reason = operation;
  reason += " needs a Point operand; observed family ";
  reason += family_names(geometry.family_mask);
  not_executable(reason);
}

void require_point(GeometryColumn const& geometry, char const* operation) {
  if (!point_geometry(geometry)) refuse_point(geometry, operation);
}

void require_region(GeometryColumn const& geometry, char const* operation) {
  if (geometry.family_mask == 0 || !point_region_operand(geometry)) {
    std::string reason = operation;
    reason += " needs a Polygon/MultiPolygon (or mixed Point and Polygon/MultiPolygon) "
              "constant; observed family ";
    reason += family_names(geometry.family_mask);
    not_executable(reason);
  }
}

// Every (row, distance) the point metric cursor emits over the whole Point
// geometry against one Point constant row: bounded (radius) or unbounded.
// The pages are drained by scan_point_metric_pages, which checks every
// page's and lease's identity and the cursor's progress, and copied into
// owned columns before their release.
struct MetricRows final {
  std::unique_ptr<::cudf::column> rows;       // UINT64 geometry rows
  std::unique_ptr<::cudf::column> distances;  // FLOAT64
};

MetricRows metric_rows(Env& env, GeometryColumn const& points,
                       GeometryColumn const& constant, std::optional<double> radius) {
  PointMetricPageScanRequest request;
  request.spatial_context = env.spatial;
  request.points = points.handle;
  request.literal = constant.handle;
  request.literal_row = constant.constant_row;
  request.point_rows = points.rows;
  request.page_capacity = std::max<std::uint64_t>(1, points.rows);
  request.radius_bits = radius.has_value() ? std::bit_cast<std::uint64_t>(*radius) : 0;
  request.unbounded = !radius.has_value();
  request.cuda_context = env.cuda_context;
  request.device_ordinal = env.device_ordinal;
  struct Pages final {
    Env* env;
    std::vector<std::unique_ptr<::cudf::column>> rows;
    std::vector<std::unique_ptr<::cudf::column>> distances;
  } pages{&env, {}, {}};
  auto const sink = [](void* state, PointMetricPage const& page) {
    auto& out = *static_cast<Pages*>(state);
    auto& env = *out.env;
    auto const length = static_cast<::cudf::size_type>(page.length);
    auto rows = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, length,
                                          ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
    auto distances = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT64}, length,
                                               ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
    auto copied = cudaMemcpyAsync(rows->mutable_view().head<std::uint64_t>(), page.source_rows,
                                  page.length * sizeof(std::uint64_t), cudaMemcpyDeviceToDevice,
                                  env.stream.get());
    if (copied == cudaSuccess) {
      copied = cudaMemcpyAsync(distances->mutable_view().head<double>(), page.distances,
                               page.length * sizeof(double), cudaMemcpyDeviceToDevice,
                               env.stream.get());
    }
    require_cuda(copied, "copy point metric page");
    out.rows.push_back(std::move(rows));
    out.distances.push_back(std::move(distances));
  };
  auto const before = [](void* state, char const* subject) {
    static_cast<Env*>(state)->spatial_call(subject);
  };
  auto const& retained = env.retained_leases.quarantine;
  auto const telemetry = scan_point_metric_pages(
      request, env.stream, PointMetricLeaseQuarantine{retained.take, retained.state}, sink,
      &pages, before, &env);
  ++env.point_metric.scans;
  env.point_metric.capacity_retries += telemetry.capacity_retries;
  MetricRows result;
  auto concatenate = [&](std::vector<std::unique_ptr<::cudf::column>>& parts,
                         ::cudf::type_id type) -> std::unique_ptr<::cudf::column> {
    if (parts.empty()) {
      return ::cudf::make_numeric_column(::cudf::data_type{type}, 0, ::cudf::mask_state::UNALLOCATED,
                                       env.stream, env.mr);
    }
    if (parts.size() == 1) return std::move(parts.front());
    std::vector<::cudf::column_view> views;
    for (auto const& part : parts) views.push_back(part->view());
    return ::cudf::concatenate(views, env.stream, env.mr);
  };
  result.rows = concatenate(pages.rows, ::cudf::type_id::UINT64);
  result.distances = concatenate(pages.distances, ::cudf::type_id::FLOAT64);
  return result;
}

std::unique_ptr<::cudf::column> as_int32_map(Env& env, ::cudf::column_view rows) {
  return ::cudf::cast(rows, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
}

// Per geometry row: TRUE where the metric emitted, FALSE elsewhere; NULL
// where the per-row operand is NULL (strict SQL NULL; EMPTY stays FALSE).
std::unique_ptr<::cudf::column> emitted_mask(Env& env, GeometryColumn const& points,
                                           ::cudf::column_view emitted_rows) {
  auto const rows = static_cast<::cudf::size_type>(points.rows);
  ::cudf::numeric_scalar<bool> no{false, true, env.stream, env.mr};
  auto target = ::cudf::make_column_from_scalar(no, rows, env.stream, env.mr);
  if (emitted_rows.size() != 0) {
    ::cudf::numeric_scalar<bool> yes{true, true, env.stream, env.mr};
    std::vector<std::reference_wrapper<::cudf::scalar const>> sources{yes};
    auto const map = as_int32_map(env, emitted_rows);
    auto scattered = ::cudf::scatter(sources, map->view(),
                                   ::cudf::table_view{{target->view()}}, env.stream,
                                   env.mr);
    target = std::move(scattered->release().front());
  }
  auto const present = present_rows(env, points);
  return bool_column_with_validity(env, std::move(target), present->view());
}

// Per geometry row: the emitted distance, NULL where nothing was emitted.
std::unique_ptr<::cudf::column> distance_column(Env& env, GeometryColumn const& points,
                                              MetricRows const& metric) {
  auto target = all_null_column(env, ::cudf::data_type{::cudf::type_id::FLOAT64},
                                static_cast<::cudf::size_type>(points.rows));
  if (metric.rows->size() == 0) return target;
  auto const map = as_int32_map(env, metric.rows->view());
  auto scattered = ::cudf::scatter(::cudf::table_view{{metric.distances->view()}},
                                 map->view(), ::cudf::table_view{{target->view()}},
                                 env.stream, env.mr);
  return std::move(scattered->release().front());
}

std::unique_ptr<::cudf::column> boolean_result(Env& env, cugeo_geometry_cuda_result* result,
                                             std::uint64_t rows) {
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_result_view>();
  auto lease = sdk_device_lease(env.retained_leases);
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_result_borrow_device(result, stream, &view, out, diagnostic);
      },
      "borrow spatial Boolean result");
  auto const length = static_cast<::cudf::size_type>(rows);
  auto values = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8},
                                          length, ::cudf::mask_state::UNALLOCATED,
                                          env.stream, env.mr);
  auto valid = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8},
                                         length, ::cudf::mask_state::UNALLOCATED,
                                         env.stream, env.mr);
  if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS || view.length != rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial Boolean result");
  }
  auto copied = cudaSuccess;
  if (rows != 0) {
    copied = cudaMemcpyAsync(values->mutable_view().head<void>(), view.values, rows,
                             cudaMemcpyDeviceToDevice, env.stream.get());
    if (copied == cudaSuccess) {
      copied = view.validity == nullptr
                   ? cudaMemsetAsync(valid->mutable_view().head<void>(), 1, rows,
                                     env.stream.get())
                   : cudaMemcpyAsync(valid->mutable_view().head<void>(), view.validity, rows,
                                     cudaMemcpyDeviceToDevice, env.stream.get());
    }
  }
  require_cuda(copied, "spatial Boolean result");
  lease.release("release spatial Boolean result");
  return bool_column_with_validity(env, std::move(values), valid->view());
}

// Topology predicate or DWithin of every Point row against one region
// constant row. Returns one nullable Boolean per geometry row.
std::unique_ptr<::cudf::column> region_predicate(Env& env, Call call,
                                               GeometryColumn const& points,
                                               GeometryColumn const& region,
                                               bool region_left,
                                               std::optional<double> radius) {
  require_point(points, "a Point/region predicate");
  require_region(region, "a Point/region predicate");
  auto const rows = points.rows;
  cugeo_geometry_cuda_result* result{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  // The scalar-region evaluation: the constant row is selected directly
  // (no per-pair maps, whatever the region geometry's row count), the region
  // box is computed once and heavy rows use the warp-cooperative edge
  // schedule. DWithin passes its radius in the request (reserved[0] bits);
  // the SDK evaluates it exactly as the DWithin pairs classifier, with the
  // negative-radius and CRS errors named in SQL operand order.
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_scalar_region_point_count_request>();
  request.operation = spatial_operation(call);
  request.operand_order = region_left ? CUGEO_GEOMETRY_CUDA_REGION_POINT : CUGEO_GEOMETRY_CUDA_POINT_REGION;
  request.region_row = region.constant_row;
  request.first_point = 0;
  request.point_count = rows;
  if (call == Call::kDWithin) {
    request.flags = CUGEO_GEOMETRY_CUDA_SCALAR_REGION_RADIUS;
    std::memcpy(&request.reserved[0], &*radius, sizeof(double));
  }
  env.spatial_call(call == Call::kDWithin ? "evaluate Point/region DWithin"
                                          : "evaluate Point/region predicate");
  auto const status = cugeo_geometry_cuda_evaluate_scalar_region_points(
      env.spatial, points.handle, region.handle, &request, &result, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "evaluate spatial predicate");
  }
  struct Guard {
    cugeo_geometry_cuda_result* value;
    ~Guard() { cugeo_geometry_cuda_result_release(value); }
  } guard{result};
  return boolean_result(env, result, rows);
}

void count_pair_predicate(Env& env, std::uint64_t pairs, cugeo_geometry_cuda_stats const& stats) {
  ++env.pair_predicates.calls;
  env.pair_predicates.pairs += pairs;
  env.pair_predicates.h2d_bytes += stats.h2d_bytes;
}

std::unique_ptr<::cudf::column> paired_rows(Env& env, Frame const& relation,
                                          GeometryColumn const& geometry) {
  if (geometry.constant) {
    return constant_column(::cudf::data_type{::cudf::type_id::UINT64}, geometry.constant_row,
                           relation.rows, env.stream, env.mr);
  }
  if (!geometry.occurrences) return device_rows(env, relation, geometry);
  auto const positions = geometry_rows(env, relation, geometry);
  auto values = cudf_compat::gather(::cudf::table_view{{*geometry.occurrences}}, positions->view(),
      ::cudf::out_of_bounds_policy::DONT_CHECK, ::cudf::negative_index_policy::NOT_ALLOWED,
      env.stream, env.mr, env.mr);
  return std::move(values->release().front());
}

[[noreturn]] void throw_paired_spatial_failure(
    cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic, GeometryColumn const& left,
    GeometryColumn const& right, char const* fallback, char const* occurrence_fallback) {
  if (status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR && (left.occurrences || right.occurrences)) {
    auto const* subject = occurrence_fallback ? occurrence_fallback : fallback;
    throw StatusError(map_decode_status(status), spatial_diagnostic_message(diagnostic, subject));
  }
  throw_spatial_failure(status, diagnostic, fallback);
}

void validate_paired_occurrence_rows(Env& env, GeometryColumn const& geometry,
                                      Frame const& relation) {
  auto rows = paired_rows(env, relation, geometry);
  auto missing = constant_column(::cudf::data_type{::cudf::type_id::UINT64}, UINT64_MAX,
                                  relation.rows, env.stream, env.mr);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
  request.count = static_cast<std::uint64_t>(relation.rows);
  request.left_rows = rows->view().data<std::uint64_t>();
  request.right_rows = missing->view().data<std::uint64_t>();
  request.left_rows_bytes = request.right_rows_bytes = request.count * sizeof(std::uint64_t);
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_result* raw{};
  auto const status = cugeo_geometry_cuda_evaluate_selected_region_pairs_device(env.spatial, geometry.handle,
      geometry.handle, CUGEO_GEOMETRY_CUDA_INTERSECTS, &request, &raw, nullptr, &diagnostic);
  cugeo::geometry::cuda::result result{raw};
  if (status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR)
    throw StatusError(map_decode_status(status), spatial_diagnostic_message(diagnostic, "paired occurrence rows"));
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw_spatial_failure(status, diagnostic, "validate paired occurrence rows");
}

// A spatial predicate over device row maps for two geometry operands. A constant
// broadcasts its stored row across pairs. Dispatch uses distance_pairs for DWithin
// (operands of any family), cugeo_geometry_cuda_evaluate_pairing_device for the topology
// predicates of one Point operand and one Point or Polygon/MultiPolygon
// operand (either SQL order; a region-layout operand of NULL or Point rows
// beside one such operand is read in the Point layout over the relation's
// rows in its own frame, point_operand_or_decline, the left one first), and
// region_pairs_predicate for every other topology pair. WKB operands are
// normalized by topology_operand before this dispatch.
// Topology operands here use Point or Region storage with Point, LineString,
// Polygon or MultiPolygon families. NULL where either operand row is NULL
// (strict). Each SDK call is counted in Env::pair_predicates.
Column pairwise_predicate(Env& env, Call call, GeometryColumn const& left_operand,
                          GeometryColumn const& right_operand, std::optional<double> radius,
                          Frame const& relation, Frame const& right_relation,
                          std::optional<std::array<::cudf::column_view, 2>> maps) try {
  if (call == Call::kDWithin) {
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto dwithin = distance_pairs(env, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN, left_operand,
                                  right_operand, radius, relation, &stats);
    // distance_pairs called the SDK iff a row exists.
    if (relation.rows != 0) {
      count_pair_predicate(env, static_cast<std::uint64_t>(relation.rows), stats);
    }
    return dwithin;
  }
  std::optional<GeometryColumn> converted;
  auto const* left_value = &left_operand;
  auto const* right_value = &right_operand;
  if (!left_operand.occurrences && !right_operand.occurrences &&
      !point_geometry(left_operand) && !point_geometry(right_operand)) {
    if (point_region_operand(right_operand)) {
      converted = point_operand_or_decline(env, left_operand, relation);
      if (converted.has_value()) left_value = &*converted;
    }
    if (!converted.has_value() && point_region_operand(left_operand)) {
      converted = point_operand_or_decline(env, right_operand, right_relation);
      if (converted.has_value()) right_value = &*converted;
    }
  }
  std::unique_ptr<::cudf::column> converted_rows;
  if (converted.has_value() && maps) {
    auto const side = left_value == &*converted ? 0 : 1;
    converted_rows = paired_rows(env, side == 0 ? relation : right_relation, *converted);
    (*maps)[side] = converted_rows->view();
  }
  auto const& left = *left_value;
  auto const& right = *right_value;
  auto const point_first =
      point_geometry(left) && (point_region_operand(right) || point_geometry(right));
  auto const region_first = point_region_operand(left) && point_geometry(right);
  if (!point_first && !region_first) {
    return region_pairs_predicate(env, call, left, right, relation, maps);
  }
  auto const rows = static_cast<std::uint64_t>(relation.rows);
  if (rows == 0) {
    return value_column(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::BOOL8}));
  }
  auto const& points = point_first ? left : right;
  auto const& regions = point_first ? right : left;
  auto const point_rows = maps ? nullptr : paired_rows(env, relation, points);
  auto const region_rows = maps ? nullptr : paired_rows(env, relation, regions);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_pairing_desc>();
  request.operation = spatial_operation(call);
  request.operand_order = point_first ? CUGEO_GEOMETRY_CUDA_POINT_REGION : CUGEO_GEOMETRY_CUDA_REGION_POINT;
  request.pair_count = rows;
  request.point_rows = (maps ? (*maps)[point_first ? 0 : 1] : point_rows->view()).data<std::uint64_t>();
  request.region_rows = (maps ? (*maps)[point_first ? 1 : 0] : region_rows->view()).data<std::uint64_t>();
  request.point_rows_bytes = rows * sizeof(std::uint64_t);
  request.region_rows_bytes = rows * sizeof(std::uint64_t);
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  cugeo_geometry_cuda_result* result{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  env.spatial_call("evaluate per-pair spatial predicate");
  auto const status = cugeo_geometry_cuda_evaluate_pairing_device(env.spatial, points.handle, regions.handle,
                                                    &request, &result, &stats, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw_paired_spatial_failure(status, diagnostic, left, right,
                                 "evaluate per-pair spatial predicate", "paired occurrences");
  struct Guard {
    cugeo_geometry_cuda_result* value;
    ~Guard() { cugeo_geometry_cuda_result_release(value); }
  } guard{result};
  count_pair_predicate(env, rows, stats);
  ++env.pair_predicates.point_calls;
  return value_column(boolean_result(env, result, rows));
} catch (StatusError const& error) {
  if (error.status() == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH &&
      (left_operand.occurrences || right_operand.occurrences)) {
    validate_paired_occurrence_rows(env, left_operand, relation);
    validate_paired_occurrence_rows(env, right_operand, right_relation);
  }
  throw;
}

// ST_Intersects between a per-row region-layout operand and a constant
// Polygon (the region-side prefilter of a spatial join, e.g. Q6's literal
// polygon): cugeo_geometry_cuda_filter_literal_region_intersects over every geometry row,
// NULL where the region row is NULL (the SDK reports it FALSE, as a WHERE
// filter would read it). The rows may hold every family of the region
// layout: Polygon, MultiPolygon, LineString and the Point rows of a mixed
// column.
Column literal_region_intersects(Env& env, GeometryColumn const& rows,
                                 GeometryColumn const& constant, bool constant_first,
                                 Frame const& relation) {
  constexpr std::uint32_t regions = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING |
                                    CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  if (rows.kind != CUGEO_GEOMETRY_CUDA_REGION || (rows.family_mask & ~regions) != 0 ||
      constant.family_mask != CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON) {
    std::string reason = "spatial:intersects between regions needs a per-row "
                         "Point/LineString/Polygon/MultiPolygon operand and a constant "
                         "Polygon; observed families ";
    reason += family_names(rows.family_mask);
    reason += " and ";
    reason += family_names(constant.family_mask);
    not_executable(reason);
  }
  auto const count = rows.rows;
  std::unique_ptr<::cudf::column> per_row;
  auto const state = count == 0 || rows.family_mask == 0 ? std::uint8_t{CUGEO_GEOMETRY_CUDA_NULL}
      : geometry_row_state(env, constant, constant.constant_row);
  if (state == CUGEO_GEOMETRY_CUDA_EMPTY) {
    return constant_first
        ? region_pairs_predicate(env, Call::kIntersects, constant, rows, relation)
        : region_pairs_predicate(env, Call::kIntersects, rows, constant, relation);
  }
  if (state != CUGEO_GEOMETRY_CUDA_NONEMPTY) {
    ::cudf::numeric_scalar<bool> no{false, true, env.stream, env.mr};
    per_row = ::cudf::make_column_from_scalar(no, static_cast<::cudf::size_type>(count),
                                            env.stream, env.mr);
  } else {
    auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_literal_region_intersects_request>();
    request.literal_row = constant.constant_row;
    request.first_row = 0;
    request.row_count = count;
    cugeo_geometry_cuda_result* result{};
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("filter regions by a literal polygon");
    auto const status = cugeo_geometry_cuda_filter_literal_region_intersects(
        env.spatial, constant.handle, rows.handle, &request, &result, nullptr, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "filter regions by a literal polygon");
    }
    struct Guard {
      cugeo_geometry_cuda_result* value;
      ~Guard() { cugeo_geometry_cuda_result_release(value); }
    } guard{result};
    per_row = boolean_result(env, result, count);
  }
  auto const present = count == 0 ? nullptr : present_rows(env, rows);
  if (present != nullptr) {
    per_row = bool_column_with_validity(env, std::move(per_row), present->view());
  }
  return align_to_relation(env, relation, rows, std::move(per_row));
}

Column spatial_predicate(Env& env, Call call, Column const& left, Column const& right,
                         std::optional<double> radius, Frame const& relation,
                         Env::DistanceCapture* capture) {
  auto const left_constant = left.geometry.constant;
  auto const& points = left_constant ? right.geometry : left.geometry;
  auto const& constant = left_constant ? left.geometry : right.geometry;
  if (left.geometry.null_constant || right.geometry.null_constant) {
    return value_column(all_null_column(env, ::cudf::data_type{::cudf::type_id::BOOL8},
                                        relation.rows));
  }
  if (is_topology_predicate(call) &&
      (left.geometry.kind == CUGEO_GEOMETRY_CUDA_WKB || right.geometry.kind == CUGEO_GEOMETRY_CUDA_WKB)) {
    auto operands = std::array<Column, 2>{left, right};
    auto const flags = topology_operand_flags(call);
    operands[0].geometry = topology_operand(env, left.geometry, relation, flags, true);
    operands[1].geometry = topology_operand(env, right.geometry, relation, flags, true);
    if (operands[0].geometry.kind != left.geometry.kind ||
        operands[1].geometry.kind != right.geometry.kind) {
      return spatial_predicate(env, call, operands[0], operands[1], radius, relation, capture);
    }
  }
  if (!left.geometry.constant && !right.geometry.constant) {
    return pairwise_predicate(env, call, left.geometry, right.geometry, radius, relation, relation);
  }
  if (points.constant || !constant.constant) {
    not_executable("a spatial call needs one per-row and one constant operand");
  }
  auto const region_constant = constant.family_mask != 0 && point_region_operand(constant);
  auto const point_path = call == Call::kDWithin ? point_geometry(constant) || region_constant
                                                 : is_topology_predicate(call) && region_constant;
  if (point_path && points.kind == CUGEO_GEOMETRY_CUDA_REGION) {
    if (auto converted = point_operand_or_decline(env, points, relation)) {
      Column operand;
      operand.kind = Column::Kind::kGeometry;
      operand.geometry = std::move(*converted);
      return left_constant
                 ? spatial_predicate(env, call, left, operand, radius, relation, capture)
                 : spatial_predicate(env, call, operand, right, radius, relation, capture);
    }
  }
  if (!geometry_dense(relation, points)) {
    if (point_path && point_geometry(points) && !points.occurrences && !points.unavailable) {
      // The constant's one-region kernels need the Points in relation order;
      // gathering them costs one pass, where a per-pair evaluation re-reads
      // the constant for every row.
      auto gathered = gather_positional(env, relation, points);
      Column operand;
      operand.kind = Column::Kind::kGeometry;
      operand.geometry.derived = std::shared_ptr<cugeo_geometry_cuda_geometry>(
          gathered.geometry.release(), CarriedGeometry::Release{});
      operand.geometry.handle = operand.geometry.derived.get();
      operand.geometry.rows = static_cast<std::uint64_t>(relation.rows);
      operand.geometry.kind = points.kind;
      operand.geometry.family_mask = points.family_mask;
      operand.geometry.positional = true;
      return left_constant ? spatial_predicate(env, call, left, operand, radius, relation)
                           : spatial_predicate(env, call, operand, right, radius, relation);
    }
    return pairwise_predicate(env, call, left.geometry, right.geometry, radius, relation, relation);
  }
  if (call == Call::kDWithin && !(point_geometry(points) && (point_geometry(constant) ||
                                                             point_region_operand(constant)))) {
    // A per-row or constant operand of another family: every row against the
    // constant through the exact any-family pair evaluator.
    return distance_pairs(env, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN, left.geometry, right.geometry,
                          radius, relation);
  }
  if (is_topology_predicate(call) && !(point_geometry(points) && point_region_operand(constant))) {
    // Every topology pair but Point rows against a Polygon/MultiPolygon
    // constant (which may mix Points): ST_Intersects of region-layout rows
    // against a constant Polygon takes the literal filter. WKB operands have
    // been normalized by topology_operand. Other constant
    // pairs use region_constant_predicate's region-pair cursor.
    constexpr std::uint32_t literal_rows = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING |
                                           CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
    if (call == Call::kIntersects && points.kind == CUGEO_GEOMETRY_CUDA_REGION &&
        constant.kind == CUGEO_GEOMETRY_CUDA_REGION && constant.family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON &&
        (points.family_mask & ~literal_rows) == 0) {
      return literal_region_intersects(env, points, constant, left_constant, relation);
    }
    return region_constant_predicate(env, call, points, constant, left_constant, relation);
  }
  if (points.kind == CUGEO_GEOMETRY_CUDA_REGION && constant.kind == CUGEO_GEOMETRY_CUDA_REGION) {
    not_executable("a non-topology predicate between a per-row region and a constant region");
  }
  std::unique_ptr<::cudf::column> per_row;
  if (constant.kind == CUGEO_GEOMETRY_CUDA_POINT) {
    require_point(points, "ST_DWithin");
    require_point(constant, "ST_DWithin");
    if (radius.has_value() && !(*radius < double(FLT_MAX)) && !(*radius < 0)) {
      // The fused point metric cursor admits radii below FLT_MAX only; a NaN
      // or larger radius, which PostgreSQL answers, takes the any-family
      // evaluator. A negative one stays here for the cursor's error.
      return distance_pairs(env, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN, left.geometry, right.geometry,
                            radius, relation);
    }
    auto const metric = metric_rows(env, points, constant, radius);
    per_row = emitted_mask(env, points, metric.rows->view());
    if (capture != nullptr) {
      if (capture->distance == nullptr && relation.rows == capture->rows) {
        capture->distance =
            align_to_relation(env, relation, points, distance_column(env, points, metric)).owned;
      } else {
        capture->withdrawn = true;
      }
    }
  } else {
    per_row = region_predicate(env, call, points, constant, left_constant, radius);
  }
  return align_to_relation(env, relation, points, std::move(per_row));
}

Column spatial_equals(Env& env, Column const& left, Column const& right, Frame const& relation) {
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  if (left.geometry.null_constant || right.geometry.null_constant) {
    return value_column(all_null_column(env, boolean, relation.rows));
  }
  if (geometry_srid(env, left.geometry) != geometry_srid(env, right.geometry)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_MIXED_SRID, "ST_Equals operands carry different SRIDs");
  }
  auto const forward = spatial_predicate(env, Call::kCovers, left, right, std::nullopt, relation);
  auto const backward = spatial_predicate(env, Call::kCovers, right, left, std::nullopt, relation);
  auto const covered = ::cudf::binary_operation(forward.view, backward.view,
                                              ::cudf::binary_operator::LOGICAL_AND, boolean,
                                              env.stream, env.mr);
  auto const present = operands_present(env, left.geometry, right.geometry, relation, false);
  auto const left_nonempty = operand_rows(env, left.geometry, relation, true);
  auto const right_nonempty = operand_rows(env, right.geometry, relation, true);
  auto const nonempty = ::cudf::binary_operation(left_nonempty.view, right_nonempty.view,
                                               ::cudf::binary_operator::LOGICAL_OR, boolean,
                                               env.stream, env.mr);
  auto const empty = ::cudf::unary_operation(nonempty->view(), ::cudf::unary_operator::NOT,
                                           env.stream, env.mr);
  auto const empties = ::cudf::binary_operation(present->view(), empty->view(),
                                              ::cudf::binary_operator::LOGICAL_AND, boolean,
                                              env.stream, env.mr);
  auto const equal = ::cudf::binary_operation(covered->view(), empties->view(),
                                            ::cudf::binary_operator::LOGICAL_OR, boolean,
                                            env.stream, env.mr);
  auto const identical = identical_rows(env, left.geometry, right.geometry, relation);
  return value_column(::cudf::binary_operation(equal->view(), identical->view(),
                                             ::cudf::binary_operator::LOGICAL_OR, boolean,
                                             env.stream, env.mr));
}

Column dwithin_radius_column(Env& env, Column const& left, Column const& right,
                             ::cudf::column_view radii, Frame const& relation) {
  std::vector<std::unique_ptr<::cudf::column>> keep;
  auto const initialized = distance_radii(env, radii, keep);
  radii = initialized.values;
  auto const valid = initialized.valid;
  ::cudf::numeric_scalar<double> zero{0.0, true, env.stream, env.mr};
  std::unique_ptr<::cudf::column> descriptor_valid;
  if (env.row_errors != nullptr) {
    auto const negative = ::cudf::binary_operation(radii, zero, ::cudf::binary_operator::LESS,
                                                 ::cudf::data_type{::cudf::type_id::BOOL8},
                                                 env.stream, env.mr);
    auto const present = operands_present(env, left.geometry, right.geometry, relation, false);
    auto const raised = ::cudf::binary_operation(present->view(), negative->view(),
                                               ::cudf::binary_operator::LOGICAL_AND,
                                               ::cudf::data_type{::cudf::type_id::BOOL8},
                                               env.stream, env.mr);
    add_row_marks(env, raised->view());
    // The SDK raises negative-radius errors for the call; marked rows must
    // be absent from its evaluation so other rows retain their values.
    ::cudf::numeric_scalar<bool> absent{false, true, env.stream, env.mr};
    descriptor_valid = ::cudf::copy_if_else(absent, valid, negative->view(),
                                          env.stream, env.mr);
  }
  // The radii are frame columns so a per-value SRID retry over a row subset
  // reads the radii of that subset.
  auto frame = relation;
  auto const radius_at = frame.columns.size();
  for (auto const& view : {radii, descriptor_valid != nullptr ? descriptor_valid->view() : valid}) {
    Column column;
    column.view = view;
    frame.columns.push_back(std::move(column));
  }
  return spatial_value_errors(env, Call::kDWithin, false, left.geometry, right.geometry, frame,
      [&](Frame const& rows, GeometryColumn const& a, GeometryColumn const& b) {
        return distance_pairs(env, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DWITHIN, a, b, std::nullopt, rows, nullptr,
                              DistanceRadii{rows.columns[radius_at].view,
                                            rows.columns[radius_at + 1].view});
      },
      [&](::cudf::column_view present) {
        return strict_placeholder(env, ::cudf::data_type{::cudf::type_id::BOOL8}, present);
      }, valid);
}

Column spatial_distance(Env& env, Column const& left, Column const& right,
                        Frame const& relation) {
  // Strict: a NULL operand (also a zero-row frame's geometry) makes every row NULL.
  if (left.geometry.null_constant || right.geometry.null_constant) {
    return value_column(all_null_column(env, ::cudf::data_type{::cudf::type_id::FLOAT64},
                                        relation.rows));
  }
  if (!left.geometry.constant && !right.geometry.constant) {
    if (!left.geometry.occurrences && !right.geometry.occurrences) {
      if (auto const points = point_operands(env, left.geometry, right.geometry, relation)) {
        return point_pair_distance(env, (*points)[0], (*points)[1], relation);
      }
    }
    return distance_pairs(env, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE, left.geometry, right.geometry,
                          std::nullopt, relation);
  }
  auto const left_constant = left.geometry.constant;
  auto const& points = left_constant ? right.geometry : left.geometry;
  auto const& constant = left_constant ? left.geometry : right.geometry;
  if (points.constant || !constant.constant) {
    not_executable("ST_Distance needs one per-row and one constant operand");
  }
  if (relation.rows != 0) ++env.point_metric.measured;
  auto const operands = point_operands(env, points, constant, relation);
  if (!operands.has_value()) {
    return distance_pairs(env, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE, left.geometry, right.geometry,
                          std::nullopt, relation);
  }
  auto const& [point_rows, point_constant] = *operands;
  if (!geometry_dense(relation, point_rows)) {
    return distance_pairs(env, CUGEO_GEOMETRY_CUDA_DISTANCE_PAIRS_DISTANCE, left.geometry, right.geometry,
                          std::nullopt, relation);
  }
  auto const metric = metric_rows(env, point_rows, point_constant, std::nullopt);
  return align_to_relation(env, relation, point_rows, distance_column(env, point_rows, metric));
}

// ST_X / ST_Y of the selected rows (NULL for NULL and EMPTY Points).
Column point_coordinate(Env& env, Column const& argument, Frame const& relation,
                        bool x) {
  if (argument.geometry.constant && argument.geometry.null_constant) {
    return scalar_column(std::make_unique<::cudf::numeric_scalar<double>>(
        0.0, false, env.stream, env.mr));
  }
  auto const operand = point_operand(env, argument.geometry, relation);
  if (!operand.has_value()) refuse_point(argument.geometry, x ? "ST_X" : "ST_Y");
  auto const& geometry = *operand;
  std::unique_ptr<::cudf::column> selection;
  ::cudf::size_type count{};
  if (geometry.constant) {
    std::uint64_t const row = geometry.constant_row;
    selection = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, 1,
                                          ::cudf::mask_state::UNALLOCATED, env.stream,
                                          env.mr);
    require_cuda(cudaMemcpyAsync(selection->mutable_view().head<void>(), &row,
                                 sizeof(row), cudaMemcpyHostToDevice,
                                 env.stream.get()),
                 "upload constant coordinate row");
    require_cuda(cudaStreamSynchronize(env.stream.get()),
                 "complete constant coordinate row upload");
    count = 1;
  } else {
    selection = device_rows(env, relation, geometry);
    count = relation.rows;
  }
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_selection_desc>();
  request.count = static_cast<std::uint64_t>(count);
  request.rows = count == 0 ? nullptr : selection->view().data<std::uint64_t>();
  request.rows_bytes = static_cast<std::uint64_t>(count) * sizeof(std::uint64_t);
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  env.point_coordinate_rows = std::max(env.point_coordinate_rows, request.count);
  cugeo_geometry_cuda_result* result{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("gather Point coordinates");
  auto status = cugeo_geometry_cuda_gather_point_coordinates_device(
      env.spatial, geometry.handle, &request, &result, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "gather Point coordinates");
  }
  struct Guard {
    cugeo_geometry_cuda_result* value;
    ~Guard() { cugeo_geometry_cuda_result_release(value); }
  } guard{result};
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_coordinate_result_view>();
  auto lease = sdk_device_lease(env.retained_leases);
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* borrow_diagnostic) noexcept {
        return cugeo_geometry_cuda_result_borrow_point_coordinates_device(result, stream, &view, out,
                                                            borrow_diagnostic);
      },
      "borrow Point coordinates");
  auto values = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT64},
                                          count, ::cudf::mask_state::UNALLOCATED,
                                          env.stream, env.mr);
  auto valid = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8},
                                         count, ::cudf::mask_state::UNALLOCATED,
                                         env.stream, env.mr);
  if (view.length != static_cast<std::uint64_t>(count)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Point coordinate result");
  }
  auto copied = cudaSuccess;
  if (count != 0) {
    copied = cudaMemcpyAsync(values->mutable_view().head<void>(), x ? view.x : view.y,
                             static_cast<std::size_t>(count) * sizeof(double),
                             cudaMemcpyDeviceToDevice, env.stream.get());
    if (copied == cudaSuccess) {
      copied = cudaMemcpyAsync(valid->mutable_view().head<void>(), view.validity,
                               static_cast<std::size_t>(count), cudaMemcpyDeviceToDevice,
                               env.stream.get());
    }
  }
  require_cuda(copied, "Point coordinate result");
  lease.release("release Point coordinates");
  auto column = bool_column_with_validity(env, std::move(values), valid->view());
  if (!geometry.constant) return value_column(std::move(column));
  auto scalar = ::cudf::get_element(column->view(), 0, env.stream, env.mr);
  return scalar_column(std::move(scalar));
}

}

namespace cugeo::geometry::cudf::detail::stage {

using namespace values_internal;

std::optional<GeometryColumn> point_operand(Env& env, GeometryColumn const& geometry,
                                            Frame const& relation) {
  return point_operand(env, geometry, relation, 0, relation.rows);
}

std::optional<GeometryColumn> point_operand(Env& env, GeometryColumn const& geometry,
                                            Frame const& relation, ::cudf::size_type begin,
                                            ::cudf::size_type end) {
  if (point_geometry(geometry)) return geometry;
  if (geometry.kind != CUGEO_GEOMETRY_CUDA_REGION || geometry.null_constant || geometry.unavailable ||
      geometry.handle == nullptr) {
    return std::nullopt;
  }
  // Declared before `rows`, whose buffer it allocates, so it outlives them.
  std::optional<CappedDeviceResource> capped;
  rmm::device_async_resource_ref map_mr = env.mr;
  if (env.faults != nullptr && env.faults->point_operand_map_bytes != 0) {
    map_mr = capped.emplace(env.mr, env.faults->point_operand_map_bytes,
                            "injected Point-layout row map allocation");
  }
  std::unique_ptr<::cudf::column> rows;
  if (geometry.constant) {
    ::cudf::numeric_scalar<std::uint64_t> const row{geometry.constant_row, true, env.stream,
                                                  env.mr};
    rows = ::cudf::make_column_from_scalar(row, 1, env.stream, env.mr);
  } else {
    auto const map = geometry_rows(env, relation, geometry, begin, end, map_mr);
    rows = ::cudf::cast(map->view(), ::cudf::data_type{::cudf::type_id::UINT64}, env.stream, map_mr);
  }
  auto const identity = derived_identity(env, geometry);
  if (env.faults != nullptr && env.faults->point_operand_rows != 0 &&
      static_cast<std::uint64_t>(rows->size()) > env.faults->point_operand_rows) {
    throw StatusError(map_spatial_status(CUGEO_GEOMETRY_CUDA_CAPACITY),
                      "injected Point-layout conversion capacity refusal");
  }
  if (env.faults != nullptr && env.faults->fail_spatial_call != 0 &&
      env.faults->point_operand_call == 0 &&
      env.faults->point_operand_gathers++ == env.faults->point_operand_skip) {
    env.faults->point_operand_call = env.faults->spatial_calls + 1;
  }
  auto gathered = gather_point_rows(env, geometry.handle, rows->view(), identity);
  if (!gathered.has_value()) return std::nullopt;
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("inspect Point-layout operand");
  auto const status = cugeo_geometry_cuda_geometry_get_info(env.spatial, gathered->get(), &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "inspect Point-layout operand");
  }
  GeometryColumn result;
  result.derived = std::shared_ptr<cugeo_geometry_cuda_geometry>(gathered->release(), CarriedGeometry::Release{});
  result.handle = result.derived.get();
  result.rows = static_cast<std::uint64_t>(rows->size());
  result.kind = info.kind;
  result.family_mask = info.family_mask;
  if (geometry.constant) {
    result.constant = true;
  } else {
    result.positional = true;
    if (relation.dense_first.has_value()) {
      result.base_first_row = *relation.dense_first + static_cast<std::uint64_t>(begin);
    }
  }
  ++env.point_layout_conversions;
  return result;
}

namespace {

// A region-layout operand point_operand_or_decline attempts to convert.
bool convertible_points(GeometryColumn const& geometry) noexcept {
  return geometry.kind == CUGEO_GEOMETRY_CUDA_REGION && !geometry.null_constant && !geometry.unavailable &&
         geometry.handle != nullptr &&
         (geometry.family_mask & ~std::uint32_t{CUGEO_GEOMETRY_CUDF_FAMILY_POINT}) == 0;
}

}

std::optional<GeometryColumn> point_operand_or_decline(Env& env, GeometryColumn const& geometry,
                                                       Frame const& relation) {
  if (point_geometry(geometry)) return geometry;
  if (!convertible_points(geometry)) return std::nullopt;
  try {
    auto operand = point_operand(env, geometry, relation);
    if (operand.has_value()) return operand;
  } catch (...) {
    auto const status = in_flight_failure().status;
    if (status != CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH && !status_exhausts_resources(status)) throw;
  }
  ++env.point_layout_declines;
  return std::nullopt;
}

std::optional<std::array<GeometryColumn, 2>> point_operands(Env& env,
                                                            GeometryColumn const& first,
                                                            GeometryColumn const& second,
                                                            Frame const& relation) {
  auto const readable = [](GeometryColumn const& g) {
    return point_geometry(g) || convertible_points(g);
  };
  if (!readable(first) || !readable(second)) return std::nullopt;
  auto converted_first = point_operand_or_decline(env, first, relation);
  if (!converted_first.has_value()) return std::nullopt;
  if (same_geometry(first, second)) {
    return std::array<GeometryColumn, 2>{*converted_first, std::move(*converted_first)};
  }
  auto converted_second = point_operand_or_decline(env, second, relation);
  if (!converted_second.has_value()) return std::nullopt;
  return std::array<GeometryColumn, 2>{std::move(*converted_first), std::move(*converted_second)};
}

std::uint32_t topology_operand_flags(Call call) noexcept {
  return call == Call::kIntersects ? 0 : CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS;
}

namespace {

// CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND of the rows of `geometry` that
// `selected` marks (every row when null). With `declinable`, nullopt where
// the SDK refuses a row (CUGEO_GEOMETRY_CUDA_UNSUPPORTED or CUGEO_GEOMETRY_CUDA_CAPACITY); every other
// failure throws.
std::optional<GeometryColumn> derived_operand(Env& env, GeometryColumn const& geometry,
                                              ::cudf::column const* selected, std::uint32_t flags,
                                              bool declinable) {
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
  request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND;
  request.flags = flags;
  if (selected != nullptr) {
    request.selected = selected->view().head<std::uint8_t>();
    request.selected_bytes = static_cast<std::uint64_t>(selected->size());
  }
  request.identity = derived_identity(env, geometry);
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  cugeo_geometry_cuda_geometry* derived{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("derive topology predicate operand rows");
  if (auto* const hooks = stage_runtime_test_hooks()) ++hooks->topology_operand_derives;
  auto const status = cugeo_geometry_cuda_geometry_derive_device(env.spatial, geometry.handle, &request,
                                                   &derived, nullptr, &diagnostic);
  if (declinable && (status == CUGEO_GEOMETRY_CUDA_UNSUPPORTED || status == CUGEO_GEOMETRY_CUDA_CAPACITY)) {
    return std::nullopt;
  }
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "derive topology predicate operand rows");
  }
  CarriedGeometry::Owned owned{derived};
  auto const info = inspected_geometry(env, derived, "inspect topology predicate operand rows");
  Column source;
  source.kind = Column::Kind::kGeometry;
  source.geometry = geometry;
  return publish_row_preserving_geometry(source, std::move(owned), request.identity, info)
      .geometry;
}

}

GeometryColumn topology_operand(Env& env, GeometryColumn const& geometry, Frame const& relation,
                                std::uint32_t flags, bool keep_points) {
  if (geometry.kind != CUGEO_GEOMETRY_CUDA_WKB || geometry.null_constant || geometry.unavailable ||
      geometry.handle == nullptr ||
      (keep_points && geometry.family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT)) {
    return geometry;
  }
  inspect_pending_geometry(env, geometry);
  auto const owner = geometry.carried != nullptr   ? std::shared_ptr<void const>(geometry.carried)
                     : geometry.derived != nullptr ? std::shared_ptr<void const>(geometry.derived)
                                                   : geometry.borrowed;
  GeometryColumn const* rows = nullptr;
  if (owner != nullptr) {
    // Every row once per geometry, which every relation reading it (each page
    // of a join) then shares. A refusal may name a row this relation does not
    // read, so then each relation derives its own rows.
    auto const key = std::pair{static_cast<cugeo_geometry_cuda_geometry const*>(geometry.handle), flags};
    auto found = env.topology_operands.find(key);
    if (found == env.topology_operands.end() || found->second.owner.expired()) {
      Env::TopologyOperand entry{owner, derived_operand(env, geometry, nullptr, flags, true)};
      found = env.topology_operands.insert_or_assign(key, std::move(entry)).first;
    }
    if (found->second.rows.has_value()) rows = &*found->second.rows;
  }
  if (rows == nullptr) {
    auto const selected = selected_rows(env, relation, geometry);
    return *derived_operand(env, geometry, selected.get(), flags, false);
  }
  auto out = geometry;
  out.handle = rows->handle;
  out.kind = rows->kind;
  out.family_mask = rows->family_mask;
  out.pending = nullptr;
  out.streamed = false;
  out.carried = rows->carried;
  out.derived = rows->derived;
  return out;
}

}
