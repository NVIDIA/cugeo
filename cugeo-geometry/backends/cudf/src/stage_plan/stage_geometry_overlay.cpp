// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage::values_internal {
namespace {

std::uint32_t overlay_operation(Call call) {
  switch (call) {
    case Call::kIntersection: return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_INTERSECTION;
    case Call::kDifference: return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_DIFFERENCE;
    case Call::kUnion: return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_UNION;
    case Call::kSymDifference: return CUGEO_GEOMETRY_CUDA_GEOMETRY_OVERLAY_SYM_DIFFERENCE;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry overlay call");
  }
}

char const* overlay_name(Call call) {
  switch (call) {
    case Call::kIntersection: return "ST_Intersection";
    case Call::kDifference: return "ST_Difference";
    case Call::kUnion: return "ST_Union";
    default: return "ST_SymDifference";
  }
}

// A decoded operand with no present row (every row NULL, or none at all):
// the overlay of each of its rows is NULL whatever layout it decoded to.
bool no_present_row(GeometryColumn const& geometry) {
  return !geometry.constant && geometry.kind != CUGEO_GEOMETRY_CUDA_REGION && geometry.family_mask == 0;
}

GeometryColumn const& overlay_operand(Column const& value, Call call) {
  if (value.kind != Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry overlay operand");
  }
  auto const& geometry = value.geometry;
  if (geometry.unavailable) {
    not_executable(
        "a binary geometry operand is unavailable (streamed rows not kept past a stage "
        "breaker)");
  }
  if (call == Call::kMakeLine) return geometry;
  // A WKB-stored operand (a computed result of any family) overlays row by
  // row: the SDK refuses a nonempty row that is not a Polygon or
  // MultiPolygon.
  if (!(geometry.constant && geometry.null_constant) && geometry.kind != CUGEO_GEOMETRY_CUDA_REGION &&
      geometry.kind != CUGEO_GEOMETRY_CUDA_WKB && !no_present_row(geometry)) {
    std::string reason = overlay_name(call);
    reason += " overlays Polygon and MultiPolygon rows; an operand decodes as Points";
    not_executable(reason);
  }
  return geometry;
}

// UINT64 geometry rows of `geometry` for each of `rows` relation rows: its
// constant row everywhere, or its aligned rows.
std::unique_ptr<::cudf::column> operand_rows(Env& env, Frame const& relation,
                                           GeometryColumn const& geometry,
                                           ::cudf::size_type rows) {
  if (geometry.constant) {
    ::cudf::numeric_scalar<std::uint64_t> row{geometry.constant_row, true, env.stream, env.mr};
    return ::cudf::make_column_from_scalar(row, rows, env.stream, env.mr);
  }
  return device_rows(env, relation, geometry);
}

struct Overlaid final {
  CarriedGeometry::Owned geometry;
  cugeo_geometry_cuda_geometry_info info;
  cugeo_geometry_cuda_geometry_identity identity;
};

// Overlays operand row i of `left` and `right` for each of `rows` rows of
// `relation` (a constant operand's row in every one), writing one contact
// flag per row to `contacts` when it is non-null.
Overlaid overlay_rows(Env& env, Expr const& expression, Frame const& relation,
                      GeometryColumn const& left, GeometryColumn const& right,
                      ::cudf::size_type rows, std::uint8_t* contacts) {
  inspect_pending_geometry(env, left);
  inspect_pending_geometry(env, right);
  auto const left_rows = operand_rows(env, relation, left, rows);
  auto const right_rows = operand_rows(env, relation, right, rows);
  auto const count = static_cast<std::uint64_t>(rows);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_overlay_desc>();
  if (expression.call != Call::kMakeLine) request.operation = overlay_operation(expression.call);
  request.count = count;
  request.left_rows = count == 0 ? nullptr : left_rows->view().head<std::uint64_t>();
  request.right_rows = count == 0 ? nullptr : right_rows->view().head<std::uint64_t>();
  request.left_rows_bytes = count * sizeof(std::uint64_t);
  request.right_rows_bytes = count * sizeof(std::uint64_t);
  if (contacts != nullptr && count != 0) {
    request.contacts = contacts;
    request.contacts_bytes = count;
  }
  request.identity = derived_identity(env, left);
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  cugeo_geometry_cuda_geometry* overlaid{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const* action = expression.call == Call::kMakeLine ? "construct LineString rows" : "overlay geometry rows";
  env.spatial_call(action);
  cugeo_geometry_cuda_status status;
  if (expression.call == Call::kMakeLine) {
    auto line = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_make_line_desc>();
    line.count = request.count;
    line.left_rows = request.left_rows; line.right_rows = request.right_rows;
    line.left_rows_bytes = request.left_rows_bytes; line.right_rows_bytes = request.right_rows_bytes;
    line.identity = request.identity; line.cuda_context = request.cuda_context;
    line.producer_stream = request.producer_stream; line.device_ordinal = request.device_ordinal;
    status = cugeo_geometry_cuda_geometry_make_line_device(env.spatial, left.handle, right.handle,
                                             &line, &overlaid, nullptr, &diagnostic);
  } else {
    status = cugeo_geometry_cuda_geometry_overlay_device(env.spatial, left.handle, right.handle,
                                            &request, &overlaid, nullptr, &diagnostic);
  }
  CarriedGeometry::Owned owned{overlaid};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, action);
  auto const info = inspected_geometry(env, overlaid, "inspect overlaid geometry");
  return {std::move(owned), info, request.identity};
}

}

bool overlay_call(Expr const& expression) {
  return expression.kind == ExprKind::kCall &&
         (expression.call == Call::kIntersection || expression.call == Call::kDifference ||
          expression.call == Call::kUnion || expression.call == Call::kSymDifference);
}

namespace {

// The overlay of a pair of constant operands, computed once per execution
// when the execution keeps both handles; `contacts`, when non-null,
// receives its one contact flag.
Column overlaid_constant_pair(Env& env, Expr const& expression, GeometryColumn const& left,
                              GeometryColumn const& right,
                              std::unique_ptr<::cudf::column>* contacts) {
  auto const key =
      constant_geometry_key(expression, contacts != nullptr ? 1U : 0U, {&left, &right});
  if (key.has_value()) {
    if (auto const* known = computed_constant(env, *key)) {
      if (contacts != nullptr) {
        *contacts = std::make_unique<::cudf::column>(known->contacts->view(), env.stream, env.mr);
      }
      return known->value;
    }
  }
  auto touched = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT8}, 1,
                                           ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  auto [owned, info, identity] =
      overlay_rows(env, expression, Frame{}, left, right, 1,
                   contacts != nullptr ? touched->mutable_view().head<std::uint8_t>() : nullptr);
  (void)identity;
  std::shared_ptr<::cudf::column const> constant_contacts;
  if (key.has_value() && contacts != nullptr) {
    constant_contacts = std::make_shared<::cudf::column>(touched->view(), env.stream, env.mr);
  }
  if (contacts != nullptr) *contacts = std::move(touched);
  Column result;
  result.kind = Column::Kind::kGeometry;
  auto& out = result.geometry;
  out.kind = info.kind;
  out.family_mask = info.family_mask;
  out.rows = 1;
  out.constant = true;
  out.constant_row = 0;
  out.derived = std::shared_ptr<cugeo_geometry_cuda_geometry>(owned.release(), CarriedGeometry::Release{});
  out.handle = out.derived.get();
  if (key.has_value()) {
    remember_constant(env, *key, result, {&left, &right}, std::move(constant_contacts));
  }
  return result;
}

// The overlay of two operands with a present row each (geometry_overlay),
// in the form constant_result decides.
Column overlay(Env& env, Expr const& expression, Frame const& relation,
               GeometryColumn const& left, GeometryColumn const& right, bool constant_result,
               std::unique_ptr<::cudf::column>* contacts) {
  if (left.constant && right.constant) {
    auto pair = overlaid_constant_pair(env, expression, left, right, contacts);
    if (constant_result) return pair;
    if (contacts != nullptr) {
      auto const zeros = constant_column(::cudf::data_type{::cudf::type_id::INT32}, 0,
                                         relation.rows, env.stream, env.mr);
      auto repeated =
          ::cudf::gather(::cudf::table_view{{(*contacts)->view()}}, zeros->view(),
                       ::cudf::out_of_bounds_policy::DONT_CHECK, env.stream, env.mr);
      *contacts = std::move(repeated->release().front());
    }
    return positional_constant_geometry(env, pair.geometry, relation.rows);
  }
  auto touched = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT8}, relation.rows,
                                           ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  auto [owned, info, identity] =
      overlay_rows(env, expression, relation, left, right, relation.rows,
                   contacts != nullptr && relation.rows != 0
                       ? touched->mutable_view().head<std::uint8_t>()
                       : nullptr);
  if (contacts != nullptr) *contacts = std::move(touched);
  auto result = publish_positional_geometry(env, std::move(owned), info, identity, relation.rows);
  result.geometry.unconstrained_labels = left.unconstrained_labels || right.unconstrained_labels;
  return result;
}

}

Column geometry_pair(Env& env, Expr const& expression, Frame const& relation,
                        std::unique_ptr<::cudf::column>* contacts) {
  auto const arguments = env.plan.call_arguments(expression);
  auto const left_value = evaluate(env, arguments[0], relation);
  auto const right_value = evaluate(env, arguments[1], relation);
  // The plan decides the result's form on every page: a constant expression
  // gives one constant; an expression whose operands vary by row gives
  // positional rows, on a page where both operands hold one row too. A
  // constant expression over an operand held row by row stays positional.
  auto const constant_result = expression.constant &&
                               left_value.kind == Column::Kind::kGeometry &&
                               left_value.geometry.constant &&
                               right_value.kind == Column::Kind::kGeometry &&
                               right_value.geometry.constant;
  // A relation without rows has nothing to overlay, whatever its operands
  // decoded to.
  auto const no_rows = relation.rows == 0 && !constant_result;
  auto const& left = no_rows ? left_value.geometry : overlay_operand(left_value, expression.call);
  auto const& right =
      no_rows ? right_value.geometry : overlay_operand(right_value, expression.call);
  // Strict: a NULL operand makes the result NULL; so does an operand with
  // no present row.
  auto const null_operand = [](GeometryColumn const& g) {
    return (g.constant && g.null_constant) || no_present_row(g);
  };
  auto const null_result = [&](::cudf::column_view = {}) {
    if (contacts != nullptr) {
      *contacts = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT8}, 0);
    }
    // NULL rows carry fresh ids where the other pages are positional, so a
    // frame keeps the same lineage slots on every page.
    if (!constant_result) return positional_null_geometry(env, relation.rows);
    Column result;
    result.kind = Column::Kind::kGeometry;
    result.geometry.constant = true;
    result.geometry.null_constant = true;
    return result;
  };
  if (no_rows || null_operand(left) || null_operand(right)) return null_result();
  return spatial_value_errors(
      env, expression.call, false, left, right, relation,
      [&](Frame const& rows, GeometryColumn const& a, GeometryColumn const& b) {
        return overlay(env, expression, rows, a, b, constant_result, contacts);
      },
      null_result);
}


namespace {

// The overlap areas (`values`) and their validity (`valid`) of `count` pairs
// of `left` and `right` geometry rows, measured by the SDK without writing the
// intersection, one call per range: a range whose workspace does not fit
// (CUGEO_GEOMETRY_CUDA_CAPACITY) is released and measured again in halves; at one
// pair it is the SDK's resource error.
void measure_overlap_ranges(Env& env, GeometryColumn const& left, GeometryColumn const& right,
                            std::uint64_t const* left_rows, std::uint64_t const* right_rows,
                            ::cudf::size_type count, double* values, bool* valid) {
  std::vector<std::pair<::cudf::size_type, ::cudf::size_type>> pending;
  if (count != 0) pending.emplace_back(0, count);
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  while (!pending.empty()) {
    auto const [begin, end] = pending.back();
    pending.pop_back();
    auto const pairs = static_cast<std::uint64_t>(end - begin);
    auto request =
        cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_region_pair_selection_desc>();
    request.count = pairs;
    request.left_rows = left_rows + begin;
    request.right_rows = right_rows + begin;
    request.left_rows_bytes = request.right_rows_bytes = pairs * sizeof(std::uint64_t);
    request.cuda_context = env.cuda_context;
    request.producer_stream = stream;
    request.device_ordinal = env.device_ordinal;
    cugeo_geometry_cuda_result* raw{};
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    env.spatial_call("measure overlap areas");
    auto const refused = env.faults != nullptr && env.faults->overlap_area_pairs != 0 &&
                         pairs > env.faults->overlap_area_pairs;
    auto const status = refused ? CUGEO_GEOMETRY_CUDA_CAPACITY
                                : cugeo_geometry_cuda_measure_region_pair_areas_device(
                                      env.spatial, left.handle, right.handle, &request, &raw,
                                      nullptr, &diagnostic);
    cugeo::geometry::cuda::result result{raw};
    if (status == CUGEO_GEOMETRY_CUDA_CAPACITY && pairs > 1) {
      result.reset();
      auto const middle = begin + (end - begin) / 2;
      pending.emplace_back(middle, end);
      pending.emplace_back(begin, middle);
      ++env.overlap_areas.splits;
      continue;
    }
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "measure overlap areas");
    }
    ++env.overlap_areas.calls;
    env.overlap_areas.pairs += pairs;
    auto view =
        cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_region_pair_area_result_view>();
    auto lease = sdk_device_lease(env.retained_leases);
    lease.acquire(
        [&](cugeo_geometry_cuda_device_lease** out,
            cugeo_geometry_cuda_diagnostic* borrowed) noexcept {
          return cugeo_geometry_cuda_result_borrow_region_pair_areas_device(result.get(), stream,
                                                                            &view, out, borrowed);
        },
        "borrow overlap areas");
    if (view.length != pairs || view.overlap == nullptr || view.overlap_validity == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "overlap area result");
    }
    require_cuda(cudaMemcpyAsync(values + begin, view.overlap, pairs * sizeof(double),
                                 cudaMemcpyDeviceToDevice, env.stream.get()),
                 "copy overlap areas");
    require_cuda(cudaMemcpyAsync(valid + begin, view.overlap_validity, pairs,
                                 cudaMemcpyDeviceToDevice, env.stream.get()),
                 "copy overlap area validity");
    lease.release("release overlap areas");
  }
}

// The FLOAT64 overlap areas of `rows` operand row pairs (a constant
// operand's row in every one), NULL where an operand row is NULL. Over one
// geometry, each unordered pair of rows is measured once: the overlap area
// is the same in either operand order.
std::unique_ptr<::cudf::column> measured_overlaps(Env& env, Frame const& relation,
                                                GeometryColumn const& left,
                                                GeometryColumn const& right,
                                                ::cudf::size_type rows) {
  inspect_pending_geometry(env, left);
  inspect_pending_geometry(env, right);
  auto const left_rows = operand_rows(env, relation, left, rows);
  auto const right_rows = operand_rows(env, relation, right, rows);
  auto const uint64 = ::cudf::data_type{::cudf::type_id::UINT64};
  ::cudf::column_view measured_left = left_rows->view();
  ::cudf::column_view measured_right = right_rows->view();
  std::unique_ptr<::cudf::table> distinct;
  std::unique_ptr<::cudf::table> keys;
  if (left.handle == right.handle && rows > 1) {
    auto low = ::cudf::binary_operation(left_rows->view(), right_rows->view(),
                                        ::cudf::binary_operator::NULL_MIN, uint64, env.stream,
                                        env.mr);
    auto high = ::cudf::binary_operation(left_rows->view(), right_rows->view(),
                                         ::cudf::binary_operator::NULL_MAX, uint64, env.stream,
                                         env.mr);
    std::vector<std::unique_ptr<::cudf::column>> columns;
    columns.push_back(std::move(low));
    columns.push_back(std::move(high));
    keys = std::make_unique<::cudf::table>(std::move(columns));
    auto const sorted = ::cudf::sort(keys->view(), {}, {}, env.stream, env.mr);
    distinct = ::cudf::unique(sorted->view(), {0, 1}, ::cudf::duplicate_keep_option::KEEP_FIRST,
                              ::cudf::null_equality::EQUAL, env.stream, env.mr);
    if (distinct->num_rows() < rows) {
      measured_left = distinct->get_column(0).view();
      measured_right = distinct->get_column(1).view();
    } else {
      distinct.reset();
    }
  }
  auto const measured = measured_left.size();
  auto values = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::FLOAT64}, measured,
                                            ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  auto valid = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, measured,
                                           ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  measure_overlap_ranges(env, left, right, measured_left.data<std::uint64_t>(),
                         measured_right.data<std::uint64_t>(), measured,
                         values->mutable_view().data<double>(),
                         valid->mutable_view().data<bool>());
  if (distinct != nullptr) {
    // Each pair reads its unordered pair's measurement.
    auto const at = ::cudf::lower_bound(distinct->view(), keys->view(),
                                        {::cudf::order::ASCENDING, ::cudf::order::ASCENDING},
                                        {::cudf::null_order::BEFORE, ::cudf::null_order::BEFORE},
                                        env.stream, env.mr);
    auto gathered = ::cudf::gather(::cudf::table_view{{values->view(), valid->view()}},
                                   at->view(), ::cudf::out_of_bounds_policy::DONT_CHECK,
                                   env.stream, env.mr)
                        ->release();
    values = std::move(gathered[0]);
    valid = std::move(gathered[1]);
  }
  auto [mask, nulls] = ::cudf::bools_to_mask(valid->view(), env.stream, env.mr);
  values->set_null_mask(std::move(*mask), nulls);
  return values;
}

// The overlap areas of a Point-layout operand and another operand: +0 where
// both rows are present (a Point bounds no area), NULL elsewhere.
std::unique_ptr<::cudf::column> point_overlaps(Env& env, Frame const& relation,
                                             GeometryColumn const& left,
                                             GeometryColumn const& right) {
  auto const both = ::cudf::binary_operation(
      present_relation_rows(env, relation, left)->view(),
      present_relation_rows(env, relation, right)->view(), ::cudf::binary_operator::LOGICAL_AND,
      ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  ::cudf::numeric_scalar<double> zero{0.0, true, env.stream, env.mr};
  auto values = ::cudf::make_column_from_scalar(zero, relation.rows, env.stream, env.mr);
  auto [mask, nulls] = ::cudf::bools_to_mask(both->view(), env.stream, env.mr);
  values->set_null_mask(std::move(*mask), nulls);
  return values;
}

}

Column overlap_area(Env& env, Expr const& area, Frame const& relation) {
  auto const& intersection = env.plan.expressions()[env.plan.call_arguments(area)[0]];
  auto const arguments = env.plan.call_arguments(intersection);
  auto const left_value = evaluate(env, arguments[0], relation);
  auto const right_value = evaluate(env, arguments[1], relation);
  auto const geometry = [](Column const& value) {
    return value.kind == Column::Kind::kGeometry && !value.geometry.unavailable &&
           !value.geometry.null_constant && !no_present_row(value.geometry);
  };
  // The overlay, then ST_Area, answers every other form: no rows, a NULL or
  // constant pair, and a WKB-stored operand (a computed geometry).
  if (relation.rows == 0 || !geometry(left_value) || !geometry(right_value) ||
      (left_value.geometry.constant && right_value.geometry.constant)) {
    return geometry_measure(env, area, relation);
  }
  auto const& left = left_value.geometry;
  auto const& right = right_value.geometry;
  auto const region = [](GeometryColumn const& g) { return g.kind == CUGEO_GEOMETRY_CUDA_REGION; };
  auto const point = [](GeometryColumn const& g) { return g.kind == CUGEO_GEOMETRY_CUDA_POINT; };
  auto const per_value = [&](GeometryColumn const& g) {
    return geometry_identity(env, g).srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE;
  };
  // Other layouts, and per-value SRIDs (whose row pairs the overlay compares
  // label by label), take the overlay.
  if (!(region(left) || point(left)) || !(region(right) || point(right)) || per_value(left) ||
      per_value(right)) {
    return geometry_measure(env, area, relation);
  }
  auto const null_result = [&](::cudf::column_view = {}) {
    return value_column(all_null_column(env, ::cudf::data_type{::cudf::type_id::FLOAT64},
                                        relation.rows));
  };
  return spatial_value_errors(
      env, Call::kIntersection, false, left, right, relation,
      [&](Frame const& rows, GeometryColumn const& a, GeometryColumn const& b) {
        // Operands of two SRIDs raise the overlay's error, PostGIS's.
        auto const srids = std::array{geometry_srid(env, a), geometry_srid(env, b)};
        if (srids[0] != srids[1]) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_MIXED_SRID,
                            "lwgeom_intersection_prec: Operation on mixed SRID geometries (" +
                                std::to_string(srids[0]) + " != " + std::to_string(srids[1]) +
                                ")");
        }
        return value_column(region(a) && region(b) ? measured_overlaps(env, rows, a, b, rows.rows)
                                                   : point_overlaps(env, rows, a, b));
      },
      null_result);
}

}
