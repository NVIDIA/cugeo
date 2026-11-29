// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_hull_vertices.hpp"
#include "cuda_failure.hpp"
#include "stage_plan/stage_values_internal.hpp"
#include "stage_plan/stage_runtime.hpp"

#include "device_memory_limit.hpp"

#include "api_boundary.hpp"
#include "date_trunc.hpp"
#include "date_trunc_kernels.hpp"
#include "geometry_literal_contract.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_arithmetic.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "stage_plan/stage_exact_arithmetic.hpp"
#include "stage_plan/stage_text.hpp"
#include "stage_plan/stage_guarded_eval.hpp"
#include "stage_plan/stage_kernels.hpp"
#include "stage_plan/stage_point_pair_metric.hpp"
#include "stage_plan/stage_qual_order.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "status_classes.hpp"
#include "timestamp_subtract_kernels.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/merge.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage::values_internal {

[[noreturn]] void not_executable(std::string_view reason) {
  std::string message = "stage program not executable at run time: ";
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
}

void require(cugeo_geometry_cudf_status status, char const* subject) {
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, subject);
}

void raise_timestamp_faults(std::uint32_t faults, char const* out_of_range,
                            cugeo_geometry_cudf_status status) {
  if ((faults & date_trunc_calendar::kOutsidePostgres) != 0) {
    throw StatusError(status, out_of_range);
  }
  if ((faults & date_trunc_calendar::kPastMicroseconds) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, kPastMicrosecondsMessage);
  }
}

Column value_column(std::unique_ptr<::cudf::column> column) {
  Column result;
  result.kind = Column::Kind::kValue;
  result.owned = ColumnPtr(column.release());
  result.view = result.owned->view();
  return result;
}

Column scalar_column(std::unique_ptr<::cudf::scalar> scalar) {
  Column result;
  result.kind = Column::Kind::kScalar;
  result.scalar = std::shared_ptr<::cudf::scalar>(scalar.release());
  return result;
}

Column scalar_row_errors(Env& env, ::cudf::size_type rows, ::cudf::data_type type,
                         std::function<Column()> const& compute) {
  if (env.row_errors == nullptr) return compute();
  try {
    return compute();
  } catch (StatusError const& error) {
    if (!status_is_row_error(error.status())) throw;
  }
  mark_every_row(env, rows);
  return scalar_column(::cudf::make_default_constructed_scalar(type, env.stream, env.mr));
}

// A copy whose data begins at offset 0 (kernels below take raw pointers).
::cudf::column_view zero_offset(Env& env, ::cudf::column_view view,
                              std::shared_ptr<::cudf::column>& keep) {
  if (view.offset() == 0) return view;
  keep = std::make_shared<::cudf::column>(view, env.stream, env.mr);
  return keep->view();
}

std::unique_ptr<::cudf::column> all_null_column(Env& env, ::cudf::data_type type,
                                              ::cudf::size_type rows) {
  if (::cudf::is_fixed_width(type)) {
    auto column = ::cudf::make_fixed_width_column(type, rows, ::cudf::mask_state::ALL_NULL,
                                                env.stream, env.mr);
    require_cuda(cudaMemsetAsync(column->mutable_view().head(), 0,
                                 static_cast<std::size_t>(rows) * ::cudf::size_of(type),
                                 env.stream.get()),
                 "zero all-NULL payload");
    return column;
  }
  if (type.id() == ::cudf::type_id::STRING) return null_text_column(rows, env.stream, env.mr);
  auto const null = ::cudf::make_default_constructed_scalar(type, env.stream, env.mr);
  return ::cudf::make_column_from_scalar(*null, rows, env.stream, env.mr);
}

// --- literals ------------------------------------------------------------

std::unique_ptr<::cudf::scalar> value_scalar(Env& env, bool valid,
                                        std::uint64_t bits, cugeo_geometry_cudf_bytes text,
                                        ValueType const& type) {
  auto const signed_bits = static_cast<std::int64_t>(bits);
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN:
      return std::make_unique<::cudf::numeric_scalar<bool>>(bits != 0, valid,
                                                          env.stream, env.mr);
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
      return std::make_unique<::cudf::numeric_scalar<std::int32_t>>(
          static_cast<std::int32_t>(signed_bits), valid, env.stream, env.mr);
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
      return std::make_unique<::cudf::numeric_scalar<std::int64_t>>(
          signed_bits, valid, env.stream, env.mr);
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64:
      return std::make_unique<::cudf::numeric_scalar<double>>(
          std::bit_cast<double>(bits), valid, env.stream, env.mr);
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT: {
      std::string value;
      if (valid && text.size != 0) {
        value.assign(reinterpret_cast<char const*>(text.data),
                     static_cast<std::size_t>(text.size));
      }
      return std::make_unique<::cudf::string_scalar>(value, valid, env.stream,
                                                   env.mr);
    }
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      if (type.precision > 18) {  // the signed 64-bit coefficient, sign-extended
        return std::make_unique<::cudf::fixed_point_scalar<numeric::decimal128>>(
            __int128_t{signed_bits}, numeric::scale_type{-type.scale}, valid, env.stream, env.mr);
      }
      return std::make_unique<::cudf::fixed_point_scalar<numeric::decimal64>>(
          signed_bits, numeric::scale_type{-type.scale}, valid, env.stream,
          env.mr);
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      if (type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) {
        return std::make_unique<::cudf::timestamp_scalar<::cudf::timestamp_ms>>(
            ::cudf::duration_ms{signed_bits}, valid, env.stream, env.mr);
      }
      return std::make_unique<::cudf::timestamp_scalar<::cudf::timestamp_us>>(
          ::cudf::duration_us{signed_bits}, valid, env.stream, env.mr);
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE:
      return std::make_unique<::cudf::timestamp_scalar<::cudf::timestamp_D>>(
          ::cudf::duration_D{static_cast<std::int32_t>(signed_bits)}, valid, env.stream, env.mr);
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      if (type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND) {
        return std::make_unique<::cudf::duration_scalar<::cudf::duration_ms>>(
            signed_bits, valid, env.stream, env.mr);
      }
      return std::make_unique<::cudf::duration_scalar<::cudf::duration_us>>(
          signed_bits, valid, env.stream, env.mr);
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:  // only NULL (stage_plan_expressions.cpp)
      return std::make_unique<::cudf::string_scalar>(std::string{}, false, env.stream, env.mr);
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "literal physical type");
  }
}

// A literal's scalar, built once per execution (each build synchronizes).
Column literal_column(Env& env, std::size_t index) {
  auto& cached = env.literal_scalars[index];
  if (cached == nullptr) {
    auto const& expression = env.plan.expressions()[index];
    auto const& op = env.plan.operation(expression.op_index);
    cached = value_scalar(env, op.value_valid != 0, op.value_bits,
                          op.semantic_name, expression.type);
    env.scalar_validity[cached.get()] = op.value_valid != 0;
  }
  Column result;
  result.kind = Column::Kind::kScalar;
  result.scalar = cached;
  return result;
}

Column parameter_column(Env& env, Expr const& expression) {
  if (env.parameters == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "execution parameter inventory");
  }
  auto const ordinal = env.schema.operations()[expression.op_index].parameter_index;
  auto& cached = env.parameter_scalars[ordinal];
  if (cached == nullptr) {
    auto const& parameter = env.parameters->parameters()[ordinal];
    auto const text = env.parameters->text(parameter.text);
    cached = value_scalar(env, parameter.valid, parameter.value_bits,
                          {text.data(), text.size()}, expression.type);
    env.scalar_validity[cached.get()] = parameter.valid;
  }
  Column result;
  result.kind = Column::Kind::kScalar;
  result.scalar = cached;
  return result;
}

std::optional<HostConstant> host_constant(Env& env, std::size_t expression) {
  auto const& value = env.plan.expressions()[expression];
  if (value.kind == ExprKind::kLiteral) {
    auto const& op = env.plan.operation(value.op_index);
    return HostConstant{op.value_valid != 0, op.value_bits};
  }
  if (value.kind == ExprKind::kParameter && env.parameters != nullptr) {
    auto const ordinal = env.schema.operations()[value.op_index].parameter_index;
    auto const& parameter = env.parameters->parameters()[ordinal];
    return HostConstant{parameter.valid, parameter.value_bits};
  }
  return std::nullopt;
}

Column geometry_literal(Env& env, Expr const& expression) {
  auto const& op = env.plan.operation(expression.op_index);
  if (op.value_valid == 0) {
    Column result;
    result.kind = Column::Kind::kGeometry;
    result.geometry.constant = true;
    result.geometry.null_constant = true;
    return result;
  }
  auto found = env.literals.find(expression.op_index);
  if (found == env.literals.end()) {
    ProgramGeometryLiteral const* literal{};
    for (auto const& candidate : env.schema.geometry_literals()) {
      if (candidate.operation_index == expression.op_index) literal = &candidate;
    }
    if (literal == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage geometry literal");
    }
    env.spatial_call("materialize geometry literal");
    found = env.literals
                .emplace(expression.op_index,
                         materialize_geometry_literal(env.spatial, env.schema,
                                                      *literal))
                .first;
  }
  auto const contract = parse_geometry_wkt_literal(op.semantic_name);
  Column result;
  result.kind = Column::Kind::kGeometry;
  result.geometry.handle = found->second.get();
  result.geometry.rows = 1;
  result.geometry.constant = true;
  result.geometry.constant_row = 0;
  result.geometry.family_mask = contract.has_value() ? contract->family_mask : 0;
  result.geometry.kind =
      result.geometry.family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT ? CUGEO_GEOMETRY_CUDA_POINT : CUGEO_GEOMETRY_CUDA_REGION;
  return result;
}

}

namespace cugeo::geometry::cudf::detail::stage {

using namespace values_internal;

Column semantic_field(Env& env, Frame const& frame, std::size_t ordinal) {
  auto const& column = frame.columns.at(ordinal);
  if (column.kind != Column::Kind::kDeferred) return resolved(env, column);
  auto const& deferred = column.deferred;
  bool present = frame.rows != 0 && deferred.present;
  if (frame.rows != 0 && deferred.presence != nullptr) {
    present = true;
    if (env.runtime == nullptr || !env.runtime->provider_ready(deferred.stage)) {
      auto any = ::cudf::reduce(deferred.presence->view(),
                            *::cudf::make_any_aggregation<::cudf::reduce_aggregation>(),
                            ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
      present = static_cast<::cudf::numeric_scalar<bool> const&>(*any).value(env.stream);
    }
  }
  auto const null_value = [&] {
    Column null;
    if (deferred.geometry) {
      null.kind = Column::Kind::kGeometry;
      null.geometry.constant = true;
      null.geometry.null_constant = true;
    } else {
      null.kind = Column::Kind::kScalar;
      null.scalar = env.null_scalar(physical_type(deferred.type));
    }
    return null;
  };
  if (!present) return null_value();
  if (env.runtime == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "deferred field outside its runtime");
  }
  Column value;
  try {
    value = env.runtime->provider_value(deferred.stage, deferred.ordinal);
  } catch (StatusError const& error) {
    if (!is_row_error(error) || env.row_errors == nullptr) throw;
    if (deferred.presence != nullptr) (void)mark_rows(env, deferred.presence->view());
    else mark_every_row(env, frame.rows);
    return null_value();
  }
  if (value.errors != nullptr) {
    auto const positions = constant_column(::cudf::data_type{::cudf::type_id::INT32}, 0,
                                            frame.rows, env.stream, env.mr);
    gather_column_errors(env, value, positions->view());
    if (deferred.presence != nullptr) {
      value.errors = ::cudf::copy_if_else(value.errors->view(),
          ::cudf::numeric_scalar<std::int64_t>(0, true, env.stream), deferred.presence->view(),
          env.stream, env.mr);
    }
  }
  if (deferred.presence == nullptr) return value;
  if (value.kind == Column::Kind::kGeometry) {
    if (value.geometry.null_constant) return value;
    inspect_pending_geometry(env, value.geometry);
    auto const row = ::cudf::numeric_scalar<std::uint64_t>(value.geometry.constant_row, true,
                                                        env.stream, env.mr);
    auto const null = ::cudf::numeric_scalar<std::uint64_t>(CUGEO_GEOMETRY_CUDA_GATHER_NULL_ROW, true,
                                                         env.stream, env.mr);
    auto rows = ::cudf::copy_if_else(row, null, deferred.presence->view(), env.stream, env.mr);
    auto const identity = derived_identity(env, value.geometry);
    auto carried = std::make_shared<CarriedGeometry>();
    carried->geometry = gather_geometry_rows(env, value.geometry.handle, rows->view(), identity);
    carried->identity = identity;
    carried->ids = dense_row_ids(env, env.positional_ids, frame.rows);
    env.positional_ids += static_cast<std::uint64_t>(frame.rows);
    value.geometry.handle = carried->geometry.get();
    value.geometry.carried = std::move(carried);
    value.geometry.derived.reset();
    value.geometry.pending = nullptr;
    value.geometry.rows = frame.rows;
    value.geometry.constant = false;
    value.geometry.positional = true;
    value.geometry.prepared.reset();
    return value;
  }
  ColumnPtr hold;
  auto const actual = as_column(env, value, frame.rows, hold);
  auto result = value_column(::cudf::copy_if_else(actual, *env.null_scalar(actual.type()),
                                               deferred.presence->view(), env.stream, env.mr));
  result.wkb_declared_family_mask = value.wkb_declared_family_mask;
  result.wkb_source_row = value.wkb_source_row;
  result.errors = std::move(value.errors);
  result.error_list = std::move(value.error_list);
  return result;
}

void resolve_fields(Env& env, Frame& frame) {
  for (std::size_t i = 0; i < frame.columns.size(); ++i) {
    if (frame.columns[i].kind == Column::Kind::kDeferred) {
      frame.columns[i] = semantic_field(env, frame, i);
    }
  }
  keep_positional(frame);
}

std::unique_ptr<::cudf::column> point_axis(Env& env, GeometryColumn const& points,
                                         Frame const& relation, bool x) {
  Column argument;
  argument.kind = Column::Kind::kGeometry;
  argument.geometry = points;
  std::shared_ptr<::cudf::column> keep;
  auto const values = point_coordinate(env, argument, relation, x);
  auto const view = as_column(env, values, relation.rows, keep);
  return std::make_unique<::cudf::column>(view, env.stream, env.mr);
}

std::string family_names(std::uint32_t mask) {
  static constexpr std::pair<std::uint32_t, char const*> names[] = {
      {CUGEO_GEOMETRY_CUDF_FAMILY_POINT, "Point"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING, "LineString"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, "Polygon"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOINT, "MultiPoint"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_MULTILINESTRING, "MultiLineString"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON, "MultiPolygon"},
      {CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION, "GeometryCollection"}};
  std::string text;
  for (auto const& [bit, name] : names) {
    if ((mask & bit) == 0) continue;
    if (!text.empty()) text += '|';
    text += name;
  }
  return text.empty() ? std::string{"none"} : text;
}

std::string_view spatial_error_name(Call call, bool geography) noexcept {
  switch (call) {
    case Call::kIntersects: return "ST_Intersects";
    case Call::kContains: return "contains";
    case Call::kWithin: return "within";
    case Call::kCovers: return "covers";
    case Call::kCoveredBy: return "coveredby";
    case Call::kTouches: return "touches";
    case Call::kEquals: return "ST_Equals";
    case Call::kDWithin: return geography ? "geography_dwithin" : "LWGEOM_dwithin";
    // Geography distance keeps the SDK's own mixed-SRID diagnostic.
    case Call::kDistance: return geography ? std::string_view{} : "ST_Distance";
    case Call::kMakeLine: return "LWGEOM_makeline";
    case Call::kDistanceSphere: return "geometry_distance_spheroid";
    default: return {};
  }
}

StatusError mixed_srid_error(std::string_view function, std::uint32_t const (&families)[2],
                             std::int32_t const (&srids)[2]) {
  std::string sides[2];
  for (std::size_t sql = 0; sql < 2; ++sql) {
    sides[sql] = "(";
    if (std::has_single_bit(families[sql])) sides[sql] += family_names(families[sql]) + ", ";
    sides[sql] += std::to_string(srids[sql]) + ")";
  }
  auto const message = std::string{function} + ": Operation on mixed SRID geometries " +
                       sides[0] + " != " + sides[1];
  return StatusError(map_spatial_status(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH), std::string_view{message});
}

StatusError aggregate_mixed_srid_error(std::string_view function, std::uint32_t families,
                                       std::pair<std::int32_t, std::int32_t> srids) {
  auto message = std::string{function} + ": Operation on mixed SRID geometries ";
  if (std::has_single_bit(families)) message += family_names(families) + " ";
  message += std::to_string(srids.first) + " != " + std::to_string(srids.second);
  return StatusError(map_spatial_status(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH), std::string_view{message});
}

bool point_geometry(GeometryColumn const& geometry) noexcept {
  return (geometry.kind == CUGEO_GEOMETRY_CUDA_POINT || geometry.kind == CUGEO_GEOMETRY_CUDA_WKB) &&
         (geometry.family_mask & ~std::uint32_t{CUGEO_GEOMETRY_CUDF_FAMILY_POINT}) == 0;
}

bool region_geometry(GeometryColumn const& geometry) noexcept {
  constexpr std::uint32_t regions = CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  return geometry.kind == CUGEO_GEOMETRY_CUDA_REGION && (geometry.family_mask & ~regions) == 0;
}

bool region_family(GeometryColumn const& geometry) noexcept {
  return geometry.family_mask != 0 && region_geometry(geometry);
}

namespace {
// Region-layout storage, or WKB that cugeo-geometry-cuda materializes in the region
// layout for each operation that reads it.
bool region_storage(GeometryColumn const& geometry) noexcept {
  return geometry.kind == CUGEO_GEOMETRY_CUDA_REGION || geometry.kind == CUGEO_GEOMETRY_CUDA_WKB;
}
}

bool point_region_operand(GeometryColumn const& geometry) noexcept {
  constexpr std::uint32_t mixed =
      CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  return region_storage(geometry) && (geometry.family_mask & ~mixed) == 0;
}

bool indexable_geometry(GeometryColumn const& geometry) noexcept {
  constexpr std::uint32_t families = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING |
                                     CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  return point_geometry(geometry) ||
         (region_storage(geometry) && (geometry.family_mask & ~families) == 0);
}

bool region_pair_geometry_for(GeometryColumn const& geometry, Call call) noexcept {
  return (is_topology_predicate(call) || call == Call::kDWithin) && indexable_geometry(geometry);
}

std::uint64_t Env::available_device_bytes() {
  if (device_headroom != nullptr) return device_headroom(device_headroom_state);
  return device_free_bytes();
}

std::uint64_t Env::page_bytes() {
  auto const headroom =
      page_headroom != nullptr ? page_headroom(device_headroom_state) : available_device_bytes();
  return (relational_budget_bytes == 0 ? headroom : std::min(relational_budget_bytes, headroom)) / 4;
}

std::shared_ptr<::cudf::scalar> Env::null_scalar(::cudf::data_type type) {
  auto& cached = null_scalars[{type.id(), type.scale()}];
  if (cached == nullptr) {
    cached = std::shared_ptr<::cudf::scalar>(
        ::cudf::make_default_constructed_scalar(type, stream, mr).release());
    scalar_validity[cached.get()] = false;
  }
  return cached;
}

std::shared_ptr<::cudf::scalar> Env::valid_scalar(::cudf::data_type type, __int128_t value) {
  auto& cached = valid_scalars[{type.id(), type.scale(), value}];
  if (cached == nullptr) {
    switch (type.id()) {
      case ::cudf::type_id::BOOL8:
        cached = std::make_shared<::cudf::numeric_scalar<bool>>(value != 0, true, stream, mr);
        break;
      case ::cudf::type_id::INT32:
        cached = std::make_shared<::cudf::numeric_scalar<std::int32_t>>(
            static_cast<std::int32_t>(value), true, stream, mr);
        break;
      case ::cudf::type_id::INT64:
        cached = std::make_shared<::cudf::numeric_scalar<std::int64_t>>(
            static_cast<std::int64_t>(value), true, stream, mr);
        break;
      case ::cudf::type_id::FLOAT64:
        cached = std::make_shared<::cudf::numeric_scalar<double>>(static_cast<double>(value), true,
                                                                stream, mr);
        break;
      case ::cudf::type_id::DECIMAL128:
        cached = std::make_shared<::cudf::fixed_point_scalar<numeric::decimal128>>(
            value, numeric::scale_type{type.scale()}, true, stream, mr);
        break;
      default:
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "cached constant scalar type");
    }
    scalar_validity[cached.get()] = true;
  }
  return cached;
}

std::optional<bool> Env::known_validity(::cudf::scalar const& value) const {
  auto const found = scalar_validity.find(&value);
  if (found == scalar_validity.end()) return std::nullopt;
  return found->second;
}

void Env::spatial_call(char const* subject) {
  if (!spatial_call_fails()) return;
  switch (faults->fail_spatial_as) {
    case StageFaults::Failure::kDeviceFault: {
      std::string message = "injected spatial provider device fault: ";
      message += subject;
      throw StatusError(map_spatial_status(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR), std::string_view{message});
    }
    case StageFaults::Failure::kHostAllocation:
      throw host_allocation_failure("injected host allocation failure: %s", subject);
    case StageFaults::Failure::kCapacity:
      break;
  }
  injected_failure(subject);
}

bool Env::spatial_call_fails() noexcept {
  retained_exports->release_completed();
  std::erase_if(topology_operands, [](auto const& entry) { return entry.second.owner.expired(); });
  ++spatial_calls;
  return faults != nullptr && faults->fail_spatial_call != 0 &&
         ++faults->spatial_calls == faults->fail_spatial_call;
}

void Env::injected_failure(char const* subject) {
  std::string message = "injected spatial provider capacity failure: ";
  message += subject;
  throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, std::string_view{message});
}

bool Env::inject_pair_capacity(void* state) noexcept {
  auto* faults = static_cast<Env*>(state)->faults;
  if (faults == nullptr || faults->pair_capacity_count == 0) return false;
  auto const call = ++faults->pair_advances;
  return call >= faults->pair_capacity_first &&
         call - faults->pair_capacity_first < faults->pair_capacity_count;
}

bool geometry_valued(StagePlan const& plan, Field const& field) {
  if (spatial_logical_type(field.type.logical)) return true;
  return field.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BINARY && field.origin_read != kNone &&
         plan.read_field_decoded(field.origin_read, field.origin_ordinal);
}

::cudf::data_type physical_type(ValueType const& type) {
  switch (type.logical) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return ::cudf::data_type{::cudf::type_id::BOOL8};
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return ::cudf::data_type{::cudf::type_id::INT32};
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64: return ::cudf::data_type{::cudf::type_id::INT64};
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return ::cudf::data_type{::cudf::type_id::FLOAT64};
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return ::cudf::data_type{::cudf::type_id::TIMESTAMP_DAYS};
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
    // Raw (undecoded) WKB rides a STRING column, as the Parquet reader and
    // the bound byte-span inputs produce it.
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY: return ::cudf::data_type{::cudf::type_id::STRING};
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL:
      return type.precision <= 18
                 ? ::cudf::data_type{::cudf::type_id::DECIMAL64, -type.scale}
                 : ::cudf::data_type{::cudf::type_id::DECIMAL128, -type.scale};
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
      return ::cudf::data_type{type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
                                 ? ::cudf::type_id::TIMESTAMP_MILLISECONDS
                                 : ::cudf::type_id::TIMESTAMP_MICROSECONDS};
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
      return ::cudf::data_type{type.unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
                                 ? ::cudf::type_id::DURATION_MILLISECONDS
                                 : ::cudf::type_id::DURATION_MICROSECONDS};
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "value physical type");
  }
}

::cudf::column_view as_column(Env& env, Column const& column, ::cudf::size_type rows,
                            std::shared_ptr<::cudf::column>& keep) {
  switch (column.kind) {
    case Column::Kind::kValue:
      if (column.lazy != nullptr) {
        auto const value = resolved(env, column);
        keep = value.owned;
        return value.view;
      }
      // An evaluated (owned) column lives only as long as its Column; the
      // hold extends it to the caller's use of the view (a groupby key or
      // argument, a sort key), which may outlive the Column temporary.
      keep = column.owned;
      return column.view;
    case Column::Kind::kScalar: {
      // Invalid fixed-width broadcasts need initialized payload for later
      // bulk copies; cached validity avoids the device readback.
      std::unique_ptr<::cudf::column> broadcast;
      auto valid = env.known_validity(*column.scalar);
      if (!valid.has_value() && ::cudf::is_fixed_width(column.scalar->type())) {
        valid = column.scalar->is_valid(env.stream);
      }
      if (valid.has_value()) {
        broadcast = broadcast_scalar(*column.scalar, *valid, rows, env.stream, env.mr);
      }
      if (broadcast == nullptr) {
        broadcast = ::cudf::make_column_from_scalar(*column.scalar, rows, env.stream, env.mr);
      }
      keep = ColumnPtr(broadcast.release());
      return keep->view();
    }
    case Column::Kind::kGeometry:
      break;
    case Column::Kind::kDeferred:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "deferred field used without semantic access");
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry as a value column");
}

std::unique_ptr<::cudf::column> binary_with_scalar(Env& env, ::cudf::column_view column,
                                                 ::cudf::scalar const& value, bool scalar_left,
                                                 ::cudf::binary_operator op, ::cudf::data_type type) {
  // Bounds the broadcast's temporary storage; larger frames amortize the
  // validity read.
  constexpr ::cudf::size_type kBroadcastRows = ::cudf::size_type{1} << 22;
  if (auto const valid = env.known_validity(value);
      valid.has_value() && column.size() <= kBroadcastRows) {
    if (auto broadcast = broadcast_scalar(value, *valid, column.size(), env.stream, env.mr)) {
      return scalar_left ? ::cudf::binary_operation(broadcast->view(), column, op, type, env.stream,
                                                  env.mr)
                         : ::cudf::binary_operation(column, broadcast->view(), op, type, env.stream,
                                                  env.mr);
    }
  }
  return scalar_left ? ::cudf::binary_operation(value, column, op, type, env.stream, env.mr)
                     : ::cudf::binary_operation(column, value, op, type, env.stream, env.mr);
}

// A bound column (the distance a FILTER's ST_DWithin scan published) for an
// occurrence the planner typed non-nullable: published without its null
// mask. A NULL there means the planner's nullability proof broke.
namespace {
Column without_mask_if_non_nullable(Env& env, Column value, Expr const& expression, char const* what) {
  if (expression.type.nullable || !value.view.nullable()) return value;
  if (value.view.null_count() != 0 && !nulls_only_on_marked_rows(env, value.view)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, std::string{what} + " is NULL for a non-nullable call");
  }
  value.view = ::cudf::column_view{value.view.type(), value.view.size(), value.view.head(), nullptr, 0,
                                 value.view.offset()};
  return value;
}

Column evaluate_unmarked(Env& env, std::size_t index, Frame const& relation);

// A spatial call of value type `type` over two geometry operands, its
// mixed-SRID or negative-radius rows marked in row-error mode
// (spatial_value_errors).
Column spatial_value(Env& env, Call call, Column const& left, Column const& right,
                     Frame const& relation, ::cudf::type_id type,
                     std::function<Column(Frame const&, Column const&, Column const&)> const& value) {
  return spatial_value_errors(env, call, false, left.geometry, right.geometry, relation,
                              [&](Frame const& rows, GeometryColumn const& a, GeometryColumn const& b) {
                                auto l = left;
                                auto r = right;
                                l.geometry = a;
                                r.geometry = b;
                                return value(rows, l, r);
                              },
                              [&](::cudf::column_view valid) {
                                return strict_placeholder(env, ::cudf::data_type{type}, valid);
                              });
}

// kLength or kDistance over two geometry operands of `relation`.
Column metric_value(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  if (expression.call == Call::kLength) {
    auto const& line = env.plan.expressions()[arguments[0]];
    if (line.kind != ExprKind::kCall || line.call != Call::kMakeLine) {
      return geometry_measure(env, expression, relation);
    }
    auto const ends = env.plan.call_arguments(line);
    auto const a = evaluate(env, ends[0], relation);
    auto const b = evaluate(env, ends[1], relation);
    if (a.kind != Column::Kind::kGeometry || b.kind != Column::Kind::kGeometry) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_MakeLine operand is not a geometry");
    }
    return point_pair_length(env, a.geometry, b.geometry, relation);
  }
  if (expression.dwithin_filter != kNone && relation.distance != nullptr &&
      relation.distance_source == expression.dwithin_filter &&
      relation.distance->size() == relation.rows) {
    // The FILTER's ST_DWithin scan measured these rows (StagePlan bound it).
    if (relation.rows != 0) ++env.point_metric.reused;
    Column value;
    value.owned = relation.distance;
    value.view = relation.distance->view();
    return without_mask_if_non_nullable(env, std::move(value), expression,
                                        "published ST_DWithin distance");
  }
  if (expression.knn_join != kNone) {
    // The KNN join's exact distance of each pair (StagePlan bound it).
    if (relation.distance == nullptr || relation.distance_source != expression.knn_join ||
        relation.distance->size() != relation.rows) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN pair distance column");
    }
    Column value;
    value.owned = relation.distance;
    value.view = relation.distance->view();
    return value;
  }
  auto const left = evaluate(env, arguments[0], relation);
  auto const right = evaluate(env, arguments[1], relation);
  return spatial_value(env, Call::kDistance, left, right, relation, ::cudf::type_id::FLOAT64,
                       [&](Frame const& rows, Column const& l, Column const& r) {
                         return spatial_distance(env, l, r, rows);
                       });
}

// The value of the point-pair metric call in `slot` over `relation`:
// measured once per input frame of the PROJECT being evaluated. A value
// measured in row-error mode is not kept, since another call's evaluation
// would not mark its rows again.
Column shared_point_pair_metric(Env& env, std::size_t slot, Frame const& relation,
                                std::function<Column()> const& measure) {
  auto* const share = env.point_pair_metric_share;
  if (share == nullptr || share->frame != &relation) return measure();
  auto& shared = share->values.at(slot);
  if (shared.has_value()) return *shared;
  auto value = measure();
  if (env.row_errors == nullptr && value.errors == nullptr) shared = value;
  return value;
}

}

Column evaluate(Env& env, std::size_t index, Frame const& relation) {
  // In row-error mode a call that raised on a row yields NULL there, so no
  // later call reads its value; a Float64 program raises inside its root.
  if (env.row_errors == nullptr) return evaluate_unmarked(env, index, relation);
  auto const facts = field_facts(env, relation);
  if (!(call_raises(env.plan, index, facts) ||
        (float8_program_root(env.plan, index, facts) &&
         can_raise(env.plan, index, facts)))) {
    return evaluate_unmarked(env, index, relation);
  }
  return null_row_errors(env, evaluate_unmarked(env, index, relation), relation.rows);
}

namespace {

// Field `ordinal` of `relation`, with any rows a decode rejected in it.
Column field_column(Env& env, std::size_t ordinal, Frame const& relation) {
  auto const column = semantic_field(env, relation, ordinal);
  if (column.kind == Column::Kind::kGeometry && column.geometry.unavailable) {
    not_executable(
        "a geometry column is used where it is unavailable (a column its Read does not "
        "read, or streamed rows not kept past a stage breaker)");
  }
  return resolved(env, column);
}

}

Column project_value(Env& env, std::size_t item, Frame const& relation) {
  auto const& expression = env.plan.expressions()[item];
  if (expression.kind != ExprKind::kField) return evaluate(env, item, relation);
  return field_column(env, expression.field_ordinal, relation);
}

namespace {

Column evaluate_unmarked(Env& env, std::size_t index, Frame const& relation) {
  auto const& expression = env.plan.expressions()[index];
  switch (expression.kind) {
    case ExprKind::kField:
      return consume_rejected_rows(env, relation,
                 consume_column_errors(env, field_column(env, expression.field_ordinal, relation)));
    case ExprKind::kLiteral:
      if (spatial_logical_type(expression.type.logical)) {
        return geometry_literal(env, expression);
      }
      return literal_column(env, index);
    case ExprKind::kParameter:
      return parameter_column(env, expression);
    case ExprKind::kCall:
      break;
  }
  auto const facts = field_facts(env, relation);
  if (guarded(env.plan, index, facts)) return evaluate_guarded(env, index, relation);
  if (float8_program_root(env.plan, index, facts)) {
    return evaluate_float8_program(env, index, relation);
  }
  auto const arguments = env.plan.call_arguments(expression);
  switch (expression.call) {
    case Call::kAnd:
    case Call::kOr:
    case Call::kNot:
      return logical(env, expression, relation);
    case Call::kIsNull:
      return is_null(env, expression, relation);
    case Call::kIsEmpty:
      return is_empty(env, expression, relation);
    case Call::kEqual:
    case Call::kNotDistinct:
    case Call::kLessThan:
    case Call::kLessEqual:
    case Call::kInList:
      return comparison(env, expression, relation);
    case Call::kGreatest:
    case Call::kLeast:
      return min_max(env, expression, relation);
    case Call::kDateTrunc:
      return date_trunc(env, expression, relation);
    case Call::kSubtractTimestamp:
      return subtract_timestamp(env, expression, relation);
    case Call::kToTimestamp:
    case Call::kAddDays:
    case Call::kSubtractDays:
    case Call::kSubtractDate:
      return calendar(env, expression, relation);
    case Call::kToInt64: {
      auto const value = evaluate(env, arguments[0], relation);
      std::shared_ptr<::cudf::column> keep;
      return value_column(::cudf::cast(as_column(env, value, relation.rows, keep),
                                     ::cudf::data_type{::cudf::type_id::INT64}, env.stream,
                                     env.mr));
    }
    case Call::kToFloat64:
      return to_float64(env, expression, relation);
    case Call::kExactAdd:
    case Call::kExactSubtract:
    case Call::kMultiply:
    case Call::kExactDivide:
    case Call::kModulo:
      return exact_arithmetic(env, expression, relation);
    case Call::kToNumeric:
      return to_numeric(env, expression, relation);
    case Call::kToText:
      return to_text(env, expression, relation);
    case Call::kTextConcat:
      return text_concat(env, expression, relation);
    case Call::kReplace:
      return replace_text(env, expression, relation);
    case Call::kToDecimal:
      return to_decimal(env, expression, relation);
    case Call::kGeomFromWkb: {
      auto value = evaluate(env, arguments[0], relation);
      if (value.kind != Column::Kind::kGeometry) {
        return decode_wkb(env, value, relation, expression);
      }
      return value;
    }
    case Call::kX:
    case Call::kY:
      return point_coordinate(env, evaluate(env, arguments[0], relation), relation,
                              expression.call == Call::kX);
    case Call::kLength:
    case Call::kDistance:
      if (expression.call == Call::kDistance &&
          env.plan.expressions()[arguments[0]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
        return geography_metric(env, index, relation);
      }
      if (expression.point_pair_metric != kNone) {
        return shared_point_pair_metric(env, expression.point_pair_metric, relation,
                                        [&] { return metric_value(env, expression, relation); });
      }
      return metric_value(env, expression, relation);
    case Call::kDistanceSphere: {
      auto const left = evaluate(env, arguments[0], relation);
      auto const right = evaluate(env, arguments[1], relation);
      if (left.kind != Column::Kind::kGeometry || right.kind != Column::Kind::kGeometry) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ST_DistanceSphere operand is not a geometry");
      }
      if (arguments.size() == 2) {
        return point_pair_sphere_distance(env, left.geometry, right.geometry, nullptr, relation);
      }
      auto const radius = evaluate(env, arguments[2], relation);
      return point_pair_sphere_distance(env, left.geometry, right.geometry, &radius, relation);
    }
    case Call::kIntersects:
    case Call::kContains:
    case Call::kWithin:
    case Call::kCovers:
    case Call::kCoveredBy:
    case Call::kTouches: {
      auto const left = evaluate(env, arguments[0], relation);
      auto const right = evaluate(env, arguments[1], relation);
      return spatial_value(env, expression.call, left, right, relation, ::cudf::type_id::BOOL8, [&](Frame const& rows, Column const& l, Column const& r) {
        return spatial_predicate(env, expression.call, l, r, std::nullopt, rows);
      });
    }
    case Call::kEquals: {
      auto const left = evaluate(env, arguments[0], relation);
      auto const right = evaluate(env, arguments[1], relation);
      return spatial_value(env, Call::kEquals, left, right, relation, ::cudf::type_id::BOOL8,
                           [&](Frame const& rows, Column const& l, Column const& r) {
                             return spatial_equals(env, l, r, rows);
                           });
    }
    case Call::kDWithin: {
      if (env.plan.expressions()[arguments[0]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY) {
        return geography_metric(env, index, relation);
      }
      if (env.plan.expressions()[arguments[2]].kind != ExprKind::kLiteral) {
        auto const radii = evaluate(env, arguments[2], relation);
        auto const left = evaluate(env, arguments[0], relation);
        auto const right = evaluate(env, arguments[1], relation);
        std::shared_ptr<::cudf::column> keep;
        return dwithin_radius_column(env, left, right,
                                     as_column(env, radii, relation.rows, keep), relation);
      }
      auto const radius = literal_radius(env, arguments[2]);
      if (!radius.has_value()) {
        return value_column(all_null_column(
            env, ::cudf::data_type{::cudf::type_id::BOOL8}, relation.rows));
      }
      auto const left = evaluate(env, arguments[0], relation);
      auto const right = evaluate(env, arguments[1], relation);
      auto* const capture =
          env.distance_capture.conjunct == index ? &env.distance_capture : nullptr;
      return spatial_value(env, Call::kDWithin, left, right, relation, ::cudf::type_id::BOOL8, [&](Frame const& rows, Column const& l, Column const& r) {
        return spatial_predicate(env, Call::kDWithin, l, r, radius, rows, capture);
      });
    }
    case Call::kArea:
      if (expression.overlap_area) return overlap_area(env, expression, relation);
      // ST_Area(ST_ConvexHull(field)) of a collected field: an AGGREGATE
      // under HULL_MEMBERS whose reads are all hull areas publishes each
      // group's kept Point members as a list, measured here for the rows that
      // reach this stage. Any other area measures each row's geometry.
      {
        auto const& convex = env.plan.expressions()[arguments[0]];
        if (convex.kind == ExprKind::kCall && convex.call == Call::kConvexHull) {
          auto const operand = env.plan.call_arguments(convex)[0];
          if (env.plan.expressions()[operand].kind == ExprKind::kField) {
            auto const stage = env.plan.relations()[expression.relation].stage;
            auto field = evaluate(env, operand, relation);
            if (field.kind == Column::Kind::kValue) field = resolved(env, field);
            if (field.kind == Column::Kind::kValue && field.view.type().id() == ::cudf::type_id::LIST) {
              return value_column(hull_member_list_areas(env, stage, field.view));
            }
          }
        }
      }
      return geometry_measure(env, expression, relation);
    case Call::kPerimeter:
    case Call::kNPoints:
    case Call::kGeometryType:
    case Call::kStGeometryType:
    case Call::kXMin:
    case Call::kYMin:
    case Call::kXMax:
    case Call::kYMax:
    case Call::kSrid:
      return geometry_measure(env, expression, relation);
    case Call::kAsBinary:
    case Call::kAsEwkb:
      return geometry_wkb(env, expression, relation);
    case Call::kUnaryUnion:
    case Call::kCollectionExtract:
    case Call::kCentroid:
    case Call::kBoundary:
    case Call::kEnvelope:
    case Call::kConvexHull:
    case Call::kBuffer:
      return derived_geometry(env, expression, relation);
    case Call::kMakePoint:
    case Call::kMakeEnvelope:
      return constructed_geometry(env, expression, relation);
    case Call::kAsText:
    case Call::kAsEwkt:
      return geometry_text(env, expression, relation);
    case Call::kExtract:
    case Call::kDatePart:
      return extract(env, expression, relation);
    case Call::kIntersection:
    case Call::kDifference:
    case Call::kUnion:
    case Call::kSymDifference:
      return geometry_pair(env, expression, relation);
    case Call::kSetSrid:
      return set_srid_geometry(env, expression, relation);
    case Call::kToGeography:
      return to_geography(env, expression, relation);
    case Call::kMakeValid:
      return repaired_geometry(env, expression, relation);
    case Call::kTransform:
      return transform_geometry(env, expression, relation);
    case Call::kMakeLine:
      return geometry_pair(env, expression, relation);
    case Call::kAdd:
    case Call::kSubtract:
    case Call::kDivide:
    case Call::kCheckedDivide:
    case Call::kFloor:
    case Call::kNullIf:
    case Call::kCaseWhen:
      break;  // always a Float64 program root
    case Call::kCoalesce:
      break;  // always guarded
  }
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage call");
}

}

}
