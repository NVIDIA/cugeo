// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "cuda_failure.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_geometry_output.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_values.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "spatial_status.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <array>
#include <cugeo/geometry/cudf_interop/interop/construct.hpp>
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <bit>
#include <cmath>
#include <optional>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage::values_internal {
namespace {

std::uint32_t measure_of(Call call) {
  switch (call) {
    case Call::kArea: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA;
    case Call::kLength: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_LENGTH;
    case Call::kPerimeter: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_PERIMETER;
    case Call::kNPoints: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS;
    case Call::kXMin: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMIN;
    case Call::kYMin: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMIN;
    case Call::kXMax: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_XMAX;
    case Call::kYMax: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_YMAX;
    case Call::kGeometryType:
    case Call::kStGeometryType: return CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "geometry measure call");
  }
}

::cudf::type_id measure_storage(std::uint32_t measure) {
  switch (measure) {
    case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_NPOINTS: return ::cudf::type_id::INT32;
    case CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE: return ::cudf::type_id::UINT8;
    default: return ::cudf::type_id::FLOAT64;
  }
}

// Writes `measure` of every row of `geometry`'s handle into `values` and
// `valid` (cugeo_geometry_cuda_geometry_measure_device); a row `relation` does not read
// (selected_rows) is invalid.
void measure_into(Env& env, Frame const& relation, GeometryColumn const& geometry,
                  std::uint32_t measure, void* values, std::uint64_t values_bytes,
                  std::uint8_t* valid) {
  auto const rows = geometry.rows;
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_measure_desc>();
  request.measure = measure;
  request.values = rows == 0 ? nullptr : values;
  request.values_bytes = values_bytes;
  request.valid = valid;
  request.valid_bytes = rows;
  auto const selected = selected_rows(env, relation, geometry);
  if (selected != nullptr) {
    request.selected = selected->view().head<std::uint8_t>();
    request.selected_bytes = static_cast<std::uint64_t>(selected->size());
  }
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("measure geometry rows");
  auto const status =
      cugeo_geometry_cuda_geometry_measure_device(env.spatial, geometry.handle, &request, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "measure geometry rows");
}

// The chars and offsets of the 32 type codes' (family | dimension << 3)
// GeometryType (or, with `st`, ST_GeometryType) names.
struct TypeNameTable {
  std::string chars;
  std::vector<std::int32_t> offsets{0};
};

TypeNameTable make_type_name_table(bool st) {
  static constexpr std::array<char const *, 8> kUpper{
      "",           "POINT",           "LINESTRING",   "POLYGON",
      "MULTIPOINT", "MULTILINESTRING", "MULTIPOLYGON", "GEOMETRYCOLLECTION"};
  static constexpr std::array<char const *, 8> kCamel{"",
                                                      "ST_Point",
                                                      "ST_LineString",
                                                      "ST_Polygon",
                                                      "ST_MultiPoint",
                                                      "ST_MultiLineString",
                                                      "ST_MultiPolygon",
                                                      "ST_GeometryCollection"};
  TypeNameTable table;
  for (std::uint32_t code = 0; code < 32; ++code) {
    auto const family = code & 7u;
    auto const dimension = code >> 3;
    if (family >= 1 && family <= 7) {
      table.chars += st ? kCamel[family] : kUpper[family];
      // GeometryType marks an M-only geometry ("POLYGONM").
      if (!st && dimension == CUGEO_GEOMETRY_CUDA_XYM) table.chars += 'M';
    }
    table.offsets.push_back(static_cast<std::int32_t>(table.chars.size()));
  }
  return table;
}

// Static const, so the host sources of the uploads in type_names are alive
// whenever the stream reads them.
TypeNameTable const& type_name_table(bool st) {
  static TypeNameTable const upper = make_type_name_table(false);
  static TypeNameTable const camel = make_type_name_table(true);
  return st ? camel : upper;
}

// The 32 type codes as GeometryType (or ST_GeometryType) names, gathered by
// code; NULL rows stay NULL.
std::unique_ptr<::cudf::column> type_names(Env& env, ::cudf::column_view codes, bool st) {
  auto const& table = type_name_table(st);
  rmm::device_buffer device_chars{table.chars.data(), table.chars.size(), env.stream, env.mr};
  auto device_offsets = ::cudf::make_fixed_width_column(
      ::cudf::data_type{::cudf::type_id::INT32}, static_cast<::cudf::size_type>(table.offsets.size()),
      ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  require_cuda(cudaMemcpyAsync(device_offsets->mutable_view().head<void>(), table.offsets.data(),
                               table.offsets.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, env.stream.get()),
               "upload geometry type names");
  auto const names = ::cudf::make_strings_column(32, std::move(device_offsets),
                                               std::move(device_chars), 0, {});
  auto map = ::cudf::cast(codes, ::cudf::data_type{::cudf::type_id::INT32}, env.stream, env.mr);
  // A NULL row's code is 0 (the empty name); its mask is applied below.
  ::cudf::column_view const indices{map->type(), map->size(), map->view().head<std::int32_t>(),
                                  nullptr, 0};
  auto gathered = cudf_compat::gather(::cudf::table_view{{names->view()}}, indices,
                                     ::cudf::out_of_bounds_policy::DONT_CHECK,
                                     ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                     env.mr, env.mr);
  auto result = std::move(gathered->release().front());
  if (codes.nullable()) {
    result->set_null_mask(::cudf::copy_bitmask(codes, env.stream, env.mr), codes.null_count());
  }
  return result;
}

GeometryColumn const& geometry_operand(Column const& value, char const* subject) {
  if (value.kind != Column::Kind::kGeometry) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
  }
  if (value.geometry.unavailable) {
    not_executable(
        "a geometry function's operand is unavailable (streamed rows not kept past a stage "
        "breaker)");
  }
  return value.geometry;
}

// ST_SRID of `geometry` at each row of `relation`: its SRID where the row is
// present, NULL where it is SQL NULL.
Column srid_values(Env& env, Frame const& relation, GeometryColumn const& geometry) {
  return geometry_srids(env,relation,geometry);
}

bool big_endian_order(cugeo_geometry_cudf_bytes const& order) {
  if (order.size < 3) return false;
  std::string_view const head{reinterpret_cast<char const*>(order.data), 3};
  return head == "xdr" || head == "XDR";
}

// A constant geometry's value at its row, as a scalar column.
Column constant_value(Env& env, std::unique_ptr<::cudf::column> per_row, std::uint64_t row) {
  return scalar_column(::cudf::get_element(per_row->view(), static_cast<::cudf::size_type>(row),
                                         env.stream, env.mr));
}

void exclude_body_errors(Env& env, Frame const& relation, GeometryColumn const& geometry,
                         bool skip_empty, std::unique_ptr<::cudf::column>& selected) {
  auto errors = skip_empty ? nonempty_rows(env, geometry) : present_rows(env, geometry);
  auto safe = ::cudf::unary_operation(errors->view(), ::cudf::unary_operator::NOT, env.stream,
                                     env.mr);
  mark_geometry_rows(env, relation, geometry, std::move(errors));
  if (selected != nullptr) {
    safe = ::cudf::binary_operation(safe->view(), selected->view(),
                                  ::cudf::binary_operator::LOGICAL_AND,
                                  ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
  }
  selected = std::move(safe);
}

// The constant buffer distance: nullopt for SQL NULL.
std::optional<double> constant_distance(Env& env, std::size_t expression,
                                        Frame const& relation) {
  auto const value = evaluate(env, expression, relation);
  if (value.kind == Column::Kind::kScalar) {
    auto const& scalar = static_cast<::cudf::numeric_scalar<double> const&>(*value.scalar);
    if (!scalar.is_valid(env.stream)) return std::nullopt;
    return scalar.value(env.stream);
  }
  std::shared_ptr<::cudf::column> keep;
  auto const view = as_column(env, value, relation.rows, keep);
  if (view.size() == 0) return 0.0;  // no row reads it
  auto const first = ::cudf::get_element(view, 0, env.stream, env.mr);
  auto const& scalar = static_cast<::cudf::numeric_scalar<double> const&>(*first);
  if (!scalar.is_valid(env.stream)) return std::nullopt;
  return scalar.value(env.stream);
}

std::optional<std::uint32_t> constant_digits(Env& env, std::size_t expression,
                                             Frame const& relation) {
  auto const value = evaluate(env, expression, relation);
  std::unique_ptr<::cudf::scalar> first;
  ::cudf::scalar const* scalar = value.kind == Column::Kind::kScalar ? value.scalar.get() : nullptr;
  if (scalar == nullptr) {
    std::shared_ptr<::cudf::column> keep;
    auto const view = as_column(env, value, relation.rows, keep);
    if (view.size() == 0) return 0u;  // no row reads it
    first = ::cudf::get_element(view, 0, env.stream, env.mr);
    scalar = first.get();
  }
  auto const& digits = static_cast<::cudf::numeric_scalar<std::int32_t> const&>(*scalar);
  if (!digits.is_valid(env.stream)) return std::nullopt;
  return static_cast<std::uint32_t>(std::max(digits.value(env.stream), 0));
}

}

// One value per row of `geometry`'s handle, NULL where cugeo-geometry-cuda reports
// no value or `relation` reads no row (selected_rows).
std::unique_ptr<::cudf::column> measure_rows(Env& env, Frame const& relation,
                                           GeometryColumn const& geometry, std::uint32_t measure) {
  inspect_pending_geometry(env, geometry);
  auto const rows = geometry.rows;
  auto const count = static_cast<::cudf::size_type>(rows);
  auto values = ::cudf::make_fixed_width_column(::cudf::data_type{measure_storage(measure)}, count,
                                              ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
  rmm::device_buffer valid{rows, env.stream, env.mr};
  measure_into(env, relation, geometry, measure,
               rows == 0 ? nullptr : values->mutable_view().head<void>(),
               rows * ::cudf::size_of(values->type()), static_cast<std::uint8_t*>(valid.data()));
  ::cudf::column_view const flags{::cudf::data_type{::cudf::type_id::BOOL8}, count, valid.data(),
                                nullptr, 0};
  return bool_column_with_validity(env, std::move(values), flags);
}

Column constructed_geometry(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  std::vector<Column> values;
  for (auto argument : arguments) values.push_back(evaluate(env, argument, relation));
  std::vector<std::shared_ptr<::cudf::column>> keep(values.size());
  std::vector<::cudf::column_view> ordinates;
  for (std::size_t i = 0; i < values.size(); ++i) {
    ordinates.push_back(as_column(env, values[i],
        values[i].kind == Column::Kind::kScalar ? 1 : relation.rows, keep[i]));
  }
  auto const identity = cugeo::geometry::cudf_interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0);
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* raw{};
  env.spatial_call("construct geometry rows");
  auto const status = cugeo::geometry::cudf_interop::construct_geometry(env.spatial, env.cuda_context,
      env.device_ordinal,
      expression.call == Call::kMakePoint ? CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_POINT
                                          : CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE,
      relation.rows, ordinates, identity,
      env.stream, &raw, &diagnostic);
  CarriedGeometry::Owned owned{raw};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "construct geometry rows");
  auto const info = inspected_geometry(env, owned.get(), "inspect constructor rows");
  return publish_positional_geometry(env, std::move(owned), info, identity, relation.rows);
}

Column geometry_text(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto const value = evaluate(env, arguments[0], relation);
  auto const& geometry = geometry_operand(value, "ST_AsText / ST_AsEWKT operand");
  auto const string = ::cudf::data_type{::cudf::type_id::STRING};
  auto const null_text = [&] {
    return scalar_column(::cudf::make_default_constructed_scalar(string, env.stream, env.mr));
  };
  std::uint32_t digits = 15;
  if (arguments.size() == 2) {
    auto const constant = constant_digits(env, arguments[1], relation);
    if (!constant.has_value()) return null_text();
    digits = *constant;
  }
  auto const extended = expression.call == Call::kAsEwkt;
  if (geometry.constant && geometry.null_constant) return null_text();
  if (geometry.constant) {
    inspect_pending_geometry(env, geometry);
    auto const row = stage::geometry_text_row(env, geometry.handle, geometry.constant_row,
                                              extended, digits);
    return scalar_column(::cudf::get_element(row->view(), 0, env.stream, env.mr));
  }
  return value_column(stage::geometry_text(env, relation, geometry, extended, digits, env.mr));
}

Column geometry_measure(Env& env, Expr const& expression, Frame const& relation) {
  auto const operand = env.plan.call_arguments(expression)[0];
  if (expression.call == Call::kSrid) {
    auto const value = evaluate(env, operand, relation);
    auto const& geometry = geometry_operand(value, "ST_SRID operand");
    ::cudf::data_type const type{::cudf::type_id::INT32};
    if (geometry.constant && geometry.null_constant) {
      return scalar_column(::cudf::make_default_constructed_scalar(type, env.stream, env.mr));
    }
    if (!geometry.constant && relation.rows == 0) {
      return value_column(::cudf::make_empty_column(type));
    }
    return srid_values(env, relation, geometry);
  }
  auto const measure = measure_of(expression.call);
  // The area of an overlay's polygonal part is the area of the overlay result,
  // lines and points included: such rows are measured in the region layout.
  std::unique_ptr<::cudf::column> contacts;
  auto const& argument = env.plan.expressions()[operand];
  auto const value = measure == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_AREA && overlay_call(argument)
                         ? geometry_pair(env, argument, relation, &contacts)
                         : evaluate(env, operand, relation);
  auto const& geometry = geometry_operand(value, "geometry measure operand");
  auto const text = measure == CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_TYPE;
  auto const type = text ? ::cudf::data_type{::cudf::type_id::STRING}
                         : ::cudf::data_type{measure_storage(measure)};
  if (geometry.constant && geometry.null_constant) {
    return scalar_column(::cudf::make_default_constructed_scalar(type, env.stream, env.mr));
  }
  if (!geometry.constant && relation.rows == 0) {
    return value_column(::cudf::make_empty_column(type));
  }
  auto per_row = measure_rows(env, relation, geometry, measure);
  if (text) per_row = type_names(env, per_row->view(), expression.call == Call::kStGeometryType);
  if (geometry.constant) return constant_value(env, std::move(per_row), geometry.constant_row);
  return align_to_relation(env, relation, geometry, std::move(per_row));
}

std::unique_ptr<::cudf::column> identical_rows(Env& env, GeometryColumn const& left,
                                             GeometryColumn const& right, Frame const& relation) {
  auto const boolean = ::cudf::data_type{::cudf::type_id::BOOL8};
  auto const ewkb = [&](GeometryColumn const& geometry) {
    return geometry_wkb_rows(env, relation, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB, env.mr);
  };
  auto const identical = ::cudf::binary_operation(ewkb(left)->view(), ewkb(right)->view(),
                                          ::cudf::binary_operator::EQUAL, boolean, env.stream,
                                          env.mr);
  // One BOX pass: an axis holding a NaN has a NaN minimum; a row with no
  // box (NULL, EMPTY or unread) holds 0.
  auto const& operand = left.constant ? right : left;
  inspect_pending_geometry(env, operand);
  auto const rows = operand.rows;
  auto const count = static_cast<::cudf::size_type>(rows);
  rmm::device_buffer planes{rows * 4 * sizeof(double), env.stream, env.mr};
  rmm::device_buffer valid{rows, env.stream, env.mr};
  measure_into(env, relation, operand, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX, planes.data(), planes.size(),
               static_cast<std::uint8_t*>(valid.data()));
  auto const minimum = [&](std::size_t k) {
    return ::cudf::is_nan(::cudf::column_view{::cudf::data_type{::cudf::type_id::FLOAT64}, count,
                                          static_cast<double const*>(planes.data()) + k * rows,
                                          nullptr, 0},
                        env.stream, env.mr);
  };
  auto const nan = ::cudf::binary_operation(minimum(0)->view(), minimum(1)->view(),
                                          ::cudf::binary_operator::LOGICAL_OR, boolean, env.stream,
                                          env.mr);
  auto finite = ::cudf::unary_operation(nan->view(), ::cudf::unary_operator::NOT, env.stream, env.mr);
  auto const aligned = align_to_relation(env, relation, operand, std::move(finite));
  return ::cudf::binary_operation(identical->view(), aligned.view,
                                ::cudf::binary_operator::LOGICAL_AND, boolean, env.stream, env.mr);
}

Column geometry_wkb(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto value = evaluate(env, arguments[0], relation);
  auto const& geometry = geometry_operand(value, "WKB output operand");
  if (geometry.constant && geometry.null_constant) {
    return scalar_column(::cudf::make_default_constructed_scalar(
        ::cudf::data_type{::cudf::type_id::STRING}, env.stream, env.mr));
  }
  std::uint32_t flags = 0;
  if (expression.call == Call::kAsEwkb) flags |= CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_EWKB;
  if (arguments.size() == 2) {
    auto const& order =
        env.plan.operation(env.plan.expressions()[arguments[1]].op_index).semantic_name;
    if (big_endian_order(order)) flags |= CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_BIG_ENDIAN;
  }
  return value_column(geometry_wkb_rows(env, relation, geometry, flags, env.mr));
}

void mark_geometry_rows(Env& env, Frame const& relation, GeometryColumn const& geometry,
                        std::unique_ptr<::cudf::column> per_row) {
  auto aligned = geometry.constant
                     ? constant_value(env, std::move(per_row), geometry.constant_row)
                     : align_to_relation(env, relation, geometry, std::move(per_row));
  ColumnPtr hold;
  (void)mark_rows(env, as_column(env, aligned, relation.rows, hold));
}

Column derived_geometry(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  if (expression.call == Call::kCollectionExtract &&
      env.plan.operation(env.plan.expressions()[arguments[1]].op_index).value_valid == 0) {
    Column result;
    result.kind = Column::Kind::kGeometry;
    result.geometry.constant = true;
    result.geometry.null_constant = true;
    return result;
  }
  auto value = evaluate(env, arguments[0], relation);
  auto const& geometry = geometry_operand(value, "derived geometry operand");
  if (expression.call != Call::kCollectionExtract) inspect_pending_geometry(env, geometry);
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_derive_desc>();
  switch (expression.call) {
    case Call::kCollectionExtract:
      break;
    case Call::kUnaryUnion:
      request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_UNARY_UNION;
      break;
    case Call::kCentroid:
      request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CENTROID;
      break;
    case Call::kBoundary:
      request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BOUNDARY;
      break;
    case Call::kEnvelope:
      request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_ENVELOPE;
      break;
    case Call::kConvexHull:
      request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_CONVEX_HULL;
      break;
    case Call::kBuffer: {
      request.operation = CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_BUFFER;
      auto const distance = constant_distance(env, arguments[1], relation);
      // ST_Buffer is strict: a NULL distance makes every row NULL.
      if (!distance.has_value()) {
        value.geometry.constant = true;
        value.geometry.null_constant = true;
        return value;
      }
      request.distance = *distance;
      request.quadrant_segments = 8;
      if (arguments.size() == 3) {
        auto const& option = env.plan.expressions()[arguments[2]];
        if (option.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT32) {
          request.quadrant_segments = static_cast<std::uint32_t>(
              env.plan.operation(option.op_index).value_bits);
        }
      }
      break;
    }
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "derived geometry call");
  }
  // NULL stays NULL whatever is derived from it.
  if (geometry.constant && geometry.null_constant) return value;
  // The buffer of a constant by a per-row distance (one row of a
  // zero-or-one relation) is a per-row value, as the plan says.
  auto const rows_of = [&](Column const& derived) {
    return expression.call == Call::kBuffer && !env.plan.expressions()[arguments[1]].constant
               ? positional_constant_geometry(env, derived.geometry, relation.rows)
               : derived;
  };
  // A constant is derived once per execution.
  auto const key = constant_geometry_key(
      expression, std::bit_cast<std::uint64_t>(request.distance), {&geometry});
  if (key.has_value()) {
    if (auto const* known = computed_constant(env, *key)) return rows_of(known->value);
  }
  auto selected = selected_rows(env, relation, geometry);
  auto const invalid_style = expression.call == Call::kBuffer && arguments.size() == 3 &&
      env.plan.expressions()[arguments[2]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
  if (expression.call == Call::kBuffer && relation.rows != 0 && env.row_errors != nullptr &&
      (invalid_style || !std::isfinite(request.distance))) {
    exclude_body_errors(env, relation, geometry, true, selected);
    request.distance = 0;
  } else if (invalid_style && relation.rows != 0 &&
             geometry_any_nonempty(env, geometry, selected.get())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_BUFFER_STYLE, "invalid buffer style");
  }
  if (selected != nullptr) {
    request.selected = selected->view().head<std::uint8_t>();
    request.selected_bytes = static_cast<std::uint64_t>(selected->size());
  }
  if (expression.call == Call::kConvexHull && !geometry.constant) {
    env.convex_hull_rows += static_cast<std::uint64_t>(relation.rows);
  }
  request.identity = derived_identity(env, geometry);
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  cugeo_geometry_cuda_geometry* derived{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("derive geometry rows");
  std::shared_ptr<PendingGeometry> pending;
  auto const status = [&] {
    if (expression.call == Call::kCollectionExtract) {
      pending = std::make_shared<PendingGeometry>(PendingGeometry{
          request.identity, rmm::device_buffer{sizeof(std::uint64_t), env.stream, env.mr}, false});
      auto extract = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_collection_extract_desc>();
      extract.family = 3;
      extract.count = geometry.rows;
      extract.failure = static_cast<std::uint64_t*>(pending->failure.data());
      extract.selected = request.selected;
      extract.selected_bytes = request.selected_bytes;
      extract.identity = request.identity;
      extract.cuda_context = request.cuda_context;
      extract.producer_stream = request.producer_stream;
      extract.device_ordinal = request.device_ordinal;
      return cugeo_geometry_cuda_geometry_collection_extract_device(env.spatial, geometry.handle, &extract,
                                                       &derived, nullptr, &diagnostic);
    }
    return cugeo_geometry_cuda_geometry_derive_device(env.spatial, geometry.handle, &request, &derived, nullptr,
                                        &diagnostic);
  }();
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS)
    throw_spatial_failure(status, diagnostic, "derive geometry rows");
  CarriedGeometry::Owned owned{derived};
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  if (pending != nullptr) {
    info.kind = CUGEO_GEOMETRY_CUDA_WKB;
    info.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDA_FAMILY_MULTIPOLYGON;
    info.rows = geometry.rows;
  } else info = inspected_geometry(env, derived, "inspect derived geometry");
  auto result = publish_row_preserving_geometry(value, std::move(owned), request.identity, info);
  result.geometry.pending = std::move(pending);
  // A relation without rows demands no row, so the style check above did not
  // run; such a result answers no later relation.
  if (key.has_value() && relation.rows != 0 && env.row_errors == nullptr) {
    remember_constant(env, *key, result, {&geometry});
  }
  return geometry.constant ? rows_of(result) : result;
}

Column repaired_geometry(Env& env, Expr const& expression, Frame const& relation) {
  auto const arguments = env.plan.call_arguments(expression);
  auto value = evaluate(env, arguments[0], relation);
  auto const& geometry = geometry_operand(value, "ST_MakeValid operand");
  inspect_pending_geometry(env, geometry);
  // Every NULL result is a NULL constant, as a NULL operand is (a
  // null-extended page's), so each page carries the same lineage slots.
  auto const null_result = [&] {
    value.geometry.constant = true;
    value.geometry.null_constant = true;
    return std::move(value);
  };
  if (geometry.constant && geometry.null_constant) return null_result();
  auto const key = constant_geometry_key(expression, 0, {&geometry});
  if (key.has_value()) {
    if (auto const* known = computed_constant(env, *key)) return known->value;
  }
  auto selected = selected_rows(env, relation, geometry);
  // Malformed text literals raise only on demanded non-NULL rows, including EMPTY rows.
  if (arguments.size() == 2) {
    if (env.row_errors != nullptr) {
      exclude_body_errors(env, relation, geometry, false, selected);
      return null_result();
    }
    if (relation.rows != 0 &&
        geometry_largest_state(env, geometry, selected.get()) != CUGEO_GEOMETRY_CUDA_NULL) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_MAKEVALID_PARAMETERS, "invalid ST_MakeValid parameters");
    }
    return null_result();
  }
  auto const count = geometry.rows;
  auto request = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_make_valid_desc>();
  request.count = count;
  if (selected != nullptr) {
    request.selected = selected->view().head<std::uint8_t>();
    request.selected_bytes = static_cast<std::uint64_t>(selected->size());
  }
  request.identity = derived_identity(env, geometry);
  request.cuda_context = env.cuda_context;
  request.producer_stream = reinterpret_cast<CUstream>(env.stream.get());
  request.device_ordinal = env.device_ordinal;
  cugeo_geometry_cuda_geometry* repaired{};
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  env.spatial_call("repair geometry rows");
  auto const status = cugeo_geometry_cuda_geometry_make_valid_device(env.spatial, geometry.handle, &request,
                                                       &repaired, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw_spatial_failure(status, diagnostic, "repair geometry rows");
  CarriedGeometry::Owned owned{repaired};
  auto const info = inspected_geometry(env, repaired, "inspect repaired geometry");
  auto result = publish_row_preserving_geometry(value, std::move(owned), request.identity, info);
  // A relation without rows demands no row, so the parameter check above did
  // not run; such a result answers no later relation.
  if (key.has_value() && relation.rows != 0) remember_constant(env, *key, result, {&geometry});
  return result;
}

}

namespace cugeo::geometry::cudf::detail::stage {

GeometryBoundKeys geometry_bound_keys(Env& env, Frame const& relation, Column const& value) {
  using namespace values_internal;
  auto const& geometry = geometry_operand(value, "ST_Collect operand");
  GeometryBoundKeys out;
  auto const int64 = ::cudf::data_type{::cudf::type_id::INT64};
  auto const int32 = ::cudf::data_type{::cudf::type_id::INT32};
  if (geometry.constant && geometry.null_constant) {
    for (auto& key : out.keys) {
      key = scalar_column(::cudf::make_default_constructed_scalar(int64, env.stream, env.mr));
    }
    out.srids = scalar_column(::cudf::make_default_constructed_scalar(int32, env.stream, env.mr));
    return out;
  }
  inspect_pending_geometry(env, geometry);
  auto const info = inspected_geometry(env, geometry.handle, "inspect collected geometry");
  if ((info.axes_mask & ~CUGEO_GEOMETRY_CUDA_AXES_MASK_XY) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
                      "an ST_Collect member with Z or M axes under ST_Envelope");
  }
  if (!geometry.constant && relation.rows == 0) {
    for (auto& key : out.keys) key = value_column(::cudf::make_empty_column(int64));
    out.srids = value_column(::cudf::make_empty_column(int32));
    return out;
  }
  // One BOX pass writes the four ordinate planes; each becomes its keys.
  auto const rows = geometry.rows;
  auto const count = static_cast<::cudf::size_type>(rows);
  rmm::device_buffer planes{rows * 4 * sizeof(double), env.stream, env.mr};
  rmm::device_buffer valid{rows, env.stream, env.mr};
  measure_into(env, relation, geometry, CUGEO_GEOMETRY_CUDA_GEOMETRY_MEASURE_BOX, planes.data(), planes.size(),
               static_cast<std::uint8_t*>(valid.data()));
  ::cudf::column_view const flags{::cudf::data_type{::cudf::type_id::BOOL8}, count, valid.data(),
                                nullptr, 0};
  auto const [mask, nulls] = validity_mask(env, flags);
  for (std::size_t k = 0; k < out.keys.size(); ++k) {
    ::cudf::column_view const plane{
        ::cudf::data_type{::cudf::type_id::FLOAT64}, count,
        static_cast<double const*>(planes.data()) + k * rows,
        nulls != 0 ? static_cast<::cudf::bitmask_type const*>(mask.data()) : nullptr, nulls};
    auto keys = float64_bound_keys(env, plane, k >= 2);
    out.keys[k] = geometry.constant ? constant_value(env, std::move(keys), geometry.constant_row)
                                    : align_to_relation(env, relation, geometry, std::move(keys));
  }
  out.srids = srid_values(env, relation, geometry);
  return out;
}

Column box_geometry(Env& env, std::array<::cudf::column_view, 4> const& ordinates,
                    ::cudf::column_view labels, ::cudf::size_type rows) {
  using namespace values_internal;
  auto const identity = cugeo::geometry::cudf_interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING, 0);
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  cugeo_geometry_cuda_geometry* raw{};
  env.spatial_call("construct collected bounds");
  auto const status = cugeo::geometry::cudf_interop::construct_geometry(
      env.spatial, env.cuda_context, env.device_ordinal, CUGEO_GEOMETRY_CUDA_GEOMETRY_CONSTRUCT_ENVELOPE,
      static_cast<std::uint64_t>(rows), ordinates, identity, env.stream, &raw, &diagnostic);
  CarriedGeometry::Owned owned{raw};
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "construct collected bounds");
  }
  return publish_labelled_geometry(env, std::move(owned), identity, labels, rows);
}

}
