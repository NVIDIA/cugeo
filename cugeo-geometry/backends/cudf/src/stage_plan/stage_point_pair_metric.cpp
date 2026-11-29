// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_point_pair_metric.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "point_pair_metric.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_geometry_rows.hpp"
#include "stage_plan/stage_injected_ops.hpp"
#include "stage_plan/stage_row_errors.hpp"
#include "stage_plan/stage_values_internal.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <cfloat>
#include <functional>
#include <limits>
#include <optional>
#include <string>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr std::uint64_t kMaximum =
    static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max());

[[noreturn]] void refuse_sphere(std::string const& reason) {
  std::string message = "stage program not executable at run time: spatial:distance_sphere: ";
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
}

// Row states (UINT8) of rows [first, first + count) of `geometry` (`length`
// rows), owned.
std::unique_ptr<::cudf::column> row_states(Env& env, cugeo_geometry_cuda_geometry* geometry, std::uint64_t length,
                                         std::uint64_t first, ::cudf::size_type count) {
  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_geometry_row_state_view>();
  auto lease = sdk_device_lease(env.retained_leases);
  env.spatial_call("borrow point-pair metric row states");
  auto* const stream = reinterpret_cast<CUstream>(env.stream.get());
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** out, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_geometry_borrow_row_states_device(geometry, stream, &view, out, diagnostic);
      },
      "borrow point-pair metric row states");
  if (view.length != length || first + static_cast<std::uint64_t>(count) > view.length) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "point-pair metric row state extent");
  }
  ::cudf::column_view const all{::cudf::data_type{::cudf::type_id::UINT8},
                              static_cast<::cudf::size_type>(view.length), view.states, nullptr, 0};
  auto const begin = static_cast<::cudf::size_type>(first);
  auto states = std::make_unique<::cudf::column>(::cudf::slice(all, {begin, begin + count}).front(),
                                               env.stream, env.mr);
  lease.release("release point-pair metric row states");
  return states;
}

// The measure a metric call takes from the SDK cursor: kSphere the
// unit-sphere angle of the Points as they are, kGeography of the Points cast
// to geography.
enum class Metric : std::uint8_t { kLength, kDistance, kSphere, kGeography };

std::uint32_t metric_flags(Metric metric) noexcept {
  switch (metric) {
    case Metric::kDistance: return CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_DISTANCE;
    case Metric::kSphere: return CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE;
    case Metric::kGeography:
      return CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_SPHERE | CUGEO_GEOMETRY_CUDA_POINT_PAIR_METRIC_GEOGRAPHY;
    case Metric::kLength: break;
  }
  return 0;
}

// The SDK metric of rows [first, first + rows) of two equally long Point
// geometries (FLOAT64, NULL where either operand is NULL).
std::unique_ptr<::cudf::column> sdk_metric(Env& env, cugeo_geometry_cuda_geometry* left, cugeo_geometry_cuda_geometry* right,
                                         std::uint64_t first, std::uint64_t rows, Metric metric) {
  using Ops = PointPairMetricSpatialOps;
  InjectedOps<Ops> injected{env, real_point_pair_metric_spatial_ops()};
  injected.route<&Ops::context_memory, true>();
  injected.route<&Ops::cursor_create, true>();
  injected.route<&Ops::cursor_release, false>();
  injected.route<&Ops::cursor_next, true, Capacity::kAdvance>();
  injected.route<&Ops::cursor_cancel, false>();
  injected.route<&Ops::cursor_info, true>();
  injected.route<&Ops::cursor_telemetry, true>();
  injected.route<&Ops::result_release, false>();
  injected.route<&Ops::result_info, true>();
  injected.route<&Ops::borrow_metrics, true>();
  injected.route<&Ops::lease_release, false>();
  auto const& ops = injected.ops();
  try {
    auto memory = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_memory_info>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    auto const status = ops.context_memory(ops.state, env.spatial, &memory, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw_spatial_failure(status, diagnostic, "inspect point-pair metric spatial memory");
    }
    std::uint64_t page = env.point_pair_metric_page_capacity;
    if (page == 0) {
      // Per row: the SDK's source id and value, validity, and an output
      // allowance.
      page = env.relational_budget_bytes / 4 / 32;
      if (page == 0 && env.relational_budget_bytes == 0) page = kMaximum;
    }
    PointPairMetricPagesRequest request{};
    request.spatial_context = env.spatial;
    request.left_points = left;
    request.right_points = right;
    request.rows = rows;
    request.page_capacity = std::clamp<std::uint64_t>(page, 1, kMaximum);
    request.cuda_context = env.cuda_context;
    request.device_ordinal = env.device_ordinal;
    request.provider = memory.provider;
    request.spatial_baseline_owned_bytes = memory.owned_device_bytes;
    request.first_row = first;
    request.flags = metric_flags(metric);
    auto const& retained = env.retained_leases.quarantine;
    auto column = [&] {
      try {
        return point_pair_metric_column(request, env.stream, env.mr,
                                        {retained.take, retained.state}, ops);
      } catch (PointPairGeographyRefusal const& refusal) {
        refuse_sphere(std::string{"ST_DistanceSphere(geometry, geometry) needs operands of "
                                  "SRID 4326 or 0: "} +
                      refusal.what());
      }
    }();
    env.point_pair_metric.pages += column.telemetry.pages;
    env.point_pair_metric.capacity_retries += column.telemetry.capacity_retries;
    return std::move(column.metric);
  } catch (...) {
    injected.rethrow_injected("point-pair metric");
    throw;
  }
}

std::unique_ptr<::cudf::column> equals_state(Env& env, ::cudf::column_view states,
                                           std::uint8_t state) {
  ::cudf::numeric_scalar<std::uint8_t> value{state, true, env.stream, env.mr};
  return ::cudf::binary_operation(states, value, ::cudf::binary_operator::EQUAL,
                                ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream, env.mr);
}

// The SDK metric of two operands, pair by pair over `input`'s rows (FLOAT64,
// NULL where an operand is NULL), and for a Distance or a sphere metric both
// operands' row states (UINT8) in the same order. `refuse` reports a run-time
// refusal and does not return.
struct MetricValues final {
  std::unique_ptr<::cudf::column> metric;
  std::unique_ptr<::cudf::column> states[2];
};

template <class Refuse>
MetricValues sdk_metric_values(Env& env, GeometryColumn (&operands)[2], Metric kind,
                               Frame const& input, Refuse const& refuse) {
  auto const length = kind == Metric::kLength;
  auto const rows = input.rows;
  for (auto& operand : operands) {
    // A constant end (a literal, a broadcast value) is the same Point on
    // every row of the frame.
    if (operand.constant) {
      operand = values_internal::positional_constant_geometry(env, operand, rows).geometry;
    }
    if (operand.family_mask != 0 && !point_geometry(operand)) {
      auto converted = point_operand(env, operand, input);
      if (!converted.has_value()) {
        refuse("the metric operands must be Point-family; observed families " +
               family_names(operand.family_mask));
      }
      operand = std::move(*converted);
    }
  }
  auto const count = static_cast<std::uint64_t>(rows);
  auto const dense = [&](GeometryColumn const& g) {
    return g.lineage == 0 && g.carried == nullptr && input.dense_first.has_value() &&
           *input.dense_first >= g.base_first_row &&
           *input.dense_first - g.base_first_row <= g.rows &&
           count <= g.rows - (*input.dense_first - g.base_first_row);
  };
  auto const direct = dense(operands[0]) && dense(operands[1]) &&
                      operands[0].base_first_row == operands[1].base_first_row &&
                      operands[0].rows == operands[1].rows;
  std::unique_ptr<::cudf::column> metric;
  std::unique_ptr<::cudf::column> states[2];
  if (direct) {
    ++env.point_pair_metric.direct_measurements;
    auto const first = *input.dense_first - operands[0].base_first_row;
    metric = sdk_metric(env, operands[0].handle, operands[1].handle, first, count, kind);
    if (!length) {
      for (std::size_t i = 0; i < 2; ++i) {
        states[i] = row_states(env, operands[i].handle, operands[i].rows, first, rows);
      }
    }
  } else {
    // Any other frame (a filtered or sorted one, or a join's PAIRS): each
    // operand's Points in frame order, a positional operand (point_operand's)
    // as it is and any other gathered into a fresh geometry (rows copied
    // exactly, repeats kept).
    ++env.point_pair_metric.compacted_measurements;
    PositionalGeometry gathered[2];
    cugeo_geometry_cuda_geometry* in_order[2];
    for (std::size_t i = 0; i < 2; ++i) {
      if (operands[i].positional) {
        in_order[i] = operands[i].handle;
      } else {
        gathered[i] = gather_positional(env, input, operands[i]);
        in_order[i] = gathered[i].geometry.get();
      }
    }
    metric = sdk_metric(env, in_order[0], in_order[1], 0, count, kind);
    if (!length) {
      for (std::size_t i = 0; i < 2; ++i) states[i] = row_states(env, in_order[i], count, 0, rows);
    }
    // The SDK retired its reads of the gathered geometries (the driver's
    // and the row-state leases are blocking); they are released here.
  }
  if (metric == nullptr || metric->size() != rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "point-pair metric column extent");
  }
  return {std::move(metric), {std::move(states[0]), std::move(states[1])}};
}

std::unique_ptr<::cudf::column> logical(Env& env, ::cudf::column_view a, ::cudf::column_view b,
                                      ::cudf::binary_operator op) {
  return ::cudf::binary_operation(a, b, op, ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                env.mr);
}

// TRUE where both operands are nonempty Points (FALSE for NULL and EMPTY).
std::unique_ptr<::cudf::column> both_nonempty(Env& env, MetricValues const& values) {
  auto const left = equals_state(env, values.states[0]->view(), CUGEO_GEOMETRY_CUDA_NONEMPTY);
  auto const right = equals_state(env, values.states[1]->view(), CUGEO_GEOMETRY_CUDA_NONEMPTY);
  return logical(env, left->view(), right->view(), ::cudf::binary_operator::LOGICAL_AND);
}

void null_where_false(Env& env, ::cudf::column& column, ::cudf::column_view valid) {
  auto [mask, nulls] = ::cudf::bools_to_mask(valid, env.stream, env.mr);
  cudf_compat::initialize_mask_padding(*mask, column.size(), env.stream);
  column.set_null_mask(std::move(*mask), nulls);
}

// Distance: NULL for an EMPTY (or NULL) operand and for the accumulator's
// FLT_MAX sentinel.
std::unique_ptr<::cudf::column> distance_values(Env& env, MetricValues values) {
  auto& metric = *values.metric;
  ::cudf::numeric_scalar<double> ceiling{static_cast<double>(FLT_MAX), true, env.stream, env.mr};
  auto const below = ::cudf::binary_operation(metric.view(), ceiling, ::cudf::binary_operator::LESS,
                                            ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                            env.mr);
  auto const both = both_nonempty(env, values);
  auto const valid = logical(env, both->view(), below->view(), ::cudf::binary_operator::LOGICAL_AND);
  null_where_false(env, metric, valid->view());
  return std::move(values.metric);
}

Column owned_column(std::unique_ptr<::cudf::column> values) {
  Column column;
  column.owned = std::shared_ptr<::cudf::column>(values.release());
  column.view = column.owned->view();
  return column;
}

// ST_MakeLine error for Point operands (SQL order) of two SRIDs,
// which the SDK's Point-pair metric reports as ST_Distance's.
// sdk_metric_values, NULL without an SDK call for an empty frame or a NULL
// constant operand, its mixed-SRID rows marked in row-error mode
// (values_internal::spatial_value_errors; ST_MakeLine's for a length).
template <class Refuse>
Column metric_values(Env& env, GeometryColumn (&operands)[2], bool length, Frame const& input,
                     Refuse const& refuse) {
  auto const kind = length ? Metric::kLength : Metric::kDistance;
  auto const rows = input.rows;
  if (rows == 0 || operands[0].null_constant || operands[1].null_constant) {
    // An empty frame (its geometry is a NULL constant): no SDK call.
    ::cudf::numeric_scalar<double> null_value{0.0, false, env.stream, env.mr};
    return owned_column(::cudf::make_column_from_scalar(null_value, rows, env.stream, env.mr));
  }
  GeometryColumn const sql[2]{operands[0], operands[1]};
  return values_internal::spatial_value_errors(
      env, length ? Call::kMakeLine : Call::kDistance, false, sql[0], sql[1], input,
      [&](Frame const& rows, GeometryColumn const& a, GeometryColumn const& b) {
        GeometryColumn selected[2]{a, b};
        auto values = sdk_metric_values(env, selected, kind, rows, refuse);
        return owned_column(length ? std::move(values.metric)
                                   : distance_values(env, std::move(values)));
      },
      [&](::cudf::column_view valid) {
        return values_internal::strict_placeholder(
            env, ::cudf::data_type{::cudf::type_id::FLOAT64}, valid);
      });
}

Column generic_metric(Env& env, GeometryColumn const& left, GeometryColumn const& right,
                      Frame const& frame, bool length) {
  GeometryColumn operands[2]{left, right};
  return metric_values(env, operands, length, frame, [&](std::string const& reason) {
    std::string message = "stage program not executable at run time: ";
    message += length ? "spatial:length: " : "spatial:distance: ";
    message += reason;
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
  });
}

}

Column point_pair_distance(Env& env, GeometryColumn const& left, GeometryColumn const& right,
                           Frame const& frame) {
  return generic_metric(env, left, right, frame, false);
}

Column point_pair_length(Env& env, GeometryColumn const& left, GeometryColumn const& right,
                         Frame const& frame) {
  return generic_metric(env, left, right, frame, true);
}

namespace {

// WGS 84's mean radius as PostGIS derives it from the spheroid's semi-axes,
// (2a + b) / 3 with a = 6378137 and b = 6356752.314245179498 metres: the
// sphere of the two-argument form's geography distance on SRID 4326.
constexpr double kWgs84MeanRadius = (2.0 * 6378137.0 + 6356752.314245179498) / 3.0;

// The three-argument form: radius * angle; -1 where a non-NULL operand is
// EMPTY and the radius is not NULL; NULL where an operand or the radius is.
// The radius is `scalar` (a valid row-invariant value) when set, else `radii`.
std::unique_ptr<::cudf::column> radius_values(Env& env, MetricValues values,
                                            ::cudf::scalar const* scalar,
                                            ::cudf::column_view radii) {
  auto const float64 = ::cudf::data_type{::cudf::type_id::FLOAT64};
  auto const angle = values.metric->view();
  auto const multiply = ::cudf::binary_operator::MUL;
  auto const scaled =
      scalar != nullptr
          ? ::cudf::binary_operation(*scalar, angle, multiply, float64, env.stream, env.mr)
          : ::cudf::binary_operation(radii, angle, multiply, float64, env.stream, env.mr);
  auto const nonempty = both_nonempty(env, values);
  auto const present = ::cudf::is_valid(scaled->view(), env.stream, env.mr);
  ::cudf::numeric_scalar<bool> no{false, true, env.stream, env.mr};
  auto const empty = ::cudf::binary_operation(nonempty->view(), no, ::cudf::binary_operator::EQUAL,
                                            ::cudf::data_type{::cudf::type_id::BOOL8}, env.stream,
                                            env.mr);
  auto const sentinel = logical(env, empty->view(), present->view(),
                                ::cudf::binary_operator::LOGICAL_AND);
  ::cudf::numeric_scalar<double> minus_one{-1.0, true, env.stream, env.mr};
  return ::cudf::copy_if_else(minus_one, scaled->view(), sentinel->view(), env.stream, env.mr);
}

// The two-argument form: kWgs84MeanRadius * the geography angle; NULL where
// an operand is NULL or EMPTY.
std::unique_ptr<::cudf::column> mean_radius_values(Env& env, MetricValues values) {
  ::cudf::numeric_scalar<double> radius{kWgs84MeanRadius, true, env.stream, env.mr};
  auto scaled = ::cudf::binary_operation(values.metric->view(), radius,
                                       ::cudf::binary_operator::MUL,
                                       ::cudf::data_type{::cudf::type_id::FLOAT64}, env.stream,
                                       env.mr);
  null_where_false(env, *scaled, both_nonempty(env, values)->view());
  return scaled;
}

}

Column point_pair_sphere_distance(Env& env, GeometryColumn const& left,
                                  GeometryColumn const& right, Column const* radius,
                                  Frame const& frame) {
  auto const float64 = ::cudf::data_type{::cudf::type_id::FLOAT64};
  auto const rows = frame.rows;
  auto const all_null = [&] {
    return values_internal::value_column(values_internal::all_null_column(env, float64, rows));
  };
  std::shared_ptr<::cudf::column> radius_hold;
  ::cudf::column_view radii;
  ::cudf::scalar const* radius_scalar = nullptr;
  if (radius != nullptr && radius->kind == Column::Kind::kScalar) {
    auto const valid = env.known_validity(*radius->scalar);
    if (!(valid.has_value() ? *valid : radius->scalar->is_valid(env.stream))) return all_null();
    radius_scalar = radius->scalar.get();
  } else if (radius != nullptr) {
    radii = as_column(env, *radius, rows, radius_hold);
  }
  if (rows == 0 || left.null_constant || right.null_constant) return all_null();
  std::unique_ptr<::cudf::column> radius_present;
  if (radius_scalar == nullptr && radius != nullptr && radii.nullable()) {
    radius_present = ::cudf::is_valid(radii, env.stream, env.mr);
  }
  // A radius column is a frame column so a per-value SRID retry over a row
  // subset reads the radii of that subset.
  auto input = frame;
  auto const radius_at = input.columns.size();
  if (radius != nullptr && radius_scalar == nullptr) {
    Column column;
    column.view = radii;
    input.columns.push_back(std::move(column));
  }
  // Without a radius the operands are cast to geography (SRID 0 reads as 4326).
  return values_internal::spatial_value_errors(
      env, Call::kDistanceSphere, radius == nullptr, left, right, input,
      [&](Frame const& rows, GeometryColumn const& a, GeometryColumn const& b) {
        GeometryColumn selected[2]{a, b};
        auto values = sdk_metric_values(env, selected,
                                        radius != nullptr ? Metric::kSphere : Metric::kGeography,
                                        rows,
                                        [](std::string const& reason) { refuse_sphere(reason); });
        if (radius == nullptr) return owned_column(mean_radius_values(env, std::move(values)));
        auto const subset_radii =
            radius_scalar != nullptr ? ::cudf::column_view{} : rows.columns[radius_at].view;
        return owned_column(radius_values(env, std::move(values), radius_scalar, subset_radii));
      },
      [&](::cudf::column_view valid) {
        return values_internal::strict_placeholder(env, float64, valid);
      },
      radius_present != nullptr ? std::optional{radius_present->view()} : std::nullopt);
}

}
