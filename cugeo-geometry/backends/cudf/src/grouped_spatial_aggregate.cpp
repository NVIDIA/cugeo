// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "grouped_spatial_aggregate.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "cudf_compat.hpp"
#include "exact_aggregate_arithmetic.hpp"
#include "provider_lifecycle.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_device_columns.hpp"
#include "zeroing_device_resource.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/groupby.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>

#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

static_assert(CUGEO_GEOMETRY_CUDA_INTERSECTS == 1 && CUGEO_GEOMETRY_CUDA_WITHIN == 3 &&
                  CUGEO_GEOMETRY_CUDA_DWITHIN == 6 && CUGEO_GEOMETRY_CUDA_POINT_REGION == 0,
              "cugeo-geometry-cuda grouped aggregate ABI changed");

constexpr auto kMaximumSizeTypeRows =
    static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max());

template <typename T, void (*Release)(T*)>
using SpatialOwner = std::unique_ptr<T, decltype(Release)>;
using IndexOwner = SpatialOwner<cugeo_geometry_cuda_index, cugeo_geometry_cuda_index_release>;
using ProfileClock = std::chrono::steady_clock;

double elapsed_ms(ProfileClock::time_point start) noexcept
{
  return std::chrono::duration<double, std::milli>(ProfileClock::now() - start)
      .count();
}

void require_spatial(cugeo_geometry_cuda_status status, char const* subject)
{
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw StatusError(map_spatial_status(status), subject);
  }
}

[[nodiscard]] ::cudf::data_type decimal128_type(std::uint16_t scale)
{
  return ::cudf::data_type{::cudf::type_id::DECIMAL128,
                         -static_cast<std::int32_t>(scale)};
}

[[nodiscard]] std::unique_ptr<::cudf::column> duration_whole_days(
    ::cudf::column_view argument, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  // Columns rather than scalars: libcudf reads a scalar's validity back to
  // the host, and both columns here are non-null.
  std::unique_ptr<::cudf::column> sanitized;
  auto sanitized_view = argument;
  if (argument.nullable()) {
    ::cudf::duration_scalar<::cudf::duration_us> zero{
        std::int64_t{0}, true, stream, resource};
    sanitized = ::cudf::replace_nulls(argument, zero, stream, resource);
    sanitized_view = sanitized->view();
  }
  auto duration_as_int64 = ::cudf::column_view{
      ::cudf::data_type{::cudf::type_id::INT64}, sanitized_view.size(),
      sanitized_view.head<void>(), sanitized_view.null_mask(),
      sanitized_view.null_count(), sanitized_view.offset()};
  auto const day = stage::constant_column(
      ::cudf::data_type{::cudf::type_id::INT64},
      static_cast<std::uint64_t>(kMicrosecondsPerDay), sanitized_view.size(),
      stream, resource);
  return ::cudf::binary_operation(duration_as_int64, day->view(),
                                ::cudf::binary_operator::DIV,
                                ::cudf::data_type{::cudf::type_id::INT64}, stream,
                                resource);
}

[[nodiscard]] std::unique_ptr<::cudf::column> widen_decimal64_coefficients(
    ::cudf::column_view coefficients, std::uint16_t scale,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  auto const as_decimal64 = ::cudf::column_view{
      ::cudf::data_type{::cudf::type_id::DECIMAL64,
                      -static_cast<std::int32_t>(scale)},
      coefficients.size(), coefficients.head<void>(), nullptr, 0,
      coefficients.offset()};
  return ::cudf::cast(as_decimal64, decimal128_type(scale), stream, resource);
}

[[nodiscard]] bool reduction_radius_eligible(
    GroupedSpatialAggregateRequest const& request) noexcept
{
  if (request.operation != CUGEO_GEOMETRY_CUDA_DWITHIN || request.radius_valid == 0) {
    return true;
  }
  double radius{};
  std::memcpy(&radius, &request.radius_bits, sizeof(radius));
  // The cursor is the semantic authority for non-finite float8 radii; the
  // prepared reducer rejects them, so they never attempt a reduction.
  return std::isfinite(radius);
}

struct ReductionAccumulatorPlan final {
  std::vector<cugeo_geometry_cuda_cuda_point_region_accumulator_desc> specs;
  // Per aggregate, the provider accumulator slot(s) it reads.
  std::vector<std::array<std::uint32_t, 2>> slots;
  // COUNT(*) slot identifying the physical regions a TRUE pair reached.
  std::optional<std::uint32_t> matched_slot;
  std::vector<std::unique_ptr<::cudf::column>> owned_arguments;
};

void describe_argument(cugeo_geometry_cuda_cuda_point_region_accumulator_desc& spec,
                       ::cudf::column_view argument)
{
  if (argument.nullable()) {
    spec.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ARROW_BITMAP;
    spec.validity = reinterpret_cast<std::uint8_t const*>(argument.null_mask());
    spec.validity_bit_offset = static_cast<std::uint64_t>(argument.offset());
    spec.validity_bytes =
        (static_cast<std::uint64_t>(argument.offset()) +
         static_cast<std::uint64_t>(argument.size()) + 7) / 8;
  } else {
    spec.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
  }
}

[[nodiscard]] std::optional<ReductionAccumulatorPlan> plan_reduction(
    GroupedSpatialAggregateRequest const& request, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource)
{
  ReductionAccumulatorPlan plan;
  auto push = [&](std::uint32_t kind) -> std::uint32_t {
    auto spec = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_accumulator_desc>();
    spec.kind = kind;
    spec.validity_encoding = CUGEO_GEOMETRY_CUDA_COLUMN_VALIDITY_ALL_VALID;
    plan.specs.push_back(spec);
    return static_cast<std::uint32_t>(plan.specs.size() - 1);
  };
  auto sum_values = [&](cugeo_geometry_cuda_cuda_point_region_accumulator_desc& spec,
                        ::cudf::column_view values) {
    spec.values = values.data<std::int64_t>();
    spec.values_bytes = static_cast<std::uint64_t>(values.size()) *
                        sizeof(std::int64_t);
  };
  for (auto const& aggregate : request.aggregates) {
    switch (aggregate.kind) {
      case GroupedSpatialAggregateKind::kCountRows: {
        auto const slot = push(CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID);
        if (!plan.matched_slot.has_value()) plan.matched_slot = slot;
        plan.slots.push_back({slot, slot});
        break;
      }
      case GroupedSpatialAggregateKind::kCountValid: {
        auto const slot = push(CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID);
        describe_argument(plan.specs[slot],
                          request.point_argument_table->column(
                              static_cast<::cudf::size_type>(
                                  aggregate.argument_column)));
        plan.slots.push_back({slot, slot});
        break;
      }
      case GroupedSpatialAggregateKind::kAverageDecimal: {
        auto const argument = request.point_argument_table->column(
            static_cast<::cudf::size_type>(aggregate.argument_column));
        // The Decimal64 coefficient is the exact signed Int64 payload.
        auto const slot = push(CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64);
        sum_values(plan.specs[slot], argument);
        describe_argument(plan.specs[slot], argument);
        plan.slots.push_back({slot, slot});
        break;
      }
      case GroupedSpatialAggregateKind::kAverageDurationMicroseconds: {
        auto const argument = request.point_argument_table->column(
            static_cast<::cudf::size_type>(aggregate.argument_column));
        auto const slot = push(CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64);
        sum_values(plan.specs[slot], argument);
        describe_argument(plan.specs[slot], argument);
        // Per-row justify_hours day field, trunc(d / 1 day); NULL rows are
        // zero so the all-valid day sum equals the non-NULL day sum.
        plan.owned_arguments.push_back(
            duration_whole_days(argument, stream, resource));
        auto const day_slot = push(CUGEO_GEOMETRY_CUDA_POINT_REGION_SUM_VALID_I64);
        sum_values(plan.specs[day_slot], plan.owned_arguments.back()->view());
        plan.slots.push_back({slot, day_slot});
        break;
      }
      default:
        return std::nullopt;
    }
  }
  if (!plan.matched_slot.has_value()) {
    plan.matched_slot = push(CUGEO_GEOMETRY_CUDA_POINT_REGION_COUNT_VALID);
  }
  if (plan.specs.empty() ||
      plan.specs.size() > CUGEO_GEOMETRY_CUDA_POINT_REGION_MAX_ACCUMULATORS) {
    return std::nullopt;
  }
  return plan;
}

struct ReductionContext final {
  GroupedSpatialAggregateRequest const& request;
  std::uint64_t maximum_pairs{};
  cugeo_geometry_cuda_index* index{};
  cugeo_geometry_cuda_index_info const& index_info;
  CUcontext cuda_context{};
  std::int32_t device_ordinal{};
};

using ReductionResultOwner = ProviderHandleOwner<cugeo_geometry_cuda_result>;
using ReductionLeaseOwner = ProviderDeviceLeaseOwner<cugeo_geometry_cuda_device_lease>;

// Run-to-completion fused Point-to-Region reduction: one prepared traversal
// updates exact per-physical-region accumulators, published as per-region-row
// partial state. Returns nullopt when plan admission rejects the reduction, or
// the provider reports a resource or capability decline with a recognized
// decline reason and publishes no result; the caller runs its fallback.
[[nodiscard]] std::optional<GroupedSpatialAggregatePartials>
reduce_region_partials(
    ReductionContext const& context, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource,
    PreparedPointRegionCountLeaseQuarantine const& quarantine,
    PreparedPointRegionCountSpatialOps const& ops,
    GroupedSpatialAggregateTelemetry& telemetry)
{
  auto const& request = context.request;
  auto planned = plan_reduction(request, stream, resource);
  if (!planned.has_value()) return std::nullopt;
  auto& plan = *planned;

  auto point_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(ops.geometry_info(ops.state, request.spatial_context,
                                    request.points, &point_info, &diagnostic),
                  "inspect grouped spatial aggregate points");
  if (point_info.kind != CUGEO_GEOMETRY_CUDA_POINT || point_info.rows != request.point_rows ||
      point_info.identity.hi == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                      "grouped spatial aggregate point identity");
  }

  auto reduction = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_desc>();
  reduction.spatial = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_prepared_request>();
  reduction.spatial.operation = request.operation;
  reduction.spatial.operand_order = CUGEO_GEOMETRY_CUDA_POINT_REGION;
  reduction.spatial.consumer = CUGEO_GEOMETRY_CUDA_COUNT_ROWS;
  reduction.spatial.left_offset = 0;
  reduction.spatial.left_count = request.point_rows;
  reduction.spatial.expected_region_identity =
      context.index_info.region_identity;
  reduction.spatial.expected_key_version_hi =
      context.index_info.key_version_hi;
  reduction.spatial.expected_key_version_lo =
      context.index_info.key_version_lo;
  if (request.operation == CUGEO_GEOMETRY_CUDA_DWITHIN) {
    reduction.spatial.radius = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_radius_desc>();
    reduction.spatial.radius.mode = CUGEO_GEOMETRY_CUDA_RADIUS_SCALAR;
    reduction.spatial.radius.scalar_validity = request.radius_valid;
    std::memcpy(&reduction.spatial.radius.scalar_value, &request.radius_bits,
                sizeof(request.radius_bits));
    reduction.spatial.radius.count = 1;
  }
  reduction.expected_point_identity = point_info.identity;
  reduction.accumulators = plan.specs.data();
  reduction.accumulator_count = plan.specs.size();
  reduction.accumulators_bytes =
      plan.specs.size() * sizeof(cugeo_geometry_cuda_cuda_point_region_accumulator_desc);
  reduction.cuda_context = context.cuda_context;
  reduction.producer_stream = reinterpret_cast<CUstream>(stream.get());
  reduction.device_ordinal = context.device_ordinal;

  auto provider = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_point_region_reduction_telemetry>();
  auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
  cugeo_geometry_cuda_result* raw_result{};
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const status =
      ops.reduce(ops.state, request.spatial_context, request.points,
                 context.index, &reduction, &raw_result, &provider, &stats,
                 &diagnostic);
  ReductionResultOwner result{{ops.state, ops.result_release}, raw_result};
  // Declines that publish no result fall back to the exact pair path:
  //  * the conservative signed-overflow admissions (before any state);
  //  * profile-unsupported inputs such as non-XY DWithin;
  //  * any other provider resource failure (reduction state or scratch under
  //    a tight cap), or missing capability. The provider drains partial
  //    allocations before unwinding and retains optional index accelerators through
  //    their own atomic admission, so nothing partial is observable; the pair
  //    cursor then backs off its page size under the same cap.
  auto const known_decline =
      provider.decline_reason == CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_NONE ||
      provider.decline_reason ==
          CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_COUNT_OVERFLOW ||
      provider.decline_reason ==
          CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_SIGNED_SUM_OVERFLOW;
  if (raw_result == nullptr && known_decline &&
      fast_path_may_decline(status)) {
    ++telemetry.prepared_reduction_declines;
    return std::nullopt;
  }
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || raw_result == nullptr) {
    require_spatial(status == CUGEO_GEOMETRY_CUDA_SUCCESS ? CUGEO_GEOMETRY_CUDA_DEVICE_ERROR : status,
                    "execute grouped spatial aggregate reduction");
  }
  auto const regions = context.index_info.rows;
  if (provider.decline_reason != CUGEO_GEOMETRY_CUDA_POINT_REGION_REDUCTION_DECLINE_NONE ||
      provider.point_count != request.point_rows ||
      provider.completed_point_rows != request.point_rows ||
      provider.region_count != regions ||
      provider.accumulator_count != plan.specs.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "malformed grouped spatial aggregate reduction");
  }
  // Streamed inputs reduce once per chunk; counters accumulate across chunks.
  telemetry.point_order_pages += provider.point_order_pages;
  telemetry.point_order_declines += provider.point_order_declines;
  telemetry.matched_pairs = checked_add(telemetry.matched_pairs,
                                        provider.exact_match_pairs,
                                        "grouped aggregate matched telemetry");
  if (provider.exact_match_pairs > context.maximum_pairs) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "grouped spatial aggregate reduction pair bound");
  }

  auto view = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_point_region_reduction_result_view>();
  ReductionLeaseOwner lease{{ops.state, ops.lease_release},
                            {quarantine.state, quarantine.take}};
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** value,
          cugeo_geometry_cuda_diagnostic* acquire_diagnostic) noexcept {
        return ops.borrow(ops.state, result.get(),
                          reinterpret_cast<CUstream>(stream.get()), &view,
                          value, acquire_diagnostic);
      },
      "borrow grouped spatial aggregate reduction");
  if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_POINT_REGION_REDUCTIONS ||
      view.length != regions || view.capacity < view.length ||
      view.accumulator_count != plan.specs.size() ||
      view.cuda_context != context.cuda_context ||
      view.device_ordinal != context.device_ordinal ||
      (regions != 0 &&
       (view.region_rows == nullptr || view.values == nullptr ||
        view.valid_counts == nullptr))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "malformed grouped spatial aggregate reduction lease");
  }

  // Physical, provider-owned per-region state. Every libcudf read below is
  // enqueued before the lease release, which synchronizes its borrow stream.
  auto const rows = static_cast<::cudf::size_type>(regions);
  auto int64_view = [&](void const* data) {
    return ::cudf::column_view{::cudf::data_type{::cudf::type_id::INT64}, rows,
                             data, nullptr, 0};
  };
  std::vector<::cudf::column_view> physical;
  physical.push_back(::cudf::column_view{::cudf::data_type{::cudf::type_id::UINT64},
                                       rows, view.region_rows, nullptr, 0});
  for (std::size_t slot = 0; slot < plan.specs.size(); ++slot) {
    physical.push_back(int64_view(view.values + slot * regions));
    // Valid counts are bounded by the Point row count, far below 2^63.
    physical.push_back(int64_view(view.valid_counts + slot * regions));
  }
  auto values_column = [](std::uint32_t slot) {
    return static_cast<::cudf::size_type>(1 + 2 * slot);
  };
  auto counts_column = [](std::uint32_t slot) {
    return static_cast<::cudf::size_type>(2 + 2 * slot);
  };
  // Inner semantics: keep only the physical regions a TRUE pair reached; each
  // region row appears once, so the region rows are the partial keys.
  auto const zero = stage::constant_column(::cudf::data_type{::cudf::type_id::INT64}, 0,
                                          rows, stream, resource);
  auto positive = ::cudf::binary_operation(
      physical[values_column(*plan.matched_slot)], zero->view(),
      ::cudf::binary_operator::GREATER, ::cudf::data_type{::cudf::type_id::BOOL8},
      stream, resource);
  auto matched = cudf_compat::apply_retention_mask(::cudf::table_view{physical},
                                                   positive->view(), stream, resource);
  auto const source = matched->view();
  GroupedSpatialAggregatePartials output;
  output.region_rows =
      std::make_unique<::cudf::column>(source.column(0), stream, resource);
  auto& state = output.states;
  for (std::size_t index = 0; index < request.aggregates.size(); ++index) {
    auto const& aggregate = request.aggregates[index];
    auto const [slot, day_slot] = plan.slots[index];
    auto copy = [&](::cudf::size_type column) {
      return std::make_unique<::cudf::column>(source.column(column), stream,
                                            resource);
    };
    switch (aggregate.kind) {
      case GroupedSpatialAggregateKind::kCountRows:
      case GroupedSpatialAggregateKind::kCountValid:
        state.push_back(copy(counts_column(slot)));
        break;
      case GroupedSpatialAggregateKind::kAverageDecimal:
        state.push_back(widen_decimal64_coefficients(
            source.column(values_column(slot)), aggregate.decimal_scale,
            stream, resource));
        state.push_back(copy(counts_column(slot)));
        break;
      case GroupedSpatialAggregateKind::kAverageDurationMicroseconds:
        state.push_back(widen_decimal64_coefficients(
            source.column(values_column(slot)), 0, stream, resource));
        state.push_back(copy(counts_column(slot)));
        state.push_back(widen_decimal64_coefficients(
            source.column(values_column(day_slot)), 0, stream, resource));
        break;
    }
  }
  lease.release("release grouped spatial aggregate reduction lease");
  matched.reset();
  ++telemetry.prepared_reduction_uses;
  return output;
}

// Admits one request and returns its pair bound: the product of Point and
// region rows.
std::uint64_t preflight_request(GroupedSpatialAggregateRequest const& request)
{
  if (request.spatial_context == nullptr || request.points == nullptr ||
      request.regions == nullptr || request.aggregates.empty()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "grouped spatial aggregate input");
  }
  if (!identity_nonzero(request.point_domain) ||
      !identity_nonzero(request.region_domain)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "grouped spatial aggregate row domains");
  }
  if (request.operation != CUGEO_GEOMETRY_CUDA_INTERSECTS &&
      request.operation != CUGEO_GEOMETRY_CUDA_WITHIN &&
      request.operation != CUGEO_GEOMETRY_CUDA_DWITHIN &&
      request.operation != CUGEO_GEOMETRY_CUDA_COVERED_BY &&
      request.operation != CUGEO_GEOMETRY_CUDA_TOUCHES) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "grouped spatial aggregate predicate");
  }
  if ((request.operation == CUGEO_GEOMETRY_CUDA_DWITHIN && request.radius_valid > 1) ||
      (request.operation != CUGEO_GEOMETRY_CUDA_DWITHIN &&
       (request.radius_valid != 0 || request.radius_bits != 0))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                      "grouped spatial aggregate radius");
  }
  if (request.point_rows > kMaximumSizeTypeRows ||
      request.region_rows > kMaximumSizeTypeRows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                      "grouped spatial aggregate libcudf bound");
  }
  for (auto const& aggregate : request.aggregates) {
    switch (aggregate.kind) {
      case GroupedSpatialAggregateKind::kCountRows:
        if (aggregate.decimal_precision != 0 || aggregate.decimal_scale != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                            "grouped spatial COUNT rows metadata");
        }
        continue;
      case GroupedSpatialAggregateKind::kCountValid:
        if (request.point_argument_table == nullptr ||
            aggregate.argument_column >= static_cast<std::uint32_t>(
                request.point_argument_table->num_columns())) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                            "grouped spatial aggregate argument column");
        }
        if (request.point_argument_table->num_rows() !=
            static_cast<::cudf::size_type>(request.point_rows)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                            "grouped spatial argument table rows");
        }
        if (aggregate.decimal_precision != 0 || aggregate.decimal_scale != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                            "grouped spatial COUNT metadata");
        }
        break;
      case GroupedSpatialAggregateKind::kAverageDecimal: {
        if (request.point_argument_table == nullptr ||
            aggregate.argument_column >= static_cast<std::uint32_t>(
                request.point_argument_table->num_columns())) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                            "grouped spatial aggregate argument column");
        }
        if (request.point_argument_table->num_rows() !=
            static_cast<::cudf::size_type>(request.point_rows)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                            "grouped spatial argument table rows");
        }
        auto const decimal_type = request.point_argument_table
                                      ->column(static_cast<::cudf::size_type>(
                                          aggregate.argument_column))
                                      .type();
        if (decimal_type.id() != ::cudf::type_id::DECIMAL64 ||
            aggregate.decimal_precision == 0 ||
            aggregate.decimal_precision > 18 ||
            aggregate.decimal_scale > aggregate.decimal_precision ||
            decimal_type.scale() !=
                -static_cast<std::int32_t>(aggregate.decimal_scale)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                            "grouped spatial decimal AVG argument");
        }
        break;
      }
      case GroupedSpatialAggregateKind::kAverageDurationMicroseconds:
        if (request.point_argument_table == nullptr ||
            aggregate.argument_column >= static_cast<std::uint32_t>(
                request.point_argument_table->num_columns())) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH,
                            "grouped spatial aggregate argument column");
        }
        if (request.point_argument_table->num_rows() !=
            static_cast<::cudf::size_type>(request.point_rows)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                            "grouped spatial argument table rows");
        }
        if (request.point_argument_table
                    ->column(static_cast<::cudf::size_type>(
                        aggregate.argument_column))
                    .type()
                    .id() != ::cudf::type_id::DURATION_MICROSECONDS ||
            aggregate.decimal_precision != 0 || aggregate.decimal_scale != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                            "grouped spatial duration AVG argument");
        }
        break;
      default:
        throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                          "grouped spatial aggregate kind");
    }
  }
  return saturating_multiply(request.point_rows, request.region_rows);
}

}

// Region-side state shared by every point chunk. Declaration order is
// intentional: the zeroing resource precedes every owner that may receive one
// of its allocations, so unwinding destroys cuDF state before the resource
// reference it stores.
struct GroupedSpatialAggregateStream::Impl final {
  Impl(GroupedSpatialAggregateRequest const& region_request,
       ::cuda::stream_ref execution_stream,
       rmm::device_async_resource_ref resource,
       PreparedPointRegionCountLeaseQuarantine const& quarantine,
       PreparedPointRegionCountSpatialOps const& ops)
      : zeroing_resource(resource, execution_stream), request(region_request),
        stream(execution_stream), reduction_quarantine(quarantine),
        reduction_ops(ops)
  {
  }

  [[nodiscard]] rmm::device_async_resource_ref zeroing_ref() noexcept
  {
    return rmm::device_async_resource_ref{zeroing_resource};
  }

  void require_same_region_side(
      GroupedSpatialAggregateRequest const& chunk) const;

  ZeroingDeviceResource zeroing_resource;
  GroupedSpatialAggregateRequest request;
  ::cuda::stream_ref stream;
  PreparedPointRegionCountLeaseQuarantine reduction_quarantine;
  PreparedPointRegionCountSpatialOps reduction_ops;
  CUcontext expected_cuda_context{};
  std::int32_t expected_device_ordinal{-1};
  IndexOwner index{nullptr, cugeo_geometry_cuda_index_release};
  // The index the reductions read: `index`, or the request's borrowed one.
  cugeo_geometry_cuda_index* reduced_index{};
  cugeo_geometry_cuda_index_info index_info{};
  GroupedSpatialAggregateTelemetry telemetry{};
};

namespace {

// The stored request keeps only region-side state that outlives the stream
// (region geometry, the region selection, spans owned by the caller). Everything a
// point chunk owns is cleared so no later use can reach a released chunk:
// try_reduce_region_partials() always works on the chunk request it is given.
void forget_chunk_state(GroupedSpatialAggregateRequest& request) noexcept
{
  request.points = nullptr;
  request.point_argument_table = nullptr;
  request.point_rows = 0;
  request.point_domain = {};
}

}

void GroupedSpatialAggregateStream::Impl::require_same_region_side(
    GroupedSpatialAggregateRequest const& chunk) const
{
  auto same_identity = [](cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) {
    return left.hi == right.hi && left.lo == right.lo;
  };
  if (chunk.spatial_context != request.spatial_context ||
      chunk.regions != request.regions ||
      chunk.aggregates.data() != request.aggregates.data() ||
      chunk.aggregates.size() != request.aggregates.size() ||
      chunk.region_rows != request.region_rows ||
      !same_identity(chunk.region_domain, request.region_domain) ||
      chunk.operation != request.operation ||
      chunk.radius_valid != request.radius_valid ||
      chunk.radius_bits != request.radius_bits ||
      chunk.region_selection != request.region_selection ||
      chunk.region_index != request.region_index) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "grouped spatial aggregate chunk region contract");
  }
}

bool GroupedSpatialAggregateStream::prepare_region_side(
    GroupedSpatialAggregateRequest const& request,
    GroupedSpatialAggregateInjection const* decline)
{
  auto& state = *impl_;
  forget_chunk_state(state.request);
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(cugeo_geometry_cuda_context_cuda_identity(
                      request.spatial_context, &state.expected_cuda_context,
                      &state.expected_device_ordinal, &diagnostic),
                  "inspect grouped spatial aggregate CUDA identity");
  if (state.expected_cuda_context == nullptr ||
      state.expected_device_ordinal < 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                      "grouped spatial aggregate CUDA identity");
  }

  auto region_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
  require_spatial(cugeo_geometry_cuda_geometry_get_info(request.spatial_context,
                                          request.regions, &region_info,
                                          &diagnostic),
                  "inspect grouped spatial aggregate regions");
  auto keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
  keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
  keys.rows = request.region_rows;

  auto selected_telemetry = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_selected_index_telemetry>();
  if (request.region_index != nullptr) {
    if (request.region_selection != nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "grouped spatial aggregate borrowed selected index");
    }
    state.reduced_index = request.region_index;
  } else {
    cugeo_geometry_cuda_index* raw_index{};
    auto spatial_stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto const index_prepare_start = ProfileClock::now();
    auto const injected = decline != nullptr &&
                          decline->index_capacity != nullptr &&
                          decline->index_capacity(decline->state);
    auto const spatial_status =
        injected ? CUGEO_GEOMETRY_CUDA_CAPACITY
        : request.region_selection == nullptr
            ? cugeo_geometry_cuda_index_prepare(request.spatial_context, request.regions, &keys,
                                  &raw_index, &spatial_stats, &diagnostic)
            : cugeo_geometry_cuda_index_prepare_selected(
                  request.spatial_context, request.regions,
                  request.region_selection, &keys, &raw_index,
                  &selected_telemetry, &spatial_stats, &diagnostic);
    state.index.reset(raw_index);
    if (decline != nullptr && raw_index == nullptr &&
        fast_path_may_decline(spatial_status)) {
      return false;
    }
    require_spatial(spatial_status,
                    "prepare grouped spatial aggregate index");
    state.telemetry.index_prepare_ms = elapsed_ms(index_prepare_start);
    state.reduced_index = state.index.get();
  }
  state.index_info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
  diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  require_spatial(
      cugeo_geometry_cuda_index_get_info(state.reduced_index, &state.index_info, &diagnostic),
      "inspect grouped spatial aggregate index");
  auto const& index_info = state.index_info;
  if ((request.region_selection == nullptr &&
       index_info.rows != request.region_rows) ||
      (request.region_selection != nullptr &&
       (index_info.rows != selected_telemetry.selected_rows ||
        selected_telemetry.input_rows != request.region_rows)) ||
      index_info.region_identity.hi == 0 ||
      index_info.key_version_hi != region_info.identity.hi ||
      index_info.key_version_lo != region_info.identity.lo) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                      "grouped spatial aggregate index identity");
  }
  return true;
}

std::unique_ptr<GroupedSpatialAggregateStream>
GroupedSpatialAggregateStream::try_create_region_partials(
    GroupedSpatialAggregateRequest const& request,
    ::cuda::stream_ref execution_stream,
    rmm::device_async_resource_ref query_resource,
    PreparedPointRegionCountLeaseQuarantine const& reduction_quarantine,
    PreparedPointRegionCountSpatialOps const& reduction_ops,
    GroupedSpatialAggregateInjection const& injection)
{
  (void)preflight_request(request);
  if (reduction_quarantine.take == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "grouped spatial region partial lease quarantine");
  }
  std::unique_ptr<GroupedSpatialAggregateStream> stream{
      new GroupedSpatialAggregateStream()};
  stream->impl_ = std::make_unique<Impl>(request, execution_stream,
                                         query_resource, reduction_quarantine,
                                         reduction_ops);
  if (!stream->prepare_region_side(request, &injection)) return nullptr;
  return stream;
}

std::optional<GroupedSpatialAggregatePartials>
GroupedSpatialAggregateStream::try_reduce_region_partials(
    GroupedSpatialAggregateRequest const& chunk)
{
  auto& state = *impl_;
  state.require_same_region_side(chunk);
  auto const maximum_pairs = preflight_request(chunk);
  if (!reduction_radius_eligible(chunk)) return std::nullopt;
  auto const reduction_start = ProfileClock::now();
  auto partials = reduce_region_partials(
      ReductionContext{chunk, maximum_pairs, state.reduced_index,
                       state.index_info, state.expected_cuda_context,
                       state.expected_device_ordinal},
      state.stream, state.zeroing_ref(), state.reduction_quarantine,
      state.reduction_ops, state.telemetry);
  state.telemetry.reduction_ms += elapsed_ms(reduction_start);
  return partials;
}

GroupedSpatialAggregateTelemetry const& GroupedSpatialAggregateStream::telemetry()
    const noexcept
{
  return impl_->telemetry;
}

GroupedSpatialAggregateStream::~GroupedSpatialAggregateStream() = default;

}
