// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The generic AGGREGATE test fixture shared by the key-merge and spill tests:
// a READ zone x READ trip LEFT SPATIAL_JOIN program whose AGGREGATE groups by
// a zone field (or by nothing) over every aggregate kind, or a READ trip
// program whose AGGREGATE holds an ORDERED Float8 AVG (by vendor) or two (by
// any trip key fields, or none); its plan and an Env over it (no SDK
// context: the state under test makes no spatial call), host column
// builders, a sort of rows on every column, and an order-insensitive
// comparison of finalized groups.
// Does not own any test's data or checks.

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"

#include "cudf_compat.hpp"
#include "program_execution_schema.hpp"
#include "stage_plan/stage_aggregate.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <memory_resource>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
using ColumnPtr = std::unique_ptr<::cudf::column>;

constexpr std::uint32_t kScore = 29;  // a nullable Float64 zone field
// Trip fields this test declares itself (the frames are built on the host).
constexpr std::uint32_t kWait = 45;  // duration(us) nullable
constexpr std::uint32_t kFee = 46;   // float64 nullable (MIN/MAX: -0, NaN, +-inf)
constexpr std::uint32_t kHuge = 47;  // decimal(18,17) nullable, near its limits
// Trip fields of the keyed ORDERED program (build_ordered_keys).
constexpr std::uint32_t kBucket = 48;  // int64 nullable
constexpr std::uint32_t kBand = 49;    // float64 nullable (-0 / +0, NaN)
constexpr std::uint32_t kAmount = 50;  // numeric nullable (1.5 and 1.50)
constexpr std::uint32_t kSwing = 51;   // float64 nullable (order-sensitive sums)
constexpr std::int64_t kHour = 3'600'000'000;
constexpr std::int64_t kDay = 24 * kHour;
constexpr std::int64_t kHugeMax = 999'999'999'999'999'999;  // 9.99999999999999999
constexpr std::uint32_t kOutKey = 970;
constexpr std::uint32_t kOutRows = 971;
struct Device final {
  cudaStream_t raw{};
  rmm::mr::cuda_memory_resource resource;
  Device() { CHECK(cudaStreamCreate(&raw) == cudaSuccess, "stream"); }
  ~Device() { (void)cudaStreamDestroy(raw); }
  ::cuda::stream_ref stream() const { return ::cuda::stream_ref{raw}; }
  rmm::device_async_resource_ref mr() { return rmm::device_async_resource_ref{resource}; }
};

void set_nulls(Device& d, ::cudf::column& column, std::vector<bool> const& valid) {
  if (std::all_of(valid.begin(), valid.end(), [](bool v) { return v; })) return;
  std::vector<std::uint8_t> bytes(valid.begin(), valid.end());
  auto flags = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8},
                                         static_cast<::cudf::size_type>(bytes.size()),
                                         ::cudf::mask_state::UNALLOCATED, d.stream(), d.mr());
  CHECK(cudaMemcpyAsync(flags->mutable_view().head<std::uint8_t>(), bytes.data(), bytes.size(),
                        cudaMemcpyHostToDevice, d.raw) == cudaSuccess,
        "upload validity");
  auto [mask, nulls] = ::cudf::bools_to_mask(flags->view(), d.stream(), d.mr());
  column.set_null_mask(std::move(*mask), nulls);
}

template <class T>
ColumnPtr fixed(Device& d, ::cudf::data_type type, std::vector<std::optional<T>> const& values) {
  auto column = ::cudf::make_fixed_width_column(type, static_cast<::cudf::size_type>(values.size()),
                                              ::cudf::mask_state::UNALLOCATED, d.stream(), d.mr());
  std::vector<T> host(values.size());
  std::vector<bool> valid(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    host[i] = values[i].value_or(T{});
    valid[i] = values[i].has_value();
  }
  if (!host.empty()) {
    CHECK(cudaMemcpyAsync(column->mutable_view().head<T>(), host.data(), host.size() * sizeof(T),
                          cudaMemcpyHostToDevice, d.raw) == cudaSuccess,
          "upload values");
  }
  set_nulls(d, *column, valid);
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "upload");
  return column;
}

ColumnPtr strings(Device& d, std::vector<std::optional<std::string>> const& values) {
  std::vector<std::int32_t> offsets{0};
  std::string chars;
  std::vector<bool> valid;
  for (auto const& value : values) {
    if (value) chars += *value;
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
    valid.push_back(value.has_value());
  }
  ColumnPtr offset_column;
  if (int64_text_mode()) {
    std::vector<std::optional<std::int64_t>> offset_values(offsets.begin(), offsets.end());
    offset_column = fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, offset_values);
  } else {
    std::vector<std::optional<std::int32_t>> offset_values(offsets.begin(), offsets.end());
    offset_column = fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32}, offset_values);
  }
  rmm::device_buffer bytes(chars.data(), chars.size(), d.stream(), d.mr());
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "upload chars");
  auto column = ::cudf::make_strings_column(static_cast<::cudf::size_type>(values.size()),
                                          std::move(offset_column), std::move(bytes), 0, {});
  set_nulls(d, *column, valid);
  return column;
}

stage::Column value(ColumnPtr column) {
  stage::Column out;
  out.kind = stage::Column::Kind::kValue;
  out.owned = std::shared_ptr<::cudf::column>(column.release());
  out.view = out.owned->view();
  return out;
}

stage::Column null_geometry() {
  stage::Column out;
  out.kind = stage::Column::Kind::kGeometry;
  out.geometry.constant = true;
  out.geometry.null_constant = true;
  return out;
}

// READ zone (zone_id, name nullable, boundary, score) x READ trip (id,
// pickup, fare, vendor, passengers, tip), LEFT SPATIAL_JOIN, AGGREGATE by
// `key` (a zone field; none: keyless). With `float_sums`, the Float8
// SUM(tip) and SUM(fee) follow the `full` aggregates.
void build(StageProgramBuilder& b, std::optional<std::uint32_t> key, bool full,
           bool float_sums) {
  auto const zones = b.read(sb::kZone, sb::kZoneRows,
                            {{zone::kZoneId, "zone_id", sb::int64(false)},
                             {zone::kName, "name", sb::text(true)},
                             {zone::kBoundaryWkb, "boundary_wkb", sb::binary(false)},
                             {kScore, "score", sb::float64(true)}});
  auto trip_fields = sb::trip_fields({trip::kId, trip::kPickupWkb, trip::kFare, trip::kVendor,
                                      trip::kPassengers, trip::kTip});
  trip_fields.push_back({kWait, "wait", sb::duration_us(true)});
  trip_fields.push_back({kFee, "fee", sb::float64(true)});
  trip_fields.push_back({kHuge, "huge", sb::decimal(18, 17, true)});
  auto const trips = b.read(sb::kTrip, sb::kTripRows, trip_fields);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
  auto const joined = b.join(
      zones, trips,
      sb::spatial_predicate(b, "spatial:within",
                            sb::geom_from_wkb(b, b.field_in(trips, trip::kPickupWkb),
                                              sb::kPointFamily),
                            sb::geom_from_wkb(b, b.field_in(zones, zone::kBoundaryWkb),
                                              sb::kRegionFamilies)),
      CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, key ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS : CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  std::vector<std::uint64_t> keys;
  std::vector<sb::FieldSpec> outputs;
  if (key) {
    keys.push_back(b.field_in(joined, *key));
    outputs.push_back({kOutKey, "key", b.occurrence_type(keys.front())});
  }
  std::vector<sb::AggSpec> aggregates{
      {AggKind::COUNT_ROWS, 0, sb::int64(false)},
      {AggKind::SUM, b.field_in(joined, trip::kPassengers), sb::int64(true)}};
  outputs.push_back({kOutRows, "rows", sb::int64(false)});
  outputs.push_back({kOutRows + 1, "passengers", sb::int64(true)});
  if (full) {
    aggregates.push_back({AggKind::COUNT_VALID, b.field_in(joined, trip::kId), sb::int64(false)});
    aggregates.push_back({AggKind::AVG, b.field_in(joined, trip::kFare), sb::numeric(true)});
    aggregates.push_back({AggKind::AVG, b.field_in(joined, trip::kTip), sb::float64(true)});
    aggregates.push_back({AggKind::MIN, b.field_in(joined, trip::kFare), sb::decimal(15, 2, true)});
    aggregates.push_back({AggKind::MAX, b.field_in(joined, trip::kVendor), sb::text(true)});
    outputs.push_back({kOutRows + 2, "trips", sb::int64(false)});
    outputs.push_back({kOutRows + 3, "avg_fare", sb::numeric(true)});
    outputs.push_back({kOutRows + 4, "avg_tip", sb::float64(true)});
    outputs.push_back({kOutRows + 5, "min_fare", sb::decimal(15, 2, true)});
    outputs.push_back({kOutRows + 6, "max_vendor", sb::text(true)});
    aggregates.push_back({AggKind::AVG, b.field_in(joined, kWait), sb::duration_us(true)});
    aggregates.push_back({AggKind::MIN, b.field_in(joined, kFee), sb::float64(true)});
    aggregates.push_back({AggKind::MAX, b.field_in(joined, kFee), sb::float64(true)});
    aggregates.push_back({AggKind::AVG, b.field_in(joined, kHuge), sb::numeric(true)});
    aggregates.push_back({AggKind::MIN, b.field_in(joined, kHuge), sb::decimal(18, 17, true)});
    aggregates.push_back({AggKind::SUM, b.field_in(joined, kHuge), sb::decimal(38, 17, true)});
    outputs.push_back({kOutRows + 7, "avg_wait", sb::duration_us(true)});
    outputs.push_back({kOutRows + 8, "min_fee", sb::float64(true)});
    outputs.push_back({kOutRows + 9, "max_fee", sb::float64(true)});
    outputs.push_back({kOutRows + 10, "avg_huge", sb::numeric(true)});
    outputs.push_back({kOutRows + 11, "min_huge", sb::decimal(18, 17, true)});
    outputs.push_back({kOutRows + 12, "sum_huge", sb::decimal(38, 17, true)});
  }
  if (float_sums) {
    aggregates.push_back({AggKind::SUM, b.field_in(joined, trip::kTip), sb::float64(true)});
    aggregates.push_back({AggKind::SUM, b.field_in(joined, kFee), sb::float64(true)});
    outputs.push_back({kOutRows + 13, "sum_tip", sb::float64(true)});
    outputs.push_back({kOutRows + 14, "sum_fee", sb::float64(true)});
  }
  b.result(b.aggregate(joined, keys, aggregates, outputs));
}

// READ trip (id, vendor, tip, fee), AGGREGATE by vendor: COUNT(*), ORDERED
// AVG(tip) (input order), AVG(fee) (exact digit bins) and MAX(fee).
void build_ordered(StageProgramBuilder& b) {
  auto fields = sb::trip_fields({trip::kId, trip::kVendor, trip::kTip});
  fields.push_back({kFee, "fee", sb::float64(true)});
  auto const trips = b.read(sb::kTrip, sb::kTripRows, fields);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  b.result(b.aggregate(
      trips, {b.field_in(trips, trip::kVendor)},
      {{AggKind::COUNT_ROWS, 0, sb::int64(false)},
       {AggKind::AVG_ORDERED, b.field_in(trips, trip::kTip), sb::float64(true)},
       {AggKind::AVG, b.field_in(trips, kFee), sb::float64(true)},
       {AggKind::MAX, b.field_in(trips, kFee), sb::float64(true)}},
      {{kOutKey, "vendor", sb::text(true)},
       {kOutRows, "rows", sb::int64(false)},
       {kOutRows + 1, "ordered_tip", sb::float64(true)},
       {kOutRows + 2, "avg_fee", sb::float64(true)},
       {kOutRows + 3, "max_fee", sb::float64(true)}}));
}

// READ trip (id, vendor, tip, fee, bucket, band, amount, swing), AGGREGATE
// by `keys` (none: keyless): COUNT(*), ORDERED AVG(swing), ORDERED AVG(tip)
// and AVG(fee).
void build_ordered_keys(StageProgramBuilder& b, std::vector<std::uint32_t> const& keys) {
  auto fields = sb::trip_fields({trip::kId, trip::kVendor, trip::kTip});
  fields.push_back({kFee, "fee", sb::float64(true)});
  fields.push_back({kBucket, "bucket", sb::int64(true)});
  fields.push_back({kBand, "band", sb::float64(true)});
  fields.push_back({kAmount, "amount", sb::numeric(true)});
  fields.push_back({kSwing, "swing", sb::float64(true)});
  auto const trips = b.read(sb::kTrip, sb::kTripRows, fields);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE,
                keys.empty() ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR : CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  std::vector<std::uint64_t> key_fields;
  std::vector<sb::FieldSpec> outputs;
  for (std::size_t i = 0; i < keys.size(); ++i) {
    key_fields.push_back(b.field_in(trips, keys[i]));
    outputs.push_back({static_cast<std::uint32_t>(960 + i), "key" + std::to_string(i),
                       b.occurrence_type(key_fields.back())});
  }
  outputs.push_back({kOutRows, "rows", sb::int64(false)});
  outputs.push_back({kOutRows + 1, "ordered_swing", sb::float64(true)});
  outputs.push_back({kOutRows + 2, "ordered_tip", sb::float64(true)});
  outputs.push_back({kOutRows + 3, "avg_fee", sb::float64(true)});
  b.result(b.aggregate(
      trips, key_fields,
      {{AggKind::COUNT_ROWS, 0, sb::int64(false)},
       {AggKind::AVG_ORDERED, b.field_in(trips, kSwing), sb::float64(true)},
       {AggKind::AVG_ORDERED, b.field_in(trips, trip::kTip), sb::float64(true)},
       {AggKind::AVG, b.field_in(trips, kFee), sb::float64(true)}},
      outputs));
}

::cudf::data_type fare_type() { return ::cudf::data_type{::cudf::type_id::DECIMAL64, -2}; }
::cudf::data_type huge_type() { return ::cudf::data_type{::cudf::type_id::DECIMAL64, -17}; }

// `rows` in ascending order of every column, NULLs first.
std::unique_ptr<::cudf::table> sorted_rows(Device& d, ::cudf::table_view rows) {
  auto const order = cugeo::geometry::cudf::detail::cudf_compat::sorted_order(rows, {}, {}, d.stream(),
                                                                     d.mr(), d.mr());
  return cugeo::geometry::cudf::detail::cudf_compat::gather(rows, order->view(),
                                                   ::cudf::out_of_bounds_policy::DONT_CHECK,
                                                   ::cudf::negative_index_policy::NOT_ALLOWED,
                                                   d.stream(), d.mr(), d.mr());
}

// Whether two finalized frames hold the same rows (sorted by every column;
// Float64 compared bitwise, NULL equal to NULL).
bool same_groups(Device& d, stage::Frame const& a, stage::Frame const& b) {
  if (a.rows != b.rows || a.columns.size() != b.columns.size()) return false;
  auto const sorted = [&](stage::Frame const& frame) {
    std::vector<::cudf::column_view> views;
    for (auto const& column : frame.columns) {
      auto view = column.view;
      if (view.type().id() == ::cudf::type_id::FLOAT64) {
        view = ::cudf::bit_cast(view, ::cudf::data_type{::cudf::type_id::INT64});
      }
      views.push_back(view);
    }
    return sorted_rows(d, ::cudf::table_view{views});
  };
  auto const x = sorted(a);
  auto const y = sorted(b);
  for (::cudf::size_type c = 0; c < x->num_columns(); ++c) {
    auto equal = ::cudf::binary_operation(x->view().column(c), y->view().column(c),
                                        ::cudf::binary_operator::NULL_EQUALS,
                                        ::cudf::data_type{::cudf::type_id::BOOL8}, d.stream(), d.mr());
    auto all = ::cudf::reduce(equal->view(), *::cudf::make_all_aggregation<::cudf::reduce_aggregation>(),
                            ::cudf::data_type{::cudf::type_id::BOOL8}, d.stream(), d.mr());
    if (!static_cast<::cudf::numeric_scalar<bool> const&>(*all).value(d.stream())) return false;
  }
  return true;
}

// The program's plan and an Env over it (the builder owns the descriptor
// bytes the plan views).
struct Fixture final {
  StageProgramBuilder builder;
  cugeo_geometry_cudf_program_desc const& descriptor;
  stage::StagePlan plan;
  cugeo::geometry::cudf::detail::ProgramExecutionSchema schema;
  stage::Env env;
  std::size_t aggregate{};

  static cugeo_geometry_cudf_program_desc const& program(StageProgramBuilder& b,
                                           std::optional<std::uint32_t> key, bool full,
                                           bool float_sums) {
    build(b, key, full, float_sums);
    return b.finish();
  }
  static cugeo_geometry_cudf_program_desc const& ordered_program(StageProgramBuilder& b) {
    build_ordered(b);
    return b.finish();
  }
  struct Ordered final {};
  static cugeo_geometry_cudf_program_desc const& ordered_keys_program(StageProgramBuilder& b,
                                                        std::vector<std::uint32_t> const& keys) {
    build_ordered_keys(b, keys);
    return b.finish();
  }
  // The keyed ORDERED program (build_ordered_keys).
  struct OrderedKeys final {
    std::vector<std::uint32_t> keys;
  };
  // Env is an aggregate; the test sets only the fields it uses (no SDK
  // context: the entry under test makes no spatial call).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  Fixture(Device& d, std::optional<std::uint32_t> key, bool full, bool float_sums = false)
      : descriptor{program(builder, key, full, float_sums)},
        plan{descriptor},
        schema{std::pmr::new_delete_resource(), descriptor},
        env{plan, schema, d.stream(), d.mr(),
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}} {
    find_aggregate();
  }
  Fixture(Device& d, Ordered)
      : descriptor{ordered_program(builder)},
        plan{descriptor},
        schema{std::pmr::new_delete_resource(), descriptor},
        env{plan, schema, d.stream(), d.mr(),
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}} {
    find_aggregate();
  }
  Fixture(Device& d, OrderedKeys const& keys)
      : descriptor{ordered_keys_program(builder, keys.keys)},
        plan{descriptor},
        schema{std::pmr::new_delete_resource(), descriptor},
        env{plan, schema, d.stream(), d.mr(),
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}} {
    find_aggregate();
  }
  void find_aggregate() {
    for (std::size_t r = 0; r < plan.relations().size(); ++r) {
      if (plan.relations()[r].kind == stage::RelKind::kAggregate) aggregate = r;
    }
  }
#pragma GCC diagnostic pop
};

}

#pragma GCC diagnostic pop
