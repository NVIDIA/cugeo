// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "live_stage_aggregate_fixture.hpp"
#pragma GCC diagnostic pop

#include "api_boundary.hpp"
#include "stage_plan/stage_exact_float8.cuh"
#include "stage_plan/stage_exact_float8.hpp"
#include "stage_plan/stage_keyed_spool.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_spool_set.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cfloat>
#include <string_view>

namespace {

// READ trip (wait), keyless AGGREGATE AVG(wait) as a microsecond Duration.
struct IntervalFixture final {
  StageProgramBuilder builder;
  cugeo_geometry_cudf_program_desc const& descriptor;
  stage::StagePlan plan;
  cugeo::geometry::cudf::detail::ProgramExecutionSchema schema;
  stage::Env env;
  std::size_t aggregate{};

  static cugeo_geometry_cudf_program_desc const& program(StageProgramBuilder& b) {
    auto const input =
        b.read(sb::kTrip, sb::kTripRows, {{kWait, "wait", sb::duration_us(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    b.result(b.aggregate(input, {},
                         {{AggKind::AVG, b.field_in(input, kWait), sb::duration_us(true)}},
                         {{kOutRows, "avg_wait", sb::duration_us(true)}}));
    return b.finish();
  }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  explicit IntervalFixture(Device& d)
      : descriptor{program(builder)},
        plan{descriptor},
        schema{std::pmr::new_delete_resource(), descriptor},
        env{plan, schema, d.stream(), d.mr(),
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}} {
    for (std::size_t r = 0; r < plan.relations().size(); ++r) {
      if (plan.relations()[r].kind == stage::RelKind::kAggregate) aggregate = r;
    }
  }
#pragma GCC diagnostic pop
};

// 9e18 microseconds is about 104,166,666 days; PostgreSQL's interval AVG
// accumulates whole days in an int32, so 25 of them overflow it although each
// value, and their average, is a representable interval.
constexpr std::int64_t kDuration = 9'000'000'000'000'000'000;

enum class Want { kAverage, kNull, kOutOfRange };

void run_case(Device& d, char const* name, std::size_t rows, bool rowwise, bool nulls, Want want) {
  IntervalFixture f{d};
  stage::AggregateState state{f.plan, f.aggregate};
  auto const chunk = rowwise ? std::size_t{1} : rows;
  for (std::size_t first = 0; first < rows; first += chunk) {
    std::vector<std::optional<std::int64_t>> values(
        std::min(chunk, rows - first),
        nulls ? std::nullopt : std::optional<std::int64_t>{kDuration});
    stage::Frame frame;
    frame.rows = static_cast<::cudf::size_type>(values.size());
    frame.columns.push_back(value(
        fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::DURATION_MICROSECONDS}, values)));
    frame.row_ids = stage::dense_row_ids(f.env, first, frame.rows);
    frame.dense_first = first;
    state.accumulate(f.env, frame);
  }
  ++g_checks;
  try {
    auto const result = state.finish(f.env);
    CHECK(want != Want::kOutOfRange, "[%s rowwise %d] want interval out of range", name,
          rowwise);
    CHECK(result.rows == 1 && result.columns.size() == 1, "[%s rowwise %d] one row", name,
          rowwise);
    auto const output = result.columns.front().view;
    if (want == Want::kNull) {
      CHECK(output.null_count() == 1, "[%s rowwise %d] all-NULL AVG is NULL", name, rowwise);
      return;
    }
    std::int64_t average{};
    CHECK(cudaMemcpyAsync(&average, output.head<std::int64_t>(), sizeof(average),
                          cudaMemcpyDeviceToHost, d.raw) == cudaSuccess,
          "read AVG");
    CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "complete AVG read");
    CHECK(output.null_count() == 0 && average == kDuration, "[%s rowwise %d] AVG %lld", name,
          rowwise, static_cast<long long>(average));
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    CHECK(want == Want::kOutOfRange && error.status() == CUGEO_GEOMETRY_CUDF_DATETIME_VALUE_OUT_OF_RANGE &&
              std::string_view{error.what()} == "interval out of range",
          "[%s rowwise %d] status %d: %s", name, rowwise, error.status(), error.what());
  }
}

// READ trip (id, fee), AGGREGATE SUM(fee) GROUP BY id.
struct SumFixture final {
  StageProgramBuilder builder;
  cugeo_geometry_cudf_program_desc const& descriptor;
  stage::StagePlan plan;
  cugeo::geometry::cudf::detail::ProgramExecutionSchema schema;
  stage::Env env;
  std::size_t aggregate{};

  static cugeo_geometry_cudf_program_desc const& program(StageProgramBuilder& b) {
    auto fields = sb::trip_fields({trip::kId});
    fields.push_back({kFee, "fee", sb::float64(true)});
    auto const input = b.read(sb::kTrip, sb::kTripRows, fields);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(input, {b.field_in(input, trip::kId)},
                         {{AggKind::SUM, b.field_in(input, kFee), sb::float64(true)}},
                         {{kOutKey, "id", sb::int64(false)},
                          {kOutRows, "sum_fee", sb::float64(true)}}));
    return b.finish();
  }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  explicit SumFixture(Device& d)
      : descriptor{program(builder)},
        plan{descriptor},
        schema{std::pmr::new_delete_resource(), descriptor},
        env{plan, schema, d.stream(), d.mr(),
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}} {
    for (std::size_t r = 0; r < plan.relations().size(); ++r) {
      if (plan.relations()[r].kind == stage::RelKind::kAggregate) aggregate = r;
    }
  }
#pragma GCC diagnostic pop
};

// SUM(fee) GROUP BY id over 64 groups in four resident ranges, finished one
// range at a time; one group's sum overflows Float64. The finish raises
// PostgreSQL's 22003 with the later ranges still resident, and nothing
// spills or runs again.
void sum_overflow_does_not_spill(Device& d) {
  SumFixture f{d};
  stage::StageRuntimeTestHooks hooks;
  hooks.hull_partition_bits = 2;
  hooks.hull_finish_ranges = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  constexpr std::int64_t kGroups = 64;
  for (int frame = 0; frame < 2; ++frame) {
    std::vector<std::optional<std::int64_t>> ids;
    std::vector<std::optional<double>> fees;
    for (std::int64_t id = 0; id < kGroups; ++id) {
      ids.emplace_back(id);
      fees.emplace_back(id == 7 ? DBL_MAX : static_cast<double>(id));
    }
    stage::Frame input;
    input.rows = static_cast<::cudf::size_type>(ids.size());
    input.columns.push_back(value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids)));
    input.columns.push_back(value(fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, fees)));
    input.row_ids = stage::dense_row_ids(f.env, frame * kGroups, input.rows);
    input.dense_first = static_cast<std::uint64_t>(frame * kGroups);
    state.accumulate(f.env, input);
  }
  cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  std::string message;
  try {
    (void)state.finish(f.env);
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    status = error.status();
    message = error.what();
  }
  stage::set_stage_runtime_test_hooks(nullptr);
  auto const& hull = f.env.hull;
  ++g_checks;
  CHECK(status == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE && message == "value out of range: overflow",
        "[sum_overflow] status %d: %s", status, message.c_str());
  ++g_checks;
  CHECK(hull.partition_bits != 0, "[sum_overflow] the state is partitioned");
  ++g_checks;
  CHECK(hull.room_retries == 0 && hull.spilled_rows == 0 && hull.group_splits == 0,
        "[sum_overflow] room retries %llu, spilled rows %llu, group splits %llu",
        static_cast<unsigned long long>(hull.room_retries),
        static_cast<unsigned long long>(hull.spilled_rows),
        static_cast<unsigned long long>(hull.group_splits));
}

// SUM(fee) GROUP BY id over 64 groups of two values each, in four resident
// ranges finished one range at a time.
struct PartitionedSum final {
  cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  std::string message;
  ::cudf::size_type rows{};
  stage::Env::Hulls hull{};
};
PartitionedSum partitioned_sum(Device& d, ::cudf::size_type frame_row_bound) {
  SumFixture f{d};
  stage::StageRuntimeTestHooks hooks;
  hooks.hull_partition_bits = 2;
  hooks.hull_finish_ranges = 1;
  hooks.frame_row_bound = frame_row_bound;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  constexpr std::int64_t kGroups = 64;
  for (int frame = 0; frame < 2; ++frame) {
    std::vector<std::optional<std::int64_t>> ids;
    std::vector<std::optional<double>> fees;
    for (std::int64_t id = 0; id < kGroups; ++id) {
      ids.emplace_back(id);
      fees.emplace_back(static_cast<double>(id));
    }
    stage::Frame input;
    input.rows = static_cast<::cudf::size_type>(ids.size());
    input.columns.push_back(value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids)));
    input.columns.push_back(value(fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, fees)));
    input.row_ids = stage::dense_row_ids(f.env, frame * kGroups, input.rows);
    input.dense_first = static_cast<std::uint64_t>(frame * kGroups);
    state.accumulate(f.env, input);
  }
  PartitionedSum out;
  try {
    out.rows = state.finish(f.env).rows;
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    out.status = error.status();
    out.message = error.what();
  }
  stage::set_stage_runtime_test_hooks(nullptr);
  out.hull = f.env.hull;
  return out;
}

void expect_unretried(char const* name, PartitionedSum const& run) {
  ++g_checks;
  CHECK(run.hull.partition_bits != 0, "[%s] the state is partitioned", name);
  ++g_checks;
  CHECK(run.hull.room_retries == 0 && run.hull.spilled_rows == 0 && run.hull.group_splits == 0,
        "[%s] room retries %llu, spilled rows %llu, group splits %llu", name,
        static_cast<unsigned long long>(run.hull.room_retries),
        static_cast<unsigned long long>(run.hull.spilled_rows),
        static_cast<unsigned long long>(run.hull.group_splits));
}

// Groups of two values past a bound of one: the finish refuses the first
// range it finalizes, with the later ranges resident and nothing retried.
void value_limit_in_finish(Device& d) {
  stage::set_exact_float8_max_values(1);
  auto const run = partitioned_sum(d, 0);
  stage::set_exact_float8_max_values(0);
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED &&
            run.message == "Float8 SUM/AVG group exceeds 2^42 values",
        "[value_limit_finish] status %d: %s", run.status, run.message.c_str());
  expect_unretried("value_limit_finish", run);
}

// 64 output groups: a frame row bound of 64 holds them, 63 refuses the
// concatenated output relation as a value limit, not as an extent a smaller
// partition could fit.
void output_rows_in_finish(Device& d) {
  auto const fits = partitioned_sum(d, 64);
  ++g_checks;
  CHECK(fits.status == CUGEO_GEOMETRY_CUDF_SUCCESS && fits.rows == 64, "[output_rows_fit] status %d: %s",
        fits.status, fits.message.c_str());
  auto const run = partitioned_sum(d, 63);
  ++g_checks;
  CHECK(run.status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED && run.message == "stage frame concatenation rows",
        "[output_rows] status %d: %s", run.status, run.message.c_str());
  expect_unretried("output_rows", run);
}

// A with_room step that finalizes an exact Float64 SUM group of 2^42 + 1
// values, beside resident spooled state: it runs once and the state stays
// resident.
void value_limit_does_not_spill(Device& d) {
  SumFixture f{d};
  stage::KeyedSpool spool{1};
  std::vector<std::optional<std::int64_t>> keys;
  for (std::int64_t key = 0; key < 4096; ++key) keys.emplace_back(key);
  std::vector<ColumnPtr> columns;
  columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, keys));
  spool.add(f.env, std::make_unique<::cudf::table>(std::move(columns)));
  auto const resident = spool.resident_bytes();
  stage::SpoolSet set{{&spool}, 4};
  auto const counts = fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64},
                                          {stage::kExactFloat8MaxValues + 1});
  auto const labels = ::cudf::make_empty_column(::cudf::type_id::INT32);
  std::vector<ColumnPtr> digit_columns;
  digit_columns.push_back(::cudf::make_empty_column(::cudf::type_id::INT32));
  digit_columns.push_back(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::DECIMAL128, 0}));
  ::cudf::table const digits{std::move(digit_columns)};
  int runs = 0;
  cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  try {
    set.with_room(f.env, [&] {
      ++runs;
      return stage::finalize_exact_float8(labels->view(), digits.view(), counts->view(), false,
                                          d.stream(), d.mr());
    });
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    status = error.status();
  }
  auto const& hull = f.env.hull;
  ++g_checks;
  CHECK(status == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, "[value_limit] status %d", status);
  ++g_checks;
  CHECK(runs == 1 && hull.room_retries == 0 && hull.spilled_rows == 0 &&
            spool.resident_bytes() == resident && resident != 0,
        "[value_limit] runs %d, room retries %llu, spilled rows %llu, resident %llu of %llu",
        runs, static_cast<unsigned long long>(hull.room_retries),
        static_cast<unsigned long long>(hull.spilled_rows),
        static_cast<unsigned long long>(spool.resident_bytes()),
        static_cast<unsigned long long>(resident));
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  Device device;
  for (bool const rowwise : {false, true}) {
    run_case(device, "one_large", 1, rowwise, false, Want::kAverage);
    run_case(device, "day_sum_overflow", 25, rowwise, false, Want::kOutOfRange);
    run_case(device, "all_null", 25, rowwise, true, Want::kNull);
  }
  sum_overflow_does_not_spill(device);
  value_limit_does_not_spill(device);
  value_limit_in_finish(device);
  output_rows_in_finish(device);
  std::printf("value-domain status: %d checks PASS\n", g_checks);
  return 0;
}
