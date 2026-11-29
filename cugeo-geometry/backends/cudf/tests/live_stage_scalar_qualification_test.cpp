// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_support.hpp"
#include "scalar_qualification_program.hpp"

#include <tuple>

namespace {

namespace sq = cugeo::geometry::cudf::test::scalar_qualification;

cugeo_geometry_cudf_table* input(Context const& context, std::size_t first, std::size_t last) {
  std::vector<std::optional<std::int64_t>> ids, payloads;
  std::vector<std::optional<double>> values;
  for (auto row = first; row < last; ++row) {
    ids.emplace_back(row / 2);
    values.push_back(row % 5 == 0 ? std::nullopt : std::optional<double>{row / 2.0});
    payloads.push_back(row % 3 == 0 ? std::nullopt : std::optional<std::int64_t>{row / 2});
  }
  TableImport table{context, last - first};
  table.fixed(sq::kId, "id", sb::int64(false), ids);
  table.fixed(sq::kValue, "value", sb::float64(true), values);
  table.fixed(sq::kPayload, "payload", sb::int64(true), payloads);
  return table.import(sq::kInput, sq::kDomain);
}

void qualification(std::size_t rows, std::size_t chunk_rows, bool streamed,
                   std::vector<std::optional<double>> const& thresholds) {
  ContextResources resources;
  resources.maximum_rows = std::max<std::size_t>(rows, 1);
  resources.relational_device_bytes = 2 * kMiB;
  Context context{resources};
  Executor executor{context};
  TableImport scalar{context, thresholds.size()};
  scalar.fixed(sq::kThreshold, "threshold", sb::float64(true), thresholds);
  auto* provider = scalar.import(sq::kScalarInput, sq::kScalarDomain);
  auto* first = input(context, 0, std::min(rows, chunk_rows));
  Chunks chunks;
  chunks.input_id = sq::kInput;
  chunks.total_rows = rows;
  chunks.tables.resize(std::max<std::size_t>(1, (rows + chunk_rows - 1) / chunk_rows));
  chunks.tables[0] = first;
  chunks.firsts = {0};
  chunks.loader = [&](std::size_t i, std::uint64_t* begin) {
    *begin = i * chunk_rows;
    return input(context, *begin, std::min(rows, *begin + chunk_rows));
  };
  StageProgramBuilder b;
  sq::build(b);
  auto const run = executor.run(b, {{sq::kInput, first}, {sq::kScalarInput, provider}},
                                streamed ? &chunks : nullptr);
  expect_status(CUGEO_GEOMETRY_CUDF_SUCCESS, run, "resident scalar qualification");
  auto memory = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_device_memory_info);
  auto diag = diagnostic();
  CHECK(cugeo_geometry_cudf_context_get_device_memory(context.value, &memory, &diag) == CUGEO_GEOMETRY_CUDF_SUCCESS,
        "device memory accounting");
  auto const& result = *run.result;
  CHECK(result.columns.size() == 3 && result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
            !result.columns[0].nullable && result.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 &&
            result.columns[1].nullable && result.columns[2].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
            result.columns[2].nullable, "qualification schema");
  using Row = std::tuple<std::int64_t, double, std::optional<std::int64_t>>;
  std::vector<Row> expected, actual;
  for (std::size_t row = 0; row < rows; ++row) {
    if (thresholds.empty() || !thresholds[0] || row % 5 == 0 ||
        !(row / 2.0 < *thresholds[0] * 1.25)) continue;
    expected.emplace_back(row / 2, row / 2.0,
        row % 3 == 0 ? std::nullopt : std::optional<std::int64_t>{row / 2});
  }
  for (std::size_t row = 0; row < result.rows; ++row) {
    CHECK(result.columns[0].valid(row) && result.columns[1].valid(row), "qualified value validity");
    actual.emplace_back(result.columns[0].integer(row), result.columns[1].fixed<double>(row),
        result.columns[2].valid(row) ? std::optional{result.columns[2].integer(row)} : std::nullopt);
  }
  std::sort(expected.begin(), expected.end());
  std::sort(actual.begin(), actual.end());
  CHECK(actual == expected, "qualification rows, payloads, NULLs and multiplicity");
  ++g_checks;
  std::printf("scalar qualification rows=%zu chunk=%zu streamed=%d result=%zu peak_bytes=%llu\n",
              rows, chunk_rows, streamed, actual.size(), static_cast<unsigned long long>(memory.peak_bytes));
  cugeo_geometry_cudf_table_release(first);
  cugeo_geometry_cudf_table_release(provider);
}

enum class ProviderDemand { kAnd, kOr, kCase, kCoalesce };

void provider_demand(bool provider_first, ProviderDemand kind, std::size_t chunk_rows,
                     bool shared, bool required, bool guard_may_raise) {
  Context context;
  Executor executor{context};
  auto* first = input(context, 0, chunk_rows == 0 ? 13 : chunk_rows);
  Chunks chunks;
  chunks.input_id = sq::kInput;
  chunks.total_rows = 13;
  chunks.rewindable = shared;
  if (chunk_rows != 0) {
    chunks.tables.resize((13 + chunk_rows - 1) / chunk_rows);
    chunks.tables[0] = first;
    chunks.firsts = {0};
    chunks.loader = [&](std::size_t i, std::uint64_t* begin) {
      *begin = i * chunk_rows;
      return input(context, *begin, std::min<std::size_t>(13, *begin + chunk_rows));
    };
  }
  TableImport divisor{context, 1};
  divisor.fixed(2000, "divisor", sb::float64(false),
                std::vector<std::optional<double>>{0.0});
  auto* fault = divisor.import("fault", "fault_domain");
  StageProgramBuilder b;
  auto const rows = b.read(sq::kInput, sq::kDomain, sq::fields());
  auto const source = shared ? rows :
      b.read("fault", "fault_domain", {{2000, "divisor", sb::float64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const one = b.literal(sb::float64(false), true, sb::float_bits(1.0));
  auto denominator = b.field_in(source, shared ? sq::kValue : 2000);
  if (shared) denominator = b.call("core:subtract", "float64", {denominator, denominator},
                                   sb::float64(true));
  auto const divided = b.project(source,
      {b.call("core:divide", "float64_checked", {one, denominator}, sb::float64(shared))},
      {{2001, "quotient", sb::float64(shared)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  auto const summed = b.aggregate(divided, {},
      {{sb::AggKind::SUM, b.field_in(divided, 2001), sb::float64(true)}},
      {{2002, "sum", sb::float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  auto const scalar = b.scalarize(summed, {2003, "scalar", sb::float64(true)});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const joined = b.constant_join(rows, scalar);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const conjunction = kind == ProviderDemand::kAnd;
  std::uint64_t guard{};
  if (kind != ProviderDemand::kCoalesce) {
    if (guard_may_raise) {
      auto const denominator = b.call("core:add", "float64",
          {sb::to_float64(b, b.field_in(joined, sq::kId)),
           b.literal(sb::float64(false), true, sb::float_bits(1.0))}, sb::float64(false));
      auto const zero = b.literal(sb::float64(false), true, sb::float_bits(0.0));
      auto const ratio = b.call("core:divide", "float64_checked", {zero, denominator},
                                 sb::float64(false));
      guard = sb::compare(b, "core:less_than", "float64", {ratio, zero});
    } else {
      auto const zero = b.literal(sb::int64(false), true, 0);
      guard = sb::compare(b, "core:less_than", "int64", {b.field_in(joined, sq::kId), zero});
    }
    if (!conjunction) guard = sb::not_(b, guard);
    if (required) guard = sb::not_(b, guard);
  }
  auto const value = sb::compare(b, "core:less_than", "float64",
      {b.literal(sb::float64(false), true, sb::float_bits(0.0)), b.field_in(joined, 2003)});
  auto const left = provider_first ? value : guard;
  auto const right = provider_first ? guard : value;
  std::uint64_t expression{};
  switch (kind) {
    case ProviderDemand::kAnd: expression = sb::and_(b, left, right); break;
    case ProviderDemand::kOr: expression = sb::or_(b, left, right); break;
    case ProviderDemand::kCase: {
      if (provider_first) guard = sb::not_(b, guard);
      auto const safe = b.literal(sb::boolean(false), true, 1);
      expression = b.call("core:case_when", "searched_value",
          {guard, provider_first ? value : safe, provider_first ? safe : value}, sb::boolean(true));
      break;
    }
    case ProviderDemand::kCoalesce: {
      auto const safe = b.literal(sb::boolean(true), !required, 1);
      expression = b.call("core:coalesce", "coalesce_value",
          provider_first ? std::vector{value, safe} : std::vector{safe, value}, sb::boolean(true));
      break;
    }
  }
  b.result(b.project(joined,
      {b.field_in(joined, sq::kId), expression,
       b.field_in(joined, sq::kPayload)},
      {{2010, "id", sb::int64(false)}, {2011, "p", sb::boolean(true)},
       {2012, "payload", sb::int64(true)}}));
  std::vector<Input> bindings{{sq::kInput, first}};
  if (!shared) bindings.push_back({"fault", fault});
  auto const run = executor.run(b, std::move(bindings),
                                chunk_rows == 0 ? nullptr : &chunks);
  auto const label = "Scalar provider demand: first=" + std::to_string(provider_first) +
      " kind=" + std::to_string(static_cast<int>(kind)) + " chunk=" + std::to_string(chunk_rows) +
      " shared=" + std::to_string(shared) + " required=" + std::to_string(required) +
      " guard_raise=" + std::to_string(guard_may_raise);
  auto const fails = required || (kind == ProviderDemand::kCoalesce && provider_first);
  expect_status(fails ? CUGEO_GEOMETRY_CUDF_DIVISION_BY_ZERO : CUGEO_GEOMETRY_CUDF_SUCCESS, run, label.c_str());
  if (!fails) {
    auto const& result = *run.result;
    using Row = std::tuple<std::int64_t, bool, std::optional<std::int64_t>>;
    std::vector<Row> expected, actual;
    for (std::size_t row = 0; row < 13; ++row) {
      expected.emplace_back(row / 2, !conjunction,
          row % 3 == 0 ? std::nullopt : std::optional<std::int64_t>{row / 2});
    }
    CHECK(result.columns.size() == 3 && result.columns[0].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
          result.columns[1].logical == CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN && result.columns[2].logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64 &&
          !result.columns[0].nullable && result.columns[1].nullable && result.columns[2].nullable,
          "scalar provider demand schema");
    for (std::size_t row = 0; row < result.rows; ++row) {
      CHECK(result.columns[0].valid(row) && result.columns[1].valid(row), "decided Boolean validity");
      actual.emplace_back(result.columns[0].integer(row), result.columns[1].fixed<std::uint8_t>(row) != 0,
          result.columns[2].valid(row) ? std::optional{result.columns[2].integer(row)} : std::nullopt);
    }
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    CHECK(actual == expected, "scalar provider rows, values, NULLs and multiplicity");
  }
  ++g_checks;
  cugeo_geometry_cudf_table_release(first);
  cugeo_geometry_cudf_table_release(fault);
}

}

int main() {
  cuda_check(cuInit(0));
  for (auto const first : {false, true}) {
    for (auto const kind : {ProviderDemand::kAnd, ProviderDemand::kOr,
                            ProviderDemand::kCase, ProviderDemand::kCoalesce}) {
      for (auto const chunk : {0u, 1u, 7u}) {
        for (auto const shared : {false, true}) {
          for (auto const required : {false, true}) {
            for (auto const guard_may_raise : {false, true}) {
              if (kind == ProviderDemand::kCoalesce && guard_may_raise) continue;
              provider_demand(first, kind, chunk, shared, required, guard_may_raise);
            }
          }
        }
      }
    }
  }
  for (auto const& thresholds : std::vector<std::vector<std::optional<double>>>{{5.0}, {std::nullopt}, {}}) {
    qualification(13, 13, false, thresholds);
    for (auto const chunk : {1u, 3u}) qualification(13, chunk, true, thresholds);
    qualification(0, 1, true, thresholds);
  }
  for (auto const chunk : {4096u, 8192u}) {
    for (auto const count : {4u, 64u}) qualification(chunk * count, chunk, true, {5.0});
  }
  std::printf("resident scalar qualification: %d checks PASS\n", g_checks);
}
