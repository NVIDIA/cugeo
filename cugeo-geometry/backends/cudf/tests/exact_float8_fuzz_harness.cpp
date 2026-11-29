// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// File-driven harness of the generic AGGREGATE's exact Float8 SUM/AVG
// (TOLERANCE contract), graded by tests/exact_float8_fuzz.py.
//
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#pragma GCC diagnostic pop

#include "api_boundary.hpp"
#include "program_execution_schema.hpp"
#include "stage_plan/stage_aggregate.hpp"
#include "stage_plan/stage_exact_float8.cuh"
#include "stage_plan/stage_exact_float8.hpp"
#include "stage_plan/stage_kernels.hpp"
#include "support/host_io.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <memory_resource>
#include <random>
#include <cstdio>
#include <string>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::test::download;
using ColumnPtr = std::unique_ptr<::cudf::column>;
using Partial = stage::AggregateState::PartialRole;
using OptF = std::optional<double>;

constexpr std::uint32_t kValue = 46;  // a nullable Float64 trip field
double const kNaN = std::numeric_limits<double>::quiet_NaN();
double const kInf = std::numeric_limits<double>::infinity();
double const kMax = std::numeric_limits<double>::max();
double const kTiny = std::numeric_limits<double>::denorm_min();

struct Device final {
  cudaStream_t raw{};
  rmm::mr::cuda_memory_resource resource;
  Device() { CHECK(cudaStreamCreate(&raw) == cudaSuccess, "stream"); }
  ~Device() { (void)cudaStreamDestroy(raw); }
  ::cuda::stream_ref stream() const { return ::cuda::stream_ref{raw}; }
  rmm::device_async_resource_ref mr() { return rmm::device_async_resource_ref{resource}; }
};

template <class T>
ColumnPtr fixed(Device& d, ::cudf::data_type type, std::vector<std::optional<T>> const& values) {
  auto const rows = static_cast<::cudf::size_type>(values.size());
  auto column = ::cudf::make_fixed_width_column(type, rows, ::cudf::mask_state::UNALLOCATED,
                                              d.stream(), d.mr());
  std::vector<T> host(values.size());
  std::vector<std::uint8_t> valid(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    host[i] = values[i].value_or(T{});
    valid[i] = values[i].has_value() ? 1 : 0;
  }
  if (!host.empty()) {
    CHECK(cudaMemcpyAsync(column->mutable_view().head<T>(), host.data(), host.size() * sizeof(T),
                          cudaMemcpyHostToDevice, d.raw) == cudaSuccess,
          "upload values");
  }
  if (std::find(valid.begin(), valid.end(), 0) != valid.end()) {
    auto flags = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::BOOL8}, rows,
                                           ::cudf::mask_state::UNALLOCATED, d.stream(), d.mr());
    CHECK(cudaMemcpyAsync(flags->mutable_view().head<std::uint8_t>(), valid.data(), valid.size(),
                          cudaMemcpyHostToDevice, d.raw) == cudaSuccess,
          "upload validity");
    auto [mask, nulls] = ::cudf::bools_to_mask(flags->view(), d.stream(), d.mr());
    column->set_null_mask(std::move(*mask), nulls);
  }
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "upload");
  return column;
}

stage::Column value(ColumnPtr column) {
  stage::Column out;
  out.kind = stage::Column::Kind::kValue;
  out.owned = std::shared_ptr<::cudf::column>(column.release());
  out.view = out.owned->view();
  return out;
}

// READ trip (id, value) -> AGGREGATE [by id] COUNT(value), SUM(value),
// AVG(value).
void build(StageProgramBuilder& b, bool keyless) {
  auto fields = sb::trip_fields({trip::kId});
  fields.push_back({kValue, "value", sb::float64(true)});
  auto const trips = b.read(sb::kTrip, sb::kTripRows, fields);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const v = b.field_in(trips, kValue);
  std::vector<sb::AggSpec> aggregates{{AggKind::COUNT_VALID, v, sb::int64(false)},
                                      {AggKind::SUM, v, sb::float64(true)},
                                      {AggKind::AVG, v, sb::float64(true)}};
  std::vector<sb::FieldSpec> outputs;
  std::vector<std::uint64_t> keys;
  if (!keyless) {
    keys.push_back(b.field_in(trips, trip::kId));
    outputs.push_back({980, "id", sb::int64(false)});
  }
  outputs.push_back({981, "n", sb::int64(false)});
  outputs.push_back({982, "total", sb::float64(true)});
  outputs.push_back({983, "mean", sb::float64(true)});
  b.result(b.aggregate(trips, keys, aggregates, outputs));
}

struct Fixture final {
  StageProgramBuilder builder;
  cugeo_geometry_cudf_program_desc const& descriptor;
  stage::StagePlan plan;
  cugeo::geometry::cudf::detail::ProgramExecutionSchema schema;
  stage::Env env;
  std::size_t aggregate{};

  static cugeo_geometry_cudf_program_desc const& program(StageProgramBuilder& b, bool keyless) {
    build(b, keyless);
    return b.finish();
  }
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  Fixture(Device& d, bool keyless)
      : descriptor{program(builder, keyless)},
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

struct Row final {
  std::int64_t key;
  OptF value;
};

stage::Frame frame_of(Device& d, stage::Env& env, std::vector<Row> const& rows) {
  std::vector<std::optional<std::int64_t>> keys;
  std::vector<OptF> values;
  for (auto const& row : rows) {
    keys.push_back(row.key);
    values.push_back(row.value);
  }
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(rows.size());
  frame.columns.push_back(value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, keys)));
  frame.columns.push_back(value(fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, values)));
  frame.row_ids = stage::dense_row_ids(env, 0, frame.rows);
  frame.dense_first = 0;
  return frame;
}

struct Result final {
  std::vector<std::int64_t> keys;
  std::vector<std::int64_t> counts;
  std::vector<std::uint64_t> sums;      // bits; NULL as kNullBits
  std::vector<std::uint64_t> averages;
};
constexpr std::uint64_t kNullBits = 0x7ff4dead0000beefULL;

std::vector<std::uint64_t> bits_with_nulls(Device& d, ::cudf::column_view view) {
  auto const values = download<std::uint64_t>(view.data<std::uint64_t>(), view.size(), d.raw);
  std::vector<std::uint64_t> out(values);
  if (view.nullable() && view.size() != 0) {
    std::vector<::cudf::bitmask_type> mask(
        static_cast<std::size_t>(::cudf::num_bitmask_words(view.size() + view.offset())));
    CHECK(cudaMemcpy(mask.data(), view.null_mask(), mask.size() * sizeof(mask[0]),
                     cudaMemcpyDeviceToHost) == cudaSuccess,
          "download mask");
    for (std::size_t i = 0; i < out.size(); ++i) {
      auto const bit = i + static_cast<std::size_t>(view.offset());
      if (((mask[bit / 32] >> (bit % 32)) & 1U) == 0) out[i] = kNullBits;
    }
  }
  return out;
}

Result collect(Device& d, stage::Frame const& frame, bool keyless) {
  Result r;
  auto const offset = keyless ? 0 : 1;
  auto const& key_view = frame.columns[0].view;
  auto const& count_view = frame.columns[offset].view;
  auto const keys =
      keyless ? std::vector<std::int64_t>(static_cast<std::size_t>(frame.rows), 0)
              : download<std::int64_t>(key_view.data<std::int64_t>(), key_view.size(), d.raw);
  auto const counts =
      download<std::int64_t>(count_view.data<std::int64_t>(), count_view.size(), d.raw);
  auto const sums = bits_with_nulls(d, frame.columns[offset + 1].view);
  auto const averages = bits_with_nulls(d, frame.columns[offset + 2].view);
  std::vector<std::size_t> order(keys.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](auto a, auto b) { return keys[a] < keys[b]; });
  for (auto const i : order) {
    r.keys.push_back(keys[i]);
    r.counts.push_back(counts[i]);
    r.sums.push_back(sums[i]);
    r.averages.push_back(averages[i]);
  }
  return r;
}

// Feeds `rows` in frames of the given sizes (the last frame takes the rest).
Result run_chunks(Device& d, bool keyless, std::vector<Row> const& rows,
                  std::vector<std::size_t> const& sizes) {
  Fixture f{d, keyless};
  stage::AggregateState state{f.plan, f.aggregate};
  std::size_t begin = 0;
  for (std::size_t i = 0; begin < rows.size(); ++i) {
    auto const size = i < sizes.size() ? sizes[i] : rows.size() - begin;
    auto const end = std::min(rows.size(), begin + size);
    state.accumulate(f.env, frame_of(d, f.env, {rows.begin() + begin, rows.begin() + end}));
    begin = end;
  }
  return collect(d, state.finish(f.env), keyless);
}

// Every value as its own partial row (merge_partials), in `calls` calls.
Result run_partials(Device& d, std::vector<Row> const& rows, std::size_t calls) {
  Fixture f{d, false};
  stage::AggregateState state{f.plan, f.aggregate};
  auto const layout = state.partial_layout();
  CHECK(layout.size() == 7 && layout[0].role == Partial::kCount &&
            layout[1].role == Partial::kSumCount && layout[2].role == Partial::kFloatBin &&
            layout[3].role == Partial::kFloatDigit &&
            layout[3].type == ::cudf::data_type(::cudf::type_id::DECIMAL128, 0) &&
            layout[4].role == Partial::kSumCount && layout[5].role == Partial::kFloatBin,
        "partial layout");
  auto const per_call = (rows.size() + calls - 1) / calls;
  for (std::size_t begin = 0; begin < rows.size(); begin += per_call) {
    auto const end = std::min(rows.size(), begin + per_call);
    std::vector<std::optional<std::int64_t>> keys;
    std::vector<std::optional<std::int64_t>> counts;
    std::vector<std::optional<std::int32_t>> bins;
    std::vector<std::optional<__int128_t>> digits;
    for (auto i = begin; i < end; ++i) {
      keys.push_back(rows[i].key);
      stage::ExactFloat8Digit digit{};
      auto const entry = rows[i].value && stage::exact_float8_digit(*rows[i].value, digit);
      counts.push_back(rows[i].value ? 1 : 0);
      bins.push_back(entry ? std::optional{digit.bin} : std::nullopt);
      digits.push_back(entry ? digit.digit : 0);
    }
    std::vector<ColumnPtr> owned;
    std::vector<::cudf::column_view> states;
    for (auto const& column : layout) {
      owned.push_back(column.role == Partial::kFloatBin ? fixed<std::int32_t>(d, column.type, bins)
                      : column.role == Partial::kFloatDigit
                          ? fixed<__int128_t>(d, column.type, digits)
                          : fixed<std::int64_t>(d, column.type, counts));
      states.push_back(owned.back()->view());
    }
    auto const key = fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, keys);
    state.merge_partials(f.env, {key->view()}, ::cudf::table_view{states});
  }
  return collect(d, state.finish(f.env), false);
}

// Usage: fuzz IN OUT VARIANT...
// IN: int64 n, int64 keys[n], double values[n], uint8 valid[n].
// VARIANT: one | chunks:<seed>:<maxsize> | partials:<calls> | presum:<calls> | keyless:<seed>
// OUT: per variant: int32 status (0 ok, else CUGEO_GEOMETRY_CUDF status), int64 groups, then
// keys, counts, sum bits, avg bits (each int64/uint64[groups]).

// Per (key, bin) digit sums (the documented producer contract), counts on the
// first row of each key.
Result run_presummed(Device& d, std::vector<Row> const& rows, std::size_t calls) {
  std::map<std::pair<std::int64_t, std::int32_t>, __int128_t> sums;
  std::map<std::int64_t, std::int64_t> counts;
  for (auto const& row : rows) {
    if (!row.value) { counts[row.key] += 0; continue; }
    ++counts[row.key];
    stage::ExactFloat8Digit digit{};
    if (stage::exact_float8_digit(*row.value, digit)) sums[{row.key, digit.bin}] += digit.digit;
  }
  struct P { std::int64_t key; std::int64_t count; std::optional<std::int32_t> bin; __int128_t digit; };
  std::vector<P> parts;
  for (auto const& [key, count] : counts) parts.push_back({key, count, std::nullopt, 0});
  for (auto const& [kb, digit] : sums) parts.push_back({kb.first, 0, kb.second, digit});
  std::mt19937_64 rng{calls};
  std::shuffle(parts.begin(), parts.end(), rng);
  Fixture f{d, false};
  stage::AggregateState state{f.plan, f.aggregate};
  auto const layout = state.partial_layout();
  auto const per_call = (parts.size() + calls - 1) / calls;
  for (std::size_t begin = 0; begin < parts.size(); begin += per_call) {
    auto const end = std::min(parts.size(), begin + per_call);
    std::vector<std::optional<std::int64_t>> keys, cnt;
    std::vector<std::optional<std::int32_t>> bins;
    std::vector<std::optional<__int128_t>> digits;
    for (auto i = begin; i < end; ++i) {
      keys.push_back(parts[i].key);
      cnt.push_back(parts[i].count);
      bins.push_back(parts[i].bin);
      digits.push_back(parts[i].digit);
    }
    std::vector<ColumnPtr> owned;
    std::vector<::cudf::column_view> states;
    for (auto const& column : layout) {
      owned.push_back(column.role == Partial::kFloatBin ? fixed<std::int32_t>(d, column.type, bins)
                      : column.role == Partial::kFloatDigit
                          ? fixed<__int128_t>(d, column.type, digits)
                          : fixed<std::int64_t>(d, column.type, cnt));
      states.push_back(owned.back()->view());
    }
    auto const key = fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, keys);
    state.merge_partials(f.env, {key->view()}, ::cudf::table_view{states});
  }
  return collect(d, state.finish(f.env), false);
}

}

int main(int argc, char** argv) {
  CHECK(argc >= 4, "usage");
  cuda_check(cuInit(0));
  Context context;
  Device d;
  std::FILE* in = std::fopen(argv[1], "rb");
  CHECK(in != nullptr, "open in");
  std::int64_t n{};
  CHECK(std::fread(&n, 8, 1, in) == 1, "n");
  std::vector<std::int64_t> keys(n);
  std::vector<double> values(n);
  std::vector<std::uint8_t> valid(n);
  CHECK(std::fread(keys.data(), 8, n, in) == static_cast<std::size_t>(n), "keys");
  CHECK(std::fread(values.data(), 8, n, in) == static_cast<std::size_t>(n), "values");
  CHECK(std::fread(valid.data(), 1, n, in) == static_cast<std::size_t>(n), "valid");
  std::fclose(in);
  std::vector<Row> rows(n);
  for (std::int64_t i = 0; i < n; ++i) {
    rows[i] = {keys[i], valid[i] ? OptF{values[i]} : std::nullopt};
  }
  std::FILE* out = std::fopen(argv[2], "wb");
  for (int a = 3; a < argc; ++a) {
    std::string spec = argv[a];
    Result r;
    std::int32_t status = 0;
    try {
      if (spec == "one") {
        r = run_chunks(d, false, rows, {});
      } else if (spec.rfind("chunks:", 0) == 0) {
        auto const colon = spec.find(':', 7);
        std::uint64_t seed = std::stoull(spec.substr(7, colon - 7));
        std::size_t maxsize = std::stoull(spec.substr(colon + 1));
        std::mt19937_64 rng{seed};
        auto shuffled = rows;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        std::vector<std::size_t> cuts;
        std::uniform_int_distribution<std::size_t> size(1, maxsize);
        for (std::size_t total = 0; total < shuffled.size();) {
          cuts.push_back(size(rng));
          total += cuts.back();
        }
        r = run_chunks(d, false, shuffled, cuts);
      } else if (spec.rfind("partials:", 0) == 0) {
        std::mt19937_64 rng{7};
        auto shuffled = rows;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        r = run_partials(d, shuffled, std::stoull(spec.substr(9)));
      } else if (spec.rfind("presum:", 0) == 0) {
        r = run_presummed(d, rows, std::stoull(spec.substr(7)));
      } else if (spec.rfind("keyless:", 0) == 0) {
        std::mt19937_64 rng{std::stoull(spec.substr(8))};
        auto shuffled = rows;
        std::shuffle(shuffled.begin(), shuffled.end(), rng);
        r = run_chunks(d, true, shuffled, std::vector<std::size_t>(5, shuffled.size() / 7 + 1));
      } else {
        CHECK(false, "variant %s", spec.c_str());
      }
    } catch (StatusError const& error) {
      status = static_cast<std::int32_t>(error.status());
      std::fprintf(stderr, "[%s] status %d: %s\n", spec.c_str(), status, error.what());
      r = Result{};
    }
    std::int64_t groups = static_cast<std::int64_t>(r.keys.size());
    std::fwrite(&status, 4, 1, out);
    std::fwrite(&groups, 8, 1, out);
    std::fwrite(r.keys.data(), 8, groups, out);
    std::fwrite(r.counts.data(), 8, groups, out);
    std::fwrite(r.sums.data(), 8, groups, out);
    std::fwrite(r.averages.data(), 8, groups, out);
  }
  std::fclose(out);
  std::printf("fuzz harness: %d variants written\n", argc - 3);
  return 0;
}
