// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The generic AGGREGATE's Float8 SUM/AVG (TOLERANCE contract) on the GPU:
// the result must be a function of each group's multiset of values only.
//
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "stage_program_builder.hpp"
#include "live_stage_support.hpp"
#pragma GCC diagnostic pop

#include "api_boundary.hpp"
#include "live_stage_exact_float8_support.hpp"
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

using exact_float8_oracle::exact_oracle;

double random_double(std::mt19937_64& rng, int min_exponent, int max_exponent) {
  std::uniform_int_distribution<int> exponent(min_exponent, max_exponent);
  std::uniform_real_distribution<double> mantissa(1.0, 2.0);
  auto const sign = (rng() & 1) != 0 ? -1.0 : 1.0;
  return sign * std::ldexp(mantissa(rng), exponent(rng));
}

// Groups by key; group 11 is group 10's multiset shuffled.
std::map<std::int64_t, std::vector<OptF>> groups(std::mt19937_64& rng) {
  std::map<std::int64_t, std::vector<OptF>> g;
  g[0] = {1e300, -1e300, 1.0, 1e-300, 3.14, kTiny, -2.5e-310, 7e22, -7e22, 0.1};
  g[1] = {1e16, 1.0, -1e16, 1.0, 1e16, -1e16, 1.0};      // cancellation: exactly 3
  g[2] = {-0.0, -0.0, std::nullopt};                      // SUM -0, AVG +0
  g[3] = {-0.0, 0.0};                                     // SUM +0
  g[4] = {1.0, kNaN, 2.0};
  g[5] = {kInf, 1.0, -5.0};
  g[6] = {kInf, -kInf};
  g[7] = {-kInf, 3.0, -kInf};
  g[8] = {std::nullopt, std::nullopt};                    // every aggregate but COUNT NULL
  g[9] = {std::nullopt, 2.5, std::nullopt, -0.5};
  for (int i = 0; i < 4000; ++i) g[10].push_back(random_double(rng, -60, 60));
  g[11] = g[10];
  std::shuffle(g[11].begin(), g[11].end(), rng);
  g[12] = {9007199254740992.0, 1.0};                       // 2^53 + 1: tie to even -> 2^53
  g[13] = {9007199254740992.0, 1.0, std::ldexp(1.0, -60)}; // sticky: 2^53 + 2
  g[14] = {9007199254740992.0, 3.0};                       // 2^53 + 3: tie up -> 2^53 + 4
  g[15] = {kTiny, kTiny, -kTiny * 5, std::ldexp(1.0, -1022)};
  g[16] = {-1.0, kTiny};                                   // negative with a far low digit
  g[17] = {kTiny, kTiny};                                  // two smallest subnormals: exactly 2^-1073
  g[18] = {kMax, std::ldexp(1.0, 969)};                    // below the half-way: DBL_MAX
  g[19] = {1e308, -1e308, 1e-308, -1e-308};                // exactly 0 -> +0
  g[20] = {std::ldexp(1.0, -1022)};                        // smallest normal, with bit-zero loop bound
  std::uniform_real_distribution<double> distance(0.0, 0.1);
  for (std::int64_t key = 100; key < 100 + 2000; ++key) {  // Q12-like: five distances
    for (int i = 0; i < 5; ++i) g[key].push_back(distance(rng));
  }
  for (int i = 0; i < 20000; ++i) g[5000].push_back(random_double(rng, -1074, 1000));
  g[5001] = g[5000];
  std::reverse(g[5001].begin(), g[5001].end());
  return g;
}

std::vector<Row> rows_of(std::map<std::int64_t, std::vector<OptF>> const& g) {
  std::vector<Row> rows;
  for (auto const& [key, values] : g) {
    for (auto const& v : values) rows.push_back({key, v});
  }
  return rows;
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

bool same(Result const& a, Result const& b) {
  return a.keys == b.keys && a.counts == b.counts && a.sums == b.sums &&
         a.averages == b.averages;
}

std::uint64_t bits_of(OptF value) {
  if (!value) return kNullBits;
  if (std::isnan(*value)) return std::bit_cast<std::uint64_t>(kNaN);
  return std::bit_cast<std::uint64_t>(*value);
}

bool same_bits(std::uint64_t got, std::uint64_t want) {
  auto const nan = [](std::uint64_t bits) {
    return bits != kNullBits && std::isnan(std::bit_cast<double>(bits));
  };
  return got == want || (nan(got) && nan(want));
}

void check_oracle(Result const& got, std::map<std::int64_t, std::vector<OptF>> const& g,
                  char const* label) {
  ++g_checks;
  CHECK(got.keys.size() == g.size(), "[%s] groups %zu, want %zu", label, got.keys.size(),
        g.size());
  std::size_t i = 0;
  for (auto const& [key, values] : g) {
    auto const want = exact_oracle(values);
    ++g_checks;
    CHECK(got.keys[i] == key && got.counts[i] == want.count &&
              same_bits(got.sums[i], bits_of(want.sum)) &&
              same_bits(got.averages[i], bits_of(want.average)),
          "[%s] group %lld: count %lld sum %a avg %a, want count %lld sum %a avg %a", label,
          static_cast<long long>(key), static_cast<long long>(got.counts[i]),
          std::bit_cast<double>(got.sums[i]), std::bit_cast<double>(got.averages[i]),
          static_cast<long long>(want.count), want.sum.value_or(0.0),
          want.average.value_or(0.0));
    ++i;
  }
}

void order_and_chunking(Device& d) {
  std::mt19937_64 rng{20260930};
  auto const g = groups(rng);
  auto const rows = rows_of(g);
  auto const reference = run_chunks(d, false, rows, {});
  check_oracle(reference, g, "one frame");
  // Two groups with one multiset in different orders: identical bits.
  auto const at = [&](std::int64_t key) {
    return static_cast<std::size_t>(
        std::find(reference.keys.begin(), reference.keys.end(), key) - reference.keys.begin());
  };
  for (auto const& [a, b] : {std::pair{10, 11}, std::pair{5000, 5001}}) {
    ++g_checks;
    CHECK(reference.sums[at(a)] == reference.sums[at(b)] &&
              reference.averages[at(a)] == reference.averages[at(b)],
          "equal multisets %d / %d differ", a, b);
  }

  auto reversed = rows;
  std::reverse(reversed.begin(), reversed.end());
  std::vector<std::pair<std::string, Result>> variants;
  variants.emplace_back("reversed", run_chunks(d, false, reversed, {}));
  for (int seed = 0; seed < 3; ++seed) {
    auto shuffled = rows;
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    variants.emplace_back("shuffled " + std::to_string(seed),
                          run_chunks(d, false, shuffled, {}));
    std::vector<std::size_t> cuts;
    std::uniform_int_distribution<std::size_t> size(1, 9000);
    for (std::size_t total = 0; total < rows.size();) {
      cuts.push_back(size(rng));
      total += cuts.back();
    }
    variants.emplace_back("shuffled random chunks " + std::to_string(seed),
                          run_chunks(d, false, shuffled, cuts));
    variants.emplace_back("shuffled partials " + std::to_string(seed),
                          run_partials(d, shuffled, 1 + static_cast<std::size_t>(seed) * 3));
  }
  variants.emplace_back("chunks of 7000", run_chunks(d, false, rows,
                                                     std::vector<std::size_t>(64, 7000)));
  // One row per frame for the small groups, then the rest.
  variants.emplace_back("single rows", run_chunks(d, false, rows,
                                                  std::vector<std::size_t>(40, 1)));
  variants.emplace_back("reversed single rows",
                        run_chunks(d, false, reversed, std::vector<std::size_t>(40, 1)));
  for (auto const& [label, result] : variants) {
    ++g_checks;
    CHECK(same(result, reference), "[%s] differs from one frame", label.c_str());
  }
}

// Enough rows that the side table compacts while streaming (pending digit
// rows reach 2^22) and finalizes with pending rows that repeat compacted
// (group, bin) pairs: still the oracle, and the same bits in any chunking.
void compaction(Device& d) {
  std::mt19937_64 rng{42};
  std::map<std::int64_t, std::vector<OptF>> g;
  for (std::int64_t key = 0; key < 300000; ++key) {
    auto& values = g[key];
    for (int i = 0; i < 30; ++i) values.push_back(random_double(rng, -60, 60));
  }
  auto rows = rows_of(g);
  std::shuffle(rows.begin(), rows.end(), rng);
  auto const reference = run_chunks(d, false, rows, std::vector<std::size_t>(90, 100000));
  check_oracle(reference, g, "compaction, chunks of 100000");
  std::reverse(rows.begin(), rows.end());
  ++g_checks;
  CHECK(same(run_chunks(d, false, rows, {}), reference), "[compaction one frame] differs");
  ++g_checks;
  CHECK(same(run_chunks(d, false, rows, std::vector<std::size_t>(9, 1000003)), reference),
        "[compaction chunks of 1000003] differs");
}

void keyless(Device& d) {
  std::mt19937_64 rng{7};
  std::vector<Row> rows;
  std::vector<OptF> values;
  for (int i = 0; i < 30000; ++i) {
    auto const v = random_double(rng, -300, 300);
    rows.push_back({0, v});
    values.push_back(v);
  }
  rows.push_back({0, std::nullopt});
  values.push_back(std::nullopt);
  auto const reference = run_chunks(d, true, rows, {});
  std::map<std::int64_t, std::vector<OptF>> g{{0, values}};
  check_oracle(reference, g, "keyless");
  for (int seed = 0; seed < 3; ++seed) {
    std::shuffle(rows.begin(), rows.end(), rng);
    ++g_checks;
    CHECK(same(run_chunks(d, true, rows, std::vector<std::size_t>(8, 997 * (seed + 1))),
               reference),
          "[keyless shuffled chunks %d] differs", seed);
  }
  // No row at all: one group, COUNT 0, SUM/AVG NULL.
  auto const empty = run_chunks(d, true, {}, {});
  ++g_checks;
  CHECK(empty.keys.size() == 1 && empty.counts[0] == 0 && empty.sums[0] == kNullBits &&
            empty.averages[0] == kNullBits,
        "keyless empty");
}

// A finite sum that rounds past DBL_MAX raises PostgreSQL's overflow error,
// whatever the order; one that the exact sum brings back in range does not.
// That is the documented TOLERANCE rule (api.h), a deliberate difference
// from PostgreSQL, whose running-sum and Sxx checks raise in some orders
// of the no-error cases below.
void overflow(Device& d) {
  auto const raises = [&](std::vector<Row> rows) {
    try {
      (void)run_chunks(d, false, rows, {1});
    } catch (StatusError const& error) {
      return error.status() == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE;
    }
    return false;
  };
  ++g_checks;
  CHECK(raises({{1, kMax}, {1, kMax}}), "DBL_MAX + DBL_MAX must overflow");
  ++g_checks;
  CHECK(raises({{1, kMax}, {1, std::ldexp(1.0, 970)}}),
        "DBL_MAX + 2^970 (half-way, ties to 2^1024) must overflow");
  ++g_checks;
  CHECK(raises({{1, -kMax}, {2, 1.0}, {1, -kMax}}), "-2 DBL_MAX must overflow");
  for (auto const& rows : {std::vector<Row>{{1, kMax}, {1, kMax}, {1, -kMax}},
                           std::vector<Row>{{1, kMax}, {1, -kMax}, {1, kMax}},
                           std::vector<Row>{{1, -kMax}, {1, kMax}, {1, kMax}}}) {
    auto const r = run_chunks(d, false, rows, {1});
    ++g_checks;
    CHECK(r.sums.size() == 1 && r.sums[0] == std::bit_cast<std::uint64_t>(kMax),
          "DBL_MAX + DBL_MAX - DBL_MAX in any order is DBL_MAX");
  }
  // A non-finite input makes an overflowing finite part legitimate.
  ++g_checks;
  CHECK(!raises({{1, kMax}, {1, kMax}, {1, kInf}}), "+inf input: no overflow error");
  // PostgreSQL's float8_accum raises on Sxx here; the exact total is 0.
  for (auto const big : {1e200, 1e160}) {
    auto const r = run_chunks(d, false, {{1, big}, {1, -big}}, {1});
    ++g_checks;
    CHECK(r.averages.size() == 1 && r.averages[0] == std::bit_cast<std::uint64_t>(0.0) &&
              r.sums[0] == std::bit_cast<std::uint64_t>(0.0),
          "AVG(%g, -%g) is 0, not an overflow", big, big);
  }
}

// More than 2^42 values in a group could overflow a DECIMAL128 digit sum.
void capacity(Device& d) {
  auto const counts = fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64},
                                          {stage::kExactFloat8MaxValues, 1});
  auto const labels = ::cudf::make_empty_column(::cudf::type_id::INT32);
  std::vector<ColumnPtr> columns;
  columns.push_back(::cudf::make_empty_column(::cudf::type_id::INT32));
  columns.push_back(::cudf::make_empty_column(::cudf::data_type{::cudf::type_id::DECIMAL128, 0}));
  ::cudf::table digits{std::move(columns)};
  auto const at_limit = stage::finalize_exact_float8(labels->view(), digits.view(),
                                                     counts->view(), true, d.stream(), d.mr());
  ++g_checks;
  CHECK(!at_limit.overflow, "2^42 values are within capacity");
  auto const over = fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64},
                                        {stage::kExactFloat8MaxValues + 1});
  auto refused = false;
  try {
    (void)stage::finalize_exact_float8(labels->view(), digits.view(), over->view(), false,
                                       d.stream(), d.mr());
  } catch (StatusError const& error) {
    refused = error.status() == CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED;
  }
  ++g_checks;
  CHECK(refused, "2^42 + 1 values are refused");
}

// The host digit split reproduces every value exactly.
void digits_roundtrip() {
  std::mt19937_64 rng{11};
  std::vector<double> values{kTiny, -kTiny, kMax, -kMax, 1.0, -1.0, std::ldexp(1.0, -1022),
                             std::ldexp(1.0, -1023), 0.1, -3.5e-320};
  for (int i = 0; i < 100000; ++i) values.push_back(random_double(rng, -1074, 1023));
  for (auto const v : values) {
    stage::ExactFloat8Digit digit{};
    CHECK(stage::exact_float8_digit(v, digit), "finite nonzero contributes");
    auto const magnitude = digit.digit < 0 ? -digit.digit : digit.digit;
    // The digit is exact in a long double (at most 53 significant bits).
    auto const value = std::ldexp(static_cast<long double>(digit.digit),
                                  digit.bin * stage::kExactFloat8BinBits - 1074);
    CHECK(digit.bin >= 0 && (digit.bin + 3) * stage::kExactFloat8BinBits <=
                                stage::kExactFloat8Words * stage::kExactFloat8BinBits &&
              (magnitude >> 84) == 0 && static_cast<double>(value) == v,
          "digit of %a", v);
  }
  for (auto const& [value, code] : {std::pair{kNaN, stage::kExactFloat8NaN},
                                   std::pair{kInf, stage::kExactFloat8PositiveInfinity},
                                   std::pair{-kInf, stage::kExactFloat8NegativeInfinity},
                                   std::pair{-0.0, stage::kExactFloat8NegativeZero}}) {
    stage::ExactFloat8Digit digit{};
    CHECK(stage::exact_float8_digit(value, digit) && digit.bin == code && digit.digit == 1,
          "class of %a", value);
  }
  stage::ExactFloat8Digit zero{};
  CHECK(!stage::exact_float8_digit(0.0, zero), "+0 contributes nothing");
  ++g_checks;
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;
  Device device;
  digits_roundtrip();
  order_and_chunking(device);
  compaction(device);
  keyless(device);
  overflow(device);
  capacity(device);
  std::printf("exact Float8 SUM/AVG (order- and chunk-independent): %d checks PASS\n", g_checks);
  return 0;
}
