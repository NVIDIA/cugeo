// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_aggregate_fixture.hpp"

#include "api_boundary.hpp"
#include "stage_plan/stage_exact_float8.cuh"
#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_kernels.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <memory_resource>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
using cugeo::geometry::cudf::detail::StatusError;
using ColumnPtr = std::unique_ptr<::cudf::column>;
using Partial = stage::AggregateState::PartialRole;

using Opt64 = std::optional<std::int64_t>;
using OptF = std::optional<double>;
using OptS = std::optional<std::string>;

std::vector<OptS> const kNames{"a", std::nullopt, "a", "b", std::nullopt, "c"};
double const kNaN = std::numeric_limits<double>::quiet_NaN();
double const kInf = std::numeric_limits<double>::infinity();
std::vector<OptF> const kScores{0.0, -0.0, kNaN, kNaN, std::nullopt, 1.5};

struct Pair final {
  int region;
  std::int64_t id;
  Opt64 fare;  // cents
  OptS vendor;
  std::optional<std::int32_t> passengers;
  OptF tip;
  Opt64 wait;  // microseconds
  OptF fee;
  Opt64 huge;  // coefficient at scale 17
};
// Key groups (name / score): "a" = regions 0, 2; NULL = 1, 4 / 0|-0 = 0, 1;
// NaN = 2, 3; NULL = 4. The +inf and -inf tips fall in different groups
// under both keys (no inf - inf NaN).
std::vector<Pair> const kPairs{
    {0, 1, 100, "x", 2, 1.0, 3 * kDay + 5 * kHour, -0.0, kHugeMax},
    {0, 2, std::nullopt, "y", std::nullopt, 0.5, 2 * kHour, 0.0, kHugeMax - 1},
    {1, 3, 250, std::nullopt, 4, std::nullopt, std::nullopt, kNaN, -kHugeMax},
    {2, 4, -50, "z", 1, 2.25, -kDay - 2 * kHour, kInf, kHugeMax},
    {2, 5, 300, "a", 3, -1.0, 45 * kHour / 60, -kInf, 1},
    {2, 6, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
     std::nullopt},
    {2, 8, 20, "b", 1, kInf, -2 * kDay, 1.0, -kHugeMax},
    {4, 7, 10, "m", 6, 0.0, 26 * kHour, kNaN, 5},
    {4, 9, 30, "n", 2, -kInf, -3 * kDay - kHour, -0.0, -kHugeMax}};
std::vector<std::int32_t> const kUnmatched{3, 5};

stage::Frame zone_frame(Device& d, stage::Env& env) {
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(kNames.size());
  std::vector<Opt64> ids;
  for (std::size_t i = 0; i < kNames.size(); ++i) ids.push_back(static_cast<std::int64_t>(i + 1));
  frame.columns.push_back(value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids)));
  frame.columns.push_back(value(strings(d, kNames)));
  frame.columns.push_back(null_geometry());
  frame.columns.push_back(value(fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, kScores)));
  frame.row_ids = stage::dense_row_ids(env, 0, frame.rows);
  frame.dense_first = 0;
  return frame;
}

// The trip side of `rows` pairs (nullopt: a null-extended row).
std::vector<stage::Column> trip_columns(Device& d, std::vector<std::optional<Pair>> const& rows) {
  std::vector<Opt64> id;
  std::vector<Opt64> fare;
  std::vector<OptS> vendor;
  std::vector<std::optional<std::int32_t>> passengers;
  std::vector<OptF> tip;
  std::vector<Opt64> wait;
  std::vector<OptF> fee;
  std::vector<Opt64> huge;
  for (auto const& row : rows) {
    id.push_back(row ? Opt64{row->id} : std::nullopt);
    fare.push_back(row ? row->fare : std::nullopt);
    vendor.push_back(row ? row->vendor : std::nullopt);
    passengers.push_back(row ? row->passengers : std::nullopt);
    tip.push_back(row ? row->tip : std::nullopt);
    wait.push_back(row ? row->wait : std::nullopt);
    fee.push_back(row ? row->fee : std::nullopt);
    huge.push_back(row ? row->huge : std::nullopt);
  }
  std::vector<stage::Column> columns;
  columns.push_back(value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, id)));
  columns.push_back(null_geometry());
  columns.push_back(value(fixed<std::int64_t>(d, fare_type(), fare)));
  columns.push_back(value(strings(d, vendor)));
  columns.push_back(value(fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32}, passengers)));
  columns.push_back(value(fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, tip)));
  columns.push_back(value(
      fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::DURATION_MICROSECONDS}, wait)));
  columns.push_back(value(fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, fee)));
  columns.push_back(value(fixed<std::int64_t>(d, huge_type(), huge)));
  return columns;
}

// The generic AGGREGATE input: every pair row, then one null-extended row
// per unmatched region (the LEFT join's output), in the join layout.
stage::Frame pair_rows(Device& d, stage::Env& env, stage::Frame const& zones,
                       std::vector<std::int32_t> const& unmatched = kUnmatched) {
  std::vector<std::optional<std::int32_t>> regions;
  std::vector<std::optional<Pair>> trips;
  for (auto const& pair : kPairs) {
    regions.push_back(pair.region);
    trips.push_back(pair);
  }
  for (auto const region : unmatched) {
    regions.push_back(region);
    trips.push_back(std::nullopt);
  }
  auto const map = fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32}, regions);
  stage::Frame frame;
  frame.rows = map->size();
  for (auto const& column : zones.columns) {
    frame.columns.push_back(column.kind == stage::Column::Kind::kValue
                                ? stage::lazy_column(column, std::shared_ptr<::cudf::column>(
                                                                 std::make_unique<::cudf::column>(
                                                                     map->view(), d.stream(),
                                                                     d.mr())))
                                : column);
  }
  for (auto& column : trip_columns(d, trips)) frame.columns.push_back(std::move(column));
  frame.row_ids = stage::dense_row_ids(env, 0, frame.rows);
  return frame;
}

// One partial row: a region, and which of its AVG(tip) digit entries the row
// carries (one per contributing tip). Row `entry` 0 holds every other state;
// a region's later rows hold zero counts and sums and NULL extremes.
struct PartialRow final {
  std::size_t region;
  std::size_t entry;
};

std::vector<stage::ExactFloat8Digit> tip_entries(std::size_t region) {
  std::vector<stage::ExactFloat8Digit> entries;
  for (auto const& pair : kPairs) {
    stage::ExactFloat8Digit digits{};
    if (pair.region == static_cast<int>(region) && pair.tip &&
        stage::exact_float8_digit(*pair.tip, digits)) {
      entries.push_back(digits);
    }
  }
  return entries;
}

std::vector<PartialRow> partial_rows(std::vector<std::size_t> const& regions) {
  std::vector<PartialRow> rows;
  for (auto const region : regions) {
    auto const entries = std::max<std::size_t>(1, tip_entries(region).size());
    for (std::size_t entry = 0; entry < entries; ++entry) rows.push_back({region, entry});
  }
  return rows;
}

std::vector<std::optional<std::int32_t>> row_positions(std::vector<PartialRow> const& rows) {
  std::vector<std::optional<std::int32_t>> positions;
  for (auto const& row : rows) positions.push_back(static_cast<std::int32_t>(row.region));
  return positions;
}

// Partial rows' states for one layout column (host-computed).
ColumnPtr state_column(Device& d, stage::AggregateState::PartialColumn const& column,
                       std::vector<PartialRow> const& partials) {
  std::vector<Opt64> i64;
  std::vector<std::optional<std::int32_t>> i32;
  std::vector<std::optional<__int128_t>> i128;
  std::vector<OptS> text;
  for (auto const& partial : partials) {
    auto const region = partial.region;
    std::vector<Pair> pairs;
    for (auto const& pair : kPairs) {
      if (pair.region == static_cast<int>(region) && partial.entry == 0) pairs.push_back(pair);
    }
    auto const entries = tip_entries(region);
    std::optional<stage::ExactFloat8Digit> entry;
    if (partial.entry < entries.size()) entry = entries[partial.entry];
    // Aggregate order: COUNT(*), SUM(passengers)[, COUNT(id), AVG(fare),
    // AVG(tip), MIN(fare), MAX(vendor), AVG(wait), MIN(fee), MAX(fee),
    // AVG(huge), MIN(huge), SUM(huge)].
    std::int64_t count{};
    __int128_t sum{};
    __int128_t days{};
    Opt64 extreme;  // MIN(fare) / MIN(huge) coefficient, MIN/MAX(fee) key
    OptS max_vendor;
    auto const fold_min = [&extreme](std::int64_t v) {
      if (!extreme || v < *extreme) extreme = v;
    };
    auto const fold_max = [&extreme](std::int64_t v) {
      if (!extreme || v > *extreme) extreme = v;
    };
    for (auto const& p : pairs) {
      switch (column.aggregate) {
        case 0: ++count; break;
        case 1:
          if (p.passengers) { ++count; sum += *p.passengers; }
          break;
        case 2: ++count; break;
        case 3:
          if (p.fare) { ++count; sum += *p.fare; }
          break;
        case 4:
          if (p.tip) ++count;
          break;
        case 5:
          if (p.fare) fold_min(*p.fare);
          break;
        case 6:
          if (p.vendor && (!max_vendor || *p.vendor > *max_vendor)) max_vendor = p.vendor;
          break;
        case 7:
          // PostgreSQL's whole-day field: trunc(value / 1 day), toward zero.
          if (p.wait) { ++count; sum += *p.wait; days += *p.wait / kDay; }
          break;
        case 8:
          if (p.fee) fold_min(stage::float64_total_order_key(*p.fee));
          break;
        case 9:
          if (p.fee) fold_max(stage::float64_total_order_key(*p.fee));
          break;
        case 10:
        case 12:
          if (p.huge) { ++count; sum += *p.huge; }
          break;
        case 11:
          if (p.huge) fold_min(*p.huge);
          break;
        default: CHECK(false, "aggregate %zu", column.aggregate);
      }
    }
    switch (column.role) {
      case Partial::kCount:
      case Partial::kSumCount: i64.push_back(count); break;
      case Partial::kSum: i128.push_back(sum); break;
      case Partial::kFloatBin: i32.push_back(entry ? std::optional{entry->bin} : std::nullopt); break;
      case Partial::kFloatDigit: i128.push_back(entry ? entry->digit : 0); break;
      case Partial::kDays: i128.push_back(days); break;
      case Partial::kExtreme:
        if (column.aggregate == 6) text.push_back(max_vendor); else i64.push_back(extreme);
        break;
      case Partial::kSumHigh:
      case Partial::kNumericScale:
      case Partial::kNumericLow:
      case Partial::kNumericHigh:
      case Partial::kNumericExtreme:
        CHECK(false, "partial role of an aggregate the fixture does not have");
        break;
    }
  }
  if (column.role == Partial::kFloatBin) return fixed<std::int32_t>(d, column.type, i32);
  if (!i128.empty()) return fixed<__int128_t>(d, column.type, i128);
  if (!text.empty() || column.type.id() == ::cudf::type_id::STRING) return strings(d, text);
  return fixed<std::int64_t>(d, column.type, i64);
}

// The valid values of a finalized FLOAT64 column, on the host.
std::vector<double> valid_doubles(Device& d, ::cudf::column_view view) {
  std::vector<double> values(static_cast<std::size_t>(view.size()));
  std::vector<::cudf::bitmask_type> mask(
      static_cast<std::size_t>(::cudf::num_bitmask_words(view.size() + view.offset())));
  if (!values.empty()) {
    CHECK(cudaMemcpyAsync(values.data(), view.head<double>() + view.offset(),
                          values.size() * sizeof(double), cudaMemcpyDeviceToHost,
                          d.raw) == cudaSuccess,
          "download values");
  }
  if (view.nullable() && !mask.empty()) {
    CHECK(cudaMemcpyAsync(mask.data(), view.null_mask(), mask.size() * sizeof(mask[0]),
                          cudaMemcpyDeviceToHost, d.raw) == cudaSuccess,
          "download mask");
  }
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "download");
  std::vector<double> out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    auto const bit = i + static_cast<std::size_t>(view.offset());
    if (!view.nullable() || ((mask[bit / 32] >> (bit % 32)) & 1U) != 0) out.push_back(values[i]);
  }
  return out;
}

// The partial state of one null-extended row per region (an unmatched LEFT
// region): COUNT(*) 1, every other count and sum 0, extremes NULL.
ColumnPtr seed_column(Device& d, stage::AggregateState::PartialColumn const& column,
                      std::size_t regions) {
  switch (column.role) {
    case Partial::kCount:
      return fixed<std::int64_t>(
          d, column.type, std::vector<Opt64>(regions, Opt64{column.aggregate == 0 ? 1 : 0}));
    case Partial::kSumCount:
      return fixed<std::int64_t>(d, column.type, std::vector<Opt64>(regions, Opt64{0}));
    case Partial::kFloatBin:
      return fixed<std::int32_t>(d, column.type,
                                 std::vector<std::optional<std::int32_t>>(regions));
    case Partial::kSum:
      return fixed<__int128_t>(d, column.type,
                               std::vector<std::optional<__int128_t>>(regions, __int128_t{0}));
    case Partial::kDays:
    case Partial::kFloatDigit:
      return fixed<__int128_t>(d, column.type,
                               std::vector<std::optional<__int128_t>>(regions, __int128_t{0}));
    case Partial::kExtreme:
      if (column.type.id() == ::cudf::type_id::STRING) {
        return strings(d, std::vector<OptS>(regions));
      }
      return fixed<std::int64_t>(d, column.type, std::vector<Opt64>(regions));
    case Partial::kSumHigh:
    case Partial::kNumericScale:
    case Partial::kNumericLow:
    case Partial::kNumericHigh:
    case Partial::kNumericExtreme:
      CHECK(false, "partial role of an aggregate the fixture does not have");
      break;
  }
  return nullptr;
}

stage::Frame empty_trips(Device& d, stage::Env& env) {
  stage::Frame frame;
  frame.columns = trip_columns(d, {});
  frame.row_ids = stage::dense_row_ids(env, 0, 0);
  return frame;
}

// merge_partials() alone must group: one call whose rows repeat keys (and
// hold two NULL keys) is the whole input of the state. `seeds`: every region
// unmatched (a LEFT join over an empty Point side), else the matched regions
// only (one fused frame of an INNER join).
void single_merge(Device& d, std::uint32_t key, bool full, bool seeds, ::cudf::size_type groups) {
  Fixture f{d, key, full};
  auto& env = f.env;
  auto const label = std::string{"single merge "} + (seeds ? "seeds " : "matched ") +
                     (key == kScore ? "Float64 key" : "Text key") + (full ? " full" : "");
  auto const zones = zone_frame(d, env);
  auto const trip_like = empty_trips(d, env);
  std::vector<std::size_t> regions;
  for (std::size_t r = 0; r < kNames.size(); ++r) {
    auto const matched = std::any_of(kPairs.begin(), kPairs.end(), [&](Pair const& p) {
      return p.region == static_cast<int>(r);
    });
    if (seeds || matched) regions.push_back(r);
  }
  stage::AggregateState generic{f.plan, f.aggregate};
  auto const partials = partial_rows(regions);
  std::vector<std::optional<std::int32_t>> positions(regions.begin(), regions.end());
  if (!seeds) positions = row_positions(partials);
  auto const map = fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32}, positions);
  auto const region_rows = stage::null_extended_rows(env, zones, trip_like, map->view(), true);
  if (seeds) {
    generic.accumulate(env, region_rows);
  } else {
    generic.accumulate(env, pair_rows(d, env, zones, {}));
  }
  stage::AggregateState merged{f.plan, f.aggregate};
  auto const layout = merged.partial_layout();
  auto const keys = merged.key_values(env, region_rows);
  std::vector<::cudf::column_view> key_views;
  for (auto const& k : keys) key_views.push_back(k->view());
  std::vector<ColumnPtr> states;
  for (auto const& column : layout) {
    states.push_back(seeds ? seed_column(d, column, regions.size())
                           : state_column(d, column, partials));
  }
  std::vector<::cudf::column_view> state_views;
  for (auto const& s : states) state_views.push_back(s->view());
  merged.merge_partials(env, key_views, ::cudf::table_view{state_views});
  auto const want = generic.finish(env);
  auto const got = merged.finish(env);
  ++g_checks;
  CHECK(want.rows == groups && got.rows == groups, "[%s] groups generic %d merged %d, want %d",
        label.c_str(), want.rows, got.rows, groups);
  ++g_checks;
  CHECK(same_groups(d, want, got), "[%s] merged partials differ from the generic AGGREGATE",
        label.c_str());
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "complete");
}

void differential(Device& d, std::uint32_t key, bool full, ::cudf::size_type groups) {
  Fixture f{d, key, full};
  auto const& plan = f.plan;
  auto& env = f.env;
  auto const aggregate = f.aggregate;
  auto const label = std::string{key == kScore ? "Float64 key" : "Text key"} +
                     (full ? " full" : "");

  auto const zones = zone_frame(d, env);
  stage::AggregateState generic{plan, aggregate};
  auto const input = pair_rows(d, env, zones);
  generic.accumulate(env, input);

  stage::AggregateState merged{plan, aggregate};
  auto const layout = merged.partial_layout();
  auto const trip_like = empty_trips(d, env);
  // Matched regions in two merges ({0, 1, 2}, then {4}); keys from the region
  // rows, null-extended (the key frame L4 builds).
  for (auto const& part : {std::vector<std::size_t>{0, 1, 2}, std::vector<std::size_t>{4}}) {
    auto const partials = partial_rows(part);
    auto const map =
        fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32}, row_positions(partials));
    auto const rows = stage::null_extended_rows(env, zones, trip_like, map->view(), true);
    auto const keys = merged.key_values(env, rows);
    std::vector<::cudf::column_view> key_views;
    for (auto const& k : keys) key_views.push_back(k->view());
    std::vector<ColumnPtr> states;
    for (auto const& column : layout) states.push_back(state_column(d, column, partials));
    std::vector<::cudf::column_view> state_views;
    for (auto const& s : states) state_views.push_back(s->view());
    merged.merge_partials(env, key_views, ::cudf::table_view{state_views});
  }
  // LEFT seeds: the unmatched regions' null-extended rows.
  std::vector<std::optional<std::int32_t>> unmatched(kUnmatched.begin(), kUnmatched.end());
  auto const seeds = fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32}, unmatched);
  merged.accumulate(env, stage::null_extended_rows(env, zones, trip_like, seeds->view(), true));

  auto const want = generic.finish(env);
  auto const got = merged.finish(env);
  ++g_checks;
  CHECK(want.rows == groups, "[%s] generic groups %d, want %d", label.c_str(), want.rows, groups);
  ++g_checks;
  CHECK(same_groups(d, want, got), "[%s] merged partials differ from the generic AGGREGATE",
        label.c_str());
  if (full) {
    // The non-finite inputs reach the result: AVG(tip) is +inf in one group
    // and -inf in another, MAX(fee) is NaN (total order: NaN greatest) in at
    // least one group and +inf in one.
    auto const avg_tip = valid_doubles(d, got.columns[5].view);
    auto const max_fee = valid_doubles(d, got.columns[10].view);
    ++g_checks;
    CHECK(std::count(avg_tip.begin(), avg_tip.end(), kInf) == 1 &&
              std::count(avg_tip.begin(), avg_tip.end(), -kInf) == 1,
          "[%s] AVG(tip) infinities", label.c_str());
    ++g_checks;
    CHECK(std::count_if(max_fee.begin(), max_fee.end(), [](double v) { return std::isnan(v); }) >=
                  1 &&
              std::count(max_fee.begin(), max_fee.end(), kInf) == 1,
          "[%s] MAX(fee) NaN / +inf", label.c_str());
  }

  // The layout and the type checks.
  ++g_checks;
  CHECK(layout.front().role == Partial::kCount &&
            layout.front().type.id() == ::cudf::type_id::INT64 &&
            layout[1].role == Partial::kSum && layout[1].type.id() == ::cudf::type_id::DECIMAL128 &&
            layout[2].role == Partial::kSumCount,
        "[%s] partial layout", label.c_str());
  if (full) {
    ++g_checks;
    CHECK(layout.size() == 21 && layout[4].type == ::cudf::data_type(::cudf::type_id::DECIMAL128, -2) &&
              layout[6].role == Partial::kSumCount && layout[7].role == Partial::kFloatBin &&
              layout[7].type.id() == ::cudf::type_id::INT32 &&
              layout[8].role == Partial::kFloatDigit &&
              layout[8].type == ::cudf::data_type(::cudf::type_id::DECIMAL128, 0) &&
              layout[9].type == fare_type() && layout[10].type.id() == ::cudf::type_id::STRING,
          "[%s] full partial layout", label.c_str());
    // AVG(wait): us sum, count, whole days; MIN/MAX(fee): total-order INT64
    // keys; AVG/MIN/SUM(huge) at scale 17.
    auto const decimal128_0 = ::cudf::data_type(::cudf::type_id::DECIMAL128, 0);
    auto const decimal128_17 = ::cudf::data_type(::cudf::type_id::DECIMAL128, -17);
    ++g_checks;
    CHECK(layout[11].role == Partial::kSum && layout[11].type == decimal128_0 &&
              layout[12].role == Partial::kSumCount && layout[13].role == Partial::kDays &&
              layout[13].type == decimal128_0 && layout[14].role == Partial::kExtreme &&
              layout[14].type.id() == ::cudf::type_id::INT64 &&
              layout[15].type.id() == ::cudf::type_id::INT64 && layout[16].type == decimal128_17 &&
              layout[18].role == Partial::kExtreme && layout[18].type == huge_type() &&
              layout[19].type == decimal128_17 && layout[20].role == Partial::kSumCount,
          "[%s] Duration / Float64 / Decimal(18,17) partial layout", label.c_str());
  }
  auto const wrong = fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32}, {1});
  auto const key_one = key == kScore
                           ? fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, {1.0})
                           : strings(d, {OptS{"a"}});
  std::vector<::cudf::column_view> bad(layout.size(), wrong->view());
  auto refused = false;
  try {
    merged.merge_partials(env, {key_one->view()}, ::cudf::table_view{bad});
  } catch (StatusError const& error) {
    refused = error.status() == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  ++g_checks;
  CHECK(refused, "[%s] a mistyped partial state is refused", label.c_str());
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "complete");
}

}

int main() {
  cuda_check(cuInit(0));
  Context context;  // a live device context (the stage runtime's peer)
  Device device;
  differential(device, zone::kName, true, 4);   // "a" (x2), NULL (x2), "b", "c"
  differential(device, zone::kName, false, 4);
  differential(device, kScore, false, 4);       // 0 (0, -0), NaN (x2), NULL, 1.5
  differential(device, kScore, true, 4);
  // Matched regions 0-2 and 4: "a" (0, 2), NULL (1, 4); 0 / -0 (0, 1), NaN
  // (2), NULL (4). Seeds of all six regions: the groups above.
  for (auto const full : {false, true}) {
    single_merge(device, zone::kName, full, false, 2);
    single_merge(device, kScore, full, false, 3);
    single_merge(device, zone::kName, full, true, 4);
    single_merge(device, kScore, full, true, 4);
  }
  std::printf("S3 L3b D2 key merge (partials == generic AGGREGATE): %d checks PASS\n", g_checks);
  return 0;
}
