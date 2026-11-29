// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The generic AGGREGATE state spilled by group-key range, on the GPU, under
// forced partitions, host spills, re-splits, small finish batches, halved
// group-bys and failing steps; streamed merges of a range past the merging
// spool's merge limit (merged in slices, none past the limit; also with
// every merge failing once it has merged) and of ranges under it (merged
// whole); a finish whose steps run out of device memory with nothing left
// to spill (narrowed to ranges of one group, or refused for a group that
// does not fit alone; a lone range that fails before its groups are
// counted split by range bits, and refused at the deepest split; a range
// finished in parts with an empty side table, its parts' concatenation out
// of memory once and retried); a MAX(text) wider than the limit
// beside reduced rows of its key; the schedule of a range the limit's
// slices cannot reduce (no merge without added rows, merges logarithmic in
// the adds) and a limit below one row (no merge cuts the range into
// pieces); merges of packed pieces against the merge bound (a whole merge
// within its stated slack, the bytes it reports, merges in slices within
// the limit); and the carried state of an ORDERED Float8 AVG
// (stage_ordered_groups.hpp) over many frames, level merges, growth and
// failing steps.
// Oracle: the same state run with nothing spilled or failing, and one frame
// of every row (rows compared sorted, Float64 bitwise); for the wide
// MAX(text), the host's answer; for the merging spool's schedule, every
// key's sum the add count; for the bytes merged at once, bytes_of and the
// buffers of the table the merge took; for that state's Float8 SUM and AVG, whose
// groups' naive sums depend on the order, the host's correctly rounded exact
// sum, bit for bit; for ORDERED AVG, the host's float8_accum fold in row
// order, bit for bit; for a failed step, the state before it.
#include "live_stage_aggregate_fixture.hpp"
#include "live_stage_exact_float8_support.hpp"
#include "live_stage_sections.hpp"

#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_merge_spool.hpp"
#include "stage_plan/stage_runtime.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cudf/groupby.hpp>
#include <cudf/unary.hpp>
#include <rmm/aligned.hpp>
#include <rmm/error.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <tuple>

namespace {

using Opt64 = std::optional<std::int64_t>;

using OptF = std::optional<double>;
using OptS = std::optional<std::string>;

constexpr std::size_t kZones = 600;
constexpr std::size_t kRows = 24000;
constexpr std::size_t kFrames = 8;
double const kNaN = std::numeric_limits<double>::quiet_NaN();
double const kInf = std::numeric_limits<double>::infinity();

struct Lcg final {
  std::uint64_t state;
  std::uint64_t next(std::uint64_t bound) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (state >> 33) % bound;
  }
};

// A Float64 measure: mostly finite with repeats, sometimes non-finite or -0.
OptF measure(Lcg& g) {
  switch (g.next(40)) {
    case 0: return std::nullopt;
    case 1: return kNaN;
    case 2: return kInf;
    case 3: return -kInf;
    case 4: return -0.0;
    default: return static_cast<double>(static_cast<std::int64_t>(g.next(20001)) - 10000) / 64.0;
  }
}

// A Float64 whose sums depend on their order: magnitudes 1e16 apart cancel
// what is added between them.
OptF swing(Lcg& g) {
  switch (g.next(9)) {
    case 0: return 1e16;
    case 1: return -1e16;
    case 2: return 1.0;
    case 3: return -1.0;
    case 4: return 0.5;
    case 5: return std::nullopt;
    case 6: return 3e15;
    case 7: return -0.0;
    default: return static_cast<double>(static_cast<std::int64_t>(g.next(1001)) - 500) / 7.0;
  }
}

struct Data final {
  std::vector<OptS> names;
  std::vector<OptF> scores;
  // Per row: its zone, then the trip side (absent: a null-extended row).
  std::vector<std::int32_t> zone;
  std::vector<bool> matched;
  std::vector<Opt64> id, fare, wait, huge;
  std::vector<OptS> vendor;
  std::vector<std::optional<std::int32_t>> passengers;
  std::vector<OptF> tip, fee;
};

Data generate() {
  Data data;
  for (std::size_t z = 0; z < kZones; ++z) {
    data.names.emplace_back();
    if (z % 7 != 3) data.names.back() = "z" + std::to_string(z % 401);
    OptF score = static_cast<double>(z % 307) * 0.25;
    if (z % 11 == 0) score = std::nullopt;
    else if (z % 23 == 1) score = kNaN;
    else if (z % 29 == 2) score = -0.0;
    else if (z % 31 == 3) score = 0.0;
    data.scores.push_back(score);
  }
  Lcg g{12345};
  for (std::size_t r = 0; r < kRows; ++r) {
    data.zone.push_back(static_cast<std::int32_t>(g.next(kZones)));
    auto const matched = g.next(50) != 0;
    data.matched.push_back(matched);
    auto maybe = [&](std::uint64_t one_in) { return matched && g.next(one_in) != 0; };
    data.id.push_back(matched ? Opt64{static_cast<std::int64_t>(r)} : std::nullopt);
    data.fare.push_back(maybe(9) ? Opt64{static_cast<std::int64_t>(g.next(200000)) - 30000}
                                 : std::nullopt);
    data.vendor.emplace_back();
    if (maybe(8)) data.vendor.back() = "v" + std::to_string(g.next(37));
    data.passengers.push_back(
        maybe(6) ? std::optional<std::int32_t>{static_cast<std::int32_t>(g.next(7))}
                 : std::nullopt);
    data.tip.push_back(matched ? swing(g) : std::nullopt);
    data.wait.push_back(maybe(7) ? Opt64{static_cast<std::int64_t>(g.next(5 * kDay)) - kDay}
                                 : std::nullopt);
    data.fee.push_back(matched ? measure(g) : std::nullopt);
    data.huge.push_back(
        maybe(5) ? Opt64{static_cast<std::int64_t>(g.next(2'000'000'000)) * 499'999'999 -
                         kHugeMax / 2}
                 : std::nullopt);
  }
  return data;
}

stage::Frame zone_frame(Device& d, stage::Env& env, Data const& data) {
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(kZones);
  std::vector<Opt64> ids;
  for (std::size_t i = 0; i < kZones; ++i) ids.push_back(static_cast<std::int64_t>(i + 1));
  frame.columns.push_back(value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids)));
  frame.columns.push_back(value(strings(d, data.names)));
  frame.columns.push_back(null_geometry());
  frame.columns.push_back(
      value(fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, data.scores)));
  frame.row_ids = stage::dense_row_ids(env, 0, frame.rows);
  frame.dense_first = 0;
  return frame;
}

template <class T>
std::vector<T> part(std::vector<T> const& all, std::size_t begin, std::size_t end) {
  return {all.begin() + static_cast<std::ptrdiff_t>(begin),
          all.begin() + static_cast<std::ptrdiff_t>(end)};
}

// Rows [begin, end) in the join relation's layout: the zone columns
// gathered by each row's zone, then the trip columns.
stage::Frame rows_frame(Device& d, stage::Env& env, Data const& data, stage::Frame const& zones,
                        std::size_t begin, std::size_t end) {
  std::vector<std::optional<std::int32_t>> map;
  for (auto r = begin; r < end; ++r) map.push_back(data.zone[r]);
  auto const positions = std::shared_ptr<::cudf::column>(
      fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32}, map).release());
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(end - begin);
  for (auto const& column : zones.columns) {
    frame.columns.push_back(column.kind == stage::Column::Kind::kValue
                                ? stage::lazy_column(column, positions)
                                : column);
  }
  frame.columns.push_back(value(
      fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, part(data.id, begin, end))));
  frame.columns.push_back(null_geometry());
  frame.columns.push_back(value(fixed<std::int64_t>(d, fare_type(), part(data.fare, begin, end))));
  frame.columns.push_back(value(strings(d, part(data.vendor, begin, end))));
  frame.columns.push_back(value(fixed<std::int32_t>(d, ::cudf::data_type{::cudf::type_id::INT32},
                                                    part(data.passengers, begin, end))));
  frame.columns.push_back(value(
      fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, part(data.tip, begin, end))));
  frame.columns.push_back(
      value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::DURATION_MICROSECONDS},
                                part(data.wait, begin, end))));
  frame.columns.push_back(value(
      fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, part(data.fee, begin, end))));
  frame.columns.push_back(value(fixed<std::int64_t>(d, huge_type(), part(data.huge, begin, end))));
  frame.row_ids = stage::dense_row_ids(env, static_cast<std::int64_t>(begin), frame.rows);
  return frame;
}

struct Frames final {
  std::vector<stage::Frame> chunks;
  stage::Frame whole;
};

std::int64_t total_rows(Device& d, stage::Frame const& result, std::size_t column) {
  auto const sum = ::cudf::reduce(result.columns[column].view,
                                *::cudf::make_sum_aggregation<::cudf::reduce_aggregation>(),
                                ::cudf::data_type{::cudf::type_id::INT64}, d.stream(), d.mr());
  return static_cast<::cudf::numeric_scalar<std::int64_t> const&>(*sum).value(d.stream());
}

// Before frame `fail_at` (1-based; kAtFinish: before the finish), this many
// state steps fail (each retry follows a spill, so no more than the state
// can spill).
constexpr std::size_t kAtFinish = kFrames + 1;

// What a mode's streamed merges must show of the merge limit
// (stage_merge_spool.hpp, "Bound"): nothing (kAny); a range past it merged
// in slices, no merged table past it (kSliced); merges, each of ranges
// under it, merged whole (kWhole).
enum class MergeBound { kAny, kSliced, kWhole };

struct Mode final {
  char const* name;
  std::function<void(stage::StageRuntimeTestHooks&)> set;
  std::size_t fail_at{};
  std::uint64_t fail_steps{};
  bool spills{};
  bool abandons{};
  // Spills or splits run out of device memory part way and are undone.
  bool undone{};
  // Group-bys fold in halves; routings route in halves.
  bool halves{};
  bool routes{};
  MergeBound merges{MergeBound::kAny};
};

std::string label_of(std::optional<std::uint32_t> key) {
  return !key ? "keyless" : *key == kScore ? "Float64 key" : "Text key";
}

// A Float64's bits (NaN as one value; NULL as none).
std::optional<std::uint64_t> float_bits(OptF value) {
  if (!value) return std::nullopt;
  if (std::isnan(*value)) return std::numeric_limits<std::uint64_t>::max();
  std::uint64_t bits{};
  std::memcpy(&bits, &*value, sizeof bits);
  return bits;
}

template <class T>
std::vector<std::optional<T>> host_column(Device& d, ::cudf::column_view column) {
  std::vector<T> values(static_cast<std::size_t>(column.size()));
  std::vector<std::uint8_t> valid(values.size(), 1);
  auto const nulls = ::cudf::is_valid(column, d.stream(), d.mr());
  CHECK(values.empty() ||
            (cudaMemcpyAsync(values.data(), column.data<T>(), values.size() * sizeof(T),
                             cudaMemcpyDeviceToHost, d.raw) == cudaSuccess &&
             cudaMemcpyAsync(valid.data(), nulls->view().data<bool>(), valid.size(),
                             cudaMemcpyDeviceToHost, d.raw) == cudaSuccess),
        "copy a result column");
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "copy a result column");
  std::vector<std::optional<T>> out;
  for (std::size_t i = 0; i < values.size(); ++i) {
    out.push_back(valid[i] != 0 ? std::optional<T>{values[i]} : std::nullopt);
  }
  return out;
}

// A group of the generic program as the Float8 oracle compares it: its row
// count and the bits of SUM(tip), AVG(tip) and SUM(fee).
using FloatSums = std::tuple<std::int64_t, std::optional<std::uint64_t>,
                             std::optional<std::uint64_t>, std::optional<std::uint64_t>>;

// The groups' Float8 sums from the rows on the host, sorted: the exact
// oracle under SQL grouping by `key` (NULL keys equal, -0 = +0, NaN = NaN;
// none: keyless). `sensitive` counts the groups whose naive Float64 sum of
// tips in row order differs from that in ascending order of magnitude.
std::vector<FloatSums> host_float_sums(Data const& data, std::optional<std::uint32_t> key,
                                       std::size_t& sensitive) {
  auto const group_of = [&](std::size_t r) -> OptS {
    auto const z = static_cast<std::size_t>(data.zone[r]);
    if (!key) return "";
    if (*key == zone::kName) return data.names[z];
    if (!data.scores[z]) return std::nullopt;
    auto const score = *data.scores[z];
    if (std::isnan(score)) return "NaN";
    char text[64];
    std::snprintf(text, sizeof text, "%a", score == 0.0 ? 0.0 : score);
    return text;
  };
  std::map<OptS, std::tuple<std::int64_t, std::vector<OptF>, std::vector<OptF>>> groups;
  for (std::size_t r = 0; r < kRows; ++r) {
    auto& [rows, tips, fees] = groups[group_of(r)];
    ++rows;
    tips.push_back(data.tip[r]);
    fees.push_back(data.fee[r]);
  }
  sensitive = 0;
  std::vector<FloatSums> out;
  for (auto const& [group, values] : groups) {
    auto const& [rows, tips, fees] = values;
    std::vector<double> ascending;
    double in_rows = 0.0;
    for (auto const& t : tips) {
      in_rows += t.value_or(0.0);
      ascending.push_back(t.value_or(0.0));
    }
    std::sort(ascending.begin(), ascending.end(),
              [](double a, double b) { return std::fabs(a) < std::fabs(b); });
    double by_magnitude = 0.0;
    for (auto const t : ascending) by_magnitude += t;
    if (in_rows != by_magnitude) ++sensitive;
    auto const tip = exact_float8_oracle::exact_oracle(tips);
    auto const fee = exact_float8_oracle::exact_oracle(fees);
    out.emplace_back(rows, float_bits(tip.sum), float_bits(tip.average), float_bits(fee.sum));
  }
  std::sort(out.begin(), out.end());
  return out;
}

// The finalized groups' Float8 sums, as host_float_sums() gives them.
std::vector<FloatSums> device_float_sums(Device& d, stage::Frame const& result, bool keyed) {
  // Columns after the key: COUNT(*), SUM(passengers), COUNT(id), AVG(fare),
  // AVG(tip), ..., SUM(huge), SUM(tip), SUM(fee) (build()).
  auto const first = keyed ? std::size_t{1} : std::size_t{0};
  auto const rows = host_column<std::int64_t>(d, result.columns[first].view);
  auto const average_tip = host_column<double>(d, result.columns[first + 4].view);
  auto const sum_tip = host_column<double>(d, result.columns[first + 13].view);
  auto const sum_fee = host_column<double>(d, result.columns[first + 14].view);
  std::vector<FloatSums> out;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    out.emplace_back(rows[i].value_or(-1), float_bits(sum_tip[i]), float_bits(average_tip[i]),
                     float_bits(sum_fee[i]));
  }
  std::sort(out.begin(), out.end());
  return out;
}

stage::Frame run_mode(Device& d, std::optional<std::uint32_t> key, Frames const& frames,
                      Mode const& mode, stage::Frame const& want) {
  auto const label = label_of(key);
  auto const started = std::chrono::steady_clock::now();
  Fixture f{d, key, true, true};
  stage::StageRuntimeTestHooks hooks;
  mode.set(hooks);
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  for (std::size_t i = 0; i < frames.chunks.size(); ++i) {
    if (i + 1 == mode.fail_at) hooks.aggregate_fail_steps = mode.fail_steps;
    state.accumulate(f.env, frames.chunks[i]);
  }
  if (mode.fail_at == kAtFinish) hooks.aggregate_fail_steps = mode.fail_steps;
  auto got = state.finish(f.env);
  auto const limit = stage::hull_batch_bytes(f.env, stage::MergingSpool::kMergeWorking);
  stage::set_stage_runtime_test_hooks(nullptr);
  auto const& hull = f.env.hull;
  std::printf("[%s] %s: %d groups, bits %llu, spilled %llu rows, splits %llu, abandoned %llu, "
              "retries %llu, group splits %llu, route splits %llu, %.0f ms\n",
              label.c_str(), mode.name, got.rows,
              static_cast<unsigned long long>(hull.partition_bits),
              static_cast<unsigned long long>(hull.spilled_rows),
              static_cast<unsigned long long>(hull.splits),
              static_cast<unsigned long long>(hull.abandoned_reductions),
              static_cast<unsigned long long>(hull.room_retries),
              static_cast<unsigned long long>(hull.group_splits),
              static_cast<unsigned long long>(hull.route_splits),
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                        started)
                  .count());
  std::fflush(stdout);
  ++g_checks;
  CHECK(same_groups(d, want, got), "[%s] %s: groups differ from the unspilled state",
        label.c_str(), mode.name);
  ++g_checks;
  CHECK(!mode.spills || hull.spilled_rows != 0, "[%s] %s: nothing spilled", label.c_str(),
        mode.name);
  ++g_checks;
  CHECK(!mode.abandons || hull.abandoned_reductions != 0, "[%s] %s: no merge abandoned",
        label.c_str(), mode.name);
  ++g_checks;
  CHECK(!mode.undone || (hull.failed_spills != 0 && hooks.spill_fail_pieces == 0 &&
                         hooks.spill_fail_slice == 0 && hooks.split_fail_at == 0),
        "[%s] %s: %llu spills or splits undone", label.c_str(), mode.name,
        static_cast<unsigned long long>(hull.failed_spills));
  ++g_checks;
  CHECK(mode.fail_steps == 0 || (hooks.aggregate_fail_steps == 0 && hull.room_retries != 0),
        "[%s] %s: injected failures %llu left, %llu retries", label.c_str(), mode.name,
        static_cast<unsigned long long>(hooks.aggregate_fail_steps),
        static_cast<unsigned long long>(hull.room_retries));
  ++g_checks;
  CHECK((!mode.halves || hull.group_splits != 0) && (!mode.routes || hull.route_splits != 0),
        "[%s] %s: %llu group splits, %llu route splits", label.c_str(), mode.name,
        static_cast<unsigned long long>(hull.group_splits),
        static_cast<unsigned long long>(hull.route_splits));
  // A range whose merge keeps failing backs off: no more merge attempts
  // than two per range for each frame.
  ++g_checks;
  CHECK(!mode.abandons || hull.abandoned_reductions <= 2 * 8 * 3 * kFrames,
        "[%s] %s: %llu merges abandoned", label.c_str(), mode.name,
        static_cast<unsigned long long>(hull.abandoned_reductions));
  if (mode.merges != MergeBound::kAny) {
    auto const sliced = mode.merges == MergeBound::kSliced;
    std::printf("[%s] %s: merges past the %llu byte limit %llu, in %llu slices (%llu left "
                "unmerged), most bytes merged at once %llu\n",
                label.c_str(), mode.name, static_cast<unsigned long long>(limit),
                static_cast<unsigned long long>(hull.merge_batched_reductions),
                static_cast<unsigned long long>(hull.merge_reduction_batches),
                static_cast<unsigned long long>(hull.merge_skipped_reductions),
                static_cast<unsigned long long>(hull.merge_max_reduced_bytes));
    std::fflush(stdout);
    ++g_checks;
    CHECK(sliced ? hull.merge_batched_reductions != 0 : hull.merge_batched_reductions == 0,
          "[%s] %s: %llu merges of a range past the limit", label.c_str(), mode.name,
          static_cast<unsigned long long>(hull.merge_batched_reductions));
    // No completed merge took more than the limit at once: the bound holds a
    // merge in slices to it, and this check holds these modes' whole merges
    // to it too, stricter than the bound (a whole merge can pass the limit
    // by the slack KeyedSpool::reduce_resident states). A mode whose merges
    // all fail completes none.
    ++g_checks;
    CHECK((mode.abandons || hull.merge_max_reduced_bytes != 0) &&
              hull.merge_max_reduced_bytes <= limit,
          "[%s] %s: %llu bytes merged at once over the %llu byte limit", label.c_str(),
          mode.name, static_cast<unsigned long long>(hull.merge_max_reduced_bytes),
          static_cast<unsigned long long>(limit));
  }
  return got;
}

// Every state step of the fourth frame, in turn, fails with nothing left to
// spill: the frame's fold rethrows with the state as it was, and folding the
// frame again is exact. With `halved`, its group-bys fold in halves, so a
// failure after a half is in reports CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED instead. With
// `limit`, the failures are CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED (which callers retry as an
// exhaustion), and one after a half is in reports CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED
// all the same. `share` of `shares`: the failed steps whose index is `share`
// modulo `shares`, and the first step past the frame, which fails nothing.
void step_failures(Device& d, std::optional<std::uint32_t> key, Frames const& frames,
                   stage::Frame const& want, bool halved, bool limit = false,
                   std::uint64_t share = 0, std::uint64_t shares = 1) {
  auto const label = label_of(key);
  auto const fourth_frame_steps = [&] {
    Fixture f{d, key, true, true};
    stage::StageRuntimeTestHooks hooks;
    if (halved) hooks.aggregate_group_rows = 1000;
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::AggregateState state{f.plan, f.aggregate};
    std::uint64_t before = 0;
    for (std::size_t i = 0; i < frames.chunks.size() && i <= 3; ++i) {
      if (i == 3) before = hooks.aggregate_steps;
      state.accumulate(f.env, frames.chunks[i]);
    }
    stage::set_stage_runtime_test_hooks(nullptr);
    return hooks.aggregate_steps - before;
  }();
  ++g_checks;
  CHECK(fourth_frame_steps >= shares, "[%s] %llu steps in the fourth frame for %llu shares",
        label.c_str(), static_cast<unsigned long long>(fourth_frame_steps),
        static_cast<unsigned long long>(shares));
  std::size_t retried = 0;
  std::size_t partial = 0;
  for (std::uint64_t step = 1;; ++step) {
    if (step <= fourth_frame_steps && (step - 1) % shares != share) continue;
    Fixture f{d, key, true, true};
    stage::StageRuntimeTestHooks hooks;
    if (halved) hooks.aggregate_group_rows = 1000;
    hooks.aggregate_fail_limit = limit;
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::AggregateState state{f.plan, f.aggregate};
    bool failed = false;
    bool broken = false;
    for (std::size_t i = 0; i < frames.chunks.size() && !broken; ++i) {
      if (i == 3) hooks.aggregate_fail_from = hooks.aggregate_steps + step;
      try {
        state.accumulate(f.env, frames.chunks[i]);
      } catch (rmm::out_of_memory const&) {
        failed = true;
        hooks.aggregate_fail_from = 0;
        state.accumulate(f.env, frames.chunks[i]);
      } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
        if (limit && error.status() == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) {
          failed = true;
          hooks.aggregate_fail_from = 0;
          state.accumulate(f.env, frames.chunks[i]);
        } else {
          CHECK(halved && error.status() == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
                "[%s] step %llu: status %d", label.c_str(), static_cast<unsigned long long>(step),
                static_cast<int>(error.status()));
          failed = broken = true;
        }
      }
      hooks.aggregate_fail_from = 0;
    }
    if (!failed) {
      stage::set_stage_runtime_test_hooks(nullptr);
      break;
    }
    if (broken) {
      ++partial;
      stage::set_stage_runtime_test_hooks(nullptr);
      continue;
    }
    ++retried;
    auto const got = state.finish(f.env);
    stage::set_stage_runtime_test_hooks(nullptr);
    ++g_checks;
    CHECK(same_groups(d, want, got) &&
              state.accumulated_rows() == static_cast<std::uint64_t>(kRows),
          "[%s] step %llu failed%s: retry not exact, rows %llu", label.c_str(),
          static_cast<unsigned long long>(step), halved ? " (halved)" : "",
          static_cast<unsigned long long>(state.accumulated_rows()));
  }
  std::printf("[%s] share %llu/%llu of a frame's %llu steps failed%s%s: %zu retried exactly, "
              "%zu folded in part\n",
              label.c_str(), static_cast<unsigned long long>(share),
              static_cast<unsigned long long>(shares),
              static_cast<unsigned long long>(fourth_frame_steps),
              halved ? " (halved group-bys)" : "", limit ? " (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED)" : "", retried,
              partial);
  std::fflush(stdout);
  ++g_checks;
  CHECK(retried >= (shares == 1 ? 3u : 1u) && (!halved || partial != 0),
        "[%s] %zu steps retried, %zu partial", label.c_str(), retried, partial);
}

// One frame of every row under no headroom, whose relief partition runs out
// of device memory at its first piece: the state spills as one range and
// partitions again from the host within the same relief, so it is
// partitioned before the finish (with no later frame to relieve again).
void relief_retry(Device& d, std::optional<std::uint32_t> key, Frames const& frames,
                  stage::Frame const& want) {
  auto const label = label_of(key);
  Fixture f{d, key, true, true};
  stage::StageRuntimeTestHooks hooks;
  hooks.hull_device_headroom = 1;
  hooks.hull_bytes_floor = 48 << 10;
  hooks.split_fail_at = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  state.accumulate(f.env, frames.whole);
  auto const bits = f.env.hull.partition_bits;
  auto const spilled = f.env.hull.spilled_rows;
  auto const got = state.finish(f.env);
  stage::set_stage_runtime_test_hooks(nullptr);
  std::printf("[%s] relief partition out of memory, retried: bits %llu, spilled %llu rows\n",
              label.c_str(), static_cast<unsigned long long>(bits),
              static_cast<unsigned long long>(spilled));
  std::fflush(stdout);
  ++g_checks;
  CHECK(same_groups(d, want, got), "[%s] relief retry: groups differ", label.c_str());
  ++g_checks;
  CHECK(hooks.split_fail_at == 0 && bits != 0 && spilled != 0,
        "[%s] relief retry: failure %llu left, bits %llu, spilled %llu", label.c_str(),
        static_cast<unsigned long long>(hooks.split_fail_at),
        static_cast<unsigned long long>(bits), static_cast<unsigned long long>(spilled));
}

// A row-local stage run by the finish on each part: a filter on COUNT(*)
// over a partitioned, all-spilled state finished one range at a time equals
// the filter over the unspilled groups, and each part's row ids continue the
// parts before it.
void finish_parts(Device& d, std::uint32_t key, Frames const& frames, stage::Frame const& want) {
  auto const label = label_of(key);
  auto const bound_value = total_rows(d, want, 1) / want.rows;
  auto const keep = [&](stage::Env& env, stage::Frame const& rows) {
    ::cudf::numeric_scalar<std::int64_t> bound{bound_value, true, d.stream(), d.mr()};
    auto const mask =
        ::cudf::binary_operation(rows.columns[1].view, bound, ::cudf::binary_operator::GREATER,
                               ::cudf::data_type{::cudf::type_id::BOOL8}, d.stream(), d.mr());
    return stage::filter_relation(env, rows, mask->view());
  };
  Fixture f{d, key, true, true};
  stage::StageRuntimeTestHooks hooks;
  hooks.hull_partition_bits = 3;
  hooks.hull_spill_ranges = std::numeric_limits<std::uint64_t>::max();
  hooks.hull_finish_ranges = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  for (auto const& frame : frames.chunks) state.accumulate(f.env, frame);
  std::size_t parts = 0;
  std::uint64_t next = 0;
  bool continued = true;
  auto const got = state.finish(f.env, [&](stage::Frame const& part) {
    ++parts;
    continued = continued && part.dense_first == next;
    next += static_cast<std::uint64_t>(part.rows);
    return keep(f.env, part);
  });
  stage::set_stage_runtime_test_hooks(nullptr);
  auto const expected = keep(f.env, want);
  std::printf("[%s] filter per finish part: %zu parts, %d of %d groups kept\n", label.c_str(),
              parts, got.rows, want.rows);
  std::fflush(stdout);
  ++g_checks;
  CHECK(same_groups(d, expected, got) && parts > 1 && continued &&
            next == static_cast<std::uint64_t>(want.rows) && expected.rows > 0 &&
            expected.rows < want.rows,
        "[%s] filter per finish part: %zu parts, rows %llu, kept %d of %d", label.c_str(), parts,
        static_cast<unsigned long long>(next), got.rows, expected.rows);
}

// A finish whose steps of `groups` or more groups run out of device memory,
// with nothing left to spill, narrows each step (SpoolSet::finish_next):
// with two, down to ranges of one group (in parts by a second key hash where
// groups share every range bit), exactly the unconstrained groups; with
// one, the first step of one group that fails is rethrown. Run `run` of
// kNarrowedFinishRuns: 0 fails with allocation failures and 1 with
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, steps of two groups; 2 fails steps of one group.
constexpr std::size_t kNarrowedFinishRuns = 3;

void narrowed_finish(Device& d, std::uint32_t key, Frames const& frames,
                     stage::Frame const& want, std::size_t run) {
  CHECK(run < kNarrowedFinishRuns, "narrowed finish run %zu does not exist", run);
  auto const label = label_of(key);
  if (run < 2) {
    auto const limit = run == 1;
    Fixture f{d, key, true, true};
    stage::StageRuntimeTestHooks hooks;
    hooks.aggregate_finish_groups = 2;
    hooks.aggregate_fail_limit = limit;
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::AggregateState state{f.plan, f.aggregate};
    for (auto const& frame : frames.chunks) state.accumulate(f.env, frame);
    auto const got = state.finish(f.env);
    stage::set_stage_runtime_test_hooks(nullptr);
    std::printf(
        "[%s] finish steps of two groups fail%s: %llu narrowings, %llu ranges, %llu in parts\n",
        label.c_str(), limit ? " (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED)" : "",
        static_cast<unsigned long long>(f.env.hull.finish_narrowings),
        static_cast<unsigned long long>(f.env.hull.finish_ranges),
        static_cast<unsigned long long>(f.env.hull.parted_finishes));
    std::fflush(stdout);
    ++g_checks;
    CHECK(same_groups(d, want, got) && f.env.hull.finish_narrowings != 0 &&
              f.env.hull.finish_ranges >= static_cast<std::uint64_t>(want.rows),
          "[%s] narrowed finish%s: groups differ, or %llu narrowings over %llu ranges",
          label.c_str(), limit ? " (limit)" : "",
          static_cast<unsigned long long>(f.env.hull.finish_narrowings),
          static_cast<unsigned long long>(f.env.hull.finish_ranges));
    return;
  }
  Fixture f{d, key, true, true};
  stage::StageRuntimeTestHooks hooks;
  hooks.aggregate_finish_groups = 1;
  hooks.aggregate_fail_limit = true;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  for (auto const& frame : frames.chunks) state.accumulate(f.env, frame);
  int status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  try {
    static_cast<void>(state.finish(f.env));
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    status = static_cast<int>(error.status());
  }
  stage::set_stage_runtime_test_hooks(nullptr);
  ++g_checks;
  CHECK(status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED && f.env.hull.finish_narrowings != 0,
        "[%s] a group that does not fit: status %d after %llu narrowings", label.c_str(), status,
        static_cast<unsigned long long>(f.env.hull.finish_narrowings));
  std::printf("[%s] a group that does not fit alone is refused after %llu narrowings\n",
              label.c_str(), static_cast<unsigned long long>(f.env.hull.finish_narrowings));
  std::fflush(stdout);
}

// The status a finish ended with: CUGEO_GEOMETRY_CUDF_SUCCESS, its StatusError's status,
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED for rmm::out_of_memory, CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE for
// any other exception (`what` holds its message).
int finish_status(stage::AggregateState& state, stage::Env& env, stage::Frame& got,
                  std::string& what) {
  try {
    got = state.finish(env);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
    what = error.what();
    return static_cast<int>(error.status());
  } catch (rmm::out_of_memory const& error) {
    what = error.what();
    return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
  } catch (std::exception const& error) {
    what = error.what();
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

// A lone range (the state never partitioned) whose finish step runs out of
// device memory before it finalizes, so its groups are not counted, with
// nothing to spill: the range is split by range bits and run again, exactly
// the unconstrained groups. With every finish step failing so, the range is
// split to KeyedSpool::kMaximumDepth and refused there, never finished in
// parts.
void uncounted_finish(Device& d, std::uint32_t key, Frames const& frames,
                      stage::Frame const& want) {
  auto const label = label_of(key);
  for (int const run : {0, 1, 2}) {
    auto const every = run == 2;
    Fixture f{d, key, true, true};
    stage::StageRuntimeTestHooks hooks;
    hooks.aggregate_fail_limit = run != 0;
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::AggregateState state{f.plan, f.aggregate};
    for (auto const& frame : frames.chunks) state.accumulate(f.env, frame);
    auto const one_range = f.env.hull.partition_bits == 0;
    if (every) {
      hooks.aggregate_fail_from = hooks.aggregate_steps + 1;
    } else {
      hooks.aggregate_fail_steps = 1;
    }
    stage::Frame got;
    std::string what;
    auto const status = finish_status(state, f.env, got, what);
    stage::set_stage_runtime_test_hooks(nullptr);
    auto const& hull = f.env.hull;
    std::printf("[%s] a lone range's finish step fails before finalizing%s: status %d, %llu "
                "narrowings, %llu splits, depth %llu, %llu in parts\n",
                label.c_str(), every ? ", every step" : run != 0 ? " (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED)" : "",
                status, static_cast<unsigned long long>(hull.finish_narrowings),
                static_cast<unsigned long long>(hull.splits),
                static_cast<unsigned long long>(hull.max_depth),
                static_cast<unsigned long long>(hull.parted_finishes));
    std::fflush(stdout);
    ++g_checks;
    if (every) {
      CHECK(one_range && status == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED &&
                hull.max_depth == stage::KeyedSpool::kMaximumDepth && hull.parted_finishes == 0,
            "[%s] uncounted, every step: status %d (%s), depth %llu, %llu in parts",
            label.c_str(), status, what.c_str(), static_cast<unsigned long long>(hull.max_depth),
            static_cast<unsigned long long>(hull.parted_finishes));
    } else {
      CHECK(one_range && status == CUGEO_GEOMETRY_CUDF_SUCCESS && same_groups(d, want, got) &&
                hooks.aggregate_fail_steps == 0 && hull.splits != 0,
            "[%s] uncounted%s: status %d (%s), %llu splits", label.c_str(),
            run != 0 ? " (limit)" : "", status, what.c_str(),
            static_cast<unsigned long long>(hull.splits));
    }
  }
}
// What one section of a key's differential runs after the reference: the
// modes `part`, `part + parts`, ... of `modes`, or one of the other checks
// (narrowed_finish takes `part` as its run).
enum class Check { modes, relief, finish_parts, narrowed_finish, uncounted_finish, step_failures };

constexpr std::size_t kHalvedStepShares = 4;

void differential(Device& d, Data const& data, std::optional<std::uint32_t> key,
                  Frames const& frames, std::vector<Mode> const& modes, Check check,
                  std::size_t part = 0, std::size_t parts = 1) {
  auto const label = label_of(key);
  auto const count_column = key ? std::size_t{1} : std::size_t{0};
  // The reference: no hook; and every row in one frame.
  Fixture reference{d, key, true, true};
  stage::AggregateState chunked{reference.plan, reference.aggregate};
  for (auto const& frame : frames.chunks) chunked.accumulate(reference.env, frame);
  auto const want = chunked.finish(reference.env);
  stage::AggregateState whole{reference.plan, reference.aggregate};
  whole.accumulate(reference.env, frames.whole);
  auto const once = whole.finish(reference.env);
  ++g_checks;
  CHECK(same_groups(d, want, once), "[%s] chunked groups differ from one frame", label.c_str());
  ++g_checks;
  CHECK(total_rows(d, want, count_column) == static_cast<std::int64_t>(kRows) &&
            (key || want.rows == 1) && reference.env.hull.spilled_rows == 0,
        "[%s] reference: %d groups", label.c_str(), want.rows);
  // Every mode below equals this state bit for bit, so its Float8 sums
  // equal the exact ones too.
  std::size_t sensitive = 0;
  auto const exact = host_float_sums(data, key, sensitive);
  ++g_checks;
  CHECK(sensitive != 0, "[%s] no group's naive Float8 sum depends on the order", label.c_str());
  ++g_checks;
  CHECK(device_float_sums(d, want, key.has_value()) == exact,
        "[%s] reference: Float8 SUM/AVG differ from the host's exact sums", label.c_str());
  std::printf("[%s] reference: %d groups, Float8 sums exact (%zu groups' naive sums depend on "
              "the order)\n",
              label.c_str(), want.rows, sensitive);
  std::fflush(stdout);

  if (check == Check::modes) {
    for (auto i = part; i < modes.size(); i += parts) {
      static_cast<void>(run_mode(d, key, frames, modes[i], want));
    }
  }
  if (key && check == Check::relief) relief_retry(d, key, frames, want);
  if (key && check == Check::finish_parts) finish_parts(d, *key, frames, want);
  if (key && check == Check::narrowed_finish) narrowed_finish(d, *key, frames, want, part);
  if (key && check == Check::uncounted_finish) uncounted_finish(d, *key, frames, want);
  if (check == Check::step_failures) {
    // Part 0 fails every step; the parts after it fail the halved steps in
    // kHalvedStepShares shares, first with allocation failures, then with
    // CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED.
    if (part == 0) {
      step_failures(d, key, frames, want, false);
    } else {
      auto const share = (part - 1) % kHalvedStepShares;
      auto const limit = (part - 1) / kHalvedStepShares == 1;
      step_failures(d, key, frames, want, true, limit, share, kHalvedStepShares);
    }
  }
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "complete");
}

// The device pool's reserve, returned: one byte each time (counted).
std::uint64_t return_reserve(void* state) noexcept {
  ++*static_cast<std::uint64_t*>(state);
  return 1;
}

// Frames of `data`'s rows with every tip NULL: no Float8 SUM(tip) side row
// in any range.
Frames tipless_frames(Device& d, Data data) {
  for (auto& tip : data.tip) tip = std::nullopt;
  Fixture builder{d, kScore, true, true};
  auto const zones = zone_frame(d, builder.env, data);
  Frames frames;
  for (std::size_t i = 0; i < kFrames; ++i) {
    frames.chunks.push_back(rows_frame(d, builder.env, data, zones, kRows * i / kFrames,
                                       kRows * (i + 1) / kFrames));
  }
  frames.whole = rows_frame(d, builder.env, data, zones, 0, kRows);
  return frames;
}

// The narrowed finish (narrowed_finish) of a key some of whose groups share
// every range bit, so a range is finished in parts, over rows whose
// SUM(tip) side is empty there (its take has no columns), with the parts'
// concatenation running out of device memory once: the range's rows go
// back and the step runs again on the device pool's returned reserve.
// Exactly the unconstrained groups of the same rows.
void parted_finish(Device& d, std::uint32_t key, Data const& data) {
  auto const label = label_of(key);
  auto const tipless = tipless_frames(d, data);
  Fixture reference{d, key, true, true};
  stage::AggregateState unconstrained{reference.plan, reference.aggregate};
  for (auto const& frame : tipless.chunks) unconstrained.accumulate(reference.env, frame);
  auto const want = unconstrained.finish(reference.env);
  Fixture f{d, key, true, true};
  std::uint64_t reserves{};
  f.env.release_device_reserve = return_reserve;
  f.env.device_headroom_state = &reserves;
  stage::StageRuntimeTestHooks hooks;
  hooks.aggregate_finish_groups = 2;
  hooks.finish_concat_failures = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  for (auto const& frame : tipless.chunks) state.accumulate(f.env, frame);
  stage::Frame got;
  std::string what;
  auto const status = finish_status(state, f.env, got, what);
  stage::set_stage_runtime_test_hooks(nullptr);
  auto const parted = f.env.hull.parted_finishes;
  std::printf("[%s] finish in parts, every tip NULL, concatenation out of memory once: status "
              "%d, %llu in parts, %d of %d groups\n",
              label.c_str(), status, static_cast<unsigned long long>(parted),
              status == CUGEO_GEOMETRY_CUDF_SUCCESS ? got.rows : 0, want.rows);
  std::fflush(stdout);
  ++g_checks;
  CHECK(status == CUGEO_GEOMETRY_CUDF_SUCCESS && same_groups(d, want, got) && parted != 0 &&
            hooks.finish_concat_failures == 0,
        "[%s] finish in parts: status %d (%s), %llu in parts, %llu concatenation failures left",
        label.c_str(), status, what.c_str(), static_cast<unsigned long long>(parted),
        static_cast<unsigned long long>(hooks.finish_concat_failures));
}

// Trip rows [begin, end) in the ORDERED program's Read layout.
stage::Frame trip_frame(Device& d, stage::Env& env, Data const& data, std::size_t begin,
                        std::size_t end) {
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(end - begin);
  std::vector<Opt64> ids;
  for (auto r = begin; r < end; ++r) ids.push_back(static_cast<std::int64_t>(r));
  frame.columns.push_back(
      value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids)));
  frame.columns.push_back(value(strings(d, part(data.vendor, begin, end))));
  frame.columns.push_back(value(
      fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, part(data.tip, begin, end))));
  frame.columns.push_back(value(
      fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, part(data.fee, begin, end))));
  frame.row_ids = stage::dense_row_ids(env, static_cast<std::int64_t>(begin), frame.rows);
  frame.dense_first = begin;
  return frame;
}

// The ORDERED program's AVG(fee) per vendor, from the rows on the host, in
// vendor order (NULL first; std::optional and byte order, as the sort).
// Fees are multiples of 1/64 under 2^14 in magnitude, so a Float64 sum of up
// to kRows of them is exact and the mean is one rounding. NaN, or both
// infinities, give NaN; one infinity gives it; no value gives NULL.
std::vector<OptF> host_average_fee(Data const& data) {
  struct Sum final {
    double finite{};
    std::uint64_t count{};
    bool nan{}, positive{}, negative{};
  };
  std::map<OptS, Sum> sums;
  for (std::size_t r = 0; r < kRows; ++r) {
    auto& sum = sums[data.vendor[r]];
    if (!data.fee[r]) continue;
    auto const fee = *data.fee[r];
    ++sum.count;
    if (std::isnan(fee)) sum.nan = true;
    else if (fee == kInf) sum.positive = true;
    else if (fee == -kInf) sum.negative = true;
    else sum.finite += fee;
  }
  std::vector<OptF> out;
  for (auto const& [vendor, sum] : sums) {
    if (sum.count == 0) out.emplace_back();
    else if (sum.nan || (sum.positive && sum.negative)) out.emplace_back(kNaN);
    else if (sum.positive || sum.negative) out.emplace_back(sum.positive ? kInf : -kInf);
    else out.emplace_back(sum.finite / static_cast<double>(sum.count));
  }
  return out;
}

// Whether the finalized ORDERED groups' AVG(fee) (column 3), in vendor order
// (column 0), is `want` (zeros of either sign equal, NaN equal to NaN).
bool same_average_fee(Device& d, stage::Frame const& result, std::vector<OptF> const& want) {
  if (static_cast<std::size_t>(result.rows) != want.size()) return false;
  auto const sorted = ::cudf::sort_by_key(
      ::cudf::table_view{{result.columns[3].view}}, ::cudf::table_view{{result.columns[0].view}},
      {::cudf::order::ASCENDING}, {::cudf::null_order::BEFORE}, d.stream(), d.mr());
  auto const average = sorted->get_column(0).view();
  auto const nulls = ::cudf::is_null(average, d.stream(), d.mr());
  std::vector<double> values(want.size());
  std::vector<std::uint8_t> is_null(want.size());
  CHECK(cudaMemcpyAsync(values.data(), average.data<double>(), values.size() * sizeof(double),
                        cudaMemcpyDeviceToHost, d.raw) == cudaSuccess &&
            cudaMemcpyAsync(is_null.data(), nulls->view().data<bool>(), is_null.size(),
                            cudaMemcpyDeviceToHost, d.raw) == cudaSuccess &&
            cudaStreamSynchronize(d.raw) == cudaSuccess,
        "copy AVG(fee)");
  for (std::size_t i = 0; i < want.size(); ++i) {
    if ((is_null[i] != 0) != !want[i]) return false;
    if (!want[i]) continue;
    auto const got = values[i];
    if (std::isnan(*want[i]) ? !std::isnan(got) : got != *want[i]) return false;
  }
  return true;
}

// An ORDERED Float8 AVG state stays resident: under no device
// headroom, with group-bys folded in halves, with every step of a frame
// failing in turn and with a failing finish, it folds bit for bit as the
// unconstrained state, and as one frame of every row. `part` 0 runs the
// one-frame, host-mean and failed-finish checks; part p in 1..kOrderedStepShares
// fails the fourth frame's steps s with (s - 1) % kOrderedStepShares == p - 1;
// part kOrderedCappedPart folds the first `capped_frames` frames under no
// headroom with halved group-bys.
constexpr std::uint64_t kOrderedStepShares = 4;
constexpr std::uint64_t kOrderedCappedPart = kOrderedStepShares + 1;

void ordered_average(Device& d, Data const& data, std::uint64_t part,
                     std::size_t capped_frames = kFrames / 4) {
  Fixture builder{d, Fixture::Ordered{}};
  std::vector<stage::Frame> chunks;
  auto const frames = part == kOrderedCappedPart ? capped_frames : kFrames;
  for (std::size_t i = 0; i < frames; ++i) {
    chunks.push_back(trip_frame(d, builder.env, data, kRows * i / kFrames,
                                kRows * (i + 1) / kFrames));
  }
  auto const run = [&](auto const& set, std::size_t fail_at, std::uint64_t fail_from,
                       std::size_t& failures) {
    Fixture f{d, Fixture::Ordered{}};
    stage::StageRuntimeTestHooks hooks;
    set(hooks);
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::AggregateState state{f.plan, f.aggregate};
    for (std::size_t i = 0; i < chunks.size(); ++i) {
      if (i + 1 == fail_at) hooks.aggregate_fail_from = hooks.aggregate_steps + fail_from;
      try {
        state.accumulate(f.env, chunks[i]);
      } catch (rmm::out_of_memory const&) {
        ++failures;
        hooks.aggregate_fail_from = 0;
        state.accumulate(f.env, chunks[i]);
      }
      hooks.aggregate_fail_from = 0;
    }
    auto result = state.finish(f.env);
    stage::set_stage_runtime_test_hooks(nullptr);
    return std::make_pair(std::move(result), f.env.hull.group_splits);
  };
  std::size_t failures = 0;
  auto const none = [](auto&) {};
  auto const [want, unused] = run(none, 0, 0, failures);
  static_cast<void>(unused);
  if (part == kOrderedCappedPart) {
    auto const [capped, splits] = run(
        [](auto& h) {
          h.hull_device_headroom = 1;
          h.hull_bytes_floor = 1;
          h.aggregate_group_rows = 700;
        },
        0, 0, failures);
    ++g_checks;
    CHECK(same_groups(d, want, capped) && splits != 0,
          "ORDERED AVG: no headroom and halved group-bys (%llu splits) differ",
          static_cast<unsigned long long>(splits));
    std::printf("ORDERED AVG: %d groups; no headroom with %llu halved group-bys\n", want.rows,
                static_cast<unsigned long long>(splits));
    return;
  }
  if (part != 0) {
    auto const fourth_frame_steps = [&] {
      Fixture f{d, Fixture::Ordered{}};
      stage::StageRuntimeTestHooks hooks;
      stage::set_stage_runtime_test_hooks(&hooks);
      stage::AggregateState state{f.plan, f.aggregate};
      std::uint64_t before = 0;
      for (std::size_t i = 0; i < chunks.size() && i <= 3; ++i) {
        if (i == 3) before = hooks.aggregate_steps;
        state.accumulate(f.env, chunks[i]);
      }
      stage::set_stage_runtime_test_hooks(nullptr);
      return hooks.aggregate_steps - before;
    }();
    ++g_checks;
    CHECK(fourth_frame_steps >= kOrderedStepShares,
          "ORDERED AVG: %llu steps in the fourth frame",
          static_cast<unsigned long long>(fourth_frame_steps));
    std::size_t steps = 0;
    for (std::uint64_t step = 1;; ++step) {
      if (step <= fourth_frame_steps && (step - 1) % kOrderedStepShares != part - 1) continue;
      std::size_t failed = 0;
      auto const [got, halves] = run(none, 4, step, failed);
      static_cast<void>(halves);
      if (failed == 0) break;
      ++steps;
      ++g_checks;
      CHECK(same_groups(d, want, got), "ORDERED AVG: step %llu failed, retry not exact",
            static_cast<unsigned long long>(step));
    }
    std::printf("ORDERED AVG: share %llu of %llu: %zu failing steps retried exactly\n",
                static_cast<unsigned long long>(part - 1),
                static_cast<unsigned long long>(kOrderedStepShares), steps);
    ++g_checks;
    CHECK(steps >= 1, "ORDERED AVG: %zu failing steps", steps);
    return;
  }
  Fixture f{d, Fixture::Ordered{}};
  stage::AggregateState whole{f.plan, f.aggregate};
  whole.accumulate(f.env, trip_frame(d, f.env, data, 0, kRows));
  ++g_checks;
  CHECK(same_groups(d, want, whole.finish(f.env)) && want.rows > 30,
        "ORDERED AVG: chunked fold differs from one frame (%d groups)", want.rows);
  auto const average_fee = host_average_fee(data);
  ++g_checks;
  CHECK(same_average_fee(d, want, average_fee),
        "ORDERED AVG: AVG(fee) differs from the host's exact mean");

  // A finish that runs out of device memory puts its digit rows back and
  // runs again on the device pool's returned reserve (the state has nothing
  // it can spill): bit for bit the unconstrained fold.
  Fixture g{d, Fixture::Ordered{}};
  std::uint64_t reserves{};
  g.env.release_device_reserve = return_reserve;
  g.env.device_headroom_state = &reserves;
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{g.plan, g.aggregate};
  for (auto const& chunk : chunks) state.accumulate(g.env, chunk);
  auto const side_rows = state.side_rows();
  hooks.aggregate_fail_steps = 1;
  auto const finished = state.finish(g.env);
  stage::set_stage_runtime_test_hooks(nullptr);
  ++g_checks;
  CHECK(same_groups(d, want, finished) && same_average_fee(d, finished, average_fee) &&
            hooks.aggregate_fail_steps == 0 &&
            g.env.hull.room_retries == 1 && reserves != 0,
        "ORDERED AVG: a failed finish, retried, differs (%llu failures left, %llu retries)",
        static_cast<unsigned long long>(hooks.aggregate_fail_steps),
        static_cast<unsigned long long>(g.env.hull.room_retries));
  // The finish that returned consumed the digit rows; the failed one had
  // put them back.
  ++g_checks;
  CHECK(side_rows != 0 && state.side_rows() == 0,
        "ORDERED AVG: %llu digit rows held after the finish, %llu before",
        static_cast<unsigned long long>(state.side_rows()),
        static_cast<unsigned long long>(side_rows));
  std::printf("ORDERED AVG: a failed finish retried exactly\n");
}

struct KeyedData final {
  std::vector<OptS> vendor, amount;
  std::vector<Opt64> bucket;
  std::vector<OptF> tip, fee, band, swing;
  std::size_t rows() const { return vendor.size(); }
};

// The amounts' texts and, per text, its canonical NUMERIC value: texts of
// one value form one group.
std::vector<std::pair<char const*, char const*>> const kAmounts{
    {"1.5", "1.5"},   {"1.50", "1.5"}, {"-0", "0"},     {"0", "0"},
    {"0.000", "0"},   {"2.25", "2.25"}, {"2.250", "2.25"}, {"-7", "-7"},
    {"12345678901234567890.125", "12345678901234567890.125"}};

// `rows` rows; row r's bucket is bucket(r, g).
KeyedData keyed_data(std::size_t rows, std::function<Opt64(std::size_t, Lcg&)> const& bucket) {
  KeyedData data;
  Lcg g{97531};
  for (std::size_t r = 0; r < rows; ++r) {
    data.vendor.emplace_back();
    if (g.next(9) != 0) data.vendor.back() = "v" + std::to_string(g.next(23));
    data.tip.push_back(measure(g));
    data.fee.push_back(measure(g));
    data.bucket.push_back(bucket(r, g));
    switch (g.next(10)) {
      case 0: data.band.emplace_back(); break;
      case 1: data.band.push_back(kNaN); break;
      case 2: data.band.push_back(-kNaN); break;
      case 3: data.band.push_back(-0.0); break;
      case 4: data.band.push_back(0.0); break;
      default:
        data.band.push_back(static_cast<double>(static_cast<std::int64_t>(g.next(31)) - 15) * 0.5);
    }
    auto const amount = g.next(kAmounts.size() + 1);
    data.amount.emplace_back();
    if (amount < kAmounts.size()) data.amount.back() = kAmounts[amount].first;
    data.swing.push_back(swing(g));
  }
  return data;
}

Opt64 random_bucket(std::size_t, Lcg& g) {
  return g.next(20) == 0 ? Opt64{} : Opt64{static_cast<std::int64_t>(g.next(400)) - 200};
}

// Rows [begin, end) of `data` in the keyed ORDERED program's Read layout.
stage::Frame keyed_frame(Device& d, stage::Env& env, KeyedData const& data, std::size_t begin,
                         std::size_t end) {
  auto const f64 = ::cudf::data_type{::cudf::type_id::FLOAT64};
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(end - begin);
  std::vector<Opt64> ids;
  for (auto r = begin; r < end; ++r) ids.push_back(static_cast<std::int64_t>(r));
  frame.columns.push_back(
      value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids)));
  frame.columns.push_back(value(strings(d, part(data.vendor, begin, end))));
  frame.columns.push_back(value(fixed<double>(d, f64, part(data.tip, begin, end))));
  frame.columns.push_back(value(fixed<double>(d, f64, part(data.fee, begin, end))));
  frame.columns.push_back(value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64},
                                                    part(data.bucket, begin, end))));
  frame.columns.push_back(value(fixed<double>(d, f64, part(data.band, begin, end))));
  frame.columns.push_back(value(strings(d, part(data.amount, begin, end))));
  frame.columns.push_back(value(fixed<double>(d, f64, part(data.swing, begin, end))));
  frame.row_ids = stage::dense_row_ids(env, static_cast<std::int64_t>(begin), frame.rows);
  frame.dense_first = begin;
  return frame;
}

// `data` cut at `cuts` (ascending row positions, the last one rows()).
std::vector<stage::Frame> keyed_frames(Device& d, stage::Env& env, KeyedData const& data,
                                       std::vector<std::size_t> const& cuts) {
  std::vector<stage::Frame> frames;
  std::size_t begin = 0;
  for (auto const end : cuts) {
    frames.push_back(keyed_frame(d, env, data, begin, end));
    begin = end;
  }
  return frames;
}

std::vector<std::size_t> even_cuts(std::size_t rows, std::size_t frames) {
  std::vector<std::size_t> cuts;
  for (std::size_t i = 1; i <= frames; ++i) cuts.push_back(rows * i / frames);
  return cuts;
}

// A group's result as the oracle compares it: its row count and each
// ORDERED AVG's bits (NaN as one value; NULL as none).
using GroupResult = std::tuple<std::int64_t, std::optional<std::uint64_t>,
                               std::optional<std::uint64_t>>;

// PostgreSQL's ORDERED AVG of each group under `keys`, folded on the host in
// row order (float8_accum: N and Sx = Sx + x, rounded at each step; the
// average Sx / N), with SQL grouping: NULL keys equal, -0 = +0, NaN = NaN,
// NUMERIC keys by value. The values never overflow, so no fold raises.
std::vector<GroupResult> host_ordered(KeyedData const& data,
                                      std::vector<std::uint32_t> const& keys) {
  struct Fold final {
    std::int64_t rows{};
    double swing_count{}, swing_sum{}, tip_count{}, tip_sum{};
  };
  auto const key_text = [&](std::uint32_t key, std::size_t r) -> OptS {
    switch (key) {
      case kBucket:
        return data.bucket[r] ? OptS{std::to_string(*data.bucket[r])} : std::nullopt;
      case trip::kVendor: return data.vendor[r];
      case kBand: {
        if (!data.band[r]) return std::nullopt;
        auto const band = *data.band[r];
        if (std::isnan(band)) return "NaN";
        char text[64];
        std::snprintf(text, sizeof text, "%a", band == 0.0 ? 0.0 : band);
        return text;
      }
      case kAmount:
        if (!data.amount[r]) return std::nullopt;
        for (auto const& [text, canonical] : kAmounts) {
          if (*data.amount[r] == text) return canonical;
        }
        return std::nullopt;
      default: return std::nullopt;
    }
  };
  std::map<std::vector<OptS>, Fold> folds;
  if (keys.empty()) folds[{}];
  for (std::size_t r = 0; r < data.rows(); ++r) {
    std::vector<OptS> key;
    for (auto const k : keys) key.push_back(key_text(k, r));
    auto& fold = folds[key];
    ++fold.rows;
    if (data.swing[r]) {
      fold.swing_count += 1.0;
      fold.swing_sum += *data.swing[r];
    }
    if (data.tip[r]) {
      fold.tip_count += 1.0;
      fold.tip_sum += *data.tip[r];
    }
  }
  std::vector<GroupResult> out;
  for (auto const& [key, fold] : folds) {
    auto const average = [](double count, double sum) {
      return count == 0.0 ? OptF{} : OptF{sum / count};
    };
    out.emplace_back(fold.rows, float_bits(average(fold.swing_count, fold.swing_sum)),
                     float_bits(average(fold.tip_count, fold.tip_sum)));
  }
  std::sort(out.begin(), out.end());
  return out;
}

// The finalized groups of the keyed ORDERED program with `keys` key columns,
// as host_ordered() gives them.
std::vector<GroupResult> device_ordered(Device& d, stage::Frame const& result, std::size_t keys) {
  auto const rows = host_column<std::int64_t>(d, result.columns[keys].view);
  auto const swings = host_column<double>(d, result.columns[keys + 1].view);
  auto const tips = host_column<double>(d, result.columns[keys + 2].view);
  std::vector<GroupResult> out;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    out.emplace_back(rows[i].value_or(-1), float_bits(swings[i]), float_bits(tips[i]));
  }
  std::sort(out.begin(), out.end());
  return out;
}

// The carried state's shape after the last committed frame, from the hooks.
struct Carried final {
  std::uint64_t levels, groups, capacity, merges, skipped, scratch, state_merges;
  static Carried of(stage::StageRuntimeTestHooks const& h) {
    return {h.ordered_levels, h.ordered_groups,       h.ordered_capacity,
            h.ordered_level_merges, h.ordered_skipped_merges, h.ordered_scratch_rows,
            h.aggregate_state_merges};
  }
  bool operator==(Carried const&) const = default;
};

// Folds `frames` into a keyed ORDERED state under `hooks`, calling
// after(i) once frame i is in; then finishes it.
stage::Frame fold_keyed(Device& d, std::vector<std::uint32_t> const& keys,
                        std::vector<stage::Frame> const& frames,
                        stage::StageRuntimeTestHooks& hooks,
                        std::function<void(std::size_t)> const& after = {}) {
  Fixture f{d, Fixture::OrderedKeys{keys}};
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  for (std::size_t i = 0; i < frames.size(); ++i) {
    state.accumulate(f.env, frames[i]);
    if (after) after(i);
  }
  auto result = state.finish(f.env);
  stage::set_stage_runtime_test_hooks(nullptr);
  return result;
}

// Oracle: one frame of every row and the host's row-order fold, bit for bit.
void ordered_key_shapes(Device& d) {
  constexpr std::size_t kKeyedRows = 6000;
  auto const data = keyed_data(kKeyedRows, random_bucket);
  Fixture builder{d, Fixture::OrderedKeys{}};
  auto const whole = keyed_frames(d, builder.env, data, {kKeyedRows});
  auto const even = keyed_frames(d, builder.env, data, even_cuts(kKeyedRows, 24));
  std::vector<std::size_t> uneven;
  for (std::size_t end = 1, step = 1; end < kKeyedRows; step = step * 3 % 211 + 1) {
    uneven.push_back(end);
    end += step;
  }
  uneven.push_back(kKeyedRows);
  auto const ragged = keyed_frames(d, builder.env, data, uneven);
  std::vector<std::pair<char const*, std::vector<std::uint32_t>>> const shapes{
      {"Int64 key", {kBucket}},
      {"Text key", {trip::kVendor}},
      {"Float64 key (-0, +0, NaN)", {kBand}},
      {"NUMERIC key", {kAmount}},
      {"four keys", {kBucket, trip::kVendor, kBand, kAmount}},
      {"no key", {}}};
  for (auto const& [name, keys] : shapes) {
    stage::StageRuntimeTestHooks hooks;
    auto const one = fold_keyed(d, keys, whole, hooks);
    auto const want = host_ordered(data, keys);
    ++g_checks;
    CHECK(device_ordered(d, one, keys.size()) == want,
          "ORDERED %s: one frame differs from the host's fold in row order", name);
    for (auto const* frames : {&even, &ragged}) {
      stage::StageRuntimeTestHooks chunked;
      auto const got = fold_keyed(d, keys, *frames, chunked);
      ++g_checks;
      CHECK(same_groups(d, one, got) && device_ordered(d, got, keys.size()) == want,
            "ORDERED %s: %zu frames differ from one frame", name, frames->size());
    }
    std::printf("ORDERED %s: %d groups over 1, %zu and %zu frames equal the host's fold\n",
                name, one.rows, even.size(), ragged.size());
  }
}

// A frame whose groups all recur adds no level, runs no level merge (unless
// an earlier one was skipped), gathers only its own groups' states and
// merges no running-state rows; new groups grow the buffers to hold them.
void ordered_recurring(Device& d) {
  // 64 groups, every one in every frame of 256 rows.
  auto const data = keyed_data(2048, [](std::size_t r, Lcg&) {
    return Opt64{static_cast<std::int64_t>(r % 64)};
  });
  Fixture builder{d, Fixture::OrderedKeys{}};
  auto const frames = keyed_frames(d, builder.env, data, even_cuts(2048, 8));
  stage::StageRuntimeTestHooks hooks;
  Carried first{};
  bool recurring = true;
  auto const got = fold_keyed(d, {kBucket}, frames, hooks, [&](std::size_t i) {
    auto now = Carried::of(hooks);
    if (i == 0) {
      first = now;
      return;
    }
    auto expected = first;
    expected.scratch = first.scratch + 64 * i;
    recurring = recurring && now == expected;
  });
  ++g_checks;
  CHECK(recurring && first.levels == 1 && first.groups == 64 && first.capacity == 64 &&
            first.merges == 0 && first.scratch == 64 && first.state_merges == 0,
        "ORDERED recurring groups: a frame changed the carried state's shape (first frame: "
        "%llu levels, %llu groups, capacity %llu, %llu scratch rows)",
        static_cast<unsigned long long>(first.levels),
        static_cast<unsigned long long>(first.groups),
        static_cast<unsigned long long>(first.capacity),
        static_cast<unsigned long long>(first.scratch));
  ++g_checks;
  CHECK(device_ordered(d, got, 1) == host_ordered(data, {kBucket}),
        "ORDERED recurring groups: differ from the host's fold");

  // Two frames of 32 new groups each: the second's merge is skipped (out of
  // memory); a third frame of recurring groups does not retry it; a fourth
  // of 8 new groups runs it.
  auto const pairs = keyed_data(200, [](std::size_t r, Lcg&) {
    return Opt64{static_cast<std::int64_t>(r < 128 ? r / 2 : r < 192 ? r % 64 : r - 128)};
  });
  auto const parts = keyed_frames(d, builder.env, pairs, {64, 128, 192, 200});
  stage::StageRuntimeTestHooks skip;
  std::vector<Carried> shapes;
  auto const resumed = fold_keyed(d, {kBucket}, parts, skip, [&](std::size_t i) {
    shapes.push_back(Carried::of(skip));
    skip.ordered_fail_merges = i == 0;
  });
  ++g_checks;
  CHECK(shapes[1].levels == 2 && shapes[1].skipped == 1 && shapes[1].merges == 0 &&
            shapes[2].levels == 2 && shapes[2].merges == 0 && shapes[2].skipped == 1 &&
            shapes[3].levels == 2 && shapes[3].merges == 1 && shapes[3].groups == 72,
        "ORDERED skipped merge: levels %llu/%llu/%llu, merges %llu/%llu/%llu, skipped %llu/%llu",
        static_cast<unsigned long long>(shapes[1].levels),
        static_cast<unsigned long long>(shapes[2].levels),
        static_cast<unsigned long long>(shapes[3].levels),
        static_cast<unsigned long long>(shapes[1].merges),
        static_cast<unsigned long long>(shapes[2].merges),
        static_cast<unsigned long long>(shapes[3].merges),
        static_cast<unsigned long long>(shapes[1].skipped),
        static_cast<unsigned long long>(shapes[2].skipped));
  ++g_checks;
  CHECK(device_ordered(d, resumed, 1) == host_ordered(pairs, {kBucket}),
        "ORDERED skipped merge: differs from the host's fold");

  // 4 groups, then 40 new ones (more than twice the capacity), then one.
  auto const growing = keyed_data(90, [](std::size_t r, Lcg&) {
    return Opt64{static_cast<std::int64_t>(r < 8 ? r % 4 : r < 88 ? 4 + (r - 8) / 2 : 44)};
  });
  auto const grows = keyed_frames(d, builder.env, growing, {8, 88, 90});
  stage::StageRuntimeTestHooks grow;
  std::vector<std::uint64_t> capacity;
  auto const grown = fold_keyed(d, {kBucket}, grows, grow, [&](std::size_t) {
    capacity.push_back(grow.ordered_capacity);
  });
  std::vector<std::uint64_t> const doubled{4, 44, 88};
  ++g_checks;
  CHECK(capacity == doubled && grow.ordered_groups == 45,
        "ORDERED growth: capacities %llu, %llu, %llu for 4, 44 and 45 groups",
        static_cast<unsigned long long>(capacity[0]), static_cast<unsigned long long>(capacity[1]),
        static_cast<unsigned long long>(capacity[2]));
  ++g_checks;
  CHECK(device_ordered(d, grown, 1) == host_ordered(growing, {kBucket}),
        "ORDERED growth: differs from the host's fold");
  // The same frames with every growth past the groups out of memory: the
  // buffers grow to the groups' rows.
  stage::StageRuntimeTestHooks tight;
  tight.ordered_fail_spare_growth = true;
  std::vector<std::uint64_t> tight_capacity;
  auto const fitted = fold_keyed(d, {kBucket}, grows, tight, [&](std::size_t) {
    tight_capacity.push_back(tight.ordered_capacity);
  });
  std::vector<std::uint64_t> const exact{4, 44, 45};
  ++g_checks;
  CHECK(tight_capacity == exact,
        "ORDERED exact growth: capacities %llu, %llu, %llu for 4, 44 and 45 groups",
        static_cast<unsigned long long>(tight_capacity[0]),
        static_cast<unsigned long long>(tight_capacity[1]),
        static_cast<unsigned long long>(tight_capacity[2]));
  ++g_checks;
  CHECK(device_ordered(d, fitted, 1) == host_ordered(growing, {kBucket}),
        "ORDERED exact growth: differs from the host's fold");
  std::printf("ORDERED recurring groups: no level, merge or regroup; a skipped merge ran "
              "with the next new level; buffers grew to 44 and 88, or to 44 and 45 without "
              "spare room\n");
}

// New groups every frame: the levels stay within B(G) = floor(log2 G) + 1,
// and with every skippable level merge out of memory within 2 B(G), the
// frame that reaches that bound running its merges; the result is the same.
void ordered_level_bound(Device& d) {
  constexpr std::size_t kNewRows = 128 * 64;
  // Frame i (64 rows) holds 16 new groups, each four times.
  auto const data = keyed_data(kNewRows, [](std::size_t r, Lcg&) {
    return Opt64{static_cast<std::int64_t>(r / 64 * 16 + r % 16)};
  });
  Fixture builder{d, Fixture::OrderedKeys{}};
  auto const frames = keyed_frames(d, builder.env, data, even_cuts(kNewRows, 128));
  auto const bound = [](std::uint64_t groups) {
    return static_cast<std::uint64_t>(std::bit_width(groups));
  };
  stage::StageRuntimeTestHooks free;
  bool within = true;
  std::uint64_t most = 0;
  auto const want = fold_keyed(d, {kBucket}, frames, free, [&](std::size_t) {
    within = within && free.ordered_levels <= bound(free.ordered_groups);
    most = std::max(most, free.ordered_levels);
  });
  ++g_checks;
  CHECK(within && free.ordered_skipped_merges == 0 && free.ordered_level_merges != 0 &&
            free.ordered_groups == 2048,
        "ORDERED levels: past B(G) (at most %llu levels, %llu merges)",
        static_cast<unsigned long long>(most),
        static_cast<unsigned long long>(free.ordered_level_merges));
  stage::StageRuntimeTestHooks failing;
  failing.ordered_fail_merges = true;
  within = true;
  std::uint64_t most_failing = 0;
  std::uint64_t forced = 0;
  auto const got = fold_keyed(d, {kBucket}, frames, failing, [&](std::size_t) {
    within = within && failing.ordered_levels <= 2 * bound(failing.ordered_groups);
    most_failing = std::max(most_failing, failing.ordered_levels);
    forced = failing.ordered_level_merges;
  });
  ++g_checks;
  CHECK(within && failing.ordered_skipped_merges != 0 && forced != 0 && same_groups(d, want, got),
        "ORDERED levels with skipped merges: past 2 B(G) or differ (at most %llu levels, %llu "
        "merges run, %llu skipped)",
        static_cast<unsigned long long>(most_failing), static_cast<unsigned long long>(forced),
        static_cast<unsigned long long>(failing.ordered_skipped_merges));
  ++g_checks;
  CHECK(device_ordered(d, want, 1) == host_ordered(data, {kBucket}),
        "ORDERED levels: differ from the host's fold");
  std::printf("ORDERED levels: at most %llu (B(G) bound); with merges skipped at most %llu, "
              "%llu merges forced at the bound, %llu skipped\n",
              static_cast<unsigned long long>(most),
              static_cast<unsigned long long>(most_failing),
              static_cast<unsigned long long>(forced),
              static_cast<unsigned long long>(failing.ordered_skipped_merges));
}

// Oracle: the state before each failed step, and the unfailed fold.
void ordered_failures(Device& d) {
  // Frame i (40 rows) holds 16 new groups and recurring ones: the fifth
  // adds a level, merges three levels and grows the buffers from 64 to 128.
  constexpr std::size_t kFailRows = 8 * 40;
  auto const data = keyed_data(kFailRows, [](std::size_t r, Lcg& g) {
    auto const frame = r / 40;
    auto const at = r % 40;
    return at < 16 ? Opt64{static_cast<std::int64_t>(frame * 16 + at)}
                   : Opt64{static_cast<std::int64_t>(g.next(frame * 16 + 1))};
  });
  Fixture builder{d, Fixture::OrderedKeys{}};
  auto const frames = keyed_frames(d, builder.env, data, even_cuts(kFailRows, 8));
  std::vector<std::uint32_t> const keys{kBucket};
  stage::StageRuntimeTestHooks reference;
  std::vector<Carried> shapes;
  auto const want = fold_keyed(d, keys, frames, reference,
                               [&](std::size_t) { shapes.push_back(Carried::of(reference)); });
  ++g_checks;
  CHECK(device_ordered(d, want, keys.size()) == host_ordered(data, keys),
        "ORDERED failures: the reference differs from the host's fold");
  auto const& before = shapes[3];
  auto const& after = shapes[4];
  ++g_checks;
  CHECK(after.levels < before.levels + 1 && after.merges >= before.merges + 2 &&
            after.capacity > before.capacity,
        "ORDERED failures: the fifth frame merges no level or grows nothing (%llu -> %llu "
        "levels, capacity %llu -> %llu)",
        static_cast<unsigned long long>(before.levels),
        static_cast<unsigned long long>(after.levels),
        static_cast<unsigned long long>(before.capacity),
        static_cast<unsigned long long>(after.capacity));
  std::size_t frame_steps = 0;
  for (std::uint64_t step = 1;; ++step) {
    Fixture f{d, Fixture::OrderedKeys{keys}};
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::AggregateState state{f.plan, f.aggregate};
    bool failed = false;
    bool unchanged = true;
    for (std::size_t i = 0; i < frames.size(); ++i) {
      if (i == 4) hooks.aggregate_fail_from = hooks.aggregate_steps + step;
      auto const held = Carried::of(hooks);
      try {
        state.accumulate(f.env, frames[i]);
      } catch (rmm::out_of_memory const&) {
        failed = true;
        auto now = Carried::of(hooks);
        now.state_merges = held.state_merges;
        unchanged = now == held;
        hooks.aggregate_fail_from = 0;
        state.accumulate(f.env, frames[i]);
      }
      hooks.aggregate_fail_from = 0;
    }
    auto const got = state.finish(f.env);
    stage::set_stage_runtime_test_hooks(nullptr);
    if (!failed) break;
    ++frame_steps;
    ++g_checks;
    CHECK(unchanged && same_groups(d, want, got),
          "ORDERED failures: frame step %llu failed, state changed (%d) or retry not exact",
          static_cast<unsigned long long>(step), static_cast<int>(!unchanged));
  }
  // The group-by, both spools' stages, the probe, the level list, the new
  // level, the merges, the growth, the scratch gather, the labels and both
  // folds, at least.
  ++g_checks;
  CHECK(frame_steps >= 12, "ORDERED failures: %zu failing frame steps", frame_steps);

  std::size_t finish_steps = 0;
  for (std::uint64_t step = 1;; ++step) {
    Fixture f{d, Fixture::OrderedKeys{keys}};
    stage::StageRuntimeTestHooks hooks;
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::AggregateState state{f.plan, f.aggregate};
    for (auto const& frame : frames) state.accumulate(f.env, frame);
    hooks.aggregate_fail_from = hooks.aggregate_steps + step;
    bool failed = false;
    std::optional<stage::Frame> got;
    try {
      got = state.finish(f.env);
    } catch (rmm::out_of_memory const&) {
      failed = true;
    }
    hooks.aggregate_fail_from = 0;
    if (failed) got = state.finish(f.env);
    stage::set_stage_runtime_test_hooks(nullptr);
    if (!failed) break;
    ++finish_steps;
    ++g_checks;
    CHECK(same_groups(d, want, *got), "ORDERED failures: finish step %llu failed, retry differs",
          static_cast<unsigned long long>(step));
  }
  ++g_checks;
  CHECK(finish_steps >= 3, "ORDERED failures: %zu failing finish steps", finish_steps);

  // The fifth frame's swing values overflow a group's sum: the frame raises
  // and the state is as it was, so folding on without it is exact.
  auto overflowing = data;
  for (std::size_t r = 160; r < 200; ++r) overflowing.swing[r] = 1.5e308;
  overflowing.bucket[177] = overflowing.bucket[176];
  auto const bad = keyed_frame(d, builder.env, overflowing, 160, 200);
  std::vector<stage::Frame> skipped;
  for (std::size_t i = 0; i < frames.size(); ++i) {
    if (i != 4) skipped.push_back(keyed_frame(d, builder.env, data, i * 40, i * 40 + 40));
  }
  stage::StageRuntimeTestHooks unconstrained;
  auto const without = fold_keyed(d, keys, skipped, unconstrained);
  Fixture f{d, Fixture::OrderedKeys{keys}};
  stage::StageRuntimeTestHooks hooks;
  stage::set_stage_runtime_test_hooks(&hooks);
  stage::AggregateState state{f.plan, f.aggregate};
  bool raised = false;
  bool unchanged = false;
  for (std::size_t i = 0; i < frames.size(); ++i) {
    if (i != 4) {
      state.accumulate(f.env, frames[i]);
      continue;
    }
    auto const held = Carried::of(hooks);
    try {
      state.accumulate(f.env, bad);
    } catch (cugeo::geometry::cudf::detail::StatusError const& error) {
      raised = error.status() == CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE;
      unchanged = Carried::of(hooks) == held;
    }
  }
  auto const continued = state.finish(f.env);
  stage::set_stage_runtime_test_hooks(nullptr);
  ++g_checks;
  CHECK(raised && unchanged && same_groups(d, without, continued),
        "ORDERED overflow: raised %d, state unchanged %d, then the fold differs",
        static_cast<int>(raised), static_cast<int>(unchanged));
  std::printf("ORDERED failures: %zu frame steps and %zu finish steps failed and retried "
              "exactly; an overflowing frame left the state as it was\n",
              frame_steps, finish_steps);
}

// COUNT(*) and MAX(text) grouped by an Int64 key, over three frames of one
// row each with the same key: two short texts, then one wider than an 8 KiB
// merge limit. The merging spool's merge of the range past the limit reduces
// the short rows' slice to one row and leaves the wide row unmerged, apart
// from it; finish must still give one group. Oracle: the host's answer (one
// group, COUNT 3, MAX the wide text, the largest in every collation) and the
// same frames with no limit.
void wide_payload(Device& d) {
  constexpr std::uint64_t kLimit = 8 << 10;
  std::string const wide(16000, 'z');
  StageProgramBuilder b;
  auto const trips = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({trip::kId, trip::kVendor}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  b.result(b.aggregate(trips, {b.field_in(trips, trip::kId)},
                       {{AggKind::COUNT_ROWS, 0, sb::int64(false)},
                        {AggKind::MAX, b.field_in(trips, trip::kVendor), sb::text(true)}},
                       {{kOutRows, "key", sb::int64(false)},
                        {kOutRows + 1, "count", sb::int64(false)},
                        {kOutRows + 2, "max", sb::text(true)}}));
  auto const& descriptor = b.finish();
  stage::StagePlan const plan{descriptor};
  cugeo::geometry::cudf::detail::ProgramExecutionSchema const schema{std::pmr::new_delete_resource(),
                                                            descriptor};
  std::size_t relation = 0;
  for (std::size_t r = 0; r < plan.relations().size(); ++r) {
    if (plan.relations()[r].kind == stage::RelKind::kAggregate) relation = r;
  }
  auto const run = [&](bool limited, stage::Env::Hulls& hull) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
    stage::Env env{plan, schema, d.stream(), d.mr(),
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}};
#pragma GCC diagnostic pop
    stage::StageRuntimeTestHooks hooks;
    if (limited) {
      hooks.hull_device_headroom = kLimit * stage::MergingSpool::kMergeWorking;
      hooks.hull_bytes_floor = 1;
      hooks.hull_range_bytes = std::uint64_t{1} << 40;
    }
    stage::set_stage_runtime_test_hooks(&hooks);
    stage::AggregateState state{plan, relation};
    for (auto const& text : {std::string("a"), std::string("b"), wide}) {
      stage::Frame frame;
      frame.rows = 1;
      frame.columns.push_back(
          value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, {Opt64{1}})));
      frame.columns.push_back(value(strings(d, {OptS{text}})));
      frame.row_ids = stage::dense_row_ids(env, 0, 1);
      state.accumulate(env, frame);
    }
    auto result = state.finish(env);
    stage::set_stage_runtime_test_hooks(nullptr);
    hull = env.hull;
    return result;
  };
  stage::Env::Hulls limited_hull;
  stage::Env::Hulls whole_hull;
  auto const got = run(true, limited_hull);
  auto const whole = run(false, whole_hull);
  stage::Frame want;
  want.rows = 1;
  want.columns.push_back(
      value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, {Opt64{1}})));
  want.columns.push_back(
      value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, {Opt64{3}})));
  want.columns.push_back(value(strings(d, {OptS{wide}})));
  std::printf("wide payload: %d groups; merges past the %llu byte limit %llu, %llu slices "
              "merged, %llu left unmerged\n",
              got.rows, static_cast<unsigned long long>(kLimit),
              static_cast<unsigned long long>(limited_hull.merge_batched_reductions),
              static_cast<unsigned long long>(limited_hull.merge_reduction_batches),
              static_cast<unsigned long long>(limited_hull.merge_skipped_reductions));
  std::fflush(stdout);
  ++g_checks;
  CHECK(limited_hull.merge_batched_reductions != 0 && limited_hull.merge_reduction_batches != 0 &&
            limited_hull.merge_skipped_reductions != 0,
        "wide payload: the merge past the limit did not reduce a slice and leave the wide row");
  ++g_checks;
  CHECK(same_groups(d, want, whole), "wide payload: the merge with no limit differs from the host");
  ++g_checks;
  CHECK(same_groups(d, want, got),
        "wide payload: %d groups, not one with COUNT 3 and the wide MAX", got.rows);
}

// The table a merge took, measured on its copy: KeyedSpool::bytes_of, and
// its device buffers (a column's data and null mask, and its children's).
struct Measured final {
  std::uint64_t bytes{};
  std::uint64_t buffers{};
};

std::uint64_t buffers_of(::cudf::column_view const& column) {
  std::uint64_t count = column.nullable() ? 2 : 1;
  for (::cudf::size_type i = 0; i < column.num_children(); ++i) count += buffers_of(column.child(i));
  return count;
}

// A MergingSpool of (Int64 key, Int64 value) rows that sums values per key,
// counting its merge calls in `calls` and, given `largest`, keeping there the
// largest table a merge took.
stage::MergingSpool summing_spool(std::uint64_t& calls, Measured* largest = nullptr) {
  return stage::MergingSpool{
      1,
      [&calls, largest](stage::Env& e, ::cudf::table_view rows) {
        ++calls;
        if (largest != nullptr) {
          auto const bytes = stage::KeyedSpool::bytes_of(::cudf::table{rows, e.stream, e.mr});
          if (bytes > largest->bytes) {
            std::uint64_t buffers = 0;
            for (auto const& column : rows) buffers += buffers_of(column);
            *largest = {bytes, buffers};
          }
        }
        std::vector<::cudf::groupby::aggregation_request> requests(1);
        requests[0].values = rows.column(1);
        requests[0].aggregations.push_back(
            ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>());
        auto [keys, values] = ::cudf::groupby::groupby{rows.select({0}), ::cudf::null_policy::INCLUDE}
                                   .aggregate(requests, e.stream, e.mr);
        auto columns = keys->release();
        columns.push_back(std::move(values[0].results[0]));
        return std::make_unique<::cudf::table>(std::move(columns));
      },
      true};
}

// Keys [0, `keys`), each with value 1.
std::unique_ptr<::cudf::table> ones_table(Device& d, std::size_t keys) {
  std::vector<Opt64> key_values;
  std::vector<Opt64> ones;
  for (std::size_t i = 0; i < keys; ++i) {
    key_values.emplace_back(static_cast<std::int64_t>(i));
    ones.emplace_back(1);
  }
  std::vector<ColumnPtr> columns;
  columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, key_values));
  columns.push_back(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ones));
  return std::make_unique<::cudf::table>(std::move(columns));
}

// Adds keys [0, `keys`) with value 1 to `spool`.
void add_ones(Device& d, stage::Env& env, stage::MergingSpool& spool, std::size_t keys) {
  spool.add(env, ones_table(d, keys));
}

// Whether `spool`'s one range finishes to `keys` keys, each summing to `adds`.
bool sums_each(Device& d, stage::Env& env, stage::MergingSpool& spool, std::size_t keys,
               std::int64_t adds) {
  auto const result =
      spool.finish_rows(env, 0, 1, {~std::uint64_t{0}, ~std::uint64_t{0}}, true);
  if (result == nullptr || result->num_rows() != static_cast<::cudf::size_type>(keys)) return false;
  auto const sums = host_column<std::int64_t>(d, result->get_column(1).view());
  return std::all_of(sums.begin(), sums.end(), [&](Opt64 v) { return v == Opt64{adds}; });
}

// The merging spool's schedule of a range past its merge limit: frames of
// the same keys, which a slice of the limit cannot reduce, so a merge in
// slices removes no row and leaves the range as it was. A call with no rows
// added merges nothing (no merge call, the merge counters still); adds merge
// again only as the range outgrows what its last merge left, a logarithmic
// number of times. Oracle: every key's sum is the frame count.
void merge_schedule(Device& d) {
  constexpr std::uint64_t kLimit = 8 << 10;
  constexpr std::size_t kKeys = 20000;
  constexpr int kAdds = 32;
  Fixture f{d, zone::kName, false};
  stage::StageRuntimeTestHooks hooks;
  hooks.hull_device_headroom = kLimit * stage::MergingSpool::kMergeWorking;
  hooks.hull_bytes_floor = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  auto const limit = stage::hull_batch_bytes(f.env, stage::MergingSpool::kMergeWorking);
  std::uint64_t calls = 0;
  auto spool = summing_spool(calls);
  auto const& hull = f.env.hull;
  auto const merges = [&] { return std::pair{calls, hull.merge_reduction_batches}; };
  add_ones(d, f.env, spool, kKeys);
  add_ones(d, f.env, spool, kKeys);
  ++g_checks;
  CHECK(hull.merge_batched_reductions != 0 && spool.spool().resident_pieces(0) > 1,
        "merge schedule: two frames did not merge in slices (%llu merges past the limit)",
        static_cast<unsigned long long>(hull.merge_batched_reductions));
  auto const after_merge = merges();
  auto const batched = hull.merge_batched_reductions;
  for (int i = 0; i < 3; ++i) spool.merge_due(f.env);
  spool.merge_ranges(f.env, 0, 1);
  ++g_checks;
  CHECK(merges() == after_merge && hull.merge_batched_reductions == batched,
        "merge schedule: calls with no rows added merged %llu tables",
        static_cast<unsigned long long>(merges().first - after_merge.first));
  for (int i = 2; i < kAdds; ++i) add_ones(d, f.env, spool, kKeys);
  auto const later = hull.merge_batched_reductions - batched;
  std::printf("merge schedule: %d frames of %zu keys, merges in slices %llu (%llu after the "
              "first two frames), %llu rows held in %zu pieces, most bytes merged at once %llu\n",
              kAdds, kKeys, static_cast<unsigned long long>(hull.merge_batched_reductions),
              static_cast<unsigned long long>(later),
              static_cast<unsigned long long>(spool.spool().resident_rows(0)),
              spool.spool().resident_pieces(0),
              static_cast<unsigned long long>(hull.merge_max_reduced_bytes));
  std::fflush(stdout);
  ++g_checks;
  CHECK(later >= 1 && later <= 5 && hull.merge_max_reduced_bytes <= limit,
        "merge schedule: %llu merges in slices over %d added frames",
        static_cast<unsigned long long>(later), kAdds - 2);
  ++g_checks;
  CHECK(sums_each(d, f.env, spool, kKeys, kAdds), "merge schedule: a key's sum is not %d",
        kAdds);
  stage::set_stage_runtime_test_hooks(nullptr);
}

// The bytes trigger after a whole merge (aggregate-state.md): bytes added
// count from what the merge left, so a range whose merged state alone passes
// a tenth of the headroom merges again only once the frames added after it
// pass that tenth, not on every frame. Two frames of kKeys keys merge whole;
// the injected headroom then puts a tenth of it below the merged bytes and
// the merge limit above them, and frames of kFew of the keys follow. The
// frames whose bytes added (KeyedSpool::bytes_of each) stay within the tenth
// merge at most once; a later frame merges. Oracle: each key's sum is the
// number of frames that held it.
void merge_after_bytes_added(Device& d) {
  constexpr std::size_t kKeys = 16384;
  constexpr std::size_t kFew = kKeys / 32;
  constexpr int kSmall = 40;
  Fixture f{d, zone::kName, false};
  stage::StageRuntimeTestHooks hooks;
  hooks.hull_device_headroom = std::uint64_t{1} << 40;
  hooks.hull_bytes_floor = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  std::uint64_t calls = 0;
  auto spool = summing_spool(calls);
  add_ones(d, f.env, spool, kKeys);
  add_ones(d, f.env, spool, kKeys);
  spool.merge_ranges(f.env, 0, 1);
  auto const merged = spool.spool().resident_bytes(0);
  hooks.hull_device_headroom = merged * 7;
  auto const tenth = hooks.hull_device_headroom / (2 * stage::MergingSpool::kMergeWorking);
  auto const frame = stage::KeyedSpool::bytes_of(*ones_table(d, kFew));
  auto const first = calls;
  int within = 0;
  std::uint64_t merges_within = 0;
  for (int i = 1; i <= kSmall; ++i) {
    auto const before = calls;
    add_ones(d, f.env, spool, kFew);
    if (static_cast<std::uint64_t>(i) * frame <= tenth) {
      ++within;
      merges_within += calls - before;
    }
  }
  std::printf("merge after bytes added: %llu merged bytes, a tenth of the headroom %llu, %d "
              "frames within it merged %llu times, %llu merges over %d frames\n",
              static_cast<unsigned long long>(merged), static_cast<unsigned long long>(tenth),
              within, static_cast<unsigned long long>(merges_within),
              static_cast<unsigned long long>(calls - first), kSmall);
  std::fflush(stdout);
  ++g_checks;
  CHECK(merged > tenth && within >= 8 && merges_within <= 1,
        "merge after bytes added: %d frames adding under a tenth of the headroom merged %llu "
        "times",
        within, static_cast<unsigned long long>(merges_within));
  ++g_checks;
  CHECK(within < kSmall && calls != first,
        "merge after bytes added: frames past a tenth of the headroom did not merge");
  auto const result = spool.finish_rows(f.env, 0, 1, {~std::uint64_t{0}, ~std::uint64_t{0}}, true);
  auto const keys = result != nullptr ? host_column<std::int64_t>(d, result->get_column(0).view())
                                      : std::vector<Opt64>{};
  auto const sums = result != nullptr ? host_column<std::int64_t>(d, result->get_column(1).view())
                                      : std::vector<Opt64>{};
  bool exact = keys.size() == kKeys;
  for (std::size_t i = 0; exact && i < keys.size(); ++i) {
    exact = keys[i].has_value() && sums[i] == Opt64{*keys[i] < static_cast<std::int64_t>(kFew)
                                                        ? 2 + kSmall
                                                        : 2};
  }
  ++g_checks;
  CHECK(exact, "merge after bytes added: %zu keys, not %zu each summing to its frames",
        keys.size(), kKeys);
  stage::set_stage_runtime_test_hooks(nullptr);
}

// A merge limit below one row (1-byte headroom and bytes floor): every slice
// of a merge in slices is a single row wider than the limit, so no merge
// removes a row. The range keeps one piece per add (no row-sized pieces), and
// merges a logarithmic number of times. Oracle: every key's sum is the add
// count.
void merge_below_a_row(Device& d) {
  constexpr std::size_t kKeys = 500;
  constexpr int kAdds = 8;
  Fixture f{d, zone::kName, false};
  stage::StageRuntimeTestHooks hooks;
  hooks.hull_device_headroom = 1;
  hooks.hull_bytes_floor = 1;
  stage::set_stage_runtime_test_hooks(&hooks);
  std::uint64_t calls = 0;
  auto spool = summing_spool(calls);
  auto const& hull = f.env.hull;
  for (int i = 0; i < kAdds; ++i) add_ones(d, f.env, spool, kKeys);
  auto const pieces = spool.spool().resident_pieces(0);
  std::printf("merge below a row: %d adds of %zu keys, %zu pieces, merges in slices %llu, "
              "%llu slices merged, %llu left unmerged\n",
              kAdds, kKeys, pieces, static_cast<unsigned long long>(hull.merge_batched_reductions),
              static_cast<unsigned long long>(hull.merge_reduction_batches),
              static_cast<unsigned long long>(hull.merge_skipped_reductions));
  std::fflush(stdout);
  ++g_checks;
  CHECK(pieces == static_cast<std::size_t>(kAdds) && hull.merge_batched_reductions != 0 &&
            hull.merge_batched_reductions <= 4 && hull.merge_reduction_batches == 0 &&
            hull.merge_skipped_reductions != 0 && calls == 0,
        "merge below a row: %zu pieces after %d adds, %llu merges in slices",
        pieces, kAdds, static_cast<unsigned long long>(hull.merge_batched_reductions));
  ++g_checks;
  CHECK(sums_each(d, f.env, spool, kKeys, kAdds), "merge below a row: a key's sum is not %d",
        kAdds);
  stage::set_stage_runtime_test_hooks(nullptr);
}

// Merges of packed pieces against the merging spool's bound
// (stage_merge_spool.hpp), each over two ranges of a packed split, whose
// pieces count their packed buffers. Whole: one row of key 0 added twice
// merges whole under a merge limit of its resident bytes; the concatenation
// it takes passes the limit by bytes_of, within the slack the bound states
// (the allocation alignment for each of its buffers), and the most bytes
// merged at once reported is that table's bytes_of. In slices: keys
// [0, 128) added twice merge under a limit of half a range's resident bytes,
// and no table merged passes the limit. Oracle: bytes_of and the buffers of
// the table the merge callback received (measured on its copy), and every
// key's sum 2.
void packed_merge_bytes(Device& d) {
  constexpr auto kAll = std::numeric_limits<std::uint64_t>::max();
  {
    Fixture f{d, zone::kName, false};
    stage::StageRuntimeTestHooks hooks;
    hooks.hull_device_headroom = std::uint64_t{1} << 40;
    hooks.hull_bytes_floor = 1;
    stage::set_stage_runtime_test_hooks(&hooks);
    std::uint64_t calls = 0;
    Measured largest;
    auto spool = summing_spool(calls, &largest);
    spool.spool().split(f.env, 0, 1);
    add_ones(d, f.env, spool, 1);
    add_ones(d, f.env, spool, 1);
    auto const r = spool.spool().resident_rows(0) == 0 ? std::size_t{1} : std::size_t{0};
    auto const resident = spool.spool().resident_bytes(r);
    auto const pieces = spool.spool().resident_pieces(r);
    hooks.hull_device_headroom = resident * stage::MergingSpool::kMergeWorking;
    auto const limit = stage::hull_batch_bytes(f.env, stage::MergingSpool::kMergeWorking);
    spool.merge_ranges(f.env, r, r + 1);
    auto const& hull = f.env.hull;
    auto const slack = largest.buffers * rmm::CUDA_ALLOCATION_ALIGNMENT;
    std::printf("packed merge bytes, whole: %zu pieces of %llu resident bytes under a %llu byte "
                "limit, %llu merge calls, bytes merged at once %llu reported, %llu measured "
                "over %llu buffers (slack %llu)\n",
                pieces, static_cast<unsigned long long>(resident),
                static_cast<unsigned long long>(limit), static_cast<unsigned long long>(calls),
                static_cast<unsigned long long>(hull.merge_max_reduced_bytes),
                static_cast<unsigned long long>(largest.bytes),
                static_cast<unsigned long long>(largest.buffers),
                static_cast<unsigned long long>(slack));
    std::fflush(stdout);
    ++g_checks;
    CHECK(pieces == 2 && limit == resident && calls == 1 && hull.merge_batched_reductions == 0 &&
              spool.spool().resident_rows(r) == 1 && largest.bytes > limit,
          "packed merge bytes: not one whole merge of two packed pieces past the limit by "
          "bytes_of (%zu pieces, %llu calls)",
          pieces, static_cast<unsigned long long>(calls));
    ++g_checks;
    CHECK(hull.merge_max_reduced_bytes == largest.bytes,
          "packed merge bytes: %llu bytes merged at once reported, %llu measured",
          static_cast<unsigned long long>(hull.merge_max_reduced_bytes),
          static_cast<unsigned long long>(largest.bytes));
    ++g_checks;
    CHECK(hull.merge_max_reduced_bytes <= limit + slack,
          "packed merge bytes: a whole merge of %llu bytes over the %llu byte limit and its "
          "%llu byte slack",
          static_cast<unsigned long long>(hull.merge_max_reduced_bytes),
          static_cast<unsigned long long>(limit), static_cast<unsigned long long>(slack));
    auto const result = spool.finish_rows(f.env, 0, 2, {kAll, kAll}, true);
    ++g_checks;
    CHECK(result != nullptr && result->num_rows() == 1 &&
              host_column<std::int64_t>(d, result->get_column(0).view()) ==
                  std::vector<Opt64>{Opt64{0}} &&
              host_column<std::int64_t>(d, result->get_column(1).view()) ==
                  std::vector<Opt64>{Opt64{2}},
          "packed merge bytes: key 0 does not sum to 2");
    stage::set_stage_runtime_test_hooks(nullptr);
  }
  {
    constexpr std::size_t kKeys = 128;
    Fixture f{d, zone::kName, false};
    stage::StageRuntimeTestHooks hooks;
    hooks.hull_device_headroom = std::uint64_t{1} << 40;
    hooks.hull_bytes_floor = 1;
    stage::set_stage_runtime_test_hooks(&hooks);
    std::uint64_t calls = 0;
    auto spool = summing_spool(calls);
    spool.spool().split(f.env, 0, 1);
    add_ones(d, f.env, spool, kKeys);
    add_ones(d, f.env, spool, kKeys);
    auto const r =
        spool.spool().resident_rows(0) >= spool.spool().resident_rows(1) ? std::size_t{0} : 1;
    auto const resident = spool.spool().resident_bytes(r);
    hooks.hull_device_headroom = resident / 2 * stage::MergingSpool::kMergeWorking;
    auto const limit = stage::hull_batch_bytes(f.env, stage::MergingSpool::kMergeWorking);
    spool.merge_ranges(f.env, r, r + 1);
    auto const& hull = f.env.hull;
    std::printf("packed merge bytes, in slices: %llu rows in %llu resident bytes under a %llu "
                "byte limit, merges in slices %llu, %llu slices merged, most bytes merged at "
                "once %llu\n",
                static_cast<unsigned long long>(spool.spool().resident_rows(r)),
                static_cast<unsigned long long>(resident), static_cast<unsigned long long>(limit),
                static_cast<unsigned long long>(hull.merge_batched_reductions),
                static_cast<unsigned long long>(hull.merge_reduction_batches),
                static_cast<unsigned long long>(hull.merge_max_reduced_bytes));
    std::fflush(stdout);
    ++g_checks;
    CHECK(hull.merge_batched_reductions == 1 && hull.merge_reduction_batches != 0 &&
              hull.merge_max_reduced_bytes != 0 && hull.merge_max_reduced_bytes <= limit,
          "packed merge bytes: %llu merges in slices, %llu bytes merged at once over the %llu "
          "byte limit",
          static_cast<unsigned long long>(hull.merge_batched_reductions),
          static_cast<unsigned long long>(hull.merge_max_reduced_bytes),
          static_cast<unsigned long long>(limit));
    auto const result = spool.finish_rows(f.env, 0, 2, {kAll, kAll}, true);
    ++g_checks;
    auto const sums = result != nullptr ? host_column<std::int64_t>(d, result->get_column(1).view())
                                        : std::vector<Opt64>{};
    CHECK(sums.size() == kKeys &&
              std::all_of(sums.begin(), sums.end(), [](Opt64 v) { return v == Opt64{2}; }),
          "packed merge bytes: %zu keys, not %zu each summing to 2", sums.size(), kKeys);
    stage::set_stage_runtime_test_hooks(nullptr);
  }
}

}

int main(int argc, char** argv) {
  Sections sections{argc, argv};
  cuda_check(cuInit(0));
  Context context;  // a live device context (the stage runtime's peer)
  Device device;
  auto const data = generate();
  Fixture builder{device, zone::kName, true, true};
  auto& env = builder.env;
  auto const zones = zone_frame(device, env, data);
  Frames frames;
  for (std::size_t i = 0; i < kFrames; ++i) {
    frames.chunks.push_back(
        rows_frame(device, env, data, zones, kRows * i / kFrames, kRows * (i + 1) / kFrames));
  }
  frames.whole = rows_frame(device, env, data, zones, 0, kRows);

  constexpr auto kAll = std::numeric_limits<std::uint64_t>::max();
  // Range limits of tens of KiB cut the state (about 1.5 MiB) into tens of
  // ranges and slice its pieces, without thousands of tiny finish steps.
  constexpr std::uint64_t kSmallRange = 48 << 10;
  // Two ranges from the first frame, the last spilled after every frame and
  // the first never split or spilled, under an injected headroom whose merge
  // limit is headroom / MergingSpool::kMergeWorking (a 1-byte bytes floor):
  // the first range's merges are streamed merges of a range of a few frames'
  // groups.
  auto const merge_limit = [](stage::StageRuntimeTestHooks& h, std::uint64_t limit) {
    h.hull_partition_bits = 1;
    h.hull_spill_ranges = 1;
    h.hull_range_bytes = std::uint64_t{1} << 40;
    h.hull_bytes_floor = 1;
    h.hull_device_headroom = limit * stage::MergingSpool::kMergeWorking;
  };
  std::vector<Mode> const keyed{
      {"partitioned, all spilled, one range and 64 rows a finish batch",
       [](auto& h) {
         h.hull_partition_bits = 3;
         h.hull_spill_ranges = kAll;
         h.hull_finish_ranges = 1;
         h.hull_finish_batch_rows = 64;
         h.merge_rows = 256;
       },
       0, 0, true},
      {"partitioned late, re-split past 48 KiB, last ranges spilled",
       [](auto& h) {
         h.hull_partition_bits = 2;
         h.hull_partition_after = 3;
         h.hull_spill_ranges = 2;
         h.hull_range_bytes = kSmallRange;
         h.hull_bytes_floor = 1;
         h.merge_rows = 128;
       },
       0, 0, true},
      {"every merge out of memory once it has merged",
       [](auto& h) {
         h.hull_partition_bits = 3;
         h.hull_spill_ranges = 2;
         h.hull_fail_reductions = true;
         h.merge_rows = 64;
       },
       0, 0, true, true},
      {"no headroom",
       [](auto& h) {
         h.hull_device_headroom = 1;
         h.hull_bytes_floor = kSmallRange;
       },
       0, 0, true},
      {"spills out of memory part way, undone and spilled again",
       [](auto& h) {
         h.hull_partition_bits = 3;
         h.hull_spill_ranges = kAll;
         h.spill_fail_pieces = 4;
       },
       0, 0, true, false, true},
      {"a large piece's spill out of memory after its first slice, undone",
       [](auto& h) {
         h.hull_spill_ranges = kAll;
         h.hull_range_bytes = 64 << 10;
         h.hull_bytes_floor = 1;
         h.spill_fail_slice = 2;
       },
       0, 0, true, false, true},
      {"a partition out of memory at its first piece, undone",
       [](auto& h) {
         h.hull_partition_bits = 3;
         h.hull_partition_after = 2;
         h.hull_spill_ranges = 2;
         h.split_fail_at = 1;
       },
       0, 0, true, false, true},
      {"a partition out of memory in a later spool, all undone",
       [](auto& h) {
         h.hull_partition_bits = 3;
         h.hull_partition_after = 2;
         h.hull_spill_ranges = 2;
         h.split_fail_at = 4;
       },
       0, 0, true, false, true},
      {"a re-split out of memory part way, undone",
       [](auto& h) {
         h.hull_partition_bits = 2;
         h.hull_partition_after = 3;
         h.hull_spill_ranges = 2;
         h.hull_range_bytes = kSmallRange;
         h.hull_bytes_floor = 1;
         h.merge_rows = 128;
         h.split_fail_at = 12;
       },
       0, 0, true, false, true},
      {"state steps out of memory, spilled and retried",
       [](auto& h) { h.hull_partition_bits = 3; }, 4, 1, true},
      {"a finish batch out of memory, later ranges spilled and retried",
       [](auto& h) {
         h.hull_partition_bits = 3;
         h.hull_finish_ranges = 1;
       },
       kAtFinish, 1, true},
      {"group-bys of more than 700 rows out of memory, frames folded in halves",
       [](auto& h) { h.aggregate_group_rows = 700; }, 0, 0, true, false, false, true},
      {"routings of more than 300 rows out of memory, adds and splits in halves",
       [](auto& h) {
         h.hull_partition_bits = 2;
         h.hull_partition_after = 2;
         h.hull_spill_ranges = 1;
         h.hull_range_bytes = 192 << 10;
         h.hull_bytes_floor = 1;
         h.spool_route_rows = 300;
       },
       0, 0, true, false, false, false, true},
      {"256 ranges, some of them empty, one range a finish step, the last 64 spilled",
       [](auto& h) {
         h.hull_partition_bits = 8;
         h.hull_finish_ranges = 1;
         h.hull_spill_ranges = 64;
       },
       0, 0, true},
      // A range of two frames' groups passes a 32 KiB merge limit: it merges
      // in slices of at most the limit.
      {"merge limit 32 KiB, a range past it merged in slices",
       [&](auto& h) { merge_limit(h, 32 << 10); }, 0, 0, true, false, false, false, false,
       MergeBound::kSliced},
      // The same, each merge out of memory once it has merged its slices:
      // the range holds its rows as they were, and backs off.
      {"merge limit 32 KiB, merges in slices out of memory once they have merged",
       [&](auto& h) {
         merge_limit(h, 32 << 10);
         h.hull_fail_reductions = true;
       },
       0, 0, true, true, false, false, false, MergeBound::kSliced},
      // Merges due by rows under a 1 MiB merge limit, which no range
      // reaches: each merges whole.
      {"merge limit 1 MiB, ranges under it merged whole",
       [&](auto& h) {
         merge_limit(h, 1 << 20);
         h.merge_rows = 64;
       },
       0, 0, true, false, false, false, false, MergeBound::kWhole},
  };
  std::vector<Mode> const keyless{
      keyed[0], keyed[3], keyed[4],
      {"every merge out of memory once it has merged (resident)",
       [](auto& h) {
         h.hull_fail_reductions = true;
         h.merge_rows = 64;
       },
       0, 0, false, true},
      {"state steps out of memory, spilled and retried", [](auto&) {}, 4, 1, true},
      keyed[11]};
  // Each key's modes run in this many sections, one ctest entry each
  // (cmake/CugeoGeometryCudfLiveStageTests.cmake).
  struct Key final {
    char const* name;
    std::optional<std::uint32_t> key;
    std::vector<Mode> const* modes;
    std::size_t parts;
  };
  for (auto const& k : {Key{"text", zone::kName, &keyed, 6}, Key{"float64", kScore, &keyed, 4},
                        Key{"keyless", std::nullopt, &keyless, 1}}) {
    auto const name = std::string{k.name};
    for (std::size_t part = 0; part < k.parts; ++part) {
      sections((name + "_modes_" + std::to_string(part)).c_str(), [&] {
        differential(device, data, k.key, frames, *k.modes, Check::modes, part, k.parts);
      });
    }
    if (k.key) {
      sections((name + "_relief").c_str(),
               [&] { differential(device, data, k.key, frames, *k.modes, Check::relief); });
      sections((name + "_finish_parts").c_str(),
               [&] { differential(device, data, k.key, frames, *k.modes, Check::finish_parts); });
      for (std::size_t run = 0; run < kNarrowedFinishRuns; ++run) {
        sections((name + "_narrowed_finish_" + std::to_string(run)).c_str(), [&] {
          differential(device, data, k.key, frames, *k.modes, Check::narrowed_finish, run);
        });
      }
      sections((name + "_uncounted_finish").c_str(), [&] {
        differential(device, data, k.key, frames, *k.modes, Check::uncounted_finish);
      });
    }
    // The text key also fails steps with halved group-bys, and with
    // CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, in kHalvedStepShares sections each.
    auto const failure_parts =
        k.key == zone::kName ? 1 + 2 * kHalvedStepShares : std::size_t{1};
    for (std::size_t part = 0; part < failure_parts; ++part) {
      sections((name + "_step_failures_" + std::to_string(part)).c_str(), [&] {
        differential(device, data, k.key, frames, *k.modes, Check::step_failures, part,
                     failure_parts);
      });
    }
  }
  // Groups of the Float64 key share every range bit: a range finished in
  // parts.
  sections("parted_finish", [&] { parted_finish(device, kScore, data); });
  sections("wide_payload", [&] { wide_payload(device); });
  sections("merge_schedule", [&] { merge_schedule(device); });
  sections("merge_below_a_row", [&] { merge_below_a_row(device); });
  sections("merge_after_bytes_added", [&] { merge_after_bytes_added(device); });
  sections("packed_merge_bytes", [&] { packed_merge_bytes(device); });
  for (std::uint64_t part = 0; part <= kOrderedCappedPart; ++part) {
    auto const name = "ordered_average_" + std::to_string(part);
    sections(name.c_str(), [&] { ordered_average(device, data, part); });
  }
  // The capped fold over half the frames (12,000 rows); ordered_average_5
  // folds a quarter.
  sections("ordered_average_capped",
           [&] { ordered_average(device, data, kOrderedCappedPart, kFrames / 2); });
  sections("ordered_key_shapes", [&] { ordered_key_shapes(device); });
  sections("ordered_recurring", [&] { ordered_recurring(device); });
  sections("ordered_level_bound", [&] { ordered_level_bound(device); });
  sections("ordered_failures", [&] { ordered_failures(device); });
  sections.finish();
  std::printf("generic AGGREGATE spill (spilled == unspilled): %d checks PASS\n", g_checks);
  return 0;
}
