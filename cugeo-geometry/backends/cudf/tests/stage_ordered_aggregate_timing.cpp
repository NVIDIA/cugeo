// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_stage_aggregate_fixture.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/distinct_hash_join.hpp>
#include <cuda_profiler_api.h>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Any = ::cuda::mr::any_resource<::cuda::mr::device_accessible>;

// Installs `resource` as the RMM current device resource for its scope.
class Current final {
 public:
  explicit Current(Any resource)
      : previous_(rmm::mr::set_current_device_resource(std::move(resource))) {}
  Current(Current const&) = delete;
  Current& operator=(Current const&) = delete;
  ~Current() { static_cast<void>(rmm::mr::set_current_device_resource(std::move(previous_))); }

 private:
  Any previous_;
};

double ms_since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// READ trip (id, vendor, tip), AGGREGATE by `key` of COUNT(*), ORDERED
// AVG(tip).
cugeo_geometry_cudf_program_desc const& ordered_program(StageProgramBuilder& b, std::uint32_t key) {
  auto const trips = b.read(sb::kTrip, sb::kTripRows,
                            sb::trip_fields({trip::kId, trip::kVendor, trip::kTip}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
  auto const key_type = key == trip::kId ? sb::int64(false) : sb::text(true);
  b.result(b.aggregate(trips, {b.field_in(trips, key)},
                       {{AggKind::COUNT_ROWS, 0, sb::int64(false)},
                        {AggKind::AVG_ORDERED, b.field_in(trips, trip::kTip), sb::float64(true)}},
                       {{kOutKey, "key", key_type},
                        {kOutRows, "rows", sb::int64(false)},
                        {kOutRows + 1, "ordered_tip", sb::float64(true)}}));
  return b.finish();
}

struct Program final {
  StageProgramBuilder builder;
  cugeo_geometry_cudf_program_desc const& descriptor;
  stage::StagePlan plan;
  cugeo::geometry::cudf::detail::ProgramExecutionSchema schema;
  stage::Env env;
  std::size_t aggregate{};
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
  Program(Device& d, std::uint32_t key, rmm::device_async_resource_ref mr)
      : descriptor{ordered_program(builder, key)},
        plan{descriptor},
        schema{std::pmr::new_delete_resource(), descriptor},
        env{plan, schema, d.stream(), mr,
            {}, cugeo::geometry::cudf::detail::RetainedLeases{cugeo::geometry::cudf_interop::retained_device_leases().quarantine()}} {
    for (std::size_t r = 0; r < plan.relations().size(); ++r) {
      if (plan.relations()[r].kind == stage::RelKind::kAggregate) aggregate = r;
    }
  }
#pragma GCC diagnostic pop
};

struct Rows final {
  std::vector<std::int64_t> keys;
  std::vector<std::optional<double>> tips;
};

Rows generate(bool repeated, std::uint64_t groups, std::size_t rows) {
  Rows out;
  std::uint64_t state = 0x9e3779b97f4a7c15ULL;
  auto next = [&](std::uint64_t bound) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (state >> 33) % bound;
  };
  for (std::size_t r = 0; r < rows; ++r) {
    out.keys.push_back(static_cast<std::int64_t>(repeated ? next(groups) : r / groups));
    if (next(17) == 0) {
      out.tips.emplace_back();
    } else {
      out.tips.emplace_back(static_cast<double>(static_cast<std::int64_t>(next(1 << 20)) -
                                                (1 << 19)) /
                            64.0);
    }
  }
  return out;
}

stage::Frame frame_of(Device& d, stage::Env& env, Rows const& rows, std::size_t begin,
                      std::size_t end) {
  stage::Frame frame;
  frame.rows = static_cast<::cudf::size_type>(end - begin);
  std::vector<std::optional<std::int64_t>> ids;
  std::vector<std::optional<std::string>> vendors;
  std::vector<std::optional<double>> tips;
  for (auto r = begin; r < end; ++r) {
    ids.emplace_back(rows.keys[r]);
    vendors.emplace_back("k" + std::to_string(rows.keys[r]));
    tips.push_back(rows.tips[r]);
  }
  frame.columns.push_back(value(fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, ids)));
  frame.columns.push_back(value(strings(d, vendors)));
  frame.columns.push_back(value(fixed<double>(d, ::cudf::data_type{::cudf::type_id::FLOAT64}, tips)));
  frame.row_ids = stage::dense_row_ids(env, static_cast<std::uint64_t>(begin), frame.rows);
  frame.dense_first = begin;
  return frame;
}

struct Timing final {
  double accumulate_ms{};
  double first_frame_ms{};
  double last_frame_ms{};
  double finish_ms{};
  std::int64_t allocated_bytes{};
  std::int64_t frame_peak_bytes{};
  std::int64_t state_peak_bytes{};
  std::int64_t state_bytes{};
  std::int64_t allocations{};
  stage::Frame result;
};

Timing run_once(Device& d, std::uint32_t key, rmm::mr::statistics_resource_adaptor& stats,
             std::vector<stage::Frame> const& frames, bool profiled) {
  Program program{d, key, stats};
  stage::AggregateState state{program.plan, program.aggregate};
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "idle before the run");
  Timing out;
  if (profiled) CHECK(cudaProfilerStart() == cudaSuccess, "profiler start");
  auto const before_state = stats.get_bytes_counter().value;
  auto const started = Clock::now();
  for (std::size_t i = 0; i < frames.size(); ++i) {
    auto const live = stats.push_counters().first.value;
    auto const frame_started = Clock::now();
    state.accumulate(program.env, frames[i]);
    auto const frame_ms = ms_since(frame_started);
    auto const [bytes, allocations] = stats.pop_counters();
    out.allocated_bytes += bytes.total;
    out.allocations += allocations.total;
    out.frame_peak_bytes = std::max<std::int64_t>(out.frame_peak_bytes, bytes.peak);
    out.state_peak_bytes =
        std::max<std::int64_t>(out.state_peak_bytes, live - before_state + bytes.peak);
    if (i == 0) out.first_frame_ms = frame_ms;
    out.last_frame_ms = frame_ms;
  }
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "accumulate");
  out.accumulate_ms = ms_since(started);
  out.state_bytes = stats.get_bytes_counter().value - before_state;
  auto const finish_started = Clock::now();
  out.result = state.finish(program.env);
  CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "finish");
  out.finish_ms = ms_since(finish_started);
  if (profiled) CHECK(cudaProfilerStop() == cudaSuccess, "profiler stop");
  return out;
}

ColumnPtr key_column(Device& d, bool text, std::vector<std::int64_t> const& keys) {
  if (!text) {
    std::vector<std::optional<std::int64_t>> values(keys.begin(), keys.end());
    return fixed<std::int64_t>(d, ::cudf::data_type{::cudf::type_id::INT64}, values);
  }
  std::vector<std::optional<std::string>> values;
  for (auto const key : keys) values.emplace_back("k" + std::to_string(key));
  return strings(d, values);
}

ColumnPtr filled(Device& d, ::cudf::type_id type, ::cudf::size_type rows, bool null) {
  auto column = ::cudf::make_fixed_width_column(::cudf::data_type{type}, rows,
                                              null ? ::cudf::mask_state::ALL_NULL
                                                   : ::cudf::mask_state::UNALLOCATED,
                                              d.stream(), d.mr());
  if (!null && rows != 0) {
    CHECK(cudaMemsetAsync(column->mutable_view().head<char>(), 0,
                          static_cast<std::size_t>(rows) * ::cudf::size_of(::cudf::data_type{type}),
                          d.raw) == cudaSuccess,
          "fill");
  }
  return column;
}

// A state table in the merge's layout: the keys, an INT64 count and three
// FLOAT64 carried columns (NULL for a frame's groups).
std::unique_ptr<::cudf::table> state_table(Device& d, bool text,
                                         std::vector<std::int64_t> const& keys, bool frame) {
  auto const rows = static_cast<::cudf::size_type>(keys.size());
  std::vector<ColumnPtr> columns;
  columns.push_back(key_column(d, text, keys));
  columns.push_back(filled(d, ::cudf::type_id::INT64, rows, false));
  for (int i = 0; i < 3; ++i) columns.push_back(filled(d, ::cudf::type_id::FLOAT64, rows, frame));
  return std::make_unique<::cudf::table>(std::move(columns));
}

int index_mode(std::string const& key_name, std::uint64_t state_groups,
               std::uint64_t frame_groups) {
  namespace compat = cugeo::geometry::cudf::detail::cudf_compat;
  Device d;
  rmm::mr::cuda_async_memory_resource pool;
  rmm::device_async_resource_ref mr{pool};
  Current const current{Any{pool}};
  auto const text = key_name == "text";
  std::vector<std::int64_t> state_keys(state_groups);
  for (std::uint64_t i = 0; i < state_groups; ++i) state_keys[i] = static_cast<std::int64_t>(i);
  std::uint64_t lcg = 0x2545f4914f6cdd1dULL;
  auto next = [&](std::uint64_t bound) {
    lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return (lcg >> 33) % bound;
  };
  for (std::uint64_t i = state_groups; i > 1; --i) std::swap(state_keys[i - 1], state_keys[next(i)]);
  std::vector<std::int64_t> found(state_keys.begin(),
                                  state_keys.begin() + static_cast<std::ptrdiff_t>(frame_groups));
  std::vector<std::int64_t> absent;
  for (std::uint64_t i = 0; i < frame_groups; ++i) {
    absent.push_back(static_cast<std::int64_t>(state_groups + i));
  }
  auto const state = state_table(d, text, state_keys, false);
  auto const sorted_keys = compat::gather(
      ::cudf::table_view{{state->view().column(0)}},
      compat::sorted_order(::cudf::table_view{{state->view().column(0)}}, {}, {}, d.stream(), mr,
                           mr)
          ->view(),
      ::cudf::out_of_bounds_policy::DONT_CHECK, ::cudf::negative_index_policy::NOT_ALLOWED,
      d.stream(), mr, mr);
  auto const* profiled = std::getenv("CUGEO_GEOMETRY_CUDF_PROBE_PROFILE");
  auto const time = [&](char const* name, auto const& step) {
    constexpr int kRuns = 7;
    std::vector<double> times;
    for (int i = 0; i <= kRuns; ++i) {
      CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "idle");
      auto const wrap = i == kRuns && profiled != nullptr && std::string_view{profiled} == name;
      if (wrap) CHECK(cudaProfilerStart() == cudaSuccess, "profiler start");
      auto const started = Clock::now();
      step();
      CHECK(cudaStreamSynchronize(d.raw) == cudaSuccess, "%s", name);
      if (i != 0) times.push_back(ms_since(started));
      if (wrap) CHECK(cudaProfilerStop() == cudaSuccess, "profiler stop");
    }
    std::sort(times.begin(), times.end());
    std::printf("%-22s median %.3f ms (min %.3f, max %.3f)\n", name, times[times.size() / 2],
                times.front(), times.back());
  };
  std::printf("ordered aggregate index primitives: key %s, %llu state groups, %llu frame "
              "groups\n",
              key_name.c_str(), static_cast<unsigned long long>(state_groups),
              static_cast<unsigned long long>(frame_groups));
  for (auto const& [label, probe_keys] :
       {std::pair{"found", &found}, std::pair{"absent", &absent}}) {
    std::printf("probe keys %s in the state\n", label);
    auto const frame = state_table(d, text, *probe_keys, true);
    ::cudf::table_view const probe{{frame->view().column(0)}};
    time("merge", [&] {
      auto const both = ::cudf::concatenate(std::vector<::cudf::table_view>{state->view(), frame->view()},
                                          d.stream(), mr);
      std::vector<::cudf::groupby::aggregation_request> requests(4);
      for (::cudf::size_type c = 1; c < 5; ++c) {
        requests[c - 1].values = both->view().column(c);
        requests[c - 1].aggregations.push_back(
            c == 1 ? ::cudf::make_sum_aggregation<::cudf::groupby_aggregation>()
                   : ::cudf::make_nth_element_aggregation<::cudf::groupby_aggregation>(
                         0, ::cudf::null_policy::EXCLUDE));
      }
      auto merged = ::cudf::groupby::groupby{::cudf::table_view{{both->view().column(0)}},
                                           ::cudf::null_policy::INCLUDE}
                          .aggregate(requests, d.stream(), mr);
      static_cast<void>(merged);
    });
    time("labels_join", [&] {
      auto pairs = compat::inner_join(probe, ::cudf::table_view{{state->view().column(0)}},
                                      ::cudf::null_equality::EQUAL, d.stream(), mr);
      static_cast<void>(pairs);
    });
    time("hash_build", [&] {
      ::cudf::distinct_hash_join index{::cudf::table_view{{state->view().column(0)}},
                                     ::cudf::null_equality::EQUAL, 0.5,
                                     d.stream()};
    });
    ::cudf::distinct_hash_join const index{::cudf::table_view{{state->view().column(0)}},
                                         ::cudf::null_equality::EQUAL, 0.5,
                                         d.stream()};
    time("hash_probe", [&] {
      auto rows = index.left_join(probe, d.stream(), mr);
      static_cast<void>(rows);
    });
    time("sorted_probe", [&] {
      auto rows = compat::ascending_lower_bound(sorted_keys->view(), probe,
                                                ::cudf::null_order::BEFORE, d.stream(), mr);
      static_cast<void>(rows);
    });
  }
  time("sort_build", [&] {
    auto order = compat::sorted_order(::cudf::table_view{{state->view().column(0)}}, {}, {},
                                      d.stream(), mr, mr);
    static_cast<void>(order);
  });
  return 0;
}

}

int main(int argc, char** argv) {
  if (argc == 5 && std::string_view{argv[1]} == "index") {
    std::string const key_name = argv[2];
    CHECK(key_name == "int64" || key_name == "text", "key %s", key_name.c_str());
    auto const state_groups = std::stoull(argv[3]);
    auto const frame_groups = std::stoull(argv[4]);
    CHECK(frame_groups > 0 && frame_groups <= state_groups, "sizes");
    return index_mode(key_name, state_groups, frame_groups);
  }
  CHECK(argc >= 6, "usage: %s <repeated|new> <int64|text> <groups> <frame rows> <frames> [runs]",
        argv[0]);
  std::string const workload = argv[1];
  std::string const key_name = argv[2];
  CHECK(workload == "repeated" || workload == "new", "workload %s", workload.c_str());
  CHECK(key_name == "int64" || key_name == "text", "key %s", key_name.c_str());
  auto const groups = std::stoull(argv[3]);
  auto const frame_rows = static_cast<std::size_t>(std::stoull(argv[4]));
  auto const frame_count = static_cast<std::size_t>(std::stoull(argv[5]));
  int const runs = argc > 6 ? std::stoi(argv[6]) : 4;
  CHECK(groups > 0 && frame_rows > 0 && frame_count > 0 && runs >= 2, "sizes");
  auto const key = key_name == "int64" ? trip::kId : trip::kVendor;
  auto const repeated = workload == "repeated";

  Device device;
  rmm::mr::cuda_async_memory_resource pool;
  rmm::mr::statistics_resource_adaptor stats{pool};
  Current const current{Any{stats}};
  auto const total_rows = frame_rows * frame_count;
  auto const rows = generate(repeated, groups, total_rows);

  // The groups held before each frame (the running state the current fold
  // concatenates and regroups), from the keys on the host.
  std::vector<bool> seen;
  std::uint64_t distinct = 0;
  std::uint64_t state_rows_in = 0;
  std::uint64_t frame_groups_max = 0;
  for (std::size_t f = 0; f < frame_count; ++f) {
    state_rows_in += distinct;
    std::vector<std::int64_t> frame_keys(rows.keys.begin() + f * frame_rows,
                                         rows.keys.begin() + (f + 1) * frame_rows);
    std::sort(frame_keys.begin(), frame_keys.end());
    frame_keys.erase(std::unique(frame_keys.begin(), frame_keys.end()), frame_keys.end());
    frame_groups_max = std::max<std::uint64_t>(frame_groups_max, frame_keys.size());
    for (auto const k : frame_keys) {
      auto const at = static_cast<std::size_t>(k);
      if (at >= seen.size()) seen.resize(at + 1, false);
      if (!seen[at]) {
        seen[at] = true;
        ++distinct;
      }
    }
  }

  Program builder{device, key, stats};
  std::vector<stage::Frame> frames;
  for (std::size_t f = 0; f < frame_count; ++f) {
    frames.push_back(frame_of(device, builder.env, rows, f * frame_rows, (f + 1) * frame_rows));
  }
  CHECK(cudaStreamSynchronize(device.raw) == cudaSuccess, "frames");

  std::printf("ordered aggregate timing: workload %s, key %s, %s %llu, %zu frames of %zu rows "
              "(%zu rows), %llu groups, at most %llu groups a frame, %llu running-state rows "
              "entering frames\n",
              workload.c_str(), key_name.c_str(), repeated ? "groups" : "rows per group",
              static_cast<unsigned long long>(groups), frame_count, frame_rows, total_rows,
              static_cast<unsigned long long>(distinct),
              static_cast<unsigned long long>(frame_groups_max),
              static_cast<unsigned long long>(state_rows_in));

  std::vector<double> warm;
  std::optional<stage::Frame> first;
  for (int i = 0; i < runs; ++i) {
    auto run = run_once(device, key, stats, frames, i == 1);
    std::printf("run %d: accumulate %.1f ms (first frame %.2f ms, last frame %.2f ms), finish "
                "%.1f ms, %d groups, allocated %.1f MiB in %lld allocations, largest frame "
                "workspace peak %.1f MiB, largest frame peak with state %.1f MiB, state after "
                "the last frame %.1f MiB\n",
                i, run.accumulate_ms, run.first_frame_ms, run.last_frame_ms, run.finish_ms,
                run.result.rows, static_cast<double>(run.allocated_bytes) / kMiB,
                static_cast<long long>(run.allocations),
                static_cast<double>(run.frame_peak_bytes) / kMiB,
                static_cast<double>(run.state_peak_bytes) / kMiB,
                static_cast<double>(run.state_bytes) / kMiB);
    CHECK(static_cast<std::uint64_t>(run.result.rows) == distinct, "groups %d, want %llu",
          run.result.rows, static_cast<unsigned long long>(distinct));
    if (i == 0) {
      first = std::move(run.result);
      Program whole{device, key, stats};
      stage::AggregateState state{whole.plan, whole.aggregate};
      state.accumulate(whole.env, frame_of(device, whole.env, rows, 0, total_rows));
      CHECK(same_groups(device, *first, state.finish(whole.env)),
            "frames differ from one frame of every row");
      continue;
    }
    CHECK(same_groups(device, *first, run.result), "run %d differs from run 0", i);
    warm.push_back(run.accumulate_ms + run.finish_ms);
  }
  std::sort(warm.begin(), warm.end());
  std::printf("median of %zu warm runs: %.1f ms (min %.1f, max %.1f)\n", warm.size(),
              warm[warm.size() / 2], warm.front(), warm.back());
  return 0;
}
