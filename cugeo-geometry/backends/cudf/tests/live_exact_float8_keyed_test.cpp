// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The keyed exact Float8 sum on the GPU: the (group, bin) runs, their
// compaction and finalization (stage_exact_float8.hpp), and the fused KNN
// average's TOLERANCE state built on them (point_region_knn_exact_average.hpp).
//
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "live_stage_support.hpp"
#pragma GCC diagnostic pop

#include "api_boundary.hpp"
#include "live_exact_sum.hpp"
#include "point_region_knn_exact_average.hpp"
#include "stage_plan/stage_exact_float8.cuh"
#include "stage_plan/stage_exact_float8.hpp"
#include "support/host_io.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <string_view>

namespace {

namespace stage = cugeo::geometry::cudf::detail::stage;
namespace knn = cugeo::geometry::cudf::detail::point_region_knn_average;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::test::download;

double const kNaN = std::numeric_limits<double>::quiet_NaN();
double const kInf = std::numeric_limits<double>::infinity();
double const kTiny = std::numeric_limits<double>::denorm_min();

struct Device final {
  cudaStream_t raw{};
  rmm::mr::cuda_memory_resource resource;
  Device() { CHECK(cudaStreamCreate(&raw) == cudaSuccess, "stream"); }
  ~Device() { (void)cudaStreamDestroy(raw); }
  ::cuda::stream_ref stream() const { return ::cuda::stream_ref{raw}; }
  rmm::device_async_resource_ref mr() { return rmm::device_async_resource_ref{resource}; }
  void sync() { CHECK(cudaStreamSynchronize(raw) == cudaSuccess, "sync"); }
};

template <class T>
rmm::device_buffer upload(Device& d, std::vector<T> const& host) {
  rmm::device_buffer buffer{host.size() * sizeof(T), d.stream(), d.mr()};
  if (!host.empty()) {
    CHECK(cudaMemcpyAsync(buffer.data(), host.data(), buffer.size(), cudaMemcpyHostToDevice,
                          d.raw) == cudaSuccess,
          "upload");
  }
  return buffer;
}

double oracle_average(std::vector<double> const& values) {
  if (values.empty()) return 0.0;
  std::vector<double> finite;
  bool nan = false, positive = false, negative = false;
  for (auto const v : values) {
    if (std::isnan(v)) nan = true;
    else if (std::isinf(v)) (v > 0 ? positive : negative) = true;
    else finite.push_back(v);
  }
  double sum{};
  if (nan || (positive && negative)) sum = kNaN;
  else if (positive) sum = kInf;
  else if (negative) sum = -kInf;
  else sum = exact_sum::fsum(finite);
  if (sum == 0.0) sum = 0.0;
  return sum / static_cast<double>(values.size());
}

bool same_bits(double got, double want) {
  if (std::isnan(want)) return std::isnan(got);
  return std::bit_cast<std::uint64_t>(got) == std::bit_cast<std::uint64_t>(want);
}

double random_value(std::mt19937_64& rng) {
  auto const pick = rng() % 100;
  if (pick < 50) return std::uniform_real_distribution<double>(0.0, 0.1)(rng);  // distances
  if (pick < 80) {
    std::uniform_int_distribution<int> exponent(-1074, 1000);
    auto const sign = (rng() & 1) != 0 ? -1.0 : 1.0;
    return sign * std::ldexp(std::uniform_real_distribution<double>(1.0, 2.0)(rng),
                             exponent(rng));
  }
  if (pick < 90) return (rng() & 1) != 0 ? 1e16 : -1e16;  // cancellation
  static double const specials[] = {0.0, -0.0, kTiny, -kTiny, 1.0, -1.0, kNaN, kInf, -kInf};
  // Keep non-finite values rare so most groups stay finite.
  return specials[rng() % (pick < 99 ? 6 : 9)];
}

struct Rows final {
  std::vector<std::int32_t> labels;
  std::vector<double> values;
};

// `groups` groups of 0..`per_group` values each, rows grouped consecutively
// (as a KNN page holds each query row's neighbours together).
Rows grouped_rows(std::mt19937_64& rng, std::int32_t groups, int per_group) {
  Rows rows;
  for (std::int32_t g = 0; g < groups; ++g) {
    auto const n = static_cast<int>(rng() % (per_group + 1));
    for (int i = 0; i < n; ++i) {
      rows.labels.push_back(g);
      rows.values.push_back(random_value(rng));
    }
  }
  return rows;
}

std::vector<double> oracle_averages(Rows const& rows, std::int32_t groups) {
  std::vector<std::vector<double>> by_group(static_cast<std::size_t>(groups));
  for (std::size_t i = 0; i < rows.labels.size(); ++i) {
    by_group[static_cast<std::size_t>(rows.labels[i])].push_back(rows.values[i]);
  }
  std::vector<double> out;
  for (auto const& values : by_group) out.push_back(oracle_average(values));
  return out;
}

// Feeds `rows` to a fresh ExactAverageRuns in pages cut at `cuts` (row
// offsets, ascending), pages in `page_order`, and returns every group's AVG.
std::vector<double> knn_state_averages(Device& d, Rows const& rows, std::int32_t groups,
                                       std::vector<std::size_t> cuts,
                                       std::vector<std::size_t> const& page_order) {
  cuts.insert(cuts.begin(), 0);
  cuts.push_back(rows.labels.size());
  auto const labels = upload(d, rows.labels);
  auto const values = upload(d, rows.values);
  rmm::device_buffer counts{static_cast<std::size_t>(groups) * sizeof(double), d.stream(),
                            d.mr()};
  rmm::device_buffer status{sizeof(std::uint32_t), d.stream(), d.mr()};
  CHECK(cudaMemsetAsync(counts.data(), 0, counts.size(), d.raw) == cudaSuccess &&
            cudaMemsetAsync(status.data(), 0, status.size(), d.raw) == cudaSuccess,
        "zero state");
  knn::ExactAverageRuns state{static_cast<std::size_t>(groups), d.stream(), d.mr()};
  for (auto const page : page_order) {
    auto const first = cuts[page];
    state.append(static_cast<std::int32_t const*>(labels.data()) + first,
                 static_cast<double const*>(values.data()) + first, cuts[page + 1] - first,
                 static_cast<double*>(counts.data()), static_cast<std::uint32_t*>(status.data()),
                 d.stream(), d.mr());
  }
  auto const averages = state.averages(static_cast<double const*>(counts.data()), d.stream(),
                                       d.mr());
  return download<double>(averages->view().data<double>(), static_cast<std::size_t>(groups), d.raw);
}

void check_averages(char const* what, std::vector<double> const& got,
                    std::vector<double> const& want) {
  ++g_checks;
  CHECK(got.size() == want.size(), "[%s] %zu groups, want %zu", what, got.size(), want.size());
  for (std::size_t g = 0; g < want.size(); ++g) {
    CHECK(same_bits(got[g], want[g]), "[%s] group %zu: %a, want %a", what, g, got[g], want[g]);
  }
}

// The fused KNN average's state is the exact AVG whatever the page split and
// page order.
void knn_state_pages(Device& d) {
  std::mt19937_64 rng{7};
  std::int32_t const groups = 3000;
  auto const rows = grouped_rows(rng, groups, 12);
  auto const want = oracle_averages(rows, groups);
  auto const n = rows.labels.size();
  check_averages("one page", knn_state_averages(d, rows, groups, {}, {0}), want);
  for (int trial = 0; trial < 4; ++trial) {
    std::vector<std::size_t> cuts;
    for (std::size_t c = 1 + rng() % 997; c < n; c += 1 + rng() % (trial == 0 ? 7 : 4000)) {
      cuts.push_back(c);
    }
    std::vector<std::size_t> order(cuts.size() + 1);
    std::iota(order.begin(), order.end(), 0);
    if (trial % 2 == 1) std::shuffle(order.begin(), order.end(), rng);
    check_averages("pages", knn_state_averages(d, rows, groups, cuts, order), want);
  }
}

// Enough rows (in many pages, groups spanning pages) to compact the side
// buffer mid-stream; the result must not change.
void knn_state_compaction(Device& d) {
  std::mt19937_64 rng{8};
  std::int32_t const groups = 200000;
  Rows rows;
  for (int i = 0; i < 6'000'000; ++i) {
    rows.labels.push_back(static_cast<std::int32_t>(rng() % groups));
    rows.values.push_back(random_value(rng));
  }
  auto const want = oracle_averages(rows, groups);
  // Pages of 300k rows: the buffer grows 0.3M, 0.6M, 1.2M, 2.4M, 4.8M rows,
  // so the 17th page finds 4.8M rows (above the 2^22 floor) with no room and
  // compacts. (Pages of 250k reach 4.0M, below the floor, and never compact.)
  std::vector<std::size_t> cuts;
  for (std::size_t c = 300'000; c < rows.labels.size(); c += 300'000) cuts.push_back(c);
  std::vector<std::size_t> order(cuts.size() + 1);
  std::iota(order.begin(), order.end(), 0);
  check_averages("compaction", knn_state_averages(d, rows, groups, cuts, order), want);
  std::shuffle(order.begin(), order.end(), rng);
  check_averages("compaction shuffled", knn_state_averages(d, rows, groups, cuts, order), want);
}

// Keyed rows and the column layout finalize to the same bits; compaction
// keeps the sums.
void keyed_matches_columns(Device& d) {
  std::mt19937_64 rng{9};
  std::int32_t const groups = 5000;
  auto rows = grouped_rows(rng, groups, 9);
  // Scatter the rows so runs are short and keys repeat far apart.
  std::vector<std::size_t> perm(rows.labels.size());
  std::iota(perm.begin(), perm.end(), 0);
  std::shuffle(perm.begin(), perm.end(), rng);
  Rows shuffled;
  for (auto const i : perm) {
    shuffled.labels.push_back(rows.labels[i]);
    shuffled.values.push_back(rows.values[i]);
  }
  auto const n = shuffled.labels.size();
  std::vector<std::int64_t> host_counts(static_cast<std::size_t>(groups));
  for (auto const l : shuffled.labels) ++host_counts[static_cast<std::size_t>(l)];
  auto const counts = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT64},
                                                    groups, ::cudf::mask_state::UNALLOCATED,
                                                    d.stream(), d.mr());
  CHECK(cudaMemcpyAsync(counts->mutable_view().data<std::int64_t>(), host_counts.data(),
                        host_counts.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice,
                        d.raw) == cudaSuccess,
        "counts");
  auto const labels = upload(d, shuffled.labels);
  auto const values = upload(d, shuffled.values);
  rmm::device_buffer keys{n * sizeof(std::uint64_t), d.stream(), d.mr()};
  rmm::device_buffer digits{n * sizeof(__int128_t), d.stream(), d.mr()};
  auto const runs = stage::exact_float8_label_runs(
      static_cast<std::int32_t const*>(labels.data()), static_cast<double const*>(values.data()),
      n, static_cast<std::uint64_t*>(keys.data()), static_cast<__int128_t*>(digits.data()),
      d.stream(), d.mr());
  ++g_checks;
  CHECK(runs > 0 && runs <= n, "label runs %zu of %zu rows", runs, n);
  stage::ExactFloat8KeyedRows const keyed{static_cast<std::uint64_t const*>(keys.data()),
                                          static_cast<__int128_t const*>(digits.data()), runs};
  auto const want = oracle_averages(shuffled, groups);
  auto const direct = stage::finalize_exact_float8(keyed, counts->view(), true, d.stream(), d.mr());
  check_averages("keyed", download<double>(direct.values->view().data<double>(), groups, d.raw),
                 want);
  auto const compacted = stage::compact_exact_float8(keyed, static_cast<std::size_t>(groups),
                                                     d.stream(), d.mr());
  auto const compacted_keys =
      download<std::uint64_t>(compacted.keys.data(), compacted.rows, d.raw);
  ++g_checks;
  CHECK(compacted.rows <= runs &&
            std::adjacent_find(compacted_keys.begin(), compacted_keys.end(),
                               std::greater_equal<>{}) == compacted_keys.end(),
        "compacted keys strictly ascend");
  auto const again = stage::finalize_exact_float8(
      {static_cast<std::uint64_t const*>(compacted.keys.data()),
       static_cast<__int128_t const*>(compacted.digits.data()), compacted.rows},
      counts->view(), true, d.stream(), d.mr());
  check_averages("compacted",
                 download<double>(again.values->view().data<double>(), groups, d.raw), want);
  // The column layout: one digit row per value.
  auto const value_column = ::cudf::column_view{::cudf::data_type{::cudf::type_id::FLOAT64},
                                              static_cast<::cudf::size_type>(n), values.data(),
                                              nullptr, 0};
  auto const digit_rows = stage::exact_float8_digit_rows(value_column, d.stream(), d.mr());
  // +0 rows carry a NULL bin (and a zero digit) there; give them bin 0, as
  // the keyed layout does.
  auto bins = digit_rows->get_column(0).view();
  auto const bin_bits = download<std::int32_t>(bins.head<std::int32_t>(), n, d.raw);
  std::vector<std::int32_t> dense_bins(bin_bits);
  if (bins.nullable()) {
    auto const mask =
        download<::cudf::bitmask_type>(bins.null_mask(), ::cudf::num_bitmask_words(n), d.raw);
    for (std::size_t i = 0; i < n; ++i) {
      if (!::cudf::bit_is_set(mask.data(), i)) dense_bins[i] = 0;
    }
  }
  auto const dense = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32},
                                                   static_cast<::cudf::size_type>(n),
                                                   ::cudf::mask_state::UNALLOCATED, d.stream(),
                                                   d.mr());
  CHECK(cudaMemcpyAsync(dense->mutable_view().data<std::int32_t>(), dense_bins.data(),
                        n * sizeof(std::int32_t), cudaMemcpyHostToDevice, d.raw) == cudaSuccess,
        "bins");
  ::cudf::column_view const label_column{::cudf::data_type{::cudf::type_id::INT32},
                                       static_cast<::cudf::size_type>(n), labels.data(), nullptr,
                                       0};
  auto const column = stage::finalize_exact_float8(
      label_column, ::cudf::table_view{{dense->view(), digit_rows->get_column(1).view()}},
      counts->view(), true, d.stream(), d.mr());
  check_averages("columns",
                 download<double>(column.values->view().data<double>(), groups, d.raw), want);
}

// One group holding millions of uncompacted digit rows finalizes about as
// fast as the same rows spread over as many groups: the rows are reduced by
// (group, bin) before the per-group carry, which then walks a few rows.
void hot_group(Device& d) {
  std::size_t const n = 4'000'000;
  std::mt19937_64 rng{10};
  std::vector<double> host(n);
  for (auto& v : host) v = std::uniform_real_distribution<double>(0.001, 0.1)(rng);
  auto const values = upload(d, host);
  auto const value_column = ::cudf::column_view{::cudf::data_type{::cudf::type_id::FLOAT64},
                                              static_cast<::cudf::size_type>(n), values.data(),
                                              nullptr, 0};
  auto const digits = stage::exact_float8_digit_rows(value_column, d.stream(), d.mr());
  auto const time = [&](std::int32_t groups) {
    std::vector<std::int32_t> labels(n);
    for (std::size_t i = 0; i < n; ++i) labels[i] = static_cast<std::int32_t>(i % groups);
    auto const label_buffer = upload(d, labels);
    std::vector<std::int64_t> host_counts(static_cast<std::size_t>(groups),
                                          static_cast<std::int64_t>(n / groups));
    auto const counts = upload(d, host_counts);
    ::cudf::column_view const label_column{::cudf::data_type{::cudf::type_id::INT32},
                                         static_cast<::cudf::size_type>(n), label_buffer.data(),
                                         nullptr, 0};
    ::cudf::column_view const count_column{::cudf::data_type{::cudf::type_id::INT64}, groups,
                                         counts.data(), nullptr, 0};
    double best = 1e30;
    for (int rep = 0; rep < 3; ++rep) {
      d.sync();
      auto const t0 = std::chrono::steady_clock::now();
      auto const result = stage::finalize_exact_float8(label_column, digits->view(),
                                                       count_column, true, d.stream(), d.mr());
      d.sync();
      best = std::min(best, std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count());
    }
    return best;
  };
  auto const spread = time(static_cast<std::int32_t>(n));
  auto const hot = time(1);
  std::printf("hot group: 4M rows in 1 group %.1f ms, in 4M groups %.1f ms\n", hot, spread);
  ++g_checks;
  // A per-row walk on one thread takes seconds here; the reduction keeps the
  // hot group within a small factor of the spread one, even on a shared GPU.
  CHECK(hot <= 4.0 * spread + 100.0, "hot group %.1f ms vs spread %.1f ms", hot, spread);
}

}

// --small: the small fixtures only (for the sanitizers).
int main(int argc, char** argv) {
  auto const small = argc == 2 && std::string_view{argv[1]} == "--small";
  CHECK(argc == 1 || small, "usage: [--small]");
  cuda_check(cuInit(0));
  Context context;
  Device device;
  knn_state_pages(device);
  keyed_matches_columns(device);
  if (!small) {
    knn_state_compaction(device);
    hot_group(device);
  }
  std::printf("keyed exact Float8 sum and KNN AVG state: %d checks PASS\n", g_checks);
  return 0;
}
