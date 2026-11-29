// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "live_exact_sum.hpp"
#include "live_point_region_knn_average_top_k_fake.hpp"
#include "point_region_knn_average_top_k_internal.hpp"

#include <algorithm>
#include <cfloat>

namespace knn_average_top_k_test {

namespace {

using exact_sum::ExactSum;

struct Lcg final {
  std::uint64_t state;
  std::uint64_t next()
  {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return state >> 11;
  }
};

}

// Random dense labels and scores of mixed magnitudes and signs (negated
// LOWER scores are negative), plus groups of one row, an unproved (+inf)
// row and a group whose rows round on every addition. The first row of each
// group carries its score; every other row is -DBL_MAX. A multi-row score
// is at least the exact mean M plus (m + 1) * 2^-53 * |M|, m = rows * k:
// above every float8 AVG of the group's pairs whose real mean is M.
void group_mean_scores_bound_the_exact_mean(
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
{
  constexpr std::uint64_t k = 7;
  for (std::uint64_t const seed : {1ULL, 2ULL, 3ULL}) {
    Lcg random{seed};
    std::uint64_t const groups = 50 + random.next() % 200;
    std::uint64_t const rows = groups * 6;
    std::vector<std::int32_t> labels(rows);
    for (std::uint64_t row = 0; row < rows; ++row) {
      labels[row] = static_cast<std::int32_t>(
          row < groups ? row : random.next() % groups);
    }
    for (std::uint64_t row = rows - 1; row > 0; --row) {
      std::swap(labels[row], labels[random.next() % (row + 1)]);
    }
    // The last group holds one row.
    auto const single = static_cast<std::int32_t>(groups - 1);
    auto kept = false;
    for (auto& label : labels) {
      if (label != single) continue;
      if (kept) label = static_cast<std::int32_t>(random.next() % (groups - 1));
      kept = true;
    }
    auto const negative = seed == 2;
    std::vector<double> scores(rows);
    for (std::uint64_t row = 0; row < rows; ++row) {
      auto const mantissa =
          1.0 + static_cast<double>(random.next() % (1ULL << 52)) * 0x1p-52;
      auto const exponent = static_cast<int>(random.next() % 61) - 30;
      scores[row] = (negative ? -1.0 : 1.0) * std::ldexp(mantissa, exponent);
    }
    // Group 0 adds 1 + 2^-52 repeatedly onto 2^53: every addition rounds.
    for (std::uint64_t row = 0; row < rows; ++row) {
      if (labels[row] == 0) scores[row] = 1.0 + 0x1p-52;
    }
    scores[static_cast<std::size_t>(
        std::find(labels.begin(), labels.end(), 0) - labels.begin())] =
        0x1p53;
    if (seed == 3) {
      scores[static_cast<std::size_t>(
          std::find(labels.begin(), labels.end(), 1) - labels.begin())] =
          std::numeric_limits<double>::infinity();
    }

    rmm::device_buffer device_labels{rows * sizeof(std::int32_t), stream,
                                     resource};
    rmm::device_buffer device_scores{rows * sizeof(double), stream, resource};
    rmm::device_buffer keys{groups * sizeof(std::uint64_t), stream, resource};
    rmm::device_buffer first_rows{groups * sizeof(std::uint64_t), stream,
                                  resource};
    rmm::device_buffer group_rows{groups * sizeof(std::uint32_t), stream,
                                  resource};
    rmm::device_buffer wide_rows{rows * sizeof(std::int32_t), stream,
                                 resource};
    rmm::device_buffer wide_count{sizeof(std::uint64_t), stream, resource};
    auto* const raw_stream = reinterpret_cast<void*>(stream.get());
    runtime(cudaMemcpyAsync(device_labels.data(), labels.data(),
                            device_labels.size(), cudaMemcpyHostToDevice,
                            stream.get()));
    runtime(cudaMemcpyAsync(device_scores.data(), scores.data(),
                            device_scores.size(), cudaMemcpyHostToDevice,
                            stream.get()));
    std::uint64_t select_bytes{};
    assert(cugeo_geometry_cudf_query_knn_wide_group_rows_scratch(rows, &select_bytes,
                                                   raw_stream) ==
           CUGEO_GEOMETRY_CUDF_SUCCESS);
    rmm::device_buffer select_scratch{select_bytes, stream, resource};
    assert(cugeo_geometry_cudf_launch_knn_wide_group_rows(
               static_cast<std::int32_t const*>(device_labels.data()), rows,
               groups, static_cast<std::uint32_t*>(group_rows.data()),
               static_cast<std::int32_t*>(wide_rows.data()),
               static_cast<std::uint64_t*>(wide_count.data()),
               select_scratch.data(), select_scratch.size(),
               raw_stream) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    std::uint64_t members{};
    runtime(cudaMemcpyAsync(&members, wide_count.data(), sizeof(members),
                            cudaMemcpyDeviceToHost, stream.get()));
    runtime(cudaStreamSynchronize(stream.get()));
    std::uint64_t expected_members{};
    for (std::uint64_t row = 0; row < rows; ++row) {
      expected_members +=
          std::count(labels.begin(), labels.end(), labels[row]) > 1 ? 1 : 0;
    }
    assert(members == expected_members && members < rows);
    rmm::device_buffer wide_labels{members * sizeof(std::int32_t), stream,
                                   resource};
    rmm::device_buffer member_labels{members * sizeof(std::int32_t), stream,
                                     resource};
    rmm::device_buffer member_rows{members * sizeof(std::int32_t), stream,
                                   resource};
    rmm::device_buffer member_sums{members * sizeof(double), stream,
                                   resource};
    rmm::device_buffer sums{groups * sizeof(double), stream, resource};
    std::uint64_t scratch_bytes{};
    assert(cugeo_geometry_cudf_query_knn_group_members_scratch(members, groups,
                                                 &scratch_bytes, raw_stream) ==
           CUGEO_GEOMETRY_CUDF_SUCCESS);
    rmm::device_buffer scratch{scratch_bytes, stream, resource};
    assert(cugeo_geometry_cudf_launch_knn_group_members(
               static_cast<std::int32_t const*>(device_labels.data()), members,
               groups, static_cast<std::int32_t const*>(wide_rows.data()),
               static_cast<std::int32_t*>(wide_labels.data()),
               static_cast<std::int32_t*>(member_labels.data()),
               static_cast<std::int32_t*>(member_rows.data()), scratch.data(),
               scratch.size(), raw_stream) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    std::vector<std::int32_t> listed(members);
    runtime(cudaMemcpyAsync(listed.data(), member_rows.data(), listed.size() *
                            sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                            stream.get()));
    assert(cugeo_geometry_cudf_launch_group_knn_scores(
               static_cast<std::int32_t const*>(device_labels.data()), rows,
               groups, true, k,
               static_cast<double const*>(device_scores.data()),
               static_cast<double*>(device_scores.data()),
               static_cast<std::uint64_t*>(keys.data()),
               static_cast<std::uint64_t*>(first_rows.data()),
               static_cast<std::uint32_t*>(group_rows.data()), members,
               static_cast<std::int32_t const*>(member_labels.data()),
               static_cast<std::int32_t const*>(member_rows.data()),
               static_cast<double*>(member_sums.data()),
               static_cast<double*>(sums.data()), scratch.data(),
               scratch.size(), raw_stream) == CUGEO_GEOMETRY_CUDF_SUCCESS);
    auto const grouped = copy_double(
        ::cudf::column_view{::cudf::data_type{::cudf::type_id::FLOAT64},
                          static_cast<::cudf::size_type>(rows),
                          device_scores.data(), nullptr, 0},
        stream);
    runtime(cudaStreamSynchronize(stream.get()));

    // The multi-row groups' rows, by ascending label, ascending row within
    // a label.
    for (std::uint64_t index = 1; index < members; ++index) {
      auto const a = listed[index - 1];
      auto const b = listed[index];
      assert(labels[a] < labels[b] || (labels[a] == labels[b] && a < b));
    }
    std::uint64_t tighter{};
    for (std::uint64_t group = 0; group < groups; ++group) {
      std::vector<std::uint64_t> members;
      for (std::uint64_t row = 0; row < rows; ++row) {
        if (labels[row] == static_cast<std::int32_t>(group)) {
          members.push_back(row);
        }
      }
      auto const first = members.front();
      for (auto const row : members) {
        if (row != first) assert(grouped[row] == -DBL_MAX);
      }
      auto const score = grouped[first];
      auto largest = -std::numeric_limits<double>::infinity();
      for (auto const row : members) largest = std::max(largest, scores[row]);
      if (std::isinf(largest)) {
        assert(score == largest);
        continue;
      }
      auto const count = static_cast<double>(members.size());
      if (members.size() == 1) {
        assert(score == largest);
        continue;
      }
      ExactSum sum;
      for (auto const row : members) sum.add(scores[row]);
      // score * count - S - |S| * (m + 1) * 2^-53 >= 0.
      ExactSum gap;
      gap.add_product(score, count);
      gap.add_scaled(sum, -1.0);
      gap.add_scaled(sum, -static_cast<double>(sum.sign()) *
                              (count * static_cast<double>(k) + 1.0) *
                              0x1p-53);
      assert(gap.sign() >= 0);
      // Never looser than the widened largest score.
      auto const widen = (2.0 * count * static_cast<double>(k) + 4.0) *
                         0x1p-53 * std::fabs(largest);
      assert(score <= largest + 2.0 * widen);
      if (score < largest) ++tighter;
    }
    assert(tighter * 2 > groups);
  }
}

// The MAX/MIN fold keeps distance bits as they are, so a zero with a sign
// bit (which the exact cursor never emits) is refused rather than folded
// into +0, and +0 folds as itself.
void extrema_fold_refuses_signed_zero(::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref resource)
{
  auto* const raw_stream = reinterpret_cast<void*>(stream.get());
  for (bool const maximum : {false, true}) {
    for (double const zero : {0.0, -0.0}) {
      std::vector<std::int32_t> const labels{0, 0};
      std::vector<double> const values{zero, 2.0};
      rmm::device_buffer device_labels{labels.data(),
                                       labels.size() * sizeof(labels[0]),
                                       stream, resource};
      rmm::device_buffer device_values{values.data(),
                                       values.size() * sizeof(values[0]),
                                       stream, resource};
      rmm::device_buffer counts{sizeof(double), stream, resource};
      rmm::device_buffer extrema{sizeof(std::uint64_t), stream, resource};
      rmm::device_buffer selected{sizeof(std::int32_t), stream, resource};
      rmm::device_buffer output{sizeof(double), stream, resource};
      rmm::device_buffer status{sizeof(std::uint32_t), stream, resource};
      runtime(cudaMemsetAsync(counts.data(), 0, counts.size(), stream.get()));
      runtime(cudaMemsetAsync(selected.data(), 0, selected.size(),
                              stream.get()));
      runtime(cudaMemsetAsync(status.data(), 0, status.size(), stream.get()));
      assert(cugeo_geometry_cudf_launch_reset_knn_extrema(
                 static_cast<std::uint64_t*>(extrema.data()), 1, maximum,
                 raw_stream) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      assert(cugeo_geometry_cudf_launch_fold_knn_extrema(
                 static_cast<std::int32_t const*>(device_labels.data()),
                 static_cast<double const*>(device_values.data()), 2, 1,
                 maximum, static_cast<double*>(counts.data()),
                 static_cast<std::uint64_t*>(extrema.data()),
                 static_cast<std::uint32_t*>(status.data()),
                 raw_stream) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      assert(cugeo_geometry_cudf_launch_select_knn_extrema(
                 static_cast<std::uint64_t const*>(extrema.data()),
                 static_cast<double const*>(counts.data()), 1,
                 static_cast<std::int32_t const*>(selected.data()), 1,
                 static_cast<double*>(output.data()),
                 static_cast<std::uint32_t*>(status.data()),
                 raw_stream) == CUGEO_GEOMETRY_CUDF_SUCCESS);
      std::uint32_t host_status{};
      double value{};
      runtime(cudaMemcpyAsync(&host_status, status.data(), sizeof(host_status),
                              cudaMemcpyDeviceToHost, stream.get()));
      runtime(cudaMemcpyAsync(&value, output.data(), sizeof(value),
                              cudaMemcpyDeviceToHost, stream.get()));
      runtime(cudaStreamSynchronize(stream.get()));
      if (std::signbit(zero)) {
        assert(host_status ==
               point_region_knn_average::kPostgreSqlFloat8InvalidState);
      } else {
        assert(host_status == 0);
        assert(std::bit_cast<std::uint64_t>(value) ==
               std::bit_cast<std::uint64_t>(maximum ? 2.0 : 0.0));
      }
    }
  }
}

}
