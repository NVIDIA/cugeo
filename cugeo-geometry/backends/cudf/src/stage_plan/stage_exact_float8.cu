// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_exact_float8.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "stage_plan/stage_exact_float8.cuh"

#include <cub/device/device_for.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/util_type.cuh>
#include <cuda/std/functional>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cudf/column/column_factories.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr std::uint32_t kOverflow = 1;
constexpr std::uint32_t kCapacity = 2;
constexpr int kBinBits = kExactFloat8KeyBinBits;
constexpr std::int32_t kBinBias = kExactFloat8KeyBinBias;

struct DigitRows final {
  double const* values;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  std::int32_t* bins;
  __int128_t* digits;
  bool* contributes;
  __device__ void operator()(::cudf::size_type row) const {
    ExactFloat8Digit digit{};
    auto const valid = mask == nullptr || ::cudf::bit_is_set(mask, offset + row);
    auto const used = valid && exact_float8_digit(values[row], digit);
    bins[row] = used ? digit.bin : 0;
    digits[row] = used ? digit.digit : 0;
    contributes[row] = used;
  }
};

struct SortKeys final {
  std::int32_t const* labels;
  std::int32_t const* bins;
  std::uint64_t* keys;
  std::int32_t* rows;
  __device__ void operator()(::cudf::size_type row) const {
    keys[row] = exact_float8_key(labels[row], bins[row]);
    rows[row] = row;
  }
};

struct InitialGroups final {
  std::int64_t const* counts;
  std::int64_t max_values;
  double* out;
  std::uint32_t* errors;
  __device__ void operator()(::cudf::size_type group) const {
    out[group] = 0.0;
    if (counts[group] > max_values) atomicOr(errors, kCapacity);
  }
};

// The nearest-even double to the non-negative integer whose base-2^32
// words [lo, hi) are `word`, in units of 2^-1074. Every sum of doubles is a
// multiple of 2^-1074, so a subnormal result is exact and only a result with
// more than 53 significant bits rounds.
__device__ double round_magnitude(std::uint32_t const* word, int lo, int hi) {
  auto top = hi - 1;
  while (top >= lo && word[top] == 0) --top;
  if (top < lo) return 0.0;
  // CUDA's __clz returns unsigned on ARM64/GCC. Keep positions signed so
  // the descending loop terminates after bit zero for subnormal sums.
  auto const leading = top * kExactFloat8BinBits + (31 - static_cast<int>(__clz(word[top])));
  auto const low = leading > 52 ? leading - 52 : 0;
  auto const bit = [&](int position) -> std::uint64_t {
    auto const index = position / kExactFloat8BinBits;
    if (index < lo) return 0;
    return (word[index] >> (position % kExactFloat8BinBits)) & 1u;
  };
  std::uint64_t significand = 0;
  for (auto position = leading; position >= low; --position) {
    significand = (significand << 1) | bit(position);
  }
  if (low > 0) {
    auto const half = bit(low - 1) != 0;
    // Any bit below the half bit (positions [0, low - 1)).
    auto const below = low - 1;
    auto const whole = below / kExactFloat8BinBits;
    auto sticky = false;
    for (auto i = lo; i < whole && !sticky; ++i) sticky = word[i] != 0;
    auto const part = below % kExactFloat8BinBits;
    if (!sticky && whole >= lo && part != 0) {
      sticky = (word[whole] & ((1u << part) - 1u)) != 0;
    }
    if (half && (sticky || (significand & 1u) != 0)) ++significand;
  }
  return ldexp(static_cast<double>(significand), low - 1074);
}

// One thread per group segment of the (label, bin) runs (one row per
// distinct (label, bin), `*runs` rows): the thread at a group's first run
// adds the digits in ascending bin into base-2^32 words with a signed carry (two's complement above the last word), rounds
// once and applies the non-finite, -0 and overflow rules. A digit sum is
// below 2^126 (at most 2^42 values below 2^84), and the carry left after a
// word is written is below 2^95, so the __int128 accumulator never wraps.
__global__ void finalize_segments(std::uint64_t const* keys, __int128_t const* digits,
                                  std::int64_t const* counts, std::int32_t const* runs,
                                  bool average, double* out, std::uint32_t* errors) {
  auto const total = static_cast<std::int64_t>(*runs);
  auto const start = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (start >= total) return;
  auto const group = keys[start] >> kBinBits;
  if (start != 0 && (keys[start - 1] >> kBinBits) == group) return;
  std::int64_t nan{};
  std::int64_t positive_infinity{};
  std::int64_t negative_infinity{};
  std::int64_t negative_zero{};
  std::uint32_t word[kExactFloat8Words];
  __int128_t pending = 0;
  int lo = -1;
  int cursor = -1;
  bool fits = true;
  auto flush = [&]() {
    if (cursor >= kExactFloat8Words) {
      fits = false;
      return;
    }
    word[cursor++] = static_cast<std::uint32_t>(pending & 0xffffffffu);
    pending >>= kExactFloat8BinBits;
  };
  for (auto i = start; i < total && (keys[i] >> kBinBits) == group; ++i) {
    auto const bin = static_cast<std::int32_t>(keys[i] & ((1u << kBinBits) - 1u)) - kBinBias;
    auto const digit = digits[i];
    switch (bin) {
      case kExactFloat8NaN: nan += static_cast<std::int64_t>(digit); continue;
      case kExactFloat8PositiveInfinity:
        positive_infinity += static_cast<std::int64_t>(digit);
        continue;
      case kExactFloat8NegativeInfinity:
        negative_infinity += static_cast<std::int64_t>(digit);
        continue;
      case kExactFloat8NegativeZero: negative_zero += static_cast<std::int64_t>(digit); continue;
      default: break;
    }
    if (cursor < 0) lo = cursor = bin;
    while (fits && cursor < bin) flush();
    pending += digit;
  }
  if (cursor >= 0) {
    while (fits && pending != 0 && pending != -1) flush();
  }
  auto const count = counts[group];
  double sum{};
  if (!fits) {
    atomicOr(errors, kCapacity);
  } else if (nan > 0 || (positive_infinity > 0 && negative_infinity > 0)) {
    sum = __longlong_as_double(0x7ff8000000000000LL);
  } else if (positive_infinity > 0 || negative_infinity > 0) {
    sum = positive_infinity > 0
              ? __longlong_as_double(0x7ff0000000000000LL)
              : __longlong_as_double(static_cast<long long>(0xfff0000000000000ULL));
  } else if (cursor >= 0) {
    auto hi = cursor;
    auto const negative = pending == -1;
    if (negative) {
      // Magnitude: two's complement of the words (every word below lo is 0).
      for (auto i = lo; i < hi; ++i) word[i] = ~word[i];
      auto i = lo;
      for (; i < hi; ++i) {
        if (++word[i] != 0) break;
      }
      if (i == hi) {
        if (hi < kExactFloat8Words) {
          word[hi++] = 1;
        } else {
          atomicOr(errors, kCapacity);
        }
      }
    }
    sum = round_magnitude(word, lo, hi);
    if (negative) sum = -sum;
    if (isinf(sum)) atomicOr(errors, kOverflow);
  }
  if (!average && sum == 0.0 && negative_zero == count) sum = -0.0;
  out[group] = average ? __ddiv_rn(sum, static_cast<double>(count)) : sum;
}

std::atomic<std::int64_t> g_max_values_override{0};

}

std::int64_t exact_float8_max_values() noexcept {
  auto const bound = g_max_values_override.load(std::memory_order_relaxed);
  return bound != 0 ? bound : kExactFloat8MaxValues;
}

void set_exact_float8_max_values(std::int64_t values) noexcept {
  g_max_values_override.store(values, std::memory_order_relaxed);
}

std::unique_ptr<::cudf::table> exact_float8_digit_rows(::cudf::column_view values,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr) {
  if (values.type().id() != ::cudf::type_id::FLOAT64) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact Float8 digits type");
  }
  auto const rows = values.size();
  auto bins = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                            ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto digits = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::DECIMAL128, 0}, rows,
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (rows != 0) {
    auto contributes = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::BOOL8}, rows,
                                                     ::cudf::mask_state::UNALLOCATED, stream, mr);
    require_cuda(cub::DeviceFor::Bulk(
                     rows,
                     DigitRows{values.data<double>(), values.null_mask(), values.offset(),
                               bins->mutable_view().data<std::int32_t>(),
                               digits->mutable_view().data<__int128_t>(),
                               contributes->mutable_view().data<bool>()},
                     stream.get()),
                 "exact Float8 digits");
    auto [mask, nulls] = ::cudf::bools_to_mask(contributes->view(), stream, mr);
    if (nulls != 0) bins->set_null_mask(std::move(*mask), nulls);
  }
  std::vector<std::unique_ptr<::cudf::column>> columns;
  columns.push_back(std::move(bins));
  columns.push_back(std::move(digits));
  return std::make_unique<::cudf::table>(std::move(columns));
}

namespace {

struct LabelKeys final {
  std::int32_t const* labels;
  double const* values;
  __device__ std::uint64_t operator()(std::size_t row) const {
    ExactFloat8Digit digit{};
    return exact_float8_key(labels[row], exact_float8_digit(values[row], digit) ? digit.bin : 0);
  }
};

struct LabelDigits final {
  double const* values;
  __device__ __int128_t operator()(std::size_t row) const {
    ExactFloat8Digit digit{};
    return exact_float8_digit(values[row], digit) ? digit.digit : __int128_t{0};
  }
};

struct CopyKeys final {
  std::uint64_t const* in;
  std::uint64_t* keys;
  std::int32_t* rows;
  __device__ void operator()(::cudf::size_type row) const {
    keys[row] = in[row];
    rows[row] = row;
  }
};

::cudf::size_type checked_rows(std::size_t rows) {
  if (rows > static_cast<std::size_t>(std::numeric_limits<::cudf::size_type>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "exact Float8 digit rows exceed 2^31");
  }
  return static_cast<::cudf::size_type>(rows);
}

// Enough low key bits for labels below `groups`.
int key_end_bit(std::size_t groups) {
  int end_bit = kBinBits + 1;
  while (end_bit < 64 && (static_cast<std::uint64_t>(groups) >> (end_bit - kBinBits)) != 0) {
    ++end_bit;
  }
  return end_bit;
}

// Distinct-key runs of `rows` digit rows, sorted by key, with the run count
// on the device. `fill(keys, order)` writes each row's key and its row
// index; `digits` is indexed by row.
struct SortedRuns final {
  rmm::device_buffer keys;
  rmm::device_buffer digits;
  rmm::device_buffer count;
};

template <typename Fill>
SortedRuns sort_runs(::cudf::size_type rows, int end_bit, Fill fill, __int128_t const* digits,
                     ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const bytes = static_cast<std::size_t>(rows);
  // Double-buffered sort: no key/order copies in the scratch. After it, the
  // idle key buffer takes the run keys and the idle order buffer is freed
  // before the run digits are allocated, so the peak is 36 bytes a row.
  rmm::device_buffer key_buffers[2]{rmm::device_buffer{bytes * sizeof(std::uint64_t), stream, mr},
                                    rmm::device_buffer{bytes * sizeof(std::uint64_t), stream, mr}};
  std::optional<rmm::device_buffer> order_buffers[2];
  order_buffers[0].emplace(bytes * sizeof(std::int32_t), stream, mr);
  order_buffers[1].emplace(bytes * sizeof(std::int32_t), stream, mr);
  cub::DoubleBuffer<std::uint64_t> keys{static_cast<std::uint64_t*>(key_buffers[0].data()),
                                        static_cast<std::uint64_t*>(key_buffers[1].data())};
  cub::DoubleBuffer<std::int32_t> order{static_cast<std::int32_t*>(order_buffers[0]->data()),
                                        static_cast<std::int32_t*>(order_buffers[1]->data())};
  fill(keys.Current(), order.Current());
  {
    std::size_t scratch_bytes{};
    require_cuda(cub::DeviceRadixSort::SortPairs(nullptr, scratch_bytes, keys, order, rows, 0,
                                                 end_bit, stream.get()),
                 "exact Float8 sort size");
    rmm::device_buffer scratch{scratch_bytes, stream, mr};
    require_cuda(cub::DeviceRadixSort::SortPairs(scratch.data(), scratch_bytes, keys, order, rows,
                                                 0, end_bit, stream.get()),
                 "exact Float8 sort");
  }
  auto const current = keys.selector;
  order_buffers[1 - order.selector].reset();
  SortedRuns runs{std::move(key_buffers[1 - current]),
                  rmm::device_buffer{bytes * sizeof(__int128_t), stream, mr},
                  rmm::device_buffer{sizeof(std::int32_t), stream, mr}};
  // One row per (group, bin): the per-group carry then walks at most a few
  // dozen rows, however many values a group holds.
  auto const gathered = thrust::make_permutation_iterator(digits, order.Current());
  auto reduce = [&](void* scratch, std::size_t& scratch_bytes) {
    return cub::DeviceReduce::ReduceByKey(
        scratch, scratch_bytes, keys.Current(), static_cast<std::uint64_t*>(runs.keys.data()),
        gathered, static_cast<__int128_t*>(runs.digits.data()),
        static_cast<std::int32_t*>(runs.count.data()), ::cuda::std::plus<__int128_t>{}, rows,
        stream.get());
  };
  std::size_t reduce_bytes{};
  require_cuda(reduce(nullptr, reduce_bytes), "exact Float8 reduce size");
  rmm::device_buffer reduce_scratch{reduce_bytes, stream, mr};
  require_cuda(reduce(reduce_scratch.data(), reduce_bytes), "exact Float8 reduce");
  return runs;
}

std::int32_t read_count(rmm::device_buffer const& count, ::cuda::stream_ref stream) {
  std::int32_t host{};
  require_cuda(cudaMemcpyAsync(&host, count.data(), sizeof(host), cudaMemcpyDeviceToHost,
                               stream.get()),
               "exact Float8 run count read");
  require_cuda(cudaStreamSynchronize(stream.get()), "exact Float8 run count");
  return host;
}

void require_counts(::cudf::column_view counts) {
  if (counts.type().id() != ::cudf::type_id::INT64 || counts.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact Float8 finalization counts");
  }
}

// Rounds every group from `rows` digit rows (`fill` and `digits` as in
// sort_runs).
template <typename Fill>
ExactFloat8Result finalize_rows(::cudf::size_type rows, Fill fill, __int128_t const* digits,
                                ::cudf::column_view counts, bool average, ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr) {
  auto const groups = counts.size();
  ExactFloat8Result result;
  result.values = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::FLOAT64}, groups,
                                                ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (groups == 0) return result;
  auto* out = result.values->mutable_view().data<double>();
  rmm::device_buffer errors{sizeof(std::uint32_t), stream, mr};
  require_cuda(cudaMemsetAsync(errors.data(), 0, errors.size(), stream.get()),
               "exact Float8 error flags");
  auto* error_flags = static_cast<std::uint32_t*>(errors.data());
  require_cuda(cub::DeviceFor::Bulk(
                   groups,
                   InitialGroups{counts.data<std::int64_t>(), exact_float8_max_values(), out,
                                 error_flags},
                   stream.get()),
               "exact Float8 groups");
  if (rows != 0) {
    auto const runs = sort_runs(rows, key_end_bit(static_cast<std::size_t>(groups)), fill, digits,
                                stream, mr);
    constexpr int kThreads = 128;
    auto const blocks = static_cast<unsigned>((static_cast<std::int64_t>(rows) + kThreads - 1) /
                                              kThreads);
    finalize_segments<<<blocks, kThreads, 0, stream.get()>>>(
        static_cast<std::uint64_t const*>(runs.keys.data()),
        static_cast<__int128_t const*>(runs.digits.data()), counts.data<std::int64_t>(),
        static_cast<std::int32_t const*>(runs.count.data()), average, out, error_flags);
    require_cuda(cudaGetLastError(), "exact Float8 finalization");
  }
  std::uint32_t host{};
  require_cuda(cudaMemcpyAsync(&host, errors.data(), sizeof(host), cudaMemcpyDeviceToHost,
                               stream.get()),
               "exact Float8 error read");
  require_cuda(cudaStreamSynchronize(stream.get()), "exact Float8 finalization complete");
  if ((host & kCapacity) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, "Float8 SUM/AVG group exceeds 2^42 values");
  }
  result.overflow = (host & kOverflow) != 0;
  return result;
}

}

ExactFloat8Result finalize_exact_float8(::cudf::column_view labels, ::cudf::table_view digits,
                                        ::cudf::column_view counts, bool average,
                                        ::cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr) {
  auto const rows = labels.size();
  if (digits.num_columns() != 2 || digits.num_rows() != rows ||
      labels.type().id() != ::cudf::type_id::INT32 || labels.has_nulls() ||
      digits.column(0).type().id() != ::cudf::type_id::INT32 || digits.column(0).has_nulls() ||
      digits.column(1).type() != ::cudf::data_type{::cudf::type_id::DECIMAL128, 0}) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact Float8 finalization layout");
  }
  require_counts(counts);
  auto fill = [&](std::uint64_t* keys, std::int32_t* order) {
    require_cuda(cub::DeviceFor::Bulk(rows,
                                      SortKeys{labels.data<std::int32_t>(),
                                               digits.column(0).data<std::int32_t>(), keys,
                                               order},
                                      stream.get()),
                 "exact Float8 sort keys");
  };
  return finalize_rows(rows, fill, digits.column(1).data<__int128_t>(), counts, average, stream,
                       mr);
}

ExactFloat8Result finalize_exact_float8(ExactFloat8KeyedRows rows, ::cudf::column_view counts,
                                        bool average, ::cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr) {
  require_counts(counts);
  auto const count = checked_rows(rows.rows);
  auto fill = [&](std::uint64_t* keys, std::int32_t* order) {
    require_cuda(cub::DeviceFor::Bulk(count, CopyKeys{rows.keys, keys, order}, stream.get()),
                 "exact Float8 keyed rows");
  };
  return finalize_rows(count, fill, rows.digits, counts, average, stream, mr);
}

ExactFloat8Runs compact_exact_float8(ExactFloat8KeyedRows in, std::size_t groups,
                                     ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const count = checked_rows(in.rows);
  if (count == 0) {
    return {rmm::device_buffer{0, stream, mr}, rmm::device_buffer{0, stream, mr}, 0};
  }
  auto fill = [&](std::uint64_t* keys, std::int32_t* order) {
    require_cuda(cub::DeviceFor::Bulk(count, CopyKeys{in.keys, keys, order}, stream.get()),
                 "exact Float8 keyed rows");
  };
  auto runs = sort_runs(count, key_end_bit(groups), fill, in.digits, stream, mr);
  auto const rows = static_cast<std::size_t>(read_count(runs.count, stream));
  return {std::move(runs.keys), std::move(runs.digits), rows};
}

std::size_t exact_float8_label_runs(std::int32_t const* labels, double const* values,
                                    std::size_t rows, std::uint64_t* keys, __int128_t* digits,
                                    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const count = checked_rows(rows);
  if (count == 0) return 0;
  thrust::counting_iterator<std::size_t> const positions{0};
  auto const row_keys = thrust::make_transform_iterator(positions, LabelKeys{labels, values});
  auto const row_digits = thrust::make_transform_iterator(positions, LabelDigits{values});
  rmm::device_buffer runs{sizeof(std::int32_t), stream, mr};
  auto reduce = [&](void* scratch, std::size_t& scratch_bytes) {
    return cub::DeviceReduce::ReduceByKey(scratch, scratch_bytes, row_keys, keys, row_digits,
                                          digits, static_cast<std::int32_t*>(runs.data()),
                                          ::cuda::std::plus<__int128_t>{}, count, stream.get());
  };
  std::size_t scratch_bytes{};
  require_cuda(reduce(nullptr, scratch_bytes), "exact Float8 label runs size");
  rmm::device_buffer scratch{scratch_bytes, stream, mr};
  require_cuda(reduce(scratch.data(), scratch_bytes), "exact Float8 label runs");
  return static_cast<std::size_t>(read_count(runs, stream));
}

}
