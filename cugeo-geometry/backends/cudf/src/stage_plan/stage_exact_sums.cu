// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Exact Decimal / NUMERIC aggregate states and results (stage_exact_sums.hpp),
// at 38 digits or, when a value needs more, at 154 (stage_exact_columns.cuh
// tiered()).

#include "stage_plan/stage_exact_sums.hpp"

#include "cuda_failure.hpp"
#include "stage_plan/stage_exact_columns.cuh"

#include <cub/device/device_for.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/transform.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/traits.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "CUB_DETAIL_DEBUG_ENABLE_SYNC changes asynchronous query execution semantics"
#endif

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using exact::Number;
using exact::Operand;
using exact::Status;
using exact::U256;
using exact::WideNumber;
using exact::u128;
using ColumnPtr = std::unique_ptr<::cudf::column>;

constexpr exact::u64 kPart = 10000000000000000000ull;  // 10^19

// A signed 256-bit sum, its magnitude below 2^255.
struct Signed final {
  U256 magnitude;
  bool negative;
};

__device__ inline bool small(U256 const& value) { return value.w[3] < (1ull << 62); }

// total += (-1)^negative * magnitude; false when an operand reaches 2^254.
__device__ inline bool accumulate(Signed& total, U256 const& magnitude, bool negative) {
  if (!small(magnitude) || !small(total.magnitude)) return false;
  if (total.negative == negative) {
    total.magnitude = exact::add(total.magnitude, magnitude);
  } else if (exact::compare(total.magnitude, magnitude) >= 0) {
    total.magnitude = exact::subtract(total.magnitude, magnitude);
  } else {
    total.magnitude = exact::subtract(magnitude, total.magnitude);
    total.negative = negative;
  }
  return true;
}

__device__ inline void magnitude_of(__int128_t value, u128& magnitude, bool& negative) {
  negative = value < 0;
  magnitude = negative ? static_cast<u128>(-(value + 1)) + 1 : static_cast<u128>(value);
}

// low + high * 10^19 (exact: |high| < 2^127 keeps the product below 2^191).
__device__ inline Signed combined(__int128_t low, __int128_t high) {
  Signed total{exact::wide(0), false};
  u128 magnitude = 0;
  bool negative = false;
  magnitude_of(high, magnitude, negative);
  auto part = exact::wide(magnitude);
  exact::multiply(part, kPart);
  accumulate(total, part, negative);
  magnitude_of(low, magnitude, negative);
  accumulate(total, exact::wide(magnitude), negative);
  return total;
}

__device__ inline Status to_value(Signed const& total, int scale, Number& out) {
  u128 magnitude = 0;
  if (!exact::narrow(total.magnitude, magnitude) || !exact::fits(magnitude)) {
    return Status::kOverflow;
  }
  out = exact::make(magnitude, scale, total.negative);
  return Status::kOk;
}

__device__ inline exact::Wide wide_of(U256 const& value) {
  exact::Wide out{};
  for (int i = 0; i < 4; ++i) out.w[i] = value.w[i];
  return out;
}

__device__ inline Status to_value(Signed const& total, int scale, WideNumber& out) {
  return exact::finished(wide_of(total.magnitude), scale, total.negative, out);
}

// The wide tier's running sum of side rows: a signed 1024-bit magnitude,
// ample for any partial sum of terms whose final sum has 154 digits.
struct WideTotal final {
  exact::Limbs<2 * exact::kWideLimbs> magnitude;
  bool negative;
};

template <typename Value>
struct TotalOf;
template <>
struct TotalOf<Number> {
  using type = Signed;
};
template <>
struct TotalOf<WideNumber> {
  using type = WideTotal;
};

// total += (low + high * 10^19) * 10^shift; false beyond the tier.
__device__ inline bool add_part(Signed& total, __int128_t low, __int128_t high, int shift) {
  auto part = combined(low, high);
  return exact::scale_up(part.magnitude, shift) &&
         accumulate(total, part.magnitude, part.negative);
}

__device__ inline bool add_part(WideTotal& total, __int128_t low, __int128_t high, int shift) {
  auto const part = combined(low, high);
  exact::Limbs<2 * exact::kWideLimbs> magnitude{};
  exact::limbs::resize(wide_of(part.magnitude), magnitude);
  if (!exact::limbs::scale_up(magnitude, shift)) return false;
  if (total.negative == part.negative) return exact::limbs::add(total.magnitude, magnitude);
  if (exact::limbs::compare(total.magnitude, magnitude) >= 0) {
    exact::limbs::subtract(total.magnitude, magnitude);
  } else {
    exact::limbs::subtract(magnitude, total.magnitude);
    total.magnitude = magnitude;
    total.negative = part.negative;
  }
  return true;
}

__device__ inline Status to_value(WideTotal const& total, int scale, WideNumber& out) {
  exact::Wide magnitude{};
  if (!exact::limbs::resize(total.magnitude, magnitude)) return Status::kOverflow;
  return exact::finished(magnitude, scale, total.negative, out);
}

__device__ inline Number count_value(std::int64_t count, Number) {
  return exact::make(static_cast<u128>(count), 0, false);
}

__device__ inline WideNumber count_value(std::int64_t count, WideNumber) {
  return exact::widen(exact::make(static_cast<u128>(count), 0, false));
}

__device__ inline void split(Number const& value, __int128_t& low, __int128_t& high) {
  auto const sign = value.negative ? -1 : 1;
  high = sign * static_cast<__int128_t>(value.magnitude / kPart);
  low = sign * static_cast<__int128_t>(value.magnitude % kPart);
}

__device__ inline __int128_t coefficient(Number const& value) {
  auto const magnitude = static_cast<__int128_t>(value.magnitude);
  return value.negative ? -magnitude : magnitude;
}

struct SplitCoefficients final {
  Operand value;
  __int128_t* low;
  __int128_t* high;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    low[row] = 0;
    high[row] = 0;
    if (!value.valid(row)) return;
    Number number{};
    auto const status = value.load(row, number);
    if (status != Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    split(number, low[row], high[row]);
  }
};

// Side rows: the display scale, and the parts (sum) or the coefficient.
struct SideRows final {
  Operand value;
  std::int32_t* scales;
  __int128_t* low;
  __int128_t* high;  // nullptr: the coefficient goes to `low`
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    scales[row] = 0;
    low[row] = 0;
    if (high != nullptr) high[row] = 0;
    if (!value.valid(row)) return;
    Number number{};
    auto const status = value.load(row, number);
    if (status != Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    scales[row] = number.scale;
    if (high != nullptr) {
      split(number, low[row], high[row]);
    } else {
      low[row] = coefficient(number);
    }
  }
};

// SUM over a Decimal wider than 18 digits: each group's low + high * 10^19
// at the Decimal's scale.
template <typename Value>
struct WideSums final {
  __int128_t const* low;
  __int128_t const* high;
  int scale;
  Value* values;
  std::int64_t* sizes;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    sizes[row] = 0;
    Value sum{};
    auto const status = to_value(combined(low[row], high[row]), scale, sum);
    if (status != Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    values[row] = sum;
    sizes[row] = exact::text_size(sum);
  }
};

// Writes the group's average text slot: values[row] and its printed size.
template <typename Value>
__device__ inline void average_into(Value const& sum, std::int64_t count, ::cudf::size_type row,
                                    Value* values, std::int64_t* sizes,
                                    unsigned long long* first) {
  Value average{};
  auto const status = exact::divide(sum, count_value(count, Value{}), average);
  if (status != Status::kOk) {
    exact::raise(first, row, status);
    return;
  }
  values[row] = average;
  sizes[row] = exact::text_size(average);
}

template <typename Value>
struct Averages final {
  __int128_t const* low;
  __int128_t const* high;  // may be nullptr
  std::int64_t const* counts;
  int scale;
  Value* values;
  std::int64_t* sizes;
  bool* valid;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    sizes[row] = 0;
    valid[row] = counts[row] > 0;
    if (!valid[row]) return;
    Value sum{};
    auto const status = to_value(combined(low[row], high != nullptr ? high[row] : 0), scale, sum);
    if (status != Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    average_into(sum, counts[row], row, values, sizes, first);
  }
};

// Side rows grouped by label: order[starts[g] .. starts[g + 1]) are group
// g's rows, in no particular order.
struct Grouped final {
  rmm::device_uvector<::cudf::size_type> starts;
  rmm::device_uvector<::cudf::size_type> order;
};

struct CountLabels final {
  std::int32_t const* labels;
  ::cudf::size_type groups;
  ::cudf::size_type* counts;
  unsigned long long* first;
  __device__ void operator()(::cudf::size_type row) const {
    auto const label = labels[row];
    if (label < 0 || label >= groups) {
      exact::raise(first, row, Status::kMalformed);
      return;
    }
    atomicAdd(counts + label, 1);
  }
};

// Rows reach their group's range in atomic order, so their order within a
// group is unspecified and varies from run to run. SideExtremes does not
// depend on it: equal values resolve to the larger scale. SideSums sums
// exactly while every partial sum stays within its accumulator: below 2^254
// at the 38-digit tier (Signed), which otherwise reruns the pass at the wide
// tier, and below 2^1024 at the wide tier (WideTotal, 16 64-bit limbs), which
// otherwise raises overflow; which partial sums occur depends on that order.
// A stable radix sort by label would fix the order, but costs more than this
// placement where labels arrive presorted or fall in many small groups.
struct PlaceLabels final {
  std::int32_t const* labels;
  ::cudf::size_type* cursors;
  ::cudf::size_type* order;
  __device__ void operator()(::cudf::size_type row) const {
    order[atomicAdd(cursors + labels[row], 1)] = row;
  }
};

Grouped grouped(::cudf::column_view labels, ::cudf::size_type groups, ::cuda::stream_ref stream,
                rmm::device_async_resource_ref mr) {
  if (labels.type().id() != ::cudf::type_id::INT32 || labels.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact aggregate side labels");
  }
  auto const rows = labels.size();
  Grouped out{rmm::device_uvector<::cudf::size_type>(static_cast<std::size_t>(groups) + 1, stream,
                                                   mr),
              rmm::device_uvector<::cudf::size_type>(static_cast<std::size_t>(rows), stream, mr)};
  require_cuda(cudaMemsetAsync(out.starts.data(), 0,
                                      out.starts.size() * sizeof(::cudf::size_type), stream.get()),
                      "clear exact aggregate side counts");
  rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
  auto const* label_data = labels.data<std::int32_t>();
  if (rows != 0) {
    require_cuda(
        cub::DeviceFor::Bulk(rows, CountLabels{label_data, groups, out.starts.data(), first.data()},
                             stream.get()),
        "count exact aggregate side rows");
  }
  if (first.value(stream) != exact::kNoError) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact aggregate side label range");
  }
  std::size_t bytes{};
  require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, bytes, out.starts.data(),
                                                    out.starts.data(), groups + 1, stream.get()),
                      "size exact aggregate side offsets");
  {
    rmm::device_buffer temporary{bytes, stream, mr};
    require_cuda(cub::DeviceScan::ExclusiveSum(temporary.data(), bytes, out.starts.data(),
                                                      out.starts.data(), groups + 1,
                                                      stream.get()),
                        "exact aggregate side offsets");
  }
  if (rows != 0) {
    rmm::device_uvector<::cudf::size_type> cursors(out.starts.size(), stream, mr);
    require_cuda(cudaMemcpyAsync(cursors.data(), out.starts.data(),
                                        cursors.size() * sizeof(::cudf::size_type),
                                        cudaMemcpyDeviceToDevice, stream.get()),
                        "exact aggregate side cursors");
    require_cuda(
        cub::DeviceFor::Bulk(rows, PlaceLabels{label_data, cursors.data(), out.order.data()},
                             stream.get()),
        "place exact aggregate side rows");
  }
  return out;
}

// A group's side rows hold (bin, low, high) for the value
// (low + high * 10^19) * 10^-bin; bin is a value's display scale, or that
// scale less 38 per block for a wide value's further blocks
// (numeric_sum_rows), so the group's display scale is its largest bin.
template <typename Value>
struct SideSums final {
  ::cudf::size_type const* starts;
  ::cudf::size_type const* order;
  std::int32_t const* scales;
  __int128_t const* low;
  __int128_t const* high;
  std::int64_t const* counts;
  bool average;
  Value* values;
  std::int64_t* sizes;
  bool* valid;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type group) const {
    sizes[group] = 0;
    valid[group] = counts[group] > 0 && starts[group + 1] > starts[group];
    if (!valid[group]) return;
    // numeric_add keeps the larger display scale.
    int scale = 0;
    for (auto i = starts[group]; i < starts[group + 1]; ++i) {
      if (scales[order[i]] > scale) scale = scales[order[i]];
    }
    typename TotalOf<Value>::type total{};
    for (auto i = starts[group]; i < starts[group + 1]; ++i) {
      auto const row = order[i];
      if (!add_part(total, low[row], high[row], scale - scales[row])) {
        exact::raise(first, group, Status::kOverflow);
        return;
      }
    }
    Value sum{};
    auto const status = to_value(total, scale, sum);
    if (status != Status::kOk) {
      exact::raise(first, group, status);
      return;
    }
    if (average) {
      average_into(sum, counts[group], group, values, sizes, first);
      return;
    }
    values[group] = sum;
    sizes[group] = exact::text_size(sum);
  }
};

struct SideExtremes final {
  ::cudf::size_type const* starts;
  ::cudf::size_type const* order;
  std::int32_t const* scales;
  __int128_t const* coefficients;
  bool maximum;
  Number* values;
  std::int64_t* sizes;
  bool* valid;

  __device__ void operator()(::cudf::size_type group) const {
    sizes[group] = 0;
    valid[group] = starts[group + 1] > starts[group];
    if (!valid[group]) return;
    Number best{};
    for (auto i = starts[group]; i < starts[group + 1]; ++i) {
      auto const row = order[i];
      u128 magnitude = 0;
      bool negative = false;
      magnitude_of(coefficients[row], magnitude, negative);
      auto const value = exact::make(magnitude, scales[row], negative);
      if (i == starts[group]) {
        best = value;
        continue;
      }
      auto order_of = exact::compare(value, best);
      if (maximum) order_of = -order_of;
      if (order_of < 0 || (order_of == 0 && value.scale > best.scale)) best = value;
    }
    values[group] = best;
    sizes[group] = exact::text_size(best);
  }
};

void require_type(::cudf::column_view column, ::cudf::type_id id, char const* subject) {
  if (column.type().id() != id) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
}

ColumnPtr int128_column(::cudf::data_type type, ::cudf::size_type rows, ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr) {
  return ::cudf::make_fixed_point_column(type, rows, ::cudf::mask_state::UNALLOCATED, stream, mr);
}

__int128_t* int128_data(ColumnPtr& column) {
  return column->mutable_view().data<__int128_t>();
}

// The NUMERIC text of `values` where `valid`, NULL elsewhere.
template <typename Value>
ColumnPtr masked_text(rmm::device_uvector<Value> const& values,
                      rmm::device_uvector<std::int64_t> sizes,
                      rmm::device_uvector<bool> const& valid, ::cudf::size_type rows,
                      ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto text = exact::numeric_text(values.data(), std::move(sizes), rows, stream, mr);
  if (rows == 0) return text;
  ::cudf::column_view const flags{::cudf::data_type{::cudf::type_id::BOOL8}, rows, valid.data(),
                                nullptr, 0};
  auto [mask, nulls] = ::cudf::bools_to_mask(flags, stream, mr);
  if (nulls != 0) text->set_null_mask(std::move(*mask), nulls);
  return text;
}

// Per-group text from `launch(values, sizes, valid, first)` (Value* values),
// NULL where !valid, at the tier it needs.
template <typename Launch>
ColumnPtr group_text(::cudf::size_type groups, Launch const& launch, ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr) {
  return exact::tiered([&](auto tier) -> ColumnPtr {
    using Value = decltype(tier);
    rmm::device_uvector<Value> values(static_cast<std::size_t>(groups), stream, mr);
    rmm::device_uvector<std::int64_t> sizes(static_cast<std::size_t>(groups) + 1, stream, mr);
    rmm::device_uvector<bool> valid(static_cast<std::size_t>(groups), stream, mr);
    rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
    if (groups != 0) launch(values.data(), sizes.data(), valid.data(), first.data());
    if (!exact::settle<Value>(first, stream)) return nullptr;
    return masked_text(values, std::move(sizes), valid, groups, stream, mr);
  });
}

// A wide value's 38-digit blocks, the side-row planes of numeric_sum_rows.
inline constexpr int kPlanes = (exact::kWideDigits + exact::kMaxDigits - 1) / exact::kMaxDigits;

// Wide planes, pass 1: the largest block count of any value.
struct WideBlocks final {
  Operand value;
  unsigned* planes;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    if (!value.valid(row)) return;
    WideNumber number{};
    auto const status = exact::load(value, row, number);
    if (status != Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    char digits[exact::kWideDigits + 1];
    auto const length = exact::decimal_digits(number.magnitude, digits);
    atomicMax(planes, static_cast<unsigned>((length + exact::kMaxDigits - 1) / exact::kMaxDigits));
  }
};

// Pass 2: block k of value r (c = sum of block_k * 10^(38k)) is plane k's
// row r, at bin scale - 38k with the block's 19-digit parts; a block above
// the value's leading one is no row (`present` false).
struct WidePlanes final {
  Operand value;
  int planes;
  std::int32_t* bins[kPlanes];
  bool* present[kPlanes];
  __int128_t* low[kPlanes];
  __int128_t* high[kPlanes];

  __device__ void operator()(::cudf::size_type row) const {
    for (int k = 0; k < planes; ++k) {
      bins[k][row] = 0;
      present[k][row] = false;
      low[k][row] = 0;
      high[k][row] = 0;
    }
    WideNumber number{};
    if (!value.valid(row) || exact::load(value, row, number) != Status::kOk) return;
    exact::u64 chunks[2 * kPlanes] = {};
    auto magnitude = number.magnitude;
    int count = 0;
    do {
      chunks[count++] = exact::limbs::divide(magnitude, exact::kChunk);
    } while (!exact::limbs::zero(magnitude));
    auto const sign = number.negative ? -1 : 1;
    for (int k = 0; k < planes && (k == 0 || 2 * k < count); ++k) {
      present[k][row] = true;
      bins[k][row] = number.scale - exact::kMaxDigits * k;
      low[k][row] = sign * static_cast<__int128_t>(chunks[2 * k]);
      high[k][row] = sign * static_cast<__int128_t>(chunks[2 * k + 1]);
    }
  }
};

}

std::pair<ColumnPtr, ColumnPtr> split_coefficients(::cudf::column_view decimal,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr) {
  auto const rows = decimal.size();
  ::cudf::data_type const type{::cudf::type_id::DECIMAL128, decimal.type().scale()};
  auto low = int128_column(type, rows, stream, mr);
  auto high = int128_column(type, rows, stream, mr);
  if (rows == 0) return {std::move(low), std::move(high)};
  rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
  require_cuda(
      cub::DeviceFor::Bulk(rows,
                           SplitCoefficients{exact::operand(decimal, stream), int128_data(low),
                                             int128_data(high), first.data()},
                           stream.get()),
      "split Decimal coefficients");
  exact::raise_first(first, stream);
  return {std::move(low), std::move(high)};
}

namespace {

std::unique_ptr<::cudf::table> side_rows(::cudf::column_view text, bool parts,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr) {
  require_type(text, ::cudf::type_id::STRING, "NUMERIC aggregate argument");
  auto const rows = text.size();
  auto scales = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  ::cudf::data_type const coefficient{::cudf::type_id::DECIMAL128, 0};
  std::vector<ColumnPtr> columns;
  auto low = int128_column(coefficient, rows, stream, mr);
  auto high = parts ? int128_column(coefficient, rows, stream, mr) : nullptr;
  if (rows != 0) {
    rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
    require_cuda(
        cub::DeviceFor::Bulk(rows,
                             SideRows{exact::operand(text, stream),
                                      scales->mutable_view().data<std::int32_t>(),
                                      int128_data(low), parts ? int128_data(high) : nullptr,
                                      first.data()},
                             stream.get()),
        "NUMERIC aggregate side rows");
    if (!exact::settle<Number>(first, stream)) return nullptr;
  }
  if (text.nullable() && text.null_count() != 0) {
    scales->set_null_mask(::cudf::copy_bitmask(text, stream, mr), text.null_count());
  }
  columns.push_back(std::move(scales));
  columns.push_back(std::move(low));
  if (parts) columns.push_back(std::move(high));
  return std::make_unique<::cudf::table>(std::move(columns));
}

// numeric_sum_rows when a value needs the wide tier.
std::unique_ptr<::cudf::table> wide_sum_planes(::cudf::column_view text, ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr) {
  auto const rows = text.size();
  auto const value = exact::operand(text, stream);
  // Static: RMM may read a device_scalar's initial value when the stream
  // reaches its copy, after this frame is gone.
  static constexpr unsigned kOneBlock = 1;
  rmm::device_scalar<unsigned> blocks{kOneBlock, stream, mr};
  rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
  require_cuda(
      cub::DeviceFor::Bulk(rows, WideBlocks{value, blocks.data(), first.data()}, stream.get()),
      "NUMERIC aggregate side blocks");
  exact::raise_first(first, stream);
  auto const planes = static_cast<int>(blocks.value(stream));
  if (planes < 1 || planes > kPlanes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "NUMERIC aggregate side planes");
  }
  ::cudf::data_type const coefficient{::cudf::type_id::DECIMAL128, 0};
  std::vector<ColumnPtr> bins, lows, highs;
  std::vector<rmm::device_uvector<bool>> present;
  WidePlanes kernel{value, planes, {}, {}, {}, {}};
  for (int k = 0; k < planes; ++k) {
    bins.push_back(::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                                 ::cudf::mask_state::UNALLOCATED, stream, mr));
    lows.push_back(int128_column(coefficient, rows, stream, mr));
    highs.push_back(int128_column(coefficient, rows, stream, mr));
    present.emplace_back(static_cast<std::size_t>(rows), stream, mr);
    kernel.bins[k] = bins.back()->mutable_view().data<std::int32_t>();
    kernel.present[k] = present.back().data();
    kernel.low[k] = int128_data(lows.back());
    kernel.high[k] = int128_data(highs.back());
  }
  require_cuda(cub::DeviceFor::Bulk(rows, kernel, stream.get()),
                      "NUMERIC aggregate side planes");
  std::vector<std::unique_ptr<::cudf::table>> tables;
  std::vector<::cudf::table_view> views;
  for (int k = 0; k < planes; ++k) {
    ::cudf::column_view const flags{::cudf::data_type{::cudf::type_id::BOOL8}, rows,
                                  present[k].data(), nullptr, 0};
    auto [mask, nulls] = ::cudf::bools_to_mask(flags, stream, mr);
    if (nulls != 0) bins[k]->set_null_mask(std::move(*mask), nulls);
    std::vector<ColumnPtr> columns;
    columns.push_back(std::move(bins[k]));
    columns.push_back(std::move(lows[k]));
    columns.push_back(std::move(highs[k]));
    tables.push_back(std::make_unique<::cudf::table>(std::move(columns)));
    views.push_back(tables.back()->view());
  }
  if (planes == 1) return std::move(tables.front());
  return ::cudf::concatenate(views, stream, mr);
}

}

std::unique_ptr<::cudf::table> numeric_sum_rows(::cudf::column_view text, ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr) {
  if (auto rows = side_rows(text, true, stream, mr)) return rows;
  return wide_sum_planes(text, stream, mr);
}

std::unique_ptr<::cudf::table> numeric_extreme_rows(::cudf::column_view text,
                                                  ::cuda::stream_ref stream,
                                                  rmm::device_async_resource_ref mr) {
  if (auto rows = side_rows(text, false, stream, mr)) return rows;
  // A coefficient beyond 38 digits has no DECIMAL128 MIN/MAX state.
  throw StatusError(CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED, "numeric MIN/MAX argument needs more than 38 digits");
}

ColumnPtr wide_sums(::cudf::column_view low, ::cudf::column_view high, ::cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr) {
  require_type(low, ::cudf::type_id::DECIMAL128, "wide Decimal SUM state");
  require_type(high, ::cudf::type_id::DECIMAL128, "wide Decimal SUM state");
  auto const rows = low.size();
  auto const scale = -low.type().scale();
  return exact::tiered([&](auto tier) -> ColumnPtr {
    using Value = decltype(tier);
    rmm::device_uvector<Value> values(static_cast<std::size_t>(rows), stream, mr);
    rmm::device_uvector<std::int64_t> sizes(static_cast<std::size_t>(rows) + 1, stream, mr);
    rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
    if (rows != 0) {
      require_cuda(
          cub::DeviceFor::Bulk(rows,
                               WideSums<Value>{low.data<__int128_t>(), high.data<__int128_t>(),
                                               scale, values.data(), sizes.data(),
                                               first.data()},
                               stream.get()),
          "wide Decimal SUM");
    }
    if (!exact::settle<Value>(first, stream)) return nullptr;
    return exact::numeric_text(values.data(), std::move(sizes), rows, stream, mr);
  });
}

ColumnPtr exact_averages(::cudf::column_view low, ::cudf::column_view high, ::cudf::column_view counts,
                         ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  require_type(low, ::cudf::type_id::DECIMAL128, "AVG sum state");
  require_type(counts, ::cudf::type_id::INT64, "AVG count state");
  auto const rows = low.size();
  auto const has_high = high.type().id() != ::cudf::type_id::EMPTY;
  if (has_high) require_type(high, ::cudf::type_id::DECIMAL128, "AVG sum state");
  auto const* high_data = has_high ? high.data<__int128_t>() : nullptr;
  return group_text(
      rows,
      [&](auto* values, std::int64_t* sizes, bool* valid, unsigned long long* first) {
        using Value = std::remove_pointer_t<decltype(values)>;
        require_cuda(
            cub::DeviceFor::Bulk(rows,
                                 Averages<Value>{low.data<__int128_t>(), high_data,
                                                 counts.data<std::int64_t>(),
                                                 -low.type().scale(), values, sizes, valid,
                                                 first},
                                 stream.get()),
            "exact AVG");
      },
      stream, mr);
}

ColumnPtr numeric_side_sums(::cudf::column_view labels, ::cudf::table_view rows,
                            ::cudf::column_view counts, bool average, ::cuda::stream_ref stream,
                            rmm::device_async_resource_ref mr) {
  require_type(counts, ::cudf::type_id::INT64, "NUMERIC SUM count state");
  if (rows.num_columns() != 3 || rows.num_rows() != labels.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "NUMERIC SUM side rows");
  }
  auto const groups = counts.size();
  auto const sorted = grouped(labels, groups, stream, mr);
  return group_text(
      groups,
      [&](auto* values, std::int64_t* sizes, bool* valid, unsigned long long* first) {
        using Value = std::remove_pointer_t<decltype(values)>;
        require_cuda(
            cub::DeviceFor::Bulk(groups,
                                 SideSums<Value>{sorted.starts.data(), sorted.order.data(),
                                                 rows.column(0).data<std::int32_t>(),
                                                 rows.column(1).data<__int128_t>(),
                                                 rows.column(2).data<__int128_t>(),
                                                 counts.data<std::int64_t>(), average, values,
                                                 sizes, valid, first},
                                 stream.get()),
            "NUMERIC SUM");
      },
      stream, mr);
}

ColumnPtr numeric_side_extremes(::cudf::column_view labels, ::cudf::table_view rows,
                                ::cudf::size_type groups, bool maximum, ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr) {
  if (rows.num_columns() != 2 || rows.num_rows() != labels.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "NUMERIC MIN/MAX side rows");
  }
  auto const sorted = grouped(labels, groups, stream, mr);
  rmm::device_uvector<Number> values(static_cast<std::size_t>(groups), stream, mr);
  rmm::device_uvector<std::int64_t> sizes(static_cast<std::size_t>(groups) + 1, stream, mr);
  rmm::device_uvector<bool> valid(static_cast<std::size_t>(groups), stream, mr);
  if (groups != 0) {
    require_cuda(
        cub::DeviceFor::Bulk(groups,
                             SideExtremes{sorted.starts.data(), sorted.order.data(),
                                          rows.column(0).data<std::int32_t>(),
                                          rows.column(1).data<__int128_t>(), maximum,
                                          values.data(), sizes.data(), valid.data()},
                             stream.get()),
        "NUMERIC MIN/MAX");
  }
  return masked_text(values, std::move(sizes), valid, groups, stream, mr);
}

}
