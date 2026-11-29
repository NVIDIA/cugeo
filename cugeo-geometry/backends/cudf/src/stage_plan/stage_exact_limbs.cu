// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// INT64 limbs of exact sums (declared in stage_exact_sums.hpp). Kept apart
// from stage_exact_sums.cu: every grouped exact SUM launches these kernels, and
// a separate translation unit is a small CUDA module that loads without the
// wide-number kernels.

#include "cuda_failure.hpp"
#include "stage_plan/stage_exact_sums.hpp"

#include <cub/device/device_for.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/bit.hpp>

#include <cstdint>
#include <type_traits>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "CUB_DETAIL_DEBUG_ENABLE_SYNC changes asynchronous query execution semantics"
#endif

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using ColumnPtr = std::unique_ptr<::cudf::column>;

// Limb i of a column, 0 where it is NULL.
struct Limb final {
  std::int64_t const* data;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  __device__ std::int64_t operator()(::cudf::size_type i) const {
    return mask == nullptr || ::cudf::bit_is_set(mask, offset + i) ? data[i] : 0;
  }
};

// Row i's limbs: v = high * 2^32 + low with high = v >> 32 (arithmetic) and
// low = v mod 2^32; 0 and 0 where v is NULL.
template <typename T>
struct SplitLimbs final {
  T const* values;
  ::cudf::bitmask_type const* mask;
  ::cudf::size_type offset;
  std::int64_t* high;
  std::int64_t* low;
  __device__ void operator()(::cudf::size_type i) const {
    auto const valid = mask == nullptr || ::cudf::bit_is_set(mask, offset + i);
    auto const v = valid ? values[i] : T{0};
    high[i] = static_cast<std::int64_t>(v >> 32);
    low[i] = static_cast<std::int64_t>(v & T{0xffffffff});
  }
};

// Group i's high * 2^32 + low (low alone without `with_high`), NULL limb
// sums read as 0.
struct LimbTotal final {
  Limb high;
  bool with_high;
  Limb low;
  __int128_t* out;
  __device__ void operator()(::cudf::size_type i) const {
    auto const h = with_high ? static_cast<__int128_t>(high(i)) : __int128_t{0};
    out[i] = h * (__int128_t{1} << 32) + low(i);
  }
};

}

std::pair<ColumnPtr, ColumnPtr> sum_limbs(::cudf::column_view values, ::cuda::stream_ref stream,
                                          rmm::device_async_resource_ref mr) {
  auto const rows = values.size();
  auto const limb = [&] {
    return ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT64}, rows,
                                         ::cudf::mask_state::UNALLOCATED, stream, mr);
  };
  auto high = limb();
  auto low = limb();
  if (rows == 0) return {std::move(high), std::move(low)};
  auto* const h = high->mutable_view().data<std::int64_t>();
  auto* const l = low->mutable_view().data<std::int64_t>();
  auto const split = [&](auto const* data) {
    using T = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
    require_cuda(
        cub::DeviceFor::Bulk(rows, SplitLimbs<T>{data, values.null_mask(), values.offset(), h, l},
                             stream.get()),
        "exact SUM limbs");
  };
  switch (values.type().id()) {
    case ::cudf::type_id::INT64:
    case ::cudf::type_id::DECIMAL64:
    case ::cudf::type_id::DURATION_MICROSECONDS:
    case ::cudf::type_id::DURATION_MILLISECONDS:
      split(values.data<std::int64_t>());
      break;
    case ::cudf::type_id::DECIMAL128:
      split(values.data<__int128_t>());
      break;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "exact SUM limb type");
  }
  return {std::move(high), std::move(low)};
}

ColumnPtr limb_total(::cudf::column_view high, ::cudf::column_view low, std::int32_t scale,
                     ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  auto const groups = low.size();
  auto out = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::DECIMAL128, scale},
                                           groups, ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (groups == 0) return out;
  auto const of = [](::cudf::column_view limb) {
    return Limb{limb.data<std::int64_t>(), limb.null_mask(), limb.offset()};
  };
  auto const with_high = high.size() != 0;
  require_cuda(cub::DeviceFor::Bulk(groups,
                                    LimbTotal{of(high), with_high, of(low),
                                              out->mutable_view().data<__int128_t>()},
                                    stream.get()),
               "exact SUM from limbs");
  return out;
}

}
