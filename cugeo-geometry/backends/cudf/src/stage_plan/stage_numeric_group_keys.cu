// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// NUMERIC grouping keys (declared in stage_exact_sums.hpp): each value's
// canonical text (trailing fraction zeros dropped, so equal values group
// together) and display scale, and a group's key printed at its display
// scale, at 38 digits or, when a value needs more, at 154.

#include "cuda_failure.hpp"
#include "stage_plan/stage_exact_sums.hpp"

#include "stage_plan/stage_exact_columns.cuh"

#include <cub/device/device_for.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <rmm/device_uvector.hpp>

#include <cstdint>

#ifdef CUB_DETAIL_DEBUG_ENABLE_SYNC
#error "CUB_DETAIL_DEBUG_ENABLE_SYNC changes asynchronous query execution semantics"
#endif

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using exact::Number;
using exact::Operand;
using exact::Status;
using exact::WideNumber;
using ColumnPtr = std::unique_ptr<::cudf::column>;

// `value` with its trailing fraction zeros dropped.
__device__ inline void trim(Number& value) {
  while (value.scale > 0 && value.magnitude % 10 == 0) {
    value.magnitude /= 10;
    --value.scale;
  }
}

__device__ inline void trim(WideNumber& value) {
  while (value.scale > 0) {
    auto reduced = value.magnitude;
    if (exact::limbs::divide(reduced, 10) != 0) break;
    value.magnitude = reduced;
    --value.scale;
  }
}

// `value` at `scale` (>= value.scale); kOverflow beyond the tier.
__device__ inline Status rescaled(Number& value, int scale) {
  exact::U256 wide{};
  exact::u128 magnitude = 0;
  if (scale < value.scale || !exact::aligned(value, scale, wide) ||
      !exact::narrow(wide, magnitude) || !exact::fits(magnitude)) {
    return Status::kOverflow;
  }
  value = exact::make(magnitude, scale, value.negative);
  return Status::kOk;
}

__device__ inline Status rescaled(WideNumber& value, int scale) {
  exact::Wide magnitude{};
  if (scale < value.scale || !exact::aligned(value, scale, magnitude) ||
      !exact::fits(magnitude)) {
    return Status::kOverflow;
  }
  value = exact::make(magnitude, scale, value.negative);
  return Status::kOk;
}

template <typename Value>
struct GroupKeys final {
  Operand value;
  Value* values;
  std::int64_t* sizes;
  std::int32_t* scales;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    sizes[row] = 0;
    scales[row] = 0;
    if (!value.valid(row)) return;
    Value number{};
    auto const status = exact::load(value, row, number);
    if (status != Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    scales[row] = number.scale;
    trim(number);
    values[row] = number;
    sizes[row] = exact::text_size(number);
  }
};

template <typename Value>
struct KeyDisplay final {
  Operand key;
  std::int32_t const* scales;
  Value* values;
  std::int64_t* sizes;
  unsigned long long* first;

  __device__ void operator()(::cudf::size_type row) const {
    sizes[row] = 0;
    if (!key.valid(row)) return;
    Value number{};
    auto status = exact::load(key, row, number);
    if (status == Status::kOk) status = rescaled(number, scales[row]);
    if (status != Status::kOk) {
      exact::raise(first, row, status);
      return;
    }
    values[row] = number;
    sizes[row] = exact::text_size(number);
  }
};

void require_type(::cudf::column_view column, ::cudf::type_id id, char const* subject) {
  if (column.type().id() != id) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
}

// The text of the rows a per-row kernel `launch(values, sizes, first)` fills
// (Value* values), masked like `like`, at the tier it needs.
template <typename Launch>
ColumnPtr text_like(::cudf::column_view like, Launch const& launch, ::cuda::stream_ref stream,
                    rmm::device_async_resource_ref mr) {
  auto const rows = like.size();
  auto text = exact::tiered([&](auto tier) -> ColumnPtr {
    using Value = decltype(tier);
    rmm::device_uvector<Value> values(static_cast<std::size_t>(rows), stream, mr);
    rmm::device_uvector<std::int64_t> sizes(static_cast<std::size_t>(rows) + 1, stream, mr);
    rmm::device_scalar<unsigned long long> first{exact::kNoError, stream, mr};
    if (rows != 0) launch(values.data(), sizes.data(), first.data());
    if (!exact::settle<Value>(first, stream)) return nullptr;
    return exact::numeric_text(values.data(), std::move(sizes), rows, stream, mr);
  });
  if (like.nullable() && like.null_count() != 0) {
    text->set_null_mask(::cudf::copy_bitmask(like, stream, mr), like.null_count());
  }
  return text;
}

}

std::pair<ColumnPtr, ColumnPtr> numeric_group_keys(::cudf::column_view text,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr) {
  require_type(text, ::cudf::type_id::STRING, "NUMERIC grouping key");
  auto scales = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, text.size(),
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  auto* scale_data = scales->mutable_view().data<std::int32_t>();
  auto const value = exact::operand(text, stream);
  auto keys = text_like(
      text,
      [&](auto* values, std::int64_t* sizes, unsigned long long* first) {
        using Value = std::remove_pointer_t<decltype(values)>;
        require_cuda(
            cub::DeviceFor::Bulk(text.size(),
                                 GroupKeys<Value>{value, values, sizes, scale_data, first},
                                 stream.get()),
            "NUMERIC grouping keys");
      },
      stream, mr);
  if (text.nullable() && text.null_count() != 0) {
    scales->set_null_mask(::cudf::copy_bitmask(text, stream, mr), text.null_count());
  }
  return {std::move(keys), std::move(scales)};
}

ColumnPtr numeric_key_display(::cudf::column_view keys, ::cudf::column_view scales,
                              ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  require_type(keys, ::cudf::type_id::STRING, "NUMERIC grouping key");
  require_type(scales, ::cudf::type_id::INT32, "NUMERIC grouping key scale");
  if (keys.size() != scales.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "NUMERIC grouping key rows");
  }
  auto const key = exact::operand(keys, stream);
  auto const* scale_data = scales.data<std::int32_t>();
  return text_like(
      keys,
      [&](auto* values, std::int64_t* sizes, unsigned long long* first) {
        using Value = std::remove_pointer_t<decltype(values)>;
        require_cuda(
            cub::DeviceFor::Bulk(keys.size(),
                                 KeyDisplay<Value>{key, scale_data, values, sizes, first},
                                 stream.get()),
            "NUMERIC grouping key display");
      },
      stream, mr);
}

}
