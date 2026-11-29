// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


#include "stage_plan/stage_window_blocks.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cub/device/device_for.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>
#include <rmm/device_uvector.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage::window {
namespace {

using Index = ::cudf::size_type;

constexpr int kMaxLevels = 33;

template <typename Op>
void bulk(std::int64_t count, Op op, ::cuda::stream_ref stream, char const* subject) {
  if (count == 0) return;
  require_cuda(cub::DeviceFor::Bulk(count, op, stream.get()), subject);
}

// Where each level starts in the stored tree, and its block count.
struct Levels final {
  std::int64_t first[kMaxLevels + 1]{};
  std::int64_t size[kMaxLevels]{};
  int count{};
  std::int64_t total{};
};

Levels levels_of(Index rows) {
  Levels levels;
  std::int64_t size = rows;
  for (;;) {
    if (levels.count == kMaxLevels) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window block levels");
    levels.first[levels.count] = levels.total;
    levels.size[levels.count] = size;
    levels.total += size;
    ++levels.count;
    if (size <= 1) break;
    size = (size + 1) / 2;
  }
  levels.first[levels.count] = levels.total;
  return levels;
}

// Combining two blocks: Sum adds, Extreme keeps the row of the larger
// (smaller) key, the later row among equal keys.
struct Sum final {
  using Node = double;
  __device__ Node identity() const { return 0.0; }
  __device__ Node operator()(Node a, Node b) const { return a + b; }
};

struct Extreme final {
  using Node = Index;
  std::int64_t const* keys;
  bool maximum;
  __device__ Node identity() const { return -1; }
  __device__ Node operator()(Node a, Node b) const {
    if (a < 0) return b;
    if (b < 0) return a;
    auto const ka = keys[a];
    auto const kb = keys[b];
    if (ka == kb) return a > b ? a : b;
    return (ka > kb) == maximum ? a : b;
  }
};

template <typename Combine>
struct BuildLevel final {
  Combine combine;
  typename Combine::Node const* below;
  std::int64_t below_size;
  typename Combine::Node* level;
  __device__ void operator()(std::int64_t block) const {
    auto const left = 2 * block;
    level[block] = left + 1 < below_size ? combine(below[left], below[left + 1]) : below[left];
  }
};

template <typename Combine>
struct Query final {
  Combine combine;
  typename Combine::Node const* tree;
  Levels levels;
  Index const* start;
  Index const* end;
  typename Combine::Node* out;
  __device__ void operator()(std::int64_t row) const {
    std::int64_t a = start[row];
    std::int64_t b = end[row];
    auto low = combine.identity();
    auto high = combine.identity();
    for (int level = 0; a < b; ++level) {
      auto const* blocks = tree + levels.first[level];
      if (a & 1) low = combine(low, blocks[a++]);
      if (b & 1) high = combine(blocks[--b], high);
      a >>= 1;
      b >>= 1;
    }
    out[row] = combine(low, high);
  }
};

// Builds the tree whose level 0 is `tree[0, rows)` (already filled).
template <typename Combine>
void build(Combine combine, typename Combine::Node* tree, Levels const& levels,
           ::cuda::stream_ref stream) {
  for (int level = 1; level < levels.count; ++level) {
    bulk(levels.size[level],
         BuildLevel<Combine>{combine, tree + levels.first[level - 1], levels.size[level - 1],
                             tree + levels.first[level]},
         stream, "window block level");
  }
}

void check_frames(::cudf::column_view values, ::cudf::column_view start, ::cudf::column_view end) {
  if (start.size() != values.size() || end.size() != values.size() ||
      start.type().id() != ::cudf::type_id::INT32 || end.type().id() != ::cudf::type_id::INT32) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window block frames");
  }
}

// Level 0 of the MIN/MAX tree: each row, -1 where the value is NULL.
struct Rows final {
  ::cudf::bitmask_type const* valid;
  Index offset;
  Index* tree;
  __device__ void operator()(std::int64_t row) const {
    auto const at = static_cast<Index>(row);
    tree[row] = valid == nullptr || ::cudf::bit_is_set(valid, at + offset) ? at : -1;
  }
};

template <typename T>
struct Widen final {
  T const* values;
  std::int64_t* keys;
  __device__ void operator()(std::int64_t row) const {
    keys[row] = static_cast<std::int64_t>(values[row]);
  }
};

template <typename T>
void widen(::cudf::column_view values, std::int64_t* keys, ::cuda::stream_ref stream) {
  bulk(values.size(), Widen<T>{values.data<T>(), keys}, stream, "window block keys");
}

// Keys that order `values` as MIN/MAX compare them (NULL rows arbitrary).
rmm::device_uvector<std::int64_t> order_keys(::cudf::column_view values, ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr) {
  rmm::device_uvector<std::int64_t> keys(static_cast<std::size_t>(values.size()), stream, mr);
  switch (values.type().id()) {
    case ::cudf::type_id::INT8:
    case ::cudf::type_id::BOOL8: widen<std::int8_t>(values, keys.data(), stream); break;
    case ::cudf::type_id::INT16: widen<std::int16_t>(values, keys.data(), stream); break;
    case ::cudf::type_id::INT32:
    case ::cudf::type_id::DECIMAL32:
    case ::cudf::type_id::TIMESTAMP_DAYS: widen<std::int32_t>(values, keys.data(), stream); break;
    case ::cudf::type_id::INT64:
    case ::cudf::type_id::DECIMAL64:
    case ::cudf::type_id::TIMESTAMP_SECONDS:
    case ::cudf::type_id::TIMESTAMP_MILLISECONDS:
    case ::cudf::type_id::TIMESTAMP_MICROSECONDS:
    case ::cudf::type_id::TIMESTAMP_NANOSECONDS:
    case ::cudf::type_id::DURATION_SECONDS:
    case ::cudf::type_id::DURATION_MILLISECONDS:
    case ::cudf::type_id::DURATION_MICROSECONDS:
    case ::cudf::type_id::DURATION_NANOSECONDS:
      widen<std::int64_t>(values, keys.data(), stream);
      break;
    case ::cudf::type_id::FLOAT32:
    case ::cudf::type_id::FLOAT64:
      // Float order needs the SORT total order (float64_keys), not a cast.
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window block float keys");
    default: {
      // Text, wide Decimal, ...: equal values share a dense rank.
      auto const ranks =
          ::cudf::rank(values, ::cudf::rank_method::DENSE, ::cudf::order::ASCENDING,
                     ::cudf::null_policy::INCLUDE, ::cudf::null_order::AFTER, false, stream, mr);
      auto const wide =
          ::cudf::cast(ranks->view(), ::cudf::data_type{::cudf::type_id::INT64}, stream, mr);
      require_cuda(cudaMemcpyAsync(keys.data(), wide->view().data<std::int64_t>(),
                                   keys.size() * sizeof(std::int64_t), cudaMemcpyDeviceToDevice,
                                   stream.get()),
                   "window block ranks");
      break;
    }
  }
  return keys;
}

}

std::unique_ptr<::cudf::column> block_sums(::cudf::column_view values, ::cudf::column_view start,
                                         ::cudf::column_view end, ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr) {
  check_frames(values, start, end);
  if (values.type().id() != ::cudf::type_id::FLOAT64 || values.has_nulls()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "window block sums");
  }
  auto const rows = values.size();
  auto result = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::FLOAT64}, rows,
                                              ::cudf::mask_state::UNALLOCATED, stream, mr);
  if (rows == 0) return result;
  auto const levels = levels_of(rows);
  rmm::device_uvector<double> tree(static_cast<std::size_t>(levels.total), stream, mr);
  require_cuda(cudaMemcpyAsync(tree.data(), values.data<double>(), rows * sizeof(double),
                               cudaMemcpyDeviceToDevice, stream.get()),
               "window block sums");
  build(Sum{}, tree.data(), levels, stream);
  bulk(rows,
       Query<Sum>{Sum{}, tree.data(), levels, start.data<Index>(), end.data<Index>(),
                  result->mutable_view().data<double>()},
       stream, "window block sums");
  return result;
}

std::unique_ptr<::cudf::column> block_extremes(::cudf::column_view values, bool maximum,
                                             ::cudf::column_view start, ::cudf::column_view end,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr) {
  check_frames(values, start, end);
  auto const rows = values.size();
  if (rows == 0) return ::cudf::empty_like(values);
  auto const keys = order_keys(values, stream, mr);
  auto const levels = levels_of(rows);
  rmm::device_uvector<Index> tree(static_cast<std::size_t>(levels.total), stream, mr);
  bulk(rows, Rows{values.nullable() ? values.null_mask() : nullptr, values.offset(), tree.data()},
       stream, "window block rows");
  Extreme const extreme{keys.data(), maximum};
  build(extreme, tree.data(), levels, stream);
  auto picks = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, rows,
                                             ::cudf::mask_state::UNALLOCATED, stream, mr);
  bulk(rows,
       Query<Extreme>{extreme, tree.data(), levels, start.data<Index>(), end.data<Index>(),
                      picks->mutable_view().data<Index>()},
       stream, "window block extremes");
  // -1 (no non-NULL value) gathers NULL.
  auto table = ::cudf::gather(::cudf::table_view{{values}}, picks->view(),
                            ::cudf::out_of_bounds_policy::NULLIFY, stream, mr);
  return std::move(table->release().front());
}

}
