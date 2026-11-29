// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "flat_key_groups.hpp"

#include "api_boundary.hpp"
#include "checked.hpp"
#include "cuda_failure.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <cuda/std/cmath>
#include <cuda/std/cstring>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

enum class KeyKind : std::uint8_t {
  bits,
  boolean,
  float32,
  float64,
  string,
};

struct KeyColumn final {
  // Element 0 of the view for fixed-width keys; the character base for
  // strings.
  std::uint8_t const* data{};
  // Strings only: the offsets child at element 0, INT64 when wide_offsets.
  void const* offsets{};
  ::cudf::bitmask_type const* mask{};
  ::cudf::size_type offset{};
  KeyKind kind{};
  std::uint8_t width{};
  bool wide_offsets{};
};

constexpr std::int32_t kEmptySlot = -1;
constexpr std::uint64_t kNullHash = 0x5bd1e9955bd1e995ULL;
constexpr std::uint32_t kThreads = 256;

__device__ std::uint64_t mix(std::uint64_t value)
{
  value ^= value >> 30;
  value *= 0xbf58476d1ce4e5b9ULL;
  value ^= value >> 27;
  value *= 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

__device__ bool is_null(KeyColumn const& column, ::cudf::size_type row)
{
  if (column.mask == nullptr) return false;
  auto const bit = static_cast<std::size_t>(column.offset) +
                   static_cast<std::size_t>(row);
  constexpr std::size_t kBits = sizeof(::cudf::bitmask_type) * 8;
  return ((column.mask[bit / kBits] >> (bit % kBits)) & 1U) == 0;
}

template <typename T>
__device__ T load(KeyColumn const& column, ::cudf::size_type row)
{
  return reinterpret_cast<T const*>(column.data)[row];
}

struct StringSpan final {
  std::uint8_t const* data;
  std::int64_t bytes;
};

__device__ StringSpan string_at(KeyColumn const& column, ::cudf::size_type row)
{
  if (column.offsets == nullptr) return {column.data, 0};
  auto const index = static_cast<std::size_t>(column.offset) +
                     static_cast<std::size_t>(row);
  std::int64_t begin{};
  std::int64_t end{};
  if (column.wide_offsets) {
    auto const* offsets = static_cast<std::int64_t const*>(column.offsets);
    begin = offsets[index];
    end = offsets[index + 1];
  } else {
    auto const* offsets = static_cast<std::int32_t const*>(column.offsets);
    begin = offsets[index];
    end = offsets[index + 1];
  }
  return {column.data + begin, end - begin};
}

// One value per equality class: every NaN is one value and -0.0 is +0.0.
template <typename Float, typename Bits>
__device__ std::uint64_t float_image(Float value)
{
  if (::cuda::std::isnan(value)) return 0x7ff8000000000001ULL;
  if (value == Float{0}) return 0;
  Bits bits{};
  ::cuda::std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

__device__ std::uint64_t element_hash(KeyColumn const& column,
                                      ::cudf::size_type row)
{
  if (is_null(column, row)) return kNullHash;
  switch (column.kind) {
    case KeyKind::boolean:
      return mix(load<std::uint8_t>(column, row) != 0 ? 1 : 2);
    case KeyKind::float32:
      return mix(float_image<float, std::uint32_t>(load<float>(column, row)));
    case KeyKind::float64:
      return mix(
          float_image<double, std::uint64_t>(load<double>(column, row)));
    case KeyKind::string: {
      auto const value = string_at(column, row);
      std::uint64_t hash = 0xcbf29ce484222325ULL;
      for (std::int64_t byte = 0; byte < value.bytes; ++byte) {
        hash = (hash ^ value.data[byte]) * 0x100000001b3ULL;
      }
      return mix(hash ^ static_cast<std::uint64_t>(value.bytes));
    }
    case KeyKind::bits:
      break;
  }
  switch (column.width) {
    case 1: return mix(load<std::uint8_t>(column, row));
    case 2: return mix(load<std::uint16_t>(column, row));
    case 4: return mix(load<std::uint32_t>(column, row));
    case 8: return mix(load<std::uint64_t>(column, row));
    default: {
      auto const* words =
          reinterpret_cast<std::uint64_t const*>(column.data) + 2 * row;
      return mix(words[0] ^ mix(words[1]));
    }
  }
}

__device__ bool element_equal(KeyColumn const& column, ::cudf::size_type left,
                              ::cudf::size_type right)
{
  auto const left_null = is_null(column, left);
  if (left_null != is_null(column, right)) return false;
  if (left_null) return true;
  switch (column.kind) {
    case KeyKind::boolean:
      return (load<std::uint8_t>(column, left) != 0) ==
             (load<std::uint8_t>(column, right) != 0);
    case KeyKind::float32: {
      auto const a = load<float>(column, left);
      auto const b = load<float>(column, right);
      return a == b || (::cuda::std::isnan(a) && ::cuda::std::isnan(b));
    }
    case KeyKind::float64: {
      auto const a = load<double>(column, left);
      auto const b = load<double>(column, right);
      return a == b || (::cuda::std::isnan(a) && ::cuda::std::isnan(b));
    }
    case KeyKind::string: {
      auto const a = string_at(column, left);
      auto const b = string_at(column, right);
      if (a.bytes != b.bytes) return false;
      for (std::int64_t byte = 0; byte < a.bytes; ++byte) {
        if (a.data[byte] != b.data[byte]) return false;
      }
      return true;
    }
    case KeyKind::bits:
      break;
  }
  switch (column.width) {
    case 1:
      return load<std::uint8_t>(column, left) ==
             load<std::uint8_t>(column, right);
    case 2:
      return load<std::uint16_t>(column, left) ==
             load<std::uint16_t>(column, right);
    case 4:
      return load<std::uint32_t>(column, left) ==
             load<std::uint32_t>(column, right);
    case 8:
      return load<std::uint64_t>(column, left) ==
             load<std::uint64_t>(column, right);
    default: {
      auto const* words = reinterpret_cast<std::uint64_t const*>(column.data);
      return words[2 * left] == words[2 * right] &&
             words[2 * left + 1] == words[2 * right + 1];
    }
  }
}

// Each row claims an empty slot or joins the slot of an equal row, leaving
// the smallest such row in the slot and the slot index in `positions`.
// The capacity, twice the rows, fits uint32 and always leaves an empty slot.
__global__ void insert_rows(KeyColumn const* columns, std::uint32_t arity,
                            ::cudf::size_type rows, std::int32_t* slots,
                            std::uint64_t capacity, std::uint32_t* positions)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= static_cast<std::uint64_t>(rows)) return;
  auto const row = static_cast<::cudf::size_type>(index);
  std::uint64_t hash = 0x2545f4914f6cdd1dULL;
  for (std::uint32_t key = 0; key < arity; ++key) {
    hash = mix(hash ^ element_hash(columns[key], row));
  }
  auto slot = ((hash >> 32) * capacity) >> 32;
  while (true) {
    ::cuda::atomic_ref<std::int32_t, ::cuda::thread_scope_device> entry{
        slots[slot]};
    auto occupant = entry.load(::cuda::memory_order_relaxed);
    if (occupant == kEmptySlot &&
        entry.compare_exchange_strong(occupant, row,
                                      ::cuda::memory_order_relaxed)) {
      positions[row] = static_cast<std::uint32_t>(slot);
      return;
    }
    bool equal = true;
    for (std::uint32_t key = 0; key < arity && equal; ++key) {
      equal = element_equal(columns[key], occupant, row);
    }
    if (equal) {
      entry.fetch_min(row, ::cuda::memory_order_relaxed);
      positions[row] = static_cast<std::uint32_t>(slot);
      return;
    }
    slot = slot + 1 == capacity ? 0 : slot + 1;
  }
}

// Replaces each row's slot index by the first row of its group, in place.
__global__ void resolve_first_rows(std::int32_t const* slots,
                                   ::cudf::size_type rows, void* positions)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= static_cast<std::uint64_t>(rows)) return;
  auto const slot = static_cast<std::uint32_t const*>(positions)[index];
  static_cast<std::int32_t*>(positions)[index] = slots[slot];
}

struct IsFirstRow final {
  std::int32_t const* first_rows;
  __device__ std::int32_t operator()(std::int32_t row) const
  {
    return first_rows[row] == row ? 1 : 0;
  }
};

// ordinals[r] counts the groups whose first row is at most r.
__global__ void write_labels(std::int32_t const* first_rows,
                             std::int32_t const* ordinals,
                             ::cudf::size_type rows, std::int32_t* labels,
                             std::int32_t* group_first_rows)
{
  auto const index = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
  if (index >= static_cast<std::uint64_t>(rows)) return;
  auto const first = first_rows[index];
  auto const label = ordinals[first] - 1;
  labels[index] = label;
  if (first == static_cast<std::int32_t>(index)) {
    group_first_rows[label] = first;
  }
}

KeyColumn describe(::cudf::column_view const& column)
{
  KeyColumn key;
  key.mask = column.null_count() != 0 ? column.null_mask() : nullptr;
  key.offset = column.offset();
  auto const id = column.type().id();
  if (id == ::cudf::type_id::STRING) {
    key.kind = KeyKind::string;
    key.data = column.head<std::uint8_t>();
    if (column.num_children() != 0 && column.child(0).size() != 0) {
      auto const& offsets = column.child(0);
      key.wide_offsets = offsets.type().id() == ::cudf::type_id::INT64;
      if (!key.wide_offsets && offsets.type().id() != ::cudf::type_id::INT32) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "flat key string offsets");
      }
      key.offsets = offsets.head();
    }
    return key;
  }
  if (::cudf::is_nested(column.type()) ||
      id == ::cudf::type_id::DICTIONARY32 || id == ::cudf::type_id::EMPTY ||
      !::cudf::is_fixed_width(column.type())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "flat key column type");
  }
  key.width = static_cast<std::uint8_t>(::cudf::size_of(column.type()));
  if (key.width != 1 && key.width != 2 && key.width != 4 && key.width != 8 &&
      key.width != 16) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "flat key column width");
  }
  key.kind = id == ::cudf::type_id::BOOL8     ? KeyKind::boolean
             : id == ::cudf::type_id::FLOAT32 ? KeyKind::float32
             : id == ::cudf::type_id::FLOAT64 ? KeyKind::float64
                                            : KeyKind::bits;
  key.data = column.head<std::uint8_t>() +
             static_cast<std::size_t>(column.offset()) * key.width;
  return key;
}

void launched(char const* subject)
{
  require_cuda(cudaGetLastError(), subject);
}

}

FlatKeyGroups group_flat_keys(::cudf::table_view const& keys,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref resource)
{
  if (keys.num_columns() == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "flat key table");
  }
  std::vector<KeyColumn> host_columns;
  host_columns.reserve(static_cast<std::size_t>(keys.num_columns()));
  for (auto const& column : keys) host_columns.push_back(describe(column));

  auto const rows = keys.num_rows();
  auto const row_bytes = checked_multiply(static_cast<std::uint64_t>(rows),
                                          sizeof(std::int32_t),
                                          "flat key group rows");
  FlatKeyGroups output{0, rmm::device_buffer{row_bytes, stream, resource},
                       rmm::device_buffer{row_bytes, stream, resource}};
  if (rows == 0) return output;

  auto const capacity = 2 * static_cast<std::uint64_t>(rows);
  rmm::device_buffer columns{host_columns.size() * sizeof(KeyColumn), stream,
                             resource};
  rmm::device_buffer slots{
      checked_multiply(capacity, sizeof(std::int32_t), "flat key slots"),
      stream, resource};
  rmm::device_buffer first_rows{row_bytes, stream, resource};
  auto* const cuda_stream = stream.get();
  (void)cudaGetLastError();
  require_cuda(cudaMemcpyAsync(columns.data(), host_columns.data(), columns.size(),
                               cudaMemcpyHostToDevice, cuda_stream),
               "stage flat key grouping");
  require_cuda(cudaMemsetAsync(slots.data(), 0xff, slots.size(), cuda_stream),
               "stage flat key grouping");
  auto const grid = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(rows) + kThreads - 1) / kThreads);
  auto* const first = static_cast<std::int32_t*>(first_rows.data());
  insert_rows<<<grid, kThreads, 0, cuda_stream>>>(
      static_cast<KeyColumn const*>(columns.data()),
      static_cast<std::uint32_t>(host_columns.size()), rows,
      static_cast<std::int32_t*>(slots.data()), capacity,
      static_cast<std::uint32_t*>(first_rows.data()));
  resolve_first_rows<<<grid, kThreads, 0, cuda_stream>>>(
      static_cast<std::int32_t const*>(slots.data()), rows, first);
  launched("group flat keys");

  // The slots are dead once resolved; they hold the group ordinals.
  auto* const ordinals = static_cast<std::int32_t*>(slots.data());
  auto const flags = thrust::make_transform_iterator(
      thrust::counting_iterator<std::int32_t>{0}, IsFirstRow{first});
  std::size_t scan_bytes{};
  require_cuda(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, flags, ordinals, rows,
                                             cuda_stream), "size flat key group scan");
  rmm::device_buffer scan_scratch{scan_bytes, stream, resource};
  require_cuda(cub::DeviceScan::InclusiveSum(scan_scratch.data(), scan_bytes, flags, ordinals, rows,
                                             cuda_stream), "scan flat key groups");
  write_labels<<<grid, kThreads, 0, cuda_stream>>>(
      first, ordinals, rows, static_cast<std::int32_t*>(output.labels.data()),
      static_cast<std::int32_t*>(output.first_rows.data()));
  launched("label flat key groups");

  std::int32_t groups{};
  require_cuda(cudaMemcpyAsync(&groups, ordinals + (rows - 1), sizeof(groups),
                               cudaMemcpyDeviceToHost, cuda_stream),
               "read flat key group count");
  require_cuda(cudaStreamSynchronize(cuda_stream), "read flat key group count");
  if (groups <= 0 || groups > rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "flat key group count");
  }
  output.groups = static_cast<std::uint64_t>(groups);
  return output;
}

}
