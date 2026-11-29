// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "arrow_table_import.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "parquet_column_view.hpp"
#include "text_offsets.hpp"
#include "validity_bitmap.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>

#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/iterator>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <cuda_runtime_api.h>
#include <cugeo/geometry/cuda/api.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace cugeo::geometry::cudf::detail::arrow_import {
namespace {

constexpr std::int64_t kNone = kNoRow;
constexpr std::int64_t kMinimum = std::numeric_limits<std::int64_t>::min();

struct MixedGeometryFacts final {
  std::uint8_t const* states;
  std::uint8_t const* families;
  __device__ std::int64_t operator()(::cudf::size_type row) const {
    return states[row] == CUGEO_GEOMETRY_CUDA_NULL ? 1 :
        (states[row] == CUGEO_GEOMETRY_CUDA_NONEMPTY && families[row] == 6 ? std::int64_t{1} << 32 : 0);
  }
};

struct EqualByte final {
  std::uint8_t const* bytes;
  std::uint8_t value;
  __device__ std::int64_t operator()(::cudf::size_type row) const { return bytes[row] == value; }
};

// The minimum of op over [0, rows) into the device word `output`; enqueued,
// and `output` is left untouched when rows is 0.
template <class Op>
void reduce_min_into(Op op, ::cudf::size_type rows, std::int64_t* output, ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref resource, char const* what) {
  if (rows == 0) return;
  auto const input = ::cuda::make_transform_iterator(::cuda::counting_iterator<::cudf::size_type>{0}, op);
  std::size_t temporary_bytes{};
  require_cuda(cub::DeviceReduce::Min(nullptr, temporary_bytes, input, output, rows, stream.get()),
               what);
  rmm::device_buffer temporary{temporary_bytes, stream, resource};
  require_cuda(cub::DeviceReduce::Min(temporary.data(), temporary_bytes, input, output, rows,
                                      stream.get()),
               what);
}

// Writes the `words` words of RepackWord into `output`. Enqueued on stream.
template <class Word>
void repack_bits(std::uint8_t const* bits, std::uint64_t bit_offset, std::int64_t count,
                 Word* output, std::int64_t words, ::cuda::stream_ref stream) {
  thrust::for_each(thrust::cuda::par_nosync.on(stream.get()),
                   thrust::counting_iterator<std::int64_t>{0},
                   thrust::counting_iterator<std::int64_t>{words},
                   RepackWord<Word>{bits, bit_offset, count, output});
}

struct ViewLength final {
  BinaryViews source;
  ::cudf::size_type rows;
  __device__ std::int64_t operator()(std::int64_t row) const {
    if (row == rows) return 0;
    auto const value = read_view(source, row);
    return value.valid ? value.size : 0;
  }
};
struct ViewFailure final {
  BinaryViews source;
  __device__ std::int64_t operator()(::cudf::size_type row) const {
    return read_view(source, row).valid ? kNone : row;
  }
};
// Batched memcpy materializes row-sized queues; fuse descriptor reads and
// payload copies to keep scratch independent of the number of rows.
__global__ void copy_views_kernel(BinaryViews source, ::cudf::size_type rows,
                                  std::int64_t const* offsets, std::uint8_t* output) {
  auto const lane = threadIdx.x % warpSize;
  auto const stride = std::int64_t{blockDim.x} * gridDim.x;
  for (auto first = std::int64_t{blockIdx.x} * blockDim.x + threadIdx.x - lane;
       first < rows; first += stride) {
    auto const row = first + lane;
    auto const value = row < rows ? read_view(source, row) : ViewValue{};
    auto const start = value.size > 0 ? offsets[row] : 0;
    if (value.size <= 12) {
      for (std::int64_t byte = 0; byte < value.size; ++byte)
        output[start + byte] = value.data[byte];
    }
    auto remaining = __ballot_sync(0xffffffffu, value.size > 12);
    while (remaining != 0) {
      auto const owner = __ffs(remaining) - 1;
      auto const address = __shfl_sync(0xffffffffu,
          reinterpret_cast<unsigned long long>(value.data), owner);
      auto const size = __shfl_sync(0xffffffffu, value.size, owner);
      auto const destination = __shfl_sync(0xffffffffu, start, owner);
      auto const* data = reinterpret_cast<std::uint8_t const*>(address);
      for (std::int64_t byte = lane; byte < size; byte += warpSize)
        output[destination + byte] = data[byte];
      remaining &= remaining - 1;
    }
  }
}

struct WordNulls final {
  ::cudf::bitmask_type const* words;
  ::cudf::size_type rows;
  __device__ std::int64_t operator()(::cudf::size_type word) const {
    auto const first = static_cast<std::int64_t>(word) * 32;
    auto const width = rows - first < 32 ? rows - first : 32;
    return width - __popc(words[word]);
  }
};

// The clear bits among rows [32 * word, 32 * word + 32) of a mask's rows
// [bit_offset, bit_offset + rows), read from the one or two mask words they
// lie in.
struct WindowNulls final {
  ::cudf::bitmask_type const* mask;
  std::int64_t bit_offset;
  std::int64_t rows;
  __device__ std::int64_t operator()(::cudf::size_type word) const {
    auto const first = static_cast<std::int64_t>(word) * 32;
    auto const width = rows - first < 32 ? rows - first : 32;
    auto const bit = bit_offset + first;
    auto const index = bit / 32;
    auto const shift = static_cast<unsigned>(bit % 32);
    auto value = mask[index] >> shift;
    if (shift != 0 && shift + width > 32) value |= mask[index + 1] << (32 - shift);
    if (width < 32) value &= (::cudf::bitmask_type{1} << width) - 1;
    return width - __popc(value);
  }
};

struct UnpackBit final {
  std::uint8_t const* bits;
  std::uint64_t bit_offset;
  std::uint8_t* bytes;
  __device__ void operator()(::cudf::size_type row) const {
    bytes[row] = bitmap_bit(bits, bit_offset + static_cast<std::uint64_t>(row)) ? 1 : 0;
  }
};

// Rows [0, rows) of `source` from bit source_bit (every row valid when
// source is null) as bits [target_bit, target_bit + rows) of `target`, one
// target word per call; the word's bits outside the range are kept.
struct PlaceBits final {
  ::cudf::bitmask_type const* source;
  ::cudf::size_type source_bit;
  ::cudf::size_type rows;
  std::int64_t target_bit;
  ::cudf::bitmask_type* target;
  __device__ void operator()(::cudf::size_type index) const {
    auto const word = target_bit / 32 + index;
    ::cudf::bitmask_type value = target[word];
    for (int bit = 0; bit < 32; ++bit) {
      auto const row = word * 32 + bit - target_bit;
      if (row < 0 || row >= rows) continue;
      auto const flag = ::cudf::bitmask_type{1} << bit;
      auto const set = source == nullptr ||
                       ::cudf::bit_is_set(source, source_bit + static_cast<::cudf::size_type>(row));
      value = set ? (value | flag) : (value & ~flag);
    }
    target[word] = value;
  }
};

// Offset `index` of a buffer of Offset values at `offsets`: a typed load when
// Aligned, else read bytewise, since Arrow does not require an offsets buffer
// to be aligned to its width.
template <class Offset, bool Aligned>
__device__ std::int64_t load_offset(std::uint8_t const* offsets, std::int64_t index) {
  Offset value{};
  if constexpr (Aligned)
    value = reinterpret_cast<Offset const*>(offsets)[index];
  else
    memcpy(&value, offsets + index * static_cast<std::int64_t>(sizeof(Offset)), sizeof(Offset));
  return static_cast<std::int64_t>(value);
}

template <class Offset, bool Aligned>
struct OffsetStep final {
  std::uint8_t const* offsets;
  // Row i reports itself when offsets[i + 1] < offsets[i] (or offsets[0] < 0
  // for row 0's left end).
  __device__ std::int64_t operator()(::cudf::size_type row) const {
    auto const begin = load_offset<Offset, Aligned>(offsets, row);
    if (row == 0 && begin < 0) return 0;
    return load_offset<Offset, Aligned>(offsets, row + 1) < begin ? row : kNone;
  }
};

template <class Offset, bool Aligned>
struct ExtentEnds final {
  std::uint8_t const* offsets;
  ::cudf::size_type rows;
  std::int64_t* extent;
  __device__ void operator()(int) const {
    extent[0] = load_offset<Offset, Aligned>(offsets, 0);
    extent[1] = load_offset<Offset, Aligned>(offsets, rows);
  }
};

template <class Offset, bool Aligned>
void survey_offsets(std::uint8_t const* offsets, ::cudf::size_type rows, std::int64_t* extent,
                    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  thrust::for_each_n(thrust::cuda::par_nosync.on(stream.get()), thrust::counting_iterator<int>{0},
                     1, ExtentEnds<Offset, Aligned>{offsets, rows, extent});
  reduce_min_into(OffsetStep<Offset, Aligned>{offsets}, rows, extent + 2, stream, resource,
                  "check offsets");
}

__device__ std::int64_t offset_at(std::int64_t const* record, std::int64_t index) {
  auto const* bytes = reinterpret_cast<std::uint8_t const*>(
      static_cast<std::uintptr_t>(record[window::kOffsets]));
  return record[window::kWidth] == 4 ? load_offset<std::int32_t, false>(bytes, index)
                                     : load_offset<std::int64_t, false>(bytes, index);
}

struct DeriveWindows final {
  std::int64_t* records;
  std::int64_t nodes;
  __device__ void operator()(int) const {
    using namespace window;
    for (std::int64_t node = 0; node < nodes; ++node) {
      auto* record = records + node * kWords;
      if (record[kParent] >= 0) {
        auto const* parent = records + record[kParent] * kWords;
        record[kUsable] = 0;
        if (parent[kUsable] == 0) continue;
        auto const start = parent[kOffset] + parent[kFirst];
        auto const count = parent[kCount];
        if (parent[kWidth] == 0) {
          auto const scale = parent[kFixedSize] > 0 ? parent[kFixedSize] : 1;
          record[kFirst] = start * scale;
          record[kCount] = count * scale;
        } else if (count == 0) {
          record[kFirst] = 0;
          record[kCount] = 0;
        } else {
          if (parent[kOffsets] == 0) continue;
          auto const begin = offset_at(parent, start);
          auto const end = offset_at(parent, start + count);
          record[kFirst] = begin;
          record[kCount] = begin < 0 ? 0 : (end < begin ? -1 : end - begin);
        }
      }
      record[kUsable] = window_fits(record[kOffset], record[kLength], record[kFirst],
                                    record[kCount], record[kFixedSize])
                            ? 1
                            : 0;
    }
  }
};

template <class Source, class Target, bool Aligned>
struct Rebase final {
  std::uint8_t const* offsets;
  std::int64_t first;
  Target* output;
  __device__ void operator()(std::int64_t index) const {
    output[index] = static_cast<Target>(load_offset<Source, Aligned>(offsets, index) - first);
  }
};

template <class Source, class Target>
void rebase_into(std::uint8_t const* offsets, std::int64_t rows, std::int64_t first,
                 Target* output, ::cuda::stream_ref stream) {
  auto const policy = thrust::cuda::par_nosync.on(stream.get());
  auto const begin = thrust::counting_iterator<std::int64_t>{0};
  auto const end = thrust::counting_iterator<std::int64_t>{rows + 1};
  if (offsets_aligned(offsets, static_cast<int>(sizeof(Source))))
    thrust::for_each(policy, begin, end, Rebase<Source, Target, true>{offsets, first, output});
  else
    thrust::for_each(policy, begin, end, Rebase<Source, Target, false>{offsets, first, output});
}

// Out is std::int64_t (DECIMAL64) or __int128_t (DECIMAL128).
template <class Out>
struct Resize final {
  std::uint8_t const* values;
  int width;
  ::cudf::bitmask_type const* mask;
  Out* output;
  __device__ std::int64_t operator()(::cudf::size_type row) const {
    // A null slot's bytes are undefined in Arrow.
    if (mask != nullptr && !::cudf::bit_is_set(mask, row)) {
      output[row] = 0;
      return kNone;
    }
    auto const* word = values + static_cast<std::int64_t>(row) * width;
    if (width == 4) {
      std::int32_t value{};
      memcpy(&value, word, 4);
      output[row] = value;
      return kNone;
    }
    if constexpr (sizeof(Out) > 8) {
      if (width == 8) {
        std::int64_t value{};
        memcpy(&value, word, 8);
        output[row] = value;
        return kNone;
      }
    }
    Out low{};
    memcpy(&low, word, sizeof(Out));
    output[row] = low;
    // Every higher word is the sign extension of the low ones.
    std::uint64_t const sign = low < 0 ? ~std::uint64_t{0} : 0;
    for (int at = sizeof(Out); at < width; at += 8) {
      std::uint64_t high{};
      memcpy(&high, word + at, 8);
      if (high != sign) return row;
    }
    return kNone;
  }
};

struct Thousand final {
  std::int64_t const* values;
  ::cudf::bitmask_type const* mask;
  std::int64_t* output;
  __device__ std::int64_t operator()(::cudf::size_type row) const {
    auto const value = values[row];
    auto const overflow = value > kNone / 1000 || value < kMinimum / 1000;
    output[row] = overflow ? 0 : value * 1000;
    if (!overflow || (mask != nullptr && !::cudf::bit_is_set(mask, row))) return kNone;
    return row;
  }
};

template <class Offset>
struct SridScan final {
  std::uint8_t const* chars;
  Offset const* offsets;
  ::cudf::bitmask_type const* mask;
  std::int32_t srid;
  // Row in the high 32 bits and the conflicting SRID in the low 32, so the
  // minimum names the first conflicting row.
  __device__ std::int64_t operator()(::cudf::size_type row) const {
    if (mask != nullptr && !::cudf::bit_is_set(mask, row)) return kNone;
    auto const begin = static_cast<std::int64_t>(offsets[row]);
    auto const end = static_cast<std::int64_t>(offsets[row + 1]);
    if (end - begin < 9) return kNone;
    auto const* header = chars + begin;
    auto const little = header[0] == 1;
    if (!little && header[0] != 0) return kNone;
    auto const word = [&](int at) {
      return little ? std::uint32_t(header[at]) | std::uint32_t(header[at + 1]) << 8 |
                          std::uint32_t(header[at + 2]) << 16 | std::uint32_t(header[at + 3]) << 24
                    : std::uint32_t(header[at + 3]) | std::uint32_t(header[at + 2]) << 8 |
                          std::uint32_t(header[at + 1]) << 16 | std::uint32_t(header[at]) << 24;
    };
    if ((word(1) & 0x20000000u) == 0) return kNone;
    auto const found = static_cast<std::int32_t>(word(5));
    if (found == 0 || found == srid) return kNone;
    return static_cast<std::int64_t>(row) << 32 | static_cast<std::uint32_t>(found);
  }
};

}

void view_offsets(BinaryViews source, ::cudf::size_type rows, std::int64_t* offsets,
                   std::int64_t* total, std::int64_t* failure, ::cuda::stream_ref stream,
                   rmm::device_async_resource_ref resource) {
  auto const input = ::cuda::make_transform_iterator(::cuda::counting_iterator<std::int64_t>{0},
                                                   ViewLength{source, rows});
  auto const count = std::int64_t{rows} + 1;
  std::size_t bytes{};
  require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, bytes, input, offsets, count, stream.get()),
               "size Arrow view offsets");
  rmm::device_buffer scratch{bytes, stream, resource};
  require_cuda(cub::DeviceScan::ExclusiveSum(scratch.data(), bytes, input, offsets, count, stream.get()),
               "scan Arrow view offsets");
  reduce_min_into(ViewFailure{source}, rows, failure, stream, resource, "validate Arrow views");
  require_cuda(cudaMemcpyAsync(total, offsets + rows, sizeof(*total), cudaMemcpyDeviceToDevice,
                               stream.get()), "publish Arrow view bytes");
}

void copy_views(BinaryViews source, ::cudf::size_type rows, std::int64_t const* offsets,
                 std::uint8_t* output, ::cuda::stream_ref stream) {
  if (rows == 0) return;
  int resident_blocks{}, threads{};
  require_cuda(cudaOccupancyMaxPotentialBlockSize(&resident_blocks, &threads, copy_views_kernel),
               "size Arrow view copy launch");
  auto const blocks = static_cast<int>(std::min<std::int64_t>(
      resident_blocks, (std::int64_t{rows} + threads - 1) / threads));
  copy_views_kernel<<<blocks, threads, 0, stream.get()>>>(source, rows, offsets, output);
  require_cuda(cudaGetLastError(), "copy Arrow view payload");
}

rmm::device_buffer copy_validity(std::uint8_t const* bits, std::uint64_t bit_offset,
                                 ::cudf::size_type rows, std::int64_t* null_count,
                                 ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  rmm::device_buffer result{::cudf::bitmask_allocation_size_bytes(rows), stream, resource};
  require_cuda(cudaMemsetAsync(result.data(), 0, result.size(), stream.get()),
               "clear owned validity mask");
  auto const words = ::cudf::num_bitmask_words(rows);
  if (words == 0) return result;
  auto* output = static_cast<::cudf::bitmask_type*>(result.data());
  repack_bits(bits, bit_offset, rows, output, words, stream);
  auto const input =
      ::cuda::make_transform_iterator(::cuda::counting_iterator<::cudf::size_type>{0}, WordNulls{output, rows});
  std::size_t temporary_bytes{};
  require_cuda(
      cub::DeviceReduce::Sum(nullptr, temporary_bytes, input, null_count, words, stream.get()),
      "count validity nulls");
  rmm::device_buffer temporary{temporary_bytes, stream, resource};
  require_cuda(cub::DeviceReduce::Sum(temporary.data(), temporary_bytes, input, null_count, words,
                                      stream.get()),
               "count validity nulls");
  return result;
}

rmm::device_buffer shift_bits(std::uint8_t const* bits, std::uint64_t bit_offset,
                              std::int64_t count, ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref resource) {
  auto const bytes = (count + 7) / 8;
  rmm::device_buffer output{static_cast<std::size_t>(bytes), stream, resource};
  repack_bits(bits, bit_offset, count, static_cast<std::uint8_t*>(output.data()), bytes, stream);
  return output;
}

void count_nulls(::cudf::bitmask_type const* mask, ::cudf::size_type bit_offset, ::cudf::size_type rows,
                 std::int64_t* null_count, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref resource) {
  auto const words = ::cudf::num_bitmask_words(rows);
  auto const input = ::cuda::make_transform_iterator(::cuda::counting_iterator<::cudf::size_type>{0},
                                                   WindowNulls{mask, bit_offset, rows});
  std::size_t temporary_bytes{};
  require_cuda(
      cub::DeviceReduce::Sum(nullptr, temporary_bytes, input, null_count, words, stream.get()),
      "count selected nulls");
  rmm::device_buffer temporary{temporary_bytes, stream, resource};
  require_cuda(cub::DeviceReduce::Sum(temporary.data(), temporary_bytes, input, null_count, words,
                                      stream.get()),
               "count selected nulls");
}

void count_equal_bytes(std::uint8_t const* bytes, ::cudf::size_type rows, std::uint8_t value,
                       std::int64_t* count, ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref resource) {
  auto const input = ::cuda::make_transform_iterator(::cuda::counting_iterator<::cudf::size_type>{0},
                                                   EqualByte{bytes, value});
  std::size_t temporary_bytes{};
  require_cuda(cub::DeviceReduce::Sum(nullptr, temporary_bytes, input, count, rows, stream.get()),
               "count equal bytes");
  rmm::device_buffer temporary{temporary_bytes, stream, resource};
  require_cuda(cub::DeviceReduce::Sum(temporary.data(), temporary_bytes, input, count, rows,
                                      stream.get()),
               "count equal bytes");
}

rmm::device_buffer unpack_booleans(std::uint8_t const* bits, std::uint64_t bit_offset,
                                   ::cudf::size_type rows, ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref resource) {
  rmm::device_buffer output{static_cast<std::size_t>(rows), stream, resource};
  auto* bytes = static_cast<std::uint8_t*>(output.data());
  thrust::for_each(thrust::cuda::par_nosync.on(stream.get()), thrust::counting_iterator<::cudf::size_type>{0},
                   thrust::counting_iterator<::cudf::size_type>{rows},
                   UnpackBit{bits, bit_offset, bytes});
  return output;
}

void offsets_extent(void const* offsets, int width, ::cudf::size_type rows, std::int64_t* extent,
                    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  auto const* bytes = static_cast<std::uint8_t const*>(offsets);
  auto const aligned = offsets_aligned(offsets, width);
  if (width == 4 && aligned)
    survey_offsets<std::int32_t, true>(bytes, rows, extent, stream, resource);
  else if (width == 4)
    survey_offsets<std::int32_t, false>(bytes, rows, extent, stream, resource);
  else if (aligned)
    survey_offsets<std::int64_t, true>(bytes, rows, extent, stream, resource);
  else
    survey_offsets<std::int64_t, false>(bytes, rows, extent, stream, resource);
}

void derive_windows(std::int64_t* records, std::int64_t nodes, ::cuda::stream_ref stream) {
  if (nodes == 0) return;
  thrust::for_each_n(thrust::cuda::par_nosync.on(stream.get()), thrust::counting_iterator<int>{0},
                     1, DeriveWindows{records, nodes});
}

rmm::device_buffer rebase_offsets(void const* offsets, int width, std::int64_t rows,
                                  std::int64_t first, bool narrow, ::cuda::stream_ref stream,
                                  rmm::device_async_resource_ref resource) {
  auto const count = static_cast<std::size_t>(rows) + 1;
  rmm::device_buffer output{count * (narrow ? 4 : 8), stream, resource};
  auto const* source = static_cast<std::uint8_t const*>(offsets);
  auto* target = output.data();
  if (width == 4 && narrow)
    rebase_into<std::int32_t>(source, rows, first, static_cast<std::int32_t*>(target), stream);
  else if (width == 4)
    rebase_into<std::int32_t>(source, rows, first, static_cast<std::int64_t*>(target), stream);
  else if (narrow)
    rebase_into<std::int64_t>(source, rows, first, static_cast<std::int32_t*>(target), stream);
  else
    rebase_into<std::int64_t>(source, rows, first, static_cast<std::int64_t*>(target), stream);
  return output;
}

void resize_integers(void const* values, int width, ::cudf::size_type rows,
                     ::cudf::bitmask_type const* mask, void* output, int output_width,
                     std::int64_t* failure, ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref resource) {
  auto const* bytes = static_cast<std::uint8_t const*>(values);
  if (output_width == 8)
    reduce_min_into(Resize<std::int64_t>{bytes, width, mask, static_cast<std::int64_t*>(output)},
                    rows, failure, stream, resource, "resize decimal values");
  else
    reduce_min_into(Resize<__int128_t>{bytes, width, mask, static_cast<__int128_t*>(output)},
                    rows, failure, stream, resource, "resize decimal values");
}

void scale_by_thousand(std::int64_t const* values, ::cudf::size_type rows,
                       ::cudf::bitmask_type const* mask, std::int64_t* output,
                       std::int64_t* failure, ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref resource) {
  reduce_min_into(Thousand{values, mask, output}, rows, failure, stream, resource,
                  "scale seconds to milliseconds");
}

void scan_srid_conflicts(std::uint8_t const* chars, void const* offsets, int width,
                         ::cudf::size_type rows, ::cudf::bitmask_type const* mask, std::int32_t srid,
                         std::int64_t* found, ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref resource) {
  if (width == 4)
    reduce_min_into(SridScan<std::int32_t>{chars, static_cast<std::int32_t const*>(offsets), mask,
                                           srid},
                    rows, found, stream, resource, "scan EWKB SRIDs");
  else
    reduce_min_into(SridScan<std::int64_t>{chars, static_cast<std::int64_t const*>(offsets), mask,
                                           srid},
                    rows, found, stream, resource, "scan EWKB SRIDs");
}

void mixed_geometry_facts(std::uint8_t const* states, std::uint8_t const* families,
    ::cudf::size_type rows, std::int64_t* output, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  auto const input = ::cuda::make_transform_iterator(::cuda::counting_iterator<::cudf::size_type>{0},
                                                  MixedGeometryFacts{states, families});
  std::size_t bytes{};
  require_cuda(cub::DeviceReduce::Sum(nullptr, bytes, input, output, rows, stream.get()),
               "size mixed geometry facts");
  rmm::device_buffer temporary{bytes, stream, resource};
  require_cuda(cub::DeviceReduce::Sum(temporary.data(), bytes, input, output, rows, stream.get()),
               "count mixed geometry facts");
}

namespace {
struct CopySpans final {
  CopySpan spans[kMaxCopySpans];
  std::size_t count;
  std::uint64_t const* gate;
  __device__ void operator()(std::uint64_t at) const {
    if (*gate != 0) return;
    std::size_t span = 0;
    while (span + 1 < count && at >= spans[span].bytes) at -= spans[span++].bytes;
    auto const& copied = spans[span];
    if (copied.written != nullptr && at >= *copied.written) return;
    static_cast<std::uint8_t*>(copied.target)[at] = static_cast<std::uint8_t const*>(copied.source)[at];
  }
};
}

void copy_spans(std::span<CopySpan const> spans, std::uint64_t const* gate, ::cuda::stream_ref stream) {
  if (spans.size() > kMaxCopySpans) throw std::invalid_argument("copy_spans: too many spans");
  CopySpans copy{{}, spans.size(), gate};
  std::uint64_t bytes{};
  for (std::size_t span = 0; span < spans.size(); ++span) {
    copy.spans[span] = spans[span];
    bytes += spans[span].bytes;
  }
  if (bytes == 0) return;
  thrust::for_each(thrust::cuda::par_nosync.on(stream.get()),
                   thrust::counting_iterator<std::uint64_t>{0},
                   thrust::counting_iterator<std::uint64_t>{bytes}, copy);
}

std::optional<SridConflict> srid_conflict(std::int64_t found) noexcept {
  if (found == kNone) return std::nullopt;
  return SridConflict{static_cast<::cudf::size_type>(found >> 32),
                      static_cast<std::int32_t>(static_cast<std::uint32_t>(found))};
}

std::unique_ptr<::cudf::column> assemble(::cudf::data_type type, std::span<Piece const> pieces,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref resource) {
  std::int64_t total{};
  std::int64_t nulls{};
  std::int64_t bytes{};
  for (auto const& piece : pieces) {
    total += piece.view.size();
    nulls += piece.view.null_count();
    bytes += piece.chars_bytes;
  }
  auto const rows = static_cast<::cudf::size_type>(total);
  auto const policy = thrust::cuda::par_nosync.on(stream.get());
  rmm::device_buffer mask{0, stream, resource};
  if (nulls != 0) {
    mask = rmm::device_buffer{::cudf::bitmask_allocation_size_bytes(rows), stream, resource};
    require_cuda(cudaMemsetAsync(mask.data(), 0, mask.size(), stream.get()),
                 "clear assembled validity");
    std::int64_t at{};
    for (auto const& piece : pieces) {
      auto const size = piece.view.size();
      if (size != 0) {
        auto const words = static_cast<::cudf::size_type>((at + size - 1) / 32 - at / 32 + 1);
        thrust::for_each(policy, thrust::counting_iterator<::cudf::size_type>{0},
                         thrust::counting_iterator<::cudf::size_type>{words},
                         PlaceBits{piece.view.null_mask(), piece.view.offset(), size, at,
                                   static_cast<::cudf::bitmask_type*>(mask.data())});
      }
      at += size;
    }
  }
  auto const null_count = static_cast<::cudf::size_type>(nulls);
  if (type.id() == ::cudf::type_id::STRING) {
    auto const wide = text_offsets_width(bytes) == ::cudf::type_id::INT64;
    auto const width = wide ? 8 : 4;
    rmm::device_buffer offsets{(static_cast<std::size_t>(rows) + 1) * width, stream, resource};
    rmm::device_buffer chars{static_cast<std::size_t>(bytes), stream, resource};
    if (rows == 0)
      require_cuda(cudaMemsetAsync(offsets.data(), 0, offsets.size(), stream.get()),
                   "zero-row offsets");
    std::int64_t at{};
    std::int64_t base{};
    for (auto const& piece : pieces) {
      auto const size = piece.view.size();
      if (size == 0) continue;
      auto const layout = parquet_byte_layout(piece.view, false);
      auto* target = static_cast<std::uint8_t*>(offsets.data()) + at * width;
      auto const* source = static_cast<std::uint8_t const*>(layout.offsets);
      if (layout.offset_width == 4 && !wide)
        rebase_into<std::int32_t>(source, size, -base, reinterpret_cast<std::int32_t*>(target),
                                  stream);
      else if (layout.offset_width == 4)
        rebase_into<std::int32_t>(source, size, -base, reinterpret_cast<std::int64_t*>(target),
                                  stream);
      else if (!wide)
        rebase_into<std::int64_t>(source, size, -base, reinterpret_cast<std::int32_t*>(target),
                                  stream);
      else
        rebase_into<std::int64_t>(source, size, -base, reinterpret_cast<std::int64_t*>(target),
                                  stream);
      if (piece.chars_bytes != 0)
        require_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(chars.data()) + base, layout.chars,
                                     static_cast<std::size_t>(piece.chars_bytes),
                                     cudaMemcpyDeviceToDevice, stream.get()),
                     "assemble text bytes");
      at += size;
      base += piece.chars_bytes;
    }
    auto offsets_column = std::make_unique<::cudf::column>(
        ::cudf::data_type{wide ? ::cudf::type_id::INT64 : ::cudf::type_id::INT32}, rows + 1,
        std::move(offsets), rmm::device_buffer{0, stream, resource}, 0);
    return ::cudf::make_strings_column(rows, std::move(offsets_column), std::move(chars), null_count,
                                     std::move(mask));
  }
  auto const width = static_cast<std::size_t>(::cudf::size_of(type));
  rmm::device_buffer data{static_cast<std::size_t>(rows) * width, stream, resource};
  std::size_t at{};
  for (auto const& piece : pieces) {
    auto const size = static_cast<std::size_t>(piece.view.size());
    if (size != 0)
      require_cuda(cudaMemcpyAsync(static_cast<std::uint8_t*>(data.data()) + at * width,
                                   piece.view.head<std::uint8_t>() +
                                       static_cast<std::size_t>(piece.view.offset()) * width,
                                   size * width, cudaMemcpyDeviceToDevice, stream.get()),
                   "assemble values");
    at += size;
  }
  return std::make_unique<::cudf::column>(type, rows, std::move(data), std::move(mask), null_count);
}

}
