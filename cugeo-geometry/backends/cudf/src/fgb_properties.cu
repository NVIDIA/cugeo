// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "fgb_properties.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "text_offsets.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cub/device/device_scan.cuh>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::fgb {
namespace {

constexpr int kBlock = 256;
constexpr std::uint64_t kAbsent = ~std::uint64_t{0};

enum Code : unsigned {
  kFeatureBounds = 1,
  kFlatBuffer = 2,
  kFeatureColumns = 3,
  kColumnIndex = 4,
  kValueBounds = 5,
  kDuplicate = 6,
  kMissing = 7,
  kUtf8 = 8,
  kBool = 9,
  kULong = 10,
  kTooLong = 11,
};

char const* reason(unsigned code) {
  switch (code) {
    case kFeatureBounds: return "feature size prefix outside the file";
    case kFlatBuffer: return "malformed Feature FlatBuffer";
    case kFeatureColumns: return "per-feature column schemas are not supported";
    case kColumnIndex: return "property names an unknown column";
    case kValueBounds: return "property value extends past the property buffer";
    case kDuplicate: return "column given twice";
    case kMissing: return "missing value of a non-nullable column";
    case kUtf8: return "text is not UTF-8";
    case kBool: return "Bool value is neither 0 nor 1";
    case kULong: return "ULong value exceeds the Int64 range";
    case kTooLong: return "value exceeds 2^31-1 bytes";
    default: return "invalid property";
  }
}

unsigned grid(std::uint64_t rows) {
  return static_cast<unsigned>((rows + kBlock - 1) / kBlock);
}

__device__ std::uint16_t ld16(std::uint8_t const* p) {
  return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}
__device__ std::uint32_t ld32(std::uint8_t const* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
__device__ std::uint64_t ld64(std::uint8_t const* p) {
  return static_cast<std::uint64_t>(ld32(p)) | (static_cast<std::uint64_t>(ld32(p + 4)) << 32);
}

__device__ bool utf8(std::uint8_t const* data, std::uint64_t size) {
  std::uint64_t i = 0;
  while (i < size) {
    std::uint8_t const c = data[i++];
    if (c <= 0x7f) continue;
    unsigned remaining{};
    std::uint32_t value{}, minimum{};
    if ((c & 0xe0u) == 0xc0u) { remaining = 1; value = c & 0x1fu; minimum = 0x80; }
    else if ((c & 0xf0u) == 0xe0u) { remaining = 2; value = c & 0x0fu; minimum = 0x800; }
    else if ((c & 0xf8u) == 0xf0u) { remaining = 3; value = c & 0x07u; minimum = 0x10000; }
    else return false;
    if (remaining > size - i) return false;
    for (unsigned j = 0; j < remaining; ++j) {
      std::uint8_t const next = data[i++];
      if ((next & 0xc0u) != 0x80u) return false;
      value = (value << 6u) | (next & 0x3fu);
    }
    if (value < minimum || value > 0x10ffffu || (value >= 0xd800u && value <= 0xdfffu))
      return false;
  }
  return true;
}

// Inline width of a fixed-width value; 0 for length-prefixed values.
__device__ unsigned fixed_width(std::uint8_t type) {
  switch (static_cast<ColumnType>(type)) {
    case ColumnType::Byte:
    case ColumnType::UByte:
    case ColumnType::Bool: return 1;
    case ColumnType::Short:
    case ColumnType::UShort: return 2;
    case ColumnType::Int:
    case ColumnType::UInt:
    case ColumnType::Float: return 4;
    case ColumnType::Long:
    case ColumnType::ULong:
    case ColumnType::Double: return 8;
    default: return 0;
  }
}

__device__ bool text(std::uint8_t type) {
  return type == static_cast<std::uint8_t>(ColumnType::String) ||
         type == static_cast<std::uint8_t>(ColumnType::Json) ||
         type == static_cast<std::uint8_t>(ColumnType::DateTime);
}

struct Locate {
  DeviceFeatures features;
  std::uint8_t const* types;       // per header column
  std::int32_t const* slot;        // per header column: projected ordinal or -1
  std::uint8_t const* nullable;    // per projected column
  std::uint32_t columns;
  std::uint32_t projected;
  std::uint64_t* position;         // [projected][rows]: value start or kAbsent
  std::uint32_t* length;           // [projected][rows]: value bytes
  unsigned long long* error;       // smallest (row << 24 | column << 8 | code)
};

__device__ void fail(Locate const& l, std::uint64_t row, std::uint32_t column, unsigned code) {
  atomicMin(l.error, static_cast<unsigned long long>((row << 24) | (column << 8) | code));
}

// Position of field `index` (width bytes) of the table at t within a
// FlatBuffer of n bytes: >0 present, 0 absent, kAbsent malformed.
__device__ std::uint64_t field(std::uint8_t const* b, std::uint64_t n, std::uint64_t t,
                               unsigned index, unsigned width) {
  if (t > n || n - t < 4) return kAbsent;
  auto const soffset = static_cast<std::int64_t>(static_cast<std::int32_t>(ld32(b + t)));
  auto const vt = static_cast<std::int64_t>(t) - soffset;
  if (vt < 0 || static_cast<std::uint64_t>(vt) + 4 > n) return kAbsent;
  auto const vtable = static_cast<std::uint64_t>(vt);
  auto const vt_size = ld16(b + vtable);
  auto const size = ld16(b + vtable + 2);
  if (vt_size < 4 || (vt_size & 1u) || vtable + vt_size > n || size < 4 || t + size > n)
    return kAbsent;
  auto const entry = 4u + 2u * index;
  if (entry + 2u > vt_size) return 0;
  auto const offset = ld16(b + vtable + entry);
  if (offset == 0) return 0;
  if (offset < 4 || offset + width > size) return kAbsent;
  return t + offset;
}

__global__ void locate_kernel(Locate l) {
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= l.features.rows) return;
  auto const offset = l.features.offsets[row];
  auto const bytes = l.features.bytes;
  if (offset > bytes || bytes - offset < 4) return fail(l, row, 0, kFeatureBounds);
  auto const n = static_cast<std::uint64_t>(ld32(l.features.data + offset));
  if (n > bytes - offset - 4) return fail(l, row, 0, kFeatureBounds);
  auto const base = offset + 4;
  auto const* b = l.features.data + base;
  if (n < 4) return fail(l, row, 0, kFlatBuffer);
  auto const root = static_cast<std::uint64_t>(ld32(b));
  auto const columns_at = field(b, n, root, 2, 4);
  if (columns_at == kAbsent) return fail(l, row, 0, kFlatBuffer);
  if (columns_at != 0) return fail(l, row, 0, kFeatureColumns);
  auto const at = field(b, n, root, 1, 4);
  if (at == kAbsent) return fail(l, row, 0, kFlatBuffer);
  std::uint64_t start = 0, count = 0;
  if (at != 0) {
    auto const target = at + ld32(b + at);
    if (target >= n || n - target < 4) return fail(l, row, 0, kFlatBuffer);
    count = ld32(b + target);
    start = target + 4;
    if (count > n - start) return fail(l, row, 0, kFlatBuffer);
  }
  auto const rows = l.features.rows;
  std::uint64_t p = 0;
  while (p < count) {
    if (count - p < 2) return fail(l, row, 0, kValueBounds);
    auto const column = static_cast<std::uint32_t>(ld16(b + start + p));
    p += 2;
    if (column >= l.columns) return fail(l, row, column, kColumnIndex);
    auto const type = l.types[column];
    auto width = static_cast<std::uint64_t>(fixed_width(type));
    std::uint64_t value = start + p;
    if (width == 0) {
      if (count - p < 4) return fail(l, row, column, kValueBounds);
      width = ld32(b + start + p);
      p += 4;
      value = start + p;
    }
    if (width > count - p) return fail(l, row, column, kValueBounds);
    p += width;
    auto const slot = l.slot[column];
    if (slot < 0) continue;
    auto const index = static_cast<std::uint64_t>(slot) * rows + row;
    if (l.position[index] != kAbsent) return fail(l, row, column, kDuplicate);
    if (width > 0x7fffffffull)
      return fail(l, row, column, kTooLong);
    auto const* v = b + value;
    if (text(type) && !utf8(v, width)) return fail(l, row, column, kUtf8);
    if (type == static_cast<std::uint8_t>(ColumnType::Bool) && v[0] > 1)
      return fail(l, row, column, kBool);
    if (type == static_cast<std::uint8_t>(ColumnType::ULong) && (ld64(v) >> 63) != 0)
      return fail(l, row, column, kULong);
    l.position[index] = base + value;
    l.length[index] = static_cast<std::uint32_t>(width);
  }
  for (std::uint32_t column = 0; column < l.columns; ++column) {
    auto const slot = l.slot[column];
    if (slot >= 0 && !l.nullable[slot] &&
        l.position[static_cast<std::uint64_t>(slot) * rows + row] == kAbsent)
      return fail(l, row, column, kMissing);
  }
}

// One validity word per warp; every lane of the block reaches the ballot.
__device__ void publish_validity(::cudf::bitmask_type* mask, std::uint64_t row,
                                 std::uint64_t rows, bool valid,
                                 unsigned long long* nulls) {
  auto const ballot = __ballot_sync(0xffffffffu, valid);
  if ((threadIdx.x & 31u) != 0 || row >= rows) return;
  mask[row / 32] = ballot;
  auto const in_range = rows - row < 32 ? rows - row : 32;
  auto const missing = in_range - static_cast<std::uint64_t>(__popc(ballot));
  if (missing != 0) atomicAdd(nulls, static_cast<unsigned long long>(missing));
}

template <class Out>
__global__ void fixed_kernel(std::uint8_t const* data, std::uint64_t const* position,
                             std::uint64_t rows, std::uint8_t type, Out* out,
                             ::cudf::bitmask_type* mask, unsigned long long* nulls) {
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const at = row < rows ? position[row] : kAbsent;
  publish_validity(mask, row, rows, at != kAbsent, nulls);
  if (row >= rows) return;
  Out value{};
  if (at != kAbsent) {
    auto const* v = data + at;
    switch (static_cast<ColumnType>(type)) {
      case ColumnType::Byte: value = static_cast<Out>(static_cast<std::int8_t>(v[0])); break;
      case ColumnType::UByte:
      case ColumnType::Bool: value = static_cast<Out>(v[0]); break;
      case ColumnType::Short: value = static_cast<Out>(static_cast<std::int16_t>(ld16(v))); break;
      case ColumnType::UShort: value = static_cast<Out>(ld16(v)); break;
      case ColumnType::Int: value = static_cast<Out>(static_cast<std::int32_t>(ld32(v))); break;
      case ColumnType::UInt: value = static_cast<Out>(ld32(v)); break;
      case ColumnType::Long:
      case ColumnType::ULong: value = static_cast<Out>(static_cast<std::int64_t>(ld64(v))); break;
      case ColumnType::Float: {
        auto const bits = ld32(v);
        float f;
        memcpy(&f, &bits, 4);
        value = static_cast<Out>(f);
        break;
      }
      case ColumnType::Double: {
        auto const bits = ld64(v);
        double d;
        memcpy(&d, &bits, 8);
        value = static_cast<Out>(d);
        break;
      }
      default: break;
    }
  }
  out[row] = value;
}

// Value lengths (0 for NULL) into sizes[0, rows); sizes[rows] = 0 so the
// exclusive scan's last entry is the total.
__global__ void length_kernel(std::uint64_t const* position, std::uint32_t const* length,
                              std::uint64_t rows, std::int64_t* sizes,
                              ::cudf::bitmask_type* mask, unsigned long long* nulls) {
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  auto const at = row < rows ? position[row] : kAbsent;
  publish_validity(mask, row, rows, at != kAbsent, nulls);
  if (row < rows) sizes[row] = at == kAbsent ? 0 : static_cast<std::int64_t>(length[row]);
  if (row == rows) sizes[rows] = 0;
}

// Rows' bytes, and with `narrow` set their Int32 offsets (rows + 1 threads).
__global__ void gather_kernel(std::uint8_t const* data, std::uint64_t const* position,
                              std::int64_t const* starts, std::uint64_t rows,
                              std::int32_t* narrow, char* chars) {
  auto const row = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row > rows) return;
  if (narrow != nullptr) narrow[row] = static_cast<std::int32_t>(starts[row]);
  if (row == rows || position[row] == kAbsent) return;
  auto const* source = data + position[row];
  auto* target = chars + starts[row];
  auto const count = starts[row + 1] - starts[row];
  for (std::int64_t i = 0; i < count; ++i) target[i] = static_cast<char>(source[i]);
}

::cudf::type_id output_type(ColumnType type) {
  switch (type) {
    case ColumnType::Bool: return ::cudf::type_id::BOOL8;
    case ColumnType::Byte:
    case ColumnType::UByte:
    case ColumnType::Short:
    case ColumnType::UShort:
    case ColumnType::Int: return ::cudf::type_id::INT32;
    case ColumnType::UInt:
    case ColumnType::Long:
    case ColumnType::ULong: return ::cudf::type_id::INT64;
    case ColumnType::Float:
    case ColumnType::Double: return ::cudf::type_id::FLOAT64;
    default: return ::cudf::type_id::STRING;
  }
}

template <class T>
rmm::device_buffer upload(std::vector<T> const& host, ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref resource) {
  rmm::device_buffer device{host.size() * sizeof(T), stream, resource};
  if (!host.empty())
    require_cuda(cudaMemcpyAsync(device.data(), host.data(), host.size() * sizeof(T),
                                 cudaMemcpyHostToDevice, stream.get()),
                 "FlatGeobuf property upload");
  return device;
}

}

std::vector<std::unique_ptr<::cudf::column>> read_properties(
    DeviceFeatures const& features, std::vector<Column> const& columns,
    std::vector<Projected> const& projected,
    std::vector<std::uint64_t> const& feature_index, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  auto const rows = features.rows;
  auto const k = projected.size();
  if (rows > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()) ||
      rows >= (std::uint64_t{1} << 39))
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "FlatGeobuf rows exceed the column row bound");
  if (feature_index.size() != rows)
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "FlatGeobuf feature ordinals");
  std::vector<std::uint8_t> types(columns.size());
  std::vector<std::int32_t> slots(columns.size(), -1);
  std::vector<std::uint8_t> nullable(k);
  for (std::size_t i = 0; i < columns.size(); ++i)
    types[i] = static_cast<std::uint8_t>(columns[i].type);
  for (std::size_t j = 0; j < k; ++j) {
    slots.at(projected[j].column) = static_cast<std::int32_t>(j);
    nullable[j] = columns[projected[j].column].nullable ? 1 : 0;
  }
  auto const d_types = upload(types, stream, resource);
  auto const d_slots = upload(slots, stream, resource);
  auto const d_nullable = upload(nullable, stream, resource);
  rmm::device_buffer position{k * rows * sizeof(std::uint64_t), stream, resource};
  rmm::device_buffer length{k * rows * sizeof(std::uint32_t), stream, resource};
  rmm::device_buffer error{sizeof(unsigned long long), stream, resource};
  if (position.size() != 0)
    require_cuda(cudaMemsetAsync(position.data(), 0xFF, position.size(), stream.get()),
                 "FlatGeobuf property positions");
  require_cuda(cudaMemsetAsync(error.data(), 0xFF, error.size(), stream.get()),
               "FlatGeobuf property status");
  if (rows != 0) {
    Locate const l{features,
                   static_cast<std::uint8_t const*>(d_types.data()),
                   static_cast<std::int32_t const*>(d_slots.data()),
                   static_cast<std::uint8_t const*>(d_nullable.data()),
                   static_cast<std::uint32_t>(columns.size()),
                   static_cast<std::uint32_t>(k),
                   static_cast<std::uint64_t*>(position.data()),
                   static_cast<std::uint32_t*>(length.data()),
                   static_cast<unsigned long long*>(error.data())};
    locate_kernel<<<grid(rows), kBlock, 0, stream.get()>>>(l);
    require_cuda(cudaGetLastError(), "FlatGeobuf property kernel launch");
  }
  unsigned long long key = 0;
  require_cuda(cudaMemcpyAsync(&key, error.data(), sizeof(key), cudaMemcpyDeviceToHost,
                               stream.get()),
               "FlatGeobuf property status download");
  require_cuda(cudaStreamSynchronize(stream.get()), "FlatGeobuf property decode");
  if (key != ~0ull) {
    auto const row = key >> 24;
    auto const column = static_cast<std::size_t>((key >> 8) & 0xFFFF);
    auto const code = static_cast<unsigned>(key & 0xFF);
    std::string message = "invalid FlatGeobuf feature " +
                          std::to_string(feature_index.at(row)) + " (selected row " +
                          std::to_string(row) + "): " + reason(code);
    if (code >= kColumnIndex && column < columns.size())
      message += " (column " + columns[column].name + ")";
    else if (code == kColumnIndex)
      message += " (index " + std::to_string(column) + ")";
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, message);
  }

  std::vector<std::unique_ptr<::cudf::column>> result;
  result.reserve(k);
  auto const n = static_cast<::cudf::size_type>(rows);
  auto const mask_bytes = ::cudf::bitmask_allocation_size_bytes(n);
  rmm::device_buffer counters{2 * sizeof(unsigned long long), stream, resource};
  for (std::size_t j = 0; j < k; ++j) {
    auto const type = columns[projected[j].column].type;
    auto const* pos = static_cast<std::uint64_t const*>(position.data()) + j * rows;
    auto const* len = static_cast<std::uint32_t const*>(length.data()) + j * rows;
    auto const id = output_type(type);
    rmm::device_buffer mask{mask_bytes, stream, resource};
    require_cuda(cudaMemsetAsync(mask.data(), 0, mask.size(), stream.get()),
                 "FlatGeobuf validity");
    require_cuda(cudaMemsetAsync(counters.data(), 0, counters.size(), stream.get()),
                 "FlatGeobuf null count");
    auto* bits = static_cast<::cudf::bitmask_type*>(mask.data());
    auto* nulls = static_cast<unsigned long long*>(counters.data());
    // Host copies of [nulls, total bytes].
    unsigned long long host[2] = {0, 0};
    if (id == ::cudf::type_id::STRING) {
      rmm::device_uvector<std::int64_t> sizes(rows + 1, stream, resource);
      rmm::device_uvector<std::int64_t> starts(rows + 1, stream, resource);
      length_kernel<<<grid(rows + 1), kBlock, 0, stream.get()>>>(pos, len, rows, sizes.data(),
                                                                 bits, nulls);
      require_cuda(cudaGetLastError(), "FlatGeobuf length kernel launch");
      std::size_t temp_bytes = 0;
      require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, sizes.data(),
                                                 starts.data(), rows + 1, stream.get()),
                   "FlatGeobuf offsets scan");
      rmm::device_buffer temp{temp_bytes, stream, resource};
      require_cuda(cub::DeviceScan::ExclusiveSum(temp.data(), temp_bytes, sizes.data(),
                                                 starts.data(), rows + 1, stream.get()),
                   "FlatGeobuf offsets scan");
      require_cuda(cudaMemcpyAsync(&host[1], starts.data() + rows, sizeof(std::int64_t),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "FlatGeobuf string total");
      require_cuda(cudaMemcpyAsync(&host[0], nulls, sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost, stream.get()),
                   "FlatGeobuf null count");
      require_cuda(cudaStreamSynchronize(stream.get()), "FlatGeobuf string sizes");
      rmm::device_buffer chars{static_cast<std::size_t>(host[1]), stream, resource};
      auto const* offsets64 = starts.data();
      auto offsets = text_offsets_column(starts, static_cast<std::int64_t>(host[1]), stream,
                                         resource);
      gather_kernel<<<grid(rows + 1), kBlock, 0, stream.get()>>>(
          features.data, pos, offsets64, rows, offsets.narrow, static_cast<char*>(chars.data()));
      require_cuda(cudaGetLastError(), "FlatGeobuf string kernel launch");
      auto const null_count = static_cast<::cudf::size_type>(host[0]);
      result.push_back(::cudf::make_strings_column(
          n, std::move(offsets.column), std::move(chars), null_count,
          null_count == 0 ? rmm::device_buffer{} : std::move(mask)));
      continue;
    }
    ::cudf::data_type const data_type{id};
    rmm::device_buffer values{rows * ::cudf::size_of(data_type), stream, resource};
    if (rows != 0) {
      auto const t = static_cast<std::uint8_t>(type);
      switch (id) {
        case ::cudf::type_id::BOOL8:
          fixed_kernel<<<grid(rows), kBlock, 0, stream.get()>>>(
              features.data, pos, rows, t, static_cast<bool*>(values.data()), bits, nulls);
          break;
        case ::cudf::type_id::INT32:
          fixed_kernel<<<grid(rows), kBlock, 0, stream.get()>>>(
              features.data, pos, rows, t, static_cast<std::int32_t*>(values.data()), bits,
              nulls);
          break;
        case ::cudf::type_id::INT64:
          fixed_kernel<<<grid(rows), kBlock, 0, stream.get()>>>(
              features.data, pos, rows, t, static_cast<std::int64_t*>(values.data()), bits,
              nulls);
          break;
        default:
          fixed_kernel<<<grid(rows), kBlock, 0, stream.get()>>>(
              features.data, pos, rows, t, static_cast<double*>(values.data()), bits, nulls);
          break;
      }
      require_cuda(cudaGetLastError(), "FlatGeobuf value kernel launch");
    }
    require_cuda(cudaMemcpyAsync(&host[0], nulls, sizeof(unsigned long long),
                                 cudaMemcpyDeviceToHost, stream.get()),
                 "FlatGeobuf null count");
    require_cuda(cudaStreamSynchronize(stream.get()), "FlatGeobuf values");
    auto const null_count = static_cast<::cudf::size_type>(host[0]);
    result.push_back(std::make_unique<::cudf::column>(
        data_type, n, std::move(values),
        null_count == 0 ? rmm::device_buffer{} : std::move(mask), null_count));
  }
  return result;
}

}
