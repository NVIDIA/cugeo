// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "geopackage_decode.hpp"
#include "decode_rejections.hpp"
#include "native_context_state.hpp"
#include "cuda_failure.hpp"
#include "kvikio_setup.hpp"
#include "spatial_status.hpp"
#include "text_offsets.hpp"
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <kvikio/defaults.hpp>
#include <kvikio/file_handle.hpp>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <set>

namespace cugeo::geometry::cudf::gpkg {
namespace {
using namespace cugeo::geometry::cudf::detail;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
void check(cudaError_t status) { require_cuda(status, "GeoPackage device decode"); }
struct Buffer {
  rmm::device_buffer storage;
  void* data;
  std::size_t bytes;
  Buffer(std::size_t size, ::cuda::stream_ref stream, rmm::device_async_resource_ref resource)
      : storage(size, stream, resource), data(storage.data()), bytes(size) {}
  template<class T> T* as() { return static_cast<T*>(data); }
};
struct Launch {
  int min_grid{}, threads{};
  unsigned blocks(std::size_t count, bool warp = false) const {
    auto width = warp ? threads / 32 : threads;
    return (count + width - 1) / width;
  }
};
template<class Kernel> Launch launch_for(Kernel kernel) {
  Launch launch;
  check(cudaOccupancyMaxPotentialBlockSize(&launch.min_grid, &launch.threads, kernel));
  return launch;
}
struct Feedback { std::uint64_t bytes; unsigned invalid, nulls; };
struct Cell { std::uint64_t offset{}, bytes{}, value{}, type{}; };
struct Geometry { std::uint64_t offset{}, bytes{}; unsigned empty{}; };
struct Cursor {
  std::uint8_t const* data;
  std::uint64_t at{}, end;
  bool good{true};
  __device__ std::uint64_t integer(unsigned n, bool little = false) {
    if (at > end || n > end - at) { good = false; return 0; }
    std::uint64_t result{};
    for (unsigned i = 0; i < n; ++i) {
      auto b = data[at++];
      if (little) result |= std::uint64_t(b) << (8 * i);
      else result = result * 256 + b;
    }
    return result;
  }
  __device__ std::uint64_t varint() {
    std::uint64_t value{};
    for (unsigned i = 0; i < 9; ++i) {
      auto b = integer(1);
      if (i == 8) return (value << 8) | b;
      value = (value << 7) | (b & 127);
      if (!(b & 128)) return value;
    }
    good = false;
    return 0;
  }
};
enum class GeometryStatus { decoded, malformed, unsupported, source_invalid };
__device__ GeometryStatus geometry_header(std::uint8_t const* payload, Cell cell, int srid, Geometry& geom) {
  if (cell.type != 4) return GeometryStatus::source_invalid;
  if (cell.bytes < 8) return GeometryStatus::malformed;
  Cursor value{payload, cell.offset, cell.offset + cell.bytes};
  if (value.integer(1) != 'G' || value.integer(1) != 'P' || value.integer(1) != 0)
    return GeometryStatus::malformed;
  auto flags = value.integer(1);
  auto envelope = (flags >> 1) & 7;
  auto code = static_cast<std::int32_t>(value.integer(4, flags & 1));
  if ((flags & 0xc0) || envelope > 4) return GeometryStatus::malformed;
  if (code != srid) return GeometryStatus::source_invalid;
  auto envelope_values = envelope == 0 ? 0 : envelope == 1 ? 4 : envelope == 4 ? 8 : 6;
  auto skip = 8 + envelope_values * 8;
  bool extended = flags & 0x20;
  if (cell.bytes < skip + (extended ? 4 : 5)) return GeometryStatus::malformed;
  Geometry parsed{cell.offset + skip, cell.bytes - skip, unsigned((flags >> 4) & 1)};
  if (parsed.empty) {
    for (int i = 0; i < envelope_values; ++i)
      if (!isnan(__longlong_as_double(value.integer(8, flags & 1)))) return GeometryStatus::malformed;
  }
  if (extended) return GeometryStatus::unsupported;
  auto order = payload[parsed.offset];
  Cursor wkb{payload, parsed.offset + 1, parsed.offset + parsed.bytes};
  auto type = wkb.integer(4, order);
  auto family = type % 1000, axes = type / 1000;
  if (order > 1 || axes > 3 || family < 1 || family > 17) return GeometryStatus::malformed;
  if (envelope > 1 || axes || family > 6) return GeometryStatus::unsupported;
  geom = parsed;
  return GeometryStatus::decoded;
}
// A warp gathers each variable-length SQLite fragment; fragments have disjoint
// destinations in the one row allocation, including overflow continuations.
__global__ void reconstruct(std::uint8_t const* pages, Piece const* pieces, std::size_t count, std::uint8_t* rows) {
  auto index = std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (index >= count) return;
  auto piece = pieces[index];
  for (std::uint64_t i = threadIdx.x % 32; i < piece.bytes; i += 32) rows[piece.destination + i] = pages[piece.source + i];
}
__global__ void decode(std::uint8_t const* payload, Row const* rows, std::size_t count, unsigned fields,
                       int primary, int geometry, int srid, unsigned const* types, Cell* cells, Geometry* geometries,
                       std::uint64_t* sizes, unsigned* validity, unsigned* errors, bool admit, std::uint8_t* rejected) {
  auto row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  auto record = rows[row];
  Cursor header{payload + record.offset, 0, record.bytes};
  auto header_bytes = header.varint();
  bool good = header.good && header_bytes >= header.at && header_bytes <= record.bytes;
  header.end = good ? header_bytes : 0;
  std::uint64_t body = header_bytes;
  bool omitted{}, unsupported{};
  Geometry geom{};
  rejected[row] = 0;
  for (unsigned field = 0; field < fields && good; ++field) {
    if (header.at >= header.end) { omitted = true; break; }
    auto tag = header.varint();
    std::uint64_t size = tag < 5 ? tag : tag == 5 ? 6 : tag < 8 ? 8 : tag < 12 ? 0 : (tag - 12) / 2;
    good = header.good && tag != 10 && tag != 11 && body <= record.bytes && size <= record.bytes - body;
    if (!good) break;
    Cell cell{record.offset + body, size, 0, 0};
    Cursor value{payload + record.offset, body, body + size};
    if (int(field) == primary) {
      if (tag != 0) { good = false; break; }
      cell.type = 1; cell.value = static_cast<std::uint64_t>(record.id);
    } else if (tag > 0 && tag < 10) {
      cell.type = tag == 7 ? 2 : 1;
      cell.value = size ? value.integer(size) : tag - 8;
      if (tag < 7 && size < 8 && size && (cell.value & (1ull << (size * 8 - 1)))) cell.value |= ~0ull << (size * 8);
    } else if (tag >= 12) cell.type = tag % 2 ? 3 : 4;
    if (types[field] == 2 && cell.type == 1) {
      cell.type = 2;
      cell.value = __double_as_longlong(static_cast<double>(static_cast<std::int64_t>(cell.value)));
    }
    if (int(field) == geometry && tag) {
      auto status = geometry_header(payload, cell, srid, geom);
      if (status == GeometryStatus::source_invalid || (!admit && status == GeometryStatus::malformed)) { good = false; break; }
      unsupported = status == GeometryStatus::unsupported;
      rejected[row] = status == GeometryStatus::malformed;
      if (status == GeometryStatus::decoded) atomicOr(validity + row / 32, 1u << (row % 32));
    }
    cells[row * fields + field] = cell;
    body += size;
  }
  good = good && body == record.bytes && header.at == header.end;
  geometries[row] = geom;
  sizes[row] = good ? geom.bytes : 0;
  errors[row] = !good ? 2 : omitted || unsupported ? 1 : 0;
}
__global__ void validate_empty(Geometry const* geometries, cugeo_geometry_cuda_row_state const* states,
    std::uint8_t const* statuses, std::size_t count, unsigned* errors, std::uint8_t* rejected,
    unsigned* validity, bool admit) {
  auto row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= count) return;
  auto invalid = statuses[row] >= CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE ||
      (states[row] != CUGEO_GEOMETRY_CUDA_NULL && bool(geometries[row].empty) != (states[row] == CUGEO_GEOMETRY_CUDA_EMPTY));
  rejected[row] |= invalid;
  if (invalid) atomicAnd(validity + row / 32, ~(1u << (row % 32)));
  errors[row] = invalid && !admit;
}
__global__ void gather_wkb(std::uint8_t const* records, Geometry const* geometry, std::uint64_t const* offsets,
                           std::size_t count, std::uint8_t* output) {
  auto row = std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= count) return;
  for (std::uint64_t i = threadIdx.x % 32; i < geometry[row].bytes; i += 32)
    output[offsets[row] + i] = records[geometry[row].offset + i];
}

__global__ void attribute(Cell const* cells, std::size_t n, unsigned fields, unsigned field,
                          unsigned expected, void* values, std::int64_t* lengths,
                          unsigned* mask, unsigned* error) {
  auto row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n) return;
  auto cell = cells[row * fields + field];
  if (lengths) lengths[row] = 0;
  if (!cell.type) {
    if (values) static_cast<std::uint64_t*>(values)[row] = 0;
    return;
  }
  if (cell.type != expected) { atomicMax(error, 1u); return; }
  atomicOr(mask + row / 32, 1u << (row % 32));
  if (lengths) lengths[row] = cell.bytes;
  else static_cast<std::uint64_t*>(values)[row] = cell.value;
}
struct NullCount {
  Cell const* cells;
  unsigned fields, field;
  __device__ unsigned operator()(std::size_t row) const { return cells[row * fields + field].type == 0; }
};
__device__ bool invalid_text_byte(std::uint8_t const* bytes, std::uint64_t size, std::uint64_t at) {
  auto c = bytes[at];
  if (!c) return true;
  if (c < 128) return false;
  auto lead = at;
  while (lead && at - lead < 3 && (bytes[lead] & 0xc0) == 0x80) --lead;
  auto first = bytes[lead];
  unsigned width = first >= 0xc2 && first <= 0xdf ? 2 : first >= 0xe0 && first <= 0xef ? 3 : first >= 0xf0 && first <= 0xf4 ? 4 : 0;
  if (!width || at - lead >= width || width > size - lead) return true;
  if (lead != at) return false;
  unsigned scalar = first & (width == 2 ? 31 : width == 3 ? 15 : 7);
  for (unsigned i = 1; i < width; ++i) {
    auto next = bytes[lead + i];
    if ((next & 0xc0) != 0x80) return true;
    scalar = (scalar << 6) | (next & 63);
  }
  return (width == 3 && scalar < 0x800) || (width == 4 && scalar < 0x10000) ||
      (scalar >= 0xd800 && scalar <= 0xdfff) || scalar > 0x10ffff;
}
__global__ void gather_attribute(std::uint8_t const* payload, Cell const* cells, std::size_t n,
    unsigned fields, unsigned field, std::int64_t const* offsets, std::int32_t* narrow, std::uint8_t* chars, bool text, unsigned* error) {
  auto row = std::size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (row > n) return;
  if (narrow && threadIdx.x % 32 == 0) narrow[row] = offsets[row];
  if (row == n) return;
  auto cell = cells[row * fields + field];
  for (std::uint64_t i = threadIdx.x % 32; i < static_cast<std::uint64_t>(offsets[row + 1] - offsets[row]); i += 32) {
    chars[offsets[row] + i] = payload[cell.offset + i];
    if (text && invalid_text_byte(payload + cell.offset, cell.bytes, i)) atomicMax(error, 2u);
  }
}
struct PendingReads {
  std::vector<std::future<std::size_t>> values;
  ~PendingReads() { for (auto& value : values) if (value.valid()) value.wait(); }
};
}
Decoded read(cugeo_geometry_cudf_context& context, cugeo::geometry::cudf::detail::NativeContextState& native, File& file, Plan const& plan,
             std::uint64_t first, std::uint64_t count, std::span<unsigned const> fields,
             unsigned kind, cugeo_geometry_cuda_geometry_identity const* identity, bool admit,
             cugeo::geometry::cudf::detail::PendingRejections& rejections) {
  using namespace cugeo::geometry::cudf::detail;
  auto start = Clock::now();
  file.unchanged();
  if (count >= INT32_MAX || plan.names.size() > UINT32_MAX)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoPackage column extent");
  auto stream = ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(native.execution_stream())};
  auto resource = native.input_resource();
  auto buffer = [&](std::size_t size) { return Buffer(size, stream, resource); };
  auto upload = [&](Buffer& to, void const* from) {
    if (to.bytes) check(cudaMemcpyAsync(to.data, from, to.bytes, cudaMemcpyHostToDevice, stream.get()));
  };
  auto download = [&](void* to, void const* from, std::size_t bytes) {
    if (bytes) check(cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, stream.get()));
    check(cudaStreamSynchronize(stream.get()));
  };
  std::vector<Row> selected;
  std::vector<Piece> fragments;
  std::vector<std::uint32_t> selected_pages;
  auto begin = count ? plan.rows[first].offset : 0;
  auto end = count ? plan.rows[first + count - 1].offset + plan.rows[first + count - 1].bytes : begin;
  for (auto row : std::span(plan.rows).subspan(first, count)) { row.offset -= begin; selected.push_back(row); }
  std::set<std::uint32_t> pages_needed;
  for (auto piece : plan.pieces) if (piece.destination >= begin && piece.destination < end) {
    pages_needed.insert(plan.pages[piece.source / plan.page_size]); fragments.push_back(piece);
  }
  selected_pages.assign(pages_needed.begin(), pages_needed.end());
  for (auto& piece : fragments) {
    auto physical = plan.pages[piece.source / plan.page_size];
    auto index = std::lower_bound(selected_pages.begin(), selected_pages.end(), physical) - selected_pages.begin();
    piece.source = index * plan.page_size + piece.source % plan.page_size; piece.destination -= begin;
  }
  Decoded result;
  std::unique_ptr<rmm::device_buffer> rejection_summary;
  auto payload_bytes = end - begin;
  auto pages = buffer(selected_pages.size() * std::uint64_t(plan.page_size));
  auto pieces = buffer(fragments.size() * sizeof(Piece));
  auto records = buffer(payload_bytes);
  auto rows = buffer(count * sizeof(Row));
  auto types = buffer(plan.types.size() * sizeof(unsigned));
  if (count && plan.names.size() > SIZE_MAX / sizeof(Cell) / count)
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoPackage cell extent");
  auto cells = buffer(count * plan.names.size() * sizeof(Cell));
  auto geometries = buffer(count * sizeof(Geometry));
  auto sizes = buffer((count + 1) * sizeof(std::uint64_t));
  auto offsets = buffer((count + 1) * sizeof(std::uint64_t));
  auto validity = buffer(((count + 31) / 32) * 4);
  auto errors = buffer(count * sizeof(unsigned));
  auto rejected = std::make_unique<rmm::device_buffer>(count, stream, resource);
  auto statuses = buffer(count);
  auto feedback_buffer = buffer(sizeof(Feedback));
  Feedback feedback{};
  std::size_t scan_bytes{}, reduce_bytes{}, null_bytes{}, attribute_scan_bytes{};
  check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, sizes.as<std::uint64_t>(), offsets.as<std::uint64_t>(), count + 1, stream.get()));
  if (count) check(cub::DeviceReduce::Max(nullptr, reduce_bytes, errors.as<unsigned>(), &feedback_buffer.as<Feedback>()->invalid, count, stream.get()));
  if (!fields.empty()) {
    auto nulls = thrust::make_transform_iterator(thrust::make_counting_iterator(std::size_t{}),
        NullCount{cells.as<Cell>(), static_cast<unsigned>(plan.names.size()), fields.front()});
    if (count) check(cub::DeviceReduce::Sum(nullptr, null_bytes, nulls, &feedback_buffer.as<Feedback>()->nulls, count, stream.get()));
    check(cub::DeviceScan::ExclusiveSum(nullptr, attribute_scan_bytes, sizes.as<std::int64_t>(),
        static_cast<std::int64_t*>(nullptr), count + 1, stream.get()));
  }
  auto scratch = buffer(std::max({scan_bytes, reduce_bytes, null_bytes, attribute_scan_bytes}));
  auto reconstruct_launch = launch_for(reconstruct), decode_launch = launch_for(decode), gather_launch = launch_for(gather_wkb);
  auto attribute_launch = launch_for(attribute), copy_launch = launch_for(gather_attribute), empty_launch = launch_for(validate_empty);
  double planning_ms = ms(start);
  bool staged{};
  auto io_start = Clock::now();
  try {
    upload(types, plan.types.data()); upload(pieces, fragments.data()); upload(rows, selected.data());
    check(cudaMemsetAsync(sizes.data, 0, sizes.bytes, stream.get()));
    if (validity.bytes) check(cudaMemsetAsync(validity.data, 0, validity.bytes, stream.get()));
    check(cudaMemsetAsync(feedback_buffer.data, 0, feedback_buffer.bytes, stream.get()));
    // KvikIO workers use their own streams; retire stream-ordered allocations before dispatch.
    check(cudaStreamSynchronize(stream.get()));
    configure_kvikio_once(native);
    kvikio::FileHandle input("/proc/self/fd/" + std::to_string(file.descriptor()), "r");
    staged = input.get_compat_mode_manager().is_compat_mode_preferred();
    PendingReads pending;
    std::vector<std::size_t> requested;
    pending.values.reserve(selected_pages.size()); requested.reserve(selected_pages.size());
    for (std::size_t i = 0; i < selected_pages.size();) {
      auto last = i + 1;
      auto batch = std::max<std::size_t>(1, kvikio::defaults::task_size() / plan.page_size);
      while (last < selected_pages.size() && last - i < batch && selected_pages[last] == selected_pages[last - 1] + 1) ++last;
      auto bytes = (last - i) * plan.page_size;
      pending.values.push_back(input.pread(pages.as<std::uint8_t>() + i * plan.page_size, bytes, std::uint64_t(selected_pages[i]) * plan.page_size));
      requested.push_back(bytes); i = last;
    }
    for (std::size_t i = 0; i < pending.values.size(); ++i)
      if (pending.values[i].get() != requested[i]) throw Error(Fault::invalid, "short GeoPackage device read");
    file.unchanged();
  } catch (...) { check(cudaStreamSynchronize(stream.get())); throw; }
  double io_ms = ms(io_start);
  auto decode_start = Clock::now();
  if (!fragments.empty()) reconstruct<<<reconstruct_launch.blocks(fragments.size(), true), reconstruct_launch.threads, 0, stream.get()>>>(pages.as<std::uint8_t>(), pieces.as<Piece>(), fragments.size(), records.as<std::uint8_t>());
  check(cudaGetLastError());
  if (count) decode<<<decode_launch.blocks(count), decode_launch.threads, 0, stream.get()>>>(records.as<std::uint8_t>(), rows.as<Row>(), count, plan.names.size(), plan.primary_key, identity ? plan.geometry : -1, plan.srid, types.as<unsigned>(), cells.as<Cell>(), geometries.as<Geometry>(), sizes.as<std::uint64_t>(), validity.as<unsigned>(), errors.as<unsigned>(), admit, static_cast<std::uint8_t*>(rejected->data()));
  check(cudaGetLastError());
  check(cub::DeviceScan::ExclusiveSum(scratch.data, scan_bytes, sizes.as<std::uint64_t>(), offsets.as<std::uint64_t>(), count + 1, stream.get()));
  if (count) check(cub::DeviceReduce::Max(scratch.data, reduce_bytes, errors.as<unsigned>(), &feedback_buffer.as<Feedback>()->invalid, count, stream.get()));
  check(cudaMemcpyAsync(&feedback_buffer.as<Feedback>()->bytes, offsets.as<std::uint64_t>() + count, 8, cudaMemcpyDeviceToDevice, stream.get()));
  download(&feedback, feedback_buffer.data, sizeof(feedback));
  if (feedback.invalid) throw Error(feedback.invalid == 1 ? Fault::unsupported : Fault::invalid, "GeoPackage record or geometry header");
  auto const geometry_bytes = feedback.bytes;
  struct PendingColumn {
    unsigned type;
    rmm::device_buffer mask;
    std::unique_ptr<::cudf::column> column;
    rmm::device_uvector<std::int64_t> positions;
  };
  std::vector<PendingColumn> pending;
  pending.reserve(fields.size());
  auto column_status = buffer(fields.size() * sizeof(Feedback));
  std::vector<Feedback> host_columns(fields.size());
  if (column_status.bytes) check(cudaMemsetAsync(column_status.data, 0, column_status.bytes, stream.get()));
  bool text{};
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto field = fields[i], type = plan.types[field];
    if (!type) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoPackage demanded attribute type");
    bool variable = type >= 3;
    text = text || type == 3;
    pending.push_back({type, ::cudf::create_null_mask(count, ::cudf::mask_state::ALL_NULL, stream, resource),
        variable ? nullptr : ::cudf::make_fixed_width_column(::cudf::data_type{type == 1 ? ::cudf::type_id::INT64 : ::cudf::type_id::FLOAT64}, count, ::cudf::mask_state::UNALLOCATED, stream, resource),
        rmm::device_uvector<std::int64_t>(variable ? count + 1 : 0, stream, resource)});
    auto& state = pending.back();
    auto* status = column_status.as<Feedback>() + i;
    if (count) attribute<<<attribute_launch.blocks(count), attribute_launch.threads, 0, stream.get()>>>(cells.as<Cell>(), count, plan.names.size(), field, type,
        variable ? nullptr : state.column->mutable_view().head<std::uint64_t>(), variable ? sizes.as<std::int64_t>() : nullptr,
        static_cast<unsigned*>(state.mask.data()), &status->invalid);
    check(cudaGetLastError());
    if (variable) {
      check(cub::DeviceScan::ExclusiveSum(scratch.data, attribute_scan_bytes, sizes.as<std::int64_t>(), state.positions.data(), count + 1, stream.get()));
      check(cudaMemcpyAsync(&status->bytes, state.positions.data() + count, 8, cudaMemcpyDeviceToDevice, stream.get()));
    }
    if (count) {
      auto nulls = thrust::make_transform_iterator(thrust::make_counting_iterator(std::size_t{}),
          NullCount{cells.as<Cell>(), static_cast<unsigned>(plan.names.size()), field});
      check(cub::DeviceReduce::Sum(scratch.data, null_bytes, nulls, &status->nulls, count, stream.get()));
    }
  }
  if (!fields.empty()) download(host_columns.data(), column_status.data, column_status.bytes);
  for (std::size_t i = 0; i < fields.size(); ++i) {
    auto& state = pending[i];
    auto const status = host_columns[i];
    if (status.invalid) throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, "GeoPackage attribute storage type");
    if (state.type >= 3) {
      if (state.type == 4 && status.bytes > INT32_MAX) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoPackage binary child extent");
      rmm::device_buffer chars(status.bytes, stream, resource);
      TextOffsetsColumn offset_column;
      if (state.type == 4) {
        offset_column.column = ::cudf::make_fixed_width_column(::cudf::data_type{::cudf::type_id::INT32}, count + 1, ::cudf::mask_state::UNALLOCATED, stream, resource);
        offset_column.narrow = offset_column.column->mutable_view().data<std::int32_t>();
      } else offset_column = text_offsets_column(state.positions, status.bytes, stream, resource);
      auto wide = offset_column.narrow ? state.positions.data() : offset_column.column->view().data<std::int64_t>();
      gather_attribute<<<copy_launch.blocks(count + 1, true), copy_launch.threads, 0, stream.get()>>>(records.as<std::uint8_t>(), cells.as<Cell>(), count, plan.names.size(), fields[i], wide, offset_column.narrow, static_cast<std::uint8_t*>(chars.data()), state.type == 3, &column_status.as<Feedback>()[i].invalid);
      check(cudaGetLastError());
      if (state.type == 3) state.column = ::cudf::make_strings_column(count, std::move(offset_column.column), std::move(chars), status.nulls, std::move(state.mask));
      else {
        auto child = std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::UINT8}, status.bytes, std::move(chars), rmm::device_buffer{}, 0);
        state.column = ::cudf::make_lists_column(count, std::move(offset_column.column), std::move(child), status.nulls, std::move(state.mask));
      }
    } else state.column->set_null_mask(std::move(state.mask), status.nulls);
    result.columns.push_back(std::move(state.column));
  }
  if (text) {
    download(host_columns.data(), column_status.data, column_status.bytes);
    for (auto const status : host_columns)
      if (status.invalid) throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "GeoPackage invalid UTF-8 or U+0000 in SQL text");
  }
  if (identity) {
    auto wkb = buffer(geometry_bytes);
    if (count) gather_wkb<<<gather_launch.blocks(count, true), gather_launch.threads, 0, stream.get()>>>(records.as<std::uint8_t>(), geometries.as<Geometry>(), offsets.as<std::uint64_t>(), count, wkb.as<std::uint8_t>());
    check(cudaGetLastError());
    auto desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_column_desc);
    desc.kind = CUGEO_GEOMETRY_CUDA_ANY; desc.flags = CUGEO_GEOMETRY_CUDA_WKB_OFFSETS_INT64 | (admit ? CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED : 0);
    desc.declared_family_mask = 0;
    desc.rows = count; desc.payload_bytes = wkb.bytes; desc.payload = wkb.as<std::uint8_t>();
    desc.offsets = offsets.as<std::int32_t>(); desc.offsets_bytes = offsets.bytes;
    desc.validity = validity.as<std::uint8_t>(); desc.validity_bytes = validity.bytes;
    desc.validity_encoding = CUGEO_GEOMETRY_CUDA_WKB_VALIDITY_ARROW_BITMAP; desc.identity = *identity;
    desc.cuda_context = native.cuda_context(); desc.producer_stream = native.execution_stream(); desc.device_ordinal = native.device_ordinal();
    desc.row_status = statuses.as<std::uint8_t>(); desc.row_status_bytes = count;
    auto states = buffer(count * sizeof(cugeo_geometry_cuda_row_state));
    auto state_desc = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_states_desc); state_desc.row_states = states.as<cugeo_geometry_cuda_row_state>(); state_desc.row_states_bytes = states.bytes;
    auto report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report); desc.report = &report;
    auto diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    auto status = cugeo_geometry_cuda_geometry_wkb_states_device(native.spatial_context(), &desc, &state_desc, nullptr, &diag);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw StatusError(status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR ? CUGEO_GEOMETRY_CUDF_IO_ERROR : map_geometry_decode_status(status, identity->srid), diag.message);
    if (report.family_mask & CUGEO_GEOMETRY_CUDA_FAMILY_GEOMETRYCOLLECTION || report.axes_mask & ~CUGEO_GEOMETRY_CUDA_AXES_MASK_XY)
      throw Error(Fault::unsupported, "GeoPackage demanded geometry family or axes");
    if (report.family_mask & ~plan.families) throw Error(Fault::invalid, "GeoPackage declared geometry family mismatch");
    if (count) validate_empty<<<empty_launch.blocks(count), empty_launch.threads, 0, stream.get()>>>(geometries.as<Geometry>(), states.as<cugeo_geometry_cuda_row_state>(), statuses.as<std::uint8_t>(), count, errors.as<unsigned>(), static_cast<std::uint8_t*>(rejected->data()), validity.as<unsigned>(), admit);
    check(cudaGetLastError());
    if (count) check(cub::DeviceReduce::Max(scratch.data, reduce_bytes, errors.as<unsigned>(), &feedback_buffer.as<Feedback>()->invalid, count, stream.get()));
    else check(cudaMemsetAsync(&feedback_buffer.as<Feedback>()->invalid, 0, sizeof(unsigned), stream.get()));
    download(&feedback, feedback_buffer.data, sizeof(feedback));
    if (feedback.invalid) throw Error(Fault::invalid, "GeoPackage EMPTY flag disagrees with WKB");
    desc.kind = kind;
    desc.declared_family_mask = kind == CUGEO_GEOMETRY_CUDA_POINT ? CUGEO_GEOMETRY_CUDA_FAMILY_POINT : kind == CUGEO_GEOMETRY_CUDA_REGION ? plan.families & ~CUGEO_GEOMETRY_CUDA_FAMILY_POINT : plan.families;
    cugeo_geometry_cuda_geometry* raw{};
    status = cugeo_geometry_cuda_geometry_decode_wkb_device(native.spatial_context(), &desc, &raw, nullptr, &diag);
    result.geometry = Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release>{raw};
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw StatusError(status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR ? CUGEO_GEOMETRY_CUDF_IO_ERROR : map_geometry_decode_status(status, identity->srid), diag.message);
    status = cugeo_geometry_cuda_geometry_get_info(native.spatial_context(), raw, &result.info, &diag);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw StatusError(map_spatial_status(status), diag.message);
    if (admit) {
      if (count) validate_empty<<<empty_launch.blocks(count), empty_launch.threads, 0, stream.get()>>>(geometries.as<Geometry>(), states.as<cugeo_geometry_cuda_row_state>(), statuses.as<std::uint8_t>(), count, errors.as<unsigned>(), static_cast<std::uint8_t*>(rejected->data()), validity.as<unsigned>(), true);
      check(cudaGetLastError());
      rejection_summary = enqueue_rejected_rows(native, *rejected, count, 1, false, 0, stream);
    }
  }
  auto flagged = complete_rejected_rows(rejection_summary.get(), stream, true);
  file.unchanged();
  if (flagged.rows) rejections.hold(context, std::move(rejected), count, flagged, CUGEO_GEOMETRY_CUDF_IO_ERROR,
      "GeoPackage rowid " + std::to_string(selected[flagged.first_row].id) + ": malformed geometry BLOB, WKB or EMPTY flag");
  if (auto profile = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE"); profile && std::string(profile) == "1")
    std::cerr << "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"geopackage_read\",\"rows\":" << count
      << ",\"planning_ms\":" << planning_ms << ",\"io_ms\":" << io_ms << ",\"decode_ms\":" << ms(decode_start)
      << ",\"io_bytes\":" << pages.bytes << ",\"transport\":\"" << (staged ? "staged" : "GDS-requested-unverified") << "\"}\n";
  return result;
}
}
