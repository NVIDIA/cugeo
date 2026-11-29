// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: host WKB writers, device column builders and host readback for the
// cudf-interop tests, written independently of the code under test.
// Does not own: any expected result; each test derives its own from its inputs.
#pragma once
#include "check.hpp"
#include <cugeo/geometry/cudf_interop/contracts/session_options.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <rmm/device_buffer.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace interop_test {
inline void check_runtime(cudaError_t error) {
  if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
inline cugeo::geometry::cudf_interop::session_options options(uint64_t device_bytes, uint64_t host_bytes,
                                                    uint64_t page_rows) {
  return {.profile = cugeo::geometry::cudf_interop::postgis, .device_bytes = device_bytes, .host_bytes = host_bytes,
          .page_rows = page_rows, .point_tile = 128, .work_per_launch = 4096};
}
// Fixture columns come from the process resource, never from a resource
// under test.
inline rmm::device_async_resource_ref fixture_resource() { return ::cudf::get_current_device_resource_ref(); }
// Initializes device 0's primary context and an empty pinned staging pool.
inline void init_device() {
  check_runtime(cudaSetDevice(0));
  check_runtime(cudaFree(nullptr));
  require(::cudf::config_default_pinned_memory_resource({size_t{0}}), "pinned fixture configuration");
}

// Little-endian ISO WKB writers.
inline void u32(std::string& out, uint32_t value) {
  for (int i = 0; i < 4; ++i) out.push_back(char((value >> (8 * i)) & 255));
}
inline void f64(std::string& out, double value) {
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  for (int i = 0; i < 8; ++i) out.push_back(char((bits >> (8 * i)) & 255));
}
inline std::string point(double x, double y) {
  std::string out(1, '\1');
  u32(out, 1); f64(out, x); f64(out, y);
  return out;
}
inline std::string point_z(double x, double y, double z) {
  std::string out(1, '\1');
  u32(out, 1001); f64(out, x); f64(out, y); f64(out, z);
  return out;
}
inline std::string line(std::vector<std::pair<double, double>> vertices) {
  std::string out(1, '\1');
  u32(out, 2); u32(out, uint32_t(vertices.size()));
  for (auto [x, y] : vertices) { f64(out, x); f64(out, y); }
  return out;
}
inline std::string polygon(std::vector<std::vector<std::pair<double, double>>> rings) {
  std::string out(1, '\1');
  u32(out, 3); u32(out, uint32_t(rings.size()));
  for (const auto& ring : rings) {
    u32(out, uint32_t(ring.size()));
    for (auto [x, y] : ring) { f64(out, x); f64(out, y); }
  }
  return out;
}
inline std::string multipolygon(const std::vector<std::string>& polygons) {
  std::string out(1, '\1');
  u32(out, 6); u32(out, uint32_t(polygons.size()));
  for (const auto& part : polygons) out += part;
  return out;
}
// The closed counter-clockwise ring of an axis-aligned box.
inline std::string box(double xmin, double ymin, double xmax, double ymax) {
  return polygon({{{xmin, ymin}, {xmax, ymin}, {xmax, ymax}, {xmin, ymax}, {xmin, ymin}}});
}

template <class T>
std::unique_ptr<::cudf::column> upload_numeric(const std::vector<T>& values, ::cudf::data_type type,
                                             cudaStream_t stream) {
  auto column = ::cudf::make_numeric_column(type, ::cudf::size_type(values.size()), ::cudf::mask_state::UNALLOCATED,
                                          stream, fixture_resource());
  if (!values.empty()) {
    check_runtime(cudaMemcpyAsync(column->mutable_view().head<void>(), values.data(), values.size() * sizeof(T),
                         cudaMemcpyHostToDevice, stream));
  }
  check_runtime(cudaStreamSynchronize(stream));
  return column;
}
// An Arrow validity bitmap, bit i set when valid[i], padded as cuDF allocates.
inline std::vector<uint8_t> bitmap(const std::vector<bool>& valid) {
  std::vector<uint8_t> bits(::cudf::bitmask_allocation_size_bytes(::cudf::size_type(valid.size())), 0);
  for (size_t i = 0; i < valid.size(); ++i)
    if (valid[i]) bits[i / 8] |= uint8_t(1u << (i % 8));
  return bits;
}
inline rmm::device_buffer upload_bitmap(const std::vector<bool>& valid, cudaStream_t stream) {
  const auto bits = bitmap(valid);
  rmm::device_buffer mask(bits.size(), stream, fixture_resource());
  check_runtime(cudaMemcpyAsync(mask.data(), bits.data(), bits.size(), cudaMemcpyHostToDevice, stream));
  check_runtime(cudaStreamSynchronize(stream));
  return mask;
}
inline ::cudf::size_type null_count(const std::vector<bool>& valid) {
  ::cudf::size_type nulls = 0;
  for (bool v : valid) nulls += !v;
  return nulls;
}
// A STRING column of the byte rows, with Int32 or Int64 offsets; a row whose
// valid entry is false is NULL (its bytes are still stored).
inline std::unique_ptr<::cudf::column> bytes(const std::vector<std::string>& rows, const std::vector<bool>& valid,
                                           bool wide, cudaStream_t stream) {
  std::string payload;
  std::vector<int64_t> offsets{0};
  for (const auto& row : rows) { payload += row; offsets.push_back(int64_t(payload.size())); }
  std::unique_ptr<::cudf::column> offset_column;
  if (wide) {
    offset_column = upload_numeric(offsets, ::cudf::data_type{::cudf::type_id::INT64}, stream);
  } else {
    offset_column = upload_numeric(std::vector<int32_t>(offsets.begin(), offsets.end()),
                                   ::cudf::data_type{::cudf::type_id::INT32}, stream);
  }
  rmm::device_buffer chars(payload.size(), stream, fixture_resource());
  if (!payload.empty())
    check_runtime(cudaMemcpyAsync(chars.data(), payload.data(), payload.size(), cudaMemcpyHostToDevice, stream));
  check_runtime(cudaStreamSynchronize(stream));
  return ::cudf::make_strings_column(::cudf::size_type(rows.size()), std::move(offset_column), std::move(chars),
                                   null_count(valid), upload_bitmap(valid, stream));
}

// A hand-built STRING or binary LIST view whose offsets child is a slice that
// starts `lead` entries into its allocation, so the child's own offset is
// `lead`. The entries before it are decoys no row may read. offsets holds the
// rows' true offsets, from the first row to the end.
struct child_offset_column {
  std::unique_ptr<::cudf::column> allocation;
  std::unique_ptr<::cudf::column> bytes_child;
  rmm::device_buffer chars;
  rmm::device_buffer mask;
  std::vector<int64_t> offsets;
  ::cudf::column_view view;
};
inline child_offset_column with_child_offset(const std::vector<std::string>& rows, const std::vector<bool>& valid,
                                             bool wide, bool list, ::cudf::size_type lead, cudaStream_t stream) {
  child_offset_column out;
  std::string payload;
  out.offsets.push_back(0);
  for (const auto& row : rows) { payload += row; out.offsets.push_back(int64_t(payload.size())); }
  std::vector<int64_t> all;
  for (::cudf::size_type i = 0; i < lead; ++i) all.push_back(900000 + i);
  all.insert(all.end(), out.offsets.begin(), out.offsets.end());
  if (wide) {
    out.allocation = upload_numeric(all, ::cudf::data_type{::cudf::type_id::INT64}, stream);
  } else {
    out.allocation = upload_numeric(std::vector<int32_t>(all.begin(), all.end()),
                                    ::cudf::data_type{::cudf::type_id::INT32}, stream);
  }
  const auto size = ::cudf::size_type(rows.size());
  const auto offsets = ::cudf::slice(out.allocation->view(), {lead, lead + size + 1})[0];
  out.mask = upload_bitmap(valid, stream);
  const auto mask = static_cast<const ::cudf::bitmask_type*>(out.mask.data());
  if (list) {
    out.bytes_child = upload_numeric(std::vector<uint8_t>(payload.begin(), payload.end()),
                                     ::cudf::data_type{::cudf::type_id::UINT8}, stream);
    out.view = ::cudf::column_view{::cudf::data_type{::cudf::type_id::LIST}, size, nullptr, mask, null_count(valid), 0,
                                 {offsets, out.bytes_child->view()}};
  } else {
    out.chars = rmm::device_buffer(payload.size(), stream, fixture_resource());
    check_runtime(cudaMemcpyAsync(out.chars.data(), payload.data(), payload.size(), cudaMemcpyHostToDevice, stream));
    check_runtime(cudaStreamSynchronize(stream));
    out.view = ::cudf::column_view{::cudf::data_type{::cudf::type_id::STRING}, size, out.chars.data(), mask,
                                 null_count(valid), 0, {offsets}};
  }
  return out;
}

// Host copy of a column's validity: row i of the view, after its offset.
inline std::vector<bool> validity(::cudf::column_view column, cudaStream_t stream) {
  std::vector<bool> valid(size_t(column.size()), true);
  if (!column.nullable() || column.size() == 0) return valid;
  const auto end = size_t(column.offset() + column.size());
  std::vector<uint8_t> bits((end + 7) / 8);
  check_runtime(cudaMemcpyAsync(bits.data(), column.null_mask(), bits.size(), cudaMemcpyDeviceToHost, stream));
  check_runtime(cudaStreamSynchronize(stream));
  for (size_t i = 0; i < valid.size(); ++i) {
    const auto bit = size_t(column.offset()) + i;
    valid[i] = (bits[bit / 8] >> (bit % 8)) & 1;
  }
  return valid;
}
// Host rows of a STRING column view; NULL rows are nullopt.
inline std::vector<std::optional<std::string>> strings(::cudf::column_view column, cudaStream_t stream) {
  std::vector<std::optional<std::string>> rows(size_t(column.size()));
  if (column.size() == 0) return rows;
  ::cudf::strings_column_view view(column);
  const auto offsets = view.offsets();
  const bool wide = offsets.type().id() == ::cudf::type_id::INT64;
  std::vector<int64_t> host(size_t(column.size()) + 1);
  if (wide) {
    check_runtime(cudaMemcpyAsync(host.data(), offsets.head<int64_t>() + column.offset(), host.size() * 8,
                         cudaMemcpyDeviceToHost, stream));
  } else {
    std::vector<int32_t> narrow(host.size());
    check_runtime(cudaMemcpyAsync(narrow.data(), offsets.head<int32_t>() + column.offset(), narrow.size() * 4,
                         cudaMemcpyDeviceToHost, stream));
    check_runtime(cudaStreamSynchronize(stream));
    host.assign(narrow.begin(), narrow.end());
  }
  check_runtime(cudaStreamSynchronize(stream));
  std::string chars(size_t(host.back() - host.front()), '\0');
  if (!chars.empty()) {
    check_runtime(cudaMemcpyAsync(chars.data(), view.chars_begin(stream) + host.front(), chars.size(),
                         cudaMemcpyDeviceToHost, stream));
  }
  check_runtime(cudaStreamSynchronize(stream));
  const auto valid = validity(column, stream);
  for (size_t i = 0; i < rows.size(); ++i) {
    if (valid[i]) rows[i] = chars.substr(size_t(host[i] - host.front()), size_t(host[i + 1] - host[i]));
  }
  return rows;
}
// Host rows of a fixed-width column view; NULL rows are nullopt.
template <class T>
std::vector<std::optional<T>> values(::cudf::column_view column, cudaStream_t stream) {
  std::vector<T> host(size_t(column.size()));
  if (!host.empty()) {
    check_runtime(cudaMemcpyAsync(host.data(), column.head<T>() + column.offset(), host.size() * sizeof(T),
                         cudaMemcpyDeviceToHost, stream));
  }
  check_runtime(cudaStreamSynchronize(stream));
  const auto valid = validity(column, stream);
  std::vector<std::optional<T>> rows(host.size());
  for (size_t i = 0; i < rows.size(); ++i)
    if (valid[i]) rows[i] = host[i];
  return rows;
}
} // namespace interop_test
