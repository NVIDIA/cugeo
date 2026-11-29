// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "host_io.hpp"
#include <cassert>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::test::source_rows {
using cugeo::geometry::cudf::test::download;
inline cugeo_geometry_cudf_bytes bytes(std::string const& s) { return {s.empty() ? nullptr : reinterpret_cast<std::uint8_t const*>(s.data()), s.size()}; }
inline void check(cugeo_geometry_cudf_status status, cugeo_geometry_cudf_diagnostic const& diag) {
  if (status) throw std::runtime_error(std::to_string(status) + ": " + diag.message);
}
inline std::string hex(void const* p, std::size_t n) {
  std::string result;
  auto* data = static_cast<unsigned char const*>(p);
  for (std::size_t i=0;i<n;++i) { result += "0123456789abcdef"[data[i]>>4]; result += "0123456789abcdef"[data[i]&15]; }
  return result;
}
inline bool valid(std::vector<std::uint8_t> const& mask, std::uint64_t bit) {
  return mask.empty() || ((mask[bit/8] >> (bit%8)) & 1);
}
inline void cells(cugeo_geometry_cudf_table* table, std::uint64_t column) {
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  view.view_flags = CUGEO_GEOMETRY_CUDF_VIEW_ACCEPT_INT64_OFFSETS;
  auto diag = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  check(cugeo_geometry_cudf_table_borrow_column_cuda(table, column, &view, &diag), diag);
  assert(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(view.cuda.producer_handle)) == cudaSuccess);
  std::vector<std::uint8_t> mask;
  if (view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) mask=download(view.validity.data,view.validity.byte_length);
  else assert(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID);
  std::vector<std::uint8_t> data;
  std::vector<std::int64_t> offsets;
  bool variable=view.logical_type==CUGEO_GEOMETRY_CUDF_TYPE_TEXT || view.logical_type==CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
  if (variable) {
    assert(view.offset_width==4 || view.offset_width==8);
    auto raw=download(view.offsets,view.offsets_bytes);
    offsets.resize(view.row_count+1);
    for(std::size_t i=0;i<offsets.size();++i) {
      if(view.offset_width==8) std::memcpy(&offsets[i],raw.data()+8*i,8);
      else { std::int32_t n; std::memcpy(&n,raw.data()+4*i,4);offsets[i]=n; }
    }
    data=download(view.chars,view.chars_bytes);
  } else data=download(view.values,view.values_bytes);
  std::cout << "C " << column << ' ' << view.logical_type << ' ' << view.row_count << '\n';
  std::size_t width=view.logical_type==CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN?1:view.logical_type==CUGEO_GEOMETRY_CUDF_TYPE_INT32?4:8;
  for(std::uint64_t row=0;row<view.row_count;++row) {
    std::cout << "V " << column << ' ' << row << ' ';
    if(!valid(mask,view.validity.bit_offset+row)) std::cout << '-';
    else if(variable) std::cout << hex(data.data()+offsets[row],offsets[row+1]-offsets[row]);
    else std::cout << hex(data.data()+row*width,width);
    std::cout << '\n';
  }
}
}
