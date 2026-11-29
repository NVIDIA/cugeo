// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "filegdb_variable.hpp"

#include "cuda_failure.hpp"
#include "table_validity_kernels.hpp"
#include "text_offsets.hpp"

#include <cub/device/device_scan.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/detail/utf8.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <limits>

namespace cugeo::geometry::cudf::detail::filegdb {
namespace {
struct CountStatus final {
  std::int64_t total;
  unsigned long long error;
};
struct WriteStatus final {
  DeviceValidationStatus validation;
  unsigned long long contains_nul;
};
__device__ std::int64_t utf16(std::uint8_t const* data, std::uint32_t bytes,
                              char* output, bool* contains_nul = nullptr) {
  if (bytes % 2) return -1;
  std::int64_t size = 0;
  for (std::uint64_t at = 0; at < bytes; at += 2) {
    std::uint32_t scalar = data[at] | (std::uint32_t(data[at + 1]) << 8);
    if (scalar >= 0xd800 && scalar <= 0xdbff) {
      if (bytes - at < 4) return -1;
      auto const low = data[at + 2] | (std::uint32_t(data[at + 3]) << 8);
      if (low < 0xdc00 || low > 0xdfff) return -1;
      scalar = 0x10000 + ((scalar - 0xd800) << 10) + low - 0xdc00;
      at += 2;
    } else if (scalar >= 0xdc00 && scalar <= 0xdfff) {
      return -1;
    }
    if (scalar == 0 && contains_nul) *contains_nul = true;
    auto const encoded = ::cudf::strings::detail::codepoint_to_utf8(scalar);
    if (output) size += ::cudf::strings::detail::from_char_utf8(encoded, output + size);
    else size += ::cudf::strings::detail::bytes_in_char_utf8(encoded);
  }
  return size;
}
struct Count final {
  DeviceRecords input;
  ValueSpan const* spans;
  bool transcode, identifier;
  std::int64_t* lengths;
  ::cudf::bitmask_type* mask;
  unsigned long long* error;
  __device__ void operator()(std::uint64_t row) const {
    auto const value = spans[row];
    std::int64_t size = 0;
    if (value.valid) {
      size = identifier ? 38 : transcode ? utf16(input.data + value.offset, value.bytes, nullptr)
                                       : value.bytes;
      if (size < 0) {
        atomicMin(error, static_cast<unsigned long long>(row));
        size = 0;
      }
      atomicOr(mask + row / 32, ::cudf::bitmask_type{1} << (row % 32));
    }
    lengths[row] = size;
  }
};
struct Write final {
  DeviceRecords input;
  ValueSpan const* spans;
  bool transcode, identifier, binary;
  std::int64_t const* offsets;
  char* chars;
  std::int32_t* narrow;
  unsigned long long* contains_nul;
  __device__ void operator()(std::uint64_t row) const {
    if (narrow) narrow[row] = static_cast<std::int32_t>(offsets[row]);
    if (row == input.rows || !spans[row].valid) return;
    auto const value = spans[row];
    if (value.bytes == 0) return;
    auto const* source = input.data + value.offset;
    auto* output = chars + offsets[row];
    if (identifier) {
      constexpr unsigned order[]{3,2,1,0,5,4,7,6,8,9,10,11,12,13,14,15};
      constexpr char digits[] = "0123456789ABCDEF";
      unsigned at = 0;
      output[at++] = '{';
      for (unsigned i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) output[at++] = '-';
        auto const byte = source[order[i]];
        output[at++] = digits[byte >> 4];
        output[at++] = digits[byte & 15];
      }
      output[at] = '}';
    } else if (transcode) {
      bool nul = false;
      (void)utf16(source, value.bytes, output, &nul);
      if (nul) atomicExch(contains_nul, 1ull);
    } else {
      bool nul = false;
      for (std::uint64_t byte = 0; byte < value.bytes; ++byte) {
        output[byte] = source[byte];
        nul |= source[byte] == 0;
      }
      if (!binary && nul) atomicExch(contains_nul, 1ull);
    }
  }
};
struct Pending final {
  rmm::device_uvector<std::int64_t> lengths, offsets;
  rmm::device_buffer mask, scratch, chars;
  TextOffsetsColumn output;
  Pending(std::uint64_t rows, ::cuda::stream_ref stream,
          rmm::device_async_resource_ref resource)
      : lengths(rows + 1, stream, resource), offsets(rows + 1, stream, resource),
        mask(::cudf::create_null_mask(static_cast<::cudf::size_type>(rows),
                                   ::cudf::mask_state::ALL_NULL, stream, resource)),
        scratch(0, stream, resource), chars(0, stream, resource) {}
};
}

VariableColumns read_variables(DeviceRecords const& input,
    std::span<VariableRequest const> requests, bool strings_utf8,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  if (input.rows >= std::uint64_t(std::numeric_limits<::cudf::size_type>::max()))
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "FileGDB variable column offsets exceed libcudf extent");
  VariableColumns result;
  result.columns.reserve(requests.size());
  if (requests.empty()) return result;
  auto const rows = static_cast<::cudf::size_type>(input.rows);
  std::vector<Pending> pending;
  pending.reserve(requests.size());
  std::vector<CountStatus> counts(requests.size());
  std::vector<WriteStatus> written(requests.size());
  rmm::device_buffer count_status(counts.size() * sizeof(CountStatus), stream, resource);
  rmm::device_buffer write_status(written.size() * sizeof(WriteStatus), stream, resource);
  auto* device_counts = static_cast<CountStatus*>(count_status.data());
  auto* device_written = static_cast<WriteStatus*>(write_status.data());
  try {
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto const request = requests[i];
      pending.emplace_back(input.rows, stream, resource);
      auto& state = pending.back();
      std::size_t scratch_bytes = 0;
      require_cuda(cub::DeviceScan::ExclusiveSum(nullptr, scratch_bytes, state.lengths.data(),
          state.offsets.data(), rows + 1, stream.get()), "FileGDB variable scan size");
      state.scratch = rmm::device_buffer(scratch_bytes, stream, resource);
      require_cuda(cudaMemsetAsync(&device_counts[i].error, 0xff, sizeof(device_counts[i].error),
                                  stream.get()), "FileGDB Unicode status");
      require_cuda(cudaMemsetAsync(state.lengths.data() + rows, 0, sizeof(std::int64_t),
                                  stream.get()), "FileGDB scan sentinel");
      thrust::for_each_n(rmm::exec_policy_nosync(stream, resource),
          thrust::make_counting_iterator(std::uint64_t{}), input.rows,
          Count{input, request.spans, request.type == FieldType::String && !strings_utf8,
                request.type == FieldType::Guid || request.type == FieldType::GlobalID,
                state.lengths.data(), static_cast<::cudf::bitmask_type*>(state.mask.data()),
                &device_counts[i].error});
      require_cuda(cudaGetLastError(), "FileGDB variable count launch");
      require_cuda(cub::DeviceScan::ExclusiveSum(state.scratch.data(), scratch_bytes,
          state.lengths.data(), state.offsets.data(), rows + 1, stream.get()), "FileGDB variable scan");
      require_cuda(cudaMemcpyAsync(&device_counts[i].total, state.offsets.data() + rows,
          sizeof(std::int64_t), cudaMemcpyDeviceToDevice, stream.get()), "FileGDB variable total");
    }
    require_cuda(cudaMemcpyAsync(counts.data(), count_status.data(), count_status.size(),
        cudaMemcpyDeviceToHost, stream.get()), "FileGDB variable counts download");
    require_cuda(cudaStreamSynchronize(stream.get()), "FileGDB variable counts retire");
    for (std::size_t i = 0; i < requests.size(); ++i) {
      if (counts[i].error != ~0ull)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FileGDB malformed UTF-16 attribute");
      if (counts[i].total < 0 || (requests[i].type == FieldType::Binary &&
          counts[i].total > std::numeric_limits<::cudf::size_type>::max()))
        throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "FileGDB binary child exceeds libcudf extent");
    }
    require_cuda(cudaMemsetAsync(write_status.data(), 0, write_status.size(), stream.get()),
                 "FileGDB variable validation initialize");
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto const request = requests[i];
      auto const binary = request.type == FieldType::Binary;
      auto const total = counts[i].total;
      auto& state = pending[i];
      if (binary) {
        state.output.column = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::INT32},
            rows + 1, ::cudf::mask_state::UNALLOCATED, stream, resource);
        state.output.narrow = state.output.column->mutable_view().data<std::int32_t>();
      } else {
        state.output = text_offsets_column(state.offsets, total, stream, resource);
      }
      auto const* wide = state.output.narrow ? state.offsets.data()
          : state.output.column->view().data<std::int64_t>();
      state.chars = rmm::device_buffer(static_cast<std::size_t>(total), stream, resource);
      thrust::for_each_n(rmm::exec_policy_nosync(stream, resource),
          thrust::make_counting_iterator(std::uint64_t{}), input.rows + 1,
          Write{input, request.spans, request.type == FieldType::String && !strings_utf8,
                request.type == FieldType::Guid || request.type == FieldType::GlobalID,
                binary, wide, static_cast<char*>(state.chars.data()), state.output.narrow,
                &device_written[i].contains_nul});
      require_cuda(cudaGetLastError(), "FileGDB variable write launch");
      DeviceContentRequest validation{};
      validation.logical_type = binary ? CUGEO_GEOMETRY_CUDF_TYPE_BINARY : CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
      validation.validity_encoding = CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0;
      validation.row_count = input.rows;
      validation.validity = reinterpret_cast<std::uintptr_t>(state.mask.data());
      validation.text_offsets = reinterpret_cast<std::uintptr_t>(state.output.column->view().head());
      validation.text_offset_width = state.output.narrow ? 4 : 8;
      validation.text_chars = reinterpret_cast<std::uintptr_t>(state.chars.data());
      validation.text_chars_bytes = static_cast<std::uint64_t>(total);
      auto const status = launch_table_content_validation_kernel(validation,
          reinterpret_cast<CUdeviceptr>(&device_written[i].validation), stream);
      if (status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED) throw rmm::out_of_memory("FileGDB content validation");
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, "FileGDB content validation launch");
    }
    require_cuda(cudaMemcpyAsync(written.data(), write_status.data(), write_status.size(),
        cudaMemcpyDeviceToHost, stream.get()), "FileGDB variable validation download");
    require_cuda(cudaStreamSynchronize(stream.get()), "FileGDB variable writes retire");
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& state = pending[i];
      auto const& status = written[i];
      if (status.validation.content_error != kDeviceContentValid)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "FileGDB malformed variable attribute");
      result.text_contains_nul |= status.contains_nul != 0;
      auto const nulls = static_cast<::cudf::size_type>(status.validation.null_count);
      if (requests[i].type == FieldType::Binary) {
        auto child = std::make_unique<::cudf::column>(::cudf::data_type{::cudf::type_id::UINT8},
            static_cast<::cudf::size_type>(counts[i].total), std::move(state.chars), rmm::device_buffer{}, 0);
        result.columns.push_back(::cudf::make_lists_column(rows, std::move(state.output.column),
            std::move(child), nulls, std::move(state.mask)));
      } else {
        result.columns.push_back(::cudf::make_strings_column(rows, std::move(state.output.column),
            std::move(state.chars), nulls, std::move(state.mask)));
      }
    }
  } catch (...) {
    require_cuda(cudaStreamSynchronize(stream.get()), "FileGDB failed variable batch retire");
    throw;
  }
  return result;
}
}
