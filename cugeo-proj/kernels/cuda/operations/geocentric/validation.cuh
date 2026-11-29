// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host validation of geocentric IO descriptors: unused columns, buffer
// overlap for exact and height-promoting profiles, and CUDA context binding.
#pragma once

#include "cugeo/proj/geocentric.h"
#include "../../common/abi_validation.cuh"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace {

using cugeo_proj_abi::bitmap_span;
using cugeo_proj_abi::buffer_span;
using cugeo_proj_abi::ByteSpan;
using cugeo_proj_abi::pointer_in_context;
using cugeo_proj_abi::same_layout;
using cugeo_proj_abi::spans_overlap;
using cugeo_proj_abi::status_span;

bool unused_buffer_ok(const cugeo_proj_buffer &buffer) {
  return buffer.abi_size == sizeof(cugeo_proj_buffer) && buffer.reserved == 0 &&
         buffer.data == nullptr && buffer.extent_bytes == 0 &&
         buffer.offset_bytes == 0 && buffer.stride_bytes == 0 &&
         buffer.count == 0;
}

bool overlap_ok(const cugeo_proj_geocentric_io_v1 &io, size_t count) {
  const cugeo_proj_buffer *inputs[] = {&io.x, &io.y, &io.z};
  const cugeo_proj_buffer *outputs[] = {&io.out_x, &io.out_y, &io.out_z};
  bool any_exact = false;
  bool all_exact = true;
  for (size_t input_index = 0; input_index < 3; ++input_index) {
    const bool exact = same_layout(*inputs[input_index], *outputs[input_index]);
    any_exact |= exact;
    all_exact &= exact;
    for (size_t output_index = 0; output_index < 3; ++output_index) {
      if (spans_overlap(buffer_span(*inputs[input_index], count),
                        buffer_span(*outputs[output_index], count)) &&
          !(input_index == output_index && exact)) {
        return false;
      }
    }
  }
  if (any_exact != all_exact) return false;
  for (size_t left = 0; left < 3; ++left) {
    for (size_t right = left + 1; right < 3; ++right) {
      if (spans_overlap(buffer_span(*outputs[left], count),
                        buffer_span(*outputs[right], count))) {
        return false;
      }
    }
  }
  const ByteSpan status = status_span(io.status, count);
  const ByteSpan input_validity = bitmap_span(io.input_validity, count);
  const ByteSpan output_validity = bitmap_span(io.output_validity, count);
  for (size_t index = 0; index < 3; ++index) {
    for (ByteSpan numeric : {buffer_span(*inputs[index], count),
                             buffer_span(*outputs[index], count)}) {
      if (spans_overlap(numeric, status) ||
          spans_overlap(numeric, input_validity) ||
          spans_overlap(numeric, output_validity)) {
        return false;
      }
    }
  }
  if (spans_overlap(status, input_validity) ||
      spans_overlap(status, output_validity)) {
    return false;
  }
  if (spans_overlap(input_validity, output_validity) &&
      (io.input_validity == nullptr || io.output_validity == nullptr ||
       io.input_validity->data != io.output_validity->data ||
       io.input_validity->bit_offset != io.output_validity->bit_offset)) {
    return false;
  }
  return true;
}

bool promotion_overlap_ok(const cugeo_proj_geocentric_io_v1 &io, size_t count) {
  const cugeo_proj_buffer *inputs[] = {&io.x, &io.y};
  const cugeo_proj_buffer *outputs[] = {&io.out_x, &io.out_y, &io.out_z};
  for (const cugeo_proj_buffer *input : inputs) {
    for (const cugeo_proj_buffer *output : outputs) {
      if (spans_overlap(buffer_span(*input, count),
                        buffer_span(*output, count))) {
        return false;
      }
    }
  }
  for (size_t left = 0; left < 3; ++left) {
    for (size_t right = left + 1; right < 3; ++right) {
      if (spans_overlap(buffer_span(*outputs[left], count),
                        buffer_span(*outputs[right], count))) {
        return false;
      }
    }
  }
  const ByteSpan status = status_span(io.status, count);
  const ByteSpan input_validity = bitmap_span(io.input_validity, count);
  const ByteSpan output_validity = bitmap_span(io.output_validity, count);
  for (const cugeo_proj_buffer *buffer :
       {&io.x, &io.y, &io.out_x, &io.out_y, &io.out_z}) {
    const ByteSpan numeric = buffer_span(*buffer, count);
    if (spans_overlap(numeric, status) ||
        spans_overlap(numeric, input_validity) ||
        spans_overlap(numeric, output_validity)) {
      return false;
    }
  }
  if (spans_overlap(status, input_validity) ||
      spans_overlap(status, output_validity)) {
    return false;
  }
  if (spans_overlap(input_validity, output_validity) &&
      (io.input_validity == nullptr || io.output_validity == nullptr ||
       io.input_validity->data != io.output_validity->data ||
       io.input_validity->bit_offset != io.output_validity->bit_offset)) {
    return false;
  }
  return true;
}

bool context_ok(const cugeo_proj_geocentric_io_v1 &io, uintptr_t context_value,
                uintptr_t stream_value, size_t count) {
  CUcontext expected = reinterpret_cast<CUcontext>(context_value);
  CUcontext current = nullptr;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || current != expected) {
    return false;
  }
  if (stream_value != 0) {
    CUcontext stream_context = nullptr;
    if (cuStreamGetCtx(reinterpret_cast<CUstream>(stream_value),
                       &stream_context) != CUDA_SUCCESS ||
        stream_context != expected) {
      return false;
    }
  }
  if (count == 0) return true;
  const void *pointers[] = {
      io.x.data,
      io.y.data,
      io.z.data,
      io.out_x.data,
      io.out_y.data,
      io.out_z.data,
      io.status.data,
      io.input_validity == nullptr ? nullptr : io.input_validity->data,
      io.output_validity == nullptr ? nullptr : io.output_validity->data,
  };
  for (const void *pointer : pointers) {
    if (!pointer_in_context(pointer, expected)) return false;
  }
  return true;
}

}  // namespace
