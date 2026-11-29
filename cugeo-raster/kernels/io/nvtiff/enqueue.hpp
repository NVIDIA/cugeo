// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Scalar validation, submission and scalar and batch enqueue.
// Part of nvtiff.cpp's translation unit; uses its decoder state,
// decode records and helpers.

namespace {

int validate_scalar_request(const DecoderState &state, size_t source_x,
                            size_t source_y, size_t source_width,
                            size_t source_height, void *destination,
                            size_t destination_extent, size_t width,
                            size_t height, size_t bands, size_t row_stride,
                            size_t pixel_stride, size_t band_stride,
                            uint32_t dtype, char *error,
                            size_t error_capacity) {
  if (destination == nullptr || width == 0 || height == 0 || bands == 0 ||
      bands > MAX_NUM_SAMPLES) {
    set_error(error, error_capacity, "nvTIFF decode arguments", 2);
    return 2;
  }
  const nvtiffImageInfo_t &info = state.info;
  const bool has_region = source_width != 0 || source_height != 0;
  const size_t expected_width = has_region ? source_width : info.image_width;
  const size_t expected_height = has_region ? source_height : info.image_height;
  const uint16_t expected_bits =
      dtype == 1 ? 8 : dtype == 2 ? 16 : dtype == 3 ? 32 : 0;
  const nvtiffSampleFormat_t expected_format =
      dtype == 3 ? NVTIFF_SAMPLEFORMAT_IEEEFP : NVTIFF_SAMPLEFORMAT_UINT;
  bool type_matches = expected_bits != 0;
  for (size_t band = 0; band < bands && type_matches; ++band)
    type_matches = info.bits_per_sample[band] == expected_bits &&
                   info.sample_format[band] == expected_format;
  NativeBatchRequest request{source_x,
                             source_y,
                             source_width,
                             source_height,
                             destination,
                             destination_extent,
                             width,
                             height,
                             bands,
                             row_stride,
                             pixel_stride,
                             band_stride,
                             dtype};
  size_t required = 0;
  size_t minimum_row = 0;
  const bool extent_valid =
      addressed_extent(request, expected_bits / 8, &required) &&
      required <= destination_extent &&
      checked_product(width, pixel_stride, &minimum_row);
  if (width != expected_width || height != expected_height ||
      bands != info.samples_per_pixel || !type_matches || !extent_valid ||
      pixel_stride != bands * (expected_bits / 8) || (bands > 1 && band_stride != expected_bits / 8) ||
      row_stride < minimum_row || source_x > info.image_width ||
      source_y > info.image_height || expected_width > info.image_width - source_x ||
      expected_height > info.image_height - source_y ||
      source_x > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      source_y > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
      (has_region &&
       (source_width > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        source_height > static_cast<size_t>(std::numeric_limits<uint32_t>::max())))) {
    set_error(error, error_capacity,
              "destination layout or source window does not match TIFF", 2);
    return 2;
  }
  return 0;
}

int discard_failed_submission(Decode *value, int result) {
  // SDK failures may leave queued work and allocator callbacks. No pending
  // owner can be returned, so prove the owned lane quiescent before release.
  if (cudaStreamSynchronize(value->state->stream) != cudaSuccess) std::abort();
  if (!observe_decode_completion(value)) std::abort();
  discard_completed(value);
  return result;
}

int submit_decode(Decode *value, nvtiffImage_t *images, cudaStream_t caller_stream, char *error,
                  size_t error_capacity, int *raw_status = nullptr) {
  cudaError_t cuda_status =
      cudaEventCreateWithFlags(&value->producer, cudaEventDisableTiming);
  if (cuda_status == cudaSuccess)
    cuda_status =
        cudaEventCreateWithFlags(&value->complete, cudaEventDisableTiming);
  if (cuda_status == cudaSuccess)
    cuda_status = cudaEventRecord(value->producer, caller_stream);
  if (cuda_status == cudaSuccess)
    cuda_status = cudaStreamWaitEvent(value->state->stream, value->producer, 0);
  if (cuda_status != cudaSuccess)
    return discard_failed_submission(value, cuda_error(
        error, error_capacity, "establish nvTIFF producer dependency", cuda_status));

  const nvtiffStatus_t status = nvtiffDecode(
      value->state->tiff, value->state->decoder, value->state->params,
      images, value->state->stream);
  if (status != NVTIFF_STATUS_SUCCESS)
    return discard_failed_submission(value, nvtiff_error(
        error, error_capacity, "nvtiffDecode", status, raw_status));

  value->submitted = true;
  cuda_status = cudaEventRecord(value->complete, value->state->stream);
  if (cuda_status == cudaSuccess)
    cuda_status = cudaStreamWaitEvent(caller_stream, value->complete, 0);
  if (cuda_status != cudaSuccess)
    return discard_failed_submission(value, cuda_error(
        error, error_capacity, "establish nvTIFF completion dependency", cuda_status));
  return 0;
}

int enqueue_decode(const std::shared_ptr<DecoderState> &state,
                   cudaStream_t caller_stream, bool prepared_lease, size_t source_x, size_t source_y,
                   size_t source_width, size_t source_height, void *destination,
                   size_t destination_extent, size_t width, size_t height,
                   size_t bands, size_t row_stride, size_t pixel_stride,
                   size_t band_stride, uint32_t dtype, size_t admitted_record_bytes,
                   void **output, char *error, size_t error_capacity) {
  if (error != nullptr && error_capacity != 0) error[0] = '\0';
  if (output == nullptr) {
    set_error(error, error_capacity, "nvTIFF output pointer", 2);
    return 2;
  }
  *output = nullptr;
  if (state == nullptr || !caller_context_matches(caller_stream)) {
    set_error(error, error_capacity, "nvTIFF decoder state", 2);
    return 2;
  }
  const int validation = validate_scalar_request(
      *state, source_x, source_y, source_width, source_height, destination,
      destination_extent, width, height, bands, row_stride, pixel_stride,
      band_stride, dtype, error, error_capacity);
  if (validation != 0) return validation;
  if (scalar_execution_record_bytes() > admitted_record_bytes) {
    set_error(error, error_capacity, "nvTIFF scalar descriptor records", kScalarRecordBudgetExceeded);
    return kScalarRecordBudgetExceeded;
  }
  if (prepared_lease) {
    bool expected = false;
    if (!state->leased.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel,
            std::memory_order_acquire)) {
      set_error(error, error_capacity,
                "nvTIFF prepared decoder already has a decode in flight", 2);
      return 2;
    }
  }
  auto *value = new (std::nothrow) Decode();
  if (value == nullptr) {
    if (prepared_lease)
      state->leased.store(false, std::memory_order_release);
    set_error(error, error_capacity, "allocate nvTIFF decode state", 5);
    return 5;
  }
  value->state = state;
  value->prepared_lease = prepared_lease;
  if (state->has_bounded_allocators() &&
      !state->begin_allocator_epoch(&value->allocator_generation)) {
    discard_completed(value);
    return kAllocatorGenerationExhausted;
  }
  const bool has_region = source_width != 0 || source_height != 0;
  value->scalar_region = nvtiffDecodeRegion_t{
      state->native_info.ifd_offset, static_cast<int32_t>(source_x), static_cast<int32_t>(source_y),
      static_cast<uint32_t>(source_width), static_cast<uint32_t>(source_height)};
  nvtiffStatus_t status = (has_region || state->native_info.ifd_offset != 0)
                              ? nvtiffDecodeParamsSetRegions(
                                    state->params, &value->scalar_region, 1)
                              : nvtiffDecodeParamsSetRegions(state->params,
                                                             nullptr, 0);
  if (status != NVTIFF_STATUS_SUCCESS) {
    const int result =
        nvtiff_error(error, error_capacity, "nvTIFF decoder setup", status);
    return discard_failed_submission(value, result);
  }
  value->scalar_destination = DestinationStorage{destination, row_stride};
  value->scalar_image = nvtiffImage_t{&value->scalar_destination.plane,
                                   &value->scalar_destination.pitch, 1};
  status = nvtiffDecodeCheckSupported(state->tiff, state->decoder, state->params,
                                      &value->scalar_image);
  if (status != NVTIFF_STATUS_SUCCESS) {
    const int result = nvtiff_error(error, error_capacity,
                                    "nvtiffDecodeCheckSupported", status);
    return discard_failed_submission(value, result);
  }
  const int result = submit_decode(value, &value->scalar_image, caller_stream, error, error_capacity);
  if (result != 0) return result;
  *output = value;
  return 0;
}

int enqueue_batch(const std::shared_ptr<DecoderState> &state,
                  cudaStream_t caller_stream, const NativeBatchRequest *requests, uint32_t request_count,
                  void **output, int *raw_status, char *error, size_t error_capacity) {
  if (error != nullptr && error_capacity != 0) error[0] = '\0';
  if (output == nullptr) {
    set_error(error, error_capacity, "nvTIFF batch output pointer", 2);
    return 2;
  }
  *output = nullptr;
  if (state == nullptr || !caller_context_matches(caller_stream) ||
      !state->has_native_info || requests == nullptr ||
      request_count == 0) {
    set_error(error, error_capacity, "nvTIFF batch arguments", 2);
    return 2;
  }
  if (!state->has_bounded_allocators()) {
    set_error(error, error_capacity,
              "nvTIFF batch requires bounded custom allocators", 2);
    return 2;
  }

  auto *value = new (std::nothrow) Decode();
  if (value == nullptr) {
    set_error(error, error_capacity, "allocate nvTIFF batch state", 5);
    return 5;
  }
  value->state = state;
  try {
    value->regions.resize(request_count);
    value->destinations.resize(request_count);
    value->images.resize(request_count);
  } catch (const std::bad_alloc &) {
    set_error(error, error_capacity, "allocate nvTIFF batch descriptors", 5);
    discard_completed(value);
    return 5;
  }

  for (uint32_t index = 0; index < request_count; ++index) {
    const NativeBatchRequest &request = requests[index];
    const int validation = validate_scalar_request(
        *state, request.source_x, request.source_y, request.source_width,
        request.source_height, request.destination, request.destination_extent,
        request.width, request.height, request.bands, request.row_stride,
        request.pixel_stride, request.band_stride, request.dtype, error,
        error_capacity);
    const uintptr_t start = reinterpret_cast<uintptr_t>(request.destination);
    if (validation != 0 || request.source_width == 0 || request.source_height == 0 ||
        request.destination_extent > std::numeric_limits<uintptr_t>::max() - start) {
      discard_completed(value);
      return 2;
    }
    value->regions[index] = nvtiffDecodeRegion_t{
        0, static_cast<int32_t>(request.source_x),
        static_cast<int32_t>(request.source_y),
        static_cast<uint32_t>(request.source_width),
        static_cast<uint32_t>(request.source_height)};
    value->destinations[index] =
        DestinationStorage{request.destination, request.row_stride};
    value->images[index] = nvtiffImage_t{&value->destinations[index].plane,
                                         &value->destinations[index].pitch, 1};
  }

  bool expected = false;
  if (!state->leased.compare_exchange_strong(expected, true,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
    set_error(error, error_capacity,
              "nvTIFF prepared decoder already has a decode in flight", kDecoderWouldBlock);
    discard_completed(value);
    return kDecoderWouldBlock;
  }
  value->prepared_lease = true;
  if (!state->begin_allocator_epoch(&value->allocator_generation)) {
    set_error(error, error_capacity, "nvTIFF allocator generation exhausted",
              kAllocatorGenerationExhausted);
    discard_completed(value);
    return kAllocatorGenerationExhausted;
  }
  nvtiffStatus_t status = nvtiffDecodeParamsSetRegions(
      state->params, value->regions.data(), request_count);
  if (status != NVTIFF_STATUS_SUCCESS)
    return discard_failed_submission(value, nvtiff_error(
        error, error_capacity, "nvtiffDecodeParamsSetRegions", status, raw_status));
  status = nvtiffDecodeCheckSupported(state->tiff, state->decoder, state->params,
                                      value->images.data());
  if (status != NVTIFF_STATUS_SUCCESS)
    return discard_failed_submission(value, nvtiff_error(
        error, error_capacity, "nvtiffDecodeCheckSupported", status, raw_status));
  const int result = submit_decode(value, value->images.data(), caller_stream, error, error_capacity, raw_status);
  if (result != 0) return result;
  *output = value;
  return 0;
}

}  // namespace
