// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host and device JPEG 2000 encode entry points for the JP2 writer.
// Part of nvjpeg2k.cpp's translation unit; uses its constants and error
// helpers.

// Synchronous host floor for the ordinary JP2 writer. The caller supplies one
// tight interleaved host image. This adapter reports the explicit H2D input
// transfer and returns only the compressed codestream through host memory;
// Rust remains the JP2 container and metadata authority.
extern "C" int cugeo_raster_nvjpeg2k_encode_host_impl(
    const void *source, size_t source_bytes, uint32_t width, uint32_t height,
    uint32_t components, uint32_t sample_bytes, unsigned char **output,
    size_t *output_bytes, uint64_t *device_input_bytes,
    void *output_owner, unsigned char *(*allocate_output)(void *, size_t),
    void *input_owner, void *(*allocate_input)(void *, size_t, uintptr_t, int32_t),
    int (*release_input)(void *, void *, uintptr_t), char *error,
    size_t error_capacity) {
  if (output != nullptr) *output = nullptr;
  if (output_bytes != nullptr) *output_bytes = 0;
  if (device_input_bytes != nullptr) *device_input_bytes = 0;
  if (source == nullptr || output == nullptr || output_bytes == nullptr || allocate_output == nullptr || output_owner == nullptr ||
      input_owner == nullptr || allocate_input == nullptr || release_input == nullptr ||
      device_input_bytes == nullptr || width == 0 || height == 0 ||
      (components != 1 && components != 3) ||
      (sample_bytes != 1 && sample_bytes != 2)) {
    set_error(error, error_capacity, "validate direct nvJPEG2000 encode", kInvalid);
    return kInvalid;
  }
  const uint64_t expected = static_cast<uint64_t>(width) * height * components *
                            sample_bytes;
  if (expected != source_bytes || expected > std::numeric_limits<size_t>::max()) {
    set_error(error, error_capacity, "validate direct nvJPEG2000 input bytes", kInvalid);
    return kInvalid;
  }

  cudaStream_t stream = nullptr;
  void *device = nullptr;
  nvjpeg2kEncoder_t encoder = nullptr;
  nvjpeg2kEncodeState_t state = nullptr;
  nvjpeg2kEncodeParams_t params = nullptr;
  unsigned char *host_output = nullptr;
  bool work_may_have_submitted = false;
  bool input_cleanup_failed = false;
  auto cleanup = [&]() noexcept {
    if (work_may_have_submitted && cudaStreamSynchronize(stream) != cudaSuccess)
      std::abort();
    if (params != nullptr) nvjpeg2kEncodeParamsDestroy(params);
    if (state != nullptr) nvjpeg2kEncodeStateDestroy(state);
    if (encoder != nullptr) nvjpeg2kEncoderDestroy(encoder);
    input_cleanup_failed = release_input(input_owner, device, reinterpret_cast<uintptr_t>(stream)) != 0;
    device = nullptr;
    if (stream != nullptr) cudaStreamDestroy(stream);

  };

  cudaError_t cuda_status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
  if (cuda_status != cudaSuccess) {
    const int result = cuda_error(error, error_capacity, "create JPEG2000 encode stream", cuda_status);
    cleanup();
    return result;
  }
  int device_ordinal = -1;
  cuda_status = cudaGetDevice(&device_ordinal);
  if (cuda_status != cudaSuccess) {
    const int result = cuda_error(error, error_capacity, "query JPEG2000 encode device", cuda_status);
    cleanup();
    return result;
  }
  device = allocate_input(input_owner, source_bytes, reinterpret_cast<uintptr_t>(stream), device_ordinal);
  if (device == nullptr) {
    set_error(error, error_capacity, "allocate JPEG2000 device input", kInternalAllocation);
    cleanup();
    return kInternalAllocation;
  }
  work_may_have_submitted = true;
  cuda_status = cudaMemcpyAsync(device, source, source_bytes, cudaMemcpyHostToDevice, stream);
  if (cuda_status != cudaSuccess) {
    const int result = cuda_error(error, error_capacity, "copy JPEG2000 input H2D", cuda_status);
    cleanup();
    return result;
  }

  nvjpeg2kStatus_t status = nvjpeg2kEncoderCreateSimple(&encoder);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kEncodeStateCreate(encoder, &state);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kEncodeParamsCreate(&params);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = codec_error(error, error_capacity, "create nvJPEG2000 encoder", status);
    cleanup();
    return result;
  }

  nvjpeg2kImageComponentInfo_t component_info[3]{};
  for (auto &component : component_info) {
    component.component_width = width;
    component.component_height = height;
    component.precision = static_cast<uint8_t>(sample_bytes * 8);
    component.sgn = 0;
  }
  uint32_t resolutions = 1;
  uint32_t minimum_dimension = std::min(width, height);
  while (resolutions < 6 && minimum_dimension >= 2) {
    ++resolutions;
    minimum_dimension /= 2;
  }
  nvjpeg2kEncodeConfig_t config{};
  config.stream_type = NVJPEG2K_STREAM_J2K;
  config.color_space = components == 1 ? NVJPEG2K_COLORSPACE_GRAY
                                       : NVJPEG2K_COLORSPACE_SRGB;
  config.image_width = width;
  config.image_height = height;
  config.num_components = components;
  config.image_comp_info = component_info;
  config.prog_order = NVJPEG2K_LRCP;
  config.num_layers = 1;
  config.mct_mode = components == 3 ? 1 : 0;
  config.num_resolutions = resolutions;
  config.code_block_w = 64;
  config.code_block_h = 64;
  config.irreversible = 0;
  status = nvjpeg2kEncodeParamsSetEncodeConfig(params, &config);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kEncodeParamsSetInputFormat(params, NVJPEG2K_FORMAT_INTERLEAVED);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = codec_error(error, error_capacity, "configure nvJPEG2000 encoder", status);
    cleanup();
    return result;
  }

  void *planes[1] = {device};
  size_t pitches[1] = {static_cast<size_t>(width) * components * sample_bytes};
  nvjpeg2kImage_t image{planes, pitches,
                        sample_bytes == 1 ? NVJPEG2K_UINT8 : NVJPEG2K_UINT16,
                        components};
  status = nvjpeg2kEncode(encoder, state, params, &image, stream);
  size_t compressed_size = 0;
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kEncodeRetrieveBitstream(encoder, state, nullptr,
                                             &compressed_size, stream);
  if (status != NVJPEG2K_STATUS_SUCCESS || compressed_size == 0) {
    const int result = codec_error(error, error_capacity, "encode JPEG2000 codestream", status);
    cleanup();
    return result;
  }
  host_output = allocate_output(output_owner, compressed_size);
  if (host_output == nullptr) {
    set_error(error, error_capacity, "allocate JPEG2000 host bitstream", kInternalAllocation);
    cleanup();
    return kInternalAllocation;
  }
  size_t retrieved_size = compressed_size;
  status = nvjpeg2kEncodeRetrieveBitstream(encoder, state, host_output,
                                           &retrieved_size, stream);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = codec_error(error, error_capacity, "retrieve JPEG2000 codestream", status);
    cleanup();
    return result;
  }
  cuda_status = cudaStreamSynchronize(stream);
  if (cuda_status != cudaSuccess) {
    const int result = cuda_error(error, error_capacity, "wait for JPEG2000 encode", cuda_status);
    cleanup();
    return result;
  }
  work_may_have_submitted = false;
  if (retrieved_size == 0 || retrieved_size > compressed_size) {
    set_error(error, error_capacity, "validate retrieved JPEG2000 size", kInvalid);
    cleanup();
    return kInvalid;
  }

  *output = host_output;
  *output_bytes = retrieved_size;
  *device_input_bytes = source_bytes;
  host_output = nullptr;
  cleanup();
  return input_cleanup_failed ? kInternalAllocation : 0;
}

// The synchronous mutation boundary requires a completed compressed host
// bitstream; source pixels remain on the caller's explicit device stream.
extern "C" int cugeo_raster_nvjpeg2k_encode_device_impl(
    const void *source, size_t source_bytes, uint32_t width, uint32_t height,
    uint32_t components, uint32_t sample_bytes, size_t row_stride,
    size_t pixel_stride, size_t band_stride, uintptr_t stream_value,
    unsigned char **output, size_t *output_bytes, void *output_owner,
    unsigned char *(*allocate_output)(void *, size_t), char *error,
    size_t error_capacity) {
  if (output != nullptr) *output = nullptr;
  if (output_bytes != nullptr) *output_bytes = 0;
  if (source == nullptr || output == nullptr || output_bytes == nullptr || allocate_output == nullptr || output_owner == nullptr ||
      width == 0 || height == 0 ||
      (components != 1 && components != 3) ||
      (sample_bytes != 1 && sample_bytes != 2)) {
    set_error(error, error_capacity, "validate direct device nvJPEG2000 encode", kInvalid);
    return kInvalid;
  }
  const bool planar = pixel_stride == sample_bytes;
  const size_t row_bytes = static_cast<size_t>(width) *
                          (planar ? 1 : components) * sample_bytes;
  size_t extent = sample_bytes;
  const size_t lengths[] = {height - 1, width - 1, components - 1};
  const size_t strides[] = {row_stride, pixel_stride, band_stride};
  for (size_t axis = 0; axis < 3; ++axis) {
    if (strides[axis] == 0 || strides[axis] % sample_bytes != 0 ||
        lengths[axis] > (SIZE_MAX - extent) / strides[axis]) {
      set_error(error, error_capacity, "validate device nvJPEG2000 strides", kInvalid);
      return kInvalid;
    }
    extent += lengths[axis] * strides[axis];
  }
  if ((!planar && (pixel_stride != components * sample_bytes ||
                  (components > 1 && band_stride != sample_bytes))) ||
      row_stride < row_bytes || extent > source_bytes) {
    set_error(error, error_capacity, "validate device nvJPEG2000 input bytes", kInvalid);
    return kInvalid;
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  nvjpeg2kEncoder_t encoder = nullptr;
  nvjpeg2kEncodeState_t state = nullptr;
  nvjpeg2kEncodeParams_t params = nullptr;
  unsigned char *host_output = nullptr;
  bool work_may_have_submitted = false;
  auto cleanup = [&]() noexcept {
    if (work_may_have_submitted && cudaStreamSynchronize(stream) != cudaSuccess)
      std::abort();
    if (params != nullptr) nvjpeg2kEncodeParamsDestroy(params);
    if (state != nullptr) nvjpeg2kEncodeStateDestroy(state);
    if (encoder != nullptr) nvjpeg2kEncoderDestroy(encoder);

  };

  nvjpeg2kStatus_t status = nvjpeg2kEncoderCreateSimple(&encoder);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kEncodeStateCreate(encoder, &state);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kEncodeParamsCreate(&params);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = codec_error(error, error_capacity,
                                   "create device nvJPEG2000 encoder", status);
    cleanup();
    return result;
  }

  nvjpeg2kImageComponentInfo_t component_info[3]{};
  for (uint32_t index = 0; index < components; ++index) {
    component_info[index].component_width = width;
    component_info[index].component_height = height;
    component_info[index].precision = static_cast<uint8_t>(sample_bytes * 8);
    component_info[index].sgn = 0;
  }
  uint32_t resolutions = 1;
  uint32_t minimum_dimension = std::min(width, height);
  while (resolutions < 6 && minimum_dimension >= 2) {
    ++resolutions;
    minimum_dimension /= 2;
  }
  nvjpeg2kEncodeConfig_t config{};
  config.stream_type = NVJPEG2K_STREAM_J2K;
  config.color_space = components == 1 ? NVJPEG2K_COLORSPACE_GRAY
                                       : NVJPEG2K_COLORSPACE_SRGB;
  config.image_width = width;
  config.image_height = height;
  config.num_components = components;
  config.image_comp_info = component_info;
  config.prog_order = NVJPEG2K_LRCP;
  config.num_layers = 1;
  config.mct_mode = components == 3 ? 1 : 0;
  config.num_resolutions = resolutions;
  config.code_block_w = 64;
  config.code_block_h = 64;
  config.irreversible = 0;
  status = nvjpeg2kEncodeParamsSetEncodeConfig(params, &config);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kEncodeParamsSetInputFormat(
        params, planar ? NVJPEG2K_FORMAT_PLANAR : NVJPEG2K_FORMAT_INTERLEAVED);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = codec_error(error, error_capacity,
                                   "configure device nvJPEG2000 encoder", status);
    cleanup();
    return result;
  }

  void *planes[3]{};
  size_t pitches[3]{};
  for (uint32_t component = 0; component < (planar ? components : 1); ++component) {
    planes[component] = const_cast<unsigned char *>(
        static_cast<const unsigned char *>(source)) + component * band_stride;
    pitches[component] = row_stride;
  }
  nvjpeg2kImage_t image{planes, pitches,
                        sample_bytes == 1 ? NVJPEG2K_UINT8 : NVJPEG2K_UINT16,
                        components};
  work_may_have_submitted = true;
  status = nvjpeg2kEncode(encoder, state, params, &image, stream);
  size_t compressed_size = 0;
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kEncodeRetrieveBitstream(encoder, state, nullptr,
                                             &compressed_size, stream);
  if (status != NVJPEG2K_STATUS_SUCCESS || compressed_size == 0) {
    const int result = codec_error(error, error_capacity,
                                   "encode device JPEG2000 codestream", status);
    cleanup();
    return result;
  }
  host_output = allocate_output(output_owner, compressed_size);
  if (host_output == nullptr) {
    set_error(error, error_capacity, "allocate device JPEG2000 host bitstream",
              kInternalAllocation);
    cleanup();
    return kInternalAllocation;
  }
  size_t retrieved_size = compressed_size;
  status = nvjpeg2kEncodeRetrieveBitstream(encoder, state, host_output,
                                           &retrieved_size, stream);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = codec_error(error, error_capacity,
                                   "retrieve device JPEG2000 codestream", status);
    cleanup();
    return result;
  }
  const cudaError_t cuda_status = cudaStreamSynchronize(stream);
  if (cuda_status != cudaSuccess) {
    const int result = cuda_error(error, error_capacity,
                                  "wait for device JPEG2000 encode", cuda_status);
    cleanup();
    return result;
  }
  work_may_have_submitted = false;
  if (retrieved_size == 0 || retrieved_size > compressed_size) {
    set_error(error, error_capacity, "validate device JPEG2000 size", kInvalid);
    cleanup();
    return kInvalid;
  }
  *output = host_output;
  *output_bytes = retrieved_size;
  host_output = nullptr;
  cleanup();
  return 0;
}
