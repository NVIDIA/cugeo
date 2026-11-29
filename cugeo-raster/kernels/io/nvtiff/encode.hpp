// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Complete-file device encode entry point and its timing record.
// Part of nvtiff.cpp's translation unit; uses its error helpers.

namespace {

struct NativeEncodeTimings {
  uint64_t codec_setup_ns;
  uint64_t codec_encode_ns;
  uint64_t codec_finalize_ns;
  uint64_t encoded_write_ns;
  uint64_t codec_cleanup_ns;
};

struct NativeEncodeTag {
  uint16_t id;
  uint16_t type;
  uint32_t count;
  const void *values;
};

uint64_t elapsed_ns(std::chrono::steady_clock::time_point started) {
  const auto elapsed = std::chrono::steady_clock::now() - started;
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
}

}  // namespace

// The caller supplies metadata reservation tags and completes the image directory.
extern "C" int cugeo_raster_nvtiff_encode_device_file_impl(
    const char *path, const void *source, size_t source_bytes,
    uint32_t width, uint32_t height, uint32_t bands, uint32_t sample_type,
    uint32_t compression, uint32_t block_layout, uint32_t block_width,
    uint32_t block_height, uint32_t rows_per_strip, uint32_t variant,
    const NativeEncodeTag *tags, size_t tag_count,
    uintptr_t stream_value, NativeEncodeTimings *timings, char *error,
    size_t error_capacity) {
  if (timings != nullptr) *timings = NativeEncodeTimings{};
  if (path == nullptr || source == nullptr || width == 0 || height == 0 ||
      !(bands == 1 || (bands >= 3 && bands <= 5)) ||
      !(sample_type == 1 || sample_type == 2 || sample_type == 5) ||
      !(compression == 1 || compression == 5 || compression == 8) ||
      !(block_layout == 1 || block_layout == 2) ||
      !(variant == 1 || variant == 2) || timings == nullptr ||
      (tag_count != 0 && tags == nullptr)) {
    set_error(error, error_capacity, "nvTIFF encode arguments", 2);
    return 2;
  }
  const uint32_t sample_bytes = sample_type == 1 ? 1 : sample_type == 2 ? 2 : 4;
  const uint64_t expected = static_cast<uint64_t>(width) * height * bands * sample_bytes;
  if (expected != source_bytes || expected > std::numeric_limits<size_t>::max()) {
    set_error(error, error_capacity, "nvTIFF encode source extent", 2);
    return 2;
  }
  if ((block_layout == 1 &&
       (rows_per_strip == 0 || rows_per_strip > height || block_width != 0 || block_height != 0)) ||
      (block_layout == 2 &&
       (block_width == 0 || block_height == 0 || block_width % 16 != 0 ||
        block_height % 16 != 0 || rows_per_strip != 0))) {
    set_error(error, error_capacity, "nvTIFF encode block geometry", 2);
    return 2;
  }

  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  nvtiffEncoder_t encoder = nullptr;
  nvtiffEncodeParams_t params = nullptr;
  auto cleanup = [&]() noexcept {
    const auto started = std::chrono::steady_clock::now();
    const cudaError_t before = cudaStreamSynchronize(stream);
    nvtiffStatus_t destroyed = NVTIFF_STATUS_SUCCESS;
    if (params != nullptr) destroyed = nvtiffEncodeParamsDestroy(params, stream);
    if (encoder != nullptr) {
      const auto status = nvtiffEncoderDestroy(encoder, stream);
      if (destroyed == NVTIFF_STATUS_SUCCESS) destroyed = status;
    }
    const cudaError_t after = cudaStreamSynchronize(stream);
    timings->codec_cleanup_ns = elapsed_ns(started);
    if (before != cudaSuccess)
      return cuda_error(error, error_capacity, "drain nvTIFF encode", before);
    if (destroyed != NVTIFF_STATUS_SUCCESS)
      return nvtiff_error(error, error_capacity, "destroy nvTIFF encoder", destroyed);
    if (after != cudaSuccess)
      return cuda_error(error, error_capacity, "drain nvTIFF cleanup", after);
    return 0;
  };
  const auto setup_started = std::chrono::steady_clock::now();
  nvtiffStatus_t status = nvtiffEncoderCreate(&encoder, nullptr, nullptr, stream);
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffEncodeParamsCreate(&params);
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffEncodeParamsSetTiffVariant(
        params, variant == 1 ? NVTIFF_REGULAR_TIFF : NVTIFF_BIG_TIFF);

  nvtiffImageInfo_t info{};
  info.image_width = width;
  info.image_height = height;
  info.compression = static_cast<nvtiffCompression_t>(compression);
  info.photometric_int = bands == 1 ? NVTIFF_PHOTOMETRIC_MINISBLACK
                                    : NVTIFF_PHOTOMETRIC_RGB;
  info.planar_config = NVTIFF_PLANARCONFIG_CONTIG;
  info.samples_per_pixel = static_cast<uint16_t>(bands);
  info.bits_per_pixel = static_cast<uint16_t>(bands * sample_bytes * 8);
  for (uint32_t index = 0; index < bands; ++index) {
    info.bits_per_sample[index] = static_cast<uint16_t>(sample_bytes * 8);
    info.sample_format[index] = sample_type == 5 ? NVTIFF_SAMPLEFORMAT_IEEEFP
                                                 : NVTIFF_SAMPLEFORMAT_UINT;
  }
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffEncodeParamsSetImageInfo(params, &info);
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffEncodeParamsSetPredictor(
        params, compression == 1 ? NVTIFF_PREDICTOR_NONE
                                 : NVTIFF_PREDICTOR_HORIZONTAL);

  nvtiffImageGeometry_t geometry{};
  geometry.type = block_layout == 1 ? NVTIFF_IMAGE_STRIPED : NVTIFF_IMAGE_TILED;
  geometry.image_depth = 1;
  geometry.strile_width = block_layout == 1 ? width : block_width;
  geometry.strile_height = block_layout == 1 ? rows_per_strip : block_height;
  geometry.strile_depth = 1;
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffEncodeParamsSetImageGeometry(params, &geometry);
  uint8_t *inputs[1] = {
      static_cast<uint8_t *>(const_cast<void *>(source))};
  if (status == NVTIFF_STATUS_SUCCESS)
    status = nvtiffEncodeParamsSetInputs(params, inputs, 1);
  for (size_t index = 0; index < tag_count && status == NVTIFF_STATUS_SUCCESS;
       ++index) {
    const auto &tag = tags[index];
    status = nvtiffEncodeParamsSetTag(
        params, tag.id, static_cast<nvtiffTagDataType_t>(tag.type),
        const_cast<void *>(tag.values), tag.count);
  }
  timings->codec_setup_ns = elapsed_ns(setup_started);
  if (status == NVTIFF_STATUS_SUCCESS) {
    const auto started = std::chrono::steady_clock::now();
    status = nvtiffEncode(encoder, &params, 1, stream);
    timings->codec_encode_ns = elapsed_ns(started);
  }
  if (status == NVTIFF_STATUS_SUCCESS) {
    const auto started = std::chrono::steady_clock::now();
    status = nvtiffEncodeFinalize(encoder, &params, 1, stream);
    timings->codec_finalize_ns = elapsed_ns(started);
  }
  if (status == NVTIFF_STATUS_SUCCESS) {
    const auto started = std::chrono::steady_clock::now();
    status = nvtiffWriteTiffFile(encoder, &params, 1, path, stream);
    timings->encoded_write_ns = elapsed_ns(started);
  }
  if (status != NVTIFF_STATUS_SUCCESS) {
    cleanup();
    return nvtiff_error(error, error_capacity, "nvTIFF device encode", status);
  }
  return cleanup();
}
