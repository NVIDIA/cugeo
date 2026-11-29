// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device TIFF encode entry point.
// Part of nvimgcodec.cpp's translation unit; uses its constants and
// anonymous-namespace helpers.

extern "C" CUGEO_RASTER_INTERNAL int cugeo_raster_nvimagecodec_encode_tiff_impl(
    const char *path, const char *extension_path, const void *source,
    size_t source_extent, size_t width, size_t height, size_t bands,
    size_t row_stride, size_t pixel_stride, size_t band_stride, uint32_t dtype,
    uint32_t compression, uintptr_t stream_value,
    uint32_t *processing_status, char *error, size_t error_capacity) {
  if (path == nullptr || source == nullptr || processing_status == nullptr ||
      width == 0 || height == 0 || (bands != 1 && bands != 3) ||
      compression > 1)
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  *processing_status = NVIMGCODEC_PROCESSING_STATUS_UNKNOWN;


  const size_t element = sample_size(dtype);
  const size_t maximum = std::numeric_limits<size_t>::max();
  const bool shape_fits_codec =
      width <= std::numeric_limits<uint32_t>::max() &&
      height <= std::numeric_limits<uint32_t>::max();
  const bool pixel_size_fits = element != 0 && bands <= maximum / element;
  const size_t minimum_pixel_stride = pixel_size_fits ? bands * element : 0;
  const bool row_size_fits =
      pixel_size_fits && pixel_stride == minimum_pixel_stride &&
      width <= maximum / pixel_stride;
  const size_t minimum_row_stride = row_size_fits ? width * pixel_stride : 0;
  const bool extent_fits =
      row_size_fits && row_stride >= minimum_row_stride &&
      height - 1 <= maximum / row_stride &&
      minimum_row_stride <= maximum - (height - 1) * row_stride;
  const size_t minimum_extent =
      extent_fits ? (height - 1) * row_stride + minimum_row_stride : 0;
  if (!shape_fits_codec || !extent_fits || (bands > 1 && band_stride != element) ||
      source_extent < minimum_extent) {
    set_library_error(error, error_capacity, kLibrary, "validate packed source",
                      2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }

  nvimgcodecInstance_t instance = nullptr;
  nvimgcodecImage_t image = nullptr;
  nvimgcodecCodeStream_t code_stream = nullptr;
  nvimgcodecEncoder_t encoder = nullptr;
  nvimgcodecFuture_t future = nullptr;
  auto cleanup = [&]() {
    if (future != nullptr &&
        nvimgcodecFutureDestroy(future) != NVIMGCODEC_STATUS_SUCCESS)
      std::abort();
    if (encoder != nullptr &&
        nvimgcodecEncoderDestroy(encoder) != NVIMGCODEC_STATUS_SUCCESS)
      std::abort();
    if (code_stream != nullptr &&
        nvimgcodecCodeStreamDestroy(code_stream) !=
            NVIMGCODEC_STATUS_SUCCESS)
      std::abort();
    if (image != nullptr &&
        nvimgcodecImageDestroy(image) != NVIMGCODEC_STATUS_SUCCESS)
      std::abort();
    if (instance != nullptr &&
        nvimgcodecInstanceDestroy(instance) != NVIMGCODEC_STATUS_SUCCESS)
      std::abort();
  };

  nvimgcodecInstanceCreateInfo_t create_info =
      public_instance_create_info(extension_path);
  nvimgcodecStatus_t status = nvimgcodecInstanceCreate(&instance, &create_info);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecInstanceCreate", status);
    cleanup();
    return status;
  }

  nvimgcodecImageInfo_t image_info{NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO,
                                    sizeof(nvimgcodecImageInfo_t), nullptr};
  image_info.color_spec =
      bands == 1 ? NVIMGCODEC_COLORSPEC_GRAY : NVIMGCODEC_COLORSPEC_SRGB;
  image_info.chroma_subsampling =
      bands == 1 ? NVIMGCODEC_SAMPLING_GRAY : NVIMGCODEC_SAMPLING_NONE;
  image_info.sample_format =
      bands == 1 ? NVIMGCODEC_SAMPLEFORMAT_I_Y
                 : NVIMGCODEC_SAMPLEFORMAT_I_RGB;
  image_info.orientation = {NVIMGCODEC_STRUCTURE_TYPE_ORIENTATION,
                            sizeof(nvimgcodecOrientation_t), nullptr, 0, 0, 0};
  image_info.num_planes = 1;
  image_info.plane_info[0] = {
      NVIMGCODEC_STRUCTURE_TYPE_IMAGE_PLANE_INFO,
      sizeof(nvimgcodecImagePlaneInfo_t), nullptr,
      static_cast<uint32_t>(width), static_cast<uint32_t>(height), row_stride,
      static_cast<uint32_t>(bands), sample_type(dtype),
      static_cast<uint8_t>(element * 8)};
  image_info.buffer = const_cast<void *>(source);
  image_info.buffer_kind = NVIMGCODEC_IMAGE_BUFFER_KIND_STRIDED_DEVICE;
  image_info.cuda_stream = reinterpret_cast<cudaStream_t>(stream_value);
  status = nvimgcodecImageCreate(instance, &image, &image_info);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary, "nvimgcodecImageCreate",
                      status);
    cleanup();
    return status;
  }

  nvimgcodecImageInfo_t output_info = image_info;
  std::snprintf(output_info.codec_name, sizeof(output_info.codec_name), "%s",
                "tiff");
  status = nvimgcodecCodeStreamCreateToFile(instance, &code_stream, path,
                                             &output_info);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecCodeStreamCreateToFile", status);
    cleanup();
    return status;
  }

  int current_device = -1;
  if (cudaGetDevice(&current_device) != cudaSuccess) {
    set_library_error(error, error_capacity, kLibrary,
                      "resolve current CUDA device", 2);
    cleanup();
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  nvimgcodecBackend_t backend{};
  nvimgcodecExecutionParams_t execution{};
  configure_gpu_only(&backend, &execution, current_device);
  status = nvimgcodecEncoderCreate(instance, &encoder, &execution,
                                    ":num_cuda_streams=1");
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecEncoderCreate", status);
    cleanup();
    return status;
  }

  nvimgcodecEncodeParams_t params{NVIMGCODEC_STRUCTURE_TYPE_ENCODE_PARAMS,
                                   sizeof(nvimgcodecEncodeParams_t), nullptr};
  params.quality_type = NVIMGCODEC_QUALITY_TYPE_LOSSLESS;
  params.quality_value = static_cast<float>(compression);
  status = nvimgcodecEncoderCanEncode(encoder, &image, &code_stream, 1, &params,
                                      processing_status, 0);
  if (status != NVIMGCODEC_STATUS_SUCCESS ||
      *processing_status != NVIMGCODEC_PROCESSING_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecEncoderCanEncode",
                      status == NVIMGCODEC_STATUS_SUCCESS
                          ? static_cast<int>(*processing_status)
                          : static_cast<int>(status));
    cleanup();
    return status == NVIMGCODEC_STATUS_SUCCESS
               ? NVIMGCODEC_STATUS_IMPLEMENTATION_UNSUPPORTED
               : status;
  }

  const nvimgcodecStatus_t encode_status = nvimgcodecEncoderEncode(
      encoder, &image, &code_stream, 1, &params, &future);
  // Even a failed Encode call may have created a future whose host work can
  // enqueue later device work. Without that future there is no completion
  // owner and no safe way to return while ending the source borrow.
  if (future == nullptr) std::abort();
  const nvimgcodecStatus_t future_status = nvimgcodecFutureWaitForAll(future);
  if (future_status != NVIMGCODEC_STATUS_SUCCESS) std::abort();
  const cudaError_t cuda_status = cudaStreamSynchronize(
      reinterpret_cast<cudaStream_t>(stream_value));
  if (cuda_status != cudaSuccess) {
    // No execution handle can carry the source lifetime to a later retry.
    std::abort();
  }
  if (encode_status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecEncoderEncode", encode_status);
    cleanup();
    return encode_status;
  }
  size_t status_count = 1;
  status = nvimgcodecFutureGetProcessingStatus(future, processing_status,
                                                &status_count);
  if (status != NVIMGCODEC_STATUS_SUCCESS || status_count != 1 ||
      *processing_status != NVIMGCODEC_PROCESSING_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecEncoderEncode",
                      status == NVIMGCODEC_STATUS_SUCCESS
                          ? static_cast<int>(*processing_status)
                          : static_cast<int>(status));
    cleanup();
    return status == NVIMGCODEC_STATUS_SUCCESS
               ? NVIMGCODEC_STATUS_EXECUTION_FAILED
               : status;
  }
  cleanup();
  return NVIMGCODEC_STATUS_SUCCESS;
}
