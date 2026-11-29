// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Probe, scalar decode and scalar decode lifecycle entry points.
// Part of nvimgcodec.cpp's translation unit; uses its ABI records,
// constants and anonymous-namespace helpers.

extern "C" int cugeo_raster_nvimagecodec_probe_impl(
    const char *path, const char *extension_path, size_t source_x,
    size_t source_y, size_t source_width, size_t source_height,
    CugeoRasterNvImageCodecInfo *output, char *error, size_t error_capacity) {
  if (path == nullptr || output == nullptr) return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  std::memset(output, 0, sizeof(*output));
  nvimgcodecProperties_t properties{NVIMGCODEC_STRUCTURE_TYPE_PROPERTIES,
                                     sizeof(nvimgcodecProperties_t), nullptr};
  nvimgcodecStatus_t status = nvimgcodecGetProperties(&properties);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecGetProperties", status);
    return status;
  }
  output->library_version = properties.version;
  output->cudart_version = properties.cudart_version;

  nvimgcodecInstanceCreateInfo_t create_info =
      public_instance_create_info(extension_path);
  nvimgcodecInstance_t instance = nullptr;
  status = nvimgcodecInstanceCreate(&instance, &create_info);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecInstanceCreate", status);
    return status;
  }

  nvimgcodecCodeStream_t stream = nullptr;
  status = nvimgcodecCodeStreamCreateFromFile(instance, &stream, path, nullptr);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecCodeStreamCreateFromFile", status);
    if (nvimgcodecInstanceDestroy(instance) != NVIMGCODEC_STATUS_SUCCESS)
      std::abort();
    return status;
  }
  nvimgcodecImageInfo_t image_info{NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO,
                                    sizeof(nvimgcodecImageInfo_t), nullptr};
  status = nvimgcodecCodeStreamGetImageInfo(stream, &image_info);
  nvimgcodecCodeStream_t sub_stream = nullptr;
  if (status == NVIMGCODEC_STATUS_SUCCESS &&
      (source_width != 0 || source_height != 0)) {
    const bool region_fits =
        source_width != 0 && source_height != 0 && image_info.num_planes > 0 &&
        source_x <= image_info.plane_info[0].width &&
        source_y <= image_info.plane_info[0].height &&
        source_width <= image_info.plane_info[0].width - source_x &&
        source_height <= image_info.plane_info[0].height - source_y &&
        source_x + source_width <=
            static_cast<size_t>(std::numeric_limits<int>::max()) &&
        source_y + source_height <=
            static_cast<size_t>(std::numeric_limits<int>::max());
    if (!region_fits) {
      set_library_error(error, error_capacity, kLibrary,
                        "validate probe region", 2);
      if (nvimgcodecCodeStreamDestroy(stream) !=
              NVIMGCODEC_STATUS_SUCCESS ||
          nvimgcodecInstanceDestroy(instance) !=
              NVIMGCODEC_STATUS_SUCCESS)
        std::abort();
      return NVIMGCODEC_STATUS_INVALID_PARAMETER;
    }
    nvimgcodecCodeStreamView_t view{
        NVIMGCODEC_STRUCTURE_TYPE_CODE_STREAM_VIEW,
        sizeof(nvimgcodecCodeStreamView_t), nullptr};
    view.region.struct_type = NVIMGCODEC_STRUCTURE_TYPE_REGION;
    view.region.struct_size = sizeof(nvimgcodecRegion_t);
    view.region.ndim = 2;
    view.region.start[0] = static_cast<int>(source_y);
    view.region.start[1] = static_cast<int>(source_x);
    view.region.end[0] = static_cast<int>(source_y + source_height);
    view.region.end[1] = static_cast<int>(source_x + source_width);
    status = nvimgcodecCodeStreamGetSubCodeStream(stream, &sub_stream, &view);
    if (status == NVIMGCODEC_STATUS_SUCCESS) {
      image_info = {NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO,
                    sizeof(nvimgcodecImageInfo_t), nullptr};
      status = nvimgcodecCodeStreamGetImageInfo(sub_stream, &image_info);
    }
  }
  if (status == NVIMGCODEC_STATUS_SUCCESS && image_info.num_planes > 0) {
    output->width = source_width == 0 ? image_info.plane_info[0].width
                                      : static_cast<uint32_t>(source_width);
    output->height = source_height == 0 ? image_info.plane_info[0].height
                                        : static_cast<uint32_t>(source_height);
    output->planes = image_info.num_planes;
    for (uint32_t plane = 0; plane < image_info.num_planes; ++plane)
      output->channels += image_info.plane_info[plane].num_channels;
    output->sample_type = image_info.plane_info[0].sample_type;
    output->sample_format = image_info.sample_format;
    output->precision = image_info.plane_info[0].precision;
    std::snprintf(output->codec, sizeof(output->codec), "%.63s",
                  image_info.codec_name);
  } else if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecCodeStreamGetImageInfo", status);
  }
  if ((sub_stream != nullptr &&
       nvimgcodecCodeStreamDestroy(sub_stream) !=
           NVIMGCODEC_STATUS_SUCCESS) ||
      nvimgcodecCodeStreamDestroy(stream) != NVIMGCODEC_STATUS_SUCCESS ||
      nvimgcodecInstanceDestroy(instance) != NVIMGCODEC_STATUS_SUCCESS)
    std::abort();
  return status;
}

extern "C" int cugeo_raster_nvimagecodec_decode_impl(
    const char *path, const char *extension_path, size_t source_x,
    size_t source_y, size_t source_width, size_t source_height, void *destination,
    size_t destination_extent, size_t width, size_t height, size_t bands,
    size_t row_stride, size_t pixel_stride, size_t band_stride, uint32_t dtype,
    uintptr_t stream_value, void **output, uint32_t *processing_status,
    char *error, size_t error_capacity) {
  if (path == nullptr || destination == nullptr || output == nullptr ||
      processing_status == nullptr || width == 0 || height == 0 || bands == 0)
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  *output = nullptr;
  *processing_status = NVIMGCODEC_PROCESSING_STATUS_UNKNOWN;
  const size_t element = sample_size(dtype);
  const size_t maximum = std::numeric_limits<size_t>::max();
  const bool shape_fits_codec =
      width <= std::numeric_limits<uint32_t>::max() &&
      height <= std::numeric_limits<uint32_t>::max() &&
      bands <= std::numeric_limits<uint32_t>::max();
  const bool pixel_size_fits = element != 0 && bands <= maximum / element;
  const size_t minimum_pixel_stride = pixel_size_fits ? bands * element : 0;
  const bool row_size_fits =
      pixel_size_fits && pixel_stride == minimum_pixel_stride &&
      width <= maximum / pixel_stride;
  const size_t minimum_row_stride = row_size_fits ? width * pixel_stride : 0;
  const bool extent_fits = row_size_fits && row_stride >= minimum_row_stride &&
                           height - 1 <= maximum / row_stride &&
                           minimum_row_stride <=
                               maximum - (height - 1) * row_stride;
  const size_t minimum_extent =
      extent_fits ? (height - 1) * row_stride + minimum_row_stride : 0;
  if (!shape_fits_codec || !extent_fits || (bands > 1 && band_stride != element) ||
      destination_extent < minimum_extent) {
    set_library_error(error, error_capacity, kLibrary,
                      "validate packed destination", 2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }

  CUcontext context = nullptr;
  CUdevice device = 0;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr) {
    set_library_error(error, error_capacity, kLibrary,
                      "resolve current CUDA context", 2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  if (cuCtxGetDevice(&device) != CUDA_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "resolve current CUDA device", 2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  const cudaStream_t caller_stream =
      reinterpret_cast<cudaStream_t>(stream_value);
  unsigned int caller_stream_flags = 0;
  const cudaError_t stream_status =
      cudaStreamGetFlags(caller_stream, &caller_stream_flags);
  if (stream_status != cudaSuccess) {
    cuda_message(error, error_capacity, "validate caller CUDA stream",
                 stream_status);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  (void)caller_stream_flags;
  auto *decode = new (std::nothrow) CugeoRasterNvImageCodecDecode;
  if (decode == nullptr) {
    set_library_error(error, error_capacity, kLibrary,
                      "allocate nvImageCodec execution", 5);
    return NVIMGCODEC_STATUS_ALLOCATOR_FAILURE;
  }
  decode->context = context;
  decode->stream = caller_stream;
  nvimgcodecInstanceCreateInfo_t create_info =
      public_instance_create_info(extension_path);
  nvimgcodecStatus_t status =
      nvimgcodecInstanceCreate(&decode->instance, &create_info);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecInstanceCreate", status);
    destroy(decode);
    return status;
  }
  status = nvimgcodecCodeStreamCreateFromFile(
      decode->instance, &decode->code_stream, path, nullptr);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecCodeStreamCreateFromFile", status);
    destroy(decode);
    return status;
  }
  nvimgcodecImageInfo_t image_info{NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO,
                                    sizeof(nvimgcodecImageInfo_t), nullptr};
  status = nvimgcodecCodeStreamGetImageInfo(decode->code_stream, &image_info);
  if (status != NVIMGCODEC_STATUS_SUCCESS || image_info.num_planes == 0) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecCodeStreamGetImageInfo", status);
    destroy(decode);
    return status == NVIMGCODEC_STATUS_SUCCESS ? NVIMGCODEC_STATUS_BAD_CODESTREAM
                                               : status;
  }
  uint32_t parsed_channels = 0;
  for (uint32_t plane = 0; plane < image_info.num_planes; ++plane)
    parsed_channels += image_info.plane_info[plane].num_channels;
  nvimgcodecCodeStream_t *active_code_stream = &decode->code_stream;
  if (source_width != 0 || source_height != 0) {
    const bool region_fits =
        source_width != 0 && source_height != 0 &&
        source_x <= image_info.plane_info[0].width &&
        source_y <= image_info.plane_info[0].height &&
        source_width <= image_info.plane_info[0].width - source_x &&
        source_height <= image_info.plane_info[0].height - source_y &&
        source_x <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        source_y <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        source_width <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        source_height <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        source_x + source_width <=
            static_cast<size_t>(std::numeric_limits<int>::max()) &&
        source_y + source_height <=
            static_cast<size_t>(std::numeric_limits<int>::max());
    if (!region_fits || source_width != width || source_height != height) {
      set_library_error(error, error_capacity, kLibrary,
                        "validate decode region", 2);
      destroy(decode);
      return NVIMGCODEC_STATUS_INVALID_PARAMETER;
    }
    nvimgcodecCodeStreamView_t view{
        NVIMGCODEC_STRUCTURE_TYPE_CODE_STREAM_VIEW,
        sizeof(nvimgcodecCodeStreamView_t), nullptr};
    view.region.struct_type = NVIMGCODEC_STRUCTURE_TYPE_REGION;
    view.region.struct_size = sizeof(nvimgcodecRegion_t);
    view.region.ndim = 2;
    view.region.start[0] = static_cast<int>(source_y);
    view.region.start[1] = static_cast<int>(source_x);
    view.region.end[0] = static_cast<int>(source_y + source_height);
    view.region.end[1] = static_cast<int>(source_x + source_width);
    status = nvimgcodecCodeStreamGetSubCodeStream(
        decode->code_stream, &decode->sub_code_stream, &view);
    if (status != NVIMGCODEC_STATUS_SUCCESS) {
      set_library_error(error, error_capacity, kLibrary,
                        "nvimgcodecCodeStreamGetSubCodeStream", status);
      destroy(decode);
      return status;
    }
    active_code_stream = &decode->sub_code_stream;
    image_info = {NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO,
                  sizeof(nvimgcodecImageInfo_t), nullptr};
    status = nvimgcodecCodeStreamGetImageInfo(*active_code_stream, &image_info);
    if (status != NVIMGCODEC_STATUS_SUCCESS || image_info.num_planes == 0) {
      set_library_error(error, error_capacity, kLibrary,
                        "nvimgcodecCodeStreamGetImageInfo(region)", status);
      destroy(decode);
      return status == NVIMGCODEC_STATUS_SUCCESS
                 ? NVIMGCODEC_STATUS_BAD_CODESTREAM
                 : status;
    }
  }
  const bool dimensions_match =
      source_width == 0 ? (image_info.plane_info[0].width == width &&
                           image_info.plane_info[0].height == height)
                        : (source_width == width && source_height == height);
  if (!dimensions_match || parsed_channels != bands) {
    set_library_error(error, error_capacity, kLibrary,
                      "match codestream dimensions", 2);
    destroy(decode);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  image_info.sample_format = NVIMGCODEC_SAMPLEFORMAT_I_UNCHANGED;
  image_info.color_spec = NVIMGCODEC_COLORSPEC_UNCHANGED;
  image_info.num_planes = 1;
  image_info.plane_info[0].width = static_cast<uint32_t>(width);
  image_info.plane_info[0].height = static_cast<uint32_t>(height);
  image_info.plane_info[0].row_stride = row_stride;
  image_info.plane_info[0].num_channels = static_cast<uint32_t>(bands);
  image_info.plane_info[0].sample_type = sample_type(dtype);
  image_info.buffer = destination;
  image_info.buffer_kind = NVIMGCODEC_IMAGE_BUFFER_KIND_STRIDED_DEVICE;
  image_info.cuda_stream = reinterpret_cast<cudaStream_t>(stream_value);
  status = nvimgcodecImageCreate(decode->instance, &decode->image, &image_info);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary, "nvimgcodecImageCreate",
                      status);
    destroy(decode);
    return status;
  }

  nvimgcodecBackend_t backend{};
  nvimgcodecExecutionParams_t execution{};
  configure_gpu_only(&backend, &execution, device);
  status = nvimgcodecDecoderCreate(decode->instance, &decode->decoder, &execution,
                                   ":num_cuda_streams=1");
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecDecoderCreate", status);
    destroy(decode);
    return status;
  }
  nvimgcodecDecodeParams_t params{NVIMGCODEC_STRUCTURE_TYPE_DECODE_PARAMS,
                                   sizeof(nvimgcodecDecodeParams_t), nullptr};
  params.apply_exif_orientation = 0;
  status = nvimgcodecDecoderCanDecode(decode->decoder, active_code_stream,
                                      &decode->image, 1, &params,
                                      processing_status, 0);
  if (status != NVIMGCODEC_STATUS_SUCCESS ||
      *processing_status != NVIMGCODEC_PROCESSING_STATUS_SUCCESS) {
    if (error != nullptr && error_capacity != 0)
      std::snprintf(error, error_capacity,
                    "nvimgcodecDecoderCanDecode returned API status %d and "
                    "processing status 0x%x",
                    static_cast<int>(status),
                    static_cast<unsigned>(*processing_status));
    destroy(decode);
    return status == NVIMGCODEC_STATUS_SUCCESS
               ? NVIMGCODEC_STATUS_IMPLEMENTATION_UNSUPPORTED
               : status;
  }
  cudaError_t cuda_status =
      cudaEventCreateWithFlags(&decode->event, cudaEventDisableTiming);
  if (cuda_status != cudaSuccess) {
    cuda_message(error, error_capacity, "create nvImageCodec decode event",
                 cuda_status);
    destroy(decode);
    return NVIMGCODEC_STATUS_EXECUTION_FAILED;
  }
  status = nvimgcodecDecoderDecode(decode->decoder, active_code_stream,
                                   &decode->image, 1, &params, &decode->future);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    // A returned future may still have host work that can enqueue device work.
    // Observe it before draining the caller stream or ending the destination
    // lifetime. There is no execution owner to return on this error path.
    if (decode->future != nullptr) {
      decode->submitted = true;
      if (nvimgcodecFutureWaitForAll(decode->future) !=
          NVIMGCODEC_STATUS_SUCCESS)
        std::abort();
      decode->host_completion_observed = true;
    }
    const cudaError_t completion_status = cudaStreamSynchronize(caller_stream);
    if (completion_status == cudaSuccess)
      set_library_error(error, error_capacity, kLibrary,
                        "nvimgcodecDecoderDecode", status);
    else
      cuda_message(error, error_capacity,
                   "complete failed nvImageCodec decode submission",
                   completion_status);
    if (completion_status != cudaSuccess) std::abort();
    decode->completion_observed = true;
    destroy(decode);
    return completion_status == cudaSuccess
               ? status
               : NVIMGCODEC_STATUS_EXECUTION_FAILED;
  }
  // nvImageCodec's future is a host-work boundary. That work may enqueue the
  // actual decode on the output image's caller stream after Decode returns, so
  // record the completion event only after the future is ready. This public
  // correctness path intentionally makes enqueue host-synchronous; query/wait
  // remain the device-completion boundary.
  if (decode->future == nullptr) std::abort();
  decode->submitted = true;
  status = nvimgcodecFutureWaitForAll(decode->future);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    // Returning would end the Rust destination borrow without proving that the
    // future can no longer enqueue device work.
    std::abort();
  }
  decode->host_completion_observed = true;
  cuda_status = cudaEventRecord(decode->event, caller_stream);
  if (cuda_status != cudaSuccess) {
    const cudaError_t completion_status = cudaStreamSynchronize(caller_stream);
    if (completion_status == cudaSuccess)
      cuda_message(error, error_capacity, "record nvImageCodec decode event",
                   cuda_status);
    else
      cuda_message(error, error_capacity,
                   "complete failed nvImageCodec decode submission",
                   completion_status);
    if (completion_status != cudaSuccess) std::abort();
    decode->completion_observed = true;
    destroy(decode);
    return NVIMGCODEC_STATUS_EXECUTION_FAILED;
  }
  decode->event_recorded = true;
  *output = decode;
  return NVIMGCODEC_STATUS_SUCCESS;
}

extern "C" int cugeo_raster_nvimagecodec_decode_query_impl(void *value,
                                                        int *complete) {
  if (value == nullptr || complete == nullptr) return cudaErrorInvalidValue;
  auto *decode = static_cast<CugeoRasterNvImageCodecDecode *>(value);
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context != decode->context)
    return cudaErrorInvalidResourceHandle;
  if (!decode->submitted || !decode->host_completion_observed ||
      !decode->event_recorded)
    return cudaErrorInvalidResourceHandle;
  cudaError_t status = cudaEventQuery(decode->event);
  if (status == cudaSuccess) {
    decode->completion_observed = true;
    *complete = 1;
    return cudaSuccess;
  }
  if (status == cudaErrorNotReady) {
    *complete = 0;
    return cudaSuccess;
  }
  return status;
}

extern "C" int cugeo_raster_nvimagecodec_decode_wait_impl(void *value) {
  if (value == nullptr) return cudaErrorInvalidValue;
  auto *decode = static_cast<CugeoRasterNvImageCodecDecode *>(value);
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context != decode->context)
    return cudaErrorInvalidResourceHandle;
  if (!decode->submitted || !decode->host_completion_observed ||
      !decode->event_recorded)
    return cudaErrorInvalidResourceHandle;
  const cudaError_t status = cudaEventSynchronize(decode->event);
  if (status == cudaSuccess) decode->completion_observed = true;
  return status;
}

extern "C" int cugeo_raster_nvimagecodec_decode_close_impl(void *value) {
  return close_decode(static_cast<CugeoRasterNvImageCodecDecode *>(value));
}

extern "C" CUGEO_RASTER_INTERNAL int
cugeo_raster_nvimagecodec_decode_processing_status_impl(
    void *value, uint32_t *processing_status, size_t *status_count) {
  if (value == nullptr || processing_status == nullptr ||
      status_count == nullptr)
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  auto *decode = static_cast<CugeoRasterNvImageCodecDecode *>(value);
  CUcontext context = nullptr;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context != decode->context ||
      !decode->host_completion_observed || !decode->completion_observed)
    return NVIMGCODEC_STATUS_EXECUTION_FAILED;
  if (*status_count < 1) {
    *status_count = 1;
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  if (!decode->processing_status_observed) {
    size_t count = 1;
    nvimgcodecProcessingStatus_t final_status =
        NVIMGCODEC_PROCESSING_STATUS_UNKNOWN;
    const nvimgcodecStatus_t status = nvimgcodecFutureGetProcessingStatus(
        decode->future, &final_status, &count);
    if (status != NVIMGCODEC_STATUS_SUCCESS || count != 1) return status;
    decode->final_processing_status = final_status;
    decode->processing_status_observed = true;
  }
  *processing_status = decode->final_processing_status;
  *status_count = 1;
  return NVIMGCODEC_STATUS_SUCCESS;
}

extern "C" void cugeo_raster_nvimagecodec_decode_release_impl(void *value) {
  destroy(static_cast<CugeoRasterNvImageCodecDecode *>(value));
}
