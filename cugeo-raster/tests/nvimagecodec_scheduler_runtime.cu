// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Direct nvImageCodec 0.9 scheduler regression probe. This is intentionally
// separate from cugeo-raster's API: it proves the external runtime's two-CPU-thread
// hang without exposing or promoting a scheduler control in cugeo-raster.
#include <nvimgcodec.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  const int cpu_threads = std::atoi(argv[3]);
  if (cpu_threads != 1 && cpu_threads != 2) return 2;
  if (cudaSetDevice(0) != cudaSuccess) return 3;
  cudaStream_t stream = nullptr;
  void *destination = nullptr;
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
      cudaMalloc(&destination, 36) != cudaSuccess)
    return 4;

  nvimgcodecInstanceCreateInfo_t create_info{
      NVIMGCODEC_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      sizeof(nvimgcodecInstanceCreateInfo_t), nullptr};
  create_info.load_builtin_modules = 1;
  create_info.load_extension_modules = 1;
  create_info.extension_modules_path = argv[2];
  nvimgcodecInstance_t instance = nullptr;
  if (nvimgcodecInstanceCreate(&instance, &create_info) !=
      NVIMGCODEC_STATUS_SUCCESS)
    return 5;
  nvimgcodecCodeStream_t code_stream = nullptr;
  if (nvimgcodecCodeStreamCreateFromFile(instance, &code_stream, argv[1],
                                          nullptr) !=
      NVIMGCODEC_STATUS_SUCCESS)
    return 6;
  nvimgcodecCodeStreamView_t view{NVIMGCODEC_STRUCTURE_TYPE_CODE_STREAM_VIEW,
                                   sizeof(nvimgcodecCodeStreamView_t), nullptr};
  view.region.struct_type = NVIMGCODEC_STRUCTURE_TYPE_REGION;
  view.region.struct_size = sizeof(nvimgcodecRegion_t);
  view.region.ndim = 2;
  view.region.start[0] = 20;
  view.region.start[1] = 10;
  view.region.end[0] = 22;
  view.region.end[1] = 13;
  nvimgcodecCodeStream_t sub_stream = nullptr;
  if (nvimgcodecCodeStreamGetSubCodeStream(code_stream, &sub_stream, &view) !=
      NVIMGCODEC_STATUS_SUCCESS)
    return 7;
  nvimgcodecImageInfo_t image_info{NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO,
                                    sizeof(nvimgcodecImageInfo_t), nullptr};
  if (nvimgcodecCodeStreamGetImageInfo(sub_stream, &image_info) !=
      NVIMGCODEC_STATUS_SUCCESS)
    return 8;
  image_info.sample_format = NVIMGCODEC_SAMPLEFORMAT_I_UNCHANGED;
  image_info.color_spec = NVIMGCODEC_COLORSPEC_UNCHANGED;
  image_info.num_planes = 1;
  image_info.plane_info[0].width = 3;
  image_info.plane_info[0].height = 2;
  image_info.plane_info[0].row_stride = 18;
  image_info.plane_info[0].num_channels = 3;
  image_info.plane_info[0].sample_type = NVIMGCODEC_SAMPLE_DATA_TYPE_UINT16;
  image_info.plane_info[0].precision = 16;
  image_info.buffer = destination;
  image_info.buffer_kind = NVIMGCODEC_IMAGE_BUFFER_KIND_STRIDED_DEVICE;
  image_info.cuda_stream = stream;
  nvimgcodecImage_t image = nullptr;
  if (nvimgcodecImageCreate(instance, &image, &image_info) !=
      NVIMGCODEC_STATUS_SUCCESS)
    return 9;

  nvimgcodecBackend_t backend{NVIMGCODEC_STRUCTURE_TYPE_BACKEND,
                               sizeof(nvimgcodecBackend_t), nullptr};
  backend.kind = NVIMGCODEC_BACKEND_KIND_GPU_ONLY;
  backend.params = {NVIMGCODEC_STRUCTURE_TYPE_BACKEND_PARAMS,
                    sizeof(nvimgcodecBackendParams_t), nullptr, 1.0f,
                    NVIMGCODEC_LOAD_HINT_POLICY_FIXED};
  nvimgcodecExecutionParams_t execution{
      NVIMGCODEC_STRUCTURE_TYPE_EXECUTION_PARAMS,
      sizeof(nvimgcodecExecutionParams_t), nullptr};
  execution.device_id = NVIMGCODEC_DEVICE_CURRENT;
  execution.max_num_cpu_threads = cpu_threads;
  execution.pre_init = 0;
  execution.skip_pre_sync = 0;
  execution.num_backends = 1;
  execution.backends = &backend;
  nvimgcodecDecoder_t decoder = nullptr;
  if (nvimgcodecDecoderCreate(instance, &decoder, &execution,
                               ":num_cuda_streams=1") !=
      NVIMGCODEC_STATUS_SUCCESS)
    return 10;
  nvimgcodecDecodeParams_t params{NVIMGCODEC_STRUCTURE_TYPE_DECODE_PARAMS,
                                   sizeof(nvimgcodecDecodeParams_t), nullptr};
  params.apply_exif_orientation = 0;
  nvimgcodecProcessingStatus_t support = NVIMGCODEC_PROCESSING_STATUS_UNKNOWN;
  const auto can_decode = nvimgcodecDecoderCanDecode(
      decoder, &sub_stream, &image, 1, &params, &support, 0);
  std::fprintf(stderr, "threads=%d can_decode=%d support=0x%x\n", cpu_threads,
               static_cast<int>(can_decode), static_cast<unsigned>(support));
  if (can_decode != NVIMGCODEC_STATUS_SUCCESS ||
      support != NVIMGCODEC_PROCESSING_STATUS_SUCCESS)
    return 11;
  nvimgcodecFuture_t future = nullptr;
  const auto decode_status = nvimgcodecDecoderDecode(
      decoder, &sub_stream, &image, 1, &params, &future);
  std::fprintf(stderr, "threads=%d decode=%d\n", cpu_threads,
               static_cast<int>(decode_status));
  if (decode_status != NVIMGCODEC_STATUS_SUCCESS) return 12;
  if (cudaStreamSynchronize(stream) != cudaSuccess) return 13;
  size_t count = 1;
  nvimgcodecProcessingStatus_t final_status =
      NVIMGCODEC_PROCESSING_STATUS_UNKNOWN;
  const auto future_status =
      nvimgcodecFutureGetProcessingStatus(future, &final_status, &count);
  std::fprintf(stderr,
               "threads=%d future=%d count=%zu processing=0x%x\n",
               cpu_threads, static_cast<int>(future_status), count,
               static_cast<unsigned>(final_status));
  std::array<unsigned short, 18> output{};
  if (cudaMemcpy(output.data(), destination, 36, cudaMemcpyDeviceToHost) !=
      cudaSuccess)
    return 14;
  const std::array<unsigned short, 18> expected{
      809, 555, 335, 816, 554, 329, 815, 556, 341,
      803, 555, 330, 801, 550, 331, 791, 543, 333};
  if (future_status != NVIMGCODEC_STATUS_SUCCESS || count != 1 ||
      final_status != NVIMGCODEC_PROCESSING_STATUS_SUCCESS ||
      output != expected)
    return 15;

  nvimgcodecFutureDestroy(future);
  nvimgcodecDecoderDestroy(decoder);
  nvimgcodecImageDestroy(image);
  nvimgcodecCodeStreamDestroy(sub_stream);
  nvimgcodecCodeStreamDestroy(code_stream);
  nvimgcodecInstanceDestroy(instance);
  cudaFree(destination);
  cudaStreamDestroy(stream);
  return 0;
}
