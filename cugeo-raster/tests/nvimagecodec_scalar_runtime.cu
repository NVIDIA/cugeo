// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone CUDA diagnostic for the scalar completion gate. It intentionally
// stays outside the default test build so hosts without CUDA/nvImageCodec do
// not load codec libraries. Build it against libcugeo_raster and run it under an
// external `timeout`; the two positional arguments are the UInt16 C3 fixture
// and an extension discovery directory, or `--default` to pass public-ABI
// NULL and exercise nvImageCodec's documented default discovery.
#include "cugeo/raster/raster.h"
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

[[noreturn]] void fail(const char *operation, const char *detail) {
  std::fprintf(stderr, "[nvimagecodec-scalar] %s failed: %s\n", operation,
               detail);
  std::exit(1);
}

void stage(const char *name) {
  std::fprintf(stderr, "[nvimagecodec-scalar] %s\n", name);
  std::fflush(stderr);
}

void cuda_ok(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

void cugeo_raster_ok(cugeo_raster_error_code status, const cugeo_raster_error &error,
                 const char *operation) {
  if (status != CUGEO_RASTER_SUCCESS)
    fail(operation, error.message[0] == '\0' ? "unknown cugeo-raster error"
                                              : error.message);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 3 && argc != 4) {
    std::fprintf(stderr,
                 "usage: %s FIXTURE.tif {NVIMAGECODEC_EXTENSIONS|--default} "
                 "[--full]\n",
                 argv[0]);
    return 2;
  }
  const bool full = argc == 4 && std::strcmp(argv[3], "--full") == 0;
  if (argc == 4 && !full) return 2;
  const char *extension_path =
      std::strcmp(argv[2], "--default") == 0 ? nullptr : argv[2];
  int device_count = 0;
  const cudaError_t count_status = cudaGetDeviceCount(&device_count);
  if (count_status != cudaSuccess || device_count == 0) {
    std::fprintf(stderr, "SKIP: no visible CUDA device: %s\n",
                 cudaGetErrorString(count_status));
    return 77;
  }
  cuda_ok(cudaSetDevice(0), "cudaSetDevice");
  cudaStream_t stream = nullptr;
  cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
          "cudaStreamCreateWithFlags");

  const size_t width = full ? 1001 : 3;
  const size_t height = full ? 1001 : 2;
  constexpr size_t bands = 3;
  const size_t x = full ? 0 : 10;
  const size_t y = full ? 0 : 20;
  const cugeo_raster_window window{sizeof(cugeo_raster_window), 0, x, y, width, height};
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_dataset *dataset = nullptr;
  cugeo_raster_ok(cugeo_raster_dataset_open_v1(argv[1], &dataset, &error), error,
              "cugeo_raster_dataset_open_v1");
  std::vector<uint16_t> native(width * height * bands, 0);
  cugeo_raster_native_raster_v1 native_destination{};
  native_destination.abi_size = sizeof(native_destination);
  native_destination.sample_type = CUGEO_RASTER_SAMPLE_UINT16;
  native_destination.residency = CUGEO_RASTER_RESIDENCY_HOST;
  native_destination.data = native.data();
  native_destination.extent_bytes = native.size() * sizeof(uint16_t);
  native_destination.width = width;
  native_destination.height = height;
  native_destination.bands = bands;
  native_destination.row_stride_bytes = width * bands * sizeof(uint16_t);
  native_destination.pixel_stride_bytes = bands * sizeof(uint16_t);
  native_destination.band_stride_bytes = sizeof(uint16_t);
  cugeo_raster_ok(cugeo_raster_dataset_read_host_v1(
                  dataset, 0, &window, &native_destination, &error),
              error, "cugeo_raster_dataset_read_host_v1");
  cugeo_raster_dataset_release_v1(dataset);
  uint16_t *device = nullptr;
  cuda_ok(cudaMalloc(&device, native.size() * sizeof(uint16_t)),
          "cudaMalloc(destination)");
  cuda_ok(cudaMemsetAsync(device, 0xa5, native.size() * sizeof(uint16_t), stream),
          "cudaMemsetAsync(destination)");
  cugeo_raster_raster destination{
      sizeof(cugeo_raster_raster), CUGEO_RASTER_UINT16, device,
      native.size() * sizeof(uint16_t), width, height, bands,
      width * bands * sizeof(uint16_t), bands * sizeof(uint16_t),
      sizeof(uint16_t)};
  cugeo_raster_nvimagecodec_decode *decode = nullptr;
  stage(full ? "enqueue 1001x1001 UInt16 C3 image"
             : "enqueue 3x2 UInt16 C3 ROI");
  const cugeo_raster_error_code decode_status =
      full ? cugeo_raster_decode_nvimagecodec(
                 argv[1], extension_path, &destination,
                 reinterpret_cast<uintptr_t>(stream), &decode, &error)
           : cugeo_raster_decode_nvimagecodec_window(
                 argv[1], extension_path, &window, &destination,
                 reinterpret_cast<uintptr_t>(stream), &decode, &error);
  cugeo_raster_ok(decode_status,
              error, "cugeo_raster_decode_nvimagecodec_window");
  stage("wait for device completion");
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_wait(decode, &error), error,
              "cugeo_raster_nvimagecodec_decode_wait");
  std::vector<uint16_t> decoded(native.size(), 0);
  cuda_ok(cudaMemcpyAsync(decoded.data(), device,
                          decoded.size() * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost, stream),
          "cudaMemcpyAsync(result)");
  cuda_ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize(result)");
  if (decoded != native)
    fail("nvImageCodec oracle", "pixels differ from native TIFF");
  cugeo_raster_nvimagecodec_decode_release(decode);
  cuda_ok(cudaFree(device), "cudaFree(destination)");
  cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  if (!full) {
    std::fprintf(stderr, "[nvimagecodec-scalar] values=");
    for (size_t index = 0; index < decoded.size(); ++index)
      std::fprintf(stderr, "%s%u", index == 0 ? "" : ",",
                   static_cast<unsigned>(decoded[index]));
    std::fputc('\n', stderr);
  }
  stage("PASS exact native TIFF agreement");
  return 0;
}
