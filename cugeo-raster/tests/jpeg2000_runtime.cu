// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Standalone GPU qualification for the explicit JPEG2000 source API. Build
// and run only through tools/test-jpeg2000.sh under an external timeout.
#include "cugeo/raster/raster.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

[[noreturn]] void fail(const char *operation, const std::string &detail) {
  std::fprintf(stderr, "[jpeg2000] %s failed: %s\n", operation,
               detail.c_str());
  std::exit(1);
}

void stage(const char *name) {
  std::fprintf(stderr, "[jpeg2000] %s\n", name);
  std::fflush(stderr);
}

void cuda_ok(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) fail(operation, cudaGetErrorString(status));
}

void driver_ok(CUresult status, const char *operation) {
  if (status == CUDA_SUCCESS) return;
  const char *detail = nullptr;
  cuGetErrorString(status, &detail);
  fail(operation, detail == nullptr ? "unknown CUDA driver error" : detail);
}

void cugeo_raster_ok(cugeo_raster_error_code status, const cugeo_raster_error &error,
                 const char *operation) {
  if (status != CUGEO_RASTER_SUCCESS)
    fail(operation, error.message[0] == '\0' ? "unknown cugeo-raster error"
                                              : error.message);
}

std::vector<uint8_t> read_file(const char *path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) fail("open oracle", path);
  const std::streamsize length = input.tellg();
  if (length < 0) fail("size oracle", path);
  input.seekg(0);
  std::vector<uint8_t> bytes(static_cast<size_t>(length));
  if (!input.read(reinterpret_cast<char *>(bytes.data()), length))
    fail("read oracle", path);
  return bytes;
}

std::string explanation(cugeo_raster_nvimagecodec_decode *decode,
                        cugeo_raster_error *error) {
  size_t required = 0;
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_explain(
                  decode, nullptr, 0, &required, error),
              *error, "cugeo_raster_nvimagecodec_decode_explain(size)");
  std::vector<char> buffer(required);
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_explain(
                  decode, buffer.data(), buffer.size(), &required, error),
              *error, "cugeo_raster_nvimagecodec_decode_explain(copy)");
  return buffer.data();
}

struct Fixture {
  const char *path;
  const char *oracle_path;
  size_t width;
  size_t height;
  size_t components;
  size_t sample_bytes;
  uint32_t dtype;
  uint32_t precision;
  uint32_t container;
  uint32_t metadata_authority;
  double origin_x;
  double origin_y;
};

void check_info(cugeo_raster_jpeg2000_source *source, const Fixture &fixture,
                cugeo_raster_error *error) {
  cugeo_raster_jpeg2000_info_v1 info{};
  info.abi_size = sizeof(info);
  cugeo_raster_ok(cugeo_raster_jpeg2000_source_info_v1(source, &info, error), *error,
              "cugeo_raster_jpeg2000_source_info_v1");
  if (info.width != fixture.width || info.height != fixture.height ||
      info.components != fixture.components || info.dtype != fixture.dtype ||
      info.precision != fixture.precision ||
      info.container != fixture.container ||
      info.metadata_authority != fixture.metadata_authority ||
      info.codec != CUGEO_RASTER_JPEG2000_CODEC_JPEG2000)
    fail("JPEG2000 metadata", "native record differs from fixture manifest");
  cugeo_raster_georeference_v1 georeference{};
  georeference.abi_size = sizeof(georeference);
  cugeo_raster_ok(cugeo_raster_jpeg2000_source_georeference_v1(
                  source, &georeference, error),
              *error, "cugeo_raster_jpeg2000_source_georeference_v1");
  if (fixture.metadata_authority == CUGEO_RASTER_JPEG2000_METADATA_NONE) {
    if (georeference.has_transform != 0 || georeference.has_epsg != 0 ||
        georeference.has_nodata != 0 ||
        georeference.pixel_interpretation != CUGEO_RASTER_PIXEL_INTERPRETATION_ABSENT)
      fail("raw J2K georeference", "metadata was not absent");
  } else if (georeference.has_transform != 1 ||
             georeference.has_epsg != 1 || georeference.epsg != 32631 ||
             georeference.has_nodata != 0 ||
             georeference.pixel_interpretation != CUGEO_RASTER_PIXEL_INTERPRETATION_AREA) {
    fail("GeoJP2 georeference", "transform/CRS/pixel interpretation missing");
  } else {
    const double expected[] = {fixture.origin_x, 10.0, 0.0,
                               fixture.origin_y, 0.0, -10.0};
    if (!std::equal(std::begin(expected), std::end(expected),
                    georeference.transform))
      fail("GeoJP2 georeference", "affine transform differs from oracle");
  }
}

void check_decode(cugeo_raster_jpeg2000_source *source, const Fixture &fixture,
                  const std::vector<uint8_t> &oracle,
                  const cugeo_raster_window *window, cudaStream_t stream,
                  bool context_mismatch_probe) {
  const size_t x = window == nullptr ? 0 : window->x;
  const size_t y = window == nullptr ? 0 : window->y;
  const size_t width = window == nullptr ? fixture.width : window->width;
  const size_t height = window == nullptr ? fixture.height : window->height;
  const size_t pixel_bytes = fixture.components * fixture.sample_bytes;
  const size_t row_bytes = width * pixel_bytes;
  void *device = nullptr;
  size_t pitch = 0;
  cuda_ok(cudaMallocPitch(&device, &pitch, row_bytes, height),
          "cudaMallocPitch(JPEG2000 destination)");
  cuda_ok(cudaMemsetAsync(device, 0xa5, pitch * height, stream),
          "cudaMemsetAsync(JPEG2000 destination)");
  cugeo_raster_raster destination{sizeof(cugeo_raster_raster),
                              fixture.dtype,
                              device,
                              pitch * height,
                              width,
                              height,
                              fixture.components,
                              pitch,
                              pixel_bytes,
                              fixture.sample_bytes};
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_nvimagecodec_decode *decode = nullptr;
  cugeo_raster_ok(cugeo_raster_jpeg2000_source_read_device_v1(
                  source, window, &destination,
                  reinterpret_cast<uintptr_t>(stream), nullptr, 0, &decode, &error),
              error, "cugeo_raster_jpeg2000_source_read_device_v1");
  if (decode == nullptr) fail("JPEG2000 enqueue", "returned a null execution");

  int complete = 0;
  if (context_mismatch_probe) {
    CUcontext owner = nullptr;
    CUcontext popped = nullptr;
    driver_ok(cuCtxGetCurrent(&owner), "cuCtxGetCurrent");
    driver_ok(cuCtxPopCurrent(&popped), "cuCtxPopCurrent");
    if (popped != owner || owner == nullptr)
      fail("CUDA context mismatch setup", "unexpected popped context");
    const cugeo_raster_error_code mismatch =
        cugeo_raster_nvimagecodec_decode_query(decode, &complete, &error);
    if (mismatch != CUGEO_RASTER_CUDA_UNAVAILABLE && mismatch != CUGEO_RASTER_CUDA_ERROR)
      fail("CUDA context mismatch", "query did not fail explicitly");
    driver_ok(cuCtxPushCurrent(owner), "cuCtxPushCurrent");
  }
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_query(decode, &complete, &error),
              error, "cugeo_raster_nvimagecodec_decode_query");
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_wait(decode, &error), error,
              "cugeo_raster_nvimagecodec_decode_wait");

  const std::string diagnostic = explanation(decode, &error);
  const std::string expected_container =
      std::string("\"container\":\"") +
      (fixture.container == CUGEO_RASTER_JPEG2000_CONTAINER_JP2 ? "jp2" : "j2k") +
      "\"";
  const std::string expected_authority =
      std::string("\"metadata_authority\":\"") +
      (fixture.metadata_authority == CUGEO_RASTER_JPEG2000_METADATA_GEOJP2
           ? "geojp2"
           : "none") +
      "\"";
  const std::vector<std::string> required_diagnostics{
      expected_container,
      expected_authority,
      "\"codec\":\"jpeg2000\"",
      "\"backend\":\"nvimagecodec/nvjpeg2000\"",
      "\"layout\":\"pitched-bip\"",
      "\"conversion\":\"none\"",
      "\"fallback\":false",
      "\"processing_status\":1",
      "\"host_submission_complete\":true",
      "\"device_complete\":true"};
  for (const std::string &required : required_diagnostics) {
    if (diagnostic.find(required) == std::string::npos)
      fail("JPEG2000 diagnostic", "missing " + required + " in " + diagnostic);
  }

  std::vector<uint8_t> decoded(pitch * height);
  cuda_ok(cudaMemcpyAsync(decoded.data(), device, decoded.size(),
                          cudaMemcpyDeviceToHost, stream),
          "cudaMemcpyAsync(JPEG2000 result)");
  cuda_ok(cudaStreamSynchronize(stream),
          "cudaStreamSynchronize(JPEG2000 result)");
  const size_t source_row_bytes = fixture.width * pixel_bytes;
  for (size_t row = 0; row < height; ++row) {
    const uint8_t *actual = decoded.data() + row * pitch;
    const uint8_t *expected =
        oracle.data() + (y + row) * source_row_bytes + x * pixel_bytes;
    if (!std::equal(actual, actual + row_bytes, expected))
      fail("JPEG2000 oracle", "decoded pixels differ from JP2OpenJPEG bytes");
    if (!std::all_of(actual + row_bytes, actual + pitch,
                     [](uint8_t value) { return value == 0xa5; }))
      fail("JPEG2000 row padding", "codec modified pitched padding");
  }
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_close_v1(&decode, &error), error,
              "cugeo_raster_nvimagecodec_decode_close_v1");
  if (decode != nullptr) fail("JPEG2000 close", "did not clear execution handle");
  cuda_ok(cudaFree(device), "cudaFree(JPEG2000 destination)");
}

void check_fixture(const Fixture &fixture, cudaStream_t stream,
                   bool context_mismatch_probe) {
  stage(fixture.path);
  const std::vector<uint8_t> oracle = read_file(fixture.oracle_path);
  const size_t expected_bytes = fixture.width * fixture.height *
                                fixture.components * fixture.sample_bytes;
  if (oracle.size() != expected_bytes)
    fail("oracle size", "does not match fixture shape");
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_jpeg2000_source *source = nullptr;
  cugeo_raster_ok(cugeo_raster_jpeg2000_source_open_v1(fixture.path, &source, &error),
              error, "cugeo_raster_jpeg2000_source_open_v1");
  check_info(source, fixture, &error);
  check_decode(source, fixture, oracle, nullptr, stream,
               context_mismatch_probe);
  const cugeo_raster_window roi{sizeof(cugeo_raster_window), 0, 3, 4, 7, 5};
  check_decode(source, fixture, oracle, &roi, stream, false);
  // Repeated sequential submission is part of the scalar ownership contract.
  check_decode(source, fixture, oracle, &roi, stream, false);
  cugeo_raster_ok(cugeo_raster_jpeg2000_source_close_v1(&source, &error), error,
              "cugeo_raster_jpeg2000_source_close_v1");
  if (source != nullptr) fail("JPEG2000 source close", "did not clear handle");
}

void check_missing_extension(const Fixture &fixture, cudaStream_t stream) {
  const size_t bytes = fixture.width * fixture.height * fixture.components *
                       fixture.sample_bytes;
  void *device = nullptr;
  cuda_ok(cudaMalloc(&device, bytes), "cudaMalloc(missing extension)");
  cuda_ok(cudaMemsetAsync(device, 0xa5, bytes, stream),
          "cudaMemsetAsync(missing extension)");
  cugeo_raster_raster destination{sizeof(cugeo_raster_raster),
                              fixture.dtype,
                              device,
                              bytes,
                              fixture.width,
                              fixture.height,
                              fixture.components,
                              fixture.width * fixture.components *
                                  fixture.sample_bytes,
                              fixture.components * fixture.sample_bytes,
                              fixture.sample_bytes};
  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_nvimagecodec_decode *decode = nullptr;
  const cugeo_raster_error_code status = cugeo_raster_decode_nvimagecodec(
      fixture.path, "/definitely/missing/cugeo-raster-nvjpeg2000-extensions",
      &destination, reinterpret_cast<uintptr_t>(stream), &decode, &error);
  if (status == CUGEO_RASTER_SUCCESS || decode != nullptr)
    fail("missing nvJPEG2000 extension", "decode unexpectedly succeeded");
  std::vector<uint8_t> untouched(bytes);
  cuda_ok(cudaMemcpyAsync(untouched.data(), device, bytes,
                          cudaMemcpyDeviceToHost, stream),
          "cudaMemcpyAsync(missing extension)");
  cuda_ok(cudaStreamSynchronize(stream),
          "cudaStreamSynchronize(missing extension)");
  if (!std::all_of(untouched.begin(), untouched.end(),
                   [](uint8_t value) { return value == 0xa5; }))
    fail("missing nvJPEG2000 extension", "destination was modified");
  cuda_ok(cudaFree(device), "cudaFree(missing extension)");
}

void check_corrupt_processing_status(const Fixture &fixture,
                                     cudaStream_t stream) {
  std::vector<uint8_t> encoded = read_file(fixture.path);
  if (encoded.size() < 64)
    fail("corrupt codestream setup", "fixture is unexpectedly small");
  char temporary[] = "/tmp/cugeo-raster-corrupt-j2k-XXXXXX";
  const int descriptor = mkstemp(temporary);
  if (descriptor < 0)
    fail("mkstemp(corrupt codestream)", std::strerror(errno));
  size_t written = 0;
  while (written < encoded.size()) {
    const ssize_t count =
        write(descriptor, encoded.data() + written, encoded.size() - written);
    if (count <= 0)
      fail("write(corrupt codestream)", std::strerror(errno));
    written += static_cast<size_t>(count);
  }
  if (close(descriptor) != 0)
    fail("close(corrupt codestream)", std::strerror(errno));

  cugeo_raster_error error{};
  error.abi_size = sizeof(error);
  cugeo_raster_jpeg2000_source *source = nullptr;
  cugeo_raster_ok(cugeo_raster_jpeg2000_source_open_v1(temporary, &source, &error),
              error, "open before codestream corruption");
  if (truncate(temporary, static_cast<off_t>(encoded.size() - 24)) != 0)
    fail("truncate(corrupt codestream)", std::strerror(errno));

  const size_t bytes = fixture.width * fixture.height * fixture.components *
                       fixture.sample_bytes;
  void *device = nullptr;
  cuda_ok(cudaMalloc(&device, bytes), "cudaMalloc(corrupt codestream)");
  cuda_ok(cudaMemsetAsync(device, 0xa5, bytes, stream),
          "cudaMemsetAsync(corrupt codestream)");
  cugeo_raster_raster destination{sizeof(cugeo_raster_raster),
                              fixture.dtype,
                              device,
                              bytes,
                              fixture.width,
                              fixture.height,
                              fixture.components,
                              fixture.width * fixture.components *
                                  fixture.sample_bytes,
                              fixture.components * fixture.sample_bytes,
                              fixture.sample_bytes};
  cugeo_raster_nvimagecodec_decode *decode = nullptr;
  cugeo_raster_ok(cugeo_raster_jpeg2000_source_read_device_v1(
                  source, nullptr, &destination,
                  reinterpret_cast<uintptr_t>(stream), nullptr, 0, &decode, &error),
              error, "submit corrupt codestream");
  if (decode == nullptr)
    fail("corrupt codestream", "submission returned no execution owner");
  const cugeo_raster_error_code wait_status =
      cugeo_raster_nvimagecodec_decode_wait(decode, &error);
  if (wait_status == CUGEO_RASTER_SUCCESS || error.code != CUGEO_RASTER_IO_ERROR)
    fail("corrupt codestream", "final processing failure was not reported");
  const std::string diagnostic = explanation(decode, &error);
  if (diagnostic.find("\"fallback\":false") == std::string::npos)
    fail("corrupt codestream", "diagnostic did not prohibit fallback");
  cugeo_raster_ok(cugeo_raster_nvimagecodec_decode_close_v1(&decode, &error), error,
              "close corrupt codestream execution");
  cugeo_raster_ok(cugeo_raster_jpeg2000_source_close_v1(&source, &error), error,
              "close corrupt codestream source");
  cuda_ok(cudaFree(device), "cudaFree(corrupt codestream)");
  if (unlink(temporary) != 0)
    fail("unlink(corrupt codestream)", std::strerror(errno));
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 7) {
    std::fprintf(stderr,
                 "usage: %s U8.jp2 U8.oracle U16.jp2 U16.oracle RAW.j2k "
                 "RAW.oracle\n",
                 argv[0]);
    return 2;
  }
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
  const Fixture fixtures[] = {
      {argv[1], argv[2], 32, 24, 1, 1, CUGEO_RASTER_UINT8, 8,
       CUGEO_RASTER_JPEG2000_CONTAINER_JP2, CUGEO_RASTER_JPEG2000_METADATA_GEOJP2,
       590590.0, 5790520.0},
      {argv[3], argv[4], 40, 28, 3, 2, CUGEO_RASTER_UINT16, 16,
       CUGEO_RASTER_JPEG2000_CONTAINER_JP2, CUGEO_RASTER_JPEG2000_METADATA_GEOJP2,
       590690.0, 5790400.0},
      {argv[5], argv[6], 32, 24, 1, 1, CUGEO_RASTER_UINT8, 8,
       CUGEO_RASTER_JPEG2000_CONTAINER_J2K, CUGEO_RASTER_JPEG2000_METADATA_NONE, 0.0,
       0.0},
  };
  for (size_t index = 0; index < 3; ++index)
    check_fixture(fixtures[index], stream, index == 0);
  check_missing_extension(fixtures[0], stream);
  check_corrupt_processing_status(fixtures[2], stream);
  cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
  stage("PASS exact full/ROI/repeated/pitched/context/lifecycle and explicit-failure qualification");
  return 0;
}
