// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <nvjpeg2k.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace {
std::atomic<unsigned long long> handles_created{0}, handles_destroyed{0}, states_created{0}, states_destroyed{0}, decoded{0}, parser_created{0}, parsed{0}, mismatches{0};
std::atomic<uintptr_t> first_handle{0}, first_state{0};
void remember(std::atomic<uintptr_t>& first, uintptr_t value) {
  uintptr_t expected = 0;
  if (!first.compare_exchange_strong(expected, value) && expected != value) ++mismatches;
}
template<class T> T next(const char* name) {
  void* symbol = dlsym(RTLD_NEXT, name);
  if (!symbol) std::abort();
  return reinterpret_cast<T>(symbol);
}
__attribute__((destructor)) void report() {
  const char* path = std::getenv("CUGEO_SESSION_IO_AUDIT");
  if (!path || !handles_created.load()) return;
  FILE* file = std::fopen(path, "w");
  if (!file) std::abort();
  std::fprintf(file, "{\"pid\":%d,\"handles_created\":%llu,\"handles_destroyed\":%llu,\"states_created\":%llu,\"states_destroyed\":%llu,\"decode_image_calls\":%llu,\"parser_created\":%llu,\"parse_calls\":%llu,\"handle\":%llu,\"decode_state\":%llu,\"identity_mismatches\":%llu}\n",
      int(getpid()), handles_created.load(), handles_destroyed.load(), states_created.load(), states_destroyed.load(), decoded.load(), parser_created.load(), parsed.load(),
      static_cast<unsigned long long>(first_handle.load()), static_cast<unsigned long long>(first_state.load()), mismatches.load());
  if (std::fclose(file)) std::abort();
}
}
extern "C" nvjpeg2kStatus_t nvjpeg2kCreateV2(nvjpeg2kBackend_t backend, nvjpeg2kDeviceAllocatorV2_t* device, nvjpeg2kPinnedAllocatorV2_t* pinned, nvjpeg2kHandle_t* handle) {
  static auto call = next<decltype(&nvjpeg2kCreateV2)>("nvjpeg2kCreateV2");
  auto status = call(backend, device, pinned, handle);
  if (status == NVJPEG2K_STATUS_SUCCESS) { ++handles_created; remember(first_handle, reinterpret_cast<uintptr_t>(*handle)); }
  return status;
}
extern "C" nvjpeg2kStatus_t nvjpeg2kDestroy(nvjpeg2kHandle_t handle) {
  static auto call = next<decltype(&nvjpeg2kDestroy)>("nvjpeg2kDestroy");
  auto status = call(handle); if (status == NVJPEG2K_STATUS_SUCCESS) ++handles_destroyed; return status;
}
extern "C" nvjpeg2kStatus_t nvjpeg2kDecodeStateCreate(nvjpeg2kHandle_t handle, nvjpeg2kDecodeState_t* state) {
  static auto call = next<decltype(&nvjpeg2kDecodeStateCreate)>("nvjpeg2kDecodeStateCreate");
  auto status = call(handle, state);
  if (status == NVJPEG2K_STATUS_SUCCESS) {++states_created; remember(first_state, reinterpret_cast<uintptr_t>(*state));}
  return status;
}
extern "C" nvjpeg2kStatus_t nvjpeg2kDecodeStateDestroy(nvjpeg2kDecodeState_t state) {
  static auto call = next<decltype(&nvjpeg2kDecodeStateDestroy)>("nvjpeg2kDecodeStateDestroy");
  auto status = call(state); if (status == NVJPEG2K_STATUS_SUCCESS) ++states_destroyed; return status;
}
extern "C" nvjpeg2kStatus_t nvjpeg2kDecodeImage(nvjpeg2kHandle_t handle, nvjpeg2kDecodeState_t state, nvjpeg2kStream_t input, nvjpeg2kDecodeParams_t params, nvjpeg2kImage_t* output, cudaStream_t stream) {
  static auto call = next<decltype(&nvjpeg2kDecodeImage)>("nvjpeg2kDecodeImage");
  remember(first_handle, reinterpret_cast<uintptr_t>(handle)); remember(first_state, reinterpret_cast<uintptr_t>(state));
  ++decoded; return call(handle, state, input, params, output, stream);
}
extern "C" nvjpeg2kStatus_t nvjpeg2kStreamCreate(nvjpeg2kStream_t* stream) {
  static auto call = next<decltype(&nvjpeg2kStreamCreate)>("nvjpeg2kStreamCreate");
  auto status = call(stream); if (status == NVJPEG2K_STATUS_SUCCESS) ++parser_created; return status;
}
extern "C" nvjpeg2kStatus_t nvjpeg2kStreamParse(nvjpeg2kHandle_t handle, const unsigned char* data, size_t length, int save_metadata, int save_stream, nvjpeg2kStream_t stream) {
  static auto call = next<decltype(&nvjpeg2kStreamParse)>("nvjpeg2kStreamParse");
  ++parsed; return call(handle, data, length, save_metadata, save_stream, stream);
}
