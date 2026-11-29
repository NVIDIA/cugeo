// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <nvtiff.h>
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>

namespace {
std::atomic<bool> fail_after_decode{false};
std::atomic<unsigned> decoded_before_failure{0};
}

extern "C" void cugeo_test_mask_nvtiff_failure(unsigned enabled) {
  decoded_before_failure.store(0);
  fail_after_decode.store(enabled != 0);
}

extern "C" unsigned cugeo_test_mask_nvtiff_decoded_before_failure() {
  return decoded_before_failure.load();
}

extern "C" nvtiffStatus_t NVTIFFAPI nvtiffDecode(
    nvtiffStream_t source, nvtiffDecoder_t decoder, nvtiffDecodeParams_t params,
    nvtiffImage_t *output, cudaStream_t stream) {
  using Function = decltype(&nvtiffDecode);
  static const auto original = [] {
    void *library = dlopen("libnvtiff.so.0", RTLD_NOW | RTLD_NOLOAD);
    if (library == nullptr) std::abort();
    auto function = reinterpret_cast<Function>(dlsym(library, "nvtiffDecode"));
    dlclose(library);
    return function;
  }();
  if (original == nullptr) std::abort();
  const auto status = original(source, decoder, params, output, stream);
  if (status == NVTIFF_STATUS_SUCCESS && fail_after_decode.exchange(false)) {
    decoded_before_failure.fetch_add(1);
    return NVTIFF_STATUS_EXECUTION_FAILED;
  }
  return status;
}
