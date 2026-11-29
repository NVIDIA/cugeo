// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On-demand observation of CUDA stream/event causality around real SDK work.
// Extra operations are allowed; native consumers require producer dependencies.

#include <cuda_runtime.h>
#include <nvtiff.h>
#include <dlfcn.h>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace {
std::mutex mutex;
bool active = false;
bool valid = true;
bool omit_wait = false;
bool writing = false;
std::vector<std::size_t> consumed;
std::uintptr_t caller = 0;
std::map<std::uintptr_t, std::size_t> streams;
std::map<std::uintptr_t, std::size_t> events;
std::vector<std::vector<std::size_t>> parents;
std::vector<std::pair<std::size_t, std::size_t>> decodes;

std::size_t step(cudaStream_t stream) {
  const auto key = reinterpret_cast<std::uintptr_t>(stream);
  const auto previous = streams.find(key);
  std::vector<std::size_t> dependencies;
  if (previous != streams.end()) dependencies.push_back(previous->second);
  parents.push_back(std::move(dependencies));
  return streams[key] = parents.size() - 1;
}

bool precedes(std::size_t before, std::size_t after) {
  std::vector<std::size_t> pending{after};
  std::vector<bool> seen(parents.size());
  while (!pending.empty()) {
    const auto node = pending.back();
    pending.pop_back();
    if (node == before) return true;
    if (seen[node]) continue;
    seen[node] = true;
    for (const auto parent : parents[node]) pending.push_back(parent);
  }
  return false;
}
}

extern "C" void cugeo_test_nvtiff_order_begin(std::uintptr_t stream) {
  std::lock_guard<std::mutex> guard(mutex);
  active = true;
  valid = true;
  omit_wait = false;
  writing = false;
  consumed.clear();
  caller = stream;
  streams.clear(); events.clear(); parents.clear(); decodes.clear();
  step(reinterpret_cast<cudaStream_t>(stream));
}

extern "C" void cugeo_test_nvtiff_writer_begin(std::uintptr_t producer,
    std::uintptr_t selected) {
  cugeo_test_nvtiff_order_begin(producer);
  std::lock_guard<std::mutex> guard(mutex);
  writing = true;
  caller = selected;
}

extern "C" void cugeo_test_nvtiff_writer_consume(std::uintptr_t stream) {
  std::lock_guard<std::mutex> guard(mutex);
  if (active && writing) {
    valid = valid && (stream == caller || (stream <= 1 && caller <= 1));
    consumed.push_back(step(reinterpret_cast<cudaStream_t>(stream)));
  }
}

extern "C" void cugeo_test_nvtiff_order_omit_next_wait() {
  std::lock_guard<std::mutex> guard(mutex);
  omit_wait = true;
}

extern "C" int cugeo_test_nvtiff_order_end() {
  std::lock_guard<std::mutex> guard(mutex);
  active = false;
  if (writing) {
    if (consumed.empty() || !valid) return 0;
    for (const auto node : consumed) if (!precedes(0, node)) return 0;
    return 1;
  }
  if (decodes.empty() || !valid) return 0;
  const auto last = streams.at(caller);
  for (const auto &[begin, end] : decodes)
    if (!precedes(0, begin) || !precedes(end, last)) return 0;
  return 1;
}

extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  static auto real = reinterpret_cast<decltype(&cudaEventRecord)>(dlsym(RTLD_NEXT, "cudaEventRecord"));
  const auto status = real(event, stream);
  std::lock_guard<std::mutex> guard(mutex);
  if (active && status == cudaSuccess)
    events[reinterpret_cast<std::uintptr_t>(event)] = step(stream);
  return status;
}

extern "C" cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
  static auto real = reinterpret_cast<decltype(&cudaStreamWaitEvent)>(dlsym(RTLD_NEXT, "cudaStreamWaitEvent"));
  {
    std::lock_guard<std::mutex> guard(mutex);
    if (active && omit_wait) {
      omit_wait = false;
      step(stream);
      return cudaSuccess;
    }
  }
  const auto status = real(stream, event, flags);
  std::lock_guard<std::mutex> guard(mutex);
  if (active && status == cudaSuccess) {
    const auto node = step(stream);
    const auto found = events.find(reinterpret_cast<std::uintptr_t>(event));
    if (found != events.end()) parents[node].push_back(found->second);
  }
  return status;
}

extern "C" cudaError_t cudaEventDestroy(cudaEvent_t event) {
  static auto real = reinterpret_cast<decltype(&cudaEventDestroy)>(dlsym(RTLD_NEXT, "cudaEventDestroy"));
  const auto status = real(event);
  std::lock_guard<std::mutex> guard(mutex);
  if (active && status == cudaSuccess)
    events.erase(reinterpret_cast<std::uintptr_t>(event));
  return status;
}

extern "C" nvtiffStatus_t nvtiffDecode(nvtiffStream_t file, nvtiffDecoder_t decoder,
    nvtiffDecodeParams_t params, nvtiffImage_t *images, cudaStream_t stream) {
  static auto real = reinterpret_cast<decltype(&nvtiffDecode)>(dlsym(RTLD_NEXT, "nvtiffDecode"));
  std::size_t begin = 0;
  {
    std::lock_guard<std::mutex> guard(mutex);
    if (active) begin = step(stream);
  }
  const auto status = real(file, decoder, params, images, stream);
  std::lock_guard<std::mutex> guard(mutex);
  if (active) {
    valid = valid && status == NVTIFF_STATUS_SUCCESS;
    decodes.emplace_back(begin, step(stream));
  }
  return status;
}
