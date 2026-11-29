// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On demand via tools/test-jpeg2000-direct.sh; pinned GDAL 3.8.4 pixels.
#include <atomic>
#include <cuda_runtime.h>
#include <nvjpeg2k.h>

static thread_local bool force_device_oom = false, deny_budget = false;
static thread_local nvjpeg2kStatus_t raw_status = NVJPEG2K_STATUS_SUCCESS;
static std::atomic<unsigned> real_oom_calls{0};

// Force exhaustion through the real CUDA allocator without occupying shared GPU
// memory.
static cudaError_t allocate_device(void **pointer, size_t size) {
  const auto status =
      cudaMalloc(pointer, force_device_oom ? size_t{1} << 60 : size);
  if (force_device_oom && status == cudaErrorMemoryAllocation)
    ++real_oom_calls;
  return status;
}
static nvjpeg2kStatus_t
decode_image(nvjpeg2kHandle_t handle, nvjpeg2kDecodeState_t state,
             nvjpeg2kStream_t source, nvjpeg2kDecodeParams_t params,
             nvjpeg2kImage_t *image, cudaStream_t stream) {
  raw_status =
      nvjpeg2kDecodeImage(handle, state, source, params, image, stream);
  return raw_status;
}
static nvjpeg2kStatus_t
decode_tile(nvjpeg2kHandle_t handle, nvjpeg2kDecodeState_t state,
            nvjpeg2kStream_t source, nvjpeg2kDecodeParams_t params,
            uint32_t tile, uint32_t discard, nvjpeg2kImage_t *image,
            cudaStream_t stream) {
  raw_status =
      nvjpeg2kDecodeTile(handle, state, source, params, tile, discard, image, stream);
  return raw_status;
}
#define cudaMalloc allocate_device
#define nvjpeg2kDecodeImage decode_image
#define nvjpeg2kDecodeTile decode_tile
#include "../kernels/io/nvjpeg2k.cpp"
#undef cudaMalloc
#undef nvjpeg2kDecodeImage
#undef nvjpeg2kDecodeTile

#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
void check(int status, const char *message) { require(status == 0, message); }
std::vector<unsigned char> bytes(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(input), "open fixture/oracle");
  const auto size = input.tellg();
  require(size > 0, "nonempty fixture/oracle");
  std::vector<unsigned char> data(static_cast<size_t>(size));
  input.seekg(0);
  require(static_cast<bool>(
              input.read(reinterpret_cast<char *>(data.data()), data.size())),
          "read fixture/oracle");
  return data;
}
struct Source {
  std::vector<unsigned char> data;
  size_t references = 1;
  static void retain(void *p) { ++static_cast<Source *>(p)->references; }
  static void release(void *p) { --static_cast<Source *>(p)->references; }
  SourceBytes source() {
    return {data.data(), data.size(), this, retain, release};
  }
};
struct Budget {
  std::atomic<size_t> current{0};
  std::atomic<unsigned> rejections{0};
  static int reserve(void *p, size_t size) {
    auto &budget = *static_cast<Budget *>(p);
    if (deny_budget) {
      ++budget.rejections;
      return 0;
    }
    budget.current.fetch_add(size);
    return 1;
  }
  static void release(void *p, size_t size) {
    static_cast<Budget *>(p)->current.fetch_sub(size);
  }
};

void run(const char *name, int failure_kind, bool pinned = false) {
  Source source{bytes(std::string("tests/data/jpeg2000/") + name)};
  std::string oracle_path(name);
  oracle_path.replace(oracle_path.find_last_of('.'), std::string::npos,
                      ".oracle.bip");
  const auto expected = bytes("tests/data/jpeg2000/" + oracle_path);
  Budget budget;
  void *owner = nullptr, *prepared = nullptr, *execution = nullptr,
       *output = nullptr;
  NativeInfo info{};
  char error[512]{};
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
        "create caller stream");
  check(cugeo_raster_nvjpeg2k_decoder_open_impl(
            source.source(), 0, 0, 16, {}, {&budget, Budget::reserve, Budget::release, nullptr, nullptr}, nullptr, nullptr,
            &owner, &info, error, sizeof(error)),
        "open decoder");
  check(cugeo_raster_nvjpeg2k_prepare_impl(source.source(), reinterpret_cast<uintptr_t>(stream), owner, &prepared, &info, error, sizeof(error)),
        "prepare decoder");
  check(cudaMalloc(&output, expected.size()), "allocate caller output");
  const size_t row =
      info.width * info.components * (info.precision <= 8 ? 1 : 2);
  require(expected.size() == row * info.height, "oracle extent");
  auto enqueue = [&](size_t extent) {
    execution = nullptr;
    void *claim = nullptr;
    const int acquired = cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim);
    if (acquired != 0 || claim == nullptr) return acquired;
    return cugeo_raster_nvjpeg2k_enqueue_impl(
        claim, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, info.width, info.height, output, extent, info.width,
        info.height, info.components, row, info.pixel_type, &execution, error,
        sizeof(error));
  };
  auto *state = static_cast<Decoder *>(owner)->state.get();
  std::weak_ptr<State> lifetime = static_cast<Decoder *>(owner)->state;
  std::vector<std::shared_ptr<Slot>> claimed;
  check(state->TryAcquireSlots(1, claimed), "claim allocator setup slot");
  require(claimed.size() == 1, "allocator setup slot unavailable");
  check(bind_slot(*state, *claimed[0],
                  static_cast<Prepared *>(prepared)->binding, error,
                  sizeof(error)),
        "bind scalar slot before allocator failure");
  claimed[0]->reserved.store(false);
  claimed.clear();
  const auto baseline_device = state->device.current.load();
  const auto baseline_pinned = state->pinned.current.load();
  if (failure_kind == kScratchCapacity) {
    if (pinned)
      state->pinned.capacity = baseline_pinned + 1;
    else
      state->device.capacity = baseline_device + 1;
  }
  deny_budget = failure_kind == kNativeCapacity;
  force_device_oom = failure_kind == 1002;
  raw_status = NVJPEG2K_STATUS_SUCCESS;
  require(enqueue(expected.size()) == failure_kind, "allocator failure class");
  require(raw_status != NVJPEG2K_STATUS_SUCCESS,
          "SDK decode rejection control not reached");
  std::printf("allocator %s kind=%d pinned=%d raw_sdk=%d\n", name, failure_kind,
              pinned, static_cast<int>(raw_status));
  force_device_oom = deny_budget = false;
  state->device.capacity = 0;
  state->pinned.capacity = 0;
  require(execution == nullptr &&
              !static_cast<Prepared *>(prepared)->leased->load(),
          "failed execution/lease rollback");
  require(state->device.current.load() == budget.current.load(),
          "partial failure lost budget accounting");
  require(enqueue(expected.size() - 1) == kInvalid && execution == nullptr,
          "short output extent must reject as invalid with null execution");
  check(enqueue(expected.size()), "reuse after allocation failure");
  int complete = 0;
  check(cugeo_raster_nvjpeg2k_execution_query_impl(execution, &complete),
        "query reuse");
  check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait reuse");
  std::vector<unsigned char> actual(expected.size());
  check(cudaMemcpyAsync(actual.data(), output, actual.size(),
                        cudaMemcpyDeviceToHost, stream),
        "copy pixels on caller stream");
  check(cudaStreamSynchronize(stream), "wait pixel copy");
  require(actual == expected, "reuse pixels differ from GDAL 3.8.4");
  check(cugeo_raster_nvjpeg2k_execution_close_impl(execution),
        "close execution");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared),
        "close preparation");
  check(cugeo_raster_nvjpeg2k_decoder_close_impl(owner), "close decoder");
  require(lifetime.expired() && budget.current.load() == 0,
          "cleanup retained SDK owner/budget");
  require(source.references == 1, "cleanup retained source");
  check(cudaFree(output), "free output");
  check(cudaStreamDestroy(stream), "destroy caller stream");
  std::printf("PASS failure/reuse/cleanup %s kind=%d exact_bytes=%zu\n", name,
              failure_kind, expected.size());
}

void concurrent_lanes() {
  Source source{bytes("tests/data/jpeg2000/raw_u8_c1.j2k")};
  const auto expected = bytes("tests/data/jpeg2000/raw_u8_c1.oracle.bip");
  Budget budget;
  NativeInfo info{};
  char error[512]{};
  void *owner = nullptr;
  check(cugeo_raster_nvjpeg2k_decoder_open_impl(
            source.source(), 0, 0, 16, {}, {&budget, Budget::reserve, Budget::release, nullptr, nullptr}, nullptr, nullptr,
            &owner, &info, error, sizeof(error)),
        "open concurrent decoder");
  void *lanes[2]{}, *outputs[2]{};
  for (unsigned i = 0; i < 2; ++i) {
    check(cugeo_raster_nvjpeg2k_lane_open_impl(owner, &lanes[i], error,
                                               sizeof(error)),
          "open concurrent lane");
    check(cugeo_raster_nvjpeg2k_lane_bind_impl(lanes[i], owner),
          "bind concurrent slot");
    check(cudaMalloc(&outputs[i], expected.size()), "allocate lane output");
  }
  int acquired = 0;
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(lanes, 2, &acquired),
        "claim concurrent lanes");
  require(acquired != 0, "concurrent lane claim");
  std::atomic<unsigned> ready{0};
  int statuses[2]{};
  std::thread threads[2];
  for (unsigned i = 0; i < 2; ++i)
    threads[i] = std::thread([&, i] {
      check(cudaSetDevice(0), "set worker context");
      deny_budget = i == 0;
      ++ready;
      while (ready.load() != 2)
        std::this_thread::yield();
      char detail[512]{};
      statuses[i] = cugeo_raster_nvjpeg2k_lane_decode_impl(
          lanes[i], UINT32_MAX, 0, 0, info.width, info.height, outputs[i],
          expected.size(), info.width, detail, sizeof(detail), nullptr);
    });
  for (auto &thread : threads)
    thread.join();
  require(statuses[0] == kNativeCapacity && statuses[1] == 0,
          "concurrent lane error attribution");
  for (unsigned i = 0; i < 2; ++i) {
    check(cugeo_raster_nvjpeg2k_lane_wait_impl(lanes[i]),
          "wait concurrent lane");
    if (i == 0) {
      check(cugeo_raster_nvjpeg2k_lane_decode_impl(
                lanes[i], UINT32_MAX, 0, 0, info.width, info.height, outputs[i],
                expected.size(), info.width, error, sizeof(error), nullptr),
            "retry rejected lane");
      check(cugeo_raster_nvjpeg2k_lane_wait_impl(lanes[i]), "wait lane retry");
    }
    std::vector<unsigned char> actual(expected.size());
    auto *lane = static_cast<Lane *>(lanes[i]);
    check(cudaMemcpyAsync(actual.data(), outputs[i], actual.size(),
                          cudaMemcpyDeviceToHost, lane->stream->value),
          "copy lane pixels");
    check(cudaStreamSynchronize(lane->stream->value), "wait lane copy");
    require(actual == expected, "concurrent lane pixels differ from GDAL");
    check(cugeo_raster_nvjpeg2k_lane_release_impl(lanes[i]), "release lane");
    check(cugeo_raster_nvjpeg2k_lane_close_impl(lanes[i]), "close lane");
    check(cudaFree(outputs[i]), "free lane output");
  }
  check(cugeo_raster_nvjpeg2k_decoder_close_impl(owner),
        "close concurrent owner");
  require(source.references == 1 && budget.current.load() == 0 &&
              budget.rejections.load() != 0,
          "concurrent cleanup/rejection control");
  std::puts(
      "PASS shared-handle concurrent rejection/success and exact GDAL retry");
}
} // namespace

int main(int argc, char **argv) {
  try {
    const bool capacity_only =
        argc == 2 && std::string(argv[1]) == "--capacity-only";
    require(argc == 1 || capacity_only,
            "usage: jpeg2000-allocator-runtime [--capacity-only]");
    check(cudaSetDevice(0), "set device");
    for (const char *name :
         {"raw_u8_c1.j2k", "geojp2_u16_c3.jp2", "raw_u8_c4_tiled.j2k"}) {
      for (int kind : {kNativeCapacity, kScratchCapacity})
        run(name, kind);
      run(name, kScratchCapacity, true);
      if (!capacity_only)
        run(name, 1002);
    }
    if (!capacity_only)
      require(real_oom_calls.load() != 0, "real CUDA OOM control not reached");
    concurrent_lanes();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL %s\n", error.what());
    return 1;
  }
}
