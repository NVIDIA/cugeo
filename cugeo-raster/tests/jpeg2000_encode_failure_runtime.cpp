// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// On demand via tools/test-jpeg2000-direct.sh.
#include <cuda_runtime.h>
#include <nvjpeg2k.h>

#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace encoder_fault {
void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

// The controller releases the real stream callback when a wait or a finally
// requests it. Destruction probes never leave a broken encoder blocking CUDA.
struct Gate {
  std::mutex mutex;
  std::condition_variable changed;
  bool entered = false, requested = false, released = false, cancelled = false;
  cudaStream_t stream = nullptr;
  cudaEvent_t complete = nullptr;
  std::thread controller;
  Gate() : controller([this] {
    std::unique_lock<std::mutex> lock(mutex);
    changed.wait(lock, [this] { return cancelled || (entered && requested); });
    released = true;
    changed.notify_all();
  }) {}
  ~Gate() {
    {
      std::lock_guard<std::mutex> lock(mutex);
      cancelled = true;
      changed.notify_all();
    }
    controller.join();
    if (complete != nullptr && cudaEventSynchronize(complete) != cudaSuccess) std::abort();
    if (complete != nullptr && cudaEventDestroy(complete) != cudaSuccess) std::abort();
  }
  static void CUDART_CB wait(void *value) {
    auto &gate = *static_cast<Gate *>(value);
    std::unique_lock<std::mutex> lock(gate.mutex);
    gate.entered = true;
    gate.changed.notify_all();
    gate.changed.wait(lock, [&gate] { return gate.released; });
  }
  void insert(cudaStream_t value) {
    require(stream == nullptr, "fault boundary reached more than once");
    stream = value;
    check(cudaEventCreateWithFlags(&complete, cudaEventDisableTiming));
    check(cudaLaunchHostFunc(stream, wait, this));
    check(cudaEventRecord(complete, stream));
  }
  void release() {
    std::lock_guard<std::mutex> lock(mutex);
    requested = true;
    changed.notify_all();
  }
};

enum class Site { copy, encoder, state, params, config, format, encode, size, output, allocation, wait };
enum class Sync { normal, once, never };
struct Probe {
  Site site;
  Sync sync;
  Gate gate;
  cudaStream_t operation = nullptr, caller = nullptr, owned_stream = nullptr;
  void *owned_device = nullptr, *host_output = nullptr;
  nvjpeg2kEncoder_t encoder = nullptr;
  nvjpeg2kEncodeState_t state = nullptr;
  nvjpeg2kEncodeParams_t params = nullptr;
  const char *error = nullptr;
  std::string primary_error;
  bool injected = false, early_release = false, caller_released = false;
  explicit Probe(Site value, Sync behavior) : site(value), sync(behavior) {}
  bool fail(Site value) {
    if (site != value || injected) return false;
    injected = true;
    gate.insert(operation);
    return true;
  }
  void observe_error() {
    if (error != nullptr && error[0] != '\0' && primary_error.empty()) primary_error = error;
  }
  void before_release() {
    observe_error();
    if (gate.complete == nullptr) return;
    const auto status = cudaEventQuery(gate.complete);
    if (status == cudaSuccess) return;
    if (sync == Sync::never) std::_Exit(92);
    early_release = true;
    gate.release();
    check(cudaStreamSynchronize(gate.stream));
  }
};
static thread_local Probe *active = nullptr;
// Numeric foreign statuses remain opaque to production, including statuses
// absent from older SDK headers. No giant allocation is needed to return one.
constexpr auto foreign_error = static_cast<nvjpeg2kStatus_t>(10);

cudaError_t create_stream(cudaStream_t *stream, unsigned flags) {
  const auto status = cudaStreamCreateWithFlags(stream, flags);
  if (active && status == cudaSuccess) active->owned_stream = *stream;
  return status;
}
cudaError_t allocate_device(void **out, size_t size) {
  const auto status = cudaMalloc(out, size);
  if (active && status == cudaSuccess) active->owned_device = *out;
  return status;
}
cudaError_t copy(void *out, const void *in, size_t size, cudaMemcpyKind kind, cudaStream_t stream) {
  const auto status = cudaMemcpyAsync(out, in, size, kind, stream);
  if (active) {
    active->operation = stream;
    if (status == cudaSuccess && active->fail(Site::copy)) return cudaErrorInvalidValue;
  }
  return status;
}
cudaError_t synchronize(cudaStream_t stream) {
  if (active) active->observe_error();
  if (active && active->gate.stream == stream) {
    if (active->sync != Sync::normal) {
      if (active->sync == Sync::once) active->sync = Sync::normal;
      std::fputs("injected encoder synchronization failure\n", stderr);
      return cudaErrorInvalidValue;
    }
    active->gate.release();
  }
  return cudaStreamSynchronize(stream);
}
cudaError_t free_device(void *value) {
  if (active) active->before_release();
  const auto status = cudaFree(value);
  if (active && status == cudaSuccess && active->owned_device == value) active->owned_device = nullptr;
  return status;
}
cudaError_t destroy_stream(cudaStream_t stream) {
  if (active) {
    active->before_release();
    if (stream == active->caller) { active->caller_released = true; return cudaSuccess; }
  }
  const auto status = cudaStreamDestroy(stream);
  if (active && status == cudaSuccess && active->owned_stream == stream) active->owned_stream = nullptr;
  return status;
}
nvjpeg2kStatus_t create_encoder(nvjpeg2kEncoder_t *out) {
  if (active && active->fail(Site::encoder)) return foreign_error;
  const auto status = nvjpeg2kEncoderCreateSimple(out);
  if (active && status == NVJPEG2K_STATUS_SUCCESS) active->encoder = *out;
  return status;
}
nvjpeg2kStatus_t create_state(nvjpeg2kEncoder_t encoder, nvjpeg2kEncodeState_t *out) {
  if (active && active->fail(Site::state)) return foreign_error;
  const auto status = nvjpeg2kEncodeStateCreate(encoder, out);
  if (active && status == NVJPEG2K_STATUS_SUCCESS) active->state = *out;
  return status;
}
nvjpeg2kStatus_t create_params(nvjpeg2kEncodeParams_t *out) {
  if (active && active->fail(Site::params)) return foreign_error;
  const auto status = nvjpeg2kEncodeParamsCreate(out);
  if (active && status == NVJPEG2K_STATUS_SUCCESS) active->params = *out;
  return status;
}
nvjpeg2kStatus_t configure(nvjpeg2kEncodeParams_t params, nvjpeg2kEncodeConfig_t *config) {
  if (active && active->fail(Site::config)) return foreign_error;
  return nvjpeg2kEncodeParamsSetEncodeConfig(params, config);
}
nvjpeg2kStatus_t format(nvjpeg2kEncodeParams_t params, nvjpeg2kImageFormat_t value) {
  if (active && active->fail(Site::format)) return foreign_error;
  return nvjpeg2kEncodeParamsSetInputFormat(params, value);
}
nvjpeg2kStatus_t encode(nvjpeg2kEncoder_t encoder, nvjpeg2kEncodeState_t state,
    nvjpeg2kEncodeParams_t params, const nvjpeg2kImage_t *image, cudaStream_t stream) {
  const auto status = nvjpeg2kEncode(encoder, state, params, image, stream);
  if (active) {
    active->operation = stream;
    if (status == NVJPEG2K_STATUS_SUCCESS && active->fail(Site::encode)) return foreign_error;
  }
  return status;
}
nvjpeg2kStatus_t retrieve(nvjpeg2kEncoder_t encoder, nvjpeg2kEncodeState_t state,
    unsigned char *out, size_t *size, cudaStream_t stream) {
  const auto status = nvjpeg2kEncodeRetrieveBitstream(encoder, state, out, size, stream);
  if (active && status == NVJPEG2K_STATUS_SUCCESS) {
    if (active->fail(out == nullptr ? Site::size : Site::output)) return foreign_error;
    if (out != nullptr) active->fail(Site::wait);
  }
  return status;
}
nvjpeg2kStatus_t destroy_encoder(nvjpeg2kEncoder_t value) {
  if (active) active->before_release();
  const auto status = nvjpeg2kEncoderDestroy(value);
  if (active && status == NVJPEG2K_STATUS_SUCCESS) active->encoder = nullptr;
  return status;
}
nvjpeg2kStatus_t destroy_state(nvjpeg2kEncodeState_t value) {
  if (active) active->before_release();
  const auto status = nvjpeg2kEncodeStateDestroy(value);
  if (active && status == NVJPEG2K_STATUS_SUCCESS) active->state = nullptr;
  return status;
}
nvjpeg2kStatus_t destroy_params(nvjpeg2kEncodeParams_t value) {
  if (active) active->before_release();
  const auto status = nvjpeg2kEncodeParamsDestroy(value);
  if (active && status == NVJPEG2K_STATUS_SUCCESS) active->params = nullptr;
  return status;
}
unsigned char *allocate_output(void *owner, size_t size) {
  auto &probe = *static_cast<Probe *>(owner);
  if (probe.fail(Site::allocation)) return nullptr;
  probe.host_output = std::malloc(size);
  return static_cast<unsigned char *>(probe.host_output);
}
void *allocate_input(void *, size_t size, uintptr_t, int32_t) {
  void *input = nullptr;
  return allocate_device(&input, size) == cudaSuccess ? input : nullptr;
}
int release_input(void *, void *input, uintptr_t) {
  return input == nullptr ? cudaSuccess : free_device(input);
}
}

#define cudaStreamCreateWithFlags encoder_fault::create_stream
#define cudaMalloc encoder_fault::allocate_device
#define cudaMemcpyAsync encoder_fault::copy
#define cudaStreamSynchronize encoder_fault::synchronize
#define cudaFree encoder_fault::free_device
#define cudaStreamDestroy encoder_fault::destroy_stream
#define nvjpeg2kEncoderCreateSimple encoder_fault::create_encoder
#define nvjpeg2kEncodeStateCreate encoder_fault::create_state
#define nvjpeg2kEncodeParamsCreate encoder_fault::create_params
#define nvjpeg2kEncodeParamsSetEncodeConfig encoder_fault::configure
#define nvjpeg2kEncodeParamsSetInputFormat encoder_fault::format
#define nvjpeg2kEncode encoder_fault::encode
#define nvjpeg2kEncodeRetrieveBitstream encoder_fault::retrieve
#define nvjpeg2kEncoderDestroy encoder_fault::destroy_encoder
#define nvjpeg2kEncodeStateDestroy encoder_fault::destroy_state
#define nvjpeg2kEncodeParamsDestroy encoder_fault::destroy_params
#include "../kernels/io/nvjpeg2k.cpp"
#undef cudaStreamCreateWithFlags
#undef cudaMalloc
#undef cudaMemcpyAsync
#undef cudaStreamSynchronize
#undef cudaFree
#undef cudaStreamDestroy
#undef nvjpeg2kEncoderCreateSimple
#undef nvjpeg2kEncodeStateCreate
#undef nvjpeg2kEncodeParamsCreate
#undef nvjpeg2kEncodeParamsSetEncodeConfig
#undef nvjpeg2kEncodeParamsSetInputFormat
#undef nvjpeg2kEncode
#undef nvjpeg2kEncodeRetrieveBitstream
#undef nvjpeg2kEncoderDestroy
#undef nvjpeg2kEncodeStateDestroy
#undef nvjpeg2kEncodeParamsDestroy

namespace encoder_fault {
void run(bool host, Site site, Sync sync) {
  check(cudaSetDevice(0));
  std::vector<unsigned char> source(32 * 24, 37), actual(source.size());
  cudaStream_t stream = nullptr;
  void *device = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  check(cudaMalloc(&device, source.size()));
  check(cudaMemcpyAsync(device, source.data(), source.size(), cudaMemcpyHostToDevice, stream));
  check(cudaStreamSynchronize(stream));
  {
    Probe probe(site, sync);
    probe.operation = stream;
    probe.caller = stream;
    active = &probe;
    unsigned char *output = reinterpret_cast<unsigned char *>(1);
    size_t output_bytes = 17;
    uint64_t input_bytes = 19;
    char error[512]{};
    probe.error = error;
    const int status = host
        ? cugeo_raster_nvjpeg2k_encode_host_impl(source.data(), source.size(), 32, 24,
            1, 1, &output, &output_bytes, &input_bytes, &probe, allocate_output,
            &probe, allocate_input, release_input, error, sizeof(error))
        : cugeo_raster_nvjpeg2k_encode_device_impl(device, source.size(), 32, 24,
            1, 1, 32, 1, 1, reinterpret_cast<uintptr_t>(stream), &output, &output_bytes,
            &probe, allocate_output, error, sizeof(error));
    if (probe.host_output != nullptr) {
      probe.before_release();
      std::free(probe.host_output);
    }
    active = nullptr;
    probe.gate.release();
    check(cudaEventSynchronize(probe.gate.complete));
    require(probe.injected, "requested foreign failure was not reached");
    require(!probe.early_release, "encoder released an owner before operation completion");
    require(sync != Sync::never, "unsafe synchronization failure returned instead of aborting");
    const int expected = site == Site::copy || site == Site::wait
        ? 1000 + cudaErrorInvalidValue : site == Site::allocation ? kInternalAllocation
        : static_cast<int>(foreign_error);
    require(status == expected, "encoder replaced the primary failure status");
    require(!probe.primary_error.empty() && probe.primary_error == error,
        "encoder cleanup replaced the primary error diagnostic");
    require(output == nullptr && output_bytes == 0 && (!host || input_bytes == 0),
        "failed encoder published output or transfer ownership");
    require(probe.encoder == nullptr && probe.state == nullptr && probe.params == nullptr &&
        probe.owned_device == nullptr && probe.owned_stream == nullptr,
        "failed encoder retained owned resources");
    require(!probe.caller_released, "encoder released the caller's stream");
  }
  check(cudaMemcpyAsync(actual.data(), device, actual.size(), cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
  require(actual == source, "failed encoder changed or invalidated caller input");
  check(cudaFree(device));
  check(cudaStreamDestroy(stream));
}
}

int main(int argc, char **argv) {
  using namespace encoder_fault;
  try {
    if (argc == 3) {
      const bool host = std::string(argv[1]) == "--host";
      require(host || std::string(argv[1]) == "--device", "unknown encoder delivery mode");
      const bool wait = std::string(argv[2]) == "--fail-wait";
      require(wait || std::string(argv[2]) == "--fail-drain", "unknown encoder fault");
      run(host, wait ? Site::wait : Site::encode, Sync::never);
      return 1;
    }
    require(argc == 1 || (argc == 2 && (std::string(argv[1]) == "--host" ||
        std::string(argv[1]) == "--device")), "encoder failure runtime arguments");
    size_t passed = 0;
    for (bool host : {true, false}) {
      if (argc == 2 && host != (std::string(argv[1]) == "--host")) continue;
      for (Site site : {Site::copy, Site::encoder, Site::state, Site::params, Site::config,
                       Site::format, Site::encode, Site::size, Site::output, Site::allocation}) {
        if (!host && site < Site::encode) continue;
        run(host, site, Sync::normal);
        ++passed;
      }
      run(host, Site::wait, Sync::once);
      ++passed;
    }
    std::printf("PASS encoder failure cleanup: %zu cases; primary status, null outputs, completion before release, caller ownership\n", passed);
    return 0;
  } catch (const std::exception &error) {
    active = nullptr;
    std::fprintf(stderr, "encoder failure runtime: %s\n", error.what());
    return 1;
  }
}
