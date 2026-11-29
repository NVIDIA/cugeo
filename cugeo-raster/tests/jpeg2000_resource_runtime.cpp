// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge GPU coverage in tools/test-jpeg2000-direct.sh; exact GDAL fixture bytes.
#include <nvjpeg2k.h>
#include <cuda_runtime.h>
#include <cstring>
#include <atomic>
#include <thread>
#include <unordered_map>

namespace sdk_callbacks {
thread_local cudaStream_t expected = nullptr;
thread_local bool active = false, inspect_pinned = false, pinned_ready = true;
std::atomic<std::atomic<bool> *> wait_signal{nullptr}, return_signal{nullptr};
struct Scope {
  cudaStream_t prior = expected;
  bool was_active = active;
  explicit Scope(cudaStream_t stream) { expected = stream; active = true; }
  ~Scope() { expected = prior; active = was_active; }
};
struct Bridge {
  void *owner;
  int (*allocate)(void *, void **, size_t, cudaStream_t);
  int (*free)(void *, void *, size_t, cudaStream_t);
  bool pinned;
  static int Allocate(void *p, void **out, size_t bytes, cudaStream_t stream) {
    auto &bridge = *static_cast<Bridge *>(p);
    Scope scope(stream);
    int result = bridge.allocate(bridge.owner, out, bytes, stream);
    if (bridge.pinned && inspect_pinned && result == 0) {
      pinned_ready &= *static_cast<unsigned char *>(*out) == 0x5a;
      inspect_pinned = false;
      if (auto *signal = return_signal.load()) signal->store(true);
      if (!pinned_ready) {
        bridge.free(bridge.owner, *out, bytes, stream);
        *out = nullptr;
        result = 1;
      }
    }
    return result;
  }
  static int Free(void *p, void *pointer, size_t bytes, cudaStream_t stream) {
    auto &bridge = *static_cast<Bridge *>(p);
    Scope scope(stream);
    return bridge.free(bridge.owner, pointer, bytes, stream);
  }
};
Bridge device{}, pinned{};
thread_local bool fail_after_decode = false;
nvjpeg2kStatus_t Decode(nvjpeg2kHandle_t handle, nvjpeg2kDecodeState_t state,
    nvjpeg2kStream_t source, nvjpeg2kDecodeParams_t params, nvjpeg2kImage_t *image, cudaStream_t stream) {
  const auto status = nvjpeg2kDecodeImage(handle, state, source, params, image, stream);
  return status == NVJPEG2K_STATUS_SUCCESS && fail_after_decode ? NVJPEG2K_STATUS_EXECUTION_FAILED : status;
}
nvjpeg2kStatus_t Create(nvjpeg2kBackend_t backend, nvjpeg2kDeviceAllocatorV2_t *d,
                        nvjpeg2kPinnedAllocatorV2_t *p, nvjpeg2kHandle_t *out) {
  device = {d->device_ctx, d->device_malloc, d->device_free, false};
  pinned = {p->pinned_ctx, p->pinned_malloc, p->pinned_free, true};
  nvjpeg2kDeviceAllocatorV2_t wrapped_device{Bridge::Allocate, Bridge::Free, &device};
  nvjpeg2kPinnedAllocatorV2_t wrapped_pinned{Bridge::Allocate, Bridge::Free, &pinned};
  return nvjpeg2kCreateV2(backend, &wrapped_device, &wrapped_pinned, out);
}
}
// The controller observes the real wait boundary without entering the resource ledger.
extern "C" cudaError_t __real_cudaEventSynchronize(cudaEvent_t);
extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event) {
  if (auto *signal = sdk_callbacks::wait_signal.load()) signal->store(true);
  return __real_cudaEventSynchronize(event);
}
extern "C" int cugeo_raster_memory_resource_codec_info_impl(
    void *, uintptr_t, uint32_t, uint64_t *, uint64_t *, uint64_t *, uint64_t *);
extern "C" int cugeo_raster_memory_resource_retain_impl(void *);
namespace binding_probe {
int site = -1, skip = 0, failure = 0;
bool inject(int current) {
  if (site != current || skip-- != 0) return false;
  site = -1;
  return true;
}
}
extern "C" int binding_info(void *r, uintptr_t c, uint32_t residency,
    uint64_t *capacity, uint64_t *current, uint64_t *peak, uint64_t *allocations) {
  if (binding_probe::inject(0)) return binding_probe::failure;
  return cugeo_raster_memory_resource_codec_info_impl(r, c, residency, capacity, current, peak, allocations);
}
extern "C" int binding_retain(void *r) {
  if (binding_probe::inject(1)) return binding_probe::failure;
  return cugeo_raster_memory_resource_retain_impl(r);
}
#define cugeo_raster_memory_resource_codec_info_impl binding_info
#define cugeo_raster_memory_resource_retain_impl binding_retain
#define nvjpeg2kDecodeImage sdk_callbacks::Decode
#define nvjpeg2kCreateV2 sdk_callbacks::Create
#include "../kernels/io/nvjpeg2k.cpp"
#include "jpeg2000_native_test_pool.hpp"
#undef nvjpeg2kCreateV2
#undef nvjpeg2kDecodeImage
#undef cugeo_raster_memory_resource_codec_info_impl
#undef cugeo_raster_memory_resource_retain_impl

#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>

namespace {
struct ResourceOptions {
  uint32_t kind, residency;
  uintptr_t context;
  int32_t device;
  uint32_t reserved;
  size_t alignment, capacity, records;
};
struct ResourceCallbacks {
  void *owner;
  void (*retain)(void *);
  void (*release)(void *);
  uint32_t (*allocate)(void *, uintptr_t, int32_t, uint32_t, size_t, size_t,
                       uintptr_t, void **);
  uint32_t (*free)(void *, uintptr_t, int32_t, uint32_t, void *, size_t, size_t,
                   uintptr_t);
};
extern "C" int cugeo_raster_memory_resource_create_callbacks_impl(
    const ResourceOptions *, const ResourceCallbacks *, void **);
extern "C" int cugeo_raster_memory_resource_close_impl(void *);
extern "C" int cugeo_raster_memory_resource_create_cuda_async_pool_impl(const ResourceOptions *, void **);
extern "C" void cugeo_raster_memory_resource_test_inject_allocation_status(int);
extern "C" void cugeo_raster_memory_resource_test_inject_event_record_failures(uint32_t);

void require(bool value, const char *message) {
  if (!value) throw std::runtime_error(message);
}
void check(int status, const char *message) { require(status == 0, message); }
std::vector<unsigned char> bytes(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  require(bool(input), "open fixture/oracle");
  const auto length = input.tellg();
  require(length > 0, "nonempty fixture/oracle");
  std::vector<unsigned char> result(static_cast<size_t>(length));
  input.seekg(0);
  require(bool(input.read(reinterpret_cast<char *>(result.data()), result.size())), "read fixture/oracle");
  return result;
}
struct Gate {
  std::atomic<bool> entered{false}, release{false}, stop{false};
  std::atomic<bool> waiting{false}, returned{false};
  static void CUDART_CB Wait(void *p) {
    auto &gate = *static_cast<Gate *>(p);
    gate.entered.store(true);
    while (!gate.release.load()) std::this_thread::yield();
  }
  void Control() {
    struct Release { Gate *gate; ~Release() { gate->release.store(true); } } finally{this};
    while (!waiting.load() && !returned.load() && !stop.load()) std::this_thread::yield();
  }
};
struct Provider {
  size_t retained = 0, current = 0, peak = 0;
  std::unordered_map<void *, size_t> live;
  Gate *gate = nullptr;
  bool stream_mismatch = false, default_free = false;
  uint32_t failure = 0;
  bool observed_default = false, observed_operation = false;
  cudaStream_t operation = nullptr;
  static void retain(void *p) { ++static_cast<Provider *>(p)->retained; }
  static void release(void *p) { --static_cast<Provider *>(p)->retained; }
  static uint32_t allocate(void *p, uintptr_t, int32_t, uint32_t residency,
                           size_t size, size_t, uintptr_t stream, void **out) {
    auto &provider = *static_cast<Provider *>(p);
    provider.stream_mismatch |= sdk_callbacks::active &&
        stream != reinterpret_cast<uintptr_t>(sdk_callbacks::expected);
    provider.observed_default |= stream == 0;
    provider.observed_operation |= stream == reinterpret_cast<uintptr_t>(provider.operation);
    if (provider.failure) return provider.failure;
    const auto status = residency == 3
        ? cudaMallocAsync(out, size, reinterpret_cast<cudaStream_t>(stream))
        : cudaHostAlloc(out, size, cudaHostAllocMapped);
    if (status != cudaSuccess) return status == cudaErrorMemoryAllocation ? 8 : 6;
    provider.live.emplace(*out, size);
    provider.current += size;
    provider.peak = std::max(provider.peak, provider.current);
    if (residency == 2 && provider.gate != nullptr) {
      auto *gate = provider.gate;
      provider.gate = nullptr;
      std::memset(*out, 0, size);
      sdk_callbacks::inspect_pinned = true;
      if (cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream), Gate::Wait, gate) != cudaSuccess ||
          cudaMemsetAsync(*out, 0x5a, size, reinterpret_cast<cudaStream_t>(stream)) != cudaSuccess)
        return 6;
    }
    return 0;
  }
  static uint32_t free(void *p, uintptr_t, int32_t, uint32_t residency, void *pointer,
                       size_t size, size_t, uintptr_t stream) {
    auto &provider = *static_cast<Provider *>(p);
    provider.stream_mismatch |= sdk_callbacks::active &&
        stream != reinterpret_cast<uintptr_t>(sdk_callbacks::expected);
    provider.default_free |= sdk_callbacks::active && stream == 0;
    const auto entry = provider.live.find(pointer);
    if (entry == provider.live.end() || entry->second != size) return 1;
    const auto status = residency == 3
        ? cudaFreeAsync(pointer, reinterpret_cast<cudaStream_t>(stream))
        : cudaFreeHost(pointer);
    if (status != cudaSuccess) return 6;
    provider.current -= size;
    provider.live.erase(entry);
    return 0;
  }
};
struct Source {
  std::vector<unsigned char> data;
  static void retain(void *) {}
  static void release(void *) {}
  SourceBytes source() { return {data.data(), data.size(), this, retain, release}; }
};

void consuming_destroy_quarantine() {
  // The resource contract retains quarantined charges until safe teardown;
  // nvjpeg2kDecodeStateDestroy consumes its handle on allocator free errors.
  for (bool last_execution : {false, true}) {
    CUcontext context = nullptr;
    check(cuCtxGetCurrent(&context), "consuming destroy context");
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "consuming destroy stream");
    Provider device{}, pinned{};
    device.operation = pinned.operation = stream;
    void *resources[2]{};
    size_t index = 0;
    for (auto *provider : {&device, &pinned}) {
      ResourceOptions options{3, index == 0 ? 3U : 2U, reinterpret_cast<uintptr_t>(context),
                              0, 0, 256, 64 << 20, 64};
      ResourceCallbacks callbacks{provider, Provider::retain, Provider::release, Provider::allocate, Provider::free};
      check(cugeo_raster_memory_resource_create_callbacks_impl(&options, &callbacks, &resources[index++]), "consuming destroy resource");
    }
    Source source{bytes("tests/data/jpeg2000/raw_u8_c4_tiled.j2k")};
    const auto expected = bytes("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip");
    void *prepared = nullptr, *execution = nullptr, *output = nullptr;
    NativeInfo info{}; char error[512]{};
    check(explicit_state_preparation(source.source(), reinterpret_cast<uintptr_t>(stream), 0, 0, resources[0], resources[1], &prepared, &info, error, sizeof(error)), "prepare consuming destroy");
    auto *state = static_cast<Prepared *>(prepared)->state.get();
    std::weak_ptr<State> retained = static_cast<Prepared *>(prepared)->state;
    check(cudaMalloc(&output, expected.size()), "consuming destroy output");
    void *claim1 = nullptr;
    check(cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim1), "acquire scalar execution");
    require(claim1 != nullptr, "scalar execution claim unavailable");
    check(cugeo_raster_nvjpeg2k_enqueue_impl(claim1, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, info.width, info.height,
        output, expected.size(), info.width, info.height, info.components,
        info.width * info.components, info.pixel_type, &execution, error, sizeof(error)), "enqueue consuming destroy");
    auto *slot = static_cast<Decode *>(execution)->slot.get();
    if (last_execution) check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "close preparation before consuming destroy");
    check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait consuming destroy");
    std::vector<unsigned char> actual(expected.size());
    check(cudaMemcpyAsync(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost, stream), "copy consuming destroy pixels");
    check(cudaStreamSynchronize(stream), "observe consuming destroy pixels");
    require(actual == expected, "consuming destroy pixels differ from GDAL");
    if (!last_execution) check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "return consuming destroy state");
    cugeo_raster_memory_resource_test_inject_event_record_failures(1);
    const int first = last_execution ? cugeo_raster_nvjpeg2k_execution_close_impl(execution)
                                     : cugeo_raster_nvjpeg2k_prepared_close_impl(prepared);
    require(first == NVJPEG2K_STATUS_ALLOCATOR_FAILURE, "consuming destroy lost primary SDK free error");
    require(slot->decoder == nullptr, "SDK destroy error retained a consumed decode-state pointer");
    require(state->handle != nullptr && slot->codestream != nullptr && !retained.expired(),
            "consuming destroy dropped remaining parent cleanup");
    check(cudaStreamSynchronize(nullptr), "observe consuming destroy frees");
    NativeMemory memory{};
    check(memory_snapshot(*state, &memory), "consuming destroy quarantined charge");
    require(memory.device_current_bytes + memory.pinned_current_bytes != 0,
            "consuming SDK destroy uncharged quarantined resource records");
    if (last_execution) check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "retry consuming execution cleanup");
    else check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "retry consuming preparation cleanup");
    require(retained.expired(), "retry retained final native parent");
    uint64_t retained_charge = 0;
    for (size_t side = 0; side < 2; ++side) {
      uint64_t capacity = 0, current = 0, peak = 0, allocations = 0;
      check(cugeo_raster_memory_resource_codec_info_impl(resources[side],
          reinterpret_cast<uintptr_t>(context), side == 0 ? 3 : 2,
          &capacity, &current, &peak, &allocations), "retained quarantine after parent retry");
      retained_charge += current;
    }
    require(retained_charge != 0, "parent retry prematurely uncharged quarantine");
    for (auto *resource : resources) cugeo_raster_memory_resource_release_impl(resource);
    require(device.retained == 0 && pinned.retained == 0 && device.current == 0 && pinned.current == 0 &&
            device.live.empty() && pinned.live.empty(), "quarantined SDK cleanup lost or double-freed provider storage");
    check(cudaFree(output), "free consuming destroy output");
    check(cudaStreamDestroy(stream), "destroy consuming destroy stream");
  }
  std::puts("PASS SDK consuming destroy with quarantine: primary error, cleared raw state, retained charge and safe retry");
}

void binding_failures() {
  CUcontext context = nullptr;
  check(cuCtxGetCurrent(&context), "binding context");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "binding stream");
  Provider device{}, pinned{};
  void *resources[2]{};
  size_t index = 0;
  for (auto *provider : {&device, &pinned}) {
    ResourceOptions options{3, index == 0 ? 3U : 2U, reinterpret_cast<uintptr_t>(context),
                            0, 0, 256, 64 << 20, 64};
    ResourceCallbacks callbacks{provider, Provider::retain, Provider::release, Provider::allocate, Provider::free};
    check(cugeo_raster_memory_resource_create_callbacks_impl(&options, &callbacks, &resources[index++]), "binding resource");
  }
  Source source{bytes("tests/data/jpeg2000/raw_u8_c4_tiled.j2k")};
  NativeInfo info{};
  char error[512]{};
  for (int site : {0, 1}) for (int owner : {0, 1}) for (int fault : {1, 3, 1002, 1001, -1001}) {
    binding_probe::site = site;
    binding_probe::skip = owner;
    binding_probe::failure = fault;
    void *prepared = reinterpret_cast<void *>(1);
    const int status = explicit_state_preparation(source.source(), reinterpret_cast<uintptr_t>(stream), 0, 0, resources[0], resources[1], &prepared, &info, error, sizeof(error));
    const int expected = fault == 1 ? kResourceConfiguration : (fault < 0 ? fault - 10000 : fault + 10000);
    require(status == expected && prepared == nullptr, "resource binding preserves primary status namespace");
    // A failed second bind must release the first provider's native retain.
    for (auto *resource : resources) {
      check(cugeo_raster_memory_resource_retain_impl(resource), "binding cleanup retain");
      cugeo_raster_memory_resource_release_impl(resource);
    }
  }
  void *prepared = nullptr;
  check(explicit_state_preparation(source.source(), reinterpret_cast<uintptr_t>(stream), 0, 0, resources[0], resources[1], &prepared, &info, error, sizeof(error)), "binding retry");
  for (int owner : {0, 1}) for (int fault : {3, 1002, 1001, -1001}) {
    binding_probe::site = 0;
    binding_probe::skip = owner;
    binding_probe::failure = fault;
    NativeMemory memory{};
    require(memory_snapshot(*static_cast<Prepared *>(prepared)->state, &memory) ==
        (fault < 0 ? fault - 10000 : fault + 10000), "resource receipt preserves status namespace");
  }
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "binding retry close");
  for (auto *resource : resources) {
    check(cugeo_raster_memory_resource_close_impl(resource), "binding rollback releases every retain");
    cugeo_raster_memory_resource_release_impl(resource);
  }
  require(device.retained == 0 && pinned.retained == 0, "binding backing owners released");
  check(cudaStreamDestroy(stream), "binding stream close");
  std::puts("PASS resource binding/receipt primary provenance and cleanup");
}

struct Peaks { size_t device, pinned; };
Peaks run(uint32_t failure, bool pinned_failure, size_t records,
          Peaks caps = {64 * 1024 * 1024, 64 * 1024 * 1024},
          bool short_capacity = false, bool gate_pinned = false, bool cleanup = false) {
  CUcontext context = nullptr;
  check(cuCtxGetCurrent(&context), "current context");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "caller stream");
  Provider device{}, pinned{};
  device.operation = pinned.operation = stream;
  void *resources[2]{};
  size_t index = 0;
  for (auto *provider : {&device, &pinned}) {
    ResourceOptions options{failure >= 8 && index == 0 ? 2U : 3U, index == 0 ? 3U : 2U, reinterpret_cast<uintptr_t>(context),
                            0, 0, 256, index == 0 ? caps.device : caps.pinned, records};
    ResourceCallbacks callbacks{provider, Provider::retain, Provider::release,
                                Provider::allocate, Provider::free};
    const int status = failure >= 8 && index == 0
        ? cugeo_raster_memory_resource_create_cuda_async_pool_impl(&options, &resources[index])
        : cugeo_raster_memory_resource_create_callbacks_impl(&options, &callbacks, &resources[index]);
    check(status, "resource creation");
    ++index;
  }
  Gate gate;
  if (gate_pinned) {
    pinned.gate = &gate;
    sdk_callbacks::wait_signal.store(&gate.waiting);
    sdk_callbacks::return_signal.store(&gate.returned);
  }
  std::thread controller;
  if (gate_pinned) controller = std::thread([&] { gate.Control(); });
  Source source{bytes("tests/data/jpeg2000/raw_u8_c4_tiled.j2k")};
  const auto expected = bytes("tests/data/jpeg2000/raw_u8_c4_tiled.oracle.bip");
  void *prepared = nullptr, *execution = nullptr, *output = nullptr;
  NativeInfo info{};
  char error[512]{};
  check(explicit_state_preparation(source.source(), reinterpret_cast<uintptr_t>(stream), caps.device, caps.pinned, resources[0], resources[1], &prepared, &info, error, sizeof(error)), "prepare resource scalar");
  require(cugeo_raster_memory_resource_close_impl(resources[0]) == 2,
          "decoder must retain empty resource before first allocation");
  auto *state = static_cast<Prepared *>(prepared)->state.get();
  std::weak_ptr<State> retained = static_cast<Prepared *>(prepared)->state;
  const pid_t child = fork();
  require(child >= 0, "fork process check");
  if (child == 0) {
    void *inherited = nullptr;
    const int status = explicit_state_preparation(source.source(), reinterpret_cast<uintptr_t>(stream), 0, 0, resources[0], resources[1], &inherited, &info, error, sizeof(error));
    _exit(!context_matches(*state) && status == kResourceConfiguration && inherited == nullptr ? 0 : 1);
  }
  int child_status = 0;
  require(waitpid(child, &child_status, 0) == child && WIFEXITED(child_status) &&
          WEXITSTATUS(child_status) == 0, "native creator PID refusal");
  if (cleanup) {
    cudaStream_t callback_stream = nullptr;
    check(cudaStreamCreateWithFlags(&callback_stream, cudaStreamNonBlocking), "unequal callback stream");
    for (bool quarantine : {false, true}) {
      void *scratch = nullptr;
      check(device_malloc(&state->device, &scratch, 256, callback_stream), "manual codec callback allocation");
      Gate pending;
      if (!quarantine) check(cudaLaunchHostFunc(callback_stream, Gate::Wait, &pending), "pending free gate");
      if (quarantine) cugeo_raster_memory_resource_test_inject_event_record_failures(1);
      AllocationEvidence evidence(*state);
      const int freed = device_free(&state->device, scratch, 256, callback_stream);
      NativeMemory charged{};
      const int snapshot = memory_snapshot(*state, &charged);
      pending.release.store(true);
      check(cudaStreamSynchronize(callback_stream), "independent/final pending free release");
      require(snapshot == 0 && charged.device_current_bytes == 256, "pending/quarantined free retains exact charge");
      require(freed == (quarantine ? 1 : 0), "cleanup failure preserves callback result");
      require(prepare_codec_error(evidence, nullptr, 0, "free is not allocation", NVJPEG2K_STATUS_EXECUTION_FAILED) == 6,
              "free failure never proves allocation exhaustion");
      check(memory_snapshot(*state, &charged), "reconciled snapshot");
      require(charged.device_current_bytes == (quarantine ? 256 : 0), "only completed event frees reconcile");
    }
    check(cudaStreamDestroy(callback_stream), "destroy unequal callback stream");
    CUcontext other = nullptr;
#if CUDA_VERSION >= 13000
    check(cuCtxCreate(&other, nullptr, 0, 0), "other context");
#else
    check(cuCtxCreate(&other, 0, 0), "other context");
#endif
    const bool wrong_context = !context_matches(*state);
    check(cuCtxSetCurrent(context), "restore resource context");
    check(cuCtxDestroy_v2(other), "destroy other context");
    require(wrong_context, "native decoder refuses context drift");
    check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "close quarantined decoder owner");
    for (auto *resource : resources) cugeo_raster_memory_resource_release_impl(resource);
    require(retained.expired() && device.retained == 0 && pinned.retained == 0 &&
        device.current == 0 && pinned.current == 0, "quarantine cleanup retains and finally releases owners");
    check(cudaStreamDestroy(stream), "close cleanup caller stream");
    return {device.peak, pinned.peak};
  }
  check(cudaMalloc(&output, expected.size()), "output allocation");
  (pinned_failure ? pinned : device).failure = failure >= 7 ? 0 : failure == 3 ? 8 : failure;
  sdk_callbacks::fail_after_decode = failure == 7;
  if (failure >= 8) cugeo_raster_memory_resource_test_inject_allocation_status(failure == 8 ? 2 : 1);
  auto enqueue = [&] {
    execution = nullptr;
    void *claim = nullptr;
    const int acquired = cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim);
    if (acquired != 0 || claim == nullptr) return acquired;
    return cugeo_raster_nvjpeg2k_enqueue_impl(claim, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, info.width, info.height,
        output, expected.size(), info.width, info.height, info.components,
        info.width * info.components, info.pixel_type, &execution, error, sizeof(error));
  };
  const int status = enqueue();
  gate.stop.store(true);
  if (controller.joinable()) controller.join();
  sdk_callbacks::wait_signal.store(nullptr);
  sdk_callbacks::return_signal.store(nullptr);
  if (gate_pinned) require(sdk_callbacks::pinned_ready,
      "pinned SDK callback must return host-ready before SDK staging");
  if (failure || records == 1 || short_capacity) {
    require(failure == 8 ? status == 1002 : ((failure == 6 || failure == 7 || failure == 9) ? (status == 5 || status == 6) : status == kNativeCapacity),
            "typed resource failure only");
    require(execution == nullptr, "failed decode has no execution");
    if (failure == 3 || failure >= 7) {
      device.failure = pinned.failure = 0;
      sdk_callbacks::fail_after_decode = false;
      check(enqueue(), "retry after backing or partial-submission failure");
      check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait retry");
      std::vector<unsigned char> actual(expected.size());
      check(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost), "copy retry pixels");
      require(actual == expected, "retry exact GDAL pixels");
      check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "close retry");
    }
    check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "failed scalar cleanup");
  } else {
    check(status, "enqueue resource scalar");
    NativeMemory memory{};
    check(cugeo_raster_nvjpeg2k_execution_memory_impl(execution, &memory), "resource snapshot");
    require(memory.device_allocation_calls != 0 && memory.pinned_allocation_calls != 0,
            "both providers must serve SDK scratch");
    check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "prepared may close before execution");
    cugeo_raster_memory_resource_release_impl(resources[0]);
    cugeo_raster_memory_resource_release_impl(resources[1]);
    resources[0] = resources[1] = nullptr;
    require(device.retained != 0 && pinned.retained != 0, "native resource owners survive user close");
    check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait decode");
    std::vector<unsigned char> actual(expected.size());
    check(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost), "copy pixels");
    require(actual == expected, "exact GDAL pixels");
    check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "execution cleanup");
    require(device.observed_operation && pinned.observed_operation, "SDK stream forwarded to both providers");
  }
  require(!device.stream_mismatch && !pinned.stream_mismatch,
          "resource must receive exact SDK callback stream including zero");
  if (!failure && records != 1 && !short_capacity)
    require(device.default_free && pinned.default_free, "SDK default-stream teardown forwarded");
  require(retained.expired(), "all decoder owners retired");
  for (auto *resource : resources) cugeo_raster_memory_resource_release_impl(resource);
  require(device.retained == 0 && pinned.retained == 0, "all provider owners released");
  check(cudaFree(output), "free output");
  check(cudaStreamDestroy(stream), "destroy caller stream");
  require(device.current == 0 && pinned.current == 0 && device.live.empty() && pinned.live.empty(),
          "independent allocation-list model must retire every backing allocation");
  return {device.peak, pinned.peak};
}
}
int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const std::string mode = argc == 1 ? "all" : argv[1];
  require(argc <= 2 && (mode == "all" || mode == "--activation-only" ||
      mode == "--binding-only" || mode == "--readiness-only" || mode == "--cleanup-only" || mode == "--capacity-only"), "resource test arguments");
  check(cudaSetDevice(0), "select device");
  if (mode == "all" || mode == "--cleanup-only") consuming_destroy_quarantine();
  if (mode == "--cleanup-only") {
    run(0, false, 64, {64 * 1024 * 1024, 64 * 1024 * 1024}, false, false, true);
    return 0;
  }
  if (mode == "all" || mode == "--binding-only") binding_failures();
  if (mode == "--binding-only") return 0;
  const auto peak = run(0, false, 64);
  if (mode == "--activation-only") return 0;
  if (mode == "--readiness-only") { run(0, false, 64, peak, false, true); return 0; }
  require(peak.device != 0 && peak.pinned != 0, "nonempty independent scratch allocation model");
  run(0, false, 64, peak);
  run(0, false, 64, {peak.device - 1, peak.pinned}, true);
  run(0, false, 64, {peak.device, peak.pinned - 1}, true);
  if (mode == "--capacity-only") return 0;
  run(0, false, 64, peak, false, true);
  std::printf("independent model device_peak=%zu pinned_peak=%zu\n", peak.device, peak.pinned);
  run(3, false, 64);
  run(3, true, 64);
  run(0, false, 1);
  run(6, false, 64);
  run(6, true, 64);
  run(7, false, 64);
  run(8, false, 64);
  run(9, false, 64);
  run(0, false, 64, {64 * 1024 * 1024, 64 * 1024 * 1024}, false, false, true);
  std::puts("PASS scalar resource activation, backing/record failures, ownership, PID and GDAL pixels");
}
