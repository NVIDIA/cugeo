// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Merge-tier native binding qualification via tools/test-jpeg2000-direct.sh.
#include <cuda_runtime.h>
#include <nvjpeg2k.h>
#include <cstdio>
#include <set>

// Valid live handles do not provide a deterministic SDK destruction failure.
static bool reject_binding_close = false, reject_stream_close = false;
static nvjpeg2kStream_t rejected_codestream = nullptr;
static cudaStream_t rejected_sync_stream = nullptr;
static std::set<nvjpeg2kStream_t> live_codestreams;
static std::set<nvjpeg2kDecodeState_t> live_states, tile_states;
static std::set<nvjpeg2kStream_t> tile_codestreams;
static std::set<cudaStream_t> synchronized_streams;
static size_t codec_calls = 0;
static bool reject_binding_parse = false;
static bool reject_decode_area = false, reject_scalar_event = false, reject_scalar_wait = false;
static bool reject_params_create = false, reject_params_format = false, reject_params_destroy = false;
static nvjpeg2kStatus_t create_decode_state(nvjpeg2kHandle_t owner, nvjpeg2kDecodeState_t *out) {
  ++codec_calls;
  const auto status = nvjpeg2kDecodeStateCreate(owner, out);
  if (status == NVJPEG2K_STATUS_SUCCESS) {
    live_states.insert(*out);
  }
  return status;
}
static nvjpeg2kStatus_t destroy_decode_state(nvjpeg2kDecodeState_t state) {
  if (live_states.erase(state) == 0) {
    std::fputs("destroy of a consumed SDK decode state\n", stderr);
    std::abort();
  }
  const auto status = nvjpeg2kDecodeStateDestroy(state);
  return status;
}
static nvjpeg2kStatus_t decode_image(nvjpeg2kHandle_t owner, nvjpeg2kDecodeState_t state,
    nvjpeg2kStream_t source, nvjpeg2kDecodeParams_t params, nvjpeg2kImage_t *out, cudaStream_t stream) {
  ++codec_calls;
  return nvjpeg2kDecodeImage(owner, state, source, params, out, stream);
}
static nvjpeg2kStatus_t decode_tile(nvjpeg2kHandle_t owner, nvjpeg2kDecodeState_t state,
    nvjpeg2kStream_t source, nvjpeg2kDecodeParams_t params, uint32_t tile, uint32_t levels,
    nvjpeg2kImage_t *out, cudaStream_t stream) {
  ++codec_calls;
  tile_states.insert(state);
  tile_codestreams.insert(source);
  return nvjpeg2kDecodeTile(owner, state, source, params, tile, levels, out, stream);
}
static nvjpeg2kStatus_t set_decode_area(nvjpeg2kDecodeParams_t params,
    uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1) {
  ++codec_calls;
  if (reject_decode_area) return NVJPEG2K_STATUS_INVALID_PARAMETER;
  return nvjpeg2kDecodeParamsSetDecodeArea(params, x0, x1, y0, y1);
}
static nvjpeg2kStatus_t create_decode_params(nvjpeg2kDecodeParams_t *out) {
  ++codec_calls;
  if (reject_params_create) return NVJPEG2K_STATUS_EXECUTION_FAILED;
  return nvjpeg2kDecodeParamsCreate(out);
}
static nvjpeg2kStatus_t format_decode_params(nvjpeg2kDecodeParams_t params, nvjpeg2kImageFormat_t format) {
  if (reject_params_format) return NVJPEG2K_STATUS_EXECUTION_FAILED;
  return nvjpeg2kDecodeParamsSetOutputFormat(params, format);
}
static nvjpeg2kStatus_t destroy_decode_params(nvjpeg2kDecodeParams_t params) {
  if (reject_params_destroy) {
    std::fputs("injected lane parameter cleanup failure\n", stderr);
    return NVJPEG2K_STATUS_EXECUTION_FAILED;
  }
  return nvjpeg2kDecodeParamsDestroy(params);
}
static nvjpeg2kStatus_t create_binding_stream(nvjpeg2kStream_t *stream) {
  ++codec_calls;
  const auto status = nvjpeg2kStreamCreate(stream);
  if (status == NVJPEG2K_STATUS_SUCCESS) live_codestreams.insert(*stream);
  return status;
}
static nvjpeg2kStatus_t parse_binding_stream(nvjpeg2kHandle_t owner,
    const unsigned char *data, size_t size, int metadata, int save, nvjpeg2kStream_t stream) {
  if (reject_binding_parse) return NVJPEG2K_STATUS_EXECUTION_FAILED;
  return nvjpeg2kStreamParse(owner, data, size, metadata, save, stream);
}
static nvjpeg2kStatus_t destroy_binding_stream(nvjpeg2kStream_t stream) {
  if (live_codestreams.erase(stream) == 0) {
    std::fputs("destroy of a consumed SDK codestream\n", stderr);
    std::abort();
  }
  const auto status = nvjpeg2kStreamDestroy(stream);
  if (status != NVJPEG2K_STATUS_SUCCESS) return status;
  if (reject_binding_close || stream == rejected_codestream) {
    std::fputs("injected binding cleanup failure\n", stderr);
    return NVJPEG2K_STATUS_EXECUTION_FAILED;
  }
  return status;
}
static cudaError_t destroy_lane_stream(cudaStream_t stream) {
  if (reject_stream_close) {
    std::fputs("injected lane stream cleanup failure\n", stderr);
    return cudaErrorInvalidValue;
  }
  return cudaStreamDestroy(stream);
}
static cudaError_t synchronize_lane_stream(cudaStream_t stream) {
  synchronized_streams.insert(stream);
  if (stream == rejected_sync_stream) {
    std::fputs("injected slot synchronization failure\n", stderr);
    return cudaErrorInvalidValue;
  }
  return cudaStreamSynchronize(stream);
}
static cudaError_t record_scalar_event(cudaEvent_t event, cudaStream_t stream) {
  if (reject_scalar_event) {
    reject_scalar_event = false;
    return cudaErrorInvalidValue;
  }
  return cudaEventRecord(event, stream);
}
static cudaError_t wait_scalar_event(cudaEvent_t event) {
  if (reject_scalar_wait) { reject_scalar_wait = false; return cudaErrorInvalidValue; }
  return cudaEventSynchronize(event);
}
#define cudaEventSynchronize wait_scalar_event
#define cudaEventRecord record_scalar_event
#define nvjpeg2kDecodeStateCreate create_decode_state
#define nvjpeg2kDecodeStateDestroy destroy_decode_state
#define nvjpeg2kDecodeImage decode_image
#define nvjpeg2kDecodeTile decode_tile
#define nvjpeg2kDecodeParamsSetDecodeArea set_decode_area
#define nvjpeg2kDecodeParamsCreate create_decode_params
#define nvjpeg2kDecodeParamsSetOutputFormat format_decode_params
#define nvjpeg2kDecodeParamsDestroy destroy_decode_params
#define cudaStreamSynchronize synchronize_lane_stream
#define nvjpeg2kStreamParse parse_binding_stream
#define nvjpeg2kStreamCreate create_binding_stream
#define nvjpeg2kStreamDestroy destroy_binding_stream
#define cudaStreamDestroy destroy_lane_stream
#include "../kernels/io/nvjpeg2k.cpp"
#include "jpeg2000_native_test_pool.hpp"
#undef cudaEventSynchronize
#undef cudaEventRecord
#undef nvjpeg2kDecodeStateCreate
#undef nvjpeg2kDecodeStateDestroy
#undef nvjpeg2kDecodeImage
#undef nvjpeg2kDecodeTile
#undef nvjpeg2kDecodeParamsSetDecodeArea
#undef nvjpeg2kDecodeParamsCreate
#undef nvjpeg2kDecodeParamsSetOutputFormat
#undef nvjpeg2kDecodeParamsDestroy
#undef cudaStreamSynchronize
#undef cudaStreamDestroy
#undef nvjpeg2kStreamDestroy
#undef nvjpeg2kStreamCreate
#undef nvjpeg2kStreamParse

#include <condition_variable>
#include <fstream>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
void require(bool value, const char *what) {
  if (!value) throw std::runtime_error(what);
}
void check(int status, const char *what) {
  if (status != 0) throw std::runtime_error(std::string(what) + ": " + std::to_string(status));
}
std::vector<unsigned char> bytes(const std::string &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(input), "open fixture/oracle");
  const auto size = input.tellg();
  require(size > 0, "nonempty fixture/oracle");
  std::vector<unsigned char> result(static_cast<size_t>(size));
  input.seekg(0);
  require(static_cast<bool>(input.read(reinterpret_cast<char *>(result.data()), result.size())), "read fixture/oracle");
  return result;
}
struct Snapshot {
  std::vector<unsigned char> data;
  std::atomic<unsigned> references{1};
  bool *alive;
  Snapshot(const char *path, bool &live) : data(bytes(std::string("tests/data/jpeg2000/") + path)), alive(&live) { live = true; }
  ~Snapshot() { *alive = false; }
  static void retain(void *value) { static_cast<Snapshot *>(value)->references.fetch_add(1); }
  static void release(void *value) {
    auto *snapshot = static_cast<Snapshot *>(value);
    if (snapshot->references.fetch_sub(1) == 1) delete snapshot;
  }
  SourceBytes source() { return {data.data(), data.size(), this, retain, release}; }
};
struct BudgetOwner {
  std::atomic<unsigned> references{1};
  bool *alive;
  explicit BudgetOwner(bool &live) : alive(&live) { live = true; }
  ~BudgetOwner() { *alive = false; }
  static void retain(const void *value) {
    const_cast<BudgetOwner *>(static_cast<const BudgetOwner *>(value))->references.fetch_add(1);
  }
  static void release(const void *value) {
    auto *owner = const_cast<BudgetOwner *>(static_cast<const BudgetOwner *>(value));
    if (owner->references.fetch_sub(1) == 1) delete owner;
  }
};
struct Fixture {
  const char *name;
  uint32_t width, height, components, precision, tile_width, tile_height, levels;
  std::vector<unsigned char> oracle() const {
    std::string path(name);
    path.replace(path.find_last_of('.'), std::string::npos, ".oracle.bip");
    return bytes("tests/data/jpeg2000/" + path);
  }
  void metadata(const NativeInfo &info) const {
    require(info.width == width && info.height == height && info.components == components &&
            info.precision == precision && info.pixel_type == (precision <= 8 ? NVJPEG2K_UINT8 : NVJPEG2K_UINT16) &&
            info.tile_width == tile_width && info.tile_height == tile_height &&
            info.tiles_x == (width + tile_width - 1) / tile_width &&
            info.tiles_y == (height + tile_height - 1) / tile_height && info.resolution_levels == levels,
            "binding metadata differs from pinned GDAL fixture facts");
  }
};
const Fixture a{"raw_u8_c1.j2k", 32, 24, 1, 8, 32, 24, 3};
const Fixture b{"geojp2_u16_c3.jp2", 40, 28, 3, 16, 40, 28, 3};
const Fixture c{"raw_u8_c4_tiled.j2k", 130, 98, 4, 8, 64, 48, 5};

struct Gate {
  std::mutex mutex;
  std::condition_variable changed;
  bool entered = false, release_armed = false, cancelled = false, released = false;
  cudaStream_t stream = nullptr;
  std::thread controller;
  Gate() : controller([this] {
    std::unique_lock<std::mutex> lock(mutex);
    changed.wait(lock, [this] { return cancelled || (entered && release_armed); });
    released = true;
    changed.notify_all();
  }) {}
  ~Gate() {
    { std::lock_guard<std::mutex> lock(mutex); cancelled = true; changed.notify_all(); }
    controller.join();
    if (stream != nullptr && cudaStreamSynchronize(stream) != cudaSuccess) std::abort();
  }
  static void CUDART_CB wait(void *value) {
    auto &gate = *static_cast<Gate *>(value);
    std::unique_lock<std::mutex> lock(gate.mutex);
    gate.entered = true;
    gate.changed.notify_all();
    gate.changed.wait(lock, [&gate] { return gate.released; });
  }
  void arm_release() {
    std::lock_guard<std::mutex> lock(mutex);
    release_armed = true;
    changed.notify_all();
  }
};

void decode(void *lane, const Fixture &fixture, const std::function<void()> &before_wait = [] {}) {
  const auto expected = fixture.oracle();
  void *output = nullptr;
  check(cudaMalloc(&output, expected.size()), "allocate native output");
  const size_t row = fixture.width * fixture.components * (fixture.precision <= 8 ? 1 : 2);
  char error[512]{};
  int acquired = 0;
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(&lane, 1, &acquired), "claim bound lane");
  require(acquired == 1, "bound lane claim is busy");
  check(cugeo_raster_nvjpeg2k_lane_decode_impl(lane, UINT32_MAX, 0, 0, fixture.width,
      fixture.height, output, expected.size(), row, error, sizeof(error), nullptr), "decode bound lane");
  before_wait();
  check(cugeo_raster_nvjpeg2k_lane_wait_impl(lane), "wait bound lane");
  std::vector<unsigned char> actual(expected.size());
  check(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost), "copy native pixels");
  check(cudaFree(output), "free native output");
  require(actual == expected, "native bound pixels differ from GDAL oracle");
  check(cugeo_raster_nvjpeg2k_lane_release_impl(lane), "release completed batch slot");
}

void dynamic_population() {
  check(cudaSetDevice(0), "select population device");
  bool live_a = false, live_b = false;
  size_t signals = 0;
  auto *source_a = new Snapshot(a.name, live_a);
  auto *source_b = new Snapshot(b.name, live_b);
  void *owner = nullptr, *prepared_a = nullptr, *prepared_b = nullptr;
  NativeInfo info{}; char error[512]{};
  Availability available{&signals, nullptr, nullptr,
      [](const void *value) { ++*static_cast<size_t *>(const_cast<void *>(value)); }};
  check(cugeo_raster_nvjpeg2k_decoder_open_impl(source_a->source(), 0, 0, 16, available,
      {}, nullptr, nullptr, &owner, &info, error, sizeof(error)), "open two-bank population owner");
  auto *state = static_cast<Decoder *>(owner)->state.get();
  cudaStream_t streams[2]{};
  for (auto &stream : streams)
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create population caller stream");
  for (auto pair : {std::make_pair(source_a, &prepared_a), std::make_pair(source_b, &prepared_b)})
    check(cugeo_raster_nvjpeg2k_prepare_impl(pair.first->source(), reinterpret_cast<uintptr_t>(streams[0]), owner, pair.second, &info, error, sizeof(error)), "prepare population source");
  Snapshot::release(source_a); Snapshot::release(source_b);
  require(state->slots.empty(), "preparation allocated a state slot");
  void *lanes[16]{}, *outputs[16]{};
  for (size_t i = 0; i < 16; ++i) {
    check(cugeo_raster_nvjpeg2k_lane_open_impl(owner, &lanes[i], error, sizeof(error)), "open population lane");
    check(cudaMalloc(&outputs[i], a.oracle().size()), "allocate population caller output");
  }
  for (size_t bank = 0; bank < 2; ++bank) {
    int acquired = 0;
    check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(lanes + bank * 8, 8, &acquired), "claim bank population");
    require(acquired == 1, "configured bank population was reduced");
  }
  for (size_t i = 0; i < 16; ++i) {
    check(cugeo_raster_nvjpeg2k_lane_decode_impl(lanes[i], UINT32_MAX, 0, 0, a.width, a.height,
        outputs[i], a.oracle().size(), a.width, error, sizeof(error), nullptr), "decode populated state");
    check(cugeo_raster_nvjpeg2k_lane_wait_impl(lanes[i]), "observe populated state completion");
    std::vector<unsigned char> actual(a.oracle().size());
    check(cudaMemcpy(actual.data(), outputs[i], actual.size(), cudaMemcpyDeviceToHost), "copy population pixels");
    require(actual == a.oracle(), "population pixels differ from GDAL");
  }
  void *scalar_output = nullptr, *execution = nullptr;
  check(cudaMalloc(&scalar_output, b.oracle().size()), "allocate population scalar output");
  auto enqueue = [&](void *prepared, const Fixture &fixture, cudaStream_t stream, void **out) {
    *out = nullptr;
    void *claim = nullptr;
    const int acquired = cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim);
    if (acquired != 0 || claim == nullptr) return acquired;
    return cugeo_raster_nvjpeg2k_enqueue_impl(claim, reinterpret_cast<uintptr_t>(stream),
        0, 0, 0, fixture.width, fixture.height, scalar_output, b.oracle().size(),
        fixture.width, fixture.height, fixture.components,
        fixture.width * fixture.components * (fixture.precision <= 8 ? 1 : 2),
        fixture.precision <= 8 ? NVJPEG2K_UINT8 : NVJPEG2K_UINT16, out, error, sizeof(error));
  };
  const auto before = codec_calls;
  check(enqueue(prepared_a, a, streams[0], &execution), "scalar population pressure control");
  require(execution == nullptr && codec_calls == before && state->slots.size() == 16,
      "scalar contention changed capacity or submitted codec work");
  check(cugeo_raster_nvjpeg2k_decoder_retire_impl(owner), "trim with retained bank claims");
  for (size_t i = 0; i < 8; ++i)
    check(cugeo_raster_nvjpeg2k_lane_release_impl(lanes[i]), "release first bank population");
  for (auto run : {std::make_pair(prepared_a, &a), std::make_pair(prepared_b, &b), std::make_pair(prepared_a, &a)}) {
    const size_t index = run.first == prepared_b ? 1 : 0;
    check(enqueue(run.first, *run.second, streams[index], &execution), "enqueue immutable A/B/A binding");
    require(execution != nullptr && static_cast<Decode *>(execution)->stream == streams[index], "caller stream was not per execution");
    void *busy = nullptr;
    require(enqueue(run.first, *run.second, streams[1 - index], &busy) == kBusy && busy == nullptr,
        "prepared one-in-flight lost invalid control");
    check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait population scalar");
    std::vector<unsigned char> actual(run.second->oracle().size());
    check(cudaMemcpy(actual.data(), scalar_output, actual.size(), cudaMemcpyDeviceToHost), "copy A/B/A population pixels");
    require(actual == run.second->oracle(), "immutable A/B/A pixels differ from GDAL");
    const auto prior_signals = signals;
    check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "release population scalar");
    require(signals > prior_signals, "scalar release did not notify shared availability");
  }
  for (size_t i = 8; i < 16; ++i)
    check(cugeo_raster_nvjpeg2k_lane_release_impl(lanes[i]), "release second bank population");
  check(cugeo_raster_nvjpeg2k_decoder_retire_impl(owner), "trim idle states with retained preparations");
  check(enqueue(prepared_b, b, streams[0], &execution), "execute retained preparation after trim on another stream");
  check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "close scalar after trim");
  require(static_cast<Decoder *>(owner)->state.get() == state, "trim replaced the State");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared_a), "close population preparation A");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared_b), "close population preparation B");
  for (size_t i = 0; i < 16; ++i) {
    check(cugeo_raster_nvjpeg2k_lane_close_impl(lanes[i]), "close population lane");
    check(cudaFree(outputs[i]), "free population output");
  }
  check(cugeo_raster_nvjpeg2k_decoder_close_impl(owner), "close population owner");
  require(!live_a && !live_b, "population retained compressed snapshots");
  check(cudaFree(scalar_output), "free population scalar output");
  for (auto stream : streams) check(cudaStreamDestroy(stream), "destroy population caller stream");
  std::puts("PASS two banks of eight real states, scalar pressure/reuse, immutable A/B/A GDAL pixels, caller streams, retained trim and shared wake");
}

void group_admission() {
  check(cudaSetDevice(0), "select group device");
  bool live = false;
  auto *source = new Snapshot(a.name, live);
  void *decoder = nullptr, *prepared = nullptr, *execution = nullptr;
  void *lanes[2]{};
  NativeInfo info{}; char error[512]{};
  check(cugeo_raster_nvjpeg2k_decoder_open_impl(source->source(), 0, 0, 2, {}, {}, nullptr, nullptr, &decoder,
      &info, error, sizeof(error)), "open group owner");
  const auto before_open = codec_calls;
  for (auto &lane : lanes)
    check(cugeo_raster_nvjpeg2k_lane_open_impl(decoder, &lane, error, sizeof(error)), "open group lane");
  require(codec_calls == before_open, "lane preparation performed per-slot codec setup before group admission");
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create group scalar stream");
  check(cugeo_raster_nvjpeg2k_prepare_impl(source->source(), reinterpret_cast<uintptr_t>(stream), decoder, &prepared, &info, error, sizeof(error)), "prepare group scalar without claim");
  Snapshot::release(source);
  auto *first = static_cast<Lane *>(lanes[0]);
  auto *later = static_cast<Lane *>(lanes[1]);
  auto shared = static_cast<Decoder *>(decoder)->state;
  require(shared->slots.empty(), "preparation allocated slots");
  int acquired = 0;
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(lanes, 1, &acquired), "claim first group slot");
  require(acquired == 1, "preparing consumed a group slot");
  auto first_slot = first->slot;
  void *output = nullptr;
  check(cudaMalloc(&output, 32 * 24), "allocate group output");
  void *claim1 = nullptr;
  check(cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim1), "acquire scalar execution");
  require(claim1 != nullptr, "scalar execution claim unavailable");
  check(cugeo_raster_nvjpeg2k_enqueue_impl(claim1, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, 32, 24, output, 32 * 24,
      32, 24, 1, 32, NVJPEG2K_UINT8, &execution, error, sizeof(error)), "scalar holds later selected state");
  check(cugeo_raster_nvjpeg2k_lane_release_impl(lanes[0]), "release first group slot");
  require(first_slot->decoder == nullptr && first_slot->codestream == nullptr,
      "scalar steering performed codec setup on the earlier slot");
  acquired = -1;
  const auto before_busy = codec_calls;
  for (unsigned phase = 0; phase < 3; ++phase) {
    acquired = -1;
    check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(lanes, 2, &acquired), "try selected group with busy later scalar state");
    require(acquired == 0 && !first_slot->reserved.load() && static_cast<Decode *>(execution)->slot->reserved.load() &&
        !first->reserved && !later->reserved && !first->slot && !later->slot &&
        first_slot->decoder == nullptr && first_slot->codestream == nullptr && codec_calls == before_busy,
        "busy group did codec work or leaked an earlier provisional claim");
    if (phase == 0) { int complete = 0; check(cugeo_raster_nvjpeg2k_execution_query_impl(execution, &complete), "query group scalar"); }
    if (phase == 1) check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait group scalar without releasing claim");
  }
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "close group preparation while scalar pending");
  check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "close scalar and return group state");
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(lanes, 2, &acquired), "retry complete selected group");
  require(acquired == 1 && first->reserved && later->reserved, "group retry did not claim every selected state");
  for (bool create : {true, false}) {
    reject_params_create = create; reject_params_format = !create;
    const int status = cugeo_raster_nvjpeg2k_lane_decode_impl(lanes[0], UINT32_MAX,
        0, 0, 32, 24, output, 32 * 24, 32, error, sizeof(error), nullptr);
    reject_params_create = false; reject_params_format = false;
    require(status == NVJPEG2K_STATUS_EXECUTION_FAILED && first->params == nullptr &&
        !first->submitted && first->reserved && first->slot->reserved.load(),
        "deferred parameter setup lost error, candidate cleanup or retained claim");
    check(cugeo_raster_nvjpeg2k_lane_wait_impl(lanes[0]), "drain rejected parameter setup");
  }
  check(cugeo_raster_nvjpeg2k_decoder_close_impl(decoder), "close submission owner with group retained");
  require(live && first->owner->handle != nullptr, "group lost source or open codec owner");
  for (auto lane : lanes) {
    check(cugeo_raster_nvjpeg2k_lane_decode_impl(lane, UINT32_MAX, 0, 0, 32, 24,
        output, 32 * 24, 32, error, sizeof(error), nullptr), "decode selected group after owner close");
    check(cugeo_raster_nvjpeg2k_lane_wait_impl(lane), "drain selected group");
    auto *native = static_cast<Lane *>(lane);
    require(native->binding->codestream != nullptr &&
        native->slot->codestream != native->binding->codestream &&
        shared->slots[0]->codestream != shared->slots[1]->codestream,
        "shared slots did not retain independent parsed streams");
    require(native->slot->reserved.load(), "wave wait released selected group claim");
    std::vector<unsigned char> actual(32 * 24);
    check(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost), "copy group pixels");
    require(actual == a.oracle(), "group pixels differ from GDAL");
    check(cugeo_raster_nvjpeg2k_lane_release_impl(lane), "complete selected group claim");
  }
  first_slot.reset();
  shared.reset();
  for (auto lane : lanes)
    check(cugeo_raster_nvjpeg2k_lane_close_impl(lane), "retire selected group lane");
  require(!live, "group final cleanup retained source");
  check(cudaFree(output), "free group output");
  check(cudaStreamDestroy(stream), "destroy group caller stream");
  std::puts("PASS transactional selected states: later-scalar busy before codec, rollback, query/wait retention, retry, source/owner close and GDAL pixels");
}

void slot_lifecycles() {
  check(cudaSetDevice(0), "select slot lifecycle device");
  require(live_states.empty(), "prior native qualification retained decode states");
  bool live_a = false, live_c = false, live_roi = false;
  auto *source_a = new Snapshot(a.name, live_a);
  void *owner = nullptr, *lane = nullptr, *prepared_a = nullptr, *prepared_c = nullptr, *prepared_roi = nullptr;
  NativeInfo info{}; char error[512]{};
  check(cugeo_raster_nvjpeg2k_decoder_open_impl(source_a->source(), 0, 0, 2, {}, {}, nullptr, nullptr, &owner,
      &info, error, sizeof(error)), "open common slot owner");
  check(cugeo_raster_nvjpeg2k_lane_open_impl(owner, &lane, error, sizeof(error)), "attach batch lane to common slot");
  void *other_lane = nullptr;
  check(cugeo_raster_nvjpeg2k_lane_open_impl(owner, &other_lane, error, sizeof(error)), "attach independent batch state");
  auto state = static_cast<Decoder *>(owner)->state;
  std::shared_ptr<Slot> slot;
  cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create borrowed slot stream");
  auto prepare = [&](Snapshot *source, void **out) {
    check(cugeo_raster_nvjpeg2k_prepare_impl(source->source(), reinterpret_cast<uintptr_t>(stream), owner, out, &info, error, sizeof(error)), "prepare in common owner");
    Snapshot::release(source);
    require(state->slots.empty(), "preparing allocated a decode slot");
  };
  prepare(source_a, &prepared_a);
  prepare(new Snapshot(c.name, live_c), &prepared_c);
  prepare(new Snapshot(c.name, live_roi), &prepared_roi);
  require(std::none_of(state->slots.begin(), state->slots.end(), [](const auto &value) { return value->reserved.load(); }), "preparing claimed a slot");
  const auto reduced = bytes("tests/data/jpeg2000/raw_u8_c4_tiled.resolution_discard1.oracle.bip");
  void *output = nullptr; size_t pitch = 0;
  check(cudaMallocPitch(&output, &pitch, 65 * 4, 49), "allocate pitched common-slot output");
  auto enqueue = [&](void *prepared, size_t x, size_t y, size_t width, size_t height,
                     size_t components, uint32_t discard, void **out) {
    *out = nullptr;
    void *claim = nullptr;
    const int acquired = cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim);
    if (acquired != 0 || claim == nullptr) return acquired;
    return cugeo_raster_nvjpeg2k_enqueue_impl(claim, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), discard, x, y, width, height,
        output, pitch * 49, width, height, components, pitch, NVJPEG2K_UINT8,
        out, error, sizeof(error));
  };
  auto pixels = [&](const std::vector<unsigned char> &oracle, size_t source_width,
                    size_t x, size_t y, size_t width, size_t height, size_t components) {
    std::vector<unsigned char> actual(pitch * height);
    check(cudaMemcpy2D(actual.data(), pitch, output, pitch, pitch, height, cudaMemcpyDeviceToHost), "copy common slot pixels/padding");
    for (size_t row = 0; row < height; ++row) {
      require(std::equal(actual.begin() + row * pitch, actual.begin() + row * pitch + width * components,
          oracle.begin() + ((y + row) * source_width + x) * components), "common slot pixels differ from pinned GDAL bytes");
      require(std::all_of(actual.begin() + row * pitch + width * components, actual.begin() + (row + 1) * pitch,
          [](unsigned char value) { return value == 0xa5; }), "common slot pitch padding changed");
    }
  };
  auto poison = [&] {
    check(cudaMemset2DAsync(output, pitch, 0xa5, pitch, 49, stream), "poison slot output/padding");
    check(cudaStreamSynchronize(stream), "initialize slot output");
  };
  void *other_output = nullptr;
  check(cudaMalloc(&other_output, 32 * 24), "allocate independent state output");
  int acquired = 0;
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(&other_lane, 1, &acquired), "claim independent state");
  require(acquired == 1, "independent state is busy");
  check(cugeo_raster_nvjpeg2k_lane_decode_impl(other_lane, UINT32_MAX, 0, 0, 32, 24,
      other_output, 32 * 24, 32, error, sizeof(error), nullptr), "decode independent batch state");
  check(cugeo_raster_nvjpeg2k_lane_wait_impl(other_lane), "drain independent state while retaining its reservation");
  std::vector<unsigned char> other_pixels(32 * 24);
  check(cudaMemcpy(other_pixels.data(), other_output, other_pixels.size(), cudaMemcpyDeviceToHost), "copy independent state pixels");
  require(other_pixels == a.oracle(), "independent state differs from GDAL pixels");
  poison(); tile_states.clear(); tile_codestreams.clear();
  void *execution = nullptr;
  {
    Gate gate; gate.stream = stream;
    check(cudaLaunchHostFunc(stream, Gate::wait, &gate), "gate partial scalar submission");
    gate.arm_release(); reject_scalar_event = true;
    require(enqueue(prepared_c, 0, 0, 65, 49, 4, 1, &execution) == 1001 && execution == nullptr &&
            state->slots.size() == 2 && !state->slots[1]->reserved.load() && live_c,
            "partial scalar event failure lost primary error, binding or slot rollback");
  }
  poison();
  tile_states.clear(); tile_codestreams.clear();
  check(enqueue(prepared_c, 0, 0, 65, 49, 4, 1, &execution), "enqueue one-state reduced image");
  // The scalar contract is one state/codestream, without a batch bank.
  auto *selected = static_cast<Decode *>(execution);
  slot = selected->slot;
  require(selected->state == state && tile_states.size() == 1 && tile_codestreams.size() == 1 &&
          tile_states.count(slot->decoder) != 0 && tile_codestreams.count(slot->codestream) != 0,
          "scalar did not use one state/codestream in the common owner");
  const auto &other = *static_cast<Lane *>(other_lane);
  require(other.slot->reserved.load() && other.slot->decoder != slot->decoder &&
          live_states.count(other.slot->decoder) != 0, "independent live state positive control was not exercised");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared_c), "close prepared with common slot pending");
  require(live_c, "scalar slot dropped binding before execution close");
  check(cugeo_raster_nvjpeg2k_decoder_close_impl(owner), "close submission owner with retained slots");
  owner = nullptr;
  require(!state->closed && state->handle != nullptr, "slot lost codec owner after submission close");
  int complete = 0;
  check(cugeo_raster_nvjpeg2k_execution_query_impl(execution, &complete), "query common scalar");
  require(slot->reserved.load(), "query released scalar slot");
  check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait common scalar");
  require(slot->reserved.load(), "wait released scalar slot");
  const auto before_busy = codec_calls;
  void *busy = reinterpret_cast<void *>(1);
  require(enqueue(prepared_a, 0, 0, 32, 24, 1, 0, &busy) == 0 && busy == nullptr,
          "busy scalar failed to return null before submission");
  require(cugeo_raster_nvjpeg2k_lane_decode_impl(lane, UINT32_MAX, 0, 0, 32, 24,
      output, pitch * 49, pitch, error, sizeof(error), nullptr) == kBusy && codec_calls == before_busy,
      "busy slot performed codec work");
  pixels(reduced, 65, 0, 0, 65, 49, 4);
  rejected_sync_stream = stream;
  const int failed_close = cugeo_raster_nvjpeg2k_execution_close_impl(execution);
  rejected_sync_stream = nullptr;
  require(failed_close == 1001 && slot->reserved.load() && live_c,
          "failed scalar close released slot/source or lost typed error");
  {
    Gate gate; gate.stream = stream;
    check(cudaLaunchHostFunc(stream, Gate::wait, &gate), "gate scalar close quiescence");
    gate.arm_release(); synchronized_streams.clear();
    check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "close common scalar slot");
    require(synchronized_streams.count(stream) != 0, "scalar close omitted required host stream quiescence");
  }
  require(!slot->reserved.load(), "scalar close retained slot claim");
  poison();
  check(enqueue(prepared_a, 0, 0, 32, 24, 1, 0, &execution), "reuse reduced slot for source A");
  require(!live_c, "idle rebind retained retired reduced source");
  check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait rebound scalar A");
  pixels(a.oracle(), 32, 0, 0, 32, 24, 1);
  check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "close rebound scalar A");
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(&lane, 1, &acquired), "claim failed setup slot");
  require(acquired == 1, "failed setup slot is busy");
  reject_decode_area = true;
  int invoked = -1;
  const int setup_error = cugeo_raster_nvjpeg2k_lane_decode_impl(lane, UINT32_MAX, 0, 0, 32, 24,
      output, pitch * 49, pitch, error, sizeof(error), &invoked);
  require(invoked == 0, "setup refusal reports a decode invocation");
  reject_decode_area = false;
  require(setup_error == NVJPEG2K_STATUS_INVALID_PARAMETER, "slot setup lost primary SDK error");
  check(cugeo_raster_nvjpeg2k_lane_wait_impl(lane), "drain failed slot setup");
  require(slot->reserved.load(), "failed setup lost its reservation before cleanup");
  check(cugeo_raster_nvjpeg2k_lane_release_impl(lane), "release failed slot setup");
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(&lane, 1, &acquired), "claim batch wave slot");
  require(acquired == 1, "batch wave slot is busy");
  for (unsigned wave = 0; wave < 2; ++wave) {
    check(cugeo_raster_nvjpeg2k_lane_decode_impl(lane, UINT32_MAX, 0, 0, 32, 24,
        output, pitch * 49, pitch, error, sizeof(error), &invoked), "decode batch slot wave");
    require(invoked == 1, "batch slot did not report its decode invocation");
    check(cugeo_raster_nvjpeg2k_lane_wait_impl(lane), "wait batch slot wave");
    require(slot->reserved.load(), "wave wait released pending batch reservation");
    busy = reinterpret_cast<void *>(1);
    const auto before = codec_calls;
    require(enqueue(prepared_roi, 32, 24, 32, 24, 4, 1, &busy) == 0 && busy == nullptr && codec_calls == before,
            "scalar bypassed pending batch reservation after wave wait");
  }
  pixels(a.oracle(), 32, 0, 0, 32, 24, 1);
  check(cugeo_raster_nvjpeg2k_lane_release_impl(lane), "complete batch reservation");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared_a), "close idle scalar preparation");
  rejected_sync_stream = static_cast<Lane *>(lane)->stream->value;
  const int rebind_error = enqueue(prepared_roi, 32, 24, 32, 24, 4, 1, &execution);
  rejected_sync_stream = nullptr;
  require(rebind_error == 1001 && execution == nullptr && !slot->reserved.load() &&
          slot->binding == static_cast<Lane *>(lane)->binding &&
          slot->last_stream == static_cast<Lane *>(lane)->stream->value,
          "failed scalar rebind discarded old binding/stream or lost typed error/claim rollback");
  poison(); tile_states.clear();
  check(enqueue(prepared_roi, 32, 24, 32, 24, 4, 1, &execution), "reuse completed batch slot for scalar ROI");
  require(tile_states.size() == 1, "one-tile ROI used multiple decode states");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared_roi), "close ROI prepared while launched");
  std::weak_ptr<LaneStream> private_stream = static_cast<Lane *>(lane)->stream;
  check(cugeo_raster_nvjpeg2k_lane_close_impl(lane), "retire batch lane while scalar holds its slot");
  require(slot->reserved.load() && live_roi && !private_stream.expired(), "retired lane dropped scalar slot/source/private stream");
  check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait scalar ROI after lane close");
  pixels(reduced, 65, 32, 24, 32, 24, 4);
  check(cugeo_raster_nvjpeg2k_lane_close_impl(other_lane), "close independent live state");
  check(cudaFree(other_output), "free independent state output");
  state.reset(); slot.reset();
  check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "close last common slot owner");
  require(!live_a && !live_roi && live_states.empty() && private_stream.expired(), "last slot cleanup retained native owners");
  check(cudaFree(output), "free slot lifecycle output");
  check(cudaStreamDestroy(stream), "destroy borrowed slot stream");
  std::puts("PASS common bounded scalar/batch slots, prepare without claim, one-state reduced/ROI GDAL pixels, busy before codec, query/wait and wave reservation retention, closure and reuse");
}

void scalar_owned_chain_close() {
  bool live = false;
  auto *source = new Snapshot(a.name, live);
  void *prepared = nullptr, *execution = nullptr, *output = nullptr;
  cudaStream_t stream = nullptr; NativeInfo info{}; char error[512]{};
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create owned-chain stream");
  check(explicit_state_preparation(source->source(), reinterpret_cast<uintptr_t>(stream), 0, 0, nullptr, nullptr, &prepared, &info, error, sizeof(error)), "prepare immutable scalar owner");
  Snapshot::release(source);
  const auto expected = a.oracle();
  check(cudaMalloc(&output, expected.size()), "allocate owned-chain output");
  void *claim2 = nullptr;
  check(cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim2), "acquire scalar execution");
  require(claim2 != nullptr, "scalar execution claim unavailable");
  check(cugeo_raster_nvjpeg2k_enqueue_impl(claim2, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, 32, 24, output,
      expected.size(), 32, 24, 1, 32, NVJPEG2K_UINT8, &execution, error, sizeof(error)), "enqueue immutable binding on shared State");
  check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "observe owned-chain completion");
  {
    Gate gate; gate.stream = stream;
    check(cudaLaunchHostFunc(stream, Gate::wait, &gate), "queue later caller work");
    gate.arm_release(); synchronized_streams.clear();
    check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "close immutable scalar chain");
    // The SDK requires a host stream synchronization before decode-state reuse.
    require(synchronized_streams.count(stream) != 0, "scalar close omitted SDK state retirement synchronization");
  }
  std::vector<unsigned char> actual(expected.size());
  check(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost), "copy owned-chain pixels");
  require(actual == expected, "owned-chain close differs from GDAL pixels");
  reject_binding_parse = true;
  execution = reinterpret_cast<void *>(1);
  reject_params_create = true;
  void *claim3 = nullptr;
  check(cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim3), "acquire scalar execution");
  require(claim3 != nullptr, "scalar execution claim unavailable");
  const int rejected = cugeo_raster_nvjpeg2k_enqueue_impl(claim3, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, 32, 24,
      output, expected.size(), 32, 24, 1, 32, NVJPEG2K_UINT8, &execution, error, sizeof(error));
  reject_params_create = false;
  require(rejected == NVJPEG2K_STATUS_EXECUTION_FAILED && execution == nullptr && live,
      "failed scalar setup lost its primary error, null output or retained binding");
  void *claim4 = nullptr;
  check(cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim4), "acquire scalar execution");
  require(claim4 != nullptr, "scalar execution claim unavailable");
  check(cugeo_raster_nvjpeg2k_enqueue_impl(claim4, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, 32, 24, output,
      expected.size(), 32, 24, 1, 32, NVJPEG2K_UINT8, &execution, error, sizeof(error)), "enqueue failed-observation scalar");
  {
    Gate gate; gate.stream = stream;
    check(cudaLaunchHostFunc(stream, Gate::wait, &gate), "queue work during failed observation cleanup");
    gate.arm_release(); reject_scalar_wait = true;
    require(cugeo_raster_nvjpeg2k_execution_wait_impl(execution) == 1001, "completion observation failure lost its code");
    rejected_sync_stream = stream;
    const int close_error = cugeo_raster_nvjpeg2k_execution_close_impl(execution);
    rejected_sync_stream = nullptr;
    require(close_error == 1001 && static_cast<Decode *>(execution)->slot->reserved.load(),
            "failed completion observation released without a conservative drain");
    check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "retry failed-observation cleanup");
  }
  check(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost), "copy reused owned-chain pixels");
  require(actual == expected, "reused owned-chain pixels differ from GDAL");
  reject_binding_parse = false;
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "close immutable prepared owner");
  check(cudaFree(output), "free owned-chain output");
  check(cudaStreamDestroy(stream), "destroy owned-chain stream");
  require(!live && live_codestreams.empty() && live_states.empty(),
      "owned-chain cleanup retained source, codestream or state");
  std::puts("PASS immutable scalar binding survives setup failure/reuse; SDK stream retirement, safe cleanup and GDAL pixels");
}

void scalar_native_capacity() {
  bool denied = false, live = false;
  auto *source = new Snapshot(a.name, live);
  void *owner = nullptr, *prepared = nullptr, *execution = nullptr, *output = nullptr;
  NativeInfo info{}; char error[512]{}; cudaStream_t stream = nullptr;
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create capacity stream");
  DeviceBudget budget{&denied, [](void *p, size_t) -> int { return !*static_cast<bool *>(p); },
      [](void *, size_t) {}, nullptr, nullptr};
  check(cugeo_raster_nvjpeg2k_decoder_open_impl(source->source(), 0, 0, 16, {}, budget, nullptr, nullptr,
      &owner, &info, error, sizeof(error)), "open scalar native capacity owner");
  check(cugeo_raster_nvjpeg2k_prepare_impl(source->source(), reinterpret_cast<uintptr_t>(stream), owner, &prepared, &info, error, sizeof(error)), "prepare scalar native capacity");
  Snapshot::release(source);
  const auto expected = a.oracle();
  check(cudaMalloc(&output, expected.size()), "allocate capacity output outside codec budget");
  auto enqueue = [&] {
    execution = nullptr;
    void *claim = nullptr;
    const int acquired = cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim);
    if (acquired != 0 || claim == nullptr) return acquired;
    return cugeo_raster_nvjpeg2k_enqueue_impl(claim, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, 32, 24,
      output, expected.size(), 32, 24, 1, 32, NVJPEG2K_UINT8, &execution, error, sizeof(error)); };
  denied = true;
  const int rejected = enqueue();
  denied = false;
  require(rejected == kNativeCapacity && execution == nullptr &&
          !static_cast<Decoder *>(owner)->state->slots[0]->reserved.load() && live,
          "scalar native capacity lost provenance, null output, binding or claim rollback");
  check(enqueue(), "retry scalar after native capacity refusal");
  check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait capacity retry");
  std::vector<unsigned char> actual(expected.size());
  check(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost), "copy capacity retry pixels");
  require(actual == expected, "scalar capacity retry differs from GDAL pixels");
  check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "close capacity retry");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "close capacity prepared");
  check(cugeo_raster_nvjpeg2k_decoder_close_impl(owner), "close capacity owner");
  require(!live && live_states.empty(), "capacity cleanup retained source/state");
  check(cudaFree(output), "free capacity output");
  check(cudaStreamDestroy(stream), "destroy capacity stream");
  std::puts("PASS scalar native capacity 2005, no-submit claim rollback and exact GDAL retry");
}

void qualify() {
  check(cudaSetDevice(0), "select device");
  bool live_a = false, live_b = false, live_a_again = false, live_c = false;
  bool live_budget = false;
  auto *budget = new BudgetOwner(live_budget);
  auto *source_a = new Snapshot(a.name, live_a);
  void *decoder = nullptr, *lane = nullptr;
  NativeInfo info{};
  char error[512]{};
  check(cugeo_raster_nvjpeg2k_decoder_open_impl(source_a->source(), 0, 0, 16, {}, {budget, [](void *, size_t) { return 1; }, [](void *, size_t) {}, BudgetOwner::retain, BudgetOwner::release}, nullptr, nullptr, &decoder,
      &info, error, sizeof(error)), "open retained native decoder");
  BudgetOwner::release(budget);
  require(live_budget, "native handle failed to retain budget callback context");
  a.metadata(info);
  check(cugeo_raster_nvjpeg2k_lane_open_impl(decoder, &lane, error, sizeof(error)), "open bound lane");
  Snapshot::release(source_a);
  require(live_a, "native binding failed to retain source A");
  auto bind = [&](const Fixture &fixture, bool &live) {
    auto *source = new Snapshot(fixture.name, live);
    const int status = cugeo_raster_nvjpeg2k_decoder_bind_impl(decoder, source->source(), &info, error, sizeof(error));
    Snapshot::release(source);
    check(status, "rebind decoder");
    fixture.metadata(info);
    require(live, "rebound decoder failed to retain snapshot");
  };
  decode(lane, a, [&] { bind(b, live_b); require(live_a, "pending lane lost source A after decoder rebind"); });
  auto *native_lane = static_cast<Lane *>(lane);
  auto retained_slot = native_lane->owner->slots.front();
  const auto old_binding = retained_slot->binding.get();
  const auto old_codestream = retained_slot->codestream;
  check(cugeo_raster_nvjpeg2k_lane_bind_impl(lane, decoder), "retain source B for decode");
  const auto new_binding = native_lane->binding.get();
  require(new_binding != old_binding && retained_slot->binding.get() == old_binding,
          "recording a source must leave the idle slot intact");
  const size_t row = b.width * b.components * sizeof(uint16_t);
  void *fault_output = nullptr;
  check(cudaMalloc(&fault_output, row * b.height), "allocate rebind fault output");
  auto decode_rebind = [&] {
    int invoked = -1;
    const int status = cugeo_raster_nvjpeg2k_lane_decode_impl(lane, UINT32_MAX, 0, 0, b.width,
        b.height, fault_output, row * b.height, row, error, sizeof(error), &invoked);
    require(invoked == 0, "failed slot bind reports a decode invocation");
    return status;
  };
  int claimed = 0;
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(&lane, 1, &claimed), "claim rebind error slot");
  require(claimed == 1, "rebind error slot unavailable");
  rejected_sync_stream = native_lane->stream->value;
  const int sync_error = decode_rebind();
  rejected_sync_stream = nullptr;
  require(sync_error == 1000 + static_cast<int>(cudaErrorInvalidValue) && live_a &&
          native_lane->binding.get() == new_binding && !native_lane->leased.load() &&
          native_lane->slot->binding.get() == old_binding &&
          native_lane->slot->codestream == old_codestream,
          "failed slot synchronization lost ownership, lease or typed error");
  check(cugeo_raster_nvjpeg2k_lane_release_impl(lane), "release failed synchronization claim");
  check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(&lane, 1, &claimed), "claim failed close slot");
  require(claimed == 1, "rebind close slot unavailable");
  auto streams_after_rebind_error = live_codestreams;
  streams_after_rebind_error.erase(old_codestream);
  rejected_codestream = old_codestream;
  const int close_error = decode_rebind();
  rejected_codestream = nullptr;
  require(close_error == NVJPEG2K_STATUS_EXECUTION_FAILED && live_a &&
          native_lane->binding.get() == new_binding && !native_lane->leased.load() &&
          native_lane->slot->binding.get() == old_binding && native_lane->slot->codestream == nullptr &&
          live_codestreams == streams_after_rebind_error,
          "failed slot close lost ownership, lease, candidate cleanup or typed error");
  check(cugeo_raster_nvjpeg2k_lane_release_impl(lane), "release failed close claim");
  check(cudaFree(fault_output), "free rebind fault output");
  decode(lane, b, [&] { bind(a, live_a_again); require(live_b, "pending lane lost source B"); });
  require(!live_a, "retired source A retained after retrying decode");
  std::puts("PASS worker rebind failures preserve ownership and retry GDAL pixels");
  check(cugeo_raster_nvjpeg2k_lane_bind_impl(lane, decoder), "retain source A for decode");
  bool live_bad = false;
  auto *bad = new Snapshot("corrupt_siz_length.j2k", live_bad);
  const int rejected = cugeo_raster_nvjpeg2k_decoder_bind_impl(decoder, bad->source(), &info, error, sizeof(error));
  Snapshot::release(bad);
  require(rejected == NVJPEG2K_STATUS_BAD_JPEG && !live_bad,
          "failed parse did not release only the rejected binding");
  SourceBytes invalid{};
  require(cugeo_raster_nvjpeg2k_decoder_bind_impl(decoder, invalid, &info, error, sizeof(error)) == kInvalid,
          "invalid binding was accepted");
  decode(lane, a);
  require(!live_b, "retired source B retained");
  bind(c, live_c);
  check(cugeo_raster_nvjpeg2k_lane_bind_impl(lane, decoder), "retain tiled C4 for decode");
  retained_slot.reset();
  auto retained_stream = static_cast<Lane *>(lane)->stream;
  std::weak_ptr<State> retained_state = static_cast<Lane *>(lane)->owner;
  {
    Gate gate;
    decode(lane, c, [&] {
      require(!live_a_again, "retired second A retained");
      gate.stream = retained_stream->value;
      check(cudaLaunchHostFunc(gate.stream, Gate::wait, &gate), "gate lane cleanup");
      gate.arm_release();
      check(cugeo_raster_nvjpeg2k_decoder_close_impl(decoder), "close decoder with launched lane");
      decoder = nullptr;
      require(live_c && live_budget && !retained_state.expired(), "launched lane lost source/native owner");
      auto owner = retained_state.lock();
      require(!owner->closed && owner->handle != nullptr, "launched lane lost native codec handle");
    });
  }
  check(cugeo_raster_nvjpeg2k_lane_close_impl(lane), "close last native lane");
  lane = nullptr;
  require(!live_c && !live_budget && retained_state.expired(), "last native cleanup retained source/state");
  check(cudaStreamQuery(retained_stream->value), "retained private stream survives codec cleanup");
  retained_stream.reset();

  auto *source = new Snapshot(a.name, live_a);
  check(cugeo_raster_nvjpeg2k_decoder_open_impl(source->source(), 0, 0, 16, {}, {}, nullptr, nullptr, &decoder,
      &info, error, sizeof(error)), "open stream retirement decoder");
  Snapshot::release(source);
  check(cugeo_raster_nvjpeg2k_lane_open_impl(decoder, &lane, error, sizeof(error)), "open stream retirement lane");
  std::weak_ptr<LaneStream> stream = static_cast<Lane *>(lane)->stream;
  decode(lane, a);
  check(cugeo_raster_nvjpeg2k_lane_close_impl(lane), "close lane before codec handle");
  require(!stream.expired(), "private stream retired before codec handle callbacks");
  // The retained stream count is bounded by peak simultaneous lanes (docs/architecture.md).
  size_t peak_lanes = 1;
  for (size_t count : {3, 1, 2, 3, 1}) {
    std::vector<void *> lanes(count, nullptr);
    peak_lanes = std::max(peak_lanes, count);
    for (auto &owner : lanes)
      check(cugeo_raster_nvjpeg2k_lane_open_impl(decoder, &owner, error, sizeof(error)), "recreate retired lane");
    require(static_cast<Decoder *>(decoder)->state->lane_streams.size() <= peak_lanes,
            "retained streams exceed peak live lanes");
    require(static_cast<Decoder *>(decoder)->state->slots.size() <= peak_lanes,
            "retained slots exceed peak configured lanes");
    for (auto owner : lanes) {
      decode(owner, a);
      check(cugeo_raster_nvjpeg2k_lane_close_impl(owner), "retire recreated lane");
    }
  }
  check(cugeo_raster_nvjpeg2k_decoder_close_impl(decoder), "close final codec handle");
  require(stream.expired() && !live_a, "final cleanup retained source/stream");
  std::puts("PASS retained private streams bounded by peak simultaneous live lanes");
  cudaStream_t scalar_stream = nullptr;
  check(cudaStreamCreateWithFlags(&scalar_stream, cudaStreamNonBlocking), "create borrowed scalar stream");
  source = new Snapshot(a.name, live_a);
  void *prepared = nullptr, *execution = nullptr;
  check(explicit_state_preparation(source->source(), reinterpret_cast<uintptr_t>(scalar_stream), 0, 0, nullptr, nullptr, &prepared, &info, error, sizeof(error)), "prepare scalar execution lifetime");
  Snapshot::release(source);
  const auto expected = a.oracle();
  void *output = nullptr;
  check(cudaMalloc(&output, expected.size()), "allocate scalar lifecycle output");
  void *claim5 = nullptr;
  check(cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim5), "acquire scalar execution");
  require(claim5 != nullptr, "scalar execution claim unavailable");
  check(cugeo_raster_nvjpeg2k_enqueue_impl(claim5, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 0, 0, 0, a.width, a.height,
      output, expected.size(), a.width, a.height, a.components, a.width, NVJPEG2K_UINT8,
      &execution, error, sizeof(error)), "enqueue retained scalar execution");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "close prepared before execution");
  require(live_a, "execution lost source binding after prepared close");
  require(static_cast<Decode *>(execution)->slot->codestream != nullptr,
          "execution lost retained scalar codestream");
  int complete = 0;
  check(cugeo_raster_nvjpeg2k_execution_query_impl(execution, &complete), "query retained scalar execution");
  require(live_a, "query released scalar source binding");
  check(cugeo_raster_nvjpeg2k_execution_wait_impl(execution), "wait retained scalar execution");
  require(live_a, "wait released scalar source binding");
  check(cugeo_raster_nvjpeg2k_execution_query_impl(execution, &complete), "query completed scalar execution");
  require(complete == 1 && live_a, "completed query lost scalar source binding");
  std::vector<unsigned char> actual(expected.size());
  check(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost), "copy scalar lifecycle pixels");
  require(actual == expected, "scalar lifecycle pixels differ from GDAL oracle");
  reject_binding_close = true;
  const int execution_cleanup = cugeo_raster_nvjpeg2k_execution_close_impl(execution);
  reject_binding_close = false;
  require(execution_cleanup == NVJPEG2K_STATUS_EXECUTION_FAILED && live_a,
          "fallible execution cleanup lost its binding or error");
  check(cugeo_raster_nvjpeg2k_execution_close_impl(execution), "retry final scalar execution cleanup");
  require(!live_a, "final execution cleanup retained scalar snapshot");
  std::puts("PASS scalar prepared close, query/wait retention and final execution cleanup retry with exact GDAL pixels");
  check(cudaFree(output), "free scalar lifecycle output");

  source = new Snapshot(a.name, live_a);
  check(explicit_state_preparation(source->source(), reinterpret_cast<uintptr_t>(scalar_stream), 0, 0, nullptr, nullptr, &prepared, &info, error, sizeof(error)), "prepare scalar cleanup retry");
  Snapshot::release(source);
  reject_binding_close = true;
  const int cleanup = cugeo_raster_nvjpeg2k_prepared_close_impl(prepared);
  reject_binding_close = false;
  require(cleanup == NVJPEG2K_STATUS_EXECUTION_FAILED && live_a,
          "fallible scalar cleanup lost its binding or error");
  check(cugeo_raster_nvjpeg2k_prepared_close_impl(prepared), "retry scalar cleanup");
  require(!live_a, "successful scalar cleanup retained snapshot");
  check(cudaStreamQuery(scalar_stream), "scalar cleanup preserves caller stream borrow");
  check(cudaStreamDestroy(scalar_stream), "destroy caller scalar stream");
  require(live_codestreams.empty(), "final cleanup retained parsed codestream resources");
  std::puts("PASS native A/B/A/tiled-C4 GDAL pixels, source retention, invalid rebind, gated close and stream lifetime");
}
}
int main(int argc, char **argv) {
  try {
    if (argc == 2) {
      check(cudaSetDevice(0), "select failure subprocess device");
      bool live = false;
      auto *source = new Snapshot(a.name, live);
      void *decoder = nullptr, *lane = nullptr;
      NativeInfo info{};
      char error[512]{};
      check(cugeo_raster_nvjpeg2k_decoder_open_impl(source->source(), 0, 0, 16, {}, {}, nullptr, nullptr, &decoder,
          &info, error, sizeof(error)), "open failure subprocess decoder");
      Snapshot::release(source);
      if (std::string(argv[1]) == "--fail-binding-close") {
        auto *replacement = new Snapshot(b.name, live);
        reject_binding_close = true;
        cugeo_raster_nvjpeg2k_decoder_bind_impl(decoder, replacement->source(), &info, error, sizeof(error));
      } else if (std::string(argv[1]) == "--fail-lane-params-close") {
        check(cugeo_raster_nvjpeg2k_lane_open_impl(decoder, &lane, error, sizeof(error)), "open parameter failure lane");
        int acquired = 0;
        check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(&lane, 1, &acquired), "claim parameter failure lane");
        require(acquired == 1, "parameter failure lane is busy");
        void *output = nullptr;
        check(cudaMalloc(&output, 32 * 24), "allocate parameter failure output");
        reject_params_format = true; reject_params_destroy = true;
        cugeo_raster_nvjpeg2k_lane_decode_impl(lane, UINT32_MAX, 0, 0, 32, 24,
            output, 32 * 24, 32, error, sizeof(error), nullptr);
      } else if (std::string(argv[1]) == "--fail-scalar-partial-drain") {
        cudaStream_t stream = nullptr;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create failed scalar stream");
        bool live_c = false;
        auto *replacement = new Snapshot(c.name, live_c);
        void *prepared = nullptr, *execution = nullptr, *output = nullptr;
        check(cugeo_raster_nvjpeg2k_prepare_impl(replacement->source(), reinterpret_cast<uintptr_t>(stream), decoder, &prepared, &info, error, sizeof(error)), "prepare partial drain failure");
        Snapshot::release(replacement);
        check(cudaMalloc(&output, 65 * 49 * 4), "allocate partial drain output");
        reject_scalar_event = true; rejected_sync_stream = stream;
        void *claim6 = nullptr;
        check(cugeo_raster_nvjpeg2k_acquire_impl(prepared, &claim6), "acquire scalar execution");
        require(claim6 != nullptr, "scalar execution claim unavailable");
        cugeo_raster_nvjpeg2k_enqueue_impl(claim6, reinterpret_cast<uintptr_t>(static_cast<Prepared *>(prepared)->stream), 1, 0, 0, 65, 49, output, 65 * 49 * 4,
            65, 49, 4, 65 * 4, NVJPEG2K_UINT8, &execution, error, sizeof(error));
      } else if (std::string(argv[1]) == "--fail-rebind-candidate-close") {
        check(cugeo_raster_nvjpeg2k_lane_open_impl(decoder, &lane, error, sizeof(error)), "open rebind failure lane");
        decode(lane, a);
        bool live_replacement = false;
        auto *replacement = new Snapshot(b.name, live_replacement);
        check(cugeo_raster_nvjpeg2k_decoder_bind_impl(decoder, replacement->source(), &info, error, sizeof(error)),
              "replace failure decoder binding");
        Snapshot::release(replacement);
        reject_binding_close = true;
        int acquired = 0;
        check(cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(&lane, 1, &acquired), "claim failing rebind slot");
        require(acquired == 1, "failing rebind slot unavailable");
        check(cugeo_raster_nvjpeg2k_lane_bind_impl(lane, decoder), "retain failing rebind source");
        void *output = nullptr;
        const size_t row = b.width * b.components * sizeof(uint16_t);
        check(cudaMalloc(&output, row * b.height), "allocate rebind candidate output");
        cugeo_raster_nvjpeg2k_lane_decode_impl(lane, UINT32_MAX, 0, 0, b.width,
            b.height, output, row * b.height, row, error, sizeof(error), nullptr);
      } else {
        require(std::string(argv[1]) == "--fail-stream-close", "failure subprocess option");
        check(cugeo_raster_nvjpeg2k_lane_open_impl(decoder, &lane, error, sizeof(error)), "open failure subprocess lane");
        check(cugeo_raster_nvjpeg2k_lane_close_impl(lane), "close failure subprocess lane");
        reject_stream_close = true;
        cugeo_raster_nvjpeg2k_decoder_close_impl(decoder);
      }
      throw std::runtime_error("unsafe cleanup returned instead of aborting");
    }
    require(argc == 1, "binding runtime arguments");
    qualify();
    dynamic_population();
    group_admission();
    slot_lifecycles();
    scalar_native_capacity();
    scalar_owned_chain_close();
    return 0;
  }
  catch (const std::exception &error) { std::fprintf(stderr, "binding runtime: %s\n", error.what()); return 1; }
}
