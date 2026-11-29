// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Decoder and lane entry points of the batch lane API.
// Part of nvjpeg2k.cpp's translation unit; uses its decoder state,
// bindings and helpers.

namespace {
struct Lane {
  std::shared_ptr<State> owner;
  std::shared_ptr<Binding> binding;
  std::shared_ptr<Slot> slot;
  // Reservations span wave waits; submitted tracks work still needing host quiescence.
  bool reserved = false;
  nvjpeg2kDecodeParams_t params = nullptr;
  std::shared_ptr<LaneStream> stream;
  cudaEvent_t complete = nullptr;
  std::atomic<bool> leased{false};
  bool submitted = false;
  bool used = false;
  void *planes[1]{};
  size_t pitches[1]{};
  nvjpeg2kImage_t image{};

  int Close() noexcept {
    if (submitted) {
      const auto status = cudaStreamSynchronize(stream->value);
      if (status != cudaSuccess) return 1000 + static_cast<int>(status);
      submitted = false;
    }
    if (complete != nullptr) {
      const auto status = cudaEventDestroy(complete);
      if (status != cudaSuccess) return 1000 + static_cast<int>(status);
      complete = nullptr;
    }
    if (params != nullptr) {
      const auto status = nvjpeg2kDecodeParamsDestroy(params);
      if (status != NVJPEG2K_STATUS_SUCCESS) return static_cast<int>(status);
      params = nullptr;
    }
    if (reserved) {
      slot->reserved.store(false, std::memory_order_release);
      reserved = false;
      owner->NotifyAvailable();
    }
    slot.reset();
    binding.reset();
    if (owner.use_count() == 1) return owner->Close();
    return 0;
  }
};
}

extern "C" size_t cugeo_raster_nvjpeg2k_file_records_impl(size_t components) {
  constexpr size_t fixed = sizeof(State) + sizeof(Binding) + sizeof(Decoder) +
      sizeof(Lane) + sizeof(LaneStream) + sizeof(Slot) +
      4 * sizeof(std::shared_ptr<Slot>);
  if (components > (std::numeric_limits<size_t>::max() - fixed) /
                       sizeof(nvjpeg2kImageComponentInfo_t)) return 0;
  return fixed + components * sizeof(nvjpeg2kImageComponentInfo_t);
}

extern "C" int cugeo_raster_nvjpeg2k_decoder_open_impl(
    SourceBytes source, uint64_t device_capacity,
    uint64_t pinned_capacity, size_t slot_capacity, Availability available, DeviceBudget budget, void *device_resource, void *pinned_resource,
    void **out, NativeInfo *info, char *error,
    size_t cap) {
  if (out == nullptr || slot_capacity == 0) return kInvalid;
  *out = nullptr;
  auto *decoder = new (std::nothrow) Decoder();
  if (decoder == nullptr) return kInternalAllocation;
  const int status = open_decoder(source, device_capacity,
      pinned_capacity, &decoder->state, &decoder->binding, info, error, cap, budget,
      device_resource, pinned_resource);
  if (status != 0) { delete decoder; return status; }
  decoder->state->slot_capacity = slot_capacity;
  decoder->state->available = available;
  if (available.retain != nullptr) available.retain(available.owner);
  *out = decoder;
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_decoder_retire_impl(void *value) {
  auto *decoder = static_cast<Decoder *>(value);
  if (decoder == nullptr || !context_matches(*decoder->state)) return kInvalid;
  RetirementScope retiring(decoder->state->device, decoder->state->pinned);
  for (const auto &slot : decoder->state->slots) {
    if (slot->reserved.load()) continue;
    const int status = slot->Close();
    if (status != 0) {
      return status;
    }
  }
  decoder->state->NotifyAvailable();
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_decoder_bind_impl(
    void *value, SourceBytes source, NativeInfo *info, char *error, size_t cap) {
  auto *decoder = static_cast<Decoder *>(value);
  if (decoder == nullptr || !context_matches(*decoder->state)) return kInvalid;
  return bind_source(*decoder->state, source, &decoder->binding, info, error, cap);
}

extern "C" int cugeo_raster_nvjpeg2k_decoder_facts_impl(
    void *value, uint64_t *generation, size_t *warmed, size_t *leased, size_t *available) {
  auto *decoder = static_cast<Decoder *>(value);
  if (decoder == nullptr || generation == nullptr || warmed == nullptr || leased == nullptr || available == nullptr ||
      !context_matches(*decoder->state)) return kInvalid;
  *available = decoder->state->AvailableSlots();
  *generation = decoder->binding->generation;
  *warmed = 0;
  *leased = 0;
  for (const auto &slot : decoder->state->slots) {
    *warmed += slot->warmed.load(std::memory_order_acquire);
    *leased += slot->reserved.load(std::memory_order_acquire);
  }
  return 0;
}

static int bind_slot(State &owner, Slot &slot, const std::shared_ptr<Binding> &binding,
                     char *error, size_t cap) {
  if (slot.has_last_stream) {
    const auto status = cudaStreamSynchronize(slot.last_stream);
    if (status != cudaSuccess)
      return cuda_error(error, cap, "synchronize nvJPEG2000 slot before rebind", status);
    slot.has_last_stream = false;
  }
  if (slot.binding == binding && slot.decoder != nullptr && slot.codestream != nullptr) return 0;
  AllocationEvidence rejections(owner);
  auto status = NVJPEG2K_STATUS_SUCCESS;
  if (slot.decoder == nullptr) status = nvjpeg2kDecodeStateCreate(owner.handle, &slot.decoder);
  slot.warmed.store(slot.decoder != nullptr, std::memory_order_release);
  // Parsed streams are not thread safe; each concurrently decoded slot owns one.
  nvjpeg2kStream_t parsed = nullptr;
  if (status == NVJPEG2K_STATUS_SUCCESS) status = nvjpeg2kStreamCreate(&parsed);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kStreamParse(owner.handle, binding->source.data,
        binding->source.size, 0, 0, parsed);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    if (parsed != nullptr && nvjpeg2kStreamDestroy(parsed) != NVJPEG2K_STATUS_SUCCESS) std::abort();
    return prepare_codec_error(rejections, error, cap, "bind nvJPEG2000 slot", status);
  }
  if (slot.codestream != nullptr) {
    status = nvjpeg2kStreamDestroy(std::exchange(slot.codestream, nullptr));
    if (status != NVJPEG2K_STATUS_SUCCESS) {
      if (nvjpeg2kStreamDestroy(parsed) != NVJPEG2K_STATUS_SUCCESS) std::abort();
      return codec_error(error, cap, "close nvJPEG2000 slot codestream before rebind", status);
    }
  }
  slot.codestream = parsed;
  slot.binding = binding;
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_lane_bind_impl(
    void *value, void *decoder_value) {
  auto *lane = static_cast<Lane *>(value);
  auto *decoder = static_cast<Decoder *>(decoder_value);
  if (lane == nullptr || decoder == nullptr || lane->owner != decoder->state ||
      !context_matches(*lane->owner)) return kInvalid;
  bool expected = false;
  if (!lane->leased.compare_exchange_strong(expected, true)) return kBusy;
  lane->binding = decoder->binding;
  lane->leased.store(false);
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_decoder_set_padding_impl(
    void *value, uint64_t device, uint64_t pinned) {
  auto *decoder = static_cast<Decoder *>(value);
  if (decoder == nullptr || !context_matches(*decoder->state)) return kInvalid;
  AllocationEvidence rejections(*decoder->state);
  auto status = nvjpeg2kSetDeviceMemoryPadding(device, decoder->state->handle);
  if (status == NVJPEG2K_STATUS_SUCCESS)
    status = nvjpeg2kSetPinnedMemoryPadding(pinned, decoder->state->handle);
  return prepare_codec_error(rejections, nullptr, 0,
      "set nvJPEG2000 memory padding", status);
}

extern "C" int cugeo_raster_nvjpeg2k_lane_open_impl(
    void *value, void **out, char *error, size_t cap) {
  auto *decoder = static_cast<Decoder *>(value);
  if (out == nullptr || decoder == nullptr || !context_matches(*decoder->state))
    return kInvalid;
  *out = nullptr;
  auto *lane = new (std::nothrow) Lane();
  if (lane == nullptr) return kInternalAllocation;
  lane->owner = decoder->state;
  int result = 0;
  if (result == 0) {
    try {
      for (const auto &stream : decoder->state->lane_streams)
        if (stream.use_count() == 1) { lane->stream = stream; break; }
      if (!lane->stream) {
        lane->stream = std::make_shared<LaneStream>();
        decoder->state->lane_streams.push_back(lane->stream);
      }
    } catch (const std::bad_alloc &) { result = kInternalAllocation; }
    auto cuda_status = cudaSuccess;
    if (result == 0 && lane->stream->value == nullptr)
      cuda_status = cudaStreamCreateWithFlags(&lane->stream->value, cudaStreamNonBlocking);
    if (result == 0 && cuda_status == cudaSuccess)
      cuda_status = cudaEventCreateWithFlags(&lane->complete, cudaEventDisableTiming);
    if (cuda_status != cudaSuccess)
      result = cuda_error(error, cap, "open nvJPEG2000 lane stream/event", cuda_status);
  }
  lane->binding = decoder->binding;
  if (result != 0) {
    if (lane->Close() != 0) std::abort();
    delete lane;
    return result;
  }
  *out = lane;
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_lane_stream_impl(void *value, uintptr_t *stream) {
  auto *lane = static_cast<Lane *>(value);
  if (stream == nullptr || lane == nullptr || !context_matches(*lane->owner)) return kInvalid;
  *stream = reinterpret_cast<uintptr_t>(lane->stream->value);
  return 0;
}

// Caller-serialized with owner-wide construction/rebinding. Busy is success
// with acquired=0; no slot binding or codec work precedes the complete claim.
extern "C" int cugeo_raster_nvjpeg2k_lanes_try_acquire_impl(
    void *const *values, size_t count, int *acquired) {
  if (acquired == nullptr) return kInvalid;
  *acquired = 0;
  if (values == nullptr || count == 0) return kInvalid;
  for (size_t i = 0; i < count; ++i) {
    auto *lane = static_cast<Lane *>(values[i]);
    if (lane == nullptr || !context_matches(*lane->owner) ||
        lane->owner != static_cast<Lane *>(values[0])->owner) return kInvalid;
    for (size_t j = 0; j < i; ++j)
      if (values[i] == values[j]) return kInvalid;
    if (lane->reserved || lane->leased.load()) return 0;
  }
  std::vector<std::shared_ptr<Slot>> claimed;
  const int status = static_cast<Lane *>(values[0])->owner->TryAcquireSlots(count, claimed);
  if (status != 0 || claimed.empty()) return status;
  for (size_t i = 0; i < count; ++i) {
    auto *lane = static_cast<Lane *>(values[i]);
    lane->slot = std::move(claimed[i]);
    lane->reserved = true;
  }
  *acquired = 1;
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_lane_decode_impl(
    void *value, uint32_t tile_id, size_t x, size_t y, size_t width,
    size_t height, void *destination, size_t extent, size_t row_stride,
    char *error, size_t cap, int *invoked) {
  if (invoked != nullptr) *invoked = 0;
  auto *lane = static_cast<Lane *>(value);
  if (lane == nullptr || !context_matches(*lane->owner)) return kInvalid;
  const auto &decoder = *lane->owner;
  const auto &binding = *lane->binding;
  const size_t pixel_bytes = binding.image.num_components *
      (binding.pixel_type == NVJPEG2K_UINT8 ? 1 : 2);
  if (destination == nullptr || width == 0 || height == 0 ||
      width > std::numeric_limits<size_t>::max() / pixel_bytes ||
      row_stride < width * pixel_bytes ||
      height - 1 > (std::numeric_limits<size_t>::max() - width * pixel_bytes) / row_stride ||
      (height - 1) * row_stride + width * pixel_bytes > extent)
    return kInvalid;
  bool expected = false;
  if (!lane->leased.compare_exchange_strong(expected, true)) return kBusy;
  if (!lane->reserved) { lane->leased.store(false); return kBusy; }
  const int bound = bind_slot(*lane->owner, *lane->slot, lane->binding, error, cap);
  if (bound != 0) { lane->leased.store(false); return bound; }
  AllocationEvidence setup_rejections(decoder);
  auto status = NVJPEG2K_STATUS_SUCCESS;
  if (lane->params == nullptr) {
    status = nvjpeg2kDecodeParamsCreate(&lane->params);
    if (status == NVJPEG2K_STATUS_SUCCESS)
      status = nvjpeg2kDecodeParamsSetOutputFormat(lane->params, NVJPEG2K_FORMAT_INTERLEAVED);
  }
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    lane->leased.store(false);
    if (lane->params != nullptr) {
      if (nvjpeg2kDecodeParamsDestroy(lane->params) != NVJPEG2K_STATUS_SUCCESS) std::abort();
      lane->params = nullptr;
    }
    return prepare_codec_error(setup_rejections, error, cap,
        "open nvJPEG2000 lane parameters", status);
  }
  status = nvjpeg2kDecodeParamsSetDecodeArea(lane->params,
      static_cast<uint32_t>(x), static_cast<uint32_t>(x + width),
      static_cast<uint32_t>(y), static_cast<uint32_t>(y + height));
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    lane->leased.store(false);
    return prepare_codec_error(setup_rejections, error, cap,
        "set nvJPEG2000 lane area", status);
  }
  lane->planes[0] = destination;
  lane->pitches[0] = row_stride;
  lane->image = nvjpeg2kImage_t{lane->planes, lane->pitches,
      binding.pixel_type, binding.image.num_components};
  lane->submitted = true;
  lane->slot->last_stream = lane->stream->value;
  lane->slot->has_last_stream = true;
  AllocationEvidence decode_rejections(decoder);
  if (invoked != nullptr) *invoked = 1;
  if (tile_id == UINT32_MAX)
    status = nvjpeg2kDecodeImage(decoder.handle, lane->slot->decoder, lane->slot->codestream,
        lane->params, &lane->image, lane->stream->value);
  else
    status = nvjpeg2kDecodeTile(decoder.handle, lane->slot->decoder, lane->slot->codestream,
        lane->params, tile_id, binding.resolution_levels, &lane->image, lane->stream->value);
  if (status != NVJPEG2K_STATUS_SUCCESS) {
    const int result = prepare_codec_error(decode_rejections, error, cap,
        "decode nvJPEG2000 lane", status);
    if (cudaStreamSynchronize(lane->stream->value) != cudaSuccess) std::abort();
    lane->submitted = false;
    lane->slot->has_last_stream = false;
    lane->leased.store(false);
    return result;
  }
  const auto cuda_status = cudaEventRecord(lane->complete, lane->stream->value);
  if (cuda_status != cudaSuccess) {
    if (cudaStreamSynchronize(lane->stream->value) != cudaSuccess) std::abort();
    lane->submitted = false;
    lane->leased.store(false);
    return cuda_error(error, cap, "record nvJPEG2000 lane", cuda_status);
  }
  lane->used = true;
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_lane_join_stream_impl(void *value, uintptr_t stream) {
  auto *lane = static_cast<Lane *>(value);
  if (lane == nullptr || !context_matches(*lane->owner))
    return kInvalid;
  if (!lane->used) return 0;
  return static_cast<int>(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream),
      lane->complete, 0));
}

extern "C" int cugeo_raster_nvjpeg2k_lane_follow_impl(void *value, void *previous) {
  auto *lane = static_cast<Lane *>(value);
  auto *before = static_cast<Lane *>(previous);
  if (lane == nullptr || before == nullptr) return kInvalid;
  return cugeo_raster_nvjpeg2k_lane_join_stream_impl(before,
      reinterpret_cast<uintptr_t>(lane->stream->value));
}

extern "C" int cugeo_raster_nvjpeg2k_lane_wait_impl(void *value) {
  auto *lane = static_cast<Lane *>(value);
  if (lane == nullptr || !context_matches(*lane->owner)) return kInvalid;
  if (lane->submitted) {
    // Decode-state reuse requires a host-observed stream synchronization.
    const auto status = cudaStreamSynchronize(lane->stream->value);
    if (status != cudaSuccess) return 1000 + static_cast<int>(status);
    lane->submitted = false;
  }
  lane->leased.store(false);
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_lane_retire_impl(void *value) {
  auto *lane = static_cast<Lane *>(value);
  if (lane == nullptr || !context_matches(*lane->owner) || !lane->reserved ||
      lane->submitted || lane->leased.load()) return kInvalid;
  RetirementScope retiring(lane->owner->device, lane->owner->pinned);
  return lane->slot->Close();
}

extern "C" int cugeo_raster_nvjpeg2k_lane_release_impl(void *value) {
  auto *lane = static_cast<Lane *>(value);
  if (lane == nullptr || !context_matches(*lane->owner) || lane->submitted || lane->leased.load()) return kInvalid;
  if (lane->reserved) {
    lane->reserved = false;
    lane->slot->reserved.store(false, std::memory_order_release);
    lane->slot.reset();
    lane->owner->NotifyAvailable();
  }
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_decoder_memory_impl(void *value, NativeMemory *memory) {
  auto *decoder = static_cast<Decoder *>(value);
  if (decoder == nullptr || memory == nullptr || !context_matches(*decoder->state))
    return kInvalid;
  memory_snapshot(*decoder->state, memory);
  return 0;
}

extern "C" int cugeo_raster_nvjpeg2k_lane_close_impl(void *value) {
  auto *lane = static_cast<Lane *>(value);
  if (lane == nullptr || !context_matches(*lane->owner)) return kInvalid;
  const int status = lane->Close();
  if (status == 0) delete lane;
  return status;
}

extern "C" int cugeo_raster_nvjpeg2k_decoder_close_impl(void *value) {
  auto *decoder = static_cast<Decoder *>(value);
  if (decoder == nullptr || !context_matches(*decoder->state)) return kInvalid;
  int status = decoder->binding.use_count() == 1 ? decoder->binding->Close() : 0;
  if (status == 0 && decoder->state.use_count() == 1) status = decoder->state->Close();
  if (status == 0) delete decoder;
  return status;
}
