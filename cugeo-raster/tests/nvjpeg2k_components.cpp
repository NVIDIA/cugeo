// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>
#include <nvjpeg2k.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
struct ComparisonError : std::runtime_error {
  int code;
  ComparisonError(int status, const char *message)
      : std::runtime_error(message), code(status) {}
};
void check(int code, const char *operation) {
  if (code)
    throw std::runtime_error(std::string(operation) + ": " +
                             std::to_string(code));
}
struct Allocations {
  size_t bytes = 0;
  bool pinned = false, reject = false;
  size_t rejections = 0, release_rejections = 0;
  bool reject_release = false;
  bool destroying_state = false;
  size_t state_release_callbacks = 0;
  const char *release_rejection_stage = "none";
  uint64_t active_operation = 0, rejection_operation = 0;
  const Allocations *rejection_owner = nullptr;
  bool rejection_is_allocation = false;
  static int allocate(void *ctx, void **ptr, size_t size, cudaStream_t) {
    auto &a = *static_cast<Allocations *>(ctx);
    *ptr = nullptr;
    if (a.reject) {
      ++a.rejections;
      a.rejection_operation = a.active_operation;
      a.rejection_owner = &a;
      a.rejection_is_allocation = true;
      return cudaErrorMemoryAllocation;
    }
    auto status = a.pinned ? cudaHostAlloc(ptr, size, cudaHostAllocDefault)
                           : cudaMalloc(ptr, size);
    if (status == cudaSuccess)
      a.bytes += size;
    return status;
  }
  static int release(void *ctx, void *ptr, size_t size, cudaStream_t) {
    auto &a = *static_cast<Allocations *>(ctx);
    if (a.destroying_state)
      ++a.state_release_callbacks;
    auto status = a.pinned ? cudaFreeHost(ptr) : cudaFree(ptr);
    if (status == cudaSuccess) {
      if (size > a.bytes) {
        std::fprintf(stderr, "allocator byte accounting underflow\n");
        return cudaErrorInvalidValue;
      }
      a.bytes -= size;
      if (a.reject_release && !a.release_rejections) {
        ++a.release_rejections;
        a.release_rejection_stage = a.destroying_state ? "state-destroy" : "other";
        a.rejection_operation = a.active_operation;
        a.rejection_owner = &a;
        a.rejection_is_allocation = false;
        return cudaErrorMemoryAllocation;
      }
    }
    return status;
  }
};
bool resource_failure(int status, const Allocations &owner, uint64_t operation,
                      size_t before) {
  return (status == NVJPEG2K_STATUS_ALLOCATOR_FAILURE ||
          status == NVJPEG2K_STATUS_EXECUTION_FAILED) &&
         operation != 0 && owner.rejections > before &&
         owner.rejection_owner == &owner &&
         owner.rejection_operation == operation && owner.rejection_is_allocation;
}
int resource_controls() {
  Allocations owner, foreign;
  owner.rejections = 1;
  owner.rejection_owner = &owner;
  owner.rejection_operation = 2;
  owner.rejection_is_allocation = true;
  if (!resource_failure(5, owner, 2, 0) || !resource_failure(6, owner, 2, 0))
    return 1;
  if (resource_failure(6, owner, 2, 1) || resource_failure(6, owner, 3, 0) ||
      resource_failure(0, owner, 2, 0) || resource_failure(8, owner, 2, 0))
    return 1;
  owner.rejection_owner = &foreign;
  if (resource_failure(6, owner, 2, 0))
    return 1;
  owner.rejection_owner = &owner;
  owner.rejection_is_allocation = false;
  if (resource_failure(6, owner, 2, 0))
    return 1;
  owner = Allocations{};
  if (resource_failure(6, owner, 2, 0))
    return 1;
  owner.rejections = 1;
  owner.rejection_owner = &owner;
  owner.rejection_is_allocation = true;
  if (resource_failure(6, owner, 0, 0))
    return 1;
  std::cout << "{\"resource_evidence_controls\":true}\n";
  return 0;
}
struct Owner {
  Allocations device, pinned{0, true, false};
  nvjpeg2kHandle_t handle = nullptr;
  nvjpeg2kStream_t parsed = nullptr;
  nvjpeg2kDecodeState_t state = nullptr;
  nvjpeg2kDecodeParams_t params = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t event = nullptr;
  void *output = nullptr;
  bool closed = false;
  bool release_error = false;
  int cleanup_status = 0;
  size_t cleanup_failures = 0;
  int cleanup_drain_status = -1, state_destroy_status = -1;
  size_t state_destroy_invocations = 0;
  void record(int status, const char *operation) noexcept {
    if (!status)
      return;
    ++cleanup_failures;
    std::fprintf(stderr, "%s: %d\n", operation, status);
    if (!cleanup_status) {
      cleanup_status = status;
    }
  }
  template <typename T, typename Destroy>
  int consume(T &value, Destroy destroy, const char *operation) noexcept {
    if (!value)
      return -1;
    const int status = destroy(std::exchange(value, nullptr));
    record(status, operation);
    return status;
  }
  int close() noexcept {
    if (closed)
      return cleanup_status;
    closed = true;
    if (stream) {
      cleanup_drain_status = cudaStreamSynchronize(stream);
      record(cleanup_drain_status, "cleanup drain");
      if (cleanup_drain_status != cudaSuccess)
        return cleanup_status;
    }
    consume(event, cudaEventDestroy, "event destroy");
    consume(params, nvjpeg2kDecodeParamsDestroy, "params destroy");
    if (state)
      ++state_destroy_invocations;
    device.destroying_state = true;
    device.reject_release = release_error;
    state_destroy_status = consume(state, nvjpeg2kDecodeStateDestroy, "state destroy");
    device.reject_release = false;
    device.destroying_state = false;
    consume(parsed, nvjpeg2kStreamDestroy, "parsed destroy");
    consume(handle, nvjpeg2kDestroy, "handle destroy");
    consume(output, cudaFree, "output free");
    consume(stream, cudaStreamDestroy, "stream destroy");
    if (device.bytes || pinned.bytes)
      record(1, "codec allocation leak");
    return cleanup_status;
  }
  ~Owner() { close(); }
};
std::vector<unsigned char> read(const char *path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("missing input");
  return {std::istreambuf_iterator<char>(input),
          std::istreambuf_iterator<char>()};
}
uint32_t number(const std::string &value) {
  size_t used = 0;
  auto n = std::stoull(value, &used);
  if (used != value.size() || n > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("invalid integer");
  return static_cast<uint32_t>(n);
}
} // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--resource-controls")
    return resource_controls();
  Owner owner;
  int parse = -1, set = -1, decode = -1, query = -1, result = 0;
  int runtime = 0, driver = 0, version[3]{};
  size_t compared = 0;
  size_t comparison_attempted_samples = 0;
  const uint64_t decode_operation = 1;
  size_t rejection_before = 0, rejection_after = 0;
  uint64_t rejection_operation = 0;
  bool rejection_owner_matches = false, rejection_is_allocation = false;
  bool resource_proven = false;
  try {
    if (argc != 9)
      throw std::runtime_error(
          "usage: probe INPUT ORACLE WIDTH HEIGHT COMPONENTS BITS IDS MODE");
    const uint32_t width = number(argv[3]), height = number(argv[4]);
    const uint32_t components = number(argv[5]), bits = number(argv[6]);
    const std::string selection = argv[7], mode = argv[8];
    owner.release_error = mode == "release-error";
    if (!width || !height || !components || (bits != 1 && bits != 8))
      throw std::runtime_error("invalid shape/precision");
    if (mode != "complete" && mode != "corrupt" && mode != "unsupported" &&
        mode != "resource" && mode != "release-error")
      throw std::runtime_error("invalid mode");
    std::vector<uint32_t> ids;
    if (selection != "all") {
      size_t pos = 0;
      while (pos < selection.size()) {
        const auto end = selection.find(',', pos);
        ids.push_back(number(selection.substr(pos, end - pos)));
        pos = end == std::string::npos ? selection.size() : end + 1;
      }
      if (ids.empty())
        throw std::runtime_error("empty component list");
    }
    const size_t bands = ids.empty() ? components : ids.size();
    if (size_t(width) > std::numeric_limits<size_t>::max() / height / bands)
      throw std::runtime_error("extent overflow");
    const size_t bytes = size_t(width) * height * bands;
    const auto expected = read(argv[2]);
    if (expected.size() != bytes)
      throw ComparisonError(3, "empty or wrong oracle extent");
    nvjpeg2kDeviceAllocatorV2_t da{Allocations::allocate, Allocations::release,
                                   &owner.device};
    nvjpeg2kPinnedAllocatorV2_t pa{Allocations::allocate, Allocations::release,
                                   &owner.pinned};
    check(nvjpeg2kCreateV2(NVJPEG2K_BACKEND_DEFAULT, &da, &pa, &owner.handle),
          "create");
    check(nvjpeg2kStreamCreate(&owner.parsed), "stream create");
    check(cudaStreamCreateWithFlags(&owner.stream, cudaStreamNonBlocking),
          "cuda stream create");
    parse = nvjpeg2kStreamParseFile(owner.handle, argv[1], owner.parsed);
    if (mode == "corrupt") {
      if (parse != NVJPEG2K_STATUS_BAD_JPEG)
        throw std::runtime_error("corrupt status differs");
    } else {
      check(parse, "parse");
      nvjpeg2kImageInfo_t info{};
      check(nvjpeg2kStreamGetImageInfo(owner.parsed, &info), "image info");
      if (info.image_width != width || info.image_height != height ||
          info.num_components != components)
        throw std::runtime_error("dimension mismatch");
      for (uint32_t c = 0; c < components; ++c) {
        nvjpeg2kImageComponentInfo_t component{};
        check(nvjpeg2kStreamGetImageComponentInfo(owner.parsed, &component, c),
              "component info");
        if (component.component_width != width ||
            component.component_height != height ||
            component.precision != bits || component.sgn)
          throw std::runtime_error("component shape/precision mismatch");
      }
      check(nvjpeg2kDecodeParamsCreate(&owner.params), "params create");
      set = nvjpeg2kDecodeParamsSetDecodeComponents(owner.params, ids.data(),
                                                    ids.size());
      if (mode == "unsupported") {
        if (set != NVJPEG2K_STATUS_JPEG_NOT_SUPPORTED)
          throw std::runtime_error("unsupported status differs");
      } else {
        check(set, "components set");
        check(nvjpeg2kDecodeParamsSetOutputFormat(owner.params,
                                                  NVJPEG2K_FORMAT_INTERLEAVED),
              "format");
        check(nvjpeg2kDecodeStateCreate(owner.handle, &owner.state),
              "state create");
        check(cudaMalloc(&owner.output, bytes), "output allocate");
        check(cudaMemsetAsync(owner.output, 0xa5, bytes, owner.stream),
              "output initialize");
        size_t pitch = size_t(width) * bands;
        nvjpeg2kImage_t image{&owner.output, &pitch, NVJPEG2K_UINT8,
                              static_cast<uint32_t>(bands)};
        owner.device.reject = mode == "resource";
        rejection_before = owner.device.rejections;
        owner.device.active_operation = decode_operation;
        decode = nvjpeg2kDecodeImage(owner.handle, owner.state, owner.parsed,
                                     owner.params, &image, owner.stream);
        owner.device.active_operation = 0;
        rejection_after = owner.device.rejections;
        rejection_operation = owner.device.rejection_operation;
        rejection_owner_matches = owner.device.rejection_owner == &owner.device;
        rejection_is_allocation = owner.device.rejection_is_allocation;
        resource_proven = resource_failure(decode, owner.device, decode_operation,
                                          rejection_before);
        check(cudaEventCreateWithFlags(&owner.event, cudaEventDisableTiming),
              "event create");
        check(cudaEventRecord(owner.event, owner.stream), "event record");
        query = cudaEventQuery(owner.event);
        if (query != cudaSuccess && query != cudaErrorNotReady)
          check(query, "event query");
        check(cudaEventSynchronize(owner.event), "completion wait");
        if (mode != "resource") {
          check(decode, "decode");
          std::vector<unsigned char> actual(bytes);
          check(cudaMemcpy(actual.data(), owner.output, bytes,
                           cudaMemcpyDeviceToHost),
                "copy");
          comparison_attempted_samples = bytes;
          if (actual != expected)
            throw ComparisonError(2, "pixel mismatch");
          compared = bytes;
        }
      }
    }

    check(cudaRuntimeGetVersion(&runtime), "runtime version");
    check(cudaDriverGetVersion(&driver), "driver version");
    for (int i = 0; i < 3; ++i)
      check(
          nvjpeg2kGetProperty(static_cast<libraryPropertyType>(i), &version[i]),
          "SDK version");
    if (mode == "resource" && !resource_proven)
      result = 1;
  } catch (const ComparisonError &error) {
    std::cerr << error.what() << '\n';
    result = error.code;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    result = 1;
  }
  const int cleanup = owner.close();
  const int repeated_cleanup = owner.close();
  if (cleanup && !result)
    result = 1;
  std::cout << "{\"parse_status\":" << parse << ",\"selection_status\":" << set
            << ",\"decode_status\":" << decode << ",\"query_status\":" << query
            << ",\"compared_samples\":" << compared
            << ",\"comparison_attempted_samples\":" << comparison_attempted_samples
            << ",\"cleanup_verified\":" << (cleanup ? "false" : "true")
            << ",\"cleanup_status\":" << cleanup
            << ",\"cleanup_failures\":" << owner.cleanup_failures
            << ",\"repeated_cleanup_status\":" << repeated_cleanup
            << ",\"cleanup_drain_status\":" << owner.cleanup_drain_status
            << ",\"state_destroy_invocations\":" << owner.state_destroy_invocations
            << ",\"state_destroy_status\":" << owner.state_destroy_status
            << ",\"state_destroy_release_callbacks\":" << owner.device.state_release_callbacks
            << ",\"release_rejection_stage\":\"" << owner.device.release_rejection_stage << '"'
            << ",\"outstanding_device_bytes\":" << owner.device.bytes
            << ",\"outstanding_pinned_bytes\":" << owner.pinned.bytes
            << ",\"cuda_runtime\":" << runtime << ",\"cuda_driver\":" << driver
            << ",\"rejected_device_allocations\":" << owner.device.rejections
            << ",\"decode_operation\":" << decode_operation
            << ",\"allocation_evidence\":{\"before\":" << rejection_before
            << ",\"after\":" << rejection_after
            << ",\"operation\":" << rejection_operation
            << ",\"owner_matches\":" << (rejection_owner_matches ? "true" : "false")
            << ",\"allocation\":" << (rejection_is_allocation ? "true" : "false")
            << "},\"resource_failure_proven\":" << (resource_proven ? "true" : "false")
            << ",\"rejected_device_releases\":"
            << owner.device.release_rejections << ",\"sdk_version\":["
            << version[0] << ',' << version[1] << ',' << version[2] << "]}\n";
  return result;
}
