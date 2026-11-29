// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <nvimgcodec.h>
#include <nvimgcodec_version.h>
#include <cuda.h>
#include <cuda_runtime.h>

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "io_common.hpp"

struct CugeoRasterNvImageCodecInfo {
  uint32_t library_version;
  uint32_t cudart_version;
  uint32_t width;
  uint32_t height;
  uint32_t planes;
  uint32_t channels;
  uint32_t sample_type;
  uint32_t sample_format;
  uint32_t precision;
  char codec[64];
};

struct CugeoRasterNvImageCodecDecode {
  nvimgcodecInstance_t instance = nullptr;
  nvimgcodecCodeStream_t code_stream = nullptr;
  nvimgcodecCodeStream_t sub_code_stream = nullptr;
  nvimgcodecDecoder_t decoder = nullptr;
  nvimgcodecImage_t image = nullptr;
  nvimgcodecFuture_t future = nullptr;
  cudaEvent_t event = nullptr;
  CUcontext context = nullptr;
  cudaStream_t stream = nullptr;
  bool submitted = false;
  bool host_completion_observed = false;
  bool event_recorded = false;
  bool completion_observed = false;
  bool processing_status_observed = false;
  uint32_t final_processing_status = NVIMGCODEC_PROCESSING_STATUS_UNKNOWN;
};

struct CugeoRasterNvImageCodecBatchRequest {
  size_t source_x;
  size_t source_y;
  size_t source_width;
  size_t source_height;
  void *destination;
  size_t destination_extent;
  size_t width;
  size_t height;
  size_t bands;
  size_t row_stride;
  size_t pixel_stride;
  size_t band_stride;
  uint32_t dtype;
};

struct CugeoRasterNvImageCodecModuleIdentity {
  uint32_t runtime_version;
  uint32_t extension_version;
  uint32_t extension_api_version;
  char canonical_path[4096];
  uint8_t sha256[32];
};

struct CugeoRasterNvImageCodecState {
  nvimgcodecInstance_t instance = nullptr;
  nvimgcodecExtension_t nvtiff_extension = nullptr;
  void *nvtiff_module = nullptr;
  nvimgcodecCodeStream_t code_stream = nullptr;
  nvimgcodecDecoder_t decoder = nullptr;
  CUcontext context = nullptr;
  CUdevice device = 0;
  cudaStream_t stream = nullptr;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t channels = 0;
  CugeoRasterNvImageCodecModuleIdentity module_identity{};
  std::atomic<bool> leased{false};

  ~CugeoRasterNvImageCodecState();
};

struct CugeoRasterNvImageCodecPrepared {
  std::shared_ptr<CugeoRasterNvImageCodecState> state;
};

struct CugeoRasterNvImageCodecBatchDecode {
  std::shared_ptr<CugeoRasterNvImageCodecState> state;
  std::vector<nvimgcodecCodeStream_t> code_streams;
  std::vector<nvimgcodecImage_t> images;
  std::vector<uint32_t> processing_statuses;
  nvimgcodecFuture_t future = nullptr;
  cudaEvent_t event = nullptr;
  bool submitted = false;
  bool host_completion_observed = false;
  bool completion_observed = false;
  bool processing_statuses_observed = false;
  bool prepared_lease = false;
};

namespace {

using cugeo::raster::io_internal::set_detail_error;
using cugeo::raster::io_internal::set_library_error;

constexpr char kLibrary[] = "nvImageCodec";
constexpr char kNvTiffModuleName[] = "libnvtiff_ext.so.0.9.0";
constexpr char kNvTiffExtensionId[] = "nvtiff_extension";
constexpr uint32_t kExpectedNvImageCodecVersion = NVIMGCODEC_VER;
constexpr int kCudaStatusBase = 1000;
constexpr int kNvImageCodecStatusBase = 2000;

#if defined(__GNUC__)
#define CUGEO_RASTER_INTERNAL __attribute__((visibility("hidden")))
#else
#define CUGEO_RASTER_INTERNAL
#endif

static_assert(sizeof(size_t) == 8,
              "cugeo-raster nvImageCodec batching supports 64-bit targets");
static_assert(sizeof(CugeoRasterNvImageCodecBatchRequest) == 104,
              "Rust/C++ nvImageCodec batch request layout changed");
static_assert(sizeof(CugeoRasterNvImageCodecModuleIdentity) == 4140,
              "Rust/C++ nvImageCodec module identity layout changed");

}  // namespace

#include "nvimgcodec/sha256.hpp"
#include "nvimgcodec/module_loader.hpp"

namespace {

bool checked_product(size_t left, size_t right, size_t *result) noexcept {
  if (result == nullptr ||
      (left != 0 && right > std::numeric_limits<size_t>::max() / left))
    return false;
  *result = left * right;
  return true;
}

bool addressed_extent(const CugeoRasterNvImageCodecBatchRequest &request,
                       size_t sample_bytes, size_t *required) noexcept {
  if (request.width == 0 || request.height == 0 || request.bands == 0)
    return false;
  size_t row_end = 0;
  size_t pixel_end = 0;
  size_t band_end = 0;
  if (!checked_product(request.height - 1, request.row_stride, &row_end) ||
      !checked_product(request.width - 1, request.pixel_stride, &pixel_end) ||
      !checked_product(request.bands - 1, request.band_stride, &band_end) ||
      row_end > std::numeric_limits<size_t>::max() - pixel_end ||
      row_end + pixel_end > std::numeric_limits<size_t>::max() - band_end ||
      row_end + pixel_end + band_end >
          std::numeric_limits<size_t>::max() - sample_bytes) {
    return false;
  }
  *required = row_end + pixel_end + band_end + sample_bytes;
  return true;
}

bool current_context_is(CUcontext expected) noexcept {
  CUcontext current = nullptr;
  return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == expected;
}

int cuda_message(char *error, size_t error_capacity, const char *operation,
                 cudaError_t status) noexcept {
  if (error != nullptr && error_capacity != 0)
    std::snprintf(error, error_capacity, "%s failed with CUDA status %d: %s",
                  operation, static_cast<int>(status),
                  cudaGetErrorString(status));
  return kCudaStatusBase + static_cast<int>(status);
}

void release_prepared_lease(CugeoRasterNvImageCodecBatchDecode *decode) noexcept {
  if (decode != nullptr && decode->prepared_lease && decode->state != nullptr) {
    decode->state->leased.store(false, std::memory_order_release);
    decode->prepared_lease = false;
  }
}

void discard_batch(CugeoRasterNvImageCodecBatchDecode *decode) noexcept {
  if (decode == nullptr) return;
  if (decode->event != nullptr &&
      cudaEventDestroy(decode->event) != cudaSuccess)
    std::abort();
  if (decode->future != nullptr &&
      nvimgcodecFutureDestroy(decode->future) != NVIMGCODEC_STATUS_SUCCESS)
    std::abort();
  for (nvimgcodecImage_t image : decode->images) {
    if (image != nullptr &&
        nvimgcodecImageDestroy(image) != NVIMGCODEC_STATUS_SUCCESS)
      std::abort();
  }
  for (nvimgcodecCodeStream_t code_stream : decode->code_streams) {
    if (code_stream != nullptr &&
        nvimgcodecCodeStreamDestroy(code_stream) !=
            NVIMGCODEC_STATUS_SUCCESS)
      std::abort();
  }
  release_prepared_lease(decode);
  delete decode;
}

nvimgcodecStatus_t observe_batch_processing_statuses(
    CugeoRasterNvImageCodecBatchDecode *decode) noexcept {
  if (decode == nullptr || decode->future == nullptr)
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  if (decode->processing_statuses_observed)
    return NVIMGCODEC_STATUS_SUCCESS;
  nvimgcodecStatus_t status = NVIMGCODEC_STATUS_SUCCESS;
  if (!decode->host_completion_observed) {
    status = nvimgcodecFutureWaitForAll(decode->future);
    if (status != NVIMGCODEC_STATUS_SUCCESS) return status;
    decode->host_completion_observed = true;
  }
  size_t count = decode->processing_statuses.size();
  status = nvimgcodecFutureGetProcessingStatus(
      decode->future, decode->processing_statuses.data(), &count);
  if (status != NVIMGCODEC_STATUS_SUCCESS) return status;
  if (count != decode->processing_statuses.size())
    return NVIMGCODEC_STATUS_INTERNAL_ERROR;
  decode->processing_statuses_observed = true;
  return NVIMGCODEC_STATUS_SUCCESS;
}

int close_batch(CugeoRasterNvImageCodecBatchDecode *decode) noexcept {
  if (decode == nullptr) return cudaErrorInvalidValue;
  if (!current_context_is(decode->state->context))
    return cudaErrorInvalidResourceHandle;
  if (decode->submitted && !decode->host_completion_observed)
    return kNvImageCodecStatusBase +
           static_cast<int>(NVIMGCODEC_STATUS_EXECUTION_FAILED);
  if (decode->submitted && !decode->completion_observed) {
    const cudaError_t status = cudaEventSynchronize(decode->event);
    if (status != cudaSuccess) return static_cast<int>(status);
    decode->completion_observed = true;
  }
  if (decode->submitted) {
    const nvimgcodecStatus_t status =
        observe_batch_processing_statuses(decode);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
      return kNvImageCodecStatusBase + static_cast<int>(status);
  }
  if (decode->event != nullptr) {
    const cudaError_t status = cudaEventDestroy(decode->event);
    if (status != cudaSuccess) return static_cast<int>(status);
    decode->event = nullptr;
  }
  discard_batch(decode);
  return cudaSuccess;
}

void configure_gpu_only(nvimgcodecBackend_t *backend,
                        nvimgcodecExecutionParams_t *execution,
                        CUdevice device) noexcept {
  *backend = {NVIMGCODEC_STRUCTURE_TYPE_BACKEND,
              sizeof(nvimgcodecBackend_t), nullptr};
  backend->kind = NVIMGCODEC_BACKEND_KIND_GPU_ONLY;
  backend->params = {NVIMGCODEC_STRUCTURE_TYPE_BACKEND_PARAMS,
                     sizeof(nvimgcodecBackendParams_t), nullptr, 1.0f,
                     NVIMGCODEC_LOAD_HINT_POLICY_FIXED};
  *execution = {NVIMGCODEC_STRUCTURE_TYPE_EXECUTION_PARAMS,
                sizeof(nvimgcodecExecutionParams_t), nullptr};
  execution->device_id = device;
  // On the qualified 0.9.0 runtime, a one-sample future stalls in its
  // shared-stream post-sync barrier with two executor threads and one CUDA
  // stream. Keep both resources explicitly bounded at one; the batch path
  // remains internal and is qualified separately by its runtime test.
  execution->max_num_cpu_threads = 1;
  execution->pre_init = 0;
  execution->skip_pre_sync = 0;
  execution->num_backends = 1;
  execution->backends = backend;
}

int close_decode(CugeoRasterNvImageCodecDecode *decode) noexcept {
  if (decode == nullptr) return cudaErrorInvalidValue;
  if (decode->context != nullptr && !current_context_is(decode->context))
    return cudaErrorInvalidResourceHandle;
  if (decode->submitted && !decode->host_completion_observed) {
    if (decode->future == nullptr)
      return kNvImageCodecStatusBase +
             static_cast<int>(NVIMGCODEC_STATUS_EXECUTION_FAILED);
    const nvimgcodecStatus_t status =
        nvimgcodecFutureWaitForAll(decode->future);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
      return kNvImageCodecStatusBase + static_cast<int>(status);
    decode->host_completion_observed = true;
  }
  if (decode->event_recorded && !decode->completion_observed) {
    const cudaError_t status = cudaEventSynchronize(decode->event);
    if (status != cudaSuccess) return static_cast<int>(status);
    decode->completion_observed = true;
  }
  if (decode->event != nullptr) {
    const cudaError_t status = cudaEventDestroy(decode->event);
    if (status != cudaSuccess) return static_cast<int>(status);
    decode->event = nullptr;
  }
  if (decode->future != nullptr) {
    const nvimgcodecStatus_t status = nvimgcodecFutureDestroy(decode->future);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
      return kNvImageCodecStatusBase + static_cast<int>(status);
    decode->future = nullptr;
  }
  if (decode->image != nullptr) {
    const nvimgcodecStatus_t status = nvimgcodecImageDestroy(decode->image);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
      return kNvImageCodecStatusBase + static_cast<int>(status);
    decode->image = nullptr;
  }
  if (decode->decoder != nullptr) {
    const nvimgcodecStatus_t status = nvimgcodecDecoderDestroy(decode->decoder);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
      return kNvImageCodecStatusBase + static_cast<int>(status);
    decode->decoder = nullptr;
  }
  if (decode->sub_code_stream != nullptr) {
    const nvimgcodecStatus_t status =
        nvimgcodecCodeStreamDestroy(decode->sub_code_stream);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
      return kNvImageCodecStatusBase + static_cast<int>(status);
    decode->sub_code_stream = nullptr;
  }
  if (decode->code_stream != nullptr) {
    const nvimgcodecStatus_t status =
        nvimgcodecCodeStreamDestroy(decode->code_stream);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
      return kNvImageCodecStatusBase + static_cast<int>(status);
    decode->code_stream = nullptr;
  }
  if (decode->instance != nullptr) {
    const nvimgcodecStatus_t status = nvimgcodecInstanceDestroy(decode->instance);
    if (status != NVIMGCODEC_STATUS_SUCCESS)
      return kNvImageCodecStatusBase + static_cast<int>(status);
    decode->instance = nullptr;
  }
  delete decode;
  return cudaSuccess;
}

void destroy(CugeoRasterNvImageCodecDecode *decode) {
  if (decode != nullptr && close_decode(decode) != cudaSuccess) std::abort();
}

size_t sample_size(uint32_t dtype) {
  if (dtype == 1) return 1;
  if (dtype == 2) return 2;
  if (dtype == 3) return 4;
  return 0;
}

nvimgcodecSampleDataType_t sample_type(uint32_t dtype) {
  if (dtype == 1) return NVIMGCODEC_SAMPLE_DATA_TYPE_UINT8;
  if (dtype == 2) return NVIMGCODEC_SAMPLE_DATA_TYPE_UINT16;
  if (dtype == 3) return NVIMGCODEC_SAMPLE_DATA_TYPE_FLOAT32;
  return NVIMGCODEC_SAMPLE_DATA_TYPE_UNKNOWN;
}

nvimgcodecInstanceCreateInfo_t public_instance_create_info(
    const char *extension_path) noexcept {
  nvimgcodecInstanceCreateInfo_t info{
      NVIMGCODEC_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      sizeof(nvimgcodecInstanceCreateInfo_t), nullptr};
  info.load_builtin_modules = 1;
  info.load_extension_modules = 1;
  // Preserve the public v1 contract: nullptr asks nvImageCodec to use its
  // normal extension discovery, while a non-null path scopes discovery.
  info.extension_modules_path = extension_path;
  info.create_debug_messenger = 1;
  info.message_severity = NVIMGCODEC_DEBUG_MESSAGE_SEVERITY_DEFAULT;
  info.message_category = NVIMGCODEC_DEBUG_MESSAGE_CATEGORY_ALL;
  return info;
}

}  // namespace

CugeoRasterNvImageCodecState::~CugeoRasterNvImageCodecState() {
  if (context != nullptr && !current_context_is(context)) std::abort();
  if (stream != nullptr && cudaStreamSynchronize(stream) != cudaSuccess)
    std::abort();
  if (leased.load(std::memory_order_acquire)) std::abort();
  if (decoder != nullptr &&
      nvimgcodecDecoderDestroy(decoder) != NVIMGCODEC_STATUS_SUCCESS)
    std::abort();
  if (code_stream != nullptr &&
      nvimgcodecCodeStreamDestroy(code_stream) != NVIMGCODEC_STATUS_SUCCESS)
    std::abort();
  destroy_explicit_nvtiff_instance(instance, nvtiff_extension, nvtiff_module);
}

#include "nvimgcodec/scalar_decode.hpp"

extern "C" CUGEO_RASTER_INTERNAL int cugeo_raster_nvimagecodec_prepare_impl(
    const char *path, const char *extension_path, uintptr_t stream_value,
    size_t native_width, size_t native_height, size_t native_bands,
    void **output, CugeoRasterNvImageCodecModuleIdentity *module_identity,
    char *error, size_t error_capacity) {
  if (error != nullptr && error_capacity != 0) error[0] = '\0';
  if (output == nullptr || module_identity == nullptr)
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  *output = nullptr;
  *module_identity = {};
  if (path == nullptr || extension_path == nullptr ||
      native_width == 0 || native_height == 0 || native_bands != 3 ||
      native_width > std::numeric_limits<uint32_t>::max() ||
      native_height > std::numeric_limits<uint32_t>::max()) {
    set_library_error(error, error_capacity, kLibrary,
                      "validate nvImageCodec preparation", 2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }

  CUcontext context = nullptr;
  CUdevice device = 0;
  if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || context == nullptr ||
      cuCtxGetDevice(&device) != CUDA_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "capture nvImageCodec CUDA identity", 2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_value);
  unsigned int stream_flags = 0;
  const cudaError_t stream_status = cudaStreamGetFlags(stream, &stream_flags);
  if (stream_status != cudaSuccess)
    return cuda_message(error, error_capacity, "validate caller CUDA stream",
                        stream_status);
  (void)stream_flags;

  std::shared_ptr<CugeoRasterNvImageCodecState> state;
  try {
    state = std::make_shared<CugeoRasterNvImageCodecState>();
  } catch (const std::bad_alloc &) {
    set_library_error(error, error_capacity, kLibrary,
                      "allocate nvImageCodec prepared state", 5);
    return NVIMGCODEC_STATUS_ALLOCATOR_FAILURE;
  }
  state->context = context;
  state->device = device;
  state->stream = stream;
  nvimgcodecStatus_t status = create_explicit_nvtiff_instance(
      extension_path, &state->instance, &state->nvtiff_extension,
      &state->nvtiff_module, &state->module_identity, error, error_capacity);
  if (status != NVIMGCODEC_STATUS_SUCCESS) return status;
  status = nvimgcodecCodeStreamCreateFromFile(state->instance,
                                               &state->code_stream, path,
                                               nullptr);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecCodeStreamCreateFromFile", status);
    return status;
  }
  nvimgcodecImageInfo_t image_info{NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO,
                                    sizeof(nvimgcodecImageInfo_t), nullptr};
  status = nvimgcodecCodeStreamGetImageInfo(state->code_stream, &image_info);
  if (status != NVIMGCODEC_STATUS_SUCCESS || image_info.num_planes == 0) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecCodeStreamGetImageInfo", status);
    return status == NVIMGCODEC_STATUS_SUCCESS
               ? NVIMGCODEC_STATUS_BAD_CODESTREAM
               : status;
  }
  uint32_t channels = 0;
  bool type_matches = true;
  for (uint32_t plane = 0; plane < image_info.num_planes; ++plane) {
    channels += image_info.plane_info[plane].num_channels;
    type_matches = type_matches &&
                   image_info.plane_info[plane].sample_type ==
                       NVIMGCODEC_SAMPLE_DATA_TYPE_UINT16 &&
                   (image_info.plane_info[plane].precision == 0 ||
                    image_info.plane_info[plane].precision == 16);
  }
  const bool metadata_matches =
      std::strcmp(image_info.codec_name, "tiff") == 0 && channels == 3 &&
      type_matches && image_info.plane_info[0].width == native_width &&
      image_info.plane_info[0].height == native_height;
  if (!metadata_matches) {
    if (error != nullptr && error_capacity != 0)
      std::snprintf(error, error_capacity,
                    "native TIFF base metadata disagrees with nvImageCodec "
                    "validation metadata");
    return NVIMGCODEC_STATUS_BAD_CODESTREAM;
  }
  state->width = static_cast<uint32_t>(native_width);
  state->height = static_cast<uint32_t>(native_height);
  state->channels = channels;

  nvimgcodecBackend_t backend{};
  nvimgcodecExecutionParams_t execution{};
  configure_gpu_only(&backend, &execution, device);
  status = nvimgcodecDecoderCreate(state->instance, &state->decoder, &execution,
                                   ":num_cuda_streams=1");
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecDecoderCreate", status);
    return status;
  }
  auto *prepared = new (std::nothrow)
      CugeoRasterNvImageCodecPrepared{std::move(state)};
  if (prepared == nullptr) {
    set_library_error(error, error_capacity, kLibrary,
                      "allocate nvImageCodec prepared handle", 5);
    return NVIMGCODEC_STATUS_ALLOCATOR_FAILURE;
  }
  *module_identity = prepared->state->module_identity;
  *output = prepared;
  return NVIMGCODEC_STATUS_SUCCESS;
}

extern "C" CUGEO_RASTER_INTERNAL int
cugeo_raster_nvimagecodec_prepared_decode_batch_impl(
    void *opaque, const CugeoRasterNvImageCodecBatchRequest *requests,
    uint32_t request_count, void **output, uint32_t *support_statuses,
    int *support_statuses_observed, char *error, size_t error_capacity) {
  if (error != nullptr && error_capacity != 0) error[0] = '\0';
  if (output == nullptr || support_statuses_observed == nullptr)
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  *output = nullptr;
  *support_statuses_observed = 0;
  if (opaque == nullptr || requests == nullptr || request_count == 0 ||
      request_count > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
      support_statuses == nullptr) {
    set_library_error(error, error_capacity, kLibrary,
                      "validate nvImageCodec batch arguments", 2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  auto *prepared = static_cast<CugeoRasterNvImageCodecPrepared *>(opaque);
  const std::shared_ptr<CugeoRasterNvImageCodecState> &state = prepared->state;
  if (state == nullptr || !current_context_is(state->context)) {
    set_library_error(error, error_capacity, kLibrary,
                      "match nvImageCodec CUDA context", 2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }

  for (uint32_t index = 0; index < request_count; ++index) {
    const CugeoRasterNvImageCodecBatchRequest &request = requests[index];
    size_t minimum_row = 0;
    size_t required = 0;
    const bool valid =
        request.destination != nullptr && request.source_width != 0 &&
        request.source_height != 0 && request.width == request.source_width &&
        request.height == request.source_height && request.bands == 3 &&
        request.dtype == 2 && request.pixel_stride == 6 &&
        request.band_stride == 2 &&
        checked_product(request.width, request.pixel_stride, &minimum_row) &&
        request.row_stride >= minimum_row &&
        addressed_extent(request, 2, &required) &&
        required <= request.destination_extent &&
        request.source_x <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        request.source_y <= static_cast<size_t>(std::numeric_limits<int>::max()) &&
        request.source_width <=
            static_cast<size_t>(std::numeric_limits<int>::max()) &&
        request.source_height <=
            static_cast<size_t>(std::numeric_limits<int>::max()) &&
        request.source_x <= state->width && request.source_y <= state->height &&
        request.source_width <= state->width - request.source_x &&
        request.source_height <= state->height - request.source_y &&
        request.source_x + request.source_width <=
            static_cast<size_t>(std::numeric_limits<int>::max()) &&
        request.source_y + request.source_height <=
            static_cast<size_t>(std::numeric_limits<int>::max());
    const uintptr_t start = reinterpret_cast<uintptr_t>(request.destination);
    if (!valid || required > std::numeric_limits<uintptr_t>::max() - start) {
      if (error != nullptr && error_capacity != 0)
        std::snprintf(error, error_capacity,
                      "nvImageCodec batch request %u failed native preflight",
                      index);
      return NVIMGCODEC_STATUS_INVALID_PARAMETER;
    }
    support_statuses[index] = NVIMGCODEC_PROCESSING_STATUS_UNKNOWN;
  }

  bool expected = false;
  if (!state->leased.compare_exchange_strong(expected, true,
                                             std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
    set_library_error(
        error, error_capacity, kLibrary,
        "nvImageCodec prepared decoder already has work in flight", 2);
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  auto *decode = new (std::nothrow) CugeoRasterNvImageCodecBatchDecode;
  if (decode == nullptr) {
    state->leased.store(false, std::memory_order_release);
    set_library_error(error, error_capacity, kLibrary,
                      "allocate nvImageCodec batch execution", 5);
    return NVIMGCODEC_STATUS_ALLOCATOR_FAILURE;
  }
  decode->state = state;
  decode->prepared_lease = true;
  try {
    decode->code_streams.resize(request_count, nullptr);
    decode->images.resize(request_count, nullptr);
    decode->processing_statuses.resize(
        request_count, NVIMGCODEC_PROCESSING_STATUS_UNKNOWN);
  } catch (const std::bad_alloc &) {
    set_library_error(error, error_capacity, kLibrary,
                      "allocate nvImageCodec batch descriptors", 5);
    discard_batch(decode);
    return NVIMGCODEC_STATUS_ALLOCATOR_FAILURE;
  }

  nvimgcodecStatus_t status = NVIMGCODEC_STATUS_SUCCESS;
  for (uint32_t index = 0; index < request_count; ++index) {
    const CugeoRasterNvImageCodecBatchRequest &request = requests[index];
    nvimgcodecCodeStreamView_t view{
        NVIMGCODEC_STRUCTURE_TYPE_CODE_STREAM_VIEW,
        sizeof(nvimgcodecCodeStreamView_t), nullptr};
    view.region.struct_type = NVIMGCODEC_STRUCTURE_TYPE_REGION;
    view.region.struct_size = sizeof(nvimgcodecRegion_t);
    view.region.ndim = 2;
    view.region.start[0] = static_cast<int>(request.source_y);
    view.region.start[1] = static_cast<int>(request.source_x);
    view.region.end[0] =
        static_cast<int>(request.source_y + request.source_height);
    view.region.end[1] =
        static_cast<int>(request.source_x + request.source_width);
    status = nvimgcodecCodeStreamGetSubCodeStream(
        state->code_stream, &decode->code_streams[index], &view);
    if (status != NVIMGCODEC_STATUS_SUCCESS) {
      set_library_error(error, error_capacity, kLibrary,
                        "nvimgcodecCodeStreamGetSubCodeStream(batch)", status);
      discard_batch(decode);
      return status;
    }
    nvimgcodecImageInfo_t image_info{NVIMGCODEC_STRUCTURE_TYPE_IMAGE_INFO,
                                      sizeof(nvimgcodecImageInfo_t), nullptr};
    status = nvimgcodecCodeStreamGetImageInfo(decode->code_streams[index],
                                               &image_info);
    if (status != NVIMGCODEC_STATUS_SUCCESS || image_info.num_planes == 0) {
      set_library_error(error, error_capacity, kLibrary,
                        "nvimgcodecCodeStreamGetImageInfo(batch region)",
                        status);
      discard_batch(decode);
      return status == NVIMGCODEC_STATUS_SUCCESS
                 ? NVIMGCODEC_STATUS_BAD_CODESTREAM
                 : status;
    }
    image_info.sample_format = NVIMGCODEC_SAMPLEFORMAT_I_UNCHANGED;
    image_info.color_spec = NVIMGCODEC_COLORSPEC_UNCHANGED;
    image_info.num_planes = 1;
    image_info.plane_info[0].width = static_cast<uint32_t>(request.width);
    image_info.plane_info[0].height = static_cast<uint32_t>(request.height);
    image_info.plane_info[0].row_stride = request.row_stride;
    image_info.plane_info[0].num_channels = 3;
    image_info.plane_info[0].sample_type =
        NVIMGCODEC_SAMPLE_DATA_TYPE_UINT16;
    image_info.plane_info[0].precision = 16;
    image_info.buffer = request.destination;
    image_info.buffer_kind = NVIMGCODEC_IMAGE_BUFFER_KIND_STRIDED_DEVICE;
    image_info.cuda_stream = state->stream;
    status = nvimgcodecImageCreate(state->instance, &decode->images[index],
                                   &image_info);
    if (status != NVIMGCODEC_STATUS_SUCCESS) {
      set_library_error(error, error_capacity, kLibrary,
                        "nvimgcodecImageCreate(batch)", status);
      discard_batch(decode);
      return status;
    }
  }

  cudaError_t cuda_status =
      cudaEventCreateWithFlags(&decode->event, cudaEventDisableTiming);
  if (cuda_status != cudaSuccess) {
    const int result = cuda_message(error, error_capacity,
                                    "create nvImageCodec batch event",
                                    cuda_status);
    discard_batch(decode);
    return result;
  }
  nvimgcodecDecodeParams_t params{NVIMGCODEC_STRUCTURE_TYPE_DECODE_PARAMS,
                                   sizeof(nvimgcodecDecodeParams_t), nullptr};
  params.apply_exif_orientation = 0;
  status = nvimgcodecDecoderCanDecode(
      state->decoder, decode->code_streams.data(), decode->images.data(),
      static_cast<int>(request_count), &params,
      decode->processing_statuses.data(), 0);
  for (uint32_t index = 0; index < request_count; ++index)
    support_statuses[index] = decode->processing_statuses[index];
  *support_statuses_observed = 1;
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecDecoderCanDecode(batch)", status);
    discard_batch(decode);
    return status;
  }
  for (uint32_t index = 0; index < request_count; ++index) {
    if (support_statuses[index] != NVIMGCODEC_PROCESSING_STATUS_SUCCESS) {
      if (error != nullptr && error_capacity != 0)
        std::snprintf(error, error_capacity,
                      "nvimgcodecDecoderCanDecode batch request %u returned "
                      "processing status 0x%x",
                      index, static_cast<unsigned>(support_statuses[index]));
      discard_batch(decode);
      return NVIMGCODEC_STATUS_IMPLEMENTATION_UNSUPPORTED;
    }
  }

  status = nvimgcodecDecoderDecode(
      state->decoder, decode->code_streams.data(), decode->images.data(),
      static_cast<int>(request_count), &params, &decode->future);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    // Once a future exists, host work may still enqueue device work. Prove
    // that host work is finished before draining the caller stream and
    // releasing the image/codestream owners. There is no Rust execution
    // handle available on this submission-error path, so failure to prove
    // host completion is fail-closed rather than returning an ended borrow.
    if (decode->future != nullptr &&
        nvimgcodecFutureWaitForAll(decode->future) !=
            NVIMGCODEC_STATUS_SUCCESS) {
      std::abort();
    }
    const cudaError_t completion_status = cudaStreamSynchronize(state->stream);
    set_library_error(error, error_capacity, kLibrary,
                      "nvimgcodecDecoderDecode(batch)", status);
    if (completion_status != cudaSuccess) {
      // No execution owner can be returned on this decode-API failure path,
      // and a failed synchronization does not prove destination quiescence.
      std::abort();
    }
    discard_batch(decode);
    return static_cast<int>(status);
  }

  // nvImageCodec's future is a host-work boundary. That host work may enqueue
  // more work on the output image's caller stream, so the completion event
  // must be recorded only after the future is ready. This private correctness
  // lane intentionally makes enqueue host-synchronous rather than exposing a
  // controller thread with CUDA-context ownership.
  if (decode->future == nullptr) std::abort();
  status = nvimgcodecFutureWaitForAll(decode->future);
  if (status != NVIMGCODEC_STATUS_SUCCESS) {
    // Returning would end Rust's destination borrows without proving that the
    // future can no longer enqueue device work.
    std::abort();
  }
  decode->host_completion_observed = true;
  cuda_status = cudaEventRecord(decode->event, state->stream);
  if (cuda_status != cudaSuccess) {
    const int result = cuda_message(error, error_capacity,
                                    "record nvImageCodec batch event",
                                    cuda_status);
    const cudaError_t completion_status = cudaStreamSynchronize(state->stream);
    if (completion_status != cudaSuccess) {
      // The event was not established and the failed synchronization does not
      // prove destination quiescence, so ending the Rust borrows is unsound.
      std::abort();
    }
    discard_batch(decode);
    return result;
  }
  decode->submitted = true;
  *output = decode;
  return NVIMGCODEC_STATUS_SUCCESS;
}

extern "C" CUGEO_RASTER_INTERNAL int
cugeo_raster_nvimagecodec_batch_decode_query_impl(void *opaque, int *complete) {
  if (opaque == nullptr || complete == nullptr) return cudaErrorInvalidValue;
  auto *decode = static_cast<CugeoRasterNvImageCodecBatchDecode *>(opaque);
  if (!current_context_is(decode->state->context))
    return cudaErrorInvalidResourceHandle;
  if (!decode->submitted || !decode->host_completion_observed)
    return cudaErrorInvalidResourceHandle;
  const cudaError_t status = cudaEventQuery(decode->event);
  if (status == cudaSuccess) {
    decode->completion_observed = true;
    *complete = 1;
    return cudaSuccess;
  }
  if (status == cudaErrorNotReady) {
    *complete = 0;
    return cudaSuccess;
  }
  return status;
}

extern "C" CUGEO_RASTER_INTERNAL int
cugeo_raster_nvimagecodec_batch_decode_wait_impl(void *opaque) {
  if (opaque == nullptr) return cudaErrorInvalidValue;
  auto *decode = static_cast<CugeoRasterNvImageCodecBatchDecode *>(opaque);
  if (!current_context_is(decode->state->context))
    return cudaErrorInvalidResourceHandle;
  if (!decode->submitted || !decode->host_completion_observed)
    return cudaErrorInvalidResourceHandle;
  const cudaError_t status = cudaEventSynchronize(decode->event);
  if (status == cudaSuccess) decode->completion_observed = true;
  return status;
}

extern "C" CUGEO_RASTER_INTERNAL int
cugeo_raster_nvimagecodec_batch_processing_statuses_impl(
    void *opaque, uint32_t *processing_statuses, size_t *status_count) {
  if (opaque == nullptr || processing_statuses == nullptr ||
      status_count == nullptr)
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  auto *decode = static_cast<CugeoRasterNvImageCodecBatchDecode *>(opaque);
  if (!current_context_is(decode->state->context) ||
      !decode->completion_observed)
    return NVIMGCODEC_STATUS_EXECUTION_FAILED;
  const size_t expected_count = decode->processing_statuses.size();
  if (*status_count < expected_count) {
    *status_count = expected_count;
    return NVIMGCODEC_STATUS_INVALID_PARAMETER;
  }
  const nvimgcodecStatus_t status = observe_batch_processing_statuses(decode);
  if (status != NVIMGCODEC_STATUS_SUCCESS) return status;
  std::copy(decode->processing_statuses.begin(),
            decode->processing_statuses.end(), processing_statuses);
  *status_count = expected_count;
  return NVIMGCODEC_STATUS_SUCCESS;
}

extern "C" CUGEO_RASTER_INTERNAL int
cugeo_raster_nvimagecodec_batch_decode_close_impl(void *opaque) {
  return close_batch(static_cast<CugeoRasterNvImageCodecBatchDecode *>(opaque));
}

extern "C" CUGEO_RASTER_INTERNAL void
cugeo_raster_nvimagecodec_prepared_release_impl(void *opaque) {
  delete static_cast<CugeoRasterNvImageCodecPrepared *>(opaque);
}

#include "nvimgcodec/encode.hpp"
