// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "../cuda/sample_conversion.cuh"

#include <cuda_runtime.h>
#include <nvcomp/deflate.h>
#include <nvcomp/version.h>

#if NVCOMP_VER_MAJOR < 6
#error "cugeo-raster requires nvCOMP 6 or newer"
#endif

#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

constexpr uint32_t kAdlerModulus = 65521;
constexpr int kVerifyThreads = 256;
constexpr int kRowWarps = 8;

enum TileCode : uint32_t {
  kTileOk = 0,
  kTileNvcompStatus = 2,
  kTileSizeMismatch = 3,
  kTileChecksumMismatch = 4,
};

struct TileDescriptor {
  uint64_t output_offset;
  uint32_t decode_index;
  uint32_t host_code;
  uint32_t expected_bytes;
  uint32_t expected_adler;
  uint32_t row_samples;
  uint32_t rows;
  uint32_t predictor;
  uint32_t reserved;
};

struct PieceDescriptor {
  uint32_t tile;
  uint32_t request;
  uint32_t source_x;
  uint32_t source_y;
  uint32_t destination_x;
  uint32_t destination_y;
  uint32_t width;
  uint32_t height;
};

struct RequestDescriptor {
  uint32_t sample_type;
  uint32_t reserved;
  uint64_t destination;
  uint64_t row_stride_bytes;
  uint64_t pixel_stride_bytes;
  uint32_t first_piece;
  uint32_t piece_count;
};

struct TileResult {
  uint32_t code;
  int32_t nvcomp_status;
  uint64_t actual_bytes;
  uint32_t computed_adler;
  uint32_t reserved;
};

struct RequestResult {
  uint32_t code;
  uint32_t failed_tile_count;
  uint32_t first_failed_tile;
  uint32_t first_failed_code;
};

static_assert(sizeof(TileDescriptor) == 40, "tile descriptor ABI");
static_assert(sizeof(PieceDescriptor) == 32, "piece descriptor ABI");
static_assert(sizeof(RequestDescriptor) == 40, "request descriptor ABI");
static_assert(sizeof(TileResult) == 24, "tile result ABI");
static_assert(sizeof(RequestResult) == 16, "request result ABI");

}  // namespace

extern "C" {

struct CugeoRasterNvcompDeflateLaunch {
  const void *host_upload;
  void *device_upload;
  size_t upload_bytes;
  const void *const *device_input_pointers;
  const size_t *device_input_bytes;
  const size_t *device_output_capacities;
  void *const *device_output_pointers;
  size_t decode_count;
  const TileDescriptor *device_tiles;
  size_t tile_count;
  const PieceDescriptor *device_pieces;
  size_t piece_count;
  const RequestDescriptor *device_requests;
  size_t request_count;
  unsigned char *device_tile_arena;
  size_t *device_actual_bytes;
  nvcompStatus_t *device_statuses;
  TileResult *device_tile_results;
  RequestResult *device_request_results;
  TileResult *host_tile_results;
  RequestResult *host_request_results;
  cudaEvent_t started;
  cudaEvent_t finished;
};

}

namespace {

__global__ void verify_tiles(const TileDescriptor *tiles, size_t tile_count,
                             const unsigned char *arena,
                             const nvcompStatus_t *statuses,
                             const size_t *actual_bytes, TileResult *results) {
  const size_t tile = blockIdx.x;
  if (tile >= tile_count) return;
  const TileDescriptor descriptor = tiles[tile];
  __shared__ uint32_t verdict;
  __shared__ uint64_t partial_a[kVerifyThreads];
  __shared__ uint64_t partial_b[kVerifyThreads];
  __shared__ uint64_t partial_length[kVerifyThreads];
  if (threadIdx.x == 0) {
    TileResult result{};
    if (descriptor.host_code != kTileOk) {
      result.code = descriptor.host_code;
    } else {
      result.nvcomp_status = static_cast<int32_t>(statuses[descriptor.decode_index]);
      result.actual_bytes = actual_bytes[descriptor.decode_index];
      if (result.nvcomp_status != nvcompSuccess)
        result.code = kTileNvcompStatus;
      else if (result.actual_bytes != descriptor.expected_bytes)
        result.code = kTileSizeMismatch;
    }
    results[tile] = result;
    verdict = result.code;
  }
  __syncthreads();
  if (verdict != kTileOk) return;

  const unsigned char *bytes = arena + descriptor.output_offset;
  const uint64_t length = descriptor.expected_bytes;
  const uint64_t segment = (length + kVerifyThreads - 1) / kVerifyThreads;
  const uint64_t first = segment * threadIdx.x;
  const uint64_t begin = first < length ? first : length;
  const uint64_t end = length - begin < segment ? length : begin + segment;
  uint64_t a = 0;
  uint64_t b = 0;
  for (uint64_t index = begin; index < end; ++index) {
    a += bytes[index];
    b += a;
    if ((index - begin) % 4096 == 4095) {
      a %= kAdlerModulus;
      b %= kAdlerModulus;
    }
  }
  partial_a[threadIdx.x] = a % kAdlerModulus;
  partial_b[threadIdx.x] = b % kAdlerModulus;
  partial_length[threadIdx.x] = end - begin;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint64_t total_a = 1;
    uint64_t total_b = 0;
    for (int part = 0; part < kVerifyThreads; ++part) {
      const uint64_t part_length = partial_length[part] % kAdlerModulus;
      total_b = (total_b + part_length * total_a + partial_b[part]) % kAdlerModulus;
      total_a = (total_a + partial_a[part]) % kAdlerModulus;
    }
    const uint32_t adler = static_cast<uint32_t>((total_b << 16) | total_a);
    results[tile].computed_adler = adler;
    if (adler != descriptor.expected_adler) results[tile].code = kTileChecksumMismatch;
  }
}

__global__ void undo_horizontal_predictor(const TileDescriptor *tiles,
                                          size_t tile_count,
                                          const TileResult *results,
                                          unsigned char *arena) {
  const size_t tile = blockIdx.x;
  if (tile >= tile_count) return;
  const TileDescriptor descriptor = tiles[tile];
  if (descriptor.predictor != 2 || results[tile].code != kTileOk) return;
  const unsigned lane = threadIdx.x % 32;
  const unsigned warp = threadIdx.x / 32;
  uint16_t *samples = reinterpret_cast<uint16_t *>(arena + descriptor.output_offset);
  for (uint32_t row = warp; row < descriptor.rows; row += kRowWarps) {
    uint16_t *values = samples + static_cast<size_t>(row) * descriptor.row_samples;
    uint16_t carry = 0;
    for (uint32_t base = 0; base < descriptor.row_samples; base += 32) {
      const uint32_t column = base + lane;
      uint16_t value = column < descriptor.row_samples ? values[column] : 0;
      for (unsigned offset = 1; offset < 32; offset <<= 1) {
        const uint16_t neighbor = __shfl_up_sync(0xffffffffu, value, offset);
        if (lane >= offset) value = static_cast<uint16_t>(value + neighbor);
      }
      value = static_cast<uint16_t>(value + carry);
      if (column < descriptor.row_samples) values[column] = value;
      carry = __shfl_sync(0xffffffffu, value, 31);
    }
  }
}

__global__ void decide_requests(const RequestDescriptor *requests,
                                size_t request_count,
                                const PieceDescriptor *pieces,
                                const TileResult *tiles,
                                RequestResult *results) {
  const size_t request = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (request >= request_count) return;
  const RequestDescriptor descriptor = requests[request];
  RequestResult result{};
  result.first_failed_tile = UINT32_MAX;
  for (uint32_t index = 0; index < descriptor.piece_count; ++index) {
    const uint32_t tile = pieces[descriptor.first_piece + index].tile;
    const uint32_t code = tiles[tile].code;
    if (code != kTileOk) {
      if (result.failed_tile_count == 0) {
        result.first_failed_tile = tile;
        result.first_failed_code = code;
      }
      ++result.failed_tile_count;
    }
  }
  result.code = result.failed_tile_count == 0 ? kTileOk : result.first_failed_code;
  results[request] = result;
}

__global__ void scatter_pieces(const PieceDescriptor *pieces, size_t piece_count,
                               const TileDescriptor *tiles,
                               const RequestDescriptor *requests,
                               const RequestResult *request_results,
                               const unsigned char *arena) {
  const size_t piece_index = blockIdx.x;
  if (piece_index >= piece_count) return;
  const PieceDescriptor piece = pieces[piece_index];
  if (request_results[piece.request].code != kTileOk) return;
  const TileDescriptor tile = tiles[piece.tile];
  const RequestDescriptor request = requests[piece.request];
  const uint16_t *source =
      reinterpret_cast<const uint16_t *>(arena + tile.output_offset);
  unsigned char *destination = reinterpret_cast<unsigned char *>(request.destination);
  const size_t count = static_cast<size_t>(piece.width) * piece.height;
  for (size_t index = threadIdx.x; index < count; index += blockDim.x) {
    const size_t y = index / piece.width;
    const size_t x = index % piece.width;
    const uint16_t value =
        source[(piece.source_y + y) * tile.row_samples + piece.source_x + x];
    auto *sample = destination + (piece.destination_y + y) * request.row_stride_bytes +
        (piece.destination_x + x) * request.pixel_stride_bytes;
    if (request.sample_type == 2) *reinterpret_cast<uint16_t *>(sample) = value;
    else cugeo_raster_samples::read_store(sample, request.sample_type, value);
  }
}

using GetAlignments = decltype(&nvcompBatchedDeflateDecompressGetRequiredAlignments);
using GetTempSize = decltype(&nvcompBatchedDeflateDecompressGetTempSize);
using DecompressAsync = decltype(&nvcompBatchedDeflateDecompressAsync);

struct NvcompLibrary {
  GetAlignments get_alignments = nullptr;
  GetTempSize get_temp_size = nullptr;
  DecompressAsync decompress = nullptr;
  char error[512] = {};
};

// nvCOMP is loaded on first use so that libcugeo_raster has no hard dependency on
// it. CUGEO_RASTER_NVCOMP_LIBRARY names an explicit file; otherwise the normal
// loader search applies, including a copy already loaded by the process.
const NvcompLibrary &nvcomp_library() {
  static NvcompLibrary library;
  static std::once_flag once;
  std::call_once(once, [] {
    const char *configured = std::getenv("CUGEO_RASTER_NVCOMP_LIBRARY");
    const char *name = configured && *configured ? configured : "libnvcomp.so.6";
    void *handle = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
      const char *reason = dlerror();
      std::snprintf(library.error, sizeof(library.error), "cannot load %s: %s", name,
                    reason ? reason : "unknown error");
      return;
    }
    library.get_alignments = reinterpret_cast<GetAlignments>(
        dlsym(handle, "nvcompBatchedDeflateDecompressGetRequiredAlignments"));
    library.get_temp_size = reinterpret_cast<GetTempSize>(
        dlsym(handle, "nvcompBatchedDeflateDecompressGetTempSize"));
    library.decompress = reinterpret_cast<DecompressAsync>(
        dlsym(handle, "nvcompBatchedDeflateDecompressAsync"));
    if (!library.get_alignments || !library.get_temp_size || !library.decompress) {
      library.get_alignments = nullptr;
      std::snprintf(library.error, sizeof(library.error),
                    "%s does not export the nvCOMP batched Deflate API", name);
    }
  });
  return library;
}

unsigned blocks_for(size_t items, unsigned threads) {
  return static_cast<unsigned>((items + threads - 1) / threads);
}

}  // namespace

extern "C" {

// Returns 0 when nvCOMP is usable; otherwise copies the load error.
int cugeo_raster_nvcomp_deflate_load_impl(char *message, size_t capacity) {
  const NvcompLibrary &library = nvcomp_library();
  if (library.get_alignments) return 0;
  if (message && capacity) std::snprintf(message, capacity, "%s", library.error);
  return 1;
}

int cugeo_raster_nvcomp_deflate_input_alignment_impl(size_t *alignment) {
  const NvcompLibrary &library = nvcomp_library();
  if (!library.get_alignments) return nvcompErrorNotSupported;
  nvcompBatchedDeflateDecompressOpts_t options = nvcompBatchedDeflateDecompressDefaultOpts;
  options.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
  nvcompAlignmentRequirements_t requirements{};
  const nvcompStatus_t status =
      library.get_alignments(options, &requirements);
  if (status != nvcompSuccess) return static_cast<int>(status);
  if (requirements.output > 256 || requirements.temp > 256) return nvcompErrorAlignment;
  *alignment = requirements.input;
  return 0;
}

int cugeo_raster_nvcomp_deflate_temp_bytes_impl(size_t decode_count, size_t max_chunk_bytes,
                                            size_t total_bytes, size_t *temp_bytes, cudaStream_t stream) {
  const NvcompLibrary &library = nvcomp_library();
  if (!library.get_temp_size) return nvcompErrorNotSupported;
  nvcompBatchedDeflateDecompressOpts_t options = nvcompBatchedDeflateDecompressDefaultOpts;
  options.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
  return static_cast<int>(library.get_temp_size(
      decode_count, max_chunk_bytes, options, temp_bytes, total_bytes, stream));
}

// Returns 0, a positive nvCOMP launch status, or a negated cudaError_t.
int cugeo_raster_nvcomp_deflate_enqueue_impl(const CugeoRasterNvcompDeflateLaunch *launch,
                                         void *temp, size_t temp_bytes,
                                         cudaStream_t stream) {
  cudaError_t cuda = cudaEventRecord(launch->started, stream);
  if (cuda != cudaSuccess) return -static_cast<int>(cuda);
  cuda = cudaMemcpyAsync(launch->device_upload, launch->host_upload, launch->upload_bytes,
                         cudaMemcpyHostToDevice, stream);
  if (cuda != cudaSuccess) return -static_cast<int>(cuda);
  if (launch->decode_count != 0) {
    nvcompBatchedDeflateDecompressOpts_t options = nvcompBatchedDeflateDecompressDefaultOpts;
    options.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
    const NvcompLibrary &library = nvcomp_library();
    if (!library.decompress) return nvcompErrorNotSupported;
    const nvcompStatus_t status = library.decompress(
        launch->device_input_pointers, launch->device_input_bytes,
        launch->device_output_capacities, launch->device_actual_bytes,
        launch->decode_count, temp, temp_bytes, launch->device_output_pointers, options,
        launch->device_statuses, stream);
    if (status != nvcompSuccess) return static_cast<int>(status);
  }
  const auto tile_blocks = static_cast<unsigned>(launch->tile_count);
  verify_tiles<<<tile_blocks, kVerifyThreads, 0, stream>>>(
      launch->device_tiles, launch->tile_count, launch->device_tile_arena,
      launch->device_statuses, launch->device_actual_bytes, launch->device_tile_results);
  undo_horizontal_predictor<<<tile_blocks, 32 * kRowWarps, 0, stream>>>(
      launch->device_tiles, launch->tile_count, launch->device_tile_results,
      launch->device_tile_arena);
  decide_requests<<<blocks_for(launch->request_count, 128), 128, 0, stream>>>(
      launch->device_requests, launch->request_count, launch->device_pieces,
      launch->device_tile_results, launch->device_request_results);
  scatter_pieces<<<static_cast<unsigned>(launch->piece_count), 256, 0, stream>>>(
      launch->device_pieces, launch->piece_count, launch->device_tiles,
      launch->device_requests, launch->device_request_results, launch->device_tile_arena);
  cuda = cudaGetLastError();
  if (cuda != cudaSuccess) return -static_cast<int>(cuda);
  cuda = cudaMemcpyAsync(launch->host_tile_results, launch->device_tile_results,
                         launch->tile_count * sizeof(TileResult), cudaMemcpyDeviceToHost,
                         stream);
  if (cuda != cudaSuccess) return -static_cast<int>(cuda);
  cuda = cudaMemcpyAsync(launch->host_request_results, launch->device_request_results,
                         launch->request_count * sizeof(RequestResult),
                         cudaMemcpyDeviceToHost, stream);
  if (cuda != cudaSuccess) return -static_cast<int>(cuda);
  cuda = cudaEventRecord(launch->finished, stream);
  return cuda == cudaSuccess ? 0 : -static_cast<int>(cuda);
}

}
