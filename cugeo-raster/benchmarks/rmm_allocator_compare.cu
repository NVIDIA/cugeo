// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>

#include <rmm/cuda_stream_view.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/version_config.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kAlignment = 256;
constexpr std::size_t kCapacity = 256ULL << 20;
constexpr std::size_t kInitialPool = 32ULL << 20;
constexpr int kWarmups = 20;
constexpr int kRepetitions = 101;

void CudaCheck(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

struct Allocation {
  void* pointer;
  std::size_t bytes;
};

struct PoolStats {
  std::uint64_t retained_bytes;
  std::uint64_t retained_high_bytes;
  std::uint64_t used_high_bytes;
  bool used_high_available;
};

class Allocator {
 public:
  virtual ~Allocator() = default;
  virtual const char* name() const = 0;
  virtual void* Allocate(std::size_t bytes) = 0;
  virtual void Free(void* pointer, std::size_t bytes) = 0;
  virtual PoolStats Stats() const = 0;
};

class CudaAsyncAllocator final : public Allocator {
 public:
  CudaAsyncAllocator(cudaStream_t stream, int device) : stream_(stream) {
    cudaMemPoolProps properties{};
    properties.allocType = cudaMemAllocationTypePinned;
    properties.handleTypes = cudaMemHandleTypeNone;
    properties.location.type = cudaMemLocationTypeDevice;
    properties.location.id = device;
    CudaCheck(cudaMemPoolCreate(&pool_, &properties), "cudaMemPoolCreate");
    std::uint64_t threshold = kCapacity;
    CudaCheck(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold,
                                      &threshold),
              "set release threshold");
    void* prime = nullptr;
    CudaCheck(cudaMallocFromPoolAsync(&prime, kInitialPool, pool_, stream_),
              "prime CUDA pool");
    CudaCheck(cudaFreeAsync(prime, stream_), "free CUDA pool prime");
    CudaCheck(cudaStreamSynchronize(stream_), "synchronize CUDA pool prime");
  }

  ~CudaAsyncAllocator() override { cudaMemPoolDestroy(pool_); }
  const char* name() const override { return "cudaMallocAsync"; }
  void* Allocate(std::size_t bytes) override {
    void* pointer = nullptr;
    CudaCheck(cudaMallocFromPoolAsync(&pointer, bytes, pool_, stream_),
              "cudaMallocFromPoolAsync");
    return pointer;
  }
  void Free(void* pointer, std::size_t) override {
    CudaCheck(cudaFreeAsync(pointer, stream_), "cudaFreeAsync");
  }
  PoolStats Stats() const override {
    PoolStats result{};
    CudaCheck(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReservedMemCurrent,
                                      &result.retained_bytes),
              "query CUDA retained bytes");
    CudaCheck(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReservedMemHigh,
                                      &result.retained_high_bytes),
              "query CUDA retained high bytes");
    CudaCheck(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrUsedMemHigh,
                                      &result.used_high_bytes),
              "query CUDA used high bytes");
    result.used_high_available = true;
    return result;
  }

 private:
  cudaStream_t stream_;
  cudaMemPool_t pool_{};
};

class RmmAllocator final : public Allocator {
 public:
  explicit RmmAllocator(cudaStream_t stream)
      : stream_(static_cast<cuda::stream_ref>(rmm::cuda_stream_view(stream))),
        upstream_(std::make_unique<rmm::mr::cuda_memory_resource>()),
        pool_(std::make_unique<rmm::mr::pool_memory_resource>(
            *upstream_, kInitialPool, kCapacity)) {}

  const char* name() const override { return "RMM-26.8-pool"; }
  void* Allocate(std::size_t bytes) override {
    return pool_->allocate(stream_, bytes, kAlignment);
  }
  void Free(void* pointer, std::size_t bytes) override {
    pool_->deallocate(stream_, pointer, bytes, kAlignment);
  }
  PoolStats Stats() const override {
    const auto size = static_cast<std::uint64_t>(pool_->pool_size());
    return {size, size, 0, false};
  }

 private:
  cuda::stream_ref stream_;
  std::unique_ptr<rmm::mr::cuda_memory_resource> upstream_;
  std::unique_ptr<rmm::mr::pool_memory_resource> pool_;
};

class BoundedAllocator {
 public:
  explicit BoundedAllocator(Allocator& allocator) : allocator_(allocator) {}

  void* Allocate(std::size_t bytes) {
    if (bytes == 0 || live_bytes_ > kCapacity - bytes) {
      ++capacity_rejections_;
      return nullptr;
    }
    void* pointer = allocator_.Allocate(bytes);
    live_bytes_ += bytes;
    peak_bytes_ = std::max(peak_bytes_, live_bytes_);
    return pointer;
  }
  void Free(void* pointer, std::size_t bytes) {
    allocator_.Free(pointer, bytes);
    live_bytes_ -= bytes;
  }
  std::uint64_t live_bytes() const { return live_bytes_; }
  std::uint64_t peak_bytes() const { return peak_bytes_; }
  std::uint64_t capacity_rejections() const { return capacity_rejections_; }

 private:
  Allocator& allocator_;
  std::uint64_t live_bytes_{};
  std::uint64_t peak_bytes_{};
  std::uint64_t capacity_rejections_{};
};

double Percentile(std::vector<double> values, double fraction) {
  std::sort(values.begin(), values.end());
  return values[static_cast<std::size_t>(fraction * (values.size() - 1))];
}

void Correctness(Allocator& allocator, cudaStream_t stream) {
  BoundedAllocator bounded(allocator);
  std::vector<Allocation> allocations;
  for (unsigned value = 1; value <= 4; ++value) {
    void* pointer = bounded.Allocate(1 << 20);
    if (pointer == nullptr) throw std::runtime_error("correctness allocation rejected");
    CudaCheck(cudaMemsetAsync(pointer, static_cast<int>(value), 1 << 20, stream),
              "correctness memset");
    allocations.push_back({pointer, 1 << 20});
  }
  std::vector<unsigned char> samples(allocations.size());
  for (std::size_t index = 0; index < allocations.size(); ++index) {
    CudaCheck(cudaMemcpyAsync(&samples[index], allocations[index].pointer, 1,
                              cudaMemcpyDeviceToHost, stream),
              "correctness copy");
  }
  CudaCheck(cudaStreamSynchronize(stream), "correctness synchronize");
  for (std::size_t index = 0; index < samples.size(); ++index) {
    if (samples[index] != index + 1)
      throw std::runtime_error("correctness byte mismatch");
  }
  for (auto allocation : allocations)
    bounded.Free(allocation.pointer, allocation.bytes);
  CudaCheck(cudaStreamSynchronize(stream), "correctness free synchronize");
  if (bounded.live_bytes() != 0 || bounded.capacity_rejections() != 0)
    throw std::runtime_error("correctness ledger mismatch");
}

struct Result {
  double median_us;
  double p95_us;
  std::uint64_t logical_peak;
  PoolStats pool;
  std::uint64_t fragmentation_probe_bytes;
  double retained_to_logical_peak;
};

Result Measure(Allocator& allocator, cudaStream_t stream) {
  std::vector<double> timings;
  timings.reserve(kRepetitions);
  BoundedAllocator bounded(allocator);
  for (int repetition = -kWarmups; repetition < kRepetitions; ++repetition) {
    auto start = std::chrono::steady_clock::now();
    for (int index = 0; index < 256; ++index) {
      void* pointer = bounded.Allocate(64 << 10);
      if (pointer == nullptr) throw std::runtime_error("latency capacity rejection");
      bounded.Free(pointer, 64 << 10);
    }
    CudaCheck(cudaStreamSynchronize(stream), "latency synchronize");
    auto stop = std::chrono::steady_clock::now();
    if (repetition >= 0) {
      const double micros =
          std::chrono::duration<double, std::micro>(stop - start).count();
      timings.push_back(micros / 256.0);
    }
  }

  const std::vector<std::size_t> pattern = {
      64 << 10, 192 << 10, 320 << 10, 576 << 10, 1 << 20};
  std::vector<Allocation> live;
  std::size_t index = 0;
  while (bounded.live_bytes() + pattern[index % pattern.size()] <=
         kCapacity * 3 / 4) {
    const auto bytes = pattern[index++ % pattern.size()];
    void* pointer = bounded.Allocate(bytes);
    if (pointer == nullptr) break;
    live.push_back({pointer, bytes});
  }
  std::uint64_t holes = 0;
  for (std::size_t slot = 0; slot < live.size(); slot += 2) {
    bounded.Free(live[slot].pointer, live[slot].bytes);
    holes += live[slot].bytes;
    live[slot].pointer = nullptr;
  }
  CudaCheck(cudaStreamSynchronize(stream), "fragmentation hole synchronize");
  std::uint64_t probe = 0;
  for (std::size_t candidate = std::min<std::uint64_t>(holes, 64ULL << 20);
       candidate >= (64 << 10); candidate -= (64 << 10)) {
    try {
      void* pointer = bounded.Allocate(candidate);
      if (pointer != nullptr) {
        probe = candidate;
        bounded.Free(pointer, candidate);
        break;
      }
    } catch (const std::bad_alloc&) {
    } catch (const std::runtime_error&) {
    }
  }
  for (auto allocation : live)
    if (allocation.pointer != nullptr)
      bounded.Free(allocation.pointer, allocation.bytes);
  CudaCheck(cudaStreamSynchronize(stream), "fragmentation drain synchronize");
  const auto stats = allocator.Stats();
  return {Percentile(timings, 0.50), Percentile(timings, 0.95),
          bounded.peak_bytes(), stats, probe,
          bounded.peak_bytes() == 0
              ? 0.0
              : static_cast<double>(stats.retained_high_bytes) /
                    static_cast<double>(bounded.peak_bytes())};
}

std::uintmax_t FileSize(const std::filesystem::path& path) {
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  return error ? 0 : size;
}

void PrintResult(const char* name, const Result& result) {
  std::cout << "    \"" << name << "\": {\n"
            << "      \"allocation_free_sync_median_us\": " << result.median_us
            << ",\n      \"allocation_free_sync_p95_us\": " << result.p95_us
            << ",\n      \"logical_peak_bytes\": " << result.logical_peak
            << ",\n      \"retained_bytes_after_drain\": " << result.pool.retained_bytes
            << ",\n      \"retained_high_bytes\": " << result.pool.retained_high_bytes
            << ",\n      \"used_high_bytes\": ";
  if (result.pool.used_high_available)
    std::cout << result.pool.used_high_bytes;
  else
    std::cout << "null";
  std::cout << ",\n      \"retained_to_logical_peak\": "
            << result.retained_to_logical_peak
            << ",\n      \"fragmentation_largest_reuse_probe_bytes\": "
            << result.fragmentation_probe_bytes << "\n    }";
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) {
    std::cerr << "usage: rmm_allocator_compare <explicit-RMM_ROOT>\n";
    return 2;
  }
  int device = 0;
  CudaCheck(cudaSetDevice(device), "cudaSetDevice");
  cudaDeviceProp properties{};
  CudaCheck(cudaGetDeviceProperties(&properties, device), "device properties");
  int driver = 0;
  int runtime = 0;
  CudaCheck(cudaDriverGetVersion(&driver), "driver version");
  CudaCheck(cudaRuntimeGetVersion(&runtime), "runtime version");
  cudaStream_t stream{};
  CudaCheck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "create stream");

  Result cuda_result{};
  Result rmm_result{};
  {
    CudaAsyncAllocator cuda_allocator(stream, device);
    RmmAllocator rmm_allocator(stream);
    Correctness(cuda_allocator, stream);
    Correctness(rmm_allocator, stream);
    cuda_result = Measure(cuda_allocator, stream);
    rmm_result = Measure(rmm_allocator, stream);
  }

  const std::filesystem::path root(argv[1]);
  const auto rmm_bytes = FileSize(root / "librmm/lib64/librmm.so");
  const auto logger_bytes =
      FileSize(root / "rapids_logger/lib64/librapids_logger.so");
  std::cout << "{\n  \"schema\": 1,\n  \"correctness\": \"pass\",\n"
            << "  \"boundary\": \"private-pool allocate/free on one non-default stream; identical 256 MiB logical hard cap\",\n"
            << "  \"gpu\": \"" << properties.name << "\",\n"
            << "  \"gpu_uuid_hex\": \"";
  for (unsigned char byte : properties.uuid.bytes) {
    char encoded[3]{};
    std::snprintf(encoded, sizeof(encoded), "%02x", byte);
    std::cout << encoded;
  }
  std::cout << "\",\n  \"compute_capability\": \"" << properties.major << '.'
            << properties.minor << "\",\n"
            << "  \"driver_version\": " << driver
            << ",\n  \"cuda_runtime_version\": " << runtime
            << ",\n  \"rmm_version\": \"" << RMM_VERSION_MAJOR << '.'
            << RMM_VERSION_MINOR << '.' << RMM_VERSION_PATCH << "\",\n"
            << "  \"cccl_version\": " << CCCL_VERSION
            << ",\n  \"warmups\": " << kWarmups
            << ",\n  \"repetitions\": " << kRepetitions << ",\n"
            << "  \"binary_dependency_cost\": {\"benchmark_binary_bytes\": "
            << FileSize(argv[0])
            << ", \"cuda_baseline_added_dso_count\": 0, \"rmm_added_dso_count\": 2, \"rmm_added_dso_bytes\": "
            << rmm_bytes + logger_bytes << "},\n  \"results\": {\n";
  PrintResult("cudaMallocAsync", cuda_result);
  std::cout << ",\n";
  PrintResult("rmm", rmm_result);
  std::cout << "\n  }\n}\n";
  CudaCheck(cudaStreamDestroy(stream), "destroy stream");
  return 0;
} catch (const std::exception& error) {
  std::cerr << "RMM allocator benchmark failed: " << error.what() << '\n';
  return 1;
}
