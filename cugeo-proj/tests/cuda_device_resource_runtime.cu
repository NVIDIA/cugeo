// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Caller device resources for projection, route, frame and geocentric
// preparation: every device allocation cugeo-proj makes comes from the
// resource and none from cudaMalloc, and results match the built-in
// allocator. A failure at each allocation is typed, leaves no output and is
// balanced. Malformed options, a foreign context and a capturing stream are
// refused before any allocation. Deallocate and release follow the contract.
// Memory a constructor takes from a resource is complete on the resource
// stream when the constructor returns, so enqueue on another stream may use
// it. Exhaustion while kernels are preloaded is typed OUT_OF_MEMORY. Memory
// from stream-ordered pools and from virtual memory management, which no
// context owns, works as resource memory and as caller buffers.
//
// Built with --cudart shared so that cudaMalloc, cudaFree and
// cudaFuncGetAttributes below interpose the runtime's: the first two count
// the calls libcugeo_proj makes, the last fails one on request.

#include "cugeo/proj/device_route_experimental.h"
#include "cugeo/proj/frame.h"
#include "cugeo/proj/geocentric.h"
#include "cugeo/proj/helmert.h"
#include "cugeo/proj/resolution.h"
#include "../kernels/cuda/common/native_status.cuh"
#include "cuda_api_error_probes.h"
#include "support/cuda_harness.cuh"
#include "support/vertical_grid.cuh"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {

using cugeo_proj_test::check;
using cugeo_proj_test::check_cuda;
using cugeo_proj_test::check_driver;
using cugeo_proj_test::contiguous;
using cugeo_proj_test::contiguous_status;
using cugeo_proj_test::expect;
using cugeo_proj_test::fail;

std::atomic<uint64_t> library_mallocs{0};
std::atomic<uint64_t> library_frees{0};
std::atomic<bool> exhaust_next_func_attributes{false};

bool called_from_library(const void* address) {
  Dl_info info{};
  if (dladdr(address, &info) == 0 || info.dli_fname == nullptr) return false;
  const char* name = std::strrchr(info.dli_fname, '/');
  name = name == nullptr ? info.dli_fname : name + 1;
  return std::strncmp(name, "libcugeo_proj", 13) == 0;
}

template <typename Function>
Function next_symbol(const char* name) {
  void* symbol = dlsym(RTLD_NEXT, name);
  if (symbol == nullptr) fail("resolve the CUDA runtime symbol", name);
  return reinterpret_cast<Function>(symbol);
}

}  // namespace

// The CUDA headers also define cudaMalloc and cudaFree for device code, so
// the interposers are named here and given the runtime's symbol names.
extern "C" cudaError_t interpose_cuda_malloc(void** pointer, size_t bytes) __asm__("cudaMalloc");
extern "C" cudaError_t interpose_cuda_free(void* pointer) __asm__("cudaFree");

extern "C" cudaError_t interpose_cuda_malloc(void** pointer, size_t bytes) {
  if (called_from_library(__builtin_return_address(0))) ++library_mallocs;
  static const auto next = next_symbol<cudaError_t (*)(void**, size_t)>("cudaMalloc");
  return next(pointer, bytes);
}

extern "C" cudaError_t interpose_cuda_free(void* pointer) {
  if (called_from_library(__builtin_return_address(0))) ++library_frees;
  static const auto next = next_symbol<cudaError_t (*)(void*)>("cudaFree");
  return next(pointer);
}

extern "C" cudaError_t interpose_cuda_func_get_attributes(cudaFuncAttributes* attributes,
                                                         const void* function)
    __asm__("cudaFuncGetAttributes");

extern "C" cudaError_t interpose_cuda_func_get_attributes(cudaFuncAttributes* attributes,
                                                         const void* function) {
  if (called_from_library(__builtin_return_address(0)) &&
      exhaust_next_func_attributes.exchange(false))
    return cudaErrorMemoryAllocation;
  static const auto next = next_symbol<cudaError_t (*)(cudaFuncAttributes*, const void*)>(
      "cudaFuncGetAttributes");
  return next(attributes, function);
}

namespace {

cugeo_proj_error new_error() {
  cugeo_proj_error error{};
  error.abi_size = sizeof(error);
  return error;
}

template <typename T>
T* sentinel() {
  return reinterpret_cast<T*>(uintptr_t{0x10});
}

// Where device memory comes from: cudaMalloc, the device's default
// stream-ordered pool, a pool the test creates, or virtual memory management
// (cuMemCreate, cuMemAddressReserve, cuMemMap). The last three report no
// owning context.
enum class Memory { Runtime, DefaultPool, CreatedPool, Vmm };

const char* memory_name(Memory memory) {
  switch (memory) {
    case Memory::Runtime:
      return "cudaMalloc";
    case Memory::DefaultPool:
      return "default stream-ordered pool";
    case Memory::CreatedPool:
      return "created stream-ordered pool";
    case Memory::Vmm:
      return "cuMemCreate/cuMemMap";
  }
  return "unknown";
}

cudaMemPool_t created_pool = nullptr;

struct Block {
  Memory memory = Memory::Runtime;
  void* pointer = nullptr;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
};

// `bytes` of `memory`, ordered on `stream` for the pools; nullptr on failure.
Block allocate_block(Memory memory, size_t bytes, cudaStream_t stream) {
  Block block{memory, nullptr, bytes, 0};
  switch (memory) {
    case Memory::Runtime:
      if (cudaMalloc(&block.pointer, bytes) != cudaSuccess) block.pointer = nullptr;
      break;
    case Memory::DefaultPool:
      if (cudaMallocAsync(&block.pointer, bytes, stream) != cudaSuccess) block.pointer = nullptr;
      break;
    case Memory::CreatedPool:
      if (cudaMallocFromPoolAsync(&block.pointer, bytes, created_pool, stream) != cudaSuccess)
        block.pointer = nullptr;
      break;
    case Memory::Vmm: {
      CUdevice device = 0;
      check_driver(cuCtxGetDevice(&device), "device of the current context");
      CUmemAllocationProp properties{};
      properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      properties.location.id = device;
      size_t granularity = 0;
      check_driver(cuMemGetAllocationGranularity(&granularity, &properties,
                                                 CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                   "VMM granularity");
      block.size = (bytes + granularity - 1) / granularity * granularity;
      CUdeviceptr address = 0;
      if (cuMemCreate(&block.handle, block.size, &properties, 0) != CUDA_SUCCESS) break;
      check_driver(cuMemAddressReserve(&address, block.size, 0, 0, 0), "VMM reserve");
      check_driver(cuMemMap(address, block.size, 0, block.handle, 0), "VMM map");
      CUmemAccessDesc access{};
      access.location = properties.location;
      access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      check_driver(cuMemSetAccess(address, block.size, &access, 1), "VMM access");
      block.pointer = reinterpret_cast<void*>(address);
      break;
    }
  }
  return block;
}

// Frees `block` after the work queued on `stream` that uses it.
void free_block(const Block& block, cudaStream_t stream) {
  if (block.pointer == nullptr) return;
  switch (block.memory) {
    case Memory::Runtime:
      check_cuda(cudaFree(block.pointer), "cudaFree");
      break;
    case Memory::DefaultPool:
    case Memory::CreatedPool:
      check_cuda(cudaFreeAsync(block.pointer, stream), "cudaFreeAsync");
      break;
    case Memory::Vmm: {
      check_cuda(cudaStreamSynchronize(stream), "complete work on VMM memory");
      const auto address = reinterpret_cast<CUdeviceptr>(block.pointer);
      check_driver(cuMemUnmap(address, block.size), "VMM unmap");
      check_driver(cuMemAddressFree(address, block.size), "VMM free address");
      check_driver(cuMemRelease(block.handle), "VMM release");
      break;
    }
  }
}

// A stream-ordered allocator on one stream that records every call and can
// be told to fail one allocation or to supply bad memory.
struct Counter {
  enum class Supply { Memory, Null, Misaligned };
  struct Allocation {
    size_t bytes;
    size_t alignment;
    Block block;
  };

  CUcontext context = nullptr;
  cudaStream_t stream = nullptr;
  std::mutex mutex;
  std::map<void*, Allocation> live;
  size_t attempts = 0;
  size_t allocations = 0;
  size_t deallocations = 0;
  size_t releases = 0;
  long fail_at = -1;
  cugeo_proj_error_code failure = CUGEO_PROJ_OUT_OF_MEMORY;
  Supply supply = Supply::Memory;
  Memory source = Memory::DefaultPool;
  std::vector<std::string> violations;

  Counter(CUcontext owner_context, cudaStream_t owner_stream,
          Memory owner_source = Memory::DefaultPool)
      : context(owner_context), stream(owner_stream), source(owner_source) {}

  void reset() {
    std::lock_guard<std::mutex> lock(mutex);
    attempts = allocations = deallocations = 0;
    fail_at = -1;
    failure = CUGEO_PROJ_OUT_OF_MEMORY;
    supply = Supply::Memory;
  }

  size_t live_count() {
    std::lock_guard<std::mutex> lock(mutex);
    return live.size();
  }

  void require_clean(const std::string& label) {
    std::lock_guard<std::mutex> lock(mutex);
    if (!violations.empty()) fail(label.c_str(), violations.front().c_str());
  }

  void require_balanced(const std::string& label) {
    require_clean(label);
    std::lock_guard<std::mutex> lock(mutex);
    if (!live.empty())
      fail(label.c_str(), (std::to_string(live.size()) + " allocations still live").c_str());
    if (allocations != deallocations)
      fail(label.c_str(), ("allocations " + std::to_string(allocations) +
                           " != deallocations " + std::to_string(deallocations))
                              .c_str());
  }

  void violation(std::string text) { violations.push_back(std::move(text)); }

  bool context_current() {
    CUcontext current = nullptr;
    return cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == context;
  }
};

cugeo_proj_error_code counting_allocate(void* owner, size_t bytes, size_t alignment,
                                        uintptr_t stream, void** out) {
  auto& counter = *static_cast<Counter*>(owner);
  std::lock_guard<std::mutex> lock(counter.mutex);
  const long attempt = static_cast<long>(counter.attempts++);
  if (bytes == 0) counter.violation("allocate of zero bytes");
  if (alignment != CUGEO_PROJ_DEVICE_ALIGNMENT) counter.violation("allocate alignment");
  if (stream != reinterpret_cast<uintptr_t>(counter.stream))
    counter.violation("allocate on a stream other than the resource stream");
  if (!counter.context_current()) counter.violation("allocate without the resource context");
  if (attempt == counter.fail_at) return counter.failure;
  if (counter.supply == Counter::Supply::Null) {
    *out = nullptr;
    return CUGEO_PROJ_SUCCESS;
  }
  const size_t padding = counter.supply == Counter::Supply::Misaligned ? alignment : 0;
  const Block block = allocate_block(counter.source, bytes + padding, counter.stream);
  if (block.pointer == nullptr) {
    cudaGetLastError();
    return CUGEO_PROJ_OUT_OF_MEMORY;
  }
  void* pointer = static_cast<char*>(block.pointer) + (padding == 0 ? 0 : 1);
  counter.live[pointer] = Counter::Allocation{bytes, alignment, block};
  ++counter.allocations;
  *out = pointer;
  return CUGEO_PROJ_SUCCESS;
}

void counting_deallocate(void* owner, void* pointer, size_t bytes, size_t alignment,
                         uintptr_t stream) {
  auto& counter = *static_cast<Counter*>(owner);
  std::lock_guard<std::mutex> lock(counter.mutex);
  if (!counter.context_current()) counter.violation("deallocate without the resource context");
  const auto found = counter.live.find(pointer);
  if (found == counter.live.end()) {
    counter.violation("deallocate of a pointer that is not live");
    return;
  }
  if (found->second.bytes != bytes || found->second.alignment != alignment ||
      stream != reinterpret_cast<uintptr_t>(counter.stream))
    counter.violation("deallocate bytes, alignment or stream differ from allocate");
  free_block(found->second.block, counter.stream);
  counter.live.erase(found);
  ++counter.deallocations;
}

void counting_release(void* owner) {
  auto& counter = *static_cast<Counter*>(owner);
  std::lock_guard<std::mutex> lock(counter.mutex);
  if (!counter.live.empty()) counter.violation("release before the last deallocate");
  if (!counter.context_current()) counter.violation("release without the resource context");
  ++counter.releases;
}

cugeo_proj_device_resource_options options_for(Counter& counter) {
  cugeo_proj_device_resource_options options{};
  options.abi_size = sizeof(options);
  options.owner = &counter;
  options.allocate = counting_allocate;
  options.deallocate = counting_deallocate;
  options.release = counting_release;
  options.cuda_context = reinterpret_cast<uintptr_t>(counter.context);
  options.stream = reinterpret_cast<uintptr_t>(counter.stream);
  return options;
}

cugeo_proj_device_resource* create_resource(Counter& counter) {
  const auto options = options_for(counter);
  cugeo_proj_error error = new_error();
  cugeo_proj_device_resource* resource = sentinel<cugeo_proj_device_resource>();
  check(cugeo_proj_device_resource_create(&options, 0, 0, nullptr,  &resource, &error), error,
        "create device resource");
  if (resource == nullptr) fail("create device resource", "returned NULL");
  return resource;
}

// Device columns for `rows` rows with three input and three output axes.
struct Columns {
  size_t rows = 0;
  double* input[3] = {};
  double* output[3] = {};
  uint8_t* status = nullptr;

  Columns(const std::vector<double> (&values)[3], cudaStream_t stream,
          Memory memory = Memory::Runtime)
      : rows(values[0].size()), stream_(stream) {
    for (int axis = 0; axis < 3; ++axis) {
      input[axis] = static_cast<double*>(take(memory, rows * sizeof(double)));
      output[axis] = static_cast<double*>(take(memory, rows * sizeof(double)));
      check_cuda(cudaMemcpyAsync(input[axis], values[axis].data(), rows * sizeof(double),
                                 cudaMemcpyHostToDevice, stream),
                 "upload input");
      check_cuda(cudaMemsetAsync(output[axis], 0xff, rows * sizeof(double), stream),
                 "clear output");
    }
    status = static_cast<uint8_t*>(take(memory, rows));
    check_cuda(cudaMemsetAsync(status, 0xff, rows, stream), "clear status");
    check_cuda(cudaStreamSynchronize(stream), "upload columns");
  }
  ~Columns() {
    for (const Block& block : blocks_) free_block(block, stream_);
    check_cuda(cudaStreamSynchronize(stream_), "free columns");
  }
  Columns(const Columns&) = delete;
  Columns& operator=(const Columns&) = delete;

  cugeo_proj_transform_io io_2d() const {
    cugeo_proj_transform_io io{};
    io.abi_size = sizeof(io);
    io.x = contiguous(input[0], rows);
    io.y = contiguous(input[1], rows);
    io.out_x = contiguous(output[0], rows);
    io.out_y = contiguous(output[1], rows);
    io.status = contiguous_status(status, rows);
    return io;
  }

  // A two-dimensional route leaves z and out_z zero-initialized.
  cugeo_proj_transform_io_3d io_3d(bool three_dimensional) const {
    cugeo_proj_transform_io_3d io{};
    io.abi_size = sizeof(io);
    io.x = contiguous(input[0], rows);
    io.y = contiguous(input[1], rows);
    io.out_x = contiguous(output[0], rows);
    io.out_y = contiguous(output[1], rows);
    if (three_dimensional) {
      io.z = contiguous(input[2], rows);
      io.out_z = contiguous(output[2], rows);
    }
    io.status = contiguous_status(status, rows);
    return io;
  }

  // A projected height-zero profile: z is the canonical unused descriptor.
  cugeo_proj_geocentric_io_v1 io_geocentric() const {
    cugeo_proj_geocentric_io_v1 io{};
    io.abi_size = sizeof(io);
    io.x = contiguous(input[0], rows);
    io.y = contiguous(input[1], rows);
    io.z.abi_size = sizeof(io.z);
    io.out_x = contiguous(output[0], rows);
    io.out_y = contiguous(output[1], rows);
    io.out_z = contiguous(output[2], rows);
    io.status = contiguous_status(status, rows);
    return io;
  }

  // Output bytes of every axis followed by the statuses, read in order on the
  // columns' stream, which also orders pool reuse.
  std::vector<uint8_t> read() const {
    std::vector<uint8_t> bytes(rows * (3 * sizeof(double) + 1));
    for (int axis = 0; axis < 3; ++axis)
      check_cuda(cudaMemcpyAsync(bytes.data() + axis * rows * sizeof(double), output[axis],
                                 rows * sizeof(double), cudaMemcpyDeviceToHost, stream_),
                 "read output");
    check_cuda(cudaMemcpyAsync(bytes.data() + 3 * rows * sizeof(double), status, rows,
                               cudaMemcpyDeviceToHost, stream_),
               "read status");
    check_cuda(cudaStreamSynchronize(stream_), "complete the read");
    return bytes;
  }

 private:
  void* take(Memory memory, size_t bytes) {
    const Block block = allocate_block(memory, bytes, stream_);
    if (block.pointer == nullptr) fail("allocate columns", memory_name(memory));
    blocks_.push_back(block);
    return block.pointer;
  }

  cudaStream_t stream_;
  std::vector<Block> blocks_;
};

constexpr size_t kRows = 8;

// One prepared object and one workspace of an operation family.
class Case {
 public:
  virtual ~Case() = default;
  virtual const char* name() const = 0;
  // The prepared object only; outputs stay NULL on failure.
  virtual cugeo_proj_error_code prepare(CUcontext context,
                                        cugeo_proj_device_resource* resource) = 0;
  virtual cugeo_proj_error_code workspace() = 0;
  // Enqueue every row on `stream` and wait.
  virtual void execute(const Columns& columns, cudaStream_t stream) = 0;
  virtual void destroy() = 0;
  virtual std::vector<double> inputs(int axis) const = 0;
  // The workspace takes no device memory.
  virtual bool workspace_is_empty() const { return false; }
  // Preparation queries kernel attributes with cudaFuncGetAttributes.
  virtual bool preload_queries_attributes() const { return true; }

  cugeo_proj_error error = new_error();
};

template <typename Handle>
cugeo_proj_error_code require_no_output_on_failure(cugeo_proj_error_code result,
                                                   Handle* const& handle, const char* operation) {
  if (result != CUGEO_PROJ_SUCCESS && handle != nullptr)
    fail(operation, "a failed constructor left a non-NULL output");
  if (result == CUGEO_PROJ_SUCCESS && handle == nullptr)
    fail(operation, "a successful constructor returned NULL");
  return result;
}

class ProjectionCase final : public Case {
 public:
  ProjectionCase(uint32_t source, uint32_t target, size_t maximum_rows, const char* label,
                 std::vector<double> x, std::vector<double> y)
      : maximum_rows_(maximum_rows), label_(label), x_(std::move(x)), y_(std::move(y)) {
    cugeo_proj_plan_options options{sizeof(options), source, target, 2, 1, 0, 0, 0};
    check(cugeo_proj_plan_create(&options, 0, 0, nullptr,  &plan_, &error), error, "create plan");
  }
  ~ProjectionCase() override {
    destroy();
    cugeo_proj_plan_release(plan_);
  }
  const char* name() const override { return label_; }
  cugeo_proj_error_code prepare(CUcontext context,
                                cugeo_proj_device_resource* resource) override {
    prepared_ = sentinel<cugeo_proj_prepared>();
    return require_no_output_on_failure(
        cugeo_proj_prepare_cuda(plan_, reinterpret_cast<uintptr_t>(context), resource, 0, 0, nullptr,
                                &prepared_, &error),
        prepared_, "prepare projection");
  }
  cugeo_proj_error_code workspace() override {
    workspace_ = sentinel<cugeo_proj_workspace>();
    return require_no_output_on_failure(
        cugeo_proj_workspace_create_for_count(prepared_, maximum_rows_, 0, 0, nullptr,  &workspace_, &error),
        workspace_, "create projection workspace");
  }
  cugeo_proj_error_code workspace_for(size_t rows) {
    workspace_ = sentinel<cugeo_proj_workspace>();
    return require_no_output_on_failure(
        cugeo_proj_workspace_create_for_count(prepared_, rows, 0, 0, nullptr,  &workspace_, &error),
        workspace_, "create projection workspace");
  }
  void execute(const Columns& columns, cudaStream_t stream) override {
    const auto io = columns.io_2d();
    cugeo_proj_execution* execution = nullptr;
    check(cugeo_proj_enqueue(prepared_, workspace_, &io, reinterpret_cast<uintptr_t>(stream),
                             &execution, &error),
          error, "enqueue projection");
    check(cugeo_proj_execution_wait(execution, &error), error, "wait projection");
    cugeo_proj_execution_release(execution);
  }
  void destroy() override {
    cugeo_proj_workspace_release(workspace_);
    cugeo_proj_prepared_release(prepared_);
    workspace_ = nullptr;
    prepared_ = nullptr;
  }
  std::vector<double> inputs(int axis) const override {
    return axis == 0 ? x_ : axis == 1 ? y_ : std::vector<double>(x_.size(), 0.0);
  }
  bool workspace_is_empty() const override { return maximum_rows_ == 0 || !composed_; }
  bool preload_queries_attributes() const override { return false; }
  ProjectionCase& composed() {
    composed_ = true;
    return *this;
  }

 private:
  cugeo_proj_plan* plan_ = nullptr;
  cugeo_proj_prepared* prepared_ = nullptr;
  cugeo_proj_workspace* workspace_ = nullptr;
  size_t maximum_rows_;
  const char* label_;
  std::vector<double> x_, y_;
  bool composed_ = false;
};

class RouteCase final : public Case {
 public:
  RouteCase(cugeo_proj_resolution* resolution, bool three_dimensional, const char* label,
            std::vector<double> x, std::vector<double> y, std::vector<double> z)
      : resolution_(resolution),
        three_dimensional_(three_dimensional),
        label_(label),
        x_(std::move(x)),
        y_(std::move(y)),
        z_(std::move(z)) {}
  ~RouteCase() override {
    destroy();
    cugeo_proj_resolution_release(resolution_);
  }
  const char* name() const override { return label_; }
  cugeo_proj_error_code prepare(CUcontext context,
                                cugeo_proj_device_resource* resource) override {
    prepared_ = sentinel<cugeo_proj_route_prepared>();
    return require_no_output_on_failure(
        cugeo_proj_route_prepare_cuda(resolution_, CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY,
                                      reinterpret_cast<uintptr_t>(context), resource, 0, 0, nullptr,
                                      &prepared_, &error),
        prepared_, "prepare route");
  }
  cugeo_proj_error_code workspace() override {
    workspace_ = sentinel<cugeo_proj_route_workspace>();
    return require_no_output_on_failure(
        cugeo_proj_route_workspace_create(prepared_, kRows, 0, 0, nullptr,  &workspace_, &error), workspace_,
        "create route workspace");
  }
  void execute(const Columns& columns, cudaStream_t stream) override {
    const auto io = columns.io_3d(three_dimensional_);
    cugeo_proj_route_execution* execution = nullptr;
    check(cugeo_proj_route_enqueue(prepared_, workspace_, &io,
                                   reinterpret_cast<uintptr_t>(stream), &execution, &error),
          error, "enqueue route");
    check(cugeo_proj_route_execution_wait(execution, &error), error, "wait route");
    cugeo_proj_route_execution_release(execution);
  }
  void destroy() override {
    cugeo_proj_route_workspace_release(workspace_);
    cugeo_proj_route_prepared_release(prepared_);
    workspace_ = nullptr;
    prepared_ = nullptr;
  }
  std::vector<double> inputs(int axis) const override {
    return axis == 0 ? x_ : axis == 1 ? y_ : z_;
  }
  cugeo_proj_route_prepared* prepared() const { return prepared_; }

 private:
  cugeo_proj_resolution* resolution_;
  bool three_dimensional_;
  cugeo_proj_route_prepared* prepared_ = nullptr;
  cugeo_proj_route_workspace* workspace_ = nullptr;
  const char* label_;
  std::vector<double> x_, y_, z_;
};

class FrameCase final : public Case {
 public:
  FrameCase() {
    cugeo_proj_frame_plan_options options{sizeof(options),
                                          CUGEO_PROJ_FRAME_QATAR_GRID_TO_UTM39N,
                                          CUGEO_PROJ_HELMERT_FORWARD_V1,
                                          3,
                                          1,
                                          0,
                                          0,
                                          0};
    check(cugeo_proj_frame_plan_create(&options, &plan_, &error), error, "create frame plan");
  }
  ~FrameCase() override {
    destroy();
    cugeo_proj_frame_plan_release(plan_);
  }
  const char* name() const override { return "frame Qatar grid to UTM 39N"; }
  cugeo_proj_error_code prepare(CUcontext context,
                                cugeo_proj_device_resource* resource) override {
    prepared_ = sentinel<cugeo_proj_frame_prepared>();
    return require_no_output_on_failure(
        cugeo_proj_frame_prepare_cuda(plan_, reinterpret_cast<uintptr_t>(context), resource,
                                      &prepared_, &error),
        prepared_, "prepare frame");
  }
  cugeo_proj_error_code workspace() override {
    workspace_ = sentinel<cugeo_proj_frame_workspace>();
    return require_no_output_on_failure(
        cugeo_proj_frame_workspace_create_for_count(prepared_, kRows, &workspace_, &error),
        workspace_, "create frame workspace");
  }
  void execute(const Columns& columns, cudaStream_t stream) override {
    const auto io = columns.io_3d(true);
    cugeo_proj_frame_execution* execution = nullptr;
    check(cugeo_proj_frame_enqueue_3d(prepared_, workspace_, &io,
                                      reinterpret_cast<uintptr_t>(stream), &execution, &error),
          error, "enqueue frame");
    check(cugeo_proj_frame_execution_wait(execution, &error), error, "wait frame");
    cugeo_proj_frame_execution_release(execution);
  }
  void destroy() override {
    cugeo_proj_frame_workspace_release(workspace_);
    cugeo_proj_frame_prepared_release(prepared_);
    workspace_ = nullptr;
    prepared_ = nullptr;
  }
  std::vector<double> inputs(int axis) const override {
    std::vector<double> values;
    for (size_t row = 0; row < kRows; ++row)
      values.push_back(axis == 0   ? 200000.0 + 1250.0 * row
                       : axis == 1 ? 400000.0 + 1250.0 * row
                                   : 10.0 - 5.0 * row);
    return values;
  }

 private:
  cugeo_proj_frame_plan* plan_ = nullptr;
  cugeo_proj_frame_prepared* prepared_ = nullptr;
  cugeo_proj_frame_workspace* workspace_ = nullptr;
};

class GeocentricCase final : public Case {
 public:
  GeocentricCase() {
    cugeo_proj_geocentric_plan_options_v1 options{
        sizeof(options), CUGEO_PROJ_GEOCENTRIC_UTM31N_HEIGHT_ZERO_EPSG_9602_V1,
        CUGEO_PROJ_GEOCENTRIC_FORWARD_V1, 2, 1, 0, 0, 0};
    check(cugeo_proj_geocentric_plan_create_v1(&options, &plan_, &error), error,
          "create geocentric plan");
  }
  ~GeocentricCase() override { destroy(); }
  const char* name() const override { return "geocentric UTM 31N height zero"; }
  cugeo_proj_error_code prepare(CUcontext context,
                                cugeo_proj_device_resource* resource) override {
    prepared_ = sentinel<cugeo_proj_geocentric_prepared_v1>();
    return require_no_output_on_failure(
        cugeo_proj_geocentric_prepare_cuda(&plan_, reinterpret_cast<uintptr_t>(context),
                                           resource, &prepared_, &error),
        prepared_, "prepare geocentric");
  }
  cugeo_proj_error_code workspace() override {
    workspace_ = sentinel<cugeo_proj_geocentric_workspace_v1>();
    return require_no_output_on_failure(
        cugeo_proj_geocentric_workspace_create_for_count_v1(prepared_, kRows, &workspace_,
                                                            &error),
        workspace_, "create geocentric workspace");
  }
  void execute(const Columns& columns, cudaStream_t stream) override {
    const auto io = columns.io_geocentric();
    cugeo_proj_geocentric_execution_v1* execution = nullptr;
    check(cugeo_proj_geocentric_enqueue_v1(prepared_, workspace_, &io,
                                           reinterpret_cast<uintptr_t>(stream), &execution,
                                           &error),
          error, "enqueue geocentric");
    check(cugeo_proj_geocentric_execution_wait_v1(execution, &error), error,
          "wait geocentric");
    cugeo_proj_geocentric_execution_release_v1(execution);
  }
  void destroy() override {
    cugeo_proj_geocentric_workspace_release_v1(workspace_);
    cugeo_proj_geocentric_prepared_release_v1(prepared_);
    workspace_ = nullptr;
    prepared_ = nullptr;
  }
  std::vector<double> inputs(int axis) const override {
    std::vector<double> values;
    for (size_t row = 0; row < kRows; ++row)
      values.push_back(axis == 0   ? 450000.0 + 12500.0 * row
                       : axis == 1 ? 4500000.0 + 50000.0 * row
                                   : 0.0);
    return values;
  }

 private:
  cugeo_proj_geocentric_plan_v1 plan_{};
  cugeo_proj_geocentric_prepared_v1* prepared_ = nullptr;
  cugeo_proj_geocentric_workspace_v1* workspace_ = nullptr;
};

std::vector<double> ramp(double start, double step) {
  std::vector<double> values;
  for (size_t row = 0; row < kRows; ++row) values.push_back(start + step * row);
  return values;
}

cugeo_proj_resolution* resolve(const std::string& source, const std::string& target,
                               const std::string& directory) {
  const std::string request = "{\"source\":\"" + source + "\",\"target\":\"" + target +
                              "\",\"resource_directory\":\"" + directory + "\"}";
  cugeo_proj_error error = new_error();
  cugeo_proj_resolution* resolution = nullptr;
  check(cugeo_proj_resolution_create(request.c_str(), 0, 0, nullptr,  &resolution, &error), error,
        "resolve");
  return resolution;
}

std::vector<std::unique_ptr<Case>> make_cases(const std::string& directory) {
  std::vector<std::unique_ptr<Case>> cases;
  cases.push_back(std::make_unique<ProjectionCase>(4326, 32631, 0, "projection UTM 31N",
                                                   ramp(0.5, 0.5), ramp(40.0, 1.5)));
  auto composed = std::make_unique<ProjectionCase>(32631, 3857, kRows,
                                                   "composed projection UTM 31N to Web Mercator",
                                                   ramp(450000.0, 12500.0),
                                                   ramp(4500000.0, 50000.0));
  composed->composed();
  cases.push_back(std::move(composed));
  cases.push_back(std::make_unique<RouteCase>(
      resolve("EPSG:4326+5773", "EPSG:4979", directory), true, "vertical grid route",
      ramp(-1.75, 0.5), ramp(1.75, -0.5), ramp(100.0, 10.0)));
  cases.push_back(std::make_unique<RouteCase>(resolve("EPSG:4326", "EPSG:4269", directory),
                                              false, "row-choice route", ramp(-120.0, 6.0),
                                              ramp(30.0, 3.0), std::vector<double>(kRows)));
  cases.push_back(std::make_unique<FrameCase>());
  cases.push_back(std::make_unique<GeocentricCase>());
  return cases;
}

float grid_value(double longitude, double latitude) {
  return float(10.0 + 0.5 * longitude + 0.25 * latitude);
}

struct Phase {
  size_t prepare = 0;
  size_t workspace = 0;
};

// Build with `resource`, execute, and return the outputs. `phase` receives
// the allocation attempts of preparation and of workspace creation.
std::vector<uint8_t> build_and_execute(Case& item, CUcontext context,
                                       cugeo_proj_device_resource* resource, Counter* counter,
                                       cudaStream_t stream, Phase* phase,
                                       Memory io = Memory::Runtime) {
  const cugeo_proj_test::FailureScope scope(std::string("[") + item.name() + "]");
  const std::vector<double> values[3] = {item.inputs(0), item.inputs(1), item.inputs(2)};
  Columns columns(values, stream, io);
  const size_t before = counter == nullptr ? 0 : counter->attempts;
  check(item.prepare(context, resource), item.error, "prepare");
  const size_t prepared = counter == nullptr ? 0 : counter->attempts;
  check(item.workspace(), item.error, "workspace");
  const size_t created = counter == nullptr ? 0 : counter->attempts;
  if (phase != nullptr) *phase = Phase{prepared - before, created - prepared};
  const uint64_t mallocs = library_mallocs.load();
  item.execute(columns, stream);
  if (counter != nullptr && counter->attempts != created)
    fail("enqueue", "allocated from the device resource");
  if (library_mallocs.load() != mallocs) fail("enqueue", "called cudaMalloc");
  auto output = columns.read();
  item.destroy();
  return output;
}

void run_categories_and_outputs(const std::vector<std::unique_ptr<Case>>& cases,
                                CUcontext context, cudaStream_t stream) {
  Counter counter(context, stream);
  cugeo_proj_device_resource* resource = create_resource(counter);
  for (const auto& item : cases) {
    const uint64_t builtin_before = library_mallocs.load();
    const auto expected =
        build_and_execute(*item, context, nullptr, nullptr, stream, nullptr);
    const uint64_t builtin_mallocs = library_mallocs.load() - builtin_before;
    if (builtin_mallocs == 0)
      fail(item->name(), "the cudaMalloc counter saw no built-in allocation");

    counter.reset();
    Phase phase;
    const uint64_t mallocs = library_mallocs.load();
    const uint64_t frees = library_frees.load();
    const auto actual = build_and_execute(*item, context, resource, &counter, stream, &phase);
    if (library_mallocs.load() != mallocs || library_frees.load() != frees)
      fail(item->name(), "called cudaMalloc or cudaFree with a device resource");
    if (actual != expected) fail(item->name(), "outputs differ from the built-in allocator");
    if (phase.prepare == 0) fail(item->name(), "preparation took nothing from the resource");
    if ((phase.workspace == 0) != item->workspace_is_empty())
      fail(item->name(), "workspace allocations differ from its scratch contract");
    counter.require_balanced(item->name());
    std::printf("%s: built-in cudaMalloc %llu; resource prepare %zu, workspace %zu\n",
                item->name(), static_cast<unsigned long long>(builtin_mallocs), phase.prepare,
                phase.workspace);
  }
  cugeo_proj_device_resource_release(resource);
  if (counter.releases != 1) fail("release", "release callback count is not 1");
  counter.require_clean("categories");
}

void run_failure_at_each_allocation(const std::vector<std::unique_ptr<Case>>& cases,
                                    CUcontext context, cudaStream_t stream) {
  Counter counter(context, stream);
  cugeo_proj_device_resource* resource = create_resource(counter);
  size_t injected = 0;
  for (const auto& item : cases) {
    const cugeo_proj_test::FailureScope scope(std::string("[") + item->name() + "]");
    counter.reset();
    check(item->prepare(context, resource), item->error, "counted prepare");
    check(item->workspace(), item->error, "counted workspace");
    item->destroy();
    const size_t total = counter.attempts;
    counter.require_balanced("counted build");
    struct Failure {
      cugeo_proj_error_code returned;
      Counter::Supply supply;
      cugeo_proj_error_code expected;
    };
    const Failure failures[] = {
        {CUGEO_PROJ_OUT_OF_MEMORY, Counter::Supply::Memory, CUGEO_PROJ_OUT_OF_MEMORY},
        {CUGEO_PROJ_CUDA_ERROR, Counter::Supply::Memory, CUGEO_PROJ_CUDA_ERROR},
        {CUGEO_PROJ_INVALID_ARGUMENT, Counter::Supply::Memory, CUGEO_PROJ_CUDA_ERROR},
        {CUGEO_PROJ_BUFFER_ERROR, Counter::Supply::Memory, CUGEO_PROJ_CUDA_ERROR},
    };
    for (size_t index = 0; index < total; ++index) {
      for (const Failure& failure : failures) {
        counter.reset();
        counter.fail_at = static_cast<long>(index);
        counter.failure = failure.returned;
        cugeo_proj_error_code result = item->prepare(context, resource);
        if (result == CUGEO_PROJ_SUCCESS) result = item->workspace();
        expect(failure.expected, result, item->error,
               ("allocation " + std::to_string(index) + " fails").c_str());
        if (counter.attempts != index + 1)
          fail("failed construction", "allocated again after the failing allocation");
        item->destroy();
        counter.require_balanced("failed construction");
        ++injected;
      }
      counter.reset();
      check(item->prepare(context, resource), item->error, "prepare after a failure");
      check(item->workspace(), item->error, "workspace after a failure");
      item->destroy();
      counter.require_balanced("construction after a failure");
    }
    for (const Counter::Supply supply : {Counter::Supply::Null, Counter::Supply::Misaligned}) {
      counter.reset();
      counter.supply = supply;
      cugeo_proj_error_code result = item->prepare(context, resource);
      if (result == CUGEO_PROJ_SUCCESS) result = item->workspace();
      expect(CUGEO_PROJ_CUDA_ERROR, result, item->error,
             supply == Counter::Supply::Null ? "allocate success with NULL"
                                             : "allocate success with a misaligned pointer");
      if (counter.attempts != 1) fail("bad supply", "allocated again after a bad supply");
      item->destroy();
      counter.require_balanced("bad supply");
    }
  }
  cugeo_proj_device_resource_release(resource);
  if (counter.releases != 1) fail("release", "release callback count is not 1");
  counter.require_clean("failure injection");
  std::printf("failure injection: %zu failing allocations, each typed and balanced\n",
              injected);
}

void run_option_validation(CUcontext context, CUcontext other, cudaStream_t stream,
                           cudaStream_t other_stream) {
  Counter counter(context, stream);
  const auto valid = options_for(counter);
  struct Malformed {
    const char* label;
    std::function<void(cugeo_proj_device_resource_options&)> change;
  };
  const Malformed malformed[] = {
      {"short abi_size", [](auto& options) { options.abi_size -= 1; }},
      {"zero abi_size", [](auto& options) { options.abi_size = 0; }},
      {"nonzero reserved", [](auto& options) { options.reserved = 1; }},
      {"NULL allocate", [](auto& options) { options.allocate = nullptr; }},
      {"NULL deallocate", [](auto& options) { options.deallocate = nullptr; }},
      {"zero context", [](auto& options) { options.cuda_context = 0; }},
      {"NULL stream", [](auto& options) { options.stream = 0; }},
      {"legacy stream", [](auto& options) { options.stream = uintptr_t{0x1}; }},
      {"per-thread stream", [](auto& options) { options.stream = uintptr_t{0x2}; }},
      {"stream of another context",
       [&](auto& options) { options.stream = reinterpret_cast<uintptr_t>(other_stream); }},
      {"context of another stream",
       [&](auto& options) { options.cuda_context = reinterpret_cast<uintptr_t>(other); }},
  };
  for (const Malformed& item : malformed) {
    auto options = valid;
    item.change(options);
    cugeo_proj_error error = new_error();
    cugeo_proj_device_resource* resource = sentinel<cugeo_proj_device_resource>();
    expect(CUGEO_PROJ_INVALID_ARGUMENT,
           cugeo_proj_device_resource_create(&options, 0, 0, nullptr,  &resource, &error), error, item.label);
    if (resource != nullptr) fail(item.label, "a failed create left a non-NULL output");
  }
  cugeo_proj_error error = new_error();
  cugeo_proj_device_resource* resource = sentinel<cugeo_proj_device_resource>();
  expect(CUGEO_PROJ_INVALID_ARGUMENT,
         cugeo_proj_device_resource_create(nullptr, 0, 0, nullptr,  &resource, &error), error, "NULL options");
  if (resource != nullptr) fail("NULL options", "a failed create left a non-NULL output");
  expect(CUGEO_PROJ_INVALID_ARGUMENT, cugeo_proj_device_resource_create(&valid, 0, 0, nullptr,  nullptr, &error),
         error, "NULL output");
  if (counter.attempts != 0 || counter.releases != 0)
    fail("failed create", "called a resource callback");

  auto without_release = valid;
  without_release.release = nullptr;
  check(cugeo_proj_device_resource_create(&without_release, 0, 0, nullptr,  &resource, &error), error,
        "create without release");
  cugeo_proj_device_resource_release(resource);
  cugeo_proj_device_resource_release(nullptr);
  if (counter.attempts != 0 || counter.releases != 0)
    fail("resource without release", "called a resource callback");
}

void run_context_and_capture(const std::vector<std::unique_ptr<Case>>& cases,
                             CUcontext context, CUcontext other, cudaStream_t stream,
                             cudaStream_t other_stream) {
  check_driver(cuCtxSetCurrent(other), "make the second context current");
  Counter foreign(other, other_stream);
  cugeo_proj_device_resource* foreign_resource = create_resource(foreign);
  check_driver(cuCtxSetCurrent(context), "make the first context current");

  cudaStream_t capturing = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&capturing, cudaStreamNonBlocking), "create stream");
  Counter captured(context, capturing);
  cugeo_proj_device_resource* captured_resource = create_resource(captured);

  for (const auto& item : cases) {
    const cugeo_proj_test::FailureScope scope(std::string("[") + item->name() + "]");
    expect(CUGEO_PROJ_INVALID_ARGUMENT, item->prepare(context, foreign_resource), item->error,
           "prepare with a resource of another context");

    check_cuda(cudaStreamBeginCapture(capturing, cudaStreamCaptureModeGlobal), "begin capture");
    const cugeo_proj_error_code result = item->prepare(context, captured_resource);
    cudaGraph_t graph = nullptr;
    check_cuda(cudaStreamEndCapture(capturing, &graph), "end capture");
    check_cuda(cudaGraphDestroy(graph), "destroy graph");
    expect(CUGEO_PROJ_CAPTURE_ERROR, result, item->error,
           "prepare with a resource whose stream is capturing");

    check(item->prepare(context, captured_resource), item->error, "prepare before capture");
    check_cuda(cudaStreamBeginCapture(capturing, cudaStreamCaptureModeGlobal), "begin capture");
    const cugeo_proj_error_code workspace = item->workspace();
    check_cuda(cudaStreamEndCapture(capturing, &graph), "end capture");
    check_cuda(cudaGraphDestroy(graph), "destroy graph");
    expect(CUGEO_PROJ_CAPTURE_ERROR, workspace, item->error,
           "workspace with a resource whose stream is capturing");
    item->destroy();
  }
  if (foreign.attempts != 0) fail("foreign context", "allocated before refusing");
  captured.require_balanced("capture");
  cugeo_proj_device_resource_release(captured_resource);
  check_driver(cuCtxSetCurrent(other), "make the second context current");
  cugeo_proj_device_resource_release(foreign_resource);
  check_driver(cuCtxSetCurrent(context), "make the first context current");
  if (foreign.releases != 1 || captured.releases != 1)
    fail("context and capture", "release callback count is not 1");
  foreign.require_clean("foreign context");
  check_cuda(cudaStreamDestroy(capturing), "destroy stream");
}

void run_lifetime_and_sharing(const std::string& directory, CUcontext context,
                              cudaStream_t stream) {
  Counter first(context, stream);
  Counter second(context, stream);
  cugeo_proj_device_resource* first_resource = create_resource(first);
  cugeo_proj_device_resource* second_resource = create_resource(second);

  // Prepared objects and workspaces retain the resource.
  ProjectionCase composed(32631, 3857, kRows, "retained composed projection",
                          ramp(450000.0, 12500.0), ramp(4500000.0, 50000.0));
  composed.composed();
  check(composed.prepare(context, first_resource), composed.error, "prepare");
  check(composed.workspace(), composed.error, "workspace");
  cugeo_proj_device_resource_release(first_resource);
  if (first.releases != 0) fail("retention", "released while a prepared object holds it");
  const std::vector<double> values[3] = {composed.inputs(0), composed.inputs(1),
                                         composed.inputs(2)};
  {
    Columns columns(values, stream);
    composed.execute(columns, stream);
  }
  composed.destroy();
  if (first.releases != 1) fail("retention", "not released after the last user");
  first.require_balanced("retention");

  // Routes on one resource share a grid upload; another resource uploads its
  // own; a lease keeps the shared grid and the resource alive.
  first.reset();
  Counter shared(context, stream);
  cugeo_proj_device_resource* shared_resource = create_resource(shared);
  RouteCase a(resolve("EPSG:4326+5773", "EPSG:4979", directory), true, "shared grid route A",
              ramp(-1.75, 0.5), ramp(1.75, -0.5), ramp(100.0, 10.0));
  RouteCase b(resolve("EPSG:4326+5773", "EPSG:4979", directory), true, "shared grid route B",
              ramp(-1.75, 0.5), ramp(1.75, -0.5), ramp(100.0, 10.0));
  RouteCase c(resolve("EPSG:4326+5773", "EPSG:4979", directory), true, "shared grid route C",
              ramp(-1.75, 0.5), ramp(1.75, -0.5), ramp(100.0, 10.0));
  check(a.prepare(context, shared_resource), a.error, "prepare route A");
  const size_t alone = shared.allocations;
  check(b.prepare(context, shared_resource), b.error, "prepare route B");
  const size_t together = shared.allocations - alone;
  if (together != alone - 1)
    fail("grid sharing", ("a second route on one resource allocated " +
                          std::to_string(together) + " of " + std::to_string(alone))
                             .c_str());
  check(c.prepare(context, second_resource), c.error, "prepare route C");
  if (second.allocations != alone) fail("grid sharing", "a second resource shared a grid");

  cugeo_proj_device_route_view_v1 view{};
  view.abi_size = sizeof(view);
  cugeo_proj_device_route_lease_v1* lease = nullptr;
  cugeo_proj_error error = new_error();
  check(cugeo_proj_experimental_device_route_lease_v1(a.prepared(), &view, &lease, &error),
        error, "lease route A");
  cugeo_proj_device_resource_release(shared_resource);
  a.destroy();
  b.destroy();
  if (shared.releases != 0 || shared.live_count() == 0)
    fail("lease", "the lease did not keep the shared grid and resource");
  cugeo_proj_experimental_device_route_lease_release_v1(lease);
  if (shared.releases != 1) fail("lease", "not released after the lease");
  shared.require_balanced("shared grid");

  c.destroy();
  cugeo_proj_device_resource_release(second_resource);
  if (second.releases != 1) fail("second resource", "not released");
  second.require_balanced("second resource");
  std::printf("grid sharing: one route %zu allocations, a second on the same resource %zu\n",
              alone, together);
}

// cudaMalloc reports cudaErrorMemoryAllocation; the thread stays usable.
void run_builtin_exhaustion(CUcontext context, cudaStream_t stream) {
  ProjectionCase composed(32631, 3857, kRows, "built-in exhaustion", ramp(450000.0, 12500.0),
                          ramp(4500000.0, 50000.0));
  composed.composed();
  check(composed.prepare(context, nullptr), composed.error, "prepare");
  expect(CUGEO_PROJ_OUT_OF_MEMORY, composed.workspace_for(size_t{1} << 42), composed.error,
         "built-in workspace beyond device memory");
  check(composed.workspace(), composed.error, "workspace after exhaustion");
  const std::vector<double> values[3] = {composed.inputs(0), composed.inputs(1),
                                         composed.inputs(2)};
  Columns columns(values, stream);
  composed.execute(columns, stream);
  composed.destroy();
}

__global__ void occupy_kernel(unsigned long long nanoseconds) {
  unsigned long long start = 0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  for (;;) {
    unsigned long long now = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    if (now - start >= nanoseconds) break;
  }
}

// Keeps `stream` busy for longer than any constructor takes, so that only a
// synchronization inside the constructor drains it.
void occupy(cudaStream_t stream) {
  occupy_kernel<<<1, 1, 0, stream>>>(400ull * 1000 * 1000);
  check_cuda(cudaGetLastError(), "launch the occupying kernel");
}

void require_ordered(cudaStream_t stream, bool allocated, const char* constructor) {
  const cudaError_t state = cudaStreamQuery(stream);
  if (state != cudaSuccess && state != cudaErrorNotReady)
    check_cuda(state, "query the resource stream");
  if (allocated && state != cudaSuccess)
    fail(constructor, "returned resource memory before the resource stream completed it");
  check_cuda(cudaStreamSynchronize(stream), "drain the resource stream");
}

// The resource allocates in order on its stream while that stream is busy;
// every case then enqueues on another stream. Under compute-sanitizer
// memcheck, whose stream-ordered race tracking is on by default, a use before
// the allocation completes is also reported.
void run_cross_stream_ordering(const std::vector<std::unique_ptr<Case>>& cases,
                               CUcontext context, cudaStream_t stream) {
  cudaStream_t enqueue_stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&enqueue_stream, cudaStreamNonBlocking),
             "create the enqueue stream");
  Counter counter(context, stream);
  cugeo_proj_device_resource* resource = create_resource(counter);
  for (const auto& item : cases) {
    const cugeo_proj_test::FailureScope scope(std::string("[") + item->name() + "]");
    const auto expected =
        build_and_execute(*item, context, nullptr, nullptr, enqueue_stream, nullptr);
    const std::vector<double> values[3] = {item->inputs(0), item->inputs(1), item->inputs(2)};
    Columns columns(values, enqueue_stream);
    counter.reset();
    occupy(stream);
    check(item->prepare(context, resource), item->error, "prepare");
    const size_t prepared = counter.attempts;
    require_ordered(stream, prepared != 0, "preparation");
    occupy(stream);
    check(item->workspace(), item->error, "workspace");
    require_ordered(stream, counter.attempts != prepared, "workspace creation");
    item->execute(columns, enqueue_stream);
    if (columns.read() != expected)
      fail("enqueue on another stream", "outputs differ from the built-in allocator");
    item->destroy();
    counter.require_balanced("cross-stream");
  }
  cugeo_proj_device_resource_release(resource);
  check_cuda(cudaStreamSynchronize(stream), "drain the resource stream");
  if (counter.releases != 1) fail("release", "release callback count is not 1");
  check_cuda(cudaStreamDestroy(enqueue_stream), "destroy the enqueue stream");
}

// Memory that no context owns serves as resource memory and as caller IO
// buffers: each case runs with a resource drawn from, and columns in, each
// such memory, and with the built-in allocator and columns in it; outputs
// match the built-in allocator with cudaMalloc columns.
void run_pool_and_vmm_memory(const std::vector<std::unique_ptr<Case>>& cases,
                             CUcontext context, cudaStream_t stream) {
  CUdevice device = 0;
  check_driver(cuCtxGetDevice(&device), "device of the current context");
  cudaMemPoolProps properties{};
  properties.allocType = cudaMemAllocationTypePinned;
  properties.location.type = cudaMemLocationTypeDevice;
  properties.location.id = device;
  check_cuda(cudaMemPoolCreate(&created_pool, &properties), "create a memory pool");
  for (const Memory memory : {Memory::DefaultPool, Memory::CreatedPool, Memory::Vmm}) {
    const Block probe = allocate_block(memory, 1024, stream);
    if (probe.pointer == nullptr) fail("allocate", memory_name(memory));
    CUcontext owner = reinterpret_cast<CUcontext>(uintptr_t{0x10});
    check_driver(cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT,
                                       reinterpret_cast<CUdeviceptr>(probe.pointer)),
                 "pointer context");
    free_block(probe, stream);
    check_cuda(cudaStreamSynchronize(stream), "free the probe block");
    if (owner != nullptr)
      fail(memory_name(memory), "memory reports an owning context; the case tests nothing");

    Counter counter(context, stream, memory);
    cugeo_proj_device_resource* resource = create_resource(counter);
    for (const auto& item : cases) {
      const std::string label = std::string(item->name()) + " with " + memory_name(memory);
      const auto expected = build_and_execute(*item, context, nullptr, nullptr, stream, nullptr);
      counter.reset();
      if (build_and_execute(*item, context, resource, &counter, stream, nullptr, memory) !=
          expected)
        fail(label.c_str(), "outputs with resource memory and columns differ");
      if (counter.allocations == 0) fail(label.c_str(), "took nothing from the resource");
      counter.require_balanced(label);
      if (build_and_execute(*item, context, nullptr, nullptr, stream, nullptr, memory) !=
          expected)
        fail(label.c_str(), "outputs with built-in memory and these columns differ");
    }
    cugeo_proj_device_resource_release(resource);
    if (counter.releases != 1) fail(memory_name(memory), "release callback count is not 1");
    std::printf("%s: every case runs with resource memory and columns in it\n",
                memory_name(memory));
  }
  check_cuda(cudaStreamSynchronize(stream), "drain before destroying the pool");
  check_cuda(cudaMemPoolDestroy(created_pool), "destroy the memory pool");
  created_pool = nullptr;
}

// Each preparation that preloads kernels with cudaFuncGetAttributes reports
// an exhausted preload as OUT_OF_MEMORY, with or without a resource.
void run_preload_exhaustion(const std::vector<std::unique_ptr<Case>>& cases,
                            CUcontext context, cudaStream_t stream) {
  Counter counter(context, stream);
  cugeo_proj_device_resource* resource = create_resource(counter);
  size_t probed = 0;
  for (const auto& item : cases) {
    const cugeo_proj_test::FailureScope scope(std::string("[") + item->name() + "]");
    for (cugeo_proj_device_resource* used : {resource, static_cast<cugeo_proj_device_resource*>(nullptr)}) {
      counter.reset();
      exhaust_next_func_attributes = true;
      const cugeo_proj_error_code result = item->prepare(context, used);
      const bool probe = !exhaust_next_func_attributes.exchange(false);
      if (probe != item->preload_queries_attributes())
        fail("preload probe", probe ? "an unexpected cudaFuncGetAttributes call failed"
                                    : "preparation never queried kernel attributes");
      if (probe) {
        expect(CUGEO_PROJ_OUT_OF_MEMORY, result, item->error, "exhausted kernel preload");
        ++probed;
      } else {
        check(result, item->error, "prepare without a preload probe");
      }
      item->destroy();
      counter.require_balanced("exhausted kernel preload");
    }
  }
  cugeo_proj_device_resource_release(resource);
  if (counter.releases != 1) fail("release", "release callback count is not 1");
  std::printf("preload exhaustion: %zu preparations typed OUT_OF_MEMORY\n", probed);
}

void run_status_conversion() {
  static_assert(cudaErrorInvalidValue == 1 && cudaErrorMemoryAllocation == 2 &&
                cudaErrorIllegalAddress == 700 && cudaErrorLaunchOutOfResources == 701);
  static_assert(CUDA_ERROR_INVALID_VALUE == 1 && CUDA_ERROR_OUT_OF_MEMORY == 2 &&
                CUDA_ERROR_ILLEGAL_ADDRESS == 700 && CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES == 701);
  struct Row {
    int code;
    cugeo_proj_error_code expected;
  };
  const Row rows[] = {{0, CUGEO_PROJ_SUCCESS},
                      {1, CUGEO_PROJ_CUDA_ERROR},
                      {2, CUGEO_PROJ_OUT_OF_MEMORY},
                      {700, CUGEO_PROJ_CUDA_ERROR},
                      {701, CUGEO_PROJ_CUDA_ERROR}};
  for (const Row& row : rows) {
    if (row.code == 0) continue;
    if (cugeo_proj_runtime_error_code(static_cast<cudaError_t>(row.code)) != row.expected)
      fail("runtime status conversion", std::to_string(row.code).c_str());
    if (cugeo_proj_driver_error_code(static_cast<CUresult>(row.code)) != row.expected)
      fail("driver status conversion", std::to_string(row.code).c_str());
  }
  if (cugeo_proj_native_error_code(CUGEO_PROJ_NATIVE_OK) != CUGEO_PROJ_SUCCESS ||
      cugeo_proj_native_error_code(CUGEO_PROJ_NATIVE_OUT_OF_MEMORY) != CUGEO_PROJ_OUT_OF_MEMORY ||
      cugeo_proj_native_error_code(CUGEO_PROJ_NATIVE_FAILED) != CUGEO_PROJ_CUDA_ERROR ||
      cugeo_proj_native_cuda_error_code(CUGEO_PROJ_NATIVE_INVALID) != CUGEO_PROJ_CUDA_ERROR ||
      cugeo_proj_native_cuda_error_code(CUGEO_PROJ_NATIVE_CAPTURE) != CUGEO_PROJ_CUDA_ERROR)
    fail("native status conversion", "a status maps to the wrong public code");
}

}  // namespace

int main() {
  const cugeo_proj_test::FailureScope scope("Device resource runtime failure:");
  run_status_conversion();
  CUdevice device = 0;
  CUcontext context = nullptr;
  if (!cugeo_proj_test::open_primary_context(&device, &context)) return 77;
  CUcontext other = nullptr;
  check_driver(cuCtxCreate(&other, nullptr, 0, device), "create a second context");
  cudaStream_t other_stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&other_stream, cudaStreamNonBlocking),
             "create a stream of the second context");
  check_driver(cuCtxSetCurrent(context), "make the first context current");
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

  const std::string directory = cugeo_proj_test::temporary_directory("device-resource");
  cugeo_proj_test::write_grid(directory + "/us_nga_egm96_15.tif", {-2.0, 2.0, 1.0, 5, 5},
                              grid_value);
  {
    const auto cases = make_cases(directory);
    run_categories_and_outputs(cases, context, stream);
    run_failure_at_each_allocation(cases, context, stream);
    run_option_validation(context, other, stream, other_stream);
    run_context_and_capture(cases, context, other, stream, other_stream);
    run_cross_stream_ordering(cases, context, stream);
    run_preload_exhaustion(cases, context, stream);
    run_pool_and_vmm_memory(cases, context, stream);
  }
  run_lifetime_and_sharing(directory, context, stream);
  if (cuda_api_error_probe("built-in workspace beyond device memory"))
    run_builtin_exhaustion(context, stream);
  cugeo_proj_test::remove_directory(directory);

  check_cuda(cudaStreamDestroy(stream), "destroy stream");
  check_driver(cuCtxSetCurrent(other), "make the second context current");
  check_cuda(cudaStreamDestroy(other_stream), "destroy stream of the second context");
  check_driver(cuCtxSetCurrent(context), "make the first context current");
  check_driver(cuCtxDestroy(other), "destroy the second context");
  cuDevicePrimaryCtxRelease(device);
  std::puts(
      "PASS: device resources supply every projection, route, frame and geocentric "
      "allocation with no cudaMalloc, outputs match the built-in allocator, each "
      "allocation failure is typed and balanced, malformed options, foreign contexts and "
      "capture are refused before allocation, retention, grid sharing, leases and "
      "release ordering hold, resource memory is complete before enqueue on another "
      "stream, exhausted kernel preloads are OUT_OF_MEMORY, and pool and VMM memory serve "
      "as resource memory and caller buffers");
  return 0;
}
