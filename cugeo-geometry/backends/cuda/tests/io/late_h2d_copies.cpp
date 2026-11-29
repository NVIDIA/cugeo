// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Interpose H2D writes without adding synchronization: CUDA calls permitted
// to return before DMA completes must still do so. Preserve source-read
// ordering; unordered sources are staged at the call, ordered ones after
// the delay on their stream. Unsupported H2D entry points abort with 71.
//
// CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_PROOF counts delayed main-executable writes; internal
// CUDA writes cannot certify interposition. Forwarded shim copies have
// separate origin counters checked by RunLateH2d.cmake.
//
// Pinned staging lives until process exit: cudaFreeHost would synchronize
// and hide the missing dependencies this adversary must expose.
#include "cugeo_geometry_cuda_test_support/interposer.hpp"

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <link.h>
#include <unistd.h>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

#define LATE_H2D_ENTRIES(X)                                                                                       \
    X(cudaMemcpy) X(cudaMemcpyAsync) X(cudaMemcpy2D) X(cudaMemcpy2DAsync) X(cudaMemcpy3D) X(cudaMemcpy3DAsync)    \
    X(cudaMemcpyToArray) X(cudaMemcpyToArrayAsync) X(cudaMemcpy2DToArray) X(cudaMemcpy2DToArrayAsync)            \
    X(cudaMemcpyToSymbol) X(cudaMemcpyToSymbolAsync) X(cudaMemcpyBatchAsync) X(cudaMemcpyWithAttributesAsync)     \
    X(cudaMemset) X(cudaMemsetAsync) X(cudaMemset2D) X(cudaMemset2DAsync) X(cudaMemset3D) X(cudaMemset3DAsync)    \
    X(cuMemcpy) X(cuMemcpyAsync) X(cuMemcpyHtoD_v2) X(cuMemcpyHtoDAsync_v2) X(cuMemcpyHtoA_v2)                    \
    X(cuMemcpyHtoAAsync_v2) X(cuMemcpy2D_v2) X(cuMemcpy2DUnaligned_v2) X(cuMemcpy2DAsync_v2) X(cuMemcpy3D_v2)     \
    X(cuMemcpy3DAsync_v2) X(cuMemcpyBatchAsync_v2) X(cuMemcpyWithAttributesAsync) X(cuMemsetD8_v2)                \
    X(cuMemsetD16_v2) X(cuMemsetD32_v2) X(cuMemsetD8Async) X(cuMemsetD16Async) X(cuMemsetD32Async)               \
    X(cuMemsetD2D8_v2) X(cuMemsetD2D16_v2) X(cuMemsetD2D32_v2) X(cuMemsetD2D8Async) X(cuMemsetD2D16Async)         \
    X(cuMemsetD2D32Async)

// Refuse entry points whose direction cannot be determined without ABI signatures.
#define LATE_H2D_REFUSED(X)                                                                                       \
    X(cudaMemcpy_ptds) X(cudaMemcpyAsync_ptsz) X(cudaMemcpy2D_ptds) X(cudaMemcpy2DAsync_ptsz) X(cudaMemcpy3D_ptds) \
    X(cudaMemcpy3DAsync_ptsz) X(cudaMemcpy3DBatchAsync_ptsz) X(cudaMemcpy3DPeer_ptds)                             \
    X(cudaMemcpy3DPeerAsync_ptsz) X(cudaMemcpy3DWithAttributesAsync_ptsz) X(cudaMemcpyBatchAsync_ptsz)            \
    X(cudaMemcpyToArray_ptds) X(cudaMemcpyToArrayAsync_ptsz) X(cudaMemcpy2DToArray_ptds)                          \
    X(cudaMemcpy2DToArrayAsync_ptsz) X(cudaMemcpyToSymbol_ptds) X(cudaMemcpyToSymbolAsync_ptsz)                   \
    X(cudaMemcpyWithAttributesAsync_ptsz) X(cudaMemset_ptds) X(cudaMemsetAsync_ptsz) X(cudaMemset2D_ptds)         \
    X(cudaMemset2DAsync_ptsz) X(cudaMemset3D_ptds) X(cudaMemset3DAsync_ptsz) X(cuMemcpy_ptds)                     \
    X(cuMemcpyAsync_ptsz) X(cuMemcpyHtoD_v2_ptds) X(cuMemcpyHtoDAsync_v2_ptsz) X(cuMemcpyHtoA_v2_ptds)            \
    X(cuMemcpyHtoAAsync_v2_ptsz) X(cuMemcpy2D_v2_ptds) X(cuMemcpy2DUnaligned_v2_ptds) X(cuMemcpy2DAsync_v2_ptsz)  \
    X(cuMemcpy3D_v2_ptds) X(cuMemcpy3DAsync_v2_ptsz) X(cuMemcpyBatchAsync_v2_ptsz) X(cuMemcpyBatchAsync_ptsz)     \
    X(cuMemcpy3DBatchAsync_v2_ptsz) X(cuMemcpy3DBatchAsync_ptsz) X(cuMemcpyWithAttributesAsync_ptsz)              \
    X(cuMemcpy3DWithAttributesAsync_ptsz) X(cuMemcpy3DPeer_ptds) X(cuMemcpy3DPeerAsync_ptsz)                      \
    X(cuMemsetD8_v2_ptds) X(cuMemsetD16_v2_ptds) X(cuMemsetD32_v2_ptds) X(cuMemsetD8Async_ptsz)                   \
    X(cuMemsetD16Async_ptsz) X(cuMemsetD32Async_ptsz) X(cuMemsetD2D8_v2_ptds) X(cuMemsetD2D16_v2_ptds)            \
    X(cuMemsetD2D32_v2_ptds) X(cuMemsetD2D8Async_ptsz) X(cuMemsetD2D16Async_ptsz) X(cuMemsetD2D32Async_ptsz)      \
    X(cuMemcpyHtoD) X(cuMemcpyHtoDAsync) X(cuMemcpyHtoA) X(cuMemcpyHtoAAsync) X(cuMemcpy2D) X(cuMemcpy2DUnaligned) \
    X(cuMemcpy2DAsync) X(cuMemcpy3D) X(cuMemcpy3DAsync) X(cuMemcpyBatchAsync) X(cuMemcpy3DBatchAsync)             \
    X(cuMemsetD8) X(cuMemsetD16) X(cuMemsetD32) X(cuMemsetD2D8) X(cuMemsetD2D16) X(cuMemsetD2D32)              \
    X(cuGetProcAddress) X(cuGetProcAddress_v2_ptsz)

namespace {
using cugeo::geometry::cuda::test_support::next_symbol;
enum Entry : unsigned {
#define LATE_H2D_ENUM(name) name##_entry,
    LATE_H2D_ENTRIES(LATE_H2D_ENUM)
#undef LATE_H2D_ENUM
        entry_count
};
const char* const entry_names[] = {
#define LATE_H2D_NAME(name) #name,
    LATE_H2D_ENTRIES(LATE_H2D_NAME)
#undef LATE_H2D_NAME
};

std::atomic<unsigned long> intercepted[entry_count];
std::atomic<unsigned long> delayed[entry_count];
std::atomic<unsigned long> delayed_from_executable[entry_count];
std::atomic<bool> called{false};
thread_local const void* caller = nullptr;

constexpr int origin_capacity = 4;
std::mutex origins;
const char* origin_names[origin_capacity] = {};
std::atomic<unsigned long> forwarded_intercepted[origin_capacity];
std::atomic<unsigned long> forwarded_delayed[origin_capacity];

// Writes are attributed to the main executable when the interposed call
// returns into one of its loaded segments: copies the SDK or the CUDA runtime
// make on their own do not prove that the test's writes were delayed.
struct Segment { std::uintptr_t begin, end; };
bool from_executable(const void* address) {
    static const std::vector<Segment> segments = [] {
        std::vector<Segment> found;
        dl_iterate_phdr(
            [](dl_phdr_info* info, size_t, void* out) {
                auto& list = *static_cast<std::vector<Segment>*>(out);
                for (int header = 0; header < info->dlpi_phnum; ++header) {
                    const auto& segment = info->dlpi_phdr[header];
                    if (segment.p_type != PT_LOAD) continue;
                    const std::uintptr_t begin = info->dlpi_addr + segment.p_vaddr;
                    list.push_back({begin, begin + segment.p_memsz});
                }
                return 1;
            },
            &found);
        return found;
    }();
    const auto value = reinterpret_cast<std::uintptr_t>(address);
    for (const auto& segment : segments)
        if (value >= segment.begin && value < segment.end) return true;
    return false;
}

struct Proof {
    ~Proof() {
        const char* path = std::getenv("CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_PROOF");
        if (!path || !called.load()) return;
        FILE* file = std::fopen(path, "w");
        if (!file) return;
        unsigned long total = 0;
        for (const auto& count : delayed_from_executable) total += count.load();
        std::fprintf(file, "delayed %lu\n", total);
        for (unsigned entry = 0; entry < entry_count; ++entry)
            if (intercepted[entry].load() != 0)
                std::fprintf(file, "%s %lu %lu %lu\n", entry_names[entry], intercepted[entry].load(),
                             delayed[entry].load(), delayed_from_executable[entry].load());
        const std::lock_guard<std::mutex> lock(origins);
        for (int origin = 0; origin < origin_capacity && origin_names[origin]; ++origin)
            std::fprintf(file, "forwarded %s %lu %lu\n", origin_names[origin], forwarded_intercepted[origin].load(),
                         forwarded_delayed[origin].load());
        std::fclose(file);
    }
} proof;

[[noreturn]] void refuse(const char* entry) {
    std::fprintf(stderr, "late_h2d_copies: %s carries a write this library cannot delay\n", entry);
    _exit(71);
}

// Opens every interposer: records the return address, which must be read in
// the interposer's own frame, and resolves the next definition.
#define REAL(name)                                    \
    called.store(true, std::memory_order_relaxed);    \
    caller = __builtin_return_address(0);             \
    static const auto real = next_symbol<decltype(&name)>(#name)

unsigned delay_us() {
    static const unsigned delay = [] {
        const char* value = std::getenv("CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_US");
        return value ? unsigned(std::strtoul(value, nullptr, 10)) : 2000u;
    }();
    return delay;
}
// A pageable source whose copy requests stream-ordered source access is read
// by the delay's host function, in stream order, not at the call.
struct Snapshot {
    void* staged;
    const void* source;
    size_t bytes;
};
using Snapshots = std::vector<Snapshot>;
// A forwarded copy has the index of its origin; any other has origin -1.
struct Late {
    Entry entry;
    int origin;
    bool from_executable;
    Snapshots snapshots;
};
void CUDA_CB late_host(void* data) {
    const std::unique_ptr<Late> late(static_cast<Late*>(data));
    if (late->origin >= 0) {
        ++forwarded_delayed[late->origin];
    } else {
        ++delayed[late->entry];
        if (late->from_executable) ++delayed_from_executable[late->entry];
    }
    usleep(delay_us());
    for (const auto& snapshot : late->snapshots) std::memcpy(snapshot.staged, snapshot.source, snapshot.bytes);
}
Late* late(Entry entry, Snapshots snapshots) {
    ++intercepted[entry];
    return new Late{entry, -1, from_executable(caller), std::move(snapshots)};
}
cudaError_t launch(Late* pending, cudaStream_t stream) {
    const cudaError_t status = cudaLaunchHostFunc(stream, late_host, pending);
    if (status != cudaSuccess) delete pending;
    return status;
}
cudaError_t delay(Entry entry, cudaStream_t stream, Snapshots snapshots = {}) {
    return launch(late(entry, std::move(snapshots)), stream);
}
CUresult delay_driver(Entry entry, CUstream stream, Snapshots snapshots = {}) {
    Late* pending = late(entry, std::move(snapshots));
    const CUresult status = cuLaunchHostFunc(stream, late_host, pending);
    if (status != CUDA_SUCCESS) delete pending;
    return status;
}

// Classifies through the driver, which keeps no per-thread error state, so a
// caller's pending runtime error survives. Before any context is current on
// the thread the runtime classifies, and only when no error is pending.
enum class Side { other, pageable, pinned, device };
Side side(const void* pointer) {
    if (!pointer) return Side::other;
    unsigned type = 0;
    const auto address = reinterpret_cast<CUdeviceptr>(pointer);
    const CUresult status = cuPointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, address);
    if (status == CUDA_ERROR_INVALID_VALUE) return Side::pageable;
    if (status == CUDA_SUCCESS) {
        int managed = 0;
        if (cuPointerGetAttribute(&managed, CU_POINTER_ATTRIBUTE_IS_MANAGED, address) == CUDA_SUCCESS && managed)
            return Side::device;
        if (type == CU_MEMORYTYPE_HOST) return Side::pinned;
        if (type == CU_MEMORYTYPE_DEVICE) return Side::device;
        return Side::other;
    }
    if (status != CUDA_ERROR_INVALID_CONTEXT && status != CUDA_ERROR_NOT_INITIALIZED) return Side::other;
    if (cudaPeekAtLastError() != cudaSuccess) return Side::other;
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, pointer) != cudaSuccess) {
        cudaGetLastError();
        return Side::other;
    }
    switch (attributes.type) {
        case cudaMemoryTypeUnregistered: return Side::pageable;
        case cudaMemoryTypeHost: return Side::pinned;
        case cudaMemoryTypeDevice:
        case cudaMemoryTypeManaged: return Side::device;
    }
    return Side::other;
}
Side side(CUdeviceptr pointer) { return side(reinterpret_cast<const void*>(pointer)); }
bool host(Side value) { return value == Side::pageable || value == Side::pinned; }

// The source side of a runtime copy that writes device memory from host
// memory, otherwise Side::other.
Side host_to_device(const void* destination, const void* source, cudaMemcpyKind kind) {
    if (kind != cudaMemcpyHostToDevice && kind != cudaMemcpyDefault) return Side::other;
    const Side from = side(source);
    if (!host(from)) return Side::other;
    if (kind == cudaMemcpyDefault && destination && side(destination) != Side::device) return Side::other;
    return from;
}
Side host_to_device(CUdeviceptr destination, CUdeviceptr source) {
    const Side from = side(source);
    return host(from) && side(destination) == Side::device ? from : Side::other;
}

// The index of the attributes of copy `copy` in a batch, where attributes[k]
// applies from indices[k] up to indices[k + 1]; `count` when none applies.
size_t batch_attribute(const size_t* indices, size_t count, size_t copy) {
    size_t found = count;
    for (size_t index = 0; index < count && indices[index] <= copy; ++index) found = index;
    return found;
}
void* pinned(size_t bytes) {
    void* staged = nullptr;
    return cudaHostAlloc(&staged, bytes ? bytes : 1, cudaHostAllocPortable) == cudaSuccess ? staged : nullptr;
}
// Copies `slices` slices of `rows` rows of `row_bytes` bytes into tightly
// packed pinned memory; nullptr when the allocation fails.
void* stage(const void* base, size_t row_bytes, size_t rows = 1, size_t row_pitch = 0, size_t slices = 1,
            size_t slice_pitch = 0) {
    void* staged = pinned(row_bytes * rows * slices);
    if (!staged) return nullptr;
    for (size_t slice = 0; slice < slices; ++slice)
        for (size_t row = 0; row < rows; ++row)
            std::memcpy(static_cast<char*>(staged) + (slice * rows + row) * row_bytes,
                        static_cast<const char*>(base) + slice * slice_pitch + row * row_pitch, row_bytes);
    return staged;
}

// Stage unordered source reads before queueing the delay; otherwise the
// driver may wait for that delay inside the copy call.
const void* attributed_source(const void* source, size_t bytes, Side from, bool ordered, Snapshots& later) {
    if (!ordered) return stage(source, bytes);
    if (from == Side::pinned) return source;
    void* staged = pinned(bytes);
    if (staged) later.push_back({staged, source, bytes});
    return staged;
}
// The attributes for the real copy: each one whose copies all read staged
// sources is switched to stream order.
template <class Attributes, class Order>
std::vector<Attributes> staged_attributes(const Attributes* attributes, size_t count, const std::vector<bool>& staged,
                                          Order stream) {
    std::vector<Attributes> result(attributes, attributes + count);
    for (size_t index = 0; index < count; ++index)
        if (staged[index]) result[index].srcAccessOrder = stream;
    return result;
}

cudaError_t late_copy(Entry entry, void* destination, const void* source, size_t bytes, Side from,
                      cudaStream_t stream) {
    static const auto async = next_symbol<decltype(&cudaMemcpyAsync)>("cudaMemcpyAsync");
    if (from == Side::pageable && !(source = stage(source, bytes))) return cudaErrorMemoryAllocation;
    if (const auto status = delay(entry, stream)) return status;
    return async(destination, source, bytes, cudaMemcpyHostToDevice, stream);
}
cudaError_t late_copy_2d(Entry entry, void* destination, size_t destination_pitch, const void* source,
                         size_t source_pitch, size_t width, size_t height, Side from, cudaStream_t stream) {
    static const auto async = next_symbol<decltype(&cudaMemcpy2DAsync)>("cudaMemcpy2DAsync");
    if (from == Side::pageable) {
        if (!(source = stage(source, width, height, source_pitch))) return cudaErrorMemoryAllocation;
        source_pitch = width;
    }
    if (const auto status = delay(entry, stream)) return status;
    return async(destination, destination_pitch, source, source_pitch, width, height, cudaMemcpyHostToDevice, stream);
}
Side host_to_device(const cudaMemcpy3DParms& copy) {
    if (copy.srcArray) return Side::other;
    return host_to_device(copy.dstArray ? nullptr : copy.dstPtr.ptr, copy.srcPtr.ptr, copy.kind);
}
cudaError_t late_copy_3d(Entry entry, cudaMemcpy3DParms copy, Side from, cudaStream_t stream) {
    static const auto async = next_symbol<decltype(&cudaMemcpy3DAsync)>("cudaMemcpy3DAsync");
    copy.kind = cudaMemcpyHostToDevice;
    if (from == Side::pageable) {
        size_t element = 1;
        if (copy.dstArray) {
            cudaChannelFormatDesc format{};
            cudaExtent extent{};
            unsigned flags = 0;
            if (const auto status = cudaArrayGetInfo(&format, &extent, &flags, copy.dstArray)) return status;
            element = size_t(format.x + format.y + format.z + format.w) / 8;
        }
        const size_t row = copy.extent.width * element;
        const size_t rows = copy.extent.height ? copy.extent.height : 1;
        const size_t slices = copy.extent.depth ? copy.extent.depth : 1;
        const cudaPitchedPtr& source = copy.srcPtr;
        const char* base = static_cast<const char*>(source.ptr) + copy.srcPos.z * source.pitch * source.ysize +
                           copy.srcPos.y * source.pitch + copy.srcPos.x;
        void* staged = stage(base, row, rows, source.pitch, slices, source.pitch * source.ysize);
        if (!staged) return cudaErrorMemoryAllocation;
        copy.srcPtr = cudaPitchedPtr{staged, row, row, rows};
        copy.srcPos = cudaPos{0, 0, 0};
    }
    if (const auto status = delay(entry, stream)) return status;
    return async(&copy, stream);
}

template <class Copy> Side driver_source(const Copy& copy) {
    if (copy.srcMemoryType == CU_MEMORYTYPE_HOST) return side(copy.srcHost) == Side::pinned ? Side::pinned : Side::pageable;
    if (copy.srcMemoryType == CU_MEMORYTYPE_UNIFIED && host(side(copy.srcDevice))) return side(copy.srcDevice);
    return Side::other;
}
template <class Copy> Side driver_host_to_device(const Copy& copy) {
    const Side from = driver_source(copy);
    if (!host(from)) return Side::other;
    if (copy.dstMemoryType == CU_MEMORYTYPE_DEVICE || copy.dstMemoryType == CU_MEMORYTYPE_ARRAY) return from;
    if (copy.dstMemoryType == CU_MEMORYTYPE_UNIFIED && side(copy.dstDevice) == Side::device) return from;
    return Side::other;
}
template <class Copy> const char* driver_source_pointer(const Copy& copy) {
    return copy.srcMemoryType == CU_MEMORYTYPE_HOST ? static_cast<const char*>(copy.srcHost)
                                                    : reinterpret_cast<const char*>(copy.srcDevice);
}
CUresult late_copy_2d_driver(Entry entry, CUDA_MEMCPY2D copy, Side from, CUstream stream) {
    static const auto async = next_symbol<decltype(&cuMemcpy2DAsync_v2)>("cuMemcpy2DAsync_v2");
    if (from == Side::pageable) {
        const char* base = driver_source_pointer(copy) + copy.srcY * copy.srcPitch + copy.srcXInBytes;
        void* staged = stage(base, copy.WidthInBytes, copy.Height, copy.srcPitch);
        if (!staged) return CUDA_ERROR_OUT_OF_MEMORY;
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = staged;
        copy.srcDevice = 0;
        copy.srcXInBytes = copy.srcY = 0;
        copy.srcPitch = copy.WidthInBytes;
    }
    if (const auto status = delay_driver(entry, stream)) return status;
    return async(&copy, stream);
}
CUresult late_copy_3d_driver(Entry entry, CUDA_MEMCPY3D copy, Side from, CUstream stream) {
    static const auto async = next_symbol<decltype(&cuMemcpy3DAsync_v2)>("cuMemcpy3DAsync_v2");
    if (from == Side::pageable) {
        const size_t slice_pitch = copy.srcHeight * copy.srcPitch;
        const char* base = driver_source_pointer(copy) + copy.srcZ * slice_pitch + copy.srcY * copy.srcPitch +
                           copy.srcXInBytes;
        void* staged = stage(base, copy.WidthInBytes, copy.Height, copy.srcPitch, copy.Depth ? copy.Depth : 1,
                             slice_pitch);
        if (!staged) return CUDA_ERROR_OUT_OF_MEMORY;
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = staged;
        copy.srcDevice = 0;
        copy.srcXInBytes = copy.srcY = copy.srcZ = copy.srcLOD = 0;
        copy.srcPitch = copy.WidthInBytes;
        copy.srcHeight = copy.Height;
    }
    if (const auto status = delay_driver(entry, stream)) return status;
    return async(&copy, stream);
}

// The index of `name` among the origins, registered on first use.
int origin_index(const char* name) {
    const std::lock_guard<std::mutex> lock(origins);
    for (int origin = 0; origin < origin_capacity; ++origin) {
        if (!origin_names[origin]) {
            origin_names[origin] = strdup(name);
            return origin;
        }
        if (!std::strcmp(origin_names[origin], name)) return origin;
    }
    std::fprintf(stderr, "late_h2d_copies: forwarded copies name more than %d origins\n", origin_capacity);
    _exit(71);
}

template <class Operand, class Type>
bool pointer_host_to_device(const Operand& source, const Operand& destination, Type pointer) {
    if (source.type != pointer || !host(side(source.op.ptr.ptr))) return false;
    return destination.type != pointer || side(destination.op.ptr.ptr) == Side::device;
}
}  // namespace

extern "C" {

cudaError_t cudaMemcpy(void* destination, const void* source, size_t bytes, cudaMemcpyKind kind) {
    REAL(cudaMemcpy);
    if (!bytes || host_to_device(destination, source, kind) != Side::pageable)
        return real(destination, source, bytes, kind);
    return late_copy(cudaMemcpy_entry, destination, source, bytes, Side::pageable, cudaStreamLegacy);
}
cudaError_t cudaMemcpyAsync(void* destination, const void* source, size_t bytes, cudaMemcpyKind kind,
                            cudaStream_t stream) {
    REAL(cudaMemcpyAsync);
    const Side from = bytes ? host_to_device(destination, source, kind) : Side::other;
    if (!host(from)) return real(destination, source, bytes, kind, stream);
    return late_copy(cudaMemcpyAsync_entry, destination, source, bytes, from, stream);
}
cudaError_t cudaMemcpy2D(void* destination, size_t destination_pitch, const void* source, size_t source_pitch,
                         size_t width, size_t height, cudaMemcpyKind kind) {
    REAL(cudaMemcpy2D);
    if (!width || !height || host_to_device(destination, source, kind) != Side::pageable)
        return real(destination, destination_pitch, source, source_pitch, width, height, kind);
    return late_copy_2d(cudaMemcpy2D_entry, destination, destination_pitch, source, source_pitch, width, height,
                        Side::pageable, cudaStreamLegacy);
}
cudaError_t cudaMemcpy2DAsync(void* destination, size_t destination_pitch, const void* source, size_t source_pitch,
                              size_t width, size_t height, cudaMemcpyKind kind, cudaStream_t stream) {
    REAL(cudaMemcpy2DAsync);
    const Side from = width && height ? host_to_device(destination, source, kind) : Side::other;
    if (!host(from)) return real(destination, destination_pitch, source, source_pitch, width, height, kind, stream);
    return late_copy_2d(cudaMemcpy2DAsync_entry, destination, destination_pitch, source, source_pitch, width, height,
                        from, stream);
}
cudaError_t cudaMemcpy3D(const cudaMemcpy3DParms* copy) {
    REAL(cudaMemcpy3D);
    if (!copy || host_to_device(*copy) != Side::pageable) return real(copy);
    return late_copy_3d(cudaMemcpy3D_entry, *copy, Side::pageable, cudaStreamLegacy);
}
cudaError_t cudaMemcpy3DAsync(const cudaMemcpy3DParms* copy, cudaStream_t stream) {
    REAL(cudaMemcpy3DAsync);
    const Side from = copy ? host_to_device(*copy) : Side::other;
    if (!host(from)) return real(copy, stream);
    return late_copy_3d(cudaMemcpy3DAsync_entry, *copy, from, stream);
}
cudaError_t cudaMemcpyToArrayAsync(cudaArray_t destination, size_t column, size_t row, const void* source,
                                   size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    REAL(cudaMemcpyToArrayAsync);
    const Side from = bytes ? host_to_device(nullptr, source, kind) : Side::other;
    if (!host(from)) return real(destination, column, row, source, bytes, kind, stream);
    if (from == Side::pageable && !(source = stage(source, bytes))) return cudaErrorMemoryAllocation;
    if (const auto status = delay(cudaMemcpyToArrayAsync_entry, stream)) return status;
    return real(destination, column, row, source, bytes, cudaMemcpyHostToDevice, stream);
}
cudaError_t cudaMemcpyToArray(cudaArray_t destination, size_t column, size_t row, const void* source, size_t bytes,
                              cudaMemcpyKind kind) {
    REAL(cudaMemcpyToArray);
    static const auto async = next_symbol<decltype(&cudaMemcpyToArrayAsync)>("cudaMemcpyToArrayAsync");
    if (!bytes || host_to_device(nullptr, source, kind) != Side::pageable)
        return real(destination, column, row, source, bytes, kind);
    if (!(source = stage(source, bytes))) return cudaErrorMemoryAllocation;
    if (const auto status = delay(cudaMemcpyToArray_entry, cudaStreamLegacy)) return status;
    return async(destination, column, row, source, bytes, cudaMemcpyHostToDevice, cudaStreamLegacy);
}
cudaError_t cudaMemcpy2DToArrayAsync(cudaArray_t destination, size_t column, size_t row, const void* source,
                                     size_t source_pitch, size_t width, size_t height, cudaMemcpyKind kind,
                                     cudaStream_t stream) {
    REAL(cudaMemcpy2DToArrayAsync);
    const Side from = width && height ? host_to_device(nullptr, source, kind) : Side::other;
    if (!host(from)) return real(destination, column, row, source, source_pitch, width, height, kind, stream);
    if (from == Side::pageable) {
        if (!(source = stage(source, width, height, source_pitch))) return cudaErrorMemoryAllocation;
        source_pitch = width;
    }
    if (const auto status = delay(cudaMemcpy2DToArrayAsync_entry, stream)) return status;
    return real(destination, column, row, source, source_pitch, width, height, cudaMemcpyHostToDevice, stream);
}
cudaError_t cudaMemcpy2DToArray(cudaArray_t destination, size_t column, size_t row, const void* source,
                                size_t source_pitch, size_t width, size_t height, cudaMemcpyKind kind) {
    REAL(cudaMemcpy2DToArray);
    static const auto async = next_symbol<decltype(&cudaMemcpy2DToArrayAsync)>("cudaMemcpy2DToArrayAsync");
    if (!width || !height || host_to_device(nullptr, source, kind) != Side::pageable)
        return real(destination, column, row, source, source_pitch, width, height, kind);
    if (!(source = stage(source, width, height, source_pitch))) return cudaErrorMemoryAllocation;
    if (const auto status = delay(cudaMemcpy2DToArray_entry, cudaStreamLegacy)) return status;
    return async(destination, column, row, source, width, width, height, cudaMemcpyHostToDevice, cudaStreamLegacy);
}
cudaError_t cudaMemcpyToSymbolAsync(const void* symbol, const void* source, size_t bytes, size_t offset,
                                    cudaMemcpyKind kind, cudaStream_t stream) {
    REAL(cudaMemcpyToSymbolAsync);
    const Side from = bytes ? host_to_device(nullptr, source, kind) : Side::other;
    if (!host(from)) return real(symbol, source, bytes, offset, kind, stream);
    if (from == Side::pageable && !(source = stage(source, bytes))) return cudaErrorMemoryAllocation;
    if (const auto status = delay(cudaMemcpyToSymbolAsync_entry, stream)) return status;
    return real(symbol, source, bytes, offset, cudaMemcpyHostToDevice, stream);
}
cudaError_t cudaMemcpyToSymbol(const void* symbol, const void* source, size_t bytes, size_t offset,
                               cudaMemcpyKind kind) {
    REAL(cudaMemcpyToSymbol);
    static const auto async = next_symbol<decltype(&cudaMemcpyToSymbolAsync)>("cudaMemcpyToSymbolAsync");
    if (!bytes || host_to_device(nullptr, source, kind) != Side::pageable)
        return real(symbol, source, bytes, offset, kind);
    if (!(source = stage(source, bytes))) return cudaErrorMemoryAllocation;
    if (const auto status = delay(cudaMemcpyToSymbol_entry, cudaStreamLegacy)) return status;
    return async(symbol, source, bytes, offset, cudaMemcpyHostToDevice, cudaStreamLegacy);
}
cudaError_t cudaMemcpyBatchAsync(void* const* destinations, const void* const* sources, const size_t* sizes,
                                 size_t count, cudaMemcpyAttributes* attributes, size_t* attribute_indices,
                                 size_t attribute_count, cudaStream_t stream) {
    REAL(cudaMemcpyBatchAsync);
    std::vector<const void*> copy_sources(sources, sources + count);
    std::vector<bool> staged(attribute_count + 1, true);
    Snapshots later;
    bool late = false;
    for (size_t copy = 0; copy < count; ++copy) {
        const size_t attribute = batch_attribute(attribute_indices, attribute_count, copy);
        const Side from = sizes[copy] ? host_to_device(destinations[copy], sources[copy], cudaMemcpyDefault) : Side::other;
        const bool ordered = attribute < attribute_count && attributes[attribute].srcAccessOrder == cudaMemcpySrcAccessOrderStream;
        if (!host(from) || (ordered && from == Side::pinned)) staged[attribute] = false;
        if (!host(from)) continue;
        late = true;
        if (!(copy_sources[copy] = attributed_source(sources[copy], sizes[copy], from, ordered, later)))
            return cudaErrorMemoryAllocation;
    }
    if (!late) return real(destinations, sources, sizes, count, attributes, attribute_indices, attribute_count, stream);
    auto ordered = staged_attributes(attributes, attribute_count, staged, cudaMemcpySrcAccessOrderStream);
    if (const auto status = delay(cudaMemcpyBatchAsync_entry, stream, std::move(later))) return status;
    return real(destinations, copy_sources.data(), sizes, count, ordered.data(), attribute_indices, attribute_count,
                stream);
}
cudaError_t cudaMemcpyWithAttributesAsync(void* destination, const void* source, size_t bytes,
                                          cudaMemcpyAttributes* attributes, cudaStream_t stream) {
    REAL(cudaMemcpyWithAttributesAsync);
    const Side from = bytes && attributes ? host_to_device(destination, source, cudaMemcpyDefault) : Side::other;
    if (!host(from)) return real(destination, source, bytes, attributes, stream);
    const bool ordered = attributes->srcAccessOrder == cudaMemcpySrcAccessOrderStream;
    Snapshots later;
    if (!(source = attributed_source(source, bytes, from, ordered, later))) return cudaErrorMemoryAllocation;
    auto copy_attributes = staged_attributes(attributes, 1, {!(ordered && from == Side::pinned)},
                                             cudaMemcpySrcAccessOrderStream);
    if (const auto status = delay(cudaMemcpyWithAttributesAsync_entry, stream, std::move(later))) return status;
    return real(destination, source, bytes, copy_attributes.data(), stream);
}
cudaError_t cudaMemcpy3DBatchAsync(size_t count, cudaMemcpy3DBatchOp* copies, unsigned long long flags,
                                   cudaStream_t stream) {
    REAL(cudaMemcpy3DBatchAsync);
    for (size_t copy = 0; copy < count; ++copy)
        if (pointer_host_to_device(copies[copy].src, copies[copy].dst, cudaMemcpyOperandTypePointer)) refuse("cudaMemcpy3DBatchAsync");
    return real(count, copies, flags, stream);
}
cudaError_t cudaMemcpy3DWithAttributesAsync(cudaMemcpy3DBatchOp* copy, unsigned long long flags, cudaStream_t stream) {
    REAL(cudaMemcpy3DWithAttributesAsync);
    if (copy && pointer_host_to_device(copy->src, copy->dst, cudaMemcpyOperandTypePointer)) refuse("cudaMemcpy3DWithAttributesAsync");
    return real(copy, flags, stream);
}
cudaError_t cudaMemcpy3DPeer(const cudaMemcpy3DPeerParms* copy) {
    REAL(cudaMemcpy3DPeer);
    if (copy && !copy->srcArray && host(side(copy->srcPtr.ptr))) refuse("cudaMemcpy3DPeer");
    return real(copy);
}
cudaError_t cudaMemcpy3DPeerAsync(const cudaMemcpy3DPeerParms* copy, cudaStream_t stream) {
    REAL(cudaMemcpy3DPeerAsync);
    if (copy && !copy->srcArray && host(side(copy->srcPtr.ptr))) refuse("cudaMemcpy3DPeerAsync");
    return real(copy, stream);
}

cudaError_t cudaMemsetAsync(void* destination, int value, size_t bytes, cudaStream_t stream) {
    REAL(cudaMemsetAsync);
    if (bytes && side(destination) == Side::device)
        if (const auto status = delay(cudaMemsetAsync_entry, stream)) return status;
    return real(destination, value, bytes, stream);
}
cudaError_t cudaMemset(void* destination, int value, size_t bytes) {
    REAL(cudaMemset);
    static const auto async = next_symbol<decltype(&cudaMemsetAsync)>("cudaMemsetAsync");
    if (!bytes || side(destination) != Side::device) return real(destination, value, bytes);
    if (const auto status = delay(cudaMemset_entry, cudaStreamLegacy)) return status;
    return async(destination, value, bytes, cudaStreamLegacy);
}
cudaError_t cudaMemset2DAsync(void* destination, size_t pitch, int value, size_t width, size_t height,
                              cudaStream_t stream) {
    REAL(cudaMemset2DAsync);
    if (width && height && side(destination) == Side::device)
        if (const auto status = delay(cudaMemset2DAsync_entry, stream)) return status;
    return real(destination, pitch, value, width, height, stream);
}
cudaError_t cudaMemset2D(void* destination, size_t pitch, int value, size_t width, size_t height) {
    REAL(cudaMemset2D);
    static const auto async = next_symbol<decltype(&cudaMemset2DAsync)>("cudaMemset2DAsync");
    if (!width || !height || side(destination) != Side::device) return real(destination, pitch, value, width, height);
    if (const auto status = delay(cudaMemset2D_entry, cudaStreamLegacy)) return status;
    return async(destination, pitch, value, width, height, cudaStreamLegacy);
}
cudaError_t cudaMemset3DAsync(cudaPitchedPtr destination, int value, cudaExtent extent, cudaStream_t stream) {
    REAL(cudaMemset3DAsync);
    if (extent.width && side(destination.ptr) == Side::device)
        if (const auto status = delay(cudaMemset3DAsync_entry, stream)) return status;
    return real(destination, value, extent, stream);
}
cudaError_t cudaMemset3D(cudaPitchedPtr destination, int value, cudaExtent extent) {
    REAL(cudaMemset3D);
    static const auto async = next_symbol<decltype(&cudaMemset3DAsync)>("cudaMemset3DAsync");
    if (!extent.width || side(destination.ptr) != Side::device) return real(destination, value, extent);
    if (const auto status = delay(cudaMemset3D_entry, cudaStreamLegacy)) return status;
    return async(destination, value, extent, cudaStreamLegacy);
}

CUresult cuMemcpyAsync(CUdeviceptr destination, CUdeviceptr source, size_t bytes, CUstream stream) {
    REAL(cuMemcpyAsync);
    const Side from = bytes ? host_to_device(destination, source) : Side::other;
    if (!host(from)) return real(destination, source, bytes, stream);
    if (from == Side::pageable) {
        void* staged = stage(reinterpret_cast<const void*>(source), bytes);
        if (!staged) return CUDA_ERROR_OUT_OF_MEMORY;
        source = reinterpret_cast<CUdeviceptr>(staged);
    }
    if (const auto status = delay_driver(cuMemcpyAsync_entry, stream)) return status;
    return real(destination, source, bytes, stream);
}
CUresult cuMemcpy(CUdeviceptr destination, CUdeviceptr source, size_t bytes) {
    REAL(cuMemcpy);
    static const auto async = next_symbol<decltype(&cuMemcpyAsync)>("cuMemcpyAsync");
    if (!bytes || host_to_device(destination, source) != Side::pageable) return real(destination, source, bytes);
    void* staged = stage(reinterpret_cast<const void*>(source), bytes);
    if (!staged) return CUDA_ERROR_OUT_OF_MEMORY;
    if (const auto status = delay_driver(cuMemcpy_entry, CU_STREAM_LEGACY)) return status;
    return async(destination, reinterpret_cast<CUdeviceptr>(staged), bytes, CU_STREAM_LEGACY);
}
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr destination, const void* source, size_t bytes, CUstream stream) {
    REAL(cuMemcpyHtoDAsync_v2);
    const Side from = bytes ? side(source) : Side::other;
    if (!host(from)) return real(destination, source, bytes, stream);
    if (from == Side::pageable && !(source = stage(source, bytes))) return CUDA_ERROR_OUT_OF_MEMORY;
    if (const auto status = delay_driver(cuMemcpyHtoDAsync_v2_entry, stream)) return status;
    return real(destination, source, bytes, stream);
}
CUresult cuMemcpyHtoD_v2(CUdeviceptr destination, const void* source, size_t bytes) {
    REAL(cuMemcpyHtoD_v2);
    static const auto async = next_symbol<decltype(&cuMemcpyHtoDAsync_v2)>("cuMemcpyHtoDAsync_v2");
    if (!bytes || side(source) != Side::pageable) return real(destination, source, bytes);
    if (!(source = stage(source, bytes))) return CUDA_ERROR_OUT_OF_MEMORY;
    if (const auto status = delay_driver(cuMemcpyHtoD_v2_entry, CU_STREAM_LEGACY)) return status;
    return async(destination, source, bytes, CU_STREAM_LEGACY);
}
CUresult cuMemcpyHtoAAsync_v2(CUarray destination, size_t offset, const void* source, size_t bytes, CUstream stream) {
    REAL(cuMemcpyHtoAAsync_v2);
    const Side from = bytes ? side(source) : Side::other;
    if (!host(from)) return real(destination, offset, source, bytes, stream);
    if (from == Side::pageable && !(source = stage(source, bytes))) return CUDA_ERROR_OUT_OF_MEMORY;
    if (const auto status = delay_driver(cuMemcpyHtoAAsync_v2_entry, stream)) return status;
    return real(destination, offset, source, bytes, stream);
}
CUresult cuMemcpyHtoA_v2(CUarray destination, size_t offset, const void* source, size_t bytes) {
    REAL(cuMemcpyHtoA_v2);
    static const auto async = next_symbol<decltype(&cuMemcpyHtoAAsync_v2)>("cuMemcpyHtoAAsync_v2");
    if (!bytes || side(source) != Side::pageable) return real(destination, offset, source, bytes);
    if (!(source = stage(source, bytes))) return CUDA_ERROR_OUT_OF_MEMORY;
    if (const auto status = delay_driver(cuMemcpyHtoA_v2_entry, CU_STREAM_LEGACY)) return status;
    return async(destination, offset, source, bytes, CU_STREAM_LEGACY);
}
CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D* copy) {
    REAL(cuMemcpy2D_v2);
    if (!copy || !copy->WidthInBytes || !copy->Height || driver_host_to_device(*copy) != Side::pageable)
        return real(copy);
    return late_copy_2d_driver(cuMemcpy2D_v2_entry, *copy, Side::pageable, CU_STREAM_LEGACY);
}
CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* copy) {
    REAL(cuMemcpy2DUnaligned_v2);
    if (!copy || !copy->WidthInBytes || !copy->Height || driver_host_to_device(*copy) != Side::pageable)
        return real(copy);
    return late_copy_2d_driver(cuMemcpy2DUnaligned_v2_entry, *copy, Side::pageable, CU_STREAM_LEGACY);
}
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D* copy, CUstream stream) {
    REAL(cuMemcpy2DAsync_v2);
    const Side from = copy && copy->WidthInBytes && copy->Height ? driver_host_to_device(*copy) : Side::other;
    if (!host(from)) return real(copy, stream);
    return late_copy_2d_driver(cuMemcpy2DAsync_v2_entry, *copy, from, stream);
}
CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D* copy) {
    REAL(cuMemcpy3D_v2);
    if (!copy || !copy->WidthInBytes || driver_host_to_device(*copy) != Side::pageable) return real(copy);
    return late_copy_3d_driver(cuMemcpy3D_v2_entry, *copy, Side::pageable, CU_STREAM_LEGACY);
}
CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D* copy, CUstream stream) {
    REAL(cuMemcpy3DAsync_v2);
    const Side from = copy && copy->WidthInBytes ? driver_host_to_device(*copy) : Side::other;
    if (!host(from)) return real(copy, stream);
    return late_copy_3d_driver(cuMemcpy3DAsync_v2_entry, *copy, from, stream);
}
CUresult cuMemcpyBatchAsync_v2(CUdeviceptr* destinations, CUdeviceptr* sources, size_t* sizes, size_t count,
                               CUmemcpyAttributes* attributes, size_t* attribute_indices, size_t attribute_count,
                               CUstream stream) {
    REAL(cuMemcpyBatchAsync_v2);
    std::vector<CUdeviceptr> copy_sources(sources, sources + count);
    std::vector<bool> staged(attribute_count + 1, true);
    Snapshots later;
    bool late = false;
    for (size_t copy = 0; copy < count; ++copy) {
        const size_t attribute = batch_attribute(attribute_indices, attribute_count, copy);
        const Side from = sizes[copy] ? host_to_device(destinations[copy], sources[copy]) : Side::other;
        const bool ordered = attribute < attribute_count && attributes[attribute].srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
        if (!host(from) || (ordered && from == Side::pinned)) staged[attribute] = false;
        if (!host(from)) continue;
        late = true;
        const void* source = attributed_source(reinterpret_cast<const void*>(sources[copy]), sizes[copy], from, ordered, later);
        if (!source) return CUDA_ERROR_OUT_OF_MEMORY;
        copy_sources[copy] = reinterpret_cast<CUdeviceptr>(source);
    }
    if (!late) return real(destinations, sources, sizes, count, attributes, attribute_indices, attribute_count, stream);
    auto ordered = staged_attributes(attributes, attribute_count, staged, CU_MEMCPY_SRC_ACCESS_ORDER_STREAM);
    if (const auto status = delay_driver(cuMemcpyBatchAsync_v2_entry, stream, std::move(later))) return status;
    return real(destinations, copy_sources.data(), sizes, count, ordered.data(), attribute_indices, attribute_count,
                stream);
}
CUresult cuMemcpyWithAttributesAsync(CUdeviceptr destination, CUdeviceptr source, size_t bytes,
                                     CUmemcpyAttributes* attributes, CUstream stream) {
    REAL(cuMemcpyWithAttributesAsync);
    const Side from = bytes && attributes ? host_to_device(destination, source) : Side::other;
    if (!host(from)) return real(destination, source, bytes, attributes, stream);
    const bool ordered = attributes->srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    Snapshots later;
    const void* staged = attributed_source(reinterpret_cast<const void*>(source), bytes, from, ordered, later);
    if (!staged) return CUDA_ERROR_OUT_OF_MEMORY;
    auto copy_attributes = staged_attributes(attributes, 1, {!(ordered && from == Side::pinned)},
                                             CU_MEMCPY_SRC_ACCESS_ORDER_STREAM);
    if (const auto status = delay_driver(cuMemcpyWithAttributesAsync_entry, stream, std::move(later))) return status;
    return real(destination, reinterpret_cast<CUdeviceptr>(staged), bytes, copy_attributes.data(), stream);
}
CUresult cuMemcpy3DBatchAsync_v2(size_t count, CUDA_MEMCPY3D_BATCH_OP* copies, unsigned long long flags,
                                 CUstream stream) {
    REAL(cuMemcpy3DBatchAsync_v2);
    for (size_t copy = 0; copy < count; ++copy)
        if (pointer_host_to_device(copies[copy].src, copies[copy].dst, CU_MEMCPY_OPERAND_TYPE_POINTER)) refuse("cuMemcpy3DBatchAsync_v2");
    return real(count, copies, flags, stream);
}
CUresult cuMemcpy3DWithAttributesAsync(CUDA_MEMCPY3D_BATCH_OP* copy, unsigned long long flags, CUstream stream) {
    REAL(cuMemcpy3DWithAttributesAsync);
    if (copy && pointer_host_to_device(copy->src, copy->dst, CU_MEMCPY_OPERAND_TYPE_POINTER)) refuse("cuMemcpy3DWithAttributesAsync");
    return real(copy, flags, stream);
}
CUresult cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER* copy) {
    REAL(cuMemcpy3DPeer);
    if (copy && host(driver_host_to_device(*copy))) refuse("cuMemcpy3DPeer");
    return real(copy);
}
CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER* copy, CUstream stream) {
    REAL(cuMemcpy3DPeerAsync);
    if (copy && host(driver_host_to_device(*copy))) refuse("cuMemcpy3DPeerAsync");
    return real(copy, stream);
}

#define LATE_H2D_MEMSET(bits, type)                                                                              \
    CUresult cuMemsetD##bits##Async(CUdeviceptr destination, type value, size_t count, CUstream stream) {        \
        REAL(cuMemsetD##bits##Async);                                                                            \
        if (count && side(destination) == Side::device)                                                          \
            if (const auto status = delay_driver(cuMemsetD##bits##Async_entry, stream)) return status;          \
        return real(destination, value, count, stream);                                                          \
    }                                                                                                            \
    CUresult cuMemsetD##bits##_v2(CUdeviceptr destination, type value, size_t count) {                           \
        REAL(cuMemsetD##bits##_v2);                                                                              \
        static const auto async = next_symbol<decltype(&cuMemsetD##bits##Async)>("cuMemsetD" #bits "Async");          \
        if (!count || side(destination) != Side::device) return real(destination, value, count);                \
        if (const auto status = delay_driver(cuMemsetD##bits##_v2_entry, CU_STREAM_LEGACY)) return status;      \
        return async(destination, value, count, CU_STREAM_LEGACY);                                               \
    }                                                                                                            \
    CUresult cuMemsetD2D##bits##Async(CUdeviceptr destination, size_t pitch, type value, size_t width,           \
                                      size_t height, CUstream stream) {                                          \
        REAL(cuMemsetD2D##bits##Async);                                                                          \
        if (width && height && side(destination) == Side::device)                                                \
            if (const auto status = delay_driver(cuMemsetD2D##bits##Async_entry, stream)) return status;        \
        return real(destination, pitch, value, width, height, stream);                                           \
    }                                                                                                            \
    CUresult cuMemsetD2D##bits##_v2(CUdeviceptr destination, size_t pitch, type value, size_t width,             \
                                    size_t height) {                                                             \
        REAL(cuMemsetD2D##bits##_v2);                                                                            \
        static const auto async = next_symbol<decltype(&cuMemsetD2D##bits##Async)>("cuMemsetD2D" #bits "Async");      \
        if (!width || !height || side(destination) != Side::device)                                              \
            return real(destination, pitch, value, width, height);                                               \
        if (const auto status = delay_driver(cuMemsetD2D##bits##_v2_entry, CU_STREAM_LEGACY)) return status;    \
        return async(destination, pitch, value, width, height, CU_STREAM_LEGACY);                                \
    }
LATE_H2D_MEMSET(8, unsigned char)
LATE_H2D_MEMSET(16, unsigned short)
LATE_H2D_MEMSET(32, unsigned int)
#undef LATE_H2D_MEMSET

// Forwarded host sources are read after the stream delay; callers must
// keep them alive and supply a non-default stream. Other directions pass through.
cudaError_t cugeo_geometry_cuda_test_late_h2d_forward(const char* origin, void* destination, const void* source, size_t bytes,
                                        cudaStream_t stream) {
    called.store(true, std::memory_order_relaxed);
    static const auto batch = next_symbol<decltype(&cudaMemcpyBatchAsync)>("cudaMemcpyBatchAsync");
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attributes.flags = cudaMemcpyFlagPreferOverlapWithCompute;
    size_t first = 0;
    const Side from = bytes ? host_to_device(destination, source, cudaMemcpyDefault) : Side::other;
    if (!host(from)) return batch(&destination, &source, &bytes, 1, &attributes, &first, 1, stream);
    const int index = origin_index(origin);
    ++forwarded_intercepted[index];
    Snapshots later;
    if (!(source = attributed_source(source, bytes, from, true, later))) return cudaErrorMemoryAllocation;
    if (const auto status = launch(new Late{cudaMemcpyBatchAsync_entry, index, false, std::move(later)}, stream))
        return status;
    return batch(&destination, &source, &bytes, 1, &attributes, &first, 1, stream);
}

// Entry points resolved by name bypass interposition; a copy or memset
// resolved that way would run undelayed.
CUresult cuGetProcAddress_v2(const char* symbol, void** function, int version, cuuint64_t flags,
                             CUdriverProcAddressQueryResult* status) {
    REAL(cuGetProcAddress_v2);
    if (symbol && (!std::strncmp(symbol, "cuMemcpy", 8) || !std::strncmp(symbol, "cuMemset", 8))) refuse(symbol);
    return real(symbol, function, version, flags, status);
}
cudaError_t cudaGetDriverEntryPointByVersion(const char* symbol, void** function, unsigned version,
                                             unsigned long long flags, cudaDriverEntryPointQueryResult* status) {
    REAL(cudaGetDriverEntryPointByVersion);
    if (symbol && (!std::strncmp(symbol, "cuMemcpy", 8) || !std::strncmp(symbol, "cuMemset", 8))) refuse(symbol);
    return real(symbol, function, version, flags, status);
}
cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** function, unsigned long long flags,
                                    cudaDriverEntryPointQueryResult* status) {
    REAL(cudaGetDriverEntryPoint);
    if (symbol && (!std::strncmp(symbol, "cuMemcpy", 8) || !std::strncmp(symbol, "cuMemset", 8))) refuse(symbol);
    return real(symbol, function, flags, status);
}

#define LATE_H2D_REFUSE(symbol)                                                                                  \
    [[noreturn]] void late_h2d_refuse_##symbol() __asm__(#symbol);                                               \
    void late_h2d_refuse_##symbol() { refuse(#symbol); }
LATE_H2D_REFUSED(LATE_H2D_REFUSE)
#undef LATE_H2D_REFUSE
}
