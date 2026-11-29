// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks backends/cuda/tests/io/late_h2d_copies.cpp itself; run only
// under backends/cuda/cmake/RunLateH2d.cmake with
// CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_US large enough that a delayed write is still pending
// when the call returns.
//
// Without arguments, every interposed copy and memset entry point other than
// cudaMemcpyWithAttributesAsync and cuMemcpyWithAttributesAsync writes a
// 64 x 4 byte region; with --attributes, those two do. Each write must (1)
// leave its stream not ready on return, (2) leave the region untouched, as
// read on an independent stream, while the delay runs, (3) deliver the bytes
// to a consumer ordered after it on the requested stream, and (4) take a
// pageable source as it was at the call, or, for a copy whose attributes order
// source access on the stream, as an earlier host function on that stream left
// it. Without arguments, a pass-through call must also keep a pending runtime
// error. With --refuse <form>, the named form carries a host-to-device write
// the library cannot delay, and the process must exit 71 before this program
// reports. Any other argument exits 2 before any CUDA call; --attributes on a
// build without those entry points exits 1, and on a driver without them
// prints a SKIP line with the driver version and exits 77.
#include <dlfcn.h>
#include <cuda.h>
#include <cuda_runtime.h>

// 1 when the toolkit declares cudaMemcpyWithAttributesAsync and
// cuMemcpyWithAttributesAsync (backends/cuda/cmake/IoTargets.cmake).
#ifndef CUGEO_GEOMETRY_CUDA_LATE_H2D_ATTRIBUTE_COPIES
#error "CUGEO_GEOMETRY_CUDA_LATE_H2D_ATTRIBUTE_COPIES must be defined to 0 or 1"
#endif

#include "cugeo_geometry_cuda_test_support/stream_gate.hpp"

#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

using cugeo::geometry::cuda::test_support::StreamGate;

extern "C" cudaError_t cudaMemcpy_ptds(void*, const void*, size_t, cudaMemcpyKind);

namespace {
constexpr size_t width = 64;
constexpr size_t height = 4;
constexpr size_t bytes = width * height;
constexpr size_t source_pitch = 80;
constexpr size_t source_column = 8;
constexpr unsigned char produced_byte = 42;
// Well inside CUGEO_GEOMETRY_CUDA_TEST_LATE_H2D_US: a write that landed by then was not delayed.
constexpr unsigned early_read_us = 10000;
constexpr int skip_status = 77;

__device__ unsigned char symbol_bytes[bytes];
__global__ void noop() {}

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}
void require(cudaError_t status, const std::string& what) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "FAIL: %s: %s\n", what.c_str(), cudaGetErrorString(status));
    std::exit(1);
}
void require(CUresult status, const std::string& what) {
    if (status == CUDA_SUCCESS) return;
    std::fprintf(stderr, "FAIL: %s: CUresult %d\n", what.c_str(), int(status));
    std::exit(1);
}

enum class Target { linear, array, symbol };
// produced: the pageable source is written by a host function enqueued on
// the copy's stream before the copy.
enum class Source { pageable, pinned, produced, none };

struct Buffers {
    unsigned char* device = nullptr;
    cudaArray_t array = nullptr;
    unsigned char* pinned = nullptr;
    std::vector<unsigned char> pageable = std::vector<unsigned char>(source_pitch * height);
    cudaStream_t stream = nullptr;
    cudaStream_t spy = nullptr;
    unsigned char* readback = nullptr;
};

// Pattern byte (row, column) sits at row * source_pitch + source_column +
// column of the host source; the padding holds bytes the pattern never uses.
unsigned char pattern(size_t index, unsigned seed) { return static_cast<unsigned char>(index * 7 + seed * 13 + 1); }
void fill_source(unsigned char* source, unsigned seed) {
    for (size_t index = 0; index < source_pitch * height; ++index) source[index] = 0xEE;
    for (size_t row = 0; row < height; ++row)
        for (size_t column = 0; column < width; ++column)
            source[row * source_pitch + source_column + column] = pattern(row * width + column, seed);
}

struct Case {
    const char* name;
    Target target;
    Source source;
    bool on_stream;
    size_t checked;
    int memset_byte;
    std::function<void(Buffers&, const unsigned char*)> write;
};

void clear(Buffers& buffers) {
    require(cudaDeviceSynchronize(), "synchronize before clear");
    std::vector<unsigned char> zero(bytes, 0);
    require(cudaMemcpy(buffers.device, zero.data(), bytes, cudaMemcpyHostToDevice), "clear linear");
    require(cudaMemcpy2DToArray(buffers.array, 0, 0, zero.data(), width, width, height, cudaMemcpyHostToDevice),
            "clear array");
    require(cudaMemcpyToSymbol(symbol_bytes, zero.data(), bytes), "clear symbol");
    require(cudaDeviceSynchronize(), "synchronize after clear");
}

// Reads the target on `stream` alone: the read is ordered after that
// stream's earlier work and nothing else.
std::vector<unsigned char> read(Buffers& buffers, Target target, cudaStream_t stream) {
    if (target == Target::linear)
        require(cudaMemcpyAsync(buffers.readback, buffers.device, bytes, cudaMemcpyDeviceToHost, stream), "read linear");
    else if (target == Target::array)
        require(cudaMemcpy2DFromArrayAsync(buffers.readback, width, buffers.array, 0, 0, width, height,
                                           cudaMemcpyDeviceToHost, stream),
                "read array");
    else
        require(cudaMemcpyFromSymbolAsync(buffers.readback, symbol_bytes, bytes, 0, cudaMemcpyDeviceToHost, stream),
                "read symbol");
    require(cudaStreamSynchronize(stream), "read synchronize");
    return std::vector<unsigned char>(buffers.readback, buffers.readback + bytes);
}
void compare(const std::vector<unsigned char>& out, size_t checked, const std::string& what,
             const std::function<unsigned char(size_t)>& want) {
    for (size_t index = 0; index < checked; ++index) {
        if (out[index] == want(index)) continue;
        expect(false, what + ": byte " + std::to_string(index) + " is " + std::to_string(out[index]) + ", expected " +
                          std::to_string(want(index)));
        return;
    }
}
// The producer runs only after the copy call returns, so a copy that read
// its source at the call cannot see the produced bytes. The hold ends after
// one second regardless: a copy call that waits for its stream's earlier work
// must not deadlock.
constexpr auto producer_hold_limit = std::chrono::seconds(1);
void CUDART_CB produce(void* source) { std::memset(source, produced_byte, source_pitch * height); }

void run(Buffers& buffers, const Case& test, unsigned seed) {
    clear(buffers);
    const std::string name = test.name;
    const cudaStream_t stream = test.on_stream ? buffers.stream : cudaStreamLegacy;
    StreamGate gate(producer_hold_limit);
    unsigned char* source = nullptr;
    if (test.source == Source::pageable || test.source == Source::produced) source = buffers.pageable.data();
    if (test.source == Source::pinned) source = buffers.pinned;
    if (test.source == Source::produced) {
        std::memset(source, 0, source_pitch * height);
        require(gate.hold(stream), name + ": hold");
        require(cudaLaunchHostFunc(stream, produce, source), name + ": producer");
    } else if (source) {
        fill_source(source, seed);
    }
    test.write(buffers, source ? source + source_column : nullptr);
    gate.open();
    expect(cudaStreamQuery(stream) == cudaErrorNotReady, name + ": the stream was not held");
    if (test.source == Source::pageable) std::memset(source, 0x11, source_pitch * height);
    usleep(early_read_us);
    compare(read(buffers, test.target, buffers.spy), test.checked, name + ": landed before the delay",
            [](size_t) { return static_cast<unsigned char>(0); });
    compare(read(buffers, test.target, stream), test.checked, name + ": ordered consumer", [&](size_t index) {
        if (test.memset_byte >= 0) return static_cast<unsigned char>(test.memset_byte);
        return test.source == Source::produced ? produced_byte : pattern(index, seed);
    });
    require(cudaDeviceSynchronize(), name + ": synchronize");
}

CUdeviceptr address(const void* pointer) { return reinterpret_cast<CUdeviceptr>(pointer); }

std::vector<Case> cases() {
    std::vector<Case> all;
    const auto add = [&](const char* name, Target target, Source source, bool on_stream, size_t checked,
                         std::function<void(Buffers&, const unsigned char*)> write, int memset_byte = -1) {
        all.push_back({name, target, source, on_stream, checked, memset_byte, std::move(write)});
    };
    using B = Buffers;
    using S = const unsigned char*;
    const auto L = Target::linear;
    const auto A = Target::array;
    const auto P = Source::pageable;
    const auto H = Source::pinned;
    const auto N = Source::none;
    add("cudaMemcpy", L, P, false, width, [](B& b, S s) {
        require(cudaMemcpy(b.device, s, width, cudaMemcpyHostToDevice), "cudaMemcpy");
    });
    add("cudaMemcpy default kind", L, P, false, width, [](B& b, S s) {
        require(cudaMemcpy(b.device, s, width, cudaMemcpyDefault), "cudaMemcpy default");
    });
    add("cudaMemcpyAsync pageable", L, P, true, width, [](B& b, S s) {
        require(cudaMemcpyAsync(b.device, s, width, cudaMemcpyHostToDevice, b.stream), "cudaMemcpyAsync");
    });
    add("cudaMemcpyAsync pinned", L, H, true, width, [](B& b, S s) {
        require(cudaMemcpyAsync(b.device, s, width, cudaMemcpyHostToDevice, b.stream), "cudaMemcpyAsync pinned");
    });
    add("cudaMemcpy2D", L, P, false, bytes, [](B& b, S s) {
        require(cudaMemcpy2D(b.device, width, s, source_pitch, width, height, cudaMemcpyHostToDevice), "cudaMemcpy2D");
    });
    add("cudaMemcpy2DAsync", L, P, true, bytes, [](B& b, S s) {
        require(cudaMemcpy2DAsync(b.device, width, s, source_pitch, width, height, cudaMemcpyHostToDevice, b.stream),
                "cudaMemcpy2DAsync");
    });
    add("cudaMemcpy3D", L, P, false, bytes, [](B& b, S s) {
        cudaMemcpy3DParms copy{};
        copy.srcPtr = make_cudaPitchedPtr(const_cast<unsigned char*>(s - source_column), source_pitch, source_pitch, height);
        copy.srcPos = make_cudaPos(source_column, 0, 0);
        copy.dstPtr = make_cudaPitchedPtr(b.device, width, width, height);
        copy.extent = make_cudaExtent(width, height, 1);
        copy.kind = cudaMemcpyHostToDevice;
        require(cudaMemcpy3D(&copy), "cudaMemcpy3D");
    });
    add("cudaMemcpy3DAsync to array", A, P, true, bytes, [](B& b, S s) {
        cudaMemcpy3DParms copy{};
        copy.srcPtr = make_cudaPitchedPtr(const_cast<unsigned char*>(s - source_column), source_pitch, source_pitch, height);
        copy.srcPos = make_cudaPos(source_column, 0, 0);
        copy.dstArray = b.array;
        copy.extent = make_cudaExtent(width, height, 1);
        copy.kind = cudaMemcpyHostToDevice;
        require(cudaMemcpy3DAsync(&copy, b.stream), "cudaMemcpy3DAsync");
    });
    add("cudaMemcpyToArray", A, P, false, width, [](B& b, S s) {
        require(cudaMemcpyToArray(b.array, 0, 0, s, width, cudaMemcpyHostToDevice), "cudaMemcpyToArray");
    });
    add("cudaMemcpyToArrayAsync", A, P, true, width, [](B& b, S s) {
        require(cudaMemcpyToArrayAsync(b.array, 0, 0, s, width, cudaMemcpyHostToDevice, b.stream),
                "cudaMemcpyToArrayAsync");
    });
    add("cudaMemcpy2DToArray", A, P, false, bytes, [](B& b, S s) {
        require(cudaMemcpy2DToArray(b.array, 0, 0, s, source_pitch, width, height, cudaMemcpyHostToDevice),
                "cudaMemcpy2DToArray");
    });
    add("cudaMemcpy2DToArrayAsync", A, P, true, bytes, [](B& b, S s) {
        require(cudaMemcpy2DToArrayAsync(b.array, 0, 0, s, source_pitch, width, height, cudaMemcpyHostToDevice,
                                         b.stream),
                "cudaMemcpy2DToArrayAsync");
    });
    add("cudaMemcpyToSymbol", Target::symbol, P, false, width, [](B&, S s) {
        require(cudaMemcpyToSymbol(symbol_bytes, s, width), "cudaMemcpyToSymbol");
    });
    add("cudaMemcpyToSymbolAsync", Target::symbol, P, true, width, [](B& b, S s) {
        require(cudaMemcpyToSymbolAsync(symbol_bytes, s, width, 0, cudaMemcpyHostToDevice, b.stream),
                "cudaMemcpyToSymbolAsync");
    });
    for (const bool ordered : {false, true}) {
        const auto order = ordered ? cudaMemcpySrcAccessOrderStream : cudaMemcpySrcAccessOrderDuringApiCall;
        const Source from = ordered ? Source::produced : P;
        add(ordered ? "cudaMemcpyBatchAsync stream order" : "cudaMemcpyBatchAsync during call", L, from, true, width,
            [order](B& b, S s) {
                void* destinations[] = {b.device};
                const void* sources[] = {s};
                size_t sizes[] = {width};
                cudaMemcpyAttributes attributes{};
                attributes.srcAccessOrder = order;
                attributes.srcLocHint.type = cudaMemLocationTypeHost;
                attributes.dstLocHint.type = cudaMemLocationTypeDevice;
                size_t index = 0;
                require(cudaMemcpyBatchAsync(destinations, sources, sizes, 1, &attributes, &index, 1, b.stream),
                        "cudaMemcpyBatchAsync");
            });
    }
    add("cudaMemset", L, N, false, bytes, [](B& b, S) { require(cudaMemset(b.device, 0x5a, bytes), "cudaMemset"); }, 0x5a);
    add("cudaMemsetAsync", L, N, true, bytes, [](B& b, S) {
        require(cudaMemsetAsync(b.device, 0x5b, bytes, b.stream), "cudaMemsetAsync");
    }, 0x5b);
    add("cudaMemset2D", L, N, false, bytes, [](B& b, S) {
        require(cudaMemset2D(b.device, width, 0x5c, width, height), "cudaMemset2D");
    }, 0x5c);
    add("cudaMemset2DAsync", L, N, true, bytes, [](B& b, S) {
        require(cudaMemset2DAsync(b.device, width, 0x5d, width, height, b.stream), "cudaMemset2DAsync");
    }, 0x5d);
    add("cudaMemset3D", L, N, false, bytes, [](B& b, S) {
        require(cudaMemset3D(make_cudaPitchedPtr(b.device, width, width, height), 0x5e, make_cudaExtent(width, height, 1)),
                "cudaMemset3D");
    }, 0x5e);
    add("cudaMemset3DAsync", L, N, true, bytes, [](B& b, S) {
        require(cudaMemset3DAsync(make_cudaPitchedPtr(b.device, width, width, height), 0x5f,
                                  make_cudaExtent(width, height, 1), b.stream),
                "cudaMemset3DAsync");
    }, 0x5f);

    add("cuMemcpy", L, P, false, width, [](B& b, S s) { require(cuMemcpy(address(b.device), address(s), width), "cuMemcpy"); });
    add("cuMemcpyAsync", L, P, true, width, [](B& b, S s) {
        require(cuMemcpyAsync(address(b.device), address(s), width, b.stream), "cuMemcpyAsync");
    });
    add("cuMemcpyHtoD", L, P, false, width, [](B& b, S s) { require(cuMemcpyHtoD(address(b.device), s, width), "cuMemcpyHtoD"); });
    add("cuMemcpyHtoDAsync pageable", L, P, true, width, [](B& b, S s) {
        require(cuMemcpyHtoDAsync(address(b.device), s, width, b.stream), "cuMemcpyHtoDAsync");
    });
    add("cuMemcpyHtoDAsync pinned", L, H, true, width, [](B& b, S s) {
        require(cuMemcpyHtoDAsync(address(b.device), s, width, b.stream), "cuMemcpyHtoDAsync pinned");
    });
    add("cuMemcpyHtoA", A, P, false, width, [](B& b, S s) {
        require(cuMemcpyHtoA(reinterpret_cast<CUarray>(b.array), 0, s, width), "cuMemcpyHtoA");
    });
    add("cuMemcpyHtoAAsync", A, P, true, width, [](B& b, S s) {
        require(cuMemcpyHtoAAsync(reinterpret_cast<CUarray>(b.array), 0, s, width, b.stream), "cuMemcpyHtoAAsync");
    });
    const auto copy_2d = [](B& b, S s) {
        CUDA_MEMCPY2D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = s - source_column;
        copy.srcXInBytes = source_column;
        copy.srcPitch = source_pitch;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = address(b.device);
        copy.dstPitch = width;
        copy.WidthInBytes = width;
        copy.Height = height;
        return copy;
    };
    add("cuMemcpy2D", L, P, false, bytes, [copy_2d](B& b, S s) {
        const auto copy = copy_2d(b, s);
        require(cuMemcpy2D(&copy), "cuMemcpy2D");
    });
    add("cuMemcpy2DUnaligned", L, P, false, bytes, [copy_2d](B& b, S s) {
        const auto copy = copy_2d(b, s);
        require(cuMemcpy2DUnaligned(&copy), "cuMemcpy2DUnaligned");
    });
    add("cuMemcpy2DAsync", L, P, true, bytes, [copy_2d](B& b, S s) {
        const auto copy = copy_2d(b, s);
        require(cuMemcpy2DAsync(&copy, b.stream), "cuMemcpy2DAsync");
    });
    const auto copy_3d = [](B& b, S s) {
        CUDA_MEMCPY3D copy{};
        copy.srcMemoryType = CU_MEMORYTYPE_HOST;
        copy.srcHost = s - source_column;
        copy.srcXInBytes = source_column;
        copy.srcPitch = source_pitch;
        copy.srcHeight = height;
        copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        copy.dstDevice = address(b.device);
        copy.dstPitch = width;
        copy.dstHeight = height;
        copy.WidthInBytes = width;
        copy.Height = height;
        copy.Depth = 1;
        return copy;
    };
    add("cuMemcpy3D", L, P, false, bytes, [copy_3d](B& b, S s) {
        const auto copy = copy_3d(b, s);
        require(cuMemcpy3D(&copy), "cuMemcpy3D");
    });
    add("cuMemcpy3DAsync", L, P, true, bytes, [copy_3d](B& b, S s) {
        const auto copy = copy_3d(b, s);
        require(cuMemcpy3DAsync(&copy, b.stream), "cuMemcpy3DAsync");
    });
    for (const bool ordered : {false, true}) {
        const auto order = ordered ? CU_MEMCPY_SRC_ACCESS_ORDER_STREAM : CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL;
        const Source from = ordered ? Source::produced : P;
        add(ordered ? "cuMemcpyBatchAsync stream order" : "cuMemcpyBatchAsync during call", L, from, true, width,
            [order](B& b, S s) {
                CUdeviceptr destinations[] = {address(b.device)};
                CUdeviceptr sources[] = {address(s)};
                size_t sizes[] = {width};
                CUmemcpyAttributes attributes{};
                attributes.srcAccessOrder = order;
                attributes.srcLocHint.type = CU_MEM_LOCATION_TYPE_HOST;
                attributes.dstLocHint.type = CU_MEM_LOCATION_TYPE_DEVICE;
                size_t index = 0;
                require(cuMemcpyBatchAsync(destinations, sources, sizes, 1, &attributes, &index, 1, b.stream),
                        "cuMemcpyBatchAsync");
            });
    }
    add("cuMemsetD8", L, N, false, bytes, [](B& b, S) { require(cuMemsetD8(address(b.device), 0x61, bytes), "cuMemsetD8"); }, 0x61);
    add("cuMemsetD16", L, N, false, bytes, [](B& b, S) {
        require(cuMemsetD16(address(b.device), 0x6262, bytes / 2), "cuMemsetD16");
    }, 0x62);
    add("cuMemsetD32", L, N, false, bytes, [](B& b, S) {
        require(cuMemsetD32(address(b.device), 0x63636363u, bytes / 4), "cuMemsetD32");
    }, 0x63);
    add("cuMemsetD8Async", L, N, true, bytes, [](B& b, S) {
        require(cuMemsetD8Async(address(b.device), 0x64, bytes, b.stream), "cuMemsetD8Async");
    }, 0x64);
    add("cuMemsetD16Async", L, N, true, bytes, [](B& b, S) {
        require(cuMemsetD16Async(address(b.device), 0x6565, bytes / 2, b.stream), "cuMemsetD16Async");
    }, 0x65);
    add("cuMemsetD32Async", L, N, true, bytes, [](B& b, S) {
        require(cuMemsetD32Async(address(b.device), 0x66666666u, bytes / 4, b.stream), "cuMemsetD32Async");
    }, 0x66);
    add("cuMemsetD2D8", L, N, false, bytes, [](B& b, S) {
        require(cuMemsetD2D8(address(b.device), width, 0x67, width, height), "cuMemsetD2D8");
    }, 0x67);
    add("cuMemsetD2D16", L, N, false, bytes, [](B& b, S) {
        require(cuMemsetD2D16(address(b.device), width, 0x6868, width / 2, height), "cuMemsetD2D16");
    }, 0x68);
    add("cuMemsetD2D32", L, N, false, bytes, [](B& b, S) {
        require(cuMemsetD2D32(address(b.device), width, 0x69696969u, width / 4, height), "cuMemsetD2D32");
    }, 0x69);
    add("cuMemsetD2D8Async", L, N, true, bytes, [](B& b, S) {
        require(cuMemsetD2D8Async(address(b.device), width, 0x6a, width, height, b.stream), "cuMemsetD2D8Async");
    }, 0x6a);
    add("cuMemsetD2D16Async", L, N, true, bytes, [](B& b, S) {
        require(cuMemsetD2D16Async(address(b.device), width, 0x6b6b, width / 2, height, b.stream), "cuMemsetD2D16Async");
    }, 0x6b);
    add("cuMemsetD2D32Async", L, N, true, bytes, [](B& b, S) {
        require(cuMemsetD2D32Async(address(b.device), width, 0x6c6c6c6cu, width / 4, height, b.stream),
                "cuMemsetD2D32Async");
    }, 0x6c);
    return all;
}

#if CUGEO_GEOMETRY_CUDA_LATE_H2D_ATTRIBUTE_COPIES
std::vector<Case> attribute_cases() {
    std::vector<Case> all;
    using B = Buffers;
    using S = const unsigned char*;
    for (const bool ordered : {false, true}) {
        const Source from = ordered ? Source::produced : Source::pageable;
        const auto order = ordered ? cudaMemcpySrcAccessOrderStream : cudaMemcpySrcAccessOrderDuringApiCall;
        all.push_back({ordered ? "cudaMemcpyWithAttributesAsync stream order" : "cudaMemcpyWithAttributesAsync during call",
                       Target::linear, from, true, width, -1, [order](B& b, S s) {
                           cudaMemcpyAttributes attributes{};
                           attributes.srcAccessOrder = order;
                           attributes.srcLocHint.type = cudaMemLocationTypeHost;
                           attributes.dstLocHint.type = cudaMemLocationTypeDevice;
                           require(cudaMemcpyWithAttributesAsync(b.device, s, width, &attributes, b.stream),
                                   "cudaMemcpyWithAttributesAsync");
                       }});
        const auto driver_order = ordered ? CU_MEMCPY_SRC_ACCESS_ORDER_STREAM : CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL;
        all.push_back({ordered ? "cuMemcpyWithAttributesAsync stream order" : "cuMemcpyWithAttributesAsync during call",
                       Target::linear, from, true, width, -1, [driver_order](B& b, S s) {
                           CUmemcpyAttributes attributes{};
                           attributes.srcAccessOrder = driver_order;
                           attributes.srcLocHint.type = CU_MEM_LOCATION_TYPE_HOST;
                           attributes.dstLocHint.type = CU_MEM_LOCATION_TYPE_DEVICE;
                           require(cuMemcpyWithAttributesAsync(address(b.device), address(s), width, &attributes,
                                                               b.stream),
                                   "cuMemcpyWithAttributesAsync");
                       }});
    }
    return all;
}

// True when the installed driver implements both attribute copies, false
// when it lacks the cuMemcpyWithAttributesAsync export or either copy returns
// a not-supported code; any other failure exits 1. The driver entry is called
// through libcuda's own export, since a call to a missing export would resolve
// to the preload. Each copy is one device byte, clear of the delayed host
// writes, and orders its source access on the stream, as the zero-initialized
// cudaMemcpySrcAccessOrderInvalid is rejected as an invalid value.
bool driver_has_attribute_copies(const Buffers& buffers, int& driver_version) {
    require(cudaDriverGetVersion(&driver_version), "cudaDriverGetVersion");
    void* libcuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!libcuda) libcuda = dlopen("libcuda.so.1", RTLD_NOW);
    if (!libcuda) {
        std::fprintf(stderr, "FAIL: dlopen libcuda.so.1: %s\n", dlerror());
        std::exit(1);
    }
    using DriverCopy = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUmemcpyAttributes*, CUstream);
    const auto driver_copy = reinterpret_cast<DriverCopy>(dlsym(libcuda, "cuMemcpyWithAttributesAsync"));
    if (!driver_copy) return false;
    unsigned char* other = nullptr;
    require(cudaMalloc(&other, 1), "cudaMalloc probe");
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    const cudaError_t runtime = cudaMemcpyWithAttributesAsync(other, buffers.device, 1, &attributes, buffers.stream);
    bool supported = runtime != cudaErrorNotSupported && runtime != cudaErrorCallRequiresNewerDriver;
    if (supported) {
        require(runtime, "cudaMemcpyWithAttributesAsync probe");
        CUmemcpyAttributes driver_attributes{};
        driver_attributes.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
        const CUresult driver = driver_copy(address(buffers.device), address(other), 1, &driver_attributes,
                                            buffers.stream);
        supported = driver != CUDA_ERROR_NOT_SUPPORTED;
        if (supported) require(driver, "cuMemcpyWithAttributesAsync probe");
    }
    require(cudaStreamSynchronize(buffers.stream), "synchronize probe");
    require(cudaFree(other), "cudaFree probe");
    return supported;
}
#endif

void pending_error_survives(Buffers& buffers) {
    require(cudaDeviceSynchronize(), "synchronize before the pending error");
    noop<<<1, 4096>>>();
    const cudaError_t pending = cudaPeekAtLastError();
    expect(pending != cudaSuccess, "an oversized launch left no pending error");
    require(cudaMemset(buffers.pinned, 0, 0), "cudaMemset pass-through");
    require(cudaMemsetAsync(buffers.pinned, 0, 0, buffers.stream), "cudaMemsetAsync pass-through");
    require(cudaMemcpy(buffers.device, buffers.pageable.data(), 0, cudaMemcpyHostToDevice), "empty cudaMemcpy");
    require(cudaMemcpy(buffers.device, buffers.pageable.data(), width, cudaMemcpyHostToDevice), "delayed cudaMemcpy");
    expect(cudaGetLastError() == pending, "a pending launch error did not survive the library");
    require(cudaDeviceSynchronize(), "synchronize after the pending error");
}

int refuse(Buffers& buffers, const std::string& form) {
    const unsigned char* source = buffers.pageable.data();
    if (form == "cudaMemcpy3DBatchAsync") {
        cudaMemcpy3DBatchOp copy{};
        copy.src.type = cudaMemcpyOperandTypePointer;
        copy.src.op.ptr.ptr = const_cast<unsigned char*>(source);
        copy.dst.type = cudaMemcpyOperandTypePointer;
        copy.dst.op.ptr.ptr = buffers.device;
        copy.extent = make_cudaExtent(width, 1, 1);
        copy.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        cudaMemcpy3DBatchAsync(1, &copy, 0, buffers.stream);
    } else if (form == "cuMemcpy3DBatchAsync") {
        CUDA_MEMCPY3D_BATCH_OP copy{};
        copy.src.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
        copy.src.op.ptr.ptr = address(source);
        copy.dst.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
        copy.dst.op.ptr.ptr = address(buffers.device);
        copy.extent = {width, 1, 1};
        copy.srcAccessOrder = CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
        cuMemcpy3DBatchAsync(1, &copy, 0, buffers.stream);
    } else if (form == "cudaMemcpy_ptds") {
        cudaMemcpy_ptds(buffers.device, source, width, cudaMemcpyHostToDevice);
    } else if (form == "cuGetProcAddress") {
        void* function = nullptr;
        CUdriverProcAddressQueryResult status{};
        cuGetProcAddress("cuMemcpyHtoD", &function, 13000, CU_GET_PROC_ADDRESS_DEFAULT, &status);
    } else {
        std::fprintf(stderr, "unknown form %s\n", form.c_str());
        return 2;
    }
    require(cudaDeviceSynchronize(), "synchronize after " + form);
    std::fprintf(stderr, "FAIL: %s returned under the library\n", form.c_str());
    return 1;
}
}  // namespace

int main(int argc, char** argv) {
    const bool refusing = argc == 3 && std::string(argv[1]) == "--refuse";
    const bool attributes = argc == 2 && std::string(argv[1]) == "--attributes";
    if (argc != 1 && !refusing && !attributes) {
        std::fprintf(stderr, "usage: %s [--attributes | --refuse <form>]\n", argv[0]);
        return 2;
    }
    Buffers buffers;
    require(cudaSetDevice(0), "cudaSetDevice");
    require(cudaMalloc(&buffers.device, bytes), "cudaMalloc");
    const cudaChannelFormatDesc format = cudaCreateChannelDesc<unsigned char>();
    require(cudaMallocArray(&buffers.array, &format, width, height), "cudaMallocArray");
    require(cudaMallocHost(&buffers.pinned, source_pitch * height), "cudaMallocHost");
    require(cudaStreamCreateWithFlags(&buffers.stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
    require(cudaStreamCreateWithFlags(&buffers.spy, cudaStreamNonBlocking), "cudaStreamCreateWithFlags spy");
    require(cudaMallocHost(&buffers.readback, bytes), "cudaMallocHost readback");
    if (refusing) return refuse(buffers, argv[2]);

    unsigned seed = 0;
    if (attributes) {
#if CUGEO_GEOMETRY_CUDA_LATE_H2D_ATTRIBUTE_COPIES
        int driver_version = 0;
        if (!driver_has_attribute_copies(buffers, driver_version)) {
            std::printf("SKIP the CUDA driver %d.%d does not support cudaMemcpyWithAttributesAsync and "
                        "cuMemcpyWithAttributesAsync\n",
                        driver_version / 1000, driver_version % 1000 / 10);
            return skip_status;
        }
        for (const auto& test : attribute_cases()) run(buffers, test, ++seed);
#else
        std::fprintf(stderr, "FAIL: --attributes needs CUDA 13.2 or newer (cudaMemcpyWithAttributesAsync)\n");
        return 1;
#endif
    } else {
        for (const auto& test : cases()) run(buffers, test, ++seed);
        pending_error_survives(buffers);
    }
    if (failures) {
        std::fprintf(stderr, "%d failures\n", failures);
        return 1;
    }
    std::printf("late_h2d_probe: %u cases delayed and delivered\n", seed);
    return 0;
}
