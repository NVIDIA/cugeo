// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Preloaded (LD_PRELOAD) into a test process, counts the CUDA driver calls
// that wait for a stream, event or context (cuStreamSynchronize,
// cuEventSynchronize, cuCtxSynchronize), the memsets that write at least one
// byte, and the device memory readings (cuMemGetInfo).
//
// Resolved through cuGetProcAddress, which the CUDA runtime, statically linked
// or shared, uses to reach the driver, every call above is counted: this
// library hands out a counting lookup for the cuGetProcAddress_v2 that dlsym
// returns, and the lookup hands out counting entries, memsets of every width
// in their linear, 2D and Async forms. A call linked directly to a driver
// export is counted only for the exports interposed below: the waits,
// cuMemGetInfo_v2, cuMemsetD8Async, cuMemsetD16Async, cuMemsetD32Async,
// cuMemsetD8_v2 and cuMemsetD32_v2; a direct call to cuMemsetD16_v2 or a
// cuMemsetD2D* export is not counted. A call reached by both routes is
// counted once, at the driver.
//
// cugeo_geometry_cudf_test_cuda_calls(out) writes the counts (waits, memsets,
// memory readings, counting lookups served) into out[0..3];
// cugeo_geometry_cudf_test_cuda_calls_reset() zeroes the first three.
//
// A dlsym(RTLD_NEXT) from another object cannot be answered from here: glibc
// resolves RTLD_NEXT relative to its caller, which is this interposer. Such a
// lookup aborts the process rather than return a wrong answer.
#include <cuda.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

std::atomic<std::uint64_t> waits{0};
std::atomic<std::uint64_t> memsets{0};
std::atomic<std::uint64_t> readings{0};
std::atomic<std::uint64_t> lookups{0};

[[noreturn]] void fail(char const* message, char const* name) {
  std::fprintf(stderr, "cuda_call_counts: %s %s\n", message, name);
  std::abort();
}

void* next(char const* name);

template <class F>
F real(char const* name) {
  return reinterpret_cast<F>(next(name));
}

enum class Kind { stream, event, context, context_of, memget, d8, d16, d32, d2d8, d2d16, d2d32,
                  s8, s16, s32, s2d8, s2d16, s2d32 };

// Each driver entry a counted name resolves to (a per-thread default stream
// form or another version) gets a slot of its own.
constexpr int kSlots = 4;
template <Kind kind, int slot>
std::atomic<void*> slot_entry{nullptr};

template <Kind kind, int slot, class... A>
CUresult forward(A... a) {
  return reinterpret_cast<CUresult (*)(A...)>(slot_entry<kind, slot>.load())(a...);
}

template <Kind kind, int slot>
void* counting_entry() {
  if constexpr (kind == Kind::stream) {
    return reinterpret_cast<void*>(+[](CUstream s) { ++waits; return forward<kind, slot>(s); });
  } else if constexpr (kind == Kind::event) {
    return reinterpret_cast<void*>(+[](CUevent e) { ++waits; return forward<kind, slot>(e); });
  } else if constexpr (kind == Kind::context) {
    return reinterpret_cast<void*>(+[]() { ++waits; return forward<kind, slot>(); });
  } else if constexpr (kind == Kind::context_of) {
    return reinterpret_cast<void*>(+[](CUcontext c) { ++waits; return forward<kind, slot>(c); });
  } else if constexpr (kind == Kind::memget) {
    return reinterpret_cast<void*>(+[](std::size_t* f, std::size_t* t) {
      ++readings;
      return forward<kind, slot>(f, t);
    });
  } else if constexpr (kind == Kind::d8) {
    return reinterpret_cast<void*>(+[](CUdeviceptr d, unsigned char v, std::size_t n, CUstream s) {
      if (n) ++memsets;
      return forward<kind, slot>(d, v, n, s);
    });
  } else if constexpr (kind == Kind::d16) {
    return reinterpret_cast<void*>(+[](CUdeviceptr d, unsigned short v, std::size_t n, CUstream s) {
      if (n) ++memsets;
      return forward<kind, slot>(d, v, n, s);
    });
  } else if constexpr (kind == Kind::d32) {
    return reinterpret_cast<void*>(+[](CUdeviceptr d, unsigned int v, std::size_t n, CUstream s) {
      if (n) ++memsets;
      return forward<kind, slot>(d, v, n, s);
    });
  } else if constexpr (kind == Kind::d2d8) {
    return reinterpret_cast<void*>(
        +[](CUdeviceptr d, std::size_t p, unsigned char v, std::size_t w, std::size_t h, CUstream s) {
          if (w && h) ++memsets;
          return forward<kind, slot>(d, p, v, w, h, s);
        });
  } else if constexpr (kind == Kind::d2d16) {
    return reinterpret_cast<void*>(
        +[](CUdeviceptr d, std::size_t p, unsigned short v, std::size_t w, std::size_t h, CUstream s) {
          if (w && h) ++memsets;
          return forward<kind, slot>(d, p, v, w, h, s);
        });
  } else if constexpr (kind == Kind::d2d32) {
    return reinterpret_cast<void*>(
        +[](CUdeviceptr d, std::size_t p, unsigned int v, std::size_t w, std::size_t h, CUstream s) {
          if (w && h) ++memsets;
          return forward<kind, slot>(d, p, v, w, h, s);
        });
  } else if constexpr (kind == Kind::s8) {
    return reinterpret_cast<void*>(+[](CUdeviceptr d, unsigned char v, std::size_t n) {
      if (n) ++memsets;
      return forward<kind, slot>(d, v, n);
    });
  } else if constexpr (kind == Kind::s16) {
    return reinterpret_cast<void*>(+[](CUdeviceptr d, unsigned short v, std::size_t n) {
      if (n) ++memsets;
      return forward<kind, slot>(d, v, n);
    });
  } else if constexpr (kind == Kind::s32) {
    return reinterpret_cast<void*>(+[](CUdeviceptr d, unsigned int v, std::size_t n) {
      if (n) ++memsets;
      return forward<kind, slot>(d, v, n);
    });
  } else if constexpr (kind == Kind::s2d8) {
    return reinterpret_cast<void*>(
        +[](CUdeviceptr d, std::size_t p, unsigned char v, std::size_t w, std::size_t h) {
          if (w && h) ++memsets;
          return forward<kind, slot>(d, p, v, w, h);
        });
  } else if constexpr (kind == Kind::s2d16) {
    return reinterpret_cast<void*>(
        +[](CUdeviceptr d, std::size_t p, unsigned short v, std::size_t w, std::size_t h) {
          if (w && h) ++memsets;
          return forward<kind, slot>(d, p, v, w, h);
        });
  } else {
    return reinterpret_cast<void*>(
        +[](CUdeviceptr d, std::size_t p, unsigned int v, std::size_t w, std::size_t h) {
          if (w && h) ++memsets;
          return forward<kind, slot>(d, p, v, w, h);
        });
  }
}

template <Kind kind, int slot = 0>
void route(void** entry, char const* symbol) {
  if constexpr (slot == kSlots) {
    fail("more driver entries than counting slots for", symbol);
  } else {
    void* expected = nullptr;
    if (slot_entry<kind, slot>.compare_exchange_strong(expected, *entry) || expected == *entry) {
      *entry = counting_entry<kind, slot>();
      return;
    }
    route<kind, slot + 1>(entry, symbol);
  }
}

using GetProcAddress = CUresult (*)(char const*, void**, int, cuuint64_t,
                                    CUdriverProcAddressQueryResult*);
using GetProcAddressV1 = CUresult (*)(char const*, void**, int, cuuint64_t);
// The driver's exported cuGetProcAddress_v2, and the cuGetProcAddress
// entries it resolves, from and before CUDA 12.0.
std::atomic<GetProcAddress> real_get_proc_address{nullptr};
std::atomic<GetProcAddress> real_lookup{nullptr};
std::atomic<GetProcAddressV1> real_lookup_v1{nullptr};
CUresult counting_lookup(char const*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
CUresult counting_lookup_v1(char const*, void**, int, cuuint64_t);

struct Named {
  char const* name;
  void (*route)(void**, char const*);
};
constexpr Named kCounted[] = {
    {"cuStreamSynchronize", route<Kind::stream>},
    {"cuEventSynchronize", route<Kind::event>},
    {"cuMemGetInfo", route<Kind::memget>},
    {"cuMemsetD8Async", route<Kind::d8>},
    {"cuMemsetD16Async", route<Kind::d16>},
    {"cuMemsetD32Async", route<Kind::d32>},
    {"cuMemsetD2D8Async", route<Kind::d2d8>},
    {"cuMemsetD2D16Async", route<Kind::d2d16>},
    {"cuMemsetD2D32Async", route<Kind::d2d32>},
    {"cuMemsetD8", route<Kind::s8>},
    {"cuMemsetD16", route<Kind::s16>},
    {"cuMemsetD32", route<Kind::s32>},
    {"cuMemsetD2D8", route<Kind::s2d8>},
    {"cuMemsetD2D16", route<Kind::s2d16>},
    {"cuMemsetD2D32", route<Kind::s2d32>},
};

// Replaces the entry cuGetProcAddress resolved for `symbol` with its counting
// entry; cuGetProcAddress itself resolves to the counting lookup of its
// signature.
void route_entry(char const* symbol, void** entry, int version) {
  if (std::strcmp(symbol, "cuCtxSynchronize") == 0) {
    if (version >= 13000) route<Kind::context_of>(entry, symbol);
    else route<Kind::context>(entry, symbol);
    return;
  }
  if (std::strcmp(symbol, "cuGetProcAddress") == 0) {
    if (version >= 12000) {
      real_lookup.store(reinterpret_cast<GetProcAddress>(*entry));
      *entry = reinterpret_cast<void*>(&counting_lookup);
    } else {
      real_lookup_v1.store(reinterpret_cast<GetProcAddressV1>(*entry));
      *entry = reinterpret_cast<void*>(&counting_lookup_v1);
    }
    return;
  }
  for (auto const& counted : kCounted) {
    if (std::strcmp(symbol, counted.name) == 0) {
      counted.route(entry, symbol);
      return;
    }
  }
}

CUresult counting_get_proc_address(char const* symbol, void** entry, int version,
                                   cuuint64_t flags, CUdriverProcAddressQueryResult* found) {
  ++lookups;
  auto const status = real_get_proc_address.load()(symbol, entry, version, flags, found);
  if (status == CUDA_SUCCESS && entry != nullptr && *entry != nullptr)
    route_entry(symbol, entry, version);
  return status;
}

CUresult counting_lookup(char const* symbol, void** entry, int version, cuuint64_t flags,
                         CUdriverProcAddressQueryResult* found) {
  ++lookups;
  auto const status = real_lookup.load()(symbol, entry, version, flags, found);
  if (status == CUDA_SUCCESS && entry != nullptr && *entry != nullptr)
    route_entry(symbol, entry, version);
  return status;
}

CUresult counting_lookup_v1(char const* symbol, void** entry, int version, cuuint64_t flags) {
  ++lookups;
  auto const status = real_lookup_v1.load()(symbol, entry, version, flags);
  if (status == CUDA_SUCCESS && entry != nullptr && *entry != nullptr)
    route_entry(symbol, entry, version);
  return status;
}

using Lookup = void* (*)(void*, char const*);

Lookup real_dlsym() {
  static auto const real = reinterpret_cast<Lookup>(::dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34"));
  if (real == nullptr) fail("dlvsym found no", "dlsym@GLIBC_2.34");
  return real;
}

// The driver's definition of `name` after this library, or in libcuda.so.1
// when the process loaded the driver only as a dependency of a local object.
void* next(char const* name) {
  if (void* symbol = real_dlsym()(RTLD_NEXT, name)) return symbol;
  static void* const driver = ::dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  if (driver == nullptr) fail("libcuda.so.1 does not load for", name);
  if (void* symbol = real_dlsym()(driver, name)) return symbol;
  fail("no driver definition of", name);
}

}

extern "C" void* dlsym(void* handle, char const* symbol) {
  if (handle == RTLD_NEXT) {
    Dl_info from{};
    Dl_info self{};
    if (::dladdr(__builtin_return_address(0), &from) == 0 ||
        ::dladdr(reinterpret_cast<void const*>(&fail), &self) == 0 ||
        from.dli_fbase != self.dli_fbase)
      fail("dlsym(RTLD_NEXT) from another object for", symbol);
  }
  auto* const value = real_dlsym()(handle, symbol);
  if (value == nullptr || std::strcmp(symbol, "cuGetProcAddress_v2") != 0) return value;
  auto* const expected = real_get_proc_address.exchange(reinterpret_cast<GetProcAddress>(value));
  if (expected != nullptr && expected != reinterpret_cast<GetProcAddress>(value))
    fail("two definitions of", symbol);
  return reinterpret_cast<void*>(&counting_get_proc_address);
}

extern "C" CUresult CUDAAPI cuStreamSynchronize(CUstream stream) {
  static auto const call = real<CUresult (*)(CUstream)>("cuStreamSynchronize");
  ++waits;
  return call(stream);
}

extern "C" CUresult CUDAAPI cuEventSynchronize(CUevent event) {
  static auto const call = real<CUresult (*)(CUevent)>("cuEventSynchronize");
  ++waits;
  return call(event);
}

extern "C" CUresult CUDAAPI cuCtxSynchronize() {
  static auto const call = real<CUresult (*)()>("cuCtxSynchronize");
  ++waits;
  return call();
}

extern "C" CUresult CUDAAPI cuCtxSynchronize_v2(CUcontext context) {
  static auto const call = real<CUresult (*)(CUcontext)>("cuCtxSynchronize_v2");
  ++waits;
  return call(context);
}

extern "C" CUresult CUDAAPI cuMemGetInfo_v2(std::size_t* free_bytes, std::size_t* total_bytes) {
  static auto const call = real<CUresult (*)(std::size_t*, std::size_t*)>("cuMemGetInfo_v2");
  ++readings;
  return call(free_bytes, total_bytes);
}

extern "C" CUresult CUDAAPI cuMemsetD8Async(CUdeviceptr d, unsigned char v, std::size_t n,
                                            CUstream s) {
  static auto const call =
      real<CUresult (*)(CUdeviceptr, unsigned char, std::size_t, CUstream)>("cuMemsetD8Async");
  if (n) ++memsets;
  return call(d, v, n, s);
}

extern "C" CUresult CUDAAPI cuMemsetD16Async(CUdeviceptr d, unsigned short v, std::size_t n,
                                             CUstream s) {
  static auto const call =
      real<CUresult (*)(CUdeviceptr, unsigned short, std::size_t, CUstream)>("cuMemsetD16Async");
  if (n) ++memsets;
  return call(d, v, n, s);
}

extern "C" CUresult CUDAAPI cuMemsetD32Async(CUdeviceptr d, unsigned int v, std::size_t n,
                                             CUstream s) {
  static auto const call =
      real<CUresult (*)(CUdeviceptr, unsigned int, std::size_t, CUstream)>("cuMemsetD32Async");
  if (n) ++memsets;
  return call(d, v, n, s);
}

extern "C" CUresult CUDAAPI cuMemsetD8_v2(CUdeviceptr d, unsigned char v, std::size_t n) {
  static auto const call =
      real<CUresult (*)(CUdeviceptr, unsigned char, std::size_t)>("cuMemsetD8_v2");
  if (n) ++memsets;
  return call(d, v, n);
}

extern "C" CUresult CUDAAPI cuMemsetD32_v2(CUdeviceptr d, unsigned int v, std::size_t n) {
  static auto const call =
      real<CUresult (*)(CUdeviceptr, unsigned int, std::size_t)>("cuMemsetD32_v2");
  if (n) ++memsets;
  return call(d, v, n);
}

extern "C" void cugeo_geometry_cudf_test_cuda_calls(std::uint64_t* out) {
  out[0] = waits.load();
  out[1] = memsets.load();
  out[2] = readings.load();
  out[3] = lookups.load();
}

extern "C" void cugeo_geometry_cudf_test_cuda_calls_reset() {
  waits = 0;
  memsets = 0;
  readings = 0;
}
