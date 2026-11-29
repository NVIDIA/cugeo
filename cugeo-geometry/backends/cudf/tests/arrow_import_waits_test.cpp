// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// cugeo_geometry_cudf_table_import_arrow waits on the device at most twice per batch and
// once for the table, apart from the waits of the CugeoGeometryCuda calls it makes,
// for host, copied CUDA and borrowed CUDA batches, with one and with four
// groups of GeoArrow columns alike; an incremental import of host or CUDA
// batches waits in no begin, at most twice in each append and once in finish,
// and never reads a batch after its append returns (each is overwritten and
// freed then); the GeoArrow imports and exports of a batch make no CugeoGeometryCuda
// wait, so a source of three batches waits in CugeoGeometryCuda as often as one of a
// single batch (only the per-table decode of the columns it keeps waits
// there); a batch of no rows makes no CugeoGeometryCuda import; a capacity refusal
// while a GeoArrow export is held costs exactly one more wait, and the export
// is released only after the stream completes the copies out of it, as is the
// export of a selection of a column kept decoded whose STRING column cannot be
// built; the imports of a copied CUDA batch read its copies, held pending; a
// GeoArrow row the import refuses is CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH and publishes no
// table. The registered rows match the rows the test generates. A geometry
// source or gather publication of several columns waits once outside
// CugeoGeometryCuda, for all their NULL counts, and not at all for zero rows.
//
// Waits are counted by interposing the runtime and driver synchronization
// entry points. Built with ARROW_IMPORT_WAITS_DRIVER_SEAM, the test also
// counts the waits of the statically linked runtime in libcudf through an
// interposed dlsym and cuGetProcAddress, and fails unless libcudf's waits
// were reached through it; the sanitizer variants are built without the
// seam, whose dlsym refuses the sanitizer's own lookups.
// Producer readiness validates capture/process boundaries before recording,
// preserves caller stream/context ownership, and orders independently expected
// bytes on public cuDF's default stream. Gate-free runs check bytes, not order.
#include "arrow_import_test_support.hpp"

#include <cuda.h>
#include <cuda/stream_ref>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <sys/wait.h>
#include <cudf/scalar/scalar.hpp>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop/geometry_import.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>
#include <cugeo_geometry_cuda_test_support/stream_gate.hpp>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

std::atomic<bool> counting{false};
std::atomic<CUresult> producer_event_failure{CUDA_SUCCESS};
std::atomic<unsigned> producer_records{0};
std::atomic<unsigned> producer_context_queries{0};
std::atomic<bool> reject_context_queries{false};
std::atomic<std::uint64_t> waits{0};
std::atomic<std::uint64_t> sdk_waits{0};

// The gate fixture: while copy_gate is set, the first device-to-device copy
// cugeo-geometry-cudf enqueues waits behind the gate on its stream (gated_stream),
// and a cudaStreamSynchronize of that stream opens the gate before it waits,
// so the copy stays pending until cugeo-geometry-cudf synchronizes its stream.
std::atomic<cugeo::geometry::cuda::test_support::StreamGate*> copy_gate{nullptr};
std::atomic<cudaStream_t> gated_stream{nullptr};
std::atomic<int> gates_opened_by_sync{0};

// Depth of interposed runtime waits on this thread: the driver calls the
// shared runtime makes for them are not counted again.
thread_local int runtime_wait_depth = 0;

void count_wait(void const* caller) {
  if (!counting.load()) return;
  if (cugeo::geometry::cuda::test_support::called_from_sdk(caller)) ++sdk_waits;
  else ++waits;
}

struct RuntimeWait final {
  explicit RuntimeWait(void const* caller) {
    count_wait(caller);
    ++runtime_wait_depth;
  }
  RuntimeWait(RuntimeWait const&) = delete;
  RuntimeWait& operator=(RuntimeWait const&) = delete;
  ~RuntimeWait() { --runtime_wait_depth; }
};

using cugeo::geometry::cuda::test_support::next_symbol;

}

extern "C" CUresult CUDAAPI cuEventCreate(CUevent* event, unsigned flags) {
  if (auto const failure = producer_event_failure.load(); failure != CUDA_SUCCESS) return failure;
  return next_symbol<decltype(&cuEventCreate)>("cuEventCreate")(event, flags);
}

extern "C" CUresult CUDAAPI cuEventRecord(CUevent event, CUstream stream) {
  ++producer_records;
  return next_symbol<decltype(&cuEventRecord)>("cuEventRecord")(event, stream);
}

extern "C" CUresult CUDAAPI cuCtxGetCurrent(CUcontext* context) {
  ++producer_context_queries;
  // A forked probe must not enter the fork-unsafe driver even on a guard defect.
  if (reject_context_queries) return CUDA_ERROR_NOT_INITIALIZED;
  return next_symbol<decltype(&cuCtxGetCurrent)>("cuCtxGetCurrent")(context);
}

#if ARROW_IMPORT_WAITS_DRIVER_SEAM

namespace {

using GetProcAddress = CUresult (*)(char const*, void**, int, cuuint64_t,
                                    CUdriverProcAddressQueryResult*);
using GetProcAddressV1 = CUresult (*)(char const*, void**, int, cuuint64_t);

// The driver's exported cuGetProcAddress_v2, and the cuGetProcAddress
// entries it resolves, before and from CUDA 12.0.
std::atomic<GetProcAddress> real_get_proc_address{nullptr};
std::atomic<GetProcAddress> real_lookup{nullptr};
std::atomic<GetProcAddressV1> real_lookup_v1{nullptr};

CUresult counting_lookup(char const*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
CUresult counting_lookup_v1(char const*, void**, int, cuuint64_t);
std::atomic<bool> libcudf_waits_routed{false};

[[noreturn]] void seam_failure(std::string const& message) {
  std::cerr << "arrow_import_waits_test: " << message << '\n';
  std::abort();
}

// The driver waits counted through cuGetProcAddress, by signature:
// cuCtxSynchronize takes its context from CUDA 13.0.
enum class Wait { stream, event, context, context_of, copy, copy_to_host };

// Each driver entry a wait resolves to (per-thread default stream, or
// another version) gets a slot of its own, forwarding to that entry.
constexpr int kSlots = 4;

template <Wait kind, int slot>
std::atomic<void*> real_wait{nullptr};

template <Wait kind, int slot, typename... Args>
CUresult counted_driver_wait(Args... args) {
  if (runtime_wait_depth == 0) count_wait(__builtin_return_address(0));
  auto const real = reinterpret_cast<CUresult (*)(Args...)>(real_wait<kind, slot>.load());
  return real(args...);
}

template <Wait kind, int slot>
void* counting_entry() {
  if constexpr (kind == Wait::stream)
    return reinterpret_cast<void*>(&counted_driver_wait<kind, slot, CUstream>);
  else if constexpr (kind == Wait::event)
    return reinterpret_cast<void*>(&counted_driver_wait<kind, slot, CUevent>);
  else if constexpr (kind == Wait::context)
    return reinterpret_cast<void*>(&counted_driver_wait<kind, slot>);
  else if constexpr (kind == Wait::context_of)
    return reinterpret_cast<void*>(&counted_driver_wait<kind, slot, CUcontext>);
  else if constexpr (kind == Wait::copy)
    return reinterpret_cast<void*>(
        &counted_driver_wait<kind, slot, CUdeviceptr, CUdeviceptr, std::size_t>);
  else
    return reinterpret_cast<void*>(
        &counted_driver_wait<kind, slot, void*, CUdeviceptr, std::size_t>);
}

template <Wait kind, int slot = 0>
void route(void** entry, char const* symbol) {
  if constexpr (slot == kSlots) {
    seam_failure(std::string{"more driver entries for "} + symbol + " than counting slots");
  } else {
    void* expected = nullptr;
    if (real_wait<kind, slot>.compare_exchange_strong(expected, *entry) || expected == *entry) {
      *entry = counting_entry<kind, slot>();
      return;
    }
    route<kind, slot + 1>(entry, symbol);
  }
}

// Whether `address` lies in an object whose file name starts with prefix.
bool loaded_from(void const* address, std::string_view prefix) {
  Dl_info info{};
  if (::dladdr(address, &info) == 0 || info.dli_fname == nullptr) return false;
  std::string_view name{info.dli_fname};
  if (auto const slash = name.rfind('/'); slash != std::string_view::npos)
    name.remove_prefix(slash + 1);
  return name.starts_with(prefix);
}

// Replaces the entry cuGetProcAddress resolved for symbol with its counting
// entry, for the driver waits; cuGetProcAddress itself resolves to the
// counting lookup of its signature.
void route_entry(char const* symbol, void** entry, int version, void const* caller) {
  std::string_view const name{symbol};
  if (name == "cuStreamSynchronize") {
    route<Wait::stream>(entry, symbol);
    if (loaded_from(caller, "libcudf")) libcudf_waits_routed = true;
  } else if (name == "cuEventSynchronize") {
    route<Wait::event>(entry, symbol);
  } else if (name == "cuCtxSynchronize") {
    if (version >= 13000) route<Wait::context_of>(entry, symbol);
    else route<Wait::context>(entry, symbol);
  } else if (name == "cuMemcpy") {
    route<Wait::copy>(entry, symbol);
  } else if (name == "cuMemcpyDtoH") {
    route<Wait::copy_to_host>(entry, symbol);
  } else if (name == "cuGetProcAddress") {
    if (version >= 12000) {
      real_lookup.store(reinterpret_cast<GetProcAddress>(*entry));
      *entry = reinterpret_cast<void*>(&counting_lookup);
    } else {
      real_lookup_v1.store(reinterpret_cast<GetProcAddressV1>(*entry));
      *entry = reinterpret_cast<void*>(&counting_lookup_v1);
    }
  }
}

CUresult counting_get_proc_address(char const* symbol, void** entry, int version,
                                   cuuint64_t flags, CUdriverProcAddressQueryResult* found) {
  auto const status = real_get_proc_address.load()(symbol, entry, version, flags, found);
  if (status == CUDA_SUCCESS && entry != nullptr && *entry != nullptr)
    route_entry(symbol, entry, version, __builtin_return_address(0));
  return status;
}

CUresult counting_lookup(char const* symbol, void** entry, int version, cuuint64_t flags,
                         CUdriverProcAddressQueryResult* found) {
  auto const status = real_lookup.load()(symbol, entry, version, flags, found);
  if (status == CUDA_SUCCESS && entry != nullptr && *entry != nullptr)
    route_entry(symbol, entry, version, __builtin_return_address(0));
  return status;
}

CUresult counting_lookup_v1(char const* symbol, void** entry, int version, cuuint64_t flags) {
  auto const status = real_lookup_v1.load()(symbol, entry, version, flags);
  if (status == CUDA_SUCCESS && entry != nullptr && *entry != nullptr)
    route_entry(symbol, entry, version, __builtin_return_address(0));
  return status;
}

}

// dlsym, handing out counting_get_proc_address for the driver's
// cuGetProcAddress_v2. glibc answers RTLD_NEXT relative to its caller, which
// is this definition, so an RTLD_NEXT lookup from another object fails the
// test instead of getting the wrong answer; such lookups come from a
// sanitizer's injected library, and the sanitizer variants are built without
// this seam.
extern "C" void* dlsym(void* handle, char const* symbol) {
  using Lookup = void* (*)(void*, char const*);
  static auto const real = reinterpret_cast<Lookup>(::dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34"));
  if (real == nullptr) seam_failure("dlvsym found no dlsym@GLIBC_2.34");
  Dl_info from{};
  Dl_info self{};
  if (handle == RTLD_NEXT &&
      (::dladdr(__builtin_return_address(0), &from) == 0 ||
       ::dladdr(reinterpret_cast<void const*>(&seam_failure), &self) == 0 ||
       from.dli_fbase != self.dli_fbase))
    seam_failure(std::string{"dlsym(RTLD_NEXT, "} + symbol + ") from another object");
  auto* const value = real(handle, symbol);
  if (value == nullptr || std::string_view{symbol} != "cuGetProcAddress_v2") return value;
  auto* const expected = real_get_proc_address.exchange(reinterpret_cast<GetProcAddress>(value));
  if (expected != nullptr && expected != reinterpret_cast<GetProcAddress>(value))
    seam_failure("two cuGetProcAddress_v2 definitions");
  return reinterpret_cast<void*>(&counting_get_proc_address);
}

#endif

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  static auto const real = next_symbol<cudaError_t (*)(cudaStream_t)>("cudaStreamSynchronize");
  RuntimeWait const wait{__builtin_return_address(0)};
  if (auto* const gate = copy_gate.load(); gate != nullptr && stream == gated_stream.load()) {
    gate->open();
    ++gates_opened_by_sync;
  }
  return real(stream);
}

extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t event) {
  static auto const real = next_symbol<cudaError_t (*)(cudaEvent_t)>("cudaEventSynchronize");
  RuntimeWait const wait{__builtin_return_address(0)};
  return real(event);
}

extern "C" cudaError_t cudaDeviceSynchronize() {
  static auto const real = next_symbol<cudaError_t (*)()>("cudaDeviceSynchronize");
  RuntimeWait const wait{__builtin_return_address(0)};
  return real();
}

extern "C" CUresult cuStreamSynchronize(CUstream stream) {
  static auto const real = next_symbol<CUresult (*)(CUstream)>("cuStreamSynchronize");
  count_wait(__builtin_return_address(0));
  return real(stream);
}

extern "C" CUresult cuEventSynchronize(CUevent event) {
  static auto const real = next_symbol<CUresult (*)(CUevent)>("cuEventSynchronize");
  count_wait(__builtin_return_address(0));
  return real(event);
}

extern "C" CUresult cuCtxSynchronize() {
  static auto const real = next_symbol<CUresult (*)()>("cuCtxSynchronize");
  count_wait(__builtin_return_address(0));
  return real();
}

namespace {

// The release-ordering fixture: while it is on, each device-to-device copy
// cugeo-geometry-cudf enqueues waits behind a host function that sleeps, so it is
// still pending when the call returns; the import numbered
// `imports_until_refusal` is refused for capacity before CugeoGeometryCuda touches
// any stream; and each CugeoGeometryCuda result released (a GeoArrow export's
// storage among them) is checked against copy_done, recorded after the last
// of those copies. Their stream also holds stream-ordered CugeoGeometryCuda work,
// which a release need not wait for.
std::atomic<bool> delay_copies{false};
std::atomic<int> imports_until_refusal{0};
std::atomic<cudaStream_t> copy_stream{nullptr};
std::atomic<cudaEvent_t> copy_done{nullptr};
std::atomic<int> releases_checked{0};
std::atomic<int> releases_under_pending_copies{0};
// make_strings_column calls left until the one that throws std::bad_alloc,
// and the calls that threw.
std::atomic<int> strings_columns_until_failure{0};
std::atomic<int> strings_columns_failed{0};
// Whether the gated copy was still pending when make_strings_column threw.
std::atomic<bool> copy_pending_at_failure{false};
// CugeoGeometryCuda GeoArrow imports made while waits are counted.
std::atomic<std::uint64_t> sdk_imports{0};

void CUDART_CB sleep_on_stream(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }

bool device_memory(void const* pointer) {
  cudaPointerAttributes attributes{};
  return cudaPointerGetAttributes(&attributes, pointer) == cudaSuccess &&
         attributes.type == cudaMemoryTypeDevice;
}

}

extern "C" cudaError_t cudaMemcpyAsync(void* destination, void const* source, std::size_t bytes,
                                       cudaMemcpyKind kind, cudaStream_t stream) {
  static auto const real =
      next_symbol<cudaError_t (*)(void*, void const*, std::size_t, cudaMemcpyKind, cudaStream_t)>(
          "cudaMemcpyAsync");
  auto const delayed = delay_copies.load() && bytes != 0 &&
                       !cugeo::geometry::cuda::test_support::called_from_sdk(__builtin_return_address(0)) &&
                       device_memory(source) && device_memory(destination);
  if (delayed) {
    copy_stream = stream;
    if (auto* const gate = copy_gate.load(); gate != nullptr) {
      cudaStream_t none = nullptr;
      if (gated_stream.compare_exchange_strong(none, stream) && gate->hold(stream) != cudaSuccess)
        std::abort();
    } else if (cudaLaunchHostFunc(stream, sleep_on_stream, nullptr) != cudaSuccess) {
      std::abort();
    }
  }
  auto const status = real(destination, source, bytes, kind, stream);
  if (delayed && status == cudaSuccess) {
    if (copy_done.load() == nullptr) {
      cudaEvent_t event{};
      if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) std::abort();
      copy_done = event;
    }
    if (cudaEventRecord(copy_done.load(), stream) != cudaSuccess) std::abort();
  }
  return status;
}

extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_geometry_import_arrow_device(cugeo_geometry_cuda_context* context,
                                                           cugeo_geometry_cuda_cuda_geoarrow_desc const* desc,
                                                           cugeo_geometry_cuda_geometry** geometry,
                                                           cugeo_geometry_cuda_stats* stats,
                                                           cugeo_geometry_cuda_diagnostic* diagnostic) {
  static auto const real =
      next_symbol<cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_context*, cugeo_geometry_cuda_cuda_geoarrow_desc const*,
                                   cugeo_geometry_cuda_geometry**, cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*)>(
          "cugeo_geometry_cuda_geometry_import_arrow_device");
  if (counting.load()) ++sdk_imports;
  if (imports_until_refusal.load() > 0 && --imports_until_refusal == 0) return CUGEO_GEOMETRY_CUDA_CAPACITY;
  return real(context, desc, geometry, stats, diagnostic);
}

extern "C" void cugeo_geometry_cuda_result_release(cugeo_geometry_cuda_result* result) {
  static auto const real = next_symbol<void (*)(cugeo_geometry_cuda_result*)>("cugeo_geometry_cuda_result_release");
  if (auto* const done = copy_done.load(); delay_copies.load() && copy_stream.load() != nullptr) {
    ++releases_checked;
    if (cudaEventQuery(done) != cudaSuccess) ++releases_under_pending_copies;
  }
  real(result);
}

// libcudf's make_strings_column, which throws std::bad_alloc on the call
// strings_columns_until_failure counts down to. It forwards to the definition
// behind this one, found under the name dladdr reports for it.
std::unique_ptr<::cudf::column> cudf::make_strings_column(
    ::cudf::size_type num_strings, std::unique_ptr<::cudf::column> offsets_column,
    rmm::device_buffer&& chars_buffer, ::cudf::size_type null_count, rmm::device_buffer&& null_mask) {
  using Make = std::unique_ptr<::cudf::column> (*)(::cudf::size_type, std::unique_ptr<::cudf::column>,
                                                 rmm::device_buffer&&, ::cudf::size_type,
                                                 rmm::device_buffer&&);
  static auto const real = [] {
    Dl_info self{};
    if (::dladdr(reinterpret_cast<void const*>(static_cast<Make>(&::cudf::make_strings_column)),
                 &self) == 0 ||
        self.dli_sname == nullptr) {
      std::cerr << "arrow_import_waits_test: dladdr found no name for make_strings_column\n";
      std::abort();
    }
    return next_symbol<Make>(self.dli_sname);
  }();
  if (strings_columns_until_failure.load() > 0 && --strings_columns_until_failure == 0) {
    ++strings_columns_failed;
    auto const stream = gated_stream.load();
    copy_pending_at_failure = stream != nullptr && cudaStreamQuery(stream) == cudaErrorNotReady;
    throw std::bad_alloc{};
  }
  return real(num_strings, std::move(offsets_column), std::move(chars_buffer), null_count,
              std::move(null_mask));
}

namespace {

enum class Type { text, binary, decimal, boolean, integer, seconds, point, linestring };

// One column of a generated table: its Arrow format and how its rows look.
struct Column final {
  std::string name;
  Type type;
  int seed;
};

// Row `row` of batch `batch` of a column: nullopt is NULL. Every type but
// Int64, which is not nullable, has NULLs in batch 0; even seeds also in
// batch 2, so a batch with and one without a bitmap meet.
bool present(Column const& column, int batch, int row) {
  if (column.type == Type::integer || column.type == Type::point) return true;
  if (column.type == Type::linestring) return row % 16 == 0;
  if (batch == 0) return (row + column.seed) % 7 != 0;
  if (batch == 2 && column.seed % 2 == 0) return (row + column.seed) % 5 != 0;
  return true;
}

std::int64_t number(Column const& column, int batch, int row) {
  auto const magnitude = std::int64_t{batch} * 100'000 + row * 37 + column.seed;
  return row % 2 == 0 ? magnitude : -magnitude;
}

std::string payload(Column const& column, int batch, int row) {
  if (row % 11 == 3) return "";
  return "b" + std::to_string(batch) + "r" + std::to_string(row) + "s" +
         std::to_string(column.seed) + std::string(static_cast<std::size_t>(row % 4), 'x');
}

template <typename T>
void put(std::vector<std::uint8_t>& out, T value) {
  auto const* begin = reinterpret_cast<std::uint8_t const*>(&value);
  out.insert(out.end(), begin, begin + sizeof(T));
}

// The Arrow buffers of `rows` rows of a column preceded by `lead` rows the
// batch slices away: NULL and filled with other bytes, so a read that misses
// the slice offset sees them.
struct Buffers final {
  std::vector<std::vector<std::uint8_t>> buffers;
  std::int64_t null_count{};
};

Buffers arrow_buffers(Column const& column, int batch, int lead, int rows) {
  auto const total = lead + rows;
  std::vector<std::uint8_t> validity(static_cast<std::size_t>(total + 7) / 8, 0);
  std::int64_t nulls{};
  for (int row = 0; row < rows; ++row) {
    if (present(column, batch, row)) {
      validity[static_cast<std::size_t>(lead + row) / 8] |=
          static_cast<std::uint8_t>(1u << ((lead + row) % 8));
    } else {
      ++nulls;
    }
  }
  Buffers out;
  out.null_count = nulls;
  out.buffers.push_back(column.type == Type::integer ? std::vector<std::uint8_t>{} : validity);
  switch (column.type) {
    case Type::text:
    case Type::binary: {
      std::vector<std::uint8_t> offsets;
      std::vector<std::uint8_t> chars(5, '#');
      auto const wide = column.type == Type::binary;
      auto offset = [&](std::int64_t value) {
        if (wide) put(offsets, value);
        else put(offsets, static_cast<std::int32_t>(value));
      };
      for (int row = 0; row < lead; ++row) offset(static_cast<std::int64_t>(row));
      offset(static_cast<std::int64_t>(chars.size()));
      for (int row = 0; row < rows; ++row) {
        auto const text = present(column, batch, row) ? payload(column, batch, row) : "null";
        chars.insert(chars.end(), text.begin(), text.end());
        offset(static_cast<std::int64_t>(chars.size()));
      }
      out.buffers.push_back(std::move(offsets));
      out.buffers.push_back(std::move(chars));
      break;
    }
    case Type::decimal: {
      std::vector<std::uint8_t> values;
      for (int row = -lead; row < rows; ++row) {
        auto const value = row < 0 ? std::int64_t{1} << 62 : number(column, batch, row);
        put(values, value);
        put(values, value < 0 ? std::int64_t{-1} : std::int64_t{0});
      }
      out.buffers.push_back(std::move(values));
      break;
    }
    case Type::boolean: {
      std::vector<std::uint8_t> bits(static_cast<std::size_t>(total + 7) / 8, 0xff);
      for (int row = 0; row < rows; ++row) {
        auto const at = static_cast<std::size_t>(lead + row);
        if (number(column, batch, row) % 3 != 0) bits[at / 8] &= static_cast<std::uint8_t>(~(1u << (at % 8)));
      }
      out.buffers.push_back(std::move(bits));
      break;
    }
    case Type::integer:
    case Type::seconds: {
      std::vector<std::uint8_t> values;
      for (int row = -lead; row < rows; ++row)
        put(values, row < 0 ? std::int64_t{-7} : number(column, batch, row));
      out.buffers.push_back(std::move(values));
      break;
    }
    case Type::point:
    case Type::linestring: break;
  }
  return out;
}

// The x (axis 0) or y (axis 1) coordinates of a GeoArrow point column,
// after `lead` points the parent's offset slices away.
std::vector<std::uint8_t> coordinates(Column const& column, int batch, int lead, int rows,
                                      int axis) {
  std::vector<std::uint8_t> values;
  for (int row = -lead; row < rows; ++row)
    put(values, row < 0 ? -1.0
                        : axis == 0 ? static_cast<double>(number(column, batch, row))
                                    : static_cast<double>(batch) + 0.5);
  return values;
}

// The ISO WKB of a point.
std::string wkb_point(double x, double y) {
  std::vector<std::uint8_t> out{1};
  put(out, std::uint32_t{1});
  put(out, x);
  put(out, y);
  return {out.begin(), out.end()};
}

// The vertices of each present row of a GeoArrow linestring column; a NULL
// row has none.
constexpr int kVertices = 16;

// Vertex `vertex` of row `row` of batch `batch` of a linestring column.
std::pair<double, double> vertex(Column const& column, int batch, int row, int vertex) {
  return {static_cast<double>(number(column, batch, row) + vertex),
          static_cast<double>(batch) + 0.5};
}

// The ISO WKB of a linestring row.
std::string wkb_linestring(Column const& column, int batch, int row) {
  std::vector<std::uint8_t> out{1};
  put(out, std::uint32_t{2});
  put(out, static_cast<std::uint32_t>(kVertices));
  for (int at = 0; at < kVertices; ++at) {
    auto const [x, y] = vertex(column, batch, row, at);
    put(out, x);
    put(out, y);
  }
  return {out.begin(), out.end()};
}

// `ARROW:extension:name` `extension` with empty metadata, in the C data
// interface encoding.
std::string geoarrow_metadata(std::string_view extension) {
  std::string out;
  auto const add = [&](std::string_view part) {
    auto const size = static_cast<std::int32_t>(part.size());
    out.append(reinterpret_cast<char const*>(&size), sizeof(size));
    out.append(part);
  };
  std::int32_t const pairs = 2;
  out.append(reinterpret_cast<char const*>(&pairs), sizeof(pairs));
  add("ARROW:extension:name");
  add(extension);
  add("ARROW:extension:metadata");
  add("{}");
  return out;
}

char const* format(Type type) {
  switch (type) {
    case Type::text: return "u";
    case Type::binary: return "Z";
    case Type::decimal: return "d:12,2";
    case Type::boolean: return "b";
    case Type::integer: return "l";
    case Type::seconds: return "tss:";
    case Type::point: return "+s";
    case Type::linestring: return "+l";
  }
  return "";
}

// One batch of `columns`: `rows` rows after `lead` sliced ones, in host or
// CUDA memory. Owns every pointer it hands out.
class Batch final {
 public:
  Batch(std::vector<Column> const& columns, int batch, int lead, int rows, bool cuda)
      : cuda_{cuda} {
    schemas_.resize(columns.size());
    arrays_.resize(columns.size());
    for (std::size_t index = 0; index < columns.size(); ++index) {
      auto const& column = columns[index];
      auto& schema = schemas_[index];
      schema.format = format(column.type);
      schema.name = column.name.c_str();
      schema.flags = column.type == Type::integer ? 0 : ARROW_FLAG_NULLABLE;
      schema.release = release_schema;
      schema_pointers_.push_back(&schema);
      if (column.type == Type::point) {
        point(schema, arrays_[index], column, batch, lead, rows);
        array_pointers_.push_back(&arrays_[index]);
        continue;
      }
      if (column.type == Type::linestring) {
        linestring(schema, arrays_[index], column, batch, lead, rows);
        array_pointers_.push_back(&arrays_[index]);
        continue;
      }
      auto contents = arrow_buffers(column, batch, lead, rows);
      auto& pointers = pointers_.emplace_back();
      for (auto& buffer : contents.buffers) pointers.push_back(place(std::move(buffer)));
      auto& array = arrays_[index];
      array.length = rows;
      array.offset = lead;
      array.null_count = contents.null_count;
      array.n_buffers = static_cast<std::int64_t>(pointers.size());
      array.buffers = pointers.data();
      array.release = release_array;
      array_pointers_.push_back(&array);
    }
    root_schema_.format = "+s";
    root_schema_.name = "";
    root_schema_.n_children = static_cast<std::int64_t>(columns.size());
    root_schema_.children = schema_pointers_.data();
    root_schema_.release = release_schema;
    auto& root = device_.array;
    root.length = rows;
    root.n_buffers = 1;
    root.buffers = root_buffers_;
    root.n_children = static_cast<std::int64_t>(columns.size());
    root.children = array_pointers_.data();
    root.release = release_array;
    device_.device_id = cuda ? 0 : -1;
    device_.device_type = cuda ? ARROW_DEVICE_CUDA : ARROW_DEVICE_CPU;
    // The batch is registered ready (no sync event): a pageable upload may
    // still be in flight on the legacy stream when cudaMemcpy returns.
    if (cuda) expect(cudaDeviceSynchronize() == cudaSuccess, "uploads complete");
  }
  Batch(Batch const&) = delete;
  Batch& operator=(Batch const&) = delete;
  ~Batch() {
    for (auto* pointer : device_buffers_) cudaFree(pointer);
  }

  ArrowSchema const* schema() const { return &root_schema_; }
  ArrowDeviceArray const& device() const { return device_; }
  // Overwrites every buffer, so a later read of the batch reads other rows.
  void overwrite() {
    for (auto& buffer : host_) std::memset(buffer.data(), 0xa5, buffer.size());
    for (std::size_t at = 0; at < device_buffers_.size(); ++at)
      expect(cudaMemset(device_buffers_[at], 0xa5, device_sizes_[at]) == cudaSuccess,
             "overwrite a device buffer");
    if (cuda_) expect(cudaDeviceSynchronize() == cudaSuccess, "overwrites complete");
  }

 private:
  // A GeoArrow point column: a struct of x and y Float64 children.
  void point(ArrowSchema& schema, ArrowArray& array, Column const& column, int batch, int lead,
             int rows) {
    schema.metadata = metadata_.emplace_back(geoarrow_metadata("geoarrow.point")).data();
    schema.flags = 0;
    auto& child_schemas = child_schemas_.emplace_back(2);
    auto& child_schema_pointers = child_schema_pointers_.emplace_back();
    auto& child_arrays = child_arrays_.emplace_back(2);
    auto& child_array_pointers = child_array_pointers_.emplace_back();
    for (int axis = 0; axis < 2; ++axis) {
      auto& child_schema = child_schemas[static_cast<std::size_t>(axis)];
      child_schema.format = "g";
      child_schema.name = axis == 0 ? "x" : "y";
      child_schema.release = release_schema;
      child_schema_pointers.push_back(&child_schema);
      auto& pointers = pointers_.emplace_back();
      pointers.push_back(nullptr);
      pointers.push_back(place(coordinates(column, batch, lead, rows, axis)));
      auto& child = child_arrays[static_cast<std::size_t>(axis)];
      child.length = lead + rows;
      child.n_buffers = 2;
      child.buffers = pointers.data();
      child.release = release_array;
      child_array_pointers.push_back(&child);
    }
    schema.n_children = 2;
    schema.children = child_schema_pointers.data();
    auto& pointers = pointers_.emplace_back();
    pointers.push_back(nullptr);
    array.length = rows;
    array.offset = lead;
    array.n_buffers = 1;
    array.buffers = pointers.data();
    array.n_children = 2;
    array.children = child_array_pointers.data();
    array.release = release_array;
  }

  // A GeoArrow linestring column: a list of x and y Float64 structs,
  // kVertices per present row and per row of the `lead` (vertices at -1, so
  // a read that misses the slice offset sees them), NULL rows empty.
  void linestring(ArrowSchema& schema, ArrowArray& array, Column const& column, int batch,
                  int lead, int rows) {
    schema.metadata = metadata_.emplace_back(geoarrow_metadata("geoarrow.linestring")).data();
    auto const contents = arrow_buffers(column, batch, lead, rows);
    std::vector<std::uint8_t> offsets;
    std::array<std::vector<std::uint8_t>, 2> axes;
    std::int32_t count = 0;
    for (int row = -lead; row < rows; ++row) {
      put(offsets, count);
      if (row >= 0 && !present(column, batch, row)) continue;
      for (int at = 0; at < kVertices; ++at, ++count) {
        auto const [x, y] = row < 0 ? std::pair{-1.0, -1.0} : vertex(column, batch, row, at);
        put(axes[0], x);
        put(axes[1], y);
      }
    }
    put(offsets, count);
    auto& vertex_schema = child_schemas_.emplace_back(1).front();
    auto& vertex_schema_pointer = child_schema_pointers_.emplace_back(1, &vertex_schema);
    auto& vertex_array = child_arrays_.emplace_back(1).front();
    auto& vertex_array_pointer = child_array_pointers_.emplace_back(1, &vertex_array);
    auto& axis_schemas = child_schemas_.emplace_back(2);
    auto& axis_schema_pointers = child_schema_pointers_.emplace_back();
    auto& axis_arrays = child_arrays_.emplace_back(2);
    auto& axis_array_pointers = child_array_pointers_.emplace_back();
    for (std::size_t axis = 0; axis < 2; ++axis) {
      auto& axis_schema = axis_schemas[axis];
      axis_schema.format = "g";
      axis_schema.name = axis == 0 ? "x" : "y";
      axis_schema.release = release_schema;
      axis_schema_pointers.push_back(&axis_schema);
      auto& pointers = pointers_.emplace_back();
      pointers.push_back(nullptr);
      pointers.push_back(place(std::move(axes[axis])));
      auto& child = axis_arrays[axis];
      child.length = count;
      child.n_buffers = 2;
      child.buffers = pointers.data();
      child.release = release_array;
      axis_array_pointers.push_back(&child);
    }
    vertex_schema.format = "+s";
    vertex_schema.name = "vertices";
    vertex_schema.n_children = 2;
    vertex_schema.children = axis_schema_pointers.data();
    vertex_schema.release = release_schema;
    auto& vertex_pointers = pointers_.emplace_back();
    vertex_pointers.push_back(nullptr);
    vertex_array.length = count;
    vertex_array.n_buffers = 1;
    vertex_array.buffers = vertex_pointers.data();
    vertex_array.n_children = 2;
    vertex_array.children = axis_array_pointers.data();
    vertex_array.release = release_array;
    schema.n_children = 1;
    schema.children = vertex_schema_pointer.data();
    auto& pointers = pointers_.emplace_back();
    pointers.push_back(place(contents.buffers.front()));
    pointers.push_back(place(std::move(offsets)));
    array.length = rows;
    array.offset = lead;
    array.null_count = contents.null_count;
    array.n_buffers = 2;
    array.buffers = pointers.data();
    array.n_children = 1;
    array.children = vertex_array_pointer.data();
    array.release = release_array;
  }

  void const* place(std::vector<std::uint8_t> buffer) {
    if (buffer.empty()) return nullptr;
    if (!cuda_) return host_.emplace_back(std::move(buffer)).data();
    void* device = nullptr;
    expect(cudaMalloc(&device, buffer.size()) == cudaSuccess, "device buffer");
    expect(cudaMemcpy(device, buffer.data(), buffer.size(), cudaMemcpyHostToDevice) == cudaSuccess,
           "upload buffer");
    device_buffers_.push_back(device);
    device_sizes_.push_back(buffer.size());
    return device;
  }

  bool cuda_;
  std::vector<ArrowSchema> schemas_;
  std::vector<ArrowSchema*> schema_pointers_;
  std::vector<ArrowArray> arrays_;
  std::vector<ArrowArray*> array_pointers_;
  std::deque<std::vector<void const*>> pointers_;
  std::deque<std::vector<std::uint8_t>> host_;
  std::deque<std::string> metadata_;
  std::deque<std::vector<ArrowSchema>> child_schemas_;
  std::deque<std::vector<ArrowSchema*>> child_schema_pointers_;
  std::deque<std::vector<ArrowArray>> child_arrays_;
  std::deque<std::vector<ArrowArray*>> child_array_pointers_;
  std::vector<void*> device_buffers_;
  std::vector<std::size_t> device_sizes_;
  ArrowSchema root_schema_{};
  void const* root_buffers_[1]{};
  ArrowDeviceArray device_{};
};

// Registers `batches` with `owner` as their storage owner, counting the
// waits the call makes, and returns its status; the caller's owner reference
// is dropped on return.
cugeo_geometry_cudf_status import_status(cugeo_geometry_cudf_context* context, std::deque<Batch> const& batches, bool copy,
                           Owner& owner, std::uint64_t& counted, std::uint64_t& sdk_counted,
                           cugeo_geometry_cudf_table*& table, cugeo_geometry_cudf_diagnostic& diag) {
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = 0;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  std::vector<cugeo_geometry_cudf_cuda_access> accesses(batches.size(), access);
  std::vector<ArrowDeviceArray> devices;
  for (auto const& batch : batches) devices.push_back(batch.device());
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_table_import_desc);
  descriptor.flags = copy ? CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY : 0;
  descriptor.schema = batches.front().schema();
  descriptor.batch_count = devices.size();
  descriptor.batches = devices.data();
  descriptor.batch_access = accesses.data();
  descriptor.storage_owner = owner.value;
  descriptor.input_id = bytes("arrow");
  descriptor.row_domain_name = bytes("arrow-rows");
  table = nullptr;
  diag = diagnostic();
  waits = 0;
  sdk_waits = 0;
  sdk_imports = 0;
  counting = true;
  auto const status = cugeo_geometry_cudf_table_import_arrow(context, &descriptor, &table, &diag);
  counting = false;
  owner.drop();
  counted = waits.load();
  sdk_counted = sdk_waits.load();
  return status;
}

// import_status of a registration that must succeed: its table.
cugeo_geometry_cudf_table* import_counted(cugeo_geometry_cudf_context* context, std::deque<Batch> const& batches, bool copy,
                            Owner& owner, std::uint64_t& counted, std::uint64_t& sdk_counted,
                            std::string const& label) {
  cugeo_geometry_cudf_table* table = nullptr;
  auto diag = diagnostic();
  require(import_status(context, batches, copy, owner, counted, sdk_counted, table, diag), diag,
          label);
  return table;
}

struct Shape final {
  int lead;
  int rows;
};

// The waits outside CugeoGeometryCuda of an incremental registration: of its
// most waiting append and of its finish.
struct IncrementalWaits final {
  std::uint64_t append{};
  std::uint64_t finish{};
};

// Registers the batches of `shapes` through cugeo_geometry_cudf_table_import_arrow_begin,
// one append per batch and finish, building each batch just before its
// append and overwriting and freeing it once the append returns, counting
// the waits of each call; begin waits on nothing.
cugeo_geometry_cudf_table* import_incremental(cugeo_geometry_cudf_context* context, std::vector<Column> const& set,
                                std::vector<Shape> const& shapes, bool cuda,
                                IncrementalWaits& counted, std::uint64_t& sdk_counted,
                                std::string const& label) {
  Batch const schema_source{set, 0, 0, 0, false};
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_import_begin_desc);
  descriptor.schema = schema_source.schema();
  descriptor.input_id = bytes("arrow");
  descriptor.row_domain_name = bytes("arrow-rows");
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  access.device_ordinal = 0;
  access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
  counted = {};
  sdk_counted = 0;
  sdk_imports = 0;
  auto const count = [&](auto&& call) {
    waits = 0;
    sdk_waits = 0;
    counting = true;
    auto const status = call();
    counting = false;
    sdk_counted += sdk_waits.load();
    return std::pair{status, waits.load()};
  };
  cugeo_geometry_cudf_arrow_import* import = nullptr;
  auto diag = diagnostic();
  auto const [begun, begin_waits] =
      count([&] { return cugeo_geometry_cudf_table_import_arrow_begin(context, &descriptor, &import, &diag); });
  require(begun, diag, label + ": begin");
  expect(begin_waits == 0, label + ": begin waits " + std::to_string(begin_waits) + " times");
  struct Release final {
    cugeo_geometry_cudf_arrow_import* value;
    ~Release() { cugeo_geometry_cudf_arrow_import_release(value); }
  } release{import};
  for (std::size_t at = 0; at < shapes.size(); ++at) {
    Batch batch{set, static_cast<int>(at), shapes[at].lead, shapes[at].rows, cuda};
    diag = diagnostic();
    auto const [appended, append_waits] = count([&] {
      return cugeo_geometry_cudf_table_import_arrow_append(import, &batch.device(), cuda ? &access : nullptr,
                                             &diag);
    });
    require(appended, diag, label + ": append " + std::to_string(at));
    counted.append = std::max(counted.append, append_waits);
    batch.overwrite();
  }
  cugeo_geometry_cudf_table* table = nullptr;
  diag = diagnostic();
  auto const [finished, finish_waits] =
      count([&] { return cugeo_geometry_cudf_table_import_arrow_finish(import, &table, &diag); });
  require(finished, diag, label + ": finish");
  counted.finish = finish_waits;
  return table;
}

// Column `ordinal` of `table`, read through a selection (which exports a
// GeoArrow column the table keeps decoded), holds the rows of `column` in the
// batches of `shapes`, in order.
void check_column(cugeo_geometry_cudf_table* table, std::uint64_t ordinal, Column const& column,
                  std::vector<Shape> const& shapes, std::string const& label) {
  cugeo_geometry_cudf_table* selected = nullptr;
  auto diag = diagnostic();
  auto const all = every_row(table);
  require(cugeo_geometry_cudf_table_select_source_columns(table, &ordinal, 1, &all, &selected, &diag), diag,
          label + ": select");
  struct Release final {
    cugeo_geometry_cudf_table* value;
    ~Release() { cugeo_geometry_cudf_table_release(value); }
  } release{selected};
  auto view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_cuda_column_view);
  diag = diagnostic();
  require(cugeo_geometry_cudf_table_borrow_column_cuda(selected, 0, &view, &diag), diag, label + ": borrow");
  std::vector<std::pair<int, int>> rows;
  for (std::size_t batch = 0; batch < shapes.size(); ++batch)
    for (int row = 0; row < shapes[batch].rows; ++row) rows.emplace_back(static_cast<int>(batch), row);
  auto const where = [&](std::size_t at) {
    return label + " " + column.name + " batch " + std::to_string(rows[at].first) + " row " +
           std::to_string(rows[at].second);
  };
  expect(view.row_count == rows.size(), label + " " + column.name + ": the batches' rows");
  std::int64_t nulls{};
  for (auto const& [batch, row] : rows) nulls += present(column, batch, row) ? 0 : 1;
  std::vector<std::uint8_t> bitmap;
  if (nulls == 0) {
    expect(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID,
           label + " " + column.name + ": no NULL, no bitmap");
  } else {
    expect(view.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
           label + " " + column.name + ": a bitmap of its NULLs");
    bitmap = download<std::uint8_t>(view.validity.data, view.validity.byte_length,
                                    producer_stream(view));
  }
  auto const valid = [&](std::size_t at) {
    if (bitmap.empty()) return true;
    auto const bit = view.validity.bit_offset + at;
    return ((bitmap[bit / 8] >> (bit % 8)) & 1) != 0;
  };
  std::vector<std::int32_t> offsets;
  std::vector<std::uint8_t> chars;
  std::vector<std::int64_t> wide;
  std::vector<std::uint8_t> narrow;
  switch (column.type) {
    case Type::text:
    case Type::binary:
    case Type::point:
    case Type::linestring:
      expect(view.offset_width == 4, label + " " + column.name + ": Int32 offsets");
      offsets = download<std::int32_t>(view.offsets, rows.size() + 1, producer_stream(view));
      chars = download<std::uint8_t>(view.chars, view.chars_bytes, producer_stream(view));
      break;
    case Type::boolean:
      narrow = download<std::uint8_t>(view.values, rows.size(), producer_stream(view));
      break;
    default: wide = download<std::int64_t>(view.values, rows.size(), producer_stream(view)); break;
  }
  for (std::size_t at = 0; at < rows.size(); ++at) {
    auto const [batch, row] = rows[at];
    auto const is_present = present(column, batch, row);
    expect(valid(at) == is_present, where(at) + ": validity");
    if (!is_present) continue;
    auto const value = number(column, batch, row);
    switch (column.type) {
      case Type::text:
      case Type::binary:
      case Type::point:
      case Type::linestring: {
        auto const expected =
            column.type == Type::point
                ? wkb_point(static_cast<double>(value), static_cast<double>(batch) + 0.5)
            : column.type == Type::linestring ? wkb_linestring(column, batch, row)
                                              : payload(column, batch, row);
        auto const begin = static_cast<std::size_t>(offsets[at]);
        auto const end = static_cast<std::size_t>(offsets[at + 1]);
        expect(begin <= end && end <= chars.size(), where(at) + ": offsets in the chars");
        expect(std::string(chars.begin() + static_cast<std::ptrdiff_t>(begin),
                           chars.begin() + static_cast<std::ptrdiff_t>(end)) ==
                   expected,
               where(at) + ": bytes");
        break;
      }
      case Type::boolean:
        expect(narrow[at] == (value % 3 == 0 ? 1 : 0), where(at) + ": Boolean");
        break;
      case Type::seconds: expect(wide[at] == value * 1000, where(at) + ": milliseconds"); break;
      default: expect(wide[at] == value, where(at) + ": value"); break;
    }
  }
}

std::vector<Column> columns(int groups) {
  std::vector<Column> out;
  for (int group = 0; group < groups; ++group) {
    auto const suffix = std::to_string(group);
    out.push_back({"text" + suffix, Type::text, 7 * group});
    out.push_back({"binary" + suffix, Type::binary, 7 * group + 1});
    out.push_back({"decimal" + suffix, Type::decimal, 7 * group + 2});
    out.push_back({"flag" + suffix, Type::boolean, 7 * group + 3});
    out.push_back({"integer" + suffix, Type::integer, 7 * group + 4});
    out.push_back({"seconds" + suffix, Type::seconds, 7 * group + 5});
    out.push_back({"point" + suffix, Type::point, 7 * group + 6});
  }
  return out;
}

// The waits of registrations with 1 and with 4 groups of columns: outside
// the SDK, equal for both, and in the SDK for each.
struct Waits final {
  std::uint64_t outside;
  std::array<std::uint64_t, 2> sdk;
};

// Registers the batches of `shapes` with 1 and with 4 groups of columns and
// returns their waits, after checking that the wide one waited as often
// outside the SDK as the narrow one and that both tables hold the batches'
// rows.
Waits waits_of(cugeo_geometry_cudf_context* context, std::vector<Shape> const& shapes, bool cuda, bool copy,
               std::string const& label) {
  std::optional<std::uint64_t> narrow;
  std::array<std::uint64_t, 2> sdk{};
  for (auto const groups : {1, 4}) {
    auto const set = columns(groups);
    std::deque<Batch> batches;
    for (std::size_t batch = 0; batch < shapes.size(); ++batch)
      batches.emplace_back(set, static_cast<int>(batch), shapes[batch].lead, shapes[batch].rows, cuda);
    auto const name = label + " with " + std::to_string(set.size()) + " columns";
    std::uint64_t counted{};
    std::uint64_t sdk_counted{};
    Owner owner;
    auto* table = import_counted(context, batches, copy, owner, counted, sdk_counted, name);
    std::cout << "arrow_import_waits_test: " << name << ": " << counted << " waits, "
              << sdk_counted << " in CugeoGeometryCuda\n";
    sdk[groups == 1 ? 0 : 1] = sdk_counted;
    for (std::size_t ordinal = 0; ordinal < set.size(); ++ordinal)
      check_column(table, ordinal, set[ordinal], shapes, name);
    cugeo_geometry_cudf_table_release(table);
    expect(owner.releases() == 1, name + ": the owner is released once with the table");
    if (!narrow) {
      narrow = counted;
    } else {
      expect(counted == *narrow, name + ": " + std::to_string(counted) + " waits, as " +
                                     std::to_string(*narrow) + " with " +
                                     std::to_string(columns(1).size()) + " columns");
    }
  }
  expect(*narrow != 0, label + ": the registration's waits are counted");
  return {*narrow, sdk};
}

// Registers the batches of `shapes` incrementally with 1 and with 4 groups of
// columns: each append waits at most twice and finish at most once, the
// wide registration waits as often as the narrow one, and both tables hold
// the batches' rows.
void incremental_waits(cugeo_geometry_cudf_context* context, std::vector<Shape> const& shapes, bool cuda,
                       std::string const& label) {
  std::optional<IncrementalWaits> narrow;
  for (auto const groups : {1, 4}) {
    auto const set = columns(groups);
    auto const name = label + " with " + std::to_string(set.size()) + " columns";
    IncrementalWaits counted;
    std::uint64_t sdk_counted{};
    auto* table = import_incremental(context, set, shapes, cuda, counted, sdk_counted, name);
    std::cout << "arrow_import_waits_test: " << name << ": " << counted.append
              << " waits at most per append, " << counted.finish << " in finish, " << sdk_counted
              << " in CugeoGeometryCuda\n";
    for (std::size_t ordinal = 0; ordinal < set.size(); ++ordinal)
      check_column(table, ordinal, set[ordinal], shapes, name);
    cugeo_geometry_cudf_table_release(table);
    expect(counted.append <= 2,
           name + ": " + std::to_string(counted.append) + " waits in an append, beyond two");
    expect(counted.finish <= 1,
           name + ": " + std::to_string(counted.finish) + " waits in finish, beyond one");
    if (!narrow) {
      narrow = counted;
    } else {
      expect(counted.append == narrow->append && counted.finish == narrow->finish,
             name + ": waits as with " + std::to_string(columns(1).size()) + " columns");
    }
  }
  expect(narrow->append != 0, label + ": the appends' waits are counted");
}

void bounded_waits(cugeo_geometry_cudf_context* context) {
  std::vector<Shape> const one{{3, 70}};
  std::vector<Shape> const three{{0, 37}, {0, 0}, {5, 45}};
  for (auto const& [cuda, copy] : {std::pair{false, false}, std::pair{true, true}}) {
    auto const kind = std::string{cuda ? "a copied CUDA source" : "a host source"};
    std::vector<Waits> counted;
    for (auto const* shapes : {&one, &three}) {
      auto const label = kind + " of " + std::to_string(shapes->size()) + " batches";
      counted.push_back(waits_of(context, *shapes, cuda, copy, label));
      expect(counted.back().outside <= 2 * shapes->size() + 1,
             label + ": " + std::to_string(counted.back().outside) +
                 " waits, beyond twice per batch and once");
      incremental_waits(context, *shapes, cuda, "incremental " + label);
    }
    for (std::size_t wide = 0; wide < 2; ++wide)
      expect(counted[0].sdk[wide] == counted[1].sdk[wide],
             kind + " with " + std::to_string(columns(wide == 0 ? 1 : 4).size()) + " columns: " +
                 std::to_string(counted[1].sdk[wide]) + " CugeoGeometryCuda waits for 3 batches, " +
                 std::to_string(counted[0].sdk[wide]) + " for 1: a batch's GeoArrow columns wait");
  }
  auto const counted = waits_of(context, one, true, false, "a borrowed CUDA batch").outside;
  expect(counted <= 3, "a borrowed CUDA batch: " + std::to_string(counted) +
                           " waits, beyond twice for its batch and once");
}

// Batches of no rows, unsliced and sliced to empty, with GeoArrow point and
// linestring columns register from host, copied CUDA and borrowed CUDA
// memory, and incrementally from host and CUDA memory, without a CugeoGeometryCuda
// import or wait; beside batches with rows, only those batches import their
// GeoArrow columns.
void empty_batch_waits(cugeo_geometry_cudf_context* context) {
  std::vector<Column> const set{{"text0", Type::text, 0},
                                {"point0", Type::point, 6},
                                {"linestring0", Type::linestring, 13}};
  constexpr std::uint64_t kGeoArrowColumns = 2;
  std::vector<std::vector<Shape>> const cases{{{0, 0}}, {{3, 0}}, {{0, 37}, {4, 0}, {5, 45}}};
  for (auto const& [cuda, copy] :
       {std::pair{false, false}, std::pair{true, true}, std::pair{true, false}}) {
    auto const kind = std::string{!cuda ? "a host source" : copy ? "a copied CUDA source"
                                                                 : "a borrowed CUDA source"};
    for (auto const& shapes : cases) {
      if (cuda && !copy && shapes.size() != 1) continue;
      std::uint64_t filled{};
      std::string label = kind + " of batches of";
      for (auto const& shape : shapes) {
        filled += shape.rows == 0 ? 0 : 1;
        label += " " + std::to_string(shape.rows) + " rows after " + std::to_string(shape.lead);
      }
      std::deque<Batch> batches;
      for (std::size_t batch = 0; batch < shapes.size(); ++batch)
        batches.emplace_back(set, static_cast<int>(batch), shapes[batch].lead, shapes[batch].rows,
                             cuda);
      std::uint64_t counted{};
      std::uint64_t sdk_counted{};
      Owner owner;
      auto* table = import_counted(context, batches, copy, owner, counted, sdk_counted, label);
      std::cout << "arrow_import_waits_test: " << label << ": " << counted << " waits, "
                << sdk_counted << " in CugeoGeometryCuda, " << sdk_imports.load()
                << " CugeoGeometryCuda imports\n";
      for (std::size_t ordinal = 0; ordinal < set.size(); ++ordinal)
        check_column(table, ordinal, set[ordinal], shapes, label);
      cugeo_geometry_cudf_table_release(table);
      expect(owner.releases() == 1, label + ": the owner is released once with the table");
      expect(sdk_imports.load() == filled * kGeoArrowColumns,
             label + ": " + std::to_string(sdk_imports.load()) +
                 " CugeoGeometryCuda imports, one per GeoArrow column of each batch with rows");
      if (filled == 0)
        expect(sdk_counted == 0, label + ": " + std::to_string(sdk_counted) +
                                     " CugeoGeometryCuda waits for batches of no rows");
      expect(counted <= 2 * shapes.size() + 1,
             label + ": " + std::to_string(counted) + " waits, beyond twice per batch and once");
      if (cuda && !copy) continue;
      auto const name = "incremental " + label;
      IncrementalWaits incremental;
      std::uint64_t incremental_sdk{};
      auto* appended =
          import_incremental(context, set, shapes, cuda, incremental, incremental_sdk, name);
      for (std::size_t ordinal = 0; ordinal < set.size(); ++ordinal)
        check_column(appended, ordinal, set[ordinal], shapes, name);
      cugeo_geometry_cudf_table_release(appended);
      expect(sdk_imports.load() == filled * kGeoArrowColumns,
             name + ": " + std::to_string(sdk_imports.load()) +
                 " CugeoGeometryCuda imports, one per GeoArrow column of each batch with rows");
      if (filled == 0)
        expect(incremental_sdk == 0, name + ": " + std::to_string(incremental_sdk) +
                                         " CugeoGeometryCuda waits for batches of no rows");
      expect(incremental.append <= 2 && incremental.finish <= 1,
             name + ": " + std::to_string(incremental.append) + " waits in an append and " +
                 std::to_string(incremental.finish) + " in finish, beyond two and one");
    }
  }
}

// One host batch of 200,000 rows of `set` registers within `spatial_bytes`
// of CugeoGeometryCuda budget, a budget inside the range where CugeoGeometryCuda refuses
// the call `refused` while an earlier export is held and the call fits once
// it is released: `imports` CugeoGeometryCuda imports (a refused import is made
// twice), exactly one release, one more wait than the batch's two and the
// table's one.
void budget_waits(std::vector<Column> const& set, std::uint64_t spatial_bytes,
                  std::string const& refused, std::uint64_t imports) {
  constexpr int kRows = 200'000;
  Context context{64 * kMiB, 1'000'000, spatial_bytes};
  std::vector<Shape> const shapes{{0, kRows}};
  std::deque<Batch> batches;
  batches.emplace_back(set, 0, 0, kRows, false);
  auto const label = "a refused " + refused + " within " + std::to_string(spatial_bytes) +
                     " CugeoGeometryCuda bytes";
  std::uint64_t counted{};
  std::uint64_t sdk_counted{};
  Owner owner;
  auto* table = import_counted(context.value, batches, false, owner, counted, sdk_counted, label);
  std::cout << "arrow_import_waits_test: " << label << ": " << counted << " waits, "
            << sdk_counted << " in CugeoGeometryCuda, " << sdk_imports.load()
            << " CugeoGeometryCuda imports\n";
  for (std::size_t ordinal = 0; ordinal < set.size(); ++ordinal)
    check_column(table, ordinal, set[ordinal], shapes, label);
  cugeo_geometry_cudf_table_release(table);
  expect(owner.releases() == 1, label + ": the owner is released once with the table");
  expect(sdk_imports.load() == imports,
         label + ": " + std::to_string(sdk_imports.load()) + " CugeoGeometryCuda imports, not " +
             std::to_string(imports));
  expect(counted == 4, label + ": " + std::to_string(counted) +
                           " waits, not twice for its batch, once and one release");
}

// One host batch of 5,000,000 rows of an integer and a native point column,
// whose import is estimated past a context's 1 GiB device_memory_limit,
// registers in row slices: each slice makes one CugeoGeometryCuda import, so the
// imports count the slices, at least two, and the registration waits at most
// twice per slice and once for the table.
void sliced_waits() {
  constexpr int kRows = 5'000'000;
  cugeo::geometry::cudf::test::NativeContext context{
      {.input_device_bytes = std::uint64_t{1} << 30,
       .spatial_device_bytes = std::uint64_t{1} << 30,
       .device_memory_limit_bytes = CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES}};
  std::vector<Column> const set{{"integer0", Type::integer, 4}, {"point0", Type::point, 6}};
  std::vector<Shape> const shapes{{0, kRows}};
  std::deque<Batch> batches;
  batches.emplace_back(set, 0, 0, kRows, false);
  std::string const label = "a host batch registered in row slices under a device memory limit";
  std::uint64_t counted{};
  std::uint64_t sdk_counted{};
  Owner owner;
  auto* table = import_counted(context.value, batches, false, owner, counted, sdk_counted, label);
  auto const slices = sdk_imports.load();
  std::cout << "arrow_import_waits_test: " << label << ": " << counted << " waits, " << slices
            << " CugeoGeometryCuda imports\n";
  for (std::size_t ordinal = 0; ordinal < set.size(); ++ordinal)
    check_column(table, ordinal, set[ordinal], shapes, label);
  cugeo_geometry_cudf_table_release(table);
  expect(owner.releases() == 1, label + ": the owner is released once with the table");
  expect(slices >= 2, label + ": " + std::to_string(slices) + " CugeoGeometryCuda imports, not slices");
  expect(counted <= 2 * slices + 1, label + ": " + std::to_string(counted) +
                                        " waits, beyond twice per slice and once");
}

// Two GeoArrow point columns register when CugeoGeometryCuda refuses the second
// import for capacity while the first export is held and the copy out of it
// is still pending: the export's storage, freed without stream ordering, is
// released only once the stream has completed, after one more wait.
void release_waits() {
  constexpr int kRows = 1000;
  Context context;
  std::vector<Column> const set{{"point0", Type::point, 6}, {"point1", Type::point, 13}};
  std::vector<Shape> const shapes{{0, kRows}};
  std::deque<Batch> batches;
  batches.emplace_back(set, 0, 0, kRows, false);
  std::string const label = "a refused import while a copy out of a held export is pending";
  releases_checked = 0;
  releases_under_pending_copies = 0;
  imports_until_refusal = 2;
  delay_copies = true;
  std::uint64_t counted{};
  std::uint64_t sdk_counted{};
  Owner owner;
  auto* table = import_counted(context.value, batches, false, owner, counted, sdk_counted, label);
  delay_copies = false;
  auto const stream = copy_stream.exchange(nullptr);
  std::cout << "arrow_import_waits_test: " << label << ": " << counted << " waits, "
            << releases_checked.load() << " results released\n";
  expect(stream != nullptr, label + ": the copy out of the export was delayed");
  expect(imports_until_refusal.load() == 0, label + ": the second import was refused");
  expect(releases_checked.load() >= 1, label + ": the export was released");
  expect(releases_under_pending_copies.load() == 0,
         label + ": " + std::to_string(releases_under_pending_copies.load()) +
             " results released while the copies were pending");
  expect(counted == 4, label + ": " + std::to_string(counted) +
                           " waits, not twice for its batch, once and one release");
  for (std::size_t ordinal = 0; ordinal < set.size(); ++ordinal)
    check_column(table, ordinal, set[ordinal], shapes, label);
  cugeo_geometry_cudf_table_release(table);
  expect(owner.releases() == 1, label + ": the owner is released once with the table");
}

// A selection of a GeoArrow point column the table keeps decoded fails with
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED when its STRING column cannot be built while the
// copy out of its export is held pending behind a gate: the export is
// released only after cugeo-geometry-cudf synchronizes the stream, whose
// interposed wait opens the gate. The next selection reads the column's
// rows.
void selection_release_on_failure() {
  constexpr int kRows = 1000;
  Context context;
  std::vector<Column> const set{{"point0", Type::point, 6}};
  std::vector<Shape> const shapes{{0, kRows}};
  std::deque<Batch> batches;
  batches.emplace_back(set, 0, 0, kRows, false);
  std::string const label = "a refused selection while a copy out of its export is pending";
  std::uint64_t counted{};
  std::uint64_t sdk_counted{};
  Owner owner;
  auto* table = import_counted(context.value, batches, false, owner, counted, sdk_counted, label);
  releases_checked = 0;
  releases_under_pending_copies = 0;
  strings_columns_failed = 0;
  copy_pending_at_failure = false;
  gates_opened_by_sync = 0;
  cugeo::geometry::cuda::test_support::StreamGate gate;
  copy_gate = &gate;
  strings_columns_until_failure = 1;
  delay_copies = true;
  std::uint64_t const ordinal = 0;
  cugeo_geometry_cudf_table* selected = nullptr;
  auto diag = diagnostic();
  auto const all = every_row(table);
  auto const status =
      cugeo_geometry_cudf_table_select_source_columns(table, &ordinal, 1, &all, &selected, &diag);
  delay_copies = false;
  strings_columns_until_failure = 0;
  copy_gate = nullptr;
  auto const expired = gate.expired();
  gate.open();
  auto const stream = gated_stream.exchange(nullptr);
  copy_stream = nullptr;
  if (stream != nullptr) expect(cudaStreamSynchronize(stream) == cudaSuccess, label + ": stream");
  expect(status == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
         label + ": status " + std::to_string(status) + ", not CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED");
  expect(selected == nullptr, label + ": no table");
  expect(strings_columns_failed.load() == 1, label + ": the STRING column was refused once");
  expect(stream != nullptr, label + ": the copy out of the export was held at the gate");
  expect(copy_pending_at_failure.load(),
         label + ": the copy was pending when the STRING column was refused");
  expect(!expired, label + ": the gate did not expire");
  expect(releases_checked.load() >= 1, label + ": the export was released");
  expect(releases_under_pending_copies.load() == 0,
         label + ": " + std::to_string(releases_under_pending_copies.load()) +
             " results released while the copies were pending");
  expect(gates_opened_by_sync.load() == 1,
         label + ": the stream's synchronization opened the gate once");
  check_column(table, ordinal, set[0], shapes, label);
  cugeo_geometry_cudf_table_release(table);
  expect(owner.releases() == 1, label + ": the owner is released once with the table");
}

void order_cudf_producer(cugeo_geometry_cudf_context* context, bool held_copies) {
  CUcontext incoming{};
  expect(cuCtxGetCurrent(&incoming) == CUDA_SUCCESS && incoming != nullptr, "producer current context");
  CUstream producer{};
  expect(cuStreamCreate(&producer, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "owned producer stream");
  auto diag = diagnostic();
  auto call = [&](CUstream stream, cugeo_geometry_cudf_status expected) {
    auto const records_before = producer_records.load();
    auto const status = cugeo_geometry_cudf_context_order_cudf_producer(
        context, reinterpret_cast<std::uintptr_t>(stream), &diag);
    expect(status == expected && diag.status == expected, "producer handoff status: " + std::to_string(status));
    if (expected == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH || expected == CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH ||
        expected == CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) {
      expect(producer_records == records_before, "handoff validation precedes event recording");
    }
  };
  auto unchanged = [&](CUcontext expected) {
    CUcontext current{};
    expect(cuCtxGetCurrent(&current) == CUDA_SUCCESS && current == expected, "handoff preserves incoming context");
  };
  int* source{};
  int* seen{};
  expect(cudaMalloc(&source, sizeof(int)) == cudaSuccess, "producer value allocation");
  expect(cudaMallocHost(&seen, sizeof(int)) == cudaSuccess, "consumer readback allocation");
  expect(cudaMemsetAsync(source, 0, sizeof(int), producer) == cudaSuccess &&
         cudaStreamSynchronize(producer) == cudaSuccess, "initial producer value");
  auto const consumer = ::cuda::stream_ref{::cudf::get_default_stream()}.get();
  {
    std::unique_ptr<cugeo::geometry::cuda::test_support::StreamGate> gate;
    if (held_copies) {
      gate = std::make_unique<cugeo::geometry::cuda::test_support::StreamGate>(producer);
      expect(gate->wait_entered(), "producer reaches gate");
    }
    expect(cudaMemsetAsync(source, 0x35, sizeof(int), producer) == cudaSuccess, "queued producer write");
    call(producer, CUGEO_GEOMETRY_CUDF_SUCCESS);
    unchanged(incoming);
    expect(cudaMemcpyAsync(seen, source, sizeof(int), cudaMemcpyDeviceToHost, consumer) == cudaSuccess,
           "cuDF default-stream consumer");
    if (gate) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      expect(cudaStreamQuery(consumer) == cudaErrorNotReady && gate->held(), "consumer waits for producer");
      gate->open();
    }
    expect(cudaStreamSynchronize(consumer) == cudaSuccess && (!gate || !gate->expired()),
           "consumer completes after producer");
    expect(*seen == 0x35353535, "consumer reads all producer bytes");
  }
  expect(cudaFreeHost(seen) == cudaSuccess && cudaFree(source) == cudaSuccess, "value storage released");
  for (auto const failure : {CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_INVALID_VALUE}) {
    producer_event_failure = failure;
    auto const status = cugeo_geometry_cudf_context_order_cudf_producer(
        context, reinterpret_cast<std::uintptr_t>(producer), &diag);
    producer_event_failure = CUDA_SUCCESS;
    expect(status == (failure == CUDA_ERROR_OUT_OF_MEMORY ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED : CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH) &&
           diag.status == status, "native event failure classified by typed CUresult");
    unchanged(incoming);
  }
  call(producer, CUGEO_GEOMETRY_CUDF_SUCCESS);
  call(nullptr, CUGEO_GEOMETRY_CUDF_SUCCESS);
  call(CU_STREAM_PER_THREAD, CUGEO_GEOMETRY_CUDF_SUCCESS);
  expect(cuCtxSetCurrent(nullptr) == CUDA_SUCCESS, "clear current context");
  call(producer, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  unchanged(nullptr);
  expect(cuCtxSetCurrent(incoming) == CUDA_SUCCESS, "restore primary context");
  CUcontext foreign{};
  expect(cuCtxCreate(&foreign, nullptr, 0, 0) == CUDA_SUCCESS, "owned foreign context on same device");
  CUstream foreign_stream{};
  expect(cuStreamCreate(&foreign_stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "owned foreign stream");
  call(foreign_stream, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  unchanged(foreign);
  expect(cuCtxSetCurrent(incoming) == CUDA_SUCCESS, "restore selected context");
  call(foreign_stream, CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH);
  unchanged(incoming);
  expect(cuCtxSetCurrent(foreign) == CUDA_SUCCESS && cuStreamDestroy(foreign_stream) == CUDA_SUCCESS &&
         cuCtxDestroy(foreign) == CUDA_SUCCESS && cuCtxSetCurrent(incoming) == CUDA_SUCCESS,
         "release foreign owners and restore context");
  expect(cuStreamBeginCapture(producer, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS, "producer capture begins");
  call(producer, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
  unchanged(incoming);
  CUgraph graph{};
  expect(cuStreamEndCapture(producer, &graph) == CUDA_SUCCESS && graph != nullptr,
         "refusal preserves producer capture");
  expect(cuGraphDestroy(graph) == CUDA_SUCCESS, "release captured graph");
  if (consumer == nullptr || consumer == cudaStreamLegacy) {
    CUstream blocking{};
    expect(cuStreamCreate(&blocking, CU_STREAM_DEFAULT) == CUDA_SUCCESS, "owned blocking capture stream");
    expect(cuStreamBeginCapture(blocking, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS,
           "blocking-stream capture begins");
    call(producer, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    unchanged(incoming);
    expect(cuStreamEndCapture(blocking, &graph) == CUDA_SUCCESS && graph != nullptr,
           "refusal preserves blocking-stream capture");
    expect(cuGraphDestroy(graph) == CUDA_SUCCESS && cuStreamDestroy(blocking) == CUDA_SUCCESS,
           "release blocking capture owners");
  } else {
    expect(cuStreamBeginCapture(consumer, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS, "default-stream capture begins");
    call(producer, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT);
    expect(cuStreamEndCapture(consumer, &graph) == CUDA_SUCCESS && graph != nullptr,
           "refusal preserves default-stream capture");
    expect(cuGraphDestroy(graph) == CUDA_SUCCESS, "release default-stream graph");
  }
  auto child = fork();
  expect(child >= 0, "fork process guard witness");
  if (child == 0) {
    reject_context_queries = true;
    auto const queries_before = producer_context_queries.load();
    auto const status = cugeo_geometry_cudf_context_order_cudf_producer(context, reinterpret_cast<std::uintptr_t>(producer), &diag);
    _exit(status == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH && diag.status == status &&
                  producer_context_queries == queries_before ? 0 : 1);
  }
  int child_status{};
  expect(waitpid(child, &child_status, 0) == child && WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0,
         "foreign process refused before CUDA");
  expect(cuStreamSynchronize(producer) == CUDA_SUCCESS && cuStreamDestroy(producer) == CUDA_SUCCESS,
         "producer stays usable and caller releases it");
  unchanged(incoming);
}

// GeoArrow point and linestring columns of a copied CUDA batch, unsliced and
// sliced (its list offsets rebased), register with every copy cugeo-geometry-cudf
// enqueues held behind a sleeping host function: the stream-ordered imports,
// given no sync_event, read the copies, not the buffers before them.
void ordered_after_copies(cugeo_geometry_cudf_context* context) {
  std::vector<Column> const set{{"point0", Type::point, 6}, {"linestring0", Type::linestring, 13}};
  for (auto const lead : {0, 5}) {
    std::vector<Shape> const shapes{{lead, 70}};
    std::deque<Batch> batches;
    batches.emplace_back(set, 0, lead, 70, true);
    auto const label = "a copied CUDA batch after " + std::to_string(lead) +
                       " sliced rows, its copies delayed";
    releases_checked = 0;
    releases_under_pending_copies = 0;
    delay_copies = true;
    std::uint64_t counted{};
    std::uint64_t sdk_counted{};
    Owner owner;
    auto* table = import_counted(context, batches, true, owner, counted, sdk_counted, label);
    delay_copies = false;
    auto const stream = copy_stream.exchange(nullptr);
    expect(stream != nullptr, label + ": the copies were delayed");
    for (std::size_t ordinal = 0; ordinal < set.size(); ++ordinal)
      check_column(table, ordinal, set[ordinal], shapes, label);
    cugeo_geometry_cudf_table_release(table);
    expect(owner.releases() == 1, label + ": the owner is released once with the table");
  }
}

// Writes `bytes` over a batch buffer in host or CUDA memory before the batch
// is registered.
void overwrite(void const* buffer, void const* bytes, std::size_t size, bool cuda) {
  if (!cuda) {
    std::memcpy(const_cast<void*>(buffer), bytes, size);
    return;
  }
  expect(cudaMemcpy(const_cast<void*>(buffer), bytes, size, cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaDeviceSynchronize() == cudaSuccess,
         "overwrite a CUDA batch buffer");
}

// A native GeoArrow column with a row CugeoGeometryCuda's import refuses is
// CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH (api.h) and publishes no table, from host and copied
// CUDA batches: a non-finite coordinate, found by the import's vertex pass,
// and offsets that decrease between rows so that the valid rows overlap,
// found by its scan, after which the import writes nothing past the outputs
// the child lengths size (the memcheck variant checks it). An incremental
// import's append of such a batch fails with it, and so does its finish.
void refused_rows(cugeo_geometry_cudf_context* context) {
  constexpr int kRows = 64;
  std::vector<Column> const set{{"text0", Type::text, 0}, {"linestring0", Type::linestring, 13}};
  for (auto const cuda : {false, true}) {
    for (auto const overlap : {false, true}) {
      std::deque<Batch> batches;
      batches.emplace_back(set, 0, 0, kRows, cuda);
      auto const& line = *batches.front().device().array.children[1];
      if (overlap) {
        // Rows 0, 16, 32 and 48 are present; each then spans the whole
        // coordinate child, and NULL row 1 decreases.
        std::vector<std::int32_t> offsets(kRows + 1);
        for (std::size_t j = 0; j < offsets.size(); ++j)
          offsets[j] = j % 16 == 1 || j == kRows ? 4 * kVertices : 0;
        overwrite(line.buffers[1], offsets.data(), offsets.size() * 4, cuda);
      } else {
        double const nan = std::numeric_limits<double>::quiet_NaN();
        auto const* x = static_cast<double const*>(line.children[0]->children[0]->buffers[1]);
        overwrite(x + kVertices + 3, &nan, sizeof nan, cuda);
      }
      auto const label = std::string{cuda ? "a copied CUDA batch" : "a host batch"} + " with " +
                         (overlap ? "decreasing GeoArrow offsets" : "a NaN GeoArrow coordinate");
      std::uint64_t counted{};
      std::uint64_t sdk_counted{};
      cugeo_geometry_cudf_table* table = nullptr;
      auto diag = diagnostic();
      Owner owner;
      auto const status =
          import_status(context, batches, cuda, owner, counted, sdk_counted, table, diag);
      expect(status == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
             label + ": status " + std::to_string(status) + ", not CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH: " +
                 diag.message);
      expect(table == nullptr, label + ": no table");
      expect(owner.releases() == 1, label + ": the owner is released once");

      auto const incremental = "incremental " + label;
      auto begin = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_import_begin_desc);
      begin.schema = batches.front().schema();
      begin.input_id = bytes("arrow");
      begin.row_domain_name = bytes("arrow-rows");
      auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
      access.device_ordinal = 0;
      access.producer_kind = CUGEO_GEOMETRY_CUDF_PRODUCER_READY;
      cugeo_geometry_cudf_arrow_import* import = nullptr;
      diag = diagnostic();
      require(cugeo_geometry_cudf_table_import_arrow_begin(context, &begin, &import, &diag), diag,
              incremental + ": begin");
      diag = diagnostic();
      auto const appended = cugeo_geometry_cudf_table_import_arrow_append(
          import, &batches.front().device(), cuda ? &access : nullptr, &diag);
      expect(appended == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
             incremental + ": append status " + std::to_string(appended) +
                 ", not CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH: " + diag.message);
      diag = diagnostic();
      auto const finished = cugeo_geometry_cudf_table_import_arrow_finish(import, &table, &diag);
      expect(finished == CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH && table == nullptr,
             incremental + ": finish status " + std::to_string(finished) +
                 ", not CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH and no table");
      cugeo_geometry_cudf_arrow_import_release(import);
    }
  }
}

// cugeo_geometry_cudf_table_geometry_source and cugeo_geometry_cudf_table_gather_geometry read every
// published column's NULL count back with one wait outside CugeoGeometryCuda, and
// with none for zero rows (cugeo-geometry-gpu-engineering "Batched readback").
// The row-state lease releases and the gather's own evidence reads wait in
// CugeoGeometryCuda and are not budgeted here.
void geometry_publication_waits(cugeo_geometry_cudf_context* context) {
  std::vector<Column> const set{{"point0", Type::point, 6}, {"point1", Type::point, 13},
                                {"point2", Type::point, 20}};
  auto const info_of = [](cugeo_geometry_cudf_table* table) {
    auto info = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    auto diag = diagnostic();
    require(cugeo_geometry_cudf_table_get_info(table, &info, &diag), diag, "table info");
    return info;
  };
  auto const outside = [](auto&& call) {
    waits = 0;
    sdk_waits = 0;
    counting = true;
    call();
    counting = false;
    return waits.load();
  };
  for (auto const rows : {37, 0}) {
    auto const label = "a geometry publication of " + std::to_string(rows) + " rows";
    std::uint64_t const wanted = rows == 0 ? 0 : 1;
    std::deque<Batch> batches;
    batches.emplace_back(set, 0, 0, rows, false);
    Owner owner;
    std::uint64_t imported{};
    std::uint64_t sdk_imported{};
    auto* source = import_counted(context, batches, false, owner, imported, sdk_imported, label);
    auto diag = diagnostic();
    for (auto const& ordinals : {std::vector<std::uint64_t>{2, 0, 1}, std::vector<std::uint64_t>{1, 2}}) {
      cugeo_geometry_cudf_table* selected{};
      auto const counted = outside([&] {
        require(cugeo_geometry_cudf_table_geometry_source(source, ordinals.data(), ordinals.size(), &selected, &diag),
                diag, label + ": geometry source");
      });
      std::cout << "arrow_import_waits_test: " << label << ", geometry source of " << ordinals.size()
                << " columns: " << counted << " waits\n";
      expect(counted == wanted, label + ": geometry source of " + std::to_string(ordinals.size()) +
                                    " columns waits " + std::to_string(counted) + " times outside CugeoGeometryCuda");
      for (std::size_t i = 0; i < ordinals.size(); ++i)
        check_column(selected, i, set[ordinals[i]], {{0, rows}}, label + ": geometry source");
      cugeo_geometry_cudf_table_release(selected);
    }
    std::vector<std::uint64_t> positions;
    if (rows != 0) positions = {2, std::numeric_limits<std::uint64_t>::max(), 0, 2};
    std::uint64_t* map_rows{};
    expect(cudaMalloc(&map_rows, std::max<std::size_t>(positions.size(), 1) * sizeof(std::uint64_t)) == cudaSuccess &&
               cudaMemcpy(map_rows, positions.data(), positions.size() * sizeof(std::uint64_t),
                          cudaMemcpyHostToDevice) == cudaSuccess,
           "geometry map upload");
    ArrowSchema map_schema{};
    map_schema.format = "L";
    map_schema.name = "position";
    map_schema.release = [](ArrowSchema* value) { value->release = nullptr; };
    void const* map_buffers[]{nullptr, map_rows};
    ArrowDeviceArray map{};
    map.array.length = static_cast<std::int64_t>(positions.size());
    map.array.n_buffers = 2;
    map.array.buffers = map_buffers;
    map.array.release = [](ArrowArray* value) { value->release = nullptr; };
    map.device_type = ARROW_DEVICE_CUDA;
    map.device_id = 0;
    auto const identity = info_of(source);
    cugeo_geometry_cudf_table* gathered{};
    auto const counted = outside([&] {
      require(cugeo_geometry_cudf_table_gather_geometry(source, &identity, &map_schema, &map, &gathered, &diag), diag,
              label + ": gather");
    });
    std::cout << "arrow_import_waits_test: " << label << ", gather of 3 columns: " << counted << " waits\n";
    expect(counted == wanted, label + ": gather of 3 columns waits " + std::to_string(counted) +
                                  " times outside CugeoGeometryCuda");
    expect(info_of(gathered).row_count == positions.size(), label + ": gather keeps every occurrence");
    cugeo_geometry_cudf_table_release(gathered);
    expect(cudaFree(map_rows) == cudaSuccess, "geometry map release");
    cugeo_geometry_cudf_table_release(source);
    expect(owner.releases() == 1, label + ": the owner is released once with the source");
  }
}

// The same one-readback publication budget applies to mixed columns; repeated
// gathers must consume sealed storage facts (GPU engineering "Facts once per column").
void mixed_geometry_publication_waits(cugeo_geometry_cudf_context* context) {
  std::vector<std::uint8_t> chars;
  std::vector<std::int32_t> offsets{0};
  Column const lines{"edges", Type::linestring, 13};
  for (int row = 0; row < 4097; ++row) {
    auto value = wkb_linestring(lines, 0, row);
    if (row % 2) value = std::string("\1\6\0\0\0\0\0\0\0", 9);
    chars.insert(chars.end(), value.begin(), value.end());
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  auto const metadata = geoarrow_metadata("geoarrow.wkb");
  void const* buffers[]{nullptr, offsets.data(), chars.data()};
  std::array<ArrowSchema, 3> fields{};
  std::array<ArrowArray, 3> arrays{};
  std::array<ArrowSchema*, 3> field_pointers{};
  std::array<ArrowArray*, 3> array_pointers{};
  std::array<char const*, 3> const names{"locations", "edges", "secondary"};
  for (std::size_t i = 0; i < fields.size(); ++i) {
    fields[i].format = "z";
    fields[i].name = names[i];
    fields[i].metadata = metadata.data();
    fields[i].release = release_schema;
    arrays[i].length = 4097;
    arrays[i].n_buffers = 3;
    arrays[i].buffers = buffers;
    arrays[i].release = release_array;
    field_pointers[i] = &fields[i];
    array_pointers[i] = &arrays[i];
  }
  ArrowSchema schema{};
  schema.format = "+s";
  schema.n_children = fields.size();
  schema.children = field_pointers.data();
  schema.release = release_schema;
  void const* root_buffers[]{nullptr};
  ArrowDeviceArray batch{};
  batch.device_type = ARROW_DEVICE_CPU;
  batch.array.length = 4097;
  batch.array.n_buffers = 1;
  batch.array.buffers = root_buffers;
  batch.array.n_children = arrays.size();
  batch.array.children = array_pointers.data();
  batch.array.release = release_array;
  Owner owner;
  auto access = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_cuda_access);
  auto descriptor = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_arrow_table_import_desc);
  descriptor.schema = &schema;
  descriptor.batch_count = 1;
  descriptor.batches = &batch;
  descriptor.batch_access = &access;
  descriptor.storage_owner = owner.value;
  descriptor.flags = CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_COPY;
  descriptor.input_id = bytes("mixed");
  descriptor.row_domain_name = bytes("rows");
  auto diag = diagnostic();
  cugeo_geometry_cudf_table* encoded{};
  require(cugeo_geometry_cudf_table_import_arrow(context, &descriptor, &encoded, &diag), diag, "mixed WKB import");
  std::array<std::uint64_t, 3> const ordinals{0, 1, 2};
  cugeo_geometry_cudf_table* decoded{};
  require(cugeo_geometry_cudf_table_geometry_source(encoded, ordinals.data(), ordinals.size(), &decoded, &diag),
          diag, "mixed WKB decode and retention");
  cugeo_geometry_cudf_table_release(encoded);
  cugeo_geometry_cudf_table* source{};
  waits = 0;
  counting = true;
  auto status = cugeo_geometry_cudf_table_geometry_source(decoded, ordinals.data(), ordinals.size(), &source, &diag);
  counting = false;
  require(status, diag, "mixed geometry retention");
  expect(waits == 1, "mixed retention batches admission and NULL counts in one wait");
  cugeo_geometry_cudf_table_release(decoded);
  auto* original = source;
  cugeo_geometry_cudf_table_retain(original);
  std::array<std::uint64_t, 3> const positions{1, 0, 1};
  std::uint64_t* device_rows{};
  expect(cudaMalloc(&device_rows, sizeof(positions)) == cudaSuccess &&
             cudaMemcpy(device_rows, positions.data(), sizeof(positions), cudaMemcpyHostToDevice) == cudaSuccess,
         "mixed occurrence map upload");
  ArrowSchema map_schema{};
  map_schema.format = "L";
  map_schema.release = release_schema;
  void const* map_buffers[]{nullptr, device_rows};
  ArrowDeviceArray map{};
  map.device_type = ARROW_DEVICE_CUDA;
  map.device_id = 0;
  map.array.length = positions.size();
  map.array.n_buffers = 2;
  map.array.buffers = map_buffers;
  map.array.release = release_array;
  for (int round = 0; round < 4; ++round) {
    auto* input = round % 2 ? original : source;
    auto identity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_table_info);
    require(cugeo_geometry_cudf_table_get_info(input, &identity, &diag), diag, "mixed gather identity");
    cugeo_geometry_cudf_table* gathered{};
    waits = 0;
    counting = true;
    status = cugeo_geometry_cudf_table_gather_geometry(input, &identity, &map_schema, &map, &gathered, &diag);
    counting = false;
    require(status, diag, "mixed gather");
    expect(waits == 1, "repeated and transitive mixed gathers keep one publication wait");
    cugeo_geometry_cudf_table_release(source);
    source = gathered;
  }
  cugeo_geometry_cudf_table_release(source);
  cugeo_geometry_cudf_table_release(original);
  expect(cudaFree(device_rows) == cudaSuccess, "mixed occurrence map release");
}

#if ARROW_IMPORT_WAITS_DRIVER_SEAM
// A libcudf call known to wait (the concatenation of STRING columns reads
// the chars size back) is counted, outside CugeoGeometryCuda.
void libcudf_waits_counted() {
  auto const piece = ::cudf::make_column_from_scalar(::cudf::string_scalar{"abc"}, 3);
  std::vector<::cudf::column_view> const pieces{piece->view(), piece->view()};
  expect(cudaDeviceSynchronize() == cudaSuccess, "pieces ready");
  waits = 0;
  sdk_waits = 0;
  counting = true;
  auto const whole = ::cudf::concatenate(pieces);
  counting = false;
  expect(whole->size() == 6, "libcudf concatenation");
  expect(waits.load() >= 1 && sdk_waits.load() == 0,
         "libcudf's STRING concatenation counts " + std::to_string(waits.load()) +
             " waits outside CugeoGeometryCuda and " + std::to_string(sdk_waits.load()) + " in it");
  expect(libcudf_waits_routed.load(), "libcudf's stream wait is counted through cuGetProcAddress");
}
#endif

}

// Initcheck drains pending work before copies. --without-held-copies omits
// selection_release_on_failure and the producer host gate; the handoff then
// checks bytes and refusal/ownership contracts without witnessing order.
int main(int argc, char** argv) {
  bool const held_copies = !(argc == 2 && std::string_view{argv[1]} == "--without-held-copies");
  if (argc > 2 || (argc == 2 && held_copies)) {
    std::cerr << "usage: arrow_import_waits_test [--without-held-copies]\n";
    return 2;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cerr << "arrow_import_waits_test: no CUDA device\n";
    return 1;
  }
  expect(cudaSetDevice(0) == cudaSuccess && cudaFree(nullptr) == cudaSuccess, "CUDA runtime");
  {
    Context context;
    bounded_waits(context.value);
    empty_batch_waits(context.value);
  }
  budget_waits({{"point0", Type::point, 6}, {"point1", Type::point, 13}}, 17'000'000,
               "GeoArrow import", 3);
  budget_waits({{"point0", Type::point, 6}, {"point1", Type::point, 13}}, 23'500'000,
               "GeoArrow export", 2);
  budget_waits({{"point0", Type::point, 6}, {"linestring1", Type::linestring, 13}}, 41'000'000,
               "GeoArrow linestring export", 2);
  sliced_waits();
  release_waits();
  {
    Context context;
    order_cudf_producer(context.value, held_copies);
    ordered_after_copies(context.value);
    refused_rows(context.value);
  }
  {
    // Row-state leases charge the context's host budget.
    cugeo::geometry::cudf::test::NativeContext context{{.pinned_host_bytes = kMiB}};
    geometry_publication_waits(context.value);
    mixed_geometry_publication_waits(context.value);
  }
  if (held_copies) selection_release_on_failure();
#if ARROW_IMPORT_WAITS_DRIVER_SEAM
  libcudf_waits_counted();
#endif
  std::cout << "arrow_import_waits_test: " << g_checks << " checks passed\n";
  return 0;
}
