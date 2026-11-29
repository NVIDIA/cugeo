// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Test seam: forces a CugeoGeometryCuda status out of the geometry decode entry
// points the file sources call (GeoJSON, FlatGeobuf, Shapefile, GeoArrow
// import, and the WKT and WKB decodes of CSV), so a live test pins how each
// source classifies each status, and records the calls, so a live test pins
// which decodes a source runs.
//
// The test executables link the runtime objects and the SDK library
// separately. This header defines the entry points in the executable,
// where the linker binds the runtime's calls to them; an unarmed call
// forwards to the SDK's definition (cugeo::geometry::cuda::test_support::next_symbol,
// which aborts when there is none). Include it from exactly one
// translation unit of an executable.
#pragma once

#include "sdk_decode_cases.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cugeo_geometry_cuda_test_support/interposer.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

namespace sdk_decode_fault {

inline Fault const* armed = nullptr;

// Arms one fault for the lifetime of the object.
class Armed final {
 public:
  explicit Armed(Fault const& fault) noexcept { armed = &fault; }
  Armed(Armed const&) = delete;
  Armed& operator=(Armed const&) = delete;
  ~Armed() { armed = nullptr; }
};

// Asserts one source's outcome for `fault`: the status the table gives it in
// the source's context, and the SDK's own message (or the source's fallback
// text when the SDK gave none).
inline void expect(Fault const& fault, Context context, cugeo_geometry_cudf_status status,
                   std::string_view message)
{
  auto const want = expected(fault, context);
  bool const message_ok =
      fault.message[0] == '\0' ? !message.empty() : message == fault.message;
  if (status != want || !message_ok) {
    std::fprintf(stderr, "fault '%s': status %d (want %d), message '%.*s'\n", fault.name,
                 static_cast<int>(status), static_cast<int>(want),
                 static_cast<int>(message.size()), message.data());
    std::abort();
  }
}

// One entry point call: its name and its descriptor's flags.
using Call = std::pair<std::string_view, std::uint32_t>;

inline std::vector<Call>* recording = nullptr;

// Records, for its lifetime, every entry point call in call order.
class Recording final {
 public:
  Recording() noexcept { recording = &calls; }
  Recording(Recording const&) = delete;
  Recording& operator=(Recording const&) = delete;
  ~Recording() { recording = nullptr; }

  std::vector<Call> calls;
};

template <class Descriptor>
void record(std::string_view name, Descriptor const* descriptor)
{
  if (recording != nullptr) recording->emplace_back(name, descriptor->flags);
}

inline cugeo_geometry_cuda_status fail(Fault const& fault, cugeo_geometry_cuda_geometry** output, cugeo_geometry_cuda_diagnostic* diagnostic)
{
  *output = nullptr;
  if (diagnostic != nullptr) {
    diagnostic->status = fault.status;
    std::snprintf(diagnostic->message, sizeof(diagnostic->message), "%s", fault.message);
  }
  return fault.status;
}

}

#define SDK_DECODE_FAULT_ENTRY(NAME, DESCRIPTOR)                                              \
  extern "C" cugeo_geometry_cuda_status NAME(cugeo_geometry_cuda_context* context, DESCRIPTOR const* descriptor,          \
                               cugeo_geometry_cuda_geometry** output, cugeo_geometry_cuda_stats* stats,                   \
                               cugeo_geometry_cuda_diagnostic* diagnostic)                                  \
  {                                                                                           \
    sdk_decode_fault::record(#NAME, descriptor);                                              \
    if (sdk_decode_fault::armed != nullptr)                                                   \
      return sdk_decode_fault::fail(*sdk_decode_fault::armed, output, diagnostic);            \
    using Function = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_context*, DESCRIPTOR const*, cugeo_geometry_cuda_geometry**,    \
                                      cugeo_geometry_cuda_stats*, cugeo_geometry_cuda_diagnostic*);                       \
    static auto const forward = cugeo::geometry::cuda::test_support::next_symbol<Function>(#NAME);      \
    return forward(context, descriptor, output, stats, diagnostic);                           \
  }

SDK_DECODE_FAULT_ENTRY(cugeo_geometry_cuda_geometry_decode_geojson_device, cugeo_geometry_cuda_cuda_geojson_column_desc)
SDK_DECODE_FAULT_ENTRY(cugeo_geometry_cuda_geometry_decode_flatgeobuf_device, cugeo_geometry_cuda_cuda_flatgeobuf_desc)
SDK_DECODE_FAULT_ENTRY(cugeo_geometry_cuda_geometry_decode_shapefile_device, cugeo_geometry_cuda_cuda_shapefile_desc)
SDK_DECODE_FAULT_ENTRY(cugeo_geometry_cuda_geometry_import_arrow_device, cugeo_geometry_cuda_cuda_geoarrow_desc)
SDK_DECODE_FAULT_ENTRY(cugeo_geometry_cuda_geometry_decode_wkt_device, cugeo_geometry_cuda_cuda_wkt_column_desc)
SDK_DECODE_FAULT_ENTRY(cugeo_geometry_cuda_geometry_decode_wkb_device, cugeo_geometry_cuda_cuda_wkb_column_desc)
