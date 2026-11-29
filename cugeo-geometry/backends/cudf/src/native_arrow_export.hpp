// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "arrow_schema_metadata.hpp"
#include "native_arrow_interop.hpp"
#include "result_export.hpp"
#include "result_geoarrow.hpp"
#include "result_records.hpp"

#include <cuda.h>

#include <span>

namespace cudf {
class column_view;
}

namespace cugeo::geometry::cudf::detail {

struct NativeArrowExportOps final {
  bool bool_export_admitted{};
  bool (*is_quarantined)(void*) noexcept{};
  CUresult (*stream_get_context)(CUstream, CUcontext*) noexcept{};
  CUresult (*stream_wait_event)(CUstream, CUevent) noexcept{};
  CUresult (*enter_context)(CUcontext) noexcept{};
  CUresult (*leave_context)(CUcontext*) noexcept{};
  CUresult (*event_create)(CUevent*) noexcept{};
  CUresult (*event_record)(CUevent, CUstream) noexcept{};
  CUresult (*stream_synchronize)(CUstream) noexcept{};
  CUresult (*event_destroy)(CUevent) noexcept{};
  cugeo_geometry_cudf_status (*admit)(void*, std::uint64_t, void**) noexcept{};
  cugeo_geometry_cudf_status (*to_device)(void*, ::cudf::table_view const&, ::cuda::stream_ref,
                            NativeArrowDeviceRoot*) noexcept{};
  cugeo_geometry_cudf_status (*release_reservation)(void*) noexcept{};
  NativeArrowInteropOps interop{};
  void (*quarantine)(void*) noexcept{};
  CUresult (*event_synchronize)(CUevent) noexcept{};
  CUresult (*exchange_capture_mode)(CUstreamCaptureMode*) noexcept{};
  CUresult (*stream_is_capturing)(CUstream, CUstreamCaptureStatus*) noexcept{};
  // Writes to the last argument a DECIMAL128 copy of a DECIMAL64 column's
  // values, enqueued on the stream into memory of the reservation (the
  // first argument) that it owns until its release.
  cugeo_geometry_cudf_status (*widen_decimal)(void*, ::cudf::column_view const&, ::cuda::stream_ref,
                                void const**) noexcept{};
};

struct NativeArrowExportSource final {
  ResultExportSource common{};
  ::cudf::table_view const* selected{};
  std::uint64_t row_count{};
  std::span<ResultColumnRecord const> columns{};
  std::span<ArrowFieldMetadataSpec const> fields{};
  // One entry per column: a GEOMETRY_GEOARROW column's buffers, a zero entry
  // for every other column. Empty when no column is GEOMETRY_GEOARROW.
  std::span<GeoArrowBuffers const> geoarrow{};
};

[[nodiscard]] NativeArrowExportOps const& real_native_arrow_export_ops() noexcept;

cugeo_geometry_cudf_status export_result_arrow_schema(
  cugeo_geometry_cudf_result*, cugeo_geometry_cudf_arrow_decimal_width, ArrowSchema*, NativeArrowExportOps const&,
  cugeo_geometry_cudf_diagnostic*) noexcept;

cugeo_geometry_cudf_status export_result_arrow_schema_source(
  NativeArrowExportSource const&, ArrowSchema*, NativeArrowExportOps const&,
  cugeo_geometry_cudf_diagnostic*) noexcept;

cugeo_geometry_cudf_status export_result_arrow_device(
  cugeo_geometry_cudf_result*, cugeo_geometry_cudf_cuda_consumer const*, cugeo_geometry_cudf_arrow_decimal_width, ArrowSchema*,
  ArrowDeviceArray*, NativeArrowExportOps const&, char const** detail = nullptr) noexcept;

cugeo_geometry_cudf_status export_result_arrow_device_source(
  NativeArrowExportSource const&, cugeo_geometry_cudf_cuda_consumer const*, ArrowSchema*,
  ArrowDeviceArray*, NativeArrowExportOps const&,
  char const** detail = nullptr) noexcept;

}
