// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <memory_resource>

struct cugeo_geometry_cudf_result_lease;

namespace cugeo::geometry::cudf::detail {

struct GeoArrowBuffers;

// CUDA operations stay behind plain driver handles so this state machine can be
// reused by a future cuda-oxide bridge without importing C++ CUDA wrapper types.
struct ResultLeaseOps final {
  bool (*is_quarantined)(void*) noexcept{};
  CUresult (*stream_get_context)(CUstream, CUcontext*) noexcept{};
  CUresult (*stream_wait_event)(CUstream, CUevent) noexcept{};
  CUresult (*enter_context)(CUcontext) noexcept{};
  CUresult (*leave_context)(CUcontext*) noexcept{};
  CUresult (*event_create)(CUevent*) noexcept{};
  CUresult (*event_record)(CUevent, CUstream) noexcept{};
  CUresult (*stream_synchronize)(CUstream) noexcept{};
  CUresult (*event_destroy)(CUevent) noexcept{};
  void (*quarantine)(void*) noexcept{};
};

struct HostExportOps final {
  bool (*is_quarantined)(void*) noexcept{};
  CUresult (*enter_context)(CUcontext) noexcept{};
  CUresult (*leave_context)(CUcontext*) noexcept{};
  cugeo_geometry_cudf_status (*admit)(void*, std::uint64_t, void**) noexcept{};
  cugeo_geometry_cudf_status (*allocate)(void*, std::uint64_t, CUstream, CUdeviceptr*) noexcept{};
  cugeo_geometry_cudf_status (*free)(void*, CUdeviceptr, std::uint64_t, CUstream) noexcept{};
  cugeo_geometry_cudf_status (*release)(void*) noexcept{};
  // Value bytes (0: validity only), rows, values, mask, output values,
  // output validity.
  cugeo_geometry_cudf_status (*normalize)(std::uint64_t, std::uint64_t, CUdeviceptr,
                            CUdeviceptr, CUdeviceptr, CUdeviceptr,
                            CUstream) noexcept{};
  CUresult (*event_create)(CUevent*) noexcept{};
  CUresult (*event_record)(CUevent, CUstream) noexcept{};
  CUresult (*event_synchronize)(CUevent) noexcept{};
  // Waits for the stream when the event wait fails.
  CUresult (*stream_synchronize)(CUstream) noexcept{};
  CUresult (*event_destroy)(CUevent) noexcept{};
  // Enqueues a copy on the stream, ordered after its work; the caller waits
  // once for all of them.
  CUresult (*copy_to_host)(void*, CUdeviceptr, std::size_t, CUstream) noexcept{};
  void (*quarantine)(void*) noexcept{};
};

struct ResultExportSource final {
  std::uint64_t creator_pid{};
  std::int32_t device_ordinal{-1};
  std::uintptr_t cuda_context{};
  cugeo_geometry_cudf_identity context_identity{};
  CUstream execution_stream{};
  CUevent completion_event{};
  cugeo_geometry_cudf_table_view const* view{};
  void* owner{};
  void (*retain_owner)(void*) noexcept{};
  void (*release_owner)(void*) noexcept{};
  void* admission_state{};
  void* native_context{};
  std::pmr::memory_resource* object_resource{};
  // view->column_count entries: a GEOMETRY_GEOARROW column's buffers
  // (result_geoarrow.hpp), a zero entry for every other column. Null when no
  // column is GEOMETRY_GEOARROW.
  GeoArrowBuffers const* geoarrow{};
};

[[nodiscard]] ResultLeaseOps const& real_result_lease_ops() noexcept;
[[nodiscard]] HostExportOps const& real_host_export_ops() noexcept;

cugeo_geometry_cudf_status borrow_result_cuda(cugeo_geometry_cudf_result*, cugeo_geometry_cudf_cuda_consumer const*,
                                cugeo_geometry_cudf_table_view*, cugeo_geometry_cudf_result_lease**,
                                ResultLeaseOps const&) noexcept;
cugeo_geometry_cudf_status borrow_result_cuda_source(ResultExportSource const&,
                                       cugeo_geometry_cudf_cuda_consumer const*,
                                       cugeo_geometry_cudf_table_view*, cugeo_geometry_cudf_result_lease**,
                                       ResultLeaseOps const&) noexcept;
// Release attempts for one lease must be serialized by the caller. A success
// invalidates the handle; only a failed attempt may be retried.
cugeo_geometry_cudf_status release_result_lease(cugeo_geometry_cudf_result_lease*,
                                  ResultLeaseOps const* override_ops = nullptr) noexcept;
cugeo_geometry_cudf_status export_result_to_host(cugeo_geometry_cudf_result*,
                                   cugeo_geometry_cudf_mutable_host_table_desc*,
                                   HostExportOps const&) noexcept;
cugeo_geometry_cudf_status get_result_host_layout(
    cugeo_geometry_cudf_result*, cugeo_geometry_cudf_host_table_layout*) noexcept;
// `geoarrow` as ResultExportSource::geoarrow.
cugeo_geometry_cudf_status get_result_host_layout_source(
    cugeo_geometry_cudf_table_view const&, GeoArrowBuffers const* geoarrow,
    cugeo_geometry_cudf_host_table_layout*) noexcept;
cugeo_geometry_cudf_status export_result_to_host_source(ResultExportSource const&,
                                          cugeo_geometry_cudf_mutable_host_table_desc*,
                                          HostExportOps const&) noexcept;

}
