// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cuda.h>

#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf_interop {
class lease_retainer;
}

namespace cugeo::geometry::cudf::detail {

struct TableNativeOps;
struct DevicePoolOps;
struct CugeoGeometryCudaAdapterOps;
struct TableMaterializationOps;

struct NativeOps final {
  CUresult (*init)(unsigned int);
  CUresult (*device_get_count)(int*);
  CUresult (*device_get)(CUdevice*, int);
  CUresult (*primary_retain)(CUcontext*, CUdevice);
  CUresult (*primary_release)(CUdevice);
  CUresult (*push_current)(CUcontext);
  CUresult (*pop_current)(CUcontext*);
  CUresult (*stream_create)(CUstream*, unsigned int);
  CUresult (*stream_synchronize)(CUstream);
  CUresult (*stream_destroy)(CUstream);
  CUresult (*event_create)(CUevent*, unsigned int);
  CUresult (*event_record)(CUevent, CUstream);
  CUresult (*event_destroy)(CUevent);
  CUresult (*mem_alloc)(CUdeviceptr*, std::size_t);
  CUresult (*mem_free)(CUdeviceptr);
  cugeo_geometry_cuda_status (*spatial_create)(char const*, cugeo_geometry_cuda_context_options const*, cugeo_geometry_cuda_context**,
                                 cugeo_geometry_cuda_diagnostic*);
  void (*spatial_release)(cugeo_geometry_cuda_context*);
  cugeo_geometry_cuda_status (*spatial_identity)(cugeo_geometry_cuda_context*, CUcontext*, std::int32_t*,
                                   cugeo_geometry_cuda_diagnostic*);
  // The device's stream-ordered pool (device_memory_pool.hpp).
  DevicePoolOps const* device_pool;
  CUresult (*device_get_attribute)(int*, CUdevice_attribute, CUdevice);
};

struct NativeRetirementTelemetry final {
  std::uint64_t calls{};
  std::uint64_t errors{};
  std::uint64_t error_mask{};
  // Contexts retired without CUDA cleanup, their closure left alive: pending
  // work was quarantined, or a retained lease's release still failed.
  std::uint64_t abandoned{};
};

NativeOps const& real_native_ops() noexcept;
// Returns the process pool's reserve on device_ordinal to the device under
// the device's primary context, whatever the idle policy, and the bytes
// returned; 0 without a pool, before any device lookup, and 0 when the pool
// cannot report or trim its reserve, which may then already be returned
// (DevicePool::release_reserve). After releasing the primary context's retain,
// and popping once when the push succeeded, raises the first failure in the
// order push, pop, popped context identity, primary release: a failed
// driver call as StatusError (map_cuda), and
// StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) when the context popped is not the one
// pushed, which leaves the pushed primary context current. A failure after
// the push may leave the reserve returned.
std::uint64_t release_process_device_reserve(int device_ordinal,
                                             NativeOps const& ops = real_native_ops());
// The free bytes of device_ordinal that size work (read_device_free_bytes),
// read under the device's primary context; 0 when the device has none free.
// A malformed device_free_cap raises its StatusError before any driver call.
// After releasing the primary context's retain, and popping once when the
// push succeeded, raises the first failure: a failed driver call, the
// context's push, pop and release included, as StatusError (map_cuda;
// rmm::out_of_memory for an exhausted read, which boundary() reports as
// CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED), and StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH) when the
// context popped is not the one pushed, which leaves the pushed primary
// context current.
std::uint64_t process_device_free_bytes(int device_ordinal,
                                        NativeOps const& ops = real_native_ops());
// process_device_free_bytes reading through reader in place of
// cugeo_geometry_cuda_device_free_memory_get (DeviceFreeReader, device_memory_limit.hpp).
std::uint64_t process_device_free_bytes(int device_ordinal, NativeOps const& ops,
                                        cugeo_geometry_cuda_status (*reader)(cugeo_geometry_cuda_device_free_memory*,
                                                               cugeo_geometry_cuda_diagnostic*));
// The process pool's reserve on device_ordinal, left in place; 0 without a
// pool.
std::uint64_t process_device_reserve_bytes(int device_ordinal);
void* create_native_state_for_test(cugeo_geometry_cudf_context_desc const&, NativeOps const&);
// The same, its failed lease releases retained in an account of retainer.
void* create_native_state_for_test(cugeo_geometry_cudf_context_desc const&, NativeOps const&,
                                   cugeo::geometry::cudf_interop::lease_retainer& retainer);
void destroy_native_state_for_test(void*) noexcept;
NativeRetirementTelemetry native_retirement_telemetry() noexcept;
void reset_native_retirement_telemetry() noexcept;
cugeo_geometry_cudf_status runtime_table_import_with_ops_for_test(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_table_desc const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_diagnostic*, TableNativeOps const&, CugeoGeometryCudaAdapterOps const&,
    TableMaterializationOps const&) noexcept;
cugeo_geometry_cudf_status runtime_provider_spatial_table_import_with_ops_for_test(
    cugeo_geometry_cudf_context*, cugeo_geometry_cudf_provider_spatial_table_desc const*, cugeo_geometry_cudf_table**,
    cugeo_geometry_cudf_diagnostic*, TableNativeOps const&, CugeoGeometryCudaAdapterOps const&,
    TableMaterializationOps const&) noexcept;

}
