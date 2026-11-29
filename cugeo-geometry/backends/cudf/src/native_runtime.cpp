// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "runtime_bridge.hpp"

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "cuda_failure.hpp"
#include "cuda_status.hpp"
#include "decode_rejections.hpp"
#include "device_memory_pool.hpp"
#include "execute_preflight.hpp"
#include "geometry_literal_contract.hpp"
#include "identity.hpp"
#include "native_authority.hpp"
#include "native_arrow_export.hpp"
#include "native_context_state.hpp"
#include "native_result_state.hpp"
#include "native_runtime_contract.hpp"
#include "native_ops.hpp"
#include "native_table_admission.hpp"
#include "native_table_state.hpp"
#include "pinned_host_fallback.hpp"
#include "geoarrow_ingest.hpp"
#include "process_identity.hpp"
#include "program_records.hpp"
#include "result_handle.hpp"
#include "result_stream.hpp"
#include "result_export.hpp"
#include "sha256.hpp"
#include "spatial_status.hpp"
#include "stage_executor.hpp"
#include "stage_plan/stage_plan.hpp"
#include "streamed_input.hpp"
#include "partitioned_input.hpp"
#include "cugeo/geometry/cudf/native_authority.h"
#include "table_records.hpp"
#include "table_validity_kernels.hpp"
#include "table_validation.hpp"
#include "wkb_record_errors.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <atomic>
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

static_assert(CUGEO_GEOMETRY_CUDF_BOUNDARY_CUDA_ERRORS == 1,
              "the native runtime's boundary() must classify CUDA errors");

namespace cugeo::geometry::cudf::detail {

char const* runtime_spatial_contract_digest() noexcept {
  return spatial_contract_matches() ? CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST : nullptr;
}
namespace {

const std::uint64_t kNativeDsoOriginPid = current_process_id();
bool process_usable() noexcept {
  return current_process_id() == kNativeDsoOriginPid;
}

bool digest_equal_to(cugeo_geometry_cudf_digest256 const& value,
                     cugeo_geometry_cudf_digest256 const& expected) noexcept {
  return std::memcmp(value.bytes, expected.bytes, sizeof(value.bytes)) == 0;
}

class ScopedContextRetain final {
 public:
  explicit ScopedContextRetain(cugeo_geometry_cudf_context* context) noexcept : context_(context) {
    context_->retain();
  }
  ScopedContextRetain(ScopedContextRetain const&) = delete;
  ScopedContextRetain& operator=(ScopedContextRetain const&) = delete;
  ~ScopedContextRetain() { context_->release(); }
 private:
  cugeo_geometry_cudf_context* context_;
};

void validate_name(cugeo_geometry_cudf_bytes value, std::string_view expected, char const* subject) {
  require_bytes(value, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES, true, subject);
  if (value.size != expected.size() ||
      std::memcmp(value.data, expected.data(), expected.size()) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, subject);
  }
}

void validate_context_descriptor(cugeo_geometry_cudf_context_desc const& descriptor) {
  require_header(descriptor, "context descriptor ABI");
  if (!reserved_zero(descriptor.reserved, 4)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "context descriptor reserved field");
  }
  if (descriptor.device_ordinal < 0 ||
      descriptor.process_id != current_process_id()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process or device identity");
  }
  if (descriptor.maximum_rows == 0 ||
      descriptor.maximum_rows > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "maximum rows");
  }
  // The composite is one device budget shared by every domain; each domain
  // may use all of it, so only the individual domains are bounded by it.
  auto const validation_bytes = descriptor.input_device_bytes == 0
                                    ? 0
                                    : kNativeValidationStatusBytes;
  if (descriptor.composite_device_bytes < validation_bytes ||
      descriptor.composite_device_bytes == 0 ||
      std::max({descriptor.input_device_bytes, descriptor.spatial_device_bytes,
                descriptor.relational_device_bytes,
                descriptor.export_device_bytes}) >
          descriptor.composite_device_bytes) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "composite device envelope");
  }
  if (descriptor.device_memory_limit_bytes != 0 &&
      descriptor.device_memory_limit_bytes < CUGEO_GEOMETRY_CUDF_MINIMUM_DEVICE_MEMORY_LIMIT_BYTES) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "device memory limit below the 1 GiB minimum");
  }
  if (descriptor.pinned_host_policy != CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE &&
      descriptor.pinned_host_policy != CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "pinned host policy");
  }
  if ((descriptor.pinned_host_policy == CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE &&
       descriptor.pinned_host_bytes != 0) ||
      (descriptor.pinned_host_policy == CUGEO_GEOMETRY_CUDF_PINNED_HOST_PROCESS_ENVELOPE &&
       descriptor.pinned_host_bytes == 0)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "pinned host envelope");
  }
  validate_name(descriptor.spatial_provider, CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER, "spatial provider");
  validate_name(descriptor.spatial_profile, CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE, "spatial profile");
  if (!digest_nonzero(descriptor.spatial_qualification_digest) ||
      !digest_nonzero(descriptor.complete_backend_digest)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "context expected digest");
  }
  validate_crs_definitions(descriptor);
}

cugeo_geometry_cudf_context_info make_context_info(cugeo_geometry_cudf_context_desc const& descriptor,
                                     NativeContextState const& state,
                                     cugeo_geometry_cudf_digest256 qualification,
                                     cugeo_geometry_cudf_digest256 backend) {
  cugeo_geometry_cudf_context_info result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
  result.device_ordinal = descriptor.device_ordinal;
  result.pinned_host_policy = descriptor.pinned_host_policy;
  result.process_id = descriptor.process_id;
  result.maximum_rows = descriptor.maximum_rows;
  result.input_device_bytes = descriptor.input_device_bytes;
  result.spatial_device_bytes = descriptor.spatial_device_bytes;
  result.relational_device_bytes = descriptor.relational_device_bytes;
  result.export_device_bytes = descriptor.export_device_bytes;
  result.composite_device_bytes = descriptor.composite_device_bytes;
  result.pinned_host_bytes = descriptor.pinned_host_bytes;
  result.device_memory_limit_bytes = descriptor.device_memory_limit_bytes;
  result.cuda_context = reinterpret_cast<std::uintptr_t>(state.cuda_context());
  result.execution_stream = reinterpret_cast<std::uintptr_t>(state.execution_stream());
  result.context_identity = next_identity();
  result.spatial_qualification_digest = qualification;
  result.complete_backend_digest = backend;
  return result;
}

template <class Descriptor, class Validate>
cugeo_geometry_cudf_status import_preflight_table(
    cugeo_geometry_cudf_context* context, Descriptor const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic,
    TableNativeOps const& table_ops,
    CugeoGeometryCudaAdapterOps const& spatial_ops,
    TableMaterializationOps const& materialization_ops,
    Validate&& validate) noexcept {
  return boundary(diagnostic, [&] {
    if (output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null table output");
    }
    if (context == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context");
    }
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }

    // Retain before touching any caller descriptor bytes. This closes the race
    // with the caller's final context release for the complete import attempt.
    ScopedContextRetain retained(context);
    if (descriptor == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null table descriptor");
    }
    auto preflight = validate(*descriptor, std::pmr::get_default_resource());
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context has no native state");
    }

    auto admission = prepare_native_table(context->info(), *native, preflight,
                                          table_ops, spatial_ops);
    auto native_table = materialize_native_table(
        std::move(admission), materialization_ops);
    auto* table = copy_native_table(context, preflight, std::move(native_table));

    // Native state deliberately keeps its admission owner retains in addition
    // to the table's copies. A catastrophic stream-retirement failure can then
    // quarantine admission, geometry, and accounting lifetimes safely.
    *output = table;
  });
}

// Decodes input and fills info. Failed records use final WKB row evidence;
// resource, ownership and device failures retain the SDK's meaning and message.
// A UNIFORM identity.srid is the caller's declaration, 0 included: records
// label the column only under CUGEO_GEOMETRY_CUDA_WKB_RECORD_SRID or per-value storage.
// The caller owns the returned geometry.
cugeo_geometry_cuda_geometry* decode_wkb(NativeContextState& native, cugeo_geometry_cuda_cuda_wkb_column_desc const& input,
                           cugeo_geometry_cuda_geometry_info* info, cugeo_geometry_cuda_diagnostic* diagnostic = nullptr) {
  native.refuse_on_input_stream("CugeoGeometryCuda WKB decode");
  cugeo_geometry_cuda_diagnostic local = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto& spatial_diagnostic = diagnostic != nullptr ? *diagnostic : local;
  cugeo_geometry_cuda_geometry* decoded{};
  cugeo_geometry_cuda_stats stats = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_stats);
  auto request = input;
  cugeo_geometry_cuda_cuda_wkb_decode_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
  if (request.report == nullptr) request.report = &report;
  auto const status = cugeo_geometry_cuda_geometry_decode_wkb_device(native.spatial_context(), &request,
                                                       &decoded, &stats, &spatial_diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || decoded == nullptr) {
    throw StatusError(wkb_decode_status(status, request, UniformSrid::Declared),
                      spatial_diagnostic.message[0] == '\0' ? "CugeoGeometryCuda WKB decode"
                                                            : spatial_diagnostic.message);
  }
  Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> held{decoded};
  cugeo_geometry_cuda_diagnostic info_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  if (cugeo_geometry_cuda_geometry_get_info(native.spatial_context(), decoded, info, &info_diagnostic) !=
      CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, info_diagnostic.message[0] == '\0'
                                                  ? "CugeoGeometryCuda WKB geometry info"
                                                  : info_diagnostic.message);
  }
  cugeo_geometry_cuda_geometry* published{};
  held.publish(&published);
  return published;
}

}

cugeo_geometry_cudf_status runtime_table_import_with_ops_for_test(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_table_desc const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic,
    TableNativeOps const& table_ops,
    CugeoGeometryCudaAdapterOps const& spatial_ops,
    TableMaterializationOps const& materialization_ops) noexcept {
  return import_preflight_table(
      context, descriptor, output, diagnostic, table_ops, spatial_ops,
      materialization_ops, validate_table_preflight);
}

cugeo_geometry_cudf_status runtime_provider_spatial_table_import_with_ops_for_test(
    cugeo_geometry_cudf_context* context,
    cugeo_geometry_cudf_provider_spatial_table_desc const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic,
    TableNativeOps const& table_ops,
    CugeoGeometryCudaAdapterOps const& spatial_ops,
    TableMaterializationOps const& materialization_ops) noexcept {
  return import_preflight_table(
      context, descriptor, output, diagnostic, table_ops, spatial_ops,
      materialization_ops, validate_provider_spatial_table_preflight);
}

cugeo_geometry_cudf_status runtime_pinned_host_staging_get(
    cugeo_geometry_cudf_pinned_host_staging_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!process_usable()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native DSO belongs to another process");
    }
    auto const staging = pinned_host_staging_state();
    output->wrapped = staging.wrapped ? 1 : 0;
    output->pageable_permitted = staging.pageable_permitted ? 1 : 0;
    output->default_pool_unreserved = staging.default_pool_unreserved ? 1 : 0;
    output->pinned_allocations = staging.stats.upstream_allocations;
    output->pageable_allocations = staging.stats.pageable_allocations;
    output->pageable_live = staging.stats.pageable_live;
    output->pageable_retained = staging.stats.pageable_retained;
    output->host_allocation_failures = staging.stats.host_allocation_failures;
  });
}

cugeo_geometry_cudf_status runtime_pinned_host_pool_size_set(
    std::uint64_t initial_bytes, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!process_usable()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native DSO belongs to another process");
    }
    if (!request_pinned_host_pool_size(initial_bytes)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "pinned pool size: 16 times it must fit in size_t");
    }
  });
}

cugeo_geometry_cudf_status runtime_device_reserve_policy_set(
    std::uint32_t policy, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (policy != CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RELEASE && policy != CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device reserve policy");
    }
    if (!process_usable()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native DSO belongs to another process");
    }
    set_idle_reserve_policy(policy == CUGEO_GEOMETRY_CUDF_DEVICE_RESERVE_RETAIN
                                ? IdleReservePolicy::retain
                                : IdleReservePolicy::release);
  });
}

cugeo_geometry_cudf_status runtime_device_reserve_release(std::int32_t device_ordinal,
                                            std::uint64_t* released_bytes,
                                            cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (device_ordinal < 0 || released_bytes == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device reserve release");
    }
    if (!process_usable()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native DSO belongs to another process");
    }
    *released_bytes = release_process_device_reserve(device_ordinal);
  });
}

cugeo_geometry_cudf_status runtime_io_pinned_cache_trim(std::int32_t device_ordinal,
                                         std::uint64_t* released_bytes,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (device_ordinal < 0 || released_bytes == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "I/O pinned cache trim");
    }
    if (!process_usable()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native DSO belongs to another process");
    }
    *released_bytes = trim_process_io_pinned_cache(device_ordinal);
  });
}

cugeo_geometry_cudf_status runtime_device_free_get(std::int32_t device_ordinal,
                                     std::uint64_t* free_bytes,
                                     cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (device_ordinal < 0 || free_bytes == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device free get");
    }
    if (!process_usable()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native DSO belongs to another process");
    }
    if (!spatial_contract_matches()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, "cugeo-geometry-cuda public contract mismatch");
    }
    *free_bytes = process_device_free_bytes(device_ordinal);
  });
}

cugeo_geometry_cudf_status runtime_device_reserve_get(std::int32_t device_ordinal,
                                        std::uint64_t* reserve_bytes,
                                        cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (device_ordinal < 0 || reserve_bytes == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "device reserve get");
    }
    if (!process_usable()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native DSO belongs to another process");
    }
    *reserve_bytes = process_device_reserve_bytes(device_ordinal);
  });
}

cugeo_geometry_cudf_status runtime_device_reserve_grow(cugeo_geometry_cudf_context* context,
                                         std::uint64_t requested_bytes,
                                         cugeo_geometry_cudf_device_reservation* output,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }
    ScopedContextRetain retained(context);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "context native state");
    }
    native->reserve_device(requested_bytes, *output);
  });
}

cugeo_geometry_cudf_status runtime_context_create(cugeo_geometry_cudf_context_desc const* descriptor,
                                    cugeo_geometry_cudf_context** output,
                                    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (descriptor == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context descriptor");
    }
    validate_context_descriptor(*descriptor);
    static_cast<void>(device_free_cap());
    static_cast<void>(device_integrated_override());
    if (!process_usable()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native DSO belongs to another process");
    }
    auto const& authority = native_authority();
    if (authority.status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      throw StatusError(authority.status, authority.diagnostic.data());
    }
    if (!digest_equal_to(descriptor->spatial_qualification_digest,
                         authority.qualification_digest)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                        "spatial qualification digest mismatch");
    }
    auto const build = build_identity_view();
    if (!build.valid || build.complete_backend_digest == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "compiled backend identity unavailable");
    }
    if (!digest_equal_to(descriptor->complete_backend_digest,
                         *build.complete_backend_digest)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, "complete backend digest mismatch");
    }
    auto state = std::make_unique<NativeContextState>();
    state->initialize(*descriptor);
    auto info = make_context_info(*descriptor, *state, authority.qualification_digest,
                                  *build.complete_backend_digest);
    auto* context = allocate_object<cugeo_geometry_cudf_context>(std::pmr::get_default_resource(), info,
                                                   state.get(), destroy_native_state);
    state->publish();
    state.release();
    *output = context;
  });
}

void runtime_context_retain(cugeo_geometry_cudf_context* context) noexcept {
  if (context != nullptr && process_usable() &&
      context->creator_pid() == current_process_id()) {
    context->retain();
  }
}

void runtime_context_release(cugeo_geometry_cudf_context* context) noexcept {
  if (context != nullptr && process_usable() &&
      context->creator_pid() == current_process_id()) {
    context->release();
  }
}

cugeo_geometry_cudf_status runtime_context_get_info(cugeo_geometry_cudf_context* context,
                                      cugeo_geometry_cudf_context_info* output,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context");
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }
    context->retain();
    *output = context->info();
    context->release();
  });
}

cugeo_geometry_cudf_status runtime_context_order_cudf_producer(
    cugeo_geometry_cudf_context* context, std::uint64_t producer_stream,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context");
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }
    ScopedContextRetain retained(context);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context has no native state");
    }
    auto checked = [](CUresult result, cugeo_geometry_cudf_status other, char const* subject) {
      if (result != CUDA_SUCCESS) throw StatusError(cuda_status_class(result, other), subject);
    };
    CUcontext current{};
    checked(cuCtxGetCurrent(&current), CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "current producer context");
    if (current == nullptr || current != native->cuda_context()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "selected and current producer contexts differ");
    }
    CUdevice device{};
    checked(cuCtxGetDevice(&device), CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "current producer device");
    if (device != context->info().device_ordinal) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "selected and current producer devices differ");
    }
    auto const producer = reinterpret_cast<CUstream>(producer_stream);
    CUcontext owner{};
    checked(cuStreamGetCtx(producer, &owner), CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, "producer stream context");
    if (owner != current) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, "producer stream belongs to another context");
    }
    ::cuda::stream_ref const consumer = ::cudf::get_default_stream();
    for (auto stream : {producer, static_cast<CUstream>(consumer.get())}) {
      CUstreamCaptureStatus capture{};
      checked(cuStreamIsCapturing(stream, &capture), CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "producer handoff capture state");
      if (capture != CU_STREAM_CAPTURE_STATUS_NONE) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "producer handoff stream is capturing");
      }
    }
    try {
      cugeo::geometry::cudf_interop::wait_for(consumer, ::cuda::stream_ref{producer});
    } catch (cugeo::geometry::cudf_interop::driver_error const& error) {
      throw StatusError(cuda_status_class(error.status(), CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH), error.what());
    }
  });
}

cugeo_geometry_cudf_status runtime_context_bind_input_stream(
    cugeo_geometry_cudf_context* context, std::uint32_t bound,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context");
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }
    ScopedContextRetain retained(context);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context has no native state");
    }
    if (bound != 0) {
      native->bind_input_stream();
      return;
    }
    auto scope = native->primary_scope();
    native->unbind_input_stream();
    scope.finish();
  });
}

cugeo_geometry_cudf_status runtime_context_get_device_memory(cugeo_geometry_cudf_context* context,
                                               cugeo_geometry_cudf_device_memory_info* output,
                                               cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context");
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }
    ScopedContextRetain retained(context);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "context native state");
    }
    auto scope = native->primary_scope();
    auto const& memory = native->device_memory();
    output->limit_bytes = memory.limit_bytes();
    output->used_bytes = memory.used_bytes();
    output->peak_bytes = memory.peak_bytes();
    // As the device is now, not as the last sample left it.
    invalidate_device_free_samples();
    output->available_bytes = native->available_device_bytes();
    output->libcudf_temporaries_routed = memory.temporaries_routed() ? 1 : 0;
    auto const reservation = native->last_reservation();
    output->reservation_outcome = reservation.outcome;
    output->reservation_requested_bytes = reservation.requested_bytes;
    output->reservation_target_bytes = reservation.target_bytes;
    scope.finish();
  });
}

cugeo_geometry_cudf_status runtime_context_get_host_memory(cugeo_geometry_cudf_context* context,
                                             cugeo_geometry_cudf_host_memory_info* output,
                                             cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context");
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }
    ScopedContextRetain retained(context);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "context native state");
    }
    auto scope = native->primary_scope();
    if (auto const* host = native->host_memory()) {
      output->used_bytes = host->used_bytes();
      output->peak_bytes = host->peak_bytes();
      output->libcudf_staging_routed = host->staging_routed() ? 1 : 0;
    }
    scope.finish();
  });
}

cugeo_geometry_cudf_status runtime_context_borrow_cugeo_geometry_cuda(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cuda_context** output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context");
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }
    ScopedContextRetain retained(context);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "context native state");
    }
    auto* spatial = native->spatial_context();
    if (spatial == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "context has no spatial device envelope");
    }
    *output = spatial;
  });
}

cugeo_geometry_cuda_geometry* decode_wkb_admitted(NativeContextState& native,
    cugeo_geometry_cuda_cuda_wkb_column_desc const& input, cugeo_geometry_cuda_geometry_info* info, WkbRejections& rejections) {
  if (native.spatial_context() == nullptr)
    throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "CugeoGeometryCuda WKB bridge context");
  ::cuda::stream_ref const stream{native.execution_stream()};
  auto request = input;
  cugeo_geometry_cuda_cuda_wkb_decode_report report = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_wkb_decode_report);
  if (request.report == nullptr) request.report = &report;
  request.flags |= CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED;
  auto statuses = std::make_unique<rmm::device_buffer>(request.rows, stream, native.input_resource());
  // The SDK orders its status writes after the producer stream; that stream
  // must first observe allocations made on the execution stream.
  cudaEvent_t allocated{};
  require_cuda(cudaEventCreateWithFlags(&allocated, cudaEventDisableTiming),
               "CugeoGeometryCuda WKB bridge row status order");
  struct DestroyEvent final {
    cudaEvent_t event;
    ~DestroyEvent() { cudaEventDestroy(event); }
  } const destroy_allocated{allocated};
  require_cuda(cudaEventRecord(allocated, stream.get()), "CugeoGeometryCuda WKB bridge row status order");
  require_cuda(cudaStreamWaitEvent(static_cast<cudaStream_t>(input.producer_stream), allocated, 0),
               "CugeoGeometryCuda WKB bridge row status order");
  request.row_status = static_cast<cugeo_geometry_cuda_wkb_row_status*>(statuses->data());
  request.row_status_bytes = request.rows;
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> decoded{decode_wkb(native, request, info, &diagnostic)};
  if (request.report->failed_rows != 0) {
    auto status = launch_status_flags_kernel(static_cast<std::uint8_t*>(statuses->data()), request.rows,
        CUGEO_GEOMETRY_CUDA_WKB_ROW_FIRST_FAILURE, true, 0, nullptr, stream);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, "decode rejection mask");
    rejections.flagged = {request.report->failed_rows, request.report->first_failure_row,
                       static_cast<std::uint8_t>(request.report->first_failure_status), 0, 0};
    rejections.status = wkb_decode_status(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, request, UniformSrid::Declared);
    rejections.message = spatial_diagnostic_message(diagnostic, "CugeoGeometryCuda WKB decode");
    rejections.mask = std::move(statuses);
  }
  cugeo_geometry_cuda_geometry* result{};
  decoded.publish(&result);
  return result;
}

cugeo_geometry_cudf_status runtime_context_decode_wkb_device(
    cugeo_geometry_cudf_context* context, void const* descriptor,
    cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
    void** geometry, void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || descriptor == nullptr || geometry == nullptr ||
        geometry_info == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CugeoGeometryCuda WKB bridge");
    }
    auto const admit = admit_rejected(options, rejections, "CugeoGeometryCuda WKB bridge");
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                        "CugeoGeometryCuda WKB bridge process");
    }
    ScopedContextRetain retained(context);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
                        "CugeoGeometryCuda WKB bridge context");
    }
    auto const* input =
        static_cast<cugeo_geometry_cuda_cuda_wkb_column_desc const*>(descriptor);
    if ((input->flags & CUGEO_GEOMETRY_CUDA_WKB_ADMIT_REJECTED) != 0 ||
        (admit && (input->row_status != nullptr || input->row_status_bytes != 0))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "CugeoGeometryCuda WKB bridge admits rejected rows by its option");
    }
    auto* info = static_cast<cugeo_geometry_cuda_geometry_info*>(geometry_info);
    if (!admit) {
      *geometry = decode_wkb(*native, *input, info);
      return;
    }
    auto scope = native->primary_scope();
    ::cuda::stream_ref const stream{native->execution_stream()};
    PendingRejections pending;
    WkbRejections feedback;
    Unpublished<cugeo_geometry_cuda_geometry, &cugeo_geometry_cuda_geometry_release> decoded{
        decode_wkb_admitted(*native, *input, info, feedback)};
    if (feedback.mask) {
      pending.hold(*context, std::move(feedback.mask), input->rows, feedback.flagged,
          feedback.status, feedback.message, CUGEO_GEOMETRY_CUDF_REJECTION_WKB_RECORDS);
      require_cuda(cudaStreamSynchronize(stream.get()), "CugeoGeometryCuda WKB rejection completion");
    }
    scope.finish();
    pending.publish(*rejections);
    decoded.publish(geometry);
  });
}

cugeo_geometry_cudf_status runtime_context_import_geoarrow_device(
    cugeo_geometry_cudf_context* context, void const* descriptor, void** geometry,
    void* geometry_info, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || descriptor == nullptr || geometry == nullptr ||
        geometry_info == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CugeoGeometryCuda GeoArrow bridge");
    }
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                        "CugeoGeometryCuda GeoArrow bridge process");
    }
    ScopedContextRetain retained(context);
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL,
                        "CugeoGeometryCuda GeoArrow bridge context");
    }
    auto const& input =
        *static_cast<cugeo_geometry_cuda_cuda_geoarrow_desc const*>(descriptor);
    if (input.struct_size != sizeof(cugeo_geometry_cuda_cuda_geoarrow_desc)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "CugeoGeometryCuda GeoArrow bridge ABI");
    }
    if (input.stream != nullptr || input.failure != nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "the CugeoGeometryCuda GeoArrow bridge imports with no stream or failure word");
    }
    native->refuse_on_input_stream("CugeoGeometryCuda GeoArrow import");
    auto* imported = import_geoarrow_descriptor(native->spatial_context(), input);
    auto* info = static_cast<cugeo_geometry_cuda_geometry_info*>(geometry_info);
    cugeo_geometry_cuda_diagnostic spatial_diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
    if (cugeo_geometry_cuda_geometry_get_info(native->spatial_context(), imported, info,
                                &spatial_diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      cugeo_geometry_cuda_geometry_release(imported);
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        spatial_diagnostic_message(
                            spatial_diagnostic, "CugeoGeometryCuda GeoArrow geometry info"));
    }
    *geometry = imported;
  });
}

void runtime_spatial_geometry_release(void* geometry) noexcept {
  cugeo_geometry_cuda_geometry_release(static_cast<cugeo_geometry_cuda_geometry*>(geometry));
}

cugeo_geometry_cudf_status runtime_program_compile(cugeo_geometry_cudf_context* context,
                                     cugeo_geometry_cudf_program_desc const* descriptor,
                                     cugeo_geometry_cudf_program** output,
                                     cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null context");
    if (!process_usable() || context->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "context process mismatch");
    }
    ScopedContextRetain retained(context);
    if (descriptor == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null program descriptor");
    }
    auto preflight = validate_program_records(*descriptor, std::pmr::get_default_resource());
    if (!digest_equal(descriptor->required_backend_digest, context->backend_digest())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, "required backend digest");
    }
    auto release = [](cugeo_geometry_cudf_program* program) noexcept { program->release(); };
    std::unique_ptr<cugeo_geometry_cudf_program, decltype(release)> program(
        copy_program(context, *descriptor, preflight,
                     std::pmr::get_default_resource()),
        release);
    auto const* native = static_cast<NativeContextState const*>(context->native_state());
    stage::check_runtime_capabilities(
        program->descriptor(),
        native != nullptr && native->coordinate_transforms().available());
    *output = program.release();
  });
}

void runtime_program_retain(cugeo_geometry_cudf_program* program) noexcept {
  if (program != nullptr && process_usable() &&
      program->creator_pid() == current_process_id()) {
    program->retain();
  }
}

void runtime_program_release(cugeo_geometry_cudf_program* program) noexcept {
  if (program != nullptr && process_usable() &&
      program->creator_pid() == current_process_id()) {
    program->release();
  }
}

cugeo_geometry_cudf_status runtime_program_get_info(cugeo_geometry_cudf_program* program,
                                      cugeo_geometry_cudf_program_info* output,
                                      cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (program == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null program");
    if (!process_usable() || program->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "program process mismatch");
    }
    program->retain();
    *output = program->info();
    program->release();
  });
}

cugeo_geometry_cudf_status runtime_table_import(cugeo_geometry_cudf_context* context,
                                  cugeo_geometry_cudf_table_desc const* descriptor,
                                  cugeo_geometry_cudf_table** output,
                                  cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return import_preflight_table(
      context, descriptor, output, diagnostic, real_table_native_ops(),
      real_cugeo_geometry_cuda_adapter_ops(), real_table_materialization_ops(),
      validate_table_preflight);
}

cugeo_geometry_cudf_status runtime_table_import_provider_spatial(
    cugeo_geometry_cudf_context* context,
    cugeo_geometry_cudf_provider_spatial_table_desc const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return import_preflight_table(
      context, descriptor, output, diagnostic, real_table_native_ops(),
      real_cugeo_geometry_cuda_adapter_ops(), real_table_materialization_ops(),
      validate_provider_spatial_table_preflight);
}

void runtime_table_retain(cugeo_geometry_cudf_table* table) noexcept {
  if (table != nullptr && process_usable() &&
      table->creator_pid() == current_process_id()) {
    table->retain();
  }
}

void runtime_table_release(cugeo_geometry_cudf_table* table) noexcept {
  if (table != nullptr && process_usable() &&
      table->creator_pid() == current_process_id()) {
    table->release();
  }
}

cugeo_geometry_cudf_status runtime_execute(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                             cugeo_geometry_cudf_execute_desc const* descriptor,
                             cugeo_geometry_cudf_result** output,
                             cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return runtime_execute_with_result_ops(context, program, descriptor, output,
                                         diagnostic,
                                         real_native_result_ops());
}

namespace {

cugeo_geometry_cudf_status execute_program(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor,
    cugeo_geometry_cudf_table_chunk_stream const* chunk_stream,
    std::span<cugeo_geometry_cudf_table_partition_stream const> partitions, cugeo_geometry_cudf_result** output,
    cugeo_geometry_cudf_diagnostic* diagnostic,
    NativeResultOps const& result_ops) noexcept;

}

cugeo_geometry_cudf_status runtime_execute_streamed(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor,
    cugeo_geometry_cudf_table_chunk_stream const* stream,
    cugeo_geometry_cudf_table_partition_stream const* partitions, std::uint64_t partition_count,
    cugeo_geometry_cudf_result** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (partition_count != 0 && partitions == nullptr) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null partitioned inputs");
  }
  if (stream == nullptr && partition_count == 0) {
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null streamed input");
  }
  return execute_program(context, program, descriptor, stream,
                         {partitions, static_cast<std::size_t>(partition_count)}, output,
                         diagnostic, real_native_result_ops());
}

cugeo_geometry_cudf_status runtime_execute_with_result_ops(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor, cugeo_geometry_cudf_result** output,
    cugeo_geometry_cudf_diagnostic* diagnostic,
    NativeResultOps const& result_ops) noexcept {
  return execute_program(context, program, descriptor, nullptr, {}, output,
                         diagnostic, result_ops);
}

namespace {

cugeo_geometry_cudf_status execute_program(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
    cugeo_geometry_cudf_execute_desc const* descriptor,
    cugeo_geometry_cudf_table_chunk_stream const* chunk_stream,
    std::span<cugeo_geometry_cudf_table_partition_stream const> partitions, cugeo_geometry_cudf_result** output,
    cugeo_geometry_cudf_diagnostic* diagnostic, NativeResultOps const& result_ops) noexcept {
  return boundary(diagnostic, [&] {
    if (output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null result output");
    }
    if (chunk_stream != nullptr || !partitions.empty()) {
      if (descriptor == nullptr) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null execute descriptor");
      }
      if (chunk_stream != nullptr) validate_chunk_stream(*descriptor, *chunk_stream);
      validate_partition_streams(*descriptor, chunk_stream, partitions);
    }
    *output = execute_stage_program(context, program, descriptor, chunk_stream, partitions,
                                    result_ops);
  });
}

}

cugeo_geometry_cudf_status runtime_execute_result_stream(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program, cugeo_geometry_cudf_execute_desc const* descriptor,
    std::uint64_t chunk_read_limit, cugeo_geometry_cudf_result_stream** output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (output == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null result stream output");
    *output = create_result_stream(context, program, descriptor, chunk_read_limit);
  });
}

namespace {

void require_stream(cugeo_geometry_cudf_result_stream* stream) {
  if (stream == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null result stream");
  if (!process_usable() || stream->creator_pid() != current_process_id()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "result stream process mismatch");
  }
}

}

void runtime_result_stream_retain(cugeo_geometry_cudf_result_stream* stream) noexcept {
  if (!process_usable() || stream == nullptr || stream->creator_pid() != current_process_id()) {
    return;
  }
  stream->retain();
}

void runtime_result_stream_release(cugeo_geometry_cudf_result_stream* stream) noexcept {
  if (!process_usable() || stream == nullptr || stream->creator_pid() != current_process_id()) {
    return;
  }
  stream->release();
}

cugeo_geometry_cudf_status runtime_result_stream_next(cugeo_geometry_cudf_result_stream* stream, cugeo_geometry_cudf_result** batch,
                                        cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (batch == nullptr) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null batch output");
    require_stream(stream);
    *batch = result_stream_next(stream);
  });
}

cugeo_geometry_cudf_status runtime_result_stream_close(cugeo_geometry_cudf_result_stream* stream,
                                         cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    require_stream(stream);
    result_stream_close(stream);
  });
}

cugeo_geometry_cudf_status runtime_result_stream_get_info(cugeo_geometry_cudf_result_stream* stream,
                                            cugeo_geometry_cudf_result_stream_info* output,
                                            cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    require_stream(stream);
    *output = result_stream_info(stream);
  });
}

cugeo_geometry_cudf_status runtime_result_stream_export_arrow_schema(cugeo_geometry_cudf_result_stream* stream,
                                                       cugeo_geometry_cudf_arrow_decimal_width decimal_width,
                                                       ArrowSchema* schema,
                                                       cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  cugeo_geometry_cudf_result* source{};
  auto const status = boundary(diagnostic, [&] {
    require_stream(stream);
    source = result_stream_schema(stream);
  });
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
  return export_result_arrow_schema(source, decimal_width, schema, real_native_arrow_export_ops(),
                                    diagnostic);
}

void runtime_result_retain(cugeo_geometry_cudf_result* result) noexcept {
  if (!process_usable()) return;
  retain_result(result);
}

void runtime_result_release(cugeo_geometry_cudf_result* result) noexcept {
  if (!process_usable()) return;
  release_result(result);
}

cugeo_geometry_cudf_status runtime_result_get_info(cugeo_geometry_cudf_result* result,
                                     cugeo_geometry_cudf_result_info* output,
                                     cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (result == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null result info input");
    }
    if (!process_usable() || result->creator_pid() != current_process_id()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "result process mismatch");
    }
    result->retain();
    *output = result->state().records().info();
    result->release();
  });
}

cugeo_geometry_cudf_status runtime_result_borrow_cuda(cugeo_geometry_cudf_result* result,
                                        cugeo_geometry_cudf_cuda_consumer const* consumer,
                                        cugeo_geometry_cudf_table_view* view,
                                        cugeo_geometry_cudf_result_lease** lease,
                                        cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (!process_usable()) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                  "result process mismatch");
  }
  return boundary(diagnostic, [&] {
    auto const status = borrow_result_cuda(result, consumer, view, lease,
                                           real_result_lease_ops());
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, "borrow CUDA result");
  });
}

cugeo_geometry_cudf_status runtime_result_get_host_layout(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_host_table_layout* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (!process_usable()) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                  "result process mismatch");
  }
  return boundary(diagnostic, [&] {
    auto const status = get_result_host_layout(result, output);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      throw StatusError(status, "get result host layout");
    }
  });
}

cugeo_geometry_cudf_status runtime_result_lease_release(cugeo_geometry_cudf_result_lease* lease,
                                          cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (!process_usable()) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_SUCCESS, "");
  }
  return boundary(diagnostic, [&] {
    auto const status = release_result_lease(lease);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, "release CUDA result lease");
  });
}

cugeo_geometry_cudf_status runtime_result_to_host(cugeo_geometry_cudf_result* result,
                                    cugeo_geometry_cudf_mutable_host_table_desc* output,
                                    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (!process_usable()) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                  "result process mismatch");
  }
  return boundary(diagnostic, [&] {
    auto const status = export_result_to_host(result, output,
                                              real_host_export_ops());
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, "export result to host");
  });
}

cugeo_geometry_cudf_status runtime_result_export_arrow_device(
  cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_cuda_consumer const* consumer,
  cugeo_geometry_cudf_arrow_decimal_width decimal_width, ArrowSchema* schema, ArrowDeviceArray* array,
  cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (!process_usable()) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                  "result process mismatch");
  }
  return boundary(diagnostic, [&] {
    char const* detail = "export Arrow Device result";
    auto const status = export_result_arrow_device(
      result, consumer, decimal_width, schema, array, real_native_arrow_export_ops(), &detail);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      throw StatusError(status, detail);
    }
  });
}

cugeo_geometry_cudf_status runtime_result_export_arrow_schema(
  cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_arrow_decimal_width decimal_width, ArrowSchema* schema,
  cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  if (!process_usable()) {
    if (!prepare_diagnostic(diagnostic)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
    return finish(diagnostic, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                  "result process mismatch");
  }
  return export_result_arrow_schema(
    result, decimal_width, schema, real_native_arrow_export_ops(), diagnostic);
}

}
