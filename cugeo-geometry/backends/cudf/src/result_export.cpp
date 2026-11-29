// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "result_export.hpp"

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "cuda_status.hpp"
#include "native_context_state.hpp"
#include "logical_type_contract.hpp"
#include "native_result_state.hpp"
#include "process_identity.hpp"
#include "result_export_kernels.hpp"
#include "result_geoarrow.hpp"
#include "result_handle.hpp"

#include <cuda/stream_ref>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

enum class ResultLeasePhase : std::uint8_t {
  unrecorded,
  recorded,
  synchronized,
  event_destroyed,
  committed,
};

struct cugeo_geometry_cudf_result_lease final {
  cugeo_geometry_cudf_result_lease(std::pmr::memory_resource* selected_resource,
                     void* selected_owner,
                     void (*selected_release_owner)(void*) noexcept,
                     cugeo::geometry::cudf::detail::ResultLeaseOps selected_ops,
                     void* selected_native_context, CUcontext selected_context,
                     CUstream selected_stream, std::uint64_t selected_pid) noexcept
      : resource(selected_resource), owner(selected_owner),
        release_owner(selected_release_owner), ops(selected_ops),
        native_context(selected_native_context), cuda_context(selected_context),
        consumer_stream(selected_stream), creator_pid(selected_pid) {}

  std::pmr::memory_resource* resource{};
  void* owner{};
  void (*release_owner)(void*) noexcept{};
  cugeo::geometry::cudf::detail::ResultLeaseOps ops{};
  void* native_context{};
  CUcontext cuda_context{};
  CUstream consumer_stream{};
  CUevent retirement_event{};
  std::uint64_t creator_pid{};
  ResultLeasePhase phase{ResultLeasePhase::unrecorded};
};

namespace cugeo::geometry::cudf::detail {
namespace {

// The GeoArrow buffers of GEOMETRY_GEOARROW column `index` of `input`'s
// table: of its type and rows.
GeoArrowBuffers const& geoarrow_entry(GeoArrowBuffers const* geoarrow, std::uint64_t index,
                                      cugeo_geometry_cudf_column_view const& input)
{
  if (geoarrow == nullptr || geoarrow[index].geometry_type != input.geometry_type ||
      !geoarrow_type_valid(input.geometry_type) || geoarrow[index].rows != input.row_count ||
      geoarrow[index].validity != input.validity.data) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result GeoArrow buffers");
  }
  return geoarrow[index];
}

// Enqueues on `stream` the copies of a GeoArrow column's list offsets,
// outermost level first, into target.text_offsets and its ordinate arrays, x
// first, into target.values (api.h cugeo_geometry_cudf_mutable_host_table_desc). Returns
// the first failed enqueue's error, and enqueues nothing after it.
CUresult copy_geoarrow(HostExportOps const& ops, CUstream stream, GeoArrowBuffers const& buffers,
                       cugeo_geometry_cudf_mutable_host_column_desc const& target) noexcept
{
  auto* offsets = reinterpret_cast<std::uint8_t*>(target.text_offsets);
  for (std::uint32_t level = 0; level < buffers.levels; ++level) {
    auto const bytes = buffers.offset_entries[level] * sizeof(std::int64_t);
    if (auto const copied =
          ops.copy_to_host(offsets, reinterpret_cast<CUdeviceptr>(buffers.offsets[level]),
                           static_cast<std::size_t>(bytes), stream);
        copied != CUDA_SUCCESS) {
      return copied;
    }
    offsets += bytes;
  }
  auto* values = static_cast<std::uint8_t*>(target.values);
  auto const bytes = buffers.coordinates * sizeof(double);
  for (std::uint32_t k = 0; k < buffers.ordinates && bytes != 0; ++k) {
    if (auto const copied =
          ops.copy_to_host(values, reinterpret_cast<CUdeviceptr>(buffers.ordinate_data[k]),
                           static_cast<std::size_t>(bytes), stream);
        copied != CUDA_SUCCESS) {
      return copied;
    }
    values += bytes;
  }
  return CUDA_SUCCESS;
}

// Pops the current context: CUGEO_GEOMETRY_CUDF_SUCCESS when it was `expected`, the class of
// a failed pop, or CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE when another context was current.
cugeo_geometry_cudf_status pop_exact(CUresult (*leave_context)(CUcontext*) noexcept,
                       CUcontext expected) noexcept
{
  CUcontext popped{};
  if (auto const left = leave_context(&popped); left != CUDA_SUCCESS) {
    return cuda_status_class(left);
  }
  return popped == expected ? CUGEO_GEOMETRY_CUDF_SUCCESS : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}

// Records `event` on `stream` and waits for it: the first failed call's error.
CUresult record_and_wait(HostExportOps const& ops, CUevent event, CUstream stream) noexcept
{
  auto const recorded = ops.event_record(event, stream);
  return recorded != CUDA_SUCCESS ? recorded : ops.event_synchronize(event);
}

bool zero_reserved(std::uint64_t const (&values)[4]) noexcept
{
  return std::all_of(std::begin(values), std::end(values),
                     [](auto value) { return value == 0; });
}

bool identity_equal(cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) noexcept
{
  return left.hi == right.hi && left.lo == right.lo;
}

std::uint64_t type_width(std::uint32_t type, std::int32_t decimal_precision)
{
  if (auto const width = fixed_value_bytes(type, decimal_precision); width != 0) return width;
  throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL
                                           ? "host export decimal precision"
                                           : "host export logical type");
}

CUresult enter(CUcontext context) noexcept { return cuCtxPushCurrent(context); }
CUresult leave(CUcontext* context) noexcept { return cuCtxPopCurrent(context); }
CUresult stream_context(CUstream stream, CUcontext* context) noexcept
{
  return cuStreamGetCtx(stream, context);
}
CUresult wait_event(CUstream stream, CUevent event) noexcept
{
  return cuStreamWaitEvent(stream, event, 0);
}
CUresult create_event(CUevent* event) noexcept
{
  return cuEventCreate(event, CU_EVENT_DISABLE_TIMING);
}
CUresult record_event(CUevent event, CUstream stream) noexcept
{
  return cuEventRecord(event, stream);
}
CUresult synchronize_stream(CUstream stream) noexcept
{
  return cuStreamSynchronize(stream);
}
CUresult synchronize_event(CUevent event) noexcept
{
  return cuEventSynchronize(event);
}
CUresult destroy_event(CUevent event) noexcept { return cuEventDestroy(event); }
// On the export stream, not the legacy stream: the temporary is a
// stream-ordered pool allocation of that stream.
CUresult copy_to_host(void* output, CUdeviceptr input, std::size_t bytes,
                      CUstream stream) noexcept
{
  return cuMemcpyDtoHAsync(output, input, bytes, stream);
}

void quarantine_native(void* opaque) noexcept
{
  if (opaque != nullptr) {
    static_cast<NativeContextState*>(opaque)->quarantine_pending_work();
  }
}

bool native_quarantined(void* opaque) noexcept
{
  return opaque == nullptr ||
         static_cast<NativeContextState*>(opaque)->pending_work_quarantined();
}

struct RealExportReservation final {
  std::unique_ptr<export_reservation> reservation;
};

cugeo_geometry_cudf_status real_admit(void* opaque, std::uint64_t bytes, void** output) noexcept
{
  if (opaque == nullptr || output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  *output = nullptr;
  try {
    auto owner = std::make_unique<RealExportReservation>();
    owner->reservation =
      static_cast<NativeResultState*>(opaque)->admit_export(bytes);
    *output = owner.release();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status real_allocate(void* opaque, std::uint64_t bytes, CUstream stream,
                           CUdeviceptr* output) noexcept
{
  if (opaque == nullptr || output == nullptr || bytes == 0 ||
      bytes > std::numeric_limits<std::size_t>::max()) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  *output = 0;
  try {
    auto& reservation =
      *static_cast<RealExportReservation*>(opaque)->reservation;
    auto pointer = reservation.resource().allocate(
      ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream)},
      static_cast<std::size_t>(bytes), 256);
    *output = reinterpret_cast<CUdeviceptr>(pointer);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

cugeo_geometry_cudf_status real_free(void* opaque, CUdeviceptr pointer, std::uint64_t bytes,
                       CUstream stream) noexcept
{
  if (opaque == nullptr || pointer == 0 || bytes == 0 ||
      bytes > std::numeric_limits<std::size_t>::max()) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  try {
    auto& reservation =
      *static_cast<RealExportReservation*>(opaque)->reservation;
    reservation.resource().deallocate(
      ::cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream)},
      reinterpret_cast<void*>(pointer), static_cast<std::size_t>(bytes), 256);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (...) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

cugeo_geometry_cudf_status real_release(void* opaque) noexcept
{
  if (opaque == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto owner = std::unique_ptr<RealExportReservation>(
    static_cast<RealExportReservation*>(opaque));
  try {
    owner->reservation->release();
    owner->reservation.reset();
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (...) {
    (void)owner.release();
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

constexpr ResultLeaseOps kLeaseOps{native_quarantined,
                                    stream_context, wait_event, enter, leave,
                                    create_event, record_event,
                                    synchronize_stream, destroy_event,
                                    quarantine_native};
constexpr HostExportOps kHostOps{native_quarantined,
                                  enter, leave, real_admit, real_allocate,
                                  real_free, real_release,
                                  launch_host_normalize, create_event,
                                  record_event, synchronize_event,
                                  synchronize_stream, destroy_event,
                                  copy_to_host, quarantine_native};

void destroy_lease(cugeo_geometry_cudf_result_lease* lease) noexcept
{
  auto* resource = lease->resource;
  lease->~cugeo_geometry_cudf_result_lease();
  resource->deallocate(lease, sizeof(cugeo_geometry_cudf_result_lease),
                       alignof(cugeo_geometry_cudf_result_lease));
}

cugeo_geometry_cudf_result_lease* make_lease(ResultExportSource const& source,
                               ResultLeaseOps const& ops, CUstream stream)
{
  auto* resource = source.object_resource;
  void* storage = resource->allocate(sizeof(cugeo_geometry_cudf_result_lease),
                                     alignof(cugeo_geometry_cudf_result_lease));
  try {
    return ::new (storage) cugeo_geometry_cudf_result_lease(
      resource, source.owner, source.release_owner, ops, source.native_context,
      reinterpret_cast<CUcontext>(source.cuda_context), stream,
      source.creator_pid);
  } catch (...) {
    resource->deallocate(storage, sizeof(cugeo_geometry_cudf_result_lease),
                         alignof(cugeo_geometry_cudf_result_lease));
    throw;
  }
}

struct Range final { std::uintptr_t begin{}, end{}; };

Range checked_range(void* pointer, std::uint64_t bytes)
{
  auto const begin = reinterpret_cast<std::uintptr_t>(pointer);
  if ((bytes == 0 && pointer != nullptr) || (bytes != 0 && pointer == nullptr) ||
      bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "host output span");
  }
  return {begin, begin + bytes};
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment)
{
  auto const remainder = value % alignment;
  if (remainder == 0) return value;
  auto const add = alignment - remainder;
  if (value > std::numeric_limits<std::uint64_t>::max() - add) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "host export temporary extent");
  }
  return value + add;
}

struct TempColumn final {
  std::uint64_t values_offset{};
  std::uint64_t validity_offset{};
  // Bytes of one value; 0 for an offsets or GeoArrow column.
  std::uint64_t value_bytes{};
  bool converted{};
};

struct HostClosure final {
  void* owner{};
  void (*release_owner)(void*) noexcept{};
  void* admission_state{};
  void* native_context{};
  HostExportOps ops{};
  void* reservation{};
  CUcontext context{};
  CUstream stream{};
  CUevent event{};
  CUdeviceptr temporary{};
  std::uint64_t temporary_bytes{};
  bool event_live{};
  bool allocation_live{};
};

struct HostClosureDeleter final {
  std::pmr::memory_resource* resource{};
  void operator()(HostClosure* value) const noexcept {
    if (value == nullptr) return;
    std::pmr::polymorphic_allocator<HostClosure> allocator{resource};
    allocator.delete_object(value);
  }
};

void quarantine(HostClosure* closure) noexcept
{
  if (closure->ops.quarantine != nullptr) {
    closure->ops.quarantine(closure->native_context);
  }
  (void)closure;  // Complete retained closure is intentionally unreachable.
}

}

ResultLeaseOps const& real_result_lease_ops() noexcept { return kLeaseOps; }
HostExportOps const& real_host_export_ops() noexcept { return kHostOps; }

cugeo_geometry_cudf_status get_result_host_layout(
    cugeo_geometry_cudf_result* result, cugeo_geometry_cudf_host_table_layout* output) noexcept
{
  if (result == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto const& state = result->state();
  return get_result_host_layout_source(state.public_view(),
                                       state.geoarrow_buffers().empty()
                                         ? nullptr
                                         : state.geoarrow_buffers().data(),
                                       output);
}

cugeo_geometry_cudf_status get_result_host_layout_source(
    cugeo_geometry_cudf_table_view const& source, GeoArrowBuffers const* geoarrow,
    cugeo_geometry_cudf_host_table_layout* output) noexcept
{
  if (output == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (output->struct_size != sizeof(*output)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (output->reserved0 != 0 || !zero_reserved(output->reserved)) {
    return CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO;
  }
  if (source.struct_size != sizeof(source) || source.reserved0 != 0 ||
      !zero_reserved(source.reserved) ||
      (source.column_count == 0) != (source.columns == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  if (output->column_count != source.column_count ||
      (output->column_count == 0) != (output->columns == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH;
  }
  try {
    for (std::uint64_t index = 0; index < source.column_count; ++index) {
      auto const& target = output->columns[index];
      if (target.struct_size != sizeof(target)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "host layout column ABI");
      }
      if (!zero_reserved(target.reserved)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
                          "host layout column reserved");
      }
    }
    for (std::uint64_t index = 0; index < source.column_count; ++index) {
      auto const& input = source.columns[index];
      auto& target = output->columns[index];
      auto const struct_size = target.struct_size;
      target = {};
      target.struct_size = struct_size;
      target.field_id = input.field_id;
      target.logical_type = input.logical_type;
      target.decimal_precision = input.decimal_precision;
      target.decimal_scale = input.decimal_scale;
      target.time_unit = input.time_unit;
      target.timestamp_adjusted_to_utc = input.timestamp_adjusted_to_utc;
      target.type_digest = input.type_digest;
      target.nullable = input.nullable;
      target.layout = input.layout;
      target.field_name = input.field_name;
      target.row_count = input.row_count;
      target.geometry_type = input.geometry_type;
      if (input.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
        auto const& buffers = geoarrow_entry(geoarrow, index, input);
        target.values_bytes = buffers.values_bytes();
        target.text_offsets_bytes = buffers.offsets_bytes();
      } else {
        target.values_bytes = input.values_bytes;
        target.text_offsets_bytes = input.text_offsets_bytes;
        target.text_chars_bytes = input.text_chars_bytes;
      }
      target.validity_bytes = input.nullable == 0 ? 0 : input.row_count;
    }
    output->shape = source.shape;
    output->row_count = source.row_count;
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  } catch (...) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

cugeo_geometry_cudf_status borrow_result_cuda(cugeo_geometry_cudf_result* result,
                                cugeo_geometry_cudf_cuda_consumer const* consumer,
                                cugeo_geometry_cudf_table_view* view,
                                cugeo_geometry_cudf_result_lease** output,
                                ResultLeaseOps const& ops) noexcept
{
  if (result == nullptr) {
    if (output != nullptr) *output = nullptr;
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  auto const& state = result->state();
  auto const& info = result->context()->info();
  ResultExportSource source{
    result->creator_pid(), info.device_ordinal, info.cuda_context,
    info.context_identity,
    reinterpret_cast<CUstream>(state.execution_stream().get()),
    state.completion_event(), &state.public_view(), result,
    [](void* value) noexcept { static_cast<cugeo_geometry_cudf_result*>(value)->retain(); },
    [](void* value) noexcept { static_cast<cugeo_geometry_cudf_result*>(value)->release(); },
    const_cast<NativeResultState*>(&state), state.native_context(),
    result->resource_for_destroy()};
  return borrow_result_cuda_source(source, consumer, view, output, ops);
}

cugeo_geometry_cudf_status borrow_result_cuda_source(ResultExportSource const& source,
                                       cugeo_geometry_cudf_cuda_consumer const* consumer,
                                       cugeo_geometry_cudf_table_view* view,
                                       cugeo_geometry_cudf_result_lease** output,
                                       ResultLeaseOps const& ops) noexcept
{
  if (output != nullptr) *output = nullptr;
  if (consumer == nullptr || view == nullptr || output == nullptr ||
      source.view == nullptr || source.owner == nullptr ||
      source.retain_owner == nullptr || source.release_owner == nullptr ||
      source.object_resource == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (source.creator_pid != current_process_id()) {
    return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  }
  if (consumer->struct_size != sizeof(cugeo_geometry_cudf_cuda_consumer)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (consumer->reserved0 != 0 || !zero_reserved(consumer->reserved)) {
    return CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO;
  }
  if (consumer->device_ordinal != source.device_ordinal) return CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH;
  if (!identity_equal(consumer->context_identity, source.context_identity)) {
    return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  }
  if (consumer->cuda_context == 0 || consumer->cuda_context != source.cuda_context) {
    return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  }
  auto const stream = reinterpret_cast<CUstream>(consumer->consumer_stream);
  if (stream == nullptr || stream == CU_STREAM_LEGACY || stream == CU_STREAM_PER_THREAD) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (ops.stream_get_context == nullptr || ops.stream_wait_event == nullptr ||
      ops.is_quarantined == nullptr ||
      ops.enter_context == nullptr || ops.leave_context == nullptr ||
      ops.event_create == nullptr || ops.event_record == nullptr ||
      ops.stream_synchronize == nullptr || ops.event_destroy == nullptr ||
      ops.quarantine == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  if (ops.is_quarantined(source.native_context)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  CUcontext stream_owner{};
  if (auto const owned = ops.stream_get_context(stream, &stream_owner);
      owned != CUDA_SUCCESS) {
    return cuda_status_class(owned, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  }
  auto const expected = reinterpret_cast<CUcontext>(source.cuda_context);
  if (stream_owner != expected) return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  cugeo_geometry_cudf_result_lease* lease{};
  try {
    lease = make_lease(source, ops, stream);
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
  source.retain_owner(source.owner);
  if (auto const entered = ops.enter_context(expected); entered != CUDA_SUCCESS) {
    source.release_owner(source.owner);
    destroy_lease(lease);
    return cuda_status_class(entered, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
  }
  if (auto const waited = ops.stream_wait_event(stream, source.completion_event);
      waited != CUDA_SUCCESS) {
    CUcontext popped{};
    (void)ops.leave_context(&popped);
    // A failed wait may still have been accepted by the driver. The complete
    // preallocated lease closure retains the result until process retirement.
    ops.quarantine(source.native_context);
    (void)lease;
    return cuda_status_class(waited);
  }
  if (auto const left = pop_exact(ops.leave_context, expected); left != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    ops.quarantine(source.native_context);
    (void)lease;
    return left;
  }
  *view = *source.view;
  *output = lease;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status release_result_lease(cugeo_geometry_cudf_result_lease* lease,
                                  ResultLeaseOps const* override_ops) noexcept
{
  if (lease == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (lease->creator_pid != current_process_id()) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  auto const& ops = override_ops == nullptr ? lease->ops : *override_ops;
  if (lease->phase == ResultLeasePhase::committed) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (ops.enter_context == nullptr || ops.leave_context == nullptr ||
      ops.is_quarantined == nullptr ||
      ops.event_create == nullptr || ops.event_record == nullptr ||
      ops.stream_synchronize == nullptr || ops.event_destroy == nullptr ||
      ops.quarantine == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  if (ops.is_quarantined(lease->native_context)) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  if (auto const entered = ops.enter_context(lease->cuda_context);
      entered != CUDA_SUCCESS) {
    return cuda_status_class(entered);
  }
  cugeo_geometry_cudf_status status = CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (lease->phase == ResultLeasePhase::unrecorded &&
      lease->retirement_event == nullptr) {
    status = cuda_status_class(ops.event_create(&lease->retirement_event));
  }
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS && lease->phase == ResultLeasePhase::unrecorded) {
    status = cuda_status_class(
        ops.event_record(lease->retirement_event, lease->consumer_stream));
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) lease->phase = ResultLeasePhase::recorded;
  }
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS && lease->phase == ResultLeasePhase::recorded) {
    status = cuda_status_class(ops.stream_synchronize(lease->consumer_stream));
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) lease->phase = ResultLeasePhase::synchronized;
  }
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS && lease->phase == ResultLeasePhase::synchronized) {
    status = cuda_status_class(ops.event_destroy(lease->retirement_event));
    if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
      lease->retirement_event = nullptr;
      lease->phase = ResultLeasePhase::event_destroyed;
    }
  }
  if (auto const left = pop_exact(ops.leave_context, lease->cuda_context);
      left != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    ops.quarantine(lease->native_context);
    return left;
  }
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
  lease->phase = ResultLeasePhase::committed;
  auto* owner = lease->owner;
  auto release_owner = lease->release_owner;
  // Release attempts for one handle are caller-serialized. No synchronization
  // object may remain held while successful release invalidates this storage.
  destroy_lease(lease);
  release_owner(owner);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status export_result_to_host(cugeo_geometry_cudf_result* result,
                                   cugeo_geometry_cudf_mutable_host_table_desc* output,
                                   HostExportOps const& ops) noexcept
{
  if (result == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto const& state = result->state();
  auto const& info = result->context()->info();
  ResultExportSource source{
    result->creator_pid(), info.device_ordinal, info.cuda_context,
    info.context_identity,
    reinterpret_cast<CUstream>(state.execution_stream().get()),
    state.completion_event(), &state.public_view(), result,
    [](void* value) noexcept { static_cast<cugeo_geometry_cudf_result*>(value)->retain(); },
    [](void* value) noexcept { static_cast<cugeo_geometry_cudf_result*>(value)->release(); },
    const_cast<NativeResultState*>(&state), state.native_context(),
    result->resource_for_destroy(),
    state.geoarrow_buffers().empty() ? nullptr : state.geoarrow_buffers().data()};
  return export_result_to_host_source(source, output, ops);
}

cugeo_geometry_cudf_status export_result_to_host_source(ResultExportSource const& source_state,
                                          cugeo_geometry_cudf_mutable_host_table_desc* output,
                                          HostExportOps const& ops) noexcept
{
  if (output == nullptr || source_state.view == nullptr ||
      source_state.owner == nullptr || source_state.retain_owner == nullptr ||
      source_state.release_owner == nullptr ||
      source_state.admission_state == nullptr ||
      source_state.object_resource == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (source_state.creator_pid != current_process_id()) {
    return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  }
  if (output->struct_size != sizeof(*output)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (output->reserved0 != 0 || !zero_reserved(output->reserved)) {
    return CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO;
  }
  auto const& full_source = *source_state.view;
  if (full_source.struct_size != sizeof(full_source) ||
      full_source.reserved0 != 0 || !zero_reserved(full_source.reserved)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  if (output->shape != full_source.shape) return CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
  if (output->row_count != full_source.row_count ||
      output->column_count > full_source.column_count) return CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH;
  if (full_source.column_count > std::numeric_limits<std::size_t>::max()) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  if (full_source.column_count >
      (std::numeric_limits<std::size_t>::max() - 2) / 4) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  if ((output->column_count != 0 && output->columns == nullptr) ||
      (full_source.column_count != 0 && full_source.columns == nullptr)) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (output->column_count == 0 && output->columns != nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  if (full_source.column_count == 0 && full_source.columns != nullptr) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  try {
    std::pmr::vector<cugeo_geometry_cudf_column_view> selected(source_state.object_resource);
    std::pmr::vector<GeoArrowBuffers> selected_geoarrow(source_state.object_resource);
    selected.reserve(static_cast<std::size_t>(output->column_count));
    if (source_state.geoarrow != nullptr) {
      selected_geoarrow.reserve(static_cast<std::size_t>(output->column_count));
    }
    for (std::uint64_t index = 0; index < output->column_count; ++index) {
      auto const& target = output->columns[index];
      if (target.struct_size != sizeof(target)) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
      if (!zero_reserved(target.reserved)) return CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO;
      auto const id = target.field_id;
      auto const* input = std::find_if(full_source.columns,
        full_source.columns + full_source.column_count,
        [id](auto const& column) { return column.field_id == id; });
      if (input == full_source.columns + full_source.column_count) {
        return CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH;
      }
      selected.push_back(*input);
      if (source_state.geoarrow != nullptr) {
        selected_geoarrow.push_back(source_state.geoarrow[input - full_source.columns]);
      }
    }
    auto source = full_source;
    source.column_count = selected.size();
    source.columns = selected.empty() ? nullptr : selected.data();
    auto const* geoarrow = selected_geoarrow.empty() ? nullptr : selected_geoarrow.data();

    auto const table_snapshot = *output;
    std::pmr::vector<Range> ranges(source_state.object_resource);
    std::pmr::vector<TempColumn> temporary(source_state.object_resource);
    std::pmr::vector<cugeo_geometry_cudf_column_view> source_columns(
      source_state.object_resource);
    std::pmr::vector<cugeo_geometry_cudf_mutable_host_column_desc> destinations(
      source_state.object_resource);
    temporary.resize(static_cast<std::size_t>(source.column_count));
    source_columns.resize(static_cast<std::size_t>(source.column_count));
    destinations.resize(static_cast<std::size_t>(source.column_count));
    ranges.reserve(static_cast<std::size_t>(source.column_count) * 4 + 2);
    ranges.push_back(checked_range(output, sizeof(*output)));
    if (source.column_count != 0) {
      if (source.column_count >
          std::numeric_limits<std::uint64_t>::max() /
            sizeof(cugeo_geometry_cudf_mutable_host_column_desc)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                          "host column descriptor extent");
      }
      ranges.push_back(checked_range(
        table_snapshot.columns,
        source.column_count * sizeof(cugeo_geometry_cudf_mutable_host_column_desc)));
    }
    std::uint64_t temporary_bytes{};
    for (std::uint64_t index = 0; index < source.column_count; ++index) {
      auto const& input = source.columns[index];
      auto const& target = table_snapshot.columns[index];
      if (input.struct_size != sizeof(input) ||
          !zero_reserved(input.reserved) ||
          input.validity.struct_size != sizeof(input.validity) ||
          input.validity.reserved0 != 0 || !zero_reserved(input.validity.reserved)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result view invariant");
      }
      if (target.struct_size != sizeof(target)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "host column ABI");
      }
      if (!zero_reserved(target.reserved)) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "host column reserved");
      }
      if (target.field_id != input.field_id ||
          target.logical_type != input.logical_type ||
          target.decimal_precision != input.decimal_precision ||
          target.decimal_scale != input.decimal_scale ||
          target.time_unit != input.time_unit ||
          target.timestamp_adjusted_to_utc != input.timestamp_adjusted_to_utc ||
          std::memcmp(target.type_digest.bytes, input.type_digest.bytes,
                      sizeof(input.type_digest.bytes)) != 0 ||
          target.nullable != input.nullable || target.layout != input.layout ||
          target.geometry_type != input.geometry_type) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "host column contract");
      }
      if (target.field_name.size != input.field_name.size ||
          (target.field_name.size != 0 &&
           (target.field_name.data == nullptr || input.field_name.data == nullptr ||
            std::memcmp(target.field_name.data, input.field_name.data,
                        static_cast<std::size_t>(target.field_name.size)) != 0))) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "host column name");
      }
      if (target.row_count != source.row_count || input.row_count != source.row_count) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "host column rows");
      }
      std::uint64_t values_bytes{};
      if (input.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
        auto const& buffers = geoarrow_entry(geoarrow, index, input);
        auto const ordinates_bytes = buffers.values_bytes();
        auto const offsets_bytes = buffers.offsets_bytes();
        if (input.values != nullptr || input.values_bytes != 0 ||
            input.text_offsets != nullptr || input.text_offsets_bytes != 0 ||
            input.text_chars != nullptr || input.text_chars_bytes != 0 ||
            target.text_chars != nullptr || target.text_chars_bytes != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "host GeoArrow layout");
        }
        if (target.values_bytes != ordinates_bytes ||
            target.text_offsets_bytes != offsets_bytes ||
            ordinates_bytes > std::numeric_limits<std::size_t>::max() ||
            offsets_bytes > std::numeric_limits<std::size_t>::max()) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "host GeoArrow extent");
        }
        auto values_range = checked_range(target.values, target.values_bytes);
        auto offsets_range = checked_range(target.text_offsets, target.text_offsets_bytes);
        if (values_range.begin != values_range.end) ranges.push_back(values_range);
        if (offsets_range.begin != offsets_range.end) ranges.push_back(offsets_range);
      } else if (result_offsets_type(input.logical_type, input.layout)) {
        if (source.row_count == std::numeric_limits<std::uint64_t>::max() ||
            source.row_count + 1 >
                std::numeric_limits<std::uint64_t>::max() /
                    sizeof(std::int64_t)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "host text offsets extent");
        }
        auto const offsets_bytes =
            (source.row_count + 1) * sizeof(std::int64_t);
        if (!result_layout_admitted(input.logical_type, input.layout) ||
            input.values != nullptr ||
            input.values_bytes != 0 || target.values != nullptr ||
            target.values_bytes != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "host text layout");
        }
        if (input.text_offsets_bytes != offsets_bytes ||
            target.text_offsets_bytes != input.text_offsets_bytes ||
            target.text_chars_bytes != input.text_chars_bytes ||
            input.text_offsets_bytes > std::numeric_limits<std::size_t>::max() ||
            input.text_chars_bytes > std::numeric_limits<std::size_t>::max() ||
            input.text_offsets == nullptr ||
            (input.text_chars_bytes != 0 && input.text_chars == nullptr)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "host text extent");
        }
        auto offsets_range = checked_range(target.text_offsets,
                                           target.text_offsets_bytes);
        auto chars_range = checked_range(target.text_chars,
                                         target.text_chars_bytes);
        if (offsets_range.begin != offsets_range.end) ranges.push_back(offsets_range);
        if (chars_range.begin != chars_range.end) ranges.push_back(chars_range);
      } else {
        if (input.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_FIXED_WIDTH ||
            input.text_offsets != nullptr || input.text_offsets_bytes != 0 ||
            input.text_chars != nullptr || input.text_chars_bytes != 0 ||
            target.text_offsets != nullptr || target.text_offsets_bytes != 0 ||
            target.text_chars != nullptr || target.text_chars_bytes != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                            "host fixed-width text storage");
        }
        auto const width = type_width(input.logical_type, input.decimal_precision);
        temporary[index].value_bytes = width;
        if (source.row_count != 0 && width >
            std::numeric_limits<std::uint64_t>::max() / source.row_count) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "host values extent");
        }
        values_bytes = source.row_count * width;
        if (input.values_bytes != values_bytes || target.values_bytes != values_bytes ||
            values_bytes > std::numeric_limits<std::size_t>::max() ||
            (values_bytes != 0 && input.values == nullptr)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "host values extent");
        }
        auto values_range = checked_range(target.values, target.values_bytes);
        if (values_range.begin != values_range.end) ranges.push_back(values_range);
      }
      if (input.nullable == 0) {
        if (target.validity != nullptr || target.validity_bytes != 0 ||
            input.validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID ||
            input.validity.data != nullptr || input.validity.byte_length != 0 ||
            input.validity.bit_offset != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, "nonnullable host validity");
        }
      } else {
        if (target.validity_bytes != source.row_count) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "host validity extent");
        }
        auto validity_range = checked_range(target.validity, target.validity_bytes);
        if (validity_range.begin != validity_range.end) ranges.push_back(validity_range);
        if (input.validity.encoding == CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0) {
          auto const mask_bytes = source.row_count / 8 +
                                  (source.row_count % 8 == 0 ? 0 : 1);
          if (input.validity.data == nullptr ||
              input.validity.byte_length != mask_bytes ||
              input.validity.bit_offset != 0) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, "result bitmask extent");
          }
          temporary_bytes = align_up(temporary_bytes, 8);
          temporary[index].values_offset = temporary_bytes;
          if (values_bytes > std::numeric_limits<std::uint64_t>::max() - temporary_bytes) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "host temporary values");
          }
          temporary_bytes += values_bytes;
          temporary_bytes = align_up(temporary_bytes, 8);
          temporary[index].validity_offset = temporary_bytes;
          if (source.row_count > std::numeric_limits<std::uint64_t>::max() - temporary_bytes) {
            throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "host temporary validity");
          }
          temporary_bytes += source.row_count;
          temporary[index].converted = true;
        } else if (input.validity.encoding != CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID ||
                   input.validity.data != nullptr ||
                   input.validity.byte_length != 0 ||
                   input.validity.bit_offset != 0) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_VALIDITY, "result validity encoding");
        }
      }
      source_columns[static_cast<std::size_t>(index)] = input;
      destinations[static_cast<std::size_t>(index)] = target;
    }
    std::sort(ranges.begin(), ranges.end(), [](auto left, auto right) {
      return left.begin < right.begin;
    });
    for (std::size_t index = 1; index < ranges.size(); ++index) {
      if (ranges[index].begin < ranges[index - 1].end) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "overlapping host outputs");
      }
    }
    if (ops.is_quarantined == nullptr || ops.enter_context == nullptr ||
        ops.leave_context == nullptr ||
        ops.admit == nullptr || ops.allocate == nullptr || ops.free == nullptr ||
        ops.release == nullptr || ops.normalize == nullptr ||
        ops.event_create == nullptr || ops.event_record == nullptr ||
        ops.event_synchronize == nullptr || ops.stream_synchronize == nullptr ||
        ops.event_destroy == nullptr ||
        ops.copy_to_host == nullptr || ops.quarantine == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "host export operations");
    }

    std::pmr::polymorphic_allocator<HostClosure> closure_allocator{
      source_state.object_resource};
    std::unique_ptr<HostClosure, HostClosureDeleter> closure{
      closure_allocator.new_object<HostClosure>(),
      HostClosureDeleter{source_state.object_resource}};
    closure->owner = source_state.owner;
    closure->release_owner = source_state.release_owner;
    closure->admission_state = source_state.admission_state;
    closure->native_context = source_state.native_context;
    closure->ops = ops;
    closure->context = reinterpret_cast<CUcontext>(source_state.cuda_context);
    closure->stream = source_state.execution_stream;
    closure->temporary_bytes = temporary_bytes;
    if (ops.is_quarantined(closure->native_context)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "host export context quarantined");
    }
    source_state.retain_owner(source_state.owner);
    if (auto const entered = ops.enter_context(closure->context); entered != CUDA_SUCCESS) {
      source_state.release_owner(source_state.owner);
      throw StatusError(cuda_status_class(entered, CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH),
                        "enter host export context");
    }
    bool leave_attempted = false;
    cugeo_geometry_cudf_status left = CUGEO_GEOMETRY_CUDF_SUCCESS;
    auto leave_once = [&]() noexcept {
      if (!leave_attempted) {
        leave_attempted = true;
        left = pop_exact(ops.leave_context, closure->context);
      }
      return left;
    };
    auto fail_uncertain = [&](cugeo_geometry_cudf_status status) -> cugeo_geometry_cudf_status {
      // Every post-entry uncertain path gets exactly one best-effort pop. A
      // failed/mismatched pop is never retried because stack state is unknown.
      (void)leave_once();
      quarantine(closure.release());
      return status;
    };
    if (auto const created = ops.event_create(&closure->event); created != CUDA_SUCCESS) {
      if (auto const popped = leave_once(); popped != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        return fail_uncertain(popped);
      }
      source_state.release_owner(source_state.owner);
      return cuda_status_class(created);
    }
    closure->event_live = true;
    auto status = ops.admit(closure->admission_state, temporary_bytes,
                            &closure->reservation);
    if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      if (auto const destroyed = ops.event_destroy(closure->event);
          destroyed != CUDA_SUCCESS) {
        return fail_uncertain(cuda_status_class(destroyed));
      }
      closure->event_live = false;
      if (auto const popped = leave_once(); popped != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        return fail_uncertain(popped);
      }
      source_state.release_owner(source_state.owner);
      return status;
    }
    if (temporary_bytes != 0) {
      status = ops.allocate(closure->reservation, temporary_bytes,
                            closure->stream, &closure->temporary);
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        if (ops.release(closure->reservation) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
          return fail_uncertain(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
        }
        closure->reservation = nullptr;
        if (auto const destroyed = ops.event_destroy(closure->event);
            destroyed != CUDA_SUCCESS) {
          return fail_uncertain(cuda_status_class(destroyed));
        }
        closure->event_live = false;
        if (auto const popped = leave_once(); popped != CUGEO_GEOMETRY_CUDF_SUCCESS) {
          return fail_uncertain(popped);
        }
        source_state.release_owner(source_state.owner);
        return status;
      }
      closure->allocation_live = true;
      for (std::uint64_t index = 0; index < source.column_count; ++index) {
        if (!temporary[index].converted) continue;
        auto const& input = source_columns[static_cast<std::size_t>(index)];
        status = ops.normalize(
          temporary[index].value_bytes, source.row_count,
          reinterpret_cast<CUdeviceptr>(input.values),
          reinterpret_cast<CUdeviceptr>(input.validity.data),
          closure->temporary + temporary[index].values_offset,
          closure->temporary + temporary[index].validity_offset,
          closure->stream);
        if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return fail_uncertain(status);
      }
    }
    if (auto const waited = record_and_wait(ops, closure->event, closure->stream);
        waited != CUDA_SUCCESS) {
      return fail_uncertain(cuda_status_class(waited));
    }

    cugeo_geometry_cudf_status copy_status = CUGEO_GEOMETRY_CUDF_SUCCESS;
    // Enqueues a nonempty copy; false once a copy failed, with its class in
    // copy_status.
    auto enqueue = [&](void* output, CUdeviceptr input, std::uint64_t bytes) noexcept {
      if (bytes != 0) {
        copy_status = cuda_status_class(ops.copy_to_host(
          output, input, static_cast<std::size_t>(bytes), closure->stream));
      }
      return copy_status == CUGEO_GEOMETRY_CUDF_SUCCESS;
    };
    for (std::uint64_t index = 0; index < source.column_count; ++index) {
      auto const& input = source_columns[static_cast<std::size_t>(index)];
      auto const& target = destinations[static_cast<std::size_t>(index)];
      if (input.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) {
        copy_status = cuda_status_class(copy_geoarrow(
          ops, closure->stream, geoarrow_entry(geoarrow, index, input), target));
        if (copy_status != CUGEO_GEOMETRY_CUDF_SUCCESS) break;
      }
      auto const values_source = temporary[index].converted
        ? closure->temporary + temporary[index].values_offset
        : reinterpret_cast<CUdeviceptr>(input.values);
      if (input.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW &&
          (!enqueue(target.values, values_source, target.values_bytes) ||
           !enqueue(target.text_offsets, reinterpret_cast<CUdeviceptr>(input.text_offsets),
                    target.text_offsets_bytes))) {
        break;
      }
      if (!enqueue(target.text_chars, reinterpret_cast<CUdeviceptr>(input.text_chars),
                   target.text_chars_bytes)) {
        break;
      }
      if (input.nullable != 0) {
        if (temporary[index].converted) {
          if (!enqueue(target.validity,
                       closure->temporary + temporary[index].validity_offset,
                       target.validity_bytes)) {
            break;
          }
        } else if (target.validity_bytes != 0) {
          std::memset(target.validity, 1,
                      static_cast<std::size_t>(target.validity_bytes));
        }
      }
    }
    if (closure->allocation_live) {
      if (ops.free(closure->reservation, closure->temporary,
                   closure->temporary_bytes, closure->stream) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        // The enqueued copies complete before the caller's buffers are
        // returned: on the event, else on the stream.
        if (record_and_wait(ops, closure->event, closure->stream) != CUDA_SUCCESS) {
          (void)ops.stream_synchronize(closure->stream);
        }
        return fail_uncertain(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
      }
      closure->allocation_live = false;
      closure->temporary = 0;
    }
    // One wait for every enqueued copy and the stream-ordered free, after a
    // failed enqueue too: an earlier copy may still write the caller's
    // buffers. A failed event wait falls back to the stream, so no return
    // leaves a copy pending unless both waits fail.
    if (auto const waited = record_and_wait(ops, closure->event, closure->stream);
        waited != CUDA_SUCCESS) {
      (void)ops.stream_synchronize(closure->stream);
      return fail_uncertain(cuda_status_class(waited));
    }
    if (auto const destroyed = ops.event_destroy(closure->event); destroyed != CUDA_SUCCESS) {
      return fail_uncertain(cuda_status_class(destroyed));
    }
    closure->event_live = false;
    if (ops.release(closure->reservation) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      return fail_uncertain(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
    }
    closure->reservation = nullptr;
    if (auto const popped = leave_once(); popped != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      return fail_uncertain(popped);
    }
    source_state.release_owner(source_state.owner);
    return copy_status;
  } catch (StatusError const& error) {
    return error.status();
  } catch (std::bad_alloc const& error) {
    return allocation_failure_status(error);
  } catch (...) {
    return unexpected_exception_status();
  }
}

}
