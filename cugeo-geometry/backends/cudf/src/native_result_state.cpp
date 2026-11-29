// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_result_state.hpp"
#include "query_resource_owner.hpp"
#include "runtime_bridge.hpp"

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "cuda_status.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "logical_type_contract.hpp"
#include "program_records.hpp"
#include "spatial_memory_snapshot.hpp"
#include "table_records.hpp"

#include <cudf/column/column_view.hpp>
#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <exception>
#include <limits>
#include <memory_resource>
#include <rmm/device_buffer.hpp>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {

namespace {

std::atomic<std::uint64_t> raw_column_storage_live{};

class RawColumnStorage final {
 public:
  RawColumnStorage() : pointer_(::operator new(sizeof(::cudf::column))) {
    raw_column_storage_live.fetch_add(1, std::memory_order_relaxed);
  }
  RawColumnStorage(RawColumnStorage const&) = delete;
  RawColumnStorage& operator=(RawColumnStorage const&) = delete;
  RawColumnStorage(RawColumnStorage&& other) noexcept
      : pointer_(std::exchange(other.pointer_, nullptr)) {}
  RawColumnStorage& operator=(RawColumnStorage&&) = delete;
  ~RawColumnStorage() noexcept {
    if (pointer_ == nullptr) return;
    ::operator delete(pointer_);
    raw_column_storage_live.fetch_sub(1, std::memory_order_relaxed);
  }
  [[nodiscard]] void* get() const noexcept { return pointer_; }
  void release() noexcept {
    pointer_ = nullptr;
    raw_column_storage_live.fetch_sub(1, std::memory_order_relaxed);
  }

 private:
  void* pointer_{};
};

class RawTableStorage final {
 public:
  RawTableStorage() : pointer_(::operator new(sizeof(::cudf::table))) {}
  RawTableStorage(RawTableStorage const&) = delete;
  RawTableStorage& operator=(RawTableStorage const&) = delete;
  RawTableStorage(RawTableStorage&& other) noexcept
      : pointer_(std::exchange(other.pointer_, nullptr)) {}
  RawTableStorage& operator=(RawTableStorage&&) = delete;
  ~RawTableStorage() noexcept {
    if (pointer_ != nullptr) ::operator delete(pointer_);
  }
  [[nodiscard]] void* get() const noexcept { return pointer_; }
  void release() noexcept { pointer_ = nullptr; }

 private:
  void* pointer_{};
};

// Frees the adopted exports of `columns` and retires `charge`, the bytes
// `reservation` holds for them on the spatial budget. The expected outcome is
// that the released exports account for the whole charge; the context's
// memory before and after the frees is reconciled with whatever part of the
// charge they do not account for. Context-wide byte deltas are not compared:
// exports share allocation pages and another execution may allocate in the
// same context meanwhile. True when the charge is retired; false when the
// context's memory cannot be read, the coordinator rejects the
// reconciliation, or the released exports do not account for the charge:
// `reservation` must then stay live. `columns` holds the context only until
// its exports are released; the caller holds it for the second read.
template <class Reservation>
bool retire_adopted_spatial(ResultColumns& columns, Reservation& reservation,
                            std::uint64_t charge) noexcept
{
  if (charge == 0) return true;
  auto* const spatial = columns.spatial_context();
  spatial_memory_info_snapshot before{};
  spatial_memory_info_snapshot after{};
  if (spatial == nullptr || columns.spatial_snapshot == nullptr ||
      !columns.spatial_snapshot(spatial, &before)) {
    return false;
  }
  auto const released = columns.release_adopted();
  if (!columns.spatial_snapshot(spatial, &after)) return false;
  auto const remaining = charge - std::min(charge, released);
  try {
    reservation.reconcile_spatial(
        spatial_reconciliation_input{before, after, remaining, remaining, remaining});
  } catch (...) {
    return false;
  }
  return released == charge;
}

}

struct NativeResultQuarantineClosure final {
  std::unique_ptr<ProgramTableBinding> binding;
  std::unique_ptr<result_reservation> reservation;
  NativeProjectionSelection selection{};
  std::unique_ptr<ResultColumns> columns;
  std::unique_ptr<NativeProjectionAuxiliary> projection_auxiliary;
  NativeResultOps ops{};
  void* native_context{};
  CUevent event{};
  bool event_live{};
};

struct NativeProjectionAuxiliary::Impl final {
  struct GeometryInput final {
    std::optional<rmm::device_buffer> validity;
    std::unique_ptr<GeometryRowStateLease> lease;
  };
  struct DeferredOwner final {
    DeferredOwner() = default;
    DeferredOwner(DeferredOwner const&) = delete;
    DeferredOwner& operator=(DeferredOwner const&) = delete;
    ~DeferredOwner() noexcept
    {
      if (value != nullptr && destroy != nullptr) destroy(value);
    }

    void* value{};
    void (*destroy)(void*) noexcept{};
  };
  // Declaration order is intentional: after successful lease retirement,
  // ordinary destruction releases CUDA allocations before their reservation
  // and query resource. On release failure the complete Impl is quarantined.
  std::unique_ptr<ProgramTableBinding> binding;
  std::shared_ptr<QueryResourceOwner> query;
  std::unique_ptr<result_reservation> result;
  // Declared before CUDA columns so reverse destruction retires every column
  // before destroying the stage resource owner that allocated it.
  DeferredOwner deferred_work;
  std::unique_ptr<ResultColumns> columns;
  std::vector<GeometryInput> geometry_inputs;
  GeometryLeaseFailureCallback quarantine{};
  void* quarantine_state{};
  // The adopted export bytes charged to the query, or after publication to
  // the result, until a NativeResultState takes them over.
  std::uint64_t spatial_charge{};
  bool work_may_be_enqueued{};
  bool work_retired{};

  // Retires spatial_charge on whichever reservation holds it; false leaves
  // that reservation unreleasable.
  [[nodiscard]] bool retire_spatial_charge() noexcept {
    if (spatial_charge == 0) return true;
    bool retired = false;
    if (columns != nullptr && result != nullptr) {
      retired = retire_adopted_spatial(*columns, *result, spatial_charge);
    } else if (columns != nullptr && query != nullptr && query->query.active()) {
      retired = retire_adopted_spatial(*columns, query->query, spatial_charge);
    }
    if (retired) spatial_charge = 0;
    return retired;
  }

  [[nodiscard]] cugeo_geometry_cudf_status release_leases() noexcept {
    for (auto& input : geometry_inputs) {
      if (input.lease == nullptr) continue;
      auto const status = input.lease->release();
      if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) return status;
    }
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  }
};

namespace {

std::atomic<std::uint64_t> quarantined{};
std::atomic<std::uint64_t> synchronization_errors{};
std::atomic<std::uint64_t> event_errors{};
std::atomic<std::uint64_t> context_errors{};
std::atomic<std::uint64_t> geometry_lease_errors{};
std::atomic<std::uint64_t> spatial_retirement_errors{};
std::atomic<std::uint64_t> publication_allocation_failures{};

void increment(std::atomic<std::uint64_t>& counter) noexcept
{
  auto value = counter.load(std::memory_order_relaxed);
  while (value != std::numeric_limits<std::uint64_t>::max() &&
         !counter.compare_exchange_weak(value, value + 1,
                                        std::memory_order_relaxed)) {}
}

[[noreturn]] void inconsistent(char const* subject)
{
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
}

std::uint64_t type_width(ProgramExecutionField const& field)
{
  auto const width = fixed_value_bytes(field.logical_type, field.decimal_precision);
  if (width == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, "unsupported native result type");
  }
  return width;
}

::cudf::type_id cudf_type(std::uint32_t type)
{
  switch (type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return ::cudf::type_id::BOOL8;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32: return ::cudf::type_id::INT32;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64: return ::cudf::type_id::INT64;
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return ::cudf::type_id::FLOAT64;
    // The v3 result ABI intentionally exposes time values as exact i64 epoch
    // or duration counts, with their units retained in the logical metadata.
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION: return ::cudf::type_id::INT64;
    // A date is exposed as its exact i32 day count.
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return ::cudf::type_id::INT32;
    case CUGEO_GEOMETRY_CUDF_TYPE_TEXT:
    case CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC:
    case CUGEO_GEOMETRY_CUDF_TYPE_BINARY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY:
    case CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY: return ::cudf::type_id::STRING;
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                               "unsupported native result type");
  }
}

bool cudf_type_matches(ProgramExecutionField const& field,
                       ::cudf::data_type actual)
{
  if (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL) {
    auto const width = decimal_value_bytes(field.decimal_precision);
    return width != 0 && field.decimal_scale >= 0 &&
           field.decimal_scale <= field.decimal_precision &&
           actual.id() == (width == 16 ? ::cudf::type_id::DECIMAL128 : ::cudf::type_id::DECIMAL64) &&
           actual.scale() == -field.decimal_scale;
  }
  if (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP) {
    auto const exact = field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
        ? ::cudf::type_id::TIMESTAMP_MILLISECONDS
        : ::cudf::type_id::TIMESTAMP_MICROSECONDS;
    return actual.id() == ::cudf::type_id::INT64 || actual.id() == exact;
  }
  if (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DURATION) {
    auto const exact = field.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND
        ? ::cudf::type_id::DURATION_MILLISECONDS
        : ::cudf::type_id::DURATION_MICROSECONDS;
    return actual.id() == ::cudf::type_id::INT64 || actual.id() == exact;
  }
  if (field.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DATE) {
    return actual.id() == ::cudf::type_id::INT32 ||
           actual.id() == ::cudf::type_id::TIMESTAMP_DAYS;
  }
  return actual.id() == cudf_type(field.logical_type);
}

std::uint64_t checked_bytes(std::uint64_t rows, std::uint64_t width)
{
  if (rows != 0 && width > std::numeric_limits<std::uint64_t>::max() / rows) {
    inconsistent("native result values extent");
  }
  return rows * width;
}

// The publication of an adopted CugeoGeometryCuda WKB export: a Geometry column
// whose validity, offsets and payload are extents of the export's one
// allocation, so the result's retained bytes count that allocation once,
// padding included.
ResultColumnPublication adopted_publication(ResultColumn const& entry,
                                            ResultOutputMapping const& mapping,
                                            ProgramExecutionField const& expected,
                                            ResultPlan const& plan, cugeo_geometry_cudf_bytes name)
{
  auto const rows = plan.row_count();
  if (entry.adopted == nullptr || !spatial_logical_type(mapping.logical_type) ||
      !result_layout_admitted(mapping.logical_type, mapping.layout)) {
    inconsistent("adopted result geometry contract");
  }
  auto const view = entry.view();
  if (!cudf_type_matches(expected, view.type()) || view.offset() != 0 ||
      view.size() < 0 || static_cast<std::uint64_t>(view.size()) != rows ||
      view.null_count() < 0 || static_cast<std::uint64_t>(view.null_count()) > rows ||
      (mapping.nullable == 0 && view.null_count() != 0) ||
      (view.null_count() != 0) != (view.null_mask() != nullptr) ||
      view.num_children() != 1 ||
      view.child(0).type().id() != ::cudf::type_id::INT64 ||
      view.child(0).size() != view.size() + 1 || view.child(0).head() == nullptr) {
    inconsistent("adopted result geometry storage");
  }
  auto const& info = entry.adopted->info();
  auto const base = reinterpret_cast<std::uintptr_t>(info.allocation_base);
  if (base == 0 || info.allocation_bytes == 0) inconsistent("adopted result geometry allocation");
  auto const extent = [&](void const* pointer, std::uint64_t bytes) {
    return pointer == nullptr || bytes == 0
             ? ResultAllocationView{}
             : ResultAllocationView{CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA, base, info.allocation_bytes, base};
  };
  auto const* mask = view.null_mask();
  auto const validity_bytes = mask == nullptr ? std::uint64_t{} : rows / 8 + (rows % 8 == 0 ? 0 : 1);
  auto const offsets_bytes = checked_bytes(rows + 1, sizeof(std::int64_t));
  auto const chars_bytes = entry.adopted->info().payload_bytes;
  auto const* chars = view.head();
  if ((chars_bytes == 0) != (chars == nullptr)) inconsistent("adopted result geometry payload");
  return {mapping.read_index, mapping.input_index, mapping.source_field_offset,
          mapping.table_field_ordinal, mapping.source_field_id, mapping.result_field_id,
          mapping.logical_type, mapping.nullable, mapping.layout, name, rows, 0, 0, 0, {},
          mask == nullptr ? CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID : CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
          reinterpret_cast<std::uintptr_t>(mask), validity_bytes, 0, extent(mask, validity_bytes),
          reinterpret_cast<std::uintptr_t>(view.child(0).head()), offsets_bytes,
          extent(view.child(0).head(), offsets_bytes), reinterpret_cast<std::uintptr_t>(chars),
          chars_bytes, extent(chars, chars_bytes)};
}

// The publication of a GEOMETRY_GEOARROW column: its validity and storage are
// extents of its one allocation (values names the whole allocation), so the
// result's retained bytes count that allocation once.
ResultColumnPublication geoarrow_publication(GeoArrowColumn const& column,
                                             ResultOutputMapping const& mapping,
                                             ResultPlan const& plan, cugeo_geometry_cudf_bytes name)
{
  auto const rows = plan.row_count();
  if (!spatial_logical_type(mapping.logical_type) ||
      mapping.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW || column.buffers.rows != rows ||
      column.buffers.null_count > rows ||
      (mapping.nullable == 0 && column.buffers.null_count != 0) ||
      (column.buffers.null_count != 0) != (column.buffers.validity != nullptr) ||
      (column.allocation_bytes == 0) != (column.allocation_base == 0)) {
    inconsistent("GeoArrow result column contract");
  }
  ResultAllocationView const allocation =
    column.allocation_bytes == 0
      ? ResultAllocationView{}
      : ResultAllocationView{CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA, column.allocation_base,
                             column.allocation_bytes, column.allocation_base};
  auto const* mask = column.buffers.validity;
  auto const validity_bytes = mask == nullptr ? std::uint64_t{} : rows / 8 + (rows % 8 == 0 ? 0 : 1);
  ResultColumnPublication publication{
    mapping.read_index, mapping.input_index, mapping.source_field_offset,
    mapping.table_field_ordinal, mapping.source_field_id, mapping.result_field_id,
    mapping.logical_type, mapping.nullable, mapping.layout, name, rows,
    column.allocation_base, column.allocation_bytes, 0, allocation,
    mask == nullptr ? CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID : CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
    reinterpret_cast<std::uintptr_t>(mask), validity_bytes, 0,
    mask == nullptr ? ResultAllocationView{} : allocation};
  publication.geometry_type = column.buffers.geometry_type;
  return publication;
}

void real_destroy_selection(NativeProjectionSelection* selection) noexcept
{
  if (selection == nullptr) return;
  delete static_cast<::cudf::table_view const*>(selection->owner);
  *selection = {};
}

NativeContextState* native(void* opaque) noexcept
{
  return static_cast<NativeContextState*>(opaque);
}

cugeo_geometry_cudf_status real_enter(void* opaque) noexcept
{
  if (opaque == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  if (native(opaque)->pending_work_quarantined()) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return cuda_status_class(
      native(opaque)->operations().push_current(native(opaque)->cuda_context()));
}

cugeo_geometry_cudf_status real_leave(void* opaque) noexcept
{
  if (opaque == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  CUcontext popped{};
  if (auto const left = native(opaque)->operations().pop_current(&popped);
      left != CUDA_SUCCESS) {
    return cuda_status_class(left);
  }
  return popped == native(opaque)->cuda_context() ? CUGEO_GEOMETRY_CUDF_SUCCESS
                                                   : CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
}

cugeo_geometry_cudf_status real_create_event(void* opaque, CUevent* event) noexcept
{
  if (opaque == nullptr || event == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cuda_status_class(
      native(opaque)->operations().event_create(event, CU_EVENT_DISABLE_TIMING));
}

cugeo_geometry_cudf_status real_record_event(void* opaque, CUevent event,
                               ::cuda::stream_ref stream) noexcept
{
  if (opaque == nullptr || event == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto const expected = native(opaque)->execution_stream();
  if (stream.get() != reinterpret_cast<cudaStream_t>(expected)) {
    return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  }
  return cuda_status_class(native(opaque)->operations().event_record(event, expected));
}

cugeo_geometry_cudf_status real_synchronize(void* opaque, ::cuda::stream_ref stream) noexcept
{
  if (opaque == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  auto const expected = native(opaque)->execution_stream();
  if (stream.get() != reinterpret_cast<cudaStream_t>(expected)) {
    return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  }
  return cuda_status_class(native(opaque)->operations().stream_synchronize(expected));
}

cugeo_geometry_cudf_status real_destroy_event(void* opaque, CUevent event) noexcept
{
  if (opaque == nullptr || event == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  return cuda_status_class(native(opaque)->operations().event_destroy(event));
}

void real_quarantine(void* opaque) noexcept
{
  if (opaque != nullptr) native(opaque)->quarantine_pending_work();
}

constexpr NativeResultOps kRealOps{real_destroy_selection,
                                   real_enter,
                                   real_leave,
                                   real_create_event,
                                   real_record_event,
                                   real_synchronize,
                                   real_destroy_event,
                                   real_quarantine};

void require_status(cugeo_geometry_cudf_status status, char const* subject)
{
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, subject);
}

}

std::uint64_t native_raw_column_storage_live_for_test() noexcept {
  return raw_column_storage_live.load(std::memory_order_relaxed);
}

NativeProjectionAuxiliary::NativeProjectionAuxiliary()
    : impl_(std::make_unique<Impl>()) {}

cugeo_geometry_cudf_status NativeProjectionAuxiliary::release_geometry_leases() noexcept {
  return impl_ == nullptr ? CUGEO_GEOMETRY_CUDF_SUCCESS : impl_->release_leases();
}

void NativeProjectionAuxiliary::configure_work_quarantine(
    GeometryLeaseFailureCallback quarantine, void* quarantine_state) {
  if (impl_ == nullptr || quarantine == nullptr ||
      impl_->quarantine != nullptr || impl_->work_may_be_enqueued ||
      impl_->work_retired) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "projection work quarantine configuration");
  }
  impl_->quarantine = quarantine;
  impl_->quarantine_state = quarantine_state;
}

NativeProjectionAuxiliary::~NativeProjectionAuxiliary() noexcept {
  if (impl_ != nullptr && impl_->work_may_be_enqueued &&
      !impl_->work_retired) {
    if (impl_->quarantine != nullptr) {
      impl_->quarantine(impl_->quarantine_state);
    }
    // Without a completion proof, every buffer, reservation, binding and lease
    // in the closure must remain live as one unit.
    (void)impl_.release();
    return;
  }
  if (impl_ != nullptr && impl_->release_leases() != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    // A release failure means provider readiness/consumer completion cannot be
    // proved. Keep both the retry token and every mask it protects live.
    (void)impl_.release();
    return;
  }
  if (impl_ != nullptr && !impl_->retire_spatial_charge()) {
    // The reservation holding the charge cannot be released; keep the
    // closure, as a failed retirement of a published result does.
    increment(spatial_retirement_errors);
    if (impl_->quarantine != nullptr) impl_->quarantine(impl_->quarantine_state);
    (void)impl_.release();
  }
}

void NativeProjectionAuxiliary::mark_work_retired() noexcept {
  if (impl_ != nullptr) impl_->work_retired = true;
}

void NativeProjectionAuxiliary::mark_work_may_be_enqueued() noexcept {
  if (impl_ == nullptr) return;
  // Re-arms a closure whose earlier work was retired: new work is uncertain
  // again until it is retired in turn.
  impl_->work_may_be_enqueued = true;
  impl_->work_retired = false;
}

RetireWorkOnUnwind::RetireWorkOnUnwind(
    std::unique_ptr<NativeProjectionAuxiliary> const& ownership,
    ::cuda::stream_ref stream) noexcept
    : ownership_(ownership), stream_(stream),
      exceptions_(std::uncaught_exceptions()) {}

RetireWorkOnUnwind::~RetireWorkOnUnwind() noexcept {
  if (std::uncaught_exceptions() > exceptions_ && ownership_ != nullptr &&
      cudaStreamSynchronize(stream_.get()) == cudaSuccess) {
    ownership_->mark_work_retired();
  }
}

void NativeProjectionAuxiliary::adopt_query(query_reservation query, cugeo_geometry_cudf_context* context) {
  if (impl_ == nullptr || impl_->query != nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "projection query ownership");
  }
  runtime_context_retain(context);
  std::shared_ptr<void> parent{context, [](void* value) noexcept {
    runtime_context_release(static_cast<cugeo_geometry_cudf_context*>(value));
  }};
  impl_->query = std::make_shared<QueryResourceOwner>(std::move(parent), std::move(query));
}

query_reservation& NativeProjectionAuxiliary::query() {
  if (impl_ == nullptr || impl_->query == nullptr ||
      !impl_->query->query.active()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "projection query ownership");
  }
  return impl_->query->query;
}

std::shared_ptr<void> NativeProjectionAuxiliary::query_owner() const noexcept {
  return impl_ == nullptr ? nullptr : impl_->query;
}

void NativeProjectionAuxiliary::adopt_binding(
    std::unique_ptr<ProgramTableBinding> binding) {
  if (impl_ == nullptr || impl_->binding != nullptr || binding == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "projection binding ownership");
  }
  impl_->binding = std::move(binding);
}

ProgramTableBinding& NativeProjectionAuxiliary::binding() {
  if (impl_ == nullptr || impl_->binding == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "projection binding ownership");
  }
  return *impl_->binding;
}

void NativeProjectionAuxiliary::publish_result(
    std::uint64_t export_device_ceiling_bytes) {
  if (impl_ == nullptr || impl_->result != nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "projection result ownership");
  }
  // Reserve the host owner before promotion. If allocation were attempted
  // after publish_result moved the query resource, bad_alloc could destroy the
  // promoted resource while columns still refer to it.
  for (auto pending = publication_allocation_failures.load(std::memory_order_relaxed);
       pending != 0;) {
    if (publication_allocation_failures.compare_exchange_weak(pending, pending - 1,
                                                              std::memory_order_relaxed)) {
      throw std::bad_alloc{};
    }
  }
  auto* storage = ::operator new(sizeof(result_reservation));
  try {
    auto* result = ::new (storage) result_reservation(
        query().publish_result(export_device_ceiling_bytes));
    impl_->result.reset(result);
  } catch (...) {
    ::operator delete(storage);
    throw;
  }
}

void NativeProjectionAuxiliary::adopt_result(
    std::unique_ptr<result_reservation> result) {
  if (impl_ == nullptr || impl_->result != nullptr || result == nullptr ||
      !result->active()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "projection result ownership");
  }
  impl_->result = std::move(result);
}

void NativeProjectionAuxiliary::adopt_deferred_work(
    void* value, void (*destroy)(void*) noexcept) noexcept {
  if (impl_ == nullptr || value == nullptr || destroy == nullptr ||
      impl_->deferred_work.value != nullptr) {
    std::terminate();
  }
  impl_->deferred_work.value = value;
  impl_->deferred_work.destroy = destroy;
}

void NativeProjectionAuxiliary::adopt_columns(
    std::unique_ptr<ResultColumns> columns) noexcept {
  if (impl_ != nullptr) impl_->columns = std::move(columns);
}

ResultColumns* NativeProjectionAuxiliary::columns() noexcept {
  return impl_ == nullptr ? nullptr : impl_->columns.get();
}

void NativeProjectionAuxiliary::charge_adopted_spatial(
    spatial_memory_info_snapshot const& before, spatial_memory_info_snapshot const& after,
    std::uint64_t growth) {
  if (impl_ == nullptr || impl_->spatial_charge != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "projection spatial charge");
  }
  auto const adopted = impl_->columns == nullptr ? std::uint64_t{} : impl_->columns->adopted_bytes();
  // This query allocated the exports, so its peak is at least their size even
  // when a release on another thread lowered the context's bytes meanwhile.
  auto const peak = std::max(growth, adopted);
  query().reconcile_spatial(spatial_reconciliation_input{before, after, adopted, peak, peak});
  impl_->spatial_charge = adopted;
}

std::unique_ptr<NativeProjectionAuxiliary>
make_native_projection_auxiliary() {
  return std::unique_ptr<NativeProjectionAuxiliary>(
      new NativeProjectionAuxiliary());
}

std::unique_ptr<NativeProjectionAuxiliary>
make_native_projection_auxiliary_for_test(
    std::unique_ptr<GeometryRowStateLease> lease) {
  if (lease == nullptr || !lease->live()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "projection auxiliary test lease");
  }
  auto result = make_native_projection_auxiliary();
  result->impl_->geometry_inputs.push_back(
      {std::nullopt, std::move(lease)});
  return result;
}

void NativeResultState::publish_public_view()
{
  public_columns_.reserve(records_->columns().size());
  geoarrow_buffers_.reserve(records_->columns().size());
  for (std::size_t ordinal = 0; ordinal < records_->columns().size(); ++ordinal) {
    auto const& column = records_->columns()[ordinal];
    auto const* geoarrow = columns_ == nullptr || ordinal >= columns_->columns.size()
                             ? nullptr
                             : columns_->columns[ordinal].geoarrow.get();
    if ((column.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW) != (geoarrow != nullptr) ||
        (geoarrow != nullptr && geoarrow->buffers.geometry_type != column.geometry_type)) {
      inconsistent("published GeoArrow column");
    }
    geoarrow_buffers_.push_back(geoarrow == nullptr ? GeoArrowBuffers{} : geoarrow->buffers);
    cugeo_geometry_cudf_column_view view = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_column_view);
    view.field_id = column.field_id;
    view.logical_type = column.logical_type;
    view.decimal_precision = column.decimal_precision;
    view.decimal_scale = column.decimal_scale;
    view.time_unit = column.time_unit;
    view.timestamp_adjusted_to_utc = column.timestamp_adjusted_to_utc;
    view.type_digest = column.type_digest;
    view.nullable = column.nullable;
    view.layout = column.layout;
    view.geometry_type = column.geometry_type;
    auto const name = records_->text(column.name);
    view.field_name = {name.data(), name.size()};
    view.row_count = column.row_count;
    if (geoarrow == nullptr) {
      view.values = reinterpret_cast<void const*>(column.values);
      view.values_bytes = column.values_bytes;
    }
    view.text_offsets = reinterpret_cast<std::int64_t const*>(
        column.text_offsets);
    view.text_offsets_bytes = column.text_offsets_bytes;
    view.text_chars = reinterpret_cast<std::uint8_t const*>(column.text_chars);
    view.text_chars_bytes = column.text_chars_bytes;
    view.validity = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_validity_desc);
    view.validity.encoding = column.validity_encoding;
    view.validity.data = reinterpret_cast<void const*>(column.validity);
    view.validity.byte_length = column.validity_bytes;
    view.column_version = column.column_version;
    view.column_owner = column.column_owner;
    public_columns_.push_back(view);
  }
  auto const info = records_->info();
  public_view_.shape = info.shape;
  public_view_.row_count = info.row_count;
  public_view_.column_count = public_columns_.size();
  public_view_.columns = public_columns_.empty() ? nullptr : public_columns_.data();
  public_view_.contract = info.contract;
}

void NativeResultState::record_completion()
{
  require_status(ops_.enter_context(native_context_),
                 "enter result CUDA context");
  try {
    require_status(ops_.create_event(native_context_, &completion_event_),
                   "create result completion event");
    event_live_ = true;
    require_status(ops_.record_event(native_context_, completion_event_, stream_),
                   "record result completion event");
  } catch (...) {
    auto const leave_status = ops_.leave_context(native_context_);
    if (leave_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      increment(context_errors);
      quarantine_pending();
    }
    throw;
  }
  auto const leave_status = ops_.leave_context(native_context_);
  if (leave_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    increment(context_errors);
    quarantine_pending();
    throw StatusError(leave_status, "leave result CUDA context");
  }
}

NativeResultRetirementTelemetry native_result_retirement_telemetry() noexcept
{
  return {quarantined.load(std::memory_order_relaxed),
          synchronization_errors.load(std::memory_order_relaxed),
          event_errors.load(std::memory_order_relaxed),
          context_errors.load(std::memory_order_relaxed),
          geometry_lease_errors.load(std::memory_order_relaxed),
          spatial_retirement_errors.load(std::memory_order_relaxed)};
}

void fail_result_publication_allocations_for_test(std::uint64_t count) noexcept
{
  publication_allocation_failures.store(count, std::memory_order_relaxed);
}

void reset_native_result_retirement_telemetry() noexcept
{
  quarantined.store(0, std::memory_order_relaxed);
  synchronization_errors.store(0, std::memory_order_relaxed);
  event_errors.store(0, std::memory_order_relaxed);
  context_errors.store(0, std::memory_order_relaxed);
  geometry_lease_errors.store(0, std::memory_order_relaxed);
  spatial_retirement_errors.store(0, std::memory_order_relaxed);
}

NativeResultState::NativeResultState(cugeo_geometry_cudf_context* context,
                                     void* native_context,
                                     ::cuda::stream_ref stream,
                                     NativeResultOps const& ops) noexcept
    : context_(context), native_context_(native_context), stream_(stream),
      ops_(ops), public_columns_(context == nullptr ?
                                  std::pmr::get_default_resource() :
                                  context->memory_resource()),
      geoarrow_buffers_(public_columns_.get_allocator()) {}

std::unique_ptr<export_reservation> NativeResultState::admit_export(
    std::uint64_t device_bytes) const
{
  if (reservation_ == nullptr || !reservation_->active() ||
      native_context_ == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "inactive result export state");
  }
  auto& native = *static_cast<NativeContextState*>(native_context_);
  try {
    return std::make_unique<export_reservation>(reservation_->admit_export(
      export_request{device_bytes}, native.export_upstream_resource()));
  } catch (memory_error const& error) {
    auto const status = error.code() == memory_error_code::resource_initialization_failed
                          ? CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED :
                        (error.code() == memory_error_code::capacity_exceeded ||
                         error.code() == memory_error_code::arithmetic_overflow)
                          ? CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED : CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
    throw StatusError(status, "admit result export memory");
  }
}

result_telemetry NativeResultState::memory_telemetry() const
{
  if (reservation_ == nullptr || !reservation_->active()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "native result memory telemetry");
  }
  return reservation_->telemetry();
}

void NativeResultState::quarantine_pending() noexcept
{
  if (ops_.quarantine != nullptr) ops_.quarantine(native_context_);
  if (quarantine_closure_ != nullptr) {
    quarantine_closure_->binding = std::move(binding_);
    quarantine_closure_->reservation = std::move(reservation_);
    quarantine_closure_->selection = selection_;
    quarantine_closure_->columns = std::move(columns_);
    quarantine_closure_->projection_auxiliary =
        std::move(projection_auxiliary_);
    quarantine_closure_->ops = ops_;
    quarantine_closure_->native_context = native_context_;
    quarantine_closure_->event = completion_event_;
    quarantine_closure_->event_live = event_live_;
    // This intentionally unreachable preallocated node owns the binding and
    // thus the context transitively, plus every CUDA-adjacent owner. Allocating
    // while unwinding would make rollback itself fallible.
    (void)quarantine_closure_.release();
  } else {
    (void)binding_.release();
    (void)reservation_.release();
    (void)columns_.release();
    (void)projection_auxiliary_.release();
  }
  selection_ = {};
  completion_event_ = {};
  event_live_ = false;
  abandoned_ = true;
  increment(quarantined);
}

NativeResultState::~NativeResultState() noexcept
{
  if (abandoned_) return;
  if (ops_.enter_context == nullptr ||
      ops_.enter_context(native_context_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    increment(context_errors);
    quarantine_pending();
    return;
  }
  if (ops_.synchronize == nullptr ||
      ops_.synchronize(native_context_, stream_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    increment(synchronization_errors);
    quarantine_pending();
    if (ops_.leave_context != nullptr) (void)ops_.leave_context(native_context_);
    return;
  }
  if (event_live_) {
    if (ops_.destroy_event == nullptr ||
        ops_.destroy_event(native_context_, completion_event_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      increment(event_errors);
      quarantine_pending();
      if (ops_.leave_context == nullptr ||
          ops_.leave_context(native_context_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        increment(context_errors);
      }
      return;
    }
    completion_event_ = {};
    event_live_ = false;
  }
  if (projection_auxiliary_ != nullptr &&
      projection_auxiliary_->release_geometry_leases() != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    increment(geometry_lease_errors);
    quarantine_pending();
    if (ops_.leave_context == nullptr ||
        ops_.leave_context(native_context_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      increment(context_errors);
    }
    return;
  }
  if (projection_auxiliary_ != nullptr) {
    projection_auxiliary_->mark_work_retired();
  }
  if (ops_.destroy_selection != nullptr) ops_.destroy_selection(&selection_);
  // binding_ holds the program and so the native context that owns the
  // CugeoGeometryCuda context retire_adopted_spatial reads after the exports are
  // released; it is released only below.
  if (spatial_charge_ != 0 &&
      (columns_ == nullptr || reservation_ == nullptr ||
       !retire_adopted_spatial(*columns_, *reservation_, spatial_charge_))) {
    increment(spatial_retirement_errors);
    quarantine_pending();
    if (ops_.leave_context == nullptr ||
        ops_.leave_context(native_context_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      increment(context_errors);
    }
    return;
  }
  spatial_charge_ = 0;
  records_.reset();
  columns_.reset();
  projection_auxiliary_.reset();
  if (ops_.leave_context == nullptr ||
      ops_.leave_context(native_context_) != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    increment(context_errors);
    quarantine_pending();
    return;
  }
  binding_.reset();
  reservation_.reset();
}

std::unique_ptr<NativeResultState>
build_native_transformed_table_result_owned(
  cugeo_geometry_cudf_context* context, ProgramExecutionSchema const& schema,
  NativeResultRequest const& request, ::cuda::stream_ref execution_stream,
  std::pmr::memory_resource* resource, NativeResultOps const& ops,
  ResultIdentityOps const& identities,
  std::unique_ptr<NativeProjectionAuxiliary> ownership)
{
  if (context == nullptr || ownership == nullptr || ownership->impl_ == nullptr ||
      ownership->impl_->binding == nullptr || ownership->impl_->columns == nullptr ||
      ownership->impl_->result == nullptr ||
      !ownership->impl_->result->active() || resource == nullptr ||
      ops.destroy_selection == nullptr || ops.enter_context == nullptr ||
      ops.leave_context == nullptr || ops.create_event == nullptr ||
      ops.record_event == nullptr || ops.synchronize == nullptr ||
      ops.destroy_event == nullptr || ops.quarantine == nullptr ||
      ownership->impl_->binding->program() == nullptr ||
      ownership->impl_->binding->program()->context() != context ||
      ownership->impl_->binding->program()->execution_schema() != &schema) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "native transformed result construction");
  }
  auto& table = *ownership->impl_->columns;
  if (table.rows < 0 || table.columns.size() != schema.result_fields().size()) {
    inconsistent("native transformed result extent");
  }
  auto plan = build_transformed_result_plan(
      schema, static_cast<std::uint64_t>(table.rows),
      request.row_domain_version, request.row_domain_owner, resource);
  auto const result_resource = ownership->impl_->result->resource();

  std::pmr::vector<ResultColumnPublication> columns(resource);
  columns.reserve(schema.result_fields().size());
  for (std::size_t ordinal = 0; ordinal < table.columns.size(); ++ordinal) {
    auto& entry = table.columns[ordinal];
    // A GEOMETRY_GEOARROW_OR_WKB field publishes the layout its rows chose.
    auto mapping = plan->outputs()[ordinal];
    if (mapping.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB) {
      mapping.layout = entry.geoarrow != nullptr ? CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW
                                                 : CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB;
    }
    auto const& expected = schema.result_fields()[mapping.result_field_ordinal];
    auto const name = schema.text(expected.name);
    if (entry.geoarrow != nullptr) {
      columns.push_back(geoarrow_publication(*entry.geoarrow, mapping, *plan,
                                             {name.data(), name.size()}));
      continue;
    }
    if (entry.owned == nullptr) {
      columns.push_back(adopted_publication(entry, mapping, expected, *plan,
                                            {name.data(), name.size()}));
      continue;
    }
    auto& column = entry.owned;
    auto const text = result_offsets_type(mapping.logical_type, mapping.layout);
    if (column == nullptr || !cudf_type_matches(expected, column->type()) ||
        column->size() < 0 ||
        static_cast<std::uint64_t>(column->size()) != plan->row_count() ||
        column->null_count() < 0 ||
        static_cast<std::uint64_t>(column->null_count()) > plan->row_count() ||
        (mapping.nullable == 0 && column->null_count() != 0) ||
        (text ? column->num_children() != 1 : column->num_children() != 0)) {
      inconsistent("native transformed result column contract");
    }
    auto const type = column->type();
    auto const size = column->size();
    auto const null_count = column->null_count();
    auto const chars_size = text
      ? ::cudf::strings_column_view{column->view()}.chars_size(execution_stream)
      : std::int64_t{};
    if (chars_size < 0) inconsistent("native transformed text chars");
    auto contents = column->release();
    rmm::device_buffer data = contents.data == nullptr
      ? rmm::device_buffer{0, execution_stream, result_resource}
      : std::move(*contents.data);
    // libcudf may attach an all-valid mask to a column the program declares
    // non-nullable; the published contract is then ALL_VALID with no mask.
    rmm::device_buffer null_mask = contents.null_mask == nullptr || mapping.nullable == 0
      ? rmm::device_buffer{0, execution_stream, result_resource}
      : std::move(*contents.null_mask);
    auto const values = text ? std::uintptr_t{} :
      reinterpret_cast<std::uintptr_t>(data.data());
    auto const values_bytes = text ? std::uint64_t{} :
      checked_bytes(plan->row_count(), type_width(expected));
    auto const mask = reinterpret_cast<std::uintptr_t>(null_mask.data());
    auto const validity_bytes = mask == 0 ? 0 :
      plan->row_count() / 8 + (plan->row_count() % 8 == 0 ? 0 : 1);
    if ((!text && (values_bytes == 0) != (values == 0)) ||
        (values != 0 && data.capacity() < values_bytes) ||
        (mask == 0 && null_count != 0) ||
        (mask != 0 && null_mask.capacity() < validity_bytes)) {
      inconsistent("native transformed result allocation");
    }
    std::uintptr_t text_offsets{};
    std::uint64_t text_offsets_bytes{};
    std::uint64_t text_offsets_capacity{};
    std::uintptr_t text_chars{};
    std::uint64_t text_chars_bytes{};
    if (text) {
      auto& offsets_column = contents.children[0];
      if (offsets_column == nullptr ||
          offsets_column->type().id() != ::cudf::type_id::INT64 ||
          offsets_column->size() != size + 1 || offsets_column->nullable() ||
          offsets_column->num_children() != 0) {
        inconsistent("native transformed text offsets");
      }
      auto offsets_contents = offsets_column->release();
      if (offsets_contents.data == nullptr || !offsets_contents.children.empty()) {
        inconsistent("native transformed text offset storage");
      }
      auto offsets_data = std::move(*offsets_contents.data);
      text_offsets = reinterpret_cast<std::uintptr_t>(offsets_data.data());
      text_offsets_bytes = checked_bytes(plan->row_count() + 1,
                                         sizeof(std::int64_t));
      text_offsets_capacity = offsets_data.capacity();
      text_chars = reinterpret_cast<std::uintptr_t>(data.data());
      text_chars_bytes = static_cast<std::uint64_t>(chars_size);
      if (text_offsets == 0 || text_offsets_capacity < text_offsets_bytes ||
          (text_chars_bytes != 0 && text_chars == 0) ||
          data.capacity() < text_chars_bytes) {
        inconsistent("native transformed text allocation");
      }
      contents.children[0] = std::make_unique<::cudf::column>(
          ::cudf::data_type{::cudf::type_id::INT64}, size + 1,
          std::move(offsets_data),
          rmm::device_buffer{0, execution_stream, result_resource}, 0);
    } else if (!contents.children.empty()) {
      inconsistent("native transformed fixed-width children");
    }
    columns.push_back(
      {mapping.read_index, mapping.input_index, mapping.source_field_offset,
       mapping.table_field_ordinal, mapping.source_field_id,
       mapping.result_field_id, mapping.logical_type, mapping.nullable,
       mapping.layout, {name.data(), name.size()}, plan->row_count(), values,
       values_bytes, 0,
       values == 0 ? ResultAllocationView{}
                   : ResultAllocationView{CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA, values,
                                          data.capacity(), values},
       mask == 0 ? CUGEO_GEOMETRY_CUDF_VALIDITY_ALL_VALID : CUGEO_GEOMETRY_CUDF_VALIDITY_BITMASK_LSB0,
       mask, validity_bytes, 0,
       mask == 0 ? ResultAllocationView{}
                 : ResultAllocationView{CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA, mask,
                                        null_mask.capacity(), mask},
       text_offsets, text_offsets_bytes,
       text_offsets == 0 ? ResultAllocationView{}
                         : ResultAllocationView{CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
                                                text_offsets,
                                                text_offsets_capacity,
                                                text_offsets},
       text_chars, text_chars_bytes,
       text_chars == 0 ? ResultAllocationView{}
                       : ResultAllocationView{CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA,
                                              text_chars, data.capacity(),
                                              text_chars}});
    column = std::make_unique<::cudf::column>(
        type, size, std::move(data), std::move(null_mask), null_count,
        std::move(contents.children));
  }
  for (std::size_t ordinal = 0; ordinal < columns.size(); ++ordinal) {
    columns[ordinal].srid = table.columns[ordinal].srid;
  }

  auto state = std::unique_ptr<NativeResultState>(
    new NativeResultState(context, context->native_state(), execution_stream, ops));
  state->quarantine_closure_ = std::make_unique<NativeResultQuarantineClosure>();
  state->binding_ = std::move(ownership->impl_->binding);
  state->reservation_ = std::move(ownership->impl_->result);
  state->columns_ = std::move(ownership->impl_->columns);
  state->spatial_charge_ = std::exchange(ownership->impl_->spatial_charge, 0);
  state->projection_auxiliary_ = std::move(ownership);
  auto selected = std::make_unique<::cudf::table_view>(state->columns_->view());
  state->selection_.view = selected.get();
  state->selection_.owner = selected.release();

  ResultPublication publication{
      ResultStorageKind::owned_columns, plan->shape(), plan->row_count(),
      request.contract, request.result_version, request.result_owner,
      request.row_domain_version, request.row_domain_owner, columns};
  auto effective_identities = identities.next == nullptr
    ? default_result_identity_ops() : identities;
  state->records_ = build_result_records(schema, *plan, publication, resource,
                                          effective_identities);
  state->publish_public_view();
  state->record_completion();
  return state;
}

NativeResultOps const& real_native_result_ops() noexcept { return kRealOps; }

}
