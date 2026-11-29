// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_table_admission.hpp"

#include "api_boundary.hpp"
#include "cuda_status.hpp"
#include "handles.hpp"
#include "logical_type_contract.hpp"
#include "native_table_state.hpp"
#include "cugeo_geometry_cuda_table_adapter.hpp"
#include "table_records.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <tuple>
#include <utility>

namespace cugeo::geometry::cudf::detail {
namespace {

std::atomic<std::uint64_t> table_retirement_calls{};
std::atomic<std::uint64_t> table_retirement_errors{};
std::atomic<std::uint64_t> table_retirement_error_mask{};

void increment_saturating(std::atomic<std::uint64_t>& value) noexcept {
  auto current = value.load(std::memory_order_relaxed);
  while (current != std::numeric_limits<std::uint64_t>::max() &&
         !value.compare_exchange_weak(current, current + 1,
                                      std::memory_order_relaxed)) {
  }
}

void record_table_retirement(cugeo_geometry_cudf_status status, unsigned bit) noexcept {
  increment_saturating(table_retirement_calls);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    increment_saturating(table_retirement_errors);
    table_retirement_error_mask.fetch_or(std::uint64_t{1} << bit,
                                         std::memory_order_relaxed);
  }
}

cugeo_geometry_cudf_status map_pointer_cuda(CUresult status) noexcept {
  return cuda_status_class(status, CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH);
}

cugeo_geometry_cudf_status map_producer_cuda(CUresult status) noexcept {
  return cuda_status_class(status, CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH);
}

cugeo_geometry_cudf_status pointer_info(CUdeviceptr pointer,
                          NativePointerInfo* output) noexcept {
  if (output == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  std::size_t range_size{};
  std::array<CUpointer_attribute, 6> attributes{
      CU_POINTER_ATTRIBUTE_CONTEXT, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
      CU_POINTER_ATTRIBUTE_MEMORY_TYPE, CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
      CU_POINTER_ATTRIBUTE_RANGE_SIZE, CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE};
  std::array<void*, 6> values{&output->cuda_context, &output->device_ordinal,
                              &output->memory_type, &output->allocation_base,
                              &range_size, &output->memory_pool};
  auto const status =
      cuPointerGetAttributes(attributes.size(), attributes.data(), values.data(),
                             pointer);
  if (status != CUDA_SUCCESS) return map_pointer_cuda(status);
  if (range_size > std::numeric_limits<std::uint64_t>::max()) {
    return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
  }
  output->allocation_bytes = static_cast<std::uint64_t>(range_size);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status stream_context(CUstream stream, CUcontext* output) noexcept {
  return map_producer_cuda(cuStreamGetCtx(stream, output));
}

cugeo_geometry_cudf_status event_create(CUevent* output, unsigned int flags) noexcept {
  return map_producer_cuda(cuEventCreate(output, flags));
}

cugeo_geometry_cudf_status event_record(CUevent event, CUstream stream) noexcept {
  return map_producer_cuda(cuEventRecord(event, stream));
}

cugeo_geometry_cudf_status stream_wait_event(CUstream stream, CUevent event,
                               unsigned int flags) noexcept {
  return map_producer_cuda(cuStreamWaitEvent(stream, event, flags));
}

cugeo_geometry_cudf_status event_destroy(CUevent event) noexcept {
  return map_producer_cuda(cuEventDestroy(event));
}

TableNativeOps const kRealTableNativeOps{
    pointer_info,
    stream_context,
    event_create,
    event_record,
    stream_wait_event,
    event_destroy};

bool identity_equal(cugeo_geometry_cudf_identity const& left,
                    cugeo_geometry_cudf_identity const& right) noexcept {
  return left.hi == right.hi && left.lo == right.lo;
}

std::size_t value_alignment(ColumnPreflight const& column) {
  switch (column.logical_type) {
    case CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN: return 1;
    case CUGEO_GEOMETRY_CUDF_TYPE_INT32:
    case CUGEO_GEOMETRY_CUDF_TYPE_DATE: return alignof(std::int32_t);
    case CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL: return decimal_value_bytes(column.decimal_precision);
    case CUGEO_GEOMETRY_CUDF_TYPE_INT64:
    case CUGEO_GEOMETRY_CUDF_TYPE_DURATION:
    case CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP: return alignof(std::int64_t);
    case CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64: return alignof(double);
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "native column type");
  }
}

void require_status(cugeo_geometry_cudf_status status, char const* message) {
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) throw StatusError(status, message);
}

struct ProducerKey final {
  std::uint32_t kind{};
  std::uintptr_t handle{};
  cugeo_geometry_cudf_identity identity{};

  friend bool operator<(ProducerKey const& left,
                        ProducerKey const& right) noexcept {
    return std::tie(left.kind, left.handle, left.identity.hi, left.identity.lo) <
           std::tie(right.kind, right.handle, right.identity.hi,
                    right.identity.lo);
  }
};

struct AllocationKey final {
  std::uintptr_t context{};
  std::uintptr_t base{};

  friend bool operator<(AllocationKey const& left,
                        AllocationKey const& right) noexcept {
    return std::tie(left.context, left.base) <
           std::tie(right.context, right.base);
  }
};

std::vector<CudaClaimPreflight const*> cuda_claims(
    TablePreflight const& preflight) {
  std::vector<CudaClaimPreflight const*> result;
  result.reserve(preflight.columns.size() + preflight.geometries.size());
  for (auto const& column : preflight.columns) {
    if (column.has_cuda_claim) result.push_back(&column.cuda);
  }
  for (auto const& geometry : preflight.geometries) {
    result.push_back(&geometry.cuda);
  }
  return result;
}

std::vector<cugeo_geometry_cudf_external_owner*> external_owners(
    TablePreflight const& preflight) {
  std::vector<cugeo_geometry_cudf_external_owner*> result;
  result.reserve(preflight.columns.size() + preflight.geometries.size());
  auto append = [&](std::uintptr_t address, bool required) {
    if (address == 0) {
      if (!required) return;
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                        "native input storage owner");
    }
    auto* owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(address);
    if (!external_owner_usable(owner)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                        "native input storage owner process");
    }
    result.push_back(owner);
  };
  for (auto const& column : preflight.columns) {
    append(column.storage_owner_handle, column.has_cuda_claim);
  }
  for (auto const& geometry : preflight.geometries) {
    append(geometry.storage_owner_handle, true);
  }
  std::sort(result.begin(), result.end(), std::less<cugeo_geometry_cudf_external_owner*>{});
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

void validate_logical_context(cugeo_geometry_cudf_context_info const& info,
                              NativeContextState const& context,
                              std::span<CudaClaimPreflight const* const> claims) {
  if (info.device_ordinal != context.device_ordinal()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, "native context device");
  }
  if (info.cuda_context !=
          reinterpret_cast<std::uintptr_t>(context.cuda_context()) ||
      info.execution_stream !=
          reinterpret_cast<std::uintptr_t>(context.context_stream())) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "native context handles");
  }
  for (auto const* claim : claims) {
    if (claim->device_ordinal != info.device_ordinal) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, "CUDA claim device");
    }
    if (claim->cuda_context != info.cuda_context ||
        !identity_equal(claim->context_identity, info.context_identity)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "CUDA claim context identity");
    }
  }
}

// How a context recognises its own memory besides its CUDA context: the
// device's pool, which the driver reports with no CUDA context, and the live
// allocations its limit records (an application allocator's, whatever pool
// or context the driver reports for them).
struct ContextMemory final {
  CUmemoryPool pool{};
  DeviceMemoryLimit const* limit{};
};

// Memory of any other pool or context is foreign, unless it is the span of
// a source table this context registered (`alias`): registration admitted
// that table's borrowed producer memory on this device. A recorded
// allocation supplies the charged identity and extent. Authenticated aliases
// are already accounted and use the driver's range for every source span.
external_input_allocation inspect_pointer(
    std::uintptr_t address, std::uint64_t bytes, std::size_t alignment,
    std::uintptr_t owner, cugeo_geometry_cudf_context_info const& context, ContextMemory const& own,
    TableNativeOps const& ops, bool alias) {
  NativePointerInfo info{};
  require_status(ops.pointer_info(static_cast<CUdeviceptr>(address), &info),
                 "inspect CUDA pointer");
  auto const recorded = own.limit != nullptr ? own.limit->owned_allocation(address, bytes)
                                             : std::nullopt;
  auto const own_pool = info.cuda_context == nullptr && info.memory_pool != nullptr &&
                        info.memory_pool == own.pool;
  if (info.cuda_context != reinterpret_cast<CUcontext>(context.cuda_context) && !own_pool &&
      !recorded.has_value() && !alias) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "CUDA pointer context");
  }
  if (info.device_ordinal != context.device_ordinal) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, "CUDA pointer device");
  }
  auto const use_recorded = recorded.has_value() && !alias;
  auto const base = use_recorded ? recorded->base
                                 : static_cast<std::uintptr_t>(info.allocation_base);
  auto const extent = use_recorded ? recorded->bytes : info.allocation_bytes;
  auto const before_base = address < base;
  auto const offset = before_base ? std::uint64_t{} : address - base;
  if (info.memory_type != CU_MEMORYTYPE_DEVICE || base == 0 || extent == 0 ||
      address % alignment != 0 || before_base || offset > extent || bytes > extent - offset) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
                      "CUDA pointer allocation/range/alignment");
  }
  return {context.cuda_context, base, extent, owner};
}

bool scanner_alias_covers(std::uintptr_t owner_address,
                          std::uintptr_t pointer,
                          std::uint64_t bytes) noexcept {
  if (owner_address == 0 || pointer == 0 || bytes == 0) return false;
  auto* owner = reinterpret_cast<cugeo_geometry_cudf_external_owner*>(owner_address);
  auto* table = external_owner_alias_table(owner);
  if (table == nullptr || table->native_state() == nullptr) return false;
  auto const* state = static_cast<NativeTableState const*>(table->native_state());
  if (state->source_metadata() == nullptr) return false;
  auto covers = [&](NativeDeviceAllocationEvidence const& evidence) {
    if (evidence.allocation_base == 0 ||
        pointer < evidence.allocation_base) return false;
    auto const offset = pointer - evidence.allocation_base;
    return offset <= evidence.allocation_bytes &&
           bytes <= evidence.allocation_bytes - offset;
  };
  for (auto const& field : state->fields()) {
    if (covers(field.values_allocation) ||
        covers(field.validity_allocation) ||
        covers(field.text_offsets_allocation) ||
        covers(field.text_chars_allocation)) return true;
  }
  return false;
}

struct InspectedExternalAllocations final {
  std::vector<external_input_allocation> all;
  std::vector<external_input_allocation> charged;
};

InspectedExternalAllocations inspect_external_allocations(
    cugeo_geometry_cudf_context_info const& context, ContextMemory const& own,
    TablePreflight const& preflight, TableNativeOps const& ops) {
  struct Entry final {
    external_input_allocation allocation;
    bool charged{};
  };
  std::map<AllocationKey, Entry> unique;
  auto append = [&](external_input_allocation value, bool alias) {
    AllocationKey key{value.cuda_context, value.allocation_base};
    auto const [found, inserted] = unique.emplace(key, Entry{value, !alias});
    if (!inserted &&
        (found->second.allocation.allocation_bytes != value.allocation_bytes ||
         found->second.allocation.owner_key != value.owner_key)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY,
                        "CUDA allocation owner/extent identity");
    }
    if (!alias) found->second.charged = true;
  };
  for (auto const& column : preflight.columns) {
    if (!column.has_cuda_claim) continue;
    if (column.values_bytes != 0) {
      auto const alias = scanner_alias_covers(column.storage_owner_handle,
                                              column.values_address, column.values_bytes);
      append(inspect_pointer(column.values_address, column.values_bytes, value_alignment(column),
                             column.storage_owner_handle, context, own, ops, alias),
             alias);
    }
    if (column.text_offsets_bytes != 0) {
      auto const alias = scanner_alias_covers(column.storage_owner_handle,
                                              column.text_offsets_address, column.text_offsets_bytes);
      append(inspect_pointer(column.text_offsets_address, column.text_offsets_bytes, column.text_offset_width,
                             column.storage_owner_handle, context, own, ops, alias),
             alias);
    }
    if (column.text_chars_bytes != 0) {
      auto const alias = scanner_alias_covers(column.storage_owner_handle,
                                              column.text_chars_address, column.text_chars_bytes);
      append(inspect_pointer(column.text_chars_address, column.text_chars_bytes, alignof(std::uint8_t),
                             column.storage_owner_handle, context, own, ops, alias),
             alias);
    }
    if (column.validity.required_bytes != 0) {
      auto const alias = scanner_alias_covers(column.storage_owner_handle,
                                              column.validity.data_address,
                                              column.validity.required_bytes);
      append(inspect_pointer(column.validity.data_address, column.validity.required_bytes, 1,
                             column.storage_owner_handle, context, own, ops, alias),
             alias);
    }
  }
  // A rejection mask is read once, by the copy materialization makes, and is
  // neither retained nor charged.
  for (auto const& geometry : preflight.geometries) {
    if (geometry.rejected_bytes == 0) continue;
    (void)inspect_pointer(geometry.rejected_address, geometry.rejected_bytes,
                          alignof(std::uint8_t), geometry.storage_owner_handle, context, own,
                          ops, false);
  }
  InspectedExternalAllocations result;
  result.all.reserve(unique.size());
  result.charged.reserve(unique.size());
  std::uintptr_t previous_end{};
  std::uintptr_t previous_context{};
  bool have_previous = false;
  for (auto const& [key, entry] : unique) {
    auto const& allocation = entry.allocation;
    if (allocation.allocation_bytes >
        std::numeric_limits<std::uintptr_t>::max() - allocation.allocation_base) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "CUDA allocation extent");
    }
    if (have_previous && previous_context == key.context &&
        allocation.allocation_base < previous_end) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
                        "overlapping CUDA allocation evidence");
    }
    previous_context = key.context;
    previous_end = allocation.allocation_base + allocation.allocation_bytes;
    have_previous = true;
    result.all.push_back(allocation);
    if (entry.charged) result.charged.push_back(allocation);
  }
  return result;
}

std::vector<ProducerKey> unique_producers(
    std::span<CudaClaimPreflight const* const> claims) {
  std::vector<ProducerKey> result;
  result.reserve(claims.size());
  for (auto const* claim : claims) {
    if (claim->producer_kind == CUGEO_GEOMETRY_CUDF_PRODUCER_READY) continue;
    result.push_back(
        {claim->producer_kind, claim->producer_handle, claim->producer_identity});
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end(),
                           [](auto const& left, auto const& right) {
                             return !(left < right) && !(right < left);
                           }),
               result.end());
  return result;
}

cugeo_geometry_cudf_status map_memory_error(memory_error const& error) noexcept {
  switch (error.code()) {
    case memory_error_code::capacity_exceeded:
    case memory_error_code::arithmetic_overflow:
      return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    case memory_error_code::resource_initialization_failed:
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    case memory_error_code::invalid_configuration:
      return error.category() == memory_category::input_external
                 ? CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY
                 : CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH;
    default: return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

}

void const* geometry_occurrence_storage(
    NativeContextState const& native, cugeo_geometry_cudf_context_info const& context,
    void const* pointer, std::uint64_t offset, std::uint64_t rows) {
  if (!rows) return nullptr;
  auto address = reinterpret_cast<std::uintptr_t>(pointer);
  if (offset > (std::numeric_limits<std::uintptr_t>::max() - address) / 8)
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "geometry occurrence pointer overflow");
  address += offset * 8;
  try {
    (void)inspect_pointer(address, rows * 8, alignof(std::uint64_t), 0, context,
        ContextMemory{native.admission_pool(), &native.device_memory()}, kRealTableNativeOps, false);
  } catch (StatusError const& error) {
    if (error.status() == CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH)
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "geometry occurrence device span");
    throw;
  }
  return reinterpret_cast<void const*>(address);
}

TableNativeOps const& real_table_native_ops() noexcept {
  return kRealTableNativeOps;
}

NativeTableAdmission::NativeTableAdmission(NativeContextState& context,
                                           TableNativeOps const& ops,
                                           TablePreflight const& snapshot)
    : context_(&context), ops_(&ops),
      snapshot_(snapshot, std::pmr::get_default_resource()),
      verified_geometries_(std::pmr::get_default_resource()) {}

NativeTableAdmission::~NativeTableAdmission() noexcept {
  if (!private_events_.empty() || geometry_lease_ != nullptr) {
    try {
      auto scope = context_->primary_scope();
      record_table_retirement(CUGEO_GEOMETRY_CUDF_SUCCESS, 0);
      for (auto event : private_events_) {
        record_table_retirement(ops_->event_destroy(event), 1);
      }
      // Provider release can destroy CUDA-backed storage and therefore runs
      // only while the exact retained primary context is current.
      geometry_lease_.reset();
      try {
        scope.finish();
        record_table_retirement(CUGEO_GEOMETRY_CUDF_SUCCESS, 2);
      } catch (...) {
        record_table_retirement(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, 2);
      }
    } catch (...) {
      record_table_retirement(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, 0);
      // Neither events nor provider objects can be safely touched when the
      // retained context cannot be made current. Preserve the adapter lease
      // rather than invoking provider destruction under an unknown context.
      (void)geometry_lease_.release();
      (void)input_reservation_.release();
      context_->quarantine_pending_work();
      // Keep the provider's external lifetime closure alive with the leaked
      // adapter retain. Raw owner pointers have no destructor side effect.
      external_owners_.clear();
      return;
    }
  }
  input_reservation_.reset();
  for (auto* owner : external_owners_) release_external_owner(owner);
}

void NativeTableAdmission::finalize_input(std::uint64_t owned_device_bytes) {
  if (input_reservation_ != nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "native table input already finalized");
  }
  try {
    input_reservation_ = std::make_unique<persistent_input_reservation>(
        context_->admit_input(
            persistent_input_request{owned_device_bytes,
                                     charged_external_allocations_}));
  } catch (memory_error const& error) {
    throw StatusError(map_memory_error(error), "admit native table input");
  }
}

NativeTableAdmissionEvidence NativeTableAdmission::evidence() const noexcept {
  NativeTableAdmissionEvidence result{};
  result.unique_external_allocations = charged_external_allocations_.size();
  for (auto const& allocation : charged_external_allocations_) {
    if (allocation.allocation_bytes >
        std::numeric_limits<std::uint64_t>::max() -
            result.external_device_bytes) {
      result.external_device_bytes = std::numeric_limits<std::uint64_t>::max();
      break;
    }
    result.external_device_bytes += allocation.allocation_bytes;
  }
  result.unique_producers = unique_producers_;
  result.private_events = private_events_.size();
  result.retained_geometries = geometry_lease_ == nullptr
                                   ? 0
                                   : geometry_lease_->retained_object_count();
  return result;
}

NativeTableAdmissionRetirementTelemetry
native_table_admission_retirement_telemetry() noexcept {
  return {table_retirement_calls.load(std::memory_order_relaxed),
          table_retirement_errors.load(std::memory_order_relaxed),
          table_retirement_error_mask.load(std::memory_order_relaxed)};
}

void reset_native_table_admission_retirement_telemetry() noexcept {
  table_retirement_calls.store(0, std::memory_order_relaxed);
  table_retirement_errors.store(0, std::memory_order_relaxed);
  table_retirement_error_mask.store(0, std::memory_order_relaxed);
}

std::unique_ptr<NativeTableAdmission> prepare_native_table(
    cugeo_geometry_cudf_context_info const& context_info, NativeContextState& context,
    TablePreflight const& preflight, TableNativeOps const& ops,
    CugeoGeometryCudaAdapterOps const& spatial_ops) {
  auto result = std::unique_ptr<NativeTableAdmission>(
      new NativeTableAdmission(context, ops, preflight));
  auto const& admitted = result->snapshot_;
  auto claims = cuda_claims(admitted);
  validate_logical_context(context_info, context, claims);
  if (context_info.maximum_rows != context.maximum_rows()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                      "context maximum rows evidence");
  }
  if (admitted.row_count > context.maximum_rows()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "table rows exceed context maximum");
  }
  auto owners = external_owners(admitted);

  auto producers = unique_producers(claims);
  result->external_owners_.reserve(owners.size());
  for (auto* owner : owners) {
    retain_external_owner(owner);
    result->external_owners_.push_back(owner);
  }
  auto allocations = inspect_external_allocations(
      context_info, ContextMemory{context.admission_pool(), &context.device_memory()}, admitted,
      ops);
  result->external_allocations_ = std::move(allocations.all);
  result->charged_external_allocations_ = std::move(allocations.charged);

  result->private_events_.reserve(
      std::count_if(producers.begin(), producers.end(), [](auto const& producer) {
        return producer.kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM;
      }));

  // CugeoGeometryCuda inspection and every synchronization primitive execute while
  // the context's retained primary CUDA context is current.
  auto scope = context.primary_scope();
  auto verified = verify_cugeo_geometry_cuda_geometries(
      context.spatial_context(), admitted, spatial_ops,
      std::pmr::get_default_resource());
  result->verified_geometries_ = std::move(verified.fields);
  result->geometry_lease_ = std::move(verified.lease);

  // CUDA exposes no event-origin context query. V1 therefore cannot prove an
  // external event belongs to the copied access context and fails closed before
  // enqueuing any producer dependency.
  if (std::any_of(producers.begin(), producers.end(), [](auto const& producer) {
        return producer.kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT;
      })) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH,
                      "CUDA event producer lacks context evidence");
  }

  for (auto const& producer : producers) {
    auto const handle = reinterpret_cast<void*>(producer.handle);
    if (producer.kind == CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM) {
      CUcontext producer_context{};
      require_status(
          ops.stream_context(static_cast<CUstream>(handle), &producer_context),
          "inspect CUDA producer stream");
      if (producer_context != context.cuda_context()) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH,
                          "CUDA producer stream context");
      }
      CUevent event{};
      require_status(ops.event_create(&event, CU_EVENT_DISABLE_TIMING),
                     "create producer bridge event");
      result->private_events_.push_back(event);
      require_status(ops.event_record(event, static_cast<CUstream>(handle)),
                     "record producer bridge event");
      require_status(
          ops.stream_wait_event(context.execution_stream(), event, 0),
          "wait for producer stream");
    }
  }
  result->unique_producers_ = producers.size();

  scope.finish();
  return result;
}

std::unique_ptr<NativeTableAdmission> admit_native_table(
    cugeo_geometry_cudf_context_info const& context_info, NativeContextState& context,
    TablePreflight const& preflight, TableNativeOps const& ops,
    CugeoGeometryCudaAdapterOps const& spatial_ops) {
  auto result = prepare_native_table(context_info, context, preflight, ops,
                                     spatial_ops);
  auto validation = context.acquire_validation_status();
  result->finalize_input(0);
  (void)validation;
  return result;
}

}
