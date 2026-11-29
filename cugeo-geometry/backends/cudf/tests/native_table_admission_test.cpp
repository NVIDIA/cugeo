// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "api_boundary.hpp"
#include "canonical_input_types.hpp"
#include "handles.hpp"
#include "native_context_state.hpp"
#include "native_ops.hpp"
#include "device_memory_pool.hpp"
#include "native_table_admission.hpp"
#include "native_authority_data.hpp"
#include "support/fake_driver.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <memory>
#include <memory_resource>
#include <string_view>
#include <vector>

namespace {

using cugeo::geometry::cudf::detail::NativeContextState;
using cugeo::geometry::cudf::detail::NativePointerInfo;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::CugeoGeometryCudaAdapterOps;
using cugeo::geometry::cudf::detail::CugeoGeometryCudaGeometryObservation;
using cugeo::geometry::cudf::detail::TableNativeOps;
using cugeo::geometry::cudf::detail::TablePreflight;
using cugeo::geometry::cudf::detail::generated::cuda_sdk_identity;

constexpr std::uintptr_t kPrimary = cugeo::geometry::cudf::test::fake::kPrimary;
constexpr std::uintptr_t kConsumerStream = cugeo::geometry::cudf::test::fake::kStream;
constexpr std::uintptr_t kProducerStream = 0x300;
constexpr std::uintptr_t kProducerEvent = 0x310;
constexpr std::uintptr_t kSpatialContext = cugeo::geometry::cudf::test::fake::kSpatial;
constexpr std::uintptr_t kGeometry = 0x700;

cugeo_geometry_cudf_identity identity(std::uint64_t value) { return {value, value + 1}; }

int owner_callbacks{};
NativeContextState* owner_callback_context{};
bool owner_callback_observed_retired_admission{};
void owner_release(void* state) {
  assert(state == &owner_callbacks);
  ++owner_callbacks;
  if (owner_callback_context != nullptr) {
    auto const memory = owner_callback_context->memory().telemetry();
    owner_callback_observed_retired_admission =
        memory.live_input_reservations == 0 &&
        memory.unique_external_input_allocations == 0;
  }
}

struct ExternalOwner {
  ExternalOwner() {
    cugeo_geometry_cudf_external_owner_desc descriptor =
        CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_external_owner_desc);
    descriptor.state = &owner_callbacks;
    descriptor.release = owner_release;
    pointer = cugeo::geometry::cudf::detail::create_external_owner(
        descriptor, std::pmr::get_default_resource());
  }
  ExternalOwner(ExternalOwner const&) = delete;
  ExternalOwner& operator=(ExternalOwner const&) = delete;
  ~ExternalOwner() {
    if (pointer != nullptr) cugeo::geometry::cudf::detail::release_external_owner(pointer);
  }
  cugeo_geometry_cudf_external_owner* pointer{};
};

template <std::size_t Size>
cugeo_geometry_cudf_digest256 digest(std::array<std::uint8_t, Size> const& bytes) {
  static_assert(Size == sizeof(cugeo_geometry_cudf_digest256::bytes));
  cugeo_geometry_cudf_digest256 result{};
  std::copy(bytes.begin(), bytes.end(), result.bytes);
  return result;
}

using cugeo::geometry::cudf::test::fake::primary;
auto& context_fake = cugeo::geometry::cudf::test::fake::driver;

enum class Failure {
  none,
  pointer,
  geometry_info,
  geometry_contract,
  stream_context,
  event_create,
  event_record,
  bridge_wait,
  event_destroy
};

struct AdmissionFake {
  Failure failure{};
  NativePointerInfo pointer_override{};
  bool use_pointer_override{};
  // Every pointer reports no CUDA context and this pool, as pool memory does.
  bool pooled{};
  CUmemoryPool pool{};
  bool overlapping_ranges{};
  ExternalOwner* drop_caller_owner_at_pointer{};
  CugeoGeometryCudaGeometryObservation geometry_override{};
  bool use_geometry_override{};
  int pointer_calls{};
  int stream_context_calls{};
  int event_creates{};
  int event_records{};
  int waits{};
  int event_destroys{};
  int geometry_infos{};
  int geometry_retains{};
  int geometry_releases{};
  std::vector<int> cleanup_order;
} admission_fake;

NativePointerInfo default_pointer(CUdeviceptr pointer) {
  NativePointerInfo result{};
  result.cuda_context = primary();
  result.device_ordinal = 0;
  result.memory_type = CU_MEMORYTYPE_DEVICE;
  result.allocation_base = pointer < 0x2000 ? 0x1000 : (pointer & ~CUdeviceptr{0xff});
  result.allocation_bytes = pointer < 0x2000 ? 0x100 : 0x100;
  return result;
}

cugeo_geometry_cudf_status pointer_info(CUdeviceptr pointer, NativePointerInfo* output) noexcept {
  ++admission_fake.pointer_calls;
  if (admission_fake.drop_caller_owner_at_pointer != nullptr) {
    auto* holder = admission_fake.drop_caller_owner_at_pointer;
    admission_fake.drop_caller_owner_at_pointer = nullptr;
    auto* owner = holder->pointer;
    holder->pointer = nullptr;
    cugeo::geometry::cudf::detail::release_external_owner(owner);
    // Native admission must already hold the owner before physical inspection.
    assert(owner_callbacks == 0);
  }
  if (admission_fake.failure == Failure::pointer) {
    return CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH;
  }
  if (admission_fake.use_pointer_override) {
    *output = admission_fake.pointer_override;
  } else if (admission_fake.overlapping_ranges && pointer >= 0x2000) {
    *output = default_pointer(pointer);
    output->allocation_base = pointer < 0x2100 ? 0x2000 : 0x2100;
    output->allocation_bytes = 0x200;
  } else {
    *output = default_pointer(pointer);
  }
  if (admission_fake.pooled) {
    output->cuda_context = nullptr;
    output->memory_pool = admission_fake.pool;
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status stream_context(CUstream stream, CUcontext* output) noexcept {
  ++admission_fake.stream_context_calls;
  assert(stream == reinterpret_cast<CUstream>(kProducerStream));
  if (admission_fake.failure == Failure::stream_context) {
    return CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH;
  }
  *output = primary();
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status event_create(CUevent* output, unsigned int flags) noexcept {
  assert(flags == CU_EVENT_DISABLE_TIMING);
  if (admission_fake.failure == Failure::event_create) {
    return CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH;
  }
  *output = reinterpret_cast<CUevent>(std::uintptr_t{0x900} +
                                     admission_fake.event_creates);
  ++admission_fake.event_creates;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status event_record(CUevent, CUstream stream) noexcept {
  ++admission_fake.event_records;
  assert(stream == reinterpret_cast<CUstream>(kProducerStream));
  return admission_fake.failure == Failure::event_record
             ? CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH
             : CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status stream_wait(CUstream stream, CUevent event,
                         unsigned int flags) noexcept {
  assert(stream == reinterpret_cast<CUstream>(kConsumerStream) && flags == 0);
  ++admission_fake.waits;
  assert(event != reinterpret_cast<CUevent>(kProducerEvent));
  if (admission_fake.failure == Failure::bridge_wait) {
    return CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH;
  }
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
cugeo_geometry_cudf_status event_destroy(CUevent) noexcept {
  ++admission_fake.event_destroys;
  admission_fake.cleanup_order.push_back(1);
  return admission_fake.failure == Failure::event_destroy
             ? CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH
             : CUGEO_GEOMETRY_CUDF_SUCCESS;
}
void geometry_retain(void* geometry) noexcept {
  assert(geometry == reinterpret_cast<void*>(kGeometry));
  ++admission_fake.geometry_retains;
}
void geometry_release(void* geometry) noexcept {
  assert(geometry == reinterpret_cast<void*>(kGeometry));
  assert(!context_fake.stack.empty() && context_fake.stack.back() == primary());
  ++admission_fake.geometry_releases;
  admission_fake.cleanup_order.push_back(2);
}

CugeoGeometryCudaGeometryObservation default_geometry_info() {
  CugeoGeometryCudaGeometryObservation result{};
  result.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP;
  result.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  result.kind = CUGEO_GEOMETRY_CUDA_POINT;
  result.rows = 2;
  result.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POINT;
  result.axes_mask = CUGEO_GEOMETRY_CUDA_AXES_MASK_XY;
  result.allocation_evidence = CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN;
  result.identity = {40, 41};
  result.assurance_hi = 40;
  result.assurance_lo = 41;
  result.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID;
  auto const authority_value =
      cugeo::geometry::cudf::test::canonical_geometry_input(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  auto const* authority = &authority_value;
  result.srid = authority->srid;
  return result;
}

cugeo_geometry_cudf_status geometry_info(void* context, void* geometry,
                           CugeoGeometryCudaGeometryObservation* output) noexcept {
  ++admission_fake.geometry_infos;
  assert(context == reinterpret_cast<void*>(kSpatialContext));
  assert(geometry == reinterpret_cast<void*>(kGeometry));
  if (admission_fake.failure == Failure::geometry_info) {
    return CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH;
  }
  if (admission_fake.failure == Failure::geometry_contract) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  *output = admission_fake.use_geometry_override
                ? admission_fake.geometry_override
                : default_geometry_info();
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

TableNativeOps const table_ops{pointer_info,       stream_context,
                               event_create,       event_record,
                               stream_wait,        event_destroy};
CugeoGeometryCudaAdapterOps const spatial_ops{
    geometry_retain, geometry_release, geometry_info};

cugeo_geometry_cudf_context_desc context_descriptor(std::uint64_t input_bytes = 512) {
  cugeo_geometry_cudf_context_desc result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_desc);
  result.device_ordinal = 0;
  result.maximum_rows = 32;
  result.input_device_bytes = input_bytes;
  result.spatial_device_bytes = 10;
  result.composite_device_bytes = input_bytes + 26;
  result.pinned_host_policy = CUGEO_GEOMETRY_CUDF_PINNED_HOST_NONE;
  return result;
}

cugeo_geometry_cudf_context_info context_info() {
  cugeo_geometry_cudf_context_info result = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_context_info);
  result.device_ordinal = 0;
  result.maximum_rows = 32;
  result.cuda_context = kPrimary;
  result.execution_stream = kConsumerStream;
  result.context_identity = identity(30);
  return result;
}

cugeo::geometry::cudf::detail::CudaClaimPreflight claim(std::uint32_t kind,
                                                std::uintptr_t handle,
                                                std::uint64_t id) {
  return {0, kind, kPrimary, handle, identity(30),
          kind == CUGEO_GEOMETRY_CUDF_PRODUCER_READY ? cugeo_geometry_cudf_identity{} : identity(id)};
}

TablePreflight fixture(cugeo_geometry_cudf_external_owner* owner) {
  using cugeo::geometry::cudf::detail::ColumnPreflight;
  using cugeo::geometry::cudf::detail::GeometryPreflight;
  TablePreflight result(std::pmr::get_default_resource());
  result.row_count = 2;
  auto stream_claim = claim(CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_STREAM, kProducerStream, 50);
  ColumnPreflight first{};
  first.field_id = 1;
  first.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_INT64;
  first.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
  first.row_count = 2;
  first.values_bytes = 16;
  first.values_address = 0x1010;
  first.validity.required_bytes = 1;
  first.validity.data_address = 0x1030;
  first.storage_owner_handle = reinterpret_cast<std::uintptr_t>(owner);
  first.has_cuda_claim = true;
  first.cuda = stream_claim;
  result.columns.push_back(first);
  auto second = first;
  second.field_id = 2;
  second.values_bytes = 8;
  second.values_address = 0x1040;
  second.validity.required_bytes = 0;
  second.validity.data_address = 0;
  result.columns.push_back(second);

  GeometryPreflight geometry{};
  geometry.field_id = 3;
  auto const authority_value =
      cugeo::geometry::cudf::test::canonical_geometry_input(CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  auto const* authority = &authority_value;
  geometry.logical_type = authority->logical_type;
  geometry.nullable = authority->nullable != 0;
  geometry.layout = authority->layout;
  std::copy(authority->type_digest.begin(), authority->type_digest.end(),
            geometry.type_digest.bytes);
  geometry.family_mask = authority->family_mask;
  geometry.axes = authority->axes;
  geometry.srid = authority->srid;
  geometry.row_count = 2;
  geometry.provider_object_handle = kGeometry;

  geometry.provider_object_kind = CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY;
  geometry.provider_object_version = 1;
  geometry.provider_identity = digest(cuda_sdk_identity().component_digest);
  geometry.qualification_identity = digest(cuda_sdk_identity().qualification_digest);
  geometry.geometry_version = identity(40);
  geometry.storage_owner_handle = reinterpret_cast<std::uintptr_t>(owner);
  geometry.cuda = stream_claim;
  result.geometries.push_back(geometry);
  auto duplicate = geometry;
  duplicate.field_id = 4;
  result.geometries.push_back(duplicate);
  return result;
}

struct ContextOwner {
  explicit ContextOwner(std::uint64_t input_bytes = 512)
      : ContextOwner(context_descriptor(input_bytes)) {}
  explicit ContextOwner(cugeo_geometry_cudf_context_desc const& descriptor) {
    pointer = static_cast<NativeContextState*>(
        cugeo::geometry::cudf::detail::create_native_state_for_test(descriptor, cugeo::geometry::cudf::test::fake::ops));
  }
  ContextOwner(ContextOwner const&) = delete;
  ContextOwner& operator=(ContextOwner const&) = delete;
  ~ContextOwner() {
    context_fake.reject_push = false;
    cugeo::geometry::cudf::detail::destroy_native_state_for_test(pointer);
  }
  NativeContextState* pointer{};
};

cugeo_geometry_cudf_status admit_status(cugeo_geometry_cudf_context_info const& info,
                          NativeContextState& context,
                          TablePreflight const& table) {
  try {
    auto admission = cugeo::geometry::cudf::detail::admit_native_table(
        info, context, table, table_ops, spatial_ops);
    return CUGEO_GEOMETRY_CUDF_SUCCESS;
  } catch (StatusError const& error) {
    return error.status();
  }
}

void reset_admission() { admission_fake = {}; }

void assert_no_admission_resources(NativeContextState& context) {
  assert(admission_fake.geometry_retains == admission_fake.geometry_releases);
  assert(admission_fake.event_creates == admission_fake.event_destroys);
  auto const memory = context.memory().telemetry();
  assert(memory.live_input_reservations == 0);
  assert(memory.unique_external_input_allocations == 0);
  assert(memory.admitted_device_bytes ==
         memory.bootstrap.process_device_obligations_bytes);
  assert(context_fake.stack.empty());
}

void success_and_lifetime() {
  reset_admission();
  ExternalOwner external_owner;
  ContextOwner owner;
  auto table = fixture(external_owner.pointer);
  auto admission = cugeo::geometry::cudf::detail::prepare_native_table(
      context_info(), *owner.pointer, table, table_ops, spatial_ops);
  auto evidence = admission->evidence();
  assert(evidence.external_device_bytes == 0x100);
  assert(evidence.unique_external_allocations == 1);
  assert(evidence.unique_producers == 1);
  assert(evidence.private_events == 1);
  assert(evidence.retained_geometries == 1);
  // A live admission holds the geometry it verified and its private event;
  // assert_no_admission_resources checks both are returned after reset.
  assert(admission_fake.geometry_retains > admission_fake.geometry_releases);
  assert(admission_fake.event_creates > admission_fake.event_destroys);
  auto const verified = admission->verified_geometries();
  assert(verified.size() == 2);
  assert(verified[0].facts.geometry_ordinal == 0);
  assert(verified[0].facts.field_id == 3);
  assert(verified[0].facts.observed_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(verified[0].facts.observed_axes == CUGEO_GEOMETRY_CUDF_AXES_XY);
  assert(verified[0].facts.normalized_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(verified[0].facts.normalized_axes == CUGEO_GEOMETRY_CUDF_AXES_XY);
  assert(verified[0].borrowed_provider_token == kGeometry);
  auto memory = owner.pointer->memory().telemetry();
  assert(memory.live_input_reservations == 0);
  {
    auto validation = owner.pointer->acquire_validation_status();
    admission->finalize_input(0);
    (void)validation;
  }
  memory = owner.pointer->memory().telemetry();
  assert(memory.live_input_reservations == 1);
  assert(memory.unique_external_input_allocations == 1);
  assert(memory.categories[static_cast<std::size_t>(
             cugeo::geometry::cudf::memory_category::input_owned)].live == 0);
  assert(memory.categories[static_cast<std::size_t>(
             cugeo::geometry::cudf::memory_category::input_external)].live == 0x100);
  admission.reset();
  assert((admission_fake.cleanup_order == std::vector<int>{1, 2}));
  assert_no_admission_resources(*owner.pointer);
}

void owner_dedup_rollback_reentrancy_and_transfer() {
  reset_admission();
  owner_callbacks = 0;
  owner_callback_observed_retired_admission = false;
  ContextOwner context;
  auto owner = std::make_unique<ExternalOwner>();
  auto table = fixture(owner->pointer);
  owner_callback_context = context.pointer;
  admission_fake.drop_caller_owner_at_pointer = owner.get();
  auto admission = cugeo::geometry::cudf::detail::admit_native_table(
      context_info(), *context.pointer, table, table_ops, spatial_ops);
  // Every column and geometry aliases one owner, but admission retains it once.
  // The pointer callback dropped the caller reference while inspecting the first
  // address; admission's earlier retain kept the owner alive.
  assert(owner->pointer == nullptr);
  assert(owner_callbacks == 0);
  admission.reset();
  assert(owner_callbacks == 1 && owner_callback_observed_retired_admission);
  owner.reset();
  owner_callback_context = nullptr;

  // A published-table-like copy and admission deliberately retain independent
  // owner references until their own lifetimes retire.
  reset_admission();
  auto const owner_callback_baseline = owner_callbacks;
  owner = std::make_unique<ExternalOwner>();
  table = fixture(owner->pointer);
  admission = cugeo::geometry::cudf::detail::admit_native_table(
      context_info(), *context.pointer, table, table_ops, spatial_ops);
  cugeo::geometry::cudf::detail::retain_external_owner(owner->pointer);
  admission.reset();
  auto* transferred = owner->pointer;
  owner.reset();
  assert(owner_callbacks == owner_callback_baseline);
  cugeo::geometry::cudf::detail::release_external_owner(transferred);
  assert(owner_callbacks == owner_callback_baseline + 1);
  assert_no_admission_resources(*context.pointer);
}

void acquisition_failures_roll_back() {
  constexpr std::array failures{
      Failure::pointer,          Failure::geometry_info,
      Failure::stream_context,   Failure::event_create,
      Failure::event_record,     Failure::bridge_wait};
  for (auto failure : failures) {
    auto const callbacks_before = owner_callbacks;
    {
      reset_admission();
      admission_fake.failure = failure;
      ExternalOwner external_owner;
      ContextOwner owner;
      auto table = fixture(external_owner.pointer);
      assert(admit_status(context_info(), *owner.pointer, table) != CUGEO_GEOMETRY_CUDF_SUCCESS);
      assert_no_admission_resources(*owner.pointer);
    }
    assert(owner_callbacks == callbacks_before + 1);
  }

  reset_admission();
  ExternalOwner external_owner;
  ContextOwner owner;
  auto table = fixture(external_owner.pointer);
  context_fake.reject_push = true;
  assert(admit_status(context_info(), *owner.pointer, table) ==
         CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  context_fake.reject_push = false;
  assert_no_admission_resources(*owner.pointer);

  reset_admission();
  auto live = cugeo::geometry::cudf::detail::admit_native_table(
      context_info(), *owner.pointer, table, table_ops, spatial_ops);
  cugeo::geometry::cudf::detail::reset_native_table_admission_retirement_telemetry();
  admission_fake.failure = Failure::event_destroy;
  live.reset();
  auto const retirement =
      cugeo::geometry::cudf::detail::native_table_admission_retirement_telemetry();
  assert(retirement.calls == 3 && retirement.errors == 1 &&
         retirement.error_mask == (std::uint64_t{1} << 1));
  assert_no_admission_resources(*owner.pointer);
}

void status_precedence_and_pointer_evidence() {
  ExternalOwner external_owner;
  ContextOwner owner;
  auto expect = [&](cugeo_geometry_cudf_status status, auto mutate) {
    reset_admission();
    auto info = context_info();
    auto table = fixture(external_owner.pointer);
    mutate(info, table);
    auto const actual = admit_status(info, *owner.pointer, table);
    if (actual != status) {
      std::fprintf(stderr, "pointer evidence expected %d got %d\n", status,
                   actual);
    }
    assert(actual == status);
    assert_no_admission_resources(*owner.pointer);
  };
  expect(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, [](auto& info, auto&) {
    info.device_ordinal = 1;
  });
  expect(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, [](auto& info, auto&) {
    info.cuda_context = 0x999;
  });
  expect(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, [](auto&, auto& table) {
    table.columns[0].cuda.context_identity = identity(99);
  });
  expect(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, [](auto&, auto&) {
    admission_fake.use_pointer_override = true;
    admission_fake.pointer_override = default_pointer(0x1010);
    admission_fake.pointer_override.cuda_context =
        reinterpret_cast<CUcontext>(std::uintptr_t{0x999});
  });
  expect(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, [](auto&, auto&) {
    admission_fake.use_pointer_override = true;
    admission_fake.pointer_override = default_pointer(0x1010);
    admission_fake.pointer_override.device_ordinal = 1;
  });
  // Pool memory has no CUDA context: the context's own pool is admitted,
  // any other pool (or none) is foreign.
  expect(CUGEO_GEOMETRY_CUDF_SUCCESS, [](auto&, auto&) {
    admission_fake.pooled = true;
    admission_fake.pool = cugeo::geometry::cudf::test::fake::pool();
  });
  expect(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, [](auto&, auto&) {
    admission_fake.pooled = true;
    admission_fake.pool = reinterpret_cast<CUmemoryPool>(std::uintptr_t{0x777});
  });
  expect(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, [](auto&, auto&) {
    admission_fake.pooled = true;
    admission_fake.pool = nullptr;
  });
  expect(CUGEO_GEOMETRY_CUDF_DEVICE_MISMATCH, [](auto&, auto&) {
    admission_fake.pooled = true;
    admission_fake.pool = cugeo::geometry::cudf::test::fake::pool();
    admission_fake.use_pointer_override = true;
    admission_fake.pointer_override = default_pointer(0x1010);
    admission_fake.pointer_override.device_ordinal = 1;
  });
  expect(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, [](auto&, auto&) {
    admission_fake.use_pointer_override = true;
    admission_fake.pointer_override = default_pointer(0x1010);
    admission_fake.pointer_override.memory_type = CU_MEMORYTYPE_HOST;
  });
  expect(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, [](auto&, auto& table) {
    table.columns[0].values_address = 0x1011;
  });
  expect(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, [](auto&, auto&) {
    admission_fake.use_pointer_override = true;
    admission_fake.pointer_override = default_pointer(0x1010);
    admission_fake.pointer_override.allocation_bytes = 8;
  });
  {
    ExternalOwner conflicting_owner;
    reset_admission();
    auto info = context_info();
    auto table = fixture(external_owner.pointer);
    table.columns[1].storage_owner_handle =
        reinterpret_cast<std::uintptr_t>(conflicting_owner.pointer);
    assert(admit_status(info, *owner.pointer, table) == CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY);
    assert_no_admission_resources(*owner.pointer);
  }

  // Two separately reported physical extents may not overlap.
  reset_admission();
  auto info = context_info();
  auto table = fixture(external_owner.pointer);
  table.columns.resize(2);
  table.columns[0].validity.required_bytes = 0;
  table.columns[0].validity.data_address = 0;
  table.columns[0].values_address = 0x2010;
  table.columns[1].values_address = 0x2110;
  admission_fake.overlapping_ranges = true;
  assert(admit_status(info, *owner.pointer, table) ==
         CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH);
  assert_no_admission_resources(*owner.pointer);
}

void provider_geometry_and_producer_contracts() {
  ExternalOwner external_owner;
  ContextOwner owner;
  std::size_t case_index{};
  auto expect = [&](cugeo_geometry_cudf_status status, auto mutate) {
    reset_admission();
    auto table = fixture(external_owner.pointer);
    mutate(table);
    auto const actual = admit_status(context_info(), *owner.pointer, table);
    if (actual != status) {
      std::fprintf(stderr, "provider contract case %zu expected %d got %d\n",
                   case_index, status, actual);
    }
    ++case_index;
    assert(actual == status);
    assert_no_admission_resources(*owner.pointer);
  };
  expect(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, [](auto& table) {
    table.geometries[0].provider_identity.bytes[0] ^= 1;
  });
  assert(admission_fake.geometry_retains == 0 &&
         admission_fake.geometry_infos == 0 &&
         admission_fake.pointer_calls == 3);
  // Physical pointer evidence precedes native provider reconciliation.
  expect(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, [](auto& table) {
    table.geometries[0].provider_identity.bytes[0] ^= 1;
    admission_fake.failure = Failure::pointer;
  });
  assert(admission_fake.geometry_retains == 0 &&
         admission_fake.geometry_infos == 0);
  expect(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, [](auto& table) {
    table.geometries[0].qualification_identity.bytes[0] ^= 1;
  });
  expect(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [](auto& table) {
    for (auto& geometry : table.geometries) geometry.axes = CUGEO_GEOMETRY_CUDF_AXES_XYZ;
  });
  expect(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [](auto& table) {
    for (auto& geometry : table.geometries) {
      geometry.family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_LINESTRING;
    }
  });
  expect(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [](auto& table) {
    for (auto& geometry : table.geometries) geometry.srid = 3857;
  });
  for (auto const srid : {-1, 1000000}) {
    expect(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, [srid](auto& table) {
      for (auto& geometry : table.geometries) geometry.srid = srid;
    });
  }
  expect(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, [](auto& table) {
    for (auto& geometry : table.geometries) {
      geometry.family_mask = CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION;
      geometry.type_digest = *cugeo::geometry::cudf::detail::canonical_geometry_type_digest(
          geometry.family_mask, 1u, true, geometry.nullable, geometry.srid, false);
    }
  });
  expect(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH, [](auto& table) {
    for (auto& geometry : table.geometries) geometry.nullable = !geometry.nullable;
  });
  expect(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, [](auto&) {
    admission_fake.use_geometry_override = true;
    admission_fake.geometry_override = default_geometry_info();
    admission_fake.geometry_override.allocation_evidence = 0;
  });
  expect(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH, [](auto&) {
    admission_fake.use_geometry_override = true;
    admission_fake.geometry_override = default_geometry_info();
    admission_fake.geometry_override.allocation_evidence = 99;
  });
  expect(CUGEO_GEOMETRY_CUDF_SUCCESS, [](auto&) {
    admission_fake.use_geometry_override = true;
    admission_fake.geometry_override = default_geometry_info();
    admission_fake.geometry_override.kind = CUGEO_GEOMETRY_CUDA_REGION;
  });
  expect(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [](auto&) {
    admission_fake.use_geometry_override = true;
    admission_fake.geometry_override = default_geometry_info();
    admission_fake.geometry_override.kind = CUGEO_GEOMETRY_CUDA_REGION;
    admission_fake.geometry_override.family_mask = CUGEO_GEOMETRY_CUDA_FAMILY_POLYGON;
  });
  expect(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [](auto&) {
    admission_fake.use_geometry_override = true;
    admission_fake.geometry_override = default_geometry_info();
    admission_fake.geometry_override.kind = CUGEO_GEOMETRY_CUDA_ANY;
  });
  expect(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, [](auto&) {
    admission_fake.use_geometry_override = true;
    admission_fake.geometry_override = default_geometry_info();
    admission_fake.geometry_override.rows = 3;
  });
  expect(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, [](auto&) {
    admission_fake.use_geometry_override = true;
    admission_fake.geometry_override = default_geometry_info();
    admission_fake.geometry_override.axes_mask = 0;
  });
  expect(CUGEO_GEOMETRY_CUDF_STALE_DATA, [](auto&) {
    admission_fake.use_geometry_override = true;
    admission_fake.geometry_override = default_geometry_info();
    ++admission_fake.geometry_override.identity.lo;
  });
  expect(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [](auto&) {
    admission_fake.failure = Failure::geometry_contract;
  });
  expect(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, [](auto&) {
    admission_fake.failure = Failure::stream_context;
  });
  assert(admission_fake.geometry_infos == 2);

  expect(CUGEO_GEOMETRY_CUDF_PRODUCER_MISMATCH, [](auto& table) {
    for (auto& geometry : table.geometries) {
      geometry.cuda = claim(CUGEO_GEOMETRY_CUDF_PRODUCER_CUDA_EVENT, kProducerEvent, 60);
    }
  });
  assert(admission_fake.waits == 0 && admission_fake.event_creates == 0);

  // Empty geometries may report no observed family/axes evidence while their
  // copied schema remains authoritative and nonzero.
  reset_admission();
  auto empty = fixture(external_owner.pointer);
  empty.row_count = 0;
  for (auto& geometry : empty.geometries) geometry.row_count = 0;
  admission_fake.use_geometry_override = true;
  admission_fake.geometry_override = default_geometry_info();
  admission_fake.geometry_override.rows = 0;
  admission_fake.geometry_override.family_mask = 0;
  admission_fake.geometry_override.axes_mask = 0;
  auto empty_admission = cugeo::geometry::cudf::detail::admit_native_table(
      context_info(), *owner.pointer, empty, table_ops, spatial_ops);
  auto const empty_verified = empty_admission->verified_geometries();
  assert(empty_verified.size() == 2);
  assert(empty_verified[0].facts.observed_family_mask == 0);
  assert(empty_verified[0].facts.observed_axes == 0);
  assert(empty_verified[0].facts.normalized_family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
  assert(empty_verified[0].facts.normalized_axes == CUGEO_GEOMETRY_CUDF_AXES_XY);
  empty_admission.reset();
  assert_no_admission_resources(*owner.pointer);

  reset_admission();
  auto neutral = fixture(external_owner.pointer);
  neutral.geometries[0].type_digest.bytes[0] ^= 1;
  assert(admit_status(context_info(), *owner.pointer, neutral) ==
         CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
  assert_no_admission_resources(*owner.pointer);

  // Actual primitive plus identity is the dedup key. The same stream handle
  // with a distinct producer identity establishes a second bridge event.
  reset_admission();
  auto distinct = fixture(external_owner.pointer);
  distinct.columns[1].cuda.producer_identity = identity(51);
  auto distinct_admission = cugeo::geometry::cudf::detail::admit_native_table(
      context_info(), *owner.pointer, distinct, table_ops, spatial_ops);
  auto const evidence = distinct_admission->evidence();
  assert(evidence.unique_producers == 2 && evidence.private_events == 2);
  assert(admission_fake.stream_context_calls == 2 &&
         admission_fake.event_creates == 2 && admission_fake.waits == 2);
  distinct_admission.reset();
  assert_no_admission_resources(*owner.pointer);
}

void validation_lease_and_capacity_are_last() {
  reset_admission();
  ExternalOwner external_owner;
  ContextOwner no_input(0);
  auto table = fixture(external_owner.pointer);
  assert(admit_status(context_info(), *no_input.pointer, table) ==
         CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  assert(admission_fake.pointer_calls == 3);
  assert(admission_fake.geometry_infos == 2);
  assert(admission_fake.waits == 1);
  assert_no_admission_resources(*no_input.pointer);

  reset_admission();
  ContextOwner small_input(32);
  table = fixture(external_owner.pointer);
  assert(admit_status(context_info(), *small_input.pointer, table) ==
         CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
  assert(admission_fake.waits == 1);
  assert_no_admission_resources(*small_input.pointer);
}

void live_external_claim_conflict_is_transactional() {
  reset_admission();
  ContextOwner context;
  ExternalOwner first_owner;
  ExternalOwner second_owner;
  auto first_table = fixture(first_owner.pointer);
  auto first = cugeo::geometry::cudf::detail::admit_native_table(
      context_info(), *context.pointer, first_table, table_ops, spatial_ops);
  reset_admission();
  auto second_table = fixture(second_owner.pointer);
  assert(admit_status(context_info(), *context.pointer, second_table) ==
         CUGEO_GEOMETRY_CUDF_INVALID_IDENTITY);
  auto const memory = context.pointer->memory().telemetry();
  assert(memory.live_input_reservations == 1 &&
         memory.unique_external_input_allocations == 1);
  // The rejected admission retires all of its own native acquisitions while the
  // first admission and its independently retained owner remain alive.
  assert(admission_fake.event_creates == admission_fake.event_destroys);
  assert(admission_fake.geometry_retains == admission_fake.geometry_releases);
  first.reset();
  reset_admission();
  assert_no_admission_resources(*context.pointer);
}

void failed_release_scope_quarantines_provider_closure() {
  reset_admission();
  auto const callbacks_before = owner_callbacks;
  ContextOwner context;
  ExternalOwner external_owner;
  auto table = fixture(external_owner.pointer);
  auto admission = cugeo::geometry::cudf::detail::admit_native_table(
      context_info(), *context.pointer, table, table_ops, spatial_ops);
  assert(admission_fake.geometry_retains == 1 &&
         admission_fake.geometry_releases == 0);
  context_fake.reject_push = true;
  admission.reset();
  context_fake.reject_push = false;
  assert(context.pointer->pending_work_quarantined());
  assert(admission_fake.geometry_releases == 0);
  auto const memory = context.pointer->memory().telemetry();
  assert(memory.live_input_reservations == 1);
  assert(memory.unique_external_input_allocations == 1);
  // The caller still owns one reference; the quarantine keeps admission's
  // owner retain with the provider adapter lease, so the owner cannot run.
  assert(external_owner.pointer->reference_count_for_test() >= 2);
  assert(owner_callbacks == callbacks_before);
}

}

CUmemoryPool application_pool() {
  return reinterpret_cast<CUmemoryPool>(std::uintptr_t{0x600});
}

// An application allocator that hands out `next` without memory behind it.
struct FixedAllocator {
  std::uintptr_t next{};
};
cugeo_geometry_cudf_status fixed_allocate(void* state, std::uint64_t, std::uint64_t, std::uintptr_t,
                            void** out) {
  *out = reinterpret_cast<void*>(static_cast<FixedAllocator*>(state)->next);
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}
void fixed_deallocate(void*, void*, std::uint64_t, std::uint64_t, std::uintptr_t) {}

// With an application allocator the context admits by ownership: memory
// inside a live allocation it made through the allocator is its own, and
// charged at that allocation's extent, whatever pool or range the driver
// reports; memory outside one (before it, past its end, after its free) is
// foreign when the driver names another pool, and so is a span that runs
// from one recorded allocation into the next. The process pool is never the
// context's.
void application_allocator_ownership() {
  FixedAllocator fixed{0x1000};
  auto allocator = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_allocator);
  allocator.kind = CUGEO_GEOMETRY_CUDF_ALLOCATOR_DEVICE;
  allocator.user_data = &fixed;
  allocator.allocate = fixed_allocate;
  allocator.deallocate = fixed_deallocate;
  auto descriptor = context_descriptor(0x10000);
  descriptor.device_allocator = &allocator;
  ExternalOwner external_owner;
  ContextOwner owner{descriptor};
  assert(owner.pointer->admission_pool() == nullptr);
  auto resource = owner.pointer->device_memory().resource();
  ::cuda::stream_ref const stream{cudaStream_t{}};
  auto const admitted_extent = [&](CUmemoryPool pool) -> std::uint64_t {
    reset_admission();
    admission_fake.pooled = true;
    admission_fake.pool = pool;
    // The driver reports a range wider than the allocation, as for a
    // suballocation of a caller's pool.
    admission_fake.use_pointer_override = true;
    admission_fake.pointer_override = default_pointer(0x1000);
    admission_fake.pointer_override.allocation_base = 0x800;
    admission_fake.pointer_override.allocation_bytes = 0x10000;
    auto table = fixture(external_owner.pointer);
    std::uint64_t extent = 0;
    try {
      auto admission = cugeo::geometry::cudf::detail::admit_native_table(
          context_info(), *owner.pointer, table, table_ops, spatial_ops);
      extent = admission->evidence().external_device_bytes;
    } catch (StatusError const& error) {
      assert(error.status() == CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH);
    }
    assert_no_admission_resources(*owner.pointer);
    return extent;
  };
  for (auto const pool : {application_pool(), cugeo::geometry::cudf::test::fake::pool()}) {
    assert(admitted_extent(pool) == 0);
  }
  auto* whole = resource.allocate(stream, 0x100, 256);
  assert(reinterpret_cast<std::uintptr_t>(whole) == 0x1000);
  for (auto const pool : {application_pool(), cugeo::geometry::cudf::test::fake::pool()}) {
    assert(admitted_extent(pool) == 0x100);
  }
  resource.deallocate(stream, whole, 0x100, 256);
  for (auto const pool : {application_pool(), cugeo::geometry::cudf::test::fake::pool()}) {
    assert(admitted_extent(pool) == 0);
  }
  // The fixture's validity byte at 0x1030 lies past a 0x20-byte allocation.
  auto* short_allocation = resource.allocate(stream, 0x20, 256);
  assert(admitted_extent(application_pool()) == 0);
  resource.deallocate(stream, short_allocation, 0x20, 256);
  fixed.next = 0x1020;
  auto* late = resource.allocate(stream, 0x100, 256);
  assert(admitted_extent(application_pool()) == 0);
  resource.deallocate(stream, late, 0x100, 256);
  // A span that starts inside one allocation and runs into its neighbour in
  // the same slab is not owned, though both are recorded.
  fixed.next = 0x1000;
  auto* first = resource.allocate(stream, 0x20, 256);
  fixed.next = 0x1020;
  auto* neighbour = resource.allocate(stream, 0x100, 256);
  auto const& limit = owner.pointer->device_memory();
  assert(!limit.owned_allocation(0x1010, 0x20).has_value());
  auto const inside = limit.owned_allocation(0x1010, 0x10);
  assert(inside.has_value() && inside->base == 0x1000 && inside->bytes == 0x20);
  auto const next = limit.owned_allocation(0x1020, 0x10);
  assert(next.has_value() && next->base == 0x1020 && next->bytes == 0x100);
  resource.deallocate(stream, neighbour, 0x100, 256);
  resource.deallocate(stream, first, 0x20, 256);
  reset_admission();
}

int main() {
  application_allocator_ownership();
  success_and_lifetime();
  owner_dedup_rollback_reentrancy_and_transfer();
  acquisition_failures_roll_back();
  status_precedence_and_pointer_evidence();
  provider_geometry_and_producer_contracts();
  validation_lease_and_capacity_are_last();
  live_external_claim_conflict_is_transactional();
  assert(context_fake.primaries == 0 && context_fake.streams == 0 &&
         context_fake.events == 0 && context_fake.spatials == 0 &&
         context_fake.validation_blocks == 0 &&
         context_fake.stack.empty());
  failed_release_scope_quarantines_provider_closure();
}
