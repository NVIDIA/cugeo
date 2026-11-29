// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cugeo_geometry_cuda_table_adapter.hpp"

#include "api_boundary.hpp"
#include "geometry_literal_contract.hpp"
#include "native_authority_data.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

bool digest_equal(cugeo_geometry_cudf_digest256 const& value,
                  std::array<std::uint8_t, 32> const& expected) noexcept {
  return std::memcmp(value.bytes, expected.data(), expected.size()) == 0;
}

using BorrowRowStates = cugeo_geometry_cuda_status (*)(
    cugeo_geometry_cuda_geometry*, CUstream, cugeo_geometry_cuda_cuda_geometry_row_state_view*, cugeo_geometry_cuda_device_lease**,
    cugeo_geometry_cuda_diagnostic*);
using ReleaseRowStates = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_device_lease*,
                                          cugeo_geometry_cuda_diagnostic*);
using FilterLiteralRegionIntersects = cugeo_geometry_cuda_status (*)(
    cugeo_geometry_cuda_context*, cugeo_geometry_cuda_geometry*, cugeo_geometry_cuda_geometry*,
    cugeo_geometry_cuda_literal_region_intersects_request const*, cugeo_geometry_cuda_result**, cugeo_geometry_cuda_stats*,
    cugeo_geometry_cuda_diagnostic*);
using BorrowResult = cugeo_geometry_cuda_status (*)(cugeo_geometry_cuda_result*, CUstream,
                                      cugeo_geometry_cuda_cuda_result_view*,
                                      cugeo_geometry_cuda_device_lease**, cugeo_geometry_cuda_diagnostic*);
using ReleaseResult = void (*)(cugeo_geometry_cuda_result*);

struct RowStateEntries final {
  BorrowRowStates borrow{};
  ReleaseRowStates release{};
  FilterLiteralRegionIntersects filter_literal_region_intersects{};
  BorrowResult borrow_result{};
  ReleaseResult release_result{};
};

CugeoGeometryCudaImageIdentity image_identity(void* address) noexcept {
  Dl_info identity{};
  if (address == nullptr || dladdr(address, &identity) == 0 ||
      identity.dli_fbase == nullptr || identity.dli_fname == nullptr) {
    return {};
  }
  return {identity.dli_fbase, identity.dli_fname};
}

RowStateEntries row_state_entries() noexcept {
  static auto const entry = [] {
    // Resolve from the exact CugeoGeometryCuda image already selected by this
    // cugeo-geometry-cudf link, not from an interposable process-global symbol.
    auto anchor_function = &cugeo_geometry_cuda_geometry_get_info;
    void* anchor{};
    static_assert(sizeof(anchor) == sizeof(anchor_function));
    std::memcpy(&anchor, &anchor_function, sizeof(anchor));
    Dl_info identity{};
    if (dladdr(anchor, &identity) == 0 || identity.dli_fname == nullptr) {
      return RowStateEntries{};
    }
    auto* module = dlopen(identity.dli_fname,
                          RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (module == nullptr) return RowStateEntries{};
    auto* borrow_address = dlsym(
        module, "cugeo_geometry_cuda_geometry_borrow_row_states_device");
    auto* release_address = dlsym(module, "cugeo_geometry_cuda_device_lease_release");
    if (!cugeo_geometry_cuda_symbols_share_image(
            image_identity(anchor), image_identity(borrow_address),
            image_identity(release_address))) {
      return RowStateEntries{};
    }
    auto* filter_address =
        dlsym(module, "cugeo_geometry_cuda_filter_literal_region_intersects");
    auto* borrow_result_address = dlsym(module, "cugeo_geometry_cuda_result_borrow_device");
    auto* release_result_address = dlsym(module, "cugeo_geometry_cuda_result_release");
    auto const anchor_identity = image_identity(anchor);
    if (filter_address != nullptr &&
        (image_identity(filter_address).base != anchor_identity.base ||
         image_identity(filter_address).path != anchor_identity.path)) {
      filter_address = nullptr;
    }
    if (borrow_result_address != nullptr &&
        (image_identity(borrow_result_address).base != anchor_identity.base ||
         image_identity(borrow_result_address).path != anchor_identity.path)) {
      borrow_result_address = nullptr;
    }
    if (release_result_address != nullptr &&
        (image_identity(release_result_address).base != anchor_identity.base ||
         image_identity(release_result_address).path != anchor_identity.path)) {
      release_result_address = nullptr;
    }
    RowStateEntries result{};
    static_assert(sizeof(result.borrow) == sizeof(borrow_address));
    static_assert(sizeof(result.release) == sizeof(release_address));
    std::memcpy(&result.borrow, &borrow_address, sizeof(result.borrow));
    std::memcpy(&result.release, &release_address, sizeof(result.release));
    std::memcpy(&result.filter_literal_region_intersects, &filter_address,
                sizeof(result.filter_literal_region_intersects));
    std::memcpy(&result.borrow_result, &borrow_result_address,
                sizeof(result.borrow_result));
    std::memcpy(&result.release_result, &release_result_address,
                sizeof(result.release_result));
    return result;
  }();
  return entry;
}

void real_retain(void* geometry) noexcept {
  cugeo_geometry_cuda_geometry_retain(static_cast<cugeo_geometry_cuda_geometry*>(geometry));
}

void real_release(void* geometry) noexcept {
  cugeo_geometry_cuda_geometry_release(static_cast<cugeo_geometry_cuda_geometry*>(geometry));
}

cugeo_geometry_cudf_status real_inspect(
    void* context, void* geometry,
    CugeoGeometryCudaGeometryObservation* output) noexcept {
  if (output == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  cugeo_geometry_cuda_geometry_info info = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_info);
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  if (auto const status = cugeo_geometry_cuda_geometry_get_info(static_cast<cugeo_geometry_cuda_context*>(context),
                                                  static_cast<cugeo_geometry_cuda_geometry*>(geometry), &info,
                                                  &diagnostic);
      status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    return map_spatial_status(status);
  }
  if (info.struct_size != sizeof(info)) {
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  for (auto word : info.reserved) {
    if (word != 0) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  *output = {info.provider,
             info.profile,
             info.kind,
             info.rows,
             info.family_mask,
             info.axes_mask,
             info.allocation_evidence,
             {info.identity.hi, info.identity.lo},
             info.identity.assurance_hi,
             info.identity.assurance_lo,
             info.identity.assurance,
             info.identity.srid,
             info.identity.srid_mode};
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status real_borrow_row_states(
    void* geometry, CUstream consumer, GeometryRowStateView* output,
    void** lease_output) noexcept {
  if (geometry == nullptr || output == nullptr || lease_output == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  *lease_output = nullptr;
  auto const entries = row_state_entries();
  if (entries.borrow == nullptr || entries.release == nullptr) {
    return CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH;
  }
  cugeo_geometry_cuda_cuda_geometry_row_state_view view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
  cugeo_geometry_cuda_device_lease* lease{};
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto const status = entries.borrow(static_cast<cugeo_geometry_cuda_geometry*>(geometry), consumer, &view,
                                     &lease, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    // Surface any contract-violating publication to the provider-neutral
    // rollback layer so release failure can poison/quarantine its owner.
    *lease_output = lease;
    return map_spatial_status(status);
  }
  if (lease == nullptr || view.struct_size != sizeof(view) ||
      view.reserved0 != 0 ||
      view.reserved1 != 0 ||
      std::any_of(std::begin(view.reserved), std::end(view.reserved),
                  [](auto word) { return word != 0; })) {
    *lease_output = lease;
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  *output = {view.kind,       view.provider,      view.encoding,
             view.length,     view.bytes,         view.states,
             view.cuda_context, view.device_ordinal};
  *lease_output = lease;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

cugeo_geometry_cudf_status real_release_row_states(void* lease) noexcept {
  if (lease == nullptr) return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto const entries = row_state_entries();
  if (entries.release == nullptr) return CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH;
  auto const status = entries.release(static_cast<cugeo_geometry_cuda_device_lease*>(lease), &diagnostic);
  return status == CUGEO_GEOMETRY_CUDA_SUCCESS ? CUGEO_GEOMETRY_CUDF_SUCCESS : map_spatial_status(status);
}

cugeo_geometry_cudf_status real_filter_literal_region_intersects(
    void* context, void* literal, void* rows, std::uint64_t literal_row,
    std::uint64_t first_row, std::uint64_t row_count, CUstream consumer,
    LiteralRegionIntersectsMaskView* output, void** lease_output) noexcept {
  if (context == nullptr || literal == nullptr || rows == nullptr ||
      consumer == nullptr || output == nullptr || lease_output == nullptr) {
    return CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT;
  }
  *lease_output = nullptr;
  auto const entries = row_state_entries();
  if (entries.filter_literal_region_intersects == nullptr ||
      entries.borrow_result == nullptr || entries.release_result == nullptr ||
      entries.release == nullptr) {
    return CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH;
  }
  cugeo_geometry_cuda_literal_region_intersects_request request =
      CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_literal_region_intersects_request);
  request.literal_row = literal_row;
  request.first_row = first_row;
  request.row_count = row_count;
  cugeo_geometry_cuda_result* result{};
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto status = entries.filter_literal_region_intersects(
      static_cast<cugeo_geometry_cuda_context*>(context),
      static_cast<cugeo_geometry_cuda_geometry*>(literal), static_cast<cugeo_geometry_cuda_geometry*>(rows),
      &request, &result, nullptr, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    if (result != nullptr) entries.release_result(result);
    return map_spatial_status(status);
  }
  if (result == nullptr) return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;

  cugeo_geometry_cuda_cuda_result_view view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_result_view);
  cugeo_geometry_cuda_device_lease* lease{};
  status = entries.borrow_result(result, consumer, &view, &lease, &diagnostic);
  entries.release_result(result);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    *lease_output = lease;
    return map_spatial_status(status);
  }
  if (lease == nullptr || view.struct_size != sizeof(view) ||
      view.kind != CUGEO_GEOMETRY_CUDA_RESULT_BOOLEANS ||
      view.provider != CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP || view.length != row_count ||
      view.capacity < view.length ||
      (view.length != 0 && (view.values == nullptr || view.validity == nullptr)) ||
      view.counts != nullptr || view.reserved0 != 0 ||
      std::any_of(std::begin(view.reserved), std::end(view.reserved),
                  [](auto word) { return word != 0; })) {
    *lease_output = lease;
    return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  *output = {view.length, static_cast<std::uint8_t const*>(view.values),
             view.validity, view.cuda_context, view.device_ordinal};
  *lease_output = lease;
  return CUGEO_GEOMETRY_CUDF_SUCCESS;
}

CugeoGeometryCudaAdapterOps const kRealCugeoGeometryCudaAdapterOps{
    real_retain, real_release, real_inspect, real_borrow_row_states,
    real_release_row_states, real_filter_literal_region_intersects};

std::uint32_t expected_kind(std::uint32_t family_mask) {
  if (family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT) return CUGEO_GEOMETRY_CUDA_POINT;
  // Points beside region families take the region layout (family 1 rows).
  constexpr auto regions = CUGEO_GEOMETRY_CUDF_FAMILY_POINT | kCugeoGeometryCudaRegionFamilies;
  if (family_mask != 0 && (family_mask & ~regions) == 0) return CUGEO_GEOMETRY_CUDA_REGION;
  throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                    "CugeoGeometryCuda geometry family is not selected");
}

bool matches_kind(std::uint32_t kind, std::uint32_t families) {
  return kind == expected_kind(families) ||
         (kind == CUGEO_GEOMETRY_CUDA_REGION && families == CUGEO_GEOMETRY_CUDF_FAMILY_POINT);
}

void require_selected_provider(GeometryPreflight const& geometry) {
  auto const& sdk = generated::cuda_sdk_identity();
  if (!digest_equal(geometry.provider_identity, sdk.component_digest)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, "geometry provider authority");
  }
  if (!digest_equal(geometry.qualification_identity, sdk.qualification_digest)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "geometry qualification authority");
  }
  if (
      geometry.provider_object_kind != CUGEO_GEOMETRY_CUDF_PROVIDER_OBJECT_GEOMETRY ||
      geometry.provider_object_version != 1) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "CugeoGeometryCuda provider object ABI");
  }
}

struct NormalizedGeometryFacts final {
  std::uint32_t family_mask{};
  std::uint32_t axes{};
  bool unknown_crs{};
};

NormalizedGeometryFacts normalized_facts(GeometryPreflight const& geometry) {
  if (!spatial_logical_type(geometry.logical_type) ||
      geometry.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR ||
      geometry_axes_mask(geometry.axes) == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      "geometry descriptor differs from its type");
  }
  constexpr auto transport_families =
      CUGEO_GEOMETRY_CUDF_FAMILY_POINT | kCugeoGeometryCudaRegionFamilies | CUGEO_GEOMETRY_CUDF_FAMILY_GEOMETRYCOLLECTION;
  auto const type = supported_input_geometry_type(geometry.type_digest, geometry.srid, transport_families,
      geometry.logical_type, geometry_axes_mask(geometry.axes));
  if (!type.has_value()) {
    throw StatusError(
        bounded_input_geometry_facts(geometry.family_mask, geometry.axes, geometry.srid, transport_families)
            ? CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH
            : CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
        "geometry type does not match its axes and CRS");
  }
  if (geometry.family_mask != type->family_mask) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      "geometry descriptor differs from its type");
  }
  if (type->nullable != geometry.nullable) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_NULLABILITY_MISMATCH,
                      "geometry nullability differs from its type");
  }
  return {type->family_mask, geometry.axes, type->unknown_crs};
}

class CugeoGeometryCudaGeometryLease final : public GeometryAdapterLease {
 public:
  explicit CugeoGeometryCudaGeometryLease(CugeoGeometryCudaAdapterOps const& ops) noexcept
      : ops_(&ops) {}
  ~CugeoGeometryCudaGeometryLease() noexcept override {
    for (auto* geometry : geometries_) ops_->release(geometry);
  }
  [[nodiscard]] std::size_t retained_object_count() const noexcept override {
    return geometries_.size();
  }

  void retain(void* geometry) {
    ops_->retain(geometry);
    try {
      geometries_.push_back(geometry);
    } catch (...) {
      ops_->release(geometry);
      throw;
    }
  }

 private:
  CugeoGeometryCudaAdapterOps const* ops_{};
  std::vector<void*> geometries_;
};

CugeoGeometryCudaGeometryObservation inspect(
    void* child_context, void* handle, GeometryPreflight const& geometry,
    NormalizedGeometryFacts normalized, CugeoGeometryCudaAdapterOps const& ops) {
  if (child_context == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH,
                      "context has no CugeoGeometryCuda child");
  }
  CugeoGeometryCudaGeometryObservation info{};
  auto const status = ops.inspect(child_context, handle, &info);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    throw StatusError(status, "inspect CugeoGeometryCuda geometry");
  }
  if (info.provider != CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP ||
      info.profile != CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH,
                      "CugeoGeometryCuda geometry provider/profile");
  }
  // Every CugeoGeometryCuda geometry owns its storage: the provider's own pages,
  // or the application allocator's allocations in host-allocator mode.
  if (info.allocation_evidence != CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_PHYSICAL_PIN &&
      info.allocation_evidence != CUGEO_GEOMETRY_CUDA_GEOMETRY_ALLOCATION_HOST_ALLOCATOR) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_RESIDENCY_MISMATCH,
                      "CugeoGeometryCuda geometry allocation evidence");
  }
  if (info.kind != CUGEO_GEOMETRY_CUDA_WKB && !matches_kind(info.kind, normalized.family_mask)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "CugeoGeometryCuda geometry kind");
  }
  if (info.rows != geometry.row_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH, "CugeoGeometryCuda geometry rows");
  }
  auto const expected_axes_mask = geometry_axes_mask(normalized.axes);
  if (info.kind == CUGEO_GEOMETRY_CUDA_WKB) {
    if ((info.family_mask & ~normalized.family_mask) != 0 || (info.axes_mask & ~expected_axes_mask) != 0 ||
        (info.rows != 0 && info.axes_mask == 0)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH, "WKB geometry root evidence differs from type");
    }
  } else if (info.rows == 0) {
    if ((info.family_mask != 0 && info.family_mask != normalized.family_mask) ||
        (info.axes_mask & ~expected_axes_mask) != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "empty CugeoGeometryCuda geometry schema evidence");
    }
  } else if (info.family_mask != normalized.family_mask || (info.axes_mask == 0 || (info.axes_mask & ~expected_axes_mask) != 0)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                      "CugeoGeometryCuda geometry family/axes evidence");
  }
  if (info.identity.hi != geometry.geometry_version.hi ||
      info.identity.lo != geometry.geometry_version.lo ||
      info.assurance > CUGEO_GEOMETRY_CUDA_ASSURANCE_INVALID ||
      (info.assurance == CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID &&
       (info.assurance_hi != info.identity.hi ||
        info.assurance_lo != info.identity.lo)) ||
      info.srid != geometry.srid || info.srid_mode>CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE ||
      (info.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE && (info.srid!=0 || !normalized.unknown_crs))) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_STALE_DATA,
                      "CugeoGeometryCuda geometry identity/SRID evidence");
  }
  return info;
}

}

bool cugeo_geometry_cuda_symbols_share_image(
    CugeoGeometryCudaImageIdentity anchor, CugeoGeometryCudaImageIdentity borrow,
    CugeoGeometryCudaImageIdentity release) noexcept {
  return anchor.base != nullptr && borrow.base == anchor.base &&
         release.base == anchor.base && !anchor.path.empty() &&
         borrow.path == anchor.path && release.path == anchor.path;
}

GeometryRowStateLease::GeometryRowStateLease(
    CugeoGeometryCudaAdapterOps const& ops, void* token,
    GeometryLeaseFailureCallback on_failure, void* failure_state) noexcept
    : release_(ops.release_row_states), token_(token), on_failure_(on_failure),
      failure_state_(failure_state) {}

cugeo_geometry_cudf_status GeometryRowStateLease::release() noexcept {
  if (token_ == nullptr) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (release_ == nullptr) {
    if (on_failure_ != nullptr) on_failure_(failure_state_);
    return CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH;
  }
  auto const status = release_(token_);
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) {
    token_ = nullptr;
  } else if (on_failure_ != nullptr) {
    on_failure_(failure_state_);
  }
  return status;
}

GeometryRowStateLease::~GeometryRowStateLease() noexcept {
  // Losing the opaque pointer after a failed retry intentionally leaves the
  // provider lease live for process lifetime. The failure callback poisons the
  // containing native context before this fail-closed abandonment.
  (void)release();
}

LiteralRegionIntersectsMaskLease::LiteralRegionIntersectsMaskLease(
    CugeoGeometryCudaAdapterOps const& ops, void* token,
    GeometryLeaseFailureCallback on_failure, void* failure_state) noexcept
    : release_(ops.release_row_states),
      token_(token),
      on_failure_(on_failure),
      failure_state_(failure_state) {}

cugeo_geometry_cudf_status LiteralRegionIntersectsMaskLease::release() noexcept {
  if (token_ == nullptr) return CUGEO_GEOMETRY_CUDF_SUCCESS;
  if (release_ == nullptr) {
    if (on_failure_ != nullptr) on_failure_(failure_state_);
    return CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH;
  }
  auto const status = release_(token_);
  if (status == CUGEO_GEOMETRY_CUDF_SUCCESS) token_ = nullptr;
  else if (on_failure_ != nullptr) on_failure_(failure_state_);
  return status;
}

LiteralRegionIntersectsMaskLease::~LiteralRegionIntersectsMaskLease() noexcept {
  // A failed release intentionally leaves the opaque provider lease live; it
  // must not be freed through a mismatched image or while a consumer is active.
  (void)release();
}

GeometryRowStateBorrow borrow_geometry_row_states(
    VerifiedGeometryFacts const& facts, std::uintptr_t provider_token,
    CUcontext expected_context, std::int32_t expected_device,
    CUstream consumer_stream, CugeoGeometryCudaAdapterOps const& ops,
    GeometryLeaseFailureCallback on_release_failure, void* failure_state,
    GeometryLeaseAllocationCheckpoint allocation_checkpoint,
    void* allocation_state) {
  if (provider_token == 0 || expected_context == nullptr ||
      expected_device < 0 || consumer_stream == nullptr ||
      ops.borrow_row_states == nullptr || ops.release_row_states == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "geometry row-state borrow input");
  }
  if (facts.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
      facts.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR ||
      (facts.normalized_family_mask != CUGEO_GEOMETRY_CUDF_FAMILY_POINT &&
       facts.normalized_family_mask != CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON) ||
      facts.normalized_axes != CUGEO_GEOMETRY_CUDF_AXES_XY) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "unsupported IsNull geometry operand");
  }

  // Allocate the only fallible host owner before asking the provider to publish
  // a raw lease. Once borrow begins, every exit is guarded by this wrapper.
  if (allocation_checkpoint != nullptr &&
      !allocation_checkpoint(allocation_state)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED,
                      "geometry row-state lease allocation");
  }
  auto lease = std::unique_ptr<GeometryRowStateLease>(
      new GeometryRowStateLease(ops, nullptr, on_release_failure,
                                failure_state));
  GeometryRowStateView view{};
  void* token{};
  auto const status = ops.borrow_row_states(
      reinterpret_cast<void*>(provider_token), consumer_stream, &view, &token);
  lease->adopt(token);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    if (token != nullptr) {
      if (lease->release() != CUGEO_GEOMETRY_CUDF_SUCCESS) {
        (void)lease.release();
      }
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "geometry row-state failure published lease");
    }
    throw StatusError(status, "borrow geometry row states");
  }
  if (token == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "geometry row-state missing lease");
  }
  auto const coherent = matches_kind(view.kind, facts.normalized_family_mask) &&
                        view.provider == CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP &&
                        view.encoding == kGeometryRowStateEncodingU8 && view.length == facts.rows &&
                        view.bytes == facts.rows && ((facts.rows == 0) == (view.states == nullptr)) &&
                        view.cuda_context == expected_context && view.device_ordinal == expected_device;
  if (!coherent) {
    auto const release_status = lease->release();
    if (release_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      // Keep the wrapper itself live so a failed provider release cannot lose
      // the only retry token during reconciliation rollback.
      (void)lease.release();
      throw StatusError(release_status,
                        "release rejected geometry row-state view");
    }
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "geometry row-state metadata reconciliation");
  }
  return {view, std::move(lease)};
}

LiteralRegionIntersectsMaskBorrow filter_literal_region_intersects(
    VerifiedGeometryField const& literal, VerifiedGeometryField const& rows,
    void* child_context, std::uint64_t literal_row, std::uint64_t first_row,
    std::uint64_t row_count, CUcontext expected_context,
    std::int32_t expected_device, CUstream consumer_stream,
    CugeoGeometryCudaAdapterOps const& ops,
    GeometryLeaseFailureCallback on_release_failure, void* failure_state) {
  constexpr auto region_families =
      CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON | CUGEO_GEOMETRY_CUDF_FAMILY_MULTIPOLYGON;
  auto const& left = literal.facts;
  auto const& right = rows.facts;
  if (child_context == nullptr || literal.borrowed_provider_token == 0 ||
      rows.borrowed_provider_token == 0 || expected_context == nullptr ||
      expected_device < 0 || consumer_stream == nullptr ||
      ops.filter_literal_region_intersects == nullptr ||
      ops.release_row_states == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "literal region Intersects bridge input");
  }
  if (left.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
      right.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY ||
      left.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR ||
      right.layout != CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR ||
      left.normalized_family_mask != CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON ||
      right.normalized_family_mask == 0 ||
      (right.normalized_family_mask & ~region_families) != 0 ||
      left.normalized_axes != CUGEO_GEOMETRY_CUDF_AXES_XY ||
      right.normalized_axes != CUGEO_GEOMETRY_CUDF_AXES_XY) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "literal region Intersects type contract");
  }
  if (literal_row >= left.rows || first_row > right.rows ||
      row_count > right.rows - first_row) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                      "literal region Intersects row domain");
  }

  // Allocate the only fallible owner before asking the provider to publish a
  // raw lease token.
  auto lease = std::unique_ptr<LiteralRegionIntersectsMaskLease>(
      new LiteralRegionIntersectsMaskLease(
          ops, nullptr, on_release_failure, failure_state));
  LiteralRegionIntersectsMaskView view{};
  void* token{};
  auto const status = ops.filter_literal_region_intersects(
      child_context,
      reinterpret_cast<void*>(literal.borrowed_provider_token),
      reinterpret_cast<void*>(rows.borrowed_provider_token), literal_row,
      first_row, row_count, consumer_stream, &view, &token);
  lease->adopt(token);
  if (status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
    if (token != nullptr && lease->release() != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      (void)lease.release();
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "literal region Intersects failure published lease");
    }
    throw StatusError(status, "filter literal region Intersects");
  }
  if (token == nullptr || view.length != row_count ||
      (view.length != 0 && (view.values == nullptr || view.validity == nullptr)) ||
      view.cuda_context != expected_context ||
      view.device_ordinal != expected_device) {
    auto const release_status = lease->release();
    if (release_status != CUGEO_GEOMETRY_CUDF_SUCCESS) {
      (void)lease.release();
      throw StatusError(release_status,
                        "release rejected literal region Intersects mask");
    }
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                      "literal region Intersects mask reconciliation");
  }
  return {view, std::move(lease)};
}

VerifiedGeometrySet verify_cugeo_geometry_cuda_geometries(
    void* child_context, TablePreflight const& table,
    CugeoGeometryCudaAdapterOps const& ops, std::pmr::memory_resource* resource) {
  if (resource == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "geometry verification memory resource");
  }
  VerifiedGeometrySet result(resource);
  result.fields.reserve(table.geometries.size());
  if (table.geometries.empty()) return result;

  struct Selected final {
    void* handle{};
    NormalizedGeometryFacts normalized{};
  };
  std::vector<Selected> selected;
  selected.reserve(table.geometries.size());
  std::vector<void*> unique;
  unique.reserve(table.geometries.size());
  for (auto const& geometry : table.geometries) {
    require_selected_provider(geometry);
    auto* handle = reinterpret_cast<void*>(geometry.provider_object_handle);
    if (handle == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "null CugeoGeometryCuda geometry object");
    }
    selected.push_back({handle, normalized_facts(geometry)});
    unique.push_back(handle);
  }
  std::sort(unique.begin(), unique.end(), std::less<void*>{});
  unique.erase(std::unique(unique.begin(), unique.end()), unique.end());

  auto lease = std::make_unique<CugeoGeometryCudaGeometryLease>(ops);
  for (auto* handle : unique) lease->retain(handle);

  for (std::size_t ordinal = 0; ordinal < table.geometries.size(); ++ordinal) {
    auto const& geometry = table.geometries[ordinal];
    auto const& choice = selected[ordinal];
    auto const info = inspect(child_context, choice.handle, geometry,
                              choice.normalized, ops);
    auto const observed_axes =
        info.axes_mask == 0 ? std::uint32_t{} : choice.normalized.axes;
    result.fields.push_back(
        {{ordinal,
         geometry.field_id,
         geometry.logical_type,
         geometry.nullable,
         geometry.layout,
         geometry.type_digest,
         info.family_mask,
         observed_axes,
         choice.normalized.family_mask,
         choice.normalized.axes,
         geometry.srid,
         info.rows,
         geometry.provider_object_kind,
         geometry.provider_object_version,
         geometry.provider_identity,
         geometry.qualification_identity,
         geometry.geometry_version,
         geometry.geometry_owner,
         geometry.row_domain_version,
         geometry.row_domain_owner,
         geometry.storage_owner_handle,
         info.srid_mode==CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE},
         reinterpret_cast<std::uintptr_t>(choice.handle)});
  }
  result.lease = std::move(lease);
  return result;
}

CugeoGeometryCudaAdapterOps const& real_cugeo_geometry_cuda_adapter_ops() noexcept {
  return kRealCugeoGeometryCudaAdapterOps;
}

}
