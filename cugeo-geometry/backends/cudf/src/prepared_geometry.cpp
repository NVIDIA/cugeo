// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Prepared geometry objects: the cugeo_geometry_cudf_prepared_geometry entry points, the
// retained state behind them and the context's registry of live objects (see
// prepared_geometry.hpp).

#include "prepared_geometry.hpp"

#include "api_boundary.hpp"
#include "context_core.hpp"
#include "identity.hpp"
#include "native_context_state.hpp"
#include "parquet_geoarrow.hpp"
#include "parquet_source.hpp"
#include "parquet_source_internal.hpp"
#include "process_identity.hpp"
#include "runtime_bridge.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cuda/api.hpp>

#include <algorithm>
#include <string_view>
#include <utility>

namespace cugeo::geometry::cudf::detail {

PreparedIndexLease::PreparedIndexLease(PreparedIndexLease&& other) noexcept
    : state_(std::move(other.state_)) {}

PreparedIndexLease& PreparedIndexLease::operator=(PreparedIndexLease&& other) noexcept {
  if (this != &other) {
    reset();
    state_ = std::move(other.state_);
  }
  return *this;
}

PreparedIndexLease::~PreparedIndexLease() { reset(); }

void PreparedIndexLease::reset() noexcept {
  if (state_ == nullptr) return;
  state_->end_lease();
  state_.reset();
}

PreparedGeometryState::PreparedGeometryState(cugeo_geometry_cudf_context* context, cugeo_geometry_cuda_geometry* geometry,
                                             cugeo_geometry_cudf_parquet_source* source,
                                             std::string field_name, cugeo_geometry_cudf_identity identity,
                                             cugeo_geometry_cudf_identity geometry_version, std::uint64_t rows,
                                             std::uint64_t geometry_bytes)
    : context_(context),
      geometry_(geometry),
      source_(source),
      field_name_(std::move(field_name)),
      identity_(identity),
      geometry_version_(geometry_version),
      rows_(rows),
      geometry_bytes_(geometry_bytes) {
  context_->retain();
  cugeo_geometry_cuda_geometry_retain(geometry_);
  if (source_ != nullptr) source_->retain();
}

PreparedGeometryState::~PreparedGeometryState() {
  if (index_ != nullptr) cugeo_geometry_cuda_index_release(index_);
  cugeo_geometry_cuda_geometry_release(geometry_);
  if (source_ != nullptr) source_->release();
  context_->release();
}

void PreparedGeometryState::check_source() const {
  if (source_ == nullptr) return;
  parquet_source_internal::require_unchanged(source_->dataset(), source_->metadata().paths);
}

PreparedGeometryState::Hit PreparedGeometryState::lease_index() {
  std::lock_guard const lock{mutex_};
  Hit hit;
  if (index_ == nullptr) return hit;
  cugeo_geometry_cuda_index_retain(index_);
  hit.index = index_;
  ++leases_;
  ++hits_;
  hit.lease = PreparedIndexLease{shared_from_this()};
  return hit;
}

PreparedIndexLease PreparedGeometryState::retain_index(cugeo_geometry_cuda_index* index) {
  std::lock_guard const lock{mutex_};
  if (index_ == nullptr) {
    cugeo_geometry_cuda_index_retain(index);
    index_ = index;
    ++preparations_;
  }
  if (index_ != index) return {};
  ++leases_;
  return PreparedIndexLease{shared_from_this()};
}

std::uint64_t PreparedGeometryState::index_bytes() const {
  if (index_ == nullptr) return 0;
  auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_index_info>();
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto const status = cugeo_geometry_cuda_index_get_info(index_, &info, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw_spatial_failure(status, diagnostic, "inspect the prepared geometry's retained index");
  }
  return info.retained_device_bytes;
}

std::uint64_t PreparedGeometryState::evict_index() {
  cugeo_geometry_cuda_index* released{};
  std::uint64_t bytes{};
  {
    std::lock_guard const lock{mutex_};
    if (index_ == nullptr || leases_ != 0) return 0;
    bytes = index_bytes();
    released = std::exchange(index_, nullptr);
    ++evictions_;
  }
  cugeo_geometry_cuda_index_release(released);
  return bytes;
}

void PreparedGeometryState::end_lease() noexcept {
  std::lock_guard const lock{mutex_};
  --leases_;
}

void PreparedGeometryState::info(cugeo_geometry_cudf_prepared_geometry_info& output) const {
  auto result = output;
  {
    std::lock_guard const lock{mutex_};
    result.index_device_bytes = index_bytes();
    result.index_retained = index_ != nullptr ? 1u : 0u;
    result.index_leases = leases_;
    result.index_preparations = preparations_;
    result.index_hits = hits_;
    result.index_evictions = evictions_;
  }
  result.identity = identity_;
  result.geometry_version = geometry_version_;
  result.row_count = rows_;
  result.file_count = source_ != nullptr ? source_->metadata().paths.size() : 0;
  result.geometry_device_bytes = geometry_bytes_;
  output = result;
}

void PreparedGeometryRegistry::add(std::shared_ptr<PreparedGeometryState> const& state) {
  std::lock_guard const lock{mutex_};
  std::erase_if(states_, [](auto const& entry) { return entry.expired(); });
  states_.push_back(state);
}

std::shared_ptr<PreparedGeometryState> PreparedGeometryRegistry::find(
    cugeo_geometry_cuda_geometry* geometry, cugeo_geometry_cudf_identity geometry_version, cugeo_geometry_cudf_identity owner,
    std::uint64_t rows) const {
  auto const same = [](cugeo_geometry_cudf_identity left, cugeo_geometry_cudf_identity right) {
    return left.hi == right.hi && left.lo == right.lo;
  };
  std::vector<std::weak_ptr<PreparedGeometryState>> candidates;
  {
    std::lock_guard const lock{mutex_};
    candidates = states_;
  }
  for (auto const& entry : candidates) {
    auto state = entry.lock();
    if (state != nullptr && after_upgrade_for_test_ != nullptr) {
      after_upgrade_for_test_(test_data_);
    }
    if (state != nullptr && state->geometry() == geometry &&
        same(state->geometry_version(), geometry_version) && same(state->identity(), owner) &&
        state->rows() == rows) {
      return state;
    }
  }
  return nullptr;
}

namespace {

bool process_usable(cugeo_geometry_cudf_context const* context) noexcept {
  return context != nullptr && context->creator_pid() == current_process_id();
}

bool usable(cugeo_geometry_cudf_prepared_geometry const* object) noexcept {
  return object != nullptr && object->creator_pid() == current_process_id();
}

}

cugeo_geometry_cudf_status runtime_prepared_geometry_create(cugeo_geometry_cudf_context* context,
                                              cugeo_geometry_cudf_prepared_geometry_desc const* descriptor,
                                              cugeo_geometry_cudf_prepared_geometry** output,
                                              cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!process_usable(context) || descriptor == nullptr || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry create");
    }
    require_header(*descriptor, "prepared geometry descriptor");
    if (!reserved_zero(descriptor->reserved, std::size(descriptor->reserved))) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry descriptor reserved");
    }
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (native == nullptr || native->spatial_context() == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_OPERATIONAL, "prepared geometry context");
    }
    if (descriptor->geometry == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry without geometry");
    }
    require_bytes(descriptor->field_name, CUGEO_GEOMETRY_CUDF_METADATA_NAME_BYTES,
                  descriptor->source != nullptr, "prepared geometry field name");
    if (descriptor->source == nullptr && descriptor->field_name.size != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry field name without a source");
    }
    auto* geometry = static_cast<cugeo_geometry_cuda_geometry*>(descriptor->geometry);
    auto info = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_geometry_info>();
    auto spatial_diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    if (cugeo_geometry_cuda_geometry_get_info(native->spatial_context(), geometry, &info,
                                &spatial_diagnostic) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "prepared geometry of another context");
    }
    std::string field_name;
    auto* source = descriptor->source;
    if (source != nullptr) {
      if (source->creator_pid() != current_process_id() || source->context() != context) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "prepared geometry source of another context");
      }
      field_name.assign(reinterpret_cast<char const*>(descriptor->field_name.data),
                        static_cast<std::size_t>(descriptor->field_name.size));
      auto const& columns = source->metadata().columns;
      auto const column = std::find_if(columns.begin(), columns.end(), [&](auto const& value) {
        return value.name == field_name;
      });
      if (column == columns.end() ||
          (column->source_type != CUGEO_GEOMETRY_CUDF_SOURCE_BINARY && !parquet_geoarrow_family(*column))) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry source column");
      }
      if (source->metadata().source_row_count != info.rows) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry source rows");
      }
      parquet_source_internal::require_unchanged(source->dataset(), source->metadata().paths);
    }
    auto state = std::make_shared<PreparedGeometryState>(
        context, geometry, source, std::move(field_name), next_identity(),
        cugeo_geometry_cudf_identity{info.identity.hi, info.identity.lo}, info.rows, info.owned_device_bytes);
    native->prepared_geometries().add(state);
    *output = allocate_object<cugeo_geometry_cudf_prepared_geometry>(context->memory_resource(),
                                                       std::move(state));
  });
}

void runtime_prepared_geometry_retain(cugeo_geometry_cudf_prepared_geometry* object) noexcept {
  if (usable(object)) object->retain();
}

void runtime_prepared_geometry_release(cugeo_geometry_cudf_prepared_geometry* object) noexcept {
  if (usable(object)) object->release();
}

cugeo_geometry_cudf_status runtime_prepared_geometry_get_info(cugeo_geometry_cudf_prepared_geometry* object,
                                                cugeo_geometry_cudf_prepared_geometry_info* output,
                                                cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!usable(object) || output == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry info");
    }
    object->state().info(*output);
  });
}

cugeo_geometry_cudf_status runtime_prepared_geometry_check_source(cugeo_geometry_cudf_prepared_geometry* object,
                                                    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!usable(object)) throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry check");
    object->state().check_source();
  });
}

cugeo_geometry_cudf_status runtime_prepared_geometry_evict_index(cugeo_geometry_cudf_prepared_geometry* object,
                                                   std::uint64_t* evicted_bytes,
                                                   cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!usable(object) || evicted_bytes == nullptr) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "prepared geometry eviction");
    }
    *evicted_bytes = object->state().evict_index();
  });
}

}

cugeo_geometry_cudf_prepared_geometry::cugeo_geometry_cudf_prepared_geometry(
    std::pmr::memory_resource* resource,
    std::shared_ptr<cugeo::geometry::cudf::detail::PreparedGeometryState> state)
    : RefCounted(resource),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()),
      state_(std::move(state)) {}

void cugeo_geometry_cudf_prepared_geometry::destroy() noexcept {
  // The state may hold the last reference to the context whose resource
  // holds this handle: release it only after the handle is gone.
  auto state = std::move(state_);
  cugeo::geometry::cudf::detail::destroy_object(this);
}
