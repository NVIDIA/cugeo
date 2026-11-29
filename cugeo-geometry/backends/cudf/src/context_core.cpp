// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "context_core.hpp"

#include "api_boundary.hpp"
#include "process_identity.hpp"

#include <cstring>

cugeo_geometry_cudf_context::cugeo_geometry_cudf_context(std::pmr::memory_resource* resource,
                             cugeo_geometry_cudf_digest256 backend)
    : RefCounted(resource), backend_(backend),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()) {}

cugeo_geometry_cudf_context::cugeo_geometry_cudf_context(std::pmr::memory_resource* resource,
                             cugeo_geometry_cudf_context_info info,
                             void* native_state,
                             cugeo_geometry_cudf_native_state_destroy_fn native_state_destroy)
    : RefCounted(resource),
      backend_(info.complete_backend_digest),
      info_(info),
      creator_pid_(info.process_id),
      native_state_(native_state),
      native_state_destroy_(native_state_destroy) {
  if (native_state_ == nullptr || native_state_destroy_ == nullptr || creator_pid_ == 0 ||
      !cugeo::geometry::cudf::detail::digest_nonzero(backend_)) {
    throw cugeo::geometry::cudf::detail::StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                                             "invalid native context state");
  }
}

void cugeo_geometry_cudf_context::destroy() noexcept {
  if (native_state_ != nullptr) {
    native_state_destroy_(native_state_);
    native_state_ = nullptr;
  }
  cugeo::geometry::cudf::detail::destroy_object(this);
}

namespace cugeo::geometry::cudf::detail {

bool digest_equal(cugeo_geometry_cudf_digest256 const& left, cugeo_geometry_cudf_digest256 const& right) noexcept {
  return std::memcmp(left.bytes, right.bytes, sizeof(left.bytes)) == 0;
}

cugeo_geometry_cudf_context* create_test_context(cugeo_geometry_cudf_digest256 backend,
                                   std::pmr::memory_resource* resource) {
  if (!digest_nonzero(backend)) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, "test backend digest");
  }
  return allocate_object<cugeo_geometry_cudf_context>(resource, backend);
}

}
