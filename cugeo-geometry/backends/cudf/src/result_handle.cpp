// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "result_handle.hpp"

#include "api_boundary.hpp"
#include "process_identity.hpp"

#include <utility>

cugeo_geometry_cudf_result::cugeo_geometry_cudf_result(
    std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
    std::unique_ptr<cugeo::geometry::cudf::detail::NativeResultState> state)
    : RefCounted(resource), context_(context),
      creator_pid_(context == nullptr ? 0 : context->creator_pid()),
      state_(std::move(state)) {
  if (context_ == nullptr || state_ == nullptr) {
    throw cugeo::geometry::cudf::detail::StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                                             "result handle state");
  }
  context_->retain();
}

void cugeo_geometry_cudf_result::destroy() noexcept {
  auto* retained_context = context_;
  auto* object_resource = resource();
  this->~cugeo_geometry_cudf_result();
  object_resource->deallocate(this, sizeof(cugeo_geometry_cudf_result), alignof(cugeo_geometry_cudf_result));
  retained_context->release();
}

namespace cugeo::geometry::cudf::detail {

cugeo_geometry_cudf_result* create_result_handle(
    cugeo_geometry_cudf_context* context, std::unique_ptr<NativeResultState> state,
    std::pmr::memory_resource* resource) {
  if (context == nullptr || state == nullptr || resource == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "result handle construction");
  }
  return allocate_object<cugeo_geometry_cudf_result>(resource, context, std::move(state));
}

void retain_result(cugeo_geometry_cudf_result* result) noexcept {
  if (result != nullptr && result->creator_pid() == current_process_id()) {
    result->retain();
  }
}

void release_result(cugeo_geometry_cudf_result* result) noexcept {
  if (result != nullptr && result->creator_pid() == current_process_id()) {
    result->release();
  }
}

}
