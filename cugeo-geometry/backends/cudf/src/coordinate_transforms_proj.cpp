// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The coordinate transformation of an image built with
// CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ, through cudf-interop's cugeo-proj operations.

#include "coordinate_transforms.hpp"

#include "api_boundary.hpp"

#include <cugeo/proj/proj.h>
#include <cugeo/geometry/cudf_interop/runtime/coordinate_operation.hpp>

namespace cugeo::geometry::cudf::detail {
namespace {

static_assert(kProjRowOk == CUGEO_PROJ_ROW_OK);
static_assert(kProjRowNullInput == CUGEO_PROJ_ROW_NULL_INPUT);
static_assert(kProjRowInvalidInput == CUGEO_PROJ_ROW_INVALID_INPUT);
static_assert(kProjRowOutOfDomain == CUGEO_PROJ_ROW_OUT_OF_DOMAIN);
static_assert(kProjRowNumericalFailure == CUGEO_PROJ_ROW_NUMERICAL_FAILURE);
static_assert(kProjFailureNone == CUGEO_PROJ_ROW_FAILURE_NONE);
static_assert(kProjFailureInvalidInput == CUGEO_PROJ_ROW_FAILURE_INVALID_INPUT);
static_assert(kProjFailureOperationDomain == CUGEO_PROJ_ROW_FAILURE_OUTSIDE_OPERATION_DOMAIN);
static_assert(kProjFailureOutsideGrid == CUGEO_PROJ_ROW_FAILURE_OUTSIDE_GRID);
static_assert(kProjFailureGridNodata == CUGEO_PROJ_ROW_FAILURE_GRID_NODATA);
static_assert(kProjFailureNumerical == CUGEO_PROJ_ROW_FAILURE_NUMERICAL);
static_assert(kProjFailureImplementationLimits ==
              CUGEO_PROJ_ROW_FAILURE_OUTSIDE_IMPLEMENTATION_LIMITS);

// The cugeo_geometry_cudf_status of a failed cugeo-proj call. A valid request cugeo-proj
// does not execute is a missing capability; an explicit preparation cap is a
// resource limit; exhausted device memory is an allocation failure.
// PROJ_ERROR, CUDA_ERROR and INTERNAL_ERROR do not establish exhaustion.
// A malformed call is this backend's defect.
constexpr cugeo_geometry_cudf_status proj_status(std::uint32_t code) noexcept {
  switch (static_cast<cugeo_proj_error_code>(code)) {
    case CUGEO_PROJ_UNSUPPORTED:
    case CUGEO_PROJ_INVALID_CRS:
    case CUGEO_PROJ_MISSING_RESOURCE:
    case CUGEO_PROJ_PROJ_VERSION_REQUIRED:
    case CUGEO_PROJ_CUDA_UNAVAILABLE:
      return CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE;
    case CUGEO_PROJ_OUT_OF_MEMORY:
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    case CUGEO_PROJ_RESOURCE_LIMIT:
      return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    case CUGEO_PROJ_SUCCESS:
    case CUGEO_PROJ_INVALID_ARGUMENT:
    case CUGEO_PROJ_PROJ_ERROR:
    case CUGEO_PROJ_BUFFER_ERROR:
    case CUGEO_PROJ_WORKSPACE_BUSY:
    case CUGEO_PROJ_CUDA_ERROR:
    case CUGEO_PROJ_CAPTURE_ERROR:
    case CUGEO_PROJ_INTERNAL_ERROR:
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
  return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
}

// contracts/statuses.md distinguishes explicit caps from allocation failures.
static_assert(proj_status(CUGEO_PROJ_RESOURCE_LIMIT) == CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED);
static_assert(proj_status(CUGEO_PROJ_OUT_OF_MEMORY) == CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED);

[[noreturn]] void raise(cugeo::geometry::cudf_interop::coordinate_operation_error const& error) {
  throw StatusError(proj_status(error.code()), error.what());
}

}  // namespace

struct CoordinateTransforms::Operations final {
  cugeo::geometry::cudf_interop::coordinate_operation_cache cache;
};

CoordinateTransforms::CoordinateTransforms() : operations_(std::make_unique<Operations>()) {}
CoordinateTransforms::~CoordinateTransforms() = default;

bool CoordinateTransforms::available() const noexcept { return has_catalog_; }

CoordinateOperation CoordinateTransforms::prepare(std::string_view source,
                                                  std::string_view target) const {
  if (!memory_.has_value()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial:transform before context initialization");
  }
  try {
    auto operation = operations_->cache.get(
        source, target, {memory_->context, memory_->stream, memory_->resource});
    return {std::move(operation)};
  } catch (cugeo::geometry::cudf_interop::coordinate_operation_abi_error const& error) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, error.what());
  } catch (cugeo::geometry::cudf_interop::coordinate_operation_error const& error) {
    raise(error);
  }
}

void CoordinateTransforms::transform(CoordinateOperation const& operation, void const* base,
                                     std::size_t extent, std::size_t x_offset,
                                     std::size_t y_offset, std::size_t stride, std::size_t rows,
                                     double* output, std::uint8_t* status, std::uint8_t* cause,
                                     std::uint8_t const* validity,
                                     ::cuda::stream_ref stream) const {
  auto const& prepared =
      *static_cast<cugeo::geometry::cudf_interop::coordinate_operation const*>(operation.handle.get());
  try {
    prepared.transform({base, extent, x_offset, y_offset, stride, rows}, output, status, cause,
                       validity, stream);
  } catch (cugeo::geometry::cudf_interop::coordinate_operation_error const& error) {
    raise(error);
  }
}

std::size_t CoordinateTransforms::prepared_operations() const {
  return operations_->cache.size();
}

void CoordinateTransforms::release_operations() noexcept { operations_->cache.clear(); }

}  // namespace cugeo::geometry::cudf::detail
