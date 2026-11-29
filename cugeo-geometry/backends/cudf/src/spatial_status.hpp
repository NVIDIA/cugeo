// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api_boundary.hpp"
#include "status_classes.hpp"

#include <cugeo/geometry/cudf_interop/contracts/status_classes.hpp>

#include <cugeo/geometry/cuda/api.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>

namespace cugeo::geometry::cudf::detail {

// Whether an SDK failure permits a fast path to try generic CUDA. Callers
// retain publication guards and finish any page-capacity retry first.
[[nodiscard]] constexpr bool fast_path_may_decline(cugeo_geometry_cuda_status status) noexcept {
  auto const kind = cugeo::geometry::cudf_interop::classify(status);
  return kind == cugeo::geometry::cudf_interop::failure::missing_capability ||
         kind == cugeo::geometry::cudf_interop::failure::resource_limit;
}

enum class GeometryDecodeFailure { Unspecified, EncodedSrid };

// Whether a UNIFORM identity.srid of 0 leaves the records unlabelled
// (Undeclared) or is the caller's declaration that they carry SRID 0
// (Declared), as a GeoParquet column declared ISO WKB is.
enum class UniformSrid { Undeclared, Declared };

// Whether a decode under `identity` whose final typed row report names an
// SRID mismatch as its first failure lacks the capability to retain an
// encoded label (GeometryDecodeFailure::EncodedSrid): an undeclared SRID-0
// uniform decode keeps no encoded label, and a per-value decode keeps none
// outside 0..999999, though PostgreSQL accepts each. A uniform declaration's
// mismatch, SRID 0 included, contradicts it, and an explicit label override
// reads no encoded label.
[[nodiscard]] constexpr bool encoded_label_gap(
    cugeo_geometry_cuda_geometry_identity const& identity, bool explicit_label,
    UniformSrid uniform = UniformSrid::Undeclared) noexcept {
  return !explicit_label && identity.srid == 0 &&
         ((identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_UNIFORM && uniform == UniformSrid::Undeclared) ||
          identity.srid_mode == CUGEO_GEOMETRY_CUDA_SRID_PER_VALUE);
}

// The cugeo_geometry_cudf_status a failed geometry decode or import declared with
// declared_srid reports: a typed encoded-SRID failure under SRID 0 selects
// encoded_srid_decode, other SRID-0 imports undeclared_decode, else decode.
[[nodiscard]] constexpr cugeo_geometry_cudf_status map_geometry_decode_status(
    cugeo_geometry_cuda_status status, std::int32_t declared_srid,
    GeometryDecodeFailure failure = GeometryDecodeFailure::Unspecified) noexcept {
  if (declared_srid == 0 && failure == GeometryDecodeFailure::EncodedSrid)
    return map_encoded_srid_decode_status(status);
  return declared_srid == 0 ? map_undeclared_decode_status(status) : map_decode_status(status);
}

// Throws StatusError with map_spatial_status(status) and subject unless status
// is CUGEO_GEOMETRY_CUDA_SUCCESS.
inline void require_spatial_status(cugeo_geometry_cuda_status status, char const* subject) {
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) throw StatusError(map_spatial_status(status), subject);
}

[[nodiscard]] inline std::string_view spatial_diagnostic_message(
    cugeo_geometry_cuda_diagnostic const& diagnostic, char const* fallback) noexcept {
  std::size_t size{};
  while (size < sizeof(diagnostic.message) && diagnostic.message[size] != '\0') {
    ++size;
  }
  if (size != 0) return {diagnostic.message, size};
  return fallback == nullptr ? std::string_view{} : std::string_view{fallback};
}

// Throws StatusError with map_spatial_status(status) and the SDK's message, or
// fallback when the SDK gave none.
[[noreturn]] inline void throw_spatial_failure(
    cugeo_geometry_cuda_status status, cugeo_geometry_cuda_diagnostic const& diagnostic,
    char const* fallback) {
  throw StatusError(map_spatial_status(status),
                    spatial_diagnostic_message(diagnostic, fallback));
}

}
