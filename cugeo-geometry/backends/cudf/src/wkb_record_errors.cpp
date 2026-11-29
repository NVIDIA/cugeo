// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "wkb_record_errors.hpp"

#include "spatial_status.hpp"

#include <cugeo/geometry/cuda/cuda_interop.h>

#include <string>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::uint32_t bit(unsigned status) { return 1u << status; }

constexpr std::uint32_t kPostgisRejects =
    bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER) | bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED) |
    bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW) | bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS) |
    bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH) | bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS) |
    bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED) | bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH) |
    bit(CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX);

char const* fault(std::uint8_t status) noexcept {
  switch (status) {
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_BYTE_ORDER: return "invalid byte order";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_TRUNCATED: return "truncated record";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_COUNT_OVERFLOW: return "count overflow";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_OFFSETS: return "offsets outside the payload";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_FAMILY_MISMATCH: return "member family differs from its parent's";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_TOO_FEW_POINTS: return "too few points";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_RING_NOT_CLOSED: return "ring not closed";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_EMBEDDED_DIMENSION_MISMATCH:
      return "member dimension differs from its parent's";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_INVALID_HEX: return "invalid hex";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_TRAILING_BYTES: return "bytes after the record";
    case CUGEO_GEOMETRY_CUDA_WKB_ROW_NONFINITE_COORDINATE: return "non-finite coordinate";
    default: return "rejected record";
  }
}

}

cugeo_geometry_cudf_status wkb_decode_status(cugeo_geometry_cuda_status status, cugeo_geometry_cuda_cuda_wkb_column_desc const& input,
                               UniformSrid uniform) noexcept {
  auto const* report = input.report;
  if ((status == CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR || status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH) &&
      input.struct_size == sizeof(input) &&
      encoded_label_gap(input.identity, (input.flags & CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID) != 0, uniform) &&
      report != nullptr &&
      report->struct_size == sizeof(*report) && report->row_statuses_final == 1 && report->failed_rows != 0 &&
      report->first_failure_status == CUGEO_GEOMETRY_CUDA_WKB_ROW_SRID_MISMATCH)
    return map_geometry_decode_status(status, 0, GeometryDecodeFailure::EncodedSrid);
  return map_geometry_decode_status(status, input.identity.srid);
}

bool postgis_rejects_wkb(std::uint8_t status) noexcept {
  return status < 32 && (kPostgisRejects >> status & 1u) != 0;
}

StatusError wkb_record_error(std::uint8_t status, cugeo_geometry_cudf_diagnostic_reason reason) {
  if (postgis_rejects_wkb(status)) {
    return StatusError(CUGEO_GEOMETRY_CUDF_INVALID_WKB, std::string{"invalid WKB record: "} + fault(status),
                       reason);
  }
  return StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                     std::string{"WKB record PostGIS decodes, the decoder does not: "} +
                         fault(status),
                     reason);
}

}
