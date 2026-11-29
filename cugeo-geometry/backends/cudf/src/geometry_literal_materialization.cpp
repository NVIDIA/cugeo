// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geometry_literal_materialization.hpp"

#include "api_boundary.hpp"
#include "geometry_literal_contract.hpp"
#include "sha256.hpp"
#include "spatial_status.hpp"

#include <array>

namespace cugeo::geometry::cudf::detail {
namespace {

std::uint64_t word(std::array<std::uint8_t, 32> const& bytes,
                   std::size_t offset) noexcept {
  std::uint64_t result{};
  for (std::size_t index = 0; index < 8; ++index) {
    result = (result << 8) | bytes[offset + index];
  }
  return result == 0 ? 1 : result;
}

}

MaterializedGeometryLiteral materialize_geometry_literal(
    cugeo_geometry_cuda_context* context, ProgramExecutionSchema const& schema,
    ProgramGeometryLiteral const& literal) {
  if (context == nullptr || literal.axes != CUGEO_GEOMETRY_CUDF_AXES_XY || literal.srid != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "GeometryWkt materialization input");
  }
  auto const text = schema.text(literal.wkt);
  cugeo_geometry_cudf_bytes bytes{text.data(), text.size()};
  auto parsed = parse_geometry_wkt_literal(
      bytes, geometry_literal_detail::materialize_geometry_wkt);
  if (!parsed || parsed->family_mask != literal.family_mask ||
      parsed->axes != literal.axes || parsed->srid != literal.srid) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                      "GeometryWkt materialization contract");
  }

  std::array<std::uint8_t, 1> states{CUGEO_GEOMETRY_CUDA_NONEMPTY};
  std::array<std::uint8_t, 1> dimensions{CUGEO_GEOMETRY_CUDA_XY};
  std::array<std::uint8_t, 1> families{3};
  std::array<std::uint64_t, 2> row_parts{0, 1};
  std::array<std::uint64_t, 2> part_rings{
      0, static_cast<std::uint64_t>(parsed->ring_offsets.empty()
                                        ? 0 : parsed->ring_offsets.size() - 1)};
  auto const vertices = static_cast<std::uint64_t>(parsed->coordinates.size() / 4);
  cugeo_geometry_cuda_geometry_desc descriptor = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_geometry_desc);
  descriptor.kind = parsed->family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT ? CUGEO_GEOMETRY_CUDA_POINT
                                                               : CUGEO_GEOMETRY_CUDA_REGION;
  descriptor.rows = 1;
  descriptor.parts = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION ? 1 : 0;
  descriptor.rings = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION ? part_rings[1] : 0;
  descriptor.vertices = vertices;
  descriptor.coordinate_stride_bytes = 32;
  descriptor.coordinates_bytes = parsed->coordinates.size() * sizeof(double);
  descriptor.states_bytes = states.size();
  descriptor.dimensions_bytes = dimensions.size();
  descriptor.families_bytes = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION ? families.size() : 0;
  descriptor.row_parts_bytes = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION ? sizeof(row_parts) : 0;
  descriptor.part_rings_bytes = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION ? sizeof(part_rings) : 0;
  descriptor.ring_coordinates_bytes = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION
      ? parsed->ring_offsets.size() * sizeof(std::uint64_t) : 0;
  descriptor.coordinates = parsed->coordinates.data();
  descriptor.states = states.data();
  descriptor.dimensions = dimensions.data();
  descriptor.families = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION ? families.data() : nullptr;
  descriptor.row_parts = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION ? row_parts.data() : nullptr;
  descriptor.part_rings = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION ? part_rings.data() : nullptr;
  descriptor.ring_coordinates = descriptor.kind == CUGEO_GEOMETRY_CUDA_REGION
      ? parsed->ring_offsets.data() : nullptr;

  Sha256 hash;
  hash.update("spatial-cudf/geometry-wkt-materialization");
  hash.update(literal.type_digest.bytes, 32);
  hash.update(text.data(), text.size());
  auto const identity = hash.digest();
  descriptor.identity.hi = word(identity, 0) ^ word(identity, 16);
  descriptor.identity.lo = word(identity, 8) ^ word(identity, 24);
  if (descriptor.identity.hi == 0) descriptor.identity.hi = 1;
  if (descriptor.identity.lo == 0) descriptor.identity.lo = 1;
  descriptor.identity.assurance = CUGEO_GEOMETRY_CUDA_ASSURANCE_MISSING;
  descriptor.identity.srid = literal.srid;

  cugeo_geometry_cuda_geometry* geometry{};
  cugeo_geometry_cuda_diagnostic diagnostic = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  auto const status = cugeo_geometry_cuda_geometry_upload(context, &descriptor, &geometry,
                                             &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS || geometry == nullptr) {
    if (geometry != nullptr) cugeo_geometry_cuda_geometry_release(geometry);
    throw_spatial_failure(status, diagnostic, "upload GeometryWkt literal");
  }
  return MaterializedGeometryLiteral{geometry};
}

}
