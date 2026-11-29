// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: declared-to-engine physical type mapping, schema admission and the
// profile name plan details print.
// Does not own: canonical semantics, geometry validation or runtime values.
#pragma once
#include <cugeo/geometry/fragment.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <velox/common/base/Exceptions.h>
#include <velox/type/Type.h>
#include <string>
#include <vector>
namespace cugeo::geometry::velox {
inline facebook::velox::TypePtr physicalType(uint32_t kind) {
  using namespace facebook::velox;
  switch (kind) {
    case 1: return BOOLEAN(); case 2: return INTEGER(); case 3: return BIGINT();
    case 4: return DOUBLE(); case 5: return VARCHAR(); case 6: case 7: return VARBINARY();
    default: VELOX_USER_FAIL("field kind {} is undefined", kind);
  }
}
// The name plan details print for a compiled recipe's CUGEO_GEOMETRY_PROFILE_*
// value; compilation admits no other value.
inline const char* profileName(uint32_t profile) {
  return profile == CUGEO_GEOMETRY_PROFILE_PRESTO ? "Presto planar XY" : "PostGIS planar XY";
}
inline void validateSchema(const facebook::velox::RowTypePtr& type,
                           const std::vector<CuGeoGeometryFragmentField>& fields) {
  require(fields.size()==type->size(),RefusalClass::UnsupportedMeaning,"typed input",
      "the field count differs from the row type");
  require(fields.size()<=UINT32_MAX,RefusalClass::ResourceLimit,"typed input",
      "the field count exceeds the fragment ABI's 32-bit count");
  for (size_t column = 0; column < fields.size(); ++column) {
    const auto& field = fields[column];
    // An undefined code is the embedding's invalid argument, raised here
    // before the ABI would report it as adapter misuse.
    VELOX_USER_CHECK(field.nullable <= 1 && field.assurance <= CUGEO_GEOMETRY_ASSURANCE_INVALID &&
        (field.family_mask & ~((1u << CUGEO_GEOMETRY_FAMILY_GEOMETRYCOLLECTION) - 1)) == 0,
        "column {}: a flag or family mask bit is undefined",column);
    require(type->childAt(column)->equivalent(*physicalType(field.kind)),
        RefusalClass::UnsupportedMeaning,"column "+std::to_string(column),
        "the physical type contradicts its declaration");
  }
}
} // namespace cugeo::geometry::velox
