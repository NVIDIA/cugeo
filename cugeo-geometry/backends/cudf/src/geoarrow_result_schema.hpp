// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "logical_type_contract.hpp"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <cstdint>
#include <memory_resource>

namespace cugeo::geometry::cudf::detail {

// The name of ordinate `ordinate` of `geometry_type`'s coordinates: x, y,
// then z and m as the type has them.
[[nodiscard]] char const* geoarrow_ordinate_name(std::uint32_t geometry_type,
                                                 std::uint32_t ordinate) noexcept;

// The GeoArrow extension name of `geometry_type` ("geoarrow.point", ...).
[[nodiscard]] char const* geoarrow_extension_name(std::uint32_t geometry_type) noexcept;

// The Arrow format of the column's top level: "+s" for a Point, else "+L".
[[nodiscard]] char const* geoarrow_top_format(std::uint32_t geometry_type) noexcept;

// The child schemas of a GEOMETRY_GEOARROW field of `geometry_type`: one
// non-nullable list child for a list family, the non-nullable binary64
// ordinate children for a Point, every node allocated from `resource`.
// `children` receives n child pointers, released and freed by
// free_geoarrow_schema_children with the same resource; a child's release
// frees its own subtree. Returns the child count. Allocation failure throws
// and leaves `children` unset.
[[nodiscard]] std::uint32_t make_geoarrow_schema_children(std::pmr::memory_resource* resource,
                                                          std::uint32_t geometry_type,
                                                          ArrowSchema* (&children)[4]);

// Releases the `count` children from make_geoarrow_schema_children (a child
// a consumer moved out keeps a null release) and frees their ArrowSchema
// structs to `resource`.
void free_geoarrow_schema_children(std::pmr::memory_resource* resource,
                                   ArrowSchema* const* children, std::uint32_t count) noexcept;

}
