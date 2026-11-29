// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the engine-free vocabulary of column declarations and the facts the
// interop layer reports about them.
// Does not own: cuDF types, SDK calls, or the refusal class a consumer raises.
#pragma once
#include <cugeo/geometry/cuda/api.h>
#include <cstddef>
#include <cstdint>

namespace cugeo::geometry::cudf_interop {
// The declared geometry family of a WKB column, by OGC WKB type code. A
// MultiPolygon declaration admits Polygon rows too; any retains every family.
enum class wkb_family : uint32_t { any = 0, point = 1, polygon = 3, multipolygon = 6 };

// How decode_wkb reads records, each option an SDK flag of the WKB column
// description (cugeo/geometry/cuda/cuda_interop/common.h). project_xy
// (CUGEO_GEOMETRY_CUDA_WKB_DECODE_PROJECT_XY) drops Z and M: the decoded geometry is XY.
// explicit_srid (CUGEO_GEOMETRY_CUDA_WKB_EXPLICIT_SRID) gives every present record the
// identity's SRID, overriding a root EWKB SRID. The defaults set neither.
struct wkb_decode_options {
  bool project_xy = false;
  bool explicit_srid = false;
};

// The outcome of decode_wkb. status is the SDK decode's. mismatch is true
// only when status is CUGEO_GEOMETRY_CUDA_SUCCESS and a decoded row lies outside the
// declared family or has axes other than XY. Geometry is published only when
// status is CUGEO_GEOMETRY_CUDA_SUCCESS and mismatch is false.
struct wkb_decode {
  cugeo_geometry_cuda_status status = CUGEO_GEOMETRY_CUDA_SUCCESS;
  bool mismatch = false;
};

// One output column of gather_pairs: column `channel` of table `input`
// (0 the left table, 1 the right table).
struct pair_projection {
  uint32_t input = 0;
  uint32_t channel = 0;
};

// The first way a table contradicts its column declarations. column is the
// table column index; for count it is the declaration count.
struct column_mismatch {
  enum class reason { count, type, null };
  reason kind = reason::count;
  size_t column = 0;
};

// The device byte layout of a variable-width column, as the SDK's column
// descriptors take it: rows + 1 signed offsets of offset_width bytes each (4:
// Int32, 8: Int64) that address chars. For a sliced column offsets points at
// the slice's first offset while chars stays the allocation base those
// offsets address. offsets is null when the column has no byte layout.
struct byte_span {
  const void* offsets = nullptr;
  uint64_t offsets_bytes = 0;
  uint32_t offset_width = 0;
  const uint8_t* chars = nullptr;
  uint64_t chars_bytes = 0;
};

// Why view_bytes found no byte layout in a column that has to have one.
enum class byte_span_fault : uint32_t {
  none,
  offsets_type,  // offsets are neither INT32 nor INT64
  list_bytes,    // a binary LIST's bytes are not non-null UINT8 or INT8
  no_layout,     // a binary column of a type with no byte layout
};

// The Arrow LSB-first validity bitmap of a column's rows: bit bit_offset + i
// of bits is row i. bits is null and bytes zero for a column without nulls.
struct validity_bitmap {
  const uint8_t* bits = nullptr;
  uint64_t bytes = 0;
  uint64_t bit_offset = 0;
};
} // namespace cugeo::geometry::cudf_interop
