// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cudf/column/column.hpp>
#include <rmm/resource_ref.hpp>
#include <cugeo/geometry/cuda/api.h>

#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

// Writes ceil(storage.vertices / 32) 32-bit words to `bits`: bit v (LSB-first)
// set when vertex v belongs to a NONEMPTY row r and `selected` is null or
// selected[r] != 0. Point storage has one vertex per row, a NULL or EMPTY
// row's a placeholder its state marks; region storage holds vertices only in
// NONEMPTY rows and maps a vertex through ring_coordinates, part_rings and
// row_parts to its row. Device pointers; enqueued on `stream`.
void demanded_vertex_bits(cugeo_geometry_cuda_geometry_desc const& storage, std::uint8_t const* selected,
                          std::uint32_t* bits, ::cuda::stream_ref stream);

// BOOL8, storage.rows rows, non-null: TRUE at each row of `storage` holding a
// vertex v whose value's bit is in `codes`: bit value[v] for a value below
// 31, bit 31 for any value from 31 (storage.vertices values), mapping vertices to rows as demanded_vertex_bits
// does, FALSE elsewhere. Each such vertex flags its row in a cleared_row_flags
// buffer (stage_device_columns.hpp) with flag_row, so the only scratch is the
// row flags. Device pointers; work and allocation on `stream` and `mr`.
[[nodiscard]] std::unique_ptr<::cudf::column> rows_with_values(
    cugeo_geometry_cuda_geometry_desc const& storage, std::uint8_t const* value, std::uint32_t codes,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

// ORs the bit of value[v] (as rows_with_values) into *found, a device word
// the caller zeroed,
// for every vertex v < storage.vertices whose row r has excluded[r] == 0, or
// for every vertex when `excluded` is null. Enqueued on `stream`.
void vertex_value_bits(cugeo_geometry_cuda_geometry_desc const& storage, std::uint8_t const* value,
                       std::uint8_t const* excluded, std::uint32_t* found,
                       ::cuda::stream_ref stream);

// For every vertex i < count whose status[i] is ok (0), replaces ordinates x
// and y of coordinate record i (four binary64 slots) with xy[2i] and
// xy[2i + 1]; the other slots and vertices stay. Enqueued on `stream`.
void write_transformed(double* coordinates, double const* xy, std::uint8_t const* status,
                       std::size_t count, ::cuda::stream_ref stream);

}  // namespace cugeo::geometry::cudf::detail::stage
