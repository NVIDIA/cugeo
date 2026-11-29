// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device passes for cross-pair positions and keep-mask intersections.
// The join and aggregate SRID-label checks share the first-true-row search.

#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>

namespace cugeo::geometry::cudf::detail::stage {

// Pairs [begin, begin + count) of a cross product with `rights` right rows,
// in left-row order: left[i] = (begin + i) / rights, right[i] = (begin + i)
// % rights (INT32 frame positions).
void cross_pair_positions(std::uint64_t begin, std::uint64_t rights, ::cudf::size_type count,
                          std::int32_t* left, std::int32_t* right, ::cuda::stream_ref stream);

// keep[i] = keep[i] && mask[i] IS TRUE for every row of `mask` (BOOL8; a
// NULL row counts as false, and its payload is not read).
void and_into(std::uint8_t* keep, ::cudf::column_view mask, ::cuda::stream_ref stream);

// Writes to *first (device) the least row i of `flags` (BOOL8) that IS
// TRUE, or flags.size() when there is none (a NULL row counts as false).
// `scratch` is the pass's temporary storage, grown (stream-ordered, from
// `mr`) only when the pass needs more than it holds.
void first_set(::cudf::column_view flags, std::int32_t* first, rmm::device_buffer& scratch,
               ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

}
