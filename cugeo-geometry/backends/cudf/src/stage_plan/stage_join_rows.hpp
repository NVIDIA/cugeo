// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Repeated frame occurrences remain distinct even when they reference the same geometry row.

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cstdint>
#include <memory>
#include <optional>

namespace cugeo::geometry::cudf::detail::stage {

// A Point frame's rows grouped by geometry row: group g holds the frame rows
// frame_rows[offsets[g], offsets[g + 1]) (ascending), which all read geometry
// row distinct[g] (ascending, unique).
struct PointGroups final {
  std::unique_ptr<::cudf::column> distinct;    // UINT64
  std::unique_ptr<::cudf::column> frame_rows;  // INT32
  std::unique_ptr<::cudf::column> offsets;     // INT32, groups + 1 entries
  std::uint64_t multiplicity{};              // the largest group (0 when empty)
};

// `geometry_rows`: INT32, non-null, one geometry row per frame row. One host
// readback.
[[nodiscard]] PointGroups group_point_rows(::cudf::column_view geometry_rows,
                                           ::cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr);

// The keys of the Point equality join: each present row of `x` and `y`
// (FLOAT64, one length) becomes x + 0 and y + 0 in place, so -0 keys equal
// +0 keys, in one pass that also returns whether every present row's
// coordinates are finite. A row NULL in either column is left as it is.
[[nodiscard]] bool normalize_point_keys(::cudf::mutable_column_view x, ::cudf::mutable_column_view y,
                                        ::cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr);

// The equal-key pairs of a Point equality join. Keys are (x, y) FLOAT64
// columns without NULLs, normalized by normalize_point_keys. Pairs are
// numbered in probe order, then build key order: probe row p holds pairs
// [starts[p], starts[p] + its match count).
struct EqualPoints final {
  rmm::device_uvector<::cudf::size_type> build_order;  // build rows ascending by key
  rmm::device_uvector<::cudf::size_type> first;        // per probe row: first match in build_order
  rmm::device_uvector<std::int64_t> starts;            // per probe row: its first pair
  std::int64_t total{};                                // pairs of every probe row
};
// Matches every probe key against the build keys (both nonempty): one sort of
// the build keys, one bound search per probe key and one scan, with one host
// readback (the total).
[[nodiscard]] EqualPoints equal_points(::cudf::column_view probe_x, ::cudf::column_view probe_y,
                                       ::cudf::column_view build_x, ::cudf::column_view build_y,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr);
// Pairs [begin, begin + probe_rows.size()) of `matches`: each pair's probe
// key row and build key row (INT32). No host readback.
void equal_point_pairs(EqualPoints const& matches, std::int64_t begin,
                       ::cudf::mutable_column_view probe_rows,
                       ::cudf::mutable_column_view build_rows, ::cuda::stream_ref stream);

// Pairs of Point positions (INT32) and region geometry rows (INT32).
struct RowPairs final {
  std::unique_ptr<::cudf::column> points;
  std::unique_ptr<::cudf::column> regions;
  // The pairs expand_groups makes of these over their domain's Point groups,
  // when their producer counted them (saturating at UINT64_MAX).
  std::optional<std::uint64_t> expanded;
};

// Where each classified Point's pairs start: `at` holds point_count + 1
// INT64 entries, the last one the total pair count. `expanded` as RowPairs'.
struct ClassificationOffsets final {
  rmm::device_buffer at;
  std::int64_t total{};
  std::optional<std::uint64_t> expanded;
};

// Counts one classification's pairs without materializing them, so a caller
// can bound the pairs before allocating them, and checks its multi-match
// segments, raising CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE when one is malformed. With
// `groups`, the domain's Point groups (the view's Point i in group
// first + i), also counts the pairs expand_groups makes of them. One host
// readback.
[[nodiscard]] ClassificationOffsets classification_offsets(
    cugeo_geometry_cuda_cuda_point_region_classification_result_view const& view, PointGroups const* groups,
    std::uint64_t first, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

// Every (Point, region) match of one classification (`offsets` counted from
// the same view): Point position = `first` + the Point's offset in the
// classified domain. Region rows must be below INT32_MAX (they index a
// cudf-sized geometry). No host readback.
[[nodiscard]] RowPairs classification_pairs(
    cugeo_geometry_cuda_cuda_point_region_classification_result_view const& view,
    ClassificationOffsets const& offsets, std::int32_t first, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// Each pair (group g, region r) of `pairs` once per frame row of group g:
// (frame_rows[offsets[g] + i], r) for i in [0, group size). More pairs than a
// cudf column holds is CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED (the caller bounds the pairs by
// the page budget). One host readback unless `pairs.expanded` is set.
[[nodiscard]] RowPairs expand_groups(RowPairs const& pairs, PointGroups const& grouping,
                                     ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr);

// A set of (Point geometry row, region geometry row) pairs: INT64 keys, the
// Point row in the high word, sorted ascending (duplicates kept).
//
// `points` holds Point positions (INT32): the Point geometry row is
// `rows[position]` when `rows` is given (INT32 or UINT64), else
// `offset + position`. `regions` holds region geometry rows (INT32).
[[nodiscard]] std::unique_ptr<::cudf::column> pair_keys(::cudf::column_view points,
                                                      ::cudf::column_view regions,
                                                      ::cudf::column_view const* rows,
                                                      std::uint64_t offset,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr);
// The distinct keys of `keys` (INT64): `keys` ascending without duplicates,
// and the distinct Point rows among them (their high words, UINT64,
// ascending).
struct KeySet final {
  std::unique_ptr<::cudf::column> keys;
  std::unique_ptr<::cudf::column> points;
};
[[nodiscard]] KeySet key_set(::cudf::column_view keys, ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr);
// Sets flags[k] (BOOL8, one per key of `set`) for every pair (Point position
// points[i], region row regions[i]) whose key (Point row rows[points[i]]
// (UINT64), region row) is set.keys[k]; other flags are left unchanged.
void mark_keys(::cudf::column_view points, ::cudf::column_view regions, ::cudf::column_view rows,
               ::cudf::column_view set, ::cudf::mutable_column_view flags, ::cuda::stream_ref stream);
// BOOL8, one per key of `probe` (each one a key of `set`): its flag.
[[nodiscard]] std::unique_ptr<::cudf::column> flagged_keys(::cudf::column_view set,
                                                         ::cudf::column_view flags,
                                                         ::cudf::column_view probe,
                                                         ::cuda::stream_ref stream,
                                                         rmm::device_async_resource_ref mr);

}
