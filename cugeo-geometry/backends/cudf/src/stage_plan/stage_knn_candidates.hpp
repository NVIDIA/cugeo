// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Frame positions must be globally unique across target tiles for each query;
// partition-local geometry positions are not global row identities.

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>

namespace cugeo::geometry::cudf::detail::stage {

class KnnCandidates final {
 public:
  enum Column : ::cudf::size_type { kQuery = 0, kDistance = 1, kGeometry = 2, kFrame = 3 };

  KnnCandidates(std::uint64_t k, bool rank_absent_last) noexcept
      : k_(k), rank_absent_last_(rank_absent_last) {}

  // Folds `tile` into the retained candidates and returns, per retained
  // row in order, its position in the retained rows before the call followed
  // by the tile's rows (INT32, no nulls, allocated from `mr`): a caller that
  // keeps state aligned with the retained rows gathers it with this map.
  // Work runs on `stream`; the
  // retained candidates are a copy allocated from `mr`, which also serves
  // libcudf's temporaries where libcudf accepts a resource
  // (cudf_compat.hpp). The tile is read only by work this call enqueues on
  // `stream`: its owner may release it in stream order on `stream`, or once
  // `stream` completes that work. Memory held across calls is the retained
  // candidates; a call adds a copy of the retained and tile rows and their
  // sort keys while it runs. Throws StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) when
  // the tile's columns differ from the layout above or from the first tile's,
  // StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) when the retained and tile rows pass
  // INT32_MAX, and the allocation or CUDA error of a failed step; a failed
  // merge leaves the retained candidates as they were. Every merge of one
  // merger, and the release of the table release() returns, use one stream:
  // the retained buffers are freed in the order of the stream that
  // allocated them.
  std::unique_ptr<::cudf::column> merge(::cudf::table_view const& tile, ::cuda::stream_ref stream,
                                      rmm::device_async_resource_ref mr);

  // The retained candidates, in query order and each query's in rank order;
  // an empty view before the first merge. Throws std::bad_alloc when the
  // view's host storage cannot be allocated.
  [[nodiscard]] ::cudf::table_view view() const;

  // Moves the retained candidates out (null before the first merge) and
  // leaves the merger empty, with no memory of its own.
  [[nodiscard]] std::unique_ptr<::cudf::table> release() noexcept;

 private:
  std::uint64_t k_;
  bool rank_absent_last_;
  std::unique_ptr<::cudf::table> retained_;
};

}
