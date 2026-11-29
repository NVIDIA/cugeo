// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the checks of a borrowed pair-map view, projection ordering, duplicate
// payload columns and device occurrence gathers.
// Does not own: spatial row IDs, nullable join semantics or runtime resources.
#include <cugeo/geometry/cudf_interop/interop/pairs.hpp>
#include "cudf_compat.hpp"
#include <cugeo/geometry/cuda/api.hpp>
#include <limits>
#include <stdexcept>

namespace cugeo::geometry::cudf_interop {
pair_view_fault check_pair_view(const cugeo_geometry_cuda_cuda_row_result_view& view,
    const pair_view_expectation& expected) noexcept {
  if (view.kind != CUGEO_GEOMETRY_CUDA_RESULT_PAIRS) return pair_view_fault::kind;
  if (view.length > view.capacity) return pair_view_fault::capacity;
  if (expected.length && view.length != *expected.length) return pair_view_fault::length;
  if (view.length && (!view.left_rows || !view.right_rows)) return pair_view_fault::maps;
  if (expected.cuda_context && view.cuda_context != expected.cuda_context) return pair_view_fault::context;
  if (expected.device && view.device_ordinal != *expected.device) return pair_view_fault::device;
  return pair_view_fault::none;
}
const char* pair_view_fault_name(pair_view_fault fault) noexcept {
  switch (fault) {
    case pair_view_fault::none: return "none";
    case pair_view_fault::kind: return "result kind";
    case pair_view_fault::capacity: return "length above capacity";
    case pair_view_fault::length: return "unexpected length";
    case pair_view_fault::maps: return "null row map";
    case pair_view_fault::context: return "CUDA context";
    case pair_view_fault::device: return "device ordinal";
  }
  return "unknown";
}
std::unique_ptr<::cudf::table> gather_pairs(std::array<::cudf::table_view, 2> tables,
    const cugeo_geometry_cuda_cuda_row_result_view& pairs, std::span<const pair_projection> projections,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr) {
  if (pairs.kind != CUGEO_GEOMETRY_CUDA_RESULT_PAIRS || pairs.length > pairs.capacity
      || pairs.length > uint64_t(std::numeric_limits<::cudf::size_type>::max())
      || (pairs.length && (!pairs.left_rows || !pairs.right_rows))) {
    throw std::runtime_error("invalid SDK pair view for cuDF gather");
  }
  std::array<std::vector<::cudf::size_type>, 2> channels;
  for (auto projection : projections) {
    if (projection.input >= 2 || projection.channel >= uint32_t(tables[projection.input].num_columns())) {
      throw std::runtime_error("invalid admitted output projection");
    }
    channels[projection.input].push_back(projection.channel);
  }
  std::array<std::vector<std::unique_ptr<::cudf::column>>, 2> gathered;
  const uint64_t* maps[]{pairs.left_rows, pairs.right_rows};
  for (size_t side = 0; side < 2; ++side) {
    if (channels[side].empty()) continue;
    ::cudf::column_view map{::cudf::data_type{::cudf::type_id::UINT64},
        static_cast<::cudf::size_type>(pairs.length), maps[side], nullptr, 0};
    // Source rows are bounded by cuDF's table extent. The SDK generated these
    // physical occurrence IDs over that exact domain, and a pair view has no
    // nullable IDs (cugeo_geometry_cuda_result_borrow_rows_device).
    auto output = detail::gather(tables[side].select(channels[side]), map,
        ::cudf::out_of_bounds_policy::DONT_CHECK, stream, mr, mr);
    gathered[side] = output->release();
  }
  std::array<size_t, 2> next{};
  std::vector<std::unique_ptr<::cudf::column>> ordered;
  for (auto projection : projections) {
    ordered.push_back(std::move(gathered[projection.input][next[projection.input]++]));
  }
  return std::make_unique<::cudf::table>(std::move(ordered));
}
} // namespace cugeo::geometry::cudf_interop
