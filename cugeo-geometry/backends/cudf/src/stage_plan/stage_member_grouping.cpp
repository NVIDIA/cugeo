// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_plan/stage_member_grouping.hpp"

#include "cuda_failure.hpp"
#include "cudf_compat.hpp"
#include "stage_plan/stage_device_columns.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

::cudf::table_view leading(::cudf::table_view rows, std::size_t count, std::size_t first) {
  std::vector<::cudf::size_type> columns(count);
  for (std::size_t c = 0; c < count; ++c) columns[c] = static_cast<::cudf::size_type>(first + c);
  return rows.select(columns);
}

Grouping grouping(Env& env, ::cudf::table_view keys, ::cudf::size_type rows,
                  ::cudf::table_view const* targets, ::cudf::size_type target_groups) {
  Grouping out;
  if (keys.num_columns() == 0) {
    // Keyless: one group, holding every row.
    out.groups = targets != nullptr ? target_groups : (rows != 0 ? 1 : 0);
    out.rows = row_positions(env, rows);
    std::vector<std::uint64_t> const bounds{0, static_cast<std::uint64_t>(rows)};
    out.offsets = ::cudf::make_numeric_column(::cudf::data_type{::cudf::type_id::UINT64}, out.groups + 1,
                                            ::cudf::mask_state::UNALLOCATED, env.stream, env.mr);
    require_cuda(cudaMemcpyAsync(out.offsets->mutable_view().head(), bounds.data(),
                                 static_cast<std::size_t>(out.groups + 1) * sizeof(std::uint64_t),
                                 cudaMemcpyHostToDevice, env.stream.get()),
                 "keyless member group offsets");
    require_cuda(cudaStreamSynchronize(env.stream.get()), "keyless member group offsets");
    return out;
  }
  std::unique_ptr<::cudf::table> distinct;
  ::cudf::table_view groups_view;
  if (targets != nullptr) {
    groups_view = *targets;
  } else {
    auto const first = ::cudf::distinct_indices(keys, ::cudf::duplicate_keep_option::KEEP_ANY,
                                              ::cudf::null_equality::EQUAL,
                                              ::cudf::nan_equality::ALL_EQUAL, env.stream, env.mr);
    distinct = ::cudf::gather(keys, first->view(), ::cudf::out_of_bounds_policy::DONT_CHECK,
                            env.stream, env.mr);
    groups_view = distinct->view();
  }
  out.groups = groups_view.num_rows();
  std::unique_ptr<rmm::device_uvector<::cudf::size_type>> labels;
  {
    cudf_compat::distinct_index const index{groups_view, env.stream, env.mr};
    labels = index.find(keys, env.stream, env.mr);
  }
  distinct.reset();
  ::cudf::column_view const label_view{::cudf::data_type{::cudf::type_id::INT32},
                                     static_cast<::cudf::size_type>(labels->size()),
                                     labels->data(), nullptr, 0};
  auto ordered = label_order(label_view, out.groups, env.stream, env.mr);
  out.rows = std::move(ordered.rows);
  out.offsets = std::move(ordered.offsets);
  return out;
}

}
