// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the key-to-id levels and their merge policy (see stage_key_levels.hpp).

#include "stage_plan/stage_key_levels.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "stage_plan/stage_ordered_float8.hpp"

#include <cudf/concatenate.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <bit>
#include <iterator>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {

::cudf::table_view KeyLevels::Level::view() const {
  std::vector<::cudf::column_view> views;
  views.reserve(columns.size());
  for (auto const& column : columns) views.push_back(column->view());
  return ::cudf::table_view{views};
}

rmm::device_uvector<std::int32_t> KeyLevels::probe(Env& env, ::cudf::table_view keys) const {
  auto const count = keys.num_rows();
  rmm::device_uvector<std::int32_t> ids(static_cast<std::size_t>(count), env.stream, env.mr);
  if (count == 0) return ids;
  // All bits set: -1, no level's id.
  require_cuda(cudaMemsetAsync(ids.data(), 0xff, ids.size() * sizeof(std::int32_t),
                               env.stream.get()),
               "key level ids");
  for (auto const& level : levels_) {
    auto const rows = level->index->find(keys, env.stream, env.mr);
    mark_level_ids(rows->data(), level->first, ids.data(), count, env.stream);
  }
  return ids;
}

std::shared_ptr<KeyLevels::Level const> KeyLevels::level(Env& env, ::cudf::size_type first,
                                                         std::unique_ptr<::cudf::table> keys) {
  auto made = std::make_shared<Level>();
  made->first = first;
  for (auto& column : keys->release()) made->columns.emplace_back(column.release());
  made->index = std::make_unique<cudf_compat::distinct_index>(made->view(), env.stream, env.mr);
  return made;
}

std::shared_ptr<KeyLevels::Level const> KeyLevels::merged(Env& env, std::size_t first,
                                                          std::size_t last) const {
  std::vector<::cudf::table_view> parts;
  for (auto i = first; i < last; ++i) parts.push_back(levels_[i]->view());
  return level(env, levels_[first]->first, ::cudf::concatenate(parts, env.stream, env.mr));
}

void KeyLevels::append(Env& env, std::unique_ptr<::cudf::table> fresh, Counts& counts,
                       bool fail_merges) {
  auto const rows = fresh->num_rows();
  levels_.push_back(level(env, size_, std::move(fresh)));
  size_ += rows;
  counts.indexed += static_cast<std::uint64_t>(rows);
  // B(G) = floor(log2 G) + 1: the levels G tuples need with every due merge run.
  auto const bound =
      2 * static_cast<std::uint64_t>(std::bit_width(static_cast<std::uint64_t>(size_)));
  for (;;) {
    // The newest adjacent pair whose newer level holds at least half the
    // older's rows. With none, sizes more than double from newest to
    // oldest, so at most B(G) levels remain.
    auto due = levels_.size();
    for (auto i = levels_.size(); i-- > 1;) {
      if (2 * levels_[i]->rows() >= levels_[i - 1]->rows()) {
        due = i;
        break;
      }
    }
    if (due == levels_.size()) return;
    // Stopping here leaves levels_.size() levels.
    auto const skippable = levels_.size() <= bound;
    try {
      if (skippable && fail_merges) {
        throw rmm::out_of_memory{"injected key level merge failure"};
      }
      injected_aggregate_step_failure();
      auto made = merged(env, due - 1, due + 1);
      counts.indexed += made->rows();
      levels_[due - 1] = std::move(made);
      levels_.erase(levels_.begin() + static_cast<std::ptrdiff_t>(due));
      ++counts.merges;
    } catch (rmm::out_of_memory const&) {
      if (!skippable) throw;
      ++counts.skipped;
      return;
    } catch (StatusError const& error) {
      if (!skippable || error.status() != CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) throw;
      ++counts.skipped;
      return;
    }
  }
}

std::vector<std::shared_ptr<::cudf::column>> KeyLevels::tuples(Env& env) const {
  if (levels_.empty()) return {};
  if (levels_.size() == 1) return levels_.front()->columns;
  std::vector<::cudf::table_view> parts;
  for (auto const& level : levels_) parts.push_back(level->view());
  std::vector<std::shared_ptr<::cudf::column>> out;
  for (auto& column : ::cudf::concatenate(parts, env.stream, env.mr)->release()) {
    out.emplace_back(column.release());
  }
  return out;
}

std::uint64_t KeyLevels::bytes() const noexcept {
  std::uint64_t total = 0;
  for (auto const& level : levels_) {
    for (auto const& column : level->columns) total += column->alloc_size();
  }
  return total;
}

}  // namespace cugeo::geometry::cudf::detail::stage
