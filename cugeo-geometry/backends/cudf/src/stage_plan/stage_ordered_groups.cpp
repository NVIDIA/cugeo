// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the carried state of an ORDERED generic AGGREGATE (see
// stage_ordered_groups.hpp): group ids, the carried buffers and a frame's
// prepared update; the ids' key levels are KeyLevels (stage_key_levels.hpp).

#include "stage_plan/stage_ordered_groups.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "stage_plan/stage_ordered_float8.hpp"
#include "stage_plan/stage_runtime.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

constexpr auto kMaxRows = static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max());

std::array<double const*, 3> components(std::array<rmm::device_buffer, 3> const& carried) {
  return {static_cast<double const*>(carried[0].data()),
          static_cast<double const*>(carried[1].data()),
          static_cast<double const*>(carried[2].data())};
}

std::array<double*, 3> components(std::array<rmm::device_buffer, 3>& carried) {
  return {static_cast<double*>(carried[0].data()), static_cast<double*>(carried[1].data()),
          static_cast<double*>(carried[2].data())};
}

}

OrderedGroups::OrderedGroups(std::size_t aggregates)
    : aggregates_(aggregates), carried_(aggregates) {}

::cudf::mutable_column_view OrderedGroups::Update::scratch(std::size_t aggregate, int component) {
  return scratch_.at(aggregate * 3 + static_cast<std::size_t>(component))->mutable_view();
}

OrderedGroups::Update OrderedGroups::prepare(Env& env, ::cudf::table_view keys) const {
  Update update;
  auto const count = keys.num_rows();
  injected_aggregate_step_failure();
  update.ids_.emplace(levels_.probe(env, keys));
  auto& ids = *update.ids_;
  rmm::device_uvector<std::int32_t> positions(static_cast<std::size_t>(count), env.stream,
                                              env.mr);
  auto const fresh = number_new_groups(ids.data(), count, groups_, positions.data(), env.stream,
                                       env.mr);
  if (static_cast<std::uint64_t>(groups_) + static_cast<std::uint64_t>(fresh) > kMaxRows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "ordered aggregate groups");
  }
  update.groups_ = groups_ + fresh;
  // The levels install() swaps in.
  injected_aggregate_step_failure();
  update.levels_ = levels_;
  // Only a new level makes a pair due; a pair a skipped merge left waits for
  // the next one, so a frame whose groups all recur repeats no failed merge.
  if (fresh != 0) {
    injected_aggregate_step_failure();
    ::cudf::column_view const at{::cudf::data_type{::cudf::type_id::INT32}, fresh, positions.data(),
                               nullptr, 0};
    auto fresh_keys = cudf_compat::gather(keys, at, ::cudf::out_of_bounds_policy::DONT_CHECK,
                                          ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                          env.mr, env.mr);
    auto const* hooks = stage_runtime_test_hooks();
    update.levels_.append(env, std::move(fresh_keys), update.counts_,
                          hooks != nullptr && hooks->ordered_fail_merges);
  }
  update.capacity_ = capacity_;
  if (update.groups_ > capacity_) {
    injected_aggregate_step_failure();
    auto const exact = static_cast<std::uint64_t>(update.groups_);
    auto const spare =
        std::min<std::uint64_t>(std::max(exact, 2 * static_cast<std::uint64_t>(capacity_)),
                                kMaxRows);
    try {
      grow(env, update, spare);
    } catch (rmm::out_of_memory const&) {
      if (spare == exact) throw;
      update.grown_.clear();
      grow(env, update, exact);
    }
  }
  injected_aggregate_step_failure();
  for (std::size_t a = 0; a < aggregates_; ++a) {
    std::array<double*, 3> scratch{};
    for (std::size_t c = 0; c < 3; ++c) {
      update.scratch_.push_back(::cudf::make_fixed_width_column(
          ::cudf::data_type{::cudf::type_id::FLOAT64}, count, ::cudf::mask_state::UNALLOCATED,
          env.stream, env.mr));
      scratch[c] = update.scratch_.back()->mutable_view().data<double>();
    }
    gather_ordered_states(ids.data(), count, groups_, components(carried_[a]), scratch,
                          env.stream);
  }
  return update;
}

void OrderedGroups::grow(Env& env, Update& update, std::uint64_t rows) const {
  if (auto const* hooks = stage_runtime_test_hooks();
      hooks != nullptr && hooks->ordered_fail_spare_growth &&
      rows > static_cast<std::uint64_t>(update.groups_)) {
    throw rmm::out_of_memory{"injected ordered aggregate spare growth failure"};
  }
  update.grown_.resize(aggregates_);
  for (std::size_t a = 0; a < aggregates_; ++a) {
    for (std::size_t c = 0; c < 3; ++c) {
      auto& grown = update.grown_[a][c];
      grown =
          rmm::device_buffer{static_cast<std::size_t>(rows) * sizeof(double), env.stream, env.mr};
      if (groups_ == 0) continue;
      require_cuda(cudaMemcpyAsync(grown.data(), carried_[a][c].data(),
                                   static_cast<std::size_t>(groups_) * sizeof(double),
                                   cudaMemcpyDeviceToDevice, env.stream.get()),
                   "ordered aggregate carried state growth");
    }
  }
  update.capacity_ = static_cast<::cudf::size_type>(rows);
}

void OrderedGroups::write(Env& env, Update& update) {
  auto const& ids = *update.ids_;
  auto const count = static_cast<::cudf::size_type>(ids.size());
  for (std::size_t a = 0; a < aggregates_; ++a) {
    auto& target = update.grown_.empty() ? carried_[a] : update.grown_[a];
    std::array<double const*, 3> const scratch{
        update.scratch_[3 * a]->view().data<double>(),
        update.scratch_[3 * a + 1]->view().data<double>(),
        update.scratch_[3 * a + 2]->view().data<double>()};
    write_ordered_states(ids.data(), count, scratch, components(target), env.stream);
  }
}

void OrderedGroups::install(Update&& update) noexcept {
  std::swap(levels_, update.levels_);
  if (!update.grown_.empty()) carried_.swap(update.grown_);
  groups_ = update.groups_;
  capacity_ = update.capacity_;
  if (auto* hooks = stage_runtime_test_hooks(); hooks != nullptr) {
    hooks->ordered_levels = levels_.levels();
    hooks->ordered_groups = static_cast<std::uint64_t>(groups_);
    hooks->ordered_capacity = static_cast<std::uint64_t>(capacity_);
    hooks->ordered_level_merges += update.counts_.merges;
    hooks->ordered_skipped_merges += update.counts_.skipped;
    hooks->ordered_scratch_rows += update.ids_ ? update.ids_->size() : 0;
  }
}

std::unique_ptr<::cudf::column> OrderedGroups::ids(Env& env, ::cudf::table_view keys) const {
  auto const count = keys.num_rows();
  auto ids = levels_.probe(env, keys);
  rmm::device_uvector<std::int32_t> positions(static_cast<std::size_t>(count), env.stream,
                                              env.mr);
  if (number_new_groups(ids.data(), count, groups_, positions.data(), env.stream, env.mr) != 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "ordered aggregate group without an id");
  }
  return std::make_unique<::cudf::column>(std::move(ids), rmm::device_buffer{}, 0);
}

std::unique_ptr<::cudf::column> OrderedGroups::gather(Env& env, ::cudf::column_view ids,
                                                    std::size_t aggregate, int component) const {
  ::cudf::column_view const state{::cudf::data_type{::cudf::type_id::FLOAT64}, groups_,
                                carried_.at(aggregate)[static_cast<std::size_t>(component)].data(),
                                nullptr, 0};
  auto gathered = cudf_compat::gather(::cudf::table_view{{state}}, ids,
                                      ::cudf::out_of_bounds_policy::DONT_CHECK,
                                      ::cudf::negative_index_policy::NOT_ALLOWED, env.stream,
                                      env.mr, env.mr);
  return std::move(gathered->release().front());
}

void OrderedGroups::clear() noexcept {
  levels_ = KeyLevels{};
  for (auto& carried : carried_) {
    for (auto& buffer : carried) buffer = rmm::device_buffer{};
  }
  groups_ = 0;
  capacity_ = 0;
}

}
