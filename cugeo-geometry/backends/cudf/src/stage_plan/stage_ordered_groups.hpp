// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Group ids index carried {N, Sx, Sxx} state and must remain stable across chunks.

#include "cudf_compat.hpp"
#include "stage_plan/stage_key_levels.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

class OrderedGroups final {
 private:
  // {N, Sx, Sxx} of one ORDERED aggregate, `capacity_` FLOAT64 rows each.
  using Carried = std::array<rmm::device_buffer, 3>;

 public:
  // `aggregates`: the ORDERED aggregates whose states are carried.
  explicit OrderedGroups(std::size_t aggregates);

  // A frame's update: its groups' ids, one scratch state per ORDERED
  // aggregate gathered from the carried buffers ({0, 0, 0} for a new group),
  // and the levels and buffers install() puts in place.
  class Update final {
   public:
    // Component `component` (0 N, 1 Sx, 2 Sxx) of ORDERED aggregate
    // `aggregate`'s scratch state: one non-null FLOAT64 row per frame group,
    // in the order of the keys prepare() was given.
    [[nodiscard]] ::cudf::mutable_column_view scratch(std::size_t aggregate, int component);

   private:
    friend class OrderedGroups;
    KeyLevels levels_;
    std::optional<rmm::device_uvector<std::int32_t>> ids_;
    std::vector<std::unique_ptr<::cudf::column>> scratch_;
    std::vector<Carried> grown_;
    ::cudf::size_type groups_{};
    ::cudf::size_type capacity_{};
    KeyLevels::Counts counts_;
  };

  // Prepares the update for a frame's groups: `keys` holds their grouping-key
  // columns, one row per group (distinct, NULLs equal). Probes every level,
  // gathers the new keys into a new level, runs the merges due, grows the
  // buffers and gathers the scratch states. Changes nothing: an
  // rmm::out_of_memory, or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED (more groups than a
  // ::cudf::size_type counts, or the spatial SDK's refusal), leaves the state
  // as it was.
  [[nodiscard]] Update prepare(Env& env, ::cudf::table_view keys) const;
  // Writes `update`'s scratch rows into the carried buffers that install()
  // makes the state (in place unless they grew). Allocates nothing; a launch
  // error is StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE).
  void write(Env& env, Update& update);
  // Makes `update`'s levels, buffers and group count the state.
  void install(Update&& update) noexcept;

  // The id of each row of `keys` (grouping-key columns): INT32 from the
  // Env's resource. A row whose key has no id is
  // StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE).
  [[nodiscard]] std::unique_ptr<::cudf::column> ids(Env& env, ::cudf::table_view keys) const;
  // Component `component` of ORDERED aggregate `aggregate`'s state at `ids`
  // (INT32 in [0, groups())): a non-null FLOAT64 column.
  [[nodiscard]] std::unique_ptr<::cudf::column> gather(Env& env, ::cudf::column_view ids,
                                                     std::size_t aggregate, int component) const;
  // Drops every group.
  void clear() noexcept;

  [[nodiscard]] ::cudf::size_type groups() const noexcept { return groups_; }
  [[nodiscard]] std::size_t levels() const noexcept { return levels_.levels(); }
  [[nodiscard]] ::cudf::size_type capacity() const noexcept { return capacity_; }

 private:
  // Allocates `update`'s carried buffers at `rows` rows and copies the
  // carried states into them; `update.capacity_` becomes `rows`.
  void grow(Env& env, Update& update, std::uint64_t rows) const;
  std::size_t aggregates_{};
  // Ids are the levels' ids: groups_ is their size.
  KeyLevels levels_;
  std::vector<Carried> carried_;
  ::cudf::size_type groups_{};
  ::cudf::size_type capacity_{};
};

}
