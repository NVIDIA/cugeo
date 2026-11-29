// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Cache reuse requires both source identity and row-selection identity.

#include "prepared_geometry.hpp"
#include "spatial_status.hpp"
#include "stage_plan/stage_values.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// Whether a frame dense over its geometry, without group keys, uses an index
// prepared for the same rows elsewhere (kShare): a prepared geometry
// object's retained one, else one another holder prepared in this execution
// and still holds (Env::region_indexes); or prepares one of its own and
// shares it with nothing (kPrivate).
enum class IndexSharing : std::uint8_t { kShare, kPrivate };

class RegionIndex final {
 public:
  // The SDK status of the provider call whose failure made the last
  // prepare() throw, and whether that call published its output anyway;
  // CUGEO_GEOMETRY_CUDA_SUCCESS when prepare() did not throw on a provider status.
  struct ProviderFailure final {
    cugeo_geometry_cuda_status status{CUGEO_GEOMETRY_CUDA_SUCCESS};
    bool published{};
  };

  RegionIndex() = default;
  RegionIndex(RegionIndex const&) = delete;
  RegionIndex& operator=(RegionIndex const&) = delete;
  ~RegionIndex();

  // Prepares the index over `geometry` (a region operand of `frame`); `what`
  // names the join in provider-call subjects ("spatial join"). A frame or
  // geometry without rows prepares nothing (empty()). Counts nothing in Env
  // telemetry beyond its provider calls and Env::prepared_index_hits; a
  // shared index lives until its last holder resets or is destroyed.
  // `keys` (INT64, frame-aligned) are the index's group keys (a region
  // self-join's); without them each geometry row is its own key. Either way
  // the key version is the geometry's identity. kPrivate never uses or
  // retains a prepared geometry object's index: the index's reuse count
  // then counts only this holder's consumers. A throw leaves prepared()
  // set; reset() before preparing again.
  void prepare(Env& env, Frame const& frame, GeometryColumn const& geometry,
               std::string const& what,
               std::optional<::cudf::column_view> keys = std::nullopt,
               IndexSharing sharing = IndexSharing::kShare);

  // Registers this holder's index, prepared over every row of `geometry`
  // without keys, in Env::region_indexes, so a later kShare prepare over the
  // same geometry version reuses it (a kPrivate index included: from then on
  // its reuse count also counts that holder's consumers). Nothing when the
  // index is not over `geometry`'s version, sharing is off, or it is already
  // registered; another holder's live entry stays.
  void share(Env& env, GeometryColumn const& geometry);

  [[nodiscard]] bool prepared() const noexcept { return prepared_; }
  // No index was prepared here: it is a prepared geometry object's retained
  // one, or another holder's of this execution (IndexSharing::kShare).
  [[nodiscard]] bool reused() const noexcept { return reused_; }
  // Another holder holds the index too, so reset() frees no device memory.
  [[nodiscard]] bool shared() const noexcept { return index_.use_count() > 1; }
  // Back to unprepared, releasing the index (a partitioned region input's
  // next partition, or the same rows uploaded again).
  void reset() noexcept;
  // The frame the index was prepared for (runs must present the same one).
  [[nodiscard]] Frame const* frame() const noexcept { return frame_; }
  // Nothing indexed: no frame rows or no geometry rows.
  [[nodiscard]] bool empty() const noexcept { return index_ == nullptr; }
  [[nodiscard]] cugeo_geometry_cuda_index* index() const noexcept { return index_.get(); }
  [[nodiscard]] cugeo_geometry_cuda_index_info const& info() const noexcept { return info_; }
  // Frame row i reads geometry row i.
  [[nodiscard]] bool dense() const noexcept { return dense_; }
  // Geometry row -> frame position (INT32, -1 outside the frame), when the
  // frame is sparse and no geometry row repeats.
  [[nodiscard]] std::shared_ptr<::cudf::column> const& inverse() const noexcept {
    return inverse_;
  }
  // The frame's geometry row per position (INT32), when rows repeat, and
  // the largest repetition (1 otherwise).
  [[nodiscard]] std::shared_ptr<::cudf::column> const& repeated_rows() const noexcept {
    return repeated_rows_;
  }
  [[nodiscard]] std::uint64_t multiplicity() const noexcept { return multiplicity_; }
  [[nodiscard]] ProviderFailure const& failure() const noexcept { return failure_; }

  // Turns `rows` (INT32 geometry rows of this index's geometry, one per
  // pair) into positions of the frame the index was prepared for. When the
  // frame repeats geometry rows each pair becomes one pair per frame row of
  // its geometry row, and `other` (INT32, the pairs' other side) is gathered
  // along.
  void to_frame(Env& env, std::unique_ptr<::cudf::column>& rows,
                std::unique_ptr<::cudf::column>& other) const;

 private:
  struct IndexRelease final {
    void operator()(cugeo_geometry_cuda_index* index) const noexcept { cugeo_geometry_cuda_index_release(index); }
  };

  bool prepared_{};
  bool reused_{};
  Frame const* frame_{};
  bool dense_{};
  std::vector<std::int64_t> keys_;
  std::vector<std::uint8_t> key_validity_;
  cugeo::geometry::cuda::result selection_;
  std::shared_ptr<cugeo_geometry_cuda_index> index_;
  // The entry of Env::region_indexes this holder took or registered index_
  // under (null: none); the last holder erases it when it lets go.
  std::map<RegionIndexKey, std::weak_ptr<cugeo_geometry_cuda_index>>* registry_{};
  RegionIndexKey registered_{};
  void release_index() noexcept;
  PreparedIndexLease lease_;
  cugeo_geometry_cuda_index_info info_{};
  std::shared_ptr<::cudf::column> inverse_;
  std::shared_ptr<::cudf::column> repeated_rows_;
  std::uint64_t multiplicity_{1};
  ProviderFailure failure_{};
};

}
