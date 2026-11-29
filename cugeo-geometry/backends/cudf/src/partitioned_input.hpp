// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "execute_preflight.hpp"
#include "execution_binding.hpp"
#include "provider_lifecycle.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail {

class PartitionCache;

// Pure header validation against the execute descriptor; no callback runs.
// Partitioned inputs are distinct, and none is the streamed input.
void validate_partition_streams(cugeo_geometry_cudf_execute_desc const& descriptor,
                                cugeo_geometry_cudf_table_chunk_stream const* stream,
                                std::span<cugeo_geometry_cudf_table_partition_stream const> partitions);

class PartitionedInput final {
 public:
  // `first` is the execution's first binding (from the descriptor's
  // tables); it names the binding slot of every descriptor input. The
  // partition cache retains a failed lease release in retained_leases, the
  // account of context's native state.
  PartitionedInput(cugeo_geometry_cudf_context* context, RetainedLeases retained_leases, cugeo_geometry_cudf_program* program,
                   cugeo_geometry_cudf_execute_desc const& descriptor,
                   cugeo_geometry_cudf_table_partition_stream const& partitions,
                   ProgramTableBinding const& first, std::pmr::memory_resource* resource,
                   StageProgramBinder const* stage_binder);
  PartitionedInput(PartitionedInput const&) = delete;
  PartitionedInput& operator=(PartitionedInput const&) = delete;
  ~PartitionedInput();

  // The binding input slots this input fills: one per Read that binds the
  // partitioned table.
  [[nodiscard]] std::span<std::size_t const> slots() const noexcept { return filled_; }
  [[nodiscard]] bool fills(std::size_t slot) const noexcept {
    return std::find(filled_.begin(), filled_.end(), slot) != filled_.end();
  }
  [[nodiscard]] std::uint64_t total_rows() const noexcept { return total_rows_; }

  // Starts a scan: retires `stream`, releases the current partition and,
  // unless the scan replays the cache, rewinds the producer when a partition
  // was pulled from it since the last rewind (the first scan starts there).
  void begin_scan(::cuda::stream_ref stream);
  // Whether partitions are copied off the device as they are first pulled
  // (default) so that every scan after a complete one replays the copies
  // instead of the producer. A partition the copy cannot hold (a host
  // column, no room on the host or the disk) ends caching; the producer
  // serves every scan then. Set before the first scan.
  void cache_partitions(bool enabled) noexcept { cache_enabled_ = enabled; }
  // Whether the consumer reads the input more than once (a scan per streamed
  // frame). An input read once is not copied: the copy would never be
  // replayed. Set before the first scan.
  void expect_rescans(bool rescans) noexcept { rescans_expected_ = rescans; }
  // Retires `stream`, releases the current partition and pulls the next one,
  // bound with every other input at its table in `current` (the binding the
  // consumer reads at the moment). False at the end of the scan, after
  // checking the scan covered exactly total_rows in the first scan's
  // boundaries.
  bool next(::cuda::stream_ref stream, ProgramTableBinding const& current);
  // Retires `stream` and releases the current partition (it holds the
  // tables of every input it was bound with).
  void release(::cuda::stream_ref stream);
  // Retires `stream` and drops the current partition's binding, which holds
  // the tables of every input it was bound with, keeping only its own table
  // alive until the next pull or release: what was read from it stays valid
  // while the other inputs move on. binding() is unavailable until the next
  // pull.
  void detach(::cuda::stream_ref stream);
  struct Bookmark final {
    std::size_t pulled{};
    std::size_t index{};
    std::uint64_t first{};
    std::uint64_t rows{};
    std::uint64_t revision{};
    bool current{};
    bool detached{};
    bool ended{};
  };
  [[nodiscard]] Bookmark bookmark() const noexcept {
    return {pulled_, index_, first_, rows_, position_revision_,
            binding_ != nullptr || detached_ != nullptr, detached_ != nullptr, ended_};
  }
  void rebind_current(::cuda::stream_ref stream, ProgramTableBinding const& current);
  void restore(::cuda::stream_ref stream, ProgramTableBinding const& current,
               Bookmark const& bookmark);
  // Whether the scan has rows it has not pulled yet.
  [[nodiscard]] bool rows_remaining() const noexcept { return scanned_rows_ < total_rows_; }

  // The current partition: its binding, ordinal in the scan, first dataset
  // row and rows.
  [[nodiscard]] ProgramTableBinding const& binding() const;
  [[nodiscard]] std::size_t index() const noexcept { return index_; }
  [[nodiscard]] std::uint64_t first_source_row() const noexcept { return first_; }
  [[nodiscard]] std::uint64_t rows() const noexcept { return rows_; }

  // Completed scans and partitions pulled over the execution.
  [[nodiscard]] std::uint64_t scans() const noexcept { return scans_; }
  [[nodiscard]] std::uint64_t pulls() const noexcept { return pulls_; }
  // Partitions in a complete scan (0 before the first scan ends).
  [[nodiscard]] std::size_t partitions() const noexcept {
    return boundaries_complete_ ? boundaries_.size() : 0;
  }

  // As StreamedInputFeed: time in the producer, and relief for a pull the
  // producer refuses for device memory (pulled again while it frees any).
  void account_input_advance(double* sink) noexcept { advance_sink_ = sink; }
  // The execution's retained exports, released whenever this input retires
  // the execution stream (input_retirement.hpp); null releases none. Read
  // only by the calls that retire input; the caller makes none of them after
  // the retention ends.
  void release_on_retire(cugeo::geometry::cudf_interop::stream_retention* retained) noexcept {
    retained_ = retained;
  }
  void reclaim_on_exhaustion(std::uint64_t (*reclaim)(void*), void* state) noexcept {
    reclaim_ = reclaim;
    reclaim_state_ = state;
  }
  [[nodiscard]] std::uint64_t reclaims() const noexcept { return reclaims_; }
  // Partitions served from the cache over the execution.
  [[nodiscard]] std::uint64_t restores() const noexcept;
  // Unwinding with a partition bound first retires `stream`; if that fails
  // the partition is abandoned and the context quarantined instead.
  void retire_on_failure(::cuda::stream_ref stream, void (*quarantine)(void*) noexcept,
                         void* state) noexcept {
    retirement_stream_ = stream;
    quarantine_ = quarantine;
    quarantine_state_ = state;
  }

 private:
  void retire(::cuda::stream_ref stream);
  // A table for the scan's next partition from the producer (`first` its
  // first dataset row; null at the end of the scan) or from the cache.
  cugeo_geometry_cudf_table* pull(::cuda::stream_ref stream, std::uint64_t& first, cugeo_geometry_cudf_status& status,
                    cugeo_geometry_cudf_diagnostic& diagnostic);
  cugeo_geometry_cudf_table* restore(::cuda::stream_ref stream);
  // Copies the bound partition into the cache when it is the next one the
  // cache lacks.
  void store(::cuda::stream_ref stream);
  bool replayable() const noexcept;
  std::unique_ptr<ProgramTableBinding> bind_table(cugeo_geometry_cudf_table* table,
                                                ProgramTableBinding const& current);

  cugeo_geometry_cudf_context* context_{};
  RetainedLeases retained_leases_;
  cugeo_geometry_cudf_program* program_{};
  cugeo_geometry_cudf_execute_desc descriptor_{};
  std::pmr::vector<cugeo_geometry_cudf_execution_input> inputs_;
  std::pmr::vector<std::pmr::vector<std::uint8_t>> input_ids_;
  // The binding slot of each descriptor input.
  std::pmr::vector<std::size_t> slots_;
  cugeo_geometry_cudf_table_partition_stream const* stream_{};
  std::pmr::memory_resource* resource_{};
  StageProgramBinder const* stage_binder_{};
  // The descriptor inputs that bind the partitioned table, and their slots;
  // slot_ is the first.
  std::pmr::vector<std::size_t> ordinals_;
  std::pmr::vector<std::size_t> filled_;
  std::size_t slot_{};
  std::uint64_t total_rows_{};
  std::unique_ptr<ProgramTableBinding> binding_;
  // The current partition's table while its binding is detached (one
  // reference).
  cugeo_geometry_cudf_table* detached_{};
  std::size_t index_{};
  std::uint64_t first_{};
  std::uint64_t rows_{};
  // Rows of the scan so far and partitions pulled in it.
  std::uint64_t scanned_rows_{};
  std::size_t pulled_{};
  bool ended_{};
  std::uint64_t position_revision_{};
  std::pmr::vector<std::uint64_t> boundaries_;
  bool boundaries_complete_{};
  std::uint64_t scans_{};
  std::uint64_t pulls_{};
  double* advance_sink_{};
  std::uint64_t (*reclaim_)(void*){};
  void* reclaim_state_{};
  cugeo::geometry::cudf_interop::stream_retention* retained_{};
  std::uint64_t reclaims_{};
  ::cuda::stream_ref retirement_stream_{cudaStream_t{}};
  void (*quarantine_)(void*) noexcept {};
  void* quarantine_state_{};
  // The producer was pulled since its last rewind.
  bool producer_pulled_{};
  bool cache_enabled_{true};
  bool rescans_expected_{true};
  std::unique_ptr<PartitionCache> cache_;
  // The current scan replays the cache.
  bool replaying_{};
};

}
