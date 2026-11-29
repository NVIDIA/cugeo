// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "execute_preflight.hpp"
#include "execution_binding.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// Pure header validation of a caller-supplied chunk stream against the execute
// descriptor it accompanies. No callback is invoked.
void validate_chunk_stream(cugeo_geometry_cudf_execute_desc const& descriptor,
                           cugeo_geometry_cudf_table_chunk_stream const& stream);

// Binding slots of every Read naming `table`; fails when none does.
[[nodiscard]] std::pmr::vector<std::size_t> streamed_input_slots(
    ProgramTableBinding const& binding, cugeo_geometry_cudf_table const* table,
    std::pmr::memory_resource* resource);

// The chunks of one execution input group. A complete (non-streamed) execution is
// the one-chunk case: the feed yields the preflight binding and then ends, so
// streaming operators run one code path for both.
//
// Every streamed chunk is re-admitted through the complete execute preflight
// with every execution input naming the streamed table replaced. Each Read
// keeps its own fields and source facts; inputs naming other tables keep
// their original tables. Chunks are contiguous in the source row domain and
// cover exactly the declared total row count.
class StreamedInputFeed final {
 public:
  explicit StreamedInputFeed(std::unique_ptr<ProgramTableBinding> complete);
  StreamedInputFeed(cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program,
                    cugeo_geometry_cudf_execute_desc const& descriptor,
                    cugeo_geometry_cudf_table_chunk_stream const& stream,
                    std::unique_ptr<ProgramTableBinding> first,
                    std::pmr::memory_resource* resource,
                    StageProgramBinder const* stage_binder = nullptr);
  StreamedInputFeed(StreamedInputFeed const&) = delete;
  StreamedInputFeed& operator=(StreamedInputFeed const&) = delete;
  ~StreamedInputFeed();

  [[nodiscard]] bool streamed() const noexcept { return stream_ != nullptr; }
  // Binding of the current chunk. Field resolutions made from it (and views
  // of the chunk's columns and geometry) are invalid after advance() and
  // after rewind(): an operator re-resolves every field per chunk, in every
  // pass.
  [[nodiscard]] ProgramTableBinding const& binding() const;
  [[nodiscard]] std::uint64_t chunk() const noexcept { return chunk_; }
  [[nodiscard]] std::uint64_t first_source_row() const noexcept {
    return first_source_row_;
  }
  // Row counts are defined once select_streamed_input() named the input.
  [[nodiscard]] std::uint64_t chunk_rows() const noexcept { return chunk_rows_; }
  // Rows of every chunk before the current one.
  [[nodiscard]] std::uint64_t consumed_rows() const noexcept {
    return consumed_rows_;
  }
  // Rows across the complete input (all chunks).
  [[nodiscard]] std::uint64_t total_rows() const noexcept { return total_rows_; }
  // Names the binding input slot the operator reduces chunk by chunk. For a
  // streamed feed this fails closed unless the slot belongs to its table group;
  // for a complete input it records that input's rows as the only chunk.
  void select_streamed_input(std::size_t input_index);
  // Retires all device work on `stream` (it may read the current chunk),
  // releases the current chunk, and pulls the next one. Returns false at the
  // end of the input after verifying exact coverage.
  bool advance(::cuda::stream_ref stream);
  // Whether rewind() may be called: a complete input always, a streamed one
  // when its producer declared CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE.
  [[nodiscard]] bool rewindable() const noexcept;
  // Retires all device work on `stream`, releases the current chunk, rewinds
  // the producer and binds the first chunk again, so a second pass sees the
  // same chunks from chunk() == 0. Every later pass must repeat the chunk
  // boundaries of the passes before it (the producer contract): a chunk
  // whose row count differs, or a pass ending at another chunk count, fails
  // with CUGEO_GEOMETRY_CUDF_CONTRACT_MISMATCH, since operators that keep per-chunk state
  // across passes would otherwise pair it with other rows. Only valid when rewindable(). Only
  // `stream` (the execution stream) is synchronized: work the caller
  // enqueued on any other stream that reads the chunk must already be
  // retired.
  void rewind(::cuda::stream_ref stream);
  struct Bookmark final {
    std::uint64_t chunk{};
    std::uint64_t first{};
    std::uint64_t rows{};
    bool finished{};
  };
  [[nodiscard]] Bookmark bookmark() const noexcept {
    return {chunk_, first_source_row_, chunk_rows_, finished_};
  }
  // Re-admits a validated prefix without executing consumers.
  [[nodiscard]] std::uint64_t restore(::cuda::stream_ref stream, Bookmark const& bookmark);
  // Completed rewinds of a streamed input (a complete input's rewind is a
  // no-op and is not counted). Pass p >= 1 scans the chunks again.
  [[nodiscard]] std::uint64_t rewinds() const noexcept { return rewinds_; }
  // The current chunk's binding, for result publication after the last chunk.
  [[nodiscard]] std::unique_ptr<ProgramTableBinding> take_binding();
  // Unwinding with a live chunk first retires `stream`; if that fails, the
  // chunk's allocations may still be read by in-flight work, so the binding is
  // abandoned and the context quarantined instead of released.
  void retire_on_failure(::cuda::stream_ref stream,
                         void (*quarantine)(void*) noexcept,
                         void* quarantine_state) noexcept;
  // Observes each chunk boundary once, including a tail first reached after
  // a mid-input rewind. Replayed prefixes add no duplicate observations.
  void observe_chunks(void (*observer)(void*, std::uint64_t rows),
                      void* observer_state) noexcept {
    observer_ = observer;
    observer_state_ = observer_state;
  }
  // Optional accounting of the time advance() spends in the producer pulling
  // the next chunk (its read and decode), added to `*sink`. Retiring the
  // previous chunk's device work and re-admitting the next chunk remain the
  // operator's own time.
  void account_input_advance(double* sink) noexcept { advance_sink_ = sink; }
  // The execution's retained exports, released whenever this input retires
  // the execution stream (input_retirement.hpp); null releases none. Read
  // only by the calls that retire input; the caller makes none of them after
  // the retention ends.
  void release_on_retire(cugeo::geometry::cudf_interop::stream_retention* retained) noexcept {
    retained_ = retained;
  }
  // Optional relief for a pull the producer refuses with
  // CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED: `reclaim` frees device memory (the consumer's
  // own state) and returns the bytes it freed; the same chunk is pulled
  // again while it frees any.
  void reclaim_on_exhaustion(std::uint64_t (*reclaim)(void*), void* reclaim_state) noexcept {
    reclaim_ = reclaim;
    reclaim_state_ = reclaim_state;
  }
  // Pulls the producer refused for device memory and that were retried.
  [[nodiscard]] std::uint64_t reclaims() const noexcept { return reclaims_; }
  // Measures the current and subsequent streamed chunks. Bytes include
  // CUDA-resident column buffers and geometry bytes from `spatial_context`.
  // Complete inputs are excluded.
  void measure_chunks(void* spatial_context);
  // The largest chunk measured so far (0: none).
  [[nodiscard]] std::uint64_t largest_chunk_bytes() const noexcept {
    return largest_chunk_bytes_;
  }

 private:
  // Pulls and admits the chunk that must start at `expected_first`. Returns
  // false at the end of the stream, which is only valid when `complete`.
  bool pull(std::uint64_t expected_first, bool complete);
  // Records the current chunk's rows on the first pass that reaches it and
  // checks them against that record on every later pass.
  void check_boundary();
  // At the end of a pass: a pass after rewind() must end at the chunk count
  // of the first complete pass.
  void check_pass_end();

  std::unique_ptr<ProgramTableBinding> binding_;
  cugeo_geometry_cudf_context* context_{};
  cugeo_geometry_cudf_program* program_{};
  cugeo_geometry_cudf_execute_desc descriptor_{};
  std::pmr::vector<cugeo_geometry_cudf_execution_input> inputs_;
  std::pmr::vector<std::pmr::vector<std::uint8_t>> input_ids_;
  cugeo_geometry_cudf_table_chunk_stream const* stream_{};
  std::pmr::memory_resource* resource_{};
  StageProgramBinder const* stage_binder_{};
  std::size_t streamed_slot_{};
  std::pmr::vector<std::size_t> ordinals_;
  std::uint64_t chunk_{};
  std::uint64_t first_source_row_{};
  std::uint64_t chunk_rows_{};
  std::uint64_t consumed_rows_{};
  std::uint64_t total_rows_{};
  std::uint64_t rewinds_{};
  std::uint64_t observed_prefix_{};
  // Rows of each chunk index, from the first pass that reached it.
  std::pmr::vector<std::uint64_t> boundaries_;
  // Some pass reached the end of the stream, so boundaries_ is complete.
  bool boundaries_complete_{};
  bool finished_{};
  ::cuda::stream_ref retirement_stream_{cudaStream_t{}};
  void (*quarantine_)(void*) noexcept {};
  void* quarantine_state_{};
  void (*observer_)(void*, std::uint64_t){};
  void* observer_state_{};
  double* advance_sink_{};
  cugeo::geometry::cudf_interop::stream_retention* retained_{};
  std::uint64_t (*reclaim_)(void*){};
  void* reclaim_state_{};
  std::uint64_t reclaims_{};
  void* spatial_context_{};
  std::uint64_t largest_chunk_bytes_{};
  void measure_current_chunk() noexcept;
};

}
