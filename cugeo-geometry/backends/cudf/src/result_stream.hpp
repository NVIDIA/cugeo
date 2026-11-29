// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "context_core.hpp"
#include "ref_counted.hpp"
#include "cugeo/geometry/cudf/api.h"

#include <cstdint>
#include <memory>
#include <memory_resource>

namespace cugeo::geometry::cudf::detail {
class ResultStreamCore;
}

// A result stream (cugeo_geometry_cudf_execute_result_stream). It retains its context;
// the core owns the execution and the thread that runs it.
struct cugeo_geometry_cudf_result_stream final : cugeo::geometry::cudf::detail::RefCounted {
  cugeo_geometry_cudf_result_stream(std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
                      std::unique_ptr<cugeo::geometry::cudf::detail::ResultStreamCore> core);

  [[nodiscard]] cugeo_geometry_cudf_context* context() const noexcept { return context_; }
  [[nodiscard]] std::uint64_t creator_pid() const noexcept { return creator_pid_; }
  [[nodiscard]] cugeo::geometry::cudf::detail::ResultStreamCore& core() const noexcept { return *core_; }
  [[nodiscard]] std::pmr::memory_resource* resource_for_destroy() const noexcept {
    return resource();
  }

 private:
  void destroy() noexcept override;

  cugeo_geometry_cudf_context* context_{};
  std::uint64_t creator_pid_{};
  std::unique_ptr<cugeo::geometry::cudf::detail::ResultStreamCore> core_;
};

namespace cugeo::geometry::cudf::detail {

// Test seams of the result streams of this process (null: none). Set and
// read them while no stream runs.
struct ResultStreamTestHooks final {
  // In: rows per batch (0: the stream's own choice); the 1-based batch
  // whose construction fails with CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE (0: none); and the
  // fewest rows whose batch construction fails with rmm::out_of_memory (0:
  // none).
  std::uint64_t batch_rows{};
  std::uint64_t fail_batch{};
  std::uint64_t out_of_memory_rows{};
  // In/out: how many of the next retirement synchronizations of non-empty
  // batches (a batch's, then its cleanup's after a failure) fail as out of
  // device memory, each with the CUDA last error set; counted down as they
  // fail.
  std::uint64_t failed_retirements{};
  // Out: the pair-join pages (SPATIAL_JOIN, EQUI_JOIN, KNN_JOIN) emitted when
  // the first batch was published and when the execution ended, the
  // batches built again smaller (over chunk_read_limit or out of device
  // memory), every batch construction tried (published, rebuilt, or
  // discarded to grow), and the largest batch's retained device bytes.
  std::uint64_t join_pages_at_first_batch{};
  std::uint64_t join_pages{};
  std::uint64_t rebuilt_batches{};
  std::uint64_t built_batches{};
  std::uint64_t largest_batch_bytes{};
};
void set_result_stream_test_hooks(ResultStreamTestHooks* hooks) noexcept;

// The entry points behind the public calls; each throws StatusError.
[[nodiscard]] cugeo_geometry_cudf_result_stream* create_result_stream(cugeo_geometry_cudf_context* context,
                                                        cugeo_geometry_cudf_program* program,
                                                        cugeo_geometry_cudf_execute_desc const* descriptor,
                                                        std::uint64_t chunk_read_limit);
[[nodiscard]] cugeo_geometry_cudf_result* result_stream_next(cugeo_geometry_cudf_result_stream* stream);
void result_stream_close(cugeo_geometry_cudf_result_stream* stream);
[[nodiscard]] cugeo_geometry_cudf_result_stream_info result_stream_info(cugeo_geometry_cudf_result_stream* stream);
// The stream's schema: a zero-row result the stream owns (the caller borrows
// it until the stream is closed or released).
[[nodiscard]] cugeo_geometry_cudf_result* result_stream_schema(cugeo_geometry_cudf_result_stream* stream);

}
