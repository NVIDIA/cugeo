// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once


#include "context_core.hpp"

#include "cugeo/geometry/cudf/api.h"

#include <cuda/stream_ref>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace cugeo::geometry::cudf::detail {

class NativeContextState;

// Checks a decode's options and rejections: options is zero or
// CUGEO_GEOMETRY_CUDF_DECODE_ADMIT_REJECTED (CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO otherwise) and
// rejections is present exactly under the option (CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT),
// with its struct_size (CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) and zero reserved fields
// (CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO). Clears rejections and returns whether the option
// is set. subject names the decode in the diagnostics.
bool admit_rejected(cugeo_geometry_cudf_decode_options options, cugeo_geometry_cudf_decode_rejections* rejections,
                    std::string_view subject);

// The rows of a decode's statuses at or above its first failure.
struct FlaggedRows final {
  std::uint64_t rows{};
  std::uint64_t first_row{};
  std::uint8_t first_status{};  // the status of first_row
  std::uint64_t refusal_row{};
  std::uint8_t refusal_status{};
};

// Rewrites the first rows bytes of statuses (device memory on native's
// device, complete on stream) in place into a mask: a status at least
// first_failure stays under keep_status and is 1 otherwise; other rows are 0.
// Queues normalization and a device summary. The returned buffer must remain
// live through complete_rejected_rows; no host read or wait occurs here.
std::unique_ptr<rmm::device_buffer> enqueue_rejected_rows(NativeContextState& native, rmm::device_buffer& statuses,
                               std::uint64_t rows, std::uint8_t first_failure,
                               bool keep_status, std::uint64_t refusal_statuses,
                               ::cuda::stream_ref stream);
// Downloads a queued summary and retires stream, including when summary is
// null and retire_empty is true (a source's empty or strict decode).
// Returns count, lowest row/status and refusal.
FlaggedRows complete_rejected_rows(rmm::device_buffer const* summary, ::cuda::stream_ref stream,
                                   bool retire_empty = false);

// A decode's rejections until its call succeeds. The destructor releases
// the owner reference of a record never handed to the caller, so a call that
// fails after its decode leaves the caller's record as for no rejected row.
class PendingRejections final {
 public:
  PendingRejections() noexcept;
  PendingRejections(PendingRejections const&) = delete;
  PendingRejections& operator=(PendingRejections const&) = delete;
  ~PendingRejections();

  // Holds mask (the decode's rows bytes, allocated from the input
  // resource of context's native state, with flagged.rows nonzero) with one
  // owner reference, which retains context, the count, the lowest row,
  // status and message (truncated to the record).
  void hold(cugeo_geometry_cudf_context& context, std::unique_ptr<rmm::device_buffer> mask,
            std::uint64_t rows, FlaggedRows const& flagged, cugeo_geometry_cudf_status status,
            std::string_view message, cugeo_geometry_cudf_rejection_encoding encoding = CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM);
  // Moves the record, and its owner reference, to the caller's output.
  void publish(cugeo_geometry_cudf_decode_rejections& output) noexcept;

 private:
  cugeo_geometry_cudf_decode_rejections record_;
};

// Producer-owned normalized WKB feedback. The mask remains on the execution
// stream until completion or transfer into PendingRejections; composing a
// source's masks needs no external owner or release callback.
struct WkbRejections final {
  std::unique_ptr<rmm::device_buffer> mask;
  FlaggedRows flagged;
  cugeo_geometry_cudf_status status{};
  std::string message;
};

// Admitted WKB decode with normalized rejection bytes queued on native's
// execution stream. Caller holds the primary scope and retires that stream
// before publishing geometry or rejections. Returns one geometry reference;
// rejections is empty on entry and receives producer-owned feedback.
cugeo_geometry_cuda_geometry* decode_wkb_admitted(NativeContextState& native,
    cugeo_geometry_cuda_cuda_wkb_column_desc const& input, cugeo_geometry_cuda_geometry_info* info, WkbRejections& rejections);

}
