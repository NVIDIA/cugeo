// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: one SDK Arrow C Device geometry export, released on destruction, and
// the zero-copy libcudf views over its WKB, WKT and bbox arrays.
// Does not own: what is exported or where it goes, or the encodings
// (cugeo-geometry-cuda include/cugeo/geometry/cuda/cuda_interop/geometry_export.h).
#pragma once
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/arrow_c_device.h>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <array>
#include <cstdint>
#include <span>

namespace cugeo::geometry::cudf_interop {
// A device buffer an export writes: at most bytes bytes from data, and,
// when written is not null, as many as the device word *written holds once
// the export's work is done; otherwise all bytes.
struct export_span {
  const void* data = nullptr;
  uint64_t bytes = 0;
  const uint64_t* written = nullptr;
};

// The buffers a stream-ordered WKB export writes, in Arrow buffer order
// (validity bitmap, offsets, payload), and its failure word: while that word
// is nonzero once the export's work is done, no buffer holds readable bytes.
struct wkb_export_spans {
  std::array<export_span, 3> buffers{};
  const uint64_t* failure = nullptr;
};

// Owns the ArrowSchema and ArrowDeviceArray of an export and the SDK context
// whose budget the export's device storage is charged to. The storage is freed
// when the array is released, without ordering after any stream: every reader
// must have completed first. Not copyable.
class geometry_export final {
 public:
  geometry_export() noexcept;
  geometry_export(const geometry_export&) = delete;
  geometry_export& operator=(const geometry_export&) = delete;
  ~geometry_export();

  // Releases the array, then the schema. True when both roots are released
  // afterwards: a release callback that leaves its root live keeps the
  // storage it names.
  bool reset() noexcept;
  // Test seam: releases the current roots, then owns schema and array as
  // given. Any roots whose release callbacks free what they name are accepted;
  // info and context are taken as stated, not checked against the roots.
  void adopt_for_test(cugeo_geometry_cuda_context* context, ArrowSchema schema, ArrowDeviceArray array,
                      const cugeo_geometry_cuda_geometry_export_info& info) noexcept;
  // Releases the current roots, then exports rows [first_row, first_row +
  // row_count) of geometry with cugeo_geometry_cuda_geometry_export_arrow_device (encoding
  // CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_*, flags CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_*, geometry_type the
  // declared GeoArrow type of the descriptor, 0 for none, decimal_digits the
  // WKT maxdecimaldigits, 0 outside WKT). The call blocks: on CUGEO_GEOMETRY_CUDA_SUCCESS
  // the buffers are ready on every stream. Returns the SDK status with
  // diagnostic filled; a failure leaves the roots released. effective_srids
  // follows the SDK descriptor: a device span local to this range, EWKB only,
  // ready before the call and borrowed through return. Empty retains identity.srid.
  [[nodiscard]] cugeo_geometry_cuda_status run(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry, uint32_t encoding,
                                 uint32_t flags, uint64_t first_row, uint64_t row_count,
                                 uint32_t geometry_type, uint32_t decimal_digits,
                                 std::span<const int32_t> effective_srids,
                                 cugeo_geometry_cuda_diagnostic* diagnostic);
  // Releases the current roots, then enqueues the WKB export (flags
  // CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_*) of rows [first_row, first_row + row_count) of
  // geometry on stream without a host wait (the stream-ordered call of
  // cuda_interop/common.h). outcome names CUGEO_GEOMETRY_CUDA_STREAM_OUTCOME_WORDS device
  // words that receive the failure word, the NULL row count and the payload
  // bytes; the buffers are readable on stream after the export's work, and
  // only when the failure word is zero. array().null_count is -1 and info()
  // carries rows and the allocation only. Releasing the export waits for its
  // device work while it is pending. Returns the SDK status of the enqueue
  // with diagnostic filled; a failure leaves the roots released.
  // effective_srids follows the SDK descriptor and stream readiness, and stays
  // live and immutable until the export completes. Empty retains identity.srid.
  [[nodiscard]] cugeo_geometry_cuda_status enqueue_wkb(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* geometry,
                                         uint32_t flags, uint64_t first_row, uint64_t row_count,
                                         CUstream stream, uint64_t* outcome,
                                         std::span<const int32_t> effective_srids,
                                         cugeo_geometry_cuda_diagnostic* diagnostic);

  // The buffers of the stream-ordered WKB export this object holds, as the
  // SDK lays them out: ceil(rows / 512) 64-byte validity blocks, rows + 1
  // offsets of the schema's width, and the payload to the end of the
  // export's allocation, of which the outcome's payload word counts the
  // bytes written. rows is array().length. Throws std::invalid_argument
  // when it holds no stream-ordered WKB export, and std::runtime_error when
  // the SDK's array breaks that layout: a format other than "z" or "Z", other
  // than three buffers or a nonzero offset, or spans that are not disjoint,
  // in buffer order, within the export's allocation.
  [[nodiscard]] wkb_export_spans written_wkb() const;

  [[nodiscard]] const cugeo_geometry_cuda_geometry_export_info& info() const noexcept { return info_; }
  [[nodiscard]] const ArrowSchema& schema() const noexcept { return schema_; }
  [[nodiscard]] const ArrowArray& array() const noexcept { return array_.array; }
  // The context whose budget the export's storage is charged to.
  [[nodiscard]] cugeo_geometry_cuda_context* context() const noexcept { return context_; }

 private:
  cugeo_geometry_cuda_context* context_ = nullptr;
  ArrowSchema schema_{};
  ArrowDeviceArray array_{};
  cugeo_geometry_cuda_geometry_export_info info_{};
  // The outcome words of a stream-ordered export; null otherwise.
  const uint64_t* outcome_ = nullptr;
};

// A STRING view over the Binary or Utf8 array of a WKB, EWKB, ORDER_KEY or WKT export, with
// offsets of offsets_type: INT64 by default, INT32 for an export with
// CUGEO_GEOMETRY_CUDA_GEOMETRY_EXPORT_INT32_OFFSETS. No copy: the view is valid while the
// export lives.
[[nodiscard]] ::cudf::column_view export_wkb_view(const ArrowArray& array, ::cudf::type_id offsets_type);

// A STRUCT view of float64 children over the array of a BBOX export. No copy:
// the view is valid while the export lives.
[[nodiscard]] ::cudf::column_view export_bbox_view(const ArrowArray& array);
} // namespace cugeo::geometry::cudf_interop
