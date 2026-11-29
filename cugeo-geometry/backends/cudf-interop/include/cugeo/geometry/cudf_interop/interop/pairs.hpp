// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: borrowing an SDK pair page's row maps on a consumer stream and device
// gathers of projected columns by those maps.
// Does not own: pair generation, spatial meaning or page sizing.
#pragma once
#include <cugeo/geometry/cudf_interop/contracts/columns.hpp>
#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cudf/table/table.hpp>
#include <rmm/resource_ref.hpp>
#include <cuda/stream_ref>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>

namespace cugeo::geometry::cudf_interop {
// What a borrowed pair view must hold beyond the SDK's own contract. A field
// left unset is not checked.
struct pair_view_expectation {
  // The exact row count; the length of the page's cugeo_geometry_cuda_result_info.
  std::optional<uint64_t> length;
  // The CUDA context and device ordinal the SDK context is bound to
  // (spatial_session::cuda_context, device).
  CUcontext cuda_context = nullptr;
  std::optional<int32_t> device;
};

// The first check a pair view fails, in this order.
enum class pair_view_fault {
  none,
  kind,     // not CUGEO_GEOMETRY_CUDA_RESULT_PAIRS
  capacity, // length above capacity
  length,   // length other than the expected one
  maps,     // a null row map of a nonempty page
  context,  // a CUDA context other than the expected one
  device,   // a device ordinal other than the expected one
};

// Checks view against what a borrowed pair page must hold: the kind, length
// not above capacity, both maps non-null when length is nonzero, and the
// fields expected sets. Reads no device memory.
[[nodiscard]] pair_view_fault check_pair_view(const cugeo_geometry_cuda_cuda_row_result_view& view,
    const pair_view_expectation& expected) noexcept;

// A static, human-readable name of fault for messages; never null.
[[nodiscard]] const char* pair_view_fault_name(pair_view_fault fault) noexcept;

// Borrows the row maps of page, an SDK CUGEO_GEOMETRY_CUDA_RESULT_PAIRS result, on consumer
// (cugeo_geometry_cuda_result_borrow_rows_device) into *rows, under lease, which must hold
// nothing. A SDK failure is raised through Raise, with subject, as
// lease_owner::acquire raises it. Otherwise the maps are valid on the
// device until lease.release, which blocks on consumer, so enqueue every
// read of them (gather_pairs) on consumer first; page itself may be released
// before then. Returns the first check of the borrowed view that fails
// (check_pair_view with expected), or pair_view_fault::none. A fault leaves
// the lease held: lease releases it, or hands it to its quarantine, when it
// is destroyed. Throws std::invalid_argument when lease holds a lease.
template <class Raise>
[[nodiscard]] pair_view_fault borrow_pairs(lease_owner<cugeo_geometry_cuda_device_lease, Raise>& lease, cugeo_geometry_cuda_result* page,
    ::cuda::stream_ref consumer, cugeo_geometry_cuda_cuda_row_result_view* rows, const pair_view_expectation& expected,
    const char* subject) {
  if (lease) throw std::invalid_argument("borrow_pairs needs an empty device lease");
  *rows = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_cuda_row_result_view>();
  lease.acquire(
      [&](cugeo_geometry_cuda_device_lease** output, cugeo_geometry_cuda_diagnostic* diagnostic) noexcept {
        return cugeo_geometry_cuda_result_borrow_rows_device(page, consumer.get(), rows, output, diagnostic);
      },
      subject);
  return check_pair_view(*rows, expected);
}

// Gathers, for each pair of pairs, the projected columns of tables[0] at
// pairs.left_rows and of tables[1] at pairs.right_rows, in projection order;
// a column projected twice is gathered twice. pairs must be a
// CUGEO_GEOMETRY_CUDA_RESULT_PAIRS view borrowed on consumer from a live SDK result over
// exactly these tables, so every row ID lies inside its table: IDs are not
// bounds-checked. The UInt64 maps are read on the device with no narrowing
// or host copy. Output columns and gather temporaries are allocated from
// mr and written on consumer; with a libcudf whose gather takes a single
// resource, such as stock libcudf 26.08, the temporaries come from
// ::cudf::get_current_device_resource_ref() instead. Keep the tables and the
// view's lease alive until consumer has finished the gather
// (lease_owner::release). Throws std::runtime_error
// when the view is not a pair view or holds more rows than ::cudf::size_type,
// or a projection names no table column.
std::unique_ptr<::cudf::table> gather_pairs(std::array<::cudf::table_view, 2> tables,
    const cugeo_geometry_cuda_cuda_row_result_view& pairs, std::span<const pair_projection> projections,
    ::cuda::stream_ref consumer, rmm::device_async_resource_ref mr);
} // namespace cugeo::geometry::cudf_interop
