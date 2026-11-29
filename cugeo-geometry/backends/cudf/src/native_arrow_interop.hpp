// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"
#include "cugeo/geometry/cudf/arrow_c_abi.h"

#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <span>
#include <string_view>

namespace cudf {
class table_view;
}

namespace cugeo::geometry::cudf::detail {

// Raw outer roots returned by libcudf. Ownership stays here until release_*()
// succeeds. On release callback failure the caller must quarantine the root;
// deleting an outer root with live/uncertain private_data is forbidden.
struct NativeArrowSchemaRoot final {
  ArrowSchema* value{};
};

struct NativeArrowDeviceRoot final {
  ArrowDeviceArray* value{};
};

// The libcudf column metadata of one exported column: its name, the decimal
// precision of a Decimal column (0 otherwise) and whether a timestamp
// column is UTC-adjusted.
struct NativeArrowColumnSchema final {
  std::string_view name{};
  std::int32_t decimal_precision{};
  bool utc{};
};

struct NativeArrowInteropOps final {
  cugeo_geometry_cudf_status (*to_schema)(::cudf::table_view const&,
                            std::span<NativeArrowColumnSchema const>,
                            NativeArrowSchemaRoot*) noexcept{};
  cugeo_geometry_cudf_status (*to_device)(::cudf::table_view const&, ::cuda::stream_ref,
                            rmm::device_async_resource_ref,
                            NativeArrowDeviceRoot*) noexcept{};
  cugeo_geometry_cudf_status (*release_schema)(NativeArrowSchemaRoot*) noexcept{};
  cugeo_geometry_cudf_status (*release_device)(NativeArrowDeviceRoot*) noexcept{};
};

[[nodiscard]] NativeArrowInteropOps const& real_native_arrow_interop_ops() noexcept;

}
