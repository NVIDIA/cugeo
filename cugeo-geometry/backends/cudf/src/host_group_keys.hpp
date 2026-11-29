// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Host group keys for cugeo-geometry-cuda index preparation (cugeo_geometry_cuda_group_keys takes
// host arrays): an INT64 device column copied to host once, through
// libcudf's Arrow host export (stream-ordered, no raw CUDA copies).

#include <cudf/column/column_view.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <vector>

namespace cugeo::geometry::cudf::detail {

struct HostGroupKeys final {
  std::vector<std::int64_t> values;
  // 1 = valid, 0 = NULL, one byte per row.
  std::vector<std::uint8_t> validity;
};

// `keys` must be INT64. Blocks until the copy is on the host.
[[nodiscard]] HostGroupKeys host_group_keys(::cudf::column_view const& keys,
                                            ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref resource);

}
