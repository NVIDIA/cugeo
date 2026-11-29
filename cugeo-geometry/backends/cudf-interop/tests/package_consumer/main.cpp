// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: proof that the installed headers compile and the installed archive
// links and runs in a project that only calls find_package.
// Does not own: any behavior check; the GPU tests own those.
#include <cugeo/geometry/cudf_interop/contracts/failure.hpp>
#include <cugeo/geometry/cudf_interop/interop/bytes.hpp>
#include <cugeo/geometry/cudf_interop/interop/columns.hpp>
#include <cugeo/geometry/cudf_interop/interop/geometry_export.hpp>
#include <cugeo/geometry/cudf_interop/interop/pairs.hpp>
#include <cugeo/geometry/cudf_interop/interop/wkb.hpp>
#include <cugeo/geometry/cudf_interop/runtime/identity.hpp>
#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <iostream>

int main() {
  // An empty table against no declarations matches without device work.
  const auto mismatch = cugeo::geometry::cudf_interop::find_column_mismatch(cudf::table_view{}, {},
      cuda::stream_ref{cudaStreamPerThread}, cudf::get_current_device_resource_ref());
  if (mismatch) {
    std::cerr << "an empty table must match no declarations\n";
    return 1;
  }
  static_assert(cugeo::geometry::cudf_interop::classify(CUGEO_GEOMETRY_CUDA_CAPACITY) == cugeo::geometry::cudf_interop::failure::resource_limit);
  if (cugeo::geometry::cudf_interop::geometry_identity(CUGEO_GEOMETRY_CUDA_ASSURANCE_VALID, 0).lo == 0) {
    std::cerr << "a minted identity is never zero\n";
    return 1;
  }
  std::cout << "PASS installed cugeo::geometry::cudf_interop\n";
  return 0;
}
