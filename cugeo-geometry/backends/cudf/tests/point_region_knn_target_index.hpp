// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The target index execute_point_region_knn_average_top_k borrows, prepared
// over real CugeoGeometryCuda regions as the request contract states: row-ordinal
// group keys, so its key version is the regions' identity. Owns the index
// until it is destroyed. A failed preparation aborts the test.

#include "point_region_knn_average_top_k.hpp"

#include <cugeo/geometry/cuda/api.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace knn_average_top_k_test {

class KnnTargetIndex final {
 public:
  KnnTargetIndex(cugeo_geometry_cuda_context* context, cugeo_geometry_cuda_geometry* regions, std::uint64_t rows)
  {
    auto keys = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_group_keys>();
    keys.form = CUGEO_GEOMETRY_CUDA_GROUP_KEYS_ROW_ORDINALS;
    keys.rows = rows;
    auto stats = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_stats>();
    auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
    cugeo_geometry_cuda_index* index{};
    if (cugeo_geometry_cuda_index_prepare(context, regions, &keys, &index, &stats, &diagnostic) !=
            CUGEO_GEOMETRY_CUDA_SUCCESS ||
        index == nullptr) {
      std::fprintf(stderr, "prepare KNN target index: %s\n", diagnostic.message);
      std::abort();
    }
    index_.reset(index);
  }

  [[nodiscard]] cugeo_geometry_cuda_index* get() const noexcept { return index_.get(); }

 private:
  struct Release final {
    void operator()(cugeo_geometry_cuda_index* index) const noexcept { cugeo_geometry_cuda_index_release(index); }
  };
  std::unique_ptr<cugeo_geometry_cuda_index, Release> index_;
};

}
