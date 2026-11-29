// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cugeo::geometry::cudf::test {

// The CUGEO_GEOMETRY_CUDA row state of every row of a decoded geometry, borrowed and
// copied on a stream of its own. The borrow leases SDK host output, which a
// context without a pinned-host envelope (pinned_host_bytes zero) refuses.
inline std::vector<std::uint8_t> geometry_row_states(void* geometry) {
  cudaStream_t stream{};
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
    std::fprintf(stderr, "row states: create stream\n");
    std::abort();
  }
  cugeo_geometry_cuda_cuda_geometry_row_state_view view = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_cuda_geometry_row_state_view);
  cugeo_geometry_cuda_device_lease* lease{};
  cugeo_geometry_cuda_diagnostic diag = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  if (cugeo_geometry_cuda_geometry_borrow_row_states_device(static_cast<cugeo_geometry_cuda_geometry*>(geometry),
                                              reinterpret_cast<CUstream>(stream), &view, &lease,
                                              &diag) != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    std::fprintf(stderr, "row states: borrow: %s\n", diag.message);
    std::abort();
  }
  std::vector<std::uint8_t> out(view.length);
  if (view.length != 0 &&
      (cudaMemcpyAsync(out.data(), view.states, view.length, cudaMemcpyDeviceToHost, stream) !=
           cudaSuccess ||
       cudaStreamSynchronize(stream) != cudaSuccess)) {
    std::fprintf(stderr, "row states: copy\n");
    std::abort();
  }
  if (cugeo_geometry_cuda_device_lease_release(lease, &diag) != CUGEO_GEOMETRY_CUDA_SUCCESS ||
      cudaStreamDestroy(stream) != cudaSuccess) {
    std::fprintf(stderr, "row states: release: %s\n", diag.message);
    std::abort();
  }
  return out;
}

// Copies the rejection mask of `rejections` to the host on a stream of its
// own, synchronized before it releases the mask's owner, and leaves the
// record's mask and owner null.
inline std::vector<std::uint8_t> take_rejection_mask(cugeo_geometry_cudf_decode_rejections& rejections) {
  if (rejections.rejected == nullptr || rejections.rejected_owner == nullptr) {
    std::fprintf(stderr, "rejection mask: none\n");
    std::abort();
  }
  cudaStream_t stream{};
  std::vector<std::uint8_t> out(rejections.rejected_bytes);
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
      (!out.empty() &&
       cudaMemcpyAsync(out.data(), rejections.rejected, out.size(), cudaMemcpyDeviceToHost,
                       stream) != cudaSuccess) ||
      cudaStreamSynchronize(stream) != cudaSuccess || cudaStreamDestroy(stream) != cudaSuccess) {
    std::fprintf(stderr, "rejection mask: copy\n");
    std::abort();
  }
  cugeo_geometry_cudf_external_owner_release(rejections.rejected_owner);
  rejections.rejected_owner = nullptr;
  rejections.rejected = nullptr;
  return out;
}

// Whether `rejections` reports no rejected row: every output field as a
// decode without rejected rows leaves it.
inline bool no_rejections(cugeo_geometry_cudf_decode_rejections const& rejections) {
  return rejections.rejected_rows == 0 && rejections.first_rejected_row == 0 &&
         rejections.rejected == nullptr && rejections.rejected_bytes == 0 &&
         rejections.rejected_owner == nullptr && rejections.status == CUGEO_GEOMETRY_CUDF_SUCCESS &&
         rejections.encoding == CUGEO_GEOMETRY_CUDF_REJECTION_UNIFORM &&
         rejections.message[0] == '\0';
}

}
