// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <cstring>
#include <memory>
#include <utility>

namespace {
char const* loaded;
}
extern "C" const char* cugeo_geometry_cuda_contract_digest(void) { return loaded; }

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  bool const matching = std::strcmp(argv[1], "matching") == 0;
  if (!matching && std::strcmp(argv[1], "null") != 0 && std::strcmp(argv[1], "wrong") != 0)
    return 2;
  loaded = matching ? CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST : std::strcmp(argv[1], "null") == 0 ? nullptr : "wrong";
  namespace interop = cugeo::geometry::cudf_interop;
  interop::engine_resource resource{interop::device_resource{rmm::mr::cuda_memory_resource{}}, nullptr, true};
  interop::session_options const options{.profile = interop::postgis};
  std::unique_ptr<interop::spatial_session> session;
  auto diagnostic = cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  auto status = interop::spatial_session::open(options, std::move(resource), &session,
                                             matching ? &diagnostic : nullptr);
  if (status != CUGEO_GEOMETRY_CUDA_UNSUPPORTED || session) return 3;
  if (matching && diagnostic.status != CUGEO_GEOMETRY_CUDA_UNSUPPORTED) return 4;
  return 0;
}
