// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: engine resource lookup and session opening for the operators.
// Does not own: device kernels, geometry, SDK callbacks or Velox lifecycle.
#include <cugeo/geometry/velox/runtime/resource.h>
#include <cugeo/geometry/velox/errors/errors.h>
#include <cuda_runtime_api.h>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <velox/experimental/cudf/exec/GpuResources.h>
namespace cugeo::geometry::velox {
namespace {
std::mutex bindingMutex;
std::optional<cudf_interop::engine_resource> binding;
}
void bindEngineResource() {
  if (!facebook::velox::cudf_velox::output_mr_)
    throw std::logic_error("registerCudf must precede registerCuGeo");
  auto described=cudf_interop::describe_resource(*facebook::velox::cudf_velox::output_mr_,
      ::cuda::stream_ref{cudaStreamPerThread});
  std::lock_guard lock(bindingMutex);
  binding=std::move(described);
}
void unbindEngineResource() {
  std::lock_guard lock(bindingMutex);
  binding.reset();
}
cudf_interop::engine_resource engineResource() {
  std::lock_guard lock(bindingMutex);
  if (!binding) throw std::logic_error("registerCuGeo must precede cuGeo device work");
  return *binding;
}
std::unique_ptr<cudf_interop::spatial_session> openSession(const cudf_interop::session_options& options) {
  auto const* digest=cugeo_geometry_cuda_contract_digest();
  if (digest==nullptr || std::strcmp(digest,CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST)!=0)
    refuse(RefusalClass::MissingCapability,"cugeo-geometry-cuda","public contract mismatch");
  auto diagnostic=cugeo::geometry::cuda::descriptor<cugeo_geometry_cuda_diagnostic>();
  std::unique_ptr<cudf_interop::spatial_session> session;
  checkSpatial(cudf_interop::spatial_session::open(options,engineResource(),&session,&diagnostic),
      diagnostic);
  return session;
}
} // namespace cugeo::geometry::velox
