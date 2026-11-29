// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_authority.hpp"
#include "native_authority_data.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <cstdlib>
#include <cstring>

#ifdef CUGEO_GEOMETRY_CUDF_TEST_FREE_CONTRACT
#include <cugeo/geometry/cuda/cuda_interop.h>
#include <cuda.h>
#endif

namespace {
char const* chosen;
bool discovery;
}

extern "C" const char* cugeo_geometry_cuda_contract_digest(void) { return chosen; }
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_build_info(cugeo_geometry_cuda_provider, cugeo_geometry_cuda_build_info_t*, cugeo_geometry_cuda_diagnostic*) {
  if (chosen == nullptr || std::strcmp(chosen, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) != 0) std::abort();
  discovery = true;
  return CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION;
}
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_capabilities(cugeo_geometry_cuda_provider, cugeo_geometry_cuda_capability*, uint64_t,
                                           uint64_t*, cugeo_geometry_cuda_diagnostic*) { std::abort(); }

#ifdef CUGEO_GEOMETRY_CUDF_TEST_FREE_CONTRACT
extern "C" cugeo_geometry_cuda_status cugeo_geometry_cuda_device_free_memory_get(cugeo_geometry_cuda_device_free_memory*,
                                                     cugeo_geometry_cuda_diagnostic*) { std::abort(); }
extern "C" CUresult cuInit(unsigned int) { std::abort(); }
#else
namespace cugeo::geometry::cudf::detail::generated {
CudaSdkIdentity const& cuda_sdk_identity() noexcept { std::abort(); }
}
#endif

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  bool const matching = std::strcmp(argv[1], "matching") == 0;
  if (!matching && std::strcmp(argv[1], "null") != 0 && std::strcmp(argv[1], "wrong") != 0)
    return 2;
  chosen = matching ? CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST : std::strcmp(argv[1], "null") == 0 ? nullptr : "wrong";
#ifdef CUGEO_GEOMETRY_CUDF_TEST_FREE_CONTRACT
  char matching_contract[sizeof(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST)];
  if (matching) {
    std::memcpy(matching_contract, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, sizeof(matching_contract));
    chosen = matching_contract;
  }
  auto const* exported = cugeo_geometry_cudf_spatial_contract_digest();
  if (matching ? exported == nullptr || std::strcmp(exported, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) != 0
               : exported != nullptr) return 5;
  if (matching) {
    matching_contract[0] = matching_contract[0] == '0' ? '1' : '0';
    if (std::strcmp(exported, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) != 0) return 12;
    std::memcpy(matching_contract, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, sizeof(matching_contract));
  }
  cugeo_geometry_cudf_diagnostic diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  std::uint64_t free_bytes = 17;
  if (cugeo_geometry_cudf_device_free_get(-1, &free_bytes, &diagnostic) != CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT ||
      free_bytes != 0 || diagnostic.status != CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) return 6;
  if (cugeo_geometry_cudf_device_free_get(0, nullptr, &diagnostic) != CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT ||
      diagnostic.status != CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT) return 7;
  diagnostic.struct_size = 0;
  free_bytes = 17;
  if (cugeo_geometry_cudf_device_free_get(0, &free_bytes, &diagnostic) != CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT ||
      free_bytes != 0) return 8;
  diagnostic = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_diagnostic);
  if (matching) {
    // The cap parser precedes driver initialization in process_device_free_bytes.
    if (setenv("CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES", "invalid", 1) != 0) return 9;
  } else if (unsetenv("CUGEO_GEOMETRY_CUDF_TEST_DEVICE_FREE_BYTES") != 0) {
    return 9;
  }
  auto const expected = matching ? CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT : CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH;
  free_bytes = 17;
  if (cugeo_geometry_cudf_device_free_get(0, &free_bytes, &diagnostic) != expected ||
      free_bytes != 0 || diagnostic.status != expected) return 10;
  if (cugeo_geometry_cudf_device_free_get(0, &free_bytes, nullptr) != expected || free_bytes != 0)
    return 11;
#else
  auto const& result = cugeo::geometry::cudf::detail::native_authority();
  if (result.status != CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH) return 3;
  if (discovery != matching) return 4;
#endif
  return 0;
}
