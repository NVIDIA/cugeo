// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "native_authority.hpp"

#include "api_boundary.hpp"
#include "native_authority_data.hpp"
#include "spatial_status.hpp"

#include <cugeo/geometry/cuda/api.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr std::size_t kImplementationLimit = 1024;
constexpr std::uint64_t kCapabilityLimit = 1024;

NativeAuthorityResult failure(cugeo_geometry_cudf_status status, std::string_view message) noexcept {
  NativeAuthorityResult result{};
  result.status = status;
  auto const size = std::min(message.size(), result.diagnostic.size() - 1);
  if (size != 0) std::memcpy(result.diagnostic.data(), message.data(), size);
  result.diagnostic[size] = '\0';
  return result;
}

cugeo_geometry_cuda_diagnostic sdk_diagnostic() noexcept {
  cugeo_geometry_cuda_diagnostic result{};
  result.struct_size = sizeof(result);
  return result;
}

std::string_view bounded_string(char const* value, std::size_t limit) {
  if (value == nullptr) throw std::runtime_error("null SDK authority string");
  auto const length = ::strnlen(value, limit + 1);
  if (length == 0 || length > limit) {
    throw std::length_error("unterminated or empty SDK authority string");
  }
  return {value, length};
}

std::vector<cugeo_geometry_cuda_capability> capability_snapshot() {
  std::uint64_t count = 0;
  auto diagnostic = sdk_diagnostic();
  auto status = cugeo_geometry_cuda_capabilities(CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP, nullptr, 0, &count, &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw StatusError(
        map_spatial_status(status),
        "cugeo-geometry-cuda capability count");
  }
  if (count == 0 || count > kCapabilityLimit ||
      count != generated::cuda_sdk_identity().capability_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "cugeo-geometry-cuda capability count mismatch");
  }
  std::vector<cugeo_geometry_cuda_capability> result(static_cast<std::size_t>(count));
  for (auto& value : result) {
    value.struct_size = sizeof(value);
  }
  std::uint64_t returned = 0;
  diagnostic = sdk_diagnostic();
  status = cugeo_geometry_cuda_capabilities(CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP, result.data(), count, &returned,
                              &diagnostic);
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
    throw StatusError(
        map_spatial_status(status),
        "cugeo-geometry-cuda capability snapshot");
  }
  if (returned != count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                      "cugeo-geometry-cuda capability fill mismatch");
  }
  for (auto const& value : result) {
    if (value.struct_size != sizeof(value) ||
        value.provider != CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP ||
        value.profile != CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS ||
        value.qualification != CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED || value.reserved0 != 0) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                        "cugeo-geometry-cuda capability authority mismatch");
    }
    for (auto reserved : value.reserved) {
      if (reserved != 0) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
                          "cugeo-geometry-cuda capability reserved field");
      }
    }
  }
  return result;
}

// The SDK must report exactly the capability set the authority was generated from.
bool capabilities_match_authority(std::vector<cugeo_geometry_cuda_capability> const& capabilities) noexcept {
  auto const expected = generated::cuda_sdk_identity().capabilities_le;
  std::size_t byte = 0;
  for (auto const& a : capabilities) {
    std::array<std::uint32_t, 7> av{a.provider, a.profile, a.operation, a.left_geometry,
                                     a.right_geometry, a.result_kind, a.qualification};
    for (auto value : av) {
      for (unsigned shift = 0; shift < 32; shift += 8) {
        if (byte >= expected.size() ||
            expected[byte++] != static_cast<std::uint8_t>(value >> shift)) {
          return false;
        }
      }
    }
  }
  return byte == expected.size();
}

NativeAuthorityResult initialize() noexcept {
  try {
    if (!spatial_contract_matches()) {
      return failure(CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, "cugeo-geometry-cuda public contract mismatch");
    }
    cugeo_geometry_cuda_build_info_t info{};
    info.struct_size = sizeof(info);
    auto diagnostic = sdk_diagnostic();
    auto const status = cugeo_geometry_cuda_build_info(CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP, &info, &diagnostic);
    if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) {
      return failure(
          map_spatial_status(status),
          "cugeo-geometry-cuda build authority unavailable");
    }
    if (info.struct_size != sizeof(info) ||
        info.provider != CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP ||
        info.profile != CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS ||
        info.qualification != CUGEO_GEOMETRY_CUDA_IMPLEMENTED_UNQUALIFIED || info.reserved0 != 0) {
      return failure(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                     "cugeo-geometry-cuda build authority mismatch");
    }
    for (auto reserved : info.reserved) {
      if (reserved != 0) {
        return failure(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO,
                       "cugeo-geometry-cuda build authority reserved field");
      }
    }
    auto const& sdk = generated::cuda_sdk_identity();
    auto const implementation = bounded_string(info.implementation, kImplementationLimit);
    if (implementation.size() != sdk.implementation.size() ||
        std::memcmp(implementation.data(), sdk.implementation.data(),
                    implementation.size()) != 0) {
      return failure(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                     "cugeo-geometry-cuda implementation mismatch");
    }

    if (!capabilities_match_authority(capability_snapshot())) {
      return failure(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH,
                     "cugeo-geometry-cuda capability authority mismatch");
    }
    cugeo_geometry_cudf_digest256 digest{};
    std::memcpy(digest.bytes, sdk.qualification_digest.data(),
                sizeof(digest.bytes));
    NativeAuthorityResult result{};
    result.status = CUGEO_GEOMETRY_CUDF_SUCCESS;
    result.qualification_digest = digest;
    return result;
  } catch (StatusError const& error) {
    return failure(error.status(), error.what());
  } catch (std::length_error const& error) {
    return failure(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, error.what());
  } catch (std::bad_alloc const& error) {
    return failure(allocation_failure_status(error),
                   allocation_failure_message(error, "native authority allocation failed"));
  } catch (std::exception const& error) {
    return failure(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, error.what());
  } catch (...) {
    return failure(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "native authority initialization failed");
  }
}

}

bool spatial_contract_matches() noexcept {
  auto const* contract = cugeo_geometry_cuda_contract_digest();
  return contract != nullptr && std::strcmp(contract, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) == 0;
}

NativeAuthorityResult const& native_authority() noexcept {
  static NativeAuthorityResult const result = initialize();
  return result;
}

}
