// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the mapping of refusal classes, fragment statuses and SDK failure
// classes to Velox errors.
// Does not own: the decisions behind a refusal or an error.
#include <cugeo/geometry/velox/errors/errors.h>
#include <velox/common/base/Exceptions.h>
#include <cstring>
#include <string>
#include <utility>
namespace cugeo::geometry::velox {
namespace {
const char* code(RefusalClass refusal) {
  switch (refusal) {
    case RefusalClass::UnsupportedMeaning: return kUnsupportedMeaning;
    case RefusalClass::MissingCapability: return kMissingCapability;
    case RefusalClass::ResourceLimit: return kResourceLimit;
  }
  VELOX_UNREACHABLE();
}
std::string_view text(const char* bytes, size_t size) { return {bytes, strnlen(bytes, size)}; }
// _VELOX_THROW keeps its error code in a function-local static initialized on
// first use, so each code needs its own expansion.
template <const char* Code>
[[noreturn]] void raise(std::string_view subject, std::string_view reason) {
  _VELOX_THROW(facebook::velox::VeloxUserError, facebook::velox::error_source::kErrorSourceUser.c_str(),
      Code, false, "{}: {}", subject, reason);
}
constexpr std::pair<EvaluationError, const char*> kEvaluationErrors[] = {
    {EvaluationError::InvalidGeometry, kInvalidGeometry},
    {EvaluationError::SridMismatch, kSridMismatch},
    {EvaluationError::MixedSrid, kMixedSrid},
    {EvaluationError::NegativeRadius, kNegativeRadius},
    {EvaluationError::NonFiniteDistance, kNonFiniteDistance},
    {EvaluationError::DistanceEvaluationFailed, kDistanceEvaluationFailed},
    {EvaluationError::GeometryEvaluationFailed, kGeometryEvaluationFailed}};
}
void refuse(RefusalClass refusal, std::string_view subject, std::string_view reason) {
  switch (refusal) {
    case RefusalClass::UnsupportedMeaning: raise<kUnsupportedMeaning>(subject, reason);
    case RefusalClass::MissingCapability: raise<kMissingCapability>(subject, reason);
    case RefusalClass::ResourceLimit: raise<kResourceLimit>(subject, reason);
  }
  VELOX_UNREACHABLE();
}
void checkFragment(int32_t status, const CuGeoGeometryFragmentDiagnostic& diagnostic) {
  const auto subject = text(diagnostic.subject, sizeof(diagnostic.subject));
  const auto reason = text(diagnostic.reason, sizeof(diagnostic.reason));
  switch (status) {
    case CUGEO_GEOMETRY_FRAGMENT_SUCCESS: return;
    case CUGEO_GEOMETRY_FRAGMENT_UNSUPPORTED_MEANING: refuse(RefusalClass::UnsupportedMeaning, subject, reason);
    case CUGEO_GEOMETRY_FRAGMENT_MISSING_CAPABILITY: refuse(RefusalClass::MissingCapability, subject, reason);
    case CUGEO_GEOMETRY_FRAGMENT_RESOURCE_LIMIT: refuse(RefusalClass::ResourceLimit, subject, reason);
    default: VELOX_FAIL("cuGeo fragment status {}: {}: {}", status, subject, reason);
  }
}
namespace {
template <const char* Code>
[[noreturn]] void raiseRuntime(std::string_view subject, std::string_view reason) {
  _VELOX_THROW(facebook::velox::VeloxRuntimeError, facebook::velox::error_source::kErrorSourceRuntime.c_str(),
      Code, false, "{}: {}", subject, reason);
}
[[noreturn]] void raiseSpatial(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic, std::string_view subject) {
  const auto detail = text(diagnostic.message, sizeof(diagnostic.message));
  switch (cudf_interop::classify(status)) {
    case cudf_interop::failure::unsupported_meaning: refuse(RefusalClass::UnsupportedMeaning, subject, detail);
    case cudf_interop::failure::missing_capability: refuse(RefusalClass::MissingCapability, subject, detail);
    case cudf_interop::failure::resource_limit: refuse(RefusalClass::ResourceLimit, subject, detail);
    case cudf_interop::failure::evaluation_error:
      if (status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH) raise<kMixedSrid>(subject, detail);
      if (status == CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS) raise<kNegativeRadius>(subject, detail);
      if (status == CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE) raise<kNonFiniteDistance>(subject, detail);
      if (status == CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED) raise<kDistanceEvaluationFailed>(subject, detail);
      if (status == CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED) raise<kGeometryEvaluationFailed>(subject, detail);
      break;
    case cudf_interop::failure::invalid_input:
      VELOX_FAIL("{}: the SDK rejected an engine descriptor: {}", subject, detail);
    case cudf_interop::failure::cancelled: raiseRuntime<kCancelled>(subject, detail);
    case cudf_interop::failure::device_failure: raiseRuntime<kDeviceFailure>(subject, detail);
    case cudf_interop::failure::internal: break;
  }
  VELOX_FAIL("{}: SDK status {}: {}", subject, status, detail);
}
} // namespace
void checkSpatial(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic) {
  if (status != CUGEO_GEOMETRY_CUDA_SUCCESS) raiseSpatial(status, diagnostic, "cuGeo SDK");
}
void checkDecode(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic, int32_t declaredSrid) {
  constexpr std::string_view subject = "cuGeo SDK";
  const auto detail = text(diagnostic.message, sizeof(diagnostic.message));
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) return;
  if (cudf_interop::classify(status) == cudf_interop::failure::invalid_input)
    raise<kInvalidGeometry>(subject, detail);
  if (status == CUGEO_GEOMETRY_CUDA_CRS_MISMATCH) {
    if (declaredSrid != 0) raise<kSridMismatch>(subject, detail);
    raise<kDataContract>(subject, detail);
  }
  raiseSpatial(status, diagnostic, subject);
}
void EngineFailure::raise(cugeo_geometry_cuda_status status, const cugeo_geometry_cuda_diagnostic& diagnostic, const char* subject) {
  if (status == CUGEO_GEOMETRY_CUDA_SUCCESS) VELOX_FAIL("{}: the SDK provider broke its contract", subject);
  raiseSpatial(status, diagnostic, subject);
}
std::optional<RefusalClass> refusalClass(const std::exception& error) {
  const auto* velox = dynamic_cast<const facebook::velox::VeloxUserError*>(&error);
  if (!velox) return std::nullopt;
  for (auto refusal : {RefusalClass::UnsupportedMeaning, RefusalClass::MissingCapability,
                       RefusalClass::ResourceLimit})
    if (velox->errorCode() == code(refusal)) return refusal;
  return std::nullopt;
}
std::optional<EvaluationError> evaluationError(const std::exception& error) {
  const auto* velox = dynamic_cast<const facebook::velox::VeloxUserError*>(&error);
  if (!velox) return std::nullopt;
  for (auto [evaluation, name] : kEvaluationErrors)
    if (velox->errorCode() == name) return evaluation;
  return std::nullopt;
}
bool dataContract(const std::exception& error) {
  const auto* velox = dynamic_cast<const facebook::velox::VeloxUserError*>(&error);
  return velox && velox->errorCode() == kDataContract;
}
} // namespace cugeo::geometry::velox
