// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: the refusal classes and evaluation errors cuGeo raises into Velox,
// their error codes, and the mapping of fragment and SDK statuses to them.
// Does not own: the decisions behind a refusal or an error.
#pragma once
#include <cugeo/geometry/fragment.h>
#include <cugeo/geometry/cudf_interop/contracts/failure.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <exception>
#include <optional>
#include <string_view>
namespace cugeo::geometry::velox {
// UnsupportedMeaning: the plan, declarations or data contradict each other.
// MissingCapability: valid meaning cuGeo does not execute; another engine
// path may. ResourceLimit: a size limit or a configured budget is exceeded,
// or memory ran out.
enum class RefusalClass { UnsupportedMeaning, MissingCapability, ResourceLimit };
// The errorCode() of the VeloxUserError each class raises.
inline constexpr char kUnsupportedMeaning[] = "CUGEO_UNSUPPORTED_MEANING";
inline constexpr char kMissingCapability[] = "CUGEO_MISSING_CAPABILITY";
inline constexpr char kResourceLimit[] = "CUGEO_RESOURCE_LIMIT";
// Evaluation errors describe data for which the profile yields an error across
// paths. They are not refusals and do not admit fallback.
enum class EvaluationError {
  InvalidGeometry,     // malformed caller geometry (CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR of a decode)
  SridMismatch,        // SQLSTATE 22023: a geometry's own SRID contradicts
                       // its nonzero declared SRID (CUGEO_GEOMETRY_CUDA_CRS_MISMATCH of a decode)
  MixedSrid,           // SQLSTATE XX000: an operation on operands of two
                       // SRIDs (CUGEO_GEOMETRY_CUDA_CRS_MISMATCH of any other SDK call)
  NegativeRadius,      // CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS
  DistanceEvaluationFailed, // CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED
  GeometryEvaluationFailed, // CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED
  NonFiniteDistance,   // CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE
};
// The errorCode() of the VeloxUserError each evaluation error raises.
inline constexpr char kInvalidGeometry[] = "CUGEO_INVALID_GEOMETRY";
inline constexpr char kSridMismatch[] = "CUGEO_SRID_MISMATCH";
inline constexpr char kMixedSrid[] = "CUGEO_MIXED_SRID";
inline constexpr char kNegativeRadius[] = "CUGEO_NEGATIVE_RADIUS";
inline constexpr char kDistanceEvaluationFailed[] = "CUGEO_DISTANCE_EVALUATION_FAILED";
inline constexpr char kGeometryEvaluationFailed[] = "CUGEO_GEOMETRY_EVALUATION_FAILED";
inline constexpr char kNonFiniteDistance[] = "CUGEO_NON_FINITE_DISTANCE";
// The errorCode() of the non-retriable VeloxUserError, errorSource USER, a
// data-contract violation raises: the data contradicts a declaration
// such as a geometry's own SRID under a declared SRID of 0. This is neither a
// refusal nor an evaluation error.
inline constexpr char kDataContract[] = "CUGEO_DATA_CONTRACT";
// The errorCode() of the non-retriable VeloxRuntimeError, errorSource
// RUNTIME, that an SDK failure of these classes raises: the query did not
// fail on its data and no refusal applies.
inline constexpr char kCancelled[] = "CUGEO_CANCELLED";            // failure::cancelled
inline constexpr char kDeviceFailure[] = "CUGEO_DEVICE_FAILURE";   // failure::device_failure
// Invalid execution configuration, such as a zero budget, and undefined
// declaration codes are not refusals: they raise a VeloxUserError with
// error_code::kInvalidArgument (VELOX_USER_CHECK).
// Throws a non-retriable VeloxUserError with errorSource USER, the class's
// errorCode and the message "<subject>: <reason>".
[[noreturn]] void refuse(RefusalClass, std::string_view subject, std::string_view reason);
inline void require(bool condition, RefusalClass refusal, std::string_view subject,
                    std::string_view reason) {
  if (!condition) refuse(refusal, subject, reason);
}
// Returns on CUGEO_GEOMETRY_FRAGMENT_SUCCESS. A refusal status raises its class with
// the diagnostic's subject and reason. INVALID_ARGUMENT (adapter misuse of the
// ABI) and INTERNAL raise VeloxRuntimeError.
void checkFragment(int32_t status, const CuGeoGeometryFragmentDiagnostic&);
// Returns on CUGEO_GEOMETRY_CUDA_SUCCESS from an SDK call over the contexts,
// configuration, streams, buffers, handles and decoded geometry the adapter
// holds; otherwise raises by cudf_interop::classify of the status, with the
// SDK message:
// - missing_capability and resource_limit: their refusal class;
// - evaluation_error: kMixedSrid for CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, kNegativeRadius,
//   kNonFiniteDistance, kDistanceEvaluationFailed and kGeometryEvaluationFailed;
// - invalid_input: a VeloxRuntimeError with error_code::kInvalidState;
// - cancelled and device_failure: kCancelled and kDeviceFailure;
// - internal: a VeloxRuntimeError with error_code::kInvalidState.
void checkSpatial(cugeo_geometry_cuda_status, const cugeo_geometry_cuda_diagnostic&);
// Returns on CUGEO_GEOMETRY_CUDA_SUCCESS from a decode of caller geometry bytes declared
// in declaredSrid; otherwise raises what checkSpatial raises, except
// CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, kInvalidGeometry, and CUGEO_GEOMETRY_CUDA_CRS_MISMATCH, a row
// whose own SRID differs from declaredSrid: kSridMismatch when declaredSrid
// is nonzero, and kDataContract under SRID 0, which PostgreSQL never checks.
void checkDecode(cugeo_geometry_cuda_status, const cugeo_geometry_cuda_diagnostic&, int32_t declaredSrid);
// The failure policy of the cudf_interop owners and next_pair_page: raises
// what checkSpatial raises for status, naming subject; CUGEO_GEOMETRY_CUDA_SUCCESS, a
// provider that broke its contract, raises a VeloxRuntimeError with
// error_code::kInvalidState.
struct EngineFailure {
  [[noreturn]] static void raise(cugeo_geometry_cuda_status, const cugeo_geometry_cuda_diagnostic&, const char* subject);
};
// The class of an error refuse raised, decided by errorCode(); nullopt for
// every other exception.
std::optional<RefusalClass> refusalClass(const std::exception&);
// The evaluation error checkSpatial or checkDecode raised, decided by
// errorCode(); nullopt for every other exception.
std::optional<EvaluationError> evaluationError(const std::exception&);
// Whether the exception is the kDataContract error checkDecode raised,
// decided by errorCode().
bool dataContract(const std::exception&);
} // namespace cugeo::geometry::velox
