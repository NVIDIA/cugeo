// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: CPU-only checks that fragment and SDK statuses reach Velox as their
// refusal class or evaluation error, by error code, in any order.
// Does not own: the decisions behind a refusal, GPU execution or SQL parity.
#include <cugeo/geometry/velox/errors/errors.h>
#include <cugeo/geometry/velox/interop/columns.h>
#include <cugeo/geometry/velox/registration/function.h>
#include <cugeo/geometry/velox/registration/join.h>
#include <velox/common/base/Exceptions.h>
#include <velox/common/memory/Memory.h>
#include <velox/vector/ComplexVector.h>
#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace facebook::velox;
using cugeo::geometry::velox::RefusalClass;
const char* code(RefusalClass refusal) {
  switch (refusal) {
    case RefusalClass::UnsupportedMeaning: return cugeo::geometry::velox::kUnsupportedMeaning;
    case RefusalClass::MissingCapability: return cugeo::geometry::velox::kMissingCapability;
    case RefusalClass::ResourceLimit: return cugeo::geometry::velox::kResourceLimit;
  }
  VELOX_UNREACHABLE();
}
// failure raises a non-retriable USER VeloxUserError with the class's code.
template <class Failure> void refused(const char* label, RefusalClass expected, Failure failure) {
  try { failure(); } catch (const VeloxUserError& error) {
    VELOX_CHECK(cugeo::geometry::velox::refusalClass(error) == expected && error.errorCode() == code(expected) &&
        error.errorSource() == error_source::kErrorSourceUser && !error.isRetriable() &&
        !cugeo::geometry::velox::evaluationError(error) && !cugeo::geometry::velox::dataContract(error), "{}: {}", label, error.what());
    return;
  }
  VELOX_FAIL("{}: expected a refusal", label);
}
// failure raises the evaluation error expected, which is no refusal.
template <class Failure> void failed(const char* label, cugeo::geometry::velox::EvaluationError expected, Failure failure) {
  try { failure(); } catch (const VeloxUserError& error) {
    VELOX_CHECK(cugeo::geometry::velox::evaluationError(error) == expected && !cugeo::geometry::velox::refusalClass(error) &&
        !cugeo::geometry::velox::dataContract(error), "{}: {}", label, error.what());
    return;
  }
  VELOX_FAIL("{}: expected an evaluation error", label);
}
// failure raises a non-retriable USER VeloxUserError with kDataContract,
// neither class nor evaluation error.
template <class Failure> void violated(const char* label, Failure failure) {
  try { failure(); } catch (const VeloxUserError& error) {
    VELOX_CHECK(cugeo::geometry::velox::dataContract(error) && error.errorCode() == cugeo::geometry::velox::kDataContract &&
        error.errorSource() == error_source::kErrorSourceUser && !error.isRetriable() &&
        !cugeo::geometry::velox::refusalClass(error) && !cugeo::geometry::velox::evaluationError(error),
        "{}: {}", label, error.what());
    return;
  }
  VELOX_FAIL("{}: expected a data-contract violation", label);
}
// failure is the embedding's invalid argument: a USER VeloxUserError with
// error_code::kInvalidArgument, neither class nor evaluation error.
template <class Failure> void invalid(const char* label, Failure failure) {
  try { failure(); } catch (const VeloxUserError& error) {
    VELOX_CHECK(error.errorCode() == error_code::kInvalidArgument && !cugeo::geometry::velox::refusalClass(error) &&
        !cugeo::geometry::velox::evaluationError(error) && !cugeo::geometry::velox::dataContract(error), "{}: {}", label, error.what());
    return;
  }
  VELOX_FAIL("{}: expected an invalid argument", label);
}
// failure is an engine failure: a non-retriable RUNTIME VeloxRuntimeError
// with errorCode() code, neither class nor evaluation error.
template <class Failure> void runtime(const char* label, const char* code, Failure failure) {
  try { failure(); } catch (const VeloxRuntimeError& error) {
    VELOX_CHECK(error.errorCode() == code && error.errorSource() == error_source::kErrorSourceRuntime &&
        !error.isRetriable() && !cugeo::geometry::velox::refusalClass(error) && !cugeo::geometry::velox::evaluationError(error) &&
        !cugeo::geometry::velox::dataContract(error), "{}: {}", label, error.what());
    return;
  }
  VELOX_FAIL("{}: expected a runtime error", label);
}
template <class Failure> void internal(const char* label, Failure failure) {
  runtime(label, error_code::kInvalidState.c_str(), failure);
}

void run() {
  for (uint32_t code = CUGEO_GEOMETRY_FAMILY_POINT; code <= CUGEO_GEOMETRY_FAMILY_GEOMETRYCOLLECTION; ++code) {
    const CuGeoGeometryFragmentField field{1, CUGEO_GEOMETRY_FIELD_GEOMETRY, 1, 1u << (code - 1), 0};
    VELOX_CHECK_EQ(cugeo::geometry::velox::declaredFamily(field), code);
  }
  memory::MemoryManager::initialize({});
  auto pool = memory::memoryManager()->addLeafPool("refusal-contract");
  auto values = [&](const std::string& id, const RowTypePtr& type) -> core::PlanNodePtr {
    return std::make_shared<core::ValuesNode>(id, std::vector<RowVectorPtr>{
        std::static_pointer_cast<RowVector>(BaseVector::create(type, 0, pool.get()))});
  };
  const auto pair = ROW({"k", "g"}, {BIGINT(), VARBINARY()});
  const std::vector<CuGeoGeometryFragmentField> points{{1, CUGEO_GEOMETRY_FIELD_INT64, 1, 0, 0},
      {2, CUGEO_GEOMETRY_FIELD_GEOMETRY, 1, (1u << (CUGEO_GEOMETRY_FAMILY_POINT - 1)), CUGEO_GEOMETRY_ASSURANCE_VALID}};
  const std::vector<CuGeoGeometryFragmentField> regions{{1, CUGEO_GEOMETRY_FIELD_INT64, 1, 0, 0},
      {2, CUGEO_GEOMETRY_FIELD_GEOMETRY, 1, (1u << (CUGEO_GEOMETRY_FAMILY_POLYGON - 1)), CUGEO_GEOMETRY_ASSURANCE_VALID}};
  struct Join {
    std::array<std::vector<CuGeoGeometryFragmentField>, 2> fields;
    RowTypePtr left;
    uint32_t predicate = CUGEO_GEOMETRY_PREDICATE_WITHIN, kind = CUGEO_GEOMETRY_JOIN_INNER;
    cugeo::geometry::velox::JoinLimits limits{};
    CuGeoGeometryProfile profile = CUGEO_GEOMETRY_PROFILE_POSTGIS;
  };
  auto join = [&](const Join& request) {
    return std::make_shared<cugeo::geometry::velox::SpatialJoinNode>("j", values("p", request.left), values("r", pair),
        request.fields, std::array<uint32_t, 2>{1, 1}, request.predicate, request.kind,
        std::vector<CuGeoGeometryProjection>{{0, 0}, {1, 0}}, std::vector<std::string>{"p", "r"}, request.limits,
        nullptr, request.profile);
  };
  auto admitted = join({{points, regions}, pair});
  VELOX_CHECK_EQ(admitted->config->recipe.join_kind, CUGEO_GEOMETRY_JOIN_INNER);
  VELOX_CHECK(admitted->config->profile() == CUGEO_GEOMETRY_PROFILE_POSTGIS);
  Join presto{{points, regions}, pair};
  presto.profile = CUGEO_GEOMETRY_PROFILE_PRESTO;
  for (auto predicate : {CUGEO_GEOMETRY_PREDICATE_WITHIN, CUGEO_GEOMETRY_PREDICATE_INTERSECTS}) {
    auto allowed = presto; allowed.predicate = predicate;
    VELOX_CHECK(join(allowed)->config->profile() == CUGEO_GEOMETRY_PROFILE_PRESTO);
  }

  auto duplicate = points; duplicate[1].id = 1;
  std::vector<std::string> names; std::vector<TypePtr> types; std::vector<CuGeoGeometryFragmentField> wide;
  for (uint32_t i = 0; i < 4097; ++i) {
    names.push_back("c" + std::to_string(i));
    types.push_back(i == 1 ? TypePtr(VARBINARY()) : TypePtr(BIGINT()));
    wide.push_back(i == 1 ? points[1] : CuGeoGeometryFragmentField{i + 10, CUGEO_GEOMETRY_FIELD_INT64, 1, 0, 0});
  }
  auto nullable = points; nullable[0].nullable = 2;
  auto mixed = points; mixed[1].family_mask = 5;
  auto family = points; family[1].family_mask = 1u << 7;
  cugeo::geometry::velox::JoinLimits zero; zero.buildRows = 0;
  // Twice, interleaved, so a class cached across calls shows.
  for (int round = 0; round < 2; ++round) {
    refused("Polygon first", RefusalClass::MissingCapability, [&] { join({{regions, points}, pair}); });
    refused("duplicate field ID", RefusalClass::UnsupportedMeaning, [&] { join({{duplicate, regions}, pair}); });
    refused("4097 fields", RefusalClass::ResourceLimit, [&] { join({{wide, regions}, ROW(names, types)}); });
    refused("left join", RefusalClass::MissingCapability,
        [&] { join({{points, regions}, pair, CUGEO_GEOMETRY_PREDICATE_WITHIN, CUGEO_GEOMETRY_JOIN_LEFT}); });
    refused("Intersects Polygon first", RefusalClass::MissingCapability,
        [&] { join({{regions, points}, pair, CUGEO_GEOMETRY_PREDICATE_INTERSECTS}); });
    refused("Contains Point first", RefusalClass::MissingCapability,
        [&] { join({{points, regions}, pair, CUGEO_GEOMETRY_PREDICATE_CONTAINS}); });
    invalid("nullable 2", [&] { join({{nullable, regions}, pair}); });
    refused("mixed evaluated family", RefusalClass::MissingCapability, [&] { join({{mixed, regions}, pair}); });
    invalid("undefined family bit", [&] { join({{family, regions}, pair}); });
    // Presto admits Within, Contains and Intersects of a Point and a Polygon; Covers and CoveredBy are outside its profile.
    for (auto predicate : {CUGEO_GEOMETRY_PREDICATE_COVERS, CUGEO_GEOMETRY_PREDICATE_COVERED_BY}) {
      auto other = presto; other.predicate = predicate;
      refused("another predicate under Presto", RefusalClass::UnsupportedMeaning, [&] { join(other); });
    }
    invalid("zero build rows", [&] { join({{points, regions}, pair, CUGEO_GEOMETRY_PREDICATE_WITHIN, CUGEO_GEOMETRY_JOIN_INNER, zero}); });
  }

  const auto scalarType = ROW({"g", "b", "i"}, {VARBINARY(), BOOLEAN(), INTEGER()});
  const std::vector<CuGeoGeometryFragmentField> scalar{
      {1, CUGEO_GEOMETRY_FIELD_GEOMETRY, 1, (1u << (CUGEO_GEOMETRY_FAMILY_POLYGON - 1)), CUGEO_GEOMETRY_ASSURANCE_VALID},
      {2, CUGEO_GEOMETRY_FIELD_BOOLEAN, 1, 0, 0}, {3, CUGEO_GEOMETRY_FIELD_INT32, 1, 0, 0}};
  auto function = [&](uint32_t operation, uint32_t guard, const std::vector<CuGeoGeometryFragmentField>& fields,
      CuGeoGeometryProfile profile = CUGEO_GEOMETRY_PROFILE_POSTGIS) {
    return std::make_shared<cugeo::geometry::velox::SpatialFunctionNode>("f", values("s", scalarType), fields, operation,
        std::vector<uint32_t>{0}, "out", guard, cugeo::geometry::velox::FunctionLimits{}, nullptr,
        cugeo::geometry::velox::FunctionRadius{}, profile);
  };
  auto details = [](const core::PlanNodePtr& node, const std::string& profile, const std::string& other) {
    const auto text = node->toString(true, false);
    VELOX_CHECK(text.find(profile) != std::string::npos && text.find(other) == std::string::npos, "{}", text);
  };
  auto postgis = function(CUGEO_GEOMETRY_FUNCTION_AREA, 1, scalar);
  VELOX_CHECK(postgis->config->profile() == CUGEO_GEOMETRY_PROFILE_POSTGIS);
  details(postgis, "PostGIS planar XY", "Presto");
  details(admitted, "PostGIS planar XY", "Presto");
  // Presto admits Area over a Point or Polygon operand, with or without a guard, and no operation outside its profile.
  auto prestoArea = function(CUGEO_GEOMETRY_FUNCTION_AREA, UINT32_MAX, scalar, CUGEO_GEOMETRY_PROFILE_PRESTO);
  VELOX_CHECK(prestoArea->config->profile() == CUGEO_GEOMETRY_PROFILE_PRESTO);
  details(prestoArea, "Presto planar XY", "PostGIS");
  for (auto profile : {CUGEO_GEOMETRY_PROFILE_POSTGIS, CUGEO_GEOMETRY_PROFILE_PRESTO}) {
    VELOX_CHECK(cugeo::geometry::velox::sdkProfile(profile) == cugeo::geometry::cudf_interop::postgis);
    const auto options = cugeo::geometry::velox::wkbDecodeOptions(profile);
    const bool presto = profile == CUGEO_GEOMETRY_PROFILE_PRESTO;
    VELOX_CHECK(options.project_xy == presto && options.explicit_srid == presto);
  }
  refused("undefined profile", RefusalClass::MissingCapability, [&] { cugeo::geometry::velox::sdkProfile(3); });
  // A guard keeps the call's variant; a guarded call outside the profile is refused through the call.
  auto prestoNPoints = function(CUGEO_GEOMETRY_FUNCTION_NPOINTS, 1, scalar, CUGEO_GEOMETRY_PROFILE_PRESTO);
  VELOX_CHECK_EQ(prestoNPoints->config->recipe.guard_channel, 1u);
  VELOX_CHECK_EQ(prestoNPoints->config->recipe.variant, uint32_t(CUGEO_GEOMETRY_FUNCTION_VARIANT_NPOINTS_OMIT_RING_CLOSURE));
  auto prestoGuardedArea = function(CUGEO_GEOMETRY_FUNCTION_AREA, 1, scalar, CUGEO_GEOMETRY_PROFILE_PRESTO);
  VELOX_CHECK_EQ(prestoGuardedArea->config->recipe.guard_channel, 1u);
  VELOX_CHECK_EQ(prestoGuardedArea->config->recipe.variant, uint32_t(CUGEO_GEOMETRY_FUNCTION_VARIANT_CATALOG));
  refused("guarded XMin under Presto", RefusalClass::UnsupportedMeaning,
      [&] { function(CUGEO_GEOMETRY_FUNCTION_XMIN, 1, scalar, CUGEO_GEOMETRY_PROFILE_PRESTO); });
  refused("XMin under Presto", RefusalClass::UnsupportedMeaning,
      [&] { function(CUGEO_GEOMETRY_FUNCTION_XMIN, UINT32_MAX, scalar, CUGEO_GEOMETRY_PROFILE_PRESTO); });
  auto line = scalar; line[0].family_mask = 1u << (CUGEO_GEOMETRY_FAMILY_LINESTRING - 1);
  refused("Area of a LineString under Presto", RefusalClass::UnsupportedMeaning,
      [&] { function(CUGEO_GEOMETRY_FUNCTION_AREA, UINT32_MAX, line, CUGEO_GEOMETRY_PROFILE_PRESTO); });
  refused("NPoints of a LineString under Presto", RefusalClass::UnsupportedMeaning,
      [&] { function(CUGEO_GEOMETRY_FUNCTION_NPOINTS, UINT32_MAX, line, CUGEO_GEOMETRY_PROFILE_PRESTO); });
  refused("Centroid of a LineString under Presto", RefusalClass::UnsupportedMeaning,
      [&] { function(CUGEO_GEOMETRY_FUNCTION_CENTROID, UINT32_MAX, line, CUGEO_GEOMETRY_PROFILE_PRESTO); });
  // A guard keeps Centroid's variant and Point result under each profile.
  for (auto profile : {CUGEO_GEOMETRY_PROFILE_POSTGIS, CUGEO_GEOMETRY_PROFILE_PRESTO})
    for (uint32_t guard : {UINT32_MAX, 1u}) {
      auto centroid = function(CUGEO_GEOMETRY_FUNCTION_CENTROID, guard, scalar, profile);
      VELOX_CHECK_EQ(centroid->config->recipe.guard_channel, guard);
      VELOX_CHECK_EQ(centroid->config->recipe.variant, profile == CUGEO_GEOMETRY_PROFILE_PRESTO ?
          uint32_t(CUGEO_GEOMETRY_FUNCTION_VARIANT_CENTROID_EMPTY_AS_NULL) : uint32_t(CUGEO_GEOMETRY_FUNCTION_VARIANT_CATALOG));
      VELOX_CHECK_EQ(centroid->config->recipe.result_family, uint32_t(CUGEO_GEOMETRY_FAMILY_POINT));
    }
  for (auto profile : {CUGEO_GEOMETRY_PROFILE_POSTGIS, CUGEO_GEOMETRY_PROFILE_PRESTO}) {
    const bool presto = profile == CUGEO_GEOMETRY_PROFILE_PRESTO;
    auto npoints = function(CUGEO_GEOMETRY_FUNCTION_NPOINTS, UINT32_MAX, scalar, profile);
    VELOX_CHECK_EQ(npoints->config->recipe.variant, presto ? uint32_t(CUGEO_GEOMETRY_FUNCTION_VARIANT_NPOINTS_OMIT_RING_CLOSURE)
        : uint32_t(CUGEO_GEOMETRY_FUNCTION_VARIANT_CATALOG));
    VELOX_CHECK(npoints->outputType()->children().back()->kind() == (presto ? TypeKind::BIGINT : TypeKind::INTEGER));
  }
  auto unassured = scalar; unassured[0].assurance = CUGEO_GEOMETRY_ASSURANCE_MISSING;
  refused("Centroid Int32 guard", RefusalClass::UnsupportedMeaning, [&] { function(CUGEO_GEOMETRY_FUNCTION_CENTROID, 2, scalar); });
  refused("Centroid geometry guard", RefusalClass::UnsupportedMeaning, [&] { function(CUGEO_GEOMETRY_FUNCTION_CENTROID, 0, scalar); });
  refused("NPoints Int32 guard", RefusalClass::UnsupportedMeaning, [&] { function(CUGEO_GEOMETRY_FUNCTION_NPOINTS, 2, scalar); });
  function(CUGEO_GEOMETRY_FUNCTION_AREA, UINT32_MAX, unassured);
  invalid("zero batch rows", [&] {
    cugeo::geometry::velox::FunctionLimits limits; limits.batchRows = 0;
    std::make_shared<cugeo::geometry::velox::SpatialFunctionNode>("f", values("s", scalarType), scalar, CUGEO_GEOMETRY_FUNCTION_AREA,
        std::vector<uint32_t>{0}, "out", UINT32_MAX, limits);
  });

  CuGeoGeometryFragmentDiagnostic diagnostic{}; diagnostic.struct_size = sizeof(diagnostic);
  cugeo::geometry::velox::checkFragment(CUGEO_GEOMETRY_FRAGMENT_SUCCESS, diagnostic);
  for (int round = 0; round < 2; ++round) {
    refused("RESOURCE_LIMIT", RefusalClass::ResourceLimit,
        [&] { cugeo::geometry::velox::checkFragment(CUGEO_GEOMETRY_FRAGMENT_RESOURCE_LIMIT, diagnostic); });
    refused("UNSUPPORTED_MEANING", RefusalClass::UnsupportedMeaning,
        [&] { cugeo::geometry::velox::checkFragment(CUGEO_GEOMETRY_FRAGMENT_UNSUPPORTED_MEANING, diagnostic); });
    refused("MISSING_CAPABILITY", RefusalClass::MissingCapability,
        [&] { cugeo::geometry::velox::checkFragment(CUGEO_GEOMETRY_FRAGMENT_MISSING_CAPABILITY, diagnostic); });
  }
  internal("INVALID_ARGUMENT", [&] { cugeo::geometry::velox::checkFragment(CUGEO_GEOMETRY_FRAGMENT_INVALID_ARGUMENT, diagnostic); });
  internal("INTERNAL", [&] { cugeo::geometry::velox::checkFragment(CUGEO_GEOMETRY_FRAGMENT_INTERNAL, diagnostic); });

  using cugeo::geometry::velox::EvaluationError;
  const auto* contract = cugeo_geometry_cuda_contract_digest();
  cugeo::geometry::velox::require(contract != nullptr && std::strcmp(contract, CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST) == 0,
      RefusalClass::MissingCapability, "cugeo-geometry-cuda", "public contract mismatch");
  cugeo_geometry_cuda_diagnostic sdk = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_diagnostic);
  // Each SDK status by the Velox outcome its meaning in cugeo/geometry/cuda/api.h
  // gives it, written by hand, from checkSpatial and from checkDecode under a
  // nonzero declared SRID and under SRID 0; every status of the generated
  // status_classes must have one, so a status added to the SDK fails here
  // until it does.
  enum class Check { Spatial, DecodeSrid, DecodeZero };
  for (auto input : {Check::Spatial, Check::DecodeSrid, Check::DecodeZero}) {
    std::vector<cugeo_geometry_cuda_status> covered;
    auto run = [&](cugeo_geometry_cuda_status status) {
      if (input == Check::Spatial) cugeo::geometry::velox::checkSpatial(status, sdk);
      else cugeo::geometry::velox::checkDecode(status, sdk, input == Check::DecodeSrid ? 4326 : 0);
    };
    auto check = [&](cugeo_geometry_cuda_status status) {
      covered.push_back(status);
      return [&, status] { run(status); };
    };
    run(CUGEO_GEOMETRY_CUDA_SUCCESS);
    covered.push_back(CUGEO_GEOMETRY_CUDA_SUCCESS);
    for (auto status : {CUGEO_GEOMETRY_CUDA_CAPACITY, CUGEO_GEOMETRY_CUDA_HOST_ALLOCATION_FAILED})
      refused("SDK limit", RefusalClass::ResourceLimit, check(status));
    for (auto status : {CUGEO_GEOMETRY_CUDA_UNSUPPORTED, CUGEO_GEOMETRY_CUDA_UNSUPPORTED_IMPLEMENTATION})
      refused("SDK capability", RefusalClass::MissingCapability, check(status));
    failed("SDK negative radius", EvaluationError::NegativeRadius, check(CUGEO_GEOMETRY_CUDA_NEGATIVE_RADIUS));
    failed("SDK non-finite distance", EvaluationError::NonFiniteDistance, check(CUGEO_GEOMETRY_CUDA_NON_FINITE_DISTANCE));
    failed("SDK distance evaluation", EvaluationError::DistanceEvaluationFailed, check(CUGEO_GEOMETRY_CUDA_DISTANCE_EVALUATION_FAILED));
    failed("SDK geometry evaluation", EvaluationError::GeometryEvaluationFailed, check(CUGEO_GEOMETRY_CUDA_GEOMETRY_EVALUATION_FAILED));
    if (input == Check::Spatial) failed("operands of two SRIDs", EvaluationError::MixedSrid, check(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH));
    else if (input == Check::DecodeSrid) failed("declared SRID mismatch", EvaluationError::SridMismatch, check(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH));
    else violated("SRID under declared SRID 0", check(CUGEO_GEOMETRY_CUDA_CRS_MISMATCH));
    runtime("SDK cancelled", cugeo::geometry::velox::kCancelled, check(CUGEO_GEOMETRY_CUDA_CANCELLED));
    runtime("SDK device failure", cugeo::geometry::velox::kDeviceFailure, check(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR));
    for (auto status : {CUGEO_GEOMETRY_CUDA_STALE_RESOURCE, CUGEO_GEOMETRY_CUDA_WRONG_OWNER, CUGEO_GEOMETRY_CUDA_NOT_READY})
      internal("SDK internal", check(status));
    if (input == Check::Spatial) internal("engine bad descriptor", check(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR));
    else failed("decoded bad descriptor", EvaluationError::InvalidGeometry, check(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR));
    for (cugeo_geometry_cuda_status status : {cugeo_geometry_cuda_status{4}, cugeo_geometry_cuda_status{-1}}) internal("SDK undefined status", check(status));
    for (const auto& row : cugeo::geometry::cudf_interop::status_classes)
      VELOX_CHECK(std::find(covered.begin(), covered.end(), row.status) != covered.end(),
          "{} has no expected Velox outcome", row.name);
  }
  // The lifecycle policy raises as checkSpatial does for engine input, and a
  // provider that broke its contract as an engine failure.
  using cugeo::geometry::velox::EngineFailure;
  refused("policy limit", RefusalClass::ResourceLimit, [&] { EngineFailure::raise(CUGEO_GEOMETRY_CUDA_CAPACITY, sdk, "page"); });
  runtime("policy cancelled", cugeo::geometry::velox::kCancelled, [&] { EngineFailure::raise(CUGEO_GEOMETRY_CUDA_CANCELLED, sdk, "page"); });
  internal("policy engine descriptor", [&] { EngineFailure::raise(CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, sdk, "page"); });
  internal("policy broken contract", [&] { EngineFailure::raise(CUGEO_GEOMETRY_CUDA_SUCCESS, sdk, "page"); });
  // The SDK returns BAD_DESCRIPTOR for a missing output and for a zero host
  // budget before it touches a device; neither is invalid geometry.
  cugeo_geometry_cuda_context_options options = CUGEO_GEOMETRY_CUDA_STRUCT_INIT(cugeo_geometry_cuda_context_options);
  options.provider = CUGEO_GEOMETRY_CUDA_PROVIDER_CUDA_CPP; options.profile = CUGEO_GEOMETRY_CUDA_PROFILE_POSTGIS;
  options.owned_device_bytes = 1ull << 20;  options.output_rows = 16;
  options.point_tile = 128; options.work_per_launch = 4096;
  internal("context without output", [&] {
    cugeo::geometry::velox::checkSpatial(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, nullptr, &sdk), sdk);
  });
  options.host_output_bytes = 0;
  cugeo_geometry_cuda_context* context = nullptr;
  internal("context with a zero host budget", [&] {
    cugeo::geometry::velox::checkSpatial(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST, &options, &context, &sdk), sdk);
  });
  VELOX_CHECK_NULL(context);
  std::cout << "fragment and SDK statuses to refusal classes and evaluation errors: PASS\n";
}
} // namespace
int main() {
  try { run(); return 0; }
  catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
