// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: engine schema checks, output projections and immutable fragment binding.
// Does not own: canonical selection, table conversion, resources or spatial work.
#include <cugeo/geometry/velox/registration/join.h>
#include <cugeo/geometry/velox/registration/schema.h>
#include <limits>

namespace cugeo::geometry::velox {
using namespace facebook::velox;
namespace {
std::shared_ptr<const JoinConfig> compile(
    const core::PlanNodePtr& points, const core::PlanNodePtr& regions,
    const std::array<std::vector<CuGeoGeometryFragmentField>, 2>& fields,
    std::array<uint32_t, 2> geometries, uint32_t predicate, uint32_t joinKind,
    const std::vector<CuGeoGeometryProjection>& projections, JoinLimits limits,
    std::shared_ptr<JoinObservations> observed, CuGeoGeometryProfile profile) {
  require(points && regions, RefusalClass::UnsupportedMeaning, "spatial join", "an input plan is missing");
  VELOX_USER_CHECK(limits.spatialDeviceBytes && limits.hostBytes && limits.buildRows && limits.buildBytes &&
      limits.pageRows && limits.pointTile && limits.workPerLaunch, "spatial join: every join limit is nonzero");
  require(limits.pageRows <= uint64_t(std::numeric_limits<int32_t>::max()),
      RefusalClass::ResourceLimit, "spatial join", "page rows lie outside the cuDF batch extent");
  CuGeoGeometryFragmentRequest request{};
  request.struct_size = sizeof(request);
  std::array<core::PlanNodePtr, 2> inputs{points, regions};
  for (size_t side = 0; side < 2; ++side) {
    const auto& type = inputs[side]->outputType();
    validateSchema(type,fields[side]);
    request.inputs[side] = {fields[side].data(), uint32_t(fields[side].size()), geometries[side]};
  }
  require(projections.size() <= UINT32_MAX, RefusalClass::ResourceLimit, "spatial join",
      "the projection count exceeds the fragment ABI's 32-bit count");
  request.operation = predicate; request.join_kind = joinKind;
  request.profile = profile;
  request.projections = projections.data(); request.projection_count = projections.size();
  CuGeoGeometryFragmentDiagnostic diagnostic{};
  diagnostic.struct_size = sizeof(diagnostic);
  CuGeoGeometryCompiledFragment* raw = nullptr;
  auto status = cugeo_geometry_fragment_compile(&request, &raw, &diagnostic);
  std::shared_ptr<CuGeoGeometryCompiledFragment> authority(raw, cugeo_geometry_fragment_release);
  checkFragment(status, diagnostic);
  auto configuration = std::make_shared<JoinConfig>();
  configuration->authority = std::move(authority);
  VELOX_CHECK_EQ(cugeo_geometry_fragment_recipe(raw, &configuration->recipe), CUGEO_GEOMETRY_FRAGMENT_SUCCESS);
  // The join operators probe inputs[0] as the Point side of an inner join.
  VELOX_CHECK_EQ(configuration->recipe.join_kind, CUGEO_GEOMETRY_JOIN_INNER);
  VELOX_CHECK_EQ(configuration->recipe.point_input, 0);
  for (uint32_t index = 0; index < configuration->recipe.projection_count; ++index) {
    CuGeoGeometryProjection projection{};
    VELOX_CHECK_EQ(cugeo_geometry_fragment_projection(raw, index, &projection), CUGEO_GEOMETRY_FRAGMENT_SUCCESS);
    configuration->projections.push_back({projection.input, projection.channel});
  }
  configuration->limits = limits;
  configuration->fields = fields;
  configuration->observations = observed ? std::move(observed) : std::make_shared<JoinObservations>();
  return configuration;
}
} // namespace
SpatialJoinNode::SpatialJoinNode(core::PlanNodeId id, core::PlanNodePtr points,
    core::PlanNodePtr regions, const std::array<std::vector<CuGeoGeometryFragmentField>, 2>& declarations,
    std::array<uint32_t, 2> geometries, uint32_t predicate, uint32_t joinKind,
    const std::vector<CuGeoGeometryProjection>& projections, std::vector<std::string> names, JoinLimits limits,
    std::shared_ptr<JoinObservations> observed, CuGeoGeometryProfile profile)
    : PlanNode(std::move(id)), config(compile(points, regions, declarations, geometries, predicate, joinKind,
                                            projections, limits, std::move(observed), profile)),
      sources_{std::move(points), std::move(regions)} {
  require(names.size() == config->projections.size(), RefusalClass::UnsupportedMeaning, "spatial join",
      "the output names differ from the projections");
  std::vector<TypePtr> types;
  for (auto projection : config->projections) {
    types.push_back(sources_[projection.input]->outputType()->childAt(projection.channel));
  }
  output_ = ROW(std::move(names), std::move(types));
}
void SpatialJoinNode::addDetails(std::stringstream& output) const {
  output << "predicate=" << config->recipe.operation
         << "; " << profileName(config->profile()) << "; typed Rust fragment; device pairs; page="
         << config->limits.pageRows;
}
} // namespace cugeo::geometry::velox
