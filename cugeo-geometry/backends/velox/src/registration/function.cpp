// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: typed scalar schema/physical compatibility and shared Rust compilation.
// Does not own: semantic rules, CUDA, row demand execution or geometry work.
#include <cugeo/geometry/velox/registration/function.h>
#include <cugeo/geometry/velox/registration/schema.h>
#include <algorithm>
#include <limits>
namespace cugeo::geometry::velox {
using namespace facebook::velox;
namespace {
std::shared_ptr<const FunctionConfig> compile(core::PlanNodePtr input,
    const std::vector<CuGeoGeometryFragmentField>& fields,uint32_t operation,
    const std::vector<uint32_t>& arguments,uint32_t guard,FunctionLimits limits,
    std::shared_ptr<FunctionObservations> observations,FunctionRadius radius,CuGeoGeometryProfile profile) {
  require(input!=nullptr,RefusalClass::UnsupportedMeaning,"spatial function","the input plan is missing");
  validateSchema(input->outputType(),fields);
  VELOX_USER_CHECK(limits.spatialDeviceBytes && limits.hostBytes && limits.batchRows && limits.pointTile &&
      limits.workPerLaunch, "spatial function: every limit is nonzero");
  require(limits.batchRows<=uint64_t(std::numeric_limits<int32_t>::max()),RefusalClass::ResourceLimit,
      "spatial function","batch rows lie within the cuDF batch extent");
  require(arguments.size()>0 && arguments.size()<=2,RefusalClass::UnsupportedMeaning,"spatial function",
      "a scalar call takes one or two geometry arguments");
  CuGeoGeometryFunctionRequest request{}; request.struct_size=sizeof(request);
  request.fields=fields.data(); request.field_count=fields.size(); request.operation=operation;
  request.argument_count=arguments.size(); request.guard_channel=guard;
  request.radius_state=radius.state;
  request.radius=radius.state==CUGEO_GEOMETRY_RADIUS_VALUE ? radius.value : 0.;
  request.profile=profile;
  std::copy(arguments.begin(),arguments.end(),request.arguments);
  CuGeoGeometryCompiledFunction* raw=nullptr; CuGeoGeometryFragmentDiagnostic diagnostic{};
  diagnostic.struct_size=sizeof(diagnostic);
  const auto status=cugeo_geometry_function_compile(&request,&raw,&diagnostic);
  std::shared_ptr<CuGeoGeometryCompiledFunction> authority(raw,cugeo_geometry_function_release);
  checkFragment(status,diagnostic);
  auto config=std::make_shared<FunctionConfig>(); config->authority=std::move(authority);
  VELOX_CHECK_EQ(cugeo_geometry_function_recipe(raw,&config->recipe),CUGEO_GEOMETRY_FRAGMENT_SUCCESS);
  config->fields=fields; config->limits=limits;
  config->observations=observations ? std::move(observations) : std::make_shared<FunctionObservations>();
  return config;
}
} // namespace
SpatialFunctionNode::SpatialFunctionNode(core::PlanNodeId id,core::PlanNodePtr input,
    const std::vector<CuGeoGeometryFragmentField>& fields,uint32_t operation,std::vector<uint32_t> arguments,
    std::string name,uint32_t guard,FunctionLimits limits,std::shared_ptr<FunctionObservations> observations,
    FunctionRadius radius,CuGeoGeometryProfile profile)
    : PlanNode(std::move(id)),
      config(compile(input,fields,operation,arguments,guard,limits,std::move(observations),radius,profile)),
      sources_{std::move(input)} {
  auto names=sources_[0]->outputType()->names(); auto types=sources_[0]->outputType()->children();
  require(!name.empty() && std::find(names.begin(),names.end(),name)==names.end(),
      RefusalClass::UnsupportedMeaning,"spatial function","the output name is empty or duplicates an input");
  names.push_back(std::move(name)); types.push_back(physicalType(config->publishedKind()));
  output_=ROW(std::move(names),std::move(types));
}
void SpatialFunctionNode::addDetails(std::stringstream& out) const {
  out<<"typed Rust scalar="<<config->recipe.operation<<"; "<<profileName(config->profile())
     <<"; demanded rows; device output";
}
} // namespace cugeo::geometry::velox
