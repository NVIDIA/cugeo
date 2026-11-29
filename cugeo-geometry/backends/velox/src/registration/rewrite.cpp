// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: typed native expression lowering, lineage propagation and node insertion.
// Does not own: spatial admission rules, GPU algorithms or relational execution.
#include <cugeo/geometry/velox/registration/rewrite.h>
#include <cugeo/geometry/velox/registration/function.h>
#include <cugeo/geometry/velox/registration/join.h>
#include <cugeo/geometry/velox/registration/schema.h>
#include <set>
namespace cugeo::geometry::velox {
using namespace facebook::velox;
namespace {
struct Relation { core::PlanNodePtr node; std::vector<CuGeoGeometryFragmentField> fields; };
uint32_t ordinaryKind(const TypePtr& type) {
  switch (type->kind()) {
    case TypeKind::BOOLEAN: return 1;
    case TypeKind::INTEGER: return 2;
    case TypeKind::BIGINT: return 3;
    case TypeKind::DOUBLE: return 4;
    case TypeKind::VARCHAR: return 5;
    case TypeKind::VARBINARY: return 6;
    default: refuse(RefusalClass::MissingCapability,type->toString(),"no fragment column carries this type");
  }
}
class Rewriter {
 public:
  Rewriter(const SourceDeclarations& sources,const SpatialBindings& bindings)
      : sources_(sources),bindings_(bindings) {}
  void inventory(const core::PlanNodePtr& node) {
    require(nodes_.insert(node->id()).second,RefusalClass::UnsupportedMeaning,node->id(),"the native plan ID is duplicated");
    for (const auto& source:node->sources()) inventory(source);
  }
  Relation lower(const core::PlanNodePtr& node) {
    if (node->sources().empty()) {
      auto found=sources_.find(node->id());
      require(found!=sources_.end(),RefusalClass::UnsupportedMeaning,node->id(),"the leaf has no typed source declarations");
      validateSchema(node->outputType(),found->second); return {node,found->second};
    }
    if (auto project=std::dynamic_pointer_cast<const core::ProjectNode>(node)) {
      auto input=lower(node->sources()[0]); std::vector<core::TypedExprPtr> expressions;
      std::vector<CuGeoGeometryFragmentField> fields;
      for (const auto& expression:project->projections()) {
        auto lowered=value(input,expression); auto field=declaration(input,lowered);
        field.id=freshField(fields); fields.push_back(field); expressions.push_back(std::move(lowered));
      }
      return {core::ProjectNode::Builder(*project).source(input.node).projections(expressions).build(),fields};
    }
    if (auto filter=std::dynamic_pointer_cast<const core::FilterNode>(node)) {
      auto input=lower(node->sources()[0]); const auto original=input.node->outputType();
      const auto fields=input.fields; auto condition=value(input,filter->filter());
      auto output=core::FilterNode::Builder(*filter).source(input.node).filter(condition).build();
      return {trim(output,original),fields};
    }
    if (auto join=std::dynamic_pointer_cast<const core::NestedLoopJoinNode>(node)) return spatialJoin(*join);
    if (auto join=std::dynamic_pointer_cast<const core::HashJoinNode>(node)) {
      auto left=lower(node->sources()[0]),right=lower(node->sources()[1]);
      if (join->filter() && containsSpatial(join->filter())) {
        require(join->joinType()==core::JoinType::kInner,RefusalClass::MissingCapability,join->id(),
            "a spatial hash-join residual requires inner match semantics");
        // The residual's demand domain is the equality-matched occurrence bag.
        // Keep its hidden operands through the join, then restore the caller's
        // projection after evaluation. Moving it to either input would decode
        // unmatched rows and change errors, guards and multiplicity.
        auto names=left.node->outputType()->names();
        auto types=left.node->outputType()->children();
        for (size_t i=0;i<right.node->outputType()->size();++i) {
          const auto& name=right.node->outputType()->nameOf(i);
          require(std::find(names.begin(),names.end(),name)==names.end(),RefusalClass::UnsupportedMeaning,name,
              "the residual column is ambiguous");
          names.push_back(name); types.push_back(right.node->outputType()->childAt(i));
        }
        auto output=core::HashJoinNode::Builder(*join).left(left.node).right(right.node)
            .filter(nullptr).outputType(ROW(names,types)).build();
        Relation matched{output,joinedFields(output->outputType(),left,right)};
        auto condition=value(matched,join->filter());
        auto filtered=std::make_shared<core::FilterNode>(id(),condition,matched.node);
        return {trim(filtered,join->outputType()),joinedFields(join->outputType(),left,right)};
      }
      auto output=core::HashJoinNode::Builder(*join).left(left.node).right(right.node).build();
      return {output,joinedFields(output->outputType(),left,right)};
    }
    auto input=lower(node->sources()[0]);
    require(node->sources().size()==1,RefusalClass::MissingCapability,node->id(),"no rewrite for a native multi-input consumer");
    if (auto sort=std::dynamic_pointer_cast<const core::OrderByNode>(node))
      return {core::OrderByNode::Builder(*sort).source(input.node).build(),input.fields};
    if (auto limit=std::dynamic_pointer_cast<const core::LimitNode>(node))
      return {core::LimitNode::Builder(*limit).source(input.node).build(),input.fields};
    if (auto group=std::dynamic_pointer_cast<const core::AggregationNode>(node)) {
      auto output=core::AggregationNode::Builder(*group).source(input.node).build();
      std::vector<CuGeoGeometryFragmentField> fields;
      for (const auto& type:output->outputType()->children())
        fields.push_back({freshField(fields),ordinaryKind(type),1,0,0});
      return {output,fields};
    }
    refuse(RefusalClass::MissingCapability,node->name(),"no rewrite for this native consumer");
  }
 private:
  std::string id() {
    for (;;) { auto name="cugeo_insert_"+std::to_string(++next_); if(nodes_.insert(name).second) return name; }
  }
  uint32_t freshField(const std::vector<CuGeoGeometryFragmentField>& fields) {
    // Among fields.size()+1 candidate IDs at least one is unused.
    for (uint32_t value=0;value<=fields.size();++value)
      if (std::none_of(fields.begin(),fields.end(),[&](auto field){return field.id==value;})) return value;
    VELOX_UNREACHABLE();
  }
  CuGeoGeometryFragmentField declaration(const Relation& input,const core::TypedExprPtr& expression) {
    if (auto field=std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(expression))
      return input.fields.at(channel(input,field));
    return {0,ordinaryKind(expression->type()),1,0,0};
  }
  uint32_t channel(const Relation& input,const core::TypedExprPtr& expression) {
    auto field=std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(expression);
    require(field && field->isInputColumn(),RefusalClass::MissingCapability,expression->toString(),"a spatial argument resolves to a row field");
    auto channel=input.node->outputType()->getChildIdx(field->name());
    require(input.node->outputType()->childAt(channel)->equivalent(*field->type()),RefusalClass::UnsupportedMeaning,field->name(),
        "the field's physical type differs from the expression's");
    return channel;
  }
  core::PlanNodePtr trim(core::PlanNodePtr node,const RowTypePtr& type) {
    if (node->outputType()->equivalent(*type)) return node;
    std::vector<core::TypedExprPtr> columns;
    for (size_t i=0;i<type->size();++i) columns.push_back(std::make_shared<core::FieldAccessTypedExpr>(type->childAt(i),type->nameOf(i)));
    return std::make_shared<core::ProjectNode>(id(),type->names(),columns,node);
  }
  bool containsSpatial(const core::TypedExprPtr& expression) {
    if (auto call=std::dynamic_pointer_cast<const core::CallTypedExpr>(expression))
      if (bindings_.scalar.count(call->name()) || bindings_.predicates.count(call->name())) return true;
    return std::any_of(expression->inputs().begin(),expression->inputs().end(),[&](auto child){return containsSpatial(child);});
  }
  core::TypedExprPtr value(Relation& input,const core::TypedExprPtr& expression,uint32_t guard=UINT32_MAX) {
    auto call=std::dynamic_pointer_cast<const core::CallTypedExpr>(expression);
    if (!call) {
      require(!containsSpatial(expression),RefusalClass::MissingCapability,expression->toString(),"no rewrite for this native expression shape");
      return expression;
    }
    if (call->name()=="if" && containsSpatial(expression)) {
      require(call->inputs().size()==3 && guard==UINT32_MAX,RefusalClass::MissingCapability,call->name(),"no rewrite for a nested guard domain");
      auto otherwise=std::dynamic_pointer_cast<const core::ConstantTypedExpr>(call->inputs()[2]);
      require(otherwise && otherwise->isNull(),RefusalClass::MissingCapability,call->name(),"a spatial CASE requires a typed NULL else");
      const auto condition=channel(input,call->inputs()[0]);
      require(input.fields[condition].kind==CUGEO_GEOMETRY_FIELD_BOOLEAN,RefusalClass::UnsupportedMeaning,call->name(),"a spatial CASE guard is Boolean");
      return value(input,call->inputs()[1],condition);
    }
    auto binding=bindings_.scalar.find(call->name());
    if (binding==bindings_.scalar.end()) {
      if (!containsSpatial(expression)) return expression;
      const auto demand=bindings_.ordinary.find(call->name());
      require(demand!=bindings_.ordinary.end(),RefusalClass::MissingCapability,call->name(),
          "a spatial call lies beneath an ordinary call with no bound demand");
      require(demand->second==OrdinaryDemand::AllInputRows,RefusalClass::UnsupportedMeaning,call->name(),
          "the ordinary evaluation domain is undefined");
      // A wrapper in an IF branch also needs its inactive-row result/error
      // contract. Eagerness alone does not prove that contract.
      require(guard==UINT32_MAX,RefusalClass::MissingCapability,call->name(),"no rewrite for an ordinary wrapper within a guarded branch");
      std::vector<core::TypedExprPtr> children;
      for (const auto& child:call->inputs()) children.push_back(value(input,child));
      return std::make_shared<core::CallTypedExpr>(call->type(),children,call->name());
    }
    const auto operation=binding->second;
    const size_t arity=operation==CUGEO_GEOMETRY_FUNCTION_DWITHIN ? 3 : operation==CUGEO_GEOMETRY_FUNCTION_DISTANCE ? 2 : 1;
    require(call->inputs().size()==arity,RefusalClass::UnsupportedMeaning,call->name(),"the native call's arity differs from the bound operation's");
    std::vector<uint32_t> arguments;
    for (size_t i=0;i<(operation==CUGEO_GEOMETRY_FUNCTION_DISTANCE || operation==CUGEO_GEOMETRY_FUNCTION_DWITHIN ? 2 : 1);++i) {
      require(guard==UINT32_MAX || !containsSpatial(call->inputs()[i]),RefusalClass::MissingCapability,call->name(),
          "no rewrite for a guarded nested spatial argument");
      arguments.push_back(channel(input,value(input,call->inputs()[i])));
    }
    FunctionRadius radius;
    if (operation==CUGEO_GEOMETRY_FUNCTION_DWITHIN) {
      auto literal=std::dynamic_pointer_cast<const core::ConstantTypedExpr>(call->inputs()[2]);
      require(literal && literal->type()->kind()==TypeKind::DOUBLE,RefusalClass::MissingCapability,call->name(),"the radius is a DOUBLE literal");
      radius=literal->isNull() ? FunctionRadius{CUGEO_GEOMETRY_RADIUS_NULL} :
          FunctionRadius{CUGEO_GEOMETRY_RADIUS_VALUE,literal->value().value<double>()};
    }
    auto name=id(); while(input.node->outputType()->containsChild(name)) name=id();
    auto node=std::make_shared<SpatialFunctionNode>(id(),input.node,input.fields,operation,arguments,
        name,guard,FunctionLimits{},nullptr,radius);
    require(node->outputType()->children().back()->equivalent(*call->type()),RefusalClass::UnsupportedMeaning,call->name(),
        "the declared return type differs from the canonical result");
    const auto& recipe=node->config->recipe;
    input.fields.push_back({freshField(input.fields),node->config->publishedKind(),1,recipe.result_family ? 1u << (recipe.result_family - 1) : 0,
        uint32_t(CUGEO_GEOMETRY_ASSURANCE_MISSING)});
    input.node=node; return std::make_shared<core::FieldAccessTypedExpr>(call->type(),name);
  }
  std::vector<CuGeoGeometryFragmentField> joinedFields(const RowTypePtr& type,const Relation& left,const Relation& right) {
    std::vector<CuGeoGeometryFragmentField> fields;
    for (const auto& name:type->names()) {
      const auto inLeft=left.node->outputType()->containsChild(name),inRight=right.node->outputType()->containsChild(name);
      require(inLeft!=inRight,RefusalClass::UnsupportedMeaning,name,"the join column is ambiguous");
      auto field=(inLeft ? left.fields : right.fields).at((inLeft ? left.node : right.node)->outputType()->getChildIdx(name));
      field.id=freshField(fields); field.nullable=1; fields.push_back(field);
    }
    return fields;
  }
  Relation spatialJoin(const core::NestedLoopJoinNode& join) {
    auto left=lower(join.sources()[0]),right=lower(join.sources()[1]);
    if (!join.joinCondition() || !containsSpatial(join.joinCondition())) {
      auto node=core::NestedLoopJoinNode::Builder(join).left(left.node).right(right.node).build();
      return {node,joinedFields(node->outputType(),left,right)};
    }
    auto call=std::dynamic_pointer_cast<const core::CallTypedExpr>(join.joinCondition());
    const auto binding=call ? bindings_.predicates.find(call->name()) : bindings_.predicates.end();
    require(binding!=bindings_.predicates.end() && call->type()->kind()==TypeKind::BOOLEAN &&
        call->inputs().size()==2,RefusalClass::MissingCapability,join.id(),
        "no rewrite for a spatial join condition other than one bound predicate call");
    uint32_t kind=CUGEO_GEOMETRY_JOIN_INNER;
    switch (join.joinType()) {
      case core::JoinType::kInner: break;
      case core::JoinType::kLeft: kind=CUGEO_GEOMETRY_JOIN_LEFT; break;
      default: refuse(RefusalClass::MissingCapability,join.id(),"the fragment ABI has no join kind for this native join");
    }
    auto first=std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(call->inputs()[0]);
    auto second=std::dynamic_pointer_cast<const core::FieldAccessTypedExpr>(call->inputs()[1]);
    require(first && second,RefusalClass::MissingCapability,join.id(),"the predicate operands are row fields");
    // The ABI applies the predicate to the inputs in order and the runtime
    // takes the Point first: a declared Point second operand is stated first
    // through the converse predicate.
    auto predicate=binding->second;
    const auto& secondInput=left.node->outputType()->containsChild(second->name()) ? left : right;
    if (secondInput.fields.at(channel(secondInput,second)).family_mask==1u<<(CUGEO_GEOMETRY_FAMILY_POINT-1)) {
      std::swap(first,second);
      switch (predicate) {
        case CUGEO_GEOMETRY_PREDICATE_CONTAINS: predicate=CUGEO_GEOMETRY_PREDICATE_WITHIN; break;
        case CUGEO_GEOMETRY_PREDICATE_WITHIN: predicate=CUGEO_GEOMETRY_PREDICATE_CONTAINS; break;
        case CUGEO_GEOMETRY_PREDICATE_COVERS: predicate=CUGEO_GEOMETRY_PREDICATE_COVERED_BY; break;
        case CUGEO_GEOMETRY_PREDICATE_COVERED_BY: predicate=CUGEO_GEOMETRY_PREDICATE_COVERS; break;
        default: break;
      }
    }
    if (!left.node->outputType()->containsChild(first->name())) {
      // Only an inner join keeps its meaning when the inputs swap.
      require(kind==CUGEO_GEOMETRY_JOIN_INNER,RefusalClass::MissingCapability,join.id(),
          "no rewrite for an outer join whose first predicate operand is on the right");
      std::swap(left,right);
    }
    const auto pc=channel(left,first),rc=channel(right,second);
    std::vector<CuGeoGeometryProjection> projections;
    for (const auto& name:join.outputType()->names()) {
      const bool l=left.node->outputType()->containsChild(name),r=right.node->outputType()->containsChild(name);
      require(l!=r,RefusalClass::UnsupportedMeaning,name,"the join output is ambiguous");
      projections.push_back({l ? 0u : 1u,uint32_t((l ? left.node : right.node)->outputType()->getChildIdx(name))});
    }
    auto node=std::make_shared<SpatialJoinNode>(join.id(),left.node,right.node,std::array{left.fields,right.fields},
        std::array<uint32_t,2>{pc,rc},predicate,kind,projections,join.outputType()->names());
    require(node->outputType()->equivalent(*join.outputType()),RefusalClass::UnsupportedMeaning,join.id(),
        "the spatial join's output type differs from the native join's");
    return {node,joinedFields(node->outputType(),left,right)};
  }
  const SourceDeclarations& sources_; const SpatialBindings& bindings_;
  std::set<std::string> nodes_; uint64_t next_=0;
};
} // namespace
core::PlanNodePtr insertSpatialFragments(core::PlanNodePtr plan,const SourceDeclarations& sources,const SpatialBindings& bindings) {
  require(plan!=nullptr,RefusalClass::UnsupportedMeaning,"rewrite","the native plan is missing");
  Rewriter rewriter(sources,bindings); rewriter.inventory(plan);
  return rewriter.lower(plan).node;
}
} // namespace cugeo::geometry::velox
