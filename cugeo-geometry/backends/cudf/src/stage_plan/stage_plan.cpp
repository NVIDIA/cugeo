// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the StagePlan entry points: implementation names, the StagePlan
// accessors, the builder's build order, decode proofs and field liveness,
// and the StagePlan constructor. It does not own the individual validation passes, which live
// in stage_plan_relations.cpp, stage_plan_expressions.cpp and
// stage_plan_regions.cpp.

#include "geometry_literal_contract.hpp"
#include "stage_plan/stage_plan_builder.hpp"
#include "stage_plan/stage_region_shape.hpp"
#include "stage_plan/stage_qual_order.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

char const* known_implementation_name(std::uint64_t implementation) noexcept {
  switch (implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_UNIT: return "UNIT";
    case CUGEO_GEOMETRY_CUDF_IMPL_READ: return "READ";
    case CUGEO_GEOMETRY_CUDF_IMPL_FILTER: return "FILTER";
    case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT: return "PROJECT";
    case CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN: return "CONSTANT_JOIN";
    case CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE: return "SCALARIZE";
    case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE: return "AGGREGATE";
    case CUGEO_GEOMETRY_CUDF_IMPL_SORT: return "SORT";
    case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW: return "WINDOW";
    case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K: return "TOP_K";
    case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT: return "LIMIT";
    case CUGEO_GEOMETRY_CUDF_IMPL_RESULT: return "RESULT";
    case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN: return "SPATIAL_JOIN";
    case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN: return "KNN_JOIN";
    case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN: return "EQUI_JOIN";
    default: return nullptr;
  }
}

char const* implementation_name(std::uint64_t implementation) noexcept {
  auto const* name = known_implementation_name(implementation);
  return name != nullptr ? name : "unknown";
}

bool has_stage_executor(std::uint64_t implementation) noexcept {
  switch (implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_UNIT:
    case CUGEO_GEOMETRY_CUDF_IMPL_READ:
    case CUGEO_GEOMETRY_CUDF_IMPL_FILTER:
    case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT:
    case CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN:
    case CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE:
    case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE:
    case CUGEO_GEOMETRY_CUDF_IMPL_SORT:
    case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW:
    case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K:
    case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT:
    case CUGEO_GEOMETRY_CUDF_IMPL_RESULT:
    case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN:
    case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN:
    case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN: return true;
    default: return false;
  }
}

bool is_topology_predicate(Call call) noexcept {
  return call == Call::kIntersects || call == Call::kContains ||
         call == Call::kWithin || call == Call::kCovers ||
         call == Call::kCoveredBy || call == Call::kTouches;
}

bool is_spatial_predicate(Call call) noexcept {
  return is_topology_predicate(call) || call == Call::kDWithin;
}

std::uint32_t spatial_operation(Call call) noexcept {
  switch (call) {
    case Call::kIntersects: return 1;
    case Call::kContains: return 2;
    case Call::kWithin: return 3;
    case Call::kCovers: return 4;
    case Call::kCoveredBy: return 5;
    case Call::kDWithin: return 6;
    case Call::kTouches: return 7;
    default: return 0;
  }
}

std::span<Field const> StagePlan::fields_of(std::size_t relation) const {
  auto const& value = relations_.at(relation);
  return std::span<Field const>{fields_}.subspan(value.first_field,
                                                 value.field_count);
}

std::span<Field const> StagePlan::scope_fields_of(std::size_t relation) const {
  auto const& value = relations_.at(relation);
  return std::span<Field const>{fields_}.subspan(
      value.first_field, std::max(value.field_count, value.scope_field_count));
}

bool StagePlan::true_literal(std::size_t index) const {
  auto const& value = expressions_.at(index);
  if (value.kind != ExprKind::kLiteral || value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN ||
      value.type.nullable) {
    return false;
  }
  auto const& literal = operation(value.op_index);
  return literal.value_valid == 1 && literal.value_bits == 1;
}

bool StagePlan::unclosed_rings(std::size_t index) const {
  std::vector<std::size_t> pending{index};
  while (!pending.empty()) {
    auto const& next = expressions_.at(pending.back());
    pending.pop_back();
    if (next.kind == ExprKind::kField &&
        scope_fields_of(next.relation)[next.field_ordinal].unclosed_rings) {
      return true;
    }
    if (next.kind != ExprKind::kCall) continue;
    if (next.call == Call::kMakeEnvelope) return true;
    for (auto const argument : call_arguments(next)) pending.push_back(argument);
  }
  return false;
}

bool StagePlan::points_only(std::size_t index) const {
  auto const& value = expressions_.at(index);
  if (value.kind == ExprKind::kField) {
    return scope_fields_of(value.relation)[value.field_ordinal].points_only;
  }
  if (value.kind == ExprKind::kLiteral) {
    if (value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) return false;
    auto const& literal = operation(value.op_index);
    if (literal.value_valid == 0) return true;
    auto const contract = parse_geometry_wkt_literal(literal.semantic_name);
    return contract.has_value() && contract->family_mask == CUGEO_GEOMETRY_CUDF_FAMILY_POINT;
  }
  if (value.kind != ExprKind::kCall) return false;
  auto const arguments = call_arguments(value);
  switch (value.call) {
    case Call::kMakePoint:
      return true;
    case Call::kSetSrid:
      return points_only(arguments[0]);
    case Call::kCaseWhen:
      return points_only(arguments[1]) && points_only(arguments[2]);
    case Call::kCoalesce:
      return std::all_of(arguments.begin(), arguments.end(),
                         [&](std::size_t argument) { return points_only(argument); });
    default:
      return false;
  }
}

std::span<std::size_t const> StagePlan::call_arguments(
    Expr const& expression) const {
  return std::span<std::size_t const>{arguments_}.subspan(
      expression.first_argument, expression.argument_count);
}

bool StagePlan::read_field_decoded(std::size_t read_relation,
                                   std::size_t ordinal) const {
  for (auto const& proof : decode_proofs_) {
    if (proof.read == read_relation && proof.ordinal == ordinal) {
      return !proof.program_decoded && (!proof.collection_member || read_field_point_xy(read_relation, ordinal)) && !proof.raw_use &&
             !proof.emptiness_only && !proof.occurrences.empty();
    }
  }
  return false;
}

bool StagePlan::read_field_point_xy(std::size_t read_relation, std::size_t ordinal) const {
  return fields_of(read_relation)[ordinal].read_decode == CUGEO_GEOMETRY_CUDF_READ_DECODE_POINT_XY;
}

bool StagePlan::checked_xy_points(std::size_t expression) const {
  auto const* field = source_geometry_field(expression);
  return field != nullptr && read_field_decoded(field->origin_read, field->origin_ordinal) &&
         read_field_point_xy(field->origin_read, field->origin_ordinal);
}

std::uint32_t StagePlan::decode_family(std::size_t expression) const {
  auto const* field = source_geometry_field(expression);
  return field == nullptr ? 0 : fields_of(field->origin_read)[field->origin_ordinal].decode_family;
}

bool StagePlan::read_field_raw(std::size_t read_relation, std::size_t ordinal) const {
  for (auto const& proof : decode_proofs_) {
    if (proof.read == read_relation && proof.ordinal == ordinal) return proof.raw_use;
  }
  return false;
}

bool StagePlan::read_field_program_decoded(std::size_t read_relation, std::size_t ordinal) const {
  for (auto const& proof : decode_proofs_) {
    if (proof.read == read_relation && proof.ordinal == ordinal)
      return proof.program_decoded || (proof.collection_member && !read_field_point_xy(read_relation, ordinal));
  }
  return false;
}

bool StagePlan::read_field_collection_member(std::size_t read_relation, std::size_t ordinal) const {
  for (auto const& proof : decode_proofs_) {
    if (proof.read == read_relation && proof.ordinal == ordinal)
      return proof.collection_member && !proof.program_decoded && !proof.raw_use;
  }
  return false;
}

bool StagePlan::read_field_emptiness(std::size_t read_relation,
                                     std::size_t ordinal) const {
  for (auto const& proof : decode_proofs_) {
    if (proof.read == read_relation && proof.ordinal == ordinal) {
      return proof.emptiness_only;
    }
  }
  return false;
}

bool StagePlan::field_published(std::size_t relation, std::size_t ordinal) const {
  return field_published_.at(relations_.at(relation).first_field + ordinal);
}

bool StagePlan::field_live(std::size_t relation, std::size_t ordinal) const {
  auto const& value = relations_.at(relation);
  if (ordinal >= value.field_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage field liveness");
  }
  return field_live_.at(value.first_field + ordinal);
}

bool StagePlan::kept_field_live(std::size_t relation, std::size_t ordinal) const {
  auto const& value = relations_.at(relation);
  if (ordinal >= value.field_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage field liveness");
  }
  return field_kept_.at(value.first_field + ordinal) ||
         key_read_.at(value.first_field + ordinal);
}

StagePlan::ScalarProvider StagePlan::scalar_provider(
    std::size_t relation, std::size_t ordinal) const {
  auto const fields = scope_fields_of(relation);
  if (ordinal >= fields.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage scalar provider ordinal");
  }
  return scalar_providers_.at(relations_.at(relation).first_field + ordinal);
}

bool StagePlan::conditional_scalar(std::size_t stage) const {
  return conditional_scalars_.at(stage);
}

std::span<std::uint64_t const> StagePlan::decode_occurrences(
    std::size_t read_relation, std::size_t ordinal) const {
  for (auto const& proof : decode_proofs_) {
    if (proof.read == read_relation && proof.ordinal == ordinal) {
      return proof.occurrences;
    }
  }
  return {};
}

SpatialJoinRegion const& StagePlan::spatial_join(std::size_t stage) const {
  auto const index = region_of_stage_.at(stage);
  if (stages_.at(stage).implementation != CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN ||
      index >= spatial_join_regions_.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "spatial join region lookup");
  }
  return spatial_join_regions_[index];
}

EquiJoinRegion const& StagePlan::equi_join(std::size_t stage) const {
  auto const index = region_of_stage_.at(stage);
  if (stages_.at(stage).implementation != CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN ||
      index >= equi_join_regions_.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "equi join region lookup");
  }
  return equi_join_regions_[index];
}

KnnJoinRegion const& StagePlan::knn_join(std::size_t stage) const {
  auto const index = region_of_stage_.at(stage);
  if (stages_.at(stage).implementation != CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN || index >= knn_join_regions_.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "KNN join region lookup");
  }
  return knn_join_regions_[index];
}

void StagePlanBuilder::build() {
  p_.descriptor_ = &d_;
  if (d_.stage_count < 2 || d_.stages == nullptr || d_.operations == nullptr ||
      d_.boundaries == nullptr || d_.semantics == nullptr ||
      d_.boundary_count != d_.stage_count) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage program extent");
  }
  index_operations();
  check_expression_graph();
  create_relations();
  p_.region_of_stage_.assign(p_.stages_.size(), kNone);
  for (std::size_t r = 0; r < p_.relations_.size(); ++r) wire_relation(r);
  for (auto const& stage : p_.stages_) check_stage_inputs(stage);
  // Every stage but the RESULT feeds a later stage: an unconsumed stage would
  // be computed (or streamed) for nothing, and no emitter produces one.
  {
    std::vector<bool> consumed(p_.stages_.size(), false);
    for (auto const& stage : p_.stages_) {
      for (auto const input : stage.inputs) consumed[input] = true;
    }
    for (std::size_t s = 0; s + 1 < consumed.size(); ++s) {
      if (!consumed[s]) fail(s, kNone, "the stage's output is never consumed");
    }
  }
  for (auto const& stage : p_.stages_) {
    current_stage_ = stage.index;
    for (auto r = stage.first_relation; r <= stage.output(); ++r) {
      relation_parameters(r);
      relation_fields(r);
      relation_expressions(r);
      check_relation(r);
    }
    check_requirements(stage.index);
    check_output_kind(stage);
  }
  auto const& result = p_.relations_.back();
  if (result.kind != RelKind::kResult) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage program result");
  }
  p_.result_input_ = result.input;
  field_liveness();
  classify_collected_reads();
  decode_proofs();
  null_tested_decodes();
  check_value_terms();
  bind_knn_distances();
  bind_dwithin_distances();
  share_point_pair_metrics();
  for (auto const& stage : p_.stages_) {
    current_stage_ = stage.index;
    check_regions(stage);
  }
  // ST_Area(ST_Intersection(a, b)) measures the overlap
  // without writing the intersection (stage_geometry_overlay.cpp).
  for (auto& expression : p_.expressions_) {
    if (expression.kind != ExprKind::kCall || expression.call != Call::kArea) continue;
    auto const& argument = p_.expressions_[p_.call_arguments(expression)[0]];
    expression.overlap_area = argument.kind == ExprKind::kCall && argument.call == Call::kIntersection;
  }
  // The row-error scopes read the join regions; the deferred rejections
  // read them and the decode proofs.
  row_error_scopes();
  deferred_rejections();
  for (auto& relation : p_.relations_) {
    if (relation.kind != RelKind::kFilter &&
        !(relation.kind == RelKind::kJoin && !relation.left_join &&
          !relation.semi_join && !relation.anti_join)) continue;
    if (relation.condition == kNone) continue;
    std::vector<std::size_t> conjuncts;
    and_chain(p_, relation.condition, conjuncts);
    for (auto const expression : conjuncts) {
      bool parameter = false;
      if (field_leaves(p_, expression, &parameter).empty() && parameter) {
        relation.parameter_quals.push_back(expression);
      }
    }
  }
}

bool StagePlanBuilder::same_source_field(std::size_t read_x, std::size_t ordinal_x,
                                         std::size_t read_y, std::size_t ordinal_y) const {
  auto const& rx = p_.relations_[read_x];
  auto const& ry = p_.relations_[read_y];
  if (rx.kind != RelKind::kRead || ry.kind != RelKind::kRead) return false;
  auto const& ox = d_.operations[rx.op_index];
  auto const& oy = d_.operations[ry.op_index];
  auto const tx = tail(rx.op_index);
  auto const ty = tail(ry.op_index);
  return ox.semantic_name.size == oy.semantic_name.size &&
         (ox.semantic_name.size == 0 ||
          std::memcmp(ox.semantic_name.data, oy.semantic_name.data,
                      static_cast<std::size_t>(ox.semantic_name.size)) == 0) &&
         ordinal_x + 1 < tx.size() && ordinal_y + 1 < ty.size() &&
         tx[1 + ordinal_x].arguments[1] == ty[1 + ordinal_y].arguments[1];
}

namespace {

// The plain FIELD items of every Project: each only forwards its input field.
std::vector<bool> forwarding_items(StagePlan const& plan) {
  std::vector<bool> forwarding(plan.expressions().size(), false);
  for (auto const& relation : plan.relations()) {
    if (relation.kind != RelKind::kProject) continue;
    for (std::size_t k = 0; k < relation.item_count; ++k) {
      auto const item = plan.items()[relation.first_item + k];
      if (plan.expressions()[item].kind == ExprKind::kField) forwarding[item] = true;
    }
  }
  return forwarding;
}

}

std::vector<bool> StagePlan::live_fields(std::vector<bool> const& forwarding,
                                         std::vector<bool> const& unevaluated, bool precise,
                                         bool expressions) const {
  std::vector<bool> live(fields_.size(), false);
  for (std::size_t e = 0; e < expressions_.size(); ++e) {
    auto const& value = expressions_[e];
    if (expressions && value.kind == ExprKind::kField && !(precise && forwarding[e]) &&
        !unevaluated[e]) {
      live[relations_[value.relation].first_field + value.field_ordinal] = true;
    }
  }
  auto const& result = relations_.back();
  for (std::size_t i = 0; i < result.field_count; ++i) live[result.first_field + i] = true;
  // Consumers follow their inputs in relation order, so one reverse sweep
  // carries every use back to its source.
  for (auto r = relations_.size(); r-- > 0;) {
    auto const& relation = relations_[r];
    auto pass = [&](std::size_t input, std::size_t offset, bool all) {
      auto const& source = relations_[input];
      if (input >= r) throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage relation order");
      for (std::size_t i = 0; i < source.field_count; ++i) {
        if (all || live[relation.first_field + offset + i]) live[source.first_field + i] = true;
      }
    };
    switch (relation.kind) {
      case RelKind::kFilter:
      case RelKind::kSort:
      case RelKind::kTopK:
      case RelKind::kLimit:
      case RelKind::kWindow:
      case RelKind::kResult:
        pass(relation.input, 0, false);
        break;
      case RelKind::kJoin:
        pass(relation.input, 0, false);
        pass(relation.right, relations_[relation.input].field_count, false);
        break;
      case RelKind::kScalarize:
        pass(relation.input, 0, true);
        break;
      case RelKind::kProject:
        for (std::size_t k = 0; precise && expressions && k < relation.item_count; ++k) {
          auto const item = items_[relation.first_item + k];
          auto const& value = expressions_[item];
          if (forwarding[item] && live[relation.first_field + k]) {
            live[relations_[value.relation].first_field + value.field_ordinal] = true;
          }
        }
        break;
      case RelKind::kUnit:
      case RelKind::kRead:
      case RelKind::kAggregate:
        break;
    }
  }
  return live;
}

void StagePlan::drop_unevaluated_reads() {
  // Every place an expression is read: call arguments and the relations'
  // conditions, items, sort keys, aggregate arguments and window reads.
  // An expression is unevaluated when each of its reads is a condition or
  // sort key the chosen strategy does not evaluate, or an argument of an
  // unevaluated call.
  std::vector<std::size_t> reads(expressions_.size(), 0);
  std::vector<std::size_t> skipped(expressions_.size(), 0);
  std::vector<std::size_t> pending;
  for (auto const& value : expressions_) {
    for (auto const argument : call_arguments(value)) ++reads[argument];
  }
  for (auto const& relation : relations_) {
    auto const strategy = strategies_[relation.stage].strategy;
    auto read = [&](std::size_t expression, bool evaluated) {
      if (expression == kNone) return;
      ++reads[expression];
      if (!evaluated) pending.push_back(expression);
    };
    if (relation.kind == RelKind::kWindow) {
      for (auto const expression : window_reads(relation)) read(expression, true);
      continue;
    }
    read(relation.condition,
         !(relation.kind == RelKind::kJoin && strategy == Strategy::kPositionalRankJoin));
    for (auto const expression : relation.parameter_quals) read(expression, true);
    auto const keys = relation.kind == RelKind::kSort || relation.kind == RelKind::kTopK;
    for (std::size_t k = 0; k < relation.item_count; ++k) {
      if (keys) {
        read(sort_keys_[relation.first_item + k].expression,
             !(relation.kind == RelKind::kSort && strategy == Strategy::kPresorted));
      } else {
        read(items_[relation.first_item + k], true);
      }
    }
    for (std::size_t k = 0; k < relation.aggregate_count; ++k) {
      read(aggregates_[relation.first_aggregate + k].expression, true);
    }
  }
  if (pending.empty()) return;
  std::vector<bool> unevaluated(expressions_.size(), false);
  while (!pending.empty()) {
    auto const expression = pending.back();
    pending.pop_back();
    if (++skipped[expression] < reads[expression]) continue;
    unevaluated[expression] = true;
    for (auto const argument : call_arguments(expressions_[expression])) {
      pending.push_back(argument);
    }
  }
  field_live_ = live_fields(forwarding_items(*this), unevaluated, true, true);
}

void StagePlanBuilder::field_liveness() {
  p_.scalar_providers_.resize(p_.fields_.size());
  p_.conditional_scalars_.assign(p_.stages_.size(), false);
  for (auto const& relation : p_.relations_) {
    auto copy = [&](std::size_t input, std::size_t offset) {
      auto const& source = p_.relations_[input];
      std::copy_n(p_.scalar_providers_.begin() + source.first_field, source.field_count,
                  p_.scalar_providers_.begin() + relation.first_field + offset);
    };
    switch (relation.kind) {
      case RelKind::kScalarize:
        for (std::size_t i = 0; i < relation.field_count; ++i) {
          p_.scalar_providers_[relation.first_field + i] = {relation.stage, i};
        }
        break;
      case RelKind::kProject:
        for (std::size_t i = 0; i < relation.item_count; ++i) {
          auto const& item = p_.expressions_[p_.items_[relation.first_item + i]];
          if (item.kind == ExprKind::kField) {
            p_.scalar_providers_[relation.first_field + i] =
                p_.scalar_provider(item.relation, item.field_ordinal);
          }
        }
        break;
      case RelKind::kJoin:
        copy(relation.right, p_.relations_[relation.input].field_count);
        [[fallthrough]];
      case RelKind::kFilter:
      case RelKind::kSort:
      case RelKind::kTopK:
      case RelKind::kLimit:
      case RelKind::kResult:
      case RelKind::kWindow:
        copy(relation.input, 0);
        break;
      default:
        break;
    }
  }
  auto const forwarding = forwarding_items(p_);
  // Every FIELD is evaluated, so the field it reads is live. With `precise`,
  // a Project item that only forwards its input field makes that field live
  // only when the item's own output is, since a dead forwarding item is not
  // evaluated (apply_project); without it, every item counts.
  std::vector<bool> const evaluated(p_.expressions_.size(), false);
  auto const sweep = [&](bool precise, bool expressions = true) {
    return p_.live_fields(forwarding, evaluated, precise, expressions);
  };
  p_.field_live_ = sweep(true);
  p_.field_published_ = sweep(true, false);
  // Breakers keep what any item reads, dead forwarding items included: the
  // fused evaluators evaluate every item.
  p_.field_kept_ = sweep(false);
  // The FIELDs each SORT / TOP_K key, and each WINDOW key and function
  // argument, reads, at the ordinal the breaker's own (identically ordered,
  // for a WINDOW leading) fields share.
  auto& keys = p_.key_read_;
  keys.assign(p_.fields_.size(), false);
  for (auto const& relation : p_.relations_) {
    auto const sort = relation.kind == RelKind::kSort || relation.kind == RelKind::kTopK;
    auto const key_relation = sort || relation.kind == RelKind::kWindow;
    std::vector<std::pair<std::size_t, bool>> pending;
    if (relation.kind == RelKind::kWindow) {
      for (auto e : p_.window_reads(relation)) pending.emplace_back(e, false);
    } else {
      if (relation.condition != kNone) pending.emplace_back(relation.condition, false);
      for (std::size_t i = 0; i < relation.item_count; ++i) {
        auto const e = sort ? p_.sort_keys_[relation.first_item + i].expression
                            : p_.items_[relation.first_item + i];
        if (relation.kind != RelKind::kProject || !forwarding[e] ||
            p_.field_live_[relation.first_field + i]) {
          pending.emplace_back(e, false);
        }
      }
      for (std::size_t i = 0; i < relation.aggregate_count; ++i) {
        auto const e = p_.aggregates_[relation.first_aggregate + i].expression;
        if (e != kNone) pending.emplace_back(e, false);
      }
    }
    while (!pending.empty()) {
      auto const [expression, guarded] = pending.back();
      pending.pop_back();
      auto const& value = p_.expressions_[expression];
      if (value.kind == ExprKind::kField) {
        if (key_relation && value.relation == relation.input) {
          keys[relation.first_field + value.field_ordinal] = true;
        }
        auto const provider = p_.scalar_provider(value.relation, value.field_ordinal);
        if (guarded && provider.stage != kNone) p_.conditional_scalars_[provider.stage] = true;
      }
      auto const arguments = p_.call_arguments(value);
      for (std::size_t i = 0; i < arguments.size(); ++i) {
        auto const conditional = value.call == Call::kCaseWhen ? i == 1 || i == 2
            : value.call == Call::kCoalesce ? i > 0
            : value.call == Call::kAnd || value.call == Call::kOr;
        pending.emplace_back(arguments[i], guarded || conditional);
      }
    }
  }
}

void StagePlanBuilder::decode_proofs() {
  auto proof = [&](std::size_t read, std::size_t ordinal) -> StagePlan::DecodeProof& {
    for (auto& value : p_.decode_proofs_) {
      if (value.read == read && value.ordinal == ordinal) return value;
    }
    p_.decode_proofs_.push_back({read, ordinal, false, false, {}});
    return p_.decode_proofs_.back();
  };
  for (auto const read : p_.reads_) {
    auto const fields = p_.fields_of(read);
    for (std::size_t i = 0; i < fields.size(); ++i) {
      if (fields[i].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BINARY) (void)proof(read, i);
    }
  }
  // Per expression: its references, and those that are ST_IsEmpty operands.
  // Every reference counts: call arguments, Filter/Join conditions, Project
  // items and Aggregate keys, Sort/TopK keys, aggregate arguments, and
  // Window keys and function arguments.
  std::vector<std::size_t> references(p_.expressions_.size(), 0);
  std::vector<std::size_t> emptiness(p_.expressions_.size(), 0);
  for (auto const& value : p_.expressions_) {
    if (value.kind != ExprKind::kCall) continue;
    for (auto const argument : p_.call_arguments(value)) {
      ++references[argument];
      if (value.call == Call::kIsEmpty) ++emptiness[argument];
    }
  }
  for (auto const& relation : p_.relations_) {
    if (relation.kind == RelKind::kWindow) {
      for (auto const expression : p_.window_reads(relation)) ++references[expression];
      continue;
    }
    if (relation.condition != kNone) ++references[relation.condition];
    for (std::size_t k = 0; k < relation.item_count; ++k) {
      ++references[relation.kind == RelKind::kSort || relation.kind == RelKind::kTopK
                       ? p_.sort_keys_[relation.first_item + k].expression
                       : p_.items_[relation.first_item + k]];
    }
    for (std::size_t k = 0; k < relation.aggregate_count; ++k) {
      auto const expression = p_.aggregates_[relation.first_aggregate + k].expression;
      if (expression != kNone) ++references[expression];
    }
  }
  std::vector<bool> other_use(p_.decode_proofs_.size(), false);
  // A decode over a field whose value passes through from a Read output.
  for (std::size_t e = 0; e < p_.expressions_.size(); ++e) {
    auto const& value = p_.expressions_[e];
    if (value.kind != ExprKind::kCall || value.call != Call::kGeomFromWkb) continue;
    auto const& argument = p_.expressions_[p_.call_arguments(value)[0]];
    auto const& field = p_.scope_fields_of(argument.relation)[argument.field_ordinal];
    if (field.origin_read == kNone) {
      fail(p_.relations_[argument.relation].stage, value.op_index,
           "geom_from_wkb over a field no READ stage produces");
    }
    auto& entry = proof(field.origin_read, field.origin_ordinal);
    entry.occurrences.push_back(value.occurrence);
    if (references[e] == 0 || emptiness[e] != references[e]) {
      other_use.resize(p_.decode_proofs_.size(), false);
      other_use[static_cast<std::size_t>(&entry - p_.decode_proofs_.data())] = true;
    }
  }
  other_use.resize(p_.decode_proofs_.size(), false);
  for (std::size_t i = 0; i < p_.decode_proofs_.size(); ++i) {
    auto& entry = p_.decode_proofs_[i];
    entry.emptiness_only = !entry.occurrences.empty() && !other_use[i];
  }
  // Raw uses: a Binary Read value published by the result or ordered by
  // MIN/MAX.
  for (auto const& field : p_.fields_of(p_.relations_.size() - 1)) {
    if (field.origin_read != kNone && field.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_BINARY) {
      proof(field.origin_read, field.origin_ordinal).raw_use = true;
    }
  }
  for (auto const& aggregate : p_.aggregates_) {
    if (aggregate.kind != AggregateKind::kMin && aggregate.kind != AggregateKind::kMax) continue;
    auto const& argument = p_.expressions_[aggregate.expression];
    if (argument.kind != ExprKind::kField || argument.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_BINARY) {
      continue;
    }
    auto const& field = p_.scope_fields_of(argument.relation)[argument.field_ordinal];
    if (field.origin_read != kNone) {
      proof(field.origin_read, field.origin_ordinal).raw_use = true;
    }
  }
  for (auto& value : p_.decode_proofs_) {
    std::sort(value.occurrences.begin(), value.occurrences.end());
    value.occurrences.erase(
        std::unique(value.occurrences.begin(), value.occurrences.end()),
        value.occurrences.end());
  }
  for (auto& target : p_.decode_proofs_) {
    std::optional<std::pair<bool, std::int32_t>> policy;
    bool mixed = false;
    for (auto const& source : p_.decode_proofs_) {
      if (!same_source_field(target.read, target.ordinal, source.read, source.ordinal)) continue;
      if (source.raw_use && !source.occurrences.empty() && !source.emptiness_only) mixed = true;
      for (auto const occurrence : source.occurrences) {
        for (auto const& expression : p_.expressions_) {
          if (expression.occurrence != occurrence) continue;
          auto const current = std::pair{expression.wkb_explicit_srid, expression.wkb_srid};
          if (policy.has_value() && *policy != current) mixed = true;
          policy = current;
          break;
        }
      }
    }
    target.program_decoded = mixed && !target.emptiness_only && !target.occurrences.empty();
  }
  auto decoded_sources = [&](std::size_t root, bool axes) {
    std::vector<std::size_t> found, pending{root};
    std::vector<bool> seen(p_.expressions_.size(), false);
    while (!pending.empty()) {
      auto const index = pending.back(); pending.pop_back();
      if (seen[index]) continue;
      seen[index] = true;
      auto const& expression = p_.expressions_[index];
      if (expression.kind == ExprKind::kCall && expression.call == Call::kGeomFromWkb) {
        found.push_back(index);
      } else if (expression.kind == ExprKind::kField) {
        auto const id = p_.scope_fields_of(expression.relation)[expression.field_ordinal].id;
        for (auto const& relation : p_.relations_) {
          if (relation.kind != RelKind::kProject) continue;
          auto fields = p_.fields_of(static_cast<std::size_t>(&relation - p_.relations_.data()));
          for (std::size_t i = 0; i < relation.item_count; ++i) {
            if (fields[i].id == id) pending.push_back(p_.items_[relation.first_item + i]);
          }
        }
      } else if (axes && expression.kind == ExprKind::kCall &&
                 expression.call != Call::kCentroid && expression.call != Call::kEnvelope && expression.call != Call::kBuffer) {
        for (auto const argument : p_.call_arguments(expression)) {
          if (spatial_logical_type(p_.expressions_[argument].type.logical)) pending.push_back(argument);
        }
      }
    }
    return found;
  };
  std::vector<bool> geography_uses(p_.expressions_.size(), false), ordinary_uses(p_.expressions_.size(), false);
  auto axes_use = [&](std::size_t root, bool geography) {
    for (auto const source : decoded_sources(root, true)) {
      (geography ? geography_uses : ordinary_uses)[source] = true;
    }
  };
  std::vector<bool> has_consumer(p_.expressions_.size(), false), all_families(p_.expressions_.size(), true);
  auto consume = [&](std::size_t root, bool every_family, bool names_m, bool keeps_axes) {
    for (auto const source : decoded_sources(root, keeps_axes)) {
      auto& expression = p_.expressions_[source];
      has_consumer[source] = true;
      all_families[source] = all_families[source] && every_family;
      expression.wkb_names_m |= names_m;
      expression.wkb_keeps_axes |= keeps_axes;
    }
  };
  for (auto const& expression : p_.expressions_) {
    if (expression.kind != ExprKind::kCall || expression.call == Call::kGeomFromWkb) continue;
    bool every = false;
    switch (expression.call) {
      case Call::kDistance: case Call::kDWithin: case Call::kArea:
      case Call::kCentroid: case Call::kEnvelope: case Call::kBoundary: case Call::kBuffer:
      case Call::kNPoints: case Call::kGeometryType: case Call::kStGeometryType:
      case Call::kXMin: case Call::kYMin: case Call::kXMax: case Call::kYMax:
      case Call::kIsEmpty: case Call::kToGeography: case Call::kSetSrid: every = true; break;
      default: break;
    }
    for (auto const argument : p_.call_arguments(expression)) {
      if (spatial_logical_type(p_.expressions_[argument].type.logical)) {
        consume(argument, every, expression.call == Call::kGeometryType,
                expression.call == Call::kToGeography || expression.call == Call::kBoundary);
        if (expression.call == Call::kToGeography) axes_use(argument, true);
        else if (expression.call != Call::kSetSrid &&
                 p_.expressions_[argument].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) axes_use(argument, false);
      }
    }
  }
  // Collection assembly requires the original dimensions.
  // Planar XY decoding cannot distinguish them.
  for (auto const& relation : p_.relations_) {
    if (relation.kind != RelKind::kAggregate) {
      continue;
    }
    for (std::size_t i = 0; i < relation.aggregate_count; ++i) {
      auto const& spec = p_.aggregates_[relation.first_aggregate + i];
      if (spec.kind == AggregateKind::kCollect) {
        consume(spec.expression, true, false, !spec.collect_planar);
        axes_use(spec.expression, false);
        for (auto const source : decoded_sources(spec.expression, true))
          p_.expressions_[source].wkb_collect_member = true;
      }
    }
  }
  for (auto& proof : p_.decode_proofs_) {
    for (auto const& expression : p_.expressions_) {
      if (expression.wkb_collect_member &&
          std::find(proof.occurrences.begin(), proof.occurrences.end(), expression.occurrence) !=
              proof.occurrences.end()) proof.collection_member = true;
    }
  }
  auto keep_field = [&](std::uint32_t id, bool ordinary) {
    for (auto const& relation : p_.relations_) {
      if (relation.kind != RelKind::kProject) continue;
      auto fields = p_.fields_of(static_cast<std::size_t>(&relation - p_.relations_.data()));
      for (std::size_t i = 0; i < relation.item_count; ++i) {
        if (fields[i].id == id) {
          auto const root = p_.items_[relation.first_item + i];
          consume(root, true, false, true);
          if (ordinary) axes_use(root, false);
        }
      }
    }
  };
  for (auto const& field : p_.fields_of(p_.relations_.size() - 1)) {
    if (spatial_logical_type(field.type.logical)) keep_field(field.id, field.type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY);
  }
  for (auto const& key : p_.sort_keys_) {
    if (spatial_logical_type(p_.expressions_[key.expression].type.logical)) {
      consume(key.expression, true, false, true);
      if (p_.expressions_[key.expression].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) axes_use(key.expression, false);
    }
  }
  for (std::size_t i = 0; i < p_.expressions_.size(); ++i) {
    p_.expressions_[i].wkb_every_family_consumer = has_consumer[i] && all_families[i];
    p_.expressions_[i].wkb_preserve_axes = geography_uses[i] && !ordinary_uses[i];
  }
}

// A Read field whose value is only tested for NULL, while another Read of
// its input decodes the same source field, binds that decoded geometry (the
// other Read's occurrences): the decode is strict, so the geometry is NULL
// exactly where the WKB is, and the input need not keep the WKB as well.
void StagePlanBuilder::null_tested_decodes() {
  auto const forwarding = forwarding_items(p_);
  std::vector<bool> null_operand(p_.expressions_.size(), false);
  std::vector<bool> other_operand(p_.expressions_.size(), false);
  for (auto const& value : p_.expressions_) {
    if (value.kind != ExprKind::kCall) continue;
    for (auto const argument : p_.call_arguments(value)) {
      (value.call == Call::kIsNull ? null_operand : other_operand)[argument] = true;
    }
  }
  // Per decode proof: whether a FIELD tests it for NULL, and whether one
  // reads its value any other way.
  std::vector<bool> tested(p_.decode_proofs_.size(), false);
  std::vector<bool> valued(p_.decode_proofs_.size(), false);
  for (std::size_t e = 0; e < p_.expressions_.size(); ++e) {
    auto const& value = p_.expressions_[e];
    if (value.kind != ExprKind::kField) continue;
    auto const& field = p_.scope_fields_of(value.relation)[value.field_ordinal];
    if (field.origin_read == kNone) continue;
    for (std::size_t i = 0; i < p_.decode_proofs_.size(); ++i) {
      auto const& proof = p_.decode_proofs_[i];
      if (proof.read != field.origin_read || proof.ordinal != field.origin_ordinal) continue;
      if (null_operand[e] && !other_operand[e]) {
        tested[i] = true;
      } else if (other_operand[e] || !forwarding[e]) {
        valued[i] = true;
      }
    }
  }
  for (std::size_t i = 0; i < p_.decode_proofs_.size(); ++i) {
    auto& proof = p_.decode_proofs_[i];
    if (!tested[i] || valued[i] || proof.raw_use || !proof.occurrences.empty()) continue;
    for (auto const& other : p_.decode_proofs_) {
      if (other.read != proof.read && p_.read_field_decoded(other.read, other.ordinal) &&
          same_source_field(proof.read, proof.ordinal, other.read, other.ordinal)) {
        proof.occurrences = other.occurrences;
        break;
      }
    }
  }
}

bool StagePlan::source_geometry(std::size_t index) const {
  return source_geometry_field(index) != nullptr;
}

Field const* StagePlan::source_geometry_field(std::size_t index) const {
  for (std::size_t depth = 0; depth <= expressions_.size() + relations_.size(); ++depth) {
    auto const& value = expressions_[index];
    if (value.kind == ExprKind::kCall) {
      if (value.call == Call::kGeomFromWkb) {
        auto const& input = expressions_[call_arguments(value)[0]];
        if (input.kind != ExprKind::kField) return nullptr;
        auto const& field = scope_fields_of(input.relation)[input.field_ordinal];
        return field.origin_read != kNone ? &field : nullptr;
      }
      if (value.call != Call::kSetSrid) return nullptr;
      auto const args = call_arguments(value);
      if (!operation(expressions_[args[1]].op_index).value_valid) return nullptr;
      index = args[0];
      continue;
    }
    if (value.kind != ExprKind::kField || value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY)
      return nullptr;
    auto const& field = scope_fields_of(value.relation)[value.field_ordinal];
    if (field.origin_read != kNone) return &field;
    bool found = false;
    for (std::size_t relation = 0; relation < relations_.size() && !found; ++relation) {
      auto const& producer = relations_[relation];
      if (producer.kind != RelKind::kProject) continue;
      auto const fields = fields_of(relation);
      for (std::size_t item = 0; item < producer.item_count; ++item) {
        if (fields[item].id == field.id) {
          index = items_[producer.first_item + item];
          found = true;
          break;
        }
      }
    }
    if (!found) return nullptr;
  }
  return nullptr;
}

StagePlan::StagePlan(cugeo_geometry_cudf_program_desc const& descriptor, StrategyChoice choice) {
  StagePlanBuilder{descriptor, *this}.build();
  strategies_.reserve(stages_.size());
  for (auto const& stage : stages_) {
    strategies_.push_back(choose_strategy(*this, stage.index, choice));
  }
  drop_unevaluated_reads();
  chains_ = form_chains(*this);
}

FusedChain const* StagePlan::chain_into(std::size_t stage) const noexcept {
  for (auto const& chain : chains_) {
    if (chain.consumer == stage) return &chain;
  }
  return nullptr;
}

std::vector<std::string> StagePlan::segment_labels(std::size_t stage) const {
  std::vector<std::string> labels;
  for (auto const& chain : chains_) {
    if (chain.consumer == stage ||
        std::find(chain.stages.begin(), chain.stages.end(), stage) != chain.stages.end()) {
      labels.push_back(segment_label(chain));
    }
  }
  return labels;
}

std::span<cugeo_geometry_cudf_stage_demand const> StagePlan::demands(std::size_t stage) const noexcept {
  auto const& record = descriptor_->stages[stage];
  if (record.demand_count == 0) return {};
  return {descriptor_->demands + record.demand_offset,
          static_cast<std::size_t>(record.demand_count)};
}

void check_runtime_capabilities(cugeo_geometry_cudf_program_desc const& descriptor, bool transforms) {
  if (transforms) return;
  for (std::size_t i = 0; i < descriptor.operation_count; ++i) {
    auto const& operation = descriptor.operations[i];
    if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL &&
        call_of(operation.semantic_name) == Call::kTransform) {
      StagePlan const plan{descriptor};
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "spatial:transform requires a coordinate transformation executor");
    }
  }
}

}
