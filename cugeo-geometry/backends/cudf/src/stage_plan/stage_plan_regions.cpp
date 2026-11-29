// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the per-stage checks run after relations and expressions are built:
// relation shape, requirements, the implementation-to-output-kind table, the
// fused-region validators (predicate aggregate, spatial join, KNN join), the
// check of VALUE demand terms, the binding of ST_Distance to KNN pairs and to
// a FILTER's ST_DWithin conjunct, and the readers of a generic ST_Collect
// output for its member-state strategies. It does not
// own relation or expression building (stage_plan_relations.cpp,
// stage_plan_expressions.cpp).

#include "stage_plan/stage_plan_builder.hpp"
#include "stage_plan/stage_qual_order.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace cugeo::geometry::cudf::detail::stage {

void StagePlanBuilder::check_relation(std::size_t index) {
  auto const& relation = p_.relations_[index];
  auto const& operation = d_.operations[relation.op_index];
  auto const stage = relation.stage;
  switch (relation.kind) {
    case RelKind::kRead: {
      auto const records_tail = tail(relation.op_index);
      auto const fields = p_.fields_of(index);
      if (records_tail.empty() ||
          records_tail[0].kind != CUGEO_GEOMETRY_CUDF_RECORD_READ_BINDING ||
          records_tail[0].arguments[1] != fields.size() ||
          records_tail.size() != fields.size() + 1) {
        fail(stage, relation.op_index, "Read binding records");
      }
      for (std::size_t i = 0; i < fields.size(); ++i) {
        if (records_tail[1 + i].arguments[2] != fields[i].id) {
          fail(stage, relation.op_index, "Read field ids");
        }
      }
      break;
    }
    case RelKind::kScalarize: {
      auto const input_fields = p_.fields_of(relation.input);
      auto const fields = p_.fields_of(index);
      if (input_fields.size() != 1 || fields.size() != 1 ||
          !fields[0].type.nullable ||
          !fields[0].type.same_value(input_fields[0].type)) {
        fail(stage, relation.op_index, "Scalarize takes one field");
      }
      p_.fields_[relation.first_field].origin_read = input_fields[0].origin_read;
      p_.fields_[relation.first_field].origin_ordinal =
          input_fields[0].origin_ordinal;
      p_.fields_[relation.first_field].unclosed_rings = input_fields[0].unclosed_rings;
      p_.fields_[relation.first_field].points_only = input_fields[0].points_only;
      break;
    }
    case RelKind::kResult: {
      (void)operation;
      break;
    }
    default:
      break;
  }
}

void StagePlanBuilder::classify_collected_reads() {
  std::vector<std::size_t> collected(p_.fields_.size(), kNone);
  auto const collection_of = [&](std::size_t expression) {
    auto const& value = p_.expressions_[expression];
    return value.kind == ExprKind::kField
        ? collected[p_.relations_[value.relation].first_field + value.field_ordinal] : kNone;
  };
  for (auto const& relation : p_.relations_) {
    auto const pass = [&](std::size_t input, std::size_t offset) {
      auto const& source = p_.relations_[input];
      for (std::size_t i = 0; i < source.field_count && offset + i < relation.field_count; ++i) {
        collected[relation.first_field + offset + i] = collected[source.first_field + i];
      }
    };
    switch (relation.kind) {
      case RelKind::kAggregate:
        for (std::size_t i = 0; i < relation.aggregate_count; ++i) {
          auto const aggregate = relation.first_aggregate + i;
          auto& spec = p_.aggregates_[aggregate];
          if (spec.kind != AggregateKind::kCollect) continue;
          spec.collect_bounds = spec.collect_hull = spec.collect_planar = true;
          collected[relation.first_field + relation.item_count + i] = aggregate;
        }
        break;
      case RelKind::kProject:
        for (std::size_t i = 0; i < relation.item_count; ++i) {
          collected[relation.first_field + i] = collection_of(p_.items_[relation.first_item + i]);
        }
        break;
      case RelKind::kJoin:
        pass(relation.right, p_.relations_[relation.input].field_count);
        [[fallthrough]];
      case RelKind::kFilter:
      case RelKind::kSort:
      case RelKind::kTopK:
      case RelKind::kLimit:
      case RelKind::kWindow:
      case RelKind::kScalarize:
      case RelKind::kResult:
        pass(relation.input, 0);
        break;
      default:
        break;
    }
  }
  auto const observe = [&](std::size_t aggregate, bool bounds, bool hull, bool planar) {
    if (aggregate == kNone) return;
    auto& spec = p_.aggregates_[aggregate];
    spec.collect_bounds &= bounds;
    spec.collect_hull &= hull;
    spec.collect_planar &= planar;
  };
  auto const consume = [&](auto&& self, std::size_t expression, bool bounds = false,
                           bool hull = false, bool planar = false) -> void {
    auto const aggregate = collection_of(expression);
    if (aggregate != kNone) {
      observe(aggregate, bounds, hull, planar);
      return;
    }
    auto const& value = p_.expressions_[expression];
    if (value.kind != ExprKind::kCall) return;
    auto const arguments = p_.call_arguments(value);
    auto const hull_read = [&](Expr const& hull, std::size_t argument) {
      auto const aggregate = collection_of(argument);
      if (aggregate != kNone) p_.aggregates_[aggregate].hull_reads.push_back(hull.op_index);
    };
    if (value.call == Call::kArea) {
      auto const& operand = p_.expressions_[arguments[0]];
      if (operand.kind == ExprKind::kCall && operand.call == Call::kConvexHull) {
        hull_read(operand, p_.call_arguments(operand)[0]);
        self(self, p_.call_arguments(operand)[0], false, true, true);
        return;
      }
    }
    for (auto const argument : arguments) {
      if (value.call == Call::kConvexHull) hull_read(value, argument);
      self(self, argument, value.call == Call::kEnvelope, value.call == Call::kConvexHull, false);
    }
  };
  for (auto const& relation : p_.relations_) {
    for (std::size_t i = 0; i < relation.item_count; ++i) {
      auto const expression = relation.kind == RelKind::kSort || relation.kind == RelKind::kTopK
          ? p_.sort_keys_[relation.first_item + i].expression : p_.items_[relation.first_item + i];
      if (relation.kind != RelKind::kProject || collection_of(expression) == kNone) {
        consume(consume, expression);
      }
    }
    if (relation.condition != kNone) consume(consume, relation.condition);
    if (relation.kind == RelKind::kWindow) {
      for (auto const expression : p_.window_reads(relation)) consume(consume, expression);
    }
  }
  for (auto const& spec : p_.aggregates_) {
    if (spec.expression != kNone) consume(consume, spec.expression);
  }
  auto const& result = p_.relations_.back();
  for (std::size_t i = 0; i < result.field_count; ++i) {
    observe(collected[result.first_field + i], false, false, false);
  }
  for (auto& spec : p_.aggregates_) {
    if (spec.collect_bounds) spec.collect_hull = spec.collect_planar = false;
  }
}

void StagePlanBuilder::check_requirements(std::size_t stage) {
  auto const& record = d_.stages[stage];
  for (auto op = static_cast<std::size_t>(record.operation_offset);
       op < record.operation_offset + record.operation_count; ++op) {
    auto const& operation = d_.operations[op];
    if (operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION) {
      for (auto const& value : tail(op)) {
        if (value.kind != CUGEO_GEOMETRY_CUDF_RECORD_REQUIREMENT) continue;
        if (value.tag != CUGEO_GEOMETRY_CUDF_REQUIREMENT_COMPATIBLE_CRS &&
            value.tag != CUGEO_GEOMETRY_CUDF_REQUIREMENT_INTERPRETATION &&
            value.tag != CUGEO_GEOMETRY_CUDF_REQUIREMENT_PROFILE) {
          fail(stage, op, "requirement kind has no stage implementation");
        }
      }
      visited_[op] = true;
    } else if (is_expression_operation(operation.operation_kind) &&
               !visited_[op]) {
      fail(stage, op, "an expression no relation in its stage consumes");
    }
  }
}

void StagePlanBuilder::check_output_kind(Stage const& stage) {
  auto const& output = p_.relations_[stage.output()];
  auto const kind = stage.output_kind;
  bool admitted = false;
  switch (stage.implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_UNIT:
    case CUGEO_GEOMETRY_CUDF_IMPL_READ:
      admitted = kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS;
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_FILTER:
    case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT:
    case CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN:
    case CUGEO_GEOMETRY_CUDF_IMPL_SORT:
    case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW:
    case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT:
      admitted = kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS ||
                 (kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE && output.zero_or_one) ||
                 (kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR && output.exactly_one);
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE:
      admitted = kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR ||
                 kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE;
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE:
      admitted = kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS ||
                 (kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE && output.zero_or_one) ||
                 (kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR && output.exactly_one);
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K:
      admitted = kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K ||
                 (kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE && output.zero_or_one);
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_RESULT:
      admitted = kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_RESULT;
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN:
    case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN:
    case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN:
      admitted = kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS;
      break;
      admitted = kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K ||
                 (kind == CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE && output.zero_or_one);
      break;
    default:
      break;
  }
  if (!admitted) fail(stage.index, kNone, "stage output kind");
}

// SPATIAL_JOIN: the condition split (stage_region_shape.cpp).
void StagePlanBuilder::spatial_join_region(Stage const& stage) {
  p_.region_of_stage_[stage.index] = p_.spatial_join_regions_.size();
  auto region = spatial_join_shape(p_, stage.index, stage.first_relation);
  keyed_self_pairs(region);
  auto const inner = !region.preserves_left();
  region.point_equality =
      inner && (region.predicate == Call::kIntersects || region.predicate == Call::kContains ||
                region.predicate == Call::kWithin || region.predicate == Call::kCovers ||
                region.predicate == Call::kCoveredBy);
  p_.spatial_join_regions_.push_back(std::move(region));
}

// KNN_JOIN: the query operand reads only the left (query) input and the
// target only the right input; either may be of any family. The target's
// observed families are checked at run time (stage_knn_join.cpp).
KnnJoinRegion StagePlanBuilder::knn_join_shape(Stage const& stage, std::size_t join_relation) const {
  KnnJoinRegion region;
  region.join = join_relation;
  auto const& join = p_.relations_[region.join];
  region.left_fields = p_.relations_[join.input].field_count;
  region.query = p_.items_[join.first_item];
  region.target = p_.items_[join.first_item + 1];
  auto const& nearest = tail(join.op_index)[0];
  region.k = nearest.arguments[0];
  region.all_minimum = join.all_minimum;
  if (nearest.arguments[6] != 0) region.max_distance = std::bit_cast<double>(nearest.arguments[7]);
  region.rank_absent_last =
      records(join.op_index).front().arguments[4] == CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST;
  auto reads_only = [&](std::size_t operand, bool left) {
    auto const& value = p_.expressions_[operand];
    if (value.constant || value.type.logical != CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) return false;
    std::vector<std::size_t> pending{operand};
    while (!pending.empty()) {
      auto const& leaf = p_.expressions_[pending.back()];
      pending.pop_back();
      if (leaf.kind == ExprKind::kField && (leaf.field_ordinal < region.left_fields) != left) {
        return false;
      }
      if (leaf.kind == ExprKind::kCall) {
        for (auto const argument : p_.call_arguments(leaf)) pending.push_back(argument);
      }
    }
    return true;
  };
  if (!reads_only(region.query, true) || !reads_only(region.target, false)) {
    fail(stage.index, join.op_index,
         "KNN_JOIN: the query operand must be a per-row geometry of the left input and the "
         "target operand one of the right input");
  }
  return region;
}

void StagePlanBuilder::knn_join_region(Stage const& stage) {
  auto region = knn_join_shape(stage, stage.first_relation);
  p_.region_of_stage_[stage.index] = p_.knn_join_regions_.size();
  p_.knn_join_regions_.push_back(region);
}

bool StagePlanBuilder::same_operand(std::size_t a, std::size_t b) const {
  auto const& x = p_.expressions_[a];
  auto const& y = p_.expressions_[b];
  if (x.kind != y.kind || x.relation != y.relation) return false;
  switch (x.kind) {
    case ExprKind::kField: return x.field_ordinal == y.field_ordinal;
    case ExprKind::kCall: {
      if (x.call != y.call || x.wkb_explicit_srid != y.wkb_explicit_srid ||
          x.wkb_srid != y.wkb_srid) {
        return false;
      }
      auto const left = p_.call_arguments(x);
      auto const right = p_.call_arguments(y);
      if (left.size() != right.size()) return false;
      for (std::size_t i = 0; i < left.size(); ++i) {
        if (!same_operand(left[i], right[i])) return false;
      }
      return true;
    }
    default: return x.op_index == y.op_index;
  }
}

bool StagePlanBuilder::field_input(std::size_t& relation, std::size_t& ordinal) const {
  auto const& current = p_.relations_[relation];
  if (is_row_preserving(current.kind) ||
      (current.kind == RelKind::kWindow && ordinal < p_.relations_[current.input].field_count)) {
    relation = current.input;
    return true;
  }
  if (current.kind == RelKind::kJoin) {
    auto const left = p_.relations_[current.input].field_count;
    relation = ordinal < left ? current.input : current.right;
    if (ordinal >= left) ordinal -= left;
    return relation != kNone;
  }
  return false;
}

bool StagePlanBuilder::reads_value(std::size_t a, std::size_t b) const {
  auto const& x = p_.expressions_[a];
  auto const& y = p_.expressions_[b];
  if (x.op_index == y.op_index) return true;
  if (x.kind == ExprKind::kField) {
    auto relation = x.relation;
    auto ordinal = x.field_ordinal;
    for (;;) {
      if (y.kind == ExprKind::kField && relation == y.relation) return ordinal == y.field_ordinal;
      auto const& current = p_.relations_[relation];
      // A PROJECT item or an AGGREGATE key: the expression over its input.
      if ((current.kind == RelKind::kProject || current.kind == RelKind::kAggregate) &&
          ordinal < current.item_count) {
        return reads_value(p_.items_[current.first_item + ordinal], b);
      }
      if (!field_input(relation, ordinal)) return false;
    }
  }
  if (x.kind != y.kind) return false;
  if (x.kind == ExprKind::kCall) {
    if (x.call != y.call || x.wkb_explicit_srid != y.wkb_explicit_srid ||
        x.wkb_srid != y.wkb_srid) {
      return false;
    }
    auto const left = p_.call_arguments(x);
    auto const right = p_.call_arguments(y);
    if (left.size() != right.size()) return false;
    for (std::size_t i = 0; i < left.size(); ++i) {
      if (!reads_value(left[i], right[i])) return false;
    }
    return true;
  }
  auto const& l = d_.operations[x.op_index];
  auto const& r = d_.operations[y.op_index];
  auto const same_bytes = [](cugeo_geometry_cudf_bytes u, cugeo_geometry_cudf_bytes v) {
    return u.size == v.size && (u.size == 0 || std::memcmp(u.data, v.data, u.size) == 0);
  };
  return x.type == y.type && l.value_valid == r.value_valid && l.value_bits == r.value_bits &&
         same_bytes(l.semantic_name, r.semantic_name) &&
         same_bytes(l.semantic_detail, r.semantic_detail);
}

std::span<std::pair<std::size_t, std::size_t> const> StagePlanBuilder::builds_of(
    std::size_t op) const {
  auto const found = expression_of_op_.find(op);
  if (found == expression_of_op_.end()) return {};
  return found->second;
}

void StagePlanBuilder::check_value_terms() const {
  auto const refuse = [](cugeo_geometry_cudf_stage_demand const& term) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                      "VALUE demand term from operation " + std::to_string(term.producer) +
                          " to operation " + std::to_string(term.consumer) +
                          ": the consumer call re-reads no operand or output of its producer");
  };
  // cugeo-geometry-plan's Operation::symmetric_geometry_operands.
  auto const symmetric = [](Call call) {
    return call == Call::kIntersects || call == Call::kDWithin || call == Call::kDistance ||
           call == Call::kTouches;
  };
  for (auto const& stage : p_.stages_) {
    for (auto const& term : p_.demands(stage.index)) {
      if (term.kind != CUGEO_GEOMETRY_CUDF_DEMAND_VALUE) continue;
      // What the producer computes from: a call's arguments, or a KNN join's
      // two operands; and what it outputs: the call itself, or an
      // AGGREGATE's or WINDOW's computed fields.
      std::span<std::size_t const> operands;
      std::size_t output = kNone;
      std::size_t computed = kNone;
      for (auto const& [over, e] : builds_of(term.producer)) {
        if (p_.expressions_[e].kind != ExprKind::kCall) continue;
        operands = p_.call_arguments(p_.expressions_[e]);
        output = e;
      }
      if (auto const r = relation_of_op_[term.producer]; output == kNone && r != kNone) {
        auto const& relation = p_.relations_[r];
        if (knn_join(relation)) {
          operands = std::span<std::size_t const>{p_.items_}.subspan(relation.first_item,
                                                                     relation.item_count);
        } else if (relation.kind == RelKind::kAggregate || relation.kind == RelKind::kWindow) {
          computed = r;
        }
      }
      // Whether `argument` reads a field the AGGREGATE or WINDOW computes.
      auto const reads_computed = [&](std::size_t argument) {
        auto const* value = &p_.expressions_[argument];
        if (computed == kNone || value->kind != ExprKind::kField) return false;
        auto relation = value->relation;
        auto ordinal = value->field_ordinal;
        while (relation != computed) {
          auto const& current = p_.relations_[relation];
          if (current.kind == RelKind::kProject && ordinal < current.item_count) {
            value = &p_.expressions_[p_.items_[current.first_item + ordinal]];
            if (value->kind != ExprKind::kField) return false;
            relation = value->relation;
            ordinal = value->field_ordinal;
          } else if (!field_input(relation, ordinal)) {
            return false;
          }
        }
        auto const& target = p_.relations_[computed];
        return target.kind == RelKind::kAggregate
                   ? ordinal >= target.item_count
                   : ordinal >= p_.relations_[target.input].field_count;
      };
      bool consumed = false;
      for (auto const& [over, e] : builds_of(term.consumer)) {
        auto const& value = p_.expressions_[e];
        if (value.kind != ExprKind::kCall) continue;
        consumed = true;
        auto const arguments = p_.call_arguments(value);
        auto rereads = !arguments.empty() && arguments.size() <= operands.size();
        for (std::size_t i = 0; rereads && i < arguments.size(); ++i) {
          rereads = reads_value(arguments[i], operands[i]);
        }
        if (!rereads && arguments.size() == 2 && operands.size() >= 2 && symmetric(value.call)) {
          rereads = reads_value(arguments[0], operands[1]) && reads_value(arguments[1], operands[0]);
        }
        auto const reads_output = std::any_of(arguments.begin(), arguments.end(), [&](auto argument) {
          return (output != kNone && reads_value(argument, output)) || reads_computed(argument);
        });
        if (!rereads && !reads_output) refuse(term);
      }
      if (!consumed) refuse(term);
    }
  }
}

void StagePlanBuilder::bind_knn_distances() {
  auto const planar_distance = [&](Expr const& value) {
    return value.kind == ExprKind::kCall && value.call == Call::kDistance &&
           p_.expressions_[p_.call_arguments(value)[0]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY;
  };
  // A later stage's call reads the pair distance only where a VALUE term
  // binds it to the join.
  for (auto const& stage : p_.stages_) {
    for (auto const& term : p_.demands(stage.index)) {
      if (term.kind != CUGEO_GEOMETRY_CUDF_DEMAND_VALUE) continue;
      auto const& producer = p_.relations_[stage.output()];
      if (producer.op_index != term.producer || !knn_join(producer)) continue;
      for (auto const& [over, e] : builds_of(term.consumer)) {
        if (planar_distance(p_.expressions_[e])) p_.expressions_[e].knn_join = stage.output();
      }
    }
  }
  // Inside a stage, the expression tree is the record: an ST_Distance over
  // the join relation itself of the join's two operands.
  for (auto& expression : p_.expressions_) {
    if (!planar_distance(expression) || expression.relation == kNone) continue;
    auto const& join = p_.relations_[expression.relation];
    if (!knn_join(join) || join.item_count != 2 ||
        d_.operations[expression.op_index].stage_id != join.stage) {
      continue;
    }
    auto const arguments = p_.call_arguments(expression);
    auto const query = p_.items_[join.first_item];
    auto const target = p_.items_[join.first_item + 1];
    if ((same_operand(arguments[0], query) && same_operand(arguments[1], target)) ||
        (same_operand(arguments[0], target) && same_operand(arguments[1], query))) {
      expression.knn_join = expression.relation;
    }
  }
}

void StagePlanBuilder::bind_dwithin_distances() {
  // A planar ST_DWithin(a, b, r) between one per-row and one constant operand
  // with a literal radius drives the point metric scan where its operands
  // are Points; ST_Distance(a, b) or ST_Distance(b, a) is that scan's
  // distance. A top-level conjunct is TRUE on every row the FILTER keeps, so
  // each kept row has the distance.
  auto const scanned = [&](Expr const& value) {
    if (value.kind != ExprKind::kCall || value.call != Call::kDWithin) return false;
    auto const arguments = p_.call_arguments(value);
    return arguments.size() == 3 &&
           p_.expressions_[arguments[0]].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY &&
           p_.expressions_[arguments[0]].constant != p_.expressions_[arguments[1]].constant &&
           p_.expressions_[arguments[2]].kind == ExprKind::kLiteral;
  };
  for (auto const& stage : p_.stages_) {
    if (stage.implementation != CUGEO_GEOMETRY_CUDF_IMPL_FILTER) continue;
    for (auto const& term : p_.demands(stage.index)) {
      if (term.kind != CUGEO_GEOMETRY_CUDF_DEMAND_VALUE) continue;
      for (auto const& [over, e] : builds_of(term.producer)) {
        auto const& producer = p_.expressions_[e];
        if (!scanned(producer)) continue;
        auto const filter = std::find_if(
            p_.relations_.begin() + static_cast<std::ptrdiff_t>(stage.first_relation),
            p_.relations_.begin() + static_cast<std::ptrdiff_t>(stage.output() + 1),
            [&](Relation const& relation) {
              if (relation.kind != RelKind::kFilter || relation.condition == kNone) return false;
              std::vector<std::size_t> conjuncts;
              and_chain(p_, relation.condition, conjuncts);
              return std::find(conjuncts.begin(), conjuncts.end(), e) != conjuncts.end();
            });
        if (filter == p_.relations_.begin() + static_cast<std::ptrdiff_t>(stage.output() + 1) ||
            (filter->distance_conjunct != kNone && filter->distance_conjunct != e)) {
          continue;
        }
        auto const operands = p_.call_arguments(producer);
        for (auto const& [at, c] : builds_of(term.consumer)) {
          auto& consumer = p_.expressions_[c];
          if (consumer.kind != ExprKind::kCall || consumer.call != Call::kDistance) continue;
          auto const arguments = p_.call_arguments(consumer);
          if (arguments.size() != 2 ||
              !((reads_value(arguments[0], operands[0]) && reads_value(arguments[1], operands[1])) ||
                (reads_value(arguments[0], operands[1]) && reads_value(arguments[1], operands[0])))) {
            continue;
          }
          filter->distance_conjunct = e;
          consumer.dwithin_filter = static_cast<std::size_t>(filter - p_.relations_.begin());
        }
      }
    }
  }
}

void StagePlanBuilder::check_regions(Stage const& stage) {
  switch (stage.implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN:
      spatial_join_region(stage);
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN:
      p_.region_of_stage_[stage.index] = p_.equi_join_regions_.size();
      p_.equi_join_regions_.push_back(equi_join_shape(p_, stage.first_relation));
      break;
    case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN:
      knn_join_region(stage);
      break;
    default:
      break;
  }
}

}
