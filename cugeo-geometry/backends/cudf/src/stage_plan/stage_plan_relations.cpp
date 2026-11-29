// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the builder passes that turn descriptor operations into relations:
// diagnostics, record/reference access, operation indexing, the expression
// graph bound checks, relation creation and wiring, stage input checks,
// relation parameters and fields, and the LIMIT row-error scopes. It does not
// own expression building
// (stage_plan_expressions.cpp) or the relation and region checks
// (stage_plan_regions.cpp).

#include "stage_plan/stage_plan_builder.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

void StagePlanBuilder::fail(std::size_t stage, std::size_t op,
                            std::string_view reason) const {
  std::string message = "stage program not executable";
  if (stage != kNone && stage < d_.stage_count) {
    message += ": stage " + std::to_string(stage) + " " +
               implementation_name(d_.stages[stage].implementation);
  }
  if (op != kNone) message += " op " + std::to_string(op);
  message += ": ";
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
}

std::span<cugeo_geometry_cudf_semantic_record const> StagePlanBuilder::records(
    std::size_t op) const {
  auto const& operation = d_.operations[op];
  if (operation.semantic_offset > d_.semantic_count ||
      operation.semantic_count > d_.semantic_count - operation.semantic_offset ||
      operation.semantic_count == 0) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage operation record extent");
  }
  return {d_.semantics + operation.semantic_offset,
          static_cast<std::size_t>(operation.semantic_count)};
}

std::span<cugeo_geometry_cudf_program_reference const> StagePlanBuilder::references(
    std::size_t op) const {
  auto const& operation = d_.operations[op];
  if (operation.reference_offset > d_.reference_count ||
      operation.reference_count > d_.reference_count - operation.reference_offset) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage operation reference extent");
  }
  if (operation.reference_count == 0) return {};
  return {d_.references + operation.reference_offset,
          static_cast<std::size_t>(operation.reference_count)};
}

std::pair<std::size_t, std::size_t> StagePlanBuilder::value_counts(
    std::size_t op) const {
  auto const capability = records(op).front();
  auto const inputs = static_cast<std::size_t>(capability.arguments[7] >> 32u);
  auto const outputs =
      static_cast<std::size_t>(static_cast<std::uint32_t>(capability.arguments[7]));
  if (1 + inputs + outputs > records(op).size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage operation value records");
  }
  return {inputs, outputs};
}

ValueType StagePlanBuilder::input_type(std::size_t op,
                                       std::size_t ordinal) const {
  auto const [inputs, outputs] = value_counts(op);
  (void)outputs;
  if (ordinal >= inputs) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage operation input ordinal");
  }
  return record_type(records(op)[1 + ordinal]);
}

ValueType StagePlanBuilder::output_type(std::size_t op,
                                        std::size_t ordinal) const {
  auto const [inputs, outputs] = value_counts(op);
  if (ordinal >= outputs) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage operation output ordinal");
  }
  return record_type(records(op)[1 + inputs + ordinal]);
}

std::span<cugeo_geometry_cudf_semantic_record const> StagePlanBuilder::tail(
    std::size_t op) const {
  auto const [inputs, outputs] = value_counts(op);
  return records(op).subspan(1 + inputs + outputs);
}

void StagePlanBuilder::index_operations() {
  relation_of_op_.assign(static_cast<std::size_t>(d_.operation_count), kNone);
  visited_.assign(static_cast<std::size_t>(d_.operation_count), false);
  for (std::size_t op = 0; op < d_.operation_count; ++op) {
    auto const& operation = d_.operations[op];
    if (is_expression_operation(operation.operation_kind)) {
      if (!occurrence_producer_.emplace(operation.subject_id, op).second) {
        fail(operation.stage_id, op, "duplicate occurrence subject");
      }
    } else if (auto const kind = relation_kind(operation.operation_kind);
               kind.has_value() && *kind != RelKind::kResult) {
      if (!relation_producer_.emplace(operation.subject_id, op).second) {
        fail(operation.stage_id, op, "duplicate relation subject");
      }
    }
  }
}

// Iterative (explicit stack) DFS over the ScalarCall -> occurrence edges of
// every expression operation: a cycle is NotExecutable, and so is nesting
// deeper than kMaxExpressionDepth or an expanded tree larger than
// kMaxExpandedExpressionNodes. Runs before any recursive build, so a hostile
// descriptor (up to the record limits) can neither overflow the stack nor
// make the evaluator's tree walk exponential.
void StagePlanBuilder::check_expression_graph() {
  auto const count = static_cast<std::size_t>(d_.operation_count);
  enum : std::uint8_t { kUnvisited, kOnStack, kDone };
  std::vector<std::uint8_t> state(count, kUnvisited);
  std::vector<std::size_t> height(count, 0);
  expanded_.assign(count, 1);
  auto operands = [&](std::size_t op) -> std::span<cugeo_geometry_cudf_program_reference const> {
    if (d_.operations[op].operation_kind != CUGEO_GEOMETRY_CUDF_OP_SCALAR_CALL) return {};
    return references(op);
  };
  auto producer = [&](cugeo_geometry_cudf_program_reference const& reference) -> std::size_t {
    if (reference.kind != CUGEO_GEOMETRY_CUDF_REF_OCCURRENCE) return kNone;
    auto const found = occurrence_producer_.find(reference.id);
    return found == occurrence_producer_.end() ? kNone : found->second;
  };
  struct Visit final {
    std::size_t op;
    std::size_t next;
  };
  std::vector<Visit> stack;
  for (std::size_t root = 0; root < count; ++root) {
    if (state[root] != kUnvisited ||
        !is_expression_operation(d_.operations[root].operation_kind)) {
      continue;
    }
    state[root] = kOnStack;
    stack.push_back({root, 0});
    while (!stack.empty()) {
      auto const op = stack.back().op;
      auto const refs = operands(op);
      if (stack.back().next < refs.size()) {
        auto const child = producer(refs[stack.back().next++]);
        if (child == kNone) continue;  // rejected by the build that follows
        if (state[child] == kOnStack) {
          fail(d_.operations[op].stage_id, op, "expression cycle");
        }
        if (state[child] == kUnvisited) {
          state[child] = kOnStack;
          stack.push_back({child, 0});
        }
        continue;
      }
      std::size_t deepest = 0;
      std::uint64_t expanded = 1;
      for (auto const& reference : refs) {
        auto const child = producer(reference);
        if (child == kNone) continue;
        deepest = std::max(deepest, height[child]);
        // Saturating: each term is at most the bound + 1, so the sum cannot
        // wrap before it is clamped.
        expanded = std::min(expanded + expanded_[child], kMaxExpandedExpressionNodes + 1);
      }
      height[op] = deepest + 1;
      expanded_[op] = expanded;
      if (expanded > kMaxExpandedExpressionNodes) {
        fail(d_.operations[op].stage_id, op,
             "expanded expression tree is larger than " +
                 std::to_string(kMaxExpandedExpressionNodes) + " nodes");
      }
      if (height[op] > kMaxExpressionDepth) {
        fail(d_.operations[op].stage_id, op,
             "expression nesting is deeper than " + std::to_string(kMaxExpressionDepth));
      }
      state[op] = kDone;
      stack.pop_back();
    }
  }
}

void StagePlanBuilder::create_relations() {
  p_.stages_.reserve(static_cast<std::size_t>(d_.stage_count));
  for (std::size_t s = 0; s < d_.stage_count; ++s) {
    auto const& record = d_.stages[s];
    if (record.stage_id != s || record.output_boundary_id != s ||
        record.operation_offset > d_.operation_count ||
        record.operation_count > d_.operation_count - record.operation_offset ||
        record.operation_count == 0 || s >= d_.boundary_count) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage partition extent");
    }
    Stage stage;
    stage.index = s;
    stage.implementation = record.implementation;
    stage.output_kind = record.output_kind;
    stage.materialized = (record.flags & CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED) != 0;
    stage.first_relation = p_.relations_.size();
    if (!has_stage_executor(record.implementation)) {
      fail(s, kNone, "the implementation has no stage executor yet");
    }
    for (auto op = static_cast<std::size_t>(record.operation_offset);
         op < record.operation_offset + record.operation_count; ++op) {
      auto const& operation = d_.operations[op];
      if (operation.stage_id != s) {
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage operation owner");
      }
      auto const kind = relation_kind(operation.operation_kind);
      if ((operation.operation_kind == CUGEO_GEOMETRY_CUDF_OP_KNN_JOIN) !=
          (record.implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN && kind == RelKind::kJoin)) {
        fail(s, op, "a KNN join runs only as a KNN_JOIN stage, which owns exactly one");
      }
      if (kind.has_value()) {
        Relation relation;
        relation.kind = *kind;
        relation.op_index = op;
        relation.stage = s;
        relation.relation_id = operation.subject_id;
        relation_of_op_[op] = p_.relations_.size();
        if (*kind == RelKind::kRead) {
          relation.read_index = p_.reads_.size();
          p_.reads_.push_back(p_.relations_.size());
        }
        p_.relations_.push_back(relation);
      } else if (!is_expression_operation(operation.operation_kind) &&
                 operation.operation_kind != CUGEO_GEOMETRY_CUDF_OP_REQUIREMENT_VALIDATION) {
        fail(s, op, "operation kind has no stage implementation");
      }
    }
    stage.relation_count = p_.relations_.size() - stage.first_relation;
    if (stage.relation_count == 0) fail(s, kNone, "stage owns no relational operation");

    // The closed switch over implementations: the exact relational region.
    std::vector<RelKind> expected;
    switch (record.implementation) {
      case CUGEO_GEOMETRY_CUDF_IMPL_UNIT: expected = {RelKind::kUnit}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_READ: expected = {RelKind::kRead}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_FILTER: expected = {RelKind::kFilter}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT: expected = {RelKind::kProject}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN: expected = {RelKind::kJoin}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN:
      case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN:
      case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN: expected = {RelKind::kJoin}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE: expected = {RelKind::kScalarize}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE: expected = {RelKind::kAggregate}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_SORT: expected = {RelKind::kSort}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW: expected = {RelKind::kWindow}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K: expected = {RelKind::kTopK}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT: expected = {RelKind::kLimit}; break;
      case CUGEO_GEOMETRY_CUDF_IMPL_RESULT: expected = {RelKind::kResult}; break;
      default:
        fail(s, kNone, "unknown stage implementation");
    }
    if (expected.size() != stage.relation_count ||
        !std::equal(expected.begin(), expected.end(),
                    p_.relations_.begin() +
                        static_cast<std::ptrdiff_t>(stage.first_relation),
                    [](RelKind want, Relation const& have) {
                      return want == have.kind;
                    })) {
      fail(s, kNone, "operations do not form the implementation's region");
    }
    if ((record.implementation == CUGEO_GEOMETRY_CUDF_IMPL_RESULT) !=
        (s + 1 == d_.stage_count)) {
      fail(s, kNone, "RESULT must be exactly the last stage");
    }
    p_.stages_.push_back(std::move(stage));
  }
}

void StagePlanBuilder::wire_relation(std::size_t index) {
  auto& relation = p_.relations_[index];
  auto const& operation = d_.operations[relation.op_index];
  auto const& stage = p_.stages_[relation.stage];
  auto resolve = [&](std::uint64_t relation_id) -> std::size_t {
    auto found = relation_producer_.find(relation_id);
    if (found == relation_producer_.end()) {
      fail(relation.stage, relation.op_index, "input relation has no producer");
    }
    auto const producer = relation_of_op_[found->second];
    auto const& producer_relation = p_.relations_[producer];
    if (producer_relation.stage == relation.stage) {
      // Inside a region, each operation consumes the one before it.
      if (producer >= index || producer + 1 != index) {
        fail(relation.stage, relation.op_index,
             "a region operation must consume the operation before it");
      }
    } else {
      auto const& producer_stage = p_.stages_[producer_relation.stage];
      if (producer_relation.stage > relation.stage ||
          producer != producer_stage.output()) {
        fail(relation.stage, relation.op_index,
             "a stage may consume only earlier stages' outputs");
      }
      if (index != stage.first_relation) {
        fail(relation.stage, relation.op_index,
             "only a region's first operation consumes stage inputs");
      }
    }
    return producer;
  };
  switch (relation.kind) {
    case RelKind::kUnit:
    case RelKind::kRead:
      break;
    case RelKind::kJoin:
      relation.input = resolve(operation.input0);
      relation.right = resolve(operation.input1);
      if (relation.input == relation.right) {
        fail(relation.stage, relation.op_index, "self join");
      }
      break;
    case RelKind::kResult:
      if (operation.input0 != CUGEO_GEOMETRY_CUDF_REF_RELATION) {
        fail(relation.stage, relation.op_index,
             "only relation results are executable in S2");
      }
      relation.input = resolve(operation.subject_id);
      break;
    default:
      relation.input = resolve(operation.input0);
      break;
  }
  if (index != stage.first_relation && relation.kind != RelKind::kUnit &&
      relation.kind != RelKind::kRead &&
      p_.relations_[relation.input].stage != relation.stage) {
    fail(relation.stage, relation.op_index, "region input");
  }
  if (relation.kind == RelKind::kJoin && index != stage.first_relation &&
      p_.relations_[relation.input].stage == relation.stage &&
      p_.relations_[relation.right].stage == relation.stage) {
    fail(relation.stage, relation.op_index, "region input");
  }
}

void StagePlanBuilder::check_stage_inputs(Stage const& stage) {
  auto const& record = d_.stages[stage.index];
  if (record.input_offset > d_.stage_input_count ||
      record.input_count > d_.stage_input_count - record.input_offset) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage input extent");
  }
  std::vector<std::size_t> declared;
  for (std::uint64_t i = 0; i < record.input_count; ++i) {
    declared.push_back(d_.stage_inputs[record.input_offset + i]);
  }
  std::vector<std::size_t> consumed;
  for (auto r = stage.first_relation; r <= stage.output(); ++r) {
    for (auto const input : {p_.relations_[r].input, p_.relations_[r].right}) {
      if (input != kNone && p_.relations_[input].stage != stage.index) {
        consumed.push_back(p_.relations_[input].stage);
      }
    }
  }
  std::sort(declared.begin(), declared.end());
  std::sort(consumed.begin(), consumed.end());
  consumed.erase(std::unique(consumed.begin(), consumed.end()), consumed.end());
  if (declared != consumed) {
    fail(stage.index, kNone, "stage inputs are not exactly the consumed stages");
  }
  p_.stages_[stage.index].inputs = std::move(declared);
}

void StagePlanBuilder::relation_parameters(std::size_t index) {
  auto& relation = p_.relations_[index];
  auto const& operation = d_.operations[relation.op_index];
  auto const input_zero_or_one =
      relation.input != kNone && p_.relations_[relation.input].zero_or_one;
  auto const input_exactly_one =
      relation.input != kNone && p_.relations_[relation.input].exactly_one;
  switch (relation.kind) {
    case RelKind::kUnit:
      relation.zero_or_one = true;
      relation.exactly_one = true;
      break;
    case RelKind::kRead:
      break;
    case RelKind::kFilter:
      relation.zero_or_one = input_zero_or_one;
      break;
    case RelKind::kProject:
    case RelKind::kSort:
    case RelKind::kWindow:
    case RelKind::kResult:
      relation.zero_or_one = input_zero_or_one;
      relation.exactly_one = input_exactly_one;
      break;
    case RelKind::kTopK:
    case RelKind::kLimit: {
      relation.limit = relation.kind == RelKind::kTopK ? operation.input2
                                                       : operation.input1;
      // SQL LIMIT is a bigint: a count of 2^63 or more is not a SQL value.
      if (relation.limit > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        fail(relation.stage, relation.op_index, "LIMIT/TopK count of 2^63 or more");
      }
      relation.zero_or_one = input_zero_or_one || relation.limit <= 1;
      relation.exactly_one = input_exactly_one && relation.limit >= 1;
      break;
    }
    case RelKind::kScalarize:
      relation.zero_or_one = true;
      relation.exactly_one = true;
      break;
    case RelKind::kAggregate:
      relation.exactly_one = operation.input1 == 0;
      relation.zero_or_one = relation.exactly_one || input_zero_or_one;
      break;
    case RelKind::kJoin: {
      auto const& left = p_.relations_[relation.input];
      auto const& right = p_.relations_[relation.right];
      if (knn_join(relation)) {
        // The record's k, distance mode and join kind (KnnJoinRegion).
        auto const records_tail = tail(relation.op_index);
        if (records_tail.size() != 1 || records_tail[0].kind != CUGEO_GEOMETRY_CUDF_RECORD_KNN_JOIN ||
            records_tail[0].tag != CUGEO_GEOMETRY_CUDF_KNN_DISTANCE_PLANAR ||
            records_tail[0].arguments[1] != CUGEO_GEOMETRY_CUDF_JOIN_INNER) {
          fail(relation.stage, relation.op_index,
               "KNN_JOIN: planar INNER nearest selection is required");
        }
        relation.all_minimum = records_tail[0].arguments[5] == CUGEO_GEOMETRY_CUDF_KNN_ALL_MINIMUM;
        relation.zero_or_one = left.zero_or_one && right.zero_or_one;
        break;
      }
      if (pair_join(relation)) {
        // Pairs: neither side is broadcast; the condition is the region's.
        auto const records_tail = tail(relation.op_index);
        if (records_tail.size() != 1 ||
            records_tail[0].kind != CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN) {
          fail(relation.stage, relation.op_index,
               std::string{implementation_name(p_.stages_[relation.stage].implementation)} +
                   ": a pair join needs exactly one relational join record");
        }
        auto const tag = records_tail[0].tag;
        auto const implementation = p_.stages_[relation.stage].implementation;
        relation.left_join = tag == CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
        relation.semi_join = tag == CUGEO_GEOMETRY_CUDF_JOIN_SEMI;
        relation.anti_join = tag == CUGEO_GEOMETRY_CUDF_JOIN_ANTI;
        auto const filtering = relation.semi_join || relation.anti_join;
        if (tag != CUGEO_GEOMETRY_CUDF_JOIN_INNER && !relation.left_join && !filtering) {
          fail(relation.stage, relation.op_index,
               implementation == CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN
                   ? "EQUI_JOIN: only INNER, LEFT, SEMI and ANTI equi-joins are executable"
                   : "SPATIAL_JOIN: only INNER, LEFT, SEMI and ANTI spatial joins are executable");
        }
        if (filtering && implementation != CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN &&
            implementation != CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN) {
          fail(relation.stage, relation.op_index,
               std::string{implementation_name(implementation)} +
                   ": SEMI and ANTI joins run only as EQUI_JOIN or SPATIAL_JOIN stages");
        }
        relation.right_constant = false;
        relation.zero_or_one = left.zero_or_one && right.zero_or_one;
        relation.exactly_one = false;
        break;
      }
      if (!left.zero_or_one && !right.zero_or_one) {
        fail(relation.stage, relation.op_index,
             "a constant join needs a zero-or-one side");
      }
      relation.right_constant = right.zero_or_one;
      relation.zero_or_one = left.zero_or_one && right.zero_or_one;
      relation.exactly_one = left.exactly_one && right.exactly_one;
      auto const records_tail = tail(relation.op_index);
      if (records_tail.size() != 1 ||
          records_tail[0].kind != CUGEO_GEOMETRY_CUDF_RECORD_RELATIONAL_JOIN ||
          records_tail[0].tag != CUGEO_GEOMETRY_CUDF_JOIN_INNER) {
        fail(relation.stage, relation.op_index, "only INNER constant joins");
      }
      break;
    }
  }
}

// Demand boundaries for admitted source rejections, join errors and fused
// output items. A required join error cannot be erased by a row count.
// Non-key Project items retain errors in their columns; key consumption
// remains required before winner selection.
void StagePlanBuilder::row_error_scopes() {
  auto& relations = p_.relations_;
  std::vector<std::uint32_t> readers(relations.size(), 0);
  std::vector<std::size_t> reader(relations.size(), kNone);
  for (std::size_t r = 0; r < relations.size(); ++r) {
    for (auto const input : {relations[r].input, relations[r].right}) {
      if (input == kNone) continue;
      ++readers[input];
      reader[input] = r;
    }
  }
  auto const counted_limit = [&](Relation const& relation) {
    return relation.kind == RelKind::kLimit && relation.limit != 0 &&
           p_.stages_[relation.stage].implementation == CUGEO_GEOMETRY_CUDF_IMPL_LIMIT;
  };
  for (std::size_t limit = 0; limit < relations.size(); ++limit) {
    if (!counted_limit(relations[limit])) continue;
    auto const& top = relations[limit];
    std::vector<std::size_t> pending{top.input};
    while (!pending.empty()) {
      auto const index = pending.back();
      pending.pop_back();
      if (index == kNone || readers[index] != 1) continue;
      auto& relation = relations[index];
      switch (relation.kind) {
        case RelKind::kFilter:
        case RelKind::kProject:
          relation.row_error_limit = limit;
          pending.push_back(relation.input);
          break;
        case RelKind::kRead:
          relation.row_error_limit = limit;
          break;
        case RelKind::kLimit:
          if (p_.stages_[relation.stage].implementation == CUGEO_GEOMETRY_CUDF_IMPL_LIMIT) {
            relation.row_error_limit = limit;
          }
          break;
        case RelKind::kJoin:
          if (p_.stages_[relation.stage].implementation == CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN) {
            relation.row_error_limit = limit;
            pending.push_back(relation.right_constant ? relation.input : relation.right);
          } else if (pair_join(relation)) {
            relation.row_error_limit = limit;
            pending.push_back(relation.input);
            if (!knn_join(relation) && !relation.left_join && !relation.anti_join) {
              pending.push_back(relation.right);
            }
          }
          break;
        default:
          break;
      }
    }
  }
  for (std::size_t limit = 0; limit < relations.size(); ++limit) {
    if (!counted_limit(relations[limit])) continue;
    auto decider = kNone;
    for (auto at = limit; readers[at] == 1;) {
      auto const above = reader[at];
      auto const& relation = relations[above];
      if (counted_limit(relation)) {
        decider = above;
      } else if (relation.kind != RelKind::kProject ||
                 p_.stages_[relation.stage].implementation != CUGEO_GEOMETRY_CUDF_IMPL_PROJECT) {
        break;
      }
      at = above;
    }
    relations[limit].row_error_decider = decider;
  }
  p_.deferred_items_.assign(p_.items_.size(), false);
  for (std::size_t winners = 0; winners < relations.size(); ++winners) {
    auto const& top = relations[winners];
    if (top.limit == 0) continue;
    auto const implementation = p_.stages_[top.stage].implementation;
    auto sorted = kNone;
    if (top.kind == RelKind::kTopK &&
        implementation == CUGEO_GEOMETRY_CUDF_IMPL_TOP_K) {
      sorted = winners;
    } else if (top.kind == RelKind::kLimit && implementation == CUGEO_GEOMETRY_CUDF_IMPL_LIMIT &&
               top.input != kNone && readers[top.input] == 1 &&
               relations[top.input].kind == RelKind::kSort &&
               p_.stages_[relations[top.input].stage].implementation == CUGEO_GEOMETRY_CUDF_IMPL_SORT) {
      sorted = top.input;
    }
    if (sorted == kNone) continue;
    auto const project_index = relations[sorted].input;
    if (project_index == kNone || readers[project_index] != 1) continue;
    auto& project = relations[project_index];
    auto const project_implementation = p_.stages_[project.stage].implementation;
    if (project.kind != RelKind::kProject ||
        project_implementation != CUGEO_GEOMETRY_CUDF_IMPL_PROJECT) {
      continue;
    }
    std::vector<bool> keys(project.item_count, false);
    std::vector<std::size_t> pending;
    auto const& sort = relations[sorted];
    for (std::size_t k = 0; k < sort.item_count; ++k) {
      pending.push_back(p_.sort_keys_[sort.first_item + k].expression);
    }
    while (!pending.empty()) {
      auto const& value = p_.expressions_[pending.back()];
      pending.pop_back();
      if (value.kind == ExprKind::kField && value.relation == project_index &&
          value.field_ordinal < keys.size()) {
        keys[value.field_ordinal] = true;
      }
      for (auto const argument : p_.call_arguments(value)) pending.push_back(argument);
    }
    project.row_error_winners = winners;
    for (std::size_t i = 0; i < project.item_count; ++i) {
      p_.deferred_items_[project.first_item + i] = !keys[i];
    }
  }
}

// A Read keeps rejected rows for a Project's deferred items when those
// items alone consume every decoded Binary or typed Geometry field of the
// Read. A key, Filter, join, Aggregate or another Read's decode prevents
// that deferral; the Read then raises outside a row-error scope.
void StagePlanBuilder::deferred_rejections() {
  auto& relations = p_.relations_;
  // Per expression: the Project whose deferred items alone evaluate it, or
  // kNone.
  std::vector<std::size_t> deferred_by(p_.expressions_.size(), kNone);
  std::vector<bool> other(p_.expressions_.size(), false);
  for (std::size_t r = 0; r < relations.size(); ++r) {
    auto const& project = relations[r];
    if (project.kind != RelKind::kProject || project.row_error_winners == kNone) continue;
    auto const implementation = p_.stages_[project.stage].implementation;
    if (implementation != CUGEO_GEOMETRY_CUDF_IMPL_PROJECT) {
      continue;
    }
    std::vector<std::pair<std::size_t, bool>> roots;
    for (std::size_t i = 0; i < project.item_count; ++i) {
      roots.emplace_back(p_.items_[project.first_item + i],
                         p_.deferred_items_[project.first_item + i]);
    }
    for (auto const& [root, deferred] : roots) {
      std::vector<std::size_t> pending{root};
      while (!pending.empty()) {
        auto const expression = pending.back();
        pending.pop_back();
        if (deferred) {
          deferred_by[expression] = r;
        } else {
          other[expression] = true;
        }
        for (auto const argument : p_.call_arguments(p_.expressions_[expression])) {
          pending.push_back(argument);
        }
      }
    }
  }
  // Per Read: the Project deferring every decode of its fields, kNone when
  // none decodes one, or kRaises.
  constexpr auto kRaises = kNone - 1;
  std::vector<std::size_t> winners_of(relations.size(), kNone);
  std::vector<std::pair<std::size_t, std::size_t>> decoded;
  for (std::size_t e = 0; e < p_.expressions_.size(); ++e) {
    auto const& value = p_.expressions_[e];
    auto const typed = value.kind == ExprKind::kField &&
                       spatial_logical_type(value.type.logical);
    if (!typed && (value.kind != ExprKind::kCall || value.call != Call::kGeomFromWkb)) continue;
    auto const& argument = typed ? value : p_.expressions_[p_.call_arguments(value)[0]];
    auto const& field = p_.scope_fields_of(argument.relation)[argument.field_ordinal];
    if (field.origin_read == kNone) continue;
    decoded.emplace_back(field.origin_read, field.origin_ordinal);
    auto& read = winners_of[field.origin_read];
    auto const project = other[e] ? kNone : deferred_by[e];
    read = project == kNone || (read != kNone && read != project) ? kRaises : project;
  }
  for (std::size_t r = 0; r < relations.size(); ++r) {
    auto& read = relations[r];
    if (read.kind != RelKind::kRead || winners_of[r] == kNone || winners_of[r] == kRaises) {
      continue;
    }
    auto const fields = p_.fields_of(r);
    auto deferred = true;
    for (std::size_t ordinal = 0; ordinal < fields.size() && deferred; ++ordinal) {
      // A decoded field none of whose decodes reads it binds another Read's
      // decode (null_tested_decodes).
      deferred = (!(spatial_logical_type(fields[ordinal].type.logical) ||
                    p_.read_field_decoded(r, ordinal)) ||
                  std::find(decoded.begin(), decoded.end(), std::pair{r, ordinal}) !=
                      decoded.end());
    }
    if (deferred) read.row_error_winners = relations[winners_of[r]].row_error_winners;
  }
}

void StagePlanBuilder::relation_fields(std::size_t index) {
  auto& relation = p_.relations_[index];
  auto const& stage = p_.stages_[relation.stage];
  auto const& boundary = d_.boundaries[relation.stage];
  auto const is_last = index == stage.output();
  auto const output_relation_id = p_.relations_[stage.output()].kind ==
                                          RelKind::kResult
                                      ? d_.operations[p_.relations_[stage.output()]
                                                          .op_index]
                                            .subject_id
                                      : p_.relations_[stage.output()].relation_id;
  if (boundary.boundary_id != relation.stage ||
      boundary.domain_kind != CUGEO_GEOMETRY_CUDF_BOUNDARY_RELATION_ROWS ||
      boundary.domain0 != output_relation_id || boundary.domain1 != 0 ||
      boundary.domain2 != 0 || boundary.field_offset > d_.field_count ||
      boundary.field_count > d_.field_count - boundary.field_offset) {
    fail(relation.stage, relation.op_index,
         "stage boundary is not the output relation's rows");
  }
  auto const boundary_fields =
      std::span{d_.fields + boundary.field_offset,
                static_cast<std::size_t>(boundary.field_count)};
  auto minted = [&]() {
    // A minting operation that is not its region's last operation is
    // followed only by field-preserving operations, so its output list is
    // still the stage boundary's list.
    for (auto r = index + 1; r <= stage.output(); ++r) {
      if (!is_row_preserving(p_.relations_[r].kind)) {
        fail(relation.stage, relation.op_index,
             "a minting operation must be followed only by field-preserving "
             "operations in its region");
      }
    }
    relation.first_field = p_.fields_.size();
    relation.field_count = boundary_fields.size();
    for (std::size_t i = 0; i < boundary_fields.size(); ++i) {
      auto const& field = boundary_fields[i];
      // A geometry minted in a stage that ends in the Result is held in the
      // engine's layout; the Result publishes it in its field's encoding.
      auto layout = field.layout;
      if (layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB || layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW ||
          layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB) {
        if (p_.relations_[stage.output()].kind != RelKind::kResult) {
          fail(relation.stage, relation.op_index,
               "an ISO WKB or GeoArrow geometry field outside the result");
        }
        layout = CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR;
      }
      // Only a SCALARIZE mints a broadcast constant; any other minted
      // field holds a value per row, one row of a zero-or-one relation too.
      Field value{field.field_id, field_type(field), layout,
                  text(field.name), relation.kind == RelKind::kScalarize};
      if (relation.kind == RelKind::kRead) {
        value.origin_read = index;
        value.origin_ordinal = i;
        value.read_decode = tail(relation.op_index)[i + 1].arguments[7];
        value.decode_family = tail(relation.op_index)[i + 1].geometry_family_mask;
      }
      p_.fields_.push_back(value);
    }
  };
  auto copy = [&](std::size_t source, bool constant) {
    auto const fields = p_.fields_of(source);
    std::vector<Field> copied(fields.begin(), fields.end());
    for (auto& field : copied) field.constant = field.constant || constant;
    p_.fields_.insert(p_.fields_.end(), copied.begin(), copied.end());
  };
  // A stage-internal Aggregate or Project (names_outputs()) has no boundary
  // listing its outputs, so its references carry the output field ids: an
  // Aggregate's key reference k's auxiliary is key k's output id and each
  // CUGEO_GEOMETRY_CUDF_REF_AGGREGATE reference id is its aggregate's output id; a
  // Project's item reference i's auxiliary is output i's id. Types come from
  // the op's value output records.
  auto named_outputs = [&]() {
    auto const refs = references(relation.op_index);
    auto const& operation = d_.operations[relation.op_index];
    auto const project = relation.kind == RelKind::kProject;
    auto const keys = project ? refs.size() : static_cast<std::size_t>(operation.input1);
    auto const [inputs, outputs] = value_counts(relation.op_index);
    (void)inputs;
    std::vector<std::uint64_t> ids;
    for (std::size_t i = 0; i < refs.size(); ++i) {
      if (i < keys) {
        ids.push_back(refs[i].auxiliary);
      } else if (refs[i].kind == CUGEO_GEOMETRY_CUDF_REF_AGGREGATE) {
        ids.push_back(refs[i].id);
      }
    }
    if (keys > refs.size() || ids.size() != outputs) {
      fail(relation.stage, relation.op_index,
           "a stage-internal operation's references do not name its outputs");
    }
    relation.first_field = p_.fields_.size();
    relation.field_count = outputs;
    for (std::size_t i = 0; i < outputs; ++i) {
      if (ids[i] == 0 || ids[i] > std::numeric_limits<std::uint32_t>::max()) {
        fail(relation.stage, relation.op_index,
             "a stage-internal operation's output has no field id (a key or item "
             "reference's auxiliary, or an aggregate reference's id)");
      }
      auto const& value = records(relation.op_index)[1 + inputs + i];
      Field field{static_cast<std::uint32_t>(ids[i]), output_type(relation.op_index, i),
                  static_cast<std::uint32_t>(value.arguments[4]), {}, false};
      p_.fields_.push_back(field);
    }
  };
  switch (relation.kind) {
    case RelKind::kUnit:
      if (d_.semantics[boundary.semantic_offset + 1].tag != CUGEO_GEOMETRY_CUDF_ROW_UNIT) {
        fail(relation.stage, relation.op_index, "Unit row identity");
      }
      relation.first_field = p_.fields_.size();
      relation.field_count = 0;
      break;
    case RelKind::kAggregate:
    case RelKind::kProject:
      if (names_outputs(index)) {
        named_outputs();
      } else {
        minted();
      }
      break;
    case RelKind::kRead:
    case RelKind::kScalarize:
      minted();
      break;
    case RelKind::kFilter:
    case RelKind::kSort:
    case RelKind::kTopK:
    case RelKind::kLimit:
    case RelKind::kResult:
      relation.first_field = p_.fields_.size();
      relation.field_count = p_.relations_[relation.input].field_count;
      copy(relation.input, false);
      break;
    case RelKind::kWindow: {
      // The input's fields, then one field per function: its CUGEO_GEOMETRY_CUDF_REF_WINDOW
      // id, typed by the op's output value record (the boundary check below
      // confirms both).
      relation.first_field = p_.fields_.size();
      copy(relation.input, false);
      auto const carried = p_.relations_[relation.input].field_count;
      auto const [inputs, outputs] = value_counts(relation.op_index);
      std::size_t function = 0;
      for (auto const& ref : references(relation.op_index)) {
        if (ref.kind != CUGEO_GEOMETRY_CUDF_REF_WINDOW) continue;
        if (carried + function >= outputs) break;
        auto const& value = records(relation.op_index)[1 + inputs + carried + function];
        p_.fields_.push_back(Field{static_cast<std::uint32_t>(ref.id),
                                   output_type(relation.op_index, carried + function),
                                   static_cast<std::uint32_t>(value.arguments[4]),
                                   {},
                                   false});
        ++function;
      }
      relation.field_count = p_.fields_.size() - relation.first_field;
      if (carried + function != outputs) {
        fail(relation.stage, relation.op_index, "window output arity");
      }
      break;
    }
    case RelKind::kJoin: {
      relation.first_field = p_.fields_.size();
      relation.field_count = p_.relations_[relation.input].field_count +
                             p_.relations_[relation.right].field_count;
      if (pair_join(relation)) {
        // Pairs: a zero-or-one side (LIMIT 1) is a row side, so each of its
        // fields, a projected literal too, is evaluated pair by pair; the
        // other side's fields are constant only where their source is.
        copy(relation.input, false);
        copy(relation.right, false);
        auto per_row = [&](std::size_t side, std::size_t first) {
          if (!p_.relations_[side].zero_or_one) return;
          for (auto i = first; i < first + p_.relations_[side].field_count; ++i) {
            p_.fields_[i].constant = false;
          }
        };
        per_row(relation.input, relation.first_field);
        per_row(relation.right,
                relation.first_field + p_.relations_[relation.input].field_count);
        if (relation.left_join) {
          // Null-extended right fields: a value on matched rows, NULL on the
          // others, so constant only where the join is zero-or-one.
          auto& pair_constant = left_join_pair_constant_[index];
          for (auto i = relation.first_field + p_.relations_[relation.input].field_count;
               i < p_.fields_.size(); ++i) {
            pair_constant.push_back(p_.fields_[i].constant);
            p_.fields_[i].type.nullable = true;
            p_.fields_[i].constant = p_.fields_[i].constant && relation.zero_or_one;
          }
        }
        if (relation.semi_join || relation.anti_join) {
          // The output is the left input's rows; the right fields stay in
          // the ON condition's scope only.
          relation.scope_field_count = relation.field_count;
          relation.field_count = p_.relations_[relation.input].field_count;
        }
        break;
      }
      // The zero-or-one side is broadcast to every row of the row side.
      copy(relation.input, !relation.right_constant);
      copy(relation.right, relation.right_constant);
      break;
    }
  }
  if (!mints_fields(relation.kind) && is_last) {
    // The stage boundary must describe exactly the preserved/concatenated
    // list: ids and value types, in order.
    auto const fields = p_.fields_of(index);
    if (fields.size() != boundary_fields.size()) {
      fail(relation.stage, relation.op_index, "boundary field count");
    }
    for (std::size_t i = 0; i < fields.size(); ++i) {
      auto const declared = field_type(boundary_fields[i]);
      // The Result publishes each geometry in the encoding its field's
      // layout selects: EWKB (GEOMETRY_SIDECAR), ISO WKB (GEOMETRY_WKB),
      // native GeoArrow of its geometry_type (GEOMETRY_GEOARROW), or either
      // of the last two as the rows decide (GEOMETRY_GEOARROW_OR_WKB).
      auto const published_encoding =
          boundary_fields[i].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB ||
          boundary_fields[i].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW ||
          boundary_fields[i].layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB;
      if (published_encoding && (relation.kind != RelKind::kResult ||
                      !spatial_logical_type(declared.logical))) {
        fail(relation.stage, relation.op_index,
             "an ISO WKB or GeoArrow geometry field outside the result");
      }
      if (fields[i].id != boundary_fields[i].field_id ||
          !(fields[i].type == declared)) {
        fail(relation.stage, relation.op_index, "boundary field contract");
      }
      if (published_encoding) {
        auto& published = p_.fields_[relation.first_field + i];
        published.type = declared;
        published.layout = boundary_fields[i].layout;
        published.geometry_type = boundary_fields[i].geometry_type;
        published.srid_source = boundary_fields[i].srid_source;
      }
    }
  }
  // Every list resolves each id exactly once.
  auto const fields = p_.fields_of(index);
  for (std::size_t i = 0; i < fields.size(); ++i) {
    for (std::size_t j = i + 1; j < fields.size(); ++j) {
      if (fields[i].id == fields[j].id) {
        fail(relation.stage, relation.op_index, "duplicate field id in a relation");
      }
    }
  }
}

}
