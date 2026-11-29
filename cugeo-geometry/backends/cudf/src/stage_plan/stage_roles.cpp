// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Stage role classification and the stream contract admission
// (stage_roles.hpp).

#include "stage_plan/stage_roles.hpp"

#include "api_boundary.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <string_view>

namespace cugeo::geometry::cudf::detail::stage {
namespace {

using Role = StageRole;

[[noreturn]] void stage_not_executable(std::size_t stage, std::string_view reason) {
  std::string message = "stage ";
  message += std::to_string(stage);
  message += ' ';
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
}

bool is_breaker_implementation(std::uint64_t implementation) noexcept {
  switch (implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE:
    case CUGEO_GEOMETRY_CUDF_IMPL_SORT:
    case CUGEO_GEOMETRY_CUDF_IMPL_WINDOW:
    case CUGEO_GEOMETRY_CUDF_IMPL_TOP_K:
    case CUGEO_GEOMETRY_CUDF_IMPL_LIMIT:
    case CUGEO_GEOMETRY_CUDF_IMPL_RESULT:
      return true;
    default:
      return false;
  }
}

[[noreturn]] void refuse_partitioned(std::size_t stage, std::uint64_t implementation,
                                     std::string_view reason) {
  std::string message = "stage " + std::to_string(stage) + ' ';
  auto const* name = implementation_name(implementation);
  message += name != nullptr ? name : "stage";
  message += ": ";
  message += reason;
  throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE, std::string_view{message});
}

// A SPATIAL_JOIN or KNN_JOIN scans its partitioned side once per run; its
// pages reach consumers that may finish other joins' runs, so a partitioned
// input read by such a stage has no other partitioned consumer: the runtime
// binds one partition scan at a time. `s` reads input `slot` partitioned;
// `slots` holds the earlier consumers'.
void refuse_shared_join_side(StagePlan const& plan, std::size_t s,
                             std::vector<StageRole> const& roles,
                             std::vector<std::size_t> const& slots, std::size_t slot) {
  for (std::size_t t = 0; t < s; ++t) {
    if (slots[t] != slot || roles[t] == StageRole::kPartitioned) continue;
    refuse_partitioned(s, plan.stages()[s].implementation,
                       "a partitioned side of a SPATIAL_JOIN or KNN_JOIN is read by no "
                       "other partitioned consumer");
  }
}

// Whether stage `stage`'s output derives from a stage that reads a
// partitioned input (`slots` holds every earlier stage's partitioned input
// slot). Such a stage scans that input's partitions when its output is first
// read.
// Whether `stage` or a stage it derives from has role `role`.
bool derives_from_role(StagePlan const& plan, std::size_t stage,
                       std::vector<StageRole> const& roles, StageRole role) {
  auto const& stages = plan.stages();
  std::vector<bool> seen(stages.size(), false);
  std::vector<std::size_t> pending{stage};
  while (!pending.empty()) {
    auto const t = pending.back();
    pending.pop_back();
    if (seen[t]) continue;
    seen[t] = true;
    if (roles[t] == role) return true;
    pending.insert(pending.end(), stages[t].inputs.begin(), stages[t].inputs.end());
  }
  return false;
}

bool derives_from_partitions(StagePlan const& plan, std::size_t stage,
                             std::vector<std::size_t> const& slots) {
  auto const& stages = plan.stages();
  std::vector<bool> seen(stages.size(), false);
  std::vector<std::size_t> pending{stage};
  while (!pending.empty()) {
    auto const t = pending.back();
    pending.pop_back();
    if (seen[t]) continue;
    seen[t] = true;
    if (slots[t] != kNone) return true;
    pending.insert(pending.end(), stages[t].inputs.begin(), stages[t].inputs.end());
  }
  return false;
}

// Classifies stage `s` when one of its inputs is partitioned (`roles` and
// `slots` hold every earlier stage's role and partitioned input slot):
// FILTER, PROJECT and a CONSTANT_JOIN whose row side is partitioned (its
// constant side resident, or a breaker derived from no streamed stage, and
// derived from no stage that reads a partitioned input) are partitioned
// themselves (returns true);
// a SPATIAL_JOIN may read one partitioned side (of an INNER join under any
// predicate, a LEFT join's preserved side, or the other side of a LEFT, SEMI
// or ANTI ST_DWithin join; never a SEMI or ANTI join's preserved side, nor
// beside an upstream join's page; its input read by no other partitioned
// consumer, and its other side derived from no stage that reads a
// partitioned input; the observed families must then make it the grid of a
// Point x Point ST_DWithin join or, in an INNER join or as a LEFT join's
// preserved side,
// the region side of a Point x region join, stage_join.cpp), and a
// KNN_JOIN a partitioned target side (its query side
// no upstream join's page, and its input read by no other partitioned
// consumer) (records the slot, returns false: its role is decided by its
// other input); anything else is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
// False when no input is partitioned.
bool classify_partitioned(StagePlan const& plan, std::size_t s, std::vector<StageRole>& roles,
                          std::vector<std::size_t>& slots) {
  auto const& stage = plan.stages()[s];
  auto slot = kNone;
  for (auto const input : stage.inputs) {
    if (roles[input] != StageRole::kPartitioned) continue;
    if (slot != kNone && slot != slots[input]) {
      refuse_partitioned(s, stage.implementation, "reads two partitioned inputs");
    }
    slot = slots[input];
  }
  if (slot == kNone) return false;
  switch (stage.implementation) {
    case CUGEO_GEOMETRY_CUDF_IMPL_FILTER:
    case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT:
      roles[s] = StageRole::kPartitioned;
      slots[s] = slot;
      return true;
    case CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN: {
      auto const& join = plan.relations()[stage.first_relation];
      auto const constant = plan.relations()[join.right_constant ? join.right : join.input].stage;
      auto const constant_role = roles[constant];
      // A breaker over resident inputs only (an AGGREGATE over a resident
      // join's pages) is computed once, on first read, as a resident stage
      // is.
      auto const resident_breaker = constant_role == StageRole::kBreaker &&
                                    !derives_from_role(plan, constant, roles, StageRole::kStreamed);
      if (constant_role != StageRole::kResident && !resident_breaker) {
        refuse_partitioned(s, stage.implementation,
                           "the constant side of a partitioned row side must be resident");
      }
      // The constant side is computed when a partition of the row side is
      // bound, and the runtime binds one partition scan at a time.
      if (derives_from_partitions(plan, constant, slots)) {
        refuse_partitioned(s, stage.implementation,
                           "the constant side of a partitioned row side reads no "
                           "partitioned input");
      }
      roles[s] = StageRole::kPartitioned;
      slots[s] = slot;
      return true;
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN: {
      auto const& join = plan.relations()[stage.first_relation];
      auto const left = stage_of(plan, join.input);
      auto const right = stage_of(plan, join.right);
      if (roles[left] == StageRole::kPartitioned && roles[right] == StageRole::kPartitioned) {
        refuse_partitioned(s, stage.implementation, "both join inputs are partitioned");
      }
      // A partitioned side is read partition by partition as the grid of a
      // Point x Point DWithin join or, in an INNER join or as a LEFT join's
      // preserved side, as the region side of a Point x region join; a
      // region-pair cursor's index is built whole. The observed families
      // decide which the join is (stage_join.cpp). A preserved partitioned
      // side keeps each partition's match state until the join's last run,
      // in host memory between that partition's runs
      // (stage_partitioned_region.cpp).
      auto const& region = plan.spatial_join(s);
      auto const partitioned_left = roles[left] == StageRole::kPartitioned;
      auto const preserved_region = partitioned_left && region.left_join;
      if (region.predicate != Call::kDWithin && region.preserves_left() && !preserved_region) {
        refuse_partitioned(s, stage.implementation,
                           "a partitioned side is the grid of a Point x Point ST_DWithin "
                           "join, the region side of an INNER Point x region join or the "
                           "preserved region side of a LEFT one only");
      }
      if (partitioned_left && region.preserves_left() && !preserved_region) {
        refuse_partitioned(s, stage.implementation,
                           "the preserved side of a SEMI or ANTI join cannot be partitioned");
      }
      // A LEFT join's probe page would leave its unmatched rows to the end of
      // the root's pass, after the page is gone.
      if (roles[partitioned_left ? right : left] == StageRole::kPaged &&
          region.preserves_left()) {
        refuse_partitioned(s, stage.implementation,
                           "a partitioned side of a LEFT, SEMI or ANTI join is joined to an "
                           "upstream join's page");
      }
      refuse_shared_join_side(plan, s, roles, slots, slot);
      // The other side is evaluated once per run, before the partitioned
      // side's scan; the runtime binds one partition scan at a time.
      if (derives_from_partitions(plan, partitioned_left ? right : left, slots)) {
        refuse_partitioned(s, stage.implementation,
                           "the other side of a partitioned join side reads no partitioned "
                           "input");
      }
      slots[s] = slot;
      return false;
    }
    case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN: {
      // Every query frame meets each target partition, and the k nearest
      // across them are selected before any pair is emitted or aggregated
      // (stage_knn_partitions.hpp); the query side moves as without
      // partitions.
      if (plan.knn_join(s).all_minimum) {
        refuse_partitioned(s, stage.implementation, "all-minimum requires a resident target");
      }
      auto const query = stage_of(plan, plan.relations()[plan.knn_join(s).join].input);
      if (roles[query] == StageRole::kPartitioned) {
        refuse_partitioned(s, stage.implementation,
                           "a partitioned side is the target side of a KNN join only");
      }
      if (roles[query] == StageRole::kPaged) {
        refuse_partitioned(s, stage.implementation,
                           "a partitioned side is joined to an upstream join's page");
      }
      refuse_shared_join_side(plan, s, roles, slots, slot);
      slots[s] = slot;
      return false;
    }
    default:
      refuse_partitioned(s, stage.implementation,
                         "a partitioned input is read only as a SPATIAL_JOIN side or as a "
                         "KNN_JOIN target side");
  }
}

}

std::size_t stage_of(StagePlan const& plan, std::size_t relation) {
  return plan.relations()[relation].stage;
}

// Row side and constant side stages of a constant join.
std::pair<std::size_t, std::size_t> join_sides(StagePlan const& plan,
                                               Relation const& join) {
  auto const left = stage_of(plan, join.input);
  auto const right = stage_of(plan, join.right);
  return join.right_constant ? std::pair{left, right} : std::pair{right, left};
}

std::optional<std::pair<std::size_t, std::size_t>> scalar_attachment(
    StagePlan const& plan, std::size_t stage) {
  auto const& value = plan.stages()[stage];
  if (value.implementation != CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN) return std::nullopt;
  auto const sides = join_sides(plan, plan.relations()[value.first_relation]);
  if (plan.stages()[sides.second].implementation != CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE) return std::nullopt;
  return sides;
}

std::optional<std::pair<std::size_t, std::size_t>> guarded_input(
    StagePlan const& plan, std::size_t stage) {
  auto const& value = plan.stages()[stage];
  auto const& relation = plan.relations()[value.first_relation];
  auto guarded = scalar_attachment(plan, stage);
  if ((value.implementation == CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN ||
       value.implementation == CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN) &&
      (relation.semi_join || relation.anti_join)) {
    guarded = std::pair{stage_of(plan, relation.input), stage_of(plan, relation.right)};
  }
  if (guarded && plan.relations()[plan.stages()[guarded->first].output()].exactly_one) {
    return std::nullopt;
  }
  return guarded;
}

static StageClassification classify(StagePlan const& plan, ProgramBindingSchema const& schema,
                                    std::span<std::size_t const> streamed_slots, bool rewindable,
                                    std::span<std::size_t const> partitioned_slots,
                                    std::span<std::size_t const> owners,
                                    std::vector<bool>& materialized) {
  if (!owners.empty() && owners.size() != partitioned_slots.size()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "partitioned slot owners");
  }
  // The first slot of the partitioned input slot `index` belongs to.
  auto const partition_slot = [&](std::size_t index) {
    if (owners.empty()) return partitioned_slots[index];
    for (std::size_t first = 0; first < index; ++first) {
      if (owners[first] == owners[index]) return partitioned_slots[first];
    }
    return partitioned_slots[index];
  };
  auto const stages = plan.stages();
  StageClassification result;
  auto& roles = result.roles;
  auto& drivers = result.drivers;
  auto& stream_driven = result.stream_driven;
  roles.assign(stages.size(), Role::kResident);
  drivers.assign(stages.size(), kNone);
  stream_driven.assign(stages.size(), false);
  auto& parents = result.parents;
  auto& roots = result.roots;
  auto& passes = result.passes;
  parents.assign(stages.size(), kNone);
  roots.assign(stages.size(), kNone);
  passes.assign(stages.size(), 0);
  result.last_pass.assign(stages.size(), 0);
  auto& partition_slots = result.partition_slots;
  partition_slots.assign(stages.size(), kNone);
  result.collected.assign(stages.size(), false);
  // Per stage: for each resident-driven root join R it depends on through a
  // breaker, how many of R's page-loop passes must complete first.
  std::vector<std::map<std::size_t, std::uint32_t>> ready(stages.size());
  // Depends (transitively) on a breaker's output: available only after the
  // stream is exhausted.
  auto& after_stream = result.after_stream;
  after_stream.assign(stages.size(), false);
  // The pair-join stages each stage depends on (transitively, through any
  // input: a page, a breaker's output, a resident stage over one). A stage
  // whose output derives from PAIRS has a non-empty set. Structural:
  // decided from the plan alone, before any device work.
  std::vector<std::set<std::size_t>> upstream_joins(stages.size());
  // When resident input `stage` depends on a join of root `root`'s page
  // loop (it reads that loop's breakers, final only once a pass is over), the
  // first pass of the loop in which it is complete; nothing otherwise.
  auto const cyclic_pass = [&](std::size_t stage,
                               std::size_t root) -> std::optional<std::uint32_t> {
    auto const cyclic =
        std::any_of(upstream_joins[stage].begin(), upstream_joins[stage].end(),
                    [&](std::size_t join) { return roots[join] == root; });
    if (!cyclic) return std::nullopt;
    auto const found = ready[stage].find(root);
    if (found == ready[stage].end()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "page loop pass of a resident input");
    }
    return found->second;
  };
  bool conditional_history = false;
  for (std::size_t s = 0; s < stages.size(); ++s) {
    auto const implementation = stages[s].implementation;
    // The stage's first relational op (a fused region consumes its input
    // there; every other stage has exactly one).
    auto const& relation = plan.relations()[stages[s].first_relation];
    for (auto const input : stages[s].inputs) {
      if (after_stream[input]) after_stream[s] = true;
      upstream_joins[s].insert(upstream_joins[input].begin(), upstream_joins[input].end());
      for (auto const& [root, count] : ready[input]) {
        ready[s][root] = std::max(ready[s][root], count);
      }
    }
    auto const input_role = [&]() {
      return roles[stage_of(plan, relation.input)];
    };
    auto guarded = guarded_input(plan, s);
    if (!guarded) {
      auto const scalar = scalar_attachment(plan, s);
      if (scalar && plan.conditional_scalar(scalar->second)) guarded = scalar;
    }
    if (guarded) {
      auto const [guard, body] = *guarded;
      auto const before = materialized;
      if (after_stream[guard] && after_stream[body]) {
        conditional_history = true;
      }
      if (after_stream[guard] && after_stream[body] && !rewindable) {
        for (std::size_t input = 0; input < s; ++input) {
          if (stages[input].implementation == CUGEO_GEOMETRY_CUDF_IMPL_READ &&
              roles[input] == Role::kStreamed) materialized[input] = true;
        }
      }
      if (before != materialized) return result;
    }
    if (rewindable && conditional_history) {
      // Inputs made resident by conditional collection retain their operator's
      // whole-input requirements when history is served by rewind instead.
      std::vector<std::size_t> whole;
      if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE) whole.push_back(stage_of(plan, relation.input));
      if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN ||
          implementation == CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN || implementation == CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN) {
        auto const left = stage_of(plan, relation.input), right = stage_of(plan, relation.right);
        if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN ||
            (roles[left] == Role::kStreamed && roles[right] == Role::kStreamed)) whole.push_back(right);
      }
      for (auto const input : whole) {
        if (roles[input] != Role::kStreamed) continue;
        std::vector<bool> needed;
        runtime_internal::pulled_stages(plan, needed, {}, input);
        auto const before = materialized;
        for (std::size_t t = 0; t < s; ++t) {
          if (needed[t] && stages[t].implementation == CUGEO_GEOMETRY_CUDF_IMPL_READ && roles[t] == Role::kStreamed) {
            materialized[t] = true;
          }
        }
        if (before != materialized) return result;
      }
    }
    if (classify_partitioned(plan, s, roles, partition_slots)) {
      if (stages[s].materialized) {
        refuse_partitioned(s, implementation, "a partitioned stage is never materialized");
      }
      continue;
    }
    switch (implementation) {
      case CUGEO_GEOMETRY_CUDF_IMPL_UNIT:
        roles[s] = Role::kResident;
        break;
      case CUGEO_GEOMETRY_CUDF_IMPL_READ: {
        auto const& read = schema.reads()[relation.read_index];
        auto const found =
            std::find(partitioned_slots.begin(), partitioned_slots.end(), read.input_index);
        if (found != partitioned_slots.end()) {
          roles[s] = Role::kPartitioned;
          partition_slots[s] =
              partition_slot(static_cast<std::size_t>(found - partitioned_slots.begin()));
          break;
        }
        roles[s] = std::find(streamed_slots.begin(), streamed_slots.end(), read.input_index) !=
                           streamed_slots.end()
                       ? Role::kStreamed
                       : Role::kResident;
        break;
      }
      case CUGEO_GEOMETRY_CUDF_IMPL_FILTER:
      case CUGEO_GEOMETRY_CUDF_IMPL_PROJECT:
        if (input_role() == Role::kPaged) {
          roles[s] = Role::kPaged;
          drivers[s] = drivers[stage_of(plan, relation.input)];
          passes[s] = passes[stage_of(plan, relation.input)];
          break;
        }
        roles[s] = input_role() == Role::kStreamed ? Role::kStreamed : Role::kResident;
        break;
      case CUGEO_GEOMETRY_CUDF_IMPL_SPATIAL_JOIN:
      case CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN:
      case CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN: {
        // A pair join: one input may move (streamed, or an upstream join's
        // page); the other (SPATIAL_JOIN's region side, EQUI_JOIN's build
        // side, KNN_JOIN's target side) is resident.
        std::string_view const resident_side =
            implementation == CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN  ? "build side"
            : implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN ? "target side"
                                                    : "region side";
        auto const left = stage_of(plan, relation.input);
        auto const right = stage_of(plan, relation.right);
        auto const refuse = [&](std::string_view reason) {
          stage_not_executable(s, std::string{implementation_name(implementation)} + ": " +
                                      std::string{reason});
        };
        auto const must_be_resident = [&](std::string_view prefix) {
          refuse(std::string{prefix} + "the " + std::string{resident_side} + " must be resident");
        };
        // KNN_JOIN's target side (its right input) is known from the plan:
        // it must be resident, since every query row meets all of it.
        if (implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN &&
            (roles[right] == Role::kPaged || roles[right] == Role::kStreamed)) {
          must_be_resident("stream contract: ");
        }
        // A chained join: one input is the page of an upstream join (its
        // Point side; checked at run time from the observed kinds). A side
        // derived from PAIRS through a breaker is an ordinary resident frame.
        auto const paged_left = roles[left] == Role::kPaged;
        auto const paged_right = roles[right] == Role::kPaged;
        if (paged_left && paged_right) {
          refuse("both join inputs are pages of upstream joins (the " + std::string{resident_side} +
                 " must be resident)");
        }
        if (paged_left || paged_right) {
          auto const paged = paged_left ? left : right;
          auto const other = paged_left ? right : left;
          auto const parent = drivers[paged];
          if (roles[other] == Role::kStreamed) {
            must_be_resident("stream contract: ");
          }
          stream_driven[s] = stream_driven[parent];
          parents[s] = parent;
          roots[s] = roots[parent];
          passes[s] = passes[paged];
          // The resident side may need a join of this page loop's root to
          // have finished (e.g. a join's PAIRS joined to their own GROUP BY):
          // the root's page loop runs again once those breakers are final.
          auto const required = cyclic_pass(other, roots[s]);
          if (required.has_value()) {
            if (stream_driven[roots[s]] && !rewindable) {
              refuse("the resident side depends on the join driving the other side, which "
                     "needs a second pass over the streamed input");
            }
            passes[s] = std::max(passes[s], *required);
          }
          if (stream_driven[s] && after_stream[other] && !rewindable) {
            refuse("stream contract: the resident side depends on the streamed input");
          }
          result.last_pass[roots[s]] = std::max(result.last_pass[roots[s]], passes[s]);
          roles[s] = Role::kPaged;
          drivers[s] = s;
          upstream_joins[s].insert(s);
          break;
        }
        auto const streamed_left = roles[left] == Role::kStreamed;
        auto const streamed_right = roles[right] == Role::kStreamed;
        if (streamed_left && streamed_right) {
          must_be_resident("stream contract: ");
        }
        if (streamed_left || streamed_right) {
          // A root's active pass starts only when its resident side is final.
          if (after_stream[streamed_left ? right : left] && !rewindable) {
            refuse("stream contract: the resident side depends on the streamed input");
          }
          stream_driven[s] = true;
        }
        roles[s] = Role::kPaged;
        drivers[s] = s;
        roots[s] = s;
        upstream_joins[s].insert(s);
        break;
      }
      case CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN: {
        auto const [row, constant] = join_sides(plan, relation);
        if (roles[constant] == Role::kPaged) {
          stage_not_executable(s, "CONSTANT_JOIN: a constant side over PAIRS is not "
                                  "executable yet (part 2)");
        }
        if (!rewindable && after_stream[constant] &&
            (roles[row] == Role::kStreamed ||
             (roles[row] == Role::kPaged && stream_driven[drivers[row]]))) {
          std::vector<bool> row_inputs, constant_inputs;
          runtime_internal::pulled_stages(plan, row_inputs, {}, row);
          runtime_internal::pulled_stages(plan, constant_inputs, {}, constant);
          bool row_reads = false, constant_reads = false, shared_read = false;
          for (std::size_t t = 0; t < s; ++t) {
            if (stages[t].implementation != CUGEO_GEOMETRY_CUDF_IMPL_READ ||
                roles[t] != Role::kStreamed) continue;
            row_reads = row_reads || row_inputs[t];
            constant_reads = constant_reads || constant_inputs[t];
            shared_read = shared_read || (row_inputs[t] && constant_inputs[t]);
          }
          if (row_reads && constant_reads && !shared_read) {
            materialized[row] = true;
            return result;
          }
        }
        if (roles[row] == Role::kPaged) {
          roles[s] = Role::kPaged;
          drivers[s] = drivers[row];
          passes[s] = passes[row];
          auto const root = roots[drivers[row]];
          // The constant side needs a join of the row side's chain to have
          // finished (e.g. COUNT(*) over J joined back to J's pairs): the
          // root's page loop runs again once those breakers are final.
          auto const required = cyclic_pass(constant, root);
          if (required.has_value()) {
            if (stream_driven[root] && !rewindable) {
              stage_not_executable(s, "CONSTANT_JOIN: a constant side that depends on the "
                                      "join driving the row side needs a second pass over "
                                      "the streamed input");
            }
            passes[s] = std::max(passes[s], *required);
          }
          if (stream_driven[drivers[s]] && after_stream[constant] && !rewindable) {
            stage_not_executable(s, "CONSTANT_JOIN: stream contract: the constant side "
                                    "depends on the streamed input");
          }
          result.last_pass[root] = std::max(result.last_pass[root], passes[s]);
          break;
        }
        if (roles[constant] == Role::kStreamed) {
          stage_not_executable(s, "CONSTANT_JOIN: stream contract: the constant side "
                                  "must be resident");
        }
        roles[s] = roles[row] == Role::kStreamed ? Role::kStreamed : Role::kResident;
        if (roles[s] == Role::kStreamed && after_stream[constant] && !rewindable) {
          stage_not_executable(s, "CONSTANT_JOIN: stream contract: the constant side "
                                  "depends on the streamed input");
        }
        break;
      }
      case CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE:
        if (input_role() == Role::kPaged) {
          stage_not_executable(s, "SCALARIZE: an input over PAIRS is not executable yet "
                                  "(part 2)");
        }
        if (input_role() == Role::kStreamed) {
          stage_not_executable(s, "SCALARIZE: stream contract: the input must be "
                                  "resident");
        }
        roles[s] = Role::kResident;
        break;
      default:
        if (!is_breaker_implementation(implementation)) {
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "unvalidated stage implementation");
        }
        if (input_role() == Role::kPaged) {
          roles[s] = Role::kBreaker;
          drivers[s] = drivers[stage_of(plan, relation.input)];
          passes[s] = passes[stage_of(plan, relation.input)];
          {
            auto const root = roots[drivers[s]];
            ready[s][root] = std::max(ready[s][root], passes[s] + 1);
          }
          // Its output exists once its join has run: at the stream's end for
          // a stream-driven join, on demand for a resident-driven one.
          if (stream_driven[drivers[s]]) after_stream[s] = true;
          break;
        }
        roles[s] = input_role() == Role::kStreamed ? Role::kBreaker : Role::kResident;
        break;
    }
    // A materialized stage whose rows would move collects them: a breaker
    // driven like its pages (a pair join drives its own), final once its
    // root's pass is over, or once the stream is.
    if ((stages[s].materialized || materialized[s]) &&
        (roles[s] == Role::kPaged || roles[s] == Role::kStreamed)) {
      if (roles[s] == Role::kPaged) {
        auto const root = roots[drivers[s]];
        ready[s][root] = std::max(ready[s][root], passes[s] + 1);
        if (stream_driven[drivers[s]]) after_stream[s] = true;
      }
      roles[s] = Role::kBreaker;
      result.collected[s] = true;
    }
    if (roles[s] == Role::kBreaker && drivers[s] == kNone) after_stream[s] = true;
  }
  return result;
}

StageClassification classify_stages(StagePlan const& plan, ProgramBindingSchema const& schema,
                                    std::span<std::size_t const> streamed_slots, bool rewindable,
                                    std::span<std::size_t const> partitioned_slots,
                                    std::span<std::size_t const> owners) {
  std::vector<bool> materialized(plan.stages().size(), false);
  for (;;) {
    auto const before = materialized;
    auto result = classify(plan, schema, streamed_slots, rewindable, partitioned_slots, owners, materialized);
    if (before == materialized) return result;
  }
}

void check_stage_executable(StagePlan const& plan, ProgramBindingSchema const& schema,
                            std::span<std::size_t const> streamed_slots, bool rewindable,
                            std::span<std::size_t const> partitioned_slots,
                            std::span<std::size_t const> owners) {
  (void)classify_stages(plan, schema, streamed_slots, rewindable, partitioned_slots, owners);
}

ResultStreamShape result_stream_shape(StagePlan const& plan,
                                      ProgramBindingSchema const& schema) {
  auto const classification = classify_stages(plan, schema, {}, false, {});
  auto const& roles = classification.roles;
  auto const result = roles.size() - 1;
  if (plan.stages()[result].implementation != CUGEO_GEOMETRY_CUDF_IMPL_RESULT) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "stage program without a final RESULT");
  }
  // A stream fixes its schema before the whole result exists: a GeoArrow field whose
  // type the rows of the whole result decide cannot be published.
  for (auto const& field : plan.fields_of(plan.stages()[result].first_relation)) {
    if (field.layout == CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW && field.geometry_type == 0) {
      stage_not_executable(result, "RESULT: a result streams only when the plan fixes its "
                                   "schema; a GeoArrow field's type is left to its rows");
    }
  }
  // A breaker a pair join drives folds that join's pages one at a time. No
  // collected stage reaches this test: collection takes a kPaged or kStreamed
  // stage, a role RESULT and SORT never have.
  auto const folds_pages = [&](std::size_t stage) {
    return roles[stage] == Role::kBreaker && classification.drivers[stage] != kNone;
  };
  if (folds_pages(result)) return ResultStreamShape::kPaged;
  if (roles[result] == Role::kResident) {
    // Back through the resident PROJECTs and FILTERs, which keep the order.
    auto input = stage_of(plan, plan.relations()[plan.stages()[result].first_relation].input);
    while (roles[input] == Role::kResident &&
           (plan.stages()[input].implementation == CUGEO_GEOMETRY_CUDF_IMPL_PROJECT ||
            plan.stages()[input].implementation == CUGEO_GEOMETRY_CUDF_IMPL_FILTER)) {
      input = stage_of(plan, plan.relations()[plan.stages()[input].first_relation].input);
    }
    if (plan.stages()[input].implementation == CUGEO_GEOMETRY_CUDF_IMPL_SORT && folds_pages(input)) {
      return ResultStreamShape::kSorted;
    }
  }
  stage_not_executable(result,
                       "RESULT: a result streams only when it reads the pages of a pair "
                       "join through row-local stages, or a SORT of them through PROJECT and FILTER");
}

}
