// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the builder tests of KNN_JOIN's group bound: the plans whose facts
// admit it (with and without the PROJECTs before and after the AGGREGATE),
// the plans it declines and why, and the KNN chain's stream contract. Does
// not own the shared checks (stage_program_builder_test_support.hpp) or the
// program fragment (stage_program_queries.hpp knn_top_k_program).

#include "stage_program_builder_test_support.hpp"

#include "stage_plan/stage_knn_group_bound_rule.hpp"
#include "stage_plan/stage_strategy.hpp"

#include <cstring>
#include <variant>

namespace cugeo::geometry::cudf::test::stage_builder_test {
namespace {

// trip (id, pickup, vendor, passengers, tip) x zone (zone_id, boundary).
struct KnnReads final {
  std::uint64_t trips{};
  std::uint64_t zones{};
};

KnnReads knn_reads(sb::StageProgramBuilder& b) {
  return {b.read(sb::kTrip, sb::kTripRows,
                 sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb, sb::trip::kVendor,
                                  sb::trip::kPassengers, sb::trip::kTip})),
          b.read(sb::kZone, sb::kZoneRows,
                 sb::zone_fields({sb::zone::kZoneId, sb::zone::kBoundaryWkb}))};
}

sb::KnnTopKSpec q12_spec() {
  sb::KnnTopKSpec spec;
  spec.k = 5;
  spec.limit = 7;
  spec.query_field = sb::trip::kPickupWkb;
  spec.target_field = sb::zone::kBoundaryWkb;
  spec.keys = {sb::trip::kId};
  return spec;
}

cugeo_geometry_cudf_program_desc const& build(sb::StageProgramBuilder& b, sb::KnnTopKSpec const& spec) {
  auto const reads = knn_reads(b);
  auto const top = sb::knn_top_k_program(b, reads.trips, reads.zones, spec);
  b.result(top);
  return b.finish();
}

constexpr std::size_t kJoin = 2;

// The group bound's facts for an accepted program's KNN_JOIN (stage 2).
std::optional<st::KnnGroupBoundFacts> facts_of(char const* name, sb::KnnTopKSpec const& spec) {
  sb::StageProgramBuilder b;
  auto const plan = accept(name, build(b, spec));
  CHECK(plan.has_value());
  if (!plan.has_value()) return std::nullopt;
  CHECK(plan->stages()[kJoin].implementation == CUGEO_GEOMETRY_CUDF_IMPL_KNN_JOIN);
  CHECK(plan->strategy(kJoin).strategy == st::Strategy::kKnnGroupBound);
  auto facts = st::knn_group_bound_facts(*plan, kJoin);
  CHECK(std::holds_alternative<st::KnnGroupBoundFacts>(facts));
  if (!std::holds_alternative<st::KnnGroupBoundFacts>(facts)) return std::nullopt;
  return std::get<st::KnnGroupBoundFacts>(std::move(facts));
}

void admitted() {
  // Q12: KNN -> PROJECT (id, distance) -> AVG by id -> TOP_K (avg DESC, id).
  {
    auto const facts = facts_of("KNN group bound q12", q12_spec());
    if (facts.has_value()) {
      CHECK(facts->knn.k == 5 && facts->limit == 7 && facts->average_descending);
      CHECK(facts->pre_projects.size() == 1 && facts->post_projects.empty());
      CHECK(facts->aggregate_stage == kJoin + 2);
      CHECK(facts->tie_group_keys == std::vector<std::size_t>{0});
      CHECK(facts->tie_query_fields == std::vector<std::size_t>{0});
      CHECK(facts->tie_orders.size() == 1 && !facts->tie_orders[0].descending &&
            !facts->tie_orders[0].nulls_first);
      CHECK(facts->output_columns == (std::vector<std::size_t>{0, 1}));
    }
  }
  // ASC AVG, a composite key ordered (passengers DESC, id), a reordering
  // post-PROJECT, and no pre-PROJECT.
  {
    auto spec = q12_spec();
    spec.average_descending = false;
    spec.keys = {sb::trip::kId, sb::trip::kPassengers};
    spec.ties = {{1, true}, {0, false}};
    spec.post = sb::KnnTopKSpec::Post::kReorder;
    auto const facts = facts_of("KNN group bound composite reordered", spec);
    if (facts.has_value()) {
      CHECK(!facts->average_descending);
      CHECK(facts->post_projects.size() == 1);
      CHECK(facts->tie_group_keys == (std::vector<std::size_t>{1, 0}));
      CHECK(facts->tie_query_fields == (std::vector<std::size_t>{3, 0}));
      CHECK(facts->tie_orders[0].descending && facts->tie_orders[0].nulls_first);
      // Output (avg, passengers, id): kernel columns (passengers, id, avg).
      CHECK(facts->output_columns == (std::vector<std::size_t>{2, 0, 1}));
    }
    spec.pre_project = false;
    spec.post = sb::KnnTopKSpec::Post::kRename;
    auto const direct = facts_of("KNN group bound without pre-PROJECT", spec);
    if (direct.has_value()) {
      CHECK(direct->pre_projects.empty());
      CHECK(direct->output_columns == (std::vector<std::size_t>{1, 0, 2}));
    }
  }
  // MAX and MIN of the distance, in either direction.
  for (auto const aggregate : {sb::AggKind::MAX, sb::AggKind::MIN}) {
    for (bool const descending : {true, false}) {
      auto spec = q12_spec();
      spec.aggregate = aggregate;
      spec.average_descending = descending;
      auto const facts = facts_of("KNN group bound MAX/MIN", spec);
      if (facts.has_value()) {
        CHECK(facts->average_descending == descending);
        CHECK(facts->aggregate_kind == (aggregate == sb::AggKind::MAX ? st::AggregateKind::kMax
                                                                      : st::AggregateKind::kMin));
      }
    }
  }
  // A text key; the facts keep the record's AVG contract, which the kernel
  // follows.
  for (auto const aggregate : {sb::AggKind::AVG, sb::AggKind::AVG_ORDERED}) {
    auto spec = q12_spec();
    spec.keys = {sb::trip::kVendor};
    spec.aggregate = aggregate;
    auto const facts = facts_of("KNN group bound text key AVG contract", spec);
    if (facts.has_value()) {
      CHECK(facts->ordered_average == (aggregate == sb::AggKind::AVG_ORDERED));
    }
  }
}

// Valid plans outside the group bound's facts: admitted, DEFAULT, with the
// reason it declined.
void declined() {
  struct Case final {
    char const* name;
    char const* reason;
    void (*edit)(sb::KnnTopKSpec&);
  };
  Case const cases[] = {
      {"KNN group bound without terms", "no REDUCE term",
       [](sb::KnnTopKSpec& s) { s.terms = false; }},
      {"KNN group bound SUM", "not AVG, MAX or MIN",
       [](sb::KnnTopKSpec& s) { s.aggregate = sb::AggKind::SUM; }},
      {"KNN group bound AVG(tip)", "not the join's VALUE-bound distance",
       [](sb::KnnTopKSpec& s) { s.argument = sb::trip::kTip; }},
      {"KNN group bound target key", "not a field of the query input",
       [](sb::KnnTopKSpec& s) { s.keys = {sb::zone::kZoneId}; }},
      {"KNN group bound float key", "group key type",
       [](sb::KnnTopKSpec& s) { s.keys = {sb::trip::kTip}; }},
      {"KNN group bound partial tie keys", "every group key",
       [](sb::KnnTopKSpec& s) {
         s.keys = {sb::trip::kId, sb::trip::kPassengers};
         s.ties = {{0, false}};
       }},
      {"KNN group bound NULL distances ranked last", "ranks NULL and EMPTY operands last",
       [](sb::KnnTopKSpec& s) { s.nulls = CUGEO_GEOMETRY_CUDF_NULL_KNN_RANKS_NULL_EMPTY_LAST; }},
  };
  for (auto const& c : cases) {
    auto spec = q12_spec();
    c.edit(spec);
    sb::StageProgramBuilder b;
    auto const plan = accept(c.name, build(b, spec));
    CHECK(plan.has_value());
    if (!plan.has_value()) continue;
    auto const& chosen = plan->strategy(kJoin);
    CHECK(chosen.strategy == st::Strategy::kDefault);
    CHECK(chosen.declined.size() == 1 &&
          chosen.declined[0].strategy == st::Strategy::kKnnGroupBound);
    if (chosen.declined.size() == 1) {
      CHECK(std::strstr(chosen.declined[0].reason, c.reason) != nullptr);
    }
  }
}

}

// Stream contract (classify_stages, CPU only): the query side may stream;
// the target side is read whole by every query row, so it must be resident.
void stream_contract() {
  sb::StageProgramBuilder b;
  cugeo_geometry_cudf_program_desc const descriptor = build(b, q12_spec());
  auto const plan = accept("KNN group bound q12 stream contract", descriptor);
  if (!plan) return;
  CHECK(admit_stream(descriptor, *plan, nullptr).status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  CHECK(admit_stream(descriptor, *plan, sb::kTrip).status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  auto const target = admit_stream(descriptor, *plan, sb::kZone);
  report("KNN group bound q12 stream contract", "zone streamed", target);
  CHECK(target.status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  CHECK(target.message.find("the target side must be resident") != std::string::npos);
}

void knn_group_bound_plans() {
  admitted();
  stream_contract();
  declined();
}

}
