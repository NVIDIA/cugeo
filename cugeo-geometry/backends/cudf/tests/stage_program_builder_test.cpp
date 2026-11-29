// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// CPU-only acceptance of the stage-program builder (tests/stage_program_builder.hpp):
// every program it builds must pass native PV (validate_program_records), the
// L3 StagePlan validator, ProgramExecutionSchema and ProgramBindingSchema; a
// few programs outside the stage contract must fail StagePlan with
// CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.

#include "stage_program_builder_test_support.hpp"
#include "stage_plan/stage_qual_order.hpp"
#include "stage_unit_queries.hpp"
#include "fixtures/stage_oracle/stage_oracle.inc"
#include "scalar_qualification_program.hpp"

#include <limits>

namespace {

using namespace cugeo::geometry::cudf::test::stage_builder_test;

void unit_after_read() {
  sb::StageProgramBuilder b;
  auto const read = b.read("source", "rows", {{1, "id", sb::int64(false)}});
  auto const unit = b.unit();
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const parameter = b.project(unit, {b.literal(sb::int64(false), true, 7)},
      {{2, "v", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.constant_join(read, parameter));
  auto const plan = accept("Unit after Read", b.finish());
  if (!plan) return;
  auto const index = rel(*plan, unit);
  // contracts/unit.md: zero fields, no input, exactly one intermediate row.
  CHECK(plan->fields_of(index).empty());
  CHECK(plan->relations()[index].zero_or_one && plan->relations()[index].exactly_one);
  CHECK(plan->stages()[b.stage_of(unit)].inputs.empty());
  auto& operation = b.operations()[1];
  operation.reference_count = 1;
  CHECK(run([&] { st::StagePlan invalid(b.finish()); }).status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  operation.reference_count = 0;
  auto descriptor = b.finish();
  auto const row = descriptor.boundaries[b.stage_of(unit)].semantic_offset + 1;
  for (auto tag : {CUGEO_GEOMETRY_CUDF_ROW_PRESERVE, CUGEO_GEOMETRY_CUDF_ROW_SCALARIZE}) {
    b.semantics()[row].tag = tag;
    reject("Unit row identity", descriptor);
  }
  b.semantics()[row].tag = CUGEO_GEOMETRY_CUDF_ROW_UNIT;
  (void)accept("Unit row identity restored", descriptor);
  std::vector<cugeo_geometry_cudf_program_boundary> boundaries(descriptor.boundaries,
      descriptor.boundaries + descriptor.boundary_count);
  boundaries[b.stage_of(unit)].field_count = 1;
  descriptor.boundaries = boundaries.data();
  CHECK(run([&] { st::StagePlan invalid(descriptor); }).status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
  descriptor = b.finish();
  std::vector<cugeo_geometry_cudf_program_stage> stages(descriptor.stages, descriptor.stages + descriptor.stage_count);
  auto inputs = std::vector<std::uint32_t>{0};
  inputs.insert(inputs.end(), descriptor.stage_inputs, descriptor.stage_inputs + descriptor.stage_input_count);
  for (auto& stage : stages) ++stage.input_offset;
  stages[b.stage_of(unit)].input_offset = 0;
  stages[b.stage_of(unit)].input_count = 1;
  descriptor.stages = stages.data();
  descriptor.stage_inputs = inputs.data();
  descriptor.stage_input_count = inputs.size();
  CHECK(run([&] { st::StagePlan invalid(descriptor); }).status == CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE);
}

void unit_program_admission() {
  std::size_t compared = 0;
  for (auto const& expected : stage_oracle::kCases) {
    if (!std::string_view{expected.name}.starts_with("unit_")) continue;
    sb::StageProgramBuilder builder;
    sb::build_unit_case(builder, expected.name);
    (void)accept(expected.name, builder.finish());
    ++compared;
  }
  CHECK(compared != 0);
}

void scalar_provider_metadata() {
  for (int arm = 0; arm < 10; ++arm) {
    sb::StageProgramBuilder b;
    auto const source = b.read("scalar", "scalar_rows", {{40, "value", sb::boolean(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const scalar = b.scalarize(source, {41, "scalar", sb::boolean(true)});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const forwarded = b.project(scalar,
        {sb::not_(b, b.field_in(scalar, 41)), b.field_in(scalar, 41)},
        {{42, "computed", sb::boolean(true)}, {43, "identity", sb::boolean(true)}});
    auto const rows = b.read("rows", "rows_domain", {{1, "id", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const joined = arm % 2 ? b.constant_join(forwarded, rows) : b.constant_join(rows, forwarded);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const filtered = b.filter(joined, b.literal(sb::boolean(false), true, 1));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sorted = b.sort(filtered, {{b.field_in(filtered, 1), false, false}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    auto const top = b.top_k(sorted, {{b.field_in(sorted, 1), false, false}}, 3);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const limited = b.limit(top, 2);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_WINDOW, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const window = b.window(limited, {}, {},
        {{CUGEO_GEOMETRY_CUDF_WINDOW_ROW_NUMBER, {}, {44, "row_number", sb::int64(false)}}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const value = b.field_in(window, arm == 9 ? 42 : 43);
    auto const yes = arm == 0 ? value : b.literal(sb::boolean(true), true, 1);
    auto expression = value;
    if (arm == 1) expression = sb::and_(b, value, yes);
    if (arm == 2) expression = sb::or_(b, value, yes);
    if (arm == 3 || arm == 8 || arm == 9) {
      expression = sb::and_(b, yes, arm == 8 ? sb::not_(b, value) : value);
    }
    if (arm == 4) expression = sb::or_(b, yes, value);
    if (arm >= 5 && arm <= 7) {
      expression = b.call("core:case_when", "searched_value",
          {arm == 5 ? value : yes, arm == 6 ? value : yes, arm == 7 ? value : yes},
          sb::boolean(true));
    }
    auto const output = b.project(window, {expression, b.field_in(window, 43)},
        {{45, "guarded", sb::boolean(true)}, {46, "mandatory", sb::boolean(true)}});
    b.result(output);
    auto const plan = accept("ScalarProvider forwarding and guarded occurrence", b.finish());
    if (!plan) continue;
    auto const provider_stage = plan->relations()[rel(*plan, scalar)].stage;
    CHECK(plan->scalar_provider(rel(*plan, source), 0).stage == st::kNone);
    CHECK(plan->scalar_provider(rel(*plan, forwarded), 0).stage == st::kNone);
    for (auto id : {scalar, forwarded, joined, filtered, sorted, top, limited, window}) {
      auto const index = rel(*plan, id);
      auto const fields = plan->fields_of(index);
      for (std::size_t i = 0; i < fields.size(); ++i) {
        auto const provider = plan->scalar_provider(index, i);
        auto const identity = fields[i].id == 41 || fields[i].id == 43;
        CHECK(provider.stage == (identity ? provider_stage : st::kNone));
        CHECK(provider.ordinal == (identity ? 0 : st::kNone));
      }
    }
    CHECK(plan->conditional_scalar(provider_stage) == (arm >= 1 && arm != 5 && arm != 9));
    CHECK(plan->scalar_provider(plan->relations().size() - 1, 1).stage == provider_stage);
    CHECK(run([&] { (void)plan->scalar_provider(rel(*plan, scalar), 1); }).status == CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE);
  }
}

void scalar_qualification_history() {
  namespace sq = cugeo::geometry::cudf::test::scalar_qualification;
  for (auto const rewindable : {false, true}) {
    sb::StageProgramBuilder b;
    auto const rows = sq::build(b);
    auto const plan = accept("resident scalar qualification", b.finish());
    if (!plan) continue;
    cugeo::geometry::cudf::detail::ProgramBindingSchema schema(std::pmr::get_default_resource(), b.finish());
    auto const classification = st::classify_stages(*plan, schema, std::array<std::size_t, 1>{0},
                                                   rewindable, {});
    // stage_roles.hpp: a resident scalar does not change a Read's stream delivery.
    CHECK(classification.roles[b.stage_of(rows)] == st::StageRole::kStreamed);
    CHECK(std::none_of(classification.collected.begin(), classification.collected.end(),
                       [](bool collected) { return collected; }));
  }
  sb::StageProgramBuilder b;
  auto const rows = b.read(sq::kInput, sq::kDomain, sq::fields());
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  auto const count = b.aggregate(rows, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                {{1510, "n", sb::int64(false)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const guard = b.filter(count, sb::compare(b, "core:less_than", "int64",
      {b.literal(sb::int64(false), true, 0), b.field_in(count, 1510)}));
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  auto const first = b.top_k(rows, {{b.field_in(rows, sq::kId), false, false}}, 1);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
  auto const value = b.project(first, {b.field_in(first, sq::kValue)},
                               {{sq::kValue, "value", sb::float64(true)}});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
  auto const scalar = b.scalarize(value, {sq::kScalar, "scalar", sb::float64(true)});
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  auto const joined = b.constant_join(guard, scalar);
  b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
  b.result(b.filter(joined, sb::compare(b, "core:less_than", "float64",
      {b.field_in(joined, sq::kScalar),
       b.literal(sb::float64(false), true, sb::float_bits(6.25))})));
  auto const plan = accept("scalar needing stream history", b.finish());
  if (!plan) return;
  cugeo::geometry::cudf::detail::ProgramBindingSchema schema(std::pmr::get_default_resource(), b.finish());
  auto const classification = st::classify_stages(*plan, schema, std::array<std::size_t, 1>{0},
                                                 false, {});
  // materialization.md: conditional inputs needing EOF retain forward-only Read history.
  CHECK(classification.collected[b.stage_of(rows)]);
}

void q1() {
  sb::StageProgramBuilder b;
  auto const r = sb::build_q1_generic(b, {"POINT (3 4)", 2.5, 7});
  auto const plan = accept("P1 q1_generic", b.finish());
  if (!plan) return;
  CHECK(plan->stages().size() == 5);
  auto const read = rel(*plan, r.read);
  CHECK(plan->read_field_decoded(read, 1));
  CHECK(plan->decode_occurrences(read, 1).size() == 2);
  CHECK(!plan->read_field_decoded(read, 0));
  CHECK(plan->relations()[rel(*plan, r.top_k)].limit == 7);
  CHECK(plan->result_input() == rel(*plan, r.top_k));
}

void q2() {
  for (bool constant_left : {false, true}) {
    sb::StageProgramBuilder b;
    auto const r = sb::build_q2_generic(b, {"Z1", "spatial:intersects", constant_left});
    auto const plan = accept(constant_left ? "P2 q2_generic (R,P)" : "P2 q2_generic", b.finish());
    if (!plan) continue;
    CHECK(plan->read_field_decoded(rel(*plan, r.zone_read), 2));
    CHECK(plan->read_field_decoded(rel(*plan, r.trip_read), 1));
    auto const& scalar = plan->relations()[rel(*plan, r.scalar)];
    CHECK(scalar.zero_or_one && scalar.exactly_one);
    auto const& join = plan->relations()[rel(*plan, r.join)];
    CHECK(join.right_constant && !join.zero_or_one);
    CHECK(plan->relations()[rel(*plan, r.count)].exactly_one);
    auto const join_stage = b.stage_of(r.join);
    CHECK(plan->stages()[join_stage].inputs.size() == 2);
    CHECK(has_input(*plan, join_stage, b.stage_of(r.trip_read)));
    CHECK(has_input(*plan, join_stage, b.stage_of(r.scalar)));
  }
  for (char const* predicate : {"spatial:contains", "spatial:within", "spatial:covers",
                                "spatial:covered_by"}) {
    sb::StageProgramBuilder b;
    (void)sb::build_q2_generic(b, {"Z9", predicate, false});
    (void)accept(predicate, b.finish());
  }
}

void q3() {
  sb::StageProgramBuilder b;
  auto const r = sb::build_q3_generic(b);
  auto const plan = accept("P3 q3_generic", b.finish());
  if (!plan) return;
  CHECK(plan->read_field_decoded(rel(*plan, r.read), 0));
  auto const& aggregate = plan->relations()[rel(*plan, r.aggregate)];
  CHECK(aggregate.item_count == 1 && aggregate.aggregate_count == 6);
  std::vector<st::AggregateKind> kinds;
  for (std::size_t i = 0; i < aggregate.aggregate_count; ++i) {
    kinds.push_back(plan->aggregates()[aggregate.first_aggregate + i].kind);
  }
  CHECK((kinds == std::vector<st::AggregateKind>{
                      st::AggregateKind::kCountRows, st::AggregateKind::kAverage,
                      st::AggregateKind::kAverage, st::AggregateKind::kSum,
                      st::AggregateKind::kMin, st::AggregateKind::kMax}));
  CHECK(!aggregate.exactly_one);
}

void q4() {
  {
    sb::StageProgramBuilder b;
    auto const r = sb::build_q4_sums(b);
    auto const plan = accept("P4 sums", b.finish());
    if (plan) {
      auto const& aggregate = plan->relations()[rel(*plan, r.aggregate)];
      CHECK(aggregate.aggregate_count == 5);
      auto const result = plan->fields_of(plan->relations().size() - 1);
      CHECK(result.size() == 6);
      if (result.size() == 6) {
        CHECK(result[2].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && result[2].type.precision == 38);
        CHECK(result[3].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && result[3].type.scale == 2);
        CHECK(result[1].type.logical == CUGEO_GEOMETRY_CUDF_TYPE_INT64);
      }
    }
  }
  sb::StageProgramBuilder numeric;
  (void)sb::build_q4_sums(numeric, {true});
  reject("P4 sums (NUMERIC result)", numeric.finish(), CUGEO_GEOMETRY_CUDF_SUCCESS, "boundary field contract");
}

void q5() {
  sb::StageProgramBuilder b;
  auto const r = sb::build_q5_comparisons(b);
  auto const plan = accept("P5 comparisons", b.finish());
  if (!plan) return;
  auto const& filter = plan->relations()[rel(*plan, r.filter)];
  auto const& condition = plan->expressions()[filter.condition];
  CHECK(condition.kind == st::ExprKind::kCall && condition.call == st::Call::kAnd);
  sb::StageProgramBuilder without_null;
  sb::Q5Params params;
  params.null_list_item = false;
  (void)sb::build_q5_comparisons(without_null, params);
  (void)accept("P5 comparisons (no NULL)", without_null.finish());
}

void q6() {
  for (std::uint64_t limit : {std::uint64_t{2}, std::uint64_t{0}}) {
    sb::StageProgramBuilder b;
    auto const r = sb::build_q6_sort_limit(b, {limit});
    auto const plan = accept(limit == 0 ? "P6 sort_limit 0" : "P6 sort_limit 2", b.finish());
    if (!plan) continue;
    auto const& sort = plan->relations()[rel(*plan, r.sort)];
    CHECK(sort.item_count == 2);
    CHECK(plan->sort_keys()[sort.first_item].descending &&
          plan->sort_keys()[sort.first_item].nulls_first);
    CHECK(!plan->sort_keys()[sort.first_item + 1].descending &&
          !plan->sort_keys()[sort.first_item + 1].nulls_first);
    CHECK(plan->relations()[rel(*plan, r.limit)].limit == limit);
  }
}

void q7() {
  sb::StageProgramBuilder b;
  auto const r = sb::build_q7_zero_or_one(b);
  auto const plan = accept("P7 zero_or_one", b.finish());
  if (!plan) return;
  auto const& relations = plan->relations();
  CHECK(relations[rel(*plan, r.first)].zero_or_one);
  CHECK(!relations[rel(*plan, r.first)].exactly_one);
  CHECK(relations[rel(*plan, r.first_tip)].zero_or_one);
  CHECK(relations[rel(*plan, r.scalar)].exactly_one);
  CHECK(relations[rel(*plan, r.empty)].zero_or_one);
  CHECK(!relations[rel(*plan, r.join)].zero_or_one);
  CHECK(relations[rel(*plan, r.join)].right_constant);
  CHECK(relations[rel(*plan, r.aggregate)].exactly_one);
  CHECK(relations[rel(*plan, r.final_join)].exactly_one);
  CHECK(!relations[rel(*plan, r.trip_read)].zero_or_one);
}

void q8() {
  sb::StageProgramBuilder b;
  auto const r = sb::build_q8_shared(b);
  auto const plan = accept("P8 shared", b.finish());
  if (!plan) return;
  auto const scalar_stage = b.stage_of(r.scalar);
  auto const trip_stage = b.stage_of(r.trip_read);
  for (auto const join : {r.pickup_join, r.dropoff_join}) {
    CHECK(has_input(*plan, b.stage_of(join), scalar_stage));
    CHECK(has_input(*plan, b.stage_of(join), trip_stage));
  }
  auto const trip = rel(*plan, r.trip_read);
  CHECK(plan->read_field_decoded(trip, 1));
  CHECK(plan->read_field_decoded(trip, 2));
  CHECK(plan->decode_occurrences(trip, 1).size() == 1);
  CHECK(plan->decode_occurrences(trip, 2).size() == 1);
  CHECK(plan->read_field_decoded(rel(*plan, r.zone_read), 2));
  CHECK(plan->relations()[rel(*plan, r.final_join)].exactly_one);
}

void q9() {
  sb::StageProgramBuilder b;
  auto const r = sb::build_q9_renumbered(b);
  auto const plan = accept("P9 renumbered", b.finish());
  if (!plan) return;
  auto const read = rel(*plan, r.read);
  CHECK(plan->read_field_decoded(read, 0));
  CHECK(plan->read_field_decoded(read, 1));
  CHECK(decodes(*plan, read, 0) == std::vector<std::uint64_t>{r.pickup_decode});
  CHECK(decodes(*plan, read, 1) == std::vector<std::uint64_t>{r.dropoff_decode});
  CHECK(!plan->read_field_decoded(read, 2));
}

// AGGREGATE -> FILTER -> PROJECT over a decoded Point: the AGGREGATE's
// VALUE terms naming each ST_ConvexHull of its collection admit its
// hull-members strategy; native admission records every such read, and a
// read without its term declines to DEFAULT.
void hull_member_plans() {
  // `terms`: how many of the Project's ST_ConvexHull calls get a VALUE term.
  auto const build = [](sb::StageProgramBuilder& b, bool twice, std::size_t terms) {
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kVendor, sb::trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const point =
        sb::geom_from_wkb(b, b.field_in(read, sb::trip::kPickupWkb), sb::kPointFamily);
    auto collected = b.occurrence_type(point);
    collected.nullable = true;
    auto const grouped = b.aggregate(
        read, {b.field_in(read, sb::trip::kVendor)},
        {{sb::AggKind::COLLECT, point, collected}, {sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
        {{40, "vendor", sb::text(true)}, {41, "points", collected}, {42, "rows", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(grouped, sb::compare(b, "core:less_than", "int64",
                                                    {b.literal(sb::int64(false), true, 1),
                                                     b.field_in(grouped, 42)}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    std::uint64_t hulls[2]{};
    std::vector<std::uint64_t> items{b.field_in(kept, 40),
                                     sb::hull_area(b, b.field_in(kept, 41), &hulls[0])};
    std::vector<sb::FieldSpec> outputs{{50, "vendor", sb::text(true)},
                                       {51, "area", sb::float64(true)}};
    if (twice) {
      items.push_back(sb::hull_area(b, b.field_in(kept, 41), &hulls[1]));
      outputs.push_back({52, "area2", sb::float64(true)});
    }
    for (std::size_t i = 0; i < terms; ++i) b.demand(CUGEO_GEOMETRY_CUDF_DEMAND_VALUE, grouped, hulls[i]);
    b.result(b.project(kept, items, outputs));
  };
  auto const check = [](char const* name, sb::StageProgramBuilder& b, st::Strategy want,
                        std::size_t reads) {
    auto const plan = accept(name, b.finish());
    CHECK(plan.has_value());
    if (!plan.has_value()) return;
    CHECK(plan->stages()[1].implementation == CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE);
    CHECK(plan->strategy(1).strategy == want);
    auto const& aggregate = plan->relations()[plan->stages()[1].output()];
    CHECK(plan->aggregates()[aggregate.first_aggregate].hull_reads.size() == reads);
  };
  {
    sb::StageProgramBuilder b;
    build(b, false, 1);
    check("hull members", b, st::Strategy::kHullMembers, 1);
  }
  {
    sb::StageProgramBuilder b;
    build(b, true, 2);
    check("hull area read twice", b, st::Strategy::kHullMembers, 2);
  }
  {
    // The forced-generic differential's DEFAULT choice: the row that admits
    // the stage declines instead.
    sb::StageProgramBuilder b;
    build(b, false, 1);
    st::StagePlan const forced(b.finish(), st::StrategyChoice::kDefault);
    auto const& chosen = forced.strategy(1);
    CHECK(chosen.strategy == st::Strategy::kDefault);
    CHECK(chosen.declined.size() == 1 && chosen.declined[0].strategy == st::Strategy::kHullMembers);
  }
  {
    sb::StageProgramBuilder b;
    build(b, true, 1);
    check("one of two hull reads without its term", b, st::Strategy::kDefault, 2);
  }
  {
    sb::StageProgramBuilder b;
    build(b, false, 0);
    check("hull read without a term", b, st::Strategy::kDefault, 1);
  }
}

// Generic collection readers share member-preserving state. Only exclusively
// envelope readers permit the bounds strategy.
void collected_bounds_readers() {
  enum class Reader { envelope, shared_call, shared_root, two_fields };
  for (auto const reader : {Reader::envelope, Reader::shared_call, Reader::shared_root,
                            Reader::two_fields}) {
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const point =
        sb::geom_from_wkb(b, b.field_in(read, sb::trip::kPickupWkb), sb::kPointFamily);
    auto collected = b.occurrence_type(point);
    collected.nullable = true;
    auto const grouped = b.aggregate(read, {}, {{sb::AggKind::COLLECT, point, collected}},
                                     {{40, "points", collected}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const field = b.field_in(grouped, 40);
    auto const envelope = b.call("spatial:envelope", "planar_geometry", {field}, collected);
    std::vector<std::uint64_t> items{envelope};
    switch (reader) {
      case Reader::envelope: break;
      case Reader::shared_call:
        items.push_back(b.call("spatial:as_text", "geometry", {field}, sb::text(true)));
        break;
      case Reader::shared_root: items.push_back(field); break;
      case Reader::two_fields:
        items.push_back(
            b.call("spatial:envelope", "planar_geometry", {b.field_in(grouped, 40)}, collected));
        break;
    }
    std::vector<sb::FieldSpec> outputs;
    for (std::size_t i = 0; i < items.size(); ++i) {
      outputs.push_back({static_cast<std::uint32_t>(50 + i), "g" + std::to_string(i),
                         b.occurrence_type(items[i])});
    }
    b.result(b.project(grouped, items, outputs));
    CHECK(accept("collected FIELD with arbitrary readers", b.finish()).has_value());
  }
}

void negatives() {
  {
    // A Float64 AVG: TOLERANCE_FLOAT8 and ORDERED_FLOAT8 records are both
    // the generic AGGREGATE's; ORDERED folds in input order.
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const averaged = b.aggregate(
        read, {}, {{sb::AggKind::AVG, b.field_in(read, sb::trip::kTip), sb::float64(true)}},
        {{40, "avg_tip", sb::float64(true)}});
    b.result(averaged);
    auto const descriptor = b.finish();
    (void)accept("N0 tolerance Float8 AVG", descriptor);
    Hostile ordered{descriptor};
    std::size_t averages = 0;
    for (auto& record : ordered.semantics) {
      if (record.kind != CUGEO_GEOMETRY_CUDF_RECORD_AVERAGE) continue;
      CHECK(record.arguments[3] == CUGEO_GEOMETRY_CUDF_AVERAGE_TOLERANCE_FLOAT8);
      record.arguments[3] = CUGEO_GEOMETRY_CUDF_AVERAGE_ORDERED_FLOAT8;
      ++averages;
    }
    CHECK(averages == 1);
    auto const plan = accept("N0 ordered Float8 AVG", ordered.descriptor);
    CHECK(plan.has_value() && plan->aggregates().size() == 1 && plan->aggregates()[0].ordered);
  }
  hull_member_plans();
  collected_bounds_readers();
  {
    // FIELD 99 is not in the filter's input relation.
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const filtered = b.filter(read, sb::is_null(b, b.field(99, sb::int64(true))));
    b.result(filtered);
    reject("N1 field not in relation", b.finish());
  }
  {
    // Scalarize over a two-field input (PV already rejects the value shape).
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SCALARIZE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const scalar = b.scalarize(read, {40, "scalar_id", sb::int64(true)});
    b.result(scalar);
    reject("N2 scalarize two fields", b.finish(), std::nullopt);
  }
  {
    // A condition built in one FILTER stage consumed by a later FILTER stage.
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const condition = sb::is_null(b, b.field_in(read, sb::trip::kTip));
    auto const first = b.filter(read, condition);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const second = b.filter(first, condition);
    b.result(second);
    reject("N3 cross-stage occurrence", b.finish());
  }
  {
    // core:in_list is SQL three-valued (a NULL item makes a miss NULL, a
    // match TRUE); a canonical strict null contract is refused.
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kId, sb::trip::kVendor}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.filter(read, sb::compare(b, "core:in_list", "text_binary",
                                        {b.field_in(read, sb::trip::kVendor),
                                         b.literal_text("a"), b.literal_text("", false)})));
    auto const& descriptor = b.finish();
    accept("in_list three-valued", descriptor);
    Hostile h{descriptor};
    auto& capability = h.semantics[h.operations[h.op("core:in_list")].semantic_offset];
    CHECK(capability.arguments[4] == CUGEO_GEOMETRY_CUDF_NULL_SQL_THREE_VALUED);
    capability.arguments[4] = CUGEO_GEOMETRY_CUDF_NULL_CANONICAL_STRICT;
    auto const pv = run([&] {
      (void)cugeo::geometry::cudf::detail::validate_program_records(h.descriptor,
                                                           std::pmr::get_default_resource());
    });
    report("in_list canonical strict", "validate_program_records", pv);
    CHECK(pv.status == CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
    CHECK(pv.message.find("null contract") != std::string::npos);
  }
  auto const not_less = [](sb::StageProgramBuilder& b) {
    auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const less = sb::compare(b, "core:less_than", "int64",
                                  {b.field_in(read, sb::trip::kId),
                                   b.literal(sb::int64(false), true, 0)});
    b.result(b.filter(read, sb::not_(b, less)));
  };
  {
    // M2: less_than's first operand is re-pointed at NOT's occurrence (a
    // cycle), and 100000 unconsumed literals pad the descriptor. The old
    // depth bound (operation_count) recursed ~100000 frames deep before
    // failing; the iterative check refuses it before any recursion.
    sb::StageProgramBuilder b;
    not_less(b);
    Hostile h{b.finish()};
    auto const less = h.op("core:less_than");
    auto const negation = h.op("core:not");
    h.references[h.operations[less].reference_offset].id = h.operations[negation].subject_id;
    std::optional<std::size_t> literal;
    for (std::size_t i = 0; i < h.operations.size(); ++i) {
      if (h.operations[i].operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL) literal = i;
    }
    CHECK(literal.has_value());
    // The padding goes at the end of the FILTER stage (the cycle's stage),
    // in PV's canonical layout, so PV (which skips topology for stage
    // programs) accepts the descriptor and only StagePlan can refuse it.
    h.pad_stage(literal.value_or(0), 100000, std::uint64_t{1} << 40);
    reject("N4 expression cycle", h.descriptor, CUGEO_GEOMETRY_CUDF_SUCCESS, "expression cycle");
  }
  {
    // M2: nesting deeper than the evaluator's bound is refused (25), one
    // level less is accepted.
    for (int const depth : {510, 511}) {
      sb::StageProgramBuilder b;
      auto const read = b.read(sb::kTrip, sb::kTripRows,
                               sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      // is_null(field) is two levels; each NOT adds one.
      auto condition = sb::is_null(b, b.field_in(read, sb::trip::kTip));
      for (int i = 0; i < depth; ++i) condition = sb::not_(b, condition);
      b.result(b.filter(read, condition));
      if (depth == 510) {
        auto const staged = run([&] { st::StagePlan plan(b.finish()); });
        report("N5 nesting 512", "StagePlan", staged);
        CHECK(staged.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
      } else {
        reject("N5 nesting 513", b.finish(), std::nullopt, "expression nesting is deeper");
      }
    }
  }
  {
    // M1: a TopK key that reuses the Project's constant FIELD occurrence
    // (field 300, zero-or-one id): the occurrence lives in the PROJECT stage,
    // not in the TOP_K stage that reads it.
    sb::StageProgramBuilder b;
    auto const first_read = b.read(sb::kTrip, sb::kTripRows,
                                   sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
    auto const first = b.limit(first_read, 1);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
    auto const q_point = sb::geom_from_wkb(b, b.field_in(first, sb::trip::kPickupWkb),
                                           sb::kPointFamily);
    auto const q = b.project(first, {q_point, b.field_in(first, sb::trip::kId)},
                             {{299, "q", b.occurrence_type(q_point)},
                              {300, "q_id", sb::int64(false)}});
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const join = b.constant_join(read, q);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const pickup = [&] {
      return sb::geom_from_wkb(b, b.field_in(join, sb::trip::kPickupWkb), sb::kPointFamily);
    };
    auto const filter = b.filter(
        join, sb::dwithin(b, pickup(), b.field_in(join, 299),
                          b.literal(sb::float64(false), true, sb::float_bits(3.0))));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const shared = b.field_in(join, 300);
    auto const project = b.project(
        filter,
        {b.field_in(join, sb::trip::kId), sb::distance(b, pickup(), b.field_in(join, 299)),
         shared},
        {{301, "id", sb::int64(false)}, {302, "distance", sb::float64(true)},
         {303, "q_id", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(project, {{shared, false, false}}, 5));
    reject("N6 shared constant key", b.finish(), std::nullopt,
           "an expression must live in its consumer's stage");
  }
  {
    // A stage whose output nothing consumes.
    sb::StageProgramBuilder b;
    (void)b.read(sb::kZone, sb::kZoneRows, sb::zone_fields({sb::zone::kZoneId}));
    auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId}));
    b.result(read);
    reject("N7 unconsumed stage", b.finish(), std::nullopt, "never consumed");
  }
  {
    // N9: an expression DAG whose expanded tree is exponential. Within a
    // relation an occurrence may be shared, so AND(e_k, e_k) nested k deep is
    // k + 2 operations, but the evaluator walks 3 * 2^k - 1 nodes. k = 14
    // (49151 nodes) is accepted; k = 15 (98303) and k = 100 (saturating)
    // are refused before any build or evaluation.
    for (int const depth : {14, 15, 100}) {
      sb::StageProgramBuilder b;
      auto const read = b.read(sb::kTrip, sb::kTripRows,
                               sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto condition = sb::is_null(b, b.field_in(read, sb::trip::kTip));
      for (int i = 0; i < depth; ++i) condition = sb::and_(b, condition, condition);
      b.result(b.filter(read, condition));
      if (depth == 14) {
        auto const staged = run([&] { st::StagePlan plan(b.finish()); });
        report("N9 expanded 49151", "StagePlan", staged);
        CHECK(staged.status == CUGEO_GEOMETRY_CUDF_SUCCESS);
      } else {
        reject(depth == 15 ? "N9 expanded 98303" : "N9 expanded 2^100", b.finish(),
               std::nullopt, "expanded expression tree is larger than 65536");
      }
    }
    // Each root is within the bound, but the program's sum is not: two
    // projection items of 49151 nodes each.
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const tree = [&](std::uint32_t field) {
      auto value = sb::is_null(b, b.field_in(read, field));
      for (int i = 0; i < 14; ++i) value = sb::and_(b, value, value);
      return value;
    };
    b.result(b.project(read, {tree(sb::trip::kTip), tree(sb::trip::kId)},
                       {{301, "a", sb::boolean(false)}, {302, "b", sb::boolean(false)}}));
    reject("N9 expanded total 98302", b.finish(), std::nullopt,
           "expanded expression trees are larger than 65536 nodes in total");
  }
  for (bool const top_k : {false, true}) {
    // LIMIT / TopK counts of 2^63 or more are not SQL bigints.
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId}));
    b.begin_stage(top_k ? CUGEO_GEOMETRY_CUDF_IMPL_TOP_K : CUGEO_GEOMETRY_CUDF_IMPL_LIMIT,
                  top_k ? CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K : CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const huge = std::uint64_t{1} << 63;
    b.result(top_k ? b.top_k(read, {{b.field_in(read, sb::trip::kId), false, false}}, huge)
                   : b.limit(read, huge));
    reject(top_k ? "N8 TopK 2^63" : "N8 LIMIT 2^63", b.finish(), std::nullopt, "2^63");
  }
}

// Two Reads of trip: the first decodes pickup_wkb, the second maps it too
// and either forwards it through a Project item nothing reads or tests it
// for NULL (`second`), then joins the first as its zero-or-one side.
void second_read_forms() {
  enum class Second { forwarded, null_tested };
  for (auto const second : {Second::forwarded, Second::null_tested}) {
    sb::StageProgramBuilder b;
    auto const decoded =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const x = sb::st_x(b, sb::geom_from_wkb(b, b.field_in(decoded, sb::trip::kPickupWkb),
                                                 sb::kPointFamily));
    auto const project = b.project(decoded, {b.field_in(decoded, sb::trip::kId), x},
                                   {{190, "id", sb::int64(false)}, {191, "x", sb::float64(true)}});
    auto const other = b.read(sb::kTrip, sb::kTripRows,
                              {{200, "pickup_wkb", sb::binary(true), sb::trip::kPickupWkb}});
    auto rows = other;
    if (second == Second::forwarded) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      rows = b.project(other, {b.field_in(other, 200)}, {{201, "fp", sb::binary(true)}});
    } else {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      rows = b.filter(other, sb::is_null(b, b.field_in(other, 200)));
    }
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ZERO_OR_ONE);
    auto const first = b.limit(rows, 1);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const join = b.constant_join(project, first);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(join, {b.field_in(join, 190), b.field_in(join, 191)},
                       {{192, "id", sb::int64(false)}, {193, "x", sb::float64(true)}}));
    auto const forwarded = second == Second::forwarded;
    auto const plan = accept(forwarded ? "R1 unread forwarded field" : "R2 null-tested field",
                             b.finish());
    if (!plan) continue;
    auto const first_read = rel(*plan, decoded);
    auto const second_read = rel(*plan, other);
    CHECK(plan->read_field_decoded(first_read, 1));
    if (forwarded) {
      // Nothing reads the forwarded field, so the second Read leaves it
      // unread instead of demanding its raw WKB.
      CHECK(!plan->field_live(second_read, 0));
      CHECK(!plan->field_live(rel(*plan, rows), 0));
      CHECK(!plan->read_field_decoded(second_read, 0));
    } else {
      // Tested for NULL only: bound to the first Read's decode.
      CHECK(plan->field_live(second_read, 0));
      CHECK(plan->read_field_decoded(second_read, 0));
      auto const want = plan->decode_occurrences(first_read, 1);
      auto const got = plan->decode_occurrences(second_read, 0);
      CHECK(std::equal(want.begin(), want.end(), got.begin(), got.end()));
    }
  }
  {
    // Tested for NULL by a Read whose input no other Read decodes: raw.
    sb::StageProgramBuilder b;
    auto const read =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const rows = b.filter(read, sb::is_null(b, b.field_in(read, sb::trip::kPickupWkb)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(rows, {b.field_in(rows, sb::trip::kId)}, {{194, "id", sb::int64(false)}}));
    auto const plan = accept("R3 null-tested, never decoded", b.finish());
    if (plan) {
      CHECK(plan->field_live(rel(*plan, read), 1));
      CHECK(!plan->read_field_decoded(rel(*plan, read), 1));
    }
  }
}

// A Binary Read field whose every geom_from_wkb is consumed only by
// ST_IsEmpty is emptiness-only (bound to its WKB where the input carries
// it), whether or not it is also published raw; one other consumer of a
// decode makes it an ordinary decoded field.
void emptiness_only_reads() {
  enum class Use { emptiness, published, decoded_too };
  for (auto const use : {Use::emptiness, Use::published, Use::decoded_too}) {
    sb::StageProgramBuilder b;
    auto const read =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    auto const decode = [&](std::uint64_t relation) {
      return sb::geom_from_wkb(b, b.field_in(relation, sb::trip::kPickupWkb), sb::kPointFamily);
    };
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const rows = b.filter(read, sb::not_(b, sb::is_empty(b, decode(read))));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const empty = sb::is_empty(b, decode(rows));
    std::vector<std::uint64_t> items{b.field_in(rows, sb::trip::kId), empty};
    std::vector<sb::FieldSpec> outputs{{194, "id", sb::int64(false)},
                                       {195, "empty", b.occurrence_type(empty)}};
    if (use == Use::published) {
      items.push_back(b.field_in(rows, sb::trip::kPickupWkb));
      outputs.push_back({196, "wkb", sb::binary(true)});
    } else if (use == Use::decoded_too) {
      auto const x = sb::st_x(b, decode(rows));
      items.push_back(x);
      outputs.push_back({196, "x", sb::float64(true)});
    }
    b.result(b.project(rows, items, outputs));
    auto const plan = accept(use == Use::emptiness   ? "E1 emptiness-only field"
                             : use == Use::published ? "E2 emptiness-only, published raw"
                                                     : "E3 emptiness and ST_X",
                             b.finish());
    if (!plan) continue;
    auto const field = rel(*plan, read);
    CHECK(plan->decode_occurrences(field, 1).size() == (use == Use::decoded_too ? 3u : 2u));
    CHECK(plan->read_field_emptiness(field, 1) == (use != Use::decoded_too));
    CHECK(plan->read_field_decoded(field, 1) == (use == Use::decoded_too));
    CHECK(plan->read_field_raw(field, 1) == (use == Use::published));
    CHECK(!plan->read_field_emptiness(field, 0));
  }
}

// A LIMIT over a relation with no fields is admitted by validation, StagePlan
// and the resident and streamed input checks, with its count and no output
// field in the plan; the GPU live tests execute it.
void limit_without_fields() {
  for (std::uint64_t const count : {std::uint64_t{0}, std::uint64_t{3}, std::uint64_t{1} << 40}) {
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const limited = b.limit(read, count);
    b.result(limited);
    auto const descriptor = b.finish();
    auto const plan = accept("L1 LIMIT over no fields", descriptor);
    if (!plan) continue;
    auto const& relation = plan->relations()[rel(*plan, limited)];
    CHECK(relation.limit == count && relation.field_count == 0);
    CHECK(admit_stream(descriptor, *plan, nullptr).status == CUGEO_GEOMETRY_CUDF_SUCCESS);
    CHECK(admit_stream(descriptor, *plan, sb::kTrip).status == CUGEO_GEOMETRY_CUDF_SUCCESS);
  }
}

// contracts/expressions.md: DWithin with equal known labels and a nonnegative
// literal radius cannot cause a row error. Raising descendants retain their
// classification independently of the enclosing call's own checks.
void spatial_qual_errors() {
  enum class Labels { absent, equal, mixed, unknown, missing };
  struct Radius {
    double value;
    bool valid;
  };
  auto const infinity = std::numeric_limits<double>::infinity();
  std::size_t admitted = 0;
  for (auto labels : {Labels::absent, Labels::equal, Labels::mixed,
                     Labels::unknown, Labels::missing}) {
    for (auto radius : {Radius{0.25, true}, Radius{-0.25, true}, Radius{-0.0, true},
                        Radius{infinity, true}, Radius{-infinity, true},
                        Radius{std::numeric_limits<double>::quiet_NaN(), true},
                        Radius{0.0, false}}) {
      sb::StageProgramBuilder b;
      auto left_type = sb::geometry(sb::kPointFamily, true);
      auto right_type = left_type;
      if (labels == Labels::equal) left_type.srid = right_type.srid = 4326;
      if (labels == Labels::mixed) right_type.srid = 4326;
      if (labels == Labels::unknown) left_type.unknown_crs = true;
      auto const read = b.read("values", "rows", {{1, "left", left_type},
          {2, "right", right_type}, {3, "denominator", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const left = b.field_in(read, 1);
      auto const right = b.field_in(read, 2);
      auto const tolerance = b.literal(sb::float64(!radius.valid), radius.valid,
                                       std::bit_cast<std::uint64_t>(radius.value));
      std::vector<std::uint64_t> spatial;
      spatial.push_back(sb::distance(b, left, right));
      for (auto const* name : {"spatial:intersects", "spatial:contains", "spatial:within",
                               "spatial:covers", "spatial:covered_by", "spatial:touches"}) {
        spatial.push_back(sb::spatial_predicate(b, name, left, right));
      }
      auto const guard = sb::dwithin(b, left, right, tolerance);
      spatial.push_back(guard);
      auto const zero = b.literal(sb::float64(false), true, 0);
      auto const one = b.literal(sb::float64(false), true, std::bit_cast<std::uint64_t>(1.0));
      auto const divide = b.call("core:divide", "float64_checked",
                                 {one, b.field_in(read, 3)}, sb::float64(true));
      auto const raising = sb::compare(b, "core:less_than", "float64", {zero, divide});
      auto const cheap = sb::is_null(b, b.field_in(read, 3));
      auto const overlay = b.call("spatial:intersection", "geometry_geometry",
                                   {left, right}, left_type);
      auto const descendant = sb::dwithin(b, overlay, right, tolerance);
      auto const chosen = b.call("core:case_when", "searched_float64",
                                  {guard, divide, zero}, sb::float64(true));
      auto const nested = sb::compare(b, "core:less_than", "float64", {zero, chosen});
      auto const both = sb::and_(b, guard, raising);
      auto const either = sb::or_(b, guard, raising);
      std::vector<std::uint64_t> items = spatial;
      items.insert(items.end(), {descendant, nested, both, either, cheap});
      std::vector<sb::FieldSpec> outputs;
      for (std::size_t i = 0; i < items.size(); ++i) {
        outputs.push_back({static_cast<std::uint32_t>(100 + i), std::to_string(i),
                           b.occurrence_type(items[i])});
      }
      b.result(b.project(read, items, outputs));
      Hostile descriptor(b.finish());
      if (labels == Labels::missing) {
        for (auto& record : descriptor.semantics) {
          if ((record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_INPUT ||
               record.kind == CUGEO_GEOMETRY_CUDF_RECORD_VALUE_OUTPUT) &&
              record.arguments[1] == CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY) {
            record.geometry_family_mask = 0;
            record.geometry_srid = 0;
            record.geometry_flags = 0;
          }
        }
      }
      auto const plan = accept("spatial qual labels/radius", descriptor.descriptor);
      if (!plan) continue;
      ++admitted;
      auto const index = [&](std::uint64_t occurrence) {
        auto const expressions = plan->expressions();
        auto const found = std::find_if(expressions.begin(), expressions.end(),
            [&](auto const& expression) { return expression.occurrence == occurrence; });
        CHECK(found != expressions.end());
        return found == expressions.end() ? std::size_t{0}
                                          : static_cast<std::size_t>(found - expressions.begin());
      };
      bool const label_error = labels != Labels::absent && labels != Labels::equal;
      CHECK(st::can_raise(*plan, index(spatial.front()), {}) == label_error);
      for (auto occurrence : std::span{spatial}.subspan(1, spatial.size() - 2)) {
        CHECK(st::can_raise(*plan, index(occurrence), {}));
      }
      bool const guard_error = radius.valid && (label_error || radius.value < 0);
      auto const g = index(guard);
      CHECK(st::can_raise(*plan, g, {}) == guard_error);
      for (auto occurrence : {overlay, descendant, chosen, nested, both, either}) {
        CHECK(st::can_raise(*plan, index(occurrence), {}));
      }
      CHECK(!st::can_raise(*plan, index(cheap), {}));
    }
  }
  CHECK(admitted != 0);
  std::printf("spatial qual labels/radius: %zu admitted programs\n", admitted);
  sb::StageProgramBuilder guarded_builder;
  auto const witnesses = sb::build_topology_guards(guarded_builder);
  auto const guarded_plan = accept("polygon refusal guards", guarded_builder.finish());
  if (guarded_plan) {
    std::size_t checked = 0;
    for (auto occurrence : witnesses) {
      auto const expressions = guarded_plan->expressions();
      auto const found = std::find_if(expressions.begin(), expressions.end(),
          [&](auto const& expression) { return expression.occurrence == occurrence; });
      CHECK(found != expressions.end());
      if (found == expressions.end()) continue;
      CHECK(st::can_raise(*guarded_plan, static_cast<std::size_t>(found - expressions.begin()), {}));
      ++checked;
    }
    CHECK(checked != 0);
    std::printf("polygon refusal guards: %zu classification assertions\n", checked);
  }
  for (bool parameter : {false, true}) {
    sb::StageProgramBuilder b;
    auto const type = sb::geometry(sb::kPointFamily, true);
    auto const read = b.read("values", "rows", {{1, "left", type}, {2, "right", type},
        {3, "radius", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const radius = parameter ? b.parameter("radius", sb::float64(true))
                                  : b.field_in(read, 3);
    auto const predicate = sb::dwithin(b, b.field_in(read, 1), b.field_in(read, 2), radius);
    b.result(b.project(read, {predicate}, {{100, "predicate", sb::boolean(true)}}));
    (void)accept(parameter ? "Float64 parameter DWithin radius" : "Float64 field DWithin radius",
                 b.finish());
  }
  {
    sb::StageProgramBuilder b;
    auto const type = sb::geometry(sb::kPointFamily, true);
    auto const read = b.read("values", "rows", {{1, "left", type}, {2, "right", type}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const radius = b.literal(sb::int32(false), true, 1);
    auto const predicate = sb::dwithin(b, b.field_in(read, 1), b.field_in(read, 2), radius);
    b.result(b.project(read, {predicate}, {{100, "predicate", sb::boolean(true)}}));
    reject("non-Float64 DWithin radius", b.finish(), CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH, "ST_DWithin types");
  }
}

// The LIMIT that decides each relation's row-level errors
// (Relation::row_error_limit, contracts/limit.md): a LIMIT above 0 over an
// input without a defined order, down through relations one consumer reads;
// a nested LIMIT hands its errors to the enclosing one. A relation a second
// consumer reads, and the input of a Sort or an Aggregate, have none.
// contracts/expressions.md: a NaN ordinate leaves an ST_MakeEnvelope ring
// unclosed, so ST_Distance and ST_DWithin over it can raise whether the
// Envelope is the call's operand or a field a Project forwards (a stage apart,
// materialized or not, behind a Filter or not). A decoded WKB operand holds
// finite ordinates and cannot.
void forwarded_envelope_errors() {
  std::size_t checked = 0;
  for (bool materialized : {false, true}) {
    for (bool filtered : {false, true}) {
      sb::StageProgramBuilder b;
      auto const read = b.read("bounds", "rows", {{1, "x1", sb::float64(true)},
          {2, "y1", sb::float64(true)}, {3, "x2", sb::float64(true)},
          {4, "y2", sb::float64(true)}, {5, "geom", sb::binary(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      if (materialized) b.materialize();
      auto const envelope = b.call(
          "spatial:make_envelope", "float64_float64_float64_float64",
          {b.field_in(read, 1), b.field_in(read, 2), b.field_in(read, 3), b.field_in(read, 4)},
          sb::geometry(CUGEO_GEOMETRY_CUDF_FAMILY_POLYGON, true));
      auto const decoded = sb::geom_from_wkb(b, b.field_in(read, 5), sb::kRegionFamilies);
      auto inner = b.project(read, {envelope, decoded},
                             {{10, "g", b.occurrence_type(envelope)},
                              {11, "w", b.occurrence_type(decoded)}});
      if (filtered) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        inner = b.filter(inner, sb::is_null(b, b.field_in(inner, 11)));
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const radius = b.literal(sb::float64(false), true, std::bit_cast<std::uint64_t>(0.25));
      auto const forwarded = b.field_in(inner, 10);
      auto const point = b.literal_geometry("POINT(1 2)");
      std::vector<std::uint64_t> const raising{
          sb::distance(b, forwarded, point), sb::dwithin(b, forwarded, point, radius),
          sb::dwithin(b, point, b.call("spatial:set_srid", "geometry_srid_literal",
                                       {forwarded, b.literal(sb::int32(false), true, 0)},
                                       b.occurrence_type(forwarded)), radius)};
      std::vector<std::uint64_t> const finite{
          sb::distance(b, b.field_in(inner, 11), point),
          sb::dwithin(b, b.field_in(inner, 11), point, radius)};
      std::vector<std::uint64_t> items = raising;
      items.insert(items.end(), finite.begin(), finite.end());
      std::vector<sb::FieldSpec> outputs;
      for (std::size_t i = 0; i < items.size(); ++i) {
        outputs.push_back({static_cast<std::uint32_t>(100 + i), std::to_string(i),
                           b.occurrence_type(items[i])});
      }
      b.result(b.project(inner, items, outputs));
      auto const plan = accept("forwarded Envelope operands", b.finish());
      if (!plan) continue;
      auto const index = [&](std::uint64_t occurrence) {
        auto const expressions = plan->expressions();
        auto const found = std::find_if(expressions.begin(), expressions.end(),
            [&](auto const& expression) { return expression.occurrence == occurrence; });
        CHECK(found != expressions.end());
        return static_cast<std::size_t>(found - expressions.begin());
      };
      CHECK(st::can_raise(*plan, index(envelope), {}) == false);
      for (auto const occurrence : raising) {
        CHECK(st::can_raise(*plan, index(occurrence), {}));
        ++checked;
      }
      for (auto const occurrence : finite) {
        CHECK(!st::can_raise(*plan, index(occurrence), {}));
        ++checked;
      }
    }
  }
  CHECK(checked == 20);
  std::printf("forwarded Envelope operands: %zu classification assertions\n", checked);
}

void limit_row_error_scopes() {
  auto const below = [](sb::StageProgramBuilder& b, std::uint64_t rows, std::uint64_t bound) {
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    return b.filter(rows, sb::compare(b, "core:less_than", "int64",
                                      {b.field_in(rows, sb::trip::kId),
                                       b.literal(sb::int64(false), true, bound)}));
  };
  auto const trips = [](sb::StageProgramBuilder& b) {
    return b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
  };
  for (std::uint64_t const count : {std::uint64_t{0}, std::uint64_t{3}}) {
    sb::StageProgramBuilder b;
    auto const read = trips(b);
    auto const filtered = below(b, read, 20);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected =
        b.project(filtered, {b.field_in(filtered, sb::trip::kTip)}, {{301, "tip", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const limited = b.limit(projected, count);
    b.result(limited);
    auto const plan = accept(count == 0 ? "RE LIMIT 0 scope" : "RE LIMIT 3 scope", b.finish());
    if (!plan) continue;
    auto const& relations = plan->relations();
    auto const limit = count == 0 ? st::kNone : rel(*plan, limited);
    for (auto const id : {read, filtered, projected}) {
      CHECK(relations[rel(*plan, id)].row_error_limit == limit);
    }
    CHECK(relations[rel(*plan, limited)].row_error_limit == st::kNone);
  }
  {
    sb::StageProgramBuilder b;
    auto const read = trips(b);
    auto const inner_filter = below(b, read, 20);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const inner = b.limit(inner_filter, 5);
    auto const outer_filter = below(b, inner, 10);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const outer = b.limit(outer_filter, 2);
    b.result(outer);
    auto const plan = accept("RE nested LIMIT scopes", b.finish());
    if (plan) {
      auto const& relations = plan->relations();
      CHECK(relations[rel(*plan, read)].row_error_limit == rel(*plan, inner));
      CHECK(relations[rel(*plan, inner_filter)].row_error_limit == rel(*plan, inner));
      CHECK(relations[rel(*plan, inner)].row_error_limit == rel(*plan, outer));
      CHECK(relations[rel(*plan, outer_filter)].row_error_limit == rel(*plan, outer));
      CHECK(relations[rel(*plan, outer)].row_error_limit == st::kNone);
    }
  }
  {
    sb::StageProgramBuilder b;
    auto const read = trips(b);
    auto const filtered = below(b, read, 20);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const sorted = b.sort(filtered, {{b.field_in(filtered, sb::trip::kId), true, true}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const limited = b.limit(sorted, 3);
    b.result(limited);
    auto const plan = accept("RE LIMIT over a Sort", b.finish());
    if (plan) {
      for (auto const id : {read, filtered, sorted}) {
        CHECK(plan->relations()[rel(*plan, id)].row_error_limit == st::kNone);
      }
    }
  }
  {
    sb::StageProgramBuilder b;
    auto const read = trips(b);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    auto const groups = b.aggregate(read, {b.field_in(read, sb::trip::kId)},
                                    {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                    {{900, "id", sb::int64(false)}, {901, "n", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const limited = b.limit(groups, 3);
    b.result(limited);
    auto const plan = accept("RE LIMIT over an Aggregate", b.finish());
    if (plan) {
      for (auto const id : {read, groups}) {
        CHECK(plan->relations()[rel(*plan, id)].row_error_limit == st::kNone);
      }
    }
  }
  {
    // The Filter feeds the LIMIT and a count beside it.
    sb::StageProgramBuilder b;
    auto const read = trips(b);
    auto const filtered = below(b, read, 20);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const limited = b.limit(filtered, 3);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    auto const count = b.aggregate(filtered, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                                   {{950, "n", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.constant_join(count, limited));
    auto const plan = accept("RE Filter read twice", b.finish());
    if (plan) {
      for (auto const id : {read, filtered}) {
        CHECK(plan->relations()[rel(*plan, id)].row_error_limit == st::kNone);
      }
    }
  }
}

void buffer_options() {
  for (bool const nullable : {false, true}) {
    for (int const option : {0, 1, 8, 65536, -1}) {
      sb::StageProgramBuilder b;
      auto const read = b.read("input", "rows", {{1, "g", sb::geometry(sb::kPointFamily, nullable)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      std::vector<std::uint64_t> arguments{
          b.field_in(read, 1), b.literal(sb::float64(false), true, sb::float_bits(1.0))};
      std::string detail = "geometry_float64";
      if (option > 0) {
        arguments.push_back(b.literal(sb::int32(false), true, option));
        detail = "geometry_float64_int32";
      } else if (option == -1) {
        arguments.push_back(b.literal_text("invalid"));
        detail = "geometry_float64_text";
      }
      auto const type = sb::geometry(sb::kRegionFamilies, nullable);
      auto const buffered = b.call("spatial:buffer", detail, arguments, type);
      b.result(b.project(read, {buffered}, {{2, "g", type}}));
      auto const& descriptor = b.finish();
      CHECK(accept("Buffer closed option", descriptor).has_value());
      if (option == -1) {
        Hostile h{descriptor};
        h.operations[h.op("invalid")].value_bits = 1;
        reject("Buffer Text bits", h.descriptor, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH);
      }
      if (option != 1) continue;
      for (auto const bad : {std::uint64_t{0}, std::uint64_t{65537}, UINT64_MAX}) {
        Hostile h{descriptor};
        auto const& call = h.operations[h.op("spatial:buffer")];
        auto const subject = h.references[call.reference_offset + 2].id;
        auto literal = std::find_if(h.operations.begin(), h.operations.end(), [&](auto const& op) {
          return op.operation_kind == CUGEO_GEOMETRY_CUDF_OP_LITERAL && op.subject_id == subject;
        });
        CHECK(literal != h.operations.end());
        if (literal == h.operations.end()) continue;
        literal->value_bits = bad;
        reject("Buffer quadrant range", h.descriptor, CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH);
      }
    }
  }
}

// ST_SetSRID is STRICT: its result is nullable exactly when the geometry or
// the label is. A program whose call and output declare the other
// nullability, every record consistent with that declaration, is refused by
// PV and, on its own, by StagePlan.
void set_srid_nullability() {
  for (bool const geometry_nullable : {false, true}) {
    for (bool const label_nullable : {false, true}) {
      for (bool const flipped : {false, true}) {
        sb::StageProgramBuilder b;
        auto const read = b.read("input", "rows",
                                 {{1, "g", sb::geometry(sb::kPointFamily, geometry_nullable)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const type =
            sb::geometry(sb::kPointFamily, (geometry_nullable || label_nullable) != flipped);
        auto const labeled = b.call(
            "spatial:set_srid", "geometry_srid_literal",
            {b.field_in(read, 1), b.literal(sb::int32(label_nullable), true, 4326)}, type);
        b.result(b.project(read, {labeled}, {{2, "g", type}}));
        auto const& descriptor = b.finish();
        if (!flipped) {
          CHECK(accept("SetSRID nullability", descriptor).has_value());
        } else {
          reject("SetSRID flipped nullability", descriptor, CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                 "ST_SetSRID types");
        }
      }
    }
  }
}

// ST_AsText and ST_AsEWKT: one geometry, optionally an Int32 digit count
// constant over the rows, and a Text result nullable exactly when an operand
// is. A per-row digit count and a mistyped result are not executable.
void geometry_text() {
  enum class Digits { none, literal, per_row };
  for (char const* operation : {"spatial:as_text", "spatial:as_ewkt"}) {
    for (bool const nullable : {false, true}) {
      for (auto const digits : {Digits::none, Digits::literal, Digits::per_row}) {
        for (bool const mistyped : {false, true}) {
          sb::StageProgramBuilder b;
          auto const read = b.read("input", "rows",
                                   {{1, "g", sb::geometry(sb::kRegionFamilies, nullable)},
                                    {2, "d", sb::int32(false)}});
          b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
          std::vector<std::uint64_t> arguments{b.field_in(read, 1)};
          if (digits == Digits::literal) arguments.push_back(b.literal(sb::int32(false), true, 3));
          if (digits == Digits::per_row) arguments.push_back(b.field_in(read, 2));
          auto const type = sb::text(nullable != mistyped);
          auto const text = b.call(operation, digits == Digits::none ? "geometry" : "geometry_int32",
                                   arguments, type);
          b.result(b.project(read, {text}, {{3, "t", type}}));
          auto const& descriptor = b.finish();
          if (mistyped) {
            reject("geometry text nullability", descriptor, CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                   "ST_AsText / ST_AsEWKT types");
          } else if (digits == Digits::per_row) {
            reject("geometry text per-row digits", descriptor, CUGEO_GEOMETRY_CUDF_SUCCESS,
                   "maxdecimaldigits must be constant over the rows");
          } else {
            CHECK(accept(operation, descriptor).has_value());
          }
        }
      }
    }
  }
}

// A digit count projected as a literal on a join's right side is constant
// over an INNER join's rows; a LEFT join makes it NULL on the unmatched rows,
// so it is a per-row count.
void geometry_text_null_extended_digits() {
  for (char const* operation : {"spatial:as_text", "spatial:as_ewkt"}) {
    for (auto const join_kind : {CUGEO_GEOMETRY_CUDF_JOIN_INNER, CUGEO_GEOMETRY_CUDF_JOIN_LEFT}) {
      auto const left_join = join_kind == CUGEO_GEOMETRY_CUDF_JOIN_LEFT;
      sb::StageProgramBuilder b;
      auto const shapes = b.read("input", "rows",
                                 {{1, "id", sb::int64(false)},
                                  {2, "g", sb::geometry(sb::kRegionFamilies, false)}});
      auto const keys = b.read("other", "rows", {{3, "key", sb::int64(false)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const digits = b.project(
          keys, {b.field_in(keys, 3), b.literal(sb::int32(false), true, 3)},
          {{4, "k", sb::int64(false)}, {5, "d", sb::int32(false)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
      auto const joined = b.join(
          shapes, digits,
          sb::compare(b, "core:equal", "int64", {b.field_in(shapes, 1), b.field_in(digits, 4)}),
          join_kind);
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const type = sb::text(left_join);
      auto const text = b.call(operation, "geometry_int32",
                               {b.field_in(joined, 2), b.field_in(joined, 5)}, type);
      b.result(b.project(joined, {text}, {{6, "t", type}}));
      auto const& descriptor = b.finish();
      if (left_join) {
        reject("geometry text null-extended digits", descriptor, CUGEO_GEOMETRY_CUDF_SUCCESS,
               "maxdecimaldigits must be constant over the rows");
      } else {
        CHECK(accept("geometry text joined digits", descriptor).has_value());
      }
    }
  }
}

// A LEFT join's ON condition reads its pairs before the right fields are
// null-extended, so a right side's literal digit count is constant there.
void geometry_text_on_digits() {
  for (char const* operation : {"spatial:as_text", "spatial:as_ewkt"}) {
    sb::StageProgramBuilder b;
    auto const shapes = b.read("input", "rows",
                               {{1, "id", sb::int64(false)},
                                {2, "g", sb::geometry(sb::kRegionFamilies, false)}});
    auto const keys = b.read("other", "rows", {{3, "key", sb::int64(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const digits =
        b.project(keys, {b.field_in(keys, 3), b.literal(sb::int32(false), true, 3)},
                  {{4, "k", sb::int64(false)}, {5, "d", sb::int32(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_EQUI_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_PAIRS);
    auto const text = b.call(operation, "geometry_int32",
                             {b.field_in(shapes, 2), b.field_in(digits, 5)}, sb::text(false));
    auto const on = sb::and_(
        b, sb::compare(b, "core:equal", "int64", {b.field_in(shapes, 1), b.field_in(digits, 4)}),
        sb::compare(b, "core:equal", "text_binary", {text, b.literal_text("POINT(1 2)")}));
    auto const joined = b.join(shapes, digits, on, CUGEO_GEOMETRY_CUDF_JOIN_LEFT);
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    b.result(b.project(joined, {b.field_in(joined, 1)}, {{6, "id", sb::int64(false)}}));
    CHECK(accept("geometry text ON digits", b.finish()).has_value());
  }
}

// ST_AsBinary / ST_AsEWKB take a non-null Text literal byte order (a NULL one
// folds away before lowering), and a Binary literal is only NULL: PV and
// StagePlan each refuse the other forms, a byte-order column included.
void wkb_output() {
  for (bool const nullable : {false, true}) {
    for (char const* name : {"spatial:as_binary", "spatial:as_ewkb"}) {
      for (bool const null_order : {false, true}) {
        sb::StageProgramBuilder b;
        auto const read =
            b.read("input", "rows", {{1, "g", sb::geometry(sb::kPointFamily, nullable)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        auto const order = null_order ? b.literal_text("", false) : b.literal_text("XDR");
        auto const type = sb::binary(nullable);
        auto const written =
            b.call(name, "geometry_text", {b.field_in(read, 1), order}, type);
        b.result(b.project(read, {written}, {{2, "wkb", type}}));
        auto const& descriptor = b.finish();
        if (null_order) {
          reject("WKB NULL byte order", descriptor, CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
                 "byte order must be a non-null Text literal");
        } else {
          CHECK(accept("WKB byte order", descriptor).has_value());
        }
      }
    }
  }
  for (char const* name : {"spatial:as_binary", "spatial:as_ewkb"}) {
    sb::StageProgramBuilder b;
    auto const read = b.read("input", "rows",
                             {{1, "g", sb::geometry(sb::kPointFamily, false)},
                              {2, "order", sb::text(false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const type = sb::binary(false);
    auto const written =
        b.call(name, "geometry_text", {b.field_in(read, 1), b.field_in(read, 2)}, type);
    b.result(b.project(read, {written}, {{3, "wkb", type}}));
    reject("WKB column byte order", b.finish(), CUGEO_GEOMETRY_CUDF_PROGRAM_MISMATCH,
           "byte order must be a non-null Text literal");
  }
  for (bool const valid : {false, true}) {
    sb::StageProgramBuilder b;
    auto const read = b.read("input", "rows", {{1, "g", sb::geometry(sb::kPointFamily, false)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const type = sb::binary(!valid);
    auto const bytes = b.literal(type, valid, 0);
    b.result(b.project(read, {bytes}, {{2, "wkb", type}}));
    auto const& descriptor = b.finish();
    if (valid) {
      reject("present Binary literal", descriptor, CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
             "a Binary literal is only NULL");
    } else {
      CHECK(accept("NULL Binary literal", descriptor).has_value());
    }
  }
}

// The TOP_K, or the LIMIT over a SORT, whose kept rows decide the row
// errors of a Project's items no sort key reads (Relation::row_error_winners,
// StagePlan::deferred_item): a Project that only a TOP_K above 0, or a SORT
// that only a LIMIT above 0 reads, reads. Its sort key items are not
// deferred. A LIMIT 0, a SORT no LIMIT reads and a Project a second consumer
// reads have none, and none of these relations is in a LIMIT's scope.
void top_k_row_error_winners() {
  enum class Shape : std::uint8_t { kTopK, kSortLimit, kSortOnly, kReadTwice };
  struct Case final {
    char const* name;
    Shape shape;
    std::uint64_t count;
    bool tip_key;  // ORDER BY tip2, id; otherwise ORDER BY id
  };
  for (auto const& c : {Case{"RW TOP_K 3", Shape::kTopK, 3, false},
                        Case{"RW TOP_K 3 two keys", Shape::kTopK, 3, true},
                        Case{"RW TOP_K 0", Shape::kTopK, 0, false},
                        Case{"RW LIMIT 3 over a SORT", Shape::kSortLimit, 3, false},
                        Case{"RW LIMIT 3 over a SORT, two keys", Shape::kSortLimit, 3, true},
                        Case{"RW LIMIT 0 over a SORT", Shape::kSortLimit, 0, false},
                        Case{"RW SORT without a LIMIT", Shape::kSortOnly, 0, false},
                        Case{"RW Project read twice", Shape::kReadTwice, 3, false}}) {
    sb::StageProgramBuilder b;
    auto const read =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const projected =
        b.project(read,
                  {b.field_in(read, sb::trip::kId), b.field_in(read, sb::trip::kTip),
                   b.field_in(read, sb::trip::kTip)},
                  {{310, "id", sb::int64(false)},
                   {311, "tip", sb::float64(true)},
                   {312, "tip2", sb::float64(true)}});
    auto const keys = [&] {
      std::vector<sb::KeySpec> specs;
      if (c.tip_key) specs.push_back({b.field_in(projected, 312), false, true});
      specs.push_back({b.field_in(projected, 310), false, false});
      return specs;
    };
    std::uint64_t winners{};
    std::optional<std::uint64_t> sorted;
    switch (c.shape) {
      case Shape::kTopK:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        winners = b.top_k(projected, keys(), c.count);
        b.result(winners);
        break;
      case Shape::kSortLimit:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        sorted = b.sort(projected, keys());
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        winners = b.limit(*sorted, c.count);
        b.result(winners);
        break;
      case Shape::kSortOnly:
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.sort(projected, keys()));
        break;
      case Shape::kReadTwice: {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
        winners = b.top_k(projected, keys(), c.count);
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
        auto const count =
            b.aggregate(projected, {}, {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                        {{960, "n", sb::int64(false)}});
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_CONSTANT_JOIN, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        b.result(b.constant_join(count, winners));
        break;
      }
    }
    auto const plan = accept(c.name, b.finish());
    if (!plan) continue;
    auto const& relations = plan->relations();
    auto const& project = relations[rel(*plan, projected)];
    auto const deferring =
        c.count != 0 && (c.shape == Shape::kTopK || c.shape == Shape::kSortLimit);
    CHECK(project.row_error_winners == (deferring ? rel(*plan, winners) : st::kNone));
    if (deferring) {
      CHECK(!plan->deferred_item(project.first_item + 0));
      CHECK(plan->deferred_item(project.first_item + 1));
      CHECK(plan->deferred_item(project.first_item + 2) == !c.tip_key);
    }
    for (auto const id : {read, projected}) {
      CHECK(relations[rel(*plan, id)].row_error_limit == st::kNone);
    }
    if (sorted.has_value()) {
      CHECK(relations[rel(*plan, *sorted)].row_error_winners == st::kNone);
    }
  }
}

// A Read whose decoded field only the items no sort key reads of a
// deferring PROJECT decode keeps the rows a decode rejected for those items
// to mark: its row_error_winners names the Project's TOP_K or LIMIT
// (StagePlanBuilder::deferred_rejections). A sort key, a sort key that is
// an equal metric call, or a Filter below the sort that decodes the field, or a SORT
// no LIMIT reads, leaves it none, so the Read raises at once; none of these
// Reads is in a LIMIT's scope.
void decoded_read_row_error_winners() {
  enum class Shape : std::uint8_t {
    kTopK,
    kSortLimit,
    kKey,
    kFilter,
    kSortOnly,
    kMetric,
    kMetricKey,
    kMetricSharedKey
  };
  struct Case final {
    char const* name;
    Shape shape;
  };
  for (auto const& c :
       {Case{"RD TOP_K over a decoded item", Shape::kTopK},
        Case{"RD LIMIT over a SORT over a decoded item", Shape::kSortLimit},
        Case{"RD TOP_K keyed on the decoded item", Shape::kKey},
        Case{"RD TOP_K over a decoding Filter", Shape::kFilter},
        Case{"RD SORT without a LIMIT", Shape::kSortOnly},
        Case{"RD TOP_K over a decoded metric item", Shape::kMetric},
        Case{"RD TOP_K keyed on the decoded metric item", Shape::kMetricKey},
        Case{"RD TOP_K keyed on an equal metric item", Shape::kMetricSharedKey}}) {
    sb::StageProgramBuilder b;
    auto const read =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb}));
    auto const decode = [&](std::uint64_t relation) {
      return sb::geom_from_wkb(b, b.field_in(relation, sb::trip::kPickupWkb), sb::kPointFamily);
    };
    auto input = read;
    if (c.shape == Shape::kFilter) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      input = b.filter(read, sb::not_(b, sb::is_empty(b, decode(read))));
    }
    auto const metric = c.shape == Shape::kMetric || c.shape == Shape::kMetricKey ||
                        c.shape == Shape::kMetricSharedKey;
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const value = [&] {
      return metric ? sb::distance(b, decode(input), decode(input)) : sb::st_x(b, decode(input));
    };
    std::vector<std::uint64_t> items{b.field_in(input, sb::trip::kId), value()};
    std::vector<sb::FieldSpec> outputs{{320, "id", sb::int64(false)},
                                       {321, "x", sb::float64(true)}};
    if (c.shape == Shape::kMetricSharedKey) {
      items.push_back(value());
      outputs.push_back({322, "x2", sb::float64(true)});
    }
    auto const projected = b.project(input, items, outputs);
    auto const keys = [&] {
      sb::KeySpec const id{b.field_in(projected, 320), false, false};
      auto const key = c.shape == Shape::kKey || c.shape == Shape::kMetricKey ? 321
                       : c.shape == Shape::kMetricSharedKey                    ? 322
                                                                               : 0;
      if (key == 0) return std::vector<sb::KeySpec>{id};
      return std::vector<sb::KeySpec>{{b.field_in(projected, key), false, true}, id};
    };
    std::uint64_t winners{};
    if (c.shape == Shape::kSortLimit || c.shape == Shape::kSortOnly) {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_SORT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const sorted = b.sort(projected, keys());
      if (c.shape == Shape::kSortOnly) {
        b.result(sorted);
      } else {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_LIMIT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        winners = b.limit(sorted, 3);
        b.result(winners);
      }
    } else {
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      winners = b.top_k(projected, keys(), 3);
      b.result(winners);
    }
    auto const plan = accept(c.name, b.finish());
    if (!plan) continue;
    auto const& decoded = plan->relations()[rel(*plan, read)];
    auto const keeps =
        c.shape == Shape::kTopK || c.shape == Shape::kSortLimit || c.shape == Shape::kMetric;
    CHECK(plan->read_field_decoded(rel(*plan, read), 1));
    CHECK(decoded.row_error_winners == (keeps ? rel(*plan, winners) : st::kNone));
    CHECK(decoded.row_error_limit == st::kNone);
  }
}

}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  unit_after_read();
  unit_program_admission();
  scalar_provider_metadata();
  scalar_qualification_history();
  q1();
  q2();
  q3();
  q4();
  q5();
  q6();
  q7();
  q8();
  q9();
  buffer_options();
  set_srid_nullability();
  geometry_text();
  geometry_text_null_extended_digits();
  geometry_text_on_digits();
  wkb_output();
  negatives();
  spatial_joins();
  left_join_on_constant_right_field();
  ordered_average_input_order();
  ordered_average_over_knn();
  knn_distance_value_binding();
  dwithin_distance_value_binding();
  region_reduction_strategies();
  region_point_count_strategies();
  knn_group_bound_plans();
  second_read_forms();
  emptiness_only_reads();
  limit_without_fields();
  spatial_qual_errors();
  forwarded_envelope_errors();
  limit_row_error_scopes();
  limit_row_error_join_scopes();
  top_k_row_error_winners();
  decoded_read_row_error_winners();
  fused_segments();
  if (failures != 0) {
    std::fprintf(stderr, "stage_program_builder_test: %d check(s) failed\n", failures);
    return 1;
  }
  std::printf("stage_program_builder_test: all checks passed\n");
  return 0;
}
