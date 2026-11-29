// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns the builder tests of fused chain formation (stage_segments.hpp): the
// chains native admission forms over row-local stages into a TOP_K or a
// keyless AGGREGATE, the PROJECT items each chain demands, and the chains
// that form none.

#include "stage_program_builder_test_support.hpp"

#include <string>
#include <vector>

namespace cugeo::geometry::cudf::test::stage_builder_test {
namespace {

std::uint64_t f64(sb::StageProgramBuilder& b, double value) {
  return b.literal(sb::float64(false), true, sb::float_bits(value));
}

// `l < r` over Float64.
std::uint64_t less(sb::StageProgramBuilder& b, std::uint64_t l, std::uint64_t r) {
  return sb::compare(b, "core:less_than", "float64", {l, r});
}

std::vector<std::string> labels(st::StagePlan const& plan, std::size_t stage) {
  return plan.segment_labels(stage);
}

}

void fused_segments() {
  {
    // READ -> FILTER -> PROJECT -> FILTER -> TOP_K: one chain over the three
    // row-local stages; the PROJECT's items are read by the later FILTER and
    // the keys.
    sb::StageProgramBuilder b;
    auto const read =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const tipped = b.filter(read, less(b, f64(b, 0.0), b.field_in(read, sb::trip::kTip)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const doubled = b.call("core:multiply", "float64",
                                {b.field_in(tipped, sb::trip::kTip), f64(b, 2.0)},
                                sb::float64(true));
    auto const projected = b.project(tipped, {b.field_in(tipped, sb::trip::kId), doubled},
                                     {{410, "id", sb::int64(false)}, {411, "t2", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const small = b.filter(projected, less(b, b.field_in(projected, 411), f64(b, 10.0)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(small,
                     std::vector<sb::KeySpec>{{b.field_in(small, 411), true, true},
                                              {b.field_in(small, 410), false, false}},
                     3));
    auto const plan = accept("SEG filter project filter top_k", b.finish());
    if (plan) {
      auto const* chain = plan->chain_into(4);
      CHECK(chain != nullptr);
      if (chain != nullptr) {
        CHECK(chain->producer == 0);
        CHECK(chain->consumer == 4);
        CHECK(chain->end == st::SegmentEnd::kTopK);
        CHECK((chain->stages == std::vector<std::size_t>{1, 2, 3}));
        CHECK(chain->demanded.size() == 3);
        if (chain->demanded.size() == 3) {
          CHECK(chain->demanded[0].empty() && chain->demanded[2].empty());
          CHECK((chain->demanded[1] == std::vector<bool>{true, true}));
        }
        // One PROJECT: its input holds every READ field it reads.
        CHECK(chain->last_input_holds_items);
      }
      for (std::size_t stage : {1, 2, 3, 4}) {
        CHECK((labels(*plan, stage) == std::vector<std::string>{"1-3:topk"}));
      }
      CHECK(labels(*plan, 0).empty());
      CHECK(plan->demands(0).empty());
    }
  }
  {
    // A PROJECT item no key reads (ST_X) is not demanded: the chain leaves
    // it to the candidates' replay.
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kId, sb::trip::kPickupWkb, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const tipped = b.filter(read, less(b, f64(b, 0.0), b.field_in(read, sb::trip::kTip)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const x =
        sb::st_x(b, sb::geom_from_wkb(b, b.field_in(tipped, sb::trip::kPickupWkb), sb::kPointFamily));
    auto const projected =
        b.project(tipped, {b.field_in(tipped, sb::trip::kId), x, b.field_in(tipped, sb::trip::kTip)},
                  {{420, "id", sb::int64(false)},
                   {421, "x", sb::float64(true)},
                   {422, "tip", sb::float64(true)}});
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
    b.result(b.top_k(projected,
                     std::vector<sb::KeySpec>{{b.field_in(projected, 422), false, false},
                                              {b.field_in(projected, 420), false, false}},
                     3));
    auto const plan = accept("SEG undemanded item", b.finish());
    if (plan) {
      auto const* chain = plan->chain_into(3);
      CHECK(chain != nullptr);
      if (chain != nullptr) {
        CHECK((chain->stages == std::vector<std::size_t>{1, 2}));
        CHECK(chain->demanded.size() == 2);
        if (chain->demanded.size() == 2) {
          CHECK((chain->demanded[1] == std::vector<bool>{true, false, true}));
        }
      }
      CHECK((labels(*plan, 1) == std::vector<std::string>{"1-2:topk"}));
    }
  }
  {
    // FILTER -> keyless AGGREGATE, Float64 AVG included: one reduce chain.
    sb::StageProgramBuilder b;
    auto const read = b.read(sb::kTrip, sb::kTripRows,
                             sb::trip_fields({sb::trip::kPickupWkb, sb::trip::kDropoffWkb,
                                              sb::trip::kFare, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const near = sb::dwithin(
        b, sb::geom_from_wkb(b, b.field_in(read, sb::trip::kPickupWkb), sb::kPointFamily),
        sb::geom_from_wkb(b, b.field_in(read, sb::trip::kDropoffWkb), sb::kPointFamily),
        f64(b, 0.001));
    auto const kept = b.filter(
        read, sb::and_(b, near, less(b, f64(b, 0.0), b.field_in(read, sb::trip::kTip))));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_SCALAR);
    b.result(b.aggregate(kept, {},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)},
                          {sb::AggKind::AVG, b.field_in(kept, sb::trip::kTip),
                           sb::float64(true)}},
                         {{430, "n", sb::int64(false)}, {431, "tip", sb::float64(true)}}));
    auto const plan = accept("SEG filter reduce", b.finish());
    if (plan) {
      auto const* chain = plan->chain_into(2);
      CHECK(chain != nullptr);
      if (chain != nullptr) {
        CHECK(chain->end == st::SegmentEnd::kReduce);
        CHECK((chain->stages == std::vector<std::size_t>{1}));
      }
      CHECK((labels(*plan, 1) == std::vector<std::string>{"1:reduce"}));
    }
  }
  {
    // PROJECT -> PROJECT -> TOP_K by id: the last PROJECT's undemanded item
    // reads t2, which nothing demands of the first PROJECT, so its input
    // does not hold it; with a FILTER on t2 between them, it does.
    for (bool const filtered : {false, true}) {
      sb::StageProgramBuilder b;
      auto const read =
          b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const doubled = b.call("core:multiply", "float64",
                                  {b.field_in(read, sb::trip::kTip), f64(b, 2.0)},
                                  sb::float64(true));
      auto input = b.project(read, {b.field_in(read, sb::trip::kId), doubled},
                             {{450, "id", sb::int64(false)}, {451, "t2", sb::float64(true)}});
      if (filtered) {
        b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
        input = b.filter(input, less(b, f64(b, 0.0), b.field_in(input, 451)));
      }
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_PROJECT, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
      auto const plus = b.call("core:add", "float64", {b.field_in(input, 451), f64(b, 1.0)},
                               sb::float64(true));
      auto const last = b.project(input, {b.field_in(input, 450), plus},
                                  {{452, "id", sb::int64(false)}, {453, "t3", sb::float64(true)}});
      b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_TOP_K, CUGEO_GEOMETRY_CUDF_STAGE_OUT_TOP_K);
      b.result(b.top_k(last, std::vector<sb::KeySpec>{{b.field_in(last, 452), false, false}}, 3));
      auto const plan = accept(filtered ? "SEG two projects, filtered" : "SEG two projects",
                               b.finish());
      if (plan) {
        auto const* chain = plan->chain_into(filtered ? 4 : 3);
        CHECK(chain != nullptr);
        if (chain != nullptr) CHECK(chain->last_input_holds_items == filtered);
      }
    }
  }
  {
    // A grouped AGGREGATE forms no chain: its stages run DEFAULT.
    sb::StageProgramBuilder b;
    auto const read =
        b.read(sb::kTrip, sb::kTripRows, sb::trip_fields({sb::trip::kId, sb::trip::kTip}));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_FILTER, CUGEO_GEOMETRY_CUDF_STAGE_OUT_ROWS);
    auto const kept = b.filter(read, less(b, f64(b, 0.0), b.field_in(read, sb::trip::kTip)));
    b.begin_stage(CUGEO_GEOMETRY_CUDF_IMPL_AGGREGATE, CUGEO_GEOMETRY_CUDF_STAGE_OUT_GROUPS);
    b.result(b.aggregate(kept, {b.field_in(kept, sb::trip::kId)},
                         {{sb::AggKind::COUNT_ROWS, 0, sb::int64(false)}},
                         {{440, "id", sb::int64(false)}, {441, "n", sb::int64(false)}}));
    auto const plan = accept("SEG grouped aggregate", b.finish());
    if (plan) {
      CHECK(plan->chain_into(2) == nullptr);
      CHECK(labels(*plan, 1).empty());
    }
  }
}

}
