// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: independent full-row and aggregate oracles for the GPU spatial join,
// and the Presto join oracle comparison.
// Does not own: spatial kernels, provider admission or production operators.
#include <cugeo/geometry/velox/registration/join.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include "embedding.h"
#include <folly/init/Init.h>
#include <velox/core/QueryCtx.h>
#include <velox/exec/PlanNodeStats.h>
#include <velox/exec/Task.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <velox/experimental/cudf/exec/CudfConversion.h>
#include <velox/experimental/cudf/CudfConfig.h>
#include <velox/vector/FlatVector.h>
#include <cudf/utilities/pinned_memory.hpp>
#include "../../../tests/fixtures/presto_join_oracle/presto_join_oracle.inc"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <optional>

namespace facebook::velox::aggregate::prestosql {
void registerCountAggregate(const std::vector<std::string>&, bool, bool);
}
namespace {
using namespace facebook::velox;
void u32(std::string& out, uint32_t value) {
  for (int i = 0; i < 4; ++i) out.push_back((value >> (8*i)) & 255);
}
void f64(std::string& out, double value) {
  uint64_t bits; std::memcpy(&bits, &value, sizeof(bits));
  for (int i = 0; i < 8; ++i) out.push_back((bits >> (8*i)) & 255);
}
std::string point(double x) {
  std::string out(1, '\1'); u32(out, 1); f64(out, x); f64(out, 1); return out;
}
std::string rectangle(double low, double high) {
  std::string out(1, '\1'); u32(out, 3); u32(out, 1); u32(out, 5);
  for (auto [x, y] : {std::pair{low, 0.}, {high, 0.}, {high, 4.}, {low, 4.}, {low, 0.}}) {
    f64(out, x); f64(out, y);
  }
  return out;
}
const std::vector<std::string> geometries{point(1), point(3), point(5), point(7), point(0), "", point(3)};
const int64_t ids[]{9007199254740993LL, 3, 5, 7, 0, 99, 3};
RowVectorPtr points(memory::MemoryPool* pool, size_t begin, size_t end) {
  auto type = ROW({"shape", "source_id", "text", "occ"}, {VARBINARY(), BIGINT(), VARCHAR(), INTEGER()});
  auto output = BaseVector::create<RowVector>(type, end - begin, pool);
  for (size_t row = begin; row < end; ++row) {
    const auto i = row - begin;
    output->childAt(0)->as<FlatVector<StringView>>()->set(i, StringView(geometries[row]));
    if (row == 5) output->childAt(0)->setNull(i, true);
    output->childAt(1)->as<FlatVector<int64_t>>()->set(i, ids[row]);
    output->childAt(2)->as<FlatVector<StringView>>()->set(i, StringView("point payload"));
    if (row == 1) output->childAt(2)->setNull(i, true);
    output->childAt(3)->as<FlatVector<int32_t>>()->set(i, row);
  }
  return output;
}
RowVectorPtr region(memory::MemoryPool* pool, int32_t row) {
  auto type = ROW({"text", "source_id", "shape", "occ"}, {VARCHAR(), BIGINT(), VARBINARY(), INTEGER()});
  auto output = BaseVector::create<RowVector>(type, 1, pool);
  output->childAt(0)->as<FlatVector<StringView>>()->set(0, StringView("region payload"));
  if (row == 1) output->childAt(0)->setNull(0, true);
  output->childAt(1)->as<FlatVector<int64_t>>()->set(0, 41 + row);
  auto geometry = rectangle(row * 2., row * 2. + 4);
  output->childAt(2)->as<FlatVector<StringView>>()->set(0, StringView(geometry));
  output->childAt(3)->as<FlatVector<int32_t>>()->set(0, row);
  return output;
}
core::PlanNodePtr join(memory::MemoryPool* pool, uint64_t page, size_t batch,
                       std::shared_ptr<cugeo::geometry::velox::JoinObservations> observed) {
  std::vector<RowVectorPtr> inputs;
  for (size_t start = 0; start < 7; start += batch) inputs.push_back(points(pool, start, std::min(size_t{7}, start + batch)));
  auto left = std::make_shared<core::ValuesNode>("points", inputs);
  auto right = std::make_shared<core::ValuesNode>("regions", std::vector<RowVectorPtr>{region(pool, 0), region(pool, 1)});
  std::array<std::vector<CuGeoGeometryFragmentField>, 2> fields{
      std::vector<CuGeoGeometryFragmentField>{{11, 7, 1, 1, 1}, {71, 3, 1, 0, 0}, {9, 5, 1, 0, 0}, {3001, 2, 1, 0, 0}},
      std::vector<CuGeoGeometryFragmentField>{{11, 5, 1, 0, 0}, {71, 3, 1, 0, 0}, {9, 7, 1, 4, 1}, {3001, 2, 1, 0, 0}}};
  cugeo::geometry::velox::JoinLimits limits;
  limits.pageRows = page;
  return std::make_shared<cugeo::geometry::velox::SpatialJoinNode>("spatial", left, right, fields,
      std::array<uint32_t, 2>{0, 2}, CUGEO_GEOMETRY_PREDICATE_WITHIN, CUGEO_GEOMETRY_JOIN_INNER, std::vector<CuGeoGeometryProjection>{{0, 1}, {1, 1}, {0, 2}, {1, 0}, {0, 3}, {1, 3}, {0, 0}},
      std::vector<std::string>{"point_id", "region_id", "point_payload", "region_payload", "point_occ", "region_occ", "geometry"},
      limits, std::move(observed));
}
core::PlanNodePtr ordered(core::PlanNodePtr source, bool aggregate) {
  auto field = std::make_shared<core::FieldAccessTypedExpr>(aggregate ? TypePtr(BIGINT()) : TypePtr(INTEGER()), aggregate ? "region_id" : "point_occ");
  std::vector<core::FieldAccessTypedExprPtr> keys{field};
  if (aggregate) {
    core::AggregationNode::Aggregate count{};
    count.call = std::make_shared<core::CallTypedExpr>(BIGINT(), std::vector<core::TypedExprPtr>{}, "count");
    source = std::make_shared<core::AggregationNode>("group", core::AggregationNode::Step::kSingle,
        keys, std::vector<core::FieldAccessTypedExprPtr>{}, std::vector<std::string>{"matches"},
        std::vector<core::AggregationNode::Aggregate>{count}, false, false, source);
  } else {
    keys.push_back(std::make_shared<core::FieldAccessTypedExpr>(INTEGER(), "region_occ"));
  }
  return std::make_shared<core::OrderByNode>("sort", keys,
      std::vector<core::SortOrder>(keys.size(), core::SortOrder(true, true)), false, source);
}
void run(memory::MemoryPool* pool, uint64_t page, size_t batch, bool aggregate) {
  auto observed = std::make_shared<cugeo::geometry::velox::JoinObservations>();
  // Conversion otherwise coalesces these tiny Values batches to 100k rows.
  // Set the query-local threshold so the observation proves GPU probe batching.
  auto context = core::QueryCtx::Builder()
      .queryConfig(core::QueryConfig{{
          {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, std::to_string(batch)}}})
      .build();
  auto task = exec::Task::create("device-spatial-join", core::PlanFragment{ordered(join(pool, page, batch, observed), aggregate)},
      0, std::move(context), exec::Task::ExecutionMode::kSerial);
  const std::vector<std::pair<int32_t, int32_t>> expected{{0, 0}, {1, 0}, {1, 1}, {2, 1}, {6, 0}, {6, 1}};
  size_t position = 0;
  cugeo::geometry::velox::test::consumePages(task,[&](const RowVectorPtr& output) {
    for (vector_size_t row = 0; row < output->size(); ++row, ++position) {
      if (aggregate) {
        VELOX_CHECK_LT(position, 2);
        VELOX_CHECK_EQ(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(row), 41 + position);
        VELOX_CHECK_EQ(output->childAt(1)->as<FlatVector<int64_t>>()->valueAt(row), 3);
      } else {
        VELOX_CHECK_LT(position, expected.size());
        const auto [p, r] = expected[position];
        VELOX_CHECK_EQ(output->childAt(4)->as<FlatVector<int32_t>>()->valueAt(row), p);
        VELOX_CHECK_EQ(output->childAt(5)->as<FlatVector<int32_t>>()->valueAt(row), r);
        VELOX_CHECK_EQ(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(row), ids[p]);
        VELOX_CHECK_EQ(output->childAt(1)->as<FlatVector<int64_t>>()->valueAt(row), 41 + r);
        VELOX_CHECK_EQ(output->childAt(2)->isNullAt(row), p == 1);
        VELOX_CHECK_EQ(output->childAt(3)->isNullAt(row), r == 1);
        if (p != 1) VELOX_CHECK_EQ(output->childAt(2)->as<FlatVector<StringView>>()->valueAt(row).str(), "point payload");
        if (r != 1) VELOX_CHECK_EQ(output->childAt(3)->as<FlatVector<StringView>>()->valueAt(row).str(), "region payload");
        VELOX_CHECK_EQ(output->childAt(6)->as<FlatVector<StringView>>()->valueAt(row).str(), geometries[p]);
      }
    }
  });
  VELOX_CHECK_EQ(position, aggregate ? 2 : expected.size());
  VELOX_CHECK_EQ(observed->preparations.load(), 1);
  VELOX_CHECK_EQ(observed->pairs.load(), 6);
  VELOX_CHECK_EQ(observed->probeBatches.load(), (7 + batch - 1) / batch);
  auto stats = exec::toPlanStats(task->taskStats());
  VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialProbe"));
  VELOX_CHECK(stats.at("spatial").operatorStats.count("CuGeoSpatialBuild"));
  VELOX_CHECK(!stats.at("spatial").operatorStats.count("CudfToVelox"));
  VELOX_CHECK(stats.at("sort").operatorStats.count("CudfOrderBy"));
  VELOX_CHECK(stats.at("sort").operatorStats.count("CudfToVelox"));
  if (aggregate) VELOX_CHECK(stats.at("group").operatorStats.count(std::string{"CudfGroupby"} +
      std::string{core::AggregationNode::toName(core::AggregationNode::Step::kSingle)}));
  std::cout << "GPU Within exact full rows/counts; page=" << page << "; batch=" << batch << ": PASS\n";
}
// The oracle's cases as (geometry, occurrence) rows in batches of `batch`.
template<size_t N>
core::PlanNodePtr cases(memory::MemoryPool* pool, const presto_join_oracle::Case (&rows)[N], size_t batch,
                        const std::string& id) {
  auto type = ROW({"shape", "occ"}, {VARBINARY(), INTEGER()});
  std::vector<std::string> bytes;
  for (const auto& row : rows) {
    bytes.emplace_back();
    for (const char* hex = row.wkb; hex && hex[0] && hex[1]; hex += 2)
      bytes.back().push_back(char(std::stoi(std::string(hex, 2), nullptr, 16)));
  }
  std::vector<RowVectorPtr> inputs;
  for (size_t begin = 0; begin < N; begin += batch) {
    const auto end = std::min(N, begin + batch);
    auto input = BaseVector::create<RowVector>(type, end - begin, pool);
    for (size_t row = begin; row < end; ++row) {
      input->childAt(0)->as<FlatVector<StringView>>()->set(row - begin, StringView(bytes[row]));
      input->childAt(0)->setNull(row - begin, rows[row].wkb == nullptr);
      input->childAt(1)->as<FlatVector<int32_t>>()->set(row - begin, row);
    }
    inputs.push_back(std::move(input));
  }
  return std::make_shared<core::ValuesNode>(id, inputs);
}
// Within and Intersects joins under the Presto profile against Presto's native CPU worker
// (presto_join_oracle): every point and polygon case, unchecked geometry, Z and an EWKB SRID decoding as
// Velox decodes them. ST_Contains(polygon, point) reaches the runtime as its converse ST_Within(point,
// polygon), and ST_Intersects(polygon, point) as ST_Intersects(point, polygon), so the emitted pairs are
// compared with both of Presto's columns of the predicate: a pair joins where Presto's outcome is true,
// and NULL joins no pair. Each divergence the oracle and the profile list holds its listed Presto outcome
// and joins where cuGeo's listed answer is true; an unlisted Presto error fails.
void prestoOracle(memory::MemoryPool* pool, uint64_t page, size_t batch, uint32_t predicate) {
  using presto_join_oracle::Outcome;
  const bool within = predicate == CUGEO_GEOMETRY_PREDICATE_WITHIN;
  const auto kind = within ? presto_join_oracle::Predicate::kWithin : presto_join_oracle::Predicate::kIntersects;
  const char* name = within ? "Within/Contains" : "Intersects";
  std::array<std::vector<std::pair<int32_t, int32_t>>, 2> expected;
  for (const auto& pair : presto_join_oracle::kPairs) {
    const auto listed = std::find_if(std::begin(presto_join_oracle::kDivergences), std::end(presto_join_oracle::kDivergences),
        [&](const auto& d) { return d.predicate == kind && d.point == pair.point && d.polygon == pair.polygon; });
    const bool divergent = listed != std::end(presto_join_oracle::kDivergences);
    const std::array<Outcome, 2> outcomes = within ? std::array{pair.within, pair.contains}
                                                   : std::array{pair.intersects, pair.intersects_converse};
    VELOX_CHECK(!divergent || (outcomes[0] == listed->presto && outcomes[1] == listed->presto),
        "a divergence without its listed Presto outcome: {} point {} polygon {}", name,
        presto_join_oracle::kPoints[pair.point].name, presto_join_oracle::kPolygons[pair.polygon].name);
    for (size_t column = 0; column < 2; ++column) {
      VELOX_CHECK(divergent || outcomes[column] != Outcome::kError, "an unlisted Presto error: {} point {} polygon {}", name,
          presto_join_oracle::kPoints[pair.point].name, presto_join_oracle::kPolygons[pair.polygon].name);
      if (divergent ? listed->cugeo : outcomes[column] == Outcome::kTrue) expected[column].emplace_back(pair.point, pair.polygon);
    }
  }
  const uint32_t point = 1u << (CUGEO_GEOMETRY_FAMILY_POINT - 1), polygon = 1u << (CUGEO_GEOMETRY_FAMILY_POLYGON - 1);
  std::array<std::vector<CuGeoGeometryFragmentField>, 2> fields{
      std::vector<CuGeoGeometryFragmentField>{{11, 7, 1, point, CUGEO_GEOMETRY_ASSURANCE_MISSING}, {3001, 2, 1, 0, 0}},
      std::vector<CuGeoGeometryFragmentField>{{12, 7, 1, polygon, CUGEO_GEOMETRY_ASSURANCE_MISSING}, {3002, 2, 1, 0, 0}}};
  cugeo::geometry::velox::JoinLimits limits;
  limits.pageRows = page;
  auto join = std::make_shared<cugeo::geometry::velox::SpatialJoinNode>("presto-join",
      cases(pool, presto_join_oracle::kPoints, batch, "presto-points"),
      cases(pool, presto_join_oracle::kPolygons, batch, "presto-polygons"), fields, std::array<uint32_t, 2>{0, 0},
      predicate, CUGEO_GEOMETRY_JOIN_INNER, std::vector<CuGeoGeometryProjection>{{0, 1}, {1, 1}},
      std::vector<std::string>{"point_occ", "polygon_occ"}, limits, std::make_shared<cugeo::geometry::velox::JoinObservations>(),
      CUGEO_GEOMETRY_PROFILE_PRESTO);
  auto context = core::QueryCtx::Builder()
      .queryConfig(core::QueryConfig{{{cudf_velox::CudfFromVelox::kGpuBatchSizeRows, std::to_string(batch)}}})
      .build();
  auto task = exec::Task::create("presto-spatial-join", core::PlanFragment{join}, 0, std::move(context),
      exec::Task::ExecutionMode::kSerial);
  std::vector<std::pair<int32_t, int32_t>> actual;
  cugeo::geometry::velox::test::consumePages(task, [&](const RowVectorPtr& output) {
    for (vector_size_t row = 0; row < output->size(); ++row)
      actual.emplace_back(output->childAt(0)->as<FlatVector<int32_t>>()->valueAt(row),
                          output->childAt(1)->as<FlatVector<int32_t>>()->valueAt(row));
  });
  std::sort(actual.begin(), actual.end());
  VELOX_CHECK(actual == expected[0], "the Presto {} pairs differ", within ? "Within" : "Intersects");
  VELOX_CHECK(actual == expected[1], "the Presto {} pairs differ", within ? "Contains" : "converse Intersects");
  std::cout << "GPU Presto " << name << " oracle pairs; page=" << page << "; batch=" << batch << ": PASS\n";
}
} // namespace
int main(int argc, char** argv) {
  return cugeo::geometry::velox::test::runEmbedding([&] {
    folly::Init init(&argc, &argv, folly::InitOptions{}.useGFlags(false));
    VELOX_CHECK(::cudf::config_default_pinned_memory_resource({size_t{0}}));
    memory::MemoryManager::initialize({});
    auto pool = cugeo::geometry::velox::test::keepAlive(memory::memoryManager()->addLeafPool("device-spatial-fixture"));
    aggregate::prestosql::registerCountAggregate({"count"}, false, false);
    auto& config = cudf_velox::CudfConfig::getInstance();
    config.allowCpuFallback = false; config.memoryResource = "async";
    cudf_velox::registerCudf(); cugeo::geometry::velox::registerCuGeo();
    for (auto [page, batch] : {std::pair{1, 3}, {2, 7}, {8, 1}}) {
      run(pool.get(), page, batch, false); run(pool.get(), page, batch, true);
      for (auto predicate : {CUGEO_GEOMETRY_PREDICATE_WITHIN, CUGEO_GEOMETRY_PREDICATE_INTERSECTS})
        prestoOracle(pool.get(), page, batch, predicate);
    }
    return 0;
  });
}
