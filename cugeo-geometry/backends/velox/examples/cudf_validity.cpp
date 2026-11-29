// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Invalid-polygon expectations are the stored SQL capture in
// backends/cuda/tests/validity. Fragments admit Point/Polygon only;
// MultiPolygon coverage belongs to the SDK and SQL fixture consumers.
#include <cugeo/geometry/velox/registration/function.h>
#include <cugeo/geometry/velox/registration/join.h>
#include <cugeo/geometry/velox/registration/registration.h>
#include "embedding.h"
#include <cudf/utilities/pinned_memory.hpp>
#include <folly/init/Init.h>
#include <velox/core/QueryCtx.h>
#include <velox/exec/PlanNodeStats.h>
#include <velox/exec/Task.h>
#include <velox/experimental/cudf/CudfConfig.h>
#include <velox/experimental/cudf/exec/CudfConversion.h>
#include <velox/experimental/cudf/exec/ToCudf.h>
#include <velox/vector/FlatVector.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>

namespace {
using namespace facebook::velox;
using Table = std::vector<std::vector<std::string>>;

Table table(const std::string& path) {
  std::ifstream in(path);
  VELOX_CHECK(bool(in), "cannot open {}", path);
  Table rows;
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    for (std::string field; std::getline(stream, field, '\t');) fields.push_back(field);
    rows.push_back(std::move(fields));
  }
  VELOX_CHECK(!rows.empty(), "{} has no rows", path);
  return rows;
}
std::vector<std::string> split(const std::string& text, char separator) {
  std::vector<std::string> out;
  std::stringstream stream(text);
  for (std::string item; std::getline(stream, item, separator);) out.push_back(item);
  return out;
}
void u32(std::string& out, uint32_t value) { for (int i = 0; i < 4; ++i) out.push_back((value >> (8*i)) & 255); }
void f64(std::string& out, double value) {
  uint64_t bits; std::memcpy(&bits, &value, 8);
  for (int i = 0; i < 8; ++i) out.push_back((bits >> (8*i)) & 255);
}
std::string point(double x, double y) { std::string out(1, '\1'); u32(out, 1); f64(out, x); f64(out, y); return out; }
std::string polygon(const std::string& rings) {
  std::string out(1, '\1'); u32(out, 3);
  const auto list = split(rings, ';'); u32(out, list.size());
  for (const auto& ring : list) {
    const auto vertices = split(ring, ','); u32(out, vertices.size());
    for (const auto& vertex : vertices) {
      std::stringstream stream(vertex); double x = 0, y = 0; stream >> x >> y; f64(out, x); f64(out, y);
    }
  }
  return out;
}
// The fixture's `rings` column: parts separated by '|', rings by ';'.
std::string wkb(const std::string& rings) {
  const auto parts = split(rings, '|');
  if (parts.size() == 1) return polygon(parts[0]);
  std::string out(1, '\1'); u32(out, 6); u32(out, parts.size());
  for (const auto& part : parts) out += polygon(part);
  return out;
}
struct Shape { int64_t id; bool polygon; std::string wkb; };
struct Fixture {
  std::vector<Shape> shapes;
  std::vector<std::pair<double, double>> grid, distancePoints;
  std::map<int64_t, std::string> location;
  std::map<int64_t, std::vector<std::string>> unary;
  std::map<std::pair<int64_t, size_t>, double> distance;
  double scale = 0;  // The largest coordinate magnitude over the Polygon shapes and distance Points.
  explicit Fixture(const std::string& directory) {
    for (const auto& row : table(directory + "/shapes.tsv")) {
      shapes.push_back({std::stoll(row[0]), row[3].find('|') == std::string::npos, wkb(row[3])});
      if (!shapes.back().polygon) continue;
      std::string text = row[3];
      std::replace_if(text.begin(), text.end(), [](char c) { return c == '|' || c == ';' || c == ','; }, ' ');
      std::stringstream stream(text);
      for (double coordinate; stream >> coordinate;) scale = std::max(scale, std::abs(coordinate));
    }
    for (const auto& row : table(directory + "/points.tsv"))
      (row[0] == "grid" ? grid : distancePoints).emplace_back(std::stod(row[2]), std::stod(row[3]));
    for (const auto& [x, y] : distancePoints) scale = std::max({scale, std::abs(x), std::abs(y)});
    for (const auto& row : table(directory + "/grid.tsv")) location[std::stoll(row[0])] = row[1];
    for (const auto& row : table(directory + "/unary.tsv")) unary[std::stoll(row[0])] = row;
    // An EMPTY shape's distance is NULL: empty text, which getline leaves out
    // as the row's last field.
    for (const auto& row : table(directory + "/distance.tsv"))
      if (row.size() > 2 && !row[2].empty())
        distance[{std::stoll(row[0]), std::stoul(row[1])}] = std::stod(row[2]);
    for (const auto& [id, text] : location) VELOX_CHECK_EQ(text.size(), grid.size(), "grid row {}", id);
  }
};

RowVectorPtr geometryRows(memory::MemoryPool* pool, const std::vector<std::pair<int64_t, std::string>>& rows) {
  auto type = ROW({"id", "geometry"}, {BIGINT(), VARBINARY()});
  auto output = BaseVector::create<RowVector>(type, rows.size(), pool);
  for (size_t i = 0; i < rows.size(); ++i) {
    output->childAt(0)->as<FlatVector<int64_t>>()->set(i, rows[i].first);
    output->childAt(1)->as<FlatVector<StringView>>()->set(i, StringView(rows[i].second));
  }
  return output;
}

// Within(point, shape) holds exactly where the fixture locates the Point in
// the shape's interior.
void within(memory::MemoryPool* pool, const Fixture& fixture, uint32_t assurance, size_t batch,
    uint64_t page) {
  std::vector<std::pair<int64_t, std::string>> points, shapes;
  for (size_t i = 0; i < fixture.grid.size(); ++i) points.emplace_back(i, point(fixture.grid[i].first, fixture.grid[i].second));
  std::vector<std::pair<int64_t, int64_t>> expected;
  for (const auto& shape : fixture.shapes) {
    if (!shape.polygon) continue;
    shapes.emplace_back(shape.id, shape.wkb);
    const auto& text = fixture.location.at(shape.id);
    for (size_t i = 0; i < text.size(); ++i) if (text[i] == 'I') expected.emplace_back(i, shape.id);
  }
  std::vector<RowVectorPtr> inputs;
  for (size_t begin = 0; begin < points.size(); begin += batch)
    inputs.push_back(geometryRows(pool, {points.begin() + begin, points.begin() + std::min(points.size(), begin + batch)}));
  auto left = std::make_shared<core::ValuesNode>("grid", inputs);
  auto right = std::make_shared<core::ValuesNode>("shapes", std::vector<RowVectorPtr>{geometryRows(pool, shapes)});
  std::array<std::vector<CuGeoGeometryFragmentField>, 2> fields{
      std::vector<CuGeoGeometryFragmentField>{{1, CUGEO_GEOMETRY_FIELD_INT64, 0, CUGEO_GEOMETRY_FAMILY_NONE, CUGEO_GEOMETRY_ASSURANCE_MISSING},
          {2, CUGEO_GEOMETRY_FIELD_GEOMETRY, 0, (1u << (CUGEO_GEOMETRY_FAMILY_POINT - 1)), assurance}},
      std::vector<CuGeoGeometryFragmentField>{{1, CUGEO_GEOMETRY_FIELD_INT64, 0, CUGEO_GEOMETRY_FAMILY_NONE, CUGEO_GEOMETRY_ASSURANCE_MISSING},
          {2, CUGEO_GEOMETRY_FIELD_GEOMETRY, 0, (1u << (CUGEO_GEOMETRY_FAMILY_POLYGON - 1)), assurance}}};
  cugeo::geometry::velox::JoinLimits limits;
  limits.pageRows = page;
  auto observed = std::make_shared<cugeo::geometry::velox::JoinObservations>();
  core::PlanNodePtr plan = std::make_shared<cugeo::geometry::velox::SpatialJoinNode>("within", left, right, fields,
      std::array<uint32_t, 2>{1, 1}, CUGEO_GEOMETRY_PREDICATE_WITHIN, CUGEO_GEOMETRY_JOIN_INNER,
      std::vector<CuGeoGeometryProjection>{{0, 0}, {1, 0}}, std::vector<std::string>{"point", "shape"}, limits, observed);
  auto context = core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, std::to_string(batch)}}}).build();
  auto task = exec::Task::create("validity-within", core::PlanFragment{plan}, 0, std::move(context),
      exec::Task::ExecutionMode::kSerial);
  std::vector<std::pair<int64_t, int64_t>> actual;
  cugeo::geometry::velox::test::consumeRows(task,[&](const RowVectorPtr& output,vector_size_t i) {
      actual.emplace_back(output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i),
                          output->childAt(1)->as<FlatVector<int64_t>>()->valueAt(i));
  });
  std::sort(actual.begin(), actual.end()); std::sort(expected.begin(), expected.end());
  std::vector<std::pair<int64_t, int64_t>> missing, extra;
  std::set_difference(expected.begin(), expected.end(), actual.begin(), actual.end(), std::back_inserter(missing));
  std::set_difference(actual.begin(), actual.end(), expected.begin(), expected.end(), std::back_inserter(extra));
  for (const auto& [p, s] : missing) std::cerr << "missing Within(grid " << p << ", shape " << s << ")\n";
  for (const auto& [p, s] : extra) std::cerr << "extra Within(grid " << p << ", shape " << s << ")\n";
  VELOX_CHECK(actual == expected, "Within rows differ from the PostGIS fixture");
  VELOX_CHECK_EQ(observed->pairs.load(), expected.size());
  const auto stats = exec::toPlanStats(task->taskStats());
  VELOX_CHECK(stats.at("within").operatorStats.count("CuGeoSpatialProbe"));
  std::cout << "Within grid x " << shapes.size() << " Polygon shapes, " << (assurance == CUGEO_GEOMETRY_ASSURANCE_MISSING ? "MISSING" : "INVALID") << "; batch=" << batch << " page=" << page
            << ": " << expected.size() << " rows exact\n";
}

// ST_Area, ST_XMin, ST_NPoints and ST_Distance over each (Polygon shape,
// distance Point) row; Distance is compared within the contract band 2^-45 S + 2^-510.
void measures(memory::MemoryPool* pool, const Fixture& fixture, uint32_t assurance, size_t batch) {
  struct Row { int64_t shape; size_t point; const std::string* wkb; std::string probe; };
  std::vector<Row> rows;
  for (const auto& shape : fixture.shapes)
    if (shape.polygon) for (size_t k = 0; k < fixture.distancePoints.size(); ++k)
      rows.push_back({shape.id, k, &shape.wkb, point(fixture.distancePoints[k].first, fixture.distancePoints[k].second)});
  auto type = ROW({"row", "shape", "probe"}, {BIGINT(), VARBINARY(), VARBINARY()});
  std::vector<RowVectorPtr> inputs;
  for (size_t begin = 0; begin < rows.size(); begin += batch) {
    const auto end = std::min(rows.size(), begin + batch);
    auto input = BaseVector::create<RowVector>(type, end - begin, pool);
    for (size_t row = begin; row < end; ++row) {
      input->childAt(0)->as<FlatVector<int64_t>>()->set(row - begin, row);
      input->childAt(1)->as<FlatVector<StringView>>()->set(row - begin, StringView(*rows[row].wkb));
      input->childAt(2)->as<FlatVector<StringView>>()->set(row - begin, StringView(rows[row].probe));
    }
    inputs.push_back(std::move(input));
  }
  std::vector<CuGeoGeometryFragmentField> fields{{91, CUGEO_GEOMETRY_FIELD_INT64, 0, CUGEO_GEOMETRY_FAMILY_NONE, CUGEO_GEOMETRY_ASSURANCE_MISSING},
      {7, CUGEO_GEOMETRY_FIELD_GEOMETRY, 0, (1u << (CUGEO_GEOMETRY_FAMILY_POLYGON - 1)), assurance},
      {501, CUGEO_GEOMETRY_FIELD_GEOMETRY, 0, (1u << (CUGEO_GEOMETRY_FAMILY_POINT - 1)), assurance}};
  core::PlanNodePtr plan = std::make_shared<core::ValuesNode>("rows", std::move(inputs));
  for (auto [name, operation, arguments, kind] : {std::tuple{"area", CUGEO_GEOMETRY_FUNCTION_AREA, std::vector<uint32_t>{1}, CUGEO_GEOMETRY_FIELD_FLOAT64},
           {"xmin", CUGEO_GEOMETRY_FUNCTION_XMIN, std::vector<uint32_t>{1}, CUGEO_GEOMETRY_FIELD_FLOAT64},
           {"npoints", CUGEO_GEOMETRY_FUNCTION_NPOINTS, std::vector<uint32_t>{1}, CUGEO_GEOMETRY_FIELD_INT32},
           {"distance", CUGEO_GEOMETRY_FUNCTION_DISTANCE, std::vector<uint32_t>{1, 2}, CUGEO_GEOMETRY_FIELD_FLOAT64}}) {
    plan = std::make_shared<cugeo::geometry::velox::SpatialFunctionNode>(name, plan, fields, operation, arguments, name);
    fields.push_back({uint32_t(1000 + fields.size()), uint32_t(kind), 1, CUGEO_GEOMETRY_FAMILY_NONE, CUGEO_GEOMETRY_ASSURANCE_MISSING});
  }
  auto context = core::QueryCtx::Builder().queryConfig(core::QueryConfig{{
      {cudf_velox::CudfFromVelox::kGpuBatchSizeRows, std::to_string(batch)}}}).build();
  auto task = exec::Task::create("validity-measures", core::PlanFragment{plan}, 0, std::move(context),
      exec::Task::ExecutionMode::kSerial);
  std::vector<bool> seen(rows.size(), false);
  std::string failures;
  cugeo::geometry::velox::test::consumeRows(task,[&](const RowVectorPtr& output,vector_size_t i) {
    const auto index = output->childAt(0)->as<FlatVector<int64_t>>()->valueAt(i);
    VELOX_CHECK(index >= 0 && size_t(index) < rows.size() && !seen[index]); seen[index] = true;
    const auto& row = rows[index];
    const auto& unary = fixture.unary.at(row.shape);
    const std::map<std::string, double> want{{"area", std::stod(unary[1])}, {"npoints", std::stod(unary[2])},
        {"xmin", std::stod(unary[3])}, {"distance", fixture.distance.at({row.shape, row.point})}};
    for (const auto& [name, value] : want) {
      auto column = output->childAt(plan->outputType()->getChildIdx(name));
      VELOX_CHECK(!column->isNullAt(i), "{} of shape {} is NULL", name, row.shape);
      const double got = column->typeKind() == TypeKind::INTEGER ? column->as<FlatVector<int32_t>>()->valueAt(i)
                                                                 : column->as<FlatVector<double>>()->valueAt(i);
      const bool matches = name == "distance"
          ? std::isfinite(got) && std::isfinite(value) &&
                std::abs(got - value) <= std::ldexp(fixture.scale, -45) + std::ldexp(1., -510)
          : got == value;
      if (!matches) {
        std::ostringstream message;
        message << "\n  " << name << "(shape " << row.shape << ", point " << row.point
                << "): " << std::setprecision(std::numeric_limits<double>::max_digits10) << got << ", PostGIS " << value;
        failures += message.str();
      }
    }
  });
  VELOX_CHECK(failures.empty(), "measures differ from the PostGIS fixture{}", failures);
  for (bool row : seen) VELOX_CHECK(row, "lost row in the measure projection");
  const auto stats = exec::toPlanStats(task->taskStats());
  for (const auto* name : {"area", "xmin", "npoints", "distance"})
    VELOX_CHECK(stats.at(name).operatorStats.count("CuGeoSpatialFunction"));
  std::cout << "area/xmin/npoints/distance of Polygon shapes, "
            << (assurance == CUGEO_GEOMETRY_ASSURANCE_MISSING ? "MISSING" : "INVALID") << "; batch=" << batch << ": " << rows.size() << " rows checked (distance within the contract band)\n";
}
} // namespace

int main(int argc, char** argv) {
  return cugeo::geometry::velox::test::runEmbedding([&] {
    VELOX_CHECK_EQ(argc, 2, "usage: cugeo_geometry_velox_cudf_validity <backends/cuda/tests/validity>");
    const std::string directory = argv[1];
    int args = 1;
    folly::Init init(&args, &argv, folly::InitOptions{}.useGFlags(false));
    VELOX_CHECK(::cudf::config_default_pinned_memory_resource({size_t{0}}));
    memory::MemoryManager::initialize({});
    auto pool = cugeo::geometry::velox::test::keepAlive(memory::memoryManager()->addLeafPool("validity-fixture"));
    auto& config = cudf_velox::CudfConfig::getInstance();
    config.allowCpuFallback = false; config.memoryResource = "async";
    cudf_velox::registerCudf(); cugeo::geometry::velox::registerCuGeo();
    const Fixture fixture(directory);
    for (const uint32_t assurance : {CUGEO_GEOMETRY_ASSURANCE_MISSING, CUGEO_GEOMETRY_ASSURANCE_INVALID}) {
      for (auto [batch, page] : {std::pair<size_t, uint64_t>{4225, 1u << 20}, {1000, 97}})
        within(pool.get(), fixture, assurance, batch, page);
      for (size_t batch : {7, 266}) measures(pool.get(), fixture, assurance, batch);
    }
    return 0;
  });
}
