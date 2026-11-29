// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "arrow_schema_metadata.hpp"
#include "api_boundary.hpp"
#include "support/expect_status.hpp"
#include "support/failing_resource.hpp"
#include "support/self_test.hpp"

#include <array>
#include <map>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory_resource>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <algorithm>
#include <vector>

using cugeo::geometry::cudf::detail::ArrowFieldMetadataSpec;
using cugeo::geometry::cudf::detail::ArrowSchemaMetadataPatch;

namespace {

void release_schema(ArrowSchema* schema) { schema->release = nullptr; }

struct FakeSchema final {
  explicit FakeSchema(std::span<ArrowFieldMetadataSpec const> fields)
  {
    names.reserve(fields.size());
    formats.reserve(fields.size());
    children.resize(fields.size());
    pointers.reserve(fields.size());
    for (auto const& field : fields) {
      names.emplace_back(reinterpret_cast<char const*>(field.name.data()),
                         field.name.size());
      std::array<char, 32> storage{};
      formats.emplace_back(cugeo::geometry::cudf::detail::arrow_field_format(field, false, storage));
    }
    for (std::size_t index = 0; index < fields.size(); ++index) {
      children[index] = {formats[index].c_str(), names[index].c_str(), original_metadata,
                         index == 0 ? 0 : ARROW_FLAG_NULLABLE,
                         0, nullptr, nullptr, release_schema, nullptr};
      pointers.push_back(&children[index]);
    }
    root = {"+s", "", nullptr, 0, static_cast<std::int64_t>(fields.size()),
            pointers.empty() ? nullptr : pointers.data(), nullptr,
            release_schema, nullptr};
  }

  static inline char const original_metadata[] = "original";
  std::vector<std::string> names;
  std::vector<std::string> formats;
  std::vector<ArrowSchema> children;
  std::vector<ArrowSchema*> pointers;
  ArrowSchema root{};
};

std::uint32_t take_i32(std::span<char const> blob, std::size_t& offset)
{
  assert(offset <= blob.size() && blob.size() - offset >= 4);
  std::int32_t signed_value{};
  std::memcpy(&signed_value, blob.data() + offset, sizeof(signed_value));
  offset += 4;
  assert(signed_value >= 0);
  return static_cast<std::uint32_t>(signed_value);
}

std::string take_string(std::span<char const> blob, std::size_t& offset)
{
  auto const count = take_i32(blob, offset);
  assert(offset <= blob.size() && count <= blob.size() - offset);
  std::string result(blob.data() + offset, count);
  offset += count;
  return result;
}

std::vector<std::pair<std::string, std::string>> parse(
  std::span<char const> blob)
{
  std::size_t offset{};
  auto const count = take_i32(blob, offset);
  std::vector<std::pair<std::string, std::string>> result;
  for (std::uint32_t index = 0; index < count; ++index) {
    auto key = take_string(blob, offset);
    auto value = take_string(blob, offset);
    result.emplace_back(std::move(key), std::move(value));
  }
  assert(offset == blob.size());
  return result;
}

using cugeo::geometry::cudf::test::expect_status;
using cugeo::geometry::cudf::test::FailingResource;

std::vector<ArrowFieldMetadataSpec> fields()
{
  static std::array<std::uint8_t, 4> const duplicate_name{'n', 'a', 'm', 'e'};
  return {{7, CUGEO_GEOMETRY_CUDF_TYPE_INT32, 1, duplicate_name, {11, 12}, {13, 14}},
          {8, CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64, 0, duplicate_name, {15, 16}, {17, 18}}};
}

}

int main()
{
  cugeo::geometry::cudf::test::expect_status_self_test();
  auto specs = fields();
  expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, [&] {
    ArrowSchemaMetadataPatch rejected(nullptr, specs);
  });
  ArrowSchemaMetadataPatch patch(std::pmr::get_default_resource(), specs);
  FakeSchema schema(specs);
  schema.root.flags = ARROW_FLAG_NULLABLE;
  patch.validate_and_capture(schema.root);
  assert(patch.prepared() && !patch.committed() && patch.size() == 2);

  auto first = parse(patch.metadata(0));
  std::vector<std::pair<std::string, std::string>> const expected{
    {"spatial-cudf.field-id", "7"},
    {"spatial-cudf.column-owner-hi", "11"},
    {"spatial-cudf.column-owner-lo", "12"},
    {"spatial-cudf.column-version-hi", "13"},
    {"spatial-cudf.column-version-lo", "14"}};
  assert(first == expected);
  assert(patch.commit() && patch.committed());
  assert(!patch.commit());
  assert(schema.root.flags == 0);
  assert(schema.children[0].flags == ARROW_FLAG_NULLABLE);
  assert(schema.children[1].flags == 0);
  assert(schema.children[0].metadata == patch.metadata(0).data());
  assert(schema.children[1].metadata == patch.metadata(1).data());
  patch.restore();
  assert(!patch.committed());
  assert(schema.root.flags == ARROW_FLAG_NULLABLE);
  assert(schema.children[0].flags == 0);
  assert(schema.children[1].flags == ARROW_FLAG_NULLABLE);
  assert(schema.children[0].metadata == FakeSchema::original_metadata);
  patch.restore();

  expect_status(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                [&] { patch.validate_and_capture(schema.root); });

  {
    std::span<ArrowFieldMetadataSpec const> empty;
    ArrowSchemaMetadataPatch zero(std::pmr::get_default_resource(), empty);
    FakeSchema zero_schema(empty);
    zero.validate_and_capture(zero_schema.root);
    assert(zero.commit());
    zero.restore();
  }
  {
    auto invalid = fields();
    static std::array<std::uint8_t, 3> const with_nul{'a', 0, 'b'};
    invalid[0].name = with_nul;
    expect_status(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, [&] {
      ArrowSchemaMetadataPatch rejected(std::pmr::get_default_resource(), invalid);
    });
    invalid = fields();
    invalid[0].logical_type = CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
    expect_status(CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH, [&] {
      ArrowSchemaMetadataPatch rejected(std::pmr::get_default_resource(), invalid);
    });
    invalid = fields();
    invalid[0].column_owner = {};
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
      ArrowSchemaMetadataPatch rejected(std::pmr::get_default_resource(), invalid);
    });
  }
  {
    auto hostile = fields();
    ArrowSchemaMetadataPatch checked(std::pmr::get_default_resource(), hostile);
    FakeSchema malformed(hostile);
    malformed.children[1].format = "i";
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                  [&] { checked.validate_and_capture(malformed.root); });
    malformed.children[1].format = "g";
    checked.validate_and_capture(malformed.root);
    assert(checked.commit());
    checked.restore();
  }
  {
    auto hostile = fields();
    ArrowSchemaMetadataPatch checked(std::pmr::get_default_resource(), hostile);
    FakeSchema malformed(hostile);
    malformed.children[0].name = "renamed";
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                  [&] { checked.validate_and_capture(malformed.root); });
  }
  {
    auto hostile = fields();
    ArrowSchemaMetadataPatch checked(std::pmr::get_default_resource(), hostile);
    FakeSchema malformed(hostile);
    malformed.children[0].flags = ARROW_FLAG_MAP_KEYS_SORTED;
    expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                  [&] { checked.validate_and_capture(malformed.root); });
  }

  {
    // Every result type: libcudf's format, the published format and the
    // type-dependent metadata after the five identity entries. A geometry
    // field's SRID is GeoArrow's opaque "srid" CRS, a string (GeoArrow
    // extension-types.md, "crs" and "crs_type").
    static std::array<std::uint8_t, 1> const x{'x'};
    auto spec = [](std::uint32_t type, std::uint32_t layout = 0, std::int32_t precision = 0,
                   std::int32_t scale = 0, std::uint32_t unit = 0, std::uint32_t utc = 0,
                   std::uint32_t geometry_type = 0, std::int32_t srid = 0,
                   std::uint32_t decimal_width = 0) {
      return ArrowFieldMetadataSpec{9, type, 1, x, {1, 2}, {3, 4}, layout, precision,
                                    scale, unit, utc, geometry_type, srid, decimal_width};
    };
    auto decimal128 = [&](std::int32_t precision, std::int32_t scale) {
      return spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, precision, scale, 0, 0, 0, 0, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128);
    };
    auto geoarrow = [&](std::uint32_t geometry_type, std::int32_t srid = 0) {
      return spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, 0, 0, 0, 0, geometry_type,
                  srid);
    };
    // An EWKB field of unknown CRS and the SRID its rows publish.
    auto unknown_ewkb = [&](std::int32_t srid) {
      auto field = spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, 0, 0, 0, 0, 0, srid);
      field.geometry_crs_state = CUGEO_GEOMETRY_CUDF_GEOMETRY_CRS_NULL;
      return field;
    };
    struct Case {
      ArrowFieldMetadataSpec field;
      std::string_view cudf, published;
      std::vector<std::pair<std::string, std::string>> extra;
    };
    std::vector<Case> const cases{
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN), "b", "b", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_INT32), "i", "i", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_INT64), "l", "l", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64), "g", "g", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_DATE), "tdD", "tdD", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE), "tsm:", "tsm:", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND,
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE), "tsu:UTC", "tsu:UTC", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_DURATION, 0, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND), "tDm", "tDm", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_DURATION, 0, 0, 0, CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND), "tDu", "tDu", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 18, 6), "d:18,6,64", "d:18,6,64", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 1, 0), "d:1,0,64", "d:1,0,64", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 19, 0), "d:19,0", "d:19,0", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 38, 38), "d:38,38", "d:38,38", {}},
      {decimal128(1, 0), "d:1,0", "d:1,0", {}},
      {decimal128(18, 6), "d:18,6", "d:18,6", {}},
      {decimal128(38, 2), "d:38,2", "d:38,2", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_TEXT, CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT), "U", "U", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_NUMERIC, CUGEO_GEOMETRY_CUDF_LAYOUT_UTF8_TEXT), "U", "U",
       {{"spatial-cudf.logical-type", "numeric"}}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_BINARY, CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL), "U", "Z", {}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR), "U", "Z",
       {{"spatial-cudf.geometry-encoding", "ewkb"}}},
      {unknown_ewkb(0), "U", "Z",
       {{"ARROW:extension:name", "geoarrow.wkb"}, {"ARROW:extension:metadata", R"({"crs":null})"},
        {"spatial-cudf.geometry-encoding", "ewkb"}}},
      {unknown_ewkb(4326), "U", "Z", {{"spatial-cudf.geometry-encoding", "ewkb"}}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB), "U", "Z",
       {{"ARROW:extension:name", "geoarrow.wkb"}, {"ARROW:extension:metadata", "{}"}}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB), "U", "Z",
       {{"ARROW:extension:name", "geoarrow.wkb"}, {"ARROW:extension:metadata", R"({"edges":"spherical"})"},
        {"spatial-cudf.logical-type", "geography"}}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR, 0, 0, 0, 0, 0, 4326), "U", "Z",
       {{"spatial-cudf.geometry-encoding", "ewkb"}, {"spatial-cudf.logical-type", "geography"},
        {"ARROW:extension:name", "geoarrow.wkb"},
        {"ARROW:extension:metadata", R"({"edges":"spherical","crs":"4326","crs_type":"srid"})"}}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW, 0, 0, 0, 0, 1, 4326), "+s", "+s",
       {{"ARROW:extension:name", "geoarrow.point"},
        {"ARROW:extension:metadata", R"({"edges":"spherical","crs":"4326","crs_type":"srid"})"},
        {"spatial-cudf.logical-type", "geography"}}},
      {geoarrow(1), "+s", "+s",
       {{"ARROW:extension:name", "geoarrow.point"}, {"ARROW:extension:metadata", "{}"}}},
      {geoarrow(2002), "+s", "+L",
       {{"ARROW:extension:name", "geoarrow.linestring"}, {"ARROW:extension:metadata", "{}"}}},
      {geoarrow(1003), "+s", "+L",
       {{"ARROW:extension:name", "geoarrow.polygon"}, {"ARROW:extension:metadata", "{}"}}},
      {geoarrow(4), "+s", "+L",
       {{"ARROW:extension:name", "geoarrow.multipoint"}, {"ARROW:extension:metadata", "{}"}}},
      {geoarrow(3005), "+s", "+L",
       {{"ARROW:extension:name", "geoarrow.multilinestring"},
        {"ARROW:extension:metadata", "{}"}}},
      {geoarrow(6), "+s", "+L",
       {{"ARROW:extension:name", "geoarrow.multipolygon"}, {"ARROW:extension:metadata", "{}"}}},
      {spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, 0, 0, 0, 0, 0, 4326), "U", "Z",
       {{"ARROW:extension:name", "geoarrow.wkb"},
        {"ARROW:extension:metadata", R"({"crs":"4326","crs_type":"srid"})"}}},
      {geoarrow(1, 3857), "+s", "+s",
       {{"ARROW:extension:name", "geoarrow.point"},
        {"ARROW:extension:metadata", R"({"crs":"3857","crs_type":"srid"})"}}},
      {geoarrow(6, 2147483647), "+s", "+L",
       {{"ARROW:extension:name", "geoarrow.multipolygon"},
        {"ARROW:extension:metadata", R"({"crs":"2147483647","crs_type":"srid"})"}}},
    };
    // The nested GeoArrow children of each published type, depth first: the
    // format and name of each node below the field (api.h
    // cugeo_geometry_cudf_result_export_arrow_device).
    auto nested = [](ArrowSchema const& field) {
      std::vector<std::string> out;
      auto walk = [&](auto const& self, ArrowSchema const& node) -> void {
        for (std::int64_t k = 0; k < node.n_children; ++k) {
          auto const& child = *node.children[k];
          assert(child.flags == 0 && child.metadata == nullptr && child.release != nullptr);
          out.push_back(std::string{child.format} + ":" + child.name);
          self(self, child);
        }
      };
      walk(walk, field);
      return out;
    };
    std::map<std::uint32_t, std::vector<std::string>> const trees{
      {1, {"g:x", "g:y"}},
      {2002, {"+s:vertices", "g:x", "g:y", "g:m"}},
      {1003, {"+L:rings", "+s:vertices", "g:x", "g:y", "g:z"}},
      {4, {"+s:points", "g:x", "g:y"}},
      {3005, {"+L:linestrings", "+s:vertices", "g:x", "g:y", "g:z", "g:m"}},
      {6, {"+L:polygons", "+L:rings", "+s:vertices", "g:x", "g:y"}},
    };
    for (auto const& item : cases) {
      std::array<char, 32> storage{};
      assert(cugeo::geometry::cudf::detail::arrow_field_format(item.field, false, storage) == item.cudf);
      assert(cugeo::geometry::cudf::detail::arrow_field_format(item.field, true, storage) ==
             item.published);
      std::array<ArrowFieldMetadataSpec, 1> one{item.field};
      ArrowSchemaMetadataPatch typed(std::pmr::get_default_resource(), one);
      FakeSchema typed_schema(one);
      typed.validate_and_capture(typed_schema.root);
      auto const entries = parse(typed.metadata(0));
      assert(entries.size() == 5 + item.extra.size());
      assert(std::equal(item.extra.begin(), item.extra.end(), entries.begin() + 5));
      auto const* original = typed_schema.children[0].format;
      assert(typed.commit());
      assert(std::string_view{typed_schema.children[0].format} == item.published);
      auto const tree = trees.find(item.field.geometry_type);
      assert(nested(typed_schema.children[0]) ==
             (tree == trees.end() ? std::vector<std::string>{} : tree->second));
      typed.restore();
      assert(typed_schema.children[0].format == original);
      assert(typed_schema.children[0].n_children == 0 &&
             typed_schema.children[0].children == nullptr);
    }
    for (auto const& bad : {geoarrow(1, -4326),
                            spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_WKB, 0, 0, 0, 0, 0,
                                 -1)}) {
      std::array<ArrowFieldMetadataSpec, 1> one{bad};
      expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
        ArrowSchemaMetadataPatch negative(std::pmr::get_default_resource(), one);
      });
      expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
        (void)cugeo::geometry::cudf::detail::arrow_type_metadata(std::pmr::get_default_resource(), bad);
      });
    }
    for (auto const& bad : {spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 39, 0), spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 0, 0),
                           spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 4, 5), spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 4, -1),
                           spec(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL, 0, 4, 0, 0, 0, 0, 0, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128 + 1),
                           spec(CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP, 0, 0, 0, 0, CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE),
                           spec(CUGEO_GEOMETRY_CUDF_TYPE_DURATION),
                           spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL),
                           spec(CUGEO_GEOMETRY_CUDF_TYPE_GEOGRAPHY, CUGEO_GEOMETRY_CUDF_LAYOUT_CANONICAL), geoarrow(0),
                           geoarrow(7), geoarrow(4001)}) {
      std::array<char, 32> storage{};
      expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
        (void)cugeo::geometry::cudf::detail::arrow_field_format(bad, true, storage);
      });
    }
  }

  using cugeo::geometry::cudf::detail::arrow_device_export_bytes;
  auto field = [](std::uint32_t type, std::uint32_t layout = 0) {
    ArrowFieldMetadataSpec value{};
    value.logical_type = type;
    value.layout = layout;
    return value;
  };
  std::array<ArrowFieldMetadataSpec, 4> offsets{
    field(CUGEO_GEOMETRY_CUDF_TYPE_TEXT), field(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_SIDECAR),
    field(CUGEO_GEOMETRY_CUDF_TYPE_DATE), field(CUGEO_GEOMETRY_CUDF_TYPE_GEOMETRY, CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW)};
  assert(arrow_device_export_bytes(0, offsets) == 16);
  assert(arrow_device_export_bytes(5, offsets) == 0);
  std::array<ArrowFieldMetadataSpec, 2> ordinary{field(CUGEO_GEOMETRY_CUDF_TYPE_INT32),
                                                 field(CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64)};
  assert(arrow_device_export_bytes(9, ordinary) == 0);
  std::array<ArrowFieldMetadataSpec, 2> boolean{field(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN),
                                                field(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN)};
  assert(arrow_device_export_bytes(0, boolean) == 0);
  assert(arrow_device_export_bytes(1, boolean) == 132);
  assert(arrow_device_export_bytes(512, boolean) == 132);
  assert(arrow_device_export_bytes(513, boolean) == 260);
  expect_status(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, [&] {
    (void)arrow_device_export_bytes(
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()) + 1,
      boolean);
  });
  // A Decimal the export widens owns 16 bytes per row; one stored at its
  // published width owns none.
  auto decimal = [&](std::int32_t precision, std::uint32_t width) {
    auto value = field(CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL);
    value.decimal_precision = precision;
    value.decimal_width = width;
    return value;
  };
  std::array<ArrowFieldMetadataSpec, 4> decimals{
    decimal(18, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_BY_PRECISION), decimal(38, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128),
    decimal(1, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128), decimal(18, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128)};
  assert(arrow_device_export_bytes(0, decimals) == 0);
  assert(arrow_device_export_bytes(10, decimals) == 320);
  std::array<ArrowFieldMetadataSpec, 3> mixed{decimal(18, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128),
                                              field(CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN), field(CUGEO_GEOMETRY_CUDF_TYPE_TEXT)};
  assert(arrow_device_export_bytes(10, mixed) == 160 + 64 + 4);
  expect_status(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, [&] {
    std::array<ArrowFieldMetadataSpec, 1> bad{decimal(18, CUGEO_GEOMETRY_CUDF_ARROW_DECIMAL_128 + 1)};
    (void)arrow_device_export_bytes(10, bad);
  });

  // Every construction allocation either fails cleanly or reaches success.
  bool failed = false;
  bool succeeded = false;
  for (std::size_t allowance = 0; allowance < 32 && !succeeded; ++allowance) {
    FailingResource resource(allowance, FailingResource::Refuse::from_then_on);
    try {
      {
        ArrowSchemaMetadataPatch candidate(&resource, specs);
        succeeded = true;
      }
    } catch (std::bad_alloc const&) {
      failed = true;
    }
    assert(resource.outstanding() == 0);
    assert(resource.outstanding_bytes() == 0);
  }
  assert(failed && succeeded);
}
