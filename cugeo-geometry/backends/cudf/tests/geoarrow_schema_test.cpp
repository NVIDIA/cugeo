// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geoarrow_schema.hpp"

#include "api_boundary.hpp"

#include <array>
#include <cassert>
#include <cstring>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using cugeo::geometry::cudf::detail::GeoArrowCoordinateLayout;
using cugeo::geometry::cudf::detail::GeoArrowDimensions;
using cugeo::geometry::cudf::detail::GeoArrowFamily;
using cugeo::geometry::cudf::detail::GeoArrowListLayout;
using cugeo::geometry::cudf::detail::GeoArrowOffsetWidth;
using cugeo::geometry::cudf::detail::GeoArrowWkbLayout;
using cugeo::geometry::cudf::detail::StatusError;
using cugeo::geometry::cudf::detail::arrow_metadata_value;
using cugeo::geometry::cudf::detail::recognize_geoarrow_layout;

namespace {

void append_i32(std::vector<char>& output, std::int32_t value)
{
  auto const old_size = output.size();
  output.resize(old_size + sizeof(value));
  std::memcpy(output.data() + old_size, &value, sizeof(value));
}

void append_text(std::vector<char>& output, std::string_view value)
{
  append_i32(output, static_cast<std::int32_t>(value.size()));
  output.insert(output.end(), value.begin(), value.end());
}

std::vector<char> metadata(
    std::initializer_list<std::pair<std::string_view, std::string_view>> entries)
{
  std::vector<char> result;
  append_i32(result, static_cast<std::int32_t>(entries.size()));
  for (auto const& [key, value] : entries) {
    append_text(result, key);
    append_text(result, value);
  }
  return result;
}

struct Node final {
  explicit Node(std::string format_value, std::string name_value = {},
                std::int64_t flags = 0)
      : format(std::move(format_value)), name(std::move(name_value))
  {
    schema.format = format.c_str();
    schema.name = name.c_str();
    schema.flags = flags;
  }

  Node& add(std::unique_ptr<Node> child)
  {
    children.push_back(std::move(child));
    pointers.clear();
    for (auto const& value : children) pointers.push_back(&value->schema);
    schema.n_children = static_cast<std::int64_t>(pointers.size());
    schema.children = pointers.data();
    return *this;
  }

  std::string format;
  std::string name;
  ArrowSchema schema{};
  std::vector<std::unique_ptr<Node>> children;
  std::vector<ArrowSchema*> pointers;
};

std::unique_ptr<Node> interleaved(std::string dimensions)
{
  auto result = std::make_unique<Node>(
      "+w:" + std::to_string(dimensions.size()), "coordinates");
  result->add(std::make_unique<Node>("g", std::move(dimensions)));
  return result;
}

std::unique_ptr<Node> separated(
    std::initializer_list<std::string_view> dimensions)
{
  auto result = std::make_unique<Node>("+s", "coordinates");
  for (auto dimension : dimensions) {
    result->add(std::make_unique<Node>("g", std::string{dimension}));
  }
  return result;
}

std::unique_ptr<Node> list(std::unique_ptr<Node> child, bool large = false,
                           bool view = false)
{
  auto const* format = view ? (large ? "+vL" : "+vl")
                            : (large ? "+L" : "+l");
  auto result = std::make_unique<Node>(format, "nested");
  result->add(std::move(child));
  return result;
}

template <class Function>
void expect_malformed(Function&& function)
{
  try {
    function();
    assert(false);
  } catch (StatusError const& error) {
    assert(error.status() == CUGEO_GEOMETRY_CUDF_QUALIFICATION_MISMATCH);
  }
}

void check_family(std::string_view extension, GeoArrowFamily family,
                  std::uint8_t depth)
{
  auto root = interleaved("xy");
  for (std::uint8_t level = 0; level < depth; ++level) {
    root = list(std::move(root), level == 1);
  }
  auto blob = metadata({{"ARROW:extension:name", extension},
                        {"ARROW:extension:metadata", "{}"}});
  auto const result = recognize_geoarrow_layout(root->schema, blob);
  assert(result.has_value());
  assert(result->family == family);
  assert(result->coordinates == GeoArrowCoordinateLayout::interleaved);
  assert(result->dimensions == GeoArrowDimensions::xy);
  assert(result->offset_depth == depth);
  for (std::uint8_t level = 0; level < depth; ++level) {
    auto const expected = depth > 1 && level + 2 == depth
                            ? GeoArrowOffsetWidth::i64
                            : GeoArrowOffsetWidth::i32;
    assert(result->offset_widths[level] == expected);
    assert(result->list_layouts[level] == GeoArrowListLayout::offsets);
  }
}

}

int main()
{
  {
    auto blob = metadata({{"ordinary", "value"}});
    Node field{"g", "value"};
    assert(!recognize_geoarrow_layout(field.schema, blob).has_value());
    assert(!arrow_metadata_value(blob, "missing").has_value());
    assert(arrow_metadata_value(blob, "ordinary") == "value");
  }
  {
    auto blob = metadata({{"ARROW:extension:name", "geoarrow.wkb"}});
    constexpr std::array cases{
        std::pair{"z", GeoArrowWkbLayout::binary},
        std::pair{"Z", GeoArrowWkbLayout::large_binary},
        std::pair{"vz", GeoArrowWkbLayout::binary_view}};
    for (auto const& [format, expected] : cases) {
      Node field{format, "geometry", ARROW_FLAG_NULLABLE};
      auto const result = recognize_geoarrow_layout(field.schema, blob);
      assert(result.has_value());
      assert(result->family == GeoArrowFamily::wkb);
      assert(result->coordinates == GeoArrowCoordinateLayout::none);
      assert(result->dimensions == GeoArrowDimensions::unknown);
      assert(result->wkb == expected);
      assert(result->offset_depth == 0);
    }
    for (auto const* format : {"u", "vu", "+l"}) {
      Node field{format, "geometry"};
      expect_malformed(
          [&] { (void)recognize_geoarrow_layout(field.schema, blob); });
    }
    Node with_child{"z", "geometry"};
    with_child.add(std::make_unique<Node>("g", "invalid"));
    expect_malformed(
        [&] { (void)recognize_geoarrow_layout(with_child.schema, blob); });
  }

  check_family("geoarrow.point", GeoArrowFamily::point, 0);
  check_family("geoarrow.linestring", GeoArrowFamily::linestring, 1);
  check_family("geoarrow.polygon", GeoArrowFamily::polygon, 2);
  check_family("geoarrow.multipoint", GeoArrowFamily::multipoint, 1);
  check_family("geoarrow.multilinestring", GeoArrowFamily::multilinestring, 2);
  check_family("geoarrow.multipolygon", GeoArrowFamily::multipolygon, 3);

  {
    constexpr std::array cases{
        std::pair{std::array<std::string_view, 4>{"x", "y", "", ""},
                  std::pair{std::size_t{2}, GeoArrowDimensions::xy}},
        std::pair{std::array<std::string_view, 4>{"x", "y", "z", ""},
                  std::pair{std::size_t{3}, GeoArrowDimensions::xyz}},
        std::pair{std::array<std::string_view, 4>{"x", "y", "m", ""},
                  std::pair{std::size_t{3}, GeoArrowDimensions::xym}},
        std::pair{std::array<std::string_view, 4>{"x", "y", "z", "m"},
                  std::pair{std::size_t{4}, GeoArrowDimensions::xyzm}},
    };
    auto blob = metadata({{"ARROW:extension:name", "geoarrow.point"}});
    for (auto const& [names, expected] : cases) {
      auto root = std::make_unique<Node>("+s", "geometry", ARROW_FLAG_NULLABLE);
      for (std::size_t index = 0; index < expected.first; ++index) {
        root->add(std::make_unique<Node>("g", std::string{names[index]}));
      }
      auto const result = recognize_geoarrow_layout(root->schema, blob);
      assert(result.has_value());
      assert(result->coordinates == GeoArrowCoordinateLayout::separated);
      assert(result->dimensions == expected.second);
    }
  }
  {
    auto blob = metadata({{"ARROW:extension:name", "geoarrow.point"}});
    for (auto const& dimensions : {"xyz", "xym", "xyzm"}) {
      auto root = interleaved(dimensions);
      auto const result = recognize_geoarrow_layout(root->schema, blob);
      assert(result.has_value());
      assert(result->coordinates == GeoArrowCoordinateLayout::interleaved);
    }
  }
  {
    // The dimension count is sufficient for XY and XYZM; consumers must not
    // require the suggested child name when interpretation is unambiguous.
    auto blob = metadata({{"ARROW:extension:name", "geoarrow.point"}});
    for (auto const& [dimensions, expected] :
         {std::pair{"xy", GeoArrowDimensions::xy},
          std::pair{"xyzm", GeoArrowDimensions::xyzm}}) {
      auto root = interleaved(dimensions);
      root->children[0]->name = "ordinates";
      root->children[0]->schema.name = root->children[0]->name.c_str();
      auto const result = recognize_geoarrow_layout(root->schema, blob);
      assert(result.has_value());
      assert(result->dimensions == expected);
    }
    auto ambiguous = interleaved("xyz");
    ambiguous->children[0]->name = "ordinates";
    ambiguous->children[0]->schema.name = ambiguous->children[0]->name.c_str();
    expect_malformed(
        [&] { (void)recognize_geoarrow_layout(ambiguous->schema, blob); });
  }
  {
    auto blob = metadata({{"ARROW:extension:name", "geoarrow.multipolygon"}});
    auto root = interleaved("xy");
    root = list(std::move(root), false, true);
    root = list(std::move(root), true, true);
    root = list(std::move(root));
    auto const result = recognize_geoarrow_layout(root->schema, blob);
    assert(result.has_value());
    assert(result->offset_widths[0] == GeoArrowOffsetWidth::i32);
    assert(result->list_layouts[0] == GeoArrowListLayout::offsets);
    assert(result->offset_widths[1] == GeoArrowOffsetWidth::i64);
    assert(result->list_layouts[1] == GeoArrowListLayout::view);
    assert(result->offset_widths[2] == GeoArrowOffsetWidth::i32);
    assert(result->list_layouts[2] == GeoArrowListLayout::view);
  }
  {
    auto duplicate = metadata({{"ARROW:extension:name", "geoarrow.point"},
                               {"ARROW:extension:name", "geoarrow.wkb"}});
    Node field{"z", "geometry"};
    expect_malformed([&] { (void)recognize_geoarrow_layout(field.schema, duplicate); });

    auto truncated = metadata({{"ARROW:extension:name", "geoarrow.point"}});
    truncated.pop_back();
    expect_malformed([&] { (void)arrow_metadata_value(truncated, "x"); });

    auto trailing = metadata({{"x", "y"}});
    trailing.push_back('!');
    expect_malformed([&] { (void)arrow_metadata_value(trailing, "x"); });

    std::vector<char> negative_count;
    append_i32(negative_count, -1);
    expect_malformed([&] { (void)arrow_metadata_value(negative_count, "x"); });

    std::vector<char> negative_length;
    append_i32(negative_length, 1);
    append_i32(negative_length, -1);
    expect_malformed([&] { (void)arrow_metadata_value(negative_length, "x"); });

    std::vector<char> excessive_entries;
    append_i32(excessive_entries, 65);
    expect_malformed(
        [&] { (void)arrow_metadata_value(excessive_entries, "x"); });
  }
  {
    // pyarrow default: every field, nested list, coordinate struct and
    // ordinate is nullable.
    auto root = list(list(separated({"x", "y", "z"})));
    for (auto* node : {root.get(), root->children[0].get(),
                       root->children[0]->children[0].get()}) {
      node->schema.flags = ARROW_FLAG_NULLABLE;
    }
    for (auto& ordinate : root->children[0]->children[0]->children) {
      ordinate->schema.flags = ARROW_FLAG_NULLABLE;
    }
    auto blob = metadata({{"ARROW:extension:name", "geoarrow.polygon"}});
    auto const result = recognize_geoarrow_layout(root->schema, blob);
    assert(result.has_value());
    assert(result->family == GeoArrowFamily::polygon);
    assert(result->coordinates == GeoArrowCoordinateLayout::separated);
    assert(result->dimensions == GeoArrowDimensions::xyz);
    assert(result->offset_depth == 2);
  }
  {
    auto blob = metadata({{"ARROW:extension:name", "geoarrow.unknown"}});
    auto field = interleaved("xy");
    expect_malformed([&] { (void)recognize_geoarrow_layout(field->schema, blob); });
  }
  {
    auto blob = metadata({{"ARROW:extension:name", "geoarrow.polygon"}});
    auto too_shallow = list(interleaved("xy"));
    expect_malformed(
        [&] { (void)recognize_geoarrow_layout(too_shallow->schema, blob); });

    // Nested and ordinate schemas may carry ARROW_FLAG_NULLABLE, as
    // pyarrow sets on every field by default; no other flag is admitted.
    auto nullable_coordinate = interleaved("xy");
    nullable_coordinate->children[0]->schema.flags = ARROW_FLAG_NULLABLE;
    auto point_blob = metadata({{"ARROW:extension:name", "geoarrow.point"}});
    assert(recognize_geoarrow_layout(nullable_coordinate->schema, point_blob)
               .has_value());
    auto sorted_coordinate = interleaved("xy");
    sorted_coordinate->children[0]->schema.flags = ARROW_FLAG_MAP_KEYS_SORTED;
    expect_malformed([&] {
      (void)recognize_geoarrow_layout(sorted_coordinate->schema, point_blob);
    });
    auto sorted_ring = list(list(separated({"x", "y"})));
    sorted_ring->children[0]->schema.flags = ARROW_FLAG_MAP_KEYS_SORTED;
    expect_malformed([&] {
      (void)recognize_geoarrow_layout(sorted_ring->schema, blob);
    });

    auto wrong_names = separated({"x", "z"});
    expect_malformed(
        [&] { (void)recognize_geoarrow_layout(wrong_names->schema, point_blob); });

    auto invalid_root_flags = interleaved("xy");
    invalid_root_flags->schema.flags = ARROW_FLAG_MAP_KEYS_SORTED;
    expect_malformed([&] {
      (void)recognize_geoarrow_layout(invalid_root_flags->schema, point_blob);
    });

    auto dictionary = interleaved("xy");
    Node dictionary_values{"g", "dictionary"};
    dictionary->schema.dictionary = &dictionary_values.schema;
    expect_malformed([&] {
      (void)recognize_geoarrow_layout(dictionary->schema, point_blob);
    });

    auto null_child = interleaved("xy");
    null_child->pointers[0] = nullptr;
    expect_malformed(
        [&] { (void)recognize_geoarrow_layout(null_child->schema, point_blob); });

    Node negative_children{"+w:2", "geometry"};
    negative_children.schema.n_children = -1;
    expect_malformed([&] {
      (void)recognize_geoarrow_layout(negative_children.schema, point_blob);
    });
  }
}
