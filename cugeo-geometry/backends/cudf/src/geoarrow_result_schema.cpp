// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "geoarrow_result_schema.hpp"

#include <algorithm>
#include <memory_resource>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

constexpr char const* kLevelNames[7][3] = {{},
                                           {},
                                           {"vertices"},
                                           {"rings", "vertices"},
                                           {"points"},
                                           {"linestrings", "vertices"},
                                           {"polygons", "rings", "vertices"}};

// A schema node's owned strings and child pointers, allocated with the
// node's resource; ArrowSchema.release frees the node and each child.
struct SchemaNode final {
  SchemaNode(std::pmr::memory_resource* node_resource, char const* node_format,
             char const* node_name)
      : resource(node_resource), format(node_format, node_resource),
        name(node_name, node_resource), children(node_resource) {}
  std::pmr::memory_resource* resource;
  std::pmr::string format;
  std::pmr::string name;
  std::pmr::vector<ArrowSchema*> children;
};

void free_schema(std::pmr::memory_resource* resource, ArrowSchema* schema) noexcept
{
  if (schema->release != nullptr) schema->release(schema);
  std::pmr::polymorphic_allocator<ArrowSchema>{resource}.deallocate(schema, 1);
}

void release_schema_node(ArrowSchema* schema) noexcept
{
  if (schema == nullptr || schema->release == nullptr) return;
  auto* node = static_cast<SchemaNode*>(schema->private_data);
  auto* resource = node->resource;
  for (auto* child : node->children) free_schema(resource, child);
  std::pmr::polymorphic_allocator<SchemaNode>{resource}.delete_object(node);
  schema->release = nullptr;
  schema->private_data = nullptr;
}

// Owns ArrowSchema nodes until handed to a parent.
struct SchemaList final {
  explicit SchemaList(std::pmr::memory_resource* list_resource)
      : resource(list_resource), nodes(list_resource) {}
  SchemaList(SchemaList const&) = delete;
  SchemaList& operator=(SchemaList const&) = delete;
  ~SchemaList()
  {
    for (auto* node : nodes) free_schema(resource, node);
  }
  std::pmr::memory_resource* resource;
  std::pmr::vector<ArrowSchema*> nodes;
};

// Appends to `list` a self-owning schema node that takes `children`' nodes.
void push_schema(SchemaList& list, char const* format, char const* name, SchemaList& children)
{
  auto* resource = list.resource;
  list.nodes.reserve(list.nodes.size() + 1);
  std::pmr::polymorphic_allocator<> allocator{resource};
  auto* node = allocator.new_object<SchemaNode>(resource, format, name);
  ArrowSchema* schema = nullptr;
  try {
    schema = allocator.allocate_object<ArrowSchema>();
  } catch (...) {
    allocator.delete_object(node);
    throw;
  }
  node->children.swap(children.nodes);
  *schema = ArrowSchema{};
  schema->format = node->format.c_str();
  schema->name = node->name.c_str();
  schema->n_children = static_cast<std::int64_t>(node->children.size());
  schema->children = node->children.empty() ? nullptr : node->children.data();
  schema->private_data = node;
  schema->release = release_schema_node;
  list.nodes.push_back(schema);
}

// The coordinate struct's ordinate children, appended to `list`.
void ordinate_schemas(std::uint32_t geometry_type, SchemaList& list)
{
  for (std::uint32_t k = 0; k < geoarrow_ordinates(geometry_type); ++k) {
    SchemaList none{list.resource};
    push_schema(list, "g", geoarrow_ordinate_name(geometry_type, k), none);
  }
}

}

char const* geoarrow_ordinate_name(std::uint32_t geometry_type, std::uint32_t ordinate) noexcept
{
  constexpr char const* names[4] = {"x", "y", "z", "m"};
  return names[ordinate == 2 && geometry_type / 1000 == 2 ? 3 : ordinate];
}

char const* geoarrow_extension_name(std::uint32_t geometry_type) noexcept
{
  constexpr char const* names[7] = {"",
                                    "geoarrow.point",
                                    "geoarrow.linestring",
                                    "geoarrow.polygon",
                                    "geoarrow.multipoint",
                                    "geoarrow.multilinestring",
                                    "geoarrow.multipolygon"};
  return names[geometry_type % 1000 % 7];
}

char const* geoarrow_top_format(std::uint32_t geometry_type) noexcept
{
  return geoarrow_levels(geometry_type) == 0 ? "+s" : "+L";
}

std::uint32_t make_geoarrow_schema_children(std::pmr::memory_resource* resource,
                                            std::uint32_t geometry_type,
                                            ArrowSchema* (&children)[4])
{
  auto const levels = geoarrow_levels(geometry_type);
  auto const family = geometry_type % 1000;
  SchemaList list{resource};
  ordinate_schemas(geometry_type, list);
  if (levels != 0) {
    SchemaList inner{resource};
    push_schema(inner, "+s", kLevelNames[family][levels - 1], list);
    for (std::uint32_t level = levels - 1; level-- > 0;) {
      SchemaList outer{resource};
      push_schema(outer, "+L", kLevelNames[family][level], inner);
      inner.nodes.swap(outer.nodes);
    }
    list.nodes.swap(inner.nodes);
  }
  auto const count = static_cast<std::uint32_t>(list.nodes.size());
  std::copy(list.nodes.begin(), list.nodes.end(), children);
  list.nodes.clear();
  return count;
}

void free_geoarrow_schema_children(std::pmr::memory_resource* resource,
                                   ArrowSchema* const* children, std::uint32_t count) noexcept
{
  for (std::uint32_t k = 0; k < count; ++k) free_schema(resource, children[k]);
}

}
