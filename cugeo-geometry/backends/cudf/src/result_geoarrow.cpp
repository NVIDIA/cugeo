// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "result_geoarrow.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "result_geoarrow_repeat.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
namespace {

[[noreturn]] void inconsistent(char const* subject)
{
  throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject);
}

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right)
{
  if (left > std::numeric_limits<std::uint64_t>::max() - right) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoArrow result extent");
  }
  return left + right;
}

std::uint64_t checked_multiply(std::uint64_t left, std::uint64_t right)
{
  if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "GeoArrow result extent");
  }
  return left * right;
}

std::uint64_t align8(std::uint64_t value) { return checked_add(value, 7) & ~std::uint64_t{7}; }

void require_node(ArrowArray const& array, ArrowSchema const& schema, char const* format,
                  std::int64_t buffers, std::int64_t children)
{
  if (schema.format == nullptr || std::strcmp(schema.format, format) != 0 || array.offset != 0 ||
      array.length < 0 || array.n_buffers != buffers || array.buffers == nullptr ||
      array.n_children != children || schema.n_children != children ||
      (children != 0 && (array.children == nullptr || schema.children == nullptr)) ||
      array.dictionary != nullptr || schema.dictionary != nullptr) {
    inconsistent("CugeoGeometryCuda GeoArrow export tree");
  }
}

struct ArrayNode final {
  void const* buffers[2]{};
  std::vector<ArrowArray*> children;
  void* owner{};
  void (*release_owner)(void*) noexcept {};
};

void release_array_node(ArrowArray* array) noexcept
{
  if (array == nullptr || array->release == nullptr) return;
  auto* node = static_cast<ArrayNode*>(array->private_data);
  for (auto* child : node->children) {
    if (child->release != nullptr) child->release(child);
    delete child;
  }
  if (node->release_owner != nullptr) node->release_owner(node->owner);
  delete node;
  array->release = nullptr;
  array->private_data = nullptr;
}

struct ArrayOwner final {
  void* owner{};
  void (*retain)(void*) noexcept {};
  void (*release)(void*) noexcept {};
};

// A node holding `owner`; takes `children`' nodes.
ArrowArray array_node(ArrayOwner const& owner, std::int64_t length, std::int64_t null_count,
                      void const* validity, void const* data, std::int64_t buffers,
                      std::vector<ArrowArray*>& children)
{
  auto node = std::make_unique<ArrayNode>();
  node->buffers[0] = validity;
  node->buffers[1] = data;
  node->children = std::move(children);
  children.clear();
  ArrowArray array{};
  array.length = length;
  array.null_count = null_count;
  array.offset = 0;
  array.n_buffers = buffers;
  array.n_children = static_cast<std::int64_t>(node->children.size());
  array.dictionary = nullptr;
  owner.retain(owner.owner);
  node->owner = owner.owner;
  node->release_owner = owner.release;
  array.buffers = node->buffers;
  array.children = node->children.empty() ? nullptr : node->children.data();
  array.private_data = node.release();
  array.release = release_array_node;
  return array;
}

// Owns built ArrowArray nodes until handed to a parent.
struct ArrayList final {
  std::vector<ArrowArray*> nodes;
  ArrayList() = default;
  ArrayList(ArrayList const&) = delete;
  ArrayList& operator=(ArrayList const&) = delete;
  ~ArrayList()
  {
    for (auto* node : nodes) {
      release_array_node(node);
      delete node;
    }
  }
  // Takes `array`; releases it when the list cannot hold it.
  void push(ArrowArray array)
  {
    try {
      nodes.reserve(nodes.size() + 1);
      nodes.push_back(new ArrowArray(array));
    } catch (...) {
      release_array_node(&array);
      throw;
    }
  }
};

// The extension name in Arrow C metadata `metadata`; empty when absent.
std::string_view extension_of(char const* metadata) noexcept
{
  if (metadata == nullptr) return {};
  auto read = [&](char const*& cursor) {
    std::int32_t size{};
    std::memcpy(&size, cursor, sizeof(size));
    cursor += sizeof(size);
    std::string_view const text{cursor, static_cast<std::size_t>(size < 0 ? 0 : size)};
    cursor += text.size();
    return text;
  };
  auto const* cursor = metadata;
  std::int32_t pairs{};
  std::memcpy(&pairs, cursor, sizeof(pairs));
  cursor += sizeof(pairs);
  for (std::int32_t i = 0; i < pairs; ++i) {
    auto const key = read(cursor);
    auto const value = read(cursor);
    if (key == "ARROW:extension:name") return value;
  }
  return {};
}

// The ISO WKB type code of a CugeoGeometryCuda GEOARROW export schema.
std::uint32_t exported_type(ArrowSchema const& root)
{
  std::uint32_t family{};
  for (std::uint32_t f = 1; f <= 6; ++f) {
    if (extension_of(root.metadata) == geoarrow_extension_name(f)) family = f;
  }
  if (family == 0) inconsistent("CugeoGeometryCuda GeoArrow export extension");
  ArrowSchema const* node = &root;
  for (std::uint32_t level = 0; level < geoarrow_levels(family); ++level) {
    if (node->n_children != 1 || node->children == nullptr) {
      inconsistent("CugeoGeometryCuda GeoArrow export tree");
    }
    node = node->children[0];
  }
  if (node->n_children < 2 || node->n_children > 4 || node->children == nullptr) {
    inconsistent("CugeoGeometryCuda GeoArrow export ordinates");
  }
  if (node->n_children == 2) return family;
  if (node->n_children == 4) return family + 3000;
  auto const* third = node->children[2]->name;
  return family + (third != nullptr && std::strcmp(third, "z") == 0 ? 1000 : 2000);
}

}

std::uint64_t GeoArrowBuffers::offsets_bytes() const noexcept
{
  std::uint64_t entries{};
  for (std::uint32_t k = 0; k < levels; ++k) entries += offset_entries[k];
  return entries * sizeof(std::int64_t);
}

std::uint64_t GeoArrowBuffers::values_bytes() const noexcept
{
  return std::uint64_t{ordinates} * coordinates * sizeof(double);
}

std::unique_ptr<GeoArrowColumn> adopt_geoarrow_export(
  std::unique_ptr<cugeo::geometry::cudf_interop::geometry_export> exported, std::uint32_t geometry_type)
{
  if (exported == nullptr || (geometry_type != 0 && !geoarrow_type_valid(geometry_type))) {
    inconsistent("CugeoGeometryCuda GeoArrow export");
  }
  if (geometry_type == 0) geometry_type = exported_type(exported->schema());
  auto column = std::make_unique<GeoArrowColumn>();
  auto& buffers = column->buffers;
  buffers.geometry_type = geometry_type;
  buffers.levels = geoarrow_levels(geometry_type);
  buffers.ordinates = geoarrow_ordinates(geometry_type);
  auto const& info = exported->info();
  ArrowArray const* array = &exported->array();
  ArrowSchema const* schema = &exported->schema();
  if (array->length < 0 || array->null_count < 0 ||
      static_cast<std::uint64_t>(array->null_count) != info.null_count ||
      static_cast<std::uint64_t>(array->length) != info.rows) {
    inconsistent("CugeoGeometryCuda GeoArrow export extent");
  }
  buffers.rows = info.rows;
  buffers.null_count = info.null_count;
  buffers.validity = array->buffers == nullptr ? nullptr : array->buffers[0];
  for (std::uint32_t level = 0; level < buffers.levels; ++level) {
    require_node(*array, *schema, "+L", 2, 1);
    buffers.offsets[level] = static_cast<std::int64_t const*>(array->buffers[1]);
    buffers.offset_entries[level] = static_cast<std::uint64_t>(array->length) + 1;
    if (level != 0 && (array->null_count != 0 || array->buffers[0] != nullptr)) {
      inconsistent("CugeoGeometryCuda GeoArrow export nested validity");
    }
    array = array->children[0];
    schema = schema->children[0];
  }
  require_node(*array, *schema, "+s", 1, buffers.ordinates);
  if (buffers.levels != 0 && (array->null_count != 0 || array->buffers[0] != nullptr)) {
    inconsistent("CugeoGeometryCuda GeoArrow export coordinate validity");
  }
  buffers.coordinates = static_cast<std::uint64_t>(array->length);
  for (std::uint32_t k = 0; k < buffers.ordinates; ++k) {
    auto const& child = *array->children[k];
    require_node(child, *schema->children[k], "g", 2, 0);
    if (static_cast<std::uint64_t>(child.length) != buffers.coordinates || child.null_count != 0 ||
        std::strcmp(schema->children[k]->name, geoarrow_ordinate_name(geometry_type, k)) != 0) {
      inconsistent("CugeoGeometryCuda GeoArrow export ordinates");
    }
    buffers.ordinate_data[k] = static_cast<double const*>(child.buffers[1]);
  }
  if (buffers.null_count != 0 && buffers.validity == nullptr) {
    inconsistent("CugeoGeometryCuda GeoArrow export validity");
  }
  if (buffers.null_count == 0) buffers.validity = nullptr;
  column->allocation_base = reinterpret_cast<std::uintptr_t>(info.allocation_base);
  column->allocation_bytes = info.allocation_bytes;
  column->exported = std::move(exported);
  return column;
}

std::unique_ptr<GeoArrowColumn> null_geoarrow_column(std::uint32_t geometry_type,
                                                     std::uint64_t rows,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref mr)
{
  if (!geoarrow_type_valid(geometry_type)) inconsistent("NULL GeoArrow result type");
  auto column = std::make_unique<GeoArrowColumn>();
  auto& buffers = column->buffers;
  buffers.geometry_type = geometry_type;
  buffers.rows = rows;
  buffers.levels = geoarrow_levels(geometry_type);
  buffers.ordinates = geoarrow_ordinates(geometry_type);
  buffers.coordinates = buffers.levels == 0 ? rows : 0;
  auto const validity_bytes = rows / 8 + (rows % 8 == 0 ? 0 : 1);
  std::uint64_t cursor = validity_bytes;
  std::uint64_t offsets_at[3]{};
  for (std::uint32_t level = 0; level < buffers.levels; ++level) {
    cursor = align8(cursor);
    offsets_at[level] = cursor;
    buffers.offset_entries[level] = level == 0 ? checked_add(rows, 1) : 1;
    cursor = checked_add(cursor, checked_multiply(buffers.offset_entries[level], 8));
  }
  std::uint64_t ordinates_at[4]{};
  for (std::uint32_t k = 0; k < buffers.ordinates && buffers.coordinates != 0; ++k) {
    cursor = align8(cursor);
    ordinates_at[k] = cursor;
    cursor = checked_add(cursor, checked_multiply(buffers.coordinates, sizeof(double)));
  }
  if (cursor > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "NULL GeoArrow result bytes");
  }
  column->owned =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(cursor), stream, mr);
  auto* base = static_cast<std::uint8_t*>(column->owned->data());
  if (cursor != 0) {
    require_cuda(cudaMemsetAsync(base, 0, static_cast<std::size_t>(cursor), stream.get()),
                 "NULL GeoArrow result initialization");
  }
  for (std::uint32_t level = 0; level < buffers.levels; ++level) {
    buffers.offsets[level] = reinterpret_cast<std::int64_t const*>(base + offsets_at[level]);
  }
  for (std::uint32_t k = 0; k < buffers.ordinates && buffers.coordinates != 0; ++k) {
    buffers.ordinate_data[k] = reinterpret_cast<double const*>(base + ordinates_at[k]);
  }
  buffers.null_count = rows;
  buffers.validity = rows == 0 ? nullptr : base;
  column->allocation_base = cursor == 0 ? 0 : reinterpret_cast<std::uintptr_t>(base);
  column->allocation_bytes = cursor == 0 ? 0 : column->owned->capacity();
  return column;
}

std::unique_ptr<GeoArrowColumn> repeat_geoarrow_row(GeoArrowBuffers const& one,
                                                    std::uint64_t rows,
                                                    ::cuda::stream_ref stream,
                                                    rmm::device_async_resource_ref mr)
{
  if (one.rows != 1 || one.null_count != 0 || !geoarrow_type_valid(one.geometry_type)) {
    inconsistent("repeated GeoArrow result row");
  }
  auto column = std::make_unique<GeoArrowColumn>();
  auto& buffers = column->buffers;
  buffers.geometry_type = one.geometry_type;
  buffers.rows = rows;
  buffers.levels = one.levels;
  buffers.ordinates = one.ordinates;
  buffers.coordinates = checked_multiply(one.coordinates, rows);
  std::uint64_t cursor = 0;
  std::uint64_t offsets_at[3]{};
  for (std::uint32_t level = 0; level < buffers.levels; ++level) {
    cursor = align8(cursor);
    offsets_at[level] = cursor;
    buffers.offset_entries[level] =
      checked_add(checked_multiply(one.offset_entries[level] - 1, rows), 1);
    cursor = checked_add(cursor, checked_multiply(buffers.offset_entries[level], 8));
  }
  std::uint64_t ordinates_at[4]{};
  for (std::uint32_t k = 0; k < buffers.ordinates && buffers.coordinates != 0; ++k) {
    cursor = align8(cursor);
    ordinates_at[k] = cursor;
    cursor = checked_add(cursor, checked_multiply(buffers.coordinates, sizeof(double)));
  }
  if (cursor > std::numeric_limits<std::size_t>::max()) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "repeated GeoArrow result bytes");
  }
  column->owned =
    std::make_unique<rmm::device_buffer>(static_cast<std::size_t>(cursor), stream, mr);
  auto* base = static_cast<std::uint8_t*>(column->owned->data());
  for (std::uint32_t level = 0; level < buffers.levels; ++level) {
    auto* output = reinterpret_cast<std::int64_t*>(base + offsets_at[level]);
    auto const n = one.offset_entries[level] - 1;
    // The one row's last offset at this level: the next level's element
    // count, or the coordinates under the innermost level.
    auto const child = level + 1 < buffers.levels ? one.offset_entries[level + 1] - 1
                                                  : one.coordinates;
    if (child > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "repeated GeoArrow result offsets");
    }
    require_cuda(repeat_geoarrow_offsets(one.offsets[level], n, static_cast<std::int64_t>(child),
                                         rows, output, stream.get()),
                 "repeated GeoArrow result offsets");
    buffers.offsets[level] = output;
  }
  for (std::uint32_t k = 0; k < buffers.ordinates && buffers.coordinates != 0; ++k) {
    auto* output = reinterpret_cast<double*>(base + ordinates_at[k]);
    require_cuda(repeat_geoarrow_ordinates(one.ordinate_data[k], one.coordinates, rows, output,
                                           stream.get()),
                 "repeated GeoArrow result ordinates");
    buffers.ordinate_data[k] = output;
  }
  column->allocation_base = cursor == 0 ? 0 : reinterpret_cast<std::uintptr_t>(base);
  column->allocation_bytes = cursor == 0 ? 0 : column->owned->capacity();
  return column;
}

ArrowArray make_geoarrow_array(GeoArrowBuffers const& buffers, void* owner,
                               void (*retain)(void*) noexcept, void (*release)(void*) noexcept)
{
  if (owner == nullptr || retain == nullptr || release == nullptr ||
      buffers.rows > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
      buffers.coordinates > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
      buffers.null_count > buffers.rows) {
    inconsistent("GeoArrow result array");
  }
  ArrayOwner const holder{owner, retain, release};
  auto const coordinates = static_cast<std::int64_t>(buffers.coordinates);
  ArrayList ordinates;
  for (std::uint32_t k = 0; k < buffers.ordinates; ++k) {
    std::vector<ArrowArray*> none;
    ordinates.push(array_node(holder, coordinates, 0, nullptr, buffers.ordinate_data[k], 2, none));
  }
  if (buffers.levels == 0) {
    return array_node(holder, coordinates, static_cast<std::int64_t>(buffers.null_count), buffers.validity, nullptr,
                      1, ordinates.nodes);
  }
  ArrayList inner;
  inner.push(array_node(holder, coordinates, 0, nullptr, nullptr, 1, ordinates.nodes));
  for (std::uint32_t level = buffers.levels; level-- > 1;) {
    auto const length = static_cast<std::int64_t>(buffers.offset_entries[level] - 1);
    ArrayList outer;
    outer.push(array_node(holder, length, 0, nullptr, buffers.offsets[level], 2, inner.nodes));
    inner.nodes.swap(outer.nodes);
  }
  return array_node(holder, static_cast<std::int64_t>(buffers.rows),
                    static_cast<std::int64_t>(buffers.null_count), buffers.validity, buffers.offsets[0], 2,
                    inner.nodes);
}

}
