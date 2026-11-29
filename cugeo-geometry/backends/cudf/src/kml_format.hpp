// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace cugeo::geometry::cudf::detail::kml {
enum class Element : std::uint32_t {
  other, document, folder, placemark, name, description, schema, simple_field,
  extended_data, data, value, schema_data, simple_data, point, line, polygon,
  multi, outer, inner, ring, coordinates, unsupported
};
struct Span { std::uint64_t begin{}, end{}; };
// An element in document order; its subtree is the nodes [index, next). container holds when the
// node and each ancestor below the root are Document or Folder elements.
struct Node {
  Element element{};
  std::uint32_t parent{}, next{}, layer{}, field{~std::uint32_t{0}};
  bool container{};
  Span text{}, id{};
};
struct Field {
  std::string name;
  std::uint32_t type{};
  bool declared{true};
  std::vector<std::uint32_t> layers{};
};
struct Catalog {
  std::vector<std::string> layers;
  std::vector<Field> fields;
  std::vector<std::uint32_t> container_layers, key_fields;
  std::uint64_t file_bytes{};
};
struct Container {
  std::uint32_t node{};
  Element element{};
  Span name{};
  std::uint64_t features{};
};
struct SchemaField { Span schema{}, name{}, type{}; };
struct Key {
  Element element{};
  std::uint32_t node{}, container{}, padding{};
  Span name{}, schema{};
};
struct Metadata {
  std::vector<Container> containers;
  std::vector<SchemaField> schemas;
  std::vector<Key> keys;
};
// A device counter that tests set to observe the steps the KML device passes run; null otherwise.
inline unsigned long long* work_meter{};
// A host counter that tests set to observe the source bytes the host catalog decodes; null otherwise.
inline std::uint64_t* host_work_meter{};
// Reads only the device-selected metadata spans through a bounded host window.
Catalog catalog(int descriptor, std::string const& path, Metadata const&, std::uint64_t file_bytes);
}
