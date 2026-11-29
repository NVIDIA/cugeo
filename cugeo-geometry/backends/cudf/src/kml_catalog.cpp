// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "kml_format.hpp"
#include "api_boundary.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace cugeo::geometry::cudf::detail::kml {
namespace {
[[noreturn]] void invalid(char const* reason) {
  throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, std::string("KML XML: ") + reason);
}
class Window {
 public:
  explicit Window(int fd) : fd_(fd) {
    struct stat st{};
    if (fstat(fd, &st) || st.st_size < 0) invalid("cannot stat source");
    size = static_cast<std::uint64_t>(st.st_size);
  }
  char operator[](std::uint64_t at) {
    if (at >= size) invalid("truncated span");
    if (at < begin_ || at - begin_ >= count_) {
      begin_ = at;
      auto read = pread(fd_, buffer_.data(), buffer_.size(), static_cast<off_t>(at));
      if (read <= 0) invalid("short metadata read");
      count_ = static_cast<std::size_t>(read);
    }
    return buffer_[at - begin_];
  }
  std::string raw(Span s) {
    std::string result;
    for (auto at = s.begin; at < s.end; ++at) result += (*this)[at];
    return result;
  }
  std::uint64_t size{};
 private:
  int fd_;
  std::uint64_t begin_{};
  std::size_t count_{};
  std::array<char, 65536> buffer_{};
};
std::string metadata_text(Window& source, Span span, bool attribute = false) {
  if (host_work_meter) *host_work_meter += span.end - span.begin;
  auto input = source.raw(span);
  std::string out;
  for (std::size_t i = 0; i < input.size();) {
    if (input.compare(i, 9, "<![CDATA[") == 0) {
      auto end = input.find("]]>", i + 9);
      if (end == input.npos) invalid("truncated CDATA metadata");
      out.append(input, i + 9, end - i - 9); i = end + 3;
    } else if (input.compare(i, 4, "<!--") == 0) {
      auto end = input.find("-->", i + 4);
      if (end == input.npos) invalid("truncated comment metadata");
      i = end + 3;
    } else if (input[i] == '&') {
      auto end = input.find(';', i + 1);
      if (end == input.npos) invalid("unterminated metadata entity");
      auto entity = input.substr(i + 1, end - i - 1);
      if (entity == "amp") out += '&';
      else if (entity == "lt") out += '<';
      else if (entity == "gt") out += '>';
      else if (entity == "quot") out += '"';
      else if (entity == "apos") out += '\'';
      else if (!entity.empty() && entity[0] == '#') {
        std::size_t used{}; unsigned long cp{};
        try { cp = std::stoul(entity.substr(entity.size() > 1 && entity[1] == 'x' ? 2 : 1), &used,
                              entity.size() > 1 && entity[1] == 'x' ? 16 : 10); }
        catch (std::invalid_argument const&) { invalid("invalid metadata character entity"); }
        catch (std::out_of_range const&) { invalid("invalid metadata character entity"); }
        auto start = entity.size() > 1 && entity[1] == 'x' ? 2u : 1u;
        if (used != entity.size() - start || cp == 0 || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
          invalid("invalid metadata character entity");
        if (cp < 128) out += static_cast<char>(cp);
        else {
          if (cp >= 0x10000) out += static_cast<char>(0xf0 | (cp >> 18));
          if (cp >= 0x800) out += static_cast<char>((cp >= 0x10000 ? 0x80 : 0xe0) | ((cp >> 12) & (cp >= 0x10000 ? 63 : 15)));
          out += static_cast<char>((cp >= 0x800 ? 0x80 : 0xc0) | ((cp >> 6) & (cp >= 0x800 ? 63 : 31)));
          out += static_cast<char>(0x80 | (cp & 63));
        }
      } else invalid("undeclared entity");
      i = end + 1;
    } else if (input[i] == '\r') {
      out += attribute ? ' ' : '\n'; ++i; if (i < input.size() && input[i] == '\n') ++i;
    } else { auto c = input[i++]; out += attribute && (c == '\t' || c == '\n') ? ' ' : c; }
  }
  return out;
}
}
Catalog catalog(int descriptor, std::string const& path, Metadata const& metadata, std::uint64_t file_bytes) {
  Window input(descriptor);
  Catalog result; result.file_bytes = file_bytes;
  result.container_layers.resize(metadata.containers.size(), ~std::uint32_t{0});
  result.key_fields.resize(metadata.keys.size(), ~std::uint32_t{0});
  std::map<std::uint32_t, std::uint32_t> layers;
  std::map<std::string, unsigned> used_names;
  std::set<std::string> layer_names;
  for (std::size_t i = 0; i < metadata.containers.size(); ++i) {
    auto const& container = metadata.containers[i];
    if (container.element != Element::folder && !container.features) continue;
    auto name = metadata_text(input, container.name);
    if (name.empty()) name = container.element == Element::folder ?
        "Layer" + std::to_string(result.layers.size()) : std::filesystem::path(path).stem().string();
    auto base = name; auto& count = used_names[base];
    if (++count > 1) name = base + " (#" + std::to_string(count) + ")";
    while (layer_names.contains(name)) name = base + " (#" + std::to_string(++count) + ")";
    layer_names.insert(name);
    auto layer = static_cast<std::uint32_t>(result.layers.size());
    layers[container.node] = layer; result.container_layers[i] = layer;
    result.layers.push_back(std::move(name));
  }
  // Many SimpleFields share one Schema id span and many SimpleData keys one schemaUrl span; each span is
  // decoded and resolved to its Schema once.
  std::map<std::string, std::vector<Field>> schemas;
  std::map<std::uint64_t, std::vector<Field>*> schema_ids;
  for (auto const& field : metadata.schemas) {
    auto name = metadata_text(input, field.name, true);
    if (name.empty()) continue;
    auto type = metadata_text(input, field.type, true);
    std::uint32_t storage = type == "int" || type == "short" || type == "ushort" ? CUGEO_GEOMETRY_CUDF_TYPE_INT32 :
        type == "uint" ? CUGEO_GEOMETRY_CUDF_TYPE_INT64 : type == "float" || type == "double" ? CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64 :
        type == "bool" ? CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN : CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    auto [schema, added] = schema_ids.try_emplace(field.schema.begin);
    if (added) schema->second = &schemas[metadata_text(input, field.schema, true)];
    schema->second->push_back({std::move(name), storage});
  }
  using Schema = std::vector<Field> const*;
  std::map<std::uint64_t, Schema> schema_urls;
  auto schema_at = [&](Span url) {
    auto [schema, added] = schema_urls.try_emplace(url.begin);
    if (added) {
      auto text = metadata_text(input, url, true);
      auto found = schemas.find(text.starts_with('#') ? text.substr(1) : text);
      schema->second = found == schemas.end() ? nullptr : &found->second;
    }
    return schema->second;
  };
  std::vector<std::size_t> order(metadata.keys.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](auto a, auto b) { return metadata.keys[a].node < metadata.keys[b].node; });
  std::vector<std::string> names(order.size());
  std::vector<Schema> key_schemas(order.size());
  std::vector<std::vector<Schema>> used_schemas(result.layers.size());
  std::vector<std::set<Schema>> used_sets(result.layers.size());
  for (auto i : order) {
    auto const& key = metadata.keys[i];
    names[i] = metadata_text(input, key.name, true);
    key_schemas[i] = schema_at(key.schema);
    auto layer = layers.find(key.container);
    if (layer == layers.end() || key.element != Element::schema_data || !key_schemas[i]) continue;
    if (used_sets[layer->second].insert(key_schemas[i]).second) used_schemas[layer->second].push_back(key_schemas[i]);
  }
  result.fields = {{"id", CUGEO_GEOMETRY_CUDF_TYPE_TEXT}, {"Name", CUGEO_GEOMETRY_CUDF_TYPE_TEXT}, {"description", CUGEO_GEOMETRY_CUDF_TYPE_TEXT}};
  std::vector<std::map<std::string, std::uint32_t>> fields(result.layers.size());
  auto add = [&](std::uint32_t layer, std::string const& name, std::uint32_t type) {
    auto& local = fields[layer];
    if (local.contains(name)) return;
    for (std::uint32_t i = 0; i < 3; ++i) if (result.fields[i].name == name) { local[name] = i; return; }
    if (result.fields.size() >= 0xffffffffull) throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "KML field address space");
    auto id = static_cast<std::uint32_t>(result.fields.size());
    result.fields.push_back({name, type, false, {layer}}); local[name] = id;
  };
  for (std::uint32_t layer = 0; layer < result.layers.size(); ++layer)
    for (auto schema : used_schemas[layer])
      for (auto const& field : *schema) add(layer, field.name, field.type);
  for (auto i : order) {
    auto const& key = metadata.keys[i]; auto layer = layers.find(key.container);
    if (layer == layers.end() || key.element != Element::data || !used_schemas[layer->second].empty()) continue;
    add(layer->second, names[i], CUGEO_GEOMETRY_CUDF_TYPE_TEXT);
  }
  for (auto i : order) {
    auto const& key = metadata.keys[i]; auto layer = layers.find(key.container);
    if (layer == layers.end() || key.element == Element::schema_data) continue;
    if (key.element == Element::simple_data && !key_schemas[i]) continue;
    auto field = fields[layer->second].find(names[i]);
    if (field != fields[layer->second].end()) result.key_fields[i] = field->second;
  }
  return result;
}
}
