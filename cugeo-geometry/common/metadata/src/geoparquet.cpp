// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Owns: reader-independent GeoParquet and GeoArrow JSON interpretation and
// declared facts.
// Does not own: any dataframe, file reader or geometry validation.
#include <cugeo/geometry/metadata/geoarrow.h>
#include <cugeo/geometry/metadata/geoparquet.h>
#include <algorithm>
#include <cctype>
#include <optional>
#include <unordered_set>
#include <utility>
namespace cugeo::geometry::metadata {
namespace {
void json_space(std::string_view text, std::size_t& position) noexcept {
  while (position < text.size() &&
         (text[position]==' ' || text[position]=='\t' || text[position]=='\r' || text[position]=='\n'))
    ++position;
}

unsigned json_hex(char value) {
  if (value >= '0' && value <= '9') return static_cast<unsigned>(value - '0');
  if (value >= 'a' && value <= 'f') return static_cast<unsigned>(value - 'a' + 10);
  if (value >= 'A' && value <= 'F') return static_cast<unsigned>(value - 'A' + 10);
  throw Error( "invalid GeoParquet JSON escape");
}

void append_utf8(std::string& output, unsigned value) {
  if (value <= 0x7f) output.push_back(static_cast<char>(value));
  else if (value <= 0x7ff) {
    output.push_back(static_cast<char>(0xc0 | (value >> 6)));
    output.push_back(static_cast<char>(0x80 | (value & 0x3f)));
  } else if (value <= 0xffff) {
    output.push_back(static_cast<char>(0xe0 | (value >> 12)));
    output.push_back(static_cast<char>(0x80 | ((value >> 6) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | (value & 0x3f)));
  } else {
    output.push_back(static_cast<char>(0xf0 | (value >> 18)));
    output.push_back(static_cast<char>(0x80 | ((value >> 12) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | ((value >> 6) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | (value & 0x3f)));
  }
}

std::string json_string(std::string_view text, std::size_t& position) {
  json_space(text, position);
  if (position >= text.size() || text[position++] != '"')
    throw Error( "invalid GeoParquet JSON string");
  std::string output;
  while (position < text.size()) {
    auto value = text[position++];
    if (value == '"') return output;
    if (static_cast<unsigned char>(value) < 0x20)
      throw Error( "invalid GeoParquet JSON character");
    if (value != '\\') {
      // Preserve UTF-8 names while refusing overlong, surrogate and invalid
      // code points. Invalid metadata must not bind another physical column.
      const auto first=static_cast<unsigned char>(value);
      if (first>=0x80) {
        const unsigned width=first>=0xf0 ? 4 : first>=0xe0 ? 3 : first>=0xc2 ? 2 : 0;
        if (!width || first>0xf4 || position+width-1>text.size())
          throw Error("invalid GeoParquet JSON UTF-8");
        unsigned codepoint=first & (width==4 ? 7 : width==3 ? 15 : 31);
        for (unsigned byte=1;byte<width;++byte) {
          const auto continuation=static_cast<unsigned char>(text[position++]);
          if ((continuation & 0xc0)!=0x80) throw Error("invalid GeoParquet JSON UTF-8");
          codepoint=(codepoint<<6)|(continuation & 63);
        }
        if (codepoint<(width==4 ? 0x10000u : width==3 ? 0x800u : 0x80u) ||
            codepoint>0x10ffff || (codepoint>=0xd800 && codepoint<=0xdfff))
          throw Error("invalid GeoParquet JSON UTF-8");
        append_utf8(output,codepoint); continue;
      }
      output.push_back(value);
      continue;
    }
    if (position >= text.size())
      throw Error( "invalid GeoParquet JSON escape");
    value = text[position++];
    switch (value) {
      case '"': case '\\': case '/': output.push_back(value); break;
      case 'b': output.push_back('\b'); break;
      case 'f': output.push_back('\f'); break;
      case 'n': output.push_back('\n'); break;
      case 'r': output.push_back('\r'); break;
      case 't': output.push_back('\t'); break;
      case 'u': {
        if (position + 4 > text.size())
          throw Error( "invalid GeoParquet JSON unicode escape");
        unsigned codepoint{};
        for (unsigned digit = 0; digit < 4; ++digit)
          codepoint = (codepoint << 4) | json_hex(text[position++]);
        if (codepoint >= 0xd800 && codepoint <= 0xdbff) {
          if (position+6>text.size() || text[position]!='\\' || text[position+1]!='u')
            throw Error("invalid GeoParquet JSON surrogate escape");
          position+=2; unsigned low{};
          for (unsigned digit=0;digit<4;++digit) low=(low<<4)|json_hex(text[position++]);
          if (low<0xdc00 || low>0xdfff) throw Error("invalid GeoParquet JSON surrogate escape");
          codepoint=0x10000+((codepoint-0xd800)<<10)+(low-0xdc00);
        } else if (codepoint>=0xdc00 && codepoint<=0xdfff) {
          throw Error("invalid GeoParquet JSON surrogate escape");
        }
        append_utf8(output, codepoint);
        break;
      }
      default: throw Error( "invalid GeoParquet JSON escape");
    }
  }
  throw Error( "unterminated GeoParquet JSON string");
}

void skip_json_value(std::string_view text, std::size_t& position,unsigned depth=0);

void skip_json_sequence(std::string_view text, std::size_t& position,
                        char open, char close, bool object,unsigned depth) {
  if (depth>=63) throw Error("GeoParquet JSON nesting limit exceeded");
  if (position >= text.size() || text[position++] != open)
    throw Error( "invalid GeoParquet JSON container");
  json_space(text, position);
  if (position < text.size() && text[position] == close) {
    ++position;
    return;
  }
  while (position < text.size()) {
    if (object) {
      // Opaque objects are syntax-checked here. Metadata consumers decide
      // whether duplicate members are ambiguous or merely disable a hint.
      (void)json_string(text, position);
      json_space(text, position);
      if (position >= text.size() || text[position++] != ':')
        throw Error( "invalid GeoParquet JSON member");
    }
    skip_json_value(text, position,depth+1);
    json_space(text, position);
    if (position < text.size() && text[position] == close) {
      ++position;
      return;
    }
    if (position >= text.size() || text[position++] != ',')
      throw Error( "invalid GeoParquet JSON separator");
    json_space(text, position);
  }
  throw Error( "unterminated GeoParquet JSON container");
}

void skip_json_value(std::string_view text, std::size_t& position,unsigned depth) {
  json_space(text, position);
  if (position >= text.size())
    throw Error( "missing GeoParquet JSON value");
  if (text[position] == '"') {
    (void)json_string(text, position);
    return;
  }
  if (text[position] == '{') {
    skip_json_sequence(text, position, '{', '}', true,depth);
    return;
  }
  if (text[position] == '[') {
    skip_json_sequence(text, position, '[', ']', false,depth);
    return;
  }
  auto const begin = position;
  while (position < text.size() && text[position] != ',' &&
         text[position] != '}' && text[position] != ']' &&
         !std::isspace(static_cast<unsigned char>(text[position])))
    ++position;
  if (position == begin)
    throw Error( "invalid GeoParquet JSON value");
  const auto token=text.substr(begin,position-begin);
  if (token=="null" || token=="true" || token=="false") return;
  size_t i=0;
  auto digit=[&]{return i<token.size() && token[i]>='0' && token[i]<='9';};
  if (i<token.size() && token[i]=='-') ++i;
  if (!digit()) throw Error("invalid GeoParquet JSON number");
  if (token[i]=='0') ++i;
  else while (digit()) ++i;
  if (i<token.size() && token[i]=='.') {
    ++i; if (!digit()) throw Error("invalid GeoParquet JSON number");
    while (digit()) ++i;
  }
  if (i<token.size() && (token[i]=='e' || token[i]=='E')) {
    ++i; if (i<token.size() && (token[i]=='+' || token[i]=='-')) ++i;
    if (!digit()) throw Error("invalid GeoParquet JSON number");
    while (digit()) ++i;
  }
  if (i!=token.size()) throw Error("invalid GeoParquet JSON literal");
}

struct JsonMember final {
  std::string key;
  std::size_t begin{};
  std::size_t end{};
};

std::vector<JsonMember> json_members(std::string_view text) {
  std::size_t position{};
  json_space(text, position);
  if (position >= text.size() || text[position++] != '{')
    throw Error( "GeoParquet metadata must be an object");
  std::vector<JsonMember> result;
  std::unordered_set<std::string> keys;
  json_space(text, position);
  if (position < text.size() && text[position] == '}') {
    ++position;
    json_space(text, position);
    if (position != text.size())
      throw Error( "trailing GeoParquet JSON content");
    return result;
  }
  while (position < text.size()) {
    auto key = json_string(text, position);
    if (!keys.insert(key).second)
      throw Error( "duplicate GeoParquet JSON member");
    json_space(text, position);
    if (position >= text.size() || text[position++] != ':')
      throw Error( "invalid GeoParquet JSON member");
    json_space(text, position);
    auto const begin = position;
    skip_json_value(text, position);
    result.push_back({std::move(key), begin, position});
    json_space(text, position);
    if (position < text.size() && text[position] == '}') {
      ++position;
      json_space(text, position);
      if (position != text.size())
        throw Error( "trailing GeoParquet JSON content");
      return result;
    }
    if (position >= text.size() || text[position++] != ',')
      throw Error( "invalid GeoParquet JSON separator");
    json_space(text, position);
  }
  throw Error( "unterminated GeoParquet JSON object");
}

JsonMember const* json_member(std::vector<JsonMember> const& members,
                              std::string_view key) noexcept {
  auto const found = std::find_if(members.begin(), members.end(),
                                  [&](auto const& item) { return item.key == key; });
  return found == members.end() ? nullptr : &*found;
}

std::string json_member_string(std::string_view text, JsonMember const& member) {
  auto position = member.begin;
  auto result = json_string(text, position);
  if (position != member.end)
    throw Error( "invalid GeoParquet JSON string value");
  return result;
}

// A JSON string value, or nullopt when the value is anything else or is
// malformed. Never throws a StatusError: for optimization hints only.
std::optional<std::string> json_optional_string(std::string_view text,
                                                JsonMember const& member) {
  try {
    auto position = member.begin;
    json_space(text, position);
    if (position >= member.end || text[position] != '"') return std::nullopt;
    return json_member_string(text, member);
  } catch (Error const&) {
    return std::nullopt;
  }
}

// A JSON array of strings, or nullopt when the value is not one.
std::optional<std::vector<std::string>> json_string_array(std::string_view text,
                                                          JsonMember const& member) {
  auto position = member.begin;
  json_space(text, position);
  if (position >= member.end || text[position++] != '[') return std::nullopt;
  std::vector<std::string> values;
  json_space(text, position);
  if (position < member.end && text[position] == ']') return values;
  while (position < member.end) {
    if (text[position] != '"') return std::nullopt;
    values.push_back(json_string(text, position));
    json_space(text, position);
    if (position < member.end && text[position] == ']') return values;
    if (position >= member.end || text[position++] != ',') return std::nullopt;
    json_space(text, position);
  }
  return std::nullopt;
}

// Leaf paths of a GeoParquet 1.1 covering `{"bbox": {"xmin": [...], ...}}`
// in {xmin, ymin, xmax, ymax} order, or empty when the covering has no bbox
// or a shape this reader does not recognize. A covering is only an
// optimization hint: an unrecognized one disables pruning, never the read.
std::vector<std::vector<std::string>> covering_bbox_leaves_or_throw(
    std::string_view object, JsonMember const& covering) {
  auto const text = object.substr(covering.begin, covering.end - covering.begin);
  if (text.empty() || text.front() != '{') return {};
  auto const members = json_members(text);
  auto const* bbox = json_member(members, "bbox");
  if (bbox == nullptr) return {};
  auto const body = text.substr(bbox->begin, bbox->end - bbox->begin);
  if (body.empty() || body.front() != '{') return {};
  auto const leaves = json_members(body);
  std::vector<std::vector<std::string>> result;
  for (auto const* key : {"xmin", "ymin", "xmax", "ymax"}) {
    auto const* leaf = json_member(leaves, key);
    if (leaf == nullptr) return {};
    auto path = json_string_array(body, *leaf);
    if (!path.has_value() || path->empty() ||
        std::any_of(path->begin(), path->end(),
                    [](auto const& part) { return part.empty(); }))
      return {};
    result.push_back(std::move(*path));
  }
  return result;
}

std::vector<std::vector<std::string>> covering_bbox_leaves(
    std::string_view object, JsonMember const& covering) {
  try {
    return covering_bbox_leaves_or_throw(object, covering);
  } catch (Error const&) {
    return {};
  }
}

void canonical_string(std::string& output, std::string_view value) {
  static constexpr char hex[] = "0123456789abcdef";
  output.push_back('"');
  for (auto const character : value) {
    auto const byte = static_cast<unsigned char>(character);
    if (character == '"' || character == '\\') {
      output.push_back('\\');
      output.push_back(character);
    } else if (byte < 0x20) {
      output += "\\u00";
      output.push_back(hex[byte >> 4]);
      output.push_back(hex[byte & 15]);
    } else {
      output.push_back(character);
    }
  }
  output.push_back('"');
}

enum class Level { Root, Columns, Column, PandasRoot, IndexColumns, IndexColumn, Other };

bool json_integer(std::string_view token) noexcept {
  auto const digits = token.substr(!token.empty() && token.front() == '-');
  return !digits.empty() &&
         std::all_of(digits.begin(), digits.end(), [](char value) { return value >= '0' && value <= '9'; });
}

// Removes the start, stop and step of a pandas RangeIndex descriptor, which
// describe only its own file's rows. A descriptor names its kind once, and a
// range descriptor holds each bound once as an integer, with a nonzero step.
void strip_range_bounds(std::vector<std::pair<std::string, std::string>>& members) {
  auto const count = [&](std::string_view key) {
    return std::count_if(members.begin(), members.end(),
                         [&](auto const& member) { return member.first == key; });
  };
  auto const value = [&](std::string_view key) -> std::string const& {
    return std::find_if(members.begin(), members.end(),
                        [&](auto const& member) { return member.first == key; })->second;
  };
  if (count("kind") > 1) throw Error("duplicate pandas index descriptor kind");
  if (count("kind") == 0 || value("kind") != "\"range\"") return;
  for (std::string_view const key : {"start", "stop", "step"})
    if (count(key) != 1 || !json_integer(value(key)))
      throw Error("malformed pandas RangeIndex descriptor");
  if (value("step") == "0" || value("step") == "-0")
    throw Error("malformed pandas RangeIndex descriptor");
  members.erase(std::remove_if(members.begin(), members.end(),
                               [](auto const& member) {
                                 return member.first == "start" || member.first == "stop" ||
                                        member.first == "step";
                               }),
                members.end());
}

// Requires syntactically valid JSON within the parser's nesting limit.
void canonical_value(std::string_view text, std::size_t& position, Level level,
                     std::string& output) {
  json_space(text, position);
  if (text[position] == '"') {
    canonical_string(output, json_string(text, position));
    return;
  }
  if (text[position] == '[') {
    ++position;
    output.push_back('[');
    json_space(text, position);
    for (bool first = true; text[position] != ']'; first = false) {
      if (!first) {
        ++position;
        output.push_back(',');
      }
      canonical_value(text, position,
                      level == Level::IndexColumns ? Level::IndexColumn : Level::Other, output);
      json_space(text, position);
    }
    ++position;
    output.push_back(']');
    return;
  }
  if (text[position] == '{') {
    ++position;
    std::vector<std::pair<std::string, std::string>> members;
    json_space(text, position);
    for (bool first = true; text[position] != '}'; first = false) {
      if (!first) ++position;
      auto key = json_string(text, position);
      json_space(text, position);
      ++position;
      auto const child = level == Level::Root && key == "columns"                ? Level::Columns
                         : level == Level::Columns                               ? Level::Column
                         : level == Level::PandasRoot && key == "index_columns" ? Level::IndexColumns
                                                                                 : Level::Other;
      std::string value;
      canonical_value(text, position, child, value);
      json_space(text, position);
      if (level == Level::Column && key == "bbox") continue;
      members.emplace_back(std::move(key), std::move(value));
    }
    ++position;
    if (level == Level::IndexColumn) strip_range_bounds(members);
    std::stable_sort(members.begin(), members.end(),
                     [](auto const& left, auto const& right) { return left.first < right.first; });
    output.push_back('{');
    for (std::size_t index = 0; index < members.size(); ++index) {
      if (index) output.push_back(',');
      canonical_string(output, members[index].first);
      output.push_back(':');
      output += members[index].second;
    }
    output.push_back('}');
    return;
  }
  auto const begin = position;
  while (position < text.size() && text[position] != ',' && text[position] != '}' &&
         text[position] != ']' && !std::isspace(static_cast<unsigned char>(text[position])))
    ++position;
  output.append(text.substr(begin, position - begin));
}

} // namespace

std::string datasetDeclaration(std::string_view geo) {
  (void)parseGeoParquet(geo);
  std::string result;
  if (geo.empty()) return result;
  std::size_t position{};
  canonical_value(geo, position, Level::Root, result);
  return result;
}

std::string pandasDatasetDeclaration(std::string_view pandas) {
  if (pandas.size() > (4u << 20)) throw Error("pandas metadata byte limit exceeded");
  std::size_t position{};
  skip_json_value(pandas, position);
  json_space(pandas, position);
  if (position != pandas.size()) throw Error("trailing pandas JSON content");
  std::string result;
  position = 0;
  canonical_value(pandas, position, Level::PandasRoot, result);
  return result;
}

std::vector<Column> parseGeoParquet(std::string_view geo) {
  if (geo.empty()) return {};
  if (geo.size() > (4u << 20)) throw Error("GeoParquet metadata byte limit exceeded");
  auto const root = json_members(geo);
  auto const* primary_member = json_member(root, "primary_column");
  auto const primary = primary_member == nullptr ? std::string{}
      : json_member_string(geo, *primary_member);
  if (primary_member != nullptr && primary.empty())
    throw Error("GeoParquet primary_column must name a declared geometry");
  auto const* columns_member = json_member(root, "columns");
  if (columns_member == nullptr)
    throw Error( "GeoParquet metadata has no columns object");
  auto const body = geo.substr(columns_member->begin,
                               columns_member->end - columns_member->begin);
  auto const columns = json_members(body);
  if (columns.empty())
    throw Error( "GeoParquet columns object is empty");
  if (columns.size() > 4096) throw Error("GeoParquet column limit exceeded");
  std::vector<Column> result;
  for (auto const& entry : columns) {
    Column column; column.name=entry.key;
    column.primary = primary_member != nullptr && column.name == primary;
    auto const object = body.substr(entry.begin, entry.end - entry.begin);
    auto const members = json_members(object);
    if (auto const* encoding = json_member(members, "encoding"))
      column.encoding = json_member_string(object, *encoding);
    if (column.encoding.empty()) column.encoding = "WKB";
    bool has_z{};
    bool has_m{};
    if (auto const* geometry_types = json_member(members, "geometry_types")) {
      // An unrecognized type string makes the column undeclared (mask 0,
      // the same as an empty list), never a narrower declaration.
      bool unrecognized{};
      auto position = geometry_types->begin;
      json_space(object, position);
      if (position >= object.size() || object[position++] != '[')
        throw Error(
                          "GeoParquet geometry_types must be an array");
      json_space(object, position);
      while (position < geometry_types->end && object[position] != ']') {
        auto geometry_type = json_string(object, position);
        if (geometry_type.ends_with(" ZM")) {
          has_z = true; has_m = true; geometry_type.resize(geometry_type.size() - 3);
        } else if (geometry_type.ends_with(" Z")) {
          has_z = true; geometry_type.resize(geometry_type.size() - 2);
        } else if (geometry_type.ends_with(" M")) {
          has_m = true; geometry_type.resize(geometry_type.size() - 2);
        }
        if (geometry_type == "Point") column.family_mask |= Point;
        else if (geometry_type == "MultiPoint")
          column.family_mask |= MultiPoint;
        else if (geometry_type == "LineString")
          column.family_mask |= LineString;
        else if (geometry_type == "MultiLineString")
          column.family_mask |= MultiLineString;
        else if (geometry_type == "Polygon")
          column.family_mask |= Polygon;
        else if (geometry_type == "MultiPolygon")
          column.family_mask |= MultiPolygon;
        else if (geometry_type == "GeometryCollection")
          column.family_mask |= GeometryCollection;
        else
          unrecognized = true;
        json_space(object, position);
        if (position < geometry_types->end && object[position] == ',') {
          ++position;
          json_space(object, position);
        } else {
          break;
        }
      }
      if (position >= geometry_types->end || object[position] != ']')
        throw Error( "invalid GeoParquet geometry_types");
      if (unrecognized) column.family_mask = 0;
    }
    column.crs = Crs::Omitted;
    if (auto const* crs = json_member(members, "crs")) {
      auto value = object.substr(crs->begin, crs->end - crs->begin);
      if (!value.empty() && value.front() == '{') {
        column.crs_json = std::string{value};
        column.crs = Crs::Object;
      } else {
        column.crs =
            value == "null" ? Crs::Null : Crs::Other;
      }
    }
    column.axes = has_z && has_m ? Axes::XYZM
                           : has_z       ? Axes::XYZ
                           : has_m       ? Axes::XYM
                                         : Axes::XY;
    // Row-group bounds for pruning. Planar edges only: a spherical edge can
    // leave the box spanned by its vertices.
    // An absent `edges` is planar; anything but the string "planar"
    // (spherical, null, a non-string or a malformed value) disables pruning
    // without failing the open.
    column.edges = Edges::Planar;
    if (auto const* edges = json_member(members, "edges")) {
      auto const value = json_optional_string(object, *edges);
      column.edges = value == "planar"      ? Edges::Planar
                              : value == "spherical" ? Edges::Spherical
                                                     : Edges::Other;
    }
    if (column.edges == Edges::Planar) {
    if (auto const* covering = json_member(members, "covering"))
      column.bbox_leaves = covering_bbox_leaves(object, *covering);
    if (column.bbox_leaves.empty() && column.encoding == "point") {
      column.bbox_leaves = {{column.name, "x"}, {column.name, "y"},
                            {column.name, "x"}, {column.name, "y"}};
    }
    }
    result.push_back(std::move(column));
  }
  if (primary_member != nullptr &&
      std::none_of(result.begin(), result.end(), [](auto const& column) { return column.primary; }))
    throw Error("GeoParquet primary_column must name a declared geometry");
  return result;
}

namespace {
bool ascii_equal(std::string_view left, std::string_view right) noexcept {
  return left.size()==right.size() &&
         std::equal(left.begin(), left.end(), right.begin(), [](char a, char b) {
           auto const fold = [](char c) { return c>='A' && c<='Z' ? c+('a'-'A') : c; };
           return fold(a)==fold(b);
         });
}

std::optional<std::int32_t> positive_code(std::string_view digits) noexcept {
  if (digits.empty() || digits.size()>10) return std::nullopt;
  std::int64_t value{};
  for (auto const digit : digits) {
    if (digit<'0' || digit>'9') return std::nullopt;
    value=value*10+(digit-'0');
  }
  if (value<1 || value>INT32_MAX) return std::nullopt;
  return static_cast<std::int32_t>(value);
}

struct AuthorityCode {
  std::string authority;
  std::int32_t code;
};

std::optional<AuthorityCode> projjson_id(std::string_view object) {
  auto const members = json_members(object);
  auto const* id = json_member(members, "id");
  if (id == nullptr) return std::nullopt;
  auto const body = object.substr(id->begin, id->end - id->begin);
  if (body.empty() || body.front() != '{') return std::nullopt;
  auto const fields = json_members(body);
  auto const* authority = json_member(fields, "authority");
  auto const* code = json_member(fields, "code");
  if (authority == nullptr || code == nullptr) return std::nullopt;
  auto const name = json_optional_string(body, *authority);
  if (!name.has_value()) return std::nullopt;
  auto const text = json_optional_string(body, *code);
  auto const number = positive_code(text ? std::string_view{*text}
                                        : body.substr(code->begin, code->end - code->begin));
  if (!number) return std::nullopt;
  return AuthorityCode{*name, *number};
}

struct SridAuthorityRow {
  std::optional<std::string_view> authority;
  std::optional<std::int32_t> code;
  std::int32_t srid;
};
#include "srid_authority_rows.inc"

std::optional<std::int32_t> catalog_srid(Crs crs, std::string_view crs_json) {
  if (crs != Crs::Object) return std::nullopt;
  auto const id = projjson_id(crs_json);
  if (!id) return std::nullopt;
  std::string_view const authority = ascii_equal(id->authority, "EPSG") ? "EPSG"
                                   : ascii_equal(id->authority, "ESRI") ? "ESRI" : "";
  if (authority.empty()) return std::nullopt;
  auto const key = std::pair{std::optional{authority}, std::optional{id->code}};
  auto const end = std::end(srid_authority_rows);
  auto const found = std::lower_bound(std::begin(srid_authority_rows), end, key,
      [](auto const& row, auto const& value) {
        return std::pair{row.authority, row.code} < value;
      });
  if (found == end || std::pair{found->authority, found->code} != key) return std::nullopt;
  return found->srid;
}
} // namespace

std::optional<SridAuthority> postgisAuthority(std::int32_t srid) noexcept {
  auto const found = std::find_if(std::begin(srid_authority_rows), std::end(srid_authority_rows),
      [srid](auto const& row) { return row.srid == srid; });
  if (found == std::end(srid_authority_rows) || !found->authority || !found->code)
    return std::nullopt;
  return SridAuthority{*found->authority, *found->code};
}

GeoArrowField parseGeoArrowMetadata(std::string_view metadata) {
  GeoArrowField result;
  if (metadata.size() > (4u << 20)) throw Error("GeoArrow metadata byte limit exceeded");
  std::size_t position{};
  json_space(metadata, position);
  if (position == metadata.size()) return result;
  auto const members = json_members(metadata);
  if (auto const* crs = json_member(members, "crs")) {
    auto const value = metadata.substr(crs->begin, crs->end - crs->begin);
    if (value == "null") {
      result.crs = Crs::Null;
    } else {
      result.crs = !value.empty() && value.front() == '{' ? Crs::Object : Crs::Other;
      result.crs_json = std::string{value};
    }
  }
  if (auto const* crs_type = json_member(members, "crs_type")) {
    auto value = json_optional_string(metadata, *crs_type);
    if (!value.has_value()) throw Error("GeoArrow crs_type must be a string");
    result.crs_type = std::move(*value);
  }
  if (auto const* edges = json_member(members, "edges")) {
    result.edges_declared = true;
    auto const value = json_optional_string(metadata, *edges);
    result.edges = value == "planar"      ? Edges::Planar
                   : value == "spherical" ? Edges::Spherical
                                          : Edges::Other;
  }
  return result;
}

std::optional<std::int32_t> epsgCode(Crs crs, std::string_view crs_json) {
  try {
    if (crs == Crs::Object) {
      auto const id = projjson_id(crs_json);
      return id && ascii_equal(id->authority, "EPSG") ? std::optional{id->code} : std::nullopt;
    }
    if (crs != Crs::Other || crs_json.empty() || crs_json.front() != '"') return std::nullopt;
    std::size_t position{};
    auto const text = json_string(crs_json, position);
    auto const colon = text.find(':');
    if (colon == std::string::npos || !ascii_equal(std::string_view{text}.substr(0, colon), "EPSG"))
      return std::nullopt;
    return positive_code(std::string_view{text}.substr(colon + 1));
  } catch (Error const&) {
    return std::nullopt;
  }
}

std::optional<std::int32_t> postgisSrid(GeoArrowField const& field) {
  if (field.crs == Crs::Object) {
    try { return catalog_srid(field.crs, field.crs_json); }
    catch (Error const&) { return std::nullopt; }
  }
  if (field.crs_type != "srid" || field.crs != Crs::Other || field.crs_json.empty() ||
      field.crs_json.front() != '"')
    return std::nullopt;
  try {
    std::size_t position{};
    auto const text = json_string(field.crs_json, position);
    if (position != field.crs_json.size()) return std::nullopt;
    return positive_code(text);
  } catch (Error const&) {
    return std::nullopt;
  }
}

std::optional<std::int32_t> postgisSrid(Column const& column) {
  try { return catalog_srid(column.crs, column.crs_json); }
  catch (Error const&) { return std::nullopt; }
}

} // namespace cugeo::geometry::metadata
