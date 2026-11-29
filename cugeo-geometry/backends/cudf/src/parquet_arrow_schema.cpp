// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0


// nanoarrow first: arrow_c_abi.h defines ARROW_FLAG_DICTIONARY_ORDERED without
// the Arrow C stream interface, and nanoarrow skips both behind that macro.
#include "vendored_nanoarrow.hpp"
#include <flatcc/flatcc_builder.h>
#include <nanoarrow/ipc/flatcc_generated.h>

#include "parquet_source_internal.hpp"
#include "api_boundary.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#define CUGEO_GEOMETRY_CUDF_ARROW_FB(x) FLATBUFFERS_WRAP_NAMESPACE(org_apache_arrow_flatbuf, x)

namespace cugeo::geometry::cudf::detail::parquet_source_internal {
namespace {

[[noreturn]] void undecodable(std::string_view reason)
{
  throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                    std::string{"undecodable Parquet ARROW:schema: "} +
                        std::string{reason});
}

int base64_digit(char value) noexcept
{
  if (value >= 'A' && value <= 'Z') return value - 'A';
  if (value >= 'a' && value <= 'z') return value - 'a' + 26;
  if (value >= '0' && value <= '9') return value - '0' + 52;
  if (value == '+') return 62;
  if (value == '/') return 63;
  return -1;
}

// RFC 4648 base64 with padding, the encoding Arrow writers use.
std::string base64_decode(std::string_view text)
{
  if (text.empty() || text.size() % 4 != 0) undecodable("base64 length");
  std::size_t padding{};
  while (padding < 2 && text[text.size() - 1 - padding] == '=') ++padding;
  std::string result;
  result.reserve(text.size() / 4 * 3);
  for (std::size_t group = 0; group < text.size(); group += 4) {
    std::uint32_t bits{};
    auto const last = group + 4 == text.size();
    for (std::size_t index = 0; index < 4; ++index) {
      auto const position = group + index;
      auto const padded = last && position >= text.size() - padding;
      auto const digit = padded ? 0 : base64_digit(text[position]);
      if (digit < 0) undecodable("base64 digit");
      bits = (bits << 6) | static_cast<std::uint32_t>(digit);
    }
    auto const bytes = last ? 3 - padding : 3;
    for (std::size_t index = 0; index < bytes; ++index)
      result.push_back(static_cast<char>((bits >> (16 - 8 * index)) & 0xffu));
  }
  return result;
}

// The declaration is a sequence of tags and length-prefixed byte strings, so
// distinct schemas never serialize alike.
void append_bytes(std::string& out, std::string_view value)
{
  std::array<char, 8> length{};
  auto size = static_cast<std::uint64_t>(value.size());
  for (auto& byte : length) {
    byte = static_cast<char>(size & 0xffu);
    size >>= 8;
  }
  out.append(length.data(), length.size());
  out.append(value);
}

void append_number(std::string& out, std::int64_t value)
{
  append_bytes(out, std::to_string(value));
}

void append_string(std::string& out, flatbuffers_string_t value)
{
  out.push_back(value == nullptr ? '0' : '1');
  if (value != nullptr)
    append_bytes(out, {value, flatbuffers_string_len(value)});
}

// Entries in key order, as Arrow compares metadata (KeyValueMetadata::Equals).
void append_metadata(std::string& out, CUGEO_GEOMETRY_CUDF_ARROW_FB(KeyValue_vec_t) entries,
                     bool schema_level)
{
  auto const count = CUGEO_GEOMETRY_CUDF_ARROW_FB(KeyValue_vec_len(entries));
  std::vector<std::pair<std::string, std::string>> sorted;
  sorted.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    auto const entry = CUGEO_GEOMETRY_CUDF_ARROW_FB(KeyValue_vec_at(entries, index));
    auto const key = CUGEO_GEOMETRY_CUDF_ARROW_FB(KeyValue_key(entry));
    auto const value = CUGEO_GEOMETRY_CUDF_ARROW_FB(KeyValue_value(entry));
    std::string key_part;
    append_string(key_part, key);
    std::string value_part;
    auto const name = key == nullptr
                          ? std::string_view{}
                          : std::string_view{key, flatbuffers_string_len(key)};
    if (schema_level && value != nullptr && (name == "geo" || name == "pandas")) {
      std::string_view const text{value, flatbuffers_string_len(value)};
      value_part.push_back('1');
      append_bytes(value_part, name == "geo" ? geoparquet_declaration(text)
                                             : pandas_declaration(text));
    } else {
      append_string(value_part, value);
    }
    sorted.emplace_back(std::move(key_part), std::move(value_part));
  }
  std::sort(sorted.begin(), sorted.end());
  append_number(out, static_cast<std::int64_t>(count));
  for (auto const& [key, value] : sorted) {
    out.append(key);
    out.append(value);
  }
}

void append_int_type(std::string& out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Int_table_t) type)
{
  append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Int_bitWidth(type)));
  append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Int_is_signed(type)));
}

// The parameters of a field's type, each read through its accessor, which
// returns the format's default for an absent member. The verifier admits a
// type tag whose payload table is absent, which no typed accessor accepts,
// and refuses a payload under Type_NONE, so a present payload has a type.
void append_type(std::string& out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_table_t) field)
{
  auto const tag = CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_type_type(field));
  auto const type = CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_type_get(field));
  if (type == nullptr) undecodable("field without a type table");
  append_number(out, tag);
  switch (tag) {
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Null):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Binary):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Utf8):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Bool):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_List):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Struct_):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_LargeBinary):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_LargeUtf8):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_LargeList):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_RunEndEncoded):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_BinaryView):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Utf8View):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_ListView):
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_LargeListView):
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Int):
      append_int_type(out, static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Int_table_t)>(type));
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_FloatingPoint):
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(FloatingPoint_precision(
                             static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(FloatingPoint_table_t)>(type))));
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Decimal): {
      auto const decimal = static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Decimal_table_t)>(type);
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Decimal_precision(decimal)));
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Decimal_scale(decimal)));
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Decimal_bitWidth(decimal)));
      return;
    }
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Date):
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Date_unit(
                             static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Date_table_t)>(type))));
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Time): {
      auto const time = static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Time_table_t)>(type);
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Time_unit(time)));
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Time_bitWidth(time)));
      return;
    }
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Timestamp): {
      auto const timestamp = static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Timestamp_table_t)>(type);
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Timestamp_unit(timestamp)));
      append_string(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Timestamp_timezone(timestamp)));
      return;
    }
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Interval):
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Interval_unit(
                             static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Interval_table_t)>(type))));
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Duration):
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Duration_unit(
                             static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Duration_table_t)>(type))));
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_FixedSizeBinary):
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(FixedSizeBinary_byteWidth(
                             static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(FixedSizeBinary_table_t)>(type))));
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_FixedSizeList):
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(FixedSizeList_listSize(
                             static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(FixedSizeList_table_t)>(type))));
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Map):
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Map_keysSorted(
                             static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Map_table_t)>(type))));
      return;
    case CUGEO_GEOMETRY_CUDF_ARROW_FB(Type_Union): {
      auto const type_union = static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Union_table_t)>(type);
      append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Union_mode(type_union)));
      auto const ids = CUGEO_GEOMETRY_CUDF_ARROW_FB(Union_typeIds(type_union));
      out.push_back(ids == nullptr ? '0' : '1');
      auto const count = flatbuffers_int32_vec_len(ids);
      append_number(out, static_cast<std::int64_t>(count));
      for (std::size_t index = 0; index < count; ++index)
        append_number(out, flatbuffers_int32_vec_at(ids, index));
      return;
    }
    default:
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "Parquet ARROW:schema field type " + std::to_string(tag) +
                            " is newer than the Arrow format this build decodes");
  }
}

void append_field(std::string& out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_table_t) field)
{
  append_string(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_name(field)));
  append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_nullable(field)));
  append_type(out, field);
  // A dictionary's id numbers it within one IPC stream; it is not part of
  // the field's type.
  auto const dictionary = CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_dictionary(field));
  out.push_back(dictionary == nullptr ? '0' : '1');
  if (dictionary != nullptr) {
    auto const index = CUGEO_GEOMETRY_CUDF_ARROW_FB(DictionaryEncoding_indexType(dictionary));
    // An absent index type is a signed 32-bit integer (Arrow Schema.fbs).
    if (index == nullptr) {
      append_number(out, 32);
      append_number(out, 1);
    } else {
      append_int_type(out, index);
    }
    append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(DictionaryEncoding_isOrdered(dictionary)));
    append_number(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(DictionaryEncoding_dictionaryKind(dictionary)));
  }
  auto const children = CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_children(field));
  auto const count = CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_vec_len(children));
  append_number(out, static_cast<std::int64_t>(count));
  for (std::size_t index = 0; index < count; ++index)
    append_field(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_vec_at(children, index)));
  append_metadata(out, CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_custom_metadata(field)), false);
}

struct Decoder final {
  Decoder()
  {
    if (ArrowIpcDecoderInit(&value) != NANOARROW_OK) throw std::bad_alloc{};
  }
  Decoder(Decoder const&) = delete;
  Decoder& operator=(Decoder const&) = delete;
  ~Decoder() { ArrowIpcDecoderReset(&value); }
  ArrowIpcDecoder value{};
};

}

std::string arrow_schema_declaration(std::string_view encoded)
{
  auto const message = base64_decode(encoded);
  ArrowBufferView view{};
  view.data.data = message.data();
  view.size_bytes = static_cast<std::int64_t>(message.size());
  Decoder decoder;
  ArrowError error{};
  if (ArrowIpcDecoderVerifyHeader(&decoder.value, view, &error) != NANOARROW_OK)
    undecodable(error.message);
  if (decoder.value.message_type != NANOARROW_IPC_MESSAGE_TYPE_SCHEMA)
    undecodable("not a Schema message");
  std::int32_t prefix{};
  if (ArrowIpcDecoderPeekHeader(&decoder.value, view, &prefix, &error) !=
      NANOARROW_OK)
    undecodable(error.message);
  auto const root = CUGEO_GEOMETRY_CUDF_ARROW_FB(Message_as_root(message.data() + prefix));
  auto const schema = static_cast<CUGEO_GEOMETRY_CUDF_ARROW_FB(Schema_table_t)>(
      CUGEO_GEOMETRY_CUDF_ARROW_FB(Message_header_get(root)));
  if (schema == nullptr) undecodable("Schema message without a schema");
  std::string result;
  auto const fields = CUGEO_GEOMETRY_CUDF_ARROW_FB(Schema_fields(schema));
  auto const count = CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_vec_len(fields));
  append_number(result, static_cast<std::int64_t>(count));
  for (std::size_t index = 0; index < count; ++index)
    append_field(result, CUGEO_GEOMETRY_CUDF_ARROW_FB(Field_vec_at(fields, index)));
  append_metadata(result, CUGEO_GEOMETRY_CUDF_ARROW_FB(Schema_custom_metadata(schema)), true);
  return result;
}

}

#undef CUGEO_GEOMETRY_CUDF_ARROW_FB
