// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Parquet source handles: open, schema/GeoParquet inspection and source info.

#include "parquet_source.hpp"
#include "parquet_source_internal.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "identity.hpp"
#include "kvikio_setup.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "parquet_column_view.hpp"
#include "parquet_decimal.hpp"
#include "parquet_bbox_prune.hpp"
#include "parquet_source_descriptor.hpp"
#include "process_identity.hpp"
#include "sha256.hpp"
#include "table_records.hpp"
#include "wkb_statistics.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <sys/stat.h>

using cugeo::geometry::cudf::detail::SourceColumnMetadata;
using cugeo::geometry::cudf::detail::SourceTableMetadata;

cugeo_geometry_cudf_parquet_source::cugeo_geometry_cudf_parquet_source(
    std::pmr::memory_resource* resource, cugeo_geometry_cudf_context* context,
    SourceTableMetadata metadata,
    std::shared_ptr<cugeo::geometry::cudf::detail::ParquetOpenedDataset> dataset)
    : RefCounted(resource), context_(context),
      creator_pid_(cugeo::geometry::cudf::detail::current_process_id()),
      metadata_(std::move(metadata)), dataset_(std::move(dataset)) {
  if (resource == nullptr || context_ == nullptr || dataset_ == nullptr ||
      dataset_->datasources.size() != metadata_.paths.size() ||
      dataset_->footers.size() != metadata_.paths.size() ||
      dataset_->stamps.size() != metadata_.paths.size() ||
      context_->creator_pid() != creator_pid_) {
    throw cugeo::geometry::cudf::detail::StatusError(
        CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Parquet source context");
  }
  context_->retain();
}

void cugeo_geometry_cudf_parquet_source::destroy() noexcept {
  auto* context = context_;
  cugeo::geometry::cudf::detail::destroy_object(this);
  context->release();
}

namespace cugeo::geometry::cudf::detail {

using namespace parquet_source_internal;

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point start) noexcept {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

bool process_usable(cugeo_geometry_cudf_context const* context) noexcept {
  return context != nullptr && context->creator_pid() == current_process_id();
}

std::optional<ParquetDecimal> decimal_parameters(
    ::cudf::io::parquet::SchemaElement const& physical) {
  using Logical = ::cudf::io::parquet::LogicalType;
  auto precision = physical.decimal_precision;
  auto scale = physical.decimal_scale;
  if (physical.logical_type.has_value() &&
      physical.logical_type->type == Logical::DECIMAL) {
    if (!physical.logical_type->decimal_type.has_value())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "Parquet decimal logical type has no parameters");
    precision = physical.logical_type->decimal_type->precision;
    scale = physical.logical_type->decimal_type->scale;
  } else if (physical.converted_type !=
             ::cudf::io::parquet::ConvertedType::DECIMAL) {
    return std::nullopt;
  }
  if (precision <= 0 || scale < 0 || scale > precision)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "invalid Parquet decimal parameters");
  return ParquetDecimal{precision, scale};
}

// This reader decodes a BYTE_ARRAY decimal only from PLAIN data pages with
// RLE or BIT_PACKED levels. Its dictionary, DELTA_BYTE_ARRAY and
// DELTA_LENGTH_BYTE_ARRAY pages are not qualified through the STRING decode
// of BYTE_ARRAY decimals (read_projected), so any other encoding is refused
// from the footers before a page is read; widen the set with each encoding
// qualified against the reference.
// Decides, from one pass over the footers' chunks, whether a top-level
// BYTE_ARRAY column is decodable: every row group of every file holds exactly
// one chunk of it, which lists only those encodings and has no dictionary
// page. A dataset with no row groups has no chunk to refuse, so each of its
// columns is decodable.
class ByteArrayDecodable final {
 public:
  explicit ByteArrayDecodable(std::vector<::cudf::io::parquet::FileMetaData> const& footers) {
    using ::cudf::io::parquet::Encoding;
    for (auto const& footer : footers)
      for (auto const& group : footer.row_groups) {
        ++groups_;
        std::unordered_map<std::string_view, bool> chunks;
        for (auto const& chunk : group.columns) {
          auto const& meta = chunk.meta_data;
          if (meta.path_in_schema.size() != 1) continue;
          auto const passes =
              meta.type == ::cudf::io::parquet::Type::BYTE_ARRAY &&
              meta.dictionary_page_offset <= 0 && !meta.encodings.empty() &&
              std::ranges::all_of(meta.encodings, [](Encoding encoding) {
                return encoding == Encoding::PLAIN || encoding == Encoding::RLE ||
                       encoding == Encoding::BIT_PACKED;
              });
          // A second chunk of one name in a row group fails that group.
          auto const [found, first] = chunks.try_emplace(meta.path_in_schema.front(), passes);
          if (!first) found->second = false;
        }
        for (auto const& [name, passes] : chunks)
          if (passes) ++passing_[std::string{name}];
      }
  }

  [[nodiscard]] bool operator()(std::string const& name) const {
    auto const found = passing_.find(name);
    return (found == passing_.end() ? 0 : found->second) == groups_;
  }

 private:
  std::size_t groups_{};
  // Row groups whose one chunk of the column passes.
  std::unordered_map<std::string, std::size_t> passing_;
};

bool logical_type_equal(
    ::cuda::std::optional<::cudf::io::parquet::LogicalType> const& left,
    ::cuda::std::optional<::cudf::io::parquet::LogicalType> const& right) noexcept {
  if (left.has_value() != right.has_value()) return false;
  if (!left.has_value()) return true;
  if (left->type != right->type) return false;
  using Logical = ::cudf::io::parquet::LogicalType;
  switch (left->type) {
    case Logical::DECIMAL:
      if (!left->decimal_type.has_value() || !right->decimal_type.has_value())
        return false;
      return left->decimal_type->scale == right->decimal_type->scale &&
             left->decimal_type->precision == right->decimal_type->precision;
    case Logical::TIME:
      if (!left->time_type.has_value() || !right->time_type.has_value())
        return false;
      return left->time_type->isAdjustedToUTC == right->time_type->isAdjustedToUTC &&
             left->time_type->unit.type == right->time_type->unit.type;
    case Logical::TIMESTAMP:
      if (!left->timestamp_type.has_value() || !right->timestamp_type.has_value())
        return false;
      return left->timestamp_type->isAdjustedToUTC ==
               right->timestamp_type->isAdjustedToUTC &&
             left->timestamp_type->unit.type == right->timestamp_type->unit.type;
    case Logical::INTEGER:
      if (!left->int_type.has_value() || !right->int_type.has_value())
        return false;
      return left->int_type->bitWidth == right->int_type->bitWidth &&
             left->int_type->isSigned == right->int_type->isSigned;
    default: return true;
  }
}

bool schema_element_equal(::cudf::io::parquet::SchemaElement const& left,
                          ::cudf::io::parquet::SchemaElement const& right) noexcept {
  return left.type == right.type && left.type_length == right.type_length &&
         left.repetition_type == right.repetition_type && left.name == right.name &&
         left.num_children == right.num_children &&
         left.converted_type == right.converted_type &&
         left.decimal_scale == right.decimal_scale &&
         left.decimal_precision == right.decimal_precision &&
         left.field_id == right.field_id &&
         logical_type_equal(left.logical_type, right.logical_type) &&
         left.output_as_byte_array == right.output_as_byte_array &&
         left.arrow_type == right.arrow_type;
}

bool schema_equal(std::vector<::cudf::io::parquet::SchemaElement> const& left,
                  std::vector<::cudf::io::parquet::SchemaElement> const& right) noexcept {
  return left.size() == right.size() &&
         std::equal(left.begin(), left.end(), right.begin(), schema_element_equal);
}

std::vector<std::string> expand_paths(std::string const& path) {
  namespace fs = std::filesystem;
  std::error_code error;
  if (!fs::is_directory(path, error)) return {path};
  std::vector<std::string> paths;
  for (fs::directory_iterator iterator{path, error}, end;
       !error && iterator != end; iterator.increment(error)) {
    if (iterator->is_regular_file(error) &&
        iterator->path().extension() == ".parquet")
      paths.push_back(iterator->path().string());
  }
  if (error || paths.empty())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "empty Parquet directory");
  std::sort(paths.begin(), paths.end());
  return paths;
}

}

namespace parquet_source_internal {

ParquetFileStamp file_stamp(std::string const& path) {
  struct stat status{};
  if (::stat(path.c_str(), &status) != 0)
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "stat Parquet dataset file");
  auto const nanoseconds = [](timespec const& time) {
    return static_cast<std::int64_t>(time.tv_sec) * 1'000'000'000 +
           static_cast<std::int64_t>(time.tv_nsec);
  };
  return {static_cast<std::uint64_t>(status.st_dev),
          static_cast<std::uint64_t>(status.st_ino),
          static_cast<std::uint64_t>(status.st_size), nanoseconds(status.st_mtim),
          nanoseconds(status.st_ctim)};
}

bool query_profile_enabled() noexcept {
  auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

std::uint32_t source_type(::cudf::type_id type) noexcept {
  switch (type) {
    case ::cudf::type_id::BOOL8: return CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8;
    case ::cudf::type_id::INT8: return CUGEO_GEOMETRY_CUDF_SOURCE_INT8;
    case ::cudf::type_id::INT16: return CUGEO_GEOMETRY_CUDF_SOURCE_INT16;
    case ::cudf::type_id::INT32: return CUGEO_GEOMETRY_CUDF_SOURCE_INT32;
    case ::cudf::type_id::INT64: return CUGEO_GEOMETRY_CUDF_SOURCE_INT64;
    case ::cudf::type_id::UINT8: return CUGEO_GEOMETRY_CUDF_SOURCE_UINT8;
    case ::cudf::type_id::UINT16: return CUGEO_GEOMETRY_CUDF_SOURCE_UINT16;
    case ::cudf::type_id::UINT32: return CUGEO_GEOMETRY_CUDF_SOURCE_UINT32;
    case ::cudf::type_id::UINT64: return CUGEO_GEOMETRY_CUDF_SOURCE_UINT64;
    case ::cudf::type_id::FLOAT32: return CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32;
    case ::cudf::type_id::FLOAT64: return CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64;
    case ::cudf::type_id::STRING: return CUGEO_GEOMETRY_CUDF_SOURCE_TEXT;
    case ::cudf::type_id::LIST: return CUGEO_GEOMETRY_CUDF_SOURCE_LIST;
    case ::cudf::type_id::STRUCT: return CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT;
    case ::cudf::type_id::DECIMAL32:
    case ::cudf::type_id::DECIMAL64:
    case ::cudf::type_id::DECIMAL128: return CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL;
    case ::cudf::type_id::TIMESTAMP_DAYS: return CUGEO_GEOMETRY_CUDF_SOURCE_DATE32;
    case ::cudf::type_id::TIMESTAMP_SECONDS:
    case ::cudf::type_id::TIMESTAMP_MILLISECONDS:
    case ::cudf::type_id::TIMESTAMP_MICROSECONDS:
    case ::cudf::type_id::TIMESTAMP_NANOSECONDS: return CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP;
    default: return CUGEO_GEOMETRY_CUDF_SOURCE_OTHER;
  }
}

std::uint32_t logical_type(::cudf::type_id type) noexcept {
  switch (type) {
    case ::cudf::type_id::BOOL8: return CUGEO_GEOMETRY_CUDF_TYPE_BOOLEAN;
    case ::cudf::type_id::INT32: return CUGEO_GEOMETRY_CUDF_TYPE_INT32;
    case ::cudf::type_id::INT64: return CUGEO_GEOMETRY_CUDF_TYPE_INT64;
    case ::cudf::type_id::FLOAT64: return CUGEO_GEOMETRY_CUDF_TYPE_FLOAT64;
    case ::cudf::type_id::STRING: return CUGEO_GEOMETRY_CUDF_TYPE_TEXT;
    case ::cudf::type_id::DECIMAL32:
    case ::cudf::type_id::DECIMAL64:
    case ::cudf::type_id::DECIMAL128: return CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
    case ::cudf::type_id::TIMESTAMP_SECONDS:
    case ::cudf::type_id::TIMESTAMP_MILLISECONDS:
    case ::cudf::type_id::TIMESTAMP_MICROSECONDS:
    case ::cudf::type_id::TIMESTAMP_NANOSECONDS: return CUGEO_GEOMETRY_CUDF_TYPE_TIMESTAMP;
    case ::cudf::type_id::TIMESTAMP_DAYS: return CUGEO_GEOMETRY_CUDF_TYPE_DATE;
    default: return CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
  }
}

// Reads reuse the datasources and footers captured at open. Refuse a read if
// any dataset file visibly changed since then, rather than decoding pages at
// offsets described by a stale footer.
void require_unchanged(ParquetOpenedDataset const& dataset,
                       std::vector<std::string> const& paths) {
  if (dataset.stamps.size() != paths.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet dataset layout");
  for (std::size_t index = 0; index < paths.size(); ++index) {
    if (file_stamp(paths[index]) != dataset.stamps[index])
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "Parquet dataset file changed after source open");
  }
}

SourceTableMetadata inspect_source(std::string path,
                                   ParquetOpenedDataset& opened) {
  SourceTableMetadata result;
  result.path = std::move(path);
  auto const profile = query_profile_enabled();
  auto const inspect_start = std::chrono::steady_clock::now();
  result.paths = expand_paths(result.path);
  std::vector<ParquetFileStamp> stamps;
  stamps.reserve(result.paths.size());
  for (auto const& file : result.paths) stamps.push_back(file_stamp(file));
  auto datasources =
      ::cudf::io::make_datasources(::cudf::io::source_info{result.paths});
  if (datasources.size() != result.paths.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet dataset datasources");
  for (std::size_t index = 0; index < datasources.size(); ++index) {
    if (datasources[index] == nullptr ||
        datasources[index]->size() != stamps[index].size)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet dataset file size");
  }
  auto const datasources_ms = elapsed_ms(inspect_start);
  auto const footers_start = std::chrono::steady_clock::now();
  auto footers = ::cudf::io::read_parquet_footers(datasources);
  auto const footers_ms = elapsed_ms(footers_start);
  if (footers.empty() || footers.size() != result.paths.size() ||
      footers.front().schema.empty())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "missing Parquet footer schema");
  std::uint64_t footer_rows{};
  std::string geoparquet;
  std::string declaration;
  std::string arrow_declaration;
  bool dataset_has_geoparquet{};
  bool dataset_has_arrow_schema{};
  for (std::size_t source_index = 0; source_index < footers.size(); ++source_index) {
    auto const& footer = footers[source_index];
    if (footer.num_rows < 0 || footer.schema.empty() ||
        !schema_equal(footers.front().schema, footer.schema)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "inconsistent Parquet dataset schema");
    }
    auto const rows = static_cast<std::uint64_t>(footer.num_rows);
    if (rows > std::numeric_limits<std::uint64_t>::max() - footer_rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Parquet dataset row count");
    footer_rows += rows;
    std::vector<std::uint64_t> group_rows;
    group_rows.reserve(footer.row_groups.size());
    std::uint64_t grouped_rows{};
    for (auto const& group : footer.row_groups) {
      if (group.num_rows < 0 ||
          static_cast<std::uint64_t>(group.num_rows) > rows - grouped_rows)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "inconsistent Parquet row group rows");
      grouped_rows += static_cast<std::uint64_t>(group.num_rows);
      group_rows.push_back(static_cast<std::uint64_t>(group.num_rows));
    }
    if (grouped_rows != rows)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "inconsistent Parquet row group rows");
    result.row_group_rows.push_back(std::move(group_rows));
    std::vector<std::pair<std::string, std::string>> ordered;
    ordered.reserve(footer.key_value_metadata.size());
    for (auto const& value : footer.key_value_metadata)
      ordered.emplace_back(value.key, value.value);
    std::sort(ordered.begin(), ordered.end());
    auto const geo = std::find_if(ordered.begin(), ordered.end(),
                                  [](auto const& item) { return item.first == "geo"; });
    auto const arrow = std::find_if(
        ordered.begin(), ordered.end(),
        [](auto const& item) { return item.first == "ARROW:schema"; });
    auto const has_geo = geo != ordered.end();
    auto const has_arrow = arrow != ordered.end();
    if (std::count_if(ordered.begin(), ordered.end(),
                      [](auto const& item) { return item.first == "geo"; }) > 1 ||
        std::count_if(ordered.begin(), ordered.end(), [](auto const& item) {
          return item.first == "ARROW:schema";
        }) > 1)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "duplicate Parquet dataset schema metadata");
    auto const file_declaration =
        has_geo ? geoparquet_declaration(geo->second) : std::string{};
    auto const file_arrow_declaration =
        has_arrow ? arrow_schema_declaration(arrow->second) : std::string{};
    if (source_index == 0) {
      dataset_has_geoparquet = has_geo;
      dataset_has_arrow_schema = has_arrow;
      if (has_geo) geoparquet = geo->second;
      declaration = file_declaration;
      arrow_declaration = file_arrow_declaration;
    } else if (has_geo != dataset_has_geoparquet ||
               has_arrow != dataset_has_arrow_schema ||
               (has_geo && file_declaration != declaration) ||
               (has_arrow && file_arrow_declaration != arrow_declaration)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "inconsistent Parquet dataset schema metadata");
    }
    for (auto const& [key, value] : ordered) {
      result.key_values.push_back({source_index, key, value});
    }
  }
  auto const metadata_start = std::chrono::steady_clock::now();
  std::vector<::cudf::io::datasource*> borrowed;
  borrowed.reserve(datasources.size());
  for (auto const& datasource : datasources) borrowed.push_back(datasource.get());
  auto metadata =
      ::cudf::io::read_parquet_metadata(::cudf::io::source_info{borrowed});
  auto const metadata_ms = elapsed_ms(metadata_start);
  if (metadata.num_rows() < 0 ||
      static_cast<std::uint64_t>(metadata.num_rows()) != footer_rows) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "inconsistent Parquet row count");
  }
  result.source_row_count = footer_rows;
  auto const& footer_schema = footers.front().schema;
  std::vector<::cudf::io::parquet::SchemaElement const*> top_level;
  auto skip = [&](auto&& self, std::size_t index) -> std::size_t {
    if (index >= footer_schema.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "invalid Parquet schema tree");
    auto next = index + 1;
    for (std::int32_t child = 0; child < footer_schema[index].num_children;
         ++child)
      next = self(self, next);
    return next;
  };
  auto next = std::size_t{1};
  for (std::int32_t child = 0; child < footer_schema.front().num_children;
       ++child) {
    if (next >= footer_schema.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "invalid Parquet root schema");
    top_level.push_back(&footer_schema[next]);
    next = skip(skip, next);
  }
  if (top_level.size() != metadata.schema().root().children().size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet schema cardinality mismatch");
  std::unordered_set<std::string> column_names;
  ByteArrayDecodable const byte_array_decodable{footers};
  for (std::size_t index = 0; index < top_level.size(); ++index) {
    auto const& column = metadata.schema().root().children()[index];
    auto const& physical = *top_level[index];
    SourceColumnMetadata value;
    value.name = column.name();
    if (!column_names.insert(value.name).second)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "duplicate Parquet top-level column");
    value.source_type = source_type(column.cudf_type().id());
    value.logical_type = logical_type(column.cudf_type().id());
    value.nullable = physical.repetition_type !=
                     ::cudf::io::parquet::FieldRepetitionType::REQUIRED;
    auto const byte_array = physical.type == ::cudf::io::parquet::Type::BYTE_ARRAY ||
                            physical.type ==
                              ::cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY;
    auto const utf8 = physical.converted_type ==
                        ::cudf::io::parquet::ConvertedType::UTF8 ||
                      (physical.logical_type.has_value() &&
                       physical.logical_type->type ==
                         ::cudf::io::parquet::LogicalType::STRING) ||
                      physical.arrow_type == ::cudf::type_id::STRING;
    auto const decimal = decimal_parameters(physical);
    if (decimal.has_value()) {
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
      value.decimal_precision = decimal->precision;
      value.decimal_scale = decimal->scale;
    } else if (byte_array && !utf8) {
      value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_BINARY;
    }
    if (value.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL) {
      if (!decimal.has_value())
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                          "Parquet decimal column has no decimal annotation");
      value.decimal_precision = decimal->precision;
      value.decimal_scale = decimal->scale;
      value.decimal_storage_bytes =
          physical.type == ::cudf::io::parquet::Type::INT32   ? 4
          : physical.type == ::cudf::io::parquet::Type::INT64 ? 8
          : physical.type == ::cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY
              ? physical.type_length
              : 0;
      // Q4 orders the native DECIMAL64 column directly. Logical identity is
      // never relabeled to Int64, even though the scaled representation fits.
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
      // A decimal beyond the canonical Decimal range (for example Decimal256)
      // or a BYTE_ARRAY one in an encoding this reader does not decode is
      // described as an opaque source column, so an unprojected column never
      // rejects the source. Programs cannot bind it.
      if (value.decimal_precision > 38 ||
          (physical.type == ::cudf::io::parquet::Type::BYTE_ARRAY &&
           !byte_array_decodable(value.name))) {
        value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
        value.decimal_precision = 0;
        value.decimal_scale = 0;
      }
    }
    if (value.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP) {
      using Logical = ::cudf::io::parquet::LogicalType;
      using Unit = ::cudf::io::parquet::TimeUnit;
      if (physical.logical_type.has_value() &&
          physical.logical_type->type == Logical::TIMESTAMP &&
          physical.logical_type->timestamp_type.has_value()) {
        auto const& timestamp = *physical.logical_type->timestamp_type;
        value.timestamp_adjusted_to_utc = timestamp.isAdjustedToUTC
          ? CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE
          : CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_FALSE;
        if (timestamp.unit.type == Unit::MILLIS)
          value.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
        // NANOS reads as microseconds, rounded half to even
        // (parquet_timestamp_rounding.hpp).
        else if (timestamp.unit.type == Unit::MICROS ||
                 timestamp.unit.type == Unit::NANOS)
          value.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
      } else if (physical.converted_type ==
                 ::cudf::io::parquet::ConvertedType::TIMESTAMP_MILLIS) {
        value.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MILLISECOND;
        value.timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE;
      } else if (physical.converted_type ==
                 ::cudf::io::parquet::ConvertedType::TIMESTAMP_MICROS) {
        value.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND;
        value.timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_TRUE;
      }
      if (physical.type == ::cudf::io::parquet::Type::INT96)
        value.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_INT96;
      if (value.time_unit == CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE) {
        value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
        value.timestamp_adjusted_to_utc =
            CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
      }
    }
    // A column without a canonical value type (for example a UTC-adjusted
    // timestamp) is described as opaque, so it never rejects the source; only
    // a program that binds it fails.
    if (value.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE &&
        !canonical_value_type_digest(
            value.logical_type, value.decimal_precision, value.decimal_scale,
            value.time_unit, value.timestamp_adjusted_to_utc,
            value.nullable ? 1u : 0u)) {
      value.logical_type = CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE;
      value.decimal_precision = 0;
      value.decimal_scale = 0;
      value.time_unit = CUGEO_GEOMETRY_CUDF_TIME_UNIT_NOT_APPLICABLE;
      value.timestamp_adjusted_to_utc = CUGEO_GEOMETRY_CUDF_TIMESTAMP_ADJUSTED_NOT_APPLICABLE;
    }
    if (value.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY && physical.num_children == 0) {
      auto const observed = wkb_statistics(footers, value.name);
      value.statistics_family_mask = observed.bounds.family_mask;
      value.statistics_axes_mask = observed.bounds.axes_mask;
      value.statistics_coverage = observed.coverage;
    }
    value.type_digest = source_type_digest(value);
    result.columns.push_back(std::move(value));
  }
  if (dataset_has_geoparquet && geoparquet.empty())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "empty GeoParquet metadata");
  result.geoparquet = std::move(geoparquet);
  apply_geoparquet(result);
  opened.datasources = std::move(datasources);
  opened.footers = std::move(footers);
  opened.stamps = std::move(stamps);
  opened.read_ahead = std::make_unique<ParquetReadAhead>(
      std::vector<std::string>(result.paths.begin(), result.paths.end()));
  if (profile) {
    std::fprintf(stderr,
                 "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"parquet_source_open\","
                 "\"files\":%zu,\"datasources_ms\":%.3f,\"footers_ms\":%.3f,"
                 "\"metadata_ms\":%.3f,\"elapsed_ms\":%.3f}\n",
                 result.paths.size(), datasources_ms, footers_ms, metadata_ms,
                 elapsed_ms(inspect_start));
  }
  return result;
}

std::uint64_t fixed_bytes(::cudf::column_view view) {
  if (!::cudf::is_fixed_width(view.type())) return 0;
  return static_cast<std::uint64_t>(view.size()) * ::cudf::size_of(view.type());
}

void const* fixed_values(::cudf::column_view view) {
  if (!::cudf::is_fixed_width(view.type()) || view.offset() == 0) return view.head();
  return view.head<std::uint8_t>() +
         static_cast<std::size_t>(view.offset()) * ::cudf::size_of(view.type());
}

}

cugeo_geometry_cudf_status runtime_parquet_source_open(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_parquet_source_desc const* descriptor,
    cugeo_geometry_cudf_parquet_source** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (context == nullptr || output == nullptr || !process_usable(context))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet source open");
    if (descriptor == nullptr)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "null Parquet source descriptor");
    auto request = validate_parquet_source(*descriptor,
                                           std::pmr::get_default_resource());
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Parquet context");
    SourceTableMetadata metadata;
    auto opened = std::make_shared<ParquetOpenedDataset>();
    try {
      configure_kvikio_once(*native);
      metadata = inspect_source(std::string{request.path}, *opened);
    } catch (StatusError const&) {
      throw;
    } catch (std::bad_alloc const&) {
      throw;
    } catch (...) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "read Parquet metadata");
    }
    *output = allocate_object<cugeo_geometry_cudf_parquet_source>(
        context->memory_resource(), context, std::move(metadata),
        std::move(opened));
  });
}

void runtime_parquet_source_retain(cugeo_geometry_cudf_parquet_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->retain();
}
void runtime_parquet_source_release(cugeo_geometry_cudf_parquet_source* source) noexcept {
  if (source && source->creator_pid() == current_process_id()) source->release();
}

cugeo_geometry_cudf_status runtime_parquet_source_get_info(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_source_info* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet source info");
    auto const& metadata = source->metadata();
    output->row_count = metadata.source_row_count;
    output->column_count = metadata.columns.size();
    output->metadata_count = metadata.key_values.size();
    output->file_count = metadata.paths.size();
    output->path = borrowed_bytes(metadata.path);
    output->geoparquet_metadata = borrowed_bytes(metadata.geoparquet);
  });
}

cugeo_geometry_cudf_status runtime_parquet_source_get_column_info(
    cugeo_geometry_cudf_parquet_source* source, std::uint64_t ordinal,
    cugeo_geometry_cudf_parquet_column_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id() ||
        ordinal >= source->metadata().columns.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet source column");
    write_source_column_info(source->metadata().columns[ordinal], ordinal, output);
  });
}

cugeo_geometry_cudf_status runtime_parquet_source_get_file_stamp(
    cugeo_geometry_cudf_parquet_source* source, std::uint64_t file_index, cugeo_geometry_cudf_file_stamp* output,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id() ||
        file_index >= source->dataset().stamps.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet source file stamp");
    auto const& stamp = source->dataset().stamps[file_index];
    output->device = stamp.device;
    output->inode = stamp.inode;
    output->size_bytes = stamp.size;
    output->modified_ns = stamp.modified_ns;
    output->changed_ns = stamp.changed_ns;
  });
}

cugeo_geometry_cudf_status runtime_parquet_source_get_metadata(
    cugeo_geometry_cudf_parquet_source* source, std::uint64_t ordinal,
    cugeo_geometry_cudf_table_metadata_info* output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !output || source->creator_pid() != current_process_id() ||
        ordinal >= source->metadata().key_values.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet source metadata");
    auto const& value = source->metadata().key_values[ordinal];
    output->ordinal = ordinal;
    output->source_index = value.source_index;
    output->key = borrowed_bytes(value.key);
    output->value = borrowed_bytes(value.value);
  });
}

}
