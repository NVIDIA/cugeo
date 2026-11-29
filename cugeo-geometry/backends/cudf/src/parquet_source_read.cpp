// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Projected Parquet reads: projection validation, reader options, chunk byte
// estimates, projected table publication, and the read, read-rows and plan-scan
// entry points.

#include "parquet_source_internal.hpp"

#include "api_boundary.hpp"
#include "arrow_table_import.hpp"
#include "cuda_failure.hpp"
#include "cuda_exhaustion.hpp"
#include "cudf_compat.hpp"
#include "identity.hpp"
#include "logical_type_contract.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "parquet_column_view.hpp"
#include "parquet_decimal.hpp"
#include "parquet_geoarrow.hpp"
#include "parquet_bbox_prune.hpp"
#include "parquet_source_descriptor.hpp"
#include "parquet_timestamp_rounding.hpp"
#include "process_identity.hpp"
#include "sha256.hpp"
#include "table_records.hpp"
#include "wkb_statistics.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/config_utils.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_metadata.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using cugeo::geometry::cudf::detail::SourceColumnMetadata;
using cugeo::geometry::cudf::detail::SourceTableMetadata;

namespace cugeo::geometry::cudf::detail {

using namespace parquet_source_internal;

namespace {

// Dataset-order row bounds: libcudf applies skip_rows/num_rows across the
// concatenated sources and trims every row group outside the range before
// reading any page, so only overlapping row groups are fetched and decoded.
::cudf::io::parquet_reader_options ranged_options(std::vector<std::string> names,
                                                bool read_decimal64,
                                                std::uint64_t first_row,
                                                std::uint64_t row_count) {
  auto builder = ::cudf::io::parquet_reader_options::builder();
  builder.column_names(std::move(names))
      .ignore_missing_columns(false)
      .use_arrow_schema(false)
      .use_pandas_metadata(false)
      .skip_rows(static_cast<std::int64_t>(first_row))
      .num_rows(static_cast<std::int64_t>(row_count));
  if (read_decimal64) builder.decimal_width(::cudf::type_id::DECIMAL64);
  return builder.build();
}

std::uint64_t saturating_add(std::uint64_t left, std::uint64_t right) noexcept {
  return left > std::numeric_limits<std::uint64_t>::max() - right
             ? std::numeric_limits<std::uint64_t>::max()
             : left + right;
}

std::uint64_t saturating_multiply(std::uint64_t left,
                                  std::uint64_t right) noexcept {
  return left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left
             ? std::numeric_limits<std::uint64_t>::max()
             : left * right;
}

}

namespace parquet_source_internal {

// Bytes one decoded row of a fixed-width projected column occupies in
// libcudf, or zero for variable-width UTF-8/binary columns.
std::uint64_t fixed_row_bytes(SourceColumnMetadata const& column) noexcept {
  switch (column.source_type) {
    case CUGEO_GEOMETRY_CUDF_SOURCE_BOOL8:
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT8:
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT8: return 1;
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT16:
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT16: return 2;
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT32:
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT32:
    case CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT32:
    case CUGEO_GEOMETRY_CUDF_SOURCE_DATE32: return 4;
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT64:
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT64:
    case CUGEO_GEOMETRY_CUDF_SOURCE_FLOAT64:
    case CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP:
    // INT96 decodes to TIMESTAMP_NANOSECONDS.
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT96: return 8;
    case CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL: return decimal_value_bytes(column.decimal_precision);
    default: return 0;
  }
}

// Estimated decoded device bytes of one projected column chunk. Fixed-width
// columns are exact; UTF-8/binary columns use the writer's unencoded
// byte-array size when present, otherwise the uncompressed page bytes, which
// bound PLAIN encodings. Offsets and validity are added explicitly. A
// BYTE_ARRAY decimal counts both its STRING read and its decoded column.
std::uint64_t estimated_chunk_bytes(SourceColumnMetadata const& column,
                                    ::cudf::io::parquet::ColumnChunkMetaData const* meta,
                                    std::uint64_t rows) noexcept {
  auto const validity = column.nullable ? (rows + 7) / 8 : 0;
  auto const width = fixed_row_bytes(column);
  auto const fixed = saturating_add(validity, saturating_multiply(rows, width));
  auto const byte_array_decimal =
      column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL && column.decimal_storage_bytes == 0;
  if (width != 0 && !byte_array_decimal) return fixed;
  auto bytes = saturating_add(width != 0 ? fixed : 0, validity);
  bytes = saturating_add(bytes, saturating_multiply(rows + 1, sizeof(std::int64_t)));
  if (meta == nullptr) return bytes;
  std::uint64_t payload = meta->total_uncompressed_size > 0
                              ? static_cast<std::uint64_t>(meta->total_uncompressed_size)
                              : 0;
  if (meta->size_statistics.has_value() &&
      meta->size_statistics->unencoded_byte_array_data_bytes.has_value() &&
      *meta->size_statistics->unencoded_byte_array_data_bytes > 0) {
    payload = std::max(payload, static_cast<std::uint64_t>(
        *meta->size_statistics->unencoded_byte_array_data_bytes));
  }
  return saturating_add(bytes, payload);
}

std::uint64_t estimated_decode_bytes(SourceColumnMetadata const& column,
                                     ::cudf::io::parquet::ColumnChunkMetaData const* meta,
                                     std::uint64_t rows) noexcept {
  auto bytes = estimated_chunk_bytes(column, meta, rows);
  if (meta == nullptr) return bytes;
  auto const pages = [](std::int64_t size) {
    return size > 0 ? static_cast<std::uint64_t>(size) : std::uint64_t{0};
  };
  bytes = saturating_add(bytes, pages(meta->total_compressed_size));
  if (meta->codec != ::cudf::io::parquet::Compression::UNCOMPRESSED)
    bytes = saturating_add(bytes, pages(meta->total_uncompressed_size));
  return bytes;
}

::cudf::io::parquet::ColumnChunkMetaData const* column_chunk(
    ::cudf::io::parquet::RowGroup const& group, std::string_view name) noexcept {
  for (auto const& chunk : group.columns) {
    if (!chunk.meta_data.path_in_schema.empty() &&
        chunk.meta_data.path_in_schema.front() == name)
      return &chunk.meta_data;
  }
  return nullptr;
}

std::uint64_t estimated_native_bytes(SourceColumnMetadata const& column,
                                     ::cudf::io::parquet::RowGroup const& group,
                                     std::uint64_t rows, bool decode) noexcept {
  std::uint64_t payload{}, pages{};
  for (auto const& chunk : group.columns) {
    auto const& meta = chunk.meta_data;
    if (meta.path_in_schema.empty() || meta.path_in_schema.front() != column.name) continue;
    auto const positive = [](std::int64_t value) {
      return value > 0 ? static_cast<std::uint64_t>(value) : std::uint64_t{0};
    };
    payload = saturating_add(payload, std::max(positive(meta.total_uncompressed_size),
                                               saturating_multiply(positive(meta.num_values), sizeof(double))));
    pages = saturating_add(pages, positive(meta.total_compressed_size));
    if (meta.codec != ::cudf::io::parquet::Compression::UNCOMPRESSED)
      pages = saturating_add(pages, positive(meta.total_uncompressed_size));
  }
  // Nested coordinates/offsets, overlapping import/export copies, and the
  // four-ordinate SDK geometry are estimated together. Per-row headers and
  // masks are separate; this is a sizing estimate, not a peak-memory bound.
  auto bytes = saturating_add(saturating_multiply(payload, 8),
                              saturating_multiply(rows + 1, 256));
  return decode ? saturating_add(bytes, pages) : bytes;
}

std::uint64_t estimated_chunk_bytes(SourceColumnMetadata const& column,
                                     ::cudf::io::parquet::RowGroup const& group,
                                     std::uint64_t rows) noexcept {
  return parquet_geoarrow_family(column) ? estimated_native_bytes(column, group, rows, false)
      : estimated_chunk_bytes(column, column_chunk(group, column.name), rows);
}

std::uint64_t estimated_decode_bytes(SourceColumnMetadata const& column,
                                      ::cudf::io::parquet::RowGroup const& group,
                                      std::uint64_t rows) noexcept {
  return parquet_geoarrow_family(column) ? estimated_native_bytes(column, group, rows, true)
      : estimated_decode_bytes(column, column_chunk(group, column.name), rows);
}

ProjectedReadRequest validate_projected_read(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const& descriptor) {
  ProjectedReadRequest result{std::pmr::get_default_resource()};
  result.projection = validate_parquet_projection(
      descriptor, source->metadata().path, std::pmr::get_default_resource());
  for (auto const& column : source->metadata().columns)
    result.available.emplace(column.name, &column);
  auto narrow = false;
  auto wide = false;
  for (auto const& name : result.projection.columns) {
    auto const found = result.available.find(name);
    if (found == result.available.end())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                        "missing Parquet projected column");
    auto const& column = *found->second;
    auto const native_geometry = parquet_geoarrow_family(column).has_value();
    if (column.geometry && column.geometry_encoding != "WKB" && !native_geometry)
      throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                        "unsupported GeoParquet encoding for column " + std::string{name});
    if (!native_geometry && (column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_LIST ||
        column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT ||
        column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_OTHER))
      throw StatusError(
          CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
          std::string{"projected Parquet column "} + std::string{name} +
              (column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_LIST
                   ? " is a LIST"
                   : column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_STRUCT
                         ? " is a STRUCT"
                         : " has an unrecognized type") +
              ", which has no native column representation");
    if (column.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL) {
      // inspect_source describes a decimal beyond precision 38 or a
      // BYTE_ARRAY decimal in an encoding it does not decode as OPAQUE.
      if (column.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_OPAQUE)
        throw StatusError(CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE,
                          "projected Parquet column " + std::string{name} +
                              " is a DECIMAL beyond precision 38 or a "
                              "BYTE_ARRAY DECIMAL in an encoding other than "
                              "PLAIN, which has no native column "
                              "representation");
      if (column.logical_type != CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ||
          column.decimal_precision <= 0 || column.decimal_precision > 38 ||
          column.decimal_scale < 0 ||
          column.decimal_scale > column.decimal_precision)
        throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                          "projected Parquet column " + std::string{name} +
                              " has inconsistent decimal metadata");
      auto const width = decimal_type_id(column.decimal_precision);
      narrow = narrow || width == ::cudf::type_id::DECIMAL64;
      // libcudf narrows a decoded decimal to DECIMAL64 with a wrapping cast,
      // so storage wider than 8 bytes decodes at its own width for
      // size_declared_decimals to check before it narrows.
      wide = wide || width == ::cudf::type_id::DECIMAL128 ||
             column.decimal_storage_bytes > 8;
    }
  }
  result.read_decimal64 = narrow && !wide;
  return result;
}

// Reads resolve column types from the Parquet schema alone, exactly as
// inspect_source's read_parquet_metadata does (libcudf never applies the
// ARROW:schema there). So a read cannot materialize an Arrow-only type (for
// example a duration stored as INT64) that schema discovery did not classify,
// and pandas metadata cannot add index columns to the projection. This is a
// consistency choice: on SF1 it has no measurable cost or benefit.
::cudf::io::parquet_reader_options projected_options(
    std::vector<std::string> names, bool read_decimal64,
    std::optional<std::vector<std::vector<::cudf::size_type>>> row_groups) {
  // The datasources are supplied directly to read_parquet below.
  auto builder = ::cudf::io::parquet_reader_options::builder();
  builder.column_names(std::move(names))
      .ignore_missing_columns(false)
      .use_arrow_schema(false)
      .use_pandas_metadata(false);
  if (read_decimal64) builder.decimal_width(::cudf::type_id::DECIMAL64);
  if (row_groups.has_value()) builder.row_groups(std::move(*row_groups));
  return builder.build();
}

std::vector<std::size_t> all_files(cugeo_geometry_cudf_parquet_source const& source) {
  std::vector<std::size_t> files(source.dataset().datasources.size());
  std::iota(files.begin(), files.end(), std::size_t{0});
  return files;
}

namespace {

// Works around libcudf's BYTE_ARRAY decimal decode (gpuOutputByteArrayAsInt
// in cpp/src/io/parquet/page_data.cuh shifts by (sizeof(T) - len) * 8, which
// is negative for a value longer than the target width), which decodes any
// such value, including an in-range one with sign-extension bytes, as 0: each
// BYTE_ARRAY decimal is read as a STRING of its bytes, which
// size_declared_decimals decodes and checks. Remove it when libcudf decodes
// BYTE_ARRAY decimals of any length and reports a value beyond the target
// width.
void read_byte_array_decimals_as_bytes(::cudf::io::parquet::FileMetaData& footer) {
  using ::cudf::io::parquet::ConvertedType;
  using ::cudf::io::parquet::LogicalType;
  for (auto& element : footer.schema) {
    auto const decimal =
        element.converted_type == ConvertedType::DECIMAL ||
        (element.logical_type.has_value() && element.logical_type->type == LogicalType::DECIMAL);
    if (element.type != ::cudf::io::parquet::Type::BYTE_ARRAY || !decimal) continue;
    element.converted_type.reset();
    element.logical_type.reset();
  }
}

// A filtered read's caller chooses the BYTE_ARRAY row groups it decodes
// (text_chunk_may_equal); libcudf's own pruning would also trust bounds that
// need not use unsigned byte order.
void strip_byte_array_statistics(::cudf::io::parquet::FileMetaData& footer) {
  for (auto& group : footer.row_groups) {
    for (auto& chunk : group.columns) {
      if (chunk.meta_data.type != ::cudf::io::parquet::Type::BYTE_ARRAY) continue;
      auto& statistics = chunk.meta_data.statistics;
      statistics.min.reset();
      statistics.max.reset();
      statistics.min_value.reset();
      statistics.max_value.reset();
    }
  }
}

}

// Read through the source's open datasources with the footers parsed at open,
// so libcudf neither reopens the files nor parses their footers again. Only
// `files` are handed to libcudf: its per-read host work (footer copies,
// aggregate metadata, row-group selection) scales with the files it is given,
// not with the dataset. The mutation check still covers every dataset file.
// An empty projection reads nothing: its table has no column, and the
// published table takes its row count from the footers.
::cudf::io::table_with_metadata read_projected(
    cugeo_geometry_cudf_parquet_source const& source,
    ::cudf::io::parquet_reader_options const& options,
    std::span<std::size_t const> files, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  auto const& dataset = source.dataset();
  require_unchanged(dataset, source.metadata().paths);
  if (options.get_column_names().has_value() &&
      options.get_column_names()->empty()) {
    return {std::make_unique<::cudf::table>(), {}};
  }
  // Strictly increasing dataset-order indices, so libcudf's concatenated row
  // order is the dataset's.
  if (files.empty() ||
      std::adjacent_find(files.begin(), files.end(), std::greater_equal<>{}) !=
          files.end() ||
      files.back() >= dataset.datasources.size() ||
      dataset.footers.size() != dataset.datasources.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet read file selection");
  try {
    std::vector<std::unique_ptr<::cudf::io::datasource>> datasources;
    std::vector<::cudf::io::parquet::FileMetaData> footers;
    datasources.reserve(files.size());
    footers.reserve(files.size());
    for (auto const file : files) {
      datasources.push_back(
          ::cudf::io::datasource::create(dataset.datasources[file].get()));
      // read_parquet consumes its metadata, so each read takes a copy of the
      // parsed footers; copying is far cheaper than re-reading and re-parsing.
      footers.push_back(dataset.footers[file]);
      read_byte_array_decimals_as_bytes(footers.back());
      if (options.get_filter().has_value())
        strip_byte_array_statistics(footers.back());
    }
    return ::cudf::io::read_parquet(std::move(datasources), std::move(footers),
                                  options, stream, resource);
  } catch (std::bad_alloc const&) {
    throw;
  } catch (std::exception const& error) {
    if (cuda_out_of_memory(error)) throw;
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                      std::string{"read projected Parquet columns: "} +
                          error.what());
  } catch (...) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "read projected Parquet columns");
  }
}

bool read_ahead_enabled(cugeo_geometry_cudf_parquet_source const& source) noexcept {
  return source.dataset().read_ahead && ParquetReadAhead::advises();
}

void read_ahead(cugeo_geometry_cudf_parquet_source const& source, std::span<std::string const> columns,
                std::span<std::size_t const> files,
                std::span<std::vector<::cudf::size_type> const> row_groups) {
  if (columns.empty() || !read_ahead_enabled(source)) return;
  auto const& dataset = source.dataset();
  dataset.read_ahead->request(
      column_chunk_extents(dataset.footers, files, row_groups, columns));
}

void request_read_ahead(cugeo_geometry_cudf_parquet_source const& source, std::vector<FileExtent> extents) {
  if (auto const& read_ahead = source.dataset().read_ahead)
    read_ahead->request(std::move(extents));
}

void read_ahead_files(cugeo_geometry_cudf_parquet_source const& source, std::span<std::string const> columns,
                      std::span<std::size_t const> files) {
  if (columns.empty() || !read_ahead_enabled(source)) return;
  auto const& group_rows = source.metadata().row_group_rows;
  std::vector<std::vector<::cudf::size_type>> row_groups;
  row_groups.reserve(files.size());
  for (auto const file : files) {
    auto& groups = row_groups.emplace_back();
    if (file >= group_rows.size()) continue;
    for (std::size_t group = 0; group < group_rows[file].size(); ++group)
      groups.push_back(static_cast<::cudf::size_type>(group));
  }
  read_ahead(source, columns, files, row_groups);
}

// Publishes one materialized projected table. `selected.source_row_count` is
// the table's row count; the columns follow the validated projection order.
// Every materialized table (a complete read or one row range) must fit the
// libcudf size_type row bound and the context's per-table row envelope.
void require_table_rows(NativeContextState const& native, std::uint64_t rows,
                        char const* message) {
  auto constexpr size_type_rows =
      static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max());
  if (rows > size_type_rows || rows > native.maximum_rows())
    throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, message);
}

// A TIMESTAMP(NANOS) column is published at microseconds (its declared
// unit), rounded half to even.
void round_declared_microseconds(
    std::vector<std::unique_ptr<::cudf::column>>& columns,
    ProjectedReadRequest const& read_request, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  auto const& request = read_request.projection;
  for (std::size_t index = 0; index < columns.size(); ++index) {
    if (columns[index]->type().id() != ::cudf::type_id::TIMESTAMP_NANOSECONDS ||
        index >= request.columns.size())
      continue;
    auto const found = read_request.available.find(request.columns[index]);
    if (found == read_request.available.end() ||
        found->second->time_unit != CUGEO_GEOMETRY_CUDF_TIME_UNIT_MICROSECOND)
      continue;
    columns[index] =
        round_nanoseconds_to_microseconds(columns[index]->view(), stream, resource);
  }
}

void size_declared_decimals(
    std::vector<std::unique_ptr<::cudf::column>>& columns,
    ProjectedReadRequest const& read_request, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource) {
  auto const& request = read_request.projection;
  auto const count = std::min(columns.size(), request.columns.size());
  auto const declared = [&](std::size_t index) -> SourceColumnMetadata const* {
    auto const found = read_request.available.find(request.columns[index]);
    auto const type = columns[index]->type();
    return found == read_request.available.end() ||
                   found->second->source_type != CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL ||
                   found->second->logical_type != CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL ||
                   (type.id() != ::cudf::type_id::STRING && !::cudf::is_fixed_point(type))
               ? nullptr
               : found->second;
  };
  // One failure word per decimal column with a row; a check of no row
  // writes none.
  std::vector<SourceColumnMetadata const*> checked;
  checked.reserve(count);
  for (std::size_t index = 0; index < count; ++index)
    if (declared(index) != nullptr && columns[index]->size() != 0)
      checked.push_back(declared(index));
  rmm::device_uvector<std::int64_t> failures{checked.size(), stream, resource};
  std::size_t slot{};
  for (std::size_t index = 0; index < count; ++index) {
    auto const* const source = declared(index);
    if (source == nullptr) continue;
    auto& column = columns[index];
    auto* const failure = column->size() == 0 ? nullptr : failures.data() + slot++;
    auto const precision = source->decimal_precision;
    auto const type_id = decimal_type_id(precision);
    if (column->type().id() == ::cudf::type_id::STRING) {
      column = decode_byte_array_decimals(
          column->view(),
          ::cudf::data_type{type_id, numeric::scale_type{-source->decimal_scale}},
          precision, failure, stream, resource);
      continue;
    }
    find_decimal_overflow(column->view(), precision, failure, stream, resource);
    auto const type = ::cudf::data_type{type_id, column->type().scale()};
    if (column->type() == type) continue;
    // A conforming file stores more than 18 digits only in a
    // FIXED_LEN_BYTE_ARRAY wider than 8 bytes, which decodes as DECIMAL128;
    // a wider type declared on a narrower one is cast.
    if (type.id() == ::cudf::type_id::DECIMAL128) {
      column = ::cudf::cast(column->view(), type, stream, resource);
      continue;
    }
    auto const rows = column->size();
    auto const nulls = column->null_count();
    rmm::device_buffer values{static_cast<std::size_t>(rows) * 8, stream, resource};
    // find_decimal_overflow covers every value this narrowing cannot hold.
    rmm::device_buffer unchecked{sizeof(std::int64_t), stream, resource};
    arrow_import::resize_integers(
        column->view().head(), static_cast<int>(::cudf::size_of(column->type())),
        rows, column->view().null_mask(), values.data(), 8,
        static_cast<std::int64_t*>(unchecked.data()), stream, resource);
    auto mask = std::move(*column->release().null_mask);
    column = std::make_unique<::cudf::column>(type, rows, std::move(values),
                                            std::move(mask), nulls);
  }
  if (checked.empty()) return;
  std::vector<std::int64_t> found(checked.size());
  require_cuda(cudaMemcpyAsync(found.data(), failures.data(),
                               found.size() * sizeof(std::int64_t),
                               cudaMemcpyDeviceToHost, stream.get()),
               "read Parquet decimal precision checks");
  require_cuda(cudaStreamSynchronize(stream.get()),
               "complete Parquet decimal precision checks");
  for (std::size_t at = 0; at < checked.size(); ++at) {
    if (found[at] == kNoDecimalOverflow) continue;
    auto const& column = *checked[at];
    auto const precision = std::to_string(column.decimal_precision);
    auto const scale = std::to_string(column.decimal_scale);
    throw StatusError(
        CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE,
        "numeric field overflow: Parquet column " + column.name +
            " holds a value beyond DECIMAL(" + precision + "," + scale +
            "); a field with precision " + precision + ", scale " + scale +
            " must round to an absolute value less than 10^" +
            std::to_string(column.decimal_precision - column.decimal_scale));
  }
}

void finish_projected_table(::cudf::io::table_with_metadata& read,
                            ProjectedReadRequest const& read_request,
                            NativeContextState& native, ::cuda::stream_ref stream,
                            std::pmr::memory_resource* host_resource) {
  if (!read.tbl || read.tbl->num_columns() == 0) return;
  auto columns = read.tbl->release();
  if (columns.size() != read.metadata.schema_info.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet projected column metadata");
  std::vector<std::size_t> ordinals;
  std::vector<GeoArrowInput> geometries;
  for (std::size_t index = 0; index < columns.size(); ++index) {
    auto const& metadata = *read_request.available.at(read_request.projection.columns[index]);
    if (!parquet_geoarrow_family(metadata)) continue;
    ordinals.push_back(index);
    geometries.push_back(describe_parquet_geoarrow(
        metadata, columns[index]->view(), read.metadata.schema_info[index]));
  }
  if (!geometries.empty()) native.refuse_on_input_stream("GeoArrow normalization");
  auto normalized = normalize_geoarrow_columns(native, geometries, stream, host_resource);
  for (std::size_t at = 0; at < ordinals.size(); ++at)
    columns[ordinals[at]] = std::move(normalized[at]);
  auto const resource = native.input_resource();
  round_declared_microseconds(columns, read_request, stream, resource);
  size_declared_decimals(columns, read_request, stream, resource);
  read.tbl = std::make_unique<::cudf::table>(std::move(columns));
}

Unpublished<cugeo_geometry_cudf_table> projected_table(cugeo_geometry_cudf_context* context, NativeContextState& native,
                                         ProjectedReadRequest const& read_request,
                                         ::cudf::io::table_with_metadata read,
                                         SourceTableMetadata selected, ::cuda::stream_ref stream) {
  auto const& request = read_request.projection;
  auto const& available = read_request.available;
  if (read.tbl && read.tbl->num_rows() == 0)
    read.tbl = attach_empty_text_offsets(std::move(read.tbl), stream,
                                         native.input_resource());
  if (!read.tbl || read.tbl->num_rows() < 0 || read.tbl->num_columns() < 0 ||
      (read.tbl->num_columns() != 0 &&
       static_cast<std::uint64_t>(read.tbl->num_rows()) !=
         selected.source_row_count) ||
      static_cast<std::size_t>(read.tbl->num_columns()) != read.metadata.schema_info.size())
    throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet projected schema mismatch");
  native.note_input_read(read.tbl->alloc_size());
  TablePreflight preflight{std::pmr::get_default_resource()};
  preflight.row_count = selected.source_row_count;
  preflight.input_id = append_text(preflight, request.input_id);
  preflight.row_domain_name = append_text(preflight, request.row_domain_name);
  preflight.table_version = next_identity();
  preflight.table_owner = next_identity();
  preflight.row_domain_version = next_identity();
  preflight.row_domain_owner = next_identity();
  std::vector<NativeOrdinaryField> fields;
  fields.reserve(read.metadata.schema_info.size());
  SourceTableStorage storage;
  auto columns = read.tbl->release();
  for (std::size_t index = 0; index < read.metadata.schema_info.size(); ++index) {
    auto const& name = read.metadata.schema_info[index].name;
    if (index >= request.columns.size() ||
        std::string_view{name} != std::string_view{request.columns[index]})
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "Parquet projected column order mismatch");
    auto found = available.find(name);
    if (found == available.end())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "unexpected Parquet output column");
    auto column_meta = *found->second;
    auto const view = columns[index]->view();
    auto const binary = column_meta.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY ||
                        parquet_geoarrow_family(column_meta).has_value();
    if (parquet_geoarrow_family(column_meta)) {
      column_meta.source_type = CUGEO_GEOMETRY_CUDF_SOURCE_BINARY;
      if (column_meta.geometry_axes == 0 && !read.metadata.schema_info[index].children.empty())
        column_meta.geometry_axes = parquet_geoarrow_axes(read.metadata.schema_info[index]);
    }
    auto const exact_decimal =
        column_meta.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_DECIMAL &&
        column_meta.logical_type == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL;
    if (exact_decimal &&
        (view.type().id() != decimal_type_id(column_meta.decimal_precision) ||
         view.type().scale() != -column_meta.decimal_scale)) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                        "Parquet decimal materialization contract");
    }
    // A timestamp's discovered metadata (its Parquet unit, UTC adjustment or
    // INT96 storage) is finer than the decoded column type.
    auto const timestamp = column_meta.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_TIMESTAMP ||
                           column_meta.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_INT96;
    if (!binary && !exact_decimal && !timestamp) {
      column_meta.source_type = source_type(view.type().id());
      column_meta.logical_type = logical_type(view.type().id());
      column_meta.type_digest = source_type_digest(column_meta);
    }
    selected.columns.push_back(column_meta);
    auto const field_id = static_cast<std::uint32_t>(index + 1);
    auto const mask_bytes = view.nullable()
                              ? static_cast<std::uint64_t>(
                                  ::cudf::bitmask_allocation_size_bytes(
                                    view.offset() + view.size()))
                              : 0;
    NativeOrdinaryField field{field_id, column_meta.logical_type,
                              column_meta.nullable,
                              static_cast<std::uint64_t>(view.null_count()), view};
    auto const bytes = parquet_byte_span(view, binary, stream);
    if (bytes.offsets != nullptr) {
      field.text_offsets_allocation =
          evidence(bytes.offsets, bytes.offsets_bytes);
      field.text_chars_allocation = evidence(bytes.chars, bytes.chars_bytes);
    } else {
      auto const value_bytes = fixed_bytes(view);
      field.values_allocation = evidence(view.head(), value_bytes);
    }
    field.validity_allocation = evidence(view.null_mask(), mask_bytes);
    if (view.size() != 0 && parquet_geoarrow_family(column_meta)) {
      auto kept = retain_source_geometry(native, index, view, bytes.chars_bytes,
                                           column_meta.geometry_srid,
                                           column_meta.geometry_family_mask, column_meta.geometry_axes, stream, 0,
                                           column_meta.geometry_record_labels);
      storage.geometries.push_back(std::move(kept));
      field.decoded = true;
      field.view = ::cudf::column_view{::cudf::data_type{::cudf::type_id::EMPTY}, view.size(),
                                     nullptr, nullptr, view.size()};
      field.values_allocation = {};
      field.validity_allocation = {};
      field.text_offsets_allocation = {};
      field.text_chars_allocation = {};
      columns[index] = std::make_unique<::cudf::column>(
          ::cudf::data_type{::cudf::type_id::EMPTY}, view.size(), rmm::device_buffer{},
          rmm::device_buffer{}, view.size());
    }
    fields.push_back(field);

    ColumnPreflight record{};
    record.field_id = field_id;
    record.logical_type = column_meta.logical_type;
    if (column_meta.source_type == CUGEO_GEOMETRY_CUDF_SOURCE_BINARY && column_meta.geometry)
      record.wkb_declared_family_mask = column_meta.geometry_family_mask;
    record.decimal_precision = column_meta.decimal_precision;
    record.decimal_scale = column_meta.decimal_scale;
    record.time_unit = column_meta.time_unit;
    record.timestamp_adjusted_to_utc =
        column_meta.timestamp_adjusted_to_utc;
    record.type_digest = column_meta.type_digest;
    record.nullable = column_meta.nullable;
    record.residency = CUGEO_GEOMETRY_CUDF_RESIDENCY_CUDA;
    record.layout = ordinary_layout(column_meta.logical_type);
    record.field_name = append_text(preflight, name);
    record.row_count = selected.source_row_count;
    record.column_version = next_identity();
    record.column_owner = preflight.table_owner;
    preflight.field_index.emplace(field_id,
                                  TableFieldIndexEntry{false, index});
    preflight.columns.push_back(record);
  }
  if (!storage.geometries.empty())
    require_cuda(cudaStreamSynchronize(stream.get()), "complete native Parquet source import");
  auto native_table = adopt_parquet_table(
      native, std::make_unique<::cudf::table>(std::move(columns)), std::move(selected),
      std::move(fields), std::move(storage.geometries));
  return Unpublished<cugeo_geometry_cudf_table>{
      copy_native_table(context, preflight, std::move(native_table))};
}

}

cugeo_geometry_cudf_status runtime_parquet_source_read(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_table** output, cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !descriptor || !output ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet source read");
    source->retain();
    struct Release final {
      cugeo_geometry_cudf_parquet_source* value;
      ~Release() { value->release(); }
    } release{source};
    auto const request = validate_projected_read(source, *descriptor);
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Parquet context");
    // A complete read is one libcudf table: refuse it from the footers,
    // before any I/O, when the dataset exceeds the per-table row envelope.
    // Larger datasets are read in row ranges.
    require_table_rows(*native, source->metadata().source_row_count,
                       "complete Parquet read exceeds the per-table row limit; "
                       "read it in row ranges");
    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{
        reinterpret_cast<cudaStream_t>(native->execution_stream())};
    auto read = read_complete(*source, request, all_files(*source), *native, stream);
    SourceTableMetadata selected;
    selected.path = source->metadata().path;
    selected.geoparquet = source->metadata().geoparquet;
    selected.source_row_count = source->metadata().source_row_count;
    selected.key_values = source->metadata().key_values;
    auto table = projected_table(context, *native, request, std::move(read),
                                 std::move(selected), stream);
    scope.finish();
    table.publish(output);
  });
}

cugeo_geometry_cudf_status runtime_parquet_source_read_rows(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_parquet_row_range const* range, cugeo_geometry_cudf_table** output,
    cugeo_geometry_cudf_parquet_range_read_info* info,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !descriptor || !range || !output || !info ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet range read");
    if (range->struct_size != sizeof(*range))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet row range ABI");
    if (!reserved_zero(range->reserved, std::size(range->reserved)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Parquet row range reserved");
    source->retain();
    struct Release final {
      cugeo_geometry_cudf_parquet_source* value;
      ~Release() { value->release(); }
    } release{source};
    auto const request = validate_projected_read(source, *descriptor);
    auto const& metadata = source->metadata();
    auto const dataset_rows = metadata.source_row_count;
    // libcudf materializes at most size_type rows per table (and the context
    // may admit fewer); the dataset and the range start are 64-bit.
    if (range->row_count >
        static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()))
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "Parquet row range exceeds the libcudf row limit");
    if (range->first_row > dataset_rows ||
        range->row_count > dataset_rows - range->first_row ||
        range->first_row >
            static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
      throw StatusError(CUGEO_GEOMETRY_CUDF_LENGTH_MISMATCH,
                        "Parquet row range outside the dataset");
    if (metadata.row_group_rows.size() != metadata.paths.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group layout");
    std::uint64_t row_groups_total{};
    std::uint64_t row_groups_read{};
    // Only the files overlapping the range are handed to libcudf, and its
    // skip_rows is relative to the first of them; the published range and row
    // identities stay global. A file overlaps the range only when it holds a
    // row inside it, so an empty file never does, even strictly inside the
    // range. A zero-row range still needs one file for the projected schema.
    std::vector<std::size_t> files;
    std::uint64_t window_first_row{};
    // Read ahead this range and the rows after it, as many again: a scan
    // reads consecutive ranges, so those are the likely next read.
    std::vector<std::size_t> ahead_files;
    std::vector<std::vector<::cudf::size_type>> ahead_groups;
    auto const advise = range->row_count != 0 && read_ahead_enabled(*source);
    {
      auto const end = range->first_row + range->row_count;
      auto const ahead_end = range->row_count > dataset_rows - end ? dataset_rows
                                                                   : end + range->row_count;
      std::uint64_t group_begin{};
      for (std::size_t file = 0; file < metadata.row_group_rows.size(); ++file) {
        auto const file_begin = group_begin;
        for (std::size_t group = 0; group < metadata.row_group_rows[file].size(); ++group) {
          auto const rows = metadata.row_group_rows[file][group];
          ++row_groups_total;
          auto const group_end = group_begin + rows;
          if (range->row_count != 0 && rows != 0 && group_begin < end &&
              range->first_row < group_end)
            ++row_groups_read;
          if (advise && rows != 0 && group_begin < ahead_end &&
              range->first_row < group_end) {
            if (ahead_files.empty() || ahead_files.back() != file) {
              ahead_files.push_back(file);
              ahead_groups.emplace_back();
            }
            ahead_groups.back().push_back(static_cast<::cudf::size_type>(group));
          }
          group_begin = group_end;
        }
        if (file_begin < group_begin && file_begin < end &&
            range->first_row < group_begin) {
          if (files.empty()) window_first_row = file_begin;
          files.push_back(file);
        }
      }
      if (group_begin != dataset_rows)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group coverage");
      if (files.empty()) {
        if (range->row_count != 0 || metadata.paths.empty())
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet row range files");
        files.push_back(0);
      }
    }
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Parquet context");
    require_table_rows(*native, range->row_count,
                       "Parquet row range exceeds the per-table row limit");
    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{
        reinterpret_cast<cudaStream_t>(native->execution_stream())};
    std::vector<std::string> names;
    for (auto const& name : request.projection.columns) names.emplace_back(name);
    if (advise) read_ahead(*source, names, ahead_files, ahead_groups);
    auto read = read_projected(
        *source,
        ranged_options(std::move(names), request.read_decimal64,
                       range->row_count == 0 ? 0 : range->first_row - window_first_row,
                       range->row_count),
        files, stream, native->input_resource());
    finish_projected_table(read, request, *native, stream, context->memory_resource());
    if (!read.tbl || (read.tbl->num_columns() != 0 &&
                      static_cast<std::uint64_t>(read.tbl->num_rows()) !=
                        range->row_count))
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row range projected read");
    SourceTableMetadata selected;
    selected.path = metadata.path;
    selected.geoparquet = metadata.geoparquet;
    selected.source_row_count = range->row_count;
    selected.key_values = metadata.key_values;
    selected.row_range = true;
    selected.dataset_row_count = dataset_rows;
    selected.first_source_row = range->first_row;
    info->source_row_count = dataset_rows;
    info->first_row = range->first_row;
    info->row_count = range->row_count;
    info->row_groups_total = row_groups_total;
    info->row_groups_read = row_groups_read;
    info->files_read = read.tbl->num_columns() == 0 ? 0 : files.size();
    auto table = projected_table(context, *native, request, std::move(read),
                                 std::move(selected), stream);
    scope.finish();
    table.publish(output);
  });
}

cugeo_geometry_cudf_status runtime_parquet_source_plan_scan(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_parquet_scan_request const* scan, cugeo_geometry_cudf_parquet_row_range* ranges,
    std::uint64_t capacity, cugeo_geometry_cudf_parquet_scan_plan_info* info,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !descriptor || !scan || !info ||
        (ranges == nullptr && capacity != 0) ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet scan plan");
    if (scan->struct_size != sizeof(*scan))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet scan request ABI");
    if (!reserved_zero(scan->reserved, std::size(scan->reserved)))
      throw StatusError(CUGEO_GEOMETRY_CUDF_RESERVED_NONZERO, "Parquet scan request reserved");
    auto const request = validate_projected_read(source, *descriptor);
    auto const& metadata = source->metadata();
    auto const& footers = source->dataset().footers;
    if (metadata.row_group_rows.size() != metadata.paths.size() ||
        footers.size() != metadata.paths.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group layout");

    auto* native =
        static_cast<NativeContextState*>(source->context()->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Parquet context");
    // Every chunk is one materialized table: never above the libcudf
    // size_type bound or the context's per-table row envelope.
    auto const table_rows = std::min<std::uint64_t>(
        static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()),
        native->maximum_rows());
    auto const maximum_rows =
        scan->maximum_chunk_rows == 0
            ? table_rows
            : std::min<std::uint64_t>(scan->maximum_chunk_rows, table_rows);
    auto const maximum_bytes = scan->maximum_chunk_bytes == 0
                                   ? std::numeric_limits<std::uint64_t>::max()
                                   : scan->maximum_chunk_bytes;

    std::vector<SourceColumnMetadata const*> projected;
    projected.reserve(request.projection.columns.size());
    for (auto const& name : request.projection.columns)
      projected.push_back(request.available.at(name));

    std::vector<cugeo_geometry_cudf_parquet_row_range> planned;
    std::uint64_t estimated_total{};
    std::uint64_t largest_rows{};
    std::uint64_t largest_bytes{};
    std::uint64_t groups_total{};
    std::uint64_t chunk_first{};
    std::uint64_t chunk_rows{};
    std::uint64_t chunk_bytes{};
    auto emit = [&](std::uint64_t first, std::uint64_t rows,
                    std::uint64_t bytes) {
      if (rows == 0) return;
      auto range = CUGEO_GEOMETRY_CUDF_STRUCT_INIT(cugeo_geometry_cudf_parquet_row_range);
      range.first_row = first;
      range.row_count = rows;
      planned.push_back(range);
      largest_rows = std::max(largest_rows, rows);
      largest_bytes = std::max(largest_bytes, bytes);
    };
    auto flush = [&] {
      emit(chunk_first, chunk_rows, chunk_bytes);
      chunk_first += chunk_rows;
      chunk_rows = 0;
      chunk_bytes = 0;
    };
    std::uint64_t group_begin{};
    for (std::size_t file = 0; file < metadata.row_group_rows.size(); ++file) {
      auto const& groups = metadata.row_group_rows[file];
      if (footers[file].row_groups.size() != groups.size())
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group layout");
      for (std::size_t group = 0; group < groups.size(); ++group) {
        ++groups_total;
        auto const rows = groups[group];
        auto const& row_group = footers[file].row_groups[group];
        std::uint64_t bytes = saturating_multiply(rows, scan->additional_row_bytes);
        for (auto const* column : projected) {
          auto const* meta = column_chunk(row_group, column->name);
          if (meta == nullptr && fixed_row_bytes(*column) == 0)
            throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                              "Parquet column chunk missing from row group");
          bytes = saturating_add(bytes, estimated_chunk_bytes(*column, row_group, rows));
        }
        estimated_total = saturating_add(estimated_total, bytes);
        if (rows == 0) {
          group_begin += rows;
          continue;
        }
        if (chunk_first + chunk_rows != group_begin)
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet scan plan order");
        if (rows <= maximum_rows && bytes <= maximum_bytes) {
          if (chunk_rows != 0 && (chunk_rows + rows > maximum_rows ||
                                  saturating_add(chunk_bytes, bytes) > maximum_bytes))
            flush();
          chunk_rows += rows;
          chunk_bytes = saturating_add(chunk_bytes, bytes);
        } else {
          // One row group exceeds a bound: split it into near-equal ranges
          // whose rows and proportional bytes both fit.
          flush();
          auto const per_row = std::max<std::uint64_t>(1, (bytes + rows - 1) / rows);
          auto const byte_rows = std::max<std::uint64_t>(1, maximum_bytes / per_row);
          auto const limit = std::min(maximum_rows, byte_rows);
          auto const pieces = (rows + limit - 1) / limit;
          auto const base = rows / pieces;
          auto const extra = rows % pieces;
          for (std::uint64_t piece = 0; piece < pieces; ++piece) {
            auto const piece_rows = base + (piece < extra ? 1 : 0);
            emit(chunk_first, piece_rows, saturating_multiply(piece_rows, per_row));
            chunk_first += piece_rows;
          }
        }
        group_begin += rows;
      }
    }
    flush();
    if (group_begin != metadata.source_row_count ||
        chunk_first != metadata.source_row_count)
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet scan plan coverage");
    info->source_row_count = metadata.source_row_count;
    info->row_groups_total = groups_total;
    info->estimated_bytes = estimated_total;
    info->chunk_count = planned.size();
    info->maximum_chunk_rows = largest_rows;
    info->maximum_chunk_estimated_bytes = largest_bytes;
    if (capacity < planned.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Parquet scan plan capacity");
    std::copy(planned.begin(), planned.end(), ranges);
  });
}

}
