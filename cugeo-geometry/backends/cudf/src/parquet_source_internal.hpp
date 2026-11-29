// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Internal interface shared by the Parquet source translation units.

#pragma once

#include "api_boundary.hpp"
#include "native_context_state.hpp"
#include "native_table_state.hpp"
#include "parquet_source.hpp"
#include "parquet_read_ahead.hpp"
#include "parquet_source_descriptor.hpp"
#include "source_metadata.hpp"
#include "source_columns_table.hpp"
#include "table_records.hpp"
#include "table_validation.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cugeo::geometry::cudf::detail {

// The change detectors of one dataset file when its source was opened
// (cugeo_geometry_cudf_file_stamp): stat(2)'s device and inode, size, and modification and
// status-change times in nanoseconds since the Unix epoch.
struct ParquetFileStamp final {
  std::uint64_t device{};
  std::uint64_t inode{};
  std::uint64_t size{};
  std::int64_t modified_ns{};
  std::int64_t changed_ns{};

  friend bool operator==(ParquetFileStamp const&, ParquetFileStamp const&) = default;
};

struct ParquetOpenedDataset final {
  // One open datasource per file in `SourceTableMetadata::paths` order. Reads
  // borrow them through non-owning cudf datasource wrappers.
  std::vector<std::unique_ptr<::cudf::io::datasource>> datasources;
  // The footers parsed at open, handed to every projected read.
  std::vector<::cudf::io::parquet::FileMetaData> footers;
  std::vector<ParquetFileStamp> stamps;
  // Warms the page cache with the next read of this dataset while one
  // decodes; reads that know their successor request it.
  std::unique_ptr<ParquetReadAhead> read_ahead;
};

namespace parquet_source_internal {

// Validated projection plus the source column metadata it names.
struct ProjectedReadRequest final {
  explicit ProjectedReadRequest(std::pmr::memory_resource* resource)
      : projection(resource) {}
  ParquetProjectionPreflight projection;
  std::unordered_map<std::string_view, SourceColumnMetadata const*> available;
  // libcudf returns every projected INT32, INT64 and FIXED_LEN_BYTE_ARRAY
  // decimal as DECIMAL64 (decimal_width): one is projected, none has
  // precision above 18 and none is a FIXED_LEN_BYTE_ARRAY longer than 8
  // bytes. It widens an INT32 decimal after decoding, a cast that reads the
  // payload under NULL rows. Otherwise those decimals decode at their stored
  // width and size_declared_decimals sizes them. A BYTE_ARRAY decimal
  // arrives as STRING either way.
  bool read_decimal64{};
};

// parquet_source.cpp
bool query_profile_enabled() noexcept;
std::uint32_t source_type(::cudf::type_id type) noexcept;
std::uint32_t logical_type(::cudf::type_id type) noexcept;
// The stamp of `path` now; CUGEO_GEOMETRY_CUDF_IO_ERROR when it cannot be read.
ParquetFileStamp file_stamp(std::string const& path);
// CUGEO_GEOMETRY_CUDF_IO_ERROR unless every file of `paths` still has the stamp it had when
// `dataset` was opened.
void require_unchanged(ParquetOpenedDataset const& dataset,
                       std::vector<std::string> const& paths);
std::uint64_t fixed_bytes(::cudf::column_view view);
// The address of the first row of a fixed-width view, its row offset applied;
// the head of any other view.
void const* fixed_values(::cudf::column_view view);

// parquet_geo_metadata.cpp
void apply_geoparquet(SourceTableMetadata& result);
// The dataset declaration of one file's `geo` value
// (cugeo::geometry::metadata::datasetDeclaration); malformed metadata is CUGEO_GEOMETRY_CUDF_IO_ERROR.
std::string geoparquet_declaration(std::string_view geo);
// The dataset declaration of one file's pyarrow `pandas` schema-metadata value
// (cugeo::geometry::metadata::pandasDatasetDeclaration): without each RangeIndex's start,
// stop and step. Invalid JSON or a malformed RangeIndex descriptor is
// CUGEO_GEOMETRY_CUDF_IO_ERROR.
std::string pandas_declaration(std::string_view pandas);

// parquet_arrow_schema.cpp
// The dataset declaration of one file's ARROW:schema value: its decoded Arrow
// schema (each field's name, nullability, type with its parameters,
// dictionary encoding without its IPC id, children in order, and metadata)
// and the schema-level metadata with the `geo` value replaced by its
// geoparquet_declaration and the `pandas` value by its pandas_declaration;
// every other entry compares exactly. Metadata compares in key order, as
// Arrow compares it. Endianness and IPC feature flags are not part of it:
// Parquet values depend on neither. Files agree when their declarations are
// equal. A value that is not base64 beginning with a verified Arrow IPC
// Schema message (bytes after it are ignored, as pyarrow ignores them), a
// field without a type or without its type table, or a malformed
// schema-level `geo` or `pandas` is CUGEO_GEOMETRY_CUDF_IO_ERROR; a field type newer than
// the Arrow format of the pinned nanoarrow is CUGEO_GEOMETRY_CUDF_NOT_EXECUTABLE.
std::string arrow_schema_declaration(std::string_view encoded);

// parquet_source_read.cpp
// Bytes one decoded row of a fixed-width projected column occupies in
// libcudf, or zero for variable-width UTF-8/binary columns.
std::uint64_t fixed_row_bytes(SourceColumnMetadata const& column) noexcept;
// Estimated decoded device bytes of one projected column chunk of `rows`
// rows; a BYTE_ARRAY decimal counts its STRING read beside its decoded
// column. meta may be null, which counts offsets and validity only for the
// byte-array part of a column.
std::uint64_t estimated_chunk_bytes(
    SourceColumnMetadata const& column,
    ::cudf::io::parquet::ColumnChunkMetaData const* meta,
    std::uint64_t rows) noexcept;
// Estimated device peak of decoding one projected column chunk of `rows`
// rows: estimated_chunk_bytes plus the chunk's compressed pages and, under a
// compression codec, its decompressed pages, which the reader holds beside
// the decoded column. meta may be null, which counts estimated_chunk_bytes
// only.
std::uint64_t estimated_decode_bytes(
    SourceColumnMetadata const& column,
    ::cudf::io::parquet::ColumnChunkMetaData const* meta,
    std::uint64_t rows) noexcept;
// Native nested columns sum every leaf, estimate coordinate expansion,
// transport and retained geometry, and include pages for a decode estimate.
std::uint64_t estimated_chunk_bytes(SourceColumnMetadata const&,
    ::cudf::io::parquet::RowGroup const&, std::uint64_t rows) noexcept;
std::uint64_t estimated_decode_bytes(SourceColumnMetadata const&,
    ::cudf::io::parquet::RowGroup const&, std::uint64_t rows) noexcept;
// The chunk of the top-level column `name` in group, or null.
::cudf::io::parquet::ColumnChunkMetaData const* column_chunk(
    ::cudf::io::parquet::RowGroup const& group, std::string_view name) noexcept;
// Replaces each TIMESTAMP_NANOSECONDS column whose projected source column is
// declared at microseconds by its rounded microsecond column, allocated from
// resource on stream; columns are in projection order.
void round_declared_microseconds(
    std::vector<std::unique_ptr<::cudf::column>>& columns,
    ProjectedReadRequest const& read_request, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
// Replaces each decimal column, decoded at its Parquet physical width or, for
// read_decimal64, widened to DECIMAL64 from storage of at most 8 bytes (so no
// decoded value is narrowed), by its native width (decimal_type_id of its
// declared precision) at the same scale,
// allocated from resource on stream; no NULL row's payload is read. Columns are in projection order.
// A BYTE_ARRAY decimal arrives as the STRING of its bytes (read_projected)
// and is decoded here from any byte length, at its declared scale.
// CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE (PostgreSQL's 22003) when a present value has
// more digits than its declared precision. Checks every decimal column with
// one device-to-host read and one stream synchronization.
void size_declared_decimals(
    std::vector<std::unique_ptr<::cudf::column>>& columns,
    ProjectedReadRequest const& read_request, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
// Normalizes native geometry, timestamps and decimals in one projected read.
// The host resource backs temporary normalized-column ownership.
void finish_projected_table(::cudf::io::table_with_metadata& read,
                            ProjectedReadRequest const& read_request,
                            NativeContextState& native, ::cuda::stream_ref stream,
                            std::pmr::memory_resource* host_resource);
ProjectedReadRequest validate_projected_read(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const& descriptor);
::cudf::io::parquet_reader_options projected_options(
    std::vector<std::string> names, bool read_decimal64,
    std::optional<std::vector<std::vector<::cudf::size_type>>> row_groups = {});
// Every dataset file index, in dataset order.
std::vector<std::size_t> all_files(cugeo_geometry_cudf_parquet_source const& source);
// Reads `options` over the opened datasources of `files` only: strictly
// increasing, non-empty dataset file indices. A BYTE_ARRAY decimal column
// reads as the STRING of its bytes, which size_declared_decimals decodes. Row
// bounds and row-group selections in `options` are relative to those files. Refuses the read if
// any dataset file (selected or not) changed since open.
::cudf::io::table_with_metadata read_projected(
    cugeo_geometry_cudf_parquet_source const& source,
    ::cudf::io::parquet_reader_options const& options,
    std::span<std::size_t const> files, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);
void require_table_rows(NativeContextState const& native, std::uint64_t rows,
                        char const* message);
// Whether the dataset has a read-ahead and it advises under KvikIO's current
// read mode (ParquetReadAhead::advises). Callers check it before describing a
// read-ahead, so a disabled read-ahead costs no extent work.
[[nodiscard]] bool read_ahead_enabled(cugeo_geometry_cudf_parquet_source const& source) noexcept;
// Requests the dataset's read-ahead (ParquetReadAhead) of the column chunks of
// `columns` in row groups `row_groups[i]` of file `files[i]` (a file may
// appear more than once): the read about to start and the one likely to
// follow it. Returns at once; never changes a read's result. Does nothing
// unless read_ahead_enabled.
void read_ahead(cugeo_geometry_cudf_parquet_source const& source, std::span<std::string const> columns,
                std::span<std::size_t const> files,
                std::span<std::vector<::cudf::size_type> const> row_groups);
// Requests the dataset's read-ahead of `extents` (column_chunk_extents over
// the dataset's footers), when the dataset has one.
void request_read_ahead(cugeo_geometry_cudf_parquet_source const& source, std::vector<FileExtent> extents);
// read_ahead of every row group of `files`.
void read_ahead_files(cugeo_geometry_cudf_parquet_source const& source, std::span<std::string const> columns,
                      std::span<std::size_t const> files);

// parquet_source_complete_read.cpp
// Every row of `files` (as read_projected takes them) in dataset order, as one
// table of request's projection, finished (finish_projected_table),
// allocated from native's input resource and written on stream. Status errors
// are read_projected's and size_declared_decimals', and:
// CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED when the rows exceed the libcudf row limit;
// CUGEO_GEOMETRY_CUDF_IO_ERROR when the footers' row groups differ from the source's, a
// batch's rows or columns differ from its row groups', or a string column's
// decoded bytes exceed the column size limit without large strings;
// CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE for a column neither fixed-width nor text, a decimal
// of another width than 32 or 64 bits, string offsets left narrower than the
// column's bytes, or a failed CUDA copy.
::cudf::io::table_with_metadata read_complete(
    cugeo_geometry_cudf_parquet_source const& source, ProjectedReadRequest const& request,
    std::span<std::size_t const> files, NativeContextState& native,
    ::cuda::stream_ref stream);
// The table of `read`, a table finish_projected_table finished, held
// unpublished.
Unpublished<cugeo_geometry_cudf_table> projected_table(cugeo_geometry_cudf_context* context, NativeContextState& native,
                                         ProjectedReadRequest const& read_request,
                                         ::cudf::io::table_with_metadata read,
                                         SourceTableMetadata selected, ::cuda::stream_ref stream);

}

}
