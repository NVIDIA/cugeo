// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Filtered Parquet reads: bbox row-group pruning from footer statistics, the
// text and integer equality row filters, and the read-filtered entry point.

#include "cuda_failure.hpp"
#include "parquet_source_internal.hpp"

#include "api_boundary.hpp"
#include "cudf_compat.hpp"
#include "identity.hpp"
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

#include <cudf/ast/expressions.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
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

// Per dataset file (in `paths` order), whether each row group may hold a row
// whose geometry in `column` intersects `envelope`, from the column-chunk
// statistics of the column's bbox leaves in the footers parsed at open. See
// parquet_bbox_prune.hpp for the conservative rules. Adds the number of
// pruned row groups to `pruned`.
std::vector<std::vector<bool>> bbox_kept_row_groups(
    SourceTableMetadata const& metadata,
    std::vector<::cudf::io::parquet::FileMetaData> const& footers,
    SourceColumnMetadata const& column, BboxEnvelope const& envelope,
    std::uint64_t& pruned) {
  std::vector<std::vector<bool>> kept;
  kept.reserve(metadata.row_group_rows.size());
  for (std::size_t file = 0; file < metadata.row_group_rows.size(); ++file) {
    auto const& groups = footers[file].row_groups;
    if (groups.size() != metadata.row_group_rows[file].size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group layout");
    kept.emplace_back(groups.size(), true);
    if (column.bbox_leaves.size() != 4) continue;
    for (std::size_t group = 0; group < groups.size(); ++group) {
      RowGroupBboxBounds bounds;
      for (std::size_t bound = 0; bound < 4; ++bound) {
        auto const& leaf = column.bbox_leaves[bound];
        auto const chunk = std::find_if(
            groups[group].columns.begin(), groups[group].columns.end(),
            [&](auto const& value) { return value.meta_data.path_in_schema == leaf; });
        if (chunk == groups[group].columns.end()) continue;
        auto const& meta = chunk->meta_data;
        auto const physical = meta.type == ::cudf::io::parquet::Type::DOUBLE
                                ? BboxStatPhysical::Double
                              : meta.type == ::cudf::io::parquet::Type::FLOAT
                                ? BboxStatPhysical::Float
                                : BboxStatPhysical::Other;
        auto const lower = bound < 2;
        auto const& statistics = meta.statistics;
        auto const order = footer_stat_order(
            footers[file], static_cast<std::size_t>(
                               std::distance(groups[group].columns.begin(), chunk)));
        auto const value =
            lower ? bbox_stat_bytes(order, statistics.min_value, statistics.min)
                  : bbox_stat_bytes(order, statistics.max_value, statistics.max);
        if (value.has_value())
          bounds[bound] = decode_bbox_stat(physical, *value, lower);
      }
      if (!row_group_may_intersect(bounds, envelope)) {
        kept[file][group] = false;
        ++pruned;
      }
    }
  }
  return kept;
}

// Whether column chunk `leaf` of `group`, a BYTE_ARRAY column, may hold a
// value byte-equal to `literal`. Only min_value and max_value under the
// footer's TYPE_ORDER, unsigned byte-wise for byte arrays, exclude it, each on
// its own side; the deprecated min and max and other orders exclude nothing.
bool text_chunk_may_equal(::cudf::io::parquet::FileMetaData const& footer,
                          ::cudf::io::parquet::RowGroup const& group, std::size_t leaf,
                          std::string_view literal) {
  if (footer_stat_order(footer, leaf) != BboxStatOrder::TypeDefined) return true;
  auto const& statistics = group.columns[leaf].meta_data.statistics;
  auto const text = [](std::vector<std::uint8_t> const& bytes) {
    return std::string_view{reinterpret_cast<char const*>(bytes.data()), bytes.size()};
  };
  return !(statistics.min_value && literal < text(*statistics.min_value)) &&
         !(statistics.max_value && literal > text(*statistics.max_value));
}

bool integer_source_type(std::uint32_t type) noexcept {
  return type >= CUGEO_GEOMETRY_CUDF_SOURCE_INT8 && type <= CUGEO_GEOMETRY_CUDF_SOURCE_UINT64;
}

// The filter's literal as a scalar of the integer column type `source_type`,
// pushed as the literal operand of `tree`; null when the literal's value is
// outside that type's range, where no row can equal it. `bits` is the value
// itself, or its two's-complement bits when `is_unsigned`.
std::unique_ptr<::cudf::scalar> push_integer_literal(
    ::cudf::ast::tree& tree, std::uint32_t source_type, std::int64_t bits, bool is_unsigned,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
  auto const typed = [&]<typename T>() -> std::unique_ptr<::cudf::scalar> {
    auto const magnitude = static_cast<std::uint64_t>(bits);
    if (is_unsigned ? !std::in_range<T>(magnitude) : !std::in_range<T>(bits)) return nullptr;
    auto const value = is_unsigned ? static_cast<T>(magnitude) : static_cast<T>(bits);
    auto scalar = std::make_unique<::cudf::numeric_scalar<T>>(value, true, stream, resource);
    tree.push(::cudf::ast::literal{*scalar});
    return scalar;
  };
  switch (source_type) {
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT8: return typed.template operator()<std::int8_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT16: return typed.template operator()<std::int16_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT32: return typed.template operator()<std::int32_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_INT64: return typed.template operator()<std::int64_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT8: return typed.template operator()<std::uint8_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT16: return typed.template operator()<std::uint16_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT32: return typed.template operator()<std::uint32_t>();
    case CUGEO_GEOMETRY_CUDF_SOURCE_UINT64: return typed.template operator()<std::uint64_t>();
    default: throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet integer row filter type");
  }
}

}

cugeo_geometry_cudf_status runtime_parquet_source_read_filtered(
    cugeo_geometry_cudf_parquet_source* source, cugeo_geometry_cudf_parquet_projection const* descriptor,
    cugeo_geometry_cudf_parquet_row_filter const* filter, cugeo_geometry_cudf_table** output,
    cugeo_geometry_cudf_parquet_filtered_read_info* info,
    cugeo_geometry_cudf_diagnostic* diagnostic) noexcept {
  return boundary(diagnostic, [&] {
    if (!source || !descriptor || !filter || !output || !info ||
        source->creator_pid() != current_process_id())
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "filtered Parquet source read");
    if (filter->struct_size != sizeof(*filter))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet row filter ABI");
    if ((filter->kind != CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE &&
         filter->kind != CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL &&
         filter->kind != CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL) ||
        (filter->prune != CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE &&
         filter->prune != CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX) ||
        (filter->kind == CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_NONE &&
         filter->prune == CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_NONE) ||
        std::any_of(std::begin(filter->reserved), std::end(filter->reserved),
                    [](std::uint64_t word) { return word != 0; }))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet row filter kind");
    auto const text_filter = filter->kind == CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_TEXT_EQUAL;
    auto const integer_filter = filter->kind == CUGEO_GEOMETRY_CUDF_PARQUET_ROW_FILTER_INTEGER_EQUAL;
    auto const row_filter = text_filter || integer_filter;
    auto const bbox_prune = filter->prune == CUGEO_GEOMETRY_CUDF_PARQUET_ROW_PRUNE_BBOX;
    if ((row_filter ? (filter->column.size == 0 || filter->column.data == nullptr)
                    : filter->column.size != 0) ||
        (text_filter ? (filter->literal.size != 0 && filter->literal.data == nullptr)
                     : filter->literal.size != 0) ||
        (integer_filter
             ? filter->integer_literal_unsigned > 1
             : (filter->integer_literal != 0 || filter->integer_literal_unsigned != 0)) ||
        filter->reserved0 != 0)
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet row filter bytes");
    BboxEnvelope const envelope{filter->prune_xmin, filter->prune_ymin,
                                filter->prune_xmax, filter->prune_ymax};
    if (bbox_prune
            ? (filter->prune_column.size == 0 ||
               filter->prune_column.data == nullptr ||
               !valid_bbox_envelope(envelope))
            : (filter->prune_column.size != 0 || filter->prune_xmin != 0 ||
               filter->prune_ymin != 0 || filter->prune_xmax != 0 ||
               filter->prune_ymax != 0))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT, "Parquet row prune");
    source->retain();
    struct Release final {
      cugeo_geometry_cudf_parquet_source* value;
      ~Release() { value->release(); }
    } release{source};
    auto const request = validate_projected_read(source, *descriptor);
    std::string const filter_column =
        row_filter ? std::string{reinterpret_cast<char const*>(filter->column.data),
                                 filter->column.size}
                   : std::string{};
    std::string const literal =
        text_filter ? std::string{reinterpret_cast<char const*>(filter->literal.data),
                                  filter->literal.size}
                    : std::string{};
    SourceColumnMetadata const* filter_metadata = nullptr;
    if (row_filter) {
      auto const projected_filter = std::find_if(
          request.projection.columns.begin(), request.projection.columns.end(),
          [&](auto const& name) { return std::string_view{name} == filter_column; });
      auto const available = request.available.find(filter_column);
      if (projected_filter == request.projection.columns.end() ||
          available == request.available.end())
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                          "Parquet row filter column is not projected");
      filter_metadata = available->second;
      if (text_filter && (filter_metadata->source_type != CUGEO_GEOMETRY_CUDF_SOURCE_TEXT ||
                          filter_metadata->logical_type != CUGEO_GEOMETRY_CUDF_TYPE_TEXT))
        throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                          "Parquet row filter column is not UTF-8 text");
      if (integer_filter && !integer_source_type(filter_metadata->source_type))
        throw StatusError(CUGEO_GEOMETRY_CUDF_TYPE_MISMATCH,
                          "Parquet row filter column is not an integer");
    }

    auto const& metadata = source->metadata();
    auto const dataset_rows = metadata.source_row_count;
    if (metadata.row_group_rows.size() != metadata.paths.size() ||
        source->dataset().footers.size() != metadata.paths.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group layout");

    // 0. Row groups the bbox statistics cannot exclude, from the footers
    //    parsed at open (no I/O). Without a prune every group is kept.
    std::uint64_t row_groups_pruned{};
    std::vector<std::vector<bool>> kept;
    if (bbox_prune) {
      std::string_view const prune_name{
          reinterpret_cast<char const*>(filter->prune_column.data),
          filter->prune_column.size};
      auto const prune_column = std::find_if(
          metadata.columns.begin(), metadata.columns.end(),
          [&](auto const& column) { return column.name == prune_name; });
      if (prune_column == metadata.columns.end() || !prune_column->geometry)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INVALID_ARGUMENT,
                          "Parquet row prune column is not a GeoParquet geometry");
      kept = bbox_kept_row_groups(metadata, source->dataset().footers,
                                  *prune_column, envelope, row_groups_pruned);
    } else {
      for (auto const& groups : metadata.row_group_rows)
        kept.emplace_back(groups.size(), true);
    }
    auto* context = source->context();
    auto* native = static_cast<NativeContextState*>(context->native_state());
    if (!native) throw StatusError(CUGEO_GEOMETRY_CUDF_CONTEXT_MISMATCH, "Parquet context");
    // A prune alone that excludes nothing is a complete read: no row domain,
    // no per-row host ordinals and no gather.
    if (!row_filter && row_groups_pruned == 0) {
      require_table_rows(*native, dataset_rows,
                         "complete Parquet read exceeds the per-table row limit; "
                         "read it in row ranges");
      // Every row group is read, but only files holding a row are handed to
      // libcudf (file 0 alone, for the schema, when the dataset has no row),
      // as in the filtered read below; files_read counts exactly those.
      std::uint64_t groups{};
      std::vector<std::size_t> files;
      for (std::size_t file = 0; file < metadata.row_group_rows.size(); ++file) {
        auto const& file_groups = metadata.row_group_rows[file];
        groups += file_groups.size();
        if (std::any_of(file_groups.begin(), file_groups.end(),
                        [](std::uint64_t rows) { return rows != 0; }))
          files.push_back(file);
      }
      if (files.empty() && !metadata.row_group_rows.empty()) files.push_back(0);
      auto scope = native->primary_scope();
      auto stream = ::cuda::stream_ref{
          reinterpret_cast<cudaStream_t>(native->execution_stream())};
      auto read = read_complete(*source, request, files, *native, stream);
      if (!read.tbl || static_cast<std::uint64_t>(read.tbl->num_rows()) != dataset_rows)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet complete projected read");
      SourceTableMetadata selected;
      selected.path = metadata.path;
      selected.geoparquet = metadata.geoparquet;
      selected.source_row_count = dataset_rows;
      selected.key_values = metadata.key_values;
      info->source_row_count = dataset_rows;
      info->selected_rows = dataset_rows;
      info->row_groups_total = groups;
      info->row_groups_read = groups;
      info->row_groups_pruned = 0;
      info->files_read = read.tbl->num_columns() == 0 ? 0 : files.size();
      if (query_profile_enabled()) {
        std::fprintf(stderr,
                     "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"parquet_bbox_prune\","
                     "\"row_groups_total\":%llu,\"row_groups_pruned\":0,"
                     "\"row_groups_read\":%llu,\"selected_rows\":%llu,"
                     "\"complete\":1}\n",
                     static_cast<unsigned long long>(groups),
                     static_cast<unsigned long long>(groups),
                     static_cast<unsigned long long>(dataset_rows));
      }
      auto table = projected_table(context, *native, request, std::move(read),
                                   std::move(selected), stream);
      scope.finish();
      table.publish(output);
      return;
    }
    // Dataset row ranges [begin, end) of the kept row groups, in dataset
    // order, and the explicit per-file selection that reads exactly them.
    struct KeptGroup final {
      std::size_t file{};
      std::size_t group{};
      std::uint64_t begin{};
      std::uint64_t rows{};
    };
    std::vector<KeptGroup> kept_groups;
    std::uint64_t row_groups_total{};
    {
      std::uint64_t group_begin{};
      for (std::size_t file = 0; file < metadata.row_group_rows.size(); ++file) {
        auto const& groups = metadata.row_group_rows[file];
        row_groups_total += groups.size();
        for (std::size_t group = 0; group < groups.size(); ++group) {
          if (kept[file][group])
            kept_groups.push_back({file, group, group_begin, groups[group]});
          group_begin += groups[group];
        }
      }
      if (group_begin != dataset_rows)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group coverage");
    }
    // The files holding a kept group whose index in [first, last) satisfies
    // `include`, and the explicit row-group selection within each of them.
    // Files with no such group are not handed to libcudf. Selecting nothing
    // still reads one file, with no row group, for the projected schema.
    struct FileSelection final {
      std::vector<std::size_t> files;
      std::vector<std::vector<::cudf::size_type>> row_groups;
    };
    auto const selection = [&](std::size_t first, std::size_t last, auto&& include) {
      FileSelection result;
      for (auto index = first; index < last; ++index) {
        if (!include(index)) continue;
        auto const& value = kept_groups[index];
        if (value.group >
            static_cast<std::size_t>(std::numeric_limits<::cudf::size_type>::max()))
          throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, "Parquet row group index");
        if (result.files.empty() || result.files.back() != value.file) {
          result.files.push_back(value.file);
          result.row_groups.emplace_back();
        }
        result.row_groups.back().push_back(static_cast<::cudf::size_type>(value.group));
      }
      if (result.files.empty()) {
        result.files.push_back(0);
        result.row_groups.emplace_back();
      }
      return result;
    };

    auto scope = native->primary_scope();
    auto stream = ::cuda::stream_ref{
        reinterpret_cast<cudaStream_t>(native->execution_stream())};
    auto const resource = native->input_resource();

    auto const add = [](std::uint64_t left, std::uint64_t right) {
      return left > std::numeric_limits<std::uint64_t>::max() - right
                 ? std::numeric_limits<std::uint64_t>::max()
                 : left + right;
    };
    std::uint64_t refused_batches{};
    auto constexpr batch_row_limit =
        static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max());
    // Runs run(first, last) over consecutive ranges covering [0, bytes.size())
    // in order; item i is estimated at bytes[i] device bytes and decodes
    // rows[i] rows. Each range is the most items, one at least, whose bytes
    // sum to at most the context's available device bytes when it starts,
    // whose rows sum to at most the libcudf size_type bound, and at most half
    // the items of a range the device memory refused before, which runs again
    // from its first item once its allocations are freed; run commits its
    // results only when it returns. An item of more rows than the size_type
    // bound, which no batch can hold, ends the read with
    // CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED. A one-item range the device memory
    // refuses ends the read with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED or
    // CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, and any other failure with its own
    // status. Returns the number of ranges run.
    auto const in_batches = [&](std::span<std::uint64_t const> bytes,
                                std::span<std::uint64_t const> rows, auto&& run) {
      std::uint64_t ranges{};
      auto most = bytes.size();
      for (std::size_t first = 0; first < bytes.size();) {
        if (rows[first] > batch_row_limit)
          throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                            "Parquet row group holds more rows than one table holds");
        auto const available = native->available_device_bytes();
        auto const end = first + std::min(most, bytes.size() - first);
        auto last = first + 1;
        for (auto sum = bytes[first], count = rows[first];
             last < end && add(sum, bytes[last]) <= available &&
             add(count, rows[last]) <= batch_row_limit;
             ++last) {
          sum = add(sum, bytes[last]);
          count = add(count, rows[last]);
        }
        try {
          run(first, last);
        } catch (...) {
          if (last - first > 1 && device_memory_refused()) {
            most = (last - first) / 2;
            ++refused_batches;
            continue;
          }
          throw;
        }
        ++ranges;
        first = last;
      }
      return ranges;
    };

    // 1. Select dataset rows in order. A reader equality returns file-local
    //    row indices; other text representations, and text batches the
    //    reader cannot hold within the explicit filter's bytes, use explicit
    //    SQL TRUE filtering.
    //    Without a row filter, every row of a kept row group is selected.
    auto const reader_text_filter = text_filter && std::all_of(
        kept_groups.begin(), kept_groups.end(), [&](auto const& group) {
          auto const& footer = source->dataset().footers[group.file];
          auto const& row_group = footer.row_groups[group.group];
          auto const* chunk = column_chunk(row_group, filter_column);
          return chunk && chunk->type == ::cudf::io::parquet::Type::BYTE_ARRAY;
        });
    auto const reader_filter = integer_filter || reader_text_filter;
    std::vector<std::uint64_t> source_rows;
    // Appends a batch's selected rows; the selection must fit one table.
    auto const select_rows = [&](std::span<std::uint64_t const> rows) {
      require_table_rows(*native, add(source_rows.size(), rows.size()),
                         "filtered Parquet read selects more rows than one table holds");
      source_rows.insert(source_rows.end(), rows.begin(), rows.end());
    };
    // An integer filter's read of a projection naming only its filter column.
    std::optional<::cudf::io::table_with_metadata> key_read;
    std::uint64_t selection_batches{};
    std::uint64_t reader_batches{};
    std::uint64_t explicit_batches{};
    std::uint64_t reader_row_groups_pruned{};
    ::cudf::ast::tree integer_equal;
    std::unique_ptr<::cudf::scalar> integer_literal;
    if (integer_filter && !kept_groups.empty()) {
      auto const& column = integer_equal.push(::cudf::ast::column_name_reference{filter_column});
      integer_literal = push_integer_literal(
          integer_equal, filter_metadata->source_type, filter->integer_literal,
          filter->integer_literal_unsigned == 1, stream, resource);
      if (integer_literal)
        integer_equal.push(::cudf::ast::operation{::cudf::ast::ast_operator::EQUAL, column,
                                                integer_equal.back()});
    }
    // The files and row groups of kept groups [first, last); every file with
    // no row-group selection when they are every row group of the dataset.
    struct BatchFiles final {
      std::vector<std::size_t> files;
      std::optional<std::vector<std::vector<::cudf::size_type>>> row_groups;
    };
    auto const kept_batch = [&](std::size_t first, std::size_t last) {
      if (first == 0 && last == kept_groups.size() && row_groups_pruned == 0)
        return BatchFiles{all_files(*source), std::nullopt};
      auto chosen = selection(first, last, [](std::size_t) { return true; });
      return BatchFiles{std::move(chosen.files), std::move(chosen.row_groups)};
    };
    // The kept groups of [first, last) a text reader filter hands libcudf, as
    // flags: those whose statistics do not exclude the literal. Returned only
    // when that one read holds no more device memory than the explicit filter
    // over all of [first, last). The reader holds the device literal L from
    // before it decodes; beside L, its pages P and decoded column C, it holds
    // per row its INT32 file and UINT64 row indices, BOOL8 result and
    // copy_if's INT32 index, then copies the matching rows and their indices:
    // up to L + P + 2C + 29R for R rows. Only PLAIN and
    // DELTA_LENGTH_BYTE_ARRAY pages store every character, so only there do
    // the uncompressed page bytes bound a column chunk's characters;
    // dictionary and DELTA_BYTE_ARRAY pages bound nothing. The reader counts
    // a group's characters as that bound and declines a group it would decode
    // without one. The explicit filter holds at least max(K + O, O + L + 13R):
    // the compressed chunk bytes K libcudf reads and the column's offsets and
    // null mask O, then the column, the literal it allocates after decoding,
    // BOOL8 mask, INT64 ordinals and copy_if's index. That lower bound trusts
    // no recorded size: no footer fact bounds characters from below, and
    // libcudf sizes decompressed pages by their page headers.
    auto const text_reader_groups =
        [&](std::size_t first, std::size_t last) -> std::optional<std::vector<bool>> {
      using ::cudf::io::parquet::Encoding;
      auto constexpr reader_row_bytes =
          2 * (sizeof(std::int32_t) + sizeof(std::uint64_t)) + 1 + sizeof(std::int32_t);
      auto constexpr explicit_row_bytes = 1 + sizeof(std::int64_t) + sizeof(std::int32_t);
      std::vector<bool> decoded(last - first);
      std::uint64_t reader{literal.size()}, rows{}, offsets{}, read_bytes{};
      for (auto index = first; index < last; ++index) {
        auto const& value = kept_groups[index];
        auto const& footer = source->dataset().footers[value.file];
        auto const& row_group = footer.row_groups[value.group];
        auto const* meta = column_chunk(row_group, filter_column);
        if (meta == nullptr || meta->total_compressed_size < 0 ||
            meta->total_uncompressed_size < 0)
          return std::nullopt;
        auto const uncompressed = static_cast<std::uint64_t>(meta->total_uncompressed_size);
        auto const bounded =
            !meta->encodings.empty() &&
            std::all_of(meta->encodings.begin(), meta->encodings.end(), [](Encoding encoding) {
              return encoding == Encoding::PLAIN || encoding == Encoding::DELTA_LENGTH_BYTE_ARRAY ||
                     encoding == Encoding::RLE || encoding == Encoding::BIT_PACKED;
            });
        auto const offsets_and_mask = add((value.rows + 1) * sizeof(std::int32_t),
                                          filter_metadata->nullable ? (value.rows + 7) / 8 : 0);
        auto const read = static_cast<std::uint64_t>(meta->total_compressed_size);
        auto const group_pages =
            meta->codec == ::cudf::io::parquet::Compression::UNCOMPRESSED ? read
                                                                        : add(read, uncompressed);
        rows = add(rows, value.rows);
        offsets = add(offsets, offsets_and_mask);
        read_bytes = add(read_bytes, read);
        auto const leaf = static_cast<std::size_t>(std::distance(
            row_group.columns.begin(),
            std::find_if(row_group.columns.begin(), row_group.columns.end(),
                         [&](auto const& chunk) { return &chunk.meta_data == meta; })));
        if (!text_chunk_may_equal(footer, row_group, leaf, literal)) continue;
        if (!bounded) return std::nullopt;
        decoded[index - first] = true;
        auto const group_column = add(uncompressed, offsets_and_mask);
        reader = add(reader, add(add(group_pages, add(group_column, group_column)),
                                 value.rows * reader_row_bytes));
      }
      if (reader > std::max(add(read_bytes, offsets),
                            add(add(offsets, literal.size()), rows * explicit_row_bytes)))
        return std::nullopt;
      return decoded;
    };
    // Selects a batch's rows by SQL TRUE of a text equality over its
    // decoded filter column.
    auto const explicit_text_select = [&](std::size_t first, std::size_t last) {
      std::uint64_t batch_rows{};
      for (auto index = first; index < last; ++index) batch_rows += kept_groups[index].rows;
      auto batch = kept_batch(first, last);
      auto filter_read = read_projected(
          *source, projected_options({filter_column}, false, std::move(batch.row_groups)),
          batch.files, stream, resource);
      if (!filter_read.tbl || filter_read.tbl->num_columns() != 1 ||
          static_cast<std::uint64_t>(filter_read.tbl->num_rows()) != batch_rows ||
          filter_read.tbl->view().column(0).type().id() != ::cudf::type_id::STRING)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row filter column read");
      ::cudf::string_scalar value{literal, true, stream, resource};
      auto mask = ::cudf::binary_operation(
          filter_read.tbl->view().column(0), value, ::cudf::binary_operator::EQUAL,
          ::cudf::data_type{::cudf::type_id::BOOL8}, stream, resource);
      ::cudf::numeric_scalar<std::int64_t> zero{0, true, stream, resource};
      auto ordinals = ::cudf::sequence(filter_read.tbl->num_rows(), zero, stream, resource);
      std::vector<::cudf::column_view> ordinal_columns{ordinals->view()};
      auto selected = cudf_compat::apply_retention_mask(
          ::cudf::table_view{ordinal_columns}, mask->view(), stream, resource);
      if (!selected || selected->num_columns() != 1 ||
          selected->view().column(0).type().id() != ::cudf::type_id::INT64 ||
          selected->view().column(0).null_count() != 0)
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet row filter selection");
      auto const count = static_cast<std::size_t>(selected->num_rows());
      std::vector<std::int64_t> host(count);
      if (count != 0) {
        require_cuda(cudaMemcpyAsync(host.data(),
                                     selected->view().column(0).data<std::int64_t>(),
                                     count * sizeof(std::int64_t), cudaMemcpyDeviceToHost,
                                     stream.get()),
                     "copy Parquet row filter selection");
      }
      require_cuda(cudaStreamSynchronize(stream.get()), "complete Parquet row filter selection");
      // Map positions in the batch's read back to dataset rows.
      std::vector<std::uint64_t> rows;
      rows.reserve(count);
      auto group = first;
      std::uint64_t group_first{};
      for (auto const position : host) {
        if (position < 0 || static_cast<std::uint64_t>(position) >= batch_rows ||
            static_cast<std::uint64_t>(position) < group_first)
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet row filter source row order");
        auto const offset = static_cast<std::uint64_t>(position);
        while (group < last && offset >= group_first + kept_groups[group].rows) {
          group_first += kept_groups[group].rows;
          ++group;
        }
        if (group == last)
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet row filter source row order");
        auto const row = kept_groups[group].begin + (offset - group_first);
        if ((!rows.empty() && row <= rows.back()) ||
            (rows.empty() && !source_rows.empty() && row <= source_rows.back()))
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet row filter source row order");
        rows.push_back(row);
      }
      select_rows(rows);
      ++explicit_batches;
    };
    std::vector<std::uint64_t> filter_bytes;
    std::vector<std::uint64_t> kept_rows;
    if (row_filter) {
      filter_bytes.reserve(kept_groups.size());
      kept_rows.reserve(kept_groups.size());
      for (auto const& value : kept_groups) {
        kept_rows.push_back(value.rows);
        auto const* meta = column_chunk(
            source->dataset().footers[value.file].row_groups[value.group], filter_column);
        auto bytes = estimated_decode_bytes(*filter_metadata, meta, value.rows);
        // An integer reader filter prepends INT32 file and UINT64 row indices
        // and copies the matches. A text filter adds the explicit filter's
        // BOOL8 mask, INT64 ordinals and selected ordinals, which bound a text
        // reader filter's batch (text_reader_groups).
        auto constexpr index_bytes = sizeof(std::int32_t) + sizeof(std::uint64_t);
        bytes = add(bytes, integer_filter
                               ? add(estimated_chunk_bytes(*filter_metadata, meta, value.rows),
                                     value.rows * 2 * index_bytes)
                               : value.rows * (1 + 2 * sizeof(std::int64_t)));
        filter_bytes.push_back(bytes);
      }
    }
    if (integer_filter && !kept_groups.empty() && !integer_literal) {
      // No value of the column's type equals the literal: no row group is
      // decoded.
      row_groups_pruned += kept_groups.size();
    } else if (reader_filter && !kept_groups.empty()) {
      std::vector<std::uint64_t> file_first_row(metadata.row_group_rows.size());
      for (std::size_t file = 1; file < file_first_row.size(); ++file)
        file_first_row[file] =
            file_first_row[file - 1] +
            std::accumulate(metadata.row_group_rows[file - 1].begin(),
                            metadata.row_group_rows[file - 1].end(), std::uint64_t{0});
      auto const key_only = integer_filter && request.projection.columns.size() == 1 &&
                            std::string_view{request.projection.columns[0]} == filter_column;
      std::vector<std::unique_ptr<::cudf::column>> keys;
      selection_batches = in_batches(filter_bytes, kept_rows, [&](std::size_t first, std::size_t last) {
        std::optional<std::vector<bool>> decoded;
        if (reader_text_filter) {
          decoded = text_reader_groups(first, last);
          if (!decoded) {
            explicit_text_select(first, last);
            return;
          }
        }
        auto const groups = last - first;
        auto const handed =
            decoded ? static_cast<std::size_t>(std::count(decoded->begin(), decoded->end(), true))
                    : groups;
        BatchFiles batch;
        if (decoded) {
          auto chosen =
              selection(first, last, [&](std::size_t index) { return (*decoded)[index - first]; });
          batch = BatchFiles{std::move(chosen.files), std::move(chosen.row_groups)};
        } else {
          batch = kept_batch(first, last);
        }
        auto options = projected_options({filter_column}, false, std::move(batch.row_groups));
        // Built per batch, so no explicit-filter batch holds the literal.
        ::cudf::ast::tree text_equal;
        std::optional<::cudf::string_scalar> text_literal;
        if (decoded) {
          text_literal.emplace(literal, true, stream, resource);
          auto const& column = text_equal.push(::cudf::ast::column_name_reference{filter_column});
          text_equal.push(::cudf::ast::operation{::cudf::ast::ast_operator::EQUAL, column,
                                               text_equal.push(::cudf::ast::literal{*text_literal})});
        }
        options.set_filter(decoded ? text_equal.back() : integer_equal.back());
        options.enable_prepend_source_index_column(true);
        options.enable_prepend_row_index_column(true);
        auto filter_read = read_projected(*source, options, batch.files, stream, resource);
        if (!filter_read.tbl || filter_read.tbl->num_columns() != 3)
          throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet reader row filter read");
        // The reader was handed exactly these row groups; the ones its
        // statistics (and any bloom filters) leave are the ones it decoded.
        auto const& read_metadata = filter_read.metadata;
        auto const remaining = read_metadata.num_row_groups_after_bloom_filter.value_or(
            read_metadata.num_row_groups_after_stats_filter.value_or(
                static_cast<::cudf::size_type>(handed)));
        if (remaining < 0 || static_cast<std::size_t>(remaining) > handed)
          throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet reader row filter row groups");
        auto const count = static_cast<std::size_t>(filter_read.tbl->num_rows());
        auto const file_index = ::cudf::data_type{::cudf::type_id::INT32};
        auto const row_index = ::cudf::data_type{::cudf::type_id::UINT64};
        auto const files = filter_read.tbl->view().column(0);
        auto const rows = filter_read.tbl->view().column(1);
        if (files.type() != file_index || rows.type() != row_index ||
            files.null_count() != 0 || rows.null_count() != 0)
          throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet reader row filter row index");
        std::vector<std::int32_t> host_files(count);
        std::vector<std::uint64_t> host_rows(count);
        if (count != 0) {
          require_cuda(cudaMemcpyAsync(host_files.data(), files.data<std::int32_t>(),
                                       count * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                                       stream.get()),
                       "copy Parquet reader row filter files");
          require_cuda(cudaMemcpyAsync(host_rows.data(), rows.data<std::uint64_t>(),
                                       count * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                                       stream.get()),
                       "copy Parquet reader row filter rows");
        }
        require_cuda(cudaStreamSynchronize(stream.get()),
                     "complete Parquet reader row filter selection");
        std::vector<std::uint64_t> batch_rows;
        batch_rows.reserve(count);
        auto previous = source_rows.empty() ? std::optional<std::uint64_t>{}
                                            : std::optional{source_rows.back()};
        for (std::size_t index = 0; index < count; ++index) {
          auto const file = host_files[index];
          auto const row = host_rows[index];
          if (file < 0 || static_cast<std::size_t>(file) >= batch.files.size())
            throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet row filter source row order");
          auto const value = file_first_row[batch.files[static_cast<std::size_t>(file)]] + row;
          if (row >= dataset_rows || value >= dataset_rows || (previous && value <= *previous))
            throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "Parquet row filter source row order");
          batch_rows.push_back(value);
          previous = value;
        }
        if (key_only) {
          auto columns = filter_read.tbl->release();
          keys.push_back(std::move(columns[2]));
        }
        select_rows(batch_rows);
        ++reader_batches;
        reader_row_groups_pruned += groups - static_cast<std::size_t>(remaining);
        if (integer_filter) row_groups_pruned += groups - static_cast<std::size_t>(remaining);
      });
      if (key_only) {
        std::unique_ptr<::cudf::column> key;
        if (keys.size() == 1) {
          key = std::move(keys.front());
        } else {
          std::vector<::cudf::table_view> views;
          for (auto const& piece : keys)
            views.emplace_back(std::vector<::cudf::column_view>{piece->view()});
          key = std::move(
              ::cudf::concatenate(views, stream, resource)->release().front());
        }
        std::vector<std::unique_ptr<::cudf::column>> columns;
        columns.push_back(std::move(key));
        key_read.emplace();
        key_read->tbl = std::make_unique<::cudf::table>(std::move(columns));
        key_read->metadata.schema_info.emplace_back(filter_column);
      }
    } else if (text_filter && !kept_groups.empty()) {
      selection_batches = in_batches(filter_bytes, kept_rows, explicit_text_select);
    } else if (!row_filter) {
      std::uint64_t selected_rows{};
      for (auto const& value : kept_groups) selected_rows = add(selected_rows, value.rows);
      require_table_rows(*native, selected_rows,
                         "filtered Parquet read selects more rows than one table holds");
      source_rows.reserve(selected_rows);
      for (auto const& value : kept_groups)
        for (std::uint64_t row = 0; row < value.rows; ++row)
          source_rows.push_back(value.begin + row);
    }

    // 2. The kept row groups holding a selected row (marked), and each one's
    //    selected rows. Source rows are increasing, so row groups are
    //    visited in dataset order.
    struct MarkedGroup final {
      std::size_t kept{};
      // The group's first row in the read of every marked group.
      std::uint64_t first_read_row{};
      // The group's selected rows: source_rows[first_selected, + selected).
      std::size_t first_selected{};
      std::size_t selected{};
    };
    std::vector<bool> read_group(kept_groups.size());
    std::vector<MarkedGroup> marked;
    std::uint64_t read_rows{};
    {
      std::size_t next = 0;
      for (std::size_t index = 0; index < kept_groups.size(); ++index) {
        auto const& value = kept_groups[index];
        auto const group_end = value.begin + value.rows;
        if (next < source_rows.size() && source_rows[next] < value.begin)
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "Parquet selected row outside the kept row groups");
        if (next < source_rows.size() && source_rows[next] < group_end) {
          read_group[index] = true;
          marked.push_back({index, read_rows, next, 0});
          while (next < source_rows.size() && source_rows[next] < group_end) ++next;
          marked.back().selected = next - marked.back().first_selected;
          read_rows += value.rows;
        }
      }
      if (next != source_rows.size())
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group coverage");
    }
    std::uint64_t const row_groups_read = marked.size();

    // 3. Decode the projected columns of the marked row groups in batches
    //    (in_batches), each group estimated as estimated_decode_bytes of the
    //    projected columns plus the rows its gather keeps; gather each
    //    batch's selected rows in source order unless it selects every row it
    //    decoded (a prune without a row filter), and concatenate the batches
    //    in source order. A read whose marked groups fit is one batch. The
    //    peak is one batch's decode and gather plus the rows kept so far;
    //    concatenating several batches adds one column of the kept rows. An
    //    integer filter's read of its filter column alone already holds the
    //    selected rows in order.
    auto read_selection = selection(0, kept_groups.size(),
                                    [&](std::size_t index) { return read_group[index]; });
    std::vector<std::string> names;
    for (auto const& name : request.projection.columns) names.emplace_back(name);
    auto const decode = [&](FileSelection batch) {
      return read_projected(*source,
                            projected_options(names, request.read_decimal64,
                                              std::move(batch.row_groups)),
                            batch.files, stream, resource);
    };
    // The largest host gather map of one batch, in rows.
    std::uint64_t gather_rows{};
    std::vector<std::uint64_t> group_bytes(marked.size());
    std::vector<std::uint64_t> group_rows(marked.size());
    for (std::size_t index = 0; index < marked.size(); ++index) {
      auto const& value = kept_groups[marked[index].kept];
      group_rows[index] = value.rows;
      auto const& row_group = source->dataset().footers[value.file].row_groups[value.group];
      std::uint64_t bytes{};
      for (auto const& name : request.projection.columns) {
        auto const& column = *request.available.at(name);
        bytes = add(bytes, estimated_decode_bytes(column, row_group,
                                                  value.rows));
      }
      auto const selected = marked[index].selected;
      if (selected != value.rows) bytes = add(bytes, bytes / value.rows * selected + selected);
      group_bytes[index] = bytes;
    }
    // Marked groups [first, last), decoded, finished and gathered.
    auto const gathered = [&](std::size_t first, std::size_t last) {
      auto const low = marked[first].kept;
      auto const high = marked[last - 1].kept;
      // This batch and the next. The next is not sized until this one frees
      // its memory; as many marked groups again are its likely extent.
      if (read_ahead_enabled(*source)) {
        auto const ahead_last = std::min(marked.size(), last + (last - first));
        auto const ahead = selection(low, marked[ahead_last - 1].kept + 1,
                                     [&](std::size_t index) { return read_group[index]; });
        read_ahead(*source, names, ahead.files, ahead.row_groups);
      }
      auto batch = decode(
          selection(low, high + 1, [&](std::size_t index) { return read_group[index]; }));
      auto const first_row = marked[first].first_read_row;
      auto const rows =
          (last == marked.size() ? read_rows : marked[last].first_read_row) - first_row;
      if (!batch.tbl || static_cast<std::uint64_t>(batch.tbl->num_rows()) != rows)
        throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group projected read");
      finish_projected_table(batch, request, *native, stream, context->memory_resource());
      auto const selected_end =
          last == marked.size() ? source_rows.size() : marked[last].first_selected;
      auto const selected = selected_end - marked[first].first_selected;
      if (selected == rows) return batch;
      // Each selected row's position in this batch's read, which the batch's
      // row bound keeps within size_type.
      std::vector<::cudf::size_type> batch_positions;
      batch_positions.reserve(selected);
      for (auto group = first; group < last; ++group) {
        auto const& value = marked[group];
        auto const offset = value.first_read_row - first_row;
        auto const begin = kept_groups[value.kept].begin;
        for (auto index = value.first_selected; index < value.first_selected + value.selected;
             ++index)
          batch_positions.push_back(
              static_cast<::cudf::size_type>(offset + (source_rows[index] - begin)));
      }
      gather_rows = std::max<std::uint64_t>(gather_rows, batch_positions.capacity());
      auto map = ::cudf::make_numeric_column(
          ::cudf::data_type{::cudf::type_id::INT32},
          static_cast<::cudf::size_type>(batch_positions.size()),
          ::cudf::mask_state::UNALLOCATED, stream, resource);
      if (!batch_positions.empty()) {
        require_cuda(cudaMemcpyAsync(map->mutable_view().data<::cudf::size_type>(),
                                     batch_positions.data(),
                                     batch_positions.size() * sizeof(::cudf::size_type),
                                     cudaMemcpyHostToDevice, stream.get()),
                     "upload Parquet row gather map");
      }
      // `batch_positions` is pageable host memory the copy above may still
      // read after it returns, so a failure must fence before unwinding
      // releases it.
      try {
        batch.tbl = ::cudf::gather(batch.tbl->view(), map->view(),
                                 ::cudf::out_of_bounds_policy::DONT_CHECK, stream, resource);
      } catch (...) {
        (void)cudaStreamSynchronize(stream.get());
        throw;
      }
      require_cuda(cudaStreamSynchronize(stream.get()), "complete Parquet row gather");
      return batch;
    };

    ::cudf::io::table_with_metadata read;
    std::uint64_t batches{};
    if (key_read) {
      read = std::move(*key_read);
      finish_projected_table(read, request, *native, stream, context->memory_resource());
    } else if (marked.empty()) {
      read = decode(read_selection);
      if (read.tbl) finish_projected_table(read, request, *native, stream, context->memory_resource());
    } else {
      std::vector<::cudf::io::table_with_metadata> pieces;
      in_batches(group_bytes, group_rows, [&](std::size_t first, std::size_t last) {
        pieces.push_back(gathered(first, last));
      });
      batches = pieces.size();
      if (pieces.size() == 1) {
        read = std::move(pieces.front());
      } else {
        read.metadata = std::move(pieces.front().metadata);
        std::vector<std::vector<std::unique_ptr<::cudf::column>>> parts;
        for (auto& piece : pieces) parts.push_back(piece.tbl->release());
        std::vector<std::unique_ptr<::cudf::column>> columns;
        for (std::size_t column = 0; column < parts.front().size(); ++column) {
          std::vector<::cudf::table_view> views;
          for (auto const& part : parts)
            views.emplace_back(std::vector<::cudf::column_view>{part[column]->view()});
          auto joined = ::cudf::concatenate(views, stream, resource);
          for (auto& part : parts) part[column].reset();
          columns.push_back(std::move(joined->release().front()));
        }
        read.tbl = std::make_unique<::cudf::table>(std::move(columns));
      }
    }
    if (!read.tbl || static_cast<std::uint64_t>(read.tbl->num_rows()) != source_rows.size())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group projected read");
    auto const files_read =
        read.tbl->num_columns() == 0 ? 0 : read_selection.files.size();

    SourceTableMetadata selected;
    selected.path = metadata.path;
    selected.geoparquet = metadata.geoparquet;
    selected.source_row_count = source_rows.size();
    selected.key_values = metadata.key_values;
    selected.filtered = true;
    selected.dataset_row_count = dataset_rows;
    selected.source_rows_owner =
        std::make_shared<std::vector<std::uint64_t> const>(std::move(source_rows));
    selected.source_rows = *selected.source_rows_owner;
    info->source_row_count = dataset_rows;
    info->selected_rows = selected.source_row_count;
    info->row_groups_total = row_groups_total;
    info->row_groups_read = row_groups_read;
    info->row_groups_pruned = row_groups_pruned;
    info->files_read = files_read;
    if (query_profile_enabled()) {
      std::fprintf(stderr,
                   "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"parquet_filtered_read\","
                   "\"row_groups_read\":%llu,\"selection_batches\":%llu,"
                   "\"batches\":%llu,\"refused_batches\":%llu,"
                   "\"reader_filter_batches\":%llu,"
                   "\"explicit_filter_batches\":%llu,"
                   "\"reader_row_groups_pruned\":%llu,\"gather_rows\":%llu,"
                   "\"selected_rows\":%llu}\n",
                   static_cast<unsigned long long>(row_groups_read),
                   static_cast<unsigned long long>(selection_batches),
                   static_cast<unsigned long long>(batches),
                   static_cast<unsigned long long>(refused_batches),
                   static_cast<unsigned long long>(reader_batches),
                   static_cast<unsigned long long>(explicit_batches),
                   static_cast<unsigned long long>(reader_row_groups_pruned),
                   static_cast<unsigned long long>(gather_rows),
                   static_cast<unsigned long long>(selected.source_row_count));
    }
    if (query_profile_enabled() && bbox_prune) {
      std::fprintf(stderr,
                   "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"parquet_bbox_prune\","
                   "\"row_groups_total\":%llu,\"row_groups_pruned\":%llu,"
                   "\"row_groups_read\":%llu,\"selected_rows\":%llu}\n",
                   static_cast<unsigned long long>(row_groups_total),
                   static_cast<unsigned long long>(row_groups_pruned),
                   static_cast<unsigned long long>(row_groups_read),
                   static_cast<unsigned long long>(selected.source_row_count));
    }
    auto table = projected_table(context, *native, request, std::move(read),
                                 std::move(selected), stream);
    scope.finish();
    table.publish(output);
  });
}

}
