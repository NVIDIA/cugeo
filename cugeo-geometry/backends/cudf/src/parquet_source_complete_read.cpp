// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Complete projected Parquet reads: every row of the selected files as one
// table, for cugeo_geometry_cudf_parquet_source_read and the complete case of
// cugeo_geometry_cudf_parquet_source_read_filtered.
//
// The read decodes whole row groups in dataset order. A row group is
// estimated from its footer as its compressed pages, decompressed pages and
// decoded columns (estimated_decode_bytes), and its output as its decoded
// columns (estimated_chunk_bytes). The context's allocator decides the
// batches, because a read's transient pages stay with the allocator that lent
// them:
// - On the context's own device memory (the process device pool, or
//   cudaMalloc), whose freed blocks serve later allocations of any size or
//   return to the device, the read takes as few batches as the context's
//   available device memory (NativeContextState::available_device_bytes)
//   admits when each batch starts. When every row group fits, one libcudf
//   read returns the table. Otherwise each batch takes the most row groups
//   that fit, the first batch also leaving room for the output.
// - On an application device allocator (cugeo_geometry_cudf_context_desc.device_allocator),
//   cuGeo cannot see whether a freed block can serve a later allocation of
//   another size: a pool that keeps the blocks it lent, as an RMM pool over
//   cudaMalloc does, would keep a whole read's pages as capacity the query's
//   later allocations cannot use. Each batch takes row groups up to an eighth
//   of the read's output (kResidentBatches), so its pages stay a fraction of
//   the input whatever the device's free memory.
// Each batch's decoded columns are copied into the output columns at their
// row offset and released before the next batch is read, so the device peak
// is the output plus one batch's pages and decoded columns. The estimate
// leaves out libcudf's reader workspace: a batch of several row groups the
// device memory refuses, in its read or in its
// placement into the output, has its placements undone and its row groups
// run again. From then on each batch's row-group estimate is also held to a
// ceiling learned from the refusals: half the refused batch's estimate, or
// the largest estimate admitted since the previous refusal when that is
// larger and still below the refused one. A row group admitted alone above
// the ceiling raises it to its estimate. A single row group the device
// memory refuses ends the read with that refusal's status.
// Fixed-width output columns are allocated after the first batch
// from the row count. A UTF-8 or binary output column is allocated then too
// when every non-empty row group records its unencoded byte-array size and
// the device can hold that size; otherwise its batch columns are kept until
// the last batch, which adds that column once more to the peak while it is
// assembled. The recorded sizes are a hint: when the decoded bytes exceed
// them the characters grow to the bytes decoded so far, and when they fall
// short the characters shrink to the bytes decoded at the end, each a
// reallocation and copy of the column's characters.
// The table is the one a single read of the same files returns: the same rows
// in dataset order, the same column types (INT64 string offsets exactly when
// the column's decoded bytes pass libcudf's large-strings threshold), the same
// nullability and NULLs.

#include "parquet_source_internal.hpp"

#include "api_boundary.hpp"
#include "cuda_failure.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>
#include <cuda_runtime_api.h>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::parquet_source_internal {

namespace {

constexpr std::uint64_t kResidentBatches = 8;

struct Group final {
  std::size_t file{};
  ::cudf::size_type index{};
  std::uint64_t rows{};
  // estimated_decode_bytes of the projected columns.
  std::uint64_t bytes{};
  // estimated_chunk_bytes of the projected columns.
  std::uint64_t output{};
};

struct ReadPlan final {
  // The row groups holding a row, in dataset order.
  std::vector<Group> groups;
  // estimated_chunk_bytes of every projected column of every group.
  std::uint64_t output_bytes{};
  // Per projected column, the exact decoded bytes of a UTF-8 or binary column
  // when every non-empty row group's chunk records them.
  std::vector<std::optional<std::uint64_t>> text_bytes;
};

struct ReadBatch final {
  // Dataset file indices, strictly increasing, with the row groups of each.
  std::vector<std::size_t> files;
  std::vector<std::vector<::cudf::size_type>> row_groups;
  std::uint64_t rows{};
};

ReadBatch batch_of(std::span<Group const> groups) {
  ReadBatch batch;
  for (auto const& group : groups) {
    if (batch.files.empty() || batch.files.back() != group.file) {
      batch.files.push_back(group.file);
      batch.row_groups.emplace_back();
    }
    batch.row_groups.back().push_back(group.index);
    batch.rows += group.rows;
  }
  return batch;
}

std::uint64_t saturating_add(std::uint64_t left, std::uint64_t right) noexcept {
  return left > std::numeric_limits<std::uint64_t>::max() - right
             ? std::numeric_limits<std::uint64_t>::max()
             : left + right;
}

ReadPlan plan_groups(cugeo_geometry_cudf_parquet_source const& source,
                     ProjectedReadRequest const& request,
                     std::span<std::size_t const> files) {
  auto const& footers = source.dataset().footers;
  auto const& group_rows = source.metadata().row_group_rows;
  std::vector<SourceColumnMetadata const*> projected;
  projected.reserve(request.projection.columns.size());
  for (auto const& name : request.projection.columns)
    projected.push_back(request.available.at(name));

  ReadPlan plan;
  plan.text_bytes.assign(projected.size(), std::uint64_t{0});
  for (auto const file : files) {
    if (file >= footers.size() || file >= group_rows.size() ||
        footers[file].row_groups.size() != group_rows[file].size() ||
        group_rows[file].size() >
            static_cast<std::size_t>(std::numeric_limits<::cudf::size_type>::max()))
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet row group layout");
    for (std::size_t group = 0; group < group_rows[file].size(); ++group) {
      auto const rows = group_rows[file][group];
      if (rows == 0) continue;
      auto const& row_group = footers[file].row_groups[group];
      std::uint64_t bytes{};
      std::uint64_t output{};
      for (std::size_t column = 0; column < projected.size(); ++column) {
        auto const* meta = column_chunk(row_group, projected[column]->name);
        bytes = saturating_add(bytes,
                               estimated_decode_bytes(*projected[column], row_group, rows));
        output = saturating_add(output,
                                estimated_chunk_bytes(*projected[column], row_group, rows));
        auto& text = plan.text_bytes[column];
        if (!text.has_value()) continue;
        auto const* sizes =
            meta != nullptr && meta->size_statistics.has_value()
                ? &meta->size_statistics->unencoded_byte_array_data_bytes
                : nullptr;
        if (sizes == nullptr || !sizes->has_value() || **sizes < 0) {
          text.reset();
        } else {
          *text = saturating_add(*text, static_cast<std::uint64_t>(**sizes));
        }
      }
      plan.output_bytes = saturating_add(plan.output_bytes, output);
      plan.groups.push_back({file, static_cast<::cudf::size_type>(group), rows, bytes, output});
    }
  }
  return plan;
}

void copy_device(void* destination, void const* source, std::size_t bytes,
                 ::cuda::stream_ref stream, char const* subject) {
  if (bytes == 0) return;
  require_cuda(cudaMemcpyAsync(destination, source, bytes,
                               cudaMemcpyDeviceToDevice, stream.get()),
               subject);
}

// One output column of a batched read: its batch columns are placed at their
// dataset row offset, in dataset order.
class ColumnAssembly final {
 public:
  ColumnAssembly(::cudf::column_view first, std::optional<std::uint64_t> text_bytes,
                 ::cudf::size_type rows, bool nullable, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref resource)
      : type_(first.type()), rows_(rows), nullable_(nullable) {
    if (type_.id() == ::cudf::type_id::STRING) {
      if (text_bytes.has_value()) {
        // The recorded sizes may overstate the column past what the device
        // holds; the column is then assembled from its decoded bytes instead.
        try {
          allocate_text(*text_bytes, stream, resource);
        } catch (rmm::out_of_memory const&) {
          offsets_.reset();
          chars_ = rmm::device_buffer{0, stream, resource};
          mask_ = rmm::device_buffer{0, stream, resource};
        }
      }
      return;
    }
    if (!::cudf::is_fixed_width(type_))
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                        "Parquet complete read column is neither fixed-width nor text");
    // copy_range_in_place copies DECIMAL32 and DECIMAL64 values through the
    // integer of the same width; no integer type id is 16 bytes wide, so it
    // copies DECIMAL128 values as they are.
    if (::cudf::is_fixed_point(type_) && ::cudf::size_of(type_) != sizeof(__int128_t)) {
      auto const width = ::cudf::size_of(type_);
      if (width != sizeof(std::int32_t) && width != sizeof(std::int64_t))
        throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                          "Parquet complete read decimal width");
      layout_ = ::cudf::data_type{width == sizeof(std::int32_t) ? ::cudf::type_id::INT32
                                                              : ::cudf::type_id::INT64};
    } else {
      layout_ = type_;
    }
    column_ = ::cudf::make_fixed_width_column(
        type_, rows_,
        nullable_ ? ::cudf::mask_state::ALL_NULL : ::cudf::mask_state::UNALLOCATED,
        stream, resource);
  }

  [[nodiscard]] bool deferred() const noexcept {
    return type_.id() == ::cudf::type_id::STRING && !offsets_;
  }

  // Whether the column's recorded byte-array size differed from its decoded
  // bytes.
  [[nodiscard]] bool resized() const noexcept { return resized_; }

  void place(std::unique_ptr<::cudf::column> piece, ::cudf::size_type row_base,
             ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
    auto const view = piece->view();
    if (view.type() != type_ || view.offset() != 0 ||
        view.size() > rows_ - row_base || (!nullable_ && view.nullable()))
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet complete read batch column");
    if (deferred()) {
      pieces_.push_back({std::move(piece), row_base});
      return;
    }
    if (view.size() == 0) return;
    if (type_.id() == ::cudf::type_id::STRING) {
      place_text(view, row_base, stream, resource);
    } else {
      place_fixed(view, row_base, stream);
    }
    null_count_ += view.null_count();
  }

  // What place() has placed, for undoing a batch's placements.
  struct Mark final {
    ::cudf::size_type null_count{};
    std::uint64_t written{};
    std::size_t pieces{};
  };

  [[nodiscard]] Mark mark() const noexcept { return {null_count_, written_, pieces_.size()}; }

  // Undoes the placements after `mark` and releases their held batch
  // columns. Their rows are placed again by later batches, which also fill
  // the characters grown for them.
  void rollback(Mark const& mark) {
    null_count_ = mark.null_count;
    written_ = mark.written;
    pieces_.erase(pieces_.begin() + static_cast<std::ptrdiff_t>(mark.pieces), pieces_.end());
  }

  [[nodiscard]] std::unique_ptr<::cudf::column> finish(
      ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
    if (deferred()) {
      std::uint64_t bytes{};
      for (auto const& piece : pieces_) {
        if (piece.column->size() != 0)
          bytes += static_cast<std::uint64_t>(
              ::cudf::strings_column_view{piece.column->view()}.chars_size(stream));
      }
      allocate_text(bytes, stream, resource);
      for (auto& piece : pieces_) {
        auto const view = piece.column->view();
        if (view.size() != 0) place_text(view, piece.row_base, stream, resource);
        null_count_ += view.null_count();
        piece.column.reset();
      }
      pieces_.clear();
    }
    if (type_.id() == ::cudf::type_id::STRING) {
      if (written_ != chars_.size()) {
        resized_ = true;
        chars_.resize(written_, stream);
        chars_.shrink_to_fit(stream);
      }
      auto const layout = offsets_type(written_);
      if (layout != layout_) {
        // grow_text widens before the bytes pass the threshold, so only an
        // overstated size leaves offsets wider than the bytes need.
        if (layout_.id() != ::cudf::type_id::INT64)
          throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE,
                            "Parquet complete read offsets narrower than the column");
        offsets_ = ::cudf::cast(offsets_->view(), layout, stream, resource);
        layout_ = layout;
      }
      return ::cudf::make_strings_column(rows_, std::move(offsets_), std::move(chars_),
                                       null_count_, std::move(mask_));
    }
    if (nullable_) column_->set_null_count(null_count_);
    return std::move(column_);
  }

 private:
  struct Piece final {
    std::unique_ptr<::cudf::column> column;
    ::cudf::size_type row_base{};
  };

  // The offsets type a single libcudf read gives a column of `bytes` decoded
  // bytes; bytes past the threshold without large strings are refused as
  // libcudf refuses them.
  static ::cudf::data_type offsets_type(std::uint64_t bytes) {
    auto const threshold =
        static_cast<std::uint64_t>(::cudf::strings::get_offset64_threshold());
    if (bytes <= threshold) return ::cudf::data_type{::cudf::type_id::INT32};
    if (!::cudf::strings::is_large_strings_enabled())
      throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR,
                        "Parquet string column exceeds the column size limit");
    return ::cudf::data_type{::cudf::type_id::INT64};
  }

  // Allocates the column for `bytes` characters, a size hint that place_text
  // and finish correct.
  void allocate_text(std::uint64_t bytes, ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref resource) {
    auto const threshold =
        static_cast<std::uint64_t>(::cudf::strings::get_offset64_threshold());
    layout_ = ::cudf::data_type{bytes > threshold && ::cudf::strings::is_large_strings_enabled()
                                  ? ::cudf::type_id::INT64
                                  : ::cudf::type_id::INT32};
    offsets_ = ::cudf::make_numeric_column(layout_, rows_ + 1,
                                         ::cudf::mask_state::UNALLOCATED, stream,
                                         resource);
    chars_ = rmm::device_buffer{bytes, stream, resource};
    mask_ = ::cudf::create_null_mask(
        rows_, nullable_ ? ::cudf::mask_state::ALL_NULL : ::cudf::mask_state::UNALLOCATED,
        stream, resource);
  }

  // Makes room for `bytes` characters in total, and widens the offsets
  // [0, row_base] already placed to `layout`, offsets_type(bytes).
  void grow_text(std::uint64_t bytes, ::cudf::data_type layout, ::cudf::size_type row_base,
                 ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
    resized_ = true;
    if (layout != layout_) {
      auto widened = ::cudf::make_numeric_column(layout, rows_ + 1,
                                               ::cudf::mask_state::UNALLOCATED, stream,
                                               resource);
      if (row_base != 0) {
        auto const placed = ::cudf::cast(
            ::cudf::column_view{layout_, row_base + 1, offsets_->view().head(), nullptr, 0},
            layout, stream, resource);
        copy_device(widened->mutable_view().head(), placed->view().head(),
                    static_cast<std::size_t>(row_base + 1) *
                        static_cast<std::size_t>(::cudf::size_of(layout)),
                    stream, "widen Parquet complete read offsets");
      }
      offsets_ = std::move(widened);
      layout_ = layout;
    }
    chars_.resize(bytes, stream);
  }

  void place_fixed(::cudf::column_view piece, ::cudf::size_type row_base,
                   ::cuda::stream_ref stream) {
    auto const width = static_cast<std::size_t>(::cudf::size_of(type_));
    auto target = column_->mutable_view();
    if (!nullable_) {
      copy_device(static_cast<char*>(target.head()) +
                      static_cast<std::size_t>(row_base) * width,
                  piece.head(), static_cast<std::size_t>(piece.size()) * width,
                  stream, "copy Parquet complete read column");
      return;
    }
    auto layout_target = ::cudf::bit_cast(target, layout_);
    ::cudf::copy_range_in_place(::cudf::bit_cast(piece, layout_), layout_target, 0,
                              piece.size(), row_base, stream);
  }

  // Offsets are rebased by the bytes already written; validity bits are
  // placed by copy_range_in_place over a view of the rebased offsets that
  // carries the piece's mask, which writes zero offsets under NULL rows, so
  // the plain copy after it writes every offset.
  void place_text(::cudf::column_view piece, ::cudf::size_type row_base,
                  ::cuda::stream_ref stream, rmm::device_async_resource_ref resource) {
    ::cudf::strings_column_view const text{piece};
    auto const bytes = static_cast<std::uint64_t>(text.chars_size(stream));
    auto const total = written_ + bytes;
    auto const layout = offsets_type(total);
    if (total > chars_.size()) grow_text(total, layout, row_base, stream, resource);
    copy_device(static_cast<char*>(chars_.data()) + written_, text.chars_begin(stream),
                bytes, stream, "copy Parquet complete read characters");
    ::cudf::numeric_scalar<std::int64_t> const base{static_cast<std::int64_t>(written_),
                                                  true, stream, resource};
    auto const rebased = ::cudf::binary_operation(
        text.offsets(), base, ::cudf::binary_operator::ADD, layout_, stream, resource);
    auto* const offsets = static_cast<char*>(offsets_->mutable_view().head());
    if (nullable_) {
      ::cudf::column_view const source{layout_, piece.size(), rebased->view().head(),
                                     piece.null_mask(), piece.null_count()};
      ::cudf::mutable_column_view target{
          layout_, rows_, offsets, static_cast<::cudf::bitmask_type*>(mask_.data()), 0};
      ::cudf::copy_range_in_place(source, target, 0, piece.size(), row_base, stream);
    }
    auto const width = static_cast<std::size_t>(::cudf::size_of(layout_));
    copy_device(offsets + static_cast<std::size_t>(row_base) * width,
                rebased->view().head(),
                (static_cast<std::size_t>(piece.size()) + 1) * width, stream,
                "copy Parquet complete read offsets");
    written_ += bytes;
  }

  ::cudf::data_type type_;
  ::cudf::data_type layout_{};
  ::cudf::size_type rows_{};
  bool nullable_{};
  ::cudf::size_type null_count_{};
  std::unique_ptr<::cudf::column> column_;
  std::unique_ptr<::cudf::column> offsets_;
  rmm::device_buffer chars_;
  decltype(::cudf::create_null_mask(0, ::cudf::mask_state::UNALLOCATED)) mask_;
  std::uint64_t written_{};
  bool resized_{};
  std::vector<Piece> pieces_;
};

std::vector<std::string> projected_names(ProjectedReadRequest const& request) {
  std::vector<std::string> names;
  for (auto const& name : request.projection.columns) names.emplace_back(name);
  return names;
}

}

::cudf::io::table_with_metadata read_complete(
    cugeo_geometry_cudf_parquet_source const& source, ProjectedReadRequest const& request,
    std::span<std::size_t const> files, NativeContextState& native,
    ::cuda::stream_ref stream) {
  auto const start = std::chrono::steady_clock::now();
  auto const resource = native.input_resource();
  auto const plan = request.projection.columns.empty()
                        ? ReadPlan{}
                        : plan_groups(source, request, files);
  auto const names = projected_names(request);
  auto const read_whole = [&] {
    if (!names.empty()) read_ahead_files(source, names, files);
    auto read = read_projected(source, projected_options(names, request.read_decimal64),
                               files, stream, resource);
    finish_projected_table(read, request, native, stream,
                           source.context()->memory_resource());
    return read;
  };
  ::cudf::io::table_with_metadata result;
  std::uint64_t batches{1};
  std::uint64_t refused{};
  std::size_t deferred{};
  std::size_t resized{};
  std::span<Group const> const groups{plan.groups};
  if (groups.size() <= 1) {
    result = read_whole();
  } else {
    std::uint64_t rows{};
    std::uint64_t bytes{};
    for (auto const& group : groups) {
      rows += group.rows;
      bytes = saturating_add(bytes, group.bytes);
    }
    if (rows > static_cast<std::uint64_t>(std::numeric_limits<::cudf::size_type>::max()))
      throw StatusError(CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
                        "complete Parquet read exceeds the libcudf row limit");
    auto const total_rows = static_cast<::cudf::size_type>(rows);
    std::vector<ColumnAssembly> columns;
    ::cudf::size_type row_base{};
    auto const& footers = source.dataset().footers;
    batches = 0;
    auto ceiling = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t admitted{};
    std::vector<ColumnAssembly::Mark> marks;
    auto const application = native.application_device_allocator();
    auto const eighth = plan.output_bytes / kResidentBatches +
                        (plan.output_bytes % kResidentBatches != 0 ? 1 : 0);
    for (std::size_t first = 0; first < groups.size();) {
      auto const available =
          application ? std::numeric_limits<std::uint64_t>::max() : native.available_device_bytes();
      auto last = groups.size();
      auto estimate = bytes;
      if (application || first != 0 || bytes > std::min(available, ceiling)) {
        auto const reserve = columns.empty() ? plan.output_bytes : 0;
        last = first + 1;
        estimate = groups[first].bytes;
        auto output = groups[first].output;
        for (; last < groups.size(); ++last) {
          auto const sum = saturating_add(estimate, groups[last].bytes);
          if (sum > ceiling ||
              (application ? saturating_add(output, groups[last].output) > eighth
                           : saturating_add(reserve, sum) > available))
            break;
          estimate = sum;
          output = saturating_add(output, groups[last].output);
        }
      }
      auto const whole = first == 0 && last == groups.size();
      auto batch = batch_of(groups.subspan(first, last - first));
      std::optional<::cudf::io::table_with_metadata> read;
      marks.clear();
      for (auto const& column : columns) marks.push_back(column.mark());
      try {
        if (whole) {
          read = read_whole();
        } else {
          // This batch and a next one of as many row groups; a batch read
          // ahead before is in the page cache already, and advising it again
          // costs only the lookups.
          if (read_ahead_enabled(source)) {
            std::vector<FileExtent> ahead;
            append_column_chunk_extents(ahead, footers, batch.files, batch.row_groups, names);
            auto const next = batch_of(groups.subspan(
                last, std::min(last - first, groups.size() - last)));
            append_column_chunk_extents(ahead, footers, next.files, next.row_groups, names);
            request_read_ahead(source, std::move(ahead));
          }
          read = read_projected(
              source,
              projected_options(names, request.read_decimal64, std::move(batch.row_groups)),
              batch.files, stream, resource);
          if (!read->tbl ||
              static_cast<std::uint64_t>(read->tbl->num_rows()) != batch.rows ||
              static_cast<std::size_t>(read->tbl->num_columns()) != names.size())
            throw StatusError(CUGEO_GEOMETRY_CUDF_IO_ERROR, "Parquet complete read batch");
          finish_projected_table(*read, request, native, stream,
                                 source.context()->memory_resource());
          auto pieces = read->tbl->release();
          if (columns.empty()) {
            columns.reserve(pieces.size());
            for (std::size_t column = 0; column < pieces.size(); ++column)
              columns.emplace_back(
                  pieces[column]->view(), plan.text_bytes[column], total_rows,
                  request.available.at(request.projection.columns[column])->nullable, stream,
                  resource);
            result.metadata = std::move(read->metadata);
          }
          for (std::size_t column = 0; column < pieces.size(); ++column)
            columns[column].place(std::move(pieces[column]), row_base, stream, resource);
        }
      } catch (...) {
        if (last - first > 1 && device_memory_refused()) {
          if (marks.empty()) columns.clear();
          for (std::size_t column = 0; column < marks.size(); ++column)
            columns[column].rollback(marks[column]);
          ceiling = std::max(admitted < estimate ? admitted : 0, estimate / 2);
          admitted = 0;
          ++refused;
          continue;
        }
        throw;
      }
      ++batches;
      admitted = std::max(admitted, estimate);
      ceiling = std::max(ceiling, estimate);
      if (whole) {
        result = std::move(*read);
        break;
      }
      row_base += static_cast<::cudf::size_type>(batch.rows);
      first = last;
    }
    if (!columns.empty()) {
      std::vector<std::unique_ptr<::cudf::column>> output;
      output.reserve(columns.size());
      for (auto& column : columns) {
        if (column.deferred()) ++deferred;
        output.push_back(column.finish(stream, resource));
        if (column.resized()) ++resized;
      }
      result.tbl = std::make_unique<::cudf::table>(std::move(output));
    }
  }
  if (query_profile_enabled()) {
    std::fprintf(
        stderr,
        "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"parquet_complete_read\","
        "\"rows\":%llu,\"batches\":%llu,\"refused_batches\":%llu,"
        "\"deferred_text_columns\":%llu,"
        "\"resized_text_columns\":%llu,\"output_bytes\":%llu,"
        "\"context_peak_bytes\":%llu,\"elapsed_ms\":%.3f}\n",
        static_cast<unsigned long long>(result.tbl ? result.tbl->num_rows() : 0),
        static_cast<unsigned long long>(batches),
        static_cast<unsigned long long>(refused),
        static_cast<unsigned long long>(deferred),
        static_cast<unsigned long long>(resized),
        static_cast<unsigned long long>(result.tbl ? result.tbl->alloc_size() : 0),
        static_cast<unsigned long long>(native.device_memory().peak_bytes()),
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start)
            .count());
  }
  return result;
}

}
