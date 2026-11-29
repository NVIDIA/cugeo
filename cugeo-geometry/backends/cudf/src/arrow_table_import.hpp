// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <vector>

struct ArrowSchema;
struct ArrowArray;
struct ArrowDeviceArray;

namespace cugeo::geometry::cudf::detail {
class NativeContextState;
class NativeTableState;
struct SourceTableMetadata;
struct GeometryOccurrenceMap final {
  NativeTableState* state;
  SourceTableMetadata const* source;
  NativeContextState* native;
  ArrowDeviceArray const* device;
};
// Admits immutable Arrow CUDA occurrence records against a registered source.
// No device work. An absent ordinal admits every geometry column.
[[nodiscard]] GeometryOccurrenceMap validate_geometry_occurrence_map(
    cugeo_geometry_cudf_table*, cugeo_geometry_cudf_table_info const*, void const*, void const*,
    std::optional<std::uint64_t> ordinal = std::nullopt);
// Blocking bounds check of an admitted immutable device map. UINT64_MAX is
// missing; every other position must be below source_rows. No geometry access
// or host map copy. Caller retains the map through stream retirement on error.
[[nodiscard]] bool geometry_occurrence_rows_in_range(
    std::uint64_t const* rows, std::uint64_t count, std::uint64_t source_rows,
    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);
// Native fields of one device batch normalized by the Arrow source import
// owner into owned private EWKB, in field order. Names are unique and fields
// share a row count. Buffers are borrowed until this blocking call returns,
// on failure too; writes precede the call on the context stream. The host
// resource owns the result container and outlives it.
[[nodiscard]] std::pmr::vector<std::unique_ptr<::cudf::column>> normalize_geoarrow_device_columns(
    NativeContextState&, std::span<ArrowSchema* const>, std::span<ArrowArray* const>,
    std::pmr::memory_resource*);
}

#ifdef __CUDACC__
#define CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_HD __host__ __device__
#else
#define CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_HD
#endif

namespace cugeo::geometry::cudf::detail::arrow_import {

// The word a row-reporting reduction leaves when no row reports.
inline constexpr std::int64_t kNoRow = std::numeric_limits<std::int64_t>::max();

// Whether elements [first, first + count) lie within an Arrow array of
// `length` elements at `offset`, with every element position up to
// offset + first + count, times 8 bytes and, when fixed_size > 0, times
// fixed_size child elements, representable in Int64.
[[nodiscard]] CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_HD constexpr bool window_fits(std::int64_t offset,
                                                              std::int64_t length,
                                                              std::int64_t first,
                                                              std::int64_t count,
                                                              std::int64_t fixed_size) noexcept {
  if (offset < 0 || length < 0 || first < 0 || count < 0 || first > length - count) return false;
  if (first + count > INT64_MAX / 8 - 1 - offset) return false;
  return fixed_size <= 0 || offset + first + count <= INT64_MAX / fixed_size;
}

// Arrow binary/string views: 16-byte records, a sliced LSB0 validity bitmap,
// discontiguous variadic buffers and their Int64 byte lengths. The pointer
// table and lengths live in the same memory domain as the records.
struct BinaryViews final {
  std::uint8_t const* records{};
  std::uint8_t const* validity{};
  std::uint64_t validity_bit{};
  void const* const* buffers{};
  void const* sizes{};
  std::int64_t buffer_count{};
};
struct ViewValue final {
  std::uint8_t const* data{};
  std::int64_t size{};
  bool valid{};
};
// A present row's bytes, a NULL row as {nullptr, 0, true}, or valid=false
// for a negative length, invalid buffer index or out-of-bounds byte span.
// Never reads a NULL row's record or payload. Reads unaligned records/sizes.
[[nodiscard]] CUGEO_GEOMETRY_CUDF_ARROW_IMPORT_HD inline ViewValue read_view(BinaryViews source,
                                                               std::int64_t row) noexcept {
  auto const bit = source.validity_bit + static_cast<std::uint64_t>(row);
  if (source.validity && ((source.validity[bit / 8] >> (bit % 8)) & 1) == 0)
    return {nullptr, 0, true};
  if (!source.records) return {};
  auto const* record = source.records + row * 16;
  std::int32_t size{};
  memcpy(&size, record, 4);
  if (size < 0) return {};
  if (size <= 12) return {record + 4, size, true};
  std::int32_t index{}, offset{};
  memcpy(&index, record + 8, 4);
  memcpy(&offset, record + 12, 4);
  if (index < 0 || index >= source.buffer_count || offset < 0 || !source.sizes || !source.buffers)
    return {};
  std::int64_t bytes{};
  memcpy(&bytes, static_cast<std::uint8_t const*>(source.sizes) + std::int64_t{index} * 8, 8);
  if (bytes < std::int64_t{offset} + size || !source.buffers[index]) return {};
  return {static_cast<std::uint8_t const*>(source.buffers[index]) + offset, size, true};
}

// Builds rows+1 Int64 exclusive byte offsets, writes their final value to
// total and the first malformed present row (or kNoRow) to failure. Reads
// records and lengths, never payload bytes. All pointers are device memory.
// Enqueued on stream; source remains live through the following copy_views.
void view_offsets(BinaryViews source, ::cudf::size_type rows, std::int64_t* offsets,
                   std::int64_t* total, std::int64_t* failure, ::cuda::stream_ref stream,
                   rmm::device_async_resource_ref resource);
// Copies every present row's bytes into output at its scanned Int64 offset.
// The caller checked view_offsets' failure before enqueueing this copy.
void copy_views(BinaryViews source, ::cudf::size_type rows, std::int64_t const* offsets,
                 std::uint8_t* output, ::cuda::stream_ref stream);

// The words of one node's record for derive_windows. Elements count from the
// array's logical start (its offset applied).
namespace window {
// The parent's record index; -1 at the root.
inline constexpr std::size_t kParent = 0;
// Bytes per offset of a list node (4 or 8); 0 for any other node.
inline constexpr std::size_t kWidth = 1;
// The size of a fixed-size list node; 0 for any other node.
inline constexpr std::size_t kFixedSize = 2;
// The address of a list node's offsets buffer.
inline constexpr std::size_t kOffsets = 3;
// The node array's offset and length.
inline constexpr std::size_t kOffset = 4;
inline constexpr std::size_t kLength = 5;
// The node's window: its first element and element count. Written by the
// caller at the root and by derive_windows below it.
inline constexpr std::size_t kFirst = 6;
inline constexpr std::size_t kCount = 7;
// 1 when derive_windows found the window within the node (window_fits),
// else 0.
inline constexpr std::size_t kUsable = 8;
inline constexpr std::size_t kWords = 9;
}

// Bits [bit_offset, bit_offset + rows) of an Arrow LSB0 bitmap as a libcudf
// mask of `rows` bits starting at bit 0, padded to the libcudf allocation
// size; its count of zero bits is written to the device word `null_count`
// (rows > 0). Reads only the bytes the rows cover. Enqueued on stream.
[[nodiscard]] rmm::device_buffer copy_validity(std::uint8_t const* bits, std::uint64_t bit_offset,
                                               ::cudf::size_type rows, std::int64_t* null_count,
                                               ::cuda::stream_ref stream,
                                               rmm::device_async_resource_ref resource);

// Bits [bit_offset, bit_offset + count) of an Arrow LSB0 bitmap as an Arrow
// bitmap of (count + 7) / 8 bytes starting at bit 0, the bits past count
// clear. Reads only the bytes the bits cover. Enqueued on stream.
[[nodiscard]] rmm::device_buffer shift_bits(std::uint8_t const* bits, std::uint64_t bit_offset,
                                            std::int64_t count, ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref resource);
// Bits [bit_offset, bit_offset + rows) of an Arrow LSB0 bitmap as one byte
// (0 or 1) per row. Enqueued on stream.
[[nodiscard]] rmm::device_buffer unpack_booleans(std::uint8_t const* bits,
                                                 std::uint64_t bit_offset, ::cudf::size_type rows,
                                                 ::cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref resource);
// Writes to the device word `null_count` the count of clear bits [bit_offset,
// bit_offset + rows) of a libcudf mask (rows > 0). Reads only the mask words
// those bits lie in. Enqueued on stream.
void count_nulls(::cudf::bitmask_type const* mask, ::cudf::size_type bit_offset, ::cudf::size_type rows,
                 std::int64_t* null_count, ::cuda::stream_ref stream,
                 rmm::device_async_resource_ref resource);
// Writes to the device word `count` how many of bytes[0, rows) equal `value`
// (rows > 0). Enqueued on stream.
void count_equal_bytes(std::uint8_t const* bytes, ::cudf::size_type rows, std::uint8_t value,
                       std::int64_t* count, ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref resource);

// NULL count in the low 32 bits, NONEMPTY MultiPolygon count in the high 32
// bits of output. States and families span rows > 0 (at most INT32_MAX).
// Enqueued on stream; no host read or wait.
void mixed_geometry_facts(std::uint8_t const* states, std::uint8_t const* families,
    ::cudf::size_type rows, std::int64_t* output, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref resource);

// Whether offsets of `width` bytes at `offsets` start on a multiple of their
// width, as libcudf's typed reads of a column's offsets need.
[[nodiscard]] inline bool offsets_aligned(void const* offsets, int width) noexcept {
  return reinterpret_cast<std::uintptr_t>(offsets) % static_cast<std::uintptr_t>(width) == 0;
}

// Of rows + 1 (rows > 0) offsets of `width` (4 or 8) bytes at any byte
// alignment, writes to the device words extent[0] the first, extent[1] the
// last and extent[2] the first row i whose offset i + 1 is below offset i, 0
// when the first offset is negative, or kNoRow. Enqueued on stream.
void offsets_extent(void const* offsets, int width, ::cudf::size_type rows, std::int64_t* extent,
                    ::cuda::stream_ref stream, rmm::device_async_resource_ref resource);

// Derives in place the windows of `nodes` records of an Arrow array tree in
// device memory (words in `window`), in preorder, each node's from its
// parent's. A list's child window is the range its window's two end offsets
// address: first is the first offset; count is the difference of the two, or
// -1 when the second is smaller; a negative first offset leaves count 0. A
// fixed-size list's child window is its window times the list size; a
// struct's child window is its window. A node is usable when its parent is
// (the root has none) and window_fits holds for its window and fixed size.
// Children of a node that is not usable are not usable, and their windows
// are unspecified. Of the arrays it reads only the two end offsets of each
// usable list's window of one or more elements, at any byte alignment; a
// null offsets buffer there leaves the list's child not usable. A dependent
// chain on one device thread; enqueued on stream.
void derive_windows(std::int64_t* records, std::int64_t nodes, ::cuda::stream_ref stream);

// rows + 1 offsets of `width` bytes minus `first`, as Int32 (`narrow`) or
// Int64. `offsets` is device-accessible at any byte alignment. The caller has
// checked the extent. Enqueued on stream.
[[nodiscard]] rmm::device_buffer rebase_offsets(void const* offsets, int width,
                                                std::int64_t rows, std::int64_t first,
                                                bool narrow, ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref resource);

// rows two's-complement integers of `width` bytes (4, 8, 16 or 32,
// little-endian, width != output_width) as integers of `output_width` bytes
// (8 or 16) into output. Rows clear in `mask` (when given) are written as 0
// and never reported. Writes to the device word `failure` the first other
// row whose value does not fit output_width bytes, or kNoRow (rows > 0).
// Enqueued on stream.
void resize_integers(void const* values, int width, ::cudf::size_type rows,
                     ::cudf::bitmask_type const* mask, void* output, int output_width,
                     std::int64_t* failure, ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref resource);

// rows Int64 values times 1000 into output. Writes to the device word
// `failure` the first row whose product overflows Int64, or kNoRow
// (rows > 0). Rows clear in `mask` (when given) are written but never
// reported. Enqueued on stream.
void scale_by_thousand(std::int64_t const* values, ::cudf::size_type rows,
                       ::cudf::bitmask_type const* mask, std::int64_t* output,
                       std::int64_t* failure, ::cuda::stream_ref stream,
                       rmm::device_async_resource_ref resource);

// Writes to the device word `found` the first present row of a binary column
// (offsets of `width` bytes, rows + 1 of them, addressing chars) whose EWKB
// header carries an SRID other than 0 and `srid`, packed as row << 32 | SRID,
// or kNoRow; srid_conflict decodes it. Rows too short for an SRID or without
// the EWKB SRID flag carry none. rows > 0. Enqueued on stream.
void scan_srid_conflicts(std::uint8_t const* chars, void const* offsets, int width,
                         ::cudf::size_type rows, ::cudf::bitmask_type const* mask, std::int32_t srid,
                         std::int64_t* found, ::cuda::stream_ref stream,
                         rmm::device_async_resource_ref resource);

// One device span copy_spans copies: at most `bytes` bytes from `source` to
// `target`, and, when `written` is not null, as many as the device word
// *written holds when the copy runs.
struct CopySpan final {
  void const* source{};
  void* target{};
  std::uint64_t bytes{};
  std::uint64_t const* written{};
};
inline constexpr std::size_t kMaxCopySpans = 4;

// Copies each of `spans` (at most kMaxCopySpans), or nothing when the device
// word *gate is nonzero when the copy runs. Enqueued on stream.
void copy_spans(std::span<CopySpan const> spans, std::uint64_t const* gate, ::cuda::stream_ref stream);

struct SridConflict final {
  ::cudf::size_type row{};
  std::int32_t srid{};
};
// The conflict a scan_srid_conflicts word names; nullopt for kNoRow.
[[nodiscard]] std::optional<SridConflict> srid_conflict(std::int64_t found) noexcept;

// A normalized column of one batch: a fixed-width or STRING view whose null
// count is known; a STRING view's first offset is zero and its offsets
// address its first chars_bytes chars.
struct Piece final {
  ::cudf::column_view view;
  std::int64_t chars_bytes{};
};

// The rows of `pieces`, in order, as one owned column of `type` copied from
// them, with every size known on the host: no read and no wait. A STRING
// column gets offsets of text_offsets_width, and one zero offset when it has
// no rows; a column gets a mask only when a piece has nulls. The caller has
// checked that the rows fit size_type. Enqueued on stream; the pieces' memory
// may be freed in stream order on stream, or once the stream has reached the
// copies.
[[nodiscard]] std::unique_ptr<::cudf::column> assemble(::cudf::data_type type,
                                                     std::span<Piece const> pieces,
                                                     ::cuda::stream_ref stream,
                                                     rmm::device_async_resource_ref resource);

}
