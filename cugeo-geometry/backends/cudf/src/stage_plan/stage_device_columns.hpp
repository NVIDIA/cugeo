// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Avoid host scalar-validity reads here: each synchronizes a page.

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/types.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// Numeric labels for validated geometry rows. NULL rows write zero without
// reading their label; a null labels span broadcasts uniform. No synchronization.
[[nodiscard]] std::unique_ptr<::cudf::column> geometry_labels(
    std::uint8_t const* states,std::int32_t const* labels,std::int32_t uniform,
    ::cudf::size_type rows,::cuda::stream_ref stream,rmm::device_async_resource_ref mr);

// Per geometry row, whether its state is not CUGEO_GEOMETRY_CUDA_NULL (BOOL8, no NULLs). No
// synchronization.
[[nodiscard]] std::unique_ptr<::cudf::column> non_null_rows(
    std::uint8_t const* states, ::cudf::size_type rows, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// `rows` copies of `value` as a non-null column of `type`: an integer or
// floating type of 1, 2, 4 or 8 bytes, `value` being its bit pattern
// truncated to that width (0 is 0.0), or BOOL8 with `value` 0 or 1.
[[nodiscard]] std::unique_ptr<::cudf::column> constant_column(::cudf::data_type type,
                                                            std::uint64_t value,
                                                            ::cudf::size_type rows,
                                                            ::cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr);

// `rows` NULL text rows: zero-length strings under an all-NULL mask, built
// on the device only.
[[nodiscard]] std::unique_ptr<::cudf::column> null_text_column(::cudf::size_type rows,
                                                             ::cuda::stream_ref stream,
                                                             rmm::device_async_resource_ref mr);

// `rows` copies of `value`, whose validity the caller knows (`valid`): an
// all-NULL column when it is invalid (fixed-width with a zero payload, or
// text with zero-length strings), else a non-null copy of the scalar's
// device value, read on the device only. Null for a valid scalar that is
// neither fixed-width nor text, or text past 2^31 - 1 bytes in all (the
// caller then uses ::cudf::make_column_from_scalar).
[[nodiscard]] std::unique_ptr<::cudf::column> broadcast_scalar(::cudf::scalar const& value,
                                                             bool valid, ::cudf::size_type rows,
                                                             ::cuda::stream_ref stream,
                                                             rmm::device_async_resource_ref mr);

// A zero-offset copy of `view` allocated from `mr` on `stream`, with its
// type, size, null count, validity and the values of its valid rows. A
// nullable fixed-width view is read only at its valid rows' values and the
// bytes of its logical validity bits, and every byte of the copy is written,
// mask padding included, without a host synchronization; the values under
// NULL rows are unspecified. Every other view is copied by ::cudf::column.
[[nodiscard]] std::unique_ptr<::cudf::column> copy_column(::cudf::column_view view,
                                                        ::cuda::stream_ref stream,
                                                        rmm::device_async_resource_ref mr);

// ids[i] - base (UINT64 ids, non-null) as `type` (UINT64, or INT32 when every
// difference fits).
[[nodiscard]] std::unique_ptr<::cudf::column> offset_ids(::cudf::column_view ids, std::uint64_t base,
                                                       ::cudf::data_type type,
                                                       ::cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr);

// For each non-null UINT64 needle, its first insertion position in ascending
// non-null UINT64 ids, as non-null UINT64. Duplicates and missing needles are
// allowed. Every byte is written on stream; no host synchronization.
[[nodiscard]] std::unique_ptr<::cudf::column> lower_bound_ids(::cudf::column_view ids,
                                                            ::cudf::column_view needles,
                                                            ::cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr);

// positions[i] + delta (INT32, non-null).
[[nodiscard]] std::unique_ptr<::cudf::column> shift_positions(::cudf::column_view positions,
                                                            std::int32_t delta,
                                                            ::cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr);

// Positions [first, first + rows) of the outer-major product of `outer_rows`
// by `inner_rows` rows, as non-null INT32 row pairs: position k is
// (k / inner_rows, k % inner_rows). Every byte is written on `stream`; no
// host synchronization. Throws StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) when
// `inner_rows` is not positive or the positions leave the product.
struct ProductRowPairs final {
  std::unique_ptr<::cudf::column> outer;
  std::unique_ptr<::cudf::column> inner;
};
[[nodiscard]] ProductRowPairs product_row_pairs(std::uint64_t first, ::cudf::size_type rows,
                                                ::cudf::size_type outer_rows,
                                                ::cudf::size_type inner_rows,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr);

// The flags of `count` rows, all 0: whole 4-byte words, cleared on `stream`,
// for flag_row (stage_row_flags.cuh). Throws StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE)
// when `count` is negative.
[[nodiscard]] rmm::device_buffer cleared_row_flags(::cudf::size_type count,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr);

// `flags`, a cleared_row_flags buffer of `count` rows, as a BOOL8 column of
// `count` rows, non-null.
[[nodiscard]] std::unique_ptr<::cudf::column> row_flag_column(rmm::device_buffer flags,
                                                            ::cudf::size_type count);

// BOOL8, `count` rows, non-null: 1 at each row a non-null entry of `rows`
// (INT32, in any order, repeats allowed) names, 0 at every other row; an
// entry outside [0, count) flags nothing. Every byte is written on `stream`;
// no host synchronization. Throws StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) when
// `rows` is not INT32 or `count` is negative.
[[nodiscard]] std::unique_ptr<::cudf::column> row_flags(::cudf::column_view rows,
                                                      ::cudf::size_type count,
                                                      ::cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref mr);

// Bit i is set when BOOL8 `values` row i is non-NULL and true. Returns the
// owning mask on `stream` and the number of unset logical bits; allocation
// padding is unspecified. One host synchronization reads the count (none
// for an empty column, and none when the caller passes `set_bits`, the
// number of rows it already knows are set). Allocations use `mr`. Throws
// StatusError (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) for another input type.
[[nodiscard]] std::pair<rmm::device_buffer, ::cudf::size_type> boolean_mask(
    ::cudf::column_view values, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr,
    std::optional<::cudf::size_type> set_bits = std::nullopt);

// UINT8, one non-null row per row of BOOL8 `values`: `if_true` where it is
// TRUE, `if_false` where FALSE, 0 where it is NULL or the same row of
// `present` (non-null BOOL8, same size; absent when null) is FALSE. No host
// synchronization. Throws StatusError (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) for another
// type or size.
[[nodiscard]] std::unique_ptr<::cudf::column> boolean_codes(
    ::cudf::column_view values, ::cudf::column_view const* present, std::uint8_t if_false,
    std::uint8_t if_true, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

// The AND of two null masks of `rows` bits at offset 0 (a null pointer is all
// valid), with its count of valid bits written to `valid_count` (a device
// word) rather than read back, so the caller can read it with its other
// results.
[[nodiscard]] rmm::device_buffer and_null_masks(::cudf::bitmask_type const* left,
                                                ::cudf::bitmask_type const* right,
                                                ::cudf::size_type rows, std::uint32_t* valid_count,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr);

// The ascending distinct values of non-null UINT64 `ids` (one host
// synchronization: the count).
[[nodiscard]] std::unique_ptr<::cudf::column> sorted_distinct_ids(::cudf::column_view ids,
                                                                ::cuda::stream_ref stream,
                                                                rmm::device_async_resource_ref mr);

// The positions (INT32) of the rows of non-null INT32 `labels` whose label is
// in [0, groups), ordered stably by label, and UINT64 `offsets` (groups + 1):
// each label's first position, the kept count last. Rows of another label
// (such as ::cudf::JoinNoMatch) are left out. One host synchronization reads
// the kept count.
struct LabelOrder final {
  std::unique_ptr<::cudf::column> rows;
  std::unique_ptr<::cudf::column> offsets;
};
[[nodiscard]] LabelOrder label_order(::cudf::column_view labels, ::cudf::size_type groups,
                                     ::cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr);

// The positions (INT32, ascending) of the rows of BOOL8 `condition` that are
// valid and TRUE (cub::DeviceSelect::Flagged), allocated at the kept count,
// which one host synchronization reads first.
[[nodiscard]] std::unique_ptr<::cudf::column> true_positions(::cudf::column_view condition,
                                                             ::cuda::stream_ref stream,
                                                             rmm::device_async_resource_ref mr);

// The least and greatest counted value of an INT32 column, when it has one.
struct Int32Range final {
  std::int32_t low{};
  std::int32_t high{};
};
// An INT32 column whose valid rows count, restricted, when `present` is set,
// to the rows it marks (BOOL8 without NULLs, the size of `values`).
struct Int32Rows final {
  ::cudf::column_view values;
  std::optional<::cudf::column_view> present;
};
// The Int32Range of each of `columns`, reduced on `stream` and read back with
// one host synchronization for all of them. A wrong type or size raises
// CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE before any reduction runs.
[[nodiscard]] std::vector<std::optional<Int32Range>> int32_ranges(
    std::span<Int32Rows const> columns, ::cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

// The largest of `count` (> 0) device bytes, read back with one host
// synchronization (no scalar: its validity and value would be two more).
[[nodiscard]] std::uint8_t max_byte(std::uint8_t const* values, std::size_t count,
                                    ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

// The most bytes one of `rows` (> 0) rows spans between its INT64 `offsets`
// (rows + 1 of them, nondecreasing), read back with one host synchronization.
[[nodiscard]] std::uint64_t longest_row_bytes(std::int64_t const* offsets, std::size_t rows,
                                              ::cuda::stream_ref stream,
                                              rmm::device_async_resource_ref mr);

// The first of `count` rows whose state byte is not NULL (0) and whose family
// byte is not `family`, or `count` when there is none; one host
// synchronization.
[[nodiscard]] std::uint64_t first_present_family_other_than(
    std::uint8_t const* states, std::uint8_t const* families, std::size_t count,
    std::uint8_t family, ::cuda::stream_ref stream, rmm::device_async_resource_ref mr);

// Parts of (UINT64 ids, UINT32 sources, UINT64 rows), non-null, each part's
// ids ascending: merged by id, keeping the first row of each id (an earlier
// part's first). One host synchronization: the count.
struct KeyedPart final {
  ::cudf::column_view ids;
  ::cudf::column_view sources;
  ::cudf::column_view rows;
};
struct DistinctKeyed final {
  std::unique_ptr<::cudf::column> ids;
  std::unique_ptr<::cudf::column> sources;
  std::unique_ptr<::cudf::column> rows;
};
[[nodiscard]] DistinctKeyed merge_first_of_each_id(std::vector<KeyedPart> const& parts,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr);

}
