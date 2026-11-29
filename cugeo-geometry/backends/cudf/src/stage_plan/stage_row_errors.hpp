// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared row-error capture, positional propagation and demand. Kernels mark
// errors in an evaluation sink. Computed columns retain names and owned
// witnesses; membership errors remain attached to unresolved rows. Consumers
// raise required errors without replacing their rows with successful rows.

#include "api_boundary.hpp"
#include "stage_plan/stage_qual_order.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

inline constexpr int kRowErrorNameShift = 32;

// Whether `error` has a row-error status or identifies an admitted malformed
// record's rejection. Source, capability and resource failures are separate.
[[nodiscard]] bool is_row_error(StatusError const& error) noexcept;

// A required error retained by a join until its enclosing demand resolves.
class RowErrorScope final {
 public:
  // Holds `error`, a row error (is_row_error) raised below the LIMIT, unless
  // an earlier one is held.
  void record(StatusError const& error);
  // Passes a required error outward or raises it. Row counts never erase it.
  void decide(RowErrorScope* outer);
  [[nodiscard]] bool pending() const noexcept { return first_.has_value(); }

 private:
  std::optional<StatusError> first_;
};

// The rows a Read keeps though its field's decode rejected them
// (GeometryColumn::rejected): the ids among `row_ids` (the Read's, UINT64)
// where `rejected` (UINT8, one per row) is nonzero, and their error marked as
// a row rejection with CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED. Uniform masks and
// typed WKB keep the decode's status and message. Binary WKB classifies each
// record mark; native status marks retain their individual codes with the
// common source diagnostic. Unknown tags/codes fail INVALID_ARGUMENT.
// present is the validated nonzero mark set from rejection_marks.
[[nodiscard]] std::shared_ptr<RejectedRows const> rejected_rows(Env& env,
                                                                ::cudf::column_view row_ids,
                                                                ::cudf::column_view rejected,
                                                                StatusError error,
                                                                cugeo_geometry_cudf_rejection_encoding encoding,
                                                                bool binary, std::uint32_t present);

struct RejectionField final {
  ::cudf::column_view marks;
  cugeo_geometry_cudf_rejection_encoding encoding;
};
// Queues the bound nonuniform fields' domain/presence scans, followed by one
// feedback download/wait for the Read batch. An empty span performs no work.
// Unknown tags or marks fail INVALID_ARGUMENT before row-error absorption.
[[nodiscard]] std::vector<std::uint32_t> rejection_marks(Env& env, std::span<RejectionField const> fields);

// The fields of `relation` carrying scalar or geometry errors, holding
// GeometryCollection rows, and their observed geometry labels, as the
// row-error classification reads them (stage_qual_order.hpp). Bound to `env`
// and `relation`, which outlive each use.
[[nodiscard]] FieldFacts field_facts(Env& env, Frame const& relation) noexcept;

// The selected rows of `relation` (BOOL8 mask, no NULLs), retaining only
// fields read by `expression` and operands needed to replay active metric
// slots. Field ordinals, row identity, lineage, cached metrics and required
// field/membership errors keep their row alignment; unread fields are empty.
[[nodiscard]] Frame filter_expression_rows(Env& env, std::size_t expression,
                                           Frame const& relation,
                                           ::cudf::column_view selected);

// Whether membership or any value carries a deferred error. Fast paths
// that cannot preserve these names use the generic composition instead.
[[nodiscard]] bool has_deferred_errors(Frame const& relation) noexcept;

// `value`, a field's geometry column that an expression reads over
// `relation` (evaluate), as PostgreSQL decodes each row ST_GeomFromWKB
// evaluates: on a row whose geometry row a decode rejected (a NULL row) it
// raises that decode's error, outside row-error mode at once (the first
// decode's in entry order with such a row) and in row-error mode by marking
// the row. The result carries no rejection. Without one, `value` itself:
// nothing is allocated or launched.
[[nodiscard]] Column consume_rejected_rows(Env& env, Frame const& relation, Column value);

// Raises the error of the first decode (in entry order) that rejected a
// geometry row `geometry` holds at a row of `relation`; nothing when it
// carries no rejection. For a consumer that reads the rows without
// evaluating the field over them (a result column).
void raise_rejected_rows(Env& env, Frame const& relation, GeometryColumn const& geometry);

// The rejections of `parts`, the geometry columns a breaker concatenates
// into one: null when none carries one, the one shared when they all carry
// the same, else every distinct one's entries in part order.
[[nodiscard]] std::shared_ptr<RejectedRows const> merged_rejections(
    std::span<GeometryColumn const* const> parts);

// The rejections of `geometry`, a column of the one-row `constant`, once
// broadcast as a constant over `rows` (aligned through `rows`' row_ids,
// lineage 0): per entry of `geometry` that holds the constant's row, the
// row_ids of `rows` with that entry's error, so each of those rows raises
// it where an expression reads the constant. Null when no entry holds
// the row, when `geometry` carries none, or when `constant` has no one row.
[[nodiscard]] std::shared_ptr<RejectedRows const> constant_rejections(
    Env& env, Frame const& constant, GeometryColumn const& geometry, Frame const& rows);

// Each geometry column of `frame` that carries a rejection keeps, per
// entry, only the ids `frame`'s rows hold in its lineage slot, and only the
// entries left holding one (none: no rejection), so what a breaker keeps for
// a rejection, a broadcast constant's included, is bounded by the rows it
// keeps (stage_carried_geometry.hpp, carry_geometry). Which rows of `frame`
// raise is unchanged. One host read per entry; nothing when no column
// carries a rejection. CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE: a column carrying one in a
// frame without the ids that align it.
void compact_rejections(Env& env, Frame& frame);

// Whether a field `expression` reads carries rejected rows in `relation`: a
// fast path that would evaluate it over every row declines, so the rows
// raise only where PostgreSQL evaluates them.
[[nodiscard]] bool reads_rejected_rows(StagePlan const& plan, std::size_t expression,
                                       Frame const& relation);

// A pair join's operand `expression` over `relation`, one input's operand
// frame. PostgreSQL evaluates the operand on each row of that input when the
// other input has a row (`evaluated`), and on none otherwise. Returns
// `relation` with the rejection cleared on every field `expression` reads
// only as geom_from_wkb's operand, so the operand evaluates those rows as the
// NULL rows they are, which pair with no row; a field it also reads another
// way keeps its rejection, which raises where the operand reads it
// (evaluate). When `evaluated` and such a field
// rejected a row, `rows` (BOOL8, one per row of `relation`) marks them and
// `error` is the first decode's error (in field, then entry order) with such
// a row; the join records it in its LIMIT's scope or defers it per row as a
// residual's. Nothing is allocated or launched
// when no such field carries a rejection.
struct RejectedOperands final {
  Frame frame;
  std::unique_ptr<::cudf::column> rows;
  std::optional<StatusError> error;
};
[[nodiscard]] RejectedOperands take_rejected_operands(Env& env, std::size_t expression,
                                                      Frame const& relation, bool evaluated);

// Runs a value-producing step. On a row error, reruns with a sink and
// retains its names and owned witnesses on the returned frame. A failure
// the operation cannot mark, or any non-row failure, still raises.
[[nodiscard]] Frame defer_row_errors(Env& env, ::cudf::size_type rows,
                                     std::function<Frame()> const& step);

// A value evaluated over rows of its canonical input relation.
using RowEvaluation = std::function<Column(Env&, Frame const&)>;

// Evaluates a value, retaining row errors as positional names until a
// consumer demands the value. Non-row failures raise immediately.
[[nodiscard]] Column defer_column_errors(Env& env, Frame const& input,
                                         RowEvaluation evaluate);

// Attaches the known value error to the BOOL8-marked rows of a fresh column.
// Consumers raise it only where the value is demanded; NULL marks are ignored.
[[nodiscard]] Column with_column_error(Env& env, Column value, ::cudf::column_view marks,
                                       StatusError error);

// Raises a demanded column's row errors, or marks them in an enclosing
// evaluation sink. The returned value carries no error names.
[[nodiscard]] Column consume_column_errors(Env& env, Column value);

// Gathers only `value`'s error names by nonnegative, in-range source-row
// positions `map`, in order and with duplicates; witnesses stay retained.
// The caller gathers the value into the same row domain.
void gather_column_errors(Env& env, Column& value, ::cudf::column_view map);
// Concatenates column-error names in part and row order, retaining their
// witnesses. Column ordinals agree and result.rows is the sum of part.rows;
// the result's value columns are unchanged.
void concatenate_column_errors(Env& env, std::vector<Frame> const& parts, Frame& result);
void add_membership_errors(Env& env, Frame& target, Column const& errors);
// Retains TRUE and unresolved membership in source order. A definite
// rejection also discards any earlier membership error on that row.
[[nodiscard]] Frame filter_with_errors(Env& env, Frame const& input, Column condition);

// The error of a row Frame::row_errors names. With `rows`, the error
// `evaluate` raises over that row of `rows`, outside row-error mode: the
// owned input frame a deferred value raised on, each row naming its
// position there. Without them, or
// when that run raises nothing, `error`.
struct RowErrorName final {
  StatusError error;
  std::shared_ptr<Frame const> rows;
  RowEvaluation evaluate;
};

// Row marks and owned witnesses collected while replaying a value with a sink.
struct DeferredRowErrors final {
  struct Entry final {
    std::unique_ptr<::cudf::column> marks;
    RowErrorName name;
  };
  std::vector<Entry> entries;
  StatusError const* first{};
};

// Evaluates over `input`. During replay it
// records owned input rows for each marked value and marks the enclosing sink.
[[nodiscard]] Column deferred_value(Env& env, Frame const& input,
                                    RowEvaluation evaluate);

// Demands `kept`'s membership, replaying an owned witness when a retained row
// is unresolved. Selection among required errors is unspecified. With
// `passes`, an enclosing LIMIT retains the marks until it selects its rows.
[[nodiscard]] Frame keep_winners(Env& env, Frame kept, bool passes);

// Sets `result`'s row_errors and row_error_list from `parts`, the frames
// concatenated into it in order: a part without marks has none, and each
// part's entries follow the earlier parts' in the list.
void concatenate_row_errors(Env& env, std::vector<Frame> const& parts, Frame& result);

// Compacts `frame`'s membership and column-error channels independently to
// the entries and witness rows their marks name, renumbered; empty channels
// release both names and witnesses. Retained inputs are bounded by kept rows
// (stage_carried_geometry.hpp). Codes use one packed download; remapped codes
// and witness maps use one packed upload before any witness gather. Host
// storage outlives queued uses on Env's stream, including on failure. Recursive
// witness ownership may compact its own channels. No device work without channels.
void compact_row_errors(Env& env, Frame& frame);

// Installs a cleared sink of `rows` rows, none included, as Env::row_errors
// for its lifetime, then restores the enclosing one.
class RowErrorSink final {
 public:
  RowErrorSink(Env& env, ::cudf::size_type rows);
  RowErrorSink(RowErrorSink const&) = delete;
  RowErrorSink& operator=(RowErrorSink const&) = delete;
  ~RowErrorSink();

 private:
  Env& env_;
  std::uint8_t* enclosing_;
  std::unique_ptr<::cudf::column> marks_;
};

// Suspends row-error marking and restores the enclosing sink on destruction.
class RowErrorPause final {
 public:
  explicit RowErrorPause(Env& env) noexcept;
  RowErrorPause(RowErrorPause const&) = delete;
  RowErrorPause& operator=(RowErrorPause const&) = delete;
  ~RowErrorPause();

 private:
  Env& env_;
  std::uint8_t* enclosing_;
};

// Env::row_errors over a frame of `rows` rows as BOOL8 (TRUE: the row raised).
// Requires row-error mode.
[[nodiscard]] ::cudf::column_view row_error_marks(Env const& env, ::cudf::size_type rows);

// `keep` (BOOL8 over the frame, NULL as FALSE) without the rows marked.
[[nodiscard]] std::unique_ptr<::cudf::column> without_row_errors(Env& env, ::cudf::column_view keep);

// Whether every NULL of `value`, a column over the frame being evaluated, is
// on a marked row: a row a call raised on selects no CASE arm. Outside
// row-error mode, whether `value` holds no NULL.
[[nodiscard]] bool nulls_only_on_marked_rows(Env& env, ::cudf::column_view value);

// Whether `marks` (BOOL8) holds a TRUE.
[[nodiscard]] bool any_marked(Env& env, ::cudf::column_view marks);

// `value`, a value column over a frame of `rows` rows, NULL where a row is
// marked; any other value as it is.
[[nodiscard]] Column null_row_errors(Env& env, Column value, ::cudf::size_type rows);

// Marks every row of the frame of `rows` rows: a row-invariant value raised a
// row error, so each row that evaluates it raises.
void mark_every_row(Env& env, ::cudf::size_type rows);

// Marks the rows of the frame of `marks.size()` rows where `marks` (BOOL8, no
// NULLs) is TRUE, beside those already marked; whether it marked any.
// Requires row-error mode.
[[nodiscard]] bool mark_rows(Env& env, ::cudf::column_view marks);

// mark_rows without its host read: the OR stays on the device, and the
// caller's decision reads the sink. Requires row-error mode.
void add_row_marks(Env& env, ::cudf::column_view marks);

// Moves `marks` (BOOL8, one per row `selected` keeps) to those rows of
// `frame_marks`, the sink of the frame of `selected.size()` rows they were
// evaluated within.
void spread_row_errors(Env& env, ::cudf::column_view marks, ::cudf::column_view selected,
                       std::uint8_t* frame_marks);

}
