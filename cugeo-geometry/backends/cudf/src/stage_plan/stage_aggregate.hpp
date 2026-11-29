// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Generic AGGREGATE: exact mergeable per-group state (D7, D8).
//
// State per aggregate (all non-null unless noted), keyed by the group keys:
//   COUNT(*) / COUNT(x)        INT64 count
//   SUM/AVG Int32/Int64/Decimal DECIMAL128 coefficient sum, INT64 count
//   (Decimal wider than 18     (the sum of each coefficient's low part, and
//    digits)                   after the count the sum of its high part:
//                              c = high * 10^19 + low, stage_exact_sums)
//   SUM/AVG NUMERIC            INT64 count, plus a side table (keys, bin,
//                              DECIMAL128 low and high part sums): a value's
//                              38-digit coefficient block p at bin = display
//                              scale - 38p (one block below 10^38, at most
//                              five for 154 digits); the group's display
//                              scale is its largest bin
//   MIN/MAX NUMERIC            a side table only (keys, display scale,
//                              DECIMAL128 MIN/MAX coefficient; a value past
//                              38 digits raises)
//   a NUMERIC grouping key     grouped by its canonical text (1.5 = 1.50);
//                              an INT32 MAX display scale after every
//                              aggregate's state prints the group's key
//   SUM Duration(ms|us)        DECIMAL128(0) sum in the unit, INT64 count
//   AVG Duration(us)           DECIMAL128(0) us sum, INT64 count
//                              (+ DECIMAL128(0) whole-day sum for AVG, the
//                               PostgreSQL justify_hours day field)
//   SUM/AVG Float64            INT64 count, plus an exact-sum side table
//                              (keys, bin, DECIMAL128 digit sum) keyed by
//                              the group keys and the bin (stage_exact_float8)
//   MIN/MAX                    the input type (Float64 as total-order keys),
//                              nullable (all-NULL group)
//   AVG Float64 ORDERED        FLOAT64 N, Sx, Sxx: PostgreSQL float8_accum
//                              state, folded in input order (never merged;
//                              carried by OrderedGroups, not in the running
//                              state's rows)
//   ST_Collect, bounds-only    the members' XY box as float64_bound_key keys:
//                              MIN XMin, MIN YMin, MAX XMax, MAX YMax
//                              (NULL: no nonempty member), then the
//                              members' SRIDs by MAX and by MIN (INT32;
//                              NULL: no present member). The finish writes
//                              the box as a Polygon labelled with the
//                              group's SRID, which only ST_Envelope reads
//                              (classify_collected_reads); a side table keeps
//                              the members of rows whose box is absent but
//                              which are present, for all-EMPTY groups
//   ST_Collect / ST_Union      a side table only (keys, EWKB member, its
//                              SRID; NULL members dropped), kept as added:
//                              the finish collects or unions each group's
//                              members (stage_geometry_aggregate.hpp)
// Every state column merges exactly: sums and counts by SUM, extrema by
// MIN/MAX; the side tables per (keys, bin) by a DECIMAL128 SUM (Float64
// digits, NUMERIC parts) or MIN/MAX (NUMERIC coefficients), so each result
// is a function of the group's multiset of values only. ST_Union members
// are never merged: a group's members are its rows, whatever spool part
// holds them, and they are only partitioned and spilled.
// Integer, Decimal and Duration sums never wrap: Decimal128 bounds
// them (every summand is below 10^19) far beyond any row count, and
// finalization range-checks narrowing results (CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE). AVG
// over Decimal/Integer/NUMERIC and the Decimal/NUMERIC sums finalize on the
// device (stage_exact_sums.hpp), AVG over Duration through
// launch_interval_average_finalize.
//
// The running state (one row per group: the keys, then the state columns)
// and each exact side table live in a MergingSpool (stage_merge_spool.hpp):
// each frame's per-group states are added as they come and merged per range
// when they outgrow what the last merge kept, and a SpoolSet partitions them
// by group-key hash, spills cold ranges to the host when device memory runs
// short, and the finish merges and finalizes one batch of ranges at a time.
// Every merge is exact per group, so the finalized groups are the same
// whatever the chunking, partitioning or spilling (their row order is not
// specified). Steps that allocate retry through SpoolSet::with_room, and a
// frame's state rows (groups and exact side rows) are routed to every spool
// before any of them holds them, so a frame folds whole or not at all. A
// frame whose group-by or routing still runs out of device memory is folded
// in halves of its rows (down to one row). The finish takes each batch of ranges back
// out of the spools only once it is finalized, so it too retries after
// spilling later ranges.
// Grouping keys the constructor is given as labelled (keys that group as
// they are; never with an ORDERED aggregate) are held as one INT32 label of
// their distinct value tuple (KeyDictionary, stage_key_dictionary.hpp) in
// place of their values: the state rows' keys are the label, then the other
// keys in key order. The finalized groups' labelled keys are lazy gathers
// (Column::lazy) of the dictionary's values through the groups' labels, so
// only the values of the rows a consumer keeps are gathered. When the
// dictionary cannot stay resident (KeyDictionary::Unresident) the state
// takes those keys by value, as the keys of any other Aggregate, for the
// rest of the execution.
// With an ORDERED aggregate the running state and side tables stay resident
// in one range each (never partitioned or spilled), and the ORDERED states
// are carried per group by OrderedGroups (stage_ordered_groups.hpp): a
// frame's fold is prepared into scratch states while its rows are routed, so
// it too folds whole or not at all. The finish merges the running state once,
// gathers each group's carried states by its keys and finalizes them
// together.

#include "stage_plan/stage_geometry_aggregate.hpp"
#include "stage_plan/stage_key_dictionary.hpp"
#include "stage_plan/stage_keyed_spool.hpp"
#include "stage_plan/stage_merge_spool.hpp"
#include "stage_plan/stage_ordered_groups.hpp"
#include "stage_plan/stage_reclaimable.hpp"
#include "stage_plan/stage_spool_set.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/table/table.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail::stage {

// A SUM/AVG argument whose coefficients need more than 18 digits: its sum
// state is split in a low and a high part (stage_exact_sums.hpp).
inline bool wide_decimal(ValueType const& argument) noexcept {
  return argument.logical == CUGEO_GEOMETRY_CUDF_TYPE_DECIMAL && argument.precision > 18;
}

// The column a grouping key of `type` groups and partitions by: Float64 as
// total-order keys (float64_keys), NUMERIC as canonical text (1.5 = 1.50,
// numeric_group_keys); nullptr when the key groups as it is.
[[nodiscard]] std::unique_ptr<::cudf::column> grouping_column(Env& env, ValueType const& type,
                                                            ::cudf::column_view key);

// Finish parts (finalized groups, or rows derived from them; their row ids
// may be dropped) as one frame with dense row ids. Value columns are
// concatenated one at a time (a lazy one gathered just before), each part's
// column freed once it is in, so the device holds the parts and the result
// together for one column only; other parts concatenate whole. The result
// is the stage's whole output relation, so more than frame_row_bound() rows
// raise CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED.
[[nodiscard]] Frame concatenate_parts(Env& env, std::vector<Frame>& parts);

class AggregateState final : public ReclaimableState {
 public:
  // `relation` is the plan relation index of the Aggregate operation.
  // `labelled`: per grouping key, whether it is held by label (empty: none);
  // a key that does not group as it is (grouping_column()) never is.
  AggregateState(StagePlan const& plan, std::size_t relation,
                 std::vector<bool> const& labelled = {});
  // The spool set refers to this state's spools.
  AggregateState(AggregateState const&) = delete;
  AggregateState& operator=(AggregateState const&) = delete;

  // Reduces one input frame (the Aggregate's input relation rows) into the
  // running state, which partitions and spills by its own spool set. When it
  // runs out of device memory (rmm::out_of_memory, or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED
  // from the spatial SDK) with nothing left to spill, the state is as it was
  // and the frame can be folded again. Once part of a frame folded in halves
  // is in, a later failure leaves it in and the state must be dropped: an
  // rmm::out_of_memory or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED is reported as
  // CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, which no caller retries; any other error (a
  // value out of range included) as it is.
  void accumulate(Env& env, Frame const& input);
  // As accumulate(), as part of an owner's `set` (over spools() and the
  // owner's spools): steps retry through it, and the owner relieves it.
  // Returns the device bytes the frame added.
  std::uint64_t accumulate(Env& env, Frame const& input, SpoolSet& set);
  // A row-local stage over each finish part (FILTER, PROJECT).
  using PartStage = std::function<Frame(Frame const&)>;
  // A fold of each finish part into the AGGREGATE that consumes this one.
  using PartFold = std::function<void(Frame const&)>;
  // The finalized groups: keys then aggregates, in output field order. A
  // keyless aggregate always yields exactly one row. Consumes the state.
  // With `each`, the result is `each` applied to the groups: to each finish
  // part as it is finalized (its row ids continuing the parts before it),
  // so only the parts' outputs are held together. `each` runs inside the
  // state's with_room, which runs it again on the same part after
  // rmm::out_of_memory or CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED, so when it fails it must
  // leave nothing changed.
  [[nodiscard]] Frame finish(Env& env, PartStage const& each = {});
  // The finalized groups handed to `fold` part by part as each is finalized
  // (row ids as finish(each) gives them); no part, and nothing per part, is
  // held after `fold` returns. Consumes the state. `fold` runs inside the
  // state's with_room as `each` does, so its last fallible step must be the
  // one that commits.
  void finish_into(Env& env, PartFold const& fold);
  // The finalized groups of ranges [first, last) of an owner's `set`, their
  // rows taken `batch` at once; retried through `set`, spilling only ranges
  // from `last` on. Consumes those ranges once it returns. Only a spillable
  // state (spools() not empty) has ranges; a keyless one has one. With
  // `part_bits` (SpoolSet::Step), a keyed state's lone range is finalized in
  // 2^part_bits parts, from one take of its rows ordered by part once.
  // When finalizing fails, `groups` (when given) holds the distinct keys of
  // the batch or part it was finalizing; it stays empty when they could not
  // be counted or the step failed before finalizing.
  [[nodiscard]] Frame finish(Env& env, std::size_t first, std::size_t last,
                             KeyedSpool::Batch batch, SpoolSet& set, std::uint32_t part_bits = 0,
                             std::optional<std::uint64_t>* groups = nullptr);

  // The spools an owner's set partitions and spills with its own (none for
  // an ORDERED state, which does not spill).
  [[nodiscard]] std::vector<KeyedSpool*> spools();
  // Merges the resident rows of ranges [first, last) before they spill.
  void reduce_ranges(Env& env, std::size_t first, std::size_t last);
  // Spills its own set (SpoolSet::spill_at_least); an ORDERED state holds
  // nothing it can move.
  std::uint64_t spill_at_least(Env& env, std::uint64_t bytes) override;
  std::uint64_t spill_while_borrowed(Env& env, std::uint64_t bytes) override;

  // The state's grouping key columns (the label first when keys are
  // labelled, then the other keys; none when keyless).
  [[nodiscard]] std::size_t state_keys() const noexcept {
    return keyless_ ? 0 : static_cast<std::size_t>(key_columns());
  }
  [[nodiscard]] std::uint64_t accumulated_rows() const noexcept { return rows_; }
  // Rows the exact side tables' spools hold, resident or spilled; a finish
  // that returns has consumed them.
  [[nodiscard]] std::uint64_t side_rows() const noexcept;

  // ---- Partial groups (stage_key_merge.cpp) ------------------------------
  // The delivery of a REDUCE strategy (SPATIAL_JOIN's region reduction,
  // stage_region_reduction.hpp, and FILTER's region point count,
  // stage_region_point_count.hpp): one partial state row per label (a region
  // row, or a frame); merging them by the SQL keys (never by label) gives
  // exactly the generic AGGREGATE: duplicate keys fold into one group, NULL
  // keys form one group, and finish() finalizes through the same
  // authorities. Calls interleave freely with accumulate().

  // What one partial state column holds for aggregate `aggregate` (its index
  // in the Aggregate's aggregate list).
  enum class PartialRole : std::uint8_t {
    kCount,      // COUNT(*) rows / COUNT(x) non-NULL values, INT64
    kSum,        // SUM/AVG exact sum: DECIMAL128 at the argument's scale (Int
                 // 0, Decimal s, Duration 0 in the argument's unit)
    kSumCount,   // SUM/AVG non-NULL argument values, INT64
    // SUM/AVG(Float64): one exact digit entry (stage_exact_float8.cuh), the
    // digit sum of values sharing that bin. A group's values may need
    // several entries, one partial row each (repeat the keys; counts and
    // sums on one row, zero on the others). A NULL bin is no entry.
    kFloatBin,    // INT32 bin or class code, nullable
    kFloatDigit,  // DECIMAL128(0) digit sum
    kDays,       // AVG(Duration) sum of trunc(value / 1 day), DECIMAL128(0)
    kExtreme,    // MIN/MAX in the argument's type (Float64 as total-order
                 // INT64 keys, float64_keys()); NULL for no value
    kSumHigh,    // SUM/AVG(Decimal wider than 18 digits): the sum of the
                 // coefficients' high parts (kSum holds the low parts)
    // NUMERIC SUM/AVG/MIN/MAX: one side entry per bin (SUM/AVG: display
    // scale - 38 * coefficient block, so a value past 38 digits needs one
    // entry per block; MIN/MAX: display scale), one partial row each, like
    // kFloatBin; a NULL bin is no entry.
    kNumericScale,  // INT32 bin, nullable
    kNumericLow,    // SUM/AVG: DECIMAL128(0) sum of the coefficients' low parts
    kNumericHigh,   // SUM/AVG: DECIMAL128(0) sum of their high parts
    kNumericExtreme,  // MIN/MAX: DECIMAL128(0) extreme signed coefficient
  };
  struct PartialColumn final {
    std::size_t aggregate{};
    PartialRole role{};
    ::cudf::data_type type{};
  };
  // The partial state columns, in order (the running state after the keys).
  [[nodiscard]] std::vector<PartialColumn> partial_layout() const;
  // The Aggregate's SQL key values over `rows` (a frame in the layout of the
  // Aggregate's input relation, e.g. the join relation's region rows with a
  // null-extended Point side, stage_join.hpp null_extended_rows), one column
  // per key; none for a keyless Aggregate.
  [[nodiscard]] std::vector<std::unique_ptr<::cudf::column>> key_values(Env& env,
                                                                      Frame const& rows) const;
  // Folds partial row i (`keys` row i: the SQL key values, one column per
  // key, as key_values() returns; `states` row i: partial_layout() columns,
  // non-NULL except kExtreme and kFloatBin) into the running state. Rows may repeat a
  // key, within one call and across calls; they are grouped even when this
  // is the only input. A row is a partial state of rows the SQL AGGREGATE
  // would see, so a region with no pair under INNER must not appear, and an
  // unmatched LEFT region appears as the state of its one null-extended row.
  // Without partial state columns the keys give the row count.
  // Types are checked (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE on a mismatch).
  void merge_partials(Env& env, std::vector<::cudf::column_view> const& keys,
                      ::cudf::table_view states);
  // A partial group of `count` rows for a keyless Aggregate whose
  // aggregates are all COUNT(*) or COUNT(x) of a value with no NULL row (a
  // count the caller holds on the host): added to one host total, which
  // enters the running state as one partial group (merge_partials) at the
  // first finish step, so a frame adds no state row and no device work.
  // Interleaves with accumulate() and merge_partials(). A total past INT64
  // is CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE ("bigint out of range");
  // a keyed or ORDERED Aggregate is CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, and an
  // aggregate other than a count fails merge_partials' type check.
  void add_count(std::uint64_t count);

 private:
  // The finalized groups of the next finish step of the state's own ranges
  // from `first`, and the step's end, narrowed until it fits
  // (SpoolSet::finish_next).
  [[nodiscard]] std::pair<Frame, std::size_t> finish_next(Env& env, std::size_t first);
  // add_count()'s total, merged into the running state; nothing when no
  // count was added since the last merge.
  void merge_counts(Env& env);
  [[nodiscard]] ::cudf::size_type key_columns() const noexcept;
  // One frame's per-group states (keys then state columns, one row per
  // group; no ORDERED state columns) and, per exact slot, its digit rows
  // (keys, bin, digit; NULL bins dropped; nullptr for none). ORDERED: `keys`
  // (kept by `keep`) are the frame's key columns, for the fold.
  struct Chunk final {
    std::unique_ptr<::cudf::table> states;
    std::vector<std::unique_ptr<::cudf::table>> digits;
    // Per aggregate: the families its ST_Collect or ST_Union argument holds
    // (GeometryColumn::family_mask; 0 for other aggregates).
    std::vector<std::uint32_t> families;
    // Per side table: the labels of the kHull rows the part adds; empty for
    // a part that adds none.
    std::vector<MemberLabels> labels;
    std::vector<std::shared_ptr<::cudf::column>> keep;
    std::vector<::cudf::column_view> keys;
  };
  [[nodiscard]] Chunk chunk(Env& env, Frame const& input) const;
  // Folds `input`, in halves of its rows while its group-by or commit runs
  // out of device memory, and by value from the frame whose labels the
  // dictionary cannot hold (unlabel()); `folded` is set once a part is in.
  // Returns the device bytes added.
  std::uint64_t fold(Env& env, Frame const& input, SpoolSet& set, bool& folded);
  // Holds a part's state and digit rows in every spool and, ORDERED, folds
  // `input` (the part's rows; nullptr only when not ORDERED) into the carried
  // states, or (out of device memory, or CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE) does none
  // of it; then merges the ranges due. Returns the spillable bytes added.
  std::uint64_t commit(Env& env, Chunk& part, SpoolSet& set, Frame const* input);
  // Rows of the running state's layout merged to one row per group.
  [[nodiscard]] std::unique_ptr<::cudf::table> merged(Env& env, ::cudf::table_view rows) const;
  // Side rows of `slot` merged to one row per (keys, bin).
  [[nodiscard]] std::unique_ptr<::cudf::table> merged_digits(Env& env, std::size_t slot,
                                                           ::cudf::table_view rows) const;
  // The frame's grouping key columns (Float64 as total-order keys, NUMERIC
  // as canonical text; `keep` holds what they refer to), and per NUMERIC
  // key its display scales (appended to `scales`).
  void group_keys(Env& env, Frame const& input, Chunk& out,
                  std::vector<::cudf::column_view>& scales) const;
  // The running state's and side tables' spools, and their set.
  struct Spools final {
    std::unique_ptr<MergingSpool> groups;
    std::vector<std::unique_ptr<MergingSpool>> exact;
    SpoolSet set;
  };
  // Empty spools of `keys` key columns, one per side_merge_ slot beside the
  // running state's, whose set reduces this state's ranges.
  [[nodiscard]] Spools make_spools(std::size_t keys);
  // Makes `spools` this state's spools and leaves this state's in `spools`.
  void swap_spools(Spools& spools) noexcept;
  // Holds the labelled keys by value from now on (KeyDictionary::Unresident).
  // The new spools and the dictionary's values are made first, through
  // `set` (own_): a failure there leaves the state as it was. Then every row
  // of the running state and side tables, resident or spilled, is moved
  // range by range into the new spools with its label replaced by the
  // labelled keys' values, and the dictionary is dropped. Moving steps that
  // run out of device memory spill the new state, then the ranges not yet
  // moved, and run again; one that still fails leaves the state in part and
  // raises CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED.
  void unlabel(Env& env, SpoolSet& set);
  // The labels of `input`'s labelled keys (dictionary_ set).
  [[nodiscard]] std::shared_ptr<::cudf::column> key_labels(Env& env, Frame const& input) const;
  // `digits` (keys then bin and digit columns) owned, NULL bins dropped;
  // nullptr when no row is left.
  [[nodiscard]] std::unique_ptr<::cudf::table> digit_rows(Env& env, ::cudf::table_view digits) const;
  // The carried state's update for `input` (the rows of `part`): its ORDERED
  // values folded in frame order into each group's carried state.
  // CUGEO_GEOMETRY_CUDF_NUMERIC_VALUE_OUT_OF_RANGE when a sum overflows; changes nothing.
  [[nodiscard]] OrderedGroups::Update fold_ordered(Env& env, Frame const& input,
                                                   Chunk const& part) const;
  // The ORDERED finish: every group finalized with its carried states.
  [[nodiscard]] Frame finish_ordered(Env& env);
  // groups_, then each exact side.
  [[nodiscard]] std::vector<MergingSpool*> merging_spools() const;
  // The side tables a merge folds (every one but kKeep).
  [[nodiscard]] std::vector<MergingSpool*> merged_sides() const;
  // The output columns of `groups` (merged state rows; no columns: none)
  // and their exact side rows, per slot (no columns: none). `owner` gives
  // up the groups' storage after the last device allocation, so a device
  // allocation failure leaves them as they were. Host allocations that
  // follow (the output columns' bookkeeping) can still throw after it.
  using Owner = std::function<std::unique_ptr<::cudf::table>()>;
  [[nodiscard]] Frame finalize(Env& env, ::cudf::table_view groups,
                               std::vector<::cudf::table_view> const& exact, Owner const& owner);
  struct StateColumn final {
    // kCarry: an ORDERED state column, held by carried_ and absent from the
    // running state's rows; finalize() sees it in place.
    enum class Merge : std::uint8_t { kSum, kMin, kMax, kCarry };
    Merge merge{};
    // A cudf COUNT (size_type) that the state widens to SQL Int64. Only
    // these are cast; a MIN/MAX(int4) state keeps the input type.
    bool count{};
  };
  StagePlan const& plan_;
  std::size_t relation_{};
  bool keyless_{};
  bool ordered_{};
  std::vector<StateColumn> states_;
  // Per aggregate: its first state column (after the keys).
  std::vector<std::size_t> first_state_;
  // Per aggregate: its side table (Float64 or NUMERIC), or kNoExact.
  static constexpr std::size_t kNoExact = static_cast<std::size_t>(-1);
  std::vector<std::size_t> exact_slot_;
  // Per side table: how its columns after the bin merge (0 SUM, 1 MIN,
  // 2 MAX, as merge_aggregation), or kKeep: ST_Union members, never merged,
  // or kHull: a hull-reduced collection's XY Point members (x, y, state, srid),
  // merged to the rows their hulls depend on (reduced_point_hull_rows).
  static constexpr std::uint8_t kKeep = 3;
  static constexpr std::uint8_t kHull = 4;
  // Per aggregate with a kHull side table: the kKeep side table of the
  // complete members of its frames that are not XY Point (another family,
  // or Z or M), or kNoExact.
  std::vector<std::size_t> complete_slot_;
  // Per side table: a frame added rows to it.
  std::vector<bool> side_held_;
  std::vector<std::uint8_t> side_merge_;
  // Per side table: the labels of every frame's kHull rows, observed before
  // the rows enter it. While one SRID labels them all, merges and finish
  // take it as the uniform SRID and check no group's labels.
  std::vector<MemberLabels> side_labels_;
  // Per aggregate: the union of the families of every frame its geometry
  // argument held (Chunk::families), which names the member family in a
  // mixed-SRID error when it is one family.
  std::vector<std::uint32_t> families_;
  // Per grouping key: its display-scale state column (a NUMERIC key), or
  // kNoExact. These follow every aggregate's state columns.
  std::vector<std::size_t> key_scale_;
  // Per aggregate: its index among the ORDERED aggregates, or kNoExact.
  std::vector<std::size_t> ordered_slot_;
  // Per grouping key: held by label. The dictionary is set only when some
  // key is; labelling adds tuples to it, so const steps reach it too.
  std::vector<bool> labelled_;
  std::unique_ptr<KeyDictionary> dictionary_;
  // The running state and the exact side tables.
  std::unique_ptr<MergingSpool> groups_;
  std::vector<std::unique_ptr<MergingSpool>> exact_;
  // ORDERED: the carried states.
  std::optional<OrderedGroups> carried_;
  SpoolSet own_;
  std::optional<std::size_t> reclaim_from_;
  std::uint64_t rows_{};
  // add_count()'s total, and whether one is held.
  std::uint64_t counted_{};
  bool counts_held_{};
};

}
