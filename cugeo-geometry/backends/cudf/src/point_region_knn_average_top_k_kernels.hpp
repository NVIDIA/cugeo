// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cugeo/geometry/cudf/api.h"

#include <cstdint>

// Whether a single fixed-width key column whose equality is bitwise
// (integers, chrono, DECIMAL32/64) repeats a value: CCCL radix-sorts the raw
// 1/2/4/8-byte keys into caller storage and flags any equal neighbours.
// `repeated` is a device uint32 scalar. NULL payload bits are compared like
// any other value, so callers interpret a repetition among nullable keys.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_key_repetition_scratch(
    std::uint32_t width, std::uint64_t rows, std::uint64_t* scratch_bytes,
    void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_find_knn_key_repetition(
    void const* keys, std::uint32_t width, std::uint64_t rows, void* sorted,
    std::uint32_t* repeated, void* scratch, std::uint64_t scratch_bytes,
    void* stream) noexcept;

// Label every query row as its own group (injective SQL group keys).
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_fill_knn_identity_labels(
    std::int32_t* labels, std::uint64_t rows, void* stream) noexcept;

// Make the page relation order an explicit unique secondary sort key.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_fill_knn_page_ordinals(
    std::int64_t* ordinals, std::uint64_t rows, void* stream) noexcept;

// Authenticate both row identities returned by the provider before either is
// consumed. Query rows are subsequently gathered through the checked relational
// path; target rows do not otherwise participate in the aggregate and therefore
// need an explicit range proof here.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_validate_knn_page_rows(
    std::uint64_t const* query_rows, std::uint64_t const* target_rows,
    std::uint64_t rows, std::uint64_t query_row_count,
    std::uint64_t target_row_count, std::uint32_t* status,
    void* stream) noexcept;

// Mark authenticated emitted source rows with their selected-domain ordinal.
// Repetition within one domain is expected for k neighbors; seeing the same
// row in another domain violates the disjoint composition proof.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_validate_knn_selected_domain_ownership(
    std::uint64_t const* query_rows, std::uint64_t rows,
    std::uint32_t domain_ordinal, std::uint32_t* owners,
    std::uint32_t* status, void* stream) noexcept;

// Gather the persistent group IDs for a bounded seed-row selection. This is
// the O(seed_count) bridge from query-row selections to aggregate state; it
// deliberately avoids compacting the full group domain.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_gather_knn_seed_groups(
    std::uint64_t const* seed_rows, std::uint64_t seed_count,
    std::int32_t const* group_labels, std::uint64_t query_rows,
    std::uint64_t groups, std::int32_t* seed_groups,
    std::uint32_t* status, void* stream) noexcept;

// Apply PostgreSQL float8_accum in page relation order to persistent
// [N,Sx,Sxx] state. This detects both Sx and Sxx finite-input overflow.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_ordered_postgresql_float8_average(
    std::int32_t const* sorted_rows, std::int32_t const* group_labels,
    double const* values, std::uint64_t rows, std::uint64_t groups,
    double* counts, double* sums, double* sum_squares,
    std::uint32_t* status, void* stream) noexcept;

// Query caller-owned temporary storage for the stable CCCL compaction of
// groups with N != 0. The logical extent and selected count remain 64-bit;
// group IDs are Int32 because libcudf's row domain is Int32.
extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_query_select_postgresql_float8_average_scratch(
    std::uint64_t groups, std::uint64_t* scratch_bytes,
    void* stream) noexcept;

// Stably compact original group IDs with N != 0 in encounter order. CUB owns
// the selection algorithm; the caller owns all output and temporary storage.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_select_postgresql_float8_average_groups(
    double const* counts, std::uint64_t groups,
    std::int32_t* selected_groups, std::uint64_t* selected_count,
    void* scratch, std::uint64_t scratch_bytes, void* stream) noexcept;

// Apply PostgreSQL float8_avg (Sx/N) to the compacted groups while validating
// the persistent state. Selection is deliberately separate so its stable CCCL
// output can be reused directly by the libcudf gather.
extern "C" cugeo_geometry_cudf_status
cugeo_geometry_cudf_launch_finalize_selected_postgresql_float8_average(
    double const* counts, double const* sums, std::uint64_t groups,
    std::int32_t const* selected_groups, std::uint64_t selected_count,
    double* averages, std::uint32_t* status, void* stream) noexcept;

// Authenticate a certificate page's exact query-row domain and retain each
// row's ranking score at scores[query row]. Page row r certifies domain
// position expected_first + r: that row itself for the contiguous domain
// (selected null, domain_rows == query_row_count), or selected[position] for
// a refinement pass over selected rows, which keeps the smaller of the
// retained and the new score. UPPER
// certificates are nonnegative finite values or +INFINITY (unproved); LOWER
// certificates are nonnegative finite values or -INFINITY (unproved). NaN,
// negative finite values and the opposite infinity are malformed provider
// output. The score is the certificate itself for DESC, or its negation for
// ASC (`negate`), so every later step ranks larger scores first in both
// directions; an unproved row scores +INFINITY when its certificate prunes
// (UPPER for DESC, LOWER for ASC), and -INFINITY when it only ranks seeds.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_retain_knn_bound_page(
    std::uint64_t const* query_rows, double const* bounds,
    std::uint64_t rows, std::uint64_t expected_first,
    std::uint64_t const* selected, std::uint64_t domain_rows,
    std::uint64_t query_row_count, bool lower_bounds, bool negate,
    double* scores, std::uint32_t* status, void* stream) noexcept;
// Rank already-evaluated rows below every certificate score while keeping
// them finite, so no nonnegative threshold classifies them as survivors:
// scores[rows[i]] = -DBL_MAX.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_demote_knn_rows(
    std::uint64_t const* rows, std::uint64_t count,
    std::uint64_t query_row_count, double* scores, std::uint32_t* status,
    void* stream) noexcept;

// Seed candidates of retained ranking scores (one per query row, row =
// index; see cugeo_geometry_cudf_launch_retain_knn_bound_page). The count step finds the
// limit-th largest score with DeviceTopK and
// counts the rows at or above it; the select step stably compacts those rows
// (ascending) with their certificates. Ties at the cutoff are all retained, so
// the exact (certificate DESC, row ASC) order over the candidates yields the
// same seeds as ordering every row. Both steps share one scratch layout.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_upper_seed_scratch(
    std::uint64_t rows, std::uint64_t limit, std::uint64_t* scratch_bytes,
    void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_count_knn_upper_seed_candidates(
    double const* upper_bounds, std::uint64_t rows, std::uint64_t limit,
    std::uint64_t* candidate_count, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_select_knn_upper_seed_candidates(
    double const* upper_bounds, std::uint64_t rows, std::uint64_t limit,
    std::uint64_t candidates, std::uint64_t* candidate_rows,
    double* candidate_bounds, std::uint64_t* selected_count, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept;

// Classify retained ranking scores (row = index): a survivor is a nonseed row
// whose score is not finite or is at least the finite oriented threshold (the
// exact AVG threshold, negated for LOWER scores);
// equality is retained and counted. The classify step counts survivors so the
// caller can size the stable CCCL compaction of the select step exactly.
// Counts are device uint64 scalars.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_select_knn_upper_survivors_scratch(
    std::uint64_t rows, std::uint64_t* scratch_bytes,
    void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_classify_knn_upper_survivors(
    double const* upper_bounds, std::uint64_t rows,
    std::uint64_t const* sorted_seed_rows, std::uint64_t seed_count,
    double finite_threshold, std::uint8_t* flags,
    std::uint64_t* survivor_count, std::uint64_t* threshold_equal_count,
    void* scratch, std::uint64_t scratch_bytes, void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_select_knn_upper_survivors(
    std::uint8_t const* flags, std::uint64_t rows,
    std::uint64_t* selected_rows, std::uint64_t* selected_count,
    void* scratch, std::uint64_t scratch_bytes, void* stream) noexcept;

// Group-level certificates for SQL groups of several query rows
// (point_region_knn_groups.cu). Folds the retained ranking scores
// row_scores (row = index) of each group with max (or min) into group_keys,
// then writes scores (row_scores itself allowed): the group's first row
// carries the group score,
// widened for a multi-row AVG group (pairs_per_row = k; 0 for MIN and MAX,
// whose group value is one of its rows' values); every other row ranks below
// every group score. labels are validated group labels in [0, groups), every
// label with at least one row. An AVG (maximum, pairs_per_row = k) may pass
// group_sums (one double per group) to bound each multi-row group by the
// smaller of its rows' largest score and their directed-up mean score; the
// `members` rows of those groups are then listed by member_labels and
// member_rows (cugeo_geometry_cudf_launch_knn_group_members), member_sums holds a double
// per member, and scratch the members' scratch bytes. Without group_sums
// the members are unused.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_group_knn_scores(
    std::int32_t const* labels, std::uint64_t rows, std::uint64_t groups,
    bool maximum, std::uint64_t pairs_per_row, double const* row_scores,
    double* scores, std::uint64_t* group_keys, std::uint64_t* first_rows,
    std::uint32_t* group_rows, std::uint64_t members,
    std::int32_t const* member_labels, std::int32_t const* member_rows,
    double* member_sums, double* group_sums, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept;

// The rows of every group holding several rows: wide_rows (rows Int32)
// lists them ascending and *wide_count (device) receives their number;
// group_counts holds one UInt32 per group, overwritten.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_wide_group_rows_scratch(
    std::uint64_t rows, std::uint64_t* scratch_bytes, void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_knn_wide_group_rows(
    std::int32_t const* labels, std::uint64_t rows, std::uint64_t groups,
    std::uint32_t* group_counts, std::int32_t* wide_rows,
    std::uint64_t* wide_count, void* scratch, std::uint64_t scratch_bytes,
    void* stream) noexcept;

// Group members: member_rows lists the `members` wide_rows by ascending
// label (ascending rows within a label) and member_labels their labels,
// through one CCCL radix sort; wide_labels, member_labels and member_rows
// hold `members` Int32 each. The scratch also covers
// cugeo_geometry_cudf_launch_group_knn_scores' mean.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_group_members_scratch(
    std::uint64_t members, std::uint64_t groups, std::uint64_t* scratch_bytes,
    void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_knn_group_members(
    std::int32_t const* labels, std::uint64_t members, std::uint64_t groups,
    std::int32_t const* wide_rows, std::int32_t* wide_labels,
    std::int32_t* member_labels, std::int32_t* member_rows, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept;

// Flags (row_flags[row] = 1) every row of each group a selected row belongs
// to, unless an earlier retiring call already flagged that group
// (group_flags: 0 untouched, 2 retired; zero them before the first call).
// `retire` excludes this call's groups from later calls. flagged receives
// the flagged row count; a selected row out of range sets *status.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_flag_knn_group_rows(
    std::uint64_t const* selected, std::uint64_t count,
    std::int32_t const* labels, std::uint64_t rows, std::uint64_t groups,
    bool retire, std::uint32_t* group_flags, std::uint8_t* row_flags,
    std::uint64_t* flagged, std::uint32_t* status, void* stream) noexcept;

// Group labels for one non-NULL key column whose equality is bitwise: a
// stable CCCL radix sort of (key, row) pairs, then a scan of run heads.
// labels[row] is the row's group in key order, first_rows[group] its first
// row, and heads[rows - 1] the group count. sorted holds rows keys of
// `width` bytes; row_buffer, sorted_rows and heads hold rows Int32 each.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_query_knn_sorted_labels_scratch(
    std::uint32_t width, std::uint64_t rows, std::uint64_t* scratch_bytes,
    void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_label_knn_sorted_keys(
    void const* keys, std::uint32_t width, std::uint64_t rows, void* sorted,
    std::int32_t* row_buffer, std::int32_t* sorted_rows, std::int32_t* heads,
    std::int32_t* labels, std::int32_t* first_rows, void* scratch,
    std::uint64_t scratch_bytes, void* stream) noexcept;

// MAX / MIN group state (point_region_knn_extremum.cu): one 8-byte value per
// group holding the bits of its largest (smallest) distance. reset sets the
// fold identity; fold adds each value to its group and counts it, and a
// negative (-0 included), NaN or mislabelled value sets *status to the
// invalid-state code;
// select reads values[i] = extremum of group selected[i], setting the
// missing-value code for a group without values.
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_reset_knn_extrema(
    std::uint64_t* extrema, std::uint64_t groups, bool maximum,
    void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_fold_knn_extrema(
    std::int32_t const* labels, double const* values, std::uint64_t rows,
    std::uint64_t groups, bool maximum, double* counts,
    std::uint64_t* extrema, std::uint32_t* status, void* stream) noexcept;
extern "C" cugeo_geometry_cudf_status cugeo_geometry_cudf_launch_select_knn_extrema(
    std::uint64_t const* extrema, double const* counts, std::uint64_t groups,
    std::int32_t const* selected, std::uint64_t count, double* values,
    std::uint32_t* status, void* stream) noexcept;
