// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cugeo/geometry/cudf_interop/runtime/lifecycle.hpp>
#include <cugeo/geometry/cudf_interop/runtime/stream.hpp>

// Runtime relations (frames) and expression evaluation for the stage
// executor.
//
// A frame is a set of row-aligned columns plus the source row id of every
// row (UINT64, the tie-break and geometry lineage key). A geometry column
// borrows the provider geometry of its source and is aligned through the
// relation's row ids (or is one broadcast constant row); only a stage breaker
// copies the rows it keeps (stage_carried_geometry.hpp, provider-owned).
// Every other device allocation uses the query resource and the execution
// stream passed in Env; nothing consults a process-wide current resource.
//
// PAIRS frames (a SPATIAL_JOIN or KNN_JOIN page and the row-local stages over it) carry
// lineage: extra UINT64 id columns after row_ids (the join's left input ids
// are row_ids and its left lineage, then the right input's row ids and
// lineage), so row_ids + lineage identify a row uniquely. A geometry column
// names the id column that aligns it (GeometryColumn::lineage). Value
// columns of a join side are gathered lazily (Column::lazy): only a field a
// consumer evaluates is ever materialized.

#include "api_boundary.hpp"
#include "geometry_literal_materialization.hpp"
#include "execute_preflight.hpp"
#include "point_row_geometry.hpp"
#include "program_execution_schema.hpp"
#include "provider_lifecycle.hpp"
#include "stage_plan/stage_plan.hpp"
#include "streaming_ordered_limit_kernels.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>
#include <cuda/stream_ref>
#include <rmm/resource_ref.hpp>
#include <rmm/device_buffer.hpp>
#include <cugeo/geometry/cuda/api.h>
#include <cugeo/geometry/cuda/cuda_interop.h>

#include <cuda.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
class PreparedGeometryRegistry;
class CoordinateTransforms;
class PreparedGeometryState;
}

namespace cugeo::geometry::cudf::detail::stage {

struct Env;
class HullSpanEvents;
struct DeferredRowErrors;
struct RowErrorName;

// Geometry a stage breaker kept past the streamed chunks its rows came from
// (see stage_carried_geometry.hpp): an owned CugeoGeometryCuda geometry holding the
// row of each distinct aligning id. Geometry row = position of the frame's id
// in `ids` (ascending, unique).
struct CarriedGeometry final {
  struct Release final {
    void operator()(cugeo_geometry_cuda_geometry* geometry) const noexcept { cugeo_geometry_cuda_geometry_release(geometry); }
  };
  using Owned = std::unique_ptr<cugeo_geometry_cuda_geometry, Release>;
  std::shared_ptr<::cudf::column> ids;
  Owned geometry;
  cugeo_geometry_cuda_geometry_identity identity{};
};

// The rows of a geometry column whose decode admitted a malformed record as
// a NULL row (stage_row_errors.hpp): per decode and mark, the aligning ids of
// those rows (UINT64; the ids of the column's lineage slot, so they name the
// same rows after any filter, gather, slice, page, carry or merge) and the
// error a read of the column raises on them (rejected_rows,
// CUGEO_GEOMETRY_CUDF_REASON_INPUT_ROW_REJECTED, StatusError::row_rejection). A constant
// broadcast from such a row holds, per decode, the ids of the rows it was
// broadcast to (constant_rejections). A breaker keeps only the ids of the
// rows it keeps (compact_rejections).
struct RejectedRows final {
  struct Entry final {
    std::shared_ptr<::cudf::column> ids;
    StatusError error;
  };
  std::vector<Entry> entries;
};

// The extraction failure word remains live until its producer stream has
// passed the call. identity and row facts are known before device completion.
struct PendingGeometry final {
  cugeo_geometry_cuda_geometry_identity identity;
  rmm::device_buffer failure;
  bool inspected{};
};

struct GeometryColumn final {
  cugeo_geometry_cuda_geometry* handle{};
  // Original uint64 source positions for a bounded paired occurrence Read.
  // The execution binding retains the immutable Arrow storage, source and
  // readiness event through execution-stream retirement.
  std::shared_ptr<::cudf::column_view const> occurrences;
  // Source row id of geometry row 0, and the geometry's row count.
  std::uint64_t base_first_row{};
  std::uint64_t rows{};
  std::uint32_t kind{};         // CUGEO_GEOMETRY_CUDA_POINT, CUGEO_GEOMETRY_CUDA_REGION or CUGEO_GEOMETRY_CUDA_WKB
  std::uint32_t family_mask{};  // observed families, or conservative pending bounds (CUGEO_GEOMETRY_CUDF_FAMILY_* bits)
  bool constant{};
  // A constant SQL NULL (the zero-or-one side was empty, or a NULL value).
  bool null_constant{};
  std::uint64_t constant_row{};
  // A streamed chunk's geometry that crossed a stage breaker: the chunk is
  // gone, so any later use is NotExecutable (stream contract).
  bool unavailable{};
  // The frame ids that align geometry rows with relation rows: 0 = row_ids,
  // k = Frame::lineage[k - 1]. Geometry row = id - base_first_row. On a
  // constant they align only its rejection.
  std::uint32_t lineage{};
  // Borrowed from a streamed chunk (its Read): does not survive a breaker.
  // A PAIRS page of a stream-driven join also carries the resident region
  // geometry, which does.
  bool streamed{};
  // Carried rows (owned; handle = carried->geometry): aligned through the
  // ids column named by `lineage`, searched in carried->ids, never dense.
  std::shared_ptr<CarriedGeometry const> carried;
  // Rows derived one for one from another geometry column's rows (ST_Centroid,
  // ST_Envelope, ST_Buffer: stage_geometry_functions.cpp), aligned exactly as
  // that column: owns the handle unless the rows are carried.
  std::shared_ptr<cugeo_geometry_cuda_geometry> derived;
  // A resident Read's geometry, borrowed from the execution's binding, which
  // outlives every copy of the column: a token those copies share, so a live
  // token marks `handle` as unreleased (Env::topology_operands). Null on
  // streamed and partitioned rows; a `carried` or `derived` owner takes
  // precedence.
  std::shared_ptr<void const> borrowed;
  std::shared_ptr<PendingGeometry> pending;
  // Rows computed for the rows of the relation an expression was evaluated
  // over, in order (the overlays: stage_geometry_overlay.cpp): geometry row
  // i is relation row i. `carried` holds them with fresh ids that no frame
  // holds yet; a frame keeping the column adds them as a lineage slot
  // (keep_positional), after which the column is ordinary carried geometry.
  // A NULL constant may carry fresh ids the same way, with `carried` holding
  // ids and no geometry: the result of a geometry CASE over rows that select
  // no geometry, or of an overlay of row-varying operands over rows with no
  // present operand, kept as a lineage slot like the positional results of
  // its other pages (pending_null_ids). A NULL constant broadcast from a row of
  // carried geometry keeps that geometry and is no such column.
  bool positional{};
  // The prepared geometry object whose geometry `handle` is, when the
  // input bound it (cugeo_geometry_cudf_prepared_geometry_desc): a region index over a
  // frame dense over `handle` is the object's retained one.
  std::shared_ptr<PreparedGeometryState> prepared;
  // Rows a decode rejected that no read of the field has evaluated yet
  // (evaluate); null on every other column (stage_row_errors.hpp,
  // consume_rejected_rows).
  std::shared_ptr<RejectedRows const> rejected;
  // Rows of a typed input of unknown CRS (or a selection, merge or overlay
  // holding them): a uniform identity labels only this geometry's rows, not
  // the column. A selection or breaker merge with rows of another label holds
  // the labels per value (gathered_identity); a streamed Read's chunks need
  // not agree on one.
  bool unconstrained_labels{};
};

// Whether `geometry` aligns with its frame's rows through the id column of
// its lineage slot (geometry_ids), so a frame op that keeps rows keeps that
// column: an available geometry that is not constant, or a constant that
// carries a rejection.
[[nodiscard]] inline bool aligns_through_ids(GeometryColumn const& geometry) noexcept {
  return !geometry.unavailable && (!geometry.constant || geometry.rejected != nullptr);
}

// Resolves pending metadata at a blocking SDK consumer's batch decision.
void inspect_pending_geometry(Env& env, GeometryColumn const& geometry);

struct LazyGather;
class StageRuntime;

struct DeferredColumn final {
  std::size_t stage{kNone};
  std::size_t ordinal{kNone};
  ValueType type{};
  std::uint32_t layout{};
  bool geometry{};
  // Without `presence`, all rows have `present`; otherwise nonnullable BOOL8.
  bool present{true};
  std::shared_ptr<::cudf::column> presence;
};

// A geometry an expression computes from constant geometry operands (a
// constant pair's overlay; a constant's centroid, envelope or buffer): a
// function of the expression, its call's parameters (`variant`) and each
// operand's handle and constant row. Unused operand slots are null.
struct ConstantGeometryKey final {
  Expr const* expression{};
  std::uint64_t variant{};
  std::array<cugeo_geometry_cuda_geometry const*, 2> handles{};
  std::array<std::uint64_t, 2> rows{};
  auto operator<=>(ConstantGeometryKey const&) const = default;
};

struct Column final {
  enum class Kind : std::uint8_t { kValue, kScalar, kGeometry, kDeferred };
  Kind kind{Kind::kValue};
  // kValue: `view` is row-aligned; `owned` keeps owned storage alive (null
  // when the view borrows a bound input table).
  std::shared_ptr<::cudf::column> owned;
  ::cudf::column_view view;
  // kScalar: a row-invariant value (possibly invalid = SQL NULL).
  std::shared_ptr<::cudf::scalar> scalar;
  GeometryColumn geometry;
  // kValue gathered on first use: `view` stays empty and `lazy` holds the
  // source column and the INT32 map (see resolved()). Copies share the
  // gathered cache, so a frame's column is gathered at most once.
  std::shared_ptr<LazyGather> lazy;
  // Positional row-error names and their owned evaluation witnesses. A
  // field read consumes them; row transforms carry them with the values.
  std::shared_ptr<::cudf::column> errors;
  std::shared_ptr<std::vector<RowErrorName> const> error_list;
  DeferredColumn deferred;
  std::uint32_t wkb_declared_family_mask{};
  std::optional<std::uint32_t> wkb_lineage;
  std::shared_ptr<::cudf::scalar> wkb_source_row;
};

struct LazyGather final {
  Column source;  // kValue, never itself lazy
  std::shared_ptr<::cudf::column> map;  // INT32 positions into `source`
  std::shared_ptr<::cudf::column> cache;
};

// A placeholder for an unread field ordinal, without a row-aligned value.
[[nodiscard]] inline bool absent_column(Column const& column) noexcept {
  return column.kind == Column::Kind::kValue && column.lazy == nullptr &&
         column.view.type().id() == ::cudf::type_id::EMPTY;
}

// A computed constant geometry (`value`), the operands its key names, and an
// overlay's contact flag when its key asked for one (`contacts`).
// No handle a key names is released, and its address reused for other rows,
// while the entry lives: `operands` keeps owned handles (`derived`,
// `carried`) alive; every other keyed handle (a literal's, a resident
// input's) lives for the whole execution; a streamed or partitioned
// operand's handle is never keyed (constant_geometry_key).
struct ConstantGeometry final {
  Column value;
  std::vector<GeometryColumn> operands;
  std::shared_ptr<::cudf::column const> contacts;
};

struct Frame final {
  ::cudf::size_type rows{};
  std::vector<Column> columns;
  // Source row ids, UINT64, non-null, `rows` entries.
  std::shared_ptr<::cudf::column> row_ids;
  // PAIRS lineage id columns (UINT64, `rows` entries each; see above), and
  // the ids of positional geometry a Project kept (keep_positional).
  std::vector<std::shared_ptr<::cudf::column>> lineage;
  // Set when row_ids == [dense_first, dense_first + rows) (never with PAIRS
  // lineage).
  std::optional<std::uint64_t> dense_first;
  // A distance its producer computed, carried by the frames derived from the
  // producer's row by row (FILTER, PROJECT, SORT, TOP_K, LIMIT) (FLOAT64,
  // `rows` entries), and the producer relation: a KNN_JOIN page's exact
  // planar pair distances (NULL only for a pair with a NULL or EMPTY
  // operand, which a KNN join ranking them last emits; Expr::knn_join), or
  // the distance a FILTER's ST_DWithin conjunct published for each row it
  // kept (Expr::dwithin_filter). Null / kNone elsewhere.
  std::shared_ptr<::cudf::column> distance;
  std::size_t distance_source{kNone};
  // Unresolved row membership: INT64 names, zero on known rows, otherwise
  // k << 32 | p names row p of row_error_list[k - 1]'s owned witness.
  // Row transforms preserve these positions; definite filters can reject
  // them, and selection boundaries consume the names they require.
  std::shared_ptr<::cudf::column> row_errors;
  std::shared_ptr<std::vector<RowErrorName> const> row_error_list;
  // Borrows a streamed chunk: must not outlive the chunk.
  bool streamed{};
};

// The point-pair metric values one PROJECT measured over its input frame
// `frame`, one per slot (Expr::point_pair_metric), sized to
// StagePlan::point_pair_metrics() before the Project's items evaluate. Holds
// only values computed outside row-error mode, which therefore hold no row
// error.
struct PointPairMetricShare final {
  Frame const* frame{};
  std::vector<std::optional<Column>> values;
};

struct StageFaults final {
  // Every SPATIAL_JOIN run takes its default pairs, never a strategy its
  // join condition admits (SpatialJoinRegion::keyed, point_equality).
  bool default_join_strategies{};
  // Make every overlap-area measurement of more than this many pairs refuse
  // as CUGEO_GEOMETRY_CUDA_CAPACITY does without calling the SDK, so measuring
  // fewer pairs succeeds; 0 = off.
  std::uint64_t overlap_area_pairs{};
  // Fail the Nth cuda-provider call (1-based); 0 = off. The failure is
  // terminal: no SDK status is returned that a driver retries, and the SDK
  // is not called. A call announced through Env::spatial_call throws as
  // fail_spatial_as says: kCapacity a StatusError of CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
  // kDeviceFault a StatusError of map_spatial_status(CUGEO_GEOMETRY_CUDA_DEVICE_ERROR)
  // (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE), kHostAllocation a HostAllocationFailed
  // (CUGEO_GEOMETRY_CUDF_HOST_ALLOCATION_FAILED). A routed operation table's call
  // (stage_injected_ops.hpp) returns CUGEO_GEOMETRY_CUDA_BAD_DESCRIPTOR, which no driver
  // retries, and its caller then throws CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED whatever
  // fail_spatial_as says.
  enum class Failure : std::uint8_t { kCapacity, kDeviceFault, kHostAllocation };
  std::uint64_t fail_spatial_call{};
  Failure fail_spatial_as{Failure::kCapacity};
  std::uint64_t spatial_calls{};
  // The spatial_calls number of the gather of Point-layout conversion number
  // point_operand_skip (0-based, point_operand) while fail_spatial_call is
  // nonzero; 0 before it runs. point_operand_gathers counts the conversions
  // passed until then.
  std::uint64_t point_operand_skip{};
  std::uint64_t point_operand_gathers{};
  std::uint64_t point_operand_call{};
  // Make every Point-layout conversion (point_operand) of more than this many
  // rows refuse as CUGEO_GEOMETRY_CUDA_CAPACITY does (CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED) without calling
  // the SDK, so a retry that converts fewer rows succeeds; 0 = off.
  std::uint64_t point_operand_rows{};
  // Make every device allocation of more than this many bytes for a
  // Point-layout conversion's row map (point_operand) fail as out of device
  // memory (rmm::out_of_memory); 0 = off.
  std::uint64_t point_operand_map_bytes{};
  // Make every device allocation of more than this many bytes for a
  // first-match region-pair cursor's refused id arrays fail as out of device
  // memory (rmm::out_of_memory); 0 = off.
  std::uint64_t refused_ids_bytes{};
  // The provider function of the failed call when a driver's routed
  // operation table (stage_injected_ops.hpp) made it; null otherwise.
  void const* failed_provider_call{};
  // Make SPATIAL_JOIN pair-cursor, KNN_JOIN nearest-cursor and
  // SPATIAL_JOIN / point-pair metric cursor advances number
  // [first, first + count) (1-based, counted over the execution) report
  // CUGEO_GEOMETRY_CUDA_CAPACITY without calling the SDK, exercising the real
  // page-halving retry; 0 = off.
  std::uint64_t pair_capacity_first{};
  std::uint64_t pair_capacity_count{};
  std::uint64_t pair_advances{};
  // Make SPATIAL_JOIN classification attempts [first, first + count)
  // (1-based, counted over the execution) decline as cugeo-geometry-cuda does for
  // an unsupported request, so the pair cursor takes over; 0 = off.
  std::uint64_t classify_decline_first{};
  std::uint64_t classify_decline_count{};
  std::uint64_t classify_attempts{};
};

// A geometry's owner (handle) and version (identity): what an index over all
// of its rows, without group keys, depends on (Env::region_indexes).
struct RegionIndexKey final {
  cugeo_geometry_cuda_geometry const* geometry{};
  std::uint64_t hi{};
  std::uint64_t lo{};
  std::int32_t srid{};
  cugeo_geometry_cuda_assurance assurance{};
  friend bool operator<(RegionIndexKey const& left, RegionIndexKey const& right) noexcept {
    return std::tie(left.geometry, left.hi, left.lo, left.srid, left.assurance) <
           std::tie(right.geometry, right.hi, right.lo, right.srid, right.assurance);
  }
};

struct Env final {
  StagePlan const& plan;
  ProgramExecutionSchema const& schema;
  ::cuda::stream_ref stream;
  rmm::device_async_resource_ref mr;
  // Query-backed mr: owns its reservation and physical context. Empty for
  // resources whose lifetime is owned by the enclosing caller.
  std::shared_ptr<void> resource_owner;
  // Takes a stage's device lease whose release failed: the native context's
  // account (NativeContextState::retained_leases()), which the context's
  // next execution retries and its retirement ends; an Env built outside a
  // native context names retained_device_leases() unowned.
  RetainedLeases retained_leases;
  cugeo_geometry_cuda_context* spatial{};
  CUcontext cuda_context{};
  std::int32_t device_ordinal{};
  StageFaults* faults{};
  // Geometry literals materialized once per execution, by op index.
  std::map<std::size_t, MaterializedGeometryLiteral> literals;
  // Spatial telemetry.
  std::uint64_t spatial_calls{};
  std::uint64_t spatial_peak_bytes{};
  // Quarantines the native context's pending work (quarantine_state): a
  // checked gather calls it with a closure it cannot retire.
  void (*quarantine_work)(void*) noexcept {};
  void* quarantine_state{};
  // Point metric cursors over per-row Points against a constant Point (the
  // ST_Distance and ST_DWithin values of the generic evaluator, metric_rows)
  // and their page capacity halvings after CUGEO_GEOMETRY_CUDA_CAPACITY; FILTER frames
  // that published their ST_DWithin conjunct's distance; and ST_Distance
  // evaluations over rows that read a published distance, or that measured
  // a per-row operand against a constant one (spatial_distance).
  struct PointMetricScans final {
    std::uint64_t scans{};
    std::uint64_t capacity_retries{};
    std::uint64_t published{};
    std::uint64_t reused{};
    std::uint64_t measured{};
  } point_metric;
  // The FILTER conjunct whose distance apply_filter is capturing for the
  // frame it filters (Relation::distance_conjunct), and that frame's row
  // count. The conjunct's point metric scan over exactly those rows stores
  // its per-row distance (NULL where the scan emitted none); a second store,
  // or one over other rows, withdraws it.
  struct DistanceCapture final {
    std::size_t conjunct{kNone};
    ::cudf::size_type rows{};
    std::shared_ptr<::cudf::column> distance;
    bool withdrawn{};
  } distance_capture;
  // The rows the consumers of the join being run still need before they
  // stop it (its breakers are all full LIMITs), or 0 when some consumer
  // reads every page. Set by the stage runtime as each join's page loop starts.
  std::uint64_t join_stop_rows{};
  // SPATIAL_JOIN paging: the page capacity in pairs (0 = derive from
  // page_bytes()), the relational budget in bytes, and telemetry.
  std::uint64_t spatial_join_page_capacity{};
  std::uint64_t relational_budget_bytes{};
  struct SpatialJoins final {
    std::uint64_t runs{};
    // Completed join-owned SDK work, including indexed residuals.
    std::uint64_t candidate_pairs{};
    std::uint64_t refinement_pairs{};
    std::uint64_t exact_match_pairs{};
    void add_pairs(std::uint64_t candidates, std::uint64_t refinements,
                   std::uint64_t matches) noexcept {
      candidate_pairs += candidates;
      refinement_pairs += refinements;
      exact_match_pairs += matches;
    }
    // Pages and pairs emitted (after the residuals the region index serves,
    // before those evaluated per pair). A region side whose rows
    // repeat expands each cursor pair to every frame row of its region, so
    // `pairs` counts the expanded pairs and `index_pairs` the cursor's.
    std::uint64_t pages{};
    std::uint64_t pairs{};
    std::uint64_t index_pairs{};
    // The largest emitted page (pairs before residuals).
    std::uint64_t max_page_pairs{};
    std::uint64_t index_preparations{};
    std::uint64_t capacity_retries{};
    std::uint64_t compacted_point_runs{};
    // Batches of a compacted run expanded to the size their classification
    // counted, without reading it back.
    std::uint64_t counted_expansions{};
    std::uint64_t first_page_capacity{};
    // The smallest page bound (pairs) any run opened with; 0 before the
    // first.
    std::uint64_t min_page_bound{};
    // Pairs that passed every residual conjunct, and runs a satisfied
    // consumer stopped early.
    std::uint64_t residual_pairs{};
    std::uint64_t early_stops{};
    // LEFT joins: preserved rows emitted null-extended, and their pages
    // (also counted in `pages`).
    std::uint64_t unmatched_rows{};
    std::uint64_t unmatched_pages{};
    // Points classified by cugeo-geometry-cuda's per-Point classification (each
    // distinct Point of a run once), classifications it declined, and runs
    // (or run remainders) served by the pair cursor.
    std::uint64_t classified_points{};
    std::uint64_t classify_declines{};
    std::uint64_t cursor_runs{};
    // Classification slices re-classified in halves because their pairs
    // exceeded the page budget.
    std::uint64_t classify_splits{};
    // cugeo-geometry-cuda's Point ordering of those classifications: row pages it
    // was built in, and classifications that ran unordered because not
    // even a paged ordering fit.
    std::uint64_t point_order_pages{};
    std::uint64_t point_order_declines{};
    // Residual conjuncts served by the prepared region index
    // (stage_join_residual.hpp): driving batches filtered, the distinct
    // second Points they classified, the (Point, region) pairs that
    // classification produced and the largest slice of them, and the
    // driving pairs rejected.
    std::uint64_t indexed_residual_batches{};
    std::uint64_t indexed_residual_points{};
    std::uint64_t indexed_residual_pairs{};
    std::uint64_t indexed_residual_max_pairs{};
    std::uint64_t indexed_residual_rejects{};
    // Point x Point ST_DWithin runs served by the Point grid's cursor (also
    // counted in cursor_runs).
    std::uint64_t grid_runs{};
    // Region-pair cursors of region x region runs (one per run, and one more
    // for a pair run that a numeric refusal sends to first match) and the
    // probe-side indexes the runs prepared (one per run; the resident side's
    // is counted in index_preparations).
    std::uint64_t region_pair_runs{};
    std::uint64_t probe_index_preparations{};
    // Region x region SEMI / ANTI runs whose cursor stops each preserved row
    // at its first match (also counted in region_pair_runs).
    std::uint64_t region_first_match_runs{};
    // Runs that took a strategy read from the join condition at admission
    // (SpatialJoinRegion): keyed self-pairs over one index (also counted in
    // region_pair_runs), and the Point equality join.
    std::uint64_t keyed_runs{};
    std::uint64_t point_equality_runs{};
    // Host reads of the Point equality join's pair count: one per run.
    std::uint64_t point_equality_reads{};
    // Most Point equality pairs held at once: at most the page bound.
    std::uint64_t point_equality_max_pairs{};
    // Successful EXISTS selections, observed witness work, SDK kernel
    // launches and synchronous scalar device-to-host reads, and peak SDK
    // selection scratch (bytes), excluding the retained region index.
    std::uint64_t existence_runs{};
    std::uint64_t existence_candidates{};
    std::uint64_t existence_refinements{};
    std::uint64_t existence_kernel_launches{};
    std::uint64_t existence_scalar_reads{};
    std::uint64_t existence_scratch_bytes{};
  } spatial_join;
  // EQUI_JOIN: runs, build-side hash tables built (one per join per
  // execution) and those built on the left input, pages and pairs emitted
  // (before residuals), runs a
  // satisfied consumer stopped early, and probe row ranges run again as two
  // halves because their count or retrieval ran out of device memory.
  struct EquiJoins final {
    std::uint64_t runs{};
    std::uint64_t builds{};
    std::uint64_t left_builds{};
    std::uint64_t pages{};
    std::uint64_t pairs{};
    std::uint64_t early_stops{};
    std::uint64_t probe_splits{};
  } equi_join;
  // Keyed state (KeyedSpool, SpoolSet, MergingSpool) and hull member
  // reductions: grouped Point hull vertex selections run, the partition
  // bits the state ended with (0: never partitioned), rows and bytes spilled
  // to the host, the partition ranges the finish ran, the finish steps
  // narrowed after running out of device memory (SpoolSet::finish_next) and
  // the ranges of several groups finished in parts past the deepest range;
  // range re-splits (a range split by more hash bits) and the deepest
  // range's bits; merges and reductions abandoned for device memory or
  // spatial SDK capacity (their rows stay as they were); frame steps run
  // again after spilling state for want of device memory; group and route
  // splits; grouped hull-area calls split in half when they did not fit
  // (grouped_hull_areas); spills and splits that ran out of device memory part way and
  // were undone; a generic AGGREGATE's finish parts folded into the
  // AGGREGATE or resident TOP_K that consumes it as each was finalized, and
  // the most finish parts a generic AGGREGATE's finish held at once to
  // concatenate them (a finish that folds its parts holds none). The merging
  // spools' streamed merges (MergingSpool): merges of a range past the merge
  // limit, the batches they merged, batches of a single row wider than the
  // limit left unmerged, and the most bytes one merge that completed merged
  // at once.
  struct Hulls final {
    std::uint64_t reductions{};
    std::uint64_t partition_bits{};
    std::uint64_t spilled_rows{};
    std::uint64_t spilled_bytes{};
    std::uint64_t finish_ranges{};
    std::uint64_t finish_narrowings{};
    std::uint64_t parted_finishes{};
    std::uint64_t splits{};
    std::uint64_t max_depth{};
    std::uint64_t abandoned_reductions{};
    std::uint64_t room_retries{};
    std::uint64_t group_splits{};
    std::uint64_t route_splits{};
    std::uint64_t area_splits{};
    std::uint64_t failed_spills{};
    std::uint64_t folded_parts{};
    std::uint64_t held_parts{};
    std::uint64_t merge_batched_reductions{};
    std::uint64_t merge_reduction_batches{};
    std::uint64_t merge_skipped_reductions{};
    std::uint64_t merge_max_reduced_bytes{};
    // Group key labelling (KeyDictionary): frames labelled through a lazy
    // gather's map, frames looked up row by row, the dictionary's largest
    // size in key tuples, the tuples copied into its key levels, the levels
    // built (new and merged), the host reads its lookups made (one per
    // looked-up frame or labelled source), and the aggregates whose
    // dictionary could not stay resident, so their keys went by value.
    std::uint64_t label_mapped{};
    std::uint64_t label_lookups{};
    std::uint64_t label_tuples{};
    std::uint64_t label_indexed{};
    std::uint64_t label_levels_built{};
    std::uint64_t label_host_reads{};
    std::uint64_t label_unresident{};
    // The most frames a TOP_K's winners (TopKWinners) held at once.
    std::uint64_t top_k_held_parts{};
    // When `timed` (the query profile is on), nanoseconds between events the
    // execution stream reached (HullSpan, stage_hull_span.hpp): the frames a
    // generic AGGREGATE breaker folds (their keys, aggregates, members and the
    // relief they run); the routing of added or split rows to their ranges;
    // the relief after each frame (partition, re-splits, reductions before a
    // spill, spills); vertex reductions and merges; range splits; spill
    // writes, and spill read-backs with their bytes; and the grouped
    // hull-area calls. A span counts every span it holds.
    std::uint64_t fold_ns{};
    std::uint64_t route_ns{};
    std::uint64_t relieve_ns{};
    std::uint64_t reduce_ns{};
    std::uint64_t split_ns{};
    std::uint64_t spill_ns{};
    std::uint64_t read_ns{};
    std::uint64_t read_bytes{};
    std::uint64_t area_ns{};
    bool timed{};
    // When `timed`, the spans recorded and not yet added to the counters
    // above (settle_hull_spans, stage_hull_span.hpp).
    std::shared_ptr<HullSpanEvents> span_events;
  } hull;
  // KNN_JOIN paging (the page capacity in pairs, 0 = derive from the
  // relational budget) and telemetry: runs, pages and pairs emitted, pairs
  // the SDK cursor returned (before a repeated target side expands them),
  // target index preparations, capacity halvings, runs over a compacted
  // query domain, the first run's cursor capacity and the largest page,
  // cursor batches that reached the ranked emitter, and the ranked page
  // boundary searches and their host readbacks (one of each per ranked batch)
  // and the values read back (the batch's pair rows); under the test hook
  // knn_join_count_page_nulls, the pages whose distance null count was
  // counted and those whose reported null count differs from it. Over a
  // partitioned target (stage_knn_partitions.hpp): the partitions searched,
  // the runs after the first whose query frame had no row and searched none,
  // and the candidate pages merged; when `timed` (the query profile is on),
  // the time of those merges and of the partition searches, merges
  // included, each measured between stream synchronizations. Also the SDK
  // cursors whose telemetry reported each cugeo_geometry_cuda_candidate_strategy at
  // creation (kStrategyNames).
  std::uint64_t knn_join_page_capacity{};
  struct KnnJoins final {
    std::uint64_t runs{};
    std::uint64_t pages{};
    std::uint64_t pairs{};
    std::uint64_t cursor_pairs{};
    std::uint64_t index_preparations{};
    // Target operand evaluations: one per resident target frame.
    std::uint64_t target_evaluations{};
    std::uint64_t capacity_retries{};
    std::uint64_t compacted_query_runs{};
    std::uint64_t first_page_capacity{};
    std::uint64_t max_page_pairs{};
    std::uint64_t ranked_batches{};
    std::uint64_t boundary_searches{};
    std::uint64_t boundary_readbacks{};
    std::uint64_t boundary_entries{};
    std::uint64_t null_counted_pages{};
    std::uint64_t null_count_mismatches{};
    std::uint64_t target_partitions{};
    std::uint64_t empty_query_runs{};
    std::uint64_t candidate_merges{};
    std::uint64_t candidate_ns{};
    std::uint64_t partition_ns{};
    bool timed{};
    // The profile name of each cugeo_geometry_cuda_candidate_strategy a nearest cursor
    // reports, by value; null where it reports none.
    static constexpr std::array<char const*, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_MORTON_LEAVES + 1>
        kStrategyNames{"none", "binary_bvh", nullptr, nullptr, "morton_leaves"};
    std::array<std::uint64_t, kStrategyNames.size()> strategies{};
  } knn_join;
  // Row orders sorted for SORT, TOP_K and WINDOW, and rank columns WINDOW
  // wrote (ranking functions and ordinal ranks).
  std::uint64_t row_sorts{};
  std::uint64_t rank_columns{};
  // Id columns (row ids and lineage) slice_relation wrote.
  std::uint64_t sliced_id_columns{};
  // KNN_JOIN group bound telemetry: frames the branch-and-bound answered,
  // frames whose TopK came from DEFAULT's pairs (a kernel decline or an
  // unmet frame precondition), kernel declines, runs left to DEFAULT
  // (every group delivered unpruned), the replay's repeated-key rows kept
  // for its final SHORTCUT and those delivered unpruned, the
  // branch-and-bound's target index preparations (contracts/knn-join.md),
  // and why runs were left to DEFAULT (null when none was).
  struct KnnTopKs final {
    std::uint64_t fast_frames{};
    std::uint64_t generic_frames{};
    std::uint64_t kernel_declines{};
    std::uint64_t full_state_frames{};
    std::uint64_t replay_kept_rows{};
    std::uint64_t replay_folded_rows{};
    std::uint64_t index_preparations{};
    char const* generic_reason{};
  } knn_top_k{};
  // Geometry rows carried through stage breakers (see carry_geometry).
  std::uint64_t carried_geometry_rows{};
  // Rows ST_ConvexHull was derived for (derived_geometry), and of them the
  // rows measured from published hull-member lists (hull_member_list_areas).
  std::uint64_t convex_hull_rows{};
  std::uint64_t hull_list_rows{};
  // Breaker merges of Point-layout and region-layout parts, gathered into the
  // region layout (merge_geometry).
  std::uint64_t region_layout_merges{};
  // The union of the families (CUGEO_GEOMETRY_CUDF_FAMILY_* bits) of the columns breakers
  // merged (merge_geometry).
  std::uint32_t merged_families{};
  // Region-layout operands of Point consumers read as Point-layout geometry
  // over their evaluated rows (point_operand), and those whose conversion
  // left their general path to answer (point_operand_or_decline).
  std::uint64_t point_layout_conversions{};
  std::uint64_t point_layout_declines{};
  // Operands evaluated over a row subset because an AND / OR, CASE arm or
  // earlier qual guards a call that can raise (stage_guarded_eval.hpp), and
  // the host reads of those subsets' row counts.
  std::uint64_t guarded_evaluations{};
  std::uint64_t guarded_reads{};
  // Producer frames a fused chain's segments ran (stage_segment_run.hpp), and
  // those a chain with segments ran DEFAULT.
  std::uint64_t segment_frames{};
  std::uint64_t segment_declined_frames{};
  // A fused chain's row selections (true_positions, one host read each),
  // lazy gather maps composed with a selection, and PROJECTs evaluated again
  // over a TOP_K's candidates' frame rows.
  std::uint64_t segment_selections{};
  std::uint64_t segment_maps_composed{};
  std::uint64_t segment_replayed_projects{};
  // The most rows one ST_X / ST_Y coordinate gather read.
  std::uint64_t point_coordinate_rows{};
  // Row-error mode (stage_row_errors.hpp): one byte per row of the frame
  // being evaluated, which a call that raises a row error sets instead of
  // raising; the call yields NULL there. Null outside row-error mode.
  std::uint8_t* row_errors{};
  // In defer_row_errors' second run, where each deferred item records the
  // rows it raised on (deferred_value). Null elsewhere.
  DeferredRowErrors* deferred_row_errors{};
  // Per-pair predicates between two per-row operands (pairwise_predicate),
  // each one SDK call over device row maps: calls, pairs, the h2d_bytes
  // their cugeo_geometry_cuda_stats reported, and the calls the Point kernels served
  // (cugeo_geometry_cuda_evaluate_pairing_device).
  struct PairPredicates final {
    std::uint64_t calls{};
    std::uint64_t pairs{};
    std::uint64_t h2d_bytes{};
    std::uint64_t point_calls{};
  } pair_predicates{};
  // Salt of every Point geometry this execution derives (compacted join
  // sides, carried breaker rows): each gets a distinct identity.
  std::uint64_t derived_geometries{};
  // The next id of a positional geometry row (GeometryColumn::positional):
  // unique within the execution.
  std::uint64_t positional_ids{};

  // Device bytes the execution may still allocate now: the relational
  // envelope's headroom or the device's free memory (with the device
  // pool's reserve), whichever is smaller. Null: unknown, read as the
  // device's free memory. Throws what device_free_bytes throws.
  std::uint64_t (*device_headroom)(void* state) {};
  void* device_headroom_state{};
  // Device bytes a page may plan on now (page_bytes): the relational
  // envelope's headroom and, under a device memory limit, the context's
  // (its sampled reading); without a limit the envelope alone, as the
  // relational budget, so no device memory is read per run. Null: read as
  // device_headroom. Its state is device_headroom_state.
  std::uint64_t (*page_headroom)(void* state) {};
  // Returns the device pool's reserve to the device (for work that cannot
  // allocate from the pool: the spatial SDK), and the bytes returned. Null:
  // no pool. Its state is device_headroom_state.
  std::uint64_t (*release_device_reserve)(void* state) noexcept {};
  // Device bytes the largest streamed chunk read so far produced (0 for a
  // complete input). The next chunk is read outside the execution's
  // resources while the breakers' state stays resident, so the state must
  // leave room for it.
  std::uint64_t input_read_bytes{};
  // The SDK point-pair metric: the page capacity in rows (0 = derive from
  // the relational budget), the values the PROJECT being evaluated shares
  // (null outside one), and telemetry: measurements over a dense sub-range of
  // the operands (direct) or over compacted Points, SDK pages and capacity
  // halvings.
  std::uint64_t point_pair_metric_page_capacity{};
  PointPairMetricShare* point_pair_metric_share{};
  struct PointPairMetrics final {
    std::uint64_t direct_measurements{};
    std::uint64_t compacted_measurements{};
    std::uint64_t pages{};
    std::uint64_t capacity_retries{};
  } point_pair_metric{};
  // ST_Area(ST_Intersection(a, b)) measured without writing the
  // intersection (stage_geometry_overlay.cpp): SDK calls and the pairs they
  // measured.
  struct OverlapAreas final {
    std::uint64_t calls{};
    std::uint64_t pairs{};
    // Ranges measured again in halves after CUGEO_GEOMETRY_CUDA_CAPACITY.
    std::uint64_t splits{};
  } overlap_areas{};
  // Region-pair cursors (cugeo_geometry_cuda_region_pair_cursor_create) the execution
  // opened: a region x region SPATIAL_JOIN's, a topology predicate's against a
  // constant region (stage_region_predicates.cpp, through region_pair_source).
  // Also the cursors whose telemetry reported each
  // candidate strategy and decline (indexed by cugeo_geometry_cuda_candidate_strategy and
  // cugeo_geometry_cuda_candidate_decline), and the host time of their create and advance
  // calls.
  struct RegionPairCursors final {
    // The profile name of each cugeo_geometry_cuda_candidate_strategy and
    // cugeo_geometry_cuda_candidate_decline, by value; null where the enum defines none.
    static constexpr std::array<char const*, CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE + 1>
        kStrategyNames{"none", "binary_bvh", "packed_str", "quadtree"};
    static constexpr std::array<char const*, CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED + 1>
        kDeclineNames{"none",  nullptr,           "nonfinite",          "capacity",
                      "empty", "degenerate_extent", "construction_failed"};
    // Whether `entry` is `name`; a null entry names nothing.
    static constexpr bool named(char const* entry, std::string_view name) {
      return entry != nullptr && std::string_view{entry} == name;
    }
    std::uint64_t opened{};
    std::array<std::uint64_t, kStrategyNames.size()> strategies{};
    std::array<std::uint64_t, kDeclineNames.size()> declines{};
    double ms{};
  } region_pair_cursors{};
  // The context's prepared geometry objects, which a Read's bound geometry
  // is looked up in (null: none), and the region indexes a prepared
  // object's retained index served instead of a preparation.
  PreparedGeometryRegistry const* prepared_geometries{};
  std::uint64_t prepared_index_hits{};
  // The region indexes this execution prepared over every row of a
  // geometry without group keys (RegionIndex::prepare, IndexSharing::kShare),
  // by the geometry's handle and identity: while one has a holder, a
  // RegionIndex of the same geometry takes it instead of preparing another.
  // An entry leaves with its index's last holder, so the map holds live
  // indexes only; `region_index_peak` is its largest size.
  // `region_index_sharing` off (a test hook) prepares one per holder.
  std::map<RegionIndexKey, std::weak_ptr<cugeo_geometry_cuda_index>> region_indexes{};
  std::size_t region_index_peak{};
  bool region_index_sharing{true};
  // The context's SRID catalog and coordinate operations (null: none), which
  // ST_Transform evaluates through.
  CoordinateTransforms const* coordinate_transforms{};
  // The context's maximum_rows, its cugeo-geometry-cuda context's output row
  // budget: the most rows one cugeo-geometry-cuda call returns; 0 = unbounded.
  std::uint64_t maximum_rows{};

  // Value literals' scalars, and literals normalized as comparison operands
  // (by expression index and decimal scale), built once per execution.
  std::map<std::size_t, std::shared_ptr<::cudf::scalar>> literal_scalars{};
  ExecutePreflight const* parameters{};
  std::span<std::optional<bool> const> qualifications{};
  std::map<std::size_t, std::shared_ptr<::cudf::scalar>> parameter_scalars{};
  std::map<std::pair<std::size_t, std::int32_t>, std::shared_ptr<::cudf::scalar>>
      literal_operands{};
  // SQL NULL scalars by physical type (id and scale), built once per
  // execution, and the host-known validity of the scalars this execution
  // caches (these and the literals): broadcasting or testing such a scalar
  // needs no device read. Cached scalars are shared and never mutated.
  std::map<std::pair<::cudf::type_id, std::int32_t>, std::shared_ptr<::cudf::scalar>>
      null_scalars{};
  std::map<::cudf::scalar const*, bool> scalar_validity{};
  std::map<std::tuple<::cudf::type_id, std::int32_t, __int128_t>, std::shared_ptr<::cudf::scalar>>
      valid_scalars{};
  StageRuntime* runtime{};
  // Geometry computed from constant operands, once per execution
  // (values_internal::remember_constant): every chunk's evaluation holds the
  // one handle, so a breaker concatenating the chunks keeps one constant.
  std::map<ConstantGeometryKey, ConstantGeometry> constant_geometries{};
  // Every row of an owned or borrowed CUGEO_GEOMETRY_CUDA_WKB geometry in the region
  // layout, by its handle and topology_operand_flags (topology_operand):
  // `owner` is the geometry's `carried` or `derived` owner or its `borrowed`
  // token, so an expired one marks a released handle whose address may name
  // another geometry; `rows` is empty where deriving every row refused and
  // each read derives its own rows. spatial_call releases the entries of
  // expired owners.
  struct TopologyOperand final {
    std::weak_ptr<void const> owner;
    std::optional<GeometryColumn> rows;
  };
  std::map<std::pair<cugeo_geometry_cuda_geometry const*, std::uint32_t>, TopologyOperand> topology_operands{};
  bool collect_pair_predicate_stats{true};
  // TOP_K candidate selections (top_rows), summed.
  BoundaryOrderedLimitTelemetry top_k{};
  [[nodiscard]] std::shared_ptr<::cudf::scalar> null_scalar(::cudf::data_type type);
  // A valid INT32, INT64, FLOAT64 or DECIMAL128 (at the type's scale)
  // scalar of `value`, cached likewise.
  [[nodiscard]] std::shared_ptr<::cudf::scalar> valid_scalar(::cudf::data_type type,
                                                           __int128_t value);
  [[nodiscard]] std::optional<bool> known_validity(::cudf::scalar const& value) const;

  [[nodiscard]] std::uint64_t available_device_bytes();
  // Bytes one page of a pair join (SPATIAL_JOIN, EQUI_JOIN, KNN_JOIN) may
  // take, read as its run opens: a quarter of the relational budget (0:
  // none) or of page_headroom, whichever is smaller. The budget is fixed
  // when the execution starts; the headroom also leaves out what is live
  // beside the page since: the page of the join driving this run, region
  // indexes, other joins' state. Throws what available_device_bytes throws.
  [[nodiscard]] std::uint64_t page_bytes();
  // Counts a provider call and applies the injected failure, if any. Before
  // the call it releases the retained exports whose copies have completed
  // and the topology operands of released geometries, so their SDK storage
  // is not charged to it.
  void spatial_call(char const* subject);
  // As spatial_call, for a provider call made inside a noexcept operation
  // table: true when this call is the injected failure (the caller then
  // fails the call and throws injected_failure(subject) once unwound).
  [[nodiscard]] bool spatial_call_fails() noexcept;
  [[noreturn]] static void injected_failure(char const* subject);
  // Counts a SPATIAL_JOIN pair-cursor advance; true = inject CUGEO_GEOMETRY_CUDA_CAPACITY
  // (StageFaults::pair_capacity_*). Shaped for next_pair_batch.
  static bool inject_pair_capacity(void* env) noexcept;
  // SDK exports whose device-side copies are still enqueued on `stream`:
  // each is released at the first provider call or copy after the stream
  // passes its copy, and the rest when the execution ends.
  std::shared_ptr<cugeo::geometry::cudf_interop::stream_retention> retained_exports =
      std::make_shared<cugeo::geometry::cudf_interop::stream_retention>();
};

// Each profile name stands at its enumerator's value, so a renumbered enum or
// two swapped names fail the build.
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kStrategyNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_NONE], "none"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kStrategyNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_BINARY_BVH], "binary_bvh"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kStrategyNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_PACKED_STR], "packed_str"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kStrategyNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_STRATEGY_QUADTREE], "quadtree"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kDeclineNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONE], "none"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kDeclineNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_NONFINITE], "nonfinite"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kDeclineNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CAPACITY], "capacity"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kDeclineNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_EMPTY], "empty"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kDeclineNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_DEGENERATE_EXTENT], "degenerate_extent"));
static_assert(Env::RegionPairCursors::named(
    Env::RegionPairCursors::kDeclineNames[CUGEO_GEOMETRY_CUDA_CANDIDATE_DECLINE_CONSTRUCTION_FAILED], "construction_failed"));

// cudf physical type of a SQL value type (value columns only).
[[nodiscard]] ::cudf::data_type physical_type(ValueType const& type);
// Whether frames carry `field` as a geometry column: a Geometry value, or a
// Binary Read value the adapter decodes (every use is a WKB decode).
[[nodiscard]] bool geometry_valued(StagePlan const& plan, Field const& field);

// A kValue column with its lazy gather materialized (cached); any other
// column unchanged.
[[nodiscard]] Column resolved(Env& env, Column const& column);
// Reads a field's value on this frame's row domain, synchronously completing
// its scalar provider when a present row first needs it.
[[nodiscard]] Column semantic_field(Env& env, Frame const& frame, std::size_t ordinal);
// Makes observable fields concrete before result-resource switching or retry.
void resolve_fields(Env& env, Frame& frame);
// Gathers every not yet gathered lazy column of `columns`, one gather per
// distinct map (libcudf synchronizes per gather, not per column).
void resolve_all(Env& env, std::vector<Column> const& columns);
// A kValue's base storage gathered at `map` (INT32 positions into that base),
// preserving `source`'s current column facts when composing a lazy map.
// Callers align positional errors separately with the logical row transform.
[[nodiscard]] Column lazy_column(Column const& source, std::shared_ptr<::cudf::column> map);
// The frame id column that aligns `geometry` (row_ids or a lineage column).
[[nodiscard]] std::shared_ptr<::cudf::column> const& geometry_ids(
    Frame const& relation, GeometryColumn const& geometry);

// Evaluates one expression over `relation`. Reading a field raises the rows
// a decode rejected in it (GeometryColumn::rejected; consume_rejected_rows);
// a Project item forwarding the field carries them instead (project_value).
[[nodiscard]] Column evaluate(Env& env, std::size_t expression,
                              Frame const& relation);

// A Project item's value over `relation`: a bare field forwards its column
// with the rows a decode rejected in it; every other item is evaluated.
// project_item consumes a typed field published by the RESULT.
[[nodiscard]] Column project_value(Env& env, std::size_t item, Frame const& relation);

// A row-aligned column view of `column` (broadcasting a scalar); `keep`
// receives any storage the view needs.
[[nodiscard]] ::cudf::column_view as_column(Env& env, Column const& column,
                                          ::cudf::size_type rows,
                                          std::shared_ptr<::cudf::column>& keep);

// The argument of COUNT(x) over `relation`: a value with x's validity. A
// value or scalar is x itself; a geometry becomes a row-aligned BOOL8 that is
// NULL exactly on its SQL NULL rows (an EMPTY geometry is a value).
[[nodiscard]] Column count_argument(Env& env, std::size_t expression,
                                    Frame const& relation);

// `column` OP `value` (`value` OP `column` when `scalar_left`), as
// ::cudf::binary_operation. libcudf's column-scalar form reads the scalar's
// validity back to the host; a scalar whose validity the execution knows is
// broadcast instead (for frames of up to a few million rows), so the
// column-column form runs without a synchronization when `column` has no
// null mask.
[[nodiscard]] std::unique_ptr<::cudf::column> binary_with_scalar(
    Env& env, ::cudf::column_view column, ::cudf::scalar const& value, bool scalar_left,
    ::cudf::binary_operator op, ::cudf::data_type type);

// The labels of `geometry`'s present rows (EMPTY included, NULL excluded) in
// `relation`: a uniform identity's label whether or not a row is present;
// for per-value labels, the one label every present row carries, none
// without a present row, or `mixed` when they carry several (one device
// min/max reduction and a host read).
struct GeometryLabels final {
  std::optional<std::int32_t> srid;
  bool mixed{};
};
[[nodiscard]] GeometryLabels geometry_labels(Env& env, Frame const& relation,
                                             GeometryColumn const& geometry);
// geometry_labels of two operands, their per-value labels read back together.
[[nodiscard]] std::array<GeometryLabels, 2> geometry_labels(Env& env, Frame const& first_relation,
                                                            GeometryColumn const& first,
                                                            Frame const& second_relation,
                                                            GeometryColumn const& second);

// Rows where mask is TRUE (NULL counts as false, SQL WHERE semantics).
[[nodiscard]] Frame filter_relation(Env& env, Frame const& input,
                                       ::cudf::column_view mask);
// Rows at `map` (INT32 row positions of `input`, in order, duplicates kept).
[[nodiscard]] Frame gather_relation(Env& env, Frame const& input,
                                       ::cudf::column_view map);
// Rows [begin, end) of `input`, for evaluating expressions over them: value
// columns are sliced views, a lazy gather's map and the per-row distance and
// area columns are copied, and the id columns too when a geometry column
// aligns through them (aligns_through_ids) or with `ids`. A result with no
// row-aligned value column keeps row_ids, which then carry its row count;
// lineage stays unset unless copied. Env::sliced_id_columns counts the id
// columns written.
[[nodiscard]] Frame slice_relation(Env& env, Frame const& input, ::cudf::size_type begin,
                                   ::cudf::size_type end, bool ids = false);
// A zero-row relation shaped like plan relation `relation` (its fields'
// types; a geometry field is a NULL constant). Nothing is evaluated: LIMIT 0
// returns it without pulling its input, as PostgreSQL's Limit does.
[[nodiscard]] Frame empty_relation(Env& env, std::size_t relation);

// Dense source row ids [first, first + rows) (no host synchronization).
[[nodiscard]] std::shared_ptr<::cudf::column> dense_row_ids(Env& env,
                                                          std::uint64_t first,
                                                          ::cudf::size_type rows);
// Row positions [0, rows) as INT32 (no host synchronization).
[[nodiscard]] std::unique_ptr<::cudf::column> row_positions(Env& env, ::cudf::size_type rows);
// label[i] = the row of `targets` whose columns equal row i of `rows` (NULLs
// equal), as INT32 with no null mask; every byte is written. Each row of
// `rows` matches exactly one row of `targets`; a match count other than
// `rows.num_rows()` throws StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, subject).
[[nodiscard]] std::unique_ptr<::cudf::column> equal_row_labels(Env& env, ::cudf::table_view rows,
                                                             ::cudf::table_view targets,
                                                             char const* subject);

// The key columns of one operand (of type `type`) of an equality key pair
// of form `key` (stage_region_shape.hpp equality_key), row-aligned with its `rows` rows: equal across the pair's
// two operands exactly when `=` holds for non-NULL values, NULL where the
// value is NULL. Raises as the comparison does (a Decimal outside 38 digits
// at the common scale is CUGEO_GEOMETRY_CUDF_VALUE_LIMIT_EXCEEDED).
[[nodiscard]] std::vector<std::unique_ptr<::cudf::column>> equality_key_columns(
    Env& env, Column const& value, ValueType const& type, EqualityKey const& key,
    ::cudf::size_type rows);
// How many key columns equality_key_columns returns for `key`.
[[nodiscard]] constexpr std::size_t equality_key_width(EqualityKey const& key) noexcept {
  switch (key.form) {
    case EqualityKey::Form::kExactNumeric: return 3;
    case EqualityKey::Form::kMillisSplit: return 2;
    default: return 1;
  }
}

// Float64 PostgreSQL total-order keys (see stage_kernels.hpp) of a column.
[[nodiscard]] std::unique_ptr<::cudf::column> float64_keys(Env& env,
                                                         ::cudf::column_view values);
[[nodiscard]] std::unique_ptr<::cudf::column> float64_from_keys(
    Env& env, ::cudf::column_view keys);
// A box extreme's keys (float64_bound_key: -0 below +0; MIN and MAX skip NaN
// unless every value is NaN), and the values of such keys.
[[nodiscard]] std::unique_ptr<::cudf::column> float64_bound_keys(Env& env,
                                                               ::cudf::column_view values,
                                                               bool maximum);
[[nodiscard]] std::unique_ptr<::cudf::column> float64_from_bound_keys(Env& env,
                                                                    ::cudf::column_view keys);

// Per row of `relation`, the XY box of the geometry `value` holds there
// (ST_XMin, ST_YMin, ST_XMax, ST_YMax) from one pass, each as
// float64_bound_keys (MIN keys for the minima, MAX keys for the maxima;
// NULL for a NULL or EMPTY row) and `srids`, each row's SRID (ST_SRID),
// NULL exactly where the geometry is NULL. A constant geometry gives
// scalars. A geometry with Z or M axes is CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH, as is a
// GeometryCollection row the relation reads.
struct GeometryBoundKeys final {
  std::array<Column, 4> keys;
  Column srids;
};
[[nodiscard]] GeometryBoundKeys geometry_bound_keys(Env& env, Frame const& relation,
                                                    Column const& value);
// Row i: the Polygon ring (xmin ymin, xmin ymax, xmax ymax, xmax ymin,
// xmin ymin) of ordinates[0..4) row i, as ST_MakeEnvelope writes it, NULL
// where any ordinate is NULL; positional geometry of `rows` rows, row i
// labelled labels[i] (publish_labelled_geometry). ST_Envelope of a row is
// ST_Envelope of a geometry with that box.
[[nodiscard]] Column box_geometry(Env& env, std::array<::cudf::column_view, 4> const& ordinates,
                                  ::cudf::column_view labels, ::cudf::size_type rows);

// True when a selected geometry row is neither NULL nor EMPTY. `selected`,
// when supplied, is nonnullable BOOL8 with geometry.rows entries; a constant
// uses only constant_row. An empty domain returns false. Uses env's stream
// and resource, retaining the row-state lease through reduction and readback.
[[nodiscard]] bool geometry_any_nonempty(Env& env, GeometryColumn const& geometry,
                                       ::cudf::column const* selected = nullptr);
// The largest cugeo_geometry_cuda_row_state (CUGEO_GEOMETRY_CUDA_NULL < CUGEO_GEOMETRY_CUDA_EMPTY < CUGEO_GEOMETRY_CUDA_NONEMPTY) of
// the selected geometry rows, under geometry_any_nonempty's domain rules;
// CUGEO_GEOMETRY_CUDA_NULL for an empty domain.
[[nodiscard]] std::uint8_t geometry_largest_state(Env& env, GeometryColumn const& geometry,
                                                  ::cudf::column const* selected = nullptr);
// The source row id and CUGEO_GEOMETRY_CUDF_FAMILY_* bit of the first present (non-NULL)
// row of a decoded region geometry that is not a Point, or none (also for a
// Point, constant or carried geometry); for diagnostics.
struct GeometryRowFamily final {
  std::uint64_t row{};
  std::uint32_t family{};
};
[[nodiscard]] std::optional<GeometryRowFamily> geometry_first_non_point(
    Env& env, GeometryColumn const& geometry);
// The CUGEO_GEOMETRY_CUDF_FAMILY_* bit of the geometry row that row `position` of
// `relation` reads (Point in the Point layout; a constant's constant_row),
// for diagnostics: one byte is read back unless the layout or a constant's
// single family settles it.
[[nodiscard]] std::uint32_t relation_row_family(Env& env, Frame const& relation,
                                                GeometryColumn const& geometry,
                                                ::cudf::size_type position);
// "; <label>row N is a <family>" for that row of a geometry whose families
// include Point, else empty; for refusals a mixed operand causes.
[[nodiscard]] std::string non_point_row_note(Env& env, GeometryColumn const& geometry,
                                             std::string const& label);
// True when geometry row `row` is SQL NULL (one row-state byte is read back).
[[nodiscard]] bool geometry_row_null(Env& env, GeometryColumn const& geometry,
                                     std::uint64_t row);
// The CugeoGeometryCuda row state (CUGEO_GEOMETRY_CUDA_NULL / CUGEO_GEOMETRY_CUDA_EMPTY / CUGEO_GEOMETRY_CUDA_NONEMPTY) of
// geometry row `row` (one byte is read back).
[[nodiscard]] std::uint8_t geometry_row_state(Env& env, GeometryColumn const& geometry,
                                              std::uint64_t row);

// Geometry row indices (INT32) of every relation row for `geometry`.
[[nodiscard]] std::unique_ptr<::cudf::column> geometry_rows(
    Env& env, Frame const& relation, GeometryColumn const& geometry);
// Geometry row indices (INT32) of relation rows [begin, end) for `geometry`,
// allocated from `mr`: every allocation is sized by end - begin rows.
[[nodiscard]] std::unique_ptr<::cudf::column> geometry_rows(
    Env& env, Frame const& relation, GeometryColumn const& geometry, ::cudf::size_type begin,
    ::cudf::size_type end, rmm::device_async_resource_ref mr);
// True when `a` and `b` are one geometry aligned through the same frame ids
// (or both unavailable, or both NULL constants): geometry_rows maps every
// relation row of one frame to the same geometry row for both.
[[nodiscard]] bool same_geometry(GeometryColumn const& a, GeometryColumn const& b) noexcept;

// ST_X (or ST_Y) of `points` at each row of `relation`: FLOAT64, NULL for a
// NULL or EMPTY Point.
[[nodiscard]] std::unique_ptr<::cudf::column> point_axis(Env& env, GeometryColumn const& points,
                                                       Frame const& relation, bool x);

// "Point|Polygon"-style names of CUGEO_GEOMETRY_CUDF_FAMILY_* bits ("none" for 0), for
// diagnostics: contract section 8 names the families a run-time refusal saw.
[[nodiscard]] std::string family_names(std::uint32_t mask);
// Diagnostics use SQL operand order and omit an unknown geometry family.
[[nodiscard]] StatusError mixed_srid_error(std::string_view function,
                                           std::uint32_t const (&families)[2],
                                           std::int32_t const (&srids)[2]);
// An aggregate's members `srids` of different SRIDs, PostGIS's form for
// ST_Collect: "<function>: Operation on mixed SRID geometries [<family> ]a != b",
// naming the family only when `families` holds one.
[[nodiscard]] StatusError aggregate_mixed_srid_error(std::string_view function,
                                                     std::uint32_t families,
                                                     std::pair<std::int32_t, std::int32_t> srids);
// The PostGIS function a mixed-SRID error of `call` names; `geography` when its operands are geography.
[[nodiscard]] std::string_view spatial_error_name(Call call, bool geography) noexcept;
// The SRID a geometry labelled `srid` carries as geography (PostGIS's
// geography cast): SRID 0 reads as 4326. Geography operands compare these
// for SRID compatibility; geometry operands compare their labels exactly.
[[nodiscard]] constexpr std::int32_t geographic_srid(std::int32_t srid) noexcept {
  return srid == 0 ? 4326 : srid;
}
// Observed Point-family rows only / Polygon and MultiPolygon rows only.
[[nodiscard]] bool point_geometry(GeometryColumn const& geometry) noexcept;
// The operand a Point consumer reads over `relation`'s rows [begin, end) (a
// constant's one row): `geometry` itself in Point layout or Point-family WKB. Else,
// when each such row of the region-layout `geometry` is NULL or a Point,
// those rows as owned Point-layout geometry with each Point's exact
// coordinates, state and dimension, counted in Env::point_layout_conversions:
// a constant stays a constant (row 0); otherwise the geometry is positional
// (geometry row i is relation row begin + i, end - begin rows) and, over a
// dense relation, starts at that row's id (base_first_row). Else nullopt.
// The SDK reads the rows' families on the device and the call reads one
// status block back. Throws what the gather throws.
[[nodiscard]] std::optional<GeometryColumn> point_operand(Env& env,
                                                          GeometryColumn const& geometry,
                                                          Frame const& relation,
                                                          ::cudf::size_type begin,
                                                          ::cudf::size_type end);
// point_operand over every row of `relation`.
[[nodiscard]] std::optional<GeometryColumn> point_operand(Env& env,
                                                          GeometryColumn const& geometry,
                                                          Frame const& relation);
// point_operand for a Point fast path beside a general path that answers
// every family: `geometry` itself in Point layout or Point-family WKB; nullopt, with
// no gather and nothing counted, unless `geometry` is a per-row or constant
// region-layout operand whose families are the Point family alone; else
// point_operand's operand, or nullopt also when the conversion finds a row
// that is neither NULL nor a Point or fails with a status the general path
// may answer for, as boundary() classifies the failure (in_flight_failure):
// a missing capability (CUGEO_GEOMETRY_CUDF_BACKEND_MISMATCH) or exhausted device or host
// resources (status_exhausts_resources). Each nullopt after a conversion
// began is counted in Env::point_layout_declines. Every other failure, a
// device fault (CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE) included, propagates as thrown.
[[nodiscard]] std::optional<GeometryColumn> point_operand_or_decline(
    Env& env, GeometryColumn const& geometry, Frame const& relation);
// point_operand_or_decline of both operands of a Point fast path, in order,
// or nullopt when either declines: nothing is gathered unless both are Point
// layout or convertible, and one geometry aligned the same way for both
// (same_geometry) is converted once and shared.
[[nodiscard]] std::optional<std::array<GeometryColumn, 2>> point_operands(
    Env& env, GeometryColumn const& first, GeometryColumn const& second, Frame const& relation);
// The CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_INTERSECTS_OPERAND flags under which topology
// predicate `call` reads an operand: 0 for ST_Intersects, whose operand keeps
// each row's point set, and CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS for every other
// predicate.
[[nodiscard]] std::uint32_t topology_operand_flags(Call call) noexcept;
// Preserves NULL, EMPTY, lineage, alignment and SRID. Flags 0 preserves point
// sets, including nested collections; CUGEO_GEOMETRY_CUDA_GEOMETRY_DERIVE_STORED_ROWS copies
// Point, LineString, Polygon and MultiPolygon, refusing other demanded rows.
// With keep_points, non-finite WKB Points remain Points; every later evaluation
// of that operand must also hold Points alone.
[[nodiscard]] GeometryColumn topology_operand(Env& env, GeometryColumn const& geometry,
                                              Frame const& relation, std::uint32_t flags,
                                              bool keep_points);
[[nodiscard]] bool region_geometry(GeometryColumn const& geometry) noexcept;
// region_geometry with at least one observed family: what the generic
// region kernels (require_region) take, so a fast path taking only these
// leaves every refusal to them.
[[nodiscard]] bool region_family(GeometryColumn const& geometry) noexcept;
// A region-layout operand of a Point x region `call` (a topology predicate
// or ST_DWithin): what region_geometry admits and the Point rows a column
// mixing Points with Polygons/MultiPolygons holds in the region layout.
[[nodiscard]] bool point_region_operand(GeometryColumn const& geometry) noexcept;
// One operand of a region x region `call` (a region-pair cursor: a
// SPATIAL_JOIN's, or a per-row region against a constant region): a topology
// predicate (ST_Intersects, ST_Contains, ST_Within, ST_Covers, ST_CoveredBy,
// ST_Touches) or ST_DWithin over a geometry a prepared region index holds
// (indexable_geometry: a Point column as single-vertex rows, or region-layout
// Points of a mixed column, LineStrings, Polygons or MultiPolygons).
[[nodiscard]] bool region_pair_geometry_for(GeometryColumn const& geometry, Call call) noexcept;
// A geometry a prepared cugeo-geometry-cuda index holds: a Point column, or
// region-layout rows of Points, LineStrings, Polygons or MultiPolygons.
[[nodiscard]] bool indexable_geometry(GeometryColumn const& geometry) noexcept;

}
