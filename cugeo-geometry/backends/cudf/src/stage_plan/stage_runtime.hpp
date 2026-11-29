// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Stage-program orchestration over the GENERIC implementations (READ, FILTER,
// PROJECT, CONSTANT_JOIN, SCALARIZE, AGGREGATE, SORT, TOP_K, LIMIT, RESULT),
// resident and streamed (contract §3). Each stage's role for one execution,
// and the stream contract refusals, are decided on the CPU by
// classify_stages (stage_roles.hpp); this file describes them.
//
// - A stage is streamed iff it is READ of the streamed input, or a row-local
//   stage (FILTER, PROJECT, CONSTANT_JOIN with its row side streamed) over a
//   streamed stage. Streamed stages are evaluated once per chunk.
// - A stage consuming a streamed stage that is not row-local is a breaker:
//   AGGREGATE (exact mergeable state), TOP_K (bounded exact merge with the
//   ascending source-row-id tie break), SORT (collects), LIMIT (counts),
//   RESULT (concatenates in chunk order). Breakers own what they keep.
// - A FILTER or PROJECT that is the only reader of a generic AGGREGATE (a
//   HAVING), and each resident FILTER or PROJECT that is the only reader of
//   the one before (the aggregate's part chain), run on each finish part of
//   the aggregate as it is finalized: the aggregate's and the intermediate
//   stages' outputs are held one part at a time, and the chain's last stage
//   concatenates its outputs. A resident TOP_K over the chain's last stage
//   (or the aggregate itself) instead folds each part, through the chain,
//   into its winners by the TOP_K breaker's merge, holding fewer than twice
//   its limit in rows. A chain stage
//   that a parameter qualification rejects stops this: the stage reading
//   the chain reads it as usual.
// - A TOP_K or keyless AGGREGATE whose input is a fused chain
//   (StagePlan::chain_into), streamed into it or resident with it, runs
//   each frame of the chain's READ (the resident READ's one frame) through
//   the chain (stage_segment_run.hpp): its FILTERs narrow a row selection
//   and its PROJECTs evaluate their demanded items over the selected rows
//   only. A frame the chain declines runs the chain's stages as above.
// - Every other stage is resident and evaluated once, on first use. A
//   resident stage may not depend on a breaker while chunks still flow (the
//   constant side of a streamed constant join, a streamed Scalarize input):
//   that needs a second pass over the stream and is NotExecutable.
// - The fused implementations (stage_fused.hpp) are breakers like AGGREGATE
//   and TOP_K when their input is streamed, and resident otherwise.
// - A LIMIT 0 (TOP_K, LIMIT) never pulls its input, as
//   in PostgreSQL: a stage only it consumes is never evaluated, and a breaker
//   only it consumes reads no chunk and is not finalized.
// - SPATIAL_JOIN (stage_join.hpp) and KNN_JOIN (stage_knn_join.hpp) are
//   PAGED: each emits its pairs page by page,
//   and so does every row-local stage over it (FILTER, PROJECT, the row side
//   of a CONSTANT_JOIN). Each such stage's driver is the join. A breaker over
//   a paged stage folds every page before the join's cursor advances, so at
//   most one page is live. A stream-driven join (its Point side streamed)
//   runs once per chunk; a resident-driven join runs once, on demand (when a
//   breaker it drives is read, or at finish()). Its region side is resident.
//   A SPATIAL_JOIN whose strategy is the region reduction
//   (stage_region_reduction.hpp) delivers a run's partial groups to its
//   AGGREGATE in place of the run's pages; a run it declines pages as above.
//   A KNN_JOIN whose strategy is the group bound (stage_knn_group_bound.hpp)
//   pages only the pairs of the groups its TOP_K can keep: over a complete
//   query input in its one run; over a rewindable stream it holds them
//   until the pass ends and pages them before its breakers finalize, or
//   asks for a replay (below). Over a stream it cannot rewind, or a
//   partitioned target, every run pages as above.
// - A FILTER whose strategy is the region point count
//   (stage_region_point_count.hpp) delivers each frame's count to its
//   AGGREGATE in place of the frame's rows, in whatever role the FILTER has;
//   a frame it declines is filtered as above.
// - Materialized stages (CUGEO_GEOMETRY_CUDF_STAGE_MATERIALIZED): a paged stage (a pair
//   join, or a row-local stage over its pages) or a streamed one marked
//   materialized is a breaker that keeps every page or chunk it would have
//   moved, driven as its pages are (a pair join drives its own), and is
//   concatenated once its root's pass (or the stream) is over. Every
//   consumer then reads it as a resident frame: the region side, build side,
//   target or grid of another join reads PAIRS this way, and a consumer
//   driven from the same root runs in a later pass (Root passes, below).
//   The kept pages are device memory like SORT's and RESULT's: not spilled;
//   pages stay bounded by the join's page budget and capacity retry.
// - Root passes: when a chained join's resident side (or a CONSTANT_JOIN's
//   constant side) reads a breaker driven from the same root, the root's
//   page loop runs once more, and that join runs only once its resident side
//   is final. A stream-driven root requires a rewindable input.
// - Replay: after the last chunk of a pass, a breaker may ask for another
//   pass over the streamed input (replay_requests(), only over a rewindable
//   input): a KNN_JOIN's group bound at most once, through its AGGREGATE.
//   Conditional bodies can request their first pass after a guard completes.
//   The executor rewinds the input; only active unfinished consumers fold,
//   through the same bounded root/page loops when their input is a join.
//   Completed independent consumers retain their outputs without folding again.
// - Partitioned inputs (stage_partitioned_region.cpp): a READ of a
//   partitioned input, and the row-local stages over it (FILTER, PROJECT,
//   the row side of a CONSTANT_JOIN with a resident constant side), are
//   PARTITIONED: evaluated once per partition and never kept across
//   partitions; their rows move like a chunk's (a breaker keeping them
//   owns or carries them). A SPATIAL_JOIN reads them as its grid or region
//   side: each run of the join (per streamed frame of its other side, per
//   page of an INNER join's upstream join, or per pass of a resident one)
//   scans every partition, preparing the grid or region index over each and
//   emitting its pairs, or under the region reduction its partial groups;
//   a LEFT join's preserved (other) frame emits its unmatched rows once it
//   met every partition. A KNN_JOIN reads them as its target side: each
//   query frame is searched against every partition before its pairs are
//   emitted (search_knn_partitions).

#include "execution_binding.hpp"
#include "result_columns.hpp"
#include "stage_plan/stage_binding.hpp"
#include "stage_plan/stage_carried_geometry.hpp"
#include "stage_plan/stage_join.hpp"
#include "stage_plan/stage_roles.hpp"
#include "stage_plan/stage_segment_run.hpp"
#include "stage_plan/stage_values.hpp"

#include <cudf/table/table.hpp>
#include <rmm/resource_ref.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace cugeo::geometry::cudf::detail {
class StreamedInputFeed;
class NativeContextState;
}

namespace cugeo::geometry::cudf::detail {
class PartitionedInput;
}

namespace cugeo::geometry::cudf::detail::stage {

class AggregateState;
class RegionPointCount;
class KnnGroupBound;
class RegionReduction;
class RowErrorScope;
class KnnTargetPartitions;

struct StageRuntimeTestHooks final {
  StageFaults faults{};
  // Completed Read-batch mark feedback, with its number of nonuniform fields.
  std::function<void(std::size_t)> rejection_feedback{};
  // Arms a context allocator before copying a provider's one-row value.
  std::function<void()> before_scalar_materialization{};
  // Evaluations of each stage in the last execution (resident stages at most
  // once; streamed stages once per chunk of every pass that reads them; a
  // join once per run).
  std::vector<std::uint64_t> evaluations;
  // Chunks of the first pass; replay passes, the streamed input's rewinds
  // and the chunks the replay passes consumed are counted apart.
  std::uint64_t chunks{};
  std::uint64_t replay_passes{};
  std::uint64_t rewinds{};
  std::uint64_t replay_chunks{};
  // Pulls of a streamed chunk the producer refused for device memory and
  // that were retried after spilling breaker state.
  std::uint64_t input_reclaims{};
  // The streamed input's chunk read size in device bytes, instead of the
  // largest chunk measured and the context's latest Parquet read (0: those).
  std::uint64_t input_read_bytes{};
  // The largest streamed chunk measured, and the chunk read size the
  // working reserves used, in device bytes.
  std::uint64_t input_chunk_bytes{};
  std::uint64_t input_read_used{};
  // Partitioned inputs: completed scans and partitions pulled (all inputs).
  std::uint64_t region_partition_scans{};
  std::uint64_t region_partition_pulls{};
  // Partitions replayed from the partition cache, and the cache turned off
  // (every scan pulls from the producer).
  std::uint64_t region_partition_restores{};
  bool region_partition_cache_off{};
  // Every RegionIndex prepares its own index: none takes one another holder
  // prepared for the same geometry (Env::region_indexes).
  bool region_index_sharing_off{};
  // Env::region_indexes: its largest size, and its size once the runtime and
  // every index holder it owned are gone (0: no entry outlives its index).
  std::uint64_t region_index_peak{};
  std::uint64_t region_indexes_left{};
  // Frames a fused stage ran on its fast path / through the generic
  // composition of its region (accumulated; tests reset them).
  std::uint64_t fused_fast_frames{};
  std::uint64_t fused_generic_frames{};
  std::uint64_t fused_generic_nonempty_frames{};

  void observe_fused_frame(bool fast, std::int64_t rows) noexcept {
    ++(fast ? fused_fast_frames : fused_generic_frames);
    if (!fast && rows != 0) ++fused_generic_nonempty_frames;
  }

  // SPATIAL_JOIN's region reduction (stage_region_reduction.hpp): the runs
  // it reduced and those it declined (accumulated; tests reset them); the
  // injection: runs [first, first + count) (1-based, counted while set)
  // decline whole, the prepared reductions [first, first + count) decline
  // as cugeo-geometry-cuda's signed-overflow admission does, and the region index
  // preparation reports CUGEO_GEOMETRY_CUDA_CAPACITY.
  std::uint64_t region_reduction_runs{};
  std::uint64_t region_reduction_declines{};
  std::uint64_t region_reduction_run_attempts{};
  std::uint64_t region_reduction_run_decline_first{};
  std::uint64_t region_reduction_run_decline_count{};
  std::uint64_t region_reduction_attempts{};
  std::uint64_t region_reduction_decline_first{};
  std::uint64_t region_reduction_decline_count{};
  bool region_reduction_index_capacity{};
  // FILTER's region point count (stage_region_point_count.hpp): the frames
  // it counted and those it declined (accumulated; tests reset them); the
  // injection: frames [first, first + count) (1-based, counted while set)
  // decline.
  std::uint64_t region_point_count_frames{};
  std::uint64_t region_point_count_declines{};
  std::uint64_t region_point_count_attempts{};
  std::uint64_t region_point_count_decline_first{};
  std::uint64_t region_point_count_decline_count{};
  // A LEFT join preserving its partitioned side: the most partitions' match
  // states on the device at once (accumulated as a maximum), and the match
  // states moved to host memory between runs.
  std::uint64_t partition_matches_peak{};
  std::uint64_t partition_match_spills{};
  // KNN_JOIN's group bound: branch-and-bound attempts that reached the
  // kernel request (counted only while a decline is injected), declines
  // (injected or the kernel's; the frame's TopK came from DEFAULT's pairs),
  // the injection (attempts [first, first + count), 1-based, are treated as
  // declined), runs left to DEFAULT from the first frame (every group
  // delivered unpruned), and the branch-and-bound's target index
  // preparations (accumulated).
  std::uint64_t knn_top_k_attempts{};
  std::uint64_t knn_top_k_declines{};
  std::uint64_t knn_top_k_index_preparations{};
  std::uint64_t knn_top_k_decline_first{};
  std::uint64_t knn_top_k_decline_count{};
  bool knn_top_k_full_state{};
  // The group bound's replay over a rewindable stream whose group keys
  // repeat across chunks keeps at most this many repeated-key rows for its
  // final SHORTCUT (0: the largest chunk's rows); the rows it kept, and
  // those it delivered unpruned instead.
  std::uint64_t knn_top_k_kept_rows_cap{};
  std::uint64_t knn_top_k_kept_rows{};
  std::uint64_t knn_top_k_folded_rows{};
  // READ hands every bound text column over with INT64 offsets, as libcudf
  // reads a large-string Parquet column.
  bool read_int64_text_offsets{};
  // Point metric telemetry of the last execution (Env::point_metric).
  Env::PointMetricScans point_metric{};
  // TOP_K boundary selections of the last execution (Env::top_k).
  std::uint64_t top_k_selections{};
  // Topology predicate operand derivations (topology_operand), accumulated;
  // tests reset it.
  std::uint64_t topology_operand_derives{};
  // SPATIAL_JOIN page capacity override in pairs (0: derived from the
  // query's relational budget). Small values force many pages.
  std::uint64_t spatial_join_page_capacity{};
  // SPATIAL_JOIN telemetry of the last execution (see Env::SpatialJoins).
  std::uint64_t spatial_join_runs{};
  std::uint64_t spatial_join_pages{};
  std::uint64_t spatial_join_pairs{};
  std::uint64_t spatial_join_index_pairs{};
  std::uint64_t spatial_join_max_page_pairs{};
  std::uint64_t spatial_join_index_preparations{};
  std::uint64_t spatial_join_compacted_point_runs{};
  std::uint64_t spatial_join_counted_expansions{};
  std::uint64_t spatial_join_first_page_capacity{};
  std::uint64_t spatial_join_min_page_bound{};
  std::uint64_t spatial_join_capacity_retries{};
  std::uint64_t spatial_join_residual_pairs{};
  std::uint64_t spatial_join_early_stops{};
  std::uint64_t spatial_join_unmatched_rows{};
  std::uint64_t spatial_join_unmatched_pages{};
  std::uint64_t spatial_join_classified_points{};
  std::uint64_t spatial_join_classify_declines{};
  std::uint64_t spatial_join_cursor_runs{};
  std::uint64_t spatial_join_grid_runs{};
  std::uint64_t spatial_join_classify_splits{};
  std::uint64_t spatial_join_indexed_residual_batches{};
  std::uint64_t spatial_join_indexed_residual_points{};
  std::uint64_t spatial_join_indexed_residual_pairs{};
  std::uint64_t spatial_join_indexed_residual_max_pairs{};
  std::uint64_t spatial_join_indexed_residual_rejects{};
  std::uint64_t spatial_join_region_pair_runs{};
  std::uint64_t spatial_join_keyed_runs{};
  std::uint64_t spatial_join_point_equality_runs{};
  std::uint64_t spatial_join_point_equality_reads{};
  std::uint64_t spatial_join_point_equality_max_pairs{};
  std::uint64_t spatial_join_probe_index_preparations{};
  // EQUI_JOIN telemetry of the last execution (see Env::EquiJoins).
  std::uint64_t equi_join_runs{};
  std::uint64_t equi_join_builds{};
  std::uint64_t equi_join_left_builds{};
  std::uint64_t equi_join_pages{};
  std::uint64_t equi_join_pairs{};
  std::uint64_t equi_join_probe_splits{};
  // Row sorts, WINDOW rank columns and sliced id columns of the last
  // execution (see Env).
  std::uint64_t row_sorts{};
  std::uint64_t rank_columns{};
  std::uint64_t sliced_id_columns{};
  // Keyed state partitioning and spill (SpoolSet), injected in process: partition into
  // 2^hull_partition_bits ranges from the first frame (0: only when device
  // memory runs short); after every frame spill that many ranges, from the
  // last, to the host (~0: all; 0: none); finish at most that many ranges at
  // once (0: as many as device memory allows); report this device headroom
  // in bytes (0: measure it).
  std::uint32_t hull_partition_bits{};
  std::uint64_t hull_spill_ranges{};
  std::uint64_t hull_finish_ranges{};
  std::uint64_t hull_device_headroom{};
  // Partition by hull_partition_bits only after this many frames (earlier
  // frames spill at one range); the finish's take batch in rows (0: sized
  // from the headroom); a range's byte limit (0: the headroom over the
  // finish's working factor), past which a range is re-split by more hash
  // bits (down to ranges of two rows) and by which the finish batches and
  // spill blobs are sized; the least range limit, whatever the headroom
  // reading or hull_range_bytes (0: kRangeBytesFloor in
  // stage_keyed_spool.hpp).
  std::uint64_t hull_partition_after{};
  std::uint64_t hull_finish_batch_rows{};
  std::uint64_t hull_range_bytes{};
  std::uint64_t hull_bytes_floor{};
  // Every state merge or reduction runs out of device memory once it has
  // reduced its rows.
  bool hull_fail_reductions{};
  // MergingSpool: resident rows, over all ranges, below which no merge runs
  // (0: MergingSpool::kMergeRows). The generic AGGREGATE: its next state
  // steps (a frame's group-by, the routing of its rows to each spool, a
  // finish batch) run out of device memory that many times, counting down;
  // the steps reached are counted, and every step from the
  // aggregate_fail_from-th on fails (0: none); a frame's group-by of more
  // rows than aggregate_group_rows runs out of device memory (0: none).
  std::uint64_t merge_rows{};
  std::uint64_t aggregate_fail_steps{};
  std::uint64_t aggregate_steps{};
  std::uint64_t aggregate_fail_from{};
  std::uint64_t aggregate_group_rows{};
  // A generic AGGREGATE's finish step that finalizes at least this many
  // groups runs out of device memory (0: none).
  std::uint64_t aggregate_finish_groups{};
  // A concatenation of two or more finish parts (concatenate_parts) runs
  // out of device memory that many times, counting down.
  std::uint64_t finish_concat_failures{};
  // The injected state-step and finish failures report CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED,
  // as the spatial SDK refuses past its capacity, instead of
  // rmm::out_of_memory.
  bool aggregate_fail_limit{};
  // A generic AGGREGATE folding its input's finish parts: at the first part,
  // aggregate_fail_steps grows by fold_step_failures (which is cleared), so
  // the fold's own state steps fail; the fold of a part runs out of device
  // memory before it reaches its state fold_failures times, counting down.
  std::uint64_t fold_step_failures{};
  std::uint64_t fold_failures{};
  // A resident TOP_K over a generic AGGREGATE reads its
  // input whole instead of folding its finish parts (the order the fold
  // must reproduce row for row). Folding, a part's add to the winners runs
  // out of device memory between taking the part and merging
  // top_k_fold_failures times, and a merge it completes, once the merged
  // winners are ordered, top_k_merge_failures times, counting down; each
  // such failure records the frames the winners held before the add and
  // after the failure.
  bool top_k_whole_input{};
  std::uint64_t top_k_fold_failures{};
  std::uint64_t top_k_merge_failures{};
  std::vector<std::pair<std::uint64_t, std::uint64_t>> top_k_merge_rollbacks;
  // A KeyedSpool routing of more rows than this runs out of device memory
  // (0: none), so adds and splits route in halves.
  std::uint64_t spool_route_rows{};
  // The next that many preparations of a generic AGGREGATE's move to keys by
  // value (AggregateState::unlabel) run out of device memory before anything
  // moves, counting down.
  std::uint64_t unlabel_failures{};
  // The next that many KeyedSpool::stage calls fail as a host allocation
  // (std::bad_alloc) once their pieces are built, counting down.
  std::uint64_t spool_stage_host_failures{};
  // Every growth of the ORDERED carried buffers (stage_ordered_groups.hpp)
  // to more rows than the groups' runs out of device memory.
  bool ordered_fail_spare_growth{};
  // The generic AGGREGATE's ORDERED carried state (stage_ordered_groups.hpp):
  // every level merge the level policy may skip runs out of device memory;
  // after each committed frame, its key levels, groups and carried buffer
  // capacity in rows; accumulated over frames, the level merges run and
  // skipped and the scratch rows gathered.
  bool ordered_fail_merges{};
  std::uint64_t ordered_levels{};
  std::uint64_t ordered_groups{};
  std::uint64_t ordered_capacity{};
  std::uint64_t ordered_level_merges{};
  std::uint64_t ordered_skipped_merges{};
  std::uint64_t ordered_scratch_rows{};
  // Merges of the generic AGGREGATE's running-state rows run, counting up.
  std::uint64_t aggregate_state_merges{};
  // AggregateState::merge_partials calls (accumulated; tests reset them).
  std::uint64_t aggregate_partial_merges{};
  // SUM requests of the generic AGGREGATE's grouped frame group-bys, and
  // those among them over DECIMAL128 values, counting up
  // (contracts/aggregate-state.md: a grouped frame sums no DECIMAL128 value).
  std::uint64_t aggregate_frame_sums{};
  std::uint64_t aggregate_frame_decimal128_sums{};
  // Exact SUM values split into limbs (sum_limbs), counting up: grouped
  // frames only (contracts/aggregate-state.md).
  std::uint64_t aggregate_limb_splits{};
  // The spatial SDK refuses, as past its capacity, every grouped hull-area
  // call of more than one group over more member rows than this (0: none).
  std::uint64_t hull_area_rows{};
  // A spill runs out of device memory (as packing its rows can) before it
  // writes each of the next that many resident pieces, counting down.
  std::uint64_t spill_fail_pieces{};
  // A spill runs out of device memory before it writes the resident piece
  // this many pieces on (counting every spill's resident pieces; 0: none),
  // once: the earlier pieces of its range may be on the host already.
  std::uint64_t spill_fail_at{};
  // A spill runs out of device memory before it writes the second or a later
  // slice of a piece larger than a blob, this many such slices on (0: none),
  // once: the earlier slices are already on the host.
  std::uint64_t spill_fail_slice{};
  // A split runs out of device memory before it routes the piece this many
  // pieces on (counting every split's pieces; 0: none), once; a spilled
  // piece has been read back by then, and the earlier pieces routed.
  std::uint64_t split_fail_at{};
  // The telemetry of the last execution (see Env::Hulls).
  std::uint64_t hull_reductions{};
  Env::Hulls hull{};
  // Device memory of the last execution: the most bytes live at once in its
  // relational scratch resource, and cugeo-geometry-cuda's owned-memory peak growth.
  std::uint64_t relational_peak_bytes{};
  std::uint64_t spatial_peak_growth_bytes{};
  // Geometry rows stage breakers carried past streamed chunks or merged
  // (GeometryColumn::carried), summed over the execution.
  std::uint64_t carried_geometry_rows{};
  // Env::convex_hull_rows and Env::hull_list_rows of the last execution.
  std::uint64_t convex_hull_rows{};
  std::uint64_t hull_list_rows{};
  // Env::region_layout_merges, Env::merged_families,
  // Env::point_layout_conversions and Env::point_layout_declines of the last
  // execution.
  std::uint64_t region_layout_merges{};
  std::uint32_t merged_families{};
  std::uint64_t point_layout_conversions{};
  std::uint64_t point_layout_declines{};
  // Env::guarded_evaluations, Env::guarded_reads and Env::pair_predicates of
  // the last execution.
  std::uint64_t guarded_evaluations{};
  std::uint64_t guarded_reads{};
  // Env::segment_frames, Env::segment_declined_frames,
  // Env::segment_selections, Env::segment_maps_composed,
  // Env::segment_replayed_projects and Env::point_coordinate_rows of the last
  // execution.
  std::uint64_t segment_frames{};
  std::uint64_t segment_declined_frames{};
  std::uint64_t segment_selections{};
  std::uint64_t segment_maps_composed{};
  std::uint64_t segment_replayed_projects{};
  std::uint64_t point_coordinate_rows{};
  // TOP_K's winners (TopKWinners), accumulated over executions: the most
  // rows one added frame kept after its selection, and the most rows held
  // at once, before a merge cut them to the limit.
  std::uint64_t top_k_frame_candidates{};
  std::uint64_t top_k_kept_rows{};
  // Run every fused chain's frames DEFAULT (set before the execution).
  bool default_segments{};
  Env::PairPredicates pair_predicates{};
  // KNN_JOIN page capacity override in pairs (0: derived from the query's
  // relational budget), and the last execution's telemetry (see Env). With
  // knn_join_count_page_nulls each page's distance column counts its invalid
  // bits on the device, one host wait per page, into Env::KnnJoins.
  std::uint64_t knn_join_page_capacity{};
  bool knn_join_count_page_nulls{};
  Env::KnnJoins knn_join{};
  // Point-pair metric page capacity in rows (0: derived from the query's
  // relational budget), and the last execution's telemetry (see Env).
  std::uint64_t point_pair_metric_page_capacity{};
  Env::PointPairMetrics point_pair_metric{};
  Env::OverlapAreas overlap_areas{};
  Env::RegionPairCursors region_pair_cursors{};
  // The executor raises the relational envelope rejection result publication
  // raises, just before its Nth step after the stage work is retired (1
  // binding and column adoption with the spatial charge, 2 result
  // transition, 3 result publication); 0 = off.
  std::uint32_t fail_after_retirement_step{};
  // The most rows one stage frame holds (frame_row_bound; 0: cudf's
  // size_type maximum).
  ::cudf::size_type frame_row_bound{};
  // Geometry ORDER BY keys: the largest payload kept with Int32 offsets and
  // the longest key admitted, in bytes (0: INT32_MAX, libcudf's bounds), and
  // the key columns kept with Int64 offsets.
  std::uint64_t order_key_int32_payload{};
  std::uint64_t order_key_length_bound{};
  std::uint64_t order_key_int64_columns{};
  std::uint64_t spatial_join_existence_runs{};
  std::uint64_t spatial_join_existence_candidates{};
  std::uint64_t spatial_join_existence_refinements{};
  std::uint64_t spatial_join_existence_scratch_bytes{};
  std::uint64_t spatial_join_region_first_match_runs{};
};
// Installs process-wide hooks for tests (nullptr clears). Not thread-safe.
void set_stage_runtime_test_hooks(StageRuntimeTestHooks* hooks) noexcept;
[[nodiscard]] StageRuntimeTestHooks* stage_runtime_test_hooks() noexcept;
// Throws the injected post-retirement rejection at `step`, if one is set.
void inject_post_retirement_failure(std::uint32_t step);

// Receives a streamed result's rows (cugeo_geometry_cudf_execute_result_stream): the frames
// RESULT reads, in order, each as soon as it exists.
class ResultSink {
 public:
  ResultSink() = default;
  ResultSink(ResultSink const&) = delete;
  ResultSink& operator=(ResultSink const&) = delete;
  virtual ~ResultSink() = default;
  // Before any stage runs: `empty`, a zero-row frame of RESULT's input
  // relation, which fixes the result's columns. It may throw to stop the
  // execution.
  virtual void begin(Env& env, Frame const& empty) = 0;
  // Publishes the rows of `frame`, a frame of RESULT's input relation (none
  // for a zero-row frame). It may throw to stop the execution.
  virtual void publish(Env& env, Frame const& frame) = 0;
  // After the last frame: publishes `empty`, a zero-row frame of RESULT's
  // input relation, as the one batch of a result with no rows, unless a
  // batch was published.
  virtual void finish(Env& env, Frame const& empty) = 0;
  // The rows published so far.
  [[nodiscard]] virtual std::uint64_t rows() const noexcept = 0;
};

// How result_columns publishes. kRowsDecide (a whole result) writes a
// CUGEO_GEOMETRY_CUDF_LAYOUT_GEOMETRY_GEOARROW_OR_WKB field as GeoArrow or ISO WKB as its
// rows decide, and gives a field whose rows decide its SRID
// (result_srid_from_rows) the SRID its non-NULL rows carry
// (published_row_srid), 0 when it has none. kWkb (a result stream's batch,
// whose stream fixes one schema and agrees that SRID per frame) writes ISO
// WKB and leaves the SRID to the stream.
enum class MixedGeometryEncoding { kRowsDecide, kWkb };

// The RESULT columns of `frame` (RESULT's input frame) in result field order,
// zero-offset, with Int64 offsets: geometry rows exported by CugeoGeometryCuda are
// adopted (geometry_result_rows), every other column is owned and allocated
// from `result`; temporaries come from env.mr.
[[nodiscard]] std::unique_ptr<ResultColumns> result_columns(
    Env& env, Frame const& frame, rmm::device_async_resource_ref result,
    MixedGeometryEncoding mixed);

class StageRuntime final {
 public:
  // `streamed_slots`: every Read bound to the streamed table, in binding order.
  // `rewindable`: the streamed input (if any) can be scanned again.
  // `partitioned`: the partitioned inputs (they outlive the runtime).
  StageRuntime(Env& env, StageBinder const& binder,
               std::span<std::size_t const> streamed_slots, bool rewindable,
               std::span<PartitionedInput* const> partitioned = {});
  StageRuntime(StageRuntime const&) = delete;
  StageRuntime& operator=(StageRuntime const&) = delete;
  ~StageRuntime();

  // Evaluates the streamed stages of one chunk (the only chunk of a complete
  // execution) and feeds the breakers. `binding` must stay alive until the
  // next consume_chunk()/replay_requests()/finish() call.
  void consume_chunk(ProgramTableBinding const& binding,
                     std::uint64_t first_source_row);
  // Completes the active pass while its last binding is valid, including
  // unmatched rows and guard decisions. Returns the next pass's consumers
  // and guard probes, including KNN/partition continuations; empty when done.
  [[nodiscard]] std::vector<std::size_t> replay_requests(ProgramTableBinding const& binding);
  // Starts a replay pass for `stages` (a replay_requests() result) after the
  // executor rewound the input: until the next begin_replay() or finish(),
  // consume_chunk() feeds only the selected unfinished consumers and probes.
  void begin_replay(std::vector<std::size_t> stages);
  // Moves about `bytes` of the breakers' state to the host, between chunks,
  // through each breaker's ReclaimableState in stage order; returns the
  // device bytes that left (0: nothing more can). A breaker whose state
  // cannot move for want of device memory leaves it as it was, and the
  // later breakers still spill.
  std::uint64_t spill_at_least(std::uint64_t bytes);
  // Finalizes the breakers and returns the RESULT columns in result field
  // order, zero-offset, with Int64 offsets: geometry rows exported by
  // CugeoGeometryCuda are adopted (geometry_result_rows), every other column is
  // owned and allocated from `result`.
  // With a result sink, RESULT's rows go to it instead and this returns null.
  [[nodiscard]] std::unique_ptr<ResultColumns> finish(
      ProgramTableBinding const& binding, rmm::device_async_resource_ref result);
  // Hands RESULT's rows to `sink` (opened before the first chunk; it
  // outlives the runtime's last call): first a zero-row frame of RESULT's
  // input relation (ResultSink::begin), then each page as RESULT folds it, or
  // the frame RESULT reads at finish(). The program's shape is
  // result_stream_shape's.
  void open_result_sink(ResultSink* sink);
  void drive_input(StreamedInputFeed& feed, NativeContextState const& native,
                    std::uint64_t& chunks, std::uint64_t& replay_chunks,
                    std::uint64_t& replay_passes);
  // The whole provider's concrete scalar broadcast. First demand may visit
  // upstream passes synchronously. Typed row failures propagate to the
  // consumer's demand handling; other failed visits terminate execution.
  [[nodiscard]] Column provider_value(std::size_t stage, std::size_t ordinal);
  [[nodiscard]] bool provider_ready(std::size_t stage) const {
    return !provider_values_.at(stage).empty();
  }

  [[nodiscard]] std::span<std::uint64_t const> evaluations() const noexcept {
    return evaluations_;
  }

 private:
  struct Breaker;

  // A zero-row frame of RESULT's input relation.
  Frame empty_result_input();
  Frame const& output(std::size_t stage);
  Frame compute(std::size_t stage);
  void refresh_pulls();
  bool qualify(std::size_t stage);
  bool rejected(std::size_t stage) const;
  void update_ready();
  bool blocked_body(std::size_t attachment);
  bool foldable(std::size_t stage, bool folding) const;
  void select_pass(std::span<std::size_t const> continuations);
  bool empty_guard(std::size_t stage);
  // Runs a SPATIAL_JOIN's page loop over its inputs' current frames, folding
  // every page into each pulled breaker it drives.
  void run_join(std::size_t join);
  // Runs `emit` with the join's page sink: each page is folded into every
  // breaker the join drives in its root's pass and runs the joins chained
  // below it.
  void page_loop(std::size_t join,
                 std::function<void(PairJoinState::PageSink const&)> const& emit);
  // Whether `stage` reads the current page of `join` in this pass, and
  // whether it is a breaker `join` drives that folds it.
  [[nodiscard]] bool reads_page(std::size_t stage, std::size_t join) const;
  [[nodiscard]] bool folds_page(std::size_t stage, std::size_t join) const;
  // A run of `join` under its region reduction: true when the run's partial
  // groups went to its AGGREGATE (no page to emit); false when the run is
  // the join's DEFAULT (no reduction, or the AGGREGATE does not fold this
  // page, or the reduction declined the run).
  [[nodiscard]] bool reduce_run(std::size_t join, Frame const& left, Frame const& right,
                                PairJoinState& state);
  // AGGREGATE stage `stage`'s breaker state, created as the breaker's first
  // page would (with its build keys).
  AggregateState& aggregate_state(std::size_t stage);
  // A run of `join` under its group bound: true when the bound took the run
  // (its pairs went, or will go, to `sink`, or its held groups' rows to the
  // AGGREGATE's state); false when the run is the
  // join's DEFAULT (no group bound, the AGGREGATE does not fold this page,
  // or a stream it cannot rewind).
  [[nodiscard]] bool bound_run(std::size_t join, Frame const& left, Frame const& right,
                               PairJoinState::Streamed streamed, PairJoinState& state,
                               PairJoinState::PageSink const& sink);
  // After a pass over the stream: each stream-driven root join's group bound
  // holding groups either pages them through the join's page loop or, when
  // it wants a replay, adds its AGGREGATE to `replays`.
  void finish_bounds(std::vector<std::size_t>& replays);
  // LEFT joins of `root`'s chain over a resident preserved input: emits
  // their unmatched rows (null-extended) through their page loops, in stage
  // order. Called once per pass, after the root's last run of the pass
  // (after the stream for a stream-driven root) and before its breakers
  // finalize.
  void finish_unmatched(std::size_t root);
  // A resident-driven root join: runs the pulled consumers' passes (nested
  // chained joins included) and finalizes their missing breaker outputs.
  void finish_resident_join(std::size_t join);
  // Every pulled breaker the join (or a join chained below it) drives in
  // its root's current pass is a full LIMIT: no further page can change a
  // result.
  [[nodiscard]] bool satisfied(std::size_t join) const;
  // The rows the pulled breakers `join` drives in its root's current pass
  // still need before satisfied(join) holds (the largest remaining LIMIT),
  // or 0 when one of them is not a LIMIT (it reads every page).
  [[nodiscard]] std::uint64_t rows_to_satisfy(std::size_t join) const;
  // A pair join, which runs its own page loop: paged, or a materialized
  // breaker collecting its own pages.
  [[nodiscard]] bool is_join_driver(std::size_t stage) const { return drivers_[stage] == stage; }
  // The current pass of the root of `join`'s chain.
  [[nodiscard]] std::uint32_t pass_of(std::size_t join) const {
    return visit_->root_pass[roots_[join]];
  }
  // Whether `stage` descends (through chained joins) from join `join`.
  [[nodiscard]] bool under(std::size_t stage, std::size_t join) const;
  // Per grouping key of Aggregate relation `aggregate`: whether it is a
  // field of the resident input of the EQUI_JOIN stage whose output (or a
  // Project of it in that stage) the Aggregate reads, while the other input
  // moves; such keys are labelled by distinct value (AggregateState).
  [[nodiscard]] std::vector<bool> build_keys(std::size_t aggregate) const;
  Frame read(std::size_t stage, bool streamed);
  // A SPATIAL_JOIN with a partitioned side: run_join's page loop once per
  // partition, against the other side's current frame. A KNN_JOIN with a
  // partitioned target side: the query side's current frame searched against
  // every partition (none for a frame with no row after the first run), then
  // one page loop over the pairs selected across them
  // (run_partitioned_knn_join).
  void run_partitioned_join(std::size_t join);
  // A LEFT SPATIAL_JOIN preserving its partitioned region side: emits each
  // partition's unmatched rows (its match state over every run) through the
  // join's page loop, one scan over the partitions. False when every
  // consumer stopped it.
  bool finish_partitioned_unmatched(std::size_t join);
  // A preserved partition's match state, after its run, moved to host memory
  // (spill_matches); the test hooks' peak of partition match states on the
  // device, noted before.
  void spill_partition_matches(std::size_t join, SpatialJoinState& state);
  void note_partition_matches(std::size_t join);
  void run_partitioned_knn_join(std::size_t join);
  // One run of KNN_JOIN `stage` over its partitioned
  // target: query frame `left` searched against every partition into
  // `selected`, or against none when `left` has no row and the run is not
  // the stage's `first`.
  void search_knn_partitions(std::size_t stage, Frame const& left,
                             KnnTargetPartitions& selected, bool first);
  // The partitioned input the join `stage` reads, if any.
  [[nodiscard]] PartitionedInput* region_partitions(std::size_t stage) const;
  // Whether each partitioned input is scanned more than once
  // (PartitionedInput::expect_rescans).
  void plan_partition_scans();
  void accumulate(std::size_t stage);
  // Folds the current frame of generic AGGREGATE `aggregate`'s input into
  // `state`: the input FILTER's region point count over the FILTER's input
  // frame, or, when it declines or the FILTER runs DEFAULT, the input's rows.
  void fold_input(std::size_t aggregate, AggregateState& state);
  // The segment run of the fused chain into `stage`, when this execution
  // streams the whole chain into it (a breaker) or holds the whole chain
  // resident; null otherwise.
  [[nodiscard]] SegmentRun const* segment_run(std::size_t stage);
  // Runs the chain over its current producer frame and hands `fold` the
  // frame and the chain's rows; false, with nothing folded, when the frame
  // declines (DEFAULT runs it instead).
  [[nodiscard]] bool run_segments(
      SegmentRun const& run,
      std::function<void(Frame const&, SegmentRun::Rows const&)> const& fold);
  // Folds the chain's rows of a streamed frame into breaker `stage`'s state.
  void fold_segment_frame(std::size_t stage, SegmentRun const& run, Frame const& frame,
                          SegmentRun::Rows const& rows);
  // The LIMIT scope for kNN join errors and the Read
  // rejection decision (Relation::row_error_limit), or nullptr when none applies.
  [[nodiscard]] RowErrorScope* row_error_scope(std::size_t stage) const;
  // Resolves a required join error at the LIMIT demand boundary.
  void decide_row_errors(std::size_t stage);
  Frame filter_or_project(std::size_t stage, Frame const& input);
  Frame finalize(std::size_t stage);
  // The output of `stage`, a FILTER, PROJECT or generic AGGREGATE whose
  // input `aggregate` (a generic AGGREGATE) only it reads: the aggregate
  // finished with `stage` applied to, or folding, each finish part, so its
  // whole output is never held.
  Frame finish_through(std::size_t aggregate, std::size_t stage);
  // The output of `stage`, a resident TOP_K over top_k_source_[stage]: each
  // finish part of the source, through the source's part chain, folded into
  // the TOP_K's winners as it is finalized (TopKWinners), so neither the
  // source's nor the chain's whole output is ever held.
  Frame top_k_of_parts(std::size_t stage);
  // The last stage of `aggregate`'s part chain, the chain run on every part.
  Frame finish_chain(std::size_t aggregate);
  // Whether every stage of `aggregate`'s part chain qualifies, qualified
  // from its last stage down as reading the last would, stopping at the
  // first rejected one; the stage that reads the chain then reads it as
  // usual, and nothing below the rejected stage runs.
  bool chain_qualifies(std::size_t aggregate);
  // `aggregate` (a generic AGGREGATE) finished with `each` applied to each
  // finish part.
  Frame finish_parts(std::size_t aggregate, std::function<Frame(Frame const&)> const& each);
  // `aggregate` (a generic AGGREGATE) finished into `fold`, part by part,
  // holding no part.
  void fold_parts(std::size_t aggregate, std::function<void(Frame const&)> const& fold);
  // `use` run on the state `aggregate` (a generic AGGREGATE) finishes from:
  // its breaker's, or a resident one's filled from its input, which folds
  // the input's finish parts when it is that input's part consumer, at any
  // depth.
  void with_finishing_state(std::size_t aggregate,
                            std::function<void(AggregateState&)> const& use);

  struct Visit final {
    std::size_t goal{kNone};
    std::vector<bool> eligible;
    std::vector<std::uint32_t> root_pass;
    std::vector<bool> ready;
    std::vector<bool> active;
    std::vector<bool> active_joins;
    std::vector<bool> waiting_guards;
    std::vector<bool> seen_guards;
    std::vector<std::size_t> observing;
    bool begun{};
    std::size_t probing_guard{kNone};
    bool probe_nonempty{};
    std::vector<std::optional<Frame>> chunk;
    std::vector<std::optional<Frame>> page;
    std::vector<bool> paging;
    std::vector<bool> joined;
    std::vector<std::unique_ptr<PairJoinState>> joins;
    // A LEFT SPATIAL_JOIN whose preserved region side is partitioned: one
    // state per partition, holding that partition's match state until its
    // unmatched rows are emitted.
    std::vector<std::vector<std::unique_ptr<SpatialJoinState>>> partition_joins;
    ProgramTableBinding const* binding{};
    std::uint64_t first_source_row{};
    bool streaming{};
    std::uint64_t chunk_ordinal{};
    std::vector<std::shared_ptr<Frame>> partition;
    PartitionedInput* partition_input{};
    bool partition_empty{};
  };
  void initialize_visit(Visit& visit);
  void drive_pass(bool replay);
  void drive_replays();
  [[nodiscard]] bool runnable(std::size_t stage) const {
    return pulled_[stage] && visit_->eligible[stage];
  }

  Env& env_;
  StageBinder const& binder_;
  StagePlan const& plan_;
  bool streamed_{};
  std::optional<std::size_t> streamed_slot_;
  StreamedInputFeed* feed_{};
  NativeContextState const* native_{};
  std::uint64_t* input_chunks_{};
  std::uint64_t* replay_chunks_{};
  std::uint64_t* replay_passes_{};
  bool own_current_inputs_{};
  struct ConsumerProgress final {
    std::uint64_t prefix{};
    std::uint64_t phase{};
  };
  std::vector<ConsumerProgress> consumer_progress_;
  // Per demanded streamed Read field mapping, by (read index, mapping index):
  // the SRID agreed by non-NULL rows of its evaluated chunks.
  std::map<std::pair<std::size_t, std::size_t>, SridAgreement> chunk_srids_;
  std::vector<StageRole> roles_;
  // Materialized stages collecting their own pages or chunks (breakers whose
  // implementation is not one; stage_roles.hpp).
  std::vector<bool> collected_;
  // The SPATIAL_JOIN a paged stage or a breaker over one descends from.
  std::vector<std::size_t> drivers_;
  // A SPATIAL_JOIN whose Point side is the streamed input (or chained below
  // such a join).
  std::vector<bool> stream_driven_;
  // Chained joins: the join whose pages a join's Point side reads (kNone for
  // a root join), and the root of its chain.
  std::vector<std::size_t> parents_;
  std::vector<std::size_t> roots_;
  // Earliest page-loop pass of each paged stage / breaker under its root:
  // a CONSTANT_JOIN needing the root's breakers of pass p runs in p + 1.
  // last_pass_ is the root's last dependency pass.
  std::vector<std::uint32_t> passes_;
  std::vector<std::uint32_t> last_pass_;
  Visit base_visit_;
  Visit* visit_{&base_visit_};
  // Union of consumers' demand, including LIMIT 0 and empty row guards.
  std::vector<bool> pulled_;
  std::vector<bool> after_stream_;
  // Completion belongs to the pass, not to allocation or finalization. A
  // completed aggregate can still finish through its sole consumer in parts.
  std::vector<bool> completed_;
  std::size_t guard_revision_{};
  bool has_guards_{};
  std::vector<std::optional<bool>> empty_guards_;
  std::vector<std::optional<bool>> qualifications_;
  std::vector<bool> qualification_attempted_;
  std::span<std::optional<bool> const> previous_qualifications_;
  std::vector<std::optional<Frame>> resident_;
  std::vector<std::unique_ptr<Breaker>> breakers_;
  std::vector<std::unique_ptr<PairJoinState>> join_preparations_;
  // Per SPATIAL_JOIN whose strategy is the region reduction.
  std::vector<std::unique_ptr<RegionReduction>> reductions_;
  // Per FILTER whose strategy is the region point count.
  std::vector<std::unique_ptr<RegionPointCount>> point_counts_;
  // Per KNN_JOIN whose strategy is the group bound.
  std::vector<std::unique_ptr<KnnGroupBound>> bounds_;
  // Per generic AGGREGATE: the stage its finish feeds part by part (its
  // only consumer, reading nothing else): a FILTER, PROJECT or generic
  // AGGREGATE, or the stage above a resident TOP_K's source
  // (top_k_source_); or kNone.
  std::vector<std::size_t> part_consumer_;
  // Per resident TOP_K: the generic AGGREGATE whose finish parts it folds
  // (its input, or the AGGREGATE whose part chain ends at its input), or
  // kNone. The source's part consumer is the chain's first stage, or the
  // TOP_K.
  std::vector<std::size_t> top_k_source_;
  // Per generic AGGREGATE whose part consumer is a FILTER or PROJECT: that
  // stage, then each FILTER or PROJECT that is the only reader of the one
  // before (all resident, one input each), which run on every part in
  // order; per stage, the AGGREGATE whose parts the chain it ends runs over
  // (when the chain has more than one stage), or kNone.
  std::vector<std::vector<std::size_t>> part_chain_;
  std::vector<std::size_t> chain_tail_of_;
  std::vector<std::uint64_t> evaluations_;
  // Per LIMIT stage that decides some relation's row errors.
  std::vector<std::unique_ptr<RowErrorScope>> row_error_scopes_;
  bool rewindable_{};
  std::vector<PartitionedInput*> partitioned_;
  // Per SPATIAL_JOIN and KNN_JOIN: the index in
  // partitioned_ of the input its partitioned side reads (kNone: resident).
  std::vector<std::size_t> region_inputs_;
  std::vector<bool> activated_providers_;
  std::vector<bool> resolving_providers_;
  std::vector<std::vector<Column>> provider_values_;
  std::vector<std::optional<StatusError>> provider_row_errors_;
  StageRuntime* previous_runtime_{};
  ResultSink* result_sink_{};
};

}
