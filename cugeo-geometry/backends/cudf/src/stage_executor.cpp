// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "stage_executor.hpp"
#include <cugeo/geometry/cudf_interop/runtime/session.hpp>

#include "api_boundary.hpp"
#include "cuda_failure.hpp"
#include "device_memory_pool.hpp"
#include "execute_preflight.hpp"
#include "native_bound_field_resolver.hpp"
#include "native_context_state.hpp"
#include "native_result_state.hpp"
#include "program_records.hpp"
#include "result_handle.hpp"
#include "spatial_memory_snapshot.hpp"
#include "stage_plan/stage_binding.hpp"
#include "stage_plan/stage_hull_span.hpp"
#include "stage_plan/stage_plan.hpp"
#include "stage_plan/stage_runtime.hpp"
#include "stage_plan/stage_values_internal.hpp"
#include "streamed_input.hpp"
#include "partitioned_input.hpp"

#include <cugeo/geometry/cudf_interop/runtime/session.hpp>
#include <cugeo/geometry/cuda/api.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

namespace cugeo::geometry::cudf::detail {
namespace {

cugeo_geometry_cudf_status map_memory_error(memory_error const& error) noexcept {
  switch (error.code()) {
    case memory_error_code::capacity_exceeded:
    case memory_error_code::arithmetic_overflow:
    case memory_error_code::relational_envelope_exceeded:
    case memory_error_code::spatial_envelope_exceeded:
      return CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED;
    case memory_error_code::resource_initialization_failed:
      return CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED;
    default:
      return CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE;
  }
}

void quarantine_work(void* opaque) noexcept {
  auto* native = static_cast<NativeContextState*>(opaque);
  if (native != nullptr) native->quarantine_pending_work();
}

// Releases the leases of `native` that earlier failed releases retained
// (NativeContextState::retained_leases()). A lease whose release fails again
// stays retained, and nothing raises into the execution that retries.
void retry_retained_leases(NativeContextState& native) noexcept {
  try {
    (void)native.retained_leases().retry();
  } catch (...) {
  }
}

bool query_profile_enabled() noexcept {
  auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_QUERY_PROFILE");
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// A profile field `name` holding each named count by its name.
template <class Names, class Counts>
std::string profile_counts(char const* name, Names const& names, Counts const& counts) {
  auto out = std::string{"\""} + name + "\":{";
  char const* separator = "\"";
  for (std::size_t i = 0; i < counts.size(); ++i) {
    if (names[i] == nullptr) continue;
    out += separator + std::string{names[i]} + "\":" + std::to_string(counts[i]);
    separator = ",\"";
  }
  return out + "}";
}

// The stage_program profile record's region-pair cursor fields.
std::string region_pair_cursor_profile(stage::Env::RegionPairCursors const& cursors) {
  using Cursors = stage::Env::RegionPairCursors;
  char ms[48];
  std::snprintf(ms, sizeof ms, "\"region_pair_cursor_ms\":%.3f", cursors.ms);
  return "\"region_pair_cursors\":" + std::to_string(cursors.opened) + "," +
         profile_counts("region_pair_cursor_strategies", Cursors::kStrategyNames,
                        cursors.strategies) +
         "," +
         profile_counts("region_pair_cursor_declines", Cursors::kDeclineNames, cursors.declines) +
         "," + ms;
}

// Env::device_headroom over one execution's query envelope.
struct DeviceHeadroom final {
  NativeContextState const* context{};
  query_reservation* query{};
};

// The relational envelope's headroom or the context's available device
// bytes, whichever is smaller.
std::uint64_t available_device_bytes(DeviceHeadroom const& headroom) {
  auto available = headroom.context->available_device_bytes();
  auto const relational = headroom.query->relational_telemetry();
  if (relational.envelope_bytes != 0) {
    auto const envelope = relational.envelope_bytes > relational.charged_live_bytes
                              ? relational.envelope_bytes - relational.charged_live_bytes
                              : std::uint64_t{};
    available = std::min(available, envelope);
  }
  return available;
}

// Under a device memory limit, at most what the context may still allocate
// (never 0, which reads as unbounded).
std::uint64_t relational_budget(NativeContextState const& context, std::uint64_t envelope) {
  if (!context.device_memory().limited()) return envelope;
  return std::min(envelope, std::max<std::uint64_t>(context.available_device_bytes(), 1));
}

std::uint64_t device_headroom(void* opaque) {
  return available_device_bytes(*static_cast<DeviceHeadroom const*>(opaque));
}

// Env::page_headroom: the relational envelope's headroom and, under a device
// memory limit, the context's sampled one. Without a limit the envelope
// alone, as relational_budget: a device reading per join run would grow
// with the chunks (contracts/host-calls.md).
std::uint64_t page_headroom(void* opaque) {
  auto const& headroom = *static_cast<DeviceHeadroom const*>(opaque);
  auto available = std::numeric_limits<std::uint64_t>::max();
  auto const relational = headroom.query->relational_telemetry();
  if (relational.envelope_bytes != 0) {
    available = relational.envelope_bytes > relational.charged_live_bytes
                    ? relational.envelope_bytes - relational.charged_live_bytes
                    : std::uint64_t{};
  }
  if (headroom.context->device_memory().limited()) {
    available = std::min(available, headroom.context->available_device_bytes());
  }
  return available;
}

std::uint64_t release_device_reserve(void* opaque) noexcept {
  return static_cast<DeviceHeadroom const*>(opaque)->context->device_memory().release_reserve();
}

// StreamedInputFeed's relief for a chunk read that ran out of device memory.
struct InputReclaim final {
  stage::StageRuntime* runtime{};
  stage::Env* env{};
};

// The least a reclaim asks the breakers to spill when no read size is known.
constexpr std::uint64_t kLeastInputReclaim = std::uint64_t{256} << 20;

std::uint64_t reclaim_for_input(void* opaque) {
  auto& reclaim = *static_cast<InputReclaim*>(opaque);
  auto const read = reclaim.env->input_read_bytes;
  auto const twice = read > std::numeric_limits<std::uint64_t>::max() / 2
                         ? std::numeric_limits<std::uint64_t>::max()
                         : 2 * read;
  auto const spilled = reclaim.runtime->spill_at_least(std::max(twice, kLeastInputReclaim));
  // The read may have failed for want of device memory the pool holds free
  // rather than for the limit. Returning it is not progress the retry can
  // count on, so only the spill is reported.
  if (reclaim.env->release_device_reserve != nullptr) {
    reclaim.env->release_device_reserve(reclaim.env->device_headroom_state);
  }
  return spilled;
}

}

AdmittedStageProgram::~AdmittedStageProgram() = default;

namespace {

// CUGEO_GEOMETRY_CUDF_STRATEGIES=default makes every stage run DEFAULT (stage_strategy.hpp).
stage::StrategyChoice strategy_choice() noexcept {
  auto const* value = std::getenv("CUGEO_GEOMETRY_CUDF_STRATEGIES");
  return value != nullptr && std::string_view{value} == "default" ? stage::StrategyChoice::kDefault
                                                                    : stage::StrategyChoice::kRuleTable;
}

// The strategies profile record: each stage's implementation, demand kinds,
// chosen strategy, declined rows and fused segments, before any device work.
void profile_strategies(stage::StagePlan const& plan) {
  std::string line = "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"strategies\",\"stages\":[";
  for (auto const& value : plan.stages()) {
    if (value.index != 0) line += ',';
    line += "{\"stage\":" + std::to_string(value.index) + ",\"implementation\":\"" +
            stage::implementation_name(value.implementation) + "\",\"demands\":[";
    auto const terms = plan.demands(value.index);
    for (std::size_t i = 0; i < terms.size(); ++i) {
      if (i != 0) line += ',';
      line += terms[i].kind == CUGEO_GEOMETRY_CUDF_DEMAND_REDUCE  ? "\"REDUCE\""
              : terms[i].kind == CUGEO_GEOMETRY_CUDF_DEMAND_BOUND ? "\"BOUND\""
                                                    : "\"VALUE\"";
    }
    auto const& chosen = plan.strategy(value.index);
    line += std::string{"],\"strategy\":\""} + stage::strategy_name(chosen.strategy) +
            "\",\"reads_demand\":" + (stage::reads_demand(chosen.strategy) ? "true" : "false") +
            ",\"declined\":[";
    for (std::size_t i = 0; i < chosen.declined.size(); ++i) {
      if (i != 0) line += ',';
      line += std::string{"{\"strategy\":\""} + stage::strategy_name(chosen.declined[i].strategy) +
              "\",\"reason\":\"" + chosen.declined[i].reason + "\"}";
    }
    line += "],\"segments\":[";
    auto const labels = plan.segment_labels(value.index);
    for (std::size_t i = 0; i < labels.size(); ++i) {
      if (i != 0) line += ',';
      line += "\"" + labels[i] + "\"";
    }
    line += "]}";
  }
  line += "]}\n";
  std::fputs(line.c_str(), stderr);
  std::fflush(stderr);
}

}

std::unique_ptr<AdmittedStageProgram> admit_stage_program(
    cugeo_geometry_cudf_context* context, cugeo_geometry_cudf_program* program, cugeo_geometry_cudf_execute_desc const* descriptor,
    cugeo_geometry_cudf_table_chunk_stream const* chunk_stream,
    std::span<cugeo_geometry_cudf_table_partition_stream const> partitions, bool stream_result) {
  auto const started = std::chrono::steady_clock::now();
  validate_execute_request(context, program, descriptor);
  auto* resource = context->memory_resource();
  auto admitted = std::make_unique<AdmittedStageProgram>(resource);
  admitted->started = started;
  auto const* schema = program->execution_schema();
  if (schema == nullptr || context->native_state() == nullptr) {
    throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "missing native execute state");
  }
  // Pure CPU admission, before any device work: the closed per-implementation
  // validation, the Read schema and decode proof, the complete execute
  // preflight, and the stream contract.
  admitted->context = context;
  admitted->program = program;
  admitted->descriptor = descriptor;
  admitted->chunk_stream = chunk_stream;
  admitted->schema = schema;
  admitted->plan =
      std::make_unique<stage::StagePlan const>(program->descriptor(), strategy_choice());
  admitted->binder =
      std::make_unique<stage::StageBinder const>(*program, *admitted->plan, resource);
  admitted->preflight = validate_execute(context, program, descriptor, resource,
                                         real_binding_native_ops(), &admitted->binder->hook());
  if (chunk_stream != nullptr) {
    admitted->streamed = streamed_input_slots(
        admitted->preflight->binding(), descriptor->inputs[chunk_stream->input_ordinal].table,
        resource);
  }
  // Partitioned inputs bind partition by partition; the descriptor's
  // (empty) tables only name their slots.
  std::vector<std::size_t> partitioned_slots;
  std::vector<std::size_t> owners;
  for (auto const& partition : partitions) {
    admitted->partitioned.push_back(std::make_unique<PartitionedInput>(
        context,
        RetainedLeases{
            static_cast<NativeContextState*>(context->native_state())->retained_leases().quarantine()},
        program, *descriptor, partition, admitted->preflight->binding(), resource,
        &admitted->binder->hook()));
    for (auto const slot : admitted->partitioned.back()->slots()) {
      partitioned_slots.push_back(slot);
      owners.push_back(admitted->partitioned.size() - 1);
    }
  }
  if (query_profile_enabled()) profile_strategies(*admitted->plan);
  stage::check_stage_executable(*admitted->plan, admitted->binder->schema(), admitted->streamed,
                                chunk_stream != nullptr && chunk_stream->replay == CUGEO_GEOMETRY_CUDF_CHUNK_STREAM_REWINDABLE,
                                partitioned_slots, owners);
  if (stream_result) {
    if (chunk_stream != nullptr || !partitions.empty()) {
      throw StatusError(CUGEO_GEOMETRY_CUDF_INTERNAL_FAILURE, "result stream over streamed inputs");
    }
    admitted->stream_shape =
        stage::result_stream_shape(*admitted->plan, admitted->binder->schema());
    // Everything the execution reads was copied or retained above.
    admitted->descriptor = nullptr;
  }
  return admitted;
}

cugeo_geometry_cudf_result* execute_stage_program(cugeo_geometry_cudf_context* context,
                                    cugeo_geometry_cudf_program* program,
                                    cugeo_geometry_cudf_execute_desc const* descriptor,
                                    cugeo_geometry_cudf_table_chunk_stream const* chunk_stream,
                                    std::span<cugeo_geometry_cudf_table_partition_stream const> partitions,
                                    NativeResultOps const& result_ops) {
  auto admitted =
      admit_stage_program(context, program, descriptor, chunk_stream, partitions, false);
  return run_stage_program(*admitted, result_ops, nullptr);
}

cugeo_geometry_cudf_result* run_stage_program(AdmittedStageProgram& admitted,
                                NativeResultOps const& result_ops,
                                stage::ResultSink* sink) {
  auto const started = admitted.started;
  auto* const context = admitted.context;
  auto* const program = admitted.program;
  auto const* const descriptor = admitted.descriptor;
  auto const* const chunk_stream = admitted.chunk_stream;
  auto* const resource = admitted.resource;
  auto const* const schema = admitted.schema;
  auto const& plan = *admitted.plan;
  auto const& binder = *admitted.binder;
  auto& preflight = admitted.preflight;
  auto const& streamed = admitted.streamed;
  auto const partition_count = admitted.partitioned.size();
  std::vector<PartitionedInput*> partitioned_inputs;
  for (auto const& input : admitted.partitioned) partitioned_inputs.push_back(input.get());
  (void)program;

  auto& native_context = *static_cast<NativeContextState*>(context->native_state());
  auto const envelopes = preflight->envelopes();
  NativeResultRequest const request{preflight->contract(), preflight->result_version(),
                                    preflight->result_owner(),
                                    preflight->row_domain_version(),
                                    preflight->row_domain_owner()};
  auto const stream = ::cuda::stream_ref{
      reinterpret_cast<cudaStream_t>(native_context.execution_stream())};
  auto* hooks = stage::stage_runtime_test_hooks();
  double advance_ms{};
  std::uint64_t chunks{};
  std::uint64_t replay_passes{};
  std::uint64_t replay_chunks{};
  std::uint64_t input_reclaims{};
  double partition_ms{};
  std::uint64_t partition_scans{};
  std::uint64_t partition_pulls{};
  std::uint64_t partitions_seen{};
  std::uint64_t partition_restores{};
  stage::Env::PointMetricScans point_metric{};
  stage::Env::SpatialJoins spatial_join{};
  stage::Env::KnnJoins knn_join{};
  stage::Env::KnnTopKs knn_top_k{};
  stage::Env::OverlapAreas overlap_areas{};
  stage::Env::RegionPairCursors region_pair_cursors{};
  std::uint64_t relational_allocations{};
  std::uint64_t guarded_evaluations{};
  std::uint64_t segment_frames{};
  std::uint64_t segment_declined_frames{};
  std::uint64_t prepared_index_hits{};
  std::uint64_t result_rows{};
  std::unique_ptr<NativeResultState> state;
  try {
    // On a context that allocates from a process pool, the execution's end,
    // however it ends, makes the idle release of the pools' reserve pending,
    // and arms it when no other execution or reservation is running. Any
    // other context neither waits for that release nor holds it off.
    std::optional<IdleReleaseHold> idle_hold;
    if (native_context.admission_pool() != nullptr) {
      idle_hold.emplace(IdleReleaseHold::Work::execution);
    }
    // Each retained lease was borrowed on this context's stream. Its release
    // synchronizes that stream before the SDK frees the lease, which orders
    // every read of the borrowed memory before the free; the retry blocks on
    // this context's stream alone.
    retry_retained_leases(native_context);
    // Each execution sizes its work from the device as it finds it.
    invalidate_device_free_samples();
    auto primary = native_context.primary_scope();
    struct ScopeShown final {
      AdmittedStageProgram& admitted;
      ~ScopeShown() { admitted.scope = nullptr; }
    } const shown{admitted};
    admitted.scope = &primary;
    auto ownership = make_native_projection_auxiliary();
    ownership->configure_work_quarantine(quarantine_work, &native_context);
    auto feed = chunk_stream == nullptr
        ? std::make_unique<StreamedInputFeed>(preflight->take_binding())
        : std::make_unique<StreamedInputFeed>(context, program, *descriptor,
                                              *chunk_stream, preflight->take_binding(),
                                              resource, &binder.hook());
    feed->account_input_advance(&advance_ms);
    feed->retire_on_failure(stream, quarantine_work, &native_context);
    ownership->adopt_query(native_context.admit_query(
        query_envelope{envelopes[0], envelopes[1], envelopes[2]}), context);
    ownership->query().transition(execution_stage::exact_evaluation);
    ownership->mark_work_may_be_enqueued();
    auto const before = spatial_memory(native_context.spatial_context());
    std::unique_ptr<ResultColumns> table;
    {
      stage::Env env{plan,
                     *schema,
                     stream,
                     ownership->query().relational_resource(),
                     ownership->query_owner(),
                     RetainedLeases{native_context.retained_leases().quarantine()},
                     native_context.spatial_context(),
                     native_context.cuda_context(),
                     native_context.device_ordinal(),
                     hooks != nullptr ? &hooks->faults : nullptr,
                     {},
                     0,
                     0,
                     quarantine_work,
                     &native_context,
                     {},
                     {},
                     0,  // join_stop_rows: set per join run
                     // SPATIAL_JOIN pages: the test override, else sized from
                     // the query's relational budget (envelope 2), within the
                     // context's device memory limit.
                     hooks != nullptr ? hooks->spatial_join_page_capacity : 0,
                     relational_budget(native_context, envelopes[2]),
                     {},
                     {},
                     {},
                     // KNN_JOIN pages: the test override, else sized as
                     // SPATIAL_JOIN's.
                     hooks != nullptr ? hooks->knn_join_page_capacity : 0,
                     {}};
      if (hooks != nullptr) {
        env.point_pair_metric_page_capacity = hooks->point_pair_metric_page_capacity;
      }
      env.parameters = preflight.get();
      env.prepared_geometries = &native_context.prepared_geometries();
      env.coordinate_transforms = &native_context.coordinate_transforms();
      env.maximum_rows = native_context.maximum_rows();
      env.knn_join.timed = query_profile_enabled();
      env.hull.timed = query_profile_enabled();
      if (env.hull.timed) env.hull.span_events = std::make_shared<stage::HullSpanEvents>();
      env.collect_pair_predicate_stats = hooks != nullptr;
      env.region_index_sharing = hooks == nullptr || !hooks->region_index_sharing_off;
      DeviceHeadroom headroom{&native_context, &ownership->query()};
      env.device_headroom = device_headroom;
      env.page_headroom = page_headroom;
      env.device_headroom_state = &headroom;
      env.release_device_reserve = release_device_reserve;
      try {
        stage::StageRuntime runtime{env, binder, streamed, feed->rewindable(), partitioned_inputs};
        runtime.open_result_sink(sink);
        // A read the producer cannot fit spills breaker state to the host,
        // as much as the read needs, and is retried.
        InputReclaim reclaim{&runtime, &env};
        feed->reclaim_on_exhaustion(reclaim_for_input, &reclaim);
        feed->release_on_retire(env.retained_exports.get());
        for (auto* input : partitioned_inputs) {
          input->reclaim_on_exhaustion(reclaim_for_input, &reclaim);
          input->release_on_retire(env.retained_exports.get());
          input->account_input_advance(&partition_ms);
          input->retire_on_failure(stream, quarantine_work, &native_context);
          input->cache_partitions(hooks == nullptr || !hooks->region_partition_cache_off);
        }
        feed->measure_chunks(native_context.spatial_context());
        runtime.drive_input(*feed, native_context, chunks, replay_chunks, replay_passes);
        table = runtime.finish(feed->binding(), ownership->query().relational_resource());
        feed->reclaim_on_exhaustion(nullptr, nullptr);
        feed->release_on_retire(nullptr);
        for (auto* input : partitioned_inputs) {
          input->reclaim_on_exhaustion(nullptr, nullptr);
          input->release(stream);
          input->release_on_retire(nullptr);
          partition_scans += input->scans();
          partition_pulls += input->pulls();
          partitions_seen = std::max<std::uint64_t>(partitions_seen, input->partitions());
          input_reclaims += input->reclaims();
          partition_restores += input->restores();
        }
        if (hooks != nullptr) {
          hooks->region_index_peak = env.region_index_peak;
          hooks->evaluations.assign(runtime.evaluations().begin(),
                                    runtime.evaluations().end());
          hooks->chunks = chunks;
          hooks->replay_passes = replay_passes;
          hooks->rewinds = feed->rewinds();
          hooks->replay_chunks = replay_chunks;
          hooks->input_reclaims = feed->reclaims();
          hooks->input_chunk_bytes = feed->largest_chunk_bytes();
          hooks->input_read_used = env.input_read_bytes;
          hooks->region_partition_scans = partition_scans;
          hooks->region_partition_pulls = partition_pulls;
          hooks->region_partition_restores = partition_restores;
          hooks->point_metric = env.point_metric;
          hooks->top_k_selections = env.top_k.selection_calls;
          hooks->spatial_join_runs = env.spatial_join.runs;
          hooks->equi_join_runs = env.equi_join.runs;
          hooks->equi_join_builds = env.equi_join.builds;
          hooks->equi_join_left_builds = env.equi_join.left_builds;
          hooks->equi_join_pages = env.equi_join.pages;
          hooks->equi_join_pairs = env.equi_join.pairs;
          hooks->equi_join_probe_splits = env.equi_join.probe_splits;
          hooks->row_sorts = env.row_sorts;
          hooks->rank_columns = env.rank_columns;
          hooks->sliced_id_columns = env.sliced_id_columns;
          hooks->hull_reductions = env.hull.reductions;
          stage::settle_hull_spans(env);
          hooks->hull = env.hull;
          hooks->spatial_join_pages = env.spatial_join.pages;
          hooks->spatial_join_pairs = env.spatial_join.pairs;
          hooks->spatial_join_index_pairs = env.spatial_join.index_pairs;
          hooks->spatial_join_max_page_pairs = env.spatial_join.max_page_pairs;
          hooks->spatial_join_index_preparations = env.spatial_join.index_preparations;
          hooks->spatial_join_compacted_point_runs = env.spatial_join.compacted_point_runs;
          hooks->spatial_join_counted_expansions = env.spatial_join.counted_expansions;
          hooks->spatial_join_first_page_capacity = env.spatial_join.first_page_capacity;
          hooks->spatial_join_min_page_bound = env.spatial_join.min_page_bound;
          hooks->spatial_join_capacity_retries = env.spatial_join.capacity_retries;
          hooks->spatial_join_residual_pairs = env.spatial_join.residual_pairs;
          hooks->spatial_join_early_stops = env.spatial_join.early_stops;
          hooks->spatial_join_unmatched_rows = env.spatial_join.unmatched_rows;
          hooks->spatial_join_unmatched_pages = env.spatial_join.unmatched_pages;
          hooks->spatial_join_classified_points = env.spatial_join.classified_points;
          hooks->spatial_join_classify_declines = env.spatial_join.classify_declines;
          hooks->spatial_join_cursor_runs = env.spatial_join.cursor_runs;
          hooks->spatial_join_existence_runs = env.spatial_join.existence_runs;
          hooks->spatial_join_existence_candidates = env.spatial_join.existence_candidates;
          hooks->spatial_join_existence_refinements = env.spatial_join.existence_refinements;
          hooks->spatial_join_existence_scratch_bytes = env.spatial_join.existence_scratch_bytes;
          hooks->spatial_join_region_first_match_runs =
              env.spatial_join.region_first_match_runs;
          hooks->spatial_join_grid_runs = env.spatial_join.grid_runs;
          hooks->spatial_join_classify_splits = env.spatial_join.classify_splits;
          hooks->spatial_join_indexed_residual_batches =
              env.spatial_join.indexed_residual_batches;
          hooks->spatial_join_indexed_residual_points = env.spatial_join.indexed_residual_points;
          hooks->spatial_join_indexed_residual_pairs = env.spatial_join.indexed_residual_pairs;
          hooks->spatial_join_indexed_residual_max_pairs =
              env.spatial_join.indexed_residual_max_pairs;
          hooks->spatial_join_indexed_residual_rejects =
              env.spatial_join.indexed_residual_rejects;
          hooks->spatial_join_region_pair_runs = env.spatial_join.region_pair_runs;
          hooks->spatial_join_keyed_runs = env.spatial_join.keyed_runs;
          hooks->spatial_join_point_equality_runs = env.spatial_join.point_equality_runs;
          hooks->spatial_join_point_equality_reads = env.spatial_join.point_equality_reads;
          hooks->spatial_join_point_equality_max_pairs = env.spatial_join.point_equality_max_pairs;
          hooks->spatial_join_probe_index_preparations =
              env.spatial_join.probe_index_preparations;
          hooks->carried_geometry_rows = env.carried_geometry_rows;
          hooks->convex_hull_rows = env.convex_hull_rows;
          hooks->hull_list_rows = env.hull_list_rows;
          hooks->region_layout_merges = env.region_layout_merges;
          hooks->merged_families = env.merged_families;
          hooks->point_layout_conversions = env.point_layout_conversions;
          hooks->point_layout_declines = env.point_layout_declines;
          hooks->guarded_evaluations = env.guarded_evaluations;
          hooks->guarded_reads = env.guarded_reads;
          hooks->segment_frames = env.segment_frames;
          hooks->segment_declined_frames = env.segment_declined_frames;
          hooks->segment_selections = env.segment_selections;
          hooks->segment_maps_composed = env.segment_maps_composed;
          hooks->segment_replayed_projects = env.segment_replayed_projects;
          hooks->point_coordinate_rows = env.point_coordinate_rows;
          hooks->pair_predicates = env.pair_predicates;
          hooks->knn_join = env.knn_join;
          hooks->point_pair_metric = env.point_pair_metric;
          hooks->overlap_areas = env.overlap_areas;
          hooks->region_pair_cursors = env.region_pair_cursors;
        }
        input_reclaims += feed->reclaims();
        point_metric = env.point_metric;
        spatial_join = env.spatial_join;
        knn_join = env.knn_join;
        knn_top_k = env.knn_top_k;
        overlap_areas = env.overlap_areas;
        region_pair_cursors = env.region_pair_cursors;
        guarded_evaluations = env.guarded_evaluations;
        segment_frames = env.segment_frames;
        segment_declined_frames = env.segment_declined_frames;
        prepared_index_hits = env.prepared_index_hits;
        // Geometry literals are released with `env`; retire their readers.
        require_cuda(cudaStreamSynchronize(stream.get()), "retire stage program work");
        // Nothing is in flight until result publication enqueues more: a
        // rejection in between frees the closure and keeps the context.
        ownership->mark_work_retired();
      } catch (...) {
        // A semantic or resource rejection after device work was submitted:
        // retire that work so the query closure frees normally and the
        // context stays usable. If retirement fails, the closure (and the
        // literal geometries) are quarantined instead of freed.
        if (cudaStreamSynchronize(stream.get()) == cudaSuccess) {
          ownership->mark_work_retired();
        } else {
          // Intentionally leaked: in-flight work may still read them.
          (void)new std::map<std::size_t, MaterializedGeometryLiteral>(
              std::move(env.literals));
        }
        try {
          throw;
        } catch (stage::values_internal::DemandFailure const& failure) {
          std::rethrow_exception(failure.cause);
        }
      }
      if (hooks != nullptr) hooks->region_indexes_left = env.region_indexes.size();
    }
    // The execution's work is retired (synchronized above).
    {
      auto const relational = ownership->query().relational_telemetry();
      relational_allocations = relational.upstream_total_allocations;
      if (hooks != nullptr) hooks->relational_peak_bytes = relational.upstream_peak_bytes;
    }
    auto const after = spatial_memory(native_context.spatial_context());
    auto const growth = after.owned_device_peak_bytes > before.owned_device_bytes
        ? after.owned_device_peak_bytes - before.owned_device_bytes
        : std::uint64_t{0};
    if (hooks != nullptr) hooks->spatial_peak_growth_bytes = growth;
    if (sink != nullptr) {
      // Every row went to the sink as a batch of its own; the execution's
      // scratch is freed with the runtime above.
      result_rows = sink->rows();
      ownership->query().complete();
      primary.finish();
      return nullptr;
    }
    stage::inject_post_retirement_failure(1);
    result_rows = static_cast<std::uint64_t>(table->rows);
    {
      // The result columns are copies or CugeoGeometryCuda exports and the work
      // that read the inputs is retired: the result keeps the program (and
      // so the context), not the input tables or the last streamed chunk.
      auto binding = feed->take_binding();
      binding->release_tables();
      ownership->adopt_binding(std::move(binding));
    }
    ownership->adopt_columns(std::move(table));
    // The result keeps the geometry exports it adopted: their bytes stay
    // charged to the spatial budget and move to the result with it.
    ownership->charge_adopted_spatial(before, after, growth);
    stage::inject_post_retirement_failure(2);
    ownership->query().transition(execution_stage::result);
    stage::inject_post_retirement_failure(3);
    ownership->publish_result(native_context.limited(envelopes[3]));
    ownership->mark_work_may_be_enqueued();
    state = build_native_transformed_table_result_owned(
        context, *schema, request, stream, resource, result_ops, {},
        std::move(ownership));
    primary.finish();
  } catch (memory_error const& error) {
    throw StatusError(map_memory_error(error), "execute stage program memory");
  }
  auto* result = create_result_handle(context, std::move(state), resource);
  if (query_profile_enabled()) {
    auto const wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    std::fprintf(stderr,
                 "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"operator\","
                 "\"operator\":\"stage_program\",\"elapsed_ms\":%.3f,\"result_rows\":%llu,"
                 "\"input_advance_ms\":%.3f,\"input_chunks\":%llu,"
                 "\"input_replay_passes\":%llu,\"input_replay_chunks\":%llu,"
                 "\"input_reclaims\":%llu,"
                 "\"point_metric_scans\":%llu,"
                 "\"point_metric_capacity_retries\":%llu,"
                 "\"point_metric_published_frames\":%llu,"
                 "\"point_metric_reused_distances\":%llu,"
                 "\"candidate_pairs\":%llu,\"refinement_pairs\":%llu,"
                 "\"exact_match_pairs\":%llu,"
                 "\"spatial_join_runs\":%llu,\"spatial_join_pages\":%llu,"
                 "\"spatial_join_pairs\":%llu,\"spatial_join_index_pairs\":%llu,"
                 "\"spatial_join_index_preparations\":%llu,"
                 "\"spatial_join_page_capacity\":%llu,"
                 "\"spatial_join_unmatched_rows\":%llu,"
                 "\"spatial_join_classified_points\":%llu,"
                 "\"spatial_join_classify_declines\":%llu,"
                 "\"spatial_join_cursor_runs\":%llu,"
                 "\"spatial_join_existence_runs\":%llu,"
                 "\"spatial_join_existence_candidates\":%llu,"
                 "\"spatial_join_existence_refinements\":%llu,"
                 "\"spatial_join_existence_kernel_launches\":%llu,"
                 "\"spatial_join_existence_scalar_reads\":%llu,"
                 "\"spatial_join_existence_scratch_bytes\":%llu,"
                 "\"spatial_join_classify_splits\":%llu,"
                 "\"spatial_join_point_order_pages\":%llu,"
                 "\"spatial_join_point_order_declines\":%llu,"
                 "\"spatial_join_residual_pairs\":%llu,"
                 "\"spatial_join_indexed_residual_batches\":%llu,"
                 "\"spatial_join_indexed_residual_points\":%llu,"
                 "\"spatial_join_indexed_residual_pairs\":%llu,"
                 "\"spatial_join_indexed_residual_max_pairs\":%llu,"
                 "\"spatial_join_indexed_residual_rejects\":%llu,"
                 "\"spatial_join_region_pair_runs\":%llu,"
                 "\"spatial_join_keyed_runs\":%llu,\"spatial_join_point_equality_runs\":%llu,"
                 "\"spatial_join_region_first_match_runs\":%llu,"
                 "\"spatial_join_probe_index_preparations\":%llu,"
                 "\"prepared_index_hits\":%llu,"
                 "\"knn_join_runs\":%llu,\"knn_join_pages\":%llu,"
                 "\"knn_join_pairs\":%llu,\"knn_join_index_preparations\":%llu,"
                 "\"knn_join_page_capacity\":%llu,\"knn_join_capacity_retries\":%llu,"
                 "\"knn_join_ranked_batches\":%llu,\"knn_join_boundary_searches\":%llu,"
                 "\"knn_join_boundary_readbacks\":%llu,\"knn_join_boundary_entries\":%llu,"
                 "\"knn_join_target_partitions\":%llu,\"knn_join_candidate_merges\":%llu,"
                 "\"knn_join_candidate_ms\":%.3f,\"knn_join_target_partition_ms\":%.3f,%s,"
                 "\"knn_top_k_fast_frames\":%llu,\"knn_top_k_generic_frames\":%llu,"
                 "\"knn_top_k_kernel_declines\":%llu,\"knn_top_k_full_state_frames\":%llu,"
                 "\"knn_top_k_replay_kept_rows\":%llu,\"knn_top_k_replay_folded_rows\":%llu,"
                 "\"knn_top_k_index_preparations\":%llu,"
                 "\"knn_top_k_generic_reason\":%s%s%s,"
                 "\"overlap_area_calls\":%llu,\"overlap_area_pairs\":%llu,%s,"
                 "\"guarded_evaluations\":%llu,"
                 "\"segment_frames\":%llu,\"segment_declined_frames\":%llu,"
                 "\"relational_allocations\":%llu}\n",
                 wall_ms - advance_ms, static_cast<unsigned long long>(result_rows), advance_ms,
                 static_cast<unsigned long long>(chunks),
                 static_cast<unsigned long long>(replay_passes),
                 static_cast<unsigned long long>(replay_chunks),
                 static_cast<unsigned long long>(input_reclaims),
                 static_cast<unsigned long long>(point_metric.scans),
                 static_cast<unsigned long long>(point_metric.capacity_retries),
                 static_cast<unsigned long long>(point_metric.published),
                 static_cast<unsigned long long>(point_metric.reused),
                 static_cast<unsigned long long>(spatial_join.candidate_pairs),
                 static_cast<unsigned long long>(spatial_join.refinement_pairs),
                 static_cast<unsigned long long>(spatial_join.exact_match_pairs),
                 static_cast<unsigned long long>(spatial_join.runs),
                 static_cast<unsigned long long>(spatial_join.pages),
                 static_cast<unsigned long long>(spatial_join.pairs),
                 static_cast<unsigned long long>(spatial_join.index_pairs),
                 static_cast<unsigned long long>(spatial_join.index_preparations),
                 static_cast<unsigned long long>(spatial_join.first_page_capacity),
                 static_cast<unsigned long long>(spatial_join.unmatched_rows),
                 static_cast<unsigned long long>(spatial_join.classified_points),
                 static_cast<unsigned long long>(spatial_join.classify_declines),
                 static_cast<unsigned long long>(spatial_join.cursor_runs),
                 static_cast<unsigned long long>(spatial_join.existence_runs),
                 static_cast<unsigned long long>(spatial_join.existence_candidates),
                 static_cast<unsigned long long>(spatial_join.existence_refinements),
                 static_cast<unsigned long long>(spatial_join.existence_kernel_launches),
                 static_cast<unsigned long long>(spatial_join.existence_scalar_reads),
                 static_cast<unsigned long long>(spatial_join.existence_scratch_bytes),
                 static_cast<unsigned long long>(spatial_join.classify_splits),
                 static_cast<unsigned long long>(spatial_join.point_order_pages),
                 static_cast<unsigned long long>(spatial_join.point_order_declines),
                 static_cast<unsigned long long>(spatial_join.residual_pairs),
                 static_cast<unsigned long long>(spatial_join.indexed_residual_batches),
                 static_cast<unsigned long long>(spatial_join.indexed_residual_points),
                 static_cast<unsigned long long>(spatial_join.indexed_residual_pairs),
                 static_cast<unsigned long long>(spatial_join.indexed_residual_max_pairs),
                 static_cast<unsigned long long>(spatial_join.indexed_residual_rejects),
                 static_cast<unsigned long long>(spatial_join.region_pair_runs),
                 static_cast<unsigned long long>(spatial_join.keyed_runs),
                 static_cast<unsigned long long>(spatial_join.point_equality_runs),
                 static_cast<unsigned long long>(spatial_join.region_first_match_runs),
                 static_cast<unsigned long long>(spatial_join.probe_index_preparations),
                 static_cast<unsigned long long>(prepared_index_hits),
                 static_cast<unsigned long long>(knn_join.runs),
                 static_cast<unsigned long long>(knn_join.pages),
                 static_cast<unsigned long long>(knn_join.pairs),
                 static_cast<unsigned long long>(knn_join.index_preparations),
                 static_cast<unsigned long long>(knn_join.first_page_capacity),
                 static_cast<unsigned long long>(knn_join.capacity_retries),
                 static_cast<unsigned long long>(knn_join.ranked_batches),
                 static_cast<unsigned long long>(knn_join.boundary_searches),
                 static_cast<unsigned long long>(knn_join.boundary_readbacks),
                 static_cast<unsigned long long>(knn_join.boundary_entries),
                 static_cast<unsigned long long>(knn_join.target_partitions),
                 static_cast<unsigned long long>(knn_join.candidate_merges),
                 static_cast<double>(knn_join.candidate_ns) / 1e6,
                 static_cast<double>(knn_join.partition_ns) / 1e6,
                 profile_counts("knn_join_strategies", knn_join.kStrategyNames,
                                knn_join.strategies)
                     .c_str(),
                 static_cast<unsigned long long>(knn_top_k.fast_frames),
                 static_cast<unsigned long long>(knn_top_k.generic_frames),
                 static_cast<unsigned long long>(knn_top_k.kernel_declines),
                 static_cast<unsigned long long>(knn_top_k.full_state_frames),
                 static_cast<unsigned long long>(knn_top_k.replay_kept_rows),
                 static_cast<unsigned long long>(knn_top_k.replay_folded_rows),
                 static_cast<unsigned long long>(knn_top_k.index_preparations),
                 knn_top_k.generic_reason == nullptr ? "" : "\"",
                 knn_top_k.generic_reason == nullptr ? "null" : knn_top_k.generic_reason,
                 knn_top_k.generic_reason == nullptr ? "" : "\"",
                 static_cast<unsigned long long>(overlap_areas.calls),
                 static_cast<unsigned long long>(overlap_areas.pairs),
                 region_pair_cursor_profile(region_pair_cursors).c_str(),
                 static_cast<unsigned long long>(guarded_evaluations),
                 static_cast<unsigned long long>(segment_frames),
                 static_cast<unsigned long long>(segment_declined_frames),
                 static_cast<unsigned long long>(relational_allocations));
    std::fflush(stderr);
    if (partition_count != 0) {
      std::fprintf(stderr,
                   "{\"cugeo_geometry_cudf_query_profile\":1,\"stage\":\"region_partitions\","
                   "\"inputs\":%zu,\"partitions\":%llu,\"scans\":%llu,\"pulls\":%llu,"
                   "\"producer_ms\":%.3f}\n",
                   partition_count, static_cast<unsigned long long>(partitions_seen),
                   static_cast<unsigned long long>(partition_scans),
                   static_cast<unsigned long long>(partition_pulls), partition_ms);
      std::fflush(stderr);
    }
  }
  return result;
}

}
