# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


# Declares sections the registrations of a target (TARGET <target>, every
# suffix) or of one registration (BASE <target><suffix>) must run in an entry,
# of the merge tier with MERGE. Callable anywhere before the check runs.
function(cugeo_geometry_cudf_require_live_stage_sections)
  cmake_parse_arguments(PARSE_ARGV 0 arg "MERGE" "TARGET;BASE" "SECTIONS")
  if(NOT arg_SECTIONS OR (arg_TARGET AND arg_BASE) OR NOT (arg_TARGET OR arg_BASE))
    message(FATAL_ERROR "cugeo_geometry_cudf_require_live_stage_sections: one of TARGET and BASE, and SECTIONS")
  endif()
  foreach(_section IN LISTS arg_SECTIONS)
    set_property(GLOBAL APPEND PROPERTY CUGEO_GEOMETRY_CUDF_LIVE_STAGE_REQUIRED
      "${arg_TARGET}|${arg_BASE}|${arg_MERGE}|${_section}")
  endforeach()
endfunction()

# Section groups by target, from per-section timings (the logs print each
# section's wall time and executions): every group well under the longest
# single section of the suite.
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_error_parity_test
  "joins=joins" "filters=filters" "region_empty=region_empty_labels"
  "constant_empty=constant_empty_labels" "diagnostics=diagnostics" "nan_radius=nan_radius_labels")
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_executor_test
  "per_value=per_value_srid_declarations,per_value_srid_filters,unit_cases"
  "faults=fault_recovery"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_lease_test
  "allocation_failures=allocation_failures" "release_retry=release_retry"
  "release_retry_existence=release_retry_existence"
  "release_retry_metric_top_k=release_retry_metric_top_k"
  "retire_recovered=retire_recovered"
  "retire_abandoned=retire_abandoned")
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_executor_edges_test
  "faults=fused_fault_recovery"
  "replay_subqueries_0=replay_subqueries_0"
  "replay_subqueries_1=replay_subqueries_1"
  "replay_subqueries_2=replay_subqueries_2"
  "replay_subqueries_3=replay_subqueries_3,bounded_subquery_count"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_join_test
  "faults=fault_injection_q4_within,fault_injection_sparse_both_pairs,fault_injection_two_consumers"
  "part2_faults_od=part2_faults_od"
  "part2_faults_intra=part2_faults_intra"
  "part2_faults_chain_0=part2_faults_chain_0"
  "part2_faults_chain_1=part2_faults_chain_1"
  "part2_faults=part2_faults"
  "pages=paging,oracle_pages,oracle_odd_chunks,capacity_halving"
  "ordered_value_errors=ordered_value_errors"
  "value_errors_paged_0=ordered_value_errors_paged_sampled_0,ordered_value_errors_paged_sampled_2"
  "value_errors_paged_1=ordered_value_errors_paged_sampled_1,ordered_value_errors_paged_sampled_3"
  "value_errors_joins=ordered_value_errors_joins"
  "limit_value_errors=limit_value_errors,limit_value_errors_partitioned,limit_knn_errors,search_row_bound,search_null_rows"
  "limit_value_errors_grids=limit_value_errors_grids"
  "residuals=residuals,constant_operands,qual_order_leniency"
  "chains=chains,region_prefilters"
  "empty_sides=empty_operand_sides,srid_empty_sides,srid_empty_topology,srid_ordered_topology,srid_constant_sides"
  rest)
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_join_test ordered_value_errors)
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_join_test_int64_text ordered_value_errors)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_breaker_geometry_test
  "review_adversarial=review_adversarial"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_join_regression_test
  "repeated_region=repeated_region"
  "chained_region=pass_through_chained_region_side"
  rest)
# Its LEFT null-extended sections run in shares (kLeftNullParts and
# kReviewLeftNullParts in the test; a share not named here runs in rest).
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_breaker_region_test
  "regions=regions_through_breakers"
  "mixed_layouts=mixed_layouts" "null_chunk_regions=null_chunk_regions"
  "point_operand_merged=point_operand_merged" "null_chunk_points=null_chunk_points"
  "region_points=region_points" "point_operand_capacity_merge=point_operand_capacity_merge"
  "point_operand_capacity=point_operand_capacity"
  "left_null_0=left_null_extended_0" "left_null_1=left_null_extended_1"
  "review_left_nulls_0=review_left_nulls_0" "review_left_nulls_1=review_left_nulls_1"
  "review_left_nulls_2=review_left_nulls_2" "review_left_nulls_3=review_left_nulls_3"
  rest)
# point_operand_capacity injects at every spatial call; point_operand_capacity_merge
# is its merge-tier form.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_breaker_region_test point_operand_capacity)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_point_consumers_test
  "no_general=metric,hull"
  "fused=metric_top_k,region_count,grouped_region"
  "joins=point_join,point_join_pages,point_join_pages_left,point_join_negative_empty,residual"
  "knn=knn,knn_target_partitions"
  "readers=distance,pair_predicate,join_chain,region_pairs"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_join_classify_test
  "malformed_classification=malformed_classification"
  "sdk_statuses=sdk_statuses"
  "sdk_statuses_merge=sdk_statuses_merge"
  "within=within" "contains=contains" "intersects=intersects" "covers=covers"
  "covered_by=covered_by" "dwithin=dwithin"
  "dwithin_merge=dwithin_merge"
  "overlap_merge_16k=overlap_merge_16k" "overlap_merge_16k_cursor=overlap_merge_16k_cursor"
  "overlap_merge_default=overlap_merge_default"
  "index_sharing=index_sharing"
  "index_sharing_partitioned=index_sharing_partitioned"
  "limited_chain=limited_chain"
  rest)
# One group per predicate and share of its merge cases (kMergeShares in the
# test).
foreach(_predicate within contains intersects covers covered_by)
  foreach(_part RANGE 3)
    list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_join_classify_test 0
         "${_predicate}_merge_${_part}=${_predicate}_merge_${_part}")
  endforeach()
endforeach()
# rest is the overlap section; the overlap_merge_* groups are its merge-tier
# form.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_join_classify_test
  sdk_statuses within contains intersects covers covered_by dwithin rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_grouped_region_test
  "sdk_statuses=sdk_statuses"
  "sdk_statuses_merge=sdk_statuses_merge"
  "forms_0=forms_0" "forms_1=forms_1"
  "region_preserving_left=region_preserving_left"
  "repeated_keys_0=repeated_keys_in_one_merge_0"
  "repeated_keys_1=repeated_keys_in_one_merge_1"
  "repeated_keys_2=repeated_keys_in_one_merge_2"
  "faults=faults"
  "keys=keys" "aggregate_types=aggregate_types"
  "shapes=canonical_shapes,declines"
  rest)
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_grouped_region_test sdk_statuses)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_semi_join_test
  "equi_semi=equi_semi" "equi_anti=equi_anti"
  "fallback_semi=existence_fallback_semi" "fallback_anti=existence_fallback_anti"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_left_join_test
  "faults=faults"
  "faults_chain=faults_chain"
  "launch_faults=launch_faults"
  "region_preserving=region_preserving"
  "chains=chains,month_keys,geometry_through_breakers"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_geometry_case_test
  "faults=faults"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_join_reuse_test
  "chains=chains"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_equi_join_test
  "pool_0=pool_exhaustion_0" "pool_1=pool_exhaustion_1" "pool_2=pool_exhaustion_2"
  "equi_joins_0=equi_joins_0" "equi_joins_1=equi_joins_1" "equi_joins_2=equi_joins_2"
  "equi_joins_3=equi_joins_3" "equi_joins_4=equi_joins_4" "equi_joins_5=equi_joins_5"
  "limit_residual_errors=limit_residual_errors"
  "limit_residual_wrapped=limit_residual_errors_wrapped"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_hull_aggregate_test
  "per_value_labels=per_value_labels"
  "per_value_labels_generic=per_value_labels_generic"
  "adversarial_0=adversarial_0" "adversarial_1=adversarial_1"
  "adversarial_fine=adversarial_fine"
  "faults=faults"
  "skewed_bounds=skewed_bounds"
  "spill=spill"
  "pool=pool_errors,pool_exhaustion_sampled"
  "pool_exhaustion=pool_exhaustion"
  rest)
# One group per skewed mode (kSkewedModes in the test) and per share of the
# skewed fault part's calls (kSkewedFaultParts).
foreach(_part RANGE 9)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_hull_aggregate_test 0
       "skewed_${_part}=skewed_${_part}")
endforeach()
foreach(_part RANGE 2)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_hull_aggregate_test 0
       "merge_bound_faults_${_part}=skewed_merge_bound_faults_${_part}")
endforeach()
# adversarial_fine is the finer sweep of adversarial, which stays in the
# merge tier. pool_exhaustion fails each pool allocation of a run in turn;
# its merge-tier form, pool_exhaustion_sampled in the pool group, fails every
# seventh.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_aggregate_test adversarial_fine
  pool_exhaustion)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_hull_top_k_test
  "spill=spill"
  "faults=faults"
  "faults_streamed_0=faults_streamed_0" "faults_streamed_1=faults_streamed_1"
  "faults_streamed_2=faults_streamed_2"
  "exhaustion=exhaustion" "chunk_size=chunk_size"
  "adversarial_merge=adversarial_merge"
  rest)
# One group per share of stress and spill_merge (kStressParts and
# kSpillMergeParts in the test) and per schedule (kScheduleParts), the split
# schedule in kSplitScheduleShares groups.
foreach(_part RANGE 2)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_hull_top_k_test 0
       "stress_${_part}=stress_${_part}")
endforeach()
foreach(_part RANGE 5)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_hull_top_k_test 0
       "spill_merge_${_part}=spill_merge_${_part}")
endforeach()
foreach(_part 0 1 2 3 4_0 4_1 4_2)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_hull_top_k_test 0
       "schedules_${_part}=schedules_${_part}")
endforeach()
# One entry per adversarial spill mode (kAdversarialParts in the test; a
# section the test does not have fails the entry). The spill_merge_<n>
# groups are the merge-tier form of spill. adversarial_merge, a reduced form
# of the adversarial_<mode> entries, runs nightly with them: no adversarial
# hull top-k entry runs in the merge tier.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_top_k_test spill adversarial_merge)
foreach(_mode RANGE 12)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_hull_top_k_test ${_mode}
       "adversarial_${_mode}=adversarial_${_mode}")
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_top_k_test adversarial_${_mode})
endforeach()
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_knn_join_test
  "tie_order=ordered_tie_order"
  "ordered=ordered_average,ordered_chained"
  "ordered_cancellation=ordered_cancellation"
  "faults_0=fault_injection_0,capacity_halving" "faults_1=fault_injection_1"
  "ranked=ranked" "ranked_avg_query=ranked_avg_query" "ranked_avg_fill=ranked_avg_fill"
  "ranked_gaps=ranked_gaps,ranked_fill_targets"
  "tolerance=tolerance_by_vendor,self_cycles"
  "target_partitions=target_partitions"
  rest)
# target_partitions crosses both partition layouts with every case family;
# the target_partitions_merge_<n> groups are its merge-tier form, one case
# family each (kTargetPartitionFamilies in the test) over the uneven layout.
set(_cugeo_geometry_cudf_knn_join_target_partitions_merge)
set(_cugeo_geometry_cudf_knn_join_target_partitions_reduced)
foreach(_family RANGE 11)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_knn_join_test -1
    "target_partitions_merge_${_family}=target_partitions_reduced_${_family}")
  list(APPEND _cugeo_geometry_cudf_knn_join_target_partitions_merge
    "target_partitions_merge_${_family}")
  list(APPEND _cugeo_geometry_cudf_knn_join_target_partitions_reduced
    "target_partitions_reduced_${_family}")
endforeach()
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_join_test target_partitions)
cugeo_geometry_cudf_require_live_stage_sections(
  BASE cugeo_geometry_cudf_live_stage_knn_join_test MERGE
  SECTIONS ${_cugeo_geometry_cudf_knn_join_target_partitions_reduced})
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_knn_top_k_test
  "sdk_statuses=sdk_statuses"
  "sdk_statuses_merge=sdk_statuses_merge"
  "q12_general=q12_general"
  "q12_ties=q12_ties"
  "q12_general_pages=q12_general_pages"
  "q12_ties_pages=q12_ties_pages"
  "q12_general_pages_merge_0=q12_general_pages_merge_0"
  "q12_general_pages_merge_1=q12_general_pages_merge_1"
  "q12_general_pages_merge_2=q12_general_pages_merge_2"
  "q12_general_pages_merge_3=q12_general_pages_merge_3"
  "q12_ties_pages_merge_0=q12_ties_pages_merge_0"
  "q12_ties_pages_merge_1=q12_ties_pages_merge_1"
  "q12_ties_pages_merge_2=q12_ties_pages_merge_2"
  "q12_ties_pages_merge_3=q12_ties_pages_merge_3"
  "variants_0=variants_0" "variants_1=variants_1"
  "generic_regions_tip=generic_regions_tip"
  "generic_regions_weight=generic_regions_weight"
  "extrema_0=extrema_0" "extrema_1=extrema_1" "extrema_2=extrema_2" "extrema_3=extrema_3"
  "extrema_4=extrema_4"
  "faults=fault_injection"
  "target_partitions=target_partitions"
  "target_partitions_merge_0=target_partitions_reduced_0"
  "target_partitions_merge_1=target_partitions_reduced_1"
  "target_partitions_merge_2=target_partitions_reduced_2"
  "target_partitions_merge_3=target_partitions_reduced_3"
  rest)
# The Q12 groups of the main entry run nightly: the application-resource
# rerun runs q12_general, q12_ties and the q12_*_pages_merge_1 groups in the
# merge tier. target_partitions crosses two layouts, both tables, k, the
# orders and the page capacities; the target_partitions_merge_<n> groups are
# its merge-tier form, a subset in four families (kTargetPartitionFamilies in
# the test): the uneven layout over the ties table at k 5 descending and its
# tied weights; the general table's vendor key and target-column cases; the
# empty stream and empty query side; and the constant side cases. The reruns
# that run target_partitions nightly skip the subset it contains.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_top_k_test sdk_statuses q12_general_pages q12_ties_pages
  q12_general q12_ties target_partitions)
foreach(_part RANGE 3)
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_top_k_test
       q12_general_pages_merge_${_part} q12_ties_pages_merge_${_part})
endforeach()
cugeo_geometry_cudf_require_live_stage_sections(
  TARGET cugeo_geometry_cudf_live_stage_knn_top_k_test SECTIONS target_partitions)
foreach(_suffix "" _router_coverage)
  cugeo_geometry_cudf_require_live_stage_sections(
    BASE cugeo_geometry_cudf_live_stage_knn_top_k_test${_suffix} MERGE
    SECTIONS target_partitions_reduced_0 target_partitions_reduced_1 target_partitions_reduced_2
             target_partitions_reduced_3)
endforeach()
# The application-resource rerun pages Q12 through pinned host memory in its
# q12_*_pages_merge_1 groups, and runs the generic FULL STATE stages in rest.
# The other q12_*_pages_merge_<n> groups and the full page sweeps run
# nightly, as above, and so do the target partitions, whose pages the main
# entry checks, and the extrema_<n>, variants_<n> and generic_regions_<n>
# groups, which the main entry runs in the merge tier. A host_allocator's
# blocks are each registered with cuMemHostRegister, and an entry's time
# tracks the blocks it allocates (the census line of its log): the merge-tier
# groups of the rerun keep to about 13000 of them.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_top_k_test_application_resource
  q12_general_pages q12_ties_pages target_partitions variants_0 variants_1
  generic_regions_tip generic_regions_weight)
foreach(_part RANGE 4)
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_top_k_test_application_resource
       extrema_${_part})
endforeach()
foreach(_part 0 2 3)
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_top_k_test_application_resource
       q12_general_pages_merge_${_part} q12_ties_pages_merge_${_part})
endforeach()
# The equality join's cases are spread over equi_joins_<n> by call index, so
# every share covers a mix of key types, join kinds and consumers. Shares 1
# (an Int32 key, a cross join, IS NOT DISTINCT FROM and an aggregate) and 4
# (a residual, two key pairs, a LEFT join) stay in the merge tier of the
# application-resource rerun; share 0 adds the build-once run and runs
# nightly with the rest.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_equi_join_test_application_resource
  equi_joins_0 equi_joins_2 equi_joins_3 equi_joins_5)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_partitioned_region_test
  "deferred_inner=deferred_inner" "deferred_left=deferred_left"
  "inner_0=inner_0" "inner_1=inner_1"
  "region_preserving_left=region_preserving_left" "keys=keys"
  "declines_left=declines_left" "declines_inner=declines_inner"
  "spatial_join_0=spatial_join_0" "spatial_join_1=spatial_join_1"
  "spatial_join_2=spatial_join_2" "spatial_join_3=spatial_join_3"
  "spatial_join_4=spatial_join_4" "spatial_join_5=spatial_join_5"
  "spatial_join_6=spatial_join_6"
  rest)
# One group per share of the empty-prefix, inner and partitioned cases
# (kEmptyPrefixParts, kInnerParts and kPartitionParts in the test).
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_point_join_test
  "per_value_srid=per_value_srid_joins" "observed_uniform=observed_uniform_joins"
  "per_value_empty=per_value_empty_fallback"
  "empty_prefix_0=empty_prefix_chunks_0" "empty_prefix_1=empty_prefix_chunks_1"
  "empty_prefix_2=empty_prefix_chunks_2" "empty_prefix_3=empty_prefix_chunks_3" rest)
foreach(_part RANGE 7)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_point_join_test 0
       "inner_${_part}=inner_${_part}")
endforeach()
foreach(_part RANGE 8)
  list(INSERT _cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_point_join_test 0
       "partitions_${_part}=partitions_${_part}")
endforeach()
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_pair_metric_areas_test
  "per_value=per_value"
  "faults=fault_injection"
  "q9=q9" "q9_tables=q9_tables"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_join_residual_test
  "faults=faults"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_region_join_test
  "cases_0=cases_0" "cases_1=cases_1" "cases_2=cases_2"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_aggregate_spill_test
  "text_modes_0=text_modes_0" "text_modes_1=text_modes_1" "text_modes_2=text_modes_2"
  "text_modes_3=text_modes_3,text_modes_4,text_relief,text_finish_parts"
  "text_modes_5=text_modes_5"
  "text_narrowed_finish_0=text_narrowed_finish_0"
  "text_narrowed_finish_1=text_narrowed_finish_1"
  "text_finish=text_narrowed_finish_2,text_uncounted_finish"
  "float64_narrowed_finish_0=float64_narrowed_finish_0"
  "float64_narrowed_finish_1=float64_narrowed_finish_1"
  "float64_finish=float64_narrowed_finish_2,float64_uncounted_finish"
  "text_step_failures_0=text_step_failures_0"
  "text_step_failures_1=text_step_failures_1"
  "text_step_failures_2=text_step_failures_2"
  "text_step_failures_3=text_step_failures_3"
  "text_step_failures_4=text_step_failures_4"
  "text_step_failures_5=text_step_failures_5"
  "text_step_failures_6=text_step_failures_6"
  "text_step_failures_7=text_step_failures_7"
  "text_step_failures_8=text_step_failures_8"
  "float64_modes_0=float64_modes_0,float64_relief"
  "float64_modes_1=float64_modes_1,float64_finish_parts"
  "float64_modes_2=float64_modes_2,float64_step_failures_0"
  "float64_modes_3=float64_modes_3"
  "ordered_average_0=ordered_average_0"
  "ordered_average_1=ordered_average_1" "ordered_average_2=ordered_average_2"
  "ordered_average_3=ordered_average_3" "ordered_average_4=ordered_average_4"
  "ordered_average_5=ordered_average_5"
  "ordered_average_capped=ordered_average_capped"
  "ordered_key_shapes=ordered_key_shapes"
  "ordered_recurring=ordered_recurring,ordered_level_bound,ordered_failures"
  rest)
# The capped ordered AVG over 12,000 rows runs nightly (81 s on a GB300 MIG
# gate host); ordered_average_5 folds 6,000 rows in the merge tier.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_aggregate_spill_test ordered_average_capped)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_aggregate_chain_test
  "by_a=by_a,keyless"
  "by_count=by_count,by_a_projected"
  "keyless_projected=keyless_projected,three_level"
  "kinds_0=kinds_0" "kinds_1=kinds_1"
  "kinds_projected_0=three_level_projected,kinds_projected_0"
  "kinds_projected_1=kinds_projected_1" "kinds_projected_2=kinds_projected_2"
  "ordered_inner_0=ordered_inner_0" "ordered_inner_1=ordered_inner_1"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_knn_top_k_replay_test
  "replay_capacity_0=replay_capacity_0" "replay_capacity_1=replay_capacity_1"
  "replay_capacity_3=replay_capacity_3"
  "faults=fault_injection"
  "extrema=extrema"
  rest)
set(_cugeo_geometry_cudf_sections_cugeo_geometry_cudf_live_stage_knn_top_k_replay_keys_test
  "chunkings_0=chunkings_0" "chunkings_1=chunkings_1" "chunkings_2=chunkings_2"
  "hashed_keys_0=hashed_keys_0" "hashed_keys_1=hashed_keys_1"
  "generic_shapes_0=generic_shapes_0" "generic_shapes_1=generic_shapes_1"
  "generic_shapes_2=generic_shapes_2"
  rest)

# Groups the int64-text reruns skip. Fault injection fails cuda-provider
# calls, which never see text; the same programs run clean in the rerun's
# other groups. The q12 oracle cases read the same text column (vendor)
# through the same READ whatever their k, LIMIT or order; the rerun's rest
# group keeps the vendor text key, resident and streamed.
foreach(_target executor_test executor_edges_test join_test grouped_region_test
        left_join_test hull_aggregate_test hull_top_k_test knn_join_test knn_top_k_test)
  set(_cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_${_target} faults)
endforeach()
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_left_join_test faults_chain)
# Launch faults need the preloaded seam (live_stage_left_join_test.native.cmake), which
# only the main entry carries; the Q10 program runs with Int64 text in the
# rerun's rest group.
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_left_join_test launch_faults)
# Pool failures are injected below the stage; the same skewed hull program
# runs with Int64 text in the rerun's skewed groups. The merge bound faults
# groups inject failures at cuda-provider calls, which never see text, as
# the faults groups do.
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_hull_aggregate_test pool
  pool_exhaustion)
foreach(_part RANGE 2)
  list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_hull_aggregate_test
       merge_bound_faults_${_part})
endforeach()
set(_cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_equi_join_test pool_0 pool_1 pool_2)
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_hull_top_k_test
  faults_streamed_0 faults_streamed_1 faults_streamed_2 exhaustion chunk_size)
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_join_test
  part2_faults_od part2_faults_intra part2_faults_chain_0 part2_faults_chain_1 part2_faults)
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_knn_top_k_test
  q12_general q12_ties q12_general_pages q12_ties_pages)
foreach(_part RANGE 3)
  list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_knn_top_k_test
       q12_general_pages_merge_${_part} q12_ties_pages_merge_${_part})
endforeach()
# The merge-tier forms of spill, adversarial and target_partitions read no
# text the full groups do not.
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_knn_top_k_test
  target_partitions_merge_0 target_partitions_merge_1 target_partitions_merge_2
  target_partitions_merge_3)
# knn_join's fault injection runs in two groups, faults_0 and faults_1.
list(REMOVE_ITEM _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_knn_join_test faults)
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_knn_join_test
  ${_cugeo_geometry_cudf_knn_join_target_partitions_merge} faults_0 faults_1)
list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_hull_top_k_test
  adversarial_merge)
foreach(_part RANGE 5)
  list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_hull_top_k_test
       spill_merge_${_part})
endforeach()
# Int64-text groups that re-run what the main entries already cover in the
# merge tier run nightly (knn_top_k generic_regions_<n>, for one, key on
# trip::kTip and a target column, so Int64 offsets add no text path), and so
# do the rest groups of hull_aggregate and hull_top_k, knn_join's rest,
# ordered_cancellation, ranked, ranked_avg_*, ranked_gaps and tolerance
# groups, and the knn_top_k extrema_<n> and variants_<n> groups. The merge
# tier spills the text key in the main entry's spill_merge_<n> groups.
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_top_k_test_int64_text spill rest)
foreach(_part RANGE 2)
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_top_k_test_int64_text
       stress_${_part})
endforeach()
foreach(_part 0 1 2 3 4_0 4_1 4_2)
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_top_k_test_int64_text
       schedules_${_part})
endforeach()
foreach(_mode RANGE 12)
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_top_k_test_int64_text
       adversarial_${_mode})
endforeach()
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_aggregate_test_int64_text
  adversarial_0 adversarial_1 adversarial_fine skewed_bounds rest)
foreach(_part RANGE 9)
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_hull_aggregate_test_int64_text
       skewed_${_part})
endforeach()
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_top_k_test_int64_text
  generic_regions_tip generic_regions_weight target_partitions variants_0 variants_1)
foreach(_part RANGE 4)
  list(APPEND _cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_top_k_test_int64_text
       extrema_${_part})
endforeach()
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_knn_join_test_int64_text tie_order ordered
  ordered_cancellation target_partitions ranked ranked_avg_query ranked_avg_fill ranked_gaps
  tolerance rest)
set(_cugeo_geometry_cudf_nightly_cugeo_geometry_cudf_live_stage_grouped_region_test_int64_text forms_0 forms_1)

# Groups the application-resource reruns skip. The equi-join pool group
# fails allocations by replacing the upstream of the context's process device
# pool; a context with a device_allocator has no process pool, so the group
# has nothing to replace (its allocator's refusals are the hull aggregate
# test's device_allocator section).
set(_cugeo_geometry_cudf_application_resource_skip_cugeo_geometry_cudf_live_stage_equi_join_test pool_0 pool_1
  pool_2)

# Text and application-resource variants keep the SDK status merge representative;
# full router-coverage matrices use their own nightly registrations.
foreach(_stage grouped_region knn_top_k)
  list(APPEND _cugeo_geometry_cudf_int64_text_skip_cugeo_geometry_cudf_live_stage_${_stage}_test sdk_statuses)
endforeach()
list(APPEND _cugeo_geometry_cudf_application_resource_skip_cugeo_geometry_cudf_live_stage_knn_top_k_test
  sdk_statuses target_partitions_merge_0 target_partitions_merge_1 target_partitions_merge_2
  target_partitions_merge_3)

# The check the header describes. An entry runs the sections its
# CUGEO_GEOMETRY_CUDF_SECTIONS property names; "rest" entries and entries of a target
# with no groups name none.
function(_cugeo_geometry_cudf_check_live_stage_coverage)
  set(_fields "^([^|]*)\\|([^|]*)\\|([^|]*)\\|(.*)$")
  get_property(_entries GLOBAL PROPERTY CUGEO_GEOMETRY_CUDF_LIVE_STAGE_ENTRIES)
  get_property(_required GLOBAL PROPERTY CUGEO_GEOMETRY_CUDF_LIVE_STAGE_REQUIRED)
  foreach(_requirement IN LISTS _required)
    string(REGEX MATCH "${_fields}" _ "${_requirement}")
    set(_target "${CMAKE_MATCH_1}")
    set(_base "${CMAKE_MATCH_2}")
    set(_merge "${CMAKE_MATCH_3}")
    set(_section "${CMAKE_MATCH_4}")
    set(_matched)
    set(_covered)
    foreach(_item IN LISTS _entries)
      string(REGEX MATCH "${_fields}" _ "${_item}")
      set(_item_target "${CMAKE_MATCH_1}")
      set(_item_base "${CMAKE_MATCH_2}")
      set(_entry "${CMAKE_MATCH_3}")
      set(_directory "${CMAKE_MATCH_4}")
      if(NOT ((_target AND _target STREQUAL _item_target) OR (_base AND _base STREQUAL _item_base)))
        continue()
      endif()
      list(APPEND _matched ${_item_base})
      get_test_property(${_entry} CUGEO_GEOMETRY_CUDF_SECTIONS DIRECTORY "${_directory}" _sections)
      get_test_property(${_entry} LABELS DIRECTORY "${_directory}" _labels)
      if(_section IN_LIST _sections AND (NOT _merge OR "tier:merge" IN_LIST _labels))
        list(APPEND _covered ${_item_base})
      endif()
    endforeach()
    if(NOT _matched)
      message(FATAL_ERROR
        "section '${_section}' is required of target '${_target}' base '${_base}', which no "
        "live stage registration made")
    endif()
    list(REMOVE_DUPLICATES _matched)
    foreach(_registration IN LISTS _matched)
      if(NOT _registration IN_LIST _covered)
        if(_merge)
          set(_tier "merge-tier ")
        else()
          set(_tier "")
        endif()
        message(FATAL_ERROR
          "${_registration}: section '${_section}' is named by no ${_tier}entry; no group "
          "names it (a target with no groups names none), its group is skipped, or its "
          "entries are not in the merge tier after the membership manifest")
      endif()
    endforeach()
  endforeach()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL _cugeo_geometry_cudf_check_live_stage_coverage)

# Registers <target>[<suffix>] with the groups above (or as one entry), in
# the tiers above, subject to the coverage requirements above. SKIP_GROUPS
# leaves those groups out: neither their own entry nor "rest" runs their
# sections.
#   cugeo_geometry_cudf_add_live_stage_test(<target> [SUFFIX <s>] [TIMEOUT <seconds>]
#                                    [ENVIRONMENT <var=value>...]
#                                    [SKIP_GROUPS <group>...])
function(cugeo_geometry_cudf_add_live_stage_test target)
  cmake_parse_arguments(PARSE_ARGV 1 arg "NIGHTLY" "SUFFIX;TIMEOUT" "ENVIRONMENT;SKIP_GROUPS;MERGE_GROUPS")
  if(NOT arg_TIMEOUT)
    set(arg_TIMEOUT 1800)
  endif()
  set(_base "${target}${arg_SUFFIX}")
  set(_groups ${_cugeo_geometry_cudf_sections_${target}})
  set(_entries)
  set(_nightly)
  set(_sampled)
  if(NOT _groups)
    add_test(NAME ${_base} COMMAND ${target})
    list(APPEND _entries ${_base})
    if(arg_NIGHTLY)
      list(APPEND _nightly ${_base})
    endif()
  else()
    set(_named)
    foreach(_group IN LISTS _groups)
      if(NOT _group STREQUAL "rest")
        string(REGEX REPLACE "^[^=]*=" "" _sections "${_group}")
        string(REPLACE "," ";" _sections "${_sections}")
        list(APPEND _named ${_sections})
      endif()
    endforeach()
    foreach(_group IN LISTS arg_SKIP_GROUPS arg_MERGE_GROUPS _cugeo_geometry_cudf_nightly_${_base})
      if(NOT _group STREQUAL "rest" AND NOT "${_groups}" MATCHES "(^|;)${_group}=")
        message(FATAL_ERROR "${_base}: no section group '${_group}' to skip or tier")
      endif()
    endforeach()
    foreach(_group IN LISTS _groups)
      if(_group MATCHES "^([a-z0-9_]+)=" AND CMAKE_MATCH_1 IN_LIST arg_SKIP_GROUPS)
        continue()
      endif()
      if(_group STREQUAL "rest")
        set(_name rest)
        set(_args)
        foreach(_section IN LISTS _named)
          list(APPEND _args "-${_section}")
        endforeach()
      else()
        if(NOT _group MATCHES "^([a-z0-9_]+)=(.+)$")
          message(FATAL_ERROR "${_base}: bad section group '${_group}'")
        endif()
        set(_name ${CMAKE_MATCH_1})
        string(REPLACE "," ";" _args "${CMAKE_MATCH_2}")
      endif()
      add_test(NAME ${_base}_${_name} COMMAND ${target} ${_args})
      list(APPEND _entries ${_base}_${_name})
      if(NOT _group STREQUAL "rest")
        set_tests_properties(${_base}_${_name} PROPERTIES CUGEO_GEOMETRY_CUDF_SECTIONS "${_args}")
      endif()
      if(_name IN_LIST _cugeo_geometry_cudf_nightly_${_base}
         OR (arg_NIGHTLY AND NOT _name IN_LIST arg_MERGE_GROUPS))
        list(APPEND _nightly ${_base}_${_name})
      elseif(_name MATCHES "faults")
        list(APPEND _sampled ${_base}_${_name})
        add_test(NAME ${_base}_${_name}_every_call COMMAND ${target} ${_args})
        list(APPEND _entries ${_base}_${_name}_every_call)
        list(APPEND _nightly ${_base}_${_name}_every_call)
        set_tests_properties(${_base}_${_name}_every_call PROPERTIES CUGEO_GEOMETRY_CUDF_SECTIONS "${_args}")
      endif()
    endforeach()
  endif()
  foreach(_entry IN LISTS _entries)
    set_property(GLOBAL APPEND PROPERTY CUGEO_GEOMETRY_CUDF_LIVE_STAGE_ENTRIES
      "${target}|${_base}|${_entry}|${CMAKE_CURRENT_SOURCE_DIR}")
  endforeach()
  set_tests_properties(${_entries} PROPERTIES LABELS "gpu" TIMEOUT ${arg_TIMEOUT})
  if(arg_ENVIRONMENT)
    set_tests_properties(${_entries} PROPERTIES ENVIRONMENT "${arg_ENVIRONMENT}")
  endif()
  if(_nightly)
    set_property(TEST ${_nightly} APPEND PROPERTY LABELS tier:nightly)
  endif()
  if(_sampled)
    set_property(TEST ${_sampled} APPEND PROPERTY ENVIRONMENT CUGEO_GEOMETRY_CUDF_TEST_FAULT_CALLS=sampled)
  endif()
endfunction()
