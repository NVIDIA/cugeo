# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Buffer curves, the region union engine, the region overlay passes and
# MakeValid: one object library linked into the SDK and into the tests that
# drive the internal passes directly.
add_library(cugeo_geometry_cuda_buffer_objects OBJECT
  src/device/segments/primitives.cu
  src/device/segments/ring_facts.cu
  src/device/segments/chunk_list.cu
  src/device/segments/ring_clip.cu
  src/device/segments/str_order.cu
  src/device/geometry_buffer.cu
  src/device/buffer_rings.cu
  src/device/buffer_simplify.cu
  src/device/buffer_points.cu
  src/device/buffer_rows.cu
  src/device/region_union.cu
  src/device/grouped_region_union.cu
  src/device/grouped_region_union_cascade.cu
  src/device/unary_union_routes.cu
  src/device/region_union_ranges.cu
  src/device/region_union_renode.cu
  src/device/region_union_paired.cu
  src/device/region_union_rows.cu
  src/device/region_union_noder.cu
  src/device/region_union_noding.cu
  src/device/region_union_snap.cu
  src/device/region_union_pixels.cu
  src/device/region_union_index.cu
  src/device/region_union_pairs.cu
  src/device/region_union_certify.cu
  src/device/region_union_depth.cu
  src/device/region_union_propagate.cu
  src/device/region_union_stars.cu
  src/device/region_union_operand_sides.cu
  src/device/region_union_rings.cu
  src/device/region_union_polygons.cu
  src/device/region_union_areas.cu
  src/device/region_union_holes.cu
  src/device/region_union_order.cu
  src/device/region_overlay_rows.cu
  src/device/region_overlay_curves.cu
  src/device/region_overlay_lower.cu
  src/device/region_overlay_wkb.cu
  src/device/region_overlay_areas.cu
  src/device/region_overlay_assemble.cu
  src/device/make_valid.cu
  src/device/make_valid_subjects.cu
  src/device/make_valid_edges.cu
  src/device/make_valid_validity.cu
  src/device/make_valid_rounds.cu
  src/device/make_valid_results.cu
  src/device/make_valid_wkb.cu)
cugeo_geometry_cuda_follow_properties(cugeo_geometry_cuda_buffer_objects)
target_include_directories(cugeo_geometry_cuda_buffer_objects PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(cugeo_geometry_cuda_buffer_objects PRIVATE
  "$<TARGET_PROPERTY:cugeo_geometry_cuda,COMPILE_OPTIONS>")
target_link_libraries(cugeo_geometry_cuda_buffer_objects PRIVATE ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET})
target_sources(cugeo_geometry_cuda PRIVATE $<TARGET_OBJECTS:cugeo_geometry_cuda_buffer_objects>)

if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME unary_union_fixture TARGET cugeo_geometry_cuda_unary_union_fixture
    SOURCES tests/geometry/unary_union_fixture.cpp LANGUAGE CXX
    INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CUDAToolkit_INCLUDE_DIRS}"
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures" LABELS host geometry buffer TIMEOUT 60)

  # cugeo_geometry_cuda_buffer_test(<target> <source> <argument>...) builds <target>
  # from <source> and the engine objects with cugeo_geometry_cuda's compile options,
  # passing <argument>... to cugeo_geometry_cuda_add_test.
  function(cugeo_geometry_cuda_buffer_test target source)
    cugeo_geometry_cuda_add_test(TARGET ${target} SOURCES ${source} $<TARGET_OBJECTS:cugeo_geometry_cuda_buffer_objects>
      LANGUAGE CXX CUDA INCLUDES "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}"
      SOURCE_DIR SDK_OPTIONS LINK CUDA::cudart ${ARGN})
  endfunction()

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_buffer_curves tests/geometry/buffer_curves.cu
    NAME buffer_curves_oracle LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME buffer_curves_oracle TARGET cugeo_geometry_cuda_buffer_curves SANITIZERS memcheck initcheck
    LABELS gpu geometry buffer TIMEOUT 600)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_buffer_filter tests/geometry/buffer_filter.cu
    NAME buffer_filter_oracle LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME buffer_filter_oracle TARGET cugeo_geometry_cuda_buffer_filter
    SANITIZERS memcheck racecheck synccheck ARGS --small LABELS gpu geometry buffer TIMEOUT 900)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_buffer_curves_reference tests/geometry/buffer_curves_reference.cu
    NAME buffer_curves_reference LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 600)

  # The ring facts' orientation against the serial sums and their boxes
  # against ring_chunk_facts; the sanitizers run its `small` form (the
  # fold, the serial warp sums and the repeat removal), racecheck one case
  # per entry so each fits the merge tier's timeout on the slowest host.
  # Tier: every merge, but for the racecheck of the tiled column cut past one
  # width at widths 1 and 2 and folded by segments at width 1, which take
  # 80 s to 180 s each on an L20: nightly. Racecheck of the other folds at
  # those widths stays in every merge.
  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_buffer_ring_orientation tests/geometry/buffer_ring_orientation.cu
    OPTIONS $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
    NAME buffer_ring_orientation LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME buffer_ring_orientation SANITIZERS memcheck initcheck synccheck
    ARGS small LABELS gpu geometry buffer TIMEOUT 600)
  set(_ring_orientation_cases empty hand_built corpus strategy_limits tiled joins routes)
  foreach(_width 1 2 64 8192)
    list(APPEND _ring_orientation_cases tiled_cut_${_width} tiled_cut_twice_${_width} tiled_segment_${_width})
  endforeach()
  # Racecheck of these runs nightly. The merge tier keeps the cut past two
  # widths at width 1 (tiled_cut_twice_1), width 2 by segment, and every
  # fold at widths 64 and 8192.
  set(_ring_orientation_nightly tiled_cut_1 tiled_segment_1 tiled_cut_2 tiled_cut_twice_2)
  foreach(_case IN LISTS _ring_orientation_cases)
    if(_case IN_LIST _ring_orientation_nightly)
      cugeo_geometry_cuda_add_test(NAME buffer_ring_orientation_${_case} TARGET cugeo_geometry_cuda_buffer_ring_orientation
        SANITIZERS racecheck ARGS small ${_case} LABELS gpu geometry buffer tier:nightly TIMEOUT 600)
    else()
      cugeo_geometry_cuda_add_test(NAME buffer_ring_orientation_${_case} TARGET cugeo_geometry_cuda_buffer_ring_orientation
        SANITIZERS racecheck ARGS small ${_case} LABELS gpu geometry buffer TIMEOUT 300)
    endif()
  endforeach()
  cugeo_geometry_cuda_add_test(NAME buffer_ring_orientation_registration
    COMMAND $<TARGET_FILE:cugeo_geometry_cuda_buffer_ring_orientation> --registered ${_ring_orientation_cases}
    LABELS gpu geometry buffer TIMEOUT 120)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_buffer_row_ranges tests/geometry/buffer_row_ranges.cu
    NAME buffer_row_ranges LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_grid_predicates tests/geometry/grid_predicates.cu
    NAME grid_predicates LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 120)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_midpoint_bounds tests/geometry/midpoint_bounds.cu
    NAME midpoint_bounds LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME midpoint_bounds SANITIZERS memcheck initcheck
    LABELS gpu geometry buffer overlay TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_readback_words tests/geometry/readback_words.cu
    NAME readback_words LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME readback_words SANITIZERS initcheck LABELS gpu geometry buffer overlay TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_snap tests/geometry/region_union_snap.cu
    NAME region_union_snap LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_index tests/geometry/region_union_index.cu
    NAME region_union_index LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME region_union_index SANITIZERS memcheck initcheck
    LABELS gpu geometry buffer overlay TIMEOUT 600)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union tests/geometry/region_union.cu
    NAME region_union_oracle LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_null_payload tests/geometry/region_union_null_payload.cu
    NAME region_union_null_payload_run ARGS run LABELS gpu geometry union RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME region_union_null_payload_gather TARGET cugeo_geometry_cuda_region_union_null_payload
    ARGS gather LABELS gpu geometry union RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME region_union_null_payload_bounded TARGET cugeo_geometry_cuda_region_union_null_payload
    ARGS bounded LABELS gpu geometry union RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME region_union_null_payload_readback TARGET cugeo_geometry_cuda_region_union_null_payload
    ARGS readback LABELS gpu geometry union RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME region_union_null_payload TARGET cugeo_geometry_cuda_region_union_null_payload
    SANITIZERS memcheck initcheck LEAK_CHECK LABELS gpu geometry union TIMEOUT 60)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_operand_sides tests/geometry/region_union_operand_sides.cu
    NAME region_union_operand_sides ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LINK cugeo::geometry_cuda_test_support
    LABELS gpu geometry union RUN_SERIAL TIMEOUT 300)
  target_sources(cugeo_geometry_cuda_region_union_operand_sides PRIVATE tests/geometry/workspace_tracking.cpp)
  cugeo_geometry_cuda_add_test(NAME region_union_operand_models TARGET cugeo_geometry_cuda_region_union_operand_sides
    ARGS --models LABELS gpu geometry union RUN_SERIAL TIMEOUT 300)
  cugeo_geometry_cuda_add_test(NAME region_union_operand_models TARGET cugeo_geometry_cuda_region_union_operand_sides
    SANITIZERS memcheck initcheck LEAK_CHECK ARGS --models
    LABELS gpu geometry union TIMEOUT 900)
  # synccheck of the models, one entry per model family (--models N).
  foreach(_family RANGE 3)
    cugeo_geometry_cuda_add_test(NAME region_union_operand_models_${_family}
      TARGET cugeo_geometry_cuda_region_union_operand_sides SANITIZERS synccheck ARGS --models ${_family}
      LABELS gpu geometry union TIMEOUT 900)
  endforeach()
  cugeo_geometry_cuda_add_test(NAME region_union_operand_models TARGET cugeo_geometry_cuda_region_union_operand_sides
    SANITIZERS racecheck ARGS --models LABELS gpu geometry union tier:nightly TIMEOUT 1800)
  # initcheck of the retained corpus; region_union_operand_models_initcheck
  # covers the models.
  cugeo_geometry_cuda_add_test(NAME region_union_operand_sides SANITIZERS initcheck
    ARGS --retained "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LABELS gpu geometry union TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME region_union_operand_sides SANITIZERS synccheck
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LABELS gpu geometry union TIMEOUT 900)
  # synccheck of the full corpus nightly; every merge, the launch scope.
  set_property(TEST region_union_operand_sides_synccheck APPEND PROPERTY LABELS tier:nightly)
  # Memcheck of the full corpus nightly; every merge, the launch scope, which
  # with --models launches every kernel configuration of the full corpus
  # (region_union_launch_coverage).
  cugeo_geometry_cuda_add_test(NAME region_union_operand_sides SANITIZERS memcheck
    LEAK_CHECK ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LABELS gpu geometry union tier:nightly TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME region_union_operand_launches TARGET cugeo_geometry_cuda_region_union_operand_sides
    SANITIZERS memcheck synccheck LEAK_CHECK ARGS --launches "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LABELS gpu geometry union TIMEOUT 900)
  # Racecheck of the full corpus nightly: the retry failure models, then one
  # fold of the rows per entry so each fits its timeout on the slowest host;
  # a typed error row takes minutes under racecheck, and each fold has one.
  cugeo_geometry_cuda_add_test(NAME region_union_operand_failures TARGET cugeo_geometry_cuda_region_union_operand_sides
    SANITIZERS racecheck ARGS --failures "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LABELS gpu geometry union tier:nightly TIMEOUT 900)
  set(_operand_folds 24)
  math(EXPR _operand_last_fold "${_operand_folds} - 1")
  foreach(_fold RANGE ${_operand_last_fold})
    cugeo_geometry_cuda_add_test(NAME region_union_operand_fold_${_fold} TARGET cugeo_geometry_cuda_region_union_operand_sides
      SANITIZERS racecheck ARGS --fold ${_fold} ${_operand_folds} "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
      LABELS gpu geometry union tier:nightly TIMEOUT 900)
  endforeach()

  find_program(_region_union_uv uv)
  find_program(_region_union_nsys nsys)
  if(_region_union_uv AND _region_union_nsys)
    cugeo_geometry_cuda_add_test(NAME region_union_launch_coverage
      COMMAND "${CMAKE_COMMAND}" "-DUV_PROGRAM=${_region_union_uv}" "-DNSYS_PROGRAM=${_region_union_nsys}"
        "-DGEOMETRY_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/../.."
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/region_union_launch_coverage.cmake" --
        "$<TARGET_FILE:cugeo_geometry_cuda_region_union_operand_sides>"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures" "${CMAKE_CURRENT_BINARY_DIR}/launch-coverage"
      ENVIRONMENT "PYTHONDONTWRITEBYTECODE=1"
      LABELS gpu geometry union RUN_SERIAL TIMEOUT 600)
  else()
    cugeo_geometry_cuda_add_test(NAME region_union_launch_coverage
      COMMAND /bin/sh -c "echo \"SKIP uv or Nsight Systems is unavailable\" && exit 77"
      LABELS gpu geometry union RUN_SERIAL SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_strategies tests/geometry/region_union_strategies.cu
    NAME region_union_strategies LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME region_union_tolerance TARGET cugeo_geometry_cuda_region_union_strategies
    ARGS --tolerance-only LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME region_union_tolerance TARGET cugeo_geometry_cuda_region_union_strategies
    SANITIZERS memcheck initcheck synccheck LEAK_CHECK ARGS --tolerance-only
    LABELS gpu geometry buffer overlay TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME region_union_tolerance TARGET cugeo_geometry_cuda_region_union_strategies
    SANITIZERS racecheck ARGS --tolerance-only --sanitizer LABELS gpu geometry buffer overlay TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME region_union_decimal TARGET cugeo_geometry_cuda_region_union_strategies
    ARGS --decimal-only LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 180)
  cugeo_geometry_cuda_add_test(NAME region_union_decimal TARGET cugeo_geometry_cuda_region_union_strategies
    SANITIZERS memcheck initcheck synccheck LEAK_CHECK ARGS --decimal-only
    LABELS gpu geometry buffer overlay TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME region_union_decimal TARGET cugeo_geometry_cuda_region_union_strategies
    SANITIZERS racecheck ARGS --decimal-only --sanitizer LABELS gpu geometry buffer overlay TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME region_union_midpoint_strategies TARGET cugeo_geometry_cuda_region_union_strategies
    ARGS --midpoint-only LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME region_union_midpoint_strategies TARGET cugeo_geometry_cuda_region_union_strategies
    SANITIZERS memcheck initcheck synccheck ARGS --midpoint-only
    LABELS gpu geometry buffer overlay TIMEOUT 300)
  # Racecheck runs the midpoint cases in three shares and the open-overlap
  # noding apart, within the per-entry budget.
  foreach(_part strategies-0 strategies-1 strategies-2 open-overlap-only)
    string(REPLACE "-" "_" _name "${_part}")
    cugeo_geometry_cuda_add_test(NAME region_union_midpoint_${_name} TARGET cugeo_geometry_cuda_region_union_strategies
      SANITIZERS racecheck ARGS --${_part} LABELS gpu geometry buffer overlay TIMEOUT 300)
  endforeach()
  # A seed ray whose walk eight and two warps split (split_rays): the group's
  # shared frontier and partial sums under racecheck and synccheck.
  cugeo_geometry_cuda_add_test(NAME region_union_split_rays TARGET cugeo_geometry_cuda_region_union_strategies
    SANITIZERS racecheck synccheck EXTERNAL_DEFECTS racecheck-cub-warpspeed-scan ARGS --split-rays-only
    LABELS gpu geometry buffer overlay TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_holes tests/geometry/region_union_holes.cu
    NAME region_union_holes LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_hole_placement_oracle tests/geometry/hole_placement_oracle.cu
    NAME hole_placement_oracle LABELS gpu geometry buffer RUN_SERIAL TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_planar_numerics tests/geometry/planar_numerics.cu
    OPTIONS $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
    NAME planar_numerics LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME planar_numerics SANITIZERS memcheck
    LABELS gpu geometry buffer overlay TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_ring_classify_differential tests/geometry/ring_classify_differential.cu
    NAME ring_classify_differential LABELS gpu geometry overlay RUN_SERIAL TIMEOUT 300)
  # Without the 2^20-point rings under compute-sanitizer; the chunked rings
  # run the warp passes of ring_facts.cu. Tier: every merge.
  cugeo_geometry_cuda_add_test(NAME ring_classify_differential SANITIZERS memcheck synccheck
    ARGS small LABELS gpu geometry overlay TIMEOUT 600)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_copy_differential
    tests/geometry/region_union_copy_differential.cu
    NAME region_union_copy_differential LABELS gpu geometry overlay RUN_SERIAL TIMEOUT 300)
  # Without the 2^20-point runs and edges under compute-sanitizer; the long
  # ones run the warp chunk passes, which read the chunk lists the item
  # passes write. Tier: every merge.
  cugeo_geometry_cuda_add_test(NAME region_union_copy_differential SANITIZERS memcheck synccheck initcheck
    ARGS small LABELS gpu geometry overlay TIMEOUT 600)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_ordering tests/geometry/region_union_ordering.cu
    NAME region_union_ordering LABELS gpu geometry buffer overlay RUN_SERIAL TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_region_union_areas tests/geometry/region_union_areas.cu
    OPTIONS $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>
    NAME region_union_areas LABELS gpu geometry overlay region-area RUN_SERIAL TIMEOUT 300)

  # Every corpus at every piece size, the 200,000-ring corpus and a batch of
  # more than 2^25 segments, each clipped ring checked by the exact host
  # model. Tier: nightly; `sample` (smaller corpora, no long batch) is its
  # every-merge form.
  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_ring_clip_differential tests/geometry/ring_clip_differential.cu
    NAME ring_clip_differential LABELS gpu geometry overlay tier:nightly RUN_SERIAL TIMEOUT 3600)
  cugeo_geometry_cuda_add_test(NAME ring_clip_differential_sample TARGET cugeo_geometry_cuda_ring_clip_differential
    ARGS sample LABELS gpu geometry overlay TIMEOUT 300)
  # The `small` corpora under compute-sanitizer. The clip kernels use warp
  # shuffles (cub::WarpScan's, whose storage is empty) and read no shared
  # memory; initcheck holds every host readback to the ranges the kernels
  # write. Tier: every merge.
  cugeo_geometry_cuda_add_test(NAME ring_clip_differential SANITIZERS memcheck synccheck initcheck
    ARGS small LABELS gpu geometry overlay TIMEOUT 600)

  # Every column at its full size; its zones columns of 200,000- and
  # 20,000-point rings take most of the time. Tier: nightly; `sample`, whose
  # printed kinds and outcomes include every one of the full run's, is its
  # every-merge form.
  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_overlay_curves_differential tests/geometry/overlay_curves_differential.cu
    NAME overlay_curves_differential LABELS gpu geometry overlay tier:nightly RUN_SERIAL TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME overlay_curves_differential_sample TARGET cugeo_geometry_cuda_overlay_curves_differential
    ARGS sample LABELS gpu geometry overlay TIMEOUT 300)
  # The `small` columns, every clipped case also through the engine both
  # ways (clip invariance). Tier: every merge.
  cugeo_geometry_cuda_add_test(NAME overlay_curves_differential_small TARGET cugeo_geometry_cuda_overlay_curves_differential
    ARGS small LABELS gpu geometry overlay TIMEOUT 300)
  # The same columns without the engine (`small-curves`) under initcheck,
  # every host readback reads ranges the kernels write, and racecheck, for
  # the curve selection's warp ballots and the clip box slices; the engine's
  # own tests run it under the sanitizers. Tier: every merge.
  cugeo_geometry_cuda_add_test(NAME overlay_curves_differential SANITIZERS initcheck racecheck
    EXTERNAL_DEFECTS racecheck-cub-warpspeed-scan ARGS small-curves LABELS gpu geometry overlay
    TIMEOUT 600)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_overlay_area_outcomes tests/geometry/overlay_area_outcomes.cu
    NAME overlay_area_outcomes LABELS gpu geometry overlay RUN_SERIAL TIMEOUT 300)

  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_overlay_lower tests/geometry/overlay_lower.cu
    NAME overlay_lower LABELS gpu geometry overlay RUN_SERIAL TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME overlay_lower SANITIZERS memcheck initcheck
    LABELS gpu geometry overlay TIMEOUT 300)

  # Every host readback of the engine's word blocks and outputs reads
  # initialized bytes; the snap rounding's adversarial rows at three of their
  # placements (--sanitizer).
  cugeo_geometry_cuda_add_test(NAME overlay_area_outcomes SANITIZERS initcheck LABELS gpu geometry overlay TIMEOUT 1200)
  cugeo_geometry_cuda_add_test(NAME region_union_snap SANITIZERS initcheck ARGS --sanitizer
    LABELS gpu geometry overlay TIMEOUT 1200)
endif()

if(BUILD_TESTING)
  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_grouped_region_union tests/geometry/grouped_region_union.cu
    NAME grouped_region_union LABELS gpu geometry union RUN_SERIAL TIMEOUT 180)
  target_sources(cugeo_geometry_cuda_grouped_region_union PRIVATE tests/geometry/workspace_tracking.cpp)
  # The sanitizers run the group beside single-member groups with 4096
  # members in place of 65536: the same levels, fewer of them.
  cugeo_geometry_cuda_add_test(NAME grouped_region_union SANITIZERS memcheck initcheck LEAK_CHECK
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures/region-union-oracle.tsv" small
    LABELS gpu geometry union TIMEOUT 600)

  # The scalar cascade against every cascade record of the scalar fixtures;
  # the sanitizers run its small scope (an answer, a cascade error and the
  # 36-polygon ring alone and in a ranged batch, and every unwind).
  cugeo_geometry_cuda_buffer_test(cugeo_geometry_cuda_grouped_region_union_cascade
    tests/geometry/grouped_region_union_cascade.cu
    NAME grouped_region_union_cascade ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures"
    LINK cugeo::geometry_cuda_test_support LABELS gpu geometry union RUN_SERIAL TIMEOUT 600)
  target_sources(cugeo_geometry_cuda_grouped_region_union_cascade PRIVATE tests/geometry/workspace_tracking.cpp)
  cugeo_geometry_cuda_add_test(NAME grouped_region_union_cascade SANITIZERS memcheck initcheck LEAK_CHECK
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/tests/geometry/fixtures" small
    LABELS gpu geometry union TIMEOUT 1800)
endif()
