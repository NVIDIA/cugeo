# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Benchmark-only candidate index variants (benchmarks/index-traversal/
# index_variants.cu), timed against the BVH through the public region-pair
# cursor with the test-only seams the SDK sources hold, so the executable
# compiles them (cugeo_geometry_cuda_private_runtime); no reference engine grades
# it. Included after every file that adds SDK sources. Tier: the smoke every
# merge, no timing asserted; each measurement on demand in one exclusive
# window.
if(BUILD_TESTING)
  cugeo_geometry_cuda_private_runtime(cugeo_geometry_cuda_index_variants benchmarks/index-traversal/index_variants.cu)
  target_include_directories(cugeo_geometry_cuda_index_variants PRIVATE src)
  cugeo_geometry_cuda_add_test(NAME index_variants_smoke TARGET cugeo_geometry_cuda_index_variants
    ARGS --smoke LABELS gpu index RUN_SERIAL TIMEOUT 600)
  foreach(_mode build-phases quadtree bvh-visits)
    string(REPLACE "-" "_" _name "${_mode}")
    cugeo_geometry_cuda_add_test(NAME index_variants_${_name} TARGET cugeo_geometry_cuda_index_variants
      ARGS --${_mode} LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 1800)
  endforeach()
endif()
# Packed STR's batch walk at fanout 4, 8 and 16
# (benchmarks/index-traversal/walk_variants.cu) against the BVH through
# libcugeo_geometry_cuda. Every fanout links the shipped candidate index objects,
# and fanout 8 the shipped packed STR objects. Fanout 4 and 16 compile the
# packed STR sources again with CUGEO_GEOMETRY_CUDA_PACKED_STR_BENCHMARK_FANOUT, the only
# targets that define it: those units include packed_str.h, whose
# packed_str_fanout the define sets. The BVH's pair bag grades every walk.
# Tier: each smoke every merge; the measurement on demand.
if(BUILD_TESTING)
  foreach(_fanout 4 8 16)
    set(_target cugeo_geometry_cuda_index_walk_fanout${_fanout})
    set(_definitions)
    set(_packed_str $<TARGET_OBJECTS:cugeo_geometry_cuda_packed_str_objects>)
    if(NOT _fanout EQUAL 8)
      set(_definitions CUGEO_GEOMETRY_CUDA_PACKED_STR_BENCHMARK_FANOUT=${_fanout})
      set(_packed_str ${CUGEO_GEOMETRY_CUDA_PACKED_STR_SOURCES})
    endif()
    cugeo_geometry_cuda_add_test(TARGET ${_target}
      SOURCES benchmarks/index-traversal/walk_variants.cu ${_packed_str}
              $<TARGET_OBJECTS:cugeo_geometry_cuda_candidate_index_objects>
              $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
      LANGUAGE CXX CUDA INCLUDES include src DEFINITIONS ${_definitions} SDK_OPTIONS
      LINK cugeo::geometry_cuda CUDA::cudart CUDA::cuda_driver NO_TEST)
    cugeo_geometry_cuda_add_test(NAME index_walk_fanout${_fanout}_smoke TARGET ${_target} ARGS --smoke
      LABELS gpu index RUN_SERIAL TIMEOUT 300)
  endforeach()
  # index_walk_fanout<F>_rep<R>: repetition R of fanout F's measurement.
  # Each depends on the entry before it in repetition-major order, where
  # repetition R starts at the fanout R rotates to (R0: 4, 8, 16; R1: 8, 16,
  # 4; R2: 16, 4, 8; ...), so one ctest run of all 15 spreads drift between
  # runs over every variant.
  set(_fanouts 4 8 16)
  set(_previous)
  foreach(_rep RANGE 4)
    foreach(_step RANGE 2)
      math(EXPR _at "(${_rep} + ${_step}) % 3")
      list(GET _fanouts ${_at} _fanout)
      set(_name index_walk_fanout${_fanout}_rep${_rep})
      cugeo_geometry_cuda_add_test(NAME ${_name} TARGET cugeo_geometry_cuda_index_walk_fanout${_fanout}
        ARGS --rep ${_rep} LABELS gpu index benchmark tier:on-demand RUN_SERIAL TIMEOUT 900)
      if(_previous)
        set_tests_properties(${_name} PROPERTIES DEPENDS ${_previous})
      endif()
      set(_previous ${_name})
    endforeach()
  endforeach()
endif()
