# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Differential proof of the block-cooperative cursors and the many-query
# batch cursor against the retained single-thread traversal oracle
# (tests/index/reference_traversal.cuh).
cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_index_traversal_differential
  SOURCES tests/index/traversal_differential.cu
          $<TARGET_OBJECTS:cugeo_geometry_cuda_packed_str_objects>
          $<TARGET_OBJECTS:cugeo_geometry_cuda_quadtree_objects>
          $<TARGET_OBJECTS:cugeo_geometry_cuda_candidate_index_objects>
          $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
  LANGUAGE CUDA INCLUDES include src SDK_OPTIONS LINK CUDA::cudart CUDA::cuda_driver NO_TEST)
# One entry per fixture family, side by side; the resume-corruption and
# directory-guard checks of a plain run are index_traversal_corruption's.
# Tier: the full fixtures are nightly; the --small fixtures (each still
# wider than one CTA window, directories at the automatic level; the
# --sanitize runs below check the deepest) are their every-merge form. The quadtree
# entries exit 77 on a device that cannot launch a cooperative grid of two
# or more CTAs, after every other check, as its grid rounds are unchecked.
foreach(_fixtures packed_str quadtree adversarial)
  set(_skip)
  if(_fixtures STREQUAL "quadtree")
    set(_skip SKIP_RETURN_CODE 77)
  endif()
  cugeo_geometry_cuda_add_test(NAME index_traversal_differential_${_fixtures}
    TARGET cugeo_geometry_cuda_index_traversal_differential ARGS --fixtures ${_fixtures} LABELS gpu index tier:nightly TIMEOUT 3600
    ${_skip})
  cugeo_geometry_cuda_add_test(NAME index_traversal_differential_${_fixtures}_small
    TARGET cugeo_geometry_cuda_index_traversal_differential ARGS --small --fixtures ${_fixtures} LABELS gpu index TIMEOUT 600
    ${_skip})
endforeach()
# The packed STR single-query cursor's one-CTA grid (a device without
# cooperative launch) and a grid alternating between the full grid and one
# CTA page by page. Tier: every merge.
foreach(_grid one alternate)
  cugeo_geometry_cuda_add_test(NAME index_traversal_differential_packed_str_small_grid_${_grid}
    TARGET cugeo_geometry_cuda_index_traversal_differential ARGS --small --fixtures packed_str --cursor-grid ${_grid}
    LABELS gpu index TIMEOUT 600)
endforeach()
# The same two grids for the quadtree single-query cursor; the alternating
# grid exits 77 as the quadtree entries above do. Tier: every merge.
foreach(_grid one alternate)
  set(_skip)
  if(_grid STREQUAL "alternate")
    set(_skip SKIP_RETURN_CODE 77)
  endif()
  cugeo_geometry_cuda_add_test(NAME index_traversal_differential_quadtree_small_grid_${_grid}
    TARGET cugeo_geometry_cuda_index_traversal_differential ARGS --small --fixtures quadtree --cursor-grid ${_grid}
    LABELS gpu index TIMEOUT 600 ${_skip})
endforeach()
# Fail-closed contracts: resume records corrupted between pages on every
# walk form, planned counts changed after their plan, and directory builds
# over mismatched inputs. A walk that reads
# an uninitialized resume record fails the first corrupted case of a run.
# Tier: 100 repeats nightly, 3 every merge.
cugeo_geometry_cuda_add_test(NAME index_traversal_corruption TARGET cugeo_geometry_cuda_index_traversal_differential
  ARGS --corrupt 100 LABELS gpu index tier:nightly TIMEOUT 1800)
cugeo_geometry_cuda_add_test(NAME index_traversal_corruption_small TARGET cugeo_geometry_cuda_index_traversal_differential
  ARGS --corrupt 3 LABELS gpu index TIMEOUT 300)
# The minimal --sanitize fixtures: every batch walk form, result mode,
# resume and cache path, and the packed STR single-query grid rounds. The
# block-cooperative walks share memory and use warp and grid collectives;
# initcheck covers the resume records the next page copies and reads.
# Tier: initcheck every merge; racecheck, memcheck and synccheck of the
# whole set, over the 60 s merge budget, nightly. Every merge, memcheck
# runs the set in four entries of its parts (--sanitize-parts: 0-2 STR, 3-10
# the depth-31 chains' query shares, 11-12 the quadtree grid, 13 the
# fail-closed checks), and synccheck runs every part but chain shares 0, 3,
# 5 and 7. Share 0's full-domain query makes it the costliest; shares 3, 5
# and 7 each walk over 7000 pages of 3 rows, past the budget under
# synccheck, and run nightly. Shares 1, 2, 4 and 6 walk the same chains
# with strip queries of the same form every merge.
cugeo_geometry_cuda_add_test(NAME index_traversal_differential SANITIZERS memcheck racecheck synccheck initcheck
  ARGS --sanitize LABELS gpu index TIMEOUT 3600)
set_property(TEST index_traversal_differential_racecheck index_traversal_differential_memcheck
  index_traversal_differential_synccheck APPEND PROPERTY LABELS tier:nightly)
set(_sanitize_groups
  memcheck chains_first 3 memcheck chains_1_4 4,5,6,7 memcheck chains_5_7 8,9,10 memcheck rest 0,1,2,11,12,13
  synccheck fixtures 0,1,2,11,12 synccheck contracts 13 synccheck chains_1 4
  synccheck chains_2_4_6 5,7,9 synccheck chains_3 6 synccheck chains_5 8 synccheck chains_7 10)
while(_sanitize_groups)
  list(POP_FRONT _sanitize_groups _tool _group _parts)
  cugeo_geometry_cuda_add_test(NAME index_traversal_differential_${_group}
    TARGET cugeo_geometry_cuda_index_traversal_differential SANITIZERS ${_tool}
    ARGS --sanitize-parts ${_parts} LABELS gpu index TIMEOUT 1800)
endwhile()
set_property(TEST index_traversal_differential_chains_3_synccheck index_traversal_differential_chains_5_synccheck
  index_traversal_differential_chains_7_synccheck APPEND PROPERTY LABELS tier:nightly)
