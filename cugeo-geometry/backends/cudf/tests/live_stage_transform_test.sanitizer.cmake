# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# memcheck with leak checking, racecheck and initcheck of ST_Transform: the
# demanded-vertex, row-status and transformed-copy kernels, the cugeo-proj
# execution over every oracle case, and the transformed coordinates, statuses
# and validity words later passes read. Tier: memcheck and initcheck every
# merge; racecheck nightly, since these kernels use no shared memory or warp
# operations of their own. In an image without cugeo-proj the
# test itself exits 77, so each entry skips with it; with cugeo-proj, only a
# missing or too old sanitizer skips.
foreach(_cugeo_geometry_cudf_transform_tool memcheck racecheck initcheck)
  set(_cugeo_geometry_cudf_transform_flags)
  set(_cugeo_geometry_cudf_transform_command ${CUGEO_GEOMETRY_CUDA_SANITIZER_COMMAND})
  set(_cugeo_geometry_cudf_transform_skip ${CUGEO_GEOMETRY_CUDF_SANITIZER_SKIP})
  set(_cugeo_geometry_cudf_transform_tier)
  if(_cugeo_geometry_cudf_transform_tool STREQUAL "memcheck")
    set(_cugeo_geometry_cudf_transform_flags --leak-check full)
  elseif(_cugeo_geometry_cudf_transform_tool STREQUAL "racecheck")
    set(_cugeo_geometry_cudf_transform_tier tier:nightly)
  elseif(_cugeo_geometry_cudf_transform_tool STREQUAL "initcheck")
    set(_cugeo_geometry_cudf_transform_command ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND})
    set(_cugeo_geometry_cudf_transform_skip ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
  endif()
  if(NOT CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ)
    set(_cugeo_geometry_cudf_transform_skip SKIP_RETURN_CODE 77)
  endif()
  cugeo_geometry_cudf_add_test_command(
    cugeo_geometry_cudf_live_stage_transform_test_${_cugeo_geometry_cudf_transform_tool}
    COMMAND ${_cugeo_geometry_cudf_transform_command} --tool ${_cugeo_geometry_cudf_transform_tool}
            ${_cugeo_geometry_cudf_transform_flags} --error-exitcode 9
            $<TARGET_FILE:cugeo_geometry_cudf_live_stage_transform_test>
    LABELS gpu sanitizer ${_cugeo_geometry_cudf_transform_tier} TIMEOUT 900
    ${_cugeo_geometry_cudf_transform_skip})
endforeach()

# initcheck of the status_rows section alone, which needs no cugeo-proj: the
# row-status kernels with their device inputs and readbacks run in every
# image. Tier: on demand; the initcheck entry above runs the section every
# merge, and without cugeo-proj fails on a report but skips on a clean run.
# Exits 77 only when the tree's configure found no compute-sanitizer 2026.3 or
# newer.
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_live_stage_transform_test_status_rows_initcheck
  COMMAND ${CUGEO_GEOMETRY_CUDF_INITCHECK_COMMAND} --tool initcheck --error-exitcode 9
          $<TARGET_FILE:cugeo_geometry_cudf_live_stage_transform_test> status_rows
  LABELS gpu sanitizer tier:on-demand TIMEOUT 900 ${CUGEO_GEOMETRY_CUDF_INITCHECK_SKIP})
