# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

function(_coverage_replace name needle replacement)
  string(FIND "${${name}}" "${needle}" _found)
  if(_found LESS 0)
    message(FATAL_ERROR "Coverage study instrumentation point missing: ${needle}")
  endif()
  string(REPLACE "${needle}" "${replacement}" _source "${${name}}")
  set(${name} "${_source}" PARENT_SCOPE)
endfunction()

function(_coverage_write path content)
  if(EXISTS "${path}")
    file(READ "${path}" _existing)
    if("${_existing}" STREQUAL "${content}")
      return()
    endif()
  endif()
  file(WRITE "${path}" "${content}")
endfunction()

foreach(_engine IN ITEMS region_region region_region_warp)
  set(_path "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/${_engine}.cuh")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
  file(READ "${_path}" _source)
  if(_engine STREQUAL "region_region")
    _coverage_replace(_source "namespace cugeo_geometry_cuda::geometry::region_region {"
      "namespace cugeo_geometry_cuda::geometry::coverage_scalar {")
    _coverage_replace(_source "    if (fmax(ax, bx) < fmin(cx, dx) || fmax(cx, dx) < fmin(ax, bx) ||"
      "    ++coverage_study::current().segment_tests;\n    if (fmax(ax, bx) < fmin(cx, dx) || fmax(cx, dx) < fmin(ax, bx) ||")
    _coverage_replace(_source "        for (uint64_t current = begin; current < end; ax = bx, ay = by, ++current) {"
      "        for (uint64_t current = begin; current < end; ax = bx, ay = by, ++current) {\n            ++coverage_study::current().ray_edges;")
    _coverage_write("${CMAKE_CURRENT_BINARY_DIR}/coverage_scalar.cuh" "${_source}")
  else()
    _coverage_replace(_source "namespace cugeo_geometry_cuda::geometry::region_region_warp {"
      "namespace cugeo_geometry_cuda::geometry::coverage_work {")
    _coverage_replace(_source "    const double ax = xy(regions, a, 0), ay = xy(regions, a, 1);"
      "    ++coverage_study::current().ray_edges;\n    const double ax = xy(regions, a, 0), ay = xy(regions, a, 1);")
    string(REPLACE "region_region::" "coverage_scalar::" _source "${_source}")
    _coverage_write("${CMAKE_CURRENT_BINARY_DIR}/coverage_work.cuh" "#include \"coverage_scalar.cuh\"\n${_source}")
  endif()
endforeach()

set(_path "${CMAKE_CURRENT_SOURCE_DIR}/src/fragments/point_region_group.cuh")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
file(READ "${_path}" _source)
_coverage_replace(_source "namespace cugeo_geometry_cuda::fragments {"
  "namespace cugeo_geometry_cuda::diagonal_point_work {\nusing namespace cugeo_geometry_cuda::fragments;")
string(REPLACE "#include \"" "#include \"${CMAKE_CURRENT_SOURCE_DIR}/src/fragments/" _source "${_source}")
_coverage_replace(_source "            totals.candidates += candidate;"
  "            sink.begin(zone, lane, candidate, admitted);\n            totals.candidates += candidate;")
_coverage_replace(_source "                const auto retired = sink.match(warp, s.zone, hit, lane);"
  "                const auto retired = sink.match(s.zone, hit, lane, location, (s.admitted & bit) != 0);")
_coverage_replace(_source "                    totals.edge_skips += regions.ring_coordinates[last] -\n                                         regions.ring_coordinates[first] -\n                                         (last - first);"
  "                    const auto skipped = regions.ring_coordinates[last] - regions.ring_coordinates[first] - (last - first);\n                    totals.edge_skips += skipped;\n                    sink.edges(zone, lane, 0, skipped);")
_coverage_replace(_source "                    ++totals.covered;"
  "                    ++totals.covered;\n                    sink.covered(zone, lane);")
_coverage_replace(_source "                    totals.edge_skips += regions.ring_coordinates[to] -\n                                         regions.ring_coordinates[from] -\n                                         (to - from);"
  "                    const auto skipped = regions.ring_coordinates[to] - regions.ring_coordinates[from] - (to - from);\n                    totals.edge_skips += skipped;\n                    sink.edges(s.zone, lane, 0, skipped);")
_coverage_replace(_source "            if (walking) totals.edge_skips += target - position;"
  "            if (walking) { totals.edge_skips += target - position; sink.edges(s.zone, lane, 0, target - position); }")
_coverage_replace(_source "        if (walking && !visiting) totals.edge_skips += count;"
  "        if (walking && !visiting) { totals.edge_skips += count; sink.edges(s.zone, lane, 0, count); }")
_coverage_replace(_source "        totals.edge_visits += evaluated;"
  "        totals.edge_visits += evaluated;\n        if (evaluated) sink.edges(s.zone, lane, evaluated, 0);")
_coverage_write("${CMAKE_CURRENT_BINARY_DIR}/diagonal_point_work.cuh" "${_source}")
