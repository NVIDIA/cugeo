# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Generated helpers retain the shipped algorithms; anchors guard hooks and hashes identify source.
set(_relate_sources
  "include/cugeo/geometry/cuda/api.h"
  "src/device/geometry_gather.h"
  "src/device/region_pair_cursor.h"
  "src/device/region_pair_device.cuh"
  "src/device/region_pair_relate.cu"
  "src/fragments/kernel_residency.cuh"
  "src/fragments/prepared_view.h"
  "src/geometry/edge_block_size.h"
  "src/geometry/geometry_column.h"
  "src/geometry/point_region_coverage.h"
  "src/geometry/point_region_y_directory.h"
  "src/geometry/profile_bounds.cuh"
  "src/geometry/region_layout.h"
  "src/geometry/region_region.cuh"
  "src/geometry/region_region_warp.cuh"
  "src/geometry/region_relate.cuh"
  "src/geometry/region_relate_lone.cuh"
  "src/geometry/region_relate_plan.cuh"
  "src/geometry/region_relate_rays.cuh"
  "src/geometry/region_relate_walk.cuh"
  "src/geometry/region_relate_warp.cuh"
  "src/geometry/region_row_measure.cuh"
  "src/geometry/region_touches_warp.cuh"
  "src/geometry/region_view.cuh"
  "src/geometry/ring_area.cuh"
  "src/geometry/tree_bounds.cuh"
  "src/geometry/unbounded_orientation.cuh"
  "src/geometry/warp_pair_waves.cuh"
  "src/geometry/zones_view.h"
  "src/io/geometry_export.h"
  "src/io/wkb_decode.h"
  "src/io/wkb_states.h"
  "src/runtime/runtime.h"
  "benchmarks/coverage-study/instrument.cmake"
  "benchmarks/coverage-study/relate_instrument.cmake"
  "benchmarks/coverage-study/probe.cu"
  "benchmarks/coverage-study/host_trace.h"
  "benchmarks/coverage-study/relate_observed.cu"
  "benchmarks/coverage-study/relate_observed.h"
  "benchmarks/coverage-study/relate_replay.cuh"
  "benchmarks/coverage-study/relate_work.cuh"
)
set(_relate_identity "")
foreach(_relative IN LISTS _relate_sources)
  set(_path "${CMAKE_CURRENT_SOURCE_DIR}/${_relative}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
  file(SHA256 "${_path}" _hash)
  string(APPEND _relate_identity "${_relative} ${_hash}\n")
endforeach()
set(_relate_helpers region_relate region_relate_plan region_relate_walk region_relate_rays
  region_relate_lone region_relate_warp region_touches_warp)
foreach(_engine IN LISTS _relate_helpers)
  set(_path "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/${_engine}.cuh")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
  file(READ "${_path}" _source)
  if(_engine STREQUAL "region_relate")
    _coverage_replace(_source "    const bool crosses_ray = (compare_y(p, ay) < 0) != (compare_y(p, by) < 0);"
      "    relate_study::add(relate_study::ray_edges);\n    const bool crosses_ray = (compare_y(p, ay) < 0) != (compare_y(p, by) < 0);")
  elseif(_engine STREQUAL "region_relate_walk")
    _coverage_replace(_source "            const Meet how = active ? meet(f, e, found) : Meet::none;"
      "            if (active) relate_study::add(relate_study::lane_meets);\n            const Meet how = active ? meet(f, e, found) : Meet::none;")
    _coverage_replace(_source "                const Meet warp_how = meet(wf, we, again);"
      "                relate_study::add(relate_study::warp_meets);\n                const Meet warp_how = meet(wf, we, again);")
  elseif(_engine STREQUAL "region_relate_rays")
    _coverage_replace(_source "                        region_region::point_on_segment(x, y, px, py, qx, qy, on_support)) {"
      "                        (relate_study::add(relate_study::near_memberships), region_region::point_on_segment(x, y, px, py, qx, qy, on_support))) {")
    _coverage_replace(_source "                        for (int i = 0; i < count; ++i) consider(probes[i], r, nearest[i], support);"
      "                        for (int i = 0; i < count; ++i) { relate_study::add(relate_study::near_ray_comparisons); consider(probes[i], r, nearest[i], support); }")
    _coverage_replace(_source "    undecided = 0;"
      "    relate_study::add(relate_study::near_locations);\n    undecided = 0;")
  elseif(_engine STREQUAL "region_relate_lone")
    _coverage_replace(_source "    const uint64_t ring = rays::ring_of(regions, row, through);"
      "    relate_study::add(relate_study::lone_locations);\n    const uint64_t ring = rays::ring_of(regions, row, through);")
    _coverage_replace(_source "        for (int i = 0; i < count; ++i) rays::consider(probes[i], found[k], nearest[i], support);"
      "        for (int i = 0; i < count; ++i) { relate_study::add(relate_study::lone_ray_comparisons); rays::consider(probes[i], found[k], nearest[i], support); }")
  elseif(_engine STREQUAL "region_relate_warp")
    _coverage_replace(_source "                    const auto on_f = region_region::orient(f.ax, f.ay, f.bx, f.by, x, y);"
      "                    relate_study::add(relate_study::crossing_orientations, 2);\n                    const auto on_f = region_region::orient(f.ax, f.ay, f.bx, f.by, x, y);")
    _coverage_replace(_source "    const auto& regions = side.regions;\n    auto located = Loc::exterior;"
      "    relate_study::add(relate_study::areal_locations);\n    const auto& regions = side.regions;\n    auto located = Loc::exterior;")
    _coverage_replace(_source "        if (!(undecided >> k & 1u)) continue;"
      "        if (!(undecided >> k & 1u)) continue;\n        relate_study::add(relate_study::piece_fallbacks);")
  endif()
  foreach(_helper IN LISTS _relate_helpers)
    string(REPLACE "${_helper}::" "observed_${_helper}::" _source "${_source}")
    string(REPLACE "= ${_helper};" "= observed_${_helper};" _source "${_source}")
    string(REPLACE "#include \"${_helper}.cuh\"" "#include \"observed_${_helper}.cuh\"" _source "${_source}")
  endforeach()
  string(REPLACE "namespace cugeo_geometry_cuda::geometry::${_engine} {" "namespace cugeo_geometry_cuda::geometry::observed_${_engine} {" _source "${_source}")
  _coverage_write("${CMAKE_CURRENT_BINARY_DIR}/observed_${_engine}.cuh" "${_source}")
endforeach()

set(_path "${CMAKE_CURRENT_SOURCE_DIR}/src/device/region_pair_relate.cu")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_path}")
file(READ "${_path}" _source)
foreach(_helper IN LISTS _relate_helpers)
  string(REPLACE "#include \"../geometry/${_helper}.cuh\"" "#include \"observed_${_helper}.cuh\"" _source "${_source}")
  string(REPLACE "= cugeo_geometry_cuda::geometry::${_helper};" "= cugeo_geometry_cuda::geometry::observed_${_helper};" _source "${_source}")
endforeach()
string(REPLACE "cugeo_geometry_cuda_cpp_region_pair_relate" "cugeo_geometry_cuda_study_region_pair_relate" _source "${_source}")
_coverage_replace(_source "    const uint32_t* fault;" "    const uint32_t* fault;\n    relate_study::Counts* observed;")
_coverage_replace(_source "        const auto candidate = candidates[i];"
  "        const auto candidate = candidates[i];\n        if (lane == 0) sides.observed[i].value[relate_study::shell_tests] = 1;")
_coverage_replace(_source "                state[i] = relate::kSettledFalse;"
  "                state[i] = relate::kSettledFalse;\n                sides.observed[i].value[relate_study::shell_rejected] = 1;")
_coverage_replace(_source "            if (rectangle != relate::Rectangle::other) {"
  "            if (lane == 0) sides.observed[i].value[relate_study::rectangle_tests] = in_band && sides.mode != Mode::touches;\n            if (rectangle != relate::Rectangle::other) {")
_coverage_replace(_source "                    items[i] = 0;"
  "                    sides.observed[i].value[relate_study::rectangle_settled] = 1;\n                    items[i] = 0;")
_coverage_replace(_source "                items[i] = plan.items();"
  "                auto& o = sides.observed[i].value;\n                o[relate_study::plans] = 1; o[relate_study::whole_plans] = plan.whole;\n                o[relate_study::planned_items] = plan.items();\n                o[relate_study::holder_items] = plan.holder_items; o[relate_study::held_items] = plan.held_items;\n                items[i] = plan.items();")
_coverage_replace(_source "        if (settled()) continue;"
  "        if (lane == 0) atomicAdd(sides.observed[c].value + relate_study::claimed, 1ull);\n        if (settled()) {\n            if (lane == 0) atomicAdd(sides.observed[c].value + relate_study::skipped, 1ull);\n            continue;\n        }\n        if (lane == 0) atomicAdd(sides.observed[c].value + relate_study::executed, 1ull);\n        relate_study::current() = {};")
_coverage_replace(_source "        if (lane == 0 && bits) DeviceU32(state[c]).fetch_or(bits, cuda::memory_order_relaxed);"
  "        relate_study::flush(sides.observed + c, lane);\n        if (lane == 0 && bits) DeviceU32(state[c]).fetch_or(bits, cuda::memory_order_relaxed);")
_coverage_replace(_source "        flags[i] = !settled && !refused &&"
  "        sides.observed[i].value[relate_study::finalized] = 1;\n        sides.observed[i].value[relate_study::refused] = refused;\n        flags[i] = !settled && !refused &&")
_coverage_replace(_source "const cugeo_geometry_cuda_cpp_gather_counts* left_extents, const cugeo_geometry_cuda_cpp_gather_counts* right_extents) {"
  "const cugeo_geometry_cuda_cpp_gather_counts* left_extents, const cugeo_geometry_cuda_cpp_gather_counts* right_extents,\n    relate_study::Counts* observed, relate_study::Counts* const* lane_work, relate_study::Launch* launch) {")
_coverage_replace(_source "    const Sides sides{*left,"
  "    *launch = {grid, blocks(count * 32, kThreads), blocks(count, kThreads), limit, run.kernel == kRunItems[0] ? 1ull : 2ull};\n    status = cudaMemcpyToSymbolAsync(relate_study::lanes, lane_work, sizeof(*lane_work), 0, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));\n    if (status != cudaSuccess) return int(status);\n    const Sides sides{*left,")
_coverage_replace(_source "limit, active, left_extents, right_extents, &control->error};"
  "limit, active, left_extents, right_extents, &control->error, observed};")
# Includes of unmodified helpers resolve from their owning source directories.
string(APPEND _source "\nextern \"C\" int cugeo_geometry_cuda_study_relate_lane_count(uint64_t* lanes) {\n    decltype(run_items_residency)::Launch run{};\n    const auto status = run_items_residency.launch(run);\n    *lanes = run.resident_blocks * kItemThreads;\n    return status;\n}\n")
_coverage_write("${CMAKE_CURRENT_BINARY_DIR}/observed_region_pair_relate.cuh" "#include \"relate_work.cuh\"\n${_source}")
_coverage_write("${CMAKE_CURRENT_BINARY_DIR}/relate-source-sha256.txt" "${_relate_identity}")
string(SHA256 _relate_digest "${_relate_identity}")
_coverage_write("${CMAKE_CURRENT_BINARY_DIR}/relate_source_identity.h" "#define RELATE_STUDY_SOURCE_SHA256 \"${_relate_digest}\"\n")
