# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(BUILD_TESTING)
  # One entry per case, run side by side (each owns its own context), and a
  # registration entry that fails when the binary has a case no entry names.
  # padded_tree_launches is a performance check (tier: nightly); the
  # lanes_below_points cases of both binaries run nightly as well.
  cugeo_geometry_cuda_add_test(NAME sdk_proximity_size_classes SOURCES tests/sdk/proximity_size_classes.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
    CASES radii_one_step_zero radii_one_step_grid radii_one_step_quarter radii_one_step_unit radii_one_step_domain
          radii_wide lanes_below_points padded_tree small small_wide padded_tree_launches rounding_guard
          cold_index_budget long_ring uneven_rings narrow_broadcast_edge superblock_window rounding_ties
    REGISTRATION sdk_proximity_size_classes_registration LABELS gpu sdk proximity TIMEOUT 1800)
  set_tests_properties(sdk_proximity_size_classes_padded_tree_launches PROPERTIES
    LABELS "gpu;sdk;proximity;performance;tier:nightly" TIMEOUT 600)
  cugeo_geometry_cuda_add_test(NAME sdk_proximity_size_classes TARGET cugeo_geometry_cuda_sdk_proximity_size_classes_stress
    SOURCES tests/sdk/proximity_size_classes_stress.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart CASES stress stress_translated
    REGISTRATION sdk_proximity_size_classes_stress_registration LABELS gpu sdk proximity TIMEOUT 900)
  cugeo_geometry_cuda_add_test(NAME sdk_proximity_claim_order SOURCES tests/sdk/proximity_claim_order.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda_test_support cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
    CASES radii_one_step radii_wide statuses lanes_below_points boundary boundary_tiny small small_wide
    REGISTRATION sdk_proximity_claim_order_registration LABELS gpu sdk proximity TIMEOUT 1200)
  set_property(TEST sdk_proximity_size_classes_lanes_below_points sdk_proximity_claim_order_lanes_below_points
    APPEND PROPERTY LABELS tier:nightly)
  cugeo_geometry_cuda_add_test(NAME sdk_proximity_coverage_certificates SOURCES tests/sdk/proximity_coverage_certificates.cpp
    LANGUAGE CXX LINK cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart
    CASES identity_one_step_near identity_one_step_far identity_wide translated tiny huge inexact
    REGISTRATION sdk_proximity_coverage_certificates_registration LABELS gpu sdk proximity TIMEOUT 1800)
  # The small claim-order and size-class cases under memcheck, racecheck and
  # synccheck: the Point-group DWithin cursor and reduction
  # (fragments/proximity_group.cuh, warp ballots, shuffles and reductions)
  # and, with the Point order declined, the per-Point cursor, at the
  # smallest and the widest work quantum; for size classes also the ring
  # cases, whose rows one-Point and 32-Point groups refine edge-parallel and
  # by broadcast, and the superblock window, whose metric skips a whole round
  # of edge superblocks, at their representative radius 0.25, and the
  # rounding ties, whose verdicts tie beside binary32 bounds at their one
  # radius (--sanitizer; the plain cases run every radius).
  # Tier: every merge, except the size classes' memcheck and racecheck runs:
  # nightly, with the long ring, broadcast edge and superblock window cases
  # under both every merge (sdk_proximity_size_classes_rings).
  cugeo_geometry_cuda_add_test(NAME sdk_proximity_claim_order SANITIZERS memcheck racecheck synccheck
    ARGS small small_wide LABELS gpu sdk proximity TIMEOUT 1800)
  cugeo_geometry_cuda_add_test(NAME sdk_proximity_size_classes SANITIZERS memcheck racecheck synccheck
    ARGS --sanitizer small small_wide long_ring uneven_rings narrow_broadcast_edge superblock_window rounding_ties
    LABELS gpu sdk proximity TIMEOUT 1800)
  set_property(TEST sdk_proximity_size_classes_memcheck sdk_proximity_size_classes_racecheck
    APPEND PROPERTY LABELS tier:nightly)
  cugeo_geometry_cuda_add_test(NAME sdk_proximity_size_classes_rings TARGET cugeo_geometry_cuda_sdk_proximity_size_classes
    SANITIZERS memcheck racecheck ARGS --sanitizer long_ring narrow_broadcast_edge superblock_window
    LABELS gpu sdk proximity TIMEOUT 1800)
endif()
