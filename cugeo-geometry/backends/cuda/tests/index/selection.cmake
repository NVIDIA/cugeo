# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Every row of both rule tables of the selection entry point
# (src/index/selection.h).
cugeo_geometry_cuda_add_test(NAME index_selection
  SOURCES tests/index/selection.cpp $<TARGET_OBJECTS:cugeo_geometry_cuda_candidate_index_objects>
  LANGUAGE CXX LABELS host index policy)
