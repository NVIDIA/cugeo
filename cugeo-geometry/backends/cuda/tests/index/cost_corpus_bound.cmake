# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The corpus's bounds on the host: the smoke grid's F4 shape above 1,000,000
# bytes is refused by name, no smoke shape at the bound, and every crossing
# shape within the bound.
cugeo_geometry_cuda_add_test(NAME index_candidate_cost_rows_bound TARGET cugeo_geometry_cuda_cost_corpus_bound
  SOURCES benchmarks/index-traversal/cost_corpus_bound.cpp LANGUAGE CXX SOURCE_DIR
  INCLUDES ${CUDAToolkit_INCLUDE_DIRS} LINK cugeo::geometry_cuda LABELS host index TIMEOUT 60)
