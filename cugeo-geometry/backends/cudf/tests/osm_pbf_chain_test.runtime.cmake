# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_osm_pbf_chain_test
  tests/osm_pbf_chain_test.cu INCLUDES src LINK cudf::cudf rmm::rmm CUDA::cudart
  CUDA_ARCHITECTURES LABELS gpu TIMEOUT 60)
