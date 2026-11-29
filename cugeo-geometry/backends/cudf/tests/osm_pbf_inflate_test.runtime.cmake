# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_osm_pbf_inflate_test
  tests/osm_pbf_inflate_test.cu INCLUDES src LINK CUDA::cudart
  CUDA_ARCHITECTURES LABELS gpu io TIMEOUT 60 SKIP_RETURN_CODE 77)
