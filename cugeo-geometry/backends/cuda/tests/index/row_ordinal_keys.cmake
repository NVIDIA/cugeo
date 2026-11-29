# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Row-ordinal group keys through both index preparations (tests/sdk/
# row_ordinal_keys.cpp): grouped counts graded against a brute-force count,
# the key version, and each invalid request refused. Tier: every merge, with
# one memcheck run of the small cases (key generation on the context stream)
# and one initcheck run of the generated keys every later pass reads.
cugeo_geometry_cuda_add_test(NAME index_row_ordinal_keys SOURCES tests/sdk/row_ordinal_keys.cpp LANGUAGE CXX
  LINK cugeo::geometry_cuda CUDA::cuda_driver cugeo::geometry_cuda_test_support
  CASES whole_geometry whole_geometry_large selected_rows empty_geometry other_geometry_version
        refuses_values refuses_validity refuses_row_count refuses_version refuses_form
  REGISTRATION index_row_ordinal_keys_registration LABELS gpu index TIMEOUT 300)
cugeo_geometry_cuda_add_test(NAME index_row_ordinal_keys SANITIZERS memcheck LEAK_CHECK
  ARGS whole_geometry selected_rows empty_geometry refuses_values refuses_row_count
  LABELS gpu index TIMEOUT 600)
cugeo_geometry_cuda_add_test(NAME index_row_ordinal_keys SANITIZERS initcheck
  ARGS whole_geometry selected_rows LABELS gpu index TIMEOUT 600)
