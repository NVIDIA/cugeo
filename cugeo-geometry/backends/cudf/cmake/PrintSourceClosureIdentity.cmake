# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)
# Emits one stderr record: CUGEO_SOURCE_IDENTITY <count> <lowercase SHA-256>.
# A source refusal exits nonzero without a valid record.
include("${CMAKE_CURRENT_LIST_DIR}/SourceClosureIdentity.cmake")
message("CUGEO_SOURCE_IDENTITY ${CUGEO_GEOMETRY_CUDF_SOURCE_FILE_COUNT} ${CUGEO_GEOMETRY_CUDF_SOURCE_TREE_SHA256}")
