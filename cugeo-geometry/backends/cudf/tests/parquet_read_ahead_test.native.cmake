# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Parquet read-ahead on the host: the KvikIO read modes it advises under, no
# descriptor held after a request, and a FIFO in place of a dataset file.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_parquet_read_ahead_test tests/parquet_read_ahead_test.cpp
  src/parquet_read_ahead.cpp src/block_device_facts.cpp INCLUDES src
  LINK cudf::cudf kvikio::kvikio NATIVE TIMEOUT 120)
