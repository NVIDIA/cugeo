# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The read-size facts of a file's block device, from a fixed sysfs tree.
cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_block_device_facts_test tests/block_device_facts_test.cpp
  src/block_device_facts.cpp INCLUDES src)
