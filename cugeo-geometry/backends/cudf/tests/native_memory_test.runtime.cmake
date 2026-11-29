# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cudf_add_test(cugeo_geometry_cudf_native_memory_test tests/native_memory_test.cpp
  src/memory_coordinator.cpp src/memory_coordinator_state.cpp src/memory_coordinator_inputs.cpp
  src/memory_coordinator_results.cpp src/memory_reservations.cpp
  src/memory_result_reservations.cpp INCLUDES include LINK rmm::rmm CUDA::cudart)
