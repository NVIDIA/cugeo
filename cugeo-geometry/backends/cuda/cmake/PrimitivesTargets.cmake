# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cugeo_geometry_cuda_objects(cugeo_geometry_cuda_primitives_objects src/primitives/bridge.cu)
if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME primitive_contracts TARGET cugeo_geometry_cuda_primitives
    SOURCES tests/primitives/contracts.cu tests/primitives/abi.c $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
    LANGUAGE C CUDA INCLUDES src/primitives include OPTIONS $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-Xptxas=-v>
    LINK CUDA::cudart CUDA::cuda_driver LABELS gpu primitives RUN_SERIAL TIMEOUT 120)
  cugeo_geometry_cuda_add_test(NAME primitive_c11_host_contract TARGET cugeo_geometry_cuda_primitives ARGS --host
    LABELS host primitives)

  cugeo_geometry_cuda_add_test(NAME primitive_lifetime_contracts TARGET cugeo_geometry_cuda_primitives_lifetime
    SOURCES tests/primitives/lifetime_contracts.cu $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
    LANGUAGE CUDA INCLUDES src/primitives OPTIONS $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;-Xptxas=-v>
    LINK CUDA::cudart CUDA::cuda_driver Threads::Threads ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET} cugeo::geometry_cuda_test_support
    LABELS gpu primitives RUN_SERIAL TIMEOUT 120)
endif()
