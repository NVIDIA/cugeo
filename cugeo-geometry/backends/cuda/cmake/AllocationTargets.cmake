# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The private Buffer proof links the SDK's runtime and bridge objects and
# includes the private provider header. It is separate from installed-client
# evidence and exports no SDK API.
if(BUILD_TESTING)
  cugeo_geometry_cuda_add_test(NAME allocation_host_contracts TARGET cugeo_geometry_cuda_allocation_contracts
    SOURCES tests/allocation/contracts.cu tests/allocation/host_fault.cpp
            $<TARGET_OBJECTS:cugeo_geometry_cuda_query_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_free_memory_objects>
    LANGUAGE CXX CUDA INCLUDES include src src/providers
    LINK CUDA::cuda_driver CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS} ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
         cugeo::geometry_cuda_test_support
    ARGS --host LABELS host allocation)
  add_library(cugeo_geometry_cuda_allocation_faults SHARED tests/allocation/faults.cpp)
  cugeo_geometry_cuda_fault_injector(cugeo_geometry_cuda_allocation_faults)
  target_compile_features(cugeo_geometry_cuda_allocation_faults PRIVATE cxx_std_17)
  target_include_directories(cugeo_geometry_cuda_allocation_faults PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
  target_link_libraries(cugeo_geometry_cuda_allocation_faults PRIVATE ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support)
  cugeo_geometry_cuda_add_test(NAME allocation_contracts
    LAUNCHER ${CMAKE_COMMAND} -E env "LD_PRELOAD=$<TARGET_FILE:cugeo_geometry_cuda_allocation_faults>"
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/allocation-vmm.json" LABELS gpu allocation private-runtime RUN_SERIAL TIMEOUT 120)
  # The kept control-mirror cases that inject no CUDA API fault (--kept-mirrors:
  # the free-memory edge, a caller allocator's refusal, work sizing and the
  # sample after a page-locked pin or free, on an integrated and a discrete
  # device) under memcheck with leak checking, so every block that admission,
  # sizing and a mirror free is freed once. Tier: every merge.
  cugeo_geometry_cuda_add_test(TARGET cugeo_geometry_cuda_allocation_contracts NAME allocation_contracts
    SANITIZERS memcheck LEAK_CHECK ARGS --kept-mirrors LABELS gpu allocation private-runtime RUN_SERIAL TIMEOUT 300)
  # The free-memory reading over injected sources, and the room a context
  # sizes from it (Context::cap); the private provider header, as above.
  cugeo_geometry_cuda_add_test(NAME sdk_device_free_memory_sources SOURCES tests/sdk/device_free_memory_sources.cpp
            $<TARGET_OBJECTS:cugeo_geometry_cuda_query_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_free_memory_objects>
    LANGUAGE CXX CUDA INCLUDES include src/providers
    LINK CUDA::cuda_driver CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS} ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
    LABELS host sdk allocation)
  # The live integrated estimate against N MiB of kept control-mirror blocks
  # (argument: N, default 256).
  cugeo_geometry_cuda_add_test(NAME allocation_integrated_pinned_estimate
    SOURCES tests/allocation/integrated_pinned_estimate.cpp
            $<TARGET_OBJECTS:cugeo_geometry_cuda_query_objects> $<TARGET_OBJECTS:cugeo_geometry_cuda_primitives_objects>
            $<TARGET_OBJECTS:cugeo_geometry_cuda_free_memory_objects>
    LANGUAGE CXX CUDA INCLUDES include src src/providers
    LINK CUDA::cuda_driver CUDA::cudart Threads::Threads ${CMAKE_DL_LIBS} ${CUGEO_GEOMETRY_CUDA_CCCL_TARGET}
    SKIP_RETURN_CODE 77 LABELS gpu allocation tier:on-demand RUN_SERIAL TIMEOUT 120)
  # The same rounds over a modelled integrated device whose pins sit among the
  # host's used bytes, on any GPU.
  cugeo_geometry_cuda_add_test(NAME allocation_integrated_pinned_estimate_model
    TARGET cugeo_geometry_cuda_allocation_integrated_pinned_estimate
    ARGS --model-swap 512 LABELS gpu allocation RUN_SERIAL TIMEOUT 120)
  # The /proc/meminfo parse and the integrated-device estimate; asserts stay on.
  cugeo_geometry_cuda_add_test(NAME sdk_host_meminfo SOURCES tests/sdk/host_meminfo.cpp src/runtime/host_meminfo.cpp
    LANGUAGE CXX INCLUDES src/runtime OPTIONS -UNDEBUG LABELS host sdk allocation)
  cugeo_geometry_cuda_add_test(NAME sdk_device_free_memory SOURCES tests/sdk/device_free_memory.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda CUDA::cuda_driver ${CMAKE_DL_LIBS} cugeo::geometry_cuda_test_support
    LABELS gpu sdk allocation TIMEOUT 60)
  cugeo_geometry_cuda_add_test(NAME sdk_allocation_contracts TARGET cugeo_geometry_cuda_sdk_allocation
    SOURCES tests/sdk/allocation.cpp LANGUAGE CXX
    LINK cugeo::geometry_cuda CUDA::cuda_driver Threads::Threads cugeo::geometry_cuda_test_support
    LABELS gpu sdk allocation RUN_SERIAL TIMEOUT 120)
endif()
