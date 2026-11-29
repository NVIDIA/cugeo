# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Benchmark target ownership for cugeo-proj-usd.

function(cugeo_proj_usd_add_benchmark_executable target source)
  add_executable(${target} ${source})
  target_compile_features(${target} PRIVATE cxx_std_17)
endfunction()

cugeo_proj_usd_add_benchmark_executable(cugeo_proj_usd_point_pipeline_benchmark
  benchmarks/point_pipeline_benchmark.cpp
)
target_compile_features(cugeo_proj_usd_point_pipeline_benchmark PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_point_pipeline_benchmark PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/adapter-cuda-manifest.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/PointPacking.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/PointPacking.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/point_pipeline_benchmark.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/point_strategy_benchmark.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/u4_geometry_benchmark.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/point-strategy-benchmark-schema.json"
)
file(SHA256
  "${CMAKE_CURRENT_SOURCE_DIR}/adapter-cuda-manifest.json"
  _adapter_cuda_manifest_sha256
)
file(SHA256
  "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/PointPacking.cu"
  _adapter_cuda_source_sha256
)
file(SHA256
  "${CMAKE_CURRENT_SOURCE_DIR}/src/geometry/PointPacking.h"
  _adapter_cuda_header_sha256
)
file(SHA256
  "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/point_pipeline_benchmark.cpp"
  _benchmark_source_sha256
)
string(REPLACE ";" "," _adapter_cuda_architectures "${CMAKE_CUDA_ARCHITECTURES}")
if(CMAKE_CUDA_ARCHITECTURES STREQUAL _cuda_default_cmake_architectures)
  set(_adapter_manifest_matches_architectures 1)
else()
  set(_adapter_manifest_matches_architectures 0)
endif()
target_compile_definitions(cugeo_proj_usd_point_pipeline_benchmark PRIVATE
  CUGEO_PROJ_USD_ADAPTER_ARTIFACT_ID="cugeo-proj-usd-pack-kernels-source-v2"
  CUGEO_PROJ_USD_ADAPTER_CUDA_ARCHITECTURES="${_adapter_cuda_architectures}"
  CUGEO_PROJ_USD_ADAPTER_CUDA_HEADER_SHA256="${_adapter_cuda_header_sha256}"
  CUGEO_PROJ_USD_ADAPTER_CUDA_MANIFEST_SHA256="${_adapter_cuda_manifest_sha256}"
  CUGEO_PROJ_USD_ADAPTER_CUDA_SOURCE_SHA256="${_adapter_cuda_source_sha256}"
  CUGEO_PROJ_USD_BENCHMARK_SOURCE_SHA256="${_benchmark_source_sha256}"
  CUGEO_PROJ_USD_ADAPTER_MANIFEST_MATCHES_ARCHITECTURES=${_adapter_manifest_matches_architectures}
)
target_link_libraries(cugeo_proj_usd_point_pipeline_benchmark PRIVATE
  cugeo::proj_usd CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS}
)
usdex_target_link_usd(cugeo_proj_usd_point_pipeline_benchmark
  arch gf sdf tf usd usdGeom usdUtilsValidators usdValidation vt
)

cugeo_proj_usd_add_benchmark_executable(cugeo_proj_usd_point_strategy_benchmark
  benchmarks/point_strategy_benchmark.cpp
)
target_compile_features(cugeo_proj_usd_point_strategy_benchmark PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_point_strategy_benchmark PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
file(SHA256
  "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/point_strategy_benchmark.cpp"
  _point_strategy_benchmark_source_sha256
)
file(SHA256
  "${CMAKE_CURRENT_SOURCE_DIR}/point-strategy-benchmark-schema.json"
  _point_strategy_benchmark_schema_sha256
)
target_compile_definitions(cugeo_proj_usd_point_strategy_benchmark PRIVATE
  CUGEO_PROJ_USD_ADAPTER_MANIFEST_MATCHES_ARCHITECTURES=${_adapter_manifest_matches_architectures}
  CUGEO_PROJ_USD_ADAPTER_CUDA_ARCHITECTURES="${_adapter_cuda_architectures}"
  CUGEO_PROJ_USD_ADAPTER_CUDA_HEADER_SHA256="${_adapter_cuda_header_sha256}"
  CUGEO_PROJ_USD_ADAPTER_CUDA_MANIFEST_SHA256="${_adapter_cuda_manifest_sha256}"
  CUGEO_PROJ_USD_ADAPTER_CUDA_SOURCE_SHA256="${_adapter_cuda_source_sha256}"
  CUGEO_PROJ_USD_POINT_STRATEGY_BENCHMARK_SCHEMA_SHA256="${_point_strategy_benchmark_schema_sha256}"
  CUGEO_PROJ_USD_POINT_STRATEGY_BENCHMARK_SOURCE_SHA256="${_point_strategy_benchmark_source_sha256}"
)
target_link_libraries(cugeo_proj_usd_point_strategy_benchmark PRIVATE
  cugeo::proj_usd CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS}
)
usdex_target_link_usd(cugeo_proj_usd_point_strategy_benchmark
  arch gf js kind sdf tf usd usdGeom vt
)

cugeo_proj_usd_add_benchmark_executable(cugeo_proj_usd_u4_geometry_benchmark
  benchmarks/u4_geometry_benchmark.cpp
)
target_compile_features(cugeo_proj_usd_u4_geometry_benchmark PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_u4_geometry_benchmark PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
file(SHA256
  "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/u4_geometry_benchmark.cpp"
  _u4_benchmark_source_sha256
)
target_compile_definitions(cugeo_proj_usd_u4_geometry_benchmark PRIVATE
  CUGEO_PROJ_USD_ADAPTER_CUDA_MANIFEST_SHA256="${_adapter_cuda_manifest_sha256}"
  CUGEO_PROJ_USD_U4_BENCHMARK_SOURCE_SHA256="${_u4_benchmark_source_sha256}"
)
target_link_libraries(cugeo_proj_usd_u4_geometry_benchmark PRIVATE
  cugeo::proj_usd CUDA::cudart CUDA::cuda_driver ${CMAKE_DL_LIBS}
)
usdex_target_link_usd(cugeo_proj_usd_u4_geometry_benchmark
  arch gf kind sdf tf usd usdGeom usdUtilsValidators usdValidation vt
)
if(UNIX AND NOT APPLE)
  set_target_properties(
    cugeo_proj_usd_device_export_linear
    cugeo_proj_usd_device_export_drop_policy
    cugeo_proj_usd_device_export_geocentric
    cugeo_proj_usd_assembly
    cugeo_proj_usd_curve_export
    cugeo_proj_usd_mesh_export
    cugeo_proj_usd_point_instancer_export
    cugeo_proj_usd_ellipsoid_patch_export
    cugeo_proj_usd_point_pipeline_benchmark
    cugeo_proj_usd_point_strategy_benchmark
    cugeo_proj_usd_u4_geometry_benchmark
    PROPERTIES
    BUILD_RPATH
      "${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib;${CUGEO_PROJ_CORE_RUNTIME_DIR};/usr/local/cuda/lib64"
  )
endif()
