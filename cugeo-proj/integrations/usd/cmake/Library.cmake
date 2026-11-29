# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Internal Library ownership for cugeo-proj-usd.

add_library(cugeo_proj_usd_device_contract INTERFACE)
target_include_directories(cugeo_proj_usd_device_contract INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_device_contract INTERFACE cugeo::proj_cpp)

add_library(cugeo_proj_usd_publication_internal OBJECT
  src/publication/AtomicPublication.cpp
  src/publication/FileComparison.cpp
  src/publication/OwnershipMarker.cpp
  src/publication/PackagePublication.cpp
  src/publication/TemporaryAsset.cpp
)
target_compile_features(cugeo_proj_usd_publication_internal PUBLIC cxx_std_17)
target_include_directories(cugeo_proj_usd_publication_internal PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
set_target_properties(cugeo_proj_usd_publication_internal PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

add_library(cugeo_proj_usd_authoring_internal OBJECT
  src/authoring/CurveAuthoring.cpp
    src/authoring/MeshAuthoring.cpp
    src/authoring/MetadataAuthoring.cpp
    src/authoring/PointAuthoring.cpp
    src/authoring/InstancerAuthoring.cpp
  src/authoring/UsdAuthoringLock.cpp
  src/geometry/MeshSeamValidation.cpp
  src/OverlayPresentation.cpp
)
target_compile_features(cugeo_proj_usd_authoring_internal PUBLIC cxx_std_17)
target_include_directories(cugeo_proj_usd_authoring_internal PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_authoring_internal PUBLIC usdex::core)
target_link_libraries(cugeo_proj_usd_authoring_internal PUBLIC cugeo::proj_cpp)
usdex_target_link_usd(cugeo_proj_usd_authoring_internal
  arch gf kind sdf tf usd usdGeom usdShade usdUtils vt
)
set_target_properties(cugeo_proj_usd_authoring_internal PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

add_library(cugeo_proj_usd_geometry_internal OBJECT
  src/geometry/CurvePacking.cpp
  src/geometry/InstancerPacking.cpp
  src/geometry/MeshPacking.cpp
)
target_compile_features(cugeo_proj_usd_geometry_internal PUBLIC cxx_std_17)
target_include_directories(cugeo_proj_usd_geometry_internal PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_geometry_internal PUBLIC
  cugeo::proj_cpp cugeo_proj_usd_authoring_internal usdex::core
)
usdex_target_link_usd(cugeo_proj_usd_geometry_internal
  arch gf kind sdf tf usd usdGeom usdShade usdUtils vt
)
set_target_properties(cugeo_proj_usd_geometry_internal PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

add_library(cugeo_proj_usd_frame_internal OBJECT src/GeocentricLocalFrame.cpp)
target_compile_features(cugeo_proj_usd_frame_internal PUBLIC cxx_std_17)
target_include_directories(cugeo_proj_usd_frame_internal PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
set_target_properties(cugeo_proj_usd_frame_internal PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_link_libraries(cugeo_proj_usd_frame_internal PUBLIC cugeo::proj_cpp)

add_library(cugeo_proj_usd_tessellation_internal OBJECT
  src/geometry/EllipsoidPatchTessellation.cpp
)
target_compile_features(cugeo_proj_usd_tessellation_internal PUBLIC cxx_std_17)
target_include_directories(cugeo_proj_usd_tessellation_internal PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_tessellation_internal PUBLIC
  cugeo::proj_cpp usdex::core)
usdex_target_link_usd(cugeo_proj_usd_tessellation_internal
  arch gf kind sdf tf usd usdGeom usdShade usdUtils vt
)
set_target_properties(cugeo_proj_usd_tessellation_internal PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

add_library(cugeo_proj_usd_validation_internal OBJECT src/UsdValidation.cpp)
target_compile_features(cugeo_proj_usd_validation_internal PUBLIC cxx_std_17)
target_include_directories(cugeo_proj_usd_validation_internal PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_validation_internal PUBLIC usdex_usd_headers)
usdex_target_link_usd(cugeo_proj_usd_validation_internal
  arch gf sdf tf usd usdGeom usdUtilsValidators usdValidation vt
)
set_target_properties(cugeo_proj_usd_validation_internal PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

if(CUGEO_PROJ_USD_ENABLE_CUDA)
  add_library(cugeo_proj_usd_device_internal OBJECT
    src/device/PinnedArraySource.cpp
    src/device/StagingPool.cpp
  )
  target_compile_features(cugeo_proj_usd_device_internal PUBLIC cxx_std_20)
  target_include_directories(cugeo_proj_usd_device_internal PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
  )
  target_link_libraries(cugeo_proj_usd_device_internal PUBLIC
    cugeo::proj_cpp
    CUDA::cudart
    usdex_usd_headers
  )
  set_target_properties(cugeo_proj_usd_device_internal PROPERTIES
    POSITION_INDEPENDENT_CODE ON
  )

  add_library(cugeo_proj_usd STATIC
    src/CurveTileExporter.cpp
    src/EllipsoidPatchExporter.cpp
    src/GeocentricTileStaging.cpp
    src/MeshTileExporter.cpp
    src/OperationInspection.cpp
    src/geometry/PointPacking.cu
    src/PointAssetAssembler.cpp
    src/PointInstancerTileExporter.cpp
    src/PointPackagePublication.cpp
    src/PointTileExporter.cpp
    src/PointTilePipeline.cpp
    src/publication/AuthoringPublication.cpp
    src/TileInputValidation.cpp
    src/TileMetadataValidation.cpp
    $<TARGET_OBJECTS:cugeo_proj_usd_authoring_internal>
    $<TARGET_OBJECTS:cugeo_proj_usd_device_internal>
    $<TARGET_OBJECTS:cugeo_proj_usd_frame_internal>
    $<TARGET_OBJECTS:cugeo_proj_usd_geometry_internal>
    $<TARGET_OBJECTS:cugeo_proj_usd_publication_internal>
    $<TARGET_OBJECTS:cugeo_proj_usd_tessellation_internal>
    $<TARGET_OBJECTS:cugeo_proj_usd_validation_internal>
  )
  add_library(cugeo::proj_usd ALIAS cugeo_proj_usd)
  target_compile_features(cugeo_proj_usd PUBLIC cxx_std_20 cuda_std_20)
  target_include_directories(cugeo_proj_usd
    PUBLIC
      "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
      "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/src"
      "${CMAKE_CURRENT_BINARY_DIR}/generated"
  )
  target_link_libraries(cugeo_proj_usd
    PUBLIC cugeo::proj_cpp usdex::core Threads::Threads
    PRIVATE
      CUDA::cudart
      CUDA::cuda_driver
      "$<BUILD_INTERFACE:${CUGEO_PROJ_USD_OPENUSD_LIBRARY}>"
      "$<BUILD_INTERFACE:${CUGEO_PROJ_USD_TBB_LIBRARY}>"
      "$<INSTALL_INTERFACE:cugeo::proj_openusd_runtime>"
  )
  set_target_properties(cugeo_proj_usd PROPERTIES
    EXPORT_NAME proj_usd
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
  )
endif()
