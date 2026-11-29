# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Internal TargetHelpers ownership for cugeo-proj-usd.

function(cugeo_proj_usd_add_test_executable target source)
  add_executable(${target} ${source})
  target_compile_features(${target} PRIVATE cxx_std_17)
endfunction()

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_smoke tests/smoke.cpp)
target_compile_features(cugeo_proj_usd_smoke PRIVATE cxx_std_17)
target_compile_definitions(cugeo_proj_usd_smoke PRIVATE
  CUGEO_PROJ_USDEX_EXPECTED_VERSION="${CUGEO_PROJ_USDEX_VERSION}"
  CUGEO_PROJ_OPENUSD_EXPECTED_VERSION="${CUGEO_PROJ_OPENUSD_VERSION}"
)
target_link_libraries(cugeo_proj_usd_smoke PRIVATE
  cugeo::proj_cpp
  usdex::core
)
usdex_target_link_usd(cugeo_proj_usd_smoke arch gf kind sdf tf usd usdGeom vt)

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_buffer_validation tests/buffer_validation.cpp)
target_compile_features(cugeo_proj_usd_buffer_validation PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_buffer_validation PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_buffer_validation PRIVATE
  cugeo_proj_usd_device_contract
)

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_geocentric_local_frame
  tests/geocentric_local_frame.cpp
)
target_compile_features(cugeo_proj_usd_geocentric_local_frame PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_geocentric_local_frame PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(cugeo_proj_usd_geocentric_local_frame PRIVATE
  cugeo_proj_usd_frame_internal
)

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_durable_publication
  tests/durable_publication.cpp
)
target_link_libraries(cugeo_proj_usd_durable_publication PRIVATE
  cugeo_proj_usd_publication_internal
)
target_compile_features(cugeo_proj_usd_durable_publication PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_durable_publication PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_usd_validation
  tests/usd_validation.cpp
)
target_compile_features(cugeo_proj_usd_usd_validation PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_usd_validation PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_usd_validation PRIVATE
  cugeo_proj_usd_validation_internal
)
usdex_target_link_usd(cugeo_proj_usd_usd_validation
  arch gf sdf tf usd usdGeom usdUtilsValidators usdValidation vt
)

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_mesh_authoring
  tests/mesh_authoring.cpp
)
target_compile_features(cugeo_proj_usd_mesh_authoring PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_mesh_authoring PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_mesh_authoring PRIVATE
  cugeo_proj_usd_authoring_internal
  cugeo_proj_usd_geometry_internal
)
usdex_target_link_usd(cugeo_proj_usd_mesh_authoring
  arch gf kind sdf tf usd usdGeom usdShade usdUtils vt
)

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_curve_authoring
  tests/curve_authoring.cpp
)
target_compile_features(cugeo_proj_usd_curve_authoring PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_curve_authoring PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_curve_authoring PRIVATE
  cugeo_proj_usd_authoring_internal
  cugeo_proj_usd_geometry_internal
)
usdex_target_link_usd(cugeo_proj_usd_curve_authoring
  arch gf kind sdf tf usd usdGeom usdUtils vt
)

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_point_instancer_authoring
  tests/point_instancer_authoring.cpp
)
target_compile_features(cugeo_proj_usd_point_instancer_authoring PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_point_instancer_authoring PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_point_instancer_authoring PRIVATE
  cugeo_proj_usd_authoring_internal
  cugeo_proj_usd_geometry_internal
)
usdex_target_link_usd(cugeo_proj_usd_point_instancer_authoring
  arch gf kind sdf tf usd usdGeom usdUtils vt
)

cugeo_proj_usd_add_test_executable(cugeo_proj_usd_ellipsoid_patch_tessellation
  tests/ellipsoid_patch_tessellation.cpp
)
target_compile_features(cugeo_proj_usd_ellipsoid_patch_tessellation PRIVATE cxx_std_17)
target_include_directories(cugeo_proj_usd_ellipsoid_patch_tessellation PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(cugeo_proj_usd_ellipsoid_patch_tessellation PRIVATE
  cugeo_proj_usd_geometry_internal
  cugeo_proj_usd_authoring_internal
  cugeo_proj_usd_tessellation_internal
)
usdex_target_link_usd(cugeo_proj_usd_ellipsoid_patch_tessellation
  arch gf kind sdf tf usd usdGeom usdShade usdUtils vt
)

if(CUGEO_PROJ_USD_ENABLE_CUDA)
  foreach(_device_export_case IN ITEMS linear drop_policy geocentric)
    cugeo_proj_usd_add_test_executable(cugeo_proj_usd_device_export_${_device_export_case}
      tests/device_export_${_device_export_case}.cpp
    )
    target_link_libraries(cugeo_proj_usd_device_export_${_device_export_case} PRIVATE
      cugeo::proj_usd CUDA::cudart CUDA::cuda_driver
    )
    usdex_target_link_usd(cugeo_proj_usd_device_export_${_device_export_case}
      arch gf kind sdf tf usd usdGeom vt
    )
  endforeach()

  cugeo_proj_usd_add_test_executable(cugeo_proj_usd_assembly tests/assembly.cpp)
  target_link_libraries(cugeo_proj_usd_assembly PRIVATE cugeo::proj_usd)
  usdex_target_link_usd(cugeo_proj_usd_assembly
    arch gf js kind sdf tf usd usdGeom vt
  )

  cugeo_proj_usd_add_test_executable(cugeo_proj_usd_mesh_export
    tests/mesh_export.cpp
  )
  target_link_libraries(cugeo_proj_usd_mesh_export PRIVATE
    cugeo::proj_usd CUDA::cudart CUDA::cuda_driver
  )
  usdex_target_link_usd(cugeo_proj_usd_mesh_export
    arch gf kind sdf tf usd usdGeom usdShade usdUtils vt
  )

  cugeo_proj_usd_add_test_executable(cugeo_proj_usd_curve_export
    tests/curve_export.cpp
  )
  target_link_libraries(cugeo_proj_usd_curve_export PRIVATE
    cugeo::proj_usd CUDA::cudart CUDA::cuda_driver
  )
  usdex_target_link_usd(cugeo_proj_usd_curve_export
    arch gf kind sdf tf usd usdGeom usdUtils vt
  )

  cugeo_proj_usd_add_test_executable(cugeo_proj_usd_point_instancer_export
    tests/point_instancer_export.cpp
  )
  target_link_libraries(cugeo_proj_usd_point_instancer_export PRIVATE
    cugeo::proj_usd CUDA::cudart CUDA::cuda_driver
  )
  usdex_target_link_usd(cugeo_proj_usd_point_instancer_export
    arch gf kind sdf tf usd usdGeom usdUtils vt
  )

  cugeo_proj_usd_add_test_executable(cugeo_proj_usd_ellipsoid_patch_export
    tests/ellipsoid_patch_export.cpp
  )
  target_include_directories(cugeo_proj_usd_ellipsoid_patch_export PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
  )
  target_link_libraries(cugeo_proj_usd_ellipsoid_patch_export PRIVATE
    cugeo::proj_usd CUDA::cudart CUDA::cuda_driver
  )
  usdex_target_link_usd(cugeo_proj_usd_ellipsoid_patch_export
    arch gf kind sdf tf usd usdGeom usdShade usdUtils vt
  )
endif()
