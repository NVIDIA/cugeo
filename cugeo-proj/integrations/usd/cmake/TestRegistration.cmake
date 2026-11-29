# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# CTest registration ownership for cugeo-proj-usd.

if(BUILD_TESTING)
  set(_smoke_asset "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u0-smoke.usdc")
  set(_usdchecker "${USDEX_USD_ROOT}/bin/usdchecker")

  add_test(NAME cugeo_proj_usd_smoke_author_reopen
    COMMAND cugeo_proj_usd_smoke "${_smoke_asset}"
  )
  set_tests_properties(cugeo_proj_usd_smoke_author_reopen PROPERTIES
    FIXTURES_SETUP cugeo_proj_usd_smoke_asset
    ENVIRONMENT
      "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
  )

  if(EXISTS "${_usdchecker}")
    add_test(NAME cugeo_proj_usd_smoke_usdchecker
      COMMAND "${CMAKE_COMMAND}"
        "-DUSDCHECKER=${_usdchecker}"
        "-DASSET=${_smoke_asset}"
        "-DUSD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "-DUSD_PLUGIN_PATH=${USDEX_USD_ROOT}/lib/usd"
        "-DRESULT_PATH=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u0-usdchecker.txt"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
    )
    set_tests_properties(cugeo_proj_usd_smoke_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_smoke_asset
    )
  else()
    message(FATAL_ERROR "The pinned OpenUSD package does not contain usdchecker: ${_usdchecker}")
  endif()

  add_test(NAME cugeo_proj_usd_buffer_validation
    COMMAND cugeo_proj_usd_buffer_validation
  )
  add_test(NAME cugeo_proj_usd_geocentric_local_frame
    COMMAND cugeo_proj_usd_geocentric_local_frame
  )

  add_test(NAME cugeo_proj_usd_durable_publication
    COMMAND cugeo_proj_usd_durable_publication "${CMAKE_CURRENT_BINARY_DIR}"
  )

  set(_mesh_authoring_asset
    "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-mesh-authoring.usdc")
  set(_curve_authoring_asset
    "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-curve-authoring.usdc")
  set(_point_instancer_authoring_asset
    "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-point-instancer-authoring.usdc")
  set(_ellipsoid_patch_tessellation_asset
    "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-ellipsoid-patch-tessellation.usdc")
  add_test(NAME cugeo_proj_usd_usd_validation
    COMMAND cugeo_proj_usd_usd_validation
      "${_smoke_asset}"
      "${_mesh_authoring_asset}"
      "${_curve_authoring_asset}"
      "${_point_instancer_authoring_asset}"
      "${_ellipsoid_patch_tessellation_asset}"
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-invalid-validation.usda"
  )
  set_tests_properties(cugeo_proj_usd_usd_validation PROPERTIES
    FIXTURES_REQUIRED "cugeo_proj_usd_smoke_asset;cugeo_proj_usd_mesh_authoring_asset;cugeo_proj_usd_curve_authoring_asset;cugeo_proj_usd_point_instancer_authoring_asset;cugeo_proj_usd_ellipsoid_patch_tessellation_asset"
    ENVIRONMENT
      "LD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib;PXR_PLUGINPATH_NAME=${USDEX_USD_ROOT}/lib/usd;PXR_MTLX_STDLIB_SEARCH_PATHS=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd/usdMtlx/resources/libraries"
  )

  add_test(NAME cugeo_proj_usd_mesh_authoring
    COMMAND cugeo_proj_usd_mesh_authoring "${_mesh_authoring_asset}"
  )
  set_tests_properties(cugeo_proj_usd_mesh_authoring PROPERTIES
    FIXTURES_SETUP cugeo_proj_usd_mesh_authoring_asset
    ENVIRONMENT
      "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
  )

  add_test(NAME cugeo_proj_usd_mesh_authoring_usdchecker
    COMMAND "${CMAKE_COMMAND}"
      "-DUSDCHECKER=${_usdchecker}"
      "-DASSET=${_mesh_authoring_asset}"
      "-DUSD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
      "-DUSD_PLUGIN_PATH=${USDEX_USD_ROOT}/lib/usd"
      "-DRESULT_PATH=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-mesh-authoring-usdchecker.txt"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
  )
  set_tests_properties(cugeo_proj_usd_mesh_authoring_usdchecker PROPERTIES
    FIXTURES_REQUIRED cugeo_proj_usd_mesh_authoring_asset
    ENVIRONMENT
      "PXR_MTLX_STDLIB_SEARCH_PATHS=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd/usdMtlx/resources/libraries"
  )

  add_test(NAME cugeo_proj_usd_curve_authoring
    COMMAND cugeo_proj_usd_curve_authoring "${_curve_authoring_asset}"
  )
  set_tests_properties(cugeo_proj_usd_curve_authoring PROPERTIES
    FIXTURES_SETUP cugeo_proj_usd_curve_authoring_asset
    ENVIRONMENT
      "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
  )

  add_test(NAME cugeo_proj_usd_curve_authoring_usdchecker
    COMMAND "${CMAKE_COMMAND}"
      "-DUSDCHECKER=${_usdchecker}"
      "-DASSET=${_curve_authoring_asset}"
      "-DUSD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
      "-DUSD_PLUGIN_PATH=${USDEX_USD_ROOT}/lib/usd"
      "-DRESULT_PATH=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-curve-authoring-usdchecker.txt"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
  )
  set_tests_properties(cugeo_proj_usd_curve_authoring_usdchecker PROPERTIES
    FIXTURES_REQUIRED cugeo_proj_usd_curve_authoring_asset
  )

  add_test(NAME cugeo_proj_usd_point_instancer_authoring
    COMMAND cugeo_proj_usd_point_instancer_authoring
      "${_point_instancer_authoring_asset}"
  )
  set_tests_properties(cugeo_proj_usd_point_instancer_authoring PROPERTIES
    FIXTURES_SETUP cugeo_proj_usd_point_instancer_authoring_asset
    ENVIRONMENT
      "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
  )

  add_test(NAME cugeo_proj_usd_point_instancer_authoring_usdchecker
    COMMAND "${CMAKE_COMMAND}"
      "-DUSDCHECKER=${_usdchecker}"
      "-DASSET=${_point_instancer_authoring_asset}"
      "-DUSD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
      "-DUSD_PLUGIN_PATH=${USDEX_USD_ROOT}/lib/usd"
      "-DRESULT_PATH=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-point-instancer-authoring-usdchecker.txt"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
  )
  set_tests_properties(cugeo_proj_usd_point_instancer_authoring_usdchecker PROPERTIES
    FIXTURES_REQUIRED cugeo_proj_usd_point_instancer_authoring_asset
  )

  add_test(NAME cugeo_proj_usd_ellipsoid_patch_tessellation
    COMMAND cugeo_proj_usd_ellipsoid_patch_tessellation
      "${_ellipsoid_patch_tessellation_asset}"
  )
  set_tests_properties(cugeo_proj_usd_ellipsoid_patch_tessellation PROPERTIES
    FIXTURES_SETUP cugeo_proj_usd_ellipsoid_patch_tessellation_asset
    ENVIRONMENT
      "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
  )

  add_test(NAME cugeo_proj_usd_ellipsoid_patch_tessellation_usdchecker
    COMMAND "${CMAKE_COMMAND}"
      "-DUSDCHECKER=${_usdchecker}"
      "-DASSET=${_ellipsoid_patch_tessellation_asset}"
      "-DUSD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
      "-DUSD_PLUGIN_PATH=${USDEX_USD_ROOT}/lib/usd"
      "-DRESULT_PATH=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-ellipsoid-patch-tessellation-usdchecker.txt"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
  )
  set_tests_properties(cugeo_proj_usd_ellipsoid_patch_tessellation_usdchecker PROPERTIES
    FIXTURES_REQUIRED cugeo_proj_usd_ellipsoid_patch_tessellation_asset
  )

  if(CUGEO_PROJ_USD_ENABLE_CUDA)
    # The device export tests fail on any point tile publication temporary in
    # the shared output directory, so every test that publishes there holds
    # cugeo_proj_usd_point_tile_directory.
    set(_device_export_linear_asset
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u1-device.usdc")
    foreach(_device_export_case IN ITEMS linear drop_policy geocentric)
      if(_device_export_case STREQUAL "linear")
        set(_device_export_argument "${_device_export_linear_asset}")
      else()
        set(_device_export_argument "${CMAKE_CURRENT_BINARY_DIR}")
      endif()
      add_test(NAME cugeo_proj_usd_device_export_${_device_export_case}
        COMMAND cugeo_proj_usd_device_export_${_device_export_case}
          "${_device_export_argument}"
      )
      set_tests_properties(cugeo_proj_usd_device_export_${_device_export_case} PROPERTIES
        SKIP_RETURN_CODE 77
        FIXTURES_SETUP cugeo_proj_usd_device_export_${_device_export_case}_asset
        RESOURCE_LOCK cugeo_proj_usd_point_tile_directory
        ENVIRONMENT
          "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib:/usr/local/cuda/lib64;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
      )
    endforeach()

    add_test(NAME cugeo_proj_usd_device_export_linear_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_device_export_linear_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u1-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_device_export_linear_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_device_export_linear_asset
      SKIP_RETURN_CODE 77
    )

    foreach(_linear_variant IN ITEMS composed nonmetre)
      add_test(NAME cugeo_proj_usd_device_export_linear_${_linear_variant}_usdchecker
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
          "${_usdchecker}"
          "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u1-${_linear_variant}.usdc"
          "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
          "${USDEX_USD_ROOT}/lib/usd"
          "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u1-${_linear_variant}-usdchecker.txt"
          "${CMAKE_COMMAND}"
      )
      set_tests_properties(cugeo_proj_usd_device_export_linear_${_linear_variant}_usdchecker PROPERTIES
        FIXTURES_REQUIRED cugeo_proj_usd_device_export_linear_asset
        SKIP_RETURN_CODE 77
      )
    endforeach()

    set(_device_export_drop_policy_asset
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u2-drop.usdc")
    add_test(NAME cugeo_proj_usd_device_export_drop_policy_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_device_export_drop_policy_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u2-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_device_export_drop_policy_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_device_export_drop_policy_asset
      SKIP_RETURN_CODE 77
    )

    foreach(_pipeline_variant IN ITEMS a b c reuse)
      add_test(NAME cugeo_proj_usd_device_export_pipeline_${_pipeline_variant}_usdchecker
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
          "${_usdchecker}"
          "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u2-pipeline-${_pipeline_variant}.usdc"
          "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
          "${USDEX_USD_ROOT}/lib/usd"
          "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u2-pipeline-${_pipeline_variant}-usdchecker.txt"
          "${CMAKE_COMMAND}"
      )
      set_tests_properties(
        cugeo_proj_usd_device_export_pipeline_${_pipeline_variant}_usdchecker
        PROPERTIES
          FIXTURES_REQUIRED cugeo_proj_usd_device_export_linear_asset
          SKIP_RETURN_CODE 77
      )
    endforeach()

    set(_geocentric_ecef_asset "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-ecef.usdc")
    add_test(NAME cugeo_proj_usd_device_export_geocentric_ecef_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_geocentric_ecef_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-ecef-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_device_export_geocentric_ecef_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_device_export_geocentric_asset
      SKIP_RETURN_CODE 77
    )

    set(_geocentric_local_enu_asset
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-local-enu.usdc")
    add_test(NAME cugeo_proj_usd_device_export_geocentric_local_enu_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_geocentric_local_enu_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-local-enu-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_device_export_geocentric_local_enu_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_device_export_geocentric_asset
      SKIP_RETURN_CODE 77
    )

    set(_geocentric_heightless_ecef_asset
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-heightless-ecef.usdc")
    add_test(NAME cugeo_proj_usd_device_export_geocentric_heightless_ecef_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_geocentric_heightless_ecef_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-heightless-ecef-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_device_export_geocentric_heightless_ecef_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_device_export_geocentric_asset
      SKIP_RETURN_CODE 77
    )

    set(_geocentric_webmerc_heightless_ecef_asset
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-webmerc-heightless-ecef.usdc")
    add_test(NAME cugeo_proj_usd_device_export_geocentric_webmerc_heightless_ecef_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_geocentric_webmerc_heightless_ecef_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-webmerc-heightless-ecef-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_device_export_geocentric_webmerc_heightless_ecef_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_device_export_geocentric_asset
      SKIP_RETURN_CODE 77
    )

    set(_geocentric_utm31n_heightless_ecef_asset
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-utm31n-heightless-ecef.usdc")
    add_test(NAME cugeo_proj_usd_device_export_geocentric_utm31n_heightless_ecef_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_geocentric_utm31n_heightless_ecef_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-g0-utm31n-heightless-ecef-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_device_export_geocentric_utm31n_heightless_ecef_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_device_export_geocentric_asset
      SKIP_RETURN_CODE 77
    )

    set(_assembly_asset "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u3-root.usdc")
    add_test(NAME cugeo_proj_usd_assembly
      COMMAND cugeo_proj_usd_assembly "${_assembly_asset}"
    )
    set_tests_properties(cugeo_proj_usd_assembly PROPERTIES
      FIXTURES_SETUP cugeo_proj_usd_assembly_asset
      RESOURCE_LOCK cugeo_proj_usd_point_tile_directory
      ENVIRONMENT
        "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib:${CUGEO_PROJ_CORE_RUNTIME_DIR}:/usr/local/cuda/lib64;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
    )

    set(_mesh_export_asset "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-mesh.usdc")
    add_test(NAME cugeo_proj_usd_mesh_export
      COMMAND cugeo_proj_usd_mesh_export "${_mesh_export_asset}"
    )
    set_tests_properties(cugeo_proj_usd_mesh_export PROPERTIES
      SKIP_RETURN_CODE 77
      FIXTURES_SETUP cugeo_proj_usd_mesh_export_asset
      RESOURCE_LOCK cugeo_proj_usd_point_tile_directory
      ENVIRONMENT
        "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib:${CUGEO_PROJ_CORE_RUNTIME_DIR}:/usr/local/cuda/lib64;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
    )

    foreach(_mesh_export_variant IN ITEMS "" "-neighbour")
      string(REPLACE "-" "" _mesh_export_suffix "${_mesh_export_variant}")
      if(_mesh_export_suffix STREQUAL "")
        set(_mesh_export_suffix "primary")
      endif()
      add_test(NAME cugeo_proj_usd_mesh_export_${_mesh_export_suffix}_usdchecker
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
          "${_usdchecker}"
          "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-mesh${_mesh_export_variant}.usdc"
          "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
          "${USDEX_USD_ROOT}/lib/usd"
          "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-mesh-${_mesh_export_suffix}-usdchecker.txt"
          "${CMAKE_COMMAND}"
      )
      set_tests_properties(cugeo_proj_usd_mesh_export_${_mesh_export_suffix}_usdchecker PROPERTIES
        FIXTURES_REQUIRED cugeo_proj_usd_mesh_export_asset
        SKIP_RETURN_CODE 77
        ENVIRONMENT
          "PXR_MTLX_STDLIB_SEARCH_PATHS=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd/usdMtlx/resources/libraries"
      )
    endforeach()

    add_test(NAME cugeo_proj_usd_mesh_export_strict_validation
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdValidationIfPresent.sh"
        "$<TARGET_FILE:cugeo_proj_usd_usd_validation>"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-mesh.usdc"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-mesh-neighbour.usdc"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-mesh-invalid-validation.usda"
    )
    set_tests_properties(cugeo_proj_usd_mesh_export_strict_validation PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_mesh_export_asset
      SKIP_RETURN_CODE 77
      ENVIRONMENT
        "LD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib;PXR_PLUGINPATH_NAME=${USDEX_USD_ROOT}/lib/usd;PXR_MTLX_STDLIB_SEARCH_PATHS=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd/usdMtlx/resources/libraries"
    )

    set(_curve_export_asset "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-curve.usdc")
    add_test(NAME cugeo_proj_usd_curve_export
      COMMAND cugeo_proj_usd_curve_export "${_curve_export_asset}"
    )
    set_tests_properties(cugeo_proj_usd_curve_export PROPERTIES
      SKIP_RETURN_CODE 77
      FIXTURES_SETUP cugeo_proj_usd_curve_export_asset
      RESOURCE_LOCK cugeo_proj_usd_point_tile_directory
      ENVIRONMENT
        "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib:${CUGEO_PROJ_CORE_RUNTIME_DIR}:/usr/local/cuda/lib64;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
    )

    foreach(_curve_export_variant IN ITEMS "" "-cubic")
      string(REPLACE "-" "" _curve_export_suffix "${_curve_export_variant}")
      if(_curve_export_suffix STREQUAL "")
        set(_curve_export_suffix "linear")
      endif()
      add_test(NAME cugeo_proj_usd_curve_export_${_curve_export_suffix}_usdchecker
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
          "${_usdchecker}"
          "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-curve${_curve_export_variant}.usdc"
          "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
          "${USDEX_USD_ROOT}/lib/usd"
          "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-curve-${_curve_export_suffix}-usdchecker.txt"
          "${CMAKE_COMMAND}"
      )
      set_tests_properties(cugeo_proj_usd_curve_export_${_curve_export_suffix}_usdchecker PROPERTIES
        FIXTURES_REQUIRED cugeo_proj_usd_curve_export_asset
        SKIP_RETURN_CODE 77
      )
    endforeach()

    add_test(NAME cugeo_proj_usd_curve_export_strict_validation
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdValidationIfPresent.sh"
        "$<TARGET_FILE:cugeo_proj_usd_usd_validation>"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-curve.usdc"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-curve-cubic.usdc"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-curve-invalid-validation.usda"
    )
    set_tests_properties(cugeo_proj_usd_curve_export_strict_validation PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_curve_export_asset
      SKIP_RETURN_CODE 77
      ENVIRONMENT
        "LD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib;PXR_PLUGINPATH_NAME=${USDEX_USD_ROOT}/lib/usd;PXR_MTLX_STDLIB_SEARCH_PATHS=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd/usdMtlx/resources/libraries"
    )

    set(_point_instancer_export_asset
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-point-instancer.usdc")
    add_test(NAME cugeo_proj_usd_point_instancer_export
      COMMAND cugeo_proj_usd_point_instancer_export
        "${_point_instancer_export_asset}"
    )
    set_tests_properties(cugeo_proj_usd_point_instancer_export PROPERTIES
      SKIP_RETURN_CODE 77
      FIXTURES_SETUP cugeo_proj_usd_point_instancer_export_asset
      RESOURCE_LOCK cugeo_proj_usd_point_tile_directory
      ENVIRONMENT
        "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib:${CUGEO_PROJ_CORE_RUNTIME_DIR}:/usr/local/cuda/lib64;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
    )

    add_test(NAME cugeo_proj_usd_point_instancer_export_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_point_instancer_export_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-point-instancer-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_point_instancer_export_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_point_instancer_export_asset
      SKIP_RETURN_CODE 77
    )

    add_test(NAME cugeo_proj_usd_point_instancer_export_strict_validation
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdValidationIfPresent.sh"
        "$<TARGET_FILE:cugeo_proj_usd_usd_validation>"
        "${_point_instancer_export_asset}"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-instancer-cube.usdc"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-point-instancer-invalid-validation.usda"
    )
    set_tests_properties(cugeo_proj_usd_point_instancer_export_strict_validation PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_point_instancer_export_asset
      SKIP_RETURN_CODE 77
      ENVIRONMENT
        "LD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib;PXR_PLUGINPATH_NAME=${USDEX_USD_ROOT}/lib/usd"
    )

    set(_ellipsoid_patch_export_asset
      "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-ellipsoid-patch.usdc")
    add_test(NAME cugeo_proj_usd_ellipsoid_patch_export
      COMMAND cugeo_proj_usd_ellipsoid_patch_export
        "${_ellipsoid_patch_export_asset}"
    )
    set_tests_properties(cugeo_proj_usd_ellipsoid_patch_export PROPERTIES
      SKIP_RETURN_CODE 77
      FIXTURES_SETUP cugeo_proj_usd_ellipsoid_patch_export_asset
      RESOURCE_LOCK cugeo_proj_usd_point_tile_directory
      ENVIRONMENT
        "LD_LIBRARY_PATH=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib:${CUGEO_PROJ_CORE_RUNTIME_DIR}:/usr/local/cuda/lib64;PXR_PLUGINPATH_NAME=${CUGEO_PROJ_USD_RUNTIME_ROOT}/lib/usd"
    )

    add_test(NAME cugeo_proj_usd_ellipsoid_patch_export_usdchecker
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdcheckerIfPresent.sh"
        "${_usdchecker}"
        "${_ellipsoid_patch_export_asset}"
        "${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "${USDEX_USD_ROOT}/lib/usd"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-ellipsoid-patch-usdchecker.txt"
        "${CMAKE_COMMAND}"
    )
    set_tests_properties(cugeo_proj_usd_ellipsoid_patch_export_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_ellipsoid_patch_export_asset
      SKIP_RETURN_CODE 77
    )

    add_test(NAME cugeo_proj_usd_ellipsoid_patch_export_strict_validation
      COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdValidationIfPresent.sh"
        "$<TARGET_FILE:cugeo_proj_usd_usd_validation>"
        "${_ellipsoid_patch_export_asset}"
        "${_ellipsoid_patch_export_asset}"
        "${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u4-ellipsoid-patch-invalid-validation.usda"
    )
    set_tests_properties(cugeo_proj_usd_ellipsoid_patch_export_strict_validation PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_ellipsoid_patch_export_asset
      SKIP_RETURN_CODE 77
      ENVIRONMENT
        "LD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib;PXR_PLUGINPATH_NAME=${USDEX_USD_ROOT}/lib/usd"
    )

    add_test(NAME cugeo_proj_usd_assembly_usdchecker
      COMMAND "${CMAKE_COMMAND}"
        "-DUSDCHECKER=${_usdchecker}"
        "-DASSET=${_assembly_asset}"
        "-DUSD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "-DUSD_PLUGIN_PATH=${USDEX_USD_ROOT}/lib/usd"
        "-DRESULT_PATH=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u3-usdchecker.txt"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
    )
    set_tests_properties(cugeo_proj_usd_assembly_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_assembly_asset
    )

    foreach(_assembly_concurrent_variant IN ITEMS a b)
      add_test(NAME cugeo_proj_usd_assembly_concurrent_${_assembly_concurrent_variant}_usdchecker
        COMMAND "${CMAKE_COMMAND}"
          "-DUSDCHECKER=${_usdchecker}"
          "-DASSET=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u3-concurrent-${_assembly_concurrent_variant}.usdc"
          "-DUSD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
          "-DUSD_PLUGIN_PATH=${USDEX_USD_ROOT}/lib/usd"
          "-DRESULT_PATH=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u3-concurrent-${_assembly_concurrent_variant}-usdchecker.txt"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
      )
      set_tests_properties(
        cugeo_proj_usd_assembly_concurrent_${_assembly_concurrent_variant}_usdchecker
        PROPERTIES FIXTURES_REQUIRED cugeo_proj_usd_assembly_asset
      )
    endforeach()

    add_test(NAME cugeo_proj_usd_assembly_package_usdchecker
      COMMAND "${CMAKE_COMMAND}"
        "-DUSDCHECKER=${_usdchecker}"
        "-DASSET=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u3-package/scene.usdc"
        "-DUSD_LIBRARY_PATH=${USDEX_USD_ROOT}/lib:${USDEX_TBB_ROOT}/lib:${USDEX_MATERIALX_ROOT}/lib"
        "-DUSD_PLUGIN_PATH=${USDEX_USD_ROOT}/lib/usd"
        "-DRESULT_PATH=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u3-package-usdchecker.txt"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
    )
    set_tests_properties(cugeo_proj_usd_assembly_package_usdchecker PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_assembly_asset
    )

    add_test(NAME cugeo_proj_usd_install_tree_consumer
      COMMAND "${CMAKE_COMMAND}"
        "-DADAPTER_BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}"
        "-DCORE_PREFIX=${CUGEO_PROJ_CORE_INSTALL_PREFIX}"
        "-DCORE_RUNTIME_DIR=${CUGEO_PROJ_CORE_RUNTIME_DIR}"
        "-DCONSUMER_SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/tests/install_consumer"
        "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/install-consumer-test"
        "-DUSDEX_DEPS_ROOT=${CUGEO_PROJ_USDEX_DEPS_ROOT}"
        "-DUSDEX_RUNTIME_ROOT=${CUGEO_PROJ_USD_RUNTIME_ROOT}"
        "-DSOURCE_ROOT=${CUGEO_PROJ_SOURCE_ROOT}"
        "-DTILE_A=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u3-tile-a.usdc"
        "-DTILE_B=${CMAKE_CURRENT_BINARY_DIR}/cugeo-proj-usd-u3-tile-b.usdc"
        "-DUSDCHECKER=${_usdchecker}"
        "-DUSDCHECKER_SCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunUsdchecker.cmake"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/TestInstallConsumer.cmake"
    )
    set_tests_properties(cugeo_proj_usd_install_tree_consumer PROPERTIES
      FIXTURES_REQUIRED cugeo_proj_usd_assembly_asset
    )
  endif()
endif()
