# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

function(_cugeo_geometry_cudf_identity_json_escape output value)
  string(REPLACE "\\" "\\\\" _escaped "${value}")
  string(REPLACE "\"" "\\\"" _escaped "${_escaped}")
  set(_hex_digits "0123456789abcdef")
  foreach(_code RANGE 1 31)
    string(ASCII ${_code} _control)
    math(EXPR _high "${_code} / 16")
    math(EXPR _low "${_code} % 16")
    string(SUBSTRING "${_hex_digits}" ${_high} 1 _high_hex)
    string(SUBSTRING "${_hex_digits}" ${_low} 1 _low_hex)
    string(REPLACE "${_control}" "\\u00${_high_hex}${_low_hex}" _escaped "${_escaped}")
  endforeach()
  set(${output} "${_escaped}" PARENT_SCOPE)
endfunction()

function(_cugeo_geometry_cudf_identity_component kind name)
  set(_arguments "${ARGN}")
  if(kind LESS 7)
    list(POP_FRONT _arguments version)
  else()
    set(_schema "spatial-cudf/build-component-schema\nencoding=ascii-lf;counts=canonical-decimal-u32;values=utf8-lowerhex\nkind=${kind}\nname=${name}\n")
    if(kind EQUAL 9)
      set(_schema_keys candidate_manifest.sha256 patch.count
          "patch.<i>.order" "patch.<i>.id" "patch.<i>.sha256")
    else()
      set(_schema_keys "")
      list(LENGTH _arguments _schema_argument_count)
      math(EXPR _schema_last "${_schema_argument_count} - 1")
      foreach(_schema_index RANGE 0 ${_schema_last} 2)
        list(GET _arguments ${_schema_index} _schema_key)
        list(APPEND _schema_keys "${_schema_key}")
      endforeach()
    endif()
    foreach(_schema_key IN LISTS _schema_keys)
      string(APPEND _schema "property=${_schema_key}\n")
    endforeach()
    if(kind EQUAL 10)
      string(APPEND _schema
        "source.tree=backends/cudf,backends/cudf-interop,common/metadata,"
        "backends/velox/tools/prepare-velox.py,tools/native/prebuilt_package_manifest.py,"
        "backends/cuda/cmake/CudaArchitectures.cmake,"
        "crates/plan/src/*.rs,crates/plan/examples/semantic_identities/*.rs,"
        "crates/plan/examples/semantic_identities.rs,crates/plan/Cargo.toml,"
        "Cargo.toml,Cargo.lock,rust-toolchain.toml\n")
    endif()
    string(SHA256 version "${_schema}")
  endif()
  list(LENGTH _arguments _argument_count)
  math(EXPR _remainder "${_argument_count} % 2")
  if(NOT _remainder EQUAL 0)
    message(FATAL_ERROR "identity component ${name} requires key/variable pairs")
  endif()
  math(EXPR _property_count "${_argument_count} / 2")
  set(_stream "spatial-cudf/build-component\nkind=${kind}\nname=${name}\n")
  string(HEX "${version}" _version_hex)
  string(TOLOWER "${_version_hex}" _version_hex)
  string(APPEND _stream "version=${_version_hex}\nproperty-count=${_property_count}\n")
  set(_properties "inline constexpr std::array<IdentityProperty, ${_property_count}> kProperties${kind}{{\n")
  _cugeo_geometry_cudf_identity_json_escape(_json_version "${version}")
  set(_json "    {\"kind\":${kind},\"name\":\"${name}\",\"version\":\"${_json_version}\",\"properties\":[")
  if(_argument_count GREATER 0)
    math(EXPR _last "${_argument_count} - 1")
    foreach(_key_index RANGE 0 ${_last} 2)
      math(EXPR _value_index "${_key_index} + 1")
      list(GET _arguments ${_key_index} _key)
      list(GET _arguments ${_value_index} _variable)
      set(_value "${${_variable}}")
      string(HEX "${_value}" _value_hex)
      string(TOLOWER "${_value_hex}" _value_hex)
      string(APPEND _stream "${_key}=${_value_hex}\n")
      string(APPEND _properties "    IdentityProperty{\"${_key}\", \"${_value_hex}\"},\n")
      _cugeo_geometry_cudf_identity_json_escape(_json_value "${_value}")
      if(NOT _key_index EQUAL 0)
        string(APPEND _json ",")
      endif()
      string(APPEND _json "{\"key\":\"${_key}\",\"value\":\"${_json_value}\"}")
    endforeach()
  endif()
  string(APPEND _properties "}};\n")
  string(SHA256 _digest "${_stream}")
  if(kind EQUAL 6)
    set(CUGEO_GEOMETRY_CUDF_SPATIAL_COMPONENT_SHA256 "${_digest}" PARENT_SCOPE)
  endif()
  string(APPEND _json "],\"digest_sha256\":\"${_digest}\"}")
  set(_definition "${_properties}")
  set(_component "    IdentityComponentMaterial{${kind}, \"${name}\", \"${version}\", kProperties${kind}, \"${_digest}\"},\n")
  set(CUGEO_GEOMETRY_CUDF_IDENTITY_DEFINITIONS
      "${CUGEO_GEOMETRY_CUDF_IDENTITY_DEFINITIONS}${_definition}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS
      "${CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS}${_component}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_IDENTITY_COMPLETE_STREAM
      "${CUGEO_GEOMETRY_CUDF_IDENTITY_COMPLETE_STREAM}component=${kind}:${name}:${_version_hex}:${_digest}\n"
      PARENT_SCOPE)
  if(CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS_JSON)
    set(_json_prefix ",\n")
  else()
    set(_json_prefix "")
  endif()
  set(CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS_JSON
      "${CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS_JSON}${_json_prefix}${_json}" PARENT_SCOPE)
endfunction()

function(cugeo_geometry_cudf_generate_build_identity)
  set(CUGEO_GEOMETRY_CUDF_IDENTITY_DEFINITIONS "")
  set(CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS "")
  set(CUGEO_GEOMETRY_CUDF_IDENTITY_COMPLETE_STREAM
      "spatial-cudf/complete-backend\nabi=2\ncomponent-count=10\n")
  set(CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS_JSON "")

  _cugeo_geometry_cudf_identity_component(1 libcudf "${CUGEO_GEOMETRY_CUDF_RESOLVED_LIBCUDF_VERSION}"
    library.realpath CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_LIBRARY_REALPATH
    library.sha256 CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_LIBRARY_SHA256
    cmake.file_count CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_CMAKE_FILE_COUNT
    cmake.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_CMAKE_TREE_SHA256
    include.file_count CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_INCLUDE_FILE_COUNT
    include.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_LIBCUDF_INCLUDE_TREE_SHA256)
  _cugeo_geometry_cudf_identity_component(2 rmm "${CUGEO_GEOMETRY_CUDF_RESOLVED_RMM_VERSION}"
    library.realpath CUGEO_GEOMETRY_CUDF_ID_RMM_LIBRARY_REALPATH
    library.sha256 CUGEO_GEOMETRY_CUDF_ID_RMM_LIBRARY_SHA256
    cmake.file_count CUGEO_GEOMETRY_CUDF_ID_RMM_CMAKE_FILE_COUNT
    cmake.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_RMM_CMAKE_TREE_SHA256
    include.file_count CUGEO_GEOMETRY_CUDF_ID_RMM_INCLUDE_FILE_COUNT
    include.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_RMM_INCLUDE_TREE_SHA256)
  _cugeo_geometry_cudf_identity_component(3 cccl "${CUGEO_GEOMETRY_CUDF_RESOLVED_CCCL_VERSION}"
    cmake.file_count CUGEO_GEOMETRY_CUDF_ID_CCCL_CMAKE_FILE_COUNT
    cmake.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_CCCL_CMAKE_TREE_SHA256
    include.file_count CUGEO_GEOMETRY_CUDF_ID_CCCL_INCLUDE_FILE_COUNT
    include.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_CCCL_INCLUDE_TREE_SHA256)
  _cugeo_geometry_cudf_identity_component(4 cuda-runtime "${CUGEO_GEOMETRY_CUDF_RESOLVED_CUDA_VERSION}"
    cudart.realpath CUGEO_GEOMETRY_CUDF_ID_CUDART_REALPATH
    cudart.soname CUGEO_GEOMETRY_CUDF_ID_CUDART_SONAME
    cudart.sha256 CUGEO_GEOMETRY_CUDF_ID_CUDART_SHA256
    cuda_driver_link.realpath CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_REALPATH
    cuda_driver_link.soname CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_SONAME
    cuda_driver_link.sha256 CUGEO_GEOMETRY_CUDF_ID_CUDA_DRIVER_SHA256)
  _cugeo_geometry_cudf_identity_component(5 cuda-toolkit "${CUGEO_GEOMETRY_CUDF_RESOLVED_CUDA_VERSION}"
    root.realpath CUGEO_GEOMETRY_CUDF_ID_CUDA_ROOT
    nvcc.realpath CUGEO_GEOMETRY_CUDF_ID_NVCC_REALPATH
    nvcc.sha256 CUGEO_GEOMETRY_CUDF_ID_NVCC_SHA256
    include.file_count CUGEO_GEOMETRY_CUDF_ID_CUDA_INCLUDE_FILE_COUNT
    include.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_CUDA_INCLUDE_TREE_SHA256)
  _cugeo_geometry_cudf_identity_component(6 cugeo-geometry-cuda "${CUGEO_GEOMETRY_CUDF_RESOLVED_CUGEO_GEOMETRY_CUDA_VERSION}"
    library.realpath CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_REALPATH
    library.soname CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_SONAME
    library.sha256 CUGEO_GEOMETRY_CUDF_ID_SPATIAL_LIBRARY_SHA256
    api.sha256 CUGEO_GEOMETRY_CUDF_ID_SPATIAL_API_SHA256
    include.file_count CUGEO_GEOMETRY_CUDF_ID_SPATIAL_INCLUDE_FILE_COUNT
    include.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_SPATIAL_INCLUDE_TREE_SHA256)
  _cugeo_geometry_cudf_identity_component(7 compiler-abi
    c.realpath CUGEO_GEOMETRY_CUDF_C_COMPILER_PATH c.id CMAKE_C_COMPILER_ID
    c.version CMAKE_C_COMPILER_VERSION c.sha256 CUGEO_GEOMETRY_CUDF_C_COMPILER_SHA256
    cxx.realpath CUGEO_GEOMETRY_CUDF_CXX_COMPILER_PATH cxx.id CMAKE_CXX_COMPILER_ID
    cxx.version CMAKE_CXX_COMPILER_VERSION cxx.sha256 CUGEO_GEOMETRY_CUDF_CXX_COMPILER_SHA256
    cuda.realpath CUGEO_GEOMETRY_CUDF_CUDA_COMPILER_PATH cuda.id CUGEO_GEOMETRY_CUDF_ID_CUDA_COMPILER_ID
    cuda.version CUGEO_GEOMETRY_CUDF_ID_CUDA_COMPILER_VERSION cuda.sha256 CUGEO_GEOMETRY_CUDF_CUDA_COMPILER_SHA256
    cuda_host.realpath CUGEO_GEOMETRY_CUDF_CUDA_HOST_COMPILER_PATH cuda_host.id CUGEO_GEOMETRY_CUDF_ID_CUDA_HOST_ID
    cuda_host.version CUGEO_GEOMETRY_CUDF_ID_CUDA_HOST_VERSION cuda_host.sha256 CUGEO_GEOMETRY_CUDF_CUDA_HOST_COMPILER_SHA256
    linker.realpath CUGEO_GEOMETRY_CUDF_LINKER_PATH linker.sha256 CUGEO_GEOMETRY_CUDF_LINKER_SHA256
    ar.realpath CUGEO_GEOMETRY_CUDF_AR_PATH ar.sha256 CUGEO_GEOMETRY_CUDF_AR_SHA256
    ranlib.realpath CUGEO_GEOMETRY_CUDF_RANLIB_PATH ranlib.sha256 CUGEO_GEOMETRY_CUDF_RANLIB_SHA256
    c_launcher.command CUGEO_GEOMETRY_CUDF_ID_C_LAUNCHER_COMMAND c_launcher.realpath CUGEO_GEOMETRY_CUDF_C_LAUNCHER_PATH
    c_launcher.sha256 CUGEO_GEOMETRY_CUDF_C_LAUNCHER_SHA256
    cxx_launcher.command CUGEO_GEOMETRY_CUDF_ID_CXX_LAUNCHER_COMMAND cxx_launcher.realpath CUGEO_GEOMETRY_CUDF_CXX_LAUNCHER_PATH
    cxx_launcher.sha256 CUGEO_GEOMETRY_CUDF_CXX_LAUNCHER_SHA256
    cuda_launcher.command CUGEO_GEOMETRY_CUDF_ID_CUDA_LAUNCHER_COMMAND cuda_launcher.realpath CUGEO_GEOMETRY_CUDF_CUDA_LAUNCHER_PATH
    cuda_launcher.sha256 CUGEO_GEOMETRY_CUDF_CUDA_LAUNCHER_SHA256
    cmake.realpath CUGEO_GEOMETRY_CUDF_CMAKE_PATH cmake.version CMAKE_VERSION cmake.sha256 CUGEO_GEOMETRY_CUDF_CMAKE_SHA256
    toolchain.realpath CUGEO_GEOMETRY_CUDF_TOOLCHAIN_FILE toolchain.sha256 CUGEO_GEOMETRY_CUDF_TOOLCHAIN_SHA256
    sysroot.general CMAKE_SYSROOT sysroot.compile CMAKE_SYSROOT_COMPILE sysroot.link CMAKE_SYSROOT_LINK)
  _cugeo_geometry_cudf_identity_component(8 architecture
    system CMAKE_SYSTEM_NAME processor CMAKE_SYSTEM_PROCESSOR generator CMAKE_GENERATOR
    build_type CMAKE_BUILD_TYPE c.flags CUGEO_GEOMETRY_CUDF_EFFECTIVE_C_FLAGS
    cxx.flags CUGEO_GEOMETRY_CUDF_EFFECTIVE_CXX_FLAGS cuda.flags CUGEO_GEOMETRY_CUDF_EFFECTIVE_CUDA_FLAGS
    shared_linker.flags CUGEO_GEOMETRY_CUDF_EFFECTIVE_SHARED_LINKER_FLAGS
    cxx.standard CUGEO_GEOMETRY_CUDF_ID_CXX_STANDARD cxx.extensions CUGEO_GEOMETRY_CUDF_ID_CXX_EXTENSIONS
    hidden_visibility CUGEO_GEOMETRY_CUDF_ID_HIDDEN_VISIBILITY cuda.architectures CUGEO_GEOMETRY_CUDF_CUDA_ARCHITECTURES
    option.descriptor_validation_only CUGEO_GEOMETRY_CUDF_DESCRIPTOR_VALIDATION_ONLY
    option.build_probes CUGEO_GEOMETRY_CUDF_BUILD_PROBES option.build_tests CUGEO_GEOMETRY_CUDF_BUILD_TESTS
    strict_temporary_routing CUGEO_GEOMETRY_CUDF_ID_STRICT_TEMPORARY_ROUTING
    option.with_cugeo_proj CUGEO_GEOMETRY_CUDF_ID_WITH_CUGEO_PROJ cugeo_proj.version CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_VERSION
    cugeo_proj.library.realpath CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_REALPATH
    cugeo_proj.library.soname CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_SONAME
    cugeo_proj.library.sha256 CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_LIBRARY_SHA256
    cugeo_proj.include.file_count CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_INCLUDE_FILE_COUNT
    cugeo_proj.include.tree_sha256 CUGEO_GEOMETRY_CUDF_ID_CUGEO_PROJ_INCLUDE_TREE_SHA256
    geography_crs.enabled CUGEO_GEOMETRY_CUDF_ID_GEOGRAPHY_CRS_RUNTIME
    geography_crs.library_sha256 CUGEO_GEOMETRY_CUDF_ID_PROJ_LIBRARY_SHA256
    geography_crs.api_sha256 CUGEO_GEOMETRY_CUDF_ID_PROJ_API_SHA256)

  set(_patch_pairs candidate_manifest.sha256 CUGEO_GEOMETRY_CUDF_DEPENDENCY_IDENTITY_SHA256
                   patch.count CUGEO_GEOMETRY_CUDF_ID_PATCH_COUNT)
  if(CUGEO_GEOMETRY_CUDF_ID_PATCH_COUNT GREATER 0)
    math(EXPR _last_patch "${CUGEO_GEOMETRY_CUDF_ID_PATCH_COUNT} - 1")
    foreach(_index RANGE 0 ${_last_patch})
      list(APPEND _patch_pairs
        "patch.${_index}.order" "CUGEO_GEOMETRY_CUDF_ID_PATCH_${_index}_ORDER"
        "patch.${_index}.id" "CUGEO_GEOMETRY_CUDF_ID_PATCH_${_index}_ID"
        "patch.${_index}.sha256" "CUGEO_GEOMETRY_CUDF_ID_PATCH_${_index}_SHA256")
    endforeach()
  endif()
  _cugeo_geometry_cudf_identity_component(9 patch-manifest ${_patch_pairs})
  _cugeo_geometry_cudf_identity_component(10 source-closure
    api.sha256 CUGEO_GEOMETRY_CUDF_API_HEADER_SHA256 arrow.sha256 CUGEO_GEOMETRY_CUDF_ARROW_HEADER_SHA256
    native_dependency_verifier.sha256 CUGEO_GEOMETRY_CUDF_NATIVE_DEPENDENCY_VERIFIER_SHA256
    source_inventory_verifier.sha256 CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER_SHA256
    velox_validator.sha256 CUGEO_GEOMETRY_CUDF_VELOX_VALIDATOR_SHA256
    spatial_capabilities.sha256 CUGEO_GEOMETRY_CUDF_SPATIAL_CAPABILITIES_SHA256
    nanoarrow_archive.sha256 CUGEO_GEOMETRY_CUDF_NANOARROW_ARCHIVE_SHA256
    source.file_count CUGEO_GEOMETRY_CUDF_SOURCE_FILE_COUNT source.tree_sha256 CUGEO_GEOMETRY_CUDF_SOURCE_TREE_SHA256)

  string(APPEND CUGEO_GEOMETRY_CUDF_IDENTITY_DEFINITIONS
    "inline constexpr std::array<IdentityComponentMaterial, 10> kBuildIdentityComponents{{\n${CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS}}};\n")
  string(SHA256 _complete_digest "${CUGEO_GEOMETRY_CUDF_IDENTITY_COMPLETE_STREAM}")
  set(CUGEO_GEOMETRY_CUDF_GENERATED_BUILD_IDENTITY_DEFINITIONS
      "${CUGEO_GEOMETRY_CUDF_IDENTITY_DEFINITIONS}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_BUILD_IDENTITY_SHA256 "${_complete_digest}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_BUILD_COMPONENTS_JSON
      "${CUGEO_GEOMETRY_CUDF_IDENTITY_COMPONENTS_JSON}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_SPATIAL_COMPONENT_SHA256
      "${CUGEO_GEOMETRY_CUDF_SPATIAL_COMPONENT_SHA256}" PARENT_SCOPE)
endfunction()

# cugeo_geometry_cudf_write_build_identity() writes the build identity of the
# calling directory's identity values: include/cugeo/geometry/cudf/build_identity.h,
# private/cugeo/geometry/cudf/build_identity_data.hpp,
# cugeo-geometry-cudf-build-identity.json, whose strings it JSON-escapes, and
# VerifySourceClosure.cmake in the build directory. Call it after
# cugeo_geometry_cudf_generate_build_identity() and every generated identity pin.
function(cugeo_geometry_cudf_write_build_identity)
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/cmake/build-identity.json.in"
       CUGEO_GEOMETRY_CUDF_BUILD_METADATA_SCHEMA_SHA256)
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_C_FLAGS "${CUGEO_GEOMETRY_CUDF_EFFECTIVE_C_FLAGS}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_CXX_FLAGS "${CUGEO_GEOMETRY_CUDF_EFFECTIVE_CXX_FLAGS}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_CUDA_FLAGS "${CUGEO_GEOMETRY_CUDF_EFFECTIVE_CUDA_FLAGS}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_SHARED_LINKER_FLAGS
                              "${CUGEO_GEOMETRY_CUDF_EFFECTIVE_SHARED_LINKER_FLAGS}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_GENERATOR "${CMAKE_GENERATOR}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_TOOLCHAIN "${CUGEO_GEOMETRY_CUDF_TOOLCHAIN_FILE}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_C_LAUNCHER "${CMAKE_C_COMPILER_LAUNCHER}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_CXX_LAUNCHER "${CMAKE_CXX_COMPILER_LAUNCHER}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_CUDA_LAUNCHER "${CMAKE_CUDA_COMPILER_LAUNCHER}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_SYSROOT "${CMAKE_SYSROOT}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_SYSROOT_COMPILE "${CMAKE_SYSROOT_COMPILE}")
  _cugeo_geometry_cudf_identity_json_escape(CUGEO_GEOMETRY_CUDF_JSON_SYSROOT_LINK "${CMAKE_SYSROOT_LINK}")

  configure_file(cmake/build_identity.h.in
                 "${CMAKE_CURRENT_BINARY_DIR}/include/cugeo/geometry/cudf/build_identity.h" @ONLY)
  configure_file(cmake/build_identity_data.hpp.in
                 "${CMAKE_CURRENT_BINARY_DIR}/private/cugeo/geometry/cudf/build_identity_data.hpp" @ONLY)
  configure_file(cmake/build-identity.json.in
                 "${CMAKE_CURRENT_BINARY_DIR}/cugeo-geometry-cudf-build-identity.json" @ONLY)
  configure_file(cmake/VerifySourceClosure.cmake.in
                 "${CMAKE_CURRENT_BINARY_DIR}/VerifySourceClosure.cmake" @ONLY)
endfunction()
