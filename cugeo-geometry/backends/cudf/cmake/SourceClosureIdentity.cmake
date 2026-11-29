# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Owns the cugeo-geometry-cudf, cudf-interop and metadata source roots, the Velox validator,
# the runtime package authenticator, Rust semantic owner and their file-tree count and SHA-256.
# Paths are relative to cugeo-geometry-cudf,
# ordered by absolute path; Python caches and VCS metadata are excluded.
# Missing or symlinked roots and included symlinks fail. Configure mode tracks
# included files and a digest stamp for additions and same-mtime edits.
include_guard(GLOBAL)

get_filename_component(_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(_CUGEO_GEOMETRY_CUDF_SHARED_METADATA_ROOT
  "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}/../../common/metadata" ABSOLUTE)
get_filename_component(_CUGEO_GEOMETRY_CUDF_SHARED_INTEROP_ROOT
  "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}/../cudf-interop" ABSOLUTE)
foreach(_root IN ITEMS "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}" "${_CUGEO_GEOMETRY_CUDF_SHARED_METADATA_ROOT}"
                       "${_CUGEO_GEOMETRY_CUDF_SHARED_INTEROP_ROOT}")
  if(NOT IS_DIRECTORY "${_root}" OR IS_SYMLINK "${_root}")
    message(FATAL_ERROR "source closure root is missing or a symlink: ${_root}")
  endif()
endforeach()
file(GLOB_RECURSE _cugeo_geometry_cudf_source_inputs
     LIST_DIRECTORIES FALSE "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}/*" "${_CUGEO_GEOMETRY_CUDF_SHARED_METADATA_ROOT}/*"
     "${_CUGEO_GEOMETRY_CUDF_SHARED_INTEROP_ROOT}/*")
get_filename_component(CUGEO_GEOMETRY_CUDF_VELOX_VALIDATOR
  "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}/../velox/tools/prepare-velox.py" ABSOLUTE)
list(APPEND _cugeo_geometry_cudf_source_inputs "${CUGEO_GEOMETRY_CUDF_VELOX_VALIDATOR}")
get_filename_component(_cugeo_geometry_cudf_runtime_package_authenticator
  "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}/../../tools/native/prebuilt_package_manifest.py" ABSOLUTE)
list(APPEND _cugeo_geometry_cudf_source_inputs "${_cugeo_geometry_cudf_runtime_package_authenticator}")
get_filename_component(_cugeo_geometry_cudf_architecture_policy
  "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}/../cuda/cmake/CudaArchitectures.cmake" ABSOLUTE)
list(APPEND _cugeo_geometry_cudf_source_inputs "${_cugeo_geometry_cudf_architecture_policy}")
get_filename_component(_semantic_workspace "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}/../.." ABSOLUTE)
file(GLOB_RECURSE _semantic_sources LIST_DIRECTORIES FALSE
     "${_semantic_workspace}/crates/plan/src/*.rs"
     "${_semantic_workspace}/crates/plan/examples/semantic_identities/*.rs")
list(APPEND _cugeo_geometry_cudf_source_inputs ${_semantic_sources}
     "${_semantic_workspace}/crates/plan/examples/semantic_identities.rs"
     "${_semantic_workspace}/crates/plan/Cargo.toml"
     "${_semantic_workspace}/Cargo.toml" "${_semantic_workspace}/Cargo.lock"
     "${_semantic_workspace}/rust-toolchain.toml")
list(FILTER _cugeo_geometry_cudf_source_inputs EXCLUDE
     REGEX "/__pycache__/|\\.py[co]$|/(\\.git|\\.hg|\\.svn)(/|$)")
list(SORT _cugeo_geometry_cudf_source_inputs)
if(NOT CMAKE_SCRIPT_MODE_FILE)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               ${_cugeo_geometry_cudf_source_inputs})
endif()
set(_cugeo_geometry_cudf_source_material "")
list(LENGTH _cugeo_geometry_cudf_source_inputs CUGEO_GEOMETRY_CUDF_SOURCE_FILE_COUNT)
set(_cugeo_geometry_cudf_source_material
    "spatial-cudf/file-tree\nfile-count=${CUGEO_GEOMETRY_CUDF_SOURCE_FILE_COUNT}\n")
foreach(_source IN LISTS _cugeo_geometry_cudf_source_inputs)
  if(IS_SYMLINK "${_source}")
    message(FATAL_ERROR "source closure contains symlink: ${_source}")
  endif()
  file(SHA256 "${_source}" _source_sha256)
  file(RELATIVE_PATH _source_relative "${_CUGEO_GEOMETRY_CUDF_SOURCE_ROOT}" "${_source}")
  string(HEX "${_source_relative}" _source_relative_hex)
  string(TOLOWER "${_source_relative_hex}" _source_relative_hex)
  string(APPEND _cugeo_geometry_cudf_source_material
         "file=${_source_relative_hex}:${_source_sha256}\n")
endforeach()
string(SHA256 CUGEO_GEOMETRY_CUDF_SOURCE_TREE_SHA256 "${_cugeo_geometry_cudf_source_material}")

if(CMAKE_SCRIPT_MODE_FILE)
  set(_cugeo_geometry_cudf_source_closure_stamp "${_CUGEO_GEOMETRY_CUDF_SOURCE_CLOSURE_STAMP}")
else()
  set(_cugeo_geometry_cudf_source_closure_stamp "${CMAKE_CURRENT_BINARY_DIR}/source-closure.sha256")
endif()
if(_cugeo_geometry_cudf_source_closure_stamp)
  if(EXISTS "${_cugeo_geometry_cudf_source_closure_stamp}")
    file(READ "${_cugeo_geometry_cudf_source_closure_stamp}" _cugeo_geometry_cudf_source_closure_previous)
  endif()
  if(NOT _cugeo_geometry_cudf_source_closure_previous STREQUAL "${CUGEO_GEOMETRY_CUDF_SOURCE_TREE_SHA256}\n")
    file(WRITE "${_cugeo_geometry_cudf_source_closure_stamp}" "${CUGEO_GEOMETRY_CUDF_SOURCE_TREE_SHA256}\n")
  endif()
endif()

if(NOT CMAKE_SCRIPT_MODE_FILE)
  # Ninja refreshes generated configure inputs before deciding whether CMake must rerun.
  set(_cugeo_geometry_cudf_source_closure_force "${CMAKE_CURRENT_BINARY_DIR}/source-closure-force")
  add_custom_target(cugeo_geometry_cudf_source_closure_refresh_force
    COMMAND "${CMAKE_COMMAND}" -E touch "${_cugeo_geometry_cudf_source_closure_force}"
    BYPRODUCTS "${_cugeo_geometry_cudf_source_closure_force}" VERBATIM)
  add_custom_command(OUTPUT "${_cugeo_geometry_cudf_source_closure_stamp}"
    COMMAND "${CMAKE_COMMAND}"
            "-D_CUGEO_GEOMETRY_CUDF_SOURCE_CLOSURE_STAMP=${_cugeo_geometry_cudf_source_closure_stamp}"
            -P "${CMAKE_CURRENT_LIST_FILE}"
    DEPENDS "${_cugeo_geometry_cudf_source_closure_force}" VERBATIM)
  add_custom_target(cugeo_geometry_cudf_source_closure_refresh
    DEPENDS "${_cugeo_geometry_cudf_source_closure_stamp}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               "${_cugeo_geometry_cudf_source_closure_stamp}")
endif()
