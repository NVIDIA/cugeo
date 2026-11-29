# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Sets <output> to the CUDA toolkit's target directory under <CUDA root>/targets
# for the host's processor: x86_64-linux on x86_64, sbsa-linux on aarch64.
# Fails on any other processor. Usable in script mode.
function(cugeo_geometry_cudf_cuda_target_dir output)
  cmake_host_system_information(RESULT _processor QUERY OS_PLATFORM)
  if(_processor STREQUAL "x86_64")
    set(${output} "x86_64-linux" PARENT_SCOPE)
  elseif(_processor STREQUAL "aarch64")
    set(${output} "sbsa-linux" PARENT_SCOPE)
  else()
    message(FATAL_ERROR "cugeo-geometry-cudf builds on x86_64 and aarch64 hosts, not ${_processor}")
  endif()
endfunction()

function(_cugeo_geometry_cudf_json output json label)
  string(JSON _value ERROR_VARIABLE _error GET "${json}" ${ARGN})
  if(_error)
    message(FATAL_ERROR "trusted Phase-0 manifest has invalid ${label}: ${_error}")
  endif()
  set(${output} "${_value}" PARENT_SCOPE)
endfunction()

function(_cugeo_geometry_cudf_equal actual expected label)
  if(NOT "${actual}" STREQUAL "${expected}")
    message(FATAL_ERROR
      "trusted Phase-0 ${label} mismatch: expected '${expected}', got '${actual}'")
  endif()
endfunction()

function(_cugeo_geometry_cudf_version_in_range value minimum maximum_exclusive output)
  if(value VERSION_LESS minimum OR NOT value VERSION_LESS maximum_exclusive)
    set(${output} FALSE PARENT_SCOPE)
  else()
    set(${output} TRUE PARENT_SCOPE)
  endif()
endfunction()

function(_cugeo_geometry_cudf_require_version_range value minimum maximum_exclusive label)
  _cugeo_geometry_cudf_version_in_range("${value}" "${minimum}" "${maximum_exclusive}" _supported)
  if(NOT _supported)
    message(FATAL_ERROR
      "${label} ${value} is unsupported; expected >=${minimum} and <${maximum_exclusive}")
  endif()
endfunction()

function(_cugeo_geometry_cudf_reject_development_path path label)
  if(NOT path)
    return()
  endif()
  if("${path}" MATCHES "^\\$<")
    message(FATAL_ERROR "${label} contains an unresolved generator expression: ${path}")
  endif()
  get_filename_component(_real "${path}" REALPATH BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  cmake_path(IS_PREFIX _CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT "${_real}" NORMALIZE _forbidden)
  if(_forbidden)
    message(FATAL_ERROR
      "${label} resolves under the forbidden adjacent cuDF development checkout "
      "'${_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT}': ${_real}")
  endif()
endfunction()

function(_cugeo_geometry_cudf_verify_declared_digest path expected label)
  if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "trusted Phase-0 ${label} is missing or is not a file: ${path}")
  endif()
  _cugeo_geometry_cudf_reject_development_path("${path}" "trusted Phase-0 ${label}")
  file(SHA256 "${path}" _actual)
  if(NOT _actual STREQUAL expected)
    message(FATAL_ERROR
      "trusted Phase-0 ${label} digest mismatch: expected ${expected}, got ${_actual}")
  endif()
endfunction()

function(_cugeo_geometry_cudf_verify_manifest_schema path kind)
  if(NOT Python3_EXECUTABLE OR NOT EXISTS "${Python3_EXECUTABLE}" OR
     NOT EXISTS "${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}")
    message(FATAL_ERROR "candidate manifest schema verifier is missing")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}"
            verify-schema --manifest "${path}" --kind "${kind}"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  if(NOT _status EQUAL 0 OR _stdout)
    message(FATAL_ERROR "candidate ${kind} schema identity rejected: ${_stdout}${_stderr}")
  endif()
endfunction()

function(_cugeo_geometry_cudf_verify_candidate_source_manifest path)
  if(NOT Python3_EXECUTABLE OR NOT EXISTS "${Python3_EXECUTABLE}")
    message(FATAL_ERROR
      "Python3_EXECUTABLE is required for candidate source-manifest replay")
  endif()
  if(NOT CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER OR
     NOT EXISTS "${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}")
    message(FATAL_ERROR "candidate source-inventory verifier is missing")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}"
            verify --manifest "${path}"
            --velox-manifest "${CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST}"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  if(NOT _status EQUAL 0)
    message(FATAL_ERROR
      "trusted Phase-0 candidate source manifest replay failed:\n"
      "${_stdout}${_stderr}")
  endif()
  string(JSON _source_root ERROR_VARIABLE _source_root_error GET
         "${_stdout}" source_root)
  if(_source_root_error)
    message(FATAL_ERROR
      "candidate source-manifest verifier returned invalid output: ${_stdout}")
  endif()
  _cugeo_geometry_cudf_reject_development_path(
    "${_source_root}" "trusted Phase-0 candidate source root")
endfunction()

# Resolves ID records through the current patch set, or ordered names through
# the selected Velox authority and prepared identity. Returns checked records
# in CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES; a missing or changed input is fatal.
function(_cugeo_geometry_cudf_verify_applied_patches manifest)
  if(NOT Python3_EXECUTABLE OR NOT EXISTS "${Python3_EXECUTABLE}")
    message(FATAL_ERROR "Python3_EXECUTABLE is required to resolve applied patches")
  endif()
  if(NOT CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER OR
     NOT EXISTS "${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}")
    message(FATAL_ERROR "candidate source-inventory verifier is missing")
  endif()
  if(NOT CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY OR NOT IS_DIRECTORY "${CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY}")
    message(FATAL_ERROR "CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY must name the source tree's patch set")
  endif()
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}"
            resolve-patches --manifest "${manifest}"
            --patch-dir "${CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY}"
            --velox-manifest "${CUGEO_GEOMETRY_CUDF_VELOX_PATCH_MANIFEST}"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  if(NOT _status EQUAL 0)
    message(FATAL_ERROR "candidate patch verification failed:\n${_stdout}${_stderr}")
  endif()
  string(JSON _count ERROR_VARIABLE _error LENGTH "${_stdout}" patches)
  if(_error)
    message(FATAL_ERROR "applied-patch resolver returned invalid output: ${_stdout}")
  endif()
  if(_count GREATER 0)
    math(EXPR _last "${_count} - 1")
    foreach(_index RANGE 0 ${_last})
      string(JSON _id ERROR_VARIABLE _named GET "${_stdout}" patches ${_index} id)
      if(_named)
        string(JSON _id GET "${_stdout}" patches ${_index} name)
      endif()
      string(JSON _file GET "${_stdout}" patches ${_index} file)
      message(STATUS "cugeo-geometry-cudf: applied patch ${_id}: ${_file}")
    endforeach()
  endif()
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_PATCHES "${_stdout}" PARENT_SCOPE)
endfunction()

function(_cugeo_geometry_cudf_trusted_file_hash path output)
  get_filename_component(_absolute "${path}" ABSOLUTE)
  set(_found FALSE)
  foreach(_domain IN ITEMS candidate runtime spatial)
    if(_domain STREQUAL "candidate")
      set(_root "${_CUGEO_GEOMETRY_CUDF_CANDIDATE_ROOT}")
    elseif(_domain STREQUAL "runtime")
      set(_root "${_CUGEO_GEOMETRY_CUDF_RUNTIME_ROOT}")
    else()
      set(_root "${_CUGEO_GEOMETRY_CUDF_SPATIAL_ROOT}")
    endif()
    cmake_path(IS_PREFIX _root "${_absolute}" NORMALIZE _inside)
    if(_inside)
      file(RELATIVE_PATH _relative "${_root}" "${_absolute}")
      if(_domain STREQUAL "candidate")
        string(JSON _sha ERROR_VARIABLE _error GET "${_CUGEO_GEOMETRY_CUDF_PHASE0_JSON}"
               build_and_install candidate_install files "${_relative}")
      elseif(_domain STREQUAL "runtime")
        string(JSON _sha ERROR_VARIABLE _error GET "${_CUGEO_GEOMETRY_CUDF_PHASE0_JSON}"
               dependencies runtime_and_transitive installed_prefix files "${_relative}")
      else()
        string(JSON _sha ERROR_VARIABLE _error GET "${_CUGEO_GEOMETRY_CUDF_PHASE0_JSON}"
               cugeo_geometry_cuda_sdk files "${_relative}")
      endif()
      if(_error)
        message(FATAL_ERROR
          "resolved file '${_absolute}' is under trusted ${_domain} root but absent "
          "from the frozen Phase-0 file manifest")
      endif()
      set(_found TRUE)
      break()
    endif()
  endforeach()
  if(NOT _found)
    message(FATAL_ERROR "resolved file is outside every trusted Phase-0 root: ${_absolute}")
  endif()
  set(${output} "${_sha}" PARENT_SCOPE)
endfunction()

function(_cugeo_geometry_cudf_verify_trusted_file path label)
  if(NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "${label} is missing or is not a file: ${path}")
  endif()
  _cugeo_geometry_cudf_reject_development_path("${path}" "${label}")
  _cugeo_geometry_cudf_trusted_file_hash("${path}" _expected)
  file(SHA256 "${path}" _actual)
  if(NOT _actual STREQUAL _expected)
    message(FATAL_ERROR
      "${label} differs from the frozen Phase-0 manifest: expected ${_expected}, got ${_actual}")
  endif()
endfunction()

function(_cugeo_geometry_cudf_verify_target_locations target expected_path)
  get_target_property(_configs "${target}" IMPORTED_CONFIGURATIONS)
  if(NOT _configs OR _configs MATCHES "-NOTFOUND$")
    get_target_property(_location "${target}" IMPORTED_LOCATION)
    if(NOT _location OR _location MATCHES "-NOTFOUND$")
      get_target_property(_location "${target}" IMPORTED_IMPLIB)
    endif()
    if(NOT _location OR _location MATCHES "-NOTFOUND$")
      get_target_property(_interface_files "${target}" INTERFACE_LINK_LIBRARIES)
      set(_locations "")
      foreach(_interface_file IN LISTS _interface_files)
        if(IS_ABSOLUTE "${_interface_file}" AND EXISTS "${_interface_file}" AND
           NOT IS_DIRECTORY "${_interface_file}")
          list(APPEND _locations "${_interface_file}")
        endif()
      endforeach()
      if(NOT _locations)
        message(FATAL_ERROR
          "required library target ${target} has no verifiable imported location")
      endif()
    else()
      set(_locations "${_location}")
    endif()
  else()
    set(_locations "")
    foreach(_config IN LISTS _configs)
      string(TOUPPER "${_config}" _upper)
      get_target_property(_location "${target}" "IMPORTED_LOCATION_${_upper}")
      get_target_property(_implib "${target}" "IMPORTED_IMPLIB_${_upper}")
      if(_location AND NOT _location MATCHES "-NOTFOUND$")
        list(APPEND _locations "${_location}")
      endif()
      if(_implib AND NOT _implib MATCHES "-NOTFOUND$")
        list(APPEND _locations "${_implib}")
      endif()
      if((NOT _location OR _location MATCHES "-NOTFOUND$") AND
         (NOT _implib OR _implib MATCHES "-NOTFOUND$"))
        message(FATAL_ERROR
          "required library target ${target} has no location for imported config ${_config}")
      endif()
    endforeach()
  endif()
  set(_matched_expected FALSE)
  if(expected_path)
    get_filename_component(_expected_real "${expected_path}" REALPATH)
  endif()
  foreach(_location IN LISTS _locations)
    _cugeo_geometry_cudf_verify_trusted_file("${_location}" "${target} imported library")
    if(expected_path)
      get_filename_component(_location_real "${_location}" REALPATH)
      if(_location_real STREQUAL _expected_real)
        set(_matched_expected TRUE)
      endif()
    endif()
  endforeach()
  if(expected_path AND NOT _matched_expected)
    message(FATAL_ERROR
      "${target} imported locations do not contain the declared Phase-0 artifact "
      "${expected_path}: ${_locations}")
  endif()
endfunction()

function(_cugeo_geometry_cudf_verify_target_paths target)
  get_target_property(_includes "${target}" INTERFACE_INCLUDE_DIRECTORIES)
  if(NOT _includes OR _includes MATCHES "-NOTFOUND$")
    message(FATAL_ERROR "required target ${target} has no verifiable include directory")
  endif()
  foreach(_include IN LISTS _includes)
    _cugeo_geometry_cudf_reject_development_path("${_include}" "${target} include directory")
    get_filename_component(_include_abs "${_include}" ABSOLUTE)
    set(_trusted FALSE)
    foreach(_root IN LISTS _CUGEO_GEOMETRY_CUDF_VERIFIED_INCLUDE_ROOTS)
      cmake_path(IS_PREFIX _root "${_include_abs}" NORMALIZE _inside)
      if(_inside)
        set(_trusted TRUE)
        break()
      endif()
    endforeach()
    if(NOT _trusted)
      message(FATAL_ERROR
        "${target} include directory is outside the frozen Phase-0 roots: ${_include_abs}")
    endif()
  endforeach()
  get_target_property(_sources "${target}" INTERFACE_SOURCES)
  if(_sources AND NOT _sources MATCHES "-NOTFOUND$")
    foreach(_source IN LISTS _sources)
      _cugeo_geometry_cudf_reject_development_path("${_source}" "${target} interface source")
      _cugeo_geometry_cudf_verify_trusted_file("${_source}" "${target} interface source")
    endforeach()
  endif()
endfunction()

function(_cugeo_geometry_cudf_require_target_include_prefix target expected_prefix)
  get_target_property(_includes "${target}" INTERFACE_INCLUDE_DIRECTORIES)
  set(_matched FALSE)
  foreach(_include IN LISTS _includes)
    get_filename_component(_include_abs "${_include}" ABSOLUTE)
    cmake_path(IS_PREFIX expected_prefix "${_include_abs}" NORMALIZE _inside)
    if(NOT _inside)
      message(FATAL_ERROR
        "${target} exposes an include directory outside the exact trusted prefix "
        "${expected_prefix}: ${_include_abs}")
    endif()
    set(_matched TRUE)
  endforeach()
  if(NOT _matched)
    message(FATAL_ERROR
      "${target} does not expose the trusted include prefix ${expected_prefix}: ${_includes}")
  endif()
endfunction()

# The realpaths of the include directories holding `marker` among the
# INTERFACE_INCLUDE_DIRECTORIES of `target` (through aliases) and, unless
# `direct`, of every target it links, transitively; deduplicated, in visiting
# order.
function(_cugeo_geometry_cudf_cccl_header_roots target marker direct out_var)
  set(_pending "${target}")
  set(_seen "")
  set(_roots "")
  list(LENGTH _pending _left)
  while(_left GREATER 0)
    list(POP_FRONT _pending _current)
    list(LENGTH _pending _left)
    if(NOT TARGET "${_current}" OR _current IN_LIST _seen)
      continue()
    endif()
    list(APPEND _seen "${_current}")
    get_target_property(_aliased "${_current}" ALIASED_TARGET)
    if(_aliased)
      list(APPEND _pending "${_aliased}")
      list(LENGTH _pending _left)
      continue()
    endif()
    get_target_property(_includes "${_current}" INTERFACE_INCLUDE_DIRECTORIES)
    foreach(_include IN LISTS _includes)
      if(EXISTS "${_include}/${marker}")
        file(REAL_PATH "${_include}" _real)
        list(APPEND _roots "${_real}")
      endif()
    endforeach()
    if(NOT direct)
      get_target_property(_links "${_current}" INTERFACE_LINK_LIBRARIES)
      if(NOT _links)
        set(_links "")
      endif()
      foreach(_link IN LISTS _links)
        if(_link MATCHES "^\\$<LINK_ONLY:(.+)>$")
          set(_link "${CMAKE_MATCH_1}")
        endif()
        list(APPEND _pending "${_link}")
      endforeach()
      list(LENGTH _pending _left)
    endif()
  endwhile()
  list(REMOVE_DUPLICATES _roots)
  set("${out_var}" "${_roots}" PARENT_SCOPE)
endfunction()

# The one CCCL header root cugeo-geometry-cudf compiles against, in `out_var`.
# CCCL::CUB, CCCL::Thrust and CCCL::libcudacxx, and every target they link,
# must find cub/version.cuh, thrust/version.h and cuda/version only in
# CCCL::libcudacxx's own include root, and CUB_DIR, Thrust_DIR and
# libcudacxx_DIR must be the cub, thrust and libcudacxx package directories
# beside CCCL_DIR. Fails naming the target or package that differs.
function(_cugeo_geometry_cudf_require_one_cccl_root out_var)
  _cugeo_geometry_cudf_cccl_header_roots(CCCL::libcudacxx "cuda/version" TRUE _root)
  list(LENGTH _root _count)
  if(NOT _count EQUAL 1)
    message(FATAL_ERROR "CCCL::libcudacxx exposes ${_count} CCCL header roots: ${_root}")
  endif()
  foreach(_target IN ITEMS CCCL::CUB CCCL::Thrust CCCL::libcudacxx)
    foreach(_marker IN ITEMS cub/version.cuh thrust/version.h cuda/version)
      _cugeo_geometry_cudf_cccl_header_roots("${_target}" "${_marker}" FALSE _found)
      if(NOT _found STREQUAL _root)
        message(FATAL_ERROR
          "CCCL mismatch: ${_target} finds ${_marker} in ${_found}, but CCCL::libcudacxx "
          "is ${_root}. Clear CUB_DIR, Thrust_DIR and libcudacxx_DIR so that "
          "CCCL_DIR=${CCCL_DIR} selects all three.")
      endif()
    endforeach()
  endforeach()
  file(REAL_PATH "${CCCL_DIR}/.." _packages)
  foreach(_package IN ITEMS CUB Thrust libcudacxx)
    string(TOLOWER "${_package}" _name)
    file(REAL_PATH "${${_package}_DIR}" _package_dir)
    file(REAL_PATH "${_packages}/${_name}" _expected_dir)
    if(NOT _package_dir STREQUAL _expected_dir)
      message(FATAL_ERROR
        "CCCL mismatch: ${_package}_DIR is ${${_package}_DIR}, not ${_expected_dir} beside "
        "CCCL_DIR=${CCCL_DIR}")
    endif()
  endforeach()
  set("${out_var}" "${_root}" PARENT_SCOPE)
endfunction()

# Requires that the SDK, RMM, libcudf and cugeo-geometry-cudf compile against one
# CCCL: the root _cugeo_geometry_cudf_require_one_cccl_root selects has the header digest
# the installed SDK records in share/cugeo-geometry-cuda/build-manifest.json
# (build_inputs.cccl_sha256), computed with the SDK's installed
# cugeo_geometry_cuda_cccl_header_digest.
function(_cugeo_geometry_cudf_verify_sdk_cccl spatial_root)
  set(_sdk_manifest "${spatial_root}/share/cugeo-geometry-cuda/build-manifest.json")
  if(NOT EXISTS "${_sdk_manifest}")
    message(FATAL_ERROR "the cugeo-geometry-cuda SDK has no build manifest: ${_sdk_manifest}")
  endif()
  set(_digest_module "${cugeo_geometry_cuda_DIR}/CcclHeaderDigest.cmake")
  if(NOT EXISTS "${_digest_module}")
    message(FATAL_ERROR
      "the cugeo-geometry-cuda SDK at ${spatial_root} installs no ${_digest_module}; reinstall it")
  endif()
  include("${_digest_module}")
  file(READ "${_sdk_manifest}" _sdk_json)
  string(JSON _sdk_cccl_sha ERROR_VARIABLE _error GET "${_sdk_json}" build_inputs cccl_sha256)
  string(JSON _sdk_cccl_root ERROR_VARIABLE _root_error GET "${_sdk_json}" dependency_header_root)
  if(_error OR _root_error)
    message(FATAL_ERROR "the cugeo-geometry-cuda build manifest does not record its CCCL: ${_sdk_manifest}")
  endif()
  _cugeo_geometry_cudf_require_one_cccl_root(_root)
  cugeo_geometry_cuda_cccl_header_digest(_cccl_sha _files _records ROOT "${_root}" PARTS cub thrust cuda nv)
  if(NOT _cccl_sha STREQUAL _sdk_cccl_sha)
    message(FATAL_ERROR
      "CCCL mismatch: the cugeo-geometry-cuda SDK at ${spatial_root} was compiled against CCCL "
      "${_sdk_cccl_sha} (${_sdk_cccl_root}), but cugeo-geometry-cudf resolves CCCL ${_cccl_sha} "
      "(${_root}). Rebuild the SDK with -DCCCL_DIR=${CCCL_DIR}.")
  endif()
endfunction()

function(_cugeo_geometry_cudf_verify_sentinel target relative)
  get_target_property(_includes "${target}" INTERFACE_INCLUDE_DIRECTORIES)
  set(_found "")
  foreach(_include IN LISTS _includes)
    if(EXISTS "${_include}/${relative}")
      set(_found "${_include}/${relative}")
      break()
    endif()
  endforeach()
  if(NOT _found)
    message(FATAL_ERROR "${target} does not expose required trusted header ${relative}")
  endif()
  _cugeo_geometry_cudf_verify_trusted_file("${_found}" "${target} header ${relative}")
endfunction()

# The packages of a prebuilt-package record (prebuilt_package_manifest.py):
# each named once, and each install record it cites (`record`) unchanged and
# naming the same package (name, version, build and archive sha256). With
# `require_lock` (stock mode), the record also names its conda explicit lock,
# whose bytes are unchanged and which holds an entry
# <url>/<name>-<version>-<build>.conda#<sha256> (or .tar.bz2) for every
# package.
function(_cugeo_geometry_cudf_verify_package_record record record_path require_lock)
  set(_refusal "cugeo-geometry-cudf: the package record ${record_path}")
  string(JSON _count ERROR_VARIABLE _error LENGTH "${record}" packages)
  if(_error)
    message(FATAL_ERROR "${_refusal} has invalid packages: ${_error}")
  endif()
  set(_lock "")
  if(require_lock)
    string(JSON _lock_path ERROR_VARIABLE _error GET "${record}" lock path)
    if(_error)
      message(FATAL_ERROR
        "${_refusal} names no lock; CUGEO_GEOMETRY_CUDF_STOCK_CUDF requires a manifest generated "
        "with prebuilt_package_manifest.py --lock")
    endif()
    string(JSON _lock_sha GET "${record}" lock sha256)
    _cugeo_geometry_cudf_verify_declared_digest("${_lock_path}" "${_lock_sha}" "package lock")
    file(READ "${_lock_path}" _lock)
    string(APPEND _lock "\n")
  endif()
  set(_seen "")
  if(_count GREATER 0)
    math(EXPR _last "${_count} - 1")
    foreach(_index RANGE ${_last})
      foreach(_field IN ITEMS name version build sha256)
        string(JSON _${_field} GET "${record}" packages ${_index} ${_field})
      endforeach()
      if(_name IN_LIST _seen)
        message(FATAL_ERROR "${_refusal} lists package ${_name} more than once")
      endif()
      list(APPEND _seen "${_name}")
      string(JSON _meta_path GET "${record}" packages ${_index} record path)
      string(JSON _meta_sha GET "${record}" packages ${_index} record sha256)
      _cugeo_geometry_cudf_verify_declared_digest("${_meta_path}" "${_meta_sha}"
                                    "${_name} install record")
      file(READ "${_meta_path}" _meta)
      foreach(_field IN ITEMS name version build sha256)
        string(JSON _installed ERROR_VARIABLE _error GET "${_meta}" ${_field})
        if(_error OR NOT _installed STREQUAL _${_field})
          message(FATAL_ERROR
            "${_refusal} lists ${_name} ${_version} (${_build}) with ${_field} "
            "'${_${_field}}', but its install record ${_meta_path} says '${_installed}'")
        endif()
      endforeach()
      if(require_lock)
        string(FIND "${_lock}" "/${_name}-${_version}-${_build}.conda#${_sha256}\n" _at)
        if(_at LESS 0)
          string(FIND "${_lock}" "/${_name}-${_version}-${_build}.tar.bz2#${_sha256}\n" _at)
        endif()
        if(_at LESS 0)
          message(FATAL_ERROR
            "${_refusal} lists ${_name} ${_version} (${_build}, archive sha256 ${_sha256}), "
            "which is not an entry of the lock ${_lock_path}")
        endif()
      endif()
    endforeach()
  endif()
endfunction()

# Stock mode with a prebuilt-package manifest: the libcudf library and every
# file under <candidate_root>/include/cudf must equal the bytes the package
# record lists for the libcudf package, which prebuilt_package_manifest.py
# checked against the digests in libcudf's conda install record. Any patch from
# the patch series changes one of them. <library_sha> is the library's digest,
# already verified against the manifest.
function(_cugeo_geometry_cudf_require_published_libcudf record record_path candidate_root library library_sha)
  set(_refusal "cugeo-geometry-cudf: CUGEO_GEOMETRY_CUDF_STOCK_CUDF requires an unpatched libcudf, but")
  string(JSON _count ERROR_VARIABLE _error LENGTH "${record}" packages)
  if(_error)
    message(FATAL_ERROR "trusted Phase-0 package record has invalid packages: ${_error}")
  endif()
  set(_files "")
  if(_count GREATER 0)
    math(EXPR _last "${_count} - 1")
    foreach(_index RANGE ${_last})
      string(JSON _name GET "${record}" packages ${_index} name)
      if(_name STREQUAL "libcudf")
        string(JSON _files ERROR_VARIABLE _error GET "${record}" packages ${_index} files)
      endif()
    endforeach()
  endif()
  if(_files STREQUAL "" OR _files STREQUAL "{}")
    message(FATAL_ERROR
      "${_refusal} the package record ${record_path} lists no libcudf files checked "
      "against a conda package record")
  endif()
  file(GLOB_RECURSE _headers LIST_DIRECTORIES FALSE "${candidate_root}/include/cudf/*")
  foreach(_file IN LISTS _headers ITEMS "${library}")
    file(RELATIVE_PATH _relative "${candidate_root}" "${_file}")
    string(JSON _published ERROR_VARIABLE _error GET "${_files}" "${_relative}")
    if(_error)
      message(FATAL_ERROR
        "${_refusal} ${_file} is not a file of the published libcudf package")
    endif()
    if(_file STREQUAL library)
      set(_sha "${library_sha}")
    else()
      file(SHA256 "${_file}" _sha)
    endif()
    if(NOT _sha STREQUAL _published)
      message(FATAL_ERROR
        "${_refusal} ${_file} differs from the published libcudf package")
    endif()
  endforeach()
endfunction()

# The CCCL or CUDA provenance of a prebuilt-package record
# (prebuilt_package_manifest.py): `component` names, under `provenance`, the
# files configure builds with and the recorded package that published each.
# Every named file under `root` must still have the digest that package's
# `files` lists, and every root-relative real path in `required` (the files
# configure resolved) must be named. Sets `out_var` to a JSON array of the
# publishing packages' name, version, build and archive sha256.
function(_cugeo_geometry_cudf_verify_provenance record record_path root component required out_var)
  set(_refusal "cugeo-geometry-cudf: the ${component} provenance of ${record_path}")
  string(JSON _files ERROR_VARIABLE _error GET "${record}" provenance ${component} files)
  if(_error OR _files STREQUAL "{}")
    message(FATAL_ERROR
      "${_refusal} names no files; regenerate the manifest with "
      "tools/native/prebuilt_package_manifest.py")
  endif()
  string(JSON _package_count LENGTH "${record}" packages)
  set(_packages "{}")
  if(_package_count GREATER 0)
    math(EXPR _last_package "${_package_count} - 1")
    foreach(_index RANGE ${_last_package})
      string(JSON _name GET "${record}" packages ${_index} name)
      string(JSON _entry GET "${record}" packages ${_index})
      string(JSON _listed ERROR_VARIABLE _absent GET "${_packages}" "${_name}")
      if(NOT _absent)
        message(FATAL_ERROR "${_refusal} cites a record that lists package ${_name} more than once")
      endif()
      string(JSON _packages SET "${_packages}" "${_name}" "${_entry}")
    endforeach()
  endif()
  string(JSON _count LENGTH "${_files}")
  math(EXPR _last "${_count} - 1")
  set(_named "")
  set(_owners "")
  foreach(_index RANGE ${_last})
    string(JSON _path MEMBER "${_files}" ${_index})
    string(JSON _package GET "${_files}" "${_path}")
    string(JSON _published ERROR_VARIABLE _error GET "${_packages}" "${_package}" files "${_path}")
    if(_error)
      message(FATAL_ERROR
        "${_refusal} names ${_path} from ${_package}, which the record does not list "
        "as a file of that package")
    endif()
    if(NOT EXISTS "${root}/${_path}")
      message(FATAL_ERROR "${_refusal} names ${root}/${_path}, which is missing")
    endif()
    file(SHA256 "${root}/${_path}" _actual)
    if(NOT _actual STREQUAL _published)
      message(FATAL_ERROR
        "${_refusal}: ${root}/${_path} differs from the published ${_package} package")
    endif()
    list(APPEND _named "${_path}")
    if(NOT _package IN_LIST _owners)
      list(APPEND _owners "${_package}")
    endif()
  endforeach()
  foreach(_path IN LISTS required)
    if(NOT _path IN_LIST _named)
      message(FATAL_ERROR
        "${_refusal} does not name ${root}/${_path}, which configure resolved")
    endif()
  endforeach()
  set(_json "[]")
  set(_described "")
  foreach(_package IN LISTS _owners)
    set(_object "{}")
    foreach(_field IN ITEMS name version build sha256)
      string(JSON _value GET "${_packages}" "${_package}" ${_field})
      string(JSON _object SET "${_object}" ${_field} "\"${_value}\"")
      set(_${_field} "${_value}")
    endforeach()
    string(JSON _length LENGTH "${_json}")
    string(JSON _json SET "${_json}" ${_length} "${_object}")
    list(APPEND _described "${_name} ${_version} (${_build})")
  endforeach()
  list(JOIN _described ", " _described)
  string(TOUPPER "${component}" _label)
  message(STATUS "cugeo-geometry-cudf: ${_label} published by ${_described}")
  set(${out_var} "${_json}" PARENT_SCOPE)
endfunction()

# The real path of `path` relative to `root`, in `out_var`.
function(_cugeo_geometry_cudf_root_relative_real out_var root path)
  file(REAL_PATH "${path}" _real)
  file(REAL_PATH "${root}" _root)
  file(RELATIVE_PATH _relative "${_root}" "${_real}")
  set(${out_var} "${_relative}" PARENT_SCOPE)
endfunction()

function(cugeo_geometry_cudf_verify_native_dependencies)
  if(NOT CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST OR
     NOT EXISTS "${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}")
    message(FATAL_ERROR
      "CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST must name the dependency manifest")
  endif()
  _cugeo_geometry_cudf_verify_manifest_schema("${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}" phase0)
  file(SHA256 "${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}" _manifest_sha)
  file(READ "${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}" _manifest)
  _cugeo_geometry_cudf_json(_kind "${_manifest}" kind kind)
  _cugeo_geometry_cudf_json(_status "${_manifest}" phase0_status phase0_status)
  _cugeo_geometry_cudf_json(_candidate_sha "${_manifest}" candidate.library_sha256
              candidate library_sha256)
  _cugeo_geometry_cudf_equal("${_kind}" "spatial-cudf-phase0-candidate-manifest" kind)
  _cugeo_geometry_cudf_equal("${_status}" "complete" phase0_status)
  if(CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN STREQUAL "prebuilt-package")
    # The package record names the installed packages, their archive digests
    # and the libcudf/RMM/CCCL/CUDA versions the install must resolve to.
    _cugeo_geometry_cudf_json(_record_sha "${_manifest}" candidate.package_record_sha256
                candidate package_record_sha256)
    _cugeo_geometry_cudf_json(_record_path "${_manifest}" "candidate package record path"
                sources_and_patches package_record path)
    _cugeo_geometry_cudf_json(_record_declared_sha "${_manifest}" "candidate package record sha256"
                sources_and_patches package_record sha256)
    _cugeo_geometry_cudf_equal("${_record_declared_sha}" "${_record_sha}"
                 "candidate package record")
    _cugeo_geometry_cudf_verify_declared_digest("${_record_path}" "${_record_sha}"
                                  "candidate package record")
    _cugeo_geometry_cudf_verify_manifest_schema("${_record_path}" package)
    file(READ "${_record_path}" _package_record)
    _cugeo_geometry_cudf_verify_package_record("${_package_record}" "${_record_path}"
                                 "${CUGEO_GEOMETRY_CUDF_STOCK_CUDF}")
    foreach(_component IN ITEMS libcudf rmm cccl cuda)
      _cugeo_geometry_cudf_json(_declared_${_component}_version "${_package_record}"
                  "package record ${_component} version" versions ${_component})
    endforeach()
  else()
    _cugeo_geometry_cudf_json(_source_sha "${_manifest}" candidate.source_manifest_sha256
                candidate source_manifest_sha256)
    _cugeo_geometry_cudf_json(_source_manifest_path "${_manifest}" "candidate source manifest path"
                sources_and_patches candidate path)
    _cugeo_geometry_cudf_json(_source_manifest_sha "${_manifest}" "candidate source manifest sha256"
                sources_and_patches candidate sha256)
    _cugeo_geometry_cudf_equal("${_source_manifest_sha}" "${_source_sha}"
                 "candidate source manifest record")
    _cugeo_geometry_cudf_verify_declared_digest("${_source_manifest_path}" "${_source_sha}"
                                  "candidate source manifest")
    _cugeo_geometry_cudf_verify_candidate_source_manifest("${_source_manifest_path}")
  endif()
  _cugeo_geometry_cudf_json(_candidate_library_path "${_manifest}" "candidate library path"
              build_and_install candidate_library path)
  _cugeo_geometry_cudf_json(_candidate_library_sha "${_manifest}" "candidate library sha256"
              build_and_install candidate_library sha256)
  _cugeo_geometry_cudf_equal("${_candidate_library_sha}" "${_candidate_sha}"
               "candidate library record")
  _cugeo_geometry_cudf_verify_declared_digest("${_candidate_library_path}" "${_candidate_sha}"
                                "candidate library")

  _cugeo_geometry_cudf_json(_candidate_root "${_manifest}" candidate_install.root
              build_and_install candidate_install root)
  if(CUGEO_GEOMETRY_CUDF_STOCK_CUDF AND CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN STREQUAL "prebuilt-package")
    _cugeo_geometry_cudf_require_published_libcudf("${_package_record}" "${_record_path}"
                                     "${_candidate_root}" "${_candidate_library_path}"
                                     "${_candidate_sha}")
  endif()
  _cugeo_geometry_cudf_json(_runtime_root "${_manifest}" "runtime installed_prefix root"
              dependencies runtime_and_transitive installed_prefix root)
  # The selected CUGEO_GEOMETRY_CUDA_PREFIX: the build identity records the SDK's
  # hashes, and its ABI and capabilities are checked, not pinned.
  get_filename_component(_spatial_root "${CUGEO_GEOMETRY_CUDA_PREFIX}" ABSOLUTE)
  set(_CUGEO_GEOMETRY_CUDF_PHASE0_JSON "${_manifest}")
  set(_CUGEO_GEOMETRY_CUDF_CANDIDATE_ROOT "${_candidate_root}")
  set(_CUGEO_GEOMETRY_CUDF_RUNTIME_ROOT "${_runtime_root}")
  set(_CUGEO_GEOMETRY_CUDF_SPATIAL_ROOT "${_spatial_root}")
  foreach(_root_name IN ITEMS CANDIDATE RUNTIME SPATIAL)
    set(_root "${_CUGEO_GEOMETRY_CUDF_${_root_name}_ROOT}")
    if(NOT IS_DIRECTORY "${_root}")
      message(FATAL_ERROR "trusted Phase-0 ${_root_name} root is missing: ${_root}")
    endif()
    _cugeo_geometry_cudf_reject_development_path("${_root}" "trusted Phase-0 ${_root_name} root")
  endforeach()
  file(GLOB _cuda_target_include_roots LIST_DIRECTORIES TRUE
       "${_runtime_root}/targets/*/include")
  set(_CUGEO_GEOMETRY_CUDF_VERIFIED_INCLUDE_ROOTS
      "${_candidate_root}/include"
      "${_runtime_root}/include"
      ${_cuda_target_include_roots}
      "${_spatial_root}/include")

  _cugeo_geometry_cudf_json(_runtime_lock_path "${_manifest}" "runtime lock path"
              dependencies runtime_and_transitive lock path)
  _cugeo_geometry_cudf_json(_runtime_lock_sha "${_manifest}" "runtime lock sha256"
              dependencies runtime_and_transitive lock sha256)
  _cugeo_geometry_cudf_json(_runtime_install_path "${_manifest}" "runtime installation path"
              dependencies runtime_and_transitive installation path)
  _cugeo_geometry_cudf_json(_runtime_install_sha "${_manifest}" "runtime installation sha256"
              dependencies runtime_and_transitive installation sha256)
  _cugeo_geometry_cudf_verify_declared_digest("${_runtime_lock_path}" "${_runtime_lock_sha}"
                                "runtime lock")
  _cugeo_geometry_cudf_verify_declared_digest("${_runtime_install_path}" "${_runtime_install_sha}"
                                "runtime installation")
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER}"
            verify-origins --runtime-lock "${_runtime_lock_path}"
            --phase0-manifest "${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}"
    RESULT_VARIABLE _origins_status OUTPUT_VARIABLE _origins_stdout ERROR_VARIABLE _origins_stderr)
  if(NOT _origins_status EQUAL 0 OR _origins_stdout)
    message(FATAL_ERROR "runtime source origins rejected: ${_origins_stdout}${_origins_stderr}")
  endif()
  _cugeo_geometry_cudf_json(_rmm_library_path "${_manifest}" "selected RMM path"
              toolchain selected_artifacts rmm path)
  _cugeo_geometry_cudf_json(_rmm_library_sha "${_manifest}" "selected RMM sha256"
              toolchain selected_artifacts rmm sha256)
  _cugeo_geometry_cudf_verify_declared_digest("${_rmm_library_path}" "${_rmm_library_sha}"
                                "selected RMM artifact")
  _cugeo_geometry_cudf_json(_cuda_compiler_path "${_manifest}" "selected CUDA compiler path"
              toolchain selected_artifacts cuda_compiler path)
  _cugeo_geometry_cudf_json(_cuda_compiler_sha "${_manifest}" "selected CUDA compiler sha256"
              toolchain selected_artifacts cuda_compiler sha256)
  _cugeo_geometry_cudf_equal("${CMAKE_CUDA_COMPILER}" "${_cuda_compiler_path}"
               "selected CUDA compiler path")
  _cugeo_geometry_cudf_verify_declared_digest("${_cuda_compiler_path}" "${_cuda_compiler_sha}"
                                "selected CUDA compiler")
  _cugeo_geometry_cudf_json(_cxx_compiler_path "${_manifest}" "selected C++ compiler path"
              toolchain selected_artifacts cxx_compiler path)
  _cugeo_geometry_cudf_json(_cxx_compiler_sha "${_manifest}" "selected C++ compiler sha256"
              toolchain selected_artifacts cxx_compiler sha256)
  get_filename_component(_cuda_host_real "${CMAKE_CUDA_HOST_COMPILER}" REALPATH)
  get_filename_component(_selected_cxx_real "${_cxx_compiler_path}" REALPATH)
  _cugeo_geometry_cudf_equal("${_cuda_host_real}" "${_selected_cxx_real}"
               "selected CUDA host compiler path")
  _cugeo_geometry_cudf_verify_declared_digest("${_cuda_host_real}" "${_cxx_compiler_sha}"
                                "selected CUDA host compiler")
  if(NOT CMAKE_CUDA_HOST_COMPILER_ID STREQUAL CMAKE_CXX_COMPILER_ID OR
     NOT CMAKE_CUDA_HOST_COMPILER_VERSION STREQUAL CMAKE_CXX_COMPILER_VERSION)
    message(FATAL_ERROR
      "nvcc reports CUDA host ${CMAKE_CUDA_HOST_COMPILER_ID} "
      "${CMAKE_CUDA_HOST_COMPILER_VERSION}, but the selected C++ compiler is "
      "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
  endif()

  _cugeo_geometry_cudf_verify_applied_patches("${CUGEO_GEOMETRY_CUDF_PHASE0_CANDIDATE_MANIFEST}")

  if(NOT CUGEO_GEOMETRY_CUDA_PREFIX)
    message(FATAL_ERROR "CUGEO_GEOMETRY_CUDA_PREFIX must select the retained Phase-0 SDK")
  endif()
  find_package(CUDAToolkit ${CUGEO_GEOMETRY_CUDF_CUDA_VERSION_MIN} REQUIRED)
  find_package(cudf CONFIG REQUIRED)
  find_package(rmm CONFIG REQUIRED)
  find_package(CCCL CONFIG REQUIRED)
  find_package(cugeo_geometry_cuda CONFIG REQUIRED
               COMPONENTS ${CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_CAPABILITIES}
                          ${CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_TEST_COMPONENTS}
               PATHS "${CUGEO_GEOMETRY_CUDA_PREFIX}" NO_DEFAULT_PATH)
  _cugeo_geometry_cudf_require_version_range("${CUDAToolkit_VERSION}"
    "${CUGEO_GEOMETRY_CUDF_CUDA_VERSION_MIN}" "${CUGEO_GEOMETRY_CUDF_CUDA_VERSION_MAX_EXCLUSIVE}"
    "CUDA Toolkit")
  _cugeo_geometry_cudf_require_version_range("${cudf_VERSION}"
    "${CUGEO_GEOMETRY_CUDF_LIBCUDF_VERSION_MIN}" "${CUGEO_GEOMETRY_CUDF_LIBCUDF_VERSION_MAX_EXCLUSIVE}"
    "libcudf")
  _cugeo_geometry_cudf_require_version_range("${rmm_VERSION}"
    "${CUGEO_GEOMETRY_CUDF_RMM_VERSION_MIN}" "${CUGEO_GEOMETRY_CUDF_RMM_VERSION_MAX_EXCLUSIVE}"
    "RMM")
  _cugeo_geometry_cudf_require_version_range("${CCCL_VERSION}"
    "${CUGEO_GEOMETRY_CUDF_CCCL_VERSION_MIN}" "${CUGEO_GEOMETRY_CUDF_CCCL_VERSION_MAX_EXCLUSIVE}"
    "CCCL")
  _cugeo_geometry_cudf_require_version_range("${cugeo_geometry_cuda_VERSION}"
    "${CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_VERSION_MIN}"
    "${CUGEO_GEOMETRY_CUDF_CUGEO_GEOMETRY_CUDA_VERSION_MAX_EXCLUSIVE}" "cugeo-geometry-cuda")
  if(CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN STREQUAL "prebuilt-package")
    _cugeo_geometry_cudf_equal("${cudf_VERSION}" "${_declared_libcudf_version}" "libcudf version")
    _cugeo_geometry_cudf_equal("${rmm_VERSION}" "${_declared_rmm_version}" "RMM version")
    _cugeo_geometry_cudf_equal("${CCCL_VERSION}" "${_declared_cccl_version}" "CCCL version")
    _cugeo_geometry_cudf_equal("${CUDAToolkit_VERSION}" "${_declared_cuda_version}"
                 "CUDA Toolkit version")
  endif()
  string(REGEX MATCH "^[0-9]+\\.[0-9]+" _cudf_series "${cudf_VERSION}")
  string(REGEX MATCH "^[0-9]+\\.[0-9]+" _rmm_series "${rmm_VERSION}")
  if(NOT "${_cudf_series}" STREQUAL "${_rmm_series}")
    message(FATAL_ERROR
      "libcudf ${cudf_VERSION} and RMM ${rmm_VERSION} must use the same release series")
  endif()

  _cugeo_geometry_cudf_equal("${cudf_DIR}" "${_candidate_root}/lib/cmake/cudf"
               "resolved cudf package directory")
  _cugeo_geometry_cudf_equal("${rmm_DIR}" "${_runtime_root}/lib/cmake/rmm"
               "resolved RMM package directory")
  get_filename_component(_cccl_dir_absolute "${CCCL_DIR}" ABSOLUTE)
  cmake_path(IS_PREFIX _runtime_root "${_cccl_dir_absolute}" NORMALIZE _cccl_in_runtime)
  if(NOT _cccl_in_runtime)
    message(FATAL_ERROR
      "resolved CCCL package directory is outside the verified runtime root: ${CCCL_DIR}")
  endif()
  _cugeo_geometry_cudf_equal("${CUDAToolkit_ROOT}" "${_runtime_root}"
               "resolved CUDA Toolkit root")
  _cugeo_geometry_cudf_equal("${CMAKE_CUDA_COMPILER}" "${_runtime_root}/bin/nvcc"
               "resolved CUDA compiler")
  _cugeo_geometry_cudf_equal("${cugeo_geometry_cuda_DIR}" "${_spatial_root}/lib/cmake/cugeo_geometry_cuda"
               "resolved cugeo-geometry-cuda package directory")
  _cugeo_geometry_cudf_verify_trusted_file("${CCCL_DIR}/cccl-config.cmake"
                             "CCCL package config")
  _cugeo_geometry_cudf_verify_trusted_file("${CCCL_DIR}/cccl-config-version.cmake"
                             "CCCL package version config")

  foreach(_target IN ITEMS cudf::cudf rmm::rmm CCCL::CCCL CCCL::libcudacxx
                           cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart)
    if(NOT TARGET "${_target}")
      message(FATAL_ERROR "required native target is missing: ${_target}")
    endif()
  endforeach()
  foreach(_target IN ITEMS cudf::cudf rmm::rmm CCCL::libcudacxx
                           cugeo::geometry_cuda CUDA::cuda_driver CUDA::cudart)
    _cugeo_geometry_cudf_verify_target_paths("${_target}")
  endforeach()
  _cugeo_geometry_cudf_require_target_include_prefix(
    CCCL::libcudacxx "${_runtime_root}/include")
  _cugeo_geometry_cudf_verify_sdk_cccl("${_spatial_root}")
  _cugeo_geometry_cudf_verify_target_locations(cudf::cudf "${_candidate_library_path}")
  _cugeo_geometry_cudf_verify_target_locations(rmm::rmm "${_rmm_library_path}")
  _cugeo_geometry_cudf_verify_target_locations(CUDA::cuda_driver "")
  _cugeo_geometry_cudf_verify_target_locations(CUDA::cudart "")
  set(_cccl_provenance "null")
  set(_cuda_provenance "null")
  if(CUGEO_GEOMETRY_CUDF_CANDIDATE_ORIGIN STREQUAL "prebuilt-package")
    string(JSON _recorded_packages LENGTH "${_package_record}" packages)
    if(_recorded_packages GREATER 0)
      _cugeo_geometry_cudf_root_relative_real(_cccl_config "${_runtime_root}" "${CCCL_DIR}/cccl-config.cmake")
      _cugeo_geometry_cudf_verify_provenance("${_package_record}" "${_record_path}" "${_runtime_root}" cccl
                               "${_cccl_config}" _cccl_provenance)
      _cugeo_geometry_cudf_root_relative_real(_nvcc "${_runtime_root}" "${CMAKE_CUDA_COMPILER}")
      get_target_property(_cudart CUDA::cudart IMPORTED_LOCATION)
      if(NOT _cudart OR NOT EXISTS "${_cudart}")
        message(FATAL_ERROR "CUDA::cudart has no imported location for its provenance")
      endif()
      _cugeo_geometry_cudf_root_relative_real(_cudart "${_runtime_root}" "${_cudart}")
      find_file(_cuda_runtime_header cuda_runtime.h PATHS ${CUDAToolkit_INCLUDE_DIRS}
                NO_DEFAULT_PATH NO_CACHE REQUIRED)
      _cugeo_geometry_cudf_root_relative_real(_cuda_header "${_runtime_root}" "${_cuda_runtime_header}")
      _cugeo_geometry_cudf_verify_provenance("${_package_record}" "${_record_path}" "${_runtime_root}" cuda
                               "${_nvcc};${_cudart};${_cuda_header}" _cuda_provenance)
    else()
      message(STATUS
        "cugeo-geometry-cudf: the package record lists no conda packages; CCCL and CUDA provenance "
        "unavailable")
    endif()
  endif()
  _cugeo_geometry_cudf_verify_sentinel(cudf::cudf "cudf/version_config.hpp")
  _cugeo_geometry_cudf_verify_sentinel(rmm::rmm "rmm/version_config.hpp")
  _cugeo_geometry_cudf_verify_sentinel(CCCL::libcudacxx "cuda/std/__cccl/version.h")

  set(CUGEO_GEOMETRY_CUDF_DEPENDENCY_IDENTITY_SHA256 "${_manifest_sha}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_LIBCUDF_VERSION "${cudf_VERSION}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_RMM_VERSION "${rmm_VERSION}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_CCCL_VERSION "${CCCL_VERSION}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_CUDA_VERSION "${CUDAToolkit_VERSION}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_CCCL_PROVENANCE_JSON "${_cccl_provenance}" PARENT_SCOPE)
  set(CUGEO_GEOMETRY_CUDF_CUDA_PROVENANCE_JSON "${_cuda_provenance}" PARENT_SCOPE)
  # A CUDA toolkit keeps the stub in <lib64>/stubs; a conda environment keeps it
  # in targets/<arch>/lib/stubs, where FindCUDAToolkit finds it.
  if(CUDA_cuda_driver_LIBRARY MATCHES "/stubs/libcuda\\.so$")
    set(CUGEO_GEOMETRY_CUDF_CUDA_DRIVER_STUB "${CUDA_cuda_driver_LIBRARY}" PARENT_SCOPE)
  else()
    set(CUGEO_GEOMETRY_CUDF_CUDA_DRIVER_STUB
        "${CUDAToolkit_LIBRARY_DIR}/stubs/libcuda.so" PARENT_SCOPE)
  endif()
  set(CUGEO_GEOMETRY_CUDF_RESOLVED_CUGEO_GEOMETRY_CUDA_VERSION "${cugeo_geometry_cuda_VERSION}" PARENT_SCOPE)
  set(cugeo_geometry_cuda_CONTRACT_DIGEST "${cugeo_geometry_cuda_CONTRACT_DIGEST}" PARENT_SCOPE)
endfunction()
