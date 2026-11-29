# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# _cugeo_geometry_cudf_verify_applied_patches, the helper native configure calls, finds each
# applied patch of a Phase-0 manifest by ID in a patch set and checks its
# SHA-256; the path a manifest records is never read. This drives the helper
# directly; tests/check_applied_patches_configure.py drives native configure.
if(CUGEO_GEOMETRY_CUDF_APPLIED_PATCHES_CHILD)
  if(NOT DEFINED MANIFEST OR NOT DEFINED PATCH_DIRECTORY OR NOT DEFINED VERIFY_MODULE OR
     NOT DEFINED SOURCE_INVENTORY_VERIFIER OR NOT DEFINED PYTHON)
    message(FATAL_ERROR "applied-patch child inputs are required")
  endif()
  set(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT "/definitely/not/the/patch-fixture")
  set(Python3_EXECUTABLE "${PYTHON}")
  set(CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER "${SOURCE_INVENTORY_VERIFIER}")
  set(CUGEO_GEOMETRY_CUDF_PATCH_DIRECTORY "${PATCH_DIRECTORY}")
  include("${VERIFY_MODULE}")
  _cugeo_geometry_cudf_verify_applied_patches("${MANIFEST}")
  return()
endif()

if(NOT DEFINED WORK_DIR OR NOT DEFINED REPOSITORY_PATCH_DIRECTORY OR
   NOT DEFINED VERIFY_MODULE OR NOT DEFINED SOURCE_INVENTORY_VERIFIER OR
   NOT DEFINED PYTHON)
  message(FATAL_ERROR "applied-patch test inputs are required")
endif()

file(REMOVE_RECURSE "${WORK_DIR}")
set(_patches "${WORK_DIR}/patches")
file(MAKE_DIRECTORY "${_patches}")
file(WRITE "${_patches}/cudf-26.12-alpha.patch" "alpha\n")
file(WRITE "${_patches}/cudf-26.08.00-beta.patch" "beta for 26.08\n")
file(WRITE "${_patches}/cudf-26.12-beta.patch" "beta for 26.12\n")
file(SHA256 "${_patches}/cudf-26.12-alpha.patch" _alpha_sha)
file(SHA256 "${_patches}/cudf-26.08.00-beta.patch" _beta_2608_sha)
file(SHA256 "${_patches}/cudf-26.12-beta.patch" _beta_2612_sha)
set(_index_json [=[
{"kind": "spatial-cudf-libcudf-patch-ids", "schema": "", "patches": [
  {"id": "alpha", "file": "cudf-26.12-alpha.patch"},
  {"id": "beta", "file": "cudf-26.08.00-beta.patch"},
  {"id": "beta", "file": "cudf-26.12-beta.patch"}]}
]=])
file(READ "${REPOSITORY_PATCH_DIRECTORY}/patch-ids.json" _current_index)
string(JSON _current_schema GET "${_current_index}" schema)
string(JSON _index_json SET "${_index_json}" schema "\"${_current_schema}\"")
file(WRITE "${_patches}/patch-ids.json" "${_index_json}")
execute_process(
  COMMAND "${PYTHON}" -c
    "import json,runpy,sys; owner=runpy.run_path(sys.argv[1]); print(json.dumps({'schema':owner['MANIFEST_IDENTITIES']['phase0'],'kind':owner['MANIFEST_DEFINITIONS']['phase0']['kind']}))"
    "${SOURCE_INVENTORY_VERIFIER}"
  RESULT_VARIABLE _header_status OUTPUT_VARIABLE _phase0_header ERROR_VARIABLE _header_error)
if(NOT _header_status EQUAL 0)
  message(FATAL_ERROR "cannot produce current Phase-0 fixture identity: ${_header_error}")
endif()

set(_moved "${WORK_DIR}/removed-checkout/backends/cudf/patches")
set(_alpha "{\"id\":\"alpha\",\"order\":1,\"path\":\"${_moved}/cudf-26.12-alpha.patch\",\"sha256\":\"${_alpha_sha}\"}")
set(_beta "{\"id\":\"beta\",\"order\":2,\"path\":\"backends/cudf/patches/cudf-26.12-beta.patch\",\"sha256\":\"${_beta_2612_sha}\"}")

function(_manifest out_var name records)
  set(_path "${WORK_DIR}/${name}.json")
  string(JSON _document SET "${_phase0_header}" sources_and_patches
    "{\"applied_patches\":[${records}]}")
  file(WRITE "${_path}" "${_document}")
  set(${out_var} "${_path}" PARENT_SCOPE)
endfunction()

function(_run manifest directory expected pattern)
  execute_process(
    COMMAND "${CMAKE_COMMAND}"
      -DCUGEO_GEOMETRY_CUDF_APPLIED_PATCHES_CHILD=ON
      -DMANIFEST=${manifest}
      -DPATCH_DIRECTORY=${directory}
      -DVERIFY_MODULE=${VERIFY_MODULE}
      -DSOURCE_INVENTORY_VERIFIER=${SOURCE_INVENTORY_VERIFIER}
      -DPYTHON=${PYTHON}
      -P "${CMAKE_CURRENT_LIST_FILE}"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  # CMake wraps diagnostics at spaces; patterns match the text with each run
  # of whitespace collapsed to one space.
  string(REGEX REPLACE "[ \t\r\n]+" " " _output "${_stdout} ${_stderr}")
  if(expected STREQUAL "pass")
    if(NOT _status EQUAL 0 OR NOT _output MATCHES "${pattern}")
      message(FATAL_ERROR "applied patches ${manifest} were rejected:\n${_output}")
    endif()
  elseif(_status EQUAL 0 OR NOT _output MATCHES "${pattern}")
    message(FATAL_ERROR
      "applied-patch mutation ${manifest} failed for the wrong reason (${_status}):\n${_output}")
  endif()
endfunction()

if(EXISTS "${_moved}")
  message(FATAL_ERROR "the recorded patch directory must not exist: ${_moved}")
endif()
_manifest(_moved_manifest moved "${_alpha},${_beta}")
_run("${_moved_manifest}" "${_patches}" pass
     "applied patch alpha: [^ ]*/patches/cudf-26\\.12-alpha\\.patch -- cugeo-geometry-cudf: applied patch beta: [^ ]*/patches/cudf-26\\.12-beta\\.patch")

string(REPLACE "${_beta_2612_sha}" "${_beta_2608_sha}" _beta_2608 "${_beta}")
_manifest(_older_release older-release "${_alpha},${_beta_2608}")
_run("${_older_release}" "${_patches}" pass
     "applied patch beta: [^ ]*/patches/cudf-26\\.08\\.00-beta\\.patch")

_manifest(_empty empty "")
_run("${_empty}" "${_patches}" pass "")

string(REPLACE "\"id\":\"alpha\"" "\"id\":\"gamma\"" _unknown "${_alpha}")
string(REPLACE "\"id\":\"beta\"" "\"id\":\"delta\"" _unknown_beta "${_beta}")
_manifest(_unknown_manifest unknown-id "${_unknown},${_unknown_beta}")
_run("${_unknown_manifest}" "${_patches}" fail
     "does not hold: gamma, delta; rebuild the dependency closure from the current patch set")

string(REPLACE "${_alpha_sha}" "${_beta_2612_sha}" _other_digest "${_alpha}")
_manifest(_other_digest_manifest other-digest "${_other_digest},${_beta}")
_run("${_other_digest_manifest}" "${_patches}" fail
     "patch alpha digest ${_beta_2612_sha} differs from [^ ]*/cudf-26\\.12-alpha\\.patch \\(${_alpha_sha}\\)")

_manifest(_swapped swapped "${_beta},${_alpha}")
_run("${_swapped}" "${_patches}" fail "entry 1 identity or order differs")

string(REPLACE "\"order\":1" "\"order\":2" _repeat "${_alpha}")
_manifest(_duplicate duplicate-id "${_alpha},${_repeat}")
_run("${_duplicate}" "${_patches}" fail "entry 2 id is duplicated")

string(REPLACE ",\"path\":\"${_moved}/cudf-26.12-alpha.patch\"" "" _pathless "${_alpha}")
_manifest(_pathless_manifest pathless "${_pathless}")
_run("${_pathless_manifest}" "${_patches}" fail "entry 1 fields differ")

file(COPY "${_patches}/" DESTINATION "${WORK_DIR}/unlisted")
file(WRITE "${WORK_DIR}/unlisted/cudf-26.12-delta.patch" "delta\n")
_run("${_moved_manifest}" "${WORK_DIR}/unlisted" fail "leaves out cudf-26\\.12-delta\\.patch")

file(COPY "${_patches}/" DESTINATION "${WORK_DIR}/missing")
file(REMOVE "${WORK_DIR}/missing/cudf-26.08.00-beta.patch")
_run("${_moved_manifest}" "${WORK_DIR}/missing" fail
     "names a missing patch file: [^ ]*/cudf-26\\.08\\.00-beta\\.patch")

file(APPEND "${_patches}/cudf-26.12-alpha.patch" "planted\n")
_run("${_moved_manifest}" "${_patches}" fail "patch alpha digest ${_alpha_sha} differs")

# The repository's patch set is well formed and resolves each file it lists
# by its ID and current digest.
file(READ "${REPOSITORY_PATCH_DIRECTORY}/patch-ids.json" _repository_index)
string(JSON _repository_count LENGTH "${_repository_index}" patches)
if(NOT _repository_count GREATER 0)
  message(FATAL_ERROR "the repository patch set lists no patches")
endif()
math(EXPR _last "${_repository_count} - 1")
set(_records "")
set(_order 0)
foreach(_index RANGE 0 ${_last})
  string(JSON _id GET "${_repository_index}" patches ${_index} id)
  string(JSON _file GET "${_repository_index}" patches ${_index} file)
  file(SHA256 "${REPOSITORY_PATCH_DIRECTORY}/${_file}" _sha)
  # One record per ID: a manifest applies one release's patch for an ID.
  if(NOT _records MATCHES "\"id\":\"${_id}\"")
    math(EXPR _order "${_order} + 1")
    if(_records)
      string(APPEND _records ",")
    endif()
    string(APPEND _records
      "{\"id\":\"${_id}\",\"order\":${_order},\"path\":\"/absent/${_file}\",\"sha256\":\"${_sha}\"}")
  endif()
endforeach()
_manifest(_repository repository "${_records}")
_run("${_repository}" "${REPOSITORY_PATCH_DIRECTORY}" pass "applied patch")
