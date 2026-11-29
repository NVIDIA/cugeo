# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(CUGEO_GEOMETRY_CUDF_SOURCE_MANIFEST_CHILD)
  if(NOT DEFINED MANIFEST OR NOT DEFINED VERIFY_MODULE OR
     NOT DEFINED SOURCE_INVENTORY_VERIFIER OR NOT DEFINED PYTHON)
    message(FATAL_ERROR "candidate source-manifest child inputs are required")
  endif()
  set(_CUGEO_GEOMETRY_CUDF_FORBIDDEN_CUDF_ROOT "/definitely/not/the/source-fixture")
  set(Python3_EXECUTABLE "${PYTHON}")
  set(CUGEO_GEOMETRY_CUDF_SOURCE_INVENTORY_VERIFIER "${SOURCE_INVENTORY_VERIFIER}")
  include("${VERIFY_MODULE}")
  _cugeo_geometry_cudf_verify_candidate_source_manifest("${MANIFEST}")
  return()
endif()

if(NOT DEFINED WORK_DIR OR NOT DEFINED VERIFY_MODULE OR
   NOT DEFINED SOURCE_INVENTORY_VERIFIER OR NOT DEFINED PYTHON)
  message(FATAL_ERROR "candidate source-manifest test inputs are required")
endif()

file(REMOVE_RECURSE "${WORK_DIR}")
set(_source "${WORK_DIR}/source")
set(_patch "${WORK_DIR}/fixture.patch")
set(_manifest "${WORK_DIR}/manifest.json")
file(MAKE_DIRECTORY "${_source}")
file(WRITE "${_source}/keep.txt" "source\n")
file(WRITE "${_source}/.git" "gitdir: ignored\n")
file(WRITE "${_patch}" "patch\n")
file(SHA256 "${_source}/keep.txt" _source_sha)
file(SHA256 "${_patch}" _patch_sha)
string(SHA256 _inventory_sha "keep.txt=${_source_sha}\n")
find_package(Git REQUIRED)
file(MAKE_DIRECTORY "${WORK_DIR}/origin")
file(WRITE "${WORK_DIR}/origin/source.txt" "original source\n")
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${WORK_DIR}/origin" init -q COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${WORK_DIR}/origin" add . COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${WORK_DIR}/origin" -c user.name=fixture
  -c user.email=fixture@example.invalid commit -qm source COMMAND_ERROR_IS_FATAL ANY)
execute_process(
  COMMAND "${PYTHON}" -c
    "import json,runpy,sys; from pathlib import Path; owner=runpy.run_path(sys.argv[1]); print(json.dumps(owner['source_manifest'](Path(sys.argv[2]),origin=owner['source_origin'](Path(sys.argv[3]),'cudf'),patches=[{'id':'fixture_patch','order':1,'path':sys.argv[4],'sha256':sys.argv[5]}])))"
    "${SOURCE_INVENTORY_VERIFIER}" "${_source}" "${WORK_DIR}/origin" "${_patch}" "${_patch_sha}"
  RESULT_VARIABLE _writer_status OUTPUT_VARIABLE _json ERROR_VARIABLE _writer_error)
if(NOT _writer_status EQUAL 0)
  message(FATAL_ERROR "cannot produce current source fixture: ${_writer_error}")
endif()
file(WRITE "${_manifest}" "${_json}")

function(_run manifest expected pattern)
  execute_process(
    COMMAND "${CMAKE_COMMAND}"
      -DCUGEO_GEOMETRY_CUDF_SOURCE_MANIFEST_CHILD=ON
      -DMANIFEST=${manifest}
      -DVERIFY_MODULE=${VERIFY_MODULE}
      -DSOURCE_INVENTORY_VERIFIER=${SOURCE_INVENTORY_VERIFIER}
      -DPYTHON=${PYTHON}
      -P "${CMAKE_CURRENT_LIST_FILE}"
    RESULT_VARIABLE _status OUTPUT_VARIABLE _stdout ERROR_VARIABLE _stderr)
  string(REGEX REPLACE "[ \t\r\n]+" " " _output "${_stdout} ${_stderr}")
  if(expected STREQUAL "pass")
    if(NOT _status EQUAL 0)
      message(FATAL_ERROR "canonical source manifest failed:\n${_output}")
    endif()
  elseif(_status EQUAL 0 OR NOT _output MATCHES "${pattern}")
    message(FATAL_ERROR
      "source-manifest mutation failed for the wrong reason (${_status}):\n${_output}")
  endif()
endfunction()

_run("${_manifest}" pass "")

foreach(_case IN ITEMS old-schema missing-schema unknown-schema)
  if(_case STREQUAL "old-schema")
    string(JSON _invalid SET "${_json}" schema 2)
  elseif(_case STREQUAL "missing-schema")
    string(JSON _invalid REMOVE "${_json}" schema)
  else()
    string(REPEAT "0" 64 _unknown)
    string(JSON _invalid SET "${_json}" schema "\"${_unknown}\"")
  endif()
  string(JSON _invalid SET "${_invalid}" files "\"uninterpretable payload\"")
  file(WRITE "${WORK_DIR}/${_case}.json" "${_invalid}")
  _run("${WORK_DIR}/${_case}.json" fail "source manifest schema")
endforeach()

string(JSON _metadata SET "${_json}" files .git "\"${_source_sha}\"")
file(WRITE "${WORK_DIR}/metadata.json" "${_metadata}")
_run("${WORK_DIR}/metadata.json" fail "excluded VCS")

string(JSON _count SET "${_json}" file_count 2)
file(WRITE "${WORK_DIR}/count.json" "${_count}")
_run("${WORK_DIR}/count.json" fail "file_count")

string(REPLACE "${_inventory_sha}" "0000000000000000000000000000000000000000000000000000000000000000" _digest "${_json}")
file(WRITE "${WORK_DIR}/digest.json" "${_digest}")
_run("${WORK_DIR}/digest.json" fail "inventory_sha256")

file(APPEND "${_source}/keep.txt" "drift\n")
_run("${_manifest}" fail "source replay")
