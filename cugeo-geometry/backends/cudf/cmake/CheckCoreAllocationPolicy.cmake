# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT DEFINED SOURCE_DIR)
  message(FATAL_ERROR "SOURCE_DIR is required")
endif()
if(NOT DEFINED SOURCE_FILES_PIPE)
  message(FATAL_ERROR "SOURCE_FILES_PIPE is required")
endif()

string(REPLACE "|" ";" _sources "${SOURCE_FILES_PIPE}")
foreach(_source IN LISTS _sources)
  file(READ "${SOURCE_DIR}/${_source}" _contents)
  if(_contents MATCHES "std::(vector|map|multimap|set|multiset|unordered_map|unordered_set|string)[ \t]*<")
    message(FATAL_ERROR "non-PMR owning standard container in fallible core: ${_source}")
  endif()
  if(_contents MATCHES "std::(make_unique|make_shared|allocate_shared)[ \t]*[<(]")
    message(FATAL_ERROR "non-PMR allocation helper in fallible core: ${_source}")
  endif()
  if(_contents MATCHES "(^|\n)[ \t]*new[ \t]+")
    message(FATAL_ERROR "raw owning new expression in fallible core: ${_source}")
  endif()
endforeach()
