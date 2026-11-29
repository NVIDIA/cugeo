# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.28)

if(NOT VERIFY_MODULE)
  message(FATAL_ERROR "VERIFY_MODULE is required")
endif()
include("${VERIFY_MODULE}")

function(_expect value minimum maximum_exclusive expected)
  _cugeo_geometry_cudf_version_in_range("${value}" "${minimum}" "${maximum_exclusive}" actual)
  if(NOT "${actual}" STREQUAL "${expected}")
    message(FATAL_ERROR
      "range result for ${value} in [${minimum},${maximum_exclusive}) was ${actual}; expected ${expected}")
  endif()
endfunction()

_expect("26.08.0" "26.08.0" "27.0.0" TRUE)
_expect("26.12.0" "26.08.0" "27.0.0" TRUE)
_expect("26.07.99" "26.08.0" "27.0.0" FALSE)
_expect("27.0.0" "26.08.0" "27.0.0" FALSE)
_expect("3.2.9" "3.3.0" "4.0.0" FALSE)
_expect("3.3.0" "3.3.0" "4.0.0" TRUE)
_expect("3.6.0" "3.3.0" "4.0.0" TRUE)
_expect("4.0.0" "3.3.0" "4.0.0" FALSE)
_expect("13.0" "13.0" "14.0" TRUE)
_expect("13.9.1" "13.0" "14.0" TRUE)
_expect("12.9" "13.0" "14.0" FALSE)
_expect("14.0" "13.0" "14.0" FALSE)
_expect("0.1.0" "0.1.0" "0.2.0" TRUE)
_expect("0.1.99" "0.1.0" "0.2.0" TRUE)
_expect("0.2.0" "0.1.0" "0.2.0" FALSE)
