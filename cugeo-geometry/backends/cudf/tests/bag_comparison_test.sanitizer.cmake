# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# compute-sanitizer 2026.3 initcheck reports, on compute capability 10.3 with
# CCCL 3.4, the last 8 bytes cub::DeviceScan::InclusiveSum writes when they end
# its output off a 16-byte boundary as uninitialized when a later kernel reads
# them, though they hold the sum. A CUDA and CCCL program without cuGeo code,
# kept outside the repository, reproduces it with an odd-length int64 scan.
# Here the scan writes the bags' end offsets; the segmented sort and the
# comparison count read the last one. Remove when that program runs clean.
cugeo_geometry_cuda_sanitizer_external_defect(cub-scan-tail-initcheck TOOL initcheck EXIT 9
  SIGNATURE
    [=[^========= Uninitialized __global__ memory read of size 8 bytes$]=]
    [=[^=========     at void cub::(_V_[0-9]+_SM(_[0-9]+)+::)?detail::segmented_sort::DeviceSegmentedSortFallbackKernel<\(cub::(_V_[0-9]+_SM(_[0-9]+)+::)?SortOrder\)0, .*\+0x[0-9a-f]+$]=]
    [=[^=========     at void cub::(_V_[0-9]+_SM(_[0-9]+)+::)?detail::transform::transform_kernel<.*cugeo::geometry::cudf::detail::stage::bag_comparison_detail::PairCount<long>.*\+0x[0-9a-f]+$]=]
    [=[^=========     by thread \([0-9]+,0,0\) in block \([0-9]+,0,0\)$]=]
    [=[^=========     Address 0x[0-9a-f]+$]=]
    [=[^bag comparison counts \(SQL truth table\): [1-9][0-9]* checks PASS$]=]
    [=[^========= ERROR SUMMARY: [1-9][0-9]* errors?$]=]
)
cugeo_geometry_cuda_sanitizer_command(_bag_comparison_initcheck MIN_VERSION 2026.3
  EXTERNAL_DEFECT cub-scan-tail-initcheck TOOL initcheck)
set(_bag_comparison_initcheck_skip)
if(_bag_comparison_initcheck_SKIPS)
  set(_bag_comparison_initcheck_skip SKIP_RETURN_CODE 77)
endif()
cugeo_geometry_cudf_add_test_command(cugeo_geometry_cudf_bag_comparison_test_initcheck
  COMMAND ${_bag_comparison_initcheck} --tool initcheck --print-limit 0 --show-backtrace no
          --error-exitcode 9 $<TARGET_FILE:cugeo_geometry_cudf_bag_comparison_test>
  LABELS gpu sanitizer TIMEOUT 600
  ${_bag_comparison_initcheck_skip})
