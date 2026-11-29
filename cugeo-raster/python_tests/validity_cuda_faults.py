# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CUDA API fault controls, separate from zero-error sanitizers."""

import ctypes as ct
import sys
import unittest

import numpy as np

from python_tests.sampling_policy_support import convert
from python_tests.test_reproject_cuda_runtime import _CudaRuntime


class ValidityCudaFaults(unittest.TestCase):
    def test_unrelated_allocation_failure_does_not_reject_conversion(self):
        import cupy as cp

        runtime = _CudaRuntime()
        try:
            with cp.cuda.Stream(non_blocking=True) as stream:
                booleans = cp.ones((4, 4), dtype=cp.uint8)
                bits = cp.zeros(2, dtype=cp.uint8)
                completed = cp.cuda.Event()
                convert(booleans, bits, 0, cp.cuda.driver.ctxGetCurrent(), stream.ptr)
                stream.synchronize()
                bits.fill(0)
                unused = ct.c_void_p()
                self.assertEqual(runtime.lib.cudaMalloc(ct.byref(unused), 1 << 50), 2)
                try:
                    convert(booleans, bits, 0, cp.cuda.driver.ctxGetCurrent(), stream.ptr)
                finally:
                    completed.record(stream)
                    completed.synchronize()
                    runtime.lib.cudaGetLastError()
                np.testing.assert_array_equal(cp.asnumpy(bits), [255, 255])
        finally:
            runtime.close()


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ValidityCudaFaults)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1)
