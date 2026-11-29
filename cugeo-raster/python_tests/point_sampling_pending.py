# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real native capacity regression, without automatic Python retirement."""

import numpy as np


def check_pending_capacity(source, coordinates, indexes, expected, stream, capacity):
    import cupy as cp
    from cugeo.raster import CugeoRasterError
    from cugeo.raster._ffi.errors import ErrorCode
    from cugeo.raster.io._point_sampling import _submit

    outputs, pending = [], []
    try:
        for _ in range(capacity):
            output, owner = _submit(source, coordinates, indexes, False, stream)
            outputs.append(output)
            pending.append(owner)
        try:
            _, unexpected = _submit(source, coordinates, indexes, False, stream)
        except CugeoRasterError as error:
            if error.code != ErrorCode.WOULD_BLOCK:
                raise
        else:
            unexpected.close()
            raise AssertionError("exhausted native decoder capacity admitted another owner")
        try:
            source.sample(coordinates, indexes=indexes, stream=stream)
        except CugeoRasterError as error:
            if error.code != ErrorCode.WOULD_BLOCK:
                raise
        else:
            raise AssertionError("ordinary sample waited for or bypassed an unrelated pending owner")
        pending[0].close()
        pending.pop(0)
        output, owner = _submit(source, coordinates, indexes, False, stream)
        outputs.append(output)
        pending.append(owner)
        for owner in pending:
            owner.wait()
        for output in outputs:
            np.testing.assert_array_equal(cp.asnumpy(output), expected)
    finally:
        for owner in pending:
            owner.close()
    first = source.sample(coordinates, indexes=indexes, stream=stream)
    second = source.sample(coordinates, indexes=indexes, stream=stream)
    stream.synchronize()
    np.testing.assert_array_equal(cp.asnumpy(first), expected)
    np.testing.assert_array_equal(cp.asnumpy(second), expected)
