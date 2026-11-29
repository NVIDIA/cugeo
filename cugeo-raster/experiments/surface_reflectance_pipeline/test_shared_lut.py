# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand GPU controls for event publication, context admission and leases."""

import gc
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest


def test_shared_storage_readiness_context_and_lifetime(cupy_pool_devices):
    if not json.loads(os.environ.get("CUGEO_GPU_HELD", "[]")):
        pytest.skip("Requires explicit GPU admission")
    import cupy as cp
    from cugeo.raster import CugeoRasterError
    from prepared_tables import SharedLut

    device = cp.cuda.Device().id
    cupy_pool_devices.add(device)
    producer = cp.cuda.Stream(non_blocking=True)
    with producer:
        array = cp.arange(65536, dtype=cp.float32)
        array *= 3
        owner = SharedLut(None, array, stream=producer)
    def reject_without_context(published, stream):
        assert cp.cuda.driver.ctxGetCurrent() == 0
        with pytest.raises(CugeoRasterError) as error:
            published.wait(stream)
        assert error.value.code == 1
        assert cp.cuda.driver.ctxGetCurrent() == 0

    with ThreadPoolExecutor(1) as pool:
        pool.submit(reject_without_context, owner, producer).result()
    del producer

    def consume(published):
        cp.cuda.Device(device).use()
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            _, lease = published.wait(stream)
            output = lease + 7
        return stream, lease, output

    with ThreadPoolExecutor(2) as pool:
        consumers = list(pool.map(consume, (owner, owner)))
    del owner, array
    gc.collect()
    for stream, lease, output in consumers:
        stream.synchronize()
        expected = np.arange(65536, dtype=np.float32) * 3
        np.testing.assert_array_equal(cp.asnumpy(lease), expected)
        np.testing.assert_array_equal(cp.asnumpy(output), expected + 7)
