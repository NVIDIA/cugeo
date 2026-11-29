# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decoded arrays are validated without opening imagery or allocating processing state."""

import json
import os

import numpy as np
import pytest


def test_host_inputs_are_rejected_before_cuda_or_filesystem_access():
    from run import validate_band_inputs

    with pytest.raises(TypeError):
        validate_band_inputs(
            {"source_shape": (2, 3)}, np.zeros((2, 3), np.uint16), None
        )


def test_decoded_inputs_validate_shape_dtype_device_and_allow_quality_strides(cupy_pool_devices):
    if not json.loads(os.environ.get("CUGEO_GPU_HELD", "[]")):
        pytest.skip("Requires explicit GPU admission")
    cp = pytest.importorskip("cupy")
    try:
        available = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        available = 0
    if not available:
        pytest.skip("An idle leased CUDA device is required")
    cupy_pool_devices.add(cp.cuda.Device().id)
    from run import validate_band_inputs

    shape = (8, 12)
    c = {"source_shape": shape}
    source = cp.zeros(shape, cp.uint16)
    quality = cp.zeros((*shape, 9), cp.uint8).transpose(2, 0, 1)
    validate_band_inputs(c, source, quality)
    for bad_source, bad_quality in (
        (np.zeros(shape, np.uint16), quality),
        (source.astype(cp.float32), quality),
        (source, quality.astype(cp.uint16)),
        (source, quality[:8]),
        (source[:, :-1], quality),
        (source[:, ::-1], quality),
    ):
        with pytest.raises((TypeError, ValueError)):
            validate_band_inputs(c, bad_source, bad_quality)
