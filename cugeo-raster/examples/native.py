#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installed-package golden workflow for cugeo-raster's ordinary Python API."""

from __future__ import annotations

import sys

import numpy as np

import cugeo.raster


EXPECTED = np.array(
    [
        [[809, 555, 335], [816, 554, 329], [815, 556, 341]],
        [[803, 555, 330], [801, 550, 331], [791, 543, 333]],
    ],
    dtype=np.uint16,
).transpose(2, 0, 1)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: native.py input.tif", file=sys.stderr)
        return 2

    dataset = cugeo.raster.open(sys.argv[1])
    try:
        image = dataset.metadata.images[0]
        if image.dtype is not cugeo.raster.DType.UINT16 or image.bands != 3:
            print("example expects the three-band UInt16 test image", file=sys.stderr)
            return 2
        if dataset.crs is None or dataset.crs.to_epsg() != 32631:
            raise AssertionError("typed EPSG inspection disagreed with the fixture")

        window = cugeo.raster.windows.Window(10, 20, 3, 2)
        outputs = (
            np.empty((3, 2, 3), dtype=np.uint16),
            np.empty((3, 2, 3), dtype=np.uint16),
        )
        requests = (
            cugeo.raster.io.ReadRequest(window, image=0, request_id=901),
            cugeo.raster.io.ReadRequest(window, image=0, request_id=902),
        )
        with dataset.plan_reads(requests, out=outputs) as plan:
            batch = dataset.read_many(plan, out=outputs)
        if batch.receipt.completion is not cugeo.raster.io.ReadBatchCompletion.COMPLETE:
            raise AssertionError("native read-many did not complete")
        np.testing.assert_array_equal(outputs[0], EXPECTED)
        np.testing.assert_array_equal(outputs[1], EXPECTED)

        warp_result = cugeo.raster.warp_affine(
            outputs[0],
            cugeo.raster.Affine(1, 0, 0, 0, 1, 0),
            return_status=True,
            return_receipt=True,
        )
        warped, validity, status, receipt = warp_result.data, warp_result.validity, warp_result.status, warp_result.receipt
        np.testing.assert_array_equal(warped, EXPECTED)
        np.testing.assert_array_equal(validity, True)
        np.testing.assert_array_equal(status, 0)
        if receipt.layout_conversion_bytes != 0:
            raise AssertionError("identity warp unexpectedly converted layout")
    finally:
        dataset.close()

    if not dataset.closed:
        raise AssertionError("dataset did not close")
    print("Python facade metadata/read-many/affine oracle passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
