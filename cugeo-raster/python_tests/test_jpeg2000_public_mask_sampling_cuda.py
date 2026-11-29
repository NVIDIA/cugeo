# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand source-resolution and nearest-window public JP2 sampling."""
from cugeo.raster.windows import Window as RasterWindow

import os
import unittest

import numpy as np

from cugeo.raster import io
from python_tests.test_jpeg2000_masks_cuda import FACTS, reference, sample_reference
from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader
from python_tests.test_jpeg2000_public_masks_cuda import (
    assert_read_receipt, padded_output, padded_reference,
)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand JP2 CUDA suite")
class Jpeg2000PublicMaskSampling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)

    def test_public_native_reduced_fractional_clipped_boundless_and_bip(self):
        shape = (31, 43)
        for name in ("native_nodata_u16", "raw_u8_c4"):
            fact = FACTS[name]
            bands, height, width = fact["shape"]
            for discard in (0, 1):
                pixels, masks = reference(fact, discard)
                for window, boundless in ((RasterWindow(0, 0, width, height), False),
                                          (RasterWindow(-2.25, -.25, width + .5, height + .5), False),
                                          (RasterWindow(-20, -10, width + 40, height + 20), True),
                                          (RasterWindow(-width - 3, -height - 2, width, height), True)):
                    original = sample_reference(fact, pixels, window, boundless, shape, discard)
                    validity = sample_reference(fact, masks, window, boundless, shape, discard)
                    coverage = sample_reference(fact, np.ones_like(masks), window, boundless, shape, discard)
                    for indexes in (1, [1], [bands, 1, bands], None):
                        selected = tuple(range(1, bands + 1)) if indexes is None else (
                            (indexes,) if isinstance(indexes, int) else tuple(indexes))
                        for fill in (None, 7):
                            expected = original if fill is None else np.where(
                                coverage == 0 if boundless else validity == 0, fill, original)
                            expected = expected[np.asarray(selected) - 1]
                            expected_masks = validity[np.asarray(selected) - 1]
                            if isinstance(indexes, int):
                                expected, expected_masks = expected[0], expected_masks[0]
                            stream = cp.cuda.Stream(non_blocking=True)
                            with self.subTest(source=name, discard=discard, window=window,
                                              indexes=indexes, fill=fill), stream, open_reader(fact) as reader:
                                backing, output = padded_output(cp, expected.shape, expected.dtype, bip=True)
                                kwargs = dict(window=window, boundless=boundless, stream=stream,
                                    discard_levels=discard, overview_policy="auto")
                                actual, receipt = reader.read(out=output, indexes=indexes, backend="nvjpeg2k",
                                    return_receipt=True, **kwargs, **({} if fill is None else {"fill_value": fill}))
                                self.assertIs(actual, output)
                                actual_masks = reader.read_masks(indexes, out_shape=expected.shape, **kwargs)
                                stream.synchronize()
                                np.testing.assert_array_equal(cp.asnumpy(actual), expected)
                                np.testing.assert_array_equal(cp.asnumpy(backing),
                                    padded_reference(backing.shape, expected, bip=True))
                                np.testing.assert_array_equal(cp.asnumpy(actual_masks), expected_masks)
                                assert_read_receipt(self, receipt, output, expected, selected, supplied=True)

