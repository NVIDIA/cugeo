# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand public JP2 fill parity and independently sourced validity."""
from cugeo.raster.windows import Window as RasterWindow

import base64
import json
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np

from cugeo.raster import CugeoRasterError, io
from python_tests.test_jpeg2000_masks_cuda import FACTS, reference, sample_reference
from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader
from python_tests.test_jpeg2000_public_masks_cuda import (
    ROOT, assert_read_receipt, padded_output, padded_reference,
)


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand JP2 CUDA suite")
class Jpeg2000PublicMaskFills(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)
        cls.fill_cases = json.loads(subprocess.check_output([
            os.environ["CUGEO_RASTERIO_FILL_PYTHON"],
            str(ROOT / "scripts/probe_jpeg2000_fill_reference.py")], text=True))["cases"]

    def test_public_fill_reference_selection_rank_identity_and_masks(self):
        self.assertTrue(self.fill_cases, "fill reference compared no rows")
        evidence = []
        for row in self.fill_cases:
            fact = FACTS[row["source"]]
            expected = np.frombuffer(base64.b64decode(row["pixels"]), dtype=row["dtype"]).reshape(row["shape"])
            indexes = row["indexes"]
            selected = tuple(range(1, fact["shape"][0] + 1)) if indexes is None else (
                (indexes,) if isinstance(indexes, int) else tuple(indexes))
            window = None if row["window"] is None else RasterWindow(*row["window"])
            reference_window = RasterWindow(0, 0, fact["shape"][2], fact["shape"][1]) if window is None else window
            source_masks = reference(fact, 0)[1]
            all_masks = sample_reference(fact, source_masks, reference_window,
                row["boundless"] if window is not None else False, expected.shape[-2:], 0)
            selected_masks = all_masks[np.asarray(selected) - 1]
            if isinstance(indexes, int):
                selected_masks = selected_masks[0]
            for supplied in (False, True):
                stream = cp.cuda.Stream(non_blocking=True)
                with self.subTest(source=row["source"], indexes=indexes, window=row["window"],
                                  boundless=row["boundless"], fill=row["fill"], supplied=supplied), stream:
                    reader = open_reader(fact)
                    kwargs = dict(window=window, boundless=row["boundless"], stream=stream,
                        backend="nvjpeg2k", overview_policy="base", return_receipt=True)
                    if row["fill"] is not None:
                        kwargs["fill_value"] = row["fill"]
                    if supplied:
                        backing, output = padded_output(cp, expected.shape, expected.dtype)
                        actual, receipt = reader.read(out=output, indexes=indexes, **kwargs)
                        self.assertIs(actual, output)
                    else:
                        actual, receipt = reader.read(indexes, out_shape=expected.shape, **kwargs)
                        output = actual
                    reader.close()
                    stream.synchronize()
                    np.testing.assert_array_equal(cp.asnumpy(actual), expected)
                    if supplied:
                        np.testing.assert_array_equal(cp.asnumpy(backing), padded_reference(backing.shape, expected))
                    assert_read_receipt(self, receipt, output, expected, selected, supplied=supplied)
                    with open_reader(fact) as mask_reader:
                        mask_kwargs = dict(window=window, boundless=row["boundless"], stream=stream,
                                           overview_policy="base")
                        if row["mask_refusal"]:
                            mask_output = cp.full(expected.shape, 93, dtype="uint8")
                            with self.assertRaises(CugeoRasterError) as caught:
                                mask_reader.read_masks(indexes, out=mask_output, **mask_kwargs)
                            self.assertEqual(caught.exception.code, 2)
                            np.testing.assert_array_equal(cp.asnumpy(mask_output), 93)
                        else:
                            actual_masks = mask_reader.read_masks(indexes, out_shape=expected.shape, **mask_kwargs)
                            dataset = mask_reader.dataset_mask(out_shape=expected.shape[-2:], **mask_kwargs)
                            stream.synchronize()
                            np.testing.assert_array_equal(cp.asnumpy(actual_masks), selected_masks)
                            np.testing.assert_array_equal(cp.asnumpy(dataset),
                                np.any(all_masks != 0, axis=0).astype("uint8") * 255)
                    evidence.append({key: row[key] for key in
                        ("source", "indexes", "window", "boundless", "fill", "shape", "mask_refusal")})
        if path := os.environ.get("CUGEO_RASTER_JP2_PUBLIC_EVIDENCE"):
            Path(path).write_text(json.dumps({"cases": evidence}, indent=2) + "\n")

