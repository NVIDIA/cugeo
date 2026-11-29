# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier example reporting with shapes/receipts at the dataset boundary."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import types
import unittest
from unittest import mock

import numpy as np

import cugeo.raster


class ChipExampleTests(unittest.TestCase):
    def test_delivery_counts_and_shared_submission_receipts(self):
        def receipt(decodes, reused, warmed):
            return types.SimpleNamespace(
                route="direct-nvjpeg2000", decode_count=decodes,
                reused_request_count=reused, decoder_reused=warmed, lanes_reused=warmed,
                device_allocation_calls=8, pinned_allocation_calls=4,
                device_scratch_high_water_bytes=1024, pinned_scratch_high_water_bytes=512,
                fallback=False,
            )

        first, second = receipt(3, 9, False), receipt(2, 6, True)
        batches = [types.SimpleNamespace(data=np.empty((count, 1, 4, 4), np.uint16),
                                        windows=tuple(cugeo.raster.windows.Window(4*i, 0, 4, 4)
                                                      for i in range(count)), receipt=owner)
                   for count, owner in ((6, first), (6, first), (6, second), (2, second))]
        example = Path(__file__).resolve().parents[1] / "examples/jpeg2000_chip_batches.py"
        for limit, counts in ((None, (4, 20, 2, 5, 15, 1)), (1, (1, 6, 1, 3, 9, 0)),
                              (3, (3, 18, 2, 5, 15, 1))):
            with self.subTest(limit=limit):
                dataset = mock.MagicMock()
                dataset.__enter__.return_value = dataset
                dataset.iter_chips.return_value = (batch for batch in batches)
                arguments = [str(example), "scene.jp2", "--chip-size", "4", "--batch-size", "6"]
                if limit is not None:
                    arguments.extend(("--max-batches", str(limit)))
                output = io.StringIO()
                with mock.patch.object(cugeo.raster, "open", return_value=dataset), \
                        mock.patch("sys.argv", arguments), redirect_stdout(output):
                    runpy.run_path(str(example), run_name="__main__")
                result = json.loads(output.getvalue())
                self.assertEqual(tuple(result[key] for key in (
                    "batches", "chips", "submissions", "physical_decodes", "reused_requests",
                    "decoder_reused_submissions")), counts)
                self.assertEqual(result["lanes_reused_submissions"], counts[-1])
                self.assertNotIn("decoder_reused_batches", result)
                self.assertNotIn("lanes_reused_batches", result)
                self.assertEqual(sum(shape[0] for shape in result["batch_shapes"]), counts[1])


if __name__ == "__main__":
    unittest.main()
