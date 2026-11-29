# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand public partitioned windows against independent pixels and masks."""
from cugeo.raster.windows import Window as RasterWindow

import base64
import json
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np

from cugeo.raster import io
from python_tests.test_jpeg2000_masks_cuda import FACTS, reference, sample_reference
from python_tests.test_jpeg2000_pixel_finishing_cuda import open_reader
from python_tests.test_jpeg2000_public_masks_cuda import (
    assert_read_receipt, padded_output, padded_reference,
)

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand JP2 CUDA suite")
class Jpeg2000PublicMaskWindows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)

    def test_public_partitioned_native_window_pairs(self):
        self._partitioned_window_pairs(reduced=False)

    def test_public_partitioned_reduced_window_pairs(self):
        self._partitioned_window_pairs(reduced=True)

    def _partitioned_window_pairs(self, *, reduced):
        from cugeo.raster.cuda import Jpeg2000Pool, MemoryResource
        from cugeo.raster.io import _masks_cuda as bridge

        rows = json.loads(subprocess.check_output([os.environ["CUGEO_RASTERIO_FILL_PYTHON"],
            str(ROOT / "scripts/probe_jpeg2000_fill_reference.py"),
            "--partition-windows"], text=True))["cases"]
        rows = [row for row in rows if bool(row["discard_levels"]) == reduced]
        self.assertTrue(rows, "window qualification compared no reference rows")
        context = bridge.cuda_driver.current_context(bridge.cuda_driver.driver)
        streams = (0, 1, 2, cp.cuda.Stream(non_blocking=True))
        with MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=128 << 20, record_capacity=128) as device, \
             MemoryResource.cuda_async_pool(cuda_context=context, device_ordinal=0,
                capacity_bytes=8 << 20, record_capacity=128, residency="pinned-host") as pinned, \
             Jpeg2000Pool.create(context=context, device_resource=device, pinned_resource=pinned,
                decoder_lanes=1) as pool:
            for number, row in enumerate(rows):
                fact = FACTS[row["source"]]
                selected = (tuple(range(1, fact["shape"][0] + 1)) if row["indexes"] is None else
                    (row["indexes"],) if isinstance(row["indexes"], int) else tuple(row["indexes"]))
                pixels, source_masks = reference(fact, row["discard_levels"])
                expected = np.frombuffer(base64.b64decode(row["pixels"]),
                    dtype=row["dtype"]).reshape(row["shape"])
                window = RasterWindow(*row["window"])
                masks = sample_reference(fact, source_masks, window, row["boundless"],
                    expected.shape[-2:], row["discard_levels"])
                covered = sample_reference(fact, np.ones((1, *pixels.shape[-2:]), dtype="uint8"),
                    window, row["boundless"], expected.shape[-2:], row["discard_levels"])
                wanted_masks = masks[np.asarray(selected) - 1]
                if isinstance(row["indexes"], int):
                    wanted_masks = wanted_masks[0]
                stream = streams[number % len(streams)]
                bip = number % 2 == 0
                print(json.dumps({"jp2_partition_window": {key: row[key] for key in
                    ("source", "frame", "indexes", "discard_levels", "fill", "partitions")}}), flush=True)
                with self.subTest(source=row["source"], frame=row["frame"]), \
                     cp.cuda.ExternalStream(int(getattr(stream, "ptr", stream))), open_reader(fact) as reader:
                    options = dict(window=window, boundless=row["boundless"], stream=stream,
                        discard_levels=row["discard_levels"], decoder_partitions=row["partitions"],
                        jpeg2000_pool=pool, overview_policy="auto", memory_budget_bytes=64 << 20,
                        return_receipt=True)
                    backing, output = padded_output(cp, expected.shape, expected.dtype, bip=bip)
                    actual, receipt = reader.read(out=output, indexes=row["indexes"], fill_value=row["fill"], **options)
                    self.assertIs(actual, output)
                    self.assertEqual(receipt.decoder_partitions_effective, row["partitions"])
                    self.assertEqual(receipt.source_resolution_shape, pixels.shape[-2:])
                    self.assertTrue(receipt.resampling_executed)
                    np.testing.assert_array_equal(cp.asnumpy(backing),
                        padded_reference(backing.shape, expected, bip=bip))
                    assert_read_receipt(self, receipt, output, expected, selected, supplied=True)
                    mask_backing, mask_output = padded_output(cp, wanted_masks.shape, np.dtype("uint8"), bip=bip)
                    actual_masks, mask_receipt = reader.read_masks(row["indexes"], out=mask_output, **options)
                    self.assertIs(actual_masks, mask_output)
                    self.assertEqual(mask_receipt.decoder_partitions_effective,
                        row["partitions"] if np.any(covered) and any(n is not None for n in fact["nodata"]) else 0)
                    np.testing.assert_array_equal(cp.asnumpy(mask_backing),
                        padded_reference(mask_backing.shape, wanted_masks, bip=bip))
                    combined_backing, combined_output = padded_output(cp, expected.shape[-2:], np.dtype("uint8"))
                    actual_combined, _ = reader.dataset_mask(out=combined_output, **options)
                    self.assertIs(actual_combined, combined_output)
                    np.testing.assert_array_equal(cp.asnumpy(combined_backing), padded_reference(
                        combined_backing.shape, np.any(masks, axis=0).astype("uint8") * 255))
                    allocated, _ = reader.read(row["indexes"], out_shape=expected.shape,
                        fill_value=row["fill"], **options)
                    np.testing.assert_array_equal(cp.asnumpy(allocated), expected)
                    allocated_masks, _ = reader.read_masks(row["indexes"], out_shape=wanted_masks.shape, **options)
                    np.testing.assert_array_equal(cp.asnumpy(allocated_masks), wanted_masks)
                    self.assertEqual(pool.info().leased_states, 0)
            pool.trim()
            self.assertEqual((device.info().current_bytes, pinned.info().current_bytes), (0, 0))
