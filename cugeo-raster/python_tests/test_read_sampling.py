# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier scalar host reads against pinned Warp and exact rational pixels."""

from fractions import Fraction
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

import cugeo.raster as raster
from scripts.generate_read_sampling_reference import PATH, MANIFEST, verify_provenance
from scripts.fixture_manifest import verify_manifest


def records():
    verify_provenance()
    verify_manifest(PATH.parent / "SOURCE_MANIFEST.json", repository_root=PATH.parents[3])
    return json.loads(PATH.read_text())["cases"]


class ReadSamplingTests(unittest.TestCase):
    def test_pinned_argument_exclusivity(self):
        records()
        data = json.loads(PATH.read_text())
        self.assertTrue(data["api_arguments"])
        with raster.open(PATH.parent / data["cases"][0]["source_file"]) as source:
            for case in data["api_arguments"]:
                out = np.full(case["shape"], 197, dtype="uint8")
                with self.subTest(indexes=case["indexes"]), self.assertRaises({"ValueError": ValueError, "TypeError": TypeError}[case["error"]]):
                    source.read(case["indexes"], out=out, out_shape=case["shape"])
                np.testing.assert_array_equal(out, 197)

    def test_full_pinned_pixels_bands_ranks_strides_identity_and_geometry(self):
        for case in records():
            height, width = case["output_hw"]
            if not height or not width:
                continue
            expected = np.asarray(case["expected"], dtype=case["dtype"])
            bands = expected.shape[0]
            selections = (None, 1, (1,), (bands, 1, bands))
            window = raster.windows.Window(*map(float, case["window"]))
            with raster.open(PATH.parent / case["source_file"]) as source:
                for indexes in selections:
                    selected = tuple(range(bands)) if indexes is None else (indexes - 1,) if isinstance(indexes, int) else tuple(i-1 for i in indexes)
                    oracle = expected[list(selected)]
                    for packing in ("bsq", "bip"):
                        with self.subTest(case=case["id"], indexes=indexes, packing=packing):
                            count = len(selected)
                            shape = (count, height+2, width*2+3) if packing == "bsq" else (height+2, width*2+3, count)
                            storage = np.full(shape, 197, dtype=case["dtype"])
                            logical = storage if packing == "bsq" else storage.transpose(2, 0, 1)
                            view = logical[:, 1:height+1, 1:width*2+1:2]
                            touched = np.zeros_like(logical, dtype=bool)
                            touched[:, 1:height+1, 1:width*2+1:2] = True
                            out = view[0] if isinstance(indexes, int) else view
                            wanted = oracle[0] if isinstance(indexes, int) else oracle
                            actual, receipt = source.read(indexes, window=window, out=out,
                                image=case.get("image_index", 0),
                                boundless=case["boundless"], fill_value=float(case["fill"]) if case["fill"] is not None else None,
                                resampling=getattr(raster.enums.Resampling, case["method"]), return_receipt=True)
                            self.assertIs(actual, out)
                            self.assertEqual(receipt.image_index, case.get("image_index", 0))
                            self.assertEqual(receipt.source_resolution_shape, tuple(case["source_hw"]))
                            executed = "nearest" if 1 in case["source_hw"] else case["method"]
                            self.assertEqual(receipt.resampling, executed)
                            np.testing.assert_allclose(actual, wanted, rtol=0, atol=case["atol"], equal_nan=True)
                            np.testing.assert_array_equal(logical[~touched], 197)
                            self.assertEqual(receipt.requested_window, window.flatten())
                            self.assertEqual(receipt.effective_window, tuple(float(Fraction(v)) for v in case["effective"]))
                            np.testing.assert_allclose(receipt.destination_to_source,
                                [float(Fraction(v)) for v in case["coordinate_map"]], rtol=0, atol=1e-14)
                            # The window contract requires geometric coverage independently of fill equality.
                            x, y, w, h = map(Fraction, case["window"])
                            sh, sw = case["source_hw"]
                            clipped = (max(0, min(x, sw)), max(0, min(y, sh)),
                                       max(0, min(x+w, sw))-max(0, min(x, sw)),
                                       max(0, min(y+h, sh))-max(0, min(y, sh)))
                            self.assertEqual(receipt.coverage_window, tuple(map(float, clipped)))
                            roi = case["donor_roi"]
                            if roi is None:
                                self.assertIsNone(receipt.decode_window)
                                self.assertEqual(receipt.storage_read_bytes, 0)
                                self.assertEqual(receipt.decoded_bytes, 0)
                                self.assertEqual(receipt.codec, "none")
                                self.assertEqual(receipt.decoder_partitions_effective, 0)
                            else:
                                dx, dy, dw, dh = receipt.decode_window
                                x, y, w, h = roi
                                self.assertLessEqual(dx, x)
                                self.assertLessEqual(dy, y)
                                self.assertGreaterEqual(dx+dw, x+w)
                                self.assertGreaterEqual(dy+dh, y+h)
                                self.assertGreater(receipt.decoded_bytes, 0)

    def test_reference_manifest_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = json.loads(MANIFEST.read_text())
            for name in manifest["files"]:
                shutil.copyfile(PATH.parent / name, directory / name)
            shutil.copyfile(MANIFEST, directory / MANIFEST.name)
            verify_provenance(directory)
            data = json.loads((directory / PATH.name).read_text())
            data["cases"][0]["expected"][0][0][0] += 1
            (directory / PATH.name).write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                verify_provenance(directory)
            (directory / PATH.name).unlink()
            with self.assertRaises(FileNotFoundError):
                verify_provenance(directory)

    def test_capability_refusals_precede_output_mutation(self):
        case = records()[0]
        with raster.open(PATH.parent / case["source_file"]) as source:
            for window, shape, boundless, method, fill in (
                ((.25, 0, 2, 2), (2, 2), True, "nearest", None),
                ((0, 0, 2, 2), (2, 2), True, "bilinear", None),
                ((.25, .25, 4, 2), (4, 2), False, "bilinear", None),
                ((.25, .25, 2, 4), (2, 4), False, "bilinear", None),
                ((-1, 0, 5, 2), (2, 2), False, "bilinear", None),
                ((0, 0, 0, 2), (2, 2), False, "nearest", None),
            ):
                out = np.full(shape, 197, dtype=case["dtype"])
                with self.subTest(window=window, shape=shape, method=method, fill=fill):
                    with self.assertRaises(raster.UnsupportedError) as caught:
                        source.read(1, window=raster.windows.Window(*window), out=out, boundless=boundless,
                                    resampling=getattr(raster.enums.Resampling, method), fill_value=fill)
                    self.assertEqual(caught.exception.code, 2)
                    np.testing.assert_array_equal(out, 197)

    def test_boundless_lossy_fills_convert_without_changing_stored_samples(self):
        from scripts.dtype_model import converted

        case = records()[0]
        stored = np.asarray(case["source_values"], dtype=case["dtype"])[0, :2, 0]
        with raster.open(PATH.parent / case["source_file"]) as source:
            for fill in (.5, 256):
                out = np.full((2,2), 197, case["dtype"])
                expected = np.empty_like(out)
                expected[:,0] = converted(fill, case["dtype"])
                expected[:,1] = stored
                self.assertIs(source.read(1, window=raster.windows.Window(-1,0,2,2), out=out,
                    boundless=True, fill_value=fill), out)
                np.testing.assert_array_equal(out, expected)

    def test_bounded_fill_preserves_undeclared_valid_fill_equal_samples(self):
        case = records()[0]
        self.assertIsNone(case["nodata"])
        expected = np.asarray(case["source_values"], dtype=case["dtype"])[0, :2, :2]
        with raster.open(PATH.parent / case["source_file"]) as source:
            out = np.full((2, 2), 197, dtype=case["dtype"])
            self.assertIs(source.read(1, window=raster.windows.Window(0, 0, 2, 2), out=out, fill_value=17), out)
            np.testing.assert_array_equal(out, expected)
            masks = np.empty((2, 2), dtype="uint8")
            source.read_masks(1, window=raster.windows.Window(0, 0, 2, 2), out=masks)
            np.testing.assert_array_equal(masks, 255)

    def test_cancelled_outside_fill_and_decode_failure_preserve_output(self):
        case = records()[0]
        with raster.open(PATH.parent / case["source_file"]) as source, raster.io.ReadCancellation() as cancellation:
            cancellation.cancel()
            out = np.full((2, 3), 197, dtype=case["dtype"])
            with self.assertRaises(raster.io.ReadBatchError) as caught:
                source.read(1, window=raster.windows.Window(-9, 0, 3, 2), boundless=True,
                            out=out, cancellation=cancellation)
            self.assertEqual(caught.exception.code, 4)
            self.assertEqual(caught.exception.receipt.completion, raster.io.ReadBatchCompletion.CANCELLED)
            np.testing.assert_array_equal(out, 197)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "truncated.tif"
            shutil.copyfile(PATH.parent / case["source_file"], path)
            with raster.open(path) as source:
                path.write_bytes(b"")
                out = np.full((2, 3), 197, dtype=case["dtype"])
                with self.assertRaises(raster.io.ReadBatchError) as caught:
                    source.read(1, window=raster.windows.Window(.75, .25, 2.5, 2.5), out=out)
                self.assertEqual(caught.exception.code, 4)
                self.assertEqual(caught.exception.receipt.completion, raster.io.ReadBatchCompletion.FAILED)
                np.testing.assert_array_equal(out, 197)

    def test_lossy_fills_use_binary64_carrier_and_wrong_scalars_precede_writes(self):
        from scripts.dtype_model import converted
        sources = {case["dtype"]: case for case in records() if not case.get("image_index")}
        for dtype, fill in (("uint16", -1), ("int16", -32769), ("int32", 2147483648),
                            ("int16", .5), ("float32", .1), ("float32", 1e39), ("uint8", float("nan")),
                            ("float64", 2**53+1), ("float64", np.int64(2**53+1)),
                            ("float64", np.float32(.1)), ("float64", np.float64(.1))):
            with self.subTest(dtype=dtype, fill=fill), raster.open(PATH.parent / sources[dtype]["source_file"]) as source:
                out = np.full((2, 3), 197, dtype=dtype)
                self.assertIs(source.read(1, window=raster.windows.Window(-9, 0, 3, 2), boundless=True,
                    out=out, fill_value=fill), out)
                expected = np.full(out.shape, converted(float(fill), dtype), dtype=dtype)
                np.testing.assert_array_equal(out, expected)
        with raster.open(PATH.parent / sources["float64"]["source_file"]) as source:
            out = np.full((2, 3), 197, dtype="float64")
            source.read(1, window=raster.windows.Window(-9, 0, 3, 2), boundless=True,
                        out=out, fill_value=2**53)
            np.testing.assert_array_equal(out, 2**53)
            out.fill(197)
            with self.assertRaises(OverflowError):
                source.read(1, window=raster.windows.Window(-9, 0, 3, 2), boundless=True,
                            out=out, fill_value=2**2000)
            np.testing.assert_array_equal(out, 197)
            for fill in ("0", [0], np.array(0)):
                with self.subTest(fill=repr(fill)), self.assertRaises(TypeError):
                    source.read(1, window=raster.windows.Window(-9, 0, 3, 2), boundless=True,
                                out=out, fill_value=fill)
                np.testing.assert_array_equal(out, 197)

    def test_other_real_fill_types_refuse_before_writes(self):
        from decimal import Decimal
        from numbers import Real

        @Real.register
        class OtherReal:
            def __float__(self):
                return .5

        case = next(c for c in records() if c["dtype"] == "float64" and not c.get("image_index"))
        with raster.open(PATH.parent / case["source_file"]) as source:
            for fill in (Fraction(1, 10), Fraction(1, 2), OtherReal(), Decimal(".5"), np.bool_(True)):
                with self.subTest(fill=type(fill).__name__, allocating_empty=True), self.assertRaises(TypeError):
                    source.read(1, window=raster.windows.Window(0, 0, 0, 1), out_dtype="float64", fill_value=fill)
                for boundless in (False, True):
                    for into in (False, True):
                        out = np.full((2, 2), 197, "float64")
                        window = raster.windows.Window(-9 if boundless else 0, 0, 2, 2)
                        with self.subTest(fill=type(fill).__name__, boundless=boundless, into=into):
                            with self.assertRaises(TypeError):
                                if into:
                                    source.read(out=out, indexes=1, window=window,
                                                     boundless=boundless, fill_value=fill)
                                else:
                                    source.read(1, out=out, window=window,
                                                boundless=boundless, fill_value=fill)
                            np.testing.assert_array_equal(out, 197)

    def test_resource_limits_and_invalid_arguments_precede_writes(self):
        case = records()[0]
        with raster.open(PATH.parent / case["source_file"]) as source:
            out = np.full((3, 2, 3), 197, dtype=case["dtype"])
            for indexes in (None, (3, 1, 3)):
                with self.subTest(indexes=indexes), self.assertRaises(raster.CugeoRasterError) as caught:
                    source.read(indexes, window=raster.windows.Window(.75, .25, 2.5, 2.5),
                                out=out, memory_budget_bytes=1)
                self.assertEqual(caught.exception.code, 8)
                np.testing.assert_array_equal(out, 197)
            for boundless in (None, 0, "true"):
                with self.subTest(boundless=boundless), self.assertRaises(TypeError):
                    source.read(out=out, boundless=boundless)
                np.testing.assert_array_equal(out, 197)
            with self.assertRaises(ValueError):
                source.read(out=out, out_shape=out.shape)
            np.testing.assert_array_equal(out, 197)
