# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier native source discovery and independent JP2/SAFE fixture integrity.

These checks establish no device mask execution. dataset-mask-contract.md owns
the distinction between optional source nodata, saturation and byte validity.
"""

import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

from cugeo.raster import CugeoRasterError, UnsupportedError, io
from cugeo.raster.io.jpeg2000 import Jpeg2000Source
from cugeo.raster.io._jpeg2000_masks import mask_source
from cugeo.raster.io.sentinel2 import Sentinel2Product
from scripts.fixture_manifest import verify_manifest
from scripts.generate_jpeg2000_mask_fixtures import generate

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "tests/data/jpeg2000_masks"


class Jpeg2000MaskSources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.facts = json.loads((CORPUS / "oracles.json").read_text())

    def test_impossible_allocating_masks_refuse_before_cupy_and_cuda(self):
        import subprocess
        import sys
        import textwrap
        program = textwrap.dedent("""
            import ctypes as ct,json,sys
            from cugeo.raster import io,_core,CugeoRasterError
            assert 'cupy' not in sys.modules
            features=_core.capabilities()
            expected=5 if not features['cuda'] else 2 if not features['nvjpeg2k'] else 8
            codes=[]
            with io.open('tests/data/jpeg2000_masks/native_nodata.jp2') as reader:
             for stream in (None,1):
              for dataset in (False,True):
               options=dict(out_shape=(1024,1024) if dataset else (3,1024,1024),
                            memory_budget_bytes=1,stream=stream)
               try: reader.dataset_mask(**options) if dataset else reader.read_masks([3,1,3],**options)
               except CugeoRasterError as error: assert error.code==expected;codes.append(error.code)
               else: raise AssertionError('missing resource/feature refusal')
               assert 'cupy' not in sys.modules
            if features['cuda'] and features['nvjpeg2k']:
             driver=ct.CDLL('libcuda.so.1');driver.cuCtxGetCurrent.argtypes=[ct.POINTER(ct.c_void_p)]
             context=ct.c_void_p();assert driver.cuCtxGetCurrent(ct.byref(context))==3 and not context.value
            print(json.dumps(codes))
        """)
        result = subprocess.check_output(["uv", "run", "--no-project", "--python", sys.executable,
            "python", "-c", program], text=True, cwd=ROOT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
        self.assertEqual(len(json.loads(result)), 4)

    def test_native_mask_sources_match_independent_flags_and_nodata(self):
        for name, fact in self.facts.items():
            with self.subTest(source=name):
                if name == "alpha":
                    continue
                product = Sentinel2Product(CORPUS / fact["product"]) if "product" in fact else None
                reader = product.open_band("B02", resolution_metres=10) if product else None
                source = reader._require_open() if reader else Jpeg2000Source(CORPUS / fact["path"])
                if product:
                    product.close()
                with source:
                    for band, (flags, nodata) in enumerate(zip(fact["flags"], fact["nodata"], strict=True)):
                        if fact.get("mask_refusal", False):
                            with self.assertRaises(UnsupportedError) as error:
                                mask_source(source, band)
                            self.assertEqual(error.exception.code, 2)
                            continue
                        native = mask_source(source, band)
                        self.assertEqual(native.mask_flags, flags)
                        self.assertEqual(native.kind, 1 if nodata is not None else 0)
                        self.assertEqual(bool(native.has_nodata), nodata is not None)
                        self.assertEqual(native.nodata if native.has_nodata else None, nodata)
                        self.assertEqual((native.storage_image, native.storage_band), (0, band))
                if reader:
                    reader.close()

    def test_ordinary_native_flags_and_host_refusals_without_cuda(self):
        import numpy as np
        from unittest.mock import patch
        with patch("cugeo.raster.io._reader_cuda._current_read_stream", side_effect=AssertionError("unexpected CUDA initialization")):
            for name, fact in self.facts.items():
                if name == "alpha":
                    continue
                with self.subTest(source=name):
                    if "product" in fact:
                        product = Sentinel2Product(CORPUS / fact["product"])
                        reader = product.open_band("B02", resolution_metres=10)
                        product.close()
                    else:
                        reader = io.open(CORPUS / fact["path"])
                    with reader:
                        if fact.get("mask_refusal", False):
                            with self.assertRaises(UnsupportedError) as caught:
                                reader.mask_flag_enums
                            self.assertEqual(caught.exception.code, 2)
                        else:
                            self.assertEqual([sum(map(int, row)) for row in reader.mask_flag_enums], fact["flags"])
                        out = np.full(fact["shape"][1:], 93, dtype="uint8")
                        with self.assertRaises(UnsupportedError) as caught:
                            reader.read_masks(1, out=out)
                        self.assertEqual(caught.exception.code, 2)
                        np.testing.assert_array_equal(out, 93)

    def test_jpeg2000_mask_controls_do_not_reach_tiff_host(self):
        import numpy as np
        with io.open(ROOT / "tests/data/dataset_masks/all_valid.tif") as reader:
            out = np.full((4, 4), 93, dtype="uint8")
            for kwargs in ({"discard_levels": 0}, {"jpeg2000_pool": object()},
                           {"max_compressed_bytes": 1}, {"device_scratch_bytes": 1},
                           {"pinned_scratch_bytes": 1}, {"decoder_partitions": 1}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    reader.read_masks(1, out=out, **kwargs)
                np.testing.assert_array_equal(out, 93)

    def test_embedded_geotiff_pixel_validity_does_not_mask_the_codestream(self):
        for name in (name for name in self.facts if name.startswith("geojp2_") and name != "geojp2_opaque"):
            with self.subTest(source=name), Jpeg2000Source(CORPUS / self.facts[name]["path"]) as source:
                self.assertIsNotNone(source.georeference.transform)
                for band in range(source.info.components):
                    value = mask_source(source, band)
                    self.assertEqual((value.kind, value.mask_flags, value.has_nodata), (0, 1, 0))

    def test_corrupt_embedded_geotiff_is_io_not_validity_absence(self):
        encoded = (CORPUS / "allvalid_u8.jp2").read_bytes()
        payload = bytes.fromhex("b14bf8bd083d4b43a5ae8cd7d5a6ce03") + b"corrupt geotiff"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "corrupt.jp2"
            path.write_bytes(encoded + struct.pack(">I4s", 8 + len(payload), b"uuid") + payload)
            with self.assertRaises(CugeoRasterError) as error:
                Jpeg2000Source(path)
            self.assertEqual(error.exception.code, 4)

    def test_discovery_is_frozen_at_open_including_failure_and_current_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.jp2"
            shutil.copyfile(CORPUS / "native_nodata.jp2", path)
            pam = Path(str(path) + ".aux.xml")
            pam.write_text('<PAMDataset><PAMRasterBand band="1"><ColorInterp>Alpha</ColorInterp></PAMRasterBand></PAMDataset>')
            with Jpeg2000Source(path) as old:
                pam.unlink()
                for _ in range(2):
                    with self.assertRaises(UnsupportedError) as error:
                        mask_source(old, 0)
                    self.assertEqual(error.exception.code, 2)
            original = Path.cwd()
            try:
                os.chdir(temporary)
                source = Jpeg2000Source("source.jp2")
                pam.write_text('<PAMDataset><PAMRasterBand band="1"><NoDataValue>7</NoDataValue></PAMRasterBand></PAMDataset>')
                os.chdir(ROOT)
                with source:
                    self.assertEqual(mask_source(source, 0).nodata, 0)
                with Jpeg2000Source(path) as refreshed:
                    with self.assertRaises(UnsupportedError) as error:
                        mask_source(refreshed, 0)
                    self.assertEqual(error.exception.code, 2)
            finally:
                os.chdir(original)

    def test_sidecars_pam_errors_and_uninspected_metadata_do_not_become_allvalid(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "source.jp2"
            shutil.copyfile(CORPUS / "allvalid_u8.jp2", path)
            for suffix in [".msk", ".MSK"]:
                sidecar = Path(str(path) + suffix)
                sidecar.write_bytes(b"unqualified mask storage")
                with Jpeg2000Source(path) as source:
                    with self.assertRaises(UnsupportedError) as error:
                        mask_source(source, 0)
                    self.assertEqual(error.exception.code, 2)
                sidecar.unlink()
            pam = Path(str(path) + ".aux.xml")
            for xml in [b"<PAMDataset>", b"\xff", b'<!DOCTYPE PAMDataset [<!ENTITY a "value">]><PAMDataset/>']:
                pam.write_bytes(xml)
                with Jpeg2000Source(path) as source:
                    with self.assertRaises(CugeoRasterError) as error:
                        mask_source(source, 0)
                    self.assertEqual(error.exception.code, 4)
            pam.write_text('<PAMDataset><Metadata><MDI key="QA">65535</MDI></Metadata></PAMDataset>')
            with Jpeg2000Source(path) as source:
                self.assertEqual(mask_source(source, 0).mask_flags, 1)
            pam.unlink()
            original = path.read_bytes()
            for kind, payload in [(b"uuid", bytes(16)), (b"xml ", b"<UnknownValidity/>")]:
                path.write_bytes(original + struct.pack(">I4s", 8 + len(payload), kind) + payload)
                with Jpeg2000Source(path) as source:
                    with self.assertRaises(UnsupportedError) as error:
                        mask_source(source, 0)
                    self.assertEqual(error.exception.code, 2)

    def test_reference_and_provenance_regenerate_exactly(self):
        manifest = verify_manifest(CORPUS / "SOURCE_MANIFEST.json", repository_root=ROOT)
        self.assertTrue(self.facts)
        self.assertEqual({row["id"].removeprefix("jpeg2000-mask.") for row in manifest["fixtures"]}, set(self.facts))
        with tempfile.TemporaryDirectory() as temporary:
            candidate = Path(temporary)
            generate(candidate)
            expected = {p.relative_to(CORPUS): p.read_bytes() for p in CORPUS.rglob("*") if p.is_file()}
            actual = {p.relative_to(candidate): p.read_bytes() for p in candidate.rglob("*") if p.is_file()}
            self.assertEqual(expected.keys(), actual.keys())
            for path in expected:
                with self.subTest(path=path):
                    self.assertEqual(expected[path], actual[path])

    def test_supported_sources_keep_native_sample_schema(self):
        for name, fact in self.facts.items():
            if "product" in fact or name == "alpha":
                continue
            with self.subTest(source=name), Jpeg2000Source(CORPUS / fact["path"]) as source:
                self.assertEqual([source.info.components, source.info.height, source.info.width], fact["shape"])
                self.assertEqual(source.info.dtype.value, fact["dtype"])
                if fact["path"].endswith(".j2k"):
                    self.assertIsNone(source.band_metadata)
                    self.assertEqual(fact["physical_nodata"], [None] * source.info.components)
                else:
                    self.assertIsNotNone(source.band_metadata)
                    self.assertEqual([band.nodata for band in source.band_metadata], fact["physical_nodata"])
                    self.assertEqual([band.color_interpretation for band in source.band_metadata], fact["colorinterp"])

    def test_alpha_source_is_a_typed_capability_refusal_without_cuda(self):
        with self.assertRaises(UnsupportedError) as caught:
            Jpeg2000Source(CORPUS / self.facts["alpha"]["path"])
        self.assertEqual(caught.exception.code, 2)

    def test_safe_nodata_presence_and_saturation_survive_catalog_close(self):
        for name, fact in self.facts.items():
            if "product" not in fact:
                continue
            with self.subTest(source=name):
                product = Sentinel2Product(CORPUS / fact["product"])
                reader = product.open_band("B02", resolution_metres=10)
                product.close()
                with reader:
                    self.assertEqual(reader.nodata, fact["nodata"][0])
                    self.assertEqual(tuple(band.nodata for band in reader.metadata.images[0].band_info), tuple(fact["nodata"]))
                    self.assertEqual(reader.radiometry.saturated, fact["saturated"])
                    self.assertEqual((reader.height, reader.width), tuple(fact["shape"][1:]))


if __name__ == "__main__":
    unittest.main()
