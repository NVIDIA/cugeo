# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier integrity and source-reference checks for TIFF CUDA mask inputs."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from osgeo import gdal

from scripts import fixture_manifest
from scripts.generate_tiff_cuda_mask_fixtures import observe

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'tests/data/tiff_cuda_masks'


def verify_sources(corpus, document=None):
    if gdal.VersionInfo('RELEASE_NAME') != '3.8.4':
        raise RuntimeError('GDAL 3.8.4 is required')
    document = document or json.loads((corpus/'oracles.json').read_text())
    cases = document['cases']
    if not cases:
        raise ValueError('empty TIFF mask source oracle')
    for name, expected in cases.items():
        actual = observe(corpus/(name+'.tif'))
        for field, value in actual.items():
            if value != expected[field]:
                raise ValueError(f'{name}: reference differs for {field}')


class TiffCudaMaskFixtures(unittest.TestCase):
    def test_manifest_sources_and_regeneration(self):
        manifest = fixture_manifest.verify_manifest(CORPUS/'SOURCE_MANIFEST.json', repository_root=ROOT)
        document = json.loads((CORPUS/'oracles.json').read_text())
        self.assertEqual({row['id'].removeprefix('tiff-cuda-mask.') for row in manifest['fixtures']}, set(document['cases']))
        verify_sources(CORPUS, document)
        subprocess.run([sys.executable, str(ROOT/'scripts/generate_tiff_cuda_mask_fixtures.py'), '--check'], check=True)

    def test_wrong_source_mask_or_original_samples_fail(self):
        original = json.loads((CORPUS/'oracles.json').read_text())
        for field in ('pixels_hex', 'band_masks_hex'):
            candidate = json.loads(json.dumps(original))
            row = candidate['cases']['external_per_band_strip_none']
            values = bytearray.fromhex(row[field][0])
            values[0] ^= 1
            row[field][0] = values.hex()
            with self.assertRaisesRegex(ValueError, field):
                verify_sources(CORPUS, candidate)

    def test_encoded_sidecar_corruption_fails_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = root/'tests/data/tiff_cuda_masks'
            shutil.copytree(CORPUS, corpus)
            (root/'scripts').mkdir()
            shutil.copyfile(ROOT/'scripts/generate_tiff_cuda_mask_fixtures.py', root/'scripts/generate_tiff_cuda_mask_fixtures.py')
            shutil.copyfile(ROOT/'LICENSE', root/'LICENSE')
            sidecar = corpus/'external_shared_tile_deflate.tif.msk'
            data = bytearray(sidecar.read_bytes())
            data[-1] ^= 1
            sidecar.write_bytes(data)
            with self.assertRaises(fixture_manifest.ManifestError):
                fixture_manifest.verify_manifest(corpus/'SOURCE_MANIFEST.json', repository_root=root)


if __name__ == '__main__':
    unittest.main()
