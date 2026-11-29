# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier integrity and GDAL source-reference checks for mask fixtures."""
import json
import os
import subprocess
import sys
from pathlib import Path
import shutil
import tempfile
import unittest

from osgeo import gdal
from scripts import fixture_manifest
from scripts import generate_dataset_mask_fixtures as generator

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'tests/data/dataset_masks'


def verify_regeneration(corpus):
    cases = json.loads((corpus/'oracles.json').read_text())
    masks = {name: case['dataset_mask'] for name, case in cases.items()}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        candidate = root/'tests/data/dataset_masks'
        (root/'scripts').mkdir()
        shutil.copyfile(ROOT/'scripts/generate_dataset_mask_fixtures.py', root/'scripts/generate_dataset_mask_fixtures.py')
        shutil.copyfile(ROOT/'LICENSE', root/'LICENSE')
        generator.generate(candidate, dataset_masks=masks)
        generated = json.loads((candidate/'oracles.json').read_text())
        for name, case in generated.items():
            band_masks = case['band_masks']
            if case['mask_flags'][0] & gdal.GMF_PER_DATASET:
                model = band_masks[0]
            elif case['shape'][0] == 4 and case['color_interpretations'][0] == 'Red':
                model = band_masks[3]
            else:
                model = [[255 if any(band[y][x] for band in band_masks) else 0
                          for x in range(case['shape'][2])] for y in range(case['shape'][1])]
            if model != masks[name]:
                raise ValueError(f'dataset-mask model mismatch: {name}')
        expected = {p.name: p.read_bytes() for p in corpus.iterdir() if p.is_file() and p.name != 'README.md'}
        actual = {p.name: p.read_bytes() for p in candidate.iterdir() if p.is_file()}
        if expected != actual:
            changed = set(expected) ^ set(actual) | {n for n in expected.keys() & actual.keys() if expected[n] != actual[n]}
            raise ValueError(f'fixture or provenance mismatch: {sorted(changed)}')


class DatasetMaskFixtures(unittest.TestCase):
    def test_manifest_and_reference_observations(self):
        self.assertEqual(gdal.VersionInfo('RELEASE_NAME'), '3.8.4')
        manifest = fixture_manifest.verify_manifest(CORPUS/'SOURCE_MANIFEST.json', repository_root=ROOT)
        cases = json.loads((CORPUS/'oracles.json').read_text())
        self.assertTrue(cases)
        self.assertEqual({row['id'].removeprefix('dataset-mask.') for row in manifest['fixtures']}, set(cases))
        gdal.UseExceptions()
        for row in manifest['fixtures']:
            name = row['id'].removeprefix('dataset-mask.')
            expected = cases[name]
            with self.subTest(case=name):
                self.assertEqual(row['oracle']['producer']['version'], '3.8.4')
                self.assertEqual(row['oracle']['options']['dataset_mask_wrapper'], 'Rasterio 1.3.10')
                self.assertEqual(row['oracle']['options']['dataset_mask_linked_gdal'], '3.8.4')
                ds = gdal.OpenEx(str(CORPUS/row['artifact']['path']), gdal.OF_RASTER, allowed_drivers=['GTiff'])
                self.assertEqual([ds.RasterCount, ds.RasterYSize, ds.RasterXSize], expected['shape'])
                for i in range(ds.RasterCount):
                    band = ds.GetRasterBand(i+1)
                    self.assertEqual(band.ReadRaster().hex(), expected['pixels_hex'][i])
                    self.assertEqual(band.GetMaskBand().ReadAsArray().tolist(), expected['band_masks'][i])
                    self.assertEqual(band.GetMaskFlags(), expected['mask_flags'][i])
                    self.assertEqual(band.GetOverviewCount(), len(expected['overviews']))
                    for j, overview in enumerate(expected['overviews']):
                        ov = band.GetOverview(j)
                        self.assertEqual([ov.YSize, ov.XSize], overview['shape'])
                        self.assertEqual(ov.ReadRaster().hex(), overview['pixels_hex'][i])
                        self.assertEqual(ov.GetMaskBand().ReadAsArray().tolist(), overview['band_masks'][i])
                        self.assertEqual(ov.GetMaskFlags(), overview['mask_flags'][i])
                if 'unrelated_directory' in expected:
                    expected_page = expected['unrelated_directory']
                    page = gdal.Open(f"GTIFF_DIR:{expected_page['directory']}:{CORPUS/row['artifact']['path']}")
                    band = page.GetRasterBand(1)
                    self.assertEqual([page.RasterYSize, page.RasterXSize], expected_page['shape'])
                    self.assertEqual(band.ReadRaster().hex(), expected_page['pixels_hex'])
                    self.assertEqual(band.GetMaskBand().ReadAsArray().tolist(), expected_page['band_mask'])
                    self.assertEqual(band.GetMaskFlags(), expected_page['mask_flags'])

    def test_reference_distinguishes_validity_sources(self):
        c = json.loads((CORPUS/'oracles.json').read_text())
        self.assertEqual(c['all_valid']['band_masks'][0][0][0], 255)
        self.assertEqual(c['nodata']['band_masks'][0][0][:3], [0, 255, 0])
        self.assertEqual(c['nodata']['band_masks'][1][0][:3], [255, 0, 0])
        self.assertEqual(c['nodata']['dataset_mask'][0][:3], [255, 255, 0])
        self.assertEqual(c['nan_nodata']['band_masks'][0][0][:2], [0, 255])
        self.assertEqual(c['undeclared_nan']['band_masks'][0][0][:2], [255, 255])
        self.assertEqual(c['internal']['band_masks'], c['internal_external_conflict']['band_masks'])
        self.assertEqual(c['shared_sidecar']['dataset_mask'][0][:3], [128, 0, 255])
        self.assertEqual(c['shared_sidecar']['band_masks'][0], c['shared_sidecar']['band_masks'][1])
        self.assertNotEqual(c['per_band_sidecar']['band_masks'][0], c['per_band_sidecar']['band_masks'][1])
        self.assertEqual(c['alpha_u8']['dataset_mask'][0], [0, 1, 128, 255])
        self.assertEqual(c['alpha_u16']['dataset_mask'][0], [0, 1, 1, 1, 127, 255])
        self.assertEqual(c['alpha_nodata']['mask_flags'], [8, 8, 8, 8])
        self.assertEqual(c['unrelated_directory']['mask_flags'], [8, 8])
        self.assertEqual(c['unrelated_directory']['unrelated_directory']['mask_flags'], 1)
        self.assertEqual(bytes.fromhex(c['unrelated_directory']['unrelated_directory']['pixels_hex'])[:4], bytes([0, 9, 0, 9]))
        uncompressed = c['internal_uncompressed']['directories'][1]
        self.assertEqual((uncompressed['sample_bits'], uncompressed['compression']), (1, 'none'))
        self.assertEqual(c['internal']['directories'][1]['compression'], 'deflate')
        self.assertEqual(c['internal_overview']['directories'][3]['associated_image'], 3)
        self.assertTrue(c['internal_overview']['overviews'])

    def test_registered_regeneration_and_dataset_model(self):
        verify_regeneration(CORPUS)

    def test_dataset_mask_and_provenance_corruption_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'tests/data/dataset_masks'
            shutil.copytree(CORPUS, target)
            (root/'scripts').mkdir()
            shutil.copyfile(ROOT/'scripts/generate_dataset_mask_fixtures.py', root/'scripts/generate_dataset_mask_fixtures.py')
            shutil.copyfile(ROOT/'LICENSE', root/'LICENSE')
            verify_regeneration(target)
            cases = json.loads((target/'oracles.json').read_text())
            cases['per_band_sidecar']['dataset_mask'][0] = [0] * cases['per_band_sidecar']['shape'][2]
            (target/'oracles.json').write_text(json.dumps(cases, indent=2, allow_nan=False)+'\n')
            generator.manifest(target, cases)
            fixture_manifest.verify_manifest(target/'SOURCE_MANIFEST.json', repository_root=root)
            with self.assertRaisesRegex(ValueError, 'dataset-mask model mismatch'):
                verify_regeneration(target)
            shutil.copyfile(CORPUS/'oracles.json', target/'oracles.json')
            shutil.copyfile(CORPUS/'SOURCE_MANIFEST.json', target/'SOURCE_MANIFEST.json')
            manifest = json.loads((target/'SOURCE_MANIFEST.json').read_text())
            manifest['fixtures'][0]['source']['provenance']['revision'] = 'altered-revision'
            (target/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest, indent=2)+'\n')
            fixture_manifest.verify_manifest(target/'SOURCE_MANIFEST.json', repository_root=root)
            with self.assertRaisesRegex(ValueError, 'provenance mismatch'):
                verify_regeneration(target)

    @unittest.skipUnless(os.environ.get('CUGEO_RASTERIO_MASK_PYTHON'), 'separate Rasterio reference interpreter not configured')
    def test_rasterio_full_regeneration(self):
        subprocess.run([sys.executable, str(ROOT/'scripts/generate_dataset_mask_fixtures.py'),
                        '--rasterio-python', os.environ['CUGEO_RASTERIO_MASK_PYTHON'], '--check'], check=True)

    def test_corrupt_mask_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'tests/data/dataset_masks'
            shutil.copytree(CORPUS, target)
            (root/'scripts').mkdir()
            shutil.copyfile(ROOT/'scripts/generate_dataset_mask_fixtures.py', root/'scripts/generate_dataset_mask_fixtures.py')
            shutil.copyfile(ROOT/'LICENSE', root/'LICENSE')
            mask = target/'shared_sidecar.tif.msk'
            data = bytearray(mask.read_bytes())
            data[-1] ^= 1
            mask.write_bytes(data)
            with self.assertRaises(fixture_manifest.ManifestError):
                fixture_manifest.verify_manifest(target/'SOURCE_MANIFEST.json', repository_root=root)


if __name__ == '__main__':
    unittest.main()
