# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full prepared-geometry reference raster runs from decoded resident DN planes.

Sen2VM geometry uses GDAL's image sampler. Source decoding/staging and TIFF
writing have separate wall intervals. No physical geometry or reference image
supplies a runtime source map.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from bench_common import BANDS, eligible, load, save


def write(path, pixels, d):
    from osgeo import gdal, osr
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(int(d['crs'].split(':')[1]))
    image = gdal.GetDriverByName('GTiff').Create(
        str(path), d['width'], d['height'], 1, gdal.GDT_Float32,
        options=['TILED=YES', 'COMPRESS=DEFLATE', 'PREDICTOR=2', 'BIGTIFF=IF_SAFER'])
    image.SetGeoTransform(d['geotransform'])
    image.SetProjection(crs.ExportToWkt())
    image.GetRasterBand(1).SetNoDataValue(0)
    image.GetRasterBand(1).WriteArray(pixels)
    image.FlushCache()


def compare(path, expected, d, mode):
    from osgeo import gdal
    actual, reference = gdal.Open(str(path)), gdal.Open(str(expected))
    assert (actual.RasterXSize, actual.RasterYSize) == (d['width'], d['height'])
    assert actual.GetGeoTransform() == reference.GetGeoTransform() == tuple(d['geotransform'])
    assert actual.GetProjection() == reference.GetProjection()
    assert actual.GetRasterBand(1).GetNoDataValue() == reference.GetRasterBand(1).GetNoDataValue() == 0
    assert actual.GetRasterBand(1).DataType == gdal.GDT_Float32
    assert actual.GetRasterBand(1).GetOverviewCount() == 0
    read = lambda image, y, rows: image.ReadAsArray(0, y, d['width'], rows)
    pixels = bad = masks = nonfinite = valid = 0
    maximum, tolerance = 0., 0. if mode == 'near' else .01
    for y in range(0, d['height'], 256):
        rows = min(256, d['height'] - y)
        a, e = [read(image, y, rows) for image in (actual, reference)]
        difference = np.abs(a.astype(float) - e.astype(float))
        pixels += a.size
        valid += int(np.count_nonzero(a))
        masks += int(np.count_nonzero((a == 0) != (e == 0)))
        bad += int(np.count_nonzero(difference > tolerance))
        nonfinite += int(np.count_nonzero(~np.isfinite(a) | ~np.isfinite(e)))
        maximum = max(maximum, float(difference.max()))
    return {'pixels': pixels, 'valid': valid, 'mask_mismatches': masks,
            'over_tolerance': bad, 'nonfinite': nonfinite, 'maximum_difference_dn': maximum,
            'tolerance_dn': tolerance,
            'passed': pixels == d['width'] * d['height'] and valid > 0 and bad == masks == nonfinite == 0}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--case', type=Path, required=True)
    p.add_argument('--correctness', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    eligible(a.correctness)
    assert not a.output_dir.exists()
    a.output_dir.mkdir(parents=True)
    destinations = load(a.root / 'DESTINATIONS.json')['cases'][a.case.name]['bands']
    assert set(destinations) == set(BANDS)
    from osgeo import gdal, osr
    gdal.UseExceptions()
    gdal.SetConfigOption('GDAL_GEOLOC_USE_TEMP_DATASETS', 'NO')
    assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
    records = []
    pipeline_start = time.perf_counter()
    for band in BANDS:
        d = destinations[band]
        start = time.perf_counter()
        source_file = gdal.Open(d['source_image'])
        assert [source_file.RasterYSize, source_file.RasterXSize] == d['source_shape']
        assert source_file.GetRasterBand(1).DataType == gdal.GDT_UInt16
        pixels = source_file.ReadAsArray().astype(np.float32)
        source_pixels = gdal.GetDriverByName('MEM').Create('', pixels.shape[1], pixels.shape[0], 1, gdal.GDT_Float32)
        source_pixels.GetRasterBand(1).WriteArray(pixels)
        source_pixels.GetRasterBand(1).SetNoDataValue(0)
        source_seconds = time.perf_counter() - start
        start = time.perf_counter()
        grid = next((a.case / 'sen2vm/product.SAFE/GRANULE').glob('*/GEO_DATA/*_' + band + '.tif'))
        metadata = gdal.Open(str(grid)).GetMetadata()
        crs = osr.SpatialReference()
        crs.ImportFromEPSG(4326)
        source_pixels.SetMetadata({
            'SRS': crs.ExportToWkt(), 'X_DATASET': str(grid), 'X_BAND': '1',
            'Y_DATASET': str(grid), 'Y_BAND': '2',
            'PIXEL_OFFSET': str(float(metadata['PIXEL_OFFSET']) + 128),
            'LINE_OFFSET': str(float(metadata['LINE_OFFSET']) + 128),
            'PIXEL_STEP': '256', 'LINE_STEP': '256',
            'GEOREFERENCING_CONVENTION': 'TOP_LEFT_CORNER'}, 'GEOLOCATION')
        preparation_seconds = time.perf_counter() - start
        for mode in ('near', 'bilinear'):
            start = time.perf_counter()
            result = gdal.Warp('', source_pixels, format='MEM', dstSRS=d['crs'],
                outputBounds=d['bounds'], width=d['width'], height=d['height'],
                resampleAlg=mode, overviewLevel='NONE', geoloc=True, errorThreshold=0,
                srcNodata=0, dstNodata=0, outputType=gdal.GDT_Float32,
                warpOptions=['NUM_THREADS=1', 'XSCALE=1', 'YSCALE=1'])
            host = result.ReadAsArray()
            seconds = time.perf_counter() - start
            assert host.shape == (d['height'], d['width']) and host.dtype == np.float32
            path = a.output_dir / f'{band}-{mode}.tif'
            start = time.perf_counter()
            write(path, host, d)
            write_seconds = time.perf_counter() - start
            record = {'band': band, 'filter': mode, 'resident_raster_seconds': seconds,
                      'source_decode_stage_seconds': source_seconds if mode == 'near' else 0.,
                      'raster_preparation_seconds': preparation_seconds if mode == 'near' else 0.,
                      'tiff_write_seconds': write_seconds, 'output': str(path)}
            records.append(record)
            save(a.output_dir / 'stages.json', records)
            print(json.dumps(record), flush=True)
            del result, host
        del source_pixels
    elapsed = time.perf_counter() - pipeline_start
    for record in records:
        d = destinations[record['band']]
        record['comparison'] = compare(Path(record['output']),
            a.case / 'sen2vm' / f"{record['band']}-{record['filter']}.tif", d, record['filter'])
    passed = len(records) == 26 and all(r['comparison']['passed'] for r in records)
    report = {'engine': 'sen2vm', 'id': a.case.name, 'complete': len(records) == 26,
              'passed': passed, 'profiled': False, 'timing_eligible': passed,
              'raster_stage_sum_seconds': sum(r['resident_raster_seconds'] + r['raster_preparation_seconds'] for r in records),
              'caller_raster_decode_write_seconds': elapsed,
              'resident_boundary': 'Prepared geometry nodes and decoded Float32 source '
                  'in CPU MEM for GDAL, to host Float32 outputs; '
                  'includes raster preparation, inverse/projection/sampling and download; '
                  'excludes physical model, source decode/staging, TIFF writes and validation.',
              'cache_policy': 'One fresh process per full granule; no global cache drop. '
                  'Both filters share decoded source.',
              'sampling_owner': 'GDAL 3.8.4 with independent Sen2VM geometry',
              'records': records}
    save(a.output_dir / 'resident-run.json', report)
    assert passed, 'resident route failed full-array comparison'


if __name__ == '__main__':
    main()
