# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned independent file samples; invoked with the GDAL reference interpreter."""

import hashlib
import json
from pathlib import Path
import sys
from fractions import Fraction as F
from math import floor

from osgeo import gdal, osr
import numpy as np


def file_suggestion(dataset, pixels, output):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.generate_geolocation_planning import suggested_output, value

    height, width = pixels.shape[-2:]
    s, t = np.array([width*.75, width*.25]), np.array([height*.25, height*.75])
    fields = (np.broadcast_to(s, (2, 2)).copy(), t[:, None]*(1+s[None, :]/1024))
    paths = []
    for label, field in zip(('x', 'y'), fields):
        path = output / f'planning-{label}.tif'
        coordinate = gdal.GetDriverByName('GTiff').Create(str(path), 2, 2, 1, gdal.GDT_Float64)
        coordinate.GetRasterBand(1).WriteArray(field)
        coordinate = None
        paths.append(str(path))
    source = gdal.GetDriverByName('VRT').CreateCopy(str(output/'planning-source.vrt'), dataset)
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32631)
    source.SetMetadata(dict(X_DATASET=paths[0], Y_DATASET=paths[1], X_BAND='1', Y_BAND='1',
        SRS=crs.ExportToWkt(), PIXEL_OFFSET=str(width), LINE_OFFSET='0',
        PIXEL_STEP=str(-width/2), LINE_STEP=str(height/2), GEOREFERENCING_CONVENTION='PIXEL_CENTER'),
        'GEOLOCATION')
    source.FlushCache()
    with gdal.config_options({'GDAL_GEOLOC_INVERSE_METHOD': 'BACKMAP',
                              'GDAL_GEOLOC_USE_MAX_ACCURACY': 'YES'}):
        result = suggested_output(gdal, source, ['SRC_METHOD=GEOLOC_ARRAY', 'DST_SRS=EPSG:32631',
            'GEOLOC_BACKMAP_OVERSAMPLE_FACTOR=1.3', 'GEOLOC_USE_TEMP_DATASETS=NO'])
    assert result is not None and result['usable'], ('unusable GDAL file suggestion', result)
    transform = list(map(value, result['transform']))
    transform[1] *= result['width']/4
    transform[5] *= result['height']/2
    return {'raw': result, 'shape': [2, 4], 'transform': transform}


def formats(output):
    assert gdal.VersionInfo("RELEASE_NAME") == "3.8.4"
    gdal.UseExceptions()
    output.mkdir(parents=True, exist_ok=True)
    height, width = 1025, 1537
    rows, columns = np.indices((height, width), dtype=np.int64)
    x = F(3, 4) + F(999, 4) * F(7, 2)
    y = (F(751, 4) + F(1251, 4)) / (1 + x / 1024)
    left, top = floor(x-F(1, 2)), floor(y-F(1, 2))
    records = []
    for dtype, native, nodata in ((np.uint8, gdal.GDT_Byte, 255),
                                  (np.uint16, gdal.GDT_UInt16, 65535),
                                  (np.float32, gdal.GDT_Float32, -99999)):
        if dtype == np.float32:
            values = np.stack([(rows-2*columns+17*b)/1024 for b in range(3)]).astype(dtype)
        else:
            modulus = 251 if dtype == np.uint8 else 60000
            values = np.stack([(197*rows+101*columns+5903*b) % modulus
                               for b in range(3)]).astype(dtype)
        values[:, top:top+2, left:left+2] = nodata
        for compression in ('NONE', 'DEFLATE', 'LZW'):
            path = output / f'{np.dtype(dtype).name}-{compression.lower()}.tif'
            dataset = gdal.GetDriverByName('GTiff').Create(str(path), width, height, 3, native,
                options=['TILED=YES', 'BLOCKXSIZE=64', 'BLOCKYSIZE=64',
                         f'COMPRESS={compression}'])
            assert dataset is not None
            for band in range(3):
                dataset.GetRasterBand(band+1).SetNoDataValue(nodata)
                dataset.GetRasterBand(band+1).WriteArray(values[band])
            dataset = None
            dataset = gdal.Open(str(path))
            actual = dataset.ReadAsArray()
            np.testing.assert_array_equal(actual, values)
            np.save(path.with_suffix('.npy'), actual)
            records.append({'path': str(path), 'shape': list(actual.shape),
                'dtype': str(actual.dtype), 'nodata': nodata, 'compression': compression,
                'samples': int(actual.size), 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    (output / 'formats.json').write_text(json.dumps({
        'gdal': gdal.VersionInfo('RELEASE_NAME'), 'gdal_module': gdal.__file__,
        'numpy': np.__version__, 'records': records,
        'mapped_gdal': sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                               if '/libgdal.so' in line}),
    }, indent=2) + '\n')


def jpeg2000(source, output):
    assert gdal.VersionInfo('RELEASE_NAME') == '3.8.4'
    gdal.UseExceptions()
    output.mkdir(parents=True, exist_ok=False)
    dataset = gdal.Open(str(source))
    assert dataset is not None
    expected = dataset.ReadAsArray()
    assert expected.ndim == 3 and expected.shape[0] == 3 and expected.size > 0
    georeference = dict(transform=dataset.GetGeoTransform(),
        epsg=dataset.GetSpatialRef().GetAuthorityCode(None),
        projection=dataset.GetProjection())
    source_band_metadata = [dict(nodata=dataset.GetRasterBand(i).GetNoDataValue(),
                                color=dataset.GetRasterBand(i).GetColorInterpretation(),
                                mask_flags=dataset.GetRasterBand(i).GetMaskFlags())
                            for i in range(1, dataset.RasterCount+1)]
    path = output / 'source.jp2'
    driver = gdal.GetDriverByName('JP2OpenJPEG')
    assert driver is not None
    options = ['REVERSIBLE=YES', 'QUALITY=100', 'YCC=NO', 'YCBCR420=NO',
               'GeoJP2=YES', 'GMLJP2=NO']
    with gdal.config_option('GDAL_PAM_ENABLED', 'NO'):
        encoded = driver.CreateCopy(str(path), dataset, options=options)
        assert encoded is not None
        encoded = None
        reopened = gdal.Open(str(path))
        assert reopened is not None
        actual = reopened.ReadAsArray()
        assert reopened.GetGeoTransform() == dataset.GetGeoTransform()
        assert reopened.GetSpatialRef().IsSame(dataset.GetSpatialRef())
        band_metadata = [dict(nodata=reopened.GetRasterBand(i).GetNoDataValue(),
                              color=reopened.GetRasterBand(i).GetColorInterpretation(),
                              mask_flags=reopened.GetRasterBand(i).GetMaskFlags())
                         for i in range(1, reopened.RasterCount+1)]
        assert [band['nodata'] for band in band_metadata] == [
            band['nodata'] for band in source_band_metadata]
        assert [band['mask_flags'] for band in band_metadata] == [
            band['mask_flags'] for band in source_band_metadata]
    np.testing.assert_array_equal(actual, expected)
    np.save(output / 'expected.npy', expected)
    (output / 'reference.json').write_text(json.dumps(dict(
        gdal=gdal.VersionInfo('RELEASE_NAME'), gdal_module=gdal.__file__,
        numpy=np.__version__, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        jpeg2000_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        expected_sha256=hashlib.sha256((output / 'expected.npy').read_bytes()).hexdigest(),
        georeference=georeference, source_band_metadata=source_band_metadata,
        band_metadata=band_metadata, creation_options=options,
        samples=int(expected.size), shape=list(expected.shape), dtype=str(expected.dtype)), indent=2))


def main():
    if len(sys.argv) == 4 and sys.argv[1] == '--jpeg2000':
        jpeg2000(Path(sys.argv[2]), Path(sys.argv[3]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == '--formats':
        formats(Path(sys.argv[2]))
        return
    assert gdal.VersionInfo("RELEASE_NAME") == "3.8.4"
    gdal.UseExceptions()
    source, output = map(Path, sys.argv[1:])
    dataset = gdal.Open(str(source))
    assert dataset is not None
    pixels = dataset.ReadAsArray()
    assert pixels.size > 0
    osr.UseExceptions()
    projected, geographic = osr.SpatialReference(), osr.SpatialReference()
    projected.ImportFromEPSG(32631)
    geographic.ImportFromEPSG(4326)
    for crs in (projected, geographic):
        crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    height, width = pixels.shape[-2:]
    s, t = .45 * width, .55 * height
    center = osr.CoordinateTransformation(projected, geographic).TransformPoint(
        500000 + s / 32, 5000000 + t * (1 + s / 1024) / 32)
    delta = 2e-5
    transform = [center[0]-1.5*delta, delta, 0, center[1]+delta, 0, -delta]
    queries = [[transform[0]+(column+.5)*delta, transform[3]-(row+.5)*delta]
               for row in range(2) for column in range(3)]
    coordinates = osr.CoordinateTransformation(geographic, projected).TransformPoints(queries)
    assert len(coordinates) == len(queries) > 0 and np.isfinite(coordinates).all()
    suggestion = file_suggestion(dataset, pixels, output)
    np.save(output / "reference.npy", pixels)
    (output / "reference.json").write_text(json.dumps({
        "gdal": gdal.VersionInfo("RELEASE_NAME"), "gdal_module": gdal.__file__,
        "numpy": np.__version__, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "samples": int(pixels.size), "shape": list(pixels.shape),
        "dtype": str(pixels.dtype),
        "nonidentity": {"transform": transform, "shape": [2, 3],
                        "queries": queries, "projected_coordinates": coordinates},
        "suggested_file_grid": suggestion,
        "mapped_gdal": sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                               if '/libgdal.so' in line}),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
