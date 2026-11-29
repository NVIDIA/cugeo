# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand GDAL coordinate-bias probe against the native exact-floor contract."""

from affine import Affine
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from osgeo import gdal, osr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if gdal.VersionInfo() != '3080400':
        raise ValueError('GDAL 3.8.4 required')
    os.environ['CUGEO_RASTER_LIBRARY'] = str(args.library.resolve(strict=True))
    from cugeo import raster
    gdal.UseExceptions(); osr.UseExceptions()
    source = np.array([[10., 0., 30.], [10., 0., 30.]], np.float32)
    crs = osr.SpatialReference(); crs.ImportFromEPSG(4326)
    src = gdal.GetDriverByName('MEM').Create('', 3, 2, 1, gdal.GDT_Float32)
    src.SetGeoTransform((0., 1., 0., 0., 0., 1.)); src.SetProjection(crs.ExportToWkt())
    src.GetRasterBand(1).WriteArray(source); src.GetRasterBand(1).SetNoDataValue(0.)
    records = []
    for x in (2. - 2.**-40, 2. - 2.**-20, 2.):
        coordinate = Fraction(x)
        mapped = coordinate.numerator // coordinate.denominator
        expected_native = 30. if mapped == 2 else -999.
        biased = math.floor(x + 1e-10)
        expected_gdal = 30. if biased == 2 else -999.
        transform = (x - .5, 1., 0., 0., 0., 1.)
        for mode, algorithm in (('nearest', gdal.GRA_NearestNeighbour), ('bilinear', gdal.GRA_Bilinear)):
            dst = gdal.GetDriverByName('MEM').Create('', 1, 1, 1, gdal.GDT_Float32)
            dst.SetGeoTransform(transform); dst.SetProjection(crs.ExportToWkt())
            dst.GetRasterBand(1).SetNoDataValue(-999.); dst.GetRasterBand(1).Fill(-999.)
            gdal.ReprojectImage(src, dst, None, None, algorithm)
            actual_gdal = dst.ReadAsArray().item()
            warp_result = raster.warp_affine(source, Affine.from_gdal(*transform),
                destination_shape=(1, 1), resampling=raster.enums.Resampling[mode], source_nodata=0.,
                output_fill=-999., return_status=True)
            actual, validity, status = warp_result.data, warp_result.validity, warp_result.status
            assert actual.item() == expected_native
            assert status.item() == (0 if mapped == 2 else 2)
            assert validity.item() == (mapped == 2)
            assert actual_gdal == expected_gdal
            if mapped == biased:
                assert actual.item() == actual_gdal
            records.append(dict(mode=mode, source_x_hex=x.hex(), exact_source_x=str(coordinate),
                native_floor=mapped, gdal_biased_index=biased, native=actual.item(),
                native_status=status.item(), gdal=actual_gdal, convention_difference=mapped != biased))
    assert records and any(r['convention_difference'] for r in records)
    args.output.write_text(json.dumps(dict(passed=True, tier='on demand', gdal='3.8.4',
        library=str(args.library), library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        records=records), indent=2) + '\n')
    print('PASS', len(records), 'GDAL/native boundary convention records')


if __name__ == '__main__':
    main()
