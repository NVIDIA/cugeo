#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render the window how-to's RGB previews from the pinned GDAL reference.

Run through uv with a Python interpreter providing GDAL 3.8.4 and NumPy,
passing --sample with the tutorial's original RGB.byte.tif download.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from osgeo import gdal

from generate_quickstart_previews import PIXELS_SHA256, SAMPLE_SHA256

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, required=True)
    sample = parser.parse_args().sample
    if gdal.VersionInfo() != '3080400':
        raise ValueError('the reference requires GDAL 3.8.4')
    if sha256(sample.read_bytes()).hexdigest() != SAMPLE_SHA256:
        raise ValueError('the source does not match the pinned Rasterio file')
    gdal.UseExceptions()
    gdal.SetConfigOption('GDAL_PAM_ENABLED', 'NO')
    source = gdal.Open(str(sample))
    pixels = source.ReadAsArray()
    if sha256(np.ascontiguousarray(pixels.transpose(1, 2, 0)).tobytes()).hexdigest() != PIXELS_SHA256:
        raise ValueError('the source pixels do not match the tutorial oracle')

    col, row, width, height = 17, 23, 256, 256
    patch = source.ReadAsArray(col, row, width, height)
    np.testing.assert_array_equal(patch, pixels[:, row:row+height, col:col+width])
    scaled = source.ReadAsArray(col, row, width, height, buf_xsize=128,
                                buf_ysize=128, resample_alg=gdal.GRIORA_NearestNeighbour)
    np.testing.assert_array_equal(scaled, patch[:, 1::2, 1::2])
    outlined = pixels.copy()
    color = np.array([255, 64, 64], dtype=np.uint8)[:, None, None]
    for rows, cols in (
        (slice(row, row+2), slice(col, col+width)),
        (slice(row+height-2, row+height), slice(col, col+width)),
        (slice(row, row+height), slice(col, col+2)),
        (slice(row, row+height), slice(col+width-2, col+width)),
    ):
        outlined[:, rows, cols] = color

    for name, array in (('window-source.png', outlined), ('window-patch.png', patch),
                        ('window-scaled.png', scaled)):
        path = ROOT / 'docs/assets' / name
        memory = gdal.GetDriverByName('MEM').Create('', array.shape[2], array.shape[1], 3, gdal.GDT_Byte)
        for band in range(3):
            memory.GetRasterBand(band+1).WriteArray(array[band])
        output = gdal.GetDriverByName('PNG').CreateCopy(str(path), memory)
        output = None
        np.testing.assert_array_equal(gdal.Open(str(path)).ReadAsArray(), array)
        print(f'{path.relative_to(ROOT)}: {array.shape[2]} x {array.shape[1]}')

    c, a, b, f, d, e = source.GetGeoTransform()
    print(f'source transform: Affine({a!r}, {b!r}, {c!r}, {d!r}, {e!r}, {f!r})')
    print(f'window transform: Affine({a!r}, {b!r}, {c+a*col+b*row!r}, {d!r}, {e!r}, {f+d*col+e*row!r})')


if __name__ == '__main__':
    main()
