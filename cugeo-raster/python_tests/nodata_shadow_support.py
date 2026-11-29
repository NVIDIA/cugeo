# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private GDAL sources and independent observations for warning qualification."""

from pathlib import Path

import numpy as np
from osgeo import gdal


def fixtures(directory):
    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("GDAL 3.8.4 is required")
    gdal.UseExceptions()
    directory = Path(directory)
    rows, cols = np.indices((19, 33))
    pixels = np.stack([((rows * 17 + cols * 3 + band * 29) % 251 + 1).astype("uint8")
                       for band in range(4)])
    for band in range(4):
        pixels[band, band, band:band+3] = 0
    cases = {}
    for number, (name, colors, nodata, explicit) in enumerate((
            ("shadow", [3, 4, 5, 6], True, False),
            ("explicit", [3, 4, 5, 6], True, "external"),
            ("internal", [3, 4, 5, 6], True, "internal"),
            ("alpha", [3, 4, 5, 6], False, False),
            ("gray_alpha", [1, 6], True, False),
            ("all_valid", [3, 4, 5], False, False))):
        path = directory / f"source-{number}.tif"
        dataset = gdal.GetDriverByName("GTiff").Create(
            str(path), 33, 19, len(colors), gdal.GDT_Byte,
            ["COMPRESS=NONE", "INTERLEAVE=PIXEL", "PHOTOMETRIC=" + ("RGB" if len(colors) > 2 else "MINISBLACK")])
        dataset.SetGeoTransform((10, .01, 0, 20, 0, -.01))
        for band, color in enumerate(colors):
            value = dataset.GetRasterBand(band + 1)
            value.WriteArray(pixels[band])
            value.SetColorInterpretation(color)
            if nodata:
                value.SetNoDataValue(0)
        mask = np.where((rows + cols) % 3, 255, 0).astype("uint8")
        if explicit == "internal":
            gdal.SetThreadLocalConfigOption("GDAL_TIFF_INTERNAL_MASK", "YES")
            try:
                dataset.CreateMaskBand(gdal.GMF_PER_DATASET)
                dataset.GetRasterBand(1).GetMaskBand().WriteArray(mask)
            finally:
                gdal.SetThreadLocalConfigOption("GDAL_TIFF_INTERNAL_MASK", None)
        dataset = None
        if explicit == "external":
            sidecar = gdal.GetDriverByName("GTiff").Create(
                str(path) + ".msk", 33, 19, 1, gdal.GDT_Byte,
                ["COMPRESS=NONE", "INTERLEAVE=PIXEL"])
            sidecar.SetMetadata({f"INTERNAL_MASK_FLAGS_{b + 1}": "2" for b in range(len(colors))})
            sidecar.GetRasterBand(1).WriteArray(mask)
            sidecar = None
        dataset = gdal.Open(str(path))
        cases[name] = dict(path=path, pixels=dataset.ReadAsArray(),
                           masks=np.stack([dataset.GetRasterBand(b + 1).GetMaskBand().ReadAsArray()
                                           for b in range(len(colors))]),
                           flags=[dataset.GetRasterBand(b + 1).GetMaskFlags() for b in range(len(colors))])
        dataset = None
    return cases


def selection(indexes, count):
    return list(range(count)) if indexes is None else [indexes - 1] if isinstance(indexes, int) else [i - 1 for i in indexes]


def selected(values, indexes):
    result = values[selection(indexes, len(values))]
    return result[0] if isinstance(indexes, int) else result


INDEXES = (None, 1, [1], [1, 1], [3, 1], [4])
