# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent pinned GDAL pixels and complete-CRS coordinates for CUDA tests."""
import json
import sys
import numpy as np
from osgeo import gdal, osr

gdal.UseExceptions()
if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
    raise RuntimeError("GDAL3.8.4 required")
gdal.SetConfigOption("PROJ_NETWORK", "OFF")
request = json.load(sys.stdin)
answers = []
for case in request:
    dtype = {"U8": gdal.GDT_Byte, "U16": gdal.GDT_UInt16, "F32": gdal.GDT_Float32}[case["dtype"]]
    npdtype = {"U8": np.uint8, "U16": np.uint16, "F32": np.float32}[case["dtype"]]
    h, w, bands = case["shape"]
    source = gdal.GetDriverByName("MEM").Create("", w, h, bands, dtype)
    source.SetGeoTransform(case["source_transform"])
    source_srs = osr.SpatialReference()
    source_srs.SetFromUserInput(case["source_crs"])
    source.SetSpatialRef(source_srs)
    values = np.asarray(case["pixels"], dtype=npdtype).reshape(h, w, bands)
    for band in range(bands):
        source.GetRasterBand(band + 1).WriteArray(values[:, :, band])
    dh, dw = case["destination_shape"]
    destination = gdal.GetDriverByName("MEM").Create("", dw, dh, bands, dtype)
    destination.SetGeoTransform(case["destination_transform"])
    destination_srs = osr.SpatialReference()
    destination_srs.SetFromUserInput(case["destination_crs"])
    destination.SetSpatialRef(destination_srs)
    for band in range(bands):
        destination.GetRasterBand(band + 1).SetNoDataValue(11)
        destination.GetRasterBand(band + 1).Fill(11)
    algorithm = {"Nearest": gdal.GRA_NearestNeighbour, "Bilinear": gdal.GRA_Bilinear}[case["interpolation"]]
    gdal.ReprojectImage(source, destination, None, None, algorithm, 0, 0)
    pixels = np.moveaxis(destination.ReadAsArray().reshape(bands, dh, dw), 0, -1).reshape(-1).tolist()
    src = osr.SpatialReference()
    dst = osr.SpatialReference()
    src.SetFromUserInput(case["destination_crs"])
    dst.SetFromUserInput(case["source_crs"])
    for crs in (src, dst):
        crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    coordinates = []
    transform = osr.CoordinateTransformation(src, dst)
    for x, y in case.get("queries", []):
        coordinates.append(list(transform.TransformPoint(x, y)[:2]))
    answers.append({"pixels": pixels, "coordinates": coordinates})
if not answers or any(not a["pixels"] for a in answers):
    raise RuntimeError("empty GDAL comparison population")
json.dump(answers, sys.stdout, allow_nan=False)
