# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic SAFE solar grids and GDAL DEMs for independent geometry checks."""

import shutil
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def nodal_viewing(safe, entries):
    """Add analytic (band, detector, zenith, azimuth, zstep, astep) records.

    Only the synthetic SAFE produced by safe_geometry is accepted. Component
    steps are (column,row) metres; rows/values and XML order stay caller supplied.
    """
    if Path(safe).name != "S2A_MSIL1C_SYNTHETIC.SAFE":
        raise ValueError("Analytic detector grids require the synthetic fixture")
    path = Path(safe) / "GRANULE/G/MTD_TL.xml"
    tree = ET.parse(path)
    parent = next(e for e in tree.iter() if e.tag.rsplit("}", 1)[-1] == "Geometric_Info")
    for node in list(parent):
        if node.tag == "Viewing_Incidence_Angles_Grids":
            parent.remove(node)
    for band, detector, zenith, azimuth, zstep, astep in entries:
        grid = ET.SubElement(parent, "Viewing_Incidence_Angles_Grids",
                             bandId=str(band), detectorId=str(detector))
        for name, values, steps in (("Zenith", zenith, zstep), ("Azimuth", azimuth, astep)):
            component = ET.SubElement(grid, name)
            for label, value in zip(("COL_STEP", "ROW_STEP"), steps, strict=True):
                ET.SubElement(component, label, unit="m").text = str(value)
            rows = ET.SubElement(component, "Values_List")
            for row in values:
                ET.SubElement(rows, "VALUES").text = " ".join(str(float(v)) for v in row)
    tree.write(path)


def angular_hat(nodes, x, y, *, periodic=False):
    """Independent scalar tensor-product basis on nodal indexes; strict NaNs.

    Periodic values are degree-valued unit vectors; length <=1e-12 is undefined.
    """
    if not (0 <= y <= len(nodes) - 1 and 0 <= x <= len(nodes[0]) - 1):
        return math.nan
    total = sine = cosine = 0.0
    for row, values in enumerate(nodes):
        for col, value in enumerate(values):
            weight = max(0, 1 - abs(col - x)) * max(0, 1 - abs(row - y))
            if not weight:
                continue
            if not math.isfinite(value):
                return math.nan
            total += weight * value
            sine += weight * math.sin(math.radians(value))
            cosine += weight * math.cos(math.radians(value))
    if not periodic:
        return total
    return math.degrees(math.atan2(sine, cosine)) % 360 if math.hypot(sine, cosine) > 1e-12 else math.nan


def safe_geometry(directory):
    source = (
        Path(__file__).resolve().parents[1]
        / "tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE"
    )
    root = Path(directory) / source.name
    shutil.copytree(source, root)
    xml = root / "MTD_MSIL1C.xml"
    xml.write_text(
        xml.read_text().replace(
            "</Product_Image_Characteristics>",
            "<U>1.03</U></Product_Image_Characteristics>",
        )
    )
    tile = root / "GRANULE/G/MTD_TL.xml"
    z = np.array([[20, 30, 40, 50], [25, 35, 45, 55], [30, 40, 50, 60]], np.float32)
    a = np.array([[350, 10, 30, 50], [340, 20, 40, 60], [330, 30, 50, 70]], np.float32)

    def grid(name, array):
        rows = "".join(
            "<VALUES>" + " ".join(map(str, row)) + "</VALUES>" for row in array
        )
        return f"<{name}><COL_STEP>40</COL_STEP><ROW_STEP>40</ROW_STEP><Values_List>{rows}</Values_List></{name}>"

    angles = (
        "<Sun_Angles_Grid>"
        + grid("Zenith", z)
        + grid("Azimuth", a)
        + "</Sun_Angles_Grid>"
    )
    angles += "".join(
        f'<Mean_Viewing_Incidence_Angle bandId="{b}"><ZENITH_ANGLE>{b / 4}</ZENITH_ANGLE><AZIMUTH_ANGLE>{100 + b}</AZIMUTH_ANGLE></Mean_Viewing_Incidence_Angle>'
        for b in range(13)
    )
    tile.write_text(
        tile.read_text().replace(
            "</n1:Geometric_Info>", angles + "</n1:Geometric_Info>"
        )
    )
    return root, z, a


def dem_file(
    directory,
    *,
    point=False,
    void=False,
    dtype="Float64",
    nodata=-32768,
    scale=None,
    offset=None,
):
    from osgeo import gdal, osr

    y, x = np.mgrid[:13, :19]
    values = (100 + 3 * x + 7 * y).astype(np.float64)
    values[6, 8] += 1000
    if void:
        values[4, 5] = nodata
    path = Path(directory) / ("point.tif" if point else "area.tif")
    dataset = gdal.GetDriverByName("GTiff").Create(
        str(path), 19, 13, 1, gdal.GetDataTypeByName(dtype)
    )
    dataset.SetGeoTransform((299975, 10, 0, 4700065, 0, -10))
    reference = osr.SpatialReference()
    reference.ImportFromEPSG(32619)
    dataset.SetProjection(reference.ExportToWkt())
    if point:
        dataset.SetMetadataItem("AREA_OR_POINT", "Point")
    dataset.GetRasterBand(1).SetNoDataValue(nodata)
    if scale is not None:
        dataset.GetRasterBand(1).SetScale(scale)
    if offset is not None:
        dataset.GetRasterBand(1).SetOffset(offset)
    dataset.GetRasterBand(1).WriteArray(values)
    dataset = None
    reopened = gdal.Open(str(path))
    affine = reopened.GetGeoTransform()
    band = reopened.GetRasterBand(1)
    values = band.ReadAsArray().astype(np.float64)
    values[band.GetMaskBand().ReadAsArray() == 0] = np.nan
    values = values * (band.GetScale() if band.GetScale() is not None else 1) + (
        band.GetOffset() or 0
    )
    return path, values, affine


def utm_lonlat(x, y, epsg=32619):
    """Independent GDAL geographic coordinates for analytic UTM input points."""
    from osgeo import osr
    source, target = osr.SpatialReference(), osr.SpatialReference()
    source.ImportFromEPSG(epsg)
    target.ImportFromEPSG(4326)
    for crs in (source, target):
        crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    points = np.asarray(osr.CoordinateTransformation(source, target).TransformPoints(
        np.column_stack((np.ravel(x), np.ravel(y)))))
    return tuple(points[:, i].reshape(np.shape(x)) for i in (0, 1))
