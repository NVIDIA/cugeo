# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Analytic inputs and scalar oracles for on-demand adjacent geometry checks.

All SAFE metadata comes from the repository's synthetic producer. These inputs
establish interpolation/composition behavior, not official product truth.
"""

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from osgeo import gdal, osr
from python_tests.surface_geometry_fixtures import angular_hat, nodal_viewing, safe_geometry


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(directory):
    products, models, resources = [], [], []
    for product, (left, step) in enumerate(((300000, 40), (300080, 30), (300020, 50))):
        folder = Path(directory) / str(product)
        folder.mkdir()
        safe, _, _ = safe_geometry(folder)
        tile = safe / "GRANULE/G/MTD_TL.xml"
        row, col = np.indices((3, 4))
        zenith = (20 + product * 5 + .01 * (left + col * step - 300000)
                  + .02 * row * step).astype(np.float32)
        azimuth = np.full((3, 4), (359, 1, 180)[product], np.float32)
        if product == 0:
            zenith[1, 3] = np.nan
        if product == 1:
            azimuth[0, 0] = np.nan
        tree = ET.parse(tile)
        for element in tree.iter():
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "ULX":
                element.text = str(left)
            if tag in ("COL_STEP", "ROW_STEP"):
                element.text = str(step)
            if tag in ("Zenith", "Azimuth"):
                for node, values in zip(element.iter("VALUES"),
                                        zenith if tag == "Zenith" else azimuth, strict=True):
                    node.text = " ".join(map(str, values))
            if tag == "Mean_Viewing_Incidence_Angle":
                band = int(element.attrib["bandId"])
                element.find("ZENITH_ANGLE").text = str(product + band / 4)
                element.find("AZIMUTH_ANGLE").text = str(100 + product * 7 + band)
        tree.write(tile)
        products.append(str(safe))
        models.append((product, left, step, zenith, azimuth))
        resources.extend((safe / "MTD_MSIL1C.xml", tile))
    path = Path(directory) / "plane.tif"
    dataset = gdal.GetDriverByName("GTiff").Create(str(path), 41, 31, 1, gdal.GDT_Float64)
    dataset.SetGeoTransform((299895, 10, 0, 4700105, 0, -10))
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32619)
    dataset.SetProjection(crs.ExportToWkt())
    y, x = np.indices((31, 41))
    dataset.GetRasterBand(1).WriteArray(height(299900 + 10 * x, 4700100 - 10 * y))
    dataset = None
    resources.append(path)
    return {
        "l1c": products[0], "l1c_neighbors": products[1:],
        "paths": {"dem": str(path)},
        "hashes": {"dem": digest(path)},
        "destination": {"height": 5, "width": 21, "crs": "EPSG:32619",
                        "transform": [299980, 10, 0, 4700010, 0, -10]},
        "geometry": {"hgt_cells": None, "gradient": "central", "solar": "spatial",
                     "resource_sha256": {str(p): digest(p) for p in resources}},
    }, models


def detector_fixture(configuration, models):
    """Analytic overlapping detectors with independent band/component registers."""
    configuration["geometry"].update(viewing="nodal", detector=8)
    viewing = {}
    for model, safe in zip(models, (configuration["l1c"], *configuration["l1c_neighbors"]), strict=True):
        product, _, step, _, _ = model
        entries, bands = [], {}
        for band in range(13):
            row, col = np.indices((3, 4))
            z = (2 + product + band / 4 + col / 2 + row / 2 + row * col / 8).astype(np.float32)
            a = np.array([[359, 1, 3], [358, 2, 4], [357, 3, 5], [356, 4, 6]], np.float32)
            if product == 0:
                z[(0, 1) if band == 8 else (1, 3)] = np.nan
            if product == 2 and band == 3:
                a[1, 1] = np.nan
            zs, azs = (step, step), (step * 1.5, step * .75)
            entries.append((band, 7, np.full_like(z, 30), np.full_like(a, 130), zs, azs))
            if not (product == 1 and band == 12):
                entries.append((band, 8, z, a, zs, azs))
                bands[band] = (z, a, zs, azs)
        nodal_viewing(safe, reversed(entries))
        tile = Path(safe) / "GRANULE/G/MTD_TL.xml"
        configuration["geometry"]["resource_sha256"][str(tile)] = digest(tile)
        viewing[product] = bands
    return viewing


def detector_sample(viewing, product, band, left, x, y):
    components = viewing[product].get(band)
    if components is None:
        return math.nan, math.nan
    z, a, zs, azs = components
    zenith = angular_hat(z, (x-left)/zs[0], (4700040-y)/zs[1])
    azimuth = angular_hat(a, (x-left)/azs[0], (4700040-y)/azs[1], periodic=True)
    if not (math.isfinite(zenith) and math.isfinite(azimuth)):
        return math.nan, math.nan
    return zenith, azimuth


def height(x, y):
    return 100 + .1 * (x - 300000) + .2 * (4700040 - y)


def sample(nodes, u, v):
    """Scalar tensor-product hat basis; invalid nonzero contributors propagate."""
    if not (0 <= u <= nodes.shape[1] - 1 and 0 <= v <= nodes.shape[0] - 1):
        return math.nan
    total = 0
    for row, col in np.ndindex(nodes.shape):
        weight = max(0, 1 - abs(col - u)) * max(0, 1 - abs(row - v))
        if weight:
            if not math.isfinite(nodes[row, col]):
                return math.nan
            total += weight * float(nodes[row, col])
    return float(np.float32(total))


def solar(model, x, y):
    _, left, step, zenith, azimuth = model
    return tuple(sample(nodes, (x - left) / step, (4700040 - y) / step)
                 for nodes in (zenith, azimuth))


def oracle(models, band, x, y, gamma, viewing=None):
    expected = np.full((7, *x.shape), np.nan, np.float32)
    selected = np.full(x.shape, -1, np.int32)
    for at in np.ndindex(x.shape):
        for index, model in enumerate(models):
            product = model[0]
            z, a = solar(model, x[at], y[at])
            vz, va = ((product + band / 4, 100 + product * 7 + band) if viewing is None else
                      detector_sample(viewing, product, band, model[1], x[at], y[at]))
            relative = 180 - abs(math.remainder(a - va, 360))
            h = float(np.float32(height(x[at], y[at])))
            row = [z, relative, (a - gamma[at]) % 360, h, h / 1000,
                   1.03 * math.cos(math.radians(z)), vz]
            if all(math.isfinite(value) for value in row):
                expected[(slice(None), *at)] = row
                selected[at] = index
                break
    return expected, selected


def terrain(expected, policy):
    h = expected[3].astype(np.float64)
    if policy == "central":
        dx = (h[1:-1, 2:] - h[1:-1, :-2]) / 20
        dy = (h[2:, 1:-1] - h[:-2, 1:-1]) / 20
    else:
        dx = ((h[:-2, 2:] + 2*h[1:-1, 2:] + h[2:, 2:])
              - (h[:-2, :-2] + 2*h[1:-1, :-2] + h[2:, :-2])) / 80
        dy = ((h[2:, :-2] + 2*h[2:, 1:-1] + h[2:, 2:])
              - (h[:-2, :-2] + 2*h[:-2, 1:-1] + h[:-2, 2:])) / 80
    z, a = np.deg2rad(expected[[0, 2], 1:-1, 1:-1].astype(np.float64))
    normal = np.sqrt(1 + dx*dx + dy*dy)
    return (np.maximum(0, (np.cos(z) - np.sin(z)*(dx*np.sin(a) - dy*np.cos(a))) / normal),
            (1 + 1/normal) / 2)
