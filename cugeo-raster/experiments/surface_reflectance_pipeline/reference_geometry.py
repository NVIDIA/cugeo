# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent ElementTree/GDAL/CuPy/PROJ geometry oracle; never imported at runtime."""

import ctypes as ct
import xml.etree.ElementTree as ET
from pathlib import Path

import cupy as cp
import numpy as np
from cupyx.scipy.ndimage import convolve, map_coordinates
from osgeo import gdal, osr

BANDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)


def nodes(root, name):
    return [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == name]


def one(root, name):
    values = nodes(root, name)
    if len(values) != 1:
        raise ValueError(f"Expected one {name}")
    return values[0]


def number(root, name):
    return float(one(root, name).text)


def metadata(c):
    tiles = list(Path(c["l1c"]).glob("GRANULE/*/MTD_TL.xml"))
    if len(tiles) != 1:
        raise ValueError("Select exactly one L1C tile")
    tile = ET.parse(tiles[0]).getroot()
    sun = one(tile, "Sun_Angles_Grid")
    z, a = one(sun, "Zenith"), one(sun, "Azimuth")

    def values(node):
        return cp.asarray(
            [[float(v) for v in row.text.split()] for row in nodes(node, "VALUES")],
            dtype=cp.float32,
        )

    origin = nodes(tile, "Geoposition")[0]
    view = [
        e
        for e in nodes(tile, "Mean_Viewing_Incidence_Angle")
        if e.get("bandId") == str(BANDS.index(c["calibration"]["band"]))
    ]
    if len(view) != 1:
        raise ValueError("Missing per-band mean viewing angle")
    result = {
        "zenith": values(z),
        "azimuth": values(a),
        "left": number(origin, "ULX"),
        "top": number(origin, "ULY"),
        "dx": number(z, "COL_STEP"),
        "dy": number(z, "ROW_STEP"),
        "epsg": int(one(tile, "HORIZONTAL_CS_CODE").text.split(":")[1]),
        "view_zenith": number(view[0], "ZENITH_ANGLE"),
        "view_azimuth": number(view[0], "AZIMUTH_ANGLE"),
        "U": number(ET.parse(Path(c["l1c"]) / "MTD_MSIL1C.xml").getroot(), "U"),
    }

    result["nodal_staging_bytes"] = 0
    result["nodal"] = None
    if c["geometry"].get("viewing", "mean") == "nodal":
        detector = c["geometry"]["detector"]
        for grid in nodes(tile, "Viewing_Incidence_Angles_Grids"):
            if int(grid.attrib["detectorId"]) != detector:
                continue
            components = []
            for name in ("Zenith", "Azimuth"):
                component = one(grid, name)
                array = values(component)
                result["nodal_staging_bytes"] += array.nbytes
                components.append((array, number(component, "COL_STEP"), number(component, "ROW_STEP")))
            if int(grid.attrib["bandId"]) == BANDS.index(c["calibration"]["band"]):
                result["nodal"] = components
    return result


def transform(x, y, source, target):
    src, dst = osr.SpatialReference(), osr.SpatialReference()
    src.ImportFromEPSG(source)
    dst.ImportFromEPSG(target)
    for s in (src, dst):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    operation = osr.CoordinateTransformation(src, dst)
    x, y = cp.asnumpy(x), cp.asnumpy(y)
    result = np.full((x.size, 2), np.nan, np.float64)
    flat_x, flat_y = x.ravel(), y.ravel()
    for start in range(0, x.size, 65536):
        stop = min(start + 65536, x.size)
        points = np.column_stack((flat_x[start:stop], flat_y[start:stop]))
        valid = np.isfinite(points).all(axis=1)
        if valid.any():
            result[start:stop][valid] = np.asarray(
                operation.TransformPoints(points[valid])
            )[:, :2]
    return cp.asarray(result[:, 0].reshape(x.shape)), cp.asarray(
        result[:, 1].reshape(y.shape)
    )


def sample(data, coordinates, order):
    valid = cp.isfinite(coordinates).all(axis=0)
    for axis, extent in enumerate(data.shape):
        valid &= (coordinates[axis] >= 0) & (coordinates[axis] <= extent - 1)
    safe = cp.where(valid[None, ...], coordinates, 0)
    result = map_coordinates(
        data, safe, order=order, prefilter=False, mode="constant", cval=cp.nan
    )
    return cp.where(valid, result, cp.nan)


def solar(m, x, y):
    indices = cp.asarray([(m["top"] - y) / m["dy"], (x - m["left"]) / m["dx"]])
    return tuple(sample(m[key], indices, 1) for key in ("zenith", "azimuth"))


class _Coordinate(ct.Structure):
    _fields_ = [("values", ct.c_double * 4)]


class _Factors(ct.Structure):
    _fields_ = [("values", ct.c_double * 12)]


def convergence(longitude, latitude, epsg):
    lib = ct.CDLL("libproj.so")
    lib.proj_create.argtypes = [ct.c_void_p, ct.c_char_p]
    lib.proj_create.restype = ct.c_void_p
    lib.proj_factors.argtypes = [ct.c_void_p, _Coordinate]
    lib.proj_factors.restype = _Factors
    lib.proj_destroy.argtypes = [ct.c_void_p]
    definition = (
        f"+proj=utm +zone={epsg % 100} {'+south' if epsg >= 32700 else ''} +ellps=WGS84"
    )
    p = lib.proj_create(None, definition.encode())
    if not p:
        raise ValueError("PROJ factors oracle creation failed")
    lon, lat = cp.asnumpy(longitude), cp.asnumpy(latitude)
    try:
        result = (
            np.asarray(
                [
                    lib.proj_factors(
                        p,
                        _Coordinate(
                            (ct.c_double * 4)(np.deg2rad(x), np.deg2rad(y), 0, 0)
                        ),
                    ).values[5]
                    for x, y in zip(lon.flat, lat.flat)
                ]
            ).reshape(lon.shape)
            * 180
            / np.pi
        )
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite PROJ convergence reference")
        return cp.asarray(result)
    finally:
        lib.proj_destroy(p)


def first_complete(candidates):
    """Brute-force host oracle over independently calculated product/channel rows."""
    candidates = np.asarray(candidates, dtype=np.float32)
    if candidates.ndim != 4 or not all(candidates.shape):
        raise ValueError("Expected nonempty product/channel/height/width candidates")
    output = np.full(candidates.shape[1:], np.nan, np.float32)
    for at in np.ndindex(candidates.shape[2:]):
        for product in candidates:
            row = product[(slice(None), *at)]
            if all(np.isfinite(value) for value in row):
                output[(slice(None), *at)] = row
                break
    return output


def source_illumination(c, nodes, registration):
    if c["geometry"].get("solar", "spatial") == "mean":
        return cp.full((1, 1), c["illumination"], cp.float32)
    y, x = cp.indices(tuple(c["source_shape"]), dtype=cp.float64)
    first = [
        o + (s / 2 if registration["convention"] == "pixel_center" else 0)
        for o, s in zip(registration["offset"], registration["step"])
    ]
    coordinates = cp.asarray(
        [
            (y + 0.5 - first[1]) / registration["step"][1],
            (x + 0.5 - first[0]) / registration["step"][0],
        ]
    )
    longitude_nodes, latitude_nodes = (cp.asarray(field) for field in nodes[:2])
    valid = (
        cp.isfinite(longitude_nodes)
        & cp.isfinite(latitude_nodes)
        & (longitude_nodes >= -180)
        & (longitude_nodes <= 180)
        & (latitude_nodes >= -90)
        & (latitude_nodes <= 90)
    )
    longitude, latitude = (
        sample(cp.where(valid, field, cp.nan), coordinates, 1)
        for field in (longitude_nodes, latitude_nodes)
    )
    candidates = []
    for product in (c["l1c"], *c.get("l1c_neighbors", ())):
        m = metadata(dict(c, l1c=product))
        sx, sy = transform(longitude, latitude, 4326, m["epsg"])
        z, _ = solar(m, sx, sy)
        candidate = (m["U"] * cp.cos(cp.deg2rad(z.astype(cp.float64)))).astype(cp.float32)
        candidates.append(candidate)
    if len(candidates) == 1:
        return candidates[0]
    return cp.asarray(first_complete(np.stack([cp.asnumpy(v)[None] for v in candidates]))[0])


def preparation_staging_bytes(c):
    """Independent GDAL mosaic/SAFE-node byte budget for native preparation."""
    if c.get("l1c_neighbors"):
        return sum(preparation_staging_bytes(dict(c, l1c=p, l1c_neighbors=[]))
                   for p in (c["l1c"], *c["l1c_neighbors"]))
    paths = [
        name
        for name in c["geometry"]["resource_sha256"]
        if Path(name).suffix.lower() == ".hgt"
    ]
    if not paths:
        raise ValueError("No declared HGT terrain for staging comparison")
    mosaic = gdal.BuildVRT("", sorted(paths))
    if not mosaic:
        raise ValueError("No terrain staging comparison population")
    m = metadata(c)
    return (mosaic.RasterXSize * mosaic.RasterYSize * 8
            + m["zenith"].size * 8 + m["nodal_staging_bytes"])


def viewing(m, x, y):
    from python_tests.surface_geometry_fixtures import angular_hat
    out = np.full((2, *x.shape), np.nan, np.float32)
    if m["nodal"] is None:
        return tuple(cp.asarray(v) for v in out)
    x, y = cp.asnumpy(x), cp.asnumpy(y)
    arrays = [(cp.asnumpy(values), dx, dy) for values, dx, dy in m["nodal"]]
    for at in np.ndindex(x.shape):
        pair = [angular_hat(a, (x[at]-m["left"])/dx, (m["top"]-y[at])/dy,
                            periodic=i == 1) for i, (a, dx, dy) in enumerate(arrays)]
        if np.isfinite(pair).all():
            out[(slice(None), *at)] = pair
    return tuple(cp.asarray(v) for v in out)


def destination_fields(c):
    m = metadata(c)
    if c["geometry"].get("solar", "spatial") == "mean":
        m["zenith"].fill(c["solar_zenith_deg"])
        m["azimuth"].fill(c["solar_azimuth_deg"])
    d = c["destination"]
    t = d["transform"]
    y, x = cp.indices((d["height"] + 2, d["width"] + 2), dtype=cp.float64)
    x = t[0] + (x - 0.5) * t[1]
    y = t[3] + (y - 0.5) * t[5]
    epsg = int(d["crs"].split(":")[1])
    lon, lat = transform(x, y, epsg, 4326)
    if epsg == m["epsg"]:
        sx, sy = x, y
    else:
        sx, sy = transform(lon, lat, 4326, m["epsg"])
    z, a = solar(m, sx, sy)
    gamma = convergence(lon, lat, epsg)
    grid = (a.astype(cp.float64) - gamma) % 360
    approximate = cp.rad2deg(
        cp.arctan(
            cp.tan(cp.deg2rad(lon - (epsg % 100 * 6 - 183))) * cp.sin(cp.deg2rad(lat))
        )
    )
    convergence_difference = cp.max(cp.abs(gamma - approximate))
    vz, va = (viewing(m, sx, sy) if c["geometry"].get("viewing", "mean") == "nodal"
              else (cp.full(x.shape, m["view_zenith"], cp.float32), m["view_azimuth"]))
    raa = (180 - cp.abs((a.astype(cp.float64) - va + 180) % 360 - 180)).astype(cp.float32)
    files = []
    for west, south in sorted(c["geometry"]["hgt_cells"], reverse=True):
        files.append(
            str(
                Path(c["paths"]["dem"])
                / f"{'N' if south >= 0 else 'S'}{abs(south):02d}{'E' if west >= 0 else 'W'}{abs(west):03d}.hgt"
            )
        )
    vrt = gdal.BuildVRT("", files)
    if not vrt:
        raise ValueError("GDAL DEM mosaic contains no coverage")
    affine = vrt.GetGeoTransform()
    dem = vrt.ReadAsArray().astype(np.float64)
    dem[dem == vrt.GetRasterBand(1).GetNoDataValue()] = np.nan
    coordinates = cp.asarray(
        [(lat - affine[3]) / affine[5] - 0.5, (lon - affine[0]) / affine[1] - 0.5]
    )
    order = {"bilinear": 1, "cubic_bspline": 3}[
        c["geometry"].get("dem_interpolation", "bilinear")
    ]
    raw_heights = sample(cp.asarray(dem), coordinates, order)
    if c["geometry"].get("constant_altitude_m") is not None:
        raw_heights.fill(c["geometry"]["constant_altitude_m"])
    heights = raw_heights.astype(cp.float32)
    z = z.astype(cp.float32)
    grid = grid.astype(cp.float32)
    illumination = (m["U"] * cp.cos(cp.deg2rad(z.astype(cp.float64)))).astype(cp.float32)
    return (z, raa, grid, heights, (raw_heights / 1000).astype(cp.float32), illumination, vz), convergence_difference


def destination(c):
    candidates, differences = [], []
    for product in (c["l1c"], *c.get("l1c_neighbors", ())):
        values, difference = destination_fields(dict(c, l1c=product))
        candidates.append(values)
        differences.append(difference)
    compose = len(candidates) > 1 or c["geometry"].get("viewing", "mean") == "nodal"
    if compose:
        host = np.stack([np.stack([cp.asnumpy(v) for v in fields]) for fields in candidates])
        values = tuple(cp.asarray(v) for v in first_complete(host))
    else:
        values = candidates[0]
    z, raa, grid, heights, kilometres, _, vz = values
    convergence_difference = cp.max(cp.stack(differences))
    t = c["destination"]["transform"]
    if c["geometry"].get("gradient", "central") == "horn":
        dx = convolve(
            heights,
            cp.asarray([[1, 0, -1], [2, 0, -2], [1, 0, -1]], cp.float32),
            mode="nearest",
        ) / (8 * t[1])
        dy = convolve(
            heights,
            cp.asarray([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], cp.float32),
            mode="nearest",
        ) / (8 * -t[5])
    else:
        dy, dx = cp.gradient(heights, -t[5], t[1])
    mu = cp.cos(cp.deg2rad(z))
    norm = cp.sqrt(1 + dx * dx + dy * dy)
    azimuth = cp.deg2rad(grid)
    cosine = cp.maximum(
        0,
        (mu - cp.sin(cp.deg2rad(z)) * (dx * cp.sin(azimuth) - dy * cp.cos(azimuth)))
        / norm,
    )
    sky = (1 + 1 / norm) / 2
    crop = lambda value: value[1:-1, 1:-1]
    return {
        "solar_zenith_deg": crop(z),
        "relative_azimuth_deg": crop(raa),
        "view_zenith_deg": crop(vz) if compose else vz[:1, :1],
        "grid_solar_azimuth": crop(grid),
        "elevation_m": crop(heights),
        "elevation_km": crop(kilometres),
        "cosine": crop(cosine),
        "approximate_convergence_difference_deg": convergence_difference,
        "sky": crop(sky),
    }


def source_fields(c, nodes, registration, fields):
    y, x = cp.indices(tuple(c["source_shape"]), dtype=cp.float64)
    first = [
        o + (s / 2 if registration["convention"] == "pixel_center" else 0)
        for o, s in zip(registration["offset"], registration["step"])
    ]
    positions = cp.asarray(
        [
            (y + 0.5 - first[1]) / registration["step"][1],
            (x + 0.5 - first[0]) / registration["step"][0],
        ]
    )
    longitude, latitude = (sample(cp.asarray(v), positions, 1) for v in nodes[:2])
    d = c["destination"]
    t = d["transform"]
    x, y = transform(longitude, latitude, 4326, int(d["crs"].split(":")[1]))
    indices = cp.asarray([(y - t[3]) / t[5] - 0.5, (x - t[0]) / t[1] - 0.5])
    # CuPy selects the stencil in the field dtype; coordinates must stay binary64.
    return tuple(
        sample(field.astype(cp.float64), indices, 1).astype(cp.float32)
        for field in fields
    )
