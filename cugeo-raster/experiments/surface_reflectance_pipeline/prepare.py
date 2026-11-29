# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare external data and independent references for the on-demand pipeline.

GDAL is confined to this offline preparation boundary. No physical geolocation
nodes are prepared here; the runtime computes those from raw L1B resources.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def elements(root, name):
    return [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == name]


def one(items):
    if len(items) != 1:
        raise ValueError(f"Expected one metadata value, received {len(items)}")
    return items[0]


def number(root, name):
    return float(one(elements(root, name)).text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--group", choices=("colorado", "new-york"), required=True)
    p.add_argument("--granule", help="Product ID from the selected corpus group")
    p.add_argument("--gipp", type=Path, required=True)
    p.add_argument(
        "--lut",
        type=Path,
        required=True,
        help="Explicit atmosphere; no automatic selection",
    )
    p.add_argument(
        "--band", choices=tuple(b for b in BANDS if b != "B10"), default="B04"
    )
    p.add_argument("--visibility-km", type=float, required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--pixel-size", type=int, choices=(10, 20, 60), default=20)
    p.add_argument("--viewing", choices=("mean", "nodal"), default="mean")
    p.add_argument("--solar-geometry", choices=("spatial", "mean"), default="spatial")
    p.add_argument(
        "--dem-interpolation", choices=("bilinear", "cubic_bspline"), default="bilinear"
    )
    p.add_argument("--gradient", choices=("central", "horn"), default="central")
    p.add_argument("--constant-altitude-m", type=float)
    p.add_argument("--source-solar", choices=("l1b", "l1c"), default="l1b")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    gdal.UseExceptions()
    if a.output.exists() or a.size <= 0 or not 5 <= a.visibility_km <= 120:
        raise ValueError(
            "Fresh output, positive size and visibility in [5,120] required"
        )
    corpus = a.corpus.resolve()
    groups = json.loads((corpus / "safe/processing-groups.json").read_text())["groups"]
    group = one([g for g in groups if g["id"] == a.group])
    name = a.granule or group["l1b_granules"][0]
    if name not in group["l1b_granules"]:
        raise ValueError("Granule does not belong to the selected group")
    granule = corpus / "safe" / name
    metadata = one(list(granule.glob("*MTD_L1B_GR*.xml")))
    datastrip = one(
        list((corpus / "safe" / group["l1b_datastrip"]).glob("*MTD_L1B_DS*.xml"))
    )
    m = ET.parse(metadata).getroot()
    ds = ET.parse(datastrip).getroot()
    l2a = corpus / "safe" / group["l2a_product"]
    l1c = corpus / "safe" / group["l1c_pending"]["target_safe_name"]
    l1m = ET.parse(l1c / "MTD_MSIL1C.xml").getroot()
    index = str(BANDS.index(a.band))
    spectrum = one(
        [
            e
            for e in elements(ds, "Spectral_Band_Information")
            if e.get("bandId") == index
        ]
    )
    gain = number(spectrum, "PHYSICAL_GAINS")
    offset = float(
        one(
            [e for e in elements(ds, "RADIO_ADD_OFFSET") if e.get("band_id") == index]
        ).text
    )
    irradiance = float(
        one(
            [e for e in elements(l1m, "SOLAR_IRRADIANCE") if e.get("bandId") == index]
        ).text
    )
    solar = one(elements(m, "Solar_Angles"))
    view = one(elements(m, "Incidence_Angles"))
    sun_zenith, sun_azimuth = (
        number(solar, "ZENITH_ANGLE"),
        number(solar, "AZIMUTH_ANGLE"),
    )
    view_zenith, view_azimuth = (
        number(view, "ZENITH_ANGLE"),
        number(view, "AZIMUTH_ANGLE"),
    )
    raa = 180 - abs((sun_azimuth - view_azimuth + 180) % 360 - 180)
    source = one(list((granule / "IMG_DATA").glob("*_" + a.band + ".jp2")))
    quality = one(list((granule / "QI_DATA").glob("*_" + a.band + "_MSIL1B.jp2")))
    image = gdal.Open(str(source))
    q = gdal.Open(str(quality))
    if q.RasterCount != 9 or (image.RasterYSize, image.RasterXSize) != (
        q.RasterYSize,
        q.RasterXSize,
    ):
        raise ValueError("Expected nine co-registered quality planes")
    a.output.mkdir(parents=True)
    reference_band = one(list(l2a.glob("GRANULE/*/IMG_DATA/R10m/*_B04_10m.jp2")))
    reference = gdal.Open(str(reference_band))
    crs = osr.SpatialReference(wkt=reference.GetProjection())
    lonlat = osr.SpatialReference()
    lonlat.ImportFromEPSG(4326)
    for s in (crs, lonlat):
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    latitude, longitude, _ = map(float, one(elements(m, "GROUND_CENTER")).text.split())
    x, y, _ = osr.CoordinateTransformation(lonlat, crs).TransformPoint(
        longitude, latitude
    )
    gt = reference.GetGeoTransform()
    step = a.pixel_size
    left = gt[0] + round((x - gt[0]) / step - a.size / 2) * step
    top = gt[3] - round((gt[3] - y) / step - a.size / 2) * step
    terrain_manifest = json.loads((corpus / "terrain/manifest.json").read_text())
    terrain_group = one(
        [g for g in terrain_manifest["processing_groups"] if g["id"] == a.group]
    )
    hgt = [corpus / "terrain" / name for name in terrain_group["dem_paths"]]
    cells = []
    for path in hgt:
        stem = path.stem
        cells.append(
            [
                int(stem[3:7].replace("W", "-").replace("E", "")),
                int(stem[:3].replace("S", "-").replace("N", "")),
            ]
        )
    resolution = (
        10
        if a.band in ("B02", "B03", "B04", "B08")
        else 60
        if a.band in ("B01", "B09")
        else 20
    )
    lut = a.lut.resolve()
    if resolution != 10:
        lut = lut.parent.parent / "20_60" / lut.name
    if not lut.is_file():
        raise ValueError("The selected band needs a matching 20/60 m LUT")
    calibration = {
        "band": a.band,
        "physical_gain": gain,
        "l1b_offset": offset,
        "solar_irradiance": irradiance,
        "nodata": 0,
        "saturated": 65535,
        "provenance": "L1B datastrip gain/offset; matching L1C irradiance; explicit special-code policy",
    }
    paths = {
        "granule": str(granule),
        "datastrip": str(datastrip),
        "gipp": str(a.gipp.resolve()),
        "dem": str((corpus / "terrain/dem").resolve()),
        "geoid": str((corpus / "terrain/geoid/us_nga_egm96_15.tif").resolve()),
        "source": str(source),
        "quality": str(quality),
        "lut": str(lut),
    }
    payload = {
        "paths": paths,
        "source_shape": [image.RasterYSize, image.RasterXSize],
        "geometry": {
            "hgt_cells": cells,
            "resource_sha256": {
                str(p.resolve()): sha(p)
                for p in [
                    *hgt,
                    l1c / "MTD_MSIL1C.xml",
                    one(list(l1c.glob("GRANULE/*/MTD_TL.xml"))),
                ]
            },
            "dem_interpolation": a.dem_interpolation,
            "solar": a.solar_geometry,
            "viewing": a.viewing,
            **({"detector": int(one(elements(m, "DETECTOR_ID")).text)} if a.viewing == "nodal" else {}),
            "source_solar": a.source_solar,
            "gradient": a.gradient,
            "constant_altitude_m": a.constant_altitude_m,
        },
        "calibration": calibration,
        "destination": {
            "width": a.size,
            "height": a.size,
            "transform": [left, step, 0.0, top, 0.0, -step],
            "crs": "EPSG:" + crs.GetAuthorityCode(None),
        },
        "spacecraft": name[:3],
        "resolution": resolution,
        "solar_zenith_deg": sun_zenith,
        "solar_azimuth_deg": sun_azimuth,
        "view_zenith_deg": view_zenith,
        "relative_azimuth_deg": raa,
        "illumination": number(l1m, "U") * np.cos(np.deg2rad(sun_zenith)),
        "visibility_km": a.visibility_km,
        "l1c": str(l1c),
        "l2a": str(l2a),
        "group": a.group,
        "policies": {
            "angles": "Native L1C spatial solar grids and per-band mean viewing angles",
            "atmosphere": "Explicit LUT and initial/fallback visibility; multiband DDV may retrieve visibility; no CAMS/ECMWF selection or fitting to L2A",
            "terrain": "Native EGM96 HGT mosaic; independent ellipsoidal terrain for physical ortho",
            "quality": "Native device decode: reject components 1-8; cloud component 9 retained",
            "grid_azimuth": "True spatial azimuth minus native PROJ-defined UTM convergence",
            "calibration_order": "Calibrate source DN before resampling; atmospheric inversion after ortho",
            "special_codes": "Explicit policy 0 nodata, 65535 saturated; not read from missing L1B product-level metadata",
        },
        "hashes": {
            key: sha(path) for key, path in paths.items() if Path(path).is_file()
        },
        "preparation_oracle": "GDAL " + gdal.VersionInfo("RELEASE_NAME"),
    }
    (a.output / "input.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                "input": str(a.output / "input.json"),
                "source_shape": payload["source_shape"],
                "destination": payload["destination"],
                "calibration": calibration,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
