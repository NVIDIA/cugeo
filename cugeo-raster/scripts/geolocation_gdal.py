# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned GDAL observations on admitted unique synthetic inverses only."""

from collections import Counter
from pathlib import Path
import tempfile

from scripts.generate_geolocation_oracle import discover, require

CONFIG = {
    "GDAL_GEOLOC_INVERSE_METHOD": "BACKMAP",
    "GDAL_GEOLOC_USE_TEMP_DATASETS": "NO",
    "GDAL_NUM_THREADS": "1",
    "OGR_CT_FORCE_TRADITIONAL_GIS_ORDER": "YES",
    "PROJ_NETWORK": "OFF",
}
TRANSFORMER_OPTIONS = ["SRC_METHOD=GEOLOC_ARRAY", "GEOLOC_BACKMAP_OVERSAMPLE_FACTOR=1.3"]
POPULATIONS = ("affine_forward", "affine_inverse", "outer_forward", "outer_inverse")


def validate_observations(observations, required):
    populations = Counter(row["population"] for row in observations)
    for pop in POPULATIONS:
        require(populations[pop] > 0, "empty GDAL population: "+pop)
    require(set(populations) == set(POPULATIONS), "unknown GDAL population")
    pairs = [(row["id"], row["direction"]) for row in observations]
    require(len(set(pairs)) == len(pairs) and set(pairs) == required, "GDAL observation membership")
    return dict(populations)


def observe(records):
    import numpy as np
    from osgeo import gdal, osr

    require(gdal.VersionInfo("RELEASE_NAME") == "3.8.4", "GDAL 3.8.4 required")
    old = {key: gdal.GetConfigOption(key) for key in CONFIG}
    exceptions = gdal.GetUseExceptions()
    observations = []
    try:
        gdal.UseExceptions()
        for key, value in CONFIG.items():
            gdal.SetConfigOption(key, value)
        with tempfile.TemporaryDirectory(prefix="cugeo-geolocation-") as temporary:
            srs = osr.SpatialReference()
            srs.ImportFromEPSG(32631)
            srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            for case in records:
                if not case["gdal"]:
                    continue
                inp = case["input"]
                sol = discover(inp)
                require(sol["kind"] == "finite" and len(sol["points"]) == 1,
                        "GDAL comparison requires a unique exact inverse")
                point = sol["points"][0]
                require(all(not v.b for v in point), "GDAL comparison requires rational coordinates")
                source = tuple(float(v.a) for v in point)
                target = tuple(float(v) for v in inp["target"])
                require(all(f == v.a for f, v in zip(source, point)) and
                        all(f == v for f, v in zip(target, inp["target"])),
                        "GDAL comparison requires exactly representable inputs")
                x = inp.get("x", [inp.get("xaxis")] * len(inp.get("yaxis", [])))
                y = inp.get("y", [[v]*len(inp.get("xaxis", [])) for v in inp.get("yaxis", [])])
                paths = []
                for label, values in (("x", x), ("y", y)):
                    array = np.asarray(values, dtype=np.float64)
                    path = str(Path(temporary) / f"{label}.tif")
                    ds = gdal.GetDriverByName("GTiff").Create(path, array.shape[1], array.shape[0], 1, gdal.GDT_Float64)
                    ds.GetRasterBand(1).WriteArray(array)
                    ds = None
                    paths.append(path)
                options = inp["options"]
                w, h = options["shape"]
                require(0 <= source[0] < w and 0 <= source[1] < h, "GDAL comparison outside sampler")
                src = gdal.GetDriverByName("MEM").Create("", w, h, 1, gdal.GDT_Byte)
                offset, step = options.get("offset", (0, 0)), options.get("step", (1, 1))
                src.SetMetadata({"X_DATASET": paths[0], "Y_DATASET": paths[1],
                    "X_BAND": "1", "Y_BAND": "1", "SRS": srs.ExportToWkt(),
                    "PIXEL_OFFSET": str(offset[0]), "LINE_OFFSET": str(offset[1]),
                    "PIXEL_STEP": str(step[0]), "LINE_STEP": str(step[1]),
                    "GEOREFERENCING_CONVENTION": "PIXEL_CENTER" if options.get("center") else "TOP_LEFT_CORNER"}, "GEOLOCATION")
                transformer = gdal.Transformer(src, None, TRANSFORMER_OPTIONS)
                require(transformer is not None, "GDAL transformer creation")
                group = "outer" if "outer_band" in case["populations"] else "affine"
                for reverse, xy, expected, direction in ((False, source, target, "forward"), (True, target, source, "inverse")):
                    success, xyz = transformer.TransformPoint(reverse, *xy)
                    require(success == 1 and tuple(xyz[:2]) == expected, case["id"]+": GDAL "+direction)
                    observations.append({"id": case["id"], "direction": direction,
                        "population": group+"_"+direction, "input": xy,
                        "success": success, "output": xyz[:2]})
                transformer = src = None
    finally:
        for key, value in old.items():
            gdal.SetConfigOption(key, value)
        if not exceptions:
            gdal.DontUseExceptions()
    required = {(c["id"], direction) for c in records if c["gdal"] for direction in ("forward", "inverse")}
    populations = validate_observations(observations, required)
    return {"gdal": "3.8.4", "config": CONFIG, "transformer_options": TRANSFORMER_OPTIONS,
        "approximation": "Direct GDALTransformer calls; no approximate transformer or Warp",
        "crs": "EPSG:32631; traditional GIS X/Y order", "comparison": "exact binary64 equality",
        "provenance": "https://github.com/OSGeo/gdal/blob/v3.8.4/alg/gdalgeoloc.cpp",
        "scope": "Comparator observations; exact root-set truth is independent. No runtime fallback.",
        "populations": populations, "observations": observations}
