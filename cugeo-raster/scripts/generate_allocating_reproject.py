#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check the finite installed allocation corpus with pinned references."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import rasterio
from affine import Affine
from osgeo import gdal, osr
from rasterio.transform import from_bounds

from scripts.allocation_oracle import reference

OUTPUT = Path(__file__).resolve().parents[1] / "tests/data/allocating_reproject.json"


def inputs():
    profiles = [(*profile, 7, 13) for profile in (
        ("unequal", 32631, 32631, Affine(20, 0, 500000, 0, -10, 70)),
        ("rotated", 32631, 32631, Affine(10, 2, 500000, 1, -10, 70)),
        ("sheared", 32631, 32631, Affine(10, 3, 500000, 0, -10, 70)),
        ("utm-forward", 4326, 32631, Affine(11 / 13, 0, -2, 0, -30 / 7, 65)),
        ("utm-inverse", 32631, 4326, Affine(20, 0, 500000, 0, -10, 70)),
    )]
    profiles += [(name, 32631, 32631, transform, 2, 3) for name, transform in (
        ("north-up", Affine(10, 0, 500000, 0, -10, 5000000)),
        ("reverse-x", Affine(-10, 0, 500000, 0, -10, 5000000)),
        ("reverse-y", Affine(10, 0, 500000, 0, 10, 5000000)),
        ("reverse-xy", Affine(-10, 0, 500000, 0, 10, 5000000)),
        ("swapped-axes", Affine(0, 10, 500000, 10, 0, 5000000)),
        ("rotation-90", Affine(0, -10, 500000, 10, 0, 5000000)),
        ("reversed-shear", Affine(-10, 2, 500000, 1, 10, 5000000)),
    )]
    for name, source, target, transform, height, width in profiles:
        for dimensions in (None, (9, 4)):
            yield dict(name=name + ("-allocated" if dimensions is None else "-supplied"),
                source_crs=f"EPSG:{source}", target_crs=f"EPSG:{target}",
                source_transform=transform.to_gdal(), source_shape=(3, height, width),
                dimensions=dimensions, resolution=None, method="nearest")
    native = json.loads(OUTPUT.with_name("suggested_output.json").read_text())
    for case in native["cases"]:
        transform = Affine.from_gdal(*case.get("original_transform", case.get("planning_transform", ()))) if (
            "original_transform" in case or "planning_transform" in case) else from_bounds(*case["bounds"], case["width"], case["height"])
        large = case["expected_width"] * case["expected_height"] > 100000
        options = dict(ranks=["HW"], initialization=[True]) if large else {}
        if "reference_defect" in case:
            options.update(coordinate_operation=case["reference_defect"]["native_operation"],
                           reference_defect=case["reference_defect"])
        elif case["name"] == "web-north-east-inverse":
            import pyproj

            pipeline = pyproj.Transformer.from_crs(native["crs"][case["source"]],
                native["crs"][case["target"]], always_xy=False).definition
            options.update(coordinate_operation=pipeline, reference_defect=dict(
                reason="GDAL 3.8.4 legacy Web Mercator CRS transport loses projected axes",
                source="https://github.com/OSGeo/gdal/blob/v3.8.4/ogr/ogrct.cpp#L169-L189",
                native_operation=pipeline,
                analytic_control="spherical Mercator, radius 6378137 m, every pixel center"))
        yield dict(name="planner-" + case["name"], source_crs=native["crs"][case["source"]],
            target_crs=native["crs"][case["target"]], source_transform=transform.to_gdal(),
            source_shape=(1 if large else 3, case["height"], case["width"]),
            dimensions=case.get("dimensions"), resolution=case.get("resolution"),
            method="nearest", **options)
    for name, width, height, transform, resolution in (
        ("numerical-bounds-enclosure", 7, 13,
         (500023.40490733413, 18.727430789211997, .05257759675347862, 5000090.967093998, .1274222543802388, -3.293162664257898),
         (131.6418975593494, 9.402992682810671)),
        ("numerical-bounds-order", 13, 19,
         (499930.5405660723, 12.455770627927851, .015533642608666826, 4999944.022832791, .09329051141200229, -13.983022488389492),
         (12.52287824806397, 13.566451435402636)),
    ):
        yield dict(name=name, source_crs="EPSG:32631", target_crs="EPSG:32631",
            source_transform=transform, source_shape=(3, height, width), dimensions=None,
            resolution=resolution, method="nearest")
    for dtype in ("uint8", "uint16", "float32"):
        for method in ("nearest", "bilinear"):
            for pattern, nodata, fill in (("nodata", 0, 0), ("collision", None, 10), ("values", None, 0)):
                yield dict(name=f"{dtype}-{method}-{pattern}", source_crs="EPSG:32631", target_crs="EPSG:32631",
                    source_transform=(500000, 10, 3, 70, 1, -10), source_shape=(3, 3, 4),
                    dimensions=None, resolution=(7, 6), method=method, dtype=dtype,
                    pattern=pattern, nodata=nodata, fill=fill,
                    **(dict(ranks=["CHW"]) if pattern == "nodata" else {}))
                if pattern == "nodata":
                    yield dict(name=f"{dtype}-{method}-single-band-nodata", source_crs="EPSG:32631", target_crs="EPSG:32631",
                        source_transform=(500000, 10, 3, 70, 1, -10), source_shape=(1, 3, 4),
                        dimensions=None, resolution=(7, 6), method=method, dtype=dtype,
                        pattern=pattern, nodata=nodata, fill=fill)
            if dtype == "float32":
                yield dict(name=f"{dtype}-{method}-nan", source_crs="EPSG:32631", target_crs="EPSG:32631",
                    source_transform=(500000, 10, 3, 70, 1, -10), source_shape=(3, 3, 4),
                    dimensions=None, resolution=7, method=method, dtype=dtype,
                    pattern="nodata", nodata="nan", fill="nan", ranks=["CHW"])
    for resolution in (None, 0, [], (), 17, [17], [17, 9]):
        yield dict(name="resolution-form-" + repr(resolution), source_crs="EPSG:32631", target_crs="EPSG:32631",
            source_transform=(500000, 20, 0, 70, 0, -10), source_shape=(3, 7, 13),
            dimensions=None, resolution=resolution, method="nearest", fill=0)


def payload(arrays):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, array in sorted(arrays.items()):
            data = io.BytesIO()
            np.save(data, array, allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data.getvalue(), compresslevel=9)
    return output.getvalue()


def generate():
    if (gdal.VersionInfo("RELEASE_NAME"), rasterio.__version__, rasterio.__gdal_version__) != ("3.8.4", "1.4.3", "3.8.4"):
        raise RuntimeError("requires GDAL 3.8.4 and Rasterio 1.4.3 linked to GDAL 3.8.4")
    import pyproj
    if pyproj.proj_version_str != "9.4.0" or rasterio.__proj_version__ != "9.4.0":
        raise RuntimeError("requires independent PROJ 9.4.0 in both reference adapters")
    gdal.UseExceptions()
    osr.UseExceptions()
    records, arrays = [], {}
    for case in inputs():
        record, data = reference(case)
        record["arrays"] = {}
        record["array_sha256"] = {}
        for kind, array in data.items():
            key = case["name"] + "/" + kind
            arrays[key] = array
            record["arrays"][kind] = key
            record["array_sha256"][kind] = hashlib.sha256(array.tobytes()).hexdigest()
        records.append(record)
        print("generated " + case["name"], flush=True)
    if not records or not arrays:
        raise RuntimeError("zero independent allocation comparisons")
    data = payload(arrays)
    packet = dict(reference=dict(gdal="3.8.4", gdal_build=gdal.VersionInfo("BUILD_INFO"),
        rasterio="1.4.3", proj=rasterio.__proj_version__, pyproj=pyproj.__version__,
        pyproj_proj=pyproj.proj_version_str, numpy=np.__version__,
        rasterio_source_sha256="201f05dbc7c4739dacb2c78a1cf4e09c0b7265b0a4d16ccbd1753ce4f2af350a",
        gdal_source_sha256="5e6768e9893daf1713e018741c02b3a1411c916eadd36a2d146b176385d1dbc9",
        exact_mapper="GDALWarp errorThreshold=0", rasterio_mapper_maxerror_source_pixels=.125),
        payload_sha256=hashlib.sha256(data).hexdigest(), cases=records)
    return packet, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    packet, data = generate()
    text = json.dumps(packet, indent=2, sort_keys=True) + "\n"
    if args.check:
        if OUTPUT.read_text() != text or OUTPUT.with_suffix(".npz").read_bytes() != data:
            raise SystemExit("allocation corpus differs from pinned independent references")
    else:
        OUTPUT.write_text(text)
        OUTPUT.with_suffix(".npz").write_bytes(data)
    print(f"{len(packet['cases'])} complete allocation cases; payload sha256={packet['payload_sha256']}")


if __name__ == "__main__":
    main()
