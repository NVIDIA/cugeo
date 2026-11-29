# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused nvTIFF integration inputs using the independent sampling authority."""

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from scripts.generate_read_sampling_reference import REFERENCE, ROOT, analytic, encode, geometry, gdal_warp


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["reference"] != REFERENCE or manifest["generator"] != digest(__file__):
        raise ValueError("stale nvTIFF sampling provenance")
    if manifest["sampling_authority"] != digest(ROOT / "scripts/generate_read_sampling_reference.py"):
        raise ValueError("stale shared sampling authority")
    if not manifest["files"] or "reference.json" not in manifest["files"]:
        raise ValueError("empty nvTIFF sampling evidence")
    for name, expected in manifest["files"].items():
        path = Path(name) if Path(name).is_absolute() else directory / name
        if digest(path) != expected:
            raise ValueError(f"nvTIFF sampling hash mismatch: {name}")
    cases = json.loads((directory / "reference.json").read_text())["cases"]
    if not cases or len(cases) != len({c["id"] for c in cases}):
        raise ValueError("empty or duplicate nvTIFF cases")
    return cases


def build(directory):
    import affine
    import rasterio
    from osgeo import gdal

    versions = dict(rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__, affine=affine.__version__)
    if versions != REFERENCE or gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("requires Rasterio1.4.4 linked GDAL3.8.4/Affine3.0.1")
    gdal.UseExceptions()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    sources = []
    for name, bands, shape, tiled, nodata in (
        ("c3_byte", 3, (17, 19), False, None),
        ("c3_byte_nodata", 3, (17, 19), False, 0),
        ("c3_strips", 3, (17, 19), False, None),
        ("c3_nodata", 3, (17, 19), False, 0),
        ("c1_tiles", 1, (17, 19), True, None),
        ("c1_nodata", 1, (17, 19), True, 0),
        ("c1_row", 1, (1, 7), True, None),
        ("c1_column", 1, (5, 1), True, None),
    ):
        h, w = shape
        y, x = np.mgrid[:h, :w]
        dtype = np.uint8 if name.startswith("c3_byte") else np.uint16
        pixels = np.stack([(17 + b*1000 + 17*y + 3*x + y*x).astype(dtype)
                           for b in range(bands)])
        if nodata is not None:
            pixels[-1, 0, 1] = nodata
            pixels[0, 1, 2] = nodata
        path = directory / (name + ".tif")
        options = (["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=16", "COMPRESS=DEFLATE", "PREDICTOR=2"]
                   if tiled else ["INTERLEAVE=PIXEL", "BLOCKYSIZE=4", "COMPRESS=NONE"])
        ds = gdal.GetDriverByName("GTiff").Create(str(path), w, h, bands, gdal.GDT_Byte if dtype == np.uint8 else gdal.GDT_UInt16, options=options)
        for b in range(bands):
            ds.GetRasterBand(b+1).WriteArray(pixels[b])
            if nodata is not None:
                ds.GetRasterBand(b+1).SetNoDataValue(nodata)
        ds = None
        sources.append((path, nodata))
    real = ROOT / "tests/data/sentinel2_bgr_10m_1001x1001.tif"
    if digest(real) != "90e611b06752b44ddafd0259d12becd685ce10d0676bd533e4ede93bb7b655ce":
        raise ValueError("missing or wrong real C3 TIFF source")
    sources.append((real, None))
    c1_oracle = json.loads((ROOT / "tests/data/nvtiff_c1/oracle_windows_v1.json").read_text())
    c1_paths = set()
    for name in ("deflate_tile16_p2.tif", "deflate_tile256_p2.tif", "deflate32946_tile16_p2.tif"):
        path = ROOT / "tests/data/nvtiff_c1" / name
        if digest(path) != c1_oracle["fixtures"][name]["sha256"]:
            raise ValueError("wrong admitted C1 fixture")
        c1_paths.add(path)
        sources.append((path, None))
    records = []
    for path, nodata in sources:
        dataset = gdal.OpenEx(str(path), allowed_drivers=["GTiff"])
        pixels = dataset.ReadAsArray()
        if pixels.ndim == 2:
            pixels = pixels[None]
        _, h, w = pixels.shape
        definitions = [
            ("direct", "nearest", (0, 0, min(w, 7), min(h, 5)), None, False, None),
            ("fractional_default", "nearest", (".25", ".25", min(w-.25, 4.5), min(h-.25, 3.5)), None, False, None),
            ("physical_edges", "bilinear", (0, 0, min(w, 7), min(h, 5)), (10, 14), False, None),
            ("boundless_partial", "nearest", (-2, -1, 7, 5), (7, 9), True, 17),
            ("boundless_default", "nearest", (-2, -1, 7, 5), None, True, None),
            ("boundless_reduction", "nearest", (0, h-2, 1, 5), (3, 1), True, 99),
            ("boundless_outside", "nearest", (w+2, h+1, 5, 3), None, True, 17),
        ]
        if min(w, h) > 1:
            definitions += [
                ("bilinear_unit", "bilinear", ("2.25", "1.75", 4, 3), (3, 4), False, None),
                ("bilinear_up", "bilinear", ("2.75", "1.25", "4.5", "3.5"), (7, 9), False, None),
                ("tile_halo", "bilinear", ("14.25", "12.75", "3.5", "3.5"), (7, 7), False, None),
                ("one_row_roi", "bilinear", ("2.25", str(h-.75), "4.5", ".5"), (1, 9), False, None),
                ("one_col_roi", "bilinear", (str(w-.75), "2.25", ".5", "4.5"), (9, 1), False, None),
            ]
            for method in ("nearest", "bilinear"):
                for edge, win in (("left", (-1.25, .25, 4.5, 3.5)), ("top", (.25, -1.25, 4.5, 3.5)),
                                  ("right", (w-2.25, .25, 4.5, 3.5)), ("bottom", (.25, h-2.25, 4.5, 3.5))):
                    definitions.append((method+"_clip_"+edge, method, win, (7, 9), False, None))
        if path in c1_paths:
            definitions = [d for d in definitions if d[0] in
                ("fractional_default", "bilinear_up", "tile_halo", "boundless_partial", "boundless_outside")]
            definitions += [
                ("clipped_resize", "nearest", (w-3, 0, 8, 8), (8, 8), False, None),
                ("integer_resize", "nearest", (0, 0, 9, 8), (8, 8), False, None),
            ]
        for name, method, window, output, boundless, fill in definitions:
            case = dict(window=list(map(str, window)), source_hw=(h, w), output=output,
                method=method, dtype=str(pixels.dtype), nodata=nodata, fill=fill, boundless=boundless,
                validity="union" if method == "bilinear" else "preserve")
            raw, expected, status, coverage, roi = analytic(case, pixels)
            warp_case = dict(case, method="nearest") if min(h, w) == 1 else case
            warped, valid = gdal_warp(warp_case, pixels)
            np.testing.assert_allclose(raw, warped, rtol=0, atol=1e-9)
            np.testing.assert_array_equal(status == 0, valid)
            with rasterio.open(path) as reader:
                observed = reader.read(window=rasterio.windows.Window(*map(float, window)),
                    boundless=boundless, fill_value=fill)
            footprint, shape = geometry(case)
            matrix = (footprint[0], footprint[2]/shape[1], footprint[1], footprint[3]/shape[0])
            dyadic = all(v.denominator & (v.denominator-1) == 0 for v in map(Fraction, matrix))
            records.append(dict(case, id=path.stem+"/"+name, source_file=str(path), source_sha256=digest(path),
                output_hw=shape, effective=list(map(str, footprint)), expected=expected.tolist(),
                raw=raw.tolist(), status=status.tolist(), coverage=coverage.tolist(), donor_roi=roi,
                warp_observed=warped.tolist(), warp_valid=valid.tolist(),
                qualification="Warp+analytic",
                rasterio_default_hw=observed.shape[-2:], rasterio_default_pixels=observed.tolist(),
                arithmetic_atol=1e-9 if method == "bilinear" and not dyadic else 0))
    reference = directory / "reference.json"
    reference.write_text(json.dumps(encode(dict(reference=versions, cases=records)), indent=2)+"\n")
    files = {str(path): digest(path) for path, _ in sources}
    files["reference.json"] = digest(reference)
    (directory / "manifest.json").write_text(json.dumps(dict(reference=versions,
        generator=digest(__file__), sampling_authority=digest(ROOT / "scripts/generate_read_sampling_reference.py"),
        files=files), indent=2)+"\n")
    return verify(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    cases = build(args.directory)
    print(json.dumps(dict(cases=len(cases), band_values=sum(np.asarray(c["expected"]).size for c in cases))))
