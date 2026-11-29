# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused real-codec inputs using the canonical independent sampling oracle."""

import argparse
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.generate_read_sampling_reference import analytic, encode, geometry, gdal_warp, REFERENCE, ROOT
from scripts.fixture_manifest import verify_manifest


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["generator"] != digest(__file__) or manifest["reference"] != REFERENCE:
        raise ValueError("stale JPEG2000 sampling provenance")
    if manifest["sampling_authority"] != digest(ROOT / "scripts/generate_read_sampling_reference.py"):
        raise ValueError("stale shared sampling authority")
    files = manifest["files"]
    if not files or "reference.json" not in files:
        raise ValueError("empty JPEG2000 sampling evidence")
    for name, expected in files.items():
        path = Path(name) if Path(name).is_absolute() else directory / name
        if digest(path) != expected:
            raise ValueError(f"JPEG2000 reference hash mismatch: {name}")
    reference = json.loads((directory / "reference.json").read_text())
    cases = reference["cases"]
    if not reference["validity_cases"]:
        raise ValueError("empty JPEG2000 validity evidence")
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("empty or duplicate JPEG2000 sampling cases")
    return cases


def build(directory):
    import affine
    import rasterio
    from osgeo import gdal

    versions = dict(rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__, affine=affine.__version__)
    if versions != REFERENCE or gdal.VersionInfo("RELEASE_NAME") != REFERENCE["gdal"]:
        raise RuntimeError("requires pinned Rasterio 1.4.4/GDAL 3.8.4/Affine 3.0.1")
    gdal.UseExceptions()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    verify_manifest(ROOT / "tests/data/jpeg2000/SOURCE_MANIFEST.json", repository_root=ROOT)
    subprocess.run([sys.executable, str(ROOT / "tools/check-f1-corpus.py")], cwd=ROOT, check=True)
    paths = [ROOT / "tests/data/jpeg2000" / name for name in
             ("geojp2_u8_c1.jp2", "geojp2_u16_c3.jp2", "raw_u8_c4_tiled.j2k")]
    paths.append(ROOT / "tests/data/f1/jp2-u16-c3-cprl.jp2")
    odd = directory / "odd_u16_c1.j2k"
    source = gdal.GetDriverByName("MEM").Create("", 131, 129, 1, gdal.GDT_UInt16)
    y, x = np.mgrid[:129, :131]
    source.GetRasterBand(1).WriteArray(((17 + 31*x + 43*y + x*y % 29) % 65536).astype(np.uint16))
    encoded = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(odd), source,
        options=["CODEC=J2K", "REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=3", "YCC=NO",
                 "BLOCKXSIZE=64", "BLOCKYSIZE=48"])
    encoded = source = None
    paths.append(odd)
    records, excluded, validity_cases = [], [], []
    for path in paths:
        dataset = gdal.OpenEx(str(path), allowed_drivers=["JP2OpenJPEG"])
        if dataset.GetDriver().ShortName != "JP2OpenJPEG":
            raise RuntimeError("wrong JPEG2000 oracle driver")
        sw, sh = dataset.RasterXSize, dataset.RasterYSize
        if path.name == "raw_u8_c4_tiled.j2k":
            pixels = dataset.ReadAsArray()
            nodata = int(pixels[1, 3, 2])
            for method in ("nearest", "bilinear"):
                case = dict(window=[".25", "1.25", "4", "3"], source_hw=(sh, sw),
                    output=(6, 8), method=method, dtype=pixels.dtype.name, nodata=nodata,
                    fill=None, boundless=False, validity="union" if method == "bilinear" else "preserve")
                raw, expected, status, coverage, _ = analytic(case, pixels)
                warped, valid = gdal_warp(case, pixels)
                np.testing.assert_allclose(raw, warped, rtol=0, atol=1e-9)
                np.testing.assert_array_equal(status == 0, valid)
                validity_cases.append(dict(case, source_file=str(path), source_sha256=digest(path),
                    expected=expected.tolist(), status=status.tolist(), coverage=coverage.tolist()))
        definitions = [
            ("fractional_default", "nearest", (".75", ".25", "2.5", "2.5"), None, False, None, 0),
            ("fractional_nearest", "nearest", ("1.25", "2.75", "5.5", "3.5"), (7, 11), False, None, 0),
            ("bilinear_unit", "bilinear", ("1.25", "2.75", 5, 3), (3, 5), False, None, 0),
            ("bilinear_up", "bilinear", ("1.25", "2.75", "5.5", "4.5"), (9, 11), False, None, 0),
            ("bilinear_single_row_roi", "bilinear", (".75", str(sh-.75), "2.5", ".5"), (1, 5), False, None, 0),
            ("bilinear_single_col_roi", "bilinear", (str(sw-.75), ".75", ".5", "2.5"), (5, 1), False, None, 0),
            ("tile_crossing", "bilinear", (str(min(sw-6, 62.75)), str(min(sh-5, 46.25)), "4.5", "3.5"), (7, 9), False, None, 0),
            ("selected_fractional", "bilinear", ("1.25", "2.75", "7.5", "6.5"), (4, 4), False, None, 1),
            ("auto_fractional", "bilinear", (".25", ".75", str(sw-.5), str(sh-1.5)),
                (math.ceil(sh/2), math.ceil(sw/2)), False, None, None),
            ("boundless_partial", "nearest", (-2, -1, 7, 5), (7, 9), True, 17, 0),
            ("boundless_default", "nearest", (-2, -1, 7, 5), (7, 9), True, None, 0),
            ("boundless_wholly_outside", "nearest", (sw+3, sh+2, 5, 3), (3, 5), True, 17, 0),
            ("boundless_wholly_outside_reduced", "nearest", (sw, 0, 1, 4), (2, 1), True, 17, 1),
            ("boundless_reduced_physical_edge", "nearest", (sw-2, 0, 4, 4), (8, 8), True, 17, 1),
        ]
        if path.name == "odd_u16_c1.j2k":
            definitions.extend([
                ("boundless_reduced_exact_right_edge", "nearest", (130, 0, 2, 1), (1, 1), True, 17, 1),
                ("boundless_reduced_exact_bottom_edge", "nearest", (0, 128, 1, 2), (1, 1), True, 17, 1),
            ])
        for method in ("nearest", "bilinear"):
            for edge, window in (("left", (-1.25, .25, 4.5, 3.5)), ("top", (.25, -1.25, 4.5, 3.5)),
                                 ("right", (sw-2.25, .25, 4.5, 3.5)), ("bottom", (.25, sh-2.25, 4.5, 3.5))):
                definitions.append((method+"_clip_"+edge, method, window, (7, 9), False, None, 0))
        for name, method, window, output, boundless, fill, level in definitions:
            if (level is None or level > 0) and dataset.GetRasterBand(1).GetOverviewCount() == 0:
                excluded.append(dict(case=path.name+"/"+name,
                    reason="GDAL JP2OpenJPEG omits small selected grids from its overview API"))
                continue
            case = dict(window=list(map(str, window)), source_hw=(sh, sw), output=output,
                        method=method, dtype="uint8", nodata=None, fill=fill, boundless=boundless, validity="preserve")
            footprint, shape = geometry(case)
            selected = 0
            if level is None:
                ratio = min(footprint[2] / shape[1], footprint[3] / shape[0])
                for candidate in range(1, dataset.GetRasterBand(1).GetOverviewCount()+1):
                    if Q(2**candidate) < Q(6, 5)*ratio:
                        selected = candidate
                    else:
                        break
            else:
                selected = level
            planes = []
            for band in range(1, dataset.RasterCount+1):
                native_band = dataset.GetRasterBand(band)
                planes.append((native_band.GetOverview(selected-1) if selected else native_band).ReadAsArray())
            pixels = np.stack(planes)
            divisor = 2**selected
            projected = tuple(value / divisor for value in footprint)
            sampling = dict(case, window=list(map(str, projected)), source_hw=pixels.shape[1:],
                            output=shape, boundless=True, dtype=pixels.dtype.name)
            raw, expected, status, coverage, roi = analytic(sampling, pixels)
            warp_case = dict(sampling, method="nearest") if 1 in pixels.shape[1:] else sampling
            warped, warp_valid = gdal_warp(warp_case, pixels)
            base_case = dict(case, output=shape, method="nearest", fill=0)
            _, _, _, physical, _ = analytic(base_case, np.ones((1, sh, sw), dtype=np.uint8))
            _, warp_physical = gdal_warp(base_case, np.ones((1, sh, sw), dtype=np.uint8))
            np.testing.assert_array_equal(physical, warp_physical)
            for array in (raw, expected, warped):
                array[:, ~physical] = 0 if fill is None else fill
            status[~physical] = 1
            coverage &= physical
            warp_valid &= warp_physical
            np.testing.assert_allclose(raw, warped, rtol=0, atol=1e-9)
            np.testing.assert_array_equal(status == 0, warp_valid)
            if not coverage.any():
                roi = None
            with rasterio.open(path) as reader:
                observed_shape = reader.read(window=rasterio.windows.Window(*map(float, window)),
                    boundless=boundless, fill_value=fill).shape[-2:]
            matrix = (projected[0], projected[2]/shape[1], Q(0), projected[1], Q(0), projected[3]/shape[0])
            dyadic = all(value.denominator & (value.denominator-1) == 0 for value in matrix)
            records.append(dict(id=path.name+"/"+name, source_file=str(path), source_sha256=digest(path),
                selected_source_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                window=list(map(str, window)), output=output, output_hw=shape, method=method,
                boundless=boundless, fill=fill, discard_levels=level, selected_level=selected,
                selected_shape=pixels.shape[1:], source_shape=(sh, sw), dtype=pixels.dtype.name,
                effective=list(map(str, footprint)), selected_map=list(map(str, matrix)),
                expected=expected.tolist(), raw=raw.tolist(), status=status.tolist(), coverage=coverage.tolist(),
                donor_roi=roi, rasterio_default_hw=observed_shape, atol=0,
                arithmetic_atol=1e-9 if method == "bilinear" and not dyadic else 0))
    reference = directory / "reference.json"
    reference.write_text(json.dumps(encode(dict(reference=versions, numpy=np.__version__,
        cases=records, excluded=excluded, validity_cases=validity_cases)), indent=2)+"\n")
    files = {str(path): digest(path) for path in paths}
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
    print(json.dumps(dict(cases=len(cases), band_values=sum(np.asarray(case["expected"]).size for case in cases))))
