# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned read pixels plus exact rational sampling; never imports cuGeo."""

import argparse
import hashlib
import json
import math
import subprocess
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "tests/data/read_sampling/reference.json"
MANIFEST = PATH.with_name("manifest.json")
REFERENCE = {"rasterio": "1.4.4", "gdal": "3.8.4", "affine": "3.0.1"}
DTYPES = ("uint8", "uint16", "int16", "int32", "float32", "float64")

def cases():
    nearest = [
        ("fractional_odd", (".75", ".25", "2.5", "2.5"), (2, 3)),
        ("fractional_default", (".75", ".25", "2.5", "2.5"), None),
        ("round_half", (".25", ".25", ".5", "1.5"), None),
        ("clip_left", ("-1.25", ".25", "4.5", "3.5"), (5, 7)),
        ("clip_top", (".25", "-1.25", "4.5", "3.5"), (5, 7)),
        ("clip_right", ("5.25", ".25", "4.5", "3.5"), (5, 7)),
        ("clip_bottom", (".25", "3.25", "4.5", "3.5"), (5, 7)),
        ("clip_all", (-2, -1, 11, 8), None),
        ("boundless_partial", (-2, -1, 6, 5), None),
        ("boundless_resize", (-2, -1, 6, 5), (7, 9)),
        ("boundless_default_zero", (-2, -1, 6, 5), None),
        ("boundless_right_bottom", (5, 3, 5, 4), (3, 7)),
        ("boundless_wholly_left", (-9, 0, 3, 2), None),
        ("boundless_wholly_right", (9, 0, 3, 2), None),
        ("boundless_wholly_top", (0, -9, 3, 2), None),
        ("boundless_wholly_bottom", (0, 9, 3, 2), None),
    ]
    bilinear = [
        ("fractional_up", (".75", ".25", "2.5", "2.5"), (5, 7)),
        ("fractional_unit", (".25", ".75", 3, 2), (2, 3)),
        ("interior_origin", ("2.75", "1.25", "2.5", "2.5"), (5, 7)),
        ("clip_left", ("-1.25", ".25", "4.5", "3.5"), (5, 7)),
        ("clip_top", (".25", "-1.25", "4.5", "3.5"), (5, 7)),
        ("clip_right", ("5.25", ".25", "4.5", "3.5"), (5, 7)),
        ("clip_bottom", (".25", "3.25", "4.5", "3.5"), (5, 7)),
        ("physical_edges", ("-.25", "-.25", "7.5", "5.5"), (10, 14)),
        ("thin_roi", (".75", "2.25", "2.5", ".25"), (1, 5)),
        ("single_row_decode_roi", (".75", "2.25", "2.5", ".5"), (1, 5)),
        ("single_col_decode_roi", ("2.25", ".75", ".5", "2.5"), (5, 1)),
        ("zero_weight", (".25", ".25", ".5", ".5"), (1, 1)),
    ]
    for method, definitions in (("nearest", nearest), ("bilinear", bilinear)):
        for name, window, output in definitions:
            for dtype in DTYPES:
                yield dict(id=f"{method}/{name}/{dtype}", method=method,
                           window=list(map(str, window)), output=output,
                           source_hw=(5, 7), dtype=dtype, nodata=None,
                           fill=17 if "boundless" in name and "default" not in name else None,
                           boundless="boundless" in name, validity="preserve")
    for dtype, nodata in (("uint16", 0), ("float32", "nan")):
        for method, name, window, output in [
            ("nearest", "raw_nodata", (0, 0, 7, 5), (7, 9)),
            ("nearest", "boundless_nodata_default", (-2, -1, 6, 5), None),
            ("nearest", "boundless_nodata_explicit", (-2, -1, 6, 5), None),
            ("bilinear", "union_nodata", (".25", ".25", 4, 3), (6, 8)),
            ("bilinear", "zero_weight_nodata", (".25", ".25", ".5", ".5"), (1, 1)),
        ]:
            yield dict(id=f"{method}/{name}/{dtype}", method=method,
                       window=list(map(str, window)), output=output,
                       source_hw=(5, 7), dtype=dtype, nodata=nodata,
                       fill=17 if "explicit" in name else None, boundless="boundless" in name,
                       validity="union" if method == "bilinear" else "preserve")
    for hw in ((1, 7), (5, 1), (1, 1)):
        h, w = hw
        yield dict(id=f"bilinear/singleton/{h}x{w}", method="bilinear",
                   window=["0", "0", str(w), str(h)], output=(h * 3, w * 3),
                   source_hw=hw, dtype="float32", nodata=None, fill=None,
                   boundless=False, validity="preserve")
    for name, window, boundless in [
        ("zero_width", (0, 0, 0, 3), False),
        ("zero_height", (0, 0, 3, 0), False),
        ("both_zero", (0, 0, 0, 0), False),
        ("disjoint", (9, 0, 2, 3), False),
        ("rounds_zero", (".25", ".25", ".49", 2), False),
        ("boundless_empty", (-2, 0, 0, 3), True),
    ]:
        for dtype in DTYPES:
            yield dict(id=f"empty/{name}/{dtype}", method="nearest", window=list(map(str, window)),
                       output=None, source_hw=(5, 7), dtype=dtype, nodata=None,
                       fill=None, boundless=boundless, validity="preserve")


def geometry(case):
    x, y, w, h = map(Q, case["window"])
    sh, sw = case["source_hw"]
    if not case["boundless"]:
        x, xe = max(Q(0), min(x, sw)), max(Q(0), min(x + w, sw))
        y, ye = max(Q(0), min(y, sh)), max(Q(0), min(y + h, sh))
        w, h = xe - x, ye - y
    dh, dw = case["output"] or (math.floor(h + Q(1, 2)), math.floor(w + Q(1, 2)))
    return (x, y, w, h), (dh, dw)


def image(case):
    if "source" in case:
        return np.array(case["source"], dtype=case["dtype"])
    h, w = case["source_hw"]
    data = np.array([[[20 + 40*b + 7*r + 2*c + 3*((r*c) % 3)
                      for c in range(w)] for r in range(h)] for b in range(3)],
                    dtype=case["dtype"])
    data[0, 0, 0] = 17  # Valid sample deliberately equal to explicit fill.
    if h > 1:
        data[2, 1, 0] = 0
    nodata = case["nodata"]
    if nodata is not None:
        value = np.nan if nodata == "nan" else nodata
        data[1, 0, min(1, w-1)] = value
        data[2, min(2, h-1), min(2, w-1)] = value
    return data


def contributors(case, x, y):
    h, w = case["source_hw"]
    if not (0 <= x < w and 0 <= y < h):
        return []
    if case["method"] == "nearest" or h == 1 or w == 1:
        return [(math.floor(y), math.floor(x), Q(1))]
    # Exact rational product weights, dropping outside/zero terms, implement
    # the mathematical physical-edge normalization independently of cuGeo.
    cx, cy = x - Q(1, 2), y - Q(1, 2)
    ix, iy = math.floor(cx), math.floor(cy)
    return [(r, c, wx*wy)
            for r, wy in ((iy, 1-(cy-iy)), (iy+1, cy-iy))
            for c, wx in ((ix, 1-(cx-ix)), (ix+1, cx-ix))
            if wx*wy and 0 <= r < h and 0 <= c < w]


def analytic(case, source):
    (x, y, w, h), (dh, dw) = geometry(case)
    default = case.get("reference_fill", np.nan if case["nodata"] == "nan" else case["nodata"] or 0)
    fill = default if case["fill"] is None else case["fill"]
    bands = source.shape[0]
    raw = np.full((bands, dh, dw), fill, dtype=np.float64)
    status = np.ones((dh, dw), dtype=np.uint8)
    coverage = np.zeros((dh, dw), dtype=bool)
    donors = set()
    for r in range(dh):
        for c in range(dw):
            sx, sy = x + Q(2*c+1, 2)*w/dw, y + Q(2*r+1, 2)*h/dh
            terms = contributors(case, sx, sy)
            if not terms:
                continue
            coverage[r, c] = True
            donors.update((rr, cc) for rr, cc, weight in terms)
            def valid(rr, cc):
                if case["validity"] != "union" or case["nodata"] is None:
                    return True
                if "reference_validity" in case:
                    return case["reference_validity"][rr][cc]
                samples = source[:, rr, cc]
                return not (np.isnan(samples).any() if case["nodata"] == "nan"
                            else (samples == case["nodata"]).any())
            terms = [(rr, cc, weight) for rr, cc, weight in terms if valid(rr, cc)]
            if not valid(math.floor(sy), math.floor(sx)) or not terms:
                status[r, c] = 2
                continue
            status[r, c] = 0
            total = sum(weight for rr, cc, weight in terms)
            for b in range(bands):
                samples = [(source[b, rr, cc], weight) for rr, cc, weight in terms]
                if any(np.isnan(value) for value, weight in samples):
                    raw[b, r, c] = np.nan
                else:
                    raw[b, r, c] = float(sum(Q(float(value))*weight
                                             for value, weight in samples) / total)
    roi = None
    if donors:
        rows, cols = zip(*donors)
        roi = [min(cols), min(rows), max(cols)-min(cols)+1, max(rows)-min(rows)+1]
    if np.issubdtype(source.dtype, np.integer):
        limits = np.iinfo(source.dtype)
        native = np.clip(np.rint(raw), limits.min, limits.max).astype(source.dtype)
    else:
        native = raw.astype(source.dtype)
    return raw, native, status, coverage, roi


def gdal_warp(case, source):
    from osgeo import gdal, osr
    footprint, (dh, dw) = geometry(case)
    x, y, w, h = map(float, footprint)
    sh, sw = case["source_hw"]
    crs = osr.SpatialReference()
    crs.ImportFromEPSG(32631)
    shared = case["validity"] == "union"
    bands = source.shape[0]
    src = gdal.GetDriverByName("MEM").Create("", sw, sh, bands+int(shared), gdal.GDT_Float64)
    src.SetGeoTransform((0, 1, 0, sh, 0, -1))
    src.SetProjection(crs.ExportToWkt())
    for b in range(bands):
        src.GetRasterBand(b+1).WriteArray(source[b].astype(np.float64))
    if shared:
        invalid = (~np.array(case["reference_validity"], dtype=bool) if "reference_validity" in case else
                   np.isnan(source).any(axis=0) if case["nodata"] == "nan"
                   else (source == case["nodata"]).any(axis=0))
        src.GetRasterBand(bands+1).WriteArray((~invalid).astype(np.float64)*255)
        src.GetRasterBand(bands+1).SetColorInterpretation(gdal.GCI_AlphaBand)
    dst = gdal.GetDriverByName("MEM").Create("", dw, dh, bands+1, gdal.GDT_Float64)
    dst.SetGeoTransform((x, w/dw, 0, sh-y, 0, -h/dh))
    dst.SetProjection(crs.ExportToWkt())
    default = case.get("reference_fill", np.nan if case["nodata"] == "nan" else case["nodata"] or 0)
    fill = default if case["fill"] is None else case["fill"]
    for b in range(bands):
        dst.GetRasterBand(b+1).Fill(fill)
    dst.GetRasterBand(bands+1).Fill(0)
    dst.GetRasterBand(bands+1).SetColorInterpretation(gdal.GCI_AlphaBand)
    gdal.Warp(dst, src, resampleAlg=case["method"], srcAlpha=shared,
              dstAlpha=True, errorThreshold=0, warpOptions=["SKIP_NOSOURCE=YES"])
    values = dst.ReadAsArray()
    return values[:bands], values[bands] != 0


def encode(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    return value


def provenance(files):
    return dict(schema="cugeo.raster.read-sampling-reference/v1", reference=REFERENCE,
                license="Apache-2.0", seed=0,
                command="uv run --project . --active --no-sync python scripts/generate_read_sampling_reference.py",
                oracle=dict(pixels="GDAL 3.8.4 Warp Float64 plus independent exact rational model",
                            validity="any-band union encoded as source alpha", approximation=0,
                            ordinary_reads="GTiff observations; no general RasterIO-filter equivalence"),
                generator=dict(path="scripts/generate_read_sampling_reference.py",
                               sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                files={name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())})


def verify_provenance(directory=PATH.parent):
    manifest = json.loads((directory / MANIFEST.name).read_text())
    names = manifest.get("files", {})
    if not names or PATH.name not in names or any(Path(name).name != name for name in names):
        raise ValueError("missing or invalid sampling reference files")
    files = {name: (directory / name).read_bytes() for name in names}
    if manifest != provenance(files):
        raise ValueError("sampling reference provenance is missing or stale")
    records = json.loads(files[PATH.name])["cases"]
    if not records or len({case["id"] for case in records}) != len(records):
        raise ValueError("empty or duplicate sampling reference cases")
    sources = {case["source_file"] for case in records}
    if set(names) != sources | {PATH.name, "native.rs", "native.h", "SOURCE_MANIFEST.json"}:
        raise ValueError("sampling source manifest is incomplete")


def source_manifest(files, records):
    def record(name, data):
        return dict(path=name, sha256=hashlib.sha256(data).hexdigest())
    generator = record("../../../scripts/generate_read_sampling_reference.py", Path(__file__).read_bytes())
    license_record = record("../../../LICENSE", (ROOT / "LICENSE").read_bytes())
    fixtures = []
    for name in sorted({case["source_file"] for case in records}):
        selected = [case for case in records if case["source_file"] == name]
        case = selected[0]
        h, w = case["source_hw"]
        profile = case.get("profile", "uncompressed_strips")
        tiled = profile == "deflate_tiles"
        base_h, base_w = (2*h, 2*w) if profile == "overview" else (h, w)
        fixtures.append(dict(id="read-sampling." + name.removesuffix(".tif"),
            artifact=record(name, files[name]),
            source=dict(id="deterministic-rational-sampling-grid", file=generator,
                provenance=dict(kind="first-party", origin="scripts/generate_read_sampling_reference.py",
                    revision=generator["sha256"], retrieved_on="2026-11-13",
                    description="Deterministic synthetic native-dtype samples; full inputs in reference.json."),
                license=dict(name="Apache-2.0", url="https://www.apache.org/licenses/LICENSE-2.0",
                    record=license_record, redistribution="allowed", required_notice=None)),
            recipe=dict(kind="generation", id="read-sampling", version=generator["sha256"], seed=0,
                tool=dict(name="Rasterio/GDAL/Affine", version="1.4.4/3.8.4/3.0.1"),
                command=["uv", "run", "python", "scripts/generate_read_sampling_reference.py"],
                options=dict(profile=profile, cases=[c["id"] for c in selected]), inputs=[generator]),
            structure=dict(format_family="tiff", container="bigtiff" if profile == "lzw_separate_big" else "tiff",
                width=base_w, height=base_h, components=len(case["source_values"]), dtype=case["dtype"],
                sample_bits=np.dtype(case["dtype"]).itemsize*8,
                byte_order="big" if profile == "uncompressed_big_endian" else "little",
                interleave="band" if profile == "lzw_separate_big" else "pixel",
                organization="tiles" if tiled else "strips",
                block=dict(kind="tile", width=16, height=16) if tiled else None,
                compression="deflate" if tiled else "lzw" if profile == "lzw_separate_big" else "uncompressed",
                predictor=str(3 if case["dtype"].startswith("float") else 2) if tiled else "1",
                levels=2 if profile == "overview" else 1, source_window=[0, 0, base_w, base_h],
                metadata=dict(nodata=case["nodata"], selected_image=case.get("image_index", 0),
                    selected_shape=[h, w])),
            oracle=dict(producer=dict(name="GDAL Warp and exact rational model", version="3.8.4"),
                driver=dict(required="GTiff", observed="GTiff"), options=dict(case_ids=[c["id"] for c in selected],
                    validity="alpha union for bilinear; per-band preservation for nearest"),
                pixels=record(PATH.name, files[PATH.name]), status=None, expected_error=None),
            expectation=dict(support_classification="required", outcome="success",
                failure_phase=None, destination_mutation="expected-output")))
    return (json.dumps(dict(schema_version=1, manifest_type="curaster-fixture-oracle-manifest",
        **{"$schema": "https://curaster.local/schemas/fixture-oracle-manifest-v1.json"}, fixtures=fixtures), indent=2)+"\n").encode()


def generate():
    import affine
    import rasterio
    from rasterio.io import MemoryFile
    from osgeo import gdal
    versions = dict(rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__, affine=affine.__version__)
    if versions != REFERENCE or gdal.VersionInfo("RELEASE_NAME") != REFERENCE["gdal"]:
        raise RuntimeError("requires Rasterio 1.4.4 linked GDAL 3.8.4 and Affine 3.0.1")
    gdal.UseExceptions()
    definitions = list(cases())
    for dtype in ("int16", "int32"):
        for nodata in (-1.25, -1.5, .25):
            for method in ("nearest", "bilinear"):
                boundless = method == "nearest"
                definitions.append(dict(id=f"signed_nodata/{dtype}/{nodata}/{method}", method=method,
                    window=["-1", "0", "5", "2"] if boundless else [".25", ".25", "2.5", "1.5"],
                    output=(2, 5) if boundless else (3, 5), source_hw=(2, 3), dtype=dtype,
                    nodata=nodata, fill=None, boundless=boundless, reference_nodata=True,
                    validity="preserve" if boundless else "union",
                    source=[[[-2,-1,0],[1,2,3]], [[-1,0,1],[2,3,4]], [[-2,-1,0],[3,2,1]]]))
    for dtype in ("float32", "float64"):
        for nodata, fill, boundless in ((None, float("nan"), True), ("nan", None, False), ("nan", None, True),
                                      (None, float("inf"), True), (None, float("-inf"), True)):
            definitions.append(dict(id=f"nonfinite/{dtype}/{nodata}/{fill}/{boundless}", method="nearest" if boundless else "bilinear",
                window=["-2", "-1", "6", "5"] if boundless else [".25", ".25", "4", "3"],
                output=(6, 8), source_hw=(5, 7), dtype=dtype, nodata=nodata, fill=fill,
                boundless=boundless, validity="preserve" if boundless else "union"))
    for output_height in range(3, 8):
        for span in (3, 4, 5):
            definitions.append(dict(id=f"boundless_read_observation/{span}/{output_height}",
                method="nearest", window=["5", "3", "5", str(span)], output=(output_height, 7),
                source_hw=(5, 7), dtype="uint8", nodata=None, fill=17,
                boundless=True, validity="preserve"))
    definitions.append(dict(id="boundless_read_observation/minimal", method="nearest",
        window=["0", "1", "1", "5"], output=(3, 1), source_hw=(3, 1), dtype="uint8",
        nodata=None, fill=99, boundless=True, validity="preserve", source=[[[10], [20], [30]]]))
    for dtype in DTYPES:
        for method in ("nearest", "bilinear"):
            definitions.append(dict(id=f"integer_reduction/{method}/{dtype}", method=method,
                window=["1", "1", "4", "4"], output=(2, 2), source_hw=(5, 7),
                dtype=dtype, nodata=None, fill=None, boundless=False, validity="preserve"))
            for boundless in ((False, True) if method == "nearest" else (False,)):
                definitions.append(dict(id=f"nodata/{method}/{dtype}/{boundless}", method=method,
                    window=["-2", "-1", "6", "5"] if boundless else [".25", ".25", "4", "3"],
                    output=(6, 8), source_hw=(5, 7), dtype=dtype, nodata=0, fill=None,
                    boundless=boundless, validity="union" if method == "bilinear" else "preserve"))
        for profile in ("deflate_tiles", "lzw_separate_big", "uncompressed_big_endian"):
            for method in ("nearest", "bilinear"):
                definitions.append(dict(id=f"profiles/{profile}/{method}/{dtype}", method=method,
                    window=[".75", ".25", "4.5", "3.5"], output=(7, 9), source_hw=(5, 7),
                    dtype=dtype, nodata=None, fill=None, boundless=False, validity="preserve", profile=profile))
    for method in ("nearest", "bilinear"):
        definitions.append(dict(id=f"selected_image/{method}", method=method,
            window=[".75", ".25", "4.5", "3.5"], output=(7, 9), source_hw=(5, 7),
            dtype="uint16", nodata=None, fill=None, boundless=False, validity="preserve",
            profile="overview", image_index=1))
    files, records, api_arguments = {}, [], []
    for case in definitions:
        source = image(case)
        footprint, hw = geometry(case)
        profile = case.get("profile", "uncompressed_strips")
        options = dict(driver="GTiff", width=source.shape[2], height=source.shape[1],
                       count=source.shape[0], dtype=source.dtype.name, interleave="pixel",
                       transform=affine.Affine(1, 0, 0, 0, -1, source.shape[1]))
        if case["nodata"] is not None:
            options["nodata"] = float(case["nodata"])
        if profile == "deflate_tiles":
            options.update(compress="deflate", tiled=True, blockxsize=16, blockysize=16,
                           predictor=3 if source.dtype.kind == "f" else 2)
        elif profile == "lzw_separate_big":
            options.update(compress="lzw", interleave="band", BIGTIFF="YES", blockysize=2)
        elif profile == "uncompressed_big_endian":
            options.update(ENDIANNESS="BIG")
        encoded_source = source
        if profile == "overview":
            encoded_source = source.repeat(2, axis=1).repeat(2, axis=2)
            options.update(width=encoded_source.shape[2], height=encoded_source.shape[1])
        with MemoryFile() as memory:
            with memory.open(**options) as output:
                output.write(encoded_source)
            if profile == "overview":
                dataset = gdal.Open(memory.name, gdal.GA_Update)
                dataset.BuildOverviews("NEAREST", [2])
                dataset = None
            encoded = memory.read()
            name = hashlib.sha256(encoded).hexdigest() + ".tif"
            files[name] = encoded
            ordinary = None
            default_shape = None
            with (rasterio.open(f"GTIFF_DIR:2:{memory.name}") if profile == "overview" else memory.open()) as reader:
                np.testing.assert_array_equal(reader.read(), source)
                window = rasterio.windows.Window(*map(float, case["window"]))
                if case.get("reference_nodata"):
                    dataset = gdal.Open(reader.name)
                    masks = np.stack([np.frombuffer(dataset.GetRasterBand(b+1).GetMaskBand().ReadRaster(), dtype=np.uint8)
                                      .reshape(source.shape[1:]) != 0 for b in range(source.shape[0])])
                    case["reference_validity"] = masks.all(axis=0).tolist()
                    case["reference_fill"] = float(reader.read(1, window=rasterio.windows.Window(-1, 0, 1, 1), boundless=True)[0, 0])
                raw, native, status, coverage, roi = analytic(case, source)
                if case["id"] == "nearest/fractional_odd/uint8":
                    for indexes in (None, 1, [1], [3, 1, 3]):
                        shape = (2, 3) if isinstance(indexes, int) else (3 if indexes is None else len(indexes), 2, 3)
                        try:
                            reader.read(indexes=indexes, out=np.empty(shape, dtype="uint8"), out_shape=shape)
                        except (ValueError, TypeError) as error:
                            api_arguments.append(dict(indexes=indexes, shape=shape, error=type(error).__name__))
                        else:
                            raise AssertionError("reference accepted out plus out_shape")
                if case["output"] is None:
                    default_shape = list(reader.read(window=window, boundless=case["boundless"],
                        fill_value=case["fill"]).shape[-2:])
                    if default_shape != list(hw):
                        raise AssertionError(f"reference default dimensions differ: {case['id']}")
                if all(hw):
                    ordinary = reader.read(window=window, out_shape=(source.shape[0], *hw),
                        boundless=case["boundless"], fill_value=case["fill"],
                        resampling=getattr(rasterio.enums.Resampling, case["method"]))
                    if case["method"] == "nearest" and not case["boundless"]:
                        np.testing.assert_array_equal(ordinary, native, err_msg=case["id"])
        warp_observation = None
        if all(hw):
            warped, valid = gdal_warp(case, source)
            if case["id"].startswith("integer_reduction/bilinear"):
                warp_observation = warped.tolist()
            else:
                np.testing.assert_allclose(warped, raw, rtol=0, atol=1e-10, equal_nan=True, err_msg=case["id"])
                np.testing.assert_array_equal(valid, status == 0, err_msg=case["id"])
        x, y, width, height = footprint
        matrix = [x, width / hw[1], 0, y, 0, height / hw[0]] if all(hw) else None
        records.append(encode(dict(**case, source_file=name, effective=list(map(str, footprint)),
            output_hw=hw, source_sha256=hashlib.sha256(source.tobytes()).hexdigest(),
            source_values=source.tolist(),
            expected=native.tolist(), raw=raw.tolist(), status=status.tolist(),
            coverage=coverage.tolist(), donor_roi=roi,
            coordinate_map=list(map(str, matrix)) if matrix else None,
            ordinary_read=ordinary.tolist() if ordinary is not None else None,
            rasterio_default_hw=default_shape,
            warp_reduction_observation=warp_observation,
            ordinary_differences=np.argwhere(~((ordinary == native) | (np.isnan(ordinary) & np.isnan(native)))).tolist()
                if ordinary is not None else None,
            atol=2e-5 if case["dtype"] == "float32" else 1e-10 if case["dtype"] == "float64" else 0)))
    files[PATH.name] = (json.dumps(dict(reference=REFERENCE, numpy=np.__version__, cases=records, api_arguments=api_arguments), indent=2, allow_nan=False) + "\n").encode()
    files["native.rs"] = native_cases(records)
    minimal = next(c for c in records if c["id"] == "boundless_read_observation/minimal")
    header = ("/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
              " * SPDX-License-Identifier: Apache-2.0 */\n\n")
    header += f'static const char sampling_source[] = "tests/data/read_sampling/{minimal["source_file"]}";\n'
    header += 'static const double sampling_window[] = {' + ', '.join(str(float(v)) for v in minimal['window']) + '};\n'
    header += 'static const unsigned char sampling_expected[] = {' + ', '.join(str(v) for row in minimal['expected'][0] for v in row) + '};\n'
    files["native.h"] = header.encode()
    files["SOURCE_MANIFEST.json"] = source_manifest(files, records)
    return files


def native_cases(records):
    def number(value):
        return "f64::NAN" if math.isnan(float(value)) else repr(float(value))
    types = dict(zip(DTYPES, ("U8", "U16", "I16", "I32", "F32", "F64")))
    lines = ["// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
             "// SPDX-License-Identifier: Apache-2.0", "", "const CASES: &[Case] = &["]
    for case in records:
        if not any(value in case["id"] for value in ("nearest/fractional_odd", "nearest/fractional_default", "bilinear/interior_origin", "bilinear/fractional_unit", "boundless_wholly_right", "empty/", "observation/minimal")):
            continue
        values = np.array(case["expected"], dtype=np.float64)
        values = values.transpose(1, 2, 0).ravel() if all(case["output_hw"]) else []
        fill = "None" if case["fill"] is None else f"Some({number(case['fill'])})"
        lines.extend(["Case {", f'name: "{case["id"]}",', f'source_file: "{case["source_file"]}",',
            "window: [" + ", ".join(number(v) for v in case["window"]) + "],",
            f'image: {case["source_hw"]}, output: {case["output_hw"]},',
            f'default_shape: {str(case["output"] is None).lower()},',
            f'dtype: NativeSampleType::{types[case["dtype"]]}, bands: {len(case["expected"])},',
            f'method: Interpolation::{case["method"].title()}, boundless: {str(case["boundless"]).lower()}, fill: {fill},',
            "expected: &[" + ", ".join(number(v) for v in values) + "],", f'atol: {number(case["atol"])},', "},"])
    lines.append("];\n")
    return subprocess.run(["rustfmt", "--edition", "2021", "--emit", "stdout"],
        input="\n".join(lines).encode(), capture_output=True, check=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    files = generate()
    manifest = (json.dumps(provenance(files), indent=2) + "\n").encode()
    if args.check:
        verify_provenance()
        if MANIFEST.read_bytes() != manifest or any((PATH.parent / name).read_bytes() != data for name, data in files.items()):
            raise SystemExit("sampling reference differs from pinned generation")
    else:
        PATH.parent.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (PATH.parent / name).write_bytes(data)
        MANIFEST.write_bytes(manifest)
    print(f"read sampling reference: {len(json.loads(files[PATH.name])['cases'])} cases")


if __name__ == "__main__":
    main()
