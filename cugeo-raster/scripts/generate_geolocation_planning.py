# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate merge-tier registered geometry planning observations with GDAL 3.8.4."""

import argparse
import ctypes as ct
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import struct
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "tests/data/geolocation_planning"
SOURCES = {
    "https://raw.githubusercontent.com/OSGeo/gdal/v3.8.4/alg/gdalgeoloc.cpp":
        "4afdbb09b05ffc1edd32609296915ef0e74ce7cd6642e6a1052592c477220c1f",
    "https://raw.githubusercontent.com/OSGeo/gdal/v3.8.4/alg/gdalgeoloc.h":
        "372907248e0e154691280b4b7dd592fcdc17da0cb82331c6d6399286ac8822fb",
    "https://raw.githubusercontent.com/OSGeo/gdal/v3.8.4/alg/rasterfill.cpp":
        "1dae3f4c6933563b498527dfc17dff16d7c35b78bfbf4c50f6acf5519de805e5",
    "https://raw.githubusercontent.com/OSGeo/gdal/v3.8.4/alg/gdalgeoloc_dataset_accessor.h":
        "a8d27a80b6ac75f971ff7dbd5e6c42a03c899e53e607e54ed06368430fe64129",

}


def bits(value):
    return struct.pack("<d", value).hex()


def value(raw):
    return struct.unpack("<d", bytes.fromhex(raw))[0]


def model(p, line, nonlinear=False):
    return (500000 + 20*p + (p*line/32 if nonlinear else 0),
            70 - 10*line + (p*line/64 if nonlinear else 0))


def inputs():
    result = []

    def plane(name, shape=(4, 6), nodes=(4, 6), offset=(0, 0),
              step=None, center=False, separable=False, nonlinear=False,
              coordinate_types=("float64", "float64"), strided=False):
        h, w = shape
        ny, nx = nodes
        if step is None:
            step = F(w, nx), F(h, ny)
        shift = F(1, 2) if center else F(0)
        ps = [F(offset[0]) + F(step[0])*(i+shift) for i in range(nx)]
        ls = [F(offset[1]) + F(step[1])*(j+shift) for j in range(ny)]
        x = [[model(p, line, nonlinear)[0] for p in ps] for line in ls]
        y = [[model(p, line, nonlinear)[1] for p in ps] for line in ls]
        if separable:
            x, y = [x[0]], [[row[0] for row in y]]
        query = [[F(0), F(0)], [F(w), F(0)], [F(0), F(h)],
                 [F(w), F(h)], [F(w, 2), F(h, 2)],
                 [F(-1, 4), F(h, 2)], [F(w)+F(1, 4), F(h, 2)],
                 [F(w, 2), F(h)+F(1, 4)], [F(5, 2), F(3, 2)]]
        result.append(dict(name=name, source_shape=list(shape),
                           x=[[bits(float(a)) for a in row] for row in x],
                           y=[[bits(float(a)) for a in row] for row in y],
                           offsets=list(map(float, offset)), steps=list(map(float, step)),
                           center=center, separable=separable, crs=32631,
                           coordinate_types=list(coordinate_types), strided=strided,
                           x_nodata=None, analytic=True,
                           source_queries=[[float(a), float(b)] for a, b in query],
                           ground_expected=[[float(v) for v in model(a, b, nonlinear)]
                                            for a, b in query]))

    plane("full-pair")
    plane("coarse-pair", nodes=(2, 3))
    plane("unequal-pair", nodes=(3, 4))
    plane("oversampled-pair", nodes=(8, 12))
    plane("registered-13x7", shape=(7, 13), nodes=(2, 2), step=(13, 7))
    plane("dense-13x7", shape=(7, 13), nodes=(7, 13))
    plane("boundary-2x2-plane-13x7", shape=(7, 13), nodes=(2, 2), step=(1, 1))
    plane("offsets", nodes=(3, 4), offset=(-2, -3), step=(2, 3))
    plane("signed-unequal", nodes=(5, 4), offset=(6, 4), step=(-2, -1))
    plane("center-half-step", nodes=(3, 4), offset=(-1, -2), step=(2, 4), center=True)
    plane("separable", nodes=(3, 4), separable=True)
    plane("mixed-types-strided", nodes=(2, 3),
          coordinate_types=("float32", "float64"), strided=True)
    plane("nonaffine", nodes=(3, 4), nonlinear=True)
    plane("nonaffine-center-signed", nodes=(4, 5), offset=(7, -2),
          step=(-2, 2), center=True, nonlinear=True)
    plane("multi-block-dense", shape=(8, 32), nodes=(8, 32), step=(1, 1),
          coordinate_types=("float32", "float64"), strided=True)
    plane("multi-block-center", nodes=(17, 19), offset=(-2, -3), step=(F(1, 2), F(5, 4)),
          center=True)
    plane("utm-to-geographic-planning")
    result[-1]["target_crs"] = 4326
    for name, seam in (("geographic-mercator-planning", False), ("geographic-seam-planning", True)):
        plane(name, nodes=(4, 3))
        case = result[-1]
        case["crs"] = 4326
        case["target_crs"] = 4326 if seam else 3857
        def convert(x, y):
            x = (x-500000)/40 + (179.5 if seam else 10)
            return (x-360 if x>180 else x), (y-70)/4+45
        case["x"] = [[bits(convert(value(v), 70)[0]) for v in row] for row in case["x"]]
        case["y"] = [[bits(convert(500000, value(v))[1]) for v in row] for row in case["y"]]
        case["ground_expected"] = [list(convert(x, y)) for x, y in case["ground_expected"]]
    for name, mutate in (
        ("fold", lambda c: c.update(x=[[bits(500000.0), bits(500040.0), bits(500000.0)]
                                        for _ in range(4)])),
        ("x-hole", lambda c: c["x"][1].__setitem__(1, bits(-9999.0))),
        ("y-unmarked-nonfinite", lambda c: c["y"][1].__setitem__(1, bits(math.nan))),
        ("all-x-nodata", lambda c: c.update(x=[[bits(-9999.0)]*3 for _ in range(4)])),
        ("collapsed", lambda c: c.update(x=[[bits(500000.0)]*3 for _ in range(4)])),
    ):
        plane(name, nodes=(4, 3))
        c = result[-1]
        c["analytic"] = False
        c["ground_expected"] = None
        if "nodata" in name or name == "x-hole":
            c["x_nodata"] = bits(-9999.0)
        mutate(c)
    def endpoint_case(name, shape, *, degrees=False, translate=0, registered=False,
                      separable=False, target=None, translation=None):
        h, w = shape
        ny, nx = (3, 4) if registered else shape
        offsets = (w, -2) if registered else (0, 0)
        steps = (-2, 3) if registered else (1, 1)
        center = registered
        if degrees:
            coordinates = lambda i, j: (F(i)-2+F(j*j, 100)+translate,
                                        2-F(j)+F(i*i, 100)+translate)
        else:
            coordinates = lambda i, j: (20*i+F(3*j, 4)+F(i*j, 250)+F(7*j*j, 10000)+translate,
                                        -20*j+F(i, 2)-F(3*i*i, 1000)+F(i*j, 500)+translate)
        nodes = [[tuple(float(v) for v in coordinates(i, j)) for i in range(nx)] for j in range(ny)]
        if translation is not None:
            for j in range(ny):
                for i in range(nx):
                    if degrees:
                        x, y = (i-nx//2)+.01*j*j, (ny//2-j)+.01*i*i
                    else:
                        x = 20.*i+.75*j+.004*i*j+.0007*j*j
                        y = -20.*j+.5*i-.003*i*i+.002*i*j
                    nodes[j][i] = x+translation[0], y+translation[1]
        if separable:
            nodes = [[(float(i), float(-j)) for i in range(nx)] for j in range(ny)]
        queries = [[0., 0.], [float(w), 0.], [0., float(h)], [float(w), float(h)],
                   [w/2, h/2], [.9, 0.], [0., .9], [float(w-1), float(h-1)], [1., 1.]]
        def interpolate(p, line):
            u = (F(p)-offsets[0])/steps[0]-(F(1, 2) if center else 0)
            v = (F(line)-offsets[1])/steps[1]-(F(1, 2) if center else 0)
            i, j = min(max(math.floor(u), 0), nx-2), min(max(math.floor(v), 0), ny-2)
            u, v = u-i, v-j
            return [float(sum(F(nodes[j+dy][i+dx][axis]) * wx * wy
                              for dx, wx in ((0, 1-u), (1, u))
                              for dy, wy in ((0, 1-v), (1, v)))) for axis in range(2)]
        result.append(dict(name=name, source_shape=list(shape),
                           x=[[bits(p[0]) for p in row] for row in (nodes[:1] if separable else nodes)],
                           y=[[bits(row[0][1]) for row in nodes]] if separable else [[bits(p[1]) for p in row] for row in nodes],
                           offsets=list(map(float, offsets)), steps=list(map(float, steps)),
                           center=center, separable=separable, crs=4326 if degrees else 32631,
                           coordinate_types=["float64", "float64"], strided=False,
                           x_nodata=None, analytic=True, source_queries=queries,
                           ground_expected=[interpolate(*q) for q in queries]))
        if target is not None:
            result[-1]["target_crs"] = target

    endpoint_case("near-origin-4x6", (4, 6))
    result[-1]["image"] = [[[1+3*i+7*j for i in range(6)] for j in range(4)],
                           [[11+i*i+5*j for i in range(6)] for j in range(4)]]
    endpoint_case("near-origin-16x16", (16, 16))
    endpoint_case("translated-4x6", (4, 6), translate=1000)
    endpoint_case("near-origin-registered", (7, 13), registered=True)
    endpoint_case("near-origin-separable", (4, 6), separable=True)
    endpoint_case("degree-tiepoints-5x5", (5, 5), degrees=True, target=3857)
    endpoint_case("degree-tiepoints-shifted", (5, 5), degrees=True, translate=F(1, 2), target=3857)
    endpoint_case("degree-tiepoints-subnanodegree", (5, 5), degrees=True, translate=F(1, 10**9), target=3857)
    plane("fold-separated-laps", shape=(4, 17), nodes=(4, 17))
    result[-1].update(
        x=[[bits(float(500000+40*min(i % 4, 4-i % 4))) for i in range(17)] for _ in range(4)],
        analytic=False, ground_expected=None)
    for label, epsilon in (("11", 1e-11), ("12", 1e-12), ("50", 1e-50),
                           ("100", 1e-100), ("300", 1e-300), ("subnormal", 5e-324),
                           ("control-13", 1e-13), ("control-20", 1e-20), ("control-30", 1e-30)):
        signs = ((1, 1),) if label.startswith("control") else ((1, 1), (-1, 1), (1, -1), (-1, -1))
        for sx, sy in signs:
            for degrees, shape in ((False, (4, 6)), (True, (5, 5))):
                prefix = "degree-tiepoints" if degrees else "near-origin"
                endpoint_case(f"{prefix}-translation-{label}-{sx}-{sy}", shape,
                              degrees=degrees, target=3857 if degrees else None,
                              translation=(sx*epsilon, sy*epsilon))
    for case in result:
        case["source_query_bits"] = [[bits(v) for v in point] for point in case["source_queries"]]
        case["ground_expected_bits"] = ([[bits(v) for v in point] for point in case["ground_expected"]]
                                        if case["ground_expected"] is not None else None)
    return result


def suggested_output(gdal, source, options):
    library = ct.CDLL(gdal._gdal.__file__)
    library.GDALCreateGenImgProjTransformer2.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_char_p)]
    library.GDALCreateGenImgProjTransformer2.restype = ct.c_void_p
    library.GDALSuggestedWarpOutput2.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_double),
        ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.POINTER(ct.c_double), ct.c_int]
    library.GDALSuggestedWarpOutput2.restype = ct.c_int
    library.GDALDestroyGenImgProjTransformer.argtypes = [ct.c_void_p]
    request = (ct.c_char_p * (len(options)+1))(
        *(v.encode() for v in options), None)
    handle = library.GDALCreateGenImgProjTransformer2(int(source.this), None, request)
    if not handle:
        return None
    try:
        transform, extent = (ct.c_double*6)(), (ct.c_double*4)()
        width, height = ct.c_int(), ct.c_int()
        code = library.GDALSuggestedWarpOutput2(
            int(source.this), ct.cast(library.GDALGenImgProjTransform, ct.c_void_p),
            handle, transform, ct.byref(width), ct.byref(height), extent, 0)
        if code:
            return None
        return dict(width=width.value, height=height.value,
                    transform=[bits(v) for v in transform],
                    usable=(width.value > 0 and height.value > 0
                            and all(math.isfinite(v) for v in transform)))
    finally:
        library.GDALDestroyGenImgProjTransformer(handle)


def observe(case):
    import numpy as np
    from osgeo import gdal, osr

    paths = []
    source = transformer = None
    errors = []
    gdal.PushErrorHandler(lambda level, number, text: errors.append([level, number, text]))
    try:
        h, w = case["source_shape"]
        crs = osr.SpatialReference()
        crs.ImportFromEPSG(case["crs"])
        source = gdal.GetDriverByName("MEM").Create("", w, h, len(case.get("image", [None])), gdal.GDT_Float32)
        if "image" in case:
            source.WriteArray(np.array(case["image"], dtype=np.float32))
        else:
            source.GetRasterBand(1).Fill(1)
        for axis, dtype in zip(("x", "y"), case["coordinate_types"]):
            a = np.array([[value(v) for v in row] for row in case[axis]], dtype=dtype)
            if case["strided"]:
                backing = np.empty((2*a.shape[0], 3*a.shape[1]), dtype=dtype)
                view = backing[::2, ::3]
                view[:] = a
                a = view
            path = f"/vsimem/cugeo-geolocation-planning-{uuid.uuid4()}.tif"
            paths.append(path)
            ds = gdal.GetDriverByName("GTiff").Create(
                path, a.shape[1], a.shape[0], 1,
                gdal.GDT_Float32 if dtype == "float32" else gdal.GDT_Float64)
            ds.GetRasterBand(1).WriteArray(a)
            if axis == "x" and case["x_nodata"] is not None:
                ds.GetRasterBand(1).SetNoDataValue(value(case["x_nodata"]))
            ds = None
        source.SetMetadata(dict(X_DATASET=paths[0], Y_DATASET=paths[1],
                                X_BAND="1", Y_BAND="1", SRS=crs.ExportToWkt(),
                                PIXEL_OFFSET=repr(case["offsets"][0]),
                                LINE_OFFSET=repr(case["offsets"][1]),
                                PIXEL_STEP=repr(case["steps"][0]),
                                LINE_STEP=repr(case["steps"][1]),
                                GEOREFERENCING_CONVENTION=("PIXEL_CENTER" if case["center"]
                                                          else "TOP_LEFT_CORNER")), "GEOLOCATION")
        opts = ["SRC_METHOD=GEOLOC_ARRAY", f"DST_SRS=EPSG:{case['crs']}",
                "GEOLOC_BACKMAP_OVERSAMPLE_FACTOR=1.3", "GEOLOC_USE_TEMP_DATASETS=NO"]
        transformer = gdal.Transformer(source, None, opts)
        if transformer is None:
            return dict(created=False, forward=[], inverse=[], fixed_inverse=[], suggestion=None,
                        failure_codes=sorted(set(e[1] for e in errors)))
        mapped, ok = transformer.TransformPoints(False, case["source_queries"])
        forward = [dict(ok=bool(flag), xy=[bits(p[0]), bits(p[1])]) for p, flag in zip(mapped, ok)]
        if case["analytic"]:
            for observed, expected in zip(forward, case["ground_expected"]):
                if not observed["ok"] or any(abs(value(a)-b) > 1e-9 for a, b in zip(observed["xy"], expected)):
                    raise AssertionError((case["name"], observed, expected))
        inverse, inverse_ok = transformer.TransformPoints(True, [p[:2] for p in mapped])
        inverse = [dict(ok=bool(flag), xy=[bits(p[0]), bits(p[1])])
                   for p, flag in zip(inverse, inverse_ok)]
        fixed_inverse = []
        if case["analytic"]:
            fixed, fixed_ok = transformer.TransformPoints(True, case["ground_expected"])
            fixed_inverse = [dict(ok=bool(flag), xy=[bits(p[0]), bits(p[1])])
                             for p, flag in zip(fixed, fixed_ok)]
        target_opts = [f"DST_SRS=EPSG:{case.get('target_crs',case['crs'])}" if v.startswith("DST_SRS=") else v for v in opts]
        suggestion = suggested_output(gdal, source, target_opts)
        image = {}
        if "image" in case:
            c, a, _, f, _, e = map(value, suggestion["transform"])
            width, height = suggestion["width"], suggestion["height"]
            warped = gdal.Warp("", source, format="MEM", geoloc=True,
                               dstSRS=f"EPSG:{case.get('target_crs',case['crs'])}",
                               outputBounds=(c, f+e*height, c+a*width, f), width=width, height=height,
                               resampleAlg="near", errorThreshold=0, dstNodata=233, dstAlpha=True)
            if warped is None:
                raise RuntimeError("independent geolocation image warp failed")
            pixels = warped.ReadAsArray()
            image = dict(image_pixels=pixels[:-1].tolist(),
                         image_status=np.where(pixels[-1]>0, 0, 1).tolist())
            warped = None
        return dict(created=True, forward=forward, inverse=inverse,
                    fixed_inverse=fixed_inverse, suggestion=suggestion,
                    failure_codes=sorted(set(e[1] for e in errors)), **image)
    finally:
        transformer = source = None
        gdal.PopErrorHandler()
        for path in paths:
            gdal.Unlink(path)


def scale_observation(height, width):
    import numpy as np
    import rasterio
    from osgeo import gdal
    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4" or rasterio.__version__ != "1.4.4" or rasterio.__gdal_version__ != "3.8.4":
        raise RuntimeError("requires Rasterio1.4.4 linked to GDAL3.8.4")
    j, i = np.indices((height, width), dtype=np.float64)
    x, y = model(i, j, True)
    queries = [[0., 0.], [float(width), 0.], [0., float(height)],
               [float(width), float(height)], [width/2, height/2]]
    case = dict(name="scale", source_shape=[height, width],
                x=[[bits(v) for v in row] for row in x], y=[[bits(v) for v in row] for row in y],
                offsets=[0., 0.], steps=[1., 1.], center=False, separable=False, crs=32631,
                coordinate_types=["float64", "float64"], strided=False, x_nodata=None,
                analytic=True, source_queries=queries, ground_expected=[list(model(*q, True)) for q in queries])
    with gdal.config_options({"GDAL_GEOLOC_INVERSE_METHOD": "BACKMAP", "GDAL_GEOLOC_USE_MAX_ACCURACY": "YES"}):
        expected = observe(case)
    if not expected["created"] or not expected["suggestion"]["usable"]:
        raise ValueError("reference scale grid failed")
    return dict(shape=[height, width], node_sha256=hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest(),
                suggestion=expected["suggestion"], forward=expected["forward"],
                oracle="GDAL3.8.4", rasterio="1.4.4")


def artifacts():
    from osgeo import gdal

    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("requires GDAL 3.8.4")
    with gdal.config_options({"GDAL_GEOLOC_INVERSE_METHOD": "BACKMAP",
                              "GDAL_GEOLOC_USE_MAX_ACCURACY": "YES"}):
        cases = [dict(c, expected=observe(c)) for c in inputs()]
    positive = sum(c["expected"]["suggestion"] is not None
                   and c["expected"]["suggestion"]["usable"] for c in cases)
    if not positive or not any(not c["expected"]["created"] for c in cases):
        raise ValueError("empty positive or failed-domain planning population")
    data = json.dumps(cases, indent=2, allow_nan=False)+"\n"
    populations = validate(cases)
    manifest = dict(generator="scripts/generate_geolocation_planning.py",
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    provenance="Original rational coordinate models; Apache-2.0",
                    oracle="GDAL 3.8.4 GDALGeoLocTransform and GDALSuggestedWarpOutput2 options=0",
                    sources=SOURCES, cases=len(cases), suggestions=positive,
                    populations=populations,
                    queries=sum(len(c["expected"]["forward"]) for c in cases),
                    sha256={"cases.json": hashlib.sha256(data.encode()).hexdigest()})
    return {"cases.json": data, "manifest.json": json.dumps(manifest, indent=2)+"\n"}


def validate(cases):
    originals = inputs()
    if len(cases) != len(originals) or not originals:
        raise ValueError("incomplete planning population")
    coordinate_rows = 0
    suggestions = 0
    failed = 0
    for case, original in zip(cases, originals):
        if {k: v for k, v in case.items() if k != "expected"} != original:
            raise ValueError("planning input identity mismatch")
        expected = case["expected"]
        if not expected["created"]:
            if expected["forward"] or expected["inverse"] or expected["fixed_inverse"] or expected["suggestion"] is not None:
                raise ValueError("failed planning input has successful results")
            failed += 1
            continue
        if any(len(expected[k]) != len(case["source_queries"]) for k in ("forward", "inverse")):
            raise ValueError("missing planning coordinate observations")
        if len(expected["fixed_inverse"]) != (len(case["source_queries"]) if case["analytic"] else 0):
            raise ValueError("missing fixed planning inverse observations")
        if case["analytic"]:
            for row, point in zip(expected["forward"], case["ground_expected"]):
                if not row["ok"] or any(not math.isfinite(value(a)) or abs(value(a)-b) > 1e-9
                                        for a, b in zip(row["xy"], point)):
                    raise ValueError("planning forward coordinate disagrees with input equation")
                coordinate_rows += 1
            for row, point in zip(expected["inverse"], case["source_queries"]):
                if row["ok"] and any(not math.isfinite(value(a)) or abs(value(a)-b) > 1e-8
                                     for a, b in zip(row["xy"], point)):
                    raise ValueError("planning inverse coordinate disagrees with input equation")
        if "image" in case:
            pixels, status = expected["image_pixels"], expected["image_status"]
            grid = expected["suggestion"]
            if not pixels or len(pixels)!=len(case["image"]) or len(status)!=grid["height"] or not any(v==0 for row in status for v in row):
                raise ValueError("empty independent image population")
            if any(len(band)!=grid["height"] or any(len(row)!=grid["width"] or any(not math.isfinite(v) for v in row) for row in band) for band in pixels):
                raise ValueError("incomplete independent image values")
        suggestion = expected["suggestion"]
        if suggestion is not None and suggestion["usable"]:
            if suggestion["width"] <= 0 or suggestion["height"] <= 0 or any(
                    not math.isfinite(value(v)) for v in suggestion["transform"]):
                raise ValueError("invalid usable planning grid")
            suggestions += 1
        else:
            failed += 1
    if not coordinate_rows or not suggestions or not failed:
        raise ValueError("empty positive or failure comparison population")
    fixed_rows = sum(len(c["expected"]["fixed_inverse"]) for c in cases)
    if not fixed_rows:
        raise ValueError("empty fixed-query population")
    return dict(coordinate_rows=coordinate_rows, fixed_inverse_rows=fixed_rows,
                suggestions=suggestions, failures=failed)


def run(check=False, directory=DEFAULT):
    for name, content in artifacts().items():
        path = directory/name
        if check:
            if path.read_text() != content:
                raise ValueError(f"stale planning oracle: {path}")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--scale", nargs=2, type=int, metavar=("HEIGHT", "WIDTH"))
    args = parser.parse_args()
    if args.scale:
        if min(args.scale) < 2:
            raise ValueError("scale dimensions must be at least two")
        print(json.dumps(scale_observation(*args.scale), allow_nan=False))
    else:
        run(args.check)
