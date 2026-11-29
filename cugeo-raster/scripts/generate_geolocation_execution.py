# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent GDAL grids/nearest pixels and Decimal bilinear image models."""

import argparse
from decimal import Decimal as D, localcontext
import hashlib
import json
import math
from fractions import Fraction as F
from pathlib import Path

from scripts.generate_geolocation_planning import SOURCES, bits, observe, value

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "tests/data/geolocation_execution"


def inputs():
    for degrees in (False, True):
        h, w = (5, 5) if degrees else (4, 6)
        for epsilon in (0., 1e-100, 1e-300, -1e-300, 5e-324, -5e-324, .125):
            nodes = []
            for j in range(h):
                row = []
                for i in range(w):
                    if degrees:
                        x = -.75*(w//2)+.75*i+.02*j*j+epsilon
                        y = .6*(h//2)-.6*j+.015*i*i-epsilon
                    else:
                        x = 15.*i+.6*j+.003*i*j+.0005*j*j-epsilon
                        y = -15.*j+.4*i-.002*i*i+.0015*i*j+epsilon
                    row.append((x, y))
                nodes.append(row)
            yield dict(name=f"{'degrees' if degrees else 'projected'}-{epsilon.hex()}",
                       source_shape=[h, w], x=[[bits(p[0]) for p in row] for row in nodes],
                       y=[[bits(p[1]) for p in row] for row in nodes],
                       offsets=[0., 0.], steps=[1., 1.], center=False, separable=False,
                       crs=4326 if degrees else 32631, target_crs=3857 if degrees else 32631,
                       coordinate_types=["float64", "float64"], strided=False,
                       analytic=False, source_queries=[[.25, .75]], ground_expected=None,
                       x_nodata=None, image=[[[1+3*i+7*j for i in range(w)] for j in range(h)],
                                             [[11+i*i+5*j for i in range(w)] for j in range(h)]])


def roots(case, query):
    h, w = case["source_shape"]
    nodes = [case[a] for a in ("x", "y")]
    result = []
    for j in range(h-1):
        for i in range(w-1):
            rows = []
            for k in range(2):
                p00, p10, p01, p11 = [D(value(nodes[k][j+dy][i+dx]))
                                       for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
                rows.append((p00-D(query[k]), p10-p00, p01-p00, p11-p10-p01+p00))
            (ex, bx, cx, dx), (ey, by, cy, dy) = rows
            a, b, c = bx*dy-by*dx, ex*dy-ey*dx+bx*cy-by*cx, ex*cy-ey*cx
            if a:
                disc = b*b-4*a*c
                if disc <= 0:
                    if disc == 0:
                        raise ValueError("model requires isolated simple roots")
                    continue
                s = disc.sqrt()
                candidates = ((-b-s)/(2*a), (-b+s)/(2*a))
            elif b:
                candidates = (-c/b,)
            else:
                if not c:
                    raise ValueError("model requires isolated roots")
                continue
            for u in candidates:
                if not (0 <= u <= (2 if i == w-2 else 1)):
                    continue
                pivot = next(((e, bb, cc, dd) for e, bb, cc, dd in rows if cc+dd*u), None)
                if pivot is None:
                    raise ValueError("model has a zero recovery vector")
                e, bb, cc, dd = pivot
                v = -(e+bb*u)/(cc+dd*u)
                if not (0 <= v <= (2 if j == h-2 else 1)):
                    continue
                x, y = D(i)+u, D(j)+v
                if 0 <= x < w and 0 <= y < h:
                    result.append((x, y))
    if len(result) > 1:
        raise ValueError("independent image model needs a unique interior root")
    return result


def monotone(case):
    h, w = case["source_shape"]
    for j in range(h-1):
        for i in range(w-1):
            for axis in ('x', 'y'):
                p, q, r, s = [F(value(case[axis][j+dy][i+dx]))
                               for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1))]
                b, c, d = q-p, r-p, s-q-r+p
                du = [b+d*v for v in (0, 2 if j == h-2 else 1)]
                dv = [c+d*u for u in (0, 2 if i == w-2 else 1)]
                # X increases in both parameters; Y increases in u and decreases
                # in v. On a fixed X level, Y therefore increases strictly in u.
                valid = (all(v > 0 for v in du) and all(v >= 0 for v in dv)) if axis == 'x' else (all(v >= 0 for v in du) and all(v < 0 for v in dv))
                if not valid:
                    raise ValueError('independent field injectivity proof failed')


def model(case, query, bilinear):
    matches = roots(case, query)
    if not matches:
        return 1, [233.]*len(case["image"])
    x, y = matches[0]
    if not bilinear:
        return 0, [band[int(y)][int(x)] for band in case["image"]]
    x, y = x-D('.5'), y-D('.5')
    ix, iy = math.floor(x), math.floor(y)
    dx, dy = x-ix, y-iy
    h, w = case["source_shape"]
    terms = [(i, j, wx*wy) for i, wx in ((ix, 1-dx), (ix+1, dx))
             for j, wy in ((iy, 1-dy), (iy+1, dy))
             if wx*wy and 0 <= i < w and 0 <= j < h]
    total = sum(weight for _, _, weight in terms)
    return 0, [float(sum(D(band[j][i])*weight for i, j, weight in terms)/total)
               for band in case["image"]]


def artifacts():
    from osgeo import gdal, osr
    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("requires GDAL3.8.4")
    cases = []
    with gdal.config_options({"GDAL_GEOLOC_INVERSE_METHOD": "BACKMAP",
                              "GDAL_GEOLOC_USE_MAX_ACCURACY": "YES"}):
        for case in inputs():
            monotone(case)
            probes = []
            h, w = case["source_shape"]
            for i, j in ((0, 0), (w-2, h-2), (w//2, h//2)):
                u, v = F(1, 4), F(3, 4)
                query = [float(sum(F(value(case[axis][j+dy][i+dx]))*wx*wy
                                   for dx, wx in ((0, 1-u), (1, u))
                                   for dy, wy in ((0, 1-v), (1, v)))) for axis in ("x", "y")]
                probes.append(dict(query=query, source=[i+float(u), j+float(v)]))
            case["probes"] = probes
            expected = observe(case)
            suggestion = expected["suggestion"]
            if not suggestion or not suggestion["usable"]:
                raise ValueError("missing independent grid")
            c, a, b, f, d, e = map(value, suggestion["transform"])
            src, dst = osr.SpatialReference(), osr.SpatialReference()
            src.ImportFromEPSG(case["target_crs"])
            dst.ImportFromEPSG(case["crs"])
            for crs in (src, dst):
                crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            operation = osr.CoordinateTransformation(src, dst)
            queries = [operation.TransformPoint(c+a*(i+.5)+b*(j+.5), f+d*(i+.5)+e*(j+.5))[:2]
                       for j in range(suggestion["height"]) for i in range(suggestion["width"])]
            models = []
            for precision in (1600, 2000):
                with localcontext() as context:
                    context.prec = precision
                    models.append([[model(case, q, mode) for q in queries] for mode in (False, True)])
                    for probe in probes:
                        found = roots(case, probe["query"])
                        if len(found) != 1 or any(abs(a-D(b)) > D('2e-10') for a, b in zip(found[0], probe["source"])):
                            raise ValueError("independent source-coordinate witness failed")
            if models[0] != models[1]:
                raise ValueError("independent decimal model is not stable")
            width, height = suggestion["width"], suggestion["height"]
            status = [models[0][0][j*width:(j+1)*width] for j in range(height)]
            if [[v[0] for v in row] for row in status] != expected["image_status"]:
                raise ValueError("GDAL and independent coverage disagree")
            nearest = [[[models[0][0][j*width+i][1][band] for i in range(width)] for j in range(height)]
                       for band in range(len(case["image"]))]
            if nearest != expected["image_pixels"]:
                raise ValueError("GDAL and independent nearest pixels disagree")
            expected["bilinear_pixels"] = [
                [[models[0][1][j*width+i][1][band] for i in range(width)] for j in range(height)]
                for band in range(len(case["image"]))]
            cases.append(dict(case, expected=expected))
    if not cases or not sum(c["expected"]["suggestion"]["width"]*c["expected"]["suggestion"]["height"] for c in cases):
        raise ValueError("empty execution comparison population")
    data = json.dumps(cases, indent=2, allow_nan=False)+'\n'
    manifest = dict(generator="scripts/generate_geolocation_execution.py",
                    generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    oracle="GDAL3.8.4 nearest warp; input-derived Decimal isolated roots and bilinear footprints",
                    provenance="Original encoded coordinate models; Apache-2.0",
                    sources=SOURCES,
                    coordinate_tolerance_pixels=2e-10, bilinear_tolerance=2e-5, cases=len(cases),
                    sha256={"cases.json": hashlib.sha256(data.encode()).hexdigest()})
    return {"cases.json": data, "manifest.json": json.dumps(manifest, indent=2)+'\n'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for name, content in artifacts().items():
        path = DIRECTORY/name
        if args.check:
            if path.read_text() != content:
                raise ValueError(f"stale execution oracle: {path}")
        else:
            DIRECTORY.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
