# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier GDAL 3.8.4 and exact-rational sampling oracles over fp64 maps."""

import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "tests/data/source_pixel_map"
RUST_HEADER = (
    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
    "// SPDX-License-Identifier: Apache-2.0\n\n"
)


def encode(value, fmt):
    return struct.pack("<" + fmt, value).hex()


def decode(value, fmt):
    return struct.unpack("<" + fmt, bytes.fromhex(value))[0]


def inputs():
    cases = []
    for dtype, fmt in enumerate(("B", "H", "f"), 1):
        for bilinear in (False, True):
            for nodata in (False, True):
                values = [encode((i * 17 + 3) % 197 + (0.1 if fmt == "f" else 0), fmt)
                          for i in range(36)]
                if nodata:
                    values[16] = encode(math.nan if fmt == "f" else 199, fmt)
                cases.append(dict(name=f"{fmt}/{bilinear}/{nodata}", dtype=dtype,
                                  fmt=fmt, shape=[4, 3], origin=[2, 3] if nodata else [0, 0], bands=3,
                                  bilinear=bilinear, nodata=nodata, empty=False, source=values))
    for shape in ([1, 4], [4, 1]):
        cases.append(dict(name=f"axis/{shape}", dtype=3, fmt="f", shape=shape,
                          origin=[0, 0], bands=1, bilinear=True, nodata=False,
                          empty=False, source=[encode(i + 0.1, "f") for i in range(4)]))
    for dtype, fmt in enumerate(("B", "H", "f"), 1):
        for bands in (1, 3):
            for kind in ("zero", "mask", "finite", "nan"):
                if kind == "nan" and fmt != "f":
                    continue
                w, h = 13, 9
                values = [encode((i * 13 + 7) % 191, fmt) for i in range(w*h*bands)]
                hole = 4*w+6
                values[hole*bands+bands-1] = encode(math.nan if kind == "nan" else 0, fmt)
                cases.append(dict(name=f"hole/{fmt}/{bands}/{kind}", dtype=dtype,
                                  fmt=fmt, shape=[w, h], origin=[0, 0], bands=bands,
                                  bilinear=True, nodata=kind in ("finite", "nan"),
                                  nodata_value=encode(math.nan if kind == "nan" else 0, "d"),
                                  empty=False, source=values, hole_kind=kind))
    for shape in ([1, 4], [4, 1]):
        cases.append(dict(name=f"axis/holes/{shape}", dtype=3, fmt="f", shape=shape,
                          origin=[0, 0], bands=1, bilinear=True, nodata=True,
                          empty=False, source=[encode(v, "f") for v in (10, math.nan, 30, 40)]))
    cases.append(dict(cases[0], name="empty", empty=True))
    for c in cases:
        w, h = c["shape"]
        ox, oy = c["origin"]
        points = [(F(1, 2), F(1, 2)), (F(3, 4), F(5, 4)), (F(3, 2), F(1, 2)),
                  (F(3, 2), F(3, 2)), (F(5, 2), F(3, 2)), (F(1, 4), F(1, 4)),
                  (w-F(1, 4), h-F(1, 4)), (-F(1, 4), F(1, 2)), (w, F(1, 2)),
                  (F(7, 4), F(3, 2)), (F(9, 4), F(7, 4))]
        if ox or oy:
            points[5] = (F(1, 2), F(1, 2))
        points[7] = (-ox-F(1, 4), F(1, 2))
        statuses = [0] * len(points) + [1, 3, 4, 5]
        if c["empty"]:
            statuses = [1, 3, 4, 5, 1] * 3
        c["map_status"] = statuses
        c["x"] = [encode(float(x+ox), "d") for x, _ in points] + [encode(math.nan, "d")] * 4
        c["y"] = [encode(float(y+oy), "d") for _, y in points] + [encode(math.inf, "d")] * 4
        c["nodata_value"] = c.get("nodata_value", encode(math.nan if c["dtype"] == 3 else 199, "d"))
        c["mask"] = [int(not c["nodata"] or i != 6) for i in range(w*h)]
        if min(w, h) == 1:
            positions = [0, 0.25, 0.75, 1, 1.25, 1.75, 2, 2.25, 3.75, 4, -0.25]
            points = [(0.25, t) if w == 1 else (t, 0.25) for t in positions]
            c["x"] = [encode(x, "d") for x, _ in points] + [encode(math.nan, "d")]*4
            c["y"] = [encode(y, "d") for _, y in points] + [encode(math.inf, "d")]*4
        if c["name"].startswith("axis/holes"):
            c["mask"][2] = 0
        if "hole_kind" in c:
            c["mask"] = [int(c["hole_kind"] != "mask" or i != 4*w+6) for i in range(w*h)]
            points = [(6.25, 4.25), (5.75, 4.25), (6.25, 3.75), (5.75, 3.75),
                      (6.0, 4.0), (6.5, 4.5), (5.5, 4.5), (6.5, 3.5),
                      (0.0, 0.0), (12.75, 8.75), (-0.25, 4.5)]
            c["x"] = [encode(x, "d") for x, _ in points] + [encode(math.nan, "d")]*4
            c["y"] = [encode(y, "d") for _, y in points] + [encode(math.inf, "d")]*4
    return cases


def expected(c):
    w, h = c["shape"]
    bands = c["bands"]
    source = [decode(v, c["fmt"]) for v in c["source"]]
    fill = -999 if c["dtype"] == 3 else 251
    pixels, statuses, bounds = [], [], []
    for xb, yb, status in zip(c["x"], c["y"], c["map_status"], strict=True):
        values, bound = [fill] * bands, 0
        if status == 0:
            x = F(decode(xb, "d")) - c["origin"][0]
            y = F(decode(yb, "d")) - c["origin"][1]
            if not (0 <= x < w and 0 <= y < h):
                status = 1
            else:
                mapped = int(y)*w+int(x)
                nodata = decode(c["nodata_value"], "d")
                def valid(i):
                    return c["mask"][i] and not (c["nodata"] and any(
                        math.isnan(v) if math.isnan(nodata) else v == nodata
                        for v in source[i*bands:(i+1)*bands]))
                weights = {}
                if c["bilinear"] and min(w, h) > 1:
                    # Tensor-product hat basis over the clipped center domain.
                    x, y = min(max(x-F(1, 2), 0), w-1), min(max(y-F(1, 2), 0), h-1)
                    weights = {j*w+i: max(0, 1-abs(x-i))*max(0, 1-abs(y-j))
                               for j in range(h) for i in range(w)}
                else:
                    weights = {int(y)*w+int(x): F(1)}
                weights = {i: weight for i, weight in weights.items() if weight}
                weights = {i: weight for i, weight in weights.items() if valid(i)}
                if not valid(mapped) or not weights:
                    status = 2
                else:
                    total = sum(weights.values())
                    exact = [sum(F(source[i*bands+b])*weight for i, weight in weights.items()) / total
                             for b in range(bands)]
                    values = [float(v) if c["dtype"] == 3 else round(v) for v in exact]
                    if c["dtype"] == 3:
                        # Binary32 conversion dominates binary64 weighted sums
                        # and normalization over these bounded convex fixtures.
                        magnitude = max(abs(v) for v in source if math.isfinite(v))
                        bound = magnitude * (16 * 2**-53 / (1-16*2**-53) + 2**-24)
        pixels.extend(values)
        statuses.append(status)
        bounds.append(bound)
    return dict(pixels=pixels, status=statuses, bounds=bounds)


def gdal_samples(cases):
    import numpy as np
    from osgeo import gdal
    gdal.UseExceptions()
    if gdal.VersionInfo() != "3080400":
        raise ValueError("GDAL 3.8.4 required")
    records = []
    for c in cases:
        w, h = c["shape"]
        bands = c["bands"]
        data = np.array([decode(v, c["fmt"]) for v in c["source"]]).reshape(h, w, bands)
        valid = np.array(c["mask"], dtype=bool).reshape(h, w)
        nodata = decode(c["nodata_value"], "d")
        if c["nodata"]:
            valid &= ~np.any(np.isnan(data) if math.isnan(nodata) else data == nodata, axis=2)
        src = gdal.GetDriverByName("MEM").Create("", w, h, bands+1, gdal.GDT_Float32)
        src.SetGeoTransform([0, 1, 0, 0, 0, 1])
        for b in range(bands):
            band = src.GetRasterBand(b+1)
            band.WriteArray(data[:, :, b])
            if c["nodata"]:
                band.SetNoDataValue(nodata)
        # GDAL's alpha encodes the public any-band nodata plus bitmap union.
        src.GetRasterBand(bands+1).WriteArray(valid.astype(np.float32)*255)
        src.GetRasterBand(bands+1).SetColorInterpretation(gdal.GCI_AlphaBand)
        for i, status in enumerate(c["expected"]["status"]):
            if c["map_status"][i]:
                continue
            x = decode(c["x"][i], "d") - c["origin"][0]
            y = decode(c["y"][i], "d") - c["origin"][1]
            dst = gdal.GetDriverByName("MEM").Create("", 1, 1, bands+1, gdal.GDT_Float64)
            dst.SetGeoTransform([x-0.5, 1, 0, y-0.5, 0, 1])
            fill = -999 if c["dtype"] == 3 else 251
            for b in range(bands):
                dst.GetRasterBand(b+1).Fill(fill)
            dst.GetRasterBand(bands+1).SetColorInterpretation(gdal.GCI_AlphaBand)
            gdal.Warp(dst, src, resampleAlg="bilinear" if c["bilinear"] else "near",
                      srcAlpha=True, dstAlpha=True, errorThreshold=0,
                      warpOptions=["UNIFIED_SRC_NODATA=YES"])
            got = dst.ReadAsArray().reshape(-1)
            gdal_status = 0 if got[-1] != 0 else (1 if not (0 <= x < w and 0 <= y < h) else 2)
            if status != gdal_status:
                raise ValueError((c["name"], i, "status", gdal_status, status))
            values = got[:-1].tolist()
            if c["dtype"] != 3:
                values = [round(v) for v in values]
            want = c["expected"]["pixels"][i*bands:(i+1)*bands]
            if not np.allclose(values, want, rtol=0, atol=max(c["expected"]["bounds"][i], 1e-12)):
                raise ValueError((c["name"], i, values, want))
            c["expected"]["pixels"][i*bands:(i+1)*bands] = values
            records.append(dict(case=c["name"], pixel=i, values=values, status=gdal_status))
    if not records:
        raise ValueError("empty GDAL sampling population")
    return dict(version="3.8.4", integer_conversion="Float64 GDAL result rounded ties to even", validity="alpha union of source bitmap and any-band nodata",
                compared=len(records), records=records)


def artifacts():
    cases = [dict(c, expected=expected(c)) for c in inputs()]
    if not cases or not all(c["expected"]["status"] for c in cases):
        raise ValueError("empty sampling population")
    gdal = gdal_samples(cases)
    rows = []
    for c in cases:
        fields = dict(name=json.dumps(c["name"]), dtype=str(c["dtype"]),
                      width=str(c["shape"][0]), height=str(c["shape"][1]), bands=str(c["bands"]),
                      origin=str(tuple(c["origin"])), bilinear=str(c["bilinear"]).lower(),
                      nodata=("Some(f64::from_bits(" + str(int.from_bytes(bytes.fromhex(c["nodata_value"]), "little")) + "))"
                              if c["nodata"] else "None"), empty=str(c["empty"]).lower(),
                      mask="&" + repr([sum(c["mask"][i+j] << j for j in range(min(8, len(c["mask"])-i)))
                                       for i in range(0, len(c["mask"]), 8)]))
        for key in ("source", "x", "y"):
            values = list(bytes.fromhex("".join(c[key]))) if key == "source" else [
                int.from_bytes(bytes.fromhex(v), "little") for v in c[key]]
            fields[key] = "&" + str(values)
        for key, values in (("map_status", c["map_status"]), *c["expected"].items()):
            if key in ("pixels", "bounds"):
                values = [int.from_bytes(struct.pack("<d", float(v)), "little") for v in values]
            fields[key] = "&" + repr(values)
        rows.append("Case { " + ", ".join(k+": "+v for k, v in fields.items()) + " },")
    result = {"cases.json": json.dumps(cases, indent=2, allow_nan=False)+"\n",
            "cases.rs": RUST_HEADER + "// Generated by scripts/generate_source_pixel_map_oracle.py.\n&[\n"+"\n".join(rows)+"\n]\n",
            "gdal.json": json.dumps(gdal, indent=2)+"\n"}
    result["manifest.json"] = json.dumps(dict(
        generator="scripts/generate_source_pixel_map_oracle.py",
        generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        provenance="Original analytic encoded imagery and arbitrary source-pixel maps; Apache-2.0",
        cases=len(cases), pixels=sum(len(c["map_status"]) for c in cases),
        sha256={name: hashlib.sha256(content.encode()).hexdigest() for name, content in result.items()}
    ), indent=2)+"\n"
    return result


def run(check=False, directory=DEFAULT):
    generated = artifacts()
    for name, content in generated.items():
        path = directory / name
        if check:
            if path.read_text() != content:
                raise ValueError(f"stale or malformed oracle: {path}")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    return len(inputs())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    print(f"source-pixel-map oracle: {run(args.check)} cases")
