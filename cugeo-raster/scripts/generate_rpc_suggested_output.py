#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate RPC grids with GDAL 3.8.4 SuggestedWarpOutput2, exact mapping."""

import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

OUTPUT = Path(__file__).resolve().parents[1] / "tests/data/rpc_suggested_output.json"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def reference():
    import numpy as np
    import rasterio
    from rasterio.warp import calculate_default_transform
    from rasterio.rpc import RPC
    from osgeo import gdal, osr

    if (rasterio.__version__, rasterio.__gdal_version__, gdal.VersionInfo("RELEASE_NAME")) != ("1.4.4", "3.8.4", "3.8.4"):
        raise RuntimeError("requires Rasterio 1.4.4 linked to GDAL 3.8.4 and GDAL 3.8.4 bindings")
    gdal.UseExceptions()
    library_path = next(line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libgdal.so" in line)
    lib = ct.CDLL(library_path)
    lib.GDALCreateGenImgProjTransformer2.argtypes = [ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_char_p)]
    lib.GDALCreateGenImgProjTransformer2.restype = ct.c_void_p
    lib.GDALSuggestedWarpOutput2.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(ct.c_double), ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ct.POINTER(ct.c_double), ct.c_int]
    lib.GDALSuggestedWarpOutput2.restype = ct.c_int
    lib.GDALDestroyGenImgProjTransformer.argtypes = [ct.c_void_p]
    lib.GDALDestroyGenImgProjTransformer.restype = None

    def suggestion(domain, target, width, height, options):
        ds = gdal.GetDriverByName("MEM").Create("", width, height, 0)
        ds.SetMetadata(domain, "RPC")
        entries = ["SRC_METHOD=RPC", "DST_SRS="+target] + [k+"="+str(v) for k, v in options.items()]
        encoded = [v.encode() for v in entries]
        args = (ct.c_char_p * (len(encoded)+1))(*encoded, None)
        transformer = lib.GDALCreateGenImgProjTransformer2(int(ds.this), None, args)
        if not transformer:
            raise RuntimeError("reference exact RPC transformer failed")
        try:
            coeff, extent = (ct.c_double*6)(), (ct.c_double*4)()
            w, h = ct.c_int(), ct.c_int()
            code = lib.GDALSuggestedWarpOutput2(int(ds.this), ct.cast(lib.GDALGenImgProjTransform, ct.c_void_p), transformer, coeff, ct.byref(w), ct.byref(h), extent, 0)
            if code or min(w.value, h.value) <= 0 or not all(np.isfinite(coeff)):
                raise RuntimeError("reference produced no finite nonempty grid")
            return list(coeff), w.value, h.value
        finally:
            lib.GDALDestroyGenImgProjTransformer(transformer)

    def poly(**terms):
        return " ".join(str(terms.get(str(i), 0.)) for i in range(20))

    domain = dict(LINE_OFF="31", SAMP_OFF="48", LAT_OFF="20", LONG_OFF="10", HEIGHT_OFF="100",
                  LINE_SCALE="90", SAMP_SCALE="70", LAT_SCALE=".2", LONG_SCALE=".15", HEIGHT_SCALE="500",
                  LINE_NUM_COEFF=poly(**{"2":1, "7":.07, "3":.08, "10":.015}),
                  LINE_DEN_COEFF=poly(**{"0":1, "1":.02}),
                  SAMP_NUM_COEFF=poly(**{"1":1, "8":.05, "3":.13, "11":-.005}),
                  SAMP_DEN_COEFF=poly(**{"0":1, "2":-.015}))
    cases = []
    resources = {}
    with tempfile.TemporaryDirectory() as directory, rasterio.Env(GDAL_RPC_DEM_OPTIM="NO", CHECK_WITH_INVERT_PROJ="YES"):
        dem_path = str(Path(directory)/"dem.tif")
        dem = gdal.GetDriverByName("GTiff").Create(dem_path, 32, 32, 1, gdal.GDT_Float64)
        dem.SetGeoTransform((9.2,.05,0,20.8,0,-.05)); dem.SetProjection("EPSG:4326")
        nodes = np.fromfunction(lambda y,x: 100+2*x-3*y+.2*x*y, (32,32))
        dem.GetRasterBand(1).WriteArray(nodes); dem = None
        resources["DEM"] = Path(dem_path).read_bytes().hex()
        for name, metadata in [("nonlinear", domain), ("signed", dict(domain, LINE_SCALE="-90", LONG_SCALE="-.15")),
                               ("bounds", dict(domain, MIN_LONG="10.01", MAX_LONG="10.03", MIN_LAT="19.99", MAX_LAT="20.03"))]:
            for target in ("EPSG:4326", "EPSG:32632", "EPSG:3857"):
                for options in ({}, {"RPC_HEIGHT":"350"}, {"RPC_DEM":"$DEM", "RPC_HEIGHT":"17", "RPC_HEIGHT_SCALE":"1.8"},
                                {"RPC_DEM":"$DEM", "RPC_HEIGHT":"-3", "RPC_HEIGHT_SCALE":"-.5", "RPC_DEMINTERPOLATION":"cubic"}):
                    active = {k:dem_path if v == "$DEM" else v for k,v in options.items()}
                    expected, w, h = suggestion(metadata, target, 97, 63, active)
                    case = dict(name=f"{name}-{target}-{len(cases)}", metadata=metadata, target=target, width=97, height=63,
                                options=options, expected=expected, expected_width=w, expected_height=h,
                                atol=1e-10 if target == "EPSG:4326" else 1e-6)
                    if name == "signed":
                        case["native_error"] = 2
                        case["admission"] = "Reference-valid signed polynomial normalization scales exceed the positive executable tag-model domain."
                    cases.append(case)
        # The wrapper cannot consume direct mappings; independent GDAL transport
        # preserves executable scalar defaults and initialization bounds.
        defaults = {k:poly(**{"1" if k.startswith("SAMP_NUM") else "2":10000}) if "NUM" in k else poly(**{"0":1})
                    for k in ("LINE_NUM_COEFF", "LINE_DEN_COEFF", "SAMP_NUM_COEFF", "SAMP_DEN_COEFF")}
        expected, w, h = suggestion(defaults, "EPSG:4326", 13, 7, {})
        cases.append(dict(name="direct-scalar-defaults", metadata=defaults, target="EPSG:4326", width=13,height=7,
                          options={},expected=expected,expected_width=w,expected_height=h,atol=1e-10))
        for resolution, dimensions in [(0.004, None), ([.004,.007], None), (None,[19,11])]:
            active = {"RPC_HEIGHT":"350"}
            transform,w,h = calculate_default_transform(None,"EPSG:4326",97,63,rpcs=RPC.from_gdal(domain),
                resolution=resolution, dst_width=None if dimensions is None else dimensions[0],
                dst_height=None if dimensions is None else dimensions[1], **active)
            cases.append(dict(name=f"override-{len(cases)}",metadata=domain,target="EPSG:4326",width=97,height=63,
                options=active,resolution=resolution,dimensions=dimensions,expected=list(transform.to_gdal()),
                expected_width=w,expected_height=h,atol=1e-10))
        for sign in (-1,1):
            linear = dict(domain, LINE_NUM_COEFF=poly(**{"2":sign}), LINE_DEN_COEFF=poly(**{"0":1}),
                          SAMP_NUM_COEFF=poly(**{"1":1,"3":.1}), SAMP_DEN_COEFF=poly(**{"0":1}))
            for height in (0,350):
                expected,w,h = suggestion(linear,"EPSG:4326",13,7,{"RPC_HEIGHT":str(height)})
                x0 = 10 + .15*((0-48-.5)/70 - .1*(height-100)/500)
                y0 = 20 + .2*(0-31-.5)/(90*sign)
                x1 = x0 + .15*13/70
                y1 = y0 + .2*7/(90*sign)
                scale = math.sqrt((x1-x0)**2+(y1-y0)**2)/math.sqrt(13**2+7**2)
                analytic = [x0,scale,0,max(y0,y1),0,-scale]
                dimensions = [math.floor((x1-x0)/scale+.5),math.floor(abs(y1-y0)/scale+.5)]
                if [w,h] != dimensions or any(abs(a-b) > 1e-10 for a,b in zip(expected,analytic)):
                    raise RuntimeError("GDAL grid disagrees with independent linear sensor/height equations")
                cases.append(dict(name=f"analytic-{sign}-{height}",metadata=linear,target="EPSG:4326",width=13,height=7,
                    options={"RPC_HEIGHT":str(height)},expected=expected,expected_width=w,expected_height=h,atol=1e-10,
                    analytic_expected=analytic,analytic_dimensions=dimensions))
    if not cases:
        raise RuntimeError("zero independent comparisons")
    return dict(reference=dict(gdal="3.8.4",rasterio="1.4.4",rasterio_gdal="3.8.4",gdal_sha256=hashlib.sha256(Path(library_path).read_bytes()).hexdigest(),
                mapping="GDALGenImgProjTransform with SRC_METHOD=RPC; GDALSuggestedWarpOutput2 options=0; GDAL_RPC_DEM_OPTIM=NO"),
                resources=resources,cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.reference:
        print(json.dumps(reference(), allow_nan=False))
        return
    if args.check:
        value = json.loads(args.output.read_text())
        if not value["payload"]["cases"] or value["sha256"] != digest(value["payload"]):
            raise RuntimeError("RPC grid corpus is empty or changed")
        print("RPC suggested-output fixture integrity passed")
        return
    python = os.environ["CUGEO_RASTER_RPC_GDAL_PYTHON"]
    env = dict(os.environ, PYTHONPATH="", PYTHONDONTWRITEBYTECODE="1", PROJ_NETWORK="OFF")
    result = subprocess.run([python, str(Path(__file__).resolve()), "--reference"], env=env, check=True, text=True, capture_output=True)
    payload = json.loads(result.stdout)
    args.output.write_text(json.dumps(dict(payload=payload, sha256=digest(payload)), indent=2)+"\n")


if __name__ == "__main__":
    main()
