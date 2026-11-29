#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate merge-tier grids with public GDAL 3.8.4 and Rasterio 1.4.3 calls."""

import argparse
import ctypes as ct
import ctypes.util
import json
import math
from pathlib import Path
import struct
from fractions import Fraction

from affine import Affine
from osgeo import gdal, osr
import rasterio
from rasterio.transform import array_bounds, from_bounds
from rasterio.warp import calculate_default_transform, aligned_target


def bits(value):
    return struct.unpack("=Q", struct.pack("=d", value))[0]


class GdalSuggestion:
    def __init__(self):
        self.lib = ct.CDLL(ctypes.util.find_library("gdal"))
        for name, args, result in [
            ("GDALGetDriverByName", [ct.c_char_p], ct.c_void_p),
            ("GDALCreate", [ct.c_void_p, ct.c_char_p, ct.c_int, ct.c_int, ct.c_int,
                            ct.c_int, ct.POINTER(ct.c_char_p)], ct.c_void_p),
            ("GDALSetProjection", [ct.c_void_p, ct.c_char_p], ct.c_int),
            ("GDALSetGeoTransform", [ct.c_void_p, ct.POINTER(ct.c_double)], ct.c_int),
            ("GDALCreateGenImgProjTransformer2", [ct.c_void_p, ct.c_void_p,
                                                  ct.POINTER(ct.c_char_p)], ct.c_void_p),
            ("GDALSuggestedWarpOutput2", [ct.c_void_p, ct.c_void_p, ct.c_void_p,
                                          ct.POINTER(ct.c_double), ct.POINTER(ct.c_int),
                                          ct.POINTER(ct.c_int), ct.POINTER(ct.c_double), ct.c_int], ct.c_int),
            ("GDALDestroyGenImgProjTransformer", [ct.c_void_p], None),
            ("GDALClose", [ct.c_void_p], None),
        ]:
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, result

    def __call__(self, source, target, width, height, transform, operation=None):
        source_ds = self.lib.GDALCreate(self.lib.GDALGetDriverByName(b"MEM"), b"", width, height, 0, 1, None)
        if not source_ds:
            raise RuntimeError("GDAL metadata dataset creation failed")
        transformer = None
        try:
            if self.lib.GDALSetProjection(source_ds, source.encode()) != 0:
                raise RuntimeError("GDAL source CRS failed")
            if self.lib.GDALSetGeoTransform(source_ds, (ct.c_double * 6)(*transform.to_gdal())) != 0:
                raise RuntimeError("GDAL source affine failed")
            entries = [("DST_SRS="+target).encode()]
            if operation is not None:
                entries.append(("COORDINATE_OPERATION="+operation).encode())
            options = (ct.c_char_p * (len(entries)+1))(*entries, None)
            transformer = self.lib.GDALCreateGenImgProjTransformer2(source_ds, None, options)
            if not transformer:
                raise RuntimeError("GDAL exact transformer creation failed")
            coeff, extent = (ct.c_double * 6)(), (ct.c_double * 4)()
            w, h = ct.c_int(), ct.c_int()
            code = self.lib.GDALSuggestedWarpOutput2(source_ds,
                ct.cast(self.lib.GDALGenImgProjTransform, ct.c_void_p), transformer,
                coeff, ct.byref(w), ct.byref(h), extent, 0)
            if code != 0 or min(w.value, h.value) <= 0:
                raise RuntimeError(f"GDAL suggestion failed: {code}, {w.value}x{h.value}")
            return Affine.from_gdal(*coeff), w.value, h.value
        finally:
            if transformer:
                self.lib.GDALDestroyGenImgProjTransformer(transformer)
            self.lib.GDALClose(source_ds)


def generate():
    if (gdal.VersionInfo("RELEASE_NAME"), rasterio.__version__, rasterio.__gdal_version__) != ("3.8.4", "1.4.3", "3.8.4"):
        raise RuntimeError("requires GDAL 3.8.4 and Rasterio 1.4.3 built against GDAL 3.8.4")
    osr.UseExceptions()
    definitions = {}
    tolerances = {}
    units = {}
    for key, definition in [(str(c), f"EPSG:{c}") for c in (4326, 3857, 32631, 32756)]+[
        ("utm-feet", "+proj=utm +zone=31 +datum=WGS84 +units=ft +type=crs"),
        ("utm-survey-feet", "+proj=utm +zone=31 +datum=WGS84 +units=us-ft +type=crs"),
        ("utm-north-east", "+proj=utm +zone=31 +datum=WGS84 +axis=neu +type=crs"),
        ("web-feet", "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=ft +nadgrids=@null +wktext +type=crs"),
        ("web-survey-feet", "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +k=1 +units=us-ft +nadgrids=@null +wktext +type=crs"),
        ("web-north-east", "+proj=webmerc +datum=WGS84 +axis=neu +type=crs"),
        ("crs84", "OGC:CRS84")]:
        crs = osr.SpatialReference()
        crs.SetFromUserInput(definition)
        definitions[key] = crs.ExportToWkt(["FORMAT=WKT2_2019"])
        units[key] = crs.GetLinearUnits()
        tolerances[key] = 1e-10 if crs.IsGeographic() else 1e-6/units[key]
    oracle = GdalSuggestion()
    inputs = []

    def add(name, source, target, w, h, bounds, **options):
        inputs.append(dict(name=name, source=str(source), target=str(target), width=w,
                           height=h, bounds=list(bounds), **options))

    for name, source, target, w, h, bounds in [
        ("unequal",32631,32631,13,7,(500000,0,500260,70)),
        ("square",32631,32631,13,7,(500000,0,500130,70)),
        ("affine-recovery",32631,32631,13,7,(0,0,1.3,.7)),
        ("geographic-identity",4326,4326,13,7,(-2,35,9,65)),
        ("mercator-identity",3857,3857,7,9,(-1000,-1000,2000,3000)),
        ("nonlinear-utm",4326,32631,131,331,(-2,35,9,65)),
        ("inverse-utm",32631,4326,37,41,(200000,3800000,800000,7200000)),
        ("south-utm",4326,32756,13,19,(150,-40,156,-30)),
        ("south-inverse",32756,4326,13,19,(300000,5500000,700000,6500000)),
        ("mercator",4326,3857,27,17,(-10,35,30,70)),
        ("mercator-inverse",3857,4326,17,27,(-1000000,4000000,3000000,7000000)),
        ("full-units",4326,"utm-feet",13,19,(2,45,4,46)),
    ]:
        add(name,source,target,w,h,bounds)
    for key in ("utm-feet", "utm-survey-feet", "utm-north-east",
                "web-feet", "web-survey-feet", "web-north-east"):
        geographic = (2,45,4,46) if key.startswith("utm") else (-10,35,30,70)
        projected = (300000,4900000,700000,5200000) if key.startswith("utm") else (-1000000,4000000,3000000,7000000)
        projected = tuple(v/units[key] for v in projected)
        if key != "utm-feet":
            add(key+"-forward",4326,key,13,19,geographic,
                axis_transport_control=key == "web-north-east")
        add(key+"-inverse",key,4326,13,19,projected)
        add(key+"-identity",key,key,13,19,projected)
    add("crs84-to-4326","crs84",4326,13,7,(-2,35,9,65))
    add("4326-to-crs84",4326,"crs84",13,7,(-2,35,9,65))
    for res in (17,[17],[17,9]):
        add("unequal-res-"+str(res),32631,32631,13,7,(500000,0,500260,70),resolution=res)
    add("unequal-dimensions",32631,32631,13,7,(500000,0,500260,70),dimensions=[9,4])
    add("dimension-order-composition",32631,32631,13,7,(0,0,260,70),dimensions=[5,4])
    for n, res in ((6,60.0),(9,.03)):
        for label,r in (("below",math.nextafter(res,-math.inf)),("at",res),("above",math.nextafter(res,math.inf))):
            add(f"ratio-{n}-{label}",32631,32631,n,n,(0,0,n*10,n*10),resolution=r)
    y = math.sqrt(75)
    for offset in range(-3,4):
        v=y
        for _ in range(abs(offset)):
            v=math.nextafter(v, math.inf if offset>0 else -math.inf)
        add(f"half-{offset}",32631,32631,3,4,(0,0,5,v))
    for name,w,h,bounds in [
        ("right-one",31,63,(500000,499999.99999999814,500000.00000000093,500000)),
        ("right-two",31,63,(500000,499999.99999999726,500000.00000000134,500000)),
        ("bottom-public",63,31,(500000,499999.99999999907,500000.00000000186,500000)),
    ]:
        add(name,32631,32631,w,h,bounds)
        original=calculate_default_transform(definitions["32631"],definitions["32631"],w,h,*bounds)
        add(name+"-override",32631,32631,w,h,bounds,resolution=original[0].a/4)
        for direction in (-math.inf, math.inf):
            neighbor=list(bounds);neighbor[2]=math.nextafter(neighbor[2],direction)
            add(name+"-neighbor-"+str(direction),32631,32631,w,h,neighbor)
    for name,w,h,bounds in [
        ("right-tenth",32,13,(500000,-500000.00000000093,500000.00000000326,-500000)),
        ("right-hundredth",31,64,(-123456.7,123456.69999999813,-123456.69999999943,123456.7)),
    ]:
        add(name,32631,32631,w,h,bounds)
        base=calculate_default_transform(definitions["32631"],definitions["32631"],w,h,*bounds)
        add(name+"-override",32631,32631,w,h,bounds,resolution=base[0].a/4)
    for name,transform in [
        ("rotated",Affine.rotation(15) @ Affine(20,0,500000,0,-10,1000000)),
        ("sheared",Affine(20,3,500000,2,-10,1000000)),
    ]:
        bounds=array_bounds(7,13,transform)
        add(name+"-proxy",32631,32631,13,7,bounds,original_transform=transform.to_gdal())
        add(name+"-native",32631,32631,13,7,bounds,planning_transform=transform.to_gdal())
    cases=[]
    for case in inputs:
        source,target=definitions[case["source"]],definitions[case["target"]]
        transform=Affine.from_gdal(*case["planning_transform"]) if "planning_transform" in case else from_bounds(*case["bounds"],case["width"],case["height"])
        options={}
        operation=None
        defect=None
        if case.get("axis_transport_control"):
            import pyproj
            if pyproj.proj_version_str != rasterio.__proj_version__:
                raise RuntimeError("axis reference requires the same pinned PROJ runtime")
            operation=pyproj.Transformer.from_crs(source,target,always_xy=False).definition
            point=pyproj.Transformer.from_crs(source,target,always_xy=True).transform(3,45)
            analytic=(6378137*math.radians(3),6378137*math.log(math.tan(math.pi/4+math.radians(45)/2)))
            if any(abs(a-b)>1e-6 for a,b in zip(point,analytic)):
                raise RuntimeError("independent Web Mercator X/Y model disagreement")
            options["COORDINATE_OPERATION"]=operation
            defect=dict(reason="GDAL 3.8.4 legacy Web Mercator CRS transport loses projected axes",
                        source="https://github.com/OSGeo/gdal/blob/v3.8.4/ogr/ogrct.cpp#L169-L189",
                        native_operation=operation,independent_xy=point,analytic_xy=analytic,
                        pyproj=pyproj.__version__,proj=pyproj.proj_version_str)
        if "resolution" in case: options["resolution"]=case["resolution"]
        if "dimensions" in case: options.update(zip(("dst_width","dst_height"),case["dimensions"]))
        outputs=[]
        for setting in ("NO","YES"):
            previous=gdal.GetConfigOption("CHECK_WITH_INVERT_PROJ")
            gdal.SetConfigOption("CHECK_WITH_INVERT_PROJ",setting)
            try:
                base=oracle(source,target,case["width"],case["height"],transform,operation)
                if defect is not None:
                    wrong=oracle(source,target,case["width"],case["height"],transform)
                    defect[setting]=dict(default_transform=wrong[0].to_gdal(),
                                         default_width=wrong[1],default_height=wrong[2])
                    if wrong[1:]==base[1:]:
                        raise RuntimeError("axis reference defect control no longer distinguishes grids")
                if "planning_transform" in case:
                    result=base
                else:
                    result=calculate_default_transform(source,target,case["width"],case["height"],*case["bounds"],**options)
                    raw=calculate_default_transform(source,target,case["width"],case["height"],*case["bounds"],
                        **({"COORDINATE_OPERATION":operation} if operation else {}))
                    tolerance=tolerances[case["target"]]
                    if raw[1:] != base[1:] or any(abs(a-b)>tolerance+1e-12*abs(b) for a,b in zip(raw[0].to_gdal(),base[0].to_gdal())):
                        raise RuntimeError((case["name"],setting,"public GDAL/Rasterio base disagreement",raw,base))
                    if not options:
                        result=base
                outputs.append(result)
            finally:
                gdal.SetConfigOption("CHECK_WITH_INVERT_PROJ",previous)
        if outputs[0][1:] != outputs[1][1:] or any(
                abs(a-b)>tolerances[case["target"]]+1e-12*abs(b)
                for a,b in zip(outputs[0][0].to_gdal(),outputs[1][0].to_gdal())):
            raise RuntimeError((case["name"],"invert setting disagreement",outputs))
        result,w,h=outputs[0]
        row={**case,"bounds_bits":[bits(v) for v in case["bounds"]],
             "expected":result.to_gdal(),"expected_width":w,"expected_height":h,
             "base_transform":base[0].to_gdal(),"base_width":base[1],"base_height":base[2],
             "atol":tolerances[case["target"]],
             "settings":["NO","YES"]}
        if defect is not None:
            row["reference_defect"]=defect
        if outputs[0] != outputs[1]:
            row["reference_settings"] = [dict(transform=a.to_gdal(),width=w,height=h)
                                         for a,w,h in outputs]
        if "resolution" in row:
            values=row["resolution"] if isinstance(row["resolution"],list) else [row["resolution"]]
            row["resolution_bits"]=[bits(v) for v in values]
        if "planning_transform" in row: row["planning_transform_bits"]=[bits(v) for v in row["planning_transform"]]
        if case["name"] == "dimension-order-composition":
            res = [result.a, abs(result.e)]
            aligned, aw, ah = aligned_target(result, w, h, res)
            row["aligned"] = dict(resolution=res, expected=aligned.to_gdal(),
                                  expected_width=aw, expected_height=ah)
        cases.append(row)
    domains=[]
    for width,height,transform in [
        *[(c["width"],c["height"], Affine.from_gdal(*c["planning_transform"]) if "planning_transform" in c else from_bounds(*c["bounds"],c["width"],c["height"])) for c in inputs],
        (10,10,Affine(.1,0,179,0,-.1,1)),
        ((1<<53)+1,7,Affine(.1,.03,-15,.02,-.1,25)),
        (31,63,Affine(1e-300,0,0,0,-1e-300,0)),
    ]:
        c,a,b,f,d,e=map(Fraction,transform.to_gdal())
        points=[(c+a*x+b*y,f+d*x+e*y) for x,y in ((0,0),(width,0),(0,height),(width,height))]
        exact=[min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]
        directed=[]
        for i,value in enumerate(exact):
            rounded=float(value)
            if (i<2 and Fraction(rounded)>value) or (i>=2 and Fraction(rounded)<value):
                rounded=math.nextafter(rounded,-math.inf if i<2 else math.inf)
            directed.append(bits(rounded))
        domains.append(dict(width=width,height=height,transform_bits=[bits(v) for v in transform.to_gdal()],
                            exact_enclosure_bits=directed))
    geographic=osr.SpatialReference();geographic.ImportFromEPSG(4326);geographic.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    projected=osr.SpatialReference();projected.ImportFromEPSG(32631);projected.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    pole=osr.CoordinateTransformation(geographic,projected).TransformPoint(3,90)[:2]
    hidden=[400000,9900000,600000,10100000]
    inverse=osr.CoordinateTransformation(projected,geographic)
    perimeter=[]
    for k in range(21):
        t=k/20
        for x,y in ((hidden[0]+t*(hidden[2]-hidden[0]),hidden[1]),(hidden[0]+t*(hidden[2]-hidden[0]),hidden[3]),
                    (hidden[0],hidden[1]+t*(hidden[3]-hidden[1])),(hidden[2],hidden[1]+t*(hidden[3]-hidden[1]))):
            perimeter.append(inverse.TransformPoint(x,y)[:2])
    if not all(math.isfinite(v) for p in perimeter for v in p) or not(hidden[0]<pole[0]<hidden[2] and hidden[1]<pole[1]<hidden[3]):
        raise RuntimeError("hidden pole model/perimeter control is not established")
    return dict(reference=dict(gdal="3.8.4",rasterio="1.4.3",proj=rasterio.__proj_version__,
        rasterio_source_sha256="201f05dbc7c4739dacb2c78a1cf4e09c0b7265b0a4d16ccbd1753ce4f2af350a",
        gdal_source_sha256="5e6768e9893daf1713e018741c02b3a1411c916eadd36a2d146b176385d1dbc9",
        transformer="GDALGenImgProjTransform",suggestion="GDALSuggestedWarpOutput2",options=0),
        crs=definitions,cases=cases,source_domains=domains,
        hidden_pole=dict(source="32631",target="4326",bounds=hidden,pole=pole,perimeter=perimeter))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=Path(__file__).resolve().parents[1]/"tests/data/suggested_output.json"
    result=generate()
    if not result["cases"]: raise RuntimeError("zero reference comparisons")
    text=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if args.check:
        if path.read_text()!=text: raise SystemExit("suggested grids differ from pinned independent references")
    else: path.write_text(text)
    print(f"{len(result['cases'])} complete GDAL/Rasterio grids under both inverse settings")


if __name__=="__main__": main()
