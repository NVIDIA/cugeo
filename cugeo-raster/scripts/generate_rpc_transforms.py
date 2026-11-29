#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate independent RPC point expectations with Rasterio 1.4.4/GDAL 3.8.4."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import warnings

DESTINATION = Path(__file__).resolve().parents[1] / "tests/data/rpc_transforms.json"


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def reference():
    import numpy as np
    import rasterio
    from rasterio.rpc import RPC
    from rasterio.transform import RPCTransformer
    from osgeo import gdal, osr
    assert rasterio.__version__ == "1.4.4"
    assert rasterio.__gdal_version__ == "3.8.4"
    assert gdal.VersionInfo("RELEASE_NAME") == "3.8.4"
    gdal.UseExceptions()
    values = [0.] * 92
    values[:12] = [-1., 0., 40., 50., 20., 10., 100., 200., 100., .2, .1, 500.]
    values[14], values[19], values[15], values[32], values[33] = 1., .1, .03, 1., .02
    values[53], values[60], values[55], values[62], values[72], values[78] = 1., .05, .07, -.005, 1., -.01
    scalars = ["ERR_BIAS", "ERR_RAND", "LINE_OFF", "SAMP_OFF", "LAT_OFF", "LONG_OFF", "HEIGHT_OFF", "LINE_SCALE", "SAMP_SCALE", "LAT_SCALE", "LONG_SCALE", "HEIGHT_SCALE"]
    domain = dict(zip(scalars, map(str, values)))
    for i, key in enumerate(["LINE_NUM_COEFF", "LINE_DEN_COEFF", "SAMP_NUM_COEFF", "SAMP_DEN_COEFF"]):
        domain[key] = " ".join(map(str, values[12+20*i:32+20*i]))
    cases = []
    def clean(array):
        return [float(v) if np.isfinite(v) else None for v in array]
    with tempfile.TemporaryDirectory() as directory, rasterio.Env(GDAL_RPC_DEM_OPTIM="NO"):
        path = str(Path(directory)/"dem.tif")
        dem = gdal.GetDriverByName("GTiff").Create(path, 8, 7, 2, gdal.GDT_Float64)
        dem.SetGeoTransform((9.9,.03,0,20.12,0,-.03))
        dem.SetProjection('EPSG:4326')
        nodes = np.fromfunction(lambda y,x: 100.+5*x-3*y+.5*x*y, (7,8))
        nodes[3,3] = -9999
        nodes[2,2] = -9999+1e-4
        dem.GetRasterBand(1).WriteArray(nodes)
        dem.GetRasterBand(1).SetNoDataValue(-9999)
        dem.GetRasterBand(1).SetScale(9.)
        dem.GetRasterBand(1).SetOffset(800.)
        dem.GetRasterBand(2).WriteArray(np.full_like(nodes,7000.))
        dem = None
        dem_bytes = Path(path).read_bytes()
        option_sets = [{}, {"RPC_HEIGHT":"33", "RPC_HEIGHT_SCALE":"-2"},
            {"RPC_HEIGHT":"-20", "RPC_PIXEL_ERROR_THRESHOLD":"0.000001", "RPC_MAX_ITERATIONS":"30"},
            {"RPC_MAX_ITERATIONS":"-1"}, {"RPC_HEIGHT":"1,5", "RPC_MAX_ITERATIONS":"12ignored"}, {"RPC_PIXEL_ERROR_THRESHOLD":"0"}]
        option_sets += [{"RPC_PIXEL_ERROR_THRESHOLD":v,"RPC_HEIGHT":"33"} for v in ("nan","inf","-inf")]
        option_sets += [{"RPC_HEIGHT_SCALE":v,"RPC_HEIGHT":"33"} for v in ("nan","inf","-inf")]
        option_sets += [{"RPC_DEM":"$DEM", "RPC_DEMINTERPOLATION":interp, "RPC_HEIGHT":"17", "RPC_HEIGHT_SCALE":"1.8"}
                        for interp in ("near", "bilinear", "cubic", "unrecognized", "NEAR", "CuBiC")]
        option_sets += [{"RPC_DEM":"$DEM", "RPC_DEM_MISSING_VALUE":"77", "RPC_HEIGHT":"-3", "RPC_HEIGHT_SCALE":"-0.5"}]
        for options in option_sets:
            active = {k: path if v == "$DEM" else v for k,v in options.items()}
            no_dem_scale = "RPC_DEM" not in active and active.get("RPC_HEIGHT_SCALE") in ("nan","inf","-inf")
            if no_dem_scale:
                active.pop("RPC_HEIGHT_SCALE")
            with RPCTransformer(domain, **active) as transformer:
                for direction in ("forward", "inverse"):
                    x = [9.98, 10.005, 10.04, 9.86] if direction == "forward" else [15.5,49.5,78.5,110.5]
                    y = [20.07,20.015,19.965,20.18] if direction == "forward" else [12.5,38.5,66.5,95.5]
                    z = [-150.,0.,300.,12.]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if direction == "forward":
                            b,a = transformer.rowcol(x,y,z,op=lambda value:value)
                        else:
                            a,b = transformer.xy(y,x,z,offset="ul")
                    record={"options":options, "direction":direction, "x":x,"y":y,"z":z,
                            "out_x":clean(a),"out_y":clean(b)}
                    if direction == "inverse" and options.get("RPC_DEM") == "$DEM" and "RPC_DEM_MISSING_VALUE" not in options and options.get("RPC_DEMINTERPOLATION", "bilinear").lower() not in ("near", "cubic"):
                        missing=[]
                        for i,(lon,lat) in enumerate(zip(record["out_x"],record["out_y"])):
                            if lon is None:continue
                            column=int(np.floor((lon-9.9)/.03-.5))
                            row=int(np.floor((20.12-lat)/.03-.5))
                            if 0 <= column < 7 and 0 <= row < 6 and np.any(nodes[row:row+2,column:column+2] == -9999):
                                missing.append(i)
                        if missing:
                            record["gdal_seed_observation"]={"out_x":list(record["out_x"]),"out_y":list(record["out_y"])}
                            record["coverage_policy"]={"terrain_failure_positions":missing,
                                "reason":"A provisional seed cannot certify coverage: the analytic bilinear stencil contains the declared nodata sample."}
                            for i in missing:record["out_x"][i]=record["out_y"][i]=None
                    if no_dem_scale:
                        record["height_policy"]="Without a DEM, scale does not participate: z+RPC_HEIGHT. Reference evaluated at that effective height."
                    cases.append(record)
        bounded = dict(domain, MIN_LONG="10.01", MAX_LONG="10.03", MIN_LAT="19.99", MAX_LAT="20.03")
        with RPCTransformer(bounded) as transformer:
            x,y,z = [20.5,60.5,95.5],[18.5,46.5,84.5],[0.,250.,-70.]
            a,b = transformer.xy(y,x,z,offset="ul")
            cases.append({"metadata":bounded,"options":{},"direction":"inverse","x":x,"y":y,"z":z,"out_x":clean(a),"out_y":clean(b)})
        image_path = str(Path(directory)/"image.tif")
        dem_path = str(Path(directory)/"pixel-dem.tif")
        pixels = np.fromfunction(lambda y,x: (97*x+139*y)%65500, (128,128)).astype(np.uint16)
        image = gdal.GetDriverByName("GTiff").Create(image_path,128,128,1,gdal.GDT_UInt16)
        image.GetRasterBand(1).WriteArray(pixels)
        image.SetMetadata(domain,"RPC")
        image = None
        dem = gdal.GetDriverByName("GTiff").Create(dem_path,6,6,1,gdal.GDT_Float32)
        dem.SetGeoTransform((9.8,.1,0,20.2,0,-.1));dem.SetProjection("EPSG:4326")
        dem.GetRasterBand(1).WriteArray(np.full((6,6),160.,dtype=np.float32));dem=None
        grid = [9.985,.005,0.,20.055,0.,-.01]
        width,height = 9,7
        warped = gdal.Warp("",image_path,format="MEM",srcSRS="EPSG:4326",dstSRS="EPSG:4326",
            outputBounds=(grid[0],grid[3]+grid[5]*height,grid[0]+grid[1]*width,grid[3]),width=width,height=height,
            resampleAlg="near",errorThreshold=0.,dstNodata=0.,
            transformerOptions=["SRC_METHOD=RPC",f"RPC_DEM={dem_path}","RPC_DEMINTERPOLATION=bilinear"])
        expected = warped.ReadAsArray().tolist()
        assert np.count_nonzero(expected) == width*height
        pixel_payload = {"image":Path(image_path).read_bytes().hex(),"dem":Path(dem_path).read_bytes().hex(),
            "transform":list(warped.GetGeoTransform()),"shape":[height,width],"pixels":expected,"status":[[0]*width for _ in range(height)],
            "reference":{"gdal":"3.8.4","mapping":"exact","resampling":"nearest","height":160.,"seed":0,"input_license":"Apache-2.0"}}
        for name in ("image","dem"):
            pixel_payload[name+"_sha256"]=hashlib.sha256(bytes.fromhex(pixel_payload[name])).hexdigest()
        projected_path = Path(directory)/"projected-dem.tif"
        projected = gdal.Warp(str(projected_path), path, format="GTiff", dstSRS="EPSG:3857", width=8, height=7, resampleAlg="near")
        projected = None
        override_path = Path(directory)/"override-dem.tif"
        override = gdal.GetDriverByName("GTiff").CreateCopy(str(override_path), gdal.Open(str(projected_path)))
        override.SetProjection("EPSG:4326");override=None
        for resource, dem_file, srs in (("$PROJECTED_DEM",projected_path,None), ("$OVERRIDE_DEM",override_path,"EPSG:3857")):
            options={"RPC_DEM":resource,"RPC_HEIGHT":"17","RPC_HEIGHT_SCALE":"1.8","RPC_DEM_MISSING_VALUE":"77"}
            if srs is not None:options["RPC_DEM_SRS"]=srs
            active=dict(options,RPC_DEM=str(dem_file))
            with RPCTransformer(domain,**active) as transformer:
                for direction in ("forward","inverse"):
                    x,y,z=([9.98,10.005,10.04,9.86],[20.07,20.015,19.965,20.18],[-150.,0.,300.,12.]) if direction == "forward" else ([15.5,49.5,78.5,110.5],[12.5,38.5,66.5,95.5],[-150.,0.,300.,12.])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if direction == "forward":b,a=transformer.rowcol(x,y,z,op=lambda value:value)
                        else:a,b=transformer.xy(y,x,z,offset="ul")
                    cases.append({"options":options,"direction":direction,"x":x,"y":y,"z":z,"out_x":clean(a),"out_y":clean(b)})
        geoid_path = Path(directory)/"us_nga_egm96_15.tif"
        geoid = gdal.GetDriverByName("GTiff").Create(str(geoid_path),13,13,1,gdal.GDT_Float32)
        geoid.SetProjection("EPSG:4326");geoid.SetGeoTransform((9.375,.125,0,20.625,0,-.125))
        geoid.SetMetadataItem("AREA_OR_POINT","Point")
        geoid.SetMetadataItem("TYPE","VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL")
        geoid_values=np.fromfunction(lambda row,col:25.+2*(9.375+.125*(col+.5)-10.)-3*(20.625-.125*(row+.5)-20.),(13,13)).astype(np.float32)
        geoid.GetRasterBand(1).WriteArray(geoid_values);geoid=None
        search_paths=osr.GetPROJSearchPaths()
        osr.SetPROJSearchPaths([directory,*search_paths])
        try:
            wgs=osr.SpatialReference();wgs.ImportFromEPSG(4979);wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            compound=osr.SpatialReference();compound.SetFromUserInput("EPSG:4326+5773");compound.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            vertical=osr.CoordinateTransformation(compound,wgs)
            assert abs(vertical.TransformPoint(10,20,288)[2]-313.) < 1e-10
            native_dem = Path(dem_path).read_bytes().hex()
            for extra in ({"terrain_vertical_reference":"EPSG:4326+5773","terrain_grid_directory":"$GRID_DIRECTORY"},
                          {"terrain_vertical_reference":"EPSG:4326+5773","terrain_grid_directory":"$GRID_DIRECTORY","terrain_coordinate_epoch":"2020", "RPC_DEM_SRS":"EPSG:4326+5773", "RPC_DEM_APPLY_VDATUM_SHIFT":"YES"},
                          {"RPC_DEM_SRS":"EPSG:4326+5773","RPC_DEM_APPLY_VDATUM_SHIFT":"NO"}):
                active=["METHOD=RPC",f"RPC_DEM={dem_path}","RPC_DEM_SRS=EPSG:4326+5773","RPC_HEIGHT=17","RPC_HEIGHT_SCALE=1.8"]
                if extra.get("RPC_DEM_APPLY_VDATUM_SHIFT") == "NO": active += ["RPC_DEM_APPLY_VDATUM_SHIFT=NO"]
                image=gdal.Open(image_path)
                transformer=gdal.Transformer(image,None,active)
                options=dict(extra,RPC_DEM="$VERTICAL_DEM",RPC_HEIGHT="17",RPC_HEIGHT_SCALE="1.8")
                for direction in ("forward","inverse"):
                    x,y,z=([9.98,10.005,10.04],[20.07,20.015,19.965],[-150.,0.,300.]) if direction == "forward" else ([20.5,60.5,95.5],[18.5,46.5,84.5],[0.,250.,-70.])
                    result,success=transformer.TransformPoints(1 if direction == "forward" else 0,list(zip(x,y,z)))
                    assert all(success)
                    cases.append({"options":options,"direction":direction,"x":x,"y":y,"z":z,
                                  "out_x":[v[0] for v in result],"out_y":[v[1] for v in result]})
        finally:
            osr.SetPROJSearchPaths(search_paths)
        nonfinite_path=Path(directory)/"nonfinite-dem.tif"
        nonfinite_dem=gdal.GetDriverByName("GTiff").Create(str(nonfinite_path),4,4,1,gdal.GDT_Float64)
        nonfinite_dem.SetProjection("EPSG:4326");nonfinite_dem.SetGeoTransform((9.9,.03,0,20.12,0,-.03))
        nonfinite=np.full((4,4),105.,dtype=np.float64);nonfinite[0,0]=np.nan;nonfinite[0,1]=np.inf
        nonfinite_dem.GetRasterBand(1).WriteArray(nonfinite);nonfinite_dem=None
        for interpolation in ("near","bilinear","cubic"):
            options={"RPC_DEM":"$NONFINITE_DEM","RPC_DEMINTERPOLATION":interpolation,"RPC_DEM_MISSING_VALUE":"77","RPC_HEIGHT":"17","RPC_HEIGHT_SCALE":"1.8"}
            active=dict(options,RPC_DEM=str(nonfinite_path))
            x,y,z=[9.915,9.945,9.975,9.5],[20.105,20.105,20.105,21.],[0.]*4
            with RPCTransformer(domain,**active) as transformer,warnings.catch_warnings():
                warnings.simplefilter("ignore")
                b,a=transformer.rowcol(x,y,z,op=lambda v:v)
            cases.append({"options":options,"direction":"forward","x":x,"y":y,"z":z,"out_x":clean(a),"out_y":clean(b),"expected_native_status":[1,1,0,0],"native_finite_policy":"Nonfinite DEM values fail before missing-value substitution."})
        resources={"dem_projected":projected_path.read_bytes().hex(),"dem_override":override_path.read_bytes().hex(),"dem_nonfinite":nonfinite_path.read_bytes().hex(), "geoid":geoid_path.read_bytes().hex(),"dem_vertical":native_dem,
            "geoid_sha256":hashlib.sha256(geoid_path.read_bytes()).hexdigest(),
            "geoid_model":"25+2*(longitude-10)-3*(latitude-20) metres","input_license":"Apache-2.0","seed":0}
        linear=dict(domain)
        for key in scalars[2:7]:linear[key]="0"
        for key in scalars[7:]:linear[key]="1"
        for key,index in (("LINE_NUM_COEFF",2),("LINE_DEN_COEFF",0),("SAMP_NUM_COEFF",1),("SAMP_DEN_COEFF",0)):
            terms=[0.]*20;terms[index]=1.
            linear[key]=" ".join(map(str,terms))
        def record(metadata, options, active, direction, x, y, z):
            with RPCTransformer(metadata,**active) as transformer,warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if direction == "forward":b,a=transformer.rowcol(x,y,z,op=lambda v:v)
                else:a,b=transformer.xy(y,x,z,offset="ul")
            result={"metadata":metadata,"options":options,"direction":direction,"x":x,"y":y,"z":z,"out_x":clean(a),"out_y":clean(b)}
            cases.append(result)
            return result
        quadratic=dict(linear)
        terms=list(map(float,quadratic["SAMP_NUM_COEFF"].split()));terms[7]=.05
        quadratic["SAMP_NUM_COEFF"]=" ".join(map(str,terms));quadratic["SAMP_SCALE"]="1000";quadratic["SAMP_OFF"]="50"
        for low,high in ((.4,.6),(40.,42.)):
            bounded=dict(quadratic,MIN_LONG=str(low),MAX_LONG=str(high),MIN_LAT=".1",MAX_LAT=".3")
            record(bounded,{}, {},"inverse",[151.,354.99999999999994],[.7,.8],[0.,0.])
        boost_path=Path(directory)/"boost-dem.tif"
        dem=gdal.GetDriverByName("GTiff").Create(str(boost_path),8,8,1,gdal.GDT_Float64)
        dem.SetProjection("EPSG:4326");dem.SetGeoTransform((-4,1,0,4,0,-1))
        dem.GetRasterBand(1).WriteArray(np.full((8,8),20.));dem=None
        boost=dict(linear);terms=list(map(float,boost["SAMP_NUM_COEFF"].split()));terms[7]=-.45;terms[3]=.01
        boost["SAMP_NUM_COEFF"]=" ".join(map(str,terms))
        options={"RPC_DEM":"$BOOST_DEM","RPC_PIXEL_ERROR_THRESHOLD":"1e-12","RPC_MAX_ITERATIONS":"20"}
        record(boost,options,dict(options,RPC_DEM=str(boost_path)),"inverse",[1.25],[.7],[0.])
        resources["dem_boost"]=boost_path.read_bytes().hex()
        global_directory=Path(directory)/"global";global_directory.mkdir()
        global_dem=global_directory/"dem.tif"
        dem=gdal.GetDriverByName("GTiff").Create(str(global_dem),8,4,1,gdal.GDT_Float64)
        dem.SetProjection("EPSG:4326");dem.SetGeoTransform((-180,45,0,90,0,-45))
        dem.GetRasterBand(1).WriteArray(np.full((4,8),42.));dem=None
        global_rpc=dict(linear,LONG_OFF="179")
        for key,index,coefficient in (("SAMP_NUM_COEFF",1,.01),("LINE_NUM_COEFF",2,.02)):
            terms=[0.]*20;terms[index]=1.;terms[3]=coefficient;global_rpc[key]=" ".join(map(str,terms))
        options={"RPC_DEM":"$GLOBAL_DEM","RPC_HEIGHT":"17","RPC_HEIGHT_SCALE":"1.8"}
        x,y,z=[181.,-181.,190.,-190.,179.,-179.],[0.,10.,-10.,20.,0.,0.],[0.,10.,-5.,3.,0.,0.]
        forward=record(global_rpc,options,dict(options,RPC_DEM=str(global_dem)),"forward",x,y,z)
        record(global_rpc,options,dict(options,RPC_DEM=str(global_dem)),"inverse",forward["out_x"],forward["out_y"],z)
        global_geoid=global_directory/"us_nga_egm96_15.tif"
        geoid=gdal.GetDriverByName("GTiff").Create(str(global_geoid),9,5,1,gdal.GDT_Float32)
        geoid.SetProjection("EPSG:4326");geoid.SetGeoTransform((-202.5,45,0,112.5,0,-45))
        geoid.SetMetadataItem("AREA_OR_POINT","Point");geoid.SetMetadataItem("TYPE","VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL")
        geoid.GetRasterBand(1).WriteArray(np.fromfunction(lambda row,col:25.+.02*(-180+45*col)+.03*(90-45*row),(5,9)).astype(np.float32));geoid=None
        osr.SetPROJSearchPaths([str(global_directory),*search_paths])
        try:
            compound=osr.SpatialReference();compound.SetFromUserInput("EPSG:4326+5773");compound.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
            vertical=osr.CoordinateTransformation(compound,wgs)
            shifted=[vertical.TransformPoint(lon,lat,0.)[2] for lon,lat in zip([-179.,179.,-170.,170.,179.,-179.],y)]
            assert abs(shifted[0]-21.42) < 2e-6
            active=dict(options,RPC_DEM=str(global_dem),RPC_DEM_SRS="EPSG:4326+5773")
            with RPCTransformer(global_rpc,**active) as transformer,warnings.catch_warnings():
                warnings.simplefilter("ignore");raw_b,raw_a=transformer.rowcol(x,y,z,op=lambda v:v)
            heights=[point_z+17+1.8*42+shift for point_z,shift in zip(z,shifted)]
            with RPCTransformer(global_rpc) as transformer:
                b,a=transformer.rowcol(x,y,heights,op=lambda v:v)
            cases.append({"metadata":global_rpc,"options":dict(options,RPC_DEM_SRS="EPSG:4326+5773",terrain_grid_directory="$GLOBAL_GRID_DIRECTORY"),
                "direction":"forward","x":x,"y":y,"z":z,"out_x":clean(a),"out_y":clean(b),
                "wrapped_height_model":{"longitudes":[-179.,179.,-170.,170.,179.,-179.],"vertical_shift":shifted,"effective_height":heights},
                "gdal_unwrapped_observation":{"out_x":clean(raw_a),"out_y":clean(raw_b)}})
        finally:osr.SetPROJSearchPaths(search_paths)
        resources["dem_global"]=global_dem.read_bytes().hex();resources["geoid_global"]=global_geoid.read_bytes().hex()
    source = Path(__file__)
    payload = {"metadata":domain,"values":values,"cases":cases,"dem":dem_bytes.hex(),
        "dem_sha256":hashlib.sha256(dem_bytes).hexdigest(),"dem_nodes":nodes.tolist(),
        "dem_transform":[9.9,.03,0,20.12,0,-.03], "tolerance_forward_pixels":1e-9,"tolerance_inverse_degrees":1e-10,
        "resources":resources, "reference":{"rasterio":rasterio.__version__,"gdal":rasterio.__gdal_version__,"numpy":np.__version__,
            "gdal_sha256":hashlib.sha256(Path('/usr/lib/x86_64-linux-gnu/libgdal.so.34.3.8.4').read_bytes()).hexdigest(),
            "source_url":"https://github.com/OSGeo/gdal/blob/v3.8.4/alg/gdal_rpc.cpp",
            "source_sha256":"d243aaf6c6d5bec83d6420878094c9d19e54a070e17c3bb19dadb04be66997bc",
            "generator_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}}
    assert payload["reference"]["gdal_sha256"] == "ea0cc2d10ca69e428cc4d70ea9c1e7e2f5af2108bc2339e7ed653f6508655ebb"
    pixel_payload["reference"]["generator_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    pixel_payload["reference"]["gdal_sha256"] = payload["reference"]["gdal_sha256"]
    return {"points":{"payload_sha256":digest(payload),"payload":payload},
            "pixels":{"payload_sha256":digest(pixel_payload),"payload":pixel_payload}}


def manifest(points, pixels):
    root = DESTINATION.parents[2]
    def file(path):
        path = path.resolve()
        return {"path": os.path.relpath(path, DESTINATION.parent),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    source = file(Path(__file__))
    fixtures = []
    for kind, path in (("points", points), ("pixels", pixels)):
        payload = json.loads(path.read_text())["payload"]
        shape = [sum(len(case["x"]) for case in payload["cases"]), 1] if kind == "points" else list(reversed(payload["shape"]))
        artifact = file(path)
        fixtures.append({
            "id": "rpc." + kind, "artifact": artifact,
            "source": {"id": "analytic-rpc-inputs", "file": source,
                "provenance": {"kind": "first-party", "origin": "scripts/generate_rpc_transforms.py",
                    "revision": source["sha256"], "retrieved_on": "2026-11-20",
                    "description": "Deterministic analytic RPC, raster and vertical-grid inputs; no physical sensor accuracy claim."},
                "license": {"name": "Apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0",
                    "record": file(root / "LICENSE"), "redistribution": "allowed", "required_notice": None}},
            "recipe": {"kind": "generation", "id": "rpc-reference", "version": "1.0.0", "seed": 0,
                "tool": {"name": "Rasterio/GDAL", "version": "1.4.4/3.8.4"},
                "command": ["uv", "run", "python", "scripts/generate_rpc_transforms.py"],
                "options": payload["reference"], "inputs": [source]},
            "structure": {"format_family": "rpc-geometry" if kind == "points" else "raster",
                "container": "json-with-encoded-native-tiff-resources", "width": shape[0], "height": shape[1],
                "components": 2 if kind == "points" else 1, "dtype": "float64" if kind == "points" else "uint16",
                "sample_bits": 64 if kind == "points" else 16, "byte_order": "json-numbers",
                "interleave": "case-vectors" if kind == "points" else "row-major", "organization": "analytic-oracle",
                "block": None, "compression": "uncompressed", "predictor": "none", "levels": 1,
                "source_window": None, "metadata": {"seed": 0, "scope": kind}},
            "oracle": {"producer": {"name": "Rasterio/GDAL", "version": "1.4.4/3.8.4"},
                "driver": {"required": "RPC" if kind == "points" else "GTiff", "observed": "RPC" if kind == "points" else "GTiff"},
                "options": {"geometry_artifact": kind == "points", "point_failures_are_status_data": True},
                "pixels": artifact, "status": artifact, "expected_error": None},
            "expectation": {"support_classification": "qualified-candidate", "outcome": "success",
                "failure_phase": None, "destination_mutation": "expected-output"}})
    return {"$schema": "https://curaster.local/schemas/fixture-oracle-manifest-v1.json",
            "manifest_type": "curaster-fixture-oracle-manifest", "schema_version": 1, "fixtures": fixtures}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--output",type=Path,default=DESTINATION)
    parser.add_argument("--pixels-output",type=Path,default=DESTINATION.with_name("rpc_pixels.json"))
    args=parser.parse_args()
    if args.reference:
        print(json.dumps(reference(),sort_keys=True,allow_nan=False))
        return
    if args.check:
        value=json.loads(args.output.read_text())
        if not value["payload"]["cases"] or digest(value["payload"]) != value["payload_sha256"]:
            raise SystemExit("RPC oracle payload hash mismatch or empty corpus")
        if value["payload"]["reference"]["generator_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            raise SystemExit("RPC oracle generator changed; regenerate")
        pixels=json.loads(args.pixels_output.read_text())
        if not pixels["payload"]["pixels"] or digest(pixels["payload"]) != pixels["payload_sha256"]:
            raise SystemExit("RPC pixel oracle payload hash mismatch or empty corpus")
        if pixels["payload"]["reference"]["generator_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            raise SystemExit("RPC pixel oracle generator changed; regenerate")
        from fixture_manifest import verify_manifest
        manifest_path = args.output.with_name("rpc_manifest.json")
        if json.loads(manifest_path.read_text()) != manifest(args.output, args.pixels_output):
            raise SystemExit("RPC fixture manifest mismatch")
        verify_manifest(manifest_path, repository_root=DESTINATION.parents[2])
        print("RPC point and pixel oracle integrity passed")
        return
    python=os.environ["CUGEO_RASTER_RPC_RASTERIO_PYTHON"]
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PROJ_NETWORK="OFF",PYTHONPATH="")
    result=subprocess.run([python,str(Path(__file__).resolve()),"--reference"],env=env,check=True,text=True,capture_output=True)
    value=json.loads(result.stdout)
    args.output.write_text(json.dumps(value["points"],indent=2,sort_keys=True,allow_nan=False)+"\n")
    args.pixels_output.write_text(json.dumps(value["pixels"],indent=2,sort_keys=True,allow_nan=False)+"\n")
    args.output.with_name("rpc_manifest.json").write_text(json.dumps(manifest(args.output, args.pixels_output), indent=2)+"\n")
    print(f"Generated {len(value['points']['payload']['cases'])} independent point cases")

if __name__ == "__main__":
    main()
