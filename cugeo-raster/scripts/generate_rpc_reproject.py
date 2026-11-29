#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate complete ordinary RPC warp oracles with GDAL 3.8.4."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import warnings

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "tests/data/rpc_reproject.json"
DTYPES = ("uint8","uint16","float32")


def height_options():
    return [{},{"RPC_HEIGHT":"350"},{"RPC_DEM":"$DEM","RPC_HEIGHT":"17","RPC_HEIGHT_SCALE":"1.8"},
        {"RPC_DEM":"$DEM","RPC_HEIGHT":"-3","RPC_HEIGHT_SCALE":"-.5","RPC_DEMINTERPOLATION":"cubic"},
        {"RPC_DEM":"$HOLE","RPC_DEMINTERPOLATION":"near"},
        {"RPC_DEM":"$HOLE","RPC_DEMINTERPOLATION":"bilinear"},
        {"RPC_DEM":"$HOLE","RPC_DEMINTERPOLATION":"cubic","RPC_DEM_MISSING_VALUE":"77"},
        {"RPC_DEM":"$VERTICAL_DEM","RPC_HEIGHT":"17","RPC_HEIGHT_SCALE":"1.8",
         "terrain_vertical_reference":"EPSG:4326+5773","terrain_grid_directory":"$GRID_DIRECTORY"},
        {"RPC_DEM":"$VERTICAL_DEM","RPC_HEIGHT":"17","RPC_HEIGHT_SCALE":"1.8",
         "RPC_DEM_SRS":"EPSG:4326+5773","RPC_DEM_APPLY_VDATUM_SHIFT":"NO"},
        {"RPC_DEM":"$VERTICAL_DEM","RPC_HEIGHT":"17","RPC_HEIGHT_SCALE":"1.8",
         "RPC_DEM_SRS":"EPSG:4326+5773","RPC_DEM_APPLY_VDATUM_SHIFT":"YES",
         "terrain_vertical_reference":"EPSG:4326+5773","terrain_grid_directory":"$GRID_DIRECTORY",
         "terrain_coordinate_epoch":"2020"}]


def grid_kinds(options):
    return ("explicit","fine") + (() if "HOLE" in options.get("RPC_DEM","") else ("suggested","suggested-supplied"))


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def file_record(path, base):
    return dict(path=os.path.relpath(path,base),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def read_json(path):
    def unique(pairs):
        result = {}
        for key,value in pairs:
            if key in result:
                raise RuntimeError(f"duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result
    def finite(value):
        raise RuntimeError(f"nonfinite JSON number {value} in {path}")
    return json.loads(path.read_text(),object_pairs_hook=unique,parse_constant=finite)


def load_payload(output=OUTPUT):
    """Load every ordered case, rejecting missing, altered or unrecognized evidence."""
    output = Path(output)
    index = read_json(output)
    if set(index) != {"format","payload","cases","sha256"} or index["format"] != "rpc-reproject-case-index":
        raise RuntimeError("unrecognized RPC warp index")
    common,records = index["payload"],index["cases"]
    if not isinstance(common,dict) or set(common) != {"metadata","images","resources","reference"}:
        raise RuntimeError("unrecognized RPC warp shared inputs")
    source = file_record(Path(__file__),output.parent)
    if common["reference"]["generator_sha256"] != source["sha256"]:
        raise RuntimeError("RPC warp generator differs from corpus")
    if not isinstance(records,list) or not records:
        raise RuntimeError("RPC warp case index empty")
    expected_cases = [(dtype,options,kind,method) for dtype in DTYPES for options in height_options()
                      for kind in grid_kinds(options) for method in (0,1)]
    if len(records) != len(expected_cases):
        raise RuntimeError("RPC warp case index incomplete")
    directory = output.with_suffix("")
    cases = []
    for ordinal,(record,expected) in enumerate(zip(records,expected_cases)):
        expected_path = f"{directory.name}/{ordinal:04d}.json"
        if not isinstance(record,dict) or set(record) != {"path","sha256","source"} or record["path"] != expected_path or record["source"] != source:
            raise RuntimeError(f"RPC warp case {ordinal}: unrecognized, reordered or duplicate record")
        path = output.parent/expected_path
        if directory.is_symlink() or path.is_symlink() or file_record(path,output.parent)["sha256"] != record["sha256"]:
            raise RuntimeError(f"RPC warp case {ordinal}: changed evidence")
        case = read_json(path)
        keys = {"dtype","options","grid_kind","grid","shape","target","method","pixels","status","source_x","source_y","footprints"}
        if isinstance(case,dict) and type(case.get("method")) is int and case["method"] == 0:
            keys.add("gdal_warp_pixels_sha256")
        if not isinstance(case,dict) or set(case) != keys or type(case["method"]) is not int or case["method"] not in (0,1):
            raise RuntimeError(f"RPC warp case {ordinal}: unrecognized case")
        if digest((case["dtype"],case["options"],case["grid_kind"],case["method"])) != digest(expected):
            raise RuntimeError(f"RPC warp case {ordinal}: differs from ordered generation recipe")
        if not case["shape"] or math.prod(case["shape"]) <= 0 or not case["pixels"] or not case["status"]:
            raise RuntimeError(f"RPC warp case {ordinal}: empty case")
        cases.append(case)
    if {path.name for path in directory.iterdir()} != {f"{ordinal:04d}.json" for ordinal in range(len(records))}:
        raise RuntimeError("RPC warp case directory differs from index")
    payload = dict(metadata=common["metadata"],images=common["images"],resources=common["resources"],cases=cases,reference=common["reference"])
    if digest(payload) != index["sha256"]:
        raise RuntimeError("RPC warp corpus changed")
    return payload


def write_corpus(payload, output):
    output = Path(output)
    directory = output.with_suffix("")
    directory.mkdir(parents=True,exist_ok=True)
    source = file_record(Path(__file__),output.parent)
    records = []
    for ordinal,case in enumerate(payload["cases"]):
        path = directory/f"{ordinal:04d}.json"
        path.write_text(json.dumps(case,separators=(",",":"),allow_nan=False)+"\n")
        records.append(dict(**file_record(path,output.parent),source=source))
    common = {name:value for name,value in payload.items() if name != "cases"}
    index = dict(format="rpc-reproject-case-index",payload=common,cases=records,sha256=digest(payload))
    output.write_text(json.dumps(index,separators=(",",":"),allow_nan=False)+"\n")
    output.with_name("rpc_reproject_manifest.json").write_text(json.dumps(manifest(output),indent=2)+"\n")


def sample(source, columns, rows, method, failed_status):
    import numpy as np
    bands,height,width = source.shape
    output = np.zeros((bands,len(rows)),dtype=source.dtype)
    status = np.zeros(len(rows),dtype=np.uint8)
    footprints = []
    def valid(x,y):
        return bool(np.any(source[:,y,x] != 0))
    for i,(column,row) in enumerate(zip(columns,rows)):
        footprint = []
        if not math.isfinite(column) or not math.isfinite(row):
            status[i] = failed_status
        elif not (0 <= column < width and 0 <= row < height):
            status[i] = 1
        elif method == 0:
            x,y = math.floor(column),math.floor(row)
            footprint = [[x,y,1.]]
            if valid(x,y):
                output[:,i] = source[:,y,x]
            else:
                status[i] = 2
        else:
            x,y = np.clip(column-.5,0,width-1),np.clip(row-.5,0,height-1)
            x0,y0 = math.floor(x),math.floor(y)
            fx,fy = x-x0,y-y0
            weights = {}
            for xx,wx in ((x0,1-fx),(min(x0+1,width-1),fx)):
                for yy,wy in ((y0,1-fy),(min(y0+1,height-1),fy)):
                    weight = wx*wy
                    if weight != 0:
                        weights[xx,yy] = weights.get((xx,yy),0)+weight
            footprint = [[xx,yy,weight] for (xx,yy),weight in weights.items()]
            contributors = [(xx,yy,weight) for xx,yy,weight in footprint if valid(xx,yy)]
            if not valid(math.floor(column),math.floor(row)) or not contributors:
                status[i] = 2
            else:
                total = sum(weight for _,_,weight in contributors)
                value = sum(source[:,yy,xx].astype(np.float64)*weight for xx,yy,weight in contributors)/total
                if np.issubdtype(source.dtype,np.integer):
                    value = np.rint(np.clip(value,0,np.iinfo(source.dtype).max))
                output[:,i] = value
        footprints.append(footprint)
    return output,status,footprints


def reference():
    import numpy as np
    import rasterio
    from rasterio.rpc import RPC
    from rasterio.transform import RPCTransformer
    from rasterio.warp import calculate_default_transform
    from osgeo import gdal,osr
    if (rasterio.__version__,rasterio.__gdal_version__,gdal.VersionInfo("RELEASE_NAME")) != ("1.4.4","3.8.4","3.8.4"):
        raise RuntimeError("requires Rasterio 1.4.4 and both bindings linked to GDAL 3.8.4")
    gdal.UseExceptions()
    grid_payload = json.loads((OUTPUT.parent/"rpc_suggested_output.json").read_text())["payload"]
    metadata = grid_payload["cases"][0]["metadata"]
    resources,images,cases = {},{},[]
    with tempfile.TemporaryDirectory() as directory,rasterio.Env(GDAL_RPC_DEM_OPTIM="NO",CHECK_WITH_INVERT_PROJ="YES"):
        directory = Path(directory)
        dem_path = directory/"dem.tif"
        dem_path.write_bytes(bytes.fromhex(grid_payload["resources"]["DEM"]))
        resources["DEM"] = dem_path.read_bytes().hex()
        hole_path = directory/"hole.tif"
        dem = gdal.GetDriverByName("GTiff").Create(str(hole_path),8,7,1,gdal.GDT_Float64)
        dem.SetGeoTransform((9.9,.03,0,20.12,0,-.03));dem.SetProjection("EPSG:4326")
        nodes = np.fromfunction(lambda y,x:100+5*x-3*y+.5*x*y,(7,8))
        nodes[3,3] = -9999
        dem.GetRasterBand(1).WriteArray(nodes);dem.GetRasterBand(1).SetNoDataValue(-9999);dem=None
        resources["HOLE"] = hole_path.read_bytes().hex()
        point_resources = json.loads((OUTPUT.parent/"rpc_transforms.json").read_text())["payload"]["resources"]
        vertical_path = directory/"vertical-dem.tif"
        vertical_path.write_bytes(bytes.fromhex(point_resources["dem_vertical"]))
        geoid_path = directory/"us_nga_egm96_15.tif"
        geoid_path.write_bytes(bytes.fromhex(point_resources["geoid"]))
        resources.update(VERTICAL_DEM=vertical_path.read_bytes().hex(),GEOID=geoid_path.read_bytes().hex())
        search_paths = osr.GetPROJSearchPaths()
        osr.SetPROJSearchPaths([str(directory),*search_paths])
        paths = {"$DEM":dem_path,"$HOLE":hole_path,"$VERTICAL_DEM":vertical_path,"$GRID_DIRECTORY":directory}
        for dtype,gdal_type in zip(DTYPES,(gdal.GDT_Byte,gdal.GDT_UInt16,gdal.GDT_Float32)):
            source = np.fromfunction(lambda b,y,x:1+(17*x+29*y+53*b)%199,(3,63,97)).astype(dtype)
            if dtype == "float32":source += np.float32(.125)
            source[:,np.indices((63,97)).sum(axis=0)%23==0] = 0
            source[0,7::9,::5] = 0
            image_path = directory/(dtype+".tif")
            image = gdal.GetDriverByName("GTiff").Create(str(image_path),97,63,3,gdal_type,["INTERLEAVE=PIXEL"])
            image.SetMetadata(metadata,"RPC")
            image.SetGeoTransform((500000,30,0,4000000,0,-30));image.SetProjection("EPSG:32632")
            for band in range(3):
                image.GetRasterBand(band+1).WriteArray(source[band]);image.GetRasterBand(band+1).SetNoDataValue(0)
            image=None
            images[dtype] = dict(tiff=image_path.read_bytes().hex(),pixels=source.tolist())
            for options in height_options():
                active = {k:str(paths.get(v,v)) for k,v in options.items() if not k.startswith("terrain_")}
                if "terrain_vertical_reference" in options:
                    active["RPC_DEM_SRS"] = options["terrain_vertical_reference"]
                grids = [("explicit",[9.87,.014,0,20.11,0,-.017],19,13,"EPSG:4326"),
                    ("fine",[9.985,.0011,0,20.041,0,-.0013],17,11,"EPSG:4326")]
                if "suggested" in grid_kinds(options):
                    transform,width,height = calculate_default_transform(None,4326,97,63,rpcs=RPC.from_gdal(metadata),**active)
                    grids.append(("suggested",list(transform.to_gdal()),width,height,"EPSG:4326"))
                    resized,w,h = calculate_default_transform(None,3857,97,63,rpcs=RPC.from_gdal(metadata),dst_width=19,dst_height=13,**active)
                    grids.append(("suggested-supplied",list(resized.to_gdal()),w,h,"EPSG:3857"))
                for grid_kind,grid,width,height,target in grids:
                    yy,xx = np.indices((height,width),dtype=np.float64)
                    x = grid[0]+grid[1]*(xx.ravel()+.5)+grid[2]*(yy.ravel()+.5)
                    y = grid[3]+grid[4]*(xx.ravel()+.5)+grid[5]*(yy.ravel()+.5)
                    if target != "EPSG:4326":
                        s,t = osr.SpatialReference(),osr.SpatialReference()
                        s.SetFromUserInput(target);t.ImportFromEPSG(4326)
                        for crs in (s,t):crs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
                        ground = np.asarray(osr.CoordinateTransformation(s,t).TransformPoints(np.column_stack((x,y))))
                        x,y = ground[:,0],ground[:,1]
                    with warnings.catch_warnings(),RPCTransformer(metadata,**active) as transformer:
                        warnings.simplefilter("ignore")
                        rows,columns = transformer.rowcol(x,y,op=lambda v:v)
                    for method in (0,1):
                        expected,status,footprints = sample(source,columns,rows,method,4)
                        record = dict(dtype=dtype,options=options,grid_kind=grid_kind,grid=grid,
                            shape=[3,height,width],target=target,method=method,pixels=expected.reshape(3,height,width).tolist(),
                            status=status.reshape(height,width).tolist(),source_x=[float(v) if np.isfinite(v) else None for v in columns],
                            source_y=[float(v) if np.isfinite(v) else None for v in rows],footprints=footprints)
                        if method == 0:
                            warped = gdal.Warp("",str(image_path),format="MEM",dstSRS=target,
                                outputBounds=(grid[0],grid[3]+grid[5]*height,grid[0]+grid[1]*width,grid[3]),width=width,height=height,
                                resampleAlg="near",errorThreshold=0.,srcNodata=0.,dstNodata=0.,
                                warpOptions=["UNIFIED_SRC_NODATA=YES"],transformerOptions=["SRC_METHOD=RPC"]+[k+"="+v for k,v in active.items()])
                            actual = warped.ReadAsArray()
                            if not np.array_equal(actual,expected.reshape(3,height,width)):
                                raise RuntimeError(f"GDAL whole warp disagrees with independent point-footprint sampler: {dtype}, {options}, {grid_kind}")
                            record["gdal_warp_pixels_sha256"] = hashlib.sha256(actual.tobytes()).hexdigest()
                        cases.append(record)
        osr.SetPROJSearchPaths(search_paths)
    if not cases or sum(math.prod(case["shape"]) for case in cases)==0:
        raise RuntimeError("no independent pixel comparisons")
    library = next(Path(line.split()[-1]) for line in Path("/proc/self/maps").read_text().splitlines() if "libgdal.so" in line)
    return dict(metadata=metadata,images=images,resources=resources,cases=cases,
        reference=dict(gdal="3.8.4",rasterio="1.4.4",rasterio_gdal="3.8.4",gdal_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
            geometry="GDAL RPC transformer at every destination center; exact mapping, no approximation",
            pixels="GDAL whole nearest warp and independent point-footprint nearest/bilinear interpolation; all bands unify nodata",
            generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def manifest(output):
    def file(path):
        return file_record(path,output.parent)
    payload = load_payload(output)
    template = json.loads((OUTPUT.parent/"rpc_manifest.json").read_text())["fixtures"][1]
    source = file(Path(__file__))
    artifact = file(output)
    template["id"] = "rpc.ordinary-warp"
    template["artifact"] = artifact
    template["source"]["id"] = "analytic-rpc-warp-inputs"
    template["source"]["file"] = source
    template["source"]["license"]["record"] = file(ROOT/"LICENSE")
    template["source"]["provenance"].update(origin="scripts/generate_rpc_reproject.py",revision=source["sha256"],
        description="Analytic nonlinear height-sensitive rational sensors, independent whole GDAL warps and point-footprint models.")
    template["recipe"].update(id="rpc-warp-reference",command=["uv","run","python","scripts/generate_rpc_reproject.py"],
        options=payload["reference"],inputs=[source,file(OUTPUT.parent/"rpc_manifest.json"),
            file(OUTPUT.parent/"rpc_suggested_output.json"),file(OUTPUT.parent/"rpc_transforms.json"),
            *[file(output.with_suffix("")/f"{ordinal:04d}.json") for ordinal in range(len(payload["cases"]))]])
    template["structure"]["container"] = "json-case-index-with-encoded-native-tiff-resources"
    template["structure"].update(width=sum(math.prod(case["shape"]) for case in payload["cases"]),height=1,
        components=1,dtype="uint8/uint16/float32",sample_bits=32,interleave="case-CHW",
        metadata=dict(seed=0,cases=len(payload["cases"]),scope="complete ordinary warp pixels/status/grids/footprints"))
    template["oracle"].update(pixels=artifact,status=artifact,options=payload["reference"])
    return dict(manifest_type="curaster-fixture-oracle-manifest",schema_version=1,fixtures=[template],
        **{"$schema":"https://curaster.local/schemas/fixture-oracle-manifest-v1.json"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",action="store_true")
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args = parser.parse_args()
    if args.reference:
        print(json.dumps(reference(),allow_nan=False));return
    if args.check:
        load_payload(args.output)
        manifest_path = args.output.with_name("rpc_reproject_manifest.json")
        if json.loads(manifest_path.read_text()) != manifest(args.output):
            raise RuntimeError("RPC warp manifest differs from generated inputs")
        try:
            from scripts.fixture_manifest import verify_manifest
        except ModuleNotFoundError:
            from fixture_manifest import verify_manifest
        verify_manifest(manifest_path,repository_root=ROOT)
        print("RPC warp corpus and manifest integrity passed");return
    env = dict(os.environ,PYTHONPATH="",PYTHONDONTWRITEBYTECODE="1",PROJ_NETWORK="OFF")
    result = subprocess.run([os.environ["CUGEO_RASTER_RPC_GDAL_PYTHON"],str(Path(__file__).resolve()),"--reference"],
        env=env,check=True,capture_output=True,text=True)
    payload = json.loads(result.stdout)
    write_corpus(payload,args.output)
    print(f"Generated {len(payload['cases'])} complete RPC warp cases")


if __name__ == "__main__":main()
