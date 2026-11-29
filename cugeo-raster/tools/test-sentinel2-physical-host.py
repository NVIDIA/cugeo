# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand isolated host-artifact controls; no raster core, CUDA or ground grids.

Pass the separately built host library and the externally supplied independent
B/C manifest. Optional refining_controls use the comparator's hashed execution,
sensitivity and explicit baseline_warp/velocity_warp records. Required
baseline_inputs/velocity_inputs each select product/calibration/dem/geoid roots
independently of reference provenance. Reports distinguish
preparation/ownership checks from numerical qualification. This component entry
point builds and acquires nothing.
"""

import argparse
import copy
import csv
import ctypes as ct
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
import xml.etree.ElementTree as ET


class Request(ct.Structure):
    _fields_ = [("band",ct.c_uint32),("granule",ct.c_size_t),("width",ct.c_size_t),("height",ct.c_size_t),
                ("offsets",ct.c_double*2),("steps",ct.c_double*2),("external_bytes",ct.c_size_t)]


class Memory(ct.Structure):
    _fields_ = [(name,ct.c_size_t) for name in ("limit_bytes","retained_bytes","peak_bytes","caller_bytes")]+[("opaque",ct.c_uint32)]


class View(ct.Structure):
    _fields_ = [("rows",ct.POINTER(ct.c_double)),("raw",ct.POINTER(ct.c_double)),("raw_count",ct.c_size_t),
                ("source_shape",ct.c_size_t*2)]


class Api(ct.Structure):
    _fields_ = [("size",ct.c_size_t),("version",ct.c_uint32)]+[(name,ct.c_void_p) for name in
        ("prepare","close","inspect","grid_prepare","grid_close","memory","device_layout","device_prepare","device_enqueue")]


class Component:
    def __init__(self, path):
        self.library = ct.CDLL(str(path.resolve(strict=True)))
        entry = self.library.cugeo_sentinel2_physical_api
        entry.argtypes,entry.restype = (ct.c_uint32,ct.c_size_t),ct.POINTER(Api)
        assert not entry(1,80) and not entry(2,ct.sizeof(Api)) and not entry(3,ct.sizeof(Api)-1), "wire guard accepted incompatible input"
        api = entry(3,ct.sizeof(Api))
        assert api and api.contents.size == ct.sizeof(Api) and api.contents.version == 3
        api = api.contents
        assert not (api.device_layout or api.device_prepare or api.device_enqueue), "host-only artifact advertises CUDA"
        self.prepare_native = ct.CFUNCTYPE(ct.c_uint32,ct.c_void_p,ct.c_size_t,ct.c_size_t,ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_size_t)(api.prepare)
        self.close = ct.CFUNCTYPE(None,ct.c_void_p)(api.close)
        self.inspect_native = ct.CFUNCTYPE(ct.c_uint32,ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.POINTER(ct.c_size_t))(api.inspect)
        self.grid_native = ct.CFUNCTYPE(ct.c_uint32,ct.c_void_p,ct.POINTER(Request),ct.POINTER(ct.c_void_p),ct.POINTER(View),ct.c_void_p,ct.c_size_t)(api.grid_prepare)
        self.grid_close = ct.CFUNCTYPE(None,ct.c_void_p)(api.grid_close)
        self.memory_native = ct.CFUNCTYPE(ct.c_uint32,ct.c_void_p,ct.c_void_p,ct.POINTER(Memory))(api.memory)

    def prepare(self, configuration, expected=0, *, budget=None):
        data = json.dumps(configuration,allow_nan=False).encode()
        owner, message = ct.c_void_p(),ct.create_string_buffer(512)
        limit = configuration.get("memory_budget_bytes",1048576) if budget is None else budget
        code = self.prepare_native(data,len(data),limit,ct.byref(owner),message,len(message))
        assert code == expected, (code,expected,message.value.decode(errors="replace"))
        assert bool(owner) == (expected == 0)
        return owner

    def memory(self, owner=None, *, grid=None):
        result=Memory()
        assert self.memory_native(owner,grid,ct.byref(result)) == 0
        return {name:getattr(result,name) for name,_ in Memory._fields_}

    def inspect(self, owner):
        count = ct.c_size_t()
        assert self.inspect_native(owner,None,0,ct.byref(count)) == 0 and count.value > 1
        short = ct.create_string_buffer(1)
        assert self.inspect_native(owner,short,1,ct.byref(count)) == 3
        output = ct.create_string_buffer(count.value)
        assert self.inspect_native(owner,output,len(output),ct.byref(count)) == 0
        return json.loads(output.value)

    def grid(self, owner, request, expected=0):
        output,view,message = ct.c_void_p(0x1234),View(),ct.create_string_buffer(512)
        view.raw_count=99
        code = self.grid_native(owner,ct.byref(request),ct.byref(output),ct.byref(view),message,len(message))
        assert code == expected,(code,expected,message.value.decode(errors="replace"))
        assert bool(output) == (expected == 0)
        if expected:
            assert not view.rows and not view.raw and view.raw_count == 0 and not any(view.source_shape)
        return output,view


def budget_controls(component, cases, directory):
    directory.mkdir(parents=True,exist_ok=False)
    results=[]
    for case in cases:
        if case["band"] != "B02" or case.get("synthetic_fixture",False):
            continue
        configuration=case["model"]
        component.prepare(dict(configuration,memory_budget_bytes=0),1)
        component.prepare(dict(configuration,memory_budget_bytes=1,product=str(directory/"missing")),8)
        component.prepare(dict(configuration,product=str(directory/"missing")),4)
        malformed=b"!not-json"*64
        output,message=ct.c_void_p(0x1234),ct.create_string_buffer(512)
        code=component.prepare_native(malformed,len(malformed),len(malformed)-1,ct.byref(output),message,len(message))
        assert code == 8,("owned configuration admission must precede JSON parsing",code)
        assert not output, "configuration refusal published an owner"
        component.prepare(configuration,1,budget=configuration["memory_budget_bytes"]+1)
        owner=component.prepare(configuration)
        a,b,c=ct.c_void_p(),ct.c_void_p(),ct.c_void_p()
        try:
            info=component.inspect(owner)
            initial=component.memory(owner)
            assert 0 < initial["retained_bytes"] <= initial["peak_bytes"] <= initial["limit_bytes"]
            assert initial["opaque"] and initial["caller_bytes"] == len(json.dumps(configuration,allow_nan=False).encode())
            metadata=Path(info["datastrip"])
            invalid=directory/(case["spacecraft"]+"-invalid.xml")
            invalid.write_bytes(b" "*(metadata.stat().st_size-1)+b"<")
            selected=dict(configuration,product=str(Path(info["granules"][case["granule"]]["metadata"]).parent),datastrip=str(invalid))
            component.prepare(dict(selected,memory_budget_bytes=invalid.stat().st_size-1),8)
            component.prepare(selected,1)
            component.prepare(dict(selected,datastrip=str(directory/"missing.xml")),4)
            request=Request(1,case["granule"],1,1,(ct.c_double*2)(*case["registration"]["offsets"]),
                (ct.c_double*2)(*case["registration"]["steps"]))
            a,va=component.grid(owner,request)
            first=component.memory(owner)
            request.height=2
            b,vb=component.grid(owner,request)
            second=component.memory(owner)
            d1=first["retained_bytes"]-initial["retained_bytes"]
            d2=second["retained_bytes"]-first["retained_bytes"]
            # A second preparation differs only by one 12-double row. Handles
            # and the detector vector have equal extents; both owners are live.
            assert d2-d1 == 12*8 and d1 >= 12*8+va.raw_count*3*8
            request.height=1
            request.external_bytes=second["limit_bytes"]-second["retained_bytes"]-(12*8+va.raw_count*3*8)+1
            component.grid(owner,request,8)
            assert component.memory(owner)["retained_bytes"] == second["retained_bytes"], "refusal leaked known storage"
            request.external_bytes=0
            c,vc=component.grid(owner,request)
            component.grid_close(c)
            c=ct.c_void_p()
            assert component.memory(owner)["retained_bytes"] == second["retained_bytes"]
            component.grid_close(a)
            a=ct.c_void_p()
            assert component.memory(owner)["retained_bytes"] == initial["retained_bytes"]+d2
            rows=ct.string_at(vb.rows,2*12*8)
            raw=ct.string_at(vb.raw,vb.raw_count*3*8)
            component.close(owner)
            owner=ct.c_void_p()
            remaining=component.memory(grid=b)
            assert 0 < remaining["retained_bytes"] < initial["retained_bytes"]+d2
            assert ct.string_at(vb.rows,len(rows)) == rows and ct.string_at(vb.raw,len(raw)) == raw
            results.append(dict(spacecraft=case["spacecraft"],model=initial,one_row_delta=d1,two_row_delta=d2,
                surviving_grid=remaining,resource_refusals=["account-before-resource-access","owned-configuration-before-json",
                    "file-buffer-before-xml","live-grid-overlap"],rollback_and_retry=True))
        finally:
            for grid in (a,b,c):
                if grid: component.grid_close(grid)
            if owner: component.close(owner)
    assert {row["spacecraft"] for row in results} == {"Sentinel-2B","Sentinel-2C"}
    return results


def compare_prepared_rays(component, manifest, control, oracle, negative):
    oracle.verify(control["reference_jar"])
    assert control["reference_jar"]["sha256"] == oracle.REFERENCE_JAR
    steps = json.loads(oracle.verify(control["reference_execution"]).read_text())
    assert steps and all(step["exit"] == 0 for step in steps)
    case = manifest["cases"][control["base_case"]]
    bands = ("B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B10","B11","B12")
    resolutions = (60,10,10,10,20,20,20,10,20,60,60,20,20)
    owner = component.prepare(case["model"])
    errors = []
    seen = set()
    try:
        facts = component.inspect(owner)
        metadata = ET.parse(facts["granules"][case["granule"]]["metadata"])
        def integer(name):
            nodes = [node for node in metadata.iter() if node.tag.rsplit("}",1)[-1] == name]
            assert len(nodes) == 1
            return int(nodes[0].text)
        first = integer("POSITION")-integer("PIXEL_ORIGIN")
        with oracle.verify(control["reference_rays"]).open() as file:
            for expected in csv.reader(file):
                if not expected or expected[0] != "RAY":
                    continue
                assert len(expected) == 19 and expected[2] == "D"+case["detector"]
                band = bands.index(expected[1])
                line,pixel = map(float,expected[4:6])
                key = expected[1],line,pixel
                assert key not in seen
                seen.add(key)
                origin = first//(resolutions[band]//10)
                request = Request(band,case["granule"],1,1,(ct.c_double*2)(pixel,line-origin-1.),(ct.c_double*2)(1.,1.))
                output,view = component.grid(owner,request)
                try:
                    assert view.raw_count == int(expected[3])
                    row = [view.rows[i] for i in range(12)]
                    anchor = max(0,min(math.floor(pixel),view.raw_count-2))
                    def direction(index):
                        vector = [sum(row[3+3*r+c]*view.raw[3*index+c] for c in range(3)) for r in range(3)]
                        length = math.sqrt(sum(value*value for value in vector))
                        return [value/length for value in vector]
                    u,v = direction(anchor),direction(anchor+1)
                    t = pixel-anchor
                    actual = [(1.-t)*a+t*b for a,b in zip(u,v)]
                    length = math.sqrt(sum(value*value for value in actual))
                    actual = [value/length for value in actual]
                    target = list(map(float,expected[10:13]))
                    length = math.sqrt(sum(value*value for value in target))
                    target = [value/length for value in target]
                    if negative and not errors:
                        target[0] += 1e-7
                    angular = math.sqrt(sum((a-b)**2 for a,b in zip(actual,target)))
                    position = math.sqrt(sum((a-float(b))**2 for a,b in zip(row[:3],expected[13:16])))
                    assert angular <= control["unit_direction_tolerance"] and position <= .001,(key,angular,position)
                    errors.append((angular,position))
                finally:
                    component.grid_close(output)
    finally:
        component.close(owner)
    assert errors, "independent prepared-state comparison contains no rows"
    return dict(rows_compared=len(errors),maximum_unit_direction_error=max(row[0] for row in errors),
                maximum_origin_distance_metres=max(row[1] for row in errors),ground_nodes_compared=0)


def refining_presence_controls(component, manifest, control, oracle, directory, selected=None):
    directory.mkdir(parents=True,exist_ok=False)
    case=manifest["cases"][control["base_case"]]
    owner=component.prepare(case["model"])
    try:
        info=component.inspect(owner)
    finally:
        component.close(owner)
    source=Path(info["datastrip"])
    original=source.read_bytes()
    tag=rb"(?:[A-Za-z_][\w.-]*:)?Spacecraft_Position"
    pattern=rb"<(?P<name>"+tag+rb")\s*(?:/>|>\s*</(?P=name)\s*>)"
    match=re.search(pattern,original)
    assert match and len(re.findall(pattern,original)) == 1
    name=match["name"]
    prefix=name.rsplit(b":",1)[0]+b":" if b":" in name else b""
    def position(axes):
        fields=b"".join(b"<"+prefix+axis+b"><"+prefix+b"DEGREE>0</"+prefix+b"DEGREE><"+
            prefix+b"COEFFICIENTS>"+value+b"</"+prefix+b"COEFFICIENTS></"+prefix+axis+b">" for axis,value in axes)
        return b"<"+name+b">"+fields+b"</"+name+b">"
    full=position([(b"X",b"1"),(b"Y",b"2"),(b"Z",b"3")])
    partial=position([(b"X",b"1")])
    close=re.search(rb"</(?P<name>"+prefix+rb"Refined_Corrections_List)\s*>",original)
    assert close
    correction=prefix+b"Refined_Corrections"
    variants=(("partial",partial,None),("full_then_partial",full,partial),
              ("full_then_empty",full,b"<"+name+b"/>"))
    selected_variants=[v for v in variants if selected is None or v[0]==selected]
    assert selected_variants
    results=[]
    for label,first,later in selected_variants:
        changed=original[:match.start()]+first+original[match.end():]
        if later is not None:
            end=re.search(rb"</"+close["name"]+rb"\s*>",changed)
            appended=b"<"+correction+b">"+later+b"</"+correction+b">"
            changed=changed[:end.start()]+appended+changed[end.start():]
        path=directory/(label+".xml")
        path.write_bytes(changed)
        variant_manifest=copy.deepcopy(manifest)
        variant_manifest["cases"][control["base_case"]]["model"].update(
            product=str(Path(info["granules"][case["granule"]]["metadata"]).parent),datastrip=str(path))
        # Pinned Sen2VM skips partial XYZ and clears on later present-empty.
        # The unchanged independent C ray packet is therefore the oracle.
        result=compare_prepared_rays(component,variant_manifest,control,oracle,False)
        assert path.read_bytes()==changed
        results.append(dict(control=label,synthetic_fixture=True,input_sha256=hashlib.sha256(changed).hexdigest(),comparison=result))
    assert [result["control"] for result in results]==[variant[0] for variant in selected_variants]
    assert source.read_bytes()==original
    return results


def run(library, manifest, negative=False, ray_control=None, negative_ray=False, budget_directory=None, stale_libraries=(), presence_directory=None, presence_control=None):
    path = Path(__file__).with_name("qualify-sentinel2-physical.py")
    spec = importlib.util.spec_from_file_location("physical_expected_inputs",path)
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)
    manifest = copy.deepcopy(oracle.resolve_manifest(manifest))
    cases = list(manifest["cases"])
    assert {case["spacecraft"] for case in cases} >= {"Sentinel-2B","Sentinel-2C"}
    if manifest.get("refining_controls"):
        for control in oracle.refining_controls(manifest):
            cases.extend(control[name] for name in ("baseline","velocity"))
    if negative:
        cases[0]["spacecraft"] = "wrong independent metadata expectation"
    verified = {}
    for case in cases:
        assert case["resources"]
        for record in case["resources"]:
            key = (record["path"],record["sha256"])
            if key not in verified:
                verified[key] = oracle.verify(record)
    before = set(Path("/proc/self/maps").read_text().splitlines())
    component = Component(library)
    stale=[]
    for path in stale_libraries:
        omitted=ct.CDLL(str(path.resolve(strict=True))).cugeo_sentinel2_physical_api
        omitted.argtypes,omitted.restype=(ct.c_uint32,ct.c_size_t),ct.POINTER(Api)
        assert not omitted(3,ct.sizeof(Api)), "stale host artifact accepted current wire contract"
        with path.open("rb") as file:
            stale.append(dict(path=str(path),sha256=hashlib.file_digest(file,"sha256").hexdigest()))
    results = []
    bands = ("B01","B02","B03","B04","B05","B06","B07","B08","B8A","B09","B10","B11","B12")
    for case in cases:
        owner,output = component.prepare(case["model"]),ct.c_void_p()
        try:
            facts = component.inspect(owner)
            assert facts["spacecraft"] == case["spacecraft"]
            assert facts["kind"] == "sentinel2_physical" and facts["host_state_preparation"]
            assert facts["horizontal_crs"] == "EPSG:4326" and facts["height_units"] == "metre"
            assert facts["absolute_realization"] is None and facts["coordinate_epoch"] is None
            assert facts["granules"][case["granule"]]["detector"] == case["detector"]
            known = {Path(record["path"]).resolve() for record in case["resources"]}
            assert facts["calibration"] and all(Path(item).resolve() in known for item in facts["calibration"])
            request = Request(bands.index(case["band"]),case["granule"],2,2,
                (ct.c_double*2)(*case["registration"]["offsets"]),(ct.c_double*2)(*case["registration"]["steps"]))
            mutations = ("band","granule","width","step","nonfinite","coverage")
            for mutation in mutations:
                bad = Request.from_buffer_copy(request)
                if mutation == "band": bad.band = len(bands)
                elif mutation == "granule": bad.granule = ct.c_size_t(-1).value
                elif mutation == "width": bad.width = 0
                elif mutation == "step": bad.steps[0] = 0
                elif mutation == "nonfinite": bad.offsets[0] = float("nan")
                else: bad.offsets[1] = 1e12
                component.grid(owner,bad,1)
            output,view = component.grid(owner,request)
            assert view.rows and view.raw and view.raw_count > 1 and all(view.source_shape)
            rows = ct.string_at(view.rows,request.height*12*8)
            raw = ct.string_at(view.raw,view.raw_count*3*8)
            assert all(math.isfinite(value) for value in ct.cast(view.rows,ct.POINTER(ct.c_double*(request.height*12))).contents)
            component.close(owner)
            owner = ct.c_void_p()
            assert ct.string_at(view.rows,len(rows)) == rows and ct.string_at(view.raw,len(raw)) == raw, "prepared fields changed after model close"
            results.append(dict(spacecraft=case["spacecraft"],band=case["band"],detector=case["detector"],
                synthetic_fixture=case.get("synthetic_fixture",False),prepared_rows=request.height,
                invalid_request_controls=len(mutations),ownership_bytes_compared=len(rows)+len(raw)))
        finally:
            if output: component.grid_close(output)
            if owner: component.close(owner)
    for configuration,expected in (({},1),({"unknown":True},1)):
        component.prepare(configuration,expected)
    missing = dict(cases[0]["model"],calibration=str(Path(cases[0]["model"]["calibration"])/"missing-control"))
    component.prepare(missing,4)
    mixed = dict(cases[0]["model"],calibration=next(case["model"]["calibration"] for case in cases
        if case["spacecraft"] != cases[0]["spacecraft"]))
    component.prepare(mixed,4)
    rays = None if ray_control is None else compare_prepared_rays(component,manifest,ray_control,oracle,negative_ray)
    budgets=None if budget_directory is None else budget_controls(component,cases,budget_directory)
    presence=None if presence_directory is None else refining_presence_controls(component,manifest,ray_control,oracle,presence_directory,presence_control)
    for key,path in verified.items():
        oracle.verify(dict(path=str(path),sha256=key[1]))
    assert results
    loaded = set(Path("/proc/self/maps").read_text().splitlines())-before
    assert not any(name in line for line in loaded for name in ("libcugeo_raster.so","libcugeo_proj.so","libcudart.so","libcuda.so"))
    with library.open("rb") as file:
        library_hash = hashlib.file_digest(file,"sha256").hexdigest()
    return dict(scope="isolated host preparation and ownership only",library_sha256=library_hash,
        interface_version=3,table_bytes=ct.sizeof(Api),request_bytes=ct.sizeof(Request),view_bytes=ct.sizeof(View),
        stale_artifacts_rejected=stale,
        cases=results,case_count=len(results),prepared_rows=sum(result["prepared_rows"] for result in results),prepared_state_comparison=rays,
        budget_controls=budgets,
        refining_presence_controls=presence,
        device_entries_absent=True,core_and_cuda_not_loaded=True,native_ground_nodes_compared=0,numerical_qualification=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library",type=Path)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--negative-spacecraft",action="store_true")
    parser.add_argument("--ray-control",type=Path)
    parser.add_argument("--negative-ray",action="store_true")
    parser.add_argument("--budget-evidence",type=Path)
    parser.add_argument("--stale-library",type=Path,action="append",default=[])
    parser.add_argument("--refining-presence-evidence",type=Path)
    parser.add_argument("--presence-control",choices=("partial","full_then_partial","full_then_empty"))
    options = parser.parse_args()
    if not options.library.is_file():
        print("SKIP isolated host physical artifact is unavailable")
        raise SystemExit(77)
    if options.negative_ray and options.ray_control is None:
        parser.error("--negative-ray requires --ray-control")
    if options.refining_presence_evidence and options.ray_control is None:
        parser.error("--refining-presence-evidence requires --ray-control")
    print(json.dumps(run(options.library,json.loads(options.manifest.read_text()),options.negative_spacecraft,
        None if options.ray_control is None else json.loads(options.ray_control.read_text()),options.negative_ray,options.budget_evidence,options.stale_library,options.refining_presence_evidence,options.presence_control),indent=2))
