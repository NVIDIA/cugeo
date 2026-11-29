# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate merge-tier corrected RPC coordinates/pixels from exact input equations.

No product, reference RPC model or floating polynomial evaluator supplies expectations.
Run through the raster uv project; --check recomputes every expected payload.
"""

import argparse
from fractions import Fraction as F
import hashlib
import json
import math
import os
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1]/"tests/data/rpc_corrections.json"
POWERS = ((0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),
          (2,0,0),(0,2,0),(0,0,2),(1,1,1),(3,0,0),(1,2,0),(1,0,2),
          (2,1,0),(0,3,0),(0,1,2),(2,0,1),(0,2,1),(0,0,3))


def model():
    v = [F(0)]*92
    v[:12] = list(map(F,(-1,-1,12,12,20,10,100,6,6,F(1,4),F(1,4),40)))
    for i in range(20):
        v[12+i] = F((i%5)-2,4096)
        v[52+i] = F((i%7)-3,4096)
        v[32+i] = F((i%3)-1,8192)
        v[72+i] = F((i%5)-2,8192)
    v[14],v[53],v[32],v[72] = F(1),F(1),F(1),F(1)
    v[15],v[55] = F(1,8),F(-1,16)
    return v


def image(v, xyz, correction):
    l,p,h = ((xyz[0]-v[5])/v[10],(xyz[1]-v[4])/v[9],(xyz[2]-v[6])/v[11])
    def polynomial(start):
        return sum((v[start+i]*l**a*p**b*h**c for i,(a,b,c) in enumerate(POWERS)),F(0))
    line = v[2]+v[7]*polynomial(12)/polynomial(32)
    sample = v[3]+v[8]*polynomial(52)/polynomial(72)
    a0,a1,a2,b0,b1,b2 = correction
    return b0+b1*line+b2*sample+F(1,2),a0+a1*line+a2*sample+F(1,2)


def inverse_cases():
    matrices = [(1.,0.,0.,1.),(1.,1.,1.,1.),(0.,0.,0.,0.),(1.,0.,0.,1e-15),
                (1e308,0.,0.,1e308),(1e-308,0.,0.,1e-308),(1e308,1e-308,1e308,2e-308),
                (1e308,1e308,1e-308,2e-308),(1.,1.+2**-52,1.+2**-52,1.+2**-51),
                (1e-320,0.,0.,1.),(0.,2.,-3.,0.)]
    results=[]
    for values in matrices:
        a,b,c,d=map(F,values);det=a*d-b*c
        expected=None
        if det:
            try:
                candidate=list(map(float,(d/det,-b/det,-c/det,a/det)))
                if all(map(math.isfinite,candidate)): expected=candidate
            except OverflowError: pass
        results.append({"parameters":[0.,values[0],values[1],0.,values[2],values[3]],"expected":expected})
    return results


def payload():
    v = model()
    corrections = ((0,1,0,0,0,1),(F(1,4),F(5,4),F(1,8),F(-1,2),F(-1,4),F(3,4)),
                   (24,-1,F(1,4),F(1,2),F(1,8),1),(1,F(1,16),F(1,32),2,-2,4),
                   (3,1,2,5,2,4),(0,1,0,-18,0,1))
    points = [(F(10)+F(i,16),F(20)+F(j,16),F(100)+10*k)
              for i,j,k in ((0,0,0),(-3,1,2),(2,-2,-1),(1,3,3),(-4,-3,1),(6,4,-2),(-1,-1,4),(0,0,0))]
    cases = []
    width,height = 9,7
    source = [[1000*r+c+1 for c in range(32)] for r in range(32)]
    for r,c in ((12,12),(10,8),(15,13),(9,7)):
        source[r][c] = 0
    transform = (F(39,4),F(1,16),0,F(79,4),0,F(1,16))
    dem_transform = (F(19,2),F(1,16),0,F(39,2),0,F(1,16))
    # Every DEM node and destination sample lies on this independently declared plane.
    terrain = [[100+2*(F(19,2)+(c+F(1,2))/16-10)-3*(F(39,2)+(r+F(1,2))/16-20)
                for c in range(25)] for r in range(25)]
    for correction in corrections:
        correction = tuple(map(F,correction))
        expected = [image(v,p,correction) for p in points]
        coordinates,pixels,status = [],[],[]
        for r in range(height):
            row_xy,row_pixels,row_status = [],[],[]
            for c in range(width):
                x=transform[0]+transform[1]*(c+F(1,2));y=transform[3]+transform[5]*(r+F(1,2))
                z=100+2*(x-10)-3*(y-20)
                col,line=image(v,(x,y,z),correction)
                sc,sr=col.numerator//col.denominator,line.numerator//line.denominator
                value=source[sr][sc] if 0 <= sr < 32 and 0 <= sc < 32 else None
                row_xy.append([float(col),float(line)])
                row_status.append(1 if value is None else 2 if value == 0 else 0)
                row_pixels.append(65535 if value is None or value == 0 else value)
            coordinates.append(row_xy);pixels.append(row_pixels);status.append(row_status)
        cases.append({"correction":list(map(float,correction)),"inverse":correction[1]*correction[5] != correction[2]*correction[4],
                      "expected": [list(map(float,p)) for p in expected],
                      "exact_expected": [[str(x),str(y)] for x,y in expected],
                      "coordinates":coordinates,"pixels":pixels,"status":status})
    scalar_names=("ERR_BIAS","ERR_RAND","LINE_OFF","SAMP_OFF","LAT_OFF","LONG_OFF","HEIGHT_OFF","LINE_SCALE","SAMP_SCALE","LAT_SCALE","LONG_SCALE","HEIGHT_SCALE")
    metadata={key:str(float(value)) for key,value in zip(scalar_names,v)}
    for start,key in ((12,"LINE_NUM_COEFF"),(32,"LINE_DEN_COEFF"),(52,"SAMP_NUM_COEFF"),(72,"SAMP_DEN_COEFF")):
        metadata[key]=" ".join(str(float(x)) for x in v[start:start+20])
    return {"metadata":metadata,"linear_inverses":inverse_cases(),"values":list(map(float,v)),"points":[list(map(float,p)) for p in points],"cases":cases,
            "source":source,"dem":[list(map(float,row)) for row in terrain],"shape":[height,width],
            "transform":list(map(float,transform)),"dem_transform":list(map(float,dem_transform)),
            "forward_tolerance_pixels":1e-10,"inverse_tolerance_degrees":1e-9}


def manifest(path):
    def file(p):
        return {"path":os.path.relpath(p,path.parent),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
    source=file(Path(__file__).resolve());artifact=file(path)
    fixture={"id":"rpc.corrections","artifact":artifact,
        "source":{"id":"exact-corrected-rpc-inputs","file":source,
            "provenance":{"kind":"first-party","origin":"scripts/generate_rpc_corrections.py",
                "revision":source["sha256"],"retrieved_on":"2026-11-20",
                "description":"Exact rational sensor/correction equations, analytic DEM and nearest pixels."},
            "license":{"name":"Apache-2.0","url":"https://www.apache.org/licenses/LICENSE-2.0",
                "record":file(OUTPUT.parents[2]/"LICENSE"),"redistribution":"allowed","required_notice":None}},
        "recipe":{"kind":"generation","id":"rpc-corrections","version":"1.0.0","seed":0,
            "tool":{"name":"Python Fraction","version":"3.11+"},
            "command":["uv","run","python","scripts/generate_rpc_corrections.py"],
            "options":{"arithmetic":"exact rational","generator_sha256":source["sha256"]},"inputs":[source]},
        "structure":{"format_family":"rpc-geometry","container":"json","width":9,"height":7,"components":2,
            "dtype":"float64","sample_bits":64,"byte_order":"json-numbers","interleave":"case-vectors",
            "organization":"analytic-oracle","block":None,"compression":"uncompressed","predictor":"none",
            "levels":1,"source_window":None,"metadata":{"scope":"corrected-points-and-pixels"}},
        "oracle":{"producer":{"name":"Python Fraction","version":"3.11+"},
            "driver":{"required":"exact-equations","observed":"exact-equations"},"options":{},
            "pixels":artifact,"status":artifact,"expected_error":None},
        "expectation":{"support_classification":"qualified-candidate","outcome":"success",
            "failure_phase":None,"destination_mutation":"expected-output"}}
    return {"$schema":"https://curaster.local/schemas/fixture-oracle-manifest-v1.json",
            "manifest_type":"curaster-fixture-oracle-manifest","schema_version":1,"fixtures":[fixture]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--output",type=Path,default=OUTPUT)
    args=parser.parse_args()
    data=payload()
    raw=json.dumps(data,sort_keys=True,separators=(",",":")).encode()
    document={"oracle":"independent exact Fraction RPC00B and image-plane equations; nearest exact floor",
              "payload_sha256":hashlib.sha256(raw).hexdigest(),"payload":data}
    text=json.dumps(document,indent=2,sort_keys=True)+"\n"
    if args.check:
        if args.output.read_text() != text: raise SystemExit("corrected RPC fixture differs from independent equations")
        if not data["cases"] or not data["points"]: raise SystemExit("empty correction oracle")
        from fixture_manifest import verify_manifest
        manifest_path=args.output.with_name("rpc_corrections_manifest.json")
        if json.loads(manifest_path.read_text()) != manifest(args.output): raise SystemExit("correction manifest mismatch")
        verify_manifest(manifest_path,repository_root=OUTPUT.parents[2])
        print("corrected RPC full equations/payload verified")
    else:
        args.output.write_text(text)
        args.output.with_name("rpc_corrections_manifest.json").write_text(json.dumps(manifest(args.output),indent=2)+"\n")


if __name__ == "__main__":main()
