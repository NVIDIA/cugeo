# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand fresh native nodes versus frozen Python control at 1 mm ECEF."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from osgeo import osr


def load(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--negative',choices=('height','registration','missing'))
    a=p.parse_args()
    run,control=load(a.native/'PHYSICAL-RUN.json'),load(a.control/'CONTROL.json')
    assert run['passed'] and run['all_nodes_fresh'] and control['complete'] and control['all_nodes_fresh']
    jobs=run['jobs'][:-1] if a.negative=='missing' else run['jobs']
    keys=[(j['case'],j['band']) for j in jobs]
    expected={(j['case'],j['band']):j for j in control['jobs']}
    assert keys and len(keys)==len(set(keys)) and len(expected)==len(control['jobs']) and set(keys)==set(expected)
    source=osr.SpatialReference();source.ImportFromEPSG(4979);source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target=osr.SpatialReference();target.ImportFromEPSG(4978);target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform=osr.CoordinateTransformation(source,target)
    records=[]
    for i,job in enumerate(jobs):
        independent=expected[(job['case'],job['band'])]
        assert sha(independent['path'])==independent['sha256']
        reference=np.load(independent['path'],allow_pickle=False)
        actual=np.stack([np.load(Path(job['directory'])/(n+'.npy'),allow_pickle=False) for n in ('longitude','latitude','height')])
        registration=job['packet']['registration_original'].copy()
        if a.negative=='height' and i==0:actual[2,0,0]+=1.
        if a.negative=='registration' and i==0:registration[1]+=registration[3]
        assert registration==independent['registration'], 'frozen control registration differs'
        assert actual.shape==reference.shape and actual.dtype==reference.dtype==np.float64
        assert np.isfinite(actual).all() and np.isfinite(reference).all() and actual[0].size==job['nodes']==independent['nodes']
        axyz=np.asarray(transform.TransformPoints(actual.reshape(3,-1).T))
        rxyz=np.asarray(transform.TransformPoints(reference.reshape(3,-1).T))
        errors=np.linalg.norm(axyz-rxyz,axis=1)
        assert errors.size==actual[0].size and np.isfinite(errors).all() and np.all(errors<=.001), (job['case'],job['band'],float(errors.max()))
        records.append(dict(case=job['case'],band=job['band'],nodes=errors.size,maximum_ecef_m=float(errors.max())))
    report=dict(passed=True,complete=True,descriptors=len(records),nodes=sum(r['nodes'] for r in records),maximum_ecef_m=max(r['maximum_ecef_m'] for r in records),gate_m=.001,jobs=records)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='jobs'},indent=2))


if __name__=='__main__':main()
