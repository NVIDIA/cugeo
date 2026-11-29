# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand independent physical-node and complete raster qualification.

GDAL/OSR and retained Sen2VM and reference outputs are oracles only. This program runs
after the raw-input implementation and cannot supply runtime geometry or pixels.
"""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from osgeo import gdal,osr
import full


def load(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--references',type=Path,required=True)
    p.add_argument('--geometry-only',action='store_true')
    p.add_argument('--negative',choices=['row','height','coverage','empty','downstream'])
    a=p.parse_args()
    gdal.UseExceptions()
    run=load(a.output/'PHYSICAL-RUN.json')
    if run.get('execution')=='shared_context' and not a.geometry_only:
        bridge=run['bridge']
        assert run['physical_pid']==run['raster_pid']==run['native']['pid']
        assert bridge['context']==bridge['completion']['context']==run['native']['context']
        assert bridge['completion']['stream']==run['native']['stream']
        assert bridge['completion']['jobs']==len(run['jobs'])==len(bridge['downstream_digests'])
        assert bridge['downstream_d2h_bytes']==48*len(run['jobs'])
        if a.negative=='downstream':bridge['downstream_digests'][0][0]^=1
    manifest=load(a.references)
    assert manifest['ready'] and not manifest['pending_descriptors']
    cases={c['id']:c for c in manifest['cases']}
    source=osr.SpatialReference();source.ImportFromEPSG(4979);source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target=osr.SpatialReference();target.ImportFromEPSG(4978);target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform=osr.CoordinateTransformation(source,target)
    def ecef(values):
        return np.array(transform.TransformPoints(values.reshape(3,-1).T))
    records=[]
    jobs=run['jobs'] if a.negative != 'empty' else []
    assert jobs
    for job in jobs:
        directory=Path(job['directory'])
        values=np.stack([np.load(directory/(name+'.npy')) for name in ('longitude','latitude','height')])
        if a.negative=='height':values[2,0,0]+=1.
        entry=cases[job['case']]['bands'][job['band']]
        assert entry['ready'] and entry['geometry_qualified'] and job['all_nodes_fresh']
        assert full.sha(entry['grid_npz'])==entry['grid_npz_sha256']
        grid=np.load(entry['grid_npz'])
        reference_values={'reference':grid['values'],
                          'sen2vm':gdal.Open(entry['geolocation_grids']['sen2vm']).ReadAsArray()}
        registration=job['packet']['registration_original'].copy()
        if a.negative=='row':registration[1]+=registration[3]
        if a.negative=='coverage':registration[1]=1.
        assert all(registration[i]==grid[name].item() for i,name in enumerate(('pixel_offset','line_offset','pixel_step','line_step')))
        assert job['packet']['pixel_center']==bool(grid['pixel_center'])
        assert values.shape[0]==3 and min(values.shape[1:])>=2 and np.isfinite(values).all() and values[0].size==job['nodes']
        h,w=job['packet']['destination']['source_shape'];rows,cols=values.shape[1:];x,y,sx,sy=registration
        assert x<=0 and y<=0 and x+cols*sx>=w and y+rows*sy>=h and sx==sy==256.
        geometry={}
        for engine,ref in reference_values.items():
            assert values.shape==ref.shape and np.isfinite(ref).all()
            errors=np.linalg.norm(ecef(values)-ecef(ref),axis=1)
            assert errors.size==rows*cols and (errors<=.001).all(),(job['case'],job['band'],engine,'physical node ECEF',float(errors.max()))
            geometry[engine]={'nodes':errors.size,'maximum_ecef_m':float(errors.max()),'predeclared_gate_m':.001}
        image=None
        if not a.geometry_only:
            out=a.output/'epoch-0'/f"job-{job['index']:03}"
            shutil.copy2(directory/'packet.json',out/'packet.json')
            native=load(out/'native-run.json')
            assert native['session_pid']==run['raster_pid'] and native['session_context']==run['native']['context']
            assert sum(native['inverse_status_counts'])==job['packet']['destination']['width']*job['packet']['destination']['height']
            assert all(native['inverse_status_counts'][i]==0 for i in (2,3,4,5,6))
            if run.get('execution') in ('shared_context', 'callable'):
                sums=[]
                for mode in ('nearest','bilinear'):
                    pixels=np.load(out/(mode+'.npy'),mmap_mode='r')
                    status=np.load(out/(mode+'-status.npy'),mmap_mode='r')
                    bits=np.load(out/(mode+'-validity.npy'),mmap_mode='r')
                    sums.extend((int(np.sum(pixels.view(np.uint32),dtype=np.uint64)),
                                 int(np.sum(status,dtype=np.uint64)),
                                 int(np.sum(np.unpackbits(bits,bitorder='little')[:pixels.size],dtype=np.uint64))))
                assert sums==run['bridge']['downstream_digests'][job['index']],'downstream GPU consumer/export mismatch'
            full.write(out,job['packet']['destination'])
            for engine in ('reference','sen2vm'):
                for mode in ('near','bilinear'):
                    expected=entry['outputs'][engine][mode]
                    assert full.sha(expected['path'])==expected['sha256']
                    assert full.sha(Path(cases[job['case']]['case'])/engine/f"{job['band']}-{mode}.tif")==expected['sha256']
            image=full.compare(Path(cases[job['case']]['case']),job['band'],out,job['packet']['destination'])
            assert image['complete'] and image['passed']
            if (out/'source-decoded.npy').exists():
                actual=np.load(out/'source-decoded.npy',mmap_mode='r')
                reference=gdal.Open(job['source']).ReadAsArray().astype(np.float32)
                assert np.array_equal(actual,reference),'full native decoded source differs'
            assert full.sha(job['source'])==job['packet']['source_sha256']
        records.append(dict(case=job['case'],band=job['band'],index=job['index'],geometry=geometry,image=image))
        full.save(a.output/'PHYSICAL-CHECK-PROGRESS.json',dict(jobs=records,passed=True,complete=False))
        print(job['case'],job['band'],'all node and pixel comparisons pass',flush=True)
    assert len(records)==len(run['jobs'])
    full.save(a.output/'PHYSICAL-CHECK.json',dict(passed=True,complete=True,jobs=records,
        physical_nodes=sum(j['nodes'] for j in jobs),single_native_raster_invocation=not a.geometry_only and run.get('execution')!='callable',
        callable_warp_calls=len(jobs) if not a.geometry_only and run.get('execution')=='callable' else 0,
        maximum_ecef_m=max(g['maximum_ecef_m'] for r in records for g in r['geometry'].values()),
        reference_pixel_comparisons=sum(r['pixels'] for j in records if j['image'] for r in j['image']['records']),
        maximum_bilinear_dn=max((r['maximum_difference_dn'] for j in records if j['image'] for r in j['image']['records'] if r['filter']=='bilinear'),default=None),
        predeclared_geometry_gate_m=.001,predeclared_bilinear_gate_dn=.01))


if __name__=='__main__':main()
