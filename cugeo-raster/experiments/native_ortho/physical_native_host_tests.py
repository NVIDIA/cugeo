# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand native metadata/planning controls against frozen host arrays.

No CUDA library initialization or device work is required. Labels and
registration are exact. Position tolerance is 1 micrometre, matrix 1e-12,
raw directions 1e-15, region 1e-10 degrees and tangent 1e-12; the independent
end-to-end oracle separately enforces the 1 mm ECEF result contract.
"""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import numpy as np
from physical.native import Native, Error


class HostView(C.Structure):
    _fields_=[('rows',C.POINTER(C.c_double)),('row_count',C.c_size_t),
        ('raw',C.POINTER(C.c_double)),('raw_count',C.c_size_t),('pixels',C.POINTER(C.c_double)),('column_count',C.c_size_t),
        ('sensor_lines',C.POINTER(C.c_double)),('label_columns',C.POINTER(C.c_double)),('label_column_count',C.c_size_t),
        ('label_lines',C.POINTER(C.c_double)),('label_line_count',C.c_size_t),
        *[(n,C.c_double) for n in ('west','south','east','north','tangent_margin')]]


def calibration_payloads(case, bands):
    files=sorted(Path(case['gipp']).rglob('*.DBL'))
    def payload(kind, band=None):
        matches=[p for p in files if kind in p.name and (band is None or p.stem.endswith('_'+band))]
        assert len(matches)==1,(kind,band,matches)
        return matches[0]
    fixed=[payload('GIP_BLINDP'),payload('GIP_SPAMOD')]
    views=[payload('GIP_VIEDIR',band) for band in bands]
    return fixed,views


def viewing_errors(native, cases, output):
    case=next(c for c in cases if 'B03' in c['bands'])
    fixed,views=calibration_payloads(case,('B03',))
    view=views[0];original=view.read_text()
    count=re.compile(r'(<NB_OF_PIXELS>)(\d+)(</NB_OF_PIXELS>)')
    version=re.compile(r'(<VERSION_NUMBER>)([^<]+)(</VERSION_NUMBER>)')
    assert count.search(original) and int(count.search(original)[2])>0 and version.search(original)
    oversized=count.sub(lambda m:m[1]+str(int(m[2])-1)+m[3],original,count=1)
    probes=[('wrong-version',version.sub(r'\g<1>99999\g<3>',original,count=1),1),
        ('unsupported-extra-pixel',oversized,2),
        ('version-and-unsupported-data',version.sub(r'\g<1>99999\g<3>',oversized,count=1),1)]
    checked=[]
    with tempfile.TemporaryDirectory(prefix='viewing-errors-',dir=output.parent) as folder:
        root=Path(folder)
        for source in fixed:
            (root/source.name).symlink_to(source.resolve())
        for label,content,status in probes:
            (root/view.name).write_text(content)
            owner=C.c_void_p()
            config=dict(product=case['granule'],datastrip=case['datastrip'],gipp=str(root),dem=case['dem'],
                geoid=case['geoid'],steps=[256.,256.,256.],auto_gipp_selection=True,use_refining=True,
                deactivate_ins_raw_shift=False,max_samples_per_chunk=65536)
            native.json_call('open',config,after=(C.byref(owner),))
            try:
                detector=native.describe(owner)['product']['granules'][0]['detector']
                try:
                    native.json_call('plan',dict(bands=['B03'],detectors=[detector]),owner)
                except Exception as error:
                    assert getattr(error,'status',None)==status,(label,getattr(error,'status',None),status,str(error))
                    if status==1:
                        assert str(root/view.name) in str(error),(label,str(error))
                    checked.append(dict(case=label,status=status,diagnostic=str(error)))
                else:
                    raise AssertionError((label,'expected calibration refusal'))
            finally:
                native.call('close',C.byref(owner))
                assert not owner.value
    assert checked and checked[0]['diagnostic']==checked[-1]['diagnostic']
    return dict(passed=True,checks=checked,tier='on-demand existing GIPP refusal class and version precedence')


def viewing_paths(native, cases, expected, output):
    case=next(c for c in cases if {'B02','B03'}<=set(c['bands']))
    fixed,views=calibration_payloads(case,('B02','B03'))
    checked=[]
    with tempfile.TemporaryDirectory(prefix='viewing-paths-',dir=output.parent) as folder:
        for mode in ('B03-parent','B03-archive'):
            root=Path(folder)/('B03-parent' if mode=='B03-parent' else 'archive')
            root.mkdir()
            for source in fixed:
                (root/source.name).symlink_to(source.resolve())
            if mode=='B03-parent':
                for source in views:
                    (root/source.name).symlink_to(source.resolve())
            else:
                with tarfile.open(root/(views[1].stem+'.TGZ'),'w:gz') as archive:
                    for source in views:
                        archive.add(source,arcname=source.name)
            owner=C.c_void_p()
            config=dict(product=case['granule'],datastrip=case['datastrip'],gipp=str(root),dem=case['dem'],
                geoid=case['geoid'],steps=[256.,256.,256.],auto_gipp_selection=True,use_refining=True,
                deactivate_ins_raw_shift=False,max_samples_per_chunk=65536)
            native.json_call('open',config,after=(C.byref(owner),))
            try:
                detector=native.describe(owner)['product']['granules'][0]['detector']
                native.json_call('plan',dict(bands=['B02','B03'],detectors=[detector]),owner)
                for band in ('B02','B03'):
                    view=HostView();native.call('host_view',owner,band.encode(),detector.encode(),C.byref(view))
                    actual=np.ctypeslib.as_array(view.raw,shape=(view.raw_count*3,)).reshape(-1,3)
                    info=expected[(case['id'],band)]['arrays']['raw_directions']
                    reference=np.load(info['path'],allow_pickle=False)
                    assert hashlib.sha256(reference.tobytes()).hexdigest()==info['values_sha256']
                    assert actual.shape==tuple(info['shape']) and np.isfinite(actual).all()
                    error=float(np.max(np.abs(actual-reference)))
                    assert error<=1e-15,(mode,band,error)
                    checked.append(dict(mode=mode,band=band,raw_directions=view.raw_count,max_error=error,
                        reference_sha256=info['values_sha256']))
            finally:
                native.call('close',C.byref(owner))
                assert not owner.value
    assert checked
    return dict(passed=True,checks=checked,tier='on-demand native viewing calibration selection')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--negative',action='store_true')
    p.add_argument('--viewing-paths',action='store_true',help='Check B02/B03 selection with misleading parent and archive paths')
    p.add_argument('--viewing-errors',action='store_true',help='Check retained unsupported data and version-before-data errors')
    a=p.parse_args()
    control=json.loads(a.control.read_text())
    cases=json.loads(a.workload.read_text())['cases']
    provenance = hashlib.sha256(control['source_commit'].encode('ascii')).hexdigest()
    assert cases and provenance == '1ad9b7073c35829070e608770fbd5de9b19e28bad26d5e58dc09eda042048c4d'
    native=Native(a.library)
    f=native.lib.cugeo_local_physical_host_view
    f.argtypes=[C.c_void_p,C.c_char_p,C.c_char_p,C.POINTER(HostView),C.POINTER(Error)]
    f.restype=C.c_int32
    expected={(r['case'],r['band']):r for r in control['records']}
    assert expected and len(expected)==len(control['records'])
    if a.viewing_errors:
        report=viewing_errors(native,cases,a.output)
        a.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
        return
    if a.viewing_paths:
        report=viewing_paths(native,cases,expected,a.output)
        a.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))
        return
    checked=[]
    maxima=dict(position_m=0.,matrix=0.,raw=0.,region_degrees=0.,tangent=0.)
    for case in cases:
        names=list(case['bands'])
        owner=C.c_void_p()
        config=dict(product=case['granule'],datastrip=case['datastrip'],gipp=case['gipp'],dem=case['dem'],geoid=case['geoid'],steps=[256.,256.,256.],auto_gipp_selection=True,use_refining=True,deactivate_ins_raw_shift=False,max_samples_per_chunk=65536)
        native.json_call('open',config,after=(C.byref(owner),))
        try:
            product=native.describe(owner)['product']
            detector=product['granules'][0]['detector']
            native.json_call('plan',dict(bands=names,detectors=[detector]),owner)
            descriptors={(d['band'],d['detector']):d for d in native.describe(owner)['plans']}
            for name in names:
                key=(case['id'],name);record=expected[key];descriptor=descriptors[(name,detector)]
                view=HostView();native.call('host_view',owner,name.encode(),detector.encode(),C.byref(view))
                arrays=dict(rows=np.ctypeslib.as_array(view.rows,shape=(view.row_count*12,)).reshape(-1,12).copy(),
                    raw_directions=np.ctypeslib.as_array(view.raw,shape=(view.raw_count*3,)).reshape(-1,3).copy(),
                    pixels=np.ctypeslib.as_array(view.pixels,shape=(view.column_count,)).copy(),
                    sensor_lines=np.ctypeslib.as_array(view.sensor_lines,shape=(view.row_count,)).copy(),
                    label_columns=np.ctypeslib.as_array(view.label_columns,shape=(view.label_column_count,)).copy(),
                    label_lines=np.ctypeslib.as_array(view.label_lines,shape=(view.label_line_count,)).copy())
                if a.negative and not checked:arrays['rows'][0,0]+=1.
                for field in ('first_row','last_row','pixel_offset','line_offset','step'):
                    assert descriptor[field]==record[field], (key,field)
                for field,actual in arrays.items():
                    info=record['arrays'][field];reference=np.load(info['path'],allow_pickle=False)
                    assert hashlib.sha256(reference.tobytes()).hexdigest()==info['values_sha256']
                    assert actual.shape==tuple(info['shape']) and actual.dtype==np.float64 and np.isfinite(actual).all()
                    if field=='rows':
                        position=float(np.max(np.abs(actual[:,:3]-reference[:,:3])))
                        matrix=float(np.max(np.abs(actual[:,3:]-reference[:,3:])))
                        assert position<=1e-6 and matrix<=1e-12,(key,position,matrix)
                        maxima['position_m']=max(maxima['position_m'],position);maxima['matrix']=max(maxima['matrix'],matrix)
                    elif field=='raw_directions':
                        error=float(np.max(np.abs(actual-reference)));assert error<=1e-15,(key,field,error)
                        maxima['raw']=max(maxima['raw'],error)
                    else:assert np.array_equal(actual,reference),(key,field)
                region=np.array([view.west,view.south,view.east,view.north])
                error=float(np.max(np.abs(region-np.array(record['region_wsen']))))
                tangent=abs(view.tangent_margin-record['tangent_margin'])
                assert error<=1e-10 and tangent<=1e-12,(key,error,tangent)
                maxima['region_degrees']=max(maxima['region_degrees'],error);maxima['tangent']=max(maxima['tangent'],tangent)
                checked.append(key)
        finally:
            native.call('close',C.byref(owner))
            assert not owner.value
    assert set(checked)==set(expected) and len(checked)==len(expected)
    report=dict(passed=True,descriptors=len(checked),maxima=maxima,control_sha256=hashlib.sha256(a.control.read_bytes()).hexdigest(),cpu_guard=os.environ.get('LD_PRELOAD'),runtime_science_inputs='raw XML and terrain resources only; expected host arrays used only after planning')
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
