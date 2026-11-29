# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand Nsight audit of the callable physical/grid/warp composition."""
import json
from pathlib import Path
import sqlite3
import subprocess


def grid_download_bytes(jobs):
    assert jobs, 'missing grid preparation receipts'
    total = 0
    for job in jobs:
        receipt = job['grid_preparation']
        assert receipt['preparation'] in ('device', 'host'), 'unknown preparation route'
        expected = 0 if receipt['preparation'] == 'device' else job['nodes'] * 16
        assert receipt['grid_d2h_bytes'] == expected, 'grid transfer receipt mismatch'
        total += expected
    return total


def audit(root):
    root=Path(root)
    run=json.loads((root/'run/PHYSICAL-RUN.json').read_text())
    check=json.loads((root/'run/PHYSICAL-CHECK.json').read_text())
    assert run['execution']=='callable' and run['passed'] and check['passed'] and check['complete']
    db=root/'trace.sqlite'
    if not db.exists():
        subprocess.run(['nsys','export','--type=sqlite','--force-overwrite=false','--output='+str(db),str(root/'trace.nsys-rep')],check=True,timeout=300)
    c=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
    kernels=c.execute('select k.start,k.end,(k.globalPid>>24)&0xFFFFFF,k.contextId,k.streamId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id').fetchall()
    assert {k[2] for k in kernels}=={run['physical_pid']}=={run['raster_pid']}
    assert len({k[3] for k in kernels})==1
    ranges=c.execute('select n.start,n.end,coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end>n.start').fetchall()
    combined=[r for r in ranges if r[2]=='cugeo combined processing to resident; callable split']
    warps=[r for r in ranges if r[2]=='callable warp to resident']
    assert len(combined)==1 and len(warps)==len(run['jobs'])
    start,end,_=combined[0]
    assert all(start<=r[0]<r[1]<=end for r in warps)
    names=[k[5] for k in kernels]
    for pattern in ('locate','classify','pack_events','replay','inverse_kernel','grid_coordinates','u16_to_f32','warp<float, (bool)1','warp<float, (bool)0'):
        assert any(pattern in n for n in names),('missing kernel',pattern)
    raster=[k for k in kernels if any(r[0]<=k[0] and k[1]<=r[1] for r in warps)]
    assert len({(k[3],k[4]) for k in raster})==1,'raster kernels use one explicit stream'
    for pattern in ('inverse_kernel','grid_coordinates','u16_to_f32'):
        assert sum(pattern in n for n in names)==len(run['jobs'])
    kinds={r[0] for r in c.execute("select id from ENUM_CUDA_MEMCPY_OPER where name in ('CUDA_MEMCPY_KIND_DTOH','CUDA_MEMCPY_KIND_ATOH','CUDA_MEMCPY_KIND_UVM_DTOH')")}
    copies=c.execute('select start,end,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY').fetchall()
    copy_names=dict(c.execute('select id,name from ENUM_CUDA_MEMCPY_OPER'))
    copy_totals={}
    for begin,finish,nbytes,kind in copies:
        entry=copy_totals.setdefault(copy_names[kind],dict(count=0,bytes=0,processing_bytes=0))
        entry['count']+=1
        entry['bytes']+=nbytes
        if start<=begin<end:entry['processing_bytes']+=nbytes
    downloads=[r for r in copies if r[3] in kinds]
    during=[r for r in downloads if start<=r[0]<end]
    raster_downloads=[r for r in downloads if any(w[0]<=r[0]<w[1] for w in warps)]
    assert len(raster_downloads)==len(run['jobs']) and all(r[2]==56 for r in raster_downloads),'warp may download only bounded inverse counters'
    physical_counters=len(run['jobs']) if run.get('native_physical') else len(run['models'])
    grid_d2h=grid_download_bytes(run['jobs'])
    expected_small=grid_d2h+56*len(run['jobs'])+8*physical_counters
    assert sum(r[2] for r in during)==expected_small,'unaccounted processing DtoH'
    after=[r for r in downloads if r[0]>=end]
    expected_export=sum((j['packet']['destination']['width']*j['packet']['destination']['height']*5+(j['packet']['destination']['width']*j['packet']['destination']['height']+7)//8)*2+48+j['nodes']*24+8 for j in run['jobs'])
    assert sum(r[2] for r in after)==expected_export,'incomplete/hidden full exports'
    api=[]
    api_tables=[]
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if c.execute('select count(*) from sqlite_master where name=?',(table,)).fetchone()[0]:
            api_tables.append(table)
            api.extend(c.execute(f'select s.value,count(*) from {table} a join StringIds s on a.nameId=s.id group by s.value').fetchall())
    assert api,'CUDA API capture is required'
    synchronizations=[(name,n) for name,n in api if 'Synchronize' in name]
    assert not any('DeviceSynchronize' in name or 'CtxSynchronize' in name for name,_ in synchronizations),'device-wide explicit synchronization'
    native_physical = None
    if run.get('native_physical'):
        for label in ('physical.open','physical.metadata','physical.trajectory','physical.plan','physical.gipp',
                      'physical.row_geometry','physical.footprint','physical.compute',
                      'native physical terrain build','native physical ray intersection'):
            assert any(r[2]==label for r in ranges), ('missing native stage',label)
        intersections=[r for r in ranges if r[2]=='native physical ray intersection']
        assert not any(any(r[0]<=d[0]<r[1] for r in intersections) for d in downloads), 'native rays download data'
        assert any('assemble_rays' in n for n in names), 'missing native ray assembly'
        processing_cupy=[k for k in kernels if start<=k[0]<end and 'cupy' in k[5].lower()]
        assert not processing_cupy, 'unexpected CuPy numerical kernel during processing'
        native_physical=dict(stages_present=True,ray_assembly_present=True,intersection_d2h_bytes=0,
            processing_cupy_kernels=0,after_resident_cupy_kernels=sum(k[0]>=end and 'cupy' in k[5].lower() for k in kernels),
            source_builds=run['native_physical'])
    sdk=json.loads((root/'sdk-audit.json').read_text())
    assert sdk['handles_created']==sdk['handles_destroyed']==sdk['states_created']==sdk['states_destroyed']==1
    assert sdk['decode_image_calls']==len(run['jobs']) and sdk['identity_mismatches']==0
    assert c.execute('select count(*) from OSRT_API').fetchone()[0]>0
    return dict(passed=True,jobs=len(run['jobs']),pid=run['physical_pid'],contexts=sorted({k[3] for k in kernels}),
        raster_context_stream=list({(k[3],k[4]) for k in raster}),sdk=sdk,
        processing_d2h_bytes=sum(r[2] for r in during),grid_d2h_bytes=grid_d2h,
        warp_counter_d2h_bytes=sum(r[2] for r in raster_downloads),full_image_query_map_d2h_bytes=0,
        after_resident_d2h_bytes=sum(r[2] for r in after),explicit_synchronizations=synchronizations,
        cuda_api_counts=api,cuda_api_tables=api_tables,native_physical=native_physical,memcpy_by_kind=copy_totals,
        trace=str(root/'trace.nsys-rep'),sqlite=str(db))
