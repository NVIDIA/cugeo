# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Audit a complete physical-model plus persistent-raster CUDA capture."""
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    root=a.directory
    run=json.loads((root/'run/PHYSICAL-RUN.json').read_text())
    if run.get('execution')=='callable':
        from split_profile import audit
        result=audit(root)
        a.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2))
        return
    check=json.loads((root/'run/PHYSICAL-CHECK.json').read_text())
    assert run['passed'] and check['passed'] and check['complete']
    database=root/'trace.sqlite'
    if not database.exists():
        subprocess.run(['nsys','export','--type=sqlite','--force-overwrite=false','--output='+str(database),str(root/'trace.nsys-rep')],check=True,timeout=300)
    c=sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True)
    physical,native=run['physical_pid'],run['raster_pid']
    shared=run.get('execution')=='shared_context'
    assert (physical==native)==shared and run['native']['pid']==native and len(run['native']['epochs'])==1
    jobs=len(run['jobs']);assert jobs
    kernels=c.execute('select k.start,k.end,(k.globalPid>>24)&0x00FFFFFF,k.contextId,k.streamId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id order by k.start').fetchall()
    identities=c.execute('select distinct p.globalPid,p.pid,p.name from PROCESSES p join CUPTI_ACTIVITY_KIND_KERNEL k on k.globalPid=p.globalPid').fetchall()
    assert len(identities)==(1 if shared else 2) and all(((global_pid>>24)&0x00FFFFFF)==pid for global_pid,pid,_ in identities)
    assert {r[2] for r in kernels}=={physical,native},'unexpected/missing actual CUDA process'
    for pid in (physical,native):
        assert len({r[3] for r in kernels if r[2]==pid})==1,'one retained context per stage process required'
    names={pid:[r[5] for r in kernels if r[2]==pid] for pid in (physical,native)}
    for pattern in ('locate','classify','pack_events','replay'):
        assert any(pattern in name for name in names[physical]),('missing actual physical kernel',pattern)
    for pattern in ('inverse_kernel','grid_coordinates','u16_to_f32','warp<float, (bool)1','warp<float, (bool)0'):
        assert any(pattern in name for name in names[native]),('missing actual raster kernel',pattern)
    if any(j['tile_rows']<job['packet']['destination']['height'] for j,job in zip(run['native']['epochs'][0]['jobs'],run['jobs'])):
        assert any('merge_validity' in name for name in names[native]),'missing bounded-tile validity merge'
    for pattern in ('inverse_kernel','grid_coordinates','u16_to_f32'):
        assert sum(pattern in name for name in names[native])==jobs,('incomplete native jobs',pattern)
    ranges=c.execute('select n.start,n.end,(n.globalTid>>24)&0x00FFFFFF,coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end>n.start').fetchall()
    label='cugeo combined processing to resident; shared context' if shared else 'cugeo combined processing to resident; two processes'
    combined=[r for r in ranges if r[2]==physical and r[3]==label]
    raster=[r for r in ranges if r[2]==native and r[3]=='persistent batch processing']
    assert len(combined)==len(raster)==1
    start,end,*_=combined[0];rs,re,*_=raster[0]
    assert start<=rs<re<=end
    physical_steps=[r for r in ranges if r[2]==physical and r[3]=='physical CUDA terrain intersection']
    assert len(physical_steps)==jobs
    kinds={r[0] for r in c.execute("select id from ENUM_CUDA_MEMCPY_OPER where name in ('CUDA_MEMCPY_KIND_DTOH','CUDA_MEMCPY_KIND_ATOH','CUDA_MEMCPY_KIND_UVM_DTOH')")}
    copies=c.execute('select start,end,(globalPid>>24)&0x00FFFFFF,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY').fetchall()
    upload_kinds={r[0] for r in c.execute("select id from ENUM_CUDA_MEMCPY_OPER where name in ('CUDA_MEMCPY_KIND_HTOD','CUDA_MEMCPY_KIND_HTOA','CUDA_MEMCPY_KIND_UVM_HTOD')")}
    uploads=[r for r in copies if r[4] in upload_kinds]
    downloads=[r for r in copies if r[4] in kinds]
    native_downloads=[r for r in downloads if r[2]==native and (not shared or r[0]>=end)]
    assert native_downloads and all(r[0]>=end for r in native_downloads),'full raster export overlaps combined processing'
    assert not any(r[0]<re and r[1]>rs for r in native_downloads),'processing raster DtoH'
    expected=sum(j['resident_result_bytes']+j['aggregate_d2h_bytes'] for j in run['native']['epochs'][0]['jobs'])
    if shared:
        expected+=run['bridge']['downstream_d2h_bytes']
    assert sum(r[3] for r in native_downloads)==expected,'incomplete/hidden full native exports'
    physical_downloads=[r for r in downloads if r[2]==physical and (not shared or r[0]<end)]
    assert physical_downloads and all(start<=r[0]<end for r in physical_downloads)
    ledger=sum(m['report']['transfers'].get('d2h',{}).get('bytes',0) for m in run['models'])
    assert sum(r[3] for r in physical_downloads)==ledger,'unrecorded physical transfers'
    assert not any(r[0]<re and r[1]>rs for r in downloads),'processing raster DtoH'
    if shared:
        assert not any(r[1]>rs for r in physical_downloads),'physical transfers overlap native processing'
        waits=c.execute("select count(*) from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id where s.value like 'cudaStreamWaitEvent%' and r.start>=? and r.end<=?",(start,rs)).fetchone()[0]
        assert waits>0,'missing physical producer event dependency'
    else:waits=None
    streams={(r[3],r[4]) for r in kernels if r[2]==native and rs<=r[0] and r[1]<=re}
    assert len(streams)==1,'persistent raster processing must use one explicit stream'
    sdk=json.loads((root/'sdk-audit.json').read_text())
    assert sdk['pid']==native and sdk['handles_created']==sdk['handles_destroyed']==sdk['states_created']==sdk['states_destroyed']==1
    assert sdk['decode_image_calls']==jobs and sdk['identity_mismatches']==0
    osrt=c.execute('select count(*) from OSRT_API').fetchone()[0];assert osrt>0
    result=dict(passed=True,jobs=jobs,physical_pid=physical,persistent_raster_pid=native,
        actual_cuda_processes=sorted(names),nsight_process_identities=identities,contexts_by_pid={pid:sorted({r[3] for r in kernels if r[2]==pid}) for pid in names},
        kernel_counts={pid:len(value) for pid,value in names.items()},
        physical_kernel_counts={pattern:sum(pattern in name for name in names[physical]) for pattern in ('locate','classify','pack_events','replay')},
        native_processing_context_stream=list(streams),native_processing_d2h_bytes=0,
        physical_small_lattice_and_status_d2h_bytes=ledger,native_post_combined_export_d2h_bytes=expected,
        combined_nvtx_ns=[start,end],raster_nvtx_ns=[rs,re],sdk=sdk,osrt_records=osrt,
        report=str(root/'trace.nsys-rep'),sqlite=str(database),
        producer_event_waits=waits,shared_primary_context=shared,
        actual_h2d_bytes=sum(r[3] for r in uploads),
        actual_native_processing_h2d_bytes=sum(r[3] for r in uploads if r[2]==native and rs<=r[0] and r[1]<=re),
        physical_recorded_h2d_bytes=sum(m['report']['transfers'].get('h2d',{}).get('bytes',0) for m in run['models']),
        scope=('One actual CUDA PID/shared primary context, physical producer event to explicit native stream, resident CuPy downstream consumer.' if shared else 'Two actual GPU processes/contexts with small node-lattice handoff.')+' No full image query/map host roundtrip. All full output exports after combined endpoint.')
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
