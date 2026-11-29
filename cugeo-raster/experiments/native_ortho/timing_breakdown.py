# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand NVTX host-wall and actual CUDA activity attribution.

Inclusive/exclusive host intervals, overlapping GPU busy unions and launch-
correlated kernel durations are separate measures. Async launch spans do not
imply device completion. No CPU instruction sampling is inferred.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3


def union(intervals):
    result=[]
    for start,end in sorted(intervals):
        if end<=start:continue
        if result and start<=result[-1][1]:result[-1]=(result[-1][0],max(end,result[-1][1]))
        else:result.append((start,end))
    return result


def duration(intervals):return sum(e-s for s,e in union(intervals))

def clipped(intervals,start,end):return [(max(s,start),min(e,end)) for s,e in intervals if s<end and e>start]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.directory
    run=json.loads((root/'run/PHYSICAL-RUN.json').read_text())
    check=json.loads((root/'run/PHYSICAL-CHECK.json').read_text());assert run['passed'] and check['passed'] and check['complete']
    c=sqlite3.connect('file:'+str(root/'trace.sqlite')+'?mode=ro',uri=True)
    pid=run['physical_pid'];assert pid==run['raster_pid']
    ranges=c.execute('select n.rowid,n.start,n.end,n.globalTid,coalesce(n.text,s.value) from NVTX_EVENTS n left join StringIds s on n.textId=s.id where n.end>n.start and ((n.globalTid>>24)&16777215)=?',(pid,)).fetchall()
    combined=[r for r in ranges if r[4]=='cugeo combined processing to resident; shared context'];assert len(combined)==1
    _,start,end,tid,_=combined[0]
    kernels=c.execute('select k.rowid,k.start,k.end,k.correlationId,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where ((k.globalPid>>24)&16777215)=?',(pid,)).fetchall();assert kernels
    activity=[]
    for table in ('CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET'):
        activity+=c.execute(f'select start,end from {table} where ((globalPid>>24)&16777215)=?',(pid,)).fetchall()
    activity=union(activity);active=clipped(activity,start,end)
    apis=[]
    tables={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
    for table in ('CUPTI_ACTIVITY_KIND_RUNTIME','CUPTI_ACTIVITY_KIND_DRIVER'):
        if table in tables:
            apis+=c.execute(f'select a.start,a.end,a.globalTid,a.correlationId,s.value from {table} a join StringIds s on a.nameId=s.id where ((a.globalTid>>24)&16777215)=?',(pid,)).fetchall()
    by_correlation=defaultdict(list)
    for row in apis:by_correlation[row[3]].append(row)
    stages=defaultdict(lambda:dict(count=0,inclusive_host_ms=0.,exclusive_host_ms=0.,overlapping_gpu_busy_ms=0.,launch_correlated_kernel_count=0,launch_correlated_kernel_ms=0.))
    for ident,s,e,t,name in ranges:
        if s<start or e>end:continue
        nested=[(ss,ee) for ii,ss,ee,tt,nn in ranges if ii!=ident and tt==t and ss>=s and ee<=e]
        value=stages[name];value['count']+=1;value['inclusive_host_ms']+=(e-s)*1e-6
        value['exclusive_host_ms']+=((e-s)-duration(nested))*1e-6
        value['overlapping_gpu_busy_ms']+=duration(clipped(activity,s,e))*1e-6
        selected=[k for k in kernels if any(api[2]==t and s<=api[0] and api[1]<=e for api in by_correlation[k[3]])]
        value['launch_correlated_kernel_count']+=len(selected)
        value['launch_correlated_kernel_ms']+=sum(k[2]-k[1] for k in selected)*1e-6
    kernel_summary=defaultdict(lambda:dict(count=0,device_ms=0.))
    for _,s,e,_,name in kernels:
        if s<end and e>start:
            kernel_summary[name]['count']+=1;kernel_summary[name]['device_ms']+=(min(e,end)-max(s,start))*1e-6
    api_summary=defaultdict(lambda:dict(count=0,host_ms=0.))
    for s,e,_,_,name in apis:
        if s<end and e>start:api_summary[name]['count']+=1;api_summary[name]['host_ms']+=(min(e,end)-max(s,start))*1e-6
    gaps=[];cursor=start
    for s,e in union(active):
        if s>cursor:gaps.append((s-cursor)*1e-6)
        cursor=max(cursor,e)
    if cursor<end:gaps.append((end-cursor)*1e-6)
    result=dict(passed=True,pid=pid,source=str(root/'trace.sqlite'),window='complete combined NVTX; starts before context/stream initialization in instrumented captures',combined_nvtx_ms=(end-start)*1e-6,
        direct_profile_combined_ms=run['combined_to_resident_seconds']*1000,gpu_busy_union_ms=duration(active)*1e-6,gpu_idle_ms=((end-start)-duration(active))*1e-6,gpu_busy_fraction=duration(active)/(end-start),largest_gaps_ms=sorted(gaps,reverse=True)[:15],
        nvtx_host_stages=dict(sorted(stages.items())),kernels=sorted((dict(name=n,**v) for n,v in kernel_summary.items()),key=lambda r:-r['device_ms']),
        cuda_api=sorted((dict(name=n,**v) for n,v in api_summary.items()),key=lambda r:-r['host_ms']),
        interpretation='Host exclusive subtracts union of nested NVTX intervals on the same thread. Overlap is actual GPU activity within each host interval; correlated kernel durations may extend beyond it and may overlap across streams. Parents/subsets and API durations must not be summed into wall time. No CPU IP samples inferred.')
    a.output.write_text(json.dumps(result,indent=2)+'\n');print('timing attribution complete',pid,len(stages),flush=True)


if __name__=='__main__':main()
