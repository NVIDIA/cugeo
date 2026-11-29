# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier areal relation replay checks against separate stored reference oracles."""
import csv
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time

def trace_environment():
    return {**os.environ,'CUGEO_RELATE_TRACE':'1'}


class Probe:
    """One long-lived `probe --serve` process: it initializes CUDA once and each run builds its own stream and buffers."""

    def __init__(self,probe):
        self.process=subprocess.Popen([probe,'--serve'],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                      env=trace_environment())

    def __enter__(self):
        return self

    def __exit__(self,kind,*_):
        """Closes the probe's stdin; with no error pending, requires its clean EOF and exit status 0."""
        self.process.stdin.close()
        rest=self.process.stdout.read()
        self.process.stdout.close()
        status=self.process.wait()
        if kind is None:
            assert rest=='' and status==0,('probe ended with status',status,'and output',rest)

    def run(self,arguments):
        """The run of `arguments` as a completed process: the probe's status and its stdout line.

        A reply is exactly one line, a decimal status, a tab, the run's stdout line and a newline.
        """
        assert not any(c in a for a in arguments for c in '\t\n'),arguments
        self.process.stdin.write('\t'.join(arguments)+'\n')
        self.process.stdin.flush()
        reply=self.process.stdout.readline()
        assert reply,(arguments,'probe exited with status',self.process.wait())
        framed=re.fullmatch(r'([0-9]+)\t([^\n]*)\n',reply)
        assert framed,(arguments,'malformed probe reply',reply)
        return subprocess.CompletedProcess(arguments,int(framed[1]),framed[2]+'\n' if framed[2] else '')


def run_probe(command,code,check,session=None):
    """Run one probe: live inherited stderr, captured result stdout, unchanged expected status.

    `command` runs as its own process, or as one run of `session` (a Probe, which command[0] names).
    CUGEO_RELATE_TRACE opts the native probe into host call records; all inherited device/environment
    restrictions remain. Native events have different names from this protocol's start/end records.
    """
    print(json.dumps(dict(event='start',phase='probe',check=check,argv=command,
                          expected_returncode=code)),flush=True)
    started=time.monotonic()
    result=session.run(command[1:]) if session else subprocess.run(command,text=True,stdout=subprocess.PIPE,
                                                                   env=trace_environment())
    print(json.dumps(dict(event='end',phase='probe',check=check,returncode=result.returncode,
                          elapsed_s=time.monotonic()-started)),flush=True)
    assert result.returncode==code,(command,code,result.returncode,result.stdout)
    return result


def protocol(probe,fixture,session):
    source=[line.split() for line in (fixture/'rows.tsv').read_text().splitlines()]
    expected=[tuple(map(int,line.split())) for line in (fixture/'intersects.tsv').read_text().splitlines()]
    checks=0
    with tempfile.TemporaryDirectory(prefix='relate-replay-') as temporary:
        root=Path(temporary)
        output=root/'result.tsv'

        def run(predicate='contains',page=65536,assurance='valid',rows=None,pairs=None,intersection=None,oracle=None,
                extra=(),code=0):
            nonlocal checks
            command=[str(probe),'--relate-predicate',predicate,'--assurance',assurance,*map(str,extra),
                     str(rows or fixture/'rows.tsv'),str(output),'relate-replay',str(page),
                     str(pairs or fixture/'pairs.tsv'),str(intersection or fixture/'intersects.tsv'),
                     str(oracle or fixture/(predicate+'.tsv'))]
            output.unlink(missing_ok=True)
            result=run_probe(command,code,checks+1,session)
            checks+=1
            if code==1:
                return []
            if code==2 and not output.exists():
                return []
            records=list(csv.DictReader(output.open(),delimiter='\t'))
            assert records and len(records)==len(Path(pairs or fixture/'pairs.tsv').read_text().splitlines())
            source_rows=len(Path(rows or fixture/'rows.tsv').read_text().splitlines())
            split=int(extra[extra.index('--left-rows')+1]) if '--left-rows' in extra else 0
            assert re.search(rf' left_rows={split or source_rows} right_rows={source_rows-split if split else source_rows} shared_topology={int(not split)} ',result.stdout),result.stdout
            return records

        observed_paths=set()
        for predicate in ('within','contains','covers','coveredby','touches'):
            truth=[tuple(map(int,line.split())) for line in (fixture/(predicate+'.tsv')).read_text().splitlines()]
            for assurance in ('valid','unchecked'):
                for page in (1,3,65536):
                    records=run(predicate,page,assurance)
                    assert [(int(r['left']),int(r['right']),int(r['intersects'])) for r in records]==expected
                    assert [(int(r['left']),int(r['right']),int(r['replay'])) for r in records]==truth
                    assert [int(r['occurrence']) for r in records]==list(range(len(truth))), 'relation occurrence ordinals differ'
                    # README: every supplied occurrence preserves its original batch and owner event accounting.
                    assert all(int(r['batch'])==i//page and int(r['batch_begin'])==i//page*page and
                               int(r['batch_end'])==min((i//page+1)*page,len(truth)) for i,r in enumerate(records)), 'relation batch occurrence continuation differs'
                    assert all(r['finalized']=='1' and r['shell_tests']=='1' and r['replay_status']=='0' for r in records)
                    assert any(int(r['shell_rejected']) for r in records)
                    assert any(int(r['planned_items'])>1 for r in records)
                    assert any(int(r['ray_edges'])>0 for r in records)
                    assert any(int(r['lane_meets'])>0 for r in records)
                    observed_paths.update(field for field in ('warp_meets','near_memberships','near_ray_comparisons',
                        'lone_ray_comparisons','crossing_orientations','lone_locations','near_locations','areal_locations',
                        'piece_fallbacks') if any(int(r[field])>0 for r in records))
                    if predicate!='touches':
                        assert any(int(r['rectangle_settled'])>0 for r in records)
                    if predicate=='touches' and page==65536:
                        assert any(int(r['skipped'])>0 for r in records)
                        assert any(int(r['executed'])>1 and r['replay']=='1' for r in records)

        assert observed_paths=={'warp_meets','near_memberships','near_ray_comparisons','lone_ray_comparisons',
            'crossing_orientations','lone_locations','near_locations','areal_locations','piece_fallbacks'}, observed_paths

        boundaries=root/'batches.tsv'
        ends=[1,4,len(expected)-1,len(expected)]
        boundaries.write_text(''.join(f'{x}\n' for x in ends))
        records=run(extra=('--relate-batches',boundaries))
        for i,r in enumerate(records):
            batch=next(j for j,end in enumerate(ends) if i<end)
            assert (int(r['batch']),int(r['batch_begin']),int(r['batch_end']))==(batch,ends[batch-1] if batch else 0,ends[batch])
        for text in ('','0\n',f'{len(expected)+1}\n','4\n3\n',f'{len(expected)-1}\n','1tail\n'):
            boundaries.write_text(text)
            run(extra=('--relate-batches',boundaries),code=1)

        pairs=root/'pairs.tsv'; intersection=root/'intersects.tsv'; oracle=root/'predicate.tsv'; rows=root/'rows.tsv'
        for path,name in ((intersection,'intersects'),(oracle,'contains')):
            path.write_text((fixture/(name+'.tsv')).read_text())
        pairs.write_text((fixture/'pairs.tsv').read_text())
        def change(path,text,**options):
            original=path.read_text();path.write_text(text)
            try:
                run(**options,code=1)
            finally:
                path.write_text(original)
        for path,options in ((intersection,{'intersection':intersection}),(oracle,{'oracle':oracle})):
            lines=path.read_text().splitlines();a,b,v=map(int,lines[0].split())
            for text in (f'{a}\t{b}\t{1-v}\n'+'\n'.join(lines[1:])+'\n','\n'.join(lines[1:])+'\n',
                         f'{a+1}\t{b}\t{v}\n'+'\n'.join(lines[1:])+'\n'):
                change(path,text,**options)
        change(pairs,pairs.read_text().replace('-21\t7','-99999\t7',1),pairs=pairs)
        rows.write_text((fixture/'rows.tsv').read_text()+'\t'.join(source[0])+'\n')
        run(rows=rows,code=1)

        # Distinct complete domains preserve unused NULL/EMPTY/areal occurrences on both sides.
        right=[(str(int(key)+10000),payload) for key,payload in source]
        rows.write_text(''.join(f'{key}\t{payload}\n' for key,payload in source+right))
        pairs.write_text(''.join(f'{a}\t{b+10000}\n' for a,b,_ in expected))
        intersection.write_text(''.join(f'{a}\t{b+10000}\t{v}\n' for a,b,v in expected))
        truth=[tuple(map(int,line.split())) for line in (fixture/'contains.tsv').read_text().splitlines()]
        oracle.write_text(''.join(f'{a}\t{b+10000}\t{v}\n' for a,b,v in truth))
        positions={int(key):i for i,(key,_) in enumerate(source)}
        last_left=max(positions[a] for a,_,_ in expected)
        first_right=len(source)+min(positions[b] for _,b,_ in expected)
        for split in range(last_left+1,first_right+1):
            records=run(rows=rows,pairs=pairs,intersection=intersection,oracle=oracle,extra=('--left-rows',split))
            assert [int(r['replay']) for r in records]==[v for _,_,v in truth]
        for split in (0,last_left,first_right+1,len(source)*2,'-1','1tail'):
            run(rows=rows,pairs=pairs,intersection=intersection,oracle=oracle,extra=('--left-rows',split),code=1)

        # The decoder checks explicit CRS over every source occurrence, including unused rows.
        def ewkb(payload,srid):
            if payload=='NULL':
                return payload
            data=bytes.fromhex(payload);family=struct.unpack_from('<I',data,1)[0]
            return (struct.pack('<BII',1,family|0x20000000,srid)+data[5:]).hex()
        rows.write_text(''.join(f'{key}\t{ewkb(payload,4326)}\n' for key,payload in source))
        run(rows=rows,extra=('--srid',4326))
        run(rows=rows,code=1)
        mixed=[(key,ewkb(payload,3857 if key=='407' else 4326)) for key,payload in source]
        rows.write_text(''.join(f'{key}\t{payload}\n' for key,payload in mixed))
        run(rows=rows,extra=('--srid',4326),code=1)

        for predicate in ('within','contains','covers','coveredby','touches'):
            records=run(predicate=predicate,pairs=fixture/'null-pairs.tsv',
                        intersection=fixture/'null-intersects.tsv',oracle=fixture/('null-'+predicate+'.tsv'),code=2)
            assert all(r['replay_status']=='2' and r['replay']=='-1' and r['ray_edges']=='-1' for r in records)
        for predicate in ('within','contains','covers','coveredby','touches'):
            records=run(predicate=predicate,pairs=fixture/'numeric-pairs.tsv',
                        intersection=fixture/'numeric-intersects.tsv',oracle=fixture/('numeric-'+predicate+'.tsv'),code=2)
            assert all(r['replay_status']=='5' and r['replay']=='-1' and r['ray_edges']=='-1' for r in records)
        for family,payload in ((1,struct.pack('<BIdd',1,1,0,0)),(4,struct.pack('<BII',1,4,0)),
                               (5,struct.pack('<BII',1,5,0))):
            changed=[(key,payload.hex() if key=='407' else data) for key,data in source]
            rows.write_text(''.join(f'{key}\t{data}\n' for key,data in changed))
            assert run(rows=rows,code=2)==[]
        for page in (0,'-1','1tail'):
            run(page=page,code=1)
        run(predicate='intersects',code=1)

    print(f'{checks} areal relation replay protocol checks passed; stored oracle has {len(expected)} occurrences')


def main():
    print('CTEST_FULL_OUTPUT',flush=True)
    probe,fixture=Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve()
    with Probe(probe) as session:
        protocol(probe,fixture,session)


if __name__=='__main__':
    main()
