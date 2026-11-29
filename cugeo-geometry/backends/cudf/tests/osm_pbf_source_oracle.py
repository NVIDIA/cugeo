# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare native OSM source rows/schema/geometry with the generated GDAL corpus.

The optional group selects disjoint merge entries. Controls and malformed-data
checks exercise public statuses separately from valid layer rows. Geometry
comparison preserves line/member order and polygon vertex multiplicity while
allowing ring rotation/orientation and 1e-12 degree coordinate error. One
`--batch` process serves a group with indexed responses and request exit codes.
"""
import argparse
import json
import math
import os
import signal
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'tools'))
import osm_pbf_fixture as fixture

GROUPS=('core','wire','topology','controls','invalid','capability','grid','limits')


def parse_wkb(raw):
    data=bytes.fromhex(raw)
    def geometry(at):
        endian='<' if data[at]==1 else '>'
        kind,=struct.unpack_from(endian+'I',data,at+1);at+=5
        assert kind in range(1,8),kind
        def number():
            nonlocal at
            n,=struct.unpack_from(endian+'I',data,at);at+=4;return n
        def coord():
            nonlocal at
            c=struct.unpack_from(endian+'dd',data,at);at+=16;return c
        if kind==1:payload=coord()
        elif kind==2:payload=[coord() for _ in range(number())]
        elif kind==3:payload=[[coord() for _ in range(number())] for _ in range(number())]
        else:
            payload=[]
            for _ in range(number()):
                child,at=geometry(at);payload.append(child)
        return (kind,payload),at
    result,end=geometry(0);assert end==len(data);return result


def close(a,b):
    return len(a)==len(b) and all(abs(x-y)<=1e-12 for x,y in zip(a,b))


def sequence(a,b):
    return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))


def ring(a,b):
    if len(a)!=len(b):return False
    if not a:return True
    if not close(a[0],a[-1]) or not close(b[0],b[-1]):return False
    a,b=a[:-1],b[:-1]
    return any(sequence(a,b[i:]+b[:i]) or sequence(a,list(reversed(b[i:]+b[:i]))) for i in range(len(b)))


def bag(a,b,compare):
    if len(a)!=len(b):return False
    remaining=list(b)
    for x in a:
        match=next((i for i,y in enumerate(remaining) if compare(x,y)),None)
        if match is None:return False
        remaining.pop(match)
    return not remaining


def geometry_equal(a,b):
    ka,va=a;kb,vb=b
    if ka!=kb:return False
    if ka==1:return close(va,vb)
    if ka==2:return sequence(va,vb)
    if ka==3:return bool(va)==bool(vb) and (not va or ring(va[0],vb[0]) and bag(va[1:],vb[1:],ring))
    if ka==6:return bag(va,vb,geometry_equal)
    return len(va)==len(vb) and all(geometry_equal(x,y) for x,y in zip(va,vb))


class NativeRunner:
    def __init__(self,executable):
        self.executable=executable;self.index=0;self.active='initialization';self.output=[]

    def __enter__(self):
        self.stderr=tempfile.TemporaryFile(mode='w+t')
        try:
            self.process=subprocess.Popen([str(self.executable),'--batch'],text=True,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr)
        except OSError:
            self.stderr.close();raise
        print(f'RUN oracle pid={os.getpid()} native pid={self.process.pid}: {self.executable}',flush=True)
        return self

    def diagnostic(self):
        self.stderr.seek(0)
        return (f'OSM PBF process pid={self.process.pid} ({self.executable}), case {self.index} {self.active}: '
                f'partial output={self.output!r}; stderr={self.stderr.read()!r}')

    def ended(self):
        try:code=self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:code='still running after closed pipe'
        return AssertionError(('native process ended',code,self.diagnostic()))

    def __exit__(self,kind,error,traceback):
        try:
            if kind is None:
                try:self.process.stdin.close()
                except BrokenPipeError:raise self.ended() from None
                code=self.process.wait()
                assert code==0,('native process exit',code,self.diagnostic())
        except TimeoutError as exc:
            raise TimeoutError(self.diagnostic()) from exc
        finally:
            if self.process.poll() is None:self.process.kill()
            try:self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:print(f'UNREAPED {self.diagnostic()}',flush=True)
            try:self.process.stdin.close()
            except BrokenPipeError:
                if error is not None:raise error
                raise self.ended() from None
            finally:
                self.process.stdout.close();self.stderr.close()

    def run(self,args,wide):
        self.index+=1;self.active=args;self.output=[]
        quoted=['"'+arg.replace('\\','\\\\').replace('"','\\"')+'"' for arg in args]
        try:
            try:
                self.process.stdin.write(f'{int(wide)} {len(args)} '+ ' '.join(quoted)+'\n')
                self.process.stdin.flush()
            except BrokenPipeError:raise self.ended() from None
            begin=self.process.stdout.readline()
            if begin!=f'BEGIN {self.index}\n':
                if begin:self.output.append(begin.rstrip('\n'))
                raise self.ended()
            for line in self.process.stdout:
                if line.startswith('END '):
                    _,index,code=line.split()
                    assert int(index)==self.index and int(code)==0,(line,self.diagnostic())
                    print(f'COMPLETE case {self.index} native pid={self.process.pid}: {args}',flush=True)
                    return self.output
                self.output.append(line.rstrip('\n'))
            raise self.ended()
        except TimeoutError as exc:
            raise TimeoutError(self.diagnostic()) from exc


def run(executable,path,layer,mode='all',first=None,count=None,fields=(),wide=False):
    args=[str(path),layer,mode]
    if first is not None:args += [str(first),str(count),*fields]
    return executable.run(args,wide)


def status(lines,expected):
    assert [s for s in lines if s.startswith('STATUS ')]==[f'STATUS {expected}'],lines
    assert 'PASS' not in lines,lines


def compare(executable,case,layer,*,first=0,count=None,mode=None,fields=(),wide=False):
    data=json.loads((fixture.FIXTURE/case['rows']).read_text())[layer]
    rows=data['rows'];count=len(rows)-first if count is None else count
    names=list(fields) if fields else list(data['schema'])
    mode=mode or ('attributes' if layer=='other_relations' else 'all')
    lines=run(executable,fixture.FIXTURE/(case['name']+'.osm.pbf'),layer,mode,first,count,fields,wide)
    assert 'PASS' in lines and f'INFO_ROWS {len(rows)}' in lines and f'ROWS {count}' in lines,(case['name'],layer,lines)
    metadata=[s.split()[1:] for s in lines if s.startswith('M ')]
    expected=[[name,'2' if kind=='int32' else '5','0','0'] for name,kind in data['schema'].items()]
    assert metadata==[*expected,['geometry','9','1','4326']],(metadata,expected)
    actual={}
    for line in lines:
        if line.startswith('V '):
            _,c,r,v=line.split();key=(int(c),int(r));assert key not in actual;actual[key]=v
    wanted={}
    for c,name in enumerate(names):
        for r,row in enumerate(rows[first:first+count]):
            value=row[name];kind=data['schema'][name]
            wanted[c,r]='-' if value is None else 'x'+(struct.pack('<i',value).hex() if kind=='int32' else value.encode().hex())
    if mode=='none':wanted={}
    assert actual==wanted,(case['name'],layer,actual,wanted)
    geometries=[s.split()[2] for s in lines if s.startswith('G ')]
    if mode in ('all','admit'):
        assert len(geometries)==count,(case['name'],layer,lines)
        for raw,row in zip(geometries,rows[first:first+count],strict=True):
            if mode=='admit' and 'geometry_sqlstate' in row:
                assert raw=='-',(case['name'],layer,raw,row)
            else:
                assert geometry_equal(parse_wkb(raw),parse_wkb(row['geometry'])),(case['name'],layer,raw,row)
    else:assert not geometries
    if mode=='admit':
        assert [s for s in lines if s.startswith('R ')]==[
            f"R {i} {int('geometry_sqlstate' in row)}" for i,row in enumerate(rows[first:first+count])],lines
    return count


def invalid(executable):
    b=fixture.Block();b.node(1,10_000_000,20_000_000,name='node')
    header=fixture.blob('OSMHeader',fixture.field(4,'OsmSchema-V0.6'))
    good=fixture.file([b])
    bad_z=bytearray(zlib_blob(b.encode()));bad_z[-1]^=1
    cases={
      'empty':(b'',23),
      'header-length':(b'\x00\x01\x00\x00',23),
      'truncated':(good[:-1],23),
      'varint':(header+fixture.blob('OSMData',fixture.field(1,fixture.field(1,b''))+b'\x80'*11),23),
      'checksum':(header+bytes(bad_z),23),
      'missing-size':(header+custom_blob(fixture.field(3,b'x')),23),
      'tag-index':(header+fixture.blob('OSMData',fixture.field(1,fixture.field(1,b''))+fixture.field(2,fixture.field(1,fixture.scalar(1,2)+fixture.scalar(8,2)+fixture.scalar(9,2)+fixture.packed(2,[99])+fixture.packed(3,[0])))),23),
    }
    def string_block(zero,value):
        strings=fixture.field(1,b''.join(fixture.field(1,x) for x in (zero,b'name',value)))
        node=fixture.scalar(1,2)+fixture.scalar(8,2)+fixture.scalar(9,2)+fixture.packed(2,[1])+fixture.packed(3,[2])
        return header+fixture.blob('OSMData',strings+fixture.field(2,fixture.field(1,node)))
    for name,zero,value in [('invalid-utf8',b'',b'\xff'),('nul-value',b'',b'a\x00b'),('string-zero',b'x',b'value')]:
        cases[name]=(string_block(zero,value),23)
    compared=0
    with tempfile.TemporaryDirectory() as tmp:
        for name,(content,code) in cases.items():
            path=Path(tmp)/(name+'.osm.pbf');path.write_bytes(content)
            layers=fixture.LAYERS if name in ('invalid-utf8','nul-value','string-zero') else ('points',)
            for layer in layers:
                status(run(executable,path,layer,'attributes'),code);compared+=1
    return compared


def custom_blob(body):
    h=fixture.field(1,'OSMData')+fixture.scalar(3,len(body));return len(h).to_bytes(4,'big')+h+body


def zlib_blob(payload):
    import zlib
    return custom_blob(fixture.scalar(2,len(payload))+fixture.field(3,zlib.compress(payload)))


def capability(executable):
    import gzip,lzma
    b=fixture.Block();b.node(1,10_000_000,20_000_000,name='node')
    header=fixture.blob('OSMHeader',fixture.field(4,'OsmSchema-V0.6'))
    payload=b.encode()
    cases={
      'required-feature':fixture.file([b],features=('OsmSchema-V0.6','UnknownRequired')),
      'optional-codec':header+custom_blob(fixture.scalar(2,len(payload))+fixture.field(4,lzma.compress(payload,format=lzma.FORMAT_ALONE))),
      'gzip':header+custom_blob(fixture.scalar(2,len(payload))+fixture.field(3,gzip.compress(payload,mtime=0))),
    }
    with tempfile.TemporaryDirectory() as tmp:
        for name,content in cases.items():
            path=Path(tmp)/(name+'.osm.pbf');path.write_bytes(content)
            status(run(executable,path,'points','attributes'),25)
    path=fixture.FIXTURE/'ordinary-raw.osm.pbf'
    status(run(executable,path,'points','raw-geometry'),25)
    status(run(executable,path,'other_relations','collection'),25)
    return len(cases)+2


def limits(executable):
    # One 500-node ring repeated as 500 outer members: every pair of rings shares
    # its whole boundary, about 6e10 edge tests unbounded. The assembly budget,
    # 256 per way node reference and relation member (contracts/osm-pbf-source.md),
    # refuses the multipolygons layer with CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED; the other layers
    # have no rows and still open.
    n=500;b=fixture.Block();circle(b,n)
    b.relation(100,[(1,10,'outer')]*n,type='multipolygon')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'repeated-ring.osm.pbf';path.write_bytes(fixture.file([b]))
        status(run(executable,path,'multipolygons','attributes'),4)
        for layer in fixture.LAYERS:
            if layer!='multipolygons':
                lines=run(executable,path,layer,'attributes')
                assert 'PASS' in lines and 'INFO_ROWS 0' in lines,(layer,lines)
    return len(fixture.LAYERS)+square_budget(executable)+coordinate_budget(executable)+repeated_way(executable)


def circle(b,n):
    for i in range(n):
        b.node(i+1,round(1e7*math.cos(2*math.pi*i/n)),round(1e7*math.sin(2*math.pi*i/n)))
    b.way(10,[*range(1,n+1),1])


def square_budget(executable):
    # A five-coordinate square repeated as r members: assembly emits 5 ring
    # coordinates per copy, and each ring examines r candidates and probes 5
    # vertices and 4 midpoints, all on the boundary, of each earlier copy at 5
    # edges each, so it spends 5*r+r*r+45*r*(r-1)/2 against 256*(5+r). r=15 fits
    # (5025 <= 5120); r=16 does not (5736 > 5376), with nesting work below two
    # publication steps of 4096.
    compared=0
    with tempfile.TemporaryDirectory() as tmp:
        for r in (15,16):
            work,budget=5*r+r*r+45*r*(r-1)//2,256*(5+r)
            b=fixture.Block()
            for i,(x,y) in enumerate(((0,0),(1,0),(1,1),(0,1)),1):b.node(i,x*10_000_000,y*10_000_000)
            b.way(10,[1,2,3,4,1])
            b.relation(100,[(1,10,'outer')]*r,type='multipolygon')
            path=Path(tmp)/f'square-{r}.osm.pbf';path.write_bytes(fixture.file([b]))
            lines=run(executable,path,'multipolygons','attributes')
            if work>budget:status(lines,4)
            else:assert 'PASS' in lines and 'INFO_ROWS 1' in lines,(r,lines)
            compared+=1
    return compared


def coordinate_budget(executable):
    # k relations each list one closed 512-coordinate way once: each emits a
    # 512-coordinate ring and examines one candidate, so assembly spends 513*k
    # against 256*(512+k). k=510 fits (261630 <= 261632); k=511 does not
    # (262143 > 261888), though its nesting work alone (511) fits.
    compared=0
    with tempfile.TemporaryDirectory() as tmp:
        for k in (510,511):
            work,budget=513*k,256*(512+k)
            b=fixture.Block();circle(b,511)
            for r in range(k):b.relation(100+r,[(1,10,'outer')],type='multipolygon')
            path=Path(tmp)/f'shared-{k}.osm.pbf';path.write_bytes(fixture.file([b]))
            lines=run(executable,path,'multipolygons','attributes')
            if work>budget:status(lines,4)
            else:assert 'PASS' in lines and f'INFO_ROWS {k}' in lines,(k,lines)
            compared+=1
    return compared


def repeated_way(executable):
    # One closed 2049-coordinate way listed as 4096 outer members expands to
    # 4096 rings of 2049 coordinates (134 MB), against a budget of
    # 256*(2049+4096) coordinates. The device allocator refuses any request over
    # 64 MiB with CUGEO_GEOMETRY_CUDF_ALLOCATION_FAILED, below the context's 256 MiB input
    # limit, so CUGEO_GEOMETRY_CUDF_LIMIT_EXCEEDED shows that the expansion is refused before
    # it is allocated.
    b=fixture.Block();circle(b,2048)
    b.relation(100,[(1,10,'outer')]*4096,type='multipolygon')
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'repeated-way.osm.pbf';path.write_bytes(fixture.file([b]))
        status(run(executable,path,'multipolygons','allocation-cap'),4)
    return 1


def controls(executable):
    path=fixture.FIXTURE/'ordinary-raw.osm.pbf'
    cases=[('', 'attributes',9),('Points','attributes',1),('points','reserved',3),('points','bad-range',1),
           ('points','range-reserved',3),('points','projection-reserved',3),
           ('points','absent',1),('points','duplicate',1),('points','srid',30),
           ('points','resource',4),('points','allocation',17)]
    for layer,mode,code in cases:
        lines=run(executable,path,layer,mode)
        try:status(lines,code)
        except AssertionError as exc:raise AssertionError((layer,mode,code,lines)) from exc
    return len(cases)


def deadline(signum,frame):
    raise TimeoutError(f'OSM PBF oracle pid={os.getpid()} exceeded its execution budget')


def check_group(executable,group):
    manifest=json.loads((fixture.FIXTURE/'manifest.json').read_text());compared=rows=0
    for case in manifest['cases']:
        if case['group']=='invalid-geometry':
            if group not in ('all','invalid'):continue
            for layer in fixture.LAYERS:
                rows+=compare(executable,case,layer,mode='attributes');compared+=1
            data=json.loads((fixture.FIXTURE/case['rows']).read_text())['multipolygons']['rows']
            rows+=compare(executable,case,'multipolygons',mode='admit');compared+=1
            for i,row in enumerate(data):
                if 'geometry_sqlstate' in row:
                    assert row['geometry_sqlstate']=='XX000'
                    status(run(executable,fixture.FIXTURE/(case['name']+'.osm.pbf'),'multipolygons','all',i,1),7)
                else:
                    assert row['geometry_npoints']==4
                    rows+=compare(executable,case,'multipolygons',first=i,count=1)
                compared+=1
            continue
        if group not in ('all',case['group']):continue
        for layer in fixture.LAYERS:
            rows+=compare(executable,case,layer);compared+=1
    if group in ('all','controls'):
        compared+=controls(executable)
        case=next(c for c in manifest['cases'] if c['name']=='ordinary-raw')
        for first,count in ((0,0),(1,1)):
            rows+=compare(executable,case,'points',first=first,count=count);compared+=1
        rows+=compare(executable,case,'points',first=0,count=1,fields=('name','osm_id'));compared+=1
        rows+=compare(executable,case,'points',mode='none');compared+=1
        rows+=compare(executable,case,'points',wide=True);compared+=1
        rows+=compare(executable,case,'lines',fields=('name','z_order','osm_id'),wide=True);compared+=1
    if group in ('all','invalid'):compared+=invalid(executable)
    if group in ('all','capability'):compared+=capability(executable)
    if group in ('all','limits'):compared+=limits(executable)
    assert compared>0
    return compared,rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('executable',type=Path);parser.add_argument('group',choices=(*GROUPS,'all'));args=parser.parse_args()
    budget=50*(len(GROUPS) if args.group=='all' else 1)
    signal.signal(signal.SIGALRM,deadline);signal.setitimer(signal.ITIMER_REAL,budget)
    print(f'RUN oracle pid={os.getpid()} group={args.group} budget={budget}s: checking {fixture.FIXTURE}',flush=True)
    fixture.check()
    with NativeRunner(args.executable) as executable:compared,rows=check_group(executable,args.group)
    print(f'PASS {compared} OSM source comparisons; {rows} selected rows checked')


if __name__=='__main__':main()
