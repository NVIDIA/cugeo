# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import json,math,struct

root=Path(__file__).parent
empty=()
nan=math.nan
line_zm=((181.,91.,2.,3.),(-541.,-271.,4.,5.))
polygon=((181.,91.),(183.,91.),(183.,93.),(181.,93.),(181.,91.))
cases={
 'line-zm':(2,3,line_zm),
 'polygon-z':(3,1,(((181.,91.,2.),(183.,91.,3.),(183.,93.,4.),(181.,93.,5.),(181.,91.,2.)),
                     ((181.5,91.5,6.),(182.,91.5,7.),(182.,92.,8.),(181.5,92.,9.),(181.5,91.5,6.)))),
 'multipoint-m':(4,2,((1,2,(nan,nan,nan)),(1,2,(380.,-380.,3.)),(1,2,(-380.,380.,-4.)))),
 'multiline-empty-first':(5,0,((2,0,empty),(2,0,((180.,90.),(181.,91.))),(2,0,((0.,-90.),(1.,-91.))))),
 'multipolygon':(6,0,((3,0,empty),(3,0,(polygon,)),(3,0,(((361.,361.),(363.,361.),(363.,363.),(361.,363.),(361.,361.)),)))),
 'collection-zm':(7,3,((1,3,(nan,nan,nan,nan)),(2,3,line_zm),(7,3,((4,3,((1,3,(180.,90.,1.,2.)),(1,3,(181.,91.,2.,3.)))),)))),
 'empty-collection':(7,0,empty),
 'empty-polygon':(3,0,empty),
 'null-line':None,
 'signed-zero':(2,0,((-0.,-0.),(0.,0.))),
}
crs={'default':0,'nad83':4269,'wgs84':4326}


def fold(x):
    if not math.isfinite(x) or -180.<=x<=180.:
        return x
    remainder=math.fmod(x,360.)
    if remainder>180.:
        return remainder-360.
    if remainder< -180.:
        return remainder+360.
    return remainder


def cast_position(position):
    longitude,latitude,*extra=position
    lon,lat=fold(longitude),fold(latitude)
    if lat>90.: lat=180.-lat
    if lat< -90.: lat=-180.-lat
    return (lon,lat,*extra)


def ewkb(geometry,srid=0,cast=False):
    family,axes,body=geometry
    kind=family | (0x80000000 if axes&1 else 0) | (0x40000000 if axes&2 else 0)
    if srid: kind|=0x20000000
    header=struct.pack('<BI',1,kind)+(struct.pack('<I',srid) if srid else b'')
    def position(point):
        assert len(point)==2+bool(axes&1)+bool(axes&2)
        value=cast_position(point) if cast else point
        return struct.pack('<'+'d'*len(value),*value)
    def line(points):
        return struct.pack('<I',len(points))+b''.join(position(point) for point in points)
    if family==1:
        return header+position(body)
    if family==2:
        return header+line(body)
    return (header+struct.pack('<I',len(body))+
            b''.join(line(item) if family==3 else ewkb(item,0,cast) for item in body))


received=[json.loads(line) for line in (root/'geography-family-casts.jsonl').read_text().splitlines()]
keys=[(name,tag) for name in sorted(cases) for tag in sorted(crs)]
assert len(received)==len(keys)
values=[]
for row,(name,tag) in zip(received,keys):
    assert (row['id'],row['crs_label'])==(name,tag)
    original=cases[name]
    if original is None:
        assert row['input'] is None and row['result'] is None
        src,result=None,None
    else:
        src=ewkb(original,crs[tag]).hex()
        result=ewkb(original,crs[tag] or 4326,True).hex()
        assert row['input']==src, (name,tag,'input',row['input'],src)
        assert row['result']==result, (name,tag,'result',row['result'],result)
    values.append({'id':name,'crs_label':tag,'input':src,'expected':result})
(root/'geography-family-casts-independent.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in values))
print(len(values),'native raw and independently encoded geography cast rows agree byte for byte')
