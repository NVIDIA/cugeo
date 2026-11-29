# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate deterministic independent near-parallel/global inputs in external-inputs.tsv."""

from pathlib import Path
from math import cos, sin, radians, degrees, atan2, hypot, sqrt
from random import Random

root = Path(__file__).parent
rng=Random(3242)

def cross(a,b):
    return a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def unit(v):
    m=sqrt(dot(v,v))
    return tuple(x/m for x in v)

def to_vector(lon,lat):
    lon,lat=map(radians,(lon,lat))
    return cos(lat)*cos(lon),cos(lat)*sin(lon),sin(lat)

def to_lonlat(v):
    x,y,z=v
    return degrees(atan2(y,x)),degrees(atan2(z,hypot(x,y)))

def course(center, course_angle):
    v=to_vector(*center)
    west=unit(cross(v,(0.,0.,1.)))
    north=unit(cross(west,v))
    angle=radians(course_angle)
    t=tuple(cos(angle)*a+sin(angle)*b for a,b in zip(west,north))
    return v,t,unit(cross(v,t))

def frame_at(frame, radians_along, radians_offset):
    v,t,n=frame
    along=tuple(cos(radians_along)*a+sin(radians_along)*b for a,b in zip(v,t))
    return to_lonlat(tuple(cos(radians_offset)*a+sin(radians_offset)*b for a,b in zip(along,n)))

rows=[]
for i,(lon,lat,azimuth) in enumerate([(73.,23.,35.),(-122.,45.,9.),(179.8,78.,65.),(2.,-84.,15.)]):
    frame=course((lon,lat),azimuth)
    for j,length in enumerate([.008,.05,.2,1.,8.,50.]):
        extent=radians(length/2)
        gap=radians(0.00010 if j%2 else 0.00003)
        a,b=frame_at(frame,-extent,0),frame_at(frame,extent,0)
        c,d=frame_at(frame,-extent*.99,gap),frame_at(frame,extent*1.01,gap*1.02)
        rows.append((f'tilted-{i}-{j}',a,b,c,d))
for i in range(64):
    frame=course((rng.uniform(-180,180),rng.uniform(-85,85)),rng.uniform(0,360))
    frame2=course((rng.uniform(-180,180),rng.uniform(-85,85)),rng.uniform(0,360))
    extent=radians(rng.uniform(0.06,87.))
    extent2=radians(rng.uniform(0.06,87.))
    a,b=frame_at(frame,-extent,0),frame_at(frame,extent,0)
    c,d=frame_at(frame2,-extent2,0),frame_at(frame2,extent2,0)
    rows.append((f'global-{i}',a,a if i%3==1 else b,c,d))
with (root/'external-inputs.tsv').open('w') as out:
    for name,a,b,c,d in rows:
        print(name,*a,*b,*c,*d,file=out)
