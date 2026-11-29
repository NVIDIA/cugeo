# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent 90-digit analytical model; writes analytic-inputs/expected.tsv.

Inputs are exact binary64 degree angles. Distances integrate the WGS84
meridional metric; pole minima use high-precision Cartesian plane extrema.
No product code or reference engine source is imported.
"""
from pathlib import Path
import mpmath as mp

mp.mp.dps = 90
root = Path(__file__).parent
major = mp.mpf(6378137)
f = 1/mp.mpf('298.257223563')
e2 = f*(2-f)

def meridian(low,high):
    low,high = sorted((mp.mpf(low)*mp.pi/180,mp.mpf(high)*mp.pi/180))
    return mp.quad(lambda x: major*(1-e2)/(1-e2*mp.sin(x)**2)**mp.mpf('1.5'),[low,high])

cases = []
def point_arc(name,p,a,b,result):
    cases.append((name,p,p,a,b,result))

def arc_arc(name,a,b,c,d,result):
    cases.append((name,a,b,c,d,result))

point_arc('equator-interior',(0,60),(-20,0),(20,0),meridian(0,60))
point_arc('equator-interior-dateline',(180,60),(160,0),(-160,0),meridian(0,60))
point_arc('equator-interior-reverse',(0,60),(20,0),(-20,0),meridian(0,60))
point_arc('equator-pole-flat',(0,90),(-20,0),(20,0),meridian(0,90))
point_arc('north-endpoint',(71.852,10.529),(71.852,10.673),(71.706,10.673),meridian(10.529,10.673))
point_arc('north-endpoint-reversed',(71.852,10.529),(71.706,10.673),(71.852,10.673),meridian(10.529,10.673))
point_arc('short-arc-interior',(55,1e-8),(55-4e-8,0),(55+4e-8,0),meridian(0,1e-8))
point_arc('polar-arc-interior',(0,90),(-10,80),(10,80),meridian(mp.degrees(mp.atan(mp.tan(mp.radians(80))/mp.cos(mp.radians(10)))),90))
point_arc('intersect-interior',(5,0),(0,0),(10,0),mp.mpf(0))
arc_arc('separated-meridians',(-42,25),(-42,44),(-42,46),(-42,60),meridian(44,46))
arc_arc('equator-cross',(-2,0),(2,0),(0,-2),(0,2),mp.mpf(0))
arc_arc('equator-long-near',(1,0),(41,0),(1,1e-3),(41,1e-3),meridian(0,1e-3))
arc_arc('equator-short-near',(1,0),(1.01,0),(1,1e-4),(1.01,1e-4),meridian(0,1e-4))
arc_arc('equator-medium-near',(1,0),(1.1,0),(1,1e-4),(1.1,1e-4),meridian(0,1e-4))
arc_arc('equator-longer-near',(1,0),(2,0),(1,1e-4),(2,1e-4),meridian(0,1e-4))
arc_arc('arc-stub',(0,0),(1e-6,0),(0,1e-6),(0,2e-6),meridian(0,1e-6))
arc_arc('pole-complement',(0,70),(0,89.99),(180,89.99),(180,60),meridian(89.99,90)*2)
arc_arc('long-dateline',(155,0),(-155,0),(156,10),(-156,10),meridian(0,10))
arc_arc('disjoint-global',(30,0),(50,0),(30,70),(50,70),meridian(0,70))

from math import nextafter, inf

def vector(p):
    lon,lat=[mp.mpf(x)*mp.pi/180 for x in p]
    return mp.matrix([mp.cos(lat)*mp.cos(lon),mp.cos(lat)*mp.sin(lon),mp.sin(lat)])

def cross(a,b):
    return mp.matrix([a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]])

def north_pole_minimum(a,b):
    u,v=vector(a),vector(b)
    n=cross(u,v)
    n=n/mp.norm(n)
    p=mp.matrix([0,0,1])-n*n[2]
    p=p/mp.norm(p)
    lat=max(mp.mpf(a[1]),mp.mpf(b[1]))
    if (cross(u,p).T*n)[0]>=0 and (cross(p,v).T*n)[0]>=0:
        lat=max(lat,mp.atan2(p[2],mp.sqrt(p[0]**2+p[1]**2))*180/mp.pi)
    return meridian(lat,90)

for name,a,b in [
    ('unique-near-antipodal-pole',(21.,37.),(-158.999999,-37.000001)),
    ('unique-adjacent-antipodal-pole',(21.,37.),(nextafter(-159.,inf),-37.)),
    ('opposite-dateline-pole',(180.,12.),(-180.,14.)),
]:
    point_arc(name,(47.,90.),a,b,north_pole_minimum(a,b))
point_arc('adjacent-short-equator',(55.,1.),(nextafter(55.,-inf),0.),(nextafter(55.,inf),0.),meridian(0,1))
point_arc('unique-adjacent-half-equator',(0.,60.),(nextafter(-90.,0.),0.),(90.,0.),meridian(0,60))
for height in (1e-8,1e-11,1e-20,5e-324):
    arc_arc(f'positive-gap-{height}',(-20.,0.),(20.,0.),(-10.,height),(10.,height),meridian(0,height))
point_arc('opposite-pole-extremum',(0.,-90.),(-30.,80.),(150.,80.),meridian(-90,80))
point_arc('exact-pole-extremum',(73.,90.),(-30.,80.),(150.,80.),mp.mpf(0))

with (root/'analytic-inputs.tsv').open('w') as inputs, (root/'analytic-expected.tsv').open('w') as outputs:
    for name,p,q,r,s,result in cases:
        print(name,*p,*q,*r,*s,file=inputs)
        if result is not None:
            print(name,mp.nstr(result,30),file=outputs)
