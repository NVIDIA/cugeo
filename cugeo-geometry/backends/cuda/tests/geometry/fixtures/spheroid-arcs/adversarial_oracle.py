# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write external-expected.tsv from PyProj inverse and independent SciPy searches.

Endpoints, eight subintervals per edge and two seeded global numerical
optimizations cross-check minima; this is not a certified global oracle.
"""

from pathlib import Path
from math import cos, sin, radians, degrees, atan2, hypot, pi
from pyproj import Geod
import numpy as np
from scipy.optimize import differential_evolution, minimize_scalar

root=Path(__file__).parent
geod=Geod(ellps='WGS84')

def vector(lon,lat):
    lon,lat=map(radians,(lon,lat))
    return np.array([cos(lat)*cos(lon),cos(lat)*sin(lon),sin(lat)])

def locate(v):
    x,y,z=v
    return degrees(atan2(y,x)),degrees(atan2(z,hypot(x,y)))

def parameterize(first,last):
    u,v=vector(*first),vector(*last)
    n=np.cross(u,v)
    sine=np.linalg.norm(n)
    cosine=float(u@v)
    if first==last:
        return (lambda t: first), None
    theta=atan2(sine,cosine)
    t=np.cross(n,u)/sine
    return (lambda fraction: first if fraction==0 else last if fraction==1
            else locate(cos(fraction*theta)*u+sin(fraction*theta)*t)), (u,v,n/sine)

def intersects(first,second):
    if first is None or second is None: return False
    u,v,n=first
    a,b,m=second
    p=np.cross(n,m)
    for direction in (p,-p):
        if min(float(np.cross(u,direction)@n),float(np.cross(direction,v)@n),
               float(np.cross(a,direction)@m),float(np.cross(direction,b)@m)) > 1e-12:
            return True
    return False

with (root/'external-expected.tsv').open('w') as outs:
    for row in (root/'external-inputs.tsv').read_text().splitlines():
        name,*fields=row.split()
        v=list(map(float,fields))
        pa,arc1=parameterize(v[0:2],v[2:4])
        pb,arc2=parameterize(v[4:6],v[6:8])
        def d(x,y):
            a,b=pa(x)
            c,e=pb(y)
            return geod.inv(a,b,c,e)[2]
        if intersects(arc1,arc2):
            distance=0.
        else:
            solutions=[d(x,y) for x in (0.,1.) for y in (0.,1.)]
            subranges=np.linspace(0,1,9)
            bounds=list(zip(subranges,subranges[1:]))
            for t in (0.,1.):
                for step in bounds:
                    for fn in ((lambda x:d(x,t)),(lambda x:d(t,x))):
                        solutions.append(minimize_scalar(fn,bounds=step,method='bounded',options={'xatol':1e-14}).fun)
            if arc1 is not None and arc2 is not None:
                for seed in (3242,456):
                    fit=differential_evolution(lambda x:d(*x),[(0,1),(0,1)],rng=np.random.default_rng(seed),
                                               tol=2e-14,atol=8e-9,popsize=16,maxiter=500)
                    solutions.append(fit.fun)
            distance=min(solutions)
        print(name,repr(float(distance)),file=outs)
