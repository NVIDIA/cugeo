# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent radius fixture model; generate writes inputs, expectations and Point certificates.

Fixed-point interval composite Simpson integration certifies meridian distances.
All arithmetic rounds outwards on a 192-bit fractional grid. On the complex
1/4-radian disk, |sin(z)|<2, e²<.007, and |M(z)|<2e7; Cauchy's bound gives
|M''''|<24*2e7*256<1.3e11. Composite Simpson error is at most that bound times
width^5/(180*n^4). Machin/Taylor tails and every arithmetic rounding are enclosed.
The independently authored general interior example uses PyProj/SciPy only as
a numerical cross-check; it supplies no certified Point sample to the CUDA seam.
"""
from pathlib import Path
from fractions import Fraction as F
from math import factorial, isqrt, nextafter, inf
import json

ROOT=Path(__file__).parent
BITS=192
SCALE=1<<BITS

def ceildiv(n,d): return -((-n)//d)
class I:
    def __init__(self,value=0,hi=None):
        if hi is not None: self.lo,self.hi=value,hi
        else:
            value=F(value)
            self.lo=value.numerator*SCALE//value.denominator
            self.hi=ceildiv(value.numerator*SCALE,value.denominator)
    def __add__(self,b):
        if not isinstance(b,I): b=I(b)
        return I(self.lo+b.lo,self.hi+b.hi)
    __radd__=__add__
    def __neg__(self): return I(-self.hi,-self.lo)
    def __sub__(self,b): return self+-b if isinstance(b,I) else self+I(-b)
    def __rsub__(self,b): return I(b)+-self
    def __mul__(self,b):
        if not isinstance(b,I): b=I(b)
        products=[a*c for a in (self.lo,self.hi) for c in (b.lo,b.hi)]
        return I(min(products)//SCALE,ceildiv(max(products),SCALE))
    __rmul__=__mul__
    def __truediv__(self,b):
        if not isinstance(b,I): b=I(b)
        assert b.lo>0
        return I((self.lo*SCALE)//(b.hi if self.lo>=0 else b.lo),
                 ceildiv(self.hi*SCALE,b.hi if self.hi<=0 else b.lo))
    def sqrt(self):
        assert self.lo>=0
        return I(isqrt(self.lo*SCALE),isqrt(self.hi*SCALE)+1)

def atan_inverse(n):
    x=I(F(1,n)); power=x; total=x
    for k in range(1,170):
        power=power*x*x
        term=power/I(2*k+1)
        total=total-term if k%2 else total+term
    tail=ceildiv(SCALE,n**341*341)
    return total+I(-tail,tail)
PI=16*atan_inverse(5)-4*atan_inverse(239)
FLATTENING=I(F(10**9,298257223563))
E2=FLATTENING*(2-FLATTENING)

def trig(x,cosine=False):
    assert max(abs(x.lo),abs(x.hi))<2*SCALE
    term=I(1) if cosine else x
    total=term
    for k in range(1,51):
        term=-(term*x*x)/I((2*k-1)*(2*k) if cosine else (2*k)*(2*k+1))
        total=total+term
    degree=102 if cosine else 103
    tail=ceildiv((2**degree)*SCALE,factorial(degree))
    return total+I(-tail,tail)

def meridian(low,high,n=256):
    low,high=sorted((F(low),F(high)))
    a=I(low)*PI/I(180); width=I(high-low)*PI/I(180)
    total=I(0)
    for j in range(n+1):
        phi=a+width*I(F(j,n))
        sine=trig(phi)
        q=I(1)-E2*sine*sine
        metric=I(6378137)*(I(1)-E2)/(q*q.sqrt())
        total=total+metric*I(1 if j in (0,n) else 4 if j%2 else 2)
    integral=total*width/I(3*n)
    error=I(130000000000)*width*width*width*width*width/I(180*n**4)
    return integral+I(-error.hi,error.hi)

def as_double(x,up):
    exact=F(x,SCALE)
    value=float(exact)
    if (F(value)<exact if up else F(value)>exact): value=nextafter(value,inf if up else -inf)
    return value

def inputs():
    p=(1.852,10.529)
    north=((1.852,10.673),(1.706,10.673))
    east=((1.998,10.383),(1.998,10.529))
    return [
        {'name':'rotated-native-multiline','atoms':[(p,p,*north),(p,p,*east)],'model':'north','latitudes':[10.529,10.673]},
        {'name':'authored-equator-interior','atoms':[((0.,.002),(0.,.002),(-.003,0.),(.003,0.))],'model':'meridian','latitudes':[0.,.002]},
        {'name':'authored-separated-arcs','atoms':[((0.,10.),(0.,10.01),(0.,10.02),(0.,10.03))],'model':'meridian','latitudes':[10.01,10.02]},
        {'name':'authored-positive-tiny','atoms':[((0.,2**-45),(0.,2**-45),(-.001,0.),(.001,0.))],'model':'meridian','latitudes':[0.,2**-45]},
        {'name':'authored-crossing','atoms':[((-.01,0.),(.02,0.),(0.,-.03),(0.,.04))],'model':'zero','latitudes':[0.,0.]},
        {'name':'authored-long-collinear-equator','atoms':[((-.09,0.),(-.09,0.),(0.,0.),(31.5,0.))],'model':'equator','longitudes':[-.09,0.]},
        {'name':'authored-ellipsoid-interior','atoms':[((12.25,38.75),(12.25,38.75),(-3.5,28.25),(40.125,47.75))],'model':'numerical'},
    ]

def certificates(shapes):
    pairs=set()
    for shape in shapes:
        if 'latitudes' in shape: pairs.add(tuple(sorted(shape['latitudes'])))
        for a,b,c,d in shape['atoms']:
            for p in (a,b):
                for q in (c,d):
                    if p[0]==q[0]: pairs.add(tuple(sorted((p[1],q[1]))))
    result=[]
    for low,high in sorted(pairs):
        bound=meridian(low,high) if low!=high else I(0)
        result.append({'latitudes':[low,high],'lower':as_double(bound.lo,False),'upper':as_double(bound.hi,True),
                       'fixed_lower':str(bound.lo),'fixed_upper':str(bound.hi),'fractional_bits':BITS})
    return result

def numerical(shape):
    import numpy as np
    from scipy.optimize import minimize_scalar
    from pyproj import Geod
    p,_,a,b=shape['atoms'][0]
    def vector(ll):
        lon,lat=np.radians(ll)
        return np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    u,v=vector(a),vector(b)
    theta=np.arctan2(np.linalg.norm(np.cross(u,v)),u@v)
    w=np.cross(np.cross(u,v),u); w/=np.linalg.norm(w)
    def locate(t):
        v=np.cos(theta*t)*u+np.sin(theta*t)*w
        return np.degrees(np.arctan2(v[1],v[0])),np.degrees(np.arctan2(v[2],np.hypot(v[0],v[1])))
    geod=Geod(ellps='WGS84')
    def distance(t): return geod.inv(*p,*locate(t))[2]
    fits=[minimize_scalar(distance,bounds=(j/32,(j+1)/32),method='bounded',options={'xatol':1e-15}) for j in range(32)]
    best=min(fits,key=lambda fit:fit.fun)
    assert 0<best.x<1 and min(distance(0),distance(1))>best.fun+1
    pv=vector(p)
    spherical=np.arctan2(w@pv,u@pv)/theta
    assert abs(best.x-spherical)>1e-8
    return {'minimum':best.fun,'fraction':best.x,'spherical_fraction':float(spherical),
            'spherical_witness_distance':distance(spherical)}

def generate():
    shapes=inputs(); certs=certificates(shapes)
    point=shapes[0]['atoms'][0][0]
    east=shapes[0]['atoms'][1][2]
    phi=I(F(point[1]))*PI/I(180)
    delta=I(F(east[0])-F(point[0]))*PI/I(180)
    sine=trig(phi)
    plane=I(6378137)/(I(1)-E2*sine*sine).sqrt()*trig(phi,True)*trig(delta)
    assert as_double(plane.lo,False)>15950
    by_pair={tuple(row['latitudes']):row for row in certs}
    rows=[]
    for shape in shapes:
        name=shape['name']
        if shape['model']=='zero': choices=[('zero',0.,True,'within',False)]
        elif shape['model']=='equator':
            low,high=map(F,shape['longitudes'])
            distance=I(6378137)*I(high-low)*PI/I(180)
            choices=[('below',5000.,False,'outside',False),('above',12000.,True,'within',False)]
            assert F(5000)<F(distance.lo,SCALE) and F(12000)>F(distance.hi,SCALE)
        elif shape['model']=='numerical':
            shape['numerical']=numerical(shape)
            d=shape['numerical']['minimum']
            choices=[('below',d-1.,False,'outside',False),('above',d+1.,True,'within',False),
                     ('near-above',d+.02,True,'refine',True)]
        else:
            cert=by_pair[tuple(sorted(shape['latitudes']))]
            lo,hi=cert['lower'],cert['upper']
            assert nextafter(lo,inf)==hi
            choices=[('below',lo-1e-4,False,'outside',False),('above',hi+1e-4,True,'within',False),
                     ('adjacent-below',nextafter(lo,-inf),False,'outside',False),
                     ('adjacent-floor',lo,False,'refine',True),('adjacent-ceiling',hi,True,'within',False)]
            if name=='rotated-native-multiline': choices.append(('native',15950.,True,'within',False))
            if name=='authored-positive-tiny': choices=[('zero-radius',0.,False,'outside',False),*choices[2:]]
            for _,r,truth,_,_ in choices:
                assert (F(r)<F(int(cert['fixed_lower']),SCALE)) if not truth else (F(r)>=F(int(cert['fixed_upper']),SCALE))
        for suffix,r,truth,verdict,require_refine in choices:
            rows.append({'name':name+'-'+suffix,'shape':name,'radius':r,'truth':truth,'fine':verdict,'require_refine':require_refine,
                         'topology':'intersects' if shape['model']=='zero' else 'disjoint'})
    (ROOT/'inputs.json').write_text(json.dumps(inputs(),indent=2)+'\n')
    (ROOT/'expectations.json').write_text(json.dumps({'shapes':shapes,'cases':rows},indent=2)+'\n')
    (ROOT/'certified_points.json').write_text(json.dumps(certs,indent=2)+'\n')
    (ROOT/'proofs.json').write_text(json.dumps({
        'native_distance_defect': {
            'observation': 'native-observation.json',
            'provenance': 'native-capture-manifest.json',
            'reason': 'Native Distance exceeds a feasible vertex distance certified by the independent meridian integral.',
            'feasible_upper_meters': by_pair[tuple(shapes[0]['latitudes'])]['upper']},
        'north': 'North arc latitude is at least its equal endpoint latitudes; the first endpoint attains the meridian lower bound.',
        'east_plane_lower_meters': as_double(plane.lo,False),
        'interior': 'The equator arc contains the meridian foot at fraction 1/2; separated meridians attain their latitude gap at endpoints.',
        'equator': 'The collinear equator arc lies east of the Point; its first endpoint attains a*delta_longitude in radians.',
        'zero': 'Equatorial and meridional arcs contain (0,0) strictly inside both intervals.'},indent=2)+'\n')
    print('generated',len(rows),'radii;',len(certs),'independent meridian certificates')

if __name__=='__main__': generate()
