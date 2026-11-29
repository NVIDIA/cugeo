# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent rational propagation and conditional-Gaussian oracle; tests only."""
from fractions import Fraction as F
import math

def circular_radius(xx,xy,yy):
    from scipy.integrate import quad
    from scipy.optimize import brentq
    if xx==yy==0: return 0.
    # Exact unrounded covariance avoids treating roundoff in a Gram determinant
    # as a negative variance in the independent distribution model.
    scale=max(xx,yy)
    xx,xy,yy=xx/scale,xy/scale,yy/scale
    trace=xx+yy;disc=float((xx-yy)**2+4*xy*xy)
    big=(float(trace)+math.sqrt(disc))*.5
    small=float(xx*yy-xy*xy)/big
    ratio=small/big
    sigma=math.sqrt(float(scale))*math.sqrt(big)
    if ratio==0: return 1.6448536269514722*sigma
    if ratio==1: return math.sqrt(2*math.log(10))*sigma
    def probability(r):
        def integrand(theta):
            c=math.cos(theta);y=r*math.sin(theta)
            return math.sqrt(2/math.pi)*math.exp(-y*y/2)*math.erf(r*c/math.sqrt(2*ratio))*r*c
        split=math.atan(r/math.sqrt(2*ratio))
        left,le=quad(integrand,0,split,epsabs=2e-13,epsrel=2e-13)
        right,re=quad(integrand,split,math.pi/2,epsabs=2e-13,epsrel=2e-13)
        if le+re>2e-11: raise ArithmeticError('conditional Gaussian integration is unresolved')
        return left+right
    lo,hi=1.6448536269514722,math.sqrt(2*math.log(10))
    r=brentq(lambda r:probability(r)-.9,lo-1e-11,hi+1e-11,xtol=2e-13)
    if abs(probability(r)-.9)>3e-11: raise ArithmeticError('circular Gaussian root is unresolved')
    return r*sigma

def covariance_matrix(g,a,q):
    d=g[0]*g[4]-g[1]*g[3]
    if not d: return None
    inv=[g[4]/d,-g[1]/d,-g[3]/d,g[0]/d]
    h=[[inv[0],inv[1],-inv[0]*g[2]-inv[1]*g[5]],
       [inv[2],inv[3],-inv[2]*g[2]-inv[3]*g[5]],[F(0),F(0),F(1)]]
    j=[[row[0]*a[k]+row[1]*a[k+6] for k in range(6)]+row for row in h]
    def noise_at(k,l):
        return q[6*k+l] if k<6 and l<6 else q[36+2*(k-6)+l-6] if 6<=k<8 and 6<=l<8 else q[40] if k==l==8 else F(0)
    return [[sum((j[i][k]*noise_at(k,l)*j[z][l] for k in range(9) for l in range(9)),F(0)) for z in range(3)] for i in range(3)]

def covariance(values,noise):
    c=covariance_matrix(list(map(F,values[8:14])),list(map(F,values[14:26])),list(map(F,noise)))
    if c is None:return None
    return [float(x) for row in c for x in row]+[1.6448536269514722*math.sqrt(float(c[2][2])),circular_radius(c[0][0],c[0][1],c[1][1])]


class Interval:
    """Exact rational closed interval; division must exclude zero."""
    def __init__(self,lo,hi=None):self.lo,self.hi=F(lo),F(lo if hi is None else hi)
    @staticmethod
    def of(value):return value if isinstance(value,Interval) else Interval(value)
    def __add__(self,other):
        other=self.of(other);return Interval(self.lo+other.lo,self.hi+other.hi)
    __radd__=__add__
    def __neg__(self):return Interval(-self.hi,-self.lo)
    def __sub__(self,other):return self+-self.of(other)
    def __rsub__(self,other):return self.of(other)+-self
    def __mul__(self,other):
        other=self.of(other)
        products=[a*b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        return Interval(min(products),max(products))
    __rmul__=__mul__
    def __truediv__(self,other):
        other=self.of(other)
        if other.lo<=0<=other.hi:raise ArithmeticError('input linearization envelope cannot certify invertibility')
        return self*Interval(1/other.hi,1/other.lo)
    def bounds(self):
        def outward(value,direction):return math.nextafter(float(value),direction) if value else 0.
        return [outward(self.lo,-math.inf),outward(self.hi,math.inf)]


def covariance_envelope(values,noise,correction,tolerance):
    """Enclose propagation for every independently admitted G/A component.

    No observed product output enters this enclosure. Exact interval arithmetic
    propagates the input-based derivative qualification box through H^-1 S H^-T.
    A determinant interval containing zero fails this qualification bound.
    """
    slopes=[abs(correction[4])+abs(correction[5]),abs(correction[1])+abs(correction[2])]
    errors=[math.nextafter(tolerance['partials_atol']*slopes[i//3]+tolerance['partials_rtol']*abs(value),math.inf) for i,value in enumerate(values[8:14])]
    g=[Interval(F(value)-F(error),F(value)+F(error)) for value,error in zip(values[8:14],errors)]
    a=[Interval(F(value)-F(tolerance['pixels_atol']),F(value)+F(tolerance['pixels_atol'])) if i in (4,5,7,8) else Interval(value) for i,value in enumerate(values[14:26])]
    q=list(map(F,noise))
    determinant=g[0]*g[4]-g[1]*g[3]
    c=covariance_matrix(g,a,q)
    return dict(covariance=[v.bounds() if isinstance(v,Interval) else Interval(v).bounds() for row in c for v in row],horizontal_determinant=determinant.bounds())
