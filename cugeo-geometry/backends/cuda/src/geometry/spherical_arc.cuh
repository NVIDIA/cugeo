// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_threshold_numeric.cuh"
#include "rounded_trig.cuh"

namespace cugeo_geometry_cuda::geometry::spherical_arc {

struct LonLat { double lon, lat; };

/// Unavailable topology ascends in priority: unresolved, antipodal, invalid.
enum class State { disjoint, intersects, unresolved, antipodal, invalid };

/// Ordered closest locations on two closed minor great-circle arcs, or a Point
/// and an arc. angle is in radians; locations are longitude/latitude degrees.
/// intersects proves exact topology zero and carries no location. disjoint
/// carries approximate spherical minimizers, not an ellipsoidal minimum. Other states
/// carry no usable metric. NULL, EMPTY, SRID, element IDs and pair reduction belong
/// to the caller. Ties select the first candidate; no allocation or synchronization.
struct Closest {
    State state;
    double angle;
    LonLat left, right;
};

namespace detail {

struct Bound {
    double lo, hi;
    __device__ Bound(double x = 0) : lo(x), hi(x) {}
    __device__ Bound(double l, double h) : lo(l), hi(h) {}
};
__device__ inline Bound operator+(Bound a, Bound b) {
    return {__dadd_rd(a.lo, b.lo), __dadd_ru(a.hi, b.hi)};
}
__device__ inline Bound operator-(Bound a) { return {-a.hi, -a.lo}; }
__device__ inline Bound operator-(Bound a, Bound b) { return a + -b; }
__device__ inline Bound operator*(Bound a, Bound b) {
    return {fmin(fmin(__dmul_rd(a.lo,b.lo), __dmul_rd(a.lo,b.hi)),
                 fmin(__dmul_rd(a.hi,b.lo), __dmul_rd(a.hi,b.hi))),
            fmax(fmax(__dmul_ru(a.lo,b.lo), __dmul_ru(a.lo,b.hi)),
                 fmax(__dmul_ru(a.hi,b.lo), __dmul_ru(a.hi,b.hi)))};
}
__device__ inline Bound square(Bound a) {
    return {a.lo<=0 && a.hi>=0 ? 0 : fmin(__dmul_rd(a.lo,a.lo),__dmul_rd(a.hi,a.hi)),
            fmax(__dmul_ru(a.lo,a.lo),__dmul_ru(a.hi,a.hi))};
}
template<class T> struct Vec { T x, y, z; };
template<class T> __device__ inline Vec<T> cross(Vec<T> a, Vec<T> b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
template<class T> __device__ inline T dot(Vec<T> a, Vec<T> b) {
    return (a.x*b.x+a.y*b.y)+a.z*b.z;
}
template<class T> __device__ inline Vec<T> neg(Vec<T> a) { return {-a.x,-a.y,-a.z}; }
__device__ inline double norm(Vec<double> a) { return hypot(hypot(a.x,a.y),a.z); }
__device__ inline Vec<double> unit(Vec<double> a) {
    const double n = norm(a);
    return {a.x/n,a.y/n,a.z/n};
}
__device__ inline double angle(Vec<double> a, Vec<double> b) {
    return rounded_trig::atan2(norm(cross(a,b)),dot(a,b));
}

__device__ inline void trig_bounds(rounded_trig::DD degrees, Bound& s, Bound& c);

__device__ inline void trig(double degrees, double& s, double& c, Bound& bs, Bound& bc) {
    const int q = degrees > 135 ? 2 : degrees > 45 ? 1 : degrees < -135 ? -2 : degrees < -45 ? -1 : 0;
    const double r = degrees - 90*q;
    trig_bounds({degrees,0},bs,bc);
    const double t = r*0x1.1df46a2529d39p-6;
    const double sn = rounded_trig::sin(t), cs = rounded_trig::cos(t);
    switch ((q+4)%4) {
        case 0: s=sn; c=cs; break;
        case 1: s=cs; c=-sn; break;
        case 2: s=-sn; c=-cs; break;
        default: s=-cs; c=sn; break;
    }
}

struct Position {
    LonLat ll;
    Vec<double> v;
    Vec<Bound> box;
};
__device__ inline bool valid(LonLat p) {
    return isfinite(p.lon) && isfinite(p.lat) && fabs(p.lon)<=180 && fabs(p.lat)<=90;
}
__device__ inline Position position(LonLat p) {
    if (p.lon == 180) p.lon = -180;
    if (fabs(p.lat) == 90) p.lon = 0;
    double sl,cl,sp,cp;
    Bound bsl,bcl,bsp,bcp;
    trig(p.lon,sl,cl,bsl,bcl);
    trig(p.lat,sp,cp,bsp,bcp);
    return {p,{cp*cl,cp*sl,sp},{bcp*bcl,bcp*bsl,bsp}};
}
__device__ inline bool same(LonLat a, LonLat b) { return a.lon==b.lon && a.lat==b.lat; }
__device__ inline bool nonzero(Bound x) { return x.lo>0 || x.hi<0; }
__device__ inline bool nonzero(Vec<Bound> x) { return nonzero(x.x)||nonzero(x.y)||nonzero(x.z); }

struct Arc {
    Position a,b;
    Vec<double> n;
    Vec<Bound> bn;
    State state;
    Bound meridian_degrees;
    int normal_exponent;
};

__device__ inline void trig_sum(rounded_trig::DD degrees, double& s, double& c) {
    using namespace rounded_trig;
    const int q=static_cast<int>(rint(degrees.hi/90));
    const DD r=add(degrees,{-90.0*q,0});
    const DD x=mul(r,DD{0x1.1df46a2529d39p-6,0x1.5c1d8becdd291p-62});
    const SinCos sc=sincos_dd(x.hi);
    const double sr=add(sc.s,mul(sc.c,x.lo)).hi, cr=add(sc.c,neg(mul(sc.s,x.lo))).hi;
    switch ((q+8)%4) {
        case 0: s=sr; c=cr; break;
        case 1: s=cr; c=-sr; break;
        case 2: s=-sr; c=-cr; break;
        default: s=-cr; c=sr; break;
    }
}

__device__ inline void trig_bounds(rounded_trig::DD degrees, Bound& s, Bound& c) {
    using namespace rounded_trig;
    const int q=static_cast<int>(rint(degrees.hi/90));
    const Bound r=(Bound(degrees.hi)-Bound(90.0*q))+Bound(degrees.lo);
    const Bound radians{__ddiv_rd(0x1.921fb54442d18p+1,180.0),
                        __ddiv_ru(0x1.921fb54442d19p+1,180.0)};
    const Bound x=r*radians;
    const Bound z=-(x*x);
    Bound ts=x,tc(1),ss=ts,cc=tc;
    for (int k=1;k<=15;++k) {
        const double ds=(2*k)*(2*k+1),dc=(2*k-1)*(2*k);
        ts=ts*z*Bound(__ddiv_rd(1.0,ds),__ddiv_ru(1.0,ds));
        tc=tc*z*Bound(__ddiv_rd(1.0,dc),__ddiv_ru(1.0,dc));
        ss=ss+ts; cc=cc+tc;
    }
    // On |x|<1 the omitted sine tail is <= |x|*2^-117;
    // the cosine tail is <= 2^-117. Relative sine error preserves short arcs.
    const double sine_error=__dmul_ru(fmax(fabs(x.lo),fabs(x.hi)),0x1p-117);
    ss=ss+Bound(-sine_error,sine_error); cc=cc+Bound(-0x1p-117,0x1p-117);
    if (r.lo==0 && r.hi==0) { ss=Bound(0); cc=Bound(1); }
    switch ((q+8)%4) {
        case 0: s=ss; c=cc; break;
        case 1: s=cc; c=-ss; break;
        case 2: s=-ss; c=-cc; break;
        default: s=-cc; c=ss; break;
    }
}

__device__ inline Vec<Bound> normal_bounds(LonLat a,LonLat b) {
    using namespace rounded_trig;
    const DD delta=two_sum(b.lon,-a.lon);
    if (__dmul_rn(__dmul_rn(delta.hi,0.5),2.0)!=delta.hi ||
        __dmul_rn(__dmul_rn(delta.lo,0.5),2.0)!=delta.lo)
        return {Bound(-1,1),Bound(-1,1),Bound(-1,1)};
    Bound sd,cd,sh,ch,sa,ca,sb,cb,sl,cl,sy,unused;
    trig_bounds(delta,sd,cd);
    trig_bounds(mul(delta,0.5),sh,ch);
    trig_bounds({a.lat,0},sa,ca); trig_bounds({b.lat,0},sb,cb);
    trig_bounds({a.lon,0},sl,cl);
    const bool close=cd.hi>=0;
    trig_bounds(two_sum(a.lat,close ? -b.lat : b.lat),sy,unused);
    const Bound x=-sa*cb*sd;
    const Bound y=close ? sy-Bound(2)*sa*cb*square(sh) : -sy+Bound(2)*sa*cb*square(ch);
    return {cl*x-sl*y,sl*x+cl*y,ca*cb*sd};
}

// In the first longitude's frame, n_y = sin(phi_a-phi_b) -
// 2 sin(phi_a) cos(phi_b) sin(delta/2)^2. Near opposite longitudes, use
// -sin(phi_a+phi_b) + 2 sin(phi_a) cos(phi_b) cos(delta/2)^2 instead.
// Small angle sums/differences retain their low word before trigonometry;
// subtracting rounded Cartesian vectors loses it on short or almost-pi arcs.
__device__ inline Vec<double> stable_normal(LonLat a, LonLat b) {
    using namespace rounded_trig;
    const DD delta=two_sum(b.lon,-a.lon);
    double sd,cd,sh,ch,sa,ca,sb,cb,sl,cl,sy,unused;
    trig_sum(delta,sd,cd);
    trig_sum(mul(delta,0.5),sh,ch);
    trig_sum({a.lat,0},sa,ca);
    trig_sum({b.lat,0},sb,cb);
    trig_sum({a.lon,0},sl,cl);
    trig_sum(two_sum(a.lat,cd>=0 ? -b.lat : b.lat),sy,unused);
    const double x=-sa*cb*sd;
    const double y=cd>=0 ? sy-2*sa*cb*sh*sh : -sy+2*sa*cb*ch*ch;
    return {cl*x-sl*y,sl*x+cl*y,ca*cb*sd};
}

namespace t = geography::threshold;
using t::Ball;
using WideVector = Vec<Ball>;

__device__ inline Ball wrap_longitude(Ball dl) {
    if (dl.center.hi>180 || (dl.center.hi==180 && dl.center.lo>0)) return t::subtract(dl,t::exact(360));
    if (dl.center.hi<-180 || (dl.center.hi==-180 && dl.center.lo<0)) return t::add(dl,t::exact(360));
    return dl;
}
__device__ inline Ball longitude(double a,double b) {
    return wrap_longitude({rounded_trig::two_sum(b,-a),0});
}
__device__ inline Ball sine(Ball degrees,int exponent=0) {
    if (degrees.center.hi>90) degrees=t::subtract(t::exact(180),degrees);
    if (degrees.center.hi<-90) degrees=t::subtract(t::exact(-180),degrees);
    if (degrees.center.hi==0 && degrees.center.lo==0 && degrees.error==0) return t::exact(0);
    if (fabs(degrees.center.hi)==90 && degrees.center.lo==0 && degrees.error==0)
        return t::exact(ldexp(copysign(1.,degrees.center.hi),exponent));
    return t::sine_degrees(t::add(degrees,degrees),exponent);
}
__device__ inline Ball cosine(Ball degrees) {
    if (degrees.center.hi<0) degrees=t::negate(degrees);
    return sine(t::subtract(t::exact(90),degrees));
}
__device__ inline Ball dot(WideVector a, WideVector b) {
    return t::add(t::add(t::multiply(a.x,b.x),t::multiply(a.y,b.y)),t::multiply(a.z,b.z));
}
__device__ inline WideVector cross(WideVector a, WideVector b) {
    return {t::subtract(t::multiply(a.y,b.z),t::multiply(a.z,b.y)),
            t::subtract(t::multiply(a.z,b.x),t::multiply(a.x,b.z)),
            t::subtract(t::multiply(a.x,b.y),t::multiply(a.y,b.x))};
}
__device__ inline WideVector position(LonLat p,double origin,int z_scale=0) {
    const auto cp=t::latitude_cosine(p.lat), dl=longitude(origin,p.lon);
    return {t::multiply(cp,cosine(dl)),t::multiply(cp,sine(dl)),sine(t::exact(p.lat),z_scale)};
}
struct ScaledNormal { WideVector value; int exponent; };

__device__ inline ScaledNormal scaled_normal(LonLat a,LonLat b) {
    const auto dl=longitude(a.lon,b.lon);
    const bool close=fabs(dl.center.hi)<=90;
    const Ball complement=close ? dl : t::subtract(t::exact(copysign(180.,dl.center.hi)),dl);
    const Ball latitude{rounded_trig::two_sum(a.lat,close ? -b.lat : b.lat),0};
    const double width=fmax(t::magnitude(complement),t::magnitude(latitude));
    const int exponent=width>0 && width<1 ? -ilogb(width) : 0;
    const auto sd=sine(dl,exponent), sh=t::sine_degrees(complement,0);
    const auto sh_scaled=t::sine_degrees(complement,exponent);
    const auto sa=sine(t::exact(a.lat)), ca=t::latitude_cosine(a.lat), cb=t::latitude_cosine(b.lat);
    const auto sxcb=t::multiply(sa,cb);
    const Ball dx=t::negate(t::multiply(sxcb,sd));
    const auto dy=t::subtract(sine(latitude,exponent),
                             t::multiply(t::multiply(t::exact(2),sxcb),t::multiply(sh,sh_scaled)));
    const auto dz=t::multiply(t::multiply(ca,cb),sd);
    return {{dx,close ? dy : t::negate(dy),dz},exponent};
}

static __device__ __noinline__ bool recover_normal(LonLat a,LonLat b,Vec<double>& n,Vec<Bound>& bn,int& exponent) {
    const auto scaled=scaled_normal(a,b);
    if (scaled.exponent<=0) return false;
    const Ball s=sine(t::exact(a.lon)),c=cosine(t::exact(a.lon));
    const auto v=scaled.value;
    const Ball x=t::subtract(t::multiply(c,v.x),t::multiply(s,v.y));
    const Ball y=t::add(t::multiply(s,v.x),t::multiply(c,v.y));
    const auto interval=[](Ball component) {
        return Bound(t::lower(component),
                     __dadd_ru(__dadd_ru(component.center.hi,component.center.lo),component.error));
    };
    const Vec<Bound> box{interval(x),interval(y),interval(v.z)};
    const auto valid=[](Bound b) { return isfinite(b.lo) && isfinite(b.hi) && b.lo<=b.hi; };
    if (!valid(box.x) || !valid(box.y) || !valid(box.z) || !nonzero(box)) return false;
    n={x.center.hi,y.center.hi,v.z.center.hi};
    bn=box;
    exponent=scaled.exponent;
    return true;
}

__device__ inline Arc arc(Position a, Position b) {
    const Bound dl = Bound(a.ll.lon)-Bound(b.ll.lon);
    const bool opposite = a.ll.lat == -b.ll.lat &&
        ((fabs(a.ll.lat)==90) || (dl.lo==dl.hi && fabs(dl.lo)==180));
    auto bn = normal_bounds(a.ll,b.ll);
    auto n = stable_normal(a.ll,b.ll);
    Bound meridian_degrees(-1.);
    const bool same_longitude = a.ll.lon==b.ll.lon;
    if (!opposite && !same(a.ll,b.ll) && (same_longitude ||
        (dl.lo==dl.hi && fabs(dl.lo)==180))) {
        // A meridian normal is sin(t)*(sin(lon),-cos(lon),0), where t is
        // the latitude difference or sum. On a unique arc |t|<180 degrees;
        // its exact sign permits positive scaling without evaluating sin(t).
        const double latitude_term = same_longitude ? -a.ll.lat : a.ll.lat;
        const auto turn=rounded_trig::two_sum(b.ll.lat,latitude_term);
        const double direction=turn.hi>0 || (turn.hi==0 && turn.lo>0) ? 1 : -1;
        const Bound magnitude=Bound(direction)*(Bound(b.ll.lat)+Bound(latitude_term));
        meridian_degrees=same_longitude ? magnitude : Bound(180.)-magnitude;
        double s,c;
        Bound bs,bc;
        trig(a.ll.lon,s,c,bs,bc);
        n={direction*s,-direction*c,0};
        bn={Bound(direction)*bs,Bound(-direction)*bc,Bound(0)};
    }
    const double scale=fmax(fabs(n.x),fmax(fabs(n.y),fabs(n.z)));
    const bool point=same(a.ll,b.ll);
    int exponent=0;
    bool direction=nonzero(bn) && scale>=0x1p-1022;
    if (!opposite && !point && scale<0x1p-1022) direction=recover_normal(a.ll,b.ll,n,bn,exponent);
    const State state = opposite ? State::antipodal : (point || direction ? State::disjoint : State::unresolved);
    return {a,b,n,bn,state,meridian_degrees,exponent};
}

// -1 proves outside, +1 proves membership, 0 is unresolved. q need not be
// normalized: positive scaling preserves both oriented half-space signs.
__device__ inline int membership(Vec<Bound> q, const Arc& a) {
    const Bound u = dot(cross(a.a.box,q),a.bn), v = dot(cross(q,a.b.box),a.bn);
    if (u.hi<0 || v.hi<0) return -1;
    return u.lo>=0 && v.lo>=0 ? 1 : 0;
}
__device__ inline bool exact_member(const Position& p, const Arc& a) {
    if (same(p.ll,a.a.ll)||same(p.ll,a.b.ll)) return true;
    if (a.a.ll.lon==a.b.ll.lon && p.ll.lon==a.a.ll.lon)
        return p.ll.lat>=fmin(a.a.ll.lat,a.b.ll.lat) && p.ll.lat<=fmax(a.a.ll.lat,a.b.ll.lat);
    for (int end=0;end<2;++end) {
        const auto pole=end ? a.b.ll : a.a.ll, other=end ? a.a.ll : a.b.ll;
        if (fabs(pole.lat)==90 && p.ll.lon==other.lon &&
            p.ll.lat>=fmin(pole.lat,other.lat) && p.ll.lat<=fmax(pole.lat,other.lat)) return true;
    }
    const Bound delta=Bound(a.a.ll.lon)-Bound(a.b.ll.lon);
    if (delta.lo==delta.hi && fabs(delta.lo)==180) {
        const Bound sum=Bound(a.a.ll.lat)+Bound(a.b.ll.lat);
        const int pole=sum.lo>0 ? 1 : sum.hi<0 ? -1 : 0;
        if (pole && (p.ll.lat==pole*90 ||
            (p.ll.lon==a.a.ll.lon && pole*p.ll.lat>=pole*a.a.ll.lat) ||
            (p.ll.lon==a.b.ll.lon && pole*p.ll.lat>=pole*a.b.ll.lat))) return true;
    }
    if (p.ll.lat==0 && a.a.ll.lat==-a.b.ll.lat) {
        const Bound midpoint=(Bound(a.a.ll.lon)-Bound(p.ll.lon))+(Bound(a.b.ll.lon)-Bound(p.ll.lon));
        const Bound span=delta.lo>=0 ? delta : -delta;
        if (midpoint.lo==midpoint.hi &&
            ((span.hi<180 && midpoint.lo==0) || (span.lo>180 && fabs(midpoint.lo)==360))) return true;
    }
    if (p.ll.lat==0 && a.a.ll.lat==0 && a.b.ll.lat==0) {
        const double lo=fmin(a.a.ll.lon,a.b.ll.lon), hi=fmax(a.a.ll.lon,a.b.ll.lon);
        const Bound span=Bound(hi)-Bound(lo);
        if (span.hi<180) return p.ll.lon>=lo && p.ll.lon<=hi;
        if (span.lo>180) return p.ll.lon>=hi || p.ll.lon<=lo;
    }
    return false;
}
__device__ inline bool same_meridian(const Arc& a,const Arc& b) {
    const LonLat endpoints[]={a.a.ll,a.b.ll,b.a.ll,b.b.ll};
    double origin=0;
    for (const auto p:endpoints) if (fabs(p.lat)!=90) { origin=p.lon; break; }
    for (const auto p:endpoints) {
        if (fabs(p.lat)==90 || p.lon==origin) continue;
        const Bound d=Bound(p.lon)-Bound(origin);
        if (d.lo!=d.hi || fabs(d.lo)!=180) return false;
    }
    return true;
}
// -1 or +1 is a certified side of the oriented plane, 0 is uncertified.
__device__ inline int plane_sign(const Position& p,const Arc& edge) {
    // An equatorial normal is (0,0,sin(delta)); sin(latitude) has the sign
    // of the binary64 latitude, which survives where its radians underflow.
    if (edge.a.ll.lat==0 && edge.b.ll.lat==0 && nonzero(edge.bn.z)) {
        const int north=edge.bn.z.lo>0 ? 1 : -1;
        return p.ll.lat>0 ? north : p.ll.lat<0 ? -north : 0;
    }
    const Bound side=dot(p.box,edge.bn);
    return side.lo>0 ? 1 : side.hi<0 ? -1 : 0;
}
__device__ inline int strict_sign(Ball x) {
    if (t::sign(x)==geography::PointWithin::outside) return -1;
    return t::sign(t::negate(x))==geography::PointWithin::outside ? 1 : 0;
}
// Signs of a·(c×d), b·(c×d), c·(a×b) and d·(a×b) for unique minor arcs ab
// and cd. Under strict straddles ab meets the plane of cd only at
// sign(sa)*((a×b)×(c×d)), and cd meets the plane of ab only at
// -sign(sc)*((a×b)×(c×d)); equal start signs select antipodes.
__device__ inline State straddle(int sa,int sb,int sc,int sd) {
    if ((sa && sa==sb) || (sc && sc==sd)) return State::disjoint;
    if (sa && sb && sc && sd) return sa==-sc ? State::intersects : State::disjoint;
    return State::unresolved;
}
__device__ __noinline__ State sharpen_crossing(LonLat a, LonLat b, LonLat c, LonLat d) {
    const auto left=scaled_normal(a,b).value, right=scaled_normal(c,d).value;
    const auto side=[](LonLat p,double origin,WideVector n) { return strict_sign(dot(position(p,origin),n)); };
    const State state=straddle(side(a,c.lon,right),side(b,c.lon,right),side(c,a.lon,left),side(d,a.lon,left));
    const double latitude=fmax(fmax(fabs(a.lat),fabs(b.lat)),fmax(fabs(c.lat),fabs(d.lat)));
    if (state!=State::unresolved || !(latitude>0 && latitude<1)) return state;
    // diag(1,1,2^k) multiplies every triple product by 2^k>0, so scaling z
    // before the degree-to-radian product keeps subnormal latitude signs.
    const int k=-ilogb(latitude);
    const auto av=position(a,a.lon,k), bv=position(b,a.lon,k), cv=position(c,a.lon,k), dv=position(d,a.lon,k);
    const auto ln=cross(av,bv), rn=cross(cv,dv);
    return straddle(strict_sign(dot(av,rn)),strict_sign(dot(bv,rn)),strict_sign(dot(cv,ln)),strict_sign(dot(dv,ln)));
}

__device__ inline bool opposite_hemisphere(const Position& p,const Arc& a) {
    if (dot(p.v,a.a.v)>=0 || dot(p.v,a.b.v)>=0) return false;
    return dot(p.box,a.a.box).hi<0 && dot(p.box,a.b.box).hi<0;
}
__device__ inline int point_topology(const Position& p, const Arc& a) {
    if (exact_member(p,a)) return 1;
    if (same(a.a.ll,a.b.ll)) return -1;
    const Bound side=dot(p.box,a.bn);
    if (nonzero(side) || opposite_hemisphere(p,a) || membership(p.box,a)<0) return -1;
    return side.lo==0 && side.hi==0 && membership(p.box,a)>0 ? 1 : 0;
}

__device__ inline LonLat coordinate(Vec<double> v) {
    constexpr double degrees=0x1.ca5dc1a63c1f8p+5;
    return {rounded_trig::atan2(v.y,v.x)*degrees,
            rounded_trig::atan2(v.z,hypot(v.x,v.y))*degrees};
}
struct Witness { Vec<double> v; LonLat ll; double separation; };
__device__ inline Witness nearest(const Position& p, const Arc& a) {
    Witness best{a.a.v,a.a.ll,angle(p.v,a.a.v)};
    const double end=angle(p.v,a.b.v);
    if (end<best.separation) best={a.b.v,a.b.ll,end};
    // A negative dot product is convex along the minor arc (f''=-f>0),
    // so its maximum, and hence the closest location, is an endpoint.
    if (same(a.a.ll,a.b.ll) || opposite_hemisphere(p,a)) return best;
    const Vec<double> n=unit(a.n);
    const Vec<double> raw=cross(n,cross(p.v,n));
    if (norm(raw)==0) return best;
    const Vec<double> foot=unit(raw);
    if (dot(cross(a.a.v,foot),n)>=0 && dot(cross(foot,a.b.v),n)>=0) {
        const double d=angle(p.v,foot);
        if (d<best.separation) best={foot,coordinate(foot),d};
    }
    return best;
}
__device__ inline Closest failure(State state) { return {state,NAN,{NAN,NAN},{NAN,NAN}}; }
__device__ inline Closest zero() { return {State::intersects,0,{NAN,NAN},{NAN,NAN}}; }

} // namespace detail

/// Finite normalized longitude/latitude degrees, endpoints included. Repeated
/// endpoints represent a Point. Antipodal endpoints have no unique minor arc.
/// Unresolved arithmetic/topology returns a state, never an approximate zero.
/// O(1) work and storage; no element reordering. Compile with SDK FP flags.
__device__ inline Closest point_arc(LonLat p, LonLat a, LonLat b) {
    using namespace detail;
    if (!valid(p)||!valid(a)||!valid(b)) return failure(State::invalid);
    const Position pp=position(p);
    const Arc edge=arc(position(a),position(b));
    if (edge.state!=State::disjoint) return failure(edge.state);
    const int topology=point_topology(pp,edge);
    if (topology>0) return zero();
    if (topology==0) return failure(State::unresolved);
    const Witness w=nearest(pp,edge);
    if (!(w.separation>0) || !isfinite(w.separation)) return failure(State::unresolved);
    return {State::disjoint,w.separation,pp.ll,w.ll};
}

/// Same contract as point_arc; left/right witnesses retain operand ownership.
/// Unavailable arcs report the higher-priority State of the two arcs, so
/// operand order and endpoint reversal never change the class.
/// A disjoint minimum is among the four endpoint-to-arc minima. Crossings use
/// the two antipodal intersections of the supporting great-circle planes.
__device__ inline Closest arc_arc(LonLat a, LonLat b, LonLat c, LonLat d) {
    using namespace detail;
    if (!valid(a)||!valid(b)||!valid(c)||!valid(d)) return failure(State::invalid);
    const Arc left=arc(position(a),position(b)), right=arc(position(c),position(d));
    const State unavailable=left.state>right.state ? left.state : right.state;
    if (unavailable!=State::disjoint) return failure(unavailable);
    if (same(left.a.ll,left.b.ll)) return point_arc(a,c,d);
    if (same(right.a.ll,right.b.ll)) {
        Closest out=point_arc(c,a,b);
        const LonLat tmp=out.left; out.left=out.right; out.right=tmp;
        return out;
    }
    const Position endpoints[]={left.a,left.b,right.a,right.b};
    bool uncertain=false;
    for (int i=0;i<4;++i) {
        const int t=point_topology(endpoints[i],i<2 ? right : left);
        if (t>0) return zero();
        uncertain |= t==0;
    }
    auto topology=straddle(plane_sign(left.a,right),plane_sign(left.b,right),
                           plane_sign(right.a,left),plane_sign(right.b,left));
    if (topology==State::unresolved) topology=sharpen_crossing(a,b,c,d);
    if (topology==State::intersects) return zero();
    // Proven disjoint point sets exclude every uncertain endpoint membership.
    if (topology==State::unresolved) {
        const auto q=cross(left.bn,right.bn);
        const bool coincident_planes=same_meridian(left,right) ||
            (q.x.lo==0 && q.x.hi==0 && q.y.lo==0 && q.y.hi==0 && q.z.lo==0 && q.z.hi==0);
        for (int sign=0;!coincident_planes && sign<2;++sign) {
            const auto hit=sign ? neg(q) : q;
            const int l=membership(hit,left), r=membership(hit,right);
            if (nonzero(q) && l>0 && r>0) return zero();
            uncertain |= l>=0 && r>=0;
        }
        if (uncertain) return failure(State::unresolved);
    }
    Closest best{State::disjoint,INFINITY,{}, {}};
    for (int i=0;i<4;++i) {
        const Witness w=nearest(endpoints[i],i<2 ? right : left);
        if (w.separation<best.angle)
            best={State::disjoint,w.separation,i<2 ? endpoints[i].ll : w.ll,i<2 ? w.ll : endpoints[i].ll};
    }
    if (!(best.angle>0) || !isfinite(best.angle)) return failure(State::unresolved);
    return best;
}

} // namespace cugeo_geometry_cuda::geometry::spherical_arc
