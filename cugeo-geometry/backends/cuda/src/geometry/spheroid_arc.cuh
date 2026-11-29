// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_geography.cuh"
#include "point_threshold_ellipsoid.cuh"
#include "spherical_arc.cuh"
#include "spherical_arc_threshold.cuh"
#include "spheroid_arc_precision.cuh"
#include "spheroid_axis_threshold.cuh"

namespace cugeo_geometry_cuda::geometry::spheroid_arc {

using spherical_arc::LonLat;
using spherical_arc::State;
enum class Mode { spheroid, sphere };
enum class Numerical { complete, precision, unavailable };
constexpr double tolerance = 32e-6;
enum class Within { outside, within, refine };
enum class Guard { none, radius, precision_target };

/// Closed atomic minimum in meters; topology is independent of metric rounding.
/// complete encloses the real minimum within tolerance, subject to the recorded
/// inverse assumption. precision retains bounds requiring stronger arithmetic.
/// Other topology states carry NaN bounds. No NULL/EMPTY, allocation or sync.
/// A nonnegative excluded_radius is a certified strict lower comparison.
/// See contracts/spheroid-arcs.md for the inverse model and global proof.
struct Result {
    State topology;
    Numerical numerical;
    double lower, upper;
    unsigned long long samples;
    bool inverse_assumption;
    double excluded_radius=-1.;
};

namespace detail {
using spherical_arc::detail::Bound;
using spherical_arc::detail::Vec;
using spherical_arc::detail::dot;
using spherical_arc::detail::cross;
using Box = Vec<Bound>;

__device__ inline Bound pi() { return {0x1.921fb54442d18p+1,0x1.921fb54442d19p+1}; }
__device__ inline Bound root(Bound x) {
    return {__dsqrt_rd(fmax(0.,x.lo)),__dsqrt_ru(fmax(0.,x.hi))};
}
__device__ inline Bound divide(Bound a,Bound b) {
    if (!(b.lo>0)) return {-INFINITY,INFINITY};
    return {__ddiv_rd(a.lo,a.lo>=0 ? b.hi : b.lo),
            __ddiv_ru(a.hi,a.hi<=0 ? b.hi : b.lo)};
}
__device__ inline Bound norm(Box v) { return root(square(v.x)+square(v.y)+square(v.z)); }
__device__ inline double midpoint(Bound x) { return x.lo+(x.hi-x.lo)*.5; }
__device__ inline Box box(Vec<double> v) { return {{v.x},{v.y},{v.z}}; }
__device__ inline Vec<double> middle(Box v) { return {midpoint(v.x),midpoint(v.y),midpoint(v.z)}; }
__device__ inline Box subtract(Box a,Box b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
__device__ inline Box normalize(Box v) {
    const double scale=fmax(fmax(fabs(v.x.lo),fabs(v.x.hi)),
                       fmax(fmax(fabs(v.y.lo),fabs(v.y.hi)),fmax(fabs(v.z.lo),fabs(v.z.hi))));
    if (!(scale>0)) return {{-1,1},{-1,1},{-1,1}};
    v={divide(v.x,Bound(scale)),divide(v.y,Bound(scale)),divide(v.z,Bound(scale))};
    const Bound length=norm(v);
    if (!(length.lo>0)) return {{-1,1},{-1,1},{-1,1}};
    return {divide(v.x,length),divide(v.y,length),divide(v.z,length)};
}

// The Taylor enclosure is the authority; the rounded angle is only a center.
__device__ __noinline__ inline void sincos(Bound angle,Bound& s,Bound& c) {
    const double center=midpoint(angle);
    const Bound degrees=divide(Bound(center)*Bound(180),pi());
    const double d=midpoint(degrees);
    double unused_s,unused_c;
    spherical_arc::detail::trig(d,unused_s,unused_c,s,c);
    const Bound converted=Bound(d)*divide(pi(),Bound(180));
    const double error=fmax(fabs((angle-converted).lo),fabs((angle-converted).hi));
    s=s+Bound(-error,error); c=c+Bound(-error,error);
    s={fmax(-1.,s.lo),fmin(1.,s.hi)};
    c={fmax(-1.,c.lo),fmin(1.,c.hi)};
}
__device__ __noinline__ inline Bound angle(Bound y,Bound x) {
    const double center=rounded_trig::atan2(midpoint(y),midpoint(x));
    Bound s,c;
    sincos(Bound(center),s,c);
    const Box direction=normalize({x,y,Bound(0)});
    const double chord=norm({direction.x-c,direction.y-s,Bound(0)}).hi;
    if (!(chord<1.)) return {-pi().hi,pi().hi};
    const double error=__dmul_ru(2.,chord);
    return {__dsub_rd(center,error),__dadd_ru(center,error)};
}

struct Model { Bound radius,polar; };
__device__ inline Model model(Mode mode) {
    const Bound f=divide(Bound(1),Bound(0x1.2a41d96746d87p+8,0x1.2a41d96746d89p+8));
    return mode==Mode::sphere ? Model{Bound(geography::major)*(Bound(1)-divide(f,Bound(3))),Bound(1)}
        : Model{Bound(geography::major),square(Bound(1)-f)};
}
__device__ inline Box scaled(Box v,Model m) { return {v.x,v.y,v.z*m.polar}; }
__device__ inline Box surface(Box v,Model m) {
    const Box av=scaled(v,m);
    const Bound factor=divide(m.radius,root(dot(v,av)));
    return {av.x*factor,av.y*factor,av.z*factor};
}

struct Frame {
    LonLat first,last;
    Box u,w;
    Bound theta;
    Vec<double> axis;
};
__device__ inline Frame frame(const spherical_arc::detail::Arc& arc) {
    if (spherical_arc::detail::same(arc.a.ll,arc.b.ll))
        return {arc.a.ll,arc.b.ll,arc.a.box,{},Bound(0),{}};
    // Meridian normals retain their direction under scaling. Their magnitude
    // does not describe the sine of the arc length.
    Bound theta;
    if (arc.meridian_degrees.lo>=0.) {
        theta=arc.meridian_degrees*divide(pi(),Bound(180.));
    } else {
        Bound sine_length=norm(arc.bn);
        if (arc.normal_exponent) sine_length=sine_length*Bound(ldexp(1.,-arc.normal_exponent));
        theta=angle(sine_length,dot(arc.a.box,arc.b.box));
    }
    theta={fmax(0.,theta.lo),fmin(pi().hi,theta.hi)};
    const Box n=normalize(arc.bn);
    const Box w=normalize(cross(n,arc.a.box));
    return {arc.a.ll,arc.b.ll,arc.a.box,w,theta,spherical_arc::detail::unit(arc.n)};
}
__device__ inline Box position(const Frame& f,Bound fraction) {
    if (fraction.lo==0 && fraction.hi==0) return f.u;
    if (fraction.lo==1 && fraction.hi==1) return spherical_arc::detail::position(f.last).box;
    Bound s,c;
    sincos(f.theta*fraction,s,c);
    return {f.u.x*c+f.w.x*s,f.u.y*c+f.w.y*s,f.u.z*c+f.w.z*s};
}
__device__ inline LonLat coordinate(const Frame& f,double t,Box p) {
    if (t==0) return f.first;
    if (t==1) return f.last;
    auto ll=spherical_arc::detail::coordinate(middle(p));
    ll.lon=fmax(-180.,fmin(180.,ll.lon));
    ll.lat=fmax(-90.,fmin(90.,ll.lat));
    return ll;
}

struct Sample { Bound distance; bool inverse_assumption; };
__device__ inline bool valid(Sample s) {
    return s.distance.lo>=0 && s.distance.hi>=s.distance.lo && isfinite(s.distance.hi);
}
struct PointInverse {
    Mode mode;
    __device__ Sample operator()(LonLat a,LonLat b,double) const {
        const double d=geography::distance({a.lon,a.lat},{b.lon,b.lat},mode==Mode::sphere);
        return {{fmax(0.,__dsub_rd(d,1e-6)),__dadd_ru(d,1e-6)},true};
    }
};
struct CertifiedPointInverse {
    __device__ Sample operator()(LonLat a,LonLat b,double requested_error) const {
        const auto bounds=geography::point_distance_bounds({a.lon,a.lat},{b.lon,b.lat},fmin(1e-7,requested_error));
        return {{bounds.lower,bounds.upper},false};
    }
};
struct GeometricInverse {
    __device__ Sample operator()(LonLat,LonLat,double) const {
        return {{0.,__dmul_ru(6400000.,pi().hi)},false};
    }
};
template<bool Predicate> struct Goal {
    static constexpr unsigned axis_words=Predicate ? 34 : 2;
    double radius, requested_error;
    __device__ bool prune(double lower,double upper) const {
        return Predicate ? lower>radius : lower>=__dsub_ru(upper,tolerance);
    }
};

struct Location { LonLat ll; Box normal; double displacement; };
__device__ inline Location location(const Frame& f,double t) {
    if (t==0) return {f.first,f.u,0.};
    if (t==1) return {f.last,spherical_arc::detail::position(f.last).box,0.};
    Bound longitude(f.first.lon),latitude(f.first.lat);
    bool axis=f.first.lon==f.last.lon;
    if (axis) latitude=latitude+Bound(t)*(Bound(f.last.lat)-latitude);
    else if (f.first.lat==0 && f.last.lat==0) {
        Bound delta=Bound(f.last.lon)-longitude;
        if (delta.lo>180) delta=delta-Bound(360);
        else if (delta.hi< -180) delta=delta+Bound(360);
        axis=delta.lo> -180 && delta.hi<180;
        if (axis) longitude=longitude+Bound(t)*delta;
    }
    if (axis) {
        LonLat ll{midpoint(longitude),fmax(-90.,fmin(90.,midpoint(latitude)))};
        const double dl=fmax(fabs((longitude-Bound(ll.lon)).lo),fabs((longitude-Bound(ll.lon)).hi));
        const double dp=fmax(fabs((latitude-Bound(ll.lat)).lo),fabs((latitude-Bound(ll.lat)).hi));
        const double angular=(Bound(__dadd_ru(dl,dp))*divide(pi(),Bound(180))).hi;
        if (ll.lon>180) ll.lon-=360;
        if (ll.lon< -180) ll.lon+=360;
        const auto v=spherical_arc::detail::position(ll).box;
        const Bound error(-angular,angular);
        return {ll,{v.x+error,v.y+error,v.z+error},__dmul_ru(6400000.,angular)};
    }
    const Box normal=position(f,Bound(t));
    const LonLat ll=coordinate(f,t,normal);
    const double chord=norm(subtract(normal,spherical_arc::detail::position(ll).box)).hi;
    const double error=chord<1 ? __dmul_ru(12800000.,chord) : __dmul_ru(6400000.,pi().hi);
    return {ll,normal,error};
}

template<bool Predicate,class Inverse>
__device__ __noinline__ inline Sample evaluate(const Frame& a,const Frame& b,double x,double y,
                                              Model m,Inverse inverse,Goal<Predicate> goal) {
    const Location p=location(a,x),q=location(b,y);
    const Bound chord=norm(subtract(surface(p.normal,m),surface(q.normal,m)));
    double upper=__dmul_ru(6400000.,pi().hi);
    const double normal_chord=norm(subtract(p.normal,q.normal)).hi;
    const double path=normal_chord<1 ? __dmul_ru(12800000.,normal_chord) : upper;
    if (__dmul_ru(1.7e-7,path)<=1.) {
        const double extra=__dmul_ru(__dmul_ru(1.7e-7,1.7e-7),
                                    __dmul_ru(chord.hi,__dmul_ru(chord.hi,chord.hi)));
        upper=fmin(upper,__dadd_ru(chord.hi,extra));
    }
    const Sample geometry{{chord.lo,upper},false};
    if constexpr (!Predicate) {
        if (chord.hi<=64.) return geometry;
    } else if (upper<=goal.radius || chord.lo>goal.radius) return geometry;
    Sample sample=inverse(p.ll,q.ll,goal.requested_error);
    if (!valid(sample)) return sample;
    if constexpr (Predicate) {
        if (sample.inverse_assumption) return geometry;
    }
    const double error=__dadd_ru(p.displacement,q.displacement);
    sample.distance={fmax(0.,__dsub_rd(sample.distance.lo,error)),__dadd_ru(sample.distance.hi,error)};
    if constexpr (Predicate)
        sample.distance={fmax(sample.distance.lo,chord.lo),fmin(sample.distance.hi,upper)};
    return sample;
}

struct Projection { Bound h00,h01,h11,m0,m1,phase,scale; double denominator_floor; };
__device__ inline Projection projection(const Frame& f,Vec<double> axis,Model m) {
    const Box au=scaled(f.u,m),aw=scaled(f.w,m);
    const Bound h00=dot(f.u,au),h01=dot(f.u,aw),h11=dot(f.w,aw);
    const Bound m0=dot(box(axis),au),m1=dot(box(axis),aw);
    return {h00,h01,h11,m0,m1,angle(h00*m1-h01*m0,h11*m0-h01*m1),m.radius,
            __dsqrt_rd(fmin(1.,m.polar.lo))};
}
__device__ __noinline__ inline Bound projected(const Projection& p,Bound t) {
    Bound s,c;
    sincos(t,s,c);
    Bound denominator=root(p.h00*square(c)+Bound(2)*p.h01*s*c+p.h11*square(s));
    // The exact frame is orthonormal, so its Rayleigh quotient is >= b²/a².
    denominator.lo=fmax(p.denominator_floor,denominator.lo);
    return divide(p.scale*(p.m0*c+p.m1*s),denominator);
}
__device__ inline Bound hull(Bound a,Bound b) { return {fmin(a.lo,b.lo),fmax(a.hi,b.hi)}; }
__device__ __noinline__ inline Bound projection_range(const Projection& p,Bound left,Bound right) {
    Bound out=hull(projected(p,left),projected(p,right));
    for (int i=-1;i<=2;++i) {
        const Bound stationary=p.phase+Bound(i)*pi();
        const Bound clipped{fmax(left.lo,stationary.lo),fmin(right.hi,stationary.hi)};
        if (clipped.lo<=clipped.hi) out=hull(out,projected(p,clipped));
    }
    return out;
}
__device__ inline Bound latitude(Box p) {
    if (p.z.lo==0 && p.z.hi==0) return Bound(0);
    const Bound radians=angle(p.z,root(square(p.x)+square(p.y)));
    return divide(radians*Bound(180),pi());
}
__device__ inline Bound latitudes(const Frame& f) {
    Bound out{fmin(f.first.lat,f.last.lat),fmax(f.first.lat,f.last.lat)};
    if (f.theta.hi==0) return out;
    if (f.u.z.lo==0 && f.u.z.hi==0 && f.w.z.lo==0 && f.w.z.hi==0) return out;
    const Bound phase=angle(f.w.z,f.u.z);
    for (int i=-1;i<=2;++i) {
        const Bound candidate=phase+Bound(i)*pi();
        const Bound clipped{fmax(0.,candidate.lo),fmin(f.theta.hi,candidate.hi)};
        if (clipped.lo<=clipped.hi) {
            Bound s,c; sincos(clipped,s,c);
            const Bound candidate_latitude=latitude({f.u.x*c+f.w.x*s,f.u.y*c+f.w.y*s,f.u.z*c+f.w.z*s});
            if (i%2==0) out.hi=fmax(out.hi,candidate_latitude.hi);
            else out.lo=fmin(out.lo,candidate_latitude.lo);
        }
    }
    return {fmax(-90.,out.lo),fmin(90.,out.hi)};
}

struct Axis {
    Projection a,b,na,nb;
    double norm_upper;
};
__device__ inline Axis axis(const Frame& a,const Frame& b,Vec<double> v,Model m) {
    v.z/=midpoint(m.polar);
    const Model normal{Bound(1),Bound(1)};
    return {projection(a,v,m),projection(b,v,m),projection(a,v,normal),projection(b,v,normal),norm(box(v)).hi};
}
__device__ inline double absolute_lower(Bound x) { return fmax(0.,fmax(x.lo,-x.hi)); }
__device__ inline double projected_lower(const Axis& axis,const Frame& a,const Frame& b,
                                        Bound x,Bound y,double upper) {
    if (!(axis.norm_upper>0)) return 0.;
    const Bound al=a.theta*Bound(x.lo),ah=a.theta*Bound(x.hi);
    const Bound bl=b.theta*Bound(y.lo),bh=b.theta*Bound(y.hi);
    const Bound ap=projection_range(axis.a,al,ah),bp=projection_range(axis.b,bl,bh);
    const double gap=fmax(0.,fmax(__dsub_rd(ap.lo,bp.hi),__dsub_rd(bp.lo,ap.hi)));
    if (!(gap>0)) return 0.;
    const double chord=__ddiv_rd(gap,axis.norm_upper);
    const Bound an=projection_range(axis.na,al,ah),bn=projection_range(axis.nb,bl,bh);
    const double start=__ddiv_rd(fmax(absolute_lower(an),absolute_lower(bn)),axis.norm_upper);
    const double j=fmax(0.,__dsub_rd(start,__ddiv_ru(upper,6335000.)));
    const double slope=__dsqrt_ru(fmax(0.,__dsub_ru(1.,__dmul_rd(j,j))));
    return fmax(chord,fmin(upper,__ddiv_rd(chord,slope)));
}

struct Cell { Bound d00,d01,d10,d11; };
__device__ inline double corner_penalty(double x,double y) {
    return __dmul_ru(1.061e13,__dadd_ru(__dmul_ru(x,x),__dmul_ru(y,y)));
}
__device__ inline double corner_bound(Cell cell,double x,double y,double penalty) {
    const double d=fmin(fmin(cell.d00.lo,cell.d01.lo),fmin(cell.d10.lo,cell.d11.lo));
    const double quadratic=__dsqrt_rd(fmax(0.,__dsub_rd(__dmul_rd(d,d),penalty)));
    const double triangle=__dsub_rd(d,__dmul_ru(3200000.,__dadd_ru(x,y)));
    return fmax(0.,fmax(quadratic,triangle));
}
__device__ inline double uncertainty(Cell cell,double radius) {
    double widest=0.;
    const Bound corners[]={cell.d00,cell.d01,cell.d10,cell.d11};
    for (const Bound distance:corners)
        if (distance.lo<=radius) widest=fmax(widest,__dsub_ru(distance.hi,distance.lo));
    return widest;
}

struct NoRadiusRefinement {
    static constexpr bool available=false;
};
struct EllipsoidRadiusRefinement {
    static constexpr bool available=true;
    spheroid_arc_precision::Frame left,right;
    double target;

    __device__ __noinline__ Bound operator()(double x,double y,double radius) const {
        using namespace geography::threshold;
        using spherical_arc_threshold::detail::wrap_longitude;
        const auto a=spheroid_arc_precision::coordinate(left,x),b=spheroid_arc_precision::coordinate(right,y);
        if (!spheroid_arc_precision::available(a) || !spheroid_arc_precision::available(b))
            return {-INFINITY,INFINITY};
        const PrecisePoint first{wrap_longitude(a.longitude),a.latitude},
                           second{wrap_longitude(b.longitude),b.latitude};
        const auto measure=[&](double error) {
            const Ball residual=subtract(ellipsoid_ball(first,second,error),exact(radius));
            return Bound{lower(residual),__dadd_ru(__dadd_ru(residual.center.hi,residual.center.lo),residual.error)};
        };
        const Bound residual=measure(target);
        return residual.lo<=0. && residual.hi>0. && target>0. ? measure(0.) : residual;
    }
};

struct ResidualCell {
    double least_lower=INFINITY, least_upper=INFINITY, uncertainty=0.;
    unsigned samples=0;
    bool consistent=true;
};
// (r+delta)^2-r^2 avoids rounding an absolute corner lower bound back to r.
__device__ inline bool excludes_radius(double delta,double radius,double penalty) {
    return delta>0. && __dmul_rd(delta,__dadd_rd(radius,__dadd_rd(radius,delta)))>penalty;
}
template<class Refiner>
__device__ inline ResidualCell residual_corners(Cell cell,Bound x,Bound y,double radius,double penalty,Refiner& refine) {
    ResidualCell result;
    const Bound corners[]={cell.d00,cell.d01,cell.d10,cell.d11};
    for (unsigned i=0;i<(x.lo==x.hi ? 1 : 2);++i) {
        for (unsigned j=0;j<(y.lo==y.hi ? 1 : 2);++j) {
            const Bound sample=corners[2*i+j];
            Bound delta{__dsub_rd(sample.lo,radius),__dsub_ru(sample.hi,radius)};
            if (!excludes_radius(delta.lo,radius,penalty)) {
                const Bound narrowed=refine(i ? x.hi : x.lo,j ? y.hi : y.lo,radius);
                ++result.samples;
                if (isfinite(narrowed.lo) && isfinite(narrowed.hi)) {
                    const Bound common{fmax(delta.lo,narrowed.lo),fmin(delta.hi,narrowed.hi)};
                    if (!(common.lo<=common.hi)) { result.consistent=false; return result; }
                    delta=common;
                }
            }
            result.least_lower=fmin(result.least_lower,delta.lo);
            result.least_upper=fmin(result.least_upper,delta.hi);
            if (delta.lo<=0.)
                result.uncertainty=fmax(result.uncertainty,__dsub_ru(delta.hi,delta.lo));
        }
    }
    return result;
}

template<bool Predicate> struct Search {
    Result result;
    bool uncertain,invalid;
    Goal<Predicate> goal;
    __device__ bool accept(Sample sample) {
        if (!valid(sample)) { uncertain=true; invalid=true; return false; }
        result.inverse_assumption |= sample.inverse_assumption;
        if constexpr (!Predicate)
            uncertain |= __dsub_ru(sample.distance.hi,sample.distance.lo)>tolerance*.25;
        return true;
    }
    template<class Inverse>
    __device__ Bound measure(const Frame& a,const Frame& b,double x,double y,Model m,Inverse inverse) {
        const auto sample=evaluate(a,b,x,y,m,inverse,goal);
        ++result.samples;
        if (!accept(sample)) return {0.,INFINITY};
        result.upper=fmin(result.upper,sample.distance.hi);
        return sample.distance;
    }
    __device__ Result finish() {
        if (invalid) { result.lower=0.; result.upper=INFINITY; return result; }
        if (isfinite(result.upper) && __dsub_ru(result.upper,result.lower)<=tolerance)
            result.numerical=Numerical::complete;
        return result;
    }
};

// Every created interval has exact width 2^-level. A representable midpoint
// implies its integer index fits binary64's 53 significant bits, even near zero.
__device__ inline bool right_child(Bound interval,unsigned level) {
    return static_cast<unsigned long long>(ldexp(interval.lo,static_cast<int>(level)))&1ull;
}

} // namespace detail

/// Supplied topology/seed must describe these exact operands. Only intersection
/// proves zero. Inverse returns finite, ordered, nonnegative enclosing Sample
/// bounds for normalized Point pairs.
/// Work is data dependent; storage is constant, with no sample-count cutoff.
template<bool Predicate,class Inverse,class Refiner=detail::NoRadiusRefinement>
__device__ inline Result search(LonLat a,LonLat b,LonLat c,LonLat d,
                                 spherical_arc::Closest proof,Mode mode,Inverse inverse,detail::Goal<Predicate> goal,
                                 Refiner refine={}) {
    using namespace detail;
    Result initial{proof.state,Numerical::unavailable,NAN,NAN,0,false};
    if (proof.state==State::intersects) return {proof.state,Numerical::complete,0.,0.,0,false};
    if (proof.state!=State::disjoint) return initial;
    const Frame left=frame(spherical_arc::detail::arc(spherical_arc::detail::position(a),spherical_arc::detail::position(b)));
    const Frame right=frame(spherical_arc::detail::arc(spherical_arc::detail::position(c),spherical_arc::detail::position(d)));
    const Model m=model(mode);
    Search<Predicate> search{{proof.state,Numerical::precision,0.,INFINITY,0,false},false,false,goal};
    auto measure=[&](double x,double y) { return search.measure(left,right,x,y,m,inverse); };
    auto corners=[&](Bound x,Bound y) {
        const Bound d00=measure(x.lo,y.lo);
        const Bound d01=y.lo==y.hi ? d00 : measure(x.lo,y.hi);
        const Bound d10=x.lo==x.hi ? d00 : measure(x.hi,y.lo);
        const Bound d11=x.lo==x.hi ? d01 : y.lo==y.hi ? d10 : measure(x.hi,y.hi);
        return Cell{d00,d01,d10,d11};
    };
    const bool constant_x=left.theta.hi==0,constant_y=right.theta.hi==0;
    Bound x{0.,constant_x ? 0. : 1.},y{0.,constant_y ? 0. : 1.};
    Cell cell=corners(x,y);
    auto parameter=[](const Frame& f,LonLat p) {
        if (f.theta.hi==0) return 0.;
        const auto v=spherical_arc::detail::position(p).v;
        return fmax(0.,fmin(1.,rounded_trig::atan2(dot(v,middle(f.w)),dot(v,middle(f.u)))/midpoint(f.theta)));
    };
    if (spherical_arc::detail::valid(proof.left) && spherical_arc::detail::valid(proof.right))
        measure(parameter(left,proof.left),parameter(right,proof.right));
    const Bound lats=latitudes(left),rats=latitudes(right);
    double latitude_lower=0.;
    if (lats.hi<rats.lo || rats.hi<lats.lo) {
        const LonLat low{0.,lats.hi<rats.lo ? lats.hi : rats.hi};
        const LonLat high{0.,lats.hi<rats.lo ? rats.lo : lats.lo};
        const Frame from=frame(spherical_arc::detail::arc(spherical_arc::detail::position(low),spherical_arc::detail::position(low)));
        const Frame to=frame(spherical_arc::detail::arc(spherical_arc::detail::position(high),spherical_arc::detail::position(high)));
        const auto meridian=evaluate(from,to,0.,0.,m,inverse,goal);
        if (search.accept(meridian)) latitude_lower=meridian.distance.lo;
    }
    // Latitude stationary points are feasible seeds even in a polar flat trough.
    if (constant_x && fabs(left.first.lat)==90 && !constant_y) {
        const double phase=midpoint(angle(right.w.z,right.u.z));
        for (int sign=0;sign<2;++sign)
            measure(0.,fmax(0.,fmin(1.,(phase+sign*geography::pi)/midpoint(right.theta))));
    }
    if (constant_y && fabs(right.first.lat)==90 && !constant_x) {
        const double phase=midpoint(angle(left.w.z,left.u.z));
        for (int sign=0;sign<2;++sign)
            measure(fmax(0.,fmin(1.,(phase+sign*geography::pi)/midpoint(left.theta))),0.);
    }
    const Axis axes[]={axis(left,right,left.axis,m),axis(left,right,right.axis,m)};
    unsigned nx=0,ny=0,depth=0;
    unsigned long long split_axes[Goal<Predicate>::axis_words]{};
    double finished=INFINITY;
    bool root_cell=true;
    for (;;) {
        if (search.uncertain) return search.finish();
        if constexpr (Predicate) {
            if (search.result.upper<=goal.radius) return search.finish();
        }
        const double wx=__dmul_ru(left.theta.hi,__dsub_ru(x.hi,x.lo));
        const double wy=__dmul_ru(right.theta.hi,__dsub_ru(y.hi,y.lo));
        const double penalty=corner_penalty(wx,wy);
        double lower=fmax(latitude_lower,corner_bound(cell,wx,wy,penalty));
        for (const Axis& axis:axes)
            if (!goal.prune(lower,search.result.upper))
                lower=fmax(lower,projected_lower(axis,left,right,x,y,search.result.upper));
        if (root_cell && !(lower<=search.result.upper)) { search.invalid=true; return search.finish(); }
        if (root_cell) { search.result.lower=lower; root_cell=false; }
        bool pruned=goal.prune(lower,search.result.upper);
        double cell_uncertainty=0.;
        if constexpr (Predicate) {
            if (!pruned) {
                cell_uncertainty=uncertainty(cell,goal.radius);
                if constexpr (Refiner::available) {
                    if (cell_uncertainty>0. &&
                        penalty<=__dmul_ru(__dadd_ru(goal.radius,goal.radius),cell_uncertainty)) {
                        const auto residual=residual_corners(cell,x,y,goal.radius,penalty,refine);
                        search.result.samples+=residual.samples;
                        if (!residual.consistent) { search.invalid=true; return search.finish(); }
                        search.result.upper=fmin(search.result.upper,
                                                 __dadd_ru(goal.radius,residual.least_upper));
                        if (search.result.upper<=goal.radius) return search.finish();
                        pruned=excludes_radius(residual.least_lower,goal.radius,penalty);
                        if (pruned) lower=goal.radius;
                        cell_uncertainty=residual.uncertainty;
                    }
                }
            }
        }
        if (pruned) {
            finished=fmin(finished,lower);
            bool sibling=false;
            while (depth) {
                const bool horizontal=(split_axes[(depth-1)/64]>>((depth-1)%64))&1;
                auto& interval=horizontal ? x : y;
                auto& level=horizontal ? nx : ny;
                const double width=ldexp(1.,-static_cast<int>(level));
                if (!right_child(interval,level)) {
                    interval={interval.hi,__dadd_rn(interval.hi,width)};
                    sibling=true;
                    break;
                }
                interval.lo=__dsub_rn(interval.lo,width);
                --level; --depth;
            }
            if (!sibling) {
                if (!(finished<=search.result.upper)) return search.finish();
                search.result.lower=finished;
                if constexpr (Predicate) search.result.excluded_radius=goal.radius;
                return search.finish();
            }
            cell=corners(x,y);
            continue;
        }
        if constexpr (Predicate) {
            const double variation=__dmul_ru(6400000.,__dadd_ru(wx,wy));
            if (variation<=cell_uncertainty) return search.finish();
        }
        const bool horizontal=wx>=wy;
        if constexpr (!Predicate) {
            if ((horizontal ? nx : ny)>=44) return search.finish();
        }
        const Bound interval=horizontal ? x : y;
        const double mid=__dadd_rn(interval.lo,__dmul_rn(__dsub_rn(interval.hi,interval.lo),.5));
        if (!(interval.lo<mid && mid<interval.hi)) return search.finish();
        const unsigned word=depth/64,bit=depth%64;
        split_axes[word]=(split_axes[word]&~(1ull<<bit))|(static_cast<unsigned long long>(horizontal)<<bit);
        ++depth;
        if (horizontal) {
            cell.d10=measure(mid,y.lo);
            cell.d11=y.lo==y.hi ? cell.d10 : measure(mid,y.hi);
            ++nx; x.hi=mid;
        } else {
            cell.d01=measure(x.lo,mid);
            cell.d11=x.lo==x.hi ? cell.d01 : measure(x.hi,mid);
            ++ny; y.hi=mid;
        }
    }
}

template<class Inverse>
__device__ inline Result minimum(LonLat a,LonLat b,LonLat c,LonLat d,
                                 spherical_arc::Closest proof,Mode mode,Inverse inverse) {
    return search(a,b,c,d,proof,mode,inverse,detail::Goal<false>{0.,tolerance*.125});
}

__device__ inline Result minimum(LonLat a,LonLat b,LonLat c,LonLat d,
                                 spherical_arc::Closest proof,Mode mode=Mode::spheroid) {
    geography::Point nearest;
    if ((proof.state==State::disjoint || proof.state==State::unresolved) &&
        ellipsoid_axis::equator_witness({a.lon,a.lat},{b.lon,b.lat},{c.lon,c.lat},{d.lon,d.lat},nearest)) {
        const auto bounds=ellipsoid_axis::equator_distance(nearest,mode==Mode::sphere);
        return {State::disjoint,Numerical::complete,bounds.lower,bounds.upper,0,false};
    }
    ellipsoid_axis::MeridianGap gap;
    if ((proof.state==State::disjoint || proof.state==State::unresolved) &&
        ellipsoid_axis::meridian_gap({a.lon,a.lat},{b.lon,b.lat},{c.lon,c.lat},{d.lon,d.lat},mode==Mode::sphere,gap)) {
        const auto bounds=gap.distance();
        return {State::disjoint,Numerical::complete,bounds.lower,bounds.upper,0,false};
    }
    if (mode==Mode::spheroid) return minimum(a,b,c,d,proof,mode,detail::CertifiedPointInverse{});
    return minimum(a,b,c,d,proof,mode,detail::PointInverse{mode});
}
__device__ inline Result point_arc(LonLat p,LonLat a,LonLat b,Mode mode=Mode::spheroid) {
    return minimum(p,p,a,b,spherical_arc::point_arc(p,a,b),mode);
}
__device__ inline Result arc_arc(LonLat a,LonLat b,LonLat c,LonLat d,Mode mode=Mode::spheroid) {
    return minimum(a,b,c,d,spherical_arc::arc_arc(a,b,c,d),mode);
}

/// Radius guards remain distinct from unresolved geometry and numerical refine.
/// Bounds in an unguarded decision are unconditional; no radius epsilon applies.
/// Value initialization is the reduction identity for EMPTY or inactive atoms:
/// outside with [+infinity,+infinity] bounds and no samples.
struct Comparison {
    Within decision=Within::outside;
    Guard guard=Guard::none;
    Result bounds{State::disjoint,Numerical::complete,INFINITY,INFINITY,0,false};
};
__device__ inline Comparison classify(Result result,double radius,Guard guard=Guard::none) {
    Within decision=Within::refine;
    if (guard==Guard::none && !result.inverse_assumption &&
        (result.topology==State::disjoint || result.topology==State::intersects)) {
        if (result.upper<=radius) decision=Within::within;
        else if (result.lower>radius || (radius>=0. && result.excluded_radius>=radius))
            decision=Within::outside;
    }
    return {decision,guard,result};
}

/// Compare actual minimum <= finite nonnegative radius, in meters. Other radii
/// and precision targets return a typed input guard, for the caller to resolve.
/// requested_error targets Point sample accuracy, not radius acceptance. An
/// assumed inverse envelope is ignored. refine is never a Boolean answer.
template<class Inverse,class Refiner=detail::NoRadiusRefinement>
__device__ inline Comparison within(LonLat a,LonLat b,LonLat c,LonLat d,
                                    spherical_arc::Closest proof,double radius,Mode mode,
                                    Inverse inverse,double requested_error=1e-9,Refiner refine={}) {
    const Result unavailable{proof.state,Numerical::unavailable,NAN,NAN,0,false};
    if (!(radius>=0 && isfinite(radius))) return classify(unavailable,radius,Guard::radius);
    if (!(requested_error>=0 && isfinite(requested_error)))
        return classify(unavailable,radius,Guard::precision_target);
    return classify(search(a,b,c,d,proof,mode,inverse,detail::Goal<true>{radius,requested_error},refine),radius);
}

static __device__ __noinline__ Comparison refine_ellipsoid_radius(LonLat a,LonLat b,LonLat c,LonLat d,
                                    spherical_arc::Closest proof,double radius,double requested_error,
                                    Comparison coarse) {
    const double spacing=radius-nextafter(radius,0.);
    const detail::EllipsoidRadiusRefinement refine{{a,b},{c,d},fmin(requested_error,spacing*0x1p-8)};
    if (!spheroid_arc_precision::available(refine.left) || !spheroid_arc_precision::available(refine.right))
        return coarse;
    auto result=within(a,b,c,d,proof,radius,Mode::spheroid,detail::CertifiedPointInverse{},requested_error,refine);
    result.bounds.samples+=coarse.bounds.samples;
    return result;
}

__device__ inline Comparison within(LonLat a,LonLat b,LonLat c,LonLat d,
                                    spherical_arc::Closest proof,double radius,Mode mode=Mode::spheroid,
                                    double requested_error=1e-9) {
    geography::Point nearest;
    if (radius>=0 && isfinite(radius) && requested_error>=0 && isfinite(requested_error) &&
        (proof.state==State::disjoint || proof.state==State::unresolved) &&
        ellipsoid_axis::equator_witness({a.lon,a.lat},{b.lon,b.lat},{c.lon,c.lat},{d.lon,d.lat},nearest)) {
        auto bounds=minimum(a,b,c,d,proof,mode);
        const auto decision=geography::point_within(nearest,{nearest.longitude,0.},radius,mode==Mode::sphere);
        if (decision==geography::PointWithin::outside) bounds.excluded_radius=radius;
        if (decision==geography::PointWithin::within) bounds.upper=fmin(bounds.upper,radius);
        return classify(bounds,radius);
    }
    ellipsoid_axis::MeridianGap gap;
    if (radius>=0 && isfinite(radius) && requested_error>=0 && isfinite(requested_error) &&
        (proof.state==State::disjoint || proof.state==State::unresolved) &&
        ellipsoid_axis::meridian_gap({a.lon,a.lat},{b.lon,b.lat},{c.lon,c.lat},{d.lon,d.lat},mode==Mode::sphere,gap)) {
        const auto decision=gap.within(radius);
        if (decision!=geography::PointWithin::refine) {
            const auto distance=gap.distance();
            Result bounds{State::disjoint,Numerical::complete,distance.lower,distance.upper,0,false};
            if (decision==geography::PointWithin::outside) bounds.excluded_radius=radius;
            else bounds.upper=fmin(bounds.upper,radius);
            return classify(bounds,radius);
        }
    }
    if (mode==Mode::sphere) return within(a,b,c,d,proof,radius,mode,detail::GeometricInverse{},requested_error);
    const auto coarse=within(a,b,c,d,proof,radius,mode,detail::CertifiedPointInverse{},requested_error);
    if (coarse.guard!=Guard::none || coarse.decision!=Within::refine || proof.state!=State::disjoint || radius==0.)
        return coarse;
    return refine_ellipsoid_radius(a,b,c,d,proof,radius,requested_error,coarse);
}

/// Commutative reduction of atomic minima at one radius. Guards and unavailable
/// topology remain typed; within absorbs numeric refine, outside requires every
/// atom to exclude the radius strictly. Guard priority is precision target then radius;
/// topology priority is invalid, antipodal, unresolved, intersects, disjoint.
__device__ inline Comparison reduce(Comparison a,Comparison b,double radius) {
    const auto guard=static_cast<Guard>(static_cast<int>(a.guard)>static_cast<int>(b.guard) ? a.guard : b.guard);
    Result out=a.bounds;
    if (out.inverse_assumption) { out.lower=0.; out.upper=INFINITY; out.excluded_radius=-1.; }
    if (b.bounds.inverse_assumption) { b.bounds.lower=0.; b.bounds.upper=INFINITY; b.bounds.excluded_radius=-1.; }
    if (static_cast<int>(b.bounds.topology)>static_cast<int>(out.topology)) out.topology=b.bounds.topology;
    out.samples+=b.bounds.samples;
    out.inverse_assumption=false;
    if (out.topology==State::disjoint || out.topology==State::intersects) {
        const double a_strict=fmax(out.excluded_radius,nextafter(out.lower,-double(INFINITY)));
        const double b_strict=fmax(b.bounds.excluded_radius,nextafter(b.bounds.lower,-double(INFINITY)));
        out.excluded_radius=fmin(a_strict,b_strict);
        out.lower=fmin(out.lower,b.bounds.lower);
        out.upper=fmin(out.upper,b.bounds.upper);
        out.numerical=out.lower==out.upper || __dsub_ru(out.upper,out.lower)<=tolerance ? Numerical::complete : Numerical::precision;
    } else {
        out.lower=NAN; out.upper=NAN; out.numerical=Numerical::unavailable; out.excluded_radius=-1.;
    }
    return classify(out,radius,guard);
}

} // namespace cugeo_geometry_cuda::geometry::spheroid_arc
