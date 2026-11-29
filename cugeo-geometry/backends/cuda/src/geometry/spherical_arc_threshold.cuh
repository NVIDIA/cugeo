// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "point_within.cuh"
#include "spherical_arc.cuh"

namespace cugeo_geometry_cuda::geometry::spherical_arc_threshold {
namespace t = geography::threshold;
using geography::PointWithin;
using spherical_arc::LonLat;
using spherical_arc::State;
using t::Ball;
using t::exact;

namespace detail {

using Vector = spherical_arc::detail::WideVector;
using spherical_arc::detail::cosine;
using spherical_arc::detail::longitude;
using spherical_arc::detail::sine;
using spherical_arc::detail::wrap_longitude;
using spherical_arc::detail::dot;
using spherical_arc::detail::cross;
using spherical_arc::detail::position;
__device__ inline Vector normal(LonLat a,LonLat b) {
    return spherical_arc::detail::scaled_normal(a,b).value;
}

__device__ inline Ball shrink(Ball value,int exponent) {
    value.center.hi=ldexp(value.center.hi,-exponent);
    value.center.lo=ldexp(value.center.lo,-exponent);
    value.error=__dadd_ru(nextafter(ldexp(value.error,-exponent),double(INFINITY)),0x1p-1073);
    return value;
}

__device__ inline Vector widened_position(LonLat p,double origin,int exponent) {
    const auto cp=t::latitude_cosine(p.lat), dl=longitude(origin,p.lon);
    return {t::multiply(cp,cosine(dl)),t::multiply(cp,sine(dl,exponent)),sine(exact(p.lat),exponent)};
}

__device__ inline Ball widened_dot(Vector a,Vector b,int normal_scale) {
    return t::add(shrink(t::multiply(a.x,b.x),2*normal_scale),
                  t::add(t::multiply(a.y,b.y),t::multiply(a.z,b.z)));
}

__device__ __noinline__ PointWithin tiny_projection(LonLat p,LonLat a,LonLat b,double radius,int scale) {
    const auto pv=widened_position(p,a.lon,scale), av=widened_position(a,a.lon,scale);
    const auto bv=widened_position(b,a.lon,scale), n=cross(av,bv);
    // With y and z scaled by S, the cross product's x is scaled by S².
    // Divide that component by S for normal and orientation comparisons.
    const auto norm=widened_dot(n,n,scale);
    if (t::sign(t::negate(norm))!=PointWithin::outside) return PointWithin::refine;
    const auto start=t::sign(widened_dot(cross(av,pv),n,scale));
    const auto end=t::sign(widened_dot(cross(pv,bv),n,scale));
    if (start==PointWithin::outside || end==PointWithin::outside) return PointWithin::outside;
    const Ball side=dot(pv,n);
    const Ball angular=t::multiply(t::multiply(exact(radius),exact(2)),t::sphere_inverse_diameter());
    const Ball scaled=t::multiply(t::multiply(t::scale(exact(radius),scale),exact(2)),t::sphere_inverse_diameter());
    const auto plane=t::sign(t::subtract(t::multiply(norm,t::square(t::multiply(scaled,t::sinc(angular)))),
                                        t::square(side)));
    if (plane==PointWithin::outside) return plane;
    return start==PointWithin::within && end==PointWithin::within ? plane : PointWithin::refine;
}

__device__ inline bool zero(Ball b) { return b.center.hi==0 && b.center.lo==0 && b.error==0; }
__device__ __noinline__ PointWithin projection(LonLat p,LonLat a,LonLat b,double radius) {
    const double width=fmax(fmax(fabs(a.lat),fabs(b.lat)),
        fmax(fabs(p.lat),fmax(t::magnitude(longitude(a.lon,b.lon)),t::magnitude(longitude(a.lon,p.lon)))));
    if (width>0. && width<0x1p-128) return tiny_projection(p,a,b,radius,-ilogb(width));
    const auto pv=position(p,a.lon), av=position(a,a.lon), bv=position(b,a.lon);
    if (t::sign(dot(pv,av))==PointWithin::outside &&
        t::sign(dot(pv,bv))==PointWithin::outside) return PointWithin::outside;
    const auto n=normal(a,b);
    const Ball s=dot(pv,cross(n,av)), e=dot(pv,cross(bv,n));
    // The nearest plane point belongs to the minor arc exactly when its
    // two oriented endpoint half-space tests are nonnegative.
    const auto start=t::sign(s), end=t::sign(e);
    if (start==PointWithin::outside || end==PointWithin::outside) return PointWithin::outside;
    const auto norm=dot(n,n);
    if (zero(norm) || t::sign(t::negate(norm))!=PointWithin::outside) return PointWithin::refine;
    PointWithin plane=PointWithin::within;
    const auto half=t::sign(t::subtract(exact(radius),t::multiply(t::sphere_maximum(),exact(.5))));
    if (half!=PointWithin::within) {
        // For a plane normal n, sin(minimum angle) = |n·p| / |n|.
        // The minimum angle lies in [0, pi/2].
        const auto si=dot(pv,n);
        const double delta=fmax(t::magnitude(si),__ddiv_ru(radius,6371000.));
        const int exponent=delta>0 && delta<1 ? -ilogb(delta) : 0;
        const Ball x=t::multiply(t::multiply(exact(radius),exact(2)),t::sphere_inverse_diameter());
        const Ball sx=t::multiply(t::multiply(t::scale(exact(radius),exponent),exact(2)),t::sphere_inverse_diameter());
        const Ball allowed=t::multiply(norm,t::square(t::multiply(sx,t::sinc(x))));
        plane=t::sign(t::subtract(allowed,t::square(t::scale(si,exponent))));
        if (plane==PointWithin::outside && half==PointWithin::refine) plane=PointWithin::refine;
    }
    if (plane==PointWithin::outside) return plane;
    return start==PointWithin::within && end==PointWithin::within ? plane : PointWithin::refine;
}
__device__ inline PointWithin either(PointWithin a, PointWithin b) {
    if (a==PointWithin::within || b==PointWithin::within) return PointWithin::within;
    if (a==PointWithin::refine || b==PointWithin::refine) return PointWithin::refine;
    return PointWithin::outside;
}
}  // namespace detail

/// Compare the minimum sphere distance from a Point to a closed minor arc
/// with a finite nonnegative radius in meters. All positions use normalized
/// longitude/latitude degrees. The caller owns invalid and antipodal input
/// diagnostics. A refine result carries no Boolean. O(1) work and storage.
__device__ __noinline__ PointWithin compare_point(LonLat p,LonLat a,LonLat b,double r) {
    using namespace detail;
    const auto state=spherical_arc::point_arc(p,a,b).state;
    if (state==State::intersects) return PointWithin::within;
    if (state==State::antipodal || state==State::invalid) return PointWithin::refine;
    if (r==0 && state==State::disjoint) return PointWithin::outside;
    if (a.lat==0 && b.lat==0) {
        if (fabs(p.lat)==90)
            return t::sign(t::subtract(exact(r),t::multiply(t::sphere_maximum(),exact(.5))));
        const LonLat foot{p.lon,0};
        if (spherical_arc::point_arc(foot,a,b).state==State::intersects)
            return geography::point_within({p.lon,p.lat},{p.lon,0},r,true);
    }
    if (a.lon==b.lon && p.lat==0 && fmin(a.lat,b.lat)<=0 && fmax(a.lat,b.lat)>=0 &&
        t::magnitude(longitude(a.lon,p.lon))<=90)
        return geography::point_within({p.lon,0},{a.lon,0},r,true);
    const auto x=geography::point_within({p.lon,p.lat},{a.lon,a.lat},r,true);
    if (x==PointWithin::within ||
        geography::point_within({a.lon,a.lat},{b.lon,b.lat},0.,true)==PointWithin::within) return x;
    const auto y=geography::point_within({p.lon,p.lat},{b.lon,b.lat},r,true);
    if (y==PointWithin::within) return y;
    return either(either(x,y),projection(p,a,b,r));
}
/// Compare two closed minor arcs under compare_point's input contract.
__device__ __noinline__ PointWithin compare_arcs(LonLat a,LonLat b,LonLat c,LonLat d,double r) {
    using detail::either;
    auto state=spherical_arc::arc_arc(a,b,c,d).state;
    // Unresolved also covers a Point arc and a proven topology whose angle
    // underflows; the radius comparison needs only the topology.
    if (state==State::unresolved) state=spherical_arc::detail::sharpen_crossing(a,b,c,d);
    if (state==State::intersects) return PointWithin::within;
    if (state==State::antipodal || state==State::invalid) return PointWithin::refine;
    if (r==0) return state==State::disjoint ? PointWithin::outside : PointWithin::refine;
    const auto x=compare_point(a,c,d,r), y=compare_point(b,c,d,r);
    const auto z=compare_point(c,a,b,r), w=compare_point(d,a,b,r);
    const auto result=either(either(x,y),either(z,w));
    return result==PointWithin::outside && state==State::unresolved ? PointWithin::refine : result;
}
}  // namespace cugeo_geometry_cuda::geometry::spherical_arc_threshold
