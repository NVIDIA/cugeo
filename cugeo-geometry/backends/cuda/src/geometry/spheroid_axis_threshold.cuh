// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "point_within.cuh"

namespace cugeo_geometry_cuda::geometry::ellipsoid_axis {
using geography::Point;
using geography::PointWithin;

__device__ inline double longitude(Point p) {
    return p.longitude==180 ? -180 : p.longitude;
}
__device__ inline bool exact_same(Point a,Point b) {
    return a.latitude==b.latitude &&
        (longitude(a)==longitude(b) || fabs(a.latitude)==90);
}

enum class Coverage { outside, inside, nonunique };
__device__ inline Coverage equator_covers(Point a,Point b,Point p) {
    const double lo=fmin(longitude(a),longitude(b)), hi=fmax(longitude(a),longitude(b));
    const auto width=rounded_trig::two_sum(hi,-lo);
    if (width.hi==180 && width.lo==0) return Coverage::nonunique;
    const double x=longitude(p);
    const bool wraps=width.hi>180 || (width.hi==180 && width.lo>0);
    const bool covered=wraps ? x>=hi || x<=lo : x>=lo && x<=hi;
    return covered ? Coverage::inside : Coverage::outside;
}
__device__ inline PointWithin combine(PointWithin a,PointWithin b) {
    if (a==PointWithin::within || b==PointWithin::within) return PointWithin::within;
    return a==PointWithin::refine || b==PointWithin::refine ? PointWithin::refine : PointWithin::outside;
}

/// Finite normalized endpoints. A strictly same-side arc and a unique
/// equatorial minor arc attain their minimum on this endpoint's meridian.
__device__ inline bool equator_witness(Point a,Point b,Point c,Point d,Point& nearest) {
    const bool left=a.latitude==0 && b.latitude==0, right=c.latitude==0 && d.latitude==0;
    if (left==right) return false;
    if (right) { const Point p=a,q=b; a=c; b=d; c=p; d=q; }
    if (!((c.latitude>0 && d.latitude>0) || (c.latitude<0 && d.latitude<0))) return false;
    if (fabs(c.latitude)>fabs(d.latitude)) { const Point p=c; c=d; d=p; }
    if (equator_covers(a,b,c)==Coverage::inside) { nearest=c; return true; }
    if (c.latitude==d.latitude && equator_covers(a,b,d)==Coverage::inside) { nearest=d; return true; }
    return false;
}

__device__ inline geography::PointDistanceBounds unscale_distance(
    geography::threshold::Ball lower_bound,geography::threshold::Ball upper_bound,int exponent) {
    using namespace geography::threshold;
    const double lo=ldexp(lower(lower_bound),-exponent);
    const auto& c=upper_bound.center;
    const double hi=ldexp(__dadd_ru(__dadd_ru(c.hi,c.lo),upper_bound.error),-exponent);
    // ldexp rounds to nearest; one outward step covers a subnormal conversion.
    return {fmax(0.,nextafter(lo,-double(INFINITY))),nextafter(hi,double(INFINITY))};
}

/// Enclose the meridian from the equator to p, in meters, without angle underflow.
__device__ inline geography::PointDistanceBounds equator_distance(Point p,bool sphere) {
    using namespace geography::threshold;
    const int exponent=p.latitude==0 ? 0 : max(0,-ilogb(fabs(p.latitude)));
    const Ball length=sphere
        ? divide(degree_radians(scale(exact(fabs(p.latitude)),exponent)),
                 multiply(exact(2),sphere_inverse_diameter()))
        : meridian_length(0.,p.latitude,exponent);
    return unscale_distance(length,length,exponent);
}

/// Meter bounds on a positive minimum, scaled by 2^exponent.
struct MeridianGap {
    geography::threshold::Ball lower,upper;
    int exponent;

    __device__ geography::PointDistanceBounds distance() const {
        return unscale_distance(lower,upper,exponent);
    }

    /// Finite nonnegative radius; inclusive. refine when the scaled bounds
    /// straddle the radius.
    __device__ PointWithin within(double radius) const {
        using namespace geography::threshold;
        const auto bounds=distance();
        if (radius<bounds.lower) return PointWithin::outside;
        if (radius>=bounds.upper) return PointWithin::within;
        const auto target=scale(exact(radius),exponent);
        if (sign(subtract(target,lower))==PointWithin::outside) return PointWithin::outside;
        return sign(subtract(target,upper))==PointWithin::within ? PointWithin::within : PointWithin::refine;
    }
};

/// Finite normalized endpoints. Accepts two arcs that each lie on one
/// meridian, with meridians 0 < delta <= 2^-26 degrees apart, no latitude at
/// a pole and one latitude interval inside the other. Such arcs are disjoint;
/// gap encloses their minimum in sphere or WGS84 meters. Returns false
/// otherwise.
__device__ inline bool meridian_gap(Point a,Point b,Point c,Point d,bool sphere,MeridianGap& gap) {
    using namespace geography::threshold;
    if (longitude(a)!=longitude(b) || longitude(c)!=longitude(d)) return false;
    const auto delta=wrapped_longitude(a,c);
    const double width=magnitude(delta);
    if (!(width>0 && width<=0x1p-26)) return false;
    const double alo=fmin(a.latitude,b.latitude), ahi=fmax(a.latitude,b.latitude);
    const double clo=fmin(c.latitude,d.latitude), chi=fmax(c.latitude,d.latitude);
    if (fmin(alo,clo)<=-90 || fmax(ahi,chi)>=90) return false;
    const bool left_contains=alo<=clo && ahi>=chi, right_contains=clo<=alo && chi>=ahi;
    if (!left_contains && !right_contains) return false;
    const double latitude=left_contains ? fmax(fabs(clo),fabs(chi)) : fmax(fabs(alo),fabs(ahi));
    const int exponent=-ilogb(width);
    const auto inverse_normal=sphere ? multiply(exact(2),sphere_inverse_diameter())
        : divide(square_root(subtract(exact(1),multiply(eccentricity(),
                                                        square(sine_degrees(exact(2*latitude),0))))),
                 exact(6378137));
    // The parallel at the inner arc's largest |latitude| L joins the arcs in
    // K*delta meters, K=N*cos(L) with N the prime-vertical radius (R on the
    // sphere). A path reaching h radians beyond L, over a pole included, costs
    // at least hypot(M*h, max(0,K-C*h)*delta): M >= 6335000 bounds the
    // meridional radius below and C = 6400000 >= |dK/dphi|. Its minimum over
    // h exceeds K*delta*(1-(C*delta/M)^2/2) > K*delta*(1-2^-64).
    const auto upper=multiply(divide(latitude_cosine(latitude),inverse_normal),degree_radians(scale(delta,exponent)));
    gap={multiply(upper,subtract(exact(1),exact(0x1p-64))),upper,exponent};
    return true;
}

/// Normalized finite XY. For a unique minor arc, decide when a meridian
/// or equatorial projection attains the minimum.
__device__ inline PointWithin point_arc(Point p,Point a,Point b,double radius) {
    if (exact_same(a,b)) return geography::point_within(p,a,radius,false);
    if (a.latitude==0 && b.latitude==0) {
        switch (equator_covers(a,b,p)) {
            case Coverage::nonunique: return PointWithin::refine;
            case Coverage::inside: return geography::point_within(p,{p.longitude,0.},radius,false);
            case Coverage::outside: break;
        }
        // At fixed latitudes, geodesic distance is monotone in the minor longitude gap.
        return combine(geography::point_within(p,a,radius,false),
                       geography::point_within(p,b,radius,false));
    }
    const double low = fmin(a.latitude, b.latitude), high = fmax(a.latitude, b.latitude);
    const bool north = low > 0. && p.latitude <= low, south = high < 0. && p.latitude >= high;
    if (north || south) {
        const double latitude = north ? low : high;
        // The meridian to the closest latitude is a lower bound for every point on the arc.
        const auto bound = geography::point_within(p, {p.longitude, latitude}, radius, false);
        const bool attained = fabs(p.latitude) == 90. ||
            (a.latitude == latitude && longitude(a) == longitude(p)) ||
            (b.latitude == latitude && longitude(b) == longitude(p));
        if (attained || bound == PointWithin::outside) return bound;
    }
    if (longitude(a)==longitude(b) && (longitude(p)==longitude(a) || fabs(p.latitude)==90)) {
        const double latitude=fmax(fmin(a.latitude,b.latitude),fmin(fmax(a.latitude,b.latitude),p.latitude));
        return geography::point_within(p,{p.longitude,latitude},radius,false);
    }
    return PointWithin::refine;
}

__device__ inline PointWithin hemisphere_to_equator(Point a,Point b,Point c,Point d,double radius) {
    if (equator_covers(a,b,c)==Coverage::nonunique ||
        (c.latitude<0 && d.latitude>0) || (c.latitude>0 && d.latitude<0))
        return PointWithin::refine;
    if (fabs(c.latitude)>fabs(d.latitude)) { const Point temporary=c; c=d; d=temporary; }
    Point nearest;
    if (equator_witness(a,b,c,d,nearest))
        return geography::point_within(nearest,{nearest.longitude,0.},radius,false);
    // On a same-hemisphere minor arc, z is concave toward its own pole.
    const auto lower=geography::point_within(c,{c.longitude,0.},radius,false);
    if (lower==PointWithin::outside) return lower;
    if (equator_covers(a,b,c)==Coverage::inside ||
        (c.latitude==d.latitude && equator_covers(a,b,d)==Coverage::inside)) return lower;
    return PointWithin::refine;
}

__device__ inline PointWithin arc_arc(Point a,Point b,Point c,Point d,double radius) {
    if (exact_same(a,b)) return point_arc(a,c,d,radius);
    if (exact_same(c,d)) return point_arc(c,a,b,radius);
    const bool left_eq=a.latitude==0 && b.latitude==0, right_eq=c.latitude==0 && d.latitude==0;
    if (left_eq!=right_eq)
        return left_eq ? hemisphere_to_equator(a,b,c,d,radius) : hemisphere_to_equator(c,d,a,b,radius);
    const bool equator=left_eq && right_eq;
    const bool meridian=longitude(a)==longitude(b) && longitude(a)==longitude(c) && longitude(c)==longitude(d);
    if (!equator && !meridian) return PointWithin::refine;
    if (equator && (equator_covers(a,b,c)==Coverage::nonunique || equator_covers(c,d,a)==Coverage::nonunique))
        return PointWithin::refine;
    return combine(combine(point_arc(a,c,d,radius),point_arc(b,c,d,radius)),
                   combine(point_arc(c,a,b,radius),point_arc(d,a,b,radius)));
}
}  // namespace cugeo_geometry_cuda::geometry::ellipsoid_axis
