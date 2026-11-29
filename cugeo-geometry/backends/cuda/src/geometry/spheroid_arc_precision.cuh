// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "spherical_arc_threshold.cuh"

namespace cugeo_geometry_cuda::geometry::spheroid_arc_precision {
namespace t = geography::threshold;
namespace s = spherical_arc_threshold::detail;
using spherical_arc::LonLat;
using t::Ball;

struct Coordinate { Ball longitude, latitude; };

namespace detail {
__device__ inline Ball unavailable() { return {{0, 0}, double(INFINITY)}; }
__device__ inline bool available(Ball x) {
    return isfinite(x.center.hi) && isfinite(x.center.lo) && isfinite(x.error) && x.error >= 0;
}
__device__ inline s::Vector divide(s::Vector x, Ball norm) {
    return {t::divide(x.x, norm), t::divide(x.y, norm), t::divide(x.z, norm)};
}
__device__ inline Ball signed_angle(Ball y, Ball x) {
    if (t::lower(y) >= 0) return t::arc_angle(y, x);
    if (t::lower(t::negate(y)) >= 0) return t::negate(t::arc_angle(t::negate(y), x));
    if (t::positive(x)) return {{0, 0}, __ddiv_ru(t::magnitude(y), t::lower(x))};
    const Ball negative_x = t::negate(x);
    if (t::positive(negative_x)) {
        // A negative x excludes the pole; choose the branch centered on pi modulo 2*pi.
        const Ball offset{{0, 0}, __ddiv_ru(t::magnitude(y), t::lower(negative_x))};
        return t::add(t::radians_pi(), offset);
    }
    return unavailable();
}
__device__ inline Ball degrees(Ball radians) {
    return t::divide(radians, t::multiply(t::half_degrees(), t::exact(2)));
}
} // namespace detail

/// Enclosed angular frame for normalized, finite binary64 longitude/latitude
/// endpoints in degrees. Repeated locations represent a Point. Antipodal or
/// invalid endpoints, or uncertifiable arithmetic, make available(frame) false.
/// No allocation or synchronization; O(1) work and storage.
struct Frame {
    LonLat first, last;
    s::Vector u, w;
    Ball theta;
    bool valid;

    __device__ Frame(LonLat a, LonLat b) : first(a), last(b), u{}, w{}, theta(detail::unavailable()), valid(false) {
        if (!spherical_arc::detail::valid(a) || !spherical_arc::detail::valid(b)) return;
        const auto longitude = s::longitude(a.lon, b.lon);
        const bool same_longitude = s::zero(longitude);
        const bool opposite = fabs(longitude.center.hi) == 180 && longitude.center.lo == 0;
        if (a.lat == -b.lat && (opposite || fabs(a.lat) == 90)) return;
        valid = true;
        if (a.lat == b.lat && (same_longitude || fabs(a.lat) == 90)) {
            theta = t::exact(0);
            return;
        }
        u = s::position(a, a.lon);
        const auto v = s::position(b, a.lon), normal = s::normal(a, b);
        const auto norm = t::square_root(s::dot(normal, normal));
        if (!t::positive(norm)) return;
        w = s::cross(detail::divide(normal, norm), u);
        theta = t::arc_angle(s::dot(w, v), s::dot(u, v));
    }
};

__device__ inline bool available(const Frame& frame) { return detail::available(frame.theta); }
__device__ inline bool available(Coordinate p) {
    return detail::available(p.longitude) && detail::available(p.latitude);
}

/// Enclose the location at exact binary64 angular fraction in [0,1], including
/// the exact supplied endpoints. Centers are double-double degrees; errors are
/// absolute degree radii. Longitude is represented modulo
/// 360, and may extend beyond [-180,180]. An unavailable result has infinite
/// errors and supplies no location; callers must retain numerical uncertainty.
/// See contracts/spheroid-arc-precision.md for the enclosure and branch proof.
__device__ inline Coordinate coordinate(const Frame& frame, double fraction) {
    const Coordinate unavailable{detail::unavailable(), detail::unavailable()};
    if (!frame.valid || !(fraction >= 0 && fraction <= 1)) return unavailable;
    if (fraction == 0) return {t::exact(frame.first.lon), t::exact(frame.first.lat)};
    if (fraction == 1) return {t::exact(frame.last.lon), t::exact(frame.last.lat)};
    if (!available(frame)) return unavailable;
    if (s::zero(frame.theta)) return {t::exact(frame.first.lon), t::exact(frame.first.lat)};
    const auto trig = t::sin_cos(t::multiply(frame.theta, t::exact(fraction)));
    const auto component = [&](Ball u, Ball w) {
        return t::add(t::multiply(u, trig.cosine), t::multiply(w, trig.sine));
    };
    const s::Vector p{component(frame.u.x, frame.w.x), component(frame.u.y, frame.w.y),
                      component(frame.u.z, frame.w.z)};
    const auto horizontal = t::square_root(t::add(t::square(p.x), t::square(p.y)));
    const auto longitude = detail::signed_angle(p.y, p.x);
    const auto latitude = detail::signed_angle(p.z, horizontal);
    Coordinate result{t::add(t::exact(frame.first.lon), detail::degrees(longitude)), detail::degrees(latitude)};
    return available(result) ? result : unavailable;
}
} // namespace cugeo_geometry_cuda::geometry::spheroid_arc_precision
