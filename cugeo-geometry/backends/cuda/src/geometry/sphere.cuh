// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owns: the great-circle central angle between two longitude/latitude Points
// in degrees on the unit sphere, and the coordinates of a Point cast to
// geography, for every caller of a spherical metric (the point-pair metric's
// SPHERE and GEOGRAPHY modes, device/point_pair_metric.cu).
// The sequence is the angle PostGIS 3.6.4's ST_DistanceSphere(a, b, 1.0)
// returns: each ordinate converted to radians as pi * d / 180; latitude
// reduced by remainder(lat, 2 pi) beyond +-2 pi, then reflected (pi - lat,
// -pi - lat) into [-pi/2, pi/2]; longitude reduced by remainder(lon, 2 pi)
// beyond +-2 pi, then shifted by 2 pi into (-pi, pi], -pi read as pi; an
// angle of +0 when both normalized ordinates differ by at most 1e-12 rad,
// else
// atan2(sqrt((cos(lat1) sin(dlon))^2 + (cos(lat0) sin(lat1) - sin(lat0)
// cos(lat1) cos(dlon))^2), sin(lat0) sin(lat1) + cos(lat0) cos(lat1) cos(dlon)).
// The result is in [0, pi] radians; a NaN or infinite ordinate gives NaN.
// The device's sincospi and atan2 round differently from the C library's sin,
// cos and atan2, so the angle differs from PostGIS's in its last bits
// (contracts/point-pair-metric.md bounds the difference).
// geography_coordinates is the Point PostgreSQL's geography(geometry) cast
// stores: an ordinate at most 1e-10 degrees outside [-180, 180] x [-90, 90]
// snaps to that boundary; a Point still outside it has both ordinates
// reduced in degrees, each by remainder(d, 360) beyond +-360, longitude then
// shifted by 360 into [-180, 180] with -180 read as 180, latitude reflected
// (180 - lat, -180 - lat) into [-90, 90].

namespace cugeo_geometry_cuda::geometry {

#ifdef __CUDACC__
namespace sphere_detail {

constexpr double pi = 3.14159265358979323846;

__device__ __forceinline__ double longitude(double lon) {
    if (lon == -pi) return pi;
    if (lon == -2.0 * pi) return 0.0;
    if (lon > 2.0 * pi) lon = remainder(lon, 2.0 * pi);
    if (lon < -2.0 * pi) lon = remainder(lon, -2.0 * pi);
    if (lon > pi) lon = -2.0 * pi + lon;
    if (lon < -pi) lon = 2.0 * pi + lon;
    if (lon == -2.0 * pi) lon *= -1.0;
    return lon;
}

__device__ __forceinline__ double longitude_degrees(double lon) {
    if (lon > 360.0) lon = remainder(lon, 360.0);
    if (lon < -360.0) lon = remainder(lon, -360.0);
    if (lon > 180.0) lon = -360.0 + lon;
    if (lon < -180.0) lon = 360 + lon;
    if (lon == -180.0) return 180.0;
    if (lon == -360.0) return 0.0;
    return lon;
}

__device__ __forceinline__ double latitude_degrees(double lat) {
    if (lat > 360.0) lat = remainder(lat, 360.0);
    if (lat < -360.0) lat = remainder(lat, -360.0);
    if (lat > 180.0) lat = 180.0 - lat;
    if (lat < -180.0) lat = -180.0 - lat;
    if (lat > 90.0) lat = 180.0 - lat;
    if (lat < -90.0) lat = -180.0 - lat;
    return lat;
}

// sin and cos of x through sincospi: x = pi * q + r, q = x / pi rounded and
// r its remainder against a two-word pi, so sin(x) = sinpi(q) + cospi(q) r
// and cos(x) = cospi(q) - sinpi(q) r to second order in |r| <= 2^-52 |x|.
// sin and cos themselves keep a large-argument reduction in local memory,
// which the point-pair kernels refuse.
__device__ __forceinline__ void sincos_radians(double x, double* s, double* c) {
    constexpr double pi_lo = 1.2246467991473532e-16;
    const double q = x / pi;
    const double r = fma(-q, pi_lo, fma(-q, pi, x));
    double sq = 0, cq = 0;
    sincospi(q, &sq, &cq);
    *s = fma(cq, r, sq);
    *c = fma(-sq, r, cq);
}

__device__ __forceinline__ double latitude(double lat) {
    if (lat > 2.0 * pi) lat = remainder(lat, 2.0 * pi);
    if (lat < -2.0 * pi) lat = remainder(lat, -2.0 * pi);
    if (lat > pi) lat = pi - lat;
    if (lat < -pi) lat = -pi - lat;
    if (lat > pi / 2) lat = pi - lat;
    if (lat < -pi / 2) lat = -pi - lat;
    return lat;
}

}  // namespace sphere_detail

__device__ __forceinline__ void geography_coordinates(double& lon, double& lat) {
    using namespace sphere_detail;
    constexpr double nudge = 1e-10;
    if (lon < -180.0 && -180.0 - lon <= nudge) lon = -180.0;
    if (lon > 180.0 && lon - 180.0 <= nudge) lon = 180.0;
    if (lat < -90.0 && -90.0 - lat <= nudge) lat = -90.0;
    if (lat > 90.0 && lat - 90.0 <= nudge) lat = 90.0;
    if (lon < -180.0 || lon > 180.0 || lat < -90.0 || lat > 90.0) {
        lon = longitude_degrees(lon);
        lat = latitude_degrees(lat);
    }
}

__device__ __forceinline__ double sphere_central_angle(double lon0, double lat0, double lon1,
                                                       double lat1) {
    using namespace sphere_detail;
    const double s_lat = latitude(pi * lat0 / 180.0), s_lon = longitude(pi * lon0 / 180.0);
    const double e_lat = latitude(pi * lat1 / 180.0), e_lon = longitude(pi * lon1 / 180.0);
    if (fabs(s_lat - e_lat) <= 1e-12 && fabs(s_lon - e_lon) <= 1e-12) return 0.0;
    const double d_lon = e_lon - s_lon;
    double sin_d_lon, cos_d_lon, sin_lat_e, cos_lat_e, sin_lat_s, cos_lat_s;
    sincos_radians(d_lon, &sin_d_lon, &cos_d_lon);
    sincos_radians(e_lat, &sin_lat_e, &cos_lat_e);
    sincos_radians(s_lat, &sin_lat_s, &cos_lat_s);
    const double a1 = cos_lat_e * sin_d_lon;
    const double a2 = cos_lat_s * sin_lat_e - sin_lat_s * cos_lat_e * cos_d_lon;
    return atan2(sqrt(a1 * a1 + a2 * a2), sin_lat_s * sin_lat_e + cos_lat_s * cos_lat_e * cos_d_lon);
}
#endif

}  // namespace cugeo_geometry_cuda::geometry
