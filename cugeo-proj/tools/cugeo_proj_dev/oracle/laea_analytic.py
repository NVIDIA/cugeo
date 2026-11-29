# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent analytic oracle for WGS84 Lambert azimuthal equal-area anchors.

Near the poles and the antipode, a binary64 evaluation cancels in the authalic
latitude. These functions evaluate those rows with stable identities in
``np.longdouble`` or ``Decimal`` precision. The nonpolar evaluations raise
``QualificationError`` when ``np.longdouble`` is no wider than binary64.
Angles are degrees; projected coordinates are metres.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Any

import numpy as np

from ..qualification.identity import QualificationError
from ..qualification.native_profiles.pairs import ConcretePair, _fixed_parameter
from .analytic import _DECIMAL_PI, _decimal_atanh_small, _decimal_sin_small
from .analytic import reference_fma as _reference_fma

LAEA_ANALYTIC_POLAR_CAP_DEGREES = 2.0
LAEA_STABLE_ANTIPODE_DENOMINATOR = 2.5e-3


def _laea_authalic_deficit(pole_sine_deficit: Any, es: Any, eccentricity: Any) -> Any:
    """Evaluate q(1) - q(1 - deficit) without subtracting nearly equal q."""
    sine = 1 - pole_sine_deficit
    return (
        pole_sine_deficit * (1 + es * sine) / (1 - es * sine * sine)
        + (1 - es)
        * np.arctanh(eccentricity * pole_sine_deficit / (1 - es * sine))
        / eccentricity
    )


def _laea_nonpolar_setup(
    pair: ConcretePair,
) -> tuple[float, float, float, float] | None:
    """Return ``(a, Rq, D, latitude0)`` for a registered nonpolar WGS84 LAEA."""
    if "PROJ:laea" not in pair.profile.get("method_identifiers", []):
        return None
    latitude0 = _fixed_parameter(pair.profile, "latitude_of_natural_origin", math.nan)
    if not math.isfinite(latitude0) or abs(latitude0) == 90.0:
        return None
    if (
        next(
            (
                parameter.get("value")
                for parameter in pair.profile.get("parameters", [])
                if parameter.get("id") == "ellipsoid"
                and parameter.get("presence") == "fixed"
            ),
            None,
        )
        != "WGS84"
    ):
        raise QualificationError(
            f"{pair.profile_id}: LAEA outline setup only supports fixed WGS84"
        )
    a = 6_378_137.0
    inverse_f = 298.257_223_563
    flattening = 1.0 / inverse_f
    es = flattening * (2.0 - flattening)
    eccentricity = math.sqrt(es)

    def authalic_q(sine: float) -> float:
        one_minus = 1.0 - es * sine * sine
        return (1.0 - es) * (
            sine / one_minus
            - math.log((1.0 - eccentricity * sine) / (1.0 + eccentricity * sine))
            / (2.0 * eccentricity)
        )

    qp = authalic_q(1.0)
    phi0 = math.radians(latitude0)
    beta0 = math.asin(authalic_q(math.sin(phi0)) / qp)
    rq = math.sqrt(0.5 * qp)
    m0 = math.cos(phi0) / math.sqrt(1.0 - es * math.sin(phi0) ** 2)
    d = m0 / (rq * math.cos(beta0))
    return a, rq, d, latitude0


def _laea_nonpolar_analytic_forward(
    pair: ConcretePair, longitude: float, latitude: float
) -> tuple[float, float]:
    """Evaluate a hard nonpolar WGS84 LAEA row with stable identities."""
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        raise QualificationError(
            "analytic LAEA anchors require np.longdouble with more than "
            "binary64 mantissa precision"
        )
    if _laea_nonpolar_setup(pair) is None:
        raise QualificationError(
            f"{pair.profile_id}: analytic LAEA forward requires nonpolar WGS84"
        )
    extended = np.longdouble
    pi = np.arccos(extended(-1.0))
    a = extended("6378137")
    inverse_flattening = extended("298.257223563")
    flattening = extended(1.0) / inverse_flattening
    es = flattening * (extended(2.0) - flattening)
    eccentricity = np.sqrt(es)

    def authalic_q(sine: np.longdouble) -> np.longdouble:
        return (extended(1.0) - es) * (
            sine / (extended(1.0) - es * sine * sine)
            + np.arctanh(eccentricity * sine) / eccentricity
        )

    latitude0 = extended(
        str(_fixed_parameter(pair.profile, "latitude_of_natural_origin", math.nan))
    )
    longitude0 = extended(
        str(_fixed_parameter(pair.profile, "longitude_of_natural_origin", math.nan))
    )
    if not np.isfinite(latitude0) or not np.isfinite(longitude0):
        raise QualificationError(
            f"{pair.profile_id}: fixed LAEA origin coordinates are required"
        )
    qp = authalic_q(extended(1.0))
    phi0 = latitude0 * pi / extended(180.0)
    sin_beta0 = authalic_q(np.sin(phi0)) / qp
    beta0 = np.arcsin(sin_beta0)
    cos_beta0 = np.cos(beta0)
    rq = np.sqrt(qp / extended(2.0))
    m0 = np.cos(phi0) / np.sqrt(extended(1.0) - es * np.sin(phi0) * np.sin(phi0))
    d = m0 / (rq * cos_beta0)
    extended_latitude = extended(latitude)
    pole_distance_degrees = extended(90.0) - np.abs(extended_latitude)
    if pole_distance_degrees <= extended(str(LAEA_ANALYTIC_POLAR_CAP_DEGREES)):
        pole_distance = pole_distance_degrees * pi / extended(180.0)
        sine_half = np.sin(extended(0.5) * pole_distance)
        pole_sine_deficit = extended(2.0) * sine_half * sine_half
        authalic_deficit = _laea_authalic_deficit(
            pole_sine_deficit, es, eccentricity
        )
        normalized_deficit = authalic_deficit / qp
        sin_beta = np.copysign(extended(1.0) - normalized_deficit, extended_latitude)
        cos_beta = np.sqrt(
            max(
                extended(0.0),
                normalized_deficit * (extended(2.0) - normalized_deficit),
            )
        )
    else:
        phi = extended_latitude * pi / extended(180.0)
        sin_beta = max(
            extended(-1.0),
            min(extended(1.0), authalic_q(np.sin(phi)) / qp),
        )
        cos_beta = np.sqrt(
            max(
                extended(0.0),
                (extended(1.0) - sin_beta) * (extended(1.0) + sin_beta),
            )
        )
    lam = (
        (
            np.remainder(
                extended(longitude) - longitude0 + extended(180.0), extended(360.0)
            )
            - extended(180.0)
        )
        * pi
        / extended(180.0)
    )
    cosine_lam = np.cos(lam)
    sine_lam = np.sin(lam)
    vector_x_azimuth = cos_beta * sine_lam
    north_numerator = cos_beta0 * sin_beta - sin_beta0 * cos_beta * cosine_lam
    denominator = (
        extended(1.0) + sin_beta0 * sin_beta + cos_beta0 * cos_beta * cosine_lam
    )
    if denominator <= extended(str(LAEA_STABLE_ANTIPODE_DENOMINATOR)):
        beta = np.arcsin(sin_beta)
        mu = pi - np.abs(lam)
        sine_mu = np.sin(mu)
        sine_half_mu = np.sin(extended(0.5) * mu)
        sum_half = extended(0.5) * (beta + beta0)
        difference_half = extended(0.5) * (beta0 - beta)
        vector_x_center = (
            -extended(2.0) * np.sin(sum_half) * np.sin(difference_half)
            + extended(2.0) * cos_beta * sine_half_mu * sine_half_mu
        )
        vector_x_azimuth = np.copysign(cos_beta * sine_mu, lam)
        vector_z = extended(2.0) * np.sin(sum_half) * np.cos(difference_half)
        denominator = extended(0.5) * (
            vector_x_center * vector_x_center
            + vector_x_azimuth * vector_x_azimuth
            + vector_z * vector_z
        )
        north_numerator = (
            np.sin(beta + beta0)
            - extended(2.0) * sin_beta0 * cos_beta * sine_half_mu * sine_half_mu
        )
    scale = rq * np.sqrt(extended(2.0) / denominator)
    x0 = extended(str(_fixed_parameter(pair.profile, "false_easting", 0.0)))
    y0 = extended(str(_fixed_parameter(pair.profile, "false_northing", 0.0)))
    x = x0 + a * scale * d * vector_x_azimuth
    y = y0 + a * (scale / d) * north_numerator
    return float(x), float(y)


def _laea_nonpolar_analytic_polar_forward(
    pair: ConcretePair, longitude: float, latitude: float
) -> tuple[float, float]:
    """Evaluate a nonpolar WGS84 LAEA polar-cap row without q cancellation."""
    if 90.0 - abs(latitude) > LAEA_ANALYTIC_POLAR_CAP_DEGREES:
        raise QualificationError(
            f"{pair.profile_id}: analytic LAEA polar forward requires latitude "
            f"within {LAEA_ANALYTIC_POLAR_CAP_DEGREES:g} degrees of a pole"
        )
    return _laea_nonpolar_analytic_forward(pair, longitude, latitude)


def _laea_nonpolar_analytic_inverse(
    pair: ConcretePair, projected_x: float, projected_y: float
) -> tuple[float, float]:
    """Invert one binary64 WGS84 EPSG:9820 input in extended precision."""
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        raise QualificationError(
            "analytic LAEA anchors require np.longdouble with more than "
            "binary64 mantissa precision"
        )
    setup = _laea_nonpolar_setup(pair)
    if setup is None:
        raise QualificationError(
            f"{pair.profile_id}: analytic LAEA inverse requires nonpolar WGS84"
        )
    _, _, _, latitude0 = setup
    extended = np.longdouble
    pi = np.arccos(extended(-1.0))
    a = extended("6378137")
    inverse_flattening = extended("298.257223563")
    flattening = extended(1.0) / inverse_flattening
    eccentricity_squared = flattening * (extended(2.0) - flattening)
    eccentricity = np.sqrt(eccentricity_squared)

    def authalic_q(sine: Any) -> Any:
        return (extended(1.0) - eccentricity_squared) * (
            sine / (extended(1.0) - eccentricity_squared * sine * sine)
            + np.arctanh(eccentricity * sine) / eccentricity
        )

    qp = authalic_q(extended(1.0))
    phi0 = extended(str(latitude0)) * pi / extended(180.0)
    beta0 = np.arcsin(authalic_q(np.sin(phi0)) / qp)
    sine_beta0, cosine_beta0 = np.sin(beta0), np.cos(beta0)
    rq = np.sqrt(qp / extended(2.0))
    m0 = np.cos(phi0) / np.sqrt(
        extended(1.0) - eccentricity_squared * np.sin(phi0) ** 2
    )
    d = m0 / (rq * cosine_beta0)

    x0 = extended(str(_fixed_parameter(pair.profile, "false_easting", 0.0)))
    y0 = extended(str(_fixed_parameter(pair.profile, "false_northing", 0.0)))
    normalized_x = (extended(projected_x) - x0) / a
    normalized_y = (extended(projected_y) - y0) / a
    adjusted_x = normalized_x / d
    adjusted_y = normalized_y * d
    unit_x = adjusted_x / (extended(2.0) * rq)
    unit_y = adjusted_y / (extended(2.0) * rq)
    unit_radius_squared = unit_x * unit_x + unit_y * unit_y
    half_angle_cosine = np.sqrt(max(extended(0.0), extended(1.0) - unit_radius_squared))
    cosine_ce = extended(1.0) - extended(2.0) * unit_radius_squared
    sine_ce_over_radius = half_angle_cosine / rq
    sine_beta = cosine_ce * sine_beta0 + adjusted_y * sine_ce_over_radius * cosine_beta0
    longitude_numerator = adjusted_x * sine_ce_over_radius
    longitude_denominator = (
        cosine_beta0 * cosine_ce - adjusted_y * sine_beta0 * sine_ce_over_radius
    )
    sine_beta = max(extended(-1.0), min(extended(1.0), sine_beta))
    cosine_beta = np.hypot(longitude_numerator, longitude_denominator)
    pole_distance = np.arctan2(cosine_beta, np.abs(sine_beta))
    if pole_distance <= extended(str(LAEA_ANALYTIC_POLAR_CAP_DEGREES)) * pi / 180:
        # The horizontal unit-vector components retain the polar distance when
        # rounding the vertical component to +/-1 would erase it.
        target_deficit = qp * cosine_beta**2 / (1 + np.abs(sine_beta))
        sine_deficit = target_deficit * (1 - eccentricity_squared) / 2
        tolerance = extended(32.0) * np.finfo(np.longdouble).eps * target_deficit
        for _ in range(24):
            residual = _laea_authalic_deficit(
                sine_deficit, eccentricity_squared, eccentricity
            ) - target_deficit
            if np.abs(residual) <= tolerance:
                break
            sine = 1 - sine_deficit
            derivative = 2 * (1 - eccentricity_squared) / (
                1 - eccentricity_squared * sine**2
            )**2
            sine_deficit = max(extended(0.0), sine_deficit - residual / derivative)
        else:
            raise QualificationError("extended-precision LAEA polar inverse did not converge")
        latitude = np.copysign(
            pi / 2 - 2 * np.arcsin(np.sqrt(sine_deficit / 2)), sine_beta
        )
    else:
        latitude = _laea_geodetic_latitude(sine_beta, qp, eccentricity_squared, authalic_q)
    longitude0 = extended(
        str(_fixed_parameter(pair.profile, "longitude_of_natural_origin", math.nan))
    )
    longitude = (
        (np.arctan2(longitude_numerator, longitude_denominator) + longitude0 * pi / 180)
        * 180
        / pi
    )
    longitude = (longitude + extended(180.0)) % extended(360.0) - extended(180.0)
    return float(longitude), float(latitude * extended(180.0) / pi)


def _laea_geodetic_latitude(
    sine_beta: Any, qp: Any, eccentricity_squared: Any, authalic_q: Any
) -> Any:
    """Invert authalic q away from the polar cancellation region."""
    extended = np.longdouble
    target_q = qp * sine_beta
    geodetic_sine = sine_beta
    tolerance = extended(32.0) * np.finfo(np.longdouble).eps * max(extended(1.0), qp)
    for _ in range(24):
        residual = authalic_q(geodetic_sine) - target_q
        if np.abs(residual) <= tolerance:
            break
        one_minus = extended(1.0) - eccentricity_squared * geodetic_sine**2
        derivative = (
            extended(2.0)
            * (extended(1.0) - eccentricity_squared)
            / one_minus**2
        )
        geodetic_sine = max(
            extended(-1.0),
            min(extended(1.0), geodetic_sine - residual / derivative),
        )
    else:
        raise QualificationError("extended-precision LAEA authalic inverse did not converge")
    return np.arcsin(geodetic_sine)


def _laea_nonpolar_polar_points(pair: ConcretePair) -> list[tuple[float, float]]:
    """Return bilateral polar-cap and exact cap-transition source rows."""
    if _laea_nonpolar_setup(pair) is None:
        return []
    longitude0 = _fixed_parameter(pair.profile, "longitude_of_natural_origin", math.nan)
    if not math.isfinite(longitude0):
        raise QualificationError(
            f"{pair.profile_id}: fixed longitude_of_natural_origin is required"
        )
    longitudes = sorted(
        {
            -180.0,
            180.0,
            longitude0,
            (longitude0 + 90.0 + 180.0) % 360.0 - 180.0,
            (longitude0 - 90.0 + 180.0) % 360.0 - 180.0,
        }
    )
    cap_latitude = 90.0 - LAEA_ANALYTIC_POLAR_CAP_DEGREES
    magnitudes = sorted(
        {
            90.0,
            90.0 - 1.0e-12,
            90.0 - 1.0e-9,
            90.0 - 1.0e-6,
            90.0 - 1.0e-3,
            float(np.nextafter(cap_latitude, 90.0)),
            cap_latitude,
            float(np.nextafter(cap_latitude, 0.0)),
        }
    )
    points = [
        (longitude, math.copysign(magnitude, sign))
        for magnitude in magnitudes
        for sign in (-1.0, 1.0)
        for longitude in longitudes
    ]
    margin_point = _laea_nonpolar_polar_oracle_margin_point(pair)
    if margin_point is not None:
        points.append(margin_point)
    return points


def _laea_nonpolar_polar_oracle_margin_point(
    pair: ConcretePair,
) -> tuple[float, float] | None:
    """Return the 5M row where PROJ 9.5.1 spends over half the error budget."""
    if pair.profile_id != "custom-wgs84-oblique-laea":
        return None
    return (
        float.fromhex("-0x1.32ab712e84000p+6"),
        float.fromhex("-0x1.6460c0b825cccp+6"),
    )


def _laea_nonpolar_antipode_anchor_points(
    pair: ConcretePair,
) -> list[tuple[float, float]]:
    if pair.profile_id != "custom-wgs84-oblique-laea":
        return []
    return [
        (-169.91939807713496, -35.22447573111858),
        (-169.2284566283226, -34.71842308596242),
        (
            float.fromhex("-0x1.540649cf44cccp+7"),
            float.fromhex("-0x1.17fef92ef0000p+5"),
        ),
        (
            float.fromhex("-0x1.50a30f711f333p+7"),
            float.fromhex("-0x1.32dccbef94000p+5"),
        ),
        (
            float.fromhex("-0x1.5afd338a18666p+7"),
            float.fromhex("-0x1.068be99821999p+5"),
        ),
    ]


def _laea_precise_hypot(first: float, second: float) -> float:
    """Mirror ``laea_precise_hypot`` including its operation ordering."""
    first_square = first * first
    second_square = second * second
    total = first_square + second_square
    if total == 0.0:
        return 0.0
    partial = total - first_square
    total_error = (
        (first_square - (total - partial))
        + (second_square - partial)
        + _reference_fma(first, first, -first_square)
        + _reference_fma(second, second, -second_square)
    )
    root = math.sqrt(total)
    return root + (_reference_fma(-root, root, total) + total_error) / (2.0 * root)


def _laea_south_polar_analytic_forward(
    pair: ConcretePair, longitude: float, latitude: float
) -> tuple[float, float]:
    """Evaluate EPSG:6932 without PROJ's near-pole q cancellation."""
    if pair.profile_id != "epsg-6932-south-polar-laea" or latitude < -90.0:
        raise QualificationError("south-polar LAEA anchor requires EPSG:6932")
    with localcontext() as context:
        context.prec = 90
        one = Decimal(1)
        es = Decimal.from_float(0.0066943799901413165)
        e = es.sqrt()
        pole_distance = (
            (Decimal(90) - abs(Decimal.from_float(latitude)))
            * _DECIMAL_PI
            / Decimal(180)
        )
        sine_half = _decimal_sin_small(pole_distance / 2)
        d = 2 * sine_half * sine_half
        sine = one - d
        deficit = d * (one + es * sine) / (one - es * sine * sine)
        deficit += (one - es) / e * _decimal_atanh_small(e * d / (one - es * sine))
        rho = Decimal(6_378_137) * deficit.sqrt()
    lam = math.radians(longitude)
    radius = float(rho)
    return radius * math.sin(lam), radius * math.cos(lam)
