# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent analytic oracle for the poles and outlines of world projections.

The world families are eqearth, moll, eck4, eck6 and natearth. The functions
evaluate exact-pole branches, Mollweide polar caps and equatorial outlines
analytically, in ``Decimal`` precision where binary64 cancels. Angles are
degrees; projected coordinates are metres.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Any

from ..qualification.identity import QualificationError
from ..qualification.native_profiles.pairs import (
    ConcretePair,
    WORLD_FAMILIES,
    _fixed_parameter,
)
from .analytic import _DECIMAL_PI, _decimal_asin_small, _decimal_sin_small


def _world_central_meridian(pair: ConcretePair) -> float:
    inverse = (pair.profile.get("implementation_limits") or {}).get("inverse", {})
    value = inverse.get("central_meridian_degrees", 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _world_radius_and_authalic_ratio(
    pair: ConcretePair, oracle_forward: Any
) -> tuple[float, float]:
    if pair.family in {"moll", "eck4", "eck6", "natearth"}:
        # PROJ renders the selected authalic sphere with fewer decimal digits
        # than the canonical CRS text.  Reading that normalized display value
        # moves exact world-outline anchors by several binary64 projected
        # ULPs.  These profiles explicitly fix their authored sphere radius,
        # which is also what the native lowering and kernel retain.
        radius = _fixed_parameter(pair.profile, "sphere_radius", math.nan)
        if not math.isfinite(radius) or radius <= 0.0:
            raise QualificationError(
                f"{pair.profile_id}: world profile requires a positive sphere radius"
            )
        return radius, 1.0
    ellipsoid = oracle_forward.target_crs.ellipsoid
    semi_major = float(ellipsoid.semi_major_metre)
    if pair.family != "eqearth":
        return semi_major, 1.0
    semi_minor = float(ellipsoid.semi_minor_metre)
    inverse_flattening = float(ellipsoid.inverse_flattening)
    if inverse_flattening > 0.0 and math.isfinite(inverse_flattening):
        flattening = 1.0 / inverse_flattening
        es = flattening * (2.0 - flattening)
    else:
        es = max(0.0, 1.0 - (semi_minor / semi_major) ** 2)
    if es == 0.0:
        return semi_major, 1.0
    eccentricity = math.sqrt(es)
    qp = 1.0 + (1.0 - es) * math.atanh(eccentricity) / eccentricity
    return semi_major, math.sqrt(0.5 * qp)


def _normalized_longitude_radians(longitude: float, central_meridian: float) -> float:
    delta = math.radians(longitude - central_meridian)
    if delta > math.pi or delta < -math.pi:
        delta = math.fmod(delta + math.pi, 2.0 * math.pi)
        if delta < 0.0:
            delta += 2.0 * math.pi
        delta -= math.pi
    return delta


def _natural_x_scale(latitude_radians: float) -> float:
    p2 = latitude_radians * latitude_radians
    p4 = p2 * p2
    return 0.8707 + p2 * (
        -0.131979 + p2 * (-0.013791 + p4 * p2 * (0.003971 + p2 * -0.001529))
    )


def _natural_y(latitude_radians: float) -> float:
    p2 = latitude_radians * latitude_radians
    p4 = p2 * p2
    scale = 1.007226 + p2 * (
        0.015085 + p4 * (-0.044475 + p2 * (0.028874 + p2 * -0.005916))
    )
    return latitude_radians * scale


def _world_exact_pole(
    pair: ConcretePair,
    oracle_forward: Any,
    longitude: float,
    latitude: float,
) -> tuple[float, float]:
    """Evaluate a world projection's exact-pole branch independently."""
    if pair.family not in WORLD_FAMILIES or abs(latitude) != 90.0:
        raise QualificationError("exact world-pole anchor requires a world pole")
    radius, rqda = _world_radius_and_authalic_ratio(pair, oracle_forward)
    lam = _normalized_longitude_radians(longitude, _world_central_meridian(pair))
    sign = math.copysign(1.0, latitude)
    if pair.family == "eqearth":
        theta = math.pi / 3.0
        theta2 = theta * theta
        theta6 = theta2 * theta2 * theta2
        polynomial = theta * (
            1.340264 + -0.081106 * theta2 + theta6 * (0.000893 + 0.003796 * theta2)
        )
        derivative = (
            1.340264
            + 3.0 * -0.081106 * theta2
            + theta6 * (7.0 * 0.000893 + 9.0 * 0.003796 * theta2)
        )
        x_scale = rqda * (2.0 / math.sqrt(3.0)) * math.cos(theta) / derivative
        normalized_y = rqda * polynomial
    elif pair.family == "moll":
        x_scale = 0.0
        normalized_y = math.sqrt(2.0)
    elif pair.family == "eck4":
        x_scale = 0.42223820031577120149
        normalized_y = 1.32650042817700232218
    elif pair.family == "eck6":
        x_scale = 0.4410127717245515
        normalized_y = 0.882025543449103 * (math.pi / 2.0)
    else:
        x_scale = _natural_x_scale(math.pi / 2.0)
        normalized_y = _natural_y(math.pi / 2.0)
    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
    y0 = _fixed_parameter(pair.profile, "false_northing", 0.0)
    return radius * lam * x_scale + x0, sign * radius * normalized_y + y0


def _moll_analytic_polar_forward(
    pair: ConcretePair,
    oracle_forward: Any,
    longitude: float,
    latitude: float,
) -> tuple[float, float]:
    """Stable analytic Mollweide evaluation for the binary64 polar cap."""
    if pair.family != "moll" or abs(latitude) < 89.0:
        raise QualificationError("Mollweide polar anchor requires a polar row")
    if abs(latitude) == 90.0:
        return _world_exact_pole(pair, oracle_forward, longitude, latitude)
    radius, _ = _world_radius_and_authalic_ratio(pair, oracle_forward)
    polar_distance = math.radians(90.0 - abs(latitude))
    half_distance = 0.5 * polar_distance
    target = 2.0 * math.pi * math.sin(half_distance) ** 2
    u = math.cbrt(0.75 * target)
    for _ in range(20):
        u2 = u * u
        deficit = (
            u
            * u2
            * (4.0 / 3.0 + u2 * (-4.0 / 15.0 + u2 * (8.0 / 315.0 + u2 * -4.0 / 2835.0)))
        )
        derivative = 4.0 * math.sin(u) ** 2
        if derivative == 0.0:
            break
        correction = (deficit - target) / derivative
        u -= correction
        if abs(correction) <= 2.0 * math.ulp(max(u, 1.0)):
            break
    lam = _normalized_longitude_radians(longitude, _world_central_meridian(pair))
    x_scale = (2.0 * math.sqrt(2.0) / math.pi) * math.sin(u)
    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
    y0 = _fixed_parameter(pair.profile, "false_northing", 0.0)
    return (
        radius * lam * x_scale + x0,
        math.copysign(radius * math.sqrt(2.0) * math.cos(u), latitude) + y0,
    )


def _moll_analytic_polar_inverse(
    pair: ConcretePair,
    oracle_forward: Any,
    x: float,
    y: float,
) -> tuple[float, float]:
    """Invert an interior binary64 Mollweide polar coordinate analytically."""
    if pair.family != "moll":
        raise QualificationError("Mollweide polar inverse requires Mollweide")
    radius, _ = _world_radius_and_authalic_ratio(pair, oracle_forward)
    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
    y0 = _fixed_parameter(pair.profile, "false_northing", 0.0)
    with localcontext() as context:
        context.prec = 90
        decimal_radius = Decimal.from_float(radius)
        sqrt_two = Decimal(2).sqrt()
        normalized_y = abs(Decimal.from_float(y) - Decimal.from_float(y0)) / (
            decimal_radius * sqrt_two
        )
        if normalized_y >= 1:
            if x != x0:
                raise QualificationError("non-central Mollweide pole is not invertible")
            return _world_central_meridian(pair), math.copysign(90.0, y - y0)
        u = 2 * _decimal_asin_small(((1 - normalized_y) / 2).sqrt())
        equation_deficit = 2 * u - _decimal_sin_small(2 * u)
        polar_distance = 2 * _decimal_asin_small(
            (equation_deficit / (2 * _DECIMAL_PI)).sqrt()
        )
        latitude = Decimal(90) - polar_distance * Decimal(180) / _DECIMAL_PI
        x_scale = 2 * sqrt_two / _DECIMAL_PI * _decimal_sin_small(u)
        lam = (Decimal.from_float(x) - Decimal.from_float(x0)) / (
            decimal_radius * x_scale
        )
        longitude = (
            Decimal.from_float(_world_central_meridian(pair))
            + lam * Decimal(180) / _DECIMAL_PI
        )
    return float(longitude), math.copysign(float(latitude), y - y0)


def _moll_inverse_anchor_from_normalized_y(
    pair: ConcretePair,
    oracle_forward: Any,
    normalized_y: float,
    longitude: float,
) -> tuple[float, float, float, float]:
    """Construct an analytic inverse row at a polar branch boundary."""
    radius, _ = _world_radius_and_authalic_ratio(pair, oracle_forward)
    y_magnitude = abs(normalized_y)
    normalized_deficit = math.sqrt(2.0) - y_magnitude
    u = 2.0 * math.asin(math.sqrt(0.5 * normalized_deficit / math.sqrt(2.0)))
    lam = _normalized_longitude_radians(longitude, _world_central_meridian(pair))
    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
    y0 = _fixed_parameter(pair.profile, "false_northing", 0.0)
    x = radius * lam * (2.0 * math.sqrt(2.0) / math.pi) * math.sin(u) + x0
    y = radius * normalized_y + y0
    expected_longitude, expected_latitude = _moll_analytic_polar_inverse(
        pair, oracle_forward, x, y
    )
    return x, y, expected_longitude, expected_latitude


def _world_equatorial_outline(
    pair: ConcretePair,
    oracle_forward: Any,
    side: float,
    declared_x_bounds: tuple[float, float] | None,
) -> tuple[float, float, float]:
    """Return x, y, and represented longitude on the equatorial outline."""
    radius, rqda = _world_radius_and_authalic_ratio(pair, oracle_forward)
    if pair.family == "eqearth":
        x_scale = rqda * (2.0 / math.sqrt(3.0)) / 1.340264
    elif pair.family == "moll":
        x_scale = 2.0 * math.sqrt(2.0) / math.pi
    elif pair.family == "eck4":
        x_scale = 2.0 * 0.42223820031577120149
    elif pair.family == "eck6":
        x_scale = 2.0 * 0.4410127717245515
    elif pair.family == "natearth":
        x_scale = 0.8707
    else:
        raise QualificationError("equatorial outline requires a world family")
    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
    y0 = _fixed_parameter(pair.profile, "false_northing", 0.0)
    longitude = _world_central_meridian(pair) + math.copysign(180.0, side)
    longitude = (longitude + 180.0) % 360.0 - 180.0
    if longitude == -180.0 and side > 0.0:
        longitude = 180.0
    x = x0 + math.copysign(radius * (math.pi * x_scale), side)
    if declared_x_bounds is not None and _world_central_meridian(pair) != 0.0:
        x = max(x, declared_x_bounds[0]) if side < 0.0 else min(x, declared_x_bounds[1])
    return x, y0, longitude
