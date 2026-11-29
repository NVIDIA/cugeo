# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Azimuthal implementation limits and boundary rows of the native-profile corpora.

The limits are execution restrictions of the ortho, gnom and aeqd profiles.
Rows outside them expect ``OUT_OF_DOMAIN``; boundary rows sit on and beside
the limit in metres or degrees.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...oracle.analytic import (
    physical_radial_domain as _physical_radial_domain,
    reference_fma as _reference_fma,
    unfused_multiply_add as _unfused_multiply_add,
)
from .pairs import (
    AZIMUTHAL_FAMILIES,
    ConcretePair,
    Corpus,
    _fixed_parameter,
    _inside,
    _oracle_transform,
    _required_domain_number,
)


def _azimuthal_forward_within_implementation_limits(
    pair: ConcretePair, longitude: float, latitude: float
) -> bool:
    if pair.family not in AZIMUTHAL_FAMILIES:
        return True
    longitude0 = _fixed_parameter(pair.profile, "longitude_of_origin", 0.0)
    latitude0 = _fixed_parameter(pair.profile, "latitude_of_origin", 0.0)
    lam = math.radians(longitude - longitude0)
    phi = math.radians(latitude)
    phi0 = math.radians(latitude0)
    cos_c = math.sin(phi0) * math.sin(phi) + math.cos(phi0) * math.cos(phi) * math.cos(
        lam
    )
    minimum = _required_domain_number(pair.profile, "forward", "minimum_cos_c")
    return math.isfinite(cos_c) and cos_c >= minimum


def _azimuthal_inverse_within_implementation_limits(
    pair: ConcretePair,
    x: float,
    y: float,
    recovered_longitude: float,
    recovered_latitude: float,
    radius_override: float | None = None,
    fused_reference: bool = False,
) -> bool:
    if pair.family not in AZIMUTHAL_FAMILIES:
        return True
    radius = (
        radius_override
        if radius_override is not None
        else _fixed_parameter(pair.profile, "sphere_radius", math.nan)
    )
    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
    y0 = _fixed_parameter(pair.profile, "false_northing", 0.0)
    maximum_rho = _required_domain_number(
        pair.profile, "inverse", "maximum_normalized_rho"
    )
    minimum_cos_phi_squared = _required_domain_number(
        pair.profile, "inverse", "minimum_cos_latitude_squared"
    )
    center_max_rho = _required_domain_number(
        pair.profile, "inverse", "centre_max_normalized_rho"
    )
    # Classify the authored physical radial boundary before normalizing.  At a
    # binary64 product such as ``a * (pi - 0.08)``, dividing the rounded
    # physical endpoint by ``a`` can land one normalized ULP above the
    # authored inclusive limit.  Conversely, multiplying an adjacent-outside
    # physical value by a rounded reciprocal can collapse it onto the limit.
    # The registry predicate is stated in metres as rho <= limit * a, so retain
    # that comparison in its public input representation.
    dx = x - x0
    dy = y - y0
    if not _physical_radial_domain(dx, dy, radius * maximum_rho):
        return False
    rho = math.hypot(dx / radius, dy / radius)
    if rho <= center_max_rho:
        return True
    if not math.isfinite(recovered_longitude) or not math.isfinite(recovered_latitude):
        return False
    # Classify the recovered-pole boundary from the projected input directly.
    # Evaluating cos(PROJ's binary64 degree output) adds inverse and unit-
    # conversion rounding that can move the predicate by hundreds of projected
    # input ULPs. This is the equivalent spherical predicate in the registry;
    # PROJ remains the independent coordinate oracle after status selection.
    cx = (x - x0) / radius
    cy = (y - y0) / radius
    phi0 = math.radians(_fixed_parameter(pair.profile, "latitude_of_origin", 0.0))
    sin_phi0 = math.sin(phi0)
    cos_phi0 = math.cos(phi0)
    multiply_add = _reference_fma if fused_reference else _unfused_multiply_add
    if pair.family == "ortho":
        cos_c_squared = max(0.0, multiply_add(-cx, cx, multiply_add(-cy, cy, 1.0)))
        cos_c = math.sqrt(cos_c_squared)
        lam_denominator = multiply_add(cos_c, cos_phi0, -cy * sin_phi0)
        horizontal_squared = multiply_add(cx, cx, lam_denominator * lam_denominator)
        scale_squared = 1.0
    elif pair.family == "gnom":
        norm_squared = multiply_add(cx, cx, multiply_add(cy, cy, 1.0))
        lam_denominator = multiply_add(-cy, sin_phi0, cos_phi0)
        horizontal_squared = multiply_add(cx, cx, lam_denominator * lam_denominator)
        scale_squared = norm_squared
    else:
        extended_rho = math.sqrt(cx * cx + cy * cy)
        sin_c = math.sin(extended_rho)
        cos_c = math.cos(extended_rho)
        radial_y = cy * sin_c
        lam_numerator = cx * sin_c
        lam_denominator = multiply_add(
            extended_rho * cos_c, cos_phi0, -radial_y * sin_phi0
        )
        horizontal_squared = multiply_add(
            lam_numerator, lam_numerator, lam_denominator * lam_denominator
        )
        scale_squared = extended_rho * extended_rho
    return horizontal_squared >= minimum_cos_phi_squared * scale_squared


def _apply_azimuthal_forward_conditioning(corpus: Corpus, pair: ConcretePair) -> None:
    if pair.family not in AZIMUTHAL_FAMILIES:
        return
    for index, status in enumerate(corpus.expected_status):
        if status == 0 and not _azimuthal_forward_within_implementation_limits(
            pair, corpus.x[index], corpus.y[index]
        ):
            corpus.expected_status[index] = 3
            corpus.category[index] = f"{corpus.category[index]}-implementation-limit"


def _apply_azimuthal_inverse_conditioning(corpus: Corpus, pair: ConcretePair) -> None:
    if pair.family not in AZIMUTHAL_FAMILIES:
        return
    for index, status in enumerate(corpus.expected_status):
        if status == 0 and not _azimuthal_inverse_within_implementation_limits(
            pair,
            corpus.x[index],
            corpus.y[index],
            corpus.expected_x[index],
            corpus.expected_y[index],
        ):
            corpus.expected_status[index] = 3
            corpus.category[index] = f"{corpus.category[index]}-implementation-limit"


def _azimuthal_destination(
    longitude0: float, latitude0: float, central_angle: float
) -> tuple[float, float]:
    """Return the spherical destination at an eastward azimuth."""
    phi0 = math.radians(latitude0)
    sin_c = math.sin(central_angle)
    cos_c = math.cos(central_angle)
    phi = math.asin(max(-1.0, min(1.0, math.sin(phi0) * cos_c)))
    delta = math.atan2(sin_c * math.cos(phi0), cos_c - math.sin(phi0) * math.sin(phi))
    longitude = (longitude0 + math.degrees(delta) + 180.0) % 360.0 - 180.0
    return longitude, math.degrees(phi)


def _append_azimuthal_forward_boundary_rows(corpus: Corpus, pair: ConcretePair) -> None:
    if pair.family not in AZIMUTHAL_FAMILIES:
        return
    minimum_cos_c = _required_domain_number(pair.profile, "forward", "minimum_cos_c")
    boundary = math.acos(minimum_cos_c)
    longitude0 = _fixed_parameter(pair.profile, "longitude_of_origin", 0.0)
    latitude0 = _fixed_parameter(pair.profile, "latitude_of_origin", 0.0)
    for central_angle, category in (
        (
            float(np.nextafter(boundary, 0.0)),
            "intrinsic-cos-c-adjacent-inside",
        ),
        (boundary, "intrinsic-cos-c-exact"),
        (
            float(np.nextafter(boundary, math.inf)),
            "intrinsic-cos-c-adjacent-outside",
        ),
    ):
        longitude, latitude = _azimuthal_destination(
            longitude0, latitude0, central_angle
        )
        corpus.append(longitude, latitude, valid=True, status=0, category=category)


def _append_azimuthal_inverse_boundary_rows(
    corpus: Corpus,
    pair: ConcretePair,
    oracle_forward: Any,
    oracle_inverse: Any,
    declared_inverse_bounds: tuple[tuple[float, float], tuple[float, float]] | None,
) -> None:
    if pair.family not in AZIMUTHAL_FAMILIES:
        return
    radius = _fixed_parameter(pair.profile, "sphere_radius", math.nan)
    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
    y0 = _fixed_parameter(pair.profile, "false_northing", 0.0)
    maximum_rho = _required_domain_number(
        pair.profile, "inverse", "maximum_normalized_rho"
    )
    # The prepared plan rounds the normalized radius into a physical rectangle.
    # Use that exact binary64 boundary so this exercises the descriptor accepted
    # by the public planner rather than recomputing it from the authored radius.
    radial_boundary = (
        declared_inverse_bounds[0][1]
        if declared_inverse_bounds is not None
        else x0 + radius * maximum_rho
    )
    effective_radius = (radial_boundary - x0) / maximum_rho
    for x, status, category in (
        (
            float(np.nextafter(radial_boundary, x0)),
            0,
            "intrinsic-rho-adjacent-inside",
        ),
        (radial_boundary, 0, "intrinsic-rho-exact"),
        (
            float(np.nextafter(radial_boundary, math.inf)),
            3,
            "intrinsic-rho-adjacent-outside",
        ),
    ):
        if status != 0:
            corpus.append(x, y0, valid=True, status=status, category=category)
            continue
        longitude, latitude = _oracle_transform(oracle_inverse, [x], [y0])
        corpus.append(
            x,
            y0,
            valid=True,
            status=status,
            category=category,
            expected=(float(longitude[0]), float(latitude[0])),
        )

    # Rotated last-inside/first-outside pairs exercise the compensated radial
    # predicate where a normalized or squared comparison can change status by
    # one binary64 ULP. The three family limits are shared by their registered
    # equatorial, oblique, and polar-origin profiles.
    rotated_transitions = {
        "ortho": (
            (556_989.7807212716, 6_346_611.268119634),
            (556_989.7807212716, 6_346_611.268119635),
        ),
        "gnom": (
            (19_003_796.094409265, -60_587_096.52311585),
            (19_003_796.094409265, -60_587_096.52311586),
        ),
        "aeqd": (
            (-14_382_696.136732548, -13_175_727.827020695),
            (-14_382_696.13673255, -13_175_727.827020695),
        ),
    }
    inside_delta, outside_delta = rotated_transitions[pair.family]
    rotated_inside = (x0 + inside_delta[0], y0 + inside_delta[1])
    rotated_outside = (x0 + outside_delta[0], y0 + outside_delta[1])
    longitude, latitude = _oracle_transform(
        oracle_inverse, [rotated_inside[0]], [rotated_inside[1]]
    )
    corpus.append(
        *rotated_inside,
        valid=True,
        status=0,
        category="intrinsic-rho-rotated-last-inside",
        expected=(float(longitude[0]), float(latitude[0])),
    )
    corpus.append(
        *rotated_outside,
        valid=True,
        status=3,
        category="intrinsic-rho-rotated-first-outside",
    )

    minimum_cos_phi_squared = _required_domain_number(
        pair.profile, "inverse", "minimum_cos_latitude_squared"
    )
    gap_degrees = math.degrees(math.asin(math.sqrt(minimum_cos_phi_squared)))
    longitude0 = _fixed_parameter(pair.profile, "longitude_of_origin", 0.0)
    for pole in (-90.0, 90.0):
        boundary_latitude = math.copysign(90.0 - gap_degrees, pole)
        projected_x, projected_y = _oracle_transform(
            oracle_forward, [longitude0], [boundary_latitude]
        )
        base_x = float(projected_x[0])
        base_y = float(projected_y[0])
        if not math.isfinite(base_x) or not math.isfinite(base_y):
            # Some origin/pole combinations lie beyond the method's radial or
            # horizon boundary, so the pole exclusion is unreachable there.
            continue
        if declared_inverse_bounds is not None and not (
            _inside(base_x, declared_inverse_bounds[0])
            and _inside(base_y, declared_inverse_bounds[1])
        ):
            continue

        # A geographic nextafter often projects to the same binary64 ordinate.
        # Scan projected nextafters instead and select the independently
        # recovered PROJ transition. The retained pair is therefore adjacent
        # in the actual public input representation and brackets the exact
        # registry predicate without relying on a lossy round trip.
        vary_x = abs(base_x - x0) >= abs(base_y - y0)
        base = base_x if vary_x else base_y
        below: list[float] = []
        above: list[float] = []
        low = base
        high = base
        for _ in range(2048):
            low = float(np.nextafter(low, -math.inf))
            high = float(np.nextafter(high, math.inf))
            below.append(low)
            above.append(high)
        values = list(reversed(below)) + [base] + above
        candidate_x = values if vary_x else [base_x] * len(values)
        candidate_y = [base_y] * len(values) if vary_x else values
        recovered_longitude, recovered_latitude = _oracle_transform(
            oracle_inverse, candidate_x, candidate_y
        )
        qualified = [
            _azimuthal_inverse_within_implementation_limits(
                pair,
                candidate_x[index],
                candidate_y[index],
                float(recovered_longitude[index]),
                float(recovered_latitude[index]),
                effective_radius,
                True,
            )
            for index in range(len(values))
        ]
        transitions = [
            index
            for index in range(len(values) - 1)
            if qualified[index] != qualified[index + 1]
        ]
        if not transitions:
            continue
        transition = min(transitions, key=lambda index: abs(index - len(below)))
        # CUDA and host libm may place the transition several hundred
        # projected-input ULPs apart near polar origins because the prepared
        # binary64 origin and device sincos errors are amplified by the
        # recovered-longitude conditioning test. Exercise both sides 1,024
        # inputs from that representational ambiguity; at these magnitudes the
        # physical separation remains only a few nanometres.
        for index in (
            max(0, transition - 1024),
            min(len(values) - 1, transition + 1025),
        ):
            accepted = qualified[index]
            corpus.append(
                candidate_x[index],
                candidate_y[index],
                valid=True,
                status=0 if accepted else 3,
                category=(
                    "intrinsic-pole-near-inside"
                    if accepted
                    else "intrinsic-pole-near-outside"
                ),
                expected=(
                    float(recovered_longitude[index]),
                    float(recovered_latitude[index]),
                ),
            )
