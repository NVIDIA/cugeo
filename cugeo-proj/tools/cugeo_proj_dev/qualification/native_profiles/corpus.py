# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward corpora of the native-profile qualification and their expected values.

A forward corpus holds geographic inputs in degrees: deterministic random
rows, domain boundaries, adjacent floats, nonfinite and null rows. PROJ or an
analytic anchor fills the expected projected coordinates.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...oracle.laea_analytic import (
    LAEA_ANALYTIC_POLAR_CAP_DEGREES,
    _laea_nonpolar_analytic_forward,
    _laea_nonpolar_analytic_polar_forward,
    _laea_nonpolar_antipode_anchor_points,
    _laea_nonpolar_polar_oracle_margin_point,
    _laea_nonpolar_polar_points,
    _laea_nonpolar_setup,
    _laea_south_polar_analytic_forward,
)
from ...oracle.world_analytic import _moll_analytic_polar_forward
from ..identity import QualificationError
from .azimuthal import (
    _append_azimuthal_forward_boundary_rows,
    _apply_azimuthal_forward_conditioning,
)
from .pairs import (
    ConcretePair,
    Corpus,
    ONE_MICROMETRE,
    UTM_PROFILES,
    _fixed_parameter,
    _inside,
    _inside_any,
    _next_inside,
    _numeric_bounds,
    _oracle_transform,
    _utm_adjacent_outside,
    _utm_zone_and_hemisphere,
    geographic_intervals,
    stable_seed,
)


def _base_domain_rows(
    x_bounds: tuple[float, float], y_bounds: tuple[float, float]
) -> Corpus:
    corpus = Corpus()
    x_midpoint = x_bounds[0] + 0.5 * (x_bounds[1] - x_bounds[0])
    y_midpoint = y_bounds[0] + 0.5 * (y_bounds[1] - y_bounds[0])
    x_inside_lower, x_inside_upper = _next_inside(*x_bounds)
    y_inside_lower, y_inside_upper = _next_inside(*y_bounds)
    rows = [
        (x_midpoint, y_midpoint, 0, "centre"),
        (x_bounds[0], y_bounds[0], 0, "corner"),
        (x_bounds[0], y_bounds[1], 0, "corner"),
        (x_bounds[1], y_bounds[0], 0, "corner"),
        (x_bounds[1], y_bounds[1], 0, "corner"),
        (x_inside_lower, y_midpoint, 0, "adjacent-inside"),
        (x_inside_upper, y_midpoint, 0, "adjacent-inside"),
        (x_midpoint, y_inside_lower, 0, "adjacent-inside"),
        (x_midpoint, y_inside_upper, 0, "adjacent-inside"),
        (np.nextafter(x_bounds[0], -math.inf), y_midpoint, 3, "adjacent-outside"),
        (np.nextafter(x_bounds[1], math.inf), y_midpoint, 3, "adjacent-outside"),
        (x_midpoint, np.nextafter(y_bounds[0], -math.inf), 3, "adjacent-outside"),
        (x_midpoint, np.nextafter(y_bounds[1], math.inf), 3, "adjacent-outside"),
        (math.nan, y_midpoint, 2, "nonfinite"),
        (x_midpoint, math.nan, 2, "nonfinite"),
        (math.inf, y_midpoint, 2, "nonfinite"),
        (x_midpoint, -math.inf, 2, "nonfinite"),
        (np.finfo(np.float64).max, y_midpoint, 3, "huge-finite"),
        (x_midpoint, -np.finfo(np.float64).max, 3, "huge-finite"),
    ]
    for x, y, status, category in rows:
        corpus.append(x, y, valid=True, status=status, category=category)
    corpus.append(
        math.nan,
        math.inf,
        valid=False,
        status=1,
        category="null-precedence",
    )
    return corpus


def forward_corpus(
    pair: ConcretePair, random_rows: int, seed: int
) -> tuple[Corpus, tuple[tuple[float, float], tuple[float, float]]]:
    longitude_intervals, latitude_bounds = geographic_intervals(pair)
    bounds = (
        (longitude_intervals[0][0], longitude_intervals[-1][1]),
        latitude_bounds,
    )
    corpus = Corpus()
    for longitude_bounds in longitude_intervals:
        part = _base_domain_rows(longitude_bounds, latitude_bounds)
        for index in range(len(part.x)):
            corpus.append(
                part.x[index],
                part.y[index],
                valid=part.valid[index],
                status=part.expected_status[index],
                category=part.category[index],
            )

    if pair.profile_id in UTM_PROFILES:
        parsed = _utm_zone_and_hemisphere(pair.target)
        if parsed is None:
            raise QualificationError(f"could not derive UTM zone from {pair.target}")
        centre = -183.0 + 6.0 * parsed[0]
        lower, upper = longitude_intervals[0]
        # A nextafter of the raw longitude can disappear in the subtract/add
        # used by the specified wrapped zone delta. Find the first raw fp64
        # value that is actually outside after normalization.
        outside = (
            _utm_adjacent_outside(lower, centre, -math.inf),
            _utm_adjacent_outside(upper, centre, math.inf),
        )
        midpoint = lower + 0.5 * (upper - lower)
        outside_rows = [
            index
            for index, category in enumerate(corpus.category)
            if category == "adjacent-outside"
            and corpus.y[index]
            == latitude_bounds[0] + 0.5 * (latitude_bounds[1] - latitude_bounds[0])
        ]
        for index in outside_rows:
            corpus.x[index] = outside[0] if corpus.x[index] < midpoint else outside[1]

    rng = np.random.default_rng(
        stable_seed(seed, pair.profile_id, pair.source, pair.target, "forward")
    )
    lengths = np.asarray(
        [upper - lower for lower, upper in longitude_intervals], dtype=np.float64
    )
    probabilities = lengths / lengths.sum() if lengths.sum() else None
    selected_intervals = rng.choice(
        len(longitude_intervals), random_rows, p=probabilities
    )
    random_x = [
        rng.uniform(*longitude_intervals[int(index)]) for index in selected_intervals
    ]
    for x, y in zip(random_x, rng.uniform(*latitude_bounds, random_rows), strict=True):
        corpus.append(x, y, valid=True, status=0, category="random-interior")

    if pair.family == "moll":
        # Literal public-coordinate regression whose radian complement loses
        # enough significance to move Mollweide easting by 7.6 micrometres.
        # Keep the binary64 degree input so corpus refactors cannot hide it.
        corpus.append(
            173.0,
            89.99999999987547,
            valid=True,
            status=0,
            category="moll-polar-degree-cancellation",
        )

    if pair.profile_id == "epsg-6932-south-polar-laea":
        # A one-ULP device/host logarithm difference in authalic q is amplified
        # to several micrometres by the polar square root at this latitude.
        # Retain the exact reviewer-discovered binary64 inputs permanently.
        corpus.append(
            29.11605739283317,
            -89.98385011137933,
            valid=True,
            status=0,
            category="laea-south-near-pole-log-rounding",
        )
        # Cover the full polar cancellation band densely. Linear gaps target
        # every few metres out to 0.1 degree, while logarithmic gaps retain the
        # representational transition down to the exact pole.
        polar_gaps = np.unique(
            np.concatenate(
                (
                    np.linspace(0.0, 0.1, 16_385, dtype=np.float64),
                    np.geomspace(1.0e-12, 0.1, 4_096, dtype=np.float64),
                )
            )
        )
        polar_index = np.arange(polar_gaps.size, dtype=np.float64)
        polar_longitudes = -180.0 + 360.0 * np.remainder(
            polar_index * 0.6180339887498949, 1.0
        )
        for longitude, gap in zip(polar_longitudes, polar_gaps, strict=True):
            corpus.append(
                float(longitude),
                float(-90.0 + gap),
                valid=True,
                status=0,
                category="laea-south-dense-near-pole",
            )

    if pair.family == "eck4":
        # PROJ's six-step Eckert IV solve has a deliberately observable polar
        # fallback when Newton exhausts. Dense rows on both sides prevent a
        # mathematically smoother solver from silently changing that output.
        polar_magnitudes = {89.994 + index * 0.00001 for index in range(301)}
        for exponent in range(1, 16):
            polar_magnitudes.add(90.0 - 10.0**-exponent)
        polar_magnitudes.add(90.0)
        for magnitude in sorted(polar_magnitudes):
            for adjacent in (
                float(np.nextafter(magnitude, 0.0)),
                magnitude,
                float(np.nextafter(magnitude, math.inf)),
            ):
                if adjacent > 90.0:
                    continue
                for sign in (-1.0, 1.0):
                    for longitude in (-180.0, -137.0, 0.0, 151.0, 180.0):
                        corpus.append(
                            longitude,
                            math.copysign(adjacent, sign),
                            valid=True,
                            status=0,
                            category="eck4-bounded-solver-polar-transition",
                        )

    # Signed zero and the smallest subnormal exercise conversion behavior when
    # those values are inside this concrete profile's geographic domain.
    x_midpoint = bounds[0][0] + 0.5 * (bounds[0][1] - bounds[0][0])
    y_midpoint = latitude_bounds[0] + 0.5 * (latitude_bounds[1] - latitude_bounds[0])
    for x, y, category in (
        (-0.0, -0.0, "signed-zero"),
        (np.nextafter(0.0, 1.0), y_midpoint, "subnormal"),
        (x_midpoint, np.nextafter(0.0, -1.0), "subnormal"),
    ):
        if _inside_any(x, longitude_intervals) and _inside(y, latitude_bounds):
            corpus.append(x, y, valid=True, status=0, category=category)

    if pair.profile_id in UTM_PROFILES:
        representation = _numeric_bounds(
            pair.profile["validation_sample_bounds"],
            ("longitude_representation_degrees",),
        )
        if representation is not None:
            for longitude in (
                bounds[0][0] - 360.0,
                bounds[0][1] + 360.0,
                bounds[0][0] + 360.0,
                bounds[0][1] - 360.0,
            ):
                if _inside(longitude, representation):
                    corpus.append(
                        longitude,
                        y_midpoint,
                        valid=True,
                        status=0,
                        category="equivalent-longitude",
                    )
                    if abs(longitude) == 540.0:
                        corpus.append(
                            np.nextafter(longitude, math.copysign(math.inf, longitude)),
                            y_midpoint,
                            valid=True,
                            status=3,
                            category="adjacent-representation-outside",
                        )
    _append_laea_forward_antipode_rows(corpus, pair)
    for longitude, latitude in _laea_nonpolar_polar_points(pair):
        in_analytic_cap = 90.0 - abs(latitude) <= LAEA_ANALYTIC_POLAR_CAP_DEGREES
        corpus.append(
            longitude,
            latitude,
            valid=True,
            status=0,
            category=(
                "laea-analytic-polar-cap"
                if in_analytic_cap
                else "laea-polar-cap-adjacent-outside"
            ),
        )
    _append_azimuthal_forward_boundary_rows(corpus, pair)
    _apply_azimuthal_forward_conditioning(corpus, pair)
    return corpus, bounds


def _append_laea_forward_antipode_rows(corpus: Corpus, pair: ConcretePair) -> None:
    setup = _laea_nonpolar_setup(pair)
    if setup is None:
        return
    _, _, _, latitude0 = setup
    longitude0 = _fixed_parameter(pair.profile, "longitude_of_natural_origin", math.nan)
    if not math.isfinite(longitude0):
        raise QualificationError(
            f"{pair.profile_id}: fixed longitude_of_natural_origin is required"
        )
    longitude = (longitude0 + 360.0) % 360.0 - 180.0
    latitude = -latitude0
    intervals, latitude_bounds = geographic_intervals(pair)
    if not _inside_any(longitude, intervals) or not _inside(latitude, latitude_bounds):
        return
    corpus.append(
        longitude,
        latitude,
        valid=True,
        status=3,
        category="laea-antipode-exact",
    )
    corpus.append(
        float(np.nextafter(longitude, longitude0)),
        latitude,
        valid=True,
        status=3,
        category="laea-antipode-numerical-guard",
    )
    for anchor_longitude, anchor_latitude in _laea_nonpolar_antipode_anchor_points(
        pair
    ):
        corpus.append(
            anchor_longitude,
            anchor_latitude,
            valid=True,
            status=0,
            category="laea-analytic-near-antipode",
        )


def _record_oracle_anchor_violation(
    corpus: Corpus,
    row: int,
    proj_output: tuple[float, float],
    analytic_output: tuple[float, float],
    *,
    minimum_difference: float = ONE_MICROMETRE,
    kind: str = "proj-violates-analytic-anchor",
) -> None:
    difference = math.hypot(
        proj_output[0] - analytic_output[0],
        proj_output[1] - analytic_output[1],
    )
    if difference <= minimum_difference:
        return
    corpus.oracle_findings.append(
        {
            "kind": kind,
            "row": row,
            "category": corpus.category[row],
            "proj_output": list(proj_output),
            "analytic_output": list(analytic_output),
            "difference_metres": difference,
        }
    )


def fill_forward_oracle(corpus: Corpus, oracle: Any, pair: ConcretePair) -> None:
    candidates = [
        index for index, status in enumerate(corpus.expected_status) if status == 0
    ]
    if not candidates:
        return
    out_x, out_y = _oracle_transform(
        oracle,
        [corpus.x[index] for index in candidates],
        [corpus.y[index] for index in candidates],
    )
    for index, expected_x, expected_y in zip(candidates, out_x, out_y, strict=True):
        if pair.family == "moll" and abs(corpus.y[index]) >= 89.0:
            analytic = _moll_analytic_polar_forward(
                pair, oracle, corpus.x[index], corpus.y[index]
            )
            _record_oracle_anchor_violation(
                corpus, index, (float(expected_x), float(expected_y)), analytic
            )
            expected_x, expected_y = analytic
        elif (
            pair.profile_id == "epsg-6932-south-polar-laea" and corpus.y[index] <= -89.9
        ):
            analytic = _laea_south_polar_analytic_forward(
                pair, corpus.x[index], corpus.y[index]
            )
            if (
                corpus.category[index] == "laea-south-near-pole-log-rounding"
                or not corpus.oracle_findings
            ):
                _record_oracle_anchor_violation(
                    corpus, index, (float(expected_x), float(expected_y)), analytic
                )
            expected_x, expected_y = analytic
        elif (
            _laea_nonpolar_setup(pair) is not None
            and 90.0 - abs(corpus.y[index]) <= LAEA_ANALYTIC_POLAR_CAP_DEGREES
        ):
            analytic = _laea_nonpolar_analytic_polar_forward(
                pair, corpus.x[index], corpus.y[index]
            )
            _record_oracle_anchor_violation(
                corpus, index, (float(expected_x), float(expected_y)), analytic
            )
            if (
                corpus.x[index],
                corpus.y[index],
            ) == _laea_nonpolar_polar_oracle_margin_point(pair):
                _record_oracle_anchor_violation(
                    corpus,
                    index,
                    (float(expected_x), float(expected_y)),
                    analytic,
                    minimum_difference=0.5 * ONE_MICROMETRE,
                    kind="proj-near-precision-budget",
                )
            expected_x, expected_y = analytic
        elif corpus.category[index] == "laea-analytic-near-antipode":
            analytic = _laea_nonpolar_analytic_forward(
                pair, corpus.x[index], corpus.y[index]
            )
            _record_oracle_anchor_violation(
                corpus, index, (float(expected_x), float(expected_y)), analytic
            )
            expected_x, expected_y = analytic
        if math.isfinite(expected_x) and math.isfinite(expected_y):
            corpus.expected_x[index] = float(expected_x)
            corpus.expected_y[index] = float(expected_y)
        else:
            corpus.expected_status[index] = 3
