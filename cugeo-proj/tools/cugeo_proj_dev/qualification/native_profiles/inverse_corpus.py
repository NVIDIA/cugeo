# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inverse corpora of the native-profile qualification.

Inverse inputs are independently generated geographic coordinates projected
by PROJ or an analytic anchor. The expected values are those geographic
coordinates in degrees.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...oracle.laea_analytic import (
    LAEA_ANALYTIC_POLAR_CAP_DEGREES,
    _laea_nonpolar_analytic_forward,
    _laea_nonpolar_analytic_inverse,
    _laea_nonpolar_analytic_polar_forward,
    _laea_nonpolar_antipode_anchor_points,
    _laea_nonpolar_polar_oracle_margin_point,
    _laea_nonpolar_polar_points,
    _laea_nonpolar_setup,
    _laea_precise_hypot,
)
from ...oracle.world_analytic import (
    _moll_analytic_polar_forward,
    _moll_analytic_polar_inverse,
    _moll_inverse_anchor_from_normalized_y,
    _world_central_meridian,
    _world_equatorial_outline,
    _world_exact_pole,
    _world_radius_and_authalic_ratio,
)
from ..identity import QualificationError
from .azimuthal import (
    _append_azimuthal_inverse_boundary_rows,
    _apply_azimuthal_inverse_conditioning,
)
from .corpus import _base_domain_rows, _record_oracle_anchor_violation
from .pairs import (
    ConcretePair,
    Corpus,
    ONE_MICROMETRE,
    WORLD_FAMILIES,
    _fixed_parameter,
    _inside,
    _inside_any,
    _oracle_transform,
    _snap_oracle_boundary,
    geographic_intervals,
    inverse_bounds,
    stable_seed,
)

ECKERT4_INVERSE_CONVERGENCE_LATITUDES = (
    87.58,
    87.94817,
    88.225,
    88.231,
    88.23832681844384,
    88.23906,
    88.23907,
    88.239073,
    88.2391,
)


def _append_laea_inverse_outline_rows(corpus: Corpus, pair: ConcretePair) -> None:
    setup = _laea_nonpolar_setup(pair)
    if setup is None:
        return
    a, rq, d, _ = setup
    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
    y0 = _fixed_parameter(pair.profile, "false_northing", 0.0)
    limit = 2.0 * rq
    boundary = x0 + a * d * limit

    def radius(x: float) -> float:
        return _laea_precise_hypot(((x - x0) / a) / d, 0.0)

    # Derive the first strict-outline rejection from the exact immutable setup
    # sequence instead of asserting that a rounded algebraic endpoint is it.
    while radius(boundary) < limit:
        boundary = float(np.nextafter(boundary, math.inf))
    while radius(float(np.nextafter(boundary, -math.inf))) >= limit:
        boundary = float(np.nextafter(boundary, -math.inf))
    corpus.append(
        boundary,
        y0,
        valid=True,
        status=3,
        category="laea-inverse-outline-first-rejected",
    )
    corpus.append(
        float(np.nextafter(boundary, math.inf)),
        y0,
        valid=True,
        status=3,
        category="laea-inverse-outline-adjacent-outside",
    )


def _move_toward(value: float, target: float, ulps: int) -> float:
    for _ in range(ulps):
        value = float(np.nextafter(value, target))
    return value


def inverse_corpus(
    pair: ConcretePair,
    oracle_forward: Any,
    oracle_inverse: Any,
    random_rows: int,
    seed: int,
    declared_inverse_bounds: tuple[tuple[float, float], tuple[float, float]]
    | None = None,
) -> Corpus:
    longitude_intervals, latitude_bounds = geographic_intervals(pair)
    rng = np.random.default_rng(
        stable_seed(seed, pair.profile_id, pair.source, pair.target, "inverse")
    )
    lengths = np.asarray(
        [upper - lower for lower, upper in longitude_intervals], dtype=np.float64
    )
    probabilities = lengths / lengths.sum() if lengths.sum() else None
    selected_intervals = rng.choice(
        len(longitude_intervals), random_rows, p=probabilities
    )
    inverse_longitude = np.asarray(
        [rng.uniform(*longitude_intervals[int(index)]) for index in selected_intervals]
    )
    inverse_latitude = rng.uniform(*latitude_bounds, random_rows)
    boundary_longitudes = []
    boundary_latitudes = []
    for lower, upper in longitude_intervals:
        midpoint = lower + 0.5 * (upper - lower)
        boundary_longitudes.extend([lower, lower, upper, upper, midpoint])
        boundary_latitudes.extend(
            [
                latitude_bounds[0],
                latitude_bounds[1],
                latitude_bounds[0],
                latitude_bounds[1],
                latitude_bounds[0] + 0.5 * (latitude_bounds[1] - latitude_bounds[0]),
            ]
        )
    seed_longitude = np.concatenate(
        (inverse_longitude, np.asarray(boundary_longitudes, dtype=np.float64))
    )
    seed_latitude = np.concatenate(
        (inverse_latitude, np.asarray(boundary_latitudes, dtype=np.float64))
    )
    laea_polar_points = _laea_nonpolar_polar_points(pair)
    if laea_polar_points:
        seed_longitude = np.concatenate(
            (
                seed_longitude,
                np.asarray(
                    [longitude for longitude, _ in laea_polar_points],
                    dtype=np.float64,
                ),
            )
        )
        seed_latitude = np.concatenate(
            (
                seed_latitude,
                np.asarray(
                    [latitude for _, latitude in laea_polar_points],
                    dtype=np.float64,
                ),
            )
        )
    laea_antipode_points = _laea_nonpolar_antipode_anchor_points(pair)
    if laea_antipode_points:
        seed_longitude = np.concatenate(
            (
                seed_longitude,
                np.asarray(
                    [longitude for longitude, _ in laea_antipode_points],
                    dtype=np.float64,
                ),
            )
        )
        seed_latitude = np.concatenate(
            (
                seed_latitude,
                np.asarray(
                    [latitude for _, latitude in laea_antipode_points],
                    dtype=np.float64,
                ),
            )
        )
    eck4_convergence_seed_range = range(0)
    if pair.family == "eck4":
        polar_magnitudes = {89.994 + index * 0.00001 for index in range(301)}
        for exponent in range(1, 16):
            polar_magnitudes.add(90.0 - 10.0**-exponent)
        polar_magnitudes.add(90.0)
        polar_longitudes: list[float] = []
        polar_latitudes: list[float] = []
        for magnitude in sorted(polar_magnitudes):
            for adjacent in (
                float(np.nextafter(magnitude, 0.0)),
                magnitude,
                float(np.nextafter(magnitude, math.inf)),
            ):
                if adjacent > 90.0:
                    continue
                for sign in (-1.0, 1.0):
                    for longitude in (-137.0, 0.0, 151.0):
                        polar_longitudes.append(longitude)
                        polar_latitudes.append(math.copysign(adjacent, sign))
        seed_longitude = np.concatenate(
            (seed_longitude, np.asarray(polar_longitudes, dtype=np.float64))
        )
        seed_latitude = np.concatenate(
            (seed_latitude, np.asarray(polar_latitudes, dtype=np.float64))
        )
        convergence_longitudes: list[float] = []
        convergence_latitudes: list[float] = []
        for magnitude in ECKERT4_INVERSE_CONVERGENCE_LATITUDES:
            for adjacent in (
                float(np.nextafter(magnitude, 0.0)),
                magnitude,
                float(np.nextafter(magnitude, math.inf)),
            ):
                for sign in (-1.0, 1.0):
                    for longitude in (-179.999, 179.999):
                        convergence_longitudes.append(longitude)
                        convergence_latitudes.append(math.copysign(adjacent, sign))
        convergence_start = len(seed_longitude)
        seed_longitude = np.concatenate(
            (seed_longitude, np.asarray(convergence_longitudes, dtype=np.float64))
        )
        seed_latitude = np.concatenate(
            (seed_latitude, np.asarray(convergence_latitudes, dtype=np.float64))
        )
        eck4_convergence_seed_range = range(convergence_start, len(seed_longitude))
    projected_x, projected_y = _oracle_transform(
        oracle_forward, seed_longitude, seed_latitude
    )
    analytic_anchors: dict[int, tuple[float, float]] = {}
    analytic_expectations: dict[int, tuple[float, float]] = {}
    analytic_expectation_categories: dict[int, str] = {}
    if _laea_nonpolar_setup(pair) is not None:
        antipode_anchor_set = set(laea_antipode_points)
        for index, (longitude, latitude) in enumerate(
            zip(seed_longitude, seed_latitude, strict=True)
        ):
            is_polar = 90.0 - abs(float(latitude)) <= LAEA_ANALYTIC_POLAR_CAP_DEGREES
            is_antipode_anchor = (
                float(longitude),
                float(latitude),
            ) in antipode_anchor_set
            if not is_polar and not is_antipode_anchor:
                continue
            analytic = (
                _laea_nonpolar_analytic_polar_forward(
                    pair, float(longitude), float(latitude)
                )
                if is_polar
                else _laea_nonpolar_analytic_forward(
                    pair, float(longitude), float(latitude)
                )
            )
            analytic_anchors[index] = analytic
            # The inverse operation receives the rounded binary64 projected
            # coordinates. Near a pole, rounding that input can represent a
            # geographic point several micrometres from its forward seed, so
            # invert the actual input rather than reusing the seed coordinates.
            analytic_expectations[index] = _laea_nonpolar_analytic_inverse(
                pair, *analytic
            )
            analytic_expectation_categories[index] = (
                "laea-inverse-analytic-polar-anchor"
                if is_polar
                else "laea-inverse-analytic-near-antipode"
            )
            projected_x[index], projected_y[index] = analytic
    if pair.family in WORLD_FAMILIES:
        for index, (longitude, latitude) in enumerate(
            zip(seed_longitude, seed_latitude, strict=True)
        ):
            if pair.family == "moll" and abs(float(latitude)) >= 89.0:
                analytic = _moll_analytic_polar_forward(
                    pair, oracle_forward, float(longitude), float(latitude)
                )
                analytic_anchors[index] = analytic
                analytic_expectations[index] = _moll_analytic_polar_inverse(
                    pair, oracle_forward, analytic[0], analytic[1]
                )
                analytic_expectation_categories[index] = (
                    "moll-inverse-analytic-polar-anchor"
                )
                projected_x[index], projected_y[index] = analytic
            elif abs(float(latitude)) == 90.0:
                analytic = _world_exact_pole(
                    pair, oracle_forward, float(longitude), float(latitude)
                )
                if pair.family != "moll":
                    x0 = _fixed_parameter(pair.profile, "false_easting", 0.0)
                    analytic = (_move_toward(analytic[0], x0, 8), analytic[1])
                analytic_anchors[index] = analytic
                projected_x[index], projected_y[index] = analytic
    expected_x, expected_y = _oracle_transform(oracle_inverse, projected_x, projected_y)
    proj_inverse_outputs = {
        index: (float(expected_x[index]), float(expected_y[index]))
        for index in analytic_expectations
    }
    for index, (longitude, latitude) in analytic_expectations.items():
        expected_x[index] = longitude
        expected_y[index] = latitude
    corpus = Corpus()
    for seed_index, (x, y, expected_lon, expected_lat) in enumerate(
        zip(projected_x, projected_y, expected_x, expected_y, strict=True)
    ):
        expected_lat = _snap_oracle_boundary(expected_lat, latitude_bounds)
        if all(math.isfinite(value) for value in (x, y, expected_lon, expected_lat)):
            corpus.append(
                x,
                y,
                valid=True,
                status=0,
                category=(
                    "eck4-inverse-bounded-solver-convergence-transition"
                    if seed_index in eck4_convergence_seed_range
                    else analytic_expectation_categories[seed_index]
                    if seed_index in analytic_expectation_categories
                    else "independent-projected-input"
                ),
                expected=(expected_lon, expected_lat),
            )
            corpus_index = len(corpus.x) - 1
            if seed_index in analytic_anchors:
                original = _oracle_transform(
                    oracle_forward,
                    [float(seed_longitude[seed_index])],
                    [float(seed_latitude[seed_index])],
                )
                _record_oracle_anchor_violation(
                    corpus,
                    corpus_index,
                    (float(original[0][0]), float(original[1][0])),
                    analytic_anchors[seed_index],
                )
                if (
                    float(seed_longitude[seed_index]),
                    float(seed_latitude[seed_index]),
                ) == _laea_nonpolar_polar_oracle_margin_point(pair):
                    _record_oracle_anchor_violation(
                        corpus,
                        corpus_index,
                        (float(original[0][0]), float(original[1][0])),
                        analytic_anchors[seed_index],
                        minimum_difference=0.5 * ONE_MICROMETRE,
                        kind="proj-near-precision-budget",
                    )
            if seed_index in proj_inverse_outputs:
                proj_longitude, proj_latitude = proj_inverse_outputs[seed_index]
                geod = oracle_inverse.target_crs.get_geod()
                _, _, distance = geod.inv(
                    float(expected_lon),
                    float(expected_lat),
                    proj_longitude,
                    proj_latitude,
                )
                inverse_error = abs(float(distance))
                if inverse_error > ONE_MICROMETRE:
                    corpus.oracle_findings.append(
                        {
                            "kind": "proj-violates-analytic-inverse-anchor",
                            "row": corpus_index,
                            "category": analytic_expectation_categories[seed_index],
                            "proj_output": [proj_longitude, proj_latitude],
                            "analytic_output": [
                                float(expected_lon),
                                float(expected_lat),
                            ],
                            "difference_metres": inverse_error,
                        }
                    )

    if pair.family == "eck4":
        # Literal representative-5M failure from the deterministic benchmark
        # corpus. Keeping the projected coordinate avoids allowing a corpus
        # generator or oracle version change to hide the regression.
        fixture_x = 8_338_215.515088013
        fixture_y = -8_444_199.716647502
        fixture_lon, fixture_lat = _oracle_transform(
            oracle_inverse, [fixture_x], [fixture_y]
        )
        corpus.append(
            fixture_x,
            fixture_y,
            valid=True,
            status=0,
            category="eck4-inverse-large-batch-regression",
            expected=(float(fixture_lon[0]), float(fixture_lat[0])),
        )

    if pair.family in WORLD_FAMILIES:
        # The rectangle enclosing a curved world projection is insufficient
        # to qualify its inverse. Exercise the exact equatorial outline and
        # the immediately adjacent binary64 point on its outside.
        for side in (-1.0, 1.0):
            x, y, longitude = _world_equatorial_outline(
                pair,
                oracle_forward,
                side,
                declared_inverse_bounds[0]
                if declared_inverse_bounds is not None
                else None,
            )
            corpus.append(
                x,
                y,
                valid=True,
                status=0,
                category="inverse-outline-boundary",
                expected=(longitude, 0.0),
            )
            corpus.append(
                float(np.nextafter(x, math.copysign(math.inf, side))),
                y,
                valid=True,
                status=3,
                category="inverse-outline-adjacent-outside",
            )

        central = _world_central_meridian(pair)
        for latitude in (-90.0, 90.0):
            x, y = _world_exact_pole(pair, oracle_forward, central, latitude)
            corpus.append(
                x,
                float(np.nextafter(y, math.copysign(math.inf, latitude))),
                valid=True,
                status=3,
                category="inverse-pole-adjacent-outside",
            )

        if pair.family == "moll":
            # Exercise the CUDA cancellation-free inverse crossover on both
            # sides and the closest representable accepted polar northing.
            # These are intrinsic numerical boundaries, independent of the
            # registry's enclosing projected rectangle.
            crossover = 1.4105
            normalized_values = (
                float(np.nextafter(crossover, 0.0)),
                crossover,
                float(np.nextafter(crossover, math.inf)),
                float(np.nextafter(math.sqrt(2.0), 0.0)),
            )
            for sign in (-1.0, 1.0):
                for normalized_y in normalized_values:
                    x, y, longitude, latitude = _moll_inverse_anchor_from_normalized_y(
                        pair,
                        oracle_forward,
                        sign * normalized_y,
                        sign * 173.0,
                    )
                    radius, _ = _world_radius_and_authalic_ratio(pair, oracle_forward)
                    exact_pole_y = math.copysign(radius * math.sqrt(2.0), sign)
                    collapsed_to_pole = y == exact_pole_y and x != 0.0
                    corpus.append(
                        x,
                        y,
                        valid=True,
                        status=3 if collapsed_to_pole else 0,
                        category="moll-inverse-polar-crossover",
                        expected=(longitude, latitude)
                        if not collapsed_to_pole
                        else (math.nan, math.nan),
                    )

            # PROJ 9.5 cannot invert this finite interior point, and deriving
            # its expected longitude from the nominal forward input is wrong:
            # binary64 northing quantization changes the mathematical inverse.
            x, y = _moll_analytic_polar_forward(
                pair, oracle_forward, 173.0, 89.99999999987547
            )
            longitude, latitude = _moll_analytic_polar_inverse(
                pair, oracle_forward, x, y
            )
            corpus.append(
                x,
                y,
                valid=True,
                status=0,
                category="moll-inverse-polar-degree-cancellation",
                expected=(longitude, latitude),
            )

    projected = inverse_bounds(pair.profile)
    if projected is not None:
        hard = _base_domain_rows(*projected)
        candidates = [
            index for index, status in enumerate(hard.expected_status) if status == 0
        ]
        if candidates:
            out_x, out_y = _oracle_transform(
                oracle_inverse,
                [hard.x[index] for index in candidates],
                [hard.y[index] for index in candidates],
            )
            for index, longitude, latitude in zip(
                candidates, out_x, out_y, strict=True
            ):
                if (
                    math.isfinite(longitude)
                    and math.isfinite(latitude)
                    and _inside_any(longitude, longitude_intervals)
                    and _inside(latitude, latitude_bounds)
                ):
                    hard.expected_x[index] = float(longitude)
                    hard.expected_y[index] = float(latitude)
                else:
                    hard.expected_status[index] = 3
        for index in range(len(hard.x)):
            corpus.append(
                hard.x[index],
                hard.y[index],
                valid=hard.valid[index],
                status=hard.expected_status[index],
                category=f"inverse-{hard.category[index]}",
                expected=(hard.expected_x[index], hard.expected_y[index]),
            )
    else:
        for x, y, valid, status, category in (
            (math.nan, 0.0, True, 2, "inverse-nonfinite"),
            (0.0, math.inf, True, 2, "inverse-nonfinite"),
            (math.nan, math.inf, False, 1, "inverse-null-precedence"),
        ):
            corpus.append(x, y, valid=valid, status=status, category=category)
    _append_azimuthal_inverse_boundary_rows(
        corpus,
        pair,
        oracle_forward,
        oracle_inverse,
        declared_inverse_bounds,
    )
    _append_laea_inverse_outline_rows(corpus, pair)
    _apply_azimuthal_inverse_conditioning(corpus, pair)
    inverse_domain = (pair.profile.get("implementation_limits") or {}).get("inverse", {})
    minimum_discriminant = inverse_domain.get("unit_vector_discriminant_minimum")
    if minimum_discriminant is not None:
        if pair.family != "geos":
            raise QualificationError(
                f"{pair.profile_id}: inverse unit discriminant is only defined for geos"
            )
        threshold = float(minimum_discriminant)
        equatorial_radius = 6_378_137.0
        satellite_height = 35_785_831.0
        polar_radius = equatorial_radius * (1.0 - 1.0 / 298.257223563)
        centre_distance = satellite_height + equatorial_radius
        normalized_c = 1.0 - (equatorial_radius / centre_distance) ** 2
        ratio = equatorial_radius**2 / polar_radius**2
        sweep_x = pair.profile_id == "custom-geos-sweep-x"
        for index, expected_status in enumerate(corpus.expected_status):
            if expected_status != 0:
                continue
            x_angle = corpus.x[index] / satellite_height
            y_angle = corpus.y[index] / satellite_height
            sin_x, cos_x = math.sin(x_angle), math.cos(x_angle)
            sin_y, cos_y = math.sin(y_angle), math.cos(y_angle)
            vx = cos_y * cos_x
            vy = sin_x if sweep_x else cos_y * sin_x
            vz = cos_x * sin_y if sweep_x else sin_y
            ac = vx * vx + vy * vy + ratio * vz * vz
            discriminant = vx * vx - ac * normalized_c
            if discriminant < threshold:
                corpus.expected_status[index] = 3
                corpus.expected_x[index] = math.nan
                corpus.expected_y[index] = math.nan
                corpus.category[index] = "inverse-conditioning-rejection"
    return corpus
