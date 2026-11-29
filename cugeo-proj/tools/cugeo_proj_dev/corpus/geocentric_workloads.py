# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic WGS 84 corpora and host arithmetic diagnostics.

The forward model can be compared with independent PROJ forward results. The
refined inverse model measures input reconstruction only; it does not model the
CUDA inverse or establish agreement with the selected PROJ inverse. These host
diagnostics cannot qualify compiled GPU artifacts or their row semantics.
"""

from __future__ import annotations

import math
from typing import Any


SEED = 0x49794978
TOLERANCE_METRES = 1.0e-6
SEMI_MAJOR_METRES = 6_378_137.0
ECCENTRICITY_SQUARED = 0.0066943799901413165
SEMI_MINOR_METRES = SEMI_MAJOR_METRES * math.sqrt(1.0 - ECCENTRICITY_SQUARED)


def geographic_corpus(np: Any, random_rows: int = 100_000) -> tuple[Any, Any, Any]:
    """Return deterministic success rows spanning the registered domain."""
    if random_rows < 1:
        raise ValueError("random_rows must be positive")
    boundary = np.asarray(
        [
            (-180.0, -90.0, -200_000.0),
            (-180.0, 0.0, 0.0),
            (-180.0, 90.0, 200_000.0),
            (180.0, -90.0, 200_000.0),
            (180.0, 0.0, -200_000.0),
            (180.0, 90.0, 0.0),
            (0.0, 0.0, 0.0),
            (90.0, 0.0, 0.0),
            (-90.0, 0.0, 0.0),
            (2.2945, 48.8584, 33.0),
            (-179.05402375716628, 51.23916842037738, -199_993.41270646226),
            (
                np.nextafter(-180.0, math.inf),
                np.nextafter(-90.0, math.inf),
                np.nextafter(-200_000.0, math.inf),
            ),
            (
                np.nextafter(180.0, -math.inf),
                np.nextafter(90.0, -math.inf),
                np.nextafter(200_000.0, -math.inf),
            ),
            (-0.0, 0.0, -0.0),
            (0.0, -0.0, 0.0),
        ],
        dtype=np.float64,
    )
    generator = np.random.default_rng(SEED)
    random = np.column_stack(
        (
            generator.uniform(-180.0, 180.0, random_rows),
            generator.uniform(-90.0, 90.0, random_rows),
            generator.uniform(-200_000.0, 200_000.0, random_rows),
        )
    ).astype(np.float64, copy=False)
    rows = np.concatenate((boundary, random), axis=0)
    return rows[:, 0], rows[:, 1], rows[:, 2]


def model_forward(np: Any, longitude: Any, latitude: Any, height: Any) -> tuple[Any, Any, Any]:
    """Vectorized model of the CUDA forward EPSG:9602 arithmetic."""
    longitude_radians = np.radians(np.asarray(longitude, dtype=np.float64))
    latitude_radians = np.radians(np.asarray(latitude, dtype=np.float64))
    height = np.asarray(height, dtype=np.float64)
    sin_latitude = np.sin(latitude_radians)
    cos_latitude = np.cos(latitude_radians)
    prime_vertical_radius = SEMI_MAJOR_METRES / np.sqrt(
        1.0 - ECCENTRICITY_SQUARED * sin_latitude * sin_latitude
    )
    radial = (prime_vertical_radius + height) * cos_latitude
    x = radial * np.cos(longitude_radians)
    y = radial * np.sin(longitude_radians)
    z = (
        prime_vertical_radius * (1.0 - ECCENTRICITY_SQUARED) + height
    ) * sin_latitude
    return x, y, z


def model_inverse(np: Any, x: Any, y: Any, z: Any) -> tuple[Any, Any, Any]:
    """Return a refined inverse for input-reconstruction diagnostics only."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    x_div_a = x / SEMI_MAJOR_METRES
    y_div_a = y / SEMI_MAJOR_METRES
    z_div_a = z / SEMI_MAJOR_METRES
    p_metres = np.hypot(x, y)
    p_div_a = p_metres / SEMI_MAJOR_METRES
    b_div_a = math.sqrt(1.0 - ECCENTRICITY_SQUARED)
    norm = np.hypot(z_div_a, p_div_a * b_div_a)
    cosine_beta = np.divide(
        p_div_a * b_div_a,
        norm,
        out=np.ones_like(norm),
        where=norm != 0.0,
    )
    sine_beta = np.divide(
        z_div_a,
        norm,
        out=np.zeros_like(norm),
        where=norm != 0.0,
    )
    second_eccentricity_squared = ECCENTRICITY_SQUARED / (
        1.0 - ECCENTRICITY_SQUARED
    )
    numerator = (
        z_div_a
        + second_eccentricity_squared
        * b_div_a
        * sine_beta
        * sine_beta
        * sine_beta
    )
    denominator = p_div_a - ECCENTRICITY_SQUARED * cosine_beta**3
    latitude = np.arctan2(numerator, denominator)

    for _ in range(3):
        sin_latitude = np.sin(latitude)
        cos_latitude = np.cos(latitude)
        polar = np.abs(cos_latitude) < 1.0e-8
        prime_vertical_radius = SEMI_MAJOR_METRES / np.sqrt(
            1.0 - ECCENTRICITY_SQUARED * sin_latitude * sin_latitude
        )
        current_height = np.divide(
            p_metres,
            cos_latitude,
            out=np.zeros_like(p_metres),
            where=~polar,
        ) - prime_vertical_radius
        radius_plus_height = np.where(
            polar, prime_vertical_radius, prime_vertical_radius + current_height
        )
        latitude_scale = (
            1.0
            - ECCENTRICITY_SQUARED * prime_vertical_radius / radius_plus_height
        )
        refined = np.arctan2(z_div_a, p_div_a * latitude_scale)
        latitude = np.where(polar, latitude, refined)

    sin_latitude = np.sin(latitude)
    cos_latitude = np.cos(latitude)
    polar = np.abs(cos_latitude) < 1.0e-8
    prime_vertical_radius = SEMI_MAJOR_METRES / np.sqrt(
        1.0 - ECCENTRICITY_SQUARED * sin_latitude * sin_latitude
    )
    nonpolar_height = np.divide(
        p_metres,
        cos_latitude,
        out=np.zeros_like(p_metres),
        where=~polar,
    ) - prime_vertical_radius
    height = np.where(polar, np.abs(z) - SEMI_MINOR_METRES, nonpolar_height)
    return np.degrees(np.arctan2(y_div_a, x_div_a)), np.degrees(latitude), height


def maximum_ecef_error(np: Any, actual: tuple[Any, Any, Any], expected: tuple[Any, Any, Any]) -> float:
    """Maximum three-dimensional Euclidean ECEF discrepancy in metres."""
    residual = np.sqrt(
        sum(
            (
                np.asarray(actual[index], dtype=np.float64)
                - np.asarray(expected[index], dtype=np.float64)
            )
            ** 2
            for index in range(3)
        )
    )
    return float(np.max(residual, initial=0.0))
