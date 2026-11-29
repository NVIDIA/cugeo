# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact public Helmert and frame workloads shared by validation tools.

This module contains data, deterministic corpus construction, and error
metrics only. It imports pyproj lazily only for the independent ellipsoidal
geodesic metric, keeping command-line configuration usable on CPU-only hosts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable


SEED = 20_260_913
TOLERANCE_METRES = 1.0e-6
STANDARD_COUNTS = (0, 1, 32, 256, 4_096, 65_536, 1_000_000, 5_000_000)
STANDARD_CORPORA = ("representative", "adversarial")
FRAME_PIPELINE = (
    "+proj=pipeline "
    "+step +inv +proj=tmerc +lat_0=24.45 +lon_0=51.2166666666667 "
    "+k=0.99999 +x_0=200000 +y_0=300000 +ellps=intl "
    "+step +proj=cart +ellps=intl "
    "+step +proj=helmert +x=-119.4248 +y=-303.65872 +z=-11.00061 "
    "+rx=1.164298 +ry=0.174458 +rz=1.096259 +s=3.657065 "
    "+convention=position_vector "
    "+step +inv +proj=cart +ellps=WGS84 "
    "+step +proj=utm +zone=39 +ellps=WGS84"
)

# Correlated points on the independently evaluated forward image of the
# registered Qatar frame domain.  The inverse domain is a curved footprint;
# its component-wise envelope is not a Cartesian rectangle.  Each tuple names
# the envelope component it attains so exact/adjacent guards can be exercised
# without asking an invalid combination of otherwise valid extrema to pass.
FRAME_INVERSE_BOUNDARY_ANCHORS = {
    "x_min": (468521.62963301654, 2715232.97194598, -200029.18344010133),
    "x_max": (568795.3077858874, 2715364.919952748, 199970.7514923839),
    "y_min": (499840.1978094272, 2715194.691324701, 199971.7931160992),
    "y_max": (567858.8805805373, 2898092.8430499462, -200029.17524174694),
    "height_min": (568789.364248497, 2715368.100148818, -200030.71127295776),
    "height_max": (468950.4284547317, 2897947.732699503, 199973.794545956),
}


@dataclass(frozen=True)
class HelmertProfile:
    id: str
    source_epsg: int
    target_epsg: int
    operation: str
    method: int
    convention: str
    pipeline: str
    longitude: tuple[float, float]
    latitude: tuple[float, float]
    height: tuple[float, float] = (-200_000.0, 200_000.0)
    source_ellipsoid: tuple[float, float] = (6_378_137.0, 298.257_222_101)
    target_ellipsoid: tuple[float, float] = (6_378_137.0, 298.257_222_101)
    additional_longitude_intervals: tuple[tuple[float, float], ...] = ()
    inverse_longitude_intervals: tuple[tuple[float, float], ...] = ()
    inverse_latitude: tuple[float, float] | None = None
    inverse_height: tuple[float, float] | None = None
    dynamic: bool = False
    reference_epoch: float = 2010.0
    epoch: tuple[float, float] = (1900.0, 2200.0)

    def output_ellipsoid(self, direction: str) -> tuple[float, float]:
        return (
            self.target_ellipsoid if direction == "forward" else self.source_ellipsoid
        )

    def domain(
        self, direction: str
    ) -> tuple[
        tuple[tuple[float, float], ...], tuple[float, float], tuple[float, float]
    ]:
        if direction not in {"forward", "inverse"}:
            raise ValueError(f"unknown direction: {direction}")
        if direction == "forward":
            return (
                (self.longitude, *self.additional_longitude_intervals),
                self.latitude,
                self.height,
            )
        return (
            self.inverse_longitude_intervals or (self.longitude,),
            self.inverse_latitude or self.latitude,
            self.inverse_height or self.height,
        )


@dataclass(frozen=True)
class FailureCorpus:
    longitude: Any
    latitude: Any
    height: Any
    epoch: Any | None
    validity: Any
    expected_status: Any
    categories: tuple[str, ...]


PROFILES = {
    profile.id: profile
    for profile in (
        HelmertProfile(
            "epsg-1840-qnd95-to-wgs84",
            4614,
            4979,
            "DERIVED_FROM(EPSG):1840",
            9606,
            "position_vector",
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +z_in=m "
            "+xy_out=rad +z_out=m +step +proj=cart +ellps=intl "
            "+step +proj=helmert +x=-119.4248 +y=-303.65872 +z=-11.00061 "
            "+rx=1.164298 +ry=0.174458 +rz=1.096259 +s=3.657065 "
            "+convention=position_vector +step +inv +proj=cart +ellps=WGS84 "
            "+step +proj=unitconvert +xy_in=rad +z_in=m +xy_out=deg +z_out=m",
            (50.69, 51.68),
            (24.55, 26.2),
            inverse_longitude_intervals=((50.689, 51.68),),
            inverse_latitude=(24.5506, 26.2008),
            inverse_height=(-200_031.0, 199_974.0),
            source_ellipsoid=(6_378_388.0, 297.0),
            target_ellipsoid=(6_378_137.0, 298.257_223_563),
        ),
        HelmertProfile(
            "epsg-8048-gda94-to-gda2020",
            4283,
            7843,
            "EPSG:8048",
            9607,
            "coordinate_frame",
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +z_in=m "
            "+xy_out=rad +z_out=m +step +proj=cart +ellps=GRS80 "
            "+step +proj=helmert +x=0.06155 +y=-0.01087 +z=-0.04019 "
            "+rx=-0.0394924 +ry=-0.0327221 +rz=-0.0328979 +s=-0.009994 "
            "+convention=coordinate_frame +step +inv +proj=cart +ellps=GRS80 "
            "+step +proj=unitconvert +xy_in=rad +z_in=m +xy_out=deg +z_out=m",
            (93.41, 173.34),
            (-60.55, -8.47),
            inverse_longitude_intervals=((93.41, 173.341),),
            inverse_latitude=(-60.55, -8.4699),
            inverse_height=(-200_001.0, 200_001.0),
        ),
        HelmertProfile(
            "epsg-7790-itrf2008-to-itrf2014",
            7911,
            7912,
            "EPSG:7790",
            1054,
            "position_vector",
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +z_in=m "
            "+xy_out=rad +z_out=m +step +proj=cart +ellps=GRS80 "
            "+step +proj=helmert +x=-0.0016 +y=-0.0019 +z=-0.0024 "
            "+rx=0 +ry=0 +rz=0 +s=0.00002 +dx=0 +dy=0 +dz=0.0001 "
            "+drx=0 +dry=0 +drz=0 +ds=-0.00003 +t_epoch=2010 "
            "+convention=position_vector +step +inv +proj=cart +ellps=GRS80 "
            "+step +proj=unitconvert +xy_in=rad +z_in=m +xy_out=deg +z_out=m",
            (-180.0, 180.0),
            (-90.0, 90.0),
            inverse_height=(-200_001.0, 200_001.0),
            dynamic=True,
        ),
        HelmertProfile(
            "epsg-8970-itrf2014-to-nad83-2011",
            7912,
            6319,
            "EPSG:8970",
            1057,
            "coordinate_frame",
            "+proj=pipeline +step +proj=unitconvert +xy_in=deg +z_in=m "
            "+xy_out=rad +z_out=m +step +proj=cart +ellps=GRS80 "
            "+step +proj=helmert +x=1.0053 +y=-1.90921 +z=-0.54157 "
            "+rx=0.02678138 +ry=-0.00042027 +rz=0.01093206 +s=0.00036891 "
            "+dx=0.00079 +dy=-0.0006 +dz=-0.00144 +drx=0.00006667 "
            "+dry=-0.00075744 +drz=-0.00005133 +ds=-0.00007201 "
            "+t_epoch=2010 +convention=coordinate_frame "
            "+step +inv +proj=cart +ellps=GRS80 +step +proj=unitconvert "
            "+xy_in=rad +z_in=m +xy_out=deg +z_out=m",
            (-192.35, -63.88),
            (14.92, 74.71),
            additional_longitude_intervals=((167.65, 180.0),),
            inverse_longitude_intervals=((-180.0, -63.879), (167.649, 180.0)),
            inverse_latitude=(14.9199, 74.7101),
            inverse_height=(-200_003.0, 200_003.0),
            dynamic=True,
        ),
    )
}


def direct_variants(
    profiles: Iterable[str] | None = None,
) -> tuple[tuple[str, str], ...]:
    selected = PROFILES if profiles is None else tuple(profiles)
    result: list[tuple[str, str]] = []
    for profile_id in selected:
        profile = PROFILES[profile_id]
        result.extend(
            (profile_id, mode)
            for mode in (("fixed", "per-row") if profile.dynamic else ("static",))
        )
    return tuple(result)


def _tile(np: Any, values: Any, count: int) -> Any:
    if count == 0:
        return np.empty(0, dtype=np.float64)
    return np.resize(np.asarray(values, dtype=np.float64), count)


def geographic_corpus(
    np: Any,
    profile: HelmertProfile,
    corpus: str,
    count: int,
    *,
    direction: str = "forward",
    seed: int = SEED,
) -> tuple[Any, Any, Any, Any | None]:
    """Build valid deterministic rows, including exact and adjacent boundaries."""
    if count < 0:
        raise ValueError("count must be non-negative")
    if corpus not in STANDARD_CORPORA:
        raise ValueError(f"unknown corpus: {corpus}")
    if count == 0:
        empty = np.empty(0, dtype=np.float64)
        return (
            empty,
            empty.copy(),
            empty.copy(),
            empty.copy() if profile.dynamic else None,
        )
    longitude_intervals, (lo_lat, hi_lat), (lo_h, hi_h) = profile.domain(direction)
    if corpus == "representative":
        # Seed each profile independently so selecting a subset does not alter it.
        offset = int(hashlib.sha256(profile.id.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed + offset)
        widths = np.asarray([upper - lower for lower, upper in longitude_intervals])
        selected = rng.choice(len(longitude_intervals), count, p=widths / widths.sum())
        fraction = rng.random(count)
        lon = np.asarray(
            [
                longitude_intervals[index][0] + widths[index] * fraction[row]
                for row, index in enumerate(selected)
            ],
            dtype=np.float64,
        )
        lat = rng.uniform(lo_lat, hi_lat, count)
        height = rng.uniform(max(lo_h, -10_000.0), min(hi_h, 20_000.0), count)
        epoch = (
            rng.uniform(profile.epoch[0], profile.epoch[1], count)
            if profile.dynamic
            else None
        )
        return lon, lat, height, epoch
    longitude_values: list[float] = []
    for lo_lon, hi_lon in longitude_intervals:
        longitude_values.extend(
            [
                lo_lon,
                np.nextafter(lo_lon, hi_lon),
                (lo_lon + hi_lon) * 0.5,
                np.nextafter(hi_lon, lo_lon),
                hi_lon,
            ]
        )
    if any(lower <= 0.0 <= upper for lower, upper in longitude_intervals):
        longitude_values.extend([-0.0, 0.0])
    mid_lat = (lo_lat + hi_lat) * 0.5
    longitude = _tile(np, longitude_values, count)
    latitude = _tile(
        np,
        [
            lo_lat,
            np.nextafter(lo_lat, hi_lat),
            mid_lat,
            0.0,
            np.nextafter(hi_lat, lo_lat),
            hi_lat,
        ],
        count,
    )
    if not (lo_lat <= 0.0 <= hi_lat):
        latitude[3::6] = mid_lat
    height = _tile(
        np,
        [lo_h, np.nextafter(lo_h, hi_h), -0.0, 0.0, np.nextafter(hi_h, lo_h), hi_h],
        count,
    )
    epoch = None
    if profile.dynamic:
        lo_epoch, hi_epoch = profile.epoch
        epoch = _tile(
            np,
            [
                lo_epoch,
                np.nextafter(lo_epoch, hi_epoch),
                profile.reference_epoch,
                2025.0,
                np.nextafter(hi_epoch, lo_epoch),
                hi_epoch,
            ],
            count,
        )
    return longitude, latitude, height, epoch


def geographic_failure_corpus(
    np: Any, profile: HelmertProfile, direction: str, mode: str
) -> FailureCorpus:
    """Return deterministic status-precedence, domain, and subnormal rows."""
    longitude_intervals, latitude_bounds, height_bounds = profile.domain(direction)
    mid_lon = sum(longitude_intervals[0]) * 0.5
    mid_lat = sum(latitude_bounds) * 0.5
    rows: list[tuple[float, float, float, float, bool, int, str]] = []

    def add(
        lon: float,
        lat: float,
        height: float,
        epoch: float,
        valid: bool,
        status: int,
        category: str,
    ) -> None:
        rows.append((lon, lat, height, epoch, valid, status, category))

    add(
        np.nan,
        np.inf,
        np.finfo(np.float64).max,
        np.nan,
        False,
        1,
        "null-precedence-over-invalid",
    )
    for name, lon, lat, height in (
        ("longitude-nan", np.nan, mid_lat, 0.0),
        ("longitude-positive-infinity", np.inf, mid_lat, 0.0),
        ("longitude-negative-infinity", -np.inf, mid_lat, 0.0),
        ("latitude-nan", mid_lon, np.nan, 0.0),
        ("latitude-infinity", mid_lon, np.inf, 0.0),
        ("height-nan", mid_lon, mid_lat, np.nan),
        ("height-infinity", mid_lon, mid_lat, np.inf),
    ):
        add(lon, lat, height, profile.reference_epoch, True, 2, name)
    for lower, upper in longitude_intervals:
        add(
            np.nextafter(lower, -np.inf),
            mid_lat,
            0.0,
            profile.reference_epoch,
            True,
            3,
            "longitude-below-interval",
        )
        add(
            np.nextafter(upper, np.inf),
            mid_lat,
            0.0,
            profile.reference_epoch,
            True,
            3,
            "longitude-above-interval",
        )
    add(
        mid_lon,
        np.nextafter(latitude_bounds[0], -np.inf),
        0.0,
        profile.reference_epoch,
        True,
        3,
        "latitude-below-domain",
    )
    add(
        mid_lon,
        np.nextafter(latitude_bounds[1], np.inf),
        0.0,
        profile.reference_epoch,
        True,
        3,
        "latitude-above-domain",
    )
    add(
        mid_lon,
        mid_lat,
        np.nextafter(height_bounds[0], -np.inf),
        profile.reference_epoch,
        True,
        3,
        "height-below-domain",
    )
    add(
        mid_lon,
        mid_lat,
        np.nextafter(height_bounds[1], np.inf),
        profile.reference_epoch,
        True,
        3,
        "height-above-domain",
    )
    add(
        np.finfo(np.float64).max,
        mid_lat,
        0.0,
        profile.reference_epoch,
        True,
        3,
        "huge-positive-longitude",
    )
    add(
        -np.finfo(np.float64).max,
        mid_lat,
        0.0,
        profile.reference_epoch,
        True,
        3,
        "huge-negative-longitude",
    )
    add(
        mid_lon,
        np.finfo(np.float64).max,
        0.0,
        profile.reference_epoch,
        True,
        3,
        "huge-positive-latitude",
    )
    add(
        mid_lon,
        -np.finfo(np.float64).max,
        0.0,
        profile.reference_epoch,
        True,
        3,
        "huge-negative-latitude",
    )
    add(
        mid_lon,
        mid_lat,
        np.finfo(np.float64).max,
        profile.reference_epoch,
        True,
        3,
        "huge-positive-height",
    )
    add(
        mid_lon,
        mid_lat,
        -np.finfo(np.float64).max,
        profile.reference_epoch,
        True,
        3,
        "huge-negative-height",
    )
    positive_subnormal = np.nextafter(0.0, 1.0)
    negative_subnormal = np.nextafter(0.0, -1.0)
    for value, sign in (
        (positive_subnormal, "positive"),
        (negative_subnormal, "negative"),
    ):
        longitude_status = (
            0
            if any(lower <= value <= upper for lower, upper in longitude_intervals)
            else 3
        )
        latitude_status = 0 if latitude_bounds[0] <= value <= latitude_bounds[1] else 3
        height_status = 0 if height_bounds[0] <= value <= height_bounds[1] else 3
        add(
            value,
            mid_lat,
            0.0,
            profile.reference_epoch,
            True,
            longitude_status,
            f"longitude-{sign}-subnormal",
        )
        add(
            mid_lon,
            value,
            0.0,
            profile.reference_epoch,
            True,
            latitude_status,
            f"latitude-{sign}-subnormal",
        )
        add(
            mid_lon,
            mid_lat,
            value,
            profile.reference_epoch,
            True,
            height_status,
            f"height-{sign}-subnormal",
        )
    if mode == "per-row":
        add(mid_lon, mid_lat, 0.0, np.nan, True, 2, "epoch-nan")
        add(
            mid_lon,
            mid_lat,
            0.0,
            np.nextafter(profile.epoch[0], -np.inf),
            True,
            3,
            "epoch-below-domain",
        )
        add(
            mid_lon,
            mid_lat,
            0.0,
            np.nextafter(profile.epoch[1], np.inf),
            True,
            3,
            "epoch-above-domain",
        )
        add(
            mid_lon,
            mid_lat,
            0.0,
            np.finfo(np.float64).max,
            True,
            3,
            "huge-positive-epoch",
        )
        add(
            mid_lon,
            mid_lat,
            0.0,
            -np.finfo(np.float64).max,
            True,
            3,
            "huge-negative-epoch",
        )
        add(
            mid_lon,
            mid_lat,
            0.0,
            positive_subnormal,
            True,
            3,
            "epoch-positive-subnormal",
        )
        add(
            mid_lon,
            mid_lat,
            0.0,
            negative_subnormal,
            True,
            3,
            "epoch-negative-subnormal",
        )

    columns = tuple(zip(*rows, strict=True))
    return FailureCorpus(
        *(np.asarray(columns[index], dtype=np.float64) for index in range(4)),
        np.asarray(columns[4], dtype=np.bool_),
        np.asarray(columns[5], dtype=np.uint8),
        tuple(columns[6]),
    )


def frame_geographic_seeds(np: Any, corpus: str, count: int) -> tuple[Any, Any, Any]:
    """Geographic rows safely inside the exact Qatar frame operation domain."""
    qatar = PROFILES["epsg-1840-qnd95-to-wgs84"]
    lon, lat, height, _ = geographic_corpus(np, qatar, corpus, count)
    return lon, lat, height


def maximum_geographic_errors(
    np: Any,
    actual: tuple[Any, Any, Any],
    expected: tuple[Any, Any, Any],
    *,
    semi_major_metres: float = 6_378_137.0,
    inverse_flattening: float = 298.257_223_563,
) -> tuple[float, float]:
    if not len(actual[0]):
        return 0.0, 0.0
    from pyproj import Geod

    geodesic = Geod(a=semi_major_metres, rf=inverse_flattening)
    _, _, horizontal = geodesic.inv(
        np.asarray(expected[0], dtype=np.float64),
        np.asarray(expected[1], dtype=np.float64),
        np.asarray(actual[0], dtype=np.float64),
        np.asarray(actual[1], dtype=np.float64),
    )
    horizontal = np.abs(horizontal)
    vertical = np.abs(np.asarray(actual[2]) - np.asarray(expected[2]))
    return float(np.max(horizontal)), float(np.max(vertical))


def maximum_cartesian_errors(
    np: Any, actual: tuple[Any, Any, Any], expected: tuple[Any, Any, Any]
) -> tuple[float, float]:
    if not len(actual[0]):
        return 0.0, 0.0
    horizontal = np.hypot(
        np.asarray(actual[0]) - np.asarray(expected[0]),
        np.asarray(actual[1]) - np.asarray(expected[1]),
    )
    vertical = np.abs(np.asarray(actual[2]) - np.asarray(expected[2]))
    return float(np.max(horizontal)), float(np.max(vertical))
