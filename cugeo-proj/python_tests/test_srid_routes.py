# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parity of 2D datum and projection pairs with PROJ, on the host and on CUDA.

The oracle is ``pyproj.Transformer.from_crs`` linked to the same PROJ release
as the library, with the network off and a data directory that holds only
``proj.db``, so neither side can read a grid. A case with an area of interest
passes the same area to PyPROJ; a case pinned to an operation compares with
that operation in PyPROJ's ``TransformerGroup``. Without PyPROJ, or with one
that links another PROJ release, the tests report UNTESTED, and fail when
``CUGEO_PROJ_REQUIRE_PROJ_ORACLE=1`` or ``CUGEO_PROJ_REQUIRE_CUDA_TESTS=1``.
"""

import dataclasses
import math
import os
import pathlib
import tempfile
import unittest

import numpy as np

import cugeo.proj
from cugeo.proj import Resolution, RowFailure, RowStatus, Transformer

MAXIMUM_ERROR_METRES = 1e-6
METRES_PER_DEGREE = 6_378_137.0 * math.pi / 180.0
OK = RowStatus.OK
OUT = RowStatus.OUT_OF_DOMAIN

# Longitude/latitude points inside the area of each pair's selected operation
# and the registered domain of its projection steps.
PAIRS = {
    ("EPSG:4326", "EPSG:4269"): [(-100.0, 40.0), (-74.0, 40.7), (-120.5, 47.2)],
    ("EPSG:26918", "EPSG:4326"): [(-74.0, 40.7), (-76.5, 39.3), (-73.5, 44.0)],
    ("EPSG:4326", "EPSG:2263"): [(-73.9, 40.7), (-72.5, 40.9), (-74.1, 40.6)],
    ("EPSG:28992", "EPSG:4326"): [(4.9, 52.37), (5.12, 52.09), (6.57, 53.22)],
    ("EPSG:28992", "EPSG:3857"): [(4.9, 52.37), (5.12, 52.09), (6.57, 53.22)],
    ("EPSG:28355", "EPSG:7855"): [(145.0, -37.8), (147.3, -42.9), (149.0, -35.3)],
}

# The area of interest a pair needs because, without one, PROJ picks NAD83 to
# WGS 84 (3) near Hawaii, where its area is smaller than that of NAD83 to
# WGS 84 (1) and both are accurate to 4 m.
CONTERMINOUS_STATES = (-125.0, 24.0, -66.0, 50.0)
PAIR_AREA = {("EPSG:4326", "EPSG:4269"): CONTERMINOUS_STATES}

# Inside both NAD83 to WGS 84 (1) and (3), where PROJ picks (3).
HAWAII_STRIP = (-160.0, 24.0, -155.0, 25.5)

# Areas of interest that each lie inside one 1 m S-JTSK to WGS 84 candidate:
# Prague in Czechia and Bratislava to Nitra in Slovakia.
CZECHIA = (14.0, 49.5, 14.8, 50.3)
SLOVAKIA = (17.0, 48.2, 18.0, 48.9)

# Rows outside the region where creation proved PROJ's choice is the selected
# operation fail with OUT_OF_DOMAIN; rows inside it match PROJ. Each entry is
# the source, the target, the area of interest, and (longitude, latitude,
# status) rows in the geographic CRS of the projected side, if any.
REGION_CASES = [
    # PROJ normalizes -517 to -157, inside the strip, but -877 to -517: below
    # -540 its truncated remainder keeps the sign and stays below -180.
    (
        "EPSG:4326",
        "EPSG:4269",
        HAWAII_STRIP,
        [
            (-159.0, 24.5, OK),
            (-157.0, 25.0, OK),
            (-155.5, 25.4, OK),
            (203.0, 25.0, OK),
            (-517.0, 25.0, OK),
            (-877.0, 25.0, OUT),
            (-100.0, 40.0, OUT),
            (-74.0, 40.7, OUT),
            (-73.0, 40.0, OUT),
        ],
    ),
    (
        "EPSG:4326",
        "EPSG:5514",
        CZECHIA,
        [
            (14.42, 50.08, OK),
            (14.2, 49.8, OK),
            (14.7, 50.2, OK),
            (19.5, 48.7, OUT),
            (21.0, 48.7, OUT),
        ],
    ),
    (
        "EPSG:4326",
        "EPSG:5513",
        SLOVAKIA,
        [(17.1, 48.3, OK), (17.6, 48.6, OK), (17.9, 48.8, OK), (14.42, 50.08, OUT)],
    ),
    # No area of interest: PROJ picks Nakhl-e Ghanem to WGS 84 (6) only in
    # its 17 km box. 412.15 is tested at its normalized longitude, 52.15.
    (
        "EPSG:4326",
        "EPSG:4693",
        None,
        [
            (52.15, 27.7, OK),
            (52.1, 27.65, OK),
            (52.25, 27.8, OK),
            (412.15, 27.7, OK),
            (52.0, 27.5, OUT),
            (51.5, 35.7, OUT),
            (-74.0, 40.7, OUT),
            (180.0, 27.7, OUT),
            (-180.0, 27.7, OUT),
        ],
    ),
    # Areas of interest that reach beyond the area of the selected operation.
    (
        "EPSG:4211",
        "EPSG:4326",
        (115.172, -0.786, 116.172, -0.736),
        [
            (115.2, -0.76, OK),
            (115.5, -0.75, OK),
            (115.7, -0.78, OK),
            (115.9, -0.76, OUT),
            (116.1, -0.75, OUT),
        ],
    ),
    (
        "EPSG:4211",
        "EPSG:4326",
        (97.948, 5.814, 98.148, 6.014),
        [
            (97.96, 5.82, OK),
            (98.0, 5.9, OK),
            (98.1, 5.95, OK),
            (98.0, 6.0, OUT),
            (98.1, 6.01, OUT),
        ],
    ),
    (
        "EPSG:4269",
        "EPSG:4326",
        (-175.737, 53.838, -173.737, 54.838),
        [(-175.5, 53.9, OK), (-174.5, 54.0, OK), (-173.8, 54.3, OK), (-174.0, 54.5, OUT)],
    ),
    # PROJ takes Batavia to WGS 84 (3), whose area is offshore, as the first
    # operation that holds the point; offshore only stops an operation from
    # replacing an earlier pick.
    (
        "EPSG:4211",
        "EPSG:4326",
        (113.0, -8.4, 115.0, -6.9),
        [(114.0, -7.5, OK), (113.2, -8.3, OK), (114.9, -7.0, OK), (112.5, -7.5, OUT)],
    ),
    (
        "EPSG:4211",
        "EPSG:4326",
        (114.0, -8.0, 115.0, -7.0),
        [(114.5, -7.5, OK), (114.1, -7.9, OK), (114.9, -7.1, OK)],
    ),
]

# Without an area of interest PROJ picks among several candidates for these
# pairs, and each row runs PROJ's pick. S-JTSK rows are the centres of a 40 by
# 40 grid of cells over the area of use of EPSG:5514. S-JTSK points on the
# north and east edges of that area lie outside the registered domain of the
# Krovak step after the datum shift, and fail with OUT_OF_DOMAIN with any
# candidate. From EPSG:4156, (0, 0) and (10, 50) lie in no candidate's area,
# and PROJ runs its first candidate that uses no grid.
S_JTSK_AREA = (12.09, 47.73, 22.56, 51.06)
S_JTSK_EDGE = [(14.5, 51.06), (22.56, 49.0)]
PER_ROW = {
    ("EPSG:4326", "EPSG:4269"): [
        (-100.0, 40.0, OK),
        (-157.0, 25.0, OK),
        (-159.0, 24.5, OK),
        (203.0, 25.0, OK),
        (-517.0, 25.0, OK),
        (-877.0, 25.0, OK),
        (0.0, 0.0, OK),
        (179.9, 52.0, OK),
    ],
    ("EPSG:4156", "EPSG:4326"): [
        (14.5, 50.0, OK),
        (19.5, 48.7, OK),
        (17.5, 49.0, OK),
        (21.0, 51.0, OK),
        (374.5, 50.0, OK),
        (0.0, 0.0, OK),
        (10.0, 50.0, OK),
    ],
}

# Rows where PROJ's pick fails only PROJ's own check that the input longitude
# lies within 10 radians, which cugeo-proj mirrors. PROJ then retries with
# its next pick and returns that operation's result; cugeo-proj does not retry
# and fails the row with OUT_OF_DOMAIN and cause OUTSIDE_IMPLEMENTATION_LIMITS.
# At 894.8417 degrees PROJ picks NAD83 to
# WGS 84 (2), or its inverse, through the normalized longitude 174.84, and
# returns the result of its ballpark operation. Each entry is a pair and
# longitude/latitude rows that are gap rows in both directions.
RETRY_GAP = {
    ("EPSG:4326", "EPSG:4269"): [(894.8417, 54.293)],
}

# Rows of one pair that PROJ rejects beside rows that cugeo-proj's narrower
# bounds refuse, each pair with its rows and their causes. Web Mercator checks
# PROJ's input preparation, a latitude beyond a pole or a longitude beyond 10
# radians, and its own latitude bound of 85.0511 degrees. A GRS 1980 UTM zone 22
# or 21 source bounds its eastings, and a WGS 84 UTM target rejects points far
# from its central meridian, as PROJ does.
CAUSE_CASES = [
    (
        "EPSG:4326",
        "EPSG:3857",
        [(3.0, 50.0), (1.0, 89.5), (1.0, 90.1), (4.0, 90.1), (1000.0, 1000.0)],
        [None, "limits", "domain", "domain", "domain"],
    ),
    (
        "EPSG:2972",
        "EPSG:32636",
        [(float.fromhex("0x1.99dbf54e8dc1bp+18"), float.fromhex("0x1.2a374cadf643fp+19"))],
        ["domain"],
    ),
    (
        "EPSG:3313",
        "EPSG:32737",
        [(float.fromhex("0x1.864949dbf16b5p+19"), float.fromhex("0x1.a570398a30113p+18"))],
        ["domain"],
    ),
    (
        "EPSG:2972",
        "EPSG:4326",
        [(419695.8329195396, 610746.3962355925), (50000.0, 610746.3962355925)],
        [None, None],
    ),
]

# A GRS 1980 UTM target rejects a point only past its exact Transverse
# Mercator's normalized easting limit. From an Equal Earth source, through the
# same route: a point inside the zone, one 10 degrees beyond it, which PROJ
# answers, and one 87 (zone 16) or 99 (zone 14) degrees from the central
# meridian, which PROJ rejects.
CAUSE_CASES += [
    (
        "ESRI:54036",
        target,
        [
            (float.fromhex(x), float.fromhex(y))
            for x, y in (
                inside,
                beyond,
                ("0x1.071f370fed732p+23", "0x0p+0"),
            )
        ],
        [None, None, "domain"],
    )
    for target, inside, beyond in (
        (
            "EPSG:4489",
            ("0x1.e4628016d30ap+17", "0x1.5197be610fe74p+21"),
            ("0x1.2274cb414a2fcp+20", "0x1.81c8af8432e02p+21"),
        ),
        (
            "EPSG:6369",
            ("-0x1.979c7c87652f9p+19", "0x1.4679e55fa0407p+21"),
            ("0x1.657c0dda33eccp+16", "0x1.81c8af8432e02p+21"),
        ),
    )
]

# The qualified bands of the authalic-sphere azimuthal profiles hold PROJ's own
# horizon, antipode and radius tests: rows inside a band that PROJ answers,
# beside rows that PROJ rejects. Also Robinson beyond its outline within
# PROJ's tolerance, the geostationary ray that misses the ellipsoid, and the
# antipode of an equatorial Lambert azimuthal equal-area centre.
SPHERE = "+proj=longlat +R=6371007.180918474 +type=crs"
SPHERE_RADIUS = 6371007.180918474


def _sphere_projection(name):
    return (
        f"+proj={name} +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 "
        "+units=m +type=crs"
    )


CAUSE_CASES += [
    (SPHERE, _sphere_projection("ortho"), [(0.0, 0.0), (95.0, 0.0)], [None, "domain"]),
    (
        _sphere_projection("ortho"),
        SPHERE,
        [
            (0.5 * SPHERE_RADIUS, 0.0),
            (0.9999999 * SPHERE_RADIUS, 0.0),
            (1.1 * SPHERE_RADIUS, 0.0),
            (0.0, 0.99999962 * SPHERE_RADIUS),
        ],
        [None, "limits", "domain", "limits"],
    ),
    (
        SPHERE,
        _sphere_projection("gnom"),
        [(0.0, 0.0), (86.0, 0.0), (90.0, 0.0), (95.0, 0.0)],
        [None, "limits", "domain", "domain"],
    ),
    (
        _sphere_projection("gnom"),
        SPHERE,
        [(0.0, 0.0), (20.0 * SPHERE_RADIUS, 0.0)],
        [None, "limits"],
    ),
    (
        SPHERE,
        _sphere_projection("aeqd"),
        [(0.0, 0.0), (178.0, 0.0), (180.0, 0.0)],
        [None, "limits", "domain"],
    ),
    (
        _sphere_projection("aeqd"),
        SPHERE,
        [(0.0, 0.0), (3.1 * SPHERE_RADIUS, 0.0), (3.2 * SPHERE_RADIUS, 0.0)],
        [None, "limits", "domain"],
    ),
    (
        "+proj=robin +lon_0=0 +x_0=0 +y_0=0 +R=6371007.180918474 +units=m +type=crs",
        SPHERE,
        [(0.0, 0.0), (0.0, 1.3523 * SPHERE_RADIUS * 1.0000005)],
        [None, "limits"],
    ),
    (
        "+proj=geos +lon_0=0 +h=35785831 +sweep=x +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
        "EPSG:4326",
        [(0.0, 0.0), (5.4e6, 0.0), (5.5e6, 0.0)],
        [None, None, "domain"],
    ),
    (
        "EPSG:4326",
        "+proj=laea +lat_0=0 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m +type=crs",
        [(0.0, 0.0), (180.0, 0.0)],
        [None, "domain"],
    ),
]

# Each pin, the PROJ operation it names, and a point where PROJ's choice for
# the point is another operation.
PINNED = [
    ("EPSG:4326", "EPSG:4269", "INVERSE(EPSG):1188", "Inverse of NAD83 to WGS 84 (1)"),
    ("EPSG:4269", "EPSG:4326", "EPSG:1188", "NAD83 to WGS 84 (1)"),
]
PER_POINT_ELSEWHERE = (-157.0, 25.0)

# Pairs whose native axis order differs from longitude/easting first on at
# least one side, with their area of interest and longitude/latitude points.
NATIVE_AXIS_CASES = [
    ("EPSG:4326", "EPSG:4269", CONTERMINOUS_STATES, [(-100.0, 40.0), (-74.0, 40.7), (-120.5, 47.2)]),
    ("EPSG:4326", "EPSG:5513", SLOVAKIA, [(17.1, 48.3), (17.6, 48.6), (17.9, 48.8)]),
    ("EPSG:5513", "EPSG:4326", SLOVAKIA, [(17.1, 48.3), (17.6, 48.6), (17.9, 48.8)]),
    ("EPSG:4211", "EPSG:4326", (113.0, -8.4, 115.0, -6.9), [(114.0, -7.5), (113.2, -8.3), (114.9, -7.0)]),
    # Without an area of interest, rows run the candidate PROJ picks for each.
    (
        "EPSG:4326",
        "EPSG:4269",
        None,
        [(-100.0, 40.0), (-157.0, 25.0), (203.0, 25.0), (-517.0, 25.0), (179.9, 52.0), (0.0, 0.0)],
    ),
    (
        "EPSG:4269",
        "EPSG:4326",
        None,
        [(-100.0, 40.0), (-157.0, 25.0), (203.0, 25.0), (-517.0, 25.0), (179.9, 52.0), (0.0, 0.0)],
    ),
    ("EPSG:4156", "EPSG:4326", None, [(14.5, 50.0), (19.5, 48.7), (374.5, 50.0), (10.0, 50.0)]),
    ("EPSG:4326", "EPSG:5514", None, [(14.42, 50.08), (19.5, 48.7), (21.0, 48.7)]),
    ("EPSG:5514", "EPSG:4326", None, [(14.42, 50.08), (19.5, 48.7), (21.0, 48.7)]),
]

# A point PROJ transforms that lies outside the registered domain of a
# projection step of the pair, which therefore fails with OUT_OF_DOMAIN.
OUTSIDE_PROJECTION_DOMAIN = {
    ("EPSG:4326", "EPSG:2263"): (-70.0, 40.7),
    ("EPSG:28992", "EPSG:4326"): (9.0, 52.0),
    ("EPSG:28992", "EPSG:3857"): (9.0, 52.0),
}

# A corner of the registered domain of the projection step that a projected
# source CRS inverts, in that CRS's geographic CRS. Rounding can put the
# recovered corner a few ulps outside the domain; PROJ and both backends
# report it OK.
DOMAIN_CORNER = {
    "EPSG:2263": (-74.26, 41.3),
    "EPSG:28992": (3.2, 53.7),
}

# GRS 1980 UTM zones accept every row PROJ's selected algorithm evaluates:
# points beyond the nominal zone band and hemisphere, and the same meridian
# written 360 degrees away. Each entry is the projected CRS, the geographic
# CRS it is projected from, and (longitude, latitude) rows in that geographic
# CRS; every row transforms in both directions.
GRS80_UTM = {
    "EPSG:25832": (
        "EPSG:4258",
        [
            (9.0, 52.0),
            (6.0, 50.0),
            (12.0, 48.5),
            (5.999999, 50.0),
            (12.000001, 48.5),
            (13.4, 52.52),
            (369.0, 52.0),
            (-351.0, 52.0),
            (40.0, -30.0),
        ],
    ),
    "EPSG:3006": (
        "EPSG:4619",
        [(15.0, 59.0), (12.0, 58.0), (18.0, 59.3), (11.97, 57.7), (20.2, 67.85), (375.0, 59.0)],
    ),
    "EPSG:26901": (
        "EPSG:4269",
        [
            (-177.0, 52.0),
            (-180.0, 52.0),
            (-174.0, 52.0),
            (180.0, 52.0),
            (-173.999999, 52.0),
            (179.5, 52.0),
            (183.0, 52.0),
        ],
    ),
}

# Longitude/latitude points on 150 degrees, the east edge of MGA zone 55,
# written as 150, 510 and -210, and points just beyond both edges. PROJ
# reduces the longitude before it projects a point and has no zone bound, so
# every row transforms in both directions between GDA94 and GDA2020, although
# GDA94 lies west of GDA2020 and the edge rows leave the zone.
ZONE_55_EDGE = [
    (longitude, latitude)
    for latitude in (-43.0, -30.0, -10.0)
    for longitude in (150.0, 510.0, -210.0)
] + [(150.000001, -30.0), (150.0 + 1e-11, -30.0), (144.0 - 1e-11, -30.0)]


@dataclasses.dataclass
class Case:
    source: str
    target: str
    x: np.ndarray
    y: np.ndarray
    validity: np.ndarray
    expected: list
    area_of_interest: tuple | None = None
    operation: str | None = None
    # The PROJ operation a pin names, which grades the case.
    oracle_operation: str | None = None

    def __str__(self):
        area = f" within {self.area_of_interest}" if self.area_of_interest else ""
        operation = f" pinned to {self.operation}" if self.operation else ""
        return f"{self.source} -> {self.target}{area}{operation}"


def _runtime_proj_version() -> str:
    with Resolution.resolve("EPSG:4326", "EPSG:3857") as resolution:
        return resolution.explain()["resolution"]["database"]["proj_version"]


def _oracle_required() -> bool:
    return "1" in (
        os.environ.get("CUGEO_PROJ_REQUIRE_PROJ_ORACLE"),
        os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS"),
    )


def _untested(reason: str) -> Exception:
    if _oracle_required():
        return AssertionError(f"the PyPROJ oracle is required: {reason}")
    return unittest.SkipTest(f"UNTESTED: {reason}")


def _step_names(transformer) -> list[str]:
    # PROJ 9.4 names an axis-normalized operation by joining its steps with
    # " + "; PROJ 9.8 names it after the operation with a "(with axis order
    # normalized for visualization)" suffix. The steps carry the same names.
    if transformer.operations:
        return [step.name for step in transformer.operations]
    return [transformer.description]


class TestSridRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pyproj
        except ImportError:
            raise _untested("pyproj is unavailable")
        runtime = _runtime_proj_version()
        if pyproj.proj_version_str != runtime:
            raise _untested(
                f"pyproj links PROJ {pyproj.proj_version_str}; the library runs PROJ {runtime}"
            )
        cls._directory = tempfile.TemporaryDirectory()
        data = pathlib.Path(pyproj.datadir.get_data_dir())
        os.symlink(data / "proj.db", pathlib.Path(cls._directory.name) / "proj.db")
        cls._previous_data = data
        pyproj.datadir.set_data_dir(cls._directory.name)
        pyproj.network.set_network_enabled(False)
        cls.pyproj = pyproj

    @classmethod
    def tearDownClass(cls):
        cls.pyproj.datadir.set_data_dir(str(cls._previous_data))
        cls._directory.cleanup()

    def _oracle(self, source, target, area_of_interest=None, operation=None, always_xy=True):
        """PyPROJ's transformer for the pair, or for the one operation of its
        TransformerGroup that has a step named `operation`."""

        area = None
        if area_of_interest is not None:
            area = self.pyproj.aoi.AreaOfInterest(*area_of_interest)
        if operation is None:
            return self.pyproj.Transformer.from_crs(
                source, target, always_xy=always_xy, area_of_interest=area
            )
        from pyproj.transformer import TransformerGroup

        members = [
            member
            for member in TransformerGroup(
                source, target, always_xy=always_xy, area_of_interest=area
            ).transformers
            if operation in _step_names(member)
        ]
        self.assertEqual(len(members), 1, operation)
        return members[0]

    def _transformer(self, case, always_xy=True):
        return Transformer.from_crs(
            case.source,
            case.target,
            always_xy=always_xy,
            area_of_interest=case.area_of_interest,
            operation=case.operation,
        )

    def _project(self, crs, points, geographic=None):
        """`points` in `crs`, from longitude/latitude in `geographic`, by
        default the geographic CRS of `crs`."""

        geographic = geographic or self.pyproj.CRS(crs).geodetic_crs
        x, y = self.pyproj.Transformer.from_crs(geographic, crs, always_xy=True).transform(
            [point[0] for point in points], [point[1] for point in points]
        )
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    def _case(self, source, target, x, y, expected, area_of_interest=None, operation=None):
        """A case with NaN, infinity, and a null row appended."""

        x = np.concatenate([x, [math.nan, math.inf, x[0]]])
        y = np.concatenate([y, [y[0], y[0], y[0]]])
        expected = list(expected) + [
            RowStatus.INVALID_INPUT,
            RowStatus.INVALID_INPUT,
            RowStatus.NULL_INPUT,
        ]
        validity = np.ones(x.size, dtype=bool)
        validity[-1] = False
        return Case(source, target, x, y, validity, expected, area_of_interest, operation)

    def _pair_case(self, source, target):
        """In-domain points, a domain corner of the inverted projection step,
        and one point outside a projection step's domain when the pair has
        one."""

        points = list(PAIRS.get((source, target)) or PAIRS[(target, source)])
        if source in DOMAIN_CORNER:
            points.append(DOMAIN_CORNER[source])
        outside = OUTSIDE_PROJECTION_DOMAIN.get((source, target)) or OUTSIDE_PROJECTION_DOMAIN.get(
            (target, source)
        )
        expected = [OK] * len(points)
        if outside is not None:
            points.append(outside)
            expected.append(OUT)
        x, y = self._project(source, points)
        area = PAIR_AREA.get((source, target)) or PAIR_AREA.get((target, source))
        return self._case(source, target, x, y, expected, area)

    def _s_jtsk_cases(self):
        for projected, area, points in (
            ("EPSG:5514", CZECHIA, [(14.42, 50.08), (14.2, 49.8), (14.7, 50.2)]),
            ("EPSG:5513", SLOVAKIA, [(17.1, 48.3), (17.6, 48.6), (17.9, 48.8)]),
        ):
            longitudes = np.array([point[0] for point in points])
            latitudes = np.array([point[1] for point in points])
            yield self._case(
                "EPSG:4326", projected, longitudes, latitudes, [OK] * len(points), area
            )
            x, y = self._oracle("EPSG:4326", projected, area).transform(longitudes, latitudes)
            yield self._case(
                projected, "EPSG:4326", np.asarray(x), np.asarray(y), [OK] * len(points), area
            )

    def _s_jtsk_grid(self):
        """Longitude/latitude centres of a 40 by 40 grid of cells over the
        area of use of S-JTSK."""

        west, south, east, north = S_JTSK_AREA
        centres = lambda low, high: low + (np.arange(40) + 0.5) * (high - low) / 40
        longitudes, latitudes = np.meshgrid(centres(west, east), centres(south, north))
        return longitudes.ravel(), latitudes.ravel()

    def _per_row_cases(self):
        grid = self._s_jtsk_grid()
        longitudes = np.concatenate([grid[0], [point[0] for point in S_JTSK_EDGE]])
        latitudes = np.concatenate([grid[1], [point[1] for point in S_JTSK_EDGE]])
        expected = [OK] * grid[0].size + [OUT] * len(S_JTSK_EDGE)
        for projected in ("EPSG:5514", "EPSG:5513"):
            yield self._case("EPSG:4326", projected, longitudes, latitudes, expected)
            x, y = self._oracle("EPSG:4326", projected).transform(longitudes, latitudes)
            yield self._case(projected, "EPSG:4326", np.asarray(x), np.asarray(y), expected)
        for (source, target), rows in PER_ROW.items():
            x = np.array([row[0] for row in rows])
            y = np.array([row[1] for row in rows])
            expected = [row[2] for row in rows]
            yield self._case(source, target, x, y, expected)
            yield self._case(target, source, x, y, expected)

    def _nad83_cases(self):
        strip = [(-159.0, 24.5), (-157.0, 25.0), (-155.5, 25.4)]
        pinned = PAIRS[("EPSG:4326", "EPSG:4269")] + [PER_POINT_ELSEWHERE]
        for source, target, operation, name in PINNED:
            x, y = (np.array(values) for values in zip(*strip))
            yield self._case(source, target, x, y, [OK] * len(strip), HAWAII_STRIP)
            x, y = (np.array(values) for values in zip(*pinned))
            case = self._case(source, target, x, y, [OK] * len(pinned), operation=operation)
            case.oracle_operation = name
            yield case

    def _region_cases(self):
        for source, target, area, rows in REGION_CASES:
            longitudes = np.array([row[0] for row in rows])
            latitudes = np.array([row[1] for row in rows])
            expected = [row[2] for row in rows]
            yield self._case(source, target, longitudes, latitudes, expected, area)
            if self.pyproj.CRS(target).is_projected:
                x, y = self._project(target, list(zip(longitudes, latitudes)), source)
                yield self._case(target, source, x, y, expected, area)
            elif source == "EPSG:4326" and target == "EPSG:4693":
                yield self._case(target, source, longitudes, latitudes, expected, area)

    def _grs80_utm_cases(self):
        for projected, (geographic, rows) in GRS80_UTM.items():
            longitudes = np.array([row[0] for row in rows])
            latitudes = np.array([row[1] for row in rows])
            source = "EPSG:4269" if geographic == "EPSG:4269" else "EPSG:4326"
            yield self._case(source, projected, longitudes, latitudes, [OK] * len(rows))
            x, y = self._project(projected, rows, geographic)
            yield self._case(projected, source, x, y, [OK] * len(rows))

    def _zone_55_cases(self):
        """40 by 40 grids spanning the area of use of MGA zone 55 edge to edge,
        and the zone edge rows, in both directions between GDA94 and GDA2020."""

        area = self.pyproj.CRS("EPSG:28355").area_of_use
        longitudes, latitudes = np.meshgrid(
            np.linspace(area.west, area.east, 40), np.linspace(area.south, area.north, 40)
        )
        points = list(zip(longitudes.ravel(), latitudes.ravel())) + ZONE_55_EDGE
        for source, target in (("EPSG:28355", "EPSG:7855"), ("EPSG:7855", "EPSG:28355")):
            x, y = self._project(source, points)
            yield self._case(source, target, x, y, [OK] * len(points))
        x, y = self._project("EPSG:7855", points)
        yield self._case("EPSG:7855", "EPSG:7844", x, y, [OK] * len(points))

    def _cases(self):
        for source, target in PAIRS:
            yield self._pair_case(source, target)
            yield self._pair_case(target, source)
        yield from self._s_jtsk_cases()
        yield from self._per_row_cases()
        yield from self._nad83_cases()
        yield from self._grs80_utm_cases()
        yield from self._zone_55_cases()
        yield from self._region_cases()

    def _error_metres(self, target, actual, expected):
        crs = self.pyproj.CRS(target)
        dx, dy = actual[0] - expected[0], actual[1] - expected[1]
        if crs.is_geographic:
            return math.hypot(
                dx * METRES_PER_DEGREE * math.cos(math.radians(expected[1])),
                dy * METRES_PER_DEGREE,
            )
        return math.hypot(dx, dy) * crs.axis_info[0].unit_conversion_factor

    def _assert_case(self, case, x_out, y_out, status, failures):
        self.assertEqual([RowStatus(value) for value in status], case.expected)
        oracle_x, oracle_y = self._oracle(
            case.source, case.target, case.area_of_interest, case.oracle_operation
        ).transform(case.x, case.y, errcheck=False)
        compared = 0
        for row, row_status in enumerate(case.expected):
            if row_status == OK:
                self.assertTrue(math.isfinite(oracle_x[row]) and math.isfinite(oracle_y[row]))
                error = self._error_metres(
                    case.target, (x_out[row], y_out[row]), (oracle_x[row], oracle_y[row])
                )
                self.assertLessEqual(error, MAXIMUM_ERROR_METRES, f"row {row}")
                compared += 1
            else:
                self.assertTrue(math.isnan(x_out[row]) and math.isnan(y_out[row]))
            if row_status == OUT:
                self.assertTrue(math.isfinite(oracle_x[row]), f"PROJ transforms row {row}")
                self.assertEqual(failures[row], RowFailure.OUTSIDE_IMPLEMENTATION_LIMITS)
            if row_status == RowStatus.INVALID_INPUT:
                self.assertFalse(math.isfinite(oracle_x[row]))
        self.assertGreaterEqual(compared, 3)

    def test_host_rows_match_proj(self):
        for case in self._cases():
            with self.subTest(case=str(case)):
                with self._transformer(case) as transformer:
                    self.assertEqual(transformer.dimensions, 2)
                    result = transformer.transform(
                        case.x,
                        case.y,
                        validity=case.validity,
                        return_status=True,
                        return_failures=True,
                    )
                self._assert_case(case, *result)

    def test_device_rows_match_proj_and_the_host(self):
        cp = self._device()
        for case in self._cases():
            with self.subTest(case=str(case)):
                with self._transformer(case) as transformer:
                    host = transformer.transform(
                        case.x,
                        case.y,
                        validity=case.validity,
                        return_status=True,
                        return_failures=True,
                    )
                    device = transformer.transform(
                        cp.asarray(case.x),
                        cp.asarray(case.y),
                        validity=cp.asarray(case.validity),
                        return_status=True,
                        return_failures=True,
                    )
                x_out, y_out, status, failures = (cp.asnumpy(value) for value in device)
                self._assert_case(case, x_out, y_out, status, failures)
                np.testing.assert_array_equal(status, host[2])
                np.testing.assert_array_equal(failures, host[3])

    def _device(self):
        try:
            import cupy as cp

            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
                raise
            self.skipTest(f"UNTESTED: CUDA is unavailable: {error}")
        return cp

    def _latitude_first(self, crs):
        return self.pyproj.CRS(crs).axis_info[0].direction in ("north", "south")

    def _native_rows(self, source, target, area, points):
        """Rows in the native axis order of `source`, and PyPROJ's native
        results for them."""

        longitudes = [point[0] for point in points]
        latitudes = [point[1] for point in points]
        if self.pyproj.CRS(source).is_projected:
            x, y = self._oracle("EPSG:4326", source, area, always_xy=False).transform(
                latitudes, longitudes
            )
        else:
            x, y = (latitudes, longitudes) if self._latitude_first(source) else (longitudes, latitudes)
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        expected = self._oracle(source, target, area, always_xy=False).transform(x, y)
        return x, y, (np.asarray(expected[0]), np.asarray(expected[1]))

    def _assert_native(self, target, actual, expected, status):
        self.assertTrue(all(RowStatus(value) == OK for value in status), status)
        swap = self._latitude_first(target)
        for row in range(len(status)):
            pair = [(actual[0][row], actual[1][row]), (expected[0][row], expected[1][row])]
            if swap:
                pair = [(b, a) for a, b in pair]
            self.assertLessEqual(self._error_metres(target, *pair), MAXIMUM_ERROR_METRES, row)

    def test_native_axis_order_rows_match_proj_on_the_host_and_device(self):
        for source, target, area, points in NATIVE_AXIS_CASES:
            with self.subTest(source=source, target=target):
                x, y, expected = self._native_rows(source, target, area, points)
                with Transformer.from_crs(
                    source, target, always_xy=False, area_of_interest=area
                ) as transformer:
                    host = transformer.transform(x, y, return_status=True)
                self._assert_native(target, host[:2], expected, host[2])
        cp = self._device()
        for source, target, area, points in NATIVE_AXIS_CASES:
            with self.subTest(source=source, target=target, backend="cuda"):
                x, y, expected = self._native_rows(source, target, area, points)
                with Transformer.from_crs(
                    source, target, always_xy=False, area_of_interest=area
                ) as transformer:
                    device = transformer.transform(cp.asarray(x), cp.asarray(y), return_status=True)
                x_out, y_out, status = (cp.asnumpy(value) for value in device)
                self._assert_native(target, (x_out, y_out), expected, status)

    def test_a_pinned_row_follows_the_pin_where_proj_would_choose_another_operation(self):
        for source, target, operation, name in PINNED:
            with self.subTest(source=source, target=target):
                pinned = self._oracle(source, target, operation=name).transform(*PER_POINT_ELSEWHERE)
                per_point = self._oracle(source, target).transform(*PER_POINT_ELSEWHERE)
                self.assertGreater(self._error_metres(target, pinned, per_point), 0.1)
                with Transformer.from_crs(source, target, operation=operation) as transformer:
                    x, y = transformer.transform(
                        np.array([PER_POINT_ELSEWHERE[0]]), np.array([PER_POINT_ELSEWHERE[1]])
                    )
                self.assertLessEqual(
                    self._error_metres(target, (x[0], y[0]), pinned), MAXIMUM_ERROR_METRES
                )

    def _rows(self, transformer, x, y, device):
        if device is None:
            return transformer.transform(x, y, return_status=True, return_failures=True)
        out = transformer.transform(
            device.asarray(x), device.asarray(y), return_status=True, return_failures=True
        )
        return tuple(device.asnumpy(value) for value in out)

    def test_a_record_reloads_with_its_checked_region_on_the_host_and_device(self):
        import json

        backends = [None]
        try:
            backends.append(self._device())
        except unittest.SkipTest:
            pass
        for case in self._region_cases():
            for backend in backends:
                with self.subTest(case=str(case), backend="host" if backend is None else "cuda"):
                    with self._transformer(case) as original:
                        record = original.to_record()
                        region = original.explain()["resolution"]["pick_region"]
                        expected = self._rows(original, case.x, case.y, backend)
                    self.assertFalse(record["request"]["pinned"])
                    self.assertIsNotNone(region)
                    self.assertEqual(record["pick_region"], region)
                    with Transformer.from_record(json.dumps(record)) as reloaded:
                        self.assertEqual(reloaded.explain()["resolution"]["pick_region"], region)
                        actual = self._rows(reloaded, case.x, case.y, backend)
                    self.assertEqual(
                        [RowStatus(value) for value in actual[2][: len(case.expected) - 3]],
                        case.expected[:-3],
                    )
                    for column in range(4):
                        np.testing.assert_array_equal(actual[column], expected[column])

    def test_a_pinned_record_serves_every_row(self):
        import json

        source, target, operation, name = PINNED[0]
        points = [(-100.0, 40.0), PER_POINT_ELSEWHERE, (-74.0, 40.7)]
        x, y = (np.array(values) for values in zip(*points))
        with Transformer.from_crs(source, target, operation=operation) as pinned:
            record = pinned.to_record()
        self.assertTrue(record["request"]["pinned"])
        self.assertIsNone(record["pick_region"])
        oracle_x, oracle_y = self._oracle(source, target, operation=name).transform(x, y)
        with Transformer.from_record(json.dumps(record)) as reloaded:
            out_x, out_y, status = reloaded.transform(x, y, return_status=True)
        self.assertTrue(all(RowStatus(value) == OK for value in status), status)
        for row in range(len(points)):
            self.assertLessEqual(
                self._error_metres(
                    target, (out_x[row], out_y[row]), (oracle_x[row], oracle_y[row])
                ),
                MAXIMUM_ERROR_METRES,
            )

    def _native_grid(self, crs):
        """The S-JTSK grid in the native axis order of `crs`."""

        longitudes, latitudes = self._s_jtsk_grid()
        if self.pyproj.CRS(crs).is_geographic:
            return latitudes, longitudes
        x, y = self.pyproj.Transformer.from_crs("EPSG:4326", crs).transform(latitudes, longitudes)
        return np.asarray(x), np.asarray(y)

    def test_rows_of_a_pair_proj_splits_per_point_run_proj_pick_for_each_row(self):
        from pyproj.transformer import TransformerGroup

        longitudes, latitudes = self._s_jtsk_grid()
        for geographic, other in (
            ("EPSG:4326", "EPSG:5514"),
            ("EPSG:4326", "EPSG:5513"),
            ("EPSG:4156", "EPSG:4326"),
        ):
            with self.subTest(oracle=f"{geographic} -> {other}"):
                # PROJ's first candidate is not its answer at every row.
                first = TransformerGroup(geographic, other, always_xy=True).transformers[0]
                per_point = self.pyproj.Transformer.from_crs(geographic, other, always_xy=True)
                errors = [
                    self._error_metres(other, first_row, per_point_row)
                    for first_row, per_point_row in zip(
                        zip(*first.transform(longitudes, latitudes)),
                        zip(*per_point.transform(longitudes, latitudes)),
                    )
                ]
                self.assertGreater(max(errors), 1.0)
            for source, target in ((geographic, other), (other, geographic)):
                with self.subTest(source=source, target=target):
                    proj = self.pyproj.Transformer.from_crs(source, target)
                    used = set()
                    for x, y in zip(*self._native_grid(source)):
                        proj.transform(x, y)
                        used.add(proj.get_last_used_operation().description)
                    self.assertGreater(len(used), 1, "PROJ runs several operations over the area")
                    with Transformer.from_crs(source, target) as transformer:
                        candidates = transformer.explain()["resolution"]["row_choice"]["candidates"]
                        self.assertGreater(len(candidates), 1)
                        self.assertLessEqual(used, {candidate["name"] for candidate in candidates})
                        with self.assertRaises(cugeo.proj.UnsupportedError):
                            transformer.to_record()

    def test_rows_proj_retries_after_its_own_input_check_fail_out_of_domain(self):
        backends = [None]
        try:
            backends.append(self._device())
        except unittest.SkipTest:
            pass
        for (source, target), points in RETRY_GAP.items():
            x = np.array([point[0] for point in points])
            y = np.array([point[1] for point in points])
            for source, target in ((source, target), (target, source)):
                oracle_x, oracle_y = self._oracle(source, target).transform(x, y, errcheck=False)
                self.assertTrue(np.isfinite(oracle_x).all() and np.isfinite(oracle_y).all())
                for backend in backends:
                    with self.subTest(
                        source=source, target=target, backend="host" if backend is None else "cuda"
                    ):
                        with Transformer.from_crs(source, target) as transformer:
                            x_out, y_out, status, failures = self._rows(transformer, x, y, backend)
                        self.assertTrue(all(RowStatus(value) == OUT for value in status), status)
                        self.assertTrue(np.isnan(x_out).all() and np.isnan(y_out).all())
                        self.assertTrue(
                            all(
                                RowFailure(value) == RowFailure.OUTSIDE_IMPLEMENTATION_LIMITS
                                for value in failures
                            ),
                            failures,
                        )

    def test_each_failed_row_reports_the_check_that_failed_it(self):
        backends = [None]
        try:
            backends.append(self._device())
        except unittest.SkipTest:
            pass
        causes = {
            "domain": RowFailure.OUTSIDE_OPERATION_DOMAIN,
            "limits": RowFailure.OUTSIDE_IMPLEMENTATION_LIMITS,
        }
        for source, target, points, expected in CAUSE_CASES:
            x = np.array([point[0] for point in points])
            y = np.array([point[1] for point in points])
            oracle_x, oracle_y = self._oracle(source, target).transform(x, y, errcheck=False)
            for row, cause in enumerate(expected):
                # PROJ rejects exactly the rows whose cause is the operation domain.
                self.assertEqual(math.isfinite(oracle_x[row]), cause != "domain", (source, row))
            for backend in backends:
                with self.subTest(
                    source=source, target=target, backend="host" if backend is None else "cuda"
                ):
                    with Transformer.from_crs(source, target) as transformer:
                        x_out, y_out, status, failures = self._rows(transformer, x, y, backend)
                    for row, cause in enumerate(expected):
                        if cause is None:
                            self.assertEqual(RowStatus(status[row]), OK)
                            error = self._error_metres(
                                target,
                                (x_out[row], y_out[row]),
                                (oracle_x[row], oracle_y[row]),
                            )
                            self.assertLessEqual(error, MAXIMUM_ERROR_METRES)
                        else:
                            self.assertEqual(RowStatus(status[row]), OUT, row)
                            self.assertEqual(RowFailure(failures[row]), causes[cause], row)

    def test_a_grs80_utm_target_rejects_exactly_where_proj_does(self):
        """Every longitude around EPSG:4489's central meridian at four
        latitudes: a row PROJ rejects fails with the operation-domain cause,
        and a row PROJ answers is transformed, on the host and the device."""

        backends = [None]
        try:
            backends.append(self._device())
        except unittest.SkipTest:
            pass
        points = [
            (-87.0 + delta, latitude)
            for delta in np.arange(-180.0, 180.5, 2.5)
            for latitude in (0.0, 30.0, 60.0, 85.0)
        ]
        x = np.array([point[0] for point in points])
        y = np.array([point[1] for point in points])
        oracle_x, oracle_y = self._oracle("EPSG:4326", "EPSG:4489").transform(
            x, y, errcheck=False
        )
        rejected = ~np.isfinite(oracle_x)
        self.assertTrue(rejected.any() and (~rejected).any())
        for backend in backends:
            with self.subTest(backend="host" if backend is None else "cuda"):
                with Transformer.from_crs("EPSG:4326", "EPSG:4489") as transformer:
                    x_out, y_out, status, failures = self._rows(transformer, x, y, backend)
                for row in range(len(points)):
                    if rejected[row]:
                        self.assertEqual(RowStatus(status[row]), OUT, points[row])
                        self.assertEqual(
                            RowFailure(failures[row]), RowFailure.OUTSIDE_OPERATION_DOMAIN
                        )
                    else:
                        self.assertEqual(RowStatus(status[row]), OK, points[row])
                        error = self._error_metres(
                            "EPSG:4489",
                            (x_out[row], y_out[row]),
                            (oracle_x[row], oracle_y[row]),
                        )
                        self.assertLessEqual(error, MAXIMUM_ERROR_METRES, points[row])

    def test_a_pair_pinned_to_an_operation_whose_grid_is_absent_fails_at_creation(self):
        from pyproj.transformer import TransformerGroup

        with tempfile.TemporaryDirectory() as resources:
            for source, target in (
                ("EPSG:26918", "EPSG:4326"),
                ("EPSG:4326", "EPSG:2263"),
                ("EPSG:28355", "EPSG:7855"),
            ):
                with self.subTest(source=source, target=target):
                    unavailable = TransformerGroup(source, target).unavailable_operations
                    self.assertTrue(unavailable, "PROJ lists an operation that needs a grid")
                    operation = unavailable[0]
                    grids = [grid.short_name for grid in operation.grids]
                    pin = {
                        "pin": "candidate",
                        "name": operation.name,
                        "definition": operation.to_proj4(),
                        "grids": grids,
                    }
                    with self.assertRaisesRegex(cugeo.proj.MissingResourceError, grids[0]):
                        Transformer.from_crs(
                            source, target, operation=pin, resource_directory=resources
                        )


if __name__ == "__main__":
    unittest.main()
