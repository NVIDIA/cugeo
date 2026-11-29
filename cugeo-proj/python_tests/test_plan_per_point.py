# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct projection plans against PROJ's choice of operation for each point.

``cugeo_proj_plan_create_crs`` and ``cugeo_proj_plan_create`` build a plan
only when PROJ's transformer for the pair holds one operation, which PROJ
applies to every row. When it holds several, PROJ picks one for each point,
and creation fails with ``CUGEO_PROJ_UNSUPPORTED``.

The oracle is ``pyproj`` linked to the same PROJ release as the library, with
the network off, reading the PROJ data directory the library reads: ``PROJ_DATA``
when it is set, otherwise PyPROJ's own. A candidate operation that needs a grid
this directory lacks is one PROJ would pick for some points where the grid is
present; those candidates are reported UNTESTED with their grids named.
Without PyPROJ, or with one that links another PROJ release, the tests report
UNTESTED, and fail when ``CUGEO_PROJ_REQUIRE_PROJ_ORACLE=1`` or
``CUGEO_PROJ_REQUIRE_CUDA_TESTS=1``.
"""

import ctypes as ct
import math
import os
import unittest

import numpy as np

from cugeo.proj import Resolution, RowStatus, UnsupportedError
from cugeo.proj._ffi.library import _check, _error, _lib
from cugeo.proj._ffi.structures import _CrsPlanOptions, _PlanOptions
from cugeo.proj._projection import _ProjectionBackend
from cugeo.proj.execution import _NativeHandles

MAXIMUM_ERROR_METRES = 1e-6
METRES_PER_DEGREE = 6_378_137.0 * math.pi / 180.0

# Pairs whose PROJ transformer holds several operations on grid-free data.
PER_POINT_PAIRS = [
    ("EPSG:4326", "EPSG:4269"),
    ("EPSG:4269", "EPSG:4326"),
    ("EPSG:5514", "EPSG:4326"),
    ("EPSG:4326", "EPSG:5514"),
    ("EPSG:5513", "EPSG:4326"),
    ("EPSG:4326", "EPSG:5513"),
    ("EPSG:4211", "EPSG:4326"),
    ("EPSG:4326", "EPSG:4211"),
]

# Projected CRSs whose pair with WGS 84 has more than one PROJ candidate, all
# but the first needing a grid that PROJ's data packages ship apart from
# proj.db, with longitude/latitude points in the projection's zone: inside
# each other candidate's area, inside the first candidate's area only, and
# outside the first candidate's area, where PROJ still applies it because no
# other candidate is usable.
ONE_OPERATION_PAIRS = {
    # New York, Pennsylvania, Maryland, Virginia, New Jersey and Quebec
    # grids; NAD83 to WGS 84 (1) only; south of its 23.81 degrees.
    "EPSG:26918": [
        (-74.0, 41.0),
        (-76.0, 40.5),
        (-76.0, 38.5),
        (-76.5, 37.5),
        (-74.5, 40.0),
        (-73.0, 47.0),
        (-75.0, 60.0),
        (-75.0, 10.0),
    ],
    # Oregon and Washington, northern and southern California, Nevada and
    # Alberta grids; NAD83 to WGS 84 (1) only; south of its 23.81 degrees.
    "EPSG:26910": [
        (-122.0, 45.0),
        (-122.0, 38.0),
        (-120.5, 35.0),
        (-120.0, 39.0),
        (-120.0, 55.0),
        (-123.0, 65.0),
        (-121.0, 20.0),
    ],
    # Quebec grid; NAD83 to WGS 84 (1) only; south of its 23.81 degrees.
    "EPSG:26921": [(-58.0, 51.0), (-56.0, 48.0), (-57.0, 10.0)],
    # Tohoku grid; JGD2000 to WGS 84 (1) only; south of its 17.09 degrees.
    "EPSG:3099": [(136.0, 36.0), (133.0, 34.0), (135.0, 10.0)],
    # New York grid, the last also in the New Jersey grid.
    "EPSG:32118": [(-73.5, 40.8), (-72.5, 40.9), (-74.0, 40.6)],
}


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


class _DirectPlan(_ProjectionBackend):
    """A plan from ``cugeo_proj_plan_create_crs``, or from
    ``cugeo_proj_plan_create`` for EPSG codes, executed as a transformer's
    projection backend executes it."""

    def __init__(self, source: str, target: str, by_epsg: bool = False):
        self._plan = ct.c_void_p()
        self._prepared = ct.c_void_p()
        self._workspace = ct.c_void_p()
        self._workspace_capacity = 0
        self._native_handles = _NativeHandles()
        error = _error()
        if by_epsg:
            options = _PlanOptions(
                ct.sizeof(_PlanOptions),
                int(source.removeprefix("EPSG:")),
                int(target.removeprefix("EPSG:")),
                2,
                1,
                0,
                0,
                0,
            )
            result = _lib().cugeo_proj_plan_create(
                ct.byref(options), 0, 0, None,  ct.byref(self._plan), ct.byref(error)
            )
        else:
            options = _CrsPlanOptions(
                ct.sizeof(_CrsPlanOptions), source.encode(), target.encode(), 2, 1, 0, 0, 0
            )
            result = _lib().cugeo_proj_plan_create_crs(
                ct.byref(options), 0, 0, None,  ct.byref(self._plan), ct.byref(error)
            )
        _check(result, error)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TestPlanPerPoint(unittest.TestCase):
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
        cls._previous_data = pyproj.datadir.get_data_dir()
        cls.data_directory = os.environ.get("PROJ_DATA") or cls._previous_data
        pyproj.datadir.set_data_dir(cls.data_directory)
        pyproj.network.set_network_enabled(False)
        cls.pyproj = pyproj

    @classmethod
    def tearDownClass(cls):
        cls.pyproj.datadir.set_data_dir(cls._previous_data)

    def _group(self, source, target):
        from pyproj.transformer import TransformerGroup

        return TransformerGroup(source, target, always_xy=True)

    def _absent_grids(self, source, target):
        """Each PROJ candidate of the pair that needs a grid the data
        directory lacks, with those grids."""

        return {
            operation.name: [grid.short_name for grid in operation.grids if not grid.available]
            for operation in self._group(source, target).unavailable_operations
        }

    def _one_operation_cases(self):
        for projected, points in ONE_OPERATION_PAIRS.items():
            longitudes = np.array([point[0] for point in points])
            latitudes = np.array([point[1] for point in points])
            yield "EPSG:4326", projected, longitudes, latitudes
            x, y = self.pyproj.Transformer.from_crs(
                "EPSG:4326", projected, always_xy=True
            ).transform(longitudes, latitudes)
            yield projected, "EPSG:4326", np.asarray(x), np.asarray(y)

    def _error_metres(self, target, actual, expected):
        crs = self.pyproj.CRS(target)
        dx, dy = actual[0] - expected[0], actual[1] - expected[1]
        if crs.is_geographic:
            return math.hypot(
                dx * METRES_PER_DEGREE * math.cos(math.radians(expected[1])),
                dy * METRES_PER_DEGREE,
            )
        return math.hypot(dx, dy) * crs.axis_info[0].unit_conversion_factor

    def _assert_rows(self, source, target, x, y, x_out, y_out, status):
        """Every row is OK and within the contract of PROJ's value for the
        point, PROJ choosing the operation for each point."""

        self.assertEqual([RowStatus(value) for value in status], [RowStatus.OK] * x.size)
        oracle_x, oracle_y = self.pyproj.Transformer.from_crs(
            source, target, always_xy=True
        ).transform(x, y, errcheck=True)
        for row in range(x.size):
            error = self._error_metres(
                target, (x_out[row], y_out[row]), (oracle_x[row], oracle_y[row])
            )
            self.assertLessEqual(error, MAXIMUM_ERROR_METRES, f"row {row}")

    def test_pairs_proj_transforms_per_point_fail_at_creation(self):
        for source, target in PER_POINT_PAIRS:
            for by_epsg in (False, True):
                with self.subTest(source=source, target=target, by_epsg=by_epsg):
                    self.assertGreater(len(self._group(source, target).transformers), 1)
                    with self.assertRaises(UnsupportedError) as raised:
                        _DirectPlan(source, target, by_epsg)
                    self.assertIn(f"{source} to {target}", str(raised.exception))

    def _graded_cases(self):
        """The one-operation cases PyPROJ transforms with one operation. A
        pair for which the data directory holds a grid of another candidate
        is one PROJ transforms per point, and its plan creation must fail."""

        graded = 0
        for source, target, x, y in self._one_operation_cases():
            per_point = len(self._group(source, target).transformers) > 1
            if per_point:
                with self.subTest(source=source, target=target):
                    with self.assertRaises(UnsupportedError):
                        _DirectPlan(source, target)
                continue
            graded += 1
            yield source, target, x, y
        self.assertGreater(graded, 0, "no pair was graded")

    def test_one_operation_plans_match_proj_on_the_host(self):
        for source, target, x, y in self._graded_cases():
            with _DirectPlan(source, target) as plan:
                x_out, y_out, status, _ = plan.transform_host((x, y), None, False)
            self._assert_rows(source, target, x, y, x_out, y_out, status)

    def test_one_operation_plans_match_proj_on_the_device(self):
        try:
            import cupy as cp

            cp.cuda.runtime.getDeviceCount()
        except Exception as error:
            if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
                raise
            self.skipTest(f"UNTESTED: CUDA is unavailable: {error}")
        stream = cp.cuda.Stream(non_blocking=True)
        for source, target, x, y in self._graded_cases():
            with _DirectPlan(source, target) as plan:
                with stream:
                    x_device, y_device = cp.asarray(x), cp.asarray(y)
                execution = plan.enqueue(
                    (x_device, y_device), None, stream, [x_device, y_device], False
                )
                try:
                    x_out, y_out, status = (cp.asnumpy(value) for value in execution.wait())
                finally:
                    execution.close()
            self._assert_rows(source, target, x, y, x_out, y_out, status)

    def test_candidates_needing_absent_grids_are_untested(self):
        """Tier: nightly. Require the fixture-heavy grids of PROJ's candidate operations."""
        absent = {}
        pairs = PER_POINT_PAIRS + [
            pair
            for projected in ONE_OPERATION_PAIRS
            for pair in (("EPSG:4326", projected), (projected, "EPSG:4326"))
        ]
        for source, target in pairs:
            for operation, grids in self._absent_grids(source, target).items():
                for grid in grids:
                    absent.setdefault(grid, set()).add(f"{source} to {target}")
        if absent:
            listed = "; ".join(
                f"{grid} ({', '.join(sorted(pairs))})" for grid, pairs in sorted(absent.items())
            )
            self.skipTest(
                f"UNTESTED: {self.data_directory} lacks grids that PROJ candidates of these "
                f"pairs need, and PROJ would pick those candidates for some points where "
                f"the grids are present: {listed}"
            )

if __name__ == "__main__":
    unittest.main()
