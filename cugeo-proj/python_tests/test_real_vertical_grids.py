# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vertical routes on the published EGM96, EGM2008 and GEOID18 grids, graded
against PROJ on the host and on CUDA.

Tier: nightly. The grids are PROJ-data files that the repository does not
hold, and the test downloads nothing. ``CUGEO_PROJ_RESOURCE_DIRECTORY`` names a
directory that holds them. A case whose grid is absent, or with the variable
unset, prints ``UNTESTED:`` with the grid name and skips. Each case copies its
one grid into a directory of its own, so other grids beside it change neither
side's operation choice.

The oracle is the runtime PROJ that the library links, called through ctypes
(``runtime_proj.py``), not PyPROJ, whose wheel may bundle another release. It
lists the operations as ``proj_create_crs_to_crs`` does, with grid search
confined to the case directory and the network off; its first operation must
use the case grid. A row whose point PROJ's ``proj_get_suggested_operation``
assigns to another operation is ``OUT_OF_DOMAIN`` with
``OUTSIDE_OPERATION_DOMAIN``, as ``Transformer`` documents for rows outside the
region where PROJ chooses the selected operation. Every other row has the
outcome of PROJ's ``proj_trans`` with the first operation, in longitude-first
order: its coordinates within one micrometre, or the failure cause its error code
means. A null row is ``NULL_INPUT`` and a row with a non-finite ordinate is
``INVALID_INPUT``, by the row status contract.
"""

import ctypes as ct
import dataclasses
import math
import os
import pathlib
import shutil
import tempfile
import unittest

import numpy as np

from cugeo.proj import RowFailure, RowStatus, Transformer
from runtime_proj import PJ_COORD, PJ_FWD, grids_used, resource_context, runtime_proj

RESOURCE_VARIABLE = "CUGEO_PROJ_RESOURCE_DIRECTORY"
RANDOM_ROWS = 100_000
SEED = 405
MAXIMUM_ERROR_METRES = 1e-6
METRES_PER_DEGREE = 6_378_137.0 * math.pi / 180.0

PROJ_ERR_COORD_TRANSFM_INVALID_COORD = 2049
PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN = 2050
PROJ_ERR_COORD_TRANSFM_OUTSIDE_GRID = 2052
PROJ_ERR_COORD_TRANSFM_GRID_AT_NODATA = 2053

# The failure cause of each PROJ error code, as cugeo_proj_host_transform_3d
# documents; any other code is NUMERICAL.
CAUSE_OF_PROJ_ERROR = {
    PROJ_ERR_COORD_TRANSFM_INVALID_COORD: RowFailure.OUTSIDE_OPERATION_DOMAIN,
    PROJ_ERR_COORD_TRANSFM_OUTSIDE_PROJECTION_DOMAIN: RowFailure.OUTSIDE_OPERATION_DOMAIN,
    PROJ_ERR_COORD_TRANSFM_OUTSIDE_GRID: RowFailure.OUTSIDE_GRID,
    PROJ_ERR_COORD_TRANSFM_GRID_AT_NODATA: RowFailure.GRID_NODATA,
}
STATUS_OF_CAUSE = {
    RowFailure.NONE: RowStatus.OK,
    RowFailure.INVALID_INPUT: RowStatus.INVALID_INPUT,
    RowFailure.OUTSIDE_OPERATION_DOMAIN: RowStatus.OUT_OF_DOMAIN,
    RowFailure.OUTSIDE_GRID: RowStatus.OUT_OF_DOMAIN,
    RowFailure.GRID_NODATA: RowStatus.OUT_OF_DOMAIN,
    RowFailure.NUMERICAL: RowStatus.NUMERICAL_FAILURE,
}

WORLD = (-180.0, -90.0, 180.0, 90.0)
# The GEOID18 grid covers about 130 W to 60 W and 24 N to 58 N; this box
# reaches beyond its conterminous-states area of use on every side.
CONTERMINOUS_STATES_AND_BEYOND = (-130.0, 20.0, -60.0, 54.0)


@dataclasses.dataclass(frozen=True)
class Case:
    grid: str
    vertical: str
    ellipsoidal: str
    # (west, south, east, north) in degrees of the random rows.
    region: tuple[float, float, float, float]
    epoch: float | None = None


CASES = {
    "egm96": Case("us_nga_egm96_15.tif", "EPSG:4326+5773", "EPSG:4979", WORLD),
    "egm2008": Case("us_nga_egm08_25.tif", "EPSG:4326+3855", "EPSG:4979", WORLD),
    "geoid18_nad83_2011": Case(
        "us_noaa_g2018u0.tif", "EPSG:6318+5703", "EPSG:6319", CONTERMINOUS_STATES_AND_BEYOND
    ),
    # WGS 84 (G2139) is a dynamic frame, so the route needs the rows' epoch.
    "geoid18_wgs84_g2139": Case(
        "us_noaa_g2018u0.tif",
        "EPSG:6318+5703",
        "EPSG:9754",
        CONTERMINOUS_STATES_AND_BEYOND,
        epoch=2010.0,
    ),
}


@dataclasses.dataclass(frozen=True)
class Rows:
    longitude: np.ndarray
    latitude: np.ndarray
    height: np.ndarray
    validity: np.ndarray


@dataclasses.dataclass(frozen=True)
class Expected:
    coordinates: tuple[np.ndarray, np.ndarray, np.ndarray]
    status: np.ndarray
    failures: np.ndarray


def _rows(region: tuple[float, float, float, float], seed: int) -> Rows:
    """RANDOM_ROWS uniform rows in ``region``, ordered by five-degree latitude
    band and then longitude, with heights from -500 m to 9000 m and one in a
    hundred null, then the region's corners, the poles,
    both antimeridian longitudes, latitudes beyond the poles, non-finite
    ordinates and a null row."""

    west, south, east, north = region
    rng = np.random.default_rng(seed)
    longitude = rng.uniform(west, east, RANDOM_ROWS)
    latitude = rng.uniform(south, north, RANDOM_ROWS)
    height = rng.uniform(-500.0, 9000.0, RANDOM_ROWS)
    validity = rng.random(RANDOM_ROWS) >= 0.01
    # PROJ keeps only a few decoded grid tiles, so rows in grid order keep
    # the host and the oracle from decoding a tile for every row.
    order = np.lexsort((longitude, np.floor(latitude / 5.0)))
    longitude, latitude = longitude[order], latitude[order]
    edges = [
        (west, south, 0.0),
        (west, north, 10.0),
        (east, south, -10.0),
        (east, north, 100.0),
        (0.0, 90.0, 0.0),
        (0.0, -90.0, 0.0),
        (-180.0, 45.0, 0.0),
        (180.0, 45.0, 0.0),
        (0.0, 90.5, 0.0),
        (0.0, -90.5, 0.0),
        (math.nan, 30.0, 0.0),
        (-100.0, math.inf, 0.0),
        (-100.0, 30.0, -math.inf),
        (-100.0, 30.0, 0.0),
    ]
    edge_validity = [True] * (len(edges) - 1) + [False]
    return Rows(
        np.concatenate([longitude, [edge[0] for edge in edges]]),
        np.concatenate([latitude, [edge[1] for edge in edges]]),
        np.concatenate([height, [edge[2] for edge in edges]]),
        np.concatenate([validity, edge_validity]),
    )


def _oracle(directory: str, source: str, target: str, grid: str, rows: Rows, epoch) -> Expected:
    """The runtime PROJ's outcome for every row, as the module states."""

    proj = runtime_proj()
    size = rows.longitude.size
    coordinates = tuple(np.full(size, np.nan) for _ in range(3))
    failures = np.zeros(size, dtype=np.uint8)
    time = math.inf if epoch is None else epoch
    with resource_context(directory) as context:
        handles, factory, operations, normalized = [], None, None, None
        try:
            crs = [proj.proj_create(context, definition.encode()) for definition in (source, target)]
            handles.extend(handle for handle in crs if handle)
            if not all(crs):
                raise AssertionError(f"PROJ cannot create {source} or {target}")
            factory = proj.proj_create_operation_factory_context(context, None)
            if not factory:
                raise AssertionError("PROJ operation factory")
            # The criteria of proj_create_crs_to_crs without network access.
            partial_intersection, discard_operation_if_missing_grid = 1, 1
            proj.proj_operation_factory_context_set_spatial_criterion(
                context, factory, partial_intersection
            )
            proj.proj_operation_factory_context_set_grid_availability_use(
                context, factory, discard_operation_if_missing_grid
            )
            operations = proj.proj_create_operations(context, *crs, factory)
            if not operations or proj.proj_list_get_count(operations) < 1:
                raise AssertionError(f"PROJ has no operation from {source} to {target}")
            first = proj.proj_list_get(context, operations, 0)
            if not first:
                raise AssertionError("PROJ operation 0")
            handles.append(first)
            used = [name for name, _ in grids_used(context, first)]
            if grid not in used:
                raise AssertionError(f"PROJ's first operation uses {used}, not {grid}")
            normalized = proj.proj_normalize_for_visualization(context, first)
            if not normalized:
                raise AssertionError("PROJ cannot normalize its first operation")
            for row in range(size):
                values = (rows.longitude[row], rows.latitude[row], rows.height[row])
                if not rows.validity[row]:
                    continue
                if not all(math.isfinite(value) for value in values):
                    failures[row] = RowFailure.INVALID_INPUT
                    continue
                longitude, latitude, height = values
                # Every CRS of these cases orders latitude before longitude.
                native = PJ_COORD((ct.c_double * 4)(latitude, longitude, height, time))
                if proj.proj_get_suggested_operation(context, operations, PJ_FWD, native) != 0:
                    failures[row] = RowFailure.OUTSIDE_OPERATION_DOMAIN
                    continue
                proj.proj_errno_reset(normalized)
                point = proj.proj_trans(
                    normalized, PJ_FWD, PJ_COORD((ct.c_double * 4)(longitude, latitude, height, time))
                ).v
                code = proj.proj_errno(normalized)
                if code:
                    failures[row] = CAUSE_OF_PROJ_ERROR.get(code, RowFailure.NUMERICAL)
                elif not all(math.isfinite(point[axis]) for axis in range(3)):
                    failures[row] = RowFailure.NUMERICAL
                else:
                    for axis in range(3):
                        coordinates[axis][row] = point[axis]
        finally:
            if normalized:
                proj.proj_destroy(normalized)
            if operations:
                proj.proj_list_destroy(operations)
            if factory:
                proj.proj_operation_factory_context_destroy(factory)
            for handle in handles:
                proj.proj_destroy(handle)
    status = np.asarray([STATUS_OF_CAUSE[RowFailure(cause)] for cause in failures], dtype=np.uint8)
    status[~rows.validity] = RowStatus.NULL_INPUT
    return Expected(coordinates, status, failures)


class TestRealVerticalGrids(unittest.TestCase):
    """Each case runs both directions on the host and, with CuPy and a CUDA
    device, on the device."""

    @classmethod
    def setUpClass(cls):
        cls._directories = {}
        cls._oracles = {}

    @classmethod
    def tearDownClass(cls):
        for directory in cls._directories.values():
            directory.cleanup()

    def _directory(self, grid: str) -> str:
        """A directory that holds only ``grid``, copied from the resource
        directory, or a skip that names the grid."""

        if grid not in self._directories:
            resources = os.environ.get(RESOURCE_VARIABLE)
            source = pathlib.Path(resources) / grid if resources else None
            if source is None or not source.is_file():
                where = f"in {resources}" if resources else f"because {RESOURCE_VARIABLE} is unset"
                message = f"UNTESTED: grid {grid} is absent {where}"
                print(message)
                self.skipTest(message)
            directory = tempfile.TemporaryDirectory()
            shutil.copyfile(source, pathlib.Path(directory.name) / grid)
            self._directories[grid] = directory
        return self._directories[grid].name

    def _expected(self, name: str, forward: bool) -> tuple[Rows, Expected]:
        """The rows of one direction of a case and PROJ's outcome, computed
        once for the host and device tests."""

        if (name, forward) not in self._oracles:
            case = CASES[name]
            source, target = (
                (case.vertical, case.ellipsoidal) if forward else (case.ellipsoidal, case.vertical)
            )
            rows = _rows(case.region, SEED + 2 * list(CASES).index(name) + forward)
            self._oracles[name, forward] = rows, _oracle(
                self._directory(case.grid), source, target, case.grid, rows, case.epoch
            )
        return self._oracles[name, forward]

    def _device(self):
        try:
            import cupy as cp
        except ImportError as error:
            self.skipTest(f"UNTESTED: {error}")
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"UNTESTED: CUDA device is unavailable: {error}")
        return cp

    def _check(self, name: str, device: bool) -> None:
        cp = self._device() if device else None
        case = CASES[name]
        directory = self._directory(case.grid)
        for forward in (True, False):
            source, target = (
                (case.vertical, case.ellipsoidal) if forward else (case.ellipsoidal, case.vertical)
            )
            with self.subTest(source=source, target=target):
                rows, expected = self._expected(name, forward)
                with Transformer.from_crs(
                    source, target, resource_directory=directory, epoch=case.epoch
                ) as transformer:
                    arrays = (rows.longitude, rows.latitude, rows.height)
                    validity = rows.validity
                    if device:
                        arrays = tuple(cp.asarray(array) for array in arrays)
                        validity = cp.asarray(validity)
                    result = transformer.transform(
                        *arrays, validity=validity, return_status=True, return_failures=True
                    )
                if device:
                    result = tuple(cp.asnumpy(value) for value in result)
                self._assert_rows(rows, expected, result)

    def _assert_rows(self, rows: Rows, expected: Expected, result) -> None:
        *coordinates, status, failures = result
        status_differs = np.nonzero(status != expected.status)[0]
        failure_differs = np.nonzero(failures != expected.failures)[0]
        for label, differs, actual, wanted in (
            ("status", status_differs, status, expected.status),
            ("failure cause", failure_differs, failures, expected.failures),
        ):
            self.assertEqual(
                differs.size,
                0,
                f"{differs.size} rows differ in {label} from PROJ, first "
                + ", ".join(
                    f"({rows.longitude[row]!r}, {rows.latitude[row]!r}, {rows.height[row]!r}):"
                    f" {actual[row]} != {wanted[row]}"
                    for row in differs[:5]
                ),
            )
        ok = expected.status == RowStatus.OK
        self.assertGreater(ok.sum(), 0, "no row transformed")
        for axis, (actual, wanted) in enumerate(zip(coordinates, expected.coordinates)):
            self.assertTrue(np.isnan(actual[~ok]).all(), f"axis {axis}: a failed row is not NaN")
            scale = 1.0 if axis == 2 else METRES_PER_DEGREE
            error = np.abs(actual[ok] - wanted[ok]) * scale
            worst = int(np.argmax(error))
            self.assertLessEqual(
                error[worst],
                MAXIMUM_ERROR_METRES,
                f"axis {axis}: {error[worst]} m at row {np.nonzero(ok)[0][worst]}",
            )

    def test_egm96_host(self):
        self._check("egm96", device=False)

    def test_egm96_device(self):
        self._check("egm96", device=True)

    def test_egm2008_host(self):
        self._check("egm2008", device=False)

    def test_egm2008_device(self):
        self._check("egm2008", device=True)

    def test_geoid18_nad83_2011_host(self):
        self._check("geoid18_nad83_2011", device=False)

    def test_geoid18_nad83_2011_device(self):
        self._check("geoid18_nad83_2011", device=True)

    def test_geoid18_wgs84_g2139_host(self):
        self._check("geoid18_wgs84_g2139", device=False)

    def test_geoid18_wgs84_g2139_device(self):
        self._check("geoid18_wgs84_g2139", device=True)


if __name__ == "__main__":
    unittest.main()
