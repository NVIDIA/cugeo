# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import ctypes as ct
import math
import pathlib
import tempfile
import unittest

import numpy as np

import cugeo.proj
from cugeo.proj._ffi.library import _check, _error, _lib
from cugeo.proj._ffi.structures import _CrsPlanOptions
from cugeo.proj import (
    GeocentricTransformer,
    HelmertTransformer,
    Resolution,
    RowFailure,
    RowStatus,
    Transformer,
)
from runtime_proj import grids_used, resource_context, runtime_proj

METRES_PER_DEGREE = 6_378_137.0 * math.pi / 180.0

FAILURE_OF_STATUS = {
    RowStatus.OK: RowFailure.NONE,
    RowStatus.NULL_INPUT: RowFailure.NONE,
    RowStatus.INVALID_INPUT: RowFailure.INVALID_INPUT,
    RowStatus.OUT_OF_DOMAIN: RowFailure.OUTSIDE_OPERATION_DOMAIN,
    RowStatus.NUMERICAL_FAILURE: RowFailure.NUMERICAL,
}


@contextlib.contextmanager
def _proj_context_without_grids(directory: str | None = None):
    """A runtime PROJ context with its default database and no network, whose
    grid search is confined to ``directory``, or to an empty directory when it
    is ``None``, as operation resolution reads PROJ."""

    with tempfile.TemporaryDirectory() as empty:
        with resource_context(empty if directory is None else directory) as context:
            yield runtime_proj(), context


@contextlib.contextmanager
def _owned(proj, *handles):
    try:
        yield handles
    finally:
        for handle in handles:
            if handle:
                proj.proj_destroy(handle)


def _proj_offer(source: str, target: str) -> str:
    """What the runtime PROJ offers for a pair, in the terms of operation
    resolution's contract (``src/resolution/select.rs``): ``"one usable"`` or
    ``"several usable"`` non-ballpark operations whose grids are present,
    ``"missing grids"`` when PROJ's first non-ballpark operation needs absent
    grids, and ``"no usable operation"`` otherwise. PROJ chooses per point
    among several usable operations."""

    partial_intersection, grids_ignored, allow_ballpark = 1, 2, 1
    with _proj_context_without_grids() as (proj, context):
        pair = proj.proj_create_crs_to_crs(context, source.encode(), target.encode(), None)
        with _owned(proj, pair):
            if not pair:
                raise AssertionError(f"PROJ cannot pair {source} with {target}")
            ends = proj.proj_get_source_crs(context, pair), proj.proj_get_target_crs(context, pair)
            with _owned(proj, *ends):
                factory = proj.proj_create_operation_factory_context(context, None)
                if not factory:
                    raise AssertionError("PROJ operation factory")
                try:
                    proj.proj_operation_factory_context_set_spatial_criterion(
                        context, factory, partial_intersection
                    )
                    proj.proj_operation_factory_context_set_grid_availability_use(
                        context, factory, grids_ignored
                    )
                    proj.proj_operation_factory_context_set_allow_ballpark_transformations(
                        context, factory, allow_ballpark
                    )
                    operations = proj.proj_create_operations(context, *ends, factory)
                finally:
                    proj.proj_operation_factory_context_destroy(factory)
        if not operations:
            raise AssertionError(f"PROJ enumerates no operations for {source} to {target}")
        exact = []
        try:
            for index in range(proj.proj_list_get_count(operations)):
                operation = proj.proj_list_get(context, operations, index)
                with _owned(proj, operation):
                    if proj.proj_coordoperation_has_ballpark_transformation(context, operation):
                        continue
                    exact.append(
                        (
                            proj.proj_coordoperation_is_instantiable(context, operation) == 1,
                            proj.proj_coordoperation_get_grid_used_count(context, operation) > 0,
                        )
                    )
        finally:
            proj.proj_list_destroy(operations)
    usable = sum(instantiable for instantiable, _ in exact)
    if usable:
        return "one usable" if usable == 1 else "several usable"
    if exact and exact[0][1]:
        return "missing grids"
    return "no usable operation"


PJ_TYPE_GEOGRAPHIC_2D_CRS, PJ_TYPE_GEOGRAPHIC_3D_CRS = 12, 13
PJ_TYPE_COMPOUND_CRS = 16
EARTH_RADIUS_METRES = 6_378_137.0


def _proj_dimensions(source: str, target: str) -> tuple[int, int]:
    """Axis counts of the CRSs PROJ instantiates from both definitions,
    including coordinate metadata, compound CRSs and untyped PROJ strings."""

    with _proj_context_without_grids() as (proj, context):
        proj.proj_cs_get_axis_count.argtypes = [ct.c_void_p, ct.c_void_p]
        proj.proj_cs_get_axis_count.restype = ct.c_int

        def count_axes(crs):
            if not crs:
                raise AssertionError("PROJ CRS has no axes")
            if proj.proj_get_type(crs) == PJ_TYPE_COMPOUND_CRS:
                count, index = 0, 0
                while component := proj.proj_crs_get_sub_crs(context, crs, index):
                    with _owned(proj, component):
                        count += count_axes(component)
                    index += 1
                if index < 2:
                    raise AssertionError("PROJ compound CRS has fewer than two components")
                return count
            with _owned(proj, proj.proj_crs_get_coordinate_system(context, crs)) as (system,):
                if not system:
                    raise AssertionError("PROJ CRS has no coordinate system")
                count = proj.proj_cs_get_axis_count(context, system)
                if count <= 0:
                    raise AssertionError("PROJ coordinate system has no known axes")
                return count

        pair = proj.proj_create_crs_to_crs(context, source.encode(), target.encode(), None)
        with _owned(proj, pair):
            if not pair:
                raise AssertionError(f"PROJ cannot pair {source} with {target}")
            ends = proj.proj_get_source_crs(context, pair), proj.proj_get_target_crs(context, pair)
            with _owned(proj, *ends):
                return count_axes(ends[0]), count_axes(ends[1])


def _horizontal_axes(proj, context, crs) -> tuple[bool, bool, float]:
    """Whether the first axis of a CRS, or of its first component, points north,
    and the metres per unit of its horizontal axes: the equatorial metres per
    angular unit of a geographic CRS."""

    with _owned(proj, proj.proj_crs_get_sub_crs(context, crs, 0)) as (component,):
        horizontal = component or crs
        with _owned(proj, proj.proj_crs_get_coordinate_system(context, horizontal)) as (system,):
            direction, factor = ct.c_char_p(), ct.c_double()
            names = [None, None]
            unit = [None, None, None]
            found = proj.proj_cs_get_axis_info(
                context, system, 0, *names, ct.byref(direction), ct.byref(factor), *unit
            )
            if not found:
                raise AssertionError("PROJ axis")
            geographic = proj.proj_get_type(horizontal) in (
                PJ_TYPE_GEOGRAPHIC_2D_CRS,
                PJ_TYPE_GEOGRAPHIC_3D_CRS,
            )
    metres = factor.value * (EARTH_RADIUS_METRES if geographic else 1.0)
    return direction.value.decode().lower() == "north", geographic, metres


def _proj_xy(
    source: str, target: str
) -> tuple[tuple[float, float], tuple[float, float], float]:
    """A point near 3°E 50°N in the source CRS's units, longitude or easting
    first; the runtime PROJ's ``proj_create_crs_to_crs`` answer for it,
    longitude or easting first; and the target's metres per unit. PROJ runs in
    each CRS's own axis order with no row time, so it applies a definition's
    coordinate epoch, which ``proj_normalize_for_visualization`` drops."""

    with _proj_context_without_grids() as (proj, context):
        pair = proj.proj_create_crs_to_crs(context, source.encode(), target.encode(), None)
        with _owned(proj, pair):
            if not pair:
                raise AssertionError(f"PROJ cannot pair {source} with {target}")
            ends = proj.proj_get_source_crs(context, pair), proj.proj_get_target_crs(context, pair)
            with _owned(proj, *ends):
                source_north_first, geographic, _ = _horizontal_axes(proj, context, ends[0])
                target_north_first, _, metres_per_unit = _horizontal_axes(proj, context, ends[1])
            point = (3.0, 50.0) if geographic else (500000.0, 5538630.7)
            native = point[::-1] if source_north_first else point
            first, second = ct.c_double(native[0]), ct.c_double(native[1])
            stride, forward = ct.sizeof(ct.c_double), 1
            proj.proj_trans_generic(
                pair,
                forward,
                ct.addressof(first),
                stride,
                1,
                ct.addressof(second),
                stride,
                1,
                None,
                0,
                0,
                None,
                0,
                0,
            )
    answer = (first.value, second.value)
    return point, answer[::-1] if target_north_first else answer, metres_per_unit


def _proj_pairs_crs(definition: str) -> bool:
    """Whether the runtime PROJ's proj_create_crs_to_crs pairs ``definition``
    with EPSG:4326 in both directions."""

    proj = runtime_proj()
    context = proj.proj_context_create()
    if not context:
        raise AssertionError("PROJ context")
    try:
        proj.proj_log_level(context, 0)
        operations = [
            proj.proj_create_crs_to_crs(context, source.encode(), target.encode(), None)
            for source, target in ((definition, "EPSG:4326"), ("EPSG:4326", definition))
        ]
        for operation in operations:
            if operation:
                proj.proj_destroy(operation)
        return all(operations)
    finally:
        proj.proj_context_destroy(context)


def _proj_absent_grids(source: str, target: str, directory: str) -> list[tuple[str, list[str]]]:
    """The runtime PROJ's non-ballpark operations from ``source`` to ``target``
    in PROJ's order, each with the grids it uses that PROJ cannot find when
    its grid search is confined to ``directory`` and the network is off.

    The list ranks operations regardless of grid availability and keeps the
    operations that partially intersect the CRS areas, as
    ``proj_create_crs_to_crs`` does."""

    proj = runtime_proj()
    with resource_context(directory) as context:
        handles, factory, operations = [], None, None
        try:
            crs = [proj.proj_create(context, definition.encode()) for definition in (source, target)]
            handles.extend(handle for handle in crs if handle)
            if not all(crs):
                raise AssertionError(f"PROJ cannot create {source} or {target}")
            factory = proj.proj_create_operation_factory_context(context, None)
            if not factory:
                raise AssertionError("PROJ operation factory")
            partial_intersection, availability_ignored = 1, 2
            proj.proj_operation_factory_context_set_spatial_criterion(
                context, factory, partial_intersection
            )
            proj.proj_operation_factory_context_set_grid_availability_use(
                context, factory, availability_ignored
            )
            proj.proj_operation_factory_context_set_allow_ballpark_transformations(
                context, factory, 0
            )
            operations = proj.proj_create_operations(context, *crs, factory)
            if not operations:
                raise AssertionError(f"PROJ cannot list operations from {source} to {target}")
            result = []
            for index in range(proj.proj_list_get_count(operations)):
                operation = proj.proj_list_get(context, operations, index)
                if not operation:
                    raise AssertionError(f"PROJ operation {index}")
                handles.append(operation)
                absent = [
                    name for name, available in grids_used(context, operation) if not available
                ]
                result.append(((proj.proj_get_name(operation) or b"").decode(), absent))
            return result
        finally:
            if operations:
                proj.proj_list_destroy(operations)
            if factory:
                proj.proj_operation_factory_context_destroy(factory)
            for handle in handles:
                proj.proj_destroy(handle)


def _proj_transform(source: str, target: str, x: float, y: float) -> tuple[float, float]:
    """The runtime PROJ's proj_create_crs_to_crs answer for one longitude- or
    easting-first point."""

    proj = runtime_proj()
    context = proj.proj_context_create()
    if not context:
        raise AssertionError("PROJ context")
    operation = normalized = None
    try:
        proj.proj_log_level(context, 0)
        operation = proj.proj_create_crs_to_crs(
            context, source.encode(), target.encode(), None
        )
        if operation:
            normalized = proj.proj_normalize_for_visualization(context, operation)
        if not normalized:
            raise AssertionError(f"PROJ cannot transform {source} to {target}")
        x_value, y_value = ct.c_double(x), ct.c_double(y)
        stride = ct.sizeof(ct.c_double)
        forward = 1
        proj.proj_trans_generic(
            normalized,
            forward,
            ct.addressof(x_value),
            stride,
            1,
            ct.addressof(y_value),
            stride,
            1,
            None,
            0,
            0,
            None,
            0,
            0,
        )
        return x_value.value, y_value.value
    finally:
        for handle in (normalized, operation):
            if handle:
                proj.proj_destroy(handle)
        proj.proj_context_destroy(context)


class _CrsPlan:
    def __init__(self, handle: ct.c_void_p):
        self._handle = handle

    def close(self) -> None:
        _lib().cugeo_proj_plan_release(self._handle)


def _plan_create_crs(source: str, target: str) -> _CrsPlan:
    """A two-dimensional, longitude-first ``cugeo_proj_plan_create_crs`` plan,
    which reads both definitions with ``proj_create_crs_to_crs``."""

    options = _CrsPlanOptions(
        ct.sizeof(_CrsPlanOptions), source.encode(), target.encode(), 2, 1, 0, 0, 0
    )
    plan, error = ct.c_void_p(), _error()
    _check(
        _lib().cugeo_proj_plan_create_crs(ct.byref(options), 0, 0, None,  ct.byref(plan), ct.byref(error)),
        error,
    )
    return _CrsPlan(plan)


def _typed_constructors(definition):
    """Every typed-transformer constructor call with ``definition`` on one side
    of a registered pair."""

    return {
        "geocentric source": lambda: GeocentricTransformer(definition, 4978),
        "geocentric target": lambda: GeocentricTransformer(4979, definition),
        "helmert source": lambda: HelmertTransformer.from_crs(definition, 7912),
        "helmert target": lambda: HelmertTransformer.from_crs(7911, definition),
    }


class TestErrorClasses(unittest.TestCase):
    INVALID_DEFINITIONS = (
        "EPSG:999999",
        "EPSG:abc",
        "not a CRS",
        "urn:ogc:def:coordinateOperation:EPSG::1173",
    )
    # Compound, coordinate-epoch and URN spellings and an untyped PROJ string.
    ACCEPTED_DEFINITIONS = (
        "EPSG:4326+5773",
        "EPSG:32631+5773",
        "EPSG:9989@2020.0",
        "EPSG:7912@2020.0",
        "ITRF2014@2025.0",
        "urn:ogc:def:crs,crs:EPSG::4326,crs:EPSG::5773",
        "+proj=longlat +datum=WGS84",
    )

    def test_definitions_proj_cannot_pair_are_invalid_crs(self):
        for definition in self.INVALID_DEFINITIONS:
            with self.subTest(definition=definition):
                self.assertFalse(_proj_pairs_crs(definition))
                with self.assertRaises(cugeo.proj.InvalidCrsError):
                    Transformer.from_crs(definition, "EPSG:32631")
                with self.assertRaises(cugeo.proj.InvalidCrsError):
                    Transformer.from_crs("EPSG:4326", definition)
                with self.assertRaises(cugeo.proj.InvalidCrsError):
                    Resolution.resolve(definition, "EPSG:4326")
        with self.assertRaises(cugeo.proj.InvalidCrsError):
            Transformer.from_crs(999999, 32631)

    def test_typed_transformers_refuse_definitions_proj_cannot_pair_as_invalid_crs(self):
        for definition in (*self.INVALID_DEFINITIONS, 999999):
            spelled = f"EPSG:{definition}" if isinstance(definition, int) else definition
            self.assertFalse(_proj_pairs_crs(spelled))
            for constructor, construct in _typed_constructors(definition).items():
                with self.subTest(definition=definition, constructor=constructor):
                    with self.assertRaises(cugeo.proj.InvalidCrsError):
                        construct()

    def test_a_valid_pair_without_an_implementation_is_unsupported(self):
        self.assertTrue(_proj_pairs_crs("EPSG:4978"))
        with self.assertRaises(cugeo.proj.UnsupportedError):
            Transformer.from_crs(4326, 4978)
        self.assertTrue(_proj_pairs_crs("EPSG:4269"))
        for constructor, construct in _typed_constructors(4269).items():
            with self.subTest(constructor=constructor):
                with self.assertRaises(cugeo.proj.UnsupportedError):
                    construct()

    # include/cugeo/proj/resolution.h requires equal source and target ordinate
    # counts, two or three, for host-route execution.
    ROUTES_WITHOUT_EXECUTOR = frozenset(
        {
            ("EPSG:4326", "EPSG:4326+5773"),
            ("EPSG:4326", "EPSG:32631+5773"),
            ("EPSG:4326+5773", "EPSG:32631"),
            ("urn:ogc:def:crs,crs:EPSG::4326,crs:EPSG::5773", "EPSG:32631"),
            ("EPSG:4326", "urn:ogc:def:crs,crs:EPSG::4326,crs:EPSG::5773"),
            ("EPSG:4326", "EPSG:9989@2020.0"),
            ("EPSG:4326", "EPSG:7912@2020.0"),
            ("EPSG:9989@2020.0", "EPSG:32631"),
            ("EPSG:7912@2020.0", "EPSG:32631"),
            ("EPSG:32631+5773", "EPSG:32631"),
        }
    )

    def test_definitions_proj_accepts_get_the_outcome_proj_offers(self):
        """A definition PROJ pairs is never invalid. Its pair runs, graded
        against the runtime PROJ, where PROJ offers one usable operation and an
        executor serves the route; otherwise it is refused with the class of
        the capability that is missing. Where PROJ offers several usable
        operations, it chooses per point, and the pair is refused when an
        operation it picks for some row uses a grid or the operations take
        different coordinate epochs."""

        pairs = {
            pair
            for definition in self.ACCEPTED_DEFINITIONS
            for pair in ((definition, "EPSG:32631"), ("EPSG:4326", definition))
        }
        dimensions = {pair: _proj_dimensions(*pair) for pair in pairs}
        self.assertEqual(
            self.ROUTES_WITHOUT_EXECUTOR,
            {pair for pair, (source, target) in dimensions.items() if source != target},
        )
        executed = set()
        for source, target in sorted(pairs):
            self.assertTrue(_proj_pairs_crs(source) and _proj_pairs_crs(target))
            offer = _proj_offer(source, target)
            with self.subTest(source=source, target=target, offer=offer):
                if offer == "no usable operation" or (
                    offer in ("one usable", "several usable")
                    and (source, target) in self.ROUTES_WITHOUT_EXECUTOR
                ):
                    with self.assertRaises(cugeo.proj.UnsupportedError):
                        Transformer.from_crs(source, target)
                    continue
                if offer == "missing grids":
                    with self.assertRaises(cugeo.proj.MissingResourceError):
                        Transformer.from_crs(source, target)
                    continue
                try:
                    transformer = Transformer.from_crs(source, target)
                except cugeo.proj.UnsupportedError:
                    if offer == "several usable":
                        continue
                    raise
                point, expected, metres_per_unit = _proj_xy(source, target)
                with transformer:
                    out_x, out_y, status = transformer.transform(
                        np.array([point[0]]), np.array([point[1]]), return_status=True
                    )
                self.assertEqual(RowStatus(status[0]), RowStatus.OK)
                error = math.hypot(out_x[0] - expected[0], out_y[0] - expected[1])
                self.assertLessEqual(error * metres_per_unit, 1e-6)
                executed.add((source, target))
        self.assertTrue(executed)

    def test_typed_transformers_refuse_definitions_proj_accepts_as_unsupported(self):
        for definition in self.ACCEPTED_DEFINITIONS:
            self.assertTrue(_proj_pairs_crs(definition))
            for constructor, construct in _typed_constructors(definition).items():
                with self.subTest(definition=definition, constructor=constructor):
                    with self.assertRaises(cugeo.proj.UnsupportedError):
                        construct()

    # Pairs with a PROJ string without +type=crs, a longitude- or easting-first
    # point in the source CRS, and the metres per unit of the target's axes.
    UNTYPED_PAIRS = (
        ("+proj=longlat +datum=WGS84", "EPSG:32631", (3.0, 50.0), 1.0),
        ("EPSG:32631", "+proj=longlat +datum=WGS84", (500000.0, 5538630.7), METRES_PER_DEGREE),
        ("EPSG:4326", "+proj=utm +zone=31 +datum=WGS84", (3.0, 50.0), 1.0),
    )

    def test_untyped_proj_strings_have_the_crs_plan_constructors_outcome(self):
        for source, target, (x, y), metres_per_unit in self.UNTYPED_PAIRS:
            with self.subTest(source=source, target=target):
                self.assertTrue(_proj_pairs_crs(source) and _proj_pairs_crs(target))
                outcomes = []
                for construct in (_plan_create_crs, Transformer.from_crs):
                    try:
                        construct(source, target).close()
                    except cugeo.proj.CugeoProjError as error:
                        outcomes.append(type(error))
                    else:
                        outcomes.append(None)
                self.assertEqual(outcomes[1], outcomes[0])
                self.assertIsNone(outcomes[0])
                with Transformer.from_crs(source, target) as transformer:
                    out_x, out_y, status = transformer.transform(
                        np.array([x]), np.array([y]), return_status=True
                    )
                self.assertEqual(RowStatus(status[0]), RowStatus.OK)
                expected = _proj_transform(source, target, x, y)
                error = math.hypot(out_x[0] - expected[0], out_y[0] - expected[1])
                self.assertLessEqual(error * metres_per_unit, 1e-6)

    def test_a_grid_deleted_after_resolution_is_a_missing_resource(self):
        from test_cuda_route import _write_grid

        with tempfile.TemporaryDirectory() as directory:
            grid = pathlib.Path(directory) / "us_nga_egm96_15.tif"
            _write_grid(grid)
            with Resolution.resolve(
                "EPSG:4326+5773", "EPSG:4979", resource_directory=directory
            ) as resolution:
                grid.unlink()
                with self.assertRaisesRegex(cugeo.proj.MissingResourceError, "us_nga_egm96_15"):
                    resolution.record()
                with self.assertRaisesRegex(cugeo.proj.MissingResourceError, "us_nga_egm96_15"):
                    Transformer.from_resolution(resolution)

    def test_an_absent_grid_is_a_missing_resource(self):
        from test_cuda_route import _write_grid

        source, target = "EPSG:4326+5773", "EPSG:4979"
        with tempfile.TemporaryDirectory() as directory:
            operations = _proj_absent_grids(source, target, directory)
            if not operations:
                self.skipTest(
                    f"UNTESTED: the runtime PROJ lists no operation from {source} to {target}"
                )
            needless = [name for name, absent in operations if not absent]
            if needless:
                self.skipTest(
                    f"UNTESTED: the runtime PROJ runs {needless} from {source} to {target} "
                    "without an absent grid"
                )
            # Every operation PROJ lists needs a grid that an empty resource
            # directory lacks; the one PROJ ranks first is the one to name.
            grid = operations[0][1][0]
            for execution, options in (
                ("default", {}),
                ("resource directory", {"resource_directory": pathlib.Path(directory)}),
            ):
                for name, call in (
                    ("transformer", lambda: Transformer.from_crs(source, target, **options)),
                    ("resolution", lambda: Resolution.resolve(source, target, **options)),
                ):
                    with self.subTest(execution=execution, call=name):
                        with self.assertRaises(cugeo.proj.MissingResourceError) as raised:
                            call()
                        self.assertIn(grid, str(raised.exception))
            # Supplying the named grid lifts the refusal, so it names the resource
            # that is missing.
            _write_grid(pathlib.Path(directory) / grid)
            with Transformer.from_crs(source, target, resource_directory=directory):
                pass

    def test_new_classes_are_value_errors(self):
        for value in (
            cugeo.proj.InvalidCrsError,
            cugeo.proj.MissingResourceError,
            cugeo.proj.ProjVersionRequiredError,
        ):
            with self.subTest(value=value):
                self.assertTrue(issubclass(value, ValueError))
                self.assertTrue(issubclass(value, cugeo.proj.CugeoProjError))
                self.assertFalse(issubclass(value, cugeo.proj.UnsupportedError))


class TestTwoDimensionalFailures(unittest.TestCase):
    # Each case: source, target, x, y, and the rows outside a narrower bound
    # of cugeo-proj's own, whose cause is OUTSIDE_IMPLEMENTATION_LIMITS.
    CASES = (
        (
            4326,
            32631,
            [3.0, 3.0, math.nan, 3.0, 0.5, 179.0],
            [50.0, 50.0, 50.0, 89.9, 0.0, 0.0],
            (),
        ),
        (
            32631,
            4326,
            [500000.0, 500000.0, 500000.0, 500000.0, 400000.0, 600000.0],
            [5500000.0, 5500000.0, math.inf, 1.0e9, 0.0, 4000000.0],
            (),
        ),
        (
            4326,
            3857,
            [3.0, 3.0, math.nan, 3.0, -179.0, 10.0],
            [50.0, 50.0, 50.0, 89.0, 0.0, 86.0],
            (3, 5),
        ),
        (
            "EPSG:32631",
            "EPSG:3857",
            [500000.0, 500000.0, math.nan, 500000.0, 400000.0, 600000.0],
            [5500000.0, 5500000.0, 0.0, 1.0e9, 0.0, 4000000.0],
            (),
        ),
    )
    VALIDITY = [True, False, True, True, True, True]

    def test_host_causes_follow_row_status(self):
        for source, target, x, y, limits in self.CASES:
            with self.subTest(source=source, target=target):
                with Transformer.from_crs(source, target) as transformer:
                    out_x, out_y, status, failures = transformer.transform(
                        x, y, validity=self.VALIDITY, return_status=True, return_failures=True
                    )
                    plain = transformer.transform(
                        x, y, validity=self.VALIDITY, return_status=True
                    )
                self.assertEqual(
                    [RowFailure(value) for value in failures],
                    [
                        RowFailure.OUTSIDE_IMPLEMENTATION_LIMITS
                        if row in limits
                        else FAILURE_OF_STATUS[RowStatus(value)]
                        for row, value in enumerate(status)
                    ],
                )
                self.assertTrue(all(status[row] == RowStatus.OUT_OF_DOMAIN for row in limits))
                self.assertEqual(status[1], RowStatus.NULL_INPUT)
                self.assertEqual(failures[1], RowFailure.NONE)
                # Collecting causes leaves every output bit and status unchanged.
                np.testing.assert_array_equal(plain[0].view(np.uint64), out_x.view(np.uint64))
                np.testing.assert_array_equal(plain[1].view(np.uint64), out_y.view(np.uint64))
                np.testing.assert_array_equal(plain[2], status)

    def test_device_causes_match_host_causes(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("UNTESTED: CuPy is unavailable")
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"UNTESTED: CUDA device is unavailable: {error}")
        for source, target, x, y, _ in self.CASES:
            with self.subTest(source=source, target=target):
                with Transformer.from_crs(source, target) as transformer:
                    expected = transformer.transform(
                        x, y, validity=self.VALIDITY, return_status=True, return_failures=True
                    )
                    actual = transformer.transform_device(
                        cp.asarray(x),
                        cp.asarray(y),
                        validity=cp.asarray(self.VALIDITY),
                        return_status=True,
                        return_failures=True,
                    )
                    execution = transformer.enqueue_device(
                        cp.asarray(x),
                        cp.asarray(y),
                        validity=cp.asarray(self.VALIDITY),
                        return_failures=True,
                    )
                    try:
                        enqueued = cp.asnumpy(execution.failures())
                        collected = [cp.asnumpy(value) for value in execution.wait()]
                    finally:
                        execution.close()
                    execution = transformer.enqueue_device(
                        cp.asarray(x), cp.asarray(y), validity=cp.asarray(self.VALIDITY)
                    )
                    try:
                        omitted = [cp.asnumpy(value) for value in execution.wait()]
                        with self.assertRaises(ValueError):
                            execution.failures()
                    finally:
                        execution.close()
                np.testing.assert_array_equal(expected[2], cp.asnumpy(actual[2]))
                np.testing.assert_array_equal(expected[3], cp.asnumpy(actual[3]))
                np.testing.assert_array_equal(expected[2], collected[-1])
                np.testing.assert_array_equal(expected[3], enqueued)
                # Omitting causes leaves every output bit and status unchanged.
                for left, right in zip(collected, omitted, strict=True):
                    np.testing.assert_array_equal(
                        left.view(np.uint8), right.view(np.uint8)
                    )


if __name__ == "__main__":
    unittest.main()
