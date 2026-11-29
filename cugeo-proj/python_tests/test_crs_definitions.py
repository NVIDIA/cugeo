# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CRS definitions that PROJ reads only through ``proj_create_crs_to_crs``:
coordinate metadata, whose epoch applies to every row, and PROJ strings
without ``+type=crs``. The runtime PROJ and pyproj grade every result."""

import ctypes as ct
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import cugeo.proj
from cugeo.proj import Resolution, RowStatus, Transformer
from runtime_proj import runtime_proj
from test_error_classes import _owned, _proj_context_without_grids

MAXIMUM_ERROR_METRES = 1e-6
METRES_PER_DEGREE = 6_378_137.0 * np.pi / 180.0

# Latitude, longitude and ellipsoidal height rows on several plates.
LATITUDE = np.array([49.0, -33.9, 60.0, 0.0, 35.7, -77.8])
LONGITUDE = np.array([2.0, 151.2, -120.0, 0.0, 139.7, 166.7])
HEIGHT = np.array([100.0, 30.0, 0.0, -20.0, 4000.0, 50.0])

# Pairs whose time-dependent Helmert operation PROJ evaluates at a definition's
# coordinate epoch, with the epoch on the source, on the target, and on a CRS
# named rather than coded, and the number of ordinates of their rows.
EPOCH_PAIRS = (
    ("EPSG:9989@2020.0", "EPSG:7912", 3),
    ("EPSG:7912@2020.0", "EPSG:9989", 3),
    ("ITRF2014@2025.0", "EPSG:9990", 2),
    ("EPSG:9989", "EPSG:7912@2020.0", 3),
)


def _pyproj():
    try:
        import pyproj
    except ImportError as error:
        raise unittest.SkipTest(f"UNTESTED: pyproj is unavailable: {error}")
    return pyproj


def _without_epoch(definition: str) -> tuple[str, float | None]:
    crs, _, epoch = definition.partition("@")
    return crs, float(epoch) if epoch else None


def _proj_native(source: str, target: str, dimensions: int) -> list[np.ndarray]:
    """The runtime PROJ's ``proj_create_crs_to_crs`` answer in each CRS's own
    axis order, for rows without a time, so that PROJ applies the definitions'
    coordinate epoch. ``proj_normalize_for_visualization`` drops that epoch, so
    this oracle swaps axes itself."""

    proj = runtime_proj()
    context = proj.proj_context_create()
    if not context:
        raise AssertionError("PROJ context")
    operation = None
    try:
        proj.proj_log_level(context, 0)
        operation = proj.proj_create_crs_to_crs(
            context, source.encode(), target.encode(), None
        )
        if not operation:
            raise AssertionError(f"PROJ cannot transform {source} to {target}")
        values = [LATITUDE.copy(), LONGITUDE.copy(), HEIGHT.copy()][:dimensions]
        stride = ct.sizeof(ct.c_double)
        buffers = [(value.ctypes.data, stride, value.size) for value in values]
        buffers += [(None, 0, 0)] * (4 - len(buffers))
        forward = 1
        proj.proj_trans_generic(operation, forward, *[item for entry in buffers for item in entry])
        return values
    finally:
        if operation:
            proj.proj_destroy(operation)
        proj.proj_context_destroy(context)


def _pyproj_native(source: str, target: str, dimensions: int) -> list[np.ndarray]:
    """pyproj's answer with the coordinate epoch as every row's time. pyproj
    refuses coordinate metadata as a CRS, so it takes the CRS before ``@``."""

    pyproj = _pyproj()
    (source_crs, source_epoch), (target_crs, target_epoch) = map(
        _without_epoch, (source, target)
    )
    epoch = source_epoch if source_epoch is not None else target_epoch
    transformer = pyproj.Transformer.from_crs(source_crs, target_crs)
    height = HEIGHT if dimensions == 3 else np.zeros_like(HEIGHT)
    out = transformer.transform(
        LATITUDE, LONGITUDE, height, np.full(LATITUDE.size, epoch)
    )
    return [np.asarray(value) for value in out[:dimensions]]


def _error_metres(actual: list[np.ndarray], expected: list[np.ndarray]) -> float:
    horizontal = np.maximum(
        np.abs(actual[0] - expected[0]), np.abs(actual[1] - expected[1])
    ) * METRES_PER_DEGREE
    if len(actual) == 3:
        return float(np.maximum(horizontal, np.abs(actual[2] - expected[2])).max())
    return float(horizontal.max())


class _EpochExecution:
    """Execution of definition epochs, graded per delivery mode."""

    def _array(self, value: np.ndarray):
        return value

    def _host(self, value):
        return np.asarray(value)

    def _rows(self, transformer: Transformer, dimensions: int, always_xy: bool):
        native = [LATITUDE, LONGITUDE, HEIGHT][:dimensions]
        rows = [native[1], native[0], *native[2:]] if always_xy else native
        *values, status = transformer.transform(
            *map(self._array, rows), return_status=True
        )
        values = [self._host(value) for value in values]
        if always_xy:
            values[0], values[1] = values[1], values[0]
        return values, self._host(status)

    def _grade(self, source, target, values, status):
        dimensions = len(values)
        self.assertTrue((status == RowStatus.OK).all())
        proj = _proj_native(source, target, dimensions)
        self.assertLessEqual(_error_metres(values, proj), MAXIMUM_ERROR_METRES)
        pyproj = _pyproj()
        self.assertLessEqual(
            _error_metres(values, _pyproj_native(source, target, dimensions)),
            MAXIMUM_ERROR_METRES,
            f"pyproj {pyproj.__version__} with PROJ {pyproj.proj_version_str}",
        )

    def _run(self, source, target, dimensions, always_xy=True, **options):
        with Transformer.from_crs(source, target, always_xy=always_xy, **options) as transformer:
            values, status = self._rows(transformer, dimensions, always_xy)
        self._grade(source, target, values, status)

    def test_a_definition_epoch_applies_to_every_row_as_proj_applies_it(self):
        for source, target, dimensions in EPOCH_PAIRS:
            for always_xy in (True, False):
                with self.subTest(source=source, target=target, always_xy=always_xy):
                    self._run(source, target, dimensions, always_xy)

    def test_the_grade_depends_on_the_definition_epoch(self):
        """A resolution that dropped the epoch would fail the grade, because
        the oracle moves by more than the contract between epochs."""

        moved = _proj_native("EPSG:9989@2010.0", "EPSG:7912", 3)
        at_2020 = _proj_native("EPSG:9989@2020.0", "EPSG:7912", 3)
        self.assertGreater(_error_metres(moved, at_2020), 1e-3)
        self._run("EPSG:9989@2010.0", "EPSG:7912", 3)

    def test_a_record_reproduces_the_definition_epoch(self):
        source, target, dimensions = EPOCH_PAIRS[0]
        with Resolution.resolve(source, target) as resolution:
            record = resolution.record()
        with Transformer.from_record(record) as transformer:
            values, status = self._rows(transformer, dimensions, True)
        self._grade(source, target, values, status)

    def test_the_definition_epoch_restated_is_accepted(self):
        self._run("EPSG:9989@2020.0", "EPSG:7912", 3, epoch=2020.0)
        self._run("EPSG:9989@2020.0", "EPSG:7912@2020.0", 3)


class TestCoordinateEpochDefinitions(_EpochExecution, unittest.TestCase):
    """NumPy rows, which run the host path."""

    def test_an_epoch_option_that_differs_from_the_definition_is_invalid(self):
        for options in ({"epoch": 2021.0}, {"reference_epoch": True}):
            for source, target in (
                ("EPSG:9989@2020.0", "EPSG:7912"),
                ("EPSG:9989", "EPSG:7912@2020.0"),
            ):
                with self.subTest(source=source, target=target, **options):
                    with self.assertRaises(cugeo.proj.InvalidArgumentError):
                        Transformer.from_crs(source, target, **options)

    def test_two_different_definition_epochs_are_unsupported(self):
        """PROJ reads a pair with two epochs as a point motion between them."""

        with self.assertRaises(cugeo.proj.UnsupportedError):
            Transformer.from_crs("EPSG:9989@2020.0", "EPSG:7912@2010.0")


def _proj_projjson(source: str, target: str) -> tuple[dict, dict]:
    """The runtime PROJ's PROJJSON of the source and target CRS of its
    ``proj_create_crs_to_crs`` operation for a pair."""

    with _proj_context_without_grids() as (proj, context):
        pair = proj.proj_create_crs_to_crs(context, source.encode(), target.encode(), None)
        with _owned(proj, pair):
            if not pair:
                raise AssertionError(f"PROJ cannot pair {source} with {target}")
            ends = proj.proj_get_source_crs(context, pair), proj.proj_get_target_crs(context, pair)
            with _owned(proj, *ends):
                return tuple(json.loads(proj.proj_as_projjson(context, crs, None)) for crs in ends)


_LOAD_RECORD = """
import json, sys
import cugeo.proj
record, directory = json.loads(sys.stdin.read())
try:
    cugeo.proj.Transformer.from_record(record, resource_directory=directory).close()
except cugeo.proj.CugeoProjError as error:
    print(json.dumps([type(error).__name__, str(error)]))
else:
    print(json.dumps(None))
"""


def _load_in_new_process(record: dict, directory: str):
    """Load a record in a new process, whose PROJ has read no resource file
    yet. Returns ``None``, or the class name and message of the refusal."""

    result = subprocess.run(
        [sys.executable, "-c", _LOAD_RECORD],
        input=json.dumps([record, directory]),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


class TestRecordedCrsDefinitions(unittest.TestCase):
    """A record keeps the CRS PROJ instantiates from each definition, and
    loading it fails when PROJ instantiates a different one."""

    def test_a_record_keeps_the_crs_proj_instantiates(self):
        for source, target, epoch in (
            ("EPSG:9989@2020.0", "EPSG:7912", 2020.0),
            ("+proj=longlat +datum=WGS84", "EPSG:32631", None),
        ):
            with self.subTest(source=source, target=target):
                with Resolution.resolve(source, target) as resolution:
                    record = resolution.record()
                expected = _proj_projjson(source, target)
                self.assertEqual(
                    record["source_crs"], {"projjson": expected[0], "coordinate_epoch": epoch}
                )
                self.assertEqual(
                    record["target_crs"], {"projjson": expected[1], "coordinate_epoch": None}
                )

    def test_a_record_refuses_a_resource_definition_proj_now_reads_differently(self):
        """PROJ reads an ``+init`` entry from the resource directory. After the
        entry changes its ellipsoid, the identity operation is the same, and
        only the instantiated CRS shows the change."""

        definition = "+init=review:entry"
        with tempfile.TemporaryDirectory() as directory:
            entry = pathlib.Path(directory) / "review"
            entry.write_text("<entry> +proj=longlat +ellps=WGS84 <>\n")
            with Transformer.from_crs(
                definition, definition, resource_directory=directory
            ) as transformer:
                record = transformer.to_record()
            self.assertIsNone(_load_in_new_process(record, directory))
            entry.write_text("<entry> +proj=longlat +ellps=GRS80 <>\n")
            refusal = _load_in_new_process(record, directory)
        self.assertIsNotNone(refusal, "the record loaded after its CRS changed")
        name, message = refusal
        self.assertEqual(name, cugeo.proj.UnsupportedError.__name__)
        self.assertIn("source_crs (OperationSemantics)", message)
        self.assertIn("target_crs (OperationSemantics)", message)

    def test_a_record_loads_when_only_crs_metadata_differs(self):
        """PROJ holds a CRS equivalent when only its metadata differs: its name,
        remarks or datum-ensemble accuracy text. A changed axis order is not
        metadata."""

        with Transformer.from_crs("EPSG:4326", "EPSG:32631") as transformer:
            record = transformer.to_record()
            expected = transformer.transform([3.0, -1.5], [50.0, 45.25])

        def ensemble(projjson):
            return (projjson.get("base_crs") or projjson)["datum_ensemble"]

        metadata = {
            "remarks": lambda crs: crs.__setitem__("remarks", "Altered remarks."),
            "name": lambda crs: crs.__setitem__("name", "Renamed CRS"),
            "ensemble accuracy": lambda crs: ensemble(crs).__setitem__("accuracy", "1.0"),
        }
        for alteration, alter in metadata.items():
            with self.subTest(alteration=alteration):
                changed = json.loads(json.dumps(record))
                for end in ("source_crs", "target_crs"):
                    alter(changed[end]["projjson"])
                self.assertNotEqual(changed, record)
                with Transformer.from_record(changed) as loaded:
                    actual = loaded.transform([3.0, -1.5], [50.0, 45.25])
                for values, reference in zip(actual, expected, strict=True):
                    np.testing.assert_array_equal(values, reference)

        changed = json.loads(json.dumps(record))
        changed["source_crs"]["projjson"]["coordinate_system"]["axis"].reverse()
        with self.assertRaises(cugeo.proj.UnsupportedError) as refusal:
            Transformer.from_record(changed)
        self.assertIn("source_crs (OperationSemantics)", str(refusal.exception))
        self.assertNotIn("target_crs", str(refusal.exception))


class TestCoordinateEpochDefinitionsOnDevice(_EpochExecution, unittest.TestCase):
    """CuPy rows, which run the CUDA route."""

    def setUp(self):
        if not cugeo.proj.built_with_cuda():
            reason = "the library was built without the cuda feature"
            if os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") == "1":
                self.fail(f"CUDA validation is required: {reason}")
            self.skipTest(f"UNTESTED: {reason}")
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("UNTESTED: CuPy is unavailable")
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"UNTESTED: CUDA device is unavailable: {error}")
        self.cp = cp

    def _array(self, value: np.ndarray):
        return self.cp.asarray(value)

    def _host(self, value):
        return self.cp.asnumpy(value)


if __name__ == "__main__":
    unittest.main()
