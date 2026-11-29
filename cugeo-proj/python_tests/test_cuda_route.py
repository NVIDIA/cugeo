# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pathlib
import struct
import tempfile
import unittest

import numpy as np

import cugeo.proj
from cugeo.proj import Resolution, RowFailure, RowStatus, Transformer

NODATA = -32768.0
MAXIMUM_ERROR_METRES = 1e-6
METRES_PER_DEGREE = 6_378_137.0 * np.pi / 180.0
WEST, NORTH, STEP, COLUMNS, ROWS = -2.0, 2.0, 1.0, 5, 5


def _value(longitude: float, latitude: float) -> float:
    if (longitude, latitude) == (1.0, -1.0) or (longitude == 2.0 and latitude <= -1.0):
        return NODATA
    return 10.0 + 0.5 * longitude + 0.25 * latitude + 0.01 * longitude * latitude


def _florida_value(longitude: float, latitude: float) -> float:
    if longitude in (-80.5, -80.25) and latitude in (26.25, 26.5):
        return NODATA
    return -28.0 + 0.4 * (longitude + 80.0) - 0.3 * (latitude - 26.0)


FLORIDA = (-82.0, 28.0, 0.25, 13, 13)


def _write_grid(
    path: pathlib.Path,
    grid: tuple[float, float, float, int, int] = (WEST, NORTH, STEP, COLUMNS, ROWS),
    value=_value,
    declared: bool = False,
) -> None:
    """Write a pixel-is-point EPSG:4326 vertical offset GeoTIFF with nodata.

    A declared grid is deflate-compressed and its one strip holds four
    samples, so its decoded footprint is declared, not stored.
    """

    west, north, step, columns, rows = grid
    samples = (
        bytes(16)
        if declared
        else np.asarray(
            [
                [value(west + column * step, north - row * step) for column in range(columns)]
                for row in range(rows)
            ],
            dtype="<f4",
        ).tobytes()
    )
    metadata = (
        b'<GDALMetadata><Item name="TYPE">VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL'
        b"</Item></GDALMetadata>\0"
    )
    nodata = b"-32768\0"
    keys = [1, 1, 0, 4, 1024, 0, 1, 2, 1025, 0, 1, 2, 2048, 0, 1, 4326, 2054, 0, 1, 9102]
    blobs = [
        struct.pack("<3d", step, step, 0.0),
        struct.pack("<6d", 0.0, 0.0, 0.0, west, north, 0.0),
        struct.pack(f"<{len(keys)}H", *keys),
        nodata,
        metadata,
        samples,
    ]
    entries = 16
    base = 8 + 2 + 12 * entries + 4
    offsets, extra = [], b""
    for blob in blobs:
        offsets.append(base + len(extra))
        extra += blob + b"\0" * (len(blob) % 2)
    scale, tie, key, nodata_at, metadata_at, samples_at = offsets
    table = [
        (256, 4, 1, columns),
        (257, 4, 1, rows),
        (258, 3, 1, 32),
        (259, 3, 1, 8 if declared else 1),
        (262, 3, 1, 1),
        (273, 4, 1, samples_at),
        (277, 3, 1, 1),
        (278, 4, 1, rows),
        (279, 4, 1, len(samples)),
        (284, 3, 1, 1),
        (339, 3, 1, 3),
        (33550, 12, 3, scale),
        (33922, 12, 6, tie),
        (34735, 3, len(keys), key),
        (42112, 2, len(metadata), metadata_at),
        (42113, 2, len(nodata), nodata_at),
    ]
    header = b"II*\0" + struct.pack("<IH", 8, entries)
    header += b"".join(struct.pack("<HHII", *entry) for entry in table)
    path.write_bytes(header + struct.pack("<I", 0) + extra)


PROBES = [
    (0.0, 0.0),
    (-2.0, 2.0),
    (2.0, 2.0),
    (0.25, -0.75),
    (1.5, -0.5),
    (0.5, -1.5),
    (1.0, -1.0),
    (-1.75, 1.25),
    (np.nextafter(2.0, 3.0), 0.0),
    (3.0, 0.0),
    (0.0, 95.0),
]


class TestCudaRoute(unittest.TestCase):
    def setUp(self):
        try:
            import cupy as cp
        except ImportError as error:
            self.skipTest(f"UNTESTED: {error}")
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"UNTESTED: CUDA device is unavailable: {error}")
        self.cp = cp
        self.directory = tempfile.TemporaryDirectory()
        _write_grid(pathlib.Path(self.directory.name) / "us_nga_egm96_15.tif")
        self.addCleanup(self.directory.cleanup)

    def _transformer(self, source: str, target: str, **options) -> Transformer:
        return Transformer.from_crs(
            source, target, resource_directory=self.directory.name, **options
        )

    def _rows(self, always_xy: bool) -> tuple[np.ndarray, ...]:
        longitude = np.asarray([probe[0] for probe in PROBES] + [0.0, 0.0])
        latitude = np.asarray([probe[1] for probe in PROBES] + [0.0, 0.0])
        height = np.linspace(-50.0, 50.0, longitude.size)
        height[-1] = np.inf
        first, second = (longitude, latitude) if always_xy else (latitude, longitude)
        validity = np.ones(longitude.size, dtype=bool)
        validity[-2] = False
        return first, second, height, validity

    def _assert_matches_host(self, transformer: Transformer, always_xy: bool) -> None:
        cp = self.cp
        x, y, z, validity = self._rows(always_xy)
        host = transformer.transform(
            x, y, z, validity=validity, return_status=True, return_failures=True
        )
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            inputs = [cp.asarray(value) for value in (x, y, z)]
        device = transformer.transform(
            *inputs,
            validity=cp.asarray(validity),
            return_status=True,
            return_failures=True,
            stream=stream,
        )
        device = [cp.asnumpy(value) for value in device]
        # Omitting causes leaves every output bit and status unchanged.
        for collected, omitted in zip(
            host[:4],
            transformer.transform(x, y, z, validity=validity, return_status=True),
            strict=True,
        ):
            np.testing.assert_array_equal(collected.view(np.uint8), omitted.view(np.uint8))
        np.testing.assert_array_equal(host[3], device[3])
        np.testing.assert_array_equal(host[4], device[4])
        transformed = host[3] == RowStatus.OK
        for axis, (expected, actual) in enumerate(zip(host[:3], device[:3])):
            np.testing.assert_array_equal(
                np.isnan(expected[~transformed]), np.isnan(actual[~transformed])
            )
            scale = 1.0 if axis == 2 else METRES_PER_DEGREE
            error = np.abs(actual[transformed] - expected[transformed]) * scale
            allowed = np.maximum(
                MAXIMUM_ERROR_METRES,
                16 * np.finfo(np.float64).eps * np.abs(expected[transformed]) * scale,
            )
            self.assertTrue(np.all(error <= allowed), f"axis {axis}: {error.max()} m")

    def test_device_rows_match_the_proj_host_path(self):
        for source, target in (
            ("EPSG:4326+5773", "EPSG:4979"),
            ("EPSG:4979", "EPSG:4326+5773"),
        ):
            for always_xy in (True, False):
                with self.subTest(source=source, always_xy=always_xy):
                    with self._transformer(
                        source, target, always_xy=always_xy
                    ) as transformer:
                        self.assertEqual(transformer.dimensions, 3)
                        self._assert_matches_host(transformer, always_xy)

    def test_rows_without_validity_match_rows_marked_valid(self):
        cp = self.cp
        x, y, z, _ = self._rows(True)
        with self._transformer("EPSG:4326+5773", "EPSG:4979") as transformer:
            for arrays in ((x, y, z), [cp.asarray(value) for value in (x, y, z)]):
                unmarked = transformer.transform(*arrays, return_status=True)
                marked = transformer.transform(
                    *arrays, validity=np.ones(x.size, dtype=bool), return_status=True
                )
                for left, right in zip(unmarked, marked):
                    np.testing.assert_array_equal(
                        cp.asnumpy(cp.asarray(left)), cp.asnumpy(cp.asarray(right))
                    )

    def test_failure_kinds_are_reported_per_row(self):
        cp = self.cp
        x, y, z, validity = self._rows(True)
        with self._transformer("EPSG:4326+5773", "EPSG:4979") as transformer:
            execution = transformer.enqueue_device(
                cp.asarray(x),
                cp.asarray(y),
                cp.asarray(z),
                validity=validity,
                return_failures=True,
            )
            status = cp.asnumpy(execution.wait()[3])
            failures = cp.asnumpy(execution.failures())
            execution.close()
        self.assertEqual(status[-2], RowStatus.NULL_INPUT)
        self.assertEqual(failures[-2], RowFailure.NONE)
        self.assertEqual(failures[-1], RowFailure.INVALID_INPUT)
        # PROJ has other operations for the pair, which cugeo-proj does not
        # prepare and PROJ's retry runs on a row the EGM96 route rejects: the
        # row outside the grid and the one beyond the pole are implementation
        # limits, their statuses unchanged.
        for probe in ((3.0, 0.0), (0.0, 95.0)):
            self.assertEqual(status[PROBES.index(probe)], RowStatus.OUT_OF_DOMAIN)
            self.assertEqual(
                failures[PROBES.index(probe)], RowFailure.OUTSIDE_IMPLEMENTATION_LIMITS
            )
        self.assertEqual(failures[PROBES.index((1.0, -1.0))], RowFailure.NUMERICAL)
        self.assertEqual(failures[PROBES.index((0.5, -1.5))], RowFailure.NONE)

    def test_explain_describes_the_prepared_route(self):
        with self._transformer("EPSG:4326+5773", "EPSG:4979") as transformer:
            explain = transformer.prepared_explain()
            self.assertIn("resolution", transformer.explain())
        self.assertEqual(explain["schema"], "cugeo.proj.route-prepared-explain.v1")
        self.assertTrue(explain["context_bound"])
        kinds = [step["kind"]["method"] for step in explain["route"]["steps"]]
        self.assertIn("vertical_grid_shift", kinds)
        self.assertEqual(explain["device_memory"]["grid_sample_bytes"], COLUMNS * ROWS * 4)
        self.assertEqual(explain["kernel_launches_per_enqueue"], len(kinds) + 3)

    def test_numeric_inputs_are_widened_and_records_verify_grids(self):
        cp = self.cp
        with self._transformer("EPSG:4326+5773", "EPSG:4979") as transformer:
            record = transformer.to_record()
            expected = transformer.transform([0.0], [0.0], [100.0])
        with Transformer.from_record(
            json.dumps(record), resource_directory=self.directory.name
        ) as loaded:
            out = loaded.transform_device(
                cp.asarray([0], dtype=cp.int16),
                cp.asarray([0.0], dtype=cp.float32),
                cp.asarray([100], dtype=cp.int32),
            )
        self.assertEqual(cp.asnumpy(out[2])[0], expected[2][0])
        with Transformer.from_record(
            json.dumps(record), resource_directory=self.directory.name
        ) as changed:
            grid = pathlib.Path(self.directory.name) / "us_nga_egm96_15.tif"
            grid.write_bytes(grid.read_bytes() + b"\0")
            with self.assertRaisesRegex(cugeo.proj.UnsupportedError, "the record requires"):
                changed.prepared_explain()

    def test_a_grid_footprint_beyond_host_memory_is_an_internal_error(self):
        grid = pathlib.Path(self.directory.name) / "us_nga_egm96_15.tif"
        valid = grid.read_bytes()
        with Resolution.resolve(
            "EPSG:4326+5773", "EPSG:4979", resource_directory=self.directory.name
        ) as resolution:
            with Transformer.from_resolution(resolution) as transformer:
                _write_grid(grid, (WEST, NORTH, 1e-6, 1 << 24, 1 << 24), declared=True)
                with self.assertRaisesRegex(
                    cugeo.proj.InternalError, "bytes of host memory are available"
                ):
                    transformer.prepared_explain()
            grid.write_bytes(valid)
            with Transformer.from_resolution(resolution) as transformer:
                explain = transformer.prepared_explain()
        self.assertEqual(explain["device_memory"]["grid_sample_bytes"], COLUMNS * ROWS * 4)

    def test_an_open_resolution_can_drive_a_transformer(self):
        with Resolution.resolve(
            "EPSG:4326+5773", "EPSG:4979", resource_directory=self.directory.name
        ) as resolution:
            with Transformer.from_resolution(resolution) as transformer:
                self.assertEqual(
                    transformer.to_record(), {**resolution.record(), "always_xy": True}
                )
                self.assertEqual(transformer.prepared_explain()["context_bound"], True)
            self.assertEqual(resolution.explain()["drift"], [])

    def test_the_frame_route_matches_proj_within_the_contract(self):
        cp = self.cp
        _write_grid(
            pathlib.Path(self.directory.name) / "us_noaa_g2018u0.tif",
            FLORIDA,
            _florida_value,
        )
        longitude, latitude = np.meshgrid(
            np.linspace(-82.3, -78.7, 37), np.linspace(24.7, 28.3, 37)
        )
        longitude, latitude = longitude.ravel(), latitude.ravel()
        height = np.resize([0.0, 10.0, -30.0, 4000.0], longitude.size)
        for source, target in (
            ("EPSG:6318+5703", "EPSG:9754"),
            ("EPSG:9754", "EPSG:6318+5703"),
        ):
            with self.subTest(source=source), self._transformer(
                source,
                target,
                area_of_interest=(-83.0, 24.0, -78.0, 29.0),
                epoch=2006.0429245276637,
            ) as transformer:
                host = transformer.transform(
                    longitude, latitude, height, return_status=True, return_failures=True
                )
                methods = [
                    step["kind"]["method"]
                    for step in transformer.prepared_explain()["route"]["steps"]
                ]
                out = [
                    cp.asnumpy(value)
                    for value in transformer.transform(
                        cp.asarray(longitude),
                        cp.asarray(latitude),
                        cp.asarray(height),
                        return_status=True,
                        return_failures=True,
                    )
                ]
                self.assertEqual(methods.count("cartesian"), 2)
                self.assertIn("helmert", methods)
                np.testing.assert_array_equal(host[3], out[3])
                np.testing.assert_array_equal(host[4], out[4])
                ok = host[3] == RowStatus.OK
                self.assertGreater(ok.sum(), 800)
                # PROJ's other operations for the pair, which its retry runs on
                # a row the grid rejects, are not prepared: such rows are
                # implementation limits.
                self.assertIn(RowFailure.OUTSIDE_IMPLEMENTATION_LIMITS, set(host[4]))
                self.assertFalse(
                    {RowFailure.OUTSIDE_GRID, RowFailure.GRID_NODATA} & set(host[4])
                )
                metres_per_degree = 6378137.0 * np.pi / 180.0
                error = np.maximum.reduce(
                    [
                        np.abs(out[0][ok] - host[0][ok]) * metres_per_degree,
                        np.abs(out[1][ok] - host[1][ok]) * metres_per_degree,
                        np.abs(out[2][ok] - host[2][ok]),
                    ]
                )
                self.assertLessEqual(error.max(), 1e-6)
                self.assertTrue(np.isnan(out[2][~ok]).all())

    def test_open_executions_hold_the_workspace(self):
        cp = self.cp
        with self._transformer("EPSG:4326+5773", "EPSG:4979") as transformer:
            values = [cp.zeros(4) for _ in range(3)]
            first = transformer.enqueue_device(*values)
            with self.assertRaises(cugeo.proj.WorkspaceBusyError):
                transformer.enqueue_device(*values)
            with self.assertRaises(RuntimeError):
                transformer.enqueue_device(*[cp.zeros(8) for _ in range(3)])
            with self.assertRaises(RuntimeError):
                transformer.close()
            first.wait()
            first.close()
            second = transformer.enqueue_device(*[cp.zeros(8) for _ in range(3)])
            second.wait()
            second.close()
            execution = transformer.enqueue_device(*[cp.zeros(0) for _ in range(3)])
            self.assertEqual(execution.wait()[0].size, 0)
            execution.close()


if __name__ == "__main__":
    unittest.main()
