# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PROJ's configured Transverse Mercator algorithm decides CUDA selection.

``tmerc_default_algo`` in ``proj.ini`` chooses the algorithm a ``tmerc`` or
``utm`` stage runs without changing the exported pipeline. CUDA Transverse
Mercator implements Poder/Engsager only, so a CUDA consumer exists exactly
when PROJ runs Poder/Engsager for each such stage, and is otherwise refused
with ``UnsupportedError``.

Each configuration is a private PROJ data directory: the runtime's
``proj.db`` and a copy of its ``proj.ini`` with only ``tmerc_default_algo``
changed. PROJ copies the process's default context, which keeps the first
``PROJ_DATA`` it reads, into every new context, so each configuration runs in
its own interpreter with ``PROJ_DATA`` naming its directory. The oracle is
the PROJ library that cugeo-proj loads, called in a context whose search path
is that directory. Whether PROJ runs Poder/Engsager comes from the oracle:
its results equal, bit for bit, those of the same pipeline with
``algo=poder_engsager`` on every sample row.

Tier: merge, on a CUDA lane.
"""

from __future__ import annotations

import ctypes as ct
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

import cugeo.proj
from cugeo.proj.errors import UnsupportedError

ALGORITHMS = ("poder_engsager", "evenden_snyder", "auto")
MAXIMUM_ERROR_METRES = 1e-6
METRES_PER_DEGREE = 111_320.0
US_SURVEY_FOOT_TO_METRE = 1200.0 / 3937.0

# (source, target, rows, output kind, stage algorithm). The output kind is
# "metre", "us-ft" or "degree". The stage algorithm is the one the
# Transverse Mercator stage asks for with ``approx`` or ``algo``; None leaves
# it to the context default.
CASES = (
    ("EPSG:4326", "EPSG:32631", [(6.0, 0.0), (5.5, 10.0), (0.5, 60.0), (3.0, 30.0)], "metre", None),
    (
        "EPSG:32631",
        "EPSG:4326",
        [(833_978.5569194613, 0.0), (700_000.0, 1_000_000.0), (400_000.0, 6_000_000.0)],
        "degree",
        None,
    ),
    ("EPSG:32631", "EPSG:32632", [(833_978.5569194613, 0.0)], "metre", None),
    ("EPSG:4326", "EPSG:7777", [(93.25, 10.25), (94.3, 13.7), (92.2, 7.0)], "metre", None),
    (
        "EPSG:7777",
        "EPSG:4326",
        [(1_000_000.0, 1_000_000.0), (900_000.0, 700_000.0)],
        "degree",
        None,
    ),
    ("EPSG:4326", "EPSG:8035", [(-62.0, 10.0), (-60.5, 12.0)], "us-ft", None),
    (
        "EPSG:28355",
        "EPSG:7855",
        [(320_000.0, 5_800_000.0), (500_000.0, 6_000_000.0)],
        "metre",
        None,
    ),
    (
        "EPSG:4326",
        "+proj=utm +zone=31 +ellps=WGS84 +algo=poder_engsager +type=crs",
        [(6.0, 0.0), (5.5, 10.0)],
        "metre",
        "poder_engsager",
    ),
    (
        "EPSG:4326",
        "+proj=utm +zone=31 +ellps=WGS84 +algo=evenden_snyder +type=crs",
        [(6.0, 0.0)],
        "metre",
        "evenden_snyder",
    ),
    (
        "EPSG:4326",
        "+proj=utm +zone=31 +ellps=WGS84 +approx +type=crs",
        [(6.0, 0.0), (5.5, 10.0)],
        "metre",
        "evenden_snyder",
    ),
    (
        "EPSG:4326",
        "+proj=utm +zone=31 +ellps=WGS84 +approx=true +type=crs",
        [(6.0, 0.0), (5.5, 10.0)],
        "metre",
        "evenden_snyder",
    ),
    (
        "EPSG:4326",
        "+proj=utm +zone=31 +ellps=WGS84 +approx=T +type=crs",
        [(6.0, 0.0), (5.5, 10.0)],
        "metre",
        "evenden_snyder",
    ),
    (
        "EPSG:4326",
        "+proj=utm +zone=31 +ellps=WGS84 +approx=false +type=crs",
        [(6.0, 0.0), (5.5, 10.0)],
        "metre",
        None,
    ),
    (
        "EPSG:4326",
        "+proj=utm +zone=31 +ellps=WGS84 +approx +algo=poder_engsager +type=crs",
        [(6.0, 0.0), (5.5, 10.0)],
        "metre",
        "evenden_snyder",
    ),
    (
        "EPSG:4326",
        "+proj=utm +zone=31 +ellps=WGS84 +approx=false +algo=poder_engsager +type=crs",
        [(6.0, 0.0), (5.5, 10.0)],
        "metre",
        "poder_engsager",
    ),
)


class _Coord(ct.Union):
    _fields_ = [("v", ct.c_double * 4)]


class _PjInfo(ct.Structure):
    _fields_ = [
        ("id", ct.c_char_p),
        ("description", ct.c_char_p),
        ("definition", ct.c_char_p),
        ("has_inverse", ct.c_int),
        ("accuracy", ct.c_double),
    ]


def _loaded_proj() -> ct.CDLL:
    """The PROJ library the cugeo-proj native library loaded."""

    cugeo.proj.capabilities()
    for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
        path = line.split()[-1]
        if "/libproj" in path and ".so" in path:
            proj = ct.CDLL(path)
            break
    else:
        raise AssertionError("cugeo-proj loaded no PROJ library")
    proj.proj_context_create.restype = ct.c_void_p
    proj.proj_context_set_search_paths.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.POINTER(ct.c_char_p),
    ]
    proj.proj_context_set_enable_network.argtypes = [ct.c_void_p, ct.c_int]
    proj.proj_context_get_database_path.argtypes = [ct.c_void_p]
    proj.proj_context_get_database_path.restype = ct.c_char_p
    proj.proj_create.argtypes = [ct.c_void_p, ct.c_char_p]
    proj.proj_create.restype = ct.c_void_p
    proj.proj_create_crs_to_crs.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_void_p]
    proj.proj_create_crs_to_crs.restype = ct.c_void_p
    proj.proj_normalize_for_visualization.argtypes = [ct.c_void_p, ct.c_void_p]
    proj.proj_normalize_for_visualization.restype = ct.c_void_p
    proj.proj_pj_info.argtypes = [ct.c_void_p]
    proj.proj_pj_info.restype = _PjInfo
    proj.proj_trans.argtypes = [ct.c_void_p, ct.c_int, _Coord]
    proj.proj_trans.restype = _Coord
    proj.proj_errno.argtypes = [ct.c_void_p]
    proj.proj_errno_reset.argtypes = [ct.c_void_p]
    proj.proj_destroy.argtypes = [ct.c_void_p]
    return proj


class _Oracle:
    """A PROJ context that reads its configuration and database from one
    directory only."""

    def __init__(self, proj: ct.CDLL, directory: str | None):
        self.proj = proj
        self.ctx = proj.proj_context_create()
        if directory is not None:
            paths = (ct.c_char_p * 1)(directory.encode())
            proj.proj_context_set_search_paths(self.ctx, 1, paths)
        proj.proj_context_set_enable_network(self.ctx, 0)

    def database(self) -> str:
        return self.proj.proj_context_get_database_path(self.ctx).decode()

    def pipeline(self, source: str, target: str) -> str:
        raw = self.proj.proj_create_crs_to_crs(self.ctx, source.encode(), target.encode(), None)
        assert raw, f"PROJ selects {source} -> {target}"
        normalized = self.proj.proj_normalize_for_visualization(self.ctx, raw)
        definition = self.proj.proj_pj_info(normalized).definition.decode()
        self.proj.proj_destroy(normalized)
        self.proj.proj_destroy(raw)
        return definition

    def run(self, definition: str, rows, height: bool = False):
        text = " ".join("+" + token.lstrip("+") for token in definition.split())
        operation = self.proj.proj_create(self.ctx, text.encode())
        assert operation, text
        results = []
        for x, y in rows:
            self.proj.proj_errno_reset(operation)
            coord = _Coord()
            coord.v[:] = (x, y, 0.0, math.inf)
            out = self.proj.proj_trans(operation, 1, coord)
            values = tuple(out.v[: 3 if height else 2])
            assert self.proj.proj_errno(operation) == 0, (text, x, y)
            assert all(math.isfinite(value) for value in values), (text, x, y)
            results.append(values)
        self.proj.proj_destroy(operation)
        return results


def _with_poder_engsager(definition: str) -> str:
    """``definition`` with ``algo=poder_engsager``, in place of any ``algo``
    or ``approx`` it gives, on each ``tmerc`` and ``utm`` step."""

    steps = []
    for step in " ".join(token.lstrip("+") for token in definition.split()).split(" step "):
        tokens = [
            token
            for token in step.split()
            if not token.startswith(("algo=", "approx=")) and token != "approx"
        ]
        if "proj=utm" in tokens or "proj=tmerc" in tokens:
            tokens.append("algo=poder_engsager")
            steps.append(" ".join(tokens))
        else:
            steps.append(step)
    return " step ".join(steps)


def _configure(root: pathlib.Path, runtime: pathlib.Path, algorithm: str) -> pathlib.Path:
    directory = root / algorithm
    directory.mkdir()
    (directory / "proj.db").symlink_to(runtime / "proj.db")
    installed = runtime / "proj.ini"
    lines = installed.read_text().splitlines() if installed.exists() else []
    lines = [line for line in lines if not line.lstrip().startswith("tmerc_default_algo")]
    if "[general]" not in (line.strip() for line in lines):
        lines.insert(0, "[general]")
    general = [line.strip() for line in lines].index("[general]")
    lines.insert(general + 1, f"tmerc_default_algo = {algorithm}")
    (directory / "proj.ini").write_text("\n".join(lines) + "\n")
    return directory


def _distance_metres(kind: str, actual, expected) -> float:
    if kind == "degree":
        east = (actual[0] - expected[0]) * METRES_PER_DEGREE * math.cos(math.radians(expected[1]))
        north = (actual[1] - expected[1]) * METRES_PER_DEGREE
        return math.hypot(east, north)
    scale = US_SURVEY_FOOT_TO_METRE if kind == "us-ft" else 1.0
    return math.hypot(actual[0] - expected[0], actual[1] - expected[1]) * scale


def _selections(value):
    """Every Transverse Mercator selection that ``value`` reports."""

    if isinstance(value, dict):
        for key, item in value.items():
            if key == "transverse_mercator":
                yield from item if isinstance(item, list) else [item]
            else:
                yield from _selections(item)
    elif isinstance(value, list):
        for item in value:
            yield from _selections(item)


def _check_configuration(algorithm: str) -> dict[str, int]:
    """Check every case in the configuration that ``PROJ_DATA`` names."""

    import cupy as cp

    cp.cuda.Device().use()
    cp.cuda.runtime.free(0)
    directory = os.environ["PROJ_DATA"]
    proj = _loaded_proj()
    oracle = _Oracle(proj, directory)
    assert pathlib.Path(_Oracle(proj, None).database()).parent == pathlib.Path(directory)
    counts = {"cuda": 0, "refused": 0}

    def refused(call, effective: str, origin: str) -> None:
        """``call`` raises ``UnsupportedError`` of the missing-capability
        class, naming the algorithm PROJ runs and where it comes from."""

        try:
            call()
        except UnsupportedError as error:
            message = str(error)
            assert "missing capability: " in message, message
            assert (
                f"runs Transverse Mercator algorithm {effective}, from {origin};" in message
            ), message
        else:
            raise AssertionError(f"{algorithm}: a native consumer exists for {effective}")
        counts["refused"] += 1

    for source, target, rows, kind, explicit in CASES:
        pipeline = oracle.pipeline(source, target)
        expected = oracle.run(pipeline, rows)
        poder_engsager = expected == oracle.run(_with_poder_engsager(pipeline), rows)
        if not poder_engsager:
            refused(
                lambda: cugeo.proj.Transformer.from_crs(source, target),
                explicit or algorithm,
                "the stage" if explicit else "the PROJ context default",
            )
            continue
        with cugeo.proj.Transformer.from_crs(source, target) as transformer:
            reports = [transformer.explain(), transformer.prepared_explain()]
            selections = list(_selections(reports))
            assert selections, (source, target, reports)
            for selection in selections:
                assert selection["effective"] == "poder_engsager", selection
                assert selection["requested"] == (explicit or algorithm), selection
                assert selection["origin"] == ("stage" if explicit else "context_default")
            x = cp.asarray([row[0] for row in rows])
            y = cp.asarray([row[1] for row in rows])
            out_x, out_y, status = transformer.transform_device(x, y, return_status=True)
            np.testing.assert_array_equal(cp.asnumpy(status), cugeo.proj.RowStatus.OK)
            for actual, wanted in zip(zip(cp.asnumpy(out_x), cp.asnumpy(out_y)), expected):
                error = _distance_metres(kind, actual, wanted)
                assert error <= MAXIMUM_ERROR_METRES, (source, target, actual, wanted, error)
        counts["cuda"] += 1

    utm_rows = [
        (833_978.5569194613, 0.0),
        (448_252.0013753649, 5_411_954.909947274),
        (250_000.0, 1_000_000.0),
    ]
    geocentric_pipeline = oracle.pipeline("EPSG:32631", "EPSG:4978")
    poder_engsager = oracle.run(geocentric_pipeline, utm_rows) == oracle.run(
        _with_poder_engsager(geocentric_pipeline), utm_rows
    )
    if poder_engsager:
        expected = oracle.run(geocentric_pipeline, utm_rows, height=True)
        geocentric = cugeo.proj.GeocentricTransformer.from_crs(32631, 4978)
        assert [s["effective"] for s in _selections(geocentric.explain())] == ["poder_engsager"]
        execution = geocentric.transform_device(
            cp.asarray([row[0] for row in utm_rows]), cp.asarray([row[1] for row in utm_rows])
        )
        output = execution.wait()
        execution.close()
        np.testing.assert_array_equal(cp.asnumpy(output[3]), cugeo.proj.RowStatus.OK)
        actual = np.stack([cp.asnumpy(value) for value in output[:3]], axis=1)
        error = np.sqrt(((actual - np.asarray(expected)) ** 2).sum(axis=1))
        assert float(error.max()) <= MAXIMUM_ERROR_METRES, error
        geocentric.close()
        counts["cuda"] += 1
    else:
        refused(
            lambda: cugeo.proj.GeocentricTransformer.from_crs(32631, 4978),
            algorithm,
            "the PROJ context default",
        )

    for source, target in ((2932, 32639), (32639, 2932)):
        frame_pipeline = oracle.pipeline(f"EPSG:{source}", f"EPSG:{target}")
        # Rows about 3 degrees from the UTM zone 39N central meridian, where
        # the algorithms give different results.
        frame_rows = (
            [(200_000.0, 300_000.0), (-100_000.0, 300_000.0)]
            if source == 2932
            else [(520_000.0, 2_800_000.0), (250_000.0, 2_700_000.0)]
        )
        poder_engsager = oracle.run(frame_pipeline, frame_rows) == oracle.run(
            _with_poder_engsager(frame_pipeline), frame_rows
        )
        if poder_engsager:
            frame = cugeo.proj.FrameTransformer.from_crs(source, target)
            effective = [s["effective"] for s in _selections(frame.explain())]
            assert effective == ["poder_engsager"] * 2, effective
            frame.close()
            counts["cuda"] += 1
        else:
            refused(
                lambda: cugeo.proj.FrameTransformer.from_crs(source, target),
                algorithm,
                "the PROJ context default",
            )
    return counts


class TestCudaTransverseMercatorAlgorithm(unittest.TestCase):
    def setUp(self):
        try:
            import cupy as cp
        except ImportError:
            self.skipTest("CuPy is unavailable")
        try:
            cp.cuda.Device().use()
            cp.cuda.runtime.free(0)
        except Exception as error:
            self.skipTest(f"CUDA device is unavailable: {error}")

    def test_configured_algorithm_decides_cuda_selection(self):
        proj = _loaded_proj()
        runtime = pathlib.Path(_Oracle(proj, None).database()).parent
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            (root / "user").mkdir()
            directories = {name: _configure(root, runtime, name) for name in ALGORITHMS}

            # The configurations select different reference answers for the
            # same exported pipeline; otherwise an ignored one would pass.
            oracles = {name: _Oracle(proj, str(path)) for name, path in directories.items()}
            pipelines = {o.pipeline("EPSG:4326", "EPSG:32631") for o in oracles.values()}
            self.assertEqual(len(pipelines), 1)
            pipeline = pipelines.pop()
            at_6_0 = {name: o.run(pipeline, [(6.0, 0.0)])[0] for name, o in oracles.items()}
            difference = _distance_metres(
                "metre", at_6_0["poder_engsager"], at_6_0["evenden_snyder"]
            )
            self.assertGreater(difference, 10 * MAXIMUM_ERROR_METRES)
            self.assertEqual(at_6_0["auto"], at_6_0["poder_engsager"])
            near = {name: o.run(pipeline, [(5.5, 10.0)])[0] for name, o in oracles.items()}
            self.assertEqual(near["auto"], near["evenden_snyder"])
            print(f"\nruntime PROJ data {runtime}; (6, 0): {at_6_0}; difference {difference} m")

            for algorithm, directory in directories.items():
                environment = dict(
                    os.environ,
                    PROJ_DATA=str(directory),
                    PROJ_USER_WRITABLE_DIRECTORY=str(root / "user"),
                )
                done = subprocess.run(
                    [sys.executable, __file__, algorithm],
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                with self.subTest(algorithm=algorithm):
                    self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                    counts = json.loads(done.stdout.splitlines()[-1])
                    print(f"{algorithm}: {counts}")
                    self.assertTrue(counts["cuda"] and counts["refused"] or algorithm == "poder_engsager")


if __name__ == "__main__":
    print(json.dumps(_check_configuration(sys.argv[1])))
