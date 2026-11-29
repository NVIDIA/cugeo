# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand Rust SIMT adapter regressions against the linked runtime PROJ."""
from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pyproj
from cugeo.proj import RowStatus
from tools.cugeo_proj_dev.oracle.utm import normalization_neighborhoods, longitude_representations_agree


class Coordinate(ct.Union):
    _fields_ = [("v", ct.c_double * 4)]


class ProjInfo(ct.Structure):
    _fields_ = [(k, ct.c_int) for k in ("major", "minor", "patch")] + [
        (k, ct.c_char_p) for k in ("release", "version", "searchpath")
    ] + [("paths", ct.POINTER(ct.c_char_p)), ("path_count", ct.c_size_t)]


class Reference:
    """C PROJ and PyPROJ share the same loaded oracle library and runtime."""

    def __init__(self, source, target):
        self.lib = ct.CDLL(pyproj._transformer.__file__)
        for name, args, result in (
            ("proj_info", [], ProjInfo),
            ("proj_context_create", [], ct.c_void_p),
            ("proj_context_destroy", [ct.c_void_p], None),
            ("proj_log_level", [ct.c_void_p, ct.c_int], ct.c_int),
            ("proj_create_crs_to_crs", [ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_void_p], ct.c_void_p),
            ("proj_normalize_for_visualization", [ct.c_void_p, ct.c_void_p], ct.c_void_p),
            ("proj_destroy", [ct.c_void_p], None),
            ("proj_errno_reset", [ct.c_void_p], ct.c_int),
            ("proj_errno", [ct.c_void_p], ct.c_int),
            ("proj_trans", [ct.c_void_p, ct.c_int, Coordinate], Coordinate),
        ):
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, result
        if self.lib.proj_info().version.decode() != pyproj.proj_version_str:
            raise AssertionError("C/PyPROJ runtime identity mismatch")
        self.context = self.lib.proj_context_create()
        self.lib.proj_log_level(self.context, 0)
        raw = self.lib.proj_create_crs_to_crs(self.context, f"EPSG:{source}".encode(), f"EPSG:{target}".encode(), None)
        self.operation = self.lib.proj_normalize_for_visualization(self.context, raw) if raw else None
        if raw:
            self.lib.proj_destroy(raw)
        if not self.context or not self.operation:
            raise AssertionError("required runtime PROJ operation unavailable")
        self.transformer = pyproj.Transformer.from_crs(source, target, always_xy=True)

    def row(self, x, y, z=None, *, direction=1):
        self.lib.proj_errno_reset(self.operation)
        output = self.lib.proj_trans(self.operation, direction, Coordinate(v=(x, y, 0. if z is None else z, 0.)))
        error = self.lib.proj_errno(self.operation)
        dimensions = 2 if z is None else 3
        status = (0 if error == 0 and np.isfinite(output.v[:dimensions]).all()
                  else 3 if error in (2049, 2050) else 4)
        if not np.isfinite([x, y]).all():
            status = 2
        return (*output.v[:dimensions], status)

    def close(self):
        self.lib.proj_destroy(self.operation)
        self.lib.proj_context_destroy(self.context)


def neighbors(x, y):
    return [(np.nextafter(x, -np.inf), y), (x, y), (np.nextafter(x, np.inf), y)]


def cutoff_rows(reference, central, inverse):
    rows = []
    for latitude in ([0.] if inverse else [0., .1, 2.5, -2.5, 8.]):
        for side in (-1., 1.):
            for start in ([0.] if inverse else [60., 120.]):
                inside = 500000. if inverse else central + side * start
                outside = 500000. + side * 5e7 if inverse else central + side * 90.
                accepted = lambda x: reference.row(x, latitude)[2] == 0
                if accepted(outside) or not accepted(inside):
                    continue
                while np.nextafter(inside, outside) != outside:
                    middle = .5 * (inside + outside)
                    if middle in (inside, outside):
                        middle = np.nextafter(inside, outside)
                    if accepted(middle):
                        inside = middle
                    else:
                        outside = middle
                rows.extend(neighbors(inside, latitude) + neighbors(outside, latitude))
    if not rows:
        raise AssertionError("no required computational boundary comparisons")
    return rows


def corpus(reference, zone, south, inverse, count):
    central = -183. + 6. * zone
    rng = np.random.default_rng(1186 + 7 * zone + south)
    if inverse:
        rows = [(x, y) for x in (199980., 500000., 99999., 900001., -1e7, 1e7)
                for y in (0., -5e-6, 5e-6, 3100020., -1e8, 1e8, 1e16, -1e100, 1e300, np.finfo(float).max)]
        rows.extend(neighbors(500000., np.nextafter(5e-6, np.inf)))
        threshold = normalization_neighborhoods(
            lambda lon, lat: reference.row(lon, lat, direction=-1)[:2],
            lambda x, y: reference.row(x, y)[:2])
        rows.extend(zip(*threshold))
        if zone in (1, 60):
            for longitude in (-180., 180.):
                for latitude in (-80., 0., 80.):
                    px, py, status = reference.row(longitude, latitude, direction=-1)
                    assert status == RowStatus.OK, "required antimeridian oracle failed"
                    for ulps in range(-32, 33):
                        x = px
                        for _ in range(abs(ulps)):
                            x = np.nextafter(x, -np.inf if ulps < 0 else np.inf)
                        rows.append((x, py))
    else:
        rows = list(zip(rng.uniform(central-3., central+3., count), rng.uniform(-79.99 if south else .01, -.01 if south else 83.99, count)))
        for d in (-180., -90., -80., -70., -4., -3., 0., 3., 4., 70., 80., 90., 180.):
            for latitude in (-90., -80., -1., -0., 0., .1, 2.4, 45., 84., 90.):
                rows.extend(neighbors(central+d, latitude))
        rows.extend((central + side*90. + rng.uniform(-12., 12.), rng.uniform(-9., 9.)) for side in (-1., 1.) for _ in range(256))
        rows.extend((central+wrap, lat) for wrap in (-360., 360.) for lat in (-1., 1.))
        for latitude in (-90., 90., -90.-1e-12*180/np.pi, 90.+1e-12*180/np.pi):
            for adjacent in (np.nextafter(latitude, -np.inf), latitude, np.nextafter(latitude, np.inf)):
                rows.append((central+30., adjacent))
        for longitude in (-180., 180., -540., 540., -10.*180/np.pi, 10.*180/np.pi):
            rows.extend(neighbors(longitude, 1.))
        hard = [(47,9.3290072030800761,-2.5683701810787865), (58,74.658497316404194,-2.6509726563132143), (39,140.03575874083592,2.4103760250096125), (58,74.692366010588714,-2.4002961752876115), (17,-172.01658059761931,2.5550302784046375)]
        rows.extend((lon, lat) for z, lon, lat in hard if z == zone)
        if zone == 31:
            for latitude in (np.nextafter(1., -np.inf), 1., np.nextafter(1., np.inf)):
                rows.extend(neighbors(43.985251119667851, latitude))
    rows.extend(cutoff_rows(reference, central, inverse))
    rows.extend([(np.nan, 0.), (np.inf, 0.), (-np.inf, 0.), (1e300, 0.)])
    return np.array(rows, dtype="<f8").T.copy()


def execute(runner, root, source, target, x, y, *, z=None, operation=None):
    arrays = {"x": x, "y": y}
    if z is not None:
        arrays["z"] = z
    for name, values in arrays.items():
        values.tofile(root / f"{name}.bin")
    request = {
        "schema": "cugeo.proj.rust-simt-adapter-request.v1", "device_ordinal": 0,
        "row_count": len(x),
        "operation": operation or {"kind": "projection", "source_crs": f"EPSG:{source}", "target_crs": f"EPSG:{target}"},
        "schedule": ["first_call", "warmup", "canonical", "canonical"],
        "inputs": {n: {"path": str(root / f"{n}.bin"), "encoding": "raw-f64-le"} for n in arrays},
        "outputs": {n: {"path": str(root / f"out-{n}.bin"), "encoding": "raw-u8" if n == "status" else "raw-f64-le"} for n in (*arrays, "status")},
    }
    (root / "request.json").write_text(json.dumps(request))
    subprocess.run([str(runner), "adapter", str(root / "request.json"), str(root / "response.json")], check=True, capture_output=True, text=True)
    response = json.loads((root / "response.json").read_text())
    if response["backend"].get("proj_version") != pyproj.proj_version_str:
        raise AssertionError(("runner/oracle runtime mismatch",response["backend"].get("proj_version"),pyproj.proj_version_str))
    if response["schema"] != "cugeo.proj.rust-simt-adapter-response.v1" or response["status"] != "ok" or response["row_count"] != len(x):
        raise AssertionError("unknown adapter response")
    result = tuple(np.fromfile(root / f"out-{n}.bin", dtype=np.uint8 if n == "status" else "<f8") for n in (*arrays, "status"))
    if any(len(v) != len(x) for v in result):
        raise AssertionError("adapter output extent mismatch")
    return result


def check_composed(runner, root):
    inverse = Reference(32631, 4326)
    forward = Reference(4326, 32631)
    try:
        x, y = corpus(inverse, 31, False, True, 16)
        poles = []
        for latitude in (-90., 90.):
            px, py, status = forward.row(3., latitude)
            assert status == RowStatus.OK, "required polar oracle failed"
            for northing in (np.nextafter(py, -np.inf), py, np.nextafter(py, np.inf)):
                poles.extend(neighbors(px, northing))
        x, y = np.concatenate((x, np.array(poles)[:, 0])), np.concatenate((y, np.array(poles)[:, 1]))
    finally:
        inverse.close()
        forward.close()
    z = np.zeros(len(x))
    reference = Reference(32631, 4978)
    try:
        expected = np.array([reference.row(*row) for row in zip(x, y, z)]).T
        actual = execute(runner.resolve(), root, 32631, 4978, x, y, z=z, operation={
            "kind": "geocentric", "profile": "epsg-32631-height-zero-to-epsg-4978", "direction": "forward",
        })
        np.testing.assert_array_equal(actual[3], expected[3])
        success = expected[3] == RowStatus.OK
        assert success.any(), "empty required composed comparison"
        error = np.linalg.norm(np.array(actual[:3])[:, success] - expected[:3, success], axis=0)
        assert np.isfinite(error).all() and error.max() <= 1e-6, error
        for values in actual[:3]:
            assert np.isnan(values[~success]).all()
            assert ((values[~success].view("<u8") & 0x7ff8000000000000) == 0x7ff8000000000000).all()
        print(f"PASS composed compared={int(success.sum())} max={float(error.max()):.17g} m", flush=True)
    finally:
        reference.close()


def check_geocentric_inverse(runner, root):
    import cugeo.proj
    from tools.cugeo_proj_dev.qualification.qualify_geocentric import (
        _reference, _require_quiet_nan_failures,
    )
    from tools.geocentric_workloads import maximum_ecef_error, TOLERANCE_METRES
    from tools.cugeo_proj_dev.paths import ROOT

    witnesses = np.asarray(
        [
            [0xbdfa1644c8f5914b, 0xbaacc68e6755688c, 0xc1577c74141c97d0],
            [0xbe1e2bdb9a49d1ad, 0xbaf33eead97e4645, 0xc1577c74141c97d0],
            [0xc157915640000000, 0x3e09ff27c7421826, 0x0000000000000000],
            [0xc14d917db6426fb5, 0xc0ef3f25d018f7d6, 0x415249ee82a0e359],
        ], dtype=np.uint64,
    ).view(np.float64)
    catalog = json.loads((ROOT / "registry/operations.json").read_text())
    profile = next(
        p for op in catalog["coordinate_operations"] for p in op["profiles"]
        if p["id"] == "epsg-4979-to-epsg-4978"
    )
    domain = profile["implementation_limits"]["bounds"]["inverse_input"]
    radius_min = domain["radius_metres"][0]
    xy_max = domain["x_metres"][1]
    controls = np.asarray(
        [
            [0.0, -0.0, -radius_min],
            [0.0, 0.0, radius_min],
            [0.0, 0.0, np.nextafter(radius_min, -np.inf)],
            [np.nextafter(xy_max, np.inf), 0.0, 0.0],
            [np.nan, 0.0, 0.0],
        ]
    )
    inputs = tuple(v.copy() for v in np.concatenate((witnesses, controls)).T)
    raw, expected = _reference(
        np, pyproj, cugeo.proj, 4978, 4979, inputs,
        np.ones(inputs[0].size, dtype=np.bool_),
    )
    actual = execute(
        runner, root, 4978, 4979, *inputs[:2], z=inputs[2],
        operation={
            "kind": "geocentric", "profile": "epsg-4979-to-epsg-4978",
            "direction": "inverse",
        },
    )
    np.savez(
        root / "comparison.npz", inputs=np.asarray(inputs), raw=np.asarray(raw),
        expected_status=expected, actual=np.asarray(actual[:3]), status=actual[3],
    )
    np.testing.assert_array_equal(actual[3], expected)
    _require_quiet_nan_failures(np, actual[:3], actual[3])
    success = expected == RowStatus.OK
    assert success.any(), "no admitted geocentric comparison"
    forward = pyproj.Transformer.from_crs(4979, 4978, always_xy=True)
    error = maximum_ecef_error(
        np, forward.transform(*(v[success] for v in actual[:3])),
        forward.transform(*(v[success] for v in raw)),
    )
    assert np.isfinite(error) and error <= TOLERANCE_METRES, error
    print(f"PASS geocentric inverse rows={expected.size} compared={int(success.sum())} max={error:.17g} m", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=1000)
    parser.add_argument("--zone", type=int, choices=range(1, 61))
    parser.add_argument("--proj-version", required=True)
    parser.add_argument("--bad-oracle", action="store_true")
    parser.add_argument("--geocentric-inverse-root", type=Path,
                        help="run only the retained inverse witnesses and controls; retain outputs here")
    parser.add_argument("--rectangle", action="store_true", help="include a synthetic projected neighborhood, not Sentinel product data")
    args = parser.parse_args()
    if args.rows < 1 or not args.runner.is_file():
        parser.error("a built adapter and positive sample count are required")
    if pyproj.proj_version_str != args.proj_version:
        raise AssertionError(("oracle runtime mismatch", pyproj.proj_version_str, args.proj_version))
    print(f"runner-sha256={hashlib.sha256(args.runner.read_bytes()).hexdigest()} PROJ={pyproj.proj_version_str}", flush=True)
    if args.geocentric_inverse_root:
        root = args.geocentric_inverse_root.resolve()
        root.mkdir(parents=True, exist_ok=False)
        check_geocentric_inverse(args.runner.resolve(), root)
        return
    total, compared, maximum = 0, [0, 0], [0., 0.]
    geodesic = pyproj.Geod(ellps="WGS84")
    with tempfile.TemporaryDirectory(prefix="utm-adapter-") as temporary:
        root = Path(temporary)
        for zone in ([args.zone] if args.zone else range(1, 61)):
            for south in (False, True):
                epsg = (32700 if south else 32600) + zone
                for inverse in (False, True):
                    source, target = (epsg, 4326) if inverse else (4326, epsg)
                    reference = Reference(source, target)
                    try:
                        x, y = corpus(reference, zone, south, inverse, args.rows)
                        if args.rectangle and inverse and zone == 17 and not south:
                            grid = np.meshgrid(np.arange(150000., 351000., 1000.), np.arange(2950000., 3151000., 1000.))
                            x, y = np.concatenate((x, grid[0].ravel())), np.concatenate((y, grid[1].ravel()))
                        expected_x, expected_y, statuses = np.array([reference.row(a, b) for a, b in zip(x, y)]).T
                        successes = statuses == 0
                        if inverse:
                            required = (x == 199980.) & (y == 3100020.)
                            if not required.any() or not successes[required].all():
                                raise AssertionError("required inverse regression oracle did not succeed")
                        if not successes.any():
                            raise AssertionError("required oracle compared no successful row")
                        if args.bad_oracle:
                            expected_x[np.flatnonzero(successes)[0]] += 1.
                        actual_x, actual_y, status = execute(args.runner.resolve(), root, source, target, x, y)
                        mismatch = np.flatnonzero(status != statuses)
                        if mismatch.size:
                            raise AssertionError((source,target,"status",[(float(x[i]),float(y[i]),int(status[i]),int(statuses[i])) for i in mismatch[:8]]))
                        failed = ~successes
                        for values in (actual_x, actual_y):
                            if not np.isnan(values[failed]).all() or not ((values[failed].view("<u8") & 0x7ff8000000000000) == 0x7ff8000000000000).all():
                                raise AssertionError("failed rows require quiet NaNs")
                        if inverse:
                            if not np.all(longitude_representations_agree(actual_x[successes], expected_x[successes])):
                                raise AssertionError("longitude normalization mismatch")
                            error = geodesic.inv(expected_x[successes], expected_y[successes], actual_x[successes], actual_y[successes])[2]
                        else:
                            error = np.hypot(actual_x[successes]-expected_x[successes], actual_y[successes]-expected_y[successes])
                        if not np.isfinite(error).all() or np.max(error) > 1e-6:
                            index = np.flatnonzero(successes)[np.argmax(error)]
                            raise AssertionError((source, target, "horizontal disagreement", np.max(error), "input", x[index], y[index]))
                        compared[inverse] += int(successes.sum())
                        maximum[inverse] = max(maximum[inverse], float(np.max(error)))
                        total += len(x)
                        print(f"PROJ {pyproj.proj_version_str} {source}->{target} {reference.transformer.definition}", flush=True)
                    finally:
                        reference.close()
        check_composed(args.runner, root)
    if not total or not all(compared):
        raise AssertionError("empty adapter comparison")
    print(f"PASS adapter rows={total} compared={compared} seed=1186+7*zone+south forward-max={maximum[0]:.17g} m inverse-max={maximum[1]:.17g} m")


if __name__ == "__main__":
    main()
