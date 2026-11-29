# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand resident-map controls; --cpu-only checks the oracle and receipt ABI.

GPU controls require fresh private libraries and repository GPU admission.
--fault-library requires map_reuse_faults.cpp preloaded before Python startup.
Receipt assertions protect the completed-map accounting contract in WARP.md.
workspace_bytes covers coordinate workspace, excluding retained decoded source planes.
"""

import argparse
import ctypes as ct
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import cupy as cp
import numpy as np
from cupy_test_cleanup import release_cupy_pools
import warp
from warp import Destination, RegisteredGeolocationGrid, WarpError, WarpSession
from warp_tests import sample


def oracle(
    source,
    destination,
    mode,
    *,
    shift=0.0,
    offset=(0.0, 0.0),
    step=None,
    center=False,
    nodata=None,
    fill=-123.0,
):
    h, w = source.shape
    step = (w, h) if step is None else step
    pixels = np.empty((destination.height, destination.width), np.float32)
    statuses = np.empty(pixels.shape, np.uint8)
    c, a, b, f, d, e = destination.transform
    for i, j in np.ndindex(pixels.shape):
        x = c + a * (j + 0.5) + b * (i + 0.5)
        y = f + d * (j + 0.5) + e * (i + 0.5)
        if destination.crs == "EPSG:3857":
            # Every query is within the first source pixel and clipped bilinear edge.
            assert mode == "nearest" and 0 < x < 100 and 0 < y < 100
            x, y = 0.25, 0.25
        sx = offset[0] + (step[0] / w) * (x - shift) + step[0] * 0.5 * center
        sy = offset[1] + (step[1] / h) * y + step[1] * 0.5 * center
        pixels[i, j], statuses[i, j] = sample(source, sx, sy, mode, nodata, fill)
    return pixels, statuses


def cpu_controls(mutate):
    source = np.array([[10.0, 20.0], [30.0, 0.0]], np.float32)
    assert sample(source, 0.75, 0.75, "bilinear", 0.0, -123.0) == (16.0, 0)
    assert sample(source, 1.25, 1.25, "bilinear", 0.0, -123.0) == (-123.0, 2)
    destination = Destination(2, 2, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), "EPSG:4326")
    expected, status = oracle(source, destination, "nearest")
    if mutate:
        expected[0, 0] += 1
    np.testing.assert_array_equal(expected, source)
    np.testing.assert_array_equal(status, np.zeros_like(status))
    centered, centered_status = oracle(
        source, destination, "nearest", center=True, offset=(-1.0, -1.0)
    )
    np.testing.assert_array_equal(centered, source)
    np.testing.assert_array_equal(centered_status, status)
    shifted, shifted_status = oracle(source, destination, "nearest", shift=1.0)
    np.testing.assert_array_equal(shifted, [[-123.0, 10.0], [-123.0, 30.0]])
    np.testing.assert_array_equal(shifted_status, [[1, 0], [1, 0]])
    layouts = (("CugeoLocalReceipt", warp._Receipt),
               ("CugeoLocalGrid", warp._Grid),
               ("CugeoLocalGridReceipt", warp._GridReceipt))
    program = '#include "warp.h"\n#include <stdio.h>\nint main(void) {\n'
    expected_layout = []
    for name, mirror in layouts:
        fields = [field for field, _ in mirror._fields_]
        program += f'printf("%zu\\n", sizeof({name}));\n'
        program += "".join(f'printf("%zu\\n", offsetof({name}, {f}));\n' for f in fields)
        program += "".join(f'printf("%zu\\n", sizeof((({name}*)0)->{f}));\n' for f in fields)
        expected_layout += [ct.sizeof(mirror)] + [getattr(mirror, f).offset for f in fields]
        expected_layout += [ct.sizeof(field_type) for _, field_type in mirror._fields_]
    program += "}\n"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "probe.c").write_text(program)
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Werror",
                "-I",
                str(Path(__file__).parent),
                str(root / "probe.c"),
                "-o",
                str(root / "probe"),
            ],
            check=True,
        )
        actual = list(map(int, subprocess.check_output([root / "probe"], text=True).split()))
    assert actual == expected_layout
    print("PASS CPU analytic oracle and C/Python receipt layout (GPU reuse not exercised)")


def gpu_controls(args):
    stream = cp.cuda.Stream(non_blocking=True)
    shape = (17, 33)
    h, w = shape
    source = np.arange(h * w, dtype=np.float32).reshape(shape)
    destination = Destination(w, h, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), "EPSG:4326")
    options = dict(
        stream=stream,
        library=args.library,
        inverse_library=args.inverse_library,
        helper_library=args.helper_library,
    )
    checks = []

    def grid(shift=0.0, offset=(0.0, 0.0), step=None, center=False):
        x = np.array([[0.0, w], [0.0, w]], np.float64) + shift
        y = np.array([[0.0, 0.0], [h, h]], np.float64)
        return RegisteredGeolocationGrid(
            x,
            y,
            shape,
            offset,
            (w, h) if step is None else step,
            convention="pixel_center" if center else "pixel_corner",
        )

    def check(
        session,
        prepared,
        label,
        *,
        values=source,
        dest=destination,
        hit=False,
        nodata=None,
        fill=-123.0,
        modes=("nearest", "bilinear"),
        **geometry,
    ):
        result = session.warp_geolocation(
            cp.asarray(values),
            prepared,
            destination=dest,
            source_nodata=nodata,
            fill=fill,
            resampling=modes,
        )
        for mode, plane in result.planes.items():
            pixels, status = oracle(values, dest, mode, nodata=nodata, fill=fill, **geometry)
            np.testing.assert_array_equal(plane.pixels.get(stream=stream), pixels, err_msg=label)
            np.testing.assert_array_equal(plane.status.get(stream=stream), status, err_msg=label)
            bits = np.unpackbits(plane.validity.get(stream=stream), bitorder="little")[
                : pixels.size
            ]
            np.testing.assert_array_equal(bits.reshape(status.shape), status == 0, err_msg=label)
        r = result.receipt
        assert r["map_reused"] == hit, label
        assert r["inverse_points"] == (0 if hit else dest.width * dest.height), label
        assert r["projection_points"] == (
            dest.width * dest.height if not hit and dest.crs != "EPSG:4326" else 0
        ), label
        assert sum(r["inverse_status_counts"]) == dest.width * dest.height, label
        assert r["workspace_bytes"] >= dest.width * dest.height * 18 + 56, label
        assert r["retained_map_bytes"] == dest.width * dest.height * 17 + 56, label
        if hit:
            assert r["device_stage_seconds"][:2] == [0.0, 0.0], label
        checks.append(label)
        return result

    def reject(code, action):
        try:
            action()
        except WarpError as error:
            assert error.code == code
        else:
            raise AssertionError("failure was accepted")

    with stream, WarpSession(**options) as session:
        raw = grid()
        prepared = session.prepare_grid(raw)
        check(session, prepared, "cold map")
        raw.longitude[:] = 999.0
        for delta in (1000.0, -100.0):
            check(
                session,
                prepared,
                "changed source/immutable snapshot",
                values=source + delta,
                hit=True,
            )
        holes = source.copy()
        holes[8, 16] = np.nan
        check(
            session, prepared, "NaN nodata/fill", values=holes, nodata=np.nan, fill=np.nan, hit=True
        )
        for nodata in (None, 0.0, 18.0):
            check(session, prepared, "changed nodata and fill", nodata=nodata, fill=-77.0, hit=True)
        for modes in (("nearest",), ("bilinear",), ("nearest", "bilinear")):
            check(session, prepared, "changed resampling", modes=modes, hit=True)
        producer = cp.cuda.Stream(non_blocking=True)
        with producer:
            produced = cp.asarray(source + 7.0)
            event = cp.cuda.Event(disable_timing=True)
            event.record(producer)
        ordered = session.warp_geolocation(
            produced, prepared, destination=destination, producer_event=event
        )
        assert ordered.receipt["map_reused"]
        for plane in ordered.planes.values():
            np.testing.assert_array_equal(plane.pixels.get(stream=stream), source + 7.0)
            np.testing.assert_array_equal(
                plane.status.get(stream=stream), np.zeros(shape, np.uint8)
            )
            bits = np.unpackbits(plane.validity.get(stream=stream), bitorder="little")[
                : source.size
            ]
            assert np.all(bits == 1)
        checks.append("producer event on a resident-map hit")
        fractional = replace(destination, transform=(0.25, 1.0, 0.0, 0.25, 0.0, 1.0))
        check(session, prepared, "fractional map", dest=fractional)
        check(
            session,
            prepared,
            "fractional nodata contributors",
            dest=fractional,
            nodata=18.0,
            hit=True,
        )
        with WarpSession(**options) as fresh:
            with fresh.prepare_grid(grid()) as fresh_grid:
                check(
                    fresh,
                    fresh_grid,
                    "fresh fractional nodata control",
                    dest=fractional,
                    nodata=18.0,
                )
        check(session, prepared, "return to base")
        for coefficient in range(6):
            affine = list(destination.transform)
            affine[coefficient] += 0.25
            changed = replace(destination, transform=tuple(affine))
            check(session, prepared, f"affine coefficient {coefficient}", dest=changed)
            check(
                session, prepared, f"affine coefficient {coefficient} hit", dest=changed, hit=True
            )
            check(session, prepared, "affine reset")
        signed_zero = replace(destination, transform=(-0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        check(session, prepared, "affine bit identity", dest=signed_zero)
        check(session, prepared, "affine bit identity hit", dest=signed_zero, hit=True)
        check(session, prepared, "affine bit identity reset")
        for width, height in ((w - 1, h), (w, h - 1), (h, w), (w * 2, h * 2)):
            changed = replace(destination, width=width, height=height)
            check(session, prepared, "destination shape/growth", dest=changed)
            check(session, prepared, "grown workspace hit", dest=changed, hit=True)
            check(session, prepared, "workspace reset")
        metres = replace(destination, crs="EPSG:3857")
        check(session, prepared, "destination CRS", dest=metres, modes=("nearest",))
        check(session, prepared, "destination CRS hit", dest=metres, modes=("nearest",), hit=True)
        check(session, prepared, "CRS reset")
        for geometry in (
            {},
            dict(shift=1.0),
            dict(offset=(1.0, 0.0)),
            dict(step=(-w, h), offset=(w, 0.0)),
            dict(center=True, offset=(-w / 2, -h / 2)),
        ):
            with session.prepare_grid(grid(**geometry)) as other:
                check(session, other, "distinct grid/registration", **geometry)
                check(session, other, "distinct grid hit", hit=True, **geometry)
        prepared.close()
        for shift in (0.0, 1.0, 0.0, 1.0):
            with session.prepare_grid(grid(shift)) as current:
                check(session, current, "closed/recreated grid", shift=shift)
        prepared = session.prepare_grid(grid())
        check(session, prepared, "before invalid native request")
        # This reaches native validation before workspace preparation.
        request, receipt = warp._Request(), warp._Receipt()
        receipt.size = ct.sizeof(receipt)
        reject(
            2,
            lambda: session._call(
                "run", session.handle, prepared.handle, ct.byref(request), ct.byref(receipt)
            ),
        )
        check(session, prepared, "after invalid native request")
        reject(
            3 if not args.decoded_only else 7,
            lambda: session.warp_geolocation(
                "/tmp/absent-map-reuse.jp2", prepared, destination=destination
            ),
        )
        check(session, prepared, "after source preparation failure")
        retained = check(session, prepared, "before session close", hit=True)
    for plane in retained.planes.values():
        np.testing.assert_array_equal(plane.pixels.get(stream=stream), source)
    prepared.close()
    checks.append("session closes live grid; output survives both close orders")

    if args.fault_library:
        fault = ct.CDLL(str(args.fault_library.resolve()))
        arm, pending = fault.cugeo_test_map_fail_next, fault.cugeo_test_map_pending
        arm.argtypes, arm.restype = [ct.c_int], None
        pending.argtypes, pending.restype = [], ct.c_int
        with (
            stream,
            WarpSession(
                **dict(
                    options, inverse_library=args.fault_library, helper_library=args.fault_library
                )
            ) as session,
        ):
            first = session.prepare_grid(grid())
            second = session.prepare_grid(grid(1.0))
            check(session, first, "before faults")
            image = cp.asarray(source)
            for stage in range(1, 10):
                dest = replace(destination, width=w * 8) if stage in (6, 7) else destination
                outputs = {mode: warp.WarpPlane.empty(dest) for mode in ("nearest", "bilinear")}
                arm(stage)

                def action(stage=stage, dest=dest, outputs=outputs):
                    if stage == 1:
                        return session.prepare_grid(grid())
                    if stage == 2:
                        return session.warp_geolocation(image, second, destination=metres)
                    if stage in (5, 9):
                        return session.warp_geolocation(image, first, destination=destination)
                    return session.warp_geolocation(image, second, destination=dest, out=outputs)

                reject(4 if stage in (6, 7) else 3, action)
                assert pending() == 0, f"fault {stage} did not reach its boundary"
                check(session, first, f"recover after fault {stage}")
                check(session, first, f"hit after fault {stage}", hit=True)
    else:
        print("SKIP injected preparation/projection/inverse/status/sampling/allocation failures")
    print(f"PASS {len(checks)} resident-map controls on a nondefault stream")
    return 0 if args.fault_library else 77


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--mutate-expected", action="store_true")
    parser.add_argument("--decoded-only", action="store_true")
    for name in ("library", "inverse-library", "helper-library", "fault-library"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.cpu_only:
        cpu_controls(args.mutate_expected)
    else:
        if not all((args.library, args.inverse_library, args.helper_library)):
            parser.error("GPU controls require --library, --inverse-library and --helper-library")
        return gpu_controls(args)


if __name__ == "__main__":
    exit_code = main()
    if exit_code == 0:
        release_cupy_pools()
    raise SystemExit(exit_code)
