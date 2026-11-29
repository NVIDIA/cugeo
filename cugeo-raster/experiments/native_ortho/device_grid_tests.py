# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand resident preparation and independent analytic image controls.

Run under GPU admission with --library, --inverse-library, --helper-library and
--output. Checks exact pixels/status/validity, stream readiness, snapshot lifetime,
partial lattice edges, nodata/nonfinite geometry and native pointer admission.
"""

import argparse
import ctypes as ct
import json
from pathlib import Path

import cupy as cp
import numpy as np
from cupy_test_cleanup import release_cupy_pools
from check_map_reuse import cpu_controls
from split_profile import grid_download_bytes
from warp import Destination, RegisteredGeolocationGrid, WarpError, WarpSession, _Grid, _GridReceipt
from warp_tests import sample


def identity_oracle(source, destination, shape, offset, step, mode):
    """Analytic identity chart restricted to its closed registered outer bands."""
    end = np.array(offset) + np.array(step) * shape[::-1]
    lo, hi = np.minimum(offset, end), np.maximum(offset, end)
    pixels = np.empty((destination.height, destination.width), np.float32)
    statuses = np.empty(pixels.shape, np.uint8)
    c, dx, _, f, _, dy = destination.transform
    for row, col in np.ndindex(pixels.shape):
        x, y = c + dx * (col + 0.5), f + dy * (row + 0.5)
        if not (lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]):
            pixels[row, col], statuses[row, col] = -123.0, 1
        else:
            pixels[row, col], statuses[row, col] = sample(source, x, y, mode, None, -123.0)
    return pixels, statuses


def classification_cases():
    """Hole precedence and unresolved registration, with input-derived images."""
    source = np.arange(35, dtype=np.float32).reshape(5, 7)
    destination = Destination(19, 17, (-1.0, 0.75, 0.0, -1.0, 0.0, 0.75), "EPSG:4326")
    for name, offset, step in (
        ("hole_nan", (0.0, 0.0), (2.0, 1.6)),
        ("subnormal_step", (0.0, 0.0), (5e-324, 1.6)),
        ("large_offset", (1e308, 0.0), (1e308, 1.6)),
    ):
        longitude, latitude = np.meshgrid(np.arange(3) * 2.0, np.arange(3) * 1.6)
        expected = {}
        for mode in ("nearest", "bilinear"):
            if name == "hole_nan":
                pixels, statuses = identity_oracle(
                    source, destination, longitude.shape, offset, step, mode
                )
                for row, col in np.ndindex(statuses.shape):
                    x, y = -1.0 + 0.75 * (col + 0.5), -1.0 + 0.75 * (row + 0.5)
                    if x < step[0] and y < step[1]:
                        pixels[row, col], statuses[row, col] = -123.0, 1
            else:
                if name == "large_offset":
                    assert not np.isfinite(offset[0] + step[0])
                # WARP.md keeps uncertifiable registration unresolved, not empty.
                pixels = np.full((destination.height, destination.width), -123.0, np.float32)
                statuses = np.full(pixels.shape, 3, np.uint8)
            expected[mode] = pixels, statuses
        if name == "hole_nan":
            longitude[0, 0], latitude[0, 0] = -999.0, np.nan
        yield name, longitude, latitude, offset, step, destination, expected


def reject(code, action):
    try:
        action()
    except WarpError as error:
        assert error.code == code, (error.code, code)
    else:
        raise AssertionError(f"expected private warp code {code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "inverse-library", "helper-library"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--mutate-expected", action="store_true")
    parser.add_argument("--fault-library", type=Path)
    args = parser.parse_args()
    if args.cpu_only:
        cpu_controls(args.mutate_expected)
        for route, expected in (("device", 0), ("host", 48)):
            job = {
                "nodes": 3,
                "grid_preparation": {"preparation": route, "grid_d2h_bytes": expected},
            }
            assert grid_download_bytes([job]) == expected
            job["grid_preparation"]["grid_d2h_bytes"] += 1
            try:
                grid_download_bytes([job])
            except AssertionError:
                pass
            else:
                raise AssertionError("incorrect transfer receipt accepted")
        for jobs in ([], [{}], [{"grid_preparation": {"preparation": "unknown"}}]):
            try:
                grid_download_bytes(jobs)
            except (AssertionError, KeyError):
                pass
            else:
                raise AssertionError("missing/unknown preparation receipt accepted")
        source = np.arange(4, dtype=np.float32).reshape(2, 2)
        destination = Destination(2, 2, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), "EPSG:4326")
        for mode in ("nearest", "bilinear"):
            for offset, step in (((0.0, 0.0), (1.0, 1.0)), ((2.0, 2.0), (-1.0, -1.0))):
                pixels, statuses = identity_oracle(source, destination, (2, 2), offset, step, mode)
                np.testing.assert_array_equal(pixels, source)
                np.testing.assert_array_equal(statuses, np.zeros((2, 2), np.uint8))
            pixels, statuses = identity_oracle(
                source, destination, (2, 2), (1.0, 0.0), (1.0, 1.0), mode
            )
            np.testing.assert_array_equal(pixels, [[-123.0, 1.0], [-123.0, 3.0]])
            np.testing.assert_array_equal(statuses, [[1, 0], [1, 0]])
        args.output.write_text(
            json.dumps({"cpu_oracle_and_abi": True, "gpu_executed": False}) + "\n"
        )
        return
    if not all((args.library, args.inverse_library, args.helper_library)):
        parser.error("GPU controls require all three native library paths")
    stream = cp.cuda.Stream(non_blocking=True)
    options = {
        "library": args.library,
        "inverse_library": args.inverse_library,
        "helper_library": args.helper_library,
        "stream": stream,
    }
    checked = 0
    with stream, WarpSession(**options) as session:
        values = np.random.default_rng(7).uniform(-1e4, 1e4, (11, 13)).astype(np.float32)
        image = cp.asarray(values)
        for shape in ((2, 2), (3, 4), (5, 7), (8, 9), (17, 19)):
            for center in (False, True):
                for step, offset in (
                    ((2.25, 1.75), (-0.125, -0.25)),
                    ((-2.25, -1.75), (13.125, 11.25)),
                    ((1.0, 1.0), (2.0**-53, 0.0)),
                ):
                    y, x = np.indices(shape, dtype=np.float64)
                    sx = offset[0] + step[0] * (x + 0.5 * center)
                    sy = offset[1] + step[1] * (y + 0.5 * center)
                    for nonlinear in (False, True):
                        for special in (
                            "finite",
                            "hole",
                            "nan",
                            "infinity",
                            "subnormal",
                            "overflow",
                        ):
                            if nonlinear:
                                longitude = 20.0 + 0.01 * sx + 0.001 * sy + 0.00001 * sx * sy
                                latitude = 30.0 + 0.002 * sx + 0.01 * sy - 0.00001 * sx * sy
                                destination = Destination(
                                    19,
                                    17,
                                    (19.98, 0.01, 0.0, 29.98, 0.0, 0.01),
                                    "EPSG:4326",
                                )
                            else:
                                longitude, latitude = sx.copy(), sy.copy()
                                destination = Destination(
                                    19,
                                    17,
                                    (-1.0, 0.75, 0.0, -1.0, 0.0, 0.75),
                                    "EPSG:4326",
                                )
                            nodata = None
                            if special != "finite":
                                longitude = longitude.copy()
                                longitude[0, 0] = {
                                    "hole": -999.0,
                                    "nan": np.nan,
                                    "infinity": np.inf,
                                    "subnormal": np.nextafter(0.0, 1.0),
                                    "overflow": 1e308,
                                }[special]
                                if special == "hole":
                                    nodata = -999.0
                            producer = cp.cuda.Stream(non_blocking=True)
                            with producer:
                                gx, gy = cp.asarray(longitude), cp.asarray(latitude)
                                event = cp.cuda.Event(disable_timing=True)
                                event.record(producer)
                            grid = RegisteredGeolocationGrid(
                                gx,
                                gy,
                                image.shape,
                                offset,
                                step,
                                convention="pixel_center" if center else "pixel_corner",
                                x_nodata=nodata,
                            )
                            with (
                                session.prepare_grid(
                                    grid, producer_event=event, device=False
                                ) as host,
                                session.prepare_grid(grid, producer_event=event) as device,
                            ):
                                assert host.receipt["grid_d2h_bytes"] == gx.nbytes + gy.nbytes
                                assert device.receipt["grid_d2h_bytes"] == 0
                                # WARP.md defines preparation buffer/transfer accounting.
                                axis_bytes = (sum(shape) - 2) * 24
                                cell_bytes = (shape[0] - 1) * (shape[1] - 1) * 200
                                assert device.receipt["h2d_bytes"] == axis_bytes
                                spatial_nodes = 2 * (shape[0] - 1) * (shape[1] - 1) - 1
                                assert (
                                    device.receipt["temporary_device_bytes"]
                                    > axis_bytes + 12 * spatial_nodes
                                )
                                assert device.receipt["stream_synchronizations"] == 2
                                assert device.receipt["host_cell_bytes"] == 0
                                cells = (shape[0] - 1) * (shape[1] - 1)
                                assert device.receipt["device_bytes"] == (
                                    cell_bytes + 64 * spatial_nodes + 8 * (cells + 1)
                                )
                                assert host.receipt["host_cell_bytes"] == cell_bytes
                                assert host.receipt["h2d_bytes"] == host.receipt["device_bytes"]
                                a = session.warp_geolocation(
                                    image,
                                    host,
                                    destination=destination,
                                    fill=-123.0,
                                )
                                b = session.warp_geolocation(
                                    image,
                                    device,
                                    destination=destination,
                                    fill=-123.0,
                                )
                                for mode in a.planes:
                                    for name in ("pixels", "status", "validity"):
                                        left = getattr(a[mode], name).get(stream=stream)
                                        right = getattr(b[mode], name).get(stream=stream)
                                        np.testing.assert_array_equal(
                                            left.view(np.uint8),
                                            right.view(np.uint8),
                                            err_msg=str(
                                                (
                                                    shape,
                                                    center,
                                                    step,
                                                    nonlinear,
                                                    special,
                                                    mode,
                                                    name,
                                                )
                                            ),
                                        )
                                if not nonlinear and special == "finite" and step != (1.0, 1.0):
                                    for mode, plane in b.planes.items():
                                        pixels, statuses = identity_oracle(
                                            values, destination, shape, offset, step, mode
                                        )
                                        if args.mutate_expected:
                                            pixels[0, 0] += 1
                                        np.testing.assert_array_equal(
                                            plane.pixels.get(stream=stream), pixels
                                        )
                                        np.testing.assert_array_equal(
                                            plane.status.get(stream=stream), statuses
                                        )
                            checked += 1
        source = cp.arange(35, dtype=cp.float32).reshape(5, 7)
        classifications = []
        for name, longitude, latitude, offset, step, destination, expected in classification_cases():
            classified = RegisteredGeolocationGrid(
                cp.asarray(longitude), cp.asarray(latitude), source.shape, offset, step,
                convention="pixel_corner", x_nodata=-999.0 if name == "hole_nan" else None,
            )
            for device in (False, True):
                with session.prepare_grid(classified, device=device) as prepared:
                    answer = session.warp_geolocation(
                        source, prepared, destination=destination, fill=-123.0
                    )
                    for mode, plane in answer.planes.items():
                        pixels, statuses = expected[mode]
                        np.testing.assert_array_equal(
                            plane.pixels.get(stream=stream), pixels, err_msg=str((name, device, mode))
                        )
                        np.testing.assert_array_equal(
                            plane.status.get(stream=stream), statuses,
                            err_msg=str((name, device, mode)),
                        )
                        bits = np.unpackbits(plane.validity.get(stream=stream), bitorder="little")
                        np.testing.assert_array_equal(bits[:statuses.size], (statuses == 0).ravel())
            classifications.append(name)
        x, y = cp.meshgrid(cp.array([0.0, 3.5, 7.0]), cp.array([0.0, 2.5, 5.0]))
        grid = RegisteredGeolocationGrid(
            x, y, source.shape, (0.0, 0.0), (3.5, 2.5), convention="pixel_corner"
        )
        with session.prepare_grid(grid) as prepared:
            x.fill(999.0)
            y.fill(999.0)
            with session.prepare_grid(grid) as changed:
                changed_result = session.warp_geolocation(
                    source,
                    changed,
                    destination=Destination(7, 5, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), "EPSG:4326"),
                )
                assert np.all(changed_result["nearest"].status.get(stream=stream) == 1)
            result = session.warp_geolocation(
                source,
                prepared,
                destination=Destination(7, 5, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), "EPSG:4326"),
            )
            for plane in result.planes.values():
                np.testing.assert_array_equal(
                    cp.asnumpy(plane.pixels),
                    np.arange(35, dtype=np.float32).reshape(5, 7),
                )
                assert not cp.count_nonzero(plane.status).item()
            repeated = session.warp_geolocation(
                source,
                prepared,
                destination=Destination(7, 5, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), "EPSG:4326"),
            )
            assert repeated.receipt["map_reused"]
            context = cp.cuda.driver.ctxGetCurrent()
            cp.cuda.driver.ctxSetCurrent(0)
            try:
                reject(2, lambda: session.prepare_grid(grid))
            finally:
                cp.cuda.driver.ctxSetCurrent(context)
        one = Destination(1, 1, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), "EPSG:4326")
        for longitude, latitude, nodata, status in (
            (np.zeros((2, 2)), np.zeros((2, 2)), None, 1),
            (np.full((2, 2), 0.5), np.full((2, 2), 0.5), None, 3),
            (np.full((2, 2), -999.0), np.zeros((2, 2)), -999.0, 1),
            (np.full((2, 2), np.nan), np.zeros((2, 2)), None, 3),
            (
                np.array([[0.0, 1.0, 10.0, 0.0], [0.0, 1.0, 10.0, 0.0]]),
                np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
                None,
                3,
            ),
        ):
            degenerate = RegisteredGeolocationGrid(
                cp.asarray(longitude),
                cp.asarray(latitude),
                source.shape,
                (0.0, 0.0),
                (1.0, 1.0),
                convention="pixel_corner",
                x_nodata=nodata,
            )
            answer = session.warp_geolocation(source, degenerate, destination=one, fill=-123.0)
            for plane in answer.planes.values():
                assert plane.status.get(stream=stream).item() == status
                assert plane.pixels.get(stream=stream).item() == -123.0
                assert plane.validity.get(stream=stream).item() & 1 == 0
        descriptor = _Grid(
            ct.sizeof(_Grid),
            3,
            3,
            5,
            5,
            1,
            1,
            72,
            72,
            (ct.c_double * 2)(0.0, 0.0),
            (ct.c_double * 2)(1.0, 1.0),
            4326,
            0,
            0,
            1,
            0.0,
        )
        target = ct.c_void_p()
        receipt = _GridReceipt()
        receipt.size = ct.sizeof(receipt)
        try:
            session._call(
                "grid", session.handle, ct.byref(descriptor), ct.byref(target), ct.byref(receipt)
            )
        except WarpError as error:
            assert error.code == 2 and not target.value
        else:
            raise AssertionError("unbounded device pointer accepted")
    np.testing.assert_array_equal(
        result["nearest"].pixels.get(stream=stream), np.arange(35, dtype=np.float32).reshape(5, 7)
    )
    reject(2, lambda: session.prepare_grid(grid))
    fault_stages = []
    host_fault_stages = []
    if args.fault_library:
        faults = ct.CDLL(str(args.fault_library.resolve()))
        arm, pending = faults.cugeo_test_map_fail_next, faults.cugeo_test_map_pending
        arm.argtypes, arm.restype = [ct.c_int], None
        pending.argtypes, pending.restype = [], ct.c_int

        def check_identity(answer):
            expected = np.arange(35, dtype=np.float32).reshape(5, 7)
            for plane in answer.planes.values():
                np.testing.assert_array_equal(plane.pixels.get(stream=stream), expected)
                np.testing.assert_array_equal(
                    plane.status.get(stream=stream), np.zeros(expected.shape, np.uint8)
                )
                bits = np.unpackbits(plane.validity.get(stream=stream), bitorder="little")
                np.testing.assert_array_equal(bits[:expected.size], np.ones(expected.size, np.uint8))

        with stream, WarpSession(**dict(options, inverse_library=args.fault_library)) as session:
            x, y = cp.meshgrid(cp.array([0.0, 2.5, 5.0, 7.5]), cp.array([0.0, 2.5, 5.0]))
            grid = RegisteredGeolocationGrid(
                x, y, source.shape, (0.0, 0.0), (2.5, 2.5), convention="pixel_corner"
            )
            destination = Destination(7, 5, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), "EPSG:4326")

            def check_recovery(prepared, device=True):
                recovered = session.warp_geolocation(source, prepared, destination=destination)
                assert not recovered.receipt["map_reused"]
                check_identity(recovered)
                repeated = session.warp_geolocation(source, prepared, destination=destination)
                assert repeated.receipt["map_reused"]
                check_identity(repeated)
                with session.prepare_grid(grid, device=device) as retried:
                    check_identity(session.warp_geolocation(source, retried, destination=destination))

            with session.prepare_grid(grid) as prepared:
                for stage, code in ((1, 3), (6, 4), (10, 4), (15, 3), (17, 3)):
                    session.warp_geolocation(source, prepared, destination=destination)
                    arm(stage)
                    reject(code, lambda: session.prepare_grid(grid))
                    assert pending() == 0
                    fault_stages.append(stage)
                    check_recovery(prepared)
                # WARP.md defines retained and temporary requested buffer payloads.
                for stage, index_bytes, scratch_bytes, waits in (
                    (12, 15 * 64, 0, 1),
                    (13, 15 * 64, 11 * 64 + 7 * 8, 1),
                    (14, 15 * 64, 11 * (64 + 8) + 7 * 8, 2),
                    (16, 15 * 64, 11 * (64 + 8 + 4) + 7 * 8, 2),
                    (11, 0, 0, 1),
                ):
                    arm(stage)
                    with session.prepare_grid(grid) as fallback:
                        assert pending() == 0
                        fault_stages.append(stage)
                        assert fallback.receipt["indexed"] == int(index_bytes != 0)
                        assert fallback.receipt["device_bytes"] == 6 * 200 + index_bytes
                        assert fallback.receipt["temporary_device_bytes"] == 5 * 24 + scratch_bytes
                        assert fallback.receipt["h2d_bytes"] == 5 * 24
                        assert fallback.receipt["grid_d2h_bytes"] == 0
                        assert fallback.receipt["host_cell_bytes"] == 0
                        assert fallback.receipt["stream_synchronizations"] == waits
                        check_recovery(fallback)
            with session.prepare_grid(grid, device=False) as prepared:
                arm(6)
                reject(4, lambda: session.prepare_grid(grid, device=False))
                assert pending() == 0
                host_fault_stages.append(6)
                check_recovery(prepared, device=False)
                arm(10)
                with session.prepare_grid(grid, device=False) as scanned:
                    assert pending() == 0
                    host_fault_stages.append(10)
                    assert scanned.receipt["indexed"] == 0
                    assert scanned.receipt["device_bytes"] == 6 * 200
                    check_recovery(scanned, device=False)
    else:
        print("SKIP device preparation allocation/failure injection (no --fault-library)")
    args.output.write_text(
        json.dumps(
            {
                "comparisons": checked,
                "classification_cases": classifications,
                "exact": True,
                "analytic_identity": True,
                "snapshot": True,
                "invalid_pointer_rejected": True,
                "fault_controls": bool(args.fault_library),
                "fault_stages": fault_stages,
                "host_fault_stages": host_fault_stages,
            }
        )
        + "\n"
    )
    print("device grid comparisons:", checked, flush=True)
    return 0 if args.fault_library else 77


if __name__ == "__main__":
    exit_code = main()
    if exit_code == 0:
        release_cupy_pools()
    raise SystemExit(exit_code)
