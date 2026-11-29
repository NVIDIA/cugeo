# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand spatial-index controls using analytic imagery and folded grids."""

import argparse
import json
from pathlib import Path

import cupy as cp
import numpy as np
from cupy_test_cleanup import release_cupy_pools
from warp import Destination, RegisteredGeolocationGrid, WarpSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "inverse-library", "helper-library", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mutate-expected", action="store_true")
    args = parser.parse_args()
    stream = cp.cuda.Stream(non_blocking=True)
    checks = []
    with (
        stream,
        WarpSession(
            library=args.library,
            inverse_library=args.inverse_library,
            helper_library=args.helper_library,
            stream=stream,
        ) as session,
    ):
        for gh, gw in (
            (2, 2),
            (2, 257),
            (257, 2),
            (3, 11),
            (11, 3),
            (19, 29),
            (129, 257),
        ):
            height, width = 2 * (gh - 1), 2 * (gw - 1)
            rows, columns = np.indices((height, width), dtype=np.float32)
            source = cp.asarray(columns + 2 * rows)
            yy, xx = np.indices((gh, gw), dtype=np.float64)
            grid = RegisteredGeolocationGrid(
                cp.asarray(xx / 4),
                cp.asarray(yy / 4),
                source.shape,
                (0.0, 0.0),
                (2.0, 2.0),
                convention="pixel_corner",
            )
            xstep = max(1, (width - 1) // 19)
            ystep = max(1, (height - 1) // 17)
            nx, ny = min(19, width), min(17, height)
            destination = Destination(
                nx, ny, (0.0, xstep / 8, 0.0, 0.0, 0.0, ystep / 8), "EPSG:4326"
            )
            with (
                session.prepare_grid(grid, device=False) as host,
                session.prepare_grid(grid) as device,
            ):
                left = session.warp_geolocation(source, host, destination=destination)
                right = session.warp_geolocation(source, device, destination=destination)
                for mode in ("nearest", "bilinear"):
                    for field in ("pixels", "status", "validity"):
                        np.testing.assert_array_equal(
                            cp.asnumpy(getattr(left[mode], field)),
                            cp.asnumpy(getattr(right[mode], field)),
                        )
                    sx = (np.arange(nx) + 0.5) * xstep
                    sy = (np.arange(ny) + 0.5) * ystep
                    if mode == "nearest":
                        expected = np.floor(sx)[None, :] + 2 * np.floor(sy)[:, None]
                    else:
                        expected = (
                            np.clip(sx - 0.5, 0, width - 1)[None, :]
                            + 2 * np.clip(sy - 0.5, 0, height - 1)[:, None]
                        )
                    if args.mutate_expected:
                        expected[0, 0] += 1
                    np.testing.assert_array_equal(
                        cp.asnumpy(right[mode].pixels), expected.astype(np.float32)
                    )
                    np.testing.assert_array_equal(cp.asnumpy(right[mode].status), 0)
                    validity = np.unpackbits(cp.asnumpy(right[mode].validity), bitorder="little")
                    np.testing.assert_array_equal(validity[: nx * ny], 1)
            checks.append(
                {
                    "shape": [gh, gw],
                    "oracle": "analytic affine coordinates and linear image",
                }
            )

        for shape in ((3, 5), (17, 19), (31, 33)):
            gh, gw = shape
            yy, xx = np.indices(shape, dtype=np.float64)
            longitude = np.where((xx.astype(np.int64) % 2) == 0, 0.0, 4.0)
            latitude = yy / 4
            source = cp.ones((2 * (gh - 1), 2 * (gw - 1)), dtype=cp.float32)
            grid = RegisteredGeolocationGrid(
                cp.asarray(longitude),
                cp.asarray(latitude),
                source.shape,
                (0.0, 0.0),
                (2.0, 2.0),
                convention="pixel_corner",
            )
            destination = Destination(
                13, 7, (0.125, 0.25, 0.0, 0.03125, 1 / 128, 1 / 64), "EPSG:4326"
            )
            with (
                session.prepare_grid(grid, device=False) as host,
                session.prepare_grid(grid) as device,
            ):
                left = session.warp_geolocation(source, host, destination=destination, fill=-123.0)
                right = session.warp_geolocation(
                    source, device, destination=destination, fill=-123.0
                )
                for mode in ("nearest", "bilinear"):
                    np.testing.assert_array_equal(cp.asnumpy(right[mode].status), 3)
                    np.testing.assert_array_equal(cp.asnumpy(right[mode].pixels), -123.0)
                    validity = np.unpackbits(cp.asnumpy(right[mode].validity), bitorder="little")
                    np.testing.assert_array_equal(
                        validity[: destination.width * destination.height], 0
                    )
                    for field in ("pixels", "status", "validity"):
                        np.testing.assert_array_equal(
                            cp.asnumpy(getattr(left[mode], field)),
                            cp.asnumpy(getattr(right[mode], field)),
                        )
            checks.append(
                {
                    "shape": list(shape),
                    "oracle": "multiple distinct source roots in repeated folded cells",
                }
            )

        for gh, gw, edge in ((257, 257, 0), (257, 257, -1), (84, 138, -1)):
            yy, xx = np.indices((gh, gw), dtype=np.float64)
            xx[edge, :] = np.nan
            source = cp.ones((gh - 1, gw - 1), dtype=cp.float32)
            grid = RegisteredGeolocationGrid(
                cp.asarray(xx),
                cp.asarray(yy),
                source.shape,
                (0.0, 0.0),
                (1.0, 1.0),
                convention="pixel_corner",
            )
            destination = Destination(
                3, 2, (gw / 3, 0.25, 0.0, gh / 3, 0.0, 0.25), "EPSG:4326"
            )
            for device in (False, True):
                with session.prepare_grid(grid, device=device) as prepared:
                    result = session.warp_geolocation(
                        source, prepared, destination=destination, fill=-123.0
                    )
                    expected_counts = [0] * 7
                    expected_counts[5] = destination.width * destination.height
                    np.testing.assert_array_equal(
                        result.receipt["inverse_status_counts"], expected_counts
                    )
                    for mode in ("nearest", "bilinear"):
                        np.testing.assert_array_equal(cp.asnumpy(result[mode].status), 3)
                        np.testing.assert_array_equal(cp.asnumpy(result[mode].pixels), -123.0)
                        validity = np.unpackbits(
                            cp.asnumpy(result[mode].validity), bitorder="little"
                        )
                        np.testing.assert_array_equal(
                            validity[: destination.width * destination.height], 0
                        )
            checks.append(
                {
                    "shape": [gh, gw],
                    "nan_row": edge,
                    "oracle": "unmarked NaN row prevents a certified unique inverse",
                }
            )
    args.output.write_text(
        json.dumps({"passed": True, "tier": "on demand", "checks": checks}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
    release_cupy_pools()
