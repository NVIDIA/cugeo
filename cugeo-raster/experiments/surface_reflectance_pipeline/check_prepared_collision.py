# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand actual-CUDA exact-content collision regression for prepared tables.

Force equal internal digests AFTER two actual immutable registrations. Exact
bytes must still distinguish the same band/resolution/spacecraft/context key.
Compare fresh native samples with the existing original-XDR model before upload
counts. This is a bounded identity fault injection, not a CUDA provider.
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from prepared_table_oracle import sample_raw
from prepared_tables import PreparedSen2CorTables
from python_tests.test_surface_reflectance_lut import fixture_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("CUGEO_GPU_HELD"):
        parser.error("Exclusive gpu_run admission required")
    import cupy as cp

    raw = fixture_bytes()
    replacement = np.frombuffer(raw, dtype=">f4").copy().reshape(4, 8, 8, 104)
    for height in range(6):
        replacement[2, :, :, 2 + height * 17] += np.float32(0.1)
        replacement[2, :, :, 12 + height * 17 : 19 + height * 17] += np.float32(0.1)
    contents = (raw, replacement.tobytes())
    stream = cp.cuda.Stream(non_blocking=True)
    points = np.array([[40, 30, 0.8, 6, 70]], np.float32)
    compared = 0
    with (
        tempfile.TemporaryDirectory() as directory,
        PreparedSen2CorTables(stream=stream) as owner,
    ):
        resources = []
        for index, content in enumerate(contents):
            path = Path(directory) / f"table-{index}.atm"
            path.write_bytes(content)
            resources.append(owner.register(path, hashlib.sha256(content).hexdigest()))
        for token in resources:
            owner._sources.get(token).digest = "f" * 64
        for token, content in zip(resources, contents):
            with (
                owner.borrow(
                    token, band="B04", resolution=10, spacecraft="S2B"
                ) as lease,
                stream,
            ):
                coordinates = dict(
                    zip(
                        (
                            "visibility_km",
                            "solar_zenith_deg",
                            "elevation_km",
                            "view_zenith_deg",
                            "relative_azimuth_deg",
                        ),
                        (cp.asarray(points[:, i][None, :]) for i in range(5)),
                    )
                )
                out = tuple(cp.empty((1, 1), cp.float32) for _ in range(6))
                lease.sample(**coordinates, out=out, stream=stream.ptr)
                actual = np.array([array.get(stream=stream)[0] for array in out]).T
                expected = sample_raw(
                    content, band="B04", resolution=10, coordinates=points
                )
                assert expected.size > 0 and np.isfinite(expected).all()
                compared += expected.size
                print(json.dumps({"compared_before_assert": compared}), flush=True)
                np.testing.assert_allclose(actual, expected, rtol=8e-7, atol=2e-6)
        observed = owner.receipt()
        assert (
            observed["uploads_completed"] == 2 and observed["source_verifications"] == 2
        )
    closed = owner.receipt()
    assert (
        closed["retained_bytes"]
        == closed["source_bytes"]
        == closed["live_borrows"]
        == 0
    )
    args.output.write_text(
        json.dumps(
            {
                "passed": True,
                "independent_values_compared": compared,
                "actual_source_sha256": [
                    hashlib.sha256(raw).hexdigest() for raw in contents
                ],
                "forced_internal_digest": "f" * 64,
                "observed": observed,
                "closed": closed,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
