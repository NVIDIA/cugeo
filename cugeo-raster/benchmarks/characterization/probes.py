# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fast correctness probes that attach executable evidence to ledger rows."""

from __future__ import annotations

from cugeo.raster.windows import Window as _WindowValue

from affine import Affine

import hashlib
import pathlib
from typing import Any

import numpy as np

from .common import (
    ROOT,
    atomic_write_json,
    environment_identity,
    repository_identity,
    sha256_file,
    utc_now,
)


FIXTURE = ROOT / "tests/data/sentinel2_bgr_10m_1001x1001.tif"


def _array_hash(value: Any) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def run_focused_probes(
    output: pathlib.Path,
    *,
    features: list[str],
    data_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    import cugeo.raster

    fixture_hash = sha256_file(FIXTURE)
    rows: list[dict[str, Any]] = []

    with cugeo.raster.open(FIXTURE) as dataset:
        metadata = dataset.info
        if metadata["backend"] != "native-tiff" or metadata["image_count"] < 1:
            raise RuntimeError("native metadata probe selected an unexpected parser")
        rows.append(
            {
                "row_id": "tiff.metadata.native",
                "status": "passed",
                "correctness": "passed",
                "fallback": False,
                "fixture_sha256": fixture_hash,
                "evidence": "fixture-qualified",
                "receipt": {"backend": metadata["backend"], "schema_version": metadata["schema_version"]},
            }
        )
        plan = dataset.plan_read(_WindowValue(10, 20, 3, 2))
        pixels = np.empty((3, 2, 3), dtype=np.uint16)
        dataset.read(window=_WindowValue(10, 20, 3, 2), out=pixels)
        expected = np.array(
            [
                [[809, 555, 335], [816, 554, 329], [815, 556, 341]],
                [[803, 555, 330], [801, 550, 331], [791, 543, 333]],
            ],
            dtype=np.uint16,
        ).transpose(2, 0, 1)
        if not np.array_equal(pixels, expected):
            raise RuntimeError("native TIFF probe differs from the immutable fixture oracle")
        if plan["backend"] != "native-tiff-uncompressed" or not plan["executable"]:
            raise RuntimeError("native TIFF probe selected an unexpected read route")
        rows.append(
            {
                "row_id": "tiff.read.host.uncompressed",
                "status": "passed",
                "correctness": "passed",
                "fallback": False,
                "fixture_sha256": fixture_hash,
                "evidence": "fixture-qualified",
                "output_sha256": _array_hash(pixels),
                "receipt": plan,
            }
        )

    source = np.arange(3 * 5 * 3, dtype=np.uint16).reshape(5, 3, 3).transpose(2, 0, 1)
    expected_layout = np.ascontiguousarray(source)
    copied = cugeo.raster.copy_layout(source)
    if not np.array_equal(copied.array, expected_layout):
        raise RuntimeError("layout-copy probe differs from NumPy materialization")
    rows.append(
        {
            "row_id": "layout.copy.host",
            "status": "passed",
            "correctness": "passed",
            "fallback": False,
            "fixture_sha256": _array_hash(source),
            "evidence": "runtime-qualified",
            "output_sha256": _array_hash(copied.array),
            "receipt": {
                "backend": copied.receipt.backend,
                "path": copied.receipt.path,
                "conversion_bytes": copied.receipt.conversion_bytes,
            },
        }
    )

    warp = cugeo.raster.AffineWarp(source.shape, source.shape, source.dtype, Affine.from_gdal(*(0, 1, 0, 0, 0, 1)))
    try:
        warped, valid, status = warp.warp(source, return_status=True)
        if not np.array_equal(warped, source) or not np.all(valid) or np.any(status):
            raise RuntimeError("affine identity probe failed")
        rows.append(
            {
                "row_id": "affine.sample.host",
                "status": "passed",
                "correctness": "passed",
                "fallback": False,
                "fixture_sha256": _array_hash(source),
                "evidence": "runtime-qualified",
                "output_sha256": _array_hash(warped),
                "validity_sha256": _array_hash(valid),
                "status_sha256": _array_hash(status),
                "receipt": warp.explain(),
            }
        )
    finally:
        warp.close()

    plan = cugeo.raster.TemporalComposite(
        (2, 3),
        bands=2,
        dtype=np.uint16,
        reducer=cugeo.raster.Reducer.last_valid(fill=65535, provenance=True),
    )
    with plan.host_session() as session:
        session.accumulate(
            np.arange(12, dtype=np.uint16).reshape(2, 3, 2).transpose(2, 0, 1),
            validity=np.array([[True, False, True], [True, True, False]]),
            scene_id=100,
            timestamp=1_700_000_000,
        )
        session.accumulate(
            np.full((2, 2, 3), 99, dtype=np.uint16),
            validity=np.array([[False, True, True], [False, True, True]]),
            scene_id=200,
            timestamp=1_700_086_400,
        )
        result = session.finalize()
    expected = np.array(
        [[[0, 1], [99, 99], [99, 99]], [[6, 7], [99, 99], [99, 99]]],
        dtype=np.uint16,
    ).transpose(2, 0, 1)
    if not np.array_equal(result.data, expected):
        raise RuntimeError("temporal last-valid probe differs from independent expectation")
    provenance = np.stack((result.scene_id, result.scene_ordinal), axis=-1)
    rows.append(
        {
            "row_id": "temporal.reduce.host",
            "status": "passed",
            "correctness": "passed",
            "fallback": False,
            "fixture_sha256": _array_hash(source),
            "evidence": "runtime-qualified",
            "output_sha256": _array_hash(result.data),
            "validity_sha256": _array_hash(result.validity),
            "status_sha256": _array_hash(result.status),
            "provenance_sha256": _array_hash(provenance),
            "receipt": result.receipt,
        }
    )

    report = {
        "schema_version": 1,
        "packet_type": "focused-probes",
        "measured_at": utc_now(),
        "identity": repository_identity(features),
        "environment": environment_identity(data_root),
        "rows": rows,
    }
    atomic_write_json(output, report)
    return report
