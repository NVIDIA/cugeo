# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Receipt and accounting checks of the resident pipeline.

These checks compare a run receipt with its declared inputs, native resource
budgets and requested operations. They establish no numerical pixel values.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def check_geometry_receipt(receipt, c):
    """Check the README's native resource staging and zero output-field uploads."""
    import hashlib

    from reference_geometry import preparation_staging_bytes

    resources = c["geometry"]["resource_sha256"]
    if not resources or receipt["resources"] != resources:
        raise ValueError("Native geometry resource inventory differs")
    for name, digest in resources.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Native geometry resource changed: {name}")
    if (
        receipt["geometry_field_h2d_bytes"] != 0
        or receipt["staging_bytes"]
        != preparation_staging_bytes(c)
        or receipt["safe"] != str(Path(c["l1c"]).resolve())
        or receipt["solar_policy"] != c["geometry"].get("solar", "spatial")
        or receipt["viewing_policy"]
        != ("per-band detector nodes" if c["geometry"].get("viewing", "mean") == "nodal"
            else "per-band L1C means")
        or receipt["viewing_detector"]
        != (c["geometry"].get("detector")
            if c["geometry"].get("viewing", "mean") == "nodal" else None)
        or receipt["dem_interpolation"]
        != c["geometry"].get("dem_interpolation", "bilinear")
        or receipt["constant_altitude_m"] != c["geometry"].get("constant_altitude_m")
        or receipt["hgt_cells"] != c["geometry"]["hgt_cells"]
    ):
        raise ValueError("Native geometry preparation accounting or policy differs")
    window = receipt["source_window_shape"]
    if len(window) != 2 or any(type(v) is not int or v <= 0 for v in window):
        raise ValueError("Invalid declared source window")
    capacity = int(np.prod(window))
    halo_pixels = (c["destination"]["height"] + 2) * (c["destination"]["width"] + 2)
    if receipt["source_window_capacity"] != capacity or receipt[
        "prepared_maximum_rows"
    ] != max(capacity, halo_pixels):
        raise ValueError(
            "Prepared capacity must follow source windows and destination halo"
        )
    # The native API declares seven/two double planes and three/one status planes.
    # Independent dtype sizes establish their byte budget, including alignment.
    full = halo_pixels * (
        7 * np.dtype("float64").itemsize + 3 * np.dtype("uint8").itemsize
    )
    solar = capacity * (2 * np.dtype("float64").itemsize + np.dtype("uint8").itemsize)
    if receipt["scratch_bytes"] != ((max(full, solar) + 7) // 8) * 8:
        raise ValueError("Geometry scratch differs from declared native buffer budget")
    band = c["calibration"]["band"]
    if (
        c["geometry"].get("solar", "spatial") == "spatial"
        and c["geometry"].get("source_solar", "l1b") == "l1c"
    ):
        source = receipt["source_illumination"][band]
        height, width = c["source_shape"]
        rows, columns = window
        if (
            list(source["shape"]) != [height, width]
            or source["output_bytes"] != height * width * np.dtype("float32").itemsize
            or source["maximum_window_pixels"]
            != min(rows, height) * min(columns, width)
            or source["windows"]
            != len(range(0, height, rows)) * len(range(0, width, columns))
        ):
            raise ValueError(
                "Source illumination allocation or window coverage differs"
            )
    elif band in receipt["source_illumination"]:
        raise ValueError("Unused L1C source illumination was evaluated")


def check_preparation(receipt, configs, band_receipts):
    """Check one common native owner and the separate field/LUT budgets."""
    groups = receipt["correction_preparation"]
    if len(groups) != 1 or sorted(groups[0]["bands"]) != sorted(configs):
        raise ValueError("Common native preparation must cover every band once")
    group = groups[0]
    for c in configs.values():
        check_geometry_receipt(group, c)
    if group["terrain_illumination_preparations"] != int(
        receipt["correction"] != "flat"
    ):
        raise ValueError("Common illumination must be prepared once")
    if "prepared_tables" not in receipt:
        if receipt["ddv_staging_h2d_bytes"] != {
            "elevation_km": 0,
            "retrieval_luts": 2 * 172032,
        }:
            raise ValueError("DDV upload accounting differs")
        return
    retrieval = receipt["retrieval_tables"]["work"]
    if receipt["ddv_staging_h2d_bytes"] != {
        "elevation_km": 0,
        "retrieval_luts": retrieval["upload_bytes"],
    }:
        raise ValueError("DDV upload accounting differs")
    root = receipt["prepared_tables"]["work"]
    band_work = [band_receipts[b]["prepared_tables"]["work"] for b in configs]
    for name in (
        "uploads_completed",
        "upload_bytes",
        "parses_completed",
        "samples_completed",
        "ddv_completed",
        "hits",
        "misses",
    ):
        if root[name] != retrieval[name] + sum(work[name] for work in band_work):
            raise ValueError(
                "Prepared table work does not partition into retrieval/bands"
            )
    if "closed" in receipt["prepared_tables"]:
        keys = {
            (c["hashes"]["lut"].lower(), b, c["resolution"], c["spacecraft"])
            for b, c in configs.items()
        }
        keys.update(
            (
                configs["B12"]["hashes"]["lut"].lower(),
                b,
                20,
                configs["B12"]["spacecraft"],
            )
            for b in ("B04", "B12")
        )
        if root["uploads_completed"] != len(keys):
            raise ValueError(
                "Cold retained workload did not prepare each demanded key once"
            )


def check_operation_receipt(run, demand):
    """Check LUT, transfer, selected warp and terrain resource evidence."""
    expected_uploads = (
        len(demand.resampling)
        if run["ordering"] == "source-first" or "visibility" in run
        else 1
    )
    observed = run["operations"]
    if "prepared_tables" in run:
        work = run["prepared_tables"]["work"]
        if (
            len(observed["lut_uses"]) != expected_uploads
            or work["samples_completed"] != expected_uploads
            or work["upload_bytes"] != run["explicit_lut_h2d_bytes"]
        ):
            raise ValueError("Prepared LUT use/accounting differs")
        expected_uploads = work["uploads_completed"]
    if (
        run["spatial_geometry"]["terrain_illumination_preparations"]
        != int(run["correction"] != "flat")
        or run["field_h2d_bytes"] != {}
        or run["explicit_field_h2d_bytes"] != 0
        or len(observed["lut_uploads"]) != expected_uploads
        or run["explicit_lut_h2d_bytes"]
        != sum(v["bytes"] for v in observed["lut_uploads"])
        or any(v["bytes"] != 172032 for v in observed["lut_uploads"])
        or observed["toa_warp_modes"] != [list(demand.resampling)]
        or observed["surface_warp_modes"]
        != (
            [[mode] for mode in demand.resampling]
            if run["ordering"] == "source-first"
            else []
        )
    ):
        raise ValueError("Selected operation/accounting differs")
