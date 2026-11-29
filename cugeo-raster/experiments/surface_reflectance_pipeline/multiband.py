# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-only multiband TOA staging, shared DDV and selected final correction."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cupy as cp
import numpy as np
from cugeo.raster.extensions.sentinel2.surface_reflectance import visibility_workspace_bytes
from geometry import NativeGeometry
from lut_resources import LutResources, work_delta
from operation import _Operation
from prepared_tables import PreparedSen2CorTables
from resource_identity import checked_inputs
from run import (
    DEFAULT_OUTPUT_DEMAND,
    GranuleSession,
    OutputDemand,
    correct_planes,
    demand_arguments,
    operations,
    sha,
    source_first_correct,
    source_hashes,
    stage_toa,
    validate_band_inputs,
    validate_demand,
)


def validate(configs, demand, correction, ordering):
    validate_demand(demand, correction, ordering)
    if correction not in ("terrain", "adjacency", "sequential", "weak-brdf"):
        raise ValueError("Unsupported multiband correction")
    if ordering == "source-first" and correction != "terrain":
        raise ValueError("Source-first multiband correction supports terrain maps only")
    by_band = {c["calibration"]["band"]: c for c in configs}
    if len(by_band) != len(configs) or not {"B04", "B8A", "B12"} <= by_band.keys():
        raise ValueError("Unique bands including B04/B8A/B12 are required")
    red = by_band["B04"]
    for c in configs:
        if any(
            c[k] != red[k]
            for k in ("destination", "spacecraft", "l1c", "geometry", "visibility_km")
        ) or any(c["paths"][k] != red["paths"][k] for k in ("granule", "dem")) or tuple(
            c.get("l1c_neighbors", ())
        ) != tuple(red.get("l1c_neighbors", ())):
            raise ValueError(
                "Bands must share a granule, grid and atmospheric geometry policy"
            )
        if Path(c["paths"]["lut"]).name != Path(red["paths"]["lut"]).name:
            raise ValueError("Bands must use the same atmospheric preset")
        if c["geometry"].get("solar", "spatial") == "mean" and any(
            c[k] != red[k]
            for k in ("solar_zenith_deg", "solar_azimuth_deg", "illumination")
        ):
            raise ValueError("Mean solar controls differ")
    if by_band["B12"]["resolution"] not in (20, 60):
        raise ValueError("DDV requires a declared 20/60 m B12 LUT resource")
    return by_band


def run_multiband(
    configurations,
    *,
    decoded_bands,
    stream,
    session_library,
    inverse_library,
    helper_library,
    grid_step=64,
    correction="sequential",
    ordering="ortho-first",
    output_demand=DEFAULT_OUTPUT_DEMAND,
    lut_resources=None,
    input_resources=None,
    physical_resources=None,
    surface_resources=None,
):
    """Return completed owned products, grids and receipts for one common grid.

    Demand and common-grid/atmosphere policy validate before creating resources.
    TOA staging feeds per-requested-mode B04/B8A/B12 DDV without a baseline final
    correction. Source-first preserves terrain coefficients and source inversion.
    decoded_bands maps each selected band to caller-owned (source, quality)
    arrays following stage_toa() storage and stream rules. Keep the mapping and
    its storage live through completion. This function performs no imagery I/O.
    All arrays survive granule/geometry closure. Diagnostics do not imply modes
    or encoding. Calls are serial on the supplied explicit nondefault stream.
    """
    validate_demand(output_demand, correction, ordering)
    configs = tuple(configurations)
    by_band = validate(configs, output_demand, correction, ordering)
    if set(decoded_bands) != set(by_band):
        raise ValueError("Decoded bands must match the selected configuration bands")
    for band, c in by_band.items():
        validate_band_inputs(c, *decoded_bands[band])
        input_resources = checked_inputs(c, input_resources)
    red = by_band["B04"]
    tick = time.monotonic()
    observed = {band: operations() for band in by_band}
    owns_tables = lut_resources is None
    with stream, _Operation(stream) as operation:
        if owns_tables:
            tables = operation.enter_context(PreparedSen2CorTables(stream=stream))
            lut_resources = LutResources(tables)
        lut_resources.validate_stream(stream)
        tables_before = lut_resources.tables.receipt()
        if owns_tables:
            lut_resources.register(configs)
        else:
            for c in configs:
                lut_resources.verify(c)
        owner = operation.enter_context(
            GranuleSession(
                configs,
                stream=stream,
                session_library=session_library,
                inverse_library=inverse_library,
                helper_library=helper_library,
                grid_step=grid_step,
                physical_resources=physical_resources,
            )
        )

        geometry = operation.enter_context(
            NativeGeometry(
                red,
                stream=stream,
                detector=owner.detector,
                input_resources=input_resources,
                surface_resources=surface_resources,
            )
        )
        operation.keep((geometry, owner, lut_resources))
        band_grids = {band: operation.enter_context(_Operation(stream)) for band in by_band}
        staged = operation.keep({})
        for band, c in by_band.items():
            staged[band] = stage_toa(
                c,
                source=decoded_bands[band][0],
                quality=decoded_bands[band][1],
                stream=stream,
                geometry=geometry,
                granule_session=owner,
                prepared_grids=band_grids[band],
                lut_resources=lut_resources,
                operation=operation,
                input_resources=input_resources,
                grid_step=grid_step,
                output_demand=output_demand,
            )
            if ordering != "source-first":
                band_grids[band].close()
        owner.close_physical()
        source_warp = owner.warp if ordering == "source-first" else None
        if source_warp is None:
            owner.close()
        for band in by_band:
            observed[band]["toa_warp_modes"].append(list(staged[band][0]))
        shape = (red["destination"]["height"], red["destination"]["width"])
        pixel = red["destination"]["transform"][1]
        coordinates = operation.keep(geometry.coordinates("B04"))
        workspace = operation.empty((1, visibility_workspace_bytes(shape, pixel)), cp.uint8)
        visibility = operation.keep({})
        outputs = operation.keep({band: {} for band in by_band})
        retrieval_before = lut_resources.tables.receipt()
        retrieval_observed = operations()
        borrows = operation.enter_context(_Operation(stream))
        tables = {
            band: borrows.enter_context(
                lut_resources.borrow(
                    by_band["B12"],
                    band=band,
                    resolution=20,
                    observed=retrieval_observed,
                )
            )
            for band in ("B04", "B12")
        }
        for mode in output_demand.resampling:
            result = lut_resources.tables.retrieve_visibility(
                *(staged[b][0][mode]["toa"] for b in ("B04", "B8A", "B12")),
                red_lut=tables["B04"],
                swir_lut=tables["B12"],
                **coordinates,
                red_irradiance=red["calibration"]["solar_irradiance"],
                swir_irradiance=by_band["B12"]["calibration"]["solar_irradiance"],
                initial_km=red["visibility_km"],
                pixel_size_m=pixel,
                out=operation.empty(shape, cp.float32),
                support=operation.empty(shape, cp.uint8),
                workspace=workspace,
                stream=stream.ptr,
            )
            visibility[mode] = operation.keep(result)
        borrows.close()
        del tables
        retrieval_receipt = lut_resources.receipt(retrieval_before)
        band_table_work = {
            band: work_delta(tables_before, tables_before) for band in by_band
        }
        pending_correction = None
        for mode in output_demand.resampling:
            result = visibility[mode]
            for band, c in by_band.items():
                before = lut_resources.tables.receipt()
                planes, grid, prepared, _ = staged[band]
                if ordering == "source-first":
                    corrected = {
                        mode: source_first_correct(
                            c,
                            planes[mode],
                            grid,
                            mode=mode,
                            visibility=result.field,
                            correction=correction,
                            stream=stream,
                            geometry=geometry,
                            warp=source_warp,
                            prepared=prepared,
                            output_demand=output_demand,
                            observed=observed[band],
                            lut_resources=lut_resources,
                            operation=operation,
                        )
                    }
                else:
                    current_correction = operation.enter_context(_Operation(stream))
                    corrected, _ = correct_planes(
                        c,
                        {mode: planes[mode]},
                        visibility=result.field,
                        correction=correction,
                        stream=stream,
                        geometry=geometry,
                        output_demand=output_demand,
                        observed=observed[band],
                        lut_resources=lut_resources,
                        operation=current_correction,
                    )
                    if pending_correction is not None:
                        pending_correction.completed()
                        operation.release(pending_correction)
                    pending_correction = current_correction
                outputs[band].update(corrected)
                if mode == output_demand.resampling[-1]:
                    band_grids[band].close()
                delta = work_delta(before, lut_resources.tables.receipt())
                for name, count in delta.items():
                    band_table_work[band][name] += count
        stream.synchronize()
        operation.completed()
        if pending_correction is not None:
            pending_correction.completed()
            operation.release(pending_correction)
        seconds = time.monotonic() - tick
        band_receipts = {}
        for band, c in by_band.items():
            _, _, _, receipt = staged[band]
            receipt.update(
                input=c,
                ordering=ordering,
                correction=correction,
                output_demand=asdict(output_demand),
                operations=observed[band],
                staging_processing_seconds=receipt.pop("processing_seconds"),
                staging_boundary=(
                    "Caller-decoded device inputs, physical nodes/calibration and selected "
                    "provisional TOA; input decoding, final correction and encoding excluded"
                ),
                geometry_preparation_owned=False,
                physical_preparation_owned=False,
                explicit_lut_h2d_bytes=sum(
                    v["bytes"] for v in observed[band]["lut_uploads"]
                ),
                lut=observed[band]["lut_uses"][0]["provenance"],
                prepared_tables={"work": band_table_work[band]},
                spatial_geometry=dict(geometry.receipt),
                visibility={mode: v.provenance for mode, v in visibility.items()},
                source_sha256=source_hashes(),
            )
            band_receipts[band] = receipt
        receipt = {
            "bands": list(by_band),
            "processing_seconds": seconds,
            "physical_preparation": owner.receipt,
            "correction": correction,
            "output_demand": asdict(output_demand),
            "ordering": ordering,
            "ddv_staging_h2d_bytes": {
                "elevation_km": 0,
                "retrieval_luts": retrieval_receipt["work"]["upload_bytes"],
            },
            "retrieval_tables": {**retrieval_receipt, "operations": retrieval_observed},
            "prepared_tables": lut_resources.receipt(tables_before),
            "correction_preparation": [{"bands": list(by_band), **geometry.receipt}],
            "visibility": {mode: v.provenance for mode, v in visibility.items()},
            "band_receipts": band_receipts,
            "source_sha256": source_hashes("multiband.py"),
            "boundary": (
                "Caller-decoded device inputs, shared physical setup, per-band calibration, "
                "selected TOA, DDV and final materializations to resident completion; "
                "input decoding and exports excluded"
            ),
            "neighborhood": (
                "Constant-boundary finite means over this destination window; "
                "supply a halo for interior crop equivalence"
            ),
        }
        if output_demand.diagnostics:
            receipt["diagnostic_visibility"] = visibility
    if owns_tables:
        receipt["prepared_tables"]["closed"] = lut_resources.tables.receipt()
    return outputs, {b: staged[b][1] for b in by_band}, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    for name in ("session-library", "inverse-library", "helper-library", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--grid-step", type=float, default=64)
    p.add_argument(
        "--correction",
        choices=("terrain", "adjacency", "sequential", "weak-brdf"),
        default="sequential",
    )
    p.add_argument(
        "--ordering", choices=("ortho-first", "source-first"), default="ortho-first"
    )
    demand_arguments(p)
    a = p.parse_args()
    demand = OutputDemand(tuple(a.resampling), tuple(a.materialize), a.diagnostics)
    validate_demand(demand, a.correction, a.ordering)
    configs = [json.loads(path.read_text()) for path in a.input]
    validate(configs, demand, a.correction, a.ordering)
    if a.output.exists() or not np.isfinite(a.grid_step) or a.grid_step <= 0:
        raise ValueError("Fresh output and positive finite grid step required")
    if not json.loads(os.environ.get("CUGEO_GPU_HELD", "[]")):
        raise RuntimeError("Run through cugeo-geometry/tools/gpu_run")
    if any(importlib.util.find_spec(n) is not None for n in ("osgeo", "rasterio")):
        raise RuntimeError("Use an isolated runtime without reference engines")
    os.environ["CUGEO_RASTER_LIBRARY"] = str(a.session_library.resolve())
    stream = cp.cuda.Stream(non_blocking=True)
    from file_runner import run_multiband_files

    outputs, grids, receipt = run_multiband_files(
        configs,
        stream=stream,
        session_library=a.session_library,
        inverse_library=a.inverse_library,
        helper_library=a.helper_library,
        grid_step=a.grid_step,
        correction=a.correction,
        ordering=a.ordering,
        output_demand=demand,
    )
    a.output.mkdir(parents=True)
    visibility = receipt.pop("diagnostic_visibility", {})
    bands = receipt.pop("band_receipts")
    with stream:
        for band, planes_by_mode in outputs.items():
            directory = a.output / band
            directory.mkdir()
            if demand.diagnostics:
                np.save(
                    directory / "fresh-physical-nodes.npy",
                    grids[band].values.get(stream=stream),
                )
            for mode, planes in planes_by_mode.items():
                if not bool(cp.isfinite(planes["surface"]).any()):
                    raise ValueError(f"No finite output for {band}/{mode}")
                for name, array in planes.items():
                    np.save(directory / f"{mode}-{name}.npy", array.get(stream=stream))
                if demand.diagnostics:
                    np.save(
                        directory / f"{mode}-visibility-km.npy",
                        visibility[mode].field.get(stream=stream),
                    )
            (directory / "receipt.json").write_text(
                json.dumps(bands[band], indent=2) + "\n"
            )
        for mode, result in visibility.items():
            np.save(
                a.output / f"{mode}-visibility-km.npy", result.field.get(stream=stream)
            )
            np.save(
                a.output / f"{mode}-visibility-support.npy",
                result.support.get(stream=stream),
            )
    receipt.update(
        inputs={str(p.resolve()): sha(p) for p in a.input},
        libraries={
            str(p.resolve()): sha(p)
            for p in (a.session_library, a.inverse_library, a.helper_library)
        },
        physical_libraries={
            n: {"path": os.environ[n], "sha256": sha(os.environ[n])}
            for n in ("CUGEO_PHYSICAL_MODEL_LIBRARY", "CUGEO_PHYSICAL_TERRAIN_LIBRARY")
        },
        runtime_reference_imports=[
            n for n in sys.modules if n.split(".")[0] in ("osgeo", "rasterio")
        ],
    )
    (a.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {k: receipt[k] for k in ("bands", "processing_seconds", "visibility")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
