# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand request, output inventory, allocation and returned-ownership checks.

Run --request-only without a device. GPU checks require original prepared scene
inputs and exclusive admission. Numerical answers require check.py separately;
this witness observes the demand/ownership contract in README.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path

import cupy as cp
import numpy as np
import run as pipeline
from cugeo.raster._ffi.errors import CugeoRasterError, ErrorCode
from file_runner import run_file
from geometry import NativeGeometry
from granule import GranuleSession
from multiband import run_multiband
from run import OutputDemand


class UnexpectedResourceUse(BaseException):
    """An invalid request reached input/resource work."""


class Untouched:
    def __enter__(self):
        raise UnexpectedResourceUse

    def __exit__(self, *_):
        raise UnexpectedResourceUse

    def __iter__(self):
        raise UnexpectedResourceUse

    def __getitem__(self, _):
        raise UnexpectedResourceUse


def requests():
    """Wrong requests fail at the source-only interface before touching inputs."""
    cases = [
        ({"resampling": []}, TypeError),
        ({"resampling": (1,)}, TypeError),
        ({"materializations": "surface"}, TypeError),
        ({"materializations": (None,)}, TypeError),
        ({"diagnostics": 1}, TypeError),
        ({"resampling": ()}, ValueError),
        ({"resampling": ("bilinear", "bilinear")}, ValueError),
        ({"resampling": ("cubic",)}, ValueError),
        ({"materializations": ()}, ValueError),
        ({"materializations": ("encoded",)}, ValueError),
        ({"materializations": ("surface", "surface")}, ValueError),
        ({"materializations": ("surface", "other")}, ValueError),
    ]
    for arguments, error in cases:
        try:
            OutputDemand(**arguments)
        except error:
            pass
        else:
            raise AssertionError(arguments)
    default = OutputDemand()
    assert default.resampling == ("nearest", "bilinear")
    assert default.materializations == ("surface", "encoded") and default.diagnostics
    try:
        default.diagnostics = False
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("Mutable request accepted")
    options = {
        "stream": Untouched(),
        "session_library": None,
        "inverse_library": None,
        "helper_library": None,
        "grid_step": 64,
    }
    invalid = [
        ({"output_demand": None}, TypeError),
        ({"output_demand": {}}, TypeError),
        ({"ordering": "other"}, ValueError),
        ({"ordering": "source-first", "correction": "sequential"}, ValueError),
    ]
    for call, inputs in (
        (pipeline.run, {"source": None, "quality": None}),
        (run_multiband, {"decoded_bands": None}),
    ):
        for arguments, error in invalid:
            try:
                call(Untouched(), **inputs, **options, **arguments)
            except error:
                pass
            else:
                raise AssertionError(arguments)
    return len(cases) + 2 + len(invalid) * 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request-only", action="store_true")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--selected-only", action="store_true")
    selection.add_argument("--default-only", action="store_true")
    p.add_argument("--correction", choices=("flat", "terrain"))
    p.add_argument("--ordering", choices=("source-first", "ortho-first"))
    p.add_argument("--input", type=Path)
    p.add_argument("--session-library", type=Path)
    p.add_argument("--inverse-library", type=Path)
    p.add_argument("--helper-library", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = {"request_checks": requests(), "cases": []}
    if a.output.exists():
        raise ValueError("Fresh report required")
    if not a.request_only:
        if not os.environ.get("CUGEO_GPU_HELD"):
            raise RuntimeError("Exclusive GPU admission required")
        c = json.loads(a.input.read_text())
        os.environ["CUGEO_RASTER_LIBRARY"] = str(a.session_library.resolve())
        stream = cp.cuda.Stream(non_blocking=True)
        options = {
            "stream": stream,
            "session_library": a.session_library,
            "inverse_library": a.inverse_library,
            "helper_library": a.helper_library,
            "grid_step": 64,
        }
        demands = [
            OutputDemand((mode,), materializations, diagnostics)
            for mode in ("nearest", "bilinear")
            for materializations in (("surface",), ("surface", "encoded"))
            for diagnostics in (False, True)
        ]
        demands.append(OutputDemand())
        cases = [
            (correction, ordering, demand)
            for correction in ("flat", "terrain")
            for ordering in ("source-first", "ortho-first")
            for demand in demands
        ]
        if a.selected_only:
            cases = [
                (
                    a.correction or "terrain",
                    a.ordering or "source-first",
                    OutputDemand(("bilinear",), ("surface",), False),
                )
            ]
        elif a.default_only:
            cases = [c for c in cases if c[2] == OutputDemand()]
        cases = [
            case
            for case in cases
            if (a.correction is None or case[0] == a.correction)
            and (a.ordering is None or case[1] == a.ordering)
        ]
        if not cases:
            raise ValueError("No requested witness cases")
        retained = []
        with (
            stream,
            NativeGeometry(c, stream=stream) as geometry,
            GranuleSession((c,), **options) as owner,
        ):
            for correction, ordering, demand in cases:
                result, grid, receipt = run_file(
                    c,
                    **options,
                    geometry=geometry,
                    granule_session=owner,
                    correction=correction,
                    ordering=ordering,
                    output_demand=demand,
                )
                from check import check_operation_receipt

                check_operation_receipt(receipt, demand)
                assert tuple(result) == demand.resampling
                encoded = "encoded" in demand.materializations

                def forbid_allocation(size):
                    raise AssertionError(
                        f"Unrequested materialization allocated {size} bytes"
                    )

                for plane in result.values():
                    with cp.cuda.using_allocator(forbid_allocation):
                        selected = pipeline.materialize(
                            c,
                            plane,
                            output_demand=OutputDemand(
                                demand.resampling, ("surface",), False
                            ),
                            stream=stream,
                            geometry=None,
                            operation=None,
                        )
                    assert set(selected) == {"surface", "status", "validity"}
                    assert all(selected[k] is plane[k] for k in selected)
                for mode, planes in result.items():
                    assert {"surface", "status", "validity"} <= planes.keys()
                    assert ("encoded" in planes) == encoded
                    assert ("toa" in planes) == demand.diagnostics
                    if not demand.diagnostics:
                        assert set(planes) == {"surface", "status", "validity"} | (
                            {"encoded"} if encoded else set()
                        )
                    assert planes["surface"].dtype == cp.float32
                    surface = planes["surface"].get(stream=stream)
                    assert np.isfinite(surface).any(), "Empty surface population"
                    bits = np.unpackbits(
                        planes["validity"].get(stream=stream), bitorder="little"
                    )[: surface.size].reshape(surface.shape)
                    np.testing.assert_array_equal(
                        bits, planes["status"].get(stream=stream) == 0
                    )
                    np.testing.assert_array_equal(np.isfinite(surface), bits != 0)
                retained.append(
                    (
                        result,
                        grid,
                        {
                            f"{m}-{n}": v.get(stream=stream)
                            for m, ps in result.items()
                            for n, v in ps.items()
                        },
                    )
                )
                report["cases"].append(
                    {
                        "correction": correction,
                        "ordering": ordering,
                        "demand": asdict(demand),
                        "operations": receipt["operations"],
                        "terrain_illumination_preparations": receipt[
                            "spatial_geometry"
                        ]["terrain_illumination_preparations"],
                    }
                )
            invalid_lut = a.output.with_suffix(".invalid.atm")
            invalid_lut.parent.mkdir(parents=True, exist_ok=True)
            malformed = bytearray(Path(c["paths"]["lut"]).read_bytes())
            malformed[:4] = b"\x7f\xc0\x00\x00"
            invalid_lut.write_bytes(malformed)
            bad = deepcopy(c)
            bad["paths"]["lut"] = str(invalid_lut)
            bad["hashes"]["lut"] = pipeline.sha(invalid_lut)
            try:
                run_file(
                    bad,
                    **options,
                    geometry=geometry,
                    granule_session=owner,
                    ordering="source-first",
                    correction="terrain",
                    output_demand=OutputDemand(("bilinear",), ("surface",), False),
                )
            except CugeoRasterError as error:
                assert error.code == ErrorCode.INVALID_ARGUMENT
                assert stream.done, (
                    "Failed final correction left borrowed-stream work pending"
                )
                owner.validate(c, stream=stream, grid_step=64)
                report["native_failure_after_staging"] = {
                    "code": error.code,
                    "stream_completed": True,
                }
            else:
                raise AssertionError("Malformed LUT accepted")
        # Returned pixels, masks, diagnostics and grids remain readable after both owners close.
        for result, grid, expected in retained:
            assert np.isfinite(grid.values.get(stream=stream)).any()
            for mode, planes in result.items():
                for name, values in planes.items():
                    np.testing.assert_array_equal(
                        values.get(stream=stream), expected[f"{mode}-{name}"]
                    )
        retained.clear()
        del result, grid, planes, values, owner, geometry
        gc.collect()
        stream.synchronize()
        report["ownership_after_close"] = True
    report["passed"] = True
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "request_checks": report["request_checks"],
                "gpu_cases": len(report["cases"]),
            }
        )
    )


if __name__ == "__main__":
    main()
