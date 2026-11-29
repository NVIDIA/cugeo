# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused real-runtime setup/lifetime witnesses; numerical comparisons are supplementary.

Run with explicit prepared inputs and native libraries under GPU admission.
The default uses the three DDV bands; --all-bands covers the supplied full workload.
No reference engine is replaced, and these witnesses are not a numerical
authority. This standalone experiment check is on demand.
"""

import argparse
import gc
import json
import os
import time
import weakref
from copy import deepcopy
from pathlib import Path

import cupy as cp
import numpy as np
from file_runner import run_file
from geometry import NativeGeometry
from run import GranuleSession


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--session-library", type=Path, required=True)
    p.add_argument("--inverse-library", type=Path, required=True)
    p.add_argument("--helper-library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--all-bands", action="store_true")
    p.add_argument("--physical-only", action="store_true")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--ordering", choices=("ortho-first", "source-first"), default="ortho-first"
    )
    p.add_argument(
        "--checks",
        nargs="+",
        choices=("direct", "multiband", "lifetime", "admission"),
        default=("direct", "multiband", "lifetime", "admission"),
    )
    a = p.parse_args()
    if not os.environ.get("CUGEO_GPU_HELD"):
        raise RuntimeError("GPU admission required")
    if a.output.exists() or a.repeats < 1:
        raise ValueError("Fresh output and nonzero repeat count required")
    skipped = [
        check
        for check in a.checks
        if a.physical_only and check in ("multiband", "lifetime")
    ]
    a.checks = [check for check in a.checks if check not in skipped]
    if not a.checks:
        raise ValueError("No executable checks selected")
    configs = [json.loads(p.read_text()) for p in a.input]
    input_by_band = {c["calibration"]["band"]: p for c, p in zip(configs, a.input)}
    if not a.all_bands:
        selected = (
            ("B04", "B8A", "B12")
            if not a.physical_only and "multiband" in a.checks
            else tuple(input_by_band)[:3]
        )
        configs = [c for c in configs if c["calibration"]["band"] in selected]
    if (
        not a.physical_only
        and "multiband" in a.checks
        and not {"B04", "B8A", "B12"} <= {c["calibration"]["band"] for c in configs}
    ):
        raise ValueError("Real multiband witness requires B04/B8A/B12 inputs")
    if not configs:
        raise ValueError("No bands to compare")
    os.environ["CUGEO_RASTER_LIBRARY"] = str(a.session_library.resolve())
    from granule_witnesses import WaitObservedStream

    stream = WaitObservedStream(non_blocking=True)
    options = {
        "stream": stream,
        "session_library": a.session_library,
        "inverse_library": a.inverse_library,
        "helper_library": a.helper_library,
        "grid_step": 64.0,
    }
    grid_owners, provider_owners = [], []

    def snapshot(c, owner):
        provider_owners.append((owner.model, owner.warp))
        if a.physical_only:
            grid = owner.model.compute(c["calibration"]["band"], owner.detector)
            registered = grid.registered_grid(
                grid.granules[0].granule_id, source_shape=tuple(c["source_shape"])
            )
            grid_owners.append(weakref.ref(grid.values))
            report = owner.model.report()
            assert report["uncertified_nodes"] == 0
            return {
                "nodes": grid.values.get(stream=stream),
                "sun": owner.model.sun_vectors(
                    c["calibration"]["band"], owner.detector
                ),
                "registration": (*registered.offset, *registered.step),
                "unresolved": int(grid.uncertified_nodes.get(stream=stream)),
            }
        result, grid, receipt = run_file(
            c, **options, geometry=geometry, granule_session=owner
        )
        grid_owners.append(weakref.ref(grid.values))
        registered = grid.registered_grid(
            grid.granules[0].granule_id, source_shape=tuple(c["source_shape"])
        )
        return dict(
            nodes=grid.values.get(stream=stream),
            registration=(*registered.offset, *registered.step),
            unresolved=receipt["physical"]["uncertified_nodes"],
            **{
                f"{mode}-{name}": array.get(stream=stream)
                for mode, planes in result.items()
                for name, array in planes.items()
            },
        )

    a.output.mkdir(parents=True)
    geometry = None
    with stream:
        if not a.physical_only:
            geometry = NativeGeometry(configs[0], stream=stream)
        try:
            arrays_compared = values_compared = 0
            failures, measurements = [], {}
            extra = {}
            if "direct" in a.checks:
                separate = {}
                arrays_compared = values_compared = 0
                measurements = {"separate": [], "shared": []}
                for iteration in range(a.repeats + 1):
                    for strategy in ("separate", "shared"):
                        tick = time.monotonic()
                        current = {}
                        if strategy == "shared":
                            with GranuleSession(configs, **options) as owner:
                                for c in configs:
                                    current[c["calibration"]["band"]] = snapshot(
                                        c, owner
                                    )
                        else:
                            for c in configs:
                                with GranuleSession((c,), **options) as owner:
                                    current[c["calibration"]["band"]] = snapshot(
                                        c, owner
                                    )
                        seconds = time.monotonic() - tick
                        assert owner.model is None and owner.warp is None
                        assert stream.done
                        measurements[strategy].append(seconds)
                        if strategy == "separate":
                            separate = current
                        else:
                            assert current.keys() == separate.keys()
                            for band, arrays in current.items():
                                assert arrays.keys() == separate[band].keys()
                                for name, value in arrays.items():
                                    arrays_compared += 1
                                    values_compared += np.asarray(value).size
                                    np.testing.assert_array_equal(
                                        value,
                                        separate[band][name],
                                        err_msg=f"{band}/{name}",
                                    )
                        gc.collect()
                        assert not any(ref() is not None for ref in grid_owners)
                        assert all(
                            not model._owner.value and not warp.handle.value
                            for model, warp in provider_owners
                        )
                        grid_owners.clear()
                        provider_owners.clear()
                if not arrays_compared or not values_compared:
                    raise ValueError("No separate/shared arrays compared")
                failures = []
                if geometry is not None:
                    geometry.terrain(configs[0]["calibration"]["band"])
                pool_baseline = cp.get_default_memory_pool().used_bytes()
                for c in configs:
                    bad = deepcopy(c)
                    bad["source_shape"][0] += 1
                    try:
                        with GranuleSession(configs, **options) as owner:
                            if a.physical_only:
                                owner.model.compute(
                                    c["calibration"]["band"], owner.detector
                                )
                                raise ValueError(
                                    "Consumer rejected submitted physical output"
                                )
                            run_file(
                                bad, **options, granule_session=owner, geometry=geometry
                            )
                    except ValueError:
                        failures.append(c["calibration"]["band"])
                    else:
                        raise AssertionError("Wrong source extent accepted")
                    assert owner.model is None and owner.warp is None
                    gc.collect()
                    assert stream.done, "submitted work still pending after unwinding"
                    assert cp.get_default_memory_pool().used_bytes() == pool_baseline
                assert len(failures) == len(configs)
                if not a.physical_only:
                    try:
                        with GranuleSession(configs, **options) as owner:
                            run_file(
                                configs[0],
                                **options,
                                granule_session=owner,
                                geometry=geometry,
                                correction="invalid",
                            )
                    except ValueError:
                        assert owner.model is None and owner.warp is None
                    else:
                        raise AssertionError("Unknown correction accepted")
                    gc.collect()
                    assert stream.done
                    assert cp.get_default_memory_pool().used_bytes() == pool_baseline
                owner = GranuleSession(configs, **options).__enter__()
                try:
                    owner.model.compute(
                        configs[0]["calibration"]["band"], owner.detector
                    )
                    cp.cuda.driver.ctxSetCurrent(0)
                    try:
                        owner.close()
                    except ValueError:
                        assert owner.model is not None and owner.warp is not None
                    else:
                        raise AssertionError("Context drift released owners")
                finally:
                    cp.cuda.driver.ctxSetCurrent(owner.context)
                    owner.close()
                assert owner.model is None and owner.warp is None

            from granule_witnesses import admission, caller, late_failure

            if "admission" in a.checks:
                extra["admission_rejections"] = admission(configs, options)
            if "lifetime" in a.checks and not a.physical_only:
                extra["late_failure"] = [
                    late_failure(configs, options, geometry, ordering=a.ordering, boundary=boundary)
                    for boundary in ("borrow", "sample")
                ]
            if "multiband" in a.checks and not a.physical_only:
                extra["multiband"] = caller(
                    [input_by_band[c["calibration"]["band"]] for c in configs],
                    a.output / ("caller-" + a.ordering),
                    options,
                    a.ordering,
                )

        finally:
            if geometry is not None:
                geometry.close()
    report = {
        "passed": True,
        "bands": [c["calibration"]["band"] for c in configs],
        "comparisons": "separate/shared supplementary; independent oracle required",
        "arrays_compared": arrays_compared,
        "values_compared": values_compared,
        "failures": failures,
        "timings_including_exports_seconds": measurements,
        "physical_only": a.physical_only,
        "checks": list(a.checks),
        "skipped_checks": skipped,
        **extra,
    }
    (a.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
