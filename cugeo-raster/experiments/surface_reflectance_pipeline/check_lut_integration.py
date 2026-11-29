# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mandatory local on-demand prepared-table pipeline ownership witnesses.

Use actual B04/B8A/B12 scene configs and native libraries under exclusive GPU
admission. Complete transparency comparisons supplement independent numerical
authority; they do not qualify physical geometry or correction values.
"""

import argparse
import gc
import hashlib
import json
import os
import tempfile
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import cupy as cp
import numpy as np
from cugeo.raster import CugeoRasterError
from file_runner import run_file, run_multiband_files
from lut_resources import LutResources
from check_multigranule import inspect_outputs
from multigranule import iter_multigranule
from prepared_table_oracle import sample_raw
from prepared_tables import TABLE_BYTES, PreparedSen2CorTables
from run import DEFAULT_OUTPUT_DEMAND, OutputDemand

SELECTED = OutputDemand(("bilinear",), ("surface",), False)


def capture(configs, options, *, resources=None, demand=SELECTED, single=False):
    if single:
        result, grid, receipt = run_file(
            configs[0],
            **options,
            correction="flat",
            output_demand=demand,
            lut_resources=resources,
        )
        products, grids = (
            {configs[0]["calibration"]["band"]: result},
            {configs[0]["calibration"]["band"]: grid},
        )
        inspection_receipt = {
            "band_receipts": {configs[0]["calibration"]["band"]: receipt}
        }
    else:
        products, grids, receipt = run_multiband_files(
            configs, **options, output_demand=demand, lut_resources=resources
        )
        inspection_receipt = receipt
    inspect_outputs(
        configs,
        products,
        grids,
        inspection_receipt,
        stream=options["stream"],
        output_demand=demand,
    )
    snapshot = {
        b: {
            m: {n: a.get(stream=options["stream"]) for n, a in arrays.items()}
            for m, arrays in modes.items()
        }
        for b, modes in products.items()
    }
    receipt.pop("diagnostic_visibility", None)
    return snapshot, receipt


def equal_complete(expected, actual):
    assert expected.keys() == actual.keys()
    for band, modes in expected.items():
        for mode, arrays in actual[band].items():
            assert arrays.keys() <= modes[mode].keys()
            for name, value in arrays.items():
                if name == "validity":
                    size = arrays["surface"].size
                    np.testing.assert_array_equal(
                        np.unpackbits(value, bitorder="little")[:size],
                        np.unpackbits(modes[mode][name], bitorder="little")[:size],
                    )
                    continue
                np.testing.assert_array_equal(value, modes[mode][name], strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    for name in ("session-library", "inverse-library", "helper-library"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=(
            "single",
            "iteration",
            "reuse",
            "bypass",
            "minimum",
            "partial",
            "bindings",
            "identity",
        ),
        default=(
            "single",
            "iteration",
            "reuse",
            "bypass",
            "minimum",
            "partial",
            "bindings",
            "identity",
        ),
    )
    args = parser.parse_args()
    if not os.environ.get("CUGEO_GPU_HELD"):
        parser.error("Run through exclusive gpu_run")
    if args.output.exists():
        parser.error("Fresh result required")
    configs = [json.loads(p.read_text()) for p in args.input]
    by_band = {c["calibration"]["band"]: c for c in configs}
    configs = [by_band[b] for b in ("B04", "B8A", "B12")]
    os.environ["CUGEO_RASTER_LIBRARY"] = str(args.session_library.resolve())
    stream = cp.cuda.Stream(non_blocking=True)
    options = {
        "stream": stream,
        "session_library": args.session_library,
        "inverse_library": args.inverse_library,
        "helper_library": args.helper_library,
        "grid_step": 64,
    }
    report = {}
    for case in args.cases:
        if case == "single":
            _, receipt = capture(configs[:1], options, single=True)
            assert receipt["prepared_tables"]["work"]["uploads_completed"] == 1
            assert receipt["prepared_tables"]["closed"]["retained_bytes"] == 0
            report[case] = receipt["prepared_tables"]
        elif case == "iteration":
            outcomes = {}
            for ending in ("exhaust", "close", "failure"):
                observations = [
                    {
                        "product_id": Path(configs[0]["paths"]["granule"]).name,
                        "observation_index": index,
                        "inputs": [],
                        "configurations": deepcopy(configs),
                    }
                    for index in range(2)
                ]
                if ending == "failure":
                    observations[1]["configurations"][0]["hashes"]["source"] = "0" * 64
                with PreparedSen2CorTables(stream=stream) as tables:
                    resources = LutResources(tables)
                    with closing(
                        iter_multigranule(
                            observations,
                            stream=stream,
                            lut_resources=resources,
                            output_demand=SELECTED,
                            **{
                                name: value
                                for name, value in options.items()
                                if name != "stream"
                            },
                        )
                    ) as results:
                        first = next(results)
                        arrays = (
                            *(grid.values for grid in first["grids"].values()),
                            *(
                                array
                                for modes in first["products"].values()
                                for fields in modes.values()
                                for array in fields.values()
                            ),
                        )
                        expected = tuple(a.get(stream=stream) for a in arrays)
                        assert arrays, "Iterator returned no arrays for lifetime checks"
                        if ending == "exhaust":
                            second = next(results)
                            del second
                            try:
                                next(results)
                            except StopIteration:
                                pass
                            else:
                                raise AssertionError("Iterator exceeded its manifest")
                        elif ending == "failure":
                            try:
                                next(results)
                            except ValueError:
                                pass
                            else:
                                raise AssertionError("Invalid source identity accepted")
                    capture(configs, options, resources=resources)
                for array, reference in zip(arrays, expected):
                    np.testing.assert_array_equal(array.get(stream=stream), reference)
                outcomes[ending] = {"arrays_read_after_close": len(arrays)}
                del first, arrays, array, reference, expected
            report[case] = outcomes
        elif case == "reuse":
            with PreparedSen2CorTables(stream=stream) as tables:
                resources = LutResources(tables)
                resources.register(configs)
                expected, cold = capture(
                    configs, options, resources=resources, demand=DEFAULT_OUTPUT_DEMAND
                )
                full, warm = capture(
                    configs, options, resources=resources, demand=DEFAULT_OUTPUT_DEMAND
                )
                equal_complete(expected, full)
                selected, selected_receipt = capture(
                    configs, options, resources=resources
                )
                equal_complete(expected, selected)
                assert cold["prepared_tables"]["work"]["uploads_completed"] == 4
                assert (
                    warm["prepared_tables"]["work"]["uploads_completed"]
                    == selected_receipt["prepared_tables"]["work"]["uploads_completed"]
                    == 0
                )
                assert tables.receipt()["source_verifications"] == 2
                report[case] = {
                    "cold": cold["prepared_tables"],
                    "warm": warm["prepared_tables"],
                    "selected": selected_receipt["prepared_tables"],
                }
        elif case == "bypass":
            expected, _ = capture(configs, options)
            with PreparedSen2CorTables(stream=stream, retained_table_bytes=0) as tables:
                resources = LutResources(tables)
                resources.register(configs)
                actual, receipt = capture(configs, options, resources=resources)
                equal_complete(expected, actual)
                assert tables.receipt()["active_high_water_bytes"] == 2 * TABLE_BYTES
                assert (
                    tables.receipt()["active_bytes"]
                    == tables.receipt()["live_borrows"]
                    == 0
                )
                assert receipt["prepared_tables"]["work"]["uploads_completed"] == 5
                report[case] = tables.receipt()
        elif case in ("minimum", "partial"):
            baseline = cp.get_default_memory_pool().used_bytes()
            with tempfile.TemporaryDirectory() as directory:
                changed = deepcopy(configs)
                if case == "partial":
                    raw = bytearray(Path(changed[0]["paths"]["lut"]).read_bytes())
                    raw[:4] = b"\x7f\xc0\x00\x00"
                    path = Path(directory) / Path(changed[0]["paths"]["lut"]).name
                    path.write_bytes(raw)
                    changed[0]["paths"]["lut"] = str(path)
                    changed[0]["hashes"]["lut"] = hashlib.sha256(raw).hexdigest()
                tables = PreparedSen2CorTables(
                    stream=stream,
                    **(
                        {"retained_table_bytes": 0, "active_table_bytes": TABLE_BYTES}
                        if case == "minimum"
                        else {}
                    ),
                )
                with tables:
                    resources = LutResources(tables)
                    resources.register(changed)
                    try:
                        capture(changed, options, resources=resources)
                    except CugeoRasterError as error:
                        assert error.code == (8 if case == "minimum" else 1)
                    else:
                        raise AssertionError("Deliberate pipeline failure did not fail")
                    assert (
                        tables.receipt()["live_borrows"]
                        == tables.receipt()["active_bytes"]
                        == 0
                    )
                    if case == "partial":
                        assert tables.receipt()["prepare_failures"] == 1
                        resources.register(configs)
                        capture(configs, options, resources=resources)
                    report[case] = tables.receipt()
                gc.collect()
                assert cp.get_default_memory_pool().used_bytes() == baseline
                assert (
                    tables.receipt()["source_bytes"]
                    == tables.receipt()["retained_bytes"]
                    == 0
                )
        elif case == "identity":
            with (
                tempfile.TemporaryDirectory() as directory,
                PreparedSen2CorTables(stream=stream) as tables,
            ):
                raw = Path(configs[0]["paths"]["lut"]).read_bytes()
                changed = np.frombuffer(raw, dtype=">f4").copy().reshape(4, 8, 8, 104)
                for height in range(6):
                    changed[2, :, :, 2 + height * 17] += np.float32(0.1)
                    changed[2, :, :, 12 + height * 17 : 19 + height * 17] += np.float32(
                        0.1
                    )
                resources = LutResources(tables)
                coordinate = np.array([[40, 30, 0, 0, 0]], np.float32)
                compared = 0
                for name, content in (
                    ("original.atm", raw),
                    ("replacement.atm", changed.tobytes()),
                ):
                    config = deepcopy(configs[0])
                    path = Path(directory) / name
                    path.write_bytes(content)
                    config["paths"]["lut"] = str(path)
                    config["hashes"]["lut"] = hashlib.sha256(content).hexdigest()
                    resources.register([config])
                    with resources.borrow(config) as lease, stream:
                        fields = dict(
                            zip(
                                (
                                    "visibility_km",
                                    "solar_zenith_deg",
                                    "elevation_km",
                                    "view_zenith_deg",
                                    "relative_azimuth_deg",
                                ),
                                (
                                    cp.asarray(coordinate[:, i][None, :])
                                    for i in range(5)
                                ),
                            )
                        )
                        out = tuple(cp.empty((1, 1), cp.float32) for _ in range(6))
                        lease.sample(**fields, out=out, stream=stream.ptr)
                        expected = sample_raw(
                            content, band="B04", resolution=10, coordinates=coordinate
                        )
                        np.testing.assert_allclose(
                            np.array([a.get(stream=stream)[0] for a in out]).T,
                            expected,
                            rtol=4e-7,
                            atol=1e-6,
                        )
                        compared += expected.size
                    del fields, out
                assert compared != 0 and tables.receipt()["uploads_completed"] == 2
                report[case] = {
                    "independent_values_compared": compared,
                    "tables": tables.receipt(),
                }
        else:
            with (
                tempfile.TemporaryDirectory() as directory,
                PreparedSen2CorTables(
                    stream=stream, source_bytes=106496, max_sources=1
                ) as tables,
            ):
                configuration = deepcopy(configs[0])
                raw = Path(configuration["paths"]["lut"]).read_bytes()
                path = Path(directory) / "captured.atm"
                path.write_bytes(raw)
                configuration["paths"]["lut"] = str(path)
                resources = LutResources(tables)
                resources.register([configuration] * 10)
                assert tables.receipt()["source_verifications"] == 1
                alias = deepcopy(configuration)
                alias_path = Path(directory) / "alias.atm"
                alias_path.write_bytes(raw)
                alias["paths"]["lut"] = str(alias_path)
                with resources.borrow(configuration) as lease, stream:
                    try:
                        resources.register([alias])
                    except CugeoRasterError as error:
                        assert error.code == 8
                    else:
                        raise AssertionError("Pinned source was evicted")
                    coordinate = np.array([[40, 30, 0, 0, 0]], np.float32)
                    fields = dict(
                        zip(
                            (
                                "visibility_km",
                                "solar_zenith_deg",
                                "elevation_km",
                                "view_zenith_deg",
                                "relative_azimuth_deg",
                            ),
                            (cp.asarray(coordinate[:, i][None, :]) for i in range(5)),
                        )
                    )
                    out = tuple(cp.empty((1, 1), cp.float32) for _ in range(6))
                    lease.sample(**fields, out=out, stream=stream.ptr)
                    expected = sample_raw(
                        raw, band="B04", resolution=10, coordinates=coordinate
                    )
                    np.testing.assert_allclose(
                        np.array([a.get(stream=stream)[0] for a in out]).T,
                        expected,
                        rtol=4e-7,
                        atol=1e-6,
                    )
                path.write_bytes(b"\0" * len(raw))
                capture([configuration], options, resources=resources, single=True)
                invalid = deepcopy(configuration)
                invalid["hashes"]["source"] = "0" * 64
                try:
                    capture([invalid], options, resources=resources, single=True)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Non-LUT identity check was skipped")
                resources.register([alias])
                assert tables.receipt()["table_evictions"] != 0
                try:
                    resources.verify(configuration)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Expired manifest binding was reused")
                with resources.borrow(alias):
                    pass
                report[case] = tables.receipt()
        gc.collect()
        print(json.dumps({"case": case, "passed": True}), flush=True)
    args.output.write_text(
        json.dumps(
            {"cases": report, "independent_pipeline_qualification": False}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
