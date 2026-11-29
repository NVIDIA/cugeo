# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real-caller admission, failure-drain and returned-output witnesses."""

import ctypes as ct
import json
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import cupy as cp
import numpy as np
from cugeo.raster._ffi.errors import CugeoRasterError, ErrorCode
from file_runner import run_file
from lut_resources import LutResources
from prepared_tables import PreparedSen2CorTables
from run import GranuleSession


def caller(inputs, output, options, ordering):
    """Run the real CLI and verify its completed exported inventories and masks."""
    import multiband

    arguments = [
        "multiband.py",
        "--input",
        *(str(p) for p in inputs),
        "--output",
        str(output),
        "--grid-step",
        str(options["grid_step"]),
        "--correction",
        "terrain",
        "--ordering",
        ordering,
    ]
    for key in ("session_library", "inverse_library", "helper_library"):
        arguments.extend(("--" + key.replace("_", "-"), str(options[key])))
    previous_arguments = sys.argv
    try:
        sys.argv = arguments
        multiband.main()
    finally:
        sys.argv = previous_arguments
    receipt = json.loads((output / "receipt.json").read_text())
    expected_bands = {json.loads(p.read_text())["calibration"]["band"] for p in inputs}
    assert set(receipt["bands"]) == expected_bands
    assert expected_bands and not receipt["runtime_reference_imports"]
    arrays_read = 0
    from run import OutputDemand, product_fields

    demand = OutputDemand.from_receipt(receipt)
    for band in expected_bands:
        band_receipt = json.loads((output / band / "receipt.json").read_text())
        for mode in demand.resampling:
            for name in product_fields(demand, band_receipt):
                values = np.load(
                    output / band / f"{mode}-{name}.npy", allow_pickle=False
                )
                assert values.size
                arrays_read += 1
            surface = np.load(output / band / f"{mode}-surface.npy")
            status = np.load(output / band / f"{mode}-status.npy")
            packed = np.load(output / band / f"{mode}-validity.npy")
            valid = np.unpackbits(packed, bitorder="little")[: surface.size].reshape(
                surface.shape
            )
            assert np.isfinite(surface).any()
            np.testing.assert_array_equal(valid != 0, status == 0)
            np.testing.assert_array_equal(np.isfinite(surface), status == 0)
    return {
        "ordering": ordering,
        "bands": receipt["bands"],
        "exported_arrays_read": arrays_read,
    }


class WaitObservedStream(cp.cuda.Stream):
    """Real caller CUDA stream whose public wait releases the test marker."""

    def synchronize(self):
        gate = getattr(self, "pending_test_work", None)
        if gate is not None and not gate.release.is_set():
            assert all(ref() is not None for ref in gate.dependencies), "Submitted LUT outputs released before completion"
            gate.release.set()
        return super().synchronize()


class PendingStreamWork:
    """Queue caller work at the rejected correction boundary without a time race.

    A CUDA host function parks a marker until an observed supplied-stream wait
    starts. The test releases it unconditionally before teardown, including a
    failing mutation. The callback makes no CUDA calls and owns no image data.
    """

    def __init__(self, stream):
        self.stream = stream
        self.release = threading.Event()
        self.armed = False
        self.dependencies = []
        self.callback = ct.CFUNCTYPE(None, ct.c_void_p)(lambda _: self.release.wait())
        self.driver = ct.CDLL("libcuda.so.1")
        self.driver.cuLaunchHostFunc.argtypes = [
            ct.c_void_p,
            type(self.callback),
            ct.c_void_p,
        ]
        self.driver.cuLaunchHostFunc.restype = ct.c_int

    def enqueue(self, arrays=()):
        self.dependencies = [weakref.ref(array) for array in arrays]
        code = self.driver.cuLaunchHostFunc(self.stream.ptr, self.callback, None)
        assert code == 0, code
        self.armed = True
        self.stream.pending_test_work = self

    def close(self):
        self.release.set()
        self.stream.synchronize()
        self.stream.pending_test_work = None


def late_failure(configs, options, geometry, *, ordering, boundary):
    """Read earlier grids/planes after a later rejected band and session close."""
    if len(configs) < 2:
        raise ValueError("Later-band failure requires at least two bands")
    stream = options["stream"]
    retained, expected = [], []
    with (
        stream,
        GranuleSession(configs, **options) as owner,
    ):
        for c in configs[:-1]:
            result, grid, _ = run_file(
                c, **options, geometry=geometry, granule_session=owner, ordering=ordering
            )
            arrays = (
                grid.values,
                grid.uncertified_nodes,
                *(array for planes in result.values() for array in planes.values()),
            )
            retained.append(arrays)
            expected.append(tuple(a.get(stream=stream) for a in arrays))
        gate = PendingStreamWork(stream)

        class CompletionCheckedGrid:
            def __init__(self, context):
                self.context = context

            def __enter__(self):
                return self.context.__enter__()

            def __exit__(self, *exception):
                if gate.armed and not stream.done:
                    gate.release.set()
                    raise AssertionError("Prepared grid released before error drain")
                return self.context.__exit__(*exception)

        class CompletionCheckedWarp:
            def __init__(self, warp):
                self.warp = warp

            def __getattr__(self, name):
                return getattr(self.warp, name)

            def prepare_grid(self, registered):
                return CompletionCheckedGrid(self.warp.prepare_grid(registered))

        owner.warp = CompletionCheckedWarp(owner.warp)

        class FailingBorrow:
            def __init__(self, context):
                self.context = context

            def __enter__(self):
                if boundary == "borrow":
                    gate.enqueue()
                    raise CugeoRasterError(
                        "Injected LUT provider failure", code=ErrorCode.IO_ERROR
                    )
                if boundary != "sample":
                    raise ValueError("Unknown failure boundary")
                self.lut = self.context.__enter__()
                return self

            @property
            def provenance(self):
                return self.lut.provenance

            def sample(self, *, out, **kwargs):
                gate.enqueue(out)
                for array in out:
                    array.fill(1)
                raise CugeoRasterError(
                    "Injected partial LUT submission", code=ErrorCode.IO_ERROR
                )

            def __exit__(self, *exception):
                return self.context.__exit__(*exception)

        class FailingResources(LutResources):
            def borrow(self, configuration, **kwargs):
                return FailingBorrow(super().borrow(configuration, **kwargs))

        with PreparedSen2CorTables(stream=stream) as tables:
            provider = FailingResources(tables)
            provider.register(configs)
            try:
                try:
                    run_file(
                        configs[-1],
                        **options,
                        geometry=geometry,
                        granule_session=owner,
                        lut_resources=provider,
                        correction="terrain",
                        ordering=ordering,
                    )
                except CugeoRasterError as error:
                    assert error.code == ErrorCode.IO_ERROR
                    assert gate.armed, "Failure did not queue caller work"
                    assert stream.done, "run returned an error with pending work"
                    assert owner.model is not None and owner.warp is not None
                else:
                    raise AssertionError("Provider failure was absorbed")
            finally:
                gate.close()
        owner.close_physical()
        assert owner.model is None and owner.warp is not None
    assert owner.model is None and owner.warp is None
    with stream:
        churn = cp.empty((256 * 1024 * 1024,), cp.uint8)
        churn.fill(173)
        stream.synchronize()
        arrays_read = 0
        for arrays, references in zip(retained, expected):
            for array, reference in zip(arrays, references):
                np.testing.assert_array_equal(array.get(stream=stream), reference)
                arrays_read += 1
    return {
        "ordering": ordering,
        "failure_boundary": boundary,
        "successful_bands": [c["calibration"]["band"] for c in configs[:-1]],
        "failed_band": configs[-1]["calibration"]["band"],
        "arrays_read_after_close": arrays_read,
    }


def admission(configs, options):
    """Reject each mismatched binding/identity before any physical submission."""
    stream = options["stream"]
    rejected = []

    with stream, GranuleSession(configs, **options) as owner:

        def reject(label, c=None, **overrides):
            arguments = dict(
                **{"stream": stream, "grid_step": options["grid_step"], **overrides}
            )
            try:
                owner.validate(configs[0] if c is None else c, **arguments)
            except ValueError:
                rejected.append(label)
            else:
                raise AssertionError("Mismatched granule request accepted: " + label)

        for key in ("granule", "datastrip", "gipp", "dem", "geoid"):
            c = deepcopy(configs[0])
            c["paths"][key] += ".different"
            reject(key, c)
        c = deepcopy(configs[0])
        c["calibration"]["band"] = next(
            b for b in ("B01", "B09", "B10") if b not in owner.bands
        )
        reject("band", c)
        reject("stream", stream=cp.cuda.Stream(non_blocking=True))
        reject("step", grid_step=options["grid_step"] * 2)
        context = owner.context
        cp.cuda.driver.ctxSetCurrent(0)
        try:
            reject("context")
        finally:
            cp.cuda.driver.ctxSetCurrent(context)

        def other_thread():
            cp.cuda.driver.ctxSetCurrent(context)
            try:
                reject("thread")
            finally:
                cp.cuda.driver.ctxSetCurrent(0)

        with ThreadPoolExecutor(max_workers=1) as threads:
            threads.submit(other_thread).result()
        owner.close_physical()
        try:
            owner.validate(configs[0], stream=stream, grid_step=options["grid_step"])
        except RuntimeError:
            rejected.append("physical_closed")
        else:
            raise AssertionError("Physically closed session accepted staging")
    return rejected
