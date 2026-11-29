# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand real-CUDA subprocess quarantine and omitted-close witnesses.

Run under exclusive gpu_run with --output DIRECTORY. Fatal cases intentionally
abort only their own child, with core dumps disabled. No fake CUDA provider is
used. Live-stream capture provokes completion refusal and retryable close;
illegal access tests an unrecoverable context, not sticky-fault recovery.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import gc
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import tempfile
import weakref
from pathlib import Path

from cugeo.raster import CugeoRasterError
from prepared_tables import TABLE_BYTES, PreparedSen2CorTables
from python_tests.test_surface_reflectance_lut import fixture_bytes


def child(case):
    import cupy as cp
    import numpy as np

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    stream = cp.cuda.Stream(non_blocking=True)
    pool = cp.cuda.MemoryPool()
    owner = PreparedSen2CorTables(stream=stream, memory_pool=pool)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "external.atm"
        raw = fixture_bytes()
        path.write_bytes(raw)
        token = owner.register(path, hashlib.sha256(raw).hexdigest())
    lease = owner.borrow(token, band="B04", resolution=10, spacecraft="S2B")
    reference = weakref.ref(lease.table)
    if case == "normal":
        lease.close()
        del lease, owner
        gc.collect()
        assert reference() is None
        print(
            json.dumps({"case": case, "omitted_close_released_storage": True}),
            flush=True,
        )
        return
    if case in ("drain", "prepare", "omitted"):
        lease.close()
        del lease
        spare = pool.malloc(TABLE_BYTES)
        del spare
        stream.begin_capture()
        if case == "prepare":
            try:
                owner.borrow(token, band="B02", resolution=10, spacecraft="S2B")
            except CugeoRasterError as error:
                assert error.code == 2
            else:
                raise AssertionError("Capturing stream accepted blocking preparation")
            assert owner._provisional is not None
            assert owner._provisional.array is None
            assert owner.receipt()["prepare_failures"] == 1
            assert owner.receipt()["failed_transfer_bytes"] is None
        failures = []
        for _ in range(2):
            try:
                owner.close()
            except CugeoRasterError as error:
                failures.append(error.code)
        assert failures == [2, 2]
        assert reference() is not None
        assert owner.receipt()["poisoned"]
        retained = owner.receipt()
        if case == "omitted":
            print(
                json.dumps(
                    {"case": case, "close_codes": failures, "retained": retained}
                ),
                flush=True,
            )
            del owner
            gc.collect()
            raise AssertionError("Uncertain omitted close did not fail stop")
        driver = owner._driver
        driver.cuStreamEndCapture.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
        driver.cuStreamEndCapture.restype = ct.c_int
        graph = ct.c_void_p()
        status = driver.cuStreamEndCapture(ct.c_void_p(stream.ptr), ct.byref(graph))
        assert status == 0 and graph.value, status
        driver.cuGraphDestroy.argtypes = [ct.c_void_p]
        driver.cuGraphDestroy.restype = ct.c_int
        assert driver.cuGraphDestroy(graph) == 0
        owner.close()
        assert reference() is None and pool.used_bytes() == 0
        assert owner.receipt()["retained_bytes"] == owner.receipt()["active_bytes"] == 0
        print(
            json.dumps(
                {
                    "case": case,
                    "close_codes": failures,
                    "capture_end_status": status,
                    "retained_during_failure": retained,
                    "after_close": owner.receipt(),
                }
            ),
            flush=True,
        )
        return
    with stream:
        inputs = {
            name: cp.asarray([[value]], cp.float32)
            for name, value in zip(
                (
                    "visibility_km",
                    "solar_zenith_deg",
                    "elevation_km",
                    "view_zenith_deg",
                    "relative_azimuth_deg",
                ),
                (40, 30, 0, 0, 0),
            )
        }
        outputs = tuple(cp.empty((1, 1), cp.float32) for _ in range(6))
        fault = cp.RawKernel(
            'extern "C" __global__ void fault(unsigned long long p) { *reinterpret_cast<volatile int *>(p) = 1; }',
            "fault",
        )
        fault.compile()
        stream.synchronize()
        fault((1,), (1,), (np.uint64(0),), stream=stream)
        try:
            lease.sample(**inputs, out=outputs, stream=stream.ptr)
        except CugeoRasterError as error:
            assert error.code == 6
        else:
            raise AssertionError("Real illegal access did not fail sampling")
    refs = [weakref.ref(array) for array in (*inputs.values(), *outputs)]
    del inputs, outputs
    gc.collect()
    assert all(reference() is not None for reference in refs)
    assert owner.receipt()["poisoned"]
    assert owner._pending_owners
    try:
        owner.borrow(token, band="B02", resolution=10, spacecraft="S2B")
    except CugeoRasterError as error:
        assert error.code == 6
    else:
        raise AssertionError("Poisoned owner accepted new submission")
    print(
        json.dumps(
            {
                "case": case,
                "foreign_arrays_retained": len(refs),
                "receipt": owner.receipt(),
            }
        ),
        flush=True,
    )
    owner.__del__()
    raise AssertionError("Fatal CUDA completion did not fail stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--child", choices=("normal", "drain", "prepare", "omitted", "sticky")
    )
    args = parser.parse_args()
    if not os.environ.get("CUGEO_GPU_HELD"):
        parser.error("Run through exclusive gpu_run")
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() == 0:
            print("SKIP no CUDA device")
            return 77
    except (ImportError, RuntimeError) as error:
        print(f"SKIP CUDA unavailable: {error}")
        return 77
    if args.child:
        child(args.child)
        return 0
    if args.output is None:
        parser.error("--output is required")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for case in ("normal", "drain", "prepare", "omitted", "sticky"):
        result = subprocess.run(
            [sys.executable, __file__, "--child", case],
            check=False,
            capture_output=True,
            text=True,
            timeout=45,
        )
        (args.output / f"{case}.stdout").write_text(result.stdout)
        (args.output / f"{case}.stderr").write_text(result.stderr)
        expected = -signal.SIGABRT if case in ("omitted", "sticky") else 0
        assert result.returncode == expected, (
            case,
            result.returncode,
            result.stdout,
            result.stderr,
        )
        data = json.loads(result.stdout)
        assert data["case"] == case
        records.append({"returncode": result.returncode, **data})
    (args.output / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps({"cases": len(records), "passed": True}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
