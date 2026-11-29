# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand separate/shared physical setup benchmark, excluding image processing.

Full lattice and Sun exports/checks follow each timed owner closure. Equality
is supplementary; pinned physical controls remain the numerical authority.
benchmark_profile.py adds measured native transfers from the matching NVTX capture.
"""

import argparse
import hashlib
import json
import os
import resource
import statistics
import time
import uuid
from pathlib import Path

import cupy as cp
import numpy as np
from benchmark_profile import identity
from cupyx.profiler import time_range
from run import GranuleSession


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--session-library", type=Path, required=True)
    p.add_argument("--inverse-library", type=Path, required=True)
    p.add_argument("--helper-library", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--grid-step", type=float, default=64.0)
    a = p.parse_args()
    if not os.environ.get("CUGEO_GPU_HELD") or a.output.exists() or a.repeats < 1:
        raise ValueError("GPU admission, fresh output and nonzero repeats required")
    configs = [json.loads(p.read_text()) for p in a.input]
    if not configs:
        raise ValueError("No physical workload")
    stream = cp.cuda.Stream(non_blocking=True)
    options = {
        "stream": stream,
        "session_library": a.session_library,
        "inverse_library": a.inverse_library,
        "helper_library": a.helper_library,
        "grid_step": a.grid_step,
    }
    identities = identity(
        {
            k: options[k]
            for k in ("session_library", "inverse_library", "helper_library")
        }
    )
    run_id = uuid.uuid4().hex
    baseline, records = {}, []
    with stream:
        for iteration in range(a.repeats + 2):
            for shared in (False, True):
                groups = (configs,) if shared else tuple((c,) for c in configs)
                grids = []
                free_before, total = cp.cuda.runtime.memGetInfo()
                free_during = free_before
                stage = f"physical-stage:{run_id}:{int(shared)}:{iteration}"
                python_report_bytes = 0
                cpu_tick = time.process_time()
                tick = time.monotonic()
                with time_range(stage):
                    for group in groups:
                        with GranuleSession(group, **options) as owner:
                            for c in group:
                                band = c["calibration"]["band"]
                                grid = owner.model.compute(band, owner.detector)
                                sun = owner.model.sun_vectors(band, owner.detector)
                                report = owner.model.report()
                                assert report["uncertified_nodes"] == 0
                                grids.append((c, grid, sun))
                            python_report_bytes += report["transfers"]["d2h"]["bytes"]
                            free_during = min(
                                free_during, cp.cuda.runtime.memGetInfo()[0]
                            )
                    stream.synchronize()
                seconds = time.monotonic() - tick
                cpu_seconds = time.process_time() - cpu_tick
                free_after = cp.cuda.runtime.memGetInfo()[0]
                nodes = 0
                for c, grid, sun in grids:
                    registered = grid.registered_grid(
                        grid.granules[0].granule_id,
                        source_shape=tuple(c["source_shape"]),
                    )
                    values = grid.values.get(stream=stream)
                    assert np.isfinite(values).all()
                    assert int(grid.uncertified_nodes.get(stream=stream)) == 0
                    encoded = (
                        values.tobytes()
                        + sun.tobytes()
                        + np.asarray(
                            (*registered.offset, *registered.step), np.float64
                        ).tobytes()
                    )
                    digest = hashlib.sha256(encoded).hexdigest()
                    band = c["calibration"]["band"]
                    if not shared and iteration == 0:
                        baseline[band] = digest
                    assert baseline[band] == digest, band
                    nodes += values[0].size
                records.append(
                    {
                        "strategy": "shared" if shared else "separate",
                        "iteration": iteration,
                        "phase": "cold"
                        if iteration == 0
                        else "warmup"
                        if iteration == 1
                        else "warm",
                        "seconds": seconds,
                        "cpu_seconds": cpu_seconds,
                        "profile_range": stage,
                        "python_report_d2h_bytes": python_report_bytes,
                        "nodes": nodes,
                        "completed_nodes_per_second": nodes / seconds,
                        "sampled_device_live_bytes": free_before - free_during,
                        "device_free_before": free_before,
                        "device_free_after": free_after,
                        "device_total_bytes": total,
                        "host_process_maxrss_kib": resource.getrusage(
                            resource.RUSAGE_SELF
                        ).ru_maxrss,
                    }
                )
                del grids, grid
    medians = {
        s: statistics.median(
            r["seconds"] for r in records if r["strategy"] == s and r["phase"] == "warm"
        )
        for s in ("separate", "shared")
    }
    report = {
        "records": records,
        "identity": identities,
        "grid_step": a.grid_step,
        "bands": [c["calibration"]["band"] for c in configs],
        "warm_medians_seconds": medians,
        "shared_over_separate": medians["shared"] / medians["separate"],
        "fingerprints": baseline,
        "inputs": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in a.input},
        "boundary": "Open/plan, warp owner setup, all direct grids/Sun, per-band report/wait, close; no imagery, correction, full exports or process startup",
        "memory_scope": "sampled CUDA free-memory deltas (not peak), process lifetime host maxrss; CuPy pool retained",
        "correctness": "supplementary same-implementation fingerprints; independent physical qualification required",
    }
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
