# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Source-only serial resident L1B results with caller-owned prepared tables."""

import hashlib
import json
import time
from pathlib import Path

import cupy as cp
from file_runner import run_multiband_files
from multiband import validate
from run import DEFAULT_OUTPUT_DEMAND, validate_demand


def load_observations(manifest):
    records = json.loads(Path(manifest).read_text())["observations"]
    if not records:
        raise ValueError("A nonempty observation manifest is required")
    observations, identities = [], set()
    for record in records:
        identity = record["product_id"], record["observation_index"]
        if identity in identities or type(identity[1]) is not int or identity[1] < 0:
            raise ValueError("Distinct product/observation indices are required")
        identities.add(identity)
        configs = []
        for declared in record["inputs"]:
            payload = Path(declared["path"]).read_bytes()
            if hashlib.sha256(payload).hexdigest() != declared["sha256"]:
                raise ValueError("Configuration manifest identity changed")
            config = json.loads(payload)
            if Path(config["paths"]["granule"]).name != identity[0]:
                raise ValueError(
                    "Manifest product differs from original input identity"
                )
            configs.append(config)
        observations.append({**record, "configurations": tuple(configs)})
    return observations


def iter_multigranule(
    observations,
    *,
    stream,
    lut_resources,
    output_demand=DEFAULT_OUTPUT_DEMAND,
    **options,
):
    """Yield completed resident products, grids, identities and resource receipts.

    Iteration is serial on the supplied stream and creating host thread. All
    requests validate before the first registration or execution, on first next().
    The caller owns lut_resources and keeps its tables live through iteration.
    Each result owns its arrays, including diagnostic visibility in its receipt;
    they survive iterator close/exhaustion and table closure. Release the result
    and its array aliases before next() to bound retained granule storage.
    The suspended iterator retains no yielded result. close() submits no work
    and closes no caller resource. Processing errors propagate after the
    multiband owner's cleanup; no result is yielded for the failing granule.
    processing_seconds covers registration, file decoding, completed processing and
    resource receipts, excluding caller consumption and time between next() calls.
    """
    validate_demand(
        output_demand,
        options.get("correction", "sequential"),
        options.get("ordering", "ortho-first"),
    )
    observations = tuple(observations)
    if not observations:
        raise ValueError("No observations selected")
    for observation in observations:
        validate(
            observation["configurations"],
            output_demand,
            options.get("correction", "sequential"),
            options.get("ordering", "ortho-first"),
        )
    for observation in observations:
        yield _run_observation(
            observation, stream, lut_resources, output_demand, options
        )


def _run_observation(observation, stream, resources, demand, options):
    configs = observation["configurations"]
    before = resources.tables.receipt()
    tick = time.monotonic()
    resources.register(configs)
    cp.cuda.nvtx.RangePush("granule/pipeline")
    try:
        products, grids, receipt = run_multiband_files(
            configs,
            stream=stream,
            lut_resources=resources,
            output_demand=demand,
            **options,
        )
    finally:
        cp.cuda.nvtx.RangePop()
    tables = resources.receipt(before)
    return {
        "product_id": observation["product_id"],
        "observation_index": observation["observation_index"],
        "input_manifest": observation["inputs"],
        "configurations": configs,
        "products": products,
        "grids": grids,
        "receipt": receipt,
        "prepared_tables": tables,
        "processing_seconds": time.monotonic() - tick,
    }
