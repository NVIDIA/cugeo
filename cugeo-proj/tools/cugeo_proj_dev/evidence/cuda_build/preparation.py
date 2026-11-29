# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fresh-process wall-time measurement of CUDA plan preparation.

Each sample runs in a new interpreter with ``CUDA_MODULE_LOADING=EAGER`` so
context establishment and module loading start from an uninitialised process.
"""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any

from ...paths import ROOT
from ...percentile import percentile
from ..device_identity import cuda_runtime_lane
from .common import EvidenceError


class CError(ctypes.Structure):
    _fields_ = [
        ("abi_size", ctypes.c_uint32),
        ("code", ctypes.c_uint32),
        ("message", ctypes.c_char * 512),
    ]



class CrsPlanOptions(ctypes.Structure):
    _fields_ = [
        ("abi_size", ctypes.c_uint32),
        ("source_crs", ctypes.c_char_p),
        ("target_crs", ctypes.c_char_p),
        ("dimensions", ctypes.c_uint32),
        ("always_xy", ctypes.c_uint32),
        ("allow_ballpark", ctypes.c_uint32),
        ("allow_network", ctypes.c_uint32),
        ("allow_identity", ctypes.c_uint32),
    ]



class NativeLibrary:
    """Minimal owner for the public plan/preparation ABI."""

    def __init__(self, path: pathlib.Path):
        self.lib = ctypes.CDLL(str(path.resolve()))
        self.lib.cugeo_proj_abi_version.argtypes = []
        self.lib.cugeo_proj_abi_version.restype = ctypes.c_uint32
        observed = self.lib.cugeo_proj_abi_version()
        if observed != 12:
            raise EvidenceError(f"cugeo-proj ABI {observed} is incompatible with ABI 12")
        void_pp = ctypes.POINTER(ctypes.c_void_p)
        self.lib.cugeo_proj_plan_create_crs.argtypes = [
            ctypes.POINTER(CrsPlanOptions),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            void_pp,
            ctypes.POINTER(CError),
        ]
        self.lib.cugeo_proj_plan_create_crs.restype = ctypes.c_uint32
        self.lib.cugeo_proj_plan_release.argtypes = [ctypes.c_void_p]
        self.lib.cugeo_proj_prepare_cuda.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            void_pp,
            ctypes.POINTER(CError),
        ]
        self.lib.cugeo_proj_prepare_cuda.restype = ctypes.c_uint32
        self.lib.cugeo_proj_prepared_release.argtypes = [ctypes.c_void_p]
        self.lib.cugeo_proj_prepared_explain.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(CError),
        ]
        self.lib.cugeo_proj_prepared_explain.restype = ctypes.c_uint32
        self.lib.cugeo_proj_workspace_create.argtypes = [
            ctypes.c_void_p,
            void_pp,
            ctypes.POINTER(CError),
        ]
        self.lib.cugeo_proj_workspace_create.restype = ctypes.c_uint32
        self.lib.cugeo_proj_workspace_release.argtypes = [ctypes.c_void_p]

    @staticmethod
    def _new_error() -> CError:
        value = CError()
        value.abi_size = ctypes.sizeof(CError)
        return value

    @staticmethod
    def _check(result: int, error: CError, where: str) -> None:
        if result:
            detail = bytes(error.message).split(b"\0", 1)[0].decode(
                "utf-8", "replace"
            )
            raise EvidenceError(f"{where} failed ({result}): {detail}")



def _profile_preparation_once(
    native: NativeLibrary,
    profile_id: str,
    source_crs: str,
    target_crs: str,
    direction: str,
    context: int,
) -> dict[str, Any]:
    if direction == "inverse":
        source_crs, target_crs = target_crs, source_crs
    plan = ctypes.c_void_p()
    prepared = ctypes.c_void_p()
    workspace = ctypes.c_void_p()
    source_bytes = source_crs.encode("utf-8")
    target_bytes = target_crs.encode("utf-8")
    options = CrsPlanOptions(
        ctypes.sizeof(CrsPlanOptions), source_bytes, target_bytes, 2, 1, 0, 0, 0
    )
    started = time.perf_counter_ns()
    error = native._new_error()
    phase = time.perf_counter_ns()
    native._check(
        native.lib.cugeo_proj_plan_create_crs(
            ctypes.byref(options), 0, 0, None,  ctypes.byref(plan), ctypes.byref(error)
        ),
        error,
        "cugeo_proj_plan_create_crs",
    )
    plan_ns = time.perf_counter_ns() - phase
    try:
        error = native._new_error()
        phase = time.perf_counter_ns()
        native._check(
            native.lib.cugeo_proj_prepare_cuda(
                plan, context, None, 0, 0, None,  ctypes.byref(prepared), ctypes.byref(error)
            ),
            error,
            "cugeo_proj_prepare_cuda",
        )
        prepare_ns = time.perf_counter_ns() - phase
        error = native._new_error()
        phase = time.perf_counter_ns()
        native._check(
            native.lib.cugeo_proj_workspace_create(
                prepared, 0, 0, None,  ctypes.byref(workspace), ctypes.byref(error)
            ),
            error,
            "cugeo_proj_workspace_create",
        )
        workspace_ns = time.perf_counter_ns() - phase
        total_ns = time.perf_counter_ns() - started
        required = ctypes.c_size_t()
        error = native._new_error()
        native._check(
            native.lib.cugeo_proj_prepared_explain(
                prepared, None, 0, ctypes.byref(required), ctypes.byref(error)
            ),
            error,
            "cugeo_proj_prepared_explain(size)",
        )
        buffer = ctypes.create_string_buffer(required.value)
        error = native._new_error()
        native._check(
            native.lib.cugeo_proj_prepared_explain(
                prepared,
                buffer,
                len(buffer),
                ctypes.byref(required),
                ctypes.byref(error),
            ),
            error,
            "cugeo_proj_prepared_explain",
        )
        explain = json.loads(buffer.value)
        return {
            "profile": profile_id,
            "direction": direction,
            "artifact_ids": explain.get("cuda_artifacts", [explain.get("artifact_id")]),
            "plan_create_crs_ns": plan_ns,
            "prepare_cuda_ns": prepare_ns,
            "workspace_create_ns": workspace_ns,
            "total_ns": total_ns,
        }
    finally:
        if workspace:
            native.lib.cugeo_proj_workspace_release(workspace)
        if prepared:
            native.lib.cugeo_proj_prepared_release(prepared)
        if plan:
            native.lib.cugeo_proj_plan_release(plan)



def _run_preparation_probe(library: pathlib.Path, device: int) -> dict[str, Any]:
    import cupy as cp

    with cp.cuda.Device(device):
        phase = time.perf_counter_ns()
        cp.cuda.Device(device).use()
        cp.cuda.runtime.free(0)
        context_ns = time.perf_counter_ns() - phase
        context = int(cp.cuda.driver.ctxGetCurrent())
        if not context:
            raise EvidenceError("CUDA context establishment returned a null context")

        # CUDA_MODULE_LOADING=EAGER makes this boundary include registration and
        # loading of the library's embedded CUDA modules without launching a
        # projection kernel.  The second free(0) flushes runtime activation.
        phase = time.perf_counter_ns()
        native = NativeLibrary(library)
        cp.cuda.runtime.free(0)
        module_load_ns = time.perf_counter_ns() - phase

        operations = [
            _profile_preparation_once(
                native,
                "wgs84-utm-zone31-north",
                "EPSG:4326",
                "EPSG:32631",
                direction,
                context,
            )
            for direction in ("forward", "inverse")
        ]
        lane = cuda_runtime_lane(cp)
        return {
            "context_establishment_ns": context_ns,
            "module_registration_and_load_ns": module_load_ns,
            "operations": operations,
            "gpu": {
                **lane,
                "device_id": device,
                "cupy_version": cp.__version__,
                "nvrtc_version": list(cp.cuda.nvrtc.getVersion()),
            },
        }



def _probe_subprocess(library: pathlib.Path, device: int) -> dict[str, Any]:
    environment = dict(os.environ)
    environment["CUDA_MODULE_LOADING"] = "EAGER"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.cugeo_proj_dev.evidence.collect_cuda_build_evidence",
            "--internal-preparation-probe",
            "--library",
            str(library),
            "--device",
            str(device),
        ],
        cwd=ROOT,
        env=environment,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        raise EvidenceError(
            f"preparation probe failed ({result.returncode}): {result.stderr.strip()}"
        )
    return json.loads(result.stdout)



def _distribution(values: list[int]) -> dict[str, Any]:
    return {
        "raw_ns": values,
        "median_ns": statistics.median(values),
        "p97_5_ns": percentile(values, 0.975),
    }



def _measure_preparation(
    library: pathlib.Path, device: int, warmups: int, samples: int
) -> dict[str, Any]:
    if warmups < 5:
        raise EvidenceError("preparation measurement requires at least 5 warmups")
    if samples < 21:
        raise EvidenceError("preparation measurement requires at least 21 samples")
    for _ in range(warmups):
        _probe_subprocess(library, device)
    retained = [_probe_subprocess(library, device) for _ in range(samples)]
    operation_keys = [
        (item["profile"], item["direction"], tuple(item["artifact_ids"]))
        for item in retained[0]["operations"]
    ]
    if any(
        [
            (item["profile"], item["direction"], tuple(item["artifact_ids"]))
            for item in probe["operations"]
        ]
        != operation_keys
        for probe in retained[1:]
    ):
        raise EvidenceError("preparation probes returned inconsistent operation sets")
    operations = []
    for index, (profile, direction, artifact_ids) in enumerate(operation_keys):
        operations.append(
            {
                "profile": profile,
                "direction": direction,
                "artifact_ids": list(artifact_ids),
                "plan_create_crs": _distribution(
                    [
                        probe["operations"][index]["plan_create_crs_ns"]
                        for probe in retained
                    ]
                ),
                "prepare_cuda": _distribution(
                    [
                        probe["operations"][index]["prepare_cuda_ns"]
                        for probe in retained
                    ]
                ),
                "workspace_create": _distribution(
                    [
                        probe["operations"][index]["workspace_create_ns"]
                        for probe in retained
                    ]
                ),
                "total": _distribution(
                    [probe["operations"][index]["total_ns"] for probe in retained]
                ),
            }
        )
    gpu = retained[0]["gpu"]
    if any(
        probe["gpu"]["device_name"] != gpu["device_name"]
        for probe in retained[1:]
    ):
        raise EvidenceError("preparation probes ran on inconsistent GPU models")
    return {
        "measured": True,
        "timer": "time.perf_counter_ns wall time",
        "cuda_module_loading": "EAGER",
        "warmup_processes": warmups,
        "sample_processes": samples,
        "context_establishment": _distribution(
            [probe["context_establishment_ns"] for probe in retained]
        ),
        "module_registration_and_load": _distribution(
            [probe["module_registration_and_load_ns"] for probe in retained]
        ),
        "operations": operations,
        "gpu": gpu,
        "steady_state_gate_included": False,
    }



def _not_measured_preparation() -> dict[str, Any]:
    return {
        "measured": False,
        "reason": "resources-only collection; no live CUDA preparation samples requested",
        "steady_state_gate_included": False,
    }
