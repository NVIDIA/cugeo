#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the complete architecture GPU lane and grade every required summary row.

Called by run-merge-gpu.py --nightly after private SDK/Python provisioning.
The architecture runner owns row membership. No row is optional in CI.
"""

import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from gpu_results import native_identities, require_completion, completion_counts, file_identity
import xml.etree.ElementTree as ET


def architecture_results(expected: list[str], summary: Path) -> list[list[str]]:
    rows = [line.split("\t") for line in summary.read_text().splitlines()]
    if (not expected or len(expected) != len(set(expected)) or not rows
            or any(len(row) != 3 or not row[2] or row[1] not in ("PASS", "FAIL", "UNTESTED") for row in rows)
            or sorted(row[0] for row in rows) != sorted(expected)):
        raise ValueError("empty, partial, duplicate or malformed architecture summary")
    return rows


def run_architecture(run, target: Path, identity: dict) -> int:
    env, root, logs = run.env, run.root, run.logs
    for variable, distribution, relative in (
        ("NVIMGCODEC_ROOT", "nvidia-nvimgcodec-cu13", "nvidia/nvimgcodec"),
        ("NVJPEG2K_ROOT", "nvidia-nvjpeg2k-cu13", "nvidia/nvjpeg2k"),
        ("NVCOMP_ROOT", "nvidia-libnvcomp-cu13", "nvidia/libnvcomp"),
    ):
        probe = "import importlib.metadata as m; print(m.distribution(%r).locate_file(%r))" % (distribution, relative)
        env[variable] = subprocess.check_output([env["PYTHON"], "-c", probe], text=True, env=env).strip()
        version = subprocess.check_output([env["PYTHON"], "-c", "import importlib.metadata as m; print(m.version(%r))" % distribution], text=True, env=env).strip()
        sdk = Path(env[variable])
        files = sorted(set(sdk.rglob("*.so*")) | set(sdk.rglob("*.h")))
        if not files:
            raise ValueError(f"required SDK has no headers/libraries: {distribution}")
        identity.setdefault("sdks", {})[distribution] = {"version": version,
            "files": {str(path): file_identity(path)["sha256"] for path in files if path.is_file()}}
    (logs / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    reference = env["CUGEO_RASTER_RASTERIO_PYTHON"]
    # The pinned source-built Rasterio extension shares the base GDAL/NumPy ABI.
    reference_site = subprocess.check_output([reference, "-c",
        "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
    site = subprocess.check_output([env["PYTHON"], "-c",
        "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True).strip()
    (Path(site) / "rasterio_reference.pth").write_text(reference_site + "\n")
    env.update(CUGEO_RASTERIO_FILL_PYTHON=reference, CUGEO_RASTER_RUN_NVCOMP_GPU="1",
        CUGEO_RASTER_ARCHITECTURE_EVIDENCE_ROOT=str(logs / "architecture"),
        CUGEO_RASTER_ARCHITECTURE_TARGET_ROOT=str(target / "architecture"),
        CUGEO_RASTER_GPU_RECORDS=str(logs / "commands"),
        CUGEO_RASTER_COMPUTE_SANITIZER_OUTPUT=str(logs / "sanitizer"),
        COMPUTE_SANITIZER=env.get("COMPUTE_SANITIZER") or env.get("CUGEO_COMPUTE_SANITIZER") or str(Path(env["CUDACXX"]).parent / "compute-sanitizer"))
    env["LD_LIBRARY_PATH"] = ":".join((str(Path(env["CUGEO_PROJ_LIBRARY"]).parent), env["NVIMGCODEC_ROOT"],
        env["NVJPEG2K_ROOT"] + "/lib", env["NVCOMP_ROOT"] + "/lib64",
        env["NVCOMP_ROOT"] + "/lib", env["NVTIFF_ROOT"] + "/lib", env.get("LD_LIBRARY_PATH", "")))
    masks = target / "masks"
    env["CARGO_TARGET_DIR"] = str(masks)
    build_status = run.command("masks-build", ["cargo", "test", "--locked", "--no-default-features", "--features",
            "nvtiff,nvjpeg2k,extension-sentinel2", "--lib", "--no-run", "--message-format=json"])
    if build_status:
        run.outcome("masks-build", "mask qualifier build failed; see masks-build.log")
    compiled = []
    for line in (logs / "masks-build.log").read_text().splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if row.get("reason") == "compiler-artifact" and row.get("executable") and row["target"]["name"] == "cugeo_raster":
                compiled.append(row["executable"])
    if len(compiled) != 1:
        run.outcome("masks-build", "mask build produced no unique library test executable")
    env.update(CUGEO_RASTER_MASKS_TEST_BINARY=compiled[0] if len(compiled) == 1 else str(masks / "missing-test-binary"),
        CUGEO_RASTER_LIBRARY=str(masks / "debug/libcugeo_raster.so"))
    status = run.command("masks-library", ["cargo", "build", "--locked", "--no-default-features", "--features", "nvtiff,nvjpeg2k,extension-sentinel2"])
    run.outcome("masks-library", "mask library build failed; see masks-library.log" if status else "")
    if len(compiled) == 1 and build_status == 0:
        run.outcome("masks-build")
    expected = subprocess.check_output(["bash", "tools/test-architecture.sh", "--list-gpu"], cwd=root, env=env, text=True).splitlines()
    (logs / "selected-rows.json").write_text(json.dumps(expected) + "\n")
    for name in expected:
        run.outcome(name, "selected architecture row has not completed", pending=True)
    status = run.command("architecture", ["bash", "-x", "tools/test-architecture.sh", "gpu"])
    summaries = list((logs / "architecture/runs").glob("*.tsv"))
    try:
        if len(summaries) != 1:
            raise ValueError("missing or ambiguous architecture summary")
        rows = architecture_results(expected, summaries[0])
        for name, result, detail in rows:
            run.outcome(name, "" if result == "PASS" else f"{result}: {detail}")
        if status:
            raise ValueError(f"architecture wrapper exited {status}")
        run.outcome("architecture")
        records = list((logs / "commands").glob("*/runtime.command.json"))
        if not records:
            raise ValueError("architecture recorded no live commands")
        for record in records:
            require_completion(record.parent / "runtime.json")
            report = ET.parse(record.parent / "merge.junit.xml").getroot()
            if report.find("testcase") is None or report.findall("./testcase/failure"):
                raise ValueError(f"incomplete or failing command: {record}")
        failures = [case.get("name") for case in run.report if case.get("name") != "required-selection" and case.find("failure") is not None]
        run.outcome("required-selection", f"failed steps: {failures}" if failures else "")
    except (OSError, ValueError, ET.ParseError) as error:
        run.outcome("required-selection", str(error))
    summaries_record = []
    for record in sorted((logs / "commands").glob("*/runtime.command.json")):
        command = json.loads(record.read_text())
        try:
            counts = completion_counts(record.parent / "runtime.json")
        except (OSError, ValueError, KeyError) as error:
            counts = {"unavailable": str(error)}
        summaries_record.append({"record": str(record.relative_to(logs)), "row": command.get("row"),
            "counts": counts, "exit": command["exit"]})
    (logs / "counts.json").write_text(json.dumps(summaries_record, indent=2) + "\n")
    libraries = sorted(set(target.glob("**/debug/libcugeo_raster.so")))
    if libraries:
        try:
            identity["native"] = native_identities(libraries, env, logs)
        except (OSError, ValueError) as error:
            run.outcome("native-identities", str(error))
    else:
        run.outcome("native-identities", "no native Raster library was built")
    (logs / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    return int(bool(run.report.findall("./testcase/failure")))
