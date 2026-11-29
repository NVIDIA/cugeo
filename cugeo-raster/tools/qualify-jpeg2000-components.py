#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build/run a focused native SDK probe against synthetic GDAL 3.8.4 fixtures.

On-demand GPU qualification; host tests discover this entry through unittest.
Requires the public release wheel, its installed SDK and an explicit CUDA toolkit.
It never installs or modifies the SDK. Outputs identity.json, result.json, compiler.log,
probe binary and fixture manifests under --output. Missing inputs fail closed.
All runtime cases execute inside gpu_run admission; no production API is used.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.generate_jpeg2000_components import generate, verify as corpus
from scripts.generate_jpeg2000_qualification import sha256

SDK_PACKAGE = "nvidia-nvjpeg2k-cu13"
SDK_VERSION = "0.12.0.58"
SDK_WHEEL_SHA256 = "ab7792d78611c86e74fc797f49d92fc4ad329214aac3b42fa0f43efa073f09e8"
GPU_RUN = ROOT.parent / "cugeo-geometry/tools/gpu_run"
NATIVE = ROOT / "tests/nvjpeg2k_components.cpp"


def command(argv, **kwargs):
    return subprocess.run([str(x) for x in argv], check=True, text=True,
                          capture_output=True, **kwargs).stdout.strip()


def native_environment(device: str):
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["CUDA_VISIBLE_DEVICES"] = device
    return environment


def sdk_identity(prefix: Path, wheel: Path):
    if sha256(wheel) != SDK_WHEEL_SHA256:
        raise RuntimeError("SDK wheel differs from the public release artifact")
    distributions = [d for d in importlib.metadata.distributions(path=[str(prefix.parents[1])])
                     if d.metadata.get("Name") == SDK_PACKAGE]
    if len(distributions) != 1 or distributions[0].version != SDK_VERSION:
        raise RuntimeError("require one installed public SDK release distribution")
    distribution = distributions[0]
    if Path(distribution.locate_file("nvidia/nvjpeg2k")).resolve() != prefix:
        raise RuntimeError("SDK prefix differs from the installed distribution")
    files = {"header": "include/nvjpeg2k.h", "version_header": "include/nvjpeg2k_version.h",
             "library": "lib/libnvjpeg2k.so.0"}
    identity = {"sdk_package": SDK_PACKAGE, "sdk_version": distribution.version,
                "sdk_prefix": str(prefix), "wheel": str(wheel), "wheel_sha256": sha256(wheel),
                "metadata_sha256": hashlib.sha256(distribution.read_text("METADATA").encode()).hexdigest()}
    with zipfile.ZipFile(wheel) as archive:
        for key, relative in files.items():
            installed = prefix / relative
            expected = hashlib.sha256(archive.read("nvidia/nvjpeg2k/" + relative)).hexdigest()
            if sha256(installed) != expected:
                raise RuntimeError(f"installed SDK {key} differs from the public wheel")
            identity[key + "_sha256"] = expected
    identity["library"] = str((prefix / files["library"]).resolve())
    return identity


def verify_linkage(ldd: str, library: Path):
    loaded = [line.split("=>", 1)[1].split()[0] for line in ldd.splitlines()
              if "libnvjpeg2k.so.0 =>" in line]
    if len(loaded) != 1 or Path(loaded[0]).resolve() != library:
        raise RuntimeError("probe does not resolve the isolated SDK library")


def subset(raw: bytes, bands: int, ids: list[int]) -> bytes:
    if not raw or not ids or len(raw) % bands or any(i < 0 or i >= bands for i in ids):
        raise ValueError("invalid subset population")
    return bytes(raw[p + i] for p in range(0, len(raw), bands) for i in ids)


def verify_comparison(row, samples, *, pixel_mismatch=False):
    if (type(row) is not dict or type(samples) is not int or samples <= 0
            or not nonnegative_integers(row, ("comparison_attempted_samples", "compared_samples",
                                               "parse_status", "selection_status", "decode_status", "query_status"))
            or row.get("comparison_attempted_samples") != samples
            or row.get("compared_samples") != (0 if pixel_mismatch else samples)
            or (row.get("parse_status"), row.get("selection_status"), row.get("decode_status")) != (0, 0, 0)
            or row.get("query_status") not in (0, 600)):
        raise RuntimeError("incomplete native comparison")


def load_json(raw):
    def invalid_constant(value):
        raise RuntimeError(f"native JSON requires integer numbers: {value}")
    result = json.loads(raw, parse_constant=invalid_constant, parse_float=invalid_constant)
    if type(result) is not dict:
        raise RuntimeError("native identity/result requires a JSON object")
    return result


def nonnegative_integers(row, names):
    return all(type(row.get(name)) is int and row[name] >= 0 for name in names)


def verify_result(row, samples: int, mode: str):
    if type(row) is not dict:
        raise RuntimeError("native result requires an object")
    expected = {"complete": (0, 0, 0), "corrupt": (3, -1, -1),
                "unsupported": (0, 4, -1), "resource": (0, 0, row.get("decode_status"))}[mode]
    statuses = tuple(row.get(k) for k in ("parse_status", "selection_status", "decode_status"))
    if (any(type(status) is not int for status in statuses) or statuses != expected
            or not nonnegative_integers(row, ("compared_samples",))
            or row["compared_samples"] != samples or row.get("cleanup_verified") is not True):
        raise RuntimeError("native status, population or cleanup differs")
    if mode == "complete":
        verify_comparison(row, samples)
    if mode == "resource":
        evidence = row.get("allocation_evidence", {})
        if (type(evidence) is not dict or not nonnegative_integers(evidence, ("before", "after", "operation"))
                or not nonnegative_integers(row, ("decode_operation", "rejected_device_allocations",
                                                  "outstanding_device_bytes", "outstanding_pinned_bytes"))):
            raise RuntimeError("resource evidence requires nonnegative integer IDs and counters")
        operation = row.get("decode_operation", 0)
        before, after = evidence.get("before", -1), evidence.get("after", -1)
        if (row.get("decode_status") not in (5, 6) or row.get("resource_failure_proven") is not True
                or operation <= 0 or evidence.get("operation") != operation
                or evidence.get("owner_matches") is not True or evidence.get("allocation") is not True
                or after <= before or row.get("rejected_device_allocations") != after
                or row.get("outstanding_device_bytes") != 0 or row.get("outstanding_pinned_bytes") != 0):
            raise RuntimeError("resource outcome lacks current decode allocation-rejection evidence")


def save_report(output, report):
    temporary = output / "result.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output / "result.json")


def verify_release_failure(row, samples, returncode, *, pixel_mismatch=False):
    if (type(row) is not dict or not nonnegative_integers(row, (
            "decode_status", "cleanup_status", "compared_samples", "rejected_device_releases",
            "outstanding_device_bytes", "outstanding_pinned_bytes", "cleanup_drain_status",
            "state_destroy_invocations", "state_destroy_status", "state_destroy_release_callbacks",
            "cleanup_failures", "repeated_cleanup_status"))
            or row.get("cleanup_verified") is not False or type(returncode) is not int):
        raise RuntimeError("release failure requires typed native status, counters and cleanup flag")
    verify_comparison(row, samples, pixel_mismatch=pixel_mismatch)
    if (row.get("cleanup_drain_status") != 0 or row.get("state_destroy_invocations") != 1
            or row.get("state_destroy_status") != 5 or row.get("state_destroy_release_callbacks", 0) <= 0
            or row.get("release_rejection_stage") != "state-destroy"
            or row.get("rejected_device_releases") != 1):
        raise RuntimeError("release failure did not target one state destroy callback")
    if (returncode != (2 if pixel_mismatch else 1) or row.get("cleanup_status") != 5
            or row.get("cleanup_failures") != 1
            or row.get("repeated_cleanup_status") != 5 or row.get("cleanup_verified") is not False
            or row.get("outstanding_device_bytes") != 0 or row.get("outstanding_pinned_bytes") != 0):
        raise RuntimeError("release failure lost original error or remaining cleanup")


def run_suite(args):
    report = {"success": False, "synthetic": True, "authentic_cases": 0,
              "phase": "admission", "cases": [], "controls": []}
    save_report(args.output, report)
    try:
        command([sys.executable, GPU_RUN, "--held", "--exclusive", "--quiet", "--device", args.device])
        report["phase"] = "inputs"
        fixtures_dir = args.output / "fixtures"
        records = corpus(fixtures_dir)
        report["identity"] = load_json((args.output / "identity.json").read_text())
        current_sdk = sdk_identity(args.sdk_prefix, args.sdk_wheel)
        if any(report["identity"].get(key) != value for key, value in current_sdk.items()):
            raise RuntimeError("SDK identity changed after compilation")
        binary = args.output / "probe"
        if sha256(binary) != report["identity"]["binary_sha256"]:
            raise RuntimeError("probe binary changed")
        linkage = command(["ldd", binary], env=native_environment(args.device))
        verify_linkage(linkage, Path(current_sdk["library"]))
        for path, digest in report["identity"]["linked_library_sha256"].items():
            if sha256(Path(path)) != digest:
                raise RuntimeError("linked library changed after compilation")
        if sha256(fixtures_dir / "SOURCE_MANIFEST.json") != report["identity"]["fixture_manifest_sha256"]:
            raise RuntimeError("fixture manifest changed after compilation")
        report["device"] = command(["nvidia-smi", "-i", args.device,
            "--query-gpu=name,uuid,driver_version,memory.total,memory.used", "--format=csv,noheader"])
        report["phase"] = "native"
        report["resource_evidence_controls"] = load_json(command(
            [binary, "--resource-controls"], env=native_environment(args.device)))
        if (len(report["resource_evidence_controls"]) != 1
                or report["resource_evidence_controls"].get("resource_evidence_controls") is not True):
            raise RuntimeError("native resource evidence controls did not run")
        run_cases(args, report, records, fixtures_dir, binary)
        report["success"] = True
        report["phase"] = "complete"
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        save_report(args.output, report)


def run_cases(args, report, records, fixtures_dir, binary):
    report["failures"] = []
    def invoke(fixture, ids, expected, mode="complete", encoded=None, rejection=0, label=None):
        shape = fixture["structure"]
        ordinal = len(report["cases"]) + len(report["controls"])
        oracle = args.output / f"{fixture['id']}-{ordinal}-{mode}-{label or 'expected'}.oracle.bip"
        oracle.write_bytes(expected)
        argv = [binary, encoded or fixtures_dir / fixture["artifact"]["path"], oracle,
                shape["width"], shape["height"], shape["components"], shape["sample_bits"],
                ",".join(map(str, ids)) if ids else "all", mode]
        result = subprocess.run(list(map(str, argv)), text=True, capture_output=True,
                                env=native_environment(args.device))
        row = {"fixture": fixture["id"], "ids": ids, "mode": mode,
               "oracle_sha256": sha256(oracle), "command": list(map(str, argv)),
               "returncode": result.returncode, "stderr": result.stderr}
        if rejection:
            if result.stdout:
                row.update(load_json(result.stdout))
            row["control"] = label
            report["controls"].append(row)
            if mode == "release-error":
                verify_release_failure(row, len(expected), result.returncode, pixel_mismatch=rejection == 2)
            elif rejection == 2:
                verify_comparison(row, len(expected), pixel_mismatch=True)
                if not row.get("cleanup_verified"):
                    raise RuntimeError("pixel control cleanup differs")
            if result.returncode != rejection:
                raise RuntimeError(f"{label} control did not reject by comparison code")
        else:
            report["cases"].append(row)
            if result.stdout:
                row.update(load_json(result.stdout))
            if result.returncode:
                raise RuntimeError(f"native probe failed: decode_status={row.get('decode_status')}; {result.stderr}")
            verify_result(row, len(expected) if mode == "complete" else 0, mode)
    def attempt(*argv, **kwargs):
        try:
            invoke(*argv, **kwargs)
        except (RuntimeError, ValueError) as error:
            failure = {"fixture": argv[0]["id"], "mode": kwargs.get("mode", "complete"),
                       "control": kwargs.get("label"), "error": str(error)}
            report["failures"].append(failure)
            return failure
    for fixture in records:
        bands = fixture["structure"]["components"]
        raw = (fixtures_dir / fixture["oracle"]["pixels"]["path"]).read_bytes()
        attempt(fixture, [], raw)
        ids = sorted({0, bands // 2, bands - 1})
        attempt(fixture, ids, subset(raw, bands, ids))
        if bands == 9:
            attempt(fixture, [8], subset(raw, bands, [8]))
            attempt(fixture, [0, 4, 8], subset(raw, bands, [1, 4, 8]), rejection=2, label="wrong-component")
            attempt(fixture, [], subset(raw, bands, list(reversed(range(bands)))), rejection=2, label="wrong-order")
            bad = bytearray(raw)
            bad[-1] ^= 1
            attempt(fixture, [], bytes(bad), rejection=2, label="wrong-value")
            attempt(fixture, [], b"", rejection=3, label="empty-comparison")
            attempt(fixture, [], raw, mode="release-error", rejection=1, label="free-callback")
            attempt(fixture, [], bytes(bad), mode="release-error", rejection=2, label="free-callback-and-pixel-error")
            attempt(fixture, [8, 0], subset(raw, bands, [8, 0]), mode="unsupported")
            attempt(fixture, [4, 4], subset(raw, bands, [4, 4]), mode="unsupported")
            broken = args.output / f"{fixture['id']}-truncated.jp2"
            broken.write_bytes((fixtures_dir / fixture["artifact"]["path"]).read_bytes()[:16])
            attempt(fixture, [], raw, mode="corrupt", encoded=broken)
    report["resource_failures"] = []
    for fixture in records:
        if fixture["structure"]["components"] == 9:
            raw = (fixtures_dir / fixture["oracle"]["pixels"]["path"]).read_bytes()
            failure = attempt(fixture, [], raw, mode="resource")
            if failure:
                report["resource_failures"].append(failure)
    if report["failures"]:
        raise RuntimeError(json.dumps(report["failures"]))
    print(json.dumps({"cases": len(report["cases"]), "controls": len(report["controls"]),
                      "compared_samples": sum(c["compared_samples"] for c in report["cases"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk-prefix", "sdk-wheel", "cuda-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--admitted", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("sdk_prefix", "sdk_wheel", "cuda_root", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    save_report(args.output, {"success": False, "phase": "preparation"})
    try:
        execute(args)
    except Exception as error:
        report = load_json((args.output / "result.json").read_text())
        report["success"] = False
        report.setdefault("error", str(error))
        save_report(args.output, report)
        raise


def execute(args):
    if args.admitted:
        run_suite(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    identity = sdk_identity(args.sdk_prefix, args.sdk_wheel)
    library = Path(identity["library"])
    compiler = os.environ.get("CXX", "c++")
    argv = [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", NATIVE,
            "-I" + str(args.sdk_prefix / "include"), "-I" + str(args.cuda_root / "include"),
            library, "-L" + str(args.cuda_root / "lib64"), "-lcudart",
            "-Wl,-rpath," + str(library.parent), "-Wl,-rpath," + str(args.cuda_root / "lib64"),
            "-o", args.output / "probe"]
    compilation = subprocess.run(list(map(str, argv)), text=True, capture_output=True)
    (args.output / "compiler.log").write_text(compilation.stdout + compilation.stderr)
    compilation.check_returncode()
    identity.update({
        "compiler": command([compiler, "--version"]), "cuda": command([args.cuda_root / "bin/nvcc", "--version"]),
        "compile_command": list(map(str, argv)), "binary_sha256": sha256(args.output / "probe"),
        "probe_source_sha256": sha256(NATIVE), "runner_sha256": sha256(Path(__file__)),
        "generator_sha256": sha256(ROOT / "scripts/generate_jpeg2000_components.py"),
        "ldd": command(["ldd", args.output / "probe"], env=native_environment(args.device))})
    verify_linkage(identity["ldd"], library)
    generate(args.output / "fixtures")
    identity["fixture_manifest_sha256"] = sha256(args.output / "fixtures/SOURCE_MANIFEST.json")
    identity["linked_library_sha256"] = {
        line.split("=>", 1)[1].split()[0]: sha256(Path(line.split("=>", 1)[1].split()[0]))
        for line in identity["ldd"].splitlines() if "=> /" in line}
    (args.output / "identity.json").write_text(json.dumps(identity, indent=2) + "\n")
    print(command([sys.executable, GPU_RUN, "--device", args.device, "--exclusive", "--quiet", "--timeout", "900", "--",
                   sys.executable, Path(__file__).resolve(), *sys.argv[1:], "--admitted"]))
    print((args.output / "result.json").resolve())


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(error.stderr, file=sys.stderr)
        raise SystemExit(error.returncode) from error
