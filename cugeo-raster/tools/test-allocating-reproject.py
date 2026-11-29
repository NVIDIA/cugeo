#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the finite host/on-demand CuPy suites against installed product packages.

Requires an installed native/Python pair under the current interpreter prefix.
Reference fixtures are read from this source tree; product imports and native
payloads must remain inside the installation. Missing inputs, an empty suite,
or any skip in a requested qualification fail closed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--sanitizer", action="store_true",
                        help="select successful device workflows for zero-error memory checking")
    args = parser.parse_args()
    if args.sanitizer and not args.gpu:
        parser.error("--sanitizer requires --gpu")
    import cugeo.proj
    import cugeo.raster
    from cugeo.proj import native_library_path
    from cugeo.raster._ffi.library import _library_path

    prefix = Path(sys.prefix).resolve()
    root = Path(__file__).resolve().parents[1]
    sources = {
        "proj_python": Path(cugeo.proj.__file__).resolve(),
        "raster_python": Path(cugeo.raster.__file__).resolve(),
        "proj_native": native_library_path().resolve(),
        "raster_native": _library_path().resolve(),
        "proj_header": prefix / "include/cugeo/proj/resolution.h",
        "raster_header": Path(cugeo.raster.__file__).resolve().parent / "include/cugeo/raster/raster.h",
    }
    if not all(path.is_relative_to(prefix) and path.is_file() for path in sources.values()):
        raise SystemExit("qualification requires installed product packages/payloads: " + str(sources))
    header_hashes = {}
    for library, installed in (("cugeo-proj", prefix / "include"),
                               ("cugeo-raster", sources["raster_header"].parents[2])):
        source = root.parent / library / "include"
        if library == "cugeo-raster":
            contract = dict(line.split("=", 1) for raw in (root / "config/production-build.txt").read_text().splitlines()
                if (line := raw.strip()) and not line.startswith("#"))
            relative = [Path(item).relative_to("include") for item in contract["package.base"].split(";")
                if item.startswith("include/")]
        else:
            relative = [p.relative_to(source) for p in source.rglob("*")
                if p.is_file() and p.suffix in (".h", ".hpp", ".cuh")]
        if not relative:
            raise SystemExit("empty installed header identity check")
        for name in relative:
            header, target = source / name, installed / name
            expected = hashlib.sha256(header.read_bytes()).hexdigest()
            if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise SystemExit("installed header/source identity mismatch: " + str(target))
            header_hashes[str(target)] = expected
    sys.path.insert(0, str(root))
    modules = ["python_tests.test_allocating_reproject_gpu"] if args.gpu else [
        "python_tests.test_allocating_reproject", "python_tests.test_suggested_output",
        "python_tests.test_grid_utilities", "python_tests.test_grid_boundary",
    ]
    if args.gpu:
        if not os.environ.get("CUGEO_GPU_HELD"):
            raise SystemExit("GPU qualification requires gpu_run admission")
        os.environ["CUGEO_RASTER_RUN_ALLOCATING_REPROJECT_GPU"] = "1"
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    if args.sanitizer:
        def leaves(group):
            for test in group:
                if isinstance(test, unittest.TestSuite):
                    yield from leaves(test)
                else:
                    yield test
        omitted = {
            "test_cupy_pool_capacity_failure_and_eventual_release",
            "test_native_ancillary_allocator_exact_capacity_and_resource_code",
            "test_incompatible_current_context_refuses_and_restores",
            "test_partial_native_provider_submission_drains_and_releases",
            "test_late_device_error_cannot_publish_a_completed_receipt",
            "test_native_preparation_allocator_error_rolls_back",
        }
        selected = list(leaves(suite))
        print(json.dumps(dict(intentional_error_controls_omitted=[t.id() for t in selected
            if t._testMethodName in omitted])), flush=True)
        suite = unittest.TestSuite(t for t in selected if t._testMethodName not in omitted)
    if not suite.countTestCases():
        raise SystemExit("empty installed allocation suite")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    for name, module in sys.modules.items():
        if name.startswith(("cugeo.raster", "cugeo.proj")):
            path = getattr(module, "__file__", None)
            if path is not None and not Path(path).resolve().is_relative_to(prefix):
                raise SystemExit("product import escaped installation: " + name)
    print(json.dumps(dict(installed={key: str(value) for key, value in sources.items()}, headers=header_hashes,
        tests=result.testsRun, skips=len(result.skipped), failures=len(result.failures), errors=len(result.errors))))
    return 0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
