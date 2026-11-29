#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""On-demand installed physical consumers; run requires exclusive GPU admission.

Build reads installed headers and the clients in --source, an extracted source
archive. Run temporarily withholds/restores this private prefix's artifacts.
--rust-executable supplies the same archived physical.rs built against
that archive through its public Rust API with the selected processing feature.
Invoke run through test-sentinel2-physical.sh --consumers run. Run compares their four-node public outputs with the external hashed
Sen2VM grid through GDAL's ECEF transform. Neither phase acquires input data.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(args, label, output, environment):
    with (output / (label + ".stdout")).open("x") as stdout, (output / (label + ".stderr")).open("x") as stderr:
        result = subprocess.run(list(map(str, args)), cwd=output, env=environment, stdout=stdout, stderr=stderr)
    with (output / "commands.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(command=list(map(str, args)), exit_code=result.returncode)) + "\n")
    if result.returncode:
        raise RuntimeError(f"{label}: exit {result.returncode}; see {output}")


def validate(report, expected, offsets, steps, budget):
    import numpy as np
    from osgeo import osr
    actual = np.asarray(report["values"], dtype=np.float64)
    assert report["shape"] == [2, 2] and actual.shape == expected.shape == (3, 4)
    assert report["status"] == [0] * 4 and np.isfinite(actual).all()
    source, target = osr.SpatialReference(), osr.SpatialReference()
    source.ImportFromEPSG(4979); target.ImportFromEPSG(4978)
    source.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = osr.CoordinateTransformation(source, target)
    distance = np.linalg.norm(np.asarray(transform.TransformPoints(actual.T)) - np.asarray(transform.TransformPoints(expected.T)), axis=1)
    assert distance.size == 4 and np.all(distance <= .001), distance.tolist()
    assert report["model_closed_before_readback"] is True
    assert report["inspection"]["memory"]["limit_bytes"] == budget
    if report["language"] == "python":
        assert report["invalid_grid_type"] == "ValueError"
    else:
        assert report["invalid_grid_code"] == 1
    registration = report.get("registration", report)
    assert registration["offsets"] == list(offsets) and registration["steps"] == list(steps)
    if "convention" in registration:
        assert registration["convention"] == "center"
    return float(distance.max())


def build(args):
    prefix, source, output = args.prefix, args.source, args.output
    output.mkdir(exist_ok=False)
    assert (prefix / "include/cugeo/raster/extensions/sentinel2/physical.hpp").is_file()
    assert (prefix / "lib/libcugeo_sentinel2_physical.so").is_file()
    assert args.rust_executable.is_file()
    clients = source / "examples/extension/consumers"
    environment = os.environ.copy()
    (output / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(physical_consumers LANGUAGES C CXX)
find_package(cugeo_raster CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
add_executable(c "{clients / 'physical.c'}")
add_executable(cpp "{clients / 'physical.cpp'}")
target_link_libraries(c PRIVATE cugeo::raster CUDA::cuda_driver)
target_link_libraries(cpp PRIVATE cugeo::raster_cpp CUDA::cuda_driver)
set_target_properties(c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)
set_target_properties(cpp PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED YES)
foreach(target IN ITEMS c cpp)
  target_compile_options(${{target}} PRIVATE -Wall -Wextra -Werror -pedantic)
  set_target_properties(${{target}} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "{output}"
    BUILD_WITH_INSTALL_RPATH YES INSTALL_RPATH "$ORIGIN/../lib")
endforeach()
""")
    command(["cmake", "-S", output, "-B", output / "cmake-build", "-DCMAKE_PREFIX_PATH=" + str(prefix),
             "-DCUDAToolkit_ROOT=" + os.environ["CUDA_HOME"]], "cmake-configure", output, environment)
    command(["cmake", "--build", output / "cmake-build", "--parallel", "1"], "cmake-build", output, environment)
    shutil.copy2(args.rust_executable, output / "rust")
    shutil.copy2(clients / "physical.py", output / "physical.py")
    files = [prefix / "lib/libcugeo_raster.so", prefix / "lib/libcugeo_proj.so", prefix / "lib/libcugeo_sentinel2_physical.so", output / "c", output / "cpp", output / "rust", output / "physical.py"]
    with (output / "build.json").open("x") as stream:
        json.dump(dict(files={str(p.relative_to(output) if p.is_relative_to(output) else p.relative_to(prefix)): digest(p) for p in files}, prefix=str(prefix), selection=args.selection,
                       source_files={str(p.relative_to(source)): digest(p) for p in clients.glob("physical*")}), stream, indent=2)


def run(args):
    import numpy as np
    from osgeo import gdal
    assert gdal.VersionInfo("RELEASE_NAME") == "3.8.4"
    prefix, output = args.prefix, args.output
    built = json.loads((output / "build.json").read_text())
    for name, expected_hash in built["files"].items():
        path = prefix / name if name.startswith("lib/") else output / name
        assert digest(path) == expected_hash, path
    spec = importlib.util.spec_from_file_location("physical_reference", args.source / "tools/qualify-sentinel2-physical.py")
    qualifier = importlib.util.module_from_spec(spec); spec.loader.exec_module(qualifier)
    manifest = qualifier.resolve_manifest(json.loads(args.manifest.read_text()))
    case = manifest["cases"][0]
    for record in case["resources"]:
        qualifier.verify(record)
    dataset = gdal.Open(str(qualifier.verify(case["reference_grid"])))
    expected = dataset.ReadAsArray()[:, :2, :2].reshape(3, 4)
    assert np.isfinite(expected).all() and np.all(expected[0] != -32768)
    offsets, steps = qualifier.registration(case, manifest, np)
    band = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12").index(case["band"])
    budget = case["model"]["memory_budget_bytes"]; assert budget > 0
    environment = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD", "CUGEO_RASTER_LIBRARY", "CUGEO_PROJ_LIBRARY", "CUGEO_RASTER_SENTINEL2_PHYSICAL_LIBRARY"):
        environment.pop(key, None)
    external = [str(Path(os.environ["CUDA_HOME"]) / "lib64"), os.environ["NVJPEG2K_ROOT"] + "/lib",
                os.environ["NVTIFF_ROOT"] + "/lib", os.environ["NVCOMP_ROOT"] + "/lib64"]
    environment["LD_LIBRARY_PATH"] = ":".join([str(prefix / "lib"), *external])
    environment["CUGEO_RASTER_PREFIX"] = str(prefix)
    records = []
    for language in ("c", "cpp", "rust", "python"):
        executable = [prefix / "bin/python", "-I", output / "physical.py"] if language == "python" else [output / language]
        for mode in ("produce", "missing", "restored"):
            path = output / (language + "-" + mode + ".json")
            selected = environment.copy()
            if language != "python":
                selected["CUGEO_RASTER_SENTINEL2_PHYSICAL_LIBRARY"] = str(prefix / "lib/libcugeo_sentinel2_physical.so")
            settings = {} if mode == "missing" else case["model"]
            cli = [json.dumps(settings), str(band), str(case["granule"]), *map(str, offsets), *map(str, steps), path, "missing" if mode == "missing" else "produce"]
            if language == "python":
                cli.append(case["catalog"])
            artifact = (next((prefix / "lib").glob("python*/site-packages")) / "cugeo/raster/libcugeo_sentinel2_physical.so"
                        if language == "python" else prefix / "lib/libcugeo_sentinel2_physical.so")
            withheld = output / (language + "-withheld.so")
            identity = digest(artifact)
            if mode == "missing": artifact.rename(withheld)
            try:
                command([*executable, *cli], language + "-" + mode, output, selected)
            finally:
                if mode == "missing":
                    assert not artifact.exists() and digest(withheld) == identity
                    withheld.rename(artifact)
            assert digest(artifact) == identity
            report = json.loads(path.read_text()); assert report["language"] == language
            if language == "python":
                assert report["processing"] is (args.selection == "all")
                assert report["ordinary_open_without_physical"] is True
            if mode == "missing":
                assert report["unsupported"] is True
                records.append(dict(language=language, mode=mode, code=2))
                continue
            maximum = validate(report, expected, offsets, steps, budget)
            for corruption in ("coordinate", "status", "empty"):
                wrong = copy.deepcopy(report)
                if corruption == "coordinate": wrong["values"][2][0] += .01
                elif corruption == "status": wrong["status"][0] = 4
                else: wrong["values"] = [[], [], []]
                try: validate(wrong, expected, offsets, steps, budget)
                except AssertionError: pass
                else: raise AssertionError("wrong public output was accepted: " + corruption)
            assert validate(report, expected, offsets, steps, budget) == maximum
            records.append(dict(language=language, mode=mode, finite_nodes=4, maximum_ecef_metres=maximum, exact_validity=True, negative_output_controls=3))
    assert records
    with (output / "result.json").open("x") as stream:
        json.dump(dict(selection=args.selection, manifest_sha256=digest(args.manifest), reference=case["reference_grid"], results=records, finite_nodes=sum(r.get("finite_nodes", 0) for r in records), qualified=False), stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("build", "run"))
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--rust-executable", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--selection", choices=("all", "none"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for field in ("prefix", "source", "rust_executable", "manifest"):
        setattr(args, field, getattr(args, field).resolve(strict=True))
    args.output = args.output.resolve()
    (build if args.phase == "build" else run)(args)


if __name__ == "__main__":
    main()
