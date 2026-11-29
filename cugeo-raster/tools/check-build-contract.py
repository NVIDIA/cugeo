#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate and emit cugeo-raster's canonical production build contract."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parent.parent
CONTRACT = ROOT / "config" / "production-build.txt"
REQUIRED = {
    "native.c.source.uncertainty",
    "native.c.flags.uncertainty",
    "schema",
    "abi.version",
    "elf.version",
    "c.standard",
    "cpp.standard",
    "cpp.facade.standard",
    "rust.source_root",
    "extension.names",
    "extension.sentinel2.feature",
    "package.extension.environment",
    "package.python",
    "native.include_paths",
    "native.warning_policy",
    "native.cpp.flags",
    "native.environment",
    "native.cpp.source.nvimagecodec",
    "native.cpp.flags.nvimagecodec",
    "native.cpp.source.nvjpeg2k",
    "native.cpp.flags.nvjpeg2k",
    "native.cpp.source.nvtiff",
    "native.cpp.source.gds",
    "cuda.standard",
    "cuda.include_paths",
    "cuda.warning_policy",
    "cuda.sources",
    "cuda.source.extension-sentinel2",
    "cuda.source.orthorect",
    "cuda.source.npp",
    "cuda.source.rmm",
    "cuda.source.nvcomp",
    "cuda.flags",
    "cuda.flags.rmm",
    "cuda.architectures.default",
    "cuda.ptx",
    "cuda.environment",
    "features",
    "feature.cuda.requires",
    "base.requires",
    "feature.orthorect.requires",
    "feature.nvimagecodec.requires",
    "feature.nvjpeg2k.requires",
    "feature.nvtiff.requires",
    "feature.nvcomp.requires",
    "feature.gds.requires",
    "feature.npp.requires",
    "feature.rmm.requires",
    "base.environment",
    "feature.nvimagecodec.environment",
    "feature.nvjpeg2k.environment",
    "feature.nvtiff.environment",
    "feature.nvcomp.environment",
    "feature.rmm.environment",
    "headers",
    "runtime.base",
    "runtime.cuda",
    "runtime.cugeo_proj",
    "runtime.nvimagecodec",
    "runtime.nvjpeg2k",
    "runtime.nvtiff",
    "runtime.gds",
    "runtime.npp",
    "runtime.rmm",
    "package.base",
    "package.license.files",
    "package.nvimagecodec",
    "package.nvjpeg2k",
    "package.nvtiff",
    "package.rmm",
    "package.feature.environment",
    "package.source",
}


def parse_contract() -> dict[str, str]:
    values: dict[str, str] = {}
    for number, raw in enumerate(CONTRACT.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"{CONTRACT}:{number}: expected key=value")
        key, value = line.split("=", 1)
        if not key or key in values:
            raise ValueError(f"{CONTRACT}:{number}: empty or duplicate key {key!r}")
        values[key] = value
    missing = REQUIRED - values.keys()
    extra = values.keys() - REQUIRED
    if missing or extra:
        raise ValueError(f"build contract keys differ: missing={sorted(missing)} extra={sorted(extra)}")
    return values


def items(value: str) -> list[str]:
    return [item for item in value.split(";") if item]


def mappings(value: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in items(value):
        name, separator, mapped = item.partition("@")
        if not separator or not name or not mapped or name in result:
            raise ValueError(f"invalid or duplicate mapping: {item!r}")
        result[name] = mapped
    return result


def validate(values: dict[str, str]) -> None:
    if values["schema"] != "cugeo.raster.production-build-v1":
        raise ValueError("unsupported production build schema")
    if values["abi.version"] != "8" or values["elf.version"] != "CUGEO_RASTER_8.0":
        raise ValueError("production ABI/ELF identity drifted")
    if values["cuda.standard"] != "c++17" or values["cuda.ptx"] != "lowest-configured":
        raise ValueError("CUDA language/PTX policy drifted")
    if values["cpp.facade.standard"] != "c++20":
        raise ValueError("public C++ facade must require C++20")
    native_flags = items(values["native.cpp.flags"])
    c_flags = set(items(values["native.c.flags.uncertainty"]))
    if not {f"-std={values['c.standard']}", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror"}.issubset(c_flags):
        raise ValueError("native uncertainty arithmetic standard/precise-math/warning flags differ")
    if f"-std={values['cpp.standard']}" not in native_flags:
        raise ValueError("native adapter standard differs from the C++ contract")
    if not {"-Wall", "-Wextra", "-Werror"}.issubset(native_flags):
        raise ValueError("native adapter warning flags are incomplete")
    required_math = {"--fmad=false", "--prec-div=true", "--prec-sqrt=true"}
    if not required_math.issubset(items(values["cuda.flags"])):
        raise ValueError("CUDA precise-math flags are incomplete")
    if f"-std={values['cuda.standard']}" not in items(values["cuda.flags.rmm"]):
        raise ValueError("RMM adapter standard differs from the CUDA contract")
    if values["rust.source_root"] != "src":
        raise ValueError("Rust source authority must remain src")
    for include in items(values["native.include_paths"]) + items(values["cuda.include_paths"]):
        if not (ROOT / include).is_dir():
            raise ValueError(f"production include path does not exist: {include}")
    for source in items(values["cuda.sources"]) + [
        values["native.c.source.uncertainty"],
        values["cuda.source.extension-sentinel2"],
        values["cuda.source.orthorect"],
        values["cuda.source.npp"],
        values["cuda.source.rmm"],
        values["cuda.source.nvcomp"],
        values["native.cpp.source.nvimagecodec"],
        values["native.cpp.source.nvjpeg2k"],
        values["native.cpp.source.nvtiff"],
        values["native.cpp.source.gds"],
    ]:
        if not (ROOT / source).is_file():
            raise ValueError(f"production source does not exist: {source}")
    headers = items(values["headers"])
    for header in headers:
        if not (ROOT / "include" / header).is_file():
            raise ValueError(f"installed header does not exist: {header}")
    facade_headers = {
        path.relative_to(ROOT / "include").as_posix()
        for path in (ROOT / "include" / "cugeo" / "raster").rglob("*.hpp")
    }
    if not facade_headers or facade_headers - set(headers):
        raise ValueError(
            f"installed headers omit C++ facade headers: {sorted(facade_headers - set(headers))}"
        )
    for header in headers:
        text = (ROOT / "include" / header).read_text(encoding="utf-8")
        for included in re.findall(r'^\s*#\s*include\s*[<"](cugeo/raster/[^>"]+)[>"]', text, re.M):
            if included not in headers:
                raise ValueError(f"installed header {header} includes uninstalled {included}")
    if set(items(values["base.requires"])) != {"libcugeo_proj.so"}:
        raise ValueError("default host requires the shared cugeo-proj authority")
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    cargo_features = set(cargo.get("features", {}))
    declared_features = set(items(values["features"]))
    if declared_features != cargo_features:
        raise ValueError(
            f"feature contract differs from Cargo.toml: contract={sorted(declared_features)} "
            f"cargo={sorted(cargo_features)}"
        )
    expected_cargo_feature_edges = {
        "default": {"extensions-all"},
        "extensions-all": {"extension-sentinel2"},
        "extension-sentinel2": set(),
        "cuda": set(),
        "orthorect": set(),
        "nvimagecodec": {"cuda"},
        "nvjpeg2k": {"cuda"},
        "nvtiff": {"cuda"},
        "nvcomp": {"cuda"},
        "gds": {"cuda"},
        "npp": {"cuda"},
        "rmm": {"cuda"},
    }
    for feature, required_features in expected_cargo_feature_edges.items():
        observed = set(cargo["features"][feature])
        if observed != required_features:
            raise ValueError(
                f"Cargo feature {feature} edges differ: "
                f"expected={sorted(required_features)} observed={sorted(observed)}"
            )
    expected_feature_requirements = {
        "cuda": {"CUDA-toolkit", "libcudart.so", "libcuda.so.1"},
        "orthorect": set(),
        "nvimagecodec": {"cuda", "libnvimgcodec.so.0"},
        "nvjpeg2k": {"cuda", "libnvjpeg2k.so.0"},
        "nvtiff": {"cuda", "libnvtiff.so.0"},
        "nvcomp": {"cuda", "libnvcomp.so.6"},
        "gds": {"cuda", "libcufile.so"},
        "npp": {"cuda", "libnppc.so", "libnppig.so"},
        "rmm": {"cuda", "librmm.so", "librapids_logger.so"},
    }
    for feature, expected in expected_feature_requirements.items():
        observed = set(items(values[f"feature.{feature}.requires"]))
        if observed != expected:
            raise ValueError(
                f"build contract feature {feature} requirements differ: "
                f"expected={sorted(expected)} observed={sorted(observed)}"
            )
    expected_environments = {
        "native.environment": {"CC", "CXX", "CUGEO_RASTER_REAL_LD"},
        "cuda.environment": {"CUDA_HOME", "CUDA_PATH", "CUDACXX", "CUGEO_RASTER_CUDA_ARCHS"},
        "base.environment": {"CUGEO_PROJ_LIBRARY", "CUGEO_PROJ_ROOT", "CC"},
        "feature.nvimagecodec.environment": {"NVIMGCODEC_ROOT"},
        "feature.nvjpeg2k.environment": {"NVJPEG2K_ROOT"},
        "feature.nvtiff.environment": {"NVTIFF_ROOT"},
        "feature.nvcomp.environment": {"NVCOMP_ROOT"},
        "feature.rmm.environment": {"RMM_ROOT"},
    }
    for key, expected in expected_environments.items():
        observed = set(items(values[key]))
        if observed != expected:
            raise ValueError(
                f"environment contract differs for {key}: "
                f"expected={sorted(expected)} observed={sorted(observed)}"
            )
    package_feature_environment = mappings(values["package.feature.environment"])
    wheel_features = declared_features - {"default", "extensions-all", "extension-sentinel2"}
    if set(package_feature_environment) != wheel_features:
        raise ValueError("wheel feature environment map differs from Cargo features")
    expected_package_environment = {
        feature: f"CUGEO_RASTER_BUILD_{feature.upper()}"
        for feature in wheel_features
    }
    if package_feature_environment != expected_package_environment:
        raise ValueError("wheel feature environment names differ from the production convention")
    if items(values["extension.names"]) != ["sentinel2"] or values["extension.sentinel2.feature"] != "extension-sentinel2":
        raise ValueError("extension selection differs from Cargo")
    if values["package.extension.environment"] != "CUGEO_RASTER_BUILD_EXTENSIONS":
        raise ValueError("extension selector environment differs")
    for name, directory in mappings(values["package.python"]).items():
        if not name.startswith("cugeo.raster") or not (ROOT / directory / "__init__.py").is_file():
            raise ValueError("invalid Python source package mapping")
    for entry in items(values["package.source"]):
        if not (ROOT / entry).exists():
            raise ValueError(f"source-package group entry does not exist: {entry}")
    license_files = items(values["package.license.files"])
    if license_files != ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"]:
        raise ValueError("package.license.files must contain the project license and notices")
    if not set(license_files).issubset(items(values["package.source"])):
        raise ValueError("wheel license files must also be source-package entries")
    runtime_groups = {
        runtime: mappings(values[f"runtime.{runtime}"])
        for runtime in ("base", "cuda", "cugeo_proj", "nvimagecodec", "nvjpeg2k", "nvtiff", "gds", "npp", "rmm")
    }
    expected_placement = {
        "base": {"libcugeo_raster.so": "cugeo/raster"},
        "cuda": {"libcuda.so.1": "external", "libcudart.so": "external"},
        "cugeo_proj": {"libcugeo_proj.so": "cugeo/proj"},
        "nvimagecodec": {"libnvimgcodec.so.0": "cugeo/raster"},
        "nvjpeg2k": {"libnvjpeg2k.so.0": "cugeo/raster"},
        "nvtiff": {"libnvtiff.so.0": "cugeo/raster"},
        "gds": {"libcufile.so": "external"},
        "npp": {"libnppc.so": "external", "libnppig.so": "external"},
        "rmm": {"librmm.so": "cugeo/raster", "librapids_logger.so": "cugeo/raster"},
    }
    if runtime_groups != expected_placement:
        raise ValueError("runtime identities or placement differ from the supported production set")
    package_groups = {
        feature: set(items(values[f"package.{feature}"]))
        for feature in ("nvimagecodec", "nvjpeg2k", "nvtiff", "rmm")
    }
    for feature, artifacts in package_groups.items():
        bundled = {
            library
            for library, placement in runtime_groups[feature].items()
            if placement == "cugeo/raster"
        }
        if artifacts != bundled:
            raise ValueError(f"package.{feature} differs from bundled runtime identities")
    if set(runtime_groups["base"]) - set(items(values["package.base"])):
        raise ValueError("base runtime identity is missing from package.base")
    build_consumer = (ROOT / "build.rs").read_text(encoding="utf-8") + "\n" + "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "build_support").glob("*.rs"))
    )
    if "config/production-build.txt" not in build_consumer:
        raise ValueError("build.rs/build_support does not consume the production contract")
    setup_consumer = (ROOT / "setup.py").read_text(encoding="utf-8")
    if "config/production-build.txt" not in setup_consumer:
        raise ValueError("setup.py does not consume the production contract")
    for key in (
        "headers",
        "package.base",
        "package.license.files",
        "package.nvimagecodec",
        "package.nvjpeg2k",
        "package.nvtiff",
        "package.rmm",
        "package.feature.environment",
    ):
        if f'"{key}"' not in setup_consumer:
            raise ValueError(f"setup.py does not consume {key}")
    for key in (
        "native.cpp.flags",
        "native.cpp.source.nvimagecodec",
        "native.cpp.flags.nvimagecodec",
        "native.cpp.source.nvjpeg2k",
        "native.cpp.flags.nvjpeg2k",
        "native.cpp.source.nvtiff",
        "native.cpp.source.gds",
        "cuda.source.rmm",
        "cuda.source.nvcomp",
        "cuda.flags.rmm",
    ):
        if key not in build_consumer:
            raise ValueError(f"build.rs/build_support does not consume {key}")
    for key in expected_environments:
        consumer = build_consumer + ("\n" + setup_consumer if key.startswith("feature.") else "")
        for environment in items(values[key]):
            if environment not in consumer:
                raise ValueError(f"production consumers do not recognize {key} value {environment}")
    for environment in package_feature_environment.values():
        if environment not in values["package.feature.environment"]:
            raise ValueError(f"wheel feature environment is not contract-owned: {environment}")
    linked_libraries = {
        library.split(".so", 1)[0].removeprefix("lib")
        for group in runtime_groups.values()
        for library in group
        if library != "libcugeo_raster.so"
    }
    for library in linked_libraries:
        if f"rustc-link-lib=dylib={library}" not in build_consumer:
            raise ValueError(f"runtime identity {library} is not linked by production build support")
    gpu_runner = (ROOT / "tools" / "test-gpu.sh").read_text(encoding="utf-8")
    expected_gpu_default = (
        "${CUGEO_RASTER_CUDA_ARCHS:-" + values["cuda.architectures.default"] + "}"
    )
    if expected_gpu_default not in gpu_runner:
        raise ValueError(
            "tools/test-gpu.sh CUDA architecture default differs from the production contract"
        )
    artifact_inspector = (ROOT / "tools" / "inspect-cuda-artifact.py").read_text(
        encoding="utf-8"
    )
    if (
        'parser.add_argument("--contract"' not in artifact_inspector
        or "--contract config/production-build.txt" not in gpu_runner
    ):
        raise ValueError("CUDA artifact inspection does not consume the production contract")
    feature_runner = (ROOT / "tools" / "test-features.sh").read_text(encoding="utf-8")
    if "tools/check-build-contract.py" not in feature_runner:
        raise ValueError("feature rail does not validate the production build contract")
    if "--features gds" not in feature_runner:
        raise ValueError("feature rail does not compile the native GDS feature")
    wheel_runner = (ROOT / "tools" / "test-wheel.sh").read_text(encoding="utf-8")
    if "config/production-build.txt" not in wheel_runner:
        raise ValueError("wheel rail does not consume the production build contract")
    gds_wheel_runner = (ROOT / "tools" / "test-gds-wheel.sh").read_text(
        encoding="utf-8"
    )
    for marker in (
        "setup.py sdist",
        'tar -xzf "$sdist"',
        'pip wheel "$source_root"',
        "CUGEO_RASTER_BUILD_GDS=1",
        "pip install",
        "libcufile.so",
        "readelf",
    ):
        if marker not in gds_wheel_runner:
            raise ValueError(f"GDS feature-wheel rail is missing {marker!r}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    arguments = parser.parse_args()
    values = parse_contract()
    validate(values)
    if arguments.json:
        print(json.dumps(values, indent=2, sort_keys=True))
    else:
        print(f"production build contract passed: {CONTRACT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
