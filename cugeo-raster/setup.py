# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


ROOT = pathlib.Path(__file__).parent.resolve()
PRODUCTION_CONTRACT_PATH = ROOT / "config/production-build.txt"


def production_contract() -> dict[str, str]:
    values: dict[str, str] = {}
    path = PRODUCTION_CONTRACT_PATH
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise RuntimeError(f"{path}:{number} is not key=value")
        key, value = line.split("=", 1)
        if not key or key in values:
            raise RuntimeError(f"{path}:{number} has an empty or duplicate key")
        values[key] = value
    if values.get("schema") != "cugeo.raster.production-build-v1":
        raise RuntimeError("unsupported cugeo-raster production build contract")
    return values


PRODUCTION_CONTRACT = production_contract()


def contract_items(key: str) -> list[str]:
    return [item for item in PRODUCTION_CONTRACT[key].split(";") if item]


def contract_map(key: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for item in contract_items(key):
        name, separator, value = item.partition("@")
        if not separator or not name or not value or name in values:
            raise RuntimeError(f"{key} contains an invalid mapping: {item!r}")
        values[name] = value
    return values


def sole_package_name(key: str) -> str:
    names = contract_items(key)
    if len(names) != 1:
        raise RuntimeError(f"{key} must name exactly one package artifact")
    return names[0]


def base_package_layout() -> tuple[str, list[str]]:
    artifacts = contract_items("package.base")
    libraries = [item for item in artifacts if "/" not in item and item.endswith(".so")]
    headers = contract_items("headers")
    if len(libraries) != 1:
        raise RuntimeError("package.base must name exactly one base shared library")
    if {f"include/{header}" for header in headers} - set(artifacts):
        raise RuntimeError("package.base does not contain every authoritative header")
    return libraries[0], headers


def cargo() -> str:
    if executable := shutil.which("cargo"):
        return executable
    rustup_cargo = pathlib.Path.home() / ".cargo" / "bin" / "cargo"
    if rustup_cargo.exists():
        return str(rustup_cargo)
    raise RuntimeError("cargo is required to build cugeo-raster from source")


FEATURE_CAPABILITIES = (
    "cuda",
    "npp",
    "nvimagecodec",
    "nvjpeg2k",
    "nvcomp",
    "nvtiff",
    "gds",
    "rmm",
    "orthorect_host",
)


def compiled_feature_capabilities(library: pathlib.Path) -> list[str]:
    """Return the feature capabilities ``library`` reports as compiled in.

    Optional Cargo features are reported by the native capabilities. Raises
    ``RuntimeError`` when the library cannot be loaded or queried, or when a
    capability of ``FEATURE_CAPABILITIES`` is missing or not a boolean.
    """

    import ctypes as ct
    import json
    from cugeo.proj import native_library_path
    ct.CDLL(str(native_library_path()), mode=ct.RTLD_LOCAL)

    try:
        handle = ct.CDLL(str(library))
        query = handle.cugeo_raster_capabilities
    except (OSError, AttributeError) as error:
        raise RuntimeError(f"cannot query the capabilities of {library}: {error}") from error
    query.argtypes = [ct.c_char_p, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.c_void_p]
    query.restype = ct.c_uint32
    buffer = ct.create_string_buffer(1 << 16)
    required = ct.c_size_t()
    if query(buffer, len(buffer), ct.byref(required), None) != 0:
        raise RuntimeError(f"cugeo_raster_capabilities failed for {library}")
    capabilities = json.loads(buffer.value.decode("utf-8"))
    unreported = [
        name for name in FEATURE_CAPABILITIES if not isinstance(capabilities.get(name), bool)
    ]
    if unreported:
        raise RuntimeError(f"{library} reports no boolean {', '.join(unreported)}")
    extensions = capabilities.get("extensions")
    known = contract_items("extension.names")
    if not isinstance(extensions, dict) or set(extensions) != set(known) or any(type(extensions[name]) is not bool for name in known):
        raise RuntimeError(f"{library} reports invalid extension capabilities")
    return [name for name in FEATURE_CAPABILITIES if capabilities[name]] + ["extension-" + name for name in known if extensions[name]]


def selected_extensions() -> list[str]:
    value = os.environ.get(PRODUCTION_CONTRACT["package.extension.environment"], "all")
    names = value.split(",")
    known = contract_items("extension.names")
    if not names or any(not name or name != name.strip() for name in names) or len(names) != len(set(names)):
        raise RuntimeError("invalid extension selection: empty or duplicate identifier")
    if names == ["all"]:
        return known
    if names == ["none"]:
        return []
    if set(names) - set(known):
        raise RuntimeError("invalid extension selection: unknown or mixed all/none identifier")
    return sorted(names)


def prebuilt_library(features: list[str], extensions: list[str]) -> pathlib.Path | None:
    value = os.environ.get("CUGEO_RASTER_PREBUILT_LIBRARY")
    if not value:
        return None
    library = pathlib.Path(value)
    if not library.is_absolute() or not library.is_file():
        raise RuntimeError("CUGEO_RASTER_PREBUILT_LIBRARY must name an existing absolute file")
    compiled = set(compiled_feature_capabilities(library))
    requested = {"orthorect_host" if feature == "orthorect" else feature for feature in features}
    if requested - {"orthorect_host"}:
        requested.add("cuda")
    requested.update("extension-" + name for name in extensions)
    if compiled != requested:
        raise RuntimeError(f"prebuilt capabilities differ: requested={sorted(requested)}, compiled={sorted(compiled)}")
    return library


def cargo_target_dir() -> pathlib.Path:
    target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    return target if target.is_absolute() else ROOT / target


def python_nvidia_root(package: str) -> pathlib.Path | None:
    for python_dir in (ROOT / ".venv" / "lib").glob("python*"):
        candidate = python_dir / "site-packages" / "nvidia" / package
        if candidate.is_dir():
            return candidate.resolve()
    return None


def optional_nvidia_library(
    environment: str, package: str, relative_library: str
) -> pathlib.Path:
    configured = os.environ.get(environment)
    root = pathlib.Path(configured) if configured else python_nvidia_root(package)
    if root is None:
        raise RuntimeError(
            f"{package} wheel builds require {relative_library}; set {environment}"
        )
    library = root / relative_library
    if not library.is_file():
        raise RuntimeError(f"{environment or package} library does not exist: {library}")
    return library.resolve()


class CargoBuildPy(build_py):
    def run(self) -> None:
        feature_environment = contract_map("package.feature.environment")
        features = [
            feature
            for feature, environment in feature_environment.items()
            if os.environ.get(environment) == "1"
        ]
        extensions = selected_extensions()
        prebuilt = prebuilt_library(features, extensions)
        cargo_features = features + [PRODUCTION_CONTRACT[f"extension.{name}.feature"] for name in extensions]
        if prebuilt is None:
            from cugeo.proj import native_library_path
            environment = dict(os.environ, CUGEO_PROJ_LIBRARY=str(native_library_path()))
            feature_args = ["--features", ",".join(cargo_features)] if cargo_features else []
            subprocess.run(
                [cargo(), "build", "--locked", "--release", "--no-default-features", *feature_args],
                cwd=ROOT,
                check=True,
                env=environment,
            )
        package_root = pathlib.Path(self.build_lib) / "cugeo" / "raster"
        if package_root.exists():
            shutil.rmtree(package_root)
        super().run()
        base_library, headers = base_package_layout()
        destination = package_root / base_library
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            prebuilt or cargo_target_dir() / "release" / "libcugeo_raster.so", destination
        )
        if physical := os.environ.get("CUGEO_RASTER_PHYSICAL_LIBRARY_FILE"):
            artifact = pathlib.Path(physical)
            if not artifact.is_absolute() or not artifact.is_file() or artifact.name != "libcugeo_sentinel2_physical.so":
                raise RuntimeError("CUGEO_RASTER_PHYSICAL_LIBRARY_FILE must name an existing absolute physical artifact")
            shutil.copy2(artifact, destination.with_name(artifact.name))
        include_destination = package_root / "include"
        include_destination.mkdir(parents=True, exist_ok=True)
        for header in headers:
            destination_header = include_destination / header
            destination_header.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "include" / header, destination_header)
        notice_directory = package_root / "licenses" / "sentinel2-physical"
        notice_directory.mkdir(parents=True, exist_ok=True)
        for notice in ("NOTICE", "LICENSE", "native/math/ERFA-LICENSE"):
            shutil.copy2(ROOT / "extensions/sentinel2/physical" / notice,
                         notice_directory / pathlib.Path(notice).name)
        if "nvimagecodec" in features:
            shutil.copy2(
                optional_nvidia_library(
                    "NVIMGCODEC_ROOT", "nvimgcodec", "libnvimgcodec.so.0"
                ),
                destination.with_name(sole_package_name("package.nvimagecodec")),
            )
        if "nvjpeg2k" in features:
            shutil.copy2(
                optional_nvidia_library(
                    "NVJPEG2K_ROOT", "nvjpeg2k", "lib/libnvjpeg2k.so.0"
                ),
                destination.with_name(sole_package_name("package.nvjpeg2k")),
            )
        if "nvtiff" in features:
            shutil.copy2(
                optional_nvidia_library("NVTIFF_ROOT", "nvtiff", "lib/libnvtiff.so.0"),
                destination.with_name(sole_package_name("package.nvtiff")),
            )
        if "rmm" in features:
            configured = os.environ.get("RMM_ROOT")
            if not configured:
                raise RuntimeError("RMM wheel builds require explicit RMM_ROOT")
            bundle = pathlib.Path(configured).resolve()
            sources = {
                "librmm.so": bundle / "librmm" / "lib64" / "librmm.so",
                "librapids_logger.so": (
                    bundle / "rapids_logger" / "lib64" / "librapids_logger.so"
                ),
            }
            for name in contract_items("package.rmm"):
                source = sources.get(name)
                if source is None:
                    raise RuntimeError(f"unsupported package.rmm artifact: {name}")
                if not source.is_file():
                    raise RuntimeError(f"RMM_ROOT dependency does not exist: {source}")
                shutil.copy2(source, destination.with_name(name))


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True


setup(
    packages=list(contract_map("package.python")),
    package_dir=contract_map("package.python"),
    cmdclass={"build_py": CargoBuildPy},
    distclass=BinaryDistribution,
    license_files=contract_items("package.license.files"),
)
