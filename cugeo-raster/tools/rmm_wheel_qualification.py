#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify the local, caller-supplied RMM wheel-build mechanism.

This deliberately builds a clean committed source archive and proves only the
local bundle-copy/install/runtime boundary.  It neither resolves RMM nor
claims that the resulting wheel is portable to another host.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import ctypes.util
import hashlib
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import time
import zipfile
from typing import Any


EXPECTED_SHARED_OBJECTS = {
    "cugeo/raster/libcugeo_raster.so",
    "cugeo/raster/librmm.so",
    "cugeo/raster/librapids_logger.so",
}
OPTIONAL_BUILD_SWITCHES = (
    "CUGEO_RASTER_BUILD_CUDA",
    "CUGEO_RASTER_BUILD_NPP",
    "CUGEO_RASTER_BUILD_NVIMAGECODEC",
    "CUGEO_RASTER_BUILD_NVTIFF",
    "CUGEO_RASTER_BUILD_RMM",
    "CUGEO_RASTER_BUILD_ORTHORECT",
)
RMM_RELATIVE_PATHS = {
    "cugeo/raster/librmm.so": pathlib.Path("librmm/lib64/librmm.so"),
    "cugeo/raster/librapids_logger.so": pathlib.Path(
        "rapids_logger/lib64/librapids_logger.so"
    ),
}


class QualificationError(RuntimeError):
    """A qualification invariant was not satisfied."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(
    arguments: list[str],
    *,
    cwd: pathlib.Path,
    environment: dict[str, str] | None = None,
    output: pathlib.Path | None = None,
) -> subprocess.CompletedProcess[str]:
    if output is None:
        return subprocess.run(
            arguments,
            cwd=cwd,
            env=environment,
            check=True,
            text=True,
            capture_output=True,
        )
    with output.open("x", encoding="utf-8") as transcript:
        result = subprocess.run(
            arguments,
            cwd=cwd,
            env=environment,
            check=False,
            text=True,
            stdout=transcript,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise QualificationError(
            f"command failed with status {result.returncode}; inspect {output}"
        )
    return result


def normalized_platform_tag() -> str:
    return sysconfig.get_platform().replace("-", "_").replace(".", "_")


def wheel_filename_tags(wheel: pathlib.Path) -> tuple[str, str, str]:
    if wheel.suffix != ".whl":
        raise QualificationError(f"not a wheel filename: {wheel.name}")
    fields = wheel.name[:-4].rsplit("-", 3)
    if len(fields) != 4:
        raise QualificationError(f"wheel filename has no complete tag: {wheel.name}")
    python_tag, abi_tag, platform_tag = fields[-3:]
    expected = normalized_platform_tag()
    if platform_tag == "any" or platform_tag.split(".") != [expected]:
        raise QualificationError(
            f"wheel platform tag {platform_tag!r} is not exact local tag {expected!r}"
        )
    return python_tag, abi_tag, platform_tag


def inspect_wheel(
    wheel: pathlib.Path, rmm_root: pathlib.Path, built_library: pathlib.Path
) -> dict[str, Any]:
    python_tag, abi_tag, platform_tag = wheel_filename_tags(wheel)
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise QualificationError("wheel contains duplicate archive members")
        shared_objects = {
            name
            for name in names
            if name.startswith("cugeo/raster/")
            and re.search(r"\.so(?:\.\d+)*$", pathlib.PurePosixPath(name).name)
        }
        if shared_objects != EXPECTED_SHARED_OBJECTS:
            raise QualificationError(
                "wheel shared-object inventory differs: "
                f"expected {sorted(EXPECTED_SHARED_OBJECTS)}, got {sorted(shared_objects)}"
            )
        metadata_paths = [name for name in names if name.endswith(".dist-info/WHEEL")]
        if len(metadata_paths) != 1:
            raise QualificationError(
                f"wheel must contain exactly one WHEEL metadata file: {metadata_paths}"
            )
        metadata = archive.read(metadata_paths[0]).decode("utf-8")
        expected_tag = f"Tag: {python_tag}-{abi_tag}-{platform_tag}"
        metadata_tags = [
            line for line in metadata.splitlines() if line.startswith("Tag: ")
        ]
        if metadata_tags != [expected_tag]:
            raise QualificationError(
                f"WHEEL metadata tags {metadata_tags!r} do not match {expected_tag!r}"
            )
        if "Root-Is-Purelib: false" not in metadata.splitlines():
            raise QualificationError(
                "native wheel metadata does not declare purelib false"
            )

        expected_sources = {
            "cugeo/raster/libcugeo_raster.so": built_library,
            **{
                member: rmm_root / relative
                for member, relative in RMM_RELATIVE_PATHS.items()
            },
        }
        hashes: dict[str, str] = {}
        for member, source in expected_sources.items():
            if not source.is_file():
                raise QualificationError(
                    f"expected source shared object is missing: {source}"
                )
            member_bytes = archive.read(member)
            member_hash = sha256_bytes(member_bytes)
            source_hash = sha256_file(source)
            if member_hash != source_hash:
                raise QualificationError(
                    f"wheel member {member} differs byte-for-byte from {source}"
                )
            hashes[member] = member_hash
    return {
        "filename": wheel.name,
        "python_tag": python_tag,
        "abi_tag": abi_tag,
        "platform_tag": platform_tag,
        "sha256": sha256_file(wheel),
        "shared_objects": hashes,
    }


def qualification_environment(rmm_root: pathlib.Path) -> dict[str, str]:
    environment = os.environ.copy()
    for name in OPTIONAL_BUILD_SWITCHES:
        environment.pop(name, None)
    environment.pop("CARGO_TARGET_DIR", None)
    environment["CUGEO_RASTER_BUILD_RMM"] = "1"
    environment["RMM_ROOT"] = str(rmm_root)
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def inspect_install(install_root: pathlib.Path, wheel: dict[str, Any]) -> None:
    package = install_root / "cugeo" / "raster"
    actual = {
        path.relative_to(install_root).as_posix()
        for path in package.iterdir()
        if re.search(r"\.so(?:\.\d+)*$", path.name)
    }
    if actual != EXPECTED_SHARED_OBJECTS:
        raise QualificationError(
            f"installed shared-object inventory differs: {sorted(actual)}"
        )
    for member, expected_hash in wheel["shared_objects"].items():
        actual_hash = sha256_file(install_root / member)
        if actual_hash != expected_hash:
            raise QualificationError(
                f"installed {member} differs from the wheel member"
            )


def parse_ldd_resolutions(
    transcript: str, install_root: pathlib.Path
) -> dict[str, str]:
    if "not found" in transcript:
        raise QualificationError(
            "installed libcugeo_raster.so has an unresolved dependency"
        )
    expected = {
        "librmm.so": (install_root / "cugeo/raster/librmm.so").resolve(),
        "librapids_logger.so": (
            install_root / "cugeo/raster/librapids_logger.so"
        ).resolve(),
    }
    resolutions: dict[str, str] = {}
    pattern = re.compile(r"^\s*(librmm\.so|librapids_logger\.so)\s+=>\s+(\S+)\s+\(")
    for line in transcript.splitlines():
        match = pattern.match(line)
        if match:
            resolutions[match.group(1)] = str(pathlib.Path(match.group(2)).resolve())
    if set(resolutions) != set(expected):
        raise QualificationError(
            f"ldd did not report both bundled RMM dependencies: {resolutions}"
        )
    for library, expected_path in expected.items():
        if pathlib.Path(resolutions[library]) != expected_path:
            raise QualificationError(
                f"{library} resolved outside the installed wheel: {resolutions[library]}"
            )
    return resolutions


def cuda_function(library: ct.CDLL, names: tuple[str, ...], arguments: list[Any]):
    for name in names:
        try:
            function = getattr(library, name)
        except AttributeError:
            continue
        function.argtypes = arguments
        function.restype = ct.c_int
        return function
    raise QualificationError(f"CUDA driver has none of the required symbols {names}")


def cuda_gpu_smoke(cugeo_raster: Any) -> dict[str, Any]:
    driver_name = ctypes.util.find_library("cuda")
    if not driver_name:
        return {"status": "skip", "reason": "CUDA driver library is not visible"}
    try:
        driver = ct.CDLL(driver_name)
    except OSError as error:
        return {"status": "skip", "reason": f"CUDA driver cannot be loaded: {error}"}

    cu_init = cuda_function(driver, ("cuInit",), [ct.c_uint])
    initialization = cu_init(0)
    if initialization != 0:
        return {
            "status": "skip",
            "reason": f"CUDA driver reports no usable visible device (cuInit={initialization})",
        }
    get_count = cuda_function(driver, ("cuDeviceGetCount",), [ct.POINTER(ct.c_int)])
    count = ct.c_int()
    result = get_count(ct.byref(count))
    if result != 0 or count.value == 0:
        return {
            "status": "skip",
            "reason": f"CUDA driver reports no visible device (status={result}, count={count.value})",
        }

    get_device = cuda_function(
        driver, ("cuDeviceGet",), [ct.POINTER(ct.c_int), ct.c_int]
    )
    get_driver_version = cuda_function(
        driver, ("cuDriverGetVersion",), [ct.POINTER(ct.c_int)]
    )
    get_device_name = cuda_function(
        driver, ("cuDeviceGetName",), [ct.c_char_p, ct.c_int, ct.c_int]
    )

    class CudaUuid(ct.Structure):
        _fields_ = [("bytes", ct.c_ubyte * 16)]

    get_device_uuid = cuda_function(
        driver,
        ("cuDeviceGetUuid_v2", "cuDeviceGetUuid"),
        [ct.POINTER(CudaUuid), ct.c_int],
    )
    retain = cuda_function(
        driver,
        ("cuDevicePrimaryCtxRetain",),
        [ct.POINTER(ct.c_void_p), ct.c_int],
    )
    release = cuda_function(
        driver,
        ("cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease"),
        [ct.c_int],
    )
    get_current = cuda_function(driver, ("cuCtxGetCurrent",), [ct.POINTER(ct.c_void_p)])
    set_current = cuda_function(driver, ("cuCtxSetCurrent",), [ct.c_void_p])
    def require_cuda(status: int, operation: str) -> None:
        if status != 0:
            raise QualificationError(f"{operation} failed with CUDA status {status}")

    device = ct.c_int()
    driver_version = ct.c_int()
    device_name = ct.create_string_buffer(256)
    device_uuid = CudaUuid()
    context = ct.c_void_p()
    previous = ct.c_void_p()
    retained = False
    resource = None
    require_cuda(get_device(ct.byref(device), 0), "cuDeviceGet")
    require_cuda(get_driver_version(ct.byref(driver_version)), "cuDriverGetVersion")
    require_cuda(
        get_device_name(device_name, len(device_name), device.value), "cuDeviceGetName"
    )
    require_cuda(
        get_device_uuid(ct.byref(device_uuid), device.value), "cuDeviceGetUuid"
    )
    require_cuda(get_current(ct.byref(previous)), "cuCtxGetCurrent before smoke")
    try:
        require_cuda(
            retain(ct.byref(context), device.value), "cuDevicePrimaryCtxRetain"
        )
        retained = True
        require_cuda(set_current(context), "cuCtxSetCurrent")
        exact_current = ct.c_void_p()
        require_cuda(get_current(ct.byref(exact_current)), "cuCtxGetCurrent")
        if exact_current.value != context.value:
            raise QualificationError(
                "CUDA current context differs from retained context"
            )
        resource = cugeo_raster.cuda.MemoryResource.rmm(
            cuda_context=context.value,
            device_ordinal=device.value,
            capacity_bytes=4096,
            initial_pool_size_bytes=1024,
            record_capacity=4,
        )
        info = resource.info()
        rmm = resource.rmm_info()
        if info.kind.name != "RMM" or info.residency != "cuda-device":
            raise QualificationError(f"unexpected RMM resource identity: {info}")
        if (
            info.cuda_context != context.value
            or info.device_ordinal != device.value
            or info.creator_pid != os.getpid()
            or info.hard_capacity_bytes != 4096
            or info.record_capacity != 4
            or not info.requested_byte_accounting_is_exact
        ):
            raise QualificationError(f"unexpected RMM resource accounting: {info}")
        if (
            rmm.version != (26, 8, 0)
            or rmm.cuda_context != context.value
            or rmm.device_ordinal != device.value
            or rmm.initial_pool_size_bytes != 1024
            or rmm.maximum_pool_size_bytes != 8192
        ):
            raise QualificationError(f"unexpected pinned RMM information: {rmm}")
        resource.close()
        resource = None
        uuid_hex = bytes(device_uuid.bytes).hex()
        return {
            "status": "pass",
            "device_ordinal": device.value,
            "device_name": device_name.value.decode("utf-8"),
            "device_uuid": (
                f"GPU-{uuid_hex[:8]}-{uuid_hex[8:12]}-{uuid_hex[12:16]}-"
                f"{uuid_hex[16:20]}-{uuid_hex[20:]}"
            ),
            "driver_api_version": driver_version.value,
            "cuda_context": context.value,
            "creator_pid": info.creator_pid,
            "logical_capacity_bytes": info.hard_capacity_bytes,
            "record_capacity": info.record_capacity,
            "requested_byte_accounting_is_exact": info.requested_byte_accounting_is_exact,
            "rmm_version": list(rmm.version),
            "rmm_git_commit": rmm.git_commit,
            "initial_pool_size_bytes": rmm.initial_pool_size_bytes,
            "maximum_pool_size_bytes": rmm.maximum_pool_size_bytes,
            "current_pool_size_bytes": rmm.current_pool_size_bytes,
        }
    finally:
        if resource is not None:
            resource.close()
        require_cuda(set_current(previous), "restore CUDA context")
        if retained:
            require_cuda(release(device.value), "cuDevicePrimaryCtxRelease")


def installed_smoke(install_root: pathlib.Path, output: pathlib.Path) -> int:
    import cugeo.raster as cugeo_raster

    package_file = pathlib.Path(cugeo_raster.__file__).resolve()
    if not package_file.is_relative_to(install_root.resolve()):
        raise QualificationError(
            f"cugeo.raster imported outside the isolated install: {package_file}"
        )
    capabilities = cugeo_raster.diagnostics.capabilities()
    required = {
        "cuda": True,
        "rmm": True,
        "npp": False,
        "nvimagecodec": False,
        "nvtiff": False,
        "cugeo_proj": False,
    }
    actual = {name: capabilities.get(name) for name in required}
    if actual != required:
        raise QualificationError(
            f"installed RMM wheel capability inventory differs: {actual}"
        )
    gpu = cuda_gpu_smoke(cugeo_raster)
    report = {
        "package_file": str(package_file),
        "capabilities": actual,
        "gpu_memory_resource": gpu,
    }
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if gpu["status"] == "pass":
        print("PASS: installed wheel created, inspected, and closed an RMM resource")
    else:
        print(f"SKIP: installed-wheel GPU RMM resource smoke: {gpu['reason']}")
    return 0


def repository_identity(repo: pathlib.Path) -> dict[str, str]:
    revision = command(["git", "rev-parse", "HEAD^{commit}"], cwd=repo).stdout.strip()
    tree = command(["git", "rev-parse", "HEAD^{tree}"], cwd=repo).stdout.strip()
    status = command(
        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=repo
    ).stdout
    if status:
        raise QualificationError(
            "RMM wheel qualification requires a clean source worktree; "
            "the wheel is built from committed HEAD"
        )
    return {"revision": revision, "tree": tree}


def qualify(rmm_root: pathlib.Path, output_argument: pathlib.Path | None) -> int:
    if platform.system() != "Linux":
        raise QualificationError(
            "the current RMM bundle contract contains ELF .so files and is Linux-only"
        )
    repo = pathlib.Path(__file__).resolve().parents[1]
    identity = repository_identity(repo)
    rmm_root = rmm_root.expanduser().resolve(strict=True)
    for relative in RMM_RELATIVE_PATHS.values():
        if not (rmm_root / relative).is_file():
            raise QualificationError(
                f"RMM_ROOT dependency is missing: {rmm_root / relative}"
            )

    if output_argument is None:
        output = pathlib.Path(
            tempfile.mkdtemp(prefix="cugeo-raster-rmm-wheel-qualification.")
        ).resolve()
    else:
        output = output_argument.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=False)
    print(f"qualification_output={output}", flush=True)
    wheel_directory = output / "wheel"
    install_root = output / "install"
    wheel_directory.mkdir()
    install_root.mkdir()

    with tempfile.TemporaryDirectory(prefix="cugeo-raster-rmm-wheel-source.") as temporary:
        temporary_root = pathlib.Path(temporary)
        archive_path = temporary_root / "source.tar"
        with archive_path.open("xb") as archive:
            result = subprocess.run(
                [
                    "git",
                    "archive",
                    "--format=tar",
                    "--prefix=source/",
                    identity["revision"],
                ],
                cwd=repo,
                check=False,
                stdout=archive,
            )
        if result.returncode:
            raise QualificationError(
                f"git archive failed with status {result.returncode}"
            )
        with tarfile.open(archive_path) as archive:
            archive.extractall(temporary_root, filter="data")
        source = temporary_root / "source"
        build_log = output / "build.log"
        print(f"building_revision={identity['revision']}", flush=True)
        build_command = [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            ".",
            "--no-deps",
            "--no-build-isolation",
            "--wheel-dir",
            str(wheel_directory),
        ]
        command(
            build_command,
            cwd=source,
            environment=qualification_environment(rmm_root),
            output=build_log,
        )
        wheels = list(wheel_directory.glob("*.whl"))
        if len(wheels) != 1:
            raise QualificationError(f"build produced {len(wheels)} wheels: {wheels}")
        wheel_path = wheels[0]
        wheel_report = inspect_wheel(
            wheel_path, rmm_root, source / "target/release/libcugeo_raster.so"
        )

    install_log = output / "install.log"
    command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(install_root),
            str(wheel_path),
        ],
        cwd=output,
        environment={**os.environ, "PYTHONNOUSERSITE": "1"},
        output=install_log,
    )
    inspect_install(install_root, wheel_report)

    ldd_environment = os.environ.copy()
    ldd_environment.pop("LD_LIBRARY_PATH", None)
    ldd_result = command(
        ["ldd", str(install_root / "cugeo/raster/libcugeo_raster.so")],
        cwd=install_root,
        environment=ldd_environment,
    )
    ldd_path = output / "ldd.txt"
    ldd_path.write_text(ldd_result.stdout, encoding="utf-8")
    resolutions = parse_ldd_resolutions(ldd_result.stdout, install_root)

    runtime_path = output / "runtime.json"
    smoke_environment = os.environ.copy()
    for name in ("LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH", "CUGEO_RASTER_LIBRARY"):
        smoke_environment.pop(name, None)
    smoke_environment.update(
        {
            "PYTHONNOUSERSITE": "1",
            "PYTHONPATH": str(install_root),
            "CUGEO_RASTER_LIBRARY": str(install_root / "cugeo/raster/libcugeo_raster.so"),
        }
    )
    smoke = subprocess.run(
        [
            sys.executable,
            str(pathlib.Path(__file__).resolve()),
            "--installed-smoke",
            str(install_root),
            str(runtime_path),
        ],
        cwd=install_root,
        env=smoke_environment,
        check=False,
        text=True,
        capture_output=True,
    )
    (output / "runtime.log").write_text(smoke.stdout + smoke.stderr, encoding="utf-8")
    if smoke.returncode:
        raise QualificationError(
            f"installed runtime smoke failed; inspect {output / 'runtime.log'}"
        )
    print(smoke.stdout.strip())
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    result = {
        "schema": "cugeo.raster.rmm-local-wheel-qualification/v1",
        "created_unix_ns": time.time_ns(),
        "source": {
            **identity,
            "cargo_lock_sha256": sha256_file(repo / "Cargo.lock"),
            "setup_py_sha256": sha256_file(repo / "setup.py"),
            "harness_sha256": sha256_file(pathlib.Path(__file__).resolve()),
        },
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "python_executable": sys.executable,
        },
        "input_bundle": {
            "root": str(rmm_root),
            "shared_objects": {
                relative.as_posix(): sha256_file(rmm_root / relative)
                for relative in RMM_RELATIVE_PATHS.values()
            },
        },
        "build": {
            "command": build_command,
            "features": ["rmm"],
            "source_archive_revision": identity["revision"],
            "log_sha256": sha256_file(build_log),
        },
        "wheel": wheel_report,
        "install": {
            "root": str(install_root),
            "ld_library_path_unset": True,
            "bundled_dependency_resolutions": resolutions,
            "install_log_sha256": sha256_file(install_log),
            "ldd_sha256": sha256_file(ldd_path),
        },
        "runtime": runtime,
        "boundary": {
            "caller_supplied_prebuilt_rmm_bundle_only": True,
            "portable_dependency_resolution_qualified": False,
            "broad_release_matrix_qualified": False,
            "timing_qualification": "none-correctness-only",
        },
    }
    result_path = output / "result.json"
    result_path.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"PASS: local caller-supplied RMM wheel lane; result={result_path}")
    return 0


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(
        description="qualify the local caller-supplied RMM wheel lane"
    )
    value.add_argument("rmm_root", nargs="?", type=pathlib.Path)
    value.add_argument(
        "--output",
        type=pathlib.Path,
        help="new directory in which to retain the wheel and evidence",
    )
    value.add_argument("--installed-smoke", nargs=2, metavar=("INSTALL_ROOT", "OUTPUT"))
    return value


def main() -> int:
    arguments = parser().parse_args()
    if arguments.installed_smoke is not None:
        if arguments.rmm_root is not None or arguments.output is not None:
            raise QualificationError(
                "internal installed smoke accepts no other arguments"
            )
        install_root, output = map(pathlib.Path, arguments.installed_smoke)
        return installed_smoke(install_root, output)
    if arguments.rmm_root is None:
        raise QualificationError("an explicit RMM_ROOT argument is required")
    return qualify(arguments.rmm_root, arguments.output)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, QualificationError, subprocess.CalledProcessError) as error:
        print(f"STOP: {error}", file=sys.stderr)
        raise SystemExit(2) from error
