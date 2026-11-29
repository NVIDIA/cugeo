#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and consume real installed extension selections; unavailable GPU inputs exit 77."""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile

ROOT = Path(__file__).resolve().parents[2]
CARGO = os.environ.get("CARGO", "cargo")
CONTRACT = dict(line.split("=", 1) for line in (ROOT / "config/production-build.txt").read_text().splitlines() if line and not line.startswith("#"))
COMMON_EXPORTS = (ROOT / "tests/abi/snapshots/exported-symbols.txt").read_text().splitlines()


class Rejected(ValueError):
    pass


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capability(library, proj=None):
    from cugeo.proj import native_library_path
    ct.CDLL(str(proj or native_library_path()), mode=ct.RTLD_LOCAL)
    handle = ct.CDLL(str(library))
    query = handle.cugeo_raster_capabilities
    query.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t), ct.c_void_p]
    query.restype = ct.c_uint32
    buffer, size = ct.create_string_buffer(65536), ct.c_size_t()
    if query(buffer, len(buffer), ct.byref(size), None) != 0 or not size.value:
        raise Rejected("native capability query failed or returned nothing")
    return json.loads(buffer.value)


def validate_capability(value, selected):
    extensions = value.get("extensions")
    if not isinstance(extensions, dict) or set(extensions) != {"sentinel2"} or type(extensions["sentinel2"]) is not bool:
        raise Rejected("missing or invalid extension inclusion metadata")
    if extensions["sentinel2"] != selected:
        raise Rejected("native inclusion differs from requested selection")
    for name in ("cuda", "nvjpeg2k", "nvcomp", "nvtiff", "npp", "nvimagecodec", "gds", "rmm", "orthorect_host"):
        if type(value.get(name)) is not bool:
            raise Rejected(f"missing boolean backend metadata: {name}")


def validate_population(packet):
    if packet.get("core_pixel_comparisons", 0) <= 0 or not packet.get("successful"):
        raise Rejected("empty installed comparison population")


def validate_native_tests(log):
    summaries = re.findall(r"^test result: .*$", Path(log).read_text(), re.M)
    expected = r"test result: ok\. [1-9][0-9]* passed; 0 failed; 0 ignored; [0-9]+ measured; [0-9]+ filtered out; finished in [0-9.]+s"
    if len(summaries) != 1 or re.fullmatch(expected, summaries[0]) is None:
        raise Rejected("missing, empty or failing native comparison population")


def validate_headers(prefix):
    for header in CONTRACT["headers"].split(";"):
        installed = prefix / "include" / header
        if not installed.is_file() or installed.read_bytes() != (ROOT / "include" / header).read_bytes():
            raise Rejected(f"missing or different installed header: {header}")


def maintained_sources():
    sources = set()
    for name in CONTRACT["package.source"].split(";"):
        path = ROOT / name
        if path.is_file():
            sources.add(name)
        elif not path.is_dir():
            raise Rejected(f"missing source-package input: {name}")
    for directory, patterns in (("src", ("*.rs", "*.c")),
                                ("extensions", ("*.rs", "*.cu", "*.cuh", "*.py", "Cargo.toml.in", "LICENSE", "NOTICE", "ERFA-LICENSE", "README.md")),
                                ("build_support", ("*.rs", "*.py")), ("kernels", ("*.cu", "*.cuh", "*.cpp", "*.hpp")),
                                ("include", ("*.h", "*.hpp", "*.cuh")), ("cugeo/raster", ("*.py",))):
        for pattern in patterns:
            sources.update(path.relative_to(ROOT).as_posix() for path in (ROOT / directory).rglob(pattern))
    if not sources:
        raise Rejected("no maintained sources compared")
    return sources


def validate_archive(archive):
    with tarfile.open(archive) as stream:
        members = {"/".join(Path(member.name).parts[1:]): member for member in stream.getmembers() if member.isfile()}
        for name in maintained_sources():
            if name not in members:
                raise Rejected(f"source archive omitted {name}")
            if stream.extractfile(members[name]).read() != (ROOT / name).read_bytes():
                raise Rejected(f"source archive changed {name}")
    return len(maintained_sources())


class Campaign:
    def __init__(self, work):
        self.work = work
        self.work.mkdir(parents=True, exist_ok=True)
        self.commands = self.work / "commands.jsonl"
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        self.env.pop("PYTHONPATH", None)
        self.env.pop("CUGEO_RASTER_PREBUILT_LIBRARY", None)
        self.env.pop("CUGEO_RASTER_BUILD_EXTENSIONS", None)
        for entry in CONTRACT["package.feature.environment"].split(";"):
            self.env.pop(entry.partition("@")[2], None)
        self.proj = Path(os.environ["CUGEO_PROJ_LIBRARY"]).resolve(strict=True)
        self.identities = []
        self.consumer_source = ROOT
        self.poisoned_staging = []

    def run(self, args, label, *, cwd=ROOT, env=None, reject=False):
        args = list(map(str, args))
        log = self.work / f"{label}.log"
        with log.open("w") as output:
            result = subprocess.run(args, cwd=cwd, env=self.env if env is None else env, stdout=output, stderr=subprocess.STDOUT)
        with self.commands.open("a") as record:
            record.write(json.dumps({"command": args, "cwd": str(cwd), "returncode": result.returncode, "log": str(log)}) + "\n")
        if (result.returncode == 0) == reject:
            raise Rejected(f"{label}: unexpected exit {result.returncode}; see {log}")
        return log

    def native(self, selection, *, source=ROOT, backends=()):
        target = self.work / f"native-{selection}"
        env = dict(self.env, CARGO_TARGET_DIR=str(target), CUGEO_PROJ_LIBRARY=str(self.proj))
        features = list(backends)
        args = [CARGO, "build", "--locked", "--release", "--manifest-path", source / "Cargo.toml"]
        if selection != "all":
            args += ["--no-default-features"]
        if selection == "sentinel2":
            features.append("extension-sentinel2")
        if features:
            args += ["--features", ",".join(features)]
        self.run(args, f"native-{selection}", cwd=source, env=env)
        library = target / "release/libcugeo_raster.so"
        if not library.is_file():
            raise Rejected("native build omitted its shared artifact")
        self.validate_library(library, selection != "none")
        return library

    def validate_library(self, library, selected, *, reported=None):
        if not library.is_file():
            raise Rejected("missing native artifact")
        value = capability(library, self.proj) if reported is None else reported
        validate_capability(value, selected)
        symbols = subprocess.check_output(["nm", "-D", "--defined-only", str(library)], text=True)
        actual = sorted({line.split()[-1].partition("@")[0] for line in symbols.splitlines() if line.split()[-1].startswith("cugeo_raster_")})
        if actual != COMMON_EXPORTS:
            raise Rejected("common C exports differ")
        native = subprocess.check_output(["nm", "--defined-only", "--demangle", str(library)], text=True)
        present = "cugeo_raster::extensions::sentinel2::surface_reflectance::" in native
        if present != selected:
            raise Rejected("compiled extension implementation differs from selection")
        dependencies = subprocess.check_output(["readelf", "-d", str(library)], text=True)
        needed = [line for line in dependencies.splitlines() if "NEEDED" in line]
        if any(word in line.lower() for line in needed for word in ("gdal", "openjp", "sen2cor", "sen2vm")):
            raise Rejected("unexpected extension/reference runtime dependency")
        self.identities.append({"library": str(library), "sha256": digest(library), "capabilities": value, "elf_needed": needed})

    def sdist(self):
        out = self.work / "sdist"
        checkout = self.work / "source-tree"
        if checkout.exists():
            shutil.rmtree(checkout)
        checkout.mkdir()
        tracked = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--full-name", "-z", "--", ROOT.name],
            cwd=ROOT.parent).decode().split("\0")
        for name in filter(None, tracked):
            source = ROOT.parent / name
            if not source.exists():
                continue
            if source.is_symlink() or not source.is_file():
                raise Rejected(f"unsupported source archive input: {source}")
            destination = checkout / source.relative_to(ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        self.run([sys.executable, "setup.py", "sdist", "--dist-dir", out], "sdist", cwd=checkout)
        archives = list(out.glob("*.tar.gz"))
        if len(archives) != 1:
            raise Rejected("source archive population differs")
        self.archive = archives[0]
        self.source_population = validate_archive(self.archive)
        unpacked = self.work / "unpacked"
        if unpacked.exists():
            shutil.rmtree(unpacked)
        unpacked.mkdir()
        with tarfile.open(self.archive) as archive:
            archive.extractall(unpacked, filter="data")
        sources = list(unpacked.iterdir())
        if len(sources) != 1:
            raise Rejected("source archive has no single root")
        return sources[0]

    def wheel(self, source, selection, library, *, backends=()):
        out = self.work / f"wheels-{selection}"
        env = dict(self.env, CUGEO_RASTER_BUILD_EXTENSIONS=selection, CUGEO_RASTER_PREBUILT_LIBRARY=str(library))
        switches = dict(entry.split("@") for entry in CONTRACT["package.feature.environment"].split(";"))
        env.update({switches[name]: "1" for name in backends})
        self.run([sys.executable, "setup.py", "bdist_wheel", "--dist-dir", out,
                  "--bdist-dir", self.work / f"bdist-{selection}"], f"wheel-{selection}", cwd=source, env=env)
        wheels = list(out.glob("*.whl"))
        if len(wheels) != 1:
            raise Rejected("wheel population differs")
        with zipfile.ZipFile(wheels[0]) as archive:
            names = set(archive.namelist())
            for header in CONTRACT["headers"].split(";"):
                name = "cugeo/raster/include/" + header
                if name not in names or archive.read(name) != (ROOT / "include" / header).read_bytes():
                    raise Rejected(f"wheel omitted or changed {header}")
            for name in ("cugeo/raster/extensions/sentinel2/__init__.py", "cugeo/raster/io/sentinel2.py", "cugeo/raster/io/_safe_subdataset.py", "cugeo/raster/extensions/sentinel2/surface_reflectance.py"):
                if name not in names:
                    raise Rejected(f"missing thin Python declarations: {name}")
            headers = {name for name in names if name.startswith("cugeo/raster/include/") and not name.endswith("/")}
            expected_headers = {"cugeo/raster/include/" + header for header in CONTRACT["headers"].split(";")}
            if headers != expected_headers:
                raise Rejected("wheel header population differs")
            expected_libraries = {"cugeo/raster/libcugeo_raster.so"}
            for feature in ("nvjpeg2k", "nvimagecodec", "nvtiff", "rmm"):
                if env.get("CUGEO_RASTER_BUILD_" + feature.upper()) == "1":
                    expected_libraries.update("cugeo/raster/" + name for name in CONTRACT["package." + feature].split(";"))
            if {name for name in names if ".so" in Path(name).name} != expected_libraries:
                raise Rejected("wheel runtime population differs")
            if any(name.endswith((".cu", ".rs")) for name in names):
                raise Rejected("wheel leaked native sources or removed header")
            if any(name in names for name in ("cugeo/raster/extensions/sentinel2/_catalog.py", "cugeo/raster/extensions/sentinel2/_safe_subdataset.py", "cugeo/raster/surface_reflectance.py", "cugeo/raster/extensions/sentinel2/catalog.py")):
                raise Rejected("wheel leaked removed public modules")
        return wheels[0]

    def install_python(self, selection, wheel):
        prefix = self.work / f"python-{selection}"
        venv.EnvBuilder(clear=True).create(prefix)
        python = prefix / "bin/python"
        site = next((prefix / "lib").glob("python*/site-packages"))
        references = [str(Path(path).resolve()) for path in sys.path if Path(path).is_dir()
                      and (path.endswith(("site-packages", "dist-packages")) or any(Path(path).glob("*.dist-info")))]
        (site / "references.pth").write_text("\n".join(dict.fromkeys(references)) + "\n")
        # Install the matching service from its wheel, never a sibling source import.
        proj_wheels = self.work / "proj-wheels"
        self.run([sys.executable, "setup.py", "build", "--build-base", self.work / "proj-package",
                  "bdist_wheel", "--dist-dir", proj_wheels, "--bdist-dir", self.work / "proj-bdist"],
                 "proj-wheel", cwd=ROOT.parent / "cugeo-proj", env=dict(self.env, CUGEO_PROJ_PREBUILT_LIBRARY=str(self.proj)))
        candidates = list(proj_wheels.glob("*.whl"))
        if len(candidates) != 1:
            raise Rejected("missing matching service wheel")
        self.run(["uv", "pip", "install", "--no-deps", "--python", python, candidates[0], wheel], f"install-{selection}")
        return prefix, python, site

    def python_test_environment(self, prefix, python, site, env):
        support = self.work / "test-support"
        support.mkdir(exist_ok=True)
        if (support / "cugeo").exists() or (support / "cugeo").is_symlink():
            raise Rejected("test support must not contain a cugeo product package")
        for name in ("python_tests", "scripts", "tests", "include"):
            if not (support / name).exists():
                (support / name).symlink_to(ROOT / name, target_is_directory=True)
        tools = support / "tools"
        tools.mkdir(exist_ok=True)
        shutil.copy2(ROOT / "tools/test-jpeg2000-masks-cuda.sh", tools)
        geometry = self.work / "cugeo-geometry"
        geometry.mkdir(exist_ok=True)
        if not (geometry / "tools").exists():
            (geometry / "tools").symlink_to(ROOT.parent / "cugeo-geometry/tools", target_is_directory=True)
        environment = dict(env, PYTHON=str(python), PYTHONPATH=str(support), PYTHONSAFEPATH="1",
                           CUGEO_RASTER_LIBRARY=str(site / "cugeo/raster/libcugeo_raster.so"),
                           CUGEO_PROJ_LIBRARY=str(site / "cugeo/proj/libcugeo_proj.so"),
                           CUGEO_RASTER_TEST_PYTHON_MODE="INSTALLED", CUGEO_RASTER_TEST_PYTHON_ROOT=str(site),
                           EXPECTED_READER_ROOT=str(site),
                           CUGEO_RASTER_EXTENSION_PREFIX=str(prefix))
        environment["LD_LIBRARY_PATH"] = ":".join(filter(None, (
            str(site / "cugeo/raster"), str(site / "cugeo/proj"), env.get("LD_LIBRARY_PATH"))))
        return support, environment

    def prefix(self, selection, library):
        prefix = self.work / f"prefix-{selection}"
        for name, source, variable, artifact in (("proj", ROOT.parent / "cugeo-proj", "CUGEO_PROJ_LIBRARY_FILE", self.proj),
                                                  ("raster", ROOT, "CUGEO_RASTER_LIBRARY_FILE", library)):
            build = self.work / f"cmake-{name}-{selection}"
            self.run(["cmake", "-S", source, "-B", build, f"-D{variable}={artifact}", f"-DCMAKE_INSTALL_PREFIX={prefix}"], f"cmake-{name}-{selection}")
            self.run(["cmake", "--install", build], f"install-{name}-{selection}")
        validate_headers(prefix)
        return prefix

    def consumers(self, selection, library, wheel):
        selected = selection != "none"
        prefix = self.prefix(selection, library)
        sandbox = self.work / f"consumers-{selection}"
        sandbox.mkdir(exist_ok=True)
        (sandbox / "tests").mkdir(exist_ok=True)
        data = sandbox / "tests/data"
        if not data.exists():
            data.symlink_to(ROOT / "tests/data", target_is_directory=True)
        fixture = ROOT / "tests/data/sentinel2_bgr_10m_1001x1001.tif"
        env = dict(self.env, LD_LIBRARY_PATH=str(prefix / "lib"))
        for compiler, source, label, standard in ((os.environ.get("CC", "cc"), ROOT / "examples/native.c", "c", "c11"),
                                                    (os.environ.get("CXX", "c++"), ROOT / "tests/cpp/facade.cpp", "cpp", "c++20")):
            binary = sandbox / label
            self.run([compiler, f"-std={standard}", "-Wall", "-Wextra", "-Werror", "-I" + str(prefix / "include"), source,
                      "-L" + str(prefix / "lib"), "-lcugeo_raster", "-Wl,-rpath," + str(prefix / "lib"), "-o", binary], f"compile-{label}-{selection}", cwd=sandbox, env=env)
            self.run([binary, fixture], f"consumer-{label}-{selection}", cwd=sandbox, env=env)
        cmake_source = sandbox / "cmake-source"
        cmake_source.mkdir(exist_ok=True)
        shutil.copy2(ROOT / "examples/native.c", cmake_source / "native.c")
        shutil.copy2(ROOT / "tests/cpp/facade.cpp", cmake_source / "facade.cpp")
        (cmake_source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.24)\nproject(installed_consumers LANGUAGES C CXX)\n"
            "find_package(cugeo_raster CONFIG REQUIRED)\n"
            "add_executable(c_consumer native.c)\ntarget_link_libraries(c_consumer PRIVATE cugeo::raster)\n"
            "add_executable(cpp_consumer facade.cpp)\ntarget_compile_features(cpp_consumer PRIVATE cxx_std_20)\n"
            "target_link_libraries(cpp_consumer PRIVATE cugeo::raster_cpp)\n")
        cmake_build = sandbox / "cmake-build"
        self.run(["cmake", "-S", cmake_source, "-B", cmake_build, "-DCMAKE_PREFIX_PATH=" + str(prefix)], f"configure-consumers-{selection}", cwd=sandbox, env=env)
        self.run(["cmake", "--build", cmake_build], f"build-consumers-{selection}", cwd=sandbox, env=env)
        for name in ("c_consumer", "cpp_consumer"):
            self.run([cmake_build / name, fixture], f"cmake-{name}-{selection}", cwd=sandbox, env=env)
        rust = sandbox / "rust-common"
        self.run(["rustc", "--edition=2021", ROOT / "tests/extension_builds/common.rs", "-L", "native=" + str(prefix / "lib"),
                  "-C", "link-arg=-Wl,-rpath," + str(prefix / "lib"), "-o", rust], f"compile-rust-common-{selection}", cwd=sandbox, env=env)
        self.run([rust, str(selected).lower(), data / "sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE"], f"consumer-rust-common-{selection}", cwd=sandbox, env=env)
        core = sandbox / "core-safe"
        self.run([os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror", "-I" + str(prefix / "include"),
                  ROOT / "tests/extension_builds/core_safe.c", "-L" + str(prefix / "lib"), "-lcugeo_raster", "-Wl,-rpath," + str(prefix / "lib"), "-o", core],
                 f"compile-core-safe-{selection}", cwd=sandbox, env=env)
        log = self.run([core, data / "sentinel2_safe/SUBDATASETS/L2A.SAFE"], f"core-safe-{selection}", cwd=sandbox, env=env)
        exercised = set(re.findall(r"cugeo_raster_sentinel2_\w+", log.read_text()))
        inventory = set()
        for adapter in (ROOT / "src/ffi/sentinel2.rs", ROOT / "src/ffi/sentinel2/subdatasets.rs"):
            inventory.update(re.findall(r'pub unsafe extern "C" fn (cugeo_raster_\w+)\(', adapter.read_text()))
        if exercised != inventory or not inventory:
            raise Rejected(f"core SAFE consumer did not exercise exact adapter population: {inventory - exercised}")
        if not selected:
            binary = sandbox / "omitted"
            self.run([os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror", "-I" + str(prefix / "include"),
                      ROOT / "tests/extension_builds/omitted.c", "-L" + str(prefix / "lib"), "-lcugeo_raster", "-Wl,-rpath," + str(prefix / "lib"), "-o", binary], "compile-omitted", cwd=sandbox, env=env)
            log = self.run([binary], "consumer-omitted", cwd=sandbox, env=env)
            exercised = set(re.findall(r"cugeo_raster_\w+", log.read_text()))
            inventory = set()
            for adapter in (ROOT / "extensions/sentinel2/ffi").glob("surface_*.rs"):
                inventory.update(re.findall(r'pub unsafe extern "C" fn (cugeo_raster_\w+)\(', adapter.read_text()))
            if exercised != inventory or not inventory:
                raise Rejected(f"omitted C consumer did not exercise exact adapter population: {inventory - exercised}")
        python_prefix, python, site = self.install_python(selection, wheel)
        support, python_env = self.python_test_environment(python_prefix, python, site, env)
        report = self.work / f"installed-{selection}.json"
        self.run([python, "-I", ROOT / "tests/extension_builds/installed.py", "--selected", str(selected).lower(),
                  "--prefix", python_prefix, "--fixtures", data, "--test-support", support, "--output", report],
                 f"consumer-python-{selection}", cwd=sandbox, env=python_env)
        validate_population(json.loads(report.read_text()))
        consumer_prefix = self.work / f"extension-consumer-prefix-{selection}"
        if consumer_prefix.exists():
            shutil.rmtree(consumer_prefix)
        shutil.copytree(prefix, consumer_prefix)
        shutil.copytree(python_prefix, consumer_prefix, dirs_exist_ok=True, symlinks=True)
        arguments = [sys.executable, self.consumer_source / "examples/extension/validate.py",
                     "--selection", "standard" if selected else "core-only", "--prefix", consumer_prefix,
                     "--sentinel-fixture", ROOT / "tests/data/sentinel2_safe/S2A_MSIL1C_SYNTHETIC.SAFE",
                     "--tiff-fixture", fixture]
        if selection == "all":
            arguments += ["--negative-controls"]
        self.run(arguments, f"extension-consumer-{selection}", cwd=sandbox)
        return prefix

    def rust_namespace(self, selection, source):
        selected = selection != "none"
        consumer = self.work / f"rust-api-{selection}"
        (consumer / "src").mkdir(parents=True, exist_ok=True)
        features = ', features = ["extension-sentinel2"]' if selected else ""
        (consumer / "Cargo.toml").write_text('[package]\nname = "extension-consumer"\nversion = "0.0.0"\nedition = "2021"\n[workspace]\n[dependencies]\ncugeo-raster = { path = ' + json.dumps(str(source)) + ', default-features = false' + features + ' }\n')
        core_source = 'use cugeo_raster::{Sentinel2Product, Sentinel2Subdataset, Sentinel2AssetKind};\nfn main() { let _ = std::mem::size_of::<Sentinel2Product>(); let _ = std::mem::size_of::<Sentinel2Subdataset>(); let _ = Sentinel2AssetKind::Aot; }\n'
        (consumer / "src/main.rs").write_text(core_source)
        env = dict(self.env, CARGO_TARGET_DIR=str(self.work / f"rust-api-target-{selection}"))
        self.run([CARGO, "check", "--offline"], f"rust-core-api-{selection}", cwd=consumer, env=env)
        (consumer / "src/main.rs").write_text('use cugeo_raster::Sentinel2Product;\nuse cugeo_raster::extensions::sentinel2::surface_reflectance::Sen2CorLut;\nfn main() { let _ = std::mem::size_of::<Sentinel2Product>(); let _ = std::mem::size_of::<Sen2CorLut>(); }\n')
        env = dict(self.env, CARGO_TARGET_DIR=str(self.work / f"rust-api-target-{selection}"))
        log = self.run([CARGO, "check", "--offline", "--message-format=json"], f"rust-api-{selection}", cwd=consumer, env=env, reject=not selected)
        if not selected:
            errors = [row["message"] for line in log.read_text().splitlines() if line.startswith('{') for row in [json.loads(line)]
                      if row.get("reason") == "compiler-message" and row["message"]["level"] == "error"]
            if not errors or any((row.get("code") or {}).get("code") not in {"E0432", "E0433"} for row in errors):
                raise Rejected("omitted Rust API compile check failed for an unrelated reason")

    def poison_staging(self, source):
        builds = sorted(path for path in (source / "build").glob("lib*") if path.is_dir())
        if not builds:
            raise Rejected("no reused wheel staging directories to poison")
        files = []
        for build in builds:
            package = build / "cugeo/raster"
            (package / "extensions/sentinel2").mkdir(parents=True, exist_ok=True)
            for name, content in (("stale-addon.so", b"excluded runtime"),
                                  ("stale-kernel.cu", b"excluded kernel"),
                                  ("extensions/sentinel2/_catalog.py", b"excluded alias")):
                path = package / name
                path.write_bytes(content)
                files.append(str(path.relative_to(source)))
        self.poisoned_staging.append({"source": str(source), "directories": len(builds),
                                      "file_count": len(files), "files": files})

    def host(self, *, from_archive=False):
        source = self.sdist() if from_archive else ROOT
        self.consumer_source = source
        cargo_source = source
        if from_archive:
            cargo_target = self.work / "cargo-package"
            self.run([CARGO, "package", "--locked", "--allow-dirty", "--no-verify", "--target-dir", cargo_target], "cargo-package")
            archives = list((cargo_target / "package").glob("*.crate"))
            if len(archives) != 1:
                raise Rejected("Cargo archive population differs")
            validate_archive(archives[0])
            unpacked = self.work / "cargo-unpacked"
            if unpacked.exists():
                shutil.rmtree(unpacked)
            unpacked.mkdir()
            with tarfile.open(archives[0]) as archive:
                archive.extractall(unpacked, filter="data")
            cargo_source = next(unpacked.iterdir())
        for selection in ("all", "none", "sentinel2"):
            library = self.native(selection, source=source)
            if selection == "none":
                self.poison_staging(source)
            wheel = self.wheel(source, selection, library)
            self.consumers(selection, library, wheel)
            self.rust_namespace(selection, cargo_source)
            if not from_archive:
                feature_args = [] if selection == "all" else ["--no-default-features"]
                if selection == "sentinel2":
                    feature_args += ["--features", "extension-sentinel2"]
                env = dict(self.env, CARGO_TARGET_DIR=str(self.work / f"native-{selection}"))
                for group in ("hgt::", "jpeg2000::tests::inspection_"):
                    log = self.run([CARGO, "test", "--locked", "--release", "--lib", *feature_args, group, "--", "--nocapture"],
                                   f"core-{group.split('::')[0]}-{selection}", env=env)
                    validate_native_tests(log)
        self.finish("packaging" if from_archive else "host")

    def finish(self, mode, **extra):
        output = self.work / f"{mode}-summary.json"
        output.write_text(json.dumps({"mode": mode, "source_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": {name: digest(ROOT / name) for name in sorted(maintained_sources())},
            "artifacts": self.identities, "poisoned_staging": self.poisoned_staging, "commands": str(self.commands), **extra}, indent=2) + "\n")
        print(output, flush=True)


def negative_controls(campaign):
    source = campaign.sdist()
    standard = campaign.native("all", source=source)
    core = campaign.native("none", source=source)
    prefix = campaign.prefix("none", core)
    rejected = []

    def must_reject(name, operation):
        try:
            operation()
        except Rejected:
            rejected.append(name)
        else:
            raise Rejected(f"negative control survived: {name}")

    must_reject("empty-staging-population", lambda: campaign.poison_staging(campaign.work / "empty-staging"))
    value = capability(standard)
    for name, mutated in (("missing-extensions", {key: val for key, val in value.items() if key != "extensions"}),
                          ("missing-key", dict(value, extensions={})),
                          ("nonboolean", dict(value, extensions={"sentinel2": 1})),
                          ("false-inclusion", dict(value, extensions={"sentinel2": False})),
                          ("unknown-key", dict(value, extensions={"sentinel2": True, "unknown": True}))):
        must_reject(name, lambda mutated=mutated: validate_capability(mutated, True))
    must_reject("zero-pixels", lambda: validate_population({"core_pixel_comparisons": 0, "successful": ["case"]}))
    must_reject("zero-executed-tests", lambda: validate_population({"core_pixel_comparisons": 18, "successful": []}))
    must_reject("missing-library", lambda: campaign.validate_library(campaign.work / "absent.so", False))
    must_reject("leaked-implementation", lambda: campaign.validate_library(standard, False, reported=capability(core)))
    header = prefix / "include/cugeo/raster/extensions/sentinel2/surface_reflectance.hpp"
    saved = header.read_bytes()
    try:
        header.unlink()
        must_reject("missing-header", lambda: validate_headers(prefix))
    finally:
        header.write_bytes(saved)
    validate_headers(prefix)
    broken = campaign.work / "missing-source.tar.gz"
    with tarfile.open(campaign.archive) as original, tarfile.open(broken, "w:gz") as output:
        for member in original.getmembers():
            if member.name.endswith("/src/sentinel2.rs"):
                continue
            output.addfile(member, original.extractfile(member) if member.isfile() else None)
    must_reject("missing-source", lambda: validate_archive(broken))
    validate_archive(campaign.archive)
    for index, selection in enumerate(("", "unknown", "sentinel2,sentinel2", "all,none", "all,sentinel2", "none,sentinel2", ",sentinel2", "sentinel2,")):
        env = dict(campaign.env, CUGEO_RASTER_BUILD_EXTENSIONS=selection, CUGEO_RASTER_PREBUILT_LIBRARY=str(standard))
        campaign.run([sys.executable, "setup.py", "build_py", "--build-lib", campaign.work / "invalid-package"],
                     f"invalid-selector-{index}", cwd=source, env=env, reject=True)
        rejected.append(f"invalid-selector-{selection!r}")
    for selection, library in (("none", standard), ("all", core)):
        env = dict(campaign.env, CUGEO_RASTER_BUILD_EXTENSIONS=selection, CUGEO_RASTER_PREBUILT_LIBRARY=str(library))
        campaign.run([sys.executable, "setup.py", "build_py", "--build-lib", campaign.work / "invalid-package"],
                     f"mismatched-prebuilt-{selection}", cwd=source, env=env, reject=True)
        rejected.append(f"mismatched-prebuilt-{selection}")
    for feature in ("CUDA", "ORTHORECT", "NVJPEG2K"):
        env = dict(campaign.env, CUGEO_RASTER_BUILD_EXTENSIONS="all", CUGEO_RASTER_PREBUILT_LIBRARY=str(standard))
        env["CUGEO_RASTER_BUILD_" + feature] = "1"
        campaign.run([sys.executable, "setup.py", "build_py", "--build-lib", campaign.work / "invalid-package"],
                     f"mismatched-prebuilt-backend-{feature}", cwd=source, env=env, reject=True)
        rejected.append(f"mismatched-prebuilt-backend-{feature}")
    campaign.run([sys.executable, "-m", "unittest", "tests.extension_builds.test_run", "-v"], "staging-controls")
    campaign.run([sys.executable, "-m", "unittest", "tests.api.test_inspect_public_api", "-v"], "path-controls")
    probe = campaign.work / "omitted-probe"
    probe_source = ROOT / "tests/extension_builds/omitted.c"
    probe_args = ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I" + str(ROOT / "include"),
                  probe_source, "-L" + str(core.parent), "-lcugeo_raster", "-Wl,-rpath," + str(core.parent), "-o", probe]
    campaign.run(probe_args, "mutation-probe-compile")
    campaign.run([probe], "mutation-probe-positive")
    native_source = source / "src/ffi/mod.rs"
    saved = native_source.read_text()
    unsupported = 'Error::Unsupported("missing-capability: the Sentinel-2 extension is omitted".into())'
    if saved.count(unsupported) != 1:
        raise Rejected("omitted native error mutation has no unique target")
    try:
        native_source.write_text(saved.replace(unsupported, unsupported.replace("Unsupported", "InvalidArgument")))
        campaign.native("none", source=source)
        log = campaign.run([probe], "mutated-native-status", reject=True)
        if "== CUGEO_RASTER_UNSUPPORTED" not in log.read_text():
            raise Rejected("native status mutation failed before its contract assertion")
        rejected.append("mutated-native-status")
    finally:
        native_source.write_text(saved)
    campaign.native("none", source=source)
    campaign.run([probe], "restored-native-status")
    wrong_expected = campaign.work / "wrong-expected.c"
    expected = probe_source.read_text()
    wrong_expected.write_text(expected.replace("CHECK(plan == NULL);", "CHECK(plan != NULL);", 1))
    campaign.run([str(wrong_expected) if arg == probe_source else arg for arg in probe_args], "mutation-expectation-compile")
    log = campaign.run([probe], "mutated-expected-output", reject=True)
    if "plan != NULL" not in log.read_text():
        raise Rejected("expected output mutation failed before its assertion")
    rejected.append("mutated-expected-output")
    campaign.run(probe_args, "restored-expectation-compile")
    campaign.run([probe], "restored-expected-output")
    inspector = campaign.work / "inspector-mutation"
    inspector.mkdir(exist_ok=True)
    tool = (ROOT / "tests/api/inspect_public_api.py").read_text()
    guard = "if not resolved.is_relative_to(root.resolve()):"
    if tool.count(guard) != 1:
        raise Rejected("Rust path guard mutation has no unique target")
    mutated_tool = tool.replace(guard, "if False:")
    (inspector / "inspect_public_api.py").write_text(mutated_tool)
    shutil.copy2(ROOT / "tests/api/test_inspect_public_api.py", inspector)
    inspector_env = dict(campaign.env, PYTHONPATH=str(ROOT))
    log = campaign.run([sys.executable, "-m", "unittest", "test_inspect_public_api.InventoryFixture.test_declared_paths_reject_missing_escaping_ambiguous_cyclic_and_symlink_sources", "-v"],
                       "mutated-path-containment", cwd=inspector, env=inspector_env, reject=True)
    if "ValueError not raised" not in log.read_text():
        raise Rejected("path mutation failed before exercising the escaping path")
    rejected.append("mutated-path-containment")
    (inspector / "inspect_public_api.py").write_text(tool)
    campaign.run([sys.executable, "-m", "unittest", "test_inspect_public_api", "-v"], "restored-path-containment", cwd=inspector, env=inspector_env)
    mutations = (
        ("nested-path-ambiguity", "if any(path.exists() and path.resolve() != candidate for path in implicit):", "if False:",
         "test_nested_literal_path_ambiguity_guard"),
        ("qualified-origin", 'return "::".join(part for part in prefix if part != "::")',
         'return "::".join(part for part in prefix if part != "::").split("::")[-1]',
         "test_qualified_reexports_track_real_type_and_removal"),
        ("include-path-provenance", "if seen:", "if False:",
         "test_include_file_module_composition_fails_closed"),
        ("included-file-module-provenance", "and resolved.parent != module_directory", "and False",
         "test_included_file_modules_cannot_use_including_directory_decoys"),
    )
    for name, guard, replacement, test in mutations:
        if tool.count(guard) != 1:
            raise Rejected(f"{name} mutation has no unique target")
        (inspector / "inspect_public_api.py").write_text(tool.replace(guard, replacement))
        log = campaign.run([sys.executable, "-m", "unittest", f"test_inspect_public_api.InventoryFixture.{test}", "-v"],
                           "mutated-" + name, cwd=inspector, env=inspector_env, reject=True)
        if "FAIL:" not in log.read_text() or "ERROR:" in log.read_text():
            raise Rejected(f"{name} mutation did not reach its assertion")
        rejected.append("mutated-" + name)
    (inspector / "inspect_public_api.py").write_text(tool)
    campaign.run([sys.executable, "-m", "unittest", "test_inspect_public_api", "-v"],
                 "restored-identity-and-path-guards", cwd=inspector, env=inspector_env)
    campaign.validate_library(standard, True)
    campaign.validate_library(core, False)
    campaign.finish("negative-controls", rejected=rejected)


def cuda_omission(campaign):
    cuda = Path(os.environ.get("CUDA_HOME", os.environ.get("CUDA_PATH", "/usr/local/cuda")))
    nvjpeg = Path(os.environ.get("NVJPEG2K_ROOT", "/nonexistent"))
    prerequisites = []
    if not Path(os.environ.get("CUDACXX", str(cuda / "bin/nvcc"))).is_file():
        prerequisites.append("CUDA compiler")
    if not (nvjpeg / "include/nvjpeg2k.h").is_file() or not (nvjpeg / "lib/libnvjpeg2k.so.0").is_file():
        prerequisites.append("explicit NVJPEG2K_ROOT headers/library")
    if importlib.util.find_spec("cupy") is None:
        prerequisites.append("CuPy")
    device = subprocess.run(["nvidia-smi", "-L"], text=True, capture_output=True) if shutil.which("nvidia-smi") else None
    if device is None or device.returncode != 0:
        prerequisites.append("visible NVIDIA GPU")
    try:
        from osgeo import gdal
        if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
            prerequisites.append("GDAL 3.8.4")
    except ImportError:
        prerequisites.append("GDAL 3.8.4")
    if prerequisites:
        print("SKIP CUDA extension omission: " + ", ".join(prerequisites))
        raise SystemExit(77)
    env = dict(campaign.env, CARGO_TARGET_DIR=str(campaign.work / "proj-cuda"))
    campaign.run([CARGO, "build", "--release", "--locked", "--features", "cuda"], "proj-cuda", cwd=ROOT.parent / "cugeo-proj", env=env)
    campaign.proj = campaign.work / "proj-cuda/release/libcugeo_proj.so"
    campaign.env["CUGEO_PROJ_LIBRARY"] = str(campaign.proj)
    source = campaign.sdist()
    libraries = {}
    failed = []

    def device_check(args, label, **options):
        try:
            campaign.run(args, label, **options)
        except Rejected as error:
            failed.append({"check": label, "error": str(error)})

    for selection in ("none", "all"):
        library = campaign.native(selection, backends=("cuda", "nvjpeg2k"))
        libraries[selection] = library
        env = dict(campaign.env, CUGEO_RASTER_LIBRARY=str(library), CARGO_TARGET_DIR=str(campaign.work / f"native-{selection}"),
                   LD_LIBRARY_PATH=":".join((str(campaign.proj.parent), str(nvjpeg / "lib"), str(cuda / "lib64"))),
                   CUGEO_RASTER_EXTENSION_SELECTED=str(selection != "none").lower())
        wheel = campaign.wheel(source, selection, library, backends=("cuda", "nvjpeg2k"))
        prefix, python, site = campaign.install_python(selection, wheel)
        support, env = campaign.python_test_environment(prefix, python, site, env)
        device_check([sys.executable, ROOT.parent / "cugeo-geometry/tools/gpu_run", "--timeout", "300", "--", python, "-I",
                      ROOT / "tests/extension_builds/pixels_cuda.py"], f"cuda-pixels-{selection}", cwd=support, env=env)
        device_check(["bash", support / "tools/test-jpeg2000-masks-cuda.sh"], f"cuda-masks-{selection}", cwd=support, env=env)
        env["CUGEO_RASTER_RUN_JPEG2000_BATCH_GPU"] = "1"
        boundary = campaign.work / f"native-{selection}/jpeg2000-mask-public/failure-boundary.so"
        env["CUGEO_RASTER_JPEG2000_FAILURE_LIBRARY"] = str(boundary)
        env["LD_PRELOAD"] = str(boundary)
        env["CUGEO_RASTER_RUN_ARRAY_CONTRACT_GPU"] = "1"
        device_check([sys.executable, ROOT.parent / "cugeo-geometry/tools/gpu_run", "--timeout", "300", "--", python, "-I",
                      ROOT / "tests/extension_builds/cuda_mixed.py", support], f"cuda-mixed-{selection}", cwd=support, env=env)
    campaign.finish("cuda-omission", device=device.stdout, failed=failed)
    if failed:
        raise Rejected(f"{len(failed)} CUDA checks failed; see cuda-omission-summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "packaging", "negative-controls", "cuda-omission"))
    args = parser.parse_args()
    work = Path(os.environ.get("CUGEO_RASTER_EXTENSION_BUILD_ROOT", tempfile.mkdtemp(prefix="cugeo-raster-extensions-"))).resolve() / args.mode
    campaign = Campaign(work)
    if args.mode in {"host", "packaging"}:
        campaign.host(from_archive=args.mode == "packaging")
    elif args.mode == "negative-controls":
        negative_controls(campaign)
    else:
        cuda_omission(campaign)


if __name__ == "__main__":
    main()
