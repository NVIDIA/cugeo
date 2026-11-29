# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cugeo-raster ships cugeo.raster into the shared, implicit cugeo namespace.

Other cuGeo libraries install their own packages under ``cugeo``. A
``cugeo/__init__.py`` from any one of them turns the namespace into a regular
package and hides the packages of the others, so cugeo-raster must never ship
one. These tests copy the library's Git-tracked files, as they are in the
work tree, to a temporary directory, build the sdist and then the wheel from
that copy for the Python that runs them, and install both libraries into a
clean uv environment. The checkout receives no build output.

They need ``git``, ``uv``, the build dependencies and ``numpy`` from a package
index or a warm uv cache, and a Cargo-built default-feature
``libcugeo_raster.so``. The library is the absolute path in
``CUGEO_RASTER_LIBRARY`` when set (``tools/test-native.sh`` sets it to the
library it built), else the newest build under ``CARGO_TARGET_DIR`` when set,
else under ``target/``; the wheel packages it through
``CUGEO_RASTER_PREBUILT_LIBRARY``, which checks the requested extension and
backend inclusion. A library whose modification time is older than any Rust,
CUDA, header or build-contract input fails as stale. The comparison fails
closed: an input touched after a build that cargo still considers fresh fails
the test until the library is rebuilt. A missing tool or library, or a
relative one, is a failure, not a skip.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]

_PROBE = """
import importlib.metadata
import json
import pickle
import sys

import affine

import cugeo
import cugeo.raster
import cugeo.proj
from cugeo.raster.crs import CRS
from cugeo.raster.enums import Resampling
from cugeo.raster.windows import Window

print(json.dumps({
    "cugeo_file": getattr(cugeo, "__file__", None),
    "cugeo_path": list(cugeo.__path__),
    "raster_file": cugeo.raster.__file__,
    "affine_version": affine.__version__,
    "affine_module": affine.Affine.__module__,
    "crs_identity": CRS is cugeo.raster.CRS is cugeo.proj.CRS is cugeo.raster.io.CRS,
    "enum_identity": Resampling is cugeo.raster.enums.Resampling,
    "removed_exports": all(not hasattr(ns, name) and name not in ns.__all__ for ns in (cugeo.raster, cugeo.raster.io) for name in ("Window", "Resampling")),
    "cuda_loaded": any("libcuda.so" in line for line in open("/proc/self/maps")),
    "affine_identity": cugeo.raster.Affine is affine.Affine is cugeo.raster.io.Affine,
    "pickle_identity": type(pickle.loads(pickle.dumps(cugeo.raster.Affine.identity()))) is affine.Affine,
    "window_identity": Window is cugeo.raster.lowlevel.Window,
    "window_pickle_identity": type(pickle.loads(pickle.dumps(cugeo.raster.windows.Window(1, 2, 3, 4)))) is cugeo.raster.windows.Window,
    "window_error_identity": cugeo.raster.errors.WindowError is __import__("cugeo.raster._ffi.errors", fromlist=["WindowError"]).WindowError,
    "reference_imported": "rasterio" in sys.modules or "osgeo" in sys.modules,
    "runtime_requirements": importlib.metadata.requires("cugeo-raster"),
    "schema_version": cugeo.raster.diagnostics.capabilities()["schema_version"],
    "distributions": sorted(
        dist.metadata["Name"] for dist in importlib.metadata.distributions()
    ),
}))
"""

_BUILD_INPUTS = (
    "src",
    "extensions",
    "kernels",
    "include",
    "build_support",
    "build.rs",
    "Cargo.toml",
    "Cargo.lock",
    "VERSION",
    "config/production-build.txt",
)


def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise AssertionError("uv is required to build and install the cugeo-raster wheel")
    return uv


def _newest_build_input() -> pathlib.Path:
    files: list[pathlib.Path] = []
    for name in _BUILD_INPUTS:
        path = ROOT / name
        if path.is_dir():
            files.extend(
                child for child in path.rglob("*")
                if child.is_file() and child.suffix not in {".py", ".pyc"}
            )
        else:
            files.append(path)
    return max(files, key=lambda path: path.stat().st_mtime_ns)


def _host_library() -> pathlib.Path:
    if supplied := os.environ.get("CUGEO_RASTER_LIBRARY"):
        library = pathlib.Path(supplied)
        if not library.is_absolute():
            raise AssertionError(f"CUGEO_RASTER_LIBRARY is not absolute: {library}")
        if not library.is_file():
            raise AssertionError(f"CUGEO_RASTER_LIBRARY names no file: {library}")
    else:
        target = pathlib.Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
        if not target.is_absolute():
            target = ROOT / target
        candidates = [
            target / profile / "libcugeo_raster.so"
            for profile in ("debug", "release")
            if (target / profile / "libcugeo_raster.so").is_file()
        ]
        if not candidates:
            raise AssertionError(
                f"no libcugeo_raster.so under {target}; run `cargo build --locked` first"
            )
        library = max(candidates, key=lambda path: path.stat().st_mtime_ns)
    newest = _newest_build_input()
    if library.stat().st_mtime_ns < newest.stat().st_mtime_ns:
        raise AssertionError(
            f"{library} is older than {newest.relative_to(ROOT)}; rebuild it"
        )
    return library


def _tracked_copy(destination: pathlib.Path, root: pathlib.Path = ROOT) -> pathlib.Path:
    listed = _run(["git", "ls-files", "-z", "--cached", "--", "."], cwd=root).stdout
    names = [name for name in listed.split("\0") if name]
    if not names:
        raise AssertionError(f"git lists no tracked file under {ROOT}")
    for name in names:
        path = root / name
        if path.is_file():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    return destination


def _clean_environment() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(
            ("CUGEO_", "CARGO_TARGET_DIR", "PYTHON", "VIRTUAL_ENV", "UV_PROJECT")
        )
    }


def _run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise AssertionError(
            f"{' '.join(command)} exited {result.returncode}\n{result.stdout}\n{result.stderr}"
        )
    return result


class NamespacePackageTests(unittest.TestCase):
    """The source tree, sdist and wheel keep ``cugeo`` an implicit namespace."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._directory = tempfile.TemporaryDirectory(prefix="cugeo-raster-namespace-")
        cls.work = pathlib.Path(cls._directory.name)
        out = cls.work / "dist"
        library = _host_library()
        source = _tracked_copy(cls.work / "source")
        env = _clean_environment()
        proj_library = pathlib.Path(os.environ["CUGEO_PROJ_LIBRARY"]).resolve(strict=True)
        proj_source = _tracked_copy(cls.work / "proj-source", ROOT.parent / "cugeo-proj")
        env["CUGEO_PROJ_PREBUILT_LIBRARY"] = str(proj_library)
        _run([_uv(), "build", "--wheel", "--no-build-isolation", "--python", sys.executable,
              "--out-dir", str(out), str(proj_source)], env=env)
        proj_wheels = list(out.glob("cugeo_proj-*.whl"))
        if len(proj_wheels) != 1:
            raise AssertionError(f"expected one shared PROJ wheel: {proj_wheels}")
        cls.proj_wheel = proj_wheels[0]
        build_env = cls.work / "build-env"
        _run([_uv(), "venv", "--system-site-packages", "--python", sys.executable, str(build_env)], env=env)
        build_python = build_env / "bin/python"
        _run([_uv(), "pip", "install", "--no-deps", "--python", str(build_python), str(cls.proj_wheel)], env=env)
        env["CUGEO_RASTER_PREBUILT_LIBRARY"] = str(library)
        _run(
            [_uv(), "build", "--no-build-isolation", "--python", str(build_python), "--out-dir", str(out), str(source)],
            env=env,
        )
        sdists = sorted(out.glob("*.tar.gz"))
        wheels = sorted(out.glob("cugeo_raster-*.whl"))
        if len(sdists) != 1 or len(wheels) != 1:
            raise AssertionError(f"expected one sdist and one wheel: {sdists} {wheels}")
        cls.sdist = sdists[0]
        cls.wheel = wheels[0]

    @classmethod
    def tearDownClass(cls) -> None:
        cls._directory.cleanup()

    def test_source_tree_has_no_cugeo_init(self) -> None:
        self.assertFalse((ROOT / "cugeo" / "__init__.py").exists())
        self.assertTrue((ROOT / "cugeo" / "raster" / "__init__.py").is_file())

    def test_sdist_ships_no_cugeo_init(self) -> None:
        prefix = self.sdist.name.removesuffix(".tar.gz")
        with tarfile.open(self.sdist) as archive:
            members = set(archive.getnames())
        self.assertNotIn(f"{prefix}/cugeo/__init__.py", members)
        self.assertIn(f"{prefix}/cugeo/raster/__init__.py", members)

    def test_wheel_ships_cugeo_raster_without_cugeo_init(self) -> None:
        with zipfile.ZipFile(self.wheel) as archive:
            members = set(archive.namelist())
        self.assertNotIn("cugeo/__init__.py", members)
        self.assertIn("cugeo/raster/__init__.py", members)
        self.assertIn("cugeo/raster/libcugeo_raster.so", members)
        self.assertFalse(any("libcugeo_proj" in name or name.endswith("proj.db") for name in members))
        for module in ("windows.py", "enums.py", "crs.py", "errors.py", "_read_geometry.py"):
            self.assertIn(f"cugeo/raster/{module}", members)
        top_level = {name.split("/", 1)[0] for name in members}
        self.assertEqual(
            {name for name in top_level if not name.endswith(".dist-info")}, {"cugeo"}
        )

    def test_cugeo_raster_imports_from_installed_shared_wheels(self) -> None:
        uv = _uv()
        env = _clean_environment()
        venv = self.work / "venv"
        _run([uv, "venv", "--python", sys.executable, str(venv)], env=env)
        python = venv / "bin" / "python"
        _run([uv, "pip", "install", "--python", str(python), str(self.proj_wheel), str(self.wheel), "affine==3.0.1"], env=env)
        probe_directory = self.work / "probe"
        probe_directory.mkdir()
        result = json.loads(
            _run([str(python), "-I", "-c", _PROBE], cwd=probe_directory, env=env).stdout
        )
        site = pathlib.Path(
            _run(
                [
                    str(python),
                    "-I",
                    "-c",
                    "import sysconfig; print(sysconfig.get_paths()['purelib'])",
                ],
                env=env,
            ).stdout.strip()
        )
        self.assertIsNone(result["cugeo_file"])
        self.assertEqual(
            [pathlib.Path(path) for path in result["cugeo_path"]], [site / "cugeo"]
        )
        self.assertEqual(
            pathlib.Path(result["raster_file"]), site / "cugeo" / "raster" / "__init__.py"
        )
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["affine_version"], "3.0.1")
        self.assertEqual(result["affine_module"], "affine")
        self.assertTrue(result["affine_identity"])
        self.assertTrue(result["crs_identity"])
        self.assertTrue(result["enum_identity"])
        self.assertTrue(result["removed_exports"])
        self.assertFalse(result["cuda_loaded"])
        self.assertTrue(result["window_identity"])
        self.assertTrue(result["window_pickle_identity"])
        self.assertTrue(result["window_error_identity"])
        self.assertFalse(result["reference_imported"])
        self.assertTrue(result["pickle_identity"])
        from packaging.requirements import Requirement
        required = [Requirement(value) for value in result["runtime_requirements"]]
        self.assertEqual([item.specifier for item in required if item.name == "affine"],
                         [Requirement("affine>=3.0.1,<3.1").specifier])
        self.assertEqual([item.specifier for item in required if item.name == "numpy"],
                         [Requirement("numpy>=2").specifier])
        self.assertEqual([item.specifier for item in required if item.name == "cugeo-proj"],
                         [Requirement("cugeo-proj>=0.1.0").specifier])
        self.assertFalse({"rasterio", "gdal", "pyproj"} & {name.lower() for name in result["distributions"]})
        cugeo_distributions = [
            name for name in result["distributions"] if name.lower().startswith("cugeo")
        ]
        self.assertEqual(cugeo_distributions, ["cugeo-proj", "cugeo-raster"])
        sdk = self.work / "sdk-build"
        _run(["cmake", "-S", str(self.work / "proj-source"), "-B", str(sdk),
              "-DCUGEO_PROJ_LIBRARY_FILE=" + str(site / "cugeo/proj/libcugeo_proj.so"),
              "-DCMAKE_INSTALL_PREFIX=" + str(venv)], env=env)
        _run(["cmake", "--install", str(sdk)], env=env)
        _run([str(python), "-I", str(ROOT / "tools/test-allocating-reproject.py")],
             cwd=probe_directory, env=env)


if __name__ == "__main__":
    unittest.main()
