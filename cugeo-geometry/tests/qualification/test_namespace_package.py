# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cugeo-geometry ships cugeo.geometry into the shared, implicit cugeo namespace.

Other cuGeo libraries install their own packages under ``cugeo``. A
``cugeo/__init__.py`` from any one of them turns the namespace into a regular
package and hides the packages of the others, so cugeo-geometry must never
ship one. These tests build the sdist and the wheel of cugeo-geometry and of
cugeo-proj, each wheel from its sdist, and install them into clean uv
environments: cugeo-geometry with its declared dependencies, then both together.
cugeo-proj builds from a copy of its tracked and unignored files, so its source tree stays unchanged.

They need ``uv``, ``cargo``, the build dependencies and ``numpy`` (cugeo-proj's
dependency) from a package index or a warm uv cache; maturin is kept from
installing Rust itself. Cargo builds into ``CARGO_TARGET_DIR`` when set, else
``target/``, so a warm tree is reused. The environments use the running
interpreter when it meets cugeo-proj's ``requires-python``, else an installed
uv-managed one that does, else uv installs the floor version. A missing tool or
a failed build is a failure, not a skip.
"""

from __future__ import annotations

import json
from email.parser import BytesParser
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJ_ROOT = ROOT.parent / "cugeo-proj"

_PROBE = """
import importlib.metadata
import json
import sys

import cugeo

namespace_names = sorted(name for name in vars(cugeo) if not name.startswith("__"))
modules = {}
for name in sys.argv[1:]:
    module = __import__(f"cugeo.{name}", fromlist=["_"])
    modules[name] = module.__file__

import cugeo.geometry

print(json.dumps({
    "cugeo_file": getattr(cugeo, "__file__", None),
    "cugeo_path": list(cugeo.__path__),
    "namespace_names": namespace_names,
    "modules": modules,
    "table_path": cugeo.geometry.table_from_file("trips.parquet").path,
    "query_error_is_runtime_error": issubclass(cugeo.geometry.QueryError, RuntimeError),
    "distributions": sorted(
        dist.metadata["Name"] for dist in importlib.metadata.distributions()
        if dist.metadata["Name"].lower().startswith("cugeo")
    ),
}))
"""


def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise AssertionError("uv is required to build and install the cugeo-geometry wheel")
    return uv


def _require_cargo() -> None:
    if shutil.which("cargo", path=_environment().get("PATH")) is None:
        raise AssertionError("cargo is required to build the cugeo-geometry wheel")


def _environment() -> dict[str, str]:
    """The caller's environment without its Python, virtualenv and uv project selection.

    Cargo builds into CARGO_TARGET_DIR, else target/, as an absolute path, so
    the sdist builds reuse it. MATURIN_NO_INSTALL_RUST keeps maturin from
    downloading a toolchain when cargo is missing.
    """
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("CUGEO_PROJ_", "PYTHON", "VIRTUAL_ENV", "UV_PROJECT"))
    }
    env["CARGO_TARGET_DIR"] = str(Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target").resolve())
    env["MATURIN_NO_INSTALL_RUST"] = "1"
    return env


def _run(command: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, env=_environment(), capture_output=True, text=True, **kwargs)
    if result.returncode != 0:
        raise AssertionError(
            f"{' '.join(command)} exited {result.returncode}\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
        )
    return result


def _python() -> str:
    """An interpreter that meets cugeo-proj's requires-python: the running one,
    else an installed uv-managed one, else the floor version, installed by uv."""
    requirement = re.search(
        r'^requires-python = ">=(\d+)\.(\d+)"$', (PROJ_ROOT / "pyproject.toml").read_text(), re.M
    )
    if requirement is None:
        raise AssertionError("cugeo-proj's pyproject.toml has no requires-python of the form >=X.Y")
    floor = tuple(map(int, requirement.groups()))
    if sys.version_info >= floor:
        return sys.executable
    version = ".".join(map(str, floor))
    find = [_uv(), "python", "find", "--managed-python", f">={version}"]
    found = subprocess.run(find, env=_environment(), capture_output=True, text=True)
    if found.returncode != 0:
        _run([_uv(), "python", "install", "--managed-python", version])
        found = _run(find)
    return found.stdout.strip()


def _copy_tracked(source: Path, destination: Path) -> Path:
    """Copy the files git tracks or would track under `source`, without ignored build state."""
    listed = _run(["git", "-C", str(source), "ls-files", "-z", "--cached", "--others", "--exclude-standard"])
    for name in filter(None, listed.stdout.split("\0")):
        if (source / name).is_file():
            (destination / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / name, destination / name)
    return destination


def _build(source: Path, out: Path, stem: str, python: str) -> tuple[Path, Path]:
    """The sdist of `source`, then the wheel built from it, so no build state of the checkout leaks in."""
    _run([_uv(), "build", "--python", python, "--out-dir", str(out), str(source)])
    sdists = sorted(out.glob(f"{stem}-*.tar.gz"))
    wheels = sorted(out.glob(f"{stem}-*.whl"))
    if len(sdists) != 1 or len(wheels) != 1:
        raise AssertionError(f"{source}: expected one sdist and one wheel, got {sdists + wheels}")
    return sdists[0], wheels[0]


def _install(wheels: list[Path], directory: Path, python: str, wheelhouse: Path, *probe_imports: str) -> tuple[dict, Path]:
    """Install `wheels` into a new venv of `python` in `directory`, run the probe there and return
    its report and the venv's purelib directory."""
    venv = directory / "venv"
    _run([_uv(), "venv", "--python", python, str(venv)])
    python = venv / "bin" / "python"
    _run([_uv(), "pip", "install", "--python", str(python), "--find-links", str(wheelhouse), *map(str, wheels)])
    probe = _run([str(python), "-I", "-c", _PROBE, *probe_imports], cwd=directory)
    site = _run([str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"])
    return json.loads(probe.stdout), Path(site.stdout.strip())


class NamespacePackage(unittest.TestCase):
    """The source tree, sdist and wheel ship cugeo/geometry/ and no cugeo/__init__.py, the sdist and
    wheel carry the library's LICENSE and NOTICE, and the wheel installs beside cugeo-proj's with both
    packages importable."""

    @classmethod
    def setUpClass(cls):
        _require_cargo()
        cls._directory = tempfile.TemporaryDirectory(prefix="cugeo-namespace-")
        out = Path(cls._directory.name)
        cls.python = _python()
        cls.sdist, cls.wheel = _build(ROOT, out / "geometry", "cugeo_geometry", cls.python)
        proj = _copy_tracked(PROJ_ROOT, out / "proj-source")
        cls.proj_sdist, cls.proj_wheel = _build(proj, out / "proj", "cugeo_proj", cls.python)

    @classmethod
    def tearDownClass(cls):
        cls._directory.cleanup()

    def test_source_tree_has_no_cugeo_init(self):
        self.assertFalse((ROOT / "python" / "cugeo" / "__init__.py").exists())
        self.assertTrue((ROOT / "python" / "cugeo" / "geometry" / "__init__.py").is_file())

    def test_sdist_ships_no_cugeo_init(self):
        prefix = self.sdist.name.removesuffix(".tar.gz")
        with tarfile.open(self.sdist) as archive:
            members = set(archive.getnames())
        self.assertFalse(f"{prefix}/python/cugeo/__init__.py" in members, "the sdist ships python/cugeo/__init__.py")
        self.assertTrue(f"{prefix}/python/cugeo/geometry/__init__.py" in members)

    def test_wheel_ships_cugeo_geometry_without_cugeo_init(self):
        with zipfile.ZipFile(self.wheel) as archive:
            members = set(archive.namelist())
        self.assertNotIn("cugeo/__init__.py", members)
        self.assertIn("cugeo/geometry/__init__.py", members)
        self.assertTrue(any(name.startswith("cugeo/geometry/_rust.") for name in members), sorted(members))
        top_level = {name.split("/", 1)[0] for name in members if not name.split("/", 1)[0].endswith(".dist-info")}
        self.assertEqual(top_level, {"cugeo"})

    def test_sdist_and_wheel_ship_license_and_notice(self):
        prefix = self.sdist.name.removesuffix(".tar.gz")
        dist_info = f"{prefix}.dist-info/licenses"
        with tarfile.open(self.sdist) as sdist, zipfile.ZipFile(self.wheel) as wheel:
            for name in ("LICENSE", "NOTICE"):
                expected = (ROOT / name).read_bytes()
                member = sdist.extractfile(f"{prefix}/{name}") if f"{prefix}/{name}" in sdist.getnames() else None
                self.assertIsNotNone(member, f"the sdist ships no {name}")
                self.assertEqual(member.read(), expected, f"the sdist's {name} differs from the library's")
                self.assertIn(f"{dist_info}/{name}", wheel.namelist(), f"the wheel ships no {name}")
                self.assertEqual(wheel.read(f"{dist_info}/{name}"), expected, f"the wheel's {name} differs")

    def test_wheel_exposes_supported_extras_without_stock_eager_producer(self):
        with zipfile.ZipFile(self.wheel) as wheel:
            metadata, = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
            message = BytesParser().parsebytes(wheel.read(metadata))
        extras = message.get_all("Provides-Extra", [])
        self.assertNotIn("cudf", extras)
        self.assertIn("geopandas", extras)
        from packaging.requirements import Requirement

        requirements = [Requirement(value) for value in message.get_all("Requires-Dist", [])]
        for requirement in requirements:
            self.assertNotRegex(requirement.name.lower().replace("_", "-"),
                                r"^(?:cudf|pylibcudf|rmm)(?:-cu\d+)?$")

    def test_cugeo_geometry_imports_with_declared_dependencies(self):
        with tempfile.TemporaryDirectory(prefix="cugeo-geometry-deps-") as directory:
            report, site = _install([self.wheel], Path(directory), self.python, self.proj_wheel.parent)
        self.assertIsNone(report["cugeo_file"])
        self.assertEqual([Path(path) for path in report["cugeo_path"]], [site / "cugeo"])
        self.assertEqual(report["namespace_names"], [], "import cugeo exposes nothing of its own")
        self.assertEqual(report["table_path"], "trips.parquet")
        self.assertTrue(report["query_error_is_runtime_error"])
        self.assertEqual(report["distributions"], ["cugeo-geometry", "cugeo-proj"])

    def test_cugeo_geometry_and_cugeo_proj_install_together(self):
        with tempfile.TemporaryDirectory(prefix="cugeo-geometry-proj-") as directory:
            report, site = _install([self.wheel, self.proj_wheel], Path(directory), self.python, self.proj_wheel.parent, "proj", "geometry")
        self.assertIsNone(report["cugeo_file"])
        self.assertEqual([Path(path) for path in report["cugeo_path"]], [site / "cugeo"])
        self.assertEqual(report["namespace_names"], [])
        self.assertEqual(
            {name: Path(path) for name, path in report["modules"].items()},
            {name: site / "cugeo" / name / "__init__.py" for name in ("proj", "geometry")},
        )
        self.assertEqual(report["table_path"], "trips.parquet")
        self.assertEqual(report["distributions"], ["cugeo-geometry", "cugeo-proj"])


if __name__ == "__main__":
    unittest.main()
