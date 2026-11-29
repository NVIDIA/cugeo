#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Checkout-built cugeo-proj for source builds and installs of cugeo-raster and cugeo-geometry.

Both libraries declare cugeo-proj by distribution name, so a pip invocation that
builds or installs them can resolve that name from a package index. The supported
source workflow builds cugeo-proj from this checkout into the target environment
first, then builds the dependent project in the same environment without build
isolation, dependency lookup or an index. After provisioning the ordinary
requirements of both projects into the environment:

    uv pip install --python PYTHON --no-deps --no-index --no-build-isolation ./cugeo-proj
    uv run tools/proj_install.py install PYTHON ./cugeo-raster

``install PYTHON TARGET`` runs ``check`` and only then
``uv pip install --python PYTHON --no-deps --no-index --no-build-isolation TARGET``;
it builds nothing when the check fails.

``check PYTHON`` exits 0 and prints one JSON object (distribution version, origin
URL, selected native library and its SHA-256) only when the environment of PYTHON
holds a ``cugeo-proj`` distribution installed from this checkout's ``cugeo-proj``
directory and ``cugeo.proj.native_library_path()`` selects a payload that
distribution's ``RECORD`` lists with a matching hash (the loader's installed-payload
validation). ``CUGEO_PROJ_LIBRARY`` naming any other file fails. Any other state,
including no ``cugeo-proj`` and one from an index, exits 1 with the reason on stderr.

``qualify {raster,geometry}`` runs the workflow in fresh virtual environments
under a temporary directory. Ordinary requirements of the project and of cugeo-proj
come from the configured uv index (``UV_OFFLINE=1`` restricts them to the uv
cache). The project-present run builds cugeo-proj, checks it, builds the project,
imports it from outside the checkout, requires the same library before and
after the project build and requires ``check`` to refuse an unrecorded library
copied into the environment. The project-absent run omits cugeo-proj and requires
``install`` to fail while a local index that logs requests receives none and the
environment gains neither ``cugeo-proj`` nor the project. It prints one JSON report.
``--python`` selects the interpreter (default 3.12). It ignores ``CUGEO_PROJ_LIBRARY`` and
``CUGEO_GEOMETRY_CUDF_LIBRARY`` of its caller, which select a payload the fresh environments do not
record. Exit 0 means every assertion held.
"""

from __future__ import annotations

import argparse
import contextlib
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = "cugeo-proj"
PROJECTS = {"raster": "cugeo-raster", "geometry": "cugeo-geometry"}
LOADER_OVERRIDES = ("CUGEO_PROJ_LIBRARY", "CUGEO_GEOMETRY_CUDF_LIBRARY")

_PROBE = r"""
import hashlib, json, sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

expected_url = sys.argv[1]
try:
    dist = distribution("cugeo-proj")
except PackageNotFoundError:
    sys.exit("cugeo-proj is not installed")
origin = json.loads(dist.read_text("direct_url.json") or "{}")
if origin.get("url") != expected_url:
    sys.exit(f"cugeo-proj origin {origin.get('url')!r} is not the checkout {expected_url!r}")
import cugeo.proj
from cugeo.proj import _native
library = Path(cugeo.proj.native_library_path()).resolve()
_native._validate_installed_payload(library)
print(json.dumps({"version": dist.version, "origin": origin["url"], "library": str(library),
                  "sha256": hashlib.sha256(library.read_bytes()).hexdigest()}))
"""

def proj_url() -> str:
    return (ROOT / PROJ).as_uri()


def check(python: str) -> dict:
    """Return the checkout-built cugeo-proj facts of ``python``'s environment; SystemExit otherwise."""
    result = subprocess.run([python, "-I", "-c", _PROBE, proj_url()], capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"checkout-built {PROJ} is not installed: {result.stderr.strip() or result.stdout.strip()}")
    return json.loads(result.stdout)


def install_command(python: str, target: str) -> list[str]:
    """The supported install of ``target`` (a project directory) into ``python``'s environment."""
    return ["uv", "pip", "install", "--python", python, "--no-deps", "--no-index", "--no-build-isolation", target]


def install(python: str, target: str) -> int:
    """Install ``target`` into ``python``'s environment after ``check`` passes; return uv's exit status."""
    check(python)
    return subprocess.run(install_command(python, target)).returncode


def ordinary_requirements(project: str) -> list[str]:
    """Build and runtime requirements of the project and cugeo-proj, without cugeo-proj itself."""
    requirements: list[str] = []
    for directory in (ROOT / PROJ, ROOT / PROJECTS[project]):
        metadata = tomllib.loads((directory / "pyproject.toml").read_text(encoding="utf-8"))
        requirements += metadata["build-system"]["requires"] + metadata["project"].get("dependencies", [])
    return sorted({r for r in requirements if re.split(r"[<>=!~\[; ]", r, maxsplit=1)[0].replace("_", "-") != PROJ})


class _RecordingIndex(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.server.requests.append(self.path)
        self.send_error(404)

    def log_message(self, *_: object) -> None:
        pass


@contextlib.contextmanager
def recording_index():
    """A local package index on 127.0.0.1 that answers 404 and records every request path."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RecordingIndex)
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/simple", server.requests
    finally:
        server.shutdown()
        server.server_close()


def self_command(*arguments: str) -> list[str]:
    return [sys.executable, str(Path(__file__).resolve()), *arguments]


def run(command: list[str], **keywords) -> subprocess.CompletedProcess:
    return subprocess.run(command, capture_output=True, text=True, **keywords)


def require(result: subprocess.CompletedProcess, what: str) -> str:
    assert result.returncode == 0, f"{what} failed:\n{result.stdout}{result.stderr}"
    return result.stdout


def prepare(directory: Path, name: str, project: str, interpreter: str) -> str:
    """Create a fresh environment holding only the ordinary requirements; return its interpreter."""
    environment = directory / name
    require(run(["uv", "venv", "--python", interpreter, str(environment)]), f"uv venv {name}")
    python = str(environment / "bin/python")
    require(run(["uv", "pip", "install", "--python", python, *ordinary_requirements(project)]),
            f"ordinary requirements of {project}")
    return python


def qualify(project: str, interpreter: str) -> dict:
    target = str(ROOT / PROJECTS[project])
    module = f"cugeo.{project}"
    report: dict = {"project": PROJECTS[project], "proj_checkout": proj_url()}
    for override in LOADER_OVERRIDES:
        os.environ.pop(override, None)
    with tempfile.TemporaryDirectory(prefix="cugeo-proj-install-") as temporary:
        directory = Path(temporary).resolve()

        present = prepare(directory, "present", project, interpreter)
        require(run(install_command(present, str(ROOT / PROJ))), "build and install cugeo-proj from the checkout")
        proj = check(present)
        require(run(self_command("install", present, target)), f"build and install {PROJECTS[project]}")
        after = check(present)
        assert after == proj, f"cugeo-proj changed during the {project} build: {proj} -> {after}"
        unrecorded = Path(proj["library"]).with_name("unrecorded.so")
        shutil.copy2(proj["library"], unrecorded)
        refused = run(self_command("check", present), env=dict(os.environ, CUGEO_PROJ_LIBRARY=str(unrecorded)))
        assert refused.returncode != 0, "check accepted a library the cugeo-proj RECORD does not list"
        require(run([present, "-I", "-c", f"import {module}"], cwd=directory), f"import {module}")
        report["present"] = proj

        absent = prepare(directory, "absent", project, interpreter)
        with recording_index() as (index, requests):
            environment = dict(os.environ, UV_DEFAULT_INDEX=index)
            installed = run(self_command("install", absent, target), env=environment)
            assert installed.returncode != 0, f"{project} installed without cugeo-proj:\n{installed.stdout}{installed.stderr}"
            listing = require(run(["uv", "pip", "freeze", "--python", absent]), "uv pip freeze").replace("_", "-")
            assert PROJ not in listing and PROJECTS[project] not in listing, listing
            assert not requests, f"index requests with {PROJ} absent: {requests}"
        report["absent"] = {"install_error": installed.stderr.strip(), "install_exit": installed.returncode,
                            "index_requests": 0}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="verify checkout-built cugeo-proj in an environment").add_argument("python")
    installer = commands.add_parser("install", help="check, then install a project without dependency lookup")
    installer.add_argument("python")
    installer.add_argument("target", help="project directory, optionally with extras, as uv pip install accepts it")
    qualifier = commands.add_parser("qualify", help="clean-environment source-build check")
    qualifier.add_argument("project", choices=sorted(PROJECTS))
    qualifier.add_argument("--python", default="3.12", help="interpreter or version for the new environments")
    arguments = parser.parse_args()
    if arguments.command == "check":
        print(json.dumps(check(arguments.python), sort_keys=True))
    elif arguments.command == "install":
        return install(arguments.python, arguments.target)
    else:
        print(json.dumps(qualify(arguments.project, arguments.python), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
