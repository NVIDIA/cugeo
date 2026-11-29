#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The derived scope map of the merge gate (the root tools/gate_scope.py): the components each tracked file of
cugeo-geometry feeds, from the build graphs of one native build, and the gate suites each component selects.

    python3 tools/gate_scope_map.py BUILD OUT   # write the map of the native build under BUILD to OUT

BUILD is build_native.sh's prefix after its default steps with --tests, which ask CMake's file API for the
codemodel and the configure inputs of each tree; the checkout is the one this tool is in, the one BUILD was built
from. A file belongs to a component when a graph
records that the component reads it:
- each CMake tree of a ctest suite of membership/tables.py but UNDERIVED (component: the base name of the suite's
  source directory): the sources of every target (file API codemodel v2), every configure input and every path a
  CONFIGURE_DEPENDS glob matched (cmakeFiles v1.1, which holds the files the trees hash into their identities), the
  headers of every object (ninja's deps log, from the compilers' depfiles), and every file a test's command or
  properties (`ctest --show-only=json-v1`) or a target's compile definition names;
- RUST: every file under the directory of a workspace member (`cargo metadata --no-deps`);
- each unittest suite of membership/tables.py (component: the suite): the module of each test its sources
  define (membership/sources.py).
A directory a test, a compile definition or a unittest suite's start directory names, and the source directory of
each ctest suite, add their component to the files under it that a graph claims, and claim no other file; a test
that names the workspace root runs cargo there, so RUST feeds the test's component instead. A file no graph
claims is not in the map, and gate_scope.py gives it every suite; so is a file under NEVER, the membership
tables, which test-membership reads for every suite, and this generator.

A component selects ALWAYS, the suites that READERS gives it and the ctest suites of its source directory, and the
suites of every component it feeds: those FEEDS declares, which no graph records; cugeo-geometry-cuda feeds each tree
whose depfiles or configure inputs read its installed SDK under BUILD, and RUST each tree whose tests name the
workspace root.

The map is {"components": {component: [suites]}, "paths": {path: [components]}}, paths relative to the repository
root. Exit status: 0; 2 on bad usage or a build, graph or test source it cannot read, writing no map.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from membership.sources import unittest_tests  # noqa: E402
from membership.tables import Unreadable as SourceUnreadable, suites as membership_suites  # noqa: E402

GEO = TOOLS.parent
REPO = GEO.parent
RUST = "rust"
END_TO_END = "end-to-end"
SDK = "cugeo-geometry-cuda"
CUDF = "cugeo-geometry-cudf"
VELOX = "cugeo-geometry-velox"
SDK_INSTALL = "cugeo-geometry-cuda-sdk"
UNDERIVED = ("ctest-cugeo-geometry-velox",)
NATIVE_COMPONENTS = {"backends/cuda": SDK, "backends/cudf": CUDF, "backends/velox": VELOX}
NEVER = ("cugeo-geometry/tests/membership/", "cugeo-geometry/tools/gate_scope_map.py")
ALWAYS = ("python-qualification", "python-documentation", "test-membership")
READERS = {
    SDK: ("test-membership-preflight",),
    "cudf-interop": ("test-membership-preflight",),
    CUDF: ("test-membership-preflight",),
    VELOX: ("test-membership-preflight",),
    RUST: ("cargo-fmt", "cargo-clippy", "cargo-test", "cargo-build-no-default", "build-native-parity",
           "build-live-tests"),
    END_TO_END: ("live-tests", "python-api", "python-workflows", "tier2-references", "tier2-run",
                 "tier2-generic", "tier2"),
}
# The Rust bindings test the SDK headers, and the cases crate compiles backend sources.
# cugeo-geometry-query and the Python extension load the backend and use the Rust workspace.
# cugeo-geometry-velox links the SDK and compiles common/, cudf-interop and cugeo-geometry-execution-c.
# The workflow modules import helpers of tests/test_cugeo.py, python-api's module.
FEEDS = {SDK: (VELOX, RUST), "cudf-interop": (VELOX,), CUDF: (RUST, END_TO_END, VELOX),
         RUST: (END_TO_END, VELOX), "python-api": ("python-workflows",)}
PATH_TOKEN = re.compile(r"[^\s;=,\"'<>()]+")


class Unreadable(Exception):
    """A build, graph or test source the generator cannot read: exit 2."""


def tracked() -> set[str]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z", "--", "cugeo-geometry"], capture_output=True,
                         check=True)
    return {path for path in os.fsdecode(out.stdout).split("\0") if path and not path.startswith(NEVER)}


def absolute(path: str, base: Path) -> str:
    return os.path.normpath(base / path)


def relative(path: str) -> str | None:
    """The absolute `path` relative to the repository; None outside it."""
    for candidate in (Path(path), Path(path).resolve()):
        if candidate.is_relative_to(REPO):
            return candidate.relative_to(REPO).as_posix()
    return None


def strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [text for item in value for text in strings(item)] if isinstance(value, list) else []


def named_paths(texts: list[str]) -> set[str]:
    """The absolute paths in `texts`, normalized."""
    return {os.path.normpath(token) for text in texts for token in PATH_TOKEN.findall(text) if token.startswith("/")}


def reply(tree: Path, kind: str) -> dict:
    replies = tree / ".cmake/api/v1/reply"
    indexes = sorted(replies.glob("index-*.json"))
    if not indexes:
        raise Unreadable(f"{tree}: no CMake file API reply; configure it with tools/build_native.sh")
    entry = json.loads(indexes[-1].read_text())["reply"].get(kind)
    if not entry or "jsonFile" not in entry:
        raise Unreadable(f"{tree}: the file API reply holds no {kind}; configure it with tools/build_native.sh")
    return json.loads((replies / entry["jsonFile"]).read_text())


def tree_reads(tree: Path, deps: str, tests: dict) -> tuple[set[str], set[str]]:
    """The absolute paths a CMake tree reads to build (sources, configure inputs, glob matches, depfile headers) and
    the absolute paths its tests and compile definitions name, from the file API reply under `tree`, `ninja -t deps`
    output `deps` and `ctest --show-only=json-v1` output `tests`."""
    codemodel = reply(tree, "codemodel-v2")
    source = Path(codemodel["paths"]["source"])
    replies = tree / ".cmake/api/v1/reply"
    reads, named = set(), named_paths(strings(tests))
    for target in codemodel["configurations"][0]["targets"]:
        detail = json.loads((replies / target["jsonFile"]).read_text())
        reads |= {absolute(item["path"], source) for item in detail.get("sources", ())}
        named |= named_paths([define["define"] for group in detail.get("compileGroups", ())
                              for define in group.get("defines", ())])
    files = reply(tree, "cmakeFiles-v1")
    reads |= {absolute(item["path"], source) for item in files["inputs"]}
    reads |= {absolute(path, source) for glob in files.get("globsDependent", ()) for path in glob["paths"]}
    reads |= {absolute(line.strip(), tree) for line in deps.splitlines() if line.startswith("    ")}
    return reads, named


def tool(build: Path, name: str, *args: str) -> str:
    done = subprocess.run([str(build / "env/bin" / name), *args], capture_output=True, text=True)
    if done.returncode:
        raise Unreadable(f"{name} {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout


def cargo_metadata() -> dict:
    done = subprocess.run(["cargo", "metadata", "--format-version", "1", "--no-deps", "--offline", "--locked"],
                          cwd=GEO, capture_output=True, text=True)
    if done.returncode:
        raise Unreadable(f"cargo metadata: {done.stderr.strip()}")
    return json.loads(done.stdout)


def test_modules(suite, files: set[str]) -> set[str]:
    """The tracked module file of each test the unittest suite's sources define."""
    argv = list(suite.argv)
    top = argv[argv.index("-t") + 1] if "-t" in argv else argv[argv.index("-s") + 1] if "-s" in argv else ""
    found = set()
    for test in unittest_tests(GEO, suite):
        parts = test.split(".")
        modules = (Path("cugeo-geometry", top, *parts[:k]).as_posix() + ".py" for k in range(len(parts) - 1, 0, -1))
        module = next((path for path in modules if path in files), None)
        if module is None:
            raise Unreadable(f"{suite.name}: no tracked module defines {parts}")
        found.add(module)
    return found


def generate(build: Path) -> dict:
    """The map the native build under `build` and the checkout give (module docstring)."""
    files = tracked()
    claims: dict[str, set[str]] = {}
    widen: list[tuple[str, str]] = []
    feeds = {name: set(fed) for name, fed in FEEDS.items()}
    own: dict[str, set[str]] = {}
    workspace = cargo_metadata()
    root = relative(workspace["workspace_root"])
    for suite in membership_suites().values():
        if suite.kind == "ctest":
            component = NATIVE_COMPONENTS.get(suite.source, Path(suite.source).name)
            own.setdefault(component, set()).add(suite.name)
            widen.append((f"cugeo-geometry/{suite.source}", component))
            if not suite.prebuilt or suite.name in UNDERIVED:
                continue
            tree = build / suite.tree
            reads, named = tree_reads(tree, tool(build, "ninja", "-C", str(tree), "-t", "deps"),
                                      json.loads(tool(build, "ctest", "--test-dir", str(tree),
                                                      "--show-only=json-v1")))
            installed = f"{build / SDK_INSTALL}/"
            if component != SDK and any(path.startswith(installed) for path in reads):
                feeds.setdefault(SDK, set()).add(component)
            reads, named = {relative(path) for path in reads}, {relative(path) for path in named} - {None}
            if root in named:
                feeds[RUST].add(component)
                named.discard(root)
            for path in (reads | named) & files:
                claims.setdefault(path, set()).add(component)
            widen += [(path, component) for path in named - files]
        elif suite.kind == "unittest":
            own.setdefault(suite.name, set()).add(suite.name)
            for path in test_modules(suite, files):
                claims.setdefault(path, set()).add(suite.name)
            if "-s" in suite.argv:
                widen.append((f"cugeo-geometry/{suite.argv[suite.argv.index('-s') + 1]}", suite.name))
    for package in workspace["packages"]:
        under = relative(str(Path(package["manifest_path"]).parent))
        for path in files:
            if path.startswith(under + "/"):
                claims.setdefault(path, set()).add(RUST)
    for under, component in widen:
        for path in claims:
            if path == under or path.startswith(under.rstrip("/") + "/"):
                claims[path].add(component)

    def selected(component: str, seen: frozenset = frozenset()) -> set[str]:
        found = set(ALWAYS) | set(READERS.get(component, ())) | own.get(component, set())
        for fed in feeds.get(component, ()):
            if fed not in seen:
                found |= selected(fed, seen | {component})
        return found

    components = {name for named in claims.values() for name in named}
    return {"components": {name: sorted(selected(name)) for name in sorted(components)},
            "paths": {path: sorted(claims[path]) for path in sorted(claims)}}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        return 2
    try:
        found = generate(Path(argv[0]).resolve())
    except (Unreadable, SourceUnreadable, OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"gate_scope_map.py: {error}", file=sys.stderr)
        return 2
    Path(argv[1]).write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")
    print(f"wrote {argv[1]}: {len(found['paths'])} paths, {len(found['components'])} components")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
