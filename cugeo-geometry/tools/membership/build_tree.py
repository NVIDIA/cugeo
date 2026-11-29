# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether a prebuilt native tree is the current build of its configuration (``stale``): CMake would not
regenerate it (``configuration``), cugeo-geometry-cudf's configured source-closure guard accepts its source tree, and
``ninja -n`` of its default build (``all``) and of every build output a test runs or preloads would run nothing.
Paths are relative to the tree's real path.

Velox's always-run Cargo bridge has a reported temporary input-freshness waiver. A scratch-manifest probe
retains archive existence/mtime and other native checks; it does not establish Cargo freshness.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from membership.ctest import cmake_cache
from membership.tables import Suite, Unreadable
from native.native_suite import preloads

# The status prefix a ninja dry run prints before each edge it would run; ninja prints NINJA_STATUS verbatim.
DRY_RUN_STATUS = "cugeo-out-of-date: "
NINJA_UP_TO_DATE = "ninja: no work to do."
EXPLAIN = "ninja explain: "
MISSING_OUTPUT = re.compile(r"output (.+) doesn't exist")
# Some ninja releases explain a phony edge without inputs, such as the `all` of a tree with no default target, as
# dirty while its output is missing; such an edge runs no command, so with no other edge it leaves no work to do.
INPUTLESS_PHONY = re.compile(r"ninja explain: output (.+) of phony edge with no inputs doesn't exist")
# A consumer line of ``ninja -t query``: one output of an edge that takes the queried node as input.
QUERY_CONSUMER = re.compile(r"    \S.*")
# A CMake utility target <dir>/<t> (add_custom_target) is the phony edge `build <dir>/<t>: phony
# <dir>/CMakeFiles/<t> ...`; that first input is the symbolic output of the target's command, never written, so
# ninja runs the command on every build.
UTILITY_EDGE = re.compile(r"build ((?:[^\s:$]+/)?)([^\s:$/]+): phony \1CMakeFiles/\2(?: |$)")
# The glob check of CONFIGURE_DEPENDS: CMakeFiles/VerifyGlobs.cmake touches this stamp when a glob's result
# differs from the one the configuration saw, so the next build regenerates.
GLOB_TOUCH = re.compile(r'file\(TOUCH_NOCREATE "([^"]*/CMakeFiles/cmake\.verify_globs)"\)')


def ninja_program(suite: Suite, tree: Path) -> tuple[str, str]:
    """The ``CMAKE_MAKE_PROGRAM`` and ``CMAKE_COMMAND`` of `tree`. Unreadable unless the cache names the ``Ninja``
    generator, which tools/build_native.sh configures, and both are executable files."""
    cache = cmake_cache(tree / "CMakeCache.txt")
    if cache.get("CMAKE_GENERATOR") != "Ninja":
        raise Unreadable(f"{suite.name}: {tree} was configured for {cache.get('CMAKE_GENERATOR')!r}; the gate "
                         "builds with 'Ninja' (tools/build_native.sh)")
    programs = (cache.get("CMAKE_MAKE_PROGRAM", ""), cache.get("CMAKE_COMMAND", ""))
    for program in programs:
        if not (os.path.isfile(program) and os.access(program, os.X_OK)):
            raise Unreadable(f"{suite.name}: {tree} names no executable ninja and cmake: {programs!r}")
    return programs


def tree_relative(tree: Path, value: str) -> str | None:
    """`value`, a path relative to `tree` or absolute, as a POSIX path relative to the real path of `tree`, both
    resolved through symlinks; None when it lies outside `tree`."""
    base = os.path.realpath(tree)
    path = os.path.realpath(os.path.join(base, value))
    return Path(path).relative_to(base).as_posix() if Path(path).is_relative_to(base) else None


def utility_outputs(tree: Path) -> set[str]:
    """The symbolic outputs of `tree`'s CMake utility targets (``UTILITY_EDGE``), as build.ninja spells them."""
    edges = (UTILITY_EDGE.match(line) for line in (tree / "build.ninja").read_text(errors="replace").splitlines())
    return {f"{edge.group(1)}CMakeFiles/{edge.group(2)}" for edge in edges if edge}


def named_outputs(tree: Path, program: str, tests: list[dict], problems: list[str]) -> list[str]:
    """The build outputs of `tree` that a ``ctest.listing`` test runs, preloads (``native_suite.preloads``) or
    names as an argument, ``ENVIRONMENT`` value or ``KEY=value`` value, each also split on ``:`` and spaces, such
    as an ``EXCLUDE_FROM_ALL`` client or injector; sorted. A problem for a command under `tree` or a preload that
    is no build output of it. Unreadable when ninja fails or lists no output."""
    done = subprocess.run([program, "-t", "targets", "all"], cwd=tree, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise Unreadable(f"ninja -t targets all failed in {tree}: {done.stderr.strip()}")
    outputs = {path for line in done.stdout.splitlines() if (path := tree_relative(tree, line.rsplit(": ", 1)[0]))}
    if not outputs:
        raise Unreadable(f"ninja -t targets all lists no output in {tree}")
    named = set()
    for test in tests:
        command, environment = test.get("command", []), test["properties"].get("ENVIRONMENT", [])
        if command and os.path.isabs(command[0]) and tree_relative(tree, command[0]) not in (None, *outputs):
            problems.append(f"{test['name']}: runs {command[0]}, which is no build output of {tree}")
        for element in preloads([*command, *environment]):
            if not os.path.isabs(element) or tree_relative(tree, element) not in outputs:
                problems.append(f"{test['name']}: preloads {element}, which is no build output of {tree}")
        values = [*command, *environment]
        values += [value.split("=", 1)[-1] for value in values]
        parts = {part for value in values for part in (value, *re.split(r"[: ]", value)) if part}
        named |= {path for part in parts if os.path.isabs(part) and (path := tree_relative(tree, part)) in outputs}
    return sorted(named)


def configuration(tree: Path, program: str, cmake: str) -> list[str]:
    """Why CMake would regenerate `tree` on its next build: an input of build.ninja's regeneration edge
    (``ninja -t query build.ninja``) that is missing or newer than build.ninja, or a ``CONFIGURE_DEPENDS`` glob
    whose result changed, which CMakeFiles/VerifyGlobs.cmake finds when run with its stamp replaced by a scratch
    file. Unreadable when ninja names no input or the glob check fails or touches no stamp it can replace."""
    done = subprocess.run([program, "-t", "query", "build.ninja"], cwd=tree, capture_output=True, text=True,
                          check=False)
    lines = done.stdout.splitlines()
    if done.returncode != 0 or "  input: RERUN_CMAKE" not in lines:
        raise Unreadable(f"ninja -t query build.ninja in {tree} names no CMake regeneration edge: "
                         f"{(done.stdout + done.stderr).strip()[:300]}")
    start = lines.index("  input: RERUN_CMAKE") + 1
    inputs = []
    for line in lines[start:]:
        if not line.startswith("    "):
            break
        inputs.append(line.strip().removeprefix("|| ").removeprefix("| "))
    if not inputs:
        raise Unreadable(f"ninja -t query build.ninja in {tree} lists no input of the CMake regeneration edge")
    reasons = []
    manifest = (tree / "build.ninja").stat().st_mtime_ns
    for value in inputs:
        path = tree / value
        if not path.exists():
            reasons.append(f"build.ninja input {value} is missing; CMake would regenerate")
        elif path.stat().st_mtime_ns > manifest:
            reasons.append(f"build.ninja is older than its input {value}; CMake would regenerate")
    verify = tree / "CMakeFiles/VerifyGlobs.cmake"
    if verify.is_file():
        reasons += globs_changed(verify, cmake)
    return reasons


def globs_changed(verify: Path, cmake: str) -> list[str]:
    """A reason when CMakeFiles/VerifyGlobs.cmake finds a ``CONFIGURE_DEPENDS`` glob whose result changed, run on a
    copy whose stamp is a scratch file, so the tree is not written."""
    text = verify.read_text(errors="replace")
    with tempfile.TemporaryDirectory() as scratch:
        stamp = Path(scratch) / "stamp"
        stamp.touch()
        os.utime(stamp, ns=(0, 0))
        copy, count = GLOB_TOUCH.subn(f'file(TOUCH_NOCREATE "{stamp}")', text)
        if count == 0:
            raise Unreadable(f"{verify}: names no cmake.verify_globs stamp to replace")
        script = Path(scratch) / "VerifyGlobs.cmake"
        script.write_text(copy)
        done = subprocess.run([cmake, "-P", str(script)], capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise Unreadable(f"cmake -P of a copy of {verify} failed: {done.stderr.strip()[:300]}")
        changed = stamp.stat().st_mtime_ns != 0
    return [f"a CONFIGURE_DEPENDS glob of {verify.parent.parent} changed; CMake would regenerate"] if changed else []


def source_closure_changed(tree: Path, cmake: str) -> list[str]:
    """A reason when a configured source-closure guard rejects the current included source tree or identity pins.
    Unreadable when a tree configured with the source-closure helper has no guard."""
    source = cmake_cache(tree / "CMakeCache.txt").get("CMAKE_HOME_DIRECTORY", "")
    if not (Path(source) / "cmake/SourceClosureIdentity.cmake").is_file():
        return []
    guard = tree / "VerifySourceClosure.cmake"
    if not guard.is_file():
        raise Unreadable(f"cugeo-geometry-cudf: {tree} has no configured source-closure guard")
    done = subprocess.run([cmake, "-P", str(guard)], capture_output=True, text=True, check=False)
    if done.returncode:
        detail = (done.stderr or done.stdout).strip()[:1000] or f"cmake exited {done.returncode}"
        return [f"cugeo-geometry-cudf source closure of {tree} changed or was refused: {detail}"]
    return []


def inputless_phony(program: str, manifest: Path, tree: Path, outputs: list[str], named: list[str]) -> bool:
    """Whether each of `outputs` is the output of a phony edge with no input in `manifest`, the build.ninja of
    `tree` (``ninja -t query``), and none is a path of `named`, so none is a file a build or a test needs. False
    when the query fails, writes to stderr, or prints anything but that edge and its consumers' outputs."""
    for output in outputs:
        done = subprocess.run([program, "-f", str(manifest), "-t", "query", output], cwd=tree, capture_output=True,
                              text=True, check=False)
        lines = done.stdout.splitlines()
        if (done.returncode != 0 or done.stderr or lines[:3] != [f"{output}:", "  input: phony", "  outputs:"]
                or not all(QUERY_CONSUMER.fullmatch(line) for line in lines[3:])
                or tree_relative(tree, output) in named):
            return False
    return True


def waive_velox_cargo(suite: Suite, tree: Path, manifest: Path) -> None:
    """Waive only the known inputless Cargo edge's always-run scheduling in the scratch manifest.

    Remove this exception when Cargo-authoritative freshness and consuming-build invalidation are verified.
    The supported build remains unchanged and still runs Cargo; its input freshness is not proved here.
    """
    if suite.name != "ctest-cugeo-geometry-velox":
        return
    symbolic = "cugeo-geometry-execution-c/CMakeFiles/cugeo_geometry_execution_c_cargo"
    text = manifest.read_text()
    for profile in ("release", "debug"):
        archive = f"cugeo-geometry-execution-c/cargo/{profile}/libcugeo_geometry_execution_c.a"
        edge = (f"build {symbolic} {archive} | ${{cmake_ninja_workdir}}{symbolic} "
                f"${{cmake_ninja_workdir}}{archive}: CUSTOM_COMMAND\n")
        if text.count(edge) != 1 or not (tree / archive).is_file():
            continue
        replacement = f"build {archive} | ${{cmake_ninja_workdir}}{archive}: CUSTOM_COMMAND\n"
        text = text.replace(edge, replacement)
        text += f"\nbuild {symbolic} | ${{cmake_ninja_workdir}}{symbolic}: phony {archive}\n"
        manifest.write_text(text)
        print(f"WAIVED {suite.name}: Cargo input freshness and propagated always-run dirtiness for "
              f"{tree / archive}; archive existence/mtime and unrelated native checks remain enforced")
        return


def stale(suite: Suite, tree: Path, tests: list[dict]) -> list[str]:
    """Why `tree` is not the current build of its configuration: ``configuration``, the problems of
    ``named_outputs``, cugeo-geometry-cudf's configured source-closure guard, and ``ninja would still run: <reason>`` for
    each ``-d explain`` line of ``ninja -n`` of ``all`` and of the ``named_outputs`` of `tests`, without the missing
    symbolic output of a CMake utility target (``utility_outputs``), which runs on every build. Empty when `tree`
    holds each output as its last build left it, subject to the reported ``waive_velox_cargo`` exception.
    Unreadable when `tree` is not a Ninja tree (``ninja_program``),
    ninja fails, or its output is neither edges with their reasons nor the up-to-date line, alone or beside only
    ``INPUTLESS_PHONY`` lines whose edges ``inputless_phony`` confirms."""
    program, cmake = ninja_program(suite, tree)
    reasons = configuration(tree, program, cmake)
    reasons += source_closure_changed(tree, cmake)
    named = named_outputs(tree, program, tests, reasons)
    with tempfile.TemporaryDirectory() as scratch:
        # A dry run of build.ninja itself first replays CMake's glob verification edge, which is always dirty,
        # and stops at the manifest it would regenerate; a copy is a manifest that no edge rebuilds, so the dry
        # run reaches the build edges. `configuration` checks the regeneration edge instead. Includes and the
        # build log resolve against the working directory, `tree`, as before.
        manifest = Path(scratch) / "build.ninja"
        try:
            shutil.copyfile(tree / "build.ninja", manifest)
        except OSError as error:
            raise Unreadable(f"{suite.name}: {tree} has no readable build.ninja: {error!r}") from error
        waive_velox_cargo(suite, tree, manifest)
        done = subprocess.run([program, "-f", str(manifest), "-n", "-d", "explain", "all", *named], cwd=tree,
                              env={**os.environ, "NINJA_STATUS": DRY_RUN_STATUS}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, check=False)
        lines = done.stdout.splitlines()
        edges = [line for line in lines if line.startswith(DRY_RUN_STATUS)]
        phony = [match.group(1) for line in lines if (match := INPUTLESS_PHONY.fullmatch(line))]
        rest = [line for line in lines if not INPUTLESS_PHONY.fullmatch(line)]
        if phony and rest == [NINJA_UP_TO_DATE] and inputless_phony(program, manifest, tree, phony, named):
            lines = rest
    explained = [line.removeprefix(EXPLAIN) for line in lines if line.startswith(EXPLAIN)]
    if done.returncode != 0 or (not edges and lines != [NINJA_UP_TO_DATE]) or (edges and not explained):
        raise Unreadable(f"{suite.name}: unrecognized ninja -n in {tree} (exit {done.returncode}): "
                         f"{done.stdout.strip()[:400]}")
    utilities = utility_outputs(tree)
    return reasons + [f"ninja would still run: {reason}" for reason in explained
                      if not ((missing := MISSING_OUTPUT.fullmatch(reason)) and missing.group(1) in utilities)]
