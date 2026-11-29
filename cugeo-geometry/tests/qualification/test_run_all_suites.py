# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/run_all_suites.sh with command shims, real isolated bootstrap uv, and temporary GPU locks."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import tomllib
import unittest
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/run_all_suites.sh"
GPU_RUN = ROOT / "tools/gpu_run"
CASES = ROOT / "crates/cases"
JOB_MARGIN = 1800  # the job's time left after tier2-references for the tier-2 grade, give_back and the log upload
HANG_BOUND_SECONDS = 180  # bounds a hang in a polled wait; never an expected duration
sys.path.insert(0, str(ROOT / "tools"))
from project_root import checkout_prefix  # noqa: E402
SWITCH_RULE = "crates/cases/AGENTS.md, rule 'Every switch is listed'"
# Each lint suppression cugeo-geometry-cases may carry: (file, attribute, the item it precedes).
SUPPRESSIONS = [("src/lib.rs", "#[allow(clippy::disallowed_macros)]", "pub const MANIFEST_DIR: &str ="),
                ("src/lib.rs", "#[allow(clippy::disallowed_methods)]", "pub fn switch(")]
# The lints and lint groups whose allow silences the refusals in crates/cases/clippy.toml.
COVERING_LINTS = {"clippy::disallowed_methods", "clippy::disallowed_macros", "clippy::all", "clippy::style",
                  "warnings"}


def switch_list() -> str:
    """The body of `cugeo_geometry_cases::SWITCHES`; empty when the list is missing."""
    found = re.search(r"pub const SWITCHES: &\[&str\] = &\[(.*?)\];", (CASES / "src/lib.rs").read_text(), re.S)
    return found.group(1) if found else ""


def registered_switches() -> set[str]:
    """The string literals of `cugeo_geometry_cases::SWITCHES`, every environment variable cugeo-geometry-cases reads at run
    time; SpatialCasesSwitchTests fails when the list holds anything else."""
    return set(re.findall(r'"([^"\\]*)"', switch_list()))


def lint_allows(lints: dict) -> list[str]:
    """The covering lints a Cargo `[lints]` table sets to allow."""
    allowed = []
    for tool, table in lints.items():
        if tool == "workspace":
            continue
        for name, level in table.items():
            lint = name.replace("-", "_") if tool == "rust" else f"{tool}::{name.replace('-', '_')}"
            if lint in COVERING_LINTS and (level.get("level") if isinstance(level, dict) else level) == "allow":
                allowed.append(lint)
    return allowed


def cargo_configs(root: Path = ROOT) -> list[Path]:
    """Every `.cargo/config` or `.cargo/config.toml` of the repository that cargo reads for the crates under the
    project directory `root`: in each directory from the repository's top level down to `root`, and under `root`
    outside its local state. AssertionError when no git checkout holds `root`."""
    prefix = checkout_prefix(root)
    if prefix is None:
        raise AssertionError(f"{root} is not in a git checkout")
    names = (".cargo/config", ".cargo/config.toml")
    found = [directory / name for directory in reversed(root.parents[:len(Path(prefix).parts)]) for name in names
             if (directory / name).exists()]
    skipped = {".git", ".venv", ".worktrees", ".planning", "build", "target", "benchmark-results", "datasets",
               "scratch", "scratchpad", "node_modules", "__pycache__"}
    for directory, subdirectories, _ in os.walk(root):
        subdirectories[:] = [name for name in subdirectories if name not in skipped]
        found += [Path(directory) / name for name in names if (Path(directory) / name).exists()]
    return found


def pinned_release() -> str:
    found = re.search(r'(?m)^channel = "([^"]+)"$', (ROOT / "rust-toolchain.toml").read_text())
    if found is None:
        raise AssertionError("rust-toolchain.toml has no channel")
    return found.group(1)


# The queries of tools/rust_toolchain.py, which the gate runs before any suite.
TOOLCHAIN_QUERIES = re.compile(r"^cargo (rustc .* -- -vV|(clippy |fmt )?--version)$")


def workspace_members() -> list[Path]:
    """The directories of the workspace members `Cargo.toml` lists."""
    return [ROOT / member for member in tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["members"]]

# A shim logs ordinary calls to SHIM_LOG and bootstrap uv calls to SHIM_BOOTSTRAP_LOG, then applies the first
# rule (exit code, regular expression, output line) whose expression matches "<name> <arguments>". Exit code
# "segv-parent" kills the process that ran the shim with
# SIGSEGV; exit code "hold" logs "<name> holding" and exits 0 once the file named by the output field exists, or 1
# once the process that ran it has ended or, with SHIM_HOLD_BOUND set, that many seconds have passed.
# A bootstrap uv call without a matching rule runs through SHIM_REAL_UV when set, or runs its Python arguments
# with SHIM_PYTHON. Other unmatched calls exit 0 after the special cases below. Cargo's `rustc ... -- -vV`
# prints the -vV of release $SHIM_RUSTC_RELEASE. With SHIM_LOG_ENV set, ordinary calls also log "<name> env"
# with CUDA_VISIBLE_DEVICES (`unset` when unset) and the names of the CUGEO_GPU_* variables they see.
# SHIM_CARGO_OUTPUT supplies Cargo JSON for the cugeo-geometry-query build, and SHIM_EXEC_CUGEO_GEOMETRY_QUERY makes each route execute
# its selected binary. The artifact helper runs through SHIM_PYTHON at the uv boundary. An unmatched ctest call
# writes a JUnit report of one passed test to its --output-junit path.
SHIM = textwrap.dedent("""\
    #!/usr/bin/env bash
    line="$(basename "$0") $*"
    if [[ $(basename "$0") == uv && $1 == run && $2 == --project && $4 == --no-sync && $5 == python ]]; then
      echo "$line" >>"$SHIM_BOOTSTRAP_LOG"
    else
      echo "$line" >>"$SHIM_LOG"
      [ -z "${SHIM_LOG_ENV:-}" ] || echo "$(basename "$0") env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}" \\
        "$(compgen -e | grep '^CUGEO_GPU_' | sort | tr '\\n' ' ')" >>"$SHIM_LOG"
    fi
    [ -z "${CUGEO_TEST_CUGEO_PROJ:-}" ] || echo "projection mode=$CUGEO_TEST_CUGEO_PROJ" \\
      "python=${UV_PYTHON-unset} environment=${UV_PROJECT_ENVIRONMENT-unset} sync=${UV_NO_SYNC-unset}" >>"$SHIM_LOG"
    [[ $line != "uv build "* ]] || echo "build cargo target=${CARGO_TARGET_DIR-unset} wheel dir=${CUGEO_TEST_WHEEL_DIR-unset}" \\
      >>"$SHIM_LOG"
    [[ $line != *" unittest "* ]] || echo "$line wheel dir=${CUGEO_TEST_WHEEL_DIR-unset} cugeo-geometry-query=${CUGEO_GEOMETRY_QUERY-unset}" \\
      >>"$SHIM_LOG"
    if [[ $line == "cargo rustc "*" -- -vV" ]]; then
      printf 'rustc %s (4eb161250 2025-03-15)\\ncommit-hash: %s\\nrelease: %s\\n' "$SHIM_RUSTC_RELEASE" \\
        4eb161250e340c8f48f66e2b929ef4a5bed7c181 "$SHIM_RUSTC_RELEASE"
      exit 0
    fi
    while IFS=$'\\t' read -r code pattern output; do
      [ -n "$code" ] || continue
      if [[ $line =~ $pattern ]]; then
        if [ "$code" = hold ]; then
          echo "$(basename "$0") holding" >>"$SHIM_LOG"
          while [ ! -e "$output" ]; do
            kill -0 "$PPID" 2>/dev/null || exit 1
            [ -z "${SHIM_HOLD_BOUND:-}" ] || [ "$SECONDS" -lt "$SHIM_HOLD_BOUND" ] || exit 1
            sleep 0.02
          done
          exit 0
        fi
        [ -z "$output" ] || echo "$output"
        [ "$code" != segv-parent ] || { kill -SEGV "$PPID"; exit 0; }
        exit "$code"
      fi
    done <"$SHIM_RULES"
    if [[ $1 == run && $2 == --project && $4 == --no-sync && $5 == python ]]; then
      if [ -n "${SHIM_REAL_UV:-}" ]; then exec "$SHIM_REAL_UV" "$@"; fi
      shift 5
      exec "$SHIM_PYTHON" "$@"
    fi
    if [[ $line == "uv run --no-sync python "*"/membership/qualification.py "* ]]; then
      shift 3
      exec "$SHIM_PYTHON" "$@"
    fi
    if [[ $line == "uv run python tools/cargo_artifacts.py executable "* ]]; then
      shift 3
      exec "$SHIM_PYTHON" "$SHIM_HELPER" "$@"
    fi
    if [[ $line == "cargo build --release --locked -p cugeo-geometry-execution --features cudf-request,postgis --bin cugeo-geometry-query --message-format=json-render-diagnostics" ]]; then
      cat "$SHIM_CARGO_OUTPUT"
    fi
    if [[ $line == *"run.py run "* && -n "${SHIM_EXEC_CUGEO_GEOMETRY_QUERY:-}" ]]; then
      echo "$CUGEO_GEOMETRY_QUERY" >>"$SHIM_SX_LOG"
      "$CUGEO_GEOMETRY_QUERY" >>"$SHIM_EXEC_LOG"
    fi
    if [[ $(basename "$0") == ctest ]]; then
      previous=""
      for argument in "$@"; do
        [ "$previous" != --output-junit ] ||
          echo '<testsuite><testcase name="shim" status="run" time="0"></testcase></testsuite>' >"$argument"
        previous=$argument
      done
    fi
    exit 0
    """)


def timeout_seconds(text: str) -> float:
    """coreutils timeout's DURATION `text` in seconds."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", text)
    assert match, f"unrecognized timeout duration {text!r}"
    return float(match[1]) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]


def job_seconds(text: str) -> int:
    """A GitLab job `timeout` of whole hours, minutes and seconds, such as "3h" or "2h 30m", in seconds."""
    assert re.fullmatch(r"(\s*\d+\s*[hms])+\s*", str(text)), f"unrecognized job timeout {text!r}"
    return sum(int(n) * {"h": 3600, "m": 60, "s": 1}[unit] for n, unit in re.findall(r"(\d+)\s*([hms])", text))


def end_group(process: subprocess.Popen, grace: float = 0) -> None:
    """Waits up to `grace` seconds for `process`, the leader of its own process group, then ends what is left of the
    group: SIGTERM, which tools/gpu_run forwards to the group of the command it runs, and SIGKILL 15 s later. A held
    shim also exits once the process that ran it has ended."""
    for sig, wait in ((None, grace), (signal.SIGTERM, 15), (signal.SIGKILL, None)):
        if sig is not None:
            with contextlib.suppress(ProcessLookupError):  # fail-open-ok: an emptied group has no one to signal
                os.killpg(process.pid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):  # fail-open-ok: the next signal ends it
            process.wait(timeout=wait)


class GateVerdictTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)
        shims = self.work / "shims"
        shims.mkdir()
        for name in ("cargo", "ctest", "uv"):
            (shims / name).write_text(SHIM)
            (shims / name).chmod(0o755)
        timeout_shim = shims / "timeout"
        timeout_shim.write_text("#!/usr/bin/env bash\n"
                                "if [[ $* == *raster_host_suite.sh* ]]; then\n"
                                "  echo \"raster-host $*\" >>\"$SHIM_LOG\"\n"
                                "  if [ -n \"${SHIM_RASTER_AWAITS:-}\" ]; then\n"
                                "    for _ in $(seq 1500); do\n"
                                "      grep -q \"^$SHIM_RASTER_AWAITS holding$\" \"$SHIM_LOG\" && break\n"
                                "      sleep 0.02\n"
                                "    done\n"
                                "    touch \"$SHIM_RASTER_RELEASES\"\n"
                                "    grep -q \"^$SHIM_RASTER_AWAITS holding$\" \"$SHIM_LOG\" || exit 1\n"
                                "  fi\n"
                                "  if [ -n \"${SHIM_RASTER_HOLD:-}\" ]; then\n"
                                "    while [ ! -e \"$SHIM_RASTER_HOLD\" ] && [ \"$SECONDS\" -lt 120 ]; do sleep 0.02; done\n"
                                "    echo \"raster-host released\" >>\"$SHIM_LOG\"\n"
                                "  fi\n"
                                "  if [ \"${SHIM_RASTER_EXIT:-0}\" = segv-parent ]; then kill -SEGV \"$PPID\"; exit 0; fi\n"
                                "  exit \"${SHIM_RASTER_EXIT:-0}\"\n"
                                "fi\n"
                                '[ -z "${SHIM_TIMEOUT_LOG:-}" ] || echo "$*" >>"$SHIM_TIMEOUT_LOG"\n'
                                'exec "$REAL_TIMEOUT" "$@"\n')
        timeout_shim.chmod(0o755)
        for name in ("build", "sf1", "logs"):
            (self.work / name).mkdir()
        (self.work / "build/cugeo-geometry-cudf-build").mkdir()
        (self.work / "build/cugeo-geometry-cudf-build/CMakeCache.txt").write_text("CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=OFF\n")
        self.rules = self.work / "rules.tsv"
        release = pinned_release()
        self.rules.write_text(f"0\t^cargo --version$\tcargo {release} (shim)\n"
                              "0\t^cargo clippy --version$\tclippy 0.1.85 (4eb161250e 2025-03-15)\n"
                              "0\t^cargo fmt --version$\trustfmt 1.8.0-stable (4eb161250e 2025-03-15)\n")
        self.calls = self.work / "calls.log"
        self.bootstrap_calls = self.work / "bootstrap.log"
        current_query = self.work / "current/cugeo-geometry-query"
        current_query.parent.mkdir()
        current_query.write_text("#!/usr/bin/env sh\necho current\n")
        current_query.chmod(0o755)
        artifact = self.work / "cargo-artifact.jsonl"
        artifact.write_text(json.dumps({"reason": "compiler-artifact", "target": {"name": "cugeo-geometry-query", "kind": ["bin"]},
                                        "executable": str(current_query)}) + "\n")
        self.locks = self.work / "gpu-locks"
        self.locks.mkdir()
        self.env = os.environ | {"PATH": f"{shims}:{os.environ['PATH']}", "SHIM_RULES": str(self.rules),
                                 "SHIM_LOG": str(self.calls), "SHIM_BOOTSTRAP_LOG": str(self.bootstrap_calls),
                                 "BINDGEN_EXTRA_CLANG_ARGS": "-I/nonexistent",
                                 "CUGEO_GPU_LOCK_DIR": str(self.locks), "CUGEO_GPU_SLOTS": "2",
                                 "SHIM_RUSTC_RELEASE": release, "SHIM_CARGO_OUTPUT": str(artifact),
                                 "SHIM_PYTHON": sys.executable, "SHIM_HELPER": str(ROOT / "tools/cargo_artifacts.py")}
        self.env.pop("RUSTC", None)
        self.env["REAL_TIMEOUT"] = shutil.which("timeout") or "timeout"
        # A host-only gate that runs these tests hides every device; the gates they start take admission here.
        for name in ("CUGEO_GPU_HELD", "CUDA_VISIBLE_DEVICES", "SHIM_LOG_ENV", "CUGEO_CI_STEP", "SBR_MEM_MAX"):
            self.env.pop(name, None)
        for name in [name for name in self.env if name.startswith("SPATIAL_CASES_")]:
            del self.env[name]

    def rule(self, code: str, pattern: str, output: str = "") -> None:
        with self.rules.open("a") as f:
            f.write(f"{code}\t{pattern}\t{output}\n")

    def start_group(self, argv: list[str], **kwargs) -> subprocess.Popen:
        """`argv` as the leader of its own process group, which the test ends however it ends."""
        process = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   start_new_session=True, **kwargs)
        self.addCleanup(end_group, process)
        return process

    def test_python_api_uses_the_native_cache_mode_and_refuses_missing_configuration(self) -> None:
        cache = self.work / "build/cugeo-geometry-cudf-build/CMakeCache.txt"
        for mode in ("ON", "OFF", "UNKNOWN", None):
            with self.subTest(mode=mode):
                self.calls.unlink(missing_ok=True)
                if mode is None:
                    cache.unlink()
                else:
                    cache.write_text(f"CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL={mode}\n")
                done = self.run_group(self.gate_argv("--suites", "python-api"), env=self.env)
                self.assertEqual(done.returncode, 0 if mode in ("ON", "OFF") else 1, done.stdout + done.stderr)
                calls = self.calls.read_text() if self.calls.exists() else ""
                if mode not in ("ON", "OFF"):
                    self.assertNotIn("unittest python-api", calls)
                else:
                    self.assertIn(f"projection mode={mode}", calls)
                    self.assertIn("unittest python-api", calls)
                    self.assertIn(f"python={self.work / 'build/env/bin/python'} "
                                  f"environment={self.work / 'build/python-api-venv'}", calls)

    def test_python_api_builds_the_geometry_and_proj_wheels_once_before_its_suite(self) -> None:
        (self.work / "build/cugeo-geometry-cudf-build/CMakeCache.txt").write_text("CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=ON\n")
        wheels = self.work / "build/python-api-wheels"
        wheels.mkdir()
        (wheels / "stale.txt").write_text("a wheel of an earlier run")
        target = self.work / "cargo-target"
        for variables, expected_target in (({"CARGO_TARGET_DIR": str(target)}, target), ({}, ROOT / "target")):
            with self.subTest(variables=variables):
                self.calls.unlink(missing_ok=True)
                environment = {name: value for name, value in self.env.items() if name != "CARGO_TARGET_DIR"} | variables
                done = self.run_group(self.gate_argv("--suites", "python-api"), env=environment)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                calls = self.calls.read_text().splitlines()
                builds = [line for line in calls if line.startswith("uv build ")]
                self.assertEqual(builds, [f"uv build --wheel --out-dir {wheels} {ROOT}",
                                          f"uv build --wheel --out-dir {wheels} {ROOT}/../cugeo-proj"])
                self.assertEqual([line for line in calls if line.startswith("build cargo target=")],
                                 [f"build cargo target={expected_target} wheel dir=unset"] * 2)
                self.assertEqual([line for line in calls if line.startswith("uv run --group test") and f" wheel dir={wheels} " in line],
                                 [f"uv run --group test python tools/test_membership.py unittest python-api "
                                  f"{self.work / 'logs'} wheel dir={wheels} cugeo-geometry-query={self.work / 'current/cugeo-geometry-query'}"])
                self.assertLess(calls.index(builds[1]), next(i for i, line in enumerate(calls)
                                                              if line.startswith("uv run --group test")))
                self.assertFalse((wheels / "stale.txt").exists())
                self.assertRegex((self.work / "logs/python-api.log").read_text(),
                                 rf"python-api wheels built in \d+ s into {wheels}\n")

    def test_python_api_builds_geometry_query_once_for_its_tests_with_or_without_tier2(self) -> None:
        query = str(self.work / "current/cugeo-geometry-query")
        build = "cargo build --release --locked -p cugeo-geometry-execution"
        for suites in ("python-api", "python-api,tier2-run,tier2-generic"):
            with self.subTest(suites=suites):
                self.calls.unlink(missing_ok=True)
                self.env["SHIM_EXEC_CUGEO_GEOMETRY_QUERY"] = "1"
                self.env["SHIM_EXEC_LOG"] = str(self.work / "executed.txt")
                self.env["SHIM_SX_LOG"] = str(self.work / "sx-paths.txt")
                (self.work / "sx-paths.txt").unlink(missing_ok=True)
                done = self.gate("--suites", suites)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                calls = self.calls.read_text()
                self.assertEqual(calls.count(build), 1)
                self.assertIn(f"unittest python-api {self.work / 'logs'} wheel dir=", calls)
                self.assertIn(f"cugeo-geometry-query={query}", calls)
                if "tier2-run" in suites:
                    self.assertEqual((self.work / "sx-paths.txt").read_text().splitlines(), [query, query])

    def test_python_api_does_not_run_its_tests_when_geometry_query_does_not_build(self) -> None:
        self.rule("7", r"^cargo build --release --locked -p cugeo-geometry-execution ")
        done = self.gate("--suites", "python-api,tier2-run")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL python-api rc=1 ")
        self.assertRegex(done.stdout, r"(?m)^FAIL tier2-run rc=1 ")
        calls = self.calls.read_text()
        self.assertNotIn("unittest python-api", calls)
        self.assertEqual(calls.count("cargo build --release --locked -p cugeo-geometry-execution"), 1)

    def test_python_api_fails_without_running_its_suite_when_a_wheel_does_not_build(self) -> None:
        (self.work / "build/cugeo-geometry-cudf-build/CMakeCache.txt").write_text("CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=ON\n")
        self.rule("1", r"^uv build --wheel .*cugeo-proj$")
        done = self.run_group(self.gate_argv("--suites", "python-api"), env=self.env)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertNotIn("unittest python-api", self.calls.read_text())

    def test_only_python_api_sees_the_wheel_directory_and_builds_wheels(self) -> None:
        (self.work / "build/cugeo-geometry-cudf-build/CMakeCache.txt").write_text("CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=ON\n")
        done = self.run_group(self.gate_argv("--suites", "python-api,python-workflows"), env=self.env)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        calls = self.calls.read_text().splitlines()
        logs, wheels = self.work / "logs", self.work / "build/python-api-wheels"
        self.assertEqual([line for line in calls if " unittest " in line and " wheel dir=" in line],
                         [f"uv run --group test python tools/test_membership.py unittest python-api {logs} wheel dir={wheels} "
                          f"cugeo-geometry-query={self.work / 'current/cugeo-geometry-query'}",
                          f"uv run --group test python tools/test_membership.py unittest python-workflows {logs} "
                          "wheel dir=unset cugeo-geometry-query=unset"])
        self.assertEqual(sum(line.startswith("uv build ") for line in calls), 2)

    def test_explicit_transform_python_uses_the_native_interpreter_with_isolated_dev_dependencies(self) -> None:
        cache = self.work / "build/cugeo-geometry-cudf-build/CMakeCache.txt"
        cache.write_text("CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=ON\n")
        environment = self.env | {"CUGEO_CI_PROJ_PREFIX": "/installed", "UV_PYTHON": "/foreign/python",
                                  "UV_PROJECT_ENVIRONMENT": "/foreign/environment", "UV_NO_SYNC": "1"}
        done = self.run_group(self.gate_argv("--suites", "python-api"), env=environment)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        calls = self.calls.read_text()
        self.assertIn(f"projection mode=ON python={self.work / 'build/env/bin/python'} ", calls)
        self.assertIn("sync=unset", calls)
        self.assertIn("uv run --isolated --locked --no-default-groups --group dev python", calls)
        self.assertNotIn("--group test", calls)

    def test_explicit_transform_qualification_refuses_broad_suites_and_off_native(self) -> None:
        environment = self.env | {"CUGEO_CI_PROJ_PREFIX": "/installed"}
        for suite in ("live-tests", "python-qualification", "tier2-run", "proj-gpu", "raster-gpu"):
            with self.subTest(suite=suite):
                done = self.run_group(self.gate_argv("--suites", suite), env=environment)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn("Transform qualification forbids suite", done.stderr)
        cache = self.work / "build/cugeo-geometry-cudf-build/CMakeCache.txt"
        cache.write_text("CUGEO_GEOMETRY_CUDF_WITH_CUGEO_PROJ:BOOL=OFF\n")
        done = self.run_group(self.gate_argv("--suites", "python-api"), env=environment)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertIn("requires an ON native build", (self.work / "logs/python-api.log").read_text())

    def test_explicit_native_qualification_archives_real_evidence_and_refusals(self) -> None:
        from test_test_membership import projection_artifacts
        sidecar, artifacts = projection_artifacts(self.work / "build")
        original = sidecar.read_text()
        environment = self.env | {"CUGEO_CI_PROJ_PREFIX": str(artifacts[-1].parent)}
        record = self.work / "logs/ctest-cugeo-geometry-cudf.identity.json"
        passed = self.run_group(self.gate_argv("--suites", "ctest-cugeo-geometry-cudf"), env=environment)
        self.assertEqual(passed.returncode, 0, passed.stdout + passed.stderr)
        evidence = json.loads(record.read_text())
        self.assertEqual([entry["path"] for entry in evidence["artifacts"]], [str(path.resolve()) for path in artifacts])
        self.assertIn(record.read_text().strip(), (self.work / "logs/ctest-cugeo-geometry-cudf.log").read_text())
        sidecar.write_text(original.replace('"ON"', '"OFF"'))
        self.calls.unlink()
        refused = self.run_group(self.gate_argv("--suites", "ctest-cugeo-geometry-cudf"), env=environment)
        self.assertEqual(refused.returncode, 1, refused.stdout + refused.stderr)
        self.assertIn("refusal", json.loads(record.read_text()))
        self.assertNotIn("ctest --test-dir", self.calls.read_text())
        self.assertIn("requires native projection capability", (self.work / "logs/ctest-cugeo-geometry-cudf.log").read_text())

    def run_group(self, argv: list[str], timeout: int = 120, **kwargs) -> subprocess.CompletedProcess:
        """`argv` run to its end in its own process group, which a timeout ends along with the leader."""
        process = self.start_group(argv, **kwargs)
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            end_group(process)
            process.communicate()
            raise
        return subprocess.CompletedProcess(process.args, process.returncode, stdout, stderr)

    def gate_argv(self, *options: str, script: Path = SCRIPT) -> list[str]:
        return ["bash", str(script), "--log-dir", str(self.work / "logs"), *options,
                str(self.work / "build"), str(self.work / "sf1")]

    def start_gate(self, *options: str, script: Path = SCRIPT) -> subprocess.Popen:
        return self.start_group(self.gate_argv(*options, script=script), env=self.env)

    def gate(self, *options: str, timeout: int = 120, script: Path = SCRIPT) -> subprocess.CompletedProcess:
        return self.run_group(self.gate_argv(*options, script=script), timeout, env=self.env)

    def cargo_gate_fixture(self, name: str) -> Path:
        package = self.work / name
        tools = package / "tools"
        tools.mkdir(parents=True)
        for source in ("run_all_suites.sh", "ctest_timeout_retry.py", "cargo_artifacts.py", "tiers.py", "gpu_run"):
            shutil.copy2(ROOT / "tools" / source, tools / source)
        (tools / "membership").symlink_to(ROOT / "tools/membership", target_is_directory=True)
        (package / "src").mkdir()
        (package / "Cargo.toml").write_text(
            '[package]\nname = "cugeo-geometry-query"\nversion = "0.1.0"\nedition = "2021"\n')
        (package / "src/main.rs").write_text('fn main() { println!("current"); }\n')
        return package

    def release_fixture(self, producers: tuple[str, ...]) -> None:
        """Owned commands at the uv suite boundary; Cargo and native runtimes are not simulated."""
        fixture = self.work / "release-suite.py"
        fixture.write_text(textwrap.dedent("""\
            import os, pathlib, sys, time
            root = pathlib.Path(os.environ["RELEASE_FIXTURE"])
            role, name = sys.argv[1:]
            if role == "producer":
                parent = os.getppid()
                lane = pathlib.Path(f"/proc/{parent}/stat").read_text().split()[3]
                (root / (name + ".started")).write_text(lane)
                deadline = time.monotonic() + 30
                while not (root / (name + ".release")).exists():
                    if time.monotonic() >= deadline:
                        sys.exit(92)
                    time.sleep(0.01)
                if os.environ.get("RELEASE_HOLD_COMPLETION"):
                    with (root / (name + ".barrier")).open() as stream:
                        (root / (name + ".held")).touch()
                        stream.read()
                code = int(os.environ.get("RELEASE_EXIT", "0"))
                completion = root / (name + ".completion")
                completion.write_text(str(code))
                completion.replace(root / (name + ".finished"))
                sys.exit(code)
            code = 0
            for producer in os.environ["RELEASE_PRODUCERS"].split():
                finished = root / (producer + ".finished")
                if not finished.exists() or finished.read_text() != "0":
                    code = 91
            (root / (name + ".started")).write_text(str(code))
            sys.exit(code)
            """))
        wrapper = textwrap.dedent("""\
            #!/usr/bin/env bash
            case "$*" in
              'run python tools/live_tests.py --build-only')
                exec "$SHIM_PYTHON" "$RELEASE_SCRIPT" producer build-live-tests ;;
              'run python tools/live_tests.py --build-dir '*)
                exec "$SHIM_PYTHON" "$RELEASE_SCRIPT" consumer live-tests ;;
              *'run.py run '*)
                exec "$SHIM_PYTHON" "$RELEASE_SCRIPT" consumer tier2-run ;;
            esac
            """)
        (self.work / "shims/uv").write_text(wrapper + SHIM)
        self.env |= {"RELEASE_FIXTURE": str(self.work), "RELEASE_SCRIPT": str(fixture),
                     "RELEASE_PRODUCERS": " ".join(producers)}

    def await_release_writers(self, process: subprocess.Popen, producers: tuple[str, ...]) -> None:
        for producer in producers:
            (self.work / f"{producer}.release").touch()
        for producer in producers:
            started = self.work / f"{producer}.started"
            finished = self.work / f"{producer}.finished"
            self.eventually(lambda: finished.exists() or process.poll() is not None and not started.exists(),
                            f"{producer} fixture completion")
        process.wait(timeout=60)

    def release_gate(self, producers: tuple[str, ...], consumers: tuple[str, ...], *, whole: bool = False,
                     outcome: str = "pass") -> subprocess.CompletedProcess:
        self.release_fixture(producers)
        if outcome == "fail":
            self.env["RELEASE_EXIT"] = "7"
        options = [] if whole else ["--suites", ",".join((*producers, *consumers, "ctest-cugeo-geometry-cuda"))]
        output = (self.work / "gate-output").open("w+")
        self.addCleanup(output.close)
        process = subprocess.Popen(["bash", str(SCRIPT), "--log-dir", str(self.work / "logs"), *options,
                                    str(self.work / "build"), str(self.work / "sf1")],
                                   env=self.env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        self.addCleanup(end_group, process)
        self.addCleanup(self.await_release_writers, process, producers)
        logs = self.work / "logs"
        early_markers = []
        for producer in producers:
            started = self.work / f"{producer}.started"
            self.eventually(started.exists, f"{producer} fixture start")

            def executor_reached_dependency() -> bool:
                for name in consumers:
                    fixture_name = "tier2-run" if name == "tier2-generic" else name
                    log = logs / f"{name}.log"
                    if ((self.work / f"{fixture_name}.started").exists() or log.exists() and
                            f"waiting for selected release build {producer}" in log.read_text()):
                        return True
                return False

            self.eventually(executor_reached_dependency, "executor at the selected build dependency")
            # Independent native suites must make progress while release builds are held.
            self.eventually((logs / "status/ctest-cugeo-geometry-cuda").exists, "independent ctest completion")
            for name in consumers:
                log = logs / f"{name}.log"
                if log.exists() and "EXECUTOR START" in log.read_text():
                    early_markers.append((name, producer))
            if outcome == "terminate":
                os.kill(int(started.read_text()), signal.SIGKILL)
                break
            (self.work / f"{producer}.release").touch()
        rc = process.wait(timeout=60)
        self.assertEqual(early_markers, [], "executor marker while its producer was held")
        output.seek(0)
        return subprocess.CompletedProcess(process.args, rc, output.read(), "")

    def assert_executor_markers(self, *names: str, logs: Path | None = None) -> None:
        """The runner's header defines the gate-clock marker and timeline duration contract."""
        logs = logs or self.work / "logs"
        rows = {row[0]: row for row in (line.split("\t") for line in
                (logs / "timeline.tsv").read_text().splitlines()[1:])}
        for name in names:
            text = (logs / f"{name}.log").read_text()
            markers = [line for line in text.splitlines() if line.startswith("EXECUTOR START")]
            self.assertEqual(len(markers), 1, text)
            match = re.fullmatch(r"EXECUTOR START at ([0-9]+) s: selected release builds ready", markers[0])
            self.assertIsNotNone(match, text)
            ready = int(match[1])
            self.assertLessEqual(int(rows[name][2]), ready, name)
            self.assertLessEqual(ready, int(rows[name][3]), name)
            if "build-live-tests" in rows:
                self.assertEqual(rows["build-live-tests"][4], "PASS")

    def test_release_executor_markers_cover_already_completed_selected_builds(self) -> None:
        self.release_fixture(("build-live-tests",))
        (self.work / "build-live-tests.release").touch()
        release = self.work / "release-cudf"
        self.rule("hold", r"^ctest .*cugeo-geometry-cudf-build", str(release))
        process = self.gate_process("ready")
        self.addCleanup(release.touch)
        logs = self.work / "logs-ready"
        status = logs / "status" / "build-live-tests"
        self.eventually(lambda: status.exists() and status.read_text() == "PASS\n", "build-live-tests completion")
        release.touch()
        self.assertEqual(process.wait(timeout=60), 0)
        self.assert_executor_markers("live-tests", "tier2-run", "tier2-generic", logs=logs)
        for name in ("live-tests", "tier2-run", "tier2-generic"):
            self.assertNotIn("waiting for selected release build", (logs / f"{name}.log").read_text())

    def test_selected_release_builds_finish_before_whole_gate_executors(self) -> None:
        # run_all_suites.sh promises selected release builds finish before release executors.
        done = self.release_gate(("build-live-tests",), ("live-tests", "tier2-run", "tier2-generic"), whole=True)
        self.assertEqual(done.returncode, 0, done.stdout)
        self.assert_executor_markers("live-tests", "tier2-run", "tier2-generic")
        for name in ("live-tests", "tier2-run"):
            self.assertTrue((self.work / f"{name}.started").exists(), name)

    def test_each_release_executor_waits_for_the_selected_build(self) -> None:
        for producer, consumer in (("build-live-tests", "live-tests"),
                                   ("build-live-tests", "tier2-run"),
                                   ("build-live-tests", "tier2-generic")):
            with self.subTest(producer=producer, consumer=consumer):
                try:
                    done = self.release_gate((producer,), (consumer,))
                    self.assertEqual(done.returncode, 0, done.stdout)
                    self.assert_executor_markers(consumer)
                finally:
                    for suffix in ("started", "release", "finished"):
                        (self.work / f"{producer}.{suffix}").unlink(missing_ok=True)
                    for name in ("live-tests", "tier2-run"):
                        (self.work / f"{name}.started").unlink(missing_ok=True)

    def test_failed_selected_release_build_blocks_execution_and_fails_the_gate(self) -> None:
        done = self.release_gate(("build-live-tests",), ("live-tests", "tier2-run"), outcome="fail")
        self.assertEqual(done.returncode, 1, done.stdout)
        for name in ("build-live-tests", "live-tests", "tier2-run"):
            self.assertEqual((self.work / "logs/status" / name).read_text(), "FAIL\n", done.stdout)
        for name in ("live-tests", "tier2-run"):
            self.assertFalse((self.work / f"{name}.started").exists(), name)
            self.assertNotIn("EXECUTOR START", (self.work / "logs" / f"{name}.log").read_text())

    def test_terminated_release_producer_fails_without_an_executor_or_hang(self) -> None:
        done = self.release_gate(("build-live-tests",), ("live-tests", "tier2-run"), outcome="terminate")
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertEqual((self.work / "logs/status/build-live-tests").read_text(), "FAIL\n")
        for name in ("live-tests", "tier2-run"):
            self.assertEqual((self.work / "logs/status" / name).read_text(), "FAIL\n", done.stdout)
            self.assertFalse((self.work / f"{name}.started").exists(), name)
            self.assertNotIn("EXECUTOR START", (self.work / "logs" / f"{name}.log").read_text())

    def test_release_cleanup_awaits_held_writer_after_assertion_or_lane_termination(self) -> None:
        for outcome in ("assertion", "terminate"):
            with self.subTest(outcome=outcome):
                fixture = GateVerdictTests("runTest")
                producers = ("build-live-tests",)
                barrier_fds = {}
                removed_after_completion = []
                eventually = fixture.eventually
                rmtree = shutil.rmtree

                def release_writer(producer):
                    if producer in barrier_fds:
                        os.close(barrier_fds.pop(producer))

                def observe_wait(condition, what):
                    for producer in producers:
                        if what == f"{producer} fixture completion":
                            eventually((fixture.work / f"{producer}.held").exists, "writer at completion barrier")
                            fixture.assertFalse(condition(), f"{what} passed while its writer was held")
                            release_writer(producer)
                    if outcome == "assertion" and what == "executor at the selected build dependency":
                        raise AssertionError("fixture assertion")
                    eventually(condition, what)

                def observe_removal(path, *args, **kwargs):
                    if Path(path) == fixture.work:
                        removed_after_completion.append(all((fixture.work / f"{name}.finished").exists()
                                                            for name in producers))
                        for producer in producers:
                            release_writer(producer)
                    return rmtree(path, *args, **kwargs)

                def body():
                    done = fixture.release_gate(producers, ("live-tests",), outcome=outcome)
                    fixture.assertEqual(done.returncode, 1, done.stdout)

                def cleanup():
                    self.assertTrue(fixture.doCleanups(), "fixture cleanup failed")

                result = unittest.TestResult()
                with mock.patch.object(fixture, "eventually", side_effect=observe_wait), \
                        mock.patch.object(shutil, "rmtree", side_effect=observe_removal):
                    fixture.setUp()
                    for producer in producers:
                        barrier = fixture.work / f"{producer}.barrier"
                        os.mkfifo(barrier)
                        barrier_fds[producer] = os.open(barrier, os.O_RDWR | os.O_NONBLOCK)
                    fixture.env["RELEASE_HOLD_COMPLETION"] = "1"
                    try:
                        unittest.FunctionTestCase(body, tearDown=cleanup).run(result)
                    finally:
                        for producer in producers:
                            release_writer(producer)
                        fixture.doCleanups()
                self.assertEqual(result.errors, [])
                self.assertEqual([str(error).splitlines()[-1] for _, error in result.failures],
                                 ["AssertionError: fixture assertion"] if outcome == "assertion" else [])
                self.assertEqual(removed_after_completion, [True],
                                 "fixture directory removed before its writer completed")

    def test_gpu_only_executors_do_not_wait_for_unselected_release_builds(self) -> None:
        self.release_fixture(())
        done = self.gate("--suites", "live-tests,tier2-run,tier2-generic")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assert_executor_markers("live-tests", "tier2-run", "tier2-generic")
        for name in ("live-tests", "tier2-run"):
            self.assertTrue((self.work / f"{name}.started").exists(), name)
        self.assertFalse((self.work / "build-live-tests.started").exists())

    def test_a_gate_whose_suites_all_pass_passes(self) -> None:
        done = self.gate()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertNotRegex(done.stdout, r"(?m)^(FAIL|SKIP)")
        self.assertRegex(done.stdout, r"(?m)^gate: pass=\d+ skip=0 fail=0 lanes=ok$")
        for suite in ("ctest-cugeo-geometry-cuda", "ctest-cugeo-geometry-cudf-interop", "ctest-cugeo-geometry-velox", "ctest-cugeo-geometry-cudf",
                      "ctest-cugeo-geometry-cudf-interop-whole-gpu", "live-tests", "python-api", "python-workflows",
                      "tier2-run", "tier2-generic", "tier2", "test-membership-preflight", "test-membership"):
            self.assertRegex(done.stdout, rf"(?m)^PASS {suite} ")
        self.assertRegex(done.stdout, r"(?m)^PASS raster-host ")
        self.assertIn("raster_host_suite.sh", self.calls.read_text())

    def test_bootstrap_uses_project_uv_from_an_external_directory_without_syncing(self) -> None:
        shims = self.work / "shims"
        for name in ("python", "python3"):
            path = shims / name
            path.write_text("#!/usr/bin/env sh\nexit 42\n")
            path.chmod(0o755)
        project_env = self.work / "project-env"
        uv = shutil.which(os.environ.get("UV") or "uv")
        if uv is None:
            self.fail("uv is required to test gate bootstrap")
        self.env |= {"SHIM_REAL_UV": os.path.realpath(uv), "UV_PROJECT_ENVIRONMENT": str(project_env),
                     "UV_CACHE_DIR": str(self.work / "uv-cache"), "UV_PYTHON": sys.executable}
        external = self.work / "external"
        external.mkdir()
        for option in ("--list-suites", "--list-host-suites"):
            with self.subTest(option=option):
                listed = subprocess.run(["bash", str(SCRIPT), option], cwd=external, env=self.env,
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(listed.returncode, 0, listed.stdout + listed.stderr)
                self.assertIn("rust-toolchain", listed.stdout.splitlines())
                self.assertFalse(project_env.exists(), "listing does not create a Python environment")
        done = self.run_group(self.gate_argv("--suites", "rust-toolchain"), cwd=external, env=self.env)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^PASS rust-toolchain ")
        self.assertIn("host suites only: no GPU admission", done.stdout)
        self.assertTrue((project_env / "pyvenv.cfg").is_file())
        self.assertEqual(list(project_env.rglob("*.dist-info")), [], "bootstrap does not install project dependencies")
        calls = self.bootstrap_calls.read_text()
        self.assertIn(f"uv run --project {ROOT} --no-sync python -c", calls)
        self.assertIn(f"uv run --project {ROOT} --no-sync python {ROOT / 'tools/tiers.py'}", calls)
        self.assertIn(f"uv run --project {ROOT} --no-sync python tools/rust_toolchain.py", calls)

    def test_bootstrap_uv_failure_stops_before_the_lanes(self) -> None:
        baseline = self.rules.read_text()
        failures = ((r"^uv run --project .* --no-sync python -c ", 2),
                    (r"^uv run --project .* --no-sync python .*/tiers\.py ctest-regex ", 2),
                    (r"^uv run --project .* --no-sync python tools/rust_toolchain\.py$", 1))
        for pattern, code in failures:
            with self.subTest(pattern=pattern):
                self.rules.write_text(baseline)
                self.rule("42", pattern)
                self.calls.unlink(missing_ok=True)
                done = self.gate("--suites", "rust-toolchain")
                self.assertEqual(done.returncode, code, done.stdout + done.stderr)
                self.assertFalse(self.calls.exists(), "no cargo suite ran")
                if code == 1:
                    self.assertIn("gate: stopped before the lanes: rust-toolchain failed", done.stdout)
                else:
                    self.assertFalse((self.work / "logs/status").exists())

    def test_raster_gpu_delegate_failures_and_skips_fail_under_gpu_admission(self) -> None:
        baseline = self.rules.read_text()
        self.env["SHIM_LOG_ENV"] = "1"
        for status, outcome in (("0", "PASS"), ("1", "FAIL"), ("77", "SKIP")):
            with self.subTest(status=status):
                self.rules.write_text(baseline)
                self.calls.unlink(missing_ok=True)
                self.rule(status, r"^uv run --no-project python .*/cugeo-raster/tools/run-merge-gpu.py ",
                          "SKIP unavailable device" if status == "77" else "")
                done = self.gate("--suites", "raster-gpu")
                self.assertEqual(done.returncode, int(status != "0"), done.stdout + done.stderr)
                self.assertRegex(done.stdout, rf"(?m)^{outcome} raster-gpu(?: |:)")
                self.assertEqual(self.env_lines(), ["CUDA_VISIBLE_DEVICES=unset CUGEO_GPU_HELD CUGEO_GPU_LOCK_DIR "
                                                    "CUGEO_GPU_SLOTS "])

    def test_a_scoped_gate_runs_and_requires_only_its_suites(self) -> None:
        # Every cargo and ctest call fails: a scoped gate that ran a suite outside its scope would fail.
        self.rule("1", r"^(cargo|ctest) ")
        done = self.gate("--suites", "python-qualification,raster-host")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(sorted(re.findall(r"(?m)^PASS (\S+) ", done.stdout)), ["python-qualification", "raster-host"])
        self.assertRegex(done.stdout, r"(?m)^gate: pass=2 skip=0 fail=0 lanes=ok$")
        self.assertEqual(sorted(path.name for path in (self.work / "logs/status").iterdir()),
                         ["python-qualification", "raster-host"])
        calls = self.calls.read_text().splitlines()
        self.assertEqual([call.split()[0] for call in calls if not call.startswith(("raster-host ", "uv run "))], [],
                         calls)
        self.assertNotIn("test_membership.py check", "\n".join(calls), "membership check is outside the scope")

    def test_raster_host_and_python_qualification_run_at_the_same_time_in_lanes_of_their_own(self) -> None:
        # python-qualification holds until raster-host has seen it running and releases it: neither can end
        # first unless the two overlap. A gate that ran them one after another fails raster-host after its bounded
        # wait, which still releases python-qualification, so the test fails within the bounds and leaves no process.
        release = self.work / "python-qualification.release"
        self.rule("hold", r"unittest python-qualification ", str(release))
        self.env["SHIM_RASTER_AWAITS"] = "uv"
        self.env["SHIM_RASTER_RELEASES"] = str(release)
        self.env["SHIM_HOLD_BOUND"] = "60"
        done = self.gate("--suites", "python-qualification,raster-host")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        rows = [line.split("\t") for line in (self.work / "logs/timeline.tsv").read_text().splitlines()[1:]]
        timeline = {row[0]: (row[1], int(row[2]), int(row[3])) for row in rows}
        self.assertEqual({name: lane for name, (lane, _, _) in timeline.items()},
                         {"python-qualification": "cpu", "raster-host": "raster"})
        raster, qualification = timeline["raster-host"], timeline["python-qualification"]
        self.assertLessEqual(max(raster[1], qualification[1]), min(raster[2], qualification[2]), timeline)

    def gate_held_on_raster_host(self, outcome: str) -> tuple[int, str, str]:
        """Runs raster-host and python-qualification with raster-host held until the CPU lane has recorded
        python-qualification, checks that the gate then keeps waiting, releases raster-host to end as `outcome`
        (its exit status, or segv-parent) and returns the gate's status, stdout and stderr."""
        hold = self.work / "raster-host.hold"
        self.env["SHIM_RASTER_HOLD"] = str(hold)
        self.env["SHIM_RASTER_EXIT"] = outcome
        process = self.start_gate("--suites", "python-qualification,raster-host,test-membership")
        status = self.work / "logs/status"
        self.eventually(lambda: (status / "python-qualification").exists() or process.poll() is not None,
                        "the CPU lane to record python-qualification")
        self.assertIsNone(process.poll(), "the gate ended before raster-host did")
        with self.assertRaises(subprocess.TimeoutExpired, msg="the gate went on past the lanes"):
            process.wait(timeout=3)
        self.assertNotIn("test_membership.py check", "\n".join(self.logged()), "membership ran before raster-host ended")
        self.assertFalse((status / "raster-host").exists())
        hold.touch()
        stdout, stderr = process.communicate(timeout=HANG_BOUND_SECONDS)
        return process.returncode, stdout, stderr

    def test_the_gate_waits_for_raster_host_after_the_cpu_lane_has_ended(self) -> None:
        code, stdout, stderr = self.gate_held_on_raster_host("0")
        self.assertEqual(code, 0, stdout + stderr)
        self.assertRegex(stdout, r"(?m)^PASS raster-host ")
        calls = self.logged()
        self.assertLess(calls.index("raster-host released"),
                        next(i for i, call in enumerate(calls) if "test_membership.py check" in call))

    def test_a_raster_host_that_fails_after_the_cpu_lane_ended_fails_the_gate_by_name(self) -> None:
        code, stdout, stderr = self.gate_held_on_raster_host("1")
        self.assertEqual(code, 1, stdout + stderr)
        self.assertRegex(stdout, r"(?m)^FAIL raster-host rc=1 ")
        self.assertRegex(stdout, r"(?m)^PASS python-qualification ")
        self.assertFalse((self.work / "logs" / "gate").exists())

    def test_a_raster_lane_killed_after_the_cpu_lane_ended_fails_the_gate_by_name(self) -> None:
        code, stdout, stderr = self.gate_held_on_raster_host("segv-parent")
        self.assertEqual(code, 1, stdout + stderr)
        self.assertIn("FAIL lane raster exited rc=139", stdout)
        self.assertIn("FAIL raster-host: no result", stdout)
        self.assertFalse((self.work / "logs" / "gate").exists())

    def test_a_failing_python_qualification_names_its_suite_and_leaves_raster_host_passing(self) -> None:
        self.rule("1", r"unittest python-qualification ")
        done = self.gate("--suites", "python-qualification,raster-host")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL python-qualification rc=1 ")
        self.assertRegex(done.stdout, r"(?m)^PASS raster-host ")
        self.assertRegex(done.stdout, r"(?m)^gate: pass=1 skip=0 fail=1 lanes=ok$")
        self.assertFalse((self.work / "logs" / "gate").exists())

    def test_a_scoped_membership_check_leaves_out_every_membership_suite_outside_the_scope(self) -> None:
        sys.path.insert(0, str(ROOT / "tools"))
        from membership.tables import suites
        done = self.gate("--suites", "raster-host,python-qualification,test-membership")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        calls = self.calls.read_text()
        checks = [call.split() for call in calls.splitlines() if "test_membership.py check " in call]
        self.assertEqual(len(checks), 1, calls)
        left = {checks[0][i + 1] for i, word in enumerate(checks[0]) if word == "--leave-out"}
        self.assertEqual(left, set(suites()) - {"python-qualification"})
        self.assertIn("--scoped", checks[0])
        self.assertNotIn("test_membership.py preflight", calls)

    def test_only_a_selection_that_omits_a_membership_suite_skips_the_unrun_file_rule(self) -> None:
        # The membership stand-in fails as test_membership.py does on an orphan test file, unless --scoped.
        self.rule("0", r"test_membership\.py check .*--scoped")
        self.rule("1", r"test_membership\.py check ", "FAIL tests/test_orphan.py: runs in no gate suite and is not in "
                  "unrun.tsv")
        every = subprocess.run(["bash", str(SCRIPT), "--list-suites"], capture_output=True, text=True,
                               check=True).stdout.split()
        host = [suite for suite in every if suite != "ctest-cugeo-geometry-velox"]
        for options, code in ((("--suites", ",".join(every)), 1),
                              (("--suites", ",".join(host), "--leave-out", "ctest-cugeo-geometry-velox"), 1),
                              (("--suites", "python-qualification,test-membership"), 0)):
            with self.subTest(options=options[:3]):
                self.calls.unlink(missing_ok=True)
                done = self.gate(*options)
                self.assertEqual(done.returncode, code, done.stdout + done.stderr)
                self.assertEqual("FAIL test-membership" in done.stdout, code == 1, done.stdout)

    def test_a_scoped_gate_fails_on_a_failing_suite_of_its_scope(self) -> None:
        self.env["SHIM_RASTER_EXIT"] = "1"
        done = self.gate("--suites", "raster-host")
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^gate: pass=0 skip=0 fail=1 lanes=ok$")

    def test_a_scoped_gate_hands_raster_host_a_build_directory_whose_parent_is_missing(self) -> None:
        # A scoped CI run builds no native tree, so neither the build directory nor its parent exists.
        build = self.work / "absent" / "build" / "native"
        done = self.run_group(["bash", str(SCRIPT), "--log-dir", str(self.work / "logs"), "--suites", "raster-host",
                               str(build), str(self.work / "sf1")], env=self.env)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^PASS raster-host ")
        self.assertIn(f"raster_host_suite.sh {build} {self.work / 'logs'}", self.calls.read_text())

    def test_an_empty_build_or_sf1_path_exits_2_before_any_suite(self) -> None:
        for paths in (["", str(self.work / "sf1")], [str(self.work / "build"), ""]):
            with self.subTest(paths=paths):
                done = self.run_group(["bash", str(SCRIPT), "--log-dir", str(self.work / "logs"), "--suites",
                                       "raster-host", *paths], env=self.env)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertFalse(self.calls.exists(), "no suite ran")

    def test_a_scope_naming_a_suite_the_runner_does_not_list_exits_before_any_suite(self) -> None:
        for suites in ("python-qualification,no-such-suite", "python-qualification,,raster-host"):
            with self.subTest(suites=suites):
                done = self.gate("--suites", suites)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn("--suites", done.stderr)
                self.assertFalse(self.calls.exists(), "no suite ran")

    def test_a_left_out_suite_is_not_run_or_required_and_membership_is_told(self) -> None:
        # A left-out suite that ran would fail: its ctest tree is refused.
        self.rule("8", r"^ctest .*cugeo-geometry-velox/adapter-build")
        done = self.gate("--leave-out", "ctest-cugeo-geometry-velox")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertNotRegex(done.stdout, r"(?m)^(FAIL|SKIP)")
        self.assertNotIn("ctest-cugeo-geometry-velox", done.stdout)
        self.assertFalse((self.work / "logs/status/ctest-cugeo-geometry-velox").exists())
        calls = self.calls.read_text()
        self.assertNotIn("cugeo-geometry-velox/adapter-build", calls)
        self.assertIn(f"test_membership.py preflight --leave-out ctest-cugeo-geometry-velox {self.work / 'build'}", calls)
        self.assertIn(f"test_membership.py check --tier merge --leave-out ctest-cugeo-geometry-velox {self.work / 'build'} ",
                      calls)

    def test_a_left_out_suite_that_is_unknown_or_also_selected_exits_before_any_suite(self) -> None:
        for options, message in ((("--leave-out", "no-such-suite"), "'no-such-suite' is not a gate suite"),
                                 (("--suites", "python-qualification,ctest-cugeo-geometry-velox", "--leave-out", "ctest-cugeo-geometry-velox"),
                                  "'ctest-cugeo-geometry-velox' is in both --suites and --leave-out")):
            with self.subTest(options=options):
                done = self.gate(*options)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertIn(message, done.stderr)
                self.assertFalse(self.calls.exists(), "no suite ran")

    def test_a_failing_raster_host_suite_fails_the_gate(self) -> None:
        self.env["SHIM_RASTER_EXIT"] = "1"
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL raster-host rc=1 ")

    def test_a_gate_missing_a_suite_result_fails(self) -> None:
        (self.work / "logs" / "status").mkdir(parents=True)
        self.rule("segv-parent", r"^uv .*ctest_timeout_retry\.py .*cugeo-geometry-cuda-build")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("FAIL ctest-cugeo-geometry-cuda: no result", done.stdout)

    def test_the_generic_route_follows_the_tier2_run_and_the_grade_covers_it(self) -> None:
        self.rule("3", r"^uv .*run\.py run --route generic ")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL tier2-generic rc=3 ")
        calls = self.calls.read_text().splitlines()
        default = next(i for i, line in enumerate(calls) if "run.py run --scale sf1" in line)
        generic = next(i for i, line in enumerate(calls) if "run.py run --route generic --scale sf1" in line)
        self.assertLess(default, generic)
        self.assertTrue(any("run.py report" in line and "--gate --differential" in line for line in calls))

    def ci_step(self) -> None:
        """Replace only the public sibling-launcher boundary; no container or cgroup facts are simulated."""
        launcher = self.work / "launcher" / "python3"
        launcher.parent.mkdir()
        launcher.write_text(SHIM)
        (self.work / "shims" / "python3").write_text(
            "#!/usr/bin/env bash\n"
            f'[[ ${{1-}} != */tools/ci_image_run.py ]] || exec "{launcher}" "$@"\n'
            f'exec "{shutil.which("python3")}" "$@"\n')
        for shim in (launcher, self.work / "shims" / "python3"):
            shim.chmod(0o755)
        self.env |= {"CUGEO_CI_STEP": "cugeo-ci-1-2-step-0123abcd", "SBR_MEM_MAX": "1G"}

    def test_in_a_ci_image_step_each_capped_suite_runs_in_its_own_sibling_and_its_status_passes_through(self) -> None:
        self.ci_step()
        self.rule("3", r"^python3 .*run\.py run --route generic ")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL tier2-generic rc=3 ")
        for suite in ("tier2-references", "live-tests", "tier2-run"):
            self.assertRegex(done.stdout, rf"(?m)^PASS {suite} ")
        launches = [line for line in self.calls.read_text().splitlines() if line.startswith("python3 ")]
        self.assertEqual(len(launches), 6, launches)
        for line in launches:
            self.assertRegex(line, r"^python3 \S*/tools/ci_image_run\.py sibling --memory 1G --gpu-run \S*/tools/gpu_run -- ")
        for command in ("run.py ref ", "tools/live_tests.py --build-dir ", "run.py run --scale sf1 ",
                        "run.py run --route generic --scale sf1 ", "run.py compare ", "run.py report "):
            self.assertEqual(sum(command in line for line in launches), 1, (command, launches))
        uv = [line for line in self.calls.read_text().splitlines() if line.startswith("uv ")]
        self.assertFalse([line for line in uv if "run.py ref " in line or "run.py run " in line
                          or "run.py compare " in line or "run.py report " in line
                          or "tools/live_tests.py --build-dir " in line], uv)

    def test_ci_tier2_grading_requires_siblings_and_propagates_each_failure(self) -> None:
        self.ci_step()
        rules = self.rules.read_text()
        for failing in (None, "compare", "report"):
            with self.subTest(failing=failing):
                self.rules.write_text(rules)
                self.calls.write_text("")
                self.rule("70", r"^uv .*run\.py (compare|report) ")
                if failing:
                    self.rule("17", rf"^python3 .*run\.py {failing} ")
                done = self.gate("--suites", "tier2")
                self.assertEqual(done.returncode, 1 if failing else 0, done.stdout + done.stderr)
                self.assertRegex(done.stdout, r"(?m)^FAIL tier2 rc=1 " if failing else r"(?m)^PASS tier2 ")
                launches = [line for line in self.calls.read_text().splitlines() if line.startswith("python3 ")]
                for command in ("compare", "report"):
                    matching = [line for line in launches if f"run.py {command} " in line]
                    self.assertEqual(len(matching), 1, launches)
                    launch = matching[0]
                    self.assertRegex(launch, r" sibling --memory 1G --gpu-run \S*/tools/gpu_run -- ")
                    self.assertIn(f"env SPATIALBENCH_DATA={self.work} ", launch)

    def test_tier2_routes_execute_the_cargo_reported_binary(self) -> None:
        for source in ("default", "environment", "config"):
            with self.subTest(source=source):
                package = self.cargo_gate_fixture(source)
                cargo_env = os.environ | {"CARGO_HOME": str(self.work / "cargo-home")}
                cargo_env.pop("CARGO_TARGET_DIR", None)
                if source == "environment":
                    cargo_env["CARGO_TARGET_DIR"] = str(package / "selected-target")
                elif source == "config":
                    config = package / ".cargo/config.toml"
                    config.parent.mkdir()
                    config.write_text('[build]\ntarget-dir = "selected-target"\n')
                subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=package, env=cargo_env,
                               check=True, capture_output=True)
                built = subprocess.run(["cargo", "build", "--release", "--locked", "--bin", "cugeo-geometry-query",
                                        "--message-format=json-render-diagnostics"], cwd=package, env=cargo_env,
                                       check=True, capture_output=True, text=True)
                artifact = package / "artifacts.jsonl"
                artifact.write_text(built.stdout)
                stale = package / "target/release/cugeo-geometry-query"
                if source != "default":
                    stale.parent.mkdir(parents=True)
                    stale.write_text("#!/usr/bin/env sh\necho stale\n")
                    stale.chmod(0o755)
                self.env["SHIM_CARGO_OUTPUT"] = str(artifact)
                self.env["SHIM_HELPER"] = str(package / "tools/cargo_artifacts.py")
                self.env["SHIM_EXEC_CUGEO_GEOMETRY_QUERY"] = "1"
                self.env["SHIM_EXEC_LOG"] = str(package / "executed.txt")
                self.env["SHIM_SX_LOG"] = str(package / "sx-paths.txt")
                if source == "environment":
                    self.env["CARGO_TARGET_DIR"] = cargo_env["CARGO_TARGET_DIR"]
                else:
                    self.env.pop("CARGO_TARGET_DIR", None)
                before_helpers = self.calls.read_text().count("uv run python tools/cargo_artifacts.py executable") \
                    if self.calls.exists() else 0
                done = self.gate("--suites", "tier2-run,tier2-generic",
                                 script=package / "tools/run_all_suites.sh")
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertGreater(self.calls.read_text().count("uv run python tools/cargo_artifacts.py executable"),
                                   before_helpers)
                self.assertEqual((package / "executed.txt").read_text().splitlines(), ["current", "current"])
                selected = str((package / ("target" if source == "default" else "selected-target") /
                                "release/cugeo-geometry-query"))
                self.assertEqual((package / "sx-paths.txt").read_text().splitlines(), [selected, selected])
                if source == "config":
                    (self.work / "logs/tier2-cargo.jsonl").write_text(json.dumps({
                        "reason": "compiler-artifact", "target": {"name": "cugeo-geometry-query", "kind": ["bin"]},
                        "executable": str(stale)}) + "\n")
                    before_builds = self.calls.read_text().count("cargo build --release --locked -p cugeo-geometry-execution")
                    generic = self.gate("--suites", "tier2-generic", script=package / "tools/run_all_suites.sh")
                    self.assertEqual(generic.returncode, 0, generic.stdout + generic.stderr)
                    self.assertGreater(self.calls.read_text().count("cargo build --release --locked -p cugeo-geometry-execution"),
                                       before_builds)
                    self.assertEqual((package / "executed.txt").read_text().splitlines(),
                                     ["current", "current", "current"])

    def test_tier2_artifact_or_build_failure_prevents_both_routes(self) -> None:
        self.env["SHIM_EXEC_CUGEO_GEOMETRY_QUERY"] = "1"
        self.env["SHIM_EXEC_LOG"] = str(self.work / "executed.txt")
        self.env["SHIM_SX_LOG"] = str(self.work / "sx-paths.txt")
        artifact = self.work / "cargo-artifact.jsonl"
        valid = artifact.read_text()
        for failure in ("missing", "malformed", "unusable", "ambiguous", "build"):
            with self.subTest(failure=failure):
                if failure == "missing":
                    artifact.write_text("")
                elif failure == "malformed":
                    artifact.write_text("not JSON\n")
                elif failure == "ambiguous":
                    artifact.write_text(valid + valid)
                elif failure == "unusable":
                    path = self.work / "unusable/cugeo-geometry-query"
                    path.parent.mkdir(exist_ok=True)
                    path.write_text("not executable")
                    artifact.write_text(json.dumps({"reason": "compiler-artifact",
                                                    "target": {"name": "cugeo-geometry-query", "kind": ["bin"]},
                                                    "executable": str(path)}) + "\n")
                else:
                    self.rule("7", r"^cargo build --release --locked -p cugeo-geometry-execution ", valid.strip())
                done = self.gate("--suites", "tier2-run,tier2-generic")
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertRegex(done.stdout, r"(?m)^FAIL tier2-run rc=[17] ")
                self.assertRegex(done.stdout, r"(?m)^FAIL tier2-generic rc=1 ")
                self.assertFalse((self.work / "executed.txt").exists())

    def test_inherited_build_state_and_reused_log_do_not_select_stale_binary(self) -> None:
        stale = self.work / "stale/cugeo-geometry-query"
        stale.parent.mkdir()
        stale.write_text("#!/usr/bin/env sh\necho stale\n")
        stale.chmod(0o755)
        record = self.work / "logs/tier2-cargo.jsonl"
        record.write_text(json.dumps({"reason": "compiler-artifact",
                                      "target": {"name": "cugeo-geometry-query", "kind": ["bin"]},
                                      "executable": str(stale)}) + "\n")
        host = self.gate("--suites", "cargo-fmt")
        self.assertEqual(host.returncode, 0, host.stdout + host.stderr)
        self.assertFalse(record.exists())
        record.write_text(json.dumps({"reason": "compiler-artifact",
                                      "target": {"name": "cugeo-geometry-query", "kind": ["bin"]},
                                      "executable": str(stale)}) + "\n")
        self.env["geometry_query_built"] = "passed"
        self.env["SHIM_EXEC_CUGEO_GEOMETRY_QUERY"] = "1"
        self.env["SHIM_EXEC_LOG"] = str(self.work / "executed.txt")
        self.env["SHIM_SX_LOG"] = str(self.work / "sx-paths.txt")
        done = self.gate("--suites", "tier2-run,tier2-generic")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual((self.work / "executed.txt").read_text().splitlines(), ["current", "current"])
        self.assertGreater(self.calls.read_text().count("cargo build --release --locked -p cugeo-geometry-execution"), 0)

    def test_a_failing_membership_check_fails_the_gate(self) -> None:
        self.rule("1", r"test_membership\.py check ", "FAIL python-api: a test: its build lists it at tier merge, but it did not run")
        done = self.gate("--tier", "nightly")
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL test-membership rc=1 ")
        self.assertRegex(done.stdout, r"(?m)^gate: pass=\d+ skip=0 fail=1 lanes=ok$")
        logs = self.work / "logs"
        self.assertIn(f"test_membership.py check --tier nightly {self.work / 'build'} {logs}", self.calls.read_text())

    def test_a_failing_membership_preflight_stops_the_gate_before_any_lane(self) -> None:
        self.rule("1", r"test_membership\.py preflight ", "FAIL ctest-cugeo-geometry-cuda: a tree is not up to date")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL test-membership-preflight rc=1 ")
        self.assertIn("gate: stopped before the lanes: test-membership-preflight failed", done.stdout)
        self.assertRegex(done.stdout, r"(?m)^gate: pass=1 skip=0 fail=1 lanes=not-started$")
        self.assertEqual([line for line in self.logged()
                          if not line.startswith("uv run python") and not TOOLCHAIN_QUERIES.match(line)], [])
        self.assertIn(f"test_membership.py preflight {self.work / 'build'}", self.calls.read_text())

    def test_a_rust_toolchain_other_than_the_pin_stops_the_gate_before_any_lane(self) -> None:
        # The cargo suites lint and format with whatever toolchain runs them; only the pinned one is clean.
        self.env["SHIM_RUSTC_RELEASE"] = "1.99.1"
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL rust-toolchain rc=1 ")
        self.assertIn("gate: stopped before the lanes: rust-toolchain failed", done.stdout)
        self.assertRegex(done.stdout, r"(?m)^gate: pass=1 skip=0 fail=1 lanes=not-started$")
        self.assertIn(f"reports release '1.99.1', not the pinned {pinned_release()}",
                      (self.work / "logs" / "rust-toolchain.log").read_text())
        self.assertEqual([line for line in self.logged()
                          if not line.startswith("uv run python") and not TOOLCHAIN_QUERIES.match(line)], [])

    def test_a_lane_killed_by_a_signal_fails_the_gate(self) -> None:
        self.rule("segv-parent", r"^uv .*ctest_timeout_retry\.py .*cugeo-geometry-cuda-build")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("FAIL lane gpu1 exited rc=139", done.stdout)
        self.assertIn("FAIL ctest-cugeo-geometry-cuda: no result", done.stdout)

    def test_site_build_failures_do_not_change_full_or_scoped_feature_verdicts(self) -> None:
        self.rule("1", r"^uv .*tools/docs_site\.py ")
        for selection in ((), ("--suites", "python-qualification,raster-host")):
            with self.subTest(selection=selection):
                done = self.gate(*selection)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertNotIn("docs-site", done.stdout)
                self.assertNotIn("tools/docs_site.py", self.calls.read_text())

    def test_a_ctest_regex_selects_the_tests_of_each_ctest_suite_and_ctest_fails_a_suite_it_matches_none_of(
            self) -> None:
        done = self.gate("--tier", "on-demand", "--suites", "ctest-cugeo-geometry-cuda", "--ctest-regex", "^a b$")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        [call] = [line for line in self.calls.read_text().splitlines() if line.startswith("ctest ")]
        self.assertIn("--no-tests=error -L ^tier:(merge|nightly|on-demand)$ -R ^a b$ --output-junit ", call)
        self.assertIn("/cugeo-geometry-cuda-build ", call)
        # ctest exits 8 when -R matches no test (--no-tests=error); that suite fails.
        self.rule("8", r"^ctest .* -R \^nothing\$ ")
        done = self.gate("--suites", "ctest-cugeo-geometry-cuda,ctest-cugeo-geometry-cudf", "--ctest-regex", "^nothing$")
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cuda rc=8 ")
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cudf rc=8 ")
        self.calls.unlink()
        self.assertEqual(self.gate("--suites", "ctest-cugeo-geometry-cuda").returncode, 0)
        self.assertNotIn(" -R ", self.calls.read_text())

    def test_a_failing_cudf_interop_ctest_fails_the_gate(self) -> None:
        self.rule("8", r"^ctest .*cugeo-geometry-cudf-interop-build")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cudf-interop rc=8 ")
        self.assertRegex(done.stdout, r"(?m)^PASS ctest-cugeo-geometry-cuda ")

    def test_a_failing_cugeo_geometry_velox_ctest_fails_the_gate(self) -> None:
        self.rule("8", r"^ctest .*cugeo-geometry-velox/adapter-build")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-velox rc=8 ")
        self.assertRegex(done.stdout, r"(?m)^PASS ctest-cugeo-geometry-cudf-interop ")
        calls = self.calls.read_text().splitlines()
        ctests = [line for line in calls if line.startswith("ctest ")]
        interop = next(i for i, line in enumerate(ctests) if "cugeo-geometry-cudf-interop-build" in line)
        velox = next(i for i, line in enumerate(ctests) if "cugeo-geometry-velox/adapter-build" in line)
        self.assertLess(interop, velox)

    def whole_gpu_calls(self) -> list[str]:
        return [line for line in self.logged() if line.startswith("ctest ") and "-L ^whole-gpu$" in line]

    def test_the_whole_gpu_ctests_run_once_after_every_lane_and_the_lane_leaves_them_out(self) -> None:
        release = self.work / "release-cudf"
        self.rule("hold", r"^ctest .*cugeo-geometry-cudf-build", str(release))
        gate = self.gate_process("gate")
        self.addCleanup(release.touch)
        self.eventually(lambda: "ctest holding" in self.logged(), "the GPU 2 lane's ctest to start")
        self.eventually((self.work / "logs-gate/status/ctest-cugeo-geometry-velox").exists, "the GPU 1 lane to end")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.assertEqual(self.whole_gpu_calls(), [], "the whole-gpu ctests ran while GPU 2 lane ran")
            time.sleep(0.05)
        release.touch()
        self.assertEqual(gate.wait(timeout=120), 0, (self.work / "gate.stderr").read_text())
        calls = self.logged()
        [whole] = self.whole_gpu_calls()
        self.assertIn("/cugeo-geometry-cudf-interop-build ", whole)
        self.assertIn(" -j 1 ", whole)
        self.assertIn(" --no-tests=error -L ^tier:(merge)$ -L ^whole-gpu$ ", whole)
        self.assertTrue(whole.endswith("/logs-gate/ctest-cugeo-geometry-cudf-interop-whole-gpu.junit.xml"), whole)
        [lane] = [line for line in calls if line.startswith("ctest ") and "/cugeo-geometry-cudf-interop-build " in line
                  and line != whole]
        self.assertIn(" -L ^tier:(merge)$ -LE ^whole-gpu$ ", lane)
        # The last suites of the GPU 2 and CPU lanes, tier2-generic and tier2-references, run before the whole-gpu
        # ctests start.
        for last in ("run.py run --route generic", "run.py ref "):
            self.assertGreater(calls.index(whole), max(i for i, line in enumerate(calls) if last in line), last)

    def test_the_whole_gpu_ctests_wait_for_every_job_beside_the_gate(self) -> None:
        self.env["CUGEO_GPU_SLOTS"] = "3"
        release = self.work / "release-cudf"
        self.rule("hold", r"^ctest .*cugeo-geometry-cudf-build", str(release))
        gate = self.gate_process("gate")
        self.addCleanup(release.touch)
        self.eventually(lambda: "ctest holding" in self.logged(), "the GPU 2 lane's ctest to start")
        self.job("b")
        self.eventually(lambda: "b start" in self.logged(), "the job to start in the slot the gate does not hold")
        release.touch()
        log = self.work / "logs-gate/ctest-cugeo-geometry-cudf-interop-whole-gpu.log"
        self.eventually(lambda: log.exists() and "waiting" in log.read_text(), "the whole-gpu ctests to wait")
        self.assertEqual(self.whole_gpu_calls(), [])
        (self.work / "release-b").touch()
        self.assertEqual(gate.wait(timeout=120), 0, (self.work / "gate.stderr").read_text())
        self.assertEqual(len(self.whole_gpu_calls()), 1)
        self.assertGreater(self.logged().index(self.whole_gpu_calls()[0]), self.logged().index("b start"))

    def test_the_whole_gpu_suite_fails_when_its_tier_holds_no_whole_gpu_test(self) -> None:
        # The whole-gpu ctest is real, over a tree of one test: with no whole-gpu test, --no-tests=error fails the
        # suite; the lane's ctest stays the shim.
        real = shutil.which("ctest", path=os.environ["PATH"])
        self.assertIsNotNone(real)
        shim = self.work / "shims/ctest"
        shim.write_text(SHIM.replace('echo "$line" >>"$SHIM_LOG"\n', 'echo "$line" >>"$SHIM_LOG"\n'
                                     f'case " $* " in *" -L ^whole-gpu\\$ "*) exec "{real}" "$@" ;; esac\n', 1))
        tree = self.work / "build/cugeo-geometry-cudf-interop-build"
        tree.mkdir(parents=True)
        for labels, verdict in (("tier:merge", "FAIL"), ("tier:merge;whole-gpu", "PASS")):
            with self.subTest(labels=labels):
                (tree / "CTestTestfile.cmake").write_text(
                    f'add_test(one /bin/true)\nset_tests_properties(one PROPERTIES LABELS "{labels}")\n')
                done = self.gate("--suites", "ctest-cugeo-geometry-cudf-interop,ctest-cugeo-geometry-cudf-interop-whole-gpu")
                self.assertEqual(done.returncode, int(verdict == "FAIL"), done.stdout + done.stderr)
                self.assertRegex(done.stdout, rf"(?m)^{verdict} ctest-cugeo-geometry-cudf-interop-whole-gpu ")
                self.assertRegex(done.stdout, r"(?m)^PASS ctest-cugeo-geometry-cudf-interop ")
                junit = (self.work / "logs/ctest-cugeo-geometry-cudf-interop-whole-gpu.junit.xml")
                self.assertEqual('name="one"' in junit.read_text(), verdict == "PASS")

    def test_the_whole_gpu_suite_fails_when_a_test_it_selects_skips(self) -> None:
        # The whole-gpu ctest is real, over a tree of two whole-gpu tests that skip with 77 as the initchecks' stub
        # does without compute-sanitizer; ctest passes such a run, the suite does not.
        real = shutil.which("ctest", path=os.environ["PATH"])
        self.assertIsNotNone(real)
        shim = self.work / "shims/ctest"
        shim.write_text(SHIM.replace('echo "$line" >>"$SHIM_LOG"\n', 'echo "$line" >>"$SHIM_LOG"\n'
                                     f'case " $* " in *" -L ^whole-gpu\\$ "*) exec "{real}" "$@" ;; esac\n', 1))
        tree = self.work / "build/cugeo-geometry-cudf-interop-build"
        tree.mkdir(parents=True)
        for exits, verdict in (((77, 77), "FAIL"), ((0, 77), "FAIL"), ((0, 0), "PASS")):
            with self.subTest(exits=exits):
                (tree / "CTestTestfile.cmake").write_text("".join(
                    f'add_test({name} /bin/sh -c "exit {code}")\nset_tests_properties({name} PROPERTIES LABELS '
                    f'"tier:merge;whole-gpu" SKIP_RETURN_CODE 77)\n' for name, code in zip(("one", "two"), exits)))
                done = self.gate("--suites", "ctest-cugeo-geometry-cudf-interop,ctest-cugeo-geometry-cudf-interop-whole-gpu")
                self.assertEqual(done.returncode, int(verdict == "FAIL"), done.stdout + done.stderr)
                self.assertRegex(done.stdout, rf"(?m)^{verdict} ctest-cugeo-geometry-cudf-interop-whole-gpu ")
                log = (self.work / "logs/ctest-cugeo-geometry-cudf-interop-whole-gpu.log").read_text()
                for name, code in zip(("one", "two"), exits):
                    self.assertEqual(f"FAIL {name} (SKIP_RETURN_CODE=77): did not execute and pass" in log,
                                     code == 77, log)

    def timeout_gate(self, properties: dict[str, str] | None = None, after: str = "",
                     **scripts: str) -> subprocess.CompletedProcess:
        """A gate of ctest-cugeo-geometry-cuda over a real ctest tree of one test per keyword, which runs the shell script
        it is given; a test named `flaky_*` has a 1 s TIMEOUT. A script's `$M` is the directory of the markers it
        leaves for `marked`; `properties` adds CMake test properties by test name, and `after` is shell run
        after each ctest, with its arguments, before it returns ctest's status."""
        real = shutil.which("ctest", path=os.environ["PATH"])
        self.assertIsNotNone(real)
        shim = self.work / "shims/ctest"
        shim.write_text(SHIM.replace('echo "$line" >>"$SHIM_LOG"\n', 'echo "$line" >>"$SHIM_LOG"\n'
                                     f'case " $* " in *" --test-dir "*"/cugeo-geometry-cuda-build "*) "{real}" "$@"; rc=$?; {after or ":"}; exit $rc ;; esac\n', 1))
        self.markers = self.work / "markers"
        self.markers.mkdir(exist_ok=True)
        tree = self.work / "build/cugeo-geometry-cuda-build"
        tree.mkdir(parents=True, exist_ok=True)
        text = ""
        for name, script in scripts.items():
            path = self.work / f"{name}.sh"
            path.write_text(f"M={self.markers}\nnow() {{ date +%s.%N; }}\n{script}\n")
            text += f'add_test({name} /bin/sh {path})\nset_tests_properties({name} PROPERTIES LABELS "tier:merge"'
            text += " TIMEOUT 1" if name.startswith("flaky") else ""
            text += f" {(properties or {}).get(name, '')})\n"
        (tree / "CTestTestfile.cmake").write_text(text)
        return self.gate("--suites", "ctest-cugeo-geometry-cuda")

    def marked(self, name: str) -> list[float]:
        path = self.markers / name
        return [float(line) for line in path.read_text().split()] if path.exists() else []

    # `flaky` hangs the first time it runs and passes after; `slow` ends the parallel phase 2 s in.
    @staticmethod
    def flaky(name: str) -> str:
        return (f'now >>"$M/{name}"; n=$(wc -l <"$M/{name}"); echo ATTEMPT-$n-{name}; '
                f'[ "$n" -gt 1 ] || sleep 30')

    @staticmethod
    def flaky_pair(name: str) -> str:
        """Hangs the first time; the second run records its start and end, 0.5 s apart."""
        return (f'now >>"$M/{name}"; [ "$(wc -l <"$M/{name}")" -gt 1 ] || sleep 30; '
                f'now >"$M/{name}.start"; sleep 0.5; now >"$M/{name}.end"')

    SLOW = 'sleep 2; now >"$M/slow"'

    def test_a_test_that_times_out_in_the_parallel_phase_is_retried_serially_after_it_and_passes(self) -> None:
        done = self.timeout_gate(flaky_one=self.flaky("flaky_one"), slow=self.SLOW)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^PASS ctest-cugeo-geometry-cuda ")
        self.assertEqual(len(re.findall(r"(?m)^TIMEOUT ", done.stdout)), 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^TIMEOUT ctest-cugeo-geometry-cuda \(retried once\): flaky_one log=\S+$")
        first, retry = self.marked("flaky_one")
        [ended] = self.marked("slow")
        self.assertLess(first, ended)
        self.assertGreater(retry, ended, "the retry started before the parallel phase ended")
        junit = ElementTree.parse(self.work / "logs/ctest-cugeo-geometry-cuda.junit.xml").getroot()
        self.assertEqual(sorted(case.get("name") for case in junit.iter("testcase")), ["flaky_one", "slow"])
        self.assertEqual([case.get("status") for case in junit.iter("testcase")], ["run", "run"])
        self.assertEqual(junit.get("failures"), "0")
        raw = (self.work / "logs/ctest-cugeo-geometry-cuda.LastTest.log").read_text()
        self.assertIn("ATTEMPT-1-flaky_one", raw)
        self.assertIn("ATTEMPT-2-flaky_one", raw)
        self.assertLess(raw.index("ATTEMPT-1-flaky_one"), raw.index("ATTEMPT-2-flaky_one"))
        [flaky] = [case for case in junit.iter("testcase") if case.get("name") == "flaky_one"]
        self.assertIn("ATTEMPT-2-flaky_one", flaky.findtext("system-out"))
        self.assertNotIn("ATTEMPT-1-flaky_one", flaky.findtext("system-out"))

    def test_a_test_that_times_out_in_both_phases_fails_the_suite(self) -> None:
        done = self.timeout_gate(flaky_two='now >>"$M/flaky_two"; sleep 30', slow=self.SLOW)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cuda rc=8 ")
        self.assertEqual(len(self.marked("flaky_two")), 2, "exactly one retry")
        junit = ElementTree.parse(self.work / "logs/ctest-cugeo-geometry-cuda.junit.xml").getroot()
        self.assertEqual(junit.get("failures"), "1")

    def test_a_test_that_fails_without_timing_out_is_not_retried(self) -> None:
        done = self.timeout_gate(bad='now >>"$M/bad"; exit 1', slow=self.SLOW)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cuda rc=8 ")
        self.assertNotIn("TIMEOUT", done.stdout)
        self.assertEqual(len(self.marked("bad")), 1)

    def test_a_timeout_that_passes_the_retry_does_not_pass_a_suite_with_another_failure(self) -> None:
        done = self.timeout_gate(flaky_three=self.flaky("flaky_three"),
                                 bad='now >>"$M/bad"; exit 1')
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cuda rc=8 ")
        self.assertEqual(len(self.marked("flaky_three")), 2)
        self.assertEqual(len(self.marked("bad")), 1)
        junit = ElementTree.parse(self.work / "logs/ctest-cugeo-geometry-cuda.junit.xml").getroot()
        self.assertEqual(junit.get("failures"), "1")

    def test_tests_that_time_out_together_are_retried_one_at_a_time(self) -> None:
        done = self.timeout_gate(flaky_a=self.flaky_pair("flaky_a"), flaky_b=self.flaky_pair("flaky_b"))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^TIMEOUT ctest-cugeo-geometry-cuda \(retried once\): flaky_a flaky_b log=\S+$")
        (a_start, b_start), (a_end, b_end) = ([self.marked(f"flaky_{x}.{edge}")[0] for x in "ab"]
                                              for edge in ("start", "end"))
        self.assertTrue(a_end <= b_start or b_end <= a_start, "the retries overlapped")

    def test_a_failure_whose_output_imitates_a_timeout_summary_fails_the_suite(self) -> None:
        summary = "printf 'The following tests FAILED:\\n\\t  1 - flaky_nested (Timeout)\\n'"
        done = self.timeout_gate(flaky_nested=self.flaky("flaky_nested"), bad=f'{summary}; exit 1')
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cuda rc=8 ")
        self.assertEqual(len(self.marked("flaky_nested")), 2)
        junit = ElementTree.parse(self.work / "logs/ctest-cugeo-geometry-cuda.junit.xml").getroot()
        self.assertEqual({case.get("name"): case.find("failure") is not None for case in junit.iter("testcase")},
                         {"flaky_nested": False, "bad": True})

    def test_a_test_that_times_out_and_then_skips_does_not_pass_the_suite(self) -> None:
        skip = 'now >>"$M/flaky_skip"; [ "$(wc -l <"$M/flaky_skip")" -gt 1 ] && exit 77; sleep 30'
        done = self.timeout_gate({"flaky_skip": "SKIP_RETURN_CODE 77"}, flaky_skip=skip)
        self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cuda rc=8 ")
        self.assertEqual(len(self.marked("flaky_skip")), 2)

    @unittest.skipIf(os.geteuid() == 0, "root reads a report whatever its mode")
    def test_an_unreadable_report_keeps_ctests_status_and_both_logs(self) -> None:
        unreadable = 'chmod 000 "${@: -1}"'
        for phase, after in (("retry", f'case " $* " in *" -R "*) {unreadable} ;; esac'),
                             ("first run", f'case " $* " in *" -R "*) ;; *) {unreadable} ;; esac')):
            with self.subTest(phase=phase):
                shutil.rmtree(self.work / "markers", ignore_errors=True)
                done = self.timeout_gate(after=after, flaky_one=self.flaky("flaky_one"))
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cuda rc=8 ")
                self.assertNotIn("Traceback", done.stdout)
                self.assertEqual(len(self.marked("flaky_one")), 2 if phase == "retry" else 1)
                if phase == "retry":
                    raw = (self.work / "logs/ctest-cugeo-geometry-cuda.LastTest.log").read_text()
                    self.assertIn("ATTEMPT-1-flaky_one", raw)
                    self.assertIn("ATTEMPT-2-flaky_one", raw)

    def fixture_gate(self, cleanup_exit: int) -> subprocess.CompletedProcess:
        return self.timeout_gate(
            {"fx_setup": 'FIXTURES_SETUP fx', "fx_clean": 'FIXTURES_CLEANUP fx', "flaky_fx": 'FIXTURES_REQUIRED fx'},
            fx_setup='now >>"$M/fx_setup"', fx_clean=f'now >>"$M/fx_clean"; exit {cleanup_exit}',
            flaky_fx=self.flaky("flaky_fx"))

    def test_a_retry_neither_reruns_fixture_tests_nor_hides_a_failed_cleanup(self) -> None:
        for cleanup_exit in (1, 0):
            with self.subTest(cleanup_exit=cleanup_exit):
                shutil.rmtree(self.work / "markers", ignore_errors=True)
                done = self.fixture_gate(cleanup_exit)
                self.assertEqual(done.returncode, cleanup_exit, done.stdout + done.stderr)
                self.assertEqual((len(self.marked("fx_setup")), len(self.marked("fx_clean")),
                                  len(self.marked("flaky_fx"))), (1, 1, 2))
                junit = ElementTree.parse(self.work / "logs/ctest-cugeo-geometry-cuda.junit.xml").getroot()
                self.assertEqual(junit.get("failures"), str(cleanup_exit))

    def test_a_whole_device_suite_runs_only_in_the_whole_device_phase(self) -> None:
        # A package whose membership tables mark ctest-cugeo-geometry-cuda whole-device: the GPU 1 lane leaves it to the
        # whole-device phase, which runs it once, one test at a time, under gpu_run --all.
        package = self.cargo_gate_fixture("whole-device")
        membership = package / "tools/membership"
        membership.unlink()
        shutil.copytree(ROOT / "tools/membership", membership, ignore=shutil.ignore_patterns("__pycache__"))
        tables = membership / "tables.py"
        registration = ('Suite("ctest-cugeo-geometry-cuda", "ctest", tree="cugeo-geometry-cuda-build", '
                        'source="backends/cuda", prebuilt=True)')
        self.assertIn(registration, tables.read_text())
        tables.write_text(tables.read_text().replace(registration, registration[:-1] + ", whole_device=True)"))
        done = self.gate("--suites", "ctest-cugeo-geometry-cuda,ctest-cugeo-geometry-cudf-interop",
                         script=package / "tools/run_all_suites.sh")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        [call] = [line for line in self.logged() if line.startswith("ctest ") and "/cugeo-geometry-cuda-build " in line]
        self.assertIn(" -j 1 ", call)
        rows = [line.split("\t") for line in (self.work / "logs/timeline.tsv").read_text().splitlines()[1:]]
        self.assertEqual({row[0]: row[1] for row in rows},
                         {"ctest-cugeo-geometry-cuda": "whole-device", "ctest-cugeo-geometry-cudf-interop": "gpu1"})

    def test_overlapping_gates_pass_in_turn(self) -> None:
        # Two gates hold two of the four slots each. The first to end its lanes releases them, and its
        # whole-device phase waits for the other gate's lanes instead of failing.
        self.env["CUGEO_GPU_SLOTS"] = "4"
        releases = {name: self.work / f"release-{name}-ctest" for name in ("one", "two")}
        for name, release in releases.items():
            self.rule("hold", rf"^ctest .*cugeo-geometry-cuda-build .*/logs-{name}/", str(release))
            self.addCleanup(release.touch)
        one = self.gate_process("one")
        self.eventually(lambda: self.logged().count("ctest holding") == 1, "gate one's lanes to run")
        two = self.gate_process("two")
        self.eventually(lambda: self.logged().count("ctest holding") == 2, "gate two's lanes to run beside them")
        releases["one"].touch()
        log = self.work / "logs-one/ctest-cugeo-geometry-cudf-interop-whole-gpu.log"
        self.eventually(lambda: log.exists() and "waiting" in log.read_text(),
                        "gate one's whole-device phase to wait for gate two")
        self.assertIsNone(one.poll(), log.read_text())
        self.assertEqual(self.whole_gpu_calls(), [])
        releases["two"].touch()
        for name, gate in (("one", one), ("two", two)):
            self.assertEqual(gate.wait(timeout=120), 0, (self.work / f"{name}.stderr").read_text())
            whole = (self.work / f"logs-{name}/ctest-cugeo-geometry-cudf-interop-whole-gpu.log").read_text()
            self.assertNotIn("refused", whole)
        self.assertEqual([call.split("/logs-")[1].split("/")[0] for call in self.whole_gpu_calls()], ["one", "two"])

    def test_ctest_raw_logs_survive_pass_failure_and_timeout_and_missing_output_is_disclosed(self) -> None:
        shim = self.work / "shims/ctest"
        shim.write_text(SHIM.replace('echo "$line" >>"$SHIM_LOG"\n', 'echo "$line" >>"$SHIM_LOG"\n'
                                     'case $* in *cugeo-geometry-cuda-build*) '
                                     'if [ -n "$SHIM_LAST" ]; then mkdir -p "$2/Testing/Temporary" && '
                                     'cp "$SHIM_LAST" "$2/Testing/Temporary/LastTest.log"; fi ;; esac\n', 1))
        raw = b"1/1 Test: selected\nassertion failure\n" + bytes(range(256)) * 32
        raw_input = self.work / "LastTest.log"
        raw_input.write_bytes(raw)
        last = self.work / "build/cugeo-geometry-cuda-build/Testing/Temporary/LastTest.log"
        last.parent.mkdir(parents=True)
        exported = self.work / "logs/ctest-cugeo-geometry-cuda.LastTest.log"
        rules = self.rules.read_text()
        cases = (("pass", 0, "", False), ("failure", 8, "truncated failure", False),
                 ("timeout", 8, f"Test #{1}: selected ***Timeout", False),
                 ("handled timeout", 124, f"Test #{1}: selected ***Timeout", False),
                 ("timeout retry", 0, f"Test #{1}: selected ***Timeout", False),
                 ("missing", 8, "", True))
        for name, status, output, missing in cases:
            with self.subTest(name=name):
                self.rules.write_text(rules)
                self.rule(str(status), r"^ctest .*cugeo-geometry-cuda-build", output)
                self.env["SHIM_LAST"] = "" if missing else str(raw_input)
                last.write_bytes(b"stale tree log")
                exported.write_bytes(b"stale exported log")
                done = self.gate("--suites", "ctest-cugeo-geometry-cuda")
                self.assertEqual(done.returncode, int(status != 0), done.stdout + done.stderr)
                verdict = (self.work / "logs/status/ctest-cugeo-geometry-cuda").read_text().strip()
                self.assertEqual(verdict, "FAIL" if status else "PASS")
                if status:
                    self.assertIn(f"FAIL ctest-cugeo-geometry-cuda rc={status} ", done.stdout)
                if missing:
                    self.assertFalse(last.exists())
                    self.assertFalse(exported.exists())
                    self.assertIn("RAW LOG UNAVAILABLE ctest-cugeo-geometry-cuda:", done.stdout)
                else:
                    self.assertTrue(exported.is_file(), done.stdout + done.stderr)
                    self.assertEqual(exported.read_bytes(), raw)
                if "Timeout" in output:
                    self.assertIn("TIMEOUT ctest-cugeo-geometry-cuda (retried once): selected ", done.stdout)

    def test_a_sanitizer_attach_retry_is_named_even_when_its_repeat_passed(self) -> None:
        # ctest's LastTest.log: a block per test run, the runner's retry line inside the test's output.
        last = textwrap.dedent("""\
            2/9 Testing: sdk_index_racecheck
            2/9 Test: sdk_index_racecheck
            Output:
            ----------------------------------------------------------
            ========= Error: Device not supported. Please refer to the "Supported Devices" section
            SANITIZER ATTACH RETRY: /cuda/compute-sanitizer --tool racecheck: could not attach
            ========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
            <end of output>
            3/9 Test: sdk_join_memcheck
            Output:
            client: SANITIZER ATTACH RETRY: printed by the client
            <end of output>
            """)
        shim = self.work / "shims/ctest"
        shim.write_text(SHIM.replace('echo "$line" >>"$SHIM_LOG"\n', 'echo "$line" >>"$SHIM_LOG"\n'
                                     'case $* in *cugeo-geometry-cuda-build*) mkdir -p "$2/Testing/Temporary" && '
                                     'cp "$SHIM_LAST" "$2/Testing/Temporary/LastTest.log" ;; esac\n', 1))
        (self.work / "LastTest.log").write_text(last)
        self.env["SHIM_LAST"] = str(self.work / "LastTest.log")
        # A LastTest.log an earlier ctest left in a tree names nothing.
        stale = self.work / "build/cugeo-geometry-cudf-build/Testing/Temporary/LastTest.log"
        stale.parent.mkdir(parents=True)
        stale.write_text(last)
        done = self.gate()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        logs = self.work / "logs"
        self.assertEqual([line for line in done.stdout.splitlines() if line.startswith("SANITIZER ATTACH RETRY")],
                         [f"SANITIZER ATTACH RETRY ctest-cugeo-geometry-cuda (retried once): sdk_index_racecheck "
                          f"log={logs}/ctest-cugeo-geometry-cuda.LastTest.log"])
        self.assertEqual((logs / "ctest-cugeo-geometry-cuda.LastTest.log").read_text(), last)
        self.assertFalse(stale.exists())

    def test_the_cugeo_geometry_velox_ctests_load_the_extracted_host_libraries(self) -> None:
        # The adapter's binaries link glog, gflags, libunwind and Boost from the ubuntu-deps.sh prefix that
        # build.sh extracts into cugeo-geometry-velox/deps, which the system loader does not search.
        shim = self.work / "shims/ctest"
        shim.write_text(SHIM.replace('echo "$line" >>"$SHIM_LOG"\n', 'echo "$line" >>"$SHIM_LOG"\n'
                                     'echo "ctest-env $* LD_LIBRARY_PATH=${LD_LIBRARY_PATH-unset}" >>"$SHIM_LOG"\n',
                                     1))
        self.env["LD_LIBRARY_PATH"] = "/caller/lib"
        done = self.gate()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        triplet = subprocess.run(["gcc", "-dumpmachine"], capture_output=True, text=True, check=True).stdout.strip()
        environments = [line.rsplit(" LD_LIBRARY_PATH=", 1) for line in self.logged()
                        if line.startswith("ctest-env ")]
        velox = [path for call, path in environments if "cugeo-geometry-velox/adapter-build" in call]
        self.assertEqual(velox, [f"{self.work / 'build'}/cugeo-geometry-velox/deps/usr/lib/{triplet}:/caller/lib"])
        self.assertNotIn("cugeo-geometry-velox/deps", " ".join(path for call, path in environments
                                                      if "cugeo-geometry-velox/adapter-build" not in call))

    def gate_process(self, name: str) -> subprocess.Popen:
        stderr = (self.work / f"{name}.stderr").open("w")
        self.addCleanup(stderr.close)
        process = subprocess.Popen(["bash", str(SCRIPT), "--log-dir", str(self.work / f"logs-{name}"),
                                    str(self.work / "build"), str(self.work / "sf1")],
                                   env=self.env, stdout=subprocess.DEVNULL, stderr=stderr, start_new_session=True)
        self.addCleanup(end_group, process)
        if "RELEASE_PRODUCERS" in self.env:
            self.addCleanup(self.await_release_writers, process, tuple(self.env["RELEASE_PRODUCERS"].split()))
        return process

    def job(self, name: str) -> subprocess.Popen:
        """A normal gpu_run job that logs "<name> start" and runs until the file release-<name> exists."""
        stderr = (self.work / f"{name}.stderr").open("w")
        self.addCleanup(stderr.close)
        release = self.work / f"release-{name}"
        script = f'echo "{name} start" >>"$SHIM_LOG"; while [ ! -e "{release}" ]; do sleep 0.02; done'
        process = subprocess.Popen([str(GPU_RUN), "--", "sh", "-c", script], env=self.env, stderr=stderr,
                                   start_new_session=True)
        self.addCleanup(end_group, process, 30)
        self.addCleanup(release.touch)
        return process

    def eventually(self, condition, what: str) -> None:
        """Polls until `condition` holds. The deadline only bounds a hang: every awaited event happens on its own,
        however loaded the host, and no assertion depends on how long it took."""
        deadline = time.monotonic() + HANG_BOUND_SECONDS
        while not condition():
            self.assertLess(time.monotonic(), deadline, f"timed out waiting for {what}")
            time.sleep(0.02)

    def logged(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []

    def waiting(self, name: str) -> bool:
        return "waiting" in (self.work / f"{name}.stderr").read_text()

    def test_the_host_suites_are_gate_suites(self) -> None:
        host = subprocess.run(["bash", str(SCRIPT), "--list-host-suites"], capture_output=True, text=True,
                              check=True).stdout.split()
        every = subprocess.run(["bash", str(SCRIPT), "--list-suites"], capture_output=True, text=True,
                               check=True).stdout.split()
        self.assertTrue(host)
        self.assertEqual(len(host), len(set(host)), host)
        self.assertLessEqual(set(host), set(every))

    def env_lines(self) -> list[str]:
        return sorted({line.split(" ", 2)[2] for line in self.logged() if line.split(" ", 2)[1:2] == ["env"]})

    def test_a_host_only_selection_takes_no_admission_and_sees_no_device(self) -> None:
        host = subprocess.run(["bash", str(SCRIPT), "--list-host-suites"], capture_output=True, text=True,
                              check=True).stdout.split()
        # Admission here would exit 2: the lock directory is missing.
        self.env |= {"SHIM_LOG_ENV": "1", "CUDA_VISIBLE_DEVICES": "GPU-0", "CUGEO_GPU_LOCK_DIR": str(self.work / "x"),
                     "CUGEO_GPU_SLOTS": "2", "CUGEO_GPU_HELD": "[]", "CUGEO_GPU_ANY": "1"}
        done = self.gate("--suites", ",".join(host))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(sorted(re.findall(r"(?m)^PASS (\S+) ", done.stdout)), sorted(host))
        self.assertEqual(self.env_lines(), ["CUDA_VISIBLE_DEVICES= "])
        self.assertFalse((self.work / "x").exists())

    def test_a_selection_with_a_gpu_suite_takes_admission_for_all_its_suites(self) -> None:
        self.env["SHIM_LOG_ENV"] = "1"
        done = self.gate("--suites", "cargo-fmt,ctest-cugeo-geometry-cuda")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(sorted(re.findall(r"(?m)^PASS (\S+) ", done.stdout)), ["cargo-fmt", "ctest-cugeo-geometry-cuda"])
        self.assertEqual(self.env_lines(), ["CUDA_VISIBLE_DEVICES=unset CUGEO_GPU_HELD CUGEO_GPU_LOCK_DIR "
                                            "CUGEO_GPU_SLOTS "])
        self.calls.unlink()
        self.env["CUGEO_GPU_LOCK_DIR"] = str(self.work / "missing")
        done = self.gate("--suites", "cargo-fmt,ctest-cugeo-geometry-cuda")
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertEqual(self.logged(), [])

    def test_a_gate_takes_train_admission_and_only_ordinary_admission_takes_one_slot_at_ordinary_priority(
            self) -> None:
        package = self.cargo_gate_fixture("admission")
        stub = package / "tools/gpu_run"
        stub.write_text('#!/usr/bin/env bash\necho "gpu_run $*" >>"$SHIM_LOG"\n'
                        'case $1 in --slot-count) echo 4 ;; --held) exit 1 ;; esac\n')
        script = package / "tools/run_all_suites.sh"
        # The stub reports 4 slots, the device not held, and runs nothing it admits, so the suite has no result.
        for extra, admission in (((), "--slots 2 --priority train"), (("--ordinary-admission",), "")):
            with self.subTest(extra=extra):
                self.calls.unlink(missing_ok=True)
                options = ("--suites", "ctest-cugeo-geometry-cuda", *extra)
                done = self.gate(*options, script=script)
                self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
                self.assertRegex(done.stdout, r"(?m)^FAIL ctest-cugeo-geometry-cuda: no result ")
                self.assertRegex(done.stdout, r"(?m)^gate: pass=0 skip=0 fail=1 lanes=ok$")
                arguments = " ".join(("--log-dir", str(self.work / "logs"), *options, str(self.work / "build"),
                                      str(self.work / "sf1")))
                held = [] if extra else ["gpu_run --slot-count"]
                self.assertEqual(self.logged(), [*held, f"gpu_run --held --slots {2 if not extra else 1}",
                                                 f"gpu_run {admission}{' ' if admission else ''}-- bash {script} "
                                                 f"{arguments}"])
                self.assertNotIn("GPU admission", done.stdout)
        stub.write_text("#!/usr/bin/env bash\n[ \"$1\" = --slot-count ] && echo 2\nexit 0\n")
        for extra, line in (((), "2 slots, train priority"), (("--ordinary-admission",), "one slot, ordinary priority")):
            with self.subTest(held=extra):
                done = self.gate("--suites", "ctest-cugeo-geometry-cuda", *extra, script=script)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                self.assertIn(f"GPU admission: {line}\n", done.stdout)

    def test_a_selection_with_a_gpu_suite_and_no_visible_device_is_refused_before_any_suite(self) -> None:
        self.env["CUDA_VISIBLE_DEVICES"] = ""
        for options, named in ((("--suites", "cargo-fmt,ctest-cugeo-geometry-cuda"), "ctest-cugeo-geometry-cuda need a GPU"),
                               (("--suites", "test-membership"), "test-membership need a GPU"),
                               ((), "ctest-cugeo-geometry-cuda")):
            with self.subTest(options=options):
                done = self.gate(*options)
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertRegex(done.stderr, r"(?m)^REFUSE gpu-admission \(missing capability\): ")
                self.assertIn(named, done.stderr)
                self.assertEqual(self.logged(), [])
                self.assertEqual(list(self.locks.iterdir()), [])

    def test_a_missing_gpu_lock_directory_fails_before_any_suite(self) -> None:
        self.env["CUGEO_GPU_LOCK_DIR"] = str(self.work / "missing")
        done = self.gate()
        self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
        self.assertNotRegex(done.stdout, r"(?m)^PASS")
        self.assertEqual(self.logged(), [])

    def test_an_exported_regenerate_switch_refuses_the_gate_before_any_suite(self) -> None:
        # The test of a write switch fails after writing (cugeo_geometry_cases::write_then_fail); this refusal is the
        # early, named one. SpatialCasesSwitchTests holds every variable cugeo-geometry-cases reads to this list.
        read = registered_switches()
        # Switches that change what a test covers but write nothing.
        scope_only = {"SPATIAL_CASES_TIER0_ALL"}
        self.assertLessEqual(scope_only, read)
        switches = sorted(read - scope_only)
        self.assertGreaterEqual(len(switches), 6, read)
        for name in [*switches, "SPATIAL_CASES_WRITE_ANY_FUTURE_PIN"]:
            with self.subTest(name):
                self.calls.unlink(missing_ok=True)
                done = self.run_group(["bash", str(SCRIPT), str(self.work / "build"), str(self.work / "sf1")], 60,
                                      env=self.env | {name: "1"})
                self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
                self.assertRegex(done.stderr, rf"(?m)^REFUSE regenerate-switch: {name} set;")
                self.assertEqual(done.stdout, "")
                self.assertEqual(self.logged(), [])

    def test_the_clippy_suite_reads_the_crate_clippy_configuration_whatever_the_caller_exports(self) -> None:
        # CLIPPY_CONF_DIR replaces every crate's clippy.toml, and caller rustflags or a cargo config can allow the
        # lints crates/cases/clippy.toml denies; CARGO_ENCODED_RUSTFLAGS, set, overrides all rustflags.
        shim = self.work / "shims/cargo"
        shim.write_text(SHIM.replace('echo "$line" >>"$SHIM_LOG"\n', 'echo "$line" >>"$SHIM_LOG"\n'
                                     '[ "$1" != clippy ] || [ "$2" = --version ] || echo "clippy-env'
                                     ' CLIPPY_CONF_DIR=${CLIPPY_CONF_DIR-unset}'
                                     ' CARGO_ENCODED_RUSTFLAGS=${CARGO_ENCODED_RUSTFLAGS-unset}" >>"$SHIM_LOG"\n', 1))
        empty = self.work / "empty-clippy-conf"
        empty.mkdir()
        self.env |= {"CLIPPY_CONF_DIR": str(empty), "RUSTFLAGS": "-A clippy::disallowed_methods",
                     "CARGO_ENCODED_RUSTFLAGS": "-Aclippy::disallowed_methods",
                     "CARGO_BUILD_RUSTFLAGS": "-A clippy::disallowed_macros"}
        done = self.gate()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertRegex(done.stdout, r"(?m)^PASS cargo-clippy ")
        self.assertEqual([line for line in self.logged() if line.startswith("clippy-env ")],
                         ["clippy-env CLIPPY_CONF_DIR=unset CARGO_ENCODED_RUSTFLAGS="])

    def test_the_gate_waits_for_a_running_gpu_job(self) -> None:
        self.job("a")
        self.eventually(lambda: "a start" in self.logged(), "the job to start")
        gate = self.gate_process("gate")
        self.eventually(lambda: self.waiting("gate"), "the gate to wait")
        self.assertEqual(self.logged(), ["a start"])
        (self.work / "release-a").touch()
        self.assertEqual(gate.wait(timeout=120), 0, (self.work / "gate.stderr").read_text())

    def test_a_gpu_job_started_during_the_gate_waits_for_it(self) -> None:
        release = self.work / "release-ctest"
        self.rule("hold", r"^ctest .*cugeo-geometry-cuda-build", str(release))
        gate = self.gate_process("gate")
        self.eventually(lambda: "ctest holding" in self.logged(), "the gate's ctest to start")
        self.job("b")
        self.eventually(lambda: self.waiting("b"), "the job to wait")
        self.assertNotIn("b start", self.logged())
        release.touch()
        # The gate releases its slots when its lanes end, so the job may start before the whole-device phase, which
        # then waits for it.
        self.eventually(lambda: "b start" in self.logged(), "the job to start after the gate's lanes")
        (self.work / "release-b").touch()
        self.assertEqual(gate.wait(timeout=120), 0, (self.work / "gate.stderr").read_text())

    def test_a_gpu_job_runs_beside_the_gate_in_a_slot_the_gate_does_not_hold(self) -> None:
        self.env["CUGEO_GPU_SLOTS"] = "3"
        release = self.work / "release-ctest"
        self.rule("hold", r"^ctest .*cugeo-geometry-cuda-build", str(release))
        gate = self.gate_process("gate")
        self.eventually(lambda: "ctest holding" in self.logged(), "the gate's ctest to start")
        # Cleanups run last-in first-out: the gate's release must precede each job's wait for its end.
        self.job("b")
        self.addCleanup(release.touch)
        self.eventually(lambda: "b start" in self.logged(), "the job to start beside the gate")
        self.job("c")
        self.addCleanup(release.touch)
        self.eventually(lambda: self.waiting("c"), "a job beyond the free slot to wait")
        self.assertNotIn("c start", self.logged())
        release.touch()
        # The gate's whole-device phase holds intent while it waits for b to end, and a one-slot job takes no slot
        # without intent, so c may start only before the phase takes intent or after the phase ends. Both jobs are
        # released before c is awaited.
        (self.work / "release-b").touch()
        (self.work / "release-c").touch()
        self.assertEqual(gate.wait(timeout=120), 0, (self.work / "gate.stderr").read_text())
        self.eventually(lambda: "c start" in self.logged(), "the waiting job to start after the gate's lanes")

    def test_on_a_one_slot_device_the_gate_takes_its_only_slot(self) -> None:
        self.env["CUGEO_GPU_SLOTS"] = "1"
        release = self.work / "release-ctest"
        self.rule("hold", r"^ctest .*cugeo-geometry-cuda-build", str(release))
        gate = self.gate_process("gate")
        self.eventually(lambda: "ctest holding" in self.logged(), "the gate's ctest to start")
        self.job("b")
        self.addCleanup(release.touch)
        self.eventually(lambda: self.waiting("b"), "the job to wait")
        self.assertIn(" train: ", (self.locks / "slot.0.0").read_text())
        release.touch()
        # The job may run between the gate's lanes and its whole-device phase.
        (self.work / "release-b").touch()
        self.assertEqual(gate.wait(timeout=120), 0, (self.work / "gate.stderr").read_text())
        self.eventually(lambda: "b start" in self.logged(), "the job to start after the gate's lanes")

    def test_a_gate_starts_before_a_gpu_job_that_was_waiting_when_it_arrived(self) -> None:
        self.job("a")
        self.eventually(lambda: "a start" in self.logged(), "the first job to start")
        self.job("b")
        self.eventually(lambda: "b start" in self.logged(), "the second job to take the last slot")
        self.job("c")
        self.eventually(lambda: self.waiting("c"), "the third job to wait")
        release = self.work / "release-ctest"
        self.rule("hold", r"^ctest .*cugeo-geometry-cuda-build", str(release))
        gate = self.gate_process("gate")
        self.eventually(lambda: self.waiting("gate"), "the gate to wait")
        (self.work / "release-a").touch()
        (self.work / "release-b").touch()
        self.eventually(lambda: "ctest holding" in self.logged(), "the gate's ctest to start")
        self.assertNotIn("c start", self.logged())
        release.touch()
        # The job may run between the gate's lanes and its whole-device phase.
        (self.work / "release-c").touch()
        self.assertEqual(gate.wait(timeout=120), 0, (self.work / "gate.stderr").read_text())
        self.eventually(lambda: "c start" in self.logged(), "the waiting job to start after the gate's lanes")

    def test_a_skipped_reference_still_grades_tier_2_and_fails_the_gate(self) -> None:
        self.rule("77", r"run\.py ref ", "SKIP the reference engines' environment is absent")
        self.rule("1", r"run\.py report .*--gate", "gate: 1 failing of 1 rows")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^SKIP tier2-references: the reference engines' environment is absent")
        self.assertIn("FAIL gate: required suite tier2-references skipped", done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL tier2 rc=1")
        self.assertRegex(self.calls.read_text(), r"run\.py report .*--gate")

    def test_a_failing_compare_fails_tier_2_and_the_report_still_grades(self) -> None:
        self.rule("1", r"run\.py compare ", "sf1: no default-route run of ['q2']")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL tier2 rc=1")
        self.assertRegex(self.calls.read_text(), r"run\.py report .*--gate --differential")

    def test_a_required_suite_that_skips_fails_the_gate(self) -> None:
        self.rule("77", r"run\.py ref ", "SKIP the sedona-spatialbench environment is unavailable")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^gate: pass=\d+ skip=1 fail=0 lanes=ok$")

    def test_exit_77_without_a_skip_line_fails(self) -> None:
        self.rule("77", r"live_tests\.py --build-dir")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^FAIL live-tests rc=77 without a SKIP line")

    def test_a_reused_log_directory_forgets_earlier_results(self) -> None:
        logs = self.work / "logs"
        (logs / "status").mkdir()
        (logs / "status" / "ctest-cugeo-geometry-cuda").write_text("PASS\n")
        (logs / "tier2" / "runs" / "sf1").mkdir(parents=True)
        (logs / "tier2" / "runs" / "sf1" / "c.meta.json").write_text("{}")
        stale = [logs / "python-api.tests.tsv", logs / "ctest-cugeo-geometry-cuda.junit.xml", logs / "live" / "summary.json"]
        for path in stale:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("stale\n")
        self.rule("segv-parent", r"^uv .*ctest_timeout_retry\.py .*cugeo-geometry-cuda-build")
        done = self.gate()
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertIn("FAIL ctest-cugeo-geometry-cuda: no result", done.stdout)
        self.assertFalse((logs / "tier2" / "runs").exists())
        self.assertEqual([path for path in stale if path.exists()], [])
        self.assertFalse((logs / "live").exists())

    def test_a_selected_preflight_that_fails_stops_the_selection_before_any_lane(self) -> None:
        self.rule("1", r"test_membership\.py preflight ", "FAIL ctest-cugeo-geometry-cuda: a tree is not up to date")
        done = self.gate("--suites", "test-membership-preflight,cargo-fmt")
        self.assertEqual(done.returncode, 1, done.stdout)
        self.assertRegex(done.stdout, r"(?m)^gate: pass=0 skip=0 fail=1 lanes=not-started$")
        self.assertNotIn("cargo fmt", self.calls.read_text())


class SpatialCasesSwitchTests(unittest.TestCase):
    """Every SPATIAL_CASES_ variable a workspace crate reads at run time is in cugeo_geometry_cases::SWITCHES, the list
    the refusal test reads."""

    def sources(self) -> dict[Path, str]:
        members = workspace_members()
        self.assertIn(CASES, members)
        for member in members:
            self.assertFalse(set("*?[") & set(member.as_posix()), f"{member}: a glob member is unread")
            self.assertTrue((member / "Cargo.toml").is_file(), member)
        found = {path: path.read_text() for member in members for path in member.rglob("*.rs")}
        self.assertIn(CASES / "src/lib.rs", found)
        return found

    def test_spatial_cases_reads_the_environment_only_through_switch(self) -> None:
        # clippy -D warnings in the merge gate refuses these in cugeo-geometry-cases, so a name built at run time, found by
        # iterating the environment or read at compile time fails the gate's clippy suite; cugeo_geometry_cases::switch
        # panics on a name SWITCHES lacks.
        config = tomllib.loads((CASES / "clippy.toml").read_text())
        methods = {entry["path"] for entry in config.get("disallowed-methods", [])}
        self.assertLessEqual({"std::env::var", "std::env::var_os", "std::env::vars", "std::env::vars_os"}, methods)
        macros = {entry["path"] for entry in config.get("disallowed-macros", [])}
        self.assertLessEqual({"std::env", "std::option_env"}, macros)
        suppressions = [(path.relative_to(CASES).as_posix(), attribute)
                        for path, text in self.sources().items() if path.is_relative_to(CASES)
                        for attribute in re.findall(r"#!?\[[^\]]*\b(?:allow|expect)\s*\([^\]]*\]", text)]
        self.assertEqual(sorted(suppressions), sorted((path, attribute) for path, attribute, _ in SUPPRESSIONS),
                         f"{SWITCH_RULE}: the only lint suppressions in cugeo-geometry-cases are "
                         + ", ".join(f"{attribute} on {item.split(':')[0].rstrip('(')}"
                                     for _, attribute, item in SUPPRESSIONS))
        for path, attribute, item in SUPPRESSIONS:
            self.assertIn(f"{attribute}\n{item}", (CASES / path).read_text(), f"{SWITCH_RULE}: {attribute}")

    def test_no_lint_configuration_silences_the_clippy_refusals(self) -> None:
        # The gate's clippy suite runs without CLIPPY_CONF_DIR and with empty CARGO_ENCODED_RUSTFLAGS
        # (GateVerdictTests). A cargo config can still set either through [env], or a rustc wrapper, so the
        # repository has none.
        workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())
        self.assertEqual(lint_allows(workspace["workspace"].get("lints", {})), [], SWITCH_RULE)
        self.assertEqual(lint_allows(tomllib.loads((CASES / "Cargo.toml").read_text()).get("lints", {})), [],
                         SWITCH_RULE)
        self.assertEqual(cargo_configs(), [], f"{SWITCH_RULE}: the repository has no cargo config")

    def test_a_cargo_config_above_the_project_directory_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repository = Path(directory) / "repo"
            project = repository / "outer/cugeo-geometry"
            (project / "crates/fixture/src").mkdir(parents=True)
            subprocess.run(["git", "init", "-q", str(repository)], check=True)
            self.assertEqual(cargo_configs(project), [])
            for path in (".cargo/config.toml", "other/.cargo/config.toml"):
                (repository / path).parent.mkdir(parents=True, exist_ok=True)
                (repository / path).write_text("[env]\n")
            (Path(directory) / ".cargo").mkdir()
            (Path(directory) / ".cargo/config.toml").write_text("[env]\n")
            for path in ("outer/.cargo/config", "outer/cugeo-geometry/crates/fixture/.cargo/config.toml"):
                (repository / path).parent.mkdir(parents=True)
                (repository / path).write_text("[env]\n")
            self.assertEqual(cargo_configs(project), [
                repository / ".cargo/config.toml", repository / "outer/.cargo/config",
                project / "crates/fixture/.cargo/config.toml"])

    def test_spatial_cases_declares_no_foreign_environment_reader(self) -> None:
        # build.rs, which names these to refuse them, fails the build when a file of the native oracle's include
        # closure names one; its own foreign declarations are checked below.
        files = [path for path in CASES.rglob("*") if path.is_file() and path.suffix in
                 {".rs", ".c", ".cc", ".cpp", ".h", ".hpp", ".toml"} and path != CASES / "build.rs"]
        self.assertIn(CASES / "src/lib.rs", files)
        for path in files:
            with self.subTest(path.relative_to(ROOT).as_posix()):
                self.assertNotRegex(path.read_text(), r"\b(?:secure_)?getenv\b|\b_{0,2}environ\b", SWITCH_RULE)
        declared = [name for path, text in self.sources().items() if path.is_relative_to(CASES)
                    for block in re.findall(r"\bextern\s*(?:\"[^\"]*\"\s*)?\{(.*?)\}", text, re.S)
                    for name in re.findall(r"\b(?:fn|static(?:\s+mut)?)\s+(\w+)", block)]
        self.assertTrue(declared)
        self.assertEqual([name for name in declared if not name.startswith("spatial_cases_")], [],
                         f"{SWITCH_RULE}: cugeo-geometry-cases declares only its own native oracle")

    def test_switches_lists_string_literals_only(self) -> None:
        body = switch_list()
        self.assertTrue(registered_switches())
        self.assertEqual(re.sub(r'"[^"\\]*"|[\s,]', "", body), "", f"{SWITCH_RULE}: SWITCHES holds literals only")

    def test_every_spatial_cases_variable_named_in_a_crate_is_registered(self) -> None:
        registered = registered_switches()
        self.assertTrue(registered)
        for path, text in self.sources().items():
            with self.subTest(path.relative_to(ROOT).as_posix()):
                if path.is_relative_to(CASES):
                    named = set(re.findall(r'"(SPATIAL_CASES_[A-Z0-9_]+)"', text))
                    self.assertLessEqual(named, registered, SWITCH_RULE)
                else:
                    self.assertNotIn("SPATIAL_CASES_", text, SWITCH_RULE)

if __name__ == "__main__":
    unittest.main()
