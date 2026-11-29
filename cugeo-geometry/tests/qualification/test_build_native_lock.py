# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""tools/build_native.sh's lock holds. ``lock-check [LOCK...]`` exits 0 when each lock has one ``# platform:``
line agreeing with its package rows and a row for every build ``PINNED_<platform>`` holds, and otherwise exits 1
naming each failing lock and missing hold. ``lock`` solves with conda only, holding PINNED through
CONDA_PINNED_PACKAGES, and rewrites the host platform's lock only when the solve keeps every hold. A conda
stand-in, selected through CONDA, records its holds and prints a given solve. Tier: merge."""
from pathlib import Path
import os
import platform
import shutil
import subprocess
import tempfile
import unittest

from test_native_lock_cmake import BUILDER, PIN, builder_array, builder_platforms, lock_path

ROOT = Path(__file__).resolve().parents[2]

# Stands in for conda: reports no condarc holds, records the holds `create` gets, and prints $SOLVED for
# `list --explicit`.
CONDA = """#!/usr/bin/env bash
case $1 in
  config) echo "pinned_packages: []" ;;
  create) printf '%s' "${CONDA_PINNED_PACKAGES-unset}" >"$(dirname "$0")/holds" ;;
  list) cat "$SOLVED" ;;
  *) exit 9 ;;
esac
"""


def without_rows(text, pin):
    name, version, build = PIN.fullmatch(pin).groups()
    row = f"/{name}-{version}-{build}."
    return "".join(line for line in text.splitlines(True) if row not in line)


class LockHoldsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.builder = (ROOT / BUILDER).read_text()
        cls.platforms = sorted(builder_platforms(cls.builder).values())
        cls.host = builder_platforms(cls.builder)[platform.machine()]

    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.work = Path(work.name)
        self.repo = self.work / "repo"
        (self.repo / "tools").mkdir(parents=True)
        shutil.copy(ROOT / BUILDER, self.repo / "tools")
        shutil.copy(ROOT / "tools/compiler_cache.sh", self.repo / "tools")
        for name in self.platforms:
            (self.repo / lock_path(name)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / lock_path(name), self.repo / lock_path(name))
        self.env = {key: value for key, value in os.environ.items()
                    if key not in ("CONDA", "CONDA_PINNED_PACKAGES", "CUGEO_RUNNER_JOB_CPUS")}

    def build_native(self, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.repo / BUILDER), *args], capture_output=True, text=True,
                              env=self.env | (env or {}))

    def lock_check(self, text: str) -> subprocess.CompletedProcess:
        path = self.work / "candidate.lock"
        path.write_text(text)
        return self.build_native("lock-check", str(path))

    def pinned(self, name: str) -> list:
        return builder_array(self.builder, "PINNED_" + name.replace("-", "_"))

    def test_every_committed_lock_passes(self) -> None:
        result = self.build_native("lock-check")
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in self.platforms:
            self.assertIn(lock_path(name), result.stderr)

    def test_a_lock_without_any_one_hold_fails_naming_that_hold(self) -> None:
        for name in self.platforms:
            lock = (ROOT / lock_path(name)).read_text()
            for pin in self.pinned(name):
                with self.subTest(platform=name, pin=pin):
                    result = self.lock_check(without_rows(lock, pin))
                    self.assertEqual(result.returncode, 1, result.stderr)
                    named = [other for other in self.pinned(name) if f"holds {other}\n" in result.stderr]
                    self.assertEqual(named, [pin])

    def test_a_hold_row_ahead_of_a_long_lock_is_found(self) -> None:
        """Each hold's row first, then more package rows than a pipe buffer holds: the check reads the whole
        lock however early a hold's row comes, and passes."""
        lock = (ROOT / lock_path(self.host)).read_text()
        rows = [line for line in lock.splitlines(True) if line.startswith("https://")]
        held = [row for row in rows if any(f"/{n}-{v}-{b}." in row for n, v, b in
                                           (PIN.fullmatch(pin).groups() for pin in self.pinned(self.host)))]
        header = "".join(line for line in lock.splitlines(True) if line.startswith("#"))
        filler = "".join(f"{rows[0].split('#')[0].rsplit('/', 1)[0]}/filler-0.0.{i}-0.conda\n" for i in range(20000))
        result = self.lock_check(header + "".join(held) + filler)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_one_failing_lock_fails_the_check_of_several(self) -> None:
        lock = (ROOT / lock_path(self.host)).read_text()
        bad = self.work / "bad.lock"
        bad.write_text(without_rows(lock, self.pinned(self.host)[0]))
        result = self.build_native("lock-check", str(ROOT / lock_path(self.host)), str(bad))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(f"{bad}: no package row holds {self.pinned(self.host)[0]}", result.stderr)

    def test_a_lock_whose_platform_is_missing_or_unknown_fails(self) -> None:
        lock = (ROOT / lock_path(self.host)).read_text()
        other = next(name for name in self.platforms if name != self.host)
        rows = "".join(line for line in lock.splitlines(True) if not line.startswith("https://"))
        cases = {
            "no platform line": lock.replace(f"# platform: {self.host}\n", ""),
            "another platform line": lock.replace(f"# platform: {self.host}\n", f"# platform: {other}\n"),
            "two platform lines": lock.replace(f"# platform: {self.host}\n", f"# platform: {self.host}\n" * 2),
            "no package rows": rows,
            "empty": "",
        }
        for case, text in cases.items():
            with self.subTest(case=case):
                self.assertEqual(self.lock_check(text).returncode, 1)
        result = self.build_native("lock-check", str(self.work / "missing.lock"))
        self.assertEqual(result.returncode, 1, result.stderr)

    def solve(self, tool: str, solved: str) -> tuple:
        bin_dir = self.work / "bin"
        bin_dir.mkdir()
        (bin_dir / tool).write_text(CONDA)
        (bin_dir / tool).chmod(0o755)
        (self.work / "solved").write_text(solved)
        result = self.build_native("--prefix", str(self.work / "prefix"), "--compiler-cache", "none", "lock",
                                   env={"CONDA": str(bin_dir / tool), "SOLVED": str(self.work / "solved")})
        holds = bin_dir / "holds"
        return result, holds.read_text() if holds.exists() else None

    def solved_body(self) -> str:
        lock = (ROOT / lock_path(self.host)).read_text()
        return "".join(line for line in lock.splitlines(True)
                       if not line.startswith(("# Generated ", "# Spec: ", "# Pinned: ", "# Channels: ")))

    def test_lock_refuses_mamba_before_solving(self) -> None:
        result, holds = self.solve("mamba", self.solved_body())
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIsNone(holds)

    def test_lock_rewrites_the_lock_from_a_solve_that_keeps_every_hold(self) -> None:
        target = self.repo / lock_path(self.host)
        target.write_text("stale\n")
        result, holds = self.solve("conda", self.solved_body())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(holds, "&".join(self.pinned(self.host)))
        self.assertEqual(target.read_text(), (ROOT / lock_path(self.host)).read_text())

    def test_lock_keeps_the_lock_when_the_solve_drops_a_hold(self) -> None:
        target = self.repo / lock_path(self.host)
        before = target.read_bytes()
        pin = self.pinned(self.host)[-1]
        result, holds = self.solve("conda", without_rows(self.solved_body(), pin))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(f"no package row holds {pin}", result.stderr)
        self.assertEqual(target.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
