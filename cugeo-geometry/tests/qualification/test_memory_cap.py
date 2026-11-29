# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests of tools/memory_cap.py, the one owner of the host-memory cap of each run run.py and live_tests.py start.

Owns: which cap holds a run (a container whose cgroup is capped at the run's cap, else a systemd scope) from cgroup
facts, the refusal when neither is available, the waiter's record of its cgroup's memory.events over one run (less
the counts earlier runs left in a container's shared cgroup), the attribution of a signal kill from that record, and
live_tests.py's report of it. A temporary directory stands in for the cgroup file system and for /proc/self/cgroup, a
stand-in systemd-run on PATH for the user service manager. The real caps are shown on hardware, not here; run.py's
use of them is test_spatialbench_generalization_scope.py's."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import live_tests  # noqa: E402
import memory_cap  # noqa: E402

GIB = 1 << 30
# memory.events lines as the kernel writes them.
NAMES = ("low", "high", "max", "oom", "oom_kill", "oom_group_kill")


def events_text(**counts: int) -> str:
    return "".join(f"{name} {counts.get(name, 0)}\n" for name in NAMES)


class Cgroup(unittest.TestCase):
    """A stand-in cgroup file system and /proc/self/cgroup, and a PATH whose systemd-run the test chooses."""

    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.root = self.dir / "cgroup"
        self.root.mkdir()
        self.proc = self.dir / "proc-cgroup"
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        patcher = mock.patch.dict(os.environ, {"PATH": str(self.bin)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def container(self, own: str = "/", limit: str = str(GIB), swap: str = "0") -> None:
        self.proc.write_text(f"0::{own}\n")
        (self.root / "memory.max").write_text(f"{limit}\n")
        (self.root / "memory.swap.max").write_text(f"{swap}\n")

    def systemd_run(self) -> None:
        """A systemd-run that runs its command, after its options, in the caller's cgroup."""
        (self.bin / "systemd-run").write_text('#!/bin/sh\nwhile [ "$1" != timeout ]; do shift; done\nexec "$@"\n')
        (self.bin / "systemd-run").chmod(0o755)

    def owner(self, cap: str = "1g") -> str:
        return memory_cap.owner(cap, str(self.root), str(self.proc))


# Tier: every merge (CPU only; a stand-in cgroup file system).
class OwnerTests(Cgroup):
    def test_a_container_capped_at_the_cap_without_swap_holds_the_run(self) -> None:
        self.container()
        self.assertEqual(self.owner("1g"), "container")
        self.assertEqual(self.owner("1024M"), "container")
        self.systemd_run()
        self.assertEqual(self.owner("1G"), "container")

    def test_anything_short_of_that_container_leaves_the_run_to_a_scope(self) -> None:
        self.systemd_run()
        for label, facts in (("another limit", {"limit": str(2 * GIB)}), ("no limit", {"limit": "max"}),
                             ("swap", {"swap": "max"}), ("not the namespace root", {"own": "/user.slice/x.scope"})):
            with self.subTest(label):
                self.container(**facts)
                self.assertEqual(self.owner("1g"), "scope")
        self.proc.unlink()
        self.assertEqual(self.owner("1g"), "scope")

    def test_with_neither_cap_the_run_is_refused_naming_the_refusal_class(self) -> None:
        for label, facts in (("no container", None), ("a container of another limit", {"limit": str(2 * GIB)})):
            with self.subTest(label):
                if facts is None:
                    self.proc.unlink(missing_ok=True)
                else:
                    self.container(**facts)
                with self.assertRaises(memory_cap.Unavailable) as refused:
                    self.owner("1g")
                self.assertTrue(str(refused.exception).startswith("missing capability: no 1g host-memory cap: "),
                                str(refused.exception))
                self.assertIn("systemd-run is not on PATH", str(refused.exception))

    def test_sizes_are_read_in_powers_of_1024_and_anything_else_is_rejected(self) -> None:
        self.assertEqual([memory_cap.size_bytes(size) for size in ("48G", "48g", "1024M", "512k", "1T", "4096")],
                         [48 * GIB, 48 * GIB, GIB, 512 << 10, 1 << 40, 4096])
        for size in ("", "0G", "1.5G", "48 GiB", "-1G", "max"):
            with self.subTest(size), self.assertRaises(ValueError):
                memory_cap.size_bytes(size)

    def test_the_scope_is_capped_in_bytes_without_swap_and_kept_after_an_oom_kill(self) -> None:
        command = memory_cap.command("scope", "48G", 60, 30, ["engine"], self.dir / "marker")
        self.assertEqual(command[:9], ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={48 * GIB}",
                                       "-p", "MemorySwapMax=0", "-p"])
        self.assertEqual(command[9], "OOMPolicy=continue")
        self.assertEqual(command[10:14], ["timeout", "--kill-after=30", "60", sys.executable])
        container = memory_cap.command("container", "48G", 60, 30, ["engine"], self.dir / "marker", verbose=True)
        self.assertEqual(container[:4], ["timeout", "--verbose", "--kill-after=30", "60"])
        self.assertEqual(container[-2:], ["1", "engine"])
        self.assertEqual(command[-2:], ["0", "engine"])
        self.assertEqual(memory_cap.scope("1g")[5], f"MemoryMax={GIB}")


# Tier: every merge (CPU only; a stand-in cgroup file system and a shell standing in for the engine).
class AttributionTests(Cgroup):
    def setUp(self) -> None:
        super().setUp()
        own = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::"))
        self.events = Path(f"{self.root}{own}/memory.events")
        self.events.parent.mkdir(parents=True, exist_ok=True)
        self.marker = self.dir / "marker"

    def run_killed(self, held_by: str, before: dict[str, int], during: dict[str, int]) -> tuple[int, str | None]:
        """Runs a stand-in engine under `held_by`'s waiter that finds the cgroup's counts at `before`, leaves them
        at `during` and kills itself with SIGKILL; its status and the attributed cause."""
        self.events.write_text(events_text(**before))
        engine = f"printf '%s' '{events_text(**during)}' >'{self.events}'; kill -9 $$"
        command = memory_cap.command(held_by, "1g", 60, 5, ["/bin/sh", "-c", engine], self.marker,
                                     root=str(self.root))
        status = subprocess.run(command, env={"PATH": f"{self.bin}:{os.defpath}"}, timeout=30).returncode
        return status, memory_cap.cause(status, self.marker)

    def test_a_container_run_is_named_only_from_the_events_it_added_to_the_shared_cgroup(self) -> None:
        earlier = {"max": 40, "oom": 3, "oom_kill": 3}
        cases = ((earlier, {"max": 41, "oom": 4, "oom_kill": 4}, "cap"),
                 (earlier, {"max": 40, "oom": 3, "oom_kill": 4}, "outside"),
                 (earlier, earlier, "unknown"),
                 ({}, {"max": 2}, "unknown"))
        for before, during, cause in cases:
            with self.subTest(before=before, during=during):
                self.assertEqual(self.run_killed("container", before, during), (137, cause))

    def test_a_scope_run_is_named_from_its_fresh_scope_s_counts(self) -> None:
        self.systemd_run()
        for during, cause in (({"oom": 1, "oom_kill": 1}, "cap"), ({"oom_kill": 1}, "outside"), ({}, "unknown")):
            with self.subTest(during=during):
                self.assertEqual(self.run_killed("scope", {}, during), (137, cause))

    def test_a_run_no_signal_ended_has_no_cause_and_an_unreadable_record_an_unknown_one(self) -> None:
        self.marker.write_text("oom 1\n")
        self.assertIsNone(memory_cap.cause(1, self.marker))
        self.assertIsNone(memory_cap.cause(0, self.marker))
        self.assertEqual(memory_cap.cause(-9, self.marker), "cap")
        self.marker.write_text("started")
        self.assertEqual(memory_cap.cause(137, self.marker), "unknown")
        self.marker.unlink()
        self.assertEqual(memory_cap.cause(137, self.marker), "unknown")


# Tier: every merge (CPU only; stand-in test runs).
class LiveTestsAttributionTests(Cgroup):
    def live(self, returncode: int, marker: str | None, output: str = "") -> tuple[int, dict]:
        """live_tests.py over one live test whose run exits `returncode` after its waiter wrote `marker` (none when
        None); its status and the test's summary entry."""
        prerequisite = self.dir / "required"
        prerequisite.touch()
        logs = self.dir / "logs"
        binary = {"name": "postgis_live", "path": "/bin/true", "package": str(ROOT)}

        def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess:
            kwargs["stdout"].write(output)
            if marker is not None:
                Path(command[command.index("-c") + 2]).write_text(marker)
            return subprocess.CompletedProcess(command, returncode)

        with mock.patch.object(sys, "argv", ["live_tests.py", "--memory-max", "1g", "--log-dir", str(logs)]), \
                mock.patch.object(live_tests, "prerequisites", return_value={
                    name: str(prerequisite) for name in live_tests.REQUIRED}), \
                mock.patch.object(live_tests, "build", return_value=([binary], None)), \
                mock.patch.object(live_tests, "ignored_tests", return_value=["big"]), \
                mock.patch.object(live_tests, "ignore_reasons", return_value={"big": "live: docker"}), \
                mock.patch.object(live_tests, "DIFFERENTIAL_SCALES", {}), \
                mock.patch.object(live_tests.memory_cap, "owner", return_value="container"), \
                mock.patch.object(live_tests.subprocess, "run", side_effect=run), \
                contextlib.redirect_stdout(io.StringIO()):
            status = live_tests.main()
        [entry] = json.loads((logs / "summary.json").read_text())
        shutil.rmtree(logs)
        return status, entry

    def test_a_killed_test_is_named_from_its_cgroup_s_events(self) -> None:
        for marker, detail in ((events_text(oom=1, oom_kill=1), "OOM kill under the 1g host-memory cap (exit 137)"),
                               (events_text(oom_kill=1), "OOM kill from outside the cap (exit 137)"),
                               (events_text(), "killed by signal 9; cause unknown (exit 137)"),
                               (None, "the test did not start under its 1g host-memory cap (exit 137)")):
            with self.subTest(marker=marker):
                status, entry = self.live(137, marker)
                self.assertEqual(status, 1)
                self.assertEqual(entry["status"], "FAIL")
                self.assertTrue(entry["detail"].startswith(detail), entry["detail"])

    def test_a_test_that_passes_records_a_pass_whatever_its_cgroup_counted(self) -> None:
        status, entry = self.live(0, events_text(oom=1), "test result: ok. 1 passed; 0 failed\n")
        self.assertEqual((status, entry["status"]), (0, "PASS"))

    def test_with_neither_cap_no_test_runs_and_the_refusal_is_named(self) -> None:
        prerequisite = self.dir / "required"
        prerequisite.touch()
        error = io.StringIO()
        with mock.patch.object(sys, "argv", ["live_tests.py", "--memory-max", "1g", "--log-dir", str(self.dir / "l")]), \
                mock.patch.object(live_tests, "prerequisites", return_value={
                    name: str(prerequisite) for name in live_tests.REQUIRED}), \
                mock.patch.object(live_tests.memory_cap, "CGROUP_ROOT", str(self.root)), \
                mock.patch.object(live_tests.memory_cap, "PROC_CGROUP", str(self.proc)), \
                mock.patch.object(live_tests, "build") as build, \
                mock.patch.object(live_tests.subprocess, "run") as started, \
                contextlib.redirect_stderr(error):
            self.assertEqual(live_tests.main(), live_tests.INFRASTRUCTURE_EXIT)
        self.assertIn("live-tests: missing capability: no 1g host-memory cap: ", error.getvalue())
        build.assert_not_called()
        started.assert_not_called()


if __name__ == "__main__":
    unittest.main()
