# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The host-memory cap of each run tools/spatialbench_generalization/run.py and tools/live_tests.py start: who holds
it, the command that runs under it, and why a run a signal ended was killed.

`owner(cap)` reads cgroup facts only, never a job or suite name:
- "container" when this process sits at the root of its own cgroup namespace (/proc/self/cgroup reads `0::/`) and
  that cgroup's memory.max is `cap` in bytes with memory.swap.max 0: a container Docker started with `--memory` and
  `--memory-swap` both `cap` (tools/ci_image_run.py `sibling`). Its runs start directly and share the container's
  cgroup, one at a time.
- "scope" otherwise, when systemd-run is on PATH: each run starts in a fresh `systemd-run --user --scope` with
  MemoryMax `cap` (in bytes), MemorySwapMax=0 and OOMPolicy=continue, which keeps the scope after an OOM kill so its first
  process can record the scope's memory.events.
- otherwise Unavailable, whose message names the refusal class REFUSAL: no run starts uncapped.

`command` runs a command under `timeout` and WAITER in the owner's cap. WAITER writes its marker ("started") before
the command starts, runs the command as its child with oom_score_adj 1000 (so an OOM kill, the cap's or the
system's, takes it before the waiter, `timeout`, tools/gpu_run or the user service manager), and replaces the marker
with the memory.events counts of its cgroup over the run: the counts as they end for a fresh scope, the counts at the
end less those at the start for a container's cgroup, which earlier runs share. The marker exists exactly when the
cap held and the command was started; it holds the counts when the cgroup was readable. When the command ran, the
waiter writes `<marker>.process`, the CLOCK_MONOTONIC nanoseconds from just before the command starts to its exit,
which leaves out starting the cap. The waiter handles
SIGINT, SIGTERM, SIGHUP and SIGQUIT (so the command does not inherit an ignored signal) and outlives the TERM
`timeout` sends, which keeps `timeout` waiting for its kill; it writes nothing to the command's standard error; it
exits with the command's status, 128 + N for a command signal N ended, 126 when it cannot raise the oom score (the
command is not started) and 127 when the command does not exist.

`cause(returncode, marker)` names the kill of a run a signal ended from the marker: "cap" when the cgroup's limit was
reached over the run (its `oom` count; `max` also counts limit hits reclaim absorbed), "outside" when it counted an
OOM kill without that (a system-wide OOM killer), else "unknown", including a marker without counts.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import sys
from pathlib import Path

REFUSAL = "missing capability"
CGROUP_ROOT = "/sys/fs/cgroup"
PROC_CGROUP = "/proc/self/cgroup"
OOM_SCORE_FILE = "/proc/self/oom_score_adj"
UNITS = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}
WAITER = r"""
import signal, subprocess, sys, time
marker, root, score_file, shared, *command = sys.argv[1:]
def counts():
    own = next(line[3:] for line in open("/proc/self/cgroup").read().splitlines() if line.startswith("0::"))
    pairs = (line.split(" ", 1) for line in open(f"{root}{own}/memory.events").read().splitlines())
    return {key: int(value) for key, value in pairs if value.isdigit()}
try:
    before = counts() if shared == "1" else {}
except (OSError, StopIteration, ValueError):
    before = None
with open(marker, "w") as out:
    out.write("started")
for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
    signal.signal(number, lambda *_: None)
def raise_oom_score():
    with open(score_file, "w") as score:
        score.write("1000")
try:
    begun = time.monotonic_ns()
    status = subprocess.call(command, preexec_fn=raise_oom_score)
    with open(marker + ".process", "w") as out:
        out.write(str(time.monotonic_ns() - begun))
except OSError as error:
    sys.stderr.write(f"cannot run {command[0]}: {error.strerror}\n")
    status = 127 if isinstance(error, FileNotFoundError) else 126
except subprocess.SubprocessError:
    sys.stderr.write(f"cannot raise the oom_score_adj of {command[0]}\n")
    status = 126
try:
    if before is not None:
        after = counts()
        with open(marker, "w") as out:
            out.write("".join(f"{key} {count - before.get(key, 0)}\n" for key, count in after.items()))
except (OSError, StopIteration, ValueError):
    pass
sys.exit(128 - status if status < 0 else status)
"""


class Unavailable(Exception):
    """No cap can hold a run: the run is refused (REFUSAL), not started uncapped."""


def size_bytes(cap: str) -> int:
    """`cap` (such as 48G, 1g or 512M; K, M, G and T are powers of 1024, as systemd and Docker read them) in bytes;
    ValueError for anything else."""
    match = re.fullmatch(r"(\d+)([KMGT]?)B?", cap.strip().upper())
    if not match or not int(match[1]):
        raise ValueError(f"not a memory size: {cap!r}")
    return int(match[1]) * UNITS[match[2]]


def container_limit(root: str | None = None, proc_cgroup: str | None = None) -> int | None:
    """The memory limit in bytes of the container this process is the cgroup-namespace root of, when it has one and
    no swap; else None. `root` and `proc_cgroup` default to CGROUP_ROOT and PROC_CGROUP."""
    root = root or CGROUP_ROOT
    try:
        own = Path(proc_cgroup or PROC_CGROUP).read_text().splitlines()
        limit = (Path(root) / "memory.max").read_text().strip()
        swap = (Path(root) / "memory.swap.max").read_text().strip()
    except OSError:  # fail-open-ok: a cgroup without these files sets no container cap, and owner() then refuses or scopes
        return None
    return int(limit) if own == ["0::/"] and limit.isdigit() and swap == "0" else None


def owner(cap: str, root: str | None = None, proc_cgroup: str | None = None) -> str:
    """"container" or "scope" for a run capped at `cap` (module docstring); Unavailable when neither holds it."""
    limit = container_limit(root, proc_cgroup)
    if limit == size_bytes(cap):
        return "container"
    if shutil.which("systemd-run"):
        return "scope"
    held = f"this container's memory.max is {limit} bytes, not {cap}" if limit else "no container cap holds this process"
    raise Unavailable(f"{REFUSAL}: no {cap} host-memory cap: {held} and systemd-run is not on PATH")


def scope(cap: str) -> list[str]:
    """The systemd-run prefix of a fresh scope capped at `cap`, given in bytes: systemd reads only upper-case unit
    suffixes, Docker either case."""
    return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={size_bytes(cap)}", "-p", "MemorySwapMax=0",
            "-p", "OOMPolicy=continue"]


def command(held_by: str, cap: str, timeout: int, kill_after: int, cmd: list[str], marker: Path, *,
            root: str = CGROUP_ROOT, score_file: str = OOM_SCORE_FILE, verbose: bool = False) -> list[str]:
    """`cmd` under `timeout` (TERM after `timeout` seconds, KILL `kill_after` seconds later; `--verbose` when
    `verbose`) and WAITER in the cap `held_by` holds (module docstring). `marker` and `<marker>.process` are removed
    first."""
    marker.unlink(missing_ok=True)
    Path(f"{marker}.process").unlink(missing_ok=True)
    timed = ["timeout", *(["--verbose"] if verbose else []), f"--kill-after={kill_after}", str(timeout)]
    prefix = scope(cap) if held_by == "scope" else []
    return [*prefix, *timed, sys.executable, "-I", "-c", WAITER, str(marker), root, score_file,
            "1" if held_by == "container" else "0", *cmd]


def exit_signal(returncode: int) -> int | None:
    """The signal that ended a process with `returncode` (negative from subprocess, 128 + N from a shell or a
    waiter), or None."""
    if returncode < 0:
        return -returncode
    if 128 < returncode < 128 + signal.NSIG:
        return returncode - 128
    return None


def cause(returncode: int, marker: Path) -> str | None:
    """Why the run whose WAITER wrote `marker` was killed, or None when no signal ended it (module docstring)."""
    if exit_signal(returncode) is None:
        return None
    events = {}
    text = marker.read_text(errors="replace") if marker.exists() else ""
    for line in text.splitlines():
        key, _, count = line.partition(" ")
        if count.lstrip("-").isdigit():
            events[key] = int(count)
    return "cap" if events.get("oom", 0) > 0 else "outside" if events.get("oom_kill", 0) > 0 else "unknown"


if __name__ == "__main__":
    try:
        print(owner(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SBR_MEM_MAX", "48G")))
    except Unavailable as refused:
        sys.exit(f"memory_cap: {refused}")
