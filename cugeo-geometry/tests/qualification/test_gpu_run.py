# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of tools/gpu_run's admission, release and quiet contract (its module docstring), with no GPU.

Jobs are shell stand-ins that log their start and run until the test releases them; the oracle is
the observed start order. A job counts as waiting once its wrapper printed its waiting line, which
the wrapper prints only after a failed admission attempt, so "has not started" is checked after it.
`--quiet` runs against an `nvidia-smi` stub on PATH that lists the PIDs in a file. Kill escalation runs
with `CUGEO_GPU_KILL_GRACE_SECONDS` at 0.5 s instead of the default 10 s. A test that needs one wrapper
paused at a step, or standing in for an older gpu_run, runs it through a harness that patches admission
or process handling.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import pty
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GPU_RUN = ROOT / "tools/gpu_run"
DEADLINE = 60.0

JOB = textwrap.dedent("""\
    #!/bin/sh
    # job NAME: records its PID, logs its start, runs until release.NAME exists, then logs its end.
    echo $$ >"$WORK/pid.$1"
    echo "start $1" >>"$WORK/events"
    while [ -d "$WORK" ] && [ ! -e "$WORK/release.$1" ]; do sleep 0.02; done
    echo "end $1" >>"$WORK/events"
    """)

NVIDIA_SMI = textwrap.dedent("""\
    #!/bin/sh
    # Logs each call; sleeps the seconds in $WORK/smi-delay when it exists; fails while $WORK/smi-fails
    # exists; otherwise prints $WORK/util (default 0) for a utilization query and the lines of $WORK/apps
    # for a compute-process query.
    echo call >>"$WORK/smi-calls"
    [ ! -e "$WORK/smi-delay" ] || sleep "$(cat "$WORK/smi-delay")"
    [ ! -e "$WORK/smi-fails" ] || { echo "NVIDIA-SMI has failed" >&2; exit 9; }
    case "$*" in
      *utilization.gpu*) if [ -e "$WORK/util" ]; then cat "$WORK/util"; else echo 0; fi ;;
      *) cat "$WORK/apps" 2>/dev/null ;;
    esac
    exit 0
    """)


def eventually(condition, what: str) -> None:
    deadline = time.monotonic() + DEADLINE
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.02)

# Runs tools/gpu_run with DeviceLocks.free_slots stopping the process (SIGSTOP) on its first call,
# after touching $WORK/paused: a one-slot job paused between the turnstile and its slot scan.
PAUSED_GPU_RUN = textwrap.dedent("""\
    import os, runpy, signal, sys
    from pathlib import Path
    namespace = runpy.run_path(sys.argv[1])
    free_slots = namespace["DeviceLocks"].free_slots
    calls = []
    def paused(self, wanted):
        if not calls:
            calls.append(wanted)
            Path(os.environ["WORK"], "paused").touch()
            os.kill(os.getpid(), signal.SIGSTOP)
        free_slots(self, wanted)
    namespace["DeviceLocks"].free_slots = paused
    sys.exit(namespace["main"](sys.argv[2:]))
    """)


PAUSE_WITH_PID = textwrap.dedent("""\
    import os, signal
    from pathlib import Path
    def pause_with_pid():
        Path(os.environ["WORK"], "paused.pid").write_text(f"{os.getpid()}\\n")
        Path(os.environ["WORK"], "paused").touch()
        os.kill(os.getpid(), signal.SIGSTOP)
    """)


# Runs tools/gpu_run with DeviceLocks.train_holder stopping the process (SIGSTOP) after its first scan,
# once its PID is in $WORK/paused.pid and $WORK/paused exists: between that scan and taking intent.
PAUSED_SCAN = PAUSE_WITH_PID + textwrap.dedent("""\
    import runpy, sys
    namespace = runpy.run_path(sys.argv[1])
    train_holder = namespace["DeviceLocks"].train_holder
    calls = []
    def paused(self, ancestors=()):
        found = train_holder(self, ancestors)
        if not calls:
            calls.append(found)
            pause_with_pid()
        return found
    namespace["DeviceLocks"].train_holder = paused
    sys.exit(namespace["main"](sys.argv[2:]))
    """)

# Runs tools/gpu_run with DeviceLocks.wait stopping the process (SIGSTOP) after its first wait, once
# its PID is in $WORK/paused.pid and $WORK/paused exists: it has not yet tried its locks again.
PAUSED_WAIT = PAUSE_WITH_PID + textwrap.dedent("""\
    import runpy, sys
    namespace = runpy.run_path(sys.argv[1])
    wait = namespace["DeviceLocks"].wait
    calls = []
    def paused(self, what, names):
        wait(self, what, names)
        if not calls:
            calls.append(what)
            pause_with_pid()
    namespace["DeviceLocks"].wait = paused
    sys.exit(namespace["main"](sys.argv[2:]))
    """)

# Runs tools/gpu_run as an older gpu_run that never looks for trains: its --exclusive and its multi-slot
# jobs take intent and wait however long trains hold the device.
TRAIN_BLIND = textwrap.dedent("""\
    import runpy, sys
    namespace = runpy.run_path(sys.argv[1])
    namespace["DeviceLocks"].train_holder = lambda self, ancestors=(): None
    namespace["DeviceLocks"].train_slots = lambda self: 0
    sys.exit(namespace["main"](sys.argv[2:]))
    """)


# Pause the Guard before its first termination request, retaining the real cleanup and grace.
PAUSED_GUARD_SIGNAL = textwrap.dedent("""\
    import os, runpy, signal, sys, time
    from pathlib import Path
    namespace = runpy.run_path(sys.argv[1])
    module = namespace["main"].__globals__
    wrapper = os.getpid()
    signal_group = module["signal_group"]
    def paused(group, signum):
        if os.getpid() != wrapper and signum == signal.SIGTERM:
            work = Path(os.environ["WORK"])
            (work / "guard-paused").touch()
            while work.is_dir() and not (work / "release.guard").exists():
                time.sleep(0.02)
        signal_group(group, signum)
    module["signal_group"] = paused
    sys.exit(namespace["main"](sys.argv[2:]))
    """)


# A failed real admission resumes cleanup. Completed admission stops before CMD starts, preserving
# the ordering observation when the Guard released its descriptors before signaling.
PAUSED_ADMISSION = textwrap.dedent("""\
    import os, runpy, sys, time
    from pathlib import Path
    namespace = runpy.run_path(sys.argv[1])
    work = Path(os.environ["WORK"])
    wait = namespace["DeviceLocks"].wait
    admit_one = namespace["DeviceLocks"].admit_one
    def resume(self, what, names):
        (work / "release.guard").touch()
        wait(self, what, names)
    def admitted(self):
        admit_one(self)
        (work / "admitted").touch()
        while work.is_dir() and not (work / "release.admission").exists():
            time.sleep(0.02)
    namespace["DeviceLocks"].wait = resume
    namespace["DeviceLocks"].admit_one = admitted
    sys.exit(namespace["main"](sys.argv[2:]))
    """)


# Runs tools/gpu_run with subprocess.Popen returning only once $WORK/release.wrapper exists, as a wrapper
# descheduled after CMD started does.
LATE_START = textwrap.dedent("""\
    import os, runpy, subprocess, sys, time
    from pathlib import Path
    namespace = runpy.run_path(sys.argv[1])
    work = Path(os.environ["WORK"])
    popen = subprocess.Popen
    def late(*args, **kwargs):
        child = popen(*args, **kwargs)
        while work.is_dir() and not (work / "release.wrapper").exists():
            time.sleep(0.02)
        return child
    subprocess.Popen = late
    sys.exit(namespace["main"](sys.argv[2:]))
    """)


# Starts $WORK/job known in its own group and waits until it has logged its start, then builds a Guard
# around that group in a process that SIGKILLs itself as soon as the Guard's fork returns, as a wrapper
# killed at that point does. Exits 3 after ending the group when the job does not start within 60 s.
KNOWN_GROUP_PARENT_DIES = textwrap.dedent("""\
    import os, runpy, signal, subprocess, sys, time
    from pathlib import Path
    namespace = runpy.run_path(sys.argv[1])
    work = Path(os.environ["WORK"])
    child = subprocess.Popen([str(work / "job"), "known"], start_new_session=True)
    deadline = time.monotonic() + 60
    while not (work / "events").exists() or "start known" not in (work / "events").read_text().splitlines():
        if child.poll() is not None or time.monotonic() > deadline:
            if child.returncode is None:
                os.killpg(child.pid, signal.SIGKILL)
            sys.exit(3)
        time.sleep(0.02)
    fork = os.fork
    def dying():
        pid = fork()
        if pid:
            os.kill(os.getpid(), signal.SIGKILL)
        return pid
    os.fork = dying
    namespace["Guard"](child.pid, 0.5)
    """)


# Runs tools/gpu_run with each utilization query returning only after the deadline it was given has passed,
# as a wrapper descheduled between a query and what follows it does.
LATE_UTILIZATION = textwrap.dedent("""\
    import runpy, sys, time
    namespace = runpy.run_path(sys.argv[1])
    module = namespace["main"].__globals__
    utilization = module["utilization"]
    def late(device, deadline):
        busy = utilization(device, deadline)
        time.sleep(max(deadline - time.monotonic(), 0.0) + 0.2)
        return busy
    module["utilization"] = late
    sys.exit(namespace["main"](sys.argv[2:]))
    """)


# Acknowledges completed quiet samples so process exit and NVML lag can be ordered without sleeps.
OBSERVED_COMPUTE = textwrap.dedent("""\
    import errno, json, os, runpy, signal, sys
    from pathlib import Path
    namespace = runpy.run_path(sys.argv[1])
    module = namespace["main"].__globals__
    foreign_processes = module["foreign_processes"]
    work = Path(os.environ["WORK"])
    read_text = Path.read_text
    changed_reads = set()
    def controlled_read(path, *args, **kwargs):
        replacement = work / f"stat.{path.parent.name}"
        if path.parent.parent == Path("/proc") and path.name == "stat" and replacement.exists():
            value = read_text(replacement)
            if value == "denied":
                raise PermissionError("injected unreadable process identity")
            if value == "missing":
                raise FileNotFoundError("injected missing ancestor")
            if value == "reaped":
                raise ProcessLookupError(errno.ESRCH, "injected process reaped after open")
            if value == "pause-after-read":
                value = read_text(path, *args, **kwargs)
                (work / "identity-read").touch()
                os.kill(os.getpid(), signal.SIGSTOP)
            if value == "reuse-in-flight":
                value = read_text(path, *args, **kwargs)
                if path in changed_reads:
                    command, fields = value.rsplit(")", 1)
                    fields = fields.split()
                    fields[19] = str(int(fields[19]) + 1)
                    return command + ") " + " ".join(fields)
                changed_reads.add(path)
            return value
        return read_text(path, *args, **kwargs)
    Path.read_text = controlled_read
    def observed(*args, **kwargs):
        foreign = foreign_processes(*args, **kwargs)
        apps = (work / "apps").read_text().split()
        if not apps:
            (work / "sample.empty").touch()
        for pid in apps:
            state = "live" if Path(f"/proc/{pid}").exists() else "gone"
            draft = work / "sample.tmp"
            draft.write_text(json.dumps(foreign))
            draft.replace(work / f"sample.{pid}.{state}")
        return foreign
    module["foreign_processes"] = observed
    sys.exit(namespace["main"](sys.argv[2:]))
    """)


# Runs tools/gpu_run with os.tcsetpgrp failing in CMD's child process after it has moved the
# terminal, so CMD's preexec step raises (subprocess.SubprocessError in the wrapper).
PREEXEC_FAILS = textwrap.dedent("""\
    import errno, os, runpy, sys
    wrapper = os.getpid()
    tcsetpgrp = os.tcsetpgrp
    def failing(fd, group):
        tcsetpgrp(fd, group)
        if os.getpid() != wrapper:
            raise OSError(errno.EIO, "injected")
    os.tcsetpgrp = failing
    namespace = runpy.run_path(sys.argv[1])
    sys.exit(namespace["main"](sys.argv[2:]))
    """)

# The controlling process of a terminal, standing in for a script run from a shell: runs each case,
# prints its name, its exit status and whether the terminal's foreground group is the script's own
# again, then takes the terminal back for the next case.
TERMINAL_OWNER = textwrap.dedent("""\
    import os, signal, subprocess, sys
    gpu_run, harness = sys.argv[1], sys.argv[2]
    cases = {"ran": [gpu_run, "--", "true"], "missing": [gpu_run, "--", "/nonexistent/command"],
             "unprepared": [sys.executable, "-c", harness, gpu_run, "--", "true"]}
    signal.signal(signal.SIGTTOU, signal.SIG_IGN)
    for name, argv in cases.items():
        status = subprocess.run(argv, stderr=subprocess.DEVNULL).returncode
        print(f"case {name} {status} {os.tcgetpgrp(0) == os.getpgrp()}", flush=True)
        os.tcsetpgrp(0, os.getpgrp())
    """)


def read_terminal(master: int, done, deadline: float = DEADLINE) -> bytes:
    """What the terminal's master side reads until done(output) holds, the slave side closes, or the deadline."""
    output = b""
    end = time.monotonic() + deadline
    while not done(output) and time.monotonic() < end:
        if not select.select([master], [], [], 0.1)[0]:
            continue
        try:
            chunk = os.read(master, 1024)
        except OSError:
            break
        if not chunk:
            break
        output += chunk
    return output


def load_gpu_run():
    loader = importlib.machinery.SourceFileLoader("gpu_run_module", str(GPU_RUN))
    spec = importlib.util.spec_from_loader("gpu_run_module", loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    loader.exec_module(module)
    return module


def start_time(pid: int) -> int:
    return int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])


def process_gone(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:  # fail-open-ok: no /proc entry means the process was reaped, which is gone
        return True
    return state == "Z"


class GpuRunCase(unittest.TestCase):
    slots = 4

    def setUp(self) -> None:
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)
        self.locks = self.work / "locks"
        self.locks.mkdir()
        (self.work / "job").write_text(JOB)
        (self.work / "job").chmod(0o755)
        bin_dir = self.work / "bin"
        bin_dir.mkdir()
        (bin_dir / "nvidia-smi").write_text(NVIDIA_SMI)
        (bin_dir / "nvidia-smi").chmod(0o755)
        self.env = dict(os.environ, WORK=str(self.work), CUGEO_GPU_LOCK_DIR=str(self.locks),
                        CUGEO_GPU_SLOTS=str(self.slots), PATH=f"{bin_dir}:{os.environ['PATH']}",
                        CUGEO_GPU_KILL_GRACE_SECONDS="0.5")
        self.env.pop("CUGEO_GPU_HELD", None)
        self.jobs: dict[str, subprocess.Popen] = {}

    def tearDown(self) -> None:
        for name in self.jobs:
            (self.work / f"release.{name}").touch()
        for process in self.jobs.values():
            try:
                process.wait(timeout=DEADLINE)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def start(self, name: str, *options: str, env: dict[str, str] | None = None) -> subprocess.Popen:
        stderr = (self.work / f"stderr.{name}").open("w")
        self.addCleanup(stderr.close)
        process = subprocess.Popen([str(GPU_RUN), *options, "--", str(self.work / "job"), name],
                                   env=env or self.env, stdout=subprocess.DEVNULL, stderr=stderr)
        self.jobs[name] = process
        return process

    def start_command(self, name: str, command: list[str]) -> subprocess.Popen:
        stderr = (self.work / f"stderr.{name}").open("w")
        self.addCleanup(stderr.close)
        process = subprocess.Popen([str(GPU_RUN), "--", *command], env=self.env, stderr=stderr)
        self.jobs[name] = process
        return process

    @staticmethod
    def processes(*pids: int) -> str:
        """ps lines for `pids` and their children, to diagnose a run that did not end."""
        listed = ",".join(map(str, pids))
        return subprocess.run(["ps", "-o", "pid,ppid,pgid,stat,wchan:24,args", "--pid", listed, "--ppid", listed],
                              capture_output=True, text=True, check=False).stdout

    def events(self) -> list[str]:
        path = self.work / "events"
        return path.read_text().splitlines() if path.exists() else []

    def started(self, name: str) -> bool:
        return f"start {name}" in self.events()

    def stderr(self, name: str) -> str:
        return (self.work / f"stderr.{name}").read_text()

    def await_start(self, name: str) -> None:
        eventually(lambda: self.started(name), f"{name} to start")

    def await_waiting(self, name: str) -> None:
        eventually(lambda: "waiting" in self.stderr(name), f"{name} to wait")
        self.assertFalse(self.started(name), f"{name} started while its wrapper waits")

    def release(self, name: str) -> int:
        (self.work / f"release.{name}").touch()
        return self.jobs[name].wait(timeout=DEADLINE)

    def pid(self, name: str) -> int:
        return int((self.work / f"pid.{name}").read_text())

    def gpu_run(self, *arguments: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
        return subprocess.run([str(GPU_RUN), *arguments], env=env or self.env, capture_output=True, text=True,
                              timeout=DEADLINE)

    def start_harness(self, name: str, harness: str, *options: str) -> subprocess.Popen:
        """Starts job NAME under tools/gpu_run run through `harness`."""
        stderr = (self.work / f"stderr.{name}").open("w")
        self.addCleanup(stderr.close)
        process = subprocess.Popen([sys.executable, "-c", harness, str(GPU_RUN), *options, "--",
                                    str(self.work / "job"), name], env=self.env, stdout=subprocess.DEVNULL,
                                   stderr=stderr)
        self.jobs[name] = process
        return process

    def stopped(self, pid: int) -> bool:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "T"

    def assert_refused(self, status: int, stderr: str, holder: int) -> None:
        """Exit 75 after the refusal line naming the lock record of wrapper `holder`."""
        self.assertEqual(status, 75, stderr)
        self.assertRegex(stderr, rf"(?m)^gpu_run: refused \(resource limit\): .*\bpid {holder} start ")


class AdmissionTests(GpuRunCase):
    slots = 2

    def test_n_normal_jobs_run_at_once_and_the_next_one_waits(self) -> None:
        self.start("a")
        self.start("b")
        self.await_start("a")
        self.await_start("b")
        self.start("c")
        self.await_waiting("c")
        self.assertEqual(self.release("a"), 0)
        self.await_start("c")
        self.assertNotIn("end b", self.events())

    def test_a_job_with_two_slots_counts_as_two(self) -> None:
        self.start("a", "--slots", "2")
        self.await_start("a")
        self.start("b")
        self.await_waiting("b")
        self.release("a")
        self.await_start("b")

    def test_the_waiting_line_names_the_holders_and_the_lock_file_records_them(self) -> None:
        holder = self.start("a", "--slots", "2")
        self.await_start("a")
        records = [path.read_text() for path in sorted(self.locks.glob("slot.0.*"))]
        self.assertEqual(records, [f"pid {holder.pid} start {start_time(holder.pid)} job: {self.work / 'job'} a\n"] * 2)
        self.start("b")
        self.await_waiting("b")
        self.assertIn(f"pid {holder.pid} start {start_time(holder.pid)} job: ", self.stderr("b"))
        self.release("a")
        self.await_start("b")

    def test_an_exclusive_job_waits_for_running_jobs_and_blocks_later_arrivals(self) -> None:
        self.start("a")
        self.await_start("a")
        self.start("x", "--exclusive")
        self.await_waiting("x")
        self.start("b")
        self.await_waiting("b")
        self.release("a")
        self.await_start("x")
        self.assertFalse(self.started("b"))
        self.release("x")
        self.await_start("b")

    def test_a_train_that_arrives_after_waiting_normal_jobs_starts_first(self) -> None:
        self.start("a", "--slots", "2")
        self.await_start("a")
        waiting = [f"b{index}" for index in range(6)]
        for name in waiting:
            self.start(name)
            self.await_waiting(name)
        self.start("t", "--priority", "train", "--slots", "2")
        self.await_waiting("t")
        self.release("a")
        self.await_start("t")
        self.assertEqual([name for name in waiting if self.started(name)], [])
        self.release("t")
        eventually(lambda: sum(map(self.started, waiting)) == 2, "two waiting jobs to start after the train")

    def test_a_one_slot_job_past_the_turnstile_takes_its_slot_before_a_train_that_arrives_later(self) -> None:
        self.start("a")
        self.await_start("a")
        stderr = (self.work / "stderr.b").open("w")
        self.addCleanup(stderr.close)
        self.jobs["b"] = subprocess.Popen([sys.executable, "-c", PAUSED_GPU_RUN, str(GPU_RUN), "--",
                                           str(self.work / "job"), "b"], env=self.env, stderr=stderr)
        self.addCleanup(lambda: self.jobs["b"].send_signal(signal.SIGCONT))
        eventually((self.work / "paused").exists, "b to pause before its slot scan")
        eventually(lambda: Path(f"/proc/{self.jobs['b'].pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "T",
                   "b to stop")
        self.start("t", "--priority", "train", "--all")
        self.await_waiting("t")
        self.jobs["b"].send_signal(signal.SIGCONT)
        self.await_start("b")
        self.release("a")
        self.assertFalse(self.started("t"))
        self.release("b")
        self.await_start("t")

    def test_a_train_holds_the_turnstile_until_it_has_every_slot_it_asked_for(self) -> None:
        self.start("a")
        self.await_start("a")
        self.start("t", "--priority", "train", "--all")
        self.await_waiting("t")
        self.start("b")
        self.await_waiting("b")
        self.release("a")
        self.await_start("t")
        self.assertFalse(self.started("b"))
        self.release("t")
        self.await_start("b")


    def test_a_multi_slot_job_holds_the_turnstile_so_later_one_slot_jobs_cannot_pass_it(self) -> None:
        self.start("a")
        self.await_start("a")
        self.start("k", "--slots", "2")
        self.await_waiting("k")
        self.start("b")
        self.await_waiting("b")
        self.release("a")
        self.await_start("k")
        self.assertFalse(self.started("b"))
        self.release("k")
        self.await_start("b")

    def test_equal_device_indices_share_one_device(self) -> None:
        self.start("x", "--device", "0", "--exclusive")
        self.await_start("x")
        self.start("y", "--device", "00", "--exclusive")
        self.await_waiting("y")
        self.release("x")
        self.await_start("y")
        self.assertEqual(sorted(path.name for path in self.locks.glob("window.*")), ["window.0"])


class TrainSharingTests(GpuRunCase):
    """A train of K < N slots, as the merge gate asks for, leaves N-K slots to other jobs."""

    slots = 4

    def test_one_slot_jobs_start_beside_a_train_that_holds_its_slots(self) -> None:
        self.start("t", "--priority", "train", "--slots", "2")
        self.await_start("t")
        self.start("b")
        self.start("c")
        self.await_start("b")
        self.await_start("c")
        self.start("d")
        self.await_waiting("d")
        self.assertNotIn("end t", self.events())
        self.assertEqual(self.release("b"), 0)
        self.await_start("d")

    def test_a_waiting_train_takes_freed_slots_ahead_of_later_jobs_which_then_run_beside_it(self) -> None:
        for name in ("a1", "a2", "a3"):
            self.start(name)
            self.await_start(name)
        self.start("t", "--priority", "train", "--slots", "2")
        self.await_waiting("t")
        self.start("b")
        self.await_waiting("b")
        self.release("a1")
        self.await_start("t")
        self.assertFalse(self.started("b"), "a job queued behind the train took a slot before it")
        self.release("a2")
        self.await_start("b")
        self.assertNotIn("end t", self.events())


class ExclusiveLimitTests(GpuRunCase):
    """An --exclusive hold is refused beside a train and ends at its cap."""

    slots = 2

    def test_an_exclusive_request_is_refused_while_a_train_runs(self) -> None:
        train = self.start("t", "--priority", "train", "--slots", "1")
        self.await_start("t")
        marker = self.work / "ran"
        done = self.gpu_run("--exclusive", "--", "touch", str(marker))
        self.assert_refused(done.returncode, done.stderr, train.pid)
        self.assertFalse(marker.exists())
        self.assertIn(f"pid {train.pid} start {start_time(train.pid)} train: ", done.stderr)
        self.start("b")
        self.await_start("b")
        self.release("b")
        self.release("t")
        self.assertEqual(self.gpu_run("--exclusive", "--", "touch", str(marker)).returncode, 0)
        self.assertTrue(marker.exists())

    def test_a_train_that_still_waits_for_its_slots_refuses_an_exclusive_request(self) -> None:
        self.start("a")
        self.start("b")
        self.await_start("a")
        self.await_start("b")
        self.start("t", "--priority", "train", "--slots", "2")
        self.await_waiting("t")
        marker = self.work / "ran"
        done = self.gpu_run("--exclusive", "--", "touch", str(marker))
        self.assertEqual(done.returncode, 75, done.stderr)
        self.assertFalse(marker.exists())
        self.release("a")
        self.release("b")
        self.await_start("t")

    def test_an_exclusive_request_that_waits_for_the_turnstile_is_refused_once_a_train_takes_the_device(self) -> None:
        # The exclusive request is stopped while it waits, so the train takes the device after its arrival check.
        self.start("a")
        self.await_start("a")
        self.start("j", "--all")
        self.await_waiting("j")
        exclusive = self.start("x", "--exclusive")
        self.await_waiting("x")
        exclusive.send_signal(signal.SIGSTOP)
        self.addCleanup(lambda: exclusive.poll() is not None or exclusive.send_signal(signal.SIGCONT))
        self.release("a")
        self.await_start("j")
        self.release("j")
        train = self.start("t", "--priority", "train", "--slots", "1")
        self.await_start("t")
        exclusive.send_signal(signal.SIGCONT)
        self.assert_refused(exclusive.wait(timeout=DEADLINE), self.stderr("x"), train.pid)
        self.assertFalse(self.started("x"))
        self.start("b")
        self.await_start("b")

    def test_the_cap_counts_from_when_the_exclusive_request_takes_the_window(self) -> None:
        started = self.work / "started"
        self.start("a")
        self.await_start("a")
        wrapper = self.start("x", "--exclusive", "--started", str(started),
                             env=self.env | {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": "2"})
        self.await_waiting("x")
        time.sleep(2.5)  # longer than the cap, all of it spent waiting for the window
        self.release("a")
        self.await_start("x")
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 124, self.stderr("x"))
        self.assertGreaterEqual(time.monotonic() - float(started.read_text()), 1.0)
        self.assertNotIn("end x", self.events())

    def test_the_cap_bounds_each_quiet_query_and_no_command_starts_after_it(self) -> None:
        # Quiet holds at every sample, but the queries take longer than the cap: a query cut short by the cap,
        # or a quiet answer that arrives after it, ends the wrapper with 124 before CMD.
        (self.work / "apps").write_text("")
        marker = self.work / "ran"
        for delay, cap in (("30", "0.5"), ("0.4", "0.6")):
            with self.subTest(delay=delay, cap=cap):
                (self.work / "smi-delay").write_text(f"{delay}\n")
                begun = time.monotonic()
                done = self.gpu_run("--exclusive", "--quiet", "--", "touch", str(marker),
                                    env=self.env | {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": cap})
                self.assertEqual(done.returncode, 124, done.stderr)
                self.assertLess(time.monotonic() - begun, 15.0, "a query outran the cap")
                self.assertFalse(marker.exists())
        (self.work / "smi-delay").unlink()
        started = self.work / "started"
        for apps in ("", f"{os.getpid()}\n"):
            with self.subTest(late_answer="quiet" if not apps else "busy"):
                (self.work / "apps").write_text(apps)
                done = subprocess.run([sys.executable, "-c", LATE_UTILIZATION, str(GPU_RUN), "--exclusive", "--quiet",
                                       "--started", str(started), "--", "touch", str(marker)],
                                      env=self.env | {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": "0.5"}, capture_output=True,
                                      text=True, timeout=DEADLINE)
                self.assertEqual(done.returncode, 124, done.stderr)
                self.assertFalse(started.exists(), "CMD started after the cap")
        (self.work / "apps").write_text("")
        self.assertEqual(self.gpu_run("--exclusive", "--quiet", "--", "touch", str(marker)).returncode, 0)
        self.assertTrue(marker.exists())

    def test_an_exclusive_command_ends_at_the_cap(self) -> None:
        self.start("a", "--exclusive", env=self.env | {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": "1"})
        self.await_start("a")
        self.start("b")
        self.assertEqual(self.jobs["a"].wait(timeout=DEADLINE), 124, self.stderr("a"))
        self.assertNotIn("end a", self.events())
        self.await_start("b")

    def test_the_cap_ends_a_quiet_wait_before_the_command(self) -> None:
        (self.work / "apps").write_text(f"{os.getpid()}\n")
        marker = self.work / "ran"
        done = self.gpu_run("--exclusive", "--quiet", "--", "touch", str(marker),
                            env=self.env | {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": "1"})
        self.assertEqual(done.returncode, 124, done.stderr)
        self.assertFalse(marker.exists())
        self.assertEqual(self.gpu_run("--", "true").returncode, 0)

    def test_a_timeout_above_the_cap_is_refused_and_the_default_cap_is_1800_seconds(self) -> None:
        marker = self.work / "ran"
        for env, timeout in ((self.env | {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": "60"}, "61"), (self.env, "1801")):
            with self.subTest(timeout=timeout):
                done = self.gpu_run("--exclusive", "--timeout", timeout, "--", "touch", str(marker), env=env)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertFalse(marker.exists())
        self.assertEqual(self.gpu_run("--exclusive", "--timeout", "1800", "--", "touch", str(marker)).returncode, 0)
        self.assertTrue(marker.exists())
        for value in ("0", "x", ""):
            with self.subTest(cap=value):
                done = self.gpu_run("--exclusive", "--", "true", env=self.env | {"CUGEO_GPU_EXCLUSIVE_CAP_SECONDS": value})
                self.assertEqual(done.returncode, 2, done.stderr)


class EscalationTests(GpuRunCase):
    """A request beyond a train's hold, from inside it, takes the slots the train lacks."""

    slots = 4

    def train(self, name: str, script: str) -> subprocess.Popen:
        """A 2-slot train running `sh -c script` with $GPU_RUN set; its and its nested wrappers' stderr go to stderr.NAME."""
        stderr = (self.work / f"stderr.{name}").open("w")
        self.addCleanup(stderr.close)
        process = subprocess.Popen([str(GPU_RUN), "--priority", "train", "--slots", "2", "--", "sh", "-c", script],
                                   env=self.env | {"GPU_RUN": str(GPU_RUN)}, stdout=subprocess.DEVNULL, stderr=stderr)
        self.jobs[name] = process
        return process

    def await_free_slots(self, count: int) -> None:
        """`count` one-slot jobs start, so at least that many slots are free."""
        names = [f"free{count}.{index}" for index in range(count)]
        for name in names:
            self.start(name)
        for name in names:
            self.await_start(name)
        for name in names:
            self.release(name)

    def test_escalation_drains_the_other_holders_and_runs_ahead_of_later_jobs(self) -> None:
        self.start("a")
        self.start("b")
        self.await_start("a")
        self.await_start("b")
        self.train("t", '"$GPU_RUN" --all -- "$WORK/job" e')
        eventually(lambda: "waiting" in self.stderr("t"), "the escalation to wait")
        self.start("c")
        self.await_waiting("c")
        self.release("a")
        eventually(lambda: "end a" in self.events(), "a to end")
        self.assertFalse(self.started("e"), "the escalation ran before it held every slot")
        self.release("b")
        self.await_start("e")
        self.assertFalse(self.started("c"), "a job queued behind the escalation took a slot")
        done = self.gpu_run("--exclusive", "--", "true")
        self.assertEqual(done.returncode, 75, done.stderr)
        (self.work / "release.e").touch()
        self.assertEqual(self.jobs["t"].wait(timeout=DEADLINE), 0, self.stderr("t"))
        self.await_start("c")

    def test_inside_an_escalation_every_slot_is_held(self) -> None:
        done = subprocess.run([str(GPU_RUN), "--priority", "train", "--slots", "2", "--", str(GPU_RUN), "--all", "--",
                               str(GPU_RUN), "--held", "--all"], env=self.env, capture_output=True, text=True,
                              timeout=DEADLINE)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_escalation_under_a_foreign_train_is_refused(self) -> None:
        self.start("f", "--priority", "train", "--slots", "1")
        self.await_start("f")
        marker = self.work / "ran"
        train = self.train("t", f'"$GPU_RUN" --all -- touch "{marker}"')
        self.assert_refused(train.wait(timeout=DEADLINE), self.stderr("t"), self.jobs["f"].pid)
        self.assertFalse(marker.exists())

    def test_the_escalated_slots_are_released_when_the_command_fails(self) -> None:
        self.train("t", '"$GPU_RUN" --all -- sh -c "exit 3"; echo "escalation $?" >>"$WORK/events"; "$WORK/job" t')
        self.await_start("t")
        self.assertIn("escalation 3", self.events())
        self.await_free_slots(2)

    def test_the_escalated_slots_are_released_when_its_wrapper_is_killed(self) -> None:
        self.train("t", '"$GPU_RUN" --all -- sh -c \'trap "" TERM; exec "$WORK/job" e\'; "$WORK/job" t')
        self.await_start("e")
        wrapper = int(Path(f"/proc/{self.pid('e')}/stat").read_text().rsplit(")", 1)[1].split()[1])
        command = self.pid("e")
        os.kill(wrapper, signal.SIGKILL)
        self.await_start("t")
        self.await_free_slots(2)
        self.assertTrue(process_gone(command), "the escalated command outlived its killed wrapper")
        self.assertNotIn("end e", self.events())

    def test_a_multi_slot_job_that_would_hold_the_turnstile_behind_a_train_is_refused(self) -> None:
        train = self.start("t", "--priority", "train", "--slots", "2")
        self.await_start("t")
        marker = self.work / "ran"
        done = self.gpu_run("--slots", "3", "--", "touch", str(marker))
        self.assert_refused(done.returncode, done.stderr, train.pid)
        self.assertFalse(marker.exists())
        self.assertEqual(self.gpu_run("--slots", "2", "--", "touch", str(marker)).returncode, 0)
        self.assertTrue(marker.exists())

    def test_a_multi_slot_job_that_waits_for_the_turnstile_is_refused_once_a_train_takes_its_slots(self) -> None:
        for name in ("a", "b", "c"):
            self.start(name)
            self.await_start(name)
        train = self.start("t", "--priority", "train", "--slots", "2")
        self.await_waiting("t")
        job = self.start("j", "--slots", "3")
        self.await_waiting("j")
        self.release("a")
        self.await_start("t")
        self.assert_refused(job.wait(timeout=DEADLINE), self.stderr("j"), train.pid)
        self.release("b")
        self.start("d")
        self.await_start("d")

    def test_escalated_slots_are_a_trains_so_a_multi_slot_job_beside_them_is_refused(self) -> None:
        train = self.train("t", '"$GPU_RUN" --slots 3 -- "$WORK/job" e')
        self.await_start("e")
        marker = self.work / "ran"
        done = self.gpu_run("--slots", "2", "--", "touch", str(marker))
        self.assertEqual(done.returncode, 75, done.stderr)
        self.assertRegex(done.stderr, r"(?m)^gpu_run: refused \(resource limit\): .* train: ")
        self.assertFalse(marker.exists())
        (self.work / "release.e").touch()
        self.assertEqual(train.wait(timeout=DEADLINE), 0, self.stderr("t"))

    def test_sibling_escalations_run_one_after_the_other(self) -> None:
        # The first escalation waits for a slot, so the second waits for the turnstile longer than its bound
        # on a job that is no train; a sibling holding it is the same train, so it keeps waiting.
        self.env["CUGEO_GPU_ESCALATION_WAIT_SECONDS"] = "1"
        self.start("a")
        self.await_start("a")
        script = ('"$GPU_RUN" --all -- "$WORK/job" e1 & first=$!; '
                  'until [ -e "$WORK/go" ]; do sleep 0.02; done; '
                  '"$GPU_RUN" --all -- "$WORK/job" e2; echo "e2 exit $?" >>"$WORK/events"; '
                  'wait $first; echo "e1 exit $?" >>"$WORK/events"')
        train = self.train("t", script)
        eventually(lambda: "waiting" in self.stderr("t"), "the first escalation to wait")
        (self.work / "go").touch()
        eventually(lambda: self.stderr("t").count("waiting") >= 2, "the second escalation to wait")
        time.sleep(1.5)
        self.assertNotIn("e2 exit 75", self.events())
        self.release("a")
        self.await_start("e1")
        self.assertFalse(self.started("e2"))
        (self.work / "release.e1").touch()
        self.await_start("e2")
        (self.work / "release.e2").touch()
        self.assertEqual(train.wait(timeout=DEADLINE), 0, self.stderr("t"))
        events = self.events()
        self.assertLess(events.index("end e1"), events.index("start e2"))
        self.assertIn("e1 exit 0", events)
        self.assertIn("e2 exit 0", events)

    def test_a_sibling_escalation_waits_for_the_slots_of_a_partial_one(self) -> None:
        script = ('"$GPU_RUN" --slots 3 -- "$WORK/job" e1 & first=$!; '
                  'until grep -qx "start e1" "$WORK/events" 2>/dev/null; do sleep 0.02; done; '
                  '"$GPU_RUN" --all -- "$WORK/job" e2; echo "e2 exit $?" >>"$WORK/events"; wait $first')
        train = self.train("t", script)
        self.await_start("e1")
        eventually(lambda: "waiting" in self.stderr("t"), "the second escalation to wait")
        self.start("c")
        self.await_waiting("c")
        (self.work / "release.e1").touch()
        self.await_start("e2")
        self.assertFalse(self.started("c"), "a job queued behind the escalation took a slot")
        (self.work / "release.e2").touch()
        self.assertEqual(train.wait(timeout=DEADLINE), 0, self.stderr("t"))
        self.assertIn("e2 exit 0", self.events())
        self.await_start("c")

    def test_an_escalation_under_an_escalation_is_refused_while_a_sibling_waits_on_its_ancestor(self) -> None:
        # The sibling e2 holds intent until e1's slot frees; e1 waits for its nested --all, which would wait for
        # intent: each would wait on the other.
        nested = ('echo "start e1" >>"$WORK/events"; until [ -e "$WORK/go" ]; do sleep 0.02; done; '
                  '"$GPU_RUN" --all -- touch "$WORK/inner"; echo "inner exit $?" >>"$WORK/events"')
        script = (f'"$GPU_RUN" --slots 3 -- sh -c \'{nested}\' & first=$!; '
                  'until grep -qx "start e1" "$WORK/events" 2>/dev/null; do sleep 0.02; done; '
                  '"$GPU_RUN" --all -- "$WORK/job" e2; echo "e2 exit $?" >>"$WORK/events"; wait $first')
        train = self.train("t", script)
        self.await_start("e1")
        eventually(lambda: "waiting" in self.stderr("t"), "the sibling to wait")
        (self.work / "go").touch()
        eventually(lambda: "inner exit 75" in self.events(), "the nested escalation to be refused")
        self.assertFalse((self.work / "inner").exists())
        self.await_start("e2")
        (self.work / "release.e2").touch()
        self.assertEqual(train.wait(timeout=DEADLINE), 0, self.stderr("t"))

    def test_an_escalation_rechecks_for_another_train_once_it_holds_the_turnstile(self) -> None:
        marker = self.work / "ran"
        self.env["HARNESS"] = PAUSED_SCAN
        self.train("t", f'"{sys.executable}" -c "$HARNESS" "$GPU_RUN" --slots 3 -- touch "{marker}"; '
                        'echo "escalation exit $?" >>"$WORK/events"; "$WORK/job" t')
        eventually((self.work / "paused").exists, "the escalation to pause after its first scan")
        paused = int((self.work / "paused.pid").read_text())
        self.addCleanup(lambda: process_gone(paused) or os.kill(paused, signal.SIGCONT))
        eventually(lambda: self.stopped(paused), "the escalation to stop")
        foreign = self.start("f", "--priority", "train", "--slots", "1")
        self.await_start("f")
        os.kill(paused, signal.SIGCONT)
        self.await_start("t")
        self.assertIn("escalation exit 75", self.events())
        self.assertFalse(marker.exists())
        self.assert_refused(75, self.stderr("t"), foreign.pid)

    def test_an_escalation_is_refused_while_another_train_waits_holding_the_turnstile(self) -> None:
        self.train("t", '"$WORK/job" t; "$GPU_RUN" --all -- touch "$WORK/ran"; '
                        'echo "escalation exit $?" >>"$WORK/events"')
        self.await_start("t")
        self.start("a")
        self.start("b")
        self.await_start("a")
        self.await_start("b")
        foreign = self.start("f", "--priority", "train", "--slots", "1")
        self.await_waiting("f")
        (self.work / "release.t").touch()
        eventually(lambda: "escalation exit 75" in self.events(), "the escalation to be refused")
        self.assertFalse((self.work / "ran").exists())
        self.assertFalse(self.started("f"))
        self.assert_refused(75, self.stderr("t"), foreign.pid)

    def test_an_escalation_waiting_for_the_turnstile_is_refused_once_another_train_takes_it(self) -> None:
        # The other train waits for the escalating train's slots while it holds intent, and the escalation
        # waits for intent: each would wait on the other.
        marker = self.work / "ran"
        self.env["HARNESS"] = PAUSED_WAIT
        self.train("t", 'echo "start t" >>"$WORK/events"; until [ -e "$WORK/go" ]; do sleep 0.02; done; '
                        f'"{sys.executable}" -c "$HARNESS" "$GPU_RUN" --all -- touch "{marker}"; '
                        'echo "escalation exit $?" >>"$WORK/events"')
        self.await_start("t")
        self.start("a")
        self.start("b")
        self.await_start("a")
        self.await_start("b")
        self.start("y", "--slots", "2")
        self.await_waiting("y")
        (self.work / "go").touch()
        eventually((self.work / "paused").exists, "the escalation to pause after its first wait")
        paused = int((self.work / "paused.pid").read_text())
        self.addCleanup(lambda: process_gone(paused) or os.kill(paused, signal.SIGCONT))
        eventually(lambda: self.stopped(paused), "the escalation to stop")
        self.assertIn("turnstile", self.stderr("t"))
        self.release("a")
        self.release("b")
        self.await_start("y")
        foreign = self.start("f", "--all", "--priority", "train")
        eventually(lambda: "slots" in self.stderr("f"), "the other train to wait for slots holding intent")
        os.kill(paused, signal.SIGCONT)
        eventually(lambda: "escalation exit 75" in self.events(), "the escalation to be refused")
        self.assertFalse(marker.exists())
        self.assert_refused(75, self.stderr("t"), foreign.pid)
        self.release("y")
        self.await_start("f")

    def test_an_escalation_waits_a_bounded_time_on_an_older_wrappers_hold_of_the_turnstile(self) -> None:
        # An older gpu_run's --exclusive or multi-slot job waits for the train to end while it holds intent.
        for options in (["--exclusive"], ["--all"]):
            with self.subTest(options=options):
                name = options[0][2:]
                self.env["CUGEO_GPU_ESCALATION_WAIT_SECONDS"] = "1"
                train = self.train(f"t{name}", f'"$WORK/job" t{name}; "$GPU_RUN" --all -- touch "$WORK/ran"; '
                                               f'echo "escalation {name} exit $?" >>"$WORK/events"')
                self.await_start(f"t{name}")
                older = self.start_harness(name, TRAIN_BLIND, *options)
                self.await_waiting(name)
                (self.work / f"release.t{name}").touch()
                eventually(lambda: f"escalation {name} exit 75" in self.events(), "the escalation to be refused")
                self.assertFalse((self.work / "ran").exists())
                self.assert_refused(75, self.stderr(f"t{name}"), older.pid)
                self.assertIn("turnstile", self.stderr(f"t{name}"))
                self.assertEqual(train.wait(timeout=DEADLINE), 0)
                self.await_start(name)
                self.release(name)

    def test_the_bound_on_the_turnstile_wait_is_60_seconds_unless_set(self) -> None:
        self.assertEqual(load_gpu_run().DEFAULT_ESCALATION_WAIT_SECONDS, 60.0)
        self.env["CUGEO_GPU_ESCALATION_WAIT_SECONDS"] = "0"
        marker = self.work / "ran"
        train = self.train("t", f'"$GPU_RUN" --all -- touch "{marker}"')
        self.assertEqual(train.wait(timeout=DEADLINE), 2, self.stderr("t"))
        self.assertFalse(marker.exists())


class ReleaseTests(GpuRunCase):
    slots = 1

    def test_a_wrapper_killed_with_sigkill_frees_its_slot_and_ends_its_command(self) -> None:
        holder = self.start("a")
        self.await_start("a")
        command = self.pid("a")
        self.start("b")
        self.await_waiting("b")
        holder.kill()
        holder.wait(timeout=DEADLINE)
        self.await_start("b")
        eventually(lambda: process_gone(command), "the killed wrapper's command to end")

    def test_processes_left_in_the_command_group_end_before_the_slot_is_released(self) -> None:
        done = self.gpu_run("--", "sh", "-c", f'"{self.work / "job"}" left >/dev/null 2>&1 & '
                            f'until grep -qx "start left" "$WORK/events" 2>/dev/null; do sleep 0.02; done')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(self.started("left"))
        self.assertTrue(process_gone(self.pid("left")), "a process of CMD's group outlived the wrapper")

    def test_a_process_that_leaves_the_command_group_holds_no_slot(self) -> None:
        self.addCleanup((self.work / "release.away").touch)
        done = self.gpu_run("--", "sh", "-c", f'setsid "{self.work / "job"}" away >/dev/null 2>&1 & '
                            f'until grep -qx "start away" "$WORK/events" 2>/dev/null; do sleep 0.02; done')
        self.assertEqual(done.returncode, 0, done.stderr)
        self.await_start("away")
        self.start("b")
        self.await_start("b")
        self.assertFalse(process_gone(self.pid("away")))

    def test_the_guard_ends_the_command_group_of_a_killed_wrapper_before_its_slot_frees(self) -> None:
        stderr = (self.work / "stderr.wrapper").open("w")
        self.addCleanup(stderr.close)
        wrapper = subprocess.Popen([str(GPU_RUN), "--", "sh", "-c",
                                    f'"{self.work / "job"}" child >/dev/null 2>&1 & wait'], env=self.env,
                                   stderr=stderr)
        self.await_start("child")
        self.start("b")
        self.await_waiting("b")
        wrapper.kill()
        wrapper.wait(timeout=DEADLINE)
        self.await_start("b")
        self.assertTrue(process_gone(self.pid("child")), "the slot freed while the command group still ran")
        self.assertIn(f"wrapper {wrapper.pid} died", self.stderr("wrapper"))

    def test_the_guard_ends_the_command_of_a_wrapper_killed_right_after_the_command_started(self) -> None:
        wrapper = self.start_harness("a", LATE_START)
        self.await_start("a")
        command = self.pid("a")
        wrapper.kill()
        wrapper.wait(timeout=DEADLINE)
        self.start("b")
        self.await_start("b")
        self.assertTrue(process_gone(command), "the slot freed while the command still ran")

    def test_the_guard_of_a_known_group_ends_it_when_its_parent_dies_right_after_the_fork(self) -> None:
        stderr = (self.work / "stderr.parent").open("w")
        self.addCleanup(stderr.close)
        parent = subprocess.Popen([sys.executable, "-c", KNOWN_GROUP_PARENT_DIES, str(GPU_RUN)], env=self.env,
                                  stderr=stderr)
        self.jobs["known"] = parent
        group = None
        try:
            self.await_start("known")
            group = self.pid("known")
            self.assertEqual(parent.wait(timeout=DEADLINE), -signal.SIGKILL)
            eventually(lambda: process_gone(group), "the group of the killed parent to end")
            self.assertIn(f"wrapper {parent.pid} died", self.stderr("parent"))
        finally:
            if group is not None:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:  # fail-open-ok: the owned group has already ended
                    pass

    def test_the_guard_ends_a_stubborn_group_before_completed_admission(self) -> None:
        # Guard's contract retains admission descriptors until CMD's whole group has ended.
        script = (f'(trap "" TERM; exec "{self.work / "job"}" stubborn) >/dev/null 2>&1 & '
                  f'exec "{self.work / "job"}" leader')
        stderr = (self.work / "stderr.wrapper").open("w")
        self.addCleanup(stderr.close)
        wrapper = subprocess.Popen([sys.executable, "-c", PAUSED_GUARD_SIGNAL, str(GPU_RUN), "--",
                                    "sh", "-c", script], env=self.env, stderr=stderr)
        self.jobs["leader"] = wrapper
        group = None
        try:
            self.await_start("stubborn")
            self.await_start("leader")
            group = self.pid("leader")
            self.assertFalse(process_gone(self.pid("stubborn")))
            wrapper.kill()
            wrapper.wait(timeout=DEADLINE)
            paused = self.work / "guard-paused"
            eventually(paused.exists, "the Guard's first termination request")
            self.start_harness("b", PAUSED_ADMISSION)
            eventually((self.work / "admitted").exists, "completed real lock admission")
            self.assertTrue(process_gone(self.pid("stubborn")),
                            "completed admission while the stubborn command group still ran")
            self.assertTrue(process_gone(group), "completed admission while the group leader still ran")
            with self.assertRaises(ProcessLookupError):
                os.killpg(group, 0)
            self.assertIn(f"wrapper {wrapper.pid} died", self.stderr("wrapper"))
            (self.work / "release.admission").touch()
            self.await_start("b")
            self.assertTrue(process_gone(self.pid("stubborn")), "the slot freed while the group still ran")
            self.assertTrue(process_gone(group))
        finally:
            (self.work / "release.guard").touch()
            (self.work / "release.admission").touch()
            if group is not None:
                try:
                    os.killpg(group, signal.SIGKILL)
                except ProcessLookupError:  # fail-open-ok: the owned group has already ended
                    pass

    def test_a_process_that_outlives_a_killed_wrapper_holds_no_slot(self) -> None:
        # The wrapper dies without unlocking, so only close-on-exec keeps the descendant from holding its lock.
        self.addCleanup((self.work / "release.away").touch)
        wrapper = subprocess.Popen([str(GPU_RUN), "--", "sh", "-c",
                                    f'setsid "{self.work / "job"}" away >/dev/null 2>&1 & wait'], env=self.env)
        self.await_start("away")
        wrapper.kill()
        wrapper.wait(timeout=DEADLINE)
        self.start("b")
        self.await_start("b")
        self.assertFalse(process_gone(self.pid("away")))

    def test_a_group_member_that_ignores_sigterm_is_killed_before_the_wrapper_returns(self) -> None:
        # The leader ends on SIGTERM; its sibling ignores it, so only the SIGKILL after the grace ends it.
        script = (f'(trap "" TERM; exec "{self.work / "job"}" stubborn) >/dev/null 2>&1 & '
                  f'exec "{self.work / "job"}" leader')
        wrapper = subprocess.Popen([str(GPU_RUN), "--timeout", "1", "--", "sh", "-c", script], env=self.env,
                                   stderr=subprocess.DEVNULL)
        self.jobs["leader"] = wrapper
        self.await_start("stubborn")
        self.await_start("leader")
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 124)
        self.assertTrue(process_gone(self.pid("stubborn")))
        self.assertTrue(process_gone(self.pid("leader")))

    def test_the_command_exit_status_is_returned(self) -> None:
        self.assertEqual(self.gpu_run("--", "sh", "-c", "exit 0").returncode, 0)
        self.assertEqual(self.gpu_run("--", "sh", "-c", "exit 7").returncode, 7)
        self.assertEqual(self.gpu_run("--", "sh", "-c", "kill -TERM $$").returncode, 128 + signal.SIGTERM)

    def test_each_forwarded_signal_reaches_the_command(self) -> None:
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
            with self.subTest(signal=signum.name):
                name = f"s{signum.value}"
                script = f'trap \'echo "trapped {name}" >>"$WORK/events"; exit 3\' {signum.name[3:]}; ' \
                         f'echo $$ >"$WORK/pid.{name}"; echo "start {name}" >>"$WORK/events"; ' \
                         'while :; do sleep 0.02; done'
                wrapper = self.start_command(name, ["sh", "-c", script])
                self.await_start(name)
                wrapper.send_signal(signum)
                status, running = None, ""
                try:
                    status = wrapper.wait(timeout=DEADLINE)
                except subprocess.TimeoutExpired:
                    running = self.processes(wrapper.pid, self.pid(name))
                    wrapper.kill()
                    wrapper.wait(timeout=DEADLINE)
                self.assertEqual(status, 3, f"stderr: {self.stderr(name)!r}; events: {self.events()}; "
                                            f"still running:\n{running}")
                self.assertIn(f"trapped {name}", self.events())

    def test_timeout_counts_from_the_start_of_the_command(self) -> None:
        started = self.work / "started"
        self.start("a")
        self.await_start("a")
        wrapper = self.start("t", "--timeout", "1", "--started", str(started))
        self.await_waiting("t")
        time.sleep(1.5)  # longer than the timeout, all of it spent waiting
        self.release("a")
        self.await_start("t")
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 124)
        returned = time.monotonic()
        self.assertGreaterEqual(returned - float(started.read_text()), 1.0)
        self.assertNotIn("end t", self.events())

    def test_a_command_reads_the_terminal_when_the_wrapper_owns_it(self) -> None:
        pid, master = pty.fork()
        if pid == 0:
            os.execve(str(GPU_RUN), [str(GPU_RUN), "--", "sh", "-c", 'read line; echo "got $line"'], self.env)
        self.addCleanup(os.close, master)
        os.write(master, b"hello\n")
        output = read_terminal(master, lambda text: b"got hello" in text)
        if b"got hello" not in output:
            os.killpg(pid, signal.SIGKILL)
        _, status = os.waitpid(pid, 0)
        self.assertIn(b"got hello", output)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)

    def test_the_terminal_returns_to_the_caller_whether_or_not_the_command_starts(self) -> None:
        # Contract (Process): CMD's group holds the terminal until CMD ends or fails to start. A caller
        # left in a background group cannot read the terminal, and ^C no longer reaches it.
        pid, master = pty.fork()
        if pid == 0:
            os.execve(sys.executable, [sys.executable, "-c", TERMINAL_OWNER, str(GPU_RUN), PREEXEC_FAILS], self.env)
        self.addCleanup(os.close, master)
        output = read_terminal(master, lambda text: text.count(b"case ") == 3)
        if output.count(b"case ") != 3:
            os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        cases = [line.strip() for line in output.decode(errors="replace").splitlines() if line.startswith("case ")]
        self.assertEqual(cases, ["case ran 0 True", "case missing 127 True", "case unprepared 126 True"])

    def test_a_terminal_stop_continues_the_command_with_the_terminal(self) -> None:
        # Contract (Process): no job control; ^Z leaves CMD running with the terminal instead of a
        # stopped CMD that the caller's shell cannot resume.
        pid, master = pty.fork()
        if pid == 0:
            os.execve(str(GPU_RUN), [str(GPU_RUN), "--", "sh", "-c", 'echo ready; read line; echo "got $line"'],
                      self.env)
        self.addCleanup(os.close, master)
        output = read_terminal(master, lambda text: b"ready" in text)
        os.write(master, b"\x1a")
        output += read_terminal(master, lambda text: b"no job control" in text)
        os.write(master, b"hello\n")
        output += read_terminal(master, lambda text: b"got hello" in text)
        if b"got hello" not in output:
            subprocess.run(["pkill", "-KILL", "-s", str(pid)], check=False)
        _, status = os.waitpid(pid, 0)
        self.assertIn(b"got hello", output)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)

    def test_started_file_holds_the_monotonic_time_the_command_started(self) -> None:
        started = self.work / "started"
        check = "import sys, time; sys.exit(0 if float(open(sys.argv[1]).read()) <= time.monotonic() else 5)"
        before = time.monotonic()
        done = self.gpu_run("--started", str(started), "--", sys.executable, "-c", check, str(started))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertGreaterEqual(float(started.read_text()), before)


class SetupTests(GpuRunCase):
    slots = 2

    def assert_refused(self, done: subprocess.CompletedProcess, marker: Path) -> None:
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertRegex(done.stderr, r"(?m)^gpu_run: |^usage: ")
        self.assertFalse(marker.exists(), "the command ran")

    def touch(self, marker: Path) -> list[str]:
        return ["--", "touch", str(marker)]

    def test_a_missing_lock_directory_exits_2_without_running_the_command(self) -> None:
        marker = self.work / "ran"
        self.assert_refused(self.gpu_run(*self.touch(marker), env=self.env | {
            "CUGEO_GPU_LOCK_DIR": str(self.work / "missing")}), marker)
        self.assert_refused(self.gpu_run(*self.touch(marker), env=self.env | {"CUGEO_GPU_LOCK_DIR": ""}), marker)
        self.assertEqual(self.gpu_run(*self.touch(marker)).returncode, 0)
        self.assertTrue(marker.exists())

    def test_without_the_variable_the_machine_wide_directory_is_created_mode_1777(self) -> None:
        module = load_gpu_run()
        self.assertEqual(module.DEFAULT_LOCK_DIR, Path("/var/tmp/cugeo-gpu-locks"))
        module.DEFAULT_LOCK_DIR = self.work / "machine"
        env = {key: value for key, value in os.environ.items() if key != "CUGEO_GPU_LOCK_DIR"}
        previous = os.umask(0o022)
        try:
            self.assertEqual(module.lock_directory(env), self.work / "machine")
        finally:
            os.umask(previous)
        self.assertEqual((self.work / "machine").stat().st_mode & 0o7777, 0o1777)

    def test_lock_files_are_shared_mode_0666_whatever_the_umask(self) -> None:
        done = subprocess.run([str(GPU_RUN), "--", "true"], env=self.env, capture_output=True, text=True,
                              timeout=DEADLINE, umask=0o077)
        self.assertEqual(done.returncode, 0, done.stderr)
        modes = {path.name: path.stat().st_mode & 0o777 for path in self.locks.iterdir()}
        self.assertEqual(modes, {name: 0o666 for name in ("slots.0", "intent.0", "window.0", "slot.0.0", "slot.0.1")})

    def test_a_lock_directory_replaced_while_a_job_waits_ends_it_with_2(self) -> None:
        for replace in ("directory", "slots"):
            with self.subTest(replace=replace):
                self.start(f"a{replace}", "--all")
                self.await_start(f"a{replace}")
                self.start(f"b{replace}")
                self.await_waiting(f"b{replace}")
                if replace == "directory":
                    self.locks.rename(self.work / "locks.old")
                    shutil.copytree(self.work / "locks.old", self.locks)
                else:
                    (self.locks / "slots.0").unlink()
                    (self.locks / "slots.0").write_text(f"{self.slots}\n")
                self.release(f"a{replace}")
                self.assertEqual(self.jobs[f"b{replace}"].wait(timeout=DEADLINE), 2)
                self.assertIn("replaced or removed", self.stderr(f"b{replace}"))
                self.assertFalse(self.started(f"b{replace}"))
                shutil.rmtree(self.locks)
                self.locks.mkdir()
                shutil.rmtree(self.work / "locks.old", ignore_errors=True)

    def test_a_lock_file_that_cannot_be_opened_read_write_exits_2(self) -> None:
        marker = self.work / "ran"
        self.assertEqual(self.gpu_run("--", "true").returncode, 0)
        (self.locks / "window.0").chmod(0o444)
        self.assert_refused(self.gpu_run(*self.touch(marker)), marker)
        fresh = self.work / "fresh"
        fresh.mkdir()
        fresh.chmod(0o555)
        self.addCleanup(fresh.chmod, 0o755)
        self.assert_refused(self.gpu_run(*self.touch(marker), env=self.env | {"CUGEO_GPU_LOCK_DIR": str(fresh)}),
                            marker)

    def test_the_first_wrapper_fixes_the_slot_count(self) -> None:
        marker = self.work / "ran"
        self.assertEqual(self.gpu_run("--", "true").returncode, 0)
        self.assertEqual((self.locks / "slots.0").read_text(), "2\n")
        self.assert_refused(self.gpu_run(*self.touch(marker), env=self.env | {"CUGEO_GPU_SLOTS": "3"}), marker)
        self.assert_refused(self.gpu_run("--slots", "3", *self.touch(marker)), marker)
        unset = dict(self.env)
        del unset["CUGEO_GPU_SLOTS"]
        [hold] = json.loads(self.gpu_run("--all", "--", "sh", "-c", 'echo "$CUGEO_GPU_HELD"', env=unset).stdout)
        self.assertEqual(hold["slots"], [0, 1])

    def test_slot_count_prints_the_slot_count_it_fixes(self) -> None:
        unset = dict(self.env)
        del unset["CUGEO_GPU_SLOTS"]
        for env, device, printed in ((self.env, "0", "2\n"), (unset, "0", "2\n"), (unset, "1", "4\n"),
                                     (self.env | {"CUGEO_GPU_SLOTS": "1"}, "2", "1\n")):
            with self.subTest(device=device, slots=env.get("CUGEO_GPU_SLOTS")):
                done = self.gpu_run("--slot-count", "--device", device, env=env)
                self.assertEqual((done.returncode, done.stdout), (0, printed), done.stderr)
                self.assertEqual((self.locks / f"slots.{device}").read_text(), printed)
        done = self.gpu_run("--slot-count", env=self.env | {"CUGEO_GPU_SLOTS": "3"})
        self.assertEqual((done.returncode, done.stdout), (2, ""), done.stderr)

    def test_usage_errors_exit_2(self) -> None:
        marker = self.work / "ran"
        for options in (["--quiet"], ["--exclusive", "--all"], ["--slots", "0"], ["--slots", "1", "--all"],
                        ["--device", "GPU-1"], ["--device", "-1"], ["--device", "1.0"],
                        ["--exclusive", "--priority", "train"], ["--timeout", "0"], ["--timeout", "x"],
                        ["--slot-count", "--all"], ["--slot-count", "--held"], ["--slot-count"]):
            with self.subTest(options=options):
                self.assert_refused(self.gpu_run(*options, *self.touch(marker)), marker)
        self.assertEqual(self.gpu_run().returncode, 2)


class NestingTests(GpuRunCase):
    slots = 2

    def nested(self, outer: list[str], inner: list[str]) -> subprocess.CompletedProcess:
        return self.gpu_run(*outer, "--", str(GPU_RUN), *inner, "--", "sh", "-c", "echo inner ran")

    def test_a_request_within_an_ancestor_hold_runs_without_taking_locks(self) -> None:
        for outer, inner in ((["--all"], []), (["--all"], ["--slots", "2"]), (["--all", "--priority", "train"], []),
                             (["--exclusive"], ["--all"]), (["--exclusive"], ["--exclusive"])):
            with self.subTest(outer=outer, inner=inner):
                done = self.nested(outer, inner)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(done.stdout, "inner ran\n")

    def test_a_request_beyond_an_ancestor_hold_exits_2(self) -> None:
        for outer, inner in ((["--slots", "1"], ["--slots", "2"]), (["--all"], ["--exclusive"]),
                             (["--slots", "1", "--priority", "train"], ["--exclusive"])):
            with self.subTest(outer=outer, inner=inner):
                done = self.nested(outer, inner)
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertNotIn("inner ran", done.stdout)

    def test_a_hold_named_by_a_wrapper_that_is_not_an_ancestor_counts_for_nothing(self) -> None:
        holder = self.start("a", "--all")
        self.await_start("a")
        borrowed = [{"pid": holder.pid, "start": start_time(holder.pid), "dir": str(self.locks), "device": "0",
                     "slots": [0, 1], "exclusive": False, "quiet": False}]
        self.start("b", env=self.env | {"CUGEO_GPU_HELD": json.dumps(borrowed)})
        self.await_waiting("b")
        self.release("a")
        self.await_start("b")

    def test_held_reports_whether_an_ancestor_holds_the_request(self) -> None:
        self.assertEqual(self.gpu_run("--held", "--all").returncode, 1)
        self.assertEqual(self.gpu_run("--all", "--", str(GPU_RUN), "--held", "--all").returncode, 0)
        self.assertEqual(self.gpu_run("--slots", "1", "--", str(GPU_RUN), "--held", "--all").returncode, 1)
        other = self.work / "other"
        other.mkdir()
        self.assertEqual(self.gpu_run("--all", "--", "env", f"CUGEO_GPU_LOCK_DIR={other}", str(GPU_RUN), "--held",
                                      "--all").returncode, 1)

    def test_a_hold_whose_ancestor_holds_no_lock_counts_for_nothing(self) -> None:
        self.start("a", "--exclusive")
        self.await_start("a")
        for forged in ({"exclusive": True, "slots": []}, {"exclusive": False, "slots": [0, 1]}):
            with self.subTest(forged=forged):
                entry = {"pid": os.getpid(), "start": start_time(os.getpid()), "dir": str(self.locks), "device": "0",
                         "quiet": False} | forged
                done = self.gpu_run("--held", "--all", env=self.env | {"CUGEO_GPU_HELD": json.dumps([entry])})
                self.assertEqual(done.returncode, 1, done.stderr)
        self.release("a")

    def test_a_hold_recorded_in_lock_files_nobody_locks_counts_for_nothing(self) -> None:
        self.assertEqual(self.gpu_run("--", "true").returncode, 0)
        pid, start = os.getpid(), start_time(os.getpid())
        for index in (0, 1):
            (self.locks / f"slot.0.{index}").write_text(f"pid {pid} start {start} job: forged\n")
        entry = {"pid": pid, "start": start, "dir": str(self.locks), "device": "0", "slots": [0, 1],
                 "exclusive": False, "quiet": False}
        done = self.gpu_run("--held", "--all", env=self.env | {"CUGEO_GPU_HELD": json.dumps([entry])})
        self.assertEqual(done.returncode, 1, done.stderr)

    def test_a_hold_whose_start_time_differs_counts_for_nothing(self) -> None:
        bump = ("import json, os, subprocess, sys; held = json.loads(os.environ['CUGEO_GPU_HELD']); "
                "held[-1]['start'] += 1; os.environ['CUGEO_GPU_HELD'] = json.dumps(held); "
                f"sys.exit(subprocess.run([{str(GPU_RUN)!r}, '--held', '--all']).returncode)")
        self.assertEqual(self.gpu_run("--all", "--", sys.executable, "-c", bump.replace("+= 1", "+= 0")).returncode, 0)
        self.assertEqual(self.gpu_run("--all", "--", sys.executable, "-c", bump).returncode, 1)

    def test_a_held_lock_recording_an_ancestor_under_another_start_time_counts_for_nothing(self) -> None:
        # A record and entry that agree, in a lock someone holds, name this process with a start time
        # it did not start at, as they would a dead wrapper whose PID this process reuses.
        self.start("a", "--exclusive")
        self.await_start("a")
        pid, start = os.getpid(), start_time(os.getpid()) + 1
        window = os.open(self.locks / "window.0", os.O_WRONLY)
        try:
            os.ftruncate(window, 0)
            os.pwrite(window, f"pid {pid} start {start} exclusive: planted\n".encode(), 0)
        finally:
            os.close(window)
        entry = {"pid": pid, "start": start, "dir": str(self.locks), "device": "0", "slots": [],
                 "exclusive": True, "quiet": False}
        done = self.gpu_run("--held", "--exclusive", env=self.env | {"CUGEO_GPU_HELD": json.dumps([entry])})
        self.assertEqual(done.returncode, 1, done.stderr)
        self.release("a")

    def test_an_entry_names_its_locks_only_and_its_role_comes_from_their_records(self) -> None:
        # Running wrappers of an earlier gpu_run write and read entries of these keys only, so a train's
        # entry from one of them escalates, and a "train" key on a job's entry does not make it one.
        [hold] = json.loads(self.gpu_run("--slots", "1", "--priority", "train", "--", "sh", "-c",
                                         'echo "$CUGEO_GPU_HELD"').stdout)
        self.assertEqual(set(hold), {"pid", "start", "dir", "device", "slots", "exclusive", "quiet"})
        add_train_key = ("import json, os; print(json.dumps([dict(entry, train=os.environ['TRAIN'] == 'true') "
                         "for entry in json.loads(os.environ['CUGEO_GPU_HELD'])]))")
        rewrite = f'CUGEO_GPU_HELD=$("{sys.executable}" -c "$ADD_TRAIN_KEY") "$GPU_RUN" --all -- echo escalated'
        for priority, train, status in ((["--priority", "train"], "false", 0), ([], "true", 2)):
            with self.subTest(priority=priority, train=train):
                done = self.gpu_run("--slots", "1", *priority, "--", "sh", "-c", rewrite,
                                    env=self.env | {"GPU_RUN": str(GPU_RUN), "ADD_TRAIN_KEY": add_train_key,
                                                    "TRAIN": train})
                self.assertEqual(done.returncode, status, done.stderr)
                self.assertEqual(done.stdout, "escalated\n" if status == 0 else "")

    def test_a_malformed_held_variable_exits_2(self) -> None:
        marker = self.work / "ran"
        done = self.gpu_run("--", "touch", str(marker), env=self.env | {"CUGEO_GPU_HELD": "[{\"pid\": 1}]"})
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertFalse(marker.exists())


class QuietTests(GpuRunCase):
    slots = 2

    def apps(self, *pids: int) -> None:
        (self.work / "apps").write_text("".join(f"{pid}\n" for pid in pids))

    def quiet_command(self, script: str, *, apps: tuple[int, ...] = ()) -> subprocess.Popen:
        self.apps(*apps)
        stderr = (self.work / "stderr.q").open("w")
        self.addCleanup(stderr.close)
        wrapper = subprocess.Popen([sys.executable, "-c", OBSERVED_COMPUTE, str(GPU_RUN),
                                    "--exclusive", "--quiet", "--", "sh", "-c",
                                    script],
                                   env=self.env, stderr=stderr)
        self.jobs["q"] = wrapper
        return wrapper

    def verify_compute(self, name: str) -> int:
        self.await_start(name)
        pid = self.pid(name)
        self.apps(pid)
        live = self.work / f"sample.{pid}.live"
        eventually(live.exists, "a quiet sample of the live descendant")
        self.assertEqual(json.loads(live.read_text()), [])
        return pid

    def change_identity(self, wrapper: subprocess.Popen, pid: int, replacement: str) -> None:
        wrapper.send_signal(signal.SIGSTOP)
        try:
            eventually(lambda: self.stopped(wrapper.pid), "the quiet wrapper to stop")
            (self.work / f"stat.{pid}").write_text(replacement)
            (self.work / f"sample.{pid}.live").unlink()
        finally:
            wrapper.send_signal(signal.SIGCONT)

    def assert_foreign_sample(self, pid: int) -> None:
        sample = self.work / f"sample.{pid}.live"
        eventually(sample.exists, "a quiet sample of the changed process identity")
        self.assertEqual(json.loads(sample.read_text()), [pid])

    def test_quiet_accepts_a_verified_descendant_reaped_during_nvml_lag(self) -> None:
        self.quiet_command('"$WORK/job" worker; exec "$WORK/job" q')
        try:
            pid = self.verify_compute("worker")
        finally:
            (self.work / "release.worker").touch()
        self.await_start("q")
        self.assertFalse(Path(f"/proc/{pid}").exists(), "the command must reap its descendant")
        gone = self.work / f"sample.{pid}.gone"
        eventually(gone.exists, "a quiet sample of the completed descendant still listed by NVML")
        self.assertEqual(json.loads(gone.read_text()), [], self.stderr("q"))
        self.assertEqual(self.release("q"), 0, self.stderr("q"))

    def test_quiet_rejects_an_unseen_missing_pid(self) -> None:
        child = subprocess.Popen(["true"])
        self.assertEqual(child.wait(timeout=DEADLINE), 0)
        self.assertFalse(Path(f"/proc/{child.pid}").exists())
        self.apps(child.pid)
        self.start("preflight", "--exclusive", "--quiet")
        self.await_waiting("preflight")
        self.apps()
        self.await_start("preflight")
        self.assertEqual(self.release("preflight"), 0)
        wrapper = self.quiet_command('exec "$WORK/job" q')
        self.await_start("q")
        self.apps(child.pid)
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86, self.stderr("q"))

    def test_quiet_accepts_esrch_for_a_verified_reaped_descendant(self) -> None:
        wrapper = self.quiet_command('"$WORK/job" worker; exec "$WORK/job" q')
        try:
            pid = self.verify_compute("worker")
            wrapper.send_signal(signal.SIGSTOP)
            eventually(lambda: self.stopped(wrapper.pid), "the quiet wrapper to stop")
            (self.work / f"stat.{pid}").write_text("reaped")
            (self.work / "release.worker").touch()
            self.await_start("q")
            self.assertFalse(Path(f"/proc/{pid}").exists())
        finally:
            (self.work / "release.worker").touch()
            wrapper.send_signal(signal.SIGCONT)
        gone = self.work / f"sample.{pid}.gone"
        eventually(lambda: gone.exists() or wrapper.poll() is not None,
                   "a quiet sample after ESRCH or the wrapper to exit")
        self.assertIsNone(wrapper.poll(), self.stderr("q"))
        self.assertEqual(json.loads(gone.read_text()), [])
        self.assertEqual(self.release("q"), 0, self.stderr("q"))

    def test_quiet_waits_for_listed_pids_with_unavailable_identities_before_launch(self) -> None:
        pid = os.getpid()
        for replacement in ("reaped", "denied", "malformed", "123 (job) S 1"):
            with self.subTest(replacement=replacement):
                identity = self.work / f"stat.{pid}"
                identity.write_text(replacement)
                wrapper = self.quiet_command('exec "$WORK/job" q', apps=(pid,))
                eventually(lambda: "waiting" in self.stderr("q") or wrapper.poll() is not None,
                           "quiet admission to wait or exit")
                self.assertIsNone(wrapper.poll(), self.stderr("q"))
                self.assertFalse(self.started("q"), "CMD started while an unverified PID was listed")
                self.assertIn(str(pid), self.stderr("q"))
                self.apps()
                self.await_start("q")
                self.assertEqual(self.release("q"), 0, self.stderr("q"))
                identity.unlink()
                (self.work / "release.q").unlink()
                (self.work / "events").unlink()

    def test_quiet_accepts_a_verified_descendant_reaped_during_identity_check(self) -> None:
        wrapper = self.quiet_command('"$WORK/job" worker; exec "$WORK/job" q')
        try:
            pid = self.verify_compute("worker")
            self.change_identity(wrapper, pid, "pause-after-read")
            eventually(lambda: (self.work / "identity-read").exists() and self.stopped(wrapper.pid),
                       "the quiet wrapper to stop after reading the live identity")
            (self.work / "release.worker").touch()
            self.await_start("q")
            self.assertFalse(Path(f"/proc/{pid}").exists())
        finally:
            (self.work / "release.worker").touch()
            wrapper.send_signal(signal.SIGCONT)
        gone = self.work / f"sample.{pid}.gone"
        eventually(gone.exists, "the quiet sample whose descendant exited during its identity check")
        self.assertEqual(json.loads(gone.read_text()), [], self.stderr("q"))
        self.assertEqual(self.release("q"), 0, self.stderr("q"))

    def test_quiet_forgets_a_verified_pid_once_nvml_drops_it(self) -> None:
        wrapper = self.quiet_command('"$WORK/job" worker; exec "$WORK/job" q')
        try:
            pid = self.verify_compute("worker")
            empty = self.work / "sample.empty"
            empty.unlink(missing_ok=True)
            self.apps()
            eventually(empty.exists, "a quiet sample after NVML drops the descendant")
        finally:
            (self.work / "release.worker").touch()
        self.await_start("q")
        self.assertFalse(Path(f"/proc/{pid}").exists())
        self.apps(pid)
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86, self.stderr("q"))

    def test_quiet_rejects_reuse_of_a_verified_pid(self) -> None:
        wrapper = self.quiet_command('exec "$WORK/job" q')
        pid = self.verify_compute("q")
        stat = Path(f"/proc/{pid}/stat").read_text()
        command, fields = stat.rsplit(")", 1)
        fields = fields.split()
        fields[19] = str(int(fields[19]) + 1)
        self.change_identity(wrapper, pid, command + ") " + " ".join(fields))
        self.assert_foreign_sample(pid)
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86, self.stderr("q"))

    def test_quiet_rejects_unreadable_or_malformed_verified_identities(self) -> None:
        for replacement in ("denied", "malformed", "123 (job) S 1"):
            with self.subTest(replacement=replacement):
                wrapper = self.quiet_command('exec "$WORK/job" q')
                pid = self.verify_compute("q")
                (self.work / f"stat.{pid}").write_text(replacement)
                self.assertEqual(wrapper.wait(timeout=DEADLINE), 86, self.stderr("q"))
                (self.work / "pid.q").unlink()
                (self.work / "events").unlink()

    def test_quiet_rejects_start_identity_changing_during_ancestry_verification(self) -> None:
        wrapper = self.quiet_command('exec "$WORK/job" q')
        pid = self.verify_compute("q")
        self.change_identity(wrapper, pid, "reuse-in-flight")
        self.assert_foreign_sample(pid)
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86, self.stderr("q"))

    def test_quiet_rejects_ambiguous_ancestry_of_a_verified_live_pid(self) -> None:
        wrapper = self.quiet_command('"$WORK/job" q; :')
        pid = self.verify_compute("q")
        parent = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1]
        (self.work / f"stat.{parent}").write_text("missing")
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86, self.stderr("q"))

    def test_quiet_rejects_a_verified_descendant_reparented_while_alive(self) -> None:
        wrapper = self.quiet_command(
            'sh -c \'"$WORK/job" worker & "$WORK/job" parent\' & '
            '"$WORK/job" q; wait')
        try:
            pid = self.verify_compute("worker")
            self.await_start("parent")
            wrapper.send_signal(signal.SIGSTOP)
            try:
                previous_parent = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1]
                (self.work / "release.parent").touch()
                eventually(lambda: Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1] != previous_parent,
                           "the live descendant to be reparented")
                self.assertFalse(process_gone(pid))
            finally:
                wrapper.send_signal(signal.SIGCONT)
            self.assertEqual(wrapper.wait(timeout=DEADLINE), 86, self.stderr("q"))
            self.assertTrue(process_gone(pid))
        finally:
            (self.work / "release.parent").touch()
            (self.work / "release.worker").touch()

    def test_quiet_waits_while_a_foreign_process_is_listed(self) -> None:
        self.apps(os.getpid())
        self.start("q", "--exclusive", "--quiet")
        self.await_waiting("q")
        self.assertIn(str(os.getpid()), self.stderr("q"))
        self.apps()
        self.await_start("q")
        self.assertEqual(self.release("q"), 0)

    def test_the_driver_line_for_no_processes_reads_as_none(self) -> None:
        (self.work / "apps").write_text("No running processes found\n")
        marker = self.work / "ran"
        done = self.gpu_run("--exclusive", "--quiet", "--", "touch", str(marker))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(marker.exists())

    def test_quiet_waits_while_the_gpu_is_busy(self) -> None:
        self.apps()
        (self.work / "util").write_text("40\n")
        self.start("q", "--exclusive", "--quiet")
        self.await_waiting("q")
        (self.work / "util").write_text("5\n")
        self.await_start("q")
        self.assertEqual(self.release("q"), 0)

    def test_a_reading_that_is_not_all_pids_or_one_percentage_fails_the_query(self) -> None:
        marker = self.work / "ran"
        for apps, util in (("0\n[N/A]\n", "0\n"), ("[N/A]\n", "0\n"), ("", "[N/A]\n"), ("", "0\n[N/A]\n"),
                           ("", ""), ("No running processes found\n123\n", "0\n"), ("no running processes\n", "0\n"),
                           ("No running processes found.\n", "0\n")):
            with self.subTest(apps=apps, util=util):
                (self.work / "apps").write_text(apps)
                (self.work / "util").write_text(util)
                done = self.gpu_run("--exclusive", "--quiet", "--", "touch", str(marker))
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertFalse(marker.exists())
        (self.work / "util").write_text("0\n")
        self.apps()
        wrapper = self.start("q", "--exclusive", "--quiet")
        self.await_start("q")
        (self.work / "apps").write_text(f"{self.pid('q')}\n[N/A]\n")
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86)

    def test_quiet_ends_the_run_with_86_when_a_foreign_process_appears(self) -> None:
        self.apps()
        script = (f'(trap "" TERM; exec "{self.work / "job"}" stubborn) >/dev/null 2>&1 & '
                  f'exec "{self.work / "job"}" q')
        wrapper = subprocess.Popen([str(GPU_RUN), "--exclusive", "--quiet", "--", "sh", "-c", script], env=self.env,
                                   stderr=subprocess.DEVNULL)
        self.jobs["q"] = wrapper
        self.await_start("q")
        self.await_start("stubborn")
        self.apps(self.pid("q"), os.getpid())
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86)
        self.assertNotIn("end q", self.events())
        self.assertTrue(process_gone(self.pid("q")))
        self.assertTrue(process_gone(self.pid("stubborn")))

    def test_quiet_counts_the_command_and_its_descendants_as_its_own(self) -> None:
        self.apps()
        self.start("q", "--exclusive", "--quiet")
        self.await_start("q")
        self.apps(self.pid("q"))
        calls = self.work / "smi-calls"
        seen = len(calls.read_text().splitlines())
        eventually(lambda: len(calls.read_text().splitlines()) >= seen + 3, "three samples listing the command")
        self.assertEqual(self.release("q"), 0)

    def test_a_failed_query_exits_2_before_the_command_and_86_during_it(self) -> None:
        marker = self.work / "ran"
        (self.work / "smi-fails").touch()
        done = self.gpu_run("--exclusive", "--quiet", "--", "touch", str(marker))
        self.assertEqual(done.returncode, 2, done.stderr)
        self.assertFalse(marker.exists())
        (self.work / "smi-fails").unlink()
        wrapper = self.start("q", "--exclusive", "--quiet")
        self.await_start("q")
        (self.work / "smi-fails").touch()
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86)

    def test_a_quiet_run_inside_an_exclusive_window_still_watches(self) -> None:
        self.apps()
        inner = f'{GPU_RUN} --exclusive --quiet -- "$WORK/job" q'
        wrapper = subprocess.Popen([str(GPU_RUN), "--exclusive", "--", "sh", "-c", inner], env=self.env,
                                   stderr=subprocess.DEVNULL)
        self.jobs["q"] = wrapper
        self.await_start("q")
        self.apps(os.getpid())
        self.assertEqual(wrapper.wait(timeout=DEADLINE), 86)


if __name__ == "__main__":
    unittest.main()
