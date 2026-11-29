#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Run one step of a gate job inside its library's pinned CI image (tools/ci_image.py), and each capped suite of a
step in its own sibling container.

ready(definition, env): the image reference of the host's platform from the pin (ci_image.pinned, which fails closed
on a stale pin), pulled when the host lacks it, whose labels must name the library and the pin's input digest.

command(ref, argv, env, ...): the `docker run` command that runs `argv` in `ref`:
- with no network (`--network none`), unless the caller names another network: a step that tries to fetch from any
  host fails, and so does its job;
- as this process's user and groups, so what it writes is the runner's and the Docker socket, when mounted, is
  usable; on this process's CPU set; capped at `memory` without swap when given, else at the memory limit of this
  process's cgroup when it sets one; with the host's IPC namespace, an init process and no core size limit (a
  crashed process leaves the core that run_compute_sanitizer.sh prints a backtrace from);
- with each of `mounts` (host path, read-only) at the same path inside, so the paths a step writes into the run, its
  build trees included, read the same from the host and from the run's later steps;
- with the GPU access `access` (ACCESS), which sets the container's NVIDIA_VISIBLE_DEVICES and
  NVIDIA_DRIVER_CAPABILITIES over the image's own: NO_GPU, none, with NVIDIA_VISIBLE_DEVICES `void` so that a
  Docker whose default runtime is NVIDIA's adds nothing either; DRIVER, the host's CUDA driver libraries and no device, through the
  `nvidia` runtime with NVIDIA_VISIBLE_DEVICES `none` and NVIDIA_DRIVER_CAPABILITIES `compute,utility`; GPUS, every
  GPU (`--gpus all`), which the job's CUDA_VISIBLE_DEVICES then narrows as on the host;
- with the job's environment less what names the host's own installation (PATH, HOME, the CUDA toolkit, the uv,
  conda, Rust, Python and locale settings, among others in HOST_NAMES and HOST_PREFIXES) and less every credential (a name holding one of
  CREDENTIALS), which the image sets or does not need, plus `settings`; `variables`, when given, names the
  variables passed instead; a name beginning NVIDIA_ is never passed;
- in `workdir`, named `name` and labelled `labels` (container_name, labels), removed when it ends;
- through the image's `cugeo-ci-step`, which every image puts on PATH and which runs its arguments as the step.
The step's standard input is /dev/null. The container reads its own standard input, which the caller keeps open
(Popen stdin=PIPE) and never writes: when the caller or the docker client dies, the input ends and every process of
the step is sent SIGTERM, then SIGKILL 10 s later, so a cancelled job leaves no step running. The exit status is the
step's, or Docker's 125 to 127 when the container could not run it.

refusal(ref, access): what the host's Docker says when it does not give a container of `ref` the GPU access `access`,
DRIVER or GPUS. A container of `ref` running `true` with that access and no network is started: when it runs, None;
when it does not but the same container with no GPU access runs, the request alone being what Docker refused (for
DRIVER no `nvidia` runtime, for GPUS no GPU device driver: no NVIDIA container toolkit, or no GPU), Docker's standard
error of the refused run, its first REFUSAL_LINES non-blank lines stripped and joined by "; ", with the count of
those left out; when neither runs, RuntimeError naming both statuses.

Names and labels. A step container is named cugeo-ci-<pipeline>-<job>-step-<random> and a sibling
cugeo-ci-<pipeline>-<job>-cap-<random>, from CUGEO_CI_PIPELINE and CUGEO_CI_JOB ("local" when unset). Each carries
the labels PIPELINE_LABEL, JOB_LABEL, ROLE_LABEL ("step" or "cap") and STEP_LABEL (the name of the step it belongs
to), which every removal below matches exactly; none matches by name or prefix.

`sibling --memory SIZE -- COMMAND...`, run inside a step (tools/run_all_suites.sh runs each capped suite through it):
runs COMMAND in a sibling container of the step, started by the host's Docker daemon through the step's socket and
capped at SIZE (Docker's `--memory` and `--memory-swap`, so without swap; tools/memory_cap.py then names the container
the cap's owner). The step is the container STEP_VARIABLE names, which the host sets on every step; the sibling takes
from `docker inspect` of it its image, by ID (a digest, never a tag), its bind mounts, its GPU access (access_of:
the one access whose ACCESS request, over the image's NVIDIA_ variables, gives exactly the step's NVIDIA_ variables,
device requests and runtime) and its network, and from this process its user, groups, CPU set, working directory and environment (less
HOSTNAME). Its standard output and error are this process's, and its exit status is COMMAND's, or Docker's 125 to 127
when the sibling could not run it; the files COMMAND writes under the mounts are on the host. SIGTERM, SIGINT and
SIGHUP are passed to the sibling, and the sibling is removed when this process ends; when this process is killed, its
sibling's standard input ends (above). With no STEP_VARIABLE, or a step whose mounts, devices or GPU access a
sibling cannot repeat exactly, it exits 2 and starts none.

GPU admission of a sibling, with `--gpu-run GPU_RUN`: gpu_run counts a wrapper above it only when that wrapper is its
ancestor in /proc, which no process of a step is to a process of its sibling, in its own PID namespace. So when this
process runs under an admission, CUGEO_GPU_HELD set and `GPU_RUN --held` exiting 0 (an ancestor holds a slot of
device 0), the sibling inherits it: its CUGEO_GPU_LOCK_DIR is SIBLING_LOCKS, an empty tmpfs of its own, with
CUGEO_GPU_SLOTS 1 and no CUGEO_GPU_HELD, so each gpu_run in it takes that one slot, one run at a time, inside the
step's admission, which this process holds for as long as the sibling lives. Under it, a request beyond one slot is
refused as gpu_run refuses it on a device of one slot, and `--exclusive` holds the sibling's slot, not the device:
the capped suites take one slot per run. `GPU_RUN --held` exiting 1 (no admission above) leaves the sibling's GPU
settings the step's, and any other status exits 2 and starts no sibling.

`cleanup --pipeline P --job J` (each gate job's after_script) removes every container of job J of pipeline P, steps
and siblings. sweep(env), at the start of each step, removes each sibling of this pipeline whose step container no
longer exists, so a sibling a hard-killed job left behind ends with the next step of its pipeline; it leaves every
other pipeline's containers alone, and does nothing without CUGEO_CI_PIPELINE.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

import ci_image
from ci_image import Definition
from ci_image_build import verify
from ci_image_registry import DOCKER, Registry

HOST_NAMES = frozenset({
    "PATH", "HOME", "USER_HOME", "SHELL", "PWD", "OLDPWD", "TMPDIR", "TMP", "TEMP", "HOSTNAME", "LANG", "LANGUAGE",
    "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "VIRTUAL_ENV", "CARGO_HOME",
    "CARGO_TARGET_DIR", "CUDACXX", "CUDAHOSTCXX", "CUDA_HOME", "CUDA_PATH", "CMAKE_PREFIX_PATH", "CCACHE_DIR",
    "DISPLAY", "MAIL", "TERM",
})
HOST_PREFIXES = ("UV_", "CONDA", "MAMBA_", "RUSTUP_", "XDG_", "SSH_", "DBUS_", "GIT_", "NVIDIA_", "DOCKER_", "LC_")
CREDENTIALS = ("TOKEN", "PASSWORD", "SECRET", "JWT", "PRIVATE", "CI_SERVER_TLS")
PIPELINE_LABEL = "org.cugeo.ci-pipeline"
JOB_LABEL = "org.cugeo.ci-job"
ROLE_LABEL = "org.cugeo.ci-role"
STEP_LABEL = "org.cugeo.ci-step"
STEP_VARIABLE = "CUGEO_CI_STEP"
GPU_HELD = "CUGEO_GPU_HELD"
GPU_LOCK_DIR = "CUGEO_GPU_LOCK_DIR"
GPU_SLOTS = "CUGEO_GPU_SLOTS"
NO_GPU, DRIVER, GPUS = "none", "driver", "gpus"
ACCESS = {NO_GPU: ["-e", "NVIDIA_VISIBLE_DEVICES=void"],
          DRIVER: ["--runtime", "nvidia", "-e", "NVIDIA_VISIBLE_DEVICES=none",
                   "-e", "NVIDIA_DRIVER_CAPABILITIES=compute,utility"],
          GPUS: ["--gpus", "all"]}
EVERY_GPU = {"Driver": "", "Count": -1, "DeviceIDs": None, "Capabilities": [["gpu"]], "Options": {}}
SIBLING_LOCKS = "/run/cugeo-gpu-locks"
REFUSAL_LINES = 5
FORWARDED = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
REMOVAL_SECONDS = 60
# A shell without job control gives an asynchronous list /dev/null as its standard input, so the watcher reads the
# container's through descriptor 3, which the step does not inherit.
WATCH = ('exec 3<&0; cugeo-ci-step "$@" </dev/null 3<&- & child=$!; '
         '{ cat <&3 >/dev/null; kill -TERM -1 2>/dev/null; sleep 10; kill -KILL -1 2>/dev/null; } & '
         'wait "$child"')


def ready(definition: Definition, env: Mapping[str, str]) -> str:
    """The pinned image of the host's platform, present and labelled for its inputs (module docstring)."""
    ref, inputs = ci_image.pinned(definition, env.get("CI_REGISTRY_IMAGE", ""))
    with Registry(env) as registry:
        if not registry.present(ref):
            registry.pull(ref)
        verify(registry, ref, definition, inputs)
    return ref


def passed(env: Mapping[str, str]) -> list[str]:
    """The names of `env` a step in an image receives (module docstring)."""
    return sorted(name for name in env
                  if name not in HOST_NAMES and not name.startswith(HOST_PREFIXES)
                  and not any(word in name.upper() for word in CREDENTIALS))


def cpu_set() -> str:
    """This process's CPU affinity as a cpuset list, such as 0-11,24."""
    cpus = sorted(os.sched_getaffinity(0))
    ranges, start = [], cpus[0]
    for previous, cpu in zip(cpus, cpus[1:] + [None]):
        if cpu != previous + 1:
            ranges.append(f"{start}-{previous}" if previous != start else str(start))
            start = cpu
    return ",".join(ranges)


def memory_limit() -> str | None:
    """The memory.max of this process's cgroup (v2) in bytes, or None when it sets none or cannot be read."""
    try:
        line = next(part for part in Path("/proc/self/cgroup").read_text().splitlines() if part.startswith("0::"))
        value = (Path("/sys/fs/cgroup") / line[3:].lstrip("/") / "memory.max").read_text().strip()
    except (OSError, StopIteration):  # fail-open-ok: a host without a readable cgroup v2 limit has none to pass on
        return None
    return value if value.isdigit() else None


def container_name(env: Mapping[str, str], role: str) -> str:
    """A new container name of `role` ("step" or "cap") for the job `env` names (module docstring)."""
    return f"cugeo-ci-{env.get('CUGEO_CI_PIPELINE') or 'local'}-{env.get('CUGEO_CI_JOB') or 'local'}-{role}-" \
           f"{uuid.uuid4().hex[:8]}"


def labels(env: Mapping[str, str], role: str, step: str) -> dict[str, str]:
    """The labels of a container of `role` belonging to the step container `step` (module docstring)."""
    return {PIPELINE_LABEL: env.get("CUGEO_CI_PIPELINE") or "local", JOB_LABEL: env.get("CUGEO_CI_JOB") or "local",
            ROLE_LABEL: role, STEP_LABEL: step}


def command(ref: str, argv: Sequence[str | os.PathLike], env: Mapping[str, str], *, workdir: Path, name: str,
            labelled: Mapping[str, str], mounts: Sequence[tuple[Path, bool]] = (), access: str = NO_GPU,
            network: str = "none", settings: Mapping[str, str] | None = None,
            memory: str | None = None, variables: Sequence[str] | None = None,
            tmpfs: Sequence[str] = ()) -> list[str]:
    """The `docker run` command running `argv` in `ref` (module docstring)."""
    docker = [DOCKER, "run", "--rm", "-i", "--init", "--name", name, "--network", network, "--ipc", "host",
              "--ulimit", "core=-1", "--user", f"{os.getuid()}:{os.getgid()}", "--cpuset-cpus", cpu_set()]
    for key, value in sorted(labelled.items()):
        docker += ["--label", f"{key}={value}"]
    for group in sorted(set(os.getgroups()) - {os.getgid()}):
        docker += ["--group-add", str(group)]
    limit = memory or memory_limit()
    if limit:
        docker += ["--memory", limit]
    if memory:
        docker += ["--memory-swap", memory]
    docker += ACCESS[access]
    for path, read_only in mounts:
        docker += ["--mount", f"type=bind,source={path},target={path}{',readonly' if read_only else ''}"]
    for path in tmpfs:
        docker += ["--tmpfs", f"{path}:mode=1777"]
    names = [name for name in (passed(env) if variables is None else variables) if not name.startswith("NVIDIA_")]
    for variable in sorted(set(names)):
        docker += ["-e", variable]
    for variable, value in sorted((settings or {}).items()):
        docker += ["-e", f"{variable}={value}"]
    return [*docker, "-w", str(workdir), ref, "sh", "-c", WATCH, "cugeo-ci-step", *(str(part) for part in argv)]


def refusal(ref: str, access: str) -> str | None:
    """None when the host's Docker gives a container of `ref` the GPU access `access`, else what Docker said when it
    refused it (module docstring)."""
    probe = [DOCKER, "run", "--rm", "--network", "none"]
    asked = subprocess.run([*probe, *ACCESS[access], ref, "true"], capture_output=True, text=True, check=False)
    if asked.returncode == 0:
        return None
    without = subprocess.run([*probe, *ACCESS[NO_GPU], ref, "true"], capture_output=True, text=True, check=False)
    if without.returncode == 0:
        lines = [line.strip() for line in asked.stderr.splitlines() if line.strip()]
        said = "; ".join(lines[:REFUSAL_LINES]) or "no error output"
        return said + (f" ({len(lines) - REFUSAL_LINES} more lines)" if len(lines) > REFUSAL_LINES else "")
    raise RuntimeError(f"docker run {ref} true exited {asked.returncode} with {' '.join(ACCESS[access])} and "
                       f"{without.returncode} without it: {without.stderr.strip()}")


class Refused(Exception):
    """A sibling that cannot repeat its step's image, mounts or GPU access; none is started."""


def docker_lines(*args: str, timeout: float | None = None) -> list[str]:
    """Non-empty output lines of `docker ARGS`, optionally bounded by timeout; RuntimeError on failure."""
    options = {} if timeout is None else {"timeout": timeout}
    done = subprocess.run([DOCKER, *args], capture_output=True, text=True, check=False, **options)
    if done.returncode:
        raise RuntimeError(f"docker {' '.join(args)} failed ({done.returncode}): {done.stderr.strip()}")
    return [line for line in done.stdout.splitlines() if line.strip()]


class StepMetadata:
    """Read-only identity and host PID ancestry of this exact label-verified CI step.

    One projected inspection exposes only image/labels/init PID; processes() lists only that step.
    Calls execute here through docker_lines with a five-second default timeout. bound(inspect|top)
    may count/refuse a query and return a stricter positive timeout, never argv or an executor.
    Query output/intervals or failures are flushed as JSON records. Missing, malformed or conflicting
    identity raises ValueError; query failures propagate. No inventory, execution or GPU-policy API.
    """
    def __init__(self, env: Mapping[str, str], bound=None):
        self.bound = bound
        self.name = env.get(STEP_VARIABLE, "")
        match = re.fullmatch(r"cugeo-ci-([0-9]+)-([0-9]+)-step-[0-9a-f]+", self.name)
        if not match or match.groups() != (env.get("CUGEO_CI_PIPELINE"), env.get("CUGEO_CI_JOB")):
            raise ValueError("missing canonical own CI step name")
        expected = {PIPELINE_LABEL: env["CUGEO_CI_PIPELINE"], JOB_LABEL: env["CUGEO_CI_JOB"], ROLE_LABEL: "step"}
        labels = ",".join(json.dumps(key) + ':{{json (index .Config.Labels ' + json.dumps(key) + ')}}'
                          for key in expected)
        projection = ('[{"Image":{{json .Image}},"Config":{"Image":{{json .Config.Image}},"Labels":{' +
                      labels + '}},"State":{"Pid":{{json .State.Pid}}}}]')
        text = self._read("inspect", "--type", "container", "--format", projection, self.name)
        try:
            facts, = json.loads(text)
            config, pid = facts["Config"], facts["State"]["Pid"]
            image, image_ref = facts["Image"], config["Image"]
            if (any(config["Labels"].get(key) != value for key, value in expected.items()) or
                    type(pid) is not int or pid <= 0 or not isinstance(image, str) or
                    not image.startswith("sha256:") or not isinstance(image_ref, str) or not image_ref):
                raise ValueError("CI step metadata identity differs")
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ValueError("missing, malformed or conflicting own CI step metadata") from None
        self.facts = dict(name=self.name, image=image, image_ref=image_ref, labels=expected, host_init_pid=pid)

    def _read(self, kind, *args):
        timeout = self.bound(kind) if self.bound is not None else 5
        if not 0 < timeout <= 5:
            raise ValueError("own-step metadata timeout must be positive and at most five seconds")
        begin = time.monotonic()
        try:
            output = "\n".join(docker_lines(kind, *args, timeout=timeout))
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            print(json.dumps(dict(event="container_query_failure", kind=kind, begin_s=begin,
                                  end_s=time.monotonic(), reason=str(error))), flush=True)
            raise
        print(json.dumps(dict(event="container_query", kind=kind, begin_s=begin,
                              end_s=time.monotonic(), stdout=output)), flush=True)
        return output

    def processes(self):
        """Nonempty host PID -> (parent PID, argv) table, containing the verified init PID."""
        lines = self._read("top", self.name, "-eo", "pid,ppid,args").splitlines()
        if not lines or lines[0].split() != ["PID", "PPID", "COMMAND"]:
            raise ValueError("unrecognized own-container process listing")
        rows = {}
        for line in lines[1:]:
            pid, parent, command = line.split(None, 2)
            pid, parent = int(pid), int(parent)
            if pid <= 0 or parent < 0 or pid in rows:
                raise ValueError("invalid own-container PID ancestry")
            rows[pid] = (parent, command.split())
        if self.facts["host_init_pid"] not in rows:
            raise ValueError("process listing does not contain its host init PID")
        return rows


def step_facts(step: str) -> dict:
    """The image ID, bind mounts, GPU access and network of the step container `step`, from `docker inspect`; Refused
    when a sibling cannot repeat them."""
    try:
        [facts] = json.loads("\n".join(docker_lines("inspect", "--type", "container", step)))
    except (RuntimeError, ValueError) as error:
        raise Refused(f"cannot inspect the step container {step}: {error}") from None
    mounts = []
    for mount in facts.get("Mounts") or []:
        if mount.get("Type") != "bind":
            continue
        if mount.get("Source") != mount.get("Destination"):
            raise Refused(f"the step's mount {mount.get('Source')} is at {mount.get('Destination')}, not at its "
                          "host path")
        mounts.append((Path(mount["Source"]), not mount.get("RW", False)))
    image = facts.get("Image", "")
    if not image.startswith("sha256:"):
        raise Refused(f"the step's image {image!r} is not an image ID")
    try:
        [image_facts] = json.loads("\n".join(docker_lines("inspect", "--type", "image", image)))
    except (RuntimeError, ValueError) as error:
        raise Refused(f"cannot inspect the step's image {image}: {error}") from None
    access = access_of(facts, (image_facts.get("Config") or {}).get("Env") or [])
    return {"image": image, "mounts": mounts, "access": access,
            "network": (facts.get("HostConfig") or {}).get("NetworkMode") or "none"}


def requested(access: str) -> tuple[str | None, dict[str, str], int]:
    """What ACCESS[access] gives a container: the runtime it names (None: the daemon's default), the NVIDIA_
    variables it sets and the number of every-GPU device requests."""
    arguments = ACCESS[access]
    runtime = arguments[arguments.index("--runtime") + 1] if "--runtime" in arguments else None
    settings = dict(value.partition("=")[::2] for flag, value in zip(arguments, arguments[1:]) if flag == "-e")
    return runtime, settings, arguments.count("--gpus")


def nvidia_settings(env: Sequence[str]) -> dict[str, str]:
    """The NVIDIA_ variables of the `NAME=VALUE` list `env`."""
    return {name: value for name, value in (item.partition("=")[::2] for item in env) if name.startswith("NVIDIA_")}


def access_of(facts: dict, image_env: Sequence[str]) -> str:
    """The GPU access of the container `docker inspect` describes as `facts`, of an image whose environment is
    `image_env`: the one access whose request (requested), over the image's NVIDIA_ variables, gives exactly its
    NVIDIA_ variables and device requests, each request every GPU as `--gpus all` makes it, and, where the request
    names one, its runtime; Refused when the container has devices or no access matches it, so that a sibling
    repeats its step's access exactly or does not start."""
    host = facts.get("HostConfig") or {}
    if host.get("Devices"):
        raise Refused(f"the step's devices {host['Devices']} are none that this tool sets")
    requests = host.get("DeviceRequests") or []
    if any({**request, "DeviceIDs": request.get("DeviceIDs") or None, "Options": request.get("Options") or {}}
           != EVERY_GPU for request in requests):
        raise Refused(f"the step's device requests {requests} are not every GPU")
    settings = nvidia_settings((facts.get("Config") or {}).get("Env") or [])
    for access in ACCESS:
        runtime, expected, gpus = requested(access)
        if (settings == nvidia_settings(image_env) | expected and len(requests) == gpus
                and runtime in (None, host.get("Runtime"))):
            return access
    raise Refused(f"the step's GPU access (runtime {host.get('Runtime')!r}, NVIDIA_ variables {settings}, "
                  f"{len(requests)} device requests) is none that this tool sets")


def admission(gpu_run: str | None, env: Mapping[str, str]) -> bool:
    """Whether a sibling inherits the GPU admission this process runs under (module docstring, `sibling`): an
    ancestor gpu_run holds a slot of device 0, as `gpu_run --held` decides; Refused when it cannot decide."""
    if not gpu_run or not env.get(GPU_HELD):
        return False
    held = subprocess.run([gpu_run, "--held"], env=dict(env), capture_output=True, text=True, check=False)
    if held.returncode not in (0, 1):
        raise Refused(f"{gpu_run} --held exited {held.returncode}: {held.stderr.strip()}")
    return held.returncode == 0


def sibling_command(memory: str, argv: Sequence[str], env: Mapping[str, str], workdir: Path,
                    gpu_run: str | None = None) -> tuple[str, list[str]]:
    """The name and `docker run` command of a sibling of the step STEP_VARIABLE names, running `argv` capped at
    `memory` (module docstring); Refused when there is no step to repeat."""
    step = env.get(STEP_VARIABLE, "")
    if not step:
        raise Refused(f"{STEP_VARIABLE} names no step container: a sibling runs only inside a CI image step")
    facts = step_facts(step)
    name = container_name(env, "cap")
    variables, settings, tmpfs = set(env) - {"HOSTNAME"}, {}, []
    if admission(gpu_run, env):
        variables -= {GPU_HELD, GPU_LOCK_DIR, GPU_SLOTS}
        settings, tmpfs = {GPU_LOCK_DIR: SIBLING_LOCKS, GPU_SLOTS: "1"}, [SIBLING_LOCKS]
    return name, command(facts["image"], argv, env, workdir=workdir, name=name, labelled=labels(env, "cap", step),
                         mounts=facts["mounts"], access=facts["access"], network=facts["network"], memory=memory,
                         settings=settings, variables=sorted(variables), tmpfs=tmpfs)


def remove(*filters: str) -> list[str]:
    """Removes every container, running or not, that each `label=KEY=VALUE` filter of `filters` matches, and waits
    up to REMOVAL_SECONDS until none is left; the IDs it removed. RuntimeError naming the containers left, or a
    failed `docker ps`. Needs at least one filter."""
    if not filters:
        raise ValueError("remove needs a filter")
    query = ("ps", "-a", "-q", "--no-trunc", *(part for item in filters for part in ("--filter", item)))
    found = docker_lines(*query)
    deadline = time.monotonic() + REMOVAL_SECONDS
    left = found
    while left:
        # A container Docker is already removing (its --rm) refuses this removal and leaves on its own.
        subprocess.run([DOCKER, "rm", "-f", *left], capture_output=True, text=True, check=False)
        left = docker_lines(*query)
        if left and time.monotonic() > deadline:
            raise RuntimeError(f"containers still present {REMOVAL_SECONDS} s after their removal: {' '.join(left)}")
        if left:
            time.sleep(0.5)
    return found


def remove_job(pipeline: str, job: str) -> list[str]:
    """Removes every container of job `job` of pipeline `pipeline` (module docstring, `cleanup`)."""
    return remove(f"label={PIPELINE_LABEL}={pipeline}", f"label={JOB_LABEL}={job}")


def remove_siblings(step: str) -> list[str]:
    """Removes every sibling of the step container `step`."""
    return remove(f"label={ROLE_LABEL}=cap", f"label={STEP_LABEL}={step}")


def sweep(env: Mapping[str, str]) -> list[str]:
    """Removes each sibling of this pipeline whose step container no longer exists (module docstring)."""
    pipeline = env.get("CUGEO_CI_PIPELINE", "")
    if not pipeline:
        return []
    mine = f"label={PIPELINE_LABEL}={pipeline}"
    # Siblings first: a step starts before its siblings, so a listed sibling's step, unless it has ended, is in the
    # step listing that follows.
    siblings = docker_lines("ps", "-a", "--no-trunc", "--filter", mine, "--filter", f"label={ROLE_LABEL}=cap",
                            "--format", f'{{{{.ID}}}} {{{{.Label "{STEP_LABEL}"}}}}')
    steps = set(docker_lines("ps", "-a", "--filter", mine, "--filter", f"label={ROLE_LABEL}=step",
                             "--format", "{{.Names}}"))
    orphans = [line.split(" ", 1)[0] for line in siblings if line.split(" ", 1)[-1] not in steps]
    for orphan in orphans:
        remove(mine, f"label={ROLE_LABEL}=cap", f"id={orphan}")
    return orphans


def run_sibling(memory: str, argv: Sequence[str], env: Mapping[str, str], gpu_run: str | None = None) -> int:
    """Runs `argv` in a sibling (module docstring, `sibling`) and returns its exit status."""
    name, docker = sibling_command(memory, argv, env, Path.cwd(), gpu_run)
    received: list[int] = []
    proc = subprocess.Popen(docker, stdin=subprocess.PIPE)

    def forward(number: int, _frame: object) -> None:
        received.append(number)
        proc.send_signal(number)

    previous = {number: signal.signal(number, forward) for number in FORWARDED}
    try:
        status = proc.wait()
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        subprocess.run([DOCKER, "rm", "-f", name], capture_output=True, text=True, check=False)
    if status < 0:
        return 128 - status
    return 128 + received[-1] if received and status == 0 else status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a capped suite in a sibling of its CI image step, or remove a "
                                                 "job's containers (module docstring).")
    commands = parser.add_subparsers(dest="action", required=True)
    capped = commands.add_parser("sibling")
    capped.add_argument("--memory", required=True, help="the sibling's memory cap, such as 48g")
    capped.add_argument("--gpu-run", help="the gpu_run that decides whether the sibling inherits a GPU admission")
    capped.add_argument("argv", nargs=argparse.REMAINDER)
    cleanup = commands.add_parser("cleanup")
    cleanup.add_argument("--pipeline", required=True)
    cleanup.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    if args.action == "cleanup":
        if not args.pipeline or not args.job:
            parser.error("cleanup needs a pipeline and a job")
        try:
            removed = remove_job(args.pipeline, args.job)
        except RuntimeError as error:
            print(f"ci-image cleanup: {error}", file=sys.stderr)
            return 1
        print(f"ci-image cleanup: removed {len(removed)} container(s) of job {args.job} of pipeline {args.pipeline}")
        return 0
    command_argv = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    if not command_argv:
        parser.error("sibling needs a command after --")
    try:
        return run_sibling(args.memory, command_argv, os.environ, args.gpu_run)
    except Refused as refused:
        print(f"ci-image sibling: refused: {refused}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
