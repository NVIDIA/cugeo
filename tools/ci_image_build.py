# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build/check pinned CI images (tools/ci_image.py).

A changed input builds or reuses its content-addressed image. The generated
pin and ARTIFACTS/image-pin.patch are written, then the job fails until the
artifact is committed; every other platform must also match its inputs.
Build flags stay compatible with the legacy Docker builder. postgis_check
runs with no network and fails on excluded files/libraries/programs/package
records or an incomplete/empty scan. No floating tags move.
"""

from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import ci_image
from ci_image import Definition, Stale, Usage
from ci_image_registry import DOCKER, Registry, RegistryError

POSTGIS_SCRIPT = Path(__file__).resolve().parent / "ci_image_postgis.sh"
PATCH = "image-pin.patch"


def say(text: str) -> None:
    print(f"== {text}", flush=True)


def postgis_check(image: str, env: Mapping[str, str]) -> int:
    say(f"PostGIS check of {image}")
    with open(POSTGIS_SCRIPT, "rb") as script:
        done = subprocess.run([DOCKER, "run", "--rm", "-i", "--network", "none", "--entrypoint", "sh", image, "-s"],
                              stdin=script, env=dict(env), capture_output=True, text=True, errors="replace")
    print(done.stdout, end="", flush=True)
    if done.returncode:
        print(done.stderr, end="", file=sys.stderr, flush=True)
    return done.returncode


def verify(registry: Registry, ref: str, definition: Definition, inputs: str) -> None:
    """Stale unless the local image `ref` carries the labels of `definition`'s image of `inputs`."""
    labels = registry.labels(ref)
    if labels.get(ci_image.IMAGE_LABEL) != definition.library or labels.get(ci_image.INPUTS_LABEL) != inputs:
        raise Stale(f"{ref} is labelled image {labels.get(ci_image.IMAGE_LABEL)!r} with inputs "
                    f"{labels.get(ci_image.INPUTS_LABEL)!r}, not {definition.library} with inputs {inputs}")


def jobs(env: Mapping[str, str]) -> str:
    budget = env.get("CUGEO_RUNNER_JOB_CPUS", "")
    if budget.isascii() and budget.isdigit() and not budget.startswith("0"):
        return budget
    return str(len(os.sched_getaffinity(0)))


def context(definition: Definition, platform_name: str, root: Path) -> None:
    """The build context in `root`: every input file of `platform_name` at its repository path with its context mode
    (tools/ci_image.py `context_mode`), and `root` and every directory under it 0755, whatever the umask."""
    for name in definition.files(platform_name):
        source, target = definition.repo / name, root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        target.chmod(ci_image.context_mode(source))
    for directory in [root, *(path for path in root.rglob("*") if path.is_dir())]:
        directory.chmod(0o755)


def build(definition: Definition, platform_name: str, inputs: str, tag: str, env: Mapping[str, str]) -> None:
    """Builds `tag` from `definition` for `platform_name` (module docstring, "ensure"); subprocess.CalledProcessError
    when the build fails."""
    with tempfile.TemporaryDirectory(prefix="cugeo-ci-image-context-") as scratch:
        root = Path(scratch)
        context(definition, platform_name, root)
        args = [f"--build-arg={name}={value}" for name, value in definition.arguments().items()]
        command = [DOCKER, "build", "--network", "host", f"--build-arg=JOBS={jobs(env)}",
                   *args, "--label", f"{ci_image.IMAGE_LABEL}={definition.library}",
                   "--label", f"{ci_image.INPUTS_LABEL}={inputs}", "-f",
                   str(root / definition.directory / "Dockerfile"), "-t", tag, str(root)]
        say(f"building {tag}: {' '.join(command[2:-1])}")
        subprocess.run(command, env=dict(env), check=True)


def pin_patch(definition: Definition, text: str) -> str:
    """A patch `git apply` takes, from the pin the checkout holds to `text`."""
    name = f"{definition.library}/{ci_image.PIN}"
    before = definition.pin_path.read_text().splitlines(keepends=True) if definition.pin_path.exists() else []
    return "".join(difflib.unified_diff(before, text.splitlines(keepends=True),
                                        f"a/{name}" if before else "/dev/null", f"b/{name}"))


def ensure(definition: Definition, env: Mapping[str, str], artifacts: Path) -> int:
    """The `ci-image` job (module docstring, "ensure"): 0 when the pin names the image of the current inputs of every
    platform, else 1 after a FAIL line for each stale platform."""
    platform_name = ci_image.host_platform()
    inputs = ci_image.input_digest(definition, platform_name)
    registry_image = env.get("CI_REGISTRY_IMAGE", "")
    if not registry_image:
        raise Usage("CI_REGISTRY_IMAGE is unset: the image lives in the project's registry")
    repository = f"{registry_image}/{definition.repository}"
    pin = ci_image.read_pin(definition)
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / PATCH).unlink(missing_ok=True)
    say(f"{definition.library} image for {platform_name}: inputs {inputs}")
    regenerated = None
    with Registry(env) as registry:
        try:
            if not ci_image.stale(definition, pin, [platform_name]):
                ref = f"{repository}@{pin['platforms'][platform_name]['digest']}"
                if not registry.present(ref):
                    registry.pull(ref)
                verify(registry, ref, definition, inputs)
                say(f"the pin names {ref}, the image of these inputs")
            else:
                for problem in ci_image.stale(definition, pin, [platform_name]):
                    say(f"stale pin: {problem}")
                tag = f"{repository}:{ci_image.inputs_tag(inputs)}"
                if registry.try_pull(tag):
                    verify(registry, tag, definition, inputs)
                    digest = registry.repo_digest(tag, repository)
                    if not digest:
                        raise RegistryError(f"{tag} has no digest in {repository}")
                    say(f"the registry holds {tag}")
                else:
                    build(definition, platform_name, inputs, tag, env)
                    if postgis_check(tag, env):
                        print(f"FAIL {tag} contains PostGIS, which no CI image installs; it is not pushed",
                              file=sys.stderr, flush=True)
                        return 1
                    digest = registry.push(tag)
                alias = f"{repository}:{ci_image.digest_tag(digest)}"
                registry.tag(tag, alias)
                if registry.push(alias) != digest:
                    raise RegistryError(f"{alias} was pushed with another digest than {digest}")
                say(f"{platform_name}: {repository}@{digest}")
                regenerated = ci_image.write_pin(definition, platform_name, digest)
        except (RegistryError, subprocess.CalledProcessError) as error:
            print(f"FAIL {error}", file=sys.stderr, flush=True)
            return 1
    status = 0
    current = json.loads(regenerated) if regenerated else pin
    if regenerated:
        patch = pin_patch(definition, regenerated)
        (artifacts / PATCH).write_text(patch)
        definition.pin_path.write_text(regenerated)
        print(patch, end="")
        print(f"FAIL {definition.library}'s image pin is stale for {platform_name}: apply {PATCH} (above, and the "
              "job's artifact) to the merge request and commit it", file=sys.stderr, flush=True)
        status = 1
    for problem in ci_image.stale(definition, current, [name for name in definition.platforms if name != platform_name]):
        print(f"FAIL {definition.library}'s image pin: {problem}; a pipeline on a host of that platform "
              "(a ci::host-<n> label) builds it", file=sys.stderr, flush=True)
        status = 1
    return status
