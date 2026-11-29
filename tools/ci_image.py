#!/usr/bin/env -S uv run --script
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""CI images: one per library, built from its tracked definition, named by registry digest in its tracked pin, and
run by its gate's build and test jobs (tools/AGENTS.md, "CI images").

  ci_image.py inputs LIBRARY [--platform P]       # the input digest and every file and value it covers
  ci_image.py check LIBRARY                       # the pin matches the inputs of every platform
  ci_image.py pin LIBRARY --platform P --digest D [--apply]   # write P's pin entry (the generator)
  ci_image.py ensure LIBRARY --artifacts DIR      # the gate's `ci-image` job (tools/ci_image_build.py)
  ci_image.py postgis IMAGE                       # fail when IMAGE contains the excluded spatial extension (tools/ci_image_postgis.sh)
  ci_image.py keep                                # main's keep tag of every pinned digest (tools/ci_image_keep.py)
  ci_image.py keep-check                          # fail unless every pinned digest has its keep tag

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

Definition: LIBRARY/tools/ci_image/, the build context's recipe: image.json and a Dockerfile, with any files the
Dockerfile copies from it. image.json holds `repository`, the image's path under the project's registry
(CI_REGISTRY_IMAGE); `inputs`, the repository files every platform's build reads; `platforms`, each Docker platform
the image is built for (linux/amd64, linux/arm64) with the files only its build reads; `build_args`, each build
argument the Dockerfile takes from a tracked JSON file, as {"file": PATH, "key": [KEY, ...]}; and `layout`, the paths
inside the image its gate links a run to. Paths are relative to the repository root. Every file of the definition
directory is an input too.

Input digest: "sha256:" and the SHA-256 over the platform's name, then each input file in path order, as its path,
size, context mode and bytes, then each build argument's name and value. The context mode (`context_mode`) is 0755
for a file this process may execute and 0644 for any other: the mode the build context gives the file whatever the
checkout's umask, so that the digest covers every file's bytes and mode as the image's build reads them. A missing
input file, a build argument whose file or key is missing or whose value is not a string, and an input that is not a
regular file are Usage. The digest decides the rebuild: a platform's image is rebuilt exactly when its input digest
differs from the one its pin entry records.

Pin: LIBRARY/tools/ci_image.pin.json, which only `pin` writes: {"repository": ..., "platforms": {P: {"inputs":
input digest, "digest": registry digest}}}. The gate runs each step in CI_REGISTRY_IMAGE/<repository>@<digest> of its
host's platform. `check` and `pinned` fail closed (Stale): an entry missing for a platform of the definition, an entry
whose inputs differ from the platform's input digest, a platform the definition does not hold, another repository, or
a digest that is not "sha256:" and 64 hex digits. The host's platform is `uname -m`'s: x86_64 is linux/amd64,
aarch64 linux/arm64; any other machine is Usage.

Tags: an image of a repository carries only content-addressed tags, which never move. `ensure` pushes
inputs-<input digest's hex> (`inputs_tag`), the cache of the image of those inputs, and sha256-<digest's hex>
(`digest_tag`); main's `keep` adds main-sha256-<digest's hex> (`keep_tag`) to every digest a pin on main names. The
project's registry cleanup policy expires the first two forms and keeps the third (tools/AGENTS.md, "CI images").

Exit status: 0; 1 for a stale pin, a failed `ensure`, a failed spatial extension exclusion check, a keep tag `keep` cannot write or
`keep-check` does not find, after `FAIL <detail>` lines on stderr; 2 for bad usage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.dont_write_bytecode = True

DEFINITION = "tools/ci_image"
PIN = "tools/ci_image.pin.json"
MACHINES = {"x86_64": "linux/amd64", "aarch64": "linux/arm64"}
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
INPUTS_LABEL = "org.cugeo.image-inputs"
IMAGE_LABEL = "org.cugeo.image"
PIN_COMMAND = "uv run tools/ci_image.py pin LIBRARY --platform P --digest D --apply"


class Usage(Exception):
    """Bad usage or a definition that cannot be read: exit 2."""


class Stale(Exception):
    """A pin that does not name the image of the current inputs: exit 1."""


@dataclass(frozen=True)
class Definition:
    """One library's image definition, read from `repo`."""

    library: str
    repo: Path
    repository: str
    inputs: tuple[str, ...]
    platforms: dict[str, tuple[str, ...]]
    build_args: dict[str, dict]
    layout: dict[str, str]

    @property
    def directory(self) -> str:
        return f"{self.library}/{DEFINITION}"

    @property
    def pin_path(self) -> Path:
        return self.repo / self.library / PIN

    def files(self, platform_name: str) -> list[str]:
        """Every input file of `platform_name`'s build, in path order: the definition directory's files, `inputs`
        and the platform's own."""
        if platform_name not in self.platforms:
            raise Usage(f"{self.library}'s image is built for {', '.join(self.platforms)}, not {platform_name}")
        own = sorted(str(path.relative_to(self.repo)) for path in (self.repo / self.directory).rglob("*")
                     if not path.is_dir())
        return sorted({*own, *self.inputs, *self.platforms[platform_name]})

    def arguments(self) -> dict[str, str]:
        """Each build argument's value, read from its tracked file."""
        values = {}
        for name, source in sorted(self.build_args.items()):
            try:
                value = json.loads((self.repo / source["file"]).read_text())
                for key in source["key"]:
                    value = value[key]
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise Usage(f"{self.library}'s build argument {name}: {type(error).__name__}: {error}") from None
            if not isinstance(value, str) or not value:
                raise Usage(f"{self.library}'s build argument {name} is not a non-empty string")
            values[name] = value
        return values


def load(library: str, repo: Path = REPO) -> Definition:
    """The definition of `library`'s image in `repo`; Usage when it is missing or malformed."""
    if not re.fullmatch(r"cugeo-[a-z]+", library):
        raise Usage(f"{library!r} is not a library directory such as cugeo-geometry")
    path = repo / library / DEFINITION / "image.json"
    try:
        data = json.loads(path.read_text())
        definition = Definition(library, repo, data["repository"], tuple(data["inputs"]),
                                {name: tuple(files) for name, files in data["platforms"].items()},
                                dict(data.get("build_args", {})), dict(data.get("layout", {})))
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        raise Usage(f"{path.relative_to(repo)}: {type(error).__name__}: {error}") from None
    if not definition.platforms or not set(definition.platforms) <= set(MACHINES.values()):
        raise Usage(f"{library}'s image names platforms {sorted(definition.platforms)}; "
                    f"known: {', '.join(MACHINES.values())}")
    if not re.fullmatch(r"[a-z0-9]+(?:[._/-][a-z0-9]+)*", definition.repository):
        raise Usage(f"{library}'s image repository {definition.repository!r} is not a registry path")
    return definition


def host_platform(machine: str | None = None) -> str:
    machine = machine or platform.machine()
    if machine not in MACHINES:
        raise Usage(f"no CI image platform for machine {machine}; known: {', '.join(MACHINES)}")
    return MACHINES[machine]


def context_mode(path: Path) -> int:
    """The mode the build context gives input file `path` (module docstring, "Input digest")."""
    return 0o755 if os.access(path, os.X_OK) else 0o644


def input_digest(definition: Definition, platform_name: str) -> str:
    """The input digest of `platform_name`'s image (module docstring, "Input digest")."""
    digest = hashlib.sha256(f"platform {platform_name}\n".encode())
    for name in definition.files(platform_name):
        path = definition.repo / name
        if path.is_symlink() or not path.is_file():
            raise Usage(f"{definition.library}'s image input {name} is not a regular file")
        data = path.read_bytes()
        digest.update(f"file {name} {len(data)} {context_mode(path):o}\n".encode())
        digest.update(data)
    for name, value in definition.arguments().items():
        digest.update(f"arg {name}={value}\n".encode())
    return f"sha256:{digest.hexdigest()}"


def inputs_tag(inputs: str) -> str:
    """The tag of the image of the input digest `inputs` (module docstring, "Tags")."""
    return f"inputs-{inputs.removeprefix('sha256:')}"


def digest_tag(digest: str) -> str:
    """The content-addressed tag of the registry digest `digest`; Usage when it is not one (module docstring,
    "Tags")."""
    if not DIGEST.fullmatch(digest):
        raise Usage(f"{digest!r} is not a registry digest (sha256: and 64 hex digits)")
    return digest.replace(":", "-", 1)


def keep_tag(digest: str) -> str:
    """The keep tag of the registry digest `digest` (module docstring, "Tags")."""
    return f"main-{digest_tag(digest)}"


def read_pin(definition: Definition) -> dict:
    """The pin as written, or an empty pin when the file does not exist; Usage when it cannot be read."""
    if not definition.pin_path.exists():
        return {"repository": definition.repository, "platforms": {}}
    try:
        pin = json.loads(definition.pin_path.read_text())
        if not isinstance(pin, dict) or not isinstance(pin.get("platforms"), dict):
            raise ValueError("not an object with a platforms object")
    except (OSError, ValueError) as error:
        raise Usage(f"{definition.pin_path.relative_to(definition.repo)}: {error}") from None
    return pin


def stale(definition: Definition, pin: Mapping, platforms: Sequence[str] | None = None) -> list[str]:
    """Why `pin` does not name the image of the current inputs, one line per problem, for `platforms` (default
    every platform of the definition); empty when it does."""
    problems = []
    if pin.get("repository") != definition.repository:
        problems.append(f"the pin names repository {pin.get('repository')!r}, the definition "
                        f"{definition.repository!r}")
    for name in sorted(set(pin["platforms"]) - set(definition.platforms)):
        problems.append(f"the pin names platform {name}, which the definition does not build")
    for name in platforms if platforms is not None else sorted(definition.platforms):
        entry = pin["platforms"].get(name)
        inputs = input_digest(definition, name)
        if not isinstance(entry, dict):
            problems.append(f"{name}: no pin entry; its inputs are {inputs}")
        elif not isinstance(entry.get("digest"), str) or not DIGEST.fullmatch(entry["digest"]):
            problems.append(f"{name}: the pin's digest {entry.get('digest')!r} is not a sha256 digest")
        elif entry.get("inputs") != inputs:
            problems.append(f"{name}: the pin's inputs {entry.get('inputs')} are not the inputs {inputs}")
    return problems


def pinned(definition: Definition, registry: str, platform_name: str | None = None) -> tuple[str, str]:
    """The image reference of the host's platform (or `platform_name`), registry/<repository>@<digest>, and its
    input digest; Stale when that platform's pin entry does not match its inputs, Usage without a registry."""
    if not registry:
        raise Usage("CI_REGISTRY_IMAGE is unset: the pinned image is named under the project's registry")
    name = platform_name or host_platform()
    pin = read_pin(definition)
    problems = stale(definition, pin, [name])
    if problems:
        raise Stale(f"{definition.library}'s image pin is stale for {name}: " + "; ".join(problems)
                    + f"; the gate's `ci-image` job builds the image and writes the pin ({PIN_COMMAND})")
    entry = pin["platforms"][name]
    return f"{registry}/{definition.repository}@{entry['digest']}", entry["inputs"]


def write_pin(definition: Definition, platform_name: str, digest: str) -> str:
    """The pin text with `platform_name`'s entry naming `digest` and the platform's current input digest, every other
    entry kept (the generator)."""
    if not DIGEST.fullmatch(digest):
        raise Usage(f"{digest!r} is not a registry digest (sha256: and 64 hex digits)")
    pin = read_pin(definition)
    platforms = {name: entry for name, entry in pin["platforms"].items() if name in definition.platforms}
    platforms[platform_name] = {"digest": digest, "inputs": input_digest(definition, platform_name)}
    text = json.dumps({"repository": definition.repository, "platforms": platforms}, indent=1, sort_keys=True)
    return text + "\n"


def fail(detail: str) -> None:
    print(f"FAIL {detail}", file=sys.stderr, flush=True)


def cmd_inputs(definition: Definition, platform_name: str) -> int:
    for name in definition.files(platform_name):
        print(f"file {name}")
    for name, value in definition.arguments().items():
        print(f"arg {name}={value}")
    print(input_digest(definition, platform_name))
    return 0


def cmd_check(definition: Definition) -> int:
    problems = stale(definition, read_pin(definition))
    for problem in problems:
        fail(f"{definition.library}'s image pin: {problem}")
    if problems:
        return 1
    for name, entry in sorted(read_pin(definition)["platforms"].items()):
        print(f"{name}: {definition.repository}@{entry['digest']} (inputs {entry['inputs']})")
    return 0


def cmd_pin(definition: Definition, platform_name: str, digest: str, apply: bool) -> int:
    text = write_pin(definition, platform_name, digest)
    if not apply:
        print(text, end="")
        print("(dry run; pass --apply to write)", file=sys.stderr)
        return 0
    definition.pin_path.write_text(text)
    print(f"wrote {definition.pin_path.relative_to(definition.repo)}")
    return 0


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="ci_image.py", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser("inputs")
    inputs.add_argument("library")
    inputs.add_argument("--platform")
    commands.add_parser("check").add_argument("library")
    pin = commands.add_parser("pin")
    pin.add_argument("library")
    pin.add_argument("--platform", required=True)
    pin.add_argument("--digest", required=True)
    pin.add_argument("--apply", action="store_true")
    ensure = commands.add_parser("ensure")
    ensure.add_argument("library")
    ensure.add_argument("--artifacts", type=Path, required=True)
    commands.add_parser("postgis").add_argument("image")
    commands.add_parser("keep")
    commands.add_parser("keep-check")
    args = parser.parse_args(argv)
    try:
        if args.command == "postgis":
            import ci_image_build
            return ci_image_build.postgis_check(args.image, dict(os.environ))
        if args.command in ("keep", "keep-check"):
            import ci_image_keep
            return ci_image_keep.run(args.command, REPO, dict(os.environ))
        definition = load(args.library)
        if args.command == "inputs":
            return cmd_inputs(definition, args.platform or host_platform())
        if args.command == "check":
            return cmd_check(definition)
        if args.command == "pin":
            return cmd_pin(definition, args.platform, args.digest, args.apply)
        import ci_image_build
        return ci_image_build.ensure(definition, dict(os.environ), args.artifacts)
    except Usage as error:
        print(f"ci_image.py: {error}", file=sys.stderr)
        return 2
    except (Stale, subprocess.CalledProcessError) as error:
        fail(str(error))
        return 1


if __name__ == "__main__":
    # The machinery's other modules raise ci_image's Usage and Stale, which main catches only as that module's.
    import ci_image
    sys.exit(ci_image.main(sys.argv[1:]))
