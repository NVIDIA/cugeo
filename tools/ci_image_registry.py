# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Docker calls of the CI image machinery against the local daemon and the project's registry (tools/ci_image.py).

A Registry logs in with CI_REGISTRY_USER and CI_REGISTRY_PASSWORD to CI_REGISTRY through `docker login
--password-stdin`, into a Docker client configuration of its own (DOCKER_CONFIG, a temporary directory removed on
close), so no job writes or reads the runner user's ~/.docker and the password never reaches an argument or a log.
It pulls by digest or tag, pushes a tag and returns the registry digest the push reports, tags, and reads an image's
labels. Without the three variables it does not log in and a pull of a private image fails as Docker reports it.
Every call raises RegistryError, naming the command and Docker's last output lines, when Docker fails.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence

# The Docker client every call of the CI image machinery runs.
DOCKER = "docker"
PUSHED = re.compile(r"digest: (sha256:[0-9a-f]{64})")


class RegistryError(Exception):
    """A Docker call that failed."""


class Registry:
    def __init__(self, env: Mapping[str, str]) -> None:
        self.config = tempfile.mkdtemp(prefix="cugeo-ci-image-docker-")
        self.env = dict(env) | {"DOCKER_CONFIG": self.config}
        self.logged_in = False

    def __enter__(self) -> "Registry":
        return self

    def __exit__(self, *exc: object) -> None:
        shutil.rmtree(self.config, ignore_errors=True)

    def docker(self, args: Sequence[str], *, input: str | None = None, echo: bool = False) -> str:
        """`docker ARGS`' standard output; RegistryError when it fails. With `echo`, its merged output is printed
        as it runs."""
        command = [DOCKER, *args]
        if echo:
            lines = []
            with subprocess.Popen(command, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace") as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    lines.append(line)
            if proc.returncode:
                raise RegistryError(f"docker {' '.join(args[:2])} exited {proc.returncode}: "
                                    + "".join(lines[-5:]).strip())
            return "".join(lines)
        done = subprocess.run(command, env=self.env, input=input, capture_output=True, text=True, errors="replace")
        if done.returncode:
            raise RegistryError(f"docker {' '.join(args[:2])} exited {done.returncode}: "
                                + "\n".join(done.stderr.strip().splitlines()[-5:]))
        return done.stdout

    def login(self) -> None:
        """Logs in once to CI_REGISTRY when CI_REGISTRY, CI_REGISTRY_USER and CI_REGISTRY_PASSWORD are set."""
        names = ("CI_REGISTRY", "CI_REGISTRY_USER", "CI_REGISTRY_PASSWORD")
        if self.logged_in or not all(self.env.get(name) for name in names):
            return
        self.docker(["login", "--username", self.env["CI_REGISTRY_USER"], "--password-stdin",
                     self.env["CI_REGISTRY"]], input=self.env["CI_REGISTRY_PASSWORD"])
        self.logged_in = True

    def present(self, ref: str) -> bool:
        return subprocess.run([DOCKER, "image", "inspect", ref], env=self.env, capture_output=True).returncode == 0

    def pull(self, ref: str) -> None:
        self.login()
        self.docker(["pull", "--quiet", ref])

    def try_pull(self, ref: str) -> bool:
        """Pulls `ref`; False when the registry does not hold it (or the pull fails otherwise)."""
        try:
            self.pull(ref)
        except RegistryError:
            return False
        return True

    def labels(self, ref: str) -> dict[str, str]:
        found = json.loads(self.docker(["image", "inspect", "--format", "{{json .Config.Labels}}", ref]) or "null")
        return dict(found or {})

    def repo_digest(self, ref: str, repository: str) -> str | None:
        """The registry digest a pulled or pushed image has in `repository`, from its RepoDigests."""
        found = json.loads(self.docker(["image", "inspect", "--format", "{{json .RepoDigests}}", ref]) or "null")
        for entry in found or []:
            name, _, digest = entry.partition("@")
            if name == repository and digest:
                return digest
        return None

    def tag(self, source: str, target: str) -> None:
        self.docker(["tag", source, target])

    def push(self, tag: str) -> str:
        """Pushes `tag` and returns the registry digest the push reports."""
        self.login()
        output = self.docker(["push", tag], echo=True)
        found = PUSHED.findall(output)
        if not found:
            raise RegistryError(f"docker push {tag} reported no digest")
        return found[-1]
