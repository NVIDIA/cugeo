# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep tags of the CI images main pins, and the check that every pinned image has its keep tag (tools/ci_image.py;
tools/AGENTS.md, "CI images").

  ci_image.py keep          # main's `ci-image-keep` job: tag each pinned digest with its keep tag
  ci_image.py keep-check    # main's `ci-image-keep-check` job: fail unless each pinned digest has its keep tag

Pinned digests: the digest of every platform entry of every pin file in the checkout (LIBRARY/tools/
ci_image.pin.json of each library that has one), in CI_REGISTRY_IMAGE/<the pin's repository>. A pin whose
repository is not its library's definition's or whose digest is not "sha256:" and 64 hex digits is Usage, and so is
a checkout with no pin file, where the check would compare nothing.

keep: for each pinned digest D, reads its keep tag main-sha256-<D's hex> (ci_image.keep_tag). Present at D, it is
kept. Absent, D's manifest is read, its bytes must hash to D, and the same bytes with the same media type are put
under the keep tag; the registry must answer with digest D. Present at another digest, D fails: a keep tag never
moves. The job writes no other tag form and moves and deletes nothing.

keep-check: each pinned digest's keep tag must be present at that digest. A keep tag that is absent or at another
digest fails, and so does a registry answer that is missing or that this tool does not recognize.

Registry: the Docker Registry HTTP API v2 at https://CI_REGISTRY (Registry `base` in tests), with GitLab's token
authentication: a 401 answer's `WWW-Authenticate: Bearer realm="...",service="..."` names the token endpoint, which is
asked for a token of scope repository:<name>:pull, with push for `keep`, with basic authentication by
CI_REGISTRY_USER and CI_REGISTRY_PASSWORD when both are set. CI_REGISTRY_IMAGE must be CI_REGISTRY/<project path>. A
manifest is read as any of MEDIA_TYPES; a tag's digest is the SHA-256 of the bytes the registry returns, which must
equal its Docker-Content-Digest when it sends one. A failed request is named by its method, path and HTTP status
alone, never by its answer, a credential or a token.

Exit status: 0; 1 after a FAIL line for each pinned digest that failed; 2 for bad usage.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import ci_image
from ci_image import Usage

MEDIA_TYPES = ("application/vnd.oci.image.index.v1+json", "application/vnd.oci.image.manifest.v1+json",
               "application/vnd.docker.distribution.manifest.list.v2+json",
               "application/vnd.docker.distribution.manifest.v2+json")
TIMEOUT = 60
CHALLENGE = re.compile(r'(\w+)="([^"]*)"')


class RegistryError(Exception):
    """A registry answer that is missing, refused or not recognized."""


@dataclass(frozen=True)
class Pinned:
    library: str
    platform: str
    name: str
    digest: str


def pinned(repo: Path, env: Mapping[str, str]) -> list[Pinned]:
    """Every pinned digest of the checkout `repo` (module docstring), in library and platform order; Usage as stated
    there and when CI_REGISTRY_IMAGE is not under CI_REGISTRY."""
    registry, image = env.get("CI_REGISTRY", ""), env.get("CI_REGISTRY_IMAGE", "")
    if not registry or not image.startswith(f"{registry}/"):
        raise Usage("CI_REGISTRY and CI_REGISTRY_IMAGE, the project's image path under it, must be set")
    project = image.removeprefix(f"{registry}/")
    found = []
    for path in sorted(repo.glob(f"*/{ci_image.PIN}")):
        definition = ci_image.load(path.relative_to(repo).parts[0], repo)
        pin = ci_image.read_pin(definition)
        if pin.get("repository") != definition.repository:
            raise Usage(f"{path.relative_to(repo)} names repository {pin.get('repository')!r}, its definition "
                        f"{definition.repository!r}")
        for platform_name, entry in sorted(pin["platforms"].items()):
            digest = entry.get("digest") if isinstance(entry, dict) else None
            if not isinstance(digest, str) or not ci_image.DIGEST.fullmatch(digest):
                raise Usage(f"{path.relative_to(repo)}: {platform_name}'s digest {digest!r} is not a sha256 digest")
            found.append(Pinned(definition.library, platform_name, f"{project}/{definition.repository}", digest))
    if not found:
        raise Usage(f"no pin file names a digest ({ci_image.PIN} of a library): nothing to keep or check")
    return found


class Registry:
    """The Docker Registry HTTP API v2 of CI_REGISTRY (module docstring, "Registry")."""

    def __init__(self, env: Mapping[str, str], base: str | None = None) -> None:
        self.base = base or f"https://{env['CI_REGISTRY']}"
        user, password = env.get("CI_REGISTRY_USER", ""), env.get("CI_REGISTRY_PASSWORD", "")
        self.basic = base64.b64encode(f"{user}:{password}".encode()).decode() if user and password else None
        self.tokens: dict[str, str] = {}

    def token(self, challenge: str, scope: str) -> str:
        """A bearer token of `scope` from the endpoint the `WWW-Authenticate` `challenge` names."""
        if not challenge.lower().startswith("bearer "):
            raise RegistryError("the registry asks for an authentication other than a bearer token")
        fields = dict(CHALLENGE.findall(challenge))
        if "realm" not in fields:
            raise RegistryError("the registry's bearer challenge names no token endpoint")
        query = urllib.parse.urlencode({"service": fields.get("service", ""), "scope": scope})
        request = urllib.request.Request(f"{fields['realm']}?{query}")
        if self.basic:
            request.add_header("Authorization", f"Basic {self.basic}")
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as answer:
                body = json.loads(answer.read())
        except urllib.error.HTTPError as error:
            raise RegistryError(f"GET token of {scope}: HTTP {error.code}") from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise RegistryError(f"GET token of {scope}: {type(error).__name__}") from None
        token = (body.get("token") or body.get("access_token")) if isinstance(body, dict) else None
        if not isinstance(token, str) or not token:
            raise RegistryError(f"GET token of {scope}: the answer holds no token")
        return token

    def call(self, method: str, path: str, scope: str, *, headers: Mapping[str, str] | None = None,
             data: bytes | None = None) -> tuple[int, Mapping[str, str], bytes]:
        """`method` `path` with a token of `scope`, fetched on the first 401: (status, headers, body) of a 2xx or 404
        answer; RegistryError for any other answer or none."""
        for attempt in (0, 1):
            request = urllib.request.Request(f"{self.base}{path}", data=data, method=method,
                                             headers=dict(headers or {}))
            if scope in self.tokens:
                request.add_header("Authorization", f"Bearer {self.tokens[scope]}")
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT) as answer:
                    return answer.status, answer.headers, answer.read()
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return 404, error.headers, b""
                if error.code == 401 and not attempt:
                    self.tokens[scope] = self.token(error.headers.get("WWW-Authenticate", ""), scope)
                    continue
                raise RegistryError(f"{method} {path}: HTTP {error.code}") from None
            except (urllib.error.URLError, OSError) as error:
                raise RegistryError(f"{method} {path}: {type(error).__name__}") from None
        raise RegistryError(f"{method} {path}: HTTP 401 with a fresh token")

    def manifest(self, name: str, reference: str, scope: str) -> tuple[str, bytes, str] | None:
        """The media type, bytes and digest of `name`'s manifest `reference`, or None when the registry has none."""
        path = f"/v2/{name}/manifests/{reference}"
        status, headers, body = self.call("GET", path, scope, headers={"Accept": ", ".join(MEDIA_TYPES)})
        if status == 404:
            return None
        if status != 200:
            raise RegistryError(f"GET {path}: HTTP {status}")
        media_type = (headers.get("Content-Type") or "").split(";")[0].strip()
        if media_type not in MEDIA_TYPES:
            raise RegistryError(f"GET {path}: media type {media_type!r} is not a manifest type this tool reads")
        digest = f"sha256:{hashlib.sha256(body).hexdigest()}"
        sent = headers.get("Docker-Content-Digest")
        if sent and sent != digest:
            raise RegistryError(f"GET {path}: Docker-Content-Digest {sent} is not the digest of its bytes {digest}")
        return media_type, body, digest

    def put_manifest(self, name: str, tag: str, media_type: str, body: bytes, scope: str) -> str:
        """Puts `body` under `tag`; the digest the registry answers with."""
        path = f"/v2/{name}/manifests/{tag}"
        status, headers, _ = self.call("PUT", path, scope, headers={"Content-Type": media_type}, data=body)
        if status != 201 or not headers.get("Docker-Content-Digest"):
            raise RegistryError(f"PUT {path}: HTTP {status} without a digest")
        return headers["Docker-Content-Digest"]


def keep_one(registry: Registry, entry: Pinned) -> str:
    """Gives `entry`'s digest its keep tag (module docstring, "keep"); what was done, or RegistryError."""
    tag, scope = ci_image.keep_tag(entry.digest), f"repository:{entry.name}:pull,push"
    held = registry.manifest(entry.name, tag, scope)
    if held is not None:
        if held[2] != entry.digest:
            raise RegistryError(f"{tag} names {held[2]}; a keep tag never moves")
        return f"{tag} kept"
    found = registry.manifest(entry.name, entry.digest, scope)
    if found is None:
        raise RegistryError(f"the registry holds no manifest {entry.digest}")
    media_type, body, digest = found
    if digest != entry.digest:
        raise RegistryError(f"the manifest of {entry.digest} hashes to {digest}")
    answered = registry.put_manifest(entry.name, tag, media_type, body, scope)
    if answered != entry.digest:
        raise RegistryError(f"{tag} was written as {answered}, not {entry.digest}")
    return f"{tag} written"


def check_one(registry: Registry, entry: Pinned) -> str:
    """Whether `entry`'s digest has its keep tag (module docstring, "keep-check"); RegistryError when it does not."""
    tag = ci_image.keep_tag(entry.digest)
    held = registry.manifest(entry.name, tag, f"repository:{entry.name}:pull")
    if held is None:
        raise RegistryError(f"lacks its keep tag {tag}")
    if held[2] != entry.digest:
        raise RegistryError(f"its keep tag {tag} names {held[2]}")
    return f"{tag} present"


def run(command: str, repo: Path, env: Mapping[str, str], base: str | None = None) -> int:
    """`keep` or `keep-check` over every pinned digest of `repo` (module docstring); its exit status."""
    entries = pinned(repo, env)
    registry = Registry(env, base)
    act = keep_one if command == "keep" else check_one
    status = 0
    for entry in entries:
        subject = f"{entry.library} {entry.platform} {entry.name}@{entry.digest}"
        try:
            print(f"{subject}: {act(registry, entry)}", flush=True)
        except RegistryError as error:
            print(f"FAIL {subject}: {error}", file=sys.stderr, flush=True)
            status = 1
    return status
