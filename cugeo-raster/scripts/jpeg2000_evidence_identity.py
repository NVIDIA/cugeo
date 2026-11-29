# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Frozen source identities for the retained JP0/JP1 JPEG2000 capture.

Revisions are commits of the cuGeo repository. Source paths are relative to
the cugeo-raster directory; verification resolves them against the directory's
place in the Git work tree that holds it.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import subprocess


CANONICAL_GENERATOR_SHA256 = (
    "bf9b6bae686b514564da71abb04ca4f6199e02a6668dd023f41ec3a97dd5390f"
)
CAPTURED_PRODUCER_SOURCES = {
    "native": (
        (
            "../../../src/jpeg2000.rs",
            "src/jpeg2000.rs",
            "6a7cdbce1bc8ed57d4afe102eb11ef5cd843d5262be4268fbce7bac272b95daa",
        ),
    ),
    "candidate": (
        (
            "../../../experiments/nvjpeg2k/nvjpeg2k_adapter.cpp",
            "experiments/nvjpeg2k/nvjpeg2k_adapter.cpp",
            "ddd529aefc0eb269e72b0e08e4f43dd51ce5091b5f7c041d66e8a8595dab49b7",
        ),
        (
            "../../../experiments/nvjpeg2k/nvjpeg2k_adapter.hpp",
            "experiments/nvjpeg2k/nvjpeg2k_adapter.hpp",
            "dad65882d7b2b3a0daf110f98f55b8a7896ae7f3da5c2b21898286fcc5e2d46d",
        ),
        (
            "../../../experiments/nvjpeg2k/nvimagecodec_retained_adapter.cpp",
            "experiments/nvjpeg2k/nvimagecodec_retained_adapter.cpp",
            "a37268a4977cb7ab596d4f93abb85b3c6e0d20ca68e7f2eef39266912f83d3a6",
        ),
        (
            "../../../experiments/nvjpeg2k/nvimagecodec_retained_adapter.hpp",
            "experiments/nvjpeg2k/nvimagecodec_retained_adapter.hpp",
            "ecdd70bce876bb83473510e421e4a298ba1ad765abb4c6b525170362a827f2a5",
        ),
        (
            "../../../benchmarks/benchmark_jpeg2000_device.cu",
            "benchmarks/benchmark_jpeg2000_device.cu",
            "87399fc526e6bd17ce211639d560ff22dbdf1560fedd53ef87e68d21446eaf53",
        ),
    ),
}
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")


def _git_environment() -> dict[str, str]:
    environment = {
        name: os.environ[name]
        for name in ("PATH", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT")
        if name in os.environ
    }
    environment.update(
        {
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_ASKPASS": "/bin/false",
            "GIT_PROTOCOL_FROM_USER": "0",
            "GIT_ALLOW_PROTOCOL": "",
            "GIT_PAGER": "",
        }
    )
    return environment


def _git(root: pathlib.Path, *arguments: str) -> bytes:
    command = [
        "git",
        "--no-pager",
        "--no-replace-objects",
        "-c",
        "core.commitGraph=false",
        "-c",
        "protocol.allow=never",
        *arguments,
    ]
    return subprocess.run(
        command,
        cwd=root,
        env=_git_environment(),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout


def frozen_producer_revision(owner: str, crate_version: str) -> dict[str, object]:
    return {
        "kind": "source-sha256",
        "crate": "curaster",
        "crate_version": crate_version,
        "sources": [
            {"path": display_path, "sha256": expected}
            for display_path, _repository_path, expected in CAPTURED_PRODUCER_SOURCES[
                owner
            ]
        ],
    }


def verify_historical_blob(
    root: pathlib.Path,
    revision: str,
    repository_path: str,
    expected: str,
) -> None:
    """Verify that ``revision:<root's prefix>/repository_path`` hashes to ``expected``.

    ``root`` must lie in a full-history Git work tree that holds ``revision``.
    Raises ``RuntimeError`` when it lies in no work tree, when the history is
    shallow, when the blob is unavailable, or when its SHA-256 differs.
    """

    if not REVISION_RE.fullmatch(revision):
        raise RuntimeError("historical JPEG2000 revision is not a full object ID")
    path = pathlib.PurePosixPath(repository_path)
    if path.is_absolute() or ".." in path.parts or ":" in repository_path:
        raise RuntimeError("historical JPEG2000 source path is not canonical")
    try:
        location = _git(
            root, "rev-parse", "--is-shallow-repository", "--show-prefix"
        ).decode("utf-8").split("\n")
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"historical JPEG2000 verification needs the Git history; {root} is in no Git work tree"
        ) from error
    if location[0] != "false":
        raise RuntimeError("historical JPEG2000 verification rejects shallow history")
    if len(location) < 2:
        raise RuntimeError(f"historical JPEG2000 verification cannot place {root} in its work tree")
    blob_path = f"{location[1]}{repository_path}"
    try:
        payload = _git(root, "cat-file", "blob", f"{revision}:{blob_path}")
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"historical JPEG2000 source is unavailable: {revision}:{blob_path}"
        ) from error
    observed = hashlib.sha256(payload).hexdigest()
    if observed != expected:
        raise RuntimeError(
            f"historical JPEG2000 source hash differs: {revision}:{blob_path}"
        )
