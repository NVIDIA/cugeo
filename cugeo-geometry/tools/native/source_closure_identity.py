# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only helper for receipt evidence writers: read and validate CMake's canonical source-closure identity."""

import hashlib
import json
from pathlib import Path
import re
import subprocess


def backend_source_identity(repository: Path) -> tuple[int, str]:
    script = repository / "backends/cudf/cmake/PrintSourceClosureIdentity.cmake"
    result = subprocess.run(
        ["cmake", "-P", str(script)], capture_output=True, text=True
    )
    if result.returncode:
        raise ValueError(f"native source closure identity failed: {result.stderr.strip()}")
    match = re.fullmatch(
        r"CUGEO_SOURCE_IDENTITY ([1-9][0-9]*) ([0-9a-f]{64})\n?", result.stderr
    )
    if not match or result.stdout:
        raise ValueError("native source closure identity output is malformed")
    return int(match[1]), match[2]


def evidence_schema_identity(repository: Path, sources: tuple[str, ...]) -> str:
    """Hash ordered writer/reader definitions with LF-normalized source bytes.

    The schema includes its actual serialization and interpretation code. Missing
    or empty definitions fail; no retained artifact supplies an expected identity.
    """
    if not sources or tuple(sorted(set(sources))) != sources:
        raise ValueError("evidence schema sources must be nonempty, unique and sorted")
    material = bytearray(b"cugeo/evidence-schema\n")
    for relative in sources:
        content = (repository / relative).read_bytes().replace(b"\r\n", b"\n")
        if not content:
            raise ValueError(f"empty evidence schema definition: {relative}")
        digest = hashlib.sha256(content).hexdigest()
        material.extend(f"file={relative}:{digest}\n".encode("ascii"))
    return hashlib.sha256(material).hexdigest()


BUILD_METADATA_SCHEMA = hashlib.sha256(
    (Path(__file__).resolve().parents[2] / "backends/cudf/cmake/build-identity.json.in").read_bytes()
).hexdigest()


def has_evidence_schema(document: object, expected: str) -> bool:
    """Accept an object with the exact current schema before reading its payload."""
    return type(document) is dict and document.get("schema") == expected


def load_build_identity(path: Path) -> dict:
    """Read current build metadata after checking its owning template identity."""
    value = json.loads(path.read_bytes())
    if not has_evidence_schema(value, BUILD_METADATA_SCHEMA):
        raise ValueError("native build metadata schema identity is missing, unknown or mismatched")
    return value
