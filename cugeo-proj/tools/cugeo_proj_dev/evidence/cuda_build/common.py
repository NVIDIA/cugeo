# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Error type, digests and subprocess helpers shared by the CUDA build evidence."""

from __future__ import annotations

import hashlib
import pathlib
import subprocess
from typing import Any

from ...paths import ROOT


class EvidenceError(RuntimeError):
    pass



def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()



def _sha256_file(path: pathlib.Path) -> str:
    return _sha256_bytes(path.read_bytes())



def _command(
    arguments: list[str], *, cwd: pathlib.Path = ROOT, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        arguments,
        cwd=cwd,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if check and result.returncode != 0:
        raise EvidenceError(
            f"command failed ({result.returncode}): {' '.join(arguments)}\n{result.stdout}"
        )
    return result



def _tool_identity(path: pathlib.Path, version_arguments: list[str]) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise EvidenceError(f"missing tool: {resolved}")
    result = _command([str(resolved), *version_arguments])
    return {
        "path": str(resolved),
        "sha256": _sha256_file(resolved),
        "version_output": result.stdout.strip(),
    }
