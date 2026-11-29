# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create an executable shell launcher for a Python test payload."""

from __future__ import annotations

import shlex
import stat
from pathlib import Path


def write_python_executable(path: Path, body: str, interpreter: str) -> None:
    payload = path.with_name(path.name + ".py")
    payload.write_text(body)
    path.write_text(f"#!/bin/sh\nexec {shlex.quote(interpreter)} {shlex.quote(str(payload))} \"$@\"\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
