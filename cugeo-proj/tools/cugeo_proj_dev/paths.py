# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable repository paths and the SPDX header text of generated files for internal tooling."""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"

SPDX_LINES = (
    "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
    "SPDX-License-Identifier: Apache-2.0",
)
SPDX_LINE_COMMENT = "".join(f"// {line}\n" for line in SPDX_LINES) + "\n"
SPDX_BLOCK_COMMENT = "<!--\n" + "".join(f"{line}\n" for line in SPDX_LINES) + "-->\n\n"


def prepare_output(path: pathlib.Path | str) -> pathlib.Path:
    """Create the parent of an explicitly selected development output."""
    output = pathlib.Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output
