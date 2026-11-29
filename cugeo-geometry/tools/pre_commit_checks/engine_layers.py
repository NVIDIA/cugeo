# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="engine-layers",
    command=("tools/engine_layers.py",),
    regenerate="uv run python tools/engine_layers.py --write-doc",
    inputs=(
        Inputs(
            (
                "backends/cuda/engine-layers.toml",
                "backends/cuda/architecture.md",
                "backends/cuda/src/**",
                "backends/cuda/include/**",
                "tools/engine_layers.py",
                "tools/doc_tables.py",
            )
        ),
    ),
)
