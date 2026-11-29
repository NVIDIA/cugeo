# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="oracle-manifests",
    command=("tools/oracle_manifest.py", "verify"),
    regenerate=None,
    pass_paths=True,
    inputs=(Inputs((
        "**/*.json", "tests/fixtures/**", "crates/*/tests/fixtures/**", "backends/**/tests/**",
        "backends/**/benchmarks/**",
    )),),
)
