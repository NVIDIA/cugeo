# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from fail_open import SOURCE_SUFFIXES
from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="fail-open",
    command=("tools/fail_open.py",),
    regenerate=None,
    inputs=(
        Inputs(("*.py", "*.sh", "*.cmake", "CMakeLists.txt")),
        Inputs(tuple(f"*{suffix}" for suffix in SOURCE_SUFFIXES), exclude=("../**",)),
    ),
    repository_wide=True,
)
