# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="pilot-vegetation-corridor",
    command=("tools/vegetation_corridor_file_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs((
        "tools/vegetation_corridor_file_fixture.py",
        "tests/fixtures/pilot-workflows/vegetation-corridor/**",
        "tests/fixtures/pilot-workflow-inputs/**",
        "tests/fixtures/reference-environment.json",
    )),),
)
