# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="geography-line",
    command=("tools/geography_line_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs((
        "tools/geography_line_fixture.py", "tools/geography_arc_fixture.py",
        "tools/spherical_topology_cases.py",
        "backends/cuda/tests/geometry/fixtures/geography-lines/**",
        "tests/fixtures/reference-environment.json",
    )),),
)
