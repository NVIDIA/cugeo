# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="spherical-arc-threshold",
    command=("tools/spherical_arc_threshold_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs((
        "tools/spherical_arc_threshold_fixture.py",
        "tools/pre_commit_checks/spherical_arc_threshold.py",
        "tests/fixtures/reference-environment.json",
        "backends/cuda/tests/geometry/fixtures/geography-arc-thresholds/**",
    )),),
)
