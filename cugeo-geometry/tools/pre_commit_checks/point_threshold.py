# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="point-threshold",
    command=("tools/point_threshold_fixture.py", "proof"),
    regenerate=None,
    inputs=(Inputs((
        "tools/point_threshold_fixture.py",
        "tools/pre_commit_checks/point_threshold.py",
        "backends/cuda/src/geometry/point_axis_threshold.cuh",
        "backends/cuda/src/geometry/point_within.cuh",
        "backends/cuda/src/geometry/point_threshold_numeric.cuh",
        "backends/cuda/src/geometry/point_threshold_ellipsoid.cuh",
        "tools/point_threshold_model.py",
        "backends/cuda/src/geometry/rounded_trig.cuh",
        "backends/cuda/tests/sdk/point-within/**",
    )),),
)
