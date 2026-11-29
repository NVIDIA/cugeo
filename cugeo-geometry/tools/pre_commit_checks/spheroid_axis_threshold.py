# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="spheroid-axis-threshold",
    command=("tools/spheroid_axis_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs((
        "tools/spheroid_axis_fixture.py",
        "tools/point_threshold_model.py",
        "tools/spherical_arc_threshold_fixture.py",
        "backends/cuda/tests/geometry/fixtures/geography-spheroid-axis/**",
    )),),
)
