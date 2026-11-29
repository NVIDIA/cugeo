# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="precise-point",
    command=("tools/precise_point_fixture.py", "check"),
    regenerate="uv run tools/precise_point_fixture.py generate",
    inputs=(Inputs((
        "tools/precise_point_fixture.py",
        "tools/point_threshold_model.py",
        "tools/pre_commit_checks/precise_point.py",
        "backends/cuda/tests/sdk/precise_point_cases.hpp",
    )),),
)
