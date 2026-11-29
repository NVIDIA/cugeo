# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="spheroid-radius",
    command=("tools/spheroid_radius_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs((
        "tools/spheroid_radius_fixture.py",
        "backends/cuda/tests/geometry/fixtures/spheroid-radius/**",
    )),),
)
