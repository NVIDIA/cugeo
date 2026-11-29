# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="geography-ring",
    command=("tools/geography_ring_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs((
        "tools/geography_ring_fixture.py",
        "backends/cuda/tests/geometry/fixtures/geography-rings/**",
    )),),
)
