# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="point-region-touches",
    command=("tools/point_region_touches_fixture.py", "check"),
    regenerate="uv run python tools/point_region_touches_fixture.py generate",
    inputs=(Inputs(("tools/point_region_touches_fixture.py",
                    "tools/point_region_exact_fixture.py",
                    "tools/geometry_makevalid_oracle.py",
                    "backends/cuda/tests/preparation/fixtures/point-region-touches/**",
                    "tests/fixtures/reference-environment.json")),),
)
