# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="point-region-exact",
    command=("tools/point_region_exact_fixture.py", "check"),
    regenerate="uv run python tools/point_region_exact_fixture.py generate",
    inputs=(Inputs(("tools/point_region_exact_fixture.py",
                    "backends/cuda/tests/preparation/fixtures/point-region-exact/**",
                    "backends/cuda/tests/preparation/fixtures/nonfinite-points/**",
                    "backends/cuda/tests/classification/postgis-*.bin")),),
)
