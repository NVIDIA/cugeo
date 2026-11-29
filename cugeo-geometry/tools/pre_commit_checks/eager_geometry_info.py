# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="eager-geometry-info",
    command=("tools/eager_geometry_info_fixture.py", "check"),
    regenerate="uv run --group test python tools/eager_geometry_info_fixture.py generate",
    inputs=(Inputs(("tools/eager_geometry_info_fixture.py", "tests/fixtures/eager-geometry-info/**",
                    "crates/execution/tests/fixtures/geometry-functions/shapes.parquet",
                    "crates/execution/tests/fixtures/geometry-functions/measures.tsv",
                    "tests/fixtures/reference-environment.json")),),
)
