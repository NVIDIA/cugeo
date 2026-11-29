# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="eager-set-crs",
    command=("tools/eager_set_crs_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs(("tools/eager_set_crs_fixture.py", "tests/fixtures/eager-set-crs/**",
                    "tests/fixtures/eager-files/points.json", "tests/fixtures/eager-files/polygonal.parquet",
                    "tests/fixtures/eager-files/manifest.json")),),
)
