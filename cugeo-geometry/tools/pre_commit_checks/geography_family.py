# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="geography-family",
    command=("tools/geography_family_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs((
        "tools/geography_family_fixture.py",
        "tests/fixtures/geography-families/**",
    )),),
)
