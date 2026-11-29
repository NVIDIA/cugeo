# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="osm-pbf",
    command=("tools/osm_pbf_fixture.py", "check"),
    regenerate=None,
    inputs=(Inputs((
        "tools/osm_pbf_fixture.py",
        "tests/fixtures/reference-environment.json",
        "tests/fixtures/osm_pbf/**",
        "tests/fixtures/filegdb/producer-wheels.json",
    )),),
)
