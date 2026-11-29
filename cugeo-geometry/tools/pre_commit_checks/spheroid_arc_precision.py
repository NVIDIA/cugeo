# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="spheroid-arc-precision",
    command=("backends/cuda/tests/device/fixtures/spheroid-arc-precision/oracle.py", "--check"),
    regenerate="uv run python backends/cuda/tests/device/fixtures/spheroid-arc-precision/oracle.py",
    inputs=(Inputs(("backends/cuda/tests/device/fixtures/spheroid-arc-precision/**",)),),
)
