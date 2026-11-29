# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pre_commit_checks import Check, Inputs

CHECK = Check(
    name="flatgeobuf-geometry",
    command=("crates/execution/tests/fixtures/flatgeobuf/native_oracle.py", "--geometry-only", "--check"),
    regenerate="uv run python crates/execution/tests/fixtures/flatgeobuf/native_oracle.py --geometry-only",
    inputs=(Inputs((
        "crates/execution/tests/fixtures/flatgeobuf/native_oracle.py",
        "crates/execution/tests/fixtures/flatgeobuf/expected.json",
        "crates/execution/tests/fixtures/flatgeobuf/expected_geometry.tsv",
    )),),
)
