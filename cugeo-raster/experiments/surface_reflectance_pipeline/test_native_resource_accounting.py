# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU native admission/lease controls; requires a C++17 compiler."""

import resource
import subprocess
from pathlib import Path


def test_native_accounting(tmp_path):
    source = (
        Path(__file__).parents[1]
        / "native_ortho/physical_native/terrain/resource_accounting_test.cpp"
    )
    binary = tmp_path / "accounting"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
    result = subprocess.run(
        [binary, "wrong-expected-row"],
        preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CORE, (0, 0)),
        capture_output=True,
    )
    assert result.returncode != 0, "deliberately wrong live-byte expectation passed"
