# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from tools import benchmark_host_concurrency


def test_defaults_record_a_representative_paired_sample() -> None:
    args = benchmark_host_concurrency._parser().parse_args([])
    assert args.rows == 65_536
    assert args.workers >= 1
    assert args.warmups == 3
    assert args.samples == 12


def test_fingerprint_covers_output_and_status_bytes() -> None:
    x = np.array([1.0, 2.0], dtype=np.float64)
    y = np.array([3.0, 4.0], dtype=np.float64)
    status = np.array([0, 1], dtype=np.uint8)
    original = benchmark_host_concurrency._fingerprint(x, y, status)
    status[1] = 2
    assert benchmark_host_concurrency._fingerprint(x, y, status) != original
