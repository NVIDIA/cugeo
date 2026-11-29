# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Final successful-session cleanup for explicitly selected GPU controls."""

import pytest
from experiments.native_ortho.cupy_test_cleanup import release_cupy_pools

_gpu_devices = set()


@pytest.fixture(scope="session")
def cupy_pool_devices():
    return _gpu_devices


def pytest_sessionfinish(session, exitstatus):
    if exitstatus == 0 and _gpu_devices:
        release_cupy_pools(_gpu_devices)
