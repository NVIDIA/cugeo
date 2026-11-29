# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

_HOST_ONLY_LIBRARY = "library was built without the cuda feature"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (
        report.when == "call"
        and report.failed
        and call.excinfo is not None
        and os.environ.get("CUGEO_PROJ_REQUIRE_CUDA_TESTS") != "1"
    ):
        import cugeo.proj

        if call.excinfo.errisinstance(
            cugeo.proj.CudaUnavailableError
        ) and not cugeo.proj.built_with_cuda():
            path, line, _ = item.reportinfo()
            report.outcome = "skipped"
            report.longrepr = (
                str(path),
                (line or 0) + 1,
                f"UNTESTED: {_HOST_ONLY_LIBRARY}",
            )
