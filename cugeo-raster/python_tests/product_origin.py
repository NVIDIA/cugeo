# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit source or installed Python origins for Raster qualification."""

import os
from pathlib import Path


def assert_raster_python_origin():
    """Require the exact Raster module below the declared qualification root.

    CUGEO_RASTER_TEST_PYTHON_MODE is SOURCE by default or INSTALLED. SOURCE
    uses this test tree; INSTALLED requires an absolute, explicit
    CUGEO_RASTER_TEST_PYTHON_ROOT. A supplied SOURCE root must match this tree.
    Missing, unknown or mismatched selections raise AssertionError.
    """
    import cugeo.raster as raster

    mode = os.environ.get("CUGEO_RASTER_TEST_PYTHON_MODE", "SOURCE")
    declared = os.environ.get("CUGEO_RASTER_TEST_PYTHON_ROOT")
    if mode not in ("SOURCE", "INSTALLED"):
        raise AssertionError(("unknown Python origin mode", mode))
    if declared is not None and (not declared or not Path(declared).is_absolute()):
        raise AssertionError(("Python origin root must be absolute", declared))
    source = Path(__file__).resolve().parents[1]
    if mode == "SOURCE":
        expected_root = source
        if declared is not None and Path(declared).resolve() != source:
            raise AssertionError(("foreign source root", declared, source))
    else:
        if declared is None:
            raise AssertionError("installed Python origin root is required")
        expected_root = Path(declared).resolve()
    expected = expected_root / "cugeo/raster/__init__.py"
    actual = Path(raster.__file__).resolve()
    if actual != expected or not expected.is_file():
        raise AssertionError(("foreign Raster Python module", actual, expected))
