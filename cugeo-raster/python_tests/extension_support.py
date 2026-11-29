# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native processing admission for semantic test cases."""

from cugeo.raster import diagnostics


def sentinel2_available():
    value = diagnostics.capabilities()["extensions"]["sentinel2"]
    if type(value) is not bool:
        raise AssertionError("missing boolean Sentinel-2 inclusion capability")
    return value


def require_sentinel2(case):
    if not sentinel2_available():
        case.skipTest("native Sentinel-2 processing omitted")


def require_backend(case, name):
    value = diagnostics.capabilities()[name]
    if type(value) is not bool:
        raise AssertionError(f"missing boolean backend capability: {name}")
    if not value:
        case.skipTest(f"native {name} backend omitted")
