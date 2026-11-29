# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Terrain and orthorectification operation lifecycles."""

from __future__ import annotations

from .ortho_cuda import (
    CudaOrthorectify,
    CudaOrthorectifyExecution,
    CudaOrthorectifyGeometry,
)
from .ortho_file import (
    OrthorectifyCancellation,
    OrthorectifyFileExecution,
    OrthorectifyFilePlan,
    OrthorectifyHostBuffers,
)
from .ortho_host import Orthorectify, OrthorectifyGeometry, OrthorectifyResult, Terrain


for _compatibility_class in (
    OrthorectifyResult,
    Terrain,
    OrthorectifyGeometry,
    Orthorectify,
    CudaOrthorectifyExecution,
    CudaOrthorectifyGeometry,
    CudaOrthorectify,
    OrthorectifyHostBuffers,
    OrthorectifyCancellation,
    OrthorectifyFileExecution,
    OrthorectifyFilePlan,
):
    _compatibility_class.__module__ = "cugeo.raster._core"
del _compatibility_class
