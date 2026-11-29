# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility imports for the decomposed Python implementation."""

from ._ffi.library import capabilities
from ._ffi.structures import (
    _Bitmap,
    _Buffer,
    _CrsPlanOptions,
    _Error,
    _FramePlanOptions,
    _GeocentricPlan,
    _GeocentricPlanOptions,
    _HelmertCrsOptions,
    _HelmertIo,
    _HelmertPlan,
    _HelmertProfileOptions,
    _Io,
    _Io3d,
    _PlanOptions,
    _Status,
    RowStatus,
    UnsupportedError,
)
from .execution import (
    CudaExecution,
    FrameCudaExecution,
    GeocentricCudaExecution,
    HelmertCudaExecution,
)
from .errors import (
    BufferError,
    CaptureError,
    CudaError,
    CudaUnavailableError,
    CugeoProjError,
    InternalError,
    InvalidArgumentError,
    InvalidCrsError,
    MissingResourceError,
    ProjError,
    ProjVersionRequiredError,
    WorkspaceBusyError,
)
from .frame import FrameTransformer
from .geocentric import GeocentricTransformer
from .helmert import HelmertTransformer
from .transformer import Transformer

__version__ = "0.1.0"

__all__ = [
    "CudaExecution",
    "CudaError",
    "CudaUnavailableError",
    "CugeoProjError",
    "BufferError",
    "CaptureError",
    "FrameCudaExecution",
    "FrameTransformer",
    "GeocentricCudaExecution",
    "GeocentricTransformer",
    "HelmertCudaExecution",
    "HelmertTransformer",
    "InternalError",
    "InvalidArgumentError",
    "InvalidCrsError",
    "MissingResourceError",
    "ProjError",
    "ProjVersionRequiredError",
    "RowStatus",
    "Transformer",
    "UnsupportedError",
    "WorkspaceBusyError",
    "__version__",
    "capabilities",
]
