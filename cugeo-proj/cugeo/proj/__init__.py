# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python interface for cugeo-proj projection and typed coordinate operations."""

from ._core import __version__
from ._ffi.library import built_with_cuda, capabilities, native_library_path
from .crs import AxisInfo, CRS
from ._ffi.structures import RowStatus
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
    OutOfMemoryError,
    ProjError,
    ProjVersionRequiredError,
    ResourceLimitError,
    UnsupportedError,
    WorkspaceBusyError,
)
from .device_resource import DeviceResource
from .frame import FrameTransformer
from .geocentric import GeocentricTransformer
from .helmert import HelmertTransformer
from .resolution import Resolution, RowFailure
from .transformer import Transformer

__all__ = [
    "AxisInfo",
    "CRS",
    "CudaExecution",
    "CudaError",
    "CudaUnavailableError",
    "CugeoProjError",
    "BufferError",
    "CaptureError",
    "DeviceResource",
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
    "OutOfMemoryError",
    "ProjError",
    "ProjVersionRequiredError",
    "ResourceLimitError",
    "Resolution",
    "RowFailure",
    "RowStatus",
    "Transformer",
    "UnsupportedError",
    "WorkspaceBusyError",
    "__version__",
    "built_with_cuda",
    "capabilities",
    "native_library_path",
]
